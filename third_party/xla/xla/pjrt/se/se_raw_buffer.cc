/* Copyright 2025 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/pjrt/se/se_raw_buffer.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>

#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/c/pjrt_c_api_device_event.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/device_event_utils.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/se/buffer_sequencing_event.h"
#include "xla/pjrt/se/event_pool.h"
#include "xla/pjrt/se/local_device_state.h"
#include "xla/pjrt/se/pjrt_stream_executor_client.h"
#include "xla/pjrt/se/tracked_device_buffer.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/concurrency/async_value.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/util.h"
#include "tsl/platform/casts.h"
#include "tsl/profiler/lib/traceme.h"

namespace {
static absl::StatusOr<xla::BufferSequencingEventRef>
GetOrCreateAllocationReadyEvent(const xla::RawSEDeviceMemory& device_buffer,
                                xla::PjRtStreamExecutorRawClient* client,
                                xla::LocalDeviceState* local_device) {
  ABSL_ASSIGN_OR_RETURN(auto result,
                   device_buffer.GetDefinitionEvent(client->async_work_runner(),
                                                    /*nullptr_if_past=*/false));
  if (!result) {
    result = xla::BufferSequencingEvent::Create(client->async_work_runner());
    auto stream = local_device->BorrowStreamFromPool();
    auto status = client->AllocateAndRecordEvent(
        result, local_device, stream.get(),
        "PjRtStreamExecutorRawBuffer::MakeAllocationReadyEvent");
    local_device->ReturnStreamToPool(std::move(stream));
    ABSL_RETURN_IF_ERROR(status);
  }
  return result;
}

void RunTransferOrSetError(xla::PjRtStreamExecutorRawClient* client,
                           const xla::PjRtStreamExecutorRawBuffer& buf,
                           const xla::BufferSequencingEventRef& device_event,
                           absl::AnyInvocable<void() &&> run_transfer) {
  if (buf.device_buffer().IsError()) {
    client->SetEventAsError(device_event, buf.device_buffer().GetError());
    return;
  }
  std::move(run_transfer)();
}

// Runs `run_transfer` on `client->async_work_runner()` once `dependencies` and
// `buf->device_buffer()` are available with no errors and `control_deps` are
// available (ignoring errors on `control_deps`). When `device_buffer` is
// unavailable, waits on `dependencies` and `control_deps` first because a
// failed execution leaves delayed output memory unconstructed and reports the
// error only through its definition event. Materializes `buf`'s allocation
// event before deferring.
void ScheduleWhenDeviceBufferReady(
    xla::PjRtStreamExecutorRawClient* client,
    tsl::RCReference<xla::PjRtStreamExecutorRawBuffer> buf,
    xla::BufferSequencingEventRef device_event,
    xla::PjRtDeviceEventRefVector dependencies,
    xla::PjRtDeviceEventRefVector control_deps,
    absl::AnyInvocable<void() &&> run_transfer) {
  // `run_transfer` may be deferred until `dependencies` and `control_deps` are
  // ready, so record the allocation event now if `device_buffer` is already
  // concrete.
  client->MaterializeAllocationEvent(*buf);
  xla::PjRtDeviceEventSpan deps_span(dependencies);
  xla::ScopedLauncher launcher(
      [client, device_event = std::move(device_event), buf = std::move(buf),
       dependencies = std::move(dependencies),
       run_transfer = std::move(run_transfer)]() mutable {
        if (absl::Status dep_status = xla::GetErrors(dependencies);
            !dep_status.ok()) {
          client->SetEventAsError(device_event, dep_status);
          return;
        }
        if (buf->device_buffer().IsAvailable()) {
          RunTransferOrSetError(client, *buf, device_event,
                                std::move(run_transfer));
          return;
        }
        tsl::AsyncValue* device_buffer_av =
            buf->device_buffer().GetAsyncValue();
        device_buffer_av->AndThen(
            [client, device_event = std::move(device_event),
             buf = std::move(buf),
             run_transfer = std::move(run_transfer)]() mutable {
              client->MaterializeAllocationEvent(*buf);
              client->async_work_runner()->Execute(
                  [client, device_event = std::move(device_event),
                   buf = std::move(buf),
                   run_transfer = std::move(run_transfer)]() mutable {
                    RunTransferOrSetError(client, *buf, device_event,
                                          std::move(run_transfer));
                  });
            });
      },
      client->async_work_runner());
  launcher.AddDependency(deps_span);
  launcher.AddDependency(control_deps);
}

void RunHostCopyAndRecordEvent(
    xla::PjRtStreamExecutorRawClient* client,
    const xla::PjRtStreamExecutorRawBuffer& buf,
    const xla::BufferSequencingEventRef& device_event,
    const xla::BufferSequencingEventRef& alloc_event,
    absl::AnyInvocable<void(void*)> copy_fn) {
  if (alloc_event) {
    if (const absl::Status* error = alloc_event.GetErrorIfPresent()) {
      client->SetEventAsError(device_event, *error);
      return;
    }
  }
  copy_fn(buf.device_buffer()->opaque());
  std::unique_ptr<stream_executor::Stream> stream =
      buf.local_device()->BorrowStreamFromPool();
  absl::Status record_status = client->AllocateAndRecordEvent(
      device_event, buf.local_device(), stream.get(),
      "PjRtStreamExecutorRawBuffer::CopyHostMemory");
  buf.local_device()->ReturnStreamToPool(std::move(stream));
  if (!record_status.ok() && !device_event->IsDefined()) {
    device_event->SetDefinedStatus(record_status);
  }
}

absl::StatusOr<xla::PjRtDeviceEventRef> CopyHostMemoryAndReturnEvent(
    xla::PjRtStreamExecutorRawClient* client,
    tsl::RCReference<xla::PjRtStreamExecutorRawBuffer> buf,
    xla::PjRtDeviceEventRefVector dependencies,
    xla::PjRtDeviceEventRefVector control_deps,
    absl::AnyInvocable<void(void*)> copy_fn) {
  xla::BufferSequencingEventRef device_event =
      xla::BufferSequencingEvent::Create(client->async_work_runner());
  auto run_after_alloc = [client, device_event, buf,
                          copy_fn = std::move(copy_fn)]() mutable {
    absl::StatusOr<xla::BufferSequencingEventRef> alloc_event =
        buf->device_buffer()->GetDefinitionEvent(client->async_work_runner(),
                                                 /*nullptr_if_past=*/true);
    if (!alloc_event.ok()) {
      client->SetEventAsError(device_event, alloc_event.status());
      return;
    }
    xla::BufferSequencingEventRef event = *std::move(alloc_event);
    if (!event || event.IsAvailable()) {
      RunHostCopyAndRecordEvent(client, *buf, device_event, event,
                                std::move(copy_fn));
      return;
    }
    tsl::AsyncValue* event_av = event.GetAsyncValue();
    xla::ScopedLauncher launcher(
        [client, device_event = std::move(device_event), buf = std::move(buf),
         event = std::move(event), copy_fn = std::move(copy_fn)]() mutable {
          RunHostCopyAndRecordEvent(client, *buf, device_event, event,
                                    std::move(copy_fn));
        },
        client->async_work_runner());
    launcher.AddDependency(event_av);
  };
  ScheduleWhenDeviceBufferReady(
      client, std::move(buf), device_event, std::move(dependencies),
      std::move(control_deps), std::move(run_after_alloc));
  return xla::PjRtDeviceEventRef(std::move(device_event));
}
}  // namespace

namespace xla {

PjRtStreamExecutorDeviceEventPromise::PjRtStreamExecutorDeviceEventPromise(
    PjRtStreamExecutorRawClient* client, LocalDeviceState* local_device,
    AsyncWorkRunner* async_work_runner)
    : client_(client),
      local_device_(local_device),
      av_(tsl::MakeIndirectAsyncValue()),
      event_(tsl::MakeConstructedAsyncValueRef<BufferSequencingEvent>(
          async_work_runner,
          tsl::AsyncValueRef<BufferSequencingEvent::EventState>(av_))) {}

void PjRtStreamExecutorDeviceEventPromise::Set(PjRtDeviceEventRef event) {
  SetFromSEEvent(std::move(event).down_cast<BufferSequencingEvent>());
}

void PjRtStreamExecutorDeviceEventPromise::SetFromSEEvent(
    BufferSequencingEventRef event) {
  av_->ForwardTo(event->event().CopyRCRef());
  event.AndThen([event = event_, original_event = event]() {
    if (auto* error = original_event.GetErrorIfPresent()) {
      event.SetError(*error);
    } else {
      event.SetStateConcrete();
    }
  });
}

void PjRtStreamExecutorDeviceEventPromise::SetReady() {
  auto result = BufferSequencingEvent::Create(client_->async_work_runner());
  auto stream = local_device_->BorrowStreamFromPool();
  auto status = client_->AllocateAndRecordEvent(
      result, local_device_, stream.get(),
      "PjRtStreamExecutorDeviceEventPromise::SetReady");
  local_device_->ReturnStreamToPool(std::move(stream));
  if (!status.ok()) {
    SetError(status);
  } else {
    SetFromSEEvent(result);
  }
}

absl::StatusOr<PjRtDeviceEventRef>
PjRtStreamExecutorRawBuffer::CopyRawHostToDeviceAndReturnEvent(
    const void* src, int64_t offset, int64_t transfer_size,
    PjRtDeviceEventRefVector dependencies) {
  ABSL_RETURN_IF_ERROR(ValidateSlice(offset, transfer_size));
  if (client_->IsOnCpu(memory_space_)) {
    return CopyHostMemoryAndReturnEvent(
        client_, tsl::FormRef(this), std::move(dependencies),
        /*control_deps=*/{}, [src, offset, transfer_size](void* host_ptr) {
          if (transfer_size > 0) {
            tsl::profiler::TraceMe trace("PinnedHost CopyRawHostToDevice");
            std::memcpy(static_cast<uint8_t*>(host_ptr) + offset, src,
                        transfer_size);
          }
        });
  }
  se::Stream* stream = local_device_->host_to_device_stream();
  auto device_event =
      BufferSequencingEvent::Create(client_->async_work_runner());
  device_event.AndThen([device_buffer = device_buffer_]() {});

  auto run_transfer = [client = client_, device_event,
                       local_device = local_device_, stream, src, offset,
                       transfer_size, buf = tsl::FormRef(this)]() mutable {
    std::shared_ptr<void> staging_buffer;
    auto status = [&]() -> absl::Status {
      if (transfer_size > 0 &&
          client->ShouldStageHostToDeviceTransfers(src, transfer_size)) {
        if (client->GetHostMemoryAllocator() == nullptr) {
          return absl::InvalidArgumentError(
              "host_memory_allocator should be initialized for "
              "staging buffer transfer.");
        }
        HostMemoryAllocator::AllocateOptions alloc_opts;
        alloc_opts.numa_node = local_device->executor()->numa_node();
        alloc_opts.local_device_id = local_device->local_device_id();
        staging_buffer = client->GetHostMemoryAllocator()->Allocate(
            transfer_size, alloc_opts);
        if (staging_buffer == nullptr) {
          return ResourceExhausted(
              "Failed to allocate a %d-byte pinned host staging buffer for "
              "a host-to-device transfer. The pinned host pool may be "
              "exhausted or fragmented (see "
              "XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB), or the underlying pinned "
              "allocation failed; check earlier allocator warnings for the "
              "root cause.",
              transfer_size);
        }
        // Both `src` and `staging_buffer` are host memory and `dependencies`
        // are already ready, so copy on the transfer thread before touching the
        // H2D stream.
        {
          tsl::profiler::TraceMe trace("H2D Copy To Staging Buffer");
          std::memcpy(staging_buffer.get(), src, transfer_size);
        }
      }
      ABSL_RETURN_IF_ERROR(client->WaitForAllocation(stream, *buf));
      if (transfer_size > 0) {
        se::DeviceAddressBase sub_buffer = buf->device_buffer_->mem();
        if (offset != 0 || transfer_size != sub_buffer.size()) {
          sub_buffer = sub_buffer.GetByteSlice(offset, transfer_size);
        }
        const void* copy_src = staging_buffer ? staging_buffer.get() : src;
        ABSL_RETURN_IF_ERROR(stream->Memcpy(&sub_buffer, copy_src, transfer_size));
      }
      return absl::OkStatus();
    }();
    if (status.ok()) {
      status = client->AllocateAndRecordEvent(
          device_event, local_device, stream,
          "PjRtStreamExecutorRawBuffer::CopyRawHostToDevice",
          [staging_buffer = std::move(staging_buffer)]() mutable {
            staging_buffer.reset();
          });
    }
    if (!status.ok()) {
      client->SetEventAsError(device_event, status);
    }
  };

  ScheduleWhenDeviceBufferReady(client_, tsl::FormRef(this), device_event,
                                std::move(dependencies), /*control_deps=*/{},
                                std::move(run_transfer));

  return PjRtDeviceEventRef(std::move(device_event));
}

absl::StatusOr<PjRtDeviceEventRef>
PjRtStreamExecutorRawBuffer::CopyRawDeviceToHostAndReturnEvent(
    void* dst, int64_t offset, int64_t transfer_size,
    PjRtDeviceEventRefVector dependencies) {
  ABSL_RETURN_IF_ERROR(ValidateSlice(offset, transfer_size));
  if (client_->IsOnCpu(memory_space_)) {
    return CopyHostMemoryAndReturnEvent(
        client_, tsl::FormRef(this), std::move(dependencies),
        /*control_deps=*/{}, [dst, offset, transfer_size](void* host_ptr) {
          if (transfer_size > 0) {
            tsl::profiler::TraceMe trace("PinnedHost CopyRawDeviceToHost");
            std::memcpy(dst, static_cast<const uint8_t*>(host_ptr) + offset,
                        transfer_size);
          }
        });
  }
  se::Stream* stream = local_device_->GetDeviceToHostStream();
  auto device_event =
      BufferSequencingEvent::Create(client_->async_work_runner());
  device_event.AndThen([device_buffer = device_buffer_]() {});

  auto run_transfer = [client = client_, device_event,
                       local_device = local_device_, stream, dst, offset,
                       transfer_size, buf = tsl::FormRef(this)]() mutable {
    std::shared_ptr<void> staging_buffer;
    auto status = [&]() -> absl::Status {
      ABSL_RETURN_IF_ERROR(client->WaitForAllocation(stream, *buf));
      if (transfer_size > 0) {
        se::DeviceAddressBase sub_buffer = buf->device_buffer_->mem();
        if (offset != 0 || transfer_size != sub_buffer.size()) {
          sub_buffer = sub_buffer.GetByteSlice(offset, transfer_size);
        }
        if (client->ShouldStageHostToDeviceTransfers(dst, transfer_size)) {
          if (client->GetHostMemoryAllocator() == nullptr) {
            return absl::InvalidArgumentError(
                "host_memory_allocator should be initialized for "
                "staging buffer transfer.");
          }
          HostMemoryAllocator::AllocateOptions alloc_opts;
          alloc_opts.numa_node = stream->parent()->numa_node();
          alloc_opts.local_device_id = local_device->local_device_id();
          staging_buffer = client->GetHostMemoryAllocator()->Allocate(
              transfer_size, alloc_opts);
          if (staging_buffer == nullptr) {
            return ResourceExhausted(
                "Failed to allocate a %d-byte pinned host staging buffer for "
                "a device-to-host transfer. The pinned host pool may be "
                "exhausted or fragmented (see "
                "XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB), or the underlying pinned "
                "allocation failed; check earlier allocator warnings for the "
                "root cause.",
                transfer_size);
          }
          ABSL_RETURN_IF_ERROR(
              stream->Memcpy(staging_buffer.get(), sub_buffer, transfer_size));
          auto copy_from_staging_buffer = [dst, transfer_size,
                                           staging_buffer]() mutable {
            tsl::profiler::TraceMe trace("D2H Copy From Staging Buffer");
            std::memcpy(dst, staging_buffer.get(), transfer_size);
          };
          // TODO(parkers): This failing maybe consitutes a race.
          ABSL_RETURN_IF_ERROR(stream->DoHostCallback(copy_from_staging_buffer));
        } else {
          ABSL_RETURN_IF_ERROR(stream->Memcpy(dst, sub_buffer, transfer_size));
        }
      }
      return absl::OkStatus();
    }();
    if (status.ok()) {
      status = client->AllocateAndRecordEvent(
          device_event, local_device, stream,
          "PjRtStreamExecutorRawBuffer::CopyRawDeviceToHost",
          [staging_buffer = std::move(staging_buffer)]() mutable {
            staging_buffer.reset();
          });
    }
    if (!status.ok()) {
      client->SetEventAsError(device_event, status);
    }
  };

  ScheduleWhenDeviceBufferReady(client_, tsl::FormRef(this), device_event,
                                std::move(dependencies), /*control_deps=*/{},
                                std::move(run_transfer));

  return PjRtDeviceEventRef(std::move(device_event));
}

namespace {

template <typename ChunkT>
absl::Status ValidateChunkSlices(PjRtStreamExecutorRawBuffer* self,
                                 absl::Span<const ChunkT> chunks) {
  for (const ChunkT& chunk : chunks) {
    ABSL_RETURN_IF_ERROR(
        self->ValidateSlice(chunk.device_offset, chunk.data.size()));
  }
  return absl::OkStatus();
}

template <typename ChunkT, typename MemcpyFn>
absl::StatusOr<PjRtDeviceEventRef> CopyStreamExecutorChunksAndReturnEvent(
    PjRtStreamExecutorRawBuffer* self, PjRtStreamExecutorRawClient* client,
    LocalDeviceState* local_device, se::Stream* stream,
    const tsl::AsyncValueRef<RawSEDeviceMemory>& device_buffer,
    absl::Span<const ChunkT> chunks, PjRtDeviceEventRefVector dependencies,
    PjRtDeviceEventRefVector control_deps, const char* event_name,
    MemcpyFn memcpy_fn) {
  ABSL_RETURN_IF_ERROR(ValidateChunkSlices(self, chunks));

  BufferSequencingEventRef device_event =
      BufferSequencingEvent::Create(client->async_work_runner());
  device_event.AndThen([device_buffer]() {});

  absl::InlinedVector<ChunkT, 8> owned_chunks(chunks.begin(), chunks.end());
  auto run_transfer = [client, device_event, local_device, stream,
                       buf = tsl::FormRef(self),
                       owned_chunks = std::move(owned_chunks), event_name,
                       memcpy_fn = std::move(memcpy_fn)]() mutable {
    absl::StatusOr<EventPool::Handle> event_handle =
        local_device->event_pool().AllocateEvent(stream->parent());
    if (!event_handle.ok()) {
      client->SetEventAsError(device_event, event_handle.status());
      return;
    }

    bool any_enqueued = false;
    absl::Status status = [&]() -> absl::Status {
      ABSL_RETURN_IF_ERROR(client->WaitForAllocation(stream, *buf));
      const se::DeviceAddressBase base_mem = buf->device_buffer()->mem();
      for (const ChunkT& chunk : owned_chunks) {
        if (!chunk.data.empty()) {
          se::DeviceAddressBase sub_buffer =
              (chunk.device_offset == 0 && chunk.data.size() == base_mem.size())
                  ? base_mem
                  : base_mem.GetByteSlice(chunk.device_offset,
                                          chunk.data.size());
          ABSL_RETURN_IF_ERROR(memcpy_fn(stream, sub_buffer, chunk.data));
          any_enqueued = true;
        }
      }
      return absl::OkStatus();
    }();

    if (status.ok()) {
      local_device->event_pool().ThenRecordEvent(stream, *event_handle);
      device_event->SetSequencingEvent(*std::move(event_handle), stream);
      absl::Status callback_status = local_device->ThenExecuteCallback(
          stream, [device_event]() { device_event.SetStateConcrete(); },
          [device_event](absl::Status err) {
            device_event.SetError(device_event->AppendErrorContext(err));
          },
          event_name);
      if (!callback_status.ok()) {
        if (any_enqueued) {
          stream->BlockHostUntilDone().IgnoreError();
        }
        device_event.SetError(
            device_event->AppendErrorContext(callback_status));
      }
      return;
    }

    if (any_enqueued) {
      absl::Status drain_status = local_device->ThenExecuteCallback(
          stream,
          [client, device_event, status]() {
            client->SetEventAsError(device_event, status);
          },
          [client, device_event, status](absl::Status) {
            client->SetEventAsError(device_event, status);
          },
          event_name);
      if (drain_status.ok()) {
        return;
      }
      stream->BlockHostUntilDone().IgnoreError();
    }
    client->SetEventAsError(device_event, status);
  };

  ScheduleWhenDeviceBufferReady(
      client, tsl::FormRef(self), device_event, std::move(dependencies),
      std::move(control_deps), std::move(run_transfer));
  return PjRtDeviceEventRef(std::move(device_event));
}

// Returns true if `event_ptr` is null or its GPU work has already finished,
// without ever blocking the calling thread.
bool IsEventCompleteNonBlocking(
    tsl::AsyncValuePtr<BufferSequencingEvent> event_ptr) {
  if (!event_ptr) {
    return true;
  }
  // Once the completion callback has run (or on error), the outer AsyncValue
  // is available and no GPU driver query is needed.
  if (event_ptr.IsAvailable()) {
    return true;
  }
  const auto& state = event_ptr->event();
  if (!state.IsAvailable()) {
    return false;
  }
  if (state.IsError()) {
    return true;
  }
  se::Event* se_event = state->event.event();
  if (se_event == nullptr) {
    return true;
  }
  return se_event->PollForStatus() == se::Event::Status::kComplete;
}

// Returns true if `buffer` is already allocated and its GPU allocation sync
// point has already passed, without ever blocking the calling thread.
absl::StatusOr<bool> IsAllocationComplete(
    const tsl::AsyncValueRef<RawSEDeviceMemory>& buffer,
    AsyncWorkRunner* async_work_runner) {
  if (!buffer.IsConcrete()) {
    return false;
  }
  ABSL_ASSIGN_OR_RETURN(BufferSequencingEventRef alloc_event,
                   buffer->GetDefinitionEvent(async_work_runner,
                                              /*nullptr_if_past=*/true));
  return IsEventCompleteNonBlocking(alloc_event.AsPtr());
}

bool AreEventsCompleteNonBlocking(const PjRtDeviceEventRefVector& events) {
  for (size_t i = 0; i < events.size(); ++i) {
    const PjRtDeviceEventPtr dep = events[i];
    if (auto event_ptr = dep.down_cast<BufferSequencingEvent>()) {
      if (!IsEventCompleteNonBlocking(event_ptr)) {
        return false;
      }
    } else if (dep && dep.state() == PJRT_DeviceEvent_State_Unavailable) {
      return false;
    }
  }
  return true;
}

// Returns true if the copy has nothing left to wait on the GPU: every event in
// `dependencies` and `control_deps` is finished, and the memory of `src_buffer`
// and `dst_raw_buffer` is safe to use (`dst_raw_buffer` is skipped when its
// allocation was already waited on the host). Never blocks the calling thread.
absl::StatusOr<bool> IsCopyReady(
    const PjRtDeviceEventRefVector& dependencies,
    const PjRtDeviceEventRefVector& control_deps,
    const tsl::AsyncValueRef<RawSEDeviceMemory>& src_buffer,
    const PjRtRawBufferRef& dst_raw_buffer, bool dst_allocation_waited_on_host,
    AsyncWorkRunner* async_work_runner) {
  if (!AreEventsCompleteNonBlocking(dependencies) ||
      !AreEventsCompleteNonBlocking(control_deps)) {
    return false;
  }
  ABSL_ASSIGN_OR_RETURN(bool src_ready,
                   IsAllocationComplete(src_buffer, async_work_runner));
  if (!src_ready) {
    return false;
  }
  if (dst_allocation_waited_on_host) {
    return true;
  }
  const auto* dst_cpp_buffer =
      dst_raw_buffer->down_cast<const PjRtStreamExecutorRawBuffer>();
  if (dst_cpp_buffer == nullptr) {
    return false;
  }
  return IsAllocationComplete(dst_cpp_buffer->device_buffer(),
                              async_work_runner);
}

}  // namespace

std::optional<absl::StatusOr<PjRtDeviceEventRef>>
PjRtStreamExecutorRawBuffer::CopyChunksFromHostToDeviceAndReturnEvent(
    absl::Span<const HostToDeviceChunk> chunks,
    PjRtDeviceEventRefVector dependencies,
    PjRtDeviceEventRefVector control_deps) {
  if (client_->IsOnCpu(memory_space_)) {
    ABSL_RETURN_IF_ERROR(ValidateChunkSlices(this, chunks));
    absl::InlinedVector<HostToDeviceChunk, 8> owned_chunks(chunks.begin(),
                                                           chunks.end());
    return CopyHostMemoryAndReturnEvent(
        client_, tsl::FormRef(this), std::move(dependencies),
        std::move(control_deps),
        [owned_chunks = std::move(owned_chunks)](void* host_ptr) {
          tsl::profiler::TraceMe trace("PinnedHost CopyChunksFromHostToDevice");
          uint8_t* dst = static_cast<uint8_t*>(host_ptr);
          for (const HostToDeviceChunk& chunk : owned_chunks) {
            if (!chunk.data.empty()) {
              std::memcpy(dst + chunk.device_offset, chunk.data.data(),
                          chunk.data.size());
            }
          }
        });
  }
  return CopyStreamExecutorChunksAndReturnEvent(
      this, client_, local_device_, local_device_->host_to_device_stream(),
      device_buffer_, chunks, std::move(dependencies), std::move(control_deps),
      "PjRtStreamExecutorRawBuffer::CopyChunksFromHostToDevice",
      [](se::Stream* stream, se::DeviceAddressBase sub_buffer,
         absl::Span<const uint8_t> chunk) {
        return stream->Memcpy(&sub_buffer, chunk.data(), chunk.size());
      });
}

std::optional<absl::StatusOr<PjRtDeviceEventRef>>
PjRtStreamExecutorRawBuffer::CopyChunksFromDeviceToHostAndReturnEvent(
    absl::Span<const DeviceToHostChunk> chunks,
    PjRtDeviceEventRefVector dependencies,
    PjRtDeviceEventRefVector control_deps) {
  if (client_->IsOnCpu(memory_space_)) {
    ABSL_RETURN_IF_ERROR(ValidateChunkSlices(this, chunks));
    absl::InlinedVector<DeviceToHostChunk, 8> owned_chunks(chunks.begin(),
                                                           chunks.end());
    return CopyHostMemoryAndReturnEvent(
        client_, tsl::FormRef(this), std::move(dependencies),
        std::move(control_deps),
        [owned_chunks = std::move(owned_chunks)](void* host_ptr) {
          tsl::profiler::TraceMe trace("PinnedHost CopyChunksFromDeviceToHost");
          const uint8_t* src = static_cast<const uint8_t*>(host_ptr);
          for (const DeviceToHostChunk& chunk : owned_chunks) {
            if (!chunk.data.empty()) {
              std::memcpy(chunk.data.data(), src + chunk.device_offset,
                          chunk.data.size());
            }
          }
        });
  }
  return CopyStreamExecutorChunksAndReturnEvent(
      this, client_, local_device_, local_device_->GetDeviceToHostStream(),
      device_buffer_, chunks, std::move(dependencies), std::move(control_deps),
      "PjRtStreamExecutorRawBuffer::CopyChunksFromDeviceToHost",
      [](se::Stream* stream, se::DeviceAddressBase sub_buffer,
         absl::Span<uint8_t> chunk) {
        return stream->Memcpy(chunk.data(), sub_buffer, chunk.size());
      });
}

absl::Status PjRtStreamExecutorRawBuffer::ValidateSlice(int64_t offset,
                                                        int64_t slice_size) {
  size_t buffer_size = GetOnDeviceSizeInBytes();
  if (offset < 0 || slice_size < 0 || offset > buffer_size ||
      buffer_size - offset < slice_size) {
    return InvalidArgument(
        "Invalid slicing of buffer size %lld with "
        "invalid offset %lld, slice size %lld",
        buffer_size, offset, slice_size);
  }
  return absl::OkStatus();
}

absl::StatusOr<PjRtRawBufferRef> PjRtStreamExecutorRawBuffer::Slice(
    int64_t offset, int64_t size) {
  ABSL_RETURN_IF_ERROR(ValidateSlice(offset, size));
  return tsl::MakeRef<PjRtStreamExecutorRawBuffer>(
      client_, memory_space_, local_device_,
      RawSEDeviceMemory::CreateSlice(device_buffer_, offset, size), size);
}

absl::StatusOr<PjRtDeviceEventRef>
PjRtStreamExecutorRawBuffer::MakeAllocationReadyEvent() {
  if (device_buffer_.IsConcrete()) {
    ABSL_ASSIGN_OR_RETURN(auto result, GetOrCreateAllocationReadyEvent(
                                      *device_buffer_, client_, local_device_));
    return PjRtDeviceEventRef(std::move(result));
  }
  if (device_buffer_.IsError()) {
    return device_buffer_.GetError();
  }

  ABSL_ASSIGN_OR_RETURN(
      auto promise_and_event,
      client_->CreateLinkedEventPromise(
          local_device_->local_device_id(), memory_space_->memory_kind_id,
          "PjRtStreamExecutorRawBuffer::MakeAllocationReadyEvent"));
  auto [promise, event] = std::move(promise_and_event);

  device_buffer_.AndThen([client = client_, promise = std::move(promise),
                          device_buffer = device_buffer_,
                          local_device = local_device_]() mutable {
    if (device_buffer.IsError()) {
      promise.SetError(device_buffer.GetError());
      return;
    }
    auto result_or =
        GetOrCreateAllocationReadyEvent(*device_buffer, client, local_device);
    if (!result_or.ok()) {
      promise.SetError(result_or.status());
      return;
    }
    promise.Set(PjRtDeviceEventRef(std::move(*result_or)));
  });

  return event;
}

tsl::AsyncValueRef<PjRtRawBufferInterface::ExternalDmaAccess>
PjRtStreamExecutorRawBuffer::AcquireExternalDmaAccess() {
  return client_->AcquireExternalDmaAccess(local_device_, memory_space_,
                                           device_buffer_);
}

void PjRtStreamExecutorRawBuffer::CopyTo(
    PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  const auto* dst_se_buffer =
      dst_raw_buffer->down_cast<const PjRtStreamExecutorRawBuffer>();
  bool is_intra_client =
      dst_se_buffer != nullptr && dst_se_buffer->client_ == client_;
  if (!is_intra_client && allocation_event) {
    std::move(allocation_event)(absl::OkStatus());
  }
  if (is_intra_client) {
    IntraClientCopyToWithDependencies(
        /*dependencies=*/{}, /*control_deps=*/{}, std::move(dst_raw_buffer),
        std::move(definition_event_promise), std::move(src_usage_event_promise),
        std::move(allocation_event));
  } else if (auto* src_ptr = GetHostPointer()) {
    auto h2d_event = dst_raw_buffer->CopyRawHostToDeviceAndReturnEvent(
        src_ptr, 0, GetOnDeviceSizeInBytes());
    if (!h2d_event.ok()) {
      definition_event_promise.SetError(h2d_event.status());
      src_usage_event_promise.SetError(h2d_event.status());
      return;
    }
    (*h2d_event)
        .AndThen([src_usage_event_promise = std::move(src_usage_event_promise),
                  src_buffer = tsl::FormRef(this)]() {
          src_usage_event_promise.SetReady();
        });
    definition_event_promise.Set(*std::move(h2d_event));
    return;
  } else if (auto* dst_ptr = dst_raw_buffer->GetHostPointer()) {
    auto d2h_event = CopyRawDeviceToHostAndReturnEvent(
        dst_ptr, 0, GetOnDeviceSizeInBytes(), {});
    if (!d2h_event.ok()) {
      definition_event_promise.SetError(d2h_event.status());
      src_usage_event_promise.SetError(d2h_event.status());
      return;
    }
    (*d2h_event)
        .AndThen(
            [definition_event_promise = std::move(definition_event_promise),
             d2h_event = *d2h_event, dst_buffer = dst_raw_buffer]() {
              if (const absl::Status* error =
                      d2h_event.async_value()->GetErrorIfPresent()) {
                definition_event_promise.SetError(*error);
              } else {
                definition_event_promise.SetReady();
              }
            });
    src_usage_event_promise.Set(*std::move(d2h_event));
    return;
  } else {
    HostMemoryAllocator::AllocateOptions alloc_opts;
    alloc_opts.numa_node = local_device_->executor()->numa_node();
    alloc_opts.local_device_id = local_device_->local_device_id();
    std::shared_ptr<void> staging_buffer =
        client_->GetHostMemoryAllocator()->Allocate(GetOnDeviceSizeInBytes(),
                                                    alloc_opts);
    if (GetOnDeviceSizeInBytes() > 0 && staging_buffer == nullptr) {
      absl::Status s = ResourceExhausted(
          "Failed to allocate a %d-byte pinned host staging buffer for a "
          "device-to-device transfer. The pinned host pool may be exhausted or "
          "fragmented (see XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB), or the "
          "underlying pinned allocation failed; check earlier allocator "
          "warnings for the root cause.",
          GetOnDeviceSizeInBytes());
      definition_event_promise.SetError(s);
      src_usage_event_promise.SetError(s);
      return;
    }
    auto d2h_event = CopyRawDeviceToHostAndReturnEvent(
        staging_buffer.get(), 0, GetOnDeviceSizeInBytes(), {});
    if (!d2h_event.ok()) {
      definition_event_promise.SetError(d2h_event.status());
      src_usage_event_promise.SetError(d2h_event.status());
      return;
    }
    (*d2h_event)
        .AndThen([staging_buffer, dst_raw_buffer,
                  definition_event_promise =
                      std::move(definition_event_promise),
                  d2h_event = *d2h_event]() {
          if (const absl::Status* error =
                  d2h_event.async_value()->GetErrorIfPresent()) {
            definition_event_promise.SetError(*error);
          } else {
            auto h2d_event = dst_raw_buffer->CopyRawHostToDeviceAndReturnEvent(
                staging_buffer.get(), 0,
                dst_raw_buffer->GetOnDeviceSizeInBytes());
            if (!h2d_event.ok()) {
              definition_event_promise.SetError(h2d_event.status());
            } else {
              (*h2d_event).AndThen([staging_buffer]() {});
              definition_event_promise.Set(*std::move(h2d_event));
            }
          }
        });
    src_usage_event_promise.Set(*std::move(d2h_event));
  }
}

// We override ScheduleCopyTo so that for intra-client D2D copies, we can issue
// the transfer after the definition events are enqueued (instead of until after
// they are complete).
void PjRtStreamExecutorRawBuffer::ScheduleCopyTo(
    PjRtDeviceEventRefVector transfer_dependency_events,
    PjRtDeviceEventRefVector control_deps, PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  const auto* dst_se_buffer =
      dst_raw_buffer->down_cast<const PjRtStreamExecutorRawBuffer>();
  if (dst_se_buffer != nullptr && dst_se_buffer->client_ == client_) {
    // The copy is deferred to `async_work_runner()`, so record the allocation
    // events now.
    client_->MaterializeAllocationEvent(*this);
    client_->MaterializeAllocationEvent(*dst_raw_buffer);
    client_->async_work_runner()->Execute(
        [this_ref = tsl::FormRef(this),
         transfer_dependency_events = std::move(transfer_dependency_events),
         control_deps = std::move(control_deps),
         dst_raw_buffer = std::move(dst_raw_buffer),
         definition_event_promise = std::move(definition_event_promise),
         src_usage_event_promise = std::move(src_usage_event_promise),
         allocation_event = std::move(allocation_event)]() mutable {
          this_ref->IntraClientCopyToWithDependencies(
              std::move(transfer_dependency_events), std::move(control_deps),
              std::move(dst_raw_buffer), std::move(definition_event_promise),
              std::move(src_usage_event_promise), std::move(allocation_event));
        });
    return;
  }
  CommonPjRtRawBufferImpl::ScheduleCopyTo(
      std::move(transfer_dependency_events), std::move(control_deps),
      std::move(dst_raw_buffer), std::move(definition_event_promise),
      std::move(src_usage_event_promise), std::move(allocation_event));
}

void PjRtStreamExecutorRawBuffer::IntraClientCopyToWithDependencies(
    PjRtDeviceEventRefVector dependencies,
    PjRtDeviceEventRefVector control_deps, PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  auto usage_event =
      BufferSequencingEvent::Create(client_->async_work_runner());

  PjRtDeviceEventSpan deps_span(dependencies);
  PjRtDeviceEventSpan control_deps_span(control_deps);

  // `task` may be deferred until `dependencies` are ready, so record the
  // allocation events now.
  client_->MaterializeAllocationEvent(*this);
  const auto* dst_cpp_buffer =
      dst_raw_buffer->down_cast<const PjRtStreamExecutorRawBuffer>();
  const bool host_wait = local_device_->host_wait_cross_device_copies();
  // Never make this device's stream wait on an event from another device: that
  // event can be stuck behind a collective there that waits for this device.
  // If a context-synchronizing CUDA call then runs here, it waits for our
  // stream while holding the context lock, so this device can't launch its
  // side of the collective. Instead, if
  // XLA_PJRT_GPU_HOST_WAIT_CROSS_DEVICE_COPIES is set, wait for such events on
  // the host. This covers the destination's allocation event; other inputs are
  // handled below.
  const bool wait_for_dst_allocation_on_host =
      host_wait && dst_cpp_buffer != nullptr &&
      dst_cpp_buffer->local_device() != local_device_ &&
      dst_cpp_buffer->device_buffer().IsConcrete();
  absl::StatusOr<BufferSequencingEventRef> dst_allocation_event;
  tsl::RCReference<tsl::AsyncValue> dst_allocation_av;
  if (wait_for_dst_allocation_on_host) {
    dst_allocation_event = dst_cpp_buffer->device_buffer()->GetDefinitionEvent(
        client_->async_work_runner(), /*nullptr_if_past=*/true);
    if (dst_allocation_event.ok() && *dst_allocation_event) {
      dst_allocation_av = dst_allocation_event->CopyRCRef();
    }
  } else {
    client_->MaterializeAllocationEvent(*dst_raw_buffer);
  }

  auto task = [client = client_, local_device = local_device_,
               src_buffer = device_buffer_,
               dst_raw_buffer = std::move(dst_raw_buffer),
               src_raw_buffer = tsl::FormRef(this), usage_event,
               allocation_event = std::move(allocation_event),
               wait_for_dst_allocation_on_host,
               dst_allocation_event = std::move(dst_allocation_event)](
                  PjRtDeviceEventRefVector dependencies,
                  PjRtDeviceEventRefVector remote_dependencies,
                  PjRtDeviceEventRefVector control_deps) mutable {
    bool allocation_set = false;
    auto status = [&]() -> absl::Status {
      constexpr auto get_event_status = [](const PjRtDeviceEventPtr& dep) {
        if (auto event_ref = dep.down_cast<BufferSequencingEvent>()) {
          if (auto* error = event_ref->event().GetErrorIfPresent()) {
            return *error;
          }
        }
        if (auto error = dep.GetErrorIfPresent()) {
          return *error;
        }
        return absl::OkStatus();
      };
      // Handle errors in remote async values.
      for (size_t i = 0; i < remote_dependencies.size(); ++i) {
        ABSL_RETURN_IF_ERROR(get_event_status(remote_dependencies[i]));
      }
      // Handle errors in pre-scheduling async values.
      for (size_t i = 0; i < dependencies.size(); ++i) {
        ABSL_RETURN_IF_ERROR(get_event_status(dependencies[i]));
      }

      bool copy_is_ready = false;
      if (local_device->num_ready_d2d_streams() > 0) {
        ABSL_ASSIGN_OR_RETURN(
            copy_is_ready,
            IsCopyReady(dependencies, control_deps, src_buffer, dst_raw_buffer,
                        wait_for_dst_allocation_on_host,
                        client->async_work_runner()));
      }
      se::Stream* stream = copy_is_ready
                               ? local_device->GetReadyCopyStream()
                               : local_device->GetDeviceToDeviceStream();

      // Wait for BufferSequencingEvent based dependencies and control_deps on
      // the stream. Errors on control_deps are intentionally ignored.
      for (PjRtDeviceEventSpan span : {PjRtDeviceEventSpan(dependencies),
                                       PjRtDeviceEventSpan(control_deps)}) {
        for (size_t i = 0; i < span.size(); ++i) {
          const PjRtDeviceEventPtr dep = span[i];
          if (auto event_ref = dep.down_cast<BufferSequencingEvent>()) {
            event_ref->WaitForEventOnStream(stream);
          } else if (dep) {
            xla::BlockUntilReady(dep);
          }
        }
      }

      ABSL_ASSIGN_OR_RETURN(
          EventPool::Handle event,
          local_device->event_pool().AllocateEvent(stream->parent()));

      if (allocation_event) {
        allocation_set = true;
        std::move(allocation_event)(absl::OkStatus());
      }

      auto* dst_cpp_buffer =
          dst_raw_buffer->down_cast<const PjRtStreamExecutorRawBuffer>();
      if (dst_cpp_buffer == nullptr) {
        return absl::InvalidArgumentError(
            "Destination buffer is not a StreamExecutor raw buffer");
      }
      auto dst_buffer = dst_cpp_buffer->device_buffer();
      auto dst_buffer_mem = dst_buffer->mem();
      ABSL_RETURN_IF_ERROR(client->WaitForAllocation(stream, *src_raw_buffer));
      if (wait_for_dst_allocation_on_host) {
        ABSL_RETURN_IF_ERROR(dst_allocation_event.status());
        if (*dst_allocation_event) {
          if (const absl::Status* error =
                  dst_allocation_event->GetErrorIfPresent()) {
            return *error;
          }
        }
      } else {
        ABSL_RETURN_IF_ERROR(client->WaitForAllocation(stream, *dst_raw_buffer));
      }
      if (dst_buffer_mem.size() > 0) {
        ABSL_RETURN_IF_ERROR(stream->MemcpyD2D(&dst_buffer_mem, src_buffer->mem(),
                                          dst_buffer_mem.size()));
      }
      client->ThenRecordEvent(usage_event, local_device, std::move(event),
                              stream);
      usage_event.AndThen([src_buffer, dst_raw_buffer]() {});
      return absl::OkStatus();
    }();
    if (!status.ok()) {
      client->SetEventAsError(usage_event, status);
      if (allocation_event && !allocation_set) {
        std::move(allocation_event)(status);
      }
      return;
    }
  };

  // An input's device is only known once it has been recorded on a stream,
  // which may not have happened yet. So first wait until all inputs are
  // recorded (below), then wait on the host for those from another device to
  // finish. `task` only waits on the GPU for inputs from this device.
  auto launch_task = [runner = client_->async_work_runner(),
                      executor = local_device_->executor(), host_wait,
                      dependencies = std::move(dependencies),
                      control_deps = std::move(control_deps),
                      task = std::move(task)]() mutable {
    struct SplitEvents {
      PjRtDeviceEventRefVector local;
      PjRtDeviceEventRefVector remote;
    };
    auto split_by_device = [&](PjRtDeviceEventRefVector events) {
      SplitEvents result;
      ConsumeEvents(std::move(events), [&](PjRtDeviceEventRef dep) {
        auto event_ref = dep.ptr().down_cast<BufferSequencingEvent>();
        bool is_remote = host_wait && event_ref &&
                         event_ref->event().IsConcrete() &&
                         event_ref->definition_stream() != nullptr &&
                         event_ref->definition_stream()->parent() != executor;
        (is_remote ? result.remote : result.local).push_back(std::move(dep));
      });
      return result;
    };
    SplitEvents deps = split_by_device(std::move(dependencies));
    SplitEvents control = split_by_device(std::move(control_deps));
    PjRtDeviceEventSpan remote_span(deps.remote);
    ScopedLauncher launcher(
        [task = std::move(task), local = std::move(deps.local),
         remote = std::move(deps.remote),
         local_control_deps = std::move(control.local)]() mutable {
          task(std::move(local), std::move(remote),
               std::move(local_control_deps));
        },
        runner);
    launcher.AddDependency(remote_span);
    launcher.AddDependency(control.remote);
  };

  {
    // `launch_task` is cheap, so run it inline; `task` still runs on the
    // runner.
    ScopedLauncher launcher(std::move(launch_task), /*executor=*/nullptr);
    for (PjRtDeviceEventSpan span : {deps_span, control_deps_span}) {
      for (size_t i = 0; i < span.size(); ++i) {
        const PjRtDeviceEventPtr dep = span[i];
        if (auto event_ref = dep.down_cast<BufferSequencingEvent>()) {
          launcher.AddDependency(event_ref->event().GetAsyncValue());
        } else {
          launcher.AddDependency(dep);
        }
      }
    }
    if (dst_allocation_av != nullptr) {
      launcher.AddDependency(dst_allocation_av.get());
    }
  }

  definition_event_promise.Set(PjRtDeviceEventRef(usage_event));
  src_usage_event_promise.Set(PjRtDeviceEventRef(std::move(usage_event)));
}

}  // namespace xla
