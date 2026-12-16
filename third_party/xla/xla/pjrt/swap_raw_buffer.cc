/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/pjrt/swap_raw_buffer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/cpu_event.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/device_event_utils.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/raw_pjrt_client.h"
#include "xla/pjrt/strided_gather.h"
#include "xla/runtime/device_id.h"
#include "xla/tsl/concurrency/async_value.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"

namespace xla {
namespace {

// Maximum and minimum power-of-two chunk sizes used for chunked allocations in
// SwapMemorySpace. Buffers are allocated as 8 MiB chunks, followed by
// decreasing power-of-two tail chunks down to 2 MiB, plus an exact-size final
// remainder chunk (< 2 MiB) if any.
constexpr size_t kSwapMaxChunkSizeBytes = 8 * 1024 * 1024;
constexpr size_t kSwapMinChunkSizeBytes = 2 * 1024 * 1024;
static_assert(kSwapMinChunkSizeBytes > 0 &&
              (kSwapMinChunkSizeBytes & (kSwapMinChunkSizeBytes - 1)) == 0);
static_assert(kSwapMinChunkSizeBytes <= kSwapMaxChunkSizeBytes &&
              (kSwapMaxChunkSizeBytes & (kSwapMaxChunkSizeBytes - 1)) == 0);

size_t CountSwapChunks(size_t total_bytes) {
  size_t num_chunks = total_bytes / kSwapMaxChunkSizeBytes;
  size_t remaining = total_bytes % kSwapMaxChunkSizeBytes;
  for (size_t chunk_bytes = kSwapMaxChunkSizeBytes / 2;
       chunk_bytes >= kSwapMinChunkSizeBytes; chunk_bytes /= 2) {
    if (remaining >= chunk_bytes) {
      ++num_chunks;
      remaining -= chunk_bytes;
    }
  }
  if (remaining > 0) {
    ++num_chunks;
  }
  return num_chunks;
}

// Returns `{chunk_index, offset_in_chunk}` for `abs_offset` within `chunks`.
std::pair<size_t, size_t> LocateChunk(
    absl::Span<const SwapChunkStorage::Chunk> chunks, size_t abs_offset) {
  size_t chunk_index = abs_offset / kSwapMaxChunkSizeBytes;
  size_t offset_in_chunk = abs_offset % kSwapMaxChunkSizeBytes;
  // Advance past any subdivided power-of-two tail chunks (< 8 MiB).
  while (chunk_index < chunks.size() &&
         offset_in_chunk >= chunks[chunk_index].size) {
    offset_in_chunk -= chunks[chunk_index].size;
    ++chunk_index;
  }
  return {chunk_index, offset_in_chunk};
}

// Iterates over the sub-ranges of `storage` covering `[abs_offset, abs_offset +
// size)`, invoking `fn(uint8_t* chunk_ptr, int64_t rel_offset, int64_t bytes)`.
template <typename Fn>
void ForEachChunkSpan(const SwapChunkStorage& storage, int64_t abs_offset,
                      int64_t size, Fn&& fn) {
  if (size <= 0) {
    return;
  }
  CHECK_GE(abs_offset, 0);
  absl::Span<const SwapChunkStorage::Chunk> chunks = storage.chunks();
  auto [chunk_index, offset_in_chunk] = LocateChunk(chunks, abs_offset);
  int64_t remaining = size;
  int64_t rel_offset = 0;
  while (remaining > 0) {
    CHECK_LT(chunk_index, chunks.size());
    const SwapChunkStorage::Chunk& chunk = chunks[chunk_index];
    CHECK_LT(offset_in_chunk, chunk.size);
    const size_t available = chunk.size - offset_in_chunk;
    const size_t copy_bytes = std::min<size_t>(available, remaining);
    fn(chunk.data.get() + offset_in_chunk, rel_offset, copy_bytes);
    rel_offset += copy_bytes;
    remaining -= copy_bytes;
    ++chunk_index;
    offset_in_chunk = 0;
  }
}

// Builds contiguous chunk descriptors covering `[abs_offset, abs_offset +
// byte_size)` in `storage`, with `device_offset` starting at 0 (relative to
// `abs_offset`).
template <typename ChunkT>
absl::InlinedVector<ChunkT, 8> BuildDeviceChunks(
    const SwapChunkStorage& storage, int64_t abs_offset, size_t byte_size) {
  absl::InlinedVector<ChunkT, 8> chunks;
  ForEachChunkSpan(
      storage, abs_offset, byte_size,
      [&chunks](uint8_t* chunk_ptr, int64_t rel_offset, int64_t copy_bytes) {
        using SpanT = decltype(ChunkT::data);
        ChunkT chunk = {
            .data = SpanT(chunk_ptr, copy_bytes),
            .device_offset = rel_offset,
        };
        chunks.push_back(chunk);
      });
  return chunks;
}

void CopyHostToChunks(const void* src, const SwapChunkStorage& dst_storage,
                      int64_t dst_abs_offset, int64_t size) {
  const uint8_t* src_bytes = static_cast<const uint8_t*>(src);
  ForEachChunkSpan(
      dst_storage, dst_abs_offset, size,
      [src_bytes](uint8_t* chunk_ptr, int64_t rel_offset, int64_t copy_bytes) {
        std::memcpy(chunk_ptr, src_bytes + rel_offset, copy_bytes);
      });
}

void CopyChunksToHost(const SwapChunkStorage& src_storage,
                      int64_t src_abs_offset, void* dst, int64_t size) {
  uint8_t* dst_bytes = static_cast<uint8_t*>(dst);
  ForEachChunkSpan(
      src_storage, src_abs_offset, size,
      [dst_bytes](uint8_t* chunk_ptr, int64_t rel_offset, int64_t copy_bytes) {
        std::memcpy(dst_bytes + rel_offset, chunk_ptr, copy_bytes);
      });
}

void CopyChunksToChunks(const SwapChunkStorage& src_storage,
                        int64_t src_abs_offset,
                        const SwapChunkStorage& dst_storage,
                        int64_t dst_abs_offset, int64_t size) {
  ForEachChunkSpan(
      src_storage, src_abs_offset, size,
      [&dst_storage, dst_abs_offset](uint8_t* src_chunk_ptr, int64_t rel_offset,
                                     int64_t copy_bytes) {
        CopyHostToChunks(src_chunk_ptr, dst_storage,
                         dst_abs_offset + rel_offset, copy_bytes);
      });
}

// Shared implementation for `SwapRawBuffer::CopyRawHostToDeviceAndReturnEvent`
// and `CopyRawDeviceToHostAndReturnEvent`.
template <typename CopyFn>
absl::StatusOr<PjRtDeviceEventRef> CopyRawAndReturnEvent(
    tsl::RCReference<SwapRawBuffer> self, int64_t offset, int64_t transfer_size,
    PjRtDeviceEventRefVector dependencies, AsyncWorkRunner* async_work_runner,
    CopyFn copy_fn) {
  ABSL_RETURN_IF_ERROR(self->ValidateSlice(offset, transfer_size));
  tsl::AsyncValueRef<CpuEvent> event =
      tsl::MakeUnconstructedAsyncValueRef<CpuEvent>();
  ExecuteWhenReady(PjRtDeviceEventSpan(dependencies), async_work_runner,
                   [self = std::move(self), offset, transfer_size,
                    dependencies = dependencies, event,
                    copy_fn = std::move(copy_fn)]() mutable {
                     if (absl::Status dep_status = GetErrors(dependencies);
                         !dep_status.ok()) {
                       event.SetError(std::move(dep_status));
                       return;
                     }
                     if (transfer_size > 0) {
                       copy_fn(self->storage(), self->slice_offset() + offset,
                               transfer_size);
                     }
                     event.emplace();
                   });
  return PjRtDeviceEventRef(std::move(event));
}

// Joins per-chunk device events into a single event on `memory_space`. If
// `partial_error` is non-OK, waits for any already-launched `events` to finish
// before surfacing `partial_error` so in-flight DMAs cannot outlive buffers.
absl::StatusOr<PjRtDeviceEventRef> JoinChunkEvents(
    PjRtMemorySpace* memory_space,
    absl::InlinedVector<PjRtDeviceEventRef, 8> events,
    absl::Status partial_error = absl::OkStatus()) {
  auto* common_client =
      absl::down_cast<CommonPjRtClient*>(memory_space->client());
  if (events.empty()) {
    if (!partial_error.ok()) {
      return partial_error;
    }
    PjRtDeviceEventPromiseRef promise;
    PjRtDeviceEventRef ready_event;
    ABSL_ASSIGN_OR_RETURN(
        std::tie(promise, ready_event),
        common_client->CreateLinkedEventPromise(memory_space, "CopyChunks"));
    promise.SetReady();
    return ready_event;
  }
  if (partial_error.ok() && events.size() == 1) {
    return std::move(events[0]);
  }

  // Copy dependency refs before moving `events` into the lambda capture so
  // argument evaluation order cannot pass an empty moved-from span.
  absl::InlinedVector<PjRtDeviceEventRef, 8> deps = events;
  PjRtDeviceEventPromiseRef promise;
  PjRtDeviceEventRef combined_event;
  ABSL_ASSIGN_OR_RETURN(
      std::tie(promise, combined_event),
      common_client->CreateLinkedEventPromise(memory_space, "CopyChunks"));
  if (common_client->event_tracking_enabled()) {
    common_client->AddEventDependencies(memory_space, promise.event(), events);
  }
  ExecuteWhenReady(
      absl::MakeConstSpan(deps), common_client->async_work_runner(),
      [promise = std::move(promise), events = std::move(events),
       partial_error = std::move(partial_error)]() mutable {
        if (!partial_error.ok()) {
          promise.SetError(std::move(partial_error));
        } else if (absl::Status status = GetErrors(events); !status.ok()) {
          promise.SetError(std::move(status));
        } else {
          promise.SetReady();
        }
      });
  return combined_event;
}

void SignalAllocationEventWhenReady(
    AsyncWorkRunner* async_work_runner, const absl::Status& launch_status,
    PjRtDeviceEventRefVector transfer_dependency_events,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  if (!allocation_event) {
    return;
  }
  if (!launch_status.ok()) {
    std::move(allocation_event)(launch_status);
    return;
  }
  if (transfer_dependency_events.empty()) {
    std::move(allocation_event)(absl::OkStatus());
    return;
  }
  ExecuteWhenReady(
      PjRtDeviceEventSpan(transfer_dependency_events), async_work_runner,
      [allocation_event = std::move(allocation_event),
       transfer_dependency_events = transfer_dependency_events]() mutable {
        std::move(allocation_event)(GetErrors(transfer_dependency_events));
      });
}

void CompleteCopyWithEvent(absl::StatusOr<PjRtDeviceEventRef> transfer_event,
                           tsl::RCReference<SwapRawBuffer> swap_buf,
                           PjRtRawBufferRef peer_raw_buffer,
                           PjRtDeviceEventPromiseRef primary_promise,
                           PjRtDeviceEventPromiseRef secondary_promise) {
  if (!transfer_event.ok()) {
    primary_promise.SetError(transfer_event.status());
    secondary_promise.SetError(transfer_event.status());
    return;
  }
  PjRtDeviceEventRef event = *std::move(transfer_event);
  PjRtDeviceEventRef event_copy = event;
  event.AndThen([swap_buf = std::move(swap_buf),
                 peer_raw_buffer = std::move(peer_raw_buffer),
                 secondary_promise = std::move(secondary_promise),
                 ev = std::move(event_copy)]() {
    if (std::optional<absl::Status> error = ev.GetErrorIfPresent()) {
      secondary_promise.SetError(std::move(*error));
    } else {
      secondary_promise.SetReady();
    }
  });
  primary_promise.Set(std::move(event));
}

template <typename ChunkT, typename TransferOneFn>
absl::StatusOr<PjRtDeviceEventRef> CopyChunksWithEvents(
    PjRtMemorySpace* memory_space, absl::Span<const ChunkT> chunks,
    TransferOneFn transfer_one) {
  absl::InlinedVector<PjRtDeviceEventRef, 8> chunk_events;
  chunk_events.reserve(chunks.size());
  for (const ChunkT& chunk : chunks) {
    absl::StatusOr<PjRtDeviceEventRef> ev = transfer_one(chunk);
    if (!ev.ok()) {
      return JoinChunkEvents(memory_space, std::move(chunk_events),
                             ev.status());
    }
    chunk_events.push_back(*std::move(ev));
  }
  return JoinChunkEvents(memory_space, std::move(chunk_events));
}

void NotifySliceCopyError(
    PjRtDeviceEventPromiseRef& definition_event_promise,
    PjRtDeviceEventPromiseRef& src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&>& allocation_event,
    const absl::Status& status) {
  if (allocation_event) {
    std::move(allocation_event)(status);
  }
  if (definition_event_promise) {
    definition_event_promise.SetError(status);
  }
  if (src_usage_event_promise) {
    src_usage_event_promise.SetError(status);
  }
}

// Schedules a strided slice copy between `strided_buf` (indexed by `gather`)
// and `compact_slice_raw_buffer` (a compact buffer of size
// `gather.num_chunks() * gather.chunk_size()`), invoking `copy_chunk_fn` for
// each gathered chunk once `transfer_dependency_events` are ready.
template <typename CopyChunkFn>
void ScheduleStridedSliceCopy(
    PjRtDeviceEventRefVector transfer_dependency_events,
    AsyncWorkRunner* async_work_runner,
    tsl::RCReference<SwapRawBuffer> strided_buf,
    PjRtRawBufferRef compact_slice_raw_buffer, const StridedGather& gather,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event,
    CopyChunkFn copy_chunk_fn) {
  if (compact_slice_raw_buffer == nullptr) {
    NotifySliceCopyError(
        definition_event_promise, src_usage_event_promise, allocation_event,
        absl::InvalidArgumentError(
            "Swap slice operation requires a non-null compact slice buffer."));
    return;
  }
  if (compact_slice_raw_buffer->c_memory_space() !=
      strided_buf->c_memory_space()) {
    NotifySliceCopyError(
        definition_event_promise, src_usage_event_promise, allocation_event,
        absl::InvalidArgumentError(absl::StrFormat(
            "Swap slice operation requires source and destination to be in the "
            "same memory space (strided: %p, compact_slice: %p).",
            strided_buf->c_memory_space(),
            compact_slice_raw_buffer->c_memory_space())));
    return;
  }
  if (absl::Status status =
          gather.ValidateBounds(strided_buf->GetOnDeviceSizeInBytes());
      !status.ok()) {
    NotifySliceCopyError(definition_event_promise, src_usage_event_promise,
                         allocation_event, status);
    return;
  }
  const int64_t slice_size = gather.num_chunks() * gather.chunk_size();
  if (compact_slice_raw_buffer->GetOnDeviceSizeInBytes() < slice_size) {
    NotifySliceCopyError(
        definition_event_promise, src_usage_event_promise, allocation_event,
        absl::InvalidArgumentError(absl::StrFormat(
            "Swap slice buffer is smaller than gather slice size "
            "(buffer_bytes: %zu, slice_bytes: %d).",
            compact_slice_raw_buffer->GetOnDeviceSizeInBytes(), slice_size)));
    return;
  }

  auto* compact_slice_swap =
      compact_slice_raw_buffer->down_cast<SwapRawBuffer>();
  CHECK_NE(compact_slice_swap, nullptr);

  PjRtDeviceEventSpan events_span(transfer_dependency_events);
  ExecuteWhenReady(
      events_span, async_work_runner,
      [strided_buf = std::move(strided_buf),
       compact_slice_buf = tsl::FormRef(compact_slice_swap), gather,
       definition_event_promise = std::move(definition_event_promise),
       src_usage_event_promise = std::move(src_usage_event_promise),
       allocation_event = std::move(allocation_event),
       transfer_dependency_events = std::move(transfer_dependency_events),
       copy_chunk_fn = std::move(copy_chunk_fn)]() mutable {
        if (absl::Status dep_status = GetErrors(transfer_dependency_events);
            !dep_status.ok()) {
          NotifySliceCopyError(definition_event_promise,
                               src_usage_event_promise, allocation_event,
                               dep_status);
          return;
        }
        if (allocation_event) {
          std::move(allocation_event)(absl::OkStatus());
        }
        int64_t compact_offset = 0;
        for (const StridedGather::Chunk& chunk : gather.chunks()) {
          copy_chunk_fn(*strided_buf, *compact_slice_buf, chunk,
                        compact_offset);
          compact_offset += chunk.size;
        }
        if (src_usage_event_promise) {
          src_usage_event_promise.SetReady();
        }
        if (definition_event_promise) {
          definition_event_promise.SetReady();
        }
      });
}

}  // namespace

absl::StatusOr<SwapChunkStorage> SwapChunkStorage::Allocate(
    size_t total_bytes, HostMemoryAllocator* allocator, int numa_node,
    std::optional<LocalDeviceId> local_device_id) {
  if (allocator == nullptr) {
    return absl::FailedPreconditionError(
        "HostMemoryAllocator is not initialized for swap memory space.");
  }
  if (total_bytes == 0) {
    return SwapChunkStorage(/*total_bytes=*/0, /*chunks=*/{});
  }

  const size_t num_full_chunks = total_bytes / kSwapMaxChunkSizeBytes;
  size_t remaining_bytes = total_bytes % kSwapMaxChunkSizeBytes;
  const size_t total_chunks = CountSwapChunks(total_bytes);

  HostMemoryAllocator::AllocateOptions alloc_options = {
      .numa_node = numa_node,
      .local_device_id = local_device_id,
  };

  std::vector<Chunk> chunks;
  chunks.reserve(total_chunks);
  auto allocate_chunk = [&](size_t chunk_bytes) -> absl::Status {
    HostMemoryAllocator::OwnedPtr ptr =
        allocator->Allocate(chunk_bytes, alloc_options);
    if (ptr == nullptr) {
      return absl::ResourceExhaustedError(absl::StrFormat(
          "Failed to allocate swap chunk %zu of %zu (chunk_bytes: %zu, "
          "total_bytes: %zu).",
          chunks.size(), total_chunks, chunk_bytes, total_bytes));
    }
    chunks.push_back(Chunk{
        .data = std::move(ptr),
        .size = chunk_bytes,
    });
    return absl::OkStatus();
  };

  for (size_t i = 0; i < num_full_chunks; ++i) {
    ABSL_RETURN_IF_ERROR(allocate_chunk(kSwapMaxChunkSizeBytes));
  }
  for (size_t chunk_bytes = kSwapMaxChunkSizeBytes / 2;
       chunk_bytes >= kSwapMinChunkSizeBytes; chunk_bytes /= 2) {
    if (remaining_bytes >= chunk_bytes) {
      ABSL_RETURN_IF_ERROR(allocate_chunk(chunk_bytes));
      remaining_bytes -= chunk_bytes;
    }
  }
  if (remaining_bytes > 0) {
    ABSL_RETURN_IF_ERROR(allocate_chunk(remaining_bytes));
  }

  return SwapChunkStorage(total_bytes, std::move(chunks));
}

SwapChunkStorage::SwapChunkStorage(size_t total_bytes,
                                   std::vector<Chunk> chunks)
    : total_bytes_(total_bytes), chunks_(std::move(chunks)) {}

absl::StatusOr<PjRtRawBufferRef> SwapRawBuffer::Allocate(
    PjRtRawClient* raw_client, PJRT_Memory* memory_space,
    size_t on_device_bytes_count) {
  const LocalDeviceId local_device_id(memory_space->local_device_id);
  PjRtHostMemoryAllocatorInterface* c_alloc =
      raw_client->c_host_memory_allocator();
  PjRtAsyncWorkRunnerInterface* c_runner = raw_client->c_async_work_runner();
  ABSL_ASSIGN_OR_RETURN(
      tsl::RCReference<SwapRawBuffer> buffer,
      Allocate(memory_space, on_device_bytes_count,
               c_alloc ? c_alloc->AsHostMemoryAllocator() : nullptr,
               raw_client->GetNumaNode(local_device_id), local_device_id,
               c_runner ? c_runner->AsAsyncWorkRunner() : nullptr));
  return PjRtRawBufferRef(std::move(buffer));
}

absl::StatusOr<tsl::RCReference<SwapRawBuffer>> SwapRawBuffer::Allocate(
    PJRT_Memory* memory_space, size_t on_device_bytes_count,
    HostMemoryAllocator* allocator, int numa_node,
    std::optional<LocalDeviceId> local_device_id,
    AsyncWorkRunner* async_work_runner) {
  ABSL_ASSIGN_OR_RETURN(SwapChunkStorage storage,
                   SwapChunkStorage::Allocate(on_device_bytes_count, allocator,
                                              numa_node, local_device_id));
  return tsl::MakeRef<SwapRawBuffer>(
      memory_space,
      tsl::MakeAvailableAsyncValueRef<SwapChunkStorage>(std::move(storage)),
      /*slice_offset=*/0, on_device_bytes_count, async_work_runner);
}

SwapRawBuffer::SwapRawBuffer(PJRT_Memory* memory_space,
                             tsl::AsyncValueRef<SwapChunkStorage> storage,
                             int64_t slice_offset, size_t byte_size,
                             AsyncWorkRunner* async_work_runner)
    : memory_space_(memory_space),
      storage_(std::move(storage)),
      slice_offset_(slice_offset),
      byte_size_(byte_size),
      async_work_runner_(async_work_runner) {
  CHECK(storage_.IsConcrete());
}

absl::Status SwapRawBuffer::ValidateSlice(int64_t offset,
                                          int64_t slice_size) const {
  const int64_t buffer_size = byte_size_;
  if (offset < 0 || slice_size < 0 || offset > buffer_size ||
      buffer_size - offset < slice_size) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Invalid slice of swap buffer (buffer_size: %d, offset: %d, "
        "slice_size: %d).",
        buffer_size, offset, slice_size));
  }
  return absl::OkStatus();
}

std::optional<absl::Span<uint8_t>> SwapRawBuffer::GetContiguousSpan(
    int64_t offset, int64_t size) {
  if (!ValidateSlice(offset, size).ok()) {
    return std::nullopt;
  }
  if (size == 0) {
    return absl::Span<uint8_t>();
  }
  const absl::Span<const SwapChunkStorage::Chunk> chunks = storage_->chunks();
  auto [chunk_index, offset_in_chunk] =
      LocateChunk(chunks, slice_offset_ + offset);
  CHECK_LT(chunk_index, chunks.size());
  const SwapChunkStorage::Chunk& chunk = chunks[chunk_index];
  if (chunk.size - offset_in_chunk < size) {
    return std::nullopt;
  }
  return absl::Span<uint8_t>(chunk.data.get() + offset_in_chunk, size);
}

absl::Status SwapRawBuffer::CopyFromHostSync(const void* src, int64_t offset,
                                             int64_t size) {
  ABSL_RETURN_IF_ERROR(ValidateSlice(offset, size));
  if (size > 0) {
    CopyHostToChunks(src, *storage_, slice_offset_ + offset, size);
  }
  return absl::OkStatus();
}

absl::Status SwapRawBuffer::CopyToHostSync(void* dst, int64_t offset,
                                           int64_t size) const {
  ABSL_RETURN_IF_ERROR(ValidateSlice(offset, size));
  if (size > 0) {
    CopyChunksToHost(*storage_, slice_offset_ + offset, dst, size);
  }
  return absl::OkStatus();
}

absl::StatusOr<PjRtRawBufferRef> SwapRawBuffer::Slice(int64_t offset,
                                                      int64_t size) {
  ABSL_RETURN_IF_ERROR(ValidateSlice(offset, size));
  return tsl::MakeRef<SwapRawBuffer>(memory_space_, storage_,
                                     slice_offset_ + offset, size,
                                     async_work_runner_);
}

absl::StatusOr<PjRtDeviceEventRef>
SwapRawBuffer::CopyRawHostToDeviceAndReturnEvent(
    const void* src, int64_t offset, int64_t transfer_size,
    PjRtDeviceEventRefVector dependencies) {
  return CopyRawAndReturnEvent(
      tsl::FormRef(this), offset, transfer_size, std::move(dependencies),
      async_work_runner_,
      [src](const SwapChunkStorage& storage, int64_t abs_offset, int64_t size) {
        CopyHostToChunks(src, storage, abs_offset, size);
      });
}

absl::StatusOr<PjRtDeviceEventRef>
SwapRawBuffer::CopyRawDeviceToHostAndReturnEvent(
    void* dst, int64_t offset, int64_t transfer_size,
    PjRtDeviceEventRefVector dependencies) {
  return CopyRawAndReturnEvent(
      tsl::FormRef(this), offset, transfer_size, std::move(dependencies),
      async_work_runner_,
      [dst](const SwapChunkStorage& storage, int64_t abs_offset, int64_t size) {
        CopyChunksToHost(storage, abs_offset, dst, size);
      });
}

absl::StatusOr<PjRtDeviceEventRef> SwapRawBuffer::MakeAllocationReadyEvent() {
  return PjRtDeviceEventRef(tsl::MakeAvailableAsyncValueRef<CpuEvent>());
}

void SwapRawBuffer::CopyTo(
    PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  ScheduleCopyTo(/*transfer_dependency_events=*/{}, std::move(dst_raw_buffer),
                 std::move(definition_event_promise),
                 std::move(src_usage_event_promise),
                 std::move(allocation_event));
}

void SwapRawBuffer::ScheduleCopyTo(
    PjRtDeviceEventRefVector transfer_dependency_events,
    PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  if (dst_raw_buffer != nullptr &&
      byte_size_ == dst_raw_buffer->GetOnDeviceSizeInBytes()) {
    if (auto* common_dst =
            dst_raw_buffer->down_cast<CommonPjRtRawBufferImpl>()) {
      absl::InlinedVector<HostToDeviceChunk, 8> chunks =
          BuildDeviceChunks<HostToDeviceChunk>(storage(), slice_offset_,
                                               byte_size_);
      if (std::optional<absl::StatusOr<PjRtDeviceEventRef>> maybe_h2d_event =
              common_dst->CopyChunksFromHostToDeviceAndReturnEvent(
                  chunks, transfer_dependency_events);
          maybe_h2d_event.has_value()) {
        SignalAllocationEventWhenReady(
            async_work_runner_, maybe_h2d_event->status(),
            std::move(transfer_dependency_events), std::move(allocation_event));
        CompleteCopyWithEvent(*std::move(maybe_h2d_event), tsl::FormRef(this),
                              std::move(dst_raw_buffer),
                              std::move(definition_event_promise),
                              std::move(src_usage_event_promise));
        return;
      }
    }
  }
  ExecuteWhenReady(
      PjRtDeviceEventSpan(transfer_dependency_events), async_work_runner_,
      [src_buf = tsl::FormRef(this), dst_raw_buffer = std::move(dst_raw_buffer),
       definition_event_promise = std::move(definition_event_promise),
       src_usage_event_promise = std::move(src_usage_event_promise),
       allocation_event = std::move(allocation_event),
       transfer_dependency_events = transfer_dependency_events]() mutable {
        auto fail = [&](absl::Status status) {
          if (allocation_event) {
            std::move(allocation_event)(status);
          }
          definition_event_promise.SetError(status);
          src_usage_event_promise.SetError(status);
        };

        if (absl::Status dep_status = GetErrors(transfer_dependency_events);
            !dep_status.ok()) {
          fail(std::move(dep_status));
          return;
        }
        if (src_buf->byte_size_ != dst_raw_buffer->GetOnDeviceSizeInBytes()) {
          fail(absl::InvalidArgumentError(absl::StrFormat(
              "Size mismatch in SwapRawBuffer::ScheduleCopyTo (src_bytes: %zu, "
              "dst_bytes: %zu).",
              src_buf->byte_size_, dst_raw_buffer->GetOnDeviceSizeInBytes())));
          return;
        }
        if (allocation_event) {
          std::move(allocation_event)(absl::OkStatus());
        }

        if (auto* dst_swap = dst_raw_buffer->down_cast<SwapRawBuffer>()) {
          CopyChunksToChunks(src_buf->storage(), src_buf->slice_offset_,
                             dst_swap->storage(), dst_swap->slice_offset_,
                             src_buf->byte_size_);
          definition_event_promise.SetReady();
          src_usage_event_promise.SetReady();
          return;
        }

        if (void* dst_host_ptr = dst_raw_buffer->GetHostPointer();
            dst_host_ptr != nullptr) {
          CopyChunksToHost(src_buf->storage(), src_buf->slice_offset_,
                           dst_host_ptr, src_buf->byte_size_);
          definition_event_promise.SetReady();
          src_usage_event_promise.SetReady();
          return;
        }

        absl::InlinedVector<HostToDeviceChunk, 8> chunks =
            BuildDeviceChunks<HostToDeviceChunk>(src_buf->storage(),
                                                 src_buf->slice_offset_,
                                                 src_buf->byte_size_);
        absl::StatusOr<PjRtDeviceEventRef> h2d_event = CopyChunksWithEvents(
            dst_raw_buffer->memory_space(), absl::MakeConstSpan(chunks),
            [&](const HostToDeviceChunk& chunk) {
              return dst_raw_buffer->CopyRawHostToDeviceAndReturnEvent(
                  chunk.data.data(), chunk.device_offset, chunk.data.size());
            });
        CompleteCopyWithEvent(std::move(h2d_event), std::move(src_buf),
                              std::move(dst_raw_buffer),
                              std::move(definition_event_promise),
                              std::move(src_usage_event_promise));
      });
}

void SwapRawBuffer::ScheduleCopyFrom(
    PjRtDeviceEventRefVector transfer_dependency_events,
    PjRtRawBufferRef src_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  if (src_raw_buffer != nullptr &&
      byte_size_ == src_raw_buffer->GetOnDeviceSizeInBytes()) {
    if (auto* common_src =
            src_raw_buffer->down_cast<CommonPjRtRawBufferImpl>()) {
      absl::InlinedVector<DeviceToHostChunk, 8> chunks =
          BuildDeviceChunks<DeviceToHostChunk>(storage(), slice_offset_,
                                               byte_size_);
      if (std::optional<absl::StatusOr<PjRtDeviceEventRef>> maybe_d2h_event =
              common_src->CopyChunksFromDeviceToHostAndReturnEvent(
                  chunks, transfer_dependency_events);
          maybe_d2h_event.has_value()) {
        SignalAllocationEventWhenReady(
            async_work_runner_, maybe_d2h_event->status(),
            std::move(transfer_dependency_events), std::move(allocation_event));
        CompleteCopyWithEvent(*std::move(maybe_d2h_event), tsl::FormRef(this),
                              std::move(src_raw_buffer),
                              std::move(src_usage_event_promise),
                              std::move(definition_event_promise));
        return;
      }
    }
  }
  ExecuteWhenReady(
      PjRtDeviceEventSpan(transfer_dependency_events), async_work_runner_,
      [dst_buf = tsl::FormRef(this), src_raw_buffer = std::move(src_raw_buffer),
       definition_event_promise = std::move(definition_event_promise),
       src_usage_event_promise = std::move(src_usage_event_promise),
       allocation_event = std::move(allocation_event),
       transfer_dependency_events = transfer_dependency_events]() mutable {
        auto fail = [&](absl::Status status) {
          if (allocation_event) {
            std::move(allocation_event)(status);
          }
          definition_event_promise.SetError(status);
          src_usage_event_promise.SetError(status);
        };

        if (absl::Status dep_status = GetErrors(transfer_dependency_events);
            !dep_status.ok()) {
          fail(std::move(dep_status));
          return;
        }
        if (dst_buf->byte_size_ != src_raw_buffer->GetOnDeviceSizeInBytes()) {
          fail(absl::InvalidArgumentError(absl::StrFormat(
              "Size mismatch in SwapRawBuffer::ScheduleCopyFrom (src_bytes: "
              "%zu, dst_bytes: %zu).",
              src_raw_buffer->GetOnDeviceSizeInBytes(), dst_buf->byte_size_)));
          return;
        }
        if (allocation_event) {
          std::move(allocation_event)(absl::OkStatus());
        }

        if (auto* src_swap = src_raw_buffer->down_cast<SwapRawBuffer>()) {
          CopyChunksToChunks(src_swap->storage(), src_swap->slice_offset_,
                             dst_buf->storage(), dst_buf->slice_offset_,
                             dst_buf->byte_size_);
          definition_event_promise.SetReady();
          src_usage_event_promise.SetReady();
          return;
        }

        if (void* src_host_ptr = src_raw_buffer->GetHostPointer();
            src_host_ptr != nullptr) {
          CopyHostToChunks(src_host_ptr, dst_buf->storage(),
                           dst_buf->slice_offset_, dst_buf->byte_size_);
          definition_event_promise.SetReady();
          src_usage_event_promise.SetReady();
          return;
        }

        absl::InlinedVector<DeviceToHostChunk, 8> chunks =
            BuildDeviceChunks<DeviceToHostChunk>(dst_buf->storage(),
                                                 dst_buf->slice_offset_,
                                                 dst_buf->byte_size_);
        absl::StatusOr<PjRtDeviceEventRef> d2h_event = CopyChunksWithEvents(
            src_raw_buffer->memory_space(), absl::MakeConstSpan(chunks),
            [&](const DeviceToHostChunk& chunk) {
              return src_raw_buffer->CopyRawDeviceToHostAndReturnEvent(
                  chunk.data.data(), chunk.device_offset, chunk.data.size());
            });
        CompleteCopyWithEvent(std::move(d2h_event), std::move(dst_buf),
                              std::move(src_raw_buffer),
                              std::move(src_usage_event_promise),
                              std::move(definition_event_promise));
      });
}

void SwapRawBuffer::ScheduleCopySliceTo(
    PjRtDeviceEventRefVector transfer_dependency_events,
    const StridedGather& gather, PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  ScheduleStridedSliceCopy(
      std::move(transfer_dependency_events), async_work_runner_,
      tsl::FormRef(this), std::move(dst_raw_buffer), gather,
      std::move(definition_event_promise), std::move(src_usage_event_promise),
      std::move(allocation_event),
      [](const SwapRawBuffer& src, const SwapRawBuffer& dst,
         const StridedGather::Chunk& chunk, int64_t compact_offset) {
        CopyChunksToChunks(src.storage(), src.slice_offset() + chunk.offset,
                           dst.storage(), dst.slice_offset() + compact_offset,
                           chunk.size);
      });
}

void SwapRawBuffer::ScheduleUpdateSlice(
    PjRtDeviceEventRefVector transfer_dependency_events,
    const StridedGather& gather, PjRtRawBufferRef src_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise) {
  ScheduleStridedSliceCopy(
      std::move(transfer_dependency_events), async_work_runner_,
      tsl::FormRef(this), std::move(src_raw_buffer), gather,
      std::move(definition_event_promise), std::move(src_usage_event_promise),
      /*allocation_event=*/{},
      [](const SwapRawBuffer& dst, const SwapRawBuffer& src,
         const StridedGather::Chunk& chunk, int64_t compact_offset) {
        CopyChunksToChunks(src.storage(), src.slice_offset() + compact_offset,
                           dst.storage(), dst.slice_offset() + chunk.offset,
                           chunk.size);
      });
}

}  // namespace xla
