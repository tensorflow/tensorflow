/* Copyright 2017 The OpenXLA Authors.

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

// Implementation notes:
//
// Asynchronous execution:
// -----------------------
//
// Computations and host-to-device transfers do not need to block the host
// waiting for the operation to complete but instead return control to the host
// immediately. This allows client logic to overlap with device-side
// computation.
//
// For a good user experience, we must be careful only to enqueue operations
// that are unlikely to fail; as a rule error checking must be done eagerly
// before returning control to the client.
//
// The degree to which the client can enqueue operations ahead of the client
// is limited by a semaphore. There are at two modes: asynchronous, where we
// allow the client to enqueue up to 32 executions ahead of the device, and
// synchronous, where we limit the client to having one enqueued operation at
// a time. The value of 32 is arbitrary.
//
// Even in asynchronous mode, it is important that we do not permit
// unbounded queue-ahead. Firstly it is problematic when the user does something
// like the following in Python:
// %timeit run_computation()
// To the timeit logic, op() appears to be extremely cheap since it is deferring
// all of its real work and not blocking, and so the %timeit will run op() many
// (e.g., 10000) times to get better timing resolution, even though in reality
// it may be expensive. Secondly, on CPU the allocator is synchronized with the
// head of the compute stream, and we allocate buffers for all of the enqueued
// programs without any reuse (unlike GPU). This means that the memory usage
// is proportional to the queue size.
//
// Multi-stream execution:
// -----------------------
//
// We use a multistream execution design, where different Streams are used for
// host-to-device transfers, device-to-host transfers, and compute. This allows
// us to overlap transfers on and off the device with computation.
//
// Synchronization between streams occurs via BufferSequencingEvents that
// describe when the contents of a logical buffer are known to be valid on
// a particular stream, and when a buffer's uses have all completed.
//
// Synchronous vs asynchronous deallocation:
// -----------------------------------------
//
// See the comment on LocalDeviceState::AllocationModel for a discussion of the
// different allocation semantics on CPU, GPU, and TPU.

#include "xla/pjrt/se/pjrt_stream_executor_client.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <typeindex>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "riegeli/bytes/cord_reader.h"
#include "riegeli/bytes/string_reader.h"
#include "riegeli/bytes/string_writer.h"
#include "xla/client/executable_build_options.h"
#include "xla/client/local_client.h"
#include "xla/executable_run_options.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/mlir_hlo/mhlo/transforms/passes.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/cpu/raw_buffer.h"
#include "xla/pjrt/cpu_event.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/device_event_utils.h"
#include "xla/pjrt/distributed/protocol.pb.h"
#include "xla/pjrt/dump/dump.h"
#include "xla/pjrt/dynamic_shapes.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/infer_dispatch_info.h"
#include "xla/pjrt/layout_mode.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/metrics.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/profiling/device_time_measurement.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/raw_pjrt_client.h"
#include "xla/pjrt/se/buffer_sequencing_event.h"
#include "xla/pjrt/se/event_pool.h"
#include "xla/pjrt/se/local_device_state.h"
#include "xla/pjrt/se/se_raw_buffer.h"
#include "xla/pjrt/se/stream_executor_executable.h"
#include "xla/pjrt/se/stream_executor_pjrt_abi_version.h"
#include "xla/pjrt/se/tracked_device_buffer.h"
#include "xla/pjrt/semaphore.h"
#include "xla/pjrt/staging_buffer.h"
#include "xla/pjrt/swap_raw_buffer.h"
#include "xla/pjrt/thread_pool_async_work_runner.h"
#include "xla/pjrt/transpose.h"
#include "xla/pjrt/utils.h"
#include "xla/primitive_util.h"
#include "xla/runtime/device_id.h"
#include "xla/runtime/logical_device_id.h"
#include "xla/runtime/process_id.h"
#include "xla/service/compiler.h"
#include "xla/service/computation_layout.h"
#include "xla/service/dump.h"
#include "xla/service/executable.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/maybe_owning_device_address.h"
#include "xla/service/shaped_buffer.h"
#include "xla/service/transfer_manager.h"
#include "xla/shape.h"
#include "xla/shape_tree.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/abi/executable_abi_version.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/gpu/locality_domain_memory.h"
#include "xla/stream_executor/integrations/tf_allocator_adapter.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/util/split_proto/split_executable_and_options_writer.h"
#include "xla/util/split_proto/split_proto_reader.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/context.h"
#include "tsl/platform/fingerprint.h"
#include "tsl/platform/mem.h"
#include "tsl/profiler/lib/traceme.h"

namespace xla {

template <typename MemorySpaceKind>
static bool IsMemorySpaceKind(const PjRtMemorySpace* memory_space) {
  return memory_space->kind_id() == MemorySpaceKind::kKindId;
}

void PjRtStreamExecutorRawClient::ThenRecordEvent(
    BufferSequencingEventRef event, LocalDeviceState* local_device,
    EventPool::Handle device_event, se::Stream* stream) {
  local_device->event_pool().ThenRecordEvent(stream, device_event);
  event->SetSequencingEvent(std::move(device_event), stream);
  auto status = local_device->ThenExecuteCallback(
      stream, [event]() { event.SetStateConcrete(); },
      [event](absl::Status status) {
        event.SetError(event->AppendErrorContext(status));
      },
      "RecordEvent");
  if (!status.ok()) {
    event.SetError(event->AppendErrorContext(status));
  }
}

absl::Status PjRtStreamExecutorRawClient::AllocateAndRecordEvent(
    BufferSequencingEventRef event, LocalDeviceState* local_device,
    se::Stream* stream, absl::string_view tag,
    absl::AnyInvocable<void() &&> cleanup) {
  return local_device->AllocateAndRecordEvent(event, stream, tag,
                                              std::move(cleanup));
}

void PjRtStreamExecutorRawClient::SetEventAsError(
    BufferSequencingEventRef event, absl::Status s) {
  event->SetDefinedStatus(s);
  event.SetError(event->AppendErrorContext(s));
}

PjRtStreamExecutorMemorySpace::PjRtStreamExecutorMemorySpace(
    int id, PjRtDevice* device, absl::string_view kind, int kind_id)
    : id_(id),
      device_(device),
      kind_(kind),
      kind_id_(kind_id),
      capi_delegator_(this, device, kind_id) {
  to_string_ = absl::StrFormat("MEMORY_SPACE_%i", id_);
  debug_string_ = absl::StrFormat("PjRtStreamExecutorMemory(id=%i, device=%s)",
                                  id_, device_->DebugString());
}

const int PjRtStreamExecutorMemorySpace::kDefaultKindId = []() {
  uint32_t kind_id =
      tsl::Fingerprint32(PjRtStreamExecutorMemorySpace::kDefaultKind);
  return static_cast<int>(kind_id);
}();

absl::StatusOr<DeviceAssignment> DevicesToDeviceAssignment(
    absl::Span<const std::vector<PjRtDevice*>> devices) {
  if (devices.empty()) {
    return InvalidArgument(
        "Device assignment passed to Compile() must be non-empty.");
  }
  if (devices[0].empty()) {
    return InvalidArgument(
        "Device assignment passed to Compile() must have a nonzero number of "
        "partitions per replica; replica 0 had 0 partitions.");
  }
  DeviceAssignment xla_assignment(devices.size(), devices[0].size());
  for (int replica = 0; replica < devices.size(); ++replica) {
    if (devices[replica].size() != devices[0].size()) {
      return InvalidArgument(
          "Device assignment passed to Compile() has different numbers of "
          "partitions between replicas; %d partitions for replica %d versus %d "
          "partitions for replica 0.",
          devices[replica].size(), replica, devices[0].size());
    }
    for (int partition = 0; partition < devices[replica].size(); ++partition) {
      if (devices[0][0]->client()->platform_id() !=
          devices[replica][partition]->client()->platform_id()) {
        return InvalidArgument(
            "Device assignment passed to Compile() must have devices of a "
            "single kind, got %s for replica 0 partition 0 and %s for replica "
            "%d partition %d.",
            devices[0][0]->client()->platform_name(),
            devices[replica][partition]->client()->platform_name(), replica,
            partition);
      }
      xla_assignment(replica, partition) =
          devices[replica][partition]->global_device_id().value();
    }
  }
  return xla_assignment;
}

class CpuAllocator : public tsl::Allocator {
 public:
  CpuAllocator() = default;

  std::string Name() override { return "cpu"; }

  void* AllocateRaw(size_t alignment, size_t num_bytes) override {
    return tsl::port::AlignedMalloc(num_bytes,
                                    static_cast<std::align_val_t>(alignment));
  }
  void DeallocateRaw(void* ptr) override { return tsl::port::AlignedFree(ptr); }
};

PjRtStreamExecutorRawClient::PjRtStreamExecutorRawClient(
    PjRtPlatformId platform_id,
    std::vector<std::unique_ptr<LocalDeviceState>> local_device_states,
    std::unique_ptr<se::DeviceAddressAllocator> allocator, LocalClient* client,
    std::unique_ptr<HostMemoryAllocator> host_memory_allocator,
    bool should_stage_host_to_device_transfers,
    std::unique_ptr<AsyncWorkRunner> async_work_runner,
    se::StreamExecutor* executor,
    std::unique_ptr<gpu::GpuExecutableRunOptions> gpu_run_options,
    bool confidential_computing_enabled,
    tsl::RCReference<const GpuMultiSliceConfig> multi_slice_config)
    : platform_id_(platform_id),
      owned_allocator_(std::move(allocator)),
      client_(client),
      host_memory_allocator_(std::move(host_memory_allocator)),
      has_custom_host_memory_allocator_(dynamic_cast<BasicHostMemoryAllocator*>(
                                            host_memory_allocator_.get()) ==
                                        nullptr),
      should_stage_host_to_device_transfers_(
          should_stage_host_to_device_transfers),
      confidential_computing_enabled_(confidential_computing_enabled),
      executor_(executor),
      gpu_run_options_(std::move(gpu_run_options)),
      compile_thread_pool_(
          tsl::Env::Default(), "pjrt_compile_thread_pool",
          std::max<int>(DefaultThreadPoolSize(), client_->device_count())),
      local_device_states_(std::move(local_device_states)),
      multi_slice_config_(std::move(multi_slice_config)),
      async_work_runner_(std::move(async_work_runner)) {
  if (owned_allocator_ != nullptr) {
    allocator_ = owned_allocator_.get();
  } else if (client_ != nullptr) {
    allocator_ = client_->backend().memory_allocator();
  }
  if (!host_memory_allocator_) {
    host_memory_allocator_ = std::make_unique<BasicHostMemoryAllocator>(
        std::make_unique<CpuAllocator>());
  }
  c_host_memory_allocator_ =
      WrapHostMemoryAllocator(host_memory_allocator_.get());
  if (!async_work_runner_) {
    async_work_runner_ = MakeUnboundedAsyncWorkRunner(
        "pjrt_async_work_runner", {/*stack_size=*/512 * 1024});
  }
  c_async_work_runner_ = WrapAsyncWorkRunner(async_work_runner_.get());
  for (const auto& state : local_device_states_) {
    CHECK(state != nullptr);
    local_device_states_by_id_[state->local_device_id()] = state.get();
  }
}

PjRtStreamExecutorRawClient::~PjRtStreamExecutorRawClient() {
  // Properly quiesce async_dispatch_thread on all local devices.
  for (const auto& local_device_state : local_device_states_) {
    if (local_device_state != nullptr &&
        local_device_state->async_dispatch_thread() != nullptr) {
      local_device_state->async_dispatch_thread()->Drain();
    }
  }
}

namespace {

// Ensures that it is safe to deallocate any buffers that have been enqueued in
// an operation on stream. Called only in rare error cases that are triggered
// during enqueue. These cases generally correspond to resource exhaustion.
void StallStreamOnError(LocalDeviceState* local_device, se::Stream* stream) {
  switch (local_device->allocation_model()) {
    case LocalDeviceState::kAsynchronous:
      // We can safely deallocate any dangling buffers immediately. NOTE: this
      // assumes that any buffers enqueued on stream are local to stream's
      // executor, and manual action may be needed if that condition is not met.
      break;

    case LocalDeviceState::kComputeSynchronized:
      // This will stall computation but that's ok in this very rare error
      // case.
      if (stream != local_device->compute_stream()) {
        auto status = local_device->compute_stream()->WaitFor(stream);
        if (!status.ok()) {
          LOG(ERROR) << "Stalling compute stream failed: " << status;
        }
      }
      break;

    case LocalDeviceState::kSynchronous:
      // This will stall the calling thread but that's ok in this very rare
      // error case. If the stall fails just crash, since we have no other
      // way to synchronize.
      CHECK_OK(stream->BlockHostUntilDone());
      break;
  }
}

std::optional<int64_t> LocalityDomainMemorySpaceFromKindId(int kind_id) {
  static const auto* const kKindIdToMemorySpace = []() {
    auto* map = new absl::flat_hash_map<int, int64_t>();
    map->reserve(se::gpu::kMaxLocalityDomains);
    for (int64_t domain = 0; domain < se::gpu::kMaxLocalityDomains; ++domain) {
      absl::StatusOr<int> domain_kind_id =
          se::gpu::LocalityDomainMemoryKindId(domain);
      absl::StatusOr<int64_t> memory_space =
          se::gpu::EncodeLocalityDomainMemorySpace(domain);
      CHECK_OK(domain_kind_id);
      CHECK_OK(memory_space);
      CHECK(map->emplace(*domain_kind_id, *memory_space).second)
          << "Duplicate PjRT memory-space kind-id for locality domain "
          << domain;
    }
    return map;
  }();
  auto it = kKindIdToMemorySpace->find(kind_id);
  if (it == kKindIdToMemorySpace->end()) {
    return std::nullopt;
  }
  return it->second;
}

}  // namespace

absl::StatusOr<PjRtRawBufferRef> PjRtStreamExecutorRawClient::AllocateRawBuffer(
    PJRT_Memory* memory_space, size_t on_device_bytes_count, bool retry_on_oom,
    PjRtDeviceEventRef allocate_after) {
  CHECK(!allocate_after)
      << "allocate_after is not supported for PjRtStreamExecutorClient.";
  if (memory_space->memory_kind_id == SwapMemorySpace::kKindId) {
    ABSL_RETURN_IF_ERROR(
        GetLocalDeviceState(LocalDeviceId(memory_space->local_device_id))
            .status());
    return SwapRawBuffer::Allocate(this, memory_space, on_device_bytes_count);
  }
  if (memory_space->memory_kind_id == UnpinnedHostMemorySpace::kKindId) {
    return xla::CpuRawBuffer::Allocate(memory_space, on_device_bytes_count,
                                       async_work_runner());
  }
  ABSL_ASSIGN_OR_RETURN(
      LocalDeviceState * local_device,
      GetLocalDeviceState(LocalDeviceId(memory_space->local_device_id)));
  int64_t layout_memory_space = Layout::kDefaultMemorySpace;
  if (memory_space->memory_kind_id == PinnedHostMemorySpace::kKindId) {
    layout_memory_space = Layout::kHostMemorySpace;
  } else if (std::optional<int64_t> locality_memory_space =
                 LocalityDomainMemorySpaceFromKindId(
                     memory_space->memory_kind_id);
             locality_memory_space.has_value()) {
    layout_memory_space = *locality_memory_space;
  } else if (memory_space->memory_kind_id !=
             PjRtStreamExecutorMemorySpace::kDefaultKindId) {
    return absl::InvalidArgumentError(
        absl::StrCat("Buffer allocation: invalid memory space kind_id: ",
                     memory_space->memory_kind_id));
  }
  if (allocator_ == nullptr) {
    return absl::InternalError(
        "se::DeviceAddressAllocator is null in PjRtStreamExecutorRawClient.");
  }
  tsl::AsyncValueRef<RawSEDeviceMemory> mem;
  if (has_custom_host_memory_allocator_ &&
      layout_memory_space == Layout::kHostMemorySpace) {
    xla::HostMemoryAllocator::AllocateOptions alloc_opts = {
        /*numa_node=*/local_device->executor()->numa_node(),
        /*local_device_id=*/local_device->local_device_id(),
    };
    auto buffer =
        GetHostMemoryAllocator()->Allocate(on_device_bytes_count, alloc_opts);
    if (on_device_bytes_count > 0 && buffer == nullptr) {
      return ResourceExhausted(
          "Failed to allocate a %d-byte buffer from the custom host memory "
          "allocator. The allocator may be exhausted or fragmented, or the "
          "underlying pinned allocation failed; check earlier allocator "
          "warnings for the root cause.",
          on_device_bytes_count);
    }
    se::DeviceAddressBase address(buffer.get(), on_device_bytes_count);
    mem = RawSEDeviceMemory::CreateForeign(address,
                                           [buffer = std::move(buffer)]() {});
  } else {
    ABSL_ASSIGN_OR_RETURN(
        auto buffer,
        allocator_->Allocate(local_device->local_device_id().value(),
                             on_device_bytes_count, true, layout_memory_space));
    mem = RawSEDeviceMemory::Create(buffer.Release(), local_device, allocator_);
  }
  if (client_ != nullptr && local_device->allocation_model() !=
                                LocalDeviceState::kComputeSynchronized) {
    DCHECK(client_->backend().transfer_manager()->CanBufferBeAccessedNow(
        local_device->compute_stream()->parent(), mem->mem()));
  }
  return tsl::MakeRef<PjRtStreamExecutorRawBuffer>(
      this, memory_space, local_device, std::move(mem), on_device_bytes_count);
}

absl::StatusOr<PjRtRawBufferRef>
PjRtStreamExecutorRawClient::AllocateRawBufferForExecute(
    PJRT_Memory* memory_space, size_t on_device_bytes_count,
    bool retry_on_oom) {
  if (memory_space->memory_kind_id == SwapMemorySpace::kKindId) {
    return absl::InvalidArgumentError(
        "Cannot allocate swap memory space buffer for execution.");
  }
  ABSL_ASSIGN_OR_RETURN(
      LocalDeviceState * local_device,
      GetLocalDeviceState(LocalDeviceId(memory_space->local_device_id)));
  auto mem = RawSEDeviceMemory::CreateDelayedMemory();
  return tsl::MakeRef<PjRtStreamExecutorRawBuffer>(
      this, memory_space, local_device, std::move(mem), on_device_bytes_count);
}

absl::StatusOr<
    std::pair<PjRtRawBufferRef, PjRtFulfillAliasRawBufferCallbackRef>>
PjRtStreamExecutorRawClient::CreateRawBufferChannel(
    PJRT_Memory* memory_space, size_t on_device_bytes_count) {
  if (memory_space->memory_kind_id == SwapMemorySpace::kKindId) {
    return absl::InvalidArgumentError(
        "CreateRawBufferChannel is not supported for swap memory space.");
  }
  auto buffer_promise = tsl::MakeIndirectAsyncValue();
  ABSL_ASSIGN_OR_RETURN(
      LocalDeviceState * local_device,
      GetLocalDeviceState(LocalDeviceId(memory_space->local_device_id)));
  auto raw_buffer = tsl::MakeRef<PjRtStreamExecutorRawBuffer>(
      this, memory_space, local_device,
      tsl::AsyncValueRef<RawSEDeviceMemory>(buffer_promise),
      on_device_bytes_count);

  auto buffer_promise_cb =
      [buffer_promise = std::move(buffer_promise), memory_space](
          absl::StatusOr<PjRtRawBufferRef> raw_buffer) -> absl::Status {
    if (!raw_buffer.ok()) {
      buffer_promise->SetError(raw_buffer.status());
      return raw_buffer.status();
    }
    if (memory_space != (*raw_buffer)->c_memory_space()) {
      auto status = absl::InvalidArgumentError(absl::StrFormat(
          "Memory space mismatch when forarding raw buffers: %p vs %p",
          memory_space, (*raw_buffer)->c_memory_space()));
      buffer_promise->SetError(status);
      return status;
    }
    auto* cpp_buf = raw_buffer->get()->down_cast<PjRtStreamExecutorRawBuffer>();
    if (cpp_buf == nullptr) {
      auto status =
          absl::InvalidArgumentError("Not a StreamExecutor raw buffer");
      buffer_promise->SetError(status);
      return status;
    }
    buffer_promise->ForwardTo(cpp_buf->device_buffer().CopyRCRef());
    return absl::OkStatus();
  };

  return std::make_pair(
      std::move(raw_buffer),
      MakeFulfillAliasRawBufferCallback(std::move(buffer_promise_cb)));
}

absl::Status PjRtStreamExecutorRawClient::WaitForAllocation(
    se::Stream* stream, const PjRtRawBufferInterface& raw_buffer) {
  auto* cpp_buf = raw_buffer.down_cast<const PjRtStreamExecutorRawBuffer>();
  if (cpp_buf == nullptr) {
    return absl::InvalidArgumentError("Not a StreamExecutor raw buffer");
  }
  ABSL_ASSIGN_OR_RETURN(auto event,
                   cpp_buf->device_buffer()->GetDefinitionEvent(
                       async_work_runner(), /*nullptr_if_past=*/true));
  if (event) {
    event->WaitForEventOnStream(stream);
  }
  return absl::OkStatus();
}

void PjRtStreamExecutorRawClient::MaterializeAllocationEvent(
    const PjRtRawBufferInterface& raw_buffer) {
  auto* cpp_buf = raw_buffer.down_cast<const PjRtStreamExecutorRawBuffer>();
  if (cpp_buf == nullptr || !cpp_buf->device_buffer().IsConcrete()) {
    return;
  }
  // A later `WaitForAllocation` reuses the event recorded here. If recording
  // fails, no event is stored for the sync point, so the deferred
  // `WaitForAllocation` records it again (still after the allocation, i.e. safe
  // to reuse the memory) and reports the error if it fails again.
  absl::Status status =
      cpp_buf->device_buffer()->MaterializeDefinitionEvent(async_work_runner());
  if (!status.ok()) {
    VLOG(1) << "Failed to materialize allocation event: " << status;
  }
}

bool PjRtStreamExecutorRawClient::IsOnCpu(const PJRT_Memory* memory_space) {
  return memory_space->memory_kind_id == PinnedHostMemorySpace::kKindId ||
         memory_space->memory_kind_id == UnpinnedHostMemorySpace::kKindId ||
         memory_space->memory_kind_id == SwapMemorySpace::kKindId;
}

absl::StatusOr<std::pair<PjRtDeviceEventPromiseRef, PjRtDeviceEventRef>>
PjRtStreamExecutorRawClient::CreateLinkedEventPromise(
    LocalDeviceId local_device_id, int memory_kind_id,
    absl::string_view debug_info) {
  if (memory_kind_id == UnpinnedHostMemorySpace::kKindId ||
      memory_kind_id == SwapMemorySpace::kKindId) {
    tsl::RCReference<tsl::IndirectAsyncValue> definition_event_promise =
        tsl::MakeIndirectAsyncValue();
    PjRtDeviceEventRef definition_event = PjRtDeviceEventRef(
        tsl::AsyncValueRef<CpuEvent>(definition_event_promise));
    tsl::RCReference<CpuTrackedDeviceEventPromise> promise =
        tsl::MakeRef<CpuTrackedDeviceEventPromise>(
            std::move(definition_event_promise));
    return std::make_pair(PjRtDeviceEventPromiseRef(std::move(promise)),
                          std::move(definition_event));
  }
  ABSL_ASSIGN_OR_RETURN(LocalDeviceState * local_device,
                   GetLocalDeviceState(local_device_id));
  auto result = tsl::MakeRef<PjRtStreamExecutorDeviceEventPromise>(
      this, local_device, async_work_runner());
  PjRtDeviceEventRef event = result->event().CopyRef();
  return std::pair<PjRtDeviceEventPromiseRef, PjRtDeviceEventRef>(
      PjRtDeviceEventPromiseRef(std::move(result)), std::move(event));
}

PjRtDeviceEventRef PjRtStreamExecutorRawClient::CreateErrorDeviceEvent(
    absl::Status error) {
  auto definition_event =
      BufferSequencingEvent::Create(this->async_work_runner());
  SetEventAsError(definition_event, std::move(error));
  return PjRtDeviceEventRef(std::move(definition_event));
}

absl::StatusOr<PjRtDeviceEventRef>
PjRtStreamExecutorRawClient::CreateDeviceEvent(LocalDeviceId local_device_id,
                                               int memory_kind_id,
                                               Future<> dependency) {
  if (memory_kind_id == UnpinnedHostMemorySpace::kKindId ||
      memory_kind_id == SwapMemorySpace::kKindId) {
    return ToCpuEvent(std::move(dependency));
  }
  auto definition_event = BufferSequencingEvent::Create(async_work_runner());
  ABSL_ASSIGN_OR_RETURN(LocalDeviceState * local_device,
                   GetLocalDeviceState(local_device_id));
  dependency.OnReady([definition_event = definition_event.CopyRef(),
                      local_device, this](absl::Status status) mutable {
    if (!status.ok()) {
      SetEventAsError(definition_event, status);
      return;
    }
    auto stream = local_device->BorrowStreamFromPool();
    CHECK_OK(AllocateAndRecordEvent(
        definition_event, local_device, stream.get(),
        "PjRtStreamExecutorRawClient::CreateDeviceEvent"));
    local_device->ReturnStreamToPool(std::move(stream));
  });
  return PjRtDeviceEventRef(definition_event);
}

absl::Status PjRtStreamExecutorRawClient::DmaMap(void* data,
                                                 size_t buffer_size) {
  if (confidential_computing_enabled_) {
    // In Confidential Computing VMs, memory registration (cuMemHostRegister) is
    // not supported because userspace host memory is private by default and
    // inaccessible by the GPU. In this mode, transfers are always staged
    // through host memory allocated via cuMemHostAlloc, so DmaMap is a no-op.
    return absl::OkStatus();
  }
  tsl::profiler::TraceMe trace_me("PjRtStreamExecutorRawClient::DmaMap");
  if (executor_ == nullptr) {
    return absl::InternalError(
        "se::StreamExecutor is null in PjRtStreamExecutorRawClient.");
  }
  bool success = executor_->HostMemoryRegister(data, buffer_size);
  if (!success) {
    return absl::InternalError(absl::StrFormat(
        "Failed to register host memory at address: %ps", data));
  }
  return absl::OkStatus();
}

absl::Status PjRtStreamExecutorRawClient::DmaUnmap(void* data) {
  if (confidential_computing_enabled_) {
    return absl::OkStatus();
  }
  tsl::profiler::TraceMe trace_me("PjRtStreamExecutorRawClient::DmaUnmap");
  if (executor_ == nullptr) {
    return absl::InternalError(
        "se::StreamExecutor is null in PjRtStreamExecutorRawClient.");
  }
  bool success = executor_->HostMemoryUnregister(data);
  if (!success) {
    return absl::InternalError(absl::StrFormat(
        "Failed to unregister host memory at address: %ps", data));
  }
  return absl::OkStatus();
}

absl::StatusOr<PjRtRawBufferRef>
PjRtStreamExecutorRawClient::ImportForeignMemory(
    PJRT_Memory* memory_space, void* device_ptr, size_t size,
    PjRtOnceCallbackRef on_delete_callback, bool is_mutable) {
  if (memory_space->memory_kind_id == SwapMemorySpace::kKindId) {
    return absl::UnimplementedError(
        "ImportForeignMemory is not supported for swap memory space.");
  }
  if (memory_space->memory_kind_id == UnpinnedHostMemorySpace::kKindId) {
    return CpuRawBuffer::ImportForeignMemory(
        device_ptr, ToAnyInvocable(std::move(on_delete_callback)), size,
        memory_space, is_mutable, async_work_runner());
  }
  ABSL_ASSIGN_OR_RETURN(
      LocalDeviceState * local_device,
      GetLocalDeviceState(LocalDeviceId(memory_space->local_device_id)));

  auto buffer = RawSEDeviceMemory::CreateForeign(
      se::DeviceAddressBase(device_ptr, size),
      ToAnyInvocable(std::move(on_delete_callback)));

  return tsl::MakeRef<PjRtStreamExecutorRawBuffer>(
      this, memory_space, local_device, std::move(buffer), size);
}

absl::StatusOr<PjRtDeviceEventRef>
PjRtStreamExecutorRawClient::CreateDeviceEventForStream(
    LocalDeviceId local_device_id, std::intptr_t stream) {
  ABSL_ASSIGN_OR_RETURN(LocalDeviceState * local_device,
                   GetLocalDeviceState(local_device_id));

  auto definition_event =
      BufferSequencingEvent::Create(this->async_work_runner());

  ABSL_ASSIGN_OR_RETURN(se::Stream * definition_stream,
                   local_device->GetStreamFromExternalStream(stream));
  ABSL_RETURN_IF_ERROR(AllocateAndRecordEvent(definition_event, local_device,
                                         definition_stream,
                                         "CreateDeviceEventForStream"));

  return PjRtDeviceEventRef(std::move(definition_event));
}

absl::StatusOr<std::unique_ptr<PjRtRawLoadedExecutable>>
PjRtStreamExecutorExecutableLoadState::LoadRawExecutable(
    tsl::AsyncValueRef<PjRtExecutable> executable,
    const ExecuteOptions& options, size_t host_callback_idx, xla::RunId run_id,
    DeviceAndAssignment device_and_assign, int attempt) {
  LocalDeviceId local_device_id = device_and_assign.local_device_id;
  int device_ordinal = local_device_id.value();
  auto se_executable = std::move(executable).Cast<StreamExecutorExecutable>();
  const CompileOptions& compile_options = se_executable->compile_options();
  ABSL_ASSIGN_OR_RETURN(auto local_exec,
                   se_executable->GetOrLoadExecutable(raw_client()->client()));
  if (!compile_options.compile_portable_executable) {
    ABSL_RETURN_IF_ERROR(local_exec->VerifyRunDeviceCompatible(device_ordinal));
  }
  int replica = device_and_assign.replica;
  int partition = device_and_assign.partition;
  VLOG(1) << "Replica " << replica << ", partition " << partition
          << " mapped to device ordinal for execution: " << device_ordinal;
  std::shared_ptr<const DeviceAssignment> device_assignment;
  if (local_exec->build_options().has_device_assignment()) {
    device_assignment = std::shared_ptr<const DeviceAssignment>(
        local_exec, &local_exec->build_options().device_assignment());
  } else if (se_executable->num_replicas() == 1 &&
             se_executable->num_partitions() == 1) {
    auto da = std::make_shared<DeviceAssignment>(1, 1);
    (*da)(0, 0) = device_and_assign.global_device_id.value();
    device_assignment = std::move(da);
  } else {
    ABSL_ASSIGN_OR_RETURN(
        DeviceAssignment default_da,
        raw_client()->client()->backend().computation_placer()->AssignDevices(
            se_executable->num_replicas(), se_executable->num_partitions()));
    device_assignment =
        std::make_shared<DeviceAssignment>(std::move(default_da));
  }
  return std::make_unique<PjRtStreamExecutorRawLoadedExecutable>(
      replica, partition, host_callback_idx, run_id, local_device_id,
      std::move(device_assignment), std::move(local_exec),
      std::move(se_executable), raw_client());
}

absl::Status PjRtStreamExecutorRawClient::TransferToInfeed(
    LocalDeviceId local_device_id, const LiteralSlice& literal) {
  ABSL_ASSIGN_OR_RETURN(LocalDeviceState * local_device,
                   GetLocalDeviceState(local_device_id));
  return local_device->client()->TransferToInfeedLocal(
      literal, local_device->local_hardware_id().value());
}

absl::Status PjRtStreamExecutorRawClient::TransferFromOutfeed(
    LocalDeviceId local_device_id, MutableBorrowingLiteral literal) {
  VLOG(1) << "PjRtStreamExecutorRawClient::TransferFromOutfeed";
  ABSL_ASSIGN_OR_RETURN(LocalDeviceState * local_device,
                   GetLocalDeviceState(local_device_id));
  return local_device->client()->TransferFromOutfeedLocal(
      local_device->local_hardware_id().value(), literal);
}

absl::StatusOr<std::intptr_t>
PjRtStreamExecutorRawClient::GetStreamForExternalReadyEvents(
    LocalDeviceId local_device_id) const {
  ABSL_ASSIGN_OR_RETURN(LocalDeviceState * local_device,
                   GetLocalDeviceState(local_device_id));
  se::Stream* stream = local_device->GetExternalReadyEventStream();
  void* raw_stream = stream->platform_specific_handle().stream;
  if (raw_stream == nullptr) {
    return Unimplemented(
        "GetStreamForExternalReadyEvents not implemented for platform '%s'.",
        local_device->executor()->GetPlatform()->Name());
  }
  return absl::bit_cast<std::intptr_t>(raw_stream);
}

absl::StatusOr<tsl::AllocatorStats>
PjRtStreamExecutorRawClient::GetAllocatorStats(
    LocalDeviceId local_device_id) const {
  auto* allocator_adapter = dynamic_cast<se::MultiDeviceAdapter*>(allocator());
  if (!allocator_adapter) {
    return Unimplemented(
        "GetAllocatorStats() is only implemented with MultiDeviceAdapter "
        "allocator");
  }

  ABSL_ASSIGN_OR_RETURN(auto allocator,
                   allocator_adapter->GetAllocator(local_device_id.value()));

  auto stats = allocator->GetStats();
  if (!stats.has_value()) {
    return Unimplemented(
        "GetAllocatorStats() is not supported by this allocator");
  }
  return *stats;
}

absl::Status PjRtStreamExecutorRawClient::ClearMemoryStats(
    LocalDeviceId local_device_id) {
  auto* allocator_adapter = dynamic_cast<se::MultiDeviceAdapter*>(allocator());
  if (!allocator_adapter) {
    return absl::UnimplementedError(
        "ClearMemoryStats() is only implemented with MultiDeviceAdapter "
        "allocator");
  }

  ABSL_ASSIGN_OR_RETURN(auto allocator,
                   allocator_adapter->GetAllocator(local_device_id.value()));

  // Call the ClearStats() method on the underlying tsl::Allocator
  // (BFCAllocator)
  if (allocator->ClearStats()) {
    return absl::OkStatus();
  }

  return absl::UnavailableError(
      "ClearStats not supported by the underlying allocator");
}

namespace {

// Helper struct for the tuple that is transiently constructed to hold the
// arguments of an execution.
struct TupleHandle {
  // The ExecutionInput describing the tuple.
  ExecutionInput execution_input;
  // A definition event that has been recorded on the host_to_device stream
  // after the tuple table transfer.
  BufferSequencingEventRef event;
};

bool IsAllZeros(const DeviceAssignment& assignment) {
  return std::all_of(
      assignment.begin(), assignment.end(),
      [](const DeviceAssignment::value_type& v) { return v == 0; });
}

}  // namespace

template <typename T>
static const T* FindCallback(int channel_id, absl::Span<const T> callbacks) {
  // TODO(ezhulenev): Can we use binary search here assuming that callbacks
  // are sorted by channel id? Are they always sorted?
  auto it = absl::c_find_if(callbacks, [&](const T& callback) {
    return callback.channel_id == channel_id;
  });
  return it == callbacks.end() ? nullptr : &*it;
}

using tsl::AsyncValueRef;
using tsl::MakeConstructedAsyncValueRef;

// Converts PjRt SendCallbacks to an XLA StreamExecutor send function.
//
// The completion events of the scheduled send operations are appended to
// `send_events`, which must outlive the returned function. Send operations call
// user-provided send callbacks, which may reference state that callers destroy
// as soon as the execution completes (e.g. host callback contexts), so if the
// execution fails, its error event must wait for the outstanding sends.
//
// The returned function is not thread-safe: it is only called from the thread
// that launches the executable.
static SendDeviceMemoryFunction ConvertSendCallbacksToSendFunction(
    size_t host_callback_idx,
    absl::Span<const std::vector<SendCallback>> send_callbacks,
    AsyncWorkRunner* async_work_runner,
    std::vector<AsyncValueRef<std::unique_ptr<se::Event>>>* send_events) {
  // Check if we have callbacks registered for the given device.
  if (host_callback_idx >= send_callbacks.size()) {
    return [host_callback_idx](
               int64_t channel_id, se::Stream*, const Shape&,
               const se::DeviceAddressBase&,
               const absl::flat_hash_map<std::string, std::string>&) {
      return Internal(
          "Don't send a buffer to the channel_id=%d, there was no send "
          "callbacks registered for the device at index %d",
          channel_id, host_callback_idx);
    };
  }

  // SendCallbacks registered for the device. Can be empty.
  absl::Span<const SendCallback> callbacks = send_callbacks[host_callback_idx];

  static constexpr size_t kMinPruneThreshold = 16;
  return [callbacks, async_work_runner, send_events,
          prune_threshold = kMinPruneThreshold](
             int64_t channel_id, se::Stream* stream, const Shape& shape,
             const se::DeviceAddressBase& src,
             const absl::flat_hash_map<std::string, std::string>&) mutable
             -> absl::StatusOr<AsyncValueRef<std::unique_ptr<se::Event>>> {
    VLOG(3) << "Send " << src.size() << " bytes to channel #" << channel_id
            << " (shape=" << shape.ToString() << ")";

    const SendCallback* send = FindCallback(channel_id, callbacks);
    if (!send) {
      return InvalidArgument(
          "Failed to send a buffer to the channel_id=%d, callback not found",
          channel_id);
    }

    // Allocate event that will signal completion of send operation. It becomes
    // available after the send callback returns (or the send fails). We have to
    // keep the device memory long enough to complete the memcpy command, and if
    // the execution fails, the event delays the execution's error event until
    // the send operation is no longer running.
    ABSL_ASSIGN_OR_RETURN(auto se_event, stream->parent()->CreateEvent());
    auto done_event = MakeConstructedAsyncValueRef<std::unique_ptr<se::Event>>(
        std::move(se_event));

    // Drop completed sends, so `send_events` does not grow in loops. Pruning
    // only after the list has doubled keeps this amortized O(1).
    if (send_events->size() >= prune_threshold) {
      std::erase_if(*send_events,
                    [](const AsyncValueRef<std::unique_ptr<se::Event>>& e) {
                      return e.IsAvailable();
                    });
      prune_threshold = std::max(kMinPruneThreshold, 2 * send_events->size());
    }
    send_events->push_back(done_event);

    async_work_runner->Execute(
        [done_event, stream, src, channel_id, shape, send] {
          tsl::profiler::TraceMe trace([&] {
            return tsl::profiler::TraceMeEncode(
                "PjRtStreamExecutorLoadedExecutable::Send",
                {{"channel_id", channel_id}});
          });

          // Allocate chunk on the host for copying data from device.
          PjRtChunk chunk = PjRtChunk::AllocateDefault(src.size());

          auto status = stream->Memcpy(chunk.data(), src, src.size());
          if (!status.ok()) {
            done_event.SetError(status);
            return;
          }
          status = stream->RecordEvent(done_event.get().get());
          if (!status.ok()) {
            done_event.SetError(status);
            return;
          }

          // Wait for the data to be available on the host.
          if (auto st = stream->BlockHostUntilDone(); !st.ok()) {
            done_event.SetError(absl::InternalError(absl::StrFormat(
                "failed to synchronize send operation with a stream: %s",
                st.message())));
            return;
          }

          // Pass chunk to the registered callback.
          auto sent = send->callback({shape}, std::move(chunk),
                                     /*total_size_in_bytes=*/src.size(),
                                     /*done=*/true);

          if (!sent.ok()) {
            done_event.SetError(sent);
          } else {
            done_event.SetStateConcrete();
          }
        });

    return std::move(done_event);
  };
}

namespace {
class StreamExecutorCopyToDeviceStream : public CopyToDeviceStream {
 public:
  StreamExecutorCopyToDeviceStream(
      int64_t channel_id, se::Stream* stream, se::DeviceAddressBase dst,
      AsyncValueRef<std::unique_ptr<se::Event>> done)
      : CopyToDeviceStream(dst.size(), /*granule_bytes=*/1),
        channel_id_(channel_id),
        stream_(stream),
        dst_(dst),
        done_(std::move(done)) {}

  Future<> AddChunk(PjRtChunk chunk) final {
    tsl::profiler::TraceMe trace([&] {
      return tsl::profiler::TraceMeEncode(
          "StreamExecutorCopyToDeviceStream::AddChunk",
          {{"channel_id", channel_id_}});
    });

    absl::ReleasableMutexLock lock(mu_);

    VLOG(3) << "Add chunk to a H2D channel #" << channel_id_ << ": "
            << "size=" << chunk.size() << ", "
            << "current_bytes=" << current_bytes_ << ", "
            << "total_bytes=" << total_bytes_;

    if (chunk.size() % granule_size_in_bytes() != 0) {
      done_.SetError(absl::InvalidArgumentError(absl::StrFormat(
          "Chunk size (%d) was not a multiple of the granule size (%d)",
          chunk.size(), granule_size_in_bytes())));
      return Future<>(done_.GetError());
    }

    if (current_bytes_ + chunk.size() > total_bytes_) {
      done_.SetError(absl::InvalidArgumentError(
          absl::StrFormat("Adding chunk of size %d would overflow buffer of "
                          "size %d (%d already transferred)",
                          chunk.size(), total_bytes_, current_bytes_)));
      return Future<>(done_.GetError());
    }

    se::DeviceAddressBase dst(
        reinterpret_cast<std::byte*>(dst_.opaque()) + current_bytes_,
        dst_.size() - current_bytes_);

    current_bytes_ += chunk.size();
    bool complete = IsCompleteLocked();
    lock.Release();

    auto copied = stream_->Memcpy(&dst, chunk.data(), chunk.size());
    if (!copied.ok()) {
      done_.SetError(copied);
      return Future<>(done_.GetError());
    }

    // Delete chunk once the memcpy operation completes.
    auto* chunk_ptr = std::make_unique<PjRtChunk>(std::move(chunk)).release();
    auto deleted = stream_->DoHostCallback([chunk_ptr]() { delete chunk_ptr; });
    if (!deleted.ok()) {
      done_.SetError(deleted);
      return Future<>(done_.GetError());
    }

    // Record done event once processed the last chunk. It is the caller
    // responsibility to synchronize with this event before submitting any new
    // computations to the stream.
    if (complete) {
      auto recorded = stream_->RecordEvent(done_.get().get());
      if (!recorded.ok()) {
        done_.SetError(recorded);
        return Future<>(done_.GetError());
      }
      done_.SetStateConcrete();
    }

    return Future<>(absl::OkStatus());
  }

 private:
  int64_t channel_id_;
  se::Stream* stream_;
  se::DeviceAddressBase dst_;

  // Async value will become available after we'll submit the last memcpy
  // operation, and the event will be recorded on the stream.
  AsyncValueRef<std::unique_ptr<se::Event>> done_;
};
}  // namespace

static RecvDeviceMemoryFunction ConvertRecvCallbacksToRecvFunction(
    size_t host_callback_idx,
    absl::Span<const std::vector<RecvCallback>> recv_callbacks) {
  // Check if we have callbacks registered for the given device.
  if (host_callback_idx >= recv_callbacks.size()) {
    return [host_callback_idx](
               int64_t channel_id, se::Stream*, const Shape&,
               se::DeviceAddressBase*,
               const absl::flat_hash_map<std::string, std::string>&) {
      return InvalidArgument(
          "Failed to receive a buffer from the channel_id=%d, there was no "
          "recv callbacks registered for the device at index %d",
          channel_id, host_callback_idx);
    };
  }

  // RecvCallbacks registered for the device. Can be empty.
  absl::Span<const RecvCallback> callbacks = recv_callbacks[host_callback_idx];

  return [callbacks](int64_t channel_id, se::Stream* stream, const Shape& shape,
                     se::DeviceAddressBase* dst,
                     const absl::flat_hash_map<std::string, std::string>&)
             -> absl::StatusOr<AsyncValueRef<std::unique_ptr<se::Event>>> {
    VLOG(3) << "Recv from channel #" << channel_id
            << " (shape=" << shape.ToString() << ")";

    tsl::profiler::TraceMe trace([&] {
      return tsl::profiler::TraceMeEncode(
          "PjRtStreamExecutorLoadedExecutable::Recv",
          {{"channel_id", channel_id}});
    });

    const RecvCallback* recv = FindCallback(channel_id, callbacks);
    if (!recv) {
      return InvalidArgument(
          "Failed to recv a buffer from the channel_id=%d, callback not found",
          channel_id);
    }

    // Allocate event that will signal completion of recv operation. We record
    // it on a stream after submitting the memcpy for the last chunk (see
    // `StreamExecutorCopyToDeviceStream` implementation above).
    ABSL_ASSIGN_OR_RETURN(auto event, stream->parent()->CreateEvent());
    auto done_event = MakeConstructedAsyncValueRef<std::unique_ptr<se::Event>>(
        std::move(event));

    recv->callback({shape}, std::make_unique<StreamExecutorCopyToDeviceStream>(
                                channel_id, stream, *dst, done_event));

    return std::move(done_event);
  };
}

struct PjRtStreamExecutorExecutionInput {
  // Donation is not complete until ReleaseDeviceMemory() is called on the
  // TrackedDeviceBuffer that provides buf.
  bool is_donated;
  tsl::AsyncValueRef<RawSEDeviceMemory> buf;
};

// Makes a tuple from the arguments to an execution.
static absl::StatusOr<ShapeTree<PjRtStreamExecutorExecutionInput>>
MakeTupleHelper(PjRtStreamExecutorRawClient* client,
                LocalDeviceState* local_device,
                const Shape& tupled_parameter_shape,
                absl::Span<const PjRtRawBufferRef> execution_inputs,
                int device_ordinal) {
  se::DeviceAddressAllocator* allocator = client->allocator();
  TransferManager* transfer_manager =
      client->client()->backend().transfer_manager();

  se::Stream* stream = local_device->host_to_device_stream();
  ABSL_ASSIGN_OR_RETURN(se::ScopedDeviceAddress<uint8_t> owned_root_table_memory,
                   allocator->Allocate(device_ordinal,
                                       transfer_manager->GetByteSizeRequirement(
                                           tupled_parameter_shape)));
  auto root_table_memory = owned_root_table_memory.cref();

  if (local_device->allocation_model() ==
      LocalDeviceState::kComputeSynchronized) {
    ABSL_RETURN_IF_ERROR(stream->WaitFor(local_device->compute_stream()));
  } else {
    DCHECK(transfer_manager->CanBufferBeAccessedNow(
        local_device->compute_stream()->parent(), root_table_memory));
  }

  ShapeTree<PjRtStreamExecutorExecutionInput> execution_input(
      tupled_parameter_shape);
  auto input_iterator = execution_input.begin();
  auto iterator_end = execution_input.end();
  // First set the root tuple table which is the first buffer in the ShapeTree.
  input_iterator->second = {
      true, RawSEDeviceMemory::Create(owned_root_table_memory.Release(),
                                      local_device, allocator)};
  ++input_iterator;
  // Then set each sub-tuple in turn from the parameters.
  for (const PjRtRawBufferRef& input : execution_inputs) {
    auto* cpp_buf = input->down_cast<const PjRtStreamExecutorRawBuffer>();
    if (cpp_buf == nullptr) {
      return absl::InvalidArgumentError("Not a StreamExecutor raw buffer");
    }
    input_iterator->second.buf = cpp_buf->device_buffer();
    input_iterator->second.is_donated = false;
    ++input_iterator;
  }
  CHECK(input_iterator == iterator_end);

  std::vector<se::DeviceAddressBase> elements;
  size_t num_elements = ShapeUtil::TupleElementCount(tupled_parameter_shape);
  elements.reserve(num_elements);
  for (int64_t i = 0; i < num_elements; ++i) {
    elements.push_back(execution_input.element({i}).buf->mem());
  }

  ABSL_RETURN_IF_ERROR(transfer_manager->WriteSingleTupleIndexTable(
      stream, elements, tupled_parameter_shape, &root_table_memory));
  auto status = local_device->compute_stream()->WaitFor(stream);
  if (!status.ok()) {
    return status;
  }
  return std::move(execution_input);
}

static absl::StatusOr<std::vector<ShapeTree<PjRtStreamExecutorExecutionInput>>>
WrapInputsInShapeTree(PjRtStreamExecutorRawClient* client,
                      LocalDeviceState* device_state,
                      bool parameter_is_tupled_arguments,
                      absl::Span<const Shape> executable_parameter_shapes,
                      absl::Span<const PjRtRawBufferRef> execution_inputs,
                      int device_ordinal) {
  std::vector<ShapeTree<PjRtStreamExecutorExecutionInput>> results;
  results.reserve(executable_parameter_shapes.size());
  if (parameter_is_tupled_arguments) {
    ABSL_ASSIGN_OR_RETURN(
        auto tuple_handle,
        MakeTupleHelper(client, device_state, executable_parameter_shapes[0],
                        std::move(execution_inputs), device_ordinal));
    results.emplace_back(std::move(tuple_handle));
  } else {
    for (int i = 0; i < execution_inputs.size(); ++i) {
      results.emplace_back(executable_parameter_shapes[i]);
      ShapeTree<PjRtStreamExecutorExecutionInput>& execution_input =
          results.back();
      auto input_iterator = execution_input.begin();
      auto iterator_end = execution_input.end();
      CHECK(input_iterator != iterator_end);
      auto* cpp_buf =
          execution_inputs[i]->down_cast<const PjRtStreamExecutorRawBuffer>();
      if (cpp_buf == nullptr) {
        return absl::InvalidArgumentError("Not a StreamExecutor raw buffer");
      }
      input_iterator->second.buf = cpp_buf->device_buffer();
      input_iterator->second.is_donated = false;
      ++input_iterator;
      CHECK(input_iterator == iterator_end);
    }
  }
  return results;
}

static auto& RunAsyncRegistry() {
  static auto* registry =
      new absl::flat_hash_map<std::type_index, RunAsyncHandlerFn>();
  return *registry;
}

void RegisterRunAsyncHandler(std::type_index executable_type,
                             RunAsyncHandlerFn handler) {
  RunAsyncRegistry()[executable_type] = handler;
}

static RunAsyncHandlerFn GetRunAsyncHandler(std::type_index executable_type) {
  auto it = RunAsyncRegistry().find(executable_type);
  if (it != RunAsyncRegistry().end()) {
    return it->second;
  }
  return nullptr;
}

static absl::StatusOr<PjRtStreamExecutorExecutionOutput> RunAsync(
    LocalExecutable& exec, PjRtStreamExecutorRawClient* raw_client,
    LocalDeviceState* local_device_state,
    absl::Span<const PjRtRawBufferRef> flat_arguments,
    absl::Span<const PjRtRawBufferRef> results,
    absl::Span<PjRtDeviceEventPromiseRef> result_definition_event_promises,
    ExecutableRunOptions run_options, bool parameter_is_tupled_arguments) {
  if (exec.executable() != nullptr) {
    auto handler =
        GetRunAsyncHandler(std::type_index(typeid(*exec.executable())));
    if (handler != nullptr) {
      return handler(exec, raw_client, local_device_state, flat_arguments,
                     results, result_definition_event_promises,
                     std::move(run_options), parameter_is_tupled_arguments);
    }
  }
  std::vector<Shape> executable_parameter_shapes;
  if (exec.executable() != nullptr) {
    const auto& layout = exec.executable()->module().entry_computation_layout();
    executable_parameter_shapes.reserve(layout.parameter_count());
    for (int i = 0; i < layout.parameter_count(); ++i) {
      executable_parameter_shapes.push_back(layout.parameter_shape(i));
    }
  }
  ABSL_ASSIGN_OR_RETURN(auto arguments,
                   WrapInputsInShapeTree(raw_client, local_device_state,
                                         parameter_is_tupled_arguments,
                                         executable_parameter_shapes,
                                         std::move(flat_arguments),
                                         run_options.device_ordinal()));

  const auto& alias_config =
      exec.executable()->module().input_output_alias_config();
  const auto& result_shape = exec.executable()->module().result_shape();
  auto get_alias = [&](int i) {
    return result_shape.IsTuple() ? alias_config.GetAliasedParameter({i})
                                  : alias_config.GetAliasedParameter({});
  };
  for (int i = 0; i < results.size(); ++i) {
    auto alias = get_alias(i);
    if (alias) {
      auto& input = *arguments[alias->parameter_number].mutable_element(
          alias->parameter_index);
      auto* cpp_buf = results[i]->down_cast<PjRtStreamExecutorRawBuffer>();
      if (cpp_buf == nullptr) {
        return absl::InvalidArgumentError("Not a StreamExecutor raw buffer");
      }
      auto buf = cpp_buf->device_buffer();
      if (buf.GetAsyncValue() == input.buf.GetAsyncValue()) {
        input.is_donated = true;
      }
    }
  }

  std::vector<ExecutionInput> xla_arguments;
  for (ShapeTree<PjRtStreamExecutorExecutionInput>& input : arguments) {
    xla_arguments.emplace_back(input.shape());
    auto& tmp = xla_arguments.back();
    auto it = tmp.MutableBuffers()->begin();
    for (auto& v : input) {
      if (v.second.is_donated) {
        it->second = MaybeOwningDeviceAddress(se::ScopedDeviceAddress<uint8_t>(
            v.second.buf->mem(), local_device_state->local_device_id().value(),
            run_options.allocator()));
        tmp.SetUnownedIndex(it->first);
      } else {
        it->second = MaybeOwningDeviceAddress(v.second.buf->mem());
      }
      ++it;
    }
  }

  ABSL_ASSIGN_OR_RETURN(
      ExecutionOutput output,
      exec.RunAsync(std::move(xla_arguments), std::move(run_options)));
  ScopedShapedBuffer ssb = output.ConsumeResult();
  std::vector<se::ScopedDeviceAddress<uint8_t>> se_to_be_released =
      output.ConsumeToBeReleased();
  absl::flat_hash_set<RawSEDeviceMemory*> output_args;
  se::DeviceAddressAllocator* allocator = ssb.memory_allocator();
  auto set_memory = [&](se::DeviceAddressBase mem, int i) -> absl::Status {
    auto* cpp_buf = results[i]->down_cast<PjRtStreamExecutorRawBuffer>();
    if (cpp_buf == nullptr) {
      return absl::InvalidArgumentError("Not a StreamExecutor raw buffer");
    }
    auto buf = cpp_buf->device_buffer();
    if (buf.IsAvailable()) {
      if (buf->mem().opaque() != mem.opaque() ||
          buf->mem().size() != mem.size()) {
        return absl::InvalidArgumentError("An alias result does not match.");
      }
      output_args.emplace(&*buf);
      return absl::OkStatus();
    }
    auto alias = get_alias(i);
    if (alias) {
      auto& input = *arguments[alias->parameter_number].mutable_element(
          alias->parameter_index);
      if (alias->must_alias() && !input.is_donated) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "An input was configured to be must-alias at compile time but not "
            "donated at runtime for output %d",
            i));
      }
      if (!input.is_donated) {
        ABSL_ASSIGN_OR_RETURN(
            se::ScopedDeviceAddress<uint8_t> allocated_buffer,
            allocator->Allocate(local_device_state->local_device_id().value(),
                                mem.size(),
                                /*retry_on_failure=*/true));
        se::DeviceAddressBase result_buffer = allocated_buffer.Release();
        if (run_options.stream() != nullptr) {
          ABSL_RETURN_IF_ERROR(
              run_options.stream()->MemcpyD2D(&result_buffer, mem, mem.size()));
        }
        mem = result_buffer;
      }
    }
    RawSEDeviceMemory::ConstructDelayed(std::move(buf), mem, local_device_state,
                                        allocator);
    return absl::OkStatus();
  };
  ShapedBuffer released_ssb = ssb.release();
  if (released_ssb.on_device_shape().IsTuple()) {
    int tuple_count = released_ssb.on_device_shape().tuple_shapes().size();
    for (int i = 0; i < tuple_count; ++i) {
      ABSL_RETURN_IF_ERROR(set_memory(released_ssb.buffer({i}), i));
    }
    se_to_be_released.push_back(se::ScopedDeviceAddress<uint8_t>(
        released_ssb.buffer({}), local_device_state->local_device_id().value(),
        allocator));
  } else {
    ABSL_RETURN_IF_ERROR(set_memory(released_ssb.buffer({}), 0));
  }
  for (ShapeTree<PjRtStreamExecutorExecutionInput>& input : arguments) {
    for (auto& v : input) {
      if (v.second.is_donated) {
        if (!output_args.contains(&*v.second.buf)) {
          v.second.buf->UnsafeReleaseMemory();
        }
      }
    }
  }
  return PjRtStreamExecutorExecutionOutput({{}, std::move(se_to_be_released)});
}

// Enqueues a computation onto the compute stream. Each buffer returned in
// device_buffers has a usage hold added that must be dropped on error or
// converted on success.
// When `options` has non-zero `launch_id`, use `launch_id` instead of `run_id`
// to initialize `run_options`.
PjRtRawLoadedExecutable::RawExecuteResult
PjRtStreamExecutorRawLoadedExecutable::Execute(
    const ExecuteOptions& options, absl::Span<const PjRtRawBufferRef> inputs,
    absl::Span<const PjRtRawBufferRef> results,
    PjRtDeviceEventRefVector extra_deps, PjRtDeviceEventRefVector control_deps,
    bool is_predetermined_error, bool fill_future) && {
  const uint64_t start_time_usecs = tsl::Env::Default()->NowMicros();
  int device_ordinal = local_device_id_.value();
  LocalDeviceState* device_state = raw_client_->device_state(local_device_id_);
  const CompileOptions& compile_options = se_executable_->compile_options();

  tsl::profiler::TraceMe trace([&] {
    return tsl::profiler::TraceMeEncode(
        absl::StrFormat("[%d] PjRtStreamExecutorRawLoadedExecutable::Execute",
                        device_ordinal),
        {{"replica", replica_}, {"partition", partition_}});
  });

  VLOG(3) << "Replica " << replica_ << ", partition " << partition_
          << " mapped to device ordinal for execution: " << device_ordinal;

  // The choice of where we wait is arbitrary; the reason for the wait is
  // pacing to avoid problems such as memory fragmentation and running ahead
  // too far, not for correctness. Placing it before the executable launch
  // allows the inputs for the next executable to be fetched even if the
  // launch is delayed.
  std::shared_ptr<Semaphore::ScopedReservation> compute_reservation;
  if (std::optional<Semaphore>& compute_semaphore =
          device_state->compute_semaphore();
      compute_semaphore.has_value()) {
    tsl::profiler::TraceMe traceme([&] {
      return absl::StrFormat("ComputeSemaphoreAcquire [capacity=%d, value=%d]",
                             compute_semaphore->capacity(),
                             compute_semaphore->value());
    });
    compute_reservation = std::make_shared<Semaphore::ScopedReservation>(
        compute_semaphore->ScopedAcquire(1));
  }
  // The devices of a process launch concurrently, sharing these options.
  // Writing to the shared options' incarnations would need synchronisation.
  const gpu::GpuExecutableRunOptions* gpu_run_options =
      raw_client_->gpu_run_options();
  const GpuMultiSliceConfig* multi_slice_config =
      options.multi_slice_config != nullptr
          ? options.multi_slice_config->down_cast<GpuMultiSliceConfig>()
          : raw_client_->multi_slice_config();
  std::shared_ptr<gpu::GpuExecutableRunOptions> launch_gpu_run_options;
  if (gpu_run_options && !options.incarnations.empty() &&
      multi_slice_config != nullptr) {
    absl::flat_hash_map<GlobalDeviceId, IncarnationId> device_incarnations;
    for (const auto& [device_id, process_id] :
         multi_slice_config->device_to_process()) {
      int task_id = process_id.value();

      auto it = options.incarnations.find(task_id);
      if (it == options.incarnations.end()) {
        // The task might be dead.
        LOG(WARNING) << "Incarnation for task " << task_id << " not found";
        continue;
      }
      device_incarnations[device_id] = it->second;
    }
    launch_gpu_run_options =
        std::make_shared<gpu::GpuExecutableRunOptions>(*gpu_run_options);
    launch_gpu_run_options->set_incarnations(std::move(device_incarnations));
    gpu_run_options = launch_gpu_run_options.get();
  }

  // Keep these vectors empty when all outputs use the primary execute event.
  // `results` is empty when the execution has a predetermined error; all
  // outputs then fall back to the primary (error) event.
  std::vector<PjRtDeviceEventPromiseRef> result_definition_event_promises;
  std::vector<PjRtDeviceEventRef> result_definition_events;
  if (!compile_options.individually_defined_output_indices.empty() &&
      !results.empty()) {
    result_definition_event_promises.resize(results.size());
    result_definition_events.resize(results.size());
    for (int result_index :
         compile_options.individually_defined_output_indices) {
      DCHECK_LT(static_cast<size_t>(result_index), results.size());
      auto promise = tsl::MakeRef<PjRtStreamExecutorDeviceEventPromise>(
          raw_client_, device_state, raw_client_->async_work_runner());
      result_definition_events[result_index] = promise->event().CopyRef();
      result_definition_event_promises[result_index] =
          PjRtDeviceEventPromiseRef(std::move(promise));
    }
  }

  auto launch_on_device =
      [device_state, gpu_run_options = gpu_run_options,
       launch_gpu_run_options = std::move(launch_gpu_run_options),
       launch_id = options.launch_id, run_id = run_id_, seed = options.seed,
       context = options.context, custom_options = options.custom_options,
       raw_client = raw_client_, local_device_id = local_device_id_,
       device_assignment = device_assignment_, is_predetermined_error,
       compute_reservation = std::move(compute_reservation),
       send_callbacks = options.send_callbacks,
       recv_callbacks = options.recv_callbacks,
       inputs = std::vector<PjRtRawBufferRef>(inputs.begin(), inputs.end()),
       results = std::vector<PjRtRawBufferRef>(results.begin(), results.end()),
       executable = executable_, execution_profile = options.execution_profile,
       parameter_is_tupled_arguments =
           compile_options.parameter_is_tupled_arguments,
       replica = replica_, partition = partition_,
       host_callback_idx = host_callback_idx_,
       extra_deps = std::move(extra_deps),
       result_definition_event_promises =
           std::move(result_definition_event_promises),
       control_deps = std::move(control_deps)]() mutable -> PjRtDeviceEventRef {
    // Create PjRt<->StreamExecutor adaptors to send/recv device memory as PjRt
    // chunks via the user-provided callbacks. Send operations are scheduled in
    // the client thread pool. Sends are issued from this thread, so the send
    // adaptor records their completion events directly in `send_events`.
    std::vector<AsyncValueRef<std::unique_ptr<se::Event>>> send_events;
    SendDeviceMemoryFunction send_device_memory =
        ConvertSendCallbacksToSendFunction(host_callback_idx, send_callbacks,
                                           raw_client->async_work_runner(),
                                           &send_events);
    RecvDeviceMemoryFunction recv_device_memory =
        ConvertRecvCallbacksToRecvFunction(host_callback_idx, recv_callbacks);

    ExecutableRunOptions run_options;
    run_options.set_stream(device_state->compute_stream());
    run_options.set_device_ordinal(device_state->local_device_id().value());
    run_options.set_local_device_count(
        raw_client->client() != nullptr ? raw_client->client()->device_count()
                                        : raw_client->local_device_count());

    run_options.set_physical_device_ordinal(
        device_state->local_hardware_id().value());
    run_options.set_host_to_device_stream(
        device_state->host_to_device_stream());
    run_options.set_device_to_host_stream(
        device_state->GetDeviceToHostStream());
    run_options.set_allocator(raw_client->allocator());
    run_options.set_intra_op_thread_pool(
        raw_client->client() != nullptr
            ? raw_client->client()
                  ->backend()
                  .eigen_intra_op_thread_pool_device()
            : nullptr);
    run_options.set_device_assignment(device_assignment.get(),
                                      LogicalDeviceId{replica, partition});
    run_options.set_run_id(run_id);
    run_options.set_rng_seed(seed);
    run_options.set_gpu_executable_run_options(std::move(gpu_run_options));
    run_options.set_launch_id(launch_id);
    run_options.set_send_device_memory_function(&send_device_memory);
    run_options.set_recv_device_memory_function(&recv_device_memory);
    run_options.set_execution_profile(execution_profile);
    if (run_options.launch_id() != 0) {
      VLOG(3) << "launch id for " << executable->executable()->name() << ": "
              << run_options.launch_id();
    }
    if (context != nullptr) {
      run_options.set_ffi_execution_context(&context->ffi_context());
    }
    run_options.set_custom_options(custom_options);

    absl::Status predetermined_error;
    for (size_t i = 0; i < extra_deps.size(); ++i) {
      const auto& event = extra_deps[i];
      if (auto ev = event.down_cast<BufferSequencingEvent>()) {
        ev->WaitForEventOnStream(device_state->compute_stream());
        if (ev->IsPredeterminedError()) {
          if (predetermined_error.ok()) {
            predetermined_error = ev->GetDefinedStatus();
          }
        }
      } else if (event) {
        xla::BlockUntilReady(event);
        if (auto error = event.GetErrorIfPresent()) {
          if (predetermined_error.ok()) {
            predetermined_error = *error;
          }
        }
      }
    }

    for (size_t i = 0; i < control_deps.size(); ++i) {
      const auto& event = control_deps[i];
      if (auto ev = event.down_cast<BufferSequencingEvent>()) {
        ev->WaitForEventOnStream(device_state->compute_stream());
      } else if (event) {
        xla::BlockUntilReady(event);
      }
    }

    if (is_predetermined_error) {
      if (predetermined_error.ok()) {
        predetermined_error =
            absl::InternalError("Unknown predetermined error");
      }
    }

    std::shared_ptr<uint64_t> start_time_ns;
    std::optional<uint64_t> key = xla::GetDeviceTimeMeasurementKey();
    // Record the start time of the execution by placing a callback on the
    // stream directly before the execution. If this callback is added, another
    // callback will be added directly after the execution to record the elapsed
    // device time.
    if (key.has_value()) {
      start_time_ns = std::make_shared<uint64_t>();
      auto status = device_state->ThenExecuteCallback(
          device_state->compute_stream(),
          [start_time_ns]() {
            *start_time_ns = tsl::Env::Default()->NowNanos();
          },
          nullptr, "RecordExecuteStart");
      if (!status.ok()) {
        StallStreamOnError(device_state, device_state->compute_stream());
        LOG(ERROR) << "Problem registering Execute start time: " << status;
        *start_time_ns = tsl::Env::Default()->NowNanos();
      }
    }

    VLOG(1) << "Start calling RunAsync for " << executable->executable()->name()
            << ", device_ordinal=" << local_device_id.value()
            << ", run_id=" << run_options.run_id().ToInt();

    if (VLOG_IS_ON(2)) {
      absl::string_view executable_name = executable->executable()->name();
      absl::Status host_callback_status = run_options.stream()->DoHostCallback(
          [executable_name, launch_id(run_options.run_id().ToInt()),
           local_device_id]() {
            VLOG(2) << "Start device execution for " << executable_name
                    << ", launch_id: " << launch_id
                    << ", device_ordinal: " << local_device_id.value();
          });
      if (!host_callback_status.ok()) {
        LOG(WARNING)
            << "Failed to do host callback for start device execution for "
            << executable_name << ", status = " << host_callback_status;
      }
    }

    absl::StatusOr<PjRtStreamExecutorExecutionOutput> result_buffer_or_status;
    if (predetermined_error.ok()) {
      result_buffer_or_status =
          RunAsync(*executable, raw_client, device_state, inputs, results,
                   absl::MakeSpan(result_definition_event_promises),
                   run_options, parameter_is_tupled_arguments);
    } else {
      result_buffer_or_status = predetermined_error;
    }

    if (VLOG_IS_ON(2)) {
      absl::string_view executable_name = executable->executable()->name();
      absl::Status host_callback_status = run_options.stream()->DoHostCallback(
          [executable_name, launch_id(run_options.run_id().ToInt()),
           local_device_id]() {
            VLOG(2) << "Finish device execution for " << executable_name
                    << ", launch_id: " << launch_id
                    << ", device_ordinal: " << local_device_id.value();
          });
      if (!host_callback_status.ok()) {
        LOG(WARNING)
            << "Failed to do host callback for start device execution for "
            << executable_name << ", status = " << host_callback_status;
      }
    }

    VLOG(1) << "Finish calling RunAsync for "
            << executable->executable()->name()
            << ", device_ordinal=" << local_device_id.value()
            << ", run_id=" << run_options.run_id().ToInt()
            << ", replica=" << replica << ", partition=" << partition
            << ", completed, ok=" << result_buffer_or_status.ok();

    // Add a callback on the stream to record the elapsed device time of the
    // executable execution.
    //
    // Do not place other callbacks between the callback recording the start
    // time and this callback because their execution time will incorrectly
    // count toward device execution time.
    //
    // This callback is only added if there is a valid key to guarantee that
    // either both or none of the device time measurement callbacks are added to
    // the stream, and to avoid needing a mutex.
    if (key.has_value()) {
      auto status = device_state->ThenExecuteCallback(
          device_state->compute_stream(),
          [key, start_time_ns,
           device_type = GetDeviceType(raw_client->platform_id())]() {
            auto elapsed =
                absl::FromUnixNanos(tsl::Env::Default()->NowNanos()) -
                absl::FromUnixNanos(*start_time_ns);
            xla::RecordDeviceTimeMeasurement(*key, elapsed, device_type);
          },
          nullptr, "RecordExecuteFinish");
      if (!status.ok()) {
        LOG(ERROR) << "Error logging device time.";
        StallStreamOnError(device_state, device_state->compute_stream());
        auto device_type = GetDeviceType(raw_client->platform_id());
        auto elapsed = absl::FromUnixNanos(tsl::Env::Default()->NowNanos()) -
                       absl::FromUnixNanos(*start_time_ns);
        xla::RecordDeviceTimeMeasurement(*key, elapsed, device_type);
      }
    }

    static constexpr absl::string_view kExecutableName = "executable_name";
    const auto add_error_context = [&](absl::Status status) {
      status.SetPayload(kExecutableName,
                        absl::Cord(executable->executable()->name()));
      return status;
    };

    auto definition_event = [&]() -> PjRtDeviceEventRef {
      se::Stream* stream = device_state->compute_stream();

      if (!result_buffer_or_status.ok()) {
        StallStreamOnError(device_state, stream);
        absl::Status error =
            add_error_context(result_buffer_or_status.status());

        // Sends scheduled before the failure may still be running user send
        // callbacks. Don't report the error until they complete, because
        // callers may destroy the callback state once the execution is done.
        std::vector<AsyncValueRef<std::unique_ptr<se::Event>>> pending_sends;
        for (auto& send_event : send_events) {
          if (!send_event.IsAvailable()) {
            pending_sends.push_back(std::move(send_event));
          }
        }
        // If there are no pending sends, we can report the error immediately.
        if (pending_sends.empty()) {
          return raw_client->CreateErrorDeviceEvent(std::move(error));
        }
        // Otherwise, use a promise to report error once pending sends complete.
        auto promise = tsl::MakeRef<PjRtStreamExecutorDeviceEventPromise>(
            raw_client, device_state, raw_client->async_work_runner());
        PjRtDeviceEventRef error_event = promise->event().CopyRef();
        tsl::RunWhenReady(
            absl::MakeConstSpan(pending_sends),
            [promise = std::move(promise), error = std::move(error),
             // Keep the pending sends alive until the callback completes.
             pending_sends = pending_sends]() mutable {
              promise->SetError(std::move(error));
            });
        return error_event;
      }
      absl::StatusOr<BufferSequencingEventRef> definition_event_or =
          device_state->GetEventForComputeStreamSyncPoint(
              device_state->GetNextComputeStreamSyncPoint(),
              raw_client->async_work_runner());
      if (!definition_event_or.ok()) {
        StallStreamOnError(device_state, stream);
        return raw_client->CreateErrorDeviceEvent(
            add_error_context(definition_event_or.status()));
      }
      definition_event_or.value()->AddErrorContext(
          kExecutableName, std::string(executable->executable()->name()));
      return PjRtDeviceEventRef(*std::move(definition_event_or));
    }();
    for (PjRtDeviceEventPromiseRef& promise_ref :
         result_definition_event_promises) {
      if (PjRtDeviceEventPromiseRef promise = std::move(promise_ref)) {
        promise.Set(definition_event);
      }
    }
    if (device_state->allocation_model() == LocalDeviceState::kSynchronous &&
        result_buffer_or_status.ok()) {
      // If we used a transient tuple for the arguments we donated its root
      // table buffer. In that case, and/or if we donated any input buffers that
      // were not aliased, the donated buffers are going to be passed back to us
      // via the execution output. We need to ensure they aren't freed until
      // after execution completes. (Currently XLA does not support aliasing
      // tuple tables, so if any donated parameter is a tuple there will be
      // donated but unaliased buffers.)
      std::vector<tsl::AsyncValueRef<RawSEDeviceMemory>> buffers_to_release;
      buffers_to_release.reserve(results.size() + inputs.size());
      for (auto& node : results) {
        auto* cpp_buf = node->down_cast<PjRtStreamExecutorRawBuffer>();
        CHECK(cpp_buf != nullptr) << "Not a StreamExecutor raw buffer";
        buffers_to_release.push_back(cpp_buf->device_buffer());
      }
      for (auto& node : inputs) {
        auto* cpp_buf = node->down_cast<PjRtStreamExecutorRawBuffer>();
        CHECK(cpp_buf != nullptr) << "Not a StreamExecutor raw buffer";
        buffers_to_release.push_back(cpp_buf->device_buffer());
      }
      definition_event.AndThen(
          [to_be_released = std::move(result_buffer_or_status->to_be_released),
           se_donated_memory =
               std::move(result_buffer_or_status->se_to_be_released),
           exe = executable, reservation = compute_reservation,
           assignment = device_assignment,
           buffers_to_release{std::move(buffers_to_release)}]() mutable {});
    } else {
      std::vector<tsl::AsyncValueRef<RawSEDeviceMemory>> buffers_to_release;
      if (result_buffer_or_status.ok()) {
        buffers_to_release = std::move(result_buffer_or_status->to_be_released);
      }
      definition_event.AndThen(
          [exe = executable, reservation = compute_reservation,
           assignment = device_assignment,
           buffers_to_release = std::move(buffers_to_release)]() {});
    }
    return definition_event;
  };
  PjRtDeviceEventRef definition_event;
  if (device_state->async_dispatch_thread()) {
    auto definition_event_promise =
        tsl::MakeRef<PjRtStreamExecutorDeviceEventPromise>(
            raw_client_, device_state, raw_client_->async_work_runner());
    definition_event = definition_event_promise->event().CopyRef();
    device_state->async_dispatch_thread()->Schedule(tsl::WithCurrentContext(
        [launch_on_device = std::move(launch_on_device),
         promise = std::move(definition_event_promise)]() mutable {
          promise->Set(launch_on_device());
        }));
  } else {
    definition_event = launch_on_device();
  }

  std::optional<Future<>> maybe_future;
  if (fill_future) {
    auto [promise, future] = MakePromise<>();
    maybe_future = std::move(future);
    definition_event.AndThen(
        [promise = std::move(promise),
         av = definition_event.down_cast<BufferSequencingEvent>()]() mutable {
          absl::Status s;
          if (const absl::Status* error = av.GetErrorIfPresent()) {
            s = *error;
          }
          promise.Set(std::move(s));
        });
  }
  metrics::ReportExecutableEnqueueTime(tsl::Env::Default()->NowMicros() -
                                       start_time_usecs);

  PjRtRawLoadedExecutable::RawExecuteResult execute_results;
  execute_results.future = std::move(maybe_future);
  execute_results.result_definition_events =
      std::move(result_definition_events);
  execute_results.primary_execute_event = std::move(definition_event);
  return execute_results;
}

void PjRtStreamExecutorRawClient::RecordMemoryStats() {
  for (const std::unique_ptr<LocalDeviceState>& local_device_state :
       local_device_states_) {
    RecordMemoryStats(local_device_state.get());
  }
}

void PjRtStreamExecutorRawClient::LaunchOnDevice(
    LocalDeviceId device_id, PjRtOnceCallbackRef execute_fn) const {
  device_state(device_id)->execute_thread()->Schedule(
      tsl::WithCurrentContext(ToAnyInvocable(std::move(execute_fn))));
}

namespace {

absl::StatusOr<absl::string_view> MemoryKindFromSimpleShape(
    const Shape& shape, absl::string_view default_memory_kind) {
  if (!shape.has_layout()) {
    return default_memory_kind;
  }
  switch (shape.layout().memory_space()) {
    case Layout::kHostMemorySpace:
      return PinnedHostMemorySpace::kKind;
    case Layout::kGenericFastMemorySpace:
    case Layout::kCollectiveMemorySpace:
    case Layout::kDefaultMemorySpace:
      return default_memory_kind;
    default:
      return InvalidArgument("Unexpected memory space %d in output layout",
                             shape.layout().memory_space());
  }
}

absl::StatusOr<std::vector<absl::string_view>> MemoryKindsFromShape(
    const Shape& shape, absl::string_view default_memory_kind) {
  if (!shape.IsTuple()) {
    ABSL_ASSIGN_OR_RETURN(absl::string_view memory_kind,
                     MemoryKindFromSimpleShape(shape, default_memory_kind));
    return {{memory_kind}};
  }
  std::vector<absl::string_view> result;
  result.reserve(shape.tuple_shapes().size());
  for (const auto& element_shape : shape.tuple_shapes()) {
    ABSL_ASSIGN_OR_RETURN(
        absl::string_view element_memory_kind,
        MemoryKindFromSimpleShape(element_shape, default_memory_kind));
    result.push_back(element_memory_kind);
  }
  return result;
}

}  // namespace

absl::StatusOr<std::shared_ptr<DeviceAssignment>>
PjRtStreamExecutorRawClient::UpdateCompileOptions(
    int process_index, const PjRtTopologyDescription& topology,
    CompileOptions* options, bool lookup_addressable_devices) {
  ExecutableBuildOptions& build_options = options->executable_build_options;
  if (!build_options.compile_thread_pool()) {
    build_options.set_compile_thread_pool(&compile_thread_pool_);
  }
  if (!build_options.device_allocator()) {
    build_options.set_device_allocator(allocator());
  }

  auto layout_callback = [local_client = client(),
                          options](const HloModule& module)
      -> absl::StatusOr<std::pair<std::vector<Shape>, Shape>> {
    ExecutableBuildOptions build_options = options->executable_build_options;
    std::vector<const Shape*> argument_layout_pointers;
    std::optional<std::vector<Shape>> argument_layouts =
        options->argument_layouts;
    Shape result_layout;
    const bool allow_auto_layout =
        build_options.has_debug_options() &&
        build_options.debug_options().xla_pjrt_allow_auto_layout_in_hlo();
    ABSL_RETURN_IF_ERROR(DetermineArgumentLayoutsFromCompileOptions(
        XlaComputation(module.ToProto()),
        [local_client,
         allow_auto_layout](Shape shape) -> absl::StatusOr<Shape> {
          if (allow_auto_layout && !shape.has_layout()) {
            return shape;
          }
          return local_client->backend()
              .transfer_manager()
              ->ChooseCompactLayoutForShape(shape);
        },
        argument_layouts, &build_options, &argument_layout_pointers));
    result_layout = *build_options.result_layout();
    return std::make_pair(*argument_layouts, result_layout);
  };

  build_options.set_layout_canonicalization_callback(layout_callback);
  UpdateCompileOptionsTopology(topology, options);

  // We don't look up devices when it is not required. It could fail if
  // we look up a device ID on a client with a different topology.
  // Note that we always look up devices for XLA GPU shard autotuning, as it
  // needs to know the number of processes and the current process index.
  const bool use_xla_gpu_shard_autotuning =
      build_options.has_debug_options() &&
      build_options.debug_options().xla_gpu_shard_autotuning();
  if (!lookup_addressable_devices && !use_xla_gpu_shard_autotuning) {
    if (build_options.device_ordinal() < 0) {
      build_options.set_device_ordinal(client()->default_device_ordinal());
    }
    return std::shared_ptr<DeviceAssignment>();
  }

  std::shared_ptr<DeviceAssignment> device_assignment;

  int num_replicas;
  int num_partitions;
  ABSL_RETURN_IF_ERROR(ParseDeviceAssignmentCompileOptions(
      options->compile_portable_executable, &options->executable_build_options,
      [&topology, process_index](int num_replicas, int num_partitions) {
        return topology.GetDefaultDeviceAssignment(
            process_index, num_replicas, std::nullopt, num_partitions, nullptr);
      },
      &num_replicas, &num_partitions, &device_assignment));

  if (device_assignment != nullptr) {
    absl::flat_hash_set<int> all_process_indices;
    std::optional<int> this_process_index;
    bool has_device_oridinal = false;
    for (int replica = 0; replica < num_replicas; ++replica) {
      for (int partition = 0; partition < num_partitions; ++partition) {
        int64_t device_id = (*device_assignment)(replica, partition);
        GlobalDeviceId global_device_id(device_id);

        ProcessId process_id;
        int local_device_id;
        ABSL_ASSIGN_OR_RETURN(
            std::tie(process_id, local_device_id),
            topology.ProcessIdAndIndexOnProcessForLogicalDeviceOfDefaultType(
                global_device_id));

        all_process_indices.insert(process_id.value());
        if (process_id.value() != process_index) {
          VLOG(3) << "Non-local device: " << device_id;
          continue;
        }
        if (!this_process_index.has_value()) {
          this_process_index = all_process_indices.size() - 1;
          if (LocalDeviceState* local_device =
                  device_state(LocalDeviceId(local_device_id));
              local_device != nullptr) {
            int device_ordinal = local_device->executor()->device_ordinal();
            has_device_oridinal = true;
            build_options.set_device_ordinal(device_ordinal);
          } else if (local_device_id >= 0 &&
                     local_device_id <
                         client()->backend().stream_executors().size()) {
            int device_ordinal = client()
                                     ->backend()
                                     .stream_executors()[local_device_id]
                                     ->device_ordinal();
            has_device_oridinal = true;
            build_options.set_device_ordinal(device_ordinal);
          }
        }
      }
    }
    if (!has_device_oridinal) {
      if (build_options.device_ordinal() < 0) {
        build_options.set_device_ordinal(client()->default_device_ordinal());
      }
    }
    if (this_process_index.has_value()) {
      build_options.set_process_index(*this_process_index);
      build_options.set_process_count(all_process_indices.size());
    }
  }
  return device_assignment;
}

absl::StatusOr<PjRtExecutableRef> PjRtStreamExecutorRawClient::CompileInternal(
    const XlaComputation& computation,
    const std::vector<const Shape*>& argument_layout_pointers,
    LayoutCanonicalizationCallback layout_canonicalization_callback,
    int process_index,
    std::optional<std::shared_ptr<KeyValueStoreInterface>> key_value_store,
    const PjRtTopologyDescription* topology,
    const PjRtTopologyDescription& target_topology, CompileOptions options) {
  tsl::profiler::TraceMe traceme("PjRtStreamExecutorClient::CompileInternal");
  VLOG(1) << "PjRtStreamExecutorClient::CompileInternal";
  if (key_value_store.has_value() &&
      !options.executable_build_options.key_value_store()) {
    options.executable_build_options.set_key_value_store(*key_value_store);
  }
  auto input_options = options;

  ABSL_RETURN_IF_ERROR(options.ApplyAllOptionOverrides());
  ABSL_ASSIGN_OR_RETURN(
      auto device_assignment,
      UpdateCompileOptions(
          process_index, target_topology, &options,
          /*lookup_addressable_devices=*/topology == &target_topology));

  // It is important to set the canonicalization callback after creating
  // a copy of the options so that the executable's options remain without
  // the callback - the callback would break the executable's serializability.
  if (layout_canonicalization_callback) {
    options.executable_build_options.set_layout_canonicalization_callback(
        layout_canonicalization_callback);
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::unique_ptr<LocalExecutable>> local_executables,
      client()->Compile(computation, argument_layout_pointers,
                        options.executable_build_options));

  const bool xla_dump_hlo_unoptimized_snapshots =
      options.executable_build_options.has_debug_options() &&
      options.executable_build_options.debug_options()
          .xla_dump_hlo_unoptimized_snapshots();

  if (local_executables.empty()) {
    return Internal("No local executable");
  }
  if (local_executables.size() != 1) {
    return Unimplemented("Multiple executables are not supported");
  }

  Executable* built_executable = local_executables[0]->executable();
  if (!built_executable->has_module()) {
    return absl::InternalError("Executable does not have HLO modules.");
  }
  const auto& hlo_module = built_executable->module();

  const int num_replicas = hlo_module.config().replica_count();
  const int num_partitions = hlo_module.config().num_partitions();
  const std::string name = hlo_module.name();
  const std::string fingerprint = hlo_module.GetFingerprint128();

  ABSL_ASSIGN_OR_RETURN(
      auto default_memory_space,
      StreamExecutorExecutable::GetDefaultMemoryKind(target_topology));

  return tsl::MakeRef<StreamExecutorExecutable>(
      target_topology.platform_id(), std::move(input_options),
      xla_dump_hlo_unoptimized_snapshots
          ? std::make_optional(computation.proto())
          : std::nullopt,
      std::move(local_executables[0]), client(), num_replicas, num_partitions,
      name, fingerprint, default_memory_space);
}

absl::StatusOr<PjRtExecutableRef> PjRtStreamExecutorRawClient::CrossCompile(
    const XlaComputation& computation, CompileOptions options,
    int process_index,
    std::optional<std::shared_ptr<KeyValueStoreInterface>> key_value_store,
    const PjRtTopologyDescription* topology,
    const PjRtTopologyDescription& target_topology) {
  std::vector<const Shape*> argument_layout_pointers;
  const ExecutableBuildOptions& build_options =
      options.executable_build_options;
  const bool allow_auto_layout =
      build_options.has_debug_options() &&
      build_options.debug_options().xla_pjrt_allow_auto_layout_in_hlo();
  ABSL_RETURN_IF_ERROR(DetermineArgumentLayoutsFromCompileOptions(
      computation,
      [local_client = client(),
       allow_auto_layout](Shape shape) -> absl::StatusOr<Shape> {
        if (allow_auto_layout && !shape.has_layout()) {
          return shape;
        }
        return local_client->backend()
            .transfer_manager()
            ->ChooseCompactLayoutForShape(shape);
      },
      options.argument_layouts, &options.executable_build_options,
      &argument_layout_pointers));
  return CompileInternal(computation, argument_layout_pointers,
                         /* layout_canonicalization_callback = */ nullptr,
                         process_index, key_value_store, topology,
                         target_topology, options);
}

absl::StatusOr<PjRtExecutableRef> PjRtStreamExecutorRawClient::CrossCompile(
    MaybeOwningMlirModule module, CompileOptions options, int process_index,
    std::optional<std::shared_ptr<KeyValueStoreInterface>> key_value_store,
    const PjRtTopologyDescription* topology,
    const PjRtTopologyDescription& target_topology) {
  int module_id = HloModule::GetNextUniqueModuleId();
  ABSL_RETURN_IF_ERROR(pjrt::MaybeDumpCompileInputs(options, module.mlir_module(),
                                               target_topology, module_id));

  XlaComputation xla_computation;
  ExecutableBuildOptions& exec_build_options = options.executable_build_options;
  auto chlo_opts = gpu_run_options() == nullptr
                       ? mlir::mhlo::getDefaultChloToHighLevelMhloOptions()
                       : mlir::mhlo::getGpuChloToHighLevelMhloOptions();

  ABSL_RETURN_IF_ERROR(MlirToXlaComputation(
      module.mlir_module(), xla_computation,
      /*use_tuple_args=*/options.parameter_is_tupled_arguments,
      /*return_tuple=*/false, &exec_build_options, chlo_opts));
  xla_computation.mutable_proto()->set_pjrt_id(module_id);

  ABSL_ASSIGN_OR_RETURN(std::vector<MemorySpaceColor> arg_memory_spaces,
                   GetArgMemoryKinds(module.mlir_module()));
  ABSL_ASSIGN_OR_RETURN(std::vector<MemorySpaceColor> out_memory_spaces,
                   GetOutputMemoryKinds(module.mlir_module()));

  // If the compile options specify argument layout, then let's
  // fall back to using the options to determine layouts.
  if (options.argument_layouts) {
    return CrossCompile(xla_computation, options, process_index,
                        key_value_store, topology, target_topology);
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<LayoutMode> arg_layout_modes,
                   GetArgLayoutModes(module.mlir_module()));
  ABSL_ASSIGN_OR_RETURN(std::vector<LayoutMode> out_layout_modes,
                   GetOutputLayoutModes(module.mlir_module()));

  // MLIR module no longer required - release any memory if owned.
  module = MaybeOwningMlirModule();

  // If auto-sharding modifies shapes of arguments and/or result,
  // we get a callback to restore the layouts. Let us restore the layouts
  // according to the attributes we parsed from MLIR.
  auto layout_callback = [local_client = client(), &arg_layout_modes,
                          &out_layout_modes, &arg_memory_spaces,
                          &out_memory_spaces](const HloModule& module)
      -> absl::StatusOr<std::pair<std::vector<Shape>, Shape>> {
    XlaComputation xla_computation(XlaComputation(module.ToProto()));
    return LayoutModesToXlaShapes(
        xla_computation, arg_layout_modes, out_layout_modes, arg_memory_spaces,
        out_memory_spaces,
        [local_client](Shape shape) -> absl::StatusOr<Shape> {
          return local_client->backend()
              .transfer_manager()
              ->ChooseCompactLayoutForShape(shape);
        });
  };

  // This call will update result_layout in options.executable_build_options.
  ABSL_ASSIGN_OR_RETURN(auto arg_layouts_and_pointers,
                   LayoutModesToXla(
                       xla_computation, arg_layout_modes, out_layout_modes,
                       arg_memory_spaces, out_memory_spaces,
                       [this](Shape shape) -> absl::StatusOr<Shape> {
                         return this->client()
                             ->backend()
                             .transfer_manager()
                             ->ChooseCompactLayoutForShape(shape);
                       },
                       options.executable_build_options));

  return CompileInternal(xla_computation, arg_layouts_and_pointers.second,
                         layout_callback, process_index, key_value_store,
                         topology, target_topology, options);
}

absl::Status PjRtStreamExecutorExecutableLoadState::Preload(
    PjRtExecutableInterface* executable) {
  auto* se_executable = executable != nullptr
                            ? executable->down_cast<StreamExecutorExecutable>()
                            : nullptr;
  if (se_executable == nullptr) {
    return absl::InvalidArgumentError("Expected StreamExecutorExecutable.");
  }
  return se_executable->GetOrLoadExecutable(raw_client_->client()).status();
}

absl::StatusOr<PjRtExecutableLoadStateRef>
PjRtStreamExecutorRawClient::MakeLoadState(const LoadOptions& load_options) {
  return tsl::MakeRef<PjRtStreamExecutorExecutableLoadState>(this);
}

tsl::AsyncValueRef<PjRtExecutable>
PjRtStreamExecutorRawClient::ToAsyncExecutable(
    PjRtExecutableRef executable) const {
  return ToAsyncExecutableForType<StreamExecutorExecutable>(
      std::move(executable), "StreamExecutorExecutable");
}

std::pair<tsl::AsyncValueRef<PjRtExecutable>,
          PjRtRawClient::PjRtFulfillAsyncExecutableCallback>
PjRtStreamExecutorRawClient::CreateLinkedExecutablePromise() const {
  return CreateLinkedExecutablePromiseForType<StreamExecutorExecutable>();
}

bool PjRtStreamExecutorRawClient::IsHostMemoryPinned(const void* ptr,
                                                     uint64_t size) const {
  return executor_->IsHostMemoryPinned(ptr, size);
}

absl::Status PjRtStreamExecutorRawClient::WaitOnStream(
    LocalDeviceId local_device_id, PjRtDeviceEventRef event,
    std::intptr_t stream) {
  return event.down_cast<BufferSequencingEvent>()->WaitForEventOnExternalStream(
      stream);
}

void PjRtStreamExecutorRawClient::ScheduleRemoteSend(
    LocalDeviceId local_device_id, int memory_kind_id,
    PjRtRawBufferRef raw_buffer, PjRtDeviceEventRefVector definition_events,
    PjRtDeviceEventPromiseRef usage_event_promise,
    Future<std::string> serialized_descriptor,
    PjRtBuffer::RemoteSendCallback on_done) {
  auto error =
      absl::UnimplementedError("ScheduleRemoteSend is not implemented.");
  on_done(error, /*sends_were_enqueued=*/false);
  usage_event_promise.SetError(error);
}

absl::StatusOr<PjRtDeviceEventRefVector>
PjRtStreamExecutorRawClient::CrossHostReceiveBuffersInto(
    absl::Span<const PjRtRawBufferRef> buffers,
    PjRtCrossHostRecvNotifier notifier,
    PjRtDeviceEventSpan transfer_dependency_avs) {
  return absl::UnimplementedError(
      "CrossHostReceiveBuffersInto is not implemented.");
}

absl::StatusOr<PjRtDeviceEventRefVector>
PjRtStreamExecutorRawClient::CrossHostTransferBuffers(
    PjRtDeviceEventRefVector transfer_dependencies,
    std::vector<CommonPjRtClient::CrossHostTransferSpec> transfer_specs) {
  return absl::UnimplementedError(
      "CrossHostTransferBuffers is not implemented.");
}

}  // namespace xla
