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

#include "xla/backends/gpu/runtime/gpu_executable_buffer_allocator.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/analysis/gpu_memory_space_assignment.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/command_buffer_thunk.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/runtime/gpu_executable_va_remap_allocator.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk_executor.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_address_handle.h"
#include "xla/stream_executor/device_address_vmm_allocator.h"
#include "xla/stream_executor/gpu/gpu_executor.h"
#include "xla/stream_executor/memory_space.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "tsl/profiler/lib/traceme.h"

namespace xla::gpu {
namespace {

// True for allocations that GenerateBufferAllocations obtains from the device
// memory allocator: everything that is not a parameter, a constant, a
// persistent buffer, or a thread-local buffer.
bool IsTransientAllocation(const BufferAllocation& allocation) {
  return !allocation.is_thread_local() &&
         !allocation.is_entry_computation_parameter() &&
         !allocation.is_constant() && !allocation.is_persistent();
}

// True for allocations in the collective memory space S(1).
bool IsCollectiveMemoryAllocation(const BufferAllocation& allocation) {
  return allocation.color() ==
         static_cast<int64_t>(MemorySpaceColor::kCollective);
}

absl::Status CheckAlignment(const BufferAllocation& allocation,
                            se::DeviceAddressBase buffer, int arg_idx) {
  const int64_t expected_alignment = [&] {
    if (allocation.is_entry_computation_parameter()) {
      return kEntryParameterAlignBytes;
    }
    if (allocation.is_constant()) {
      return kConstantBufferAlignBytes;
    }
    return kXlaAllocatedBufferAlignBytes;
  }();
  if (!buffer.is_null() &&
      reinterpret_cast<uintptr_t>(buffer.opaque()) % expected_alignment != 0) {
    return Internal(
        "Address of buffer %d must be a multiple of %x, but "
        "was %p",
        arg_idx, expected_alignment, buffer.opaque());
  }
  return absl::OkStatus();
}

}  // namespace

std::unique_ptr<GpuExecutableBufferAllocator>
GpuExecutableBufferAllocator::Create(
    absl::string_view module_name,
    absl::Span<const BufferAllocation* const> allocations,
    const Shape& result_shape, const DebugOptions* debug_options,
    ThunkExecutor* thunk_executor, int num_devices) {
  const DebugOptions::CommandBufferUpdateMode update_mode =
      debug_options != nullptr
          ? debug_options->xla_gpu_command_buffer_update_mode()
          : DebugOptions::ALWAYS_UPDATE;
  switch (update_mode) {
    case DebugOptions::ALWAYS_UPDATE:
      return std::make_unique<GpuExecutableBufferAllocator>(
          module_name, allocations, result_shape, debug_options, thunk_executor,
          num_devices);
    case DebugOptions::SKIP_TEMP:
    case DebugOptions::SKIP_PROFILED:
      return std::make_unique<GpuExecutableVaRemapAllocator>(
          module_name, allocations, result_shape, debug_options, thunk_executor,
          num_devices);
    default:
      LOG(FATAL) << "Unsupported command buffer update mode: " << update_mode;
  }
}

void GpuExecutableBufferAllocator::ForEachCommandBufferAllocation(
    absl::Span<const BufferAllocation* const> allocations,
    const ThunkExecutor* thunk_executor,
    absl::FunctionRef<void(BufferAllocation::Index, const BufferAllocation&)>
        callback) {
  if (thunk_executor == nullptr) {
    return;
  }
  CHECK_OK(thunk_executor->thunks().WalkNested(
      [&](const Thunk* thunk) -> absl::Status {
        auto* command_buffer_thunk =
            dynamic_cast<const CommandBufferThunk*>(thunk);
        if (command_buffer_thunk == nullptr) {
          return absl::OkStatus();
        }
        for (BufferAllocation::Index index :
             command_buffer_thunk->allocs_indices()) {
          if (index < 0 || static_cast<size_t>(index) >= allocations.size()) {
            continue;
          }
          const BufferAllocation& allocation = *allocations[index];
          if (allocation.size() == 0) {
            continue;
          }
          callback(index, allocation);
        }
        return absl::OkStatus();
      }));
}

GpuExecutableBufferAllocator::GpuExecutableBufferAllocator(
    absl::string_view module_name,
    absl::Span<const BufferAllocation* const> allocations,
    const Shape& result_shape, const DebugOptions* debug_options,
    ThunkExecutor* thunk_executor, int num_devices)
    : module_name_(module_name),
      allocations_(allocations.begin(), allocations.end()),
      result_shape_(result_shape),
      debug_options_(debug_options),
      persistent_allocations_(num_devices) {
  for (const BufferAllocation* allocation : allocations_) {
    if (allocation != nullptr && allocation->is_persistent()) {
      has_persistent_allocations_ = true;
      break;
    }
  }
  AllocationIndexSet fixed;
  ForEachCommandBufferAllocation(
      allocations_, thunk_executor,
      [&](BufferAllocation::Index index, const BufferAllocation& allocation) {
        if (allocation.is_constant() || allocation.is_persistent()) {
          fixed.insert(index);
        }
      });
  fixed_alloc_indices_.assign(fixed.begin(), fixed.end());
  persistent_alloc_indices_ = fixed_alloc_indices_;

  VLOG(3) << "Command buffer allocation policy: collected "
          << fixed_alloc_indices_.size()
          << " constant/persistent allocation indices for module "
          << module_name_;
}

absl::StatusOr<const GpuExecutableBufferAllocator::PersistentBufferState*>
GpuExecutableBufferAllocator::EnsurePersistentAllocations(
    se::Stream* stream) const {
  TF_RET_CHECK(stream != nullptr);
  se::StreamExecutor* executor = stream->parent();
  TF_RET_CHECK(executor != nullptr);
  const int physical_device_ordinal = executor->device_ordinal();
  ABSL_ASSIGN_OR_RETURN(
      PersistentBufferState * state,
      persistent_allocations_.GetOrCreate(physical_device_ordinal));
  if (state->initialized.load(std::memory_order_acquire)) {
    TF_RET_CHECK(state->executor == executor)
        << "StreamExecutor mismatch for physical device ordinal "
        << physical_device_ordinal;
    return state;
  }
  absl::MutexLock lock(state->mu);
  if (state->initialized.load(std::memory_order_relaxed)) {
    TF_RET_CHECK(state->executor == executor)
        << "StreamExecutor mismatch for physical device ordinal "
        << physical_device_ordinal;
    return state;
  }

  static_assert(
      kXlaAllocatedBufferAlignBytes <= se::gpu::kDeviceMemoryAlignBytes,
      "GpuExecutor::Allocate alignment must satisfy "
      "kXlaAllocatedBufferAlignBytes");

  // Buffers are published only once all of them are allocated and initialized,
  // so a failed attempt frees what it allocated and the next execution retries.
  std::vector<std::pair<const BufferAllocation*, se::DeviceAddressHandle>>
      buffers;
  for (const BufferAllocation* allocation : allocations_) {
    if (allocation == nullptr || !allocation->is_persistent() ||
        allocation->size() == 0) {
      continue;
    }
    // XLA colors and StreamExecutor memory spaces are different enumerations.
    TF_RET_CHECK(allocation->color() ==
                 static_cast<int64_t>(MemorySpaceColor::kDefault))
        << "Unsupported memory space color " << allocation->color()
        << " for persistent buffer allocation " << allocation->index();
    TF_RET_CHECK(allocation->initial_data().empty() ||
                 allocation->initial_data().size() ==
                     static_cast<size_t>(allocation->size()));
    // Allocate from StreamExecutor rather than run_options->allocator()
    // because callers such as TF XLA pass a per step TfAllocatorAdapter whose
    // lifetime ends before ~GpuExecutable(). GpuExecutor guarantees at least
    // se::gpu::kDeviceMemoryAlignBytes alignment on device allocations.
    const uint64_t alloc_size = static_cast<uint64_t>(allocation->size());
    se::DeviceAddressBase raw_buffer = executor->Allocate(
        alloc_size, static_cast<int64_t>(se::MemorySpace::kDevice));
    if (raw_buffer.is_null()) {
      return absl::ResourceExhaustedError(absl::StrFormat(
          "Failed to allocate %d bytes for persistent buffer allocation %d",
          allocation->size(), allocation->index()));
    }
    se::DeviceAddressHandle handle(executor, raw_buffer);
    TF_RET_CHECK(reinterpret_cast<uintptr_t>(raw_buffer.opaque()) %
                     kXlaAllocatedBufferAlignBytes ==
                 0)
        << "Persistent buffer allocation " << allocation->index() << " address "
        << raw_buffer.opaque() << " is not aligned to "
        << kXlaAllocatedBufferAlignBytes << " bytes";
    buffers.emplace_back(allocation, std::move(handle));
  }

  absl::Status init_status = [&]() -> absl::Status {
    for (const auto& [allocation, buffer] : buffers) {
      se::DeviceAddressBase dst = buffer.address();
      if (allocation->initial_data().empty()) {
        ABSL_RETURN_IF_ERROR(stream->MemZero(&dst, allocation->size()));
      } else {
        ABSL_RETURN_IF_ERROR(stream->Memcpy(&dst, allocation->initial_data().data(),
                                       allocation->initial_data().size()));
      }
    }
    return absl::OkStatus();
  }();
  // Synchronize even after a failed submission so no copy is still in flight
  // when the buffers are freed. Synchronizing also keeps concurrent
  // executions on other streams of the device from seeing uninitialized
  // bytes.
  if (!buffers.empty()) {
    init_status.Update(stream->BlockHostUntilDone());
  }
  ABSL_RETURN_IF_ERROR(init_status);

  state->executor = executor;
  for (auto& [allocation, buffer] : buffers) {
    state->buffers.emplace(allocation->index(), std::move(buffer));
  }
  state->initialized.store(true, std::memory_order_release);
  return state;
}

absl::StatusOr<se::DeviceAddressBase>
GpuExecutableBufferAllocator::ExecutionScope::AllocateTransientBuffer(
    const BufferAllocation& allocation, int64_t buffer_size,
    se::DeviceAddressAllocator* memory_allocator) {
  ABSL_ASSIGN_OR_RETURN(
      se::ScopedDeviceAddress<uint8_t> buffer,
      memory_allocator->Allocate(device_ordinal_, buffer_size,
                                 /*retry_on_failure=*/true,
                                 /*memory_space=*/allocation.color()));
  return buffer.Release();
}

absl::StatusOr<se::DeviceAddressBase>
GpuExecutableBufferAllocator::ExecutionScope::BufferForAllocation(
    ParameterBufferResolver get_parameter_buffer,
    const BufferAllocToDeviceMemoryMap* globals,
    const PersistentBufferState* persistent_state,
    const BufferAllocation& allocation,
    se::DeviceAddressAllocator* const memory_allocator, int64_t arg_idx) {
  if (allocation.is_thread_local()) {
    return se::DeviceAddressBase{};
  }
  if (allocation.is_entry_computation_parameter()) {
    ABSL_ASSIGN_OR_RETURN(ParameterBuffer registered_buffer,
                     get_parameter_buffer(allocation));
    if (registered_buffer.buffer.is_null() &&
        registered_buffer.buffer.size() > 0 &&
        !registered_buffer.allow_null_buffer) {
      return FailedPrecondition(
          "Cannot run XLA computation because pointer to (sub-)buffer at "
          "index %s of parameter %d was null.  All pointers to "
          "(sub-)buffers must not be null, unless the (sub-)buffer has "
          "zero elements.",
          allocation.param_shape_index().ToString(),
          registered_buffer.parameter_number);
    }
    return registered_buffer.buffer;
  }
  if (allocation.is_constant()) {
    auto it = globals->find(arg_idx);
    if (it == globals->end()) {
      return se::DeviceAddressBase();
    }
    return it->second;
  }
  if (allocation.is_persistent()) {
    if (allocation.size() == 0) {
      return se::DeviceAddressBase();
    }
    TF_RET_CHECK(persistent_state != nullptr &&
                 persistent_state->initialized.load(std::memory_order_acquire));
    auto it = persistent_state->buffers.find(arg_idx);
    TF_RET_CHECK(it != persistent_state->buffers.end());
    return it->second.address();
  }

  // Allocate each allocation that might escape, or is the temp buffer.
  int64_t buffer_size = allocation.size();
  se::DeviceAddressBase buffer_address;
  if (buffer_size > 0) {
    ABSL_ASSIGN_OR_RETURN(
        buffer_address,
        AllocateTransientBuffer(allocation, buffer_size, memory_allocator));
  }
  return buffer_address;
}

absl::StatusOr<BufferAllocations>
GpuExecutableBufferAllocator::ExecutionScope::GenerateBufferAllocations(
    const ServiceExecutableRunOptions* run_options,
    ParameterBufferResolver get_parameter_buffer,
    const BufferAllocToDeviceMemoryMap* globals,
    se::DeviceAddressAllocator* const memory_allocator) {
  tsl::profiler::TraceMe hlo_module_activity(
      [&] { return std::string("Build buffer allocations"); },
      tsl::profiler::TraceMeLevel::kInfo);

  // Tag allocations made in this invocation as multi-device for VMM reuse.
  se::DeviceAddressVmmAllocator::DeviceAssignmentScope
      vmm_device_assignment_scope(
          run_options->run_options().device_assignment());

  const int64_t num_buffers = owner_->allocations_.size();
  ABSL_RETURN_IF_ERROR(Prepare(run_options));
  const PersistentBufferState* persistent_state = nullptr;
  if (owner_->has_persistent_allocations_) {
    ABSL_ASSIGN_OR_RETURN(persistent_state, owner_->EnsurePersistentAllocations(
                                           run_options->stream()));
  }

  // Resolve allocations in two passes so that every collective memory (S(1))
  // buffer of this execution is allocated before any default memory (S(0))
  // buffer. S(1) buffers back NCCL symmetric windows and can only live in the
  // fixed, preallocated part of the shared BFC arena, while S(0) may later be
  // allowed to grow past it. Allocating S(1) first guarantees that S(0)
  // pressure within the same execution can never take the space S(1) needs.
  // Both passes keep allocation-index order, so S(1) placement stays a
  // deterministic function of the program, and `buffers` remains indexed by
  // allocation index.
  std::vector<se::DeviceAddressBase> buffers(num_buffers);
  auto resolve = [&](int64_t i) -> absl::Status {
    const BufferAllocation& allocation = *owner_->allocations_[i];
    ABSL_ASSIGN_OR_RETURN(
        buffers[i],
        BufferForAllocation(get_parameter_buffer, globals, persistent_state,
                            allocation, memory_allocator, i));
    return CheckAlignment(allocation, buffers[i], i);
  };

  std::vector<int64_t> deferred_indices;
  for (int64_t i = 0; i < num_buffers; ++i) {
    const BufferAllocation& allocation = *owner_->allocations_[i];
    if (IsTransientAllocation(allocation) &&
        !IsCollectiveMemoryAllocation(allocation)) {
      deferred_indices.push_back(i);
      continue;
    }
    ABSL_RETURN_IF_ERROR(resolve(i));
  }
  for (int64_t i : deferred_indices) {
    ABSL_RETURN_IF_ERROR(resolve(i));
  }
  return BufferAllocations(buffers, device_ordinal_, memory_allocator);
}

absl::StatusOr<se::DeviceAddressBase>
GpuExecutableBufferAllocator::ExecutionScope::AllocateCopyProtectedOutputBuffer(
    const ServiceExecutableRunOptions* run_options,
    BufferAllocations& buffer_allocations, const ShapeIndex& index,
    const BufferAllocation& allocation,
    se::DeviceAddressAllocator* const memory_allocator,
    absl::FunctionRef<absl::Status(absl::Status)> allocation_error) {
  // The caller guards this against aliasing pass-through params, as we do not
  // need to write into the output buffer in that case.
  XLA_VLOG_DEVICE(3, device_ordinal_)
      << "Using copy-protection: aliasing is specified, but the "
         "buffer is not donated; allocating a fresh buffer";
  int64_t allocation_size = ShapeUtil::ByteSizeOf(
      ShapeUtil::GetSubshape(owner_->result_shape_, index));
  absl::StatusOr<se::ScopedDeviceAddress<uint8_t>> allocated_buffer =
      memory_allocator->Allocate(device_ordinal_, allocation_size,
                                 /*retry_on_failure=*/true,
                                 /*memory_space=*/allocation.color());
  if (!allocated_buffer.ok()) {
    return allocation_error(allocated_buffer.status());
  }
  se::DeviceAddressBase result_buffer = allocated_buffer->Release();
  se::DeviceAddressBase& aliased_buffer =
      buffer_allocations.GetMutableDeviceAddress(allocation.index());
  CHECK_EQ(aliased_buffer.size(), result_buffer.size());
  ABSL_RETURN_IF_ERROR(run_options->stream()->MemcpyD2D(
      &result_buffer, aliased_buffer, aliased_buffer.size()));
  aliased_buffer = result_buffer;
  return result_buffer;
}

absl::Status
GpuExecutableBufferAllocator::ExecutionScope::ExecuteWithBufferAllocations(
    const BufferAllocations& owning_buffer_allocations,
    absl::FunctionRef<
        absl::Status(const BufferAllocations&,
                     std::optional<absl::Span<const BufferAllocation::Index>>
                         persistent_alloc_indices)>
        execute) {
  return execute(owning_buffer_allocations,
                 absl::MakeConstSpan(owner_->fixed_alloc_indices_));
}

absl::Status GpuExecutableBufferAllocator::ExecutionScope::TearDown(
    const absl::flat_hash_set<se::DeviceAddressBase>& live_addresses,
    BufferAllocations& buffer_allocations) {
  return buffer_allocations.TearDown(live_addresses, owner_->allocations());
}

absl::StatusOr<std::unique_ptr<GpuExecutableBufferAllocator::ExecutionScope>>
GpuExecutableBufferAllocator::CreateExecutionScope(
    const ServiceExecutableRunOptions* run_options,
    se::DeviceAddressAllocator* memory_allocator, int device_ordinal) {
  return std::unique_ptr<ExecutionScope>(
      new ExecutionScope(this, device_ordinal));
}

}  // namespace xla::gpu
