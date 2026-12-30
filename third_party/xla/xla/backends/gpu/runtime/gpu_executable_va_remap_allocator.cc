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

#include "xla/backends/gpu/runtime/gpu_executable_va_remap_allocator.h"

#include <cstdint>
#include <memory>
#include <optional>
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
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/gpu_executable_buffer_allocator.h"
#include "xla/backends/gpu/runtime/per_device_state.h"
#include "xla/layout.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_address_vmm_allocator.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/memory_space.h"
#include "xla/stream_executor/stream.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

// Number of profiling executions before the SKIP_PROFILED transition.
constexpr int64_t kProfileStepsLimit = 3;

uint64_t RoundUpToGranularity(uint64_t size, uint64_t granularity) {
  if (granularity == 0) {
    return size;
  }
  return ((size + granularity - 1) / granularity) * granularity;
}

}  // namespace

absl::StatusOr<uint64_t>
GpuExecutableVaRemapAllocator::Remapping::GetReservationOffset(
    BufferAllocation::Index idx) const {
  auto it = allocation_to_reservation_offset.find(idx);
  if (it == allocation_to_reservation_offset.end()) {
    return Internal("No VA reservation offset for allocation %d", idx);
  }
  return it->second;
}

absl::StatusOr<uint64_t>
GpuExecutableVaRemapAllocator::Remapping::GetMappingSize(
    BufferAllocation::Index idx) const {
  auto it = allocation_to_mapping_size.find(idx);
  if (it == allocation_to_mapping_size.end()) {
    return Internal("No VA mapping size for allocation %d", idx);
  }
  return it->second;
}

// Per-run execution scope for command buffer VA remapping. Selected
// command-buffer allocations are backed by physical VMM allocations while
// execution sees stable reserved VA addresses. In the SKIP_PROFILED profiling
// phase only the automatically selected temp buffers use the reservation.
// Holds the lock for the executable/executor remapping state for the whole
// execution.
class GpuExecutableVaRemapAllocator::VaRemapExecutionScope
    : public GpuExecutableBufferAllocator::ExecutionScope {
 public:
  VaRemapExecutionScope(const GpuExecutableVaRemapAllocator* owner,
                        int device_ordinal, Remapping* remapping,
                        se::DeviceAddressVmmAllocator* vmm_allocator,
                        std::unique_ptr<absl::MutexLock> remap_lock)
      : ExecutionScope(owner, device_ordinal),
        owner_(owner),
        remapping_(remapping),
        vmm_allocator_(vmm_allocator),
        remap_lock_(std::move(remap_lock)) {
    // The phase checks in this class rely on the phase leaving kInactive only
    // in SKIP_PROFILED.
    DCHECK(owner_->update_mode_ == DebugOptions::SKIP_PROFILED ||
           remapping_->phase == Remapping::ProfilePhase::kInactive);
  }

  // Releases any reservation-address aliases still active for this
  // execution. This is a safety net for error paths; the normal release
  // happens inside ExecuteWithBufferAllocations. Also releases the
  // reservation-backed transient buffers that TearDown() did not release,
  // because it was not called or a release failed.
  ~VaRemapExecutionScope() override;

  bool va_remap_enabled() const override { return true; }

  // In SKIP_TEMP mode the owning address table already holds the execution
  // addresses, so it is passed to `execute` directly with the persistent
  // allocation indices. In the SKIP_PROFILED profiling phase this observes
  // allocation addresses and passes std::nullopt as the persistent allocation
  // indices. Otherwise it builds an execution-only address table, maps
  // selected input/output buffers into their stable reservation addresses, and
  // passes the persistent allocation indices to `execute`. The owning address
  // table remains unchanged for result handling and TearDown.
  absl::Status ExecuteWithBufferAllocations(
      const BufferAllocations& owning_buffer_allocations,
      absl::FunctionRef<
          absl::Status(const BufferAllocations&,
                       std::optional<absl::Span<const BufferAllocation::Index>>
                           persistent_alloc_indices)>
          execute) override;

  // Releases the reservation-backed transient buffers itself, then the other
  // transient buffers through BufferAllocations::TearDown.
  absl::Status TearDown(
      const absl::flat_hash_set<se::DeviceAddressBase>& live_addresses,
      BufferAllocations& buffer_allocations) override;

 private:
  // One reservation-address alias installed for this execution that must be
  // released with UnMap() when the execution finishes.
  struct StepAlias {
    uint64_t reservation_offset = 0;
    uint64_t mapping_size = 0;
  };

  // One transient buffer allocated at its reservation address by this
  // execution.
  struct ReservationTransientBuffer {
    BufferAllocation::Index allocation_index = 0;
    se::DeviceAddressBase address;
  };

  absl::Status Prepare(const ServiceExecutableRunOptions* run_options) override;
  absl::StatusOr<se::DeviceAddressBase> AllocateTransientBuffer(
      const BufferAllocation& allocation, int64_t buffer_size,
      se::DeviceAddressAllocator* memory_allocator) override;

  // True when VA remapping applies to buffers of this execution. For
  // SKIP_TEMP this is always the case; for SKIP_PROFILED it requires the
  // profile transition to have happened.
  bool remap_active() const;
  // True when this execution allocates buffers in the VA reservation. Unlike
  // remap_active(), this includes SKIP_PROFILED profiling executions that
  // have automatically selected temp buffers.
  bool uses_reservation() const;
  // True when `allocation` is allocated at its reservation offset instead of
  // from the regular allocator.
  bool AllocatesInReservation(const BufferAllocation& allocation) const;
  // The set of allocation indices remapped for this execution.
  const AllocationIndexSet& active_remap_set() const;
  bool ShouldRemapAllocation(BufferAllocation::Index index) const;
  // Records addresses of profile-candidate allocations for one execution of
  // the SKIP_PROFILED profiling phase.
  void ObserveAllocationAddresses(const BufferAllocations& allocs);
  // Returns the reservation slice [offset, offset + size) as an address.
  se::DeviceAddressBase ReservationSlice(uint64_t offset, uint64_t size) const;
  void RecordStepAlias(uint64_t reservation_offset, uint64_t mapping_size);
  // UnMaps all aliases recorded by RecordStepAlias. Aliases that fail to
  // unmap remain recorded so the execution-scope destructor can retry them.
  absl::Status ReleaseStepAliases();
  // Deallocates all buffers in reservation_transient_buffers_. Buffers that
  // fail to deallocate remain recorded so the execution-scope destructor can
  // retry them.
  absl::Status ReleaseReservationTransientBuffers();
  absl::StatusOr<se::ScopedDeviceAddress<uint8_t>> AllocateBuffer(
      const BufferAllocation& allocation, int64_t buffer_size);
  // Installs reservation aliases for selected input/output buffers and returns
  // an execution-only address table that refers to them. The owning address
  // table remains unchanged.
  absl::StatusOr<BufferAllocations> GetRemappedBufferAllocations(
      const BufferAllocations& owning_buffer_allocations);

  const GpuExecutableVaRemapAllocator* owner_ = nullptr;
  Remapping* remapping_ = nullptr;
  se::DeviceAddressVmmAllocator* vmm_allocator_ = nullptr;
  std::unique_ptr<absl::MutexLock> remap_lock_;

  // Per-execution alias bookkeeping filled by RecordStepAlias.
  std::vector<StepAlias> step_aliases_;

  // Transient buffers allocated at reservation addresses by this execution
  // and not yet released. A buffer left active at its reservation address
  // makes every later allocation there fail, so the destructor releases the
  // ones TearDown() did not.
  std::vector<ReservationTransientBuffer> reservation_transient_buffers_;
};

GpuExecutableVaRemapAllocator::VaRemapExecutionScope::~VaRemapExecutionScope() {
  if (!step_aliases_.empty()) {
    // Normally ReleaseStepAliases runs inside ExecuteWithBufferAllocations;
    // reaching this point means mapping, execution, or an earlier release
    // failed after some aliases were installed.
    absl::Status status = ReleaseStepAliases();
    if (!status.ok()) {
      LOG(ERROR) << "Failed to release command buffer VA remapping aliases "
                    "for module "
                 << owner_->module_name() << ": " << status;
    }
  }
  if (!reservation_transient_buffers_.empty()) {
    absl::Status status = ReleaseReservationTransientBuffers();
    if (!status.ok()) {
      LOG(ERROR) << "Failed to release command buffer VA reservation "
                    "transient buffers for module "
                 << owner_->module_name() << ": " << status;
    }
  }
}

absl::Status GpuExecutableVaRemapAllocator::VaRemapExecutionScope::TearDown(
    const absl::flat_hash_set<se::DeviceAddressBase>& live_addresses,
    BufferAllocations& buffer_allocations) {
  if (reservation_transient_buffers_.empty()) {
    return ExecutionScope::TearDown(live_addresses, buffer_allocations);
  }
  AllocationIndexSet reservation_indices;
  for (const ReservationTransientBuffer& buffer :
       reservation_transient_buffers_) {
    reservation_indices.insert(buffer.allocation_index);
  }
  std::vector<const BufferAllocation*> other_allocations;
  other_allocations.reserve(owner_->allocations().size());
  for (const BufferAllocation* allocation : owner_->allocations()) {
    if (!reservation_indices.contains(allocation->index())) {
      other_allocations.push_back(allocation);
    }
  }
  absl::Status status = ReleaseReservationTransientBuffers();
  status.Update(buffer_allocations.TearDown(live_addresses, other_allocations));
  return status;
}

bool GpuExecutableVaRemapAllocator::VaRemapExecutionScope::remap_active()
    const {
  if (owner_->update_mode_ == DebugOptions::SKIP_PROFILED) {
    return remapping_->phase == Remapping::ProfilePhase::kActive;
  }
  return true;
}

bool GpuExecutableVaRemapAllocator::VaRemapExecutionScope::uses_reservation()
    const {
  return remap_active() ||
         (remapping_->phase == Remapping::ProfilePhase::kProfiling &&
          !owner_->va_remapped_alloc_indices_.empty());
}

bool GpuExecutableVaRemapAllocator::VaRemapExecutionScope::
    AllocatesInReservation(const BufferAllocation& allocation) const {
  if (allocation.maybe_live_out()) {
    return false;
  }
  if (ShouldRemapAllocation(allocation.index())) {
    return true;
  }
  // Automatically selected temp buffers do not depend on the profile. Placing
  // them in the reservation while profiling keeps one physical allocation per
  // temp across the transition; a profiling-phase regular allocation would
  // only be reused by a regular allocation of the same size.
  return remapping_->phase == Remapping::ProfilePhase::kProfiling &&
         owner_->va_remapped_alloc_indices_.contains(allocation.index());
}

const GpuExecutableVaRemapAllocator::AllocationIndexSet&
GpuExecutableVaRemapAllocator::VaRemapExecutionScope::active_remap_set() const {
  if (owner_->update_mode_ == DebugOptions::SKIP_PROFILED) {
    return remapping_->profiled_va_remapped_alloc_indices;
  }
  return owner_->va_remapped_alloc_indices_;
}

absl::Status GpuExecutableVaRemapAllocator::VaRemapExecutionScope::Prepare(
    const ServiceExecutableRunOptions* run_options) {
  if (!uses_reservation()) {
    return absl::OkStatus();
  }

  uint64_t granularity =
      vmm_allocator_->GetAllocationGranularity(run_options->stream()->parent());
  if (remapping_->va_reservation != nullptr &&
      remapping_->granularity != granularity) {
    return Internal(
        "Command buffer VA remapping granularity changed for module %s: "
        "previous=%u current=%u",
        owner_->module_name(), remapping_->granularity, granularity);
  }
  if (remapping_->va_reservation != nullptr) {
    return absl::OkStatus();
  }

  // First execution on this executor creates the persistent reservation. Later
  // executions reuse the same reservation and deterministic layout. A
  // SKIP_PROFILED reservation created while profiling precedes the selection
  // of profile candidates, so it lays out every candidate.
  remapping_->granularity = granularity;
  remapping_->total_size = 0;
  remapping_->allocation_to_reservation_offset.clear();
  remapping_->allocation_to_mapping_size.clear();
  auto lay_out = [&](const AllocationIndexSet& indices) {
    for (BufferAllocation::Index idx : indices) {
      const BufferAllocation& allocation = *owner_->allocations()[idx];
      uint64_t buffer_size = allocation.size();
      uint64_t mapping_size =
          RoundUpToGranularity(buffer_size, remapping_->granularity);
      remapping_->allocation_to_reservation_offset[idx] =
          remapping_->total_size;
      remapping_->allocation_to_mapping_size[idx] = mapping_size;
      remapping_->total_size = remapping_->total_size + mapping_size;
    }
  };
  if (remap_active()) {
    lay_out(active_remap_set());
  } else {
    // The two sets are disjoint.
    lay_out(owner_->va_remapped_alloc_indices_);
    lay_out(owner_->profile_candidate_alloc_indices_);
  }
  ABSL_ASSIGN_OR_RETURN(
      remapping_->va_reservation,
      vmm_allocator_->CreateReservation(run_options->stream()->parent(),
                                        remapping_->total_size));
  XLA_VLOG_DEVICE(3, device_ordinal()) << absl::StreamFormat(
      "VA remapping: reserved range for module %s VA=%p total_size=%u "
      "granularity=%u",
      owner_->module_name(), remapping_->va_reservation->address().opaque(),
      remapping_->total_size, remapping_->granularity);
  return absl::OkStatus();
}

bool GpuExecutableVaRemapAllocator::VaRemapExecutionScope::
    ShouldRemapAllocation(BufferAllocation::Index index) const {
  return remap_active() && active_remap_set().contains(index);
}

void GpuExecutableVaRemapAllocator::VaRemapExecutionScope::
    ObserveAllocationAddresses(const BufferAllocations& allocs) {
  for (BufferAllocation::Index idx : owner_->profile_candidate_alloc_indices_) {
    se::DeviceAddressBase addr = allocs.GetDeviceAddress(idx);
    if (addr.is_null()) {
      remapping_->unstable_alloc_indices.insert(idx);
      continue;
    }
    auto [it, inserted] =
        remapping_->last_observed_address.try_emplace(idx, addr);
    if (!inserted && !it->second.IsSameAs(addr)) {
      remapping_->unstable_alloc_indices.insert(idx);
      it->second = addr;
    }
  }
}

se::DeviceAddressBase
GpuExecutableVaRemapAllocator::VaRemapExecutionScope::ReservationSlice(
    uint64_t offset, uint64_t size) const {
  return se::DeviceAddressBase(
      static_cast<char*>(remapping_->va_reservation->address().opaque()) +
          offset,
      size);
}

void GpuExecutableVaRemapAllocator::VaRemapExecutionScope::RecordStepAlias(
    uint64_t reservation_offset, uint64_t mapping_size) {
  step_aliases_.push_back({reservation_offset, mapping_size});
}

absl::Status
GpuExecutableVaRemapAllocator::VaRemapExecutionScope::ReleaseStepAliases() {
  absl::Status status;
  std::vector<StepAlias> failed_aliases;
  failed_aliases.reserve(step_aliases_.size());
  for (const StepAlias& alias : step_aliases_) {
    absl::Status unmap_status = vmm_allocator_->UnMap(
        device_ordinal(), remapping_->va_reservation.get(),
        alias.reservation_offset, alias.mapping_size);
    if (!unmap_status.ok()) {
      failed_aliases.push_back(alias);
      status.Update(unmap_status);
    }
  }
  step_aliases_ = std::move(failed_aliases);
  return status;
}

absl::Status GpuExecutableVaRemapAllocator::VaRemapExecutionScope::
    ReleaseReservationTransientBuffers() {
  absl::Status status;
  std::vector<ReservationTransientBuffer> failed_buffers;
  for (const ReservationTransientBuffer& buffer :
       reservation_transient_buffers_) {
    absl::Status deallocate_status =
        vmm_allocator_->Deallocate(device_ordinal(), buffer.address);
    if (!deallocate_status.ok()) {
      failed_buffers.push_back(buffer);
      status.Update(deallocate_status);
    }
  }
  reservation_transient_buffers_ = std::move(failed_buffers);
  return status;
}

absl::StatusOr<BufferAllocations> GpuExecutableVaRemapAllocator::
    VaRemapExecutionScope::GetRemappedBufferAllocations(
        const BufferAllocations& owning_buffer_allocations) {
  // This is a non-owning copy of the finalized address table. Output donation
  // and copy protection run before this method and may replace input/output
  // entries, so aliases must be installed from these current addresses instead
  // of during GenerateBufferAllocations.
  BufferAllocations execution_allocations(
      owning_buffer_allocations.buffers(),
      owning_buffer_allocations.device_ordinal(),
      owning_buffer_allocations.memory_allocator());

  for (BufferAllocation::Index index : active_remap_set()) {
    const BufferAllocation& allocation = *owner_->allocations()[index];
    if (!allocation.IsInputOrOutput()) {
      continue;
    }
    const se::DeviceAddressBase buffer =
        owning_buffer_allocations.GetDeviceAddress(index);
    if (buffer.is_null()) {
      return Internal(
          "Command buffer VA remapping selected input/output allocation %d, "
          "but its buffer is null for this execution",
          allocation.index());
    }
    ABSL_ASSIGN_OR_RETURN(uint64_t va_offset,
                     remapping_->GetReservationOffset(allocation.index()));
    ABSL_ASSIGN_OR_RETURN(uint64_t mapping_size,
                     remapping_->GetMappingSize(allocation.index()));
    // Map() reactivates a matching stale mapping from the previous execution,
    // so an input/output that keeps its address across executions performs no
    // VMM driver calls here.
    ABSL_RETURN_IF_ERROR(vmm_allocator_->Map(device_ordinal(), buffer,
                                        remapping_->va_reservation.get(),
                                        va_offset, mapping_size));
    RecordStepAlias(va_offset, mapping_size);
    execution_allocations.GetMutableDeviceAddress(index) =
        ReservationSlice(va_offset, mapping_size);
  }
  return execution_allocations;
}

absl::StatusOr<se::ScopedDeviceAddress<uint8_t>>
GpuExecutableVaRemapAllocator::VaRemapExecutionScope::AllocateBuffer(
    const BufferAllocation& allocation, int64_t buffer_size) {
  ABSL_ASSIGN_OR_RETURN(uint64_t va_offset,
                   remapping_->GetReservationOffset(allocation.index()));
  uint64_t mapping_size = RoundUpToGranularity(
      static_cast<uint64_t>(buffer_size), remapping_->granularity);
  return vmm_allocator_->Allocate(
      device_ordinal(), mapping_size, /*retry_on_failure=*/true,
      /*memory_space=*/allocation.color(), remapping_->va_reservation.get(),
      va_offset, mapping_size);
}

absl::StatusOr<se::DeviceAddressBase>
GpuExecutableVaRemapAllocator::VaRemapExecutionScope::AllocateTransientBuffer(
    const BufferAllocation& allocation, int64_t buffer_size,
    se::DeviceAddressAllocator* memory_allocator) {
  if (!AllocatesInReservation(allocation)) {
    return ExecutionScope::AllocateTransientBuffer(allocation, buffer_size,
                                                   memory_allocator);
  }
  ABSL_ASSIGN_OR_RETURN(se::ScopedDeviceAddress<uint8_t> buffer,
                   AllocateBuffer(allocation, buffer_size));
  reservation_transient_buffers_.push_back({allocation.index(), buffer.cref()});
  return buffer.Release();
}

absl::Status GpuExecutableVaRemapAllocator::VaRemapExecutionScope::
    ExecuteWithBufferAllocations(
        const BufferAllocations& owning_buffer_allocations,
        absl::FunctionRef<absl::Status(
            const BufferAllocations&,
            std::optional<absl::Span<const BufferAllocation::Index>>
                persistent_alloc_indices)>
            execute) {
  if (owner_->update_mode_ == DebugOptions::SKIP_TEMP) {
    XLA_VLOG_DEVICE(3, device_ordinal()) << absl::StreamFormat(
        "VA remapping: module %s executing with %d command buffer "
        "allocation(s)",
        owner_->module_name(), owner_->va_remapped_alloc_indices_.size());
    // SKIP_TEMP remaps only preallocated temporaries, which are allocated
    // directly at their reservation addresses, so the owning table already
    // holds the execution addresses.
    return execute(owning_buffer_allocations,
                   absl::MakeConstSpan(owner_->persistent_alloc_indices()));
  }

  // SKIP_PROFILED from here on.
  if (remapping_->phase == Remapping::ProfilePhase::kProfiling) {
    // Profiling executions must pass std::nullopt: the persistent allocation
    // indices may transition from absent to present only once, and the
    // profiled set is not known yet.
    ABSL_RETURN_IF_ERROR(execute(owning_buffer_allocations, std::nullopt));
    ObserveAllocationAddresses(owning_buffer_allocations);
    ++remapping_->profiled_steps;
    XLA_VLOG_DEVICE(3, device_ordinal()) << absl::StreamFormat(
        "VA remapping: module %s profiling execution %d of %d",
        owner_->module_name(), remapping_->profiled_steps, kProfileStepsLimit);
    return absl::OkStatus();
  }

  DCHECK(remapping_->phase == Remapping::ProfilePhase::kActive);
  XLA_VLOG_DEVICE(3, device_ordinal()) << absl::StreamFormat(
      "VA remapping: module %s executing with %d selected command buffer "
      "allocation(s)",
      owner_->module_name(),
      remapping_->profiled_va_remapped_alloc_indices.size());

  absl::StatusOr<BufferAllocations> execution_allocations =
      GetRemappedBufferAllocations(owning_buffer_allocations);
  if (!execution_allocations.ok()) {
    absl::Status release_status = ReleaseStepAliases();
    if (!release_status.ok()) {
      LOG(ERROR) << "Failed to release command buffer VA remapping aliases "
                    "after mapping failed for module "
                 << owner_->module_name() << ": " << release_status;
    }
    return execution_allocations.status();
  }

  absl::Span<const BufferAllocation::Index> persistent_alloc_indices =
      absl::MakeConstSpan(remapping_->profiled_persistent_alloc_indices);
  absl::Status execute_status =
      execute(*execution_allocations, persistent_alloc_indices);
  // Release per-execution aliases even when execution failed. The owning
  // address table was never modified, so result handling and TearDown continue
  // to see caller- or allocator-owned addresses.
  absl::Status release_status = ReleaseStepAliases();
  if (!execute_status.ok() && !release_status.ok()) {
    LOG(ERROR) << "Failed to release command buffer VA remapping aliases "
                  "after execution failed for module "
               << owner_->module_name() << ": " << release_status;
  }
  ABSL_RETURN_IF_ERROR(execute_status);
  return release_status;
}

GpuExecutableVaRemapAllocator::GpuExecutableVaRemapAllocator(
    absl::string_view module_name,
    absl::Span<const BufferAllocation* const> allocations,
    const Shape& result_shape, const DebugOptions* debug_options,
    ThunkExecutor* thunk_executor, int num_devices)
    : GpuExecutableBufferAllocator(module_name, allocations, result_shape,
                                   debug_options, thunk_executor, num_devices),
      remappings_(num_devices) {
  // Allocation colors are matched against the VMM allocator's memory spaces.
  static_assert(Layout::kHostMemorySpace ==
                static_cast<int64_t>(se::MemorySpace::kHost));
  update_mode_ = debug_options != nullptr
                     ? debug_options->xla_gpu_command_buffer_update_mode()
                     : DebugOptions::ALWAYS_UPDATE;
  CHECK(update_mode_ == DebugOptions::SKIP_TEMP ||
        update_mode_ == DebugOptions::SKIP_PROFILED)
      << "Unsupported command buffer update mode for VA remapping: "
      << update_mode_;

  ForEachCommandBufferAllocation(
      allocations, thunk_executor,
      [&](BufferAllocation::Index index, const BufferAllocation& allocation) {
        if (allocation.is_constant() || allocation.is_persistent()) {
          // Collected by the base class.
          return;
        }
        // Not VMM physical memory: Map() and mapped Allocate() reject it.
        if (allocation.color() == Layout::kHostMemorySpace) {
          return;
        }
        if ((update_mode_ == DebugOptions::SKIP_TEMP ||
             update_mode_ == DebugOptions::SKIP_PROFILED) &&
            allocation.IsPreallocatedTempBuffer()) {
          va_remapped_alloc_indices_.insert(index);
        } else if (update_mode_ == DebugOptions::SKIP_PROFILED &&
                   !allocation.is_thread_local()) {
          profile_candidate_alloc_indices_.insert(index);
        }
      });

  AllocationIndexSet persistent(fixed_alloc_indices().begin(),
                                fixed_alloc_indices().end());
  persistent.insert(va_remapped_alloc_indices_.begin(),
                    va_remapped_alloc_indices_.end());
  set_persistent_alloc_indices(std::vector<BufferAllocation::Index>(
      persistent.begin(), persistent.end()));

  VLOG(3) << "Command buffer allocation policy: collected "
          << command_buffer_allocation_count()
          << " persistent allocation indices, "
          << va_remapped_alloc_indices_.size()
          << " VA-remapped allocation indices, and "
          << profile_candidate_alloc_indices_.size()
          << " profile candidate allocation indices for module "
          << this->module_name();
}

void GpuExecutableVaRemapAllocator::AddVaRemappedAllocationForTesting(
    BufferAllocation::Index index) {
  CHECK_GE(index, 0);
  CHECK_LT(static_cast<size_t>(index), allocations().size());
  CHECK(allocations()[index]->IsPreallocatedTempBuffer())
      << "Only preallocated temp buffers are VA-remapped; test input/output "
         "remapping through SKIP_PROFILED profile candidates.";
  va_remapped_alloc_indices_.insert(index);
  AllocationIndexSet persistent(fixed_alloc_indices().begin(),
                                fixed_alloc_indices().end());
  persistent.insert(va_remapped_alloc_indices_.begin(),
                    va_remapped_alloc_indices_.end());
  set_persistent_alloc_indices(std::vector<BufferAllocation::Index>(
      persistent.begin(), persistent.end()));
}

void GpuExecutableVaRemapAllocator::AddProfileCandidateAllocationForTesting(
    BufferAllocation::Index index) {
  profile_candidate_alloc_indices_.insert(index);
}

void GpuExecutableVaRemapAllocator::TransitionProfiledRemapping(
    Remapping* remapping, se::DeviceAddressVmmAllocator* vmm_allocator,
    int device_ordinal) {
  AllocationIndexSet profiled_selected;
  // Parameter buffers are owned by the caller and can only be remapped by
  // aliasing them with Map(), which requires the exact address to be an
  // active allocator address of `vmm_allocator` and allows at most one alias
  // per allocator address. Count observed parameter addresses to drop
  // parameters that share a buffer.
  absl::flat_hash_map<const void*, int64_t> parameter_address_count;

  for (BufferAllocation::Index idx : profile_candidate_alloc_indices_) {
    if (remapping->unstable_alloc_indices.contains(idx)) {
      continue;
    }
    auto it = remapping->last_observed_address.find(idx);
    if (it == remapping->last_observed_address.end() || it->second.is_null()) {
      continue;
    }
    const BufferAllocation& allocation = *allocations()[idx];
    if (allocation.is_entry_computation_parameter()) {
      se::MemoryAllocation* raw =
          vmm_allocator->GetRawAllocation(device_ordinal, it->second);
      if (raw == nullptr) {
        XLA_VLOG_DEVICE(2, device_ordinal) << absl::StreamFormat(
            "VA remapping: module %s parameter allocation %d at %p is not an "
            "exact VMM allocator address; not remapping it",
            module_name(), idx, it->second.opaque());
        continue;
      }
      ++parameter_address_count[it->second.opaque()];
    }
    profiled_selected.insert(idx);
  }

  // Drop parameters whose observed address backs more than one selected
  // parameter allocation: Map() supports only one reservation alias per
  // allocator address.
  for (auto it = profiled_selected.begin(); it != profiled_selected.end();) {
    const BufferAllocation& allocation = *allocations()[*it];
    bool duplicate_parameter_address = false;
    if (allocation.is_entry_computation_parameter()) {
      const se::DeviceAddressBase& observed =
          remapping->last_observed_address.at(*it);
      duplicate_parameter_address =
          parameter_address_count.at(observed.opaque()) > 1;
    }
    if (duplicate_parameter_address) {
      XLA_VLOG_DEVICE(2, device_ordinal) << absl::StreamFormat(
          "VA remapping: module %s parameter allocation %d shares its buffer "
          "with another parameter; not remapping it",
          module_name(), *it);
      it = profiled_selected.erase(it);
    } else {
      ++it;
    }
  }

  AllocationIndexSet selected(va_remapped_alloc_indices_.begin(),
                              va_remapped_alloc_indices_.end());
  selected.insert(profiled_selected.begin(), profiled_selected.end());
  if (selected.empty()) {
    remapping->phase = Remapping::ProfilePhase::kDisabled;
    XLA_VLOG_DEVICE(1, device_ordinal) << absl::StreamFormat(
        "VA remapping: module %s profile found no stable command buffer "
        "allocations; passing only constants and persistent buffers as "
        "persistent",
        module_name());
    return;
  }

  remapping->profiled_va_remapped_alloc_indices = std::move(selected);
  AllocationIndexSet persistent(fixed_alloc_indices().begin(),
                                fixed_alloc_indices().end());
  persistent.insert(remapping->profiled_va_remapped_alloc_indices.begin(),
                    remapping->profiled_va_remapped_alloc_indices.end());
  remapping->profiled_persistent_alloc_indices.assign(persistent.begin(),
                                                      persistent.end());
  remapping->phase = Remapping::ProfilePhase::kActive;
  XLA_VLOG_DEVICE(1, device_ordinal) << absl::StreamFormat(
      "VA remapping: module %s profile selected a remapping set with %d "
      "automatically included preallocated temp allocation(s) and %d of %d "
      "profiled command buffer allocation(s) after %d profiling "
      "execution(s)",
      module_name(), va_remapped_alloc_indices_.size(),
      profiled_selected.size(), profile_candidate_alloc_indices_.size(),
      remapping->profiled_steps);
}

GpuExecutableVaRemapAllocator::~GpuExecutableVaRemapAllocator() {
  remappings_.ForEach([this](Remapping& remapping) {
    absl::MutexLock remap_lock(remapping.mutex);
    if (remapping.vmm_allocator == nullptr) {
      return;
    }
    absl::Status status = remapping.vmm_allocator->SynchronizePendingOperations(
        remapping.device_ordinal);
    if (!status.ok()) {
      LOG(ERROR) << "Failed to synchronize command buffer VA remapping "
                    "deferred operations for module "
                 << module_name() << ": " << status;
    }
  });
}

absl::StatusOr<std::unique_ptr<GpuExecutableBufferAllocator::ExecutionScope>>
GpuExecutableVaRemapAllocator::CreateExecutionScope(
    const ServiceExecutableRunOptions* run_options,
    se::DeviceAddressAllocator* memory_allocator, int device_ordinal) {
  auto scope_without_remapping = [&] {
    return GpuExecutableBufferAllocator::CreateExecutionScope(
        run_options, memory_allocator, device_ordinal);
  };

  const bool profiled_mode = update_mode_ == DebugOptions::SKIP_PROFILED;
  if (profiled_mode ? (profile_candidate_alloc_indices_.empty() &&
                       va_remapped_alloc_indices_.empty())
                    : va_remapped_alloc_indices_.empty()) {
    return scope_without_remapping();
  }

  auto* vmm_allocator =
      dynamic_cast<se::DeviceAddressVmmAllocator*>(memory_allocator);
  if (vmm_allocator == nullptr) {
    return scope_without_remapping();
  }

  ABSL_ASSIGN_OR_RETURN(se::Stream * allocator_stream,
                   vmm_allocator->GetStream(device_ordinal));
  if (allocator_stream != run_options->stream()) {
    return Internal(
        "Command buffer VA remapping requires the VMM allocator stream "
        "and execution stream to match");
  }

  // This is the lifetime remapping object for this executable/device. It
  // owns the VA reservation reused by later ExecuteAsyncOnStream calls.
  ABSL_ASSIGN_OR_RETURN(Remapping * remapping,
                   remappings_.GetOrCreate(device_ordinal));

  auto remap_lock = std::make_unique<absl::MutexLock>(remapping->mutex);
  if (remapping->vmm_allocator != nullptr &&
      remapping->vmm_allocator != vmm_allocator) {
    return Internal(
        "Command buffer VA remapping for module %s changed VMM allocator for "
        "device %d",
        module_name(), device_ordinal);
  }
  remapping->vmm_allocator = vmm_allocator;
  remapping->device_ordinal = device_ordinal;

  if (profiled_mode) {
    // The lock is held through the whole execution in the profiling phase as
    // well, so concurrent executions cannot interleave profile observations
    // or race the phase transition.
    if (remapping->phase == Remapping::ProfilePhase::kInactive) {
      remapping->phase = Remapping::ProfilePhase::kProfiling;
    }
    if (remapping->phase == Remapping::ProfilePhase::kProfiling &&
        remapping->profiled_steps >= kProfileStepsLimit) {
      TransitionProfiledRemapping(remapping, vmm_allocator, device_ordinal);
    }
    if (remapping->phase == Remapping::ProfilePhase::kDisabled) {
      // Nothing to remap for this executor; behave like a scope without
      // remapping, which passes only constants and persistent buffers as
      // persistent.
      return scope_without_remapping();
    }
  }

  // Deferred deallocations and unmaps from the previous execution are left
  // pending on purpose: Allocate() and Map() reactivate a compatible stale
  // mapping at the same reservation VA, which keeps the same physical
  // allocation across executions and avoids waiting for the previous
  // execution to retire. Incompatible stale mappings are completed lazily and
  // per-record by the fresh-mapping paths.
  return std::make_unique<VaRemapExecutionScope>(
      this, device_ordinal, remapping, vmm_allocator, std::move(remap_lock));
}

}  // namespace gpu
}  // namespace xla
