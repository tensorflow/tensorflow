/* Copyright 2025 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.*/

#ifndef XLA_BACKENDS_GPU_RUNTIME_COLLECTIVE_KERNEL_THUNK_H_
#define XLA_BACKENDS_GPU_RUNTIME_COLLECTIVE_KERNEL_THUNK_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/runtime/collective_kernel_thunk.pb.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/per_device_state.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/runtime/traced_command.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/symmetric_memory.h"
#include "xla/service/buffer_allocation.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_handle.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/util/tied_ref.h"

namespace xla::gpu {

// Symmetric memory of a kLoadStoreAccessible IO parameter and the parameter's
// byte offset inside it, cached from the last initialization.
struct CachedIoSymmetricMemory {
  std::weak_ptr<SymmetricMemory> memory;
  size_t offset = 0;
};

// A thunk that runs single-host collective operations in a single shot.
// Assumes multiple devices are present, but all on the same host.
// Basic mode of operation is as follows:
// Prepare:
// - Add the clique key to the required resources.
// Initialize:
// - Allocated local buffers and signal flags.
// ExecuteOnStream:
// - Rendezvous with all devices on the host and sort the allocated buffers.
// - Launch the kernel.
// When codegen kernel is used, kernel_name, launch_dimensions, shmem_bytes
// must be set.
class CollectiveKernelThunk : public TracedCommand {
 public:
  CollectiveKernelThunk(
      ThunkInfo info, CollectiveConfig collective_config,  //
      CollectiveKernelSpec kernel_spec,                    //
      std::vector<CollectiveThunk::Buffer> buffers,        //
      bool is_collective_kernel_enabled,                   //
      absl::string_view kernel_name,                       //
      LaunchDimensions launch_dimensions,                  //
      int devices_in_process,                              //
      int32_t shmem_bytes = 0,                             //
      std::optional<std::vector<uint8_t>> cubin = std::nullopt,
      bool use_pdl = false)
      : TracedCommand{Thunk::kCollectiveKernel, info},
        collective_kernel_enabled_(is_collective_kernel_enabled),
        collective_config_(std::move(collective_config)),
        kernel_spec_(std::move(kernel_spec)),
        launch_dimensions_(launch_dimensions),
        kernel_name_(kernel_name),
        cubin_(std::move(cubin)),
        shmem_bytes_(shmem_bytes),
        buffers_(std::move(buffers)),
        per_device_state_(devices_in_process),
        use_pdl_(use_pdl) {}

  const CollectiveKernelSpec& kernel_spec() const { return kernel_spec_; }

  int32_t shmem_bytes() const { return shmem_bytes_; }

  absl::string_view kernel_name() const { return kernel_name_; }

  bool collective_kernel_enabled() const { return collective_kernel_enabled_; }
  LaunchDimensions launch_dimensions() const { return launch_dimensions_; }

  bool use_pdl() const { return use_pdl_; }
  std::string ToString(int indent) const override;

  const std::optional<std::vector<uint8_t>>& cubin() const { return cubin_; }

  // Returns the reason why the collective kernel is not supported.
  // Returns OK if the collective kernel is supported.
  absl::Status IsSupported(const GpuCliqueKey& clique_key,
                           se::StreamExecutor& executor,
                           const CollectiveParams& collective_params) const;

  // The single host collective thunk actually requires a clique key.
  absl::Status Prepare(const PrepareParams& params) final;

  // Allocate buffers and events as needed for cross device communication.
  // If InitializeParams contains a PTX kernel, it will be used instead of the
  // custom cuda kernel.
  absl::Status Initialize(const InitializeParams& params) final;

  // Execute the kernel on all devices.
  absl::Status ExecuteOnStream(const ExecuteParams& params) final;

  // Records the collective kernel into a command buffer as an explicit kernel
  // node, preceded by a (captured) input-to-scratch copy. On update the nodes
  // are updated in place.
  absl::StatusOr<const se::CommandBuffer::Command*> Record(
      const Thunk::ExecuteParams& execute_params,
      const RecordParams& record_params, RecordAction record_action,
      se::CommandBuffer* command_buffer) override;

  // Kernels that take the barrier signal value from the host-side
  // `invocation_count` argument must be updated on every execution. Kernels
  // with a device-side sync count keep the counter in device memory, so their
  // recorded command only changes when buffer addresses change.
  bool requires_update_on_execute() const override {
    return !kernel_spec_.codegen_config.device_sync_count;
  }

  // Recorded with explicit graph construction APIs, not stream tracing.
  bool IsTracedCommand() const override { return false; }

  BufferUses buffer_uses() const override;

  static absl::StatusOr<std::unique_ptr<CollectiveKernelThunk>> FromProto(
      ThunkInfo thunk_info, const CollectiveKernelThunkProto& thunk_proto,
      absl::Span<const BufferAllocation> buffer_allocations,
      int devices_in_process);

  absl::StatusOr<ThunkProto> ToProto() const override;

 private:
  // Per-executor state that needs to be synchronized for access.
  struct StreamState {
    int device_ordinal = 0;
    RankId rank = RankId(0);

    // Pointer to the collective kernel metadata on device.
    se::DeviceAddressBase metadata;
    // Host copy of the device peer pointer table. Filled once by rendezvous,
    // or rewritten whenever the kLoadStoreAccessible symmetric memory changes.
    std::vector<void*> param_to_peers_ptrs;

    // Kernel entry for the stream executor.
    std::unique_ptr<se::Kernel> kernel;
    uint32_t invocation_count = 0;

    // Single combined allocation backing all scratch buffer slices.
    se::DeviceAddressHandle scratch_allocation;
    // Last host snapshot copied into the metadata block's IO pointer table.
    std::vector<const void*> last_io_table_ptrs;
    // Aligned sub-slices within `scratch_allocation`, one per
    // `kernel_spec_.scratch_buffers` entry.
    std::vector<se::DeviceAddressBase> scratch_slices;
    tsl::TiedRef<SymmetricMemory> scratch_symmetric_memory;
    // Symmetric memories of the kLoadStoreAccessible IO parameters from the
    // last initialization, by row. Used to skip rebuilding the peer pointer
    // table when the IO buffers did not move.
    std::vector<CachedIoSymmetricMemory> io_symmetric_memories;

    // Constructor to make OSS builds happy.
    StreamState() = default;
    StreamState(int device_ordinal_arg, RankId rank_arg,
                std::unique_ptr<se::Kernel> kernel_arg,
                se::DeviceAddressHandle scratch_allocation_arg,
                std::vector<se::DeviceAddressBase> scratch_slices_arg)
        : device_ordinal(device_ordinal_arg),
          rank(rank_arg),
          kernel(std::move(kernel_arg)),
          scratch_allocation(std::move(scratch_allocation_arg)),
          scratch_slices(std::move(scratch_slices_arg)) {}
  };

  // Returns the input size in bytes for the collective.
  int64_t GetInputSizeBytes() const;

  // Everything needed to launch the collective kernel once, either eagerly on
  // a stream or as command buffer nodes.
  struct LaunchPlan {
    se::Kernel* kernel = nullptr;
    std::vector<se::KernelArg> kernel_args;
    // Optional input -> symmetric scratch copy performed before the kernel.
    se::DeviceAddressBase* copy_dst = nullptr;
    se::DeviceAddressBase copy_src;
    int64_t copy_size = 0;
  };

  // Bumps the per-stream invocation count and builds the launch plan.
  absl::StatusOr<LaunchPlan> PrepareLaunch(const ExecuteParams& params);

  // Whether the one-shot kernel is enabled.
  const bool collective_kernel_enabled_;
  // Collective config being used. Copied over to avoid lifetime issues.
  const CollectiveConfig collective_config_;
  // Operation specific parameters.
  // Used to find runtime requirements for an emitted kernel.
  const CollectiveKernelSpec kernel_spec_;
  // Launch dimensions for the kernel. Only relevant when the codegen kernel
  // is used.
  LaunchDimensions launch_dimensions_;
  // Kernel name to execute. Required when Codegen/PTX kernel is used.
  // Must match the kernel name in the generated PTX kernel.
  const std::string kernel_name_;
  std::optional<std::vector<uint8_t>> cubin_;

  // Number of bytes of shared memory used by the kernel.
  // Only useful when the codegen kernel is used.
  const int32_t shmem_bytes_;
  // Reference to the buffer related information required for the collective.
  std::vector<CollectiveThunk::Buffer> buffers_;

  // Per-device state and scratch memory across different threads (which control
  // different streams).
  PerDeviceState<StreamState> per_device_state_;

  // Programmatic Dependent Launch.
  const bool use_pdl_;
};
}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_RUNTIME_COLLECTIVE_KERNEL_THUNK_H_
