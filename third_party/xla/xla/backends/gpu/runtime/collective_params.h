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

#ifndef XLA_BACKENDS_GPU_RUNTIME_COLLECTIVE_PARAMS_H_
#define XLA_BACKENDS_GPU_RUNTIME_COLLECTIVE_PARAMS_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/backends/gpu/runtime/gpu_executable_run_options.h"
#include "xla/executable_run_options.h"
#include "xla/runtime/device_id.h"
#include "xla/runtime/logical_device_id.h"
#include "xla/service/device_assignment.h"
#include "xla/service/service_executable_run_options.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace xla::gpu {

// Parameters capturing all the details required for collective execution of
// XLA executables (multiple partitions and replicas).
struct CollectiveParams {
  // A mapping from local device ordinals to global device IDs.
  using GlobalDeviceIdMap = GpuExecutableRunOptions::DeviceIdMap;

  // Creates collective execution parameters from the run options for the given
  // local device. Returns an error if run options are misconfigured (i.e.
  // missing a global device mapping for a local device ordinal).
  static absl::StatusOr<CollectiveParams> Create(
      const ServiceExecutableRunOptions& run_options,
      absl::Span<se::Stream* const> async_streams,
      LocalDeviceId local_device_id, int64_t collective_max_nchannels = 0,
      int64_t p2p_max_nchannels = 0,
      bool collective_use_minimal_resource = false,
      bool nccl_window_symmetric = false);

  GpuCollectives* collectives;
  se::StreamExecutor* executor;

  // XLA execution run id allows us to distinguish collective operations
  // from different concurrent executions and avoid deadlocks.
  RunId run_id;

  // Streams for asynchronous collective communications.
  absl::InlinedVector<se::Stream*, 4> async_streams;

  LocalDeviceId local_device_id;
  GlobalDeviceId global_device_id;

  const DeviceAssignment* device_assn;
  const GlobalDeviceIdMap* global_device_id_map;
  const CliqueIdCallback* clique_id_callback;
  const absl::flat_hash_map<GlobalDeviceId, IncarnationId>* incarnations;

  int64_t collective_max_nchannels;
  int64_t p2p_max_nchannels;

  int local_device_count = 0;
  bool need_barrier = false;
  bool collective_use_minimal_resource;
  bool nccl_window_symmetric = false;
  // Whether symmetric memory windows are cached on the GPU communicator (see
  // `xla_gpu_experimental_cache_nccl_window_in_communicator`).
  bool cache_nccl_window_in_communicator = false;

  std::optional<DevicePlacement> device_placement;

 private:
  CollectiveParams(
      GpuCollectives* collectives, se::StreamExecutor* executor, RunId run_id,
      absl::Span<se::Stream* const> async_streams,
      LocalDeviceId local_device_id, GlobalDeviceId global_device_id,
      const DeviceAssignment* device_assn,
      const GlobalDeviceIdMap* global_device_id_map,
      const CliqueIdCallback* clique_id_callback,
      const absl::flat_hash_map<GlobalDeviceId, IncarnationId>* incarnations,
      int64_t collective_max_nchannels, int64_t p2p_max_nchannels,
      int local_device_count, bool collective_use_minimal_resource,
      bool nccl_window_symmetric, std::optional<LogicalDeviceId> logical_id);
};

// The type of a kernel argument used by a collective kernel.
enum class KernelArgType : uint8_t {
  // Pointer to an input buffer.
  kInputBuffer,
  // Pointer to an output buffer.
  kOutputBuffer,
  // Scalar. The rank of the current device.
  kRuntimeRank,
  // The number of times the collective kernel has been invoked. For example
  // inside a while loop.
  kInvocationCount,
  // A scratch buffer.
  kScratchBuffer,
  // Device table of local input buffer addresses (`void*[num_inputs]`), stored
  // 16-byte aligned in the device metadata block during Initialize.
  kInputTable,
  // Device table of local output buffer addresses (`void*[num_outputs]`),
  // stored 16-byte aligned in the device metadata block during Initialize.
  kOutputTable,
};

// Specifies how symmetric memory allocation and pointer exchange are handled
// for a collective kernel buffer.
enum class SymmetricMemoryType {
  // The runtime performs no symmetric memory registration or pointer exchange.
  kNone = 0,
  // The runtime registers the buffer for direct load/store fabric access across
  // peers (e.g., via ncclCommRegister / window registration in NCCL or ROCm
  // equivalents).
  kLoadStoreAccessible = 1,
  // Pointers are exchanged across devices via host-side rendezvous during
  // initialization.
  // NOTE: Because this exchange occurs once during initialization, this type
  // CANNOT be used on standard HLO buffers (which may be aliased or reused for
  // other operations, making the initial pointer exchange invalid). It must
  // ONLY be used for buffers allocated by the thunk outside of XLA, such as
  // scratch buffers.
  kXlaRendezvous = 2
};

// Specification for an input/output buffer used by a collective kernel.
struct IoBufferSpec {
  // Whether the buffer requires allocation for multicast collectives.
  bool requires_multimem;
  // How symmetric memory is allocated and managed for this buffer.
  SymmetricMemoryType symmetric_memory_type;
};

// Specification for a scratch buffer used by a collective kernel.
struct ScratchBufferSpec {
  // The size of the scratch buffer in bytes.
  int64_t size_bytes;
  // Whether the buffer requires registration for multicast collectives.
  bool requires_multimem;
  // How symmetric memory is allocated and managed for this buffer.
  SymmetricMemoryType symmetric_memory_type;
  // Whether the buffer should be memzeroed before use.
  bool should_memzero;
  // Whether the buffer should be double buffered.
  // If true, the buffer will be allocated as size_bytes * 2 and
  // interleaved to avoid synchronization between successive kernel invocations.
  bool should_double_buffer;
};

// Specification for a kernel argument used by a collective kernel.
struct KernelArgDescriptor {
  KernelArgType type;
  // The index of the buffer in the collective kernel spec. Only used for
  // buffer arguments. For example, if there are two operand buffers, two result
  // buffers, and 4 scratch buffers, the valid indices for operand/result
  // buffers are 0, 1 and for scratch buffers are 0, 1, 2, 3.
  // For scalar arguments, the index is set to std::nullopt.
  std::optional<int32_t> index = std::nullopt;
};

// Lightweight codegen-time configuration for collective kernels.
// Built from HLO instruction properties alone, without launch dimensions.
struct CollectiveCodegenConfig {
  // If true, the runtime copies the input buffer to the local rank's scratch
  // buffer before kernel launch. The kernel receives the scratch buffer as
  // its input argument.
  bool copy_input_to_scratch = false;
  // Specs for input operand buffers.
  std::vector<IoBufferSpec> input_buffer_specs;
  // Specs for output result buffers.
  std::vector<IoBufferSpec> output_buffer_specs;
  // Argument descriptors that determine how the kernel is invoked.
  std::vector<KernelArgDescriptor> argument_descriptors;
  // Each time ExecuteOnStream is called, the invocation count is incremented by
  // this amount. For one-shot collectives, this is 1. For two-shot collectives,
  // this is 2 and so on.
  uint32_t sync_count_increment = 1;
  // If true, the kernel derives its barrier signal value from device memory and
  // ignores the host-provided invocation count argument, so the runtime does
  // not advance the host-side count. Each block reads the last signal value it
  // posted from its own barrier slot (`SignalBuffers[rank][block_id *
  // world_size + rank]`) in the local rank's signal buffer (scratch buffer 0),
  // which `BlockBarrierOp` updates on every barrier synchronization. The signal
  // buffer is zeroed only once, when the thunk is initialized, so the counter
  // persists across executions and kernels can be replayed from CUDA graphs
  // (including device-side loops) without updating their arguments. False only
  // for legacy kernels that read the invocation count argument.
  bool device_sync_count = true;
};

// This structure contains the information required to configure and launch a
// custom collective kernel.
struct CollectiveKernelSpec {
  CollectiveCodegenConfig codegen_config;
  // Specs for scratch buffers these are allocated by the thunk.
  std::vector<ScratchBufferSpec> scratch_buffers;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_RUNTIME_COLLECTIVE_PARAMS_H_
