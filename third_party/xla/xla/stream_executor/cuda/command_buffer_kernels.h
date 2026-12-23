/* Copyright 2024 The OpenXLA Authors.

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

#ifndef XLA_STREAM_EXECUTOR_CUDA_COMMAND_BUFFER_KERNELS_H_
#define XLA_STREAM_EXECUTOR_CUDA_COMMAND_BUFFER_KERNELS_H_

#include <cstdint>
#include <type_traits>

#include "absl/status/statusor.h"
#include "xla/stream_executor/kernel_spec.h"

namespace stream_executor::cuda {

// Metadata consumed by patcher kernel. Describes kernel parameters requested
// to be patched in graph nodes.
struct ParamMetadata {
  // Opaque `CUgraphDeviceNode` / `cudaGraphDeviceNode_t` handle.
  uint64_t graph_node_id = 0;
  // Static byte offset added to `base_addresses[allocation_id]`.
  int64_t byte_offset = 0;
  // Byte offset into the target kernel node's device parameter buffer.
  uint32_t param_offset = 0;
  // Index into `base_addresses[]`.
  uint32_t allocation_id = 0;
};
static_assert(std::is_trivially_copyable_v<ParamMetadata>);

// These are various kernels that update Gpu conditionals based on the device
// memory values, and allow implementing on-device control flow via conditional
// command buffers.
absl::StatusOr<KernelLoaderSpec> GetSetCaseConditionKernelLoaderSpec();
absl::StatusOr<KernelLoaderSpec> GetSetWhileConditionKernelLoaderSpec();
absl::StatusOr<KernelLoaderSpec> GetNoOpKernelLoaderSpec();
absl::StatusOr<KernelLoaderSpec> GetUpdateNodeParamsKernelLoaderSpec();

}  // namespace stream_executor::cuda

#endif  // XLA_STREAM_EXECUTOR_CUDA_COMMAND_BUFFER_KERNELS_H_
