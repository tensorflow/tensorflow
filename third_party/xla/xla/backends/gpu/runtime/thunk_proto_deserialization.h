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

#ifndef XLA_BACKENDS_GPU_RUNTIME_THUNK_PROTO_DESERIALIZATION_H_
#define XLA_BACKENDS_GPU_RUNTIME_THUNK_PROTO_DESERIALIZATION_H_

#include <optional>

#include "absl/base/nullability.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/gpu_topology.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/target_gpu_compute_capability.h"
#include "xla/xla.pb.h"

namespace xla::gpu {

// Deserializes the given `thunk_sequence_proto` into a ThunkSequence.
// - `buffer_allocations` is used to deserialize buffer slices.
// - `hlo_module` is used to deserialize thunks that reference HLO instructions.
// - `platform_name` is used to look up platform-specific kernels in the
//   GpuKernelRegistry.
// - `gpu_topology` is the topology the executable was compiled for. It is only
//   absent for executables serialized before `GpuExecutableProto.gpu_topology`
//   existed.
// - `runtime_debug_options` carries runtime DebugOptions that can override
//   compile-time thunk settings when loading an AOT executable.
// - `symbol_resolver` is used to deserialize custom kernels where the kernel is
//   not inlined in the proto, but rather loaded at runtime via symbol
//   resolution.
absl::StatusOr<ThunkSequence> DeserializeThunkSequenceProto(
    const ThunkSequenceProto& thunk_sequence_proto,
    absl::Span<const BufferAllocation> buffer_allocations,
    const HloModule* absl_nullable hlo_module, absl::string_view platform_name,
    const se::TargetGpuComputeCapability& target_compute_capability,
    const std::optional<GpuTopology>& gpu_topology,
    const DebugOptions& runtime_debug_options,
    const std::optional<stream_executor::KernelLoaderSpec::SymbolResolver>&
        symbol_resolver = std::nullopt,
    const std::optional<xla::cpu::TargetMachineOptions>&
        cpu_target_machine_options = std::nullopt);

// Overload without `runtime_debug_options` for cross-repo callers (such as
// `jaxlib/thunky/proto_to_thunks.cc`).
// TODO(b/592571332): Migrate callers to TargetGpuComputeCapability.
inline absl::StatusOr<ThunkSequence> DeserializeThunkSequenceProto(
    const ThunkSequenceProto& thunk_sequence_proto,
    absl::Span<const BufferAllocation> buffer_allocations,
    const HloModule* absl_nullable hlo_module, absl::string_view platform_name,
    const se::GpuComputeCapability& gpu_compute_capability,
    const std::optional<GpuTopology>& gpu_topology) {
  ABSL_ASSIGN_OR_RETURN(
      se::TargetGpuComputeCapability target_compute_capability,
      se::TargetGpuComputeCapability::FromLegacy(gpu_compute_capability));
  return DeserializeThunkSequenceProto(
      thunk_sequence_proto, buffer_allocations, hlo_module, platform_name,
      target_compute_capability, gpu_topology, DebugOptions());
}
}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_RUNTIME_THUNK_PROTO_DESERIALIZATION_H_
