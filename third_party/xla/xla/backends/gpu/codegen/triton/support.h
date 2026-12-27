/* Copyright 2023 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_CODEGEN_TRITON_SUPPORT_H_
#define XLA_BACKENDS_GPU_CODEGEN_TRITON_SUPPORT_H_

// This file is the home of the basic Triton support checks which are used by
// multiple other components.

#include <cstdint>

#include "absl/status/status.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/decision.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

using CodegenDecision = Decision;

// Checks that Triton officially supports the provided compute capability.
//
// Currently does not perform any check for non-CUDA compute capabilities.
absl::Status EnsureTritonSupportsComputeCapability(
    const se::GpuComputeCapability& gpu_compute_capability);

// Returns `CodegenDecision`'s equivalent of `true` if `type` is supported by
// Triton for `gpu_version`.
CodegenDecision IsTritonSupportedDataType(
    PrimitiveType type, const se::GpuComputeCapability& gpu_version);

// Return `CodegenDecision`'s equivalent of `true` if the parameter instruction
// is supported by the Triton emitters for the given compute capability. Note
// that this function makes no assumption about what happens if
// `FloatNormalization` is run, unlike the legacy Triton utils.
CodegenDecision IsTritonSupportedInstruction(
    const HloInstruction& instr, const se::GpuComputeCapability& gpu_version);

// Same as `IsTritonSupportedInstruction`, except used during fusion decisions
// to temporarily disallow instructions that cause compile-time regressions in
// PriorityFusion while keeping them supported in ConfigAssigner / codegen.
//
// TODO(b/593322743): Remove this function and use
// `IsTritonSupportedInstruction` directly once PriorityFusion handles expanded
// Triton fusion support without severe compile-time regressions.
CodegenDecision IsTritonSupportedInstructionForFusion(
    const HloInstruction& instr, const se::GpuComputeCapability& gpu_version);

// Returns `CodegenDecision`'s equivalent of `true` if all the instructions in
// the parameter computation are supported by the Triton emitters for the given
// compute capability.
//
// This function has the same caveats as `IsTritonSupportedInstruction` as
// defined in the present namespace.
CodegenDecision IsTritonSupportedComputation(
    const HloComputation& computation,
    const se::GpuComputeCapability& gpu_compute_capability);

// Same as `IsTritonSupportedComputation`, except it uses
// `IsTritonSupportedInstructionForFusion` instead of
// `IsTritonSupportedInstruction` to check instructions directly in
// `computation` (nested `to_apply()` computations of ops such as `reduce`,
// `scan`, `all-reduce`, and `reduce-scatter` still use the non-fusion check).
// TODO(b/593322743): Remove alongside `IsTritonSupportedInstructionForFusion`.
CodegenDecision IsTritonSupportedFusionComputation(
    const HloComputation& computation,
    const se::GpuComputeCapability& gpu_compute_capability);

// Returns `true` if the parameter computation is a Triton fused computation,
// i.e. the calling fusion instruction has `FusionKind::kCustom` and
// `backend_config<gpu::GpuBackendConfig>()` with `kind` set to
// `kTritonGemmFusionKind`.
bool IsTritonFusedComputation(const HloComputation& computation);

// Returns `true` if `instr` is a kFusion containing exactly one kDot and
// whose backend config kind is one of the Triton GEMM fusion kinds
// (`kTritonGemmFusionKind` or `kTritonNestedGemmFusionKind`).
bool IsTritonGemm(const HloInstruction& instr);

// Returns `true` if all non-final operands of `concat` have their
// concatenate-dimension size divisible by `min_fragment_size`.
bool IsConcatenateAligned(const HloConcatenateInstruction& concat,
                          int64_t min_fragment_size);

namespace internal {
// TODO(b/363981282): Remove the function below once all ops are tested via
// HLOs. This is exposed for testing purposes only and will be removed in the
// near future. Do not use. This functions only returns a partial result.
bool IsTritonUnsupportedOpcode(HloOpcode opcode);
}  // namespace internal

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_CODEGEN_TRITON_SUPPORT_H_
