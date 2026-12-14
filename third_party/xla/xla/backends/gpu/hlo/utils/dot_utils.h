/* Copyright 2022 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_HLO_UTILS_DOT_UTILS_H_
#define XLA_BACKENDS_GPU_HLO_UTILS_DOT_UTILS_H_

#include <cstdint>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/layout.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

// Returns true if the sum of the sizes of the unbatched operand matrices
// for the dot is smaller than the given threshold.
absl::StatusOr<bool> IsMatrixMultiplicationTooSmallForRewriting(
    const HloInstruction& dot, int64_t threshold);

// Returns true if the backend can lower the dot. Currently the classical
// emitters cannot handle some dots, e.g., i8[] x i8[] -> i32[] dots,
// so we need to always use cuBLAS or Triton for those.
bool IsDotSupportedByClassicalEmitters(const HloInstruction& dot);

// Returns true if GEMMs require the contracting dimensions of both operands of
// `dot` to be physically minor (s8 x s8 -> s32, and FP8 before Blackwell).
bool DotRequiresMinorContractingDims(
    const HloInstruction& dot, const se::GpuComputeCapability& gpu_version);

// Returns true if the most minor physical dimensions of `layout` are exactly
// `contracting_dims`.
bool AreContractingDimsMinor(const Layout& layout,
                             absl::Span<const int64_t> contracting_dims);

// Returns the accumulator type for the given dot instruction (either extracted
// from the dot algorithm or inferred from the output type).
PrimitiveType GetGemmAccumulatorType(const HloDotInstruction* dot);

// Makes algorithm specific set of instructions which would multiply lhs and rhs
// like the dot with the given precision algorithm would. Useful e.g. rewriting
// dot as multiply+reduce.
absl::StatusOr<HloInstruction*> MakeMultiplyForDotPrecisionAlgorithm(
    HloInstruction* lhs, HloInstruction* rhs,
    const PrecisionConfig::Algorithm& algorithm);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_UTILS_DOT_UTILS_H_
