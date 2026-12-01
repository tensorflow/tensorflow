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

#ifndef XLA_BACKENDS_CPU_CODEGEN_TILED_TILED_FUSION_SUPPORT_H_
#define XLA_BACKENDS_CPU_CODEGEN_TILED_TILED_FUSION_SUPPORT_H_

#include "absl/status/status.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {

// Returns true if array element `type` is supported by the tiled CPU emitter.
// Requires `primitive_util::IsArrayType(type)`.
bool IsSupportedTilingType(PrimitiveType type);

// Returns true if `dot` is a GEMV or GEMM dot supported by the tiled CPU
// emitter.
bool IsSupportedTiledDot(const HloInstruction& dot);

// Verifies that every array subshape in `fusion` fits within the tiled CPU
// emitter's maximum supported tensor rank.
absl::Status VerifyTensorRanks(const HloFusionInstruction& fusion);

// Verifies that `fusion` satisfies the pure HLO shape, type, and opcode
// constraints of the tiled CPU emitter.
absl::Status CheckTiledFusionSupported(const HloFusionInstruction& fusion);

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_CODEGEN_TILED_TILED_FUSION_SUPPORT_H_
