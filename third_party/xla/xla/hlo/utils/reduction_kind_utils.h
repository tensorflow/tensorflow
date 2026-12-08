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

#ifndef XLA_HLO_UTILS_REDUCTION_KIND_UTILS_H_
#define XLA_HLO_UTILS_REDUCTION_KIND_UTILS_H_

#include <memory>
#include <optional>

#include "xla/core/collectives/reduction_kind.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/xla_data.pb.h"

namespace xla {

// Returns the ReductionKind corresponding to the given HloOpcode and
// PrimitiveType.
// Returns std::nullopt if the HloOpcode cannot be mapped to a ReductionKind.
std::optional<ReductionKind> OpcodeToReductionKind(HloOpcode hlo_opcode,
                                                   PrimitiveType type);

// Attempts to match instruction to one of the possible cases for
// ReductionKind.
std::optional<ReductionKind> MatchReductionInstruction(
    const HloInstruction* hlo);

// Attempts to match computation to one of the possible cases in ReductionKind.
std::optional<ReductionKind> MatchReductionComputation(
    const HloComputation* computation);

// Creates a computation that performs a reduction operation.
std::unique_ptr<HloComputation> MakeReductionComputation(
    ReductionKind reduction_kind, PrimitiveType element_type);

// Returns the HloOpcode corresponding to the given ReductionKind.
// Certain reduction kinds can map to different opcodes depending on the
// element type (e.g. ReductionKind::MIN maps to kMinimum for numeric types and
// kAnd for PRED).
HloOpcode ReductionKindToOpcode(ReductionKind reduction_kind,
                                PrimitiveType element_type);

// Returns the reduction identity value for a certain ReductionKind and
// PrimitiveType.
std::optional<Literal> GetReductionIdentity(ReductionKind kind,
                                            PrimitiveType type);

}  // namespace xla

#endif  // XLA_HLO_UTILS_REDUCTION_KIND_UTILS_H_
