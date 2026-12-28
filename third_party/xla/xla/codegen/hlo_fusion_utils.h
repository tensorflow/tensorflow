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

#ifndef XLA_CODEGEN_HLO_FUSION_UTILS_H_
#define XLA_CODEGEN_HLO_FUSION_UTILS_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "absl/functional/any_invocable.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/codegen/hlo_fusion_spec.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape.h"

namespace xla {

// Returns true if `instr` is an elementwise intermediate (excluding layout
// changing copies) or a bitcast/bitcast like op with 1 to
// `allowed_operand_count` operands.
bool IsIntermediate(const HloInstruction* instr, int allowed_operand_count = 1);

// Returns true if `node` is not a tuple, parameter, or intermediate op.
bool IsNonTrivialHeroUser(const HloInstructionAdaptor& node);

// Finds the unique hero instruction reachable from `root` through intermediates
// that satisfies `predicate`, provided no non trivial hero user is reachable
// from that hero.
std::optional<HloInstructionAdaptor> FindHero(
    const HloInstructionAdaptor& root,
    absl::AnyInvocable<bool(const HloInstruction&)> predicate);

// Returns true if every root of `fusion_spec` is a `kDynamicUpdateSlice` or a
// `kBitcast` of a `kDynamicUpdateSlice`.
bool IsDynamicUpdateSliceFusion(const HloFusionSpec& fusion_spec);

// Returns the `kDynamicUpdateSlice` instructions defining `roots` (peeling
// root `kBitcast` wrappers).
std::vector<HloInstructionAdaptor> GetOutputDefiningDynamicUpdateSlices(
    absl::Span<HloInstructionAdaptor const> roots);

// Returns whether `fusion_adaptor` satisfies the pure HLO structural and
// non racing base parameter constraints of the dynamic update slice emitter.
absl::StatusOr<bool> CanEmitFusedDynamicUpdateSlice(
    const HloFusionAdaptor& fusion_adaptor);

// Returns true if `fusion_adaptor` has at least one root, every root is a
// direct `kDynamicUpdateSlice` (no root `kBitcast` wrappers), and
// `fusion_adaptor` satisfies `CanEmitFusedDynamicUpdateSlice`. Does not check
// `BufferAssignment`; callers emitting in-place code must still verify
// aliasing via `CanEmitFusedDynamicUpdateSliceInPlace`.
bool CanTileDynamicUpdateSliceInPlace(const HloFusionAdaptor& fusion_adaptor);

// Returns the shape used for indexing a loop fusion (`fusion_root(0)`, or its
// first tuple element when `fusion_root(0)` is a tuple).
const Shape& GetLoopFusionIndexingShape(const HloFusionSpec& fusion_spec);

// Returns the update slice shape used for indexing a dynamic update slice
// fusion (`fusion_spec` must define at least one DUS root).
const Shape& GetDynamicUpdateSliceIndexingShape(
    const HloFusionSpec& fusion_spec);

// Returns the operand shape with the largest extent along the concatenate
// hero's concatenate dimension (used to index non fast copy concatenate
// fusions).
const Shape& GetConcatenateIndexingShape(const HloFusionSpec& fusion_spec);

// Returns true if `fusion_spec` is a single root `kConcatenate` that can be
// emitted on CPU using contiguous slice copies (`xla.copy_slice`) across byte
// addressable `kParameter` operands with layouts matching the output layout.
bool CanEmitFastCpuConcatenateCopy(const HloFusionSpec& fusion_spec);

// Returns the size of the single most major physical dimension partitioned by
// the fast CPU concatenate copy path, or `std::nullopt` if `concatenate` lacks
// a layout or concatenates along its most major physical dimension (in which
// case fast copy runs in a single workgroup).
std::optional<int64_t> GetFastCpuConcatenateOuterDimSize(
    const HloInstruction& concatenate);

}  // namespace xla

#endif  // XLA_CODEGEN_HLO_FUSION_UTILS_H_
