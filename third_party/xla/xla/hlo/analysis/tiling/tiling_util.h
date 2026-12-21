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

#ifndef XLA_HLO_ANALYSIS_TILING_TILING_UTIL_H_
#define XLA_HLO_ANALYSIS_TILING_TILING_UTIL_H_

#include <cstdint>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/source_location.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape.h"
#include "xla/xla.pb.h"

namespace xla {

// Returns true if `roots` represents a multi-output fusion (i.e. has more than
// one root) and all roots have the same shape according to `eq`.
bool IsSameShapeMultiOutputFusion(absl::Span<const HloInstructionAdaptor> roots,
                                  Shape::Equal eq);

bool IsSameShapeMultiOutputFusion(const HloFusionInstruction& fusion,
                                  Shape::Equal eq);

// Returns true if `hlo` is a tuple-producing instruction whose output `k`
// depends only on operand `k`, with the same tile mapping for every `k`.
//
// Currently multi-operand all-gather and reduce-scatter qualify.
bool HasIndependentOutputs(const HloInstruction& hlo);

// A sequential loop dimension introduced by an HLO instruction (e.g. a dot
// contracting dimension, a reduce dimension, or a ragged-dot group/contracting
// dimension).
struct SequentialDimension {
  // Position in the HLO instruction's ordered dimension list:
  // [parallel output dims..., sequential dims...].
  int64_t dim_position;
  // Size of the sequential dimension (non-negative).
  int64_t dimension_size;

  bool operator==(const SequentialDimension& other) const {
    return dim_position == other.dim_position &&
           dimension_size == other.dimension_size;
  }
  bool operator!=(const SequentialDimension& other) const {
    return !(*this == other);
  }
};

// Returns the sequential loop dimensions introduced by `hlo` in op order
// (contracting dimensions for dot/scaled-dot, reduction dimensions for reduce,
// and group and/or contracting dimensions for ragged-dot).
//
// Note: `kScan` is not included because `TilingSpace::ProcessScan` converts an
// existing output dimension to sequential rather than introducing a new one.
llvm::SmallVector<SequentialDimension, 4> GetSequentialDimensions(
    const HloInstruction& hlo);

// Triton requires that all block dimensions are a power of 2.
// TODO(b/353484968): Delete this function once we have constraints to only
// propagate tile sizes that are a power of 2.
llvm::SmallVector<int64_t> GetPaddedTileSizes(
    llvm::ArrayRef<int64_t> tile_sizes);

// Example: op x, tile {0, 16}, reason "sizes must be > 0" ->
// "Bad tile for x: sizes must be > 0 (tile {0,16}, shape f32[2,8])".
absl::Status BadTileError(
    const HloInstruction& op, absl::Span<const int64_t> tile,
    absl::string_view reason,
    absl::SourceLocation loc = absl::SourceLocation::current());

// Rounds tile sizes up to powers of two.
// Example: {3, 16, 5} -> {4, 16, 8}.
// Fails with BadTileError if the padded tile has more than `max_tile_elements`
// elements. The error records the caller's location. A size <= 0 is a bug in
// the caller and crashes.
absl::StatusOr<llvm::SmallVector<int64_t>> GetCheckedPaddedTileSizes(
    const HloInstruction& op, absl::Span<const int64_t> tile_sizes,
    int64_t max_tile_elements,
    absl::SourceLocation loc = absl::SourceLocation::current());

// Returns true if `option` (or `EXPERIMENTAL_TILING_OPTION_ALL`) is enabled in
// `instr`'s module debug options.
bool IsExperimentalTilingOptionEnabled(
    const HloInstruction& instr, DebugOptions::ExperimentalTilingOption option);

}  // namespace xla

#endif  // XLA_HLO_ANALYSIS_TILING_TILING_UTIL_H_
