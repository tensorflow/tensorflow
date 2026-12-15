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

#ifndef XLA_CODEGEN_TILING_RESHAPE_ANALYSIS_H_
#define XLA_CODEGEN_TILING_RESHAPE_ANALYSIS_H_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/codegen/tiling/tile.h"
#include "xla/codegen/tiling/tiling_space.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/shape.h"

namespace xla::gpu {

// Categorizes a "minimal" reshape.
enum class MinimalReshapeCategory {
  kIdentity,       // E.g. [8] -> [8]
  kIncreaseRank,   // E.g. [8] -> [1, 8, 1]
  kDecreaseRank,   // E.g. [1, 8, 1] -> [8]
  kExpandShape,    // E.g. [8] -> [4, 2]
  kCollapseShape,  // E.g. [4, 2] -> [8]
  kGeneric,        // E.g. [2, 5, 7] -> [7, 5, 2] or [8, 16] -> [4, 32]
};

// Represents a contiguous range of dimension IDs.
struct DimensionRange {
  int64_t start;
  int64_t count;

  DimensionRange(int64_t start, int64_t count) : start(start), count(count) {}

  explicit DimensionRange(llvm::ArrayRef<int64_t> ids)
      : start(ids.empty() ? 0 : ids.front()),
        count(static_cast<int64_t>(ids.size())) {}

  bool operator==(const DimensionRange& other) const = default;

  int64_t end() const { return start + count - 1; }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const DimensionRange& range) {
    absl::Format(&sink, "[%d, %d]", range.start, range.count);
  }
};

// Represents a "minimal" reshape (subshape from reshape), i.e. a reshape that
// cannot be decomposed into a series of smaller reshapes.
// For example, [8, 4] -> [8, 2, 2] is not a minimal reshape; it has matching
// subshapes [8] -> [8] and [4] -> [2, 2].
struct MinimalReshape {
  DimensionRange input_dim_ids;
  DimensionRange output_dim_ids;
  MinimalReshapeCategory category;

  bool operator==(const MinimalReshape& other) const = default;

  std::string ToString() const;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const MinimalReshape& reshape) {
    sink.Append(reshape.ToString());
  }
};

// Returns the category for a single minimal reshape segment.
MinimalReshapeCategory GetMinimalReshapeCategory(
    const Shape& input_shape, const Shape& output_shape,
    llvm::ArrayRef<int64_t> input_ids, llvm::ArrayRef<int64_t> output_ids);

// Scans input and output shapes from left to right in an attempt to find
// subshapes with the same number of elements (minimal reshapes).
//
// For example, [4, 8, 12] -> [32, 3, 4] can be represented as a composition of
// two minimal reshapes:
// 1. [4, 8] -> [32] (CollapseShape)
// 2. [12] -> [3, 4] (ExpandShape)
//
// Size-1 dimension handling:
// Dimensions of size 1 are grouped with adjacent dimensions to form minimal
// reshapes. They are prioritized to be grouped with the subsequent dimension.
// If no subsequent dimension (e.g., they are trailing), they are grouped with
// the preceding dimension.
//
// Example: [8, 1, 8, 1] -> [8, 8] results in:
// 1. [8] -> [8]       (Category: kIdentity)
// 2. [1, 8, 1] -> [8] (Category: kDecreaseRank)
std::vector<MinimalReshape> GetMinimalReshapes(const Shape& input_shape,
                                               const Shape& output_shape);

// Extracts indices of non-trivial dimensions from a span of dimensions.
//
// For example, for shape [1,3,5,1,7,1,11], it returns [1, 2, 4, 6].
llvm::SmallVector<int64_t> PositionsOfNonTrivialDims(
    absl::Span<const int64_t> dimensions);

// Adds symbolic tile-size constraints for a minimal collapse reshape
// (`source_dims` -> 1D) into `tiling_space`.
//
// Matches the contiguous tiling pattern in `VerifyReshapeContiguity`:
// when all outer source strides are 1, the collapse is contiguous iff there
// exist `0 <= p <= q < n` such that:
//   - dims `0 .. p - 1` have tile size 1,
//   - dim `p` is arbitrary (the at-most-one partially tiled dimension),
//   - dims `p + 1 .. q` are fully covered (`size == dim`, or for the innermost
//     dim also `size * stride == dim`),
//   - dims `q + 1 .. n - 1` have tile size 1.
//
// Skips constraint emission (deferring to concrete `VerifyReshapeContiguity`)
// if any tile size is not a single tile-size variable or positive constant
// (e.g. compound expressions, non-positive constants, or expressions depending
// on tile IDs or runtime variables), if any outer stride is not constant 1, or
// if the inner stride is not a positive constant.
void AddCollapseReshapeConstraint(TilingSpace& tiling_space,
                                  absl::Span<const int64_t> source_dims,
                                  absl::Span<const DimTile> source_tiles);

// Adds symbolic tile-size constraints for a minimal expand reshape
// (1D `source_dim_size` -> `target_dims`) into `tiling_space`.
//
// When the linear source tile has the canonical form
// `offset = tid_d * ts_d`, `size = ts_d`, `stride = 1` over an unconstrained
// dimension `d` of size `>= source_dim_size`, delinearizing `[L, L + ts_d - 1]`
// produces a contiguous multidim tile (at most one partially tiled dim `k`,
// dims `< k` having size 1, dims `> k` fully covered) iff for some
// `k in [0, n)`:
//   - `ts_d % F_k == 0` (so all dims `> k` are fully covered), and
//   - if `k > 0`, `F_{k-1} % ts_d == 0` (so no tile crosses a dim `k-1`
//     boundary, keeping all dims `< k` at size 1),
// where `F_k = prod_{m = k+1}^{n-1} target_dims[m]` is the flat stride of
// target dim `k`.
//
// Skips constraint emission (deferring to concrete `VerifyReshapeContiguity`)
// for non-canonical offsets, non-unit strides, peer-partitioned dimensions, or
// restricted tile-ID domains.
void AddExpandReshapeConstraint(
    TilingSpace& tiling_space, int64_t source_dim_size,
    const DimTile& source_tile,
    absl::Span<const std::pair<SymbolicExpr, Interval>> source_constraints,
    absl::Span<const int64_t> target_dims);

// Checks whether a minimal reshape (Collapse or Expand) has a supported
// contiguity pattern.
//
// =============================================================================
//                       RESHAPE TILING PROPAGATION
// =============================================================================
// Tiling propagation maps tiles between a 1D "linear" side and a
// "multidimensional" side (e.g., [12] <-> [3, 4]).
//
// We support two distinct tiling patterns for collapse and expand reshapes:
//
// -----------------------------------------------------------------------------
// PATTERN 1: CONTIGUOUS TILING
// -----------------------------------------------------------------------------
// All active dimensions have stride 1. We allow AT MOST ONE partially tiled
// dimension on the multidim side.
//
// Visual layout of multidim tiles (from left/outermost to right/innermost):
//
//   [  1,  1,  ...,  1,   Partially Tiled,   Full,  Full,  ...,  Full  ]
//    \________________/  \_______________/  \_________________________/
//      Outer Skipped       At most one dim        Inner Fully Covered
//       (size == 1)       (1 < size < dim)       (size*stride == dim)
//                    ^                        ^
//              Index i                  Index j
//
// --- Concrete Collapse Examples ([3, 4] -> [12]) ---
//   * SUPPORTED:
//     - multidim tile: [1, 2] -> linear tile: [2]
//       Tiling only the innermost dimension partially.
//     - multidim tile: [2, 4] -> linear tile: [8]
//       Tiling the outer dimension partially, innermost is fully covered.
//     - multidim tile: [3, 4] -> linear tile: [12]
//       All fully covered.
//   * UNSUPPORTED:
//     - multidim tile: [2, 2] -> linear tile would have holes/gaps!
//
// -----------------------------------------------------------------------------
// PATTERN 2: STRIDED (NON-CONTIGUOUS) TILING
// -----------------------------------------------------------------------------
// We allow EXACTLY ONE dimension on the multidim side to have a stride > 1.
// This is the "strided" dimension.
//
// --- Collapse [3, 4] -> [12] ---
// Assume source strides are [2, 1].
//   * SUPPORTED:
//     - multidim tile stride [2, 1] with multidim tile sizes [2, 1].
//       Linear indices: { 0, 8 } (size 2, stride 8).
//   * UNSUPPORTED:
//     - multidim tile strides [2, 1] with multidim tile sizes [2, 2].
//       Linear indices: { 0, 8, 1, 9 } does not have a constant stride.
//
// --- Expand [12] -> [3, 4] ---
// The flat strides of target [3, 4] are [4, 1]. If the linear source tile has a
// stride > 1, it MUST match one of these flat strides.
//   * SUPPORTED:
//     - Linear tile has stride 4.
//       Matches flat stride of target Dim 0. Target Dim 0 is the strided dim.
//       Target tiles: Dim 0 (tiled size > 1), Dim 1 (must be size 1).
//       Linear Source:  [ X . . . X . . . X ]  (stride 4)
//                        |       |       |
//       Target [3, 4]:  (0,0)   (1,0)   (2,0)  (Stepped along Dim 0)
//   * NOTE on restricting to flat strides:
//     - About flat strides: For a target shape [D0, D1, D2], the flat strides
//       are [D1*D2, D2, 1].
//     - Mathematically, any stride that is a multiple of a target flat stride
//       (e.g. linear stride 8) is also valid. It would map onto target Dim 0
//       with a mapped stride of 2 (matching indices at (0,0) and (2,0)).
//     - For simplicity, the current implementation
//       strictly enforces that the linear stride must equal the flat stride
//       (i.e. mapped target stride is always 1), as stride multiples are not
//       generated during tiling propagation.
//   * UNSUPPORTED:
//     - Linear tile has stride 2.
absl::Status VerifyReshapeContiguity(absl::Span<const int64_t> source_dims,
                                     absl::Span<const DimTile> source_tiles,
                                     absl::Span<const int64_t> target_dims,
                                     absl::Span<const DimTile> target_tiles);

}  // namespace xla::gpu

namespace xla {
using ::xla::gpu::DimensionRange;
using ::xla::gpu::GetMinimalReshapes;
using ::xla::gpu::MinimalReshape;
using ::xla::gpu::MinimalReshapeCategory;
using ::xla::gpu::PositionsOfNonTrivialDims;
}  // namespace xla

#endif  // XLA_CODEGEN_TILING_RESHAPE_ANALYSIS_H_
