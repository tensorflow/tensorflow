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

#include "xla/hlo/analysis/tiling/reshape_analysis.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/analysis/tiling/constraint_expression.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla {
namespace {

using ::llvm::SmallVector;

// Returns dimensions with size > 1.
llvm::SmallVector<int64_t> GetNonOneDimensions(const Shape& shape,
                                               llvm::ArrayRef<int64_t> ids) {
  llvm::SmallVector<int64_t> non_one_dims;
  for (int64_t id : ids) {
    if (shape.dimensions(id) > 1) {
      non_one_dims.push_back(shape.dimensions(id));
    }
  }
  return non_one_dims;
}

// Returns a string representation of the MinimalReshapeCategory.
absl::string_view ReshapeCategoryToString(MinimalReshapeCategory category) {
  switch (category) {
    case MinimalReshapeCategory::kIdentity:
      return "kIdentity";
    case MinimalReshapeCategory::kIncreaseRank:
      return "kIncreaseRank";
    case MinimalReshapeCategory::kDecreaseRank:
      return "kDecreaseRank";
    case MinimalReshapeCategory::kExpandShape:
      return "kExpandShape";
    case MinimalReshapeCategory::kCollapseShape:
      return "kCollapseShape";
    case MinimalReshapeCategory::kGeneric:
      return "kGeneric";
  }
}

// Returns true if the tile fully covers the given dimension size.
// This is the case if size == dim or size * stride == dim.
bool DimIsFullyCovered(const DimTile& tile, int64_t dim) {
  auto size_val = tile.size.TryGetConstantValue();
  if (!size_val.has_value()) {
    return false;
  }

  if (*size_val == dim) {
    return true;
  }

  auto stride_val = tile.stride.TryGetConstantValue();
  return stride_val.has_value() && (*size_val * *stride_val) == dim;
}

}  // namespace

MinimalReshapeCategory GetMinimalReshapeCategory(
    const Shape& input_shape, const Shape& output_shape,
    llvm::ArrayRef<int64_t> input_ids, llvm::ArrayRef<int64_t> output_ids) {
  llvm::SmallVector<int64_t> input_non_one =
      GetNonOneDimensions(input_shape, input_ids);
  llvm::SmallVector<int64_t> output_non_one =
      GetNonOneDimensions(output_shape, output_ids);

  if (input_non_one == output_non_one) {
    if (input_ids.size() < output_ids.size()) {
      return MinimalReshapeCategory::kIncreaseRank;
    }
    if (input_ids.size() > output_ids.size()) {
      return MinimalReshapeCategory::kDecreaseRank;
    }
    return MinimalReshapeCategory::kIdentity;
  }

  if (input_non_one.size() == 1 && output_non_one.size() > 1) {
    return MinimalReshapeCategory::kExpandShape;
  }

  if (input_non_one.size() > 1 && output_non_one.size() == 1) {
    return MinimalReshapeCategory::kCollapseShape;
  }

  return MinimalReshapeCategory::kGeneric;
}

std::vector<MinimalReshape> GetMinimalReshapes(const Shape& input_shape,
                                               const Shape& output_shape) {
  CHECK_EQ(ShapeUtil::ElementsIn(input_shape),
           ShapeUtil::ElementsIn(output_shape))
      << "Input and output shapes must have the same number of elements.";

  std::vector<MinimalReshape> reshapes;
  int64_t input_dim_id = 0;
  int64_t output_dim_id = 0;
  int64_t input_num_elements = 1;
  int64_t output_num_elements = 1;
  SmallVector<int64_t> input_ids;
  SmallVector<int64_t> output_ids;

  const int64_t input_rank = input_shape.dimensions().size();
  const int64_t output_rank = output_shape.dimensions().size();
  while (input_dim_id < input_rank || output_dim_id < output_rank ||
         !input_ids.empty() || !output_ids.empty()) {
    if (input_dim_id < input_rank &&
        (input_ids.empty() || input_num_elements < output_num_elements)) {
      input_num_elements *= input_shape.dimensions(input_dim_id);
      input_ids.push_back(input_dim_id++);
      continue;
    }

    if (output_dim_id < output_rank &&
        (output_ids.empty() || output_num_elements < input_num_elements)) {
      output_num_elements *= output_shape.dimensions(output_dim_id);
      output_ids.push_back(output_dim_id++);
      continue;
    }

    // Once one shape is fully processed, absorb any remaining size-1 dimensions
    // from the other into the current minimal reshape. This groups trivial
    // dimensions, e.g., [1, 8, 1] -> [8] is a single minimal reshape.
    if (input_dim_id == input_rank) {
      while (output_dim_id < output_rank &&
             output_shape.dimensions(output_dim_id) == 1) {
        output_ids.push_back(output_dim_id++);
      }
    }
    if (output_dim_id == output_rank) {
      while (input_dim_id < input_rank &&
             input_shape.dimensions(input_dim_id) == 1) {
        input_ids.push_back(input_dim_id++);
      }
    }

    MinimalReshapeCategory category = GetMinimalReshapeCategory(
        input_shape, output_shape, input_ids, output_ids);
    reshapes.push_back(
        {DimensionRange(input_ids), DimensionRange(output_ids), category});
    input_ids.clear();
    output_ids.clear();
    input_num_elements = 1;
    output_num_elements = 1;
  }

  return reshapes;
}

std::string MinimalReshape::ToString() const {
  return absl::StrFormat("%v -> %v (%s)", input_dim_ids, output_dim_ids,
                         ReshapeCategoryToString(category));
}

llvm::SmallVector<int64_t> PositionsOfNonTrivialDims(
    absl::Span<const int64_t> dimensions) {
  llvm::SmallVector<int64_t> positions;
  for (const auto& [i, dim] : llvm::enumerate(dimensions)) {
    if (dim != 1) {
      positions.push_back(i);
    }
  }

  return positions;
}

void AddCollapseReshapeConstraint(TilingSpace& tiling_space,
                                  absl::Span<const int64_t> source_dims,
                                  absl::Span<const DimTile> source_tiles) {
  const int n = static_cast<int>(source_tiles.size());
  CHECK_EQ(source_dims.size(), n);
  if (n < 2) {
    return;
  }

  SmallVector<SymbolicExpr, 4> tile_sizes;
  tile_sizes.reserve(n);
  for (int k = 0; k < n; ++k) {
    std::optional<SymbolicExpr> remapped =
        ConvertTileExprToTileSizeExpr(source_tiles[k].size, tiling_space);
    if (remapped.has_value() &&
        ((remapped->GetType() == SymbolicExprType::kConstant &&
          remapped->GetValue() > 0) ||
         remapped->GetType() == SymbolicExprType::kVariable)) {
      tile_sizes.push_back(*remapped);
      continue;
    }
    VLOG(2) << "Skipping symbolic collapse reshape constraint: tile size "
            << (source_tiles[k].size ? source_tiles[k].size.ToString() : "null")
            << " is not a single tile-size variable or positive constant.";
    return;
  }

  // Only emit constraints when all outer strides are constant 1. Non-unit outer
  // strides are rare and may normalize to 1 in concrete mode when a tile size
  // becomes 1 (e.g. from reduce-window or gather), so defer them to concrete
  // verification.
  for (int k = 0; k < n - 1; ++k) {
    if (!source_tiles[k].stride.IsConstantValue(1)) {
      VLOG(2) << "Skipping symbolic collapse reshape constraint: outer dim "
              << k << " has non-unit stride "
              << source_tiles[k].stride.ToString();
      return;
    }
  }

  std::optional<int64_t> inner_stride =
      source_tiles[n - 1].stride.TryGetConstantValue();
  if (!inner_stride.has_value() || *inner_stride <= 0) {
    VLOG(2) << "Skipping symbolic collapse reshape constraint: inner stride "
            << source_tiles[n - 1].stride.ToString()
            << " is not a positive constant.";
    return;
  }

  SmallVector<ConstraintExpression, 4> is_full;
  is_full.reserve(n);
  for (int m = 0; m < n; ++m) {
    ConstraintExpression full(
        {tile_sizes[m], Interval{source_dims[m], source_dims[m]}});
    if (m == n - 1 && *inner_stride > 1 &&
        source_dims[m] % *inner_stride == 0) {
      int64_t strided_full = source_dims[m] / *inner_stride;
      full = full || ConstraintExpression(
                         {tile_sizes[m], Interval{strided_full, strided_full}});
    }
    is_full.push_back(std::move(full));
  }

  ConstraintExpression collapse_constraint =
      ConstraintExpression::GetUnsatisfiable();
  for (int p = 0; p < n; ++p) {
    for (int q = p; q < n; ++q) {
      ConstraintExpression conjunction =
          ConstraintExpression::GetAlwaysSatisfied();
      for (int m = 0; m < p; ++m) {
        conjunction = conjunction &&
                      ConstraintExpression({tile_sizes[m], Interval{1, 1}});
      }
      for (int m = p + 1; m <= q; ++m) {
        conjunction = conjunction && is_full[m];
      }
      for (int m = q + 1; m < n; ++m) {
        conjunction = conjunction &&
                      ConstraintExpression({tile_sizes[m], Interval{1, 1}});
      }
      collapse_constraint = collapse_constraint || conjunction;
    }
  }
  tiling_space.AddConstraint(collapse_constraint);
}

void AddExpandReshapeConstraint(
    TilingSpace& tiling_space, int64_t source_dim_size,
    const DimTile& source_tile,
    absl::Span<const std::pair<SymbolicExpr, Interval>> source_constraints,
    absl::Span<const int64_t> target_dims) {
  const int n = static_cast<int>(target_dims.size());
  if (n < 2 || !source_tile.stride.IsConstantValue(1)) {
    return;
  }

  std::optional<SymbolicExpr> remapped_size =
      ConvertTileExprToTileSizeExpr(source_tile.size, tiling_space);
  if (!remapped_size.has_value() ||
      remapped_size->GetType() != SymbolicExprType::kVariable) {
    return;
  }
  SymbolicExpr tile_size_var = *remapped_size;
  int64_t dim_id = tile_size_var.GetValue();

  SymbolicExprContext* ctx = tiling_space.symbolic_expr_context();
  SymbolicExpr expected_offset =
      (CreateDimExpr(dim_id, ctx) * source_tile.size).Canonicalize();
  if (source_tile.offset.Canonicalize() != expected_offset) {
    return;
  }

  const TilingSpace::DimensionInfo dim_info = tiling_space.dimensions()[dim_id];
  if (dim_info.peer_dim.has_value() ||
      dim_info.dimension_size < source_dim_size) {
    return;
  }

  for (const auto& [expr, interval] : source_constraints) {
    if (!expr.IsFunctionOfVariable(dim_id)) {
      continue;
    }
    if (expr.Canonicalize() != expected_offset || interval.lower > 0 ||
        interval.upper < source_dim_size - 1) {
      return;
    }
  }

  SmallVector<int64_t, 4> flat_strides(n, 1);
  for (int i = n - 2; i >= 0; --i) {
    flat_strides[i] = flat_strides[i + 1] * target_dims[i + 1];
  }

  ConstraintExpression expand_constraint =
      ConstraintExpression::GetUnsatisfiable();
  for (int k = 0; k < n; ++k) {
    ConstraintExpression conjunction =
        ConstraintExpression::GetAlwaysSatisfied();
    if (flat_strides[k] > 1) {
      conjunction =
          conjunction && ConstraintExpression(
                             {tile_size_var % flat_strides[k], Interval{0, 0}});
    }
    if (k > 0) {
      conjunction =
          conjunction &&
          ConstraintExpression(
              {CreateSymbolicConstant(flat_strides[k - 1], ctx) % tile_size_var,
               Interval{0, 0}});
    }
    expand_constraint = expand_constraint || conjunction;
  }
  tiling_space.AddConstraint(expand_constraint);
}

absl::Status VerifyReshapeContiguity(absl::Span<const int64_t> source_dims,
                                     absl::Span<const DimTile> source_tiles,
                                     absl::Span<const int64_t> target_dims,
                                     absl::Span<const DimTile> target_tiles) {
  const bool is_collapse = target_tiles.size() < source_tiles.size();

  absl::Span<const int64_t> multidim_side_dims =
      is_collapse ? source_dims : target_dims;
  absl::Span<const DimTile> multidim_side_tiles =
      is_collapse ? source_tiles : target_tiles;
  absl::Span<const DimTile> linear_side_tiles =
      is_collapse ? target_tiles : source_tiles;

  auto FormatError = [&](auto... args) {
    return absl::UnimplementedError(absl::StrCat(
        "Reshape is non-contiguous [", absl::StrJoin(source_dims, ", "),
        "] -> [", absl::StrJoin(target_dims, ", "), "], tiling ",
        absl::StrJoin(source_tiles, "; "), " -> ",
        absl::StrJoin(target_tiles, "; "), ": ", args...));
  };

  if (linear_side_tiles.size() != 1) {
    return FormatError("Expected linear side to have 1 tile, got ",
                       linear_side_tiles.size(), ".");
  }
  if (multidim_side_tiles.empty()) {
    return FormatError("Expected multidim side to be non-empty.");
  }

  // ===========================================================================
  // 1. Stride Verification & Strided Dimension Identification
  // ===========================================================================
  int n = static_cast<int>(multidim_side_tiles.size());
  auto source_stride_check_span =
      is_collapse ? multidim_side_tiles.subspan(0, n - 1) : linear_side_tiles;

  // Extract and validate source strides.
  std::vector<int64_t> source_strides;
  for (const auto& source_stride : source_stride_check_span) {
    std::optional<int64_t> source_stride_val =
        source_stride.stride.TryGetConstantValue();
    if (!source_stride_val.has_value()) {
      return FormatError("Expect constant source tile stride. Got: ",
                         source_stride.stride.ToString());
    }
    CHECK_GT(*source_stride_val, 0) << source_stride;
    source_strides.push_back(*source_stride_val);
  }

  // Identify which dimensions (if any) are strided (stride > 1).
  // - In Collapse: any outer source dimension (except the innermost) with
  //   stride > 1 is strided.
  // - In Expand: the single linear source stride must match one of the flat
  //   strides of the target dimensions to identify which target dimension is
  //   strided. For target shape [D0, D1, D2], flat strides are [D1*D2, D2, 1].
  std::vector<int> strided_dims;
  if (is_collapse) {
    for (int j = 0; j < source_strides.size(); ++j) {
      if (source_strides[j] > 1) {
        strided_dims.push_back(j);
      }
    }
  } else if (source_strides[0] > 1) {
    int64_t flat_stride = 1;
    for (int i = n - 2; i >= 0; --i) {
      flat_stride *= multidim_side_dims[i + 1];
      if (source_strides[0] == flat_stride) {
        strided_dims.push_back(i);
        break;
      }
    }
    if (strided_dims.empty()) {
      return FormatError(
          "Source tile stride (=", source_strides[0],
          ") does not match any of the flat strides of the target dimensions");
    }
  }

  // We only support at most one strided dimension.
  if (strided_dims.size() > 1) {
    return FormatError(
        "At most one dimension can have stride >1, found strided dimensions: [",
        absl::StrJoin(strided_dims, ", "), "]");
  }

  // ===========================================================================
  // 2. Non-Contiguous Tiling Verification (Has Strided Dimension)
  // ===========================================================================
  // If a strided dimension is present, we enforce a strict rule: No other
  // dimension on the multidim side can be tiled (all others must have size 1).
  if (!strided_dims.empty()) {
    int strided_dim = strided_dims[0];
    for (int j = 0; j < n; ++j) {
      if (j != strided_dim && !multidim_side_tiles[j].size.IsConstantValue(1)) {
        return FormatError(
            "For non-contiguous source tile stride, only the strided "
            "dimension ",
            strided_dim, " can have size > 1. Found: dim ", j, " has size ",
            multidim_side_tiles[j].size.ToString(), ".");
      }
    }
    return absl::OkStatus();
  }

  // ===========================================================================
  // 3. Contiguous Tiling Verification (All strides are 1)
  // ===========================================================================
  // Verify that the multidim side has at most one partially tiled dimension.
  // - In Expand: we allow inner dimensions to be fully covered.
  // - In Collapse: we allow the inner dimensions to be fully covered, or
  //   partially tiled with size 1 ONLY if they are at the innermost boundary
  //   (i.e., not sandwiched between other tiled dimensions).
  //   A sandwiched size-1 tile is a partially tiled dimension that introduces
  //   irregular gaps in the access pattern (non-contiguous collapse), whereas
  //   an innermost size-1 tile only introduces a regular stride multiplier.
  int i = 0;
  while (i < n && multidim_side_tiles[i].size.IsConstantValue(1)) {
    ++i;
  }

  int j = n - 1;
  // Tracks if all dimensions processed so far (from right to left) have a tile
  // size of 1. If we encounter any dimension with tile size > 1, this becomes
  // false, meaning any subsequent size-1 dimensions are "sandwiched" (have a
  // tiled dimension to their right).
  bool all_suffix_is_size_1 = true;
  while (j >= 0) {
    auto size_val = multidim_side_tiles[j].size.TryGetConstantValue();
    if (!size_val.has_value()) {
      break;
    }
    if (DimIsFullyCovered(multidim_side_tiles[j], multidim_side_dims[j])) {
      if (*size_val > 1) {
        all_suffix_is_size_1 = false;
      }
      --j;
    } else if (is_collapse && *size_val == 1 && all_suffix_is_size_1) {
      // We can skip a size-1 dimension during collapse only if it is not
      // sandwiched (all_suffix_is_size_1 is still true).
      --j;
    } else {
      break;
    }
  }

  // All dimensions before i are size 1 and all dimensions after j are full.
  // If i >= j, then only index k=i=j potentially partially tiled.
  if (i < j) {
    return FormatError("Multiple dimensions are partially tiled");
  }

  return absl::OkStatus();
}

}  // namespace xla
