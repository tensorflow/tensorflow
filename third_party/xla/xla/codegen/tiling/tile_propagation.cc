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

#include "xla/codegen/tiling/tile_propagation.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/codegen/tiling/constraint_expression.h"
#include "xla/codegen/tiling/reshape_analysis.h"
#include "xla/codegen/tiling/tile.h"
#include "xla/codegen/tiling/tiling_space.h"
#include "xla/hlo/analysis/indexing_analysis.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal_util.h"
#include "xla/permutation_util.h"
#include "xla/primitive_util.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::llvm::ArrayRef;
using ::llvm::SmallVector;
using ::mlir::MLIRContext;

DimTile GetDimTile(const TilingSpace::DimensionInfo& dim_info,
                   int64_t num_dimensions, MLIRContext* ctx) {
  if (dim_info.tile_size.has_value()) {
    CHECK_GE(*dim_info.tile_size, 0)
        << "Concrete tile size cannot be negative.";
  }

  SymbolicExpr size =
      dim_info.tile_size.has_value()
          ? CreateSymbolicConstant(*dim_info.tile_size, ctx)
          : CreateSymbolExpr(dim_info.id.value(), num_dimensions, ctx);

  // If the tile size is greater than or equal to the dimension size, then
  // the dimension is trivial and can be replaced with 0.
  SymbolicExpr offset = dim_info.tile_size.has_value() &&
                                *dim_info.tile_size >= dim_info.dimension_size
                            ? CreateSymbolicConstant(0, ctx)
                            : CreateDimExpr(dim_info.id.value(), ctx) * size;

  return DimTile{
      offset, size, /*stride=*/CreateSymbolicConstant(1, ctx),
      /*upper_bound=*/CreateSymbolicConstant(dim_info.dimension_size, ctx)};
}

// Returns the constant value of the symbolic expr if it simplifies to one.
std::optional<int64_t> TryGetConstantValue(const SymbolicExpr& expr) {
  auto canonical = expr.Canonicalize();
  if (canonical.GetType() == SymbolicExprType::kConstant) {
    return canonical.GetValue();
  }
  return std::nullopt;
}

// Computes the interval of values `expr` can take over the concrete
// `tiling_space`. Returns an infeasible interval if the domain under
// `constraints` is known to be empty. Requires `!tiling_space.IsSymbolic()`.
Interval ComputeExpressionRange(
    const TilingSpace& tiling_space, SymbolicExpr expr,
    ArrayRef<std::pair<SymbolicExpr, Interval>> constraints) {
  CHECK(!tiling_space.IsSymbolic())
      << "Tile sizes must be assigned before computing expression ranges.";
  const bool has_per_output_tiles = tiling_space.HasPerOutputTiles();
  SmallVector<TilingSpace::DimensionInfo, 4> dims = tiling_space.dimensions();
  std::vector<IndexingMap::Variable> dim_vars;
  std::vector<IndexingMap::Variable> range_vars;
  dim_vars.reserve(dims.size());
  range_vars.reserve(dims.size());
  for (const TilingSpace::DimensionInfo& dim_info : dims) {
    int64_t tile_size = dim_info.tile_size.value();
    const bool is_variadic_peer_buffer_dim =
        has_per_output_tiles && dim_info.peer_dim.has_value() &&
        dim_info.peer_dim->mode == TilingSpace::PeerIndexing::kPerPeerBuffer;
    int64_t upper_bound = is_variadic_peer_buffer_dim
                              ? std::numeric_limits<int32_t>::max()
                              : tiling_space.GetNumTiles(dim_info);
    dim_vars.push_back(IndexingMap::Variable{0, upper_bound - 1});
    range_vars.push_back(IndexingMap::Variable{tile_size, tile_size});
  }
  SmallVector<TilingSpace::RTVarInfo, 4> rt_var_infos = tiling_space.rt_vars();
  std::vector<IndexingMap::Variable> rt_vars;
  rt_vars.reserve(rt_var_infos.size());
  for (const TilingSpace::RTVarInfo& rt_var : rt_var_infos) {
    rt_vars.push_back(IndexingMap::Variable{rt_var.bounds});
  }
  SymbolicMap map = SymbolicMap::Get(tiling_space.mlir_context(), dims.size(),
                                     dims.size() + rt_vars.size(), {expr});
  IndexingMap indexing_map(
      map, std::move(dim_vars), std::move(range_vars), std::move(rt_vars),
      absl::MakeConstSpan(constraints.data(), constraints.size()));
  indexing_map.Simplify();
  if (indexing_map.IsKnownEmpty()) {
    return Interval{0, -1};
  }
  return indexing_map.GetRangeEvaluator().ComputeExpressionRange(
      indexing_map.GetSymbolicMap().GetResult(0));
}

// Returns true if the symbolic expression simplifies to the given constant.
bool IsConstantValue(const SymbolicExpr& expr, int64_t value) {
  auto val = TryGetConstantValue(expr);
  return val.has_value() && *val == value;
}

// Returns true if the tile fully covers the given dimension size.
// This is the case if size == dim or size * stride == dim.
bool DimIsFullyCovered(const DimTile& tile, int64_t dim) {
  auto size_val = TryGetConstantValue(tile.size);
  if (!size_val.has_value()) {
    return false;
  }

  if (*size_val == dim) {
    return true;
  }

  auto stride_val = TryGetConstantValue(tile.stride);
  return stride_val.has_value() && (*size_val * *stride_val) == dim;
}

Tiles PropagateTileToInputForCwiseOp(const HloInstruction& hlo,
                                     const Tile& output_tile) {
  Tiles input_tiles;
  input_tiles.reserve(hlo.operand_count());
  for (const HloInstruction* operand : hlo.operands()) {
    // kClamp and kSelect allow scalar operands alongside non-scalar operands.
    if (operand->shape().IsArray() && operand->shape().dimensions().empty() &&
        !output_tile.dim_tiles().empty()) {
      input_tiles.push_back(output_tile.CloneWithNewDims({}));
    } else {
      input_tiles.push_back(output_tile);
    }
  }
  return input_tiles;
}

Tiles PropagateTileToInputForBroadcastOp(const HloBroadcastInstruction& bcast,
                                         const Tile& output_tile) {
  SmallVector<DimTile> dim_tiles;
  dim_tiles.reserve(bcast.operand(0)->shape().dimensions().size());
  for (auto broadcast_dim : bcast.dimensions()) {
    dim_tiles.push_back(output_tile.dim_tiles()[broadcast_dim]);
  };

  return {output_tile.CloneWithNewDims(std::move(dim_tiles))};
}

Tile PropagateTileToOutputForBroadcastOpImpl(
    const Shape& output_shape, absl::Span<const int64_t> bcast_dims,
    const Tile& input_tile) {
  int64_t output_rank = output_shape.dimensions().size();

  SmallVector<DimTile> dim_tiles;
  dim_tiles.reserve(output_rank);
  for (auto [output_dim_id, output_dim] :
       llvm::enumerate(output_shape.dimensions())) {
    auto bcast_dim = absl::c_find(bcast_dims, output_dim_id);
    // If the dimension is not a broadcast dimension, create a tile that covers
    // the entire dimension.
    if (bcast_dim == bcast_dims.end()) {
      dim_tiles.push_back(
          GetFullDimTile(output_dim, input_tile.mlir_context()));
      continue;
    }
    dim_tiles.push_back(
        input_tile.dim_tiles()[std::distance(bcast_dims.begin(), bcast_dim)]);
  }
  return input_tile.CloneWithNewDims(std::move(dim_tiles));
}

Tiles PropagateTileToOutputForBroadcastOp(const HloBroadcastInstruction& bcast,
                                          const Tile& input_tile) {
  return {PropagateTileToOutputForBroadcastOpImpl(
      bcast.shape(), bcast.dimensions(), input_tile)};
}

Tiles PropagateTileToOutputForCwiseOp(const HloInstruction& hlo,
                                      const Tile& input_tile,
                                      int64_t input_index) {
  const Shape& operand_shape = hlo.operand(input_index)->shape();
  if (operand_shape.IsArray() && operand_shape.dimensions().empty() &&
      hlo.shape().IsArray() && !hlo.shape().dimensions().empty()) {
    return {PropagateTileToOutputForBroadcastOpImpl(
        hlo.shape(), /*bcast_dims=*/{}, input_tile)};
  }
  return {input_tile};
}

absl::Status ConstrainOrVerifyConcatenateAlignment(
    TilingSpace& tiling_space, const HloConcatenateInstruction& concatenate,
    const Tile& output_tile) {
  int64_t num_operands = concatenate.operand_count();
  int64_t concat_dim = concatenate.concatenate_dimension();

  SymbolicExpr offset_expr = output_tile.dim_tiles()[concat_dim].offset;
  SymbolicExpr tile_size_expr = output_tile.dim_tiles()[concat_dim].size;

  // We evaluate the constant part of the offset (base_offset) by setting all
  // dimension variables to 0. Then we accumulate operand sizes to locate the
  // operand that contains the base_offset.
  //
  // The tile grid positions along the concatenate dimension are
  // `base_offset + k * tile_size` for all integer k. A tiling is only valid if
  // no tile straddles an operand boundary: every operand boundary must line up
  // with a tile boundary. Whether a given operand boundary lines up with a tile
  // boundary depends only on whether the distance from base_offset to that
  // boundary is a multiple of tile_size. This distance is measured from the
  // true base_offset and is computed the same way whether base_offset is
  // positive or negative, so all the checks below hold regardless of the sign
  // of base_offset. In particular, base_offset may be negative (e.g. inherited
  // from a pad's edge_padding_low above the concatenate): a negative
  // base_offset merely means the first tile(s) reach before the concatenated
  // tensor begins, and the same "distance is a multiple of tile_size" alignment
  // rule still decides whether the tiling is valid.
  //
  // We enforce (regardless of the sign of base_offset):
  // 1. The relative offset (offset_expr - base_offset) is divisible by the tile
  //    size. With base_offset being the true constant part, this simplifies to
  //    d[*] * tile_size and guarantees the tile grid steps by whole tiles.
  // 2. The remaining size in the located operand,
  //    `remaining_size = (accumulated_offset + current_op_size) - base_offset`,
  //    (i.e. the distance from base_offset to the end of that operand) is
  //    divisible by the tile size (unless it is the last operand), so that the
  //    end of this operand lines up with a tile boundary. Note this value is
  //    measured from the true base_offset and may exceed the operand size when
  //    base_offset is negative; that is intentional, since only whether it is a
  //    multiple of tile_size matters, independent of the sign of base_offset.
  // 3. All subsequent operand sizes are divisible by the tile size (unless
  //    they are the last operand).
  //
  // Illustration of the alignment checks:
  //
  //          accumulated_offset       |           |
  //          |        base_offset     |           |
  //          v        v               |           |
  // |--------|--------|---------------|-----------| .. --------|
  // |  Op 0  |      Op 1 (base_op)    |    Op 2   |     (last) |
  // |--------|------------------------|-----------| .. --------|
  //                   |<------------->|<--------->|
  //                     remaining_size  op_size(2)
  //
  // Tile:             |---|---|---|---|---|---|---|---|---|---|-xx|
  //                       |   |   |   |   |   |   |   |   |   |
  //                       |<->| tile_size                      masked tile

  mlir::MLIRContext* ctx = tiling_space.mlir_context();
  const int64_t num_dims = tiling_space.num_dimensions();
  llvm::DenseMap<SymbolicExpr, SymbolicExpr> zero_map;
  for (int64_t d = 0; d < num_dims; ++d) {
    zero_map[CreateDimExpr(d, ctx)] = CreateSymbolicConstant(0, ctx);
  }
  SymbolicExpr base_offset_expr = offset_expr.Replace(zero_map);
  std::optional<int64_t> base_offset_val =
      TryGetConstantValue(base_offset_expr);
  if (!base_offset_val.has_value()) {
    // TODO(b/592958831): Support symbolic concatenate constraints for `reverse`
    // (where `base_offset_expr` depends on tile size symbols `s_r`). Currently
    // we postpone validation until we have concrete tile sizes.
    if (tiling_space.IsSymbolic()) {
      VLOG(2) << "Skipping symbolic concatenate constraint for "
              << concatenate.ToString() << ": non-constant base offset "
              << base_offset_expr.ToString();
      return absl::OkStatus();
    }
    return absl::FailedPreconditionError(
        absl::StrCat("Tiling propagation rejected for ", concatenate.ToString(),
                     ": The base offset ", base_offset_expr.ToString(),
                     " is not a constant."));
  }

  // Keep the true (possibly negative) constant part. A negative base_offset is
  // valid, we pick operand 0 as "base operand" in this case.
  int64_t base_offset = *base_offset_val;
  int64_t base_operand_idx = 0;
  int64_t accumulated_offset = 0;
  while (base_operand_idx < num_operands) {
    int64_t op_size =
        concatenate.operand(base_operand_idx)->shape().dimensions(concat_dim);
    if (base_offset < accumulated_offset + op_size) {
      break;
    }
    accumulated_offset += op_size;
    ++base_operand_idx;
  }
  if (base_operand_idx >= num_operands) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Tiling propagation rejected for ", concatenate.ToString(),
        ": The base offset ", base_offset,
        " falls completely outside the total concatenate dimension size ",
        accumulated_offset));
  }

  int64_t current_op_size =
      concatenate.operand(base_operand_idx)->shape().dimensions(concat_dim);
  // Remaining size: distance from the (true, possibly negative) base_offset to
  // the boundary at the end of the located operand. Measured the same way for
  // any sign of base_offset; it may exceed current_op_size when base_offset is
  // negative, but only whether it is a multiple of tile_size matters.
  CHECK_GT(base_offset, std::numeric_limits<int64_t>::min() + current_op_size)
      << "Base offset " << base_offset
      << " is less than or equal to INT64_MIN + current_op_size and is not "
         "supported.";
  int64_t remaining_size = (accumulated_offset + current_op_size) - base_offset;

  if (tiling_space.IsSymbolic()) {
    // TODO(b/592958831): consider unifying the symbolic and concrete cases to
    // prevent a possible divergence.
    int64_t size_gcd = 0;
    if (base_offset < 0) {
      // If base offset is negative, the tile must be aligned to the operand 0
      // start, thus abs(base_offset) % tile_size == 0.
      size_gcd = std::gcd(size_gcd, -base_offset);
    }
    if (base_operand_idx < num_operands - 1) {
      // If we start not at the last operand the tile must be aligned to the
      // operand end.
      size_gcd = std::gcd(size_gcd, remaining_size);
    }
    for (int i = base_operand_idx + 1; i < num_operands - 1; ++i) {
      // All intermediate operands must be tile-aligned.
      int64_t op_size = concatenate.operand(i)->shape().dimensions(concat_dim);
      size_gcd = std::gcd(size_gcd, op_size);
    }
    if (size_gcd == 0) {
      return absl::OkStatus();
    }

    // TODO(b/593459888): Symbolic reduce-window emits an unrounded tile size
    // (without PowerOf2Ceil or size==1 stride handling), so this constraint can
    // reject valid tilings when reduce-window is below concatenate.
    std::optional<SymbolicExpr> remapped_tile_size =
        ConvertTileExprToTileSizeExpr(tile_size_expr, tiling_space);
    if (!remapped_tile_size.has_value()) {
      VLOG(2) << "Skipping symbolic concatenate constraint for "
              << concatenate.ToString() << ": tile size expression "
              << tile_size_expr.ToString()
              << " depends on non-tile-size variables.";
      return absl::OkStatus();
    }

    if (std::optional<int64_t> tile_size =
            TryGetConstantValue(*remapped_tile_size);
        tile_size.has_value() && *tile_size <= 0) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Tiling propagation rejected for ", concatenate.ToString(),
          ": The tile size ", *tile_size, " must be positive."));
    }

    SymbolicExpr mod_expr =
        CreateSymbolicConstant(size_gcd, ctx) % *remapped_tile_size;
    tiling_space.AddConstraint(
        ConstraintExpression({mod_expr, Interval{0, 0}}));
    return absl::OkStatus();
  }

  // Concrete tile sizes case.
  SymbolicExpr relative_offset =
      (offset_expr - CreateSymbolicConstant(base_offset, ctx)).Canonicalize();
  std::optional<int64_t> tile_size_val = TryGetConstantValue(tile_size_expr);
  if (!tile_size_val.has_value()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Tiling propagation rejected for ", concatenate.ToString(),
        ": The tile size ", tile_size_expr.ToString(), " is not a constant."));
  }
  int64_t tile_size = *tile_size_val;
  if (tile_size <= 0) {
    return absl::FailedPreconditionError(
        absl::StrCat("Tiling propagation rejected for ", concatenate.ToString(),
                     ": The tile size ", tile_size, " must be positive."));
  }

  // A negative base_offset means the anchor tile reaches before operand 0
  // begins. This is only emittable when operand 0's start lands on a tile
  // boundary, i.e. base_offset is a whole number of tiles below zero. In that
  // case the fully-out-of-range prefix consists of entire tiles, which the
  // emitter masks as whole tiles.
  if (base_offset < 0) {
    // The modulo op would give a non-positive value for a negative
    // base_offset, so we normalize it.
    int64_t offset_within_tile =
        ((base_offset % tile_size) + tile_size) % tile_size;
    if (offset_within_tile != 0) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Tiling propagation rejected for ", concatenate.ToString(),
          ": The negative base offset ", base_offset,
          " is not aligned to the tile size ", tile_size,
          " ; operand 0 would require an unsupported low-side (left) mask."));
    }
  }

  if (!relative_offset.IsMultipleOf(tile_size)) {
    return absl::FailedPreconditionError(absl::StrCat(
        "Tiling propagation rejected for ", concatenate.ToString(),
        ": The relative offset '", relative_offset.ToString(),
        "' must be a clean multiple of the tile size ", tile_size,
        " to prevent correctness bugs from tiles covering multiple concat "
        "operands."));
  }

  // Offset may decrease, e.g. reverse(concatenate()), so tiles step downward
  // from base_offset into earlier operands. Every internal operand boundary
  // below base_offset must lie on the tile grid anchored at base_offset.
  // Operand 0's start (0) is an outer boundary handled by left-masking,
  // symmetric to the last operand's right-masking.
  Interval relative_offset_range = ComputeExpressionRange(
      tiling_space, relative_offset, output_tile.constraints());
  if (relative_offset_range.IsFeasible() && relative_offset_range.lower < 0) {
    if (base_operand_idx > 0 &&
        (base_offset - accumulated_offset) % tile_size != 0) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Tiling propagation rejected for ", concatenate.ToString(),
          ": The offset ", base_offset - accumulated_offset,
          " within concatenate operand ", base_operand_idx,
          " is not divisible by the selected tile size ", tile_size, "."));
    }
    for (int i = 1; i < base_operand_idx; ++i) {
      int64_t op_size = concatenate.operand(i)->shape().dimensions(concat_dim);
      if (op_size % tile_size != 0) {
        return absl::FailedPreconditionError(absl::StrCat(
            "Tiling propagation rejected for ", concatenate.ToString(),
            ": The operand dimension size ", op_size,
            " in the concatenate dimension must be a multiple of the tile "
            "size ",
            tile_size));
      }
    }
  }

  if (base_operand_idx < num_operands - 1) {
    if (remaining_size % tile_size != 0) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Tiling propagation rejected for ", concatenate.ToString(),
          ": The remaining operand size ", remaining_size % tile_size,
          " (in concatenate operand ", base_operand_idx,
          ") is not divisible by the selected tile size ", tile_size, "."));
    }
  }

  for (int i = base_operand_idx + 1; i < num_operands - 1; ++i) {
    int64_t op_size = concatenate.operand(i)->shape().dimensions(concat_dim);
    if (op_size % tile_size != 0) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Tiling propagation rejected for ", concatenate.ToString(),
          ": The operand dimension size ", op_size,
          " in the concatenate dimension must be a multiple of the tile size ",
          tile_size));
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<Tiles> PropagateTileToInputForConcatenateOp(
    TilingSpace& tiling_space, const HloConcatenateInstruction& concatenate,
    const Tile& output_tile) {
  ABSL_RETURN_IF_ERROR(ConstrainOrVerifyConcatenateAlignment(
      tiling_space, concatenate, output_tile));
  int64_t num_operands = concatenate.operand_count();
  Tiles tiles;
  tiles.reserve(num_operands);
  // Only tiling of the concatenate dimension is affected.
  int64_t concat_dim = concatenate.concatenate_dimension();
  auto upper_bound = output_tile.upper_bounds()[concat_dim];
  int64_t offset = 0;
  for (const HloInstruction* operand : concatenate.operands()) {
    SmallVector<DimTile> dim_tiles(output_tile.dim_tiles());
    dim_tiles[concat_dim].offset = dim_tiles[concat_dim].offset - offset;
    CHECK_LT(concat_dim, operand->shape().dimensions().size());
    int64_t operand_dim_size = operand->shape().dimensions(concat_dim);
    dim_tiles[concat_dim].upper_bound =
        (upper_bound - offset).min(operand_dim_size).max(0);
    Tile op_tile = output_tile.CloneWithNewDims(std::move(dim_tiles));
    // Operand 0 can receive left-masked tiles starting at negative offsets
    // overlapping `[0, operand_dim_size)` (e.g. from a reverse below the
    // concatenate). All subsequent operand boundaries are tile-aligned, so
    // their active tiles always start at `offset >= 0`.
    int64_t min_offset = 0;
    if (offset == 0 && !tiling_space.IsSymbolic()) {
      Interval offset_range = ComputeExpressionRange(
          tiling_space, op_tile.dim_tiles()[concat_dim].offset,
          output_tile.constraints());
      if (offset_range.IsFeasible() && offset_range.lower < 0) {
        std::optional<int64_t> tile_size =
            TryGetConstantValue(op_tile.dim_tiles()[concat_dim].size);
        std::optional<int64_t> stride =
            TryGetConstantValue(op_tile.dim_tiles()[concat_dim].stride);
        if (tile_size.has_value() && *tile_size >= 1 && stride.has_value() &&
            *stride > 0) {
          min_offset = -(*tile_size - 1) * *stride;
        } else {
          min_offset = offset_range.lower;
        }
      }
    }
    // TODO(b/565301234): constraints should be added symmetrically
    // independent of direction of traverse: i.e.
    // PropagateTileToOutputForConcatenateOp should give us the same
    // constraints. Or maybe they should be added in a third place altogether.
    op_tile.AddConstraint(op_tile.dim_tiles()[concat_dim].offset,
                          Interval{min_offset, operand_dim_size - 1});
    tiles.push_back(op_tile);
    offset += operand_dim_size;
  }
  return tiles;
}

Tiles PropagateTileToOutputForConcatenateOp(
    const HloConcatenateInstruction& concatenate, const Tile& input_tile,
    int64_t input_index) {
  // Offsets and upper bounds need to be adjusted in the concatenate dimension
  // for the output.
  int64_t concat_dim = concatenate.concatenate_dimension();

  int64_t output_offset = 0;
  for (int i = 0; i < input_index; ++i) {
    CHECK_LT(concat_dim, concatenate.operand(i)->shape().dimensions().size());
    output_offset += concatenate.operand(i)->shape().dimensions(concat_dim);
  }

  SmallVector<DimTile> output_dim_tiles(input_tile.dim_tiles().begin(),
                                        input_tile.dim_tiles().end());

  output_dim_tiles[concat_dim].offset =
      output_offset + input_tile.dim_tiles()[concat_dim].offset;

  output_dim_tiles[concat_dim].upper_bound =
      input_tile.dim_tiles()[concat_dim].upper_bound + output_offset;

  return {input_tile.CloneWithNewDims(std::move(output_dim_tiles))};
}

template <typename T>
SmallVector<T> Concat(ArrayRef<T> c1, ArrayRef<T> c2) {
  SmallVector<T> result;
  result.append(c1.begin(), c1.end());
  result.append(c2.begin(), c2.end());
  return result;
}

Tile PropagateTileToInputForSliceImpl(ArrayRef<SymbolicExpr> slice_offsets,
                                      ArrayRef<int64_t> slice_strides,
                                      const Tile& output_tile) {
  int64_t num_dim_tiles = output_tile.num_dim_tiles();

  SmallVector<DimTile> dim_tiles;
  dim_tiles.reserve(num_dim_tiles);

  for (const auto& [dim, result_dim_tile] :
       llvm::enumerate(output_tile.dim_tiles())) {
    // To compute element r of the result we access input
    //   in = r * slice_strides[i] + slice_starts[i].
    // Replacing r with (t * strides[i] + offsets[i]) we get
    //   t * (strides[i] * slice_strides[i]) +
    //   (offsets[i] * slice_strides[i] + slice_starts[i]).
    DimTile dim_tile;
    dim_tile.offset =
        slice_offsets[dim] + result_dim_tile.offset * slice_strides[dim];
    dim_tile.stride = result_dim_tile.stride * slice_strides[dim];
    dim_tile.size = result_dim_tile.size;
    // Upper bound condition is `r < upper_bounds[i](t)`.
    // By replacing r with `(in - slice_offsets[i]) / slice_strides[i]` we get
    // in < upper_bounds[i](t) * slice_strides[i] + slice_offsets[i].
    dim_tile.upper_bound =
        result_dim_tile.upper_bound * slice_strides[dim] + slice_offsets[dim];
    dim_tiles.push_back(std::move(dim_tile));
  }
  return output_tile.CloneWithNewDims(std::move(dim_tiles));
}

Tiles PropagateTileToInputForSliceOp(const HloInstruction& slice,
                                     const Tile& output_tile) {
  SmallVector<SymbolicExpr, 3> slice_offset_exprs;
  slice_offset_exprs.reserve(slice.shape().dimensions().size());
  for (int64_t slice_offset : slice.slice_starts()) {
    slice_offset_exprs.push_back(
        CreateSymbolicConstant(slice_offset, output_tile.mlir_context()));
  }
  auto operand_tile = Tiles{PropagateTileToInputForSliceImpl(
      slice_offset_exprs, slice.slice_strides(), output_tile)};
  return {operand_tile};
}

std::optional<int64_t> GetInt64FromConstant(const HloInstruction& hlo) {
  if (hlo.IsConstant() && hlo.shape().dimensions().empty()) {
    return LiteralUtil::LiteralAsScalarInt64(
        Cast<HloConstantInstruction>(&hlo)->literal());
  }
  return std::nullopt;
}

SmallVector<SymbolicExpr, 3> GetDynamicIndexOffsetExprs(
    const TilingSpace& tiling_space, const HloDynamicIndexInstruction& hlo,
    const Tile& output_tile) {
  const int64_t first_index_operand_number = hlo.first_index_operand_number();
  MLIRContext* ctx = output_tile.mlir_context();
  int64_t num_dim_tiles = output_tile.num_dim_tiles();

  SmallVector<SymbolicExpr, 3> slice_offset_exprs;
  slice_offset_exprs.reserve(num_dim_tiles);
  for (int64_t dim = 0; dim < num_dim_tiles; ++dim) {
    int64_t operand_id = dim + first_index_operand_number;
    const HloInstruction* slice_offset = hlo.operand(operand_id);
    CHECK(slice_offset->shape().dimensions().empty())
        << "b/118437727: Old form, not supported.";

    std::optional<const TilingSpace::RTVarInfo*> rt_var_info_or =
        tiling_space.GetRTVarInfo(hlo, operand_id);
    CHECK(rt_var_info_or.has_value())
        << "Runtime variable not found for " << hlo.ToString() << " operand "
        << operand_id;
    const TilingSpace::RTVarInfo& rt_var_info = *rt_var_info_or.value();
    if (std::optional<int64_t> offset_const =
            GetInt64FromConstant(*slice_offset);
        offset_const.has_value()) {
      int64_t clamped_offset = std::clamp(
          *offset_const, rt_var_info.bounds.lower, rt_var_info.bounds.upper);
      slice_offset_exprs.push_back(CreateSymbolicConstant(clamped_offset, ctx));
      continue;
    }
    slice_offset_exprs.push_back(CreateSymbolExpr(
        output_tile.tiling_space().num_dimensions() + rt_var_info.id,
        output_tile.tiling_space().num_dimensions(), ctx));
  }
  return slice_offset_exprs;
}

Tiles PropagateTileToInputForDynamicSliceOp(
    const TilingSpace& tiling_space,
    const HloDynamicSliceInstruction& dynamic_slice, const Tile& output_tile) {
  int64_t num_dim_tiles = output_tile.num_dim_tiles();
  SmallVector<SymbolicExpr, 3> slice_offset_exprs =
      GetDynamicIndexOffsetExprs(tiling_space, dynamic_slice, output_tile);

  Tiles operand_tiles{PropagateTileToInputForSliceImpl(
      slice_offset_exprs, SmallVector<int64_t>(num_dim_tiles, 1), output_tile)};
  Tile scalar_tensor_tile{output_tile.tiling_space(), {}, {}, {}, {}};
  for (int i = 0; i < num_dim_tiles; ++i) {
    operand_tiles.push_back(scalar_tensor_tile);
  }
  return operand_tiles;
}

Tiles PropagateTileToInputForDynamicUpdateSliceOp(
    const TilingSpace& tiling_space,
    const HloDynamicUpdateSliceInstruction& dus, const Tile& output_tile) {
  MLIRContext* ctx = output_tile.mlir_context();
  const Shape& input_shape = dus.operand(0)->shape();
  const Shape& update_shape = dus.update()->shape();
  SmallVector<SymbolicExpr, 3> slice_offset_exprs =
      GetDynamicIndexOffsetExprs(tiling_space, dus, output_tile);

  SmallVector<DimTile> update_dim_tiles;
  update_dim_tiles.reserve(output_tile.num_dim_tiles());
  for (auto [result_dim_tile, base_dim, update_dim, slice_offset] :
       llvm::zip(output_tile.dim_tiles(), input_shape.dimensions(),
                 update_shape.dimensions(), slice_offset_exprs)) {
    // Since slice_offset is clamped to [0, base_dim - update_dim],
    // base_dim - slice_offset >= update_dim always holds.
    std::optional<int64_t> result_ub =
        TryGetConstantValue(result_dim_tile.upper_bound);
    SymbolicExpr upper_bound =
        (result_ub.has_value() && *result_ub >= base_dim)
            ? CreateSymbolicConstant(update_dim, ctx)
            : (result_dim_tile.upper_bound - slice_offset)
                  .min(update_dim)
                  .max(0);
    update_dim_tiles.push_back(DimTile{
        /*offset=*/result_dim_tile.offset - slice_offset,
        /*size=*/result_dim_tile.size,
        /*stride=*/result_dim_tile.stride,
        /*upper_bound=*/upper_bound,
    });
  }

  Tiles operand_tiles;
  operand_tiles.reserve(dus.operand_count());
  operand_tiles.push_back(output_tile);
  operand_tiles.push_back(
      output_tile.CloneWithNewDims(std::move(update_dim_tiles)));
  operand_tiles.resize(dus.operand_count(),
                       Tile{output_tile.tiling_space(), {}, {}, {}, {}});
  return operand_tiles;
}

// Propagates `output_tile` to the operands of `gather(operand, start_indices)`.
//
// How tiling works for `gather`:
//   - `Tile` and `xtile.extract` represent a single contiguous block load with
//     one scalar offset per `operand` dimension (not a vector of pointers).
//     Therefore, every batch dimension in `output_tile` must have tile size 1,
//     so that each output tile loads from a single slice of `operand`. Since a
//     size-1 tile selects a single index (`offset`), its stride does not affect
//     which slice is read and is normalized to 1.
//   - We also require `start_index_map` to have size 1 (only one `operand`
//     dimension has a dynamic start offset, so the coordinate vector along
//     `index_vector_dim` has length 1) and no batching dims.
//   - Under these conditions, each output tile maps to:
//     1. `start_indices` (`operand(1)`): size-1 tiles on all batch dimensions
//        and on `index_vector_dim`. This narrows `start_indices` to a
//        1-element tile whose scalar value defines runtime variable `rt_0`.
//     2. `operand` (`operand(0)`): size-1 tiles on `collapsed_slice_dims` and
//        the `offset_dims` tiles from `output_tile` on all other dimensions,
//        with the single indexed dimension's offset and upper bound shifted by
//        `rt_0`.
absl::StatusOr<Tiles> PropagateTileToInputForGatherOp(
    const TilingSpace& tiling_space, const HloGatherInstruction& gather,
    const Tile& output_tile) {
  const GatherDimensionNumbers& dnums = gather.gather_dimension_numbers();
  // Multi-indexed gather (`start_index_map_size() > 1`) requires significant
  // cross-layer work (`TilingSpace` keys runtime variables by `(hlo,
  // operand_id)`, `TiledHloComputation` binds one tensor per runtime variable,
  // and `XTile` only allows rank-0 `tensor.extract` without `stablehlo.slice`).
  // TODO(b/576975649) Supporting `operand_batching_dims` /
  // `start_indices_batching_dims` would be a follow-up in `ProcessGather` and
  // below (forwarding the size-1 batch tiles to `operand` as well).
  if (dnums.start_index_map_size() != 1 ||
      !dnums.operand_batching_dims().empty() ||
      !dnums.start_indices_batching_dims().empty()) {
    return absl::UnimplementedError(absl::StrCat(
        "Unsupported gather dimension numbers in ", gather.ToString()));
  }
  const Shape& indices_shape = gather.operand(1)->shape();
  // Sub-byte element types cannot be extracted at dynamic offsets, and unsigned
  // index types fail MLIR verification in `EmitClampedRTVar` before
  // `LegalizeUnsignedIntegersAsSignlessPass`.
  if (primitive_util::IsSubByteNonPredType(gather.shape().element_type()) ||
      !primitive_util::IsSignedIntegralType(indices_shape.element_type()) ||
      primitive_util::IsSubByteNonPredType(indices_shape.element_type())) {
    return absl::UnimplementedError(absl::StrCat(
        "Sub-byte types and unsigned index types are not supported for gather "
        "in ",
        gather.ToString()));
  }

  // `ValidateGatherDimensionNumbers` enforces strictly ascending `offset_dims`.
  CHECK(absl::c_is_sorted(dnums.offset_dims()));
  MLIRContext* ctx = output_tile.mlir_context();
  SmallVector<DimTile> batch_dim_tiles;
  int64_t next_offset_dim_idx = 0;
  for (int64_t out_dim = 0; out_dim < output_tile.num_dim_tiles(); ++out_dim) {
    if (next_offset_dim_idx < dnums.offset_dims_size() &&
        dnums.offset_dims(next_offset_dim_idx) == out_dim) {
      ++next_offset_dim_idx;
      continue;
    }
    DimTile batch_tile = output_tile.dim_tiles()[out_dim];
    batch_tile.Simplify(tiling_space, output_tile.constraints());
    if (!tiling_space.IsSymbolic() && !IsConstantValue(batch_tile.size, 1)) {
      return absl::UnimplementedError(absl::StrCat(
          "Gather batch dimension ", out_dim,
          " must have tile size 1, got size=", batch_tile.size.ToString()));
    }
    batch_dim_tiles.push_back(std::move(batch_tile));
  }
  SmallVector<DimTile> indices_dim_tiles;
  indices_dim_tiles.reserve(indices_shape.dimensions().size());
  int64_t batch_idx = 0;
  for (int64_t i = 0; i < indices_shape.dimensions().size(); ++i) {
    if (i == dnums.index_vector_dim()) {
      indices_dim_tiles.push_back(GetFullDimTile(1, ctx));
    } else {
      indices_dim_tiles.push_back(batch_dim_tiles[batch_idx++]);
    }
  }
  Tile indices_tile =
      output_tile.CloneWithNewDims(std::move(indices_dim_tiles));

  std::optional<const TilingSpace::RTVarInfo*> rt_var_info =
      tiling_space.GetRTVarInfo(gather, /*operand_id=*/1);
  if (!rt_var_info.has_value()) {
    return absl::InternalError(absl::StrCat(
        "Runtime variable not found for gather ", gather.ToString()));
  }
  SymbolicExpr rt_offset =
      CreateSymbolExpr(tiling_space.num_dimensions() + (*rt_var_info)->id,
                       tiling_space.num_dimensions(), ctx);

  const Shape& operand_shape = gather.operand(0)->shape();
  int64_t indexed_dim = dnums.start_index_map(0);
  SmallVector<DimTile> operand_dim_tiles;
  operand_dim_tiles.reserve(operand_shape.dimensions().size());
  int64_t offset_dim_idx = 0;
  int64_t collapsed_dim_idx = 0;
  for (int64_t op_dim = 0; op_dim < operand_shape.dimensions().size();
       ++op_dim) {
    DimTile dim_tile;
    if (collapsed_dim_idx < dnums.collapsed_slice_dims_size() &&
        dnums.collapsed_slice_dims(collapsed_dim_idx) == op_dim) {
      ++collapsed_dim_idx;
      dim_tile = GetFullDimTile(1, ctx);
    } else {
      dim_tile = output_tile.dim_tiles()[dnums.offset_dims(offset_dim_idx++)];
    }
    if (op_dim == indexed_dim) {
      dim_tile.offset = rt_offset + dim_tile.offset;
      dim_tile.upper_bound = dim_tile.upper_bound + rt_offset;
    }
    operand_dim_tiles.push_back(std::move(dim_tile));
  }
  Tile operand_tile =
      output_tile.CloneWithNewDims(std::move(operand_dim_tiles));
  return Tiles{std::move(operand_tile), std::move(indices_tile)};
}

absl::StatusOr<Tiles> PropagateTileToInputForPadOp(const HloPadInstruction& pad,
                                                   const Tile& output_tile) {
  MLIRContext* ctx = output_tile.mlir_context();
  const PaddingConfig& padding_config = pad.padding_config();

  // For each dimension, the low padding is subtracted from the offsets.
  SmallVector<DimTile> dim_tiles;
  dim_tiles.reserve(output_tile.num_dim_tiles());
  for (const auto [result_dim_tile, padding_dim, operand_dim] :
       llvm::zip(output_tile.dim_tiles(), padding_config.dimensions(),
                 pad.operand(0)->shape().dimensions())) {
    if (padding_dim.interior_padding() != 0) {
      return absl::UnimplementedError(
          "Can't propagate tile to input of pad op with interior padding.");
    }
    dim_tiles.push_back(
        DimTile{result_dim_tile.offset - padding_dim.edge_padding_low(),
                result_dim_tile.size, result_dim_tile.stride,
                CreateSymbolicConstant(operand_dim, ctx)});
  }
  Tile operand_tile = output_tile.CloneWithNewDims(std::move(dim_tiles));

  // Pad also has a padding value, but it is a scalar, therefore we only need
  // to propagate the inputs.
  Tile padding_value_tile{output_tile.tiling_space(), {}, {}, {}, {}};

  return Tiles{operand_tile, padding_value_tile};
}

Tile PropagateTileThroughTransposeOp(const Tile& tile,
                                     absl::Span<const int64_t> permutation) {
  SmallVector<DimTile> dim_tiles(tile.num_dim_tiles());
  for (const auto [dim, permutated_dim] : llvm::enumerate(permutation)) {
    dim_tiles[permutated_dim] = tile.dim_tiles()[dim];
  }
  return tile.CloneWithNewDims(std::move(dim_tiles));
}

Tiles PropagateTileToInputForTransposeOp(const HloInstruction& transpose,
                                         const Tile& output_tile) {
  auto operand_tile =
      PropagateTileThroughTransposeOp(output_tile, transpose.dimensions());
  return {operand_tile};
}

Tiles PropagateTileToOutputForTransposeOp(const HloInstruction& transpose,
                                          const Tile& input_tile) {
  auto output_tile = PropagateTileThroughTransposeOp(
      input_tile, InversePermutation(transpose.dimensions()));
  return {output_tile};
}

Tiles PropagateTileThroughReverseOp(const HloReverseInstruction& reverse,
                                    const Tile& tile) {
  MLIRContext* ctx = tile.mlir_context();
  SmallVector<DimTile> dim_tiles(tile.dim_tiles().begin(),
                                 tile.dim_tiles().end());
  for (int64_t dim : reverse.dimensions()) {
    int64_t dim_size = reverse.shape().dimensions(dim);
    DimTile& dim_tile = dim_tiles[dim];
    // To get the new offset, we need to subtract the "end" of the tile from the
    // dimension size.
    SymbolicExpr dim_size_sym = CreateSymbolicConstant(dim_size, ctx);
    dim_tile.offset =
        (dim_size_sym - 1 -
         (dim_tile.offset + (dim_tile.size - 1) * dim_tile.stride))
            .Canonicalize();
    dim_tile.upper_bound = dim_size_sym;
  }
  return {tile.CloneWithNewDims(std::move(dim_tiles))};
}

Tiles PropagateTileToInputForDotOp(const TilingSpace& tiling_space,
                                   const HloInstruction& hlo,
                                   const Tile& output_tile) {
  MLIRContext* ctx = output_tile.mlir_context();
  const DotDimensionNumbers& dim_numbers = hlo.dot_dimension_numbers();
  absl::Span<const int64_t> lhs_contracting_dims(
      dim_numbers.lhs_contracting_dimensions());
  absl::Span<const int64_t> rhs_contracting_dims =
      dim_numbers.rhs_contracting_dimensions();

  absl::Span<const int64_t> lhs_batch_dims = dim_numbers.lhs_batch_dimensions();
  absl::Span<const int64_t> rhs_batch_dims = dim_numbers.rhs_batch_dimensions();

  const Shape& lhs_shape = hlo.operand(0)->shape();
  const int64_t lhs_rank = lhs_shape.dimensions().size();
  SmallVector<DimTile> lhs_dim_tiles(lhs_rank);

  const Shape& rhs_shape = hlo.operand(1)->shape();
  const int64_t rhs_rank = rhs_shape.dimensions().size();
  SmallVector<DimTile> rhs_dim_tiles(rhs_rank);

  // According to the StableHLO specification, the dimensions of the output
  // shape are ordered as follows:
  //   lhs_batch_dims | lhs_non_contracting_dims | rhs_non_contracting_dims

  // Populate lhs and rhs batch dimensions.
  for (auto [output_dim_id, batch_dims] :
       llvm::enumerate(llvm::zip(lhs_batch_dims, rhs_batch_dims))) {
    auto [lhs_batch_dim, rhs_batch_dim] = batch_dims;
    rhs_dim_tiles[rhs_batch_dim] = lhs_dim_tiles[lhs_batch_dim] =
        output_tile.dim_tiles()[output_dim_id];
  }

  // lhs_non_contracting_dims
  int64_t output_dim_id = lhs_batch_dims.size();
  auto lhs_non_contracting_dims =
      GetNonContractingDims(lhs_shape, lhs_batch_dims, lhs_contracting_dims);
  CHECK_OK(lhs_non_contracting_dims);
  for (int64_t lhs_non_contracting_dim : lhs_non_contracting_dims.value()) {
    lhs_dim_tiles[lhs_non_contracting_dim] =
        output_tile.dim_tiles()[output_dim_id];
    ++output_dim_id;
  }

  // rhs_non_contracting_dims
  auto rhs_non_contracting_dims =
      GetNonContractingDims(rhs_shape, rhs_batch_dims, rhs_contracting_dims);
  CHECK_OK(rhs_non_contracting_dims);
  for (int64_t rhs_non_contracting_dim : rhs_non_contracting_dims.value()) {
    rhs_dim_tiles[rhs_non_contracting_dim] =
        output_tile.dim_tiles()[output_dim_id];
    ++output_dim_id;
  }

  // lhs and rhs contracting dims
  for (auto [contracting_dim_id, contracting_dims] :
       llvm::enumerate(llvm::zip(lhs_contracting_dims, rhs_contracting_dims))) {
    auto [lhs_contracting_dim, rhs_contracting_dim] = contracting_dims;
    const TilingSpace::DimensionInfo& contracting_dim_info =
        tiling_space.GetDimensionInfo(hlo, output_dim_id++);
    CHECK(contracting_dim_info.type ==
          TilingSpace::DimensionSemantics::kSequential)
        << "Expected a sequential dimension info for contracting dimension "
        << lhs_contracting_dim << " in dot (like) op " << hlo.ToString();
    lhs_dim_tiles[lhs_contracting_dim] = rhs_dim_tiles[rhs_contracting_dim] =
        GetDimTile(contracting_dim_info, tiling_space.num_dimensions(), ctx);
  }
  return {output_tile.CloneWithNewDims(std::move(lhs_dim_tiles)),
          output_tile.CloneWithNewDims(std::move(rhs_dim_tiles))};
}

// Helper function for PropagateTileToInputForScaledDotOp to compute the
// scale tile from the operand tile.
Tile ComputeTileForScale(const Shape& scale_shape, const Shape& operand_shape,
                         const Tile& operand_tile, MLIRContext* ctx) {
  SmallVector<DimTile> scale_dim_tiles;
  scale_dim_tiles.reserve(scale_shape.dimensions().size());
  for (auto [dim, operand_dim_tile] :
       llvm::enumerate(operand_tile.dim_tiles())) {
    CHECK_LT(dim, scale_shape.dimensions().size());
    const int64_t scale_dim_size = scale_shape.dimensions(dim);
    CHECK_LT(dim, operand_shape.dimensions().size());
    const int64_t operand_dim_size = operand_shape.dimensions(dim);
    if (scale_dim_size == operand_dim_size) {
      scale_dim_tiles.push_back(operand_dim_tile);
      continue;
    }

    const int64_t block_size = operand_dim_size / scale_dim_size;
    CHECK_GT(block_size, 1);
    auto max_index = (operand_dim_tile.offset +
                      (operand_dim_tile.size - 1) * operand_dim_tile.stride)
                         .floorDiv(block_size);
    auto min_index = operand_dim_tile.offset.floorDiv(block_size);
    scale_dim_tiles.push_back(
        DimTile{operand_dim_tile.offset.floorDiv(block_size),
                max_index - min_index + 1, CreateSymbolicConstant(1, ctx),
                operand_dim_tile.upper_bound.floorDiv(block_size)});
  }
  return operand_tile.CloneWithNewDims(std::move(scale_dim_tiles));
}

Tiles PropagateTileToInputForScaledDotOp(const TilingSpace& tiling_space,
                                         const HloInstruction& hlo,
                                         const Tile& output_tile) {
  Tiles operand_tiles =
      PropagateTileToInputForDotOp(tiling_space, hlo, output_tile);

  auto lhs_scale_tile =
      ComputeTileForScale(hlo.operand(2)->shape(), hlo.operand(0)->shape(),
                          operand_tiles[0], output_tile.mlir_context());
  auto rhs_scale_tile =
      ComputeTileForScale(hlo.operand(3)->shape(), hlo.operand(1)->shape(),
                          operand_tiles[1], output_tile.mlir_context());

  return {std::move(operand_tiles[0]), std::move(operand_tiles[1]),
          std::move(lhs_scale_tile), std::move(rhs_scale_tile)};
}

// Propagate tile to inputs for a kRaggedDot instruction.
//
// Returns three operand tiles: [lhs_tile, rhs_tile, group_sizes_tile].
//
// kRaggedNonContracting (G is kSequential):
//   LHS (M_total, K), RHS (G, K, N), group_sizes (G,) → output (M_total, N)
//   LHS M tile: offset = d[m]*BLOCK_M (within-group); upper_bound = gs_sym.
//   The emitter adds last_m (loop-carried iter_arg) to the M pointer offset.
//   LHS K tile: sequential dim tile.
//   RHS G tile: sequential dim tile (one group per G-loop iteration).
//   RHS K tile: sequential dim tile (same as LHS K tile).
//   RHS N tile: directly from output N dim.
//   group_sizes tile: scalar slice at G-loop index.
//
// kRaggedContracting (G is kParallel):
//   LHS (M_total, K), RHS (K, N), group_sizes (G,) → output (G, K, N)
//   LHS/RHS M tile: absolute offset = sm_sym + d[m]*BLOCK_M;
//                   upper_bound = sm_sym + gs_sym.
//   LHS K tile, RHS N tile: directly from output K / N dims.
//   group_sizes tile: scalar slice at output G dim.
absl::StatusOr<Tiles> PropagateTileToInputForRaggedDotOp(
    const TilingSpace& tiling_space, const HloInstruction& hlo,
    const Tile& output_tile) {
  const auto* ragged_dot = Cast<HloRaggedDotInstruction>(&hlo);
  const RaggedDotDimensionNumbers& ragged_dims =
      ragged_dot->ragged_dot_dimension_numbers();
  const DotDimensionNumbers& dot_dims = ragged_dims.dot_dimension_numbers();

  MLIRContext* ctx = output_tile.mlir_context();
  const int64_t num_dims = tiling_space.num_dimensions();

  absl::Span<const int64_t> lhs_contracting_dims(
      dot_dims.lhs_contracting_dimensions());
  absl::Span<const int64_t> rhs_contracting_dims(
      dot_dims.rhs_contracting_dimensions());
  absl::Span<const int64_t> lhs_batch_dims(dot_dims.lhs_batch_dimensions());
  absl::Span<const int64_t> rhs_batch_dims(dot_dims.rhs_batch_dimensions());

  const int64_t lhs_ragged_dim = ragged_dims.lhs_ragged_dimensions(0);
  const bool is_contracting =
      absl::c_count(lhs_contracting_dims, lhs_ragged_dim) > 0;
  const bool is_batch = absl::c_count(lhs_batch_dims, lhs_ragged_dim) > 0;

  const Shape& lhs_shape = hlo.operand(0)->shape();
  const Shape& rhs_shape = hlo.operand(1)->shape();
  const int64_t lhs_rank = lhs_shape.dimensions().size();
  const int64_t rhs_rank = rhs_shape.dimensions().size();
  const int64_t output_rank = hlo.shape().dimensions().size();

  if (is_batch) {
    // kRaggedBatch: regular batched GEMM tiling.
    // LHS [B_total, M, K]: B from output batch dims, M from non-contracting,
    //                       K from sequential dim.
    // RHS [B_total, K, N]: same B batch, K sequential, N non-contracting.
    // gs  [G]: trivial tile (group_sizes not used in computation).

    // K sequential dim tile(s).
    SmallVector<DimTile, 1> k_tiles;
    k_tiles.reserve(lhs_contracting_dims.size());
    for (auto [index, _] : llvm::enumerate(lhs_contracting_dims)) {
      k_tiles.push_back(
          GetDimTile(tiling_space.GetDimensionInfo(hlo, output_rank + index),
                     num_dims, ctx));
    }

    // Output dim ordering for kRaggedBatch: [B_total, M, N]
    auto lhs_nc =
        GetNonContractingDims(lhs_shape, lhs_batch_dims, lhs_contracting_dims);
    CHECK_OK(lhs_nc);
    auto rhs_nc =
        GetNonContractingDims(rhs_shape, rhs_batch_dims, rhs_contracting_dims);
    CHECK_OK(rhs_nc);

    const int64_t num_batch = lhs_batch_dims.size();
    const int64_t out_m_start = num_batch;
    const int64_t out_n_start = out_m_start + lhs_nc.value().size();

    // Build LHS tile.
    SmallVector<DimTile> lhs_dim_tiles(lhs_rank);
    for (auto [i, b] : llvm::enumerate(lhs_batch_dims)) {
      lhs_dim_tiles[b] = output_tile.dim_tiles()[i];
    }
    for (auto [i, m] : llvm::enumerate(lhs_nc.value())) {
      lhs_dim_tiles[m] = output_tile.dim_tiles()[out_m_start + i];
    }
    for (auto [lhs_k, k_tile] : llvm::zip(lhs_contracting_dims, k_tiles)) {
      lhs_dim_tiles[lhs_k] = k_tile;
    }

    // Build RHS tile.
    SmallVector<DimTile> rhs_dim_tiles(rhs_rank);
    for (auto [i, b] : llvm::enumerate(rhs_batch_dims)) {
      rhs_dim_tiles[b] = output_tile.dim_tiles()[i];
    }
    for (auto [rhs_k, k_tile] : llvm::zip(rhs_contracting_dims, k_tiles)) {
      rhs_dim_tiles[rhs_k] = k_tile;
    }
    for (auto [i, n] : llvm::enumerate(rhs_nc.value())) {
      rhs_dim_tiles[n] = output_tile.dim_tiles()[out_n_start + i];
    }

    // gs tile.
    const int64_t G = hlo.operand(2)->shape().dimensions(0);
    SmallVector<DimTile> gs_dim_tiles = {GetFullDimTile(G, ctx)};

    return Tiles{output_tile.CloneWithNewDims(std::move(lhs_dim_tiles)),
                 output_tile.CloneWithNewDims(std::move(rhs_dim_tiles)),
                 output_tile.CloneWithNewDims(std::move(gs_dim_tiles))};
  }

  // group_size[g] RTVar — always registered at operand_id=2.
  auto gs_rtvar_or = tiling_space.GetRTVarInfo(hlo, 2);
  CHECK(gs_rtvar_or.has_value())
      << "Missing group_size RTVar for " << hlo.ToString();
  SymbolicExpr gs_sym =
      CreateSymbolExpr(num_dims + (*gs_rtvar_or)->id, num_dims, ctx);

  if (!is_contracting) {
    // ---- kRaggedNonContracting ----
    // Output: (batch..., M_total, N).
    // Sequential dims registered by ProcessRaggedDot:
    //   dim_position = output_rank + 0  → G (outer group loop)
    //   dim_position = output_rank + 1  → K (inner contraction)
    const TilingSpace::DimensionInfo& g_dim_info =
        tiling_space.GetDimensionInfo(hlo, output_rank);
    DimTile g_tile = GetDimTile(g_dim_info, num_dims, ctx);

    // Build per-contracting-dim K tiles.
    SmallVector<DimTile, 1> k_tiles;
    k_tiles.reserve(lhs_contracting_dims.size());
    for (auto [index, _] : llvm::enumerate(lhs_contracting_dims)) {
      k_tiles.push_back(GetDimTile(
          tiling_space.GetDimensionInfo(hlo, output_rank + 1 + index), num_dims,
          ctx));
    }

    // Compute non-contracting dims of LHS (M) and RHS (N).
    auto lhs_nc =
        GetNonContractingDims(lhs_shape, lhs_batch_dims, lhs_contracting_dims);
    CHECK_OK(lhs_nc);
    // For RHS non-contracting dims, treat the group dim as a batch dim.
    std::vector<int64_t> rhs_batch_group_dims(rhs_batch_dims.begin(),
                                              rhs_batch_dims.end());
    for (int64_t d : ragged_dims.rhs_group_dimensions()) {
      rhs_batch_group_dims.push_back(d);
    }
    auto rhs_nc = GetNonContractingDims(
        rhs_shape, absl::MakeSpan(rhs_batch_group_dims), rhs_contracting_dims);
    CHECK_OK(rhs_nc);

    // Build LHS tile.
    SmallVector<DimTile> lhs_dim_tiles(lhs_rank);
    // Batch dims → pass through from output.
    for (auto [i, lhs_b] : llvm::enumerate(lhs_batch_dims)) {
      lhs_dim_tiles[lhs_b] = output_tile.dim_tiles()[i];
    }
    // LHS non-contracting (M) → within-group offset; emitter adds last_m.
    int64_t out_m_id = lhs_batch_dims.size();
    for (int64_t lhs_m : lhs_nc.value()) {
      const DimTile& m_out = output_tile.dim_tiles()[out_m_id++];
      lhs_dim_tiles[lhs_m] = DimTile{
          m_out.offset,  // d[m]*BLOCK_M — within-group (emitter adds last_m)
          m_out.size,    // BLOCK_M
          m_out.stride,  // 1
          gs_sym         // runtime mask: offs_m < group_size_g
      };
    }
    // LHS contracting (K).
    for (auto [lhs_k, k_tile] : llvm::zip(lhs_contracting_dims, k_tiles)) {
      lhs_dim_tiles[lhs_k] = k_tile;
    }

    // Build RHS tile.
    SmallVector<DimTile> rhs_dim_tiles(rhs_rank);
    // Batch dims → pass through from output.
    for (auto [i, rhs_b] : llvm::enumerate(rhs_batch_dims)) {
      rhs_dim_tiles[rhs_b] = output_tile.dim_tiles()[i];
    }
    // Group dim in RHS → G sequential tile (one group per iteration).
    for (int64_t g_rhs : ragged_dims.rhs_group_dimensions()) {
      rhs_dim_tiles[g_rhs] = g_tile;
    }
    // RHS non-contracting (N) → output N dims.
    int64_t out_n_id = out_m_id;  // continues after M dims
    for (int64_t rhs_n : rhs_nc.value()) {
      rhs_dim_tiles[rhs_n] = output_tile.dim_tiles()[out_n_id++];
    }
    // RHS contracting (K).
    for (auto [rhs_k, k_tile] : llvm::zip(rhs_contracting_dims, k_tiles)) {
      rhs_dim_tiles[rhs_k] = k_tile;
    }

    // group_sizes tile: one element per G-loop iteration.
    // For non-batched gs [G]: tile is [g_tile] (1D).
    // For batched gs [B, G]: tile is [batch_tiles..., g_tile] (2D+).
    SmallVector<DimTile> gs_dim_tiles;
    for (int64_t i = 0; i < static_cast<int64_t>(lhs_batch_dims.size()); ++i) {
      gs_dim_tiles.push_back(output_tile.dim_tiles()[i]);
    }
    gs_dim_tiles.push_back(g_tile);

    return Tiles{output_tile.CloneWithNewDims(std::move(lhs_dim_tiles)),
                 output_tile.CloneWithNewDims(std::move(rhs_dim_tiles)),
                 output_tile.CloneWithNewDims(std::move(gs_dim_tiles))};
  }

  // ---- kRaggedContracting ----
  // Output: (G, batch..., K, N).  G is output dim 0.
  // Sequential dim registered by ProcessRaggedDot:
  //   dim_position = output_rank + 0  → M (ragged contracting)
  // RTVars: group_size (op_id=2), start_m (op_id=-1).

  const TilingSpace::DimensionInfo& m_dim_info =
      tiling_space.GetDimensionInfo(hlo, output_rank);
  DimTile m_rel_tile = GetDimTile(m_dim_info, num_dims, ctx);
  // Relative M tile: offset is just d[m]*BLOCK_M (relative within the group).
  // The emitter adds start_m to the buffer address manually when calling
  // ExtractTileOp, since start_m is a synthetic prefix-sum RTVar (op_id=-1)
  // that has no backing tiled HLO instruction and cannot be resolved by
  // EvaluateTilingParameters via rt_symbol_to_tiled_hlo.
  // The upper_bound uses gs_sym (group_size, op_id=2) which IS a real
  // operand.
  DimTile m_tile = DimTile{
      m_rel_tile.offset,  // d[m]*BLOCK_M (relative, no sm_sym)
      m_rel_tile.size,    // BLOCK_M
      m_rel_tile.stride,  // 1
      gs_sym              // group_size (relative mask, no sm_sym)
  };

  // Compute non-contracting dims of LHS (K) and RHS (N).
  auto lhs_nc =
      GetNonContractingDims(lhs_shape, lhs_batch_dims, lhs_contracting_dims);
  CHECK_OK(lhs_nc);
  auto rhs_nc =
      GetNonContractingDims(rhs_shape, rhs_batch_dims, rhs_contracting_dims);
  CHECK_OK(rhs_nc);

  // Output dim ordering for kRaggedContracting:
  //   [G, batch..., lhs_nc(K)..., rhs_nc(N)...]
  // output_tile.dim_tiles()[0]                   = G
  // output_tile.dim_tiles()[1..1+num_batch-1]    = batch
  // output_tile.dim_tiles()[1+num_batch..]       = K (lhs nc)
  // output_tile.dim_tiles()[1+num_batch+num_lnc..] = N (rhs nc)
  const int64_t num_batch = lhs_batch_dims.size();
  const int64_t out_k_start = 1 + num_batch;
  const int64_t out_n_start = out_k_start + lhs_nc.value().size();

  // Build LHS tile.
  SmallVector<DimTile> lhs_dim_tiles(lhs_rank);
  for (auto [i, lhs_b] : llvm::enumerate(lhs_batch_dims)) {
    lhs_dim_tiles[lhs_b] = output_tile.dim_tiles()[1 + i];
  }
  for (auto [i, lhs_k] : llvm::enumerate(lhs_nc.value())) {
    lhs_dim_tiles[lhs_k] = output_tile.dim_tiles()[out_k_start + i];
  }
  for (int64_t lhs_c : lhs_contracting_dims) {
    lhs_dim_tiles[lhs_c] = m_tile;
  }

  // Build RHS tile.
  SmallVector<DimTile> rhs_dim_tiles(rhs_rank);
  for (auto [i, rhs_b] : llvm::enumerate(rhs_batch_dims)) {
    rhs_dim_tiles[rhs_b] = output_tile.dim_tiles()[1 + i];
  }
  for (auto [i, rhs_n] : llvm::enumerate(rhs_nc.value())) {
    rhs_dim_tiles[rhs_n] = output_tile.dim_tiles()[out_n_start + i];
  }
  for (int64_t rhs_c : rhs_contracting_dims) {
    rhs_dim_tiles[rhs_c] = m_tile;
  }

  // group_sizes tile: scalar slice at output G dim [0].
  SmallVector<DimTile> gs_dim_tiles = {output_tile.dim_tiles()[0]};

  return Tiles{output_tile.CloneWithNewDims(std::move(lhs_dim_tiles)),
               output_tile.CloneWithNewDims(std::move(rhs_dim_tiles)),
               output_tile.CloneWithNewDims(std::move(gs_dim_tiles))};
}

Tiles PropagateTileToInputForReduceOp(const TilingSpace& tiling_space,
                                      const HloReduceInstruction& reduce,
                                      const Tile& output_tile) {
  MLIRContext* ctx = output_tile.mlir_context();
  SmallVector<int64_t, 2> reduce_dims_ids(reduce.dimensions().begin(),
                                          reduce.dimensions().end());

  const Shape& input_shape = reduce.operand(0)->shape();
  const int64_t output_rank = GetFirstShape(&reduce).dimensions().size();

  SmallVector<DimTile> input_dim_tiles(input_shape.dimensions().size());
  int64_t output_dim_id = 0;
  for (auto [input_dim_id, input_dim] :
       llvm::enumerate(input_shape.dimensions())) {
    if (auto it = absl::c_find(reduce_dims_ids, input_dim_id);
        it != reduce_dims_ids.end()) {
      const TilingSpace::DimensionInfo& reduction_dim_info =
          tiling_space.GetDimensionInfo(
              reduce, output_rank + std::distance(reduce_dims_ids.begin(), it));
      CHECK(reduction_dim_info.type ==
            TilingSpace::DimensionSemantics::kSequential)
          << "Expected a sequential dimension info for contracting dimension "
          << input_dim_id << " in reduce op " << reduce.ToString();
      input_dim_tiles[input_dim_id] =
          GetDimTile(reduction_dim_info, tiling_space.num_dimensions(), ctx);
      continue;
    }
    input_dim_tiles[input_dim_id] = output_tile.dim_tiles()[output_dim_id++];
  }
  Tile init_value_tile{output_tile.tiling_space(), {}, {}, {}, {}};

  Tiles operand_tiles(reduce.input_count(),
                      output_tile.CloneWithNewDims(std::move(input_dim_tiles)));
  operand_tiles.append(Tiles(reduce.input_count(), init_value_tile));
  return Tiles{std::move(operand_tiles)};
}

// Propagates `output_tile` along `dim` of `reduce_window` (assuming
// `base_dilation == 1` and no window reversal) to the corresponding input
// `DimTile`.
//
// For output element `i` and window element `w`, the accessed input index is
// `in_offset + i * (out_stride * window_stride) + w * window_dilation`.
absl::StatusOr<DimTile> PropagateDimTileToInputForReduceWindow(
    const TilingSpace& tiling_space,
    const HloReduceWindowInstruction& reduce_window, const Tile& output_tile,
    int64_t dim) {
  MLIRContext* ctx = output_tile.mlir_context();
  const WindowDimension& window_dim = reduce_window.window().dimensions(dim);
  const DimTile& result_dim_tile = output_tile.dim_tiles()[dim];
  DimTile simplified = result_dim_tile;
  if (!tiling_space.IsSymbolic()) {
    simplified.Simplify(tiling_space, output_tile.constraints());
  }
  const bool is_size_one = IsConstantValue(simplified.size, 1);
  const int64_t operand_dim =
      reduce_window.inputs()[0]->shape().dimensions(dim);
  const int64_t valid_upper_bound = std::max<int64_t>(
      0, operand_dim + std::min<int64_t>(0, window_dim.padding_high()));

  const SymbolicExpr in_offset =
      (result_dim_tile.offset * window_dim.stride() - window_dim.padding_low())
          .Canonicalize();
  const SymbolicExpr in_upper_bound =
      CreateSymbolicConstant(valid_upper_bound, ctx);

  if (window_dim.size() == 1) {
    return DimTile{
        /*offset=*/in_offset,
        /*size=*/result_dim_tile.size,
        /*stride=*/
        is_size_one
            ? CreateSymbolicConstant(1, ctx)
            : (result_dim_tile.stride * window_dim.stride()).Canonicalize(),
        /*upper_bound=*/in_upper_bound,
    };
  }

  // A size-1 output tile has no output step, so treat its stride as 0;
  // gcd(0, window_dilation) == window_dilation.
  std::optional<int64_t> stride_const =
      is_size_one ? std::optional<int64_t>(0)
                  : TryGetConstantValue(simplified.stride);
  if (stride_const.has_value()) {
    const int64_t scaled_stride = *stride_const * window_dim.stride();
    const int64_t in_stride =
        std::gcd(std::abs(scaled_stride), window_dim.window_dilation());
    const int64_t out_step = scaled_stride / in_stride;
    const int64_t win_span =
        (window_dim.size() - 1) * (window_dim.window_dilation() / in_stride);

    SymbolicExpr in_size;
    if (tiling_space.IsSymbolic()) {
      in_size = ((result_dim_tile.size - 1) * out_step + (win_span + 1))
                    .Canonicalize();
    } else {
      std::optional<int64_t> size_const = TryGetConstantValue(simplified.size);
      if (!size_const.has_value() || *size_const < 1) {
        return absl::InternalError(absl::StrCat(
            "Expected positive constant tile size for dimension ", dim, " in ",
            reduce_window.ToString(), ", got ", simplified.size.ToString()));
      }
      const int64_t span = (*size_const - 1) * out_step + win_span + 1;
      in_size = CreateSymbolicConstant(llvm::PowerOf2Ceil(span), ctx);
    }
    return DimTile{
        /*offset=*/in_offset,
        /*size=*/in_size,
        /*stride=*/CreateSymbolicConstant(in_stride, ctx),
        /*upper_bound=*/in_upper_bound,
    };
  }
  return DimTile{
      /*offset=*/in_offset,
      /*size=*/
      ((result_dim_tile.size - 1) * result_dim_tile.stride *
           window_dim.stride() +
       ((window_dim.size() - 1) * window_dim.window_dilation() + 1))
          .Canonicalize(),
      /*stride=*/CreateSymbolicConstant(1, ctx),
      /*upper_bound=*/in_upper_bound,
  };
}

absl::StatusOr<Tiles> PropagateTileToInputForReduceWindowOp(
    const TilingSpace& tiling_space,
    const HloReduceWindowInstruction& reduce_window, const Tile& output_tile) {
  if (reduce_window.input_count() != 1) {
    return absl::UnimplementedError(
        absl::StrCat("Variadic reduce-window is not supported in ",
                     reduce_window.ToString()));
  }

  const int64_t output_rank = reduce_window.shape().dimensions().size();
  SmallVector<DimTile> input_dim_tiles;
  input_dim_tiles.reserve(output_rank);
  for (int64_t dim = 0; dim < output_rank; ++dim) {
    const WindowDimension& window_dim = reduce_window.window().dimensions(dim);
    if (window_dim.base_dilation() != 1) {
      return absl::UnimplementedError(absl::StrCat(
          "Reduce-window with base dilation != 1 is not supported in ",
          reduce_window.ToString()));
    }
    if (window_dim.window_reversal()) {
      return absl::UnimplementedError(absl::StrCat(
          "Reduce-window with window reversal is not supported in ",
          reduce_window.ToString()));
    }
    ABSL_ASSIGN_OR_RETURN(DimTile input_dim_tile,
                     PropagateDimTileToInputForReduceWindow(
                         tiling_space, reduce_window, output_tile, dim));
    input_dim_tiles.push_back(std::move(input_dim_tile));
  }

  Tile operand_tile = output_tile.CloneWithNewDims(std::move(input_dim_tiles));
  Tile init_value_tile{output_tile.tiling_space(), {}, {}, {}, {}};
  return Tiles{std::move(operand_tile), std::move(init_value_tile)};
}

Tiles PropagateTileToOutputForReduceOp(const HloReduceInstruction& reduce,
                                       const Tile& input_tile) {
  absl::flat_hash_set<int64_t> reduce_dims(reduce.dimensions().begin(),
                                           reduce.dimensions().end());

  SmallVector<DimTile> output_dim_tiles;
  output_dim_tiles.reserve(input_tile.num_dim_tiles() - reduce_dims.size());
  for (auto [idx, input_dim_tile] : llvm::enumerate(input_tile.dim_tiles())) {
    if (!reduce_dims.contains(idx)) {
      output_dim_tiles.push_back(input_dim_tile);
    }
  }
  return {input_tile.CloneWithNewDims(std::move(output_dim_tiles))};
}

Tiles GetScanTiles(const HloScanInstruction& scan, const Tile& main_tile) {
  int64_t num_carries = scan.num_carries();
  int64_t num_inputs = scan.operand_count() - num_carries;
  int64_t scan_dim = scan.scan_dimension();

  llvm::SmallVector<DimTile> carry_dim_tiles;
  for (auto [idx, dim_tile] : llvm::enumerate(main_tile.dim_tiles())) {
    if (idx != scan_dim) {
      carry_dim_tiles.push_back(dim_tile);
    }
  }
  Tile carry_tile{main_tile.tiling_space(), std::move(carry_dim_tiles),
                  llvm::to_vector(main_tile.replica_ids())};

  Tiles tiles;
  tiles.reserve(scan.operand_count());
  for (int i = 0; i < num_inputs; ++i) {
    tiles.push_back(main_tile);
  }
  for (int i = 0; i < num_carries; ++i) {
    tiles.push_back(carry_tile);
  }
  return tiles;
}

absl::StatusOr<Tiles> PropagateTileToInputForScanOp(const HloInstruction& scan,
                                                    const Tile& output_tile,
                                                    int64_t output_index) {
  const auto& scan_inst = *Cast<HloScanInstruction>(&scan);
  if (output_index >= scan.operand_count() - scan_inst.num_carries()) {
    return absl::InvalidArgumentError(
        "Output to input tile propagation not implemented from scan carry "
        "outputs.");
  }
  return GetScanTiles(scan_inst, output_tile);
}

absl::StatusOr<Tiles> PropagateTileToOutputForScanOp(const HloInstruction& scan,
                                                     const Tile& input_tile,
                                                     int64_t input_index) {
  const auto& scan_inst = *Cast<HloScanInstruction>(&scan);
  if (input_index >= scan.operand_count() - scan_inst.num_carries()) {
    return absl::InvalidArgumentError(
        "Input to output tile propagation not implemented from scan carry "
        "operands.");
  }
  return GetScanTiles(scan_inst, input_tile);
}

Tiles PropagateTileToInputForGetTupleElementOp(const HloInstruction& gte,
                                               const Tile& output_tile) {
  return Tiles{output_tile};
}

Tiles PropagateTileToOutputForGetTupleElementOp(const HloInstruction& gte,
                                                const Tile& input_tile) {
  return Tiles{input_tile};
}

absl::Status IsSupportedReshape(const std::vector<MinimalReshape>& reshapes) {
  for (const auto& minimal_reshape : reshapes) {
    if (minimal_reshape.category == MinimalReshapeCategory::kGeneric) {
      return absl::UnimplementedError("Unsupported reshape (kGeneric).");
    }
  }
  return absl::OkStatus();
}

struct NonTrivialDimInfo {
  SmallVector<int64_t> ids;
  SmallVector<int64_t> dims;
  SmallVector<DimTile> tiles;
};

// Returns info for all dimensions in the range with size > 1.
// If all dimensions are size 1, returns the first dimension as representative.
NonTrivialDimInfo GetNonTrivialDimInfo(
    const Shape& shape, const DimensionRange& range,
    std::optional<absl::Span<const DimTile>> dim_tiles = std::nullopt) {
  NonTrivialDimInfo result;
  for (int64_t i = range.start; i <= range.end(); ++i) {
    if (shape.dimensions(i) > 1) {
      result.ids.push_back(i);
    }
  }
  if (result.ids.empty() && range.count > 0) {
    result.ids.push_back(range.start);
  }

  for (int64_t id : result.ids) {
    CHECK_LT(id, shape.dimensions().size());
    result.dims.push_back(shape.dimensions(id));
    if (dim_tiles.has_value()) {
      CHECK_LT(id, dim_tiles->size());
      result.tiles.push_back((*dim_tiles)[id]);
    }
  }
  return result;
}

/// Checks whether a minimal reshape (Collapse or Expand) has a supported
/// contiguity pattern.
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
//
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
        TryGetConstantValue(source_stride.stride);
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
      if (j != strided_dim &&
          !IsConstantValue(multidim_side_tiles[j].size, 1)) {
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
  while (i < n && IsConstantValue(multidim_side_tiles[i].size, 1)) {
    ++i;
  }

  int j = n - 1;
  // Tracks if all dimensions processed so far (from right to left) have a tile
  // size of 1. If we encounter any dimension with tile size > 1, this becomes
  // false, meaning any subsequent size-1 dimensions are "sandwiched" (have a
  // tiled dimension to their right).
  bool all_suffix_is_size_1 = true;
  while (j >= 0) {
    auto size_val = TryGetConstantValue(multidim_side_tiles[j].size);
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

absl::Status PropagateTileThroughMinimalReshape(
    mlir::MLIRContext* mlir_context, const MinimalReshape& minimal_reshape,
    const Shape& source_shape, const Shape& target_shape,
    const Tile& source_tile, llvm::SmallVector<DimTile>& target_dim_tiles) {
  const DimensionRange& source_range = minimal_reshape.input_dim_ids;
  const DimensionRange& target_range = minimal_reshape.output_dim_ids;
  auto source_info =
      GetNonTrivialDimInfo(source_shape, source_range, source_tile.dim_tiles());
  auto target_info = GetNonTrivialDimInfo(target_shape, target_range,
                                          absl::MakeSpan(target_dim_tiles));
  const TilingSpace& tiling_space = source_tile.tiling_space();

  switch (minimal_reshape.category) {
    // 1-to-1 mapping of the "significant" dimensions (size > 1).
    case MinimalReshapeCategory::kIdentity:
    case MinimalReshapeCategory::kIncreaseRank:
    case MinimalReshapeCategory::kDecreaseRank: {
      for (auto [source_id, target_id] :
           llvm::zip(source_info.ids, target_info.ids)) {
        target_dim_tiles[target_id] = source_tile.dim_tiles()[source_id];
      }
      return absl::OkStatus();
    }
    // n-to-1 mapping of the "significant" dimensions (size > 1).
    case MinimalReshapeCategory::kCollapseShape: {
      llvm::SmallVector<SymbolicExpr> offsets, upper_bounds_inclusive;
      SymbolicExpr total_tile_elements =
          CreateSymbolicConstant(1, mlir_context);
      for (const auto& dt : source_info.tiles) {
        offsets.push_back(dt.offset);
        total_tile_elements = total_tile_elements * dt.size;
        // Compute the last valid element that each dimension allows to touch.
        upper_bounds_inclusive.push_back(
            (dt.offset + (dt.size - 1) * dt.stride).min(dt.upper_bound - 1));
      }

      int64_t target_id = target_info.ids[0];
      target_dim_tiles[target_id].offset =
          LinearizeShape(source_info.dims, offsets, mlir_context);
      // The linear stride of the collapsed dimension is the step of the
      // innermost tiled dimension (with tile size > 1) multiplied by the sizes
      // of all dimensions inner to it.
      SymbolicExpr collapsed_stride = source_info.tiles.back().stride;
      int64_t multiplier = 1;
      for (int64_t idx = source_info.tiles.size() - 1; idx >= 0; --idx) {
        if (!IsConstantValue(source_info.tiles[idx].size, 1)) {
          collapsed_stride = source_info.tiles[idx].stride * multiplier;
          break;
        }
        multiplier *= source_info.dims[idx];
      }
      target_dim_tiles[target_id].stride = collapsed_stride;
      target_dim_tiles[target_id].size = total_tile_elements;
      target_dim_tiles[target_id].upper_bound =
          LinearizeShape(source_info.dims, upper_bounds_inclusive,
                         mlir_context) +
          1;

      if (tiling_space.IsSymbolic()) {
        VLOG(2) << "Skipping reshape contiguity check as tile sizes are not "
                   "assigned yet.";
        return absl::OkStatus();
      }

      for (int i = 1; i < static_cast<int>(source_info.tiles.size()); ++i) {
        Interval offset_range =
            ComputeExpressionRange(tiling_space, source_info.tiles[i].offset,
                                   source_tile.constraints());
        if (offset_range.IsFeasible() && offset_range.lower < 0) {
          return absl::UnimplementedError(absl::StrCat(
              "Negative inner source tile offset is not supported in collapse "
              "reshape: ",
              source_info.tiles[i].offset.ToString()));
        }
      }

      target_dim_tiles[target_id].Simplify(tiling_space);
      return VerifyReshapeContiguity(
          source_info.dims, source_info.tiles, target_info.dims,
          absl::MakeSpan(&target_dim_tiles[target_id], 1));
    }
    case MinimalReshapeCategory::kExpandShape: {
      const DimTile& source_dt = source_info.tiles[0];
      if (!tiling_space.IsSymbolic()) {
        Interval offset_range = ComputeExpressionRange(
            tiling_space, source_dt.offset, source_tile.constraints());
        if (offset_range.IsFeasible() && offset_range.lower < 0) {
          return absl::UnimplementedError(absl::StrCat(
              "Negative source tile offset is not supported in expand "
              "reshape: ",
              source_dt.offset.ToString()));
        }
      }
      llvm::SmallVector<SymbolicExpr> offsets =
          DelinearizeIndex(target_info.dims, source_dt.offset, mlir_context);
      llvm::SmallVector<SymbolicExpr> upper_bounds_inclusive = DelinearizeIndex(
          target_info.dims,
          source_dt.offset + (source_dt.size - 1) * source_dt.stride,
          mlir_context);

      for (int i = 0; i < static_cast<int>(target_info.ids.size()); ++i) {
        int64_t target_id = target_info.ids[i];
        target_dim_tiles[target_id].offset = offsets[i];
        target_dim_tiles[target_id].stride =
            CreateSymbolicConstant(1, mlir_context);
        target_dim_tiles[target_id].size =
            upper_bounds_inclusive[i] - offsets[i] + 1;
        target_dim_tiles[target_id].upper_bound = upper_bounds_inclusive[i] + 1;
      }

      if (tiling_space.IsSymbolic()) {
        VLOG(2) << "Skipping reshape contiguity check as tile sizes are not "
                   "assigned yet.";
        return absl::OkStatus();
      }

      for (auto [i, target_id] : llvm::enumerate(target_info.ids)) {
        target_info.tiles[i] = target_dim_tiles[target_id];
      }
      SimplifyDimTiles(target_info.tiles, tiling_space);
      for (auto [i, target_id] : llvm::enumerate(target_info.ids)) {
        target_dim_tiles[target_id] = target_info.tiles[i];
      }

      return VerifyReshapeContiguity(source_info.dims, source_info.tiles,
                                     target_info.dims, target_info.tiles);
    }
    // m-to-n mapping of the "significant" dimensions (size > 1).
    case MinimalReshapeCategory::kGeneric:
      return absl::UnimplementedError(
          "Unsupported minimal reshape: should already be rejected by "
          "IsSupportedReshape");
  }
}

absl::StatusOr<Tile> PropagateTileThroughReshape(const Tile& tile,
                                                 const Shape& src,
                                                 const Shape& dst) {
  VLOG(2) << "PropagateTileThroughReshape:\n"
          << "  src: " << src.ToString() << "\n"
          << "  dst: " << dst.ToString() << "\n"
          << "  tile: " << tile.ToString();

  // Represent reshape as a reshape followed by rank increase:
  // src -> reshape_shape -> dst.
  // We use this approach in the emitter as new rank dimensions might not have a
  // trivial tile size and thus have to be handled as a broadcast. Applying the
  // same algorithm here for consistency.
  llvm::SmallVector<int64_t> non_trivial_dim_positions =
      PositionsOfNonTrivialDims(dst.dimensions());

  llvm::SmallVector<int64_t> reshape_dims;
  reshape_dims.reserve(non_trivial_dim_positions.size());
  for (int64_t dim : non_trivial_dim_positions) {
    reshape_dims.push_back(dst.dimensions(dim));
  }
  Shape reshape_shape = ShapeUtil::MakeShape(dst.element_type(), reshape_dims);

  VLOG(2) << absl::StrCat(
      "reshape: ", reshape_shape.ToString(),
      "\nbroadcast: ", absl::StrJoin(non_trivial_dim_positions, ","));

  std::vector<MinimalReshape> reshapes = GetMinimalReshapes(src, reshape_shape);
  VLOG(2) << "reshapes: " << absl::StrJoin(reshapes, ", ");
  ABSL_RETURN_IF_ERROR(IsSupportedReshape(reshapes));
  SmallVector<DimTile> target_dim_tiles;
  target_dim_tiles.reserve(reshape_dims.size());
  const TilingSpace& tiling_space = tile.tiling_space();
  mlir::MLIRContext* mlir_context = tiling_space.mlir_context();
  for (int64_t dim_size : reshape_dims) {
    target_dim_tiles.push_back(GetFullDimTile(dim_size, mlir_context));
  }
  for (const auto& minimal_reshape : reshapes) {
    ABSL_RETURN_IF_ERROR(PropagateTileThroughMinimalReshape(
        mlir_context, minimal_reshape, src, reshape_shape, tile,
        target_dim_tiles));
  }
  Tile reshape_tile(tiling_space, std::move(target_dim_tiles),
                    llvm::to_vector(tile.replica_ids()), tile.constraints());
  return PropagateTileToOutputForBroadcastOpImpl(dst, non_trivial_dim_positions,
                                                 reshape_tile);
}

absl::StatusOr<Tiles> PropagateTileToInputForReshapeOp(
    const HloInstruction& hlo, const Tile& output_tile) {
  const Shape& input_shape = hlo.operand(0)->shape();
  const Shape& output_shape = hlo.shape();
  ABSL_ASSIGN_OR_RETURN(
      auto input_tile,
      PropagateTileThroughReshape(output_tile, output_shape, input_shape));
  return Tiles{std::move(input_tile)};
}

absl::StatusOr<Tiles> PropagateTileToOutputForReshapeOp(
    const HloInstruction& hlo, const Tile& input_tile) {
  const Shape& input_shape = hlo.operand(0)->shape();
  const Shape& output_shape = hlo.shape();
  ABSL_ASSIGN_OR_RETURN(
      auto output_tile,
      PropagateTileThroughReshape(input_tile, input_shape, output_shape));
  return Tiles{std::move(output_tile)};
}

absl::StatusOr<Tile> PropagateTileForBitcastOp(const Tile& tile,
                                               const Shape& src,
                                               const Shape& dst) {
  if (!ShapeUtil::IsDecomposableBitcast(src, dst)) {
    return absl::InvalidArgumentError("Bitcast is not decomposable.");
  }
  // Bitcast is transpose.
  if (!src.dimensions().empty()) {
    if (std::optional<std::vector<int64_t>> transpose_dims =
            ShapeUtil::DeduceTransposeDimensionsForBitcast(src, dst)) {
      return PropagateTileThroughTransposeOp(
          tile, InversePermutation(*transpose_dims));
    }
  }
  // Bitcast is reshape.
  if (ShapeUtil::ReshapeIsBitcast(src, dst, /*ignore_element_type=*/true)) {
    return PropagateTileThroughReshape(tile, src, dst);
  }
  // Bitcast is transpose-reshape-transpose.
  auto maybe_trt = ShapeUtil::DecomposeBitcastToTrt(src, dst);
  if (!maybe_trt.has_value()) {
    return absl::InvalidArgumentError("Bitcast is not decomposable to TRT.");
  }
  const ShapeUtil::BitcastDecompositionTrt& trt = maybe_trt.value();
  Tile transpose1_tile = PropagateTileThroughTransposeOp(
      tile, InversePermutation(trt.transpose1_dims));
  ABSL_ASSIGN_OR_RETURN(auto reshape_tile, PropagateTileThroughReshape(
                                          transpose1_tile, trt.transpose1_shape,
                                          trt.reshape_shape));
  return PropagateTileThroughTransposeOp(
      reshape_tile, InversePermutation(trt.transpose2_dims));
}

absl::StatusOr<Tiles> PropagateTileToInputForBitcastOp(
    const HloInstruction& hlo, const Tile& output_tile) {
  const Shape& input_shape = hlo.operand(0)->shape();
  const Shape& output_shape = hlo.shape();
  ABSL_ASSIGN_OR_RETURN(
      auto input_tile,
      PropagateTileForBitcastOp(output_tile, output_shape, input_shape));
  return Tiles{std::move(input_tile)};
}

absl::StatusOr<Tiles> PropagateTileToOutputForBitcastOp(
    const HloInstruction& hlo, const Tile& input_tile) {
  const Shape& input_shape = hlo.operand(0)->shape();
  const Shape& output_shape = hlo.shape();
  ABSL_ASSIGN_OR_RETURN(
      auto output_tile,
      PropagateTileForBitcastOp(input_tile, input_shape, output_shape));
  return Tiles{std::move(output_tile)};
}

// Enforces the contiguity invariant `size == 1 || stride == 1` on `dim_tile`
// in place. In symbolic mode it adds a new constraint and sets stride to 1.
absl::Status EnforceUnitStride(
    TilingSpace& tiling_space, DimTile& dim_tile,
    ArrayRef<std::pair<SymbolicExpr, Interval>> constraints,
    const HloInstruction& hlo) {
  if (IsConstantValue(dim_tile.stride, 1)) {
    return absl::OkStatus();
  }
  dim_tile.Simplify(tiling_space, constraints);
  if (IsConstantValue(dim_tile.stride, 1)) {
    return absl::OkStatus();
  }
  if (!tiling_space.IsSymbolic()) {
    return absl::UnimplementedError(
        absl::StrCat("Non-unit stride on ", hlo.ToString()));
  }
  std::optional<SymbolicExpr> remapped_stride =
      ConvertTileExprToTileSizeExpr(dim_tile.stride, tiling_space);
  if (!remapped_stride.has_value()) {
    return absl::OkStatus();
  }
  std::optional<SymbolicExpr> remapped_size =
      ConvertTileExprToTileSizeExpr(dim_tile.size, tiling_space);
  if (!remapped_size.has_value()) {
    return absl::OkStatus();
  }
  ConstraintExpression constraint =
      ConstraintExpression({*remapped_size, Interval{1, 1}}) ||
      ConstraintExpression({*remapped_stride, Interval{1, 1}});
  constraint.Simplify();
  tiling_space.AddConstraint(constraint);
  dim_tile.stride = CreateSymbolicConstant(1, dim_tile.stride.GetContext());
  return absl::OkStatus();
}

// Calculates the required input tile for a ReduceScatter operation.
//
// In a ReduceScatter, the input tensor is divided into "shards" along the
// scatter dimension and distributed across R replicas. For example:
//   * Replicas (R) = 2
//   * Input shape  = [128, 256]
//   * Output shape = [64,  256] (Each replica gets a 64-row shard)
//
// This method does two things to the tile along the scattered dimension:
//
// 1. Scales it up by R:
//    Because the data will be scattered, a thread block needs to process R
//    times as much input data. If the block is assigned an output tile of
//    8 rows, it must actually compute 16 rows of the input. We multiply
//    the offset, size, and upper bounds by R to reflect this.
//
// 2. Enforces single-destination routing:
//    We add a divisibility constraint to ensure that our scaled-up input
//    tile (e.g., 16 rows) fits perfectly inside a single replica's shard
//    (64 rows). This guarantees that the tile never crosses the boundary
//    between shards (e.g., crossing row 64), meaning this thread block
//    only ever has to send its data to exactly *one* target GPU.
//
// For a variadic reduce-scatter, output `output_index` depends only on operand
// `output_index`; the scatter dimension and replica count are shared by all
// operands, so the same mapping applies to each of them independently.
absl::StatusOr<Tiles> PropagateTileToInputForReduceScatterOp(
    TilingSpace& tiling_space,
    const HloReduceScatterInstruction& reduce_scatter, const Tile& output_tile,
    int64_t output_index) {
  if (output_index < 0 || output_index >= reduce_scatter.operand_count()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Output index ", output_index, " is out of range for ",
                     reduce_scatter.ToString()));
  }
  const int64_t scatter_dim = reduce_scatter.scatter_dimension();
  const int64_t shard_size =
      GetFirstShape(&reduce_scatter, output_index).dimensions(scatter_dim);
  const int64_t num_replicas =
      reduce_scatter.device_list()->num_devices_per_group();

  SmallVector<DimTile> dim_tiles(output_tile.dim_tiles());
  DimTile& scatter_tile = dim_tiles[scatter_dim];
  ABSL_RETURN_IF_ERROR(EnforceUnitStride(tiling_space, scatter_tile,
                                    output_tile.constraints(), reduce_scatter));
  if (num_replicas <= 1) {
    return Tiles{output_tile.CloneWithNewDims(std::move(dim_tiles))};
  }
  const int64_t total_result_dims =
      GetResultDimensionOffset(reduce_scatter, reduce_scatter.operand_count());
  const TilingSpace::DimensionInfo& replica_dim_info =
      tiling_space.GetDimensionInfo(reduce_scatter,
                                    total_result_dims + output_index);
  SymbolicExpr replica_id =
      CreateDimExpr(replica_dim_info.id.value(), tiling_space.mlir_context());
  scatter_tile.offset = (scatter_tile.offset + replica_id * shard_size -
                         replica_id * scatter_tile.size)
                            .Canonicalize();
  scatter_tile.size = (scatter_tile.size * num_replicas).Canonicalize();
  scatter_tile.upper_bound =
      (scatter_tile.upper_bound * num_replicas).Canonicalize();

  if (!tiling_space.IsSymbolic()) {
    std::optional<int64_t> size = TryGetConstantValue(scatter_tile.size);
    if (!size.has_value() || shard_size % *size != 0 ||
        !scatter_tile.offset.IsMultipleOf(*size)) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Tiling propagation rejected for output ", output_index, " of ",
          reduce_scatter.ToString(), ": operand tile ",
          scatter_tile.size.ToString(), " at ", scatter_tile.offset.ToString(),
          " crosses shard boundary (shard_size=", shard_size, ")"));
    }
  }
  return Tiles{output_tile.CloneWithNewDims(std::move(dim_tiles))};
}

}  // namespace

std::string ToString(const Tiles& tiles) {
  std::stringstream ss;
  for (const auto& [index, tile] : llvm::enumerate(tiles)) {
    ss << index << ") " << tile.ToString() << "\n";
  }
  return ss.str();
}

namespace {

// Maps a one-shot all-gather output tile back to its input tile: each output
// tile reads from peer `offset / local_size`'s remote buffer at `offset %
// local_size`, so we attach `offset / local_size` to `replica_ids`.
Tiles PropagateAllGatherTile(const Tile& output_tile, int64_t gather_dim,
                             int64_t local_size, int64_t output_dim_size,
                             int64_t num_replicas) {
  const DimTile& output_dim_tile = output_tile.dim_tiles()[gather_dim];
  mlir::MLIRContext* ctx = output_tile.mlir_context();
  // `offset % local_size` maps an output offset into `[0, local_size)`.
  // However, if the variadic schedule padded this tile past `output_dim_size`
  // (e.g., offset = 5 when local_size = 2 and output_dim_size = 4), `5 % 2 =
  // 1` would wrap it back in-bounds. Adding `(offset / output_dim_size) *
  // local_size` is 0 for valid tiles and pushes padded tiles to `>=
  // local_size` so they get masked out.
  SymbolicExpr input_offset =
      (output_dim_tile.offset % local_size) +
      (output_dim_tile.offset / output_dim_size) * local_size;
  llvm::SmallVector<DimTile> replica_id_dim_tiles =
      llvm::to_vector(output_tile.replica_ids());
  replica_id_dim_tiles.push_back(DimTile{
      /*offset=*/output_dim_tile.offset / local_size,
      /*size=*/CreateSymbolicConstant(1, ctx),
      /*stride=*/CreateSymbolicConstant(1, ctx),
      /*upper_bound=*/CreateSymbolicConstant(num_replicas, ctx),
  });

  llvm::SmallVector<DimTile> input_dim_tiles;
  input_dim_tiles.reserve(output_tile.num_dim_tiles());
  for (int64_t i = 0; i < output_tile.num_dim_tiles(); ++i) {
    if (i == gather_dim) {
      input_dim_tiles.push_back(
          DimTile{input_offset, output_dim_tile.size, output_dim_tile.stride,
                  CreateSymbolicConstant(local_size, ctx)});
    } else {
      input_dim_tiles.push_back(output_tile.dim_tiles()[i]);
    }
  }

  Tile input_tile(output_tile.tiling_space(), std::move(input_dim_tiles),
                  std::move(replica_id_dim_tiles), output_tile.constraints());
  return Tiles{input_tile};
}

}  // namespace

absl::StatusOr<Tiles> PropagateTileToInputForAllGatherOp(
    const TilingSpace& tiling_space, const HloInstruction& hlo,
    const Tile& output_tile, int64_t output_index) {
  const auto& all_gather = *Cast<HloAllGatherInstruction>(&hlo);
  int64_t gather_dim = all_gather.all_gather_dimension();
  if (output_index < 0 || output_index >= hlo.operand_count()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Output index ", output_index, " is out of range for ",
                     hlo.ToString()));
  }
  // Each output of a (possibly variadic) all-gather depends only on the operand
  // with the same index.
  const Shape& input_shape = hlo.operand(output_index)->shape();
  const Shape& output_shape = GetFirstShape(&hlo, output_index);
  int64_t output_dim_size = output_shape.dimensions(gather_dim);
  int64_t local_size = input_shape.dimensions(gather_dim);
  int64_t num_replicas = output_dim_size / local_size;

  const DimTile& output_dim_tile = output_tile.dim_tiles()[gather_dim];

  if (!tiling_space.IsSymbolic()) {
    DimTile simplified_dim_tile = output_dim_tile;
    simplified_dim_tile.Simplify(tiling_space, output_tile.constraints());
    if (simplified_dim_tile.size.GetType() != SymbolicExprType::kConstant ||
        simplified_dim_tile.size.GetValue() <= 0 ||
        local_size % simplified_dim_tile.size.GetValue() != 0) {
      return absl::UnimplementedError(absl::StrCat(
          "Output ", output_index, " of ", hlo.name(), " is tiled with size ",
          simplified_dim_tile.size.ToString(), " on gather dimension ",
          gather_dim, ", expected tile size to divide per-rank size ",
          local_size, " (one peer per tile)"));
    }
  }

  if (tiling_space.HasPerPeerBuffer(
          hlo, GetResultDimensionOffset(hlo, output_index) + gather_dim)) {
    return Tiles{output_tile};
  }
  return PropagateAllGatherTile(output_tile, gather_dim, local_size,
                                output_dim_size, num_replicas);
}

absl::StatusOr<Tiles> PropagateTileToInputForAllToAllOp(
    TilingSpace& tiling_space, const HloInstruction& hlo,
    const Tile& output_tile, int64_t output_index) {
  const auto& all_to_all = *Cast<HloAllToAllInstruction>(&hlo);
  if (!all_to_all.split_dimension().has_value()) {
    return absl::UnimplementedError(absl::StrCat(
        "Tuple all-to-all without split_dimension is not supported: ",
        hlo.ToString()));
  }
  int64_t split_dim = *all_to_all.split_dimension();
  if (output_index < 0 || output_index >= hlo.operand_count()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Output index ", output_index, " is out of range for ",
                     hlo.ToString()));
  }
  const Shape& input_shape = hlo.operand(output_index)->shape();
  int64_t num_replicas =
      all_to_all.device_list()->replica_groups().empty()
          ? 1
          : all_to_all.device_list()->replica_groups()[0].replica_ids_size();
  int64_t shard_size = input_shape.dimensions(split_dim) / num_replicas;

  DimTile split_dim_tile = output_tile.dim_tiles()[split_dim];
  ABSL_RETURN_IF_ERROR(EnforceUnitStride(tiling_space, split_dim_tile,
                                    output_tile.constraints(), all_to_all));
  if (!tiling_space.IsSymbolic()) {
    split_dim_tile.Simplify(tiling_space, output_tile.constraints());
    if (split_dim_tile.size.GetType() != SymbolicExprType::kConstant ||
        split_dim_tile.size.GetValue() <= 0 ||
        shard_size % split_dim_tile.size.GetValue() != 0 ||
        !split_dim_tile.offset.Canonicalize().IsMultipleOf(
            split_dim_tile.size.GetValue())) {
      return absl::UnimplementedError(absl::StrCat(
          "Output ", output_index, " of ", hlo.name(), " is tiled with size ",
          split_dim_tile.size.ToString(), " at offset ",
          split_dim_tile.offset.ToString(), " on split dimension ", split_dim,
          ", expected tile size to divide per-rank shard size ", shard_size,
          " and offset to be a multiple of tile size (one peer per tile)"));
    }
  }

  SymbolicExpr replica_id = (split_dim_tile.offset / shard_size).Canonicalize();
  SymbolicExpr input_offset =
      (split_dim_tile.offset % shard_size).Canonicalize();

  llvm::SmallVector<DimTile> input_dim_tiles;
  input_dim_tiles.reserve(output_tile.num_dim_tiles());

  for (int64_t i = 0; i < output_tile.num_dim_tiles(); ++i) {
    if (i == split_dim) {
      input_dim_tiles.push_back(DimTile{
          input_offset, split_dim_tile.size, split_dim_tile.stride,
          CreateSymbolicConstant(shard_size, output_tile.mlir_context())});
    } else {
      input_dim_tiles.push_back(output_tile.dim_tiles()[i]);
    }
  }

  mlir::MLIRContext* ctx = output_tile.mlir_context();
  llvm::SmallVector<DimTile> replica_id_dim_tiles =
      llvm::to_vector(output_tile.replica_ids());
  replica_id_dim_tiles.push_back(DimTile{
      /*offset=*/replica_id,
      /*size=*/CreateSymbolicConstant(1, ctx),
      /*stride=*/CreateSymbolicConstant(1, ctx),
      /*upper_bound=*/
      CreateSymbolicConstant(num_replicas, ctx),
  });

  Tile input_tile(output_tile.tiling_space(), std::move(input_dim_tiles),
                  std::move(replica_id_dim_tiles), output_tile.constraints());

  return Tiles{input_tile};
}

absl::StatusOr<Tiles> PropagateTileToInput(TilingSpace& tiling_space,
                                           const HloInstruction& hlo,
                                           const Tile& output_tile,
                                           int64_t output_index) {
  VLOG(1) << "PropagateTileToInput:\n"
          << "  hlo: " << hlo.ToString() << "\n"
          << "  output_tile: " << output_tile.ToString() << "\n"
          << "  output_index: " << output_index;
  VLOG(2) << "tiling_space: " << tiling_space.ToString();
  if (HloInstruction::IsOpElementwise(hlo.opcode()) ||
      // For a single device, all-reduce is an elementwise op.
      HloPredicateIsOp<HloOpcode::kAllReduce, HloOpcode::kMap>(&hlo)) {
    return {PropagateTileToInputForCwiseOp(hlo, output_tile)};
  }
  if (hlo.opcode() == HloOpcode::kAllGather) {
    return PropagateTileToInputForAllGatherOp(tiling_space, hlo, output_tile,
                                              output_index);
  }
  if (hlo.opcode() == HloOpcode::kAllToAll) {
    return PropagateTileToInputForAllToAllOp(tiling_space, hlo, output_tile,
                                             output_index);
  }
  if (hlo.opcode() == HloOpcode::kReduceScatter) {
    return PropagateTileToInputForReduceScatterOp(
        tiling_space, *Cast<HloReduceScatterInstruction>(&hlo), output_tile,
        output_index);
  }
  if (hlo.opcode() == HloOpcode::kBitcast) {
    return PropagateTileToInputForBitcastOp(hlo, output_tile);
  }
  if (hlo.opcode() == HloOpcode::kBroadcast) {
    return PropagateTileToInputForBroadcastOp(
        *Cast<HloBroadcastInstruction>(&hlo), output_tile);
  }
  if (hlo.opcode() == HloOpcode::kConcatenate) {
    return PropagateTileToInputForConcatenateOp(
        tiling_space, *Cast<HloConcatenateInstruction>(&hlo), output_tile);
  }
  if (hlo.opcode() == HloOpcode::kDynamicSlice) {
    return PropagateTileToInputForDynamicSliceOp(
        tiling_space, *Cast<HloDynamicSliceInstruction>(&hlo), output_tile);
  }
  if (hlo.opcode() == HloOpcode::kDynamicUpdateSlice) {
    return PropagateTileToInputForDynamicUpdateSliceOp(
        tiling_space, *Cast<HloDynamicUpdateSliceInstruction>(&hlo),
        output_tile);
  }
  if (hlo.opcode() == HloOpcode::kGather) {
    return PropagateTileToInputForGatherOp(
        tiling_space, *Cast<HloGatherInstruction>(&hlo), output_tile);
  }
  if (hlo.opcode() == HloOpcode::kDot) {
    return PropagateTileToInputForDotOp(tiling_space, hlo, output_tile);
  }
  if (hlo.opcode() == HloOpcode::kScaledDot) {
    return PropagateTileToInputForScaledDotOp(tiling_space, hlo, output_tile);
  }
  if (hlo.opcode() == HloOpcode::kRaggedDot) {
    return PropagateTileToInputForRaggedDotOp(tiling_space, hlo, output_tile);
  }
  if (hlo.opcode() == HloOpcode::kPad) {
    const HloPadInstruction& pad = *Cast<HloPadInstruction>(&hlo);
    return PropagateTileToInputForPadOp(pad, output_tile);
  }
  if (hlo.opcode() == HloOpcode::kReduce) {
    const HloReduceInstruction& reduce = *Cast<HloReduceInstruction>(&hlo);
    return PropagateTileToInputForReduceOp(tiling_space, reduce, output_tile);
  }
  if (hlo.opcode() == HloOpcode::kReduceWindow) {
    const HloReduceWindowInstruction& reduce_window =
        *Cast<HloReduceWindowInstruction>(&hlo);
    return PropagateTileToInputForReduceWindowOp(tiling_space, reduce_window,
                                                 output_tile);
  }
  if (hlo.opcode() == HloOpcode::kTranspose) {
    return PropagateTileToInputForTransposeOp(hlo, output_tile);
  }
  if (hlo.opcode() == HloOpcode::kSlice) {
    return PropagateTileToInputForSliceOp(hlo, output_tile);
  }
  if (hlo.opcode() == HloOpcode::kReshape) {
    return PropagateTileToInputForReshapeOp(hlo, output_tile);
  }
  if (hlo.opcode() == HloOpcode::kReverse) {
    return PropagateTileThroughReverseOp(*Cast<HloReverseInstruction>(&hlo),
                                         output_tile);
  }
  if (hlo.opcode() == HloOpcode::kScan) {
    return PropagateTileToInputForScanOp(hlo, output_tile, output_index);
  }
  if (hlo.opcode() == HloOpcode::kGetTupleElement) {
    return PropagateTileToInputForGetTupleElementOp(hlo, output_tile);
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Output to input tile propagation not implemented for ",
                   HloOpcodeString(hlo.opcode())));
}

absl::StatusOr<Tiles> PropagateTilesToInputs(
    TilingSpace& tiling_space, const HloInstruction& hlo,
    absl::Span<const Tile> output_tiles) {
  if (IsIndexWiseVariadic(hlo)) {
    if (output_tiles.size() != hlo.operand_count()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Expected one tile per output of ", hlo.ToString(),
                       ", got ", output_tiles.size()));
    }
    Tiles operand_tiles;
    operand_tiles.reserve(hlo.operand_count());
    for (int64_t k = 0; k < hlo.operand_count(); ++k) {
      ABSL_ASSIGN_OR_RETURN(Tiles tiles, PropagateTileToInput(tiling_space, hlo,
                                                         output_tiles[k], k));
      if (tiles.size() != 1) {
        return absl::InternalError(
            absl::StrCat("Expected a single input tile for output ", k, " of ",
                         hlo.ToString(), ", got ", tiles.size()));
      }
      operand_tiles.push_back(std::move(tiles[0]));
    }
    return operand_tiles;
  }
  const int64_t num_tiles =
      HasUniformOutputTiles(hlo) ? hlo.shape().tuple_shapes().size() : 1;
  if (output_tiles.size() != num_tiles) {
    return absl::InvalidArgumentError(
        absl::StrCat("Expected ", num_tiles, " output tile(s) for ",
                     hlo.ToString(), ", got ", output_tiles.size()));
  }
  // With uniform output tiles, all tiles are the same.
  return PropagateTileToInput(tiling_space, hlo, output_tiles[0], 0);
}

absl::StatusOr<Tiles> PropagateTileToOutput(const TilingSpace& tiling_space,
                                            const HloInstruction& hlo,
                                            const Tile& input_tile,
                                            int64_t input_index) {
  VLOG(1) << "PropagateTileToOutput:\n"
          << "  hlo: " << hlo.ToString() << "\n"
          << "  input_tile: " << input_tile.ToString() << "\n"
          << "  input_index: " << input_index;
  VLOG(2) << "tiling_space: " << tiling_space.ToString();
  if (HloInstruction::IsOpElementwise(hlo.opcode()) ||
      hlo.opcode() == HloOpcode::kMap) {
    return PropagateTileToOutputForCwiseOp(hlo, input_tile, input_index);
  }
  if (hlo.opcode() == HloOpcode::kBitcast) {
    return PropagateTileToOutputForBitcastOp(hlo, input_tile);
  }
  if (hlo.opcode() == HloOpcode::kBroadcast) {
    return PropagateTileToOutputForBroadcastOp(
        *Cast<HloBroadcastInstruction>(&hlo), input_tile);
  }
  if (hlo.opcode() == HloOpcode::kTranspose) {
    return PropagateTileToOutputForTransposeOp(hlo, input_tile);
  }
  if (hlo.opcode() == HloOpcode::kReduce) {
    const HloReduceInstruction& reduce = *Cast<HloReduceInstruction>(&hlo);
    if (input_index >= reduce.input_count()) {
      return absl::InvalidArgumentError(
          "Input to output tile propagation not implemented from reduction "
          "init operands.");
    }
    return PropagateTileToOutputForReduceOp(reduce, input_tile);
  }
  if (hlo.opcode() == HloOpcode::kConcatenate) {
    return PropagateTileToOutputForConcatenateOp(
        *Cast<HloConcatenateInstruction>(&hlo), input_tile, input_index);
  }
  if (hlo.opcode() == HloOpcode::kReshape) {
    return PropagateTileToOutputForReshapeOp(hlo, input_tile);
  }
  if (hlo.opcode() == HloOpcode::kReverse) {
    return PropagateTileThroughReverseOp(*Cast<HloReverseInstruction>(&hlo),
                                         input_tile);
  }
  if (hlo.opcode() == HloOpcode::kScan) {
    return PropagateTileToOutputForScanOp(hlo, input_tile, input_index);
  }
  if (hlo.opcode() == HloOpcode::kGetTupleElement) {
    return PropagateTileToOutputForGetTupleElementOp(hlo, input_tile);
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Input to output tile propagation not implemented for ", hlo.opcode()));
}

}  // namespace xla::gpu
