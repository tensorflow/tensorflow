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

#include "xla/hlo/analysis/tiling/tile.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "absl/base/nullability.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing/symbolic_map_serialization.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"

namespace xla {
namespace {

using ::llvm::ArrayRef;
using ::llvm::SmallVector;

absl::StatusOr<SmallVector<int64_t>> ConvertSymbolicExprsToInts(
    ArrayRef<SymbolicExpr> symbolic_exprs) {
  SmallVector<int64_t> result;
  result.reserve(symbolic_exprs.size());
  for (const auto& symbolic_expr : symbolic_exprs) {
    SymbolicExpr canonical_expr = symbolic_expr.Canonicalize();
    if (canonical_expr.GetType() != SymbolicExprType::kConstant) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Symbolic expression is not a constant: ", canonical_expr));
    }
    result.push_back(canonical_expr.GetValue());
  }
  return result;
}

}  // namespace

DimTile GetFullDimTile(int64_t dim_size, SymbolicExprContext* ctx) {
  return DimTile{CreateSymbolicConstant(0, ctx),
                 CreateSymbolicConstant(llvm::PowerOf2Ceil(dim_size), ctx),
                 CreateSymbolicConstant(1, ctx),
                 CreateSymbolicConstant(dim_size, ctx)};
}

DimTile GetDefaultDimTile(TiledDimId id, SymbolicExpr tile_size,
                          int64_t dim_size) {
  SymbolicExprContext* ctx = tile_size.GetSymbolicExprContext();
  SymbolicExpr tile_id = CreateDimExpr(id.value(), ctx);
  return DimTile{tile_id * tile_size, tile_size, CreateSymbolicConstant(1, ctx),
                 CreateSymbolicConstant(dim_size, ctx)};
}

std::optional<SymbolicExpr> ConvertTileExprToTileSizeExpr(
    SymbolicExpr expr, const TilingSpace& tiling_space) {
  if (!expr) {
    return std::nullopt;
  }
  SymbolicExpr canonical_expr = expr.Canonicalize();
  llvm::DenseSet<VariableID> used_vars;
  canonical_expr.GetUsedVariables(used_vars);
  if (used_vars.empty()) {
    return canonical_expr;
  }
  const int64_t num_dims = tiling_space.num_dimensions();
  SymbolicExprContext* ctx = canonical_expr.GetSymbolicExprContext();
  llvm::DenseMap<SymbolicExpr, SymbolicExpr> sym_to_var;
  sym_to_var.reserve(used_vars.size());
  for (VariableID var_id : used_vars) {
    SymbolicExpr var_expr = CreateSymbolicVariable(var_id, ctx);
    if (!IsSymbol(var_expr, num_dims)) {
      return std::nullopt;
    }
    int64_t sym_idx = GetSymbolIndex(var_expr, num_dims);
    if (sym_idx >= num_dims) {
      return std::nullopt;
    }
    sym_to_var[var_expr] = CreateSymbolicVariable(sym_idx, ctx);
  }
  return canonical_expr.Replace(sym_to_var);
}

bool DimTile::DependsOnVariable(VariableID var) const {
  return offset.IsFunctionOfVariable(var) || size.IsFunctionOfVariable(var) ||
         stride.IsFunctionOfVariable(var) ||
         upper_bound.IsFunctionOfVariable(var);
}

bool DimTile::DependsOnVariables(llvm::ArrayRef<VariableID> variables) const {
  return llvm::any_of(variables,
                      [&](VariableID var) { return DependsOnVariable(var); });
}

std::string DimTile::ToString() const {
  return absl::StrCat("offset [", offset.ToString(), "], size [",
                      size.ToString(), "], stride [", stride.ToString(),
                      "], upper bound [", upper_bound.ToString(), "]");
}

OpTile::OpTile(const TilingSpace& tiling_space, ArrayRef<SymbolicExpr> offsets,
               ArrayRef<SymbolicExpr> sizes, ArrayRef<SymbolicExpr> strides,
               ArrayRef<SymbolicExpr> upper_bounds)
    : tiling_space_(&tiling_space) {
  dim_tiles_.reserve(offsets.size());
  for (auto [offset, size, stride, upper_bound] :
       llvm::zip(offsets, sizes, strides, upper_bounds)) {
    dim_tiles_.push_back(DimTile{offset, size, stride, upper_bound});
  }
}

OpTile::OpTile(const TilingSpace& tiling_space,
               llvm::SmallVector<DimTile> dim_tiles,
               llvm::SmallVector<DimTile> replica_ids,
               llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints)
    : tiling_space_(&tiling_space),
      dim_tiles_(std::move(dim_tiles)),
      replica_ids_(std::move(replica_ids)),
      constraints_(constraints.begin(), constraints.end()) {}

SymbolicExprContext* absl_nullable OpTile::symbolic_expr_context() const {
  return tiling_space_->symbolic_expr_context();
}

mlir::MLIRContext* OpTile::mlir_context() const {
  return tiling_space_->mlir_context();
}

std::string OpTile::ToString(bool print_variables) const {
  const int64_t num_dimensions = tiling_space_->num_dimensions();
  const SmallVector<std::string> var_names = tiling_space_->GetVariableNames();
  const absl::Span<const std::string> var_names_span = var_names;

  std::string s;
  llvm::raw_string_ostream ss(s);

  if (print_variables) {
    // Tile IDs.
    ss << '(' << absl::StrJoin(var_names_span.subspan(0, num_dimensions), ", ")
       << ')';
    // Runtime identifiers.
    const absl::Span<const std::string> rt_names =
        var_names_span.subspan(2 * num_dimensions);
    if (!rt_names.empty()) {
      ss << '{' << absl::StrJoin(rt_names, ", ") << '}';
    }
    ss << " ->";
  }
  const absl::Span<const std::string> dim_names =
      var_names_span.subspan(0, num_dimensions);
  const absl::Span<const std::string> sym_names =
      var_names_span.subspan(num_dimensions);
  auto print_expr = [&](SymbolicExpr expr) {
    Print(expr, ss, dim_names, sym_names);
  };
  // Print offsets.
  ss << " offsets [";
  llvm::interleaveComma(offsets(), ss, print_expr);
  ss << "] sizes [";
  llvm::interleaveComma(sizes(), ss, print_expr);
  ss << "] strides [";
  llvm::interleaveComma(strides(), ss, print_expr);
  ss << "] upper bounds [";
  llvm::interleaveComma(upper_bounds(), ss, print_expr);
  ss << ']';
  if (!replica_ids_.empty()) {
    ss << " replica ids {";
    ss << " offsets [";
    llvm::interleaveComma(offsets(DimTileType::kReplicaId), ss, print_expr);
    ss << "] sizes [";
    llvm::interleaveComma(sizes(DimTileType::kReplicaId), ss, print_expr);
    ss << "] strides [";
    llvm::interleaveComma(strides(DimTileType::kReplicaId), ss, print_expr);
    ss << "] upper bounds [";
    llvm::interleaveComma(upper_bounds(DimTileType::kReplicaId), ss,
                          print_expr);
    ss << ']';
    ss << '}';
  }
  if (!constraints_.empty()) {
    ss << " constraints {";
    llvm::interleave(
        constraints_, ss,
        [&](const auto& c) {
          print_expr(c.first);
          ss << " in [" << c.second.lower << ", " << c.second.upper << "]";
        },
        "\n");
    ss << '}';
  }
  return ss.str();
}

SmallVector<SymbolicExpr> OpTile::offsets(DimTileType type) const {
  SmallVector<SymbolicExpr> offsets;
  offsets.reserve(TilesOf(type).size());
  for (const DimTile& dim_tile : TilesOf(type)) {
    offsets.push_back(dim_tile.offset);
  }
  return offsets;
}

SmallVector<SymbolicExpr> OpTile::sizes(DimTileType type) const {
  SmallVector<SymbolicExpr> sizes;
  llvm::ArrayRef<DimTile> tiles = TilesOf(type);
  sizes.reserve(tiles.size());
  for (const DimTile& dim_tile : tiles) {
    sizes.push_back(dim_tile.size);
  }
  return sizes;
}

SmallVector<SymbolicExpr> OpTile::strides(DimTileType type) const {
  SmallVector<SymbolicExpr> strides;
  llvm::ArrayRef<DimTile> tiles = TilesOf(type);
  strides.reserve(tiles.size());
  for (const DimTile& dim_tile : tiles) {
    strides.push_back(dim_tile.stride);
  }
  return strides;
}

SmallVector<SymbolicExpr> OpTile::upper_bounds(DimTileType type) const {
  SmallVector<SymbolicExpr> upper_bounds;
  llvm::ArrayRef<DimTile> tiles = TilesOf(type);
  upper_bounds.reserve(tiles.size());
  for (const DimTile& dim_tile : tiles) {
    upper_bounds.push_back(dim_tile.upper_bound);
  }
  return upper_bounds;
}

SmallVector<VariableID> OpTile::GetWindowDimIds() const {
  SmallVector<VariableID> active;
  for (const TilingSpace::DimensionInfo& dim : tiling_space_->dimensions()) {
    if (dim.type != TilingSpace::DimensionSemantics::kWindowIndex) {
      continue;
    }
    VariableID var_id = dim.id.value();
    if (DependsOnVariables({var_id})) {
      active.push_back(var_id);
    }
  }
  return active;
}

bool OpTile::HasWindowDims() const { return !GetWindowDimIds().empty(); }

SmallVector<VariableID> OpTile::GetIndexTensorRTVarIds() const {
  SmallVector<VariableID> active;
  const int64_t num_dims = tiling_space_->num_dimensions();
  for (const TilingSpace::RTVarInfo& rt_var : tiling_space_->rt_vars()) {
    if (!rt_var.is_index_tensor()) {
      continue;
    }
    VariableID var_id = GetSymbolVariableId(num_dims + rt_var.id);
    for (const DimTile& dim_tile : dim_tiles_) {
      if (dim_tile.DependsOnVariable(var_id)) {
        active.push_back(var_id);
        break;
      }
    }
  }
  return active;
}

bool OpTile::HasIndexTensorRTVars() const {
  return !GetIndexTensorRTVarIds().empty();
}
absl::StatusOr<llvm::SmallVector<int64_t>> OpTile::GetStaticTileSizes() const {
  return ConvertSymbolicExprsToInts(sizes());
}

absl::StatusOr<llvm::SmallVector<int64_t>> OpTile::GetStaticTileStrides()
    const {
  return ConvertSymbolicExprsToInts(strides());
}

void OpTile::Replace(const llvm::DenseMap<SymbolicExpr, SymbolicExpr>& map) {
  for (DimTile& dim_tile : llvm::concat<DimTile>(dim_tiles_, replica_ids_)) {
    dim_tile.offset = dim_tile.offset.Replace(map);
    dim_tile.size = dim_tile.size.Replace(map);
    dim_tile.stride = dim_tile.stride.Replace(map);
    dim_tile.upper_bound = dim_tile.upper_bound.Replace(map);
  }
  auto old_constraints = std::move(constraints_);
  constraints_.clear();
  for (const auto& [expr, range] : old_constraints) {
    AddConstraint(expr.Replace(map), range);
  }
}

bool OpTile::DependsOnVariables(llvm::ArrayRef<VariableID> variables) const {
  for (const DimTile& dim_tile :
       llvm::concat<const DimTile>(dim_tiles_, replica_ids_)) {
    if (dim_tile.DependsOnVariables(variables)) {
      return true;
    }
  }
  for (const auto& [expr, range] : constraints_) {
    for (VariableID var : variables) {
      if (expr.IsFunctionOfVariable(var)) {
        return true;
      }
    }
  }
  return false;
}

void SimplifyDimTiles(
    llvm::ArrayRef<llvm::MutableArrayRef<DimTile>> dim_tile_groups,
    const TilingSpace& space,
    llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints) {
  int64_t total_dim_tiles = 0;
  for (const auto& group : dim_tile_groups) {
    total_dim_tiles += group.size();
  }
  if (total_dim_tiles == 0) {
    return;
  }
  llvm::SmallVector<SymbolicExpr> expressions;
  expressions.reserve(total_dim_tiles * 4);
  for (auto& group : dim_tile_groups) {
    for (DimTile& dim_tile : group) {
      expressions.push_back(dim_tile.offset);
      expressions.push_back(dim_tile.size);
      expressions.push_back(dim_tile.stride);
      expressions.push_back(dim_tile.upper_bound);
    }
  }
  TilingSpace::SimplificationResult result =
      space.SimplifyExpressions(expressions, constraints);
  int idx = 0;
  for (auto& group : dim_tile_groups) {
    for (DimTile& dim_tile : group) {
      // TODO(b/565301234): mark the tile as unreachable when result is known
      // empty?
      if (!result.is_known_empty) {
        dim_tile.offset = result.expressions[idx++];
        dim_tile.size = result.expressions[idx++];
        dim_tile.stride = result.expressions[idx++];
        dim_tile.upper_bound = result.expressions[idx++];
      }
      if (dim_tile.stride.GetType() == SymbolicExprType::kConstant) {
        CHECK_GT(dim_tile.stride.GetValue(), 0) << dim_tile;
      }
      // A trivial tile accesses only a single element, so any stride is
      // equivalent to stride 1.
      if (dim_tile.size.GetType() == SymbolicExprType::kConstant &&
          dim_tile.size.GetValue() <= 1) {
        dim_tile.stride =
            CreateSymbolicConstant(1, dim_tile.stride.GetSymbolicExprContext());
      }
    }
  }
}

void SimplifyDimTiles(
    llvm::MutableArrayRef<DimTile> dim_tiles, const TilingSpace& space,
    llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints) {
  SimplifyDimTiles(
      llvm::ArrayRef<llvm::MutableArrayRef<DimTile>>(&dim_tiles, 1), space,
      constraints);
}

void DimTile::Simplify(
    const TilingSpace& space,
    llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints) {
  SimplifyDimTiles(*this, space, constraints);
}

void OpTile::Simplify() {
  SimplifyDimTiles({dim_tiles_, replica_ids_}, *tiling_space_, constraints_);
}

void OpTile::AddConstraint(SymbolicExpr expr, Interval range) {
  auto it = llvm::find_if(constraints_,
                          [&](const auto& c) { return c.first == expr; });
  if (it != constraints_.end()) {
    it->second = it->second.Intersect(range);
  } else {
    constraints_.emplace_back(expr, range);
  }
}

OpTile OpTile::CloneWithNewDims(
    llvm::SmallVector<DimTile> new_dim_tiles) const {
  return OpTile{*tiling_space_, std::move(new_dim_tiles), replica_ids_,
                constraints_};
}

OpTile OpTile::CloneWithNewTilingSpace(const TilingSpace& new_space) const {
  return OpTile(new_space, dim_tiles_, replica_ids_, constraints_);
}

}  // namespace xla
