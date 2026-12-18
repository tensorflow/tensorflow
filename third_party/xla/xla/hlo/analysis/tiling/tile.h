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

#ifndef XLA_HLO_ANALYSIS_TILING_TILE_H_
#define XLA_HLO_ANALYSIS_TILING_TILE_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ostream>
#include <string>
#include <utility>

#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LLVM.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"

namespace xla {

// Tiled dimension ID within tiling space. Separate type for safety to not
// confuse dimension ID in the tiling space with e.g. position of dimension
// in HLO op etc.
class TiledDimId {
 public:
  constexpr explicit TiledDimId(int64_t value) : value_(value) {}
  constexpr int64_t value() const { return value_; }

  template <typename H>
  friend H AbslHashValue(H h, const TiledDimId& i) {
    return H::combine(std::move(h), i.value_);
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const TiledDimId& id) {
    absl::Format(&sink, "%v", id.value());
  }

  friend constexpr bool operator==(TiledDimId lhs, TiledDimId rhs) = default;

 private:
  int64_t value_;
};

inline std::ostream& operator<<(std::ostream& os, TiledDimId id) {
  return os << id.value();
}

class TilingSpace;

// Tiling of a single dimension.
//
// Offsets, sizes and strides define the slice of the tensor dimension. Upper
// bounds set the range [0, upper_bound), values outside of this range are
// masked.
//
// Expressions for offset, size, stride and upper bound are SymbolicExpr
// functions over variables defined by TilingSpace. For a TilingSpace with
// D = num_dimensions() (all parallel, sequential, and replica dimensions in
// TilingSpace::dimensions() order), R = num_rt_vars(), and
// M = num_multi_tile_vars(), the flat variable IDs are laid out as:
//   - [0, D)                   dimensions: tile IDs (tid_0 .. tid_{D-1})
//   - [D, 2*D)                 symbols:    tile sizes (ts_0 .. ts_{D-1})
//   - [2*D, 2*D + R)           symbols:    runtime variables (rt_0 .. rt_{R-1})
//   - [2*D + R, 2*D + R + M)   symbols:    multi-tile vars (mt_0 .. mt_{M-1})
//
// After TilingSpace::AssignTileSizes, tile-size symbols are replaced with
// constants.
//
// Example: a fusion with a 2D dot (parallel dims M, N; sequential contracting
// dim K) and one dynamic-slice offset (rt_0) has D = 3, R = 1:
//   - variable IDs 0, 1, 2: tid_0 (M), tid_1 (N), tid_2 (K)
//   - variable IDs 3, 4, 5: ts_0 (M),  ts_1 (N),  ts_2 (K)
//   - variable ID  6:       rt_0 (dynamic-slice offset)
struct DimTile {
  friend bool operator==(const DimTile&, const DimTile&) = default;

  SymbolicExpr offset;
  SymbolicExpr size;
  // Stride between consecutive elements in the tile. Always positive.
  SymbolicExpr stride;
  // The masking condition of the upper bound can be written as:
  // dimension_index < upper_bounds(tile IDs)[tile sizes]{runtime variables}
  //
  // In most of the cases, the upper bounds will coincide with the shape of the
  // tensor from which the tile is extracted. One example when upper bound does
  // not match the shape is a reshape:
  //
  // output = s32[2, 17] reshape (s32[34] input)
  //
  // If we propagate the `output` Tile with the tile size of first
  // dimension equal to 1
  //
  // (tid0, tid1)[ts1] -> offsets [tid0, tid1 * ts1]
  //                      sizes [1, ts1]
  //                      strides [1, 1]
  //                      upper bounds [2, 17]
  //
  // then for to the `input` instruction we will get a stricter upper bound
  //
  // (tid0, tid1)[ts1] -> offsets [17 * tid0 + tid1 * ts1]
  //                      sizes [ts1]
  //                      strides [1]
  //                      upper bounds [17 * tid0]
  SymbolicExpr upper_bound;

  // Simplify expressions inside the DimTile using the actual dimension and
  // symbol bounds.
  void Simplify(
      const TilingSpace& space,
      llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints = {});

  // Returns true if any expression in this DimTile depends on `var`.
  bool DependsOnVariable(VariableID var) const;

  // Returns true if any expression in this DimTile depends on any variable in
  // `variables`.
  bool DependsOnVariables(llvm::ArrayRef<VariableID> variables) const;

  std::string ToString() const;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const DimTile& dim_tile) {
    sink.Append(dim_tile.ToString());
  }
};

template <typename H>
H AbslHashValue(H h, const DimTile& dim_tile) {
  llvm::hash_code dim_tile_hash = llvm::hash_combine(
      dim_tile.offset, dim_tile.size, dim_tile.stride, dim_tile.upper_bound);
  return H::combine(std::move(h), static_cast<size_t>(dim_tile_hash));
}

// Simplifies groups of DimTiles using the dimension and symbol bounds of the
// given tiling space.
void SimplifyDimTiles(
    llvm::ArrayRef<llvm::MutableArrayRef<DimTile>> dim_tile_groups,
    const TilingSpace& space,
    llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints = {});

// Simplifies a list of DimTiles using the dimension and symbol bounds of the
// given tiling space.
void SimplifyDimTiles(
    llvm::MutableArrayRef<DimTile> dim_tiles, const TilingSpace& space,
    llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints = {});

// Tile is a collection of tilings for every dimension of output tensor
// of an HLO instruction. TiledHloInstruction associates a Tile
// with an HLO instruction.
class OpTile {
  // Differentiate between dimensions and replica IDs.
  enum class DimTileType { kSpatial, kReplicaId };

 public:
  OpTile(const TilingSpace& tiling_space, llvm::SmallVector<DimTile> dim_tiles,
         llvm::SmallVector<DimTile> replica_ids = {},
         llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints = {});

  OpTile(const TilingSpace& tiling_space, llvm::ArrayRef<SymbolicExpr> offsets,
         llvm::ArrayRef<SymbolicExpr> sizes,
         llvm::ArrayRef<SymbolicExpr> strides,
         llvm::ArrayRef<SymbolicExpr> upper_bounds);

  std::string ToString(bool print_variables = true) const;

  llvm::SmallVector<SymbolicExpr> offsets(
      DimTileType type = DimTileType::kSpatial) const;
  llvm::SmallVector<SymbolicExpr> sizes(
      DimTileType type = DimTileType::kSpatial) const;
  llvm::SmallVector<SymbolicExpr> strides(
      DimTileType type = DimTileType::kSpatial) const;
  llvm::SmallVector<SymbolicExpr> upper_bounds(
      DimTileType type = DimTileType::kSpatial) const;
  llvm::ArrayRef<DimTile> dim_tiles() const { return dim_tiles_; }
  llvm::ArrayRef<DimTile> replica_ids() const { return replica_ids_; }
  llvm::ArrayRef<DimTile> TilesOf(DimTileType type) const {
    return type == DimTileType::kSpatial ? dim_tiles_ : replica_ids_;
  }
  int64_t num_dim_tiles() const { return dim_tiles_.size(); }
  int64_t num_replica_ids() const { return replica_ids_.size(); }

  // Returns the canonical ordered list of flat VariableIDs for direct
  // multi-tile variables (`2*D + R + mt_id`) referenced by this tile (including
  // `dim_tiles_`, `replica_ids_`, and `constraints_`) in `multi_tile_vars_`
  // order.
  llvm::SmallVector<VariableID> GetMultiTileVarIds() const;
  bool is_multi_tile() const;

  // Returns the canonical ordered list of flat VariableIDs for index-tensor
  // RTVars (`2*D + rt_id`) referenced by `dim_tiles_` in `rt_vars_` order.
  llvm::SmallVector<VariableID> GetIndexTensorRTVarIds() const;
  bool HasIndexTensorRTVars() const;
  absl::StatusOr<llvm::SmallVector<int64_t>> GetStaticTileSizes() const;
  absl::StatusOr<llvm::SmallVector<int64_t>> GetStaticTileStrides() const;

  const TilingSpace& tiling_space() const { return *tiling_space_; }
  mlir::MLIRContext* mlir_context() const;

  // Replace tiling expressions with the given map.
  void Replace(const llvm::DenseMap<SymbolicExpr, SymbolicExpr>& map);

  // Returns true if any of the tile expressions (including constraints) uses
  // any of the given variables (tile IDs, tile sizes, runtime variables).
  bool DependsOnVariables(llvm::ArrayRef<VariableID> variables) const;

  // Simplify expressions inside the tile using actual dimension and symbol
  // bounds.
  void Simplify();

  // Constraints on the tiling space variables (tile IDs, tile sizes and
  // runtime variables) that hold for this tile, e.g. the range of the offset
  // that selects a particular operand of a concatenate.
  llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints() const {
    return constraints_;
  }
  int64_t num_constraints() const { return constraints_.size(); }

  void AddConstraint(SymbolicExpr expr, Interval range);

  // Clone the tile with new dim tiles.
  // When we are propagating a tile to an input, we need to adjust the offsets
  // and upper bounds according to the input. The other fields (including
  // replica IDs and constraints) are copied from the original tile.
  OpTile CloneWithNewDims(llvm::SmallVector<DimTile> new_dim_tiles) const;

  // Creates a copy of the tile associated with a new tiling space.
  OpTile CloneWithNewTilingSpace(const TilingSpace& new_space) const;

  friend bool operator==(const OpTile&, const OpTile&) = default;

  // This allows GUnit to print the tile.
  template <typename Sink>
  friend void AbslStringify(Sink& sink, const OpTile& tile) {
    sink.Append(tile.ToString());
  }

 private:
  const TilingSpace* tiling_space_;
  llvm::SmallVector<DimTile> dim_tiles_;
  // Keep replica IDs separate from the dim tiles since it does not correspond
  // to a specific dimension on the tile. Propagating a tile to an input may add
  // a replica ID, but does not change the number of dimensions so propagation
  // for ops that don't have replica IDs stays the same.
  llvm::SmallVector<DimTile> replica_ids_;
  llvm::SmallVector<std::pair<SymbolicExpr, Interval>, 2> constraints_;
};

template <typename H>
H AbslHashValue(H h, const OpTile& tile) {
  h = H::combine(std::move(h), &tile.tiling_space());
  for (const DimTile& dim_tile :
       llvm::concat<const DimTile>(tile.dim_tiles(), tile.replica_ids())) {
    h = H::combine(std::move(h), dim_tile);
  }
  for (const auto& [expr, interval] : tile.constraints()) {
    h = H::combine(std::move(h), expr, interval);
  }
  return h;
}

// Returns a DimTile that covers the entire dimension with a single power of 2
// sized tile, i.e. offset 0, size = next_power_of_2(dim_size), stride 1,
// upper_bound = dim_size.
DimTile GetFullDimTile(int64_t dim_size, mlir::MLIRContext* ctx);

// Returns a DimTile that covers the entire dimension, i.e.
//  offset = SymbolicDimExpr(id) * SymbolicSymbolExpr(id),
//  size = SymbolicVariable(id), stride 1, upper_bound = dim_size.
DimTile GetDefaultDimTile(TiledDimId id, SymbolicExpr tile_size,
                          int64_t dim_size);

// Converts a `Tile` symbolic expression (flat variable IDs are laid out
// as [tid_0..tid_{D-1}, ts_0..ts_{D-1}, rt_0..rt_{R-1}] with D =
// `tiling_space.num_dimensions()`) into a tile-size expression with 0-based
// variable IDs `0..D-1` matching `DimensionInfo::id`, as expected by
// `TilingSpace::AddConstraint`.
//
// Returns `std::nullopt` if `expr` is null or depends on any variable other
// than tile sizes (i.e. tile IDs or runtime variables).
std::optional<SymbolicExpr> ConvertTileExprToTileSizeExpr(
    SymbolicExpr expr, const TilingSpace& tiling_space);

}  // namespace xla

#endif  // XLA_HLO_ANALYSIS_TILING_TILE_H_
