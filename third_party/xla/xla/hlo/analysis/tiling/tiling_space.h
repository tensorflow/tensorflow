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

#ifndef XLA_HLO_ANALYSIS_TILING_TILING_SPACE_H_
#define XLA_HLO_ANALYSIS_TILING_TILING_SPACE_H_

#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/tiling/constraint_expression.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape.h"

namespace xla {

// Scan dimensions up to this size are covered by a single row-local tile
// without a sequential loop; PriorityFusion relies on this invariant to fuse
// arbitrary row-wise producers (such as a softmax) into the scan fusion.
inline constexpr int64_t kMaxRowLocalScanDimSize = 128;

// TilingSpace holds information about all tiling parameters of a fusion.
//
// It defines symbolic tiles for the fusion roots as symbolic expressions and
// constraints of possible tile "variables":
// * parallel dimensions - output dimensions of the fusion;
// * sequential dimensions - contraction/reduction dimensions of operations in
//   the fusion;
// * runtime variables - for example, offsets of the dynamic slices.
//
// This information allows us later to explore the space of all possible tilings
// and assign concrete tilings for every instruction of the fusion with
// TilePropagation.
class TilingSpace {
 public:
  TilingSpace() = default;
  // Constructs a tiling space bound to `symbolic_expr_context` (which must
  // outlive this space).
  explicit TilingSpace(SymbolicExprContext* absl_nonnull symbolic_expr_context);
  // Constructs a tiling space bound to `mlir_context` (which must outlive this
  // space) and registers symbolic expression storage on it.
  explicit TilingSpace(mlir::MLIRContext* absl_nonnull mlir_context);

  // Disable copy constructor and assignment to prevent dangling pointers
  // inside hlo_to_dimension_.
  TilingSpace(const TilingSpace&) = delete;
  TilingSpace& operator=(const TilingSpace&) = delete;

  enum class DimensionSemantics {
    kParallel,
    kSequential,
    kReplica,
    kWindowIndex,
  };
  enum class PeerIndexing {
    // Each peer owns a contiguous shard of the root dimension; the root tile
    // offset strides across shards (`tid * ts * R + rid * ts`), e.g.
    // reduce-scatter.
    kStridedWithinShard,
    // Each peer owns a separate output buffer; the root tile covers a single
    // shard (`[0, dim_size / R)`), e.g. two-shot all-gather.
    kPerPeerBuffer,
  };
  struct PeerDimInfo {
    TiledDimId dim_id;
    PeerIndexing mode;
  };
  struct DimensionInfo {
    // Unique ID for the dimension within the tiling space.
    TiledDimId id;

    // Size of the dimension (non-negative, >= 0).
    int64_t dimension_size;

    // Type of the dimension.
    DimensionSemantics type;

    // HLO instruction that defines (introduces) the dimension. For example
    // fusion root instruction defines the parallel dimensions. Dot/reduce
    // defines the sequential (contraction) dimensions.
    const HloInstruction* hlo;

    // Index into the ordered list of dimensions of the HLO instruction `hlo`
    // that defines the dimension.
    // All dimensions in the HLO instruction are ordered as
    // [all parallel dims of the output, all reduction/contraction dims].
    //
    // Example, for `[a,b,c] = dot(lhs, rhs, lhs_contracting_dims={d,e}, ...)`.
    // The ordered list of dimensions is [a,b,c,d,e].
    int64_t dim_position;

    // Tile size for the dimension. Strictly positive (> 0) once set by
    // `AssignTileSizes`, even when `dimension_size` is 0.
    std::optional<int64_t> tile_size;

    // If this dimension is partitioned across peers, the associated `kReplica`
    // dimension and how peers index into the root.
    std::optional<PeerDimInfo> peer_dim;

    std::string ToString() const;
  };

  // Information about a runtime variable.
  // For example:
  //
  // off = s32[] parameter(0)
  // ds = dynamic-slice(tensor, off), ...
  //
  // `off = s32[] parameter(0)` instruction (`hlo`) defines the runtime
  // variable.
  // User's (dynamic-slice) semantics sets the `bounds` of possible values.
  //
  // If the same hlo is used as runtime variable multiple times, there will be
  // multiple entries in the `rt_vars_` with different IDs.
  //
  // RTVarInfo are accessed by (user_hlo, operand_id), in this case it is
  // (dynamic-slice, 1).
  //
  // For ragged_dot group sizes, `hlo` points to the group_sizes operand
  // (a rank-1 array).
  struct RTVarInfo {
    // Unique ID for the runtime variable within the tiling space.
    int64_t id;
    // Feasible bounds of the runtime variable.
    // The values outside of the bounds will be clamped.
    Interval bounds;
    // HLO instruction that defines the runtime variable.
    const HloInstruction* hlo;
    struct IndexVectorSlice {
      // Dimension of the indices tensor that holds the coordinate vector.
      int64_t dim;
      // Coordinate along `dim` that this runtime variable extracts
      // (e.g. 0 for `indices[:, 0]`, 1 for `indices[:, 1]`).
      int64_t index;
    };

    // For multi-tile index RTVars (gather `start_indices` or scatter
    // `scatter_indices`), identifies the slice along `index_vector_dim` of the
    // indices tensor. `std::nullopt` for scalar or non-multi-tile RTVars
    // (e.g. dynamic-slice, ragged-dot).
    std::optional<IndexVectorSlice> index_vector_slice;

    // Returns true if this RTVar represents a non-degenerate tensor of indices
    // (i.e. has an `index_vector_slice` and at least one non-index-vector
    // dimension).
    bool is_index_tensor() const;
  };

  // `anchor` must be null for multi-root fusions with independent outputs, and
  // otherwise null or a root in `fusion.GetRoots()` (not a `kTuple`
  // instruction; for `kTuple` roots, pass the unwrapped operand
  // `tuple->operand(i)`).
  // TODO(b/599284276): Use `anchor` to seed the tiling space instead of only
  // validating it.
  static absl::StatusOr<std::unique_ptr<TilingSpace>> Create(
      const HloFusionAdaptor& fusion, SymbolicExprContext* ctx,
      const HloInstruction* absl_nullable anchor = nullptr);
  static absl::StatusOr<std::unique_ptr<TilingSpace>> Create(
      const HloFusionAdaptor& fusion, mlir::MLIRContext* ctx,
      const HloInstruction* absl_nullable anchor = nullptr);

  // Creates an independent deep copy of the TilingSpace, with all internal
  // pointer maps and root tiles re-bound to the new instance.
  //
  // If `target_context` is null or matches this space's context, the copy
  // shares this space's context and symbolic expressions. Otherwise, the root
  // tiles are rebuilt in `target_context`, so that the copy is fully
  // independent of this space's context and can be tiled concurrently with it.
  //
  // REQUIRES: IsSymbolic() if `target_context` is a different context.
  std::unique_ptr<TilingSpace> Clone(
      SymbolicExprContext* absl_nullable target_context = nullptr) const;
  std::unique_ptr<TilingSpace> Clone(
      mlir::MLIRContext* absl_nullable target_context) const;

  std::string ToString() const;

  // Formats `expr` using this space's `tid_*`, `ts_*`, and `rt_*` variable
  // names (or `"null"` if `expr` is empty).
  std::string ToString(SymbolicExpr expr) const;

  // Returns `[tid_0..tid_{D-1}, ts_0..ts_{D-1}, rt_0..rt_{R-1}]`, where the
  // first `num_dimensions()` entries name dimension variables and the remaining
  // entries name symbol variables (0-based), for use with `xla::Print` /
  // `xla::ToString(expr, dim_names, sym_names)` after splitting at
  // `num_dimensions()`.
  llvm::SmallVector<std::string> GetVariableNames() const;

  // This allows GUnit to print the tile.
  template <typename Sink>
  friend void AbslStringify(Sink& sink, const TilingSpace& space) {
    sink.Append(space.ToString());
  }

  // Returns true if (`hlo`, `dim_position`) has an entry in the tiling space.
  bool HasDimension(const HloInstruction& hlo, int64_t dim_position) const;

  // Returns the dimension info for the given `hlo` and `dim_position`.
  // `dim_position` is the index into the ordered list of dimensions of the HLO
  // instruction `hlo` that defines the dimension. The dimension info must
  // exist.
  const DimensionInfo& GetDimensionInfo(const HloInstruction& hlo,
                                        int64_t dim_position) const;

  // Returns true if (`hlo`, `dim_position`) has a linked `kReplica` dimension
  // with `PeerIndexing::kPerPeerBuffer`.
  bool HasPerPeerBuffer(const HloInstruction& hlo, int64_t dim_position) const;

  // Returns the number of tiles along `dim` after tile sizes have been
  // assigned. For a dimension associated with a `peer_dim`, this is the
  // number of intra-peer tiles (`CeilOfRatio(dimension_size, tile_size * R)`).
  int64_t GetNumTiles(const DimensionInfo& dim) const;

  // Assigns tile sizes to the dimensions and checks if the constraints derived
  // from the operations are satisfied. That does NOT include backend-specific
  // constraints. Rejects non-positive tile sizes (`<= 0`), so on success every
  // dimension has `tile_size > 0` (even when `dimension_size` is 0).
  absl::Status AssignTileSizes(absl::Span<const int64_t> tile_sizes);

  // Expands `tile_sizes` (which omits `kReplica` and `kWindowIndex` dimensions,
  // matching `GetCandidateTilings` and `AssignTileSizes`) into a vector indexed
  // by `DimensionInfo::id` (`0 .. num_dimensions() - 1`), with `1` for
  // `kReplica` and `kWindowIndex` dimensions.
  llvm::SmallVector<int64_t, 4> ExpandTileSizes(
      absl::Span<const int64_t> tile_sizes) const;

  // Returns the runtime variable info for `hlo` that uses it, its `operand_id`,
  // and `index_vector_coord` (0 for scalar or single-index RTVars).
  std::optional<const RTVarInfo*> GetRTVarInfo(
      const HloInstruction& hlo, int64_t operand_id,
      int64_t index_vector_coord = 0) const;

  // Returns all runtime variable infos associated with `(hlo, operand_id)`
  // in registration order (multiple entries for multi-indexed gather/scatter).
  absl::Span<const RTVarInfo* const> GetRTVarInfos(const HloInstruction& hlo,
                                                   int64_t operand_id) const;

  // Returns the list of dimension info for the tiling space in the order they
  // were appended - in increasing order of dimension IDs.
  llvm::SmallVector<DimensionInfo, 4> dimensions() const {
    return llvm::to_vector(dimensions_);
  }

  // Returns the list of runtime variable info for the tiling space in the order
  // they were appended - in increasing order of runtime variable IDs.
  llvm::SmallVector<RTVarInfo, 4> rt_vars() const {
    return llvm::to_vector(rt_vars_);
  }

  // Adds a `constraint` into the tiling space's tile-size constraints.
  // Variable IDs in `constraint` are 0-based tile-size variables matching
  // `DimensionInfo::id` (i.e. `0 .. num_dimensions() - 1`).
  void AddConstraint(const ConstraintExpression& constraint);

  // Returns the conjunction of simplified, non-trivial tile-size constraint
  // factors. An empty span means the tiling space is unconstrained (always
  // satisfied).
  absl::Span<const ConstraintExpression> constraints() const {
    return constraints_;
  }

  // Returns true if assigning `tile_sizes` (in the same order as
  // `AssignTileSizes`, excluding `kReplica` and `kWindowIndex` dimensions)
  // satisfies all `constraints_`.
  bool IsSatisfiedBy(absl::Span<const int64_t> tile_sizes) const;

  SymbolicExprContext* absl_nullable symbolic_expr_context() const {
    return symbolic_expr_context_;
  }
  mlir::MLIRContext* absl_nullable mlir_context() const;

  llvm::ArrayRef<OpTile> tiled_roots() const { return tiled_roots_; }

  int64_t num_dimensions() const { return dimensions_.size(); }
  int64_t num_parallel_dimensions() const;
  int64_t num_sequential_dimensions() const;
  int64_t num_rt_vars() const { return rt_vars_.size(); }

  void AppendDimension(const HloInstruction* hlo, int64_t dim_position,
                       int64_t dim_size, DimensionSemantics dim_type);

  // Registers a runtime variable associated with (`hlo`, `operand_id`).
  // `rt_var` is the HLO instruction whose value is the runtime variable.
  // `upper_bound` is a compile-time upper bound on the variable's value.
  void AppendRTVar(const HloInstruction* hlo, int64_t operand_id,
                   const HloInstruction* rt_var, int64_t upper_bound,
                   std::optional<RTVarInfo::IndexVectorSlice>
                       index_vector_slice = std::nullopt);

  // Appends a root tile to this tiling space.
  // REQUIRES: `&root_tile.tiling_space() == this`.
  void AppendRootTile(OpTile root_tile);

  bool IsSymbolic() const { return is_symbolic_; }

  // Returns true if `hlo` is a tuple-producing instruction tiled with one
  // distinct tile per output (consumed through `get-tuple-element`), rather
  // than the same tile for every output (such as variadic `reduce`).
  bool HasPerOutputTiles(const HloInstructionAdaptor& hlo) const;

  // Returns true if the tiling space contains a tuple-producing instruction
  // tiled with one distinct tile per output.
  bool HasPerOutputTiles() const;

  // Result of `SimplifyExpressions`.
  // TODO(b/565301234): follow up: we can also return simplified constraint
  // intervals but that requires extracting them from IndexingMap properly,
  // as it sometimes converts them to dimension constraints.
  struct SimplificationResult {
    // Simplified expressions. If `is_known_empty` is true, the expressions are
    // returned as is.
    llvm::SmallVector<SymbolicExpr> expressions;
    // True if the constraints are infeasible for the current tiling space
    // bounds, i.e. there is no assignment of the variables under which the
    // expressions are evaluated.
    bool is_known_empty = false;
  };

  // Builds an `IndexingMap` over `expressions` using the cached concrete
  // dimension, tile-size, and runtime-variable bounds of this tiling space.
  // Requires `!IsSymbolic()`.
  IndexingMap BuildIndexingMap(
      llvm::ArrayRef<SymbolicExpr> expressions,
      llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints = {}) const;

  // Simplifies expressions using actual dimension and symbol bounds
  // based on the assigned tile sizes and runtime variable bounds.
  SimplificationResult SimplifyExpressions(
      const llvm::SmallVector<SymbolicExpr>& expressions,
      llvm::ArrayRef<std::pair<SymbolicExpr, Interval>> constraints = {}) const;

  using TileSizesForDimFn =
      absl::FunctionRef<absl::StatusOr<std::vector<int64_t>>(
          const DimensionInfo&)>;

  // Returns the list of candidate tilings for the tiling space that pass
  // constraints, using `get_tile_sizes_for_dim` to obtain the candidate tile
  // sizes for each dimension. `get_tile_sizes_for_dim` does not need to return
  // only valid tile sizes.
  //
  // Each result satisfies the tiling space's constraints, but is not guaranteed
  // to be accepted by `TiledHloComputation::Tile()`.
  absl::StatusOr<std::vector<llvm::SmallVector<int64_t, 4>>>
  GetCandidateTilings(TileSizesForDimFn get_tile_sizes_for_dim) const;

  // Overload of `GetCandidateTilings` that enumerates all power-of-two tile
  // sizes up to the dimension size for each dimension.
  absl::StatusOr<std::vector<llvm::SmallVector<int64_t, 4>>>
  GetCandidateTilings() const;

 private:
  absl::Status InitializeDimensions(
      absl::Span<const HloInstructionAdaptor> roots);
  absl::Status InitializeDimensionsForSameShapeMultiOutputFusion(
      absl::Span<const HloInstructionAdaptor> roots);

  void ProcessDotLike(const HloInstruction& hlo);
  void ProcessReduce(const HloInstruction& hlo);
  void ProcessReduceWindow(const HloInstruction& hlo);
  // Registers a `kReplica` dimension per output and links it to `peer_dim`.
  absl::Status AddReplicaDimensions(const HloInstruction& hlo, int64_t peer_dim,
                                    PeerIndexing mode);
  // Marks the scan dimension as sequential; fails if it cannot be located.
  absl::Status ProcessScan(const HloInstruction& hlo);
  void ProcessDynamicIndex(const HloInstruction& hlo);
  absl::Status ProcessGather(const HloInstruction& hlo);
  absl::Status ProcessScatter(const HloInstruction& hlo);
  void ProcessGetTupleElement(const HloInstruction& hlo);
  // Propagates dimensions to the operands of an elementwise instruction, also
  // across the producer-consumer fusion boundary, so that a scan in the
  // producer finds its dimension below an elementwise epilogue in the consumer.
  void ProcessElementwise(const HloInstructionAdaptor& adaptor);
  // Registers the sequential dimensions and RTVars for a kRaggedDot
  // instruction.  Handles kRaggedNonContracting (G is a kSequential outer
  // loop) and kRaggedContracting (G is kParallel, M is kSequential).
  void ProcessRaggedDot(const HloInstruction& hlo);
  absl::Status ProcessInstruction(const HloInstruction& hlo);

  // Initializes cached indexing map variables. This is necessary to allow
  // building indexing maps during simplification.
  void InitSimplificationIndexing();

  // Returns the default symbolic tile, in this space's context, for the root
  // dimension `dim_info` of size `dim_size`.
  DimTile GetDefaultRootDimTile(const DimensionInfo& dim_info,
                                int64_t dim_size) const;

  // Returns true if no tile-size constraints have been added (constraints are
  // always satisfied).
  bool IsUnconstrained() const { return constraints_.empty(); }

  // Returns true if `constraints_` can never be satisfied.
  bool IsKnownUnsatisfiable() const {
    return !constraints_.empty() && !constraints_[0].is_satisfiable();
  }

  // Maps from (hlo, dim_position) to the dimension info.
  absl::flat_hash_map<std::pair<const HloInstruction*, int64_t>,
                      const DimensionInfo*>
      hlo_to_dimension_;
  // The deque is used to guarantee the pointer stability.
  std::deque<DimensionInfo> dimensions_;

  // Maps from (hlo, operand_id) to the runtime variable infos (multiple for
  // multi-indexed gather/scatter operands).
  absl::flat_hash_map<std::pair<const HloInstruction*, int64_t>,
                      llvm::SmallVector<const RTVarInfo*, 1>>
      hlo_to_rt_var_;
  // The deque is used to guarantee the pointer stability.
  std::deque<RTVarInfo> rt_vars_;

  // Symbolic tiles for the fusion roots.
  // For tuple roots, there will be one tile per tuple element. Otherwise,
  // there will be only one symbolic tile.
  llvm::SmallVector<OpTile, 2> tiled_roots_;

  // Conjunction of independent `ConstraintExpression`s for tile sizes.
  // Storing a conjunction of `ConstraintExpression`s avoids the exponential
  // blow-up of converting repeated `AND`s to DNF inside a single
  // `ConstraintExpression`.
  // Uses 0-based variable IDs matching `DimensionInfo::id`
  // (`0 .. num_dimensions() - 1`).
  //
  // Invariants maintained by `AddConstraint`:
  // - Empty means unconstrained (always satisfied).
  // - If any added factor or the merged single-clause factor simplifies to
  //   unsatisfiable, the entire vector is replaced by a single sentinel
  //   element `{ConstraintExpression::GetUnsatisfiable()}`.
  // - Otherwise, every entry is simplified and non-trivial. All single-clause
  //   factors are merged into `constraints_[0]` (when present) so intervals
  //   on the same expression intersect and cheap single-clause checks run
  //   first; multi-clause factors follow.
  llvm::SmallVector<ConstraintExpression, 4> constraints_;

  SymbolicExprContext* absl_nullable symbolic_expr_context_ = nullptr;

  // Whether the tiling space is symbolic.
  bool is_symbolic_ = true;

  // Cached variables for building actual indexing maps during simplification.
  // These are populated by AssignTileSizes.
  std::vector<IndexingMap::Variable> dim_vars_indexing_;
  std::vector<IndexingMap::Variable> range_vars_indexing_;
  std::vector<IndexingMap::Variable> rt_vars_indexing_;
};

// If the shape is a tuple, return the shape at the given index.
// Otherwise, return the shape itself.
const Shape& GetFirstShape(const HloInstruction* instr, int64_t index = 0);

// Returns true if `hlo` is a tuple-producing instruction whose outputs are
// computed together from all operands, so that all of them have to be tiled
// with the same tile.
//
// Currently variadic reduce and variadic scatter qualify.
bool HasUniformOutputTiles(const HloInstruction& hlo);

// Returns the position of the first dimension of result `result_index` in the
// ordered list of dimensions of `hlo`. For an instruction with independent
// outputs, the dimensions of all results are laid out back to back: result k
// starts at the sum of the ranks of results 0..k-1.
int64_t GetResultDimensionOffset(const HloInstruction& hlo,
                                 int64_t result_index);

// Returns a symbol replacement map to set concrete tile sizes.
llvm::DenseMap<SymbolicExpr, SymbolicExpr> GetTileSizeReplacementMap(
    const TilingSpace& tiling_space);

// Returns the power-of-two tile sizes in `[min_tile_size, dim_size)` that
// are at most `max_tile_size`, plus `max(dim_size, 1)`.
absl::StatusOr<std::vector<int64_t>> GetPowerOf2TileSizesInRange(
    int64_t dim_size, int64_t min_tile_size = 1,
    int64_t max_tile_size = std::numeric_limits<int64_t>::max());

}  // namespace xla

#endif  // XLA_HLO_ANALYSIS_TILING_TILING_SPACE_H_
