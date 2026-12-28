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

#include "xla/hlo/analysis/tiling/scheduling.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing/symbolic_map_serialization.h"
#include "xla/hlo/analysis/indexing_analysis.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/analysis/tiling/tiling_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/overflow_util.h"
#include "xla/permutation_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {

namespace {

absl::StatusOr<int64_t> CheckedMultiply(int64_t a, int64_t b) {
  auto [product, overflow] = OverflowSafeMultiply(a, b);
  if (overflow) {
    if (a < 0 || b < 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Expected non-negative tile counts, got %d and %d.", a, b));
    }
    return absl::InvalidArgumentError(absl::StrFormat(
        "Tile count overflows int64_t when multiplying %d and %d.", a, b));
  }
  return product;
}

// Multiplies right-to-left to match `ComputeStrides` suffix products used by
// `DelinearizeIndex`.
absl::StatusOr<int64_t> CheckedProduct(absl::Span<const int64_t> values) {
  int64_t product = 1;
  for (int64_t value : llvm::reverse(values)) {
    ABSL_ASSIGN_OR_RETURN(product, CheckedMultiply(product, value));
  }
  return product;
}

// Computes the parallel-dimensions permutation for the ragged non-contracting
// case.
//
// kRaggedNonContracting: output is (M_total, N).  G and K are kSequential,
//   so M and N are the only two kParallel dims.
//   Use M_total/G as a static estimate of per-group M (M_avg).
//   If M_avg < N → LHS activation tiles are smaller → traverse N slowly.
llvm::SmallVector<int64_t> GetRaggedNonContractingPermutation(
    const HloInstruction& root, const TilingSpace& tiling_space,
    const DotDimensionNumbers& dot_dims, int64_t num_parallel_dims,
    int64_t M_avg) {
  // kRaggedNonContracting: parallel dims are M (output dim num_batch) and N
  // (output dim num_batch+1).  The M parallel dim covers M_total tokens,
  // but each group only uses M_avg rows on average.  Compare M_avg
  // (≈ per-group LHS non-contracting size) against N (fixed RHS
  // non-contracting size).
  const int64_t num_batch = dot_dims.lhs_batch_dimensions_size();
  // N is at output position num_batch+1 (after batch dims and M).
  if (M_avg >= root.shape().dimensions(num_batch + 1)) {
    return {};  // LHS not smaller; no swap beneficial.
  }
  // M is at output dim num_batch, N is at output dim num_batch+1.
  const TilingSpace::DimensionInfo& m_dim_info =
      tiling_space.GetDimensionInfo(root, num_batch);
  const TilingSpace::DimensionInfo& n_dim_info =
      tiling_space.GetDimensionInfo(root, num_batch + 1);
  if (m_dim_info.type != TilingSpace::DimensionSemantics::kParallel ||
      n_dim_info.type != TilingSpace::DimensionSemantics::kParallel) {
    return {};
  }
  llvm::SmallVector<int64_t> permutation(num_parallel_dims);
  std::iota(permutation.begin(), permutation.end(), 0);
  std::swap(permutation[m_dim_info.id.value()],
            permutation[n_dim_info.id.value()]);
  return permutation;
}

// Computes the parallel-dimensions permutation for the ragged contracting case.
//
// kRaggedContracting: output is (G, K, N).  G, K, N are all kParallel.
//   The ragged accumulation dimension (M) is kSequential.
//   Apply the same heuristic to the K/N pair (treating K like M in the
//   regular dot case):
//   Use M_total/G as estimate for per-group activation rows (M_avg).
//   If M_avg * K < K * N, i.e., M_avg < N → swap K and N traversal order.
llvm::SmallVector<int64_t> GetRaggedContractingPermutation(
    const HloInstruction& root, const TilingSpace& tiling_space,
    const DotDimensionNumbers& dot_dims, int64_t num_parallel_dims,
    int64_t M_avg) {
  // kRaggedContracting: parallel dims are G (output dim 0), K (output dim
  // 1), N (output dim 2).  Apply the M/N-like heuristic to K vs N:
  // M_avg is the average number of contracting elements per group; if it
  // is small, the per-tile LHS slice (M_avg × K) is smaller than the
  // per-tile RHS slice (M_avg × N), so traverse N more slowly.
  const int64_t num_batch = dot_dims.lhs_batch_dimensions_size();
  // Output ordering: [G, batch..., K (lhs_nc), N (rhs_nc)].
  const int64_t k_output_dim = 1 + num_batch;
  const int64_t n_output_dim = k_output_dim + 1;

  if (n_output_dim >= root.shape().dimensions().size()) {
    return {};
  }
  if (M_avg >= root.shape().dimensions(n_output_dim)) {
    return {};  // Per-group LHS not smaller; no swap beneficial.
  }

  const TilingSpace::DimensionInfo& k_dim_info =
      tiling_space.GetDimensionInfo(root, k_output_dim);
  const TilingSpace::DimensionInfo& n_dim_info =
      tiling_space.GetDimensionInfo(root, n_output_dim);
  if (k_dim_info.type != TilingSpace::DimensionSemantics::kParallel ||
      n_dim_info.type != TilingSpace::DimensionSemantics::kParallel) {
    return {};
  }
  // Compute the parallel-position index (rank among kParallel dims only)
  // for K and N.  We must NOT use the global dimension IDs here because
  // the permutation has size num_parallel_dims, but G's global ID is 0,
  // which shifts K to global ID 1 and N to global ID 2.  Using global IDs
  // directly would index the permutation out of bounds.
  int64_t k_parallel_pos = -1, n_parallel_pos = -1;
  {
    int64_t pos = 0;
    for (const auto& d : tiling_space.dimensions()) {
      if (d.type == TilingSpace::DimensionSemantics::kParallel) {
        if (d.id == k_dim_info.id) {
          k_parallel_pos = pos;
        }
        if (d.id == n_dim_info.id) {
          n_parallel_pos = pos;
        }
        ++pos;
      }
    }
  }
  if (k_parallel_pos < 0 || n_parallel_pos < 0 ||
      k_parallel_pos >= num_parallel_dims ||
      n_parallel_pos >= num_parallel_dims) {
    return {};  // safety check
  }
  llvm::SmallVector<int64_t> permutation(num_parallel_dims);
  std::iota(permutation.begin(), permutation.end(), 0);
  std::swap(permutation[k_parallel_pos], permutation[n_parallel_pos]);
  return permutation;
}

// Computes the parallel-dimensions permutation for a ragged dot.
//
// kRaggedNonContracting: output is (M_total, N).  G and K are kSequential,
//   so M and N are the only two kParallel dims.
//   Use M_total/G as a static estimate of per-group M (M_avg).
//   If M_avg < N → LHS activation tiles are smaller → traverse N slowly.
//
// kRaggedContracting: output is (G, K, N).  G, K, N are all kParallel.
//   The ragged accumulation dimension (M) is kSequential.
//   Apply the same heuristic to the K/N pair (treating K like M in the
//   regular dot case):
//   Use M_total/G as estimate for per-group activation rows (M_avg).
//   If M_avg * K < K * N, i.e., M_avg < N → swap K and N traversal order.
llvm::SmallVector<int64_t> GetRaggedDotPermutation(
    const HloInstruction& root, const TilingSpace& tiling_space,
    int64_t num_parallel_dims) {
  const auto* ragged_dot = Cast<HloRaggedDotInstruction>(&root);
  const RaggedDotDimensionNumbers& ragged_dims =
      ragged_dot->ragged_dot_dimension_numbers();
  const DotDimensionNumbers& dot_dims = ragged_dims.dot_dimension_numbers();

  const int64_t lhs_ragged_dim = ragged_dims.lhs_ragged_dimensions(0);
  const bool is_contracting =
      absl::c_count(dot_dims.lhs_contracting_dimensions(), lhs_ragged_dim) > 0;
  const bool is_batch =
      absl::c_count(dot_dims.lhs_batch_dimensions(), lhs_ragged_dim) > 0;
  if (is_batch) {
    return {};  // kRaggedBatch not yet implemented.
  }

  const Shape& lhs_shape = root.operand(0)->shape();
  const Shape& group_sizes_shape = root.operand(2)->shape();
  const int64_t M_total = lhs_shape.dimensions(lhs_ragged_dim);
  const int64_t G = group_sizes_shape.dimensions(0);
  const int64_t M_avg = M_total / std::max<int64_t>(G, 1);

  if (!is_contracting) {
    return GetRaggedNonContractingPermutation(root, tiling_space, dot_dims,
                                              num_parallel_dims, M_avg);
  }
  return GetRaggedContractingPermutation(root, tiling_space, dot_dims,
                                         num_parallel_dims, M_avg);
}

llvm::SmallVector<int64_t> GetParallelDimensionsPermutation(
    const TiledHloComputation& tiled_computation) {
  if (tiled_computation.roots().size() != 1) {
    return {};
  }

  const HloInstruction* root = tiled_computation.roots().front()->hlo();
  const TilingSpace& tiling_space = tiled_computation.tiling_space();
  int64_t num_parallel_dims = tiling_space.num_parallel_dimensions();
  if (num_parallel_dims < 2) {
    return {};
  }

  if (root->opcode() != HloOpcode::kDot &&
      root->opcode() != HloOpcode::kScaledDot &&
      root->opcode() != HloOpcode::kRaggedDot) {
    return {};
  }
  for (int64_t i = 0; i < root->shape().dimensions().size(); ++i) {
    if (!tiling_space.HasDimension(*root, i)) {
      return {};
    }
  }

  // ---- Regular dot / scaled dot ----
  if (root->opcode() == HloOpcode::kDot ||
      root->opcode() == HloOpcode::kScaledDot) {
    const Shape& lhs_shape = root->operand(0)->shape();
    const Shape& rhs_shape = root->operand(1)->shape();
    const DotDimensionNumbers& dimension_numbers =
        root->dot_dimension_numbers();

    // We only support transposing standard [batch..., m, k] * [batch..., k, n]
    // shapes where m and n are exactly rank 1.
    int64_t num_lhs_non_contracting_dims =
        lhs_shape.dimensions().size() -
        dimension_numbers.lhs_contracting_dimensions_size() -
        dimension_numbers.lhs_batch_dimensions_size();
    int64_t num_rhs_non_contracting_dims =
        rhs_shape.dimensions().size() -
        dimension_numbers.rhs_contracting_dimensions_size() -
        dimension_numbers.rhs_batch_dimensions_size();
    if (num_lhs_non_contracting_dims != 1 ||
        num_rhs_non_contracting_dims != 1) {
      return {};
    }

    // Heuristic: if the LHS operand is smaller than the RHS operand, it is more
    // beneficial to traverse the RHS non-contracting dimensions ('n') first
    // (more slowly) while keeping the LHS tile in the L2 cache.
    if (ShapeUtil::ByteSizeOf(lhs_shape) >= ShapeUtil::ByteSizeOf(rhs_shape)) {
      return {};
    }

    const TilingSpace::DimensionInfo& m_dim_info =
        tiling_space.GetDimensionInfo(
            *root, dimension_numbers.lhs_batch_dimensions_size());
    const TilingSpace::DimensionInfo& n_dim_info =
        tiling_space.GetDimensionInfo(
            *root, dimension_numbers.lhs_batch_dimensions_size() + 1);
    if (m_dim_info.type != TilingSpace::DimensionSemantics::kParallel ||
        n_dim_info.type != TilingSpace::DimensionSemantics::kParallel) {
      return {};
    }

    // Return a permutation that swaps 'm' and 'n' traversal order.
    llvm::SmallVector<int64_t> permutation(num_parallel_dims);
    std::iota(permutation.begin(), permutation.end(), 0);
    std::swap(permutation[m_dim_info.id.value()],
              permutation[n_dim_info.id.value()]);
    return permutation;
  }

  // ---- Ragged dot ----
  return GetRaggedDotPermutation(*root, tiling_space, num_parallel_dims);
}

// What the scheduler needs to know about instructions with independent outputs
// in a computation.
struct IndependentOutputsInfo {
  // Instructions with independent outputs, in any region of the computation.
  llvm::SmallVector<const TiledHloInstruction*, 2> instructions;
  // Maps each all-gather dimension ID to how many tiles each peer owns along
  // that dimension.
  //
  // Example: `f32[4, 16] -> f32[16, 16] all-gather` across 4 GPUs on dim 0
  // (`d0`) with tile size [2, 16]:
  //   - `d0` has 16 / 2 = 8 tiles in total across all 4 GPUs.
  //   - Each GPU owns a 4-row slice, which is 4 / 2 = 2 tiles along `d0`.
  //   - So `tiles_per_peer_by_dim[d0] = 2`.
  llvm::DenseMap<int64_t, int64_t> tiles_per_peer_by_dim;
  // Number of peers across `tiles_per_peer_by_dim` and `kReplica` dimensions.
  int64_t num_peers = 1;
};

// Collects instructions with independent outputs in `region` and its nested
// regions.
void CollectIndependentOutputInstructions(
    const TiledHloRegion& region,
    llvm::SmallVectorImpl<const TiledHloInstruction*>& result) {
  for (const TiledHloInstruction* instruction : region.instructions()) {
    if (HasIndependentOutputs(*instruction->hlo())) {
      result.push_back(instruction);
    }
    for (const TiledHloRegion& nested : instruction->hlo_regions()) {
      CollectIndependentOutputInstructions(nested, result);
    }
  }
}

// Finds instructions with independent outputs in the computation and, for the
// operand tiles that carry a replica id, derives which parallel tile dimension
// carries the peer index and how many tiles per peer it spans.
absl::StatusOr<IndependentOutputsInfo> BuildIndependentOutputsInfo(
    const TiledHloComputation& tiled_computation) {
  IndependentOutputsInfo info;
  CollectIndependentOutputInstructions(tiled_computation.tiled_root_region(),
                                       info.instructions);
  if (info.instructions.empty()) {
    return info;
  }

  const TilingSpace& tiling_space = tiled_computation.tiling_space();
  llvm::SmallVector<TilingSpace::DimensionInfo, 4> dims =
      tiling_space.dimensions();
  const int64_t num_dims = dims.size();

  llvm::SmallVector<int64_t, 4> tile_sizes;
  tile_sizes.reserve(num_dims);
  for (const TilingSpace::DimensionInfo& dim : dims) {
    tile_sizes.push_back(*dim.tile_size);
  }
  std::optional<int64_t> num_peers;
  for (const TiledHloInstruction* instruction : info.instructions) {
    const HloInstruction& hlo = *instruction->hlo();
    for (const auto& [output_index, operand] :
         llvm::enumerate(instruction->operands())) {
      const OpTile& tile = operand->tile();
      if (tile.num_replica_ids() == 0) {
        // The output tile is not associated with a single peer; nothing to
        // factor out of its tile ids.
        continue;
      }
      TF_RET_CHECK(tile.num_replica_ids() == 1)
          << "Only one replica dimension is supported.";
      const DimTile& replica_dim_tile = tile.replica_ids().back();
      const int64_t num_replicas = replica_dim_tile.upper_bound.GetValue();
      SymbolicExpr peer = replica_dim_tile.offset;
      llvm::DenseSet<VariableID> used_vars;
      peer.GetUsedVariables(used_vars);
      if (used_vars.size() != 1 || *used_vars.begin() >= num_dims ||
          dims[*used_vars.begin()].type !=
              TilingSpace::DimensionSemantics::kParallel) {
        return absl::UnimplementedError(absl::StrFormat(
            "Peer index %s of output %d of %s must depend on exactly one "
            "parallel tile id.",
            DimSymbolToString(peer), output_index, hlo.name()));
      }
      const int64_t dim_id = *used_vars.begin();
      // Number of blocks across all replicas.
      const int64_t num_blocks =
          CeilOfRatio(dims[dim_id].dimension_size, tile_sizes[dim_id]);
      if (num_blocks < num_replicas || num_blocks % num_replicas != 0) {
        return absl::UnimplementedError(absl::StrFormat(
            "Dimension %d of output %d of %s has %d blocks, which is not a "
            "multiple of the number of peers %d.",
            dim_id, output_index, hlo.name(), num_blocks, num_replicas));
      }
      const int64_t tiles_per_peer = num_blocks / num_replicas;
      std::vector<int64_t> values(num_dims, 0);
      auto peer_at = [&](int64_t tile_id) {
        values[dim_id] = tile_id;
        return peer.Evaluate(values);
      };
      if (!llvm::all_of(llvm::seq<int64_t>(0, num_blocks), [&](int64_t t) {
            return peer_at(t) == t / tiles_per_peer;
          })) {
        return absl::UnimplementedError(absl::StrFormat(
            "Peer index %s of output %d of %s must be tile id %d divided by "
            "%d.",
            DimSymbolToString(peer), output_index, hlo.name(), dim_id,
            tiles_per_peer));
      }

      if (num_peers.has_value() && *num_peers != num_replicas) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Output %d of %s reads from %d peers, but other outputs read "
            "from %d peers.",
            output_index, hlo.name(), num_replicas, *num_peers));
      }
      num_peers = num_replicas;
      info.tiles_per_peer_by_dim[dim_id] = tiles_per_peer;
    }
  }
  for (const TilingSpace::DimensionInfo& dim : dims) {
    if (dim.type != TilingSpace::DimensionSemantics::kReplica) {
      continue;
    }
    if (num_peers.has_value() && *num_peers != dim.dimension_size) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Replica dimension %d of %s has %d replicas, but other dimensions "
          "have %d peers.",
          dim.id.value(), dim.hlo->name(), dim.dimension_size, *num_peers));
    }
    num_peers = dim.dimension_size;
  }
  info.num_peers = num_peers.value_or(1);
  return info;
}

// Internal struct for holding the parallel dimensions of a root.
struct RootDims {
  // Parallel output dimension partitioned across peers (gather dimension for
  // all-gather, scatter dimension for reduce-scatter).
  std::optional<int64_t> peer_dim_id;
  int64_t tiles_per_peer = 1;
  llvm::SmallVector<int64_t, 4> non_peer_dim_ids;
  llvm::SmallVector<int64_t, 4> non_peer_block_counts;
  int64_t num_tiles = 1;
};

absl::StatusOr<llvm::SmallVector<RootDims, 2>> BuildRootsForIndependentOutputs(
    const TiledHloComputation& tiled_computation,
    const IndependentOutputsInfo& info) {
  const TilingSpace& tiling_space = tiled_computation.tiling_space();
  // Group the parallel dimensions by the root (output) that defines them.
  llvm::SmallVector<RootDims, 2> roots;
  int64_t num_grouped_dims = 0;
  for (const auto& [root_index, tiled_root] :
       llvm::enumerate(tiled_computation.roots())) {
    const HloInstruction& hlo = *tiled_root->hlo();
    RootDims& root = roots.emplace_back();
    for (int64_t i = 0; i < GetFirstShape(&hlo).dimensions().size(); ++i) {
      const TilingSpace::DimensionInfo* dim =
          &tiling_space.GetDimensionInfo(hlo, i);
      if (dim->type != TilingSpace::DimensionSemantics::kParallel) {
        continue;
      }
      ++num_grouped_dims;
      const int64_t dim_id = dim->id.value();
      auto it = info.tiles_per_peer_by_dim.find(dim_id);
      if (dim->peer_dim.has_value() || it != info.tiles_per_peer_by_dim.end()) {
        if (root.peer_dim_id.has_value() ||
            (dim->peer_dim.has_value() &&
             it != info.tiles_per_peer_by_dim.end())) {
          return absl::UnimplementedError(absl::StrFormat(
              "Output %d of %s has more than one dimension carrying the peer "
              "index.",
              root_index, hlo.name()));
        }
        root.peer_dim_id = dim_id;
        if (!dim->peer_dim.has_value()) {
          root.tiles_per_peer = it->second;
          continue;
        }
      }
      root.non_peer_dim_ids.push_back(dim_id);
      root.non_peer_block_counts.push_back(tiling_space.GetNumTiles(*dim));
    }
    if (info.num_peers > 1 && !root.peer_dim_id.has_value()) {
      return absl::UnimplementedError(
          absl::StrFormat("Output %d of %s does not depend on the peer index.",
                          root_index, hlo.name()));
    }
    ABSL_ASSIGN_OR_RETURN(const int64_t non_peer_tiles,
                     CheckedProduct(root.non_peer_block_counts));
    ABSL_ASSIGN_OR_RETURN(root.num_tiles,
                     CheckedMultiply(non_peer_tiles, root.tiles_per_peer));
  }
  if (num_grouped_dims != tiling_space.num_parallel_dimensions()) {
    return absl::UnimplementedError(
        "Not all parallel dimensions are defined by the roots.");
  }
  return roots;
}

// TODO(b/579307586): Remove once variadic collectives use StagedKernelPlan.
absl::StatusOr<Schedule> BuildIndependentOutputsSchedule(
    SymbolicExprContext* ctx, const TilingSpace& tiling_space,
    const IndependentOutputsInfo& info, llvm::ArrayRef<RootDims> roots,
    int64_t max_tiles, SymbolicExpr global_tile_id) {
  Schedule schedule;
  SymbolicExpr peer = global_tile_id.floorDiv(max_tiles);
  SymbolicExpr intra_peer_tile_id =
      info.num_peers > 1 ? global_tile_id % max_tiles : global_tile_id;
  llvm::SmallVector<TilingSpace::DimensionInfo, 4> dims =
      tiling_space.dimensions();
  for (const RootDims& root : roots) {
    llvm::SmallVector<int64_t, 4> block_counts = root.non_peer_block_counts;
    if (root.tiles_per_peer > 1) {
      block_counts.push_back(root.tiles_per_peer);
    }
    ABSL_RETURN_IF_ERROR(CheckedProduct(block_counts).status());
    // `DelinearizeIndex` does not wrap its outermost component, so for a padded
    // tile (`intra_peer_tile_id >= num_tiles`) that component exceeds its
    // block count and the tile is masked by its upper bound.
    llvm::SmallVector<SymbolicExpr, 4> delinearized =
        DelinearizeIndex(block_counts, intra_peer_tile_id, ctx);
    for (int64_t i = 0; i < root.non_peer_dim_ids.size(); ++i) {
      schedule.dim_id_to_pid_expr[root.non_peer_dim_ids[i]] = delinearized[i];
    }
    if (!root.peer_dim_id.has_value()) {
      continue;
    }
    const TilingSpace::DimensionInfo& peer_dim = dims[*root.peer_dim_id];
    if (peer_dim.peer_dim.has_value()) {
      schedule.dim_id_to_pid_expr[peer_dim.peer_dim->dim_id.value()] = peer;
    } else {
      SymbolicExpr peer_tile_id = peer * root.tiles_per_peer;
      if (root.tiles_per_peer > 1) {
        peer_tile_id = peer_tile_id + delinearized.back();
      }
      schedule.dim_id_to_pid_expr[*root.peer_dim_id] = peer_tile_id;
    }
    if (root.num_tiles < max_tiles) {
      ABSL_ASSIGN_OR_RETURN(const int64_t padded_stride,
                       CheckedMultiply(info.num_peers, root.num_tiles));
      // Push the padded dimension past the last peer (`d_replica` when peers
      // stride across the root dimension, or the spatial dimension when
      // `kReplica` selects a peer output buffer so it stays in `[0,
      // num_peers)`).
      int64_t padded_dim_id =
          peer_dim.peer_dim.has_value() &&
                  peer_dim.peer_dim->mode !=
                      TilingSpace::PeerIndexing::kPerPeerBuffer
              ? peer_dim.peer_dim->dim_id.value()
              : *root.peer_dim_id;
      SymbolicExpr& padded_pid_expr =
          schedule.dim_id_to_pid_expr[padded_dim_id];
      padded_pid_expr =
          padded_pid_expr +
          intra_peer_tile_id.floorDiv(root.num_tiles) * padded_stride;
    }
  }
  ABSL_ASSIGN_OR_RETURN(schedule.num_tiles,
                   CheckedMultiply(info.num_peers, max_tiles));
  return schedule;
}

// Schedules a computation that contains instructions with independent outputs.
//
// All roots are "zipped": one program handles tile `i` of every root, so
// that each variadic instruction is executed once per program for all of
// its outputs. If the outputs are associated with a peer the peer index is
// the outermost tile index and is shared by all roots; below it every root
// gets its own intra-peer tile index over its remaining ("non-peer")
// parallel dimensions and any intra-peer tiles along the peer dimension
// itself. Roots with fewer tiles than the largest root are padded: their
// padded tiles are mapped out of bounds so that the emitter masks them.
absl::StatusOr<Schedule> GetIndependentOutputsSchedule(
    const TiledHloComputation& tiled_computation,
    const IndependentOutputsInfo& info, SymbolicExpr global_tile_id) {
  SymbolicExprContext* ctx = tiled_computation.GetSymbolicExprContext();
  using Roots = llvm::SmallVector<RootDims, 2>;
  ABSL_ASSIGN_OR_RETURN(Roots roots,
                   BuildRootsForIndependentOutputs(tiled_computation, info));

  // Find the maximum number of tiles across all roots.
  int64_t max_tiles = 1;
  for (const RootDims& root : roots) {
    max_tiles = std::max(max_tiles, root.num_tiles);
  }
  // Now build the scheduled rooted on the output with the max number of tiles.
  return BuildIndependentOutputsSchedule(ctx, tiled_computation.tiling_space(),
                                         info, roots, max_tiles,
                                         global_tile_id);
}

}  // namespace

std::string Schedule::ToString() const {
  std::set<int64_t> dim_ids;
  for (const auto& [dim_id, expr] : dim_id_to_pid_expr) {
    dim_ids.insert(dim_id);
  }
  std::vector<std::string> expr_strs;
  expr_strs.reserve(dim_ids.size());
  for (int64_t dim_id : dim_ids) {
    expr_strs.push_back(absl::StrFormat(
        "d%d -> %s", dim_id,
        dim_id_to_pid_expr.at(dim_id).ToString({"pid", "tid"})));
  }
  return absl::StrFormat("%s, num_pids=%d, num_tiles=%d",
                         absl::StrJoin(expr_strs, ", "), num_pids, num_tiles);
}

namespace {

absl::Status ValidateGroupDim(absl::Span<const int64_t> parallel_counts,
                              int32_t num_groups, int64_t group_dim) {
  if (num_groups <= 1) {
    return absl::OkStatus();
  }
  const int64_t num_parallel = parallel_counts.size();
  if (group_dim < 0 || group_dim >= num_parallel) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "group_dim (%d) must be in [0, %d).", group_dim, num_parallel));
  }
  if (parallel_counts[group_dim] % num_groups != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Parallel group_dim %d tile count (%d) must be divisible by "
        "num_groups (%d).",
        group_dim, parallel_counts[group_dim], num_groups));
  }
  return absl::OkStatus();
}

// Returns true when plain row-major order would mix the groups.
// No tiles (a dim of size 0) -> false.
// Example: all-gather of 2 GPUs with gather dim 1, 2x4 tiles.
// group_dim = 1: columns 0-1 are GPU 0's data (group 0), columns 2-3 are
// GPU 1's (group 1). Row-major order is row 0, then row 1, so the first half
// (group 0) would get all of row 0 instead of columns 0-1. With 1x4 tiles,
// row-major order already works.
bool NeedsGroupSplit(absl::Span<const int64_t> parallel_counts,
                     int32_t num_groups, int64_t group_dim) {
  return absl::c_all_of(parallel_counts, [](int64_t n) { return n > 0; }) &&
         num_groups > 1 && group_dim > 0 &&
         absl::c_any_of(parallel_counts.first(group_dim),
                        [](int64_t n) { return n != 1; });
}

absl::StatusOr<Schedule> MakeRowMajorSchedule(
    const TiledHloComputation& tiled_computation,
    llvm::SmallVector<int64_t, 4> block_counts,
    llvm::SmallVector<int64_t, 4> dim_ids,
    llvm::SmallVector<int64_t, 4> parallel_dim_block_counts,
    llvm::SmallVector<int64_t, 4> parallel_dim_ids, SymbolicExpr global_tile_id,
    bool use_dot_permutation) {
  if (use_dot_permutation) {
    llvm::SmallVector<int64_t> permutation =
        GetParallelDimensionsPermutation(tiled_computation);
    if (!permutation.empty()) {
      parallel_dim_block_counts = llvm::to_vector<4>(
          xla::Permute(parallel_dim_block_counts, permutation));
      parallel_dim_ids =
          llvm::to_vector<4>(xla::Permute(parallel_dim_ids, permutation));
    }
  }
  block_counts.append(parallel_dim_block_counts);
  dim_ids.append(parallel_dim_ids);
  ABSL_ASSIGN_OR_RETURN(const int64_t num_tiles, CheckedProduct(block_counts));
  llvm::SmallVector<SymbolicExpr, 4> delinearized_pid = DelinearizeIndex(
      block_counts, global_tile_id, tiled_computation.GetSymbolicExprContext());
  Schedule schedule;
  for (const auto& [dim_id, expr] : llvm::zip(dim_ids, delinearized_pid)) {
    schedule.dim_id_to_pid_expr[dim_id] = expr;
  }
  schedule.num_tiles = num_tiles;
  if (!block_counts.empty()) {
    schedule.innermost_block_count = block_counts.back();
  }
  return schedule;
}

// Numbers the tiles group by group, row-major inside each group.
// Example: all-gather of 2 GPUs with gather dim 1, 2x4 tiles.
// group_dim = 1: columns 0-1 are GPU 0's data (group 0), columns 2-3 are
// GPU 1's (group 1).
//   tile:    0     1     2     3   |   4     5     6     7
//   (r, c): (0,0) (0,1) (1,0) (1,1) | (0,2) (0,3) (1,2) (1,3)
absl::StatusOr<Schedule> MakeGroupedSchedule(
    absl::Span<const int64_t> parallel_dim_block_counts,
    absl::Span<const int64_t> parallel_dim_ids, SymbolicExpr global_tile_id,
    int32_t num_groups, int64_t group_dim, SymbolicExprContext* ctx) {
  const int64_t num_parallel = parallel_dim_block_counts.size();
  const int64_t inner_group_tiles =
      parallel_dim_block_counts[group_dim] / num_groups;
  llvm::SmallVector<int64_t, 4> block_counts = {num_groups};
  for (int64_t d = 0; d < num_parallel; ++d) {
    block_counts.push_back(d == group_dim ? inner_group_tiles
                                          : parallel_dim_block_counts[d]);
  }
  ABSL_ASSIGN_OR_RETURN(const int64_t num_tiles, CheckedProduct(block_counts));
  llvm::SmallVector<SymbolicExpr, 4> delinearized_pid =
      DelinearizeIndex(block_counts, global_tile_id, ctx);
  Schedule schedule;
  const SymbolicExpr group_expr = delinearized_pid[0];
  for (int64_t d = 0; d < num_parallel; ++d) {
    const SymbolicExpr intra_expr = delinearized_pid[1 + d];
    schedule.dim_id_to_pid_expr[parallel_dim_ids[d]] =
        d == group_dim ? (inner_group_tiles == 1
                              ? group_expr
                              : group_expr * inner_group_tiles + intra_expr)
                       : intra_expr;
  }
  schedule.num_tiles = num_tiles;
  return schedule;
}

absl::StatusOr<Schedule> GetScheduleForTileId(
    const TiledHloComputation& tiled_computation, SymbolicExpr global_tile_id,
    int32_t num_groups, int64_t group_dim, bool use_dot_permutation) {
  const TilingSpace& tiling_space = tiled_computation.tiling_space();
  if (tiling_space.IsSymbolic()) {
    return absl::InvalidArgumentError(
        "Expected tile sizes to be assigned at this point.");
  }
  SymbolicExprContext* ctx = tiled_computation.GetSymbolicExprContext();
  ABSL_ASSIGN_OR_RETURN(IndependentOutputsInfo independent_outputs_info,
                   BuildIndependentOutputsInfo(tiled_computation));

  // Compute the block counts for each replica and parallel dimension.
  // Replica dimensions are placed outermost so each contiguous group of
  // parallel blocks targets the same peer.
  llvm::SmallVector<int64_t, 4> block_counts;
  llvm::SmallVector<int64_t, 4> dim_ids;
  llvm::SmallVector<int64_t, 4> parallel_dim_block_counts;
  llvm::SmallVector<int64_t, 4> parallel_dim_ids;
  for (const auto& [dim_id, dimension] :
       llvm::enumerate(tiling_space.dimensions())) {
    if (dimension.type == TilingSpace::DimensionSemantics::kReplica) {
      block_counts.push_back(tiling_space.GetNumTiles(dimension));
      dim_ids.push_back(dim_id);
    } else if (dimension.type == TilingSpace::DimensionSemantics::kParallel) {
      parallel_dim_block_counts.push_back(tiling_space.GetNumTiles(dimension));
      parallel_dim_ids.push_back(dim_id);
    }
  }

  // TODO(b/579307586): Remove with the independent-outputs branch.
  if (num_groups > 1 &&
      (!independent_outputs_info.instructions.empty() || !dim_ids.empty())) {
    return absl::UnimplementedError(
        "Block groups are not supported on collective instructions.");
  }
  if (!independent_outputs_info.instructions.empty()) {
    return GetIndependentOutputsSchedule(
        tiled_computation, independent_outputs_info, global_tile_id);
  }

  ABSL_RETURN_IF_ERROR(
      ValidateGroupDim(parallel_dim_block_counts, num_groups, group_dim));
  if (NeedsGroupSplit(parallel_dim_block_counts, num_groups, group_dim)) {
    return MakeGroupedSchedule(parallel_dim_block_counts, parallel_dim_ids,
                               global_tile_id, num_groups, group_dim, ctx);
  }
  return MakeRowMajorSchedule(
      tiled_computation, std::move(block_counts), std::move(dim_ids),
      std::move(parallel_dim_block_counts), std::move(parallel_dim_ids),
      global_tile_id, use_dot_permutation);
}

absl::Status ValidateNumPidsOptions(const BlockRangeScheduleOptions& options) {
  if (options.num_pids <= 0 || options.num_groups <= 0 ||
      options.start_block < 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Expected positive num_pids/num_groups and non-negative start_block, "
        "got num_pids=%d, num_groups=%d, start_block=%d.",
        options.num_pids, options.num_groups, options.start_block));
  }
  if (options.num_pids % options.num_groups != 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("num_pids (%d) must be divisible by num_groups (%d).",
                        options.num_pids, options.num_groups));
  }
  const int64_t pids_per_group = options.num_pids / options.num_groups;
  if (options.start_block >= pids_per_group) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "start_block (%d) must be less than pids_per_group (%d).",
        options.start_block, pids_per_group));
  }
  return absl::OkStatus();
}

// Example: 10 tiles, 4 blocks, start 1 -> blocks 1,2 get 3 tiles; 3,0 get 2.
absl::StatusOr<BlockTiles> BalanceTilesInGroup(SymbolicExpr index_in_group,
                                               int64_t pids_per_group,
                                               int64_t tiles_per_group,
                                               int64_t start_block,
                                               SymbolicExprContext* ctx) {
  const int64_t q = tiles_per_group / pids_per_group;
  const int64_t rem = tiles_per_group % pids_per_group;
  const int64_t max_tiles = q + (rem > 0 ? 1 : 0);
  if (max_tiles > std::numeric_limits<int32_t>::max()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Tiles per pid (%d) exceeds INT32_MAX.", max_tiles));
  }
  // Adding (pids_per_group - start_block) keeps the dividend non-negative.
  SymbolicExpr rotated =
      start_block == 0
          ? index_in_group
          : (index_in_group + (pids_per_group - start_block)) % pids_per_group;
  SymbolicExpr first_tile =
      rem == 0 ? rotated * q : rotated * q + rotated.min(rem);
  SymbolicExpr num_tiles =
      rem == 0 ? CreateSymbolicConstant(q, ctx)
               : CreateSymbolicConstant(q, ctx) +
                     (CreateSymbolicConstant(rem, ctx) - rotated).max(0).min(1);
  return BlockTiles{.first = first_tile,
                    .count = num_tiles,
                    .max_count = static_cast<int32_t>(max_tiles)};
}

}  // namespace

absl::StatusOr<Schedule> GetSchedule(
    const TiledHloComputation& tiled_computation, int32_t num_tiles_per_pid) {
  if (num_tiles_per_pid <= 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Expected positive num_tiles_per_pid, got %d.", num_tiles_per_pid));
  }
  SymbolicExprContext* ctx = tiled_computation.GetSymbolicExprContext();
  SymbolicExpr program_id = CreateDimExpr(0, ctx);
  SymbolicExpr first_tile = program_id * num_tiles_per_pid;
  SymbolicExpr global_tile_id =
      num_tiles_per_pid > 1 ? first_tile + CreateDimExpr(1, ctx) : first_tile;
  ABSL_ASSIGN_OR_RETURN(Schedule schedule,
                   GetScheduleForTileId(tiled_computation, global_tile_id,
                                        /*num_groups=*/1, /*group_dim=*/0,
                                        /*use_dot_permutation=*/true));
  schedule.num_pids =
      CeilOfRatio<int64_t>(schedule.num_tiles, num_tiles_per_pid);
  schedule.num_tiles_per_pid = num_tiles_per_pid;
  SymbolicExpr end =
      ((program_id + 1) * num_tiles_per_pid).min(schedule.num_tiles);
  schedule.first_tile_for_pid_expr = first_tile;
  schedule.first_tile_in_group_expr = first_tile;
  schedule.tiles_per_group = schedule.num_tiles;
  schedule.num_tiles_for_pid_expr = (end - first_tile).max(0);
  return schedule;
}

absl::StatusOr<BlockTiles> GetBlockTiles(
    const BlockRangeScheduleOptions& options, int64_t tiles_per_group,
    mlir::MLIRContext* ctx) {
  return GetBlockTiles(options, tiles_per_group, GetSymbolicExprContext(ctx));
}

absl::StatusOr<BlockTiles> GetBlockTiles(
    const BlockRangeScheduleOptions& options, int64_t tiles_per_group,
    SymbolicExprContext* ctx) {
  ABSL_RETURN_IF_ERROR(ValidateNumPidsOptions(options));
  if (tiles_per_group < 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "tiles_per_group must be >= 0, got %d.", tiles_per_group));
  }
  const int64_t pids_per_group = options.num_pids / options.num_groups;
  SymbolicExpr local_pid = CreateDimExpr(0, ctx);
  SymbolicExpr index_in_group =
      options.num_groups == 1 ? local_pid : local_pid % pids_per_group;
  return BalanceTilesInGroup(index_in_group, pids_per_group, tiles_per_group,
                             options.start_block, ctx);
}

absl::StatusOr<Schedule> GetScheduleForNumPids(
    const TiledHloComputation& tiled_computation,
    const BlockRangeScheduleOptions& options) {
  ABSL_RETURN_IF_ERROR(ValidateNumPidsOptions(options));
  const int64_t pids_per_group = options.num_pids / options.num_groups;
  SymbolicExprContext* ctx = tiled_computation.GetSymbolicExprContext();
  SymbolicExpr local_pid = CreateDimExpr(0, ctx);
  // Build the schedule in terms of a single tile index `d0` first, then
  // substitute each block's tile expression below.
  // No dot traversal swap:
  //  - every piece of code in a phase uses the same tile numbers, so the tile
  //    order must not depend on each piece's root op;
  //  - TODO(b/579307586): when a matmul is fused with a collective, decide the
  //    dot swap once per phase and pass that choice to every schedule in it.
  ABSL_ASSIGN_OR_RETURN(
      Schedule schedule,
      GetScheduleForTileId(tiled_computation, local_pid, options.num_groups,
                           options.group_dim, /*use_dot_permutation=*/false));
  const int64_t tiles_per_group = schedule.num_tiles / options.num_groups;
  ABSL_ASSIGN_OR_RETURN(BlockTiles range,
                   GetBlockTiles(options, tiles_per_group, ctx));
  SymbolicExpr first_tile =
      options.num_groups > 1
          ? local_pid.floorDiv(pids_per_group) * tiles_per_group + range.first
          : range.first;
  SymbolicExpr global_tile_id =
      range.max_count > 1 ? first_tile + CreateDimExpr(1, ctx) : first_tile;
  for (auto& [dim_id, expr] : schedule.dim_id_to_pid_expr) {
    expr = expr.ReplaceVariables({global_tile_id});
  }
  schedule.num_pids = options.num_pids;
  schedule.num_tiles_per_pid = range.max_count;
  schedule.first_tile_for_pid_expr = first_tile;
  schedule.first_tile_in_group_expr = range.first;
  schedule.tiles_per_group = tiles_per_group;
  schedule.num_tiles_for_pid_expr = range.count;
  return schedule;
}

}  // namespace xla
