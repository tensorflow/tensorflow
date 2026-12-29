/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#include "xla/codegen/xtile/phased_kernel_plan.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/ir/xtile_attrs.h"
#include "xla/codegen/xtile/peer_ops.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_analysis.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/analysis/tiling/scheduling.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/analysis/tiling/tiling_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/primitive_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla::xtile {
namespace {

// Number of GPUs represented by one id in `config`'s replica groups.
// Example: cross-replica-and-partition mode with 2 partitions returns 2,
// because each replica id covers one GPU in each partition.
//  - All other group modes list one GPU per id and return 1.
int64_t PartitionsPerId(const AllToAllConfig& config,
                        const HloFusionInstruction& fusion) {
  return config.group_mode() ==
                 COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA_AND_PARTITION
             ? fusion.GetModule()->config().num_partitions()
             : 1;
}

bool SameGroups(const AllToAllConfig& a, const AllToAllConfig& b) {
  return a.group_mode() == b.group_mode() &&
         absl::c_equal(a.device_list().replica_groups(),
                       b.device_list().replica_groups(),
                       [](const ReplicaGroup& x, const ReplicaGroup& y) {
                         return absl::c_equal(x.replica_ids(), y.replica_ids());
                       });
}

// Parses and validates the AllToAllConfig of @all_to_all `op`.
// Example: replica groups of 2 GPUs with `op = f32[4,8]` fails, because dim 0
// has 4 destination rows instead of 2.
//  - `op` must have one array operand with the same shape as its output and
//    dim 0 > 0.
//  - The config must set `group_mode` and list at least one replica group.
//  - Each group's GPU count must equal dim 0, counting partitions in
//    cross-replica-and-partition mode.
//  - Returns InvalidArgumentError if any check fails.
absl::StatusOr<AllToAllConfig> GetValidAllToAllConfig(
    const HloInstruction& op, const HloFusionInstruction& fusion) {
  absl::StatusOr<AllToAllConfig> cfg = op.backend_config<AllToAllConfig>();
  if (!cfg.ok()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid all-to-all ", op.name()));
  }
  const AllToAllConfig& config = *cfg;
  if (op.operand_count() != 1 || !op.shape().IsArray() ||
      op.shape().dimensions().empty() || op.shape().dimensions(0) <= 0 ||
      !ShapeUtil::Equal(op.operand(0)->shape(), op.shape()) ||
      !config.has_group_mode() ||
      config.device_list().replica_groups().empty() ||
      !absl::c_all_of(
          config.device_list().replica_groups(), [&](const ReplicaGroup& g) {
            return g.replica_ids_size() * PartitionsPerId(config, fusion) ==
                   op.shape().dimensions(0);
          })) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid all-to-all ", op.name()));
  }
  return *std::move(cfg);
}

// Validates @all_to_all `op`, appends its send node to `graph`, and records
// its node index in `sender_of`.
// Example: `x = f32[2,8] @all_to_all(p0)` on 2 GPUs sets `world_size = 2`,
// appends `x` to `graph.exchanges`, and adds a send node with `root = x`.
//  - Returns InvalidArgumentError if `op` has an invalid config or uses a
//    different `world_size` or GPU group list than earlier @all_to_all ops.
absl::Status AddSendNode(
    const HloInstruction* op, const HloFusionInstruction& fusion,
    PeerOpGraph& graph,
    llvm::DenseMap<const HloInstruction*, int32_t>& sender_of) {
  ABSL_ASSIGN_OR_RETURN(AllToAllConfig config, GetValidAllToAllConfig(*op, fusion));
  const int64_t w = op->shape().dimensions(0);
  if (graph.world_size != 0 && graph.world_size != w) {
    return absl::InvalidArgumentError("Mismatched world_size across ops.");
  }
  if (!graph.exchanges.empty() && !SameGroups(graph.groups, config)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "All all-to-all ops in a fusion must use the same GPU groups: ",
        op->name()));
  }
  graph.groups = std::move(config);
  graph.world_size = static_cast<int32_t>(w);
  sender_of[op] = static_cast<int32_t>(graph.nodes.size());
  graph.exchange_index[op] = static_cast<int64_t>(graph.exchanges.size());
  graph.exchanges.push_back(op);
  graph.nodes.push_back({.root = op});
  return absl::OkStatus();
}

// Walks backward from node `id`'s root to find the parameters and @all_to_all
// results it reads, stopping at each @all_to_all.
// Example: `x1` is a stage-0 send node and `x2 = @all_to_all(negate(x1))`.
// Walking backward from `negate(x1)` stops at `x1`, adds an edge from `x1`'s
// send node to `x2`'s send node, records `x1` in `tile_boundaries`, and sets
// `x2`'s stage to 0 + 1 = 1.
//  - For a send node, the walk starts at the @all_to_all's input operand so
//    the node does not stop at itself.
//  - Updates `node.stage` to one more than the highest sender stage read, and
//    grows `graph.num_stages` if needed.
void AddIncomingEdges(
    int32_t id, const llvm::DenseMap<const HloInstruction*, int32_t>& sender_of,
    PeerOpGraph& graph) {
  PeerOpNode& node = graph.nodes[id];
  llvm::DenseSet<const HloInstruction*> seen;
  llvm::SmallVector<const HloInstruction*> worklist;
  auto visit = [&](const HloInstruction* instr) {
    if (seen.insert(instr).second) {
      worklist.push_back(instr);
    }
  };
  visit(node.sends() ? node.root->operand(0) : node.root);
  while (!worklist.empty()) {
    const HloInstruction* cur = worklist.pop_back_val();
    if (cur->opcode() == HloOpcode::kParameter) {
      node.params.push_back(cur);
    }
    if (!IsXTileAllToAll(cur)) {
      absl::c_for_each(cur->operands(), visit);
      continue;
    }
    const int32_t from = sender_of.at(cur);
    node.tile_boundaries.push_back(cur);
    graph.incoming_edges[id].push_back(graph.edges.size());
    graph.edges.push_back({.from = from, .to = id});
    node.stage = std::max(node.stage, graph.nodes[from].stage + 1);
  }
  graph.num_stages = std::max(graph.num_stages, node.stage + 1);
}

// Reports whether reducing `input_dim` combines values from different GPUs.
// That happens when the reduced dim walks along dim 0, the GPU dim, of an
// @all_to_all in `bounds`.
// Example: 4 GPUs, `x = f32[4,64]` where dim 0 is the GPU dim:
//
//   reduce dimensions  result  why
//   {0}                true    dim 0 of x depends on input dim 0
//   {1}                false   dim 0 of x does not depend on input dim 1
//
//  - `bounds` lists the boundary @all_to_all ops in deterministic order.
//  - Returns InvalidArgumentError if the indexing map from a reduce input back
//    to a boundary @all_to_all is undefined.
absl::StatusOr<bool> ReducesAllToAllPeerDim(
    const HloFusionAdaptor& adaptor, const HloReduceInstruction& reduce,
    int64_t input_dim, absl::Span<const HloInstruction* const> bounds,
    SymbolicExprContext* symbolic_expr_context) {
  if (bounds.empty()) {
    return false;
  }
  for (const HloInstruction* input : reduce.inputs()) {
    GroupedByOpIndexing grouped = ComputeGroupedOutputToInputIndexing(
        adaptor, HloInstructionAdaptor(*input, &adaptor),
        symbolic_expr_context);
    bool reduces_peer = false;
    for (const HloInstruction* exchange : bounds) {
      auto it = grouped.find(exchange);
      if (it == grouped.end()) {
        continue;
      }
      const OperandIndexingSet& maps = it->second;
      if (absl::c_any_of(maps, [](const OperandIndexing& idx) {
            return idx.IsUndefined();
          })) {
        return absl::InvalidArgumentError(
            absl::StrCat("Undefined indexing map between ", reduce.name(),
                         " and ", exchange->name()));
      }
      reduces_peer =
          reduces_peer ||
          absl::c_any_of(maps, [input_dim](const OperandIndexing& idx) {
            return idx.map().GetSymbolicMap().GetResult(0).IsFunctionOfVariable(
                input_dim);
          });
    }
    if (reduces_peer) {
      return true;
    }
  }
  return false;
}

// Builds a tiled HLO computation for one node, walking from `root` back to
// fusion parameters and stopping at the @all_to_all ops in `bounds`.
// Example: a reduce-scatter on 4 GPUs reduces `x = f32[4,64]` over dim 0.
// Because dim 0 is the GPU dim of `x`, its loop tile size is forced to 1 so
// each loop step reads one GPU's row.
//  - `tile` is the output tile size for `root`. All tile sizes are rounded up
//    to powers of two.
//  - Returns UnimplementedError if the subgraph has a window dimension.
absl::StatusOr<TiledHloComputation> TilePeerSubgraph(
    const HloInstruction* root, absl::Span<const HloInstruction* const> bounds,
    absl::Span<const int64_t> tile,
    SymbolicExprContext* symbolic_expr_context) {
  std::unique_ptr<HloFusionAdaptor> adaptor =
      HloFusionAdaptor::ForSubgraph({root}, bounds);
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<TilingSpace> space,
                   TilingSpace::Create(*adaptor, symbolic_expr_context));
  BlockLevelParameters params;
  params.output_tile_sizes.emplace_back(tile.begin(), tile.end());
  ABSL_ASSIGN_OR_RETURN(
      llvm::SmallVector<int64_t> sizes,
      GetTilingSpaceConcreteSizes(
          *space, params, /*enable_same_shape_multi_output_fusion=*/false));
  size_t idx = 0;
  for (const TilingSpace::DimensionInfo& dim : space->dimensions()) {
    CHECK(dim.type != TilingSpace::DimensionSemantics::kReplica)
        << "peer-op subgraph rooted at " << root->name()
        << " has a replica dim; peer-op fusions should never contain the "
           "replica dim, which is deprecated";
    if (dim.type == TilingSpace::DimensionSemantics::kWindowIndex) {
      return absl::UnimplementedError(
          absl::StrCat("peer-op subgraph rooted at ", root->name(),
                       " has an unsupported window dim"));
    }
    if (dim.type == TilingSpace::DimensionSemantics::kSequential &&
        dim.hlo->opcode() == HloOpcode::kReduce) {
      const auto* reduce = Cast<HloReduceInstruction>(dim.hlo);
      const int64_t out_rank = GetOutputShape(dim.hlo, 0).dimensions().size();
      const int64_t red_idx = dim.dim_position - out_rank;
      ABSL_ASSIGN_OR_RETURN(const bool reduces_peer,
                       ReducesAllToAllPeerDim(*adaptor, *reduce,
                                              reduce->dimensions()[red_idx],
                                              bounds, symbolic_expr_context));
      if (reduces_peer) {
        sizes[idx] = 1;
      }
    }
    ++idx;
  }
  // A reduction over a size-0 dimension produces a loop tile size of 0.
  // GetPaddedTileSizes rounds 0 up to 1 and rounds other sizes up to powers of
  // two. The caller already checked `tile` with GetCheckedPaddedTileSizes.
  sizes = GetPaddedTileSizes(sizes);
  ABSL_RETURN_IF_ERROR(space->AssignTileSizes(sizes));
  ABSL_ASSIGN_OR_RETURN(TiledHloComputation tiled,
                   TiledHloComputation::Tile(*adaptor, std::move(space)));
  tiled.Simplify();
  tiled.SortInstructionsPostOrder();
  return tiled;
}

using LeafInstMap =
    llvm::DenseMap<const HloInstruction*,
                   llvm::SmallVector<const TiledHloInstruction*, 1>>;

void CollectBoundaryLeaves(const TiledHloRegion& region,
                           absl::Span<const HloInstruction* const> boundaries,
                           LeafInstMap& leaves) {
  for (const TiledHloInstruction* ti : region.instructions()) {
    if (absl::c_linear_search(boundaries, ti->hlo())) {
      leaves[ti->hlo()].push_back(ti);
    }
    for (const TiledHloRegion& sub : ti->hlo_regions()) {
      CollectBoundaryLeaves(sub, boundaries, leaves);
    }
  }
}

// Finds the output dimension `g` where each tile of `tiled_load` reads from
// one GPU, with `root_shape` split into `world_size` equal GPU slices along
// `g`.
// Example: 2 GPUs, `out = f32[256,128]` with 16x16 tiles reads
// `x = f32[2,128,128]`. Each GPU owns 128 rows, which is 8 tile rows.
// Tile row `d0` reads GPU `d0 floordiv 8`, so this returns dim 0.
//  - Returns nullopt unless all of these hold:
//    - Offset 0 of the load uses exactly one output dim, `g`.
//    - Dim `g` of `root_shape` splits into `world_size` equal slices of whole
//      tiles.
//    - That offset equals the tile index along `g` divided by the number of
//      tiles per slice on `g`, which is 8 in the example.
std::optional<int64_t> MatchLoadPeerDim(const TiledHloInstruction& tiled_load,
                                        const Shape& root_shape,
                                        absl::Span<const int64_t> root_tile,
                                        int32_t world_size) {
  const SymbolicExpr offset0 = tiled_load.tile().dim_tiles()[0].offset;
  llvm::DenseSet<VariableID> vars;
  offset0.GetUsedVariables(vars);
  if (vars.size() != 1) {
    return std::nullopt;
  }
  const int64_t g = *vars.begin();
  const int64_t rank = root_shape.dimensions().size();
  // TODO(b/579307586): Handle outputs where only part of the dim comes from
  // other GPUs. Example: 2 GPUs, tile size 8, `out = f32[24]` where rows 0-7
  // come from GPU 0, rows 8-15 from GPU 1, and rows 16-23 from a local input.
  // Tile 0 reads GPU 0, tile 1 reads GPU 1, and tile 2 reads only local data.
  // Every tile reads at most one GPU, but the check below assumes each GPU
  // owns 24 / 2 = 12 rows. Because 12 is not a multiple of 8, the reader falls
  // back to waiting for all GPUs. One fix is to take each GPU's row count from
  // the @all_to_all, which is 8 here, instead of dividing the output size.
  if (g < 0 || g >= rank || root_shape.dimensions(g) % world_size != 0 ||
      (root_shape.dimensions(g) / world_size) % root_tile[g] != 0) {
    return std::nullopt;
  }
  const int64_t inner_g =
      (root_shape.dimensions(g) / world_size) / root_tile[g];
  const SymbolicExpr dim_g =
      CreateDimExpr(g, tiled_load.tile().symbolic_expr_context());
  return offset0 == dim_g.floorDiv(inner_g) ? std::make_optional(g)
                                            : std::nullopt;
}

// Chooses `peer_dim` for node `id` and sets `edge_needs` on its incoming edges.
// Example: 2 GPUs, an output reads `x0` and `x1`:
//
//   case                                      peer_dim  edge needs
//   both x0 and x1 split on dim 0             0         kOnePeer, kOnePeer
//   x0 split on dim 0, x1 split on dim 1      none      kAllPeers, kAllPeers
//   x0 split on dim 0, x1 reduced over dim 0  none      kAllPeers, kAllPeers
//
//  - With more than 1 GPU, a send node always has `peer_dim = 0`, because
//    dim 0 of an @all_to_all is the destination GPU.
//  - An output node gets a `peer_dim` only if it has at least one incoming
//    edge and every incoming edge reads one GPU per tile along the same output
//    dim.
//  - Whenever `peer_dim` stays unset, every incoming edge is set to kAllPeers
//    because this node's blocks will not be split by GPU.
void ClassifyIncomingEdges(const PeerOpGraph& graph, int32_t id,
                           PeerOpTiling& tiling) {
  const PeerOpNode& node = graph.nodes[id];
  TiledPeerOpNode& tnode = tiling.nodes[id];
  const Shape& shape = node.root->shape();
  const bool is_store = node.sends();
  if (is_store && graph.world_size > 1) {
    tnode.peer_dim = 0;
  }
  std::optional<int64_t> shared_peer_dim;
  bool all_edges_match = true;
  for (size_t e : graph.incoming_edges[id]) {
    std::optional<int64_t> edge_peer_dim;
    for (const TiledHloInstruction* tl : tiling.edge_tiled_loads[e]) {
      std::optional<int64_t> load_peer_dim =
          MatchLoadPeerDim(*tl, shape, tnode.tile_sizes, graph.world_size);
      if (!load_peer_dim.has_value() ||
          (edge_peer_dim.has_value() && *edge_peer_dim != *load_peer_dim)) {
        edge_peer_dim = std::nullopt;
        break;
      }
      edge_peer_dim = *load_peer_dim;
    }
    if (edge_peer_dim.has_value() &&
        (!is_store || tnode.peer_dim == edge_peer_dim)) {
      tiling.edge_needs[e] = EdgePeerNeed::kOnePeer;
      if (!shared_peer_dim.has_value()) {
        shared_peer_dim = *edge_peer_dim;
      }
      all_edges_match &= (*shared_peer_dim == *edge_peer_dim);
    } else {
      tiling.edge_needs[e] = EdgePeerNeed::kAllPeers;
      all_edges_match = false;
    }
  }
  if (!is_store && all_edges_match && shared_peer_dim.has_value()) {
    tnode.peer_dim = *shared_peer_dim;
  } else if (!tnode.peer_dim.has_value()) {
    for (size_t e : graph.incoming_edges[id]) {
      tiling.edge_needs[e] = EdgePeerNeed::kAllPeers;
    }
  }
}

// Computes the tile count per dim inside one GPU slice, and the total tile
// count, for `tnode`.
// Example: `f32[256,128]`, tile [16, 16], `peer_dim = 0`, 2 GPUs.
// Dim 0 has 256 / 2 = 128 rows per slice, which is 8 tiles. Dim 1 has
// 128 / 16 = 8 tiles. That gives `dim_tile_counts = {8, 8}` per slice and
// `num_tiles = 2 * 8 * 8 = 128` in total.
//  - When `peer_dim` is unset, `dim_tile_counts` covers the whole shape and
//    `num_tiles` is their product.
void CountNodeTiles(const Shape& shape, int32_t world_size,
                    TiledPeerOpNode& tnode) {
  const int64_t rank = shape.dimensions().size();
  tnode.dim_tile_counts.resize(rank);
  int64_t per_group = 1;
  for (int64_t d = 0; d < rank; ++d) {
    const int64_t cnt =
        (tnode.peer_dim == d)
            ? shape.dimensions(d) / world_size / tnode.tile_sizes[d]
            : CeilOfRatio(shape.dimensions(d), tnode.tile_sizes[d]);
    tnode.dim_tile_counts[d] = cnt;
    per_group *= cnt;
  }
  tnode.num_tiles =
      tnode.peer_dim.has_value() ? world_size * per_group : per_group;
}

}  // namespace

bool AreConsecutiveOpsMergeable(const PeerOpGraph& graph, const PeerOpNode& a,
                                const PeerOpNode& b) {
  if (a.stage != b.stage || a.sends() != b.sends() ||
      (!a.sends() && *b.output_index != *a.output_index + 1)) {
    return false;
  }
  llvm::DenseMap<const HloInstruction*, const HloInstruction*> a_to_b;
  auto matches = [&](auto&& self, const HloInstruction* in_a,
                     const HloInstruction* in_b) -> bool {
    // Record the pair before checking operands. If any operand check fails, the
    // whole function returns false, so a pair recorded here is never used after
    // a failure.
    auto [it, inserted] = a_to_b.try_emplace(in_a, in_b);
    if (!inserted) {
      return it->second == in_b;
    }
    if (in_a->opcode() == HloOpcode::kParameter) {
      return in_b->opcode() == HloOpcode::kParameter &&
             ShapeUtil::Equal(in_a->shape(), in_b->shape()) &&
             in_b->parameter_number() == in_a->parameter_number() + 1;
    }
    if (IsXTileAllToAll(in_a)) {
      if (!IsXTileAllToAll(in_b)) {
        return false;
      }
      auto it_a = graph.exchange_index.find(in_a);
      auto it_b = graph.exchange_index.find(in_b);
      CHECK(it_a != graph.exchange_index.end() &&
            it_b != graph.exchange_index.end())
          << "every @all_to_all in the graph must have an exchange index";
      if (!ShapeUtil::Equal(in_a->shape(), in_b->shape()) ||
          it_b->second != it_a->second + 1) {
        return false;
      }
      // If this @all_to_all is what the node sends, also compare the data being
      // sent. Otherwise the node only reads the received result, which another
      // node produced, so stop here.
      if (a.sends() && in_a == a.root) {
        return self(self, in_a->operand(0), in_b->operand(0));
      }
      return true;
    }
    // Reject any op with side effects, such as rng. If a and b shared one, the
    // loop would run it once per iteration and get a new value each time.
    // Checking only a is enough: if only b has side effects, the ops differ and
    // Identical below returns false.
    if (in_a->HasSideEffect()) {
      return false;
    }
    // Identical returns true right away when both sides are the same op, and
    // skips the operand check. Check the operands here so a shared op that
    // reads a parameter is still rejected.
    if (in_a == in_b) {
      return absl::c_all_of(in_a->operands(), [&](const HloInstruction* op) {
        return self(self, op, op);
      });
    }
    return in_a->Identical(
        *in_b,
        [&](const HloInstruction* op_a, const HloInstruction* op_b) {
          return self(self, op_a, op_b);
        },
        [](const HloComputation* lhs, const HloComputation* rhs) {
          return lhs->Equal(*rhs, /*is_layout_sensitive=*/true);
        });
  };
  return matches(matches, a.root, b.root);
}

std::optional<int32_t> OnlyReader(const PeerOpGraph& graph, int32_t send) {
  std::optional<int32_t> reader;
  for (const PeerOpEdge& edge : graph.edges) {
    if (edge.from != send) {
      continue;
    }
    if (reader.has_value()) {
      return std::nullopt;
    }
    reader = edge.to;
  }
  if (!reader.has_value() || graph.incoming_edges[*reader].size() != 1) {
    return std::nullopt;
  }
  return reader;
}

absl::StatusOr<PeerOpGraph> BuildPeerOpGraph(
    const HloFusionInstruction& fusion) {
  HloInstruction* root = fusion.fused_expression_root();
  const HloInstruction* const_root = root;
  absl::Span<const HloInstruction* const> outputs =
      root->opcode() == HloOpcode::kTuple
          ? absl::MakeConstSpan(root->operands())
          : absl::MakeConstSpan(&const_root, 1);
  if (outputs.empty()) {
    return absl::InvalidArgumentError("Fusion has no outputs.");
  }

  llvm::DenseMap<const HloInstruction*, int64_t> out_idx;
  for (int64_t i = 0; i < static_cast<int64_t>(outputs.size()); ++i) {
    if (!out_idx.try_emplace(outputs[i], i).second) {
      return absl::InvalidArgumentError(
          absl::StrCat("Duplicate fusion output ", outputs[i]->name()));
    }
  }

  // 1. Create a send node for every @all_to_all and an output node for every
  // fusion output, in deterministic post-order.
  PeerOpGraph graph;
  graph.output_node_ids.resize(outputs.size());
  llvm::DenseMap<const HloInstruction*, int32_t> sender_of;
  for (const HloInstruction* cur :
       fusion.fused_instructions_computation()->MakeInstructionPostOrderFrom(
           *root)) {
    if (IsXTileAllToAll(cur)) {
      ABSL_RETURN_IF_ERROR(AddSendNode(cur, fusion, graph, sender_of));
    }
    if (auto it = out_idx.find(cur); it != out_idx.end()) {
      graph.output_node_ids[it->second] =
          static_cast<int32_t>(graph.nodes.size());
      graph.nodes.push_back({.root = cur, .output_index = it->second});
    }
  }

  // 2. Walk backward inside each node to record its parameters, incoming edges,
  // and stage.
  graph.incoming_edges.resize(graph.nodes.size());
  for (int32_t id = 0; id < static_cast<int32_t>(graph.nodes.size()); ++id) {
    AddIncomingEdges(id, sender_of, graph);
  }
  if (graph.world_size == 0) {
    return absl::InvalidArgumentError("Fusion contains no peer ops.");
  }
  return graph;
}

absl::StatusOr<PeerOpTiling> TilePeerOpGraph(
    const PeerOpGraph& graph,
    absl::Span<const std::vector<int64_t>> output_tile_sizes,
    int64_t max_tile_elements, mlir::MLIRContext* absl_nonnull mlir_context) {
  if (graph.output_node_ids.empty() ||
      output_tile_sizes.size() != graph.output_node_ids.size()) {
    return absl::InvalidArgumentError("Expected one output tile per root.");
  }

  std::vector<std::vector<int64_t>> node_tile_sizes(graph.nodes.size());
  std::vector<std::optional<TiledHloComputation>> node_tiled(
      graph.nodes.size());
  std::vector<llvm::SmallVector<const TiledHloInstruction*, 1>>
      edge_tiled_loads(graph.edges.size());
  for (size_t i = 0; i < graph.output_node_ids.size(); ++i) {
    node_tile_sizes[graph.output_node_ids[i]] = output_tile_sizes[i];
  }

  RegisterSymbolicExprStorage(mlir_context);
  SymbolicExprContext* symbolic_expr_context =
      GetSymbolicExprContext(mlir_context);

  // 1. Walk the nodes from last to first, so readers come before senders.
  // For each node:
  //  - Tile it from its output back to the parameters and @all_to_all
  //    results it reads.
  //  - For each @all_to_all it reads, give that op's send node the tile
  //    this node loads.
  // A node that reads only parameters skips the second step.
  for (int32_t id = static_cast<int32_t>(graph.nodes.size()) - 1; id >= 0;
       --id) {
    const PeerOpNode& node = graph.nodes[id];
    const Shape& shape = node.root->shape();
    if (!shape.IsArray() ||
        node_tile_sizes[id].size() != shape.dimensions().size()) {
      return BadTileError(*node.root, node_tile_sizes[id],
                          "tile rank does not match array shape");
    }
    if (absl::c_any_of(shape.dimensions(), [](int64_t d) { return d <= 0; })) {
      return BadTileError(*node.root, node_tile_sizes[id],
                          "shape dims must be > 0");
    }
    ABSL_ASSIGN_OR_RETURN(llvm::SmallVector<int64_t> padded_sizes,
                     GetCheckedPaddedTileSizes(*node.root, node_tile_sizes[id],
                                               max_tile_elements));
    node_tile_sizes[id].assign(padded_sizes.begin(), padded_sizes.end());
    if (IsXTileAllToAll(node.root) && node_tile_sizes[id][0] != 1) {
      return absl::InvalidArgumentError(
          absl::StrCat("Tile spans multiple peers on ", node.root->name()));
    }
    const HloInstruction* tiled_root =
        node.sends() ? node.root->operand(0) : node.root;
    ABSL_ASSIGN_OR_RETURN(
        node_tiled[id],
        TilePeerSubgraph(tiled_root, node.tile_boundaries, node_tile_sizes[id],
                         symbolic_expr_context));
    if (graph.incoming_edges[id].empty()) {
      continue;
    }

    LeafInstMap leaves;
    CollectBoundaryLeaves(node_tiled[id]->tiled_root_region(),
                          node.tile_boundaries, leaves);

    // Propagate the loaded tile shape back to each sender node. Every load of
    // the same @all_to_all must agree on one tile shape. Dim 0 is the GPU dim
    // and must be 1, which is checked when the sender node is tiled.
    for (size_t e : graph.incoming_edges[id]) {
      const PeerOpEdge& edge = graph.edges[e];
      std::vector<int64_t>& from_tile = node_tile_sizes[edge.from];
      const HloInstruction* exchange = graph.nodes[edge.from].root;
      auto it = leaves.find(exchange);
      if (it == leaves.end()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Missing tiled leaf ", exchange->name()));
      }
      for (const TiledHloInstruction* ti : it->second) {
        ABSL_ASSIGN_OR_RETURN(llvm::SmallVector<int64_t> ts,
                         ti->tile().GetStaticTileSizes());
        if (from_tile.empty()) {
          from_tile.assign(ts.begin(), ts.end());
        } else if (!absl::c_equal(from_tile, ts)) {
          return absl::InvalidArgumentError(
              absl::StrCat("Conflicting tiles for ", exchange->name()));
        }
      }
      edge_tiled_loads[e].assign(it->second.begin(), it->second.end());
    }
  }

  PeerOpTiling tiling;
  tiling.nodes.reserve(graph.nodes.size());
  for (size_t i = 0; i < graph.nodes.size(); ++i) {
    tiling.nodes.push_back({.tile_sizes = std::move(node_tile_sizes[i]),
                            .tiled = *std::move(node_tiled[i])});
  }
  tiling.edge_needs.assign(graph.edges.size(), EdgePeerNeed::kNone);
  tiling.edge_tiled_loads = std::move(edge_tiled_loads);

  // 2. For each node, decide which output dim is split by GPU, classify what
  // each incoming edge waits for, and count the node's tiles.
  for (int32_t id = 0; id < static_cast<int32_t>(graph.nodes.size()); ++id) {
    ClassifyIncomingEdges(graph, id, tiling);
    CountNodeTiles(graph.nodes[id].root->shape(), graph.world_size,
                   tiling.nodes[id]);
  }
  return tiling;
}

absl::StatusOr<BarrierStep> ResolveEdgeBarrier(const PeerSchedule& producer,
                                               const PeerSchedule& consumer,
                                               EdgePeerNeed need,
                                               TileOrder tile_order,
                                               int32_t world_size,
                                               int64_t grid_size) {
  // Each side is either not split by GPU, or split into one group per GPU with
  // the same number of blocks in every group.
  auto is_bad_split = [world_size](const PeerSchedule& s) {
    return (s.num_groups != 1 && s.num_groups != world_size) ||
           (s.num_groups > 1 && s.num_blocks % s.num_groups != 0);
  };
  if (world_size <= 0 || is_bad_split(producer) || is_bad_split(consumer)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Barrier needs num_groups of 1 or world_size with a whole positive "
        "number of blocks per group (producer=%d blocks/%d groups, "
        "consumer=%d blocks/%d groups, W=%d).",
        producer.num_blocks, producer.num_groups, consumer.num_blocks,
        consumer.num_groups, world_size));
  }
  const int32_t producer_stride = producer.stride();
  const int32_t consumer_stride = consumer.stride();
  const int32_t producer_blocks = producer.num_blocks;
  const int32_t consumer_blocks = consumer.num_blocks;
  const bool same_work = producer.start_block == consumer.start_block &&
                         producer.tiles_per_group == consumer.tiles_per_group &&
                         tile_order == TileOrder::kSame;
  // The sender has one group of blocks per GPU. `grid_size` may be a positive
  // multiple of `producer_blocks`. Blocks past `producer_blocks` only wait for
  // each other. Example: with `grid_size = 256` and 128 sender blocks, blocks
  // 128..255 pair among themselves and never with blocks 0..127.
  const bool producer_grouped =
      producer.num_groups > 1 && producer_stride > 0 &&
      producer_blocks == int64_t{world_size} * producer_stride &&
      grid_size > 0 && grid_size % producer_blocks == 0;
  // When `producer_stride == 1`, each sender group has only 1 block, so that
  // single block writes every tile of its group before signaling. Readers can
  // then wait on that block regardless of tile order or start block.
  if (need == EdgePeerNeed::kOnePeer && producer_grouped &&
      consumer.num_groups > 1 && consumer_blocks == producer_blocks &&
      (same_work || producer_stride == 1)) {
    return BarrierStep{BarrierMode::kPairwiseSymmetric, producer_stride};
  }
  const bool consumer_matches_stride =
      consumer.num_groups > 1 ? (consumer_blocks == producer_blocks)
                              : (consumer_blocks == producer_stride);
  if (need == EdgePeerNeed::kAllPeers && producer_grouped &&
      ((consumer_matches_stride && same_work) ||
       (producer_stride == 1 && consumer_blocks > 0 &&
        consumer_blocks <= producer_blocks))) {
    return BarrierStep{BarrierMode::kProducerSymmetric, producer_stride};
  }
  if (need == EdgePeerNeed::kAllPeers && producer.num_groups == 1 &&
      consumer.num_groups == 1 && producer_blocks > 0 &&
      producer_blocks == consumer_blocks && grid_size >= producer_blocks &&
      // In kSymmetric, block b waits only for block b on each GPU, never for
      // other block indices. That covers all read tiles only when 1 block wrote
      // everything on each GPU, or when there is 1 GPU and block b reads the
      // exact tiles it just wrote.
      (producer_blocks == 1 || (world_size == 1 && same_work))) {
    return BarrierStep{BarrierMode::kSymmetric, 0};
  }
  return absl::InvalidArgumentError(absl::StrFormat(
      "No valid barrier mode (producer stride=%d blocks=%d tiles=%d, "
      "consumer stride=%d blocks=%d tiles=%d, need=%d, same_order=%d, W=%d, "
      "grid=%d).",
      producer_stride, producer_blocks, producer.tiles_per_group,
      consumer_stride, consumer_blocks, consumer.tiles_per_group,
      static_cast<int>(need), tile_order == TileOrder::kSame, world_size,
      grid_size));
}

std::optional<BarrierStep> MergeEdgeBarriers(const BarrierStep& a,
                                             const BarrierStep& b) {
  if (a.signal_stride != b.signal_stride) {
    return std::nullopt;
  }
  if (a.mode == b.mode) {
    return a;
  }
  const bool pairwise_and_producer =
      (a.mode == BarrierMode::kPairwiseSymmetric &&
       b.mode == BarrierMode::kProducerSymmetric) ||
      (a.mode == BarrierMode::kProducerSymmetric &&
       b.mode == BarrierMode::kPairwiseSymmetric);
  if (pairwise_and_producer) {
    return BarrierStep{BarrierMode::kProducerSymmetric, a.signal_stride};
  }
  return std::nullopt;
}

namespace {

// Symbolic variables describing which tile a reader block is computing, used
// to express both reader and sender tile numbers as formulas.
// Example: reader `f32[256,64]` with 16x16 tiles on 2 GPUs, `peer_dim = 0`:
//
//   variable  range  meaning
//   peer      0..1   GPU whose slice holds the tile
//   c0        0..7   tile row inside that GPU's slice
//   c1        0..3   tile column
//
// The full output tile row is `peer * 8 + c0`, which replaces tiling dim 0
// inside load offset formulas.
struct ReaderVariables {
  // One dimension variable per reader output dim: c0, c1, and so on.
  std::vector<IndexingMap::Variable> dims;
  // Symbol variables: `peer` first when the reader has a `peer_dim`, followed
  // by one symbol per loop dim such as a reduction or contracting dim.
  std::vector<IndexingMap::Variable> symbols;
  // Symbolic expressions for the reader's tile coordinates inside one GPU
  // slice.
  llvm::SmallVector<SymbolicExpr> coords;
  // Replacement expression for each tiling dim when rewriting a load's offset.
  // An empty entry keeps that tiling dim unchanged.
  llvm::SmallVector<SymbolicExpr> substitutions;
};

void CheckReaderTilingInvariants(const TiledPeerOpNode& consumer_node,
                                 int32_t world_size) {
  const llvm::SmallVector<TilingSpace::DimensionInfo, 4> space_dims =
      consumer_node.tiled.tiling_space().dimensions();
  const int64_t rank = consumer_node.dim_tile_counts.size();
  CHECK_GT(world_size, 0) << "peer-op graph must have at least 1 GPU";
  CHECK_GE(static_cast<int64_t>(space_dims.size()), rank)
      << "tiling space has fewer dims than the reader's output rank";
  for (int64_t d = 0; d < static_cast<int64_t>(space_dims.size()); ++d) {
    if (d < rank) {
      CHECK(space_dims[d].type == TilingSpace::DimensionSemantics::kParallel)
          << "tiling dim " << d << " should be the parallel dim for output dim "
          << d << "; output dims must come first";
      CHECK_EQ(space_dims[d].dim_position, d)
          << "tiling dim " << d << " maps to output dim "
          << space_dims[d].dim_position << "; output dims must be in order";
      CHECK_GT(consumer_node.dim_tile_counts[d], 0)
          << "output dim " << d << " has no tiles";
    } else {
      CHECK(space_dims[d].type == TilingSpace::DimensionSemantics::kSequential)
          << "tiling dim " << d
          << " after the output dims should be a reduce or contracting dim";
    }
  }
}

// Populates `dims`, `coords`, and the `peer` symbol for the reader's output
// dimensions in order.
// Example: 2 GPUs, `peer_dim = 0`, 8 tile rows per GPU.
// Adds dim `c0` in [0, 7] and symbol `peer` in [0, 1], and sets
// `substitutions[0] = peer * 8 + c0` so load offsets see the full tile row.
void AddReaderParallelDims(const TiledPeerOpNode& consumer_node,
                           int32_t world_size,
                           SymbolicExprContext* symbolic_expr_context,
                           ReaderVariables& vars) {
  const int64_t consumer_rank = consumer_node.dim_tile_counts.size();
  for (int64_t d = 0; d < consumer_rank; ++d) {
    const int64_t tile_count = consumer_node.dim_tile_counts[d];
    vars.dims.emplace_back(Interval{0, tile_count - 1}, absl::StrCat("c", d));
    vars.coords.push_back(CreateDimExpr(d, symbolic_expr_context));
    if (consumer_node.peer_dim == d) {
      vars.symbols.emplace_back(Interval{0, world_size - 1}, "peer");
      SymbolicExpr peer_symbol = CreateSymbolExpr(0, symbolic_expr_context);
      vars.substitutions[d] = peer_symbol * tile_count + vars.coords[d];
    }
  }
}

// Adds one symbol per sequential loop dimension, such as a reduced dim or a
// dot contracting dim, and maps that tiling dim to the new symbol.
// Example: when `peer` is symbol 0 and a reduction has 4 loop steps, adds
// symbol `k1` in [0, 3] and sets `substitutions[d] = k1`.
//  - Returns false if any sequential dim has 0 tiles.
bool AddReaderSequentialDims(
    const TilingSpace& tiling_space,
    absl::Span<const TilingSpace::DimensionInfo> space_dims,
    int64_t consumer_rank, SymbolicExprContext* symbolic_expr_context,
    ReaderVariables& vars) {
  for (int64_t d = consumer_rank; d < static_cast<int64_t>(space_dims.size());
       ++d) {
    const int64_t num_tiles = tiling_space.GetNumTiles(space_dims[d]);
    // An empty range, such as a size-0 reduce dim, causes IndexingMap to
    // simplify every expression to 0 and falsely report kSame.
    if (num_tiles <= 0) {
      return false;
    }
    const int64_t symbol_id = vars.symbols.size();
    vars.symbols.emplace_back(Interval{0, num_tiles - 1},
                              absl::StrCat("k", symbol_id));
    vars.substitutions[d] = CreateSymbolExpr(symbol_id, symbolic_expr_context);
  }
  return true;
}

// Builds the ReaderVariables for `consumer_node`.
// Example: 2 GPUs, a 1-D reader output with 8 tiles per GPU slice on
// `peer_dim = 0`, reduced in 4 loop steps. Tiling dim 0 is the output dim and
// tiling dim 1 is the loop:
//
//   variable  range  used in substitutions
//   c0        0..7   dim 0 becomes peer * 8 + c0
//   peer      0..1   dim 0 becomes peer * 8 + c0
//   k1        0..3   dim 1 becomes k1
//
//  - Returns nullopt if the tiling uses runtime offsets, such as from a
//    dynamic-slice, because tile equality cannot be proved statically.
//  - Returns nullopt if any sequential loop dim has 0 steps.
std::optional<ReaderVariables> BuildReaderVariables(
    const TiledPeerOpNode& consumer_node, int32_t world_size) {
  const TilingSpace& tiling_space = consumer_node.tiled.tiling_space();
  if (tiling_space.num_rt_vars() != 0) {
    return std::nullopt;
  }
  CheckReaderTilingInvariants(consumer_node, world_size);
  const llvm::SmallVector<TilingSpace::DimensionInfo, 4> space_dims =
      tiling_space.dimensions();
  const int64_t consumer_rank = consumer_node.dim_tile_counts.size();
  SymbolicExprContext* symbolic_expr_context =
      tiling_space.symbolic_expr_context();
  ReaderVariables vars;
  vars.dims.reserve(consumer_rank);
  vars.coords.reserve(consumer_rank);
  vars.substitutions.resize(space_dims.size());
  AddReaderParallelDims(consumer_node, world_size, symbolic_expr_context, vars);
  if (!AddReaderSequentialDims(tiling_space, space_dims, consumer_rank,
                               symbolic_expr_context, vars)) {
    return std::nullopt;
  }
  return vars;
}

// Simplifies `expr` using the known value ranges in `vars`.
// Example: with `c0` in [0, 7], `(c0 * 16) floordiv 128` simplifies to 0.
SymbolicExpr SimplifyWithReaderRanges(
    SymbolicExpr expr, const ReaderVariables& vars,
    SymbolicExprContext* symbolic_expr_context) {
  IndexingMap indexing_map(
      SymbolicMap::Get(symbolic_expr_context, vars.dims.size(),
                       vars.symbols.size(), {expr}),
      vars.dims, vars.symbols, {});
  indexing_map.Simplify();
  return indexing_map.GetSymbolicMap().GetResult(0);
}

// Computes which sender tile `load` reads, expressed in the reader's variables.
// Example: sender tile size [1, 16] and load offset `c0 * 16` on dim 1.
// Dividing the offset by 16 gives sender tile coordinates `{0, c0}`.
//  - Dim 0 is the GPU dim and is left as 0 because the barrier matches GPUs.
//  - Returns nullopt if `load` has a different rank than `sender_tile_sizes`.
//  - For any dim other than 0 with `sender_tile_sizes[dim] > 1`, returns
//    nullopt if the load stride is not 1 or the offset is not a multiple of
//    the tile size.
std::optional<llvm::SmallVector<SymbolicExpr>> SenderTileCoords(
    const TiledHloInstruction& load,
    absl::Span<const int64_t> sender_tile_sizes, const ReaderVariables& vars,
    SymbolicExprContext* symbolic_expr_context) {
  const int64_t sender_rank = sender_tile_sizes.size();
  if (load.tile().num_dim_tiles() != sender_rank) {
    return std::nullopt;
  }
  const SymbolicExpr zero = CreateSymbolicConstant(0, symbolic_expr_context);
  const SymbolicExpr one = CreateSymbolicConstant(1, symbolic_expr_context);
  llvm::SmallVector<SymbolicExpr> sender_coords(sender_rank, zero);
  for (int64_t dim = 1; dim < sender_rank; ++dim) {
    const DimTile& dim_tile = load.tile().dim_tiles()[dim];
    const SymbolicExpr offset =
        dim_tile.offset.ReplaceVariables(vars.substitutions);
    const SymbolicExpr stride =
        dim_tile.stride.ReplaceVariables(vars.substitutions);
    const int64_t tile_size = sender_tile_sizes[dim];
    if (tile_size > 1 &&
        (SimplifyWithReaderRanges(stride, vars, symbolic_expr_context) != one ||
         SimplifyWithReaderRanges(offset % tile_size, vars,
                                  symbolic_expr_context) != zero)) {
      return std::nullopt;
    }
    sender_coords[dim] = SimplifyWithReaderRanges(offset.floorDiv(tile_size),
                                                  vars, symbolic_expr_context);
  }
  return sender_coords;
}

}  // namespace

TileOrder CompareTileOrder(const PeerOpGraph& graph, const PeerOpTiling& tiling,
                           size_t edge_index) {
  const PeerOpEdge& edge = graph.edges[edge_index];
  const TiledPeerOpNode& producer_node = tiling.nodes[edge.from];
  const TiledPeerOpNode& consumer_node = tiling.nodes[edge.to];
  absl::Span<const TiledHloInstruction* const> tiled_loads =
      tiling.edge_tiled_loads[edge_index];
  if (tiled_loads.empty()) {
    return TileOrder::kDifferent;
  }
  // 1. Give each reader tiling dim a symbolic variable and range.
  std::optional<ReaderVariables> vars =
      BuildReaderVariables(consumer_node, graph.world_size);
  if (!vars.has_value()) {
    return TileOrder::kDifferent;
  }
  // 2. Linearize the reader's tile coordinates row by row, last dim fastest.
  //    Example: an 8x4 tile grid gives tile number `c0 * 4 + c1`.
  SymbolicExprContext* symbolic_expr_context =
      consumer_node.tiled.tiling_space().symbolic_expr_context();
  const SymbolicExpr zero = CreateSymbolicConstant(0, symbolic_expr_context);
  const SymbolicExpr reader_tile = LinearizeShape(
      consumer_node.dim_tile_counts, vars->coords, symbolic_expr_context);
  // 3. Check that every load reads the sender tile with the same tile number.
  for (const TiledHloInstruction* tiled_load : tiled_loads) {
    std::optional<llvm::SmallVector<SymbolicExpr>> sender_coords =
        SenderTileCoords(*tiled_load, producer_node.tile_sizes, *vars,
                         symbolic_expr_context);
    if (!sender_coords.has_value()) {
      return TileOrder::kDifferent;
    }
    const SymbolicExpr sender_tile = LinearizeShape(
        producer_node.dim_tile_counts, *sender_coords, symbolic_expr_context);
    if (SimplifyWithReaderRanges(sender_tile - reader_tile, *vars,
                                 symbolic_expr_context) != zero) {
      return TileOrder::kDifferent;
    }
  }
  return TileOrder::kSame;
}

namespace {

constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();

int64_t PhaseTileCount(const PeerOpTiling& tiling, const ComputePhase& phase) {
  int64_t tiles = 0;
  for (int32_t id : phase.node_ids) {
    tiles += tiling.nodes[id].num_tiles;
  }
  return tiles;
}

// Computes how many blocks each group gets in `stage`.
// Sums each phase's tiles per group and caps the total at
// `max_blocks / groups`.
// Example: 2 GPUs, `max_blocks = 128` gives a cap of 128 / 2 = 64 blocks per
// group. Two GPU-split phases with 20 and 30 total tiles have 10 and 15 tiles
// per slice, which adds up to 25 blocks per group.
//  - Returns UnimplementedError if `stage` mixes GPU-split and unsplit nodes.
//  - Returns InvalidArgumentError if the result is 0, such as when
//    `max_blocks < groups`.
absl::StatusOr<int32_t> CountStageBlocksPerGroup(const PeerOpTiling& tiling,
                                                 int32_t groups,
                                                 int64_t max_blocks,
                                                 const ComputeStep& stage) {
  const bool split = groups > 1;
  const int64_t cap = max_blocks / groups;
  int64_t blocks_per_group = 0;
  for (const ComputePhase& phase : stage.phases) {
    if (tiling.nodes[phase.node_ids.front()].peer_dim.has_value() != split) {
      return absl::UnimplementedError(
          "Mixed GPU-split and unsplit phases in one stage are not supported.");
    }
    blocks_per_group += std::min(PhaseTileCount(tiling, phase) / groups,
                                 cap - blocks_per_group);
  }
  if (blocks_per_group == 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Cannot fit plan in %d blocks.", max_blocks));
  }
  return static_cast<int32_t>(blocks_per_group);
}

// Assigns each phase in `stage` its PeerSchedule under `max_blocks`.
// Example: `max_blocks = 8` on 2 GPUs caps each group at 4 blocks, with
// two phases of 5 and 3 tiles per group. Phase 0 starts at block 0 and leaves
// its extra tile on block 0. Phase 1 then starts at `(0 + 5) % 4 = 1`, so
// blocks 1, 2, and 3 take phase 1's 3 tiles and every block ends up with 2
// tiles.
//  - Returns InvalidArgumentError if any phase needs more than INT32_MAX
//    tiles per block.
absl::Status AssignStageBlocks(const PeerOpTiling& tiling, int32_t world_size,
                               int64_t max_blocks, ComputeStep& stage) {
  const int32_t groups =
      tiling.nodes[stage.phases.front().node_ids.front()].peer_dim.has_value()
          ? world_size
          : 1;
  ABSL_ASSIGN_OR_RETURN(const int32_t blocks_per_group,
                   CountStageBlocksPerGroup(tiling, groups, max_blocks, stage));
  int32_t start = 0;
  for (ComputePhase& phase : stage.phases) {
    const int64_t tiles_per_group = PhaseTileCount(tiling, phase) / groups;
    if (CeilOfRatio<int64_t>(tiles_per_group, blocks_per_group) > kMaxInt32) {
      return absl::InvalidArgumentError(
          "Plan needs more than INT32_MAX tiles per block.");
    }
    phase.schedule = {
        .num_blocks = groups * blocks_per_group,
        .num_groups = groups,
        .start_block = start,
        .group_dim = tiling.nodes[phase.node_ids.front()].peer_dim.value_or(0),
        .tiles_per_group = tiles_per_group};
    start = (int64_t{start} + tiles_per_group) % blocks_per_group;
  }
  return absl::OkStatus();
}

// Picks one BarrierStep that satisfies every edge in `graph`, reused at all
// stage boundaries.
// Example: 2 GPUs, edge 0 needs pairwise-symmetric with stride 4 and edge 1
// needs producer-symmetric with stride 4. Merging them returns
// producer-symmetric with stride 4, because waiting for all GPUs already
// covers waiting for the single GPU that pairwise needs.
//  - One barrier is shared across all boundaries because all barriers share
//    one signal buffer today.
//  - Crashes with a CHECK, instead of returning an error, in two cases that
//    never happen for graphs built by BuildPeerOpGraph and TilePeerOpGraph:
//    - The graph has no edges. Every @all_to_all in such a graph has at
//      least one reader, so there is always an edge.
//    - Two edges need barriers that cannot be combined. Each barrier's stride
//      is its sending stage's blocks per group. A sending stage with a
//      different count from the stage before it already fails in
//      ResolveEdgeBarrier, so every barrier has the same stride.
//  - Returns any InvalidArgumentError from ResolveEdgeBarrier.
absl::StatusOr<BarrierStep> ResolveKernelBarrier(
    const PeerOpGraph& graph, const PeerOpTiling& tiling,
    absl::Span<const ComputeStep> stages,
    absl::Span<const size_t> phase_of_node, int64_t grid_size) {
  auto node_index_in_phase = [](const ComputePhase& phase, int32_t id) {
    return absl::c_find(phase.node_ids, id) - phase.node_ids.begin();
  };
  std::optional<BarrierStep> resolved;
  for (size_t e = 0; e < graph.edges.size(); ++e) {
    const PeerOpEdge& edge = graph.edges[e];
    const ComputePhase& producer_phase =
        stages[graph.nodes[edge.from].stage].phases[phase_of_node[edge.from]];
    const ComputePhase& consumer_phase =
        stages[graph.nodes[edge.to].stage].phases[phase_of_node[edge.to]];
    TF_RET_CHECK(
        producer_phase.is_loop == consumer_phase.is_loop &&
        (!producer_phase.is_loop ||
         (producer_phase.node_ids.size() == consumer_phase.node_ids.size() &&
          node_index_in_phase(producer_phase, edge.from) ==
              node_index_in_phase(consumer_phase, edge.to))))
        << "looped phases do not line up on edge from node " << edge.from
        << " to node " << edge.to;
    ABSL_ASSIGN_OR_RETURN(
        BarrierStep edge_barrier,
        ResolveEdgeBarrier(producer_phase.schedule, consumer_phase.schedule,
                           tiling.edge_needs[e],
                           CompareTileOrder(graph, tiling, e), graph.world_size,
                           grid_size));
    if (!resolved.has_value()) {
      resolved = edge_barrier;
      continue;
    }
    const BarrierStep previous = *resolved;
    resolved = MergeEdgeBarriers(previous, edge_barrier);
    CHECK(resolved.has_value())
        << "edge " << e << " needs barrier mode "
        << stringifyBarrierMode(edge_barrier.mode).str() << " stride "
        << edge_barrier.signal_stride << ", which can't merge with mode "
        << stringifyBarrierMode(previous.mode).str() << " stride "
        << previous.signal_stride
        << "; every sending stage should use the same signal stride";
  }
  CHECK(resolved.has_value()) << "peer-op graph has no edges";
  return *resolved;
}

// True if `phase` writes fusion outputs.
//  - A phase never mixes outputs and sends, so the first node is enough.
bool IsOutputPhase(const PeerOpGraph& graph, const ComputePhase& phase) {
  return !graph.nodes[phase.node_ids.front()].sends();
}

// Returns true if `a` and `b` assign the same tiles to the same blocks.
bool SameTileMapping(const PeerSchedule& a, const PeerSchedule& b) {
  return a.num_blocks == b.num_blocks && a.num_groups == b.num_groups &&
         a.group_dim == b.group_dim && a.tiles_per_group == b.tiles_per_group &&
         a.start_block == b.start_block;
}

// Combines output phases in one stage that share the same schedule, and moves
// each combined phase to the front of the stage. See
// PhasedKernelPlanOptions::phase_combining for an example.
//  - Send phases and unmatched output phases stay in their relative order.
void BatchOutputPhases(const PeerOpGraph& graph,
                       std::vector<ComputePhase>& phases) {
  std::vector<ComputePhase> result;
  result.reserve(phases.size());
  for (ComputePhase& phase : phases) {
    if (!IsOutputPhase(graph, phase)) {
      result.push_back(std::move(phase));
      continue;
    }
    auto it = absl::c_find_if(result, [&](const ComputePhase& existing) {
      return IsOutputPhase(graph, existing) &&
             SameTileMapping(existing.schedule, phase.schedule);
    });
    if (it != result.end()) {
      it->node_ids.insert(it->node_ids.end(), phase.node_ids.begin(),
                          phase.node_ids.end());
    } else {
      result.push_back(std::move(phase));
    }
  }
  absl::c_stable_partition(result, [&](const ComputePhase& p) {
    return IsOutputPhase(graph, p) && p.node_ids.size() > 1;
  });
  phases = std::move(result);
}

// Largest single-tile size in bytes among the nodes in `phase`.
// Example: two f32 nodes with tile [8] of 32 bytes and tile [8, 8] of 256
// bytes returns 256.
//  - Clamps to INT64_MAX on overflow.
int64_t MaxPhaseTileBytes(const PeerOpGraph& graph, const PeerOpTiling& tiling,
                          const ComputePhase& phase) {
  int64_t max_bytes = 0;
  for (int32_t id : phase.node_ids) {
    const int64_t elements = Product(tiling.nodes[id].tile_sizes);
    const int64_t byte_width =
        primitive_util::ByteWidth(graph.nodes[id].root->shape().element_type());
    if (elements > std::numeric_limits<int64_t>::max() / byte_width) {
      return std::numeric_limits<int64_t>::max();
    }
    max_bytes = std::max(max_bytes, elements * byte_width);
  }
  return max_bytes;
}

// Picks how many tiles one block loads before storing them.
// Example: 128 KB budget, 16 KB tiles, 16 tiles per block, and 1 node.
// The budget fits 128 / 16 = 8 tiles, which is within the cap of 16 tiles per
// block times 1 node, so this returns 8.
//  - Rounds `max_bytes_in_flight / tile_bytes` down to a power of two.
//  - Never returns more than the number of tiles one block handles. That limit
//    is not rounded down to a power of two.
//    Example: out0 and out1 have 4 tiles each, shared by 4 blocks. Each block
//    handles 2 tiles, so the result is at most 2, batched or looped.
//  - Clamps the result to [1, INT32_MAX].
int32_t ComputeUnrollFactor(const PeerOpGraph& graph,
                            const PeerOpTiling& tiling,
                            const ComputePhase& phase,
                            int64_t max_bytes_in_flight) {
  const int64_t tile_bytes = MaxPhaseTileBytes(graph, tiling, phase);
  if (max_bytes_in_flight < tile_bytes) {
    return 1;
  }
  const uint64_t power_of_two =
      std::bit_floor(static_cast<uint64_t>(max_bytes_in_flight / tile_bytes));
  const uint64_t tiles_per_block = phase.schedule.MaxTilesPerBlock();
  // In a looped phase, tiles_per_block already counts the tiles of all nodes.
  const uint64_t total_tiles =
      phase.is_loop ? tiles_per_block : tiles_per_block * phase.node_ids.size();
  return static_cast<int32_t>(
      std::clamp<uint64_t>(std::min(power_of_two, total_tiles), 1, kMaxInt32));
}

// Optionally batches matching output phases in `stage` and sets
// `unroll_factor` on every phase.
// Example: outputs A and B share a schedule and are combined into one phase
// `{A, B}`. Its `unroll_factor` is computed from the larger tile of A and B.
//  - Both send phases and output phases get an `unroll_factor`.
void PlanStagePhases(const PeerOpGraph& graph, const PeerOpTiling& tiling,
                     const PhasedKernelPlanOptions& options,
                     ComputeStep& stage) {
  if (options.phase_combining == PhaseCombining::kBatch) {
    BatchOutputPhases(graph, stage.phases);
  }
  for (ComputePhase& phase : stage.phases) {
    phase.unroll_factor =
        ComputeUnrollFactor(graph, tiling, phase, options.max_bytes_in_flight);
  }
}

// True if op_id can join prev_id's looped phase based on their own ops and
// the send nodes that feed them.
bool CanMergeWithUpstream(const PeerOpGraph& graph, const PeerOpTiling& tiling,
                          absl::Span<const uint8_t> can_merge, int32_t prev_id,
                          int32_t op_id) {
  if (tiling.nodes[prev_id].tile_sizes != tiling.nodes[op_id].tile_sizes ||
      !AreConsecutiveOpsMergeable(graph, graph.nodes[prev_id],
                                  graph.nodes[op_id])) {
    return false;
  }
  absl::Span<const size_t> prev_in = graph.incoming_edges[prev_id];
  absl::Span<const size_t> cur_in = graph.incoming_edges[op_id];
  // Checking only prev_in is enough, like the side effect check in
  // AreConsecutiveOpsMergeable. That function already paired every @all_to_all
  // that prev_id reads with one that op_id reads, so cur_in has the same size.
  if (prev_in.empty()) {
    return true;
  }
  if (prev_in.size() != 1) {
    return false;
  }
  const int32_t prev_from = graph.edges[prev_in.front()].from;
  const int32_t cur_from = graph.edges[cur_in.front()].from;
  // AreConsecutiveOpsMergeable already checked that cur_from is the next
  // exchange after prev_from, so can_merge[cur_from] means they merged.
  return can_merge[cur_from] && OnlyReader(graph, prev_from) == prev_id &&
         OnlyReader(graph, cur_from) == op_id;
}

// Marks each node that joins the node just before it in its stage.
//  - Forward pass: a node joins if its code matches and its senders joined.
//  - Backward pass: a send keeps its mark only if its sole reader joined too.
// Example: stage 0 sends ld0, ld1 feed stage 1 sends x0, x1, which feed
// non-matching outputs out0, out1. The backward pass unmarks x1, then ld1.
std::vector<uint8_t> ComputeMergeFlags(
    const PeerOpGraph& graph, const PeerOpTiling& tiling,
    absl::Span<const llvm::SmallVector<int32_t>> stage_ops) {
  std::vector<uint8_t> can_merge(graph.nodes.size(), 0);
  for (int32_t s = 0; s < graph.num_stages; ++s) {
    for (size_t i = 1; i < stage_ops[s].size(); ++i) {
      can_merge[stage_ops[s][i]] = CanMergeWithUpstream(
          graph, tiling, can_merge, stage_ops[s][i - 1], stage_ops[s][i]);
    }
  }
  for (int32_t s = graph.num_stages - 1; s >= 0; --s) {
    for (size_t i = 1; i < stage_ops[s].size(); ++i) {
      const int32_t op_id = stage_ops[s][i];
      if (can_merge[op_id] && graph.nodes[op_id].sends()) {
        std::optional<int32_t> reader = OnlyReader(graph, op_id);
        can_merge[op_id] = reader.has_value() && can_merge[*reader];
      }
    }
  }
  return can_merge;
}

// Stages from BuildStages, plus where each node ended up.
struct BuiltStages {
  std::vector<ComputeStep> stages;
  // Index of the phase that holds each node, within its stage.
  std::vector<size_t> phase_of_node;
};

// Groups nodes into stages, records each node's phase index inside its stage,
// and assigns blocks to every stage.
//  - When phase_combining is kLoop, consecutive matching nodes share a phase.
//  - Returns InvalidArgumentError if `max_num_blocks` is outside
//    [1, INT32_MAX].
//  - Propagates any error from AssignStageBlocks.
absl::StatusOr<BuiltStages> BuildStages(const PeerOpGraph& graph,
                                        const PeerOpTiling& tiling,
                                        int64_t max_num_blocks,
                                        PhaseCombining phase_combining) {
  if (max_num_blocks <= 0 || max_num_blocks > kMaxInt32) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "max_num_blocks must be in [1, INT32_MAX], got %d.", max_num_blocks));
  }
  TF_RET_CHECK(!graph.nodes.empty() && graph.world_size > 0 &&
               graph.num_stages > 0)
      << "graph: " << graph.nodes.size()
      << " nodes, world_size=" << graph.world_size
      << ", num_stages=" << graph.num_stages;
  TF_RET_CHECK(tiling.nodes.size() == graph.nodes.size())
      << "tiling: " << tiling.nodes.size()
      << " nodes; graph: " << graph.nodes.size() << " nodes";
  std::vector<llvm::SmallVector<int32_t>> stage_ops(graph.num_stages);
  for (int32_t id = 0; id < static_cast<int32_t>(graph.nodes.size()); ++id) {
    stage_ops[graph.nodes[id].stage].push_back(id);
  }
  const std::vector<uint8_t> can_merge =
      phase_combining == PhaseCombining::kLoop
          ? ComputeMergeFlags(graph, tiling, stage_ops)
          : std::vector<uint8_t>(graph.nodes.size(), 0);
  BuiltStages built{
      .stages = std::vector<ComputeStep>(graph.num_stages),
      .phase_of_node = std::vector<size_t>(graph.nodes.size(), 0)};
  for (int32_t s = 0; s < graph.num_stages; ++s) {
    std::vector<ComputePhase>& phases = built.stages[s].phases;
    for (int32_t op_id : stage_ops[s]) {
      if (!can_merge[op_id]) {
        phases.emplace_back();
      }
      built.phase_of_node[op_id] = phases.size() - 1;
      phases.back().node_ids.push_back(op_id);
    }
    for (ComputePhase& phase : phases) {
      phase.is_loop =
          phase_combining == PhaseCombining::kLoop && phase.node_ids.size() > 1;
    }
    ABSL_RETURN_IF_ERROR(AssignStageBlocks(tiling, graph.world_size, max_num_blocks,
                                      built.stages[s]));
  }
  return built;
}

// Fills `block_tiles` and `schedules` for every phase in `stage`.
// Example: a batched phase holding 2 output nodes gets 1 shared `block_tiles`
// and 2 entries in `schedules`, one per output node. A looped phase gets 1
// `block_tiles` and 1 Schedule built for node_ids[0] with one block per group.
absl::Status PopulatePhasePlans(const PeerOpTiling& tiling,
                                ComputeStep& stage) {
  for (ComputePhase& phase : stage.phases) {
    const BlockRangeScheduleOptions range_opts{
        .num_pids = phase.schedule.num_blocks,
        .num_groups = phase.schedule.num_groups,
        .start_block = phase.schedule.start_block,
        .group_dim = phase.schedule.group_dim};
    SymbolicExprContext* ctx =
        tiling.nodes[phase.node_ids.front()].tiled.GetSymbolicExprContext();
    ABSL_ASSIGN_OR_RETURN(
        phase.block_tiles,
        GetBlockTiles(range_opts, phase.schedule.tiles_per_group, ctx));
    BlockRangeScheduleOptions sched_opts = range_opts;
    absl::Span<const int32_t> ids = phase.node_ids;
    if (phase.is_loop) {
      sched_opts.num_pids = phase.schedule.num_groups;
      sched_opts.start_block = 0;
      ids = ids.first(1);
    }
    const int64_t expected_tiles =
        phase.is_loop ? phase.schedule.num_tiles() /
                            static_cast<int64_t>(phase.node_ids.size())
                      : phase.schedule.num_tiles();
    phase.schedules.reserve(ids.size());
    for (int32_t id : ids) {
      ABSL_ASSIGN_OR_RETURN(
          Schedule schedule,
          GetScheduleForNumPids(tiling.nodes[id].tiled, sched_opts));
      TF_RET_CHECK(schedule.num_tiles == expected_tiles)
          << "phase schedule tile count mismatch for node " << id << ": "
          << schedule.num_tiles << " vs " << expected_tiles;
      phase.schedules.push_back(std::move(schedule));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::vector<ComputeStep>> SchedulePhases(
    const PeerOpGraph& graph, const PeerOpTiling& tiling,
    int64_t max_num_blocks) {
  ABSL_ASSIGN_OR_RETURN(BuiltStages built, BuildStages(graph, tiling, max_num_blocks,
                                                  PhaseCombining::kNone));
  return std::move(built.stages);
}

absl::StatusOr<PhasedKernelPlan> BuildPhasedKernelPlan(
    const PeerOpGraph& graph, const PeerOpTiling& tiling,
    const PhasedKernelPlanOptions& options) {
  if (options.max_bytes_in_flight <= 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("max_bytes_in_flight must be > 0, got %d.",
                        options.max_bytes_in_flight));
  }
  ABSL_ASSIGN_OR_RETURN(BuiltStages built,
                   BuildStages(graph, tiling, options.max_num_blocks,
                               options.phase_combining));
  TF_RET_CHECK(tiling.edge_needs.size() == graph.edges.size() &&
               tiling.edge_tiled_loads.size() == graph.edges.size())
      << "tiling: " << tiling.edge_needs.size() << " edge_needs, "
      << tiling.edge_tiled_loads.size()
      << " edge_tiled_loads; graph: " << graph.edges.size() << " edges";
  int64_t grid_size = 0;
  for (const ComputeStep& stage : built.stages) {
    for (const ComputePhase& phase : stage.phases) {
      grid_size = std::max<int64_t>(grid_size, phase.schedule.num_blocks);
    }
  }
  PhasedKernelPlan plan{.grid_size = grid_size};
  ABSL_ASSIGN_OR_RETURN(BarrierStep barrier,
                   ResolveKernelBarrier(graph, tiling, built.stages,
                                        built.phase_of_node, plan.grid_size));
  for (int32_t s = 0; s < graph.num_stages; ++s) {
    PlanStagePhases(graph, tiling, options, built.stages[s]);
    ABSL_RETURN_IF_ERROR(PopulatePhasePlans(tiling, built.stages[s]));
    plan.steps.push_back(std::move(built.stages[s]));
    if (s + 1 < graph.num_stages) {
      plan.steps.push_back(barrier);
    }
  }
  return plan;
}

}  // namespace xla::xtile
