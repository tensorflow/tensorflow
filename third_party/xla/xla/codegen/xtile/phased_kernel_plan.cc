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
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/ir/xtile_attrs.h"
#include "xla/codegen/xtile/peer_ops.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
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

// Example: cross-replica-and-partition with group {0, 1}, 2 partitions -> 2.
//  - One id is a replica that runs one GPU per partition; other modes return 1.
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

// Returns the config of @all_to_all `op`, or InvalidArgumentError if the op
// can't be exchanged.
// Example: groups of 2 GPUs, but op = f32[4,8] (4 rows, one per GPU) -> error.
//  - op has one input with the same shape as its output, and dim 0 > 0.
//  - The config sets group_mode and lists at least one group.
//  - Every group has dim 0 GPUs (counting partitions in
//    cross-replica-and-partition mode).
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

// Adds the send node of @all_to_all `op` and records `op` as an exchange.
// Example: x = @all_to_all(p0) on 2 GPUs -> nodes gets {root = x},
// exchanges gets x, world_size = 2.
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
  graph.exchanges.push_back(op);
  graph.nodes.push_back({.root = op});
  return absl::OkStatus();
}

// Walks back from node `id`'s root, stopping at every @all_to_all it reads.
// For each one, adds an edge from that op's send node to `id`, and records the
// node's parameters and stage.
// Example: x2 = @all_to_all(negate(x1)). x2's send node reads x1, so it gets
// edge {from = x1's send node, to = id}, tile_boundaries = {x1}, stage 1.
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

// Returns true if `reduce` reduces over dim 0 (the GPU dim) of an @all_to_all
// result. Example: x = f32[4,64] from 4 GPUs: reduce over dimensions={0} ->
// true, dimensions={1} -> false.
//  - `input_dim` is the reduced dim of the reduce's input.
//  - `bounds` are the fusion's boundary @all_to_all ops in deterministic order.
//  - Fails if the link from `reduce` back to an @all_to_all in `bounds` can't
//    be computed.
absl::StatusOr<bool> ReducesAllToAllPeerDim(
    const HloFusionAdaptor& adaptor, const HloReduceInstruction& reduce,
    int64_t input_dim, absl::Span<const HloInstruction* const> bounds,
    mlir::MLIRContext* mlir_context) {
  if (bounds.empty()) {
    return false;
  }
  for (const HloInstruction* input : reduce.inputs()) {
    GroupedByOpIndexing grouped = ComputeGroupedOutputToInputIndexing(
        adaptor, HloInstructionAdaptor(*input, &adaptor), mlir_context);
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

// Tiles one node, from `root` back to what it reads.
//  - Stops at the @all_to_all results in `bounds`; fusion parameters are
//    reached as usual.
//  - `tile` is the output tile; sizes are rounded up to a power of two.
//  - A reduce that reduces over the GPU dim of an @all_to_all gets tile
//    size 1 on that dim.
// Example: tile {16, 16} on f32[256,128] -> 16x16 tiles of `root` and of
// everything it reads; reduce-scatter on 4 GPUs reading f32[4,64] -> loop
// reduces 4 rows one at a time.
absl::StatusOr<TiledHloComputation> TilePeerSubgraph(
    const HloInstruction* root, absl::Span<const HloInstruction* const> bounds,
    absl::Span<const int64_t> tile, mlir::MLIRContext* mlir_context) {
  std::unique_ptr<HloFusionAdaptor> adaptor =
      HloFusionAdaptor::ForSubgraph({root}, bounds);
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<TilingSpace> space,
                   TilingSpace::Create(*adaptor, mlir_context));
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
                                              bounds, mlir_context));
      if (reduces_peer) {
        sizes[idx] = 1;
      }
    }
    ++idx;
  }
  // A loop dim can have size 0 (e.g. a reduce over f32[2,0]);
  // GetPaddedTileSizes turns 0 into 1. The caller already checked `tile` with
  // GetCheckedPaddedTileSizes.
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

// Finds the output dim whose tiles each read from a single GPU.
// Example: 2 GPUs, out = f32[256,128] with 16x16 tiles reads
// x = f32[2,128,128]. Rows 0-127 come from GPU 0 and rows 128-255 from GPU
// 1, so tile row t reads GPU t / 8 -> returns dim 0.
//  - Returns nullopt if no dim lines up like that.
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
  // other GPUs. Example, 2 GPUs, tile 8:
  //   out = f32[24]: rows 0-7 from GPU 0, rows 8-15 from GPU 1, rows 16-23
  //   from a local input.
  //   Tile 0 reads GPU 0, tile 1 reads GPU 1, tile 2 reads only local data.
  // Every tile reads at most one GPU, but the check below assumes each GPU
  // owns 24 / 2 = 12 rows. 12 isn't a multiple of 8, so the reader waits for
  // all GPUs. One fix: take each GPU's row count from the @all_to_all (8
  // here) instead of dividing the output size.
  if (g < 0 || g >= rank || root_shape.dimensions(g) % world_size != 0 ||
      (root_shape.dimensions(g) / world_size) % root_tile[g] != 0) {
    return std::nullopt;
  }
  const int64_t inner_g =
      (root_shape.dimensions(g) / world_size) / root_tile[g];
  const SymbolicExpr dim_g = CreateDimExpr(g, tiled_load.tile().mlir_context());
  return offset0 == dim_g.floorDiv(inner_g) ? std::make_optional(g)
                                            : std::nullopt;
}

// Example: out reads x split by GPU on dim 0 -> out.peer_dim = 0 and its
// edge waits for one GPU.
//  - Sets peer_dim on node `id` and the wait kind on each incoming edge.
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

// Example: f32[256,128], tile {16,16}, peer_dim 0, 2 GPUs -> counts {8, 8}
// per GPU, 128 tiles in total.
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

  // 1. Cut at every @all_to_all (its send side) and fusion output in
  // deterministic post-order.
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

  // 2. Walk each node once, stopping at @all_to_all leaves (edges).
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
    ABSL_ASSIGN_OR_RETURN(node_tiled[id],
                     TilePeerSubgraph(tiled_root, node.tile_boundaries,
                                      node_tile_sizes[id], mlir_context));
    if (graph.incoming_edges[id].empty()) {
      continue;
    }

    LeafInstMap leaves;
    CollectBoundaryLeaves(node_tiled[id]->tiled_root_region(),
                          node.tile_boundaries, leaves);

    // The send node's tile is the tile this node loads from the exchange.
    // Its dim 0 (the GPU dim) must be 1; that is checked when the send node
    // is tiled.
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

  // 2. For each node, decide which output dim, if any, is cut by GPU, and
  // what each reader waits for.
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
  // The sender has one group of blocks per GPU. grid_size may be a multiple
  // of its block count: the extra blocks only pair up with each other.
  const bool producer_grouped =
      producer.num_groups > 1 && producer_stride > 0 &&
      producer_blocks == int64_t{world_size} * producer_stride &&
      grid_size > 0 && grid_size % producer_blocks == 0;
  // One producer block per group (producer_stride == 1), or one producer
  // block in total (producer_blocks == 1):
  //  - That block writes every tile of its group before it signals.
  //  - So the reader can wait for just that block, whatever order it reads in.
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
      // Else each sender block would have to write every tile to every GPU.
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

// Named variables for the reader's tile position, used to write tile numbers
// as symbolic expressions.
// Example: reader f32[256,64], 16x16 tiles, 2 GPUs, split on dim 0:
//
//   peer = GPU whose part holds the tile   (0-1)
//   c0   = tile row inside that part       (0-7)
//   c1   = tile column                     (0-3)
//   full tile row = peer * 8 + c0
struct ReaderVariables {
  // One per reader tile dim: c0, c1, ...
  std::vector<IndexingMap::Variable> dims;
  // `peer` first, then one per sequential dim (a reduced dim or a dot's
  // contracting dim).
  std::vector<IndexingMap::Variable> symbols;
  // The reader's tile coordinates.
  llvm::SmallVector<SymbolicExpr> coords;
  // What replaces each tiling dim in a load's offset. Empty means "keep it".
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

// Adds reader parallel dims 0..rank-1 in output order.
// Example: 2 GPUs, peer_dim 0, 8 tiles/GPU -> c0 in [0,7], peer in [0,1],
// substitutions[0] = peer * 8 + c0.
void AddReaderParallelDims(const TiledPeerOpNode& consumer_node,
                           int32_t world_size, mlir::MLIRContext* mlir_context,
                           ReaderVariables& vars) {
  const int64_t consumer_rank = consumer_node.dim_tile_counts.size();
  for (int64_t d = 0; d < consumer_rank; ++d) {
    const int64_t tile_count = consumer_node.dim_tile_counts[d];
    vars.dims.emplace_back(Interval{0, tile_count - 1}, absl::StrCat("c", d));
    vars.coords.push_back(CreateDimExpr(d, mlir_context));
    if (consumer_node.peer_dim == d) {
      vars.symbols.emplace_back(Interval{0, world_size - 1}, "peer");
      SymbolicExpr peer_symbol =
          CreateSymbolExpr(0, consumer_rank, mlir_context);
      vars.substitutions[d] = peer_symbol * tile_count + vars.coords[d];
    }
  }
}

// Adds the remaining tiling dims as sequential symbols (reduced or contracting
// dims).
// Example: 4 reduce steps after peer -> k1 in [0,3], substitutions[d] = k1.
bool AddReaderSequentialDims(
    const TilingSpace& tiling_space,
    absl::Span<const TilingSpace::DimensionInfo> space_dims,
    int64_t consumer_rank, mlir::MLIRContext* mlir_context,
    ReaderVariables& vars) {
  for (int64_t d = consumer_rank; d < static_cast<int64_t>(space_dims.size());
       ++d) {
    const int64_t num_tiles = tiling_space.GetNumTiles(space_dims[d]);
    // Empty ranges (e.g. a 0-sized reduce dim) make IndexingMap simplify every
    // expression to 0 and falsely report kSame.
    if (num_tiles <= 0) {
      return false;
    }
    const int64_t symbol_id = vars.symbols.size();
    vars.symbols.emplace_back(Interval{0, num_tiles - 1},
                              absl::StrCat("k", symbol_id));
    vars.substitutions[d] =
        CreateSymbolExpr(symbol_id, consumer_rank, mlir_context);
  }
  return true;
}

// Gives each reader tiling dim a symbolic variable and range.
// Example: 2 GPUs, 8 tiles/GPU on peer_dim 0, 4 reduce steps -> c0 in [0,7],
// peer in [0,1], k1 in [0,3], substitutions = {peer * 8 + c0, k1}.
//  - Returns nullopt if the tiling uses runtime offsets (e.g. dynamic-slice).
//  - Returns nullopt if a reduce dim has 0 steps.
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
  mlir::MLIRContext* mlir_context = tiling_space.mlir_context();
  ReaderVariables vars;
  vars.dims.reserve(consumer_rank);
  vars.coords.reserve(consumer_rank);
  vars.substitutions.resize(space_dims.size());
  AddReaderParallelDims(consumer_node, world_size, mlir_context, vars);
  if (!AddReaderSequentialDims(tiling_space, space_dims, consumer_rank,
                               mlir_context, vars)) {
    return std::nullopt;
  }
  return vars;
}

// Simplifies `expr` using the ranges of the reader's variables.
// Example: c0 in [0,7] -> (c0 * 16) floordiv 16 becomes c0.
SymbolicExpr SimplifyWithReaderRanges(SymbolicExpr expr,
                                      const ReaderVariables& vars,
                                      mlir::MLIRContext* mlir_context) {
  IndexingMap indexing_map(SymbolicMap::Get(mlir_context, vars.dims.size(),
                                            vars.symbols.size(), {expr}),
                           vars.dims, vars.symbols, {});
  indexing_map.Simplify();
  return indexing_map.GetSymbolicMap().GetResult(0);
}

// Which sender tile a load reads, written in the reader's variables.
// Example: sender tiles of 1x16, load offset c0 * 16 on dim 1 -> sender tile
// coords {0, c0}.
//  - Dim 0 is the GPU dim; it is left as 0 (the barrier handles it).
//  - Returns nullopt if the load's rank differs, it doesn't start on a sender
//    tile boundary, or it skips elements (stride != 1).
std::optional<llvm::SmallVector<SymbolicExpr>> SenderTileCoords(
    const TiledHloInstruction& load,
    absl::Span<const int64_t> sender_tile_sizes, const ReaderVariables& vars,
    mlir::MLIRContext* mlir_context) {
  const int64_t sender_rank = sender_tile_sizes.size();
  if (load.tile().num_dim_tiles() != sender_rank) {
    return std::nullopt;
  }
  const SymbolicExpr zero = CreateSymbolicConstant(0, mlir_context);
  const SymbolicExpr one = CreateSymbolicConstant(1, mlir_context);
  llvm::SmallVector<SymbolicExpr> sender_coords(sender_rank, zero);
  for (int64_t dim = 1; dim < sender_rank; ++dim) {
    const DimTile& dim_tile = load.tile().dim_tiles()[dim];
    const SymbolicExpr offset =
        dim_tile.offset.ReplaceVariables(vars.substitutions);
    const SymbolicExpr stride =
        dim_tile.stride.ReplaceVariables(vars.substitutions);
    const int64_t tile_size = sender_tile_sizes[dim];
    if (tile_size > 1 &&
        (SimplifyWithReaderRanges(stride, vars, mlir_context) != one ||
         SimplifyWithReaderRanges(offset % tile_size, vars, mlir_context) !=
             zero)) {
      return std::nullopt;
    }
    sender_coords[dim] = SimplifyWithReaderRanges(offset.floorDiv(tile_size),
                                                  vars, mlir_context);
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
  // 1. Give each reader tile dim a variable.
  //    Example: 2 GPUs, 8 tiles per GPU -> tile = peer * 8 + c0.
  std::optional<ReaderVariables> vars =
      BuildReaderVariables(consumer_node, graph.world_size);
  if (!vars.has_value()) {
    return TileOrder::kDifferent;
  }
  // 2. Write the reader's tile number row by row (last dim fastest).
  //    Example: 16x8 tiles -> c0 * 8 + c1.
  mlir::MLIRContext* mlir_context =
      consumer_node.tiled.tiling_space().mlir_context();
  const SymbolicExpr zero = CreateSymbolicConstant(0, mlir_context);
  const SymbolicExpr reader_tile =
      LinearizeShape(consumer_node.dim_tile_counts, vars->coords, mlir_context);
  // 3. Check that every load reads the sender tile with the same tile number.
  for (const TiledHloInstruction* tiled_load : tiled_loads) {
    std::optional<llvm::SmallVector<SymbolicExpr>> sender_coords =
        SenderTileCoords(*tiled_load, producer_node.tile_sizes, *vars,
                         mlir_context);
    if (!sender_coords.has_value()) {
      return TileOrder::kDifferent;
    }
    const SymbolicExpr sender_tile = LinearizeShape(
        producer_node.dim_tile_counts, *sender_coords, mlir_context);
    if (SimplifyWithReaderRanges(sender_tile - reader_tile, *vars,
                                 mlir_context) != zero) {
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

// Counts blocks per group for one stage, capped at `max_blocks / groups`.
// Example: 2 GPUs, max 128, GPU-split phases of 20 and 30 total tiles
// (10 and 15 per GPU) -> 25 blocks per GPU.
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
// Example: 2 GPUs, 4 blocks/GPU, phases of 5 and 3 tiles/GPU -> starts 0, 1.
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

// Every boundary uses the same barrier setting, merged from all edges.
// Example: 2 GPUs, boundary 0 needs pairwise and boundary 1 needs
// producer-symmetric (both stride 4) -> both boundaries use
// producer-symmetric, which also waits for the one GPU pairwise needs.
//  - Needed because barriers of different kinds share one signal area today.
absl::StatusOr<BarrierStep> ResolveKernelBarrier(
    const PeerOpGraph& graph, const PeerOpTiling& tiling,
    absl::Span<const ComputeStep> stages,
    absl::Span<const size_t> phase_of_node, int64_t grid_size) {
  std::optional<BarrierStep> resolved;
  for (size_t e = 0; e < graph.edges.size(); ++e) {
    const PeerOpEdge& edge = graph.edges[e];
    const ComputePhase& producer_phase =
        stages[graph.nodes[edge.from].stage].phases[phase_of_node[edge.from]];
    const ComputePhase& consumer_phase =
        stages[graph.nodes[edge.to].stage].phases[phase_of_node[edge.to]];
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

// True if a and b give the same tiles to the same blocks.
bool SameTileMapping(const PeerSchedule& a, const PeerSchedule& b) {
  return a.num_blocks == b.num_blocks && a.num_groups == b.num_groups &&
         a.group_dim == b.group_dim && a.tiles_per_group == b.tiles_per_group &&
         a.start_block == b.start_block;
}

// Combines output phases in one stage that share the same tile-to-block
// mapping, and moves each batched phase to the front of the stage.
// Example: outputs A (2 tiles/block), B (1), C (1) -> [{B, C}, A].
//  - Output phases with no matching partner stay untouched.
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

// Largest tile size in bytes among the nodes in `phase`.
// Example: two f32 nodes with tiles [8] (32 bytes) and [8, 8] (256 bytes) ->
// 256.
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
// Example: budget 128 KB, 16 KB tiles, 16 tiles/block -> 8.
//  - Picks the largest power of two <= max_bytes_in_flight / tile_bytes.
//  - Caps at tiles_per_block * number of nodes (without rounding the cap down).
//  - Returns at least 1.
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
  const uint64_t total_tiles =
      static_cast<uint64_t>(phase.schedule.MaxTilesPerBlock()) *
      static_cast<uint64_t>(phase.node_ids.size());
  return static_cast<int32_t>(
      std::clamp<uint64_t>(std::min(power_of_two, total_tiles), 1, kMaxInt32));
}

// Batches output phases (if enabled) and sets each phase's unroll_factor.
// Example: stage with outputs A and B sharing a tile mapping -> [{A, B}],
// with unroll_factor picked from the larger tile of A and B; sends and outputs
// alike get unroll_factor.
void PlanStagePhases(const PeerOpGraph& graph, const PeerOpTiling& tiling,
                     const PhasedKernelPlanOptions& options,
                     ComputeStep& stage) {
  if (options.batch_output_phases) {
    BatchOutputPhases(graph, stage.phases);
  }
  for (ComputePhase& phase : stage.phases) {
    phase.unroll_factor =
        ComputeUnrollFactor(graph, tiling, phase, options.max_bytes_in_flight);
  }
}

// Stages from BuildStages, plus where each node ended up.
struct BuiltStages {
  std::vector<ComputeStep> stages;
  // Index of the phase that holds each node, within its stage.
  std::vector<size_t> phase_of_node;
};

// Groups nodes into stages (one phase per node), records each node's phase
// index, and assigns blocks per stage.
// Example: 2 stages of 1 node each -> 2 stages, phase_of_node = {0, 0}.
//  - Returns InvalidArgumentError if max_num_blocks is not in [1, INT32_MAX];
//    also passes on AssignStageBlocks errors.
absl::StatusOr<BuiltStages> BuildStages(const PeerOpGraph& graph,
                                        const PeerOpTiling& tiling,
                                        int64_t max_num_blocks) {
  if (max_num_blocks <= 0 || max_num_blocks > kMaxInt32) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "max_num_blocks must be in [1, INT32_MAX], got %d.", max_num_blocks));
  }
  BuiltStages built{
      .stages = std::vector<ComputeStep>(graph.num_stages),
      .phase_of_node = std::vector<size_t>(graph.nodes.size(), 0)};
  for (int32_t id = 0; id < static_cast<int32_t>(graph.nodes.size()); ++id) {
    std::vector<ComputePhase>& phases =
        built.stages[graph.nodes[id].stage].phases;
    built.phase_of_node[id] = phases.size();
    phases.push_back({.node_ids = {id}});
  }
  for (ComputeStep& stage : built.stages) {
    ABSL_RETURN_IF_ERROR(
        AssignStageBlocks(tiling, graph.world_size, max_num_blocks, stage));
  }
  return built;
}

// Fills per-phase block tiles and per-node tile schedules.
// Example: batched 2-output phase -> 1 BlockTiles and 2 schedules (one per
// output node).
absl::Status PopulatePhasePlans(const PeerOpTiling& tiling,
                                ComputeStep& stage) {
  for (ComputePhase& phase : stage.phases) {
    const BlockRangeScheduleOptions range_opts{
        .num_pids = phase.schedule.num_blocks,
        .num_groups = phase.schedule.num_groups,
        .start_block = phase.schedule.start_block,
        .group_dim = phase.schedule.group_dim};
    mlir::MLIRContext* ctx =
        tiling.nodes[phase.node_ids.front()].tiled.GetMLIRContext();
    ABSL_ASSIGN_OR_RETURN(
        phase.block_tiles,
        GetBlockTiles(range_opts, phase.schedule.tiles_per_group, ctx));
    phase.schedules.reserve(phase.node_ids.size());
    for (int32_t id : phase.node_ids) {
      ABSL_ASSIGN_OR_RETURN(
          Schedule schedule,
          GetScheduleForNumPids(tiling.nodes[id].tiled, range_opts));
      TF_RET_CHECK(schedule.num_tiles == phase.schedule.num_tiles())
          << "phase schedule tile count mismatch for node " << id << ": "
          << schedule.num_tiles << " vs " << phase.schedule.num_tiles();
      phase.schedules.push_back(std::move(schedule));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::vector<ComputeStep>> SchedulePhases(
    const PeerOpGraph& graph, const PeerOpTiling& tiling,
    int64_t max_num_blocks) {
  ABSL_ASSIGN_OR_RETURN(BuiltStages built,
                   BuildStages(graph, tiling, max_num_blocks));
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
                   BuildStages(graph, tiling, options.max_num_blocks));
  int64_t grid_size = 0;
  for (const ComputeStep& stage : built.stages) {
    for (const ComputePhase& phase : stage.phases) {
      grid_size = std::max<int64_t>(grid_size, phase.schedule.num_blocks);
    }
  }
  ABSL_ASSIGN_OR_RETURN(BarrierStep barrier,
                   ResolveKernelBarrier(graph, tiling, built.stages,
                                        built.phase_of_node, grid_size));
  PhasedKernelPlan plan{.grid_size = grid_size};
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
