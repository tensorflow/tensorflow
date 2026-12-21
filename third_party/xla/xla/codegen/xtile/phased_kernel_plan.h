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

#ifndef XLA_CODEGEN_XTILE_PHASED_KERNEL_PLAN_H_
#define XLA_CODEGEN_XTILE_PHASED_KERNEL_PLAN_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/codegen/xtile/ir/xtile_attrs.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/tiling/scheduling.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/util.h"

namespace xla::xtile {

// Default for PhasedKernelPlanOptions::max_num_blocks.
//  - Every block of the kernel must be running at once, since blocks wait on
//    each other at barriers. The caller makes sure the GPU can do that.
inline constexpr int32_t kMaxPeerOpBlocksPerGrid = 128;

// One piece of the fusion that runs without waiting on other GPUs. See the
// examples on PeerOpGraph. A node writes exactly one thing and may read any
// number of @all_to_all results. If a value feeds two writes (e.g. two
// @all_to_all ops), each write gets its own node and the shared part is
// computed by both.
//  - stage: which stage the node runs in, counted from 0. A node that reads
//    an @all_to_all runs one stage after that op's send node. Stages are
//    separated by barriers.
//  - root: what the node writes. Either an @all_to_all (the node computes the
//    op's operand and sends it to the peers), or fusion output
//    `output_index`.
//  - tile_boundaries: the @all_to_all results the node reads; empty if it
//    reads none. In the second example: {x1} for nodes[1].
//  - params: fusion parameters the node reads. In the first example: {p0}
//    for nodes[0].
//  - Instruction pointers are not owned.
struct PeerOpNode {
  int32_t stage = 0;
  const HloInstruction* root = nullptr;
  std::vector<const HloInstruction*> tile_boundaries;
  std::vector<const HloInstruction*> params;
  std::optional<int64_t> output_index;

  bool sends() const { return !output_index.has_value(); }
};

// One transfer between GPUs. `from` and `to` are indices into
// PeerOpGraph::nodes: `from` is the send node of an @all_to_all, `to` is a
// node that reads its result. `to` has to wait for a barrier after `from`.
struct PeerOpEdge {
  int32_t from = 0;
  int32_t to = 0;
};

// The dependency graph of a peer-ops fusion: which parts of the fusion send
// data to other GPUs, and which parts read data that other GPUs sent. The
// graph is cut at every @all_to_all: the part before it is computed by its
// send node, the part after it by the nodes that read it.
//
// Example, all-gather on 2 GPUs:
//   p0  = f32[2,8] parameter(0)       // my rows, once per peer
//   x   = f32[2,8] custom-call(p0), custom_call_target="@all_to_all"
//                                     // row i goes to GPU i; afterwards
//                                     // row j holds what GPU j sent me
//   ROOT out = f32[2,8] negate(x)
// gives:
//   nodes[0]: send node,   root = x,   stage 0 (computes p0, sends it)
//   nodes[1]: output node, root = out, stage 1 (reads x, writes out)
//   edges[0]: {from = 0, to = 1}
//
// Example, two exchanges in a row:
//   x1  = @all_to_all(p0)
//   x2  = @all_to_all(negate(x1))
//   out = add(x2, x1)
// gives:
//   nodes[0]: send node for x1, reads nothing,   stage 0
//   nodes[1]: send node for x2, reads x1,        stage 1
//   nodes[2]: output node,      reads x1 and x2, stage 2
//
// Fields:
//  - nodes: send nodes and output nodes, in post-order.
//  - edges: every transfer. incoming_edges[n] lists the indices into `edges`
//    of the edges ending at nodes[n].
//  - output_node_ids[i]: index into `nodes` of the node writing fusion
//    output i.
//  - exchanges: every @all_to_all, in post-order.
//  - world_size, groups: GPU count and GPU groups shared by every
//    @all_to_all (one kernel talks to one set of GPUs).
//  - num_stages: highest stage + 1.
struct PeerOpGraph {
  int32_t world_size = 0;
  int32_t num_stages = 0;
  std::vector<PeerOpNode> nodes;
  std::vector<PeerOpEdge> edges;
  std::vector<llvm::SmallVector<size_t, 2>> incoming_edges;
  std::vector<int32_t> output_node_ids;
  std::vector<const HloInstruction*> exchanges;
  AllToAllConfig groups;
};

// Builds the PeerOpGraph for `fusion`.
absl::StatusOr<PeerOpGraph> BuildPeerOpGraph(
    const HloFusionInstruction& fusion);

// What a block that reads an edge has to wait for.
//  - kOnePeer: the block reads data from one GPU only. Example: in an
//    all-gather, the blocks copying GPU 1's rows wait only for GPU 1.
//  - kAllPeers: the block reads data from every GPU. Example: in a
//    reduce-scatter on 4 GPUs, a block adds rows from all 4, so it waits
//    for all of them.
//  - kNone: not decided yet.
enum class EdgePeerNeed { kNone, kOnePeer, kAllPeers };

// Tile sizes and tile counts for one node.
// Example: out = f32[256,128] on 2 GPUs with 16x16 tiles, where rows 0-127
// come from GPU 0 and rows 128-255 from GPU 1:
//   tile_sizes = {16, 16}, peer_dim = 0, dim_tile_counts = {8, 8},
//   num_tiles = 2 * 8 * 8 = 128.
//  - tile_sizes: output tile size per dim, rounded up to a power of two.
//  - peer_dim: the output dim cut into one slice per GPU; the blocks for GPU
//    g handle slice g. Unset if the node is not cut by GPU. When there is more
//    than one GPU, a send node always has 0, because dim 0 of an @all_to_all is
//    the destination GPU.
//  - dim_tile_counts: tiles per dim inside one GPU's slice.
//  - num_tiles: tiles over all slices.
//  - tiled: the tiled computation, kept for code generation.
struct TiledPeerOpNode {
  std::vector<int64_t> tile_sizes;
  int64_t num_tiles = 0;
  std::optional<int64_t> peer_dim;
  std::vector<int64_t> dim_tile_counts;
  TiledHloComputation tiled;
};

// Tiling of every node in a PeerOpGraph, plus what each edge's reader waits
// for.
struct PeerOpTiling {
  std::vector<TiledPeerOpNode> nodes;
  std::vector<EdgePeerNeed> edge_needs;
  // For each edge: where the reader loads that @all_to_all result inside
  // its tiled computation (nodes[edge.to].tiled).
  std::vector<llvm::SmallVector<const TiledHloInstruction*, 1>>
      edge_tiled_loads;
};

// Picks tile sizes for every node and decides what each reader waits for. A
// node is one write of the fusion: an @all_to_all send or one fusion output
// (see PeerOpNode).
//  - Output nodes use `output_tile_sizes`; each node tile product must not
//    exceed `max_tile_elements`.
//  - A send node gets the tile its reader loads from the @all_to_all. Dim 0
//    of that tile is the GPU dim and must be 1.
//  - A reduce over the GPU dim of an @all_to_all gets tile size 1 on that dim.
//  - Readers get `peer_dim` and `EdgePeerNeed` (`kOnePeer` or `kAllPeers`).
//  - `mlir_context` and the HLO ops inside `graph` must outlive the returned
//    PeerOpTiling.
// Example: 2 GPUs, out = f32[256,128] with 16x16 tiles reads
// x = f32[2,128,128] -> x's send node gets tile [1,16,16], out gets
// peer_dim 0, and its edge is kOnePeer.
absl::StatusOr<PeerOpTiling> TilePeerOpGraph(
    const PeerOpGraph& graph,
    absl::Span<const std::vector<int64_t>> output_tile_sizes,
    int64_t max_tile_elements, mlir::MLIRContext* absl_nonnull mlir_context);

// Which tiles each block handles in one phase.
// Example: out = f32[256,128], 16x16 tiles, 16 blocks -> block 0 gets tiles
// 0-7, block 1 gets tiles 8-15.
//  - Tiles are numbered row by row: tiles 0-7 are the first row of 8.
//  - Each block takes the next run of tile numbers.
//  - With num_groups > 1 there is one group of blocks per GPU, and group g
//    handles GPU g's part of group_dim.
struct PeerSchedule {
  // Blocks this phase runs on; the same for every phase in a stage (at most
  // max_num_blocks).
  int32_t num_blocks = 0;
  // 1 = blocks are not split by GPU; world_size = one group of blocks per GPU.
  int32_t num_groups = 1;
  // Block in each group that gets the group's first tile.
  // Example: previous phase's extra tiles ended at block 2 -> this phase starts
  // at block 3, so extra tiles don't always land on block 0.
  int32_t start_block = 0;
  // Output dim split between groups (parallel dims only). Unused if
  // num_groups == 1.
  int64_t group_dim = 0;
  // Tiles each group handles in this phase.
  // Example: 2 GPUs, 1 output of 128 tiles -> 128 / 2 = 64.
  int64_t tiles_per_group = 0;

  int32_t stride() const {
    return num_groups > 1 ? num_blocks / num_groups : 0;
  }
  int64_t num_tiles() const { return tiles_per_group * num_groups; }
  int64_t MaxTilesPerBlock() const {
    const int32_t blocks_per_group =
        num_groups > 0 ? num_blocks / num_groups : 0;
    return (blocks_per_group > 0 && tiles_per_group > 0)
               ? CeilOfRatio<int64_t>(tiles_per_group, blocks_per_group)
               : 0;
  }
};

// The barrier that runs between two stages.
// Example: 2 GPUs, 2 blocks per group -> {kPairwiseSymmetric, 2}: block 2 on
// GPU 0 waits for block 0 on GPU 1.
//  - Block b is local block j = b % signal_stride in group
//    h = (b / signal_stride) % world_size.
//  - symmetric (signal_stride 0): block b waits for block b on every GPU.
//  - pairwise: local block j in group h on GPU r waits for local block j in
//    group r on GPU h.
//  - producer_symmetric: local block j on GPU r waits for local block j in
//    group r on every GPU.
//  - The kernel must run the barrier on all grid_size blocks, outside any
//    phase, and start both phases at block 0.
//  - The kernel must pass slot = (block / signal_stride) % world_size.
struct BarrierStep {
  BarrierMode mode = BarrierMode::kSymmetric;
  int32_t signal_stride = 0;
};

// Whether reader blocks load tiles in the same order the sender blocks wrote
// them. Example: reshape between them -> kSame; transpose -> kDifferent.
enum class TileOrder { kSame, kDifferent };

template <typename Sink>
void AbslStringify(Sink& sink, TileOrder order) {
  switch (order) {
    case TileOrder::kSame:
      sink.Append("kSame");
      return;
    case TileOrder::kDifferent:
      sink.Append("kDifferent");
      return;
  }
  sink.Append("unknown");
}

// Picks the cheapest barrier that makes each reader block wait for the blocks
// that wrote the tiles it reads. See BarrierStep for what each barrier waits
// for and what the kernel must do.
// Example: 2 GPUs, both sides in 2 groups of 2 blocks with the same tiles per
// block, kOnePeer -> {kPairwiseSymmetric, 2}.
//  - kOnePeer: pairwise when both sides have one group of blocks per GPU,
//    laid out the same way (or 1 block per group).
//  - kAllPeers: producer_symmetric when the sender has one group of blocks
//    per GPU; symmetric only on 1 GPU or with 1 sender block.
//  - For pairwise and producer_symmetric, grid_size must be a positive
//    multiple of the sender's block count.
//  - Both schedules need num_groups of 1 or world_size.
//  - Returns InvalidArgumentError if no barrier fits.
absl::StatusOr<BarrierStep> ResolveEdgeBarrier(const PeerSchedule& producer,
                                               const PeerSchedule& consumer,
                                               EdgePeerNeed need,
                                               TileOrder tile_order,
                                               int32_t world_size,
                                               int64_t grid_size);

// Picks one barrier that is safe for two edges crossing the same stage
// boundary.
// Example: edge A needs pairwise (stride 64), edge B needs producer-symmetric
// (stride 64) -> producer-symmetric (stride 64) works for both.
//  - Same barrier -> that barrier.
//  - Pairwise and producer-symmetric with the same stride -> producer-
//    symmetric. It waits for the same block in group r on every GPU, which
//    includes the one peer GPU pairwise waits for.
//  - Anything else -> nullopt (no single barrier fits).
std::optional<BarrierStep> MergeEdgeBarriers(const BarrierStep& a,
                                             const BarrierStep& b);

// Checks whether every tile the reader loads has the same tile number the
// sender wrote it under.
// Example: 2 GPUs, 16x16 tiles, x = f32[2,128,64] is the exchanged data.
//
//   out = reshape(x) to f32[256,64]  -> kSame
//   out = transpose of that reshape  -> kDifferent
//
// With the reshape, reader tile 5 reads sender tile 5; the transpose breaks
// that.
//  - `graph` and `tiling` must come from BuildPeerOpGraph and TilePeerOpGraph.
//  - Dim 0 of the exchange is skipped (it is the GPU dim, handled by the
//    barrier).
//  - Conservative: returns kDifferent whenever equality cannot be proved
//    statically.
TileOrder CompareTileOrder(const PeerOpGraph& graph, const PeerOpTiling& tiling,
                           size_t edge_index);

// How graph nodes map to the kernel.
// Example: two @all_to_all ops added into one output -> stage 0: {send0},
// {send1}; barrier; stage 1: {add}.
//  - node: one write (an @all_to_all send or one fusion output).
//  - phase (ComputePhase): nodes sharing one set of blocks (one PeerSchedule).
//  - stage (ComputeStep): phases running between two barriers.
struct ComputePhase {
  // Blocks and tiles for one node; every node in the phase uses the same.
  PeerSchedule schedule;
  // How many tiles one block loads before storing them.
  // Example: unroll_factor = 4 -> load 4 tiles, then store those 4.
  //  - Derived from max_bytes_in_flight / largest tile bytes.
  int32_t unroll_factor = 1;
  std::vector<int32_t> node_ids;
  // Which tiles in its group each block handles. Populated by
  // BuildPhasedKernelPlan; left default-initialized (null expressions,
  // max_count 0) by SchedulePhases.
  BlockTiles block_tiles;
  // Per-node tile schedules aligned with `node_ids` (`schedules[i]` is for
  // `node_ids[i]`). Populated by BuildPhasedKernelPlan; empty when returned by
  // SchedulePhases.
  std::vector<Schedule> schedules;

  // Tile indices processed per loop step.
  // Example: 3 batched outputs, unroll_factor = 6 -> 2; unroll_factor = 4 -> 1.
  //  - 1 means normal; > 1 unrolls so up to `unroll_factor` loads stay in
  //    flight before storing.
  //  - Rounds down and never returns less than 1.
  int32_t tiles_per_step() const {
    if (node_ids.empty()) {
      return 1;
    }
    return std::max<int32_t>(
        1, unroll_factor / static_cast<int32_t>(node_ids.size()));
  }
};
struct ComputeStep {
  std::vector<ComputePhase> phases;
};

// Splits `graph` into stages (one phase per node) and assigns blocks per phase.
// Example: 2 GPUs, max 128 blocks, a send with 64 total tiles -> 64 blocks
// (32 per GPU).
//  - `graph` and `tiling` must come from BuildPeerOpGraph and TilePeerOpGraph.
//  - Every phase in a stage shares the same `num_groups` and `num_blocks`
//    (`num_groups * per_group`), where `per_group` sums each phase's
//    `tiles_per_group`, capped at `max_num_blocks / num_groups`.
//  - `start_block` advances by `tiles_per_group` (mod `per_group`) after each
//    phase in `graph.nodes` order, so extra tiles spread across blocks.
//  - Does not align `num_blocks` or `start_block` across stages; callers still
//    validate edges with ResolveEdgeBarrier.
//  - Rejects mixed GPU-split and unsplit stages (UnimplementedError).
//  - Rejects `max_num_blocks` outside [1, INT32_MAX] (InvalidArgumentError).
//  - Rejects GPU-split stages with `max_num_blocks < world_size` or phases
//    needing more than INT32_MAX tiles per block (InvalidArgumentError).
absl::StatusOr<std::vector<ComputeStep>> SchedulePhases(
    const PeerOpGraph& graph, const PeerOpTiling& tiling,
    int64_t max_num_blocks);

using PhasedKernelStep = std::variant<ComputeStep, BarrierStep>;

// Full kernel plan: compute stages separated by barriers.
// Example: 3 stages -> steps = [compute 0, barrier, compute 1, barrier,
// compute 2].
//  - steps alternate ComputeStep and BarrierStep, starting and ending with a
//    ComputeStep.
//  - grid_size is the largest num_blocks of any phase.
struct PhasedKernelPlan {
  std::vector<PhasedKernelStep> steps;
  // Blocks to launch. Every barrier in `steps` was checked against it.
  int64_t grid_size = 0;
};

// Options for BuildPhasedKernelPlan.
struct PhasedKernelPlanOptions {
  int32_t max_num_blocks = kMaxPeerOpBlocksPerGrid;
  // Merges output phases in a stage that share the same tile-to-block mapping
  // into one phase at the front of the stage. Off by default.
  // Example: outputs A (2 tiles/block), B (1), C (1) -> [{B, C}, A].
  bool batch_output_phases = false;
  // Most bytes one block loads before storing them.
  // Example: 128 KB budget, 16 KB tiles -> each block loads 8 tiles, then
  // stores them.
  //  - Must be > 0.
  int64_t max_bytes_in_flight = 128 * 1024;
};

// Runs SchedulePhases, picks one barrier setting for the kernel, and
// interleaves stages and barriers into a PhasedKernelPlan.
// Example: 2 GPUs, boundary 0 needs pairwise and boundary 1 needs
// producer-symmetric (both stride 4) -> both boundaries use
// producer-symmetric, which also waits for the one GPU pairwise needs.
//  - `graph` and `tiling` must come from BuildPeerOpGraph and TilePeerOpGraph.
//  - Merges every edge's barrier into one setting used at every boundary
//    (barriers of different kinds share one signal area today).
//  - Passes on SchedulePhases, ResolveEdgeBarrier, GetBlockTiles, and
//    GetScheduleForNumPids errors.
//  - With `options.batch_output_phases`, merges eligible output phases after
//    barriers are picked, so barrier choice never sees a merged phase.
//  - Sets `unroll_factor` (from `options.max_bytes_in_flight`), `block_tiles`,
//    and `schedules` (aligned with `node_ids`) on every phase (sends and
//    outputs alike).
//  - The `mlir::MLIRContext` backing `tiling` must outlive the returned
//    PhasedKernelPlan (`block_tiles` and `schedules` hold `SymbolicExpr`s
//    allocated in that context).
absl::StatusOr<PhasedKernelPlan> BuildPhasedKernelPlan(
    const PeerOpGraph& graph, const PeerOpTiling& tiling,
    const PhasedKernelPlanOptions& options);

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_PHASED_KERNEL_PLAN_H_
