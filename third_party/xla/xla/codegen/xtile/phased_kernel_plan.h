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
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/codegen/xtile/ir/xtile_attrs.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/tiling/scheduling.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/util.h"

// Plans one GPU kernel that runs a collective fusion as compute steps separated
// by cross-GPU barriers. Every GPU launches the same grid of blocks. In each
// compute step, each block handles a fixed range of tiles, then waits at a
// barrier until the remote data it needs next has arrived. The plan is built
// from the fusion HLO in five parts, numbered 1-5 below.
//
// Terms used in this file:
//  - @all_to_all: shorthand for custom call `__xla_xtile$all_to_all` (see
//    peer_ops.h), with its `AllToAllConfig` backend config.
//  - tile: a small rectangular piece of a tensor that one block handles in one
//    go.
//  - GPU slice: the part of a tensor that belongs to one GPU, along the dim
//    that is split across GPUs. Example: an all-gather of f32[128,128] on
//    2 GPUs gives f32[256,128]; rows 0..127 came from GPU 0.
//  - block: one GPU thread block launched in the kernel grid.
//  - group: the blocks that handle one GPU slice. This is a group of blocks,
//    not the GPU replica groups in PeerOpGraph::groups. With 2 GPUs and 128
//    blocks, group 0 is blocks 0..63 and group 1 is blocks 64..127 on every
//    GPU.
//  - local block: a block's position inside its group. Block 70 is local block
//    6 of group 1, because 70 = 64 + 6.
//  - world_size: the number of GPUs that exchange data.
//  - node: one piece of compute with no barriers inside it. A send node
//    computes and sends an @all_to_all's input. An output node computes one
//    fusion output.
//  - edge: a dependency from a send node to a node that reads its @all_to_all.
//  - stage: a number for each node. It is 0 if the node reads no @all_to_all
//    result, otherwise one more than the highest stage of the send nodes it
//    reads. A barrier runs between consecutive stages.
//  - phase: one or more nodes in the same stage that share a schedule.
//  - schedule: the PeerSchedule of a phase: num_blocks, num_groups, group_dim,
//    tiles_per_group, and start_block. Together they decide which tiles each
//    block handles. For example, `{node 2}` in the running example below has 64
//    tiles per slice, 64 blocks per group, and start_block = 24, so local block
//    24 handles tile 0. Not the same as ComputePhase::schedules.
//  - barrier: a cross-GPU wait that makes sent tiles visible to reader blocks.
//  - step: one entry in the final plan, either a compute stage or a barrier.
//
// Running example: 2 GPUs all-gather three tensors p2, p0, p1 in one fusion,
// with 16x16 output tiles, max_num_blocks = 128, and phase_combining =
// PhaseCombining::kBatch. The default is kNone, so the caller has to turn it
// on. `out2` comes first in the tuple so that its 24 tiles shift `start_block`
// for the two larger outputs.
//
//   p2 = f32[48,128], p0 = f32[128,128], p1 = f32[128,128]
//   b2 = f32[2,48,128]  broadcast(p2), dimensions={1,2}
//   b0 = f32[2,128,128] broadcast(p0), dimensions={1,2}
//   b1 = f32[2,128,128] broadcast(p1), dimensions={1,2}
//   x2 = f32[2,48,128]  @all_to_all(b2)
//   x0 = f32[2,128,128] @all_to_all(b0)
//   x1 = f32[2,128,128] @all_to_all(b1)
//   out2 = f32[96,128]  bitcast(x2)
//   out0 = f32[256,128] bitcast(x0)
//   out1 = f32[256,128] bitcast(x1)
//   ROOT t = tuple(out2, out0, out1)
//
// 1. BuildPeerOpGraph cuts the fusion at every @all_to_all and fusion output:
//
//      node  kind    root  stage  reads
//      0     send    x2    0      p2
//      1     output  out2  1      x2
//      2     send    x0    0      p0
//      3     output  out0  1      x0
//      4     send    x1    0      p1
//      5     output  out1  1      x1
//
//    Edge 0 goes from node 0 to node 1, edge 1 from node 2 to node 3, and edge
//    2 from node 4 to node 5. world_size = 2 and num_stages = 2.
//
// 2. TilePeerOpGraph starts from output tile [16, 16] on each output and gives
//    each send node the tile shape its reader loads:
//
//      nodes  tile         peer_dim  tiles per GPU slice  total tiles
//      0      [1, 16, 16]  0         1 x 3 x 8 = 24       48
//      1      [16, 16]     0         3 x 8 = 24           48
//      2, 4   [1, 16, 16]  0         1 x 8 x 8 = 64       128 each
//      3, 5   [16, 16]     0         8 x 8 = 64           128 each
//
//    Each GPU's rows of every output are a whole number of 16-row tiles: 48
//    rows for `out2`, 128 for `out0` and `out1`. So each output tile reads from
//    one GPU only, and all 3 edges get EdgePeerNeed::kOnePeer.
//
// 3. SchedulePhases does two things for each stage:
//    a. Puts each node in the stage into its own phase. Stage 0 gets 3 send
//       phases and stage 1 gets 3 output phases.
//    b. Gives each phase its schedule. Each slice gets its own group of blocks.
//       The stage adds up its phases' tiles per slice, 24 + 64 + 64 = 152, and
//       caps that at max_num_blocks / number of groups = 128 / 2 = 64 blocks
//       per group.
//       Each local block gets one run of tiles next to each other, and runs
//       differ in length by at most 1 tile. `start_block` is the local block
//       that gets tile 0. It resets to 0 at each stage and advances where the
//       previous phase stopped, so extra tiles go to blocks with fewer tiles
//       so far. `x2` has 24 tiles, so it uses local blocks 0..23 and `x0`
//       starts at local block 24. `x0` has 1 tile per block, so the shift only
//       changes which tile each block gets. If `x0` had 70 tiles, local blocks
//       24..29 would get 2 tiles each: block 24 gets tiles 0 and 1, block 25
//       gets 2 and 3. `x1` starts at (24 + 64) % 64 = 24:
//
//      stage  phase     tiles/slice  start  blocks/group  group 0  group 1
//      0      {node 0}  24           0      64            0..23    64..87
//      0      {node 2}  64           24     64            0..63    64..127
//      0      {node 4}  64           24     64            0..63    64..127
//      1      {node 1}  24           0      64            0..23    64..87
//      1      {node 3}  64           24     64            0..63    64..127
//      1      {node 5}  64           24     64            0..63    64..127
//
//    Every GPU launches all 128 blocks. On each GPU, group 0 handles GPU 0's
//    slice and group 1 handles GPU 1's slice. The group 0 and group 1 columns
//    show the active blocks that get a tile. In `{node 0}` and `{node 1}`,
//    blocks 24..63 and 88..127 handle 0 tiles. In `{node 2}`, local block 24
//    gets tile 0, local block 63 gets tile 39, and local blocks 0..23 wrap
//    around to tiles 40..63.
//
// 4. CompareTileOrder, ResolveEdgeBarrier, and MergeEdgeBarriers pick the
//    barrier. All 3 edges cross the one boundary between stage 0 and stage 1,
//    and only one barrier runs there. So each edge gets its own barrier first,
//    and MergeEdgeBarriers then combines them into one. With more stages, that
//    one barrier is reused at every boundary, because all barriers share one
//    signal buffer.
//    On all 3 edges, reader tile k of a GPU slice reads sender tile k of that
//    slice, so CompareTileOrder returns TileOrder::kSame. Both ends of each
//    edge also have the same blocks per group, `start_block`, and tiles per
//    slice. So the block that reads tile k has the same local block number as
//    the block on the other GPU that wrote it:
//
//      source  mode                signal_stride
//      edge 0  kPairwiseSymmetric  64
//      edge 1  kPairwiseSymmetric  64
//      edge 2  kPairwiseSymmetric  64
//      merged  kPairwiseSymmetric  64
//
//    Example: block 70 on GPU 0 is local block 6 of group 1, so it reads data
//    from GPU 1. It waits only for block 6 on GPU 1, which is local block 6 of
//    group 0. That block sent GPU 0 tile 6 of `x2`, because `x2` starts at
//    local block 0. It also sent tile 46 of `x0` and of `x1`, because those
//    start at local block 24, which puts tiles 40..63 on local blocks 0..23.
//
// 5. BuildPhasedKernelPlan takes the graph and tiling from parts 1 and 2,
//    runs parts 3 and 4, and then:
//    a. Optionally joins output phases in the same stage that share the same
//       schedule: same num_blocks, num_groups, group_dim, tiles_per_group, and
//       start_block. Here `out0` and `out1` both have group_dim = 0,
//       tiles_per_group = 64, and start_block = 24, so they join into
//       `{node 3, node 5}`. Output `out2` has tiles_per_group = 24 and
//       start_block = 0, so it stays alone as `{node 1}`. Joined phases go
//       first in their stage, so step 2 below runs `{node 3, node 5}` before
//       `{node 1}`. The order does not change which tiles each block handles.
//       Send phases are never batched, so stage 0 keeps its 3 separate phases.
//    b. Picks each phase's `unroll_factor`: how many tiles a block loads at
//       once before it stores them. Each 16x16 f32 tile is 1 KB, so the 128 KB
//       default budget fits 128 tiles, but a block cannot have more loads in
//       flight than it has tiles. In `{node 3, node 5}`, each block has 1 tile
//       of `out0` and 1 tile of `out1`, so `unroll_factor = 2`. Each loop step
//       loads 1 tile of each node, so `tiles_per_step = 1`. Each single-node
//       phase has at most 1 tile per block, so `unroll_factor = 1`.
//    c. Fills two things for each phase. `block_tiles` gives each block its
//       first tile and its tile count, worked out from the schedule.
//       `schedules` holds one Schedule per node, which turns a block number
//       into that node's tile coordinates. For `{node 0}` and `{node 1}`, local
//       blocks 0..23 handle tiles 0..23 and local blocks 24..63 handle no tile.
//       For `{node 2}`, `{node 4}`, and `{node 3, node 5}`, every block handles
//       1 tile, with the wrap-around from part 3.
//
//    Final plan, launched with grid_size = 128 blocks on every GPU:
//
//      step  kind     contents
//      0     compute  stage 0: {node 0} unroll 1, {node 2} unroll 1,
//                              {node 4} unroll 1
//      1     barrier  kPairwiseSymmetric, signal_stride = 64
//      2     compute  stage 1: {node 3, node 5} unroll 2, {node 1} unroll 1

namespace xla::xtile {

// Default for PhasedKernelPlanOptions::max_num_blocks.
//  - Every block in the grid must be active on the GPU at the same time,
//    because blocks wait for each other at barriers.
//  - The caller is responsible for choosing a limit that fits on the target
//    GPU.
// TODO(b/579307586): Derive this from the device description (number of SMs
// and how many blocks fit on each SM) instead of a fixed value.
inline constexpr int32_t kMaxPeerOpBlocksPerGrid = 128;

// One piece of the kernel that writes one value and never waits on other GPUs.
// Example:
//
//   x   = @all_to_all(neg(p0))
//   out = bitcast(x)              // fusion output 0
//
// gives 2 nodes:
//
//   node  root  stage  params  tile_boundaries  output_index
//   0     x     0      {p0}    {}               none
//   1     out   1      {}      {x}              0
//
//  - root: for a send node, the @all_to_all whose input this node computes and
//    sends. For an output node, fusion output `output_index`.
//  - output_index: unset for send nodes.
//  - stage: 0 if the node reads no @all_to_all result. Otherwise one more than
//    the highest stage of the send nodes it reads. Barriers separate stages.
//  - tile_boundaries: @all_to_all results this node reads. Empty if none.
//  - params: fusion parameters this node reads.
//  - Nodes share no work: if x0 and x1 both read n = neg(p0), the x0 node
//    and the x1 node each compute neg(p0).
//  - Pointers are not owned.
struct PeerOpNode {
  int32_t stage = 0;
  const HloInstruction* root = nullptr;
  std::vector<const HloInstruction*> tile_boundaries;
  std::vector<const HloInstruction*> params;
  std::optional<int64_t> output_index;

  bool sends() const { return !output_index.has_value(); }
};

// One cross-GPU data dependency between two nodes in PeerOpGraph::nodes.
//  - `from` is the index of the send node that writes an @all_to_all result.
//  - `to` is the index of a node that reads that @all_to_all result.
//  - A barrier must run between `from` and `to` so all sent data is visible
//    before `to` reads it.
struct PeerOpEdge {
  int32_t from = 0;
  int32_t to = 0;
};

// Dependency graph of a fusion that uses @all_to_all ops.
// The fusion is cut at every @all_to_all: everything before the op belongs to
// its send node, and everything after it belongs to the nodes that read it.
//
// Example 1, a 2-GPU all-to-all:
//
//   p0  = f32[2,8] parameter(0)
//   x   = f32[2,8] @all_to_all(p0)
//   out = f32[2,8] negate(x)
//
// Row i of `x`'s input goes to GPU i. After the exchange, row j of `x` holds
// the data that GPU j sent to this GPU. This gives:
//
//   node  kind    root  stage  reads
//   0     send    x     0      p0
//   1     output  out   1      x
//
//   edge 0: from node 0 to node 1
//
// Example 2, two exchanges in a row:
//
//   x1  = @all_to_all(p0)
//   x2  = @all_to_all(negate(x1))
//   out = add(x2, x1)
//
// This gives:
//
//   node  kind    root  stage  reads
//   0     send    x1    0      p0
//   1     send    x2    1      x1
//   2     output  out   2      x1 and x2
//
// Node 2 reads stage-0 node 0 and stage-1 node 1, so its stage is 1 + 1 = 2.
//
//  - nodes: every send node and every output node, in post-order.
//  - edges: every dependency from a send node to a reader node.
//  - incoming_edges[n]: indices into `edges` for edges whose `to` is `n`.
//  - output_node_ids[i]: index into `nodes` of the node writing fusion
//    output `i`.
//  - exchanges: every @all_to_all op, in post-order.
//  - exchange_index: position of each @all_to_all in `exchanges`. In Example
//    2 above, `exchange_index[x1] = 0` and `exchange_index[x2] = 1`.
//  - world_size: the number of GPUs that exchange data, which is dim 0 of every
//    @all_to_all.
//  - groups: replica groups and group mode shared by every @all_to_all in the
//    fusion, because one kernel talks to one set of GPUs.
//  - num_stages: one more than the highest node stage.
struct PeerOpGraph {
  int32_t world_size = 0;
  int32_t num_stages = 0;
  std::vector<PeerOpNode> nodes;
  std::vector<PeerOpEdge> edges;
  std::vector<llvm::SmallVector<size_t, 2>> incoming_edges;
  std::vector<int32_t> output_node_ids;
  std::vector<const HloInstruction*> exchanges;
  llvm::DenseMap<const HloInstruction*, int64_t> exchange_index;
  AllToAllConfig groups;
};

// Cuts `fusion` at every @all_to_all op and builds its PeerOpGraph.
//  - Returns InvalidArgumentError if the fusion has no outputs, has duplicate
//    root tuple elements, has no @all_to_all ops, or has @all_to_all ops with
//    invalid or mismatched GPU groups.
absl::StatusOr<PeerOpGraph> BuildPeerOpGraph(
    const HloFusionInstruction& fusion);

// Which GPUs a reader block must wait for before reading an edge's data.
//  - kOnePeer: each reader block reads data sent by one specific GPU.
//    Example: in an all-gather, a block reading GPU 1's rows waits only for
//    GPU 1.
//  - kAllPeers: each reader block reads data sent by every GPU.
//    Example: in a reduce-scatter on 4 GPUs, each block sums rows from all 4
//    GPUs, so it waits for all 4.
//  - kNone: not classified yet.
enum class EdgePeerNeed { kNone, kOnePeer, kAllPeers };

// Tile sizes, tile counts, and tiled computation for one PeerOpNode.
// Example: 2 GPUs, output shape f32[256,128], tile size [16, 16].
// Rows 0-127 come from GPU 0 and rows 128-255 come from GPU 1:
//
//   field            value     why
//   tile_sizes       {16, 16}  output tile shape, a power of two
//   peer_dim         0         dim 0 is split into 128 rows per GPU
//   dim_tile_counts  {8, 8}    128 / 16 = 8 tile rows per slice, 8 cols
//   num_tiles        128       2 GPUs * 8 * 8 = 128 tiles total
//
//  - tile_sizes: tile size per output dim, rounded up to a power of two.
//  - peer_dim: the output dim cut into one equal slice per GPU. Group g of the
//    blocks handles slice g. Unset when work is not split by GPU.
//  - With more than 1 GPU, every send node has peer_dim = 0, because dim 0 of
//    an @all_to_all is the destination GPU.
//  - dim_tile_counts: number of tiles per dim inside one GPU's slice.
//  - num_tiles: total tiles across all slices.
//  - tiled: tiled HLO computation for this node, kept for code generation.
struct TiledPeerOpNode {
  std::vector<int64_t> tile_sizes;
  int64_t num_tiles = 0;
  std::optional<int64_t> peer_dim;
  std::vector<int64_t> dim_tile_counts;
  TiledHloComputation tiled;
};

// Tiling for every node in a PeerOpGraph and wait rules for every edge.
struct PeerOpTiling {
  std::vector<TiledPeerOpNode> nodes;
  std::vector<EdgePeerNeed> edge_needs;
  // For each edge `e`, the tiled instructions inside `nodes[edge.to].tiled`
  // that load the @all_to_all result produced by `edge.from`.
  std::vector<llvm::SmallVector<const TiledHloInstruction*, 1>>
      edge_tiled_loads;
};

// Picks tile sizes for every node and classifies what each edge waits for.
// Example: 2 GPUs, `out = f32[256,128]` with tile [16, 16] reads
// `x = f32[2,128,128]`.
//
//   item           result            why
//   send node x    tile [1, 16, 16]  dim 0 is 1 so each tile targets one GPU
//   output out     peer_dim = 0      each GPU's 128 rows are whole 16-row tiles
//   edge x to out  kOnePeer          each output tile reads from one GPU
//
//  - Output nodes start from `output_tile_sizes`. Each tile's element count
//    must not exceed `max_tile_elements`.
//  - An output node gets `peer_dim` when it has at least one incoming edge and
//    every incoming edge reads one GPU per tile along the same output dim.
//  - Each send node gets the tile shape its reader loads from the @all_to_all.
//    Dim 0 of that tile is the GPU dim and must be 1 so each tile targets one
//    GPU.
//  - A reduction over the GPU dim of an @all_to_all gets tile size 1 on that
//    reduced dim, so each loop step reads one GPU's row.
//  - `mlir_context` and the HLO instructions in `graph` must outlive the
//    returned PeerOpTiling.
absl::StatusOr<PeerOpTiling> TilePeerOpGraph(
    const PeerOpGraph& graph,
    absl::Span<const std::vector<int64_t>> output_tile_sizes,
    int64_t max_tile_elements, mlir::MLIRContext* absl_nonnull mlir_context);

// How tiles of one phase are distributed across GPU blocks.
// When `num_groups > 1`, blocks are divided into `world_size` equal groups,
// one group per GPU, and group g handles GPU g's slice of `group_dim`.
//
// Example: output f32[256,128] with 16x16 tiles has 16 * 8 = 128 tiles.
// Tiles are numbered row by row, so tiles 0-7 are the first row of 8 tiles.
// With 16 blocks and 1 group, each block gets 128 / 16 = 8 tiles:
//
//   block  tiles handled
//   0      0..7
//   1      8..15
//   ...    ...
//   15     120..127
struct PeerSchedule {
  // Number of blocks in this phase, at most `max_num_blocks`. Blocks that get
  // no tile still count. Every phase in the same stage uses the same
  // `num_blocks`.
  int32_t num_blocks = 0;
  // Number of block groups: 1 when blocks are not split by GPU, or
  // `world_size` when there is one equal group of blocks per GPU.
  int32_t num_groups = 1;
  // Block in each group that gets the group's first tile. Extra tiles go to
  // this block and the ones after it, wrapping around.
  // Example: `max_num_blocks = 8` on 2 GPUs caps each group at 4 blocks, and
  // phase 0 has 5 tiles per group. Phase 0 gives 2 tiles to block 0 and 1 tile
  // each to blocks 1, 2, 3. Phase 1 then starts at `start_block = 1` so extra
  // tiles do not always pile up on block 0.
  int32_t start_block = 0;
  // Output dim cut into GPU slices. Group g handles slice g along this dim.
  // Counted among parallel dims only, which for output dims is the same index.
  // Only used when `num_groups > 1`.
  int64_t group_dim = 0;
  // Number of tiles each group handles in this phase.
  // Example: 2 GPUs, 128 total tiles split by GPU gives 128 / 2 = 64 tiles
  // per group.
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

// Cross-GPU barrier inserted between two consecutive stages.
// When `signal_stride > 0`, blocks are divided into groups of size
// `signal_stride`. Block `b` has:
//
//   local_block = b % signal_stride
//   group       = (b / signal_stride) % world_size
//
// Example: 2 GPUs, 2 blocks per group gives mode kPairwiseSymmetric with
// signal_stride 2.
// Block 2 on GPU 0 has local_block = 0 and group = 1, so it waits for
// local_block = 0 in group 0 on GPU 1, which is block 0 on GPU 1.
//
//  - kSymmetric: `signal_stride` is 0. Block `b` on this GPU waits for block
//    `b` on every GPU.
//  - kPairwiseSymmetric: local block `j` in group `h` on GPU `r` waits for
//    local block `j` in group `r` on GPU `h`.
//  - kProducerSymmetric: local block `j` on GPU `r` waits for local block `j`
//    in group `r` on every GPU.
//  - The kernel must run the barrier on all `grid_size` blocks, outside any
//    phase. Every compute phase must start at block 0 of the grid. This is not
//    the same as PeerSchedule::start_block, which is a block inside a group.
//  - When `signal_stride > 0`, the kernel passes
//    `(block / signal_stride) % world_size` as the barrier op's `signal_slot`
//    operand. In pairwise mode this is the peer GPU.
struct BarrierStep {
  BarrierMode mode = BarrierMode::kSymmetric;
  int32_t signal_stride = 0;
};

// Whether reader tile k reads sender tile k. A reshape keeps the numbering
// (kSame). A transpose changes it (kDifferent). See CompareTileOrder.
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

// Picks the one barrier mode that fits this edge. The mode depends on how many
// GPUs each reader tile needs and how sender and reader blocks line up.
// There is no fallback: if that mode's conditions do not hold, returns
// InvalidArgumentError.
// Example: 2 GPUs, both sides use 2 groups of 2 blocks with the same tile
// order, `tiles_per_group`, and `start_block`, and `need` is `kOnePeer`.
// Reader local block `j` in group `h` on GPU `r` reads only what sender local
// block `j` in group `r` on GPU `h` wrote, so this returns mode
// kPairwiseSymmetric with signal_stride 2.
//
//  - kOnePeer: returns `kPairwiseSymmetric` when both sides are split into one
//    group per GPU with the same block count, and either both assign the same
//    tiles to the same blocks in the same order, or there is 1 sender block per
//    group.
//  - kAllPeers with a GPU-split sender: returns `kProducerSymmetric` when
//    either the consumer matches the sender's block-per-group count and tile
//    assignment, or there is 1 sender block per group and at most
//    `producer.num_blocks` consumer blocks.
//  - kAllPeers with both sides unsplit: returns `kSymmetric` with stride 0 when
//    both sides have the same positive block count, `grid_size` is at least
//    that count, and either there is 1 sender block or there is 1 GPU with
//    matching tile assignment.
//  - For `kPairwiseSymmetric` and `kProducerSymmetric`, `signal_stride` is
//    `producer.stride()`, and `grid_size` must be a positive multiple of
//    `producer.num_blocks`.
//  - Both schedules must have `num_groups` equal to 1 or `world_size`, and when
//    there is more than one group, `num_blocks` must split evenly into groups.
//  - `kConsumerSymmetric` is never returned.
absl::StatusOr<BarrierStep> ResolveEdgeBarrier(const PeerSchedule& producer,
                                               const PeerSchedule& consumer,
                                               EdgePeerNeed need,
                                               TileOrder tile_order,
                                               int32_t world_size,
                                               int64_t grid_size);

// Combines the barriers of two edges in the same kernel into one barrier that
// satisfies both.
// Example:
//
//   barrier a           barrier b           stride  result
//   kPairwiseSymmetric  kPairwiseSymmetric  64, 64  kPairwiseSymmetric, 64
//   kPairwiseSymmetric  kProducerSymmetric  64, 64  kProducerSymmetric, 64
//   kPairwiseSymmetric  kPairwiseSymmetric  32, 64  nullopt
//
//  - Pairwise and producer-symmetric with the same stride merge to
//    producer-symmetric, because waiting for the matching local block on every
//    GPU already includes waiting for the single GPU that pairwise needs.
//  - Any pair with different strides or incompatible modes returns nullopt.
std::optional<BarrierStep> MergeEdgeBarriers(const BarrierStep& a,
                                             const BarrierStep& b);

// Checks whether every tile the reader loads has the same linear tile number
// that the sender wrote it under.
// Example: 2 GPUs, 16x16 tiles, exchanged data `x = f32[2,128,64]`.
//
//   reader output                    result      why
//   out = reshape(x) to f32[256,64]  kSame       reader tile 5 reads sender 5
//   out = transpose(reshape(x))      kDifferent  tile numbering is swapped
//
//  - `graph` and `tiling` must come from BuildPeerOpGraph and TilePeerOpGraph.
//  - Dim 0 of the @all_to_all is skipped because it selects the GPU, which the
//    barrier handles.
//  - Conservative: returns kDifferent whenever equality cannot be proved
//    statically.
TileOrder CompareTileOrder(const PeerOpGraph& graph, const PeerOpTiling& tiling,
                           size_t edge_index);

// One phase: one or more nodes that share one schedule, as defined at the top
// of this file. A ComputeStep is one stage: all phases between two barriers.
//
// Example: two @all_to_all ops added into one fusion output:
//
//   step 0  stage 0    phases: {send 0}, {send 1}
//   step 1  barrier
//   step 2  stage 1    phases: {add output}
struct ComputePhase {
  // Which tiles each block handles.
  // Example: out0 and out1 have 4 tiles each, shared by 4 blocks.
  //
  //   batched: every block handles 1 tile of out0 and 1 tile of out1.
  //   looped:  blocks 0 and 1 handle out0, 2 tiles each.
  //            blocks 2 and 3 handle out1, 2 tiles each.
  PeerSchedule schedule;
  // How many tiles one block loads before storing them. 1 means no unrolling.
  // Example: `unroll_factor = 4` loads 4 tiles, then stores those 4 tiles.
  // Chosen from `max_bytes_in_flight` divided by the largest tile byte size.
  int32_t unroll_factor = 1;
  std::vector<int32_t> node_ids;
  // True when this phase runs node_ids[0]'s code in a loop over all its nodes.
  bool is_loop = false;
  // The tile numbers each block handles. Filled by BuildPhasedKernelPlan.
  // Example: a looped phase over out0 and out1 with 4 tiles each. Numbers 0 to
  // 3 are the tiles of out0, and numbers 4 to 7 are the tiles of out1.
  BlockTiles block_tiles;
  // Turns a block's tile numbers into positions in the output. Filled by
  // BuildPhasedKernelPlan. Not the same as schedule above.
  //  - Batched: one entry per node, in node_ids order.
  //  - Looped: one entry for all nodes, because they run the same code. Its
  //    first input is the GPU slice number, not the block number.
  std::vector<Schedule> schedules;

  // Number of tile indices processed in each unrolled loop step.
  // Each step loads `tiles_per_step()` tiles for every node in `node_ids`.
  // This stays within `unroll_factor` total loads, except that every node
  // always loads at least 1 tile per step.
  // Example:
  //
  //   node_ids.size()  unroll_factor  tiles_per_step()  loads per step
  //   3                6              2                 3 * 2 = 6
  //   3                4              1                 3 * 1 = 3
  //   3                1              1                 3 * 1 = 3
  //   3 (is_loop)      4              4                 4
  //
  // Rounds down and always returns at least 1. For a looped phase (`is_loop`),
  // each step loads one node per tile, so returns `unroll_factor` (at least 1).
  int32_t tiles_per_step() const {
    if (is_loop) {
      return std::max<int32_t>(1, unroll_factor);
    }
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

// Groups `graph` nodes into stages with one phase per node and assigns blocks.
// Example: 2 GPUs, `max_num_blocks = 128`, one send node with 64 total tiles.
// Each GPU slice has 64 / 2 = 32 tiles, which is within the cap of 128 / 2 =
// 64 blocks per group. So each group gets 32 blocks, and the stage gets
// 2 * 32 = 64 blocks.
//
//  - `graph` and `tiling` must come from BuildPeerOpGraph and TilePeerOpGraph.
//  - Every phase in a stage gets the same `num_groups` and `num_blocks`.
//  - Blocks per group is the sum of each phase's `tiles_per_group`, capped at
//    `max_num_blocks / num_groups`.
//  - `start_block` advances by `tiles_per_group` modulo blocks per group after
//    each phase in `graph.nodes` order, spreading leftover tiles across blocks.
//  - Does not make `num_blocks` or `start_block` match across stages. Callers
//    must check edges with ResolveEdgeBarrier.
//  - Returns UnimplementedError if one stage mixes GPU-split and unsplit nodes.
//  - Returns InvalidArgumentError if `max_num_blocks` is outside
//    [1, INT32_MAX], if a GPU-split stage has `max_num_blocks < world_size`, or
//    if any phase needs more than INT32_MAX tiles per block.
absl::StatusOr<std::vector<ComputeStep>> SchedulePhases(
    const PeerOpGraph& graph, const PeerOpTiling& tiling,
    int64_t max_num_blocks);

// Returns true if node `b` can share node `a`'s code in one loop.
//
// When several nodes do the same work on different data, the planner emits
// the code once and runs it in a loop: iteration 0 does a's work, iteration 1
// does b's work. Iteration 1 finds its data by adding 1 to every index that a
// uses: parameter number, output number, and @all_to_all position in
// `graph.exchange_index`. So b's indices must each be exactly a's index plus 1.
//
// Example:
//
//   a: out0 = bitcast(x0)             a reads @all_to_all 0
//   b: out1 = bitcast(x1)  -> true    b reads @all_to_all 1, one past a's 0
//   b: out1 = bitcast(x2)  -> false   b reads @all_to_all 2, not 1
//
//  - a and b may both use the same constant, because it has the same value
//    in every iteration.
//  - a and b may not read the same parameter, because iteration 1 would read
//    the next parameter instead.
//  - When a reads a received @all_to_all result, the check stops there. The
//    caller checks separately that the nodes sending x0 and x1 also share a
//    loop.
//  - `graph` must come from BuildPeerOpGraph so every @all_to_all is in
//    `graph.exchange_index`.
//
// TODO(b/579307586): Support non-consecutive index steps or lookup tables.
bool AreConsecutiveOpsMergeable(const PeerOpGraph& graph, const PeerOpNode& a,
                                const PeerOpNode& b);

// Returns the node that reads the data sent by send node `send`, if it is the
// only reader and reads no other @all_to_all. Otherwise std::nullopt.
// Example, for the send node of ld0:
//
//   readers of ld0               result
//   bitcast(ld0)                 the bitcast node
//   add(ld0, ld1)                nullopt: add also reads ld1
//   bitcast(ld0), negate(ld0)    nullopt: two readers
std::optional<int32_t> OnlyReader(const PeerOpGraph& graph, int32_t send);

using PhasedKernelStep = std::variant<ComputeStep, BarrierStep>;

// How BuildPhasedKernelPlan combines nodes of one stage into a shared phase.
// Example: stage 1 has out0 = bitcast(x0) and out1 = bitcast(x1):
//
//   kNone   {out0}, {out1}   two phases, separate code for each node
//   kBatch  {out0, out1}     one phase, separate code for each node
//   kLoop   {out0, out1}     one phase, out0's code run twice
//
//  - kBatch only combines output nodes with the same schedule.
//  - kLoop folds consecutive nodes with the same code and tile sizes on the
//    next inputs. Each node reads at most one @all_to_all, and its sender
//    and sole reader must fold too.
enum class PhaseCombining { kNone, kBatch, kLoop };

// Complete kernel execution plan: compute stages separated by barriers.
// Example: a 3-stage graph produces 5 steps:
//   [stage 0, barrier, stage 1, barrier, stage 2].
//
//  - `steps` alternates ComputeStep and BarrierStep, starting and ending with a
//    ComputeStep.
//  - `grid_size` is the largest `num_blocks` across all phases in the plan.
struct PhasedKernelPlan {
  std::vector<PhasedKernelStep> steps;
  // Number of GPU blocks to launch. Every barrier in `steps` is validated
  // against this grid size.
  int64_t grid_size = 0;
};

// Options controlling how BuildPhasedKernelPlan builds a PhasedKernelPlan.
struct PhasedKernelPlanOptions {
  int32_t max_num_blocks = kMaxPeerOpBlocksPerGrid;
  // How to combine nodes in one stage into a shared phase. See PhaseCombining.
  PhaseCombining phase_combining = PhaseCombining::kNone;
  // Soft limit on tile bytes one block loads before storing them, based on the
  // largest tile in the phase. One tile bigger than the limit still loads.
  // Example: 128 KB budget with 16 KB tiles allows 128 / 16 = 8 tiles in
  // flight per block.
  //  - Must be greater than 0.
  int64_t max_bytes_in_flight = 128 * 1024;
};

// Builds a full PhasedKernelPlan: assigns stages and blocks, picks one shared
// barrier for all stage boundaries, and fills per-phase schedules.
// Example: 2 GPUs, stage boundary 0 needs pairwise with stride 4 and boundary 1
// needs producer-symmetric with stride 4. Both boundaries get
// producer-symmetric with stride 4, because waiting for every GPU includes the
// single GPU that pairwise needs.
//
//  - `graph` and `tiling` must come from BuildPeerOpGraph and TilePeerOpGraph.
//  - Every edge's barrier is merged into one BarrierStep reused at all
//    boundaries, because all barriers share one signal buffer today.
//  - With kLoop, matching nodes fold before barrier selection. With kBatch,
//    matching output phases batch after barrier selection.
//  - Populates `unroll_factor`, `block_tiles`, and `schedules` on every phase,
//    both send phases and output phases.
//  - Returns InvalidArgumentError if `options.max_bytes_in_flight <= 0`.
//  - Propagates errors from stage building, ResolveEdgeBarrier, GetBlockTiles,
//    and GetScheduleForNumPids.
//  - The `mlir::MLIRContext` backing `tiling` must outlive the returned
//    PhasedKernelPlan, because `block_tiles` and `schedules` hold
//    `SymbolicExpr` values allocated in that context.
absl::StatusOr<PhasedKernelPlan> BuildPhasedKernelPlan(
    const PeerOpGraph& graph, const PeerOpTiling& tiling,
    const PhasedKernelPlanOptions& options);

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_PHASED_KERNEL_PLAN_H_
