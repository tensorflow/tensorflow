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

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/codegen/tiling/tiled_hlo.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"

namespace xla::xtile {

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
  gpu::TiledHloComputation tiled;
};

// Tiling of every node in a PeerOpGraph, plus what each edge's reader waits
// for.
struct PeerOpTiling {
  std::vector<TiledPeerOpNode> nodes;
  std::vector<EdgePeerNeed> edge_needs;
  // For each edge: where the reader loads that @all_to_all result inside
  // its tiled computation (nodes[edge.to].tiled).
  std::vector<llvm::SmallVector<const gpu::TiledHloInstruction*, 1>>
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

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_PHASED_KERNEL_PLAN_H_
