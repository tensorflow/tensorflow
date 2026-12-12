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

#include "absl/status/statusor.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"

namespace xla::xtile {

// One piece of the fusion that runs without waiting on other GPUs. See the
// examples on PeerOpGraph. A node writes exactly one thing and may read any
// number of @all_to_all results. If a value feeds two writes (e.g. two
// @all_to_all ops), each write gets its own node and the shared part is
// computed by both.
//  - stage: which phase the node runs in, counted from 0. A node that reads
//    an @all_to_all runs one phase after that op's send node.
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

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_PHASED_KERNEL_PLAN_H_
