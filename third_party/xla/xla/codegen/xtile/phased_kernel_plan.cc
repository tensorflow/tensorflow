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
#include <cstdint>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/codegen/xtile/peer_ops.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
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

}  // namespace xla::xtile
