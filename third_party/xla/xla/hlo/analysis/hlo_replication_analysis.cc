/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/hlo/analysis/hlo_replication_analysis.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/shape_tree.h"
#include "xla/shape_util.h"
#include "xla/tuple_tree.h"
#include "xla/xla_data.pb.h"

namespace xla {

// When cross_partition_spmd is true, returns the partition IDs of all
// replica groups in which a given replica participates. Specfically, the k-th
// element of the outermost vector in the returned data structure holds the
// partition IDs converted from the global IDs in a collective's
// replica_groups field for replica k.
//
// When cross_partition_spmd is false, returns the replica IDs of all
// replica groups in which a given partition participates. Specfically, the k-th
// element of the outermost vector in the returned data structure holds the
// replica IDs converted from the global IDs in a collective's replica_groups
// field for partition k.

std::vector<std::vector<std::vector<int64_t>>>
HloReplicationAnalysis::GroupsForReplicas(
    absl::Span<const ReplicaGroup> groups) {
  int64_t num_replicas =
      cross_partition_spmd_ ? replica_count_ : num_partitions_;
  std::vector<std::vector<std::vector<int64_t>>> groups_for_replicas(
      num_replicas);
  for (const ReplicaGroup& group : groups) {
    absl::flat_hash_map<int64_t, std::vector<int64_t>> id_to_ids;
    for (int64_t id : group.replica_ids()) {
      int64_t rid = id / num_partitions_;
      int64_t pid = id % num_partitions_;
      if (cross_partition_spmd_) {
        CHECK_LT(rid, num_replicas)
            << "Got replica ID " << rid
            << " which is greater or equal to the number of replicas: "
            << num_replicas;
        id_to_ids[rid].push_back(pid);
      } else {
        CHECK_LT(pid, num_partitions_)
            << "Got partition ID " << rid
            << " which is greater or equal to the number of partitions: "
            << num_partitions_;
        id_to_ids[pid].push_back(rid);
      }
    }
    for (const auto& [id, ids] : id_to_ids) {
      groups_for_replicas[id].push_back(std::move(ids));
    }
  }

  return groups_for_replicas;
}

// Determines whether an HLO instruction is replicated at index based on current
// knowledge in hlo_replication. When cross_partition_spmd is true, the
// instruction must be replicated across all partitions on each replica.
// Similarly, when cross_partition_spmd is false, the instruction must be
// replicated across all replicas on each partition.
HloReplicationAnalysis::HloReplication
HloReplicationAnalysis::DetermineHloInstructionIsReplicated(
    const HloInstruction* hlo, const ShapeIndex& index) {
  const auto merge_operand_replication = [this](const HloInstruction* inst) {
    HloReplication replication = HloReplication::ReplicatedOnAllDevices();
    for (auto operand : inst->operands()) {
      auto operand_it = hlo_replication_.find(operand);
      if (operand_it == hlo_replication_.end()) {
        replication = MergeReplications(replication,
                                        HloReplication::UniqueOnAllDevices());
      } else {
        replication =
            MergeReplications(replication, operand_it->second.element({}));
      }
    }
    return replication;
  };

  auto calculate_all_reduce_all_gather_replication = [this](
                                                         const HloInstruction*
                                                             hlo) {
    if (!hlo->channel_id().has_value()) {
      if (hlo->replica_groups().empty() || hlo->replica_groups().size() == 1) {
        return HloReplication::ReplicatedOnAllDevices();
      }
      if (support_partial_replication_) {
        std::vector<std::vector<std::vector<int64_t>>> device_sets_per_replica(
            1);
        for (const ReplicaGroup& replica_group : hlo->replica_groups()) {
          std::vector<int64_t> device_set;
          for (auto id : replica_group.replica_ids()) {
            device_set.push_back(id);
          }
          device_sets_per_replica[0].push_back(device_set);
        }
        return HloReplication::PartiallyReplicated(device_sets_per_replica);
      }
      return HloReplication::UniqueOnAllDevices();
    } else {
      bool global_id;
      if (hlo->opcode() == HloOpcode::kAllReduce) {
        global_id = Cast<HloAllReduceInstruction>(hlo)->use_global_device_ids();
      } else {
        global_id = Cast<HloAllGatherInstruction>(hlo)->use_global_device_ids();
      }
      if (global_id) {
        // Wrap the replica_groups() in a HashableReplicaGroupSpan to enabling
        // hashing then cache the result of GroupsForReplicas().
        auto [it, inserted] = device_sets_per_replica_map_.try_emplace(
            HashableReplicaGroupSpan(hlo->replica_groups()));
        const std::vector<std::vector<std::vector<int64_t>>>*
            device_sets_per_replica;
        if (inserted) {
          it->second = std::vector<std::vector<std::vector<int64_t>>>(
              GroupsForReplicas(hlo->replica_groups()));
        }
        device_sets_per_replica = &it->second;

        // In the fully replicated case, there is one set of partition or
        // replica IDs on each replica or partition. Since the flattened ID
        // replica groups must contain every device, the size of the set is the
        // number of partitions or replicas.
        bool fully_replicated = true;
        for (const auto& device_sets : *device_sets_per_replica) {
          fully_replicated &=
              device_sets.size() == 1 &&
              (*device_sets.begin()).size() ==
                  (cross_partition_spmd_ ? num_partitions_ : replica_count_);
        }
        if (fully_replicated) {
          return HloReplication::ReplicatedOnAllDevices();
        } else if (support_partial_replication_) {
          return HloReplication::PartiallyReplicated(*device_sets_per_replica);
        } else {
          return HloReplication::UniqueOnAllDevices();
        }
      }
      if (cross_partition_spmd_) {
        return HloReplication::ReplicatedOnAllDevices();
      }
      if (hlo->replica_groups().empty() || hlo->replica_groups().size() == 1) {
        return HloReplication::ReplicatedOnAllDevices();
      }
      return HloReplication::UniqueOnAllDevices();
    }
  };

  if (hlo->opcode() == HloOpcode::kAllReduce ||
      hlo->opcode() == HloOpcode::kAllGather) {
    // All-reduce/all-gather returns same values across partitions/replicas as
    // long as its operands are replicated.
    HloReplication replication = merge_operand_replication(hlo);
    if (replication.IsReplicatedOnAllDevices()) {
      return replication;
    }
    // This is cross-replica-only.
    if (!hlo->channel_id().has_value() && cross_partition_spmd_) {
      return replication;
    }

    // To save compile time on very large replica groups, check first if the
    // replica group dedup map has an entry already populated with the
    // replication and if so return that.
    auto unique_replication_it = replica_group_dedup_map_.find(hlo);
    if (unique_replication_it == replica_group_dedup_map_.end()) {
      VLOG(1) << "No dedup entry for " << hlo->name();
      return calculate_all_reduce_all_gather_replication(hlo);
    }
    std::optional<HloReplication>* unique_replication =
        unique_replication_it->second;
    if (!unique_replication->has_value()) {
      *unique_replication = calculate_all_reduce_all_gather_replication(hlo);
    }
    return **unique_replication;
  }
  if (hlo->HasSideEffectNoRecurse()) {
    return HloReplication::UniqueOnAllDevices();
  }
  if (hlo->opcode() == HloOpcode::kReplicaId) {
    // ReplicaId returns the same value for all partitions in each replica.
    return cross_partition_spmd_ ? HloReplication::ReplicatedOnAllDevices()
                                 : HloReplication::UniqueOnAllDevices();
  }
  if (hlo->opcode() == HloOpcode::kPartitionId) {
    // PartitionId returns the same value for all replicas in each partition.
    return cross_partition_spmd_ ? HloReplication::UniqueOnAllDevices()
                                 : HloReplication::ReplicatedOnAllDevices();
  }
  auto it = hlo_replication_.find(hlo);
  if (hlo->opcode() == HloOpcode::kParameter) {
    // Parameters should have been processed.
    CHECK(it != hlo_replication_.end());
    return it->second.element(index);
  }
  if (it != hlo_replication_.end() &&
      it->second.element(index).IsUniqueOnAllDevices()) {
    // The HLO is already marked as non-replicated.
    return it->second.element(index);
  }

  if (hlo->opcode() == HloOpcode::kConstant) {
    return HloReplication::ReplicatedOnAllDevices();
  }

  if (hlo->opcode() == HloOpcode::kCustomCall &&
      (hlo->custom_call_target() == "X64SplitLow" ||
       hlo->custom_call_target() == "X64SplitHigh" ||
       hlo->custom_call_target() == "X64Combine")) {
    return merge_operand_replication(hlo);
  }

  // Pattern-match and process cases where the HLO is partially replicated.
  if (support_partial_replication_) {
    // Below is a very specific pattern to match the SPMD pipeline case.
    if (hlo->opcode() == HloOpcode::kDynamicSlice) {
      const HloInstruction* ds_buffer = hlo->operand(0);
      if (hlo->dynamic_slice_sizes().size() == 1 &&
          hlo->dynamic_slice_sizes()[0] == 1 &&
          ds_buffer->opcode() == HloOpcode::kConstant &&
          ds_buffer->shape().dimensions().size() == 1 &&
          ds_buffer->shape().element_type() == PrimitiveType::S32 &&
          ((cross_partition_spmd_ &&
            hlo->operand(1)->opcode() == HloOpcode::kPartitionId) ||
           (!cross_partition_spmd_ &&
            hlo->operand(1)->opcode() == HloOpcode::kReplicaId))) {
        const HloModule* hlo_module = hlo->GetModule();
        int64_t num_devices = cross_partition_spmd_
                                  ? hlo_module->config().num_partitions()
                                  : hlo_module->config().replica_count();
        absl::flat_hash_map<int64_t, std::vector<int64_t>> value_to_device_set;
        for (int64_t device_id = 0; device_id < num_devices; ++device_id) {
          std::optional<int64_t> value =
              ds_buffer->literal().GetIntegralAsS64({device_id});
          value_to_device_set[*value].push_back(device_id);
        }
        std::vector<std::vector<std::vector<int64_t>>> device_sets_per_replica(
            1);
        for (const auto& value_and_device_set : value_to_device_set) {
          device_sets_per_replica[0].push_back(value_and_device_set.second);
        }
        return HloReplication::PartiallyReplicated(device_sets_per_replica);
      }
    }
  }

  if (hlo->IsElementwise() ||                             //
      hlo->opcode() == HloOpcode::kConcatenate ||         //
      hlo->opcode() == HloOpcode::kConvolution ||         //
      hlo->opcode() == HloOpcode::kDot ||                 //
      hlo->opcode() == HloOpcode::kReduce ||              //
      hlo->opcode() == HloOpcode::kBroadcast ||           //
      hlo->opcode() == HloOpcode::kTranspose ||           //
      hlo->opcode() == HloOpcode::kReshape ||             //
      hlo->opcode() == HloOpcode::kBitcast ||             //
      hlo->opcode() == HloOpcode::kReverse ||             //
      hlo->opcode() == HloOpcode::kGather ||              //
      hlo->opcode() == HloOpcode::kScatter ||             //
      hlo->opcode() == HloOpcode::kIota ||                //
      hlo->opcode() == HloOpcode::kPad ||                 //
      hlo->opcode() == HloOpcode::kSlice ||               //
      hlo->opcode() == HloOpcode::kDynamicSlice ||        //
      hlo->opcode() == HloOpcode::kDynamicUpdateSlice ||  //
      hlo->opcode() == HloOpcode::kReduceWindow ||        //
      hlo->opcode() == HloOpcode::kCopy) {
    return merge_operand_replication(hlo);
  }
  return HloReplication::UniqueOnAllDevices();
}

const TupleTree<HloReplicationAnalysis::HloReplication>&
HloReplicationAnalysis::GetReplication(const HloInstruction* inst) const {
  auto it = hlo_replication_.find(inst);
  CHECK(it != hlo_replication_.end())
      << inst->name() << " has no replication yet";
  return it->second;
}

bool HloReplicationAnalysis::CombineReplication(
    const TupleTree<HloReplication>& source, TupleTree<HloReplication>* dest) {
  bool updated = false;
  // Both trees are built from compatible shapes, so their pre order nodes line
  // up one to one.
  auto source_node = source.begin();
  for (TupleTree<HloReplication>::NodePair& node : *dest) {
    CHECK(source_node != source.end())
        << "source tree ends before " << node.first;
    CHECK(source_node->first == node.first)
        << source_node->first << " vs " << node.first;
    HloReplication new_replication =
        MergeReplications(node.second, source_node->second);
    if (!node.second.Equal(new_replication)) {
      node.second = std::move(new_replication);
      updated = true;
    }
    ++source_node;
  }
  return updated;
}

bool HloReplicationAnalysis::AssignOrCombineReplication(
    TupleTree<HloReplication> replication, const HloInstruction* dest) {
  auto [it, inserted] =
      hlo_replication_.try_emplace(dest, std::move(replication));
  // try_emplace leaves `replication` untouched when the key exists.
  if (inserted || CombineReplication(replication, &it->second)) {
    OnReplicationChanged(dest);
    return true;
  }
  return false;
}

bool HloReplicationAnalysis::PropagateReplication(const HloInstruction* source,
                                                  const HloInstruction* dest) {
  auto source_it = hlo_replication_.find(source);
  if (source_it == hlo_replication_.end()) {
    return false;
  }
  auto dest_it = hlo_replication_.find(dest);
  if (dest_it != hlo_replication_.end()) {
    if (!CombineReplication(source_it->second, &dest_it->second)) {
      return false;
    }
  } else {
    // Copy before inserting: the insertion may rehash the map.
    TupleTree<HloReplication> copy(source_it->second);
    hlo_replication_.try_emplace(dest, std::move(copy));
  }
  OnReplicationChanged(dest);
  return true;
}

bool HloReplicationAnalysis::MarkNotReplicated(const HloInstruction* inst) {
  auto [it, inserted] = hlo_replication_.try_emplace(
      inst, inst->shape(), HloReplication::UniqueOnAllDevices());
  if (inserted) {
    OnReplicationChanged(inst);
    return true;
  }
  // Merging any value with UniqueOnAllDevices() gives UniqueOnAllDevices(), so
  // the existing tree is overwritten in place; only nodes that were not unique
  // yet count as a change for the fixed point.
  bool updated = false;
  for (TupleTree<HloReplication>::NodePair& node : it->second) {
    if (!node.second.IsUniqueOnAllDevices()) {
      node.second = HloReplication::UniqueOnAllDevices();
      updated = true;
    }
  }
  if (updated) {
    OnReplicationChanged(inst);
  }
  return updated;
}

void HloReplicationAnalysis::OnReplicationChanged(const HloInstruction* inst) {
  const HloComputation* computation = inst->parent();
  // With partial replication every visit evaluates every instruction. Users
  // come later in post order, so a visit that evaluates every instruction of
  // the computation reaches them, and only a change of its root matters.
  if (support_partial_replication_ ||
      (computation == visiting_computation_ && visiting_all_instructions_ &&
       inst != computation->root_instruction())) {
    return;
  }
  MarkDependentsDirty(inst);
}

void HloReplicationAnalysis::MarkDependentsDirty(const HloInstruction* inst) {
  const HloComputation* computation = inst->parent();
  if (inst == computation->root_instruction()) {
    for (const HloInstruction* caller : computation->caller_instructions()) {
      MarkDirty(caller);
    }
  }
  // The first visit of a computation evaluates every instruction too.
  if (computation == visiting_computation_ && visiting_all_instructions_) {
    return;
  }
  auto it = computation_states_.find(computation);
  if (it == computation_states_.end() || !it->second.visited) {
    return;
  }
  for (const HloInstruction* user : inst->users()) {
    MarkDirty(user);
  }
}

void HloReplicationAnalysis::MarkDirty(const HloInstruction* inst) {
  // An instruction without a replication has not been evaluated yet. A visit
  // that evaluates every instruction reaches it later, or is evaluating it now
  // and MarkEvaluated then checks the computations it calls.
  if (!hlo_replication_.contains(inst) || !dirty_.insert(inst).second) {
    return;
  }
  const HloComputation* computation = inst->parent();
  if (computation_states_[computation].num_dirty++ == 0) {
    for (const HloInstruction* caller : computation->caller_instructions()) {
      MarkDirty(caller);
    }
  }
}

void HloReplicationAnalysis::MarkEvaluated(const HloInstruction* inst) {
  for (const HloComputation* callee : inst->called_computations()) {
    auto it = computation_states_.find(callee);
    if (it != computation_states_.end() && it->second.num_dirty > 0) {
      MarkDirty(inst);
      return;
    }
  }
  if (dirty_.erase(inst) > 0) {
    --computation_states_[inst->parent()].num_dirty;
  }
}

bool HloReplicationAnalysis::ComputeHloReplicationOnComputation(
    const HloComputation* computation, bool mark_everything_not_replicated) {
  // A repeat visit with everything marked unique cannot change anything.
  if (mark_everything_not_replicated &&
      !computations_marked_not_replicated_.insert(computation).second) {
    return false;
  }
  ComputationState& state = computation_states_[computation];
  if (state.post_order.empty()) {
    state.post_order = computation->MakeInstructionPostOrder();
  }
  // A repeat visit that does not mark evaluates only the dirty instructions:
  // merging a value that is replicated or unique on all devices with itself
  // changes nothing. A partially replicated value whose device sets are all
  // singletons merges with itself to unique, so with partial replication every
  // visit evaluates every instruction.
  const bool evaluate_all = !state.visited || mark_everything_not_replicated ||
                            support_partial_replication_;
  if (!evaluate_all && state.num_dirty == 0) {
    return false;
  }
  const HloComputation* outer_computation = visiting_computation_;
  const bool outer_evaluates_all = visiting_all_instructions_;
  visiting_computation_ = computation;
  visiting_all_instructions_ = evaluate_all;
  bool changed = false;
  for (const HloInstruction* inst : state.post_order) {
    if (!evaluate_all && !dirty_.contains(inst)) {
      continue;
    }
    // Whether the evaluation visits the computations that `inst` calls.
    bool visits_computations = false;
    // For the opcodes below that we do special handling, we don't need to
    // explicitly check mark_everything_not_replicated because if it is set, the
    // operands should already be marked as not replicated.
    if (inst->opcode() == HloOpcode::kWhile) {
      visits_computations = true;
      // Since while body's input and output alias each other, we need to run it
      // multiple times until a fixed point is reached.
      while (true) {
        // First, propagate the input's and body root's shape trees to the
        // parameters of the body and condition.
        bool updated = PropagateReplication(
            inst->operand(0),
            inst->while_condition()->parameter_instruction(0));
        updated |= PropagateReplication(
            inst->while_body()->root_instruction(),
            inst->while_condition()->parameter_instruction(0));
        updated |= PropagateReplication(
            inst->operand(0), inst->while_body()->parameter_instruction(0));
        updated |=
            PropagateReplication(inst->while_body()->root_instruction(),
                                 inst->while_body()->parameter_instruction(0));
        // Compute the condition.
        updated |= ComputeHloReplicationOnComputation(
            inst->while_condition(), mark_everything_not_replicated);
        // Compute the body. If the condition is not replicated, the while body
        // should be different across replicas.
        if (!loops_known_with_same_iterations_.contains(inst) &&
            !GetReplication(inst->while_condition()->root_instruction())
                 .element({})
                 .IsReplicatedOnAllDevices()) {
          updated |= ComputeHloReplicationOnComputation(
              inst->while_body(), /*mark_everything_not_replicated=*/true);
        } else {
          updated |= ComputeHloReplicationOnComputation(
              inst->while_body(), mark_everything_not_replicated);
        }
        if (!updated) {
          break;
        }
        changed = true;
      }
      // Propagate the input's and body root's shape trees to the while HLO.
      changed |= PropagateReplication(inst->operand(0), inst);
      changed |=
          PropagateReplication(inst->while_body()->root_instruction(), inst);
    } else if (inst->opcode() == HloOpcode::kCall ||
               inst->opcode() == HloOpcode::kFusion) {
      visits_computations = true;
      changed |= ComputeHloReplicationOnCallOrFusion(
          inst, mark_everything_not_replicated);
    } else if (inst->opcode() == HloOpcode::kConditional) {
      visits_computations = true;
      // Propagate inputs' shape trees to the called computations' parameters.
      for (int64_t i = 0; i < inst->called_computations().size(); ++i) {
        changed |= PropagateReplication(
            inst->operand(i + 1),
            inst->called_computations()[i]->parameter_instruction(0));
      }
      // If the condition is not replicated, the conditional result should be
      // different across replicas.
      if (!GetReplication(inst->operand(0))
               .element({})
               .IsReplicatedOnAllDevices()) {
        for (auto called : inst->called_computations()) {
          changed |= ComputeHloReplicationOnComputation(
              called,
              /*mark_everything_not_replicated=*/true);
        }
        changed |= MarkNotReplicated(inst);
      } else {
        for (auto called : inst->called_computations()) {
          changed |= ComputeHloReplicationOnComputation(
              called, mark_everything_not_replicated);
          changed |= PropagateReplication(called->root_instruction(), inst);
        }
      }
    } else if (inst->opcode() == HloOpcode::kTuple) {
      // When marking, the tuple is unique at its own index like every other
      // value of the computation; its elements come from marked operands.
      TupleTree<HloReplication> tree(
          inst->shape(), mark_everything_not_replicated
                             ? HloReplication::UniqueOnAllDevices()
                             : HloReplication::ReplicatedOnAllDevices());
      for (int64_t i = 0; i < inst->operand_count(); ++i) {
        CHECK_OK(tree.CopyCompatibleSubtreeFrom(
            GetReplication(inst->operand(i)), {}, {i}));
      }
      changed |= AssignOrCombineReplication(std::move(tree), inst);
    } else if (inst->opcode() == HloOpcode::kOptimizationBarrier) {
      changed |= PropagateReplication(inst->operand(0), inst);
    } else if (inst->opcode() == HloOpcode::kGetTupleElement) {
      TupleTree<HloReplication> tree(inst->shape(),
                                     HloReplication::ReplicatedOnAllDevices());
      CHECK_OK(tree.CopyCompatibleSubtreeFrom(GetReplication(inst->operand(0)),
                                              {inst->tuple_index()}, {}));
      changed |= AssignOrCombineReplication(std::move(tree), inst);
    } else if (inst->opcode() == HloOpcode::kInfeed && cross_partition_spmd_ &&
               !mark_everything_not_replicated) {
      // Replicated elements are equal on every partition only if all of them
      // run the infeed equally often, so marked computations skip this rule.
      TupleTree<HloReplication> tree(inst->shape(),
                                     HloReplication::UniqueOnAllDevices());
      if (inst->has_sharding()) {
        auto sharding = inst->sharding().GetAsShapeTree(inst->shape());
        tree.ForEachMutableElement(
            [&sharding](const ShapeIndex& index, HloReplication* data) {
              *data = sharding.element(index).IsReplicated()
                          ? HloReplication::ReplicatedOnAllDevices()
                          : HloReplication::UniqueOnAllDevices();
            });
      }
      changed |= AssignOrCombineReplication(std::move(tree), inst);
    } else if (mark_everything_not_replicated) {
      changed |= MarkNotReplicated(inst);
    } else {
      TupleTree<HloReplication> tree(inst->shape(),
                                     HloReplication::ReplicatedOnAllDevices());
      for (TupleTree<HloReplication>::NodePair& node : tree) {
        node.second = DetermineHloInstructionIsReplicated(inst, node.first);
      }
      changed |= AssignOrCombineReplication(std::move(tree), inst);
    }
    if (state.num_dirty > 0 || visits_computations) {
      MarkEvaluated(inst);
    }
  }
  state.visited = true;
  visiting_computation_ = outer_computation;
  visiting_all_instructions_ = outer_evaluates_all;
  return changed;
}

bool HloReplicationAnalysis::ComputeHloReplicationOnCallOrFusion(
    const HloInstruction* inst, bool mark_everything_not_replicated) {
  bool changed = false;
  const HloComputation* called = inst->called_computations().front();
  // If the called computation has several call sites, conservatively mark
  // everything inside as not-replicated, since we can't reason about
  // context sensitivity.
  if (called->caller_instructions().size() > 1) {
    changed |= ComputeHloReplicationOnComputation(
        called,
        /*mark_everything_not_replicated=*/true);
  } else {
    for (int64_t i = 0; i < inst->operand_count(); ++i) {
      changed |= PropagateReplication(inst->operand(i),
                                      called->parameter_instruction(i));
    }
    changed |= ComputeHloReplicationOnComputation(
        called, mark_everything_not_replicated);
  }
  changed |= PropagateReplication(called->root_instruction(), inst);
  return changed;
}

absl::Status HloReplicationAnalysis::ComputeHloReplication() {
  // Add entry parameters to the above sets according to user annotation.
  // Replicated modules read from `parameter_replicated_at_leaf_buffers` whereas
  // SPMD partitioned modules read from HloSharding attributes.
  auto entry = module_->entry_computation();
  for (int i = 0; i < entry->num_parameters(); ++i) {
    auto param = entry->parameter_instruction(i);
    TupleTree<HloReplication> tree(param->shape(),
                                   HloReplication::UniqueOnAllDevices());

    std::unique_ptr<ShapeTree<HloSharding>> sharding_tree = nullptr;
    if (cross_partition_spmd_) {
      const HloSharding* sharding = nullptr;
      if (module_->has_spmd_parameters_shardings()) {
        CHECK_LT(i, module_->spmd_parameters_shardings().size());
        sharding = &module_->spmd_parameters_shardings()[i];
      } else if (param->has_sharding()) {
        sharding = &param->sharding();
      }
      if (sharding != nullptr) {
        ABSL_ASSIGN_OR_RETURN(auto result, sharding->AsShapeTree(param->shape()));
        sharding_tree =
            std::make_unique<ShapeTree<HloSharding>>(std::move(result));
      }
    }

    const auto& replication = param->parameter_replicated_at_leaf_buffers();
    int leaf_index = 0;
    absl::Status status = ShapeUtil::ForEachSubshapeWithStatus(
        param->shape(), [&](const Shape& subshape, const ShapeIndex& index) {
          if (!ShapeUtil::IsLeafIndex(param->shape(), index)) {
            return absl::OkStatus();
          }
          if (sharding_tree != nullptr) {
            // In cross-partition spmd mode, set parameter replication status
            // based on the parameter's sharding.
            *tree.mutable_element(index) =
                sharding_tree->element(index).IsReplicated()
                    ? HloReplication::ReplicatedOnAllDevices()
                    : HloReplication::UniqueOnAllDevices();
          }
          if (replication) {
            // If parameter replication status has been set explicitly, use that
            // instead.
            if (!cross_partition_spmd_ && (*replication)[leaf_index]) {
              // Setting parameter replication status for replicas in
              // non cross-partition spmd mode.
              *tree.mutable_element(index) =
                  HloReplication::ReplicatedOnAllDevices();
            }
            if (cross_partition_spmd_ && !(*replication)[leaf_index]) {
              // Setting paramemter replication status for partitions in
              // cross-partition spmd mode.
              *tree.mutable_element(index) =
                  HloReplication::UniqueOnAllDevices();
            }
            ++leaf_index;
          }
          return absl::OkStatus();
        });
    ABSL_RETURN_IF_ERROR(status);
    hlo_replication_[param] = std::move(tree);
  }
  ComputeHloReplicationOnComputation(entry,
                                     /*mark_everything_not_replicated=*/false);
  // Scratch state of the walk.
  computation_states_.clear();
  dirty_.clear();
  computations_marked_not_replicated_.clear();
  return absl::OkStatus();
}

void HloReplicationAnalysis::BuildReplicaGroupDedupMap() {
  std::vector<std::vector<const HloInstruction*>> dedupable_instructions;
  for (const HloComputation* computation :
       module_->MakeNonfusionComputations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kAllReduce ||
          instruction->opcode() == HloOpcode::kAllGather) {
        auto dedupable_it = absl::c_find_if(
            dedupable_instructions,
            [&](const std::vector<const HloInstruction*>& insts) {
              const HloInstruction* other = insts.at(0);
              auto use_global_device_ids = [&](const HloInstruction* inst) {
                if (inst->opcode() == HloOpcode::kAllReduce) {
                  return Cast<HloAllReduceInstruction>(inst)
                      ->use_global_device_ids();
                }
                return Cast<HloAllGatherInstruction>(inst)
                    ->use_global_device_ids();
              };
              // The existence of channel ids, global device ids and the replica
              // groups can affect whether the instruction is replicated. So
              // include these in the dedup cache key.
              return instruction->channel_id().has_value() ==
                         other->channel_id().has_value() &&
                     use_global_device_ids(instruction) ==
                         use_global_device_ids(other) &&
                     absl::c_equal(
                         instruction->replica_groups(), other->replica_groups(),
                         [](const ReplicaGroup& a, const ReplicaGroup& b) {
                           return absl::c_equal(a.replica_ids(),
                                                b.replica_ids());
                         });
            });
        if (dedupable_it == dedupable_instructions.end()) {
          dedupable_instructions.push_back({instruction});
        } else {
          dedupable_it->push_back(instruction);
        }
      }
    }
  }

  unique_replications_.reserve(dedupable_instructions.size());
  for (auto& insts : dedupable_instructions) {
    unique_replications_.push_back(std::nullopt);
    for (const HloInstruction* inst : insts) {
      replica_group_dedup_map_[inst] = &unique_replications_.back();
    }
  }
}

bool HloReplicationAnalysis::HloInstructionIsReplicatedAt(
    const HloInstruction* inst, const ShapeIndex& index) const {
  auto it = hlo_replication_.find(inst);
  if (it == hlo_replication_.end()) {
    return false;
  }
  return it->second.element(index).IsReplicatedOnAllDevices();
}

bool HloReplicationAnalysis::HloInstructionIsReplicatedAt(
    const HloInstruction* inst, const ShapeIndex& index,
    absl::Span<const ReplicaGroup> replica_groups) const {
  auto it = hlo_replication_.find(inst);
  if (it == hlo_replication_.end()) {
    return false;
  }
  VLOG(5) << "HloInstructionIsReplicatedAt is called on " << inst->name()
          << ", index: " << index.ToString()
          << ", replication: " << it->second.element(index).ToString();
  if (replica_groups.empty()) {
    return it->second.element(index).IsReplicatedOnAllDevices();
  }
  if (it->second.element(index).IsReplicatedOnAllDevices()) {
    return true;
  }
  if (it->second.element(index).IsUniqueOnAllDevices()) {
    return false;
  }
  for (const ReplicaGroup& replica_group : replica_groups) {
    if (!it->second.element(index).IsReplicatedWithinSubgroup(
            replica_group.replica_ids())) {
      return false;
    }
  }
  return true;
}

/* static */ absl::StatusOr<std::unique_ptr<HloReplicationAnalysis>>
HloReplicationAnalysis::Run(const HloModule* module,
                            bool cross_partition_spmd) {
  const absl::flat_hash_set<const HloInstruction*> empty;
  return Run(module, cross_partition_spmd, &empty);
}

/* static */ absl::StatusOr<std::unique_ptr<HloReplicationAnalysis>>
HloReplicationAnalysis::Run(const HloModule* module, bool cross_partition_spmd,
                            const absl::flat_hash_set<const HloInstruction*>*
                                loops_known_with_same_iterations) {
  auto analysis = absl::WrapUnique(new HloReplicationAnalysis(
      module, cross_partition_spmd, loops_known_with_same_iterations,
      /*support_partial_replication=*/false));
  analysis->BuildReplicaGroupDedupMap();
  ABSL_RETURN_IF_ERROR(analysis->ComputeHloReplication());
  return analysis;
}

/* static */ absl::StatusOr<std::unique_ptr<HloReplicationAnalysis>>
HloReplicationAnalysis::RunWithPartialReplication(const HloModule* module,
                                                  bool cross_partition_spmd) {
  const absl::flat_hash_set<const HloInstruction*> empty;
  auto analysis = absl::WrapUnique(
      new HloReplicationAnalysis(module, cross_partition_spmd, &empty,
                                 /*support_partial_replication=*/true));
  analysis->BuildReplicaGroupDedupMap();
  ABSL_RETURN_IF_ERROR(analysis->ComputeHloReplication());
  return analysis;
}

HloReplicationAnalysis::HloReplication::HloReplication()
    : state_(State::kReplicatedOnAllDevices) {}

HloReplicationAnalysis::HloReplication::HloReplication(
    HloReplicationAnalysis::HloReplication::State state)
    : state_(state) {
  DCHECK(state != State::kPartiallyReplicated);
}

HloReplicationAnalysis::HloReplication::HloReplication(
    absl::Span<const std::vector<int64_t>> device_set_root_per_replica)
    : state_(State::kPartiallyReplicated),
      device_set_root_per_replica_(
          std::make_shared<
              HashOnConstruction<std::vector<std::vector<int64_t>>>>(
              device_set_root_per_replica)) {}

HloReplicationAnalysis::HloReplication
HloReplicationAnalysis::HloReplication::ReplicatedOnAllDevices() {
  return HloReplication(State::kReplicatedOnAllDevices);
}

HloReplicationAnalysis::HloReplication
HloReplicationAnalysis::HloReplication::UniqueOnAllDevices() {
  return HloReplication(State::kUniqueOnAllDevices);
}

HloReplicationAnalysis::HloReplication
HloReplicationAnalysis::HloReplication::PartiallyReplicated(
    absl::Span<const std::vector<std::vector<int64_t>>>
        device_sets_per_replica) {
  std::vector<std::vector<int64_t>> device_set_root_per_replica;
  for (int i = 0; i < device_sets_per_replica.size(); ++i) {
    const std::vector<std::vector<int64_t>>& device_sets =
        device_sets_per_replica[i];
    int64_t max_device_id = 0;
    for (const std::vector<int64_t>& device_set : device_sets) {
      for (int64_t device_id : device_set) {
        max_device_id = std::max(max_device_id, device_id);
      }
    }
    std::vector<int64_t> device_set_root;
    device_set_root.resize(max_device_id + 1);
    for (const std::vector<int64_t>& device_set : device_sets) {
      int64_t min_device_id = *absl::c_min_element(device_set);
      for (int64_t device_id : device_set) {
        device_set_root[device_id] = min_device_id;
      }
    }
    device_set_root_per_replica.push_back(std::move(device_set_root));
  }
  return HloReplication(device_set_root_per_replica);
}

HloReplicationAnalysis::HloReplication
HloReplicationAnalysis::HloReplication::Merge(
    const HloReplication& other) const {
  switch (state_) {
    case State::kReplicatedOnAllDevices:
      return other;
    case State::kUniqueOnAllDevices:
      return *this;
    case State::kPartiallyReplicated: {
      switch (other.state_) {
        case State::kReplicatedOnAllDevices:
          return *this;
        case State::kUniqueOnAllDevices:
          return other;
        case State::kPartiallyReplicated: {
          bool unique_on_all_devices = true;
          std::vector<std::vector<std::vector<int64_t>>>
              device_sets_per_replica;
          CHECK_EQ(device_set_root_per_replica_->size(),
                   other.device_set_root_per_replica_->size());
          for (int i = 0; i < device_set_root_per_replica_->size(); ++i) {
            const std::vector<int64_t>& my_device_set_root =
                device_set_root_per_replica_->at(i);
            const std::vector<int64_t>& other_device_set_root =
                other.device_set_root_per_replica_->at(i);
            absl::flat_hash_map<int64_t, std::vector<int64_t>>
                value_to_device_set;
            size_t num_devices = my_device_set_root.size();
            for (int64_t device_id = 0; device_id < num_devices; ++device_id) {
              int64_t new_value = my_device_set_root[device_id] * num_devices +
                                  other_device_set_root[device_id];
              value_to_device_set[new_value].push_back(device_id);
            }
            CHECK_LE(value_to_device_set.size(), num_devices);
            std::vector<std::vector<int64_t>> device_sets;
            for (const auto& value_and_device_set : value_to_device_set) {
              device_sets.push_back(value_and_device_set.second);
            }
            device_sets_per_replica.push_back(std::move(device_sets));
            unique_on_all_devices &= value_to_device_set.size() == num_devices;
          }
          if (unique_on_all_devices) {
            return HloReplication::UniqueOnAllDevices();
          }
          return HloReplication::PartiallyReplicated(device_sets_per_replica);
        }
      }
    }
  }
}

bool HloReplicationAnalysis::HloReplication::Equal(
    const HloReplication& other) const {
  if (state_ != other.state_) {
    return false;
  }
  if (state_ != State::kPartiallyReplicated) {
    return true;
  }
  return device_set_root_per_replica_->hash_ ==
         other.device_set_root_per_replica_->hash_;
}

bool HloReplicationAnalysis::HloReplication::operator==(
    const HloReplicationAnalysis::HloReplication& rhs) const {
  return Equal(rhs);
}

bool HloReplicationAnalysis::HloReplication::IsReplicatedOnAllDevices() const {
  return state_ == State::kReplicatedOnAllDevices;
}

bool HloReplicationAnalysis::HloReplication::IsUniqueOnAllDevices() const {
  return state_ == State::kUniqueOnAllDevices;
}

bool HloReplicationAnalysis::HloReplication::IsPartiallyReplicated() const {
  return state_ == State::kPartiallyReplicated;
}

bool HloReplicationAnalysis::HloReplication::IsReplicatedWithinSubgroup(
    absl::Span<const int64_t> device_ids) const {
  if (device_ids.empty()) return true;
  if (state_ != State::kPartiallyReplicated) {
    return state_ == State::kReplicatedOnAllDevices;
  }
  for (const std::vector<int64_t>& device_set_roots :
       *device_set_root_per_replica_) {
    if (!absl::c_all_of(device_ids,
                        [&device_ids, &device_set_roots](int device_id) {
                          return device_set_roots[device_id] ==
                                 device_set_roots[device_ids.front()];
                        })) {
      return false;
    }
  }
  return true;
}

std::string HloReplicationAnalysis::HloReplication::ToString() const {
  switch (state_) {
    case State::kReplicatedOnAllDevices:
      return "ReplicatedOnAllDevices";
    case State::kUniqueOnAllDevices:
      return "UniqueOnAllDevices";
    case State::kPartiallyReplicated:
      std::ostringstream oss;
      oss << "PartiallyReplicated{";
      for (int k = 0; k < device_set_root_per_replica_->size(); ++k) {
        if (k > 0) {
          oss << ", ";
        }
        oss << absl::StrCat(
            "{", absl::StrJoin(device_set_root_per_replica_->at(k), ","), "}");
      }
      oss << "}";
      return oss.str();
  }
}

}  // namespace xla
