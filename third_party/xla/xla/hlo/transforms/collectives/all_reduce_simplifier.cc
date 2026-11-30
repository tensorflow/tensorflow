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

#include "xla/hlo/transforms/collectives/all_reduce_simplifier.h"

#include <cstdint>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/hlo_replication_analysis.h"
#include "xla/hlo/ir/collective_op_group_mode.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal_util.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/xla_data.pb.h"

namespace xla {

absl::StatusOr<bool> AllReduceSimplifier::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  ABSL_ASSIGN_OR_RETURN(
      auto replication,
      HloReplicationAnalysis::Run(module, /*cross_partition_spmd=*/false));
  std::vector<std::pair<HloInstruction*, int64_t>> all_reduces_to_replace;

  // Returns the number of participants in a replica group if all groups have
  // the same size, or -1 if they have different sizes.
  // Number of participants depends on the mode of the collective operation.
  auto get_participant_counts_for_replica_group =
      [](const HloInstruction* all_reduce) -> absl::StatusOr<int64_t> {
    const HloModuleConfig& config = all_reduce->GetModule()->config();
    ABSL_ASSIGN_OR_RETURN(
        CollectiveOpGroupMode group_mode,
        GetCollectiveOpGroupMode(all_reduce->channel_id().has_value(),
                                 Cast<HloAllReduceInstruction>(all_reduce)
                                     ->use_global_device_ids()));

    int64_t num_devices = config.num_partitions();
    int64_t num_replicas = config.replica_count();
    ABSL_ASSIGN_OR_RETURN(std::vector<int64_t> participant_counts,
                     GetParticipantCountsForReplicaGroups(
                         num_replicas, num_devices,
                         all_reduce->replica_groups(), group_mode));
    if (participant_counts.empty()) {
      return -1;
    }
    if (!absl::c_all_of(participant_counts, [&](int64_t participant_count) {
          return participant_count == participant_counts[0];
        })) {
      return -1;
    }
    return participant_counts[0];
  };

  // AllGather and ReduceScatter with the same input and output shape
  bool changed = false;
  std::vector<HloComputation*> async_computations_to_remove;
  for (auto computation : module->computations(execution_threads)) {
    if (computation->IsAsyncComputation()) {
      HloInstruction* root = computation->root_instruction();
      if ((root->opcode() == HloOpcode::kAllGather ||
           root->opcode() == HloOpcode::kReduceScatter) &&
          ShapeUtil::Compatible(root->shape(), root->operand(0)->shape())) {
        async_computations_to_remove.push_back(computation);
      }
    } else {
      for (HloInstruction* inst : computation->MakeInstructionPostOrder()) {
        if ((inst->opcode() == HloOpcode::kAllGather ||
             inst->opcode() == HloOpcode::kReduceScatter) &&
            ShapeUtil::Compatible(inst->shape(), inst->operand(0)->shape())) {
          changed = true;
          ABSL_RETURN_IF_ERROR(
              computation->ReplaceInstruction(inst, inst->mutable_operand(0)));
        }
      }
    }
  }

  for (HloComputation* computation : async_computations_to_remove) {
    auto callers = computation->caller_instructions(HloOpcode::kAsyncStart);
    TF_RET_CHECK(callers.size() == 1)
        << "Expected exactly one caller for async computation "
        << computation->name();
    HloInstruction* async_start = callers[0];
    HloInstruction* input = async_start->mutable_operand(0);
    HloInstruction* async_done = nullptr;
    for (HloInstruction* user : async_start->users()) {
      if (user->opcode() == HloOpcode::kAsyncDone) {
        async_done = user;
        break;
      }
    }
    TF_RET_CHECK(async_done != nullptr)
        << "Expected async-done for async-start " << async_start->name();
    ABSL_RETURN_IF_ERROR(
        async_done->parent()->ReplaceInstruction(async_done, input));
    ABSL_RETURN_IF_ERROR(module->RemoveEmbeddedComputation(computation));
    changed = true;
  }

  for (auto computation : module->computations(execution_threads)) {
    for (HloInstruction* inst : computation->MakeInstructionPostOrder()) {
      if (!inst->shape().IsArray()) {
        // We currently do not change tuple-shaped all-reduce.
        // Until XLA will support Token fed AllReduce(), the PyTorch client code
        // uses a fake data token (constant) which relies on this pass to not
        // optimize out (being fed within a tuple input).
        continue;
      }
      if (!inst->IsCrossReplicaAllReduce() && !inst->IsCrossModuleAllReduce()) {
        continue;
      }
      if (inst->opcode() == HloOpcode::kAllReduceStart ||
          inst->opcode() == HloOpcode::kAllReduceDone) {
        // TODO: b/501070020 - Support asynchronous all-reduce.
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(int64_t group_size,
                       get_participant_counts_for_replica_group(inst));

      // We will not simplify this all reduce if any of the following is true:
      // 1. All group do not have the same size.
      //
      // 2. The AllReduce is not cross replica and the group size is not 1.
      // Since the replication analysis performed earlier is only for cross
      // replica spmd.
      //
      // 3. The AllReduce is not cross replica and the module is not using spmd.
      if (group_size <= 0 ||
          (!inst->IsCrossReplicaAllReduce() && group_size != 1) ||
          (!inst->IsCrossReplicaAllReduce() &&
           !module->config().use_spmd_partitioning())) {
        continue;
      }
      if (replication->HloInstructionIsReplicatedAt(inst->operand(0), {}) ||
          group_size == 1) {
        all_reduces_to_replace.push_back({inst, group_size});
      }
    }
  }

  for (auto all_reduce_and_group_size : all_reduces_to_replace) {
    auto all_reduce = all_reduce_and_group_size.first;
    const int64_t replica_group_size = all_reduce_and_group_size.second;
    if (replica_group_size == 1) {
      ABSL_RETURN_IF_ERROR(all_reduce->parent()->ReplaceInstruction(
          all_reduce, all_reduce->mutable_operand(0)));
      changed = true;
      continue;
    }
    if (all_reduce->to_apply()->instruction_count() != 3 ||
        all_reduce->to_apply()->num_parameters() != 2) {
      continue;
    }
    HloInstruction* replacement;
    switch (all_reduce->to_apply()->root_instruction()->opcode()) {
      case HloOpcode::kAdd: {
        if (replica_group_size > INT32_MAX) {
          continue;
        }
        PrimitiveType element_type = all_reduce->shape().element_type();
        PrimitiveType mul_type = element_type;
        if (!ShapeUtil::ElementIsIntegral(all_reduce->shape())) {
          // Promote to F32 if the group size rounds or overflows in the type.
          auto conv = LiteralUtil::CreateR0<int64_t>(replica_group_size)
                          .Convert(element_type);
          if (!conv.ok() || !conv->IsEqualAt({}, replica_group_size)) {
            if (!ShapeUtil::ElementIsFloating(all_reduce->shape()) ||
                element_type == F32 || element_type == F64 ||
                static_cast<int64_t>(static_cast<float>(replica_group_size)) !=
                    replica_group_size) {
              continue;
            }
            mul_type = F32;
          }
        }
        Shape mul_shape =
            ShapeUtil::ChangeElementType(all_reduce->shape(), mul_type);
        // Create the multiplier:
        //   broadcast(convert_to_matching_type(s32 group size))
        auto multiplier =
            all_reduce->parent()->AddInstruction(HloInstruction::CreateConstant(
                LiteralUtil::CreateR0<int32_t>(replica_group_size)));
        if (mul_type != S32) {
          multiplier = all_reduce->parent()->AddInstruction(
              HloInstruction::CreateConvert(
                  ShapeUtil::ChangeElementType(multiplier->shape(), mul_type),
                  multiplier));
        }
        if (!all_reduce->shape().dimensions().empty()) {
          multiplier = all_reduce->parent()->AddInstruction(
              HloInstruction::CreateBroadcast(mul_shape, multiplier, {}));
        }
        HloInstruction* lhs = all_reduce->mutable_operand(0);
        if (mul_type != element_type) {
          lhs = all_reduce->parent()->AddInstruction(
              HloInstruction::CreateConvert(mul_shape, lhs));
        }
        replacement =
            all_reduce->parent()->AddInstruction(HloInstruction::CreateBinary(
                mul_shape, HloOpcode::kMultiply, lhs, multiplier));
        if (mul_type != element_type) {
          replacement = all_reduce->parent()->AddInstruction(
              HloInstruction::CreateConvert(all_reduce->shape(), replacement));
        }
        break;
      }
      case HloOpcode::kMultiply: {
        // With two identical inputs, a product reduction is a local square.
        // Leave larger groups unchanged to avoid reassociating multiplications.
        if (replica_group_size != 2) {
          continue;
        }
        HloInstruction* operand = all_reduce->mutable_operand(0);
        replacement =
            all_reduce->parent()->AddInstruction(HloInstruction::CreateBinary(
                all_reduce->shape(), HloOpcode::kMultiply, operand, operand));
        all_reduce->SetupDerivedInstruction(replacement);
        ABSL_RETURN_IF_ERROR(replacement->CopyAllControlDepsFrom(all_reduce));
        ABSL_RETURN_IF_ERROR(all_reduce->DropAllControlDeps());
        break;
      }
      case HloOpcode::kMinimum:
      case HloOpcode::kMaximum:
      case HloOpcode::kOr:
      case HloOpcode::kAnd:
        replacement = all_reduce->mutable_operand(0);
        break;
      default:
        continue;
    }
    VLOG(2) << "Replacing " << all_reduce->ToString() << " with "
            << replacement->ToString();
    ABSL_RETURN_IF_ERROR(all_reduce->ReplaceAllUsesWith(replacement));
    changed = true;
  }
  return changed;
}

}  // namespace xla
