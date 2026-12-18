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

#include "xla/backends/gpu/hlo/transforms/collectives/collective_to_peer_ops_rewriter.h"

#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/codegen/triton/collective_emitter.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/core/collective_types.pb.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/codegen/xtile/peer_ops.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/replica_group.h"
#include "xla/layout_util.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

// Puts the GPU dim right outside split_dim, so the exchanged bytes already
// match out_shape's layout.
// Example: layout {1,0}, split_dim 1 -> {2,0,1}, stored as [dim1][gpu][dim2].
std::vector<int64_t> ExpandLayoutForPeerDim0(
    absl::Span<const int64_t> minor_to_major, int64_t split_dim) {
  std::vector<int64_t> out;
  out.reserve(minor_to_major.size() + 1);
  for (int64_t d : minor_to_major) {
    out.push_back(d + 1);
    if (d == split_dim) {
      out.push_back(0);
    }
  }
  return out;
}

// TODO(b/579307586): Support all-gathers with control dependencies.
// - Not supported yet.
// - Needed once this rewrite runs before fusion.
bool HasControlDeps(const HloInstruction& inst) {
  return inst.HasControlDependencies() ||
         absl::c_any_of(inst.users(), [](const HloInstruction* u) {
           return u->HasControlDependencies();
         });
}

absl::Status ValidateOneShotAllGather(const HloAllGatherInstruction& ag) {
  if (HasControlDeps(ag)) {
    return absl::UnimplementedError(absl::StrCat(
        "Peer-op rewrite does not support control dependencies yet: ",
        ag.name()));
  }
  // TODO(b/579307586): Support all-gathers without a layout (before layout
  // assignment).
  // - The exchange layout comes from the output layout, so the final bitcast
  //   moves no data.
  if (!LayoutUtil::HasLayout(ag.shape())) {
    return absl::UnimplementedError(
        absl::StrCat("Peer-op rewrite requires output layout: ", ag.name()));
  }
  if (IsTritonTwoShotAllGather(ag)) {
    return absl::UnimplementedError(absl::StrCat(
        "Two-shot all-gather peer-op rewrite is not implemented: ", ag.name()));
  }
  if (!ag.device_list()) {
    return absl::InvalidArgumentError(
        absl::StrCat("All-gather is missing replica groups: ", ag.name()));
  }
  return absl::OkStatus();
}

// Builds the exchange shape: GPU dim first, laid out right outside gather_dim.
// Example: f32[8,16] gathered on dim 1 over 2 GPUs -> f32[2,8,16]{2,0,1}.
Shape MakePeerShape(const Shape& operand_shape, const Shape& out_shape,
                    int64_t world_size, int64_t gather_dim) {
  std::vector<int64_t> peer_dims{world_size};
  peer_dims.insert(peer_dims.end(), operand_shape.dimensions().begin(),
                   operand_shape.dimensions().end());
  return ShapeUtil::MakeShapeWithDenseLayout(
      operand_shape.element_type(), peer_dims,
      ExpandLayoutForPeerDim0(out_shape.layout().minor_to_major(), gather_dim));
}

// Emits one operand of the all-gather as broadcast -> @all_to_all -> bitcast.
// Example (f32[8,16] gathered on dim 1, 2 GPUs):
//   broadcast   -> f32[2,8,16]{2,0,1}
//   @all_to_all -> f32[2,8,16]{2,0,1}  (row p goes to GPU p)
//   bitcast     -> f32[8,32]{1,0}
absl::StatusOr<HloInstruction*> EmitAsAllToAll(
    HloInstruction* operand, const Shape& out_shape, int64_t world_size,
    int64_t gather_dim, const xtile::AllToAllConfig& groups,
    const OpMetadata& metadata) {
  HloComputation* comp = operand->parent();
  const Shape peer_shape =
      MakePeerShape(operand->shape(), out_shape, world_size, gather_dim);
  std::vector<int64_t> bcast_dims(out_shape.dimensions().size());
  std::iota(bcast_dims.begin(), bcast_dims.end(), 1);
  HloInstruction* bcast = comp->AddInstruction(
      HloInstruction::CreateBroadcast(peer_shape, operand, bcast_dims));
  HloInstruction* a2a = comp->AddInstruction(HloInstruction::CreateCustomCall(
      peer_shape, {bcast}, xtile::kXTileAllToAllCustomCallTarget));
  ABSL_RETURN_IF_ERROR(a2a->set_backend_config(groups));
  HloInstruction* bitcast =
      comp->AddInstruction(HloInstruction::CreateBitcast(out_shape, a2a));
  for (HloInstruction* instr : {bcast, a2a, bitcast}) {
    instr->set_metadata(metadata);
  }
  return bitcast;
}

absl::Status ReplaceAllGather(HloAllGatherInstruction* ag,
                              absl::Span<HloInstruction* const> results) {
  HloComputation* comp = ag->parent();
  if (!ag->shape().IsTuple()) {
    return comp->ReplaceInstruction(ag, results.front());
  }
  // Point get-tuple-element users straight at the bitcasts.
  // - Build a tuple only if ag is the root or has other users.
  bool needs_tuple = ag == comp->root_instruction();
  std::vector<HloInstruction*> gtes;
  for (HloInstruction* user : ag->users()) {
    if (user->opcode() == HloOpcode::kGetTupleElement) {
      gtes.push_back(user);
    } else {
      needs_tuple = true;
    }
  }
  for (HloInstruction* gte : gtes) {
    HloInstruction* result = results[gte->tuple_index()];
    ABSL_RETURN_IF_ERROR(gte->ReplaceAllUsesWith(result));
    ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(gte));
  }
  if (needs_tuple) {
    return comp->ReplaceInstruction(
        ag, comp->AddInstruction(HloInstruction::CreateTuple(results)));
  }
  return comp->RemoveInstruction(ag);
}

// Returns the all-gather to rewrite in fusion, or null if the fusion should be
// skipped.
absl::StatusOr<HloAllGatherInstruction*> FindAllGatherToRewrite(
    HloFusionInstruction* fusion) {
  ABSL_ASSIGN_OR_RETURN(const bool already_peer_ops, IsPeerOpsFusion(*fusion));
  if (already_peer_ops) {
    return nullptr;
  }
  HloInstruction* hero =
      GetMutableCollectiveHero(fusion->fused_instructions_computation());
  if (hero == nullptr || hero->opcode() != HloOpcode::kAllGather) {
    return nullptr;
  }
  auto* ag = Cast<HloAllGatherInstruction>(hero);
  if (IsTritonTwoShotAllGather(*ag) || HasControlDeps(*ag) ||
      !LayoutUtil::HasLayout(ag->shape())) {
    return nullptr;
  }
  return ag;
}

// Converts ag's groups to flattened device IDs in an AllToAllConfig.
// Example: replica_count=2, num_partitions=2, {{0,1}}
// cross-replica-and-partition -> {{0,1,2,3}} FLATTENED_ID.
absl::StatusOr<xtile::AllToAllConfig> MakeAllToAllConfig(
    const HloAllGatherInstruction& ag) {
  ABSL_ASSIGN_OR_RETURN(const CollectiveOpGroupMode group_mode,
                   GetCollectiveOpGroupMode(&ag));
  const HloModuleConfig& module_config = ag.GetModule()->config();
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<CollectiveDeviceListBase> flattened,
      GetParticipatingFlattenedIdGroups(*ag.device_list(), group_mode,
                                        module_config.replica_count(),
                                        module_config.num_partitions()));
  xtile::AllToAllConfig groups;
  const std::vector<ReplicaGroup>& flattened_groups =
      flattened->replica_groups();
  groups.mutable_device_list()->mutable_replica_groups()->Assign(
      flattened_groups.begin(), flattened_groups.end());
  groups.set_group_mode(COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID);
  return groups;
}

// Rewrites fusion into peer ops if it holds a one-shot all-gather.
// - Returns true if it rewrote it, false if it skipped it.
absl::StatusOr<bool> RewriteCollectiveFusion(
    HloFusionInstruction* fusion, const GpuTopology& gpu_topology,
    const DeviceAssignment* device_assignment) {
  ABSL_ASSIGN_OR_RETURN(HloAllGatherInstruction * ag,
                   FindAllGatherToRewrite(fusion));
  if (ag == nullptr) {
    return false;
  }
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_cfg,
                   fusion->backend_config<GpuBackendConfig>());
  TF_RET_CHECK(gpu_cfg.fusion_backend_config().has_block_level_fusion_config());
  ABSL_ASSIGN_OR_RETURN(
      const SymmetricMemoryType sym_type,
      GetSymmetricMemoryType(gpu_topology, *fusion, device_assignment));
  ABSL_ASSIGN_OR_RETURN(const xtile::AllToAllConfig groups, MakeAllToAllConfig(*ag));
  ABSL_RETURN_IF_ERROR(RewriteOneShotAllGather(ag, groups));
  gpu_cfg.mutable_fusion_backend_config()
      ->mutable_collective_peer_ops_config()
      ->set_symmetric_memory_type(
          static_cast<SymmetricMemoryTypeProto>(sym_type));
  ABSL_RETURN_IF_ERROR(fusion->set_backend_config(gpu_cfg));
  return true;
}

}  // namespace

absl::Status RewriteOneShotAllGather(HloAllGatherInstruction* ag,
                                     const xtile::AllToAllConfig& groups) {
  ABSL_RETURN_IF_ERROR(ValidateOneShotAllGather(*ag));
  if (groups.device_list().replica_groups().empty()) {
    return absl::InvalidArgumentError(
        absl::StrCat("AllToAllConfig is missing replica groups: ", ag->name()));
  }
  const int64_t gather_dim = ag->all_gather_dimension();
  // Example: groups {{0,1,2,3},{4,5,6,7}} -> 4 GPUs per subgroup.
  const int64_t world_size =
      groups.device_list().replica_groups(0).replica_ids_size();
  std::vector<HloInstruction*> loads;
  loads.reserve(ag->operand_count());
  for (int64_t i = 0; i < ag->operand_count(); ++i) {
    const Shape& out_shape =
        ag->shape().IsTuple() ? ag->shape().tuple_shapes(i) : ag->shape();
    ABSL_ASSIGN_OR_RETURN(
        HloInstruction * load,
        EmitAsAllToAll(ag->mutable_operand(i), out_shape, world_size,
                       gather_dim, groups, ag->metadata()));
    loads.push_back(load);
  }
  return ReplaceAllGather(ag, loads);
}

absl::StatusOr<bool> CollectiveToPeerOpsRewriter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  const DeviceAssignment* device_assignment =
      module->config().has_static_device_assignment()
          ? &module->config().static_device_assignment()
          : nullptr;
  bool changed = false;
  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* instr : comp->instructions()) {
      if (instr->opcode() != HloOpcode::kFusion ||
          !IsCollectiveFusion(*instr)) {
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(
          bool fusion_changed,
          RewriteCollectiveFusion(Cast<HloFusionInstruction>(instr),
                                  gpu_topology_, device_assignment));
      changed |= fusion_changed;
    }
  }
  return changed;
}

}  // namespace xla::gpu
