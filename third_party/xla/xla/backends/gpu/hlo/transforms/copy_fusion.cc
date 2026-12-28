/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/copy_fusion.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <queue>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/analysis/gpu_fusible.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/analysis/reduction_utils.h"
#include "xla/codegen/ir_emission_utils.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/stream_executor/device_description.h"

namespace xla {
namespace gpu {
namespace {

struct FusionRewrite {
  HloInstruction* fusion = nullptr;
  std::vector<HloInstruction*> copies;
};

struct FusionOutput {
  HloFusionInstruction* fusion = nullptr;
  std::optional<int64_t> output_idx;
};

struct ResolvedCopy {
  HloInstruction* copy = nullptr;
  HloInstruction* bitcast = nullptr;
  HloInstruction* source = nullptr;
};

bool OnlyElementwiseOpsReachableFromParams(
    const HloComputation* fused_computation) {
  std::queue<const HloInstruction*> q;
  absl::flat_hash_set<const HloInstruction*> visited;
  for (const HloInstruction* param :
       fused_computation->parameter_instructions()) {
    q.push(param);
    visited.insert(param);
  }
  while (!q.empty()) {
    const HloInstruction* hlo = q.front();
    q.pop();
    for (const HloInstruction* user : hlo->users()) {
      if ((!user->IsElementwiseOnOperand(user->operand_index(hlo)) ||
           HloPredicateIsOp<HloOpcode::kCopy>(user)) &&
          !(HloPredicateIsOp<HloOpcode::kBitcast>(user) &&
            hlo_instruction_utils::KeepsBitwidth(*user)) &&
          HloPredicateIsNotOp<HloOpcode::kTuple>(user)) {
        return false;
      }
      if (visited.insert(user).second) {
        q.push(user);
      }
    }
  }
  return true;
}

bool IsEligibleFusion(const HloFusionInstruction& fusion,
                      const se::DeviceDescription& device_description) {
  // Widening the fusion into a larger tuple would change the computation's
  // root shape.
  if (fusion.IsRoot()) {
    return false;
  }
  // Adding tuple outputs (or wrapping a non-tuple root in a tuple) would
  // invalidate output-to-operand aliasing shape indices.
  if (!fusion.output_to_operand_aliasing().empty()) {
    return false;
  }
  if (fusion.shape().IsTuple()) {
    // Widening a tuple output requires a kTuple root we can append to.
    if (!fusion.IsMultiOutputFusion()) {
      return false;
    }
    // Any non-GTE user (e.g. a tuple or copy of the whole fusion) expects the
    // original tuple arity.
    if (!absl::c_all_of(fusion.users(),
                        HloPredicateIsOp<HloOpcode::kGetTupleElement>)) {
      return false;
    }
  }
  if (IsGpuFusionKind(fusion, kThreadBlockSpecializedFusionKind)) {
    return true;
  }
  if (fusion.IsCustomFusion()) {
    return false;
  }
  HloComputation* fused_computation = fusion.fused_instructions_computation();
  if (!OnlyElementwiseOpsReachableFromParams(fused_computation)) {
    return false;
  }
  const HloInstruction* root = fused_computation->root_instruction();
  if (IsReductionFromOrToContiguousDimensions(*root, device_description) ||
      HloPredicateIsOp<HloOpcode::kScatter>(root) ||
      (fusion.IsMultiOutputFusion() &&
       absl::c_all_of(root->operands(), HloPredicateIsOp<HloOpcode::kSlice>))) {
    return false;
  }
  auto fusion_adaptor = HloFusionAdaptor::ForComputation(fused_computation);
  auto dynamic_update_slices =
      GetOutputDefiningDynamicUpdateSlices(fusion_adaptor->GetRoots());
  // Skip dynamic update slice fusions which might be emitted in-place.
  if (!dynamic_update_slices.empty() &&
      (HloPredicateIsNotOp<HloOpcode::kTuple>(root) ||
       dynamic_update_slices.size() == root->shape().tuple_shapes().size())) {
    return false;
  }
  return true;
}

bool IsEligibleBitcast(const HloInstruction& instr) {
  return HloPredicateIsOp<HloOpcode::kBitcast>(&instr) &&
         !instr.HasControlDependencies() && !instr.IsRoot() &&
         hlo_instruction_utils::KeepsBitwidth(instr);
}

int64_t FusionOutputCount(const HloInstruction& fusion) {
  return fusion.IsMultiOutputFusion()
             ? fusion.fused_expression_root()->operand_count()
             : int64_t{1};
}

bool ExceedsMaxOutputs(const HloInstruction& fusion, int64_t added_outputs) {
  const int64_t total_outputs = FusionOutputCount(fusion) + added_outputs;
  if (total_outputs > MaxOperandsAndOutputsPerFusion()) {
    VLOG(1) << "Skipping fusion " << fusion.name()
            << " as it would exceed MaxOperandsAndOutputsPerFusion(): "
            << total_outputs << " > " << MaxOperandsAndOutputsPerFusion();
    return true;
  }
  return false;
}

HloInstruction::InstructionVector CollectRootElements(HloInstruction* fusion) {
  HloInstruction* root = fusion->fused_expression_root();
  if (fusion->IsMultiOutputFusion()) {
    return HloInstruction::InstructionVector(root->operands().begin(),
                                             root->operands().end());
  }
  return {root};
}

absl::Status ReplaceFusionRootWithTuple(
    HloInstruction* fusion, absl::Span<HloInstruction* const> tuple_elements) {
  HloComputation* fused_comp = fusion->fused_instructions_computation();
  HloInstruction* old_root = fused_comp->root_instruction();
  HloInstruction* new_root =
      fused_comp->AddInstruction(HloInstruction::CreateTuple(tuple_elements));
  fused_comp->set_root_instruction(new_root, /*accept_different_shape=*/true);
  // Creates a new original value for the fusion instruction and the new root
  // of the fused computation.
  if (fusion->original_value() != nullptr) {
    std::shared_ptr<OriginalValue> new_ov =
        OriginalValue::CreateFromInstruction(new_root);
    new_root->set_original_value(new_ov);
    fusion->set_original_value(new_ov);
  }
  *fusion->mutable_shape() = new_root->shape();
  for (HloInstruction* caller :
       fused_comp->caller_instructions(HloOpcode::kFusion)) {
    if (caller->has_sharding()) {
      caller->clear_sharding();
    }
  }
  if (HloPredicateIsOp<HloOpcode::kTuple>(old_root)) {
    ABSL_RETURN_IF_ERROR(fused_comp->RemoveInstruction(old_root));
  }
  return absl::OkStatus();
}

HloInstruction* AddGetTupleElement(HloInstruction* fusion, int64_t index) {
  HloInstruction* gte = fusion->parent()->AddInstruction(
      HloInstruction::CreateGetTupleElement(fusion, index));
  if (fusion->original_value() != nullptr) {
    gte->set_original_value(OriginalValue::CreateFromInstruction(gte));
  }
  return gte;
}

// Given an instruction producing a non-tuple fusion output (either a
// single-output fusion directly, or a `get-tuple-element` of a multi-output
// fusion), returns `{fusion, output_idx}`.
std::optional<FusionOutput> UnwrapFusionOutput(HloInstruction* instr) {
  if (instr->shape().IsTuple()) {
    return std::nullopt;
  }
  if (auto* fusion = DynCast<HloFusionInstruction>(instr)) {
    return FusionOutput{fusion, std::nullopt};
  }
  if (HloPredicateIsOp<HloOpcode::kGetTupleElement>(instr) &&
      !instr->HasControlDependencies()) {
    if (auto* fusion = DynCast<HloFusionInstruction>(instr->mutable_operand(0));
        fusion != nullptr && fusion->IsMultiOutputFusion()) {
      return FusionOutput{fusion, instr->tuple_index()};
    }
  }
  return std::nullopt;
}

HloInstruction* GetFusionOutputRoot(const FusionOutput& output) {
  HloInstruction* root = output.fusion->fused_expression_root();
  return output.output_idx.has_value()
             ? root->mutable_operand(*output.output_idx)
             : root;
}

bool IsEligibleFusionCached(const HloFusionInstruction& fusion,
                            const se::DeviceDescription& device_description,
                            absl::flat_hash_map<const HloFusionInstruction*,
                                                bool>& fusion_eligibility) {
  auto [it, inserted] = fusion_eligibility.try_emplace(&fusion, false);
  if (inserted) {
    it->second = IsEligibleFusion(fusion, device_description);
  }
  return it->second;
}

// Resolves through any nested `__thread_block_specialized` wrapper fusions to
// find the leaf fusion and output index that produces `output`. For non-TBS
// fusions, returns `output` unchanged.
std::optional<FusionOutput> ResolveTargetFusionOutput(
    FusionOutput output, const se::DeviceDescription& device_description,
    absl::flat_hash_map<const HloFusionInstruction*, bool>&
        fusion_eligibility) {
  while (IsGpuFusionKind(*output.fusion, kThreadBlockSpecializedFusionKind)) {
    if (!IsEligibleFusionCached(*output.fusion, device_description,
                                fusion_eligibility)) {
      return std::nullopt;
    }
    std::optional<FusionOutput> nested =
        UnwrapFusionOutput(GetFusionOutputRoot(output));
    if (!nested.has_value()) {
      return std::nullopt;
    }
    output = *nested;
  }
  return output;
}

bool CanFuseCopy(const FusionOutput& target, const HloInstruction& instr,
                 const se::DeviceDescription& device_description,
                 absl::flat_hash_map<const HloFusionInstruction*, bool>&
                     fusion_eligibility) {
  if (HloPredicateIsNotOp<HloOpcode::kCopy>(&instr) ||
      instr.shape() != instr.operand(0)->shape() || instr.shape().IsTuple() ||
      instr.HasControlDependencies()) {
    return false;
  }
  if (!IsEligibleFusionCached(*target.fusion, device_description,
                              fusion_eligibility)) {
    return false;
  }
  if (target.output_idx.has_value() &&
      IsReductionFromOrToContiguousDimensions(*GetFusionOutputRoot(target),
                                              device_description)) {
    return false;
  }
  return FusionFitsInBudget(*target.fusion, instr, device_description)
      .IsAllowed();
}

ResolvedCopy ResolveCopy(HloInstruction* copy) {
  HloInstruction* op = copy->mutable_operand(0);
  HloInstruction* bitcast = nullptr;
  if (HloPredicateIsOp<HloOpcode::kBitcast>(op)) {
    bitcast = op;
    op = op->mutable_operand(0);
  }
  std::optional<FusionOutput> output = UnwrapFusionOutput(op);
  CHECK(output.has_value());
  return {copy, bitcast, GetFusionOutputRoot(*output)};
}

absl::Status FoldCopiesIntoFusion(HloInstruction* fusion,
                                  absl::Span<const ResolvedCopy> copies) {
  const bool was_mof = fusion->IsMultiOutputFusion();
  std::vector<HloInstruction*> old_users;
  if (!was_mof) {
    old_users.assign(fusion->users().begin(), fusion->users().end());
  }

  HloInstruction::InstructionVector new_outputs;
  if (IsGpuFusionKind(*fusion, kThreadBlockSpecializedFusionKind)) {
    // Recurse down the nested-fusion / GTE chain and bubble new flat GTE
    // outputs back up in the original `copies` order.
    std::vector<HloFusionInstruction*> children_order;
    absl::flat_hash_map<HloFusionInstruction*,
                        std::vector<std::pair<size_t, ResolvedCopy>>>
        copies_by_child;
    for (size_t i = 0; i < copies.size(); ++i) {
      std::optional<FusionOutput> child_output =
          UnwrapFusionOutput(copies[i].source);
      CHECK(child_output.has_value());
      auto [it, inserted] = copies_by_child.try_emplace(child_output->fusion);
      if (inserted) {
        children_order.push_back(child_output->fusion);
      }
      it->second.push_back(
          {i, ResolvedCopy{copies[i].copy, copies[i].bitcast,
                           GetFusionOutputRoot(*child_output)}});
    }
    new_outputs.resize(copies.size());
    for (HloFusionInstruction* child : children_order) {
      const auto& entries = copies_by_child.at(child);
      std::vector<ResolvedCopy> child_copies;
      child_copies.reserve(entries.size());
      for (const auto& [orig_idx, resolved] : entries) {
        child_copies.push_back(resolved);
      }
      const int64_t old_child_outputs = FusionOutputCount(*child);
      ABSL_RETURN_IF_ERROR(FoldCopiesIntoFusion(child, child_copies));
      for (size_t k = 0; k < entries.size(); ++k) {
        new_outputs[entries[k].first] = AddGetTupleElement(
            child, old_child_outputs + static_cast<int64_t>(k));
      }
    }
  } else {
    HloComputation* fused_comp = fusion->fused_instructions_computation();
    new_outputs.reserve(copies.size());
    for (const ResolvedCopy& cand : copies) {
      HloInstruction* fused_copy = fused_comp->AddInstruction(
          cand.copy->CloneWithNewOperands(cand.source->shape(), {cand.source}));
      if (cand.bitcast != nullptr) {
        // `cand.copy` may have a sharding sized for `cand.bitcast->shape()`,
        // which can be incompatible with `cand.source->shape()`.
        fused_copy->clear_sharding();
      }
      new_outputs.push_back(fused_copy);
    }
  }

  HloInstruction::InstructionVector tuple_elements =
      CollectRootElements(fusion);
  tuple_elements.insert(tuple_elements.end(), new_outputs.begin(),
                        new_outputs.end());
  ABSL_RETURN_IF_ERROR(ReplaceFusionRootWithTuple(fusion, tuple_elements));
  if (!was_mof && !old_users.empty()) {
    ABSL_RETURN_IF_ERROR(fusion->ReplaceAllUsesWithDifferentShape(
        old_users, AddGetTupleElement(fusion, 0)));
  }
  return absl::OkStatus();
}

absl::Status ReplaceCopiesWithFusionOutputs(
    HloInstruction* fusion, int64_t first_output_idx,
    absl::Span<const ResolvedCopy> copies) {
  HloComputation* parent = fusion->parent();
  for (size_t i = 0; i < copies.size(); ++i) {
    const ResolvedCopy& cand = copies[i];
    HloInstruction* replacement =
        parent->AddInstruction(HloInstruction::CreateGetTupleElement(
            fusion, first_output_idx + static_cast<int64_t>(i)));
    if (cand.bitcast != nullptr) {
      replacement = parent->AddInstruction(
          HloInstruction::CreateBitcast(cand.bitcast->shape(), replacement));
    }
    ABSL_RETURN_IF_ERROR(parent->ReplaceInstruction(cand.copy, replacement));
  }
  return absl::OkStatus();
}

std::vector<FusionRewrite> CollectCopyFusions(
    HloComputation* computation,
    const se::DeviceDescription& device_description) {
  std::vector<FusionRewrite> rewrites;
  for (HloInstruction* instr : computation->MakeInstructionPostOrder()) {
    if (HloPredicateIsNotOp<HloOpcode::kFusion>(instr)) {
      continue;
    }
    auto* hlo = Cast<HloFusionInstruction>(instr);

    std::vector<HloFusionInstruction*> target_fusions_order;
    absl::flat_hash_map<HloFusionInstruction*, std::vector<HloInstruction*>>
        candidates_by_target;
    absl::flat_hash_map<const HloFusionInstruction*, bool> fusion_eligibility;

    auto collect_from_users = [&](std::optional<int64_t> output_idx,
                                  absl::Span<HloInstruction* const> users) {
      std::optional<FusionOutput> target = ResolveTargetFusionOutput(
          {hlo, output_idx}, device_description, fusion_eligibility);
      if (!target.has_value()) {
        return;
      }
      auto try_add_copy = [&](HloInstruction* maybe_copy) {
        if (CanFuseCopy(*target, *maybe_copy, device_description,
                        fusion_eligibility)) {
          auto [it, inserted] =
              candidates_by_target.try_emplace(target->fusion);
          if (inserted) {
            target_fusions_order.push_back(target->fusion);
          }
          it->second.push_back(maybe_copy);
        }
      };
      for (HloInstruction* user : users) {
        if (IsEligibleBitcast(*user)) {
          for (HloInstruction* bc_user : user->users()) {
            try_add_copy(bc_user);
          }
        } else {
          try_add_copy(user);
        }
      }
    };

    if (hlo->shape().IsTuple()) {
      for (HloInstruction* user : hlo->users()) {
        if (HloPredicateIsNotOp<HloOpcode::kGetTupleElement>(user) ||
            user->HasControlDependencies()) {
          continue;
        }
        collect_from_users(user->tuple_index(), user->users());
      }
    } else {
      collect_from_users(std::nullopt, hlo->users());
    }

    std::vector<HloInstruction*> copies;
    for (HloFusionInstruction* target : target_fusions_order) {
      std::vector<HloInstruction*>& target_copies =
          candidates_by_target.at(target);
      if (ExceedsMaxOutputs(*target, target_copies.size())) {
        continue;
      }
      copies.insert(copies.end(), target_copies.begin(), target_copies.end());
    }
    if (!copies.empty()) {
      rewrites.push_back(FusionRewrite{hlo, std::move(copies)});
    }
  }
  return rewrites;
}

absl::Status ApplyFusionRewrite(const FusionRewrite& rewrite) {
  HloInstruction* hlo = rewrite.fusion;
  const int64_t old_outputs = FusionOutputCount(*hlo);

  std::vector<ResolvedCopy> resolved;
  resolved.reserve(rewrite.copies.size());
  for (HloInstruction* copy : rewrite.copies) {
    resolved.push_back(ResolveCopy(copy));
  }

  ABSL_RETURN_IF_ERROR(FoldCopiesIntoFusion(hlo, resolved));
  return ReplaceCopiesWithFusionOutputs(hlo, old_outputs, resolved);
}

absl::Status ApplyCopyFusions(absl::Span<const FusionRewrite> rewrites) {
  for (const FusionRewrite& rewrite : rewrites) {
    ABSL_RETURN_IF_ERROR(ApplyFusionRewrite(rewrite));
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<bool> CopyFusion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // Only for the entry computation we can be sure that the copies do not share
  // a buffer with a parameter of the fusion that it will be fused with. For
  // example while loop computations have tuple parameters that need to share
  // the buffers with the output tuples, and copies inserted by the
  // CopyInsertion pass will share a buffer with the tuple output (and thus
  // with the tuple input as well).
  std::vector<FusionRewrite> rewrites =
      CollectCopyFusions(module->entry_computation(), device_description_);
  if (rewrites.empty()) {
    return false;
  }

  ABSL_RETURN_IF_ERROR(ApplyCopyFusions(rewrites));
  return true;
}

}  // namespace gpu
}  // namespace xla
