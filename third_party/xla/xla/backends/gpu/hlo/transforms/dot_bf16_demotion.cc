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

#include "xla/backends/gpu/hlo/transforms/dot_bf16_demotion.h"

#include <deque>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/linked_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/dot_operand_converter.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/tensor_float_32_utils.h"

namespace xla::gpu {
namespace {

// Returns true if `instr` only moves the values of its single operand without
// changing them.
bool IsValuePreservingDataMovement(const HloInstruction* instr) {
  switch (instr->opcode()) {
    case HloOpcode::kBitcast:
    case HloOpcode::kBroadcast:
    case HloOpcode::kCopy:
    case HloOpcode::kReshape:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
      return instr->operand(0)->shape().element_type() ==
             instr->shape().element_type();
    default:
      return false;
  }
}

// Returns true if `instr` is a direct `convert<f32>(bf16)` with matching
// non-type shape (and no control dependencies), so its BF16 source can be
// reused directly without allocating any new buffer.
bool IsFreeBf16Bypass(const HloInstruction* instr) {
  return instr->opcode() == HloOpcode::kConvert &&
         !instr->HasControlDependencies() && instr->shape().IsArray() &&
         instr->shape().element_type() == F32 &&
         instr->operand(0)->shape().element_type() == BF16 &&
         ShapeUtil::Equal(instr->operand(0)->shape(),
                          ShapeUtil::ChangeElementType(instr->shape(), BF16));
}

bool IsBf16ExactLeaf(const HloInstruction* instr) {
  if (!instr->shape().IsArray() || instr->shape().element_type() != F32) {
    return false;
  }
  switch (instr->opcode()) {
    case HloOpcode::kConvert:
      return primitive_util::CastPreservesValues(
          instr->operand(0)->shape().element_type(), BF16);
    case HloOpcode::kReducePrecision: {
      const auto* rp = Cast<HloReducePrecisionInstruction>(instr);
      return rp->exponent_bits() <= primitive_util::ExponentWidth(BF16) &&
             rp->mantissa_bits() <= primitive_util::SignificandWidth(BF16) - 1;
    }
    default:
      return false;
  }
}

bool IsEligibleF32Dot(const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kDot || instr->operand_count() != 2) {
    return false;
  }
  const PrimitiveType out = instr->shape().element_type();
  const PrecisionConfig& pc = instr->precision_config();
  return (out == F32 || out == BF16) &&
         instr->operand(0)->shape().element_type() == F32 &&
         instr->operand(1)->shape().element_type() == F32 &&
         pc.algorithm() == PrecisionConfig::ALG_UNSET &&
         absl::c_all_of(pc.operand_precision(),
                        [](int p) { return p <= PrecisionConfig::HIGH; });
}

// Walks the unary data-movement chain from `operand` to its producing leaf.
// Returns true iff the leaf is BF16-exact, appending all non-free nodes on the
// chain (everything except a free `convert<f32>(bf16)` leaf) to
// `non_free_nodes`.
bool CollectNonFreeChain(HloInstruction* operand,
                         std::vector<HloInstruction*>& non_free_nodes) {
  std::vector<HloInstruction*> chain;
  HloInstruction* cur = operand;
  while (IsValuePreservingDataMovement(cur)) {
    chain.push_back(cur);
    cur = cur->mutable_operand(0);
  }
  if (!IsBf16ExactLeaf(cur)) {
    return false;
  }
  if (!IsFreeBf16Bypass(cur)) {
    chain.push_back(cur);
  }
  non_free_nodes.insert(non_free_nodes.end(), chain.begin(), chain.end());
  return true;
}

HloInstruction* DemoteOperandToBf16(
    HloInstruction* operand,
    absl::flat_hash_map<HloInstruction*, HloInstruction*>& cache) {
  std::vector<HloInstruction*> chain;
  HloInstruction* cur = operand;
  while (!cache.contains(cur) && IsValuePreservingDataMovement(cur)) {
    chain.push_back(cur);
    cur = cur->mutable_operand(0);
  }
  HloInstruction* demoted = nullptr;
  if (auto it = cache.find(cur); it != cache.end()) {
    demoted = it->second;
  } else {
    const Shape bf16_shape = ShapeUtil::ChangeElementType(cur->shape(), BF16);
    if (IsFreeBf16Bypass(cur)) {
      demoted = cur->mutable_operand(0);
    } else {
      HloInstruction* source =
          cur->opcode() == HloOpcode::kConvert ? cur->mutable_operand(0) : cur;
      demoted = cur->AddInstruction(
          HloInstruction::CreateConvert(bf16_shape, source));
    }
    cache[cur] = demoted;
  }
  for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
    HloInstruction* instr = *it;
    demoted = instr->AddInstruction(instr->CloneWithNewOperands(
        ShapeUtil::ChangeElementType(instr->shape(), BF16), {demoted}));
    cache[instr] = demoted;
  }
  return demoted;
}

absl::StatusOr<bool> RunOnComputation(HloComputation* comp) {
  absl::linked_hash_set<HloInstruction*> candidate_dots;
  absl::flat_hash_map<HloInstruction*, std::vector<HloInstruction*>> dot_nodes;
  absl::flat_hash_map<HloInstruction*, std::vector<HloInstruction*>>
      node_to_dots;
  absl::linked_hash_set<HloInstruction*> active_nodes;

  for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
    if (!IsEligibleF32Dot(instr)) {
      continue;
    }
    std::vector<HloInstruction*> nodes;
    if (!CollectNonFreeChain(instr->mutable_operand(0), nodes) ||
        !CollectNonFreeChain(instr->mutable_operand(1), nodes)) {
      continue;
    }
    candidate_dots.insert(instr);
    for (HloInstruction* node : nodes) {
      active_nodes.insert(node);
      node_to_dots[node].push_back(instr);
    }
    dot_nodes.emplace(instr, std::move(nodes));
  }
  if (candidate_dots.empty()) {
    return false;
  }

  // Prune any dot whose non-free chain is also kept alive in F32 (by root,
  // control dependencies, a non-candidate consumer, or a pruned candidate dot).
  absl::flat_hash_set<HloInstruction*> blocked;
  std::deque<HloInstruction*> queue;
  auto mark_blocked = [&](HloInstruction* node) {
    if (blocked.insert(node).second) {
      queue.push_back(node);
    }
  };
  for (HloInstruction* node : active_nodes) {
    if (node->IsRoot() || node->HasControlDependencies() ||
        absl::c_any_of(node->users(), [&](HloInstruction* user) {
          return !candidate_dots.contains(user) && !active_nodes.contains(user);
        })) {
      mark_blocked(node);
    }
  }
  while (!queue.empty()) {
    HloInstruction* node = queue.front();
    queue.pop_front();
    for (HloInstruction* dot : node_to_dots[node]) {
      if (candidate_dots.erase(dot) != 0) {
        for (HloInstruction* dep : dot_nodes[dot]) {
          mark_blocked(dep);
        }
      }
    }
  }
  if (candidate_dots.empty()) {
    return false;
  }

  absl::flat_hash_map<HloInstruction*, HloInstruction*> demoted_cache;
  for (HloInstruction* dot : candidate_dots) {
    for (int i : {0, 1}) {
      HloInstruction* demoted =
          DemoteOperandToBf16(dot->mutable_operand(i), demoted_cache);
      ABSL_RETURN_IF_ERROR(dot->ReplaceOperandWithDifferentShape(i, demoted));
    }
  }

  // Clean up newly-dead F32 chain instructions in reverse post-order so
  // consumers are removed before producers.
  std::vector<HloInstruction*> post_order = comp->MakeInstructionPostOrder();
  for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
    HloInstruction* instr = *it;
    if (demoted_cache.contains(instr) && instr->IsDead() &&
        comp->IsSafelyRemovable(instr)) {
      ABSL_RETURN_IF_ERROR(comp->RemoveInstruction(instr));
    }
  }
  return true;
}

}  // namespace

absl::StatusOr<bool> DotBf16Demotion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  if (!DotOperandConverter::SupportsBf16Dot(gpu_version_) ||
      !tsl::tensor_float_32_execution_enabled()) {
    return false;
  }
  bool changed = false;
  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    ABSL_ASSIGN_OR_RETURN(bool comp_changed, RunOnComputation(comp));
    changed |= comp_changed;
  }
  return changed;
}

}  // namespace xla::gpu
