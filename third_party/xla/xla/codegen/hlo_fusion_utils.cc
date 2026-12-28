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

#include "xla/codegen/hlo_fusion_utils.h"

#include <cstdint>
#include <optional>
#include <queue>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/codegen/hlo_fusion_spec.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla {
namespace {

constexpr int kDusUpdateIndex = 1;

template <typename T>
absl::InlinedVector<const HloInstruction*, 4> GetStartIndices(T instr) {
  absl::InlinedVector<const HloInstruction*, 4> result;
  for (int i = instr->first_index_operand_number(); i < instr->operand_count();
       ++i) {
    result.push_back(instr->operand(i));
  }
  return result;
}

}  // namespace

bool IsIntermediate(const HloInstruction* instr, int allowed_operand_count) {
  // Number of operands should be in range [1, allowed_operand_count].
  if (instr->operand_count() == 0 ||
      instr->operand_count() > allowed_operand_count) {
    return false;
  }

  if (instr->IsElementwise()) {
    // All elementwise ops are considered intermediate, except for copies that
    // modify the layout. Copies that do not modify the layout are used in
    // CopyFusion.
    if (instr->opcode() == HloOpcode::kCopy) {
      return instr->shape() == instr->operand(0)->shape();
    }
    return true;
  }

  // `instr` is a bitcast or a bitcast like operation.
  switch (instr->opcode()) {
    case HloOpcode::kBitcast:
      return true;
    case HloOpcode::kReshape:
      return ShapeUtil::ReshapeIsBitcast(instr->operand(0)->shape(),
                                         instr->shape());
    case HloOpcode::kTranspose:
      return ShapeUtil::TransposeIsBitcast(instr->operand(0)->shape(),
                                           instr->shape(), instr->dimensions());
    default:
      return false;
  }
}

bool IsNonTrivialHeroUser(const HloInstructionAdaptor& node) {
  return node.instruction().opcode() != HloOpcode::kTuple &&
         node.instruction().opcode() != HloOpcode::kParameter &&
         !IsIntermediate(&node.instruction(), /*allowed_operand_count=*/3);
}

std::optional<HloInstructionAdaptor> FindHero(
    const HloInstructionAdaptor& root,
    absl::AnyInvocable<bool(const HloInstruction&)> predicate) {
  std::optional<HloInstructionAdaptor> hero = std::nullopt;
  auto visitor = [&](HloInstructionAdaptor node) {
    if (predicate(node.instruction())) {
      if (hero.has_value()) {  // Bail out if multiple potential heroes exist.
        hero = std::nullopt;
        return TraversalResult::kInterrupt;
      }
      hero = node;
      return TraversalResult::kSkip;
    }

    if (!IsIntermediate(&node.instruction(), /*allowed_operand_count=*/3)) {
      return TraversalResult::kSkip;
    }
    return TraversalResult::kAdvance;
  };
  HloBfsConsumersFirstTraversal({root}, root.parent(), visitor);
  if (!hero.has_value()) {
    return std::nullopt;
  }

  // Make sure that no non elementwise op is reachable from the hero.
  if (HloBfsAnyOf(hero->GetUsers(), hero->parent(), IsNonTrivialHeroUser,
                  /*visit_operands=*/false)) {
    return std::nullopt;
  }

  return hero;
}

bool IsDynamicUpdateSliceFusion(const HloFusionSpec& fusion_spec) {
  return absl::c_all_of(
      fusion_spec.fusion_roots(), [](const HloInstructionAdaptor& root) {
        return root.opcode() == HloOpcode::kDynamicUpdateSlice ||
               (root.opcode() == HloOpcode::kBitcast &&
                root.GetOperand(0).opcode() == HloOpcode::kDynamicUpdateSlice);
      });
}

std::vector<HloInstructionAdaptor> GetOutputDefiningDynamicUpdateSlices(
    absl::Span<HloInstructionAdaptor const> roots) {
  std::vector<HloInstructionAdaptor> dus_ops;
  for (HloInstructionAdaptor root : roots) {
    while (root.opcode() == HloOpcode::kBitcast) {
      root = root.GetOperand(0);
    }
    if (root.opcode() == HloOpcode::kDynamicUpdateSlice) {
      dus_ops.push_back(root);
    }
  }
  return dus_ops;
}

absl::StatusOr<bool> CanEmitFusedDynamicUpdateSlice(
    const HloFusionAdaptor& fusion_adaptor) {
  std::vector<HloInstructionAdaptor> dus_instrs =
      GetOutputDefiningDynamicUpdateSlices(fusion_adaptor.GetRoots());

  if (dus_instrs.size() != fusion_adaptor.GetRoots().size()) {
    return false;
  }

  Shape update_shape = dus_instrs[0].GetOperand(kDusUpdateIndex).shape();

  for (const HloInstructionAdaptor& dus : dus_instrs) {
    // Follow DUS users until we reach the root: allow only single user bitcast
    // chains to a root or root tuple element so one DUS cannot depend on
    // another.
    HloInstructionAdaptor real_root = dus;
    auto users = real_root.GetUsers();
    while (!users.empty()) {
      if (users.size() > 1) {
        return false;
      }
      real_root = users.front();
      if (real_root.opcode() != HloOpcode::kBitcast) {
        return false;
      }
      users = real_root.GetUsers();
    }

    // Peel bitcast wrappers to find the updated base operand, which must be a
    // fusion parameter (outside `fusion_adaptor`).
    HloInstructionAdaptor operand = dus.GetOperand(0);
    while (fusion_adaptor.ContainsInstruction(operand) &&
           operand.opcode() == HloOpcode::kBitcast) {
      operand = operand.GetOperand(0);
    }
    if (fusion_adaptor.ContainsInstruction(operand)) {
      return false;
    }

    // Require the updated parameter to be read only at matching elementwise or
    // identical slice positions so updating it in place cannot race.
    std::queue<HloInstructionAdaptor> q;
    absl::flat_hash_set<const HloInstruction*> visited;
    q.push(operand);
    visited.insert(&operand.instruction());
    visited.insert(&dus.instruction());
    while (!q.empty()) {
      HloInstructionAdaptor instr = q.front();
      q.pop();
      for (const HloInstructionAdaptor& user : instr.GetUsers()) {
        if (user.opcode() == HloOpcode::kDynamicSlice &&
            dus.GetOperand(0) == user.GetOperand(0) &&
            update_shape == user.shape()) {
          absl::InlinedVector<const HloInstruction*, 4> user_start_indices =
              GetStartIndices(
                  Cast<HloDynamicSliceInstruction>(&user.instruction()));
          absl::InlinedVector<const HloInstruction*, 4> dus_start_indices =
              GetStartIndices(
                  Cast<HloDynamicUpdateSliceInstruction>(&dus.instruction()));
          if (ShapeUtil::ElementsIn(update_shape) != 1 &&
              user_start_indices != dus_start_indices) {
            return false;
          }
        } else if (user != dus &&
                   user.opcode() == HloOpcode::kDynamicUpdateSlice) {
          return false;
        } else if (user != dus && !user.instruction().IsElementwise() &&
                   user.opcode() != HloOpcode::kBitcast &&
                   user.opcode() != HloOpcode::kTuple) {
          return false;
        }
        if (visited.insert(&user.instruction()).second) {
          q.push(user);
        }
      }
    }

    if (dus.GetOperand(kDusUpdateIndex).shape() != update_shape) {
      return false;
    }
  }

  return true;
}

bool CanTileDynamicUpdateSliceInPlace(const HloFusionAdaptor& fusion_adaptor) {
  const absl::InlinedVector<HloInstructionAdaptor, 2> roots =
      fusion_adaptor.GetRoots();
  if (roots.empty() ||
      !absl::c_all_of(roots, [](const HloInstructionAdaptor& root) {
        return root.opcode() == HloOpcode::kDynamicUpdateSlice;
      })) {
    return false;
  }
  absl::StatusOr<bool> can_emit =
      CanEmitFusedDynamicUpdateSlice(fusion_adaptor);
  return can_emit.ok() && *can_emit;
}

const Shape& GetLoopFusionIndexingShape(const HloFusionSpec& fusion_spec) {
  const Shape& root_0_shape = fusion_spec.fusion_root(0).shape();
  return root_0_shape.IsTuple() ? root_0_shape.tuple_shapes(0) : root_0_shape;
}

const Shape& GetDynamicUpdateSliceIndexingShape(
    const HloFusionSpec& fusion_spec) {
  std::vector<HloInstructionAdaptor> dus_ops =
      GetOutputDefiningDynamicUpdateSlices(fusion_spec.fusion_roots());
  CHECK(!dus_ops.empty());
  return dus_ops.front().GetOperand(kDusUpdateIndex).shape();
}

const Shape& GetConcatenateIndexingShape(const HloFusionSpec& fusion_spec) {
  const HloInstruction& concatenate = fusion_spec.fusion_hero(0).instruction();
  CHECK_EQ(concatenate.opcode(), HloOpcode::kConcatenate);
  CHECK(!concatenate.operands().empty());
  const int64_t dim = concatenate.concatenate_dimension();
  auto less = [dim](const HloInstruction* lhs, const HloInstruction* rhs) {
    return lhs->shape().dimensions(dim) < rhs->shape().dimensions(dim);
  };
  const HloInstruction* largest =
      *absl::c_max_element(concatenate.operands(), less);
  return largest->shape();
}

bool CanEmitFastCpuConcatenateCopy(const HloFusionSpec& fusion_spec) {
  if (fusion_spec.fusion_root_count() != 1) {
    return false;
  }
  const HloInstruction& concatenate = fusion_spec.fusion_root(0).instruction();
  if (concatenate.opcode() != HloOpcode::kConcatenate) {
    return false;
  }
  const Shape& output_shape = concatenate.shape();
  if (!output_shape.has_layout()) {
    return false;
  }
  const int bit_width =
      primitive_util::StorageBitWidth(output_shape.element_type());
  if (bit_width < 8 || bit_width % 8 != 0) {
    return false;
  }
  for (const HloInstruction* operand : concatenate.operands()) {
    if (operand->opcode() != HloOpcode::kParameter ||
        !operand->shape().has_layout() ||
        !LayoutUtil::Equal(operand->shape().layout(), output_shape.layout())) {
      return false;
    }
  }
  return true;
}

std::optional<int64_t> GetFastCpuConcatenateOuterDimSize(
    const HloInstruction& concatenate) {
  if (concatenate.opcode() != HloOpcode::kConcatenate) {
    return std::nullopt;
  }
  const Shape& output_shape = concatenate.shape();
  if (!output_shape.has_layout()) {
    return std::nullopt;
  }
  absl::Span<const int64_t> min2maj =
      LayoutUtil::MinorToMajor(output_shape.layout());
  if (min2maj.empty() ||
      min2maj.back() == concatenate.concatenate_dimension()) {
    return std::nullopt;
  }
  return output_shape.dimensions(min2maj.back());
}

}  // namespace xla
