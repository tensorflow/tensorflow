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

#include "xla/hlo/transforms/simplifiers/copy_to_transpose_rewriter.h"

#include <cstdint>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/permutation_util.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla {
namespace {

bool IsLayoutChangingCopy(const HloInstruction* instruction) {
  if (instruction->opcode() != HloOpcode::kCopy) {
    return false;
  }
  const Shape& operand_shape = instruction->operand(0)->shape();
  const Shape& shape = instruction->shape();
  return operand_shape.IsArray() && shape.IsArray() &&
         !LayoutUtil::LayoutsInShapesEqual(operand_shape, shape,
                                           Layout::Equal().MinorToMajorOnly());
}

absl::Status RewriteCopy(HloInstruction* copy) {
  HloInstruction* operand = copy->mutable_operand(0);
  const Shape& shape = copy->shape();
  if (ShapeUtil::ReshapeIsBitcast(operand->shape(), shape)) {
    return copy->parent()
        ->ReplaceInstruction(copy, MakeBitcastHlo(operand, shape),
                             /*preserve_sharding=*/false,
                             /*relay_control_dependency=*/true)
        .status();
  }
  const Layout& operand_layout = operand->shape().layout();

  const std::vector<int64_t> permutation =
      ComposePermutations(shape.layout().minor_to_major(),
                          InversePermutation(operand_layout.minor_to_major()));
  Shape transpose_shape =
      ShapeUtil::PermuteDimensionsIgnoringLayout(permutation, shape);
  transpose_shape.mutable_layout()->mutable_minor_to_major()->assign(
      operand_layout.minor_to_major().begin(),
      operand_layout.minor_to_major().end());

  HloInstruction* transpose = copy->AddInstruction(
      HloInstruction::CreateTranspose(transpose_shape, operand, permutation));
  HloInstruction* bitcast = MakeBitcastHlo(transpose, shape);
  ABSL_RETURN_IF_ERROR(copy->CopyAllControlDepsTo(transpose, bitcast));
  ABSL_RETURN_IF_ERROR(copy->DropAllControlDeps());
  return copy->parent()->ReplaceInstruction(copy, bitcast);
}

}  // namespace

absl::StatusOr<bool> CopyToTransposeRewriter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    // Skip restricted async computations to avoid inserting bitcasts into them.
    if (computation->IsRestrictedAsyncComputation()) {
      continue;
    }
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      if (!IsLayoutChangingCopy(instruction)) {
        continue;
      }
      ABSL_RETURN_IF_ERROR(RewriteCopy(instruction));
      changed = true;
    }
  }
  return changed;
}

}  // namespace xla
