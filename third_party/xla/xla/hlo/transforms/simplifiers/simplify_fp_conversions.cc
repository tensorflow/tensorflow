/* Copyright 2022 The OpenXLA Authors.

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

#include "xla/hlo/transforms/simplifiers/simplify_fp_conversions.h"

#include <cstddef>

#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/errors.h"
#include "tsl/platform/statusor.h"

namespace xla {
namespace {

// Simplifies floating-point conversions `A -> B -> C -> D` as `A -> D`.
absl::StatusOr<bool> RunOnComputation(HloComputation& computation) {
  bool changed = false;
  for (HloInstruction* instruction : computation.MakeInstructionPostOrder()) {
    HloInstruction* input = instruction;
    size_t convert_chain_length = 0;
    bool has_8_bit_intermediate = false;

    while (input->opcode() == HloOpcode::kConvert &&
           primitive_util::IsFloatingPointType(input->shape().element_type())) {
      if (input != instruction) {
        has_8_bit_intermediate |=
            primitive_util::BitWidth(input->shape().element_type()) <= 8;
      }
      input = input->mutable_operand(0);
      ++convert_chain_length;
    }

    if (convert_chain_length < 2) {
      continue;
    }
    // Chains of wider floating-point types (>8-bit) through an <=8-bit float
    // (e.g. FP8, FP4, FP8xN dot emulation) are deliberate quantization, not
    // excess precision, so keep them.
    auto is_wider_float = [](PrimitiveType type) {
      return primitive_util::IsFloatingPointType(type) &&
             primitive_util::BitWidth(type) > 8;
    };
    if (has_8_bit_intermediate &&
        is_wider_float(instruction->shape().element_type()) &&
        is_wider_float(input->shape().element_type())) {
      continue;
    }

    if (instruction->shape().element_type() == input->shape().element_type()) {
      ABSL_RETURN_IF_ERROR(
          instruction->parent()->ReplaceInstruction(instruction, input));
    } else {
      ABSL_RETURN_IF_ERROR(instruction->parent()->ReplaceWithNewInstruction(
          instruction,
          HloInstruction::CreateConvert(instruction->shape(), input)));
    }
    changed = true;
  }
  return changed;
}

}  // namespace

absl::StatusOr<bool> SimplifyFPConversions::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_VLOG_LINES(
      2, absl::StrFormat("SimplifyFPConversions::RunImpl() with before:\n%s",
                         module->ToString()));
  bool changed = false;
  for (HloComputation* computation :
       module->MakeComputationPostOrder(execution_threads)) {
    ABSL_ASSIGN_OR_RETURN(bool comp_changed, RunOnComputation(*computation));
    changed |= comp_changed;
  }
  XLA_VLOG_LINES(
      2, absl::StrFormat("SimplifyFPConversions::RunImpl() with after:\n%s",
                         module->ToString()));
  return changed;
}

}  // namespace xla
