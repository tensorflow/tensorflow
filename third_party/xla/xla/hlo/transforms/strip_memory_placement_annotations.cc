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
#include "xla/hlo/transforms/strip_memory_placement_annotations.h"

#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"

namespace xla {
namespace {

// Returns true if an unsharded `hlo` is guaranteed to be assigned replicated
// sharding by `SpmdPartitioner::PreprocessSharding`
// (`xla/service/spmd/spmd_partitioner.cc`), which derives non-replicated
// implicit shardings for `kRng`, `kReverse`, and `kGetTupleElement`.
bool IsImplicitlyReplicated(const HloInstruction* hlo) {
  return hlo->opcode() != HloOpcode::kRng &&
         hlo->opcode() != HloOpcode::kReverse &&
         hlo->opcode() != HloOpcode::kGetTupleElement;
}

// Returns true if memory-placement `kCustomCall` `instruction` and `operand`
// are guaranteed to carry the same sharding after `PreprocessSharding`.
// Because `instruction` is always a `kCustomCall`, omitting its sharding always
// implies replicated sharding.
bool HasSamePostPropagationSharding(const HloInstruction* instruction,
                                    const HloInstruction* operand) {
  if (instruction->has_sharding() && operand->has_sharding()) {
    return instruction->sharding() == operand->sharding();
  }
  if (!instruction->has_sharding() && !operand->has_sharding()) {
    return IsImplicitlyReplicated(operand);
  }
  if (instruction->has_sharding()) {
    return instruction->sharding().IsReplicated() &&
           IsImplicitlyReplicated(operand);
  }
  return operand->sharding().IsReplicated();
}

// Returns the instruction that should replace memory-placement annotation
// `instruction` (whose sole, shape-compatible operand is `operand`).
//
// Under `kPreShardingPropagation`, may mutate `operand` in place by copying
// `instruction`'s sharding onto it when `operand` is unsharded. Under
// `kPostShardingPropagation`, `operand` is never mutated and unsharded values
// are interpreted per `HasSamePostPropagationSharding`. When shardings differ
// (or cannot be proven identical under `kPostShardingPropagation`), inserts a
// `kCopy` into `computation` carrying `instruction`'s sharding (if present),
// metadata, and original value for array shapes, returns `InvalidArgumentError`
// for tuple shapes, and returns `operand` directly for other non-array shapes.
absl::StatusOr<HloInstruction*> GetReplacement(
    HloComputation* computation, const HloInstruction* instruction,
    HloInstruction* operand,
    StripMemoryPlacementAnnotations::ShardingMode sharding_mode) {
  if (sharding_mode ==
      StripMemoryPlacementAnnotations::ShardingMode::kPostShardingPropagation) {
    if (HasSamePostPropagationSharding(instruction, operand)) {
      return operand;
    }
  } else {
    if (!instruction->has_sharding()) {
      return operand;
    }
    if (!operand->has_sharding()) {
      operand->copy_sharding(instruction);
      return operand;
    }
    if (instruction->sharding() == operand->sharding()) {
      return operand;
    }
  }
  if (instruction->shape().IsTuple()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Memory placement custom call with tuple shape cannot have a different "
        "sharding from its operand: ",
        instruction->ToString()));
  }
  if (!instruction->shape().IsArray()) {
    return operand;
  }
  // Preserve the resharding boundary via a copy without propagating
  // memory-placement frontend attributes.
  HloInstruction* copy =
      computation->AddInstruction(HloInstruction::CreateUnary(
          instruction->shape(), HloOpcode::kCopy, operand));
  if (instruction->has_sharding()) {
    copy->copy_sharding(instruction);
  }
  copy->set_metadata(instruction->metadata());
  copy->CopyOriginalValue(instruction);
  return copy;
}

}  // namespace

absl::StatusOr<bool> StripMemoryPlacementAnnotations::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* computation : module->computations()) {
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      if (instruction->opcode() == HloOpcode::kCustomCall &&
          (instruction->custom_call_target() == "annotate_device_placement" ||
           instruction->custom_call_target() == "MoveToHost" ||
           instruction->custom_call_target() == "MoveToDevice")) {
        // Drop control dependencies if any exist (not expected but safe).
        ABSL_RETURN_IF_ERROR(instruction->DropAllControlDeps());
        // Ensure the instruction has exactly one operand.
        TF_RET_CHECK(instruction->operand_count() == 1)
            << "Memory placement custom call should have exactly one operand: "
            << instruction->ToString();
        HloInstruction* operand = instruction->mutable_operand(0);
        TF_RET_CHECK(
            ShapeUtil::Compatible(instruction->shape(), operand->shape()))
            << "Memory placement custom call shape must match operand shape: "
            << instruction->ToString();
        ABSL_ASSIGN_OR_RETURN(
            HloInstruction * replacement,
            GetReplacement(computation, instruction, operand, sharding_mode_));
        ABSL_RETURN_IF_ERROR(instruction->ReplaceAllUsesWith(replacement));
        // If the instruction is the root, update the computation's root.
        if (computation->root_instruction() == instruction) {
          computation->set_root_instruction(replacement);
        }
        // Remove the custom call instruction.
        ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(instruction));
        changed = true;
      }
    }
  }
  return changed;
}

}  // namespace xla
