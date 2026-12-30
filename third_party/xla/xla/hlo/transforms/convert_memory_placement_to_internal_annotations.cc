/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/hlo/transforms/convert_memory_placement_to_internal_annotations.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/service/memory_annotations.h"
#include "xla/side_effect_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/statusor.h"

namespace xla {

namespace {
bool CanBeReplacedByTupleSimplifier(const HloInstruction* gte) {
  std::vector<int64_t> pending_indices = {gte->tuple_index()};
  const HloInstruction* curr = gte->operand(0);
  while (!pending_indices.empty()) {
    if (curr->opcode() == HloOpcode::kGetTupleElement) {
      pending_indices.push_back(curr->tuple_index());
      curr = curr->operand(0);
    } else if (curr->opcode() == HloOpcode::kTuple) {
      curr = curr->operand(pending_indices.back());
      pending_indices.pop_back();
    } else {
      return false;
    }
  }
  return true;
}

// Steps past transparent `kTuple`/`kGetTupleElement` nodes so a subsequent
// `TupleSimplifier` pass neither drops control predecessors on deleted dead
// tuples nor copies them backward onto an extracted element into a cycle.
std::vector<HloInstruction*> CollectControlRelayTargets(
    absl::Span<HloInstruction* const> seeds) {
  std::vector<HloInstruction*> worklist(seeds.begin(), seeds.end());
  std::vector<HloInstruction*> targets;
  absl::flat_hash_set<HloInstruction*> visited;
  for (size_t i = 0; i < worklist.size(); ++i) {
    HloInstruction* curr = worklist[i];
    if (!visited.insert(curr).second) {
      continue;
    }
    if (curr->opcode() == HloOpcode::kGetTupleElement ||
        curr->opcode() == HloOpcode::kTuple) {
      worklist.insert(worklist.end(), curr->users().begin(),
                      curr->users().end());
      worklist.insert(worklist.end(), curr->control_successors().begin(),
                      curr->control_successors().end());
      if (curr->IsRoot() && (curr->opcode() == HloOpcode::kTuple ||
                             !CanBeReplacedByTupleSimplifier(curr))) {
        targets.push_back(curr);
      }
      continue;
    }
    targets.push_back(curr);
  }
  return targets;
}

absl::StatusOr<absl::string_view> GetCustomCallTarget(
    absl::string_view external_annotation) {
  if (external_annotation == memory_annotations::kMemoryTargetPinnedHost ||
      external_annotation == memory_annotations::kMemoryTargetUnpinnedHost) {
    return memory_annotations::kMoveToHostCustomCallTarget;
  }
  if (external_annotation == memory_annotations::kMemoryTargetDevice) {
    return memory_annotations::kMoveToDeviceCustomCallTarget;
  }
  if (external_annotation == memory_annotations::kMemoryTargetDeviceSram) {
    return memory_annotations::kPinToDeviceSramCustomCallTarget;
  }
  if (external_annotation == memory_annotations::kMemoryTargetPinnedDevice) {
    return memory_annotations::kPinToDeviceCustomCallTarget;
  }
  return InvalidArgumentStrCat("Invalid external annotation: ",
                               external_annotation);
}

absl::StatusOr<bool>
ConvertCustomCallWithExternalAnnotationToInternalAnnotation(
    HloComputation* c, HloInstruction* instruction) {
  const std::optional<std::string> placement =
      instruction->get_frontend_attribute(kXlaBufferPlacementAttr);
  if (!placement.has_value()) {
    return false;
  }
  // XLA currently does not differentiate between pinned and unpinned host
  // memory.
  const bool is_to_host_case =
      (*placement == memory_annotations::kMemoryTargetPinnedHost ||
       *placement == memory_annotations::kMemoryTargetUnpinnedHost);
  const bool is_to_device_case =
      (*placement == memory_annotations::kMemoryTargetDevice ||
       *placement == memory_annotations::kMemoryTargetDeviceSram ||
       *placement == memory_annotations::kMemoryTargetPinnedDevice);
  if (!is_to_host_case && !is_to_device_case) {
    return false;
  }
  if (instruction->operand_count() != 1) {
    return Internal(
        "Custom calls with target %s must have exactly one operand. %s "
        "has %d.",
        memory_annotations::kDevicePlacement, instruction->name(),
        instruction->operand_count());
  }
  HloInstruction* input = instruction->mutable_operand(0);
  // Tokens have no memory space; strip placement annotations directly so
  // downstream passes do not see no-op MoveToHost/MoveToDevice custom calls on
  // tokens.
  if (instruction->shape().IsToken() && input->shape().IsToken()) {
    if (instruction->HasControlDependencies()) {
      std::vector<HloInstruction*> successor_targets;
      if (!instruction->control_successors().empty()) {
        successor_targets =
            CollectControlRelayTargets(instruction->control_successors());
        for (HloInstruction* target : successor_targets) {
          if (target != input) {
            ABSL_RETURN_IF_ERROR(input->AddControlDependencyTo(target));
          }
        }
      }
      if (!instruction->control_predecessors().empty()) {
        std::vector<HloInstruction*> user_targets =
            CollectControlRelayTargets(instruction->users());
        for (HloInstruction* pred : instruction->control_predecessors()) {
          if (pred == input) {
            continue;
          }
          for (HloInstruction* target : user_targets) {
            if (target != pred) {
              ABSL_RETURN_IF_ERROR(pred->AddControlDependencyTo(target));
            }
          }
          for (HloInstruction* target : successor_targets) {
            if (target != pred) {
              ABSL_RETURN_IF_ERROR(pred->AddControlDependencyTo(target));
            }
          }
        }
      }
      ABSL_RETURN_IF_ERROR(instruction->DropAllControlDeps());
    }
    ABSL_RETURN_IF_ERROR(instruction->ReplaceAllUsesWith(input));
    ABSL_RETURN_IF_ERROR(c->RemoveInstruction(instruction));
    return true;
  }
  const absl::StatusOr<absl::string_view> custom_call_target =
      GetCustomCallTarget(*placement);
  ABSL_RETURN_IF_ERROR(custom_call_target.status());
  if (is_to_host_case) {
    VLOG(1) << "Process forward case: " << instruction->ToString();
    HloInstruction* move_to_host_custom_call =
        c->AddInstruction(HloInstruction::CreateCustomCall(
            input->shape(), {input}, *custom_call_target));
    if (instruction->has_sharding()) {
      move_to_host_custom_call->set_sharding(instruction->sharding());
    }
    ABSL_RETURN_IF_ERROR(instruction->ReplaceAllUsesWith(move_to_host_custom_call));
    ABSL_RETURN_IF_ERROR(c->RemoveInstructionAndUnusedOperands(instruction));
    return true;
  } else if (is_to_device_case) {
    VLOG(1) << "Process backward case: " << instruction->ToString();
    HloInstruction* new_result =
        c->AddInstruction(HloInstruction::CreateCustomCall(
            input->shape(), {input}, *custom_call_target));
    if (instruction->has_sharding()) {
      new_result->set_sharding(instruction->sharding());
    }
    ABSL_RETURN_IF_ERROR(instruction->ReplaceAllUsesWith(new_result));
    ABSL_RETURN_IF_ERROR(c->RemoveInstructionAndUnusedOperands(instruction));
    return true;
  }
  return false;
}

const HloPassFactory* const
    kConvertMemoryPlacementToInternalAnnotationsRegistration =
        RegisterHloPassFactory<
            DefaultHloPassFactory<ConvertMemoryPlacementToInternalAnnotations>>(
            "convert-memory-placement-to-internal-annotations");

}  // namespace

absl::StatusOr<bool> ConvertMemoryPlacementToInternalAnnotations::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* c : module->MakeNonfusionComputations()) {
    for (HloInstruction* instruction : c->MakeInstructionPostOrder()) {
      if (instruction->IsCustomCall(memory_annotations::kDevicePlacement)) {
        ABSL_ASSIGN_OR_RETURN(
            auto result,
            ConvertCustomCallWithExternalAnnotationToInternalAnnotation(
                c, instruction));
        changed |= result;
      }
    }
  }
  return changed;
}

}  // namespace xla
