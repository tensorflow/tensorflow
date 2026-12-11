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

#include "xla/hlo/transforms/simplifiers/fusion_constant_sinking.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/shape_util.h"
#include "xla/side_effect_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/logging.h"
#include "tsl/platform/statusor.h"

namespace xla {

std::pair<bool, int64_t> GetUserDirectedFuseInfo(
    const HloInstruction* instruction) {
  const FrontendAttributes& frontend_attributes =
      instruction->frontend_attributes();
  bool is_must_fuse = false;
  int64_t fusion_id = -1;
  if (frontend_attributes.IsInitialized()) {
    std::optional<std::string> fusion_id_str =
        instruction->get_frontend_attribute(kMustFuseAttr);
    if (!fusion_id_str.has_value()) {
      return {false, -1};
    }
    is_must_fuse = true;
    if (!absl::SimpleAtoi(*fusion_id_str, &(fusion_id))) {
      return {false, -1};
    }
  }
  return {is_must_fuse, fusion_id};
}

// Given the fusion instruction and the operand to the fusion, checks:
//   1. the operand is scalar and constant
//   2. the parameter instruction representing the operand is not used in any
//   fusion instructions with a single operand.
// if the checks hold, it returns the parameter instruction representing the
// operand in the fusion computation, otherwise nullopt.
bool CanSink(HloInstruction* fusion, const HloInstruction* operand) {
  if (!fusion->IsLoopFusion() && !fusion->IsOutputFusion() &&
      !fusion->IsCustomFusion()) {
    return false;
  }

  // For now, sink constant into custom fusions only if the operand is a
  // must-fuse operand with the same id as the fusion.
  if (fusion->IsCustomFusion()) {
    auto fusion_fuse_info = GetUserDirectedFuseInfo(fusion);
    if (!fusion_fuse_info.first) {
      return false;
    }
    auto user_fuse_info = GetUserDirectedFuseInfo(operand);
    if (!(user_fuse_info.first &&
          user_fuse_info.second == fusion_fuse_info.second)) {
      return false;
    }
  }

  // A FUSE_LIMIT operand is a fusion boundary. Custom fusions only take
  // must-fuse operands (see above), and must-fuse takes precedence over
  // FUSE_LIMIT.
  if (!fusion->IsCustomFusion() &&
      operand->has_frontend_attribute(kFuseLimitAttr)) {
    return false;
  }

  if (fusion->operand_count() == 1) {
    return false;
  }

  if (!ShapeUtil::IsScalar(operand->shape()) || !operand->IsConstant()) {
    return false;
  }

  int64_t operand_idx = fusion->operand_index(operand);
  HloInstruction* fused_param = fusion->fused_parameter(operand_idx);
  for (HloInstruction* user : fused_param->users()) {
    // Fusions with single operands are not considered because the nested
    // computation will be left without any parameters
    if (user->opcode() == HloOpcode::kFusion && user->operand_count() == 1) {
      return false;
    }
  }
  return true;
}

bool ProcessScalar(HloInstruction* scalar) {
  if (!ShapeUtil::IsScalar(scalar->shape()) || !scalar->IsConstant()) {
    return false;
  }
  bool processed = false;
  std::vector<HloInstruction*> sinkable_users;
  for (HloInstruction* use : scalar->users()) {
    if (CanSink(use, scalar)) {
      sinkable_users.push_back(use);
    }
  }
  for (HloInstruction* use : sinkable_users) {
    HloInstruction* fused_scalar = use->FuseInstruction(scalar);
    processed = true;
    ProcessScalar(fused_scalar);
  }
  return processed;
}

bool ProcessComputation(HloComputation* computation) {
  bool changed = false;
  for (HloInstruction* i : computation->MakeInstructionPostOrder()) {
    if (i->opcode() == HloOpcode::kFusion) {
      changed |= ProcessComputation(i->fused_instructions_computation());
    } else {
      changed |= ProcessScalar(i);
    }
  }
  return changed;
}

absl::StatusOr<bool> FusionConstantSinking::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  VLOG(3) << "HLO module before FusionConstantSinking:";
  XLA_VLOG_LINES(3, module->ToString());

  bool changed = false;
  for (HloComputation* c : module->MakeNonfusionComputations()) {
    changed |= ProcessComputation(c);
  }

  if (changed) {
    ABSL_ASSIGN_OR_RETURN(bool dce, HloDCE{}.Run(module, execution_threads));
    changed |= dce;
  }

  VLOG(3) << "HLO module after FusionConstantSinking:";
  XLA_VLOG_LINES(3, module->ToString());
  return changed;
}

}  // namespace xla
