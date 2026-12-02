/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/codegen/ir_emission_utils.h"

#include <functional>
#include <vector>

#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/codegen/hlo_fusion_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/buffer_assignment.h"
#include "xla/shape_util.h"

namespace xla {

absl::StatusOr<bool> CanEmitFusedDynamicUpdateSliceInPlace(
    const HloFusionAdaptor& fusion_adaptor,
    std::function<absl::StatusOr<BufferAllocation::Slice>(
        const HloInstruction* instr, const ShapeIndex& index)>
        get_allocation_slice,
    const HloInstruction* fusion) {
  ABSL_ASSIGN_OR_RETURN(bool can_emit,
                   CanEmitFusedDynamicUpdateSlice(fusion_adaptor));
  if (!can_emit) {
    return false;
  }

  if (fusion != nullptr) {
    std::vector<HloInstructionAdaptor> dus_instrs =
        GetOutputDefiningDynamicUpdateSlices(fusion_adaptor.GetRoots());
    for (int i = 0; i < dus_instrs.size(); ++i) {
      const auto& dus = dus_instrs[i];
      HloInstructionAdaptor operand = dus.GetOperand(0);
      while (fusion_adaptor.ContainsInstruction(operand) &&
             operand.opcode() == HloOpcode::kBitcast) {
        operand = operand.GetOperand(0);
      }

      ShapeIndex root_index = {};
      if (fusion->IsMultiOutputFusion()) {
        root_index = {i};
      }
      // Get output buffer for the fusion root.
      ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice output_buffer,
                       get_allocation_slice(fusion, root_index));

      ABSL_ASSIGN_OR_RETURN(BufferAllocation::Slice lhs_buffer,
                       get_allocation_slice(&operand.instruction(), {}));
      if (lhs_buffer != output_buffer) {
        return false;
      }
    }
  }

  return true;
}

absl::StatusOr<bool> CanEmitFusedDynamicUpdateSliceInPlace(
    const HloFusionAdaptor& fusion_adaptor,
    const BufferAssignment* buffer_assignment, const HloInstruction* fusion) {
  return CanEmitFusedDynamicUpdateSliceInPlace(
      fusion_adaptor,
      [buffer_assignment](const HloInstruction* instr,
                          const ShapeIndex& index) {
        return buffer_assignment->GetUniqueSlice(instr, index);
      },
      buffer_assignment ? fusion : nullptr);
}

}  // namespace xla
