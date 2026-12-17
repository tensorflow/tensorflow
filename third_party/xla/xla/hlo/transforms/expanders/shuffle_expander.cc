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

#include "xla/hlo/transforms/expanders/shuffle_expander.h"

#include <cstddef>
#include <cstdint>

#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/shape.h"
#include "xla/shuffle.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {

bool ShuffleExpander::InstructionMatchesPattern(HloInstruction* instruction) {
  if (instruction->opcode() != HloOpcode::kShuffle ||
      instruction->shape().is_dynamic()) {
    return false;
  }
  auto* shuffle = Cast<HloShuffleInstruction>(instruction);
  switch (shuffle->mode()) {
    case ShuffleMode::kRotate:
      return true;
    default:
      return false;
  }
}

absl::StatusOr<HloInstruction*> ShuffleExpander::ExpandInstruction(
    HloInstruction* instruction) {
  auto* shuffle = Cast<HloShuffleInstruction>(instruction);
  HloInstruction* result = shuffle->mutable_operand(0);
  absl::Span<const int64_t> dimensions = shuffle->dimensions();
  switch (shuffle->mode()) {
    case ShuffleMode::kRotate: {
      const Shape& shape = shuffle->shape();
      const int64_t rank = shape.dimensions().size();
      DimensionVector strides(rank, 1);
      for (size_t idx = 0; idx < dimensions.size(); ++idx) {
        int64_t dim = dimensions[idx];
        int64_t norm_shift = shuffle::NormalizeShift(
            shuffle->rotate().shifts(idx), shape.dimensions(dim));
        if (norm_shift == 0) {
          continue;
        }

        DimensionVector starts(rank, 0);
        DimensionVector limits(shape.dimensions().begin(),
                               shape.dimensions().end());
        starts[dim] = norm_shift;
        ABSL_ASSIGN_OR_RETURN(
            HloInstruction * slice0,
            MakeSliceHlo(result, starts, limits, strides, &shuffle->metadata(),
                         &shuffle->frontend_attributes()));

        starts[dim] = 0;
        limits[dim] = norm_shift;
        ABSL_ASSIGN_OR_RETURN(
            HloInstruction * slice1,
            MakeSliceHlo(result, starts, limits, strides, &shuffle->metadata(),
                         &shuffle->frontend_attributes()));

        ABSL_ASSIGN_OR_RETURN(
            result, MakeConcatHlo({slice0, slice1}, dim, &shuffle->metadata(),
                                  &shuffle->frontend_attributes()));
      }

      if (result == shuffle->mutable_operand(0) &&
          shuffle->HasControlDependencies()) {
        // Copy operand(0) so relayed control edges attach to a fresh node,
        // avoiding self-dependencies and serializing unrelated users.
        result = shuffle->parent()->AddInstruction(HloInstruction::CreateUnary(
            shuffle->shape(), HloOpcode::kCopy, result));
        result->set_metadata(shuffle->metadata());
        result->set_frontend_attributes(shuffle->frontend_attributes());
      }

      return result;
    }
    default:
      return nullptr;
  }
}

}  // namespace xla
