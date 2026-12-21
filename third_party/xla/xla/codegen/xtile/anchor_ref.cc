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

#include "xla/codegen/xtile/anchor_ref.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape.h"

namespace xla::xtile {
namespace {

struct SplitIndex {
  absl::string_view prefix;
  std::optional<int64_t> index;
};

absl::StatusOr<SplitIndex> SplitTrailingIndex(absl::string_view ref,
                                              absl::string_view separator) {
  const size_t pos = ref.find(separator);
  if (pos == absl::string_view::npos) {
    return SplitIndex{ref, std::nullopt};
  }
  absl::string_view digits = ref.substr(pos + separator.size());
  int64_t index;
  if (digits.find_first_not_of("0123456789") != absl::string_view::npos ||
      !absl::SimpleAtoi(digits, &index)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Expected a non-negative integer after '", separator,
                     "' in '", ref, "'"));
  }
  return SplitIndex{ref.substr(0, pos), index};
}

std::vector<const HloInstruction*> InstructionsWithOpcode(
    const HloComputation& computation, HloOpcode opcode) {
  std::vector<const HloInstruction*> matches;
  for (const HloInstruction* instruction :
       computation.MakeInstructionPostOrder()) {
    if (instruction->opcode() == opcode) {
      matches.push_back(instruction);
    }
  }
  return matches;
}

absl::StatusOr<const HloInstruction*> ResolveInstruction(
    const HloComputation& computation, absl::string_view ref) {
  if (ref == "root") {
    return computation.root_instruction();
  }
  if (absl::ConsumePrefix(&ref, "%")) {
    if (ref.empty()) {
      return absl::InvalidArgumentError(
          "Expected an instruction name after '%'");
    }
    auto instructions = computation.instructions();
    auto it =
        absl::c_find_if(instructions, [ref](const HloInstruction* instruction) {
          return instruction->name() == ref;
        });
    if (it == instructions.end()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Cannot resolve anchor '%", ref, "': instruction not found"));
    }
    return *it;
  }
  ABSL_ASSIGN_OR_RETURN(SplitIndex split, SplitTrailingIndex(ref, "."));
  if (split.prefix == "param") {
    if (!split.index.has_value() ||
        *split.index >= computation.num_parameters()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Expected param.N with N in [0, ",
                       computation.num_parameters(), "), got '", ref, "'"));
    }
    return computation.parameter_instruction(*split.index);
  }
  ABSL_ASSIGN_OR_RETURN(HloOpcode opcode, StringToHloOpcode(split.prefix));
  if (opcode == HloOpcode::kParameter) {
    return absl::InvalidArgumentError("Use param.N for parameter anchors");
  }
  std::vector<const HloInstruction*> matches =
      InstructionsWithOpcode(computation, opcode);
  if (!split.index.has_value() && matches.size() > 1) {
    return absl::InvalidArgumentError(
        absl::StrCat("Ambiguous anchor '", ref, "'; use ", split.prefix,
                     ".K to select an occurrence"));
  }
  const int64_t occurrence = split.index.value_or(0);
  if (occurrence >= static_cast<int64_t>(matches.size())) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Cannot resolve anchor '", ref, "': found ", matches.size(),
        " instruction(s) with opcode ", split.prefix));
  }
  return matches[occurrence];
}

absl::Status ValidateOutput(const HloInstruction& instruction,
                            std::optional<int64_t> output_index) {
  const Shape& shape = instruction.shape();
  if (shape.IsTuple()) {
    if (!output_index.has_value()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Tuple anchor ", instruction.name(), " requires an output_index"));
    }
    if (*output_index < 0 ||
        *output_index >= static_cast<int64_t>(shape.tuple_shapes().size())) {
      return absl::InvalidArgumentError(
          absl::StrCat("Output index ", *output_index, " out of range for ",
                       instruction.name()));
    }
    if (!shape.tuple_shapes(*output_index).IsArray()) {
      return absl::InvalidArgumentError(absl::StrCat("Output ", *output_index,
                                                     " of ", instruction.name(),
                                                     " is not an array"));
    }
    return absl::OkStatus();
  }
  if (output_index.has_value()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Non-tuple anchor ", instruction.name(),
                     " cannot specify an output_index"));
  }
  if (!shape.IsArray()) {
    return absl::InvalidArgumentError(
        absl::StrCat("Output of ", instruction.name(), " is not an array"));
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<AnchorRef> ResolveAnchorRef(const HloComputation& computation,
                                           absl::string_view ref) {
  ABSL_ASSIGN_OR_RETURN(SplitIndex split, SplitTrailingIndex(ref, "@"));
  ABSL_ASSIGN_OR_RETURN(const HloInstruction* instruction,
                   ResolveInstruction(computation, split.prefix));
  std::optional<int64_t> output_index = split.index;
  if (instruction->shape().IsTuple()) {
    if (!output_index.has_value()) {
      output_index = 0;
    }
  } else if (output_index.has_value()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Anchor '", ref, "' cannot select a tuple element of a non-tuple"));
  }
  ABSL_RETURN_IF_ERROR(ValidateOutput(*instruction, output_index));
  return AnchorRef{instruction, output_index};
}

absl::StatusOr<std::string> FormatAnchorRef(const HloComputation& computation,
                                            AnchorRef anchor) {
  const HloInstruction* instruction = anchor.instruction;
  if (instruction == nullptr || instruction->parent() != &computation) {
    return absl::InvalidArgumentError("Anchor is not in the fusion body");
  }
  ABSL_RETURN_IF_ERROR(ValidateOutput(*instruction, anchor.output_index));
  std::string ref;
  if (instruction == computation.root_instruction()) {
    ref = "root";
  } else if (instruction->opcode() == HloOpcode::kParameter) {
    ref = absl::StrCat("param.", instruction->parameter_number());
  } else {
    ref = HloOpcodeString(instruction->opcode());
    std::vector<const HloInstruction*> matches =
        InstructionsWithOpcode(computation, instruction->opcode());
    if (matches.size() > 1) {
      auto it = absl::c_find(matches, instruction);
      absl::StrAppend(&ref, ".", it - matches.begin());
    }
  }
  if (anchor.output_index.has_value()) {
    absl::StrAppend(&ref, "@", *anchor.output_index);
  }
  return ref;
}

}  // namespace xla::xtile
