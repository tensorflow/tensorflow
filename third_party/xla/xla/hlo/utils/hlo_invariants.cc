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

#include "xla/hlo/utils/hlo_invariants.h"

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

absl::Status Violation(absl::string_view reason,
                       const HloInstruction& instruction) {
  return absl::InternalError(absl::StrCat(
      reason, " in computation '", instruction.parent()->name(), "': ",
      instruction.ToString(HloPrintOptions().set_print_operand_shape(true))));
}

absl::Status FailedInvariant(const HloInstructionInvariant& invariant,
                             const HloInstruction& instruction) {
  return Violation(absl::StrCat("HLO invariant '", invariant.name, "' failed"),
                   instruction);
}

}  // namespace

bool IsSimplifiedGather(const HloGatherInstruction* absl_nonnull gather) {
  auto* start_indices = gather->operands()[1];
  const auto& dims = gather->gather_dimension_numbers();
  // A gather from a scalar (rank-0) operand is not in simplified form; it is
  // rewritten to a broadcast of the operand by ExpandInstruction. Returning
  // false here also avoids dereferencing an empty offset_dims below.
  const int64_t operand_rank =
      dims.collapsed_slice_dims().size() + dims.offset_dims().size();
  if (operand_rank == 0) {
    return false;
  }
  return start_indices->shape().dimensions().size() == 2 &&
         dims.index_vector_dim() == 1 && dims.collapsed_slice_dims().empty() &&
         *dims.offset_dims().begin() == 1 &&
         *dims.offset_dims().rbegin() == dims.offset_dims().size();
}

bool IsSimplifiedScatter(const HloScatterInstruction* absl_nonnull scatter) {
  const auto& dims = scatter->scatter_dimension_numbers();
  bool standard_index_vector_dim =
      dims.index_vector_dim() + 1 ==
      scatter->scatter_indices()->shape().dimensions().size();
  int64_t num_scatter_dims =
      scatter->scatter_updates().front()->shape().dimensions().size() -
      dims.update_window_dims().size();
  bool first_dim_not_in_update_window_dims =
      !absl::c_linear_search(dims.update_window_dims(), 0);
  bool update_window_dims_sorted = absl::c_is_sorted(dims.update_window_dims());

  return standard_index_vector_dim && num_scatter_dims == 1 &&
         first_dim_not_in_update_window_dims && update_window_dims_sorted &&
         dims.inserted_window_dims().empty();
}

HloInstructionInvariant NoStableSortInvariant() {
  return {
      .name = "no-stable-sort",
      .opcode = HloOpcode::kSort,
      .predicate = [](const HloInstruction* instruction) {
        return !Cast<HloSortInstruction>(instruction)->is_stable();
      },
  };
}

HloInstructionInvariant SimplifiedGatherInvariant() {
  return {
      .name = "simplified-gather",
      .opcode = HloOpcode::kGather,
      .predicate = [](const HloInstruction* instruction) {
        return IsSimplifiedGather(Cast<HloGatherInstruction>(instruction));
      },
  };
}

HloInstructionInvariant SimplifiedScatterInvariant() {
  return {
      .name = "simplified-scatter",
      .opcode = HloOpcode::kScatter,
      .predicate = [](const HloInstruction* instruction) {
        return IsSimplifiedScatter(Cast<HloScatterInstruction>(instruction));
      },
  };
}

absl::Status VerifyHloInvariants(
    const HloModule& module, const HloInvariants& invariants,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  if (invariants.forbidden_opcodes.empty() &&
      invariants.instruction_invariants.empty()) {
    return absl::OkStatus();
  }

  std::bitset<HloOpcodeCount()> checked_opcodes;
  std::vector<const HloInstructionInvariant*> universal_invariants;
  for (const HloInstructionInvariant& invariant :
       invariants.instruction_invariants) {
    CHECK(invariant.predicate != nullptr)
        << "HLO invariant '" << invariant.name << "' has a null predicate";
    if (invariant.opcode.has_value()) {
      checked_opcodes.set(static_cast<size_t>(*invariant.opcode));
    } else {
      universal_invariants.push_back(&invariant);
    }
  }

  std::bitset<HloOpcodeCount()> forbidden_opcodes;
  for (HloOpcode opcode : invariants.forbidden_opcodes) {
    forbidden_opcodes.set(static_cast<size_t>(opcode));
  }

  for (const HloComputation* computation : module.computations()) {
    const absl::string_view thread = computation->execution_thread();
    if (!HloInstruction::IsThreadIncluded(thread, execution_threads) ||
        (!invariants.execution_threads.empty() &&
         !invariants.execution_threads.contains(thread))) {
      continue;
    }
    for (const HloInstructionInfo& info :
         computation->instructions_with_info()) {
      const size_t opcode_index = static_cast<size_t>(info.opcode());
      if (forbidden_opcodes.test(opcode_index)) {
        return Violation(absl::StrCat("Forbidden opcode '",
                                      HloOpcodeString(info.opcode()), "'"),
                         *info);
      }
      for (const HloInstructionInvariant* invariant : universal_invariants) {
        if (!invariant->predicate(info.get())) {
          return FailedInvariant(*invariant, *info);
        }
      }
      if (!checked_opcodes.test(opcode_index)) {
        continue;
      }
      for (const HloInstructionInvariant& invariant :
           invariants.instruction_invariants) {
        if (invariant.opcode == info.opcode() &&
            !invariant.predicate(info.get())) {
          return FailedInvariant(invariant, *info);
        }
      }
    }
  }

  return absl::OkStatus();
}

}  // namespace xla
