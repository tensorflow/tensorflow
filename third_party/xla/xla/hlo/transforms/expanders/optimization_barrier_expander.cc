/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/hlo/transforms/expanders/optimization_barrier_expander.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"

namespace xla {
namespace {

// Returns true if `gte` (a `kGetTupleElement` instruction) can be replaced with
// an ancestor element by a subsequent `TupleSimplifier` pass once
// `kOptimizationBarrier` instructions are expanded, mirroring
// `TupleSimplifier::RunImpl`.
bool CanBeReplacedByTupleSimplifier(const HloInstruction* gte) {
  std::vector<int64_t> pending_indices = {gte->tuple_index()};
  const HloInstruction* curr = gte->operand(0);
  while (!pending_indices.empty()) {
    if (curr->opcode() == HloOpcode::kOptimizationBarrier) {
      curr = curr->operand(0);
    } else if (curr->opcode() == HloOpcode::kGetTupleElement) {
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

// Collects non-transparent downstream targets reachable from `seeds`.
// Stepping through `kGetTupleElement` and `kTuple` instructions keeps relayed
// control dependencies off nodes that a subsequent `TupleSimplifier` pass
// either replaces with an ancestor operand (copying control predecessors
// backward and risking a cycle) or deletes when dead (dropping control
// predecessors). A `ROOT` `kTuple` is also kept as a target because
// `TupleSimplifier` never deletes the computation root and `RemoveWholeTuple`
// skips tuples with control dependencies; an unsimplifiable `ROOT`
// `kGetTupleElement` is kept for the same reason.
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

}  // namespace

absl::StatusOr<bool> OptimizationBarrierExpander::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  std::vector<HloInstruction*> barriers;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    bool modified = false;
    for (HloInstruction* inst : computation->instructions()) {
      if (inst->opcode() == HloOpcode::kOptimizationBarrier) {
        barriers.push_back(inst);
        modified = true;
      }
    }

    if (modified && module->has_schedule()) {
      const auto& sequences = module->schedule().sequences();
      auto it = sequences.find(computation->unique_id());
      if (it != sequences.end()) {
        std::vector<HloInstruction*> sequence;
        sequence.reserve(it->second.instructions().size());
        absl::c_copy_if(it->second.instructions(), std::back_inserter(sequence),
                        [](HloInstruction* inst) {
                          return inst->opcode() !=
                                 HloOpcode::kOptimizationBarrier;
                        });
        module->schedule().set_sequence(computation, sequence);
      }
    }
  }

  for (HloInstruction* inst : barriers) {
    HloInstruction* arg = inst->mutable_operand(0);
    // Control successors of the barrier still run after its operand. Control
    // predecessors (e.g. added by copy insertion to order the barrier after
    // readers of its operand) must precede the barrier's users and control
    // successors rather than its operand: moving them onto the operand would
    // order the operand after its own consumers, forming a cycle. Step past
    // transparent GTE/tuple users and successors so a subsequent
    // TupleSimplifier pass neither moves predecessors back onto an ancestor
    // operand nor drops them when removing dead tuples.
    std::vector<HloInstruction*> successor_targets;
    if (!inst->control_successors().empty()) {
      successor_targets =
          CollectControlRelayTargets(inst->control_successors());
      for (HloInstruction* target : successor_targets) {
        ABSL_RETURN_IF_ERROR(arg->AddControlDependencyTo(target));
      }
    }
    if (!inst->control_predecessors().empty()) {
      std::vector<HloInstruction*> user_targets =
          CollectControlRelayTargets(inst->users());
      for (HloInstruction* predecessor : inst->control_predecessors()) {
        for (HloInstruction* target : user_targets) {
          ABSL_RETURN_IF_ERROR(predecessor->AddControlDependencyTo(target));
        }
        for (HloInstruction* target : successor_targets) {
          ABSL_RETURN_IF_ERROR(predecessor->AddControlDependencyTo(target));
        }
      }
    }

    ABSL_RETURN_IF_ERROR(inst->ReplaceAllUsesWith(arg));
    ABSL_RETURN_IF_ERROR(inst->DropAllControlDeps());

    ABSL_RETURN_IF_ERROR(inst->parent()->RemoveInstruction(inst));
  }

  return !barriers.empty();
}

}  // namespace xla
