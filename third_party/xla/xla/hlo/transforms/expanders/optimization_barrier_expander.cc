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
#include "absl/container/inlined_vector.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

// Walks through transparent `kOptimizationBarrier`, `kGetTupleElement`, and
// matching `kTuple` nodes to find the underlying value producer. When
// `control_predecessors` is non-null, appends any control predecessors carried
// by stepped-over transparent nodes.
HloInstruction* UnwrapTupleChain(
    HloInstruction* inst,
    std::vector<HloInstruction*>* control_predecessors = nullptr) {
  auto record_control_predecessors = [&](const HloInstruction* node) {
    if (control_predecessors != nullptr) {
      control_predecessors->insert(control_predecessors->end(),
                                   node->control_predecessors().begin(),
                                   node->control_predecessors().end());
    }
  };
  absl::InlinedVector<int64_t, 2> pending_indices;
  while (true) {
    if (inst->opcode() == HloOpcode::kOptimizationBarrier) {
      record_control_predecessors(inst);
      inst = inst->mutable_operand(0);
    } else if (inst->opcode() == HloOpcode::kGetTupleElement) {
      record_control_predecessors(inst);
      pending_indices.push_back(inst->tuple_index());
      inst = inst->mutable_operand(0);
    } else if (inst->opcode() == HloOpcode::kTuple &&
               !pending_indices.empty()) {
      record_control_predecessors(inst);
      inst = inst->mutable_operand(pending_indices.back());
      pending_indices.pop_back();
    } else {
      return inst;
    }
  }
}

// Collects non-transparent token-producing instructions contained in `arg`,
// plus any control predecessors carried by stepped-over transparent
// `kTuple`/`kGetTupleElement`/`kOptimizationBarrier` nodes or `kParameter`
// leaves, so relayed control edges survive `TupleSimplifier` and `HloDCE`
// without pinning dead transparent nodes.
std::vector<HloInstruction*> CollectTokenProducers(HloInstruction* arg) {
  std::vector<HloInstruction*> worklist = {arg};
  std::vector<HloInstruction*> producers;
  absl::flat_hash_set<HloInstruction*> visited;
  absl::flat_hash_set<HloInstruction*> seen_producers;
  auto add_producer = [&](HloInstruction* producer) {
    if (seen_producers.insert(producer).second) {
      producers.push_back(producer);
    }
  };
  std::vector<HloInstruction*> stepped_control_preds;
  for (size_t i = 0; i < worklist.size(); ++i) {
    stepped_control_preds.clear();
    HloInstruction* curr =
        UnwrapTupleChain(worklist[i], &stepped_control_preds);
    for (HloInstruction* pred : stepped_control_preds) {
      add_producer(pred);
    }
    if (!visited.insert(curr).second) {
      continue;
    }
    if (curr->opcode() == HloOpcode::kTuple) {
      for (HloInstruction* pred : curr->control_predecessors()) {
        add_producer(pred);
      }
      for (HloInstruction* operand : curr->operands()) {
        if (ShapeUtil::HasPrimitiveType(operand->shape(), TOKEN)) {
          worklist.push_back(operand);
        }
      }
      continue;
    }
    if (curr->opcode() == HloOpcode::kParameter) {
      for (HloInstruction* pred : curr->control_predecessors()) {
        add_producer(pred);
      }
      continue;
    }
    add_producer(curr);
  }
  return producers;
}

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
    std::vector<HloInstruction*> user_targets;
    bool user_targets_computed = false;
    auto get_user_targets = [&]() -> const std::vector<HloInstruction*>& {
      if (!user_targets_computed) {
        user_targets = CollectControlRelayTargets(inst->users());
        user_targets_computed = true;
      }
      return user_targets;
    };
    if (!inst->control_predecessors().empty()) {
      for (HloInstruction* predecessor : inst->control_predecessors()) {
        for (HloInstruction* target : get_user_targets()) {
          ABSL_RETURN_IF_ERROR(predecessor->AddControlDependencyTo(target));
        }
        for (HloInstruction* target : successor_targets) {
          ABSL_RETURN_IF_ERROR(predecessor->AddControlDependencyTo(target));
        }
      }
    }

    // When a tuple barrier bundles token(s) (e.g. `opt-barrier((bufs, tok))`),
    // relay each token producer as a one-sided (`token -> downstream`, not
    // `tensor -> token consumer`) control dependency onto output users and
    // control successors that do not already have a direct data dependency on
    // it, so subsequent TupleSimplifier, HloDCE, and scheduling passes preserve
    // the token's ordering after the barrier is removed. Simplifiable `ROOT`
    // `kGetTupleElement` users are intentionally skipped (no downstream
    // consumer; avoids cycling back onto the ancestor).
    if (arg->shape().IsTuple() &&
        ShapeUtil::HasPrimitiveType(arg->shape(), TOKEN)) {
      std::vector<HloInstruction*> token_producers = CollectTokenProducers(arg);
      std::erase(token_producers, arg);
      if (!token_producers.empty()) {
        const std::vector<HloInstruction*>& targets = get_user_targets();
        absl::flat_hash_set<HloInstruction*> seen_targets(targets.begin(),
                                                          targets.end());
        std::vector<HloInstruction*> token_targets = targets;
        for (HloInstruction* target : successor_targets) {
          if (seen_targets.insert(target).second) {
            token_targets.push_back(target);
          }
        }
        absl::flat_hash_set<HloInstruction*> unwrapped_operands;
        for (HloInstruction* target : token_targets) {
          unwrapped_operands.clear();
          for (HloInstruction* op : target->operands()) {
            unwrapped_operands.insert(UnwrapTupleChain(op));
          }
          for (HloInstruction* producer : token_producers) {
            if (target == producer || unwrapped_operands.contains(producer)) {
              continue;
            }
            ABSL_RETURN_IF_ERROR(producer->AddControlDependencyTo(target));
          }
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
