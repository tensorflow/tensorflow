/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/hlo/transforms/copy_insertion.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/frontend_attributes.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/analysis/hlo_operand_index.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/ir/ptrvec.h"
#include "xla/hlo/transforms/copy_removal.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"
#include "xla/service/call_graph.h"
#include "xla/service/dump.h"
#include "xla/service/hlo_buffer.h"
#include "xla/service/hlo_value.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_tree.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"

namespace xla {
namespace {

bool IsReadonlyEntryParameterValue(const HloValue& value) {
  const HloComputation* computation = value.defining_instruction()->parent();
  return value.defining_instruction()->opcode() == HloOpcode::kParameter &&
         computation == computation->parent()->entry_computation() &&
         !computation->parent()->input_output_alias_config().ParameterHasAlias(
             value.defining_instruction()->parameter_number(), value.index());
}

bool IsConstantValue(const HloValue& value) {
  return value.defining_instruction()->opcode() == HloOpcode::kConstant;
}

bool ValueIsReadOnly(const HloValue& value) {
  return IsConstantValue(value) || IsReadonlyEntryParameterValue(value);
}

// Data structure describing the action which should be taken on parts of a
// computation buffers, with respect to the adding of special case copies.
struct SpecialCaseCopyPolicy {
  // Insert a copy if the same buffer is found at multiple indices within the
  // output tuple.
  bool copy_root_replicated_buffers = false;
  // If true, insert a copy if a buffer coming from a constant or a parameter
  // is found within the output tuple.
  bool copy_parameters_and_constants = false;
};

// Returns true if any conditional instruction calling `node` defines a new Phi
// value at `index`. If the conditional simply passes through reaching values at
// `index` without merging, no replicated root copies are needed.
bool ShouldCopyConditionalRootAt(const CallGraphNode& node,
                                 const HloAliasAnalysis& alias_analysis,
                                 const ShapeIndex& index) {
  const HloDataflowAnalysis& dataflow = alias_analysis.dataflow_analysis();
  for (const CallSite& caller_callsite : node.caller_callsites()) {
    if (caller_callsite.instruction()->opcode() == HloOpcode::kConditional) {
      if (!ShapeUtil::IndexIsValid(caller_callsite.instruction()->shape(),
                                   index)) {
        return true;  // Conservatively copy if index is out of bounds.
      }
      const HloValueSet& value_set =
          dataflow.GetValueSet(caller_callsite.instruction(), index);
      if (absl::c_any_of(value_set.values(), [](const HloValue* value) {
            return value->is_phi();
          })) {
        return true;
      }
    }
  }
  return false;
}

SpecialCaseCopyPolicy GetSpecialCaseCopyPolicy(const CallGraphNode& node,
                                               HloModule* module,
                                               HloComputation* computation) {
  SpecialCaseCopyPolicy policy;
  if (computation == module->entry_computation()) {
    policy.copy_parameters_and_constants = true;
    policy.copy_root_replicated_buffers = true;
  }
  return policy;
}

bool ShouldCopyRootValue(const HloValue& value,
                         const SpecialCaseCopyPolicy& policy) {
  if (policy.copy_parameters_and_constants) {
    return ValueIsReadOnly(value);
  }
  return false;
}

bool IsWhileLoopCopyDisabled(const HloInstruction* instruction,
                             const CallGraph& call_graph) {
  if (instruction == nullptr || instruction->parent() == nullptr) {
    return false;
  }
  absl::flat_hash_set<const HloComputation*> visited;
  std::vector<const HloComputation*> worklist = {instruction->parent()};
  while (!worklist.empty()) {
    const HloComputation* curr = worklist.back();
    worklist.pop_back();
    if (!visited.insert(curr).second) {
      continue;
    }
    const CallGraphNode& node = call_graph.GetNode(curr);
    for (const CallSite& callsite : node.caller_callsites()) {
      const HloInstruction* caller = callsite.instruction();
      if (caller != nullptr && caller->opcode() == HloOpcode::kWhile &&
          frontend::HasDisableWhileLoopCopiesAttr(caller)) {
        return true;
      }
      if (caller != nullptr && caller->parent() != nullptr) {
        worklist.push_back(caller->parent());
      }
    }
  }
  return false;
}

// Deep copy the given instructions 'from' and 'to' at the ShapeIndexes given in
// 'indices_to_copy'. Add control edges from the respective kCopy instructions
// in deep copy of 'from' to the respective kCopy instruction in the deep copy
// of 'to'. These control edges are necessary to prevent live range interference
// between the kCopy instructions in the deep copy of 'from' and the kCopy
// instructions in the deep copy of 'to'.
//
// Requirements: 'from' and 'to' must have compatible shapes.
//
// For example, suppose 'from' and 'to' are two-element tuples where index 0 is
// the only index to copy. Prior to deep-copying we have:
//
//
//       'from'
//          |
//         ...
//          |
//        'to'
//
// DeepCopyAndAddControlEdges produces:
//
//       'from'
//        /   \
//      GTE   GTE
//       |     |
//     Copy    |
//    /   \   /
//   |    Tuple
//   |      |
//  ctrl   ...
//  edge    |
//   |      |
//   |    'to'
//   |    /   \
//   |  GTE   GTE
//    \  |     |
//     Copy    |
//        \   /
//        Tuple
//
bool IsCopyableScalar(const Shape& shape) {
  return shape.IsArrayExcludingBuffer() && ShapeUtil::IsScalar(shape);
}

// Deep copies only subtrees with a copyable array leaf marked true, returning
// untouched tuples directly so empty-tuple async slots are not split.
HloInstruction* DeepCopySelectedSubtrees(
    HloInstruction* instruction, const ShapeTree<bool>& indices_to_copy,
    ShapeTree<HloInstruction*>* copies_added = nullptr) {
  ShapeTree<bool> has_copy(indices_to_copy.shape(), false);
  for (const auto& [leaf_idx, should_copy] : indices_to_copy.leaves()) {
    if (!should_copy ||
        !ShapeUtil::GetSubshape(indices_to_copy.shape(), leaf_idx)
             .IsArrayExcludingBuffer()) {
      continue;
    }
    for (size_t len = 0; len <= leaf_idx.size(); ++len) {
      *has_copy.mutable_element(
          ShapeIndex(leaf_idx.begin(), leaf_idx.begin() + len)) = true;
    }
  }
  HloComputation* comp = instruction->parent();
  ShapeIndex idx;
  auto recurse = [&](auto& self, HloInstruction* curr) -> HloInstruction* {
    if (!has_copy.element(idx)) {
      return curr;
    }
    if (curr->shape().IsTuple()) {
      std::vector<HloInstruction*> elems;
      for (int64_t i = 0; i < ShapeUtil::TupleElementCount(curr->shape());
           ++i) {
        idx.push_back(i);
        elems.push_back(self(
            self,
            comp->AddInstruction(HloInstruction::CreateGetTupleElement(
                ShapeUtil::GetTupleElementShape(curr->shape(), i), curr, i))));
        idx.pop_back();
      }
      return comp->AddInstruction(HloInstruction::CreateTuple(elems));
    }
    HloInstruction* copy = comp->AddInstruction(
        HloInstruction::CreateUnary(curr->shape(), HloOpcode::kCopy, curr));
    if (copies_added != nullptr) {
      *copies_added->mutable_element(idx) = copy;
    }
    return copy;
  };
  return recurse(recurse, instruction);
}

absl::StatusOr<std::pair<HloInstruction*, HloInstruction*>>
DeepCopyAndAddControlEdges(HloInstruction* from, HloInstruction* to,
                           const ShapeTree<bool>& indices_to_copy) {
  DCHECK(ShapeUtil::Compatible(from->shape(), to->shape()));
  // to/from_copy_tree hold the kCopy instruction produces by the deep
  // copies. Elements which are not copied (indices_to_copy.element(index) ==
  // false) have nullptr at that index.
  ShapeTree<HloInstruction*> from_copy_tree(from->shape(),
                                            /*init_value=*/nullptr);
  HloInstruction* from_deep_copy =
      DeepCopySelectedSubtrees(from, indices_to_copy, &from_copy_tree);

  ShapeTree<HloInstruction*> to_copy_tree(to->shape(), /*init_value=*/nullptr);
  HloInstruction* to_deep_copy =
      DeepCopySelectedSubtrees(to, indices_to_copy, &to_copy_tree);

  // Add control edges between the respective kCopy instructions.
  for (const auto& pair : from_copy_tree) {
    const ShapeIndex& index = pair.first;
    HloInstruction* from_copy = pair.second;
    HloInstruction* to_copy = to_copy_tree.element(index);
    if (from_copy == nullptr) {
      TF_RET_CHECK(to_copy == nullptr);
      continue;
    }
    TF_RET_CHECK(to_copy != nullptr);
    ABSL_RETURN_IF_ERROR(from_copy->AddControlDependencyTo(to_copy));
  }

  return std::make_pair(from_deep_copy, to_deep_copy);
}

// Returns whether the instruction is an asynchronous operation that produces
// implicit non-copyable values. The whole result of the instruction is
// considered as non-copyable for the purpose of copy insertion.
//
// TODO(bixia): May consider migrating these ops to use explicit buffer types.
bool IsImplicitNonCopyable(const HloInstruction* instruction) {
  // Currently, the verifier only allows the pipelining of Send/Recv. As such,
  // here we only handle the ops allowed by
  // HloDataflowAnalysis::IsAsynchronousOperationStart that pass through its
  // operand for now. For the ops that don't pass through its operand, we need
  // to add a copy of its operand for the straight line case in order to allow
  // all ops in HloDataflowAnalysis::IsAsynchronousOperationStart.
  //
  // TODO(bixia): Handle ops that may modify its operand and add kCopyStart
  // here.
  HloOpcode opcode = instruction->opcode();
  return opcode == HloOpcode::kSend || opcode == HloOpcode::kRecv ||
         opcode == HloOpcode::kCopyStart;
}

// Returns whether the instruction produces explicit buffer values or uses
// explicit buffer values.
bool IsExplicitNonCopyable(const HloInstruction* instruction) {
  auto has_buffer = [](const Shape& shape) {
    bool has_buffer = false;
    ShapeUtil::ForEachSubshape(
        shape, [&](const Shape& subshape, const ShapeIndex& index) {
          if (subshape.IsBuffer()) {
            has_buffer = true;
          }
        });
    return has_buffer;
  };
  if (has_buffer(instruction->shape())) {
    return true;
  }
  for (auto* operand : instruction->operands()) {
    if (has_buffer(operand->shape())) {
      return true;
    }
  }
  return false;
}

// Returns true if the instruction produces non-copyable results.
bool IsNonCopyable(const HloInstruction* instruction) {
  return IsImplicitNonCopyable(instruction) ||
         IsExplicitNonCopyable(instruction);
}

// Returns true if the value at the given index in the while init is a
// non-copyable value produced by and implicit or explicit non-copyable
// instruction.
bool IsNonCopyableInWhileInit(const HloInstruction* while_init,
                              const ShapeIndex& index) {
  // Handle explicit non-copyable values, that is, explicit buffers.
  bool non_copyable = false;
  ShapeUtil::ForEachSubshape(
      ShapeUtil::GetSubshape(while_init->shape(), index),
      [&](const Shape& subshape, const ShapeIndex& /*index*/) {
        if (subshape.IsBuffer()) {
          non_copyable = true;
        }
      });
  if (non_copyable) {
    return true;
  }

  if (index.empty()) {
    return false;
  }
  int64_t i = index.front();
  return i < while_init->operand_count() &&
         IsImplicitNonCopyable(while_init->operand(i));
}

// Compute the indices of the loop state which need copies in order to avoid
// live range interference. Generally, an element in the loop state does not
// need to be copied if the element is passed through transparently through the
// body.
//
// Returns whether any indices need to be copied.
bool IndicesToCopyForWhile(const HloDataflowAnalysis& dataflow,
                           const HloInstruction* xla_while,
                           ShapeTree<bool>* indices_to_copy) {
  DCHECK(ShapeUtil::Compatible(indices_to_copy->shape(), xla_while->shape()));

  bool any_copies = false;
  const HloInstruction* init = xla_while->operand(0);
  for (auto& pair : *indices_to_copy) {
    const ShapeIndex& index = pair.first;
    bool& should_copy = pair.second;
    if (IsNonCopyableInWhileInit(init, index)) {
      // Do not copy non-copyable values, instead, we will add copies for
      // transitioning into and out of non-copyable values.
      should_copy = false;
      continue;
    }
    if (dataflow.GetValueSet(init, index).values().size() > 1 ||
        dataflow.GetValueSet(xla_while, index).values().size() > 1) {
      // If there is any ambiguity, then loop state must be copied.
      should_copy = true;
    } else {
      // If the output of the while instruction is not the same as the init
      // value of the while, then this element is not passed through the body
      // transparently and must be copied.
      should_copy = dataflow.GetUniqueValueAt(xla_while, index) !=
                    dataflow.GetUniqueValueAt(init, index);
    }
    any_copies |= should_copy;
  }
  return any_copies;
}

// Compute the indices of the conditional outputs which need copies. Umambiguous
// buffers(buffer with only one value) don't need copies.
bool IndicesToCopyForConditional(const HloDataflowAnalysis& dataflow,
                                 const HloInstruction* xla_conditional,
                                 ShapeTree<bool>* indices_to_copy) {
  DCHECK(ShapeUtil::Compatible(indices_to_copy->shape(),
                               xla_conditional->shape()));

  bool any_copies = false;
  for (auto& pair : *indices_to_copy) {
    const ShapeIndex& index = pair.first;
    bool& should_copy = pair.second;

    CHECK_EQ(dataflow.GetValueSet(xla_conditional, index).values().size(), 1);

    auto value = dataflow.GetValueSet(xla_conditional, index).values()[0];
    // The conditional must be copied if the value is a phi.
    should_copy =
        value->is_phi() && value->defining_instruction() == xla_conditional;
    any_copies |= should_copy;
  }
  return any_copies;
}

// Add kCopy instructions around the given kWhile instruction to eliminate any
// possible live range interference of HLO values assuming a dependency-based
// ordering. Copies are added conservatively. There  likely are copies which are
// not strictly necessary, but they are removed later in the pass via
// RemoveUnnecessaryCopies.
//
// Elements (each ShapeIndex) in the loop state are considered independently.  A
// copy is added to each element of the loop state which is modified in the
// while body. For each such element, a total of three kCopy instructions are
// added at following locations:
//
//   (1) The init value is copied before the kWhile instruction. Before:
//
//           (Init)
//             |
//           kWhile
//             |
//            ...
//
//       After:
//
//           (Init)
//             |
//           kCopy
//             |
//           kWhile
//             |
//            ...
//
//       This copy is necessary in case the init value is simultaneously live
//       with the kWhile.
//
//   (2) Copies are added to the parameter and root of the while body
//       computation. Before:
//
//           kParameter
//               |
//              ...
//               |
//           (body root)
//
//       After:
//
//           kParameter
//               |
//             kCopy ----------+
//               |             |
//              ...           ctrl
//               |            edge
//           (body root)       |
//               |             |
//             kCopy <---------+
//
//       The root kCopy becomes the new root of the computation. Both copies are
//       necessary to any potential interference between the parameter value and
//       the root value. The control edge prevents potential interference
//       between the copies themselves.
//
// If the loop state is a tuple then the above kCopy instructions are a deep
// copy constructed of kCopy, kGetTupleElement, and kTuple instruction as
// constructed by HloInstruction::DeepCopyInstruction.
bool IsAsyncOperationStateDefinition(const HloInstruction* instruction) {
  return HloDataflowAnalysis::IsAsynchronousOperationStart(
             instruction->opcode()) ||
         instruction->opcode() == HloOpcode::kAsyncUpdate;
}

bool IsAsyncOperationStateConsumer(const HloInstruction* instruction) {
  return HloDataflowAnalysis::IsAsynchronousOperationDone(
             instruction->opcode()) ||
         instruction->opcode() == HloOpcode::kAsyncUpdate;
}

bool IsAsyncPassthrough(const HloInstruction* instruction) {
  return instruction->opcode() == HloOpcode::kOptimizationBarrier ||
         instruction->opcode() == HloOpcode::kCopy ||
         instruction->opcode() == HloOpcode::kAddDependency ||
         instruction->opcode() == HloOpcode::kBitcast ||
         instruction->IsAllowedAsyncIntermediaryCustomCall();
}

bool HasValidRevIndex(const Shape& shape, const ShapeIndex& rev_idx) {
  return ShapeUtil::IndexIsValid(shape,
                                 ShapeIndex(rev_idx.rbegin(), rev_idx.rend()));
}

// Walks backward through allowed async intermediaries to collect reaching async
// start/update ops at `(root, idx)`, skipping `skip_body`. Walking the graph
// directly avoids treating completed `all-reduce-done` values (which forward
// `all-reduce-start`'s HloValue) as in-flight async ops.
std::vector<HloInstruction*> CollectAsyncProducers(
    HloInstruction* root, const ShapeIndex& idx,
    const HloComputation* skip_body) {
  std::vector<std::pair<HloInstruction*, ShapeIndex>> work = {
      {root, ShapeIndex(idx.rbegin(), idx.rend())}};
  absl::flat_hash_set<std::pair<const HloInstruction*, ShapeIndex>> visited;
  std::vector<HloInstruction*> defs;
  auto push_while = [&](HloInstruction* w, const ShapeIndex& cur_idx) {
    work.emplace_back(w->mutable_operand(0), cur_idx);
    if (w->while_body() != nullptr && w->while_body() != skip_body) {
      work.emplace_back(w->while_body()->root_instruction(), cur_idx);
    }
  };
  for (size_t i = 0; i < work.size(); ++i) {
    auto [cur, cur_idx] = work[i];
    if (cur == nullptr || !visited.emplace(cur, cur_idx).second) {
      continue;
    }
    if (cur_idx.empty() && IsAsyncOperationStateDefinition(cur)) {
      if (!absl::c_linear_search(defs, cur)) {
        defs.push_back(cur);
      }
      continue;
    }
    switch (cur->opcode()) {
      case HloOpcode::kTuple:
        if (!cur_idx.empty() && cur_idx.back() < cur->operand_count()) {
          int64_t slot = cur_idx.back();
          cur_idx.pop_back();
          work.emplace_back(cur->mutable_operand(slot), std::move(cur_idx));
        }
        break;
      case HloOpcode::kGetTupleElement:
        cur_idx.push_back(cur->tuple_index());
        work.emplace_back(cur->mutable_operand(0), std::move(cur_idx));
        break;
      case HloOpcode::kWhile:
        push_while(cur, cur_idx);
        break;
      case HloOpcode::kConditional:
        for (HloComputation* b : cur->branch_computations()) {
          work.emplace_back(b->root_instruction(), cur_idx);
        }
        break;
      case HloOpcode::kCall:
        work.emplace_back(cur->to_apply()->root_instruction(),
                          std::move(cur_idx));
        break;
      case HloOpcode::kParameter: {
        HloComputation* comp = cur->parent();
        auto callers = comp->caller_instructions();
        HloInstruction* caller =
            callers.size() == 1 ? callers.front() : nullptr;
        if (caller == nullptr) {
          break;
        }
        if (caller->opcode() == HloOpcode::kWhile) {
          push_while(caller, cur_idx);
        } else if (caller->opcode() == HloOpcode::kCall) {
          work.emplace_back(caller->mutable_operand(cur->parameter_number()),
                            std::move(cur_idx));
        } else if (caller->opcode() == HloOpcode::kConditional) {
          for (int j = 0; j < caller->branch_count(); ++j) {
            if (caller->branch_computation(j) == comp) {
              work.emplace_back(caller->mutable_operand(j + 1), cur_idx);
            }
          }
        }
        break;
      }
      default:
        if (IsAsyncPassthrough(cur) && cur->operand_count() > 0 &&
            HasValidRevIndex(cur->operand(0)->shape(), cur_idx)) {
          work.emplace_back(cur->mutable_operand(0), std::move(cur_idx));
        }
        break;
    }
  }
  return defs;
}

// Walks forward through allowed async intermediaries in the same computation to
// check if `(root, idx)` feeds operand 0 of an async done/update op.
bool HasAsyncConsumer(const HloInstruction* root, const ShapeIndex& idx) {
  std::vector<std::pair<const HloInstruction*, ShapeIndex>> work = {
      {root, ShapeIndex(idx.rbegin(), idx.rend())}};
  absl::flat_hash_set<std::pair<const HloInstruction*, ShapeIndex>> visited;
  for (size_t i = 0; i < work.size(); ++i) {
    auto [cur, cur_idx] = work[i];
    if (cur == nullptr || !visited.emplace(cur, cur_idx).second) {
      continue;
    }
    for (const HloInstruction* user : cur->users()) {
      if (user->opcode() == HloOpcode::kTuple) {
        for (int64_t k = 0; k < user->operand_count(); ++k) {
          if (user->operand(k) == cur) {
            ShapeIndex next = cur_idx;
            next.push_back(k);
            work.emplace_back(user, std::move(next));
          }
        }
      } else if (user->operand_count() > 0 && user->operand(0) == cur) {
        if (user->opcode() == HloOpcode::kGetTupleElement && !cur_idx.empty() &&
            user->tuple_index() == cur_idx.back()) {
          ShapeIndex next = cur_idx;
          next.pop_back();
          work.emplace_back(user, std::move(next));
        } else if (cur_idx.empty() && IsAsyncOperationStateConsumer(user)) {
          return true;
        } else if (user->opcode() != HloOpcode::kWhile &&
                   IsAsyncPassthrough(user) &&
                   HasValidRevIndex(user->shape(), cur_idx)) {
          work.emplace_back(user, cur_idx);
        }
      }
    }
  }
  return false;
}

bool IsDisjointInPlaceWhileTupleIndex(const HloInstruction* while_instr,
                                      const ShapeIndex& index) {
  if (!frontend::HasDisableWhileLoopCopiesAttr(while_instr) || index.empty()) {
    return false;
  }
  int64_t tuple_idx = index[0];
  const HloComputation* while_body = while_instr->while_body();
  if (while_body == nullptr || while_body->num_parameters() == 0) {
    return false;
  }
  const HloInstruction* while_param = while_body->parameter_instruction(0);

  const HloInstruction* param_gte = nullptr;
  for (const HloInstruction* user : while_param->users()) {
    if (user->opcode() == HloOpcode::kGetTupleElement &&
        user->tuple_index() == tuple_idx) {
      param_gte = user;
      break;
    }
  }
  if (param_gte == nullptr) {
    return false;
  }

  auto is_transparent_wrapper = [](const HloInstruction* instr) {
    return instr->opcode() == HloOpcode::kBitcast ||
           instr->opcode() == HloOpcode::kBitcastConvert ||
           instr->opcode() == HloOpcode::kReshape ||
           instr->opcode() == HloOpcode::kCopy ||
           (instr->opcode() == HloOpcode::kCustomCall &&
            instr->operand_count() == 1);
  };

  // Ensure param_gte has no competing readers inside the loop body unless the
  // loop is explicitly annotated as disjoint.
  const HloInstruction* single_reader = param_gte;
  while (single_reader->user_count() == 1 &&
         is_transparent_wrapper(single_reader->users()[0])) {
    single_reader = single_reader->users()[0];
  }
  if (single_reader->user_count() != 1 &&
      !frontend::HasDisjointReadWriteRegionsAttr(while_instr)) {
    return false;
  }

  const HloInstruction* root = while_body->root_instruction();
  if (root == nullptr || root->opcode() != HloOpcode::kTuple ||
      tuple_idx >= root->operand_count()) {
    return false;
  }
  const HloInstruction* root_elem = root->operand(tuple_idx);
  while (is_transparent_wrapper(root_elem)) {
    root_elem = root_elem->operand(0);
  }

  bool saw_dus = false;
  const HloInstruction* curr = root_elem;
  while (curr != nullptr && curr != single_reader && curr != param_gte) {
    const HloInstruction* next = nullptr;
    if (curr->opcode() == HloOpcode::kDynamicUpdateSlice) {
      if (!frontend::HasDisjointReadWriteRegionsAttr(curr) &&
          !frontend::HasDisjointReadWriteRegionsAttr(while_instr)) {
        return false;
      }
      saw_dus = true;
      next = curr->operand(0);
    } else if (curr->IsAsynchronous() &&
               curr->async_wrapped_opcode() == HloOpcode::kDynamicUpdateSlice) {
      const HloInstruction* async_start = nullptr;
      if (curr->opcode() == HloOpcode::kAsyncDone) {
        async_start = curr->operand(0);
      } else if (curr->opcode() == HloOpcode::kAsyncStart) {
        async_start = curr;
      }
      if (async_start == nullptr || async_start->operand_count() == 0) {
        return false;
      }
      if (!frontend::HasDisjointReadWriteRegionsAttr(curr) &&
          !frontend::HasDisjointReadWriteRegionsAttr(async_start) &&
          !frontend::HasDisjointReadWriteRegionsAttr(while_instr)) {
        return false;
      }
      saw_dus = true;
      next = async_start->operand(0);
    } else if (is_transparent_wrapper(curr)) {
      next = curr->operand(0);
    } else {
      return false;
    }
    while (next != nullptr && is_transparent_wrapper(next)) {
      next = next->operand(0);
    }
    curr = next;
  }
  return saw_dus && (curr == single_reader || curr == param_gte);
}

struct PrologueOperandCopies {
  std::vector<std::pair<HloInstruction*, int64_t>> order;
  absl::flat_hash_map<std::pair<HloInstruction*, int64_t>, ShapeTree<bool>>
      indices;
};

// Maps a modified scalar subindex `sub` inside reaching prologue async ops back
// to `(operand_number, op_sub)` so copies happen before the start op.
void RecordPrologueScalarCopy(const HloComputation* skip_body,
                              std::vector<HloInstruction*> work,
                              const ShapeIndex& sub,
                              PrologueOperandCopies& copies) {
  if (sub.empty()) {
    return;
  }
  absl::flat_hash_set<const HloInstruction*> visited;
  for (size_t wi = 0; wi < work.size(); ++wi) {
    HloInstruction* s = work[wi];
    if (!visited.insert(s).second || s->operand_count() == 0) {
      continue;
    }
    int64_t op_num = -1;
    int64_t prefix = 1;
    const HloOpcode opc = s->opcode();
    if (opc == HloOpcode::kCopyStart && sub[0] == 1) {
      op_num = 0;
    } else if (sub[0] == 0 && opc == HloOpcode::kAsyncUpdate &&
               sub.size() >= 2) {
      const Shape& prev = s->operand(0)->shape();
      if (!prev.IsTuple() || ShapeUtil::TupleElementCount(prev) < 1 ||
          !prev.tuple_shapes(0).IsTuple()) {
        continue;
      }
      const int64_t prev_bound =
          ShapeUtil::TupleElementCount(prev.tuple_shapes(0));
      if (sub[1] >= prev_bound) {
        op_num = 1 + sub[1] - prev_bound;
        prefix = 2;
      } else {
        auto prev_defs =
            CollectAsyncProducers(s->mutable_operand(0), {}, skip_body);
        work.insert(work.end(), prev_defs.begin(), prev_defs.end());
        continue;
      }
    } else if (sub[0] == 0 &&
               (opc == HloOpcode::kSend ||
                ((opc == HloOpcode::kAllGatherStart ||
                  opc == HloOpcode::kCollectivePermuteStart) &&
                 (s->operand_count() == 1 ||
                  (opc == HloOpcode::kCollectivePermuteStart &&
                   Cast<HloCollectivePermuteInstruction>(s)->inplace()))))) {
      op_num = 0;
    } else if (sub[0] == 0 && sub.size() >= 2 &&
               (opc == HloOpcode::kAsyncStart ||
                opc == HloOpcode::kAllGatherStart ||
                opc == HloOpcode::kCollectivePermuteStart)) {
      op_num = sub[1];
      prefix = 2;
    }
    if (op_num < 0 || op_num >= s->operand_count()) {
      continue;
    }
    ShapeIndex op_sub(sub.begin() + prefix, sub.end());
    const Shape& op_shape = s->operand(op_num)->shape();
    if (!ShapeUtil::IndexIsValid(op_shape, op_sub) ||
        !IsCopyableScalar(ShapeUtil::GetSubshape(op_shape, op_sub))) {
      continue;
    }
    auto [it, inserted] =
        copies.indices.try_emplace({s, op_num}, op_shape, false);
    if (inserted) {
      copies.order.emplace_back(s, op_num);
    }
    *it->second.mutable_element(op_sub) = true;
  }
}

struct DisabledWhileCopyPlan {
  ShapeTree<bool> init_indices_to_copy;
  ShapeTree<bool> body_indices_to_copy;
  PrologueOperandCopies prologue_copies;
};

// Only such whiles make AddCopiesForWhile read HloBuffers.
// LINT.IfChange(disabled_copies_prescan)
std::vector<HloInstruction*> CollectWhilesWithDisabledCopies(
    const HloModule& module) {
  std::vector<HloInstruction*> whiles;
  for (HloComputation* computation : module.computations()) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kWhile &&
          frontend::HasDisableWhileLoopCopiesAttr(instruction)) {
        whiles.push_back(instruction);
      }
    }
  }
  return whiles;
}
// LINT.ThenChange(:disabled_copies_buffer_reads)

// Computes copy masks and prologue scalar copies on the unmutated graph.
// Returns true for single operand, shape preserving `xla_coloring_hint` custom
// calls without side effects or output to operand aliasing, which forward their
// operand read only and are erased before buffer assignment.
bool IsReadOnlyPassthroughColoringHint(const HloInstruction* inst) {
  if (inst->opcode() != HloOpcode::kCustomCall || inst->operand_count() != 1 ||
      !inst->called_computations().empty() ||
      !inst->has_frontend_attribute("xla_coloring_hint") ||
      !ShapeUtil::Equal(inst->shape(), inst->operand(0)->shape())) {
    return false;
  }
  const auto* cc = Cast<HloCustomCallInstruction>(inst);
  return !cc->custom_call_has_side_effect() &&
         cc->output_to_operand_aliasing().empty();
}

// Resolves `values` through read only passthrough `xla_coloring_hint` custom
// calls, ignoring self phi references for `xla_while` at `full`.
std::vector<const HloValue*> UnwrapPassthroughColoringHintValues(
    const HloDataflowAnalysis& dataflow,
    const std::vector<const HloValue*>& values, const HloInstruction* xla_while,
    const ShapeIndex& full) {
  const HloInstruction* body_param =
      (xla_while->while_body() != nullptr &&
       xla_while->while_body()->num_parameters() > 0)
          ? xla_while->while_body()->parameter_instruction(0)
          : nullptr;
  auto is_self_phi = [&](const HloValue* v) {
    return v->is_phi() && v->defining_index() == full &&
           (v->defining_instruction() == xla_while ||
            v->defining_instruction() == body_param);
  };
  std::vector<const HloValue*> work(values.begin(), values.end());
  absl::flat_hash_set<const HloValue*> visited;
  std::vector<const HloValue*> resolved;
  for (size_t i = 0; i < work.size(); ++i) {
    const HloValue* v = work[i];
    if (!visited.insert(v).second || is_self_phi(v)) {
      continue;
    }
    const HloInstruction* def = v->defining_instruction();
    if (!v->is_phi() && IsReadOnlyPassthroughColoringHint(def)) {
      for (const HloValue* op_val :
           dataflow.GetValueSet(def->operand(0), v->defining_index())
               .values()) {
        work.push_back(op_val);
      }
    } else {
      resolved.push_back(v);
    }
  }
  return resolved;
}

DisabledWhileCopyPlan PlanCopiesForDisabledWhile(
    const HloDataflowAnalysis& dataflow, const HloAliasAnalysis* alias_analysis,
    HloInstruction* xla_while) {
  DisabledWhileCopyPlan plan{ShapeTree<bool>(xla_while->shape()),
                             ShapeTree<bool>(xla_while->shape()),
                             {}};
  IndicesToCopyForWhile(dataflow, xla_while, &plan.init_indices_to_copy);
  plan.body_indices_to_copy = plan.init_indices_to_copy;

  HloInstruction* while_init = xla_while->mutable_operand(0);
  HloComputation* while_body = xla_while->while_body();
  ShapeTree<bool> is_async_pipelined(xla_while->shape(), false);
  absl::flat_hash_set<const HloBuffer*> modified_async_buffers;
  ShapeUtil::ForEachSubshape(
      xla_while->shape(), [&](const Shape& subshape, const ShapeIndex& p) {
        if ((!subshape.IsTuple() && !subshape.IsArrayExcludingBuffer()) ||
            is_async_pipelined.element(p)) {
          return;
        }
        auto init_defs = CollectAsyncProducers(while_init, p, while_body);
        const bool is_async =
            !init_defs.empty() ||
            (while_body != nullptr &&
             (!CollectAsyncProducers(while_body->root_instruction(), p, nullptr)
                   .empty() ||
              (while_body->num_parameters() > 0 &&
               HasAsyncConsumer(while_body->parameter_instruction(0), p)))) ||
            HasAsyncConsumer(xla_while, p);
        if (!is_async) {
          return;
        }
        ShapeUtil::ForEachSubshape(subshape, [&](const Shape& leaf,
                                                 const ShapeIndex& sub) {
          ShapeIndex full = p;
          full.insert(full.end(), sub.begin(), sub.end());
          *is_async_pipelined.mutable_element(full) = true;
          *plan.body_indices_to_copy.mutable_element(full) = false;
          // Keep scalar init copies only for pure non-async placeholders;
          // live async handles (including mixed phis) stay uncopied before
          // `*-done`.
          if (IsCopyableScalar(leaf) && init_defs.empty()) {
            return;
          }
          if (leaf.IsArrayExcludingBuffer()) {
            const auto& iv = dataflow.GetValueSet(while_init, full).values();
            const auto& wv = dataflow.GetValueSet(xla_while, full).values();
            bool is_invariant =
                iv.size() == 1 && wv.size() == 1 && iv[0] == wv[0];
            std::vector<const HloValue*> unwrapped_init;
            if (!is_invariant && while_body != nullptr) {
              unwrapped_init = UnwrapPassthroughColoringHintValues(
                  dataflow, iv, xla_while, full);
              if (unwrapped_init.size() == 1) {
                const HloValue* init_val = unwrapped_init.front();
                const auto& bv =
                    dataflow.GetValueSet(while_body->root_instruction(), full)
                        .values();
                if (!bv.empty()) {
                  auto unwrapped_body = UnwrapPassthroughColoringHintValues(
                      dataflow, bv, xla_while, full);
                  is_invariant = absl::c_all_of(
                      unwrapped_body,
                      [&](const HloValue* v) { return v == init_val; });
                }
              }
            }
            if (!is_invariant) {
              if (!init_defs.empty() && IsCopyableScalar(leaf)) {
                RecordPrologueScalarCopy(while_body, init_defs, sub,
                                         plan.prologue_copies);
              }
              for (const HloBuffer* b :
                   alias_analysis->ComputeBuffersAt(while_init, full)) {
                modified_async_buffers.insert(b);
              }
              for (const HloValue* v : unwrapped_init) {
                for (const HloBuffer* b : alias_analysis->ComputeBuffersAt(
                         v->defining_instruction(), v->defining_index())) {
                  modified_async_buffers.insert(b);
                }
              }
            }
          }
          *plan.init_indices_to_copy.mutable_element(full) = false;
        });
      });

  for (auto& [index, copy_body] : plan.body_indices_to_copy) {
    if (is_async_pipelined.element(index)) {
      continue;
    }
    if (IsDisjointInPlaceWhileTupleIndex(xla_while, index)) {
      copy_body = false;
      *plan.init_indices_to_copy.mutable_element(index) = false;
    } else if (IsCopyableScalar(
                   ShapeUtil::GetSubshape(xla_while->shape(), index))) {
      copy_body = false;
    }
  }
  if (while_init->shape().IsTuple()) {
    absl::flat_hash_set<const HloBuffer*> seen_buffers;
    ShapeUtil::ForEachSubshape(
        while_init->shape(),
        [&](const Shape& subshape, const ShapeIndex& index) {
          if (!subshape.IsArrayExcludingBuffer() || index.empty() ||
              plan.init_indices_to_copy.element(index) ||
              is_async_pipelined.element(index)) {
            return;
          }
          const bool is_disjoint =
              IsDisjointInPlaceWhileTupleIndex(xla_while, index);
          for (const HloBuffer* buffer :
               alias_analysis->ComputeBuffersAt(while_init, index)) {
            if (!seen_buffers.insert(buffer).second ||
                (!is_disjoint && modified_async_buffers.contains(buffer))) {
              *plan.init_indices_to_copy.mutable_element(index) = true;
              break;
            }
          }
        });
  }
  return plan;
}

absl::Status AddCopiesForWhile(const HloDataflowAnalysis& dataflow,
                               HloInstruction* xla_while,
                               const DisabledWhileCopyPlan* disabled_plan) {
  VLOG(2) << "Adding copies for kWhile instruction " << xla_while->name();
  TF_RET_CHECK(xla_while->opcode() == HloOpcode::kWhile);

  ShapeTree<bool> init_indices_to_copy(xla_while->shape());
  ShapeTree<bool> indices_to_copy(xla_while->shape());
  // LINT.IfChange(disabled_copies_buffer_reads)
  if (frontend::HasDisableWhileLoopCopiesAttr(xla_while)) {
    TF_RET_CHECK(disabled_plan != nullptr);
    // LINT.ThenChange(:disabled_copies_prescan)
    init_indices_to_copy = disabled_plan->init_indices_to_copy;
    indices_to_copy = disabled_plan->body_indices_to_copy;
    for (const auto& [start_op, operand_number] :
         disabled_plan->prologue_copies.order) {
      HloInstruction* op = start_op->mutable_operand(operand_number);
      HloInstruction* op_copy = DeepCopySelectedSubtrees(
          op, disabled_plan->prologue_copies.indices.at(
                  {start_op, operand_number}));
      ABSL_RETURN_IF_ERROR(start_op->ReplaceOperandWith(operand_number, op_copy));
    }
  } else {
    IndicesToCopyForWhile(dataflow, xla_while, &indices_to_copy);
    init_indices_to_copy = indices_to_copy;
  }

  // Deep copy init (returns while_init unchanged when no copyable leaf is set).
  HloInstruction* while_init = xla_while->mutable_operand(0);
  HloInstruction* while_init_copy =
      DeepCopySelectedSubtrees(while_init, init_indices_to_copy);
  if (while_init_copy != while_init) {
    ABSL_RETURN_IF_ERROR(while_init->ReplaceUseWith(xla_while, while_init_copy));
  }

  bool any_copies =
      absl::c_any_of(indices_to_copy.leaves(), [&](const auto& p) {
        return p.second &&
               ShapeUtil::GetSubshape(indices_to_copy.shape(), p.first)
                   .IsArrayExcludingBuffer();
      });
  if (!any_copies) {
    VLOG(2) << "No body copies necessary for kWhile instruction "
            << xla_while->name();
    return absl::OkStatus();
  }

  VLOG(2) << "Adding copies for " << xla_while->name() << " at indices:";
  for (auto& pair : indices_to_copy) {
    if (pair.second) {
      VLOG(2) << "  " << pair.first;
    }
  }

  // Deep copy the parameter and the root. Extend a control edge from the copy
  // of the parameter value to the corresponding copy value of the root.
  HloComputation* body = xla_while->while_body();
  HloInstruction* param = body->parameter_instruction(0);
  HloInstruction* root = body->root_instruction();

  // If param is the root then all indices should have been passed through the
  // while body and we should have returned early above.
  TF_RET_CHECK(param != root);

  // Copy users before making a deep copy of the parameter as the deep copy
  // will create new users of the parameter (eg, the GTE instructions of the
  // deep copy).
  std::vector<HloInstruction*> param_users = param->users();

  ABSL_ASSIGN_OR_RETURN(auto pair,
                   DeepCopyAndAddControlEdges(param, root, indices_to_copy));

  HloInstruction* param_copy = pair.first;
  HloInstruction* root_copy = pair.second;

  ABSL_RETURN_IF_ERROR(param->ReplaceUsesWith(param_users, param_copy));

  body->set_root_instruction(root_copy);
  return absl::OkStatus();
}

// Add copies for the operands of in-place operations. RemoveUnnecessaryCopies
// will remove the unnecessary copies.
absl::Status AddCopiesForInPlaceOperation(HloInstruction* in_place_op,
                                          int64_t operand_number) {
  VLOG(2) << "Adding copies for in-place operation " << in_place_op->name();
  HloInstruction* operand = in_place_op->mutable_operand(operand_number);
  ABSL_ASSIGN_OR_RETURN(HloInstruction * deep_copy,
                   in_place_op->parent()->DeepCopyInstruction(operand));
  ABSL_RETURN_IF_ERROR(
      operand->ReplaceUseWith(in_place_op, operand_number, deep_copy));
  return absl::OkStatus();
}

// Conservatively adds copies before root instruction of entry computation and
// each aliased parameter to resolve interference of aliased input and output
// buffer. We later rely on RemoveUnnecessaryCopies to drop the unnecessary
// ones.
absl::Status AddCopiesForAliasedInputOutputs(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  HloComputation* entry = module->entry_computation();
  if (!HloInstruction::IsThreadIncluded(entry->execution_thread(),
                                        execution_threads)) {
    return absl::OkStatus();
  }
  HloInstruction* root = entry->root_instruction();

  ShapeTree<bool> output_indices_to_copy(root->shape());
  std::vector<std::optional<ShapeTree<HloInstruction*>>> copied_parameters(
      entry->num_parameters());
  bool has_alias = false;
  for (auto* param : entry->parameter_instructions()) {
    bool param_has_alias = false;
    ShapeTree<bool> param_indices_to_copy(param->shape());

    module->input_output_alias_config().ForEachAlias(
        [&](const ShapeIndex& output_index,
            const HloInputOutputAliasConfig::Alias& alias) {
          if (alias.parameter_number == param->parameter_number()) {
            param_has_alias = true;
            *(param_indices_to_copy.mutable_element(alias.parameter_index)) =
                true;
            *(output_indices_to_copy.mutable_element(output_index)) = true;
          }
        });

    if (!param_has_alias) {
      continue;
    }

    TF_RET_CHECK(param->parameter_number() < entry->num_parameters());
    TF_RET_CHECK(!copied_parameters[param->parameter_number()]);

    has_alias = true;
    // Store a snapshot of users before DeepCopyInstruction, as
    // DeepCopyInstruction introduces new users of the instruction.
    std::vector<HloInstruction*> users = param->users();
    ShapeTree<HloInstruction*> param_copy_tree(param->shape(),
                                               /*init_value=*/nullptr);
    ABSL_ASSIGN_OR_RETURN(HloInstruction * copied,
                     entry->DeepCopyInstruction(param, &param_indices_to_copy,
                                                &param_copy_tree));
    if (param == root) {
      entry->set_root_instruction(copied);
      root = copied;
    }
    ABSL_RETURN_IF_ERROR(param->ReplaceUsesWith(users, copied));

    copied_parameters[param->parameter_number()] = param_copy_tree;
  }

  if (!has_alias) {
    return absl::OkStatus();
  }

  // Add copies before root instruction.
  ShapeTree<HloInstruction*> output_copy_tree(root->shape(),
                                              /*init_value=*/nullptr);

  ABSL_ASSIGN_OR_RETURN(HloInstruction * root_copied,
                   root->parent()->DeepCopyInstruction(
                       root, &output_indices_to_copy, &output_copy_tree));

  // Add control dependencies between the input/output copies.
  ABSL_RETURN_IF_ERROR(module->input_output_alias_config().ForEachAliasWithStatus(
      [&](const ShapeIndex& output_index,
          const HloInputOutputAliasConfig::Alias& alias) -> absl::Status {
        if (!copied_parameters[alias.parameter_number]) {
          return absl::OkStatus();
        }
        HloInstruction* from =
            copied_parameters[alias.parameter_number]->element(
                alias.parameter_index);
        HloInstruction* to = output_copy_tree.element(output_index);

        TF_RET_CHECK(from != nullptr);
        TF_RET_CHECK(to != nullptr);
        ABSL_RETURN_IF_ERROR(from->AddControlDependencyTo(to));
        return absl::OkStatus();
      }));

  entry->set_root_instruction(root_copied);

  return absl::OkStatus();
}

// Removes any control dependencies to or from the given instruction.
absl::Status StripControlDependenciesFrom(HloInstruction* instruction) {
  while (!instruction->control_successors().empty()) {
    ABSL_RETURN_IF_ERROR(instruction->RemoveControlDependencyTo(
        instruction->control_successors().front()));
  }

  while (!instruction->control_predecessors().empty()) {
    ABSL_RETURN_IF_ERROR(
        instruction->control_predecessors().front()->RemoveControlDependencyTo(
            instruction));
  }

  return absl::OkStatus();
}

}  // namespace

// We add copies for all phi indices of the true and false computation
// roots, in order to resolve interference. We later rely on
// RemoveUnnecessaryCopies to drop the unnecessary ones.
absl::Status CopyInsertion::AddCopiesForConditional(
    const HloDataflowAnalysis& dataflow, HloInstruction* conditional) {
  VLOG(2) << "Adding copies for kConditional instruction "
          << conditional->name();
  ShapeTree<bool> indices_to_copy(conditional->shape());
  TF_RET_CHECK(conditional->opcode() == HloOpcode::kConditional);
  if (!IndicesToCopyForConditional(dataflow, conditional, &indices_to_copy)) {
    VLOG(2) << "No copies necessary for kConditional instruction "
            << conditional->name();
    return absl::OkStatus();
  }

  for (HloComputation* computation : conditional->branch_computations()) {
    HloInstruction* root = computation->root_instruction();
    std::vector<HloInstruction*> users = root->users();
    ABSL_ASSIGN_OR_RETURN(HloInstruction * deep_copy,
                     computation->DeepCopyInstruction(root, &indices_to_copy));
    // ReplaceUsesWith also updates the computation root.
    ABSL_RETURN_IF_ERROR(root->ReplaceUsesWith(users, deep_copy));
  }
  return absl::OkStatus();
}

// Returns the output index corresponding to the non-copyable value for in the
// given operand index through output_operand_aliasing or std::nullopt if there
// isn't such an output index.
std::optional<int64_t> FindAliasingOutputIndexForInput(const HloInstruction* op,
                                                       int64_t operand_index) {
  for (const auto& [output_index, input] : op->output_operand_aliasing()) {
    if (input.first == operand_index) {
      if (output_index.empty()) {
        // Output is not a tuple.
        return 0;
      }
      // The verifier guarantees no nested non-copyable values.
      CHECK_EQ(output_index.size(), 1);
      return output_index.front();
    }
  }

  return std::nullopt;
}

// Returns the input index corresponding to the non-copyable value for in the
// given output index through output_operand_aliasing or std::nullopt if there
// isn't such an input index.
std::optional<int64_t> FindAliasingInputIndexForOutput(const HloInstruction* op,
                                                       int64_t output_index) {
  for (const auto& [output, input] : op->output_operand_aliasing()) {
    // The verifier guarantees no nested non-copyable values.
    CHECK(input.second.empty());
    if ((output.empty() && output_index == 0) ||
        (output.size() == 1 && output.front() == output_index)) {
      return input.first;
    }
  }

  return std::nullopt;
}

// Given an `op` with _xla_non_copyable_attribute, returns true if it is the
// start of the chain of explicit non-copyable values containing its operand
// in `operand_index`.
bool IsChainStart(const HloInstruction* op, int64_t operand_index) {
  if (op->IsCustomCall(kPinCustomCallTarget) ||
      op->IsCustomCall(kCreateBufferCustomCallTarget)) {
    return true;
  }

  // The producer of the operand.
  const HloInstruction* producer = op->operand(operand_index);
  int64_t output_index = 0;
  const HloInstruction* gte = nullptr;

  // There can be at most one GetTupleElement in the chain as we assume no
  // buffers nested in operands.
  if (producer->opcode() == HloOpcode::kGetTupleElement) {
    gte = producer;
    output_index = producer->tuple_index();
    producer = producer->operand(0);
  }

  // If the producer for the operand doesn't produces the non-copyable value in
  // question, `op` is the start of the chain.
  if (!IsExplicitNonCopyable(producer)) {
    return true;
  }

  if (producer->opcode() != HloOpcode::kCustomCall) {
    // This is an instruction, such as tuple or while-loop, that pass through
    // the non-copyable values.
    return false;
  }

  if (!FindAliasingInputIndexForOutput(producer, output_index).has_value()) {
    // The operand in question doesn't connect to a non-copyable value in its
    // producer, `op` is the start of the chain.
    return true;
  }

  if ((!gte && producer->user_count() == 1) ||
      (gte && gte->user_count() == 1)) {
    // Producer is in the same chain of `op` and is before `op`.
    return false;
  }

  return true;
}

// Finds the unique user for the non-copyable value in the given output index.
// Returns the unique user and the operand index in the user or std::nullopt if
// there isn't such a unique user.
std::optional<std::pair<HloInstruction*, int64_t>> FindUniqueUser(
    HloInstruction* op, int64_t output_index) {
  if (!op->shape().IsTuple()) {
    CHECK_EQ(output_index, 0) << " expect output_index to be 0 for non-tuple ";
    if (op->user_count() != 1) {
      return std::nullopt;
    }
    HloInstruction* unique_user = op->users().front();
    std::vector<int64_t> operand_indices = unique_user->operand_indices(op);
    if (operand_indices.size() != 1) {
      // The user uses op multiple times. We don't consider this as a unique
      // user for the purpose of finding non-copyable chain.
      return std::nullopt;
    }
    return std::make_pair(unique_user, operand_indices.front());
  }

  // The non-copyable op produces a tuple result. Look for a unique
  // GetTupleElement user for the output_index.
  HloInstruction* unique_gte = nullptr;
  for (HloInstruction* user : op->users()) {
    CHECK_EQ(user->opcode(), HloOpcode::kGetTupleElement);
    if (user->tuple_index() != output_index) {
      continue;
    }
    if (unique_gte) {
      // There are multiple GetTupleElement for the same output_index.
      return std::nullopt;
    }
    unique_gte = user;
  }

  if (!unique_gte || unique_gte->user_count() != 1) {
    return std::nullopt;
  }

  // Return the unique user of the GetTupleElement.
  return FindUniqueUser(unique_gte, 0);
}

// Walks down a chain of explicit non-copyable ops inside a while-body until we
// reach the end. Returns the last op in the chain and the corresponding output
// index in the last op. This routine is used to help recognizing a rotated
// non-copyable chain inside a while-body.
std::pair<HloInstruction*, int64_t> WalkDownNonCopyableChain(
    HloInstruction* op, int64_t output_index) {
  HloComputation* parent = op->parent();
  VLOG(2) << "WalkDownNonCopyableChain start: " << op->ToString()
          << " output_index " << output_index;
  std::optional<std::pair<HloInstruction*, int64_t>> unique_user_and_operand =
      FindUniqueUser(op, output_index);

  while (unique_user_and_operand.has_value()) {
    HloInstruction* unique_user = unique_user_and_operand.value().first;
    int64_t unique_user_operand_index = unique_user_and_operand.value().second;
    if (!IsExplicitNonCopyable(unique_user)) {
      break;
    }
    if (unique_user->opcode() == HloOpcode::kTuple &&
        parent->root_instruction() == unique_user) {
      // We reach the while-root, which is the end of the chain.
      return std::make_pair(unique_user, unique_user_operand_index);
    }
    std::optional<int64_t> unique_user_output_index =
        FindAliasingOutputIndexForInput(unique_user, unique_user_operand_index);
    if (!unique_user_output_index.has_value()) {
      // We reach the end of the chain, as unique_user is not in the same chain.
      break;
    }
    output_index = *unique_user_output_index;
    op = unique_user;
    unique_user_and_operand = FindUniqueUser(op, output_index);
  }

  VLOG(2) << "WalkDownNonCopyableChain end: " << op->ToString()
          << " output_index " << output_index;
  return std::make_pair(op, output_index);
}

// Walks up a chain of explicit non-copyable ops inside a while-body until we
// reach the start. Returns the first op in the chain and the corresponding
// output index in the first op. This routine is used to help recognizing a
// rotated non-copyable chain inside a while-body.
std::pair<HloInstruction*, int64_t> WalkUpNonCopyableChain(
    HloInstruction* op, int64_t operand_index) {
  VLOG(2) << "WalkUpNonCopyableChain start: " << op->ToString()
          << " operand_index " << operand_index;

  while (HloInstruction* producer = op->mutable_operand(operand_index)) {
    int64_t output_index = 0;
    if (producer->opcode() == HloOpcode::kGetTupleElement) {
      output_index = producer->tuple_index();
      producer = producer->mutable_operand(0);
    }
    if (!IsExplicitNonCopyable(producer)) {
      break;
    }
    std::optional<int64_t> producer_operand_index =
        FindAliasingInputIndexForOutput(producer, output_index);
    if (!producer_operand_index.has_value()) {
      break;
    }

    std::optional<std::pair<HloInstruction*, int64_t>> unique_user_and_operand =
        FindUniqueUser(producer, output_index);
    if (!unique_user_and_operand.has_value()) {
      break;
    }
    CHECK_EQ(unique_user_and_operand.value().first, op);
    op = producer;
    operand_index = *producer_operand_index;
  }

  VLOG(2) << "WalkUpNonCopyableChain end:" << op->ToString()
          << " operand_index " << operand_index;
  return std::make_pair(op, operand_index);
}

// The information of a rotated explicit non-copyable chain.
//
// Below is an example of a rotated chain, where the first part includes b1->b2
// and the second part includes b3.
//
// while_body {
//   param = (b(f32[16]), f32[16]) parameter(0)
//   b0 = b(f32[16]) get-tuple-element(param), index=0
//   v0 = f32[16] get-tuple-element(param), index=1
//   b1 = b(f32[16]) custom-call(v0,  b0), custom_call_target="up0"
//      output_to_operand_aliasing={{}:(1, {})}
//   b2 = f32[16] custom-call(b1), custom_call_target="unpin"
//   v1 = f32[16]add(v0, b2)
//   b3 = b(f32[16]) custom-call(v1), custom_call_target="pin"
//   ROOT tuple = (b(f32[16]), f32[16]) tuple(b3, v1)
// }
// We record the information for the end of the first part and the start of the
// second part of the chain. In this example, the recorded information is:
//     first_part_end = b2, output_index = 0
//     second_part_start = b1, operand_index = 0
struct RotatedChainInfo {
  HloInstruction* first_part_end;
  int64_t output_index;  // output index in the first part end op.
  HloInstruction* second_part_start;
};

// Given the start of an explicit non-copyable chain, tries to find the rotated
// chain, using the op as the first part start.
std::optional<RotatedChainInfo> FindRotatedChainInfo(
    const HloComputation* while_body, HloInstruction* second_part_start) {
  VLOG(2) << "FindRotatedChainInfo start: " << second_part_start->ToString();

  HloInstruction* second_part_end;
  int64_t second_part_end_output_index;
  std::tie(second_part_end, second_part_end_output_index) =
      WalkDownNonCopyableChain(second_part_start, /*output_index=*/0);

  if (second_part_end != while_body->root_instruction()) {
    return std::nullopt;
  }

  HloInstruction* first_part_start = nullptr;
  for (HloInstruction* user : while_body->parameter_instruction(0)->users()) {
    if (Match(user, match::GetTupleElement(match::Parameter(0),
                                           second_part_end_output_index))) {
      first_part_start = user;
      break;
    }
  }
  if (first_part_start == nullptr) {
    return std::nullopt;
  }
  VLOG(2) << "FindRotatedChainInfo first_part_start: "
          << first_part_start->ToString();

  HloInstruction* first_part_end;
  int64_t first_part_end_output_index;
  std::tie(first_part_end, first_part_end_output_index) =
      WalkDownNonCopyableChain(first_part_start, /*output_index=*/0);

  VLOG(2) << "FindRotatedChainInfo: " << first_part_end->ToString()
          << " output_index " << first_part_end_output_index
          << second_part_start->ToString();
  return RotatedChainInfo{first_part_end, first_part_end_output_index,
                          second_part_start};
}

// Adds copies for a rotated explicit non-copyable chain to transition in and
// out of non-copyable values.
absl::Status AddCopiesForNonCopyableTransitionsRotatedCase(
    const RotatedChainInfo& chain) {
  HloInstruction* start_op = chain.second_part_start;
  HloInstruction* end_op = chain.first_part_end;
  HloComputation* while_body = start_op->parent();
  // Handle aliasing input for the op, where we transition from copyable to
  // non-copyable.
  if (!chain.second_part_start->operands().empty()) {
    HloInstruction* operand = start_op->mutable_operand(0);
    HloInstruction* copied_operand =
        while_body->AddInstruction(HloInstruction::CreateUnary(
            operand->shape(), HloOpcode::kCopy, operand));
    VLOG(2) << "Transition from copyable to non-copyable:  copy "
            << operand->ToString() << " for " << start_op->ToString()
            << " output_index ";
    ABSL_RETURN_IF_ERROR(operand->ReplaceUseWith(start_op, copied_operand));
    ABSL_RETURN_IF_ERROR(end_op->AddControlDependencyTo(copied_operand));
  }

  // Add a control dependency from the rotated end_op of the chain to the
  // start_op of the chain guarantee disjoint live times of the buffer.
  ABSL_RETURN_IF_ERROR(end_op->AddControlDependencyTo(start_op));

  // Insert copies for the result produced by the end_op of the chain where we
  // transition from non-copyable to copyable.

  PtrVec<HloInstruction*> users = end_op->users();
  if (users.empty()) {
    return absl::OkStatus();
  }

  if (!end_op->shape().IsTuple()) {
    HloInstruction* copy = while_body->AddInstruction(
        HloInstruction::CreateUnary(end_op->shape(), HloOpcode::kCopy, end_op));
    ABSL_RETURN_IF_ERROR(copy->AddControlDependencyTo(start_op));
    return end_op->ReplaceAllUsesWith(copy);
  }

  for (auto user : users) {
    if (user->opcode() != HloOpcode::kGetTupleElement) {
      return FailedPrecondition("Expect user to be a GetTupleElement: %s",
                                user->ToString());
    }
    if (user->tuple_index() == chain.output_index) {
      VLOG(2) << "Transition from non-copyable to copyable: copy "
              << user->ToString() << " for all users";
      HloInstruction* copy = while_body->AddInstruction(
          HloInstruction::CreateUnary(user->shape(), HloOpcode::kCopy, user));
      ABSL_RETURN_IF_ERROR(copy->AddControlDependencyTo(start_op));
      ABSL_RETURN_IF_ERROR(user->ReplaceAllUsesWith(copy));
    }
  }

  return absl::OkStatus();
}

// The output with index `output_index` of `chain_start` and the input with
// index `operand_index` of `start_op` are explicit non-copyable values. If
// `chain_start` is the beginning of a non-copyable chain, we add copies to
// transition in and out of the chain.
absl::Status CopyInsertion::AddCopiesForExplicitNonCopyableTransitions(
    HloInstruction* chain_start) {
  VLOG(2) << "AddCopiesForExplicitNonCopyableTransitions: "
          << chain_start->ToString();
  HloComputation* parent = chain_start->parent();
  if (!parent->caller_instructions(HloOpcode::kWhile).empty()) {
    std::optional<RotatedChainInfo> rotated_chain_info =
        FindRotatedChainInfo(parent, chain_start);
    if (rotated_chain_info.has_value()) {
      return AddCopiesForNonCopyableTransitionsRotatedCase(
          rotated_chain_info.value());
    }
  }

  // For non-rotated cases, we only need to add a copy for the operand going
  // into chain_start, to transition from copyable to non-copyable.
  if (!chain_start->operands().empty()) {
    HloInstruction* operand = chain_start->mutable_operand(0);
    VLOG(2) << "Transition from copyable to non-copyable:  copy "
            << operand->ToString() << " for " << chain_start->ToString();
    HloInstruction* copied_operand =
        parent->AddInstruction(HloInstruction::CreateUnary(
            operand->shape(), HloOpcode::kCopy, operand));
    ABSL_RETURN_IF_ERROR(operand->ReplaceUseWith(chain_start, copied_operand));
  }

  return absl::OkStatus();
}

// If `chain_start` is the head of a chain of non-copyable ops inside a while
// loop, and part of the chain is rotated to the next iteration, returns the
// chain end in the rotated part. Otherwise, returns nullptr.
HloInstruction* FindEndOpForRotatedNonCopyableChain(
    const HloComputation* while_body, const HloInstruction* chain_start) {
  // Non-copyable op must have a single user.
  if (chain_start->user_count() != 1) {
    return nullptr;
  }
  HloInstruction* unique_user = chain_start->users().front();
  if (unique_user->opcode() != HloOpcode::kTuple || !unique_user->IsRoot()) {
    return nullptr;
  }
  int64_t index = unique_user->operand_index(chain_start);
  for (const HloInstruction* it :
       while_body->parameter_instruction(0)->users()) {
    const auto* gte = DynCast<HloGetTupleElementInstruction>(it);
    if (gte->tuple_index() == index) {
      CHECK_EQ(gte->user_count(), 1)
          << "non-copyable value in next loop iteration must "
             "be consumed by unique instruction.";
      HloInstruction* next_unique_user = gte->users().front();
      if (HloDataflowAnalysis::IsAsynchronousOperationDone(
              next_unique_user->opcode())) {
        return next_unique_user;
      }
      // Explicit non-copyable chain ends with a custom-call.
      if (chain_start->opcode() == HloOpcode::kCustomCall &&
          next_unique_user->opcode() == HloOpcode::kCustomCall) {
        return next_unique_user;
      }
    }
  }
  return nullptr;
}

// Adds copies for non-copyable transitioning between copyable and non-copyable
// for a chain start with `chain_start` and part of the chain is rotated to the
// next iteration that ends with `chain_end`.
absl::Status AddCopiesForNonCopyableTransitionsRotatedCase(
    HloInstruction* chain_start, HloInstruction* chain_end) {
  HloComputation* while_body = chain_start->parent();
  bool disable_loop_copies = false;
  for (const HloInstruction* caller :
       while_body->caller_instructions(HloOpcode::kWhile)) {
    if (frontend::HasDisableWhileLoopCopiesAttr(caller)) {
      disable_loop_copies = true;
      break;
    }
  }
  // Handle aliasing input for the op, where we transition from copyable to
  // non-copyable.
  if (!chain_start->operands().empty() && !disable_loop_copies) {
    // A chain_start may have multiple operands, but we assume only the first
    // operand is a buffer aliasing with the output, which is true currently.
    HloInstruction* operand = chain_start->mutable_operand(0);
    HloInstruction* copied_operand =
        while_body->AddInstruction(HloInstruction::CreateUnary(
            operand->shape(), HloOpcode::kCopy, operand));
    ABSL_RETURN_IF_ERROR(operand->ReplaceUseWith(chain_start, copied_operand));
    ABSL_RETURN_IF_ERROR(chain_end->AddControlDependencyTo(copied_operand));
  }

  // The chain_end is rotated and semantically paired with the chain_start of
  // the previous iteration. We add a control dependency from the chain_end to
  // the chain_start to in the same lexical iteration guarantee disjoint live
  // times of the buffers involved.
  ABSL_RETURN_IF_ERROR(chain_end->AddControlDependencyTo(chain_start));

  // If chain_end has users, insert copies for the result produced by the
  // chain_end with aliasing input and output buffers, where we transition from
  // non-copyable to copyable.
  PtrVec<HloInstruction*> users = chain_end->users();
  if (users.empty()) {
    return absl::OkStatus();
  }
  ShapeTree<HloInstruction*> copies_added(chain_end->shape());
  ABSL_ASSIGN_OR_RETURN(HloInstruction * copy,
                   while_body->DeepCopyInstruction(
                       chain_end, /*indices_to_copy=*/nullptr, &copies_added));
  for (auto [shape_index, instr] : copies_added) {
    if (instr != nullptr) {
      ABSL_RETURN_IF_ERROR(instr->AddControlDependencyTo(chain_start));
    }
  }
  for (HloInstruction* it : users) {
    ABSL_RETURN_IF_ERROR(chain_end->ReplaceUseWith(it, copy));
  }
  return absl::OkStatus();
}

// Adds the needed copies for transitioning into and out of non-copyable values,
// to prevent overlapping live times of buffers. This is needed when the unique
// user of the non-copyable op is rotated (also called pipelined) in a
// while-loop. In particular, if a non-copyable op has an input aliasing with
// its output, such as async Send, we make a copy of its input to transition
// from copyable to non-copyable. If a non-copyable op's unique user produces an
// output aliasing with its input, such as async Recv, we make a copy of the
// output produced by the unique user, to transition out of non-copyable to
// copyable. We also add control-flow edges between the copies and the
// non-copyable op to guarantee disjoint live times of the buffers invovled.
//
// Using async Send and Recv as examples, here is the transformation:
//
// Before:
//
//      kParameter               kParameter
//          |                        |
//      kSendDone                kRecvDone (end of a non-copyable chain)
//                                   |
//         ...                    consumer
//
//       producer                   ...
//          |
//        kSend                    kRecv   (start of a non-copyable op)
//          |                        |
//     (body root)              (body root)
//
//
// After:
//
//      kParameter                kParameter
//          |                         |
//      kSendDone ----+           kRecvDone
//                    |               |
//                   ctrl           kCopy ----+
//       producer    edge             |       |
//          |         |            consumer  ctrl
//        kCopy <-----+                      edge
//          |                                 |
//        kSend                     kRecv <---+
//          |                         |
//     (body root)               (body root)
//
absl::Status CopyInsertion::AddCopiesForNonCopyableTransitions(
    HloInstruction* chain_start) {
  if (!IsImplicitNonCopyable(chain_start)) {
    if (chain_start->IsCustomCall(kPinCustomCallTarget) ||
        chain_start->IsCustomCall(kCreateBufferCustomCallTarget)) {
      ABSL_RETURN_IF_ERROR(AddCopiesForExplicitNonCopyableTransitions(chain_start));
    }
    return absl::OkStatus();
  }

  // Handle implicitly chained non-copyable ops, that is async op chains.
  if (chain_start->users().empty()) {
    return absl::OkStatus();
  }

  // Currently non-copyable ops can have at most one user.
  if (chain_start->users().size() != 1) {
    return absl::InvalidArgumentError(
        "Non-copyable op must have a single user.");
  }

  HloInstruction* unique_user = chain_start->users().front();
  // If start feeds directly into done, the live time is contained and we don't
  // need to add any copies.
  if (HloDataflowAnalysis::IsAsynchronousOperationDone(unique_user->opcode())) {
    return absl::OkStatus();
  }

  HloComputation* parent = chain_start->parent();
  // If a start op with an operand is fed into a pipelined while-loop, we
  // need to make a copy of the operand and use the copy in the start op.
  if (chain_start->operand_count() > 0 &&
      unique_user->opcode() == HloOpcode::kTuple &&
      unique_user->users().size() == 1 &&
      unique_user->users().front()->opcode() == HloOpcode::kWhile) {
    if (frontend::HasDisableWhileLoopCopiesAttr(unique_user->users().front())) {
      return absl::OkStatus();
    }
    HloInstruction* operand = chain_start->mutable_operand(0);
    HloInstruction* copied_operand =
        parent->AddInstruction(HloInstruction::CreateUnary(
            operand->shape(), HloOpcode::kCopy, operand));
    ABSL_RETURN_IF_ERROR(operand->ReplaceUseWith(chain_start, copied_operand));
    return absl::OkStatus();
  }

  // For other cases where a non-copyable chain is outside of the while loop,
  // live times are disjoint. No copies are needed.
  if (parent->caller_instructions(HloOpcode::kWhile).empty()) {
    return absl::OkStatus();
  }

  // For async start ops, the end of the chain is the async done op.
  HloInstruction* chain_end =
      FindEndOpForRotatedNonCopyableChain(parent, chain_start);
  if (chain_end) {
    return AddCopiesForNonCopyableTransitionsRotatedCase(chain_start,
                                                         chain_end);
  }
  return absl::OkStatus();
}

// Add kCopy instructions to the given module to guarantee there is no
// live-range interference. Generally interference can only occur around kWhile
// instructions which have update-in-place semantics.
absl::Status CopyInsertion::AddCopiesToResolveInterference(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // Only the xla_disable_while_loop_copies branch of AddCopiesForWhile reads
  // HloBuffers; everything else reads the dataflow analysis.
  // HloAliasAnalysis::Run calls HloDataflowAnalysis::Run(*module,
  // /*ssa_form=*/true, /*bitcast_defines_value=*/false) and passes alias_info_
  // only to CreateBuffers, so the same two booleans below yield the identical
  // dataflow analysis. The analysis is built before the walk on purpose: copies
  // inserted by earlier iterations would change the buffers a later build
  // would see.
  std::unique_ptr<HloAliasAnalysis> alias_analysis;
  std::unique_ptr<HloDataflowAnalysis> owned_dataflow;
  const HloDataflowAnalysis* dataflow = nullptr;
  absl::flat_hash_map<const HloInstruction*, DisabledWhileCopyPlan>
      disabled_while_plans;
  std::vector<HloInstruction*> disabled_whiles =
      CollectWhilesWithDisabledCopies(*module);
  if (!disabled_whiles.empty()) {
    ABSL_ASSIGN_OR_RETURN(alias_analysis,
                     HloAliasAnalysis::Run(module, alias_info_));
    dataflow = &alias_analysis->dataflow_analysis();
    for (HloInstruction* xla_while : disabled_whiles) {
      disabled_while_plans.emplace(
          xla_while, PlanCopiesForDisabledWhile(*dataflow, alias_analysis.get(),
                                                xla_while));
    }
  } else {
    ABSL_ASSIGN_OR_RETURN(owned_dataflow,
                     HloDataflowAnalysis::Run(*module, /*ssa_form=*/true,
                                              /*bitcast_defines_value=*/false));
    dataflow = owned_dataflow.get();
  }
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    if (computation->IsAsyncComputation()) {
      continue;
    }
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      if (instruction->opcode() == HloOpcode::kWhile) {
        auto it = disabled_while_plans.find(instruction);
        ABSL_RETURN_IF_ERROR(AddCopiesForWhile(
            *dataflow, instruction,
            it != disabled_while_plans.end() ? &it->second : nullptr));
      } else if (instruction->opcode() == HloOpcode::kConditional) {
        ABSL_RETURN_IF_ERROR(AddCopiesForConditional(*dataflow, instruction));
      } else if (IsNonCopyable(instruction)) {
        // We currently assume that we don't have a custom-call with
        // output-to-operand aliases for both buffers and non-buffers.
        ABSL_RETURN_IF_ERROR(AddCopiesForNonCopyableTransitions(instruction));
      } else {
        // When an operand is a tuple, we avoid copying the operand multiple
        // times by recording and checking the operand number of operands that
        // have been copied.
        absl::flat_hash_set<int64_t> copied_operands;
        HloOpcode op_code = instruction->opcode();
        int64_t nr_previous_bound_operands = 0;
        const HloInstruction* instr_to_get_aliases = instruction;
        if (op_code == HloOpcode::kAsyncStart ||
            op_code == HloOpcode::kAsyncUpdate) {
          // No operands bound, so we don't need to insert copies for them.
          if ((op_code == HloOpcode::kAsyncStart &&
               instruction->operand_count() == 0) ||
              (op_code == HloOpcode::kAsyncUpdate &&
               instruction->operand_count() == 1)) {
            continue;
          }

          if (op_code == HloOpcode::kAsyncStart &&
              instruction->output_operand_aliasing().empty()) {
            instr_to_get_aliases = instruction->async_wrapped_instruction();
          }

          if (op_code == HloOpcode::kAsyncUpdate) {
            CHECK_GE(instruction->operand_count(), 2);
            nr_previous_bound_operands =
                xla::hlo_instruction_utils::async::GetAsyncBoundOperands(
                    Cast<HloAsyncInstruction>(instruction->operand(0)))
                    .size();
          }
        }

        for (const auto& operand_and_output_index :
             alias_info_->GetInPlaceInputOutputPairs(instr_to_get_aliases)) {
          const HloOperandIndex& operand_index = operand_and_output_index.first;
          int64_t logical_operand_number = operand_index.operand_number;
          int64_t operand_index_in_this_intr = logical_operand_number;

          if (op_code == HloOpcode::kAsyncUpdate ||
              op_code == HloOpcode::kAsyncStart) {
            int64_t async_base_operand_idx =
                (op_code == HloOpcode::kAsyncUpdate) ? 1 : 0;
            int64_t nr_operands_bound_in_this_intr =
                instruction->operand_count() - async_base_operand_idx;

            if (logical_operand_number >= nr_previous_bound_operands &&
                logical_operand_number < nr_previous_bound_operands +
                                             nr_operands_bound_in_this_intr) {
              operand_index_in_this_intr =
                  async_base_operand_idx +
                  (logical_operand_number - nr_previous_bound_operands);
            } else {
              continue;
            }
          }

          if (copied_operands.contains(operand_index_in_this_intr)) {
            continue;
          }
          if ((op_code == HloOpcode::kAsyncUpdate ||
               op_code == HloOpcode::kAsyncDone) &&
              operand_index_in_this_intr == 0) {
            continue;
          }

          // Skip copies for aliasing input/output pairs when the instruction or
          // its enclosing while loop is annotated with
          // xla_disjoint_read_write_regions, as fusion may wrap companion
          // dynamic-slice readers into fusions without preserving the
          // attribute on every user.
          bool has_disjoint_loop = false;
          if (instruction->parent() != nullptr) {
            for (const HloInstruction* caller :
                 instruction->parent()->caller_instructions(
                     HloOpcode::kWhile)) {
              if (frontend::HasDisjointReadWriteRegionsAttr(caller)) {
                has_disjoint_loop = true;
                break;
              }
            }
          }
          if (has_disjoint_loop ||
              (frontend::HasDisjointReadWriteRegionsAttr(instruction) &&
               absl::c_all_of(
                   instruction->operand(operand_index_in_this_intr)->users(),
                   [&instruction](const HloInstruction* user) {
                     return user == instruction ||
                            frontend::HasDisjointReadWriteRegionsAttr(user);
                   }))) {
            continue;
          }
          if ((instruction->opcode() == HloOpcode::kAsyncDone ||
               instruction->opcode() == HloOpcode::kAsyncUpdate) &&
              operand_index.operand_number == 0) {
            continue;
          }
          copied_operands.insert(operand_index_in_this_intr);
          ABSL_RETURN_IF_ERROR(AddCopiesForInPlaceOperation(
              instruction, operand_index_in_this_intr));
        }
      }
    }
  }

  ABSL_RETURN_IF_ERROR(AddCopiesForAliasedInputOutputs(module, execution_threads));
  return absl::OkStatus();
}

absl::Status CopyInsertion::AddSpecialCaseCopies(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    CustomBufferAnalysisFn custom_buffer_analysis) {
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module);
  return AddSpecialCaseCopies(*call_graph, execution_threads, module,
                              custom_buffer_analysis);
}

absl::Status CopyInsertion::AddSpecialCaseCopies(
    const CallGraph& call_graph,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    HloModule* module, CustomBufferAnalysisFn custom_buffer_analysis) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                   HloAliasAnalysis::Run(module, alias_info_));
  ABSL_ASSIGN_OR_RETURN(
      HloInstructionMap<ShapeTree<bool>> instructions_to_copy,
      ComputeSpecialCaseCopies(call_graph, execution_threads, module,
                               *alias_analysis, custom_buffer_analysis));
  return InsertSpecialCaseCopies(instructions_to_copy);
}

absl::StatusOr<HloInstructionMap<ShapeTree<bool>>>
CopyInsertion::ComputeSpecialCaseCopies(
    const CallGraph& call_graph,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    HloModule* module, const HloAliasAnalysis& alias_analysis,
    CustomBufferAnalysisFn custom_buffer_analysis) {
  // Identify which shape indices of which instructions need to be copied. Store
  // these results in 'instructions_to_copy'.
  HloInstructionMap<ShapeTree<bool>> instructions_to_copy;
  auto add_index_to_copy = [&instructions_to_copy, &call_graph](
                               HloInstruction* instruction,
                               const ShapeIndex& index,
                               bool allow_in_disabled_while = false) {
    if (!allow_in_disabled_while &&
        IsWhileLoopCopyDisabled(instruction, call_graph)) {
      return;
    }
    // Buffers are non-copyable and needed copies are added to transition
    // in and out non-copyable values.
    if (ShapeUtil::GetSubshape(instruction->shape(), index).IsBuffer()) {
      return;
    }
    // Copies for async computations are determined by the async start/done
    // instructions.
    if (instruction->parent()->IsAsyncComputation()) {
      return;
    }
    // Fusion computations are lowered as single kernels without per-instruction
    // buffer allocations; any needed copies belong on the outer fusion's
    // operands or outputs in the calling non-fusion computation.
    if (instruction->parent()->IsFusionComputation()) {
      return;
    }
    VLOG(2) << "Adding index to copy: " << instruction->ToString() << "@"
            << index.ToString();
    auto it = instructions_to_copy.find(instruction);
    if (it == instructions_to_copy.end()) {
      auto it_added = instructions_to_copy.emplace(
          std::piecewise_construct, std::forward_as_tuple(instruction),
          std::forward_as_tuple(instruction->shape(), /*init_value=*/false));
      it = it_added.first;
    }
    *it->second.mutable_element(index) = true;
  };

  // Iterate through values of all constants and entry parameters. These values
  // are special because they are held in read-only buffers. If any of these
  // values share a buffer with other values (for example, the init value of a
  // while is a constant) then copy the value at its definition and replace all
  // its uses with the copy.
  // Also, locate all input-output aliasing violations for operations that
  // cannot be done in place. Such aliasing can be created when some copies are
  // removed too aggressively by CopyRemoval.
  for (const HloValue* value : alias_analysis.dataflow_analysis().values()) {
    const HloBuffer& buffer = alias_analysis.GetBufferContainingValue(*value);
    if (buffer.values().size() > 1 && ValueIsReadOnly(*value)) {
      VLOG(2) << "Value " << value->ToShortString()
              << " is read only, but its buffer contains more than one value. "
                 "Copying.";
      // Always copy read only values, even inside a copy disabled while loop.
      add_index_to_copy(value->defining_instruction(), value->defining_index(),
                        /*allow_in_disabled_while=*/true);
    }

    for (const HloValue* value2 : buffer.values()) {
      // Find HloValues that share a position and use, which would cause the use
      // and operand to share buffers. Check if this is allowed and insert a
      // copy if it isn't.
      if (value2 == value) {
        continue;
      }
      HloPosition position = value2->defining_position();
      for (const HloUse& use : value->GetUses()) {
        // We already handle the copy of pin custom-call operands and shouldn't
        // add another copy here.
        if (!use.instruction->IsCustomCall(kPinCustomCallTarget) &&
            use.instruction == position.instruction) {
          VLOG(3) << "Same instruction: " << position.instruction->ToString();
          if ((use.instruction->opcode() == HloOpcode::kAsyncUpdate ||
               use.instruction->opcode() == HloOpcode::kAsyncDone) &&
              use.operand_number == 0) {
            continue;
          }
          if (!alias_analysis.dataflow_analysis().CanShareOperandBufferWithUser(
                  /*operand=*/use.instruction->mutable_operand(
                      use.operand_number),
                  /*operand_index=*/use.operand_index,
                  /*user=*/position.instruction,
                  /*user_index=*/position.index, alias_info_)) {
            VLOG(2) << "Adding back copy: "
                    << use.instruction->operand(use.operand_number)->ToString()
                    << "@" << use.operand_index.ToString()
                    << " instr: " << position.instruction->ToString() << "@"
                    << position.index;
            add_index_to_copy(
                use.instruction->mutable_operand(use.operand_number),
                use.operand_index);
          }
        }
      }
    }
  }

  if (custom_buffer_analysis) {
    VLOG(2) << "Running custom buffer analysis";
    custom_buffer_analysis(module, alias_analysis, add_index_to_copy);
  }

  // Identify copies which must be added at root instructions
  for (HloComputation* computation : module->computations(execution_threads)) {
    const CallGraphNode& node = call_graph.GetNode(computation);
    if (node.context() == CallContext::kEmbedded) {
      continue;
    }
    TF_RET_CHECK(node.context() == CallContext::kControlFlow);
    SpecialCaseCopyPolicy policy =
        GetSpecialCaseCopyPolicy(node, module, computation);
    HloInstruction* root = computation->root_instruction();

    // Mark nondistinct/ambiguous indices.
    absl::flat_hash_map<const HloBuffer*, ShapeIndex> seen;
    ShapeUtil::ForEachSubshape(
        root->shape(), [&](const Shape& subshape, const ShapeIndex& index) {
          bool copy_replicated =
              policy.copy_root_replicated_buffers ||
              ShouldCopyConditionalRootAt(node, alias_analysis, index);
          std::vector<const HloBuffer*> buffers_at_index =
              alias_analysis.ComputeBuffersAt(root, index);
          bool buffer_seen_before = false;
          for (const HloBuffer* buffer : buffers_at_index) {
            buffer_seen_before |= !seen.emplace(buffer, index).second;
          }

          if (buffer_seen_before && copy_replicated &&
              computation == module->entry_computation() &&
              module->input_output_alias_config().OutputHasAlias(index) &&
              buffers_at_index.size() == 1) {
            std::optional<HloInputOutputAliasConfig::Alias> alias =
                module->input_output_alias_config().GetAliasedParameter(index);
            CHECK(alias) << "Alias does not exist";
            const ShapeIndex& other_index = seen[buffers_at_index[0]];
            VLOG(2) << "Output indices " << index.ToString() << " and "
                    << other_index.ToString() << " are both aliased to "
                    << alias->parameter_number << " copying " << other_index;
            add_index_to_copy(root, other_index);
            // `index` now owns the buffer, so a later repeat of the buffer must
            // copy `index` rather than `other_index` again.
            seen[buffers_at_index[0]] = index;
            return;
          }

          if (buffers_at_index.size() > 1 ||
              (buffer_seen_before && copy_replicated)) {
            VLOG(2) << "Index " << index << " of computation "
                    << computation->name() << " (" << root->name()
                    << ") has ambiguous or non-distinct buffer. Copying.";
            add_index_to_copy(root, index);
          }
        });

    for (const auto& pair :
         alias_analysis.dataflow_analysis().GetInstructionValueSet(root)) {
      const ShapeIndex& index = pair.first;
      const HloValueSet& value_set = pair.second;
      for (const HloValue* value : value_set.values()) {
        if (ShouldCopyRootValue(*value, policy)) {
          VLOG(2) << "Root of (" << root->name() << ") of computation("
                  << computation->name()
                  << ") has constant or parameter value at index " << index
                  << ". Copying.";
          add_index_to_copy(root, index);
        }
      }
    }
  }
  return instructions_to_copy;
}

absl::Status CopyInsertion::InsertSpecialCaseCopies(
    const HloInstructionMap<ShapeTree<bool>>& instructions_to_copy) {
  for (const auto& pair : instructions_to_copy) {
    HloInstruction* instruction = pair.first;
    const ShapeTree<bool>& indices_to_copy = pair.second;

    ShapeTree<HloInstruction*> copies_added(indices_to_copy.shape());
    std::vector<HloInstruction*> users = instruction->users();
    ABSL_ASSIGN_OR_RETURN(HloInstruction * deep_copy,
                     instruction->parent()->DeepCopyInstruction(
                         instruction, &indices_to_copy, &copies_added));
    // ReplaceUsesWith also updates the computation root if needed.
    ABSL_RETURN_IF_ERROR(instruction->ReplaceUsesWith(users, deep_copy));
  }
  return absl::OkStatus();
}

static int64_t GetNumExistingCopies(
    const HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  int64_t num_existing_copies = 0;
  for (HloComputation* computation : module->computations(execution_threads)) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kCopy) {
        ++num_existing_copies;
      }
    }
  }
  return num_existing_copies;
}

absl::Status CopyInsertion::RemoveUnnecessaryCopies(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads,
    bool insert_post_scheduling_control_dependencies) {
  XLA_VLOG_LINES(
      4, module->ToString(HloPrintOptions().set_syntax_sugar_async_ops(false)));

  // Use SequentialHloOrdering if the module has a schedule. The schedule can
  // provide more information on the ordering, allowing for detecting more
  // redundant copies.
  std::unique_ptr<HloOrdering> ordering;
  if (module->has_schedule()) {
    ordering = std::make_unique<SequentialHloOrdering>(module->schedule());
  } else {
    ordering = std::make_unique<DependencyHloOrdering>(module);
  }

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                   HloAliasAnalysis::Run(module, alias_info_));
  CopyRemover copy_remover(*module, *alias_analysis, alias_info_,
                           ordering.get(), execution_threads, view_color_);
  if (VLOG_IS_ON(3)) {
    LOG(INFO) << "Removing unnecessary copies in " << module->name();
    LOG(INFO) << "Buffer values, in dependency order: ";
    for (const HloBuffer& buffer : alias_analysis->buffers()) {
      LOG(INFO) << "    HloBuffer " << buffer.id();
    }
  }

  int64_t num_existing_copies = GetNumExistingCopies(module, execution_threads);
  bool changed = true;
  int64_t num_iterations = -1;
  VLOG(6) << "Copy removal analyzing module (" << module->name()
          << ") with instruction count = " << module->instruction_count();
  while (changed) {
    CHECK_LE(++num_iterations, num_existing_copies);
    changed = false;
    VLOG(2) << "RemoveUnnecessaryCopies running fixpoint iteration "
            << num_iterations << " of copy elision";
    for (HloComputation* computation :
         module->computations(execution_threads)) {
      VLOG(2) << "computation:" << computation->name();
      for (HloInstruction* instruction : computation->instructions()) {
        if (instruction->opcode() != HloOpcode::kCopy) {
          continue;
        }
        if (copy_remover.TryElideCopy(
                instruction, insert_post_scheduling_control_dependencies,
                should_skip_removal_)) {
          changed = true;
          ABSL_RETURN_IF_ERROR(StripControlDependenciesFrom(instruction));
          ABSL_RETURN_IF_ERROR(
              instruction->ReplaceAllUsesWith(instruction->mutable_operand(0)));
          VLOG(3) << "Copy removed successfully: " << instruction->ToString();
          XLA_VLOG_LINES(
              6, absl::StrCat("   Resulting Module: ", module->ToString()));
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> CopyInsertion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // Copy insertion is performed in three steps:
  //
  // (1) Add copies conservatively to guarantee that there is no live-range
  //     interference. This is done simplistically and usually results in more
  //     copies than is strictly necessary.
  //
  // (2) Using a more fine-grained analysis, remove as many copies that were
  //     added in (1) as possible while ensuring no live-range interference.
  //
  // (3) Add copies to resolve issues not related to live range interference
  //     such as parameters and constants live out of the entry computation.
  //
  // We add copies then remove them (step (1) then (2)) rather than simply
  // adding only the copies that are necessary because, in general, it is
  // difficult to figure out the minimal set of copies to add once there is
  // interference. On the other hand, it is easy to determine if removing a copy
  // will introduce interference.
  //
  // The final copy insertion in (3) is done separately to simplify the
  // implementation of copy removal in (2) which is the most complicated part of
  // the pass. As is, copy removal only has to reason about live range
  // interference. If all copies were added in step (1) then copy removal would
  // also have to reason about things like constants and parameters live out of
  // the computation.
  std::unique_ptr<CallGraph> call_graph = CallGraph::Build(module);
  if (!call_graph->IsFlattened()) {
    return FailedPrecondition(
        "Call graph must be flattened before copy insertion.");
  }

  int64_t num_copies_before = GetNumExistingCopies(module, execution_threads);

  ABSL_RETURN_IF_ERROR(AddCopiesToResolveInterference(module, execution_threads));

  // Simplify the tuple structures introduced by the deep copies. This should be
  // done before removing copies (RemoveUnnecessaryCopies) because tuple
  // simplification changes dependencies in the graph which changes live range
  // interference in the graph. Also run DCE to remove the dead Tuple/GTE
  // instructions introduced by tuple simplification.
  TupleSimplifier tuple_simplifier;
  HloDCE dce;
  ABSL_RETURN_IF_ERROR(tuple_simplifier.Run(module, execution_threads).status());
  ABSL_RETURN_IF_ERROR(dce.Run(module, execution_threads).status());
  DumpHloModuleDuringPassIfEnabled(
      name(), "after adding copies to resolve interference", *module);

  ABSL_RETURN_IF_ERROR(RemoveUnnecessaryCopies(module, execution_threads));
  DumpHloModuleDuringPassIfEnabled(name(), "after removing unnecessary copies",
                                   *module);
  ABSL_RETURN_IF_ERROR(AddSpecialCaseCopies(*call_graph, execution_threads, module,
                                       /*custom_buffer_analysis=*/nullptr));
  DumpHloModuleDuringPassIfEnabled(name(), "after adding special-case copies",
                                   *module);

  ABSL_RETURN_IF_ERROR(tuple_simplifier.Run(module, execution_threads).status());
  ABSL_RETURN_IF_ERROR(dce.Run(module, execution_threads).status());

  VLOG(1) << "Num copies before copy-insertion: " << num_copies_before;
  VLOG(1) << "Num copies after copy-insertion: "
          << GetNumExistingCopies(module, execution_threads);

  return true;
}
}  // namespace xla
