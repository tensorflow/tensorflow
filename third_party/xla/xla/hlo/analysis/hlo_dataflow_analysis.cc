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

#include "xla/hlo/analysis/hlo_dataflow_analysis.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/frontend_attributes.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_operand_index.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/layout.h"
#include "xla/service/call_graph.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_value.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/platform.h"

namespace xla {
namespace {

// Validates the `HloDataflowAnalysis::PassthroughPredicate` invariants on
// `instruction`.
void ValidatePassthroughInstruction(const HloInstruction* instruction) {
  CHECK_EQ(instruction->opcode(), HloOpcode::kCustomCall)
      << instruction->ToString();
  CHECK_EQ(instruction->operand_count(), 1) << instruction->ToString();
  CHECK(
      ShapeUtil::Equal(instruction->shape(), instruction->operand(0)->shape()))
      << instruction->ToString();
  CHECK(instruction->called_computations().empty()) << instruction->ToString();
  CHECK(Cast<HloCustomCallInstruction>(instruction)
            ->output_to_operand_aliasing()
            .empty())
      << instruction->ToString();
  CHECK(!instruction->parent()->IsAsyncComputation())
      << instruction->ToString();
}

// Returns true if `instruction` is a cross_buffer_slice fusion: a custom fusion
// whose fused computation either
//  * is rooted at a "cross_buffer_slice" custom call (compact form),
//  * is rooted at a nested custom fusion that writes the tiles into a buffer
//    allocated inside the fusion (read form), or
//  * returns a tuple of the source buffer parameter and such a nested custom
//    fusion (write form).
bool IsCrossBufferSliceFusion(const HloInstruction* instruction) {
  if (instruction->opcode() != HloOpcode::kFusion ||
      instruction->fusion_kind() != HloInstruction::FusionKind::kCustom) {
    return false;
  }
  const HloInstruction* root = instruction->fused_expression_root();
  if (root->opcode() == HloOpcode::kCustomCall) {
    return root->custom_call_target() == "cross_buffer_slice";
  }
  if (root->opcode() == HloOpcode::kTuple) {
    if (root->operand_count() != 2 ||
        root->operand(0)->opcode() != HloOpcode::kParameter) {
      return false;
    }
    root = root->operand(1);
  }
  return root->IsCustomFusion();
}

// Returns true if `instruction` (or its wrapped async instruction or an
// enclosing kWhile instruction) is annotated as reading and writing disjoint
// buffer regions.
bool HasDisjointReadWriteRegions(const HloInstruction* instruction) {
  if (instruction == nullptr) {
    return false;
  }
  if (frontend::HasDisjointReadWriteRegionsAttr(instruction)) {
    return true;
  }
  if (instruction->IsAsynchronous()) {
    const HloInstruction* wrapped = instruction->async_wrapped_instruction();
    if (wrapped != nullptr &&
        frontend::HasDisjointReadWriteRegionsAttr(wrapped)) {
      return true;
    }
  }
  if (instruction->parent() != nullptr) {
    for (const HloInstruction* caller :
         instruction->parent()->caller_instructions(HloOpcode::kWhile)) {
      if (frontend::HasDisjointReadWriteRegionsAttr(caller)) {
        return true;
      }
    }
  }
  return false;
}

// Returns true if the async op `async_op` wraps an op whose loop-carried async
// state forwards the in-flight output (index {1}) to the async-update/done: a
// dynamic-slice, a dynamic-update-slice or a cross_buffer_slice fusion.
bool WrapsSliceOrCrossBufferSlice(const HloInstruction* async_op) {
  switch (async_op->async_wrapped_opcode()) {
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
      return true;
    case HloOpcode::kFusion:
      return IsCrossBufferSliceFusion(async_op->async_wrapped_instruction());
    default:
      return false;
  }
}

bool HasExplicitFusionOutputToOperandAliasing(
    const HloFusionInstruction* fusion, const HloOperandIndex& in_place_operand,
    const ShapeIndex& user_index) {
  for (const auto& [output_idx, operand_and_idx] :
       fusion->output_to_operand_aliasing()) {
    if (output_idx == user_index &&
        operand_and_idx.first == in_place_operand.operand_number &&
        operand_and_idx.second == in_place_operand.operand_index) {
      return true;
    }
  }
  return false;
}

bool HasExtraRelevantUse(const HloInstruction* inst, const ShapeIndex& idx,
                         const HloInstruction* expected_user) {
  for (const HloInstruction* u : inst->users()) {
    if (!idx.empty() && u->opcode() == HloOpcode::kGetTupleElement &&
        u->tuple_index() != idx.front()) {
      continue;
    }
    if (u != expected_user) {
      return true;
    }
  }
  return false;
}

bool CanFusionInPlaceParameterShareBuffer(
    const HloFusionInstruction* fusion, const HloOperandIndex& in_place_operand,
    const ShapeIndex& user_index, const AliasInfo* alias_info,
    const HloInstruction* outer_operand,
    const ShapeIndex& outer_operand_index) {
  const HloInstruction* target_param =
      fusion->fused_parameter(in_place_operand.operand_number);
  const ShapeIndex& target_param_idx = in_place_operand.operand_index;
  const HloInstruction* root = fusion->fused_expression_root();

  const HloInstruction* curr = root;
  ShapeIndex curr_idx = user_index;
  const HloInstruction* output_source = nullptr;
  ShapeIndex output_source_idx;
  bool crossed_nested_fusion_below_output_source = false;
  bool has_extra_output_use =
      HasExtraRelevantUse(root, user_index, /*expected_user=*/nullptr);
  bool has_extra_input_use = false;
  std::vector<std::pair<const HloInstruction*, ShapeIndex>> input_spine;

  while (curr != target_param || curr_idx != target_param_idx) {
    const HloInstruction* prev = nullptr;
    ShapeIndex prev_idx;
    if (curr->opcode() == HloOpcode::kTuple && !curr_idx.empty()) {
      prev = curr->operand(curr_idx.front());
      prev_idx = ShapeIndex(curr_idx.begin() + 1, curr_idx.end());
    } else if (curr->opcode() == HloOpcode::kGetTupleElement) {
      prev = curr->operand(0);
      prev_idx = curr_idx;
      prev_idx.push_front(curr->tuple_index());
    } else if (curr_idx.empty() && alias_info->IsNoOpForAliasAnalysis(curr)) {
      prev = curr->operand(0);
    } else {
      if (output_source != nullptr && curr->opcode() != HloOpcode::kFusion) {
        return false;
      }
      std::optional<HloOperandIndex> matched_in;
      for (const auto& [in_op, out_idx] :
           alias_info->GetInPlaceInputOutputPairs(curr)) {
        if (out_idx == curr_idx) {
          if (matched_in.has_value() && *matched_in != in_op) {
            return false;
          }
          matched_in = in_op;
        }
      }
      if (!matched_in.has_value()) {
        return false;
      }
      if (const auto* nested_fusion = DynCast<HloFusionInstruction>(curr)) {
        const bool check_nested_body =
            output_source == nullptr ||
            !HasExplicitFusionOutputToOperandAliasing(nested_fusion,
                                                      *matched_in, curr_idx);
        if (check_nested_body &&
            !CanFusionInPlaceParameterShareBuffer(nested_fusion, *matched_in,
                                                  curr_idx, alias_info,
                                                  /*outer_operand=*/nullptr,
                                                  /*outer_operand_index=*/{})) {
          return false;
        }
        if (output_source != nullptr) {
          crossed_nested_fusion_below_output_source = true;
        }
      }
      if (output_source == nullptr) {
        output_source = curr;
        output_source_idx = curr_idx;
      }
      prev = curr->operand(matched_in->operand_number);
      prev_idx = matched_in->operand_index;
    }

    if (curr->OperandIndices(prev).size() != 1) {
      return false;
    }
    const bool prev_has_extra_use = HasExtraRelevantUse(prev, prev_idx, curr);
    if (output_source == nullptr) {
      has_extra_output_use |= prev_has_extra_use;
    } else {
      has_extra_input_use |= prev_has_extra_use;
      input_spine.emplace_back(prev, prev_idx);
    }
    curr = prev;
    curr_idx = std::move(prev_idx);
  }

  if (output_source == nullptr) {
    return false;
  }
  if (!has_extra_output_use && !has_extra_input_use) {
    return true;
  }

  if (outer_operand != nullptr && outer_operand_index.empty()) {
    if (std::optional<bool> hint = alias_info->MayAlias(
            outer_operand, outer_operand_index, fusion, user_index)) {
      return *hint;
    }
  }

  if (has_extra_output_use || fusion->IsCustomFusion() ||
      output_source->opcode() != HloOpcode::kDynamicUpdateSlice ||
      !output_source_idx.empty() || crossed_nested_fusion_below_output_source) {
    return false;
  }

  using Pos = std::pair<const HloInstruction*, ShapeIndex>;
  std::queue<Pos> base_q;
  absl::flat_hash_set<Pos> base_visited;
  auto enqueue_base = [&](const HloInstruction* inst, ShapeIndex idx) {
    Pos pos{inst, std::move(idx)};
    if (base_visited.insert(pos).second) {
      base_q.push(std::move(pos));
    }
  };

  std::queue<Pos> slice_q;
  absl::flat_hash_set<Pos> slice_visited;
  auto enqueue_slice = [&](const HloInstruction* inst, ShapeIndex idx) {
    Pos pos{inst, std::move(idx)};
    if (slice_visited.insert(pos).second) {
      slice_q.push(std::move(pos));
    }
  };

  for (const auto& [inst, idx] : input_spine) {
    enqueue_base(inst, idx);
  }

  while (!base_q.empty()) {
    auto [base_inst, base_idx] = std::move(base_q.front());
    base_q.pop();
    if (base_inst == root) {
      return false;
    }
    for (const HloInstruction* u : base_inst->users()) {
      if (!base_idx.empty()) {
        if (u->opcode() != HloOpcode::kGetTupleElement) {
          return false;
        }
        if (u->tuple_index() != base_idx.front()) {
          continue;
        }
        enqueue_base(u, ShapeIndex(base_idx.begin() + 1, base_idx.end()));
        continue;
      }
      if (u == output_source) {
        if (u->OperandIndices(base_inst).size() != 1 ||
            u->operand(0) != base_inst) {
          return false;
        }
        continue;
      }
      if (u->opcode() == HloOpcode::kTuple) {
        for (int64_t op_no : u->OperandIndices(base_inst)) {
          enqueue_base(u, ShapeIndex{op_no});
        }
        continue;
      }
      if (alias_info->IsNoOpForAliasAnalysis(u) ||
          (u->opcode() == HloOpcode::kReshape &&
           ShapeUtil::ReshapeIsBitcast(u->operand(0)->shape(), u->shape()))) {
        enqueue_base(u, ShapeIndex{});
        continue;
      }
      if (IsMatchingInPlaceDusReadSlice(u, base_inst, output_source)) {
        enqueue_slice(u, ShapeIndex{});
        continue;
      }
      return false;
    }
  }

  while (!slice_q.empty()) {
    auto [slice_inst, slice_idx] = std::move(slice_q.front());
    slice_q.pop();
    if (slice_inst == root) {
      return false;
    }
    for (const HloInstruction* u : slice_inst->users()) {
      if (!slice_idx.empty()) {
        if (u->opcode() != HloOpcode::kGetTupleElement) {
          return false;
        }
        if (u->tuple_index() != slice_idx.front()) {
          continue;
        }
        enqueue_slice(u, ShapeIndex(slice_idx.begin() + 1, slice_idx.end()));
        continue;
      }
      if (u == output_source) {
        if (u->OperandIndices(slice_inst).size() != 1 ||
            u->operand(1) != slice_inst) {
          return false;
        }
        continue;
      }
      if (u->opcode() == HloOpcode::kTuple) {
        for (int64_t op_no : u->OperandIndices(slice_inst)) {
          enqueue_slice(u, ShapeIndex{op_no});
        }
        continue;
      }
      if (u->opcode() == HloOpcode::kBitcast ||
          (u->opcode() == HloOpcode::kReshape &&
           ShapeUtil::ReshapeIsBitcast(u->operand(0)->shape(), u->shape()))) {
        enqueue_slice(u, ShapeIndex{});
        continue;
      }
      if (u->opcode() == HloOpcode::kCopy) {
        return false;
      }
      bool all_elementwise = true;
      for (int64_t op_no : u->OperandIndices(slice_inst)) {
        if (!u->IsElementwiseOnOperand(op_no)) {
          all_elementwise = false;
          break;
        }
      }
      if (all_elementwise) {
        enqueue_slice(u, ShapeIndex{});
        continue;
      }
      return false;
    }
  }

  return true;
}

// CalculatePostOrderSchedule traverses a module and assign a ordinal to each
// instruction based the postorder dependency.
int64_t CalculatePostOrderScheduleHelper(
    const HloComputation* comp, int64_t start_ordinal,
    absl::flat_hash_map<HloInstruction*, int64_t>* ordinal_map) {
  int64_t ordinal = start_ordinal;
  for (HloInstruction* instruction : comp->MakeInstructionPostOrder()) {
    if (instruction->opcode() == HloOpcode::kCall ||
        instruction->opcode() == HloOpcode::kAsyncStart ||
        instruction->opcode() == HloOpcode::kConditional) {
      for (const HloComputation* called_computation :
           instruction->called_computations()) {
        ordinal = CalculatePostOrderScheduleHelper(called_computation, ordinal,
                                                   ordinal_map);
      }
    }
    if (instruction->opcode() == HloOpcode::kWhile) {
      ordinal = CalculatePostOrderScheduleHelper(instruction->while_condition(),
                                                 ordinal, ordinal_map);
      ordinal = CalculatePostOrderScheduleHelper(instruction->while_body(),
                                                 ordinal, ordinal_map);
    }
    // It's possible that in some unit tests the computation graph is not
    // flatten (meaning we could have multiple callers for one computation). In
    // that case the oridinal_map will see the instruction multiple times. We
    // consider that case to be ok as it only shows up in unit tests.
    VLOG(4) << "Add instruction " << instruction->name()
            << " to ordinal map with ordinal " << ordinal;
    ordinal_map->insert({instruction, ordinal++});
  }
  return ordinal;
}

absl::flat_hash_map<HloInstruction*, int64_t> CalculatePostOrderSchedule(
    const HloModule& module) {
  absl::flat_hash_map<HloInstruction*, int64_t> map;
  CalculatePostOrderScheduleHelper(module.entry_computation(), 0, &map);
  return map;
}

// Mirrors `MayUseOperandValue` in `hlo_value.cc`: instructions that pass nested
// or tuple values through transparently do not record an `HloUse` unless they
// are a computation root holding `operand_value`.
bool MayUseOperandValue(const ShapeIndex& operand_index,
                        const HloInstruction* user) {
  switch (user->opcode()) {
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kCopy:
      return operand_index.empty();
    case HloOpcode::kTuple:
      return false;
    default:
      return true;
  }
}

// Maximum number of users scanned directly before caching the filtered
// call-boundary users of an instruction across PropagateForValue calls.
constexpr int64_t kMaxCallBoundaryUsersToScan = 8;

// Returns true if `callsite`'s opcode is enabled in `options` as a call
// boundary (without checking execution threads or scan associativity).
bool IsCallBoundaryCandidate(const HloInstruction* callsite,
                             const HloCallBoundaryOptions& options) {
  switch (callsite->opcode()) {
    case HloOpcode::kCall:
      return options.include_calls;
    case HloOpcode::kWhile:
    case HloOpcode::kConditional:
    case HloOpcode::kAsyncStart:
      return options.include_control_flow;
    case HloOpcode::kFusion:
      return options.include_fusions;
    case HloOpcode::kScan:
      return options.include_associative_scans;
    default:
      return false;
  }
}

// Returns true if `inst` may propagate across a call boundary in
// `PropagateCallerOutputToCallees` or `PropagateCallerOperandToCallees`
// (`kWhile` is routed through `PropagateWhileBoundary` regardless of
// `options.include_control_flow`).
bool IsCallerBoundaryCandidate(const HloInstruction* inst,
                               const HloCallBoundaryOptions& options) {
  return inst->opcode() == HloOpcode::kWhile ||
         IsCallBoundaryCandidate(inst, options);
}

}  // namespace
using absl::StrAppend;
using absl::StrCat;

HloDataflowAnalysis::HloDataflowAnalysis(
    const HloModule& module, bool ssa_form, bool bitcast_defines_value,
    absl::flat_hash_set<absl::string_view> execution_threads,
    bool propagate_through_calls, bool propagate_through_control_flow)
    : module_(module),
      execution_threads_(std::move(execution_threads)),
      ssa_form_(ssa_form),
      bitcast_defines_value_(bitcast_defines_value),
      propagate_through_calls_(propagate_through_calls),
      propagate_through_control_flow_(propagate_through_control_flow),
      call_graph_(CallGraph::Build(&module)) {}

bool HloDataflowAnalysis::IsPassthrough(
    const HloInstruction* instruction) const {
  CHECK_NE(instruction, nullptr);
  return !passthrough_instructions_.empty() &&
         passthrough_instructions_.contains(instruction);
}

const HloInstruction* HloDataflowAnalysis::UnwrapPassthrough(
    const HloInstruction* inst) const {
  while (inst != nullptr && IsPassthrough(inst)) {
    inst = inst->operand(0);
  }
  return inst;
}

bool HloDataflowAnalysis::AreTransitiveUsesElementwiseOrTuple(
    const HloInstruction* inst) {
  absl::flat_hash_set<const HloInstruction*> visited;
  absl::InlinedVector<const HloInstruction*, 4> stack;
  stack.push_back(inst);
  while (!stack.empty()) {
    const HloInstruction* current = stack.back();
    stack.pop_back();
    visited.insert(current);
    for (const HloInstruction* user : current->users()) {
      // Found a user that is non-elementwise on current instruction.
      for (const int64_t use_index : user->OperandIndices(current)) {
        if (!user->IsElementwiseOnOperand(use_index) &&
            user->opcode() != HloOpcode::kTuple) {
          return false;
        }
      }
      if (!visited.contains(user)) {
        stack.push_back(user);
      }
    }
  }
  return true;
}

bool HloDataflowAnalysis::ValueIsDefinedAt(const HloInstruction* instruction,
                                           const ShapeIndex& index) const {
  const HloValueSet& value_set = GetValueSet(instruction, index);
  if (value_set.values().size() != 1) {
    return false;
  }
  return value_set.GetUniqueValue().defining_instruction() == instruction;
}

const HloValue& HloDataflowAnalysis::GetValueDefinedAt(
    const HloInstruction* instruction, const ShapeIndex& index) const {
  CHECK(ValueIsDefinedAt(instruction, index)) << instruction->ToString();
  return GetUniqueValueAt(instruction, index);
}

HloValue& HloDataflowAnalysis::GetValueDefinedAt(
    const HloInstruction* instruction, const ShapeIndex& index) {
  CHECK(ValueIsDefinedAt(instruction, index));
  return GetUniqueValueAt(instruction, index);
}

HloValue* HloDataflowAnalysis::NewHloValue(HloInstruction* instruction,
                                           const ShapeIndex& index,
                                           bool is_phi) {
  const int64_t value_id = NewValueId();
  auto result =
      values_.insert({value_id, std::make_unique<HloValue>(
                                    value_id, instruction, index, is_phi)});
  CHECK(result.second);

  VLOG(4) << "NewHloValue = " << result.first->second->ToShortString();

  return result.first->second.get();
}

void HloDataflowAnalysis::MarkValueForDeletion(HloValue::Id value_id) {
  const HloValue& value = GetValue(value_id);
  VLOG(4) << "MarkValueForDeletion(" << value.ToShortString() << ")";

  value_ids_to_delete_.push_back(value_id);
}

void HloDataflowAnalysis::DeleteMarkedValues() {
  // Use a set to prevent deleting an id twice.
  absl::flat_hash_set<HloValue::Id> id_set(value_ids_to_delete_.begin(),
                                           value_ids_to_delete_.end());
  if constexpr (tsl::kIsDebugBuild) {
    // Verify that no marked-for-deletion values are in any of the value sets.
    for (const auto& pair : value_sets_) {
      const HloInstruction* instruction = pair.first;
      const InstructionValueSet& instruction_value_set = *pair.second;
      for (const auto& index_value_set : instruction_value_set) {
        const HloValueSet& value_set = index_value_set.second;
        for (const HloValue* value : value_set.values()) {
          DCHECK(!id_set.contains(value->id()))
              << "Value " << value->ToShortString()
              << " marked for deletion, but still exists in value set for "
                 "instruction "
              << instruction->name();
        }
      }
    }
  }

  for (HloValue::Id value_id : id_set) {
    values_.erase(value_id);
  }
  value_ids_to_delete_.clear();
}

std::string HloDataflowAnalysis::ToString() const {
  std::string out =
      StrCat("HloDataflowAnalysis, module ", module_.name(), "\n");
  StrAppend(&out, "  Instruction value sets:\n");
  for (const HloComputation* computation : module_.computations()) {
    if (!HloInstruction::IsThreadIncluded(computation->execution_thread(),
                                          execution_threads_)) {
      continue;
    }
    for (const HloInstruction* instruction : computation->instructions()) {
      StrAppend(&out, "Instruction: \n  ", instruction->name(), ":\n");
      if (instruction->shape().IsTuple()) {
        GetInstructionValueSet(instruction)
            .ForEachElement([this, &instruction, &out](
                                const ShapeIndex& index,
                                const HloValueSet& value_set) {
              StrAppend(&out, "      tuple index ", index.ToString(), ":\n");
              for (const HloValue* value : value_set.values()) {
                StrAppend(&out, "        ", value->ToShortString(),
                          ValueIsDefinedAt(instruction, index) ? " (def)" : "",
                          "\n");
              }
            });
      } else {
        const HloValueSet& top_level_value_set =
            GetValueSet(instruction, /*index=*/{});
        for (const HloValue* value : top_level_value_set.values()) {
          StrAppend(&out, "      ", value->ToShortString(),
                    ValueIsDefinedAt(instruction) ? " (def)" : "", "\n");
        }
      }
    }
  }
  StrAppend(&out, "  HloValues:\n");
  for (const HloValue* value : values()) {
    StrAppend(&out, value->ToString(/*indent=*/4));
  }
  return out;
}

bool HloDataflowAnalysis::Phi(
    HloInstruction* instruction,
    absl::Span<const InstructionValueSet* const> inputs) {
  CHECK(ssa_form_);
  VLOG(4) << "Phi(" << instruction->name() << ")";
  VLOG(5) << "instruction value set = "
          << GetInstructionValueSet(instruction).ToString();
  for (const InstructionValueSet* input : inputs) {
    VLOG(5) << "input value set = " << input->ToString();
  }

  if (bitcast_defines_value_) {
    absl::c_for_each(inputs, [&](const InstructionValueSet* input) {
      DCHECK(ShapeUtil::Compatible(instruction->shape(), input->shape()));
    });
  } else {
    const Shape& shape = instruction->shape();
    PrimitiveType ty = shape.element_type();
    bool is_array = shape.IsArray();
    absl::c_for_each(inputs, [&](const InstructionValueSet* input) {
      DCHECK(
          ty == input->shape().element_type() &&
          (!is_array ||
           ShapeUtil::ElementsIn(shape) ==
               ShapeUtil::ElementsIn(input->shape()) ||
           ShapeUtil::ArraySize(shape) == ShapeUtil::ArraySize(input->shape())))
          << shape.ToString() << " vs." << input->shape().ToString();
    });
  }

  bool changed = false;
  for (auto& pair : GetInstructionValueSet(instruction)) {
    const ShapeIndex& index = pair.first;
    HloValueSet& value_set = pair.second;

    // Positions with phi values should never have more than one value in the
    // value set.
    CHECK_LE(value_set.values().size(), 1);
    const HloValue* current_value =
        value_set.values().size() == 1 ? value_set.values()[0] : nullptr;

    // Construct a vector of value IDs of the inputs.
    std::vector<HloValue::Id> input_value_ids;
    for (const InstructionValueSet* input : inputs) {
      for (const HloValue* value : input->element(index).values()) {
        input_value_ids.push_back(value->id());
      }
    }

    // Remove the existing phi value (if it exists). The phi can be its own
    // input, for example, in while body parameters where the body passes
    // through the parameter value.
    bool current_value_defined_here =
        (current_value != nullptr &&
         current_value->defining_instruction() == instruction &&
         current_value->defining_index() == index);

    VLOG(5) << "after input_value_ids.size = " << input_value_ids.size();
    if (input_value_ids.empty()) {
      // A value set which has at least one element should never have its value
      // set reduced to zero elements. During dataflow value sets only can go
      // from empty to non-empty, not the reverse.
      CHECK_EQ(value_set.values().size(), 0)
          << "Instruction " << instruction->name() << " at index " << index
          << " previously had non-empty value set. Value set: " << value_set;
    } else if (input_value_ids.size() == 1) {
      // Only a single value reaches this point. There should be no phi, and
      // this value set should contain this single value.
      const HloValue& new_value = GetValue(input_value_ids[0]);
      if (current_value == nullptr) {
        value_set.Clear();
        value_set.AddValue(&new_value);
        changed = true;
      } else if (current_value != &new_value) {
        if (current_value_defined_here) {
          // Remove the existing phi.
          MarkValueForDeletion(current_value->id());
        }
        value_set.Clear();
        value_set.AddValue(&new_value);
        changed = true;
      }
    } else {
      // Multiple distinct values reach this point. A phi value is
      // necessary.
      CHECK_GT(input_value_ids.size(), 1);
      bool phi_defined_here =
          current_value_defined_here && current_value->is_phi();
      if (current_value == nullptr || !phi_defined_here) {
        value_set.Clear();
        value_set.AddValue(NewHloValue(instruction, index, /*is_phi=*/true));

        std::vector<HloValue*> inputs;
        inputs.reserve(input_value_ids.size());
        for (HloValue::Id id : input_value_ids) {
          inputs.push_back(&GetValue(id));
        }
        // Register the phi into phi graph.
        phi_graph_.RegisterPhi(*value_set.values()[0], inputs);
        changed = true;
      } else if (phi_defined_here) {
        std::vector<HloValue*> new_inputs;
        new_inputs.reserve(input_value_ids.size());
        for (HloValue::Id id : input_value_ids) {
          new_inputs.push_back(&GetValue(id));
        }

        if (!phi_graph_.InputsEqualTo(*current_value, new_inputs)) {
          VLOG(1) << current_value->ToShortString() << " has new phi inputs: ";
          // Update phi inputs.
          phi_graph_.RegisterPhi(*current_value, new_inputs);
          changed = true;
        }
      }
    }
  }
  return changed;
}

const HloValue& HloDataflowAnalysis::GetValue(HloValue::Id value_id) const {
  DCHECK(values_.contains(value_id)) << "Value not found: " << value_id;
  return *values_.find(value_id)->second;
}

HloValue& HloDataflowAnalysis::GetValue(HloValue::Id value_id) {
  DCHECK(values_.contains(value_id)) << "Value not found: " << value_id;
  return *values_.find(value_id)->second;
}

HloValueSet HloDataflowAnalysis::GetFlattenedValueSet(
    const HloInstruction* instruction) const {
  HloValueSet value_set;

  const InstructionValueSet& value_set_tree =
      GetInstructionValueSet(instruction);

  std::vector<const HloValueSet*> all_sets;
  for (auto& pair : value_set_tree) {
    const HloValueSet& value_set = pair.second;
    all_sets.push_back(&value_set);
  }
  value_set.AssignUnionOf(all_sets);

  return value_set;
}

const HloValueSet& HloDataflowAnalysis::GetValueSet(
    const HloInstruction* instruction, const ShapeIndex& index) const {
  CHECK(ShapeUtil::IndexIsValid(instruction->shape(), index));
  return GetInstructionValueSet(instruction).element(index);
}

HloValueSet& HloDataflowAnalysis::GetMutableValueSet(
    const HloInstruction* instruction, const ShapeIndex& index) {
  return *GetInstructionValueSet(instruction).mutable_element(index);
}

const HloValueSet& HloDataflowAnalysis::GetValueSet(
    const HloPosition& position) const {
  return GetValueSet(position.instruction, position.index);
}

bool HloDataflowAnalysis::UpdateBitcastValueSet(HloInstruction* bitcast) {
  CHECK_EQ(bitcast->opcode(), HloOpcode::kBitcast);
  const InstructionValueSet& operand_set =
      GetInstructionValueSet(bitcast->operand(0));
  InstructionValueSet& bitcast_set = GetInstructionValueSet(bitcast);
  if (!bitcast_defines_value_ && operand_set != bitcast_set) {
    bitcast_set = operand_set;
    return true;
  }
  return false;
}

bool HloDataflowAnalysis::UpdateSendValueSet(HloInstruction* send) {
  CHECK_EQ(send->opcode(), HloOpcode::kSend);
  bool changed = false;
  // Send forwards the operand value to the output tuple at {0}.
  for (auto& pair : GetInstructionValueSet(send->operand(0))) {
    const ShapeIndex& operand_index = pair.first;
    const HloValueSet& operand_value_set = pair.second;

    ShapeIndex index = {0};
    for (int64_t i : operand_index) {
      index.push_back(i);
    }

    HloValueSet& value_set = GetMutableValueSet(send, index);
    if (value_set != operand_value_set) {
      value_set = operand_value_set;
      changed = true;
    }
  }
  return changed;
}

bool HloDataflowAnalysis::UpdateAsyncChainOperandValueSet(
    HloInstruction* async_op, int64_t operand_index,
    const HloInstruction* operand) {
  CHECK(async_op->opcode() == HloOpcode::kAsyncStart ||
        async_op->opcode() == HloOpcode::kAsyncUpdate);
  CHECK_NE(operand, nullptr);
  bool changed = false;

  ShapeUtil::ForEachSubshape(
      operand->shape(), [&](const Shape& subshape, const ShapeIndex& index) {
        if (!subshape.IsArray() && !subshape.IsToken()) {
          return;
        }
        const HloValueSet& operand_value_set = GetValueSet(operand, index);

        ShapeIndex output_index = {0, operand_index};
        output_index.insert(output_index.end(), index.begin(), index.end());
        CHECK(ShapeUtil::IndexIsValid(async_op->shape(), output_index));

        HloValueSet& value_set = GetMutableValueSet(async_op, output_index);
        if (value_set != operand_value_set) {
          value_set = operand_value_set;
          changed = true;
        }
      });
  return changed;
}

bool HloDataflowAnalysis::UpdateAsyncChainOutputValueSet(
    HloInstruction* async_op) {
  CHECK(async_op->IsAsynchronous());
  bool changed = false;
  bool is_thread_included =
      propagate_through_control_flow_ &&
      HloInstruction::IsThreadIncluded(async_op->async_execution_thread(),
                                       execution_threads_);

  if (!is_thread_included && async_op->opcode() == HloOpcode::kAsyncStart) {
    // AsyncStart in a non-included thread has the output values defined, no
    // need to propagate.
    return changed;
  }

  if (is_thread_included) {
    HloComputation* wrapped_comp = async_op->async_wrapped_computation();
    if (wrapped_comp == nullptr) {
      return changed;
    }
    // An async-start wrapping dynamic-update-slice forwards its destination
    // operand, which the update is written into in place, when that operand is
    // bound on the start.
    const HloInstruction* root = wrapped_comp->root_instruction();
    const HloInstruction* source = root;
    if (async_op->opcode() == HloOpcode::kAsyncStart &&
        root->opcode() == HloOpcode::kDynamicUpdateSlice &&
        root->operand(0)->opcode() == HloOpcode::kParameter) {
      int64_t dst_param = root->operand(0)->parameter_number();
      if (dst_param < async_op->operand_count()) {
        source = async_op->operand(dst_param);
      }
    }
    ShapeUtil::ForEachSubshape(
        source->shape(), [&](const Shape& subshape, const ShapeIndex& index) {
          if (!subshape.IsArray() && !subshape.IsToken()) {
            return;
          }
          const HloValueSet& source_value_set = GetValueSet(source, index);

          ShapeIndex output_index = async_op->opcode() == HloOpcode::kAsyncDone
                                        ? ShapeIndex{}
                                        : ShapeIndex{1};
          output_index.insert(output_index.end(), index.begin(), index.end());
          if (!ShapeUtil::IndexIsValid(async_op->shape(), output_index) ||
              !ShapeUtil::Compatible(
                  subshape,
                  ShapeUtil::GetSubshape(async_op->shape(), output_index))) {
            // if the output is not bound, or a subshape is not bound yet, skip.
            return;
          }

          HloValueSet& value_set = GetMutableValueSet(async_op, output_index);
          if (value_set != source_value_set) {
            value_set = source_value_set;
            changed = true;
          }
        });
  } else {
    CHECK(async_op->opcode() == HloOpcode::kAsyncUpdate ||
          async_op->opcode() == HloOpcode::kAsyncDone);
    // Forward from previous async instruction in the chain.
    const HloInstruction* operand = async_op->operand(0);
    ShapeUtil::ForEachSubshape(operand->shape(), [&](const Shape& subshape,
                                                     const ShapeIndex& index) {
      if ((!subshape.IsArray() && !subshape.IsToken()) || index.front() != 1) {
        return;
      }
      const HloValueSet& operand_value_set = GetValueSet(operand, index);

      ShapeIndex output_index;
      if (async_op->opcode() == HloOpcode::kAsyncUpdate) {
        output_index = index;
      } else {  // AsyncDone
        output_index.insert(output_index.end(), index.begin() + 1, index.end());
      }

      if (!ShapeUtil::IndexIsValid(async_op->shape(), output_index) ||
          !ShapeUtil::Compatible(
              subshape,
              ShapeUtil::GetSubshape(async_op->shape(), output_index))) {
        // if the output is not bound, or a subshape is not bound yet, skip.
        return;
      }

      HloValueSet& value_set = GetMutableValueSet(async_op, output_index);
      if (value_set != operand_value_set) {
        value_set = operand_value_set;
        changed = true;
      }
    });
  }
  return changed;
}

bool HloDataflowAnalysis::UpdateAsyncStartValueSet(
    HloInstruction* async_start) {
  CHECK_EQ(async_start->opcode(), HloOpcode::kAsyncStart);
  bool changed = false;
  // AsyncStart forwards the operand values to element {0} of its output.
  for (int64_t i = 0; i < async_start->operand_count(); ++i) {
    changed |= UpdateAsyncChainOperandValueSet(async_start, i,
                                               async_start->operand(i));
  }
  if (!propagate_through_control_flow_) {
    return changed;
  }

  // AsyncStart forwards the async wrapped computation values to element {1} of
  // its output.
  changed |= UpdateAsyncChainOutputValueSet(async_start);
  return changed;
}

bool HloDataflowAnalysis::UpdateAsyncUpdateValueSet(
    HloInstruction* async_update) {
  CHECK_EQ(async_update->opcode(), HloOpcode::kAsyncUpdate);
  bool changed = false;
  // 1. Update bound operands (index 0). Only traverse chain operands if the
  // start is reachable in scope (not null across a while loop boundary).
  const HloAsyncInstruction* async_update_inst =
      (async_update != nullptr) ? DynCast<HloAsyncInstruction>(async_update)
                                : nullptr;
  if (async_update_inst != nullptr &&
      async_update_inst->async_chain_start() != nullptr &&
      DynCast<HloAsyncStartInstruction>(
          async_update_inst->async_chain_start()) != nullptr) {
    std::vector<const HloInstruction*> async_bound_operands =
        hlo_instruction_utils::async::GetAsyncBoundOperands(async_update_inst);
    for (int64_t i = 0; i < async_bound_operands.size(); ++i) {
      changed |= UpdateAsyncChainOperandValueSet(async_update, i,
                                                 async_bound_operands[i]);
    }
  }

  const HloInstruction* async_operand =
      UnwrapPassthrough(async_update->operand(0));
  bool is_loop_crossing =
      async_operand->opcode() == HloOpcode::kGetTupleElement ||
      async_operand->opcode() == HloOpcode::kTuple ||
      async_operand->opcode() == HloOpcode::kWhile ||
      async_operand->opcode() == HloOpcode::kParameter;
  bool is_slice_or_copy =
      is_loop_crossing && WrapsSliceOrCrossBufferSlice(async_update);

  if (!is_slice_or_copy) {
    // 2. Update the output values from wrapped computation (index 1)
    changed |= UpdateAsyncChainOutputValueSet(async_update);
    return changed;
  }

  const HloInstruction* prev_chain = async_update->operand(0);
  ShapeUtil::ForEachSubshape(
      async_update->shape(),
      [&](const Shape& subshape, const ShapeIndex& index) {
        if (!subshape.IsArray() && !subshape.IsToken()) {
          return;
        }
        if (index.empty() || index.front() == 0) {
          return;
        }
        const HloValueSet& operand_value_set = GetValueSet(prev_chain, index);
        HloValueSet& value_set = GetMutableValueSet(async_update, index);
        if (value_set != operand_value_set) {
          value_set = operand_value_set;
          changed = true;
        }
      });
  return changed;
}

bool HloDataflowAnalysis::UpdateAsyncDoneValueSet(HloInstruction* async_done) {
  CHECK_EQ(async_done->opcode(), HloOpcode::kAsyncDone);
  const HloInstruction* async_operand =
      UnwrapPassthrough(async_done->operand(0));
  bool is_loop_crossing =
      async_operand->opcode() == HloOpcode::kGetTupleElement ||
      async_operand->opcode() == HloOpcode::kTuple ||
      async_operand->opcode() == HloOpcode::kWhile ||
      async_operand->opcode() == HloOpcode::kParameter;
  bool is_slice_or_copy =
      is_loop_crossing && WrapsSliceOrCrossBufferSlice(async_done);
  // For loop-crossing chains where async-done wraps a dynamic-slice,
  // dynamic-update-slice or cross_buffer_slice fusion (e.g. a prefetch started
  // in a previous iteration), forward the value set from operand tuple index 1
  // directly.
  if (!is_slice_or_copy) {
    return UpdateAsyncChainOutputValueSet(async_done);
  }
  bool changed = false;
  ShapeUtil::ForEachSubshape(
      async_done->operand(0)->shape(),
      [&](const Shape& subshape, const ShapeIndex& index) {
        if ((!subshape.IsArray() && !subshape.IsToken()) ||
            index.front() != 1) {
          return;
        }
        ShapeIndex output_index(index.begin() + 1, index.end());
        HloValueSet& value_set = GetMutableValueSet(async_done, output_index);
        const HloValueSet& operand_value_set =
            GetValueSet(async_done->operand(0), index);
        if (value_set != operand_value_set) {
          value_set = operand_value_set;
          changed = true;
        }
      });
  return changed;
}

bool HloDataflowAnalysis::UpdateCopyStartValueSet(HloInstruction* copy_start) {
  CHECK_EQ(copy_start->opcode(), HloOpcode::kCopyStart);
  bool changed = false;
  // CopyStart forwards the operand value to element {1} of its output.
  const HloValueSet& operand_value_set = GetValueSet(copy_start->operand(0));
  HloValueSet& value_set = GetMutableValueSet(copy_start, {1});
  if (value_set != operand_value_set) {
    value_set = operand_value_set;
    changed = true;
  }
  return changed;
}

bool HloDataflowAnalysis::UpdateCopyDoneValueSet(HloInstruction* copy_done) {
  CHECK_EQ(copy_done->opcode(), HloOpcode::kCopyDone);
  bool changed = false;
  // CopyDone forwards the operand value at {0} to element {} of its output.
  const HloValueSet& operand_value_set =
      GetValueSet(copy_done->operand(0), {0});
  HloValueSet& value_set = GetMutableValueSet(copy_done);
  if (value_set != operand_value_set) {
    value_set = operand_value_set;
    changed = true;
  }
  return changed;
}

bool HloDataflowAnalysis::UpdateRecvDoneValueSet(HloInstruction* recv_done) {
  CHECK_EQ(recv_done->opcode(), HloOpcode::kRecvDone);
  bool changed = false;
  // RecvDone forwards the operand value at {0} to element {0} of its output.
  for (auto& pair : GetInstructionValueSet(recv_done)) {
    ShapeIndex& index = pair.first;
    HloValueSet& value_set = pair.second;

    if (index.empty() || index[0] != 0) {
      continue;
    }

    const HloValueSet& operand_value_set =
        GetValueSet(recv_done->operand(0), index);
    if (value_set != operand_value_set) {
      value_set = operand_value_set;
      changed = true;
    }
  }
  return changed;
}

bool HloDataflowAnalysis::UpdateCallValueSet(HloInstruction* call) {
  if (!propagate_through_calls_) {
    return false;
  }
  CHECK_EQ(call->opcode(), HloOpcode::kCall);
  if (!HloInstruction::IsThreadIncluded(call->to_apply()->execution_thread(),
                                        execution_threads_)) {
    return false;
  }
  InstructionValueSet& value_set = GetInstructionValueSet(call);
  InstructionValueSet& root_value_set =
      GetInstructionValueSet(call->to_apply()->root_instruction());
  if (value_set != root_value_set) {
    value_set = root_value_set;
    return true;
  }
  return false;
}

bool HloDataflowAnalysis::UpdateConditionalValueSet(
    HloInstruction* conditional) {
  if (!propagate_through_control_flow_) {
    return false;
  }
  CHECK_EQ(conditional->opcode(), HloOpcode::kConditional);
  std::vector<const InstructionValueSet*> inputs(conditional->branch_count());
  for (int j = 0; j < conditional->branch_count(); ++j) {
    inputs[j] = &GetInstructionValueSet(
        conditional->branch_computation(j)->root_instruction());
  }
  if (ssa_form_) {
    return Phi(conditional, inputs);
  }
  return GetInstructionValueSet(conditional).AssignUnionOf(inputs);
}

bool HloDataflowAnalysis::UpdateCopyValueSet(HloInstruction* copy) {
  CHECK_EQ(copy->opcode(), HloOpcode::kCopy);
  bool changed = false;
  for (auto& pair : GetInstructionValueSet(copy)) {
    const ShapeIndex& index = pair.first;
    if (index.empty()) {
      // kCopy shallow copies and thus defines the top-level value so nothing to
      // update.
      continue;
    }

    HloValueSet& value_set = pair.second;
    HloValueSet& operand_value_set =
        GetMutableValueSet(copy->operand(0), index);
    if (value_set != operand_value_set) {
      value_set = operand_value_set;
      changed = true;
    }
  }
  return changed;
}

// TODO(b/564982870): Rename this method now that it handles more than just
// optimization barriers.
bool HloDataflowAnalysis::UpdateOptimizationBarrierValueSet(
    HloInstruction* barrier) {
  // Optimization Barriers and configured passthrough instructions forward their
  // single operand across all shape indices, including the top level value.
  CHECK(barrier->opcode() == HloOpcode::kOptimizationBarrier ||
        barrier->IsCustomCall(kCallMarkerAfterTarget) ||
        IsPassthrough(barrier));
  bool changed = false;
  for (auto& pair : GetInstructionValueSet(barrier)) {
    const ShapeIndex& index = pair.first;
    HloValueSet& value_set = pair.second;
    HloValueSet& operand_value_set =
        GetMutableValueSet(barrier->operand(0), index);
    if (value_set != operand_value_set) {
      value_set = operand_value_set;
      changed = true;
    }
  }
  return changed;
}

bool HloDataflowAnalysis::UpdateAddDependencyValueSet(
    HloInstruction* add_dependency) {
  // AddDependency just forwards the value of its zero-th operand.
  CHECK_EQ(add_dependency->opcode(), HloOpcode::kAddDependency);
  const InstructionValueSet& operand_set =
      GetInstructionValueSet(add_dependency->operand(0));
  InstructionValueSet& add_dependency_set =
      GetInstructionValueSet(add_dependency);
  if (operand_set != add_dependency_set) {
    add_dependency_set = operand_set;
    return true;
  }
  return false;
}

bool HloDataflowAnalysis::UpdateGetTupleElementValueSet(HloInstruction* gte) {
  CHECK_EQ(gte->opcode(), HloOpcode::kGetTupleElement);
  bool changed = false;
  // The GetTupleElement instruction forwards the values from the specified
  // tuple element.
  for (auto& pair : GetInstructionValueSet(gte)) {
    const ShapeIndex& index = pair.first;
    HloValueSet& value_set = pair.second;

    // The corresponding ShapeIndex of the operand is simply the GTE ShapeIndex
    // with the tuple element number prefixed.
    ShapeIndex operand_index = {gte->tuple_index()};
    for (int64_t i : index) {
      operand_index.push_back(i);
    }

    HloValueSet& operand_value_set =
        GetMutableValueSet(gte->operand(0), operand_index);
    if (value_set != operand_value_set) {
      value_set = operand_value_set;
      changed = true;
    }
  }
  return changed;
}

bool HloDataflowAnalysis::UpdateParameterValueSet(HloInstruction* parameter) {
  CHECK_EQ(parameter->opcode(), HloOpcode::kParameter);
  const CallGraphNode& call_graph_node =
      call_graph_->GetNode(parameter->parent());

  // Subcomputations called in a parallel context (eg, map), dead computations,
  // or computations when cross computation propagation is disabled do not have
  // dataflow from the caller operands.
  if (call_graph_node.context() == CallContext::kEmbedded ||
      call_graph_node.caller_callsites().empty() ||
      (!propagate_through_calls_ && !propagate_through_control_flow_)) {
    return false;
  }
  CHECK_EQ(call_graph_node.context(), CallContext::kControlFlow);

  std::vector<const InstructionValueSet*> inputs;
  bool need_phi = false;
  for (const CallSite& callsite : call_graph_node.caller_callsites()) {
    const HloOpcode& opcode = callsite.instruction()->opcode();
    if (opcode == HloOpcode::kCall) {
      // The operand values of a call instruction are forwarded to the
      // respective parameter instruction of the subcomputation.
      if (propagate_through_calls_) {
        inputs.push_back(&GetInstructionValueSet(
            callsite.instruction()->operand(parameter->parameter_number())));
      }
    } else if (opcode == HloOpcode::kWhile) {
      if (!propagate_through_control_flow_) {
        continue;
      }
      // In a while instruction, the while operand (ie, the init value) and the
      // backedge are dataflow inputs to the parameter instruction. This is the
      // case for parameters of both the body and condition computations.
      CHECK_EQ(parameter->parameter_number(), 0);
      inputs.push_back(
          &GetInstructionValueSet(callsite.instruction()->operand(0)));
      // If the parameter *is not* the root, parameter state would be
      // updated by the root, otherwise don't consider it's current state
      // (InstructionValueSet) as we are recomputing its current state.
      if (parameter !=
          callsite.instruction()->while_body()->root_instruction()) {
        inputs.push_back(&GetInstructionValueSet(
            callsite.instruction()->while_body()->root_instruction()));
      }
      need_phi = true;
    } else if (opcode == HloOpcode::kConditional) {
      if (!propagate_through_control_flow_) {
        continue;
      }
      CHECK_EQ(parameter->parameter_number(), 0);
      auto conditional = callsite.instruction();
      // Conditional has branch_count+1 operands. Operand 0 is the branch_index,
      // operands 1 and onward are the arguments to the branch computations.
      //
      // If the parameter belongs to conditional's branch 0 computation, then
      // operand 1 is forwarded to this parameter instruction. If the parameter
      // belongs to conditional's branch 5 computation, then operand 6 is
      // forwarded to this parameter instruction.
      bool found_parent = false;
      for (int j = 0; j < conditional->branch_count(); ++j) {
        if (parameter->parent() == conditional->branch_computation(j)) {
          inputs.push_back(
              &GetInstructionValueSet(conditional->operand(j + 1)));
          found_parent = true;
          break;
        }
      }
      CHECK(found_parent);
      need_phi = true;
    } else if (opcode == HloOpcode::kAsyncStart) {
      if (!propagate_through_control_flow_) {
        continue;
      }
      const HloInstruction* async_done =
          callsite.instruction()->async_chain_done();
      // When an async chain crosses a while loop boundary, async_chain_done()
      // may be null. Use bound operands from the chain if reachable, otherwise
      // fall back to direct operands of async-start.
      const HloAsyncInstruction* async_done_inst =
          (async_done != nullptr) ? DynCast<HloAsyncInstruction>(async_done)
                                  : nullptr;
      const HloAsyncStartInstruction* async_start_inst =
          DynCast<HloAsyncStartInstruction>(callsite.instruction());
      if (async_done_inst != nullptr && async_start_inst != nullptr) {
        std::vector<const HloInstruction*> bound_operands;
        for (const HloInstruction* instr : async_start_inst->GetAsyncChain()) {
          int start_idx = (instr->opcode() == HloOpcode::kAsyncStart) ? 0 : 1;
          for (int i = start_idx; i < instr->operand_count(); ++i) {
            bound_operands.push_back(instr->operand(i));
          }
          if (instr == async_done_inst) {
            break;
          }
        }

        if (!bound_operands.empty() &&
            parameter->parameter_number() < bound_operands.size()) {
          inputs.push_back(&GetInstructionValueSet(
              bound_operands[parameter->parameter_number()]));
        } else {
          inputs.push_back(&GetInstructionValueSet(
              callsite.instruction()->operand(parameter->parameter_number())));
        }
      } else {
        inputs.push_back(&GetInstructionValueSet(
            callsite.instruction()->operand(parameter->parameter_number())));
      }
    } else if (opcode == HloOpcode::kAsyncUpdate ||
               opcode == HloOpcode::kAsyncDone) {
      // AsyncUpdate and AsyncDone do not define input operand values for
      // parameters of the wrapped computation.
    } else {
      LOG(FATAL) << "CallContext::kControlFlow computations should only be "
                    "called from call, while, conditional, or async-start "
                    "instructions, but got: "
                 << HloOpcodeString(opcode) << "(" << opcode << ")";
    }
  }

  if (inputs.empty()) {
    return false;
  }
  if (ssa_form_ && need_phi) {
    return Phi(parameter, inputs);
  }
  return GetInstructionValueSet(parameter).AssignUnionOf(inputs);
}

bool HloDataflowAnalysis::UpdateTupleValueSet(HloInstruction* tuple) {
  CHECK(tuple->opcode() == HloOpcode::kTuple ||
        tuple->IsCustomCall(kCallMarkerBeforeTarget));
  bool changed = false;
  for (int64_t i = 0; i < tuple->operands().size(); ++i) {
    // Copy the value set(s) of each operand into the respective position in the
    // kTuple instruction's value sets.
    for (auto& pair : GetInstructionValueSet(tuple->operand(i))) {
      const ShapeIndex& operand_index = pair.first;
      HloValueSet& operand_value_set = pair.second;

      ShapeIndex index = {i};
      for (int64_t op_index : operand_index) {
        index.push_back(op_index);
      }
      HloValueSet& value_set = GetMutableValueSet(tuple, index);

      if (value_set != operand_value_set) {
        value_set = operand_value_set;
        changed = true;
      }
    }
  }
  return changed;
}

bool HloDataflowAnalysis::UpdateWhileValueSet(HloInstruction* xla_while) {
  if (!propagate_through_control_flow_) {
    return false;
  }
  CHECK_EQ(xla_while->opcode(), HloOpcode::kWhile);
  const InstructionValueSet* const inputs[] = {
      &GetInstructionValueSet(xla_while->while_body()->root_instruction()),
      &GetInstructionValueSet(xla_while->operand(0))};
  if (ssa_form_) {
    return Phi(xla_while, inputs);
  }
  return GetInstructionValueSet(xla_while).AssignUnionOf(inputs);
}

bool HloDataflowAnalysis::UpdateAllGatherStartValueSet(
    HloInstruction* all_gather_start) {
  CHECK_EQ(all_gather_start->opcode(), HloOpcode::kAllGatherStart);
  bool changed = false;
  // AllGatherStart forwards the operand values to element {0} of its output.
  for (int64_t i = 0; i < all_gather_start->operand_count(); ++i) {
    const HloValueSet& operand_value_set =
        GetValueSet(all_gather_start->operand(i));

    ShapeIndex output_index = {0};
    if (all_gather_start->operand_count() > 1) {
      output_index.push_back(i);
    }

    HloValueSet& value_set = GetMutableValueSet(all_gather_start, output_index);
    if (value_set != operand_value_set) {
      value_set = operand_value_set;
      changed = true;
    }
  }
  return changed;
}

bool HloDataflowAnalysis::UpdateAllGatherDoneValueSet(
    HloInstruction* all_gather_done) {
  CHECK_EQ(all_gather_done->opcode(), HloOpcode::kAllGatherDone);
  bool changed = false;
  // AllGatherDone forwards the operand value at {1} to its output. If the
  // output is a tuple, then that tuple is defined by all-gather-done, so
  // only update the value set for tuple leaf elements (arrays).
  for (auto& pair : GetInstructionValueSet(all_gather_done)) {
    const ShapeIndex& output_index = pair.first;
    HloValueSet& value_set = pair.second;

    if (!ShapeUtil::GetSubshape(all_gather_done->shape(), output_index)
             .IsArray()) {
      continue;
    }
    ShapeIndex operand_index = {1};
    for (int64_t i : output_index) {
      operand_index.push_back(i);
    }

    const HloValueSet& operand_value_set =
        GetValueSet(all_gather_done->operand(0), operand_index);
    if (value_set != operand_value_set) {
      value_set = operand_value_set;
      changed = true;
    }
  }
  return changed;
}

bool HloDataflowAnalysis::UpdateAllReduceDoneValueSet(
    HloInstruction* all_reduce_done) {
  CHECK_EQ(all_reduce_done->opcode(), HloOpcode::kAllReduceDone);
  bool changed = false;
  // AllReduceDone forwards its only operand.
  for (auto& pair : GetInstructionValueSet(all_reduce_done)) {
    const ShapeIndex& output_index = pair.first;
    HloValueSet& value_set = pair.second;

    ShapeIndex operand_index = {};
    for (int64_t i : output_index) {
      operand_index.push_back(i);
    }

    const HloValueSet& operand_value_set =
        GetValueSet(all_reduce_done->operand(0), operand_index);
    if (value_set != operand_value_set) {
      value_set = operand_value_set;
      changed = true;
    }
  }
  return changed;
}

bool HloDataflowAnalysis::UpdateCollectivePermuteStartValueSet(
    HloInstruction* collective_permute_start) {
  CHECK_EQ(collective_permute_start->opcode(),
           HloOpcode::kCollectivePermuteStart);
  bool changed = false;
  // CollectivePermuteStart forwards the operand value to element {0} of its
  // output.
  if (!Cast<HloCollectivePermuteInstruction>(collective_permute_start)
           ->inplace() &&
      collective_permute_start->operands().size() > 1) {
    for (int oprd_idx = 0;
         oprd_idx < collective_permute_start->operands().size(); ++oprd_idx) {
      const HloValueSet& operand_value_set =
          GetValueSet(collective_permute_start->operand(oprd_idx));
      HloValueSet& value_set =
          GetMutableValueSet(collective_permute_start, {0, oprd_idx});
      if (value_set != operand_value_set) {
        value_set = operand_value_set;
        changed = true;
      }
    }
  } else {
    // TODO support multi-operand in-place collective-permute and unify in-place
    // collective-permute with normal ones
    if (collective_permute_start->operand(0)->shape().IsTuple()) {
      for (int i = 0; i < ShapeUtil::TupleElementCount(
                              collective_permute_start->operand(0)->shape());
           ++i) {
        const HloValueSet& operand_value_set =
            GetValueSet(collective_permute_start->operand(0), {i});
        HloValueSet& value_set =
            GetMutableValueSet(collective_permute_start, {0, i});
        if (value_set != operand_value_set) {
          value_set = operand_value_set;
          changed = true;
        }
      }
    } else {
      const HloValueSet& operand_value_set =
          GetValueSet(collective_permute_start->operand(0));
      HloValueSet& value_set =
          GetMutableValueSet(collective_permute_start, {0});
      if (value_set != operand_value_set) {
        value_set = operand_value_set;
        changed = true;
      }
    }
  }
  return changed;
}

bool HloDataflowAnalysis::UpdateCollectivePermuteDoneValueSet(
    HloInstruction* collective_permute_done) {
  CHECK_EQ(collective_permute_done->opcode(),
           HloOpcode::kCollectivePermuteDone);
  bool changed = false;
  // CollectivePermuteDone forwards the operand value at {1} to its output.
  if (collective_permute_done->shape().IsTuple()) {
    for (int i = 0;
         i < ShapeUtil::TupleElementCount(collective_permute_done->shape());
         ++i) {
      const HloValueSet& operand_value_set =
          GetValueSet(collective_permute_done->operand(0), {1, i});
      HloValueSet& value_set = GetMutableValueSet(collective_permute_done, {i});
      if (value_set != operand_value_set) {
        value_set = operand_value_set;
        changed = true;
      }
    }
  } else {
    const HloValueSet& operand_value_set =
        GetValueSet(collective_permute_done->operand(0), {1});
    HloValueSet& value_set = GetMutableValueSet(collective_permute_done);
    if (value_set != operand_value_set) {
      value_set = operand_value_set;
      changed = true;
    }
  }
  return changed;
}

// TODO(asrao): Implement forwarding for kAsyncUpdate.
// TODO(asrao): Make UpdateInstructionValueSet call this to prevent drift
// between the two functions.
std::vector<std::pair<HloOperandIndex, ShapeIndex>>
GetForwardedInputOutputPairs(const HloInstruction* instruction) {
  std::vector<std::pair<HloOperandIndex, ShapeIndex>> pairs;
  switch (instruction->opcode()) {
    case HloOpcode::kAsyncStart:
      // All operands are forwarded to the bound-input tuple at {0}.
      for (int64_t i = 0; i < instruction->operand_count(); ++i) {
        pairs.push_back({HloOperandIndex{i, {}}, {0, i}});
      }
      break;
    case HloOpcode::kAsyncDone: {
      // The results bound in the async state at {1} are forwarded to the
      // output.
      const Shape& bound_results =
          ShapeUtil::GetSubshape(instruction->operand(0)->shape(), {1});

      // No late-binding so forward the whole subtree.
      if (ShapeUtil::Compatible(bound_results, instruction->shape())) {
        pairs.push_back({HloOperandIndex{0, {1}}, {}});
        break;
      }

      // We have late-bound outputs so forward each bound leaf.
      ShapeUtil::ForEachSubshape(bound_results, [&](const Shape& subshape,
                                                    const ShapeIndex& index) {
        if (!subshape.IsArray() && !subshape.IsToken()) {
          return;
        }
        ShapeIndex operand_index = {1};
        operand_index.insert(operand_index.end(), index.begin(), index.end());
        pairs.push_back({HloOperandIndex{0, operand_index}, index});
      });
      break;
    }
    case HloOpcode::kGetTupleElement:
      // The tuple_index-th entry of the input is forwarded to the output.
      pairs.push_back({HloOperandIndex{0, {instruction->tuple_index()}}, {}});
      break;
    case HloOpcode::kTuple:
      // Operand i is forwarded to element i of the output.
      for (int64_t i = 0; i < instruction->operand_count(); ++i) {
        pairs.push_back({HloOperandIndex{i, {}}, {i}});
      }
      break;
    case HloOpcode::kOptimizationBarrier:
      // Forward operand to result. kOptimizationBarrier takes only one operand.
      pairs.push_back({HloOperandIndex{0, {}}, {}});
      break;
    case HloOpcode::kAddDependency:
      // Operand 0 is forwarded to the output; operand 1 only adds an ordering
      // dependency.
      pairs.push_back({HloOperandIndex{0, {}}, {}});
      break;
    case HloOpcode::kCopy:
      // Copy defines its top-level value, so an array copy forwards nothing,
      // while a tuple copy is shallow and forwards each element.
      if (instruction->shape().IsTuple()) {
        for (int64_t i = 0;
             i < ShapeUtil::TupleElementCount(instruction->shape()); ++i) {
          pairs.push_back({HloOperandIndex{0, {i}}, {i}});
        }
      }
      break;
    case HloOpcode::kCustomCall:
      if (instruction->IsCustomCall(kCallMarkerBeforeTarget)) {
        // Operand i is forwarded to element i.
        for (int64_t i = 0; i < instruction->operand_count(); ++i) {
          pairs.push_back({HloOperandIndex{i, {}}, {i}});
        }
      } else if (instruction->IsCustomCall(kCallMarkerAfterTarget)) {
        // Operand 0 is forwarded.
        pairs.push_back({HloOperandIndex{0, {}}, {}});
      }
      break;
    case HloOpcode::kSend:
      // The sent operand is forwarded to the output at {0}.
      pairs.push_back({HloOperandIndex{0, {}}, {0}});
      break;
    case HloOpcode::kRecvDone:
      // The receive buffer is forwarded to the first output.
      pairs.push_back({HloOperandIndex{0, {0}}, {0}});
      break;
    case HloOpcode::kCopyStart:
      // The source buffer is forwarded to the output at {1}.
      pairs.push_back({HloOperandIndex{0, {}}, {1}});
      break;
    case HloOpcode::kCopyDone:
      // The destination buffer at {0} of copy-start's output is forwarded.
      pairs.push_back({HloOperandIndex{0, {0}}, {}});
      break;
    case HloOpcode::kAllGatherStart:
      // Operands are forwarded to the output at {0}: directly if there is one
      // operand, otherwise operand i to {0, i}.
      if (instruction->operand_count() == 1) {
        pairs.push_back({HloOperandIndex{0, {}}, {0}});
      } else {
        for (int64_t i = 0; i < instruction->operand_count(); ++i) {
          pairs.push_back({HloOperandIndex{i, {}}, {0, i}});
        }
      }
      break;
    case HloOpcode::kCollectivePermuteStart:
      if (!Cast<HloCollectivePermuteInstruction>(instruction)->inplace() &&
          instruction->operand_count() > 1) {
        // Forward operand i to {0, i}.
        for (int64_t i = 0; i < instruction->operand_count(); ++i) {
          pairs.push_back({HloOperandIndex{i, {}}, {0, i}});
        }
      } else {
        // The op is either in-place or has one operand.
        // Only the source operand is forwarded. For the in-place case, the
        // output buffer is not forwarded because the instruction writes to it
        // and thus defines a new value.
        pairs.push_back({HloOperandIndex{0, {}}, {0}});
      }
      break;
    case HloOpcode::kAllGatherDone:
    case HloOpcode::kCollectivePermuteDone:
      // The destination buffers at {1} of the start's output are forwarded.
      pairs.push_back({HloOperandIndex{0, {1}}, {}});
      break;
    case HloOpcode::kAllReduceDone:
      // All-reduce-start's output holds only the destination buffer(s), and
      // it is forwarded whole.
      pairs.push_back({HloOperandIndex{0, {}}, {}});
      break;
    default:
      break;
  }
  return pairs;
}

bool HloDataflowAnalysis::UpdateInstructionValueSet(
    HloInstruction* instruction) {
  // Recompute from operands.
  if (IsPassthrough(instruction)) {
    return UpdateOptimizationBarrierValueSet(instruction);
  }
  switch (instruction->opcode()) {
    case HloOpcode::kAddDependency:
      return UpdateAddDependencyValueSet(instruction);
    case HloOpcode::kAllGatherStart:
      return UpdateAllGatherStartValueSet(instruction);
    case HloOpcode::kAllGatherDone:
      return UpdateAllGatherDoneValueSet(instruction);
    case HloOpcode::kAsyncStart:
      return UpdateAsyncStartValueSet(instruction);
    case HloOpcode::kAsyncUpdate:
      return UpdateAsyncUpdateValueSet(instruction);
    case HloOpcode::kAsyncDone:
      return UpdateAsyncDoneValueSet(instruction);
    case HloOpcode::kBitcast:
      return UpdateBitcastValueSet(instruction);
    case HloOpcode::kCopy:
      return UpdateCopyValueSet(instruction);
    case HloOpcode::kGetTupleElement:
      return UpdateGetTupleElementValueSet(instruction);
    case HloOpcode::kTuple:
      return UpdateTupleValueSet(instruction);
    case HloOpcode::kParameter:
      return UpdateParameterValueSet(instruction);
    case HloOpcode::kCall:
      return UpdateCallValueSet(instruction);
    case HloOpcode::kWhile:
      return UpdateWhileValueSet(instruction);
    case HloOpcode::kSend:
      return UpdateSendValueSet(instruction);
    case HloOpcode::kRecvDone:
      return UpdateRecvDoneValueSet(instruction);
    case HloOpcode::kCopyStart:
      return UpdateCopyStartValueSet(instruction);
    case HloOpcode::kCopyDone:
      return UpdateCopyDoneValueSet(instruction);
    case HloOpcode::kConditional:
      return UpdateConditionalValueSet(instruction);
    case HloOpcode::kAllReduceDone:
      return UpdateAllReduceDoneValueSet(instruction);
    case HloOpcode::kCollectivePermuteStart:
      return UpdateCollectivePermuteStartValueSet(instruction);
    case HloOpcode::kCollectivePermuteDone:
      return UpdateCollectivePermuteDoneValueSet(instruction);
    case HloOpcode::kOptimizationBarrier:
      return UpdateOptimizationBarrierValueSet(instruction);
    case HloOpcode::kCustomCall:
      if (instruction->custom_call_target() == kCallMarkerBeforeTarget) {
        return UpdateTupleValueSet(instruction);
      }
      if (instruction->custom_call_target() == kCallMarkerAfterTarget) {
        return UpdateOptimizationBarrierValueSet(instruction);
      }
      return false;
    default:
      break;
  }

  return false;
}

void HloDataflowAnalysis::Propagate() {
  // Tuple of (priority, unique_id, instruction). Instructions unreachable from
  // the entry post-order walk (such as computations only called by a custom
  // call) share priority 0. Breaking ties by unique_id avoids pointer-order
  // dependence in phi HloValue ID assignment.
  using Work = std::tuple<int64_t, int64_t, HloInstruction*>;
  // Avoid duplicating work by preferring work items early in the post order
  // schedule. Intuitively, we start from entry parameters and propagate buffers
  // updates throughout the module only once.
  std::priority_queue<Work, std::vector<Work>, std::greater<Work>> worklist;
  absl::flat_hash_set<HloInstruction*> workset;
  auto priority_map = CalculatePostOrderSchedule(module_);
  auto add_to_worklist = [&priority_map, &worklist,
                          &workset](HloInstruction* instruction) {
    if (workset.insert(instruction).second) {
      VLOG(4) << "Add " << instruction->name() << " to worklist with priority "
              << priority_map[instruction];
      worklist.emplace(priority_map[instruction], instruction->unique_id(),
                       instruction);
    }
  };

  auto comps = module_.MakeComputationPostOrder();
  for (HloComputation* computation : comps) {
    if (!HloInstruction::IsThreadIncluded(computation->execution_thread(),
                                          execution_threads_)) {
      continue;
    }
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      add_to_worklist(instruction);
    }
  }
  VLOG(1) << "SSA_FORM_: " << ssa_form_;

  while (!worklist.empty()) {
    HloInstruction* instruction = std::get<HloInstruction*>(worklist.top());
    worklist.pop();

    workset.erase(workset.find(instruction));

    VLOG(4) << "Worklist top: " << instruction->name();
    XLA_VLOG_LINES(3, ToString());

    if (!UpdateInstructionValueSet(instruction)) {
      // No change to the instruction's value set.
      VLOG(4) << "No change.";
      continue;
    }

    VLOG(4) << "New value set for " << instruction->name() << ": "
            << GetInstructionValueSet(instruction);

    // Instruction value was updated. Add users to work list if we haven't
    // already.
    for (HloInstruction* user : instruction->users()) {
      add_to_worklist(user);

      // If user sequentially calls a computation, then the respective
      // parameter(s) of the computation need to be updated.
      if (user->opcode() == HloOpcode::kConditional) {
        if (propagate_through_control_flow_) {
          // If operand 0 is the use of instruction, then no parameters need to
          // be updated, since that is the branch_index of the conditional. If
          // operand n+1 is the use of instruction, then the branch_computation
          // n's parameter need to be updated.
          //
          // Note that the same instruction can be used in multiple branches'
          // operands.
          for (int j = 0; j < user->branch_count(); ++j) {
            if (user->operand(j + 1) == instruction) {
              add_to_worklist(
                  user->branch_computation(j)->parameter_instruction(0));
            }
          }
        }
      } else if (user->opcode() == HloOpcode::kAsyncUpdate ||
                 user->opcode() == HloOpcode::kAsyncDone) {
        if (propagate_through_control_flow_ &&
            HloInstruction::IsThreadIncluded(user->async_execution_thread(),
                                             execution_threads_)) {
          // For async update and async done, we cannot distinguish which
          // parameter needs to be updated so add all to the worklist.
          HloComputation* wrapped_comp = user->async_wrapped_computation();
          if (wrapped_comp != nullptr) {
            for (int64_t parameter_number = 0;
                 parameter_number < wrapped_comp->num_parameters();
                 ++parameter_number) {
              add_to_worklist(
                  wrapped_comp->parameter_instruction(parameter_number));
            }
          }
        }
      } else {
        for (HloComputation* called_computation : user->called_computations()) {
          if (!HloInstruction::IsThreadIncluded(
                  called_computation->execution_thread(), execution_threads_)) {
            continue;
          }
          if ((!propagate_through_calls_ &&
               user->opcode() == HloOpcode::kCall) ||
              (!propagate_through_control_flow_ &&
               user->opcode() != HloOpcode::kCall)) {
            continue;
          }
          const CallGraphNode& call_graph_node =
              call_graph_->GetNode(called_computation);
          if (call_graph_node.context() == CallContext::kControlFlow) {
            for (int64_t operand_number : user->OperandIndices(instruction)) {
              add_to_worklist(
                  called_computation->parameter_instruction(operand_number));
            }
          }
        }
      }
    }

    // If instruction is a root instruction, then propagate out to any calling
    // instruction and across any while backedge.
    if (instruction == instruction->parent()->root_instruction()) {
      const CallGraphNode& call_graph_node =
          call_graph_->GetNode(instruction->parent());
      for (const CallSite& callsite : call_graph_node.caller_callsites()) {
        if (!propagate_through_calls_ &&
            callsite.instruction()->opcode() == HloOpcode::kCall) {
          continue;
        }
        if (!propagate_through_control_flow_ &&
            callsite.instruction()->opcode() != HloOpcode::kCall) {
          continue;
        }
        if (callsite.instruction()->opcode() == HloOpcode::kWhile) {
          // Add the while itself, and the body and condition parameters.
          add_to_worklist(callsite.instruction());
          add_to_worklist(
              callsite.instruction()->while_body()->parameter_instruction(0));
          add_to_worklist(
              callsite.instruction()->while_condition()->parameter_instruction(
                  0));
        } else if (callsite.context() == CallContext::kControlFlow) {
          // The callsite instruction (kCall, kConditional, kAsyncStart, etc.)
          // forwards the values of the callee's root to its own output, so it
          // must be revisited whenever the root's value set changes. This
          // holds regardless of the context of the called computation: a kCall
          // nested inside an embedded computation (e.g. one called by a
          // kCustomCall or a kFusion) still copies its callee's root value set
          // (see UpdateCallValueSet), even though parameters in that context
          // define their own values. Not revisiting such a callsite leaves its
          // value set stale (possibly empty) if it was visited before the
          // callee's root.
          add_to_worklist(callsite.instruction());
        }
      }
    }
  }
}

const InstructionValueSet& HloDataflowAnalysis::GetInstructionValueSet(
    const HloInstruction* instruction) const {
  DCHECK(value_sets_.contains(instruction))
      << "Instruction " << instruction->ToString() << " not found.";
  return *value_sets_.find(instruction)->second;
}

InstructionValueSet& HloDataflowAnalysis::GetInstructionValueSet(
    const HloInstruction* instruction) {
  DCHECK(value_sets_.contains(instruction))
      << "Instruction " << instruction->ToString() << " not found.";
  return *value_sets_.find(instruction)->second;
}

namespace {
bool IsRegularCallComputation(const CallGraphNode& node) {
  bool is_regular_call_computation =
      absl::c_any_of(node.caller_callsites(), [](const CallSite& cs) {
        return cs.instruction()->opcode() == HloOpcode::kCall;
      });
  CHECK(!is_regular_call_computation ||
        absl::c_all_of(node.caller_callsites(), [](const CallSite& cs) {
          return cs.instruction()->opcode() == HloOpcode::kCall;
        }));
  return is_regular_call_computation;
}
}  // namespace

absl::Status HloDataflowAnalysis::InitializeInstructionValueSets(
    const PassthroughPredicate& is_passthrough) {
  // Use DFS post-order so HloValue IDs are assigned consistently independent of
  // prior computation/edge insertion history. HloAliasAnalysis::buffers() and
  // downstream BufferAssignment / compiled metadata inherit this order.
  for (const HloComputation* computation :
       module_.MakeComputationPostOrder(/*dfs_postorder=*/true)) {
    if (!HloInstruction::IsThreadIncluded(computation->execution_thread(),
                                          execution_threads_)) {
      continue;
    }
    const CallGraphNode& call_graph_node = call_graph_->GetNode(computation);
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      // Create an empty shape tree.
      value_sets_.insert({instruction, std::make_unique<InstructionValueSet>(
                                           &instruction->shape())});

      // For each sub-shape of the instruction shape, add a new HloValue to its
      // HloValueSet. should_define may be provided to define a subset of
      // values.
      auto define_all_values =
          [this, &instruction](
              absl::FunctionRef<bool(const ShapeIndex&)> should_define =
                  [](const ShapeIndex&) { return true; }) {
            for (auto& pair : GetInstructionValueSet(instruction)) {
              const ShapeIndex& index = pair.first;
              if (should_define(index)) {
                HloValue* value =
                    NewHloValue(instruction, index, /*is_phi=*/false);
                GetMutableValueSet(instruction, index).AddValue(value);
              }
            }
          };

      // Add a new HloValue to the HloValueSet corresponding to the given index
      // of the instruction shape.
      auto define_value_at = [this, &instruction](const ShapeIndex& index) {
        HloValue* value = NewHloValue(instruction, index, /*is_phi=*/false);
        GetMutableValueSet(instruction, index).AddValue(value);
      };

      // Configured passthrough instructions forward their operand values and
      // define no values of their own. Validate and cache them once here so
      // `IsPassthrough` is an O(1) lookup without re-invoking the predicate or
      // walking tuple shapes on every query.
      if (is_passthrough != nullptr && is_passthrough(instruction)) {
        ValidatePassthroughInstruction(instruction);
        passthrough_instructions_.insert(instruction);
        continue;
      }

      switch (instruction->opcode()) {
        case HloOpcode::kBitcast:
          if (bitcast_defines_value_) {
            define_all_values();
          }
          break;
        case HloOpcode::kCall:
          if (!propagate_through_calls_) {
            define_all_values();
          }
          break;
        case HloOpcode::kWhile:
        case HloOpcode::kConditional:
          if (!propagate_through_control_flow_) {
            define_all_values();
          }
          break;
        case HloOpcode::kAddDependency:
        case HloOpcode::kGetTupleElement:
        case HloOpcode::kOptimizationBarrier:
          // These instructions define no values. The values in their output
          // flow from their operands or from cross computation dataflow.
          break;
        case HloOpcode::kParameter: {
          if (!propagate_through_calls_ && !propagate_through_control_flow_) {
            define_all_values();
            break;
          }
          if (call_graph_node.context() == CallContext::kBoth) {
            // We do not support a subcomputation that is called from both a
            // parallel and sequential context. In this case, the parameter
            // would both define a value and propagate a value from its
            // caller. This limitation is not really a problem because the call
            // graph is typically flattened.
            return Unimplemented(
                "Computation %s is called in both a parallel (eg, kMap) and "
                "sequential (eg, kCall) context",
                computation->name());
          }
          const bool is_regular_call_computation =
              IsRegularCallComputation(call_graph_node);
          const bool is_control_flow_computation =
              !call_graph_node.caller_callsites().empty() &&
              !is_regular_call_computation;
          if (call_graph_node.caller_callsites().empty() ||
              call_graph_node.context() == CallContext::kEmbedded ||
              (!propagate_through_calls_ && is_regular_call_computation) ||
              (!propagate_through_control_flow_ &&
               is_control_flow_computation)) {
            // Parameters of computations called in a parallel context (eg, map
            // and reduce) as well as parameters of dead computations define all
            // values in their output. Otherwise the values of the parameter
            // come from the caller (eg, operands to the kCall instruction).
            define_all_values();
          }
          break;
        }
        case HloOpcode::kCopy:
        case HloOpcode::kTuple:
          // These instructions only define their top-level values. Any other
          // values flow from their operands.
          define_value_at(/*index=*/{});
          break;
        case HloOpcode::kCustomCall:
          if (instruction->custom_call_target() == kCallMarkerBeforeTarget) {
            define_value_at(/*index=*/{});
          } else if (instruction->custom_call_target() !=
                     kCallMarkerAfterTarget) {
            define_all_values();
          }
          break;
        case HloOpcode::kAsyncStart: {
          // AsyncStart produces a tuple of {{aliased operands}, {destination},
          // contexts}. It defines all of the tuple-shaped values and the
          // contexts.
          //
          // If the thread is excluded, then we don't track the contained
          // dataflow, and define the destination values too.
          bool thread_included =
              propagate_through_control_flow_ &&
              HloInstruction::IsThreadIncluded(
                  instruction->async_execution_thread(), execution_threads_);
          define_all_values([&](const ShapeIndex& index) {
            return ShapeUtil::GetSubshape(instruction->shape(), index)
                       .IsTuple() ||
                   (!thread_included && index.front() == 1) ||
                   (index.front() > 1);
          });
          break;
        }
        case HloOpcode::kAsyncUpdate: {
          // AsyncUpdate produces a tuple of {{aliased operands}, {destination},
          // contexts}. It defines all of the tuple values and the contexts.
          // When the async thread is excluded (or control flow propagation is
          // disabled) and the output at {1, ...} is late bound, AsyncUpdate
          // also defines the newly bound output values.
          bool thread_included =
              propagate_through_control_flow_ &&
              HloInstruction::IsThreadIncluded(
                  instruction->async_execution_thread(), execution_threads_);
          const Shape& prev_shape = instruction->operand(0)->shape();
          define_all_values([&](const ShapeIndex& index) {
            if (ShapeUtil::GetSubshape(instruction->shape(), index).IsTuple() ||
                index.front() > 1) {
              return true;
            }
            if (!thread_included && index.front() == 1) {
              return !ShapeUtil::IndexIsValid(prev_shape, index) ||
                     !ShapeUtil::Compatible(
                         ShapeUtil::GetSubshape(instruction->shape(), index),
                         ShapeUtil::GetSubshape(prev_shape, index));
            }
            return false;
          });
          break;
        }
        case HloOpcode::kAsyncDone: {
          // AsyncDone's output aliases its output. It defines all remaining
          // tuple values, plus any late bound output values when the async
          // thread is excluded (or control flow propagation is disabled).
          bool thread_included =
              propagate_through_control_flow_ &&
              HloInstruction::IsThreadIncluded(
                  instruction->async_execution_thread(), execution_threads_);
          const Shape& prev_shape = instruction->operand(0)->shape();
          define_all_values([&](const ShapeIndex& index) {
            if (ShapeUtil::GetSubshape(instruction->shape(), index).IsTuple()) {
              return true;
            }
            if (!thread_included) {
              ShapeIndex src_index = {1};
              src_index.insert(src_index.end(), index.begin(), index.end());
              return !ShapeUtil::IndexIsValid(prev_shape, src_index) ||
                     !ShapeUtil::Compatible(
                         ShapeUtil::GetSubshape(instruction->shape(), index),
                         ShapeUtil::GetSubshape(prev_shape, src_index));
            }
            return false;
          });
          break;
        }
        case HloOpcode::kCopyStart:
          // CopyStart produces a tuple of {destination buffer, aliased operand,
          // U32 context}.
          define_value_at(/*index=*/{});
          define_value_at(/*index=*/{0});
          define_value_at(/*index=*/{2});
          break;
        case HloOpcode::kCopyDone:
          // CopyDone consumes a tuple produced by CopyStart and produces an
          // element. Its output aliases its input tuple element {0}.
          break;
        case HloOpcode::kAllGatherStart:
          // AllGatherStart produces a tuple of
          // {aliased operands, destination buffers}. If there is more than
          // one operand, then both aliased operands and destination buffers
          // will be tuples themselves. all-gather-start will define all tuples
          // and all tuple leaves (arrays) in tuple sub-index 1 (destination
          // buffers).
          define_all_values([&](const ShapeIndex& index) {
            return ShapeUtil::GetSubshape(instruction->shape(), index)
                       .IsTuple() ||
                   index.front() == 1;
          });
          break;
        case HloOpcode::kAllGatherDone:
          // AllGatherDone's output aliases its input tuple element {1}.
          if (instruction->shape().IsTuple()) {
            define_value_at(/*index=*/{});
          }
          break;
        case HloOpcode::kAllReduceDone:
          // AllReduceDone's output aliases its input.
          break;
        case HloOpcode::kCollectivePermuteStart:
          // CollectivePermuteStart produces a tuple of {{aliased operand(s)},
          // {destination buffer(s)}, contexts}, where the context data are
          // optional.
          define_value_at(/*index=*/{});
          define_value_at(/*index=*/{1});
          for (int i = 2; i < instruction->shape().tuple_shapes().size(); ++i) {
            define_value_at(/*index=*/{i});
          }

          if (Cast<HloCollectivePermuteInstruction>(instruction)->inplace()) {
            CHECK_EQ(instruction->operand_count(), 4);
            if (instruction->operand(1)->shape().IsTuple()) {
              for (int i = 0; i < ShapeUtil::TupleElementCount(
                                      instruction->operand(1)->shape());
                   ++i) {
                define_value_at(/*index=*/{1, i});
              }
            }
          } else if (instruction->operand_count() > 1) {
            for (int i = 0; i < instruction->operand_count(); ++i) {
              define_value_at(/*index=*/{1, i});
            }
          }
          break;
        case HloOpcode::kCollectivePermuteDone:
          // CollectivePermuteDone's output aliases its input tuple element {1}.
          if (instruction->shape().IsTuple()) {
            define_value_at(/*index=*/{});
          }
          break;
        case HloOpcode::kRecvDone:
          // RecvDone produces a two-element tuple. Element zero aliases its
          // input tuple element {0}; element one is a token.
          define_value_at(/*index=*/{});
          define_value_at(/*index=*/{1});
          break;
        case HloOpcode::kSend:
          // Send produces a tuple of {aliased operand, U32 context, token},
          // therefore only defines the top-level tuple and the tuple elements
          // at {1} and {2}.
          define_value_at(/*index=*/{});
          define_value_at(/*index=*/{1});
          define_value_at(/*index=*/{2});
          break;
        default:
          define_all_values();
          break;
      }
    }
  }

  return absl::OkStatus();
}

void HloDataflowAnalysis::OptimizePhiValues() {
  // Only applicable to SSA form where phis are defined.
  if (!ssa_form_) {
    return;
  }

  VLOG(1) << "Before phi graph optimization";
  XLA_VLOG_LINES(1, phi_graph_.ToString());
  phi_graph_.Optimize();
  VLOG(1) << "After phi graph optimization";
  XLA_VLOG_LINES(1, phi_graph_.ToString());

  for (const HloComputation* computation : module_.computations()) {
    if (!HloInstruction::IsThreadIncluded(computation->execution_thread(),
                                          execution_threads_)) {
      continue;
    }
    for (HloInstruction* instruction : computation->instructions()) {
      InstructionValueSet& instruction_value_set =
          GetInstructionValueSet(instruction);
      VLOG(1) << "inst: " << instruction->name();
      VLOG(1) << instruction_value_set.ToString();
      instruction_value_set.ForEachMutableElement(
          [&](const xla::ShapeIndex& index, HloValueSet* value_set) {
            const std::vector<const HloValue*>& values = value_set->values();
            bool changed = false;
            std::vector<const HloValue*> new_values;
            new_values.reserve(values.size());
            for (const HloValue* value : values) {
              if (value->is_phi()) {
                HloValue::Id phi_id = value->id();
                HloValue::Id new_id = phi_graph_.FindOptimizedValue(phi_id);
                if (new_id != phi_id) {
                  VLOG(1) << "Replacing " << value->ToShortString() << " with "
                          << GetValue(new_id).ToShortString();
                  const HloValue& new_value = GetValue(new_id);
                  new_values.push_back(&new_value);
                  MarkValueForDeletion(phi_id);
                  changed = true;
                  continue;
                }
              }
              new_values.push_back(value);
            }
            if (changed) {
              *value_set = HloValueSet(new_values);
            }
          });
    }
  }
}

/* static */
absl::StatusOr<std::unique_ptr<HloDataflowAnalysis>> HloDataflowAnalysis::Run(
    const HloModule& module, bool ssa_form, bool bitcast_defines_value,
    absl::flat_hash_set<absl::string_view> execution_threads,
    bool propagate_through_calls,
    std::optional<absl::FunctionRef<bool(const HloValue&)>> precompute_uses,
    bool propagate_through_control_flow, PassthroughPredicate is_passthrough) {
  VLOG(1) << "HloDataflowAnalysis::Run on module " << module.name();
  XLA_VLOG_LINES(2, module.ToString());

  auto dataflow_analysis = absl::WrapUnique(new HloDataflowAnalysis(
      module, ssa_form, bitcast_defines_value, execution_threads,
      propagate_through_calls, propagate_through_control_flow));
  ABSL_RETURN_IF_ERROR(dataflow_analysis->RunImpl(is_passthrough));
  if (!dataflow_analysis->passthrough_instructions_.empty()) {
    // `precompute_uses` is an optimization hint selecting which values eagerly
    // compute uses (with remaining values falling back to lazy `GetUses()`),
    // and callers such as `HloAliasAnalysis::Run` pass both `precompute_uses`
    // and `is_passthrough`. Because lazy `HloValue::GetUses()` does not retain
    // access to `passthrough_instructions_` (to avoid per-value state), any
    // module with matching passthrough instructions must eagerly precompute
    // filtered uses for every value, superseding the `precompute_uses` filter.
    HloValue::PrecomputeUses(
        dataflow_analysis->values(),
        [analysis = dataflow_analysis.get()](const HloInstruction* inst) {
          return analysis->IsPassthrough(inst);
        });
  } else if (precompute_uses.has_value()) {
    std::vector<HloValue*> values;
    for (HloValue* value : dataflow_analysis->values()) {
      if ((*precompute_uses)(*value)) {
        values.push_back(value);
      }
    }
    HloValue::PrecomputeUses(values);
  }
  return dataflow_analysis;
}

absl::Status HloDataflowAnalysis::RunImpl(
    const PassthroughPredicate& is_passthrough) {
  ABSL_RETURN_IF_ERROR(InitializeInstructionValueSets(is_passthrough));
  Propagate();
  OptimizePhiValues();

  // Delete all values marked for deletion.
  DeleteMarkedValues();

  // Gather and set all non-definition positions of all values. Value deletion
  // is rare, so just use a vector indexed by Value::Id rather than a map from
  // Value::Id to positions. There should be very few holes in the vector, and
  // lookup is faster.
  std::vector<std::vector<HloPosition>> value_positions(next_value_id_);
  for (const HloComputation* computation : module_.computations()) {
    if (!HloInstruction::IsThreadIncluded(computation->execution_thread(),
                                          execution_threads_)) {
      continue;
    }
    for (HloInstruction* instruction : computation->instructions()) {
      for (const auto& pair : GetInstructionValueSet(instruction)) {
        const ShapeIndex& index = pair.first;
        const HloValueSet& value_set = pair.second;
        for (const HloValue* value : value_set.values()) {
          if (value->defining_instruction() != instruction) {
            value_positions[value->id()].push_back(
                HloPosition{instruction, index});
          }
        }
      }
    }
  }
  for (auto& pair : values_) {
    HloValue::Id value_id = pair.first;
    HloValue& value = *pair.second;
    value.SetPositions(value_positions[value_id]);
  }

  // Construct vector of values.
  values_vector_.reserve(values_.size());
  for (const auto& pair : values_) {
    values_vector_.push_back(pair.second.get());
  }
  absl::c_sort(values_vector_, HloValue::IdLessThan);

  DCHECK_OK(Verify());

  XLA_VLOG_LINES(1, ToString());

  return absl::OkStatus();
}

absl::Status HloDataflowAnalysis::Verify() const {
  // Verify each HloValue appears in the value sets that the value's positions()
  // indicate.
  for (const HloValue* value : values()) {
    for (const HloPosition& position : value->positions()) {
      const HloValueSet& value_set = GetValueSet(position);
      TF_RET_CHECK(absl::c_linear_search(value_set.values(), value))
          << "Value set at position " << position << " does not contain value "
          << value->ToShortString();
    }
  }

  // For each value in each value set, verify that the value set's position
  // appears in the value's positions().
  for (const auto& computation : module_.computations()) {
    if (!HloInstruction::IsThreadIncluded(computation->execution_thread(),
                                          execution_threads_)) {
      continue;
    }
    for (const auto& instruction : computation->instructions()) {
      // TODO(b/361618355): Teach HloDataflowAnalysis how to handle input/output
      // aliasing for async calls.
      if (instruction->opcode() == HloOpcode::kAsyncStart &&
          (instruction->async_wrapped_opcode() == HloOpcode::kCall ||
           instruction->async_wrapped_opcode() == HloOpcode::kCustomCall)) {
        continue;
      }
      for (const auto& pair : GetInstructionValueSet(instruction)) {
        const ShapeIndex& index = pair.first;
        const HloValueSet& value_set = pair.second;
        const HloPosition position{instruction, index};
        for (const HloValue* value : value_set.values()) {
          TF_RET_CHECK(absl::c_linear_search(value->positions(), position))
              << "Value set at position " << position
              << " unexpectedly contains value " << value->ToShortString();
        }
      }
    }
  }

  return absl::OkStatus();
}

bool HloDataflowAnalysis::DoesNotUseOperandBuffer(
    const HloInstruction* operand, const ShapeIndex& index,
    const HloInstruction* user) const {
  // Return false if any value at 'operand' and 'index' is used at 'user'.
  for (const HloValue* value : GetValueSet(operand, index).values()) {
    for (const HloUse& use : value->GetUses()) {
      if (use.instruction == user) {
        if (user->IsLoopFusion()) {
          HloInstruction* fusion_param =
              user->fused_parameter(use.operand_number);
          if (GetValueDefinedAt(fusion_param, use.operand_index)
                  .GetUses()
                  .empty()) {
            continue;
          }
        }
        return false;
      }
    }
  }
  return true;
}

/*static*/ bool HloDataflowAnalysis::IsAsynchronousOperationStart(
    HloOpcode opcode) {
  return opcode == HloOpcode::kSend || opcode == HloOpcode::kRecv ||
         opcode == HloOpcode::kCopyStart ||
         opcode == HloOpcode::kAllReduceStart ||
         opcode == HloOpcode::kAllGatherStart ||
         opcode == HloOpcode::kCollectivePermuteStart ||
         opcode == HloOpcode::kAsyncStart;
}

/*static*/ bool HloDataflowAnalysis::IsAsynchronousOperationDone(
    HloOpcode opcode) {
  return opcode == HloOpcode::kSendDone || opcode == HloOpcode::kRecvDone ||
         opcode == HloOpcode::kCopyDone ||
         opcode == HloOpcode::kAllReduceDone ||
         opcode == HloOpcode::kAllGatherDone ||
         opcode == HloOpcode::kCollectivePermuteDone ||
         opcode == HloOpcode::kAsyncDone;
}

/*static*/ std::vector<std::pair<HloOperandIndex, ShapeIndex>>
HloDataflowAnalysis::GetInPlaceInputOutputPairs(
    const HloInstruction* instruction) {
  // TODO(b/424109294): For now, we can use the default AliasInfo here, as there
  // are no backend specific MustAlias rules yet. But we will need to migrate
  // users of this method when we want to support backend specific MustAlias
  // rules.
  static AliasInfo* alias_info = new AliasInfo();
  return alias_info->GetInPlaceInputOutputPairs(instruction);
}

bool HloDataflowAnalysis::CanShareOperandBufferWithUser(
    HloInstruction* operand, const ShapeIndex& operand_index,
    HloInstruction* user, const ShapeIndex& user_index,
    const AliasInfo* alias_info) const {
  CHECK(user->IsUserOf(operand))
      << "user: " << user->ToString() << " operand: " << operand->ToString();
  // Unwrap configured passthrough wrappers so shape, constant, and multi
  // operand checks reflect the underlying producer once wrappers are removed.
  const HloInstruction* unwrapped_operand = operand;
  bool single_user_along_passthrough_chain = operand->users().size() == 1;
  while (IsPassthrough(unwrapped_operand)) {
    unwrapped_operand = unwrapped_operand->operand(0);
    single_user_along_passthrough_chain &=
        unwrapped_operand->users().size() == 1;
  }
  if (unwrapped_operand->opcode() == HloOpcode::kConstant) {
    return false;
  }

  const Shape& operand_subshape =
      ShapeUtil::GetSubshape(unwrapped_operand->shape(), operand_index);
  const Shape& user_subshape =
      ShapeUtil::GetSubshape(user->shape(), user_index);

  if (IsPassthrough(user)) {
    return operand_index == user_index;
  }

  // During tiling assignment, we can add no-op instructions which appear to
  // change tiling (and memory space) of the operand, but don't.
  if (hlo_query::IsChangeTilingCopyFusion(user) ||
      hlo_query::IsChangeTilingCopyFusion(unwrapped_operand)) {
    return true;
  }

  // Collect all operand positions of `user` that read from `unwrapped_operand`,
  // whether directly or through distinct passthrough wrappers.
  auto shared_operand_indices = [&]() {
    if (passthrough_instructions_.empty()) {
      return user->OperandIndices(operand);
    }
    decltype(user->OperandIndices(operand)) indices;
    for (int64_t i = 0; i < user->operand_count(); ++i) {
      if (UnwrapPassthrough(user->operand(i)) == unwrapped_operand) {
        indices.push_back(i);
      }
    }
    return indices;
  };

  // Queries `alias_info->MayAlias` while accounting for multiple operand slots
  // of `user` that unwrap to `unwrapped_operand`.
  auto query_may_alias = [&]() -> std::optional<bool> {
    if (passthrough_instructions_.empty()) {
      return alias_info->MayAlias(operand, operand_index, user, user_index);
    }
    const auto operand_indices = shared_operand_indices();
    if (operand_indices.size() <= 1) {
      return alias_info->MayAlias(operand, operand_index, user, user_index);
    }
    // Tracks whether every shared operand slot returned an explicit `true`
    // hint from `MayAlias` (rather than `std::nullopt`), while continuing to
    // check remaining slots so any explicit `false` hint still vetoes sharing.
    bool all_true = true;
    for (int64_t op_num : operand_indices) {
      std::optional<bool> hint = alias_info->MayAlias(
          user->operand(op_num), operand_index, user, user_index);
      if (!hint.has_value()) {
        all_true = false;
        continue;
      }
      if (!*hint) {
        return false;
      }
    }
    if (!all_true) {
      return std::nullopt;
    }
    // Single slot backend `MayAlias` overrides (such as `kAllReduce`, `kScan`,
    // or custom fusions) check `user->OperandIndices(operand).size() == 1` on
    // each wrapper rather than on `unwrapped_operand`, so per wrapper `true`
    // hints are only combined when each operand slot can alias independently;
    // other opcodes return `std::nullopt` to fall through to standard rules.
    if (HasDisjointReadWriteRegions(user) ||
        user->opcode() == HloOpcode::kConditional ||
        (user->opcode() == HloOpcode::kFusion && !user->IsCustomFusion())) {
      return true;
    }
    return std::nullopt;
  };

  const bool shapes_equal = ShapeUtil::Equal(operand_subshape, user_subshape);
  // Check that operand and user emit the same shape and layout.
  if (shapes_equal) {
    // Must-alias relationship returns true for in-place operations (DUS and DUS
    // fusions), regardless of the backend, provided `operand` is not also read
    // through another operand position (unless disjoint read/write regions are
    // guaranteed).
    auto [user_it, user_inserted] = cache_share_buffer_with_user_.try_emplace(
        user, absl::flat_hash_map<ShapeIndex, std::vector<HloOperandIndex>>());
    if (user_inserted) {
      auto& pairs = user_it->second;
      for (const auto& operand_and_output_index :
           alias_info->GetInPlaceInputOutputPairs(user)) {
        pairs[operand_and_output_index.second].push_back(
            operand_and_output_index.first);
      }
    }
    const auto& user_pairs = user_it->second;
    auto pairs_it = user_pairs.find(user_index);
    if (pairs_it != user_pairs.end()) {
      const auto* fusion = DynCast<HloFusionInstruction>(user);
      for (const HloOperandIndex& in_place_operand : pairs_it->second) {
        if (in_place_operand.operand_index != operand_index) {
          continue;
        }
        if (UnwrapPassthrough(user->operand(in_place_operand.operand_number)) ==
            unwrapped_operand) {
          if (HasDisjointReadWriteRegions(user)) {
            return true;
          }
          if (shared_operand_indices().size() != 1) {
            return query_may_alias().value_or(false);
          }
          if (fusion == nullptr || HasExplicitFusionOutputToOperandAliasing(
                                       fusion, in_place_operand, user_index)) {
            return true;
          }
          return CanFusionInPlaceParameterShareBuffer(fusion, in_place_operand,
                                                      user_index, alias_info,
                                                      operand, operand_index);
        }
      }
    }
  }

  if (std::optional<bool> hint = query_may_alias()) {
    return *hint;
  }

  if (!shapes_equal) {
    return false;
  }

  if (user->opcode() == HloOpcode::kFusion) {
    if (user->IsLoopFusion() || user->IsInputFusion()) {
      return absl::c_all_of(shared_operand_indices(),
                            [&](int64_t operand_number) {
                              return AreTransitiveUsesElementwiseOrTuple(
                                  user->fused_parameter(operand_number));
                            });
    }

    if (user->IsOutputFusion() &&
        user->fused_expression_root()->opcode() == HloOpcode::kAdd) {
      // Output fusion with kAdd fused root.
      const auto operand_indices = shared_operand_indices();
      if (operand_indices.size() != 1) {
        return false;
      }
      HloInstruction* fusion_param = user->fused_parameter(operand_indices[0]);
      const HloValue& fusion_param_value =
          GetValueDefinedAt(fusion_param, operand_index);

      // Check if one operand of kAdd fused root is kDot or kConvolution.
      auto* add = user->fused_expression_root();
      auto add_operand_it =
          absl::c_find_if(add->operands(), [&](HloInstruction* operand) {
            return operand->opcode() == HloOpcode::kConvolution ||
                   operand->opcode() == HloOpcode::kDot;
          });
      if (add_operand_it == add->operands().end()) {
        return false;
      }
      auto* matched_add_operand = *add_operand_it;
      // Calculate operand index of 'add' operand which was not matched above.
      const int64_t other_add_operand_index =
          matched_add_operand == add->operand(0) ? 1 : 0;
      // Returns true iff there is exactly one use of 'operand' at shape index
      // 'operand_index', and this singleton use is the fused root (at operand
      // index 'other_add_operand_index').
      if (fusion_param_value.GetUses().size() == 1) {
        const HloUse& use = fusion_param_value.GetUses()[0];
        return use.instruction == user->fused_expression_root() &&
               use.operand_number == other_add_operand_index;
      }
      return false;
    }
  }

  // There is nothing inherently wrong with while and conditional ops to have
  // input/output buffers to alias with each other, even when the indices are
  // different in the while case. It is a problem when this aliasing causes HLO
  // ops inside these while or conditional to have input/output buffer aliasing
  // that isn't allowed. So allow while and conditional to share buffers with
  // operands and we will discover any problematic sharing when we explore the
  // ops inside these computations.
  if (user->opcode() == HloOpcode::kWhile ||
      user->opcode() == HloOpcode::kConditional) {
    return true;
  }

  if (user->opcode() == HloOpcode::kDynamicUpdateSlice ||
      user->opcode() == HloOpcode::kScatter ||
      user->opcode() == HloOpcode::kTriangularSolve ||
      user->opcode() == HloOpcode::kSetDimensionSize) {
    // We eliminated other users in HloOrdering::LiveRangeStrictlyBefore
    // so here we just need to check that the use is at the right operand index.
    const auto operand_indices = shared_operand_indices();
    int64_t operand_no = 0;
    if (user->opcode() == HloOpcode::kTriangularSolve) {
      operand_no = 1;
    } else if (user->shape().IsTuple()) {
      CHECK_EQ(user_index.size(), 1);
      CHECK_LT(user_index[0],
               Cast<HloScatterInstruction>(user)->scatter_operand_count());
      operand_no = user_index[0];
    }
    return operand_indices.size() == 1 && operand_indices[0] == operand_no;
  }
  if (user->opcode() == HloOpcode::kSort) {
    // Only valid if there are no other users.
    if (!single_user_along_passthrough_chain) {
      return false;
    }
    // If we only sort keys, the output of sort is not a tuple, so we can always
    // share the buffer.
    if (user->operand_count() == 1) {
      return true;
    }
    CHECK(!user_index.empty());
    // Only share with the right tuple element buffer.
    const auto operand_indices = shared_operand_indices();
    return operand_indices.size() == 1 && user_index[0] == operand_indices[0];
  }
  if (user->opcode() == HloOpcode::kCall) {
    // Iterate over all values in the value set since pipelining or loop
    // crossing can introduce multiple values.
    std::vector<HloUse> uses;
    for (const HloValue* value : GetValueSet(operand, operand_index).values()) {
      for (const HloUse& use : value->GetUses()) {
        uses.push_back(use);
      }
    }
    // Return true iff:
    // *) There exists two uses of 'operand'.
    // *) One use is by 'user' (caller).
    // *) One use is by root instruction of called computation (callee root).
    //    (Note: we check the root of the called computation, because the
    //     root result buffer is required to alias with the Call result buffer).
    // *) The root instruction of the called computation is element-wise on
    //    'operand'.
    const bool found_caller_use =
        absl::c_find_if(uses, [user](const HloUse& use) {
          return use.instruction == user;
        }) != uses.end();
    const HloInstruction* callee_root =
        UnwrapPassthrough(user->to_apply()->root_instruction());
    const bool found_elementwise_callee_use =
        absl::c_find_if(uses, [callee_root](const HloUse& use) {
          return use.instruction == callee_root &&
                 callee_root->IsElementwiseOnOperand(use.operand_number);
        }) != uses.end();
    return uses.size() == 2 && found_caller_use && found_elementwise_callee_use;
  }

  // Loop fusions that contain transposing copies won't reach here as they have
  // different layouts, which fails the check in the beginning of this function.
  return absl::c_all_of(shared_operand_indices(), [&](int64_t operand_number) {
    return user->IsElementwiseOnOperand(operand_number);
  });
}

bool HloDataflowAnalysis::CanShareOperandValueBufferWithUser(
    const HloValue& operand_value, HloInstruction* user,
    const ShapeIndex& user_index, const AliasInfo* alias_info) const {
  const auto is_root_position = [&]() {
    return user->IsRoot() && absl::c_any_of(operand_value.positions(),
                                            [user](const HloPosition& pos) {
                                              return pos.instruction == user;
                                            });
  };
  if (IsPassthrough(user) && !is_root_position()) {
    return false;
  }
  bool used_by_user = false;
  for (const HloPosition& position : operand_value.positions()) {
    if (!user->IsUserOf(position.instruction)) {
      continue;
    }
    if (!MayUseOperandValue(position.index, user) && !is_root_position()) {
      continue;
    }
    if (!CanShareOperandBufferWithUser(position.instruction, position.index,
                                       user, user_index, alias_info)) {
      return false;
    }
    used_by_user = true;
  }
  return used_by_user;
}

absl::Status HloDataflowPropagation::ForEachCallBoundaryWithStatus(
    const HloInstruction* callsite,
    absl::FunctionRef<absl::Status(const HloCallBoundary&)> fn,
    const HloCallBoundaryOptions& options) {
  if (callsite == nullptr || !IsCallBoundaryCandidate(callsite, options)) {
    return absl::OkStatus();
  }
  const bool filter_threads = options.execution_threads != nullptr &&
                              !options.execution_threads->empty();
  auto is_computation_thread_included = [&](const HloComputation* comp) {
    return !filter_threads ||
           HloInstruction::IsThreadIncluded(comp->execution_thread(),
                                            *options.execution_threads);
  };
  if (callsite->parent() != nullptr &&
      !is_computation_thread_included(callsite->parent())) {
    return absl::OkStatus();
  }
  const auto& operands = callsite->operands();
  switch (callsite->opcode()) {
    case HloOpcode::kCall: {
      HloComputation* callee = callsite->to_apply();
      if (callee != nullptr && is_computation_thread_included(callee)) {
        return fn(HloCallBoundary(callsite, callee, operands,
                                  /*first_operand_index_in=*/0,
                                  /*root_feeds_callsite_in=*/true,
                                  /*callsite_output_prefix_in=*/{}));
      }
      return absl::OkStatus();
    }
    case HloOpcode::kWhile: {
      HloComputation* condition = callsite->while_condition();
      if (condition != nullptr && is_computation_thread_included(condition)) {
        ABSL_RETURN_IF_ERROR(fn(HloCallBoundary(callsite, condition, operands,
                                           /*first_operand_index_in=*/0,
                                           /*root_feeds_callsite_in=*/false,
                                           /*callsite_output_prefix_in=*/{})));
      }
      HloComputation* body = callsite->while_body();
      if (body != nullptr && is_computation_thread_included(body)) {
        ABSL_RETURN_IF_ERROR(fn(HloCallBoundary(callsite, body, operands,
                                           /*first_operand_index_in=*/0,
                                           /*root_feeds_callsite_in=*/true,
                                           /*callsite_output_prefix_in=*/{})));
      }
      return absl::OkStatus();
    }
    case HloOpcode::kConditional: {
      const absl::Span<HloInstruction* const> all_operands(operands);
      for (int64_t b = 0; b < callsite->branch_count(); ++b) {
        HloComputation* branch = callsite->branch_computation(b);
        if (branch == nullptr || !is_computation_thread_included(branch)) {
          continue;
        }
        const int64_t op_idx = b + 1;
        const absl::Span<HloInstruction* const> branch_operands =
            op_idx < static_cast<int64_t>(all_operands.size())
                ? all_operands.subspan(op_idx, 1)
                : absl::Span<HloInstruction* const>();
        ABSL_RETURN_IF_ERROR(fn(HloCallBoundary(callsite, branch, branch_operands,
                                           /*first_operand_index_in=*/op_idx,
                                           /*root_feeds_callsite_in=*/true,
                                           /*callsite_output_prefix_in=*/{})));
      }
      return absl::OkStatus();
    }
    case HloOpcode::kAsyncStart: {
      if (filter_threads &&
          !HloInstruction::IsThreadIncluded(callsite->async_execution_thread(),
                                            *options.execution_threads)) {
        return absl::OkStatus();
      }
      HloComputation* wrapped = callsite->async_wrapped_computation();
      if (wrapped != nullptr && is_computation_thread_included(wrapped)) {
        return fn(HloCallBoundary(callsite, wrapped, operands,
                                  /*first_operand_index_in=*/0,
                                  /*root_feeds_callsite_in=*/true,
                                  /*callsite_output_prefix_in=*/{1}));
      }
      return absl::OkStatus();
    }
    case HloOpcode::kFusion: {
      HloComputation* fused = callsite->fused_instructions_computation();
      if (fused != nullptr && is_computation_thread_included(fused)) {
        return fn(HloCallBoundary(callsite, fused, operands,
                                  /*first_operand_index_in=*/0,
                                  /*root_feeds_callsite_in=*/true,
                                  /*callsite_output_prefix_in=*/{}));
      }
      return absl::OkStatus();
    }
    case HloOpcode::kScan: {
      if (Cast<HloScanInstruction>(callsite)->is_associative() !=
          TRI_STATE_TRUE) {
        return absl::OkStatus();
      }
      HloComputation* body = callsite->to_apply();
      if (body != nullptr && is_computation_thread_included(body)) {
        return fn(HloCallBoundary(callsite, body, operands,
                                  /*first_operand_index_in=*/0,
                                  /*root_feeds_callsite_in=*/true,
                                  /*callsite_output_prefix_in=*/{}));
      }
      return absl::OkStatus();
    }
    default:
      return absl::OkStatus();
  }
}

void HloDataflowPropagation::ForEachCallBoundary(
    const HloInstruction* callsite,
    absl::FunctionRef<void(const HloCallBoundary&)> fn,
    const HloCallBoundaryOptions& options) {
  CHECK_OK(ForEachCallBoundaryWithStatus(
      callsite,
      [&](const HloCallBoundary& boundary) {
        fn(boundary);
        return absl::OkStatus();
      },
      options));
}

absl::Status HloDataflowPropagation::ForEachCallerBoundaryWithStatus(
    const HloComputation* callee,
    absl::FunctionRef<absl::Status(const HloCallBoundary&)> fn,
    const HloCallBoundaryOptions& options) {
  if (callee == nullptr) {
    return absl::OkStatus();
  }
  for (HloInstruction* caller : callee->caller_instructions()) {
    ABSL_RETURN_IF_ERROR(ForEachCallBoundaryWithStatus(
        caller,
        [&](const HloCallBoundary& boundary) -> absl::Status {
          if (boundary.callee != callee) {
            return absl::OkStatus();
          }
          return fn(boundary);
        },
        options));
  }
  return absl::OkStatus();
}

void HloDataflowPropagation::ForEachCallerBoundary(
    const HloComputation* callee,
    absl::FunctionRef<void(const HloCallBoundary&)> fn,
    const HloCallBoundaryOptions& options) {
  CHECK_OK(ForEachCallerBoundaryWithStatus(
      callee,
      [&](const HloCallBoundary& boundary) {
        fn(boundary);
        return absl::OkStatus();
      },
      options));
}

absl::Status HloDataflowPropagation::ForEachCalledParameterWithStatus(
    const HloInstruction* callsite, int64_t operand_number,
    absl::FunctionRef<absl::Status(HloInstruction*)> fn,
    const HloCallBoundaryOptions& options) {
  return ForEachCallBoundaryWithStatus(
      callsite,
      [&](const HloCallBoundary& boundary) -> absl::Status {
        const int64_t param_no = operand_number - boundary.first_operand_index;
        if (param_no >= 0 && param_no < boundary.num_parameters()) {
          return fn(boundary.callee_parameter(param_no));
        }
        return absl::OkStatus();
      },
      options);
}

void HloDataflowPropagation::ForEachCalledParameter(
    const HloInstruction* callsite, int64_t operand_number,
    absl::FunctionRef<void(HloInstruction*)> fn,
    const HloCallBoundaryOptions& options) {
  CHECK_OK(ForEachCalledParameterWithStatus(
      callsite, operand_number,
      [&](HloInstruction* param) {
        fn(param);
        return absl::OkStatus();
      },
      options));
}

absl::Status HloDataflowPropagation::ForEachWhileBoundaryInstructionWithStatus(
    const HloInstruction* while_inst,
    absl::FunctionRef<absl::Status(const HloInstruction*)> fn) {
  if (while_inst == nullptr || while_inst->opcode() != HloOpcode::kWhile) {
    return absl::OkStatus();
  }
  if (while_inst->operand_count() > 0) {
    ABSL_RETURN_IF_ERROR(fn(while_inst->operand(0)));
  }
  for (HloComputation* subcomp :
       {while_inst->while_body(), while_inst->while_condition()}) {
    if (subcomp != nullptr && subcomp->num_parameters() > 0) {
      ABSL_RETURN_IF_ERROR(fn(subcomp->parameter_instruction(0)));
    }
  }
  if (while_inst->while_body() != nullptr &&
      while_inst->while_body()->root_instruction() != nullptr) {
    ABSL_RETURN_IF_ERROR(fn(while_inst->while_body()->root_instruction()));
  }
  return fn(while_inst);
}

void HloDataflowPropagation::ForEachWhileBoundaryInstruction(
    const HloInstruction* while_inst,
    absl::FunctionRef<void(const HloInstruction*)> fn) {
  CHECK_OK(ForEachWhileBoundaryInstructionWithStatus(
      while_inst, [&](const HloInstruction* inst) {
        fn(inst);
        return absl::OkStatus();
      }));
}

ShapeIndex HloDataflowPropagation::GetForwardedUseOutputIndex(
    const HloUse& use) {
  ShapeIndex output_index;
  if (use.instruction->opcode() == HloOpcode::kTuple ||
      (use.instruction->opcode() == HloOpcode::kAllReduce &&
       use.instruction->shape().IsTuple())) {
    output_index.push_back(use.operand_number);
    output_index.insert(output_index.end(), use.operand_index.begin(),
                        use.operand_index.end());
  } else if (use.instruction->opcode() == HloOpcode::kGetTupleElement) {
    for (int64_t i = 1; i < use.operand_index.size(); ++i) {
      output_index.push_back(use.operand_index[i]);
    }
  } else {
    output_index = use.operand_index;
  }
  return output_index;
}

const HloInstruction* HloDataflowPropagation::PreferredWhileBoundarySource(
    const HloInstruction* while_inst, const ShapeIndex& index,
    const HloInstruction* fallback_source) {
  const HloInstruction* caller_source = nullptr;
  if (IsComputationIncluded(while_inst->parent())) {
    if (HasValueAt(while_inst, index)) {
      caller_source = while_inst;
    } else if (while_inst->operand_count() > 0 &&
               HasValueAt(while_inst->operand(0), index)) {
      caller_source = while_inst->operand(0);
    }
  }
  if (caller_source == nullptr) {
    caller_source = fallback_source;
  }
  const bool has_caller = caller_source != nullptr &&
                          IsComputationIncluded(caller_source->parent()) &&
                          HasValueAt(caller_source, index);
  const HloComputation* body = while_inst->while_body();
  if (body != nullptr && IsComputationIncluded(body)) {
    if (body->num_parameters() > 0) {
      const HloInstruction* body_param = body->parameter_instruction(0);
      if (HasValueAt(body_param, index) &&
          (!has_caller || !IsStaleWhileBodyValue(while_inst, index, body_param,
                                                 caller_source))) {
        return body_param;
      }
    }
    const HloInstruction* body_root = body->root_instruction();
    if (body_root != nullptr && HasValueAt(body_root, index) &&
        (!has_caller ||
         !IsStaleWhileBodyValue(while_inst, index, body_root, caller_source))) {
      return body_root;
    }
  }
  return caller_source;
}

absl::Status HloDataflowPropagation::ForEachConstrainedSubshape(
    const HloInstruction* instruction,
    absl::FunctionRef<absl::Status(const ShapeIndex&)> fn) const {
  if (instruction == nullptr || !IsComputationIncluded(instruction->parent())) {
    return absl::OkStatus();
  }
  return dataflow_analysis_->GetInstructionValueSet(instruction)
      .ForEachElementWithStatus(
          [&](const ShapeIndex& index, const HloValueSet&) -> absl::Status {
            if (!HasValueAt(instruction, index)) {
              return absl::OkStatus();
            }
            return fn(index);
          });
}

absl::Status HloDataflowPropagation::FlushPending(bool* dirty, bool* changed) {
  if (*dirty) {
    *dirty = false;
    *changed = true;
    return FlushComputationPropagation();
  }
  return absl::OkStatus();
}

absl::InlinedVector<HloInstruction*, 2>
HloDataflowPropagation::GetCallBoundaryUsers(
    const HloInstruction* instruction) {
  auto collect_users = [&]() {
    absl::InlinedVector<HloInstruction*, 2> users;
    for (HloInstruction* user : instruction->users()) {
      if (IsCallerBoundaryCandidate(user, options_)) {
        users.push_back(user);
      }
    }
    return users;
  };
  if (instruction->user_count() <= kMaxCallBoundaryUsersToScan) {
    return collect_users();
  }
  auto [it, inserted] = call_boundary_users_cache_.try_emplace(instruction);
  if (inserted) {
    it->second = collect_users();
  }
  return it->second;
}

absl::Status HloDataflowPropagation::PropagateWhileBoundary(
    const HloInstruction* while_inst, const ShapeIndex& index,
    const HloInstruction* fallback_source, bool allow_override, bool* changed,
    bool check_caller_to_body) {
  const HloInstruction* source =
      PreferredWhileBoundarySource(while_inst, index, fallback_source);
  if (source == nullptr || !HasValueAt(source, index)) {
    return absl::OkStatus();
  }
  if (check_caller_to_body) {
    const HloComputation* body = while_inst->while_body();
    if (body == nullptr || !IsComputationIncluded(body) ||
        body->num_parameters() == 0) {
      return absl::OkStatus();
    }
    if (!HasValueAt(body->parameter_instruction(0), index) &&
        !HasValueAt(body->root_instruction(), index) &&
        !ShouldPropagateCallerToWhileBody(while_inst, index, source)) {
      return absl::OkStatus();
    }
  }
  return ForEachWhileBoundaryInstructionWithStatus(
      while_inst, [&](const HloInstruction* boundary_inst) -> absl::Status {
        if (!IsComputationIncluded(boundary_inst->parent())) {
          return absl::OkStatus();
        }
        return PropagateAcrossEdge(source, index, boundary_inst, index,
                                   allow_override, changed);
      });
}

absl::Status HloDataflowPropagation::PropagateParameterToCallers(
    const HloInstruction* param, const ShapeIndex& index, bool allow_override,
    bool* changed) {
  const int64_t param_no = param->parameter_number();
  return ForEachCallerBoundaryWithStatus(
      param->parent(),
      [&](const HloCallBoundary& boundary) -> absl::Status {
        const HloInstruction* caller = boundary.callsite;
        if (!IsComputationIncluded(caller->parent()) ||
            param_no >= boundary.num_parameters()) {
          return absl::OkStatus();
        }
        if (caller->opcode() == HloOpcode::kWhile) {
          return PropagateWhileBoundary(caller, index, param, allow_override,
                                        changed,
                                        /*check_caller_to_body=*/false);
        }
        return PropagateAcrossEdge(
            param, index, boundary.caller_operand(param_no), index,
            allow_override && caller->opcode() == HloOpcode::kAsyncStart,
            changed);
      },
      options_);
}

absl::Status HloDataflowPropagation::PropagateRootToCallers(
    const HloInstruction* root, const ShapeIndex& index, bool allow_override,
    bool* changed) {
  const HloComputation* computation = root->parent();
  return ForEachCallerBoundaryWithStatus(
      computation,
      [&](const HloCallBoundary& boundary) -> absl::Status {
        const HloInstruction* caller = boundary.callsite;
        if (!boundary.root_feeds_callsite ||
            !IsComputationIncluded(caller->parent())) {
          return absl::OkStatus();
        }
        if (caller->opcode() == HloOpcode::kWhile) {
          return PropagateWhileBoundary(caller, index, root, allow_override,
                                        changed,
                                        /*check_caller_to_body=*/false);
        }
        if (caller->opcode() == HloOpcode::kConditional) {
          if (!ShouldPropagateAcrossRootBoundary(boundary)) {
            return absl::OkStatus();
          }
          const HloComputation* preferred_branch =
              PreferredConditionalBranch(caller);
          const HloInstruction* best_root =
              preferred_branch != nullptr &&
                      IsComputationIncluded(preferred_branch)
                  ? preferred_branch->root_instruction()
                  : nullptr;
          const bool use_best =
              best_root != nullptr &&
              (preferred_branch == computation || HasValueAt(best_root, index));
          return PropagateAcrossEdge(use_best ? best_root : root, index, caller,
                                     index, allow_override && use_best,
                                     changed);
        }
        return PropagateAcrossEdge(root, index, caller,
                                   boundary.CallerOutputIndex(index),
                                   allow_override, changed);
      },
      options_);
}

absl::Status HloDataflowPropagation::PropagateCallerOutputToCallees(
    const HloInstruction* caller, const ShapeIndex& index, bool allow_override,
    bool* changed) {
  if (caller->opcode() == HloOpcode::kWhile) {
    return PropagateWhileBoundary(caller, index, caller, allow_override,
                                  changed,
                                  /*check_caller_to_body=*/true);
  }
  return ForEachCallBoundaryWithStatus(
      caller,
      [&](const HloCallBoundary& boundary) -> absl::Status {
        if (!IsComputationIncluded(boundary.callee) ||
            !ShouldPropagateAcrossRootBoundary(boundary)) {
          return absl::OkStatus();
        }
        std::optional<ShapeIndex> root_index = boundary.CalleeRootIndex(index);
        if (!root_index.has_value()) {
          return absl::OkStatus();
        }
        return PropagateAcrossEdge(caller, index, boundary.callee_root(),
                                   *root_index, /*allow_override=*/false,
                                   changed);
      },
      options_);
}

absl::Status HloDataflowPropagation::PropagateCallerOperandToCallees(
    const HloInstruction* caller, const HloInstruction* operand,
    const ShapeIndex& index, bool allow_override, bool* changed) {
  if (caller->opcode() == HloOpcode::kWhile) {
    if (caller->operand_count() > 0 && caller->operand(0) == operand) {
      return PropagateWhileBoundary(caller, index, operand, allow_override,
                                    changed,
                                    /*check_caller_to_body=*/true);
    }
    return absl::OkStatus();
  }
  return ForEachCallBoundaryWithStatus(
      caller,
      [&](const HloCallBoundary& boundary) -> absl::Status {
        if (!IsComputationIncluded(boundary.callee)) {
          return absl::OkStatus();
        }
        for (int64_t param_no = 0; param_no < boundary.num_parameters();
             ++param_no) {
          if (boundary.caller_operand(param_no) == operand) {
            ABSL_RETURN_IF_ERROR(PropagateAcrossEdge(
                operand, index, boundary.callee_parameter(param_no), index,
                /*allow_override=*/false, changed));
          }
        }
        return absl::OkStatus();
      },
      options_);
}

absl::Status HloDataflowPropagation::PropagateForValue(const HloValue& value) {
  for (const HloPosition& pos : value.positions()) {
    HloInstruction* inst = pos.instruction;
    const ShapeIndex& index = pos.index;
    HloComputation* computation = inst->parent();
    if (!IsComputationIncluded(computation)) {
      continue;
    }
    const bool is_parameter = inst->opcode() == HloOpcode::kParameter;
    const bool is_root =
        computation != nullptr && inst == computation->root_instruction();
    const bool is_caller_output = IsCallerBoundaryCandidate(inst, options_);
    absl::InlinedVector<HloInstruction*, 2> call_users =
        GetCallBoundaryUsers(inst);
    if ((!is_parameter && !is_root && !is_caller_output &&
         call_users.empty()) ||
        !HasValueAt(inst, index)) {
      continue;
    }
    if (is_parameter) {
      ABSL_RETURN_IF_ERROR(PropagateParameterToCallers(
          inst, index, /*allow_override=*/false, /*changed=*/nullptr));
    }
    if (is_root) {
      ABSL_RETURN_IF_ERROR(PropagateRootToCallers(
          inst, index, /*allow_override=*/false, /*changed=*/nullptr));
    }
    if (is_caller_output) {
      ABSL_RETURN_IF_ERROR(PropagateCallerOutputToCallees(
          inst, index, /*allow_override=*/false, /*changed=*/nullptr));
    }
    for (HloInstruction* user : call_users) {
      ABSL_RETURN_IF_ERROR(PropagateCallerOperandToCallees(
          user, inst, index, /*allow_override=*/false, /*changed=*/nullptr));
    }
  }
  return absl::OkStatus();
}

absl::Status HloDataflowPropagation::PropagateCalleeToCallers(
    HloComputation* computation, bool* changed) {
  bool dirty = false;
  for (HloInstruction* param : computation->parameter_instructions()) {
    ABSL_RETURN_IF_ERROR(
        ForEachConstrainedSubshape(param, [&](const ShapeIndex& index) {
          return PropagateParameterToCallers(param, index,
                                             /*allow_override=*/true, &dirty);
        }));
    ABSL_RETURN_IF_ERROR(FlushPending(&dirty, changed));
  }

  HloInstruction* root = computation->root_instruction();
  ABSL_RETURN_IF_ERROR(
      ForEachConstrainedSubshape(root, [&](const ShapeIndex& index) {
        return PropagateRootToCallers(root, index, /*allow_override=*/true,
                                      &dirty);
      }));
  return FlushPending(&dirty, changed);
}

absl::Status HloDataflowPropagation::PropagateCallerToCallees(
    HloComputation* computation, bool* changed) {
  auto visit_inst = [&](HloInstruction* inst) -> absl::Status {
    bool dirty = false;
    if (inst->opcode() == HloOpcode::kWhile) {
      const HloInstruction* init = inst->operand(0);
      HloComputation* body = inst->while_body();
      bool while_changed = false;
      for (const HloInstruction* source :
           {static_cast<const HloInstruction*>(inst), init}) {
        ABSL_RETURN_IF_ERROR(
            ForEachConstrainedSubshape(source, [&](const ShapeIndex& index) {
              return PropagateWhileBoundary(inst, index, source,
                                            /*allow_override=*/true, &dirty,
                                            /*check_caller_to_body=*/true);
            }));
        ABSL_RETURN_IF_ERROR(FlushPending(&dirty, &while_changed));
      }
      if (while_changed && IsComputationIncluded(body)) {
        *changed = true;
        ABSL_RETURN_IF_ERROR(PropagateCalleeToCallers(body, changed));
      }
      return absl::OkStatus();
    }
    return ForEachCallBoundaryWithStatus(
        inst,
        [&](const HloCallBoundary& boundary) -> absl::Status {
          if (!IsComputationIncluded(boundary.callee)) {
            return absl::OkStatus();
          }
          bool callee_changed = false;
          for (int64_t param_no = 0; param_no < boundary.num_parameters();
               ++param_no) {
            const HloInstruction* operand = boundary.caller_operand(param_no);
            HloInstruction* param = boundary.callee_parameter(param_no);
            ABSL_RETURN_IF_ERROR(ForEachConstrainedSubshape(
                operand, [&](const ShapeIndex& index) {
                  return PropagateAcrossEdge(operand, index, param, index,
                                             /*allow_override=*/false, &dirty);
                }));
          }
          ABSL_RETURN_IF_ERROR(FlushPending(&dirty, &callee_changed));
          if (ShouldPropagateAcrossRootBoundary(boundary)) {
            ABSL_RETURN_IF_ERROR(
                ForEachConstrainedSubshape(inst, [&](const ShapeIndex& index) {
                  std::optional<ShapeIndex> root_index =
                      boundary.CalleeRootIndex(index);
                  if (!root_index.has_value()) {
                    return absl::OkStatus();
                  }
                  return PropagateAcrossEdge(
                      inst, index, boundary.callee_root(), *root_index,
                      /*allow_override=*/false, &dirty);
                }));
          }
          ABSL_RETURN_IF_ERROR(FlushPending(&dirty, &callee_changed));
          if (callee_changed) {
            *changed = true;
            ABSL_RETURN_IF_ERROR(PropagateCalleeToCallers(boundary.callee, changed));
          }
          return absl::OkStatus();
        },
        options_);
  };

  std::vector<HloInstruction*> boundary_insts;
  for (HloInstruction* inst : computation->instructions()) {
    bool has_boundary = false;
    ForEachCallBoundary(
        inst, [&](const HloCallBoundary&) { has_boundary = true; }, options_);
    if (has_boundary) {
      boundary_insts.push_back(inst);
      ABSL_RETURN_IF_ERROR(visit_inst(inst));
    }
  }
  for (auto it = boundary_insts.rbegin(); it != boundary_insts.rend(); ++it) {
    ABSL_RETURN_IF_ERROR(visit_inst(*it));
  }
  return absl::OkStatus();
}

absl::Status HloDataflowPropagation::Run(
    absl::Span<HloComputation* const> computations) {
  call_boundary_users_cache_.clear();
  ResetPropagationState();
  bool changed = true;
  while (changed) {
    changed = false;
    // Pass 1 (bottom up): propagate from constrained callee parameters and
    // roots to caller operands and results.
    for (HloComputation* computation : computations) {
      if (IsComputationIncluded(computation)) {
        ABSL_RETURN_IF_ERROR(PropagateCalleeToCallers(computation, &changed));
      }
    }
    // Pass 2 (top down): propagate from constrained caller operands and
    // results to callee parameters and roots.
    for (auto it = computations.rbegin(); it != computations.rend(); ++it) {
      if (IsComputationIncluded(*it)) {
        ABSL_RETURN_IF_ERROR(PropagateCallerToCallees(*it, &changed));
      }
    }
  }
  return absl::OkStatus();
}

}  // namespace xla
