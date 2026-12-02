/* Copyright 2018 The OpenXLA Authors.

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

#include "xla/service/while_util.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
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
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/types/span.h"
#include "xla/comparison_util.h"
#include "xla/frontend_attributes.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/transforms/call_inliner.h"
#include "xla/layout_util.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/service/pattern_matcher.h"
#include "xla/service/tuple_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {

using absl::StrCat;

static absl::StatusOr<
    std::pair<HloComputation*, CallInliner::InlinedInstructionMap>>
WidenWhileCondition(HloComputation* narrow_condition, const Shape& wide_shape) {
  const Shape& narrow_shape =
      narrow_condition->parameter_instruction(0)->shape();

  HloComputation* wide_while_cond = [&]() {
    HloComputation::Builder builder(StrCat("wide.", narrow_condition->name()));
    builder.AddInstruction(HloInstruction::CreateParameter(
        0, wide_shape,
        absl::StrCat("wide.",
                     narrow_condition->parameter_instruction(0)->name())));

    // This is needed so that the root instruction is shaped as a PRED[] -- we
    // need to get this right to begin with since we can't mutate the type of
    // the root instruction later.  We later change the root instruction to
    // something more appropriate.
    builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
    return narrow_condition->parent()->AddEmbeddedComputation(builder.Build());
  }();

  HloInstruction* truncated_parameter = TupleUtil::ExtractPrefix(
      wide_while_cond->parameter_instruction(0),
      narrow_shape.tuple_shapes().size(),
      absl::StrCat("renarrowed.",
                   wide_while_cond->parameter_instruction(0)->name()));
  HloInstruction* call_narrow_cond = wide_while_cond->AddInstruction(
      HloInstruction::CreateCall(ShapeUtil::MakeShape(PRED, {}),
                                 {truncated_parameter}, narrow_condition));
  call_narrow_cond->set_original_value(
      std::make_shared<OriginalValue>(call_narrow_cond->shape(),
                                      /*call_hierarchy=*/""));

  wide_while_cond->set_root_instruction(call_narrow_cond);

  ABSL_ASSIGN_OR_RETURN(auto inlined_instructions_map,
                   CallInliner::Inline(call_narrow_cond));
  return {{wide_while_cond, std::move(inlined_instructions_map)}};
}

static absl::StatusOr<
    std::pair<HloComputation*, CallInliner::InlinedInstructionMap>>
WidenWhileBody(HloComputation* narrow_body, const Shape& wide_shape) {
  const Shape& narrow_shape = narrow_body->parameter_instruction(0)->shape();

  HloComputation* wide_while_body = [&]() {
    HloComputation::Builder builder(StrCat("wide.", narrow_body->name()));
    builder.AddInstruction(HloInstruction::CreateParameter(
        0, wide_shape,
        absl::StrCat("wide.", narrow_body->parameter_instruction(0)->name())));
    return narrow_body->parent()->AddEmbeddedComputation(builder.Build());
  }();

  HloInstruction* wide_parameter = wide_while_body->parameter_instruction(0);
  HloInstruction* truncated_parameter = TupleUtil::ExtractPrefix(
      wide_parameter, narrow_shape.tuple_shapes().size(),
      absl::StrCat("renarrowed.",
                   wide_while_body->parameter_instruction(0)->name()));
  HloInstruction* call_narrow_body =
      wide_while_body->AddInstruction(HloInstruction::CreateCall(
          narrow_shape, {truncated_parameter}, narrow_body));
  call_narrow_body->set_original_value(
      std::make_shared<OriginalValue>(call_narrow_body->shape(),
                                      /*call_hierarchy=*/""));

  std::vector<HloInstruction*> live_through_values;
  for (int i = narrow_shape.tuple_shapes().size();
       i < wide_shape.tuple_shapes().size(); i++) {
    live_through_values.push_back(wide_while_body->AddInstruction(
        HloInstruction::CreateGetTupleElement(wide_shape.tuple_shapes(i),
                                              wide_parameter, i),
        absl::StrCat(wide_while_body->name(), ".through.",
                     i - narrow_shape.tuple_shapes().size())));
  }

  wide_while_body->set_root_instruction(
      TupleUtil::AppendSuffix(call_narrow_body, live_through_values));

  ABSL_ASSIGN_OR_RETURN(auto inlined_instructions_map,
                   CallInliner::Inline(call_narrow_body));
  return {{wide_while_body, std::move(inlined_instructions_map)}};
}

/*static*/ void WhileUtil::CreateLoopInvariantCopy(
    HloInstruction* to_hoist, HloInstruction* while_instr,
    const std::function<bool(HloInstruction*)>& is_hoisted,
    const std::function<HloInstruction*(HloInstruction*)>& get_hoisted,
    const std::function<void(HloInstruction*, HloInstruction*)>& set_hoisted) {
  HloComputation* parent_of_while = while_instr->parent();
  HloComputation* while_body = while_instr->while_body();

  struct DFSFrame {
    HloInstruction* instruction;
    int64_t operand_index;
  };

  absl::InlinedVector<DFSFrame, 8> dfs_stack;
  dfs_stack.push_back({to_hoist, 0});

  HloInstruction* while_body_param = while_body->parameter_instruction(0);
  HloInstruction* while_operand = while_instr->mutable_operand(0);

  do {
    DFSFrame* frame = &dfs_stack.back();
    // All of the operands for old_instruction have been cloned, so it is time
    // to clone old_instruction itself.
    if (frame->operand_index == frame->instruction->operand_count()) {
      HloInstruction* old_instruction = frame->instruction;

      // Check if this instruction might have already been hoisted.
      if (!is_hoisted(old_instruction)) {
        auto get_new_operand = [&](HloInstruction* old_operand) {
          return old_operand == while_body_param ? while_operand
                                                 : get_hoisted(old_operand);
        };

        absl::InlinedVector<HloInstruction*, 4> new_operands;
        absl::c_transform(old_instruction->operands(),
                          std::back_inserter(new_operands), get_new_operand);

        HloInstruction* new_instruction = parent_of_while->AddInstruction(
            old_instruction->CloneWithNewOperands(old_instruction->shape(),
                                                  new_operands));

        if (while_instr->original_value() != nullptr &&
            old_instruction->original_value() != nullptr) {
          std::optional<std::string> call_hierarchy =
              while_instr->original_value()->call_hierarchy();

          std::string original_call_prefix;
          if (call_hierarchy.has_value() && !call_hierarchy->empty()) {
            std::string hoisted_call_hierarchy = *call_hierarchy;
            if (absl::StrContains(hoisted_call_hierarchy, "#$")) {
              absl::StrReplaceAll({{"#$", "#*"}}, &hoisted_call_hierarchy);
            } else if (!absl::EndsWith(hoisted_call_hierarchy, "#*")) {
              absl::StrAppend(&hoisted_call_hierarchy, "#*");
            }
            original_call_prefix = absl::StrCat(hoisted_call_hierarchy, "/");
          } else if (!while_instr->original_value()->IsEmpty()) {
            const auto& first_leaf = while_instr->original_value()
                                         ->original_arrays()
                                         .begin()
                                         ->second;
            if (first_leaf.has_value() &&
                !first_leaf->instruction_name.empty()) {
              original_call_prefix =
                  absl::StrCat(first_leaf->instruction_name, "#*/");
            }
          }

          auto new_original_value = std::make_shared<OriginalValue>(
              *old_instruction->original_value());
          for (auto& [shape_index, original_array] :
               new_original_value->mutable_original_arrays()) {
            if (original_array) {
              original_array->instruction_name = absl::StrCat(
                  original_call_prefix, original_array->instruction_name);
            }
          }

          if (call_hierarchy.has_value()) {
            std::string hoisted_call_hierarchy = *call_hierarchy;
            if (absl::StrContains(hoisted_call_hierarchy, "#$")) {
              absl::StrReplaceAll({{"#$", "#*"}}, &hoisted_call_hierarchy);
            } else if (!absl::EndsWith(hoisted_call_hierarchy, "#*")) {
              absl::StrAppend(&hoisted_call_hierarchy, "#*");
            }
            if (new_original_value->call_hierarchy().has_value()) {
              new_original_value->set_call_hierarchy(
                  absl::StrCat(hoisted_call_hierarchy, "/",
                               *new_original_value->call_hierarchy()));
            } else {
              new_original_value->set_call_hierarchy(
                  std::move(hoisted_call_hierarchy));
            }
          }

          new_instruction->set_original_value(std::move(new_original_value));
        }
        set_hoisted(old_instruction, new_instruction);
      }

      dfs_stack.pop_back();
      continue;
    }

    HloInstruction* next_operand =
        frame->instruction->mutable_operand(frame->operand_index++);
    if (next_operand == while_body_param || is_hoisted(next_operand)) {
      continue;
    }

    dfs_stack.push_back({next_operand, 0});
  } while (!dfs_stack.empty());
}

/*static*/ absl::StatusOr<WhileUtil::MakeInstructionsLiveInResult>
WhileUtil::MakeInstructionsLiveIn(
    HloInstruction* while_instr,
    absl::Span<HloInstruction* const> instructions) {
  CHECK(while_instr->shape().IsTuple());

  int elements_in_old_while_shape = while_instr->shape().tuple_shapes().size();
  Shape new_while_shape = while_instr->shape();
  for (auto* instruction : instructions) {
    *new_while_shape.add_tuple_shapes() = instruction->shape();
  }

  HloComputation* new_while_condition;
  CallInliner::InlinedInstructionMap inlined_condition_instructions_map;
  ABSL_ASSIGN_OR_RETURN(
      std::tie(new_while_condition, inlined_condition_instructions_map),
      WidenWhileCondition(while_instr->while_condition(), new_while_shape));

  HloComputation* new_while_body;
  CallInliner::InlinedInstructionMap inlined_instructions_map;
  ABSL_ASSIGN_OR_RETURN(std::tie(new_while_body, inlined_instructions_map),
                   WidenWhileBody(while_instr->while_body(), new_while_shape));

  HloInstruction* new_while_init =
      TupleUtil::AppendSuffix(while_instr->mutable_operand(0), instructions);
  HloComputation* containing_computation = while_instr->parent();
  HloInstruction* new_while = while_instr->AddInstruction(
      HloInstruction::CreateWhile(new_while_shape, new_while_condition,
                                  new_while_body, new_while_init));
  new_while_init->set_original_value(
      while_instr->while_init()->original_value());
  new_while->set_original_value(while_instr->original_value());
  if (while_instr->while_body()->num_parameters() == 1) {
    CHECK_EQ(new_while_body->num_parameters(), 1);
    new_while_body->parameter_instruction(0)->set_original_value(
        while_instr->while_body()->parameter_instruction(0)->original_value());
  }
  if (while_instr->while_condition()->num_parameters() == 1) {
    CHECK_EQ(new_while_condition->num_parameters(), 1);
    new_while_condition->parameter_instruction(0)->set_original_value(
        while_instr->while_condition()
            ->parameter_instruction(0)
            ->original_value());
  }
  new_while_body->root_instruction()->set_original_value(
      while_instr->while_body()->root_instruction()->original_value());
  AppendToWhileLoopOriginalValue(
      new_while, HloInstruction::InstructionVector(instructions.begin(),
                                                   instructions.end()));

  // We want to get rid of the old while instruction even if it has side
  // effecting operations so we do a manual HloComputation::RemoveInstruction
  // instead of relying on HloComputation::ReplaceInstruction.
  HloInstruction* replacement_instr = TupleUtil::ExtractPrefix(
      new_while, while_instr->shape().tuple_shapes().size());
  replacement_instr->CopyOriginalValue(while_instr);
  ABSL_RETURN_IF_ERROR(new_while->CopyAllControlDepsFrom(while_instr));
  ABSL_RETURN_IF_ERROR(while_instr->DropAllControlDeps());
  ABSL_RETURN_IF_ERROR(while_instr->ReplaceAllUsesWith(replacement_instr));
  ABSL_RETURN_IF_ERROR(containing_computation->RemoveInstruction(while_instr));

  HloInstruction* while_body_param = new_while_body->parameter_instruction(0);
  std::vector<HloInstruction*> live_in_instructions;
  for (int64_t i = elements_in_old_while_shape;
       i < new_while_shape.tuple_shapes().size(); i++) {
    HloInstruction* live_in_gte = new_while_body->AddInstruction(
        HloInstruction::CreateGetTupleElement(
            instructions[i - elements_in_old_while_shape]->shape(),
            while_body_param, i),
        absl::StrCat(new_while_body->name(), ".in.",
                     i - elements_in_old_while_shape));
    live_in_gte->CopyOriginalValue(
        instructions[i - elements_in_old_while_shape]);
    live_in_instructions.push_back(live_in_gte);
  }

  WhileUtil::MakeInstructionsLiveInResult result;

  result.new_while_instr = new_while;
  result.replacement_instr = replacement_instr;
  result.while_body_live_in_values = std::move(live_in_instructions);
  result.while_body_instruction_map = std::move(inlined_instructions_map);
  result.while_condition_instruction_map =
      std::move(inlined_condition_instructions_map);

  return std::move(result);
}

static absl::StatusOr<std::unique_ptr<HloComputation>>
MakeCountedLoopConditionComputation(const Shape& loop_state_shape,
                                    int32_t trip_count) {
  Shape scalar_pred = ShapeUtil::MakeShape(PRED, {});

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloComputation> cond_computation,
                   CreateComputationWithSignature({&loop_state_shape},
                                                  scalar_pred, "while_cond"));

  HloInstruction* trip_count_constant =
      cond_computation->AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR0<int32_t>(trip_count)));

  HloInstruction* param = cond_computation->parameter_instruction(0);
  ABSL_ASSIGN_OR_RETURN(HloInstruction * indvar, MakeGetTupleElementHlo(param, 0));

  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * compare,
      MakeCompareHlo(ComparisonDirection::kLt, indvar, trip_count_constant));
  cond_computation->set_root_instruction(compare);
  return std::move(cond_computation);
}

static absl::StatusOr<std::unique_ptr<HloComputation>>
MakeCountedLoopBodyComputation(
    const Shape& loop_state_shape,
    absl::FunctionRef<absl::StatusOr<WhileUtil::LoopStateTy>(
        HloInstruction*, const WhileUtil::LoopStateTy&)>
        loop_body_generator) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloComputation> body_computation,
                   CreateComputationWithSignature(
                       {&loop_state_shape}, loop_state_shape, "while_body"));
  HloInstruction* one = body_computation->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(1)));
  HloInstruction* param = body_computation->parameter_instruction(0);
  ABSL_ASSIGN_OR_RETURN(HloInstruction * indvar, MakeGetTupleElementHlo(param, 0));
  ABSL_ASSIGN_OR_RETURN(HloInstruction * next_indvar,
                   MakeBinaryHlo(HloOpcode::kAdd, indvar, one));

  std::vector<HloInstruction*> loop_body_generator_args;
  for (int i = 1, e = loop_state_shape.tuple_shapes().size(); i < e; i++) {
    ABSL_ASSIGN_OR_RETURN(HloInstruction * tuple_element,
                     MakeGetTupleElementHlo(param, i));
    loop_body_generator_args.push_back(tuple_element);
  }
  ABSL_ASSIGN_OR_RETURN(std::vector<HloInstruction*> next_state,
                   loop_body_generator(indvar, loop_body_generator_args));
  next_state.insert(next_state.begin(), next_indvar);
  HloInstruction* next_state_tuple =
      body_computation->AddInstruction(HloInstruction::CreateTuple(next_state));
  body_computation->set_root_instruction(next_state_tuple);

  return std::move(body_computation);
}

static std::pair<std::unique_ptr<HloInstruction>,
                 std::unique_ptr<HloInstruction>>
MakeInitTupleFromInitValues(const WhileUtil::LoopStateTy& init_values) {
  std::vector<HloInstruction*> init_values_with_indvar;
  init_values_with_indvar.reserve(init_values.size() + 1);
  std::unique_ptr<HloInstruction> zero =
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(0));
  init_values_with_indvar.push_back(zero.get());
  absl::c_copy(init_values, std::back_inserter(init_values_with_indvar));
  return std::make_pair(std::move(zero),
                        HloInstruction::CreateTuple(init_values_with_indvar));
}

// Returns a tuple shape containing a S32, and a shape from each value in
// `init_values`. If a shape from a value in `init_values` doesn't have a
// layout, use a default layout for the shape.
static Shape MakeLoopStateShapeWithLayout(
    const WhileUtil::LoopStateTy& init_values) {
  std::vector<Shape> loop_state_shape_components;
  loop_state_shape_components.reserve(init_values.size() + 1);
  loop_state_shape_components.push_back(ShapeUtil::MakeShape(S32, {}));
  absl::c_transform(init_values,
                    std::back_inserter(loop_state_shape_components),
                    [](HloInstruction* instr) {
                      Shape shape = instr->shape();
                      if (!shape.has_layout()) {
                        LayoutUtil::SetToDefaultLayout(&shape);
                      }
                      return shape;
                    });
  return ShapeUtil::MakeTupleShape(loop_state_shape_components);
}

/*static*/ absl::StatusOr<WhileUtil::OwningLoopStateTy>
WhileUtil::MakeCountedLoop(HloModule* module, int32_t trip_count,
                           const WhileUtil::LoopStateTy& init_values,
                           WhileUtil::LoopBodyGeneratorTy loop_body_generator,
                           const OpMetadata& metadata) {
  CHECK_GE(trip_count, 0);

  // Both MakeCountedLoopConditionComputation and MakeCountedLoopBodyComputation
  // use loop_state_shape to create a literal, which requires loop_state_shape
  // to have a layout.
  Shape loop_state_shape = MakeLoopStateShapeWithLayout(init_values);
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<HloComputation> cond,
      MakeCountedLoopConditionComputation(loop_state_shape, trip_count));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<HloComputation> body,
      MakeCountedLoopBodyComputation(loop_state_shape, loop_body_generator));
  std::unique_ptr<HloInstruction> owned_indvar;
  std::unique_ptr<HloInstruction> owned_init_tuple;
  std::tie(owned_indvar, owned_init_tuple) =
      MakeInitTupleFromInitValues(init_values);
  std::unique_ptr<HloInstruction> owned_while = HloInstruction::CreateWhile(
      loop_state_shape, module->AddEmbeddedComputation(std::move(cond)),
      module->AddEmbeddedComputation(std::move(body)), owned_init_tuple.get());
  owned_while->set_metadata(metadata);
  HloInstruction* while_instr = owned_while.get();

  std::vector<std::unique_ptr<HloInstruction>> owned;
  owned.push_back(std::move(owned_indvar));
  owned.push_back(std::move(owned_init_tuple));
  owned.push_back(std::move(owned_while));
  std::vector<HloInstruction*> while_results;
  for (int64_t i = 0, e = init_values.size(); i < e; i++) {
    std::unique_ptr<HloInstruction> user_state =
        HloInstruction::CreateGetTupleElement(init_values[i]->shape(),
                                              while_instr, i + 1);
    while_results.push_back(user_state.get());
    owned.push_back(std::move(user_state));
  }
  return WhileUtil::OwningLoopStateTy{std::move(owned), while_results};
}

/*static*/ absl::StatusOr<WhileUtil::LoopStateTy> WhileUtil::MakeCountedLoop(
    HloComputation* computation, int32_t trip_count,
    const WhileUtil::LoopStateTy& init_values,
    WhileUtil::LoopBodyGeneratorTy loop_body_generator,
    const OpMetadata& metadata) {
  ABSL_ASSIGN_OR_RETURN(auto owning_loop_state,
                   MakeCountedLoop(computation->parent(), trip_count,
                                   init_values, loop_body_generator, metadata));
  for (auto& instruction_to_add : owning_loop_state.instructions_to_add) {
    computation->AddInstruction(std::move(instruction_to_add));
  }
  return owning_loop_state.while_results;
}

/*static*/ std::vector<HloInstruction*> WhileUtil::GetInvariantGTEsForWhileBody(
    const HloComputation& while_body) {
  std::vector<HloInstruction*> result;
  const HloInstruction::InstructionVector root_operands =
      while_body.root_instruction()->operands();
  for (int i = 0; i < root_operands.size(); i++) {
    HloInstruction* instr = root_operands[i];
    if (instr->opcode() == HloOpcode::kGetTupleElement &&
        instr->tuple_index() == i &&
        instr->operand(0) == while_body.parameter_instruction(0)) {
      result.push_back(instr);
    }
  }
  return result;
}

/*static*/ absl::flat_hash_map<int64_t, absl::InlinedVector<HloInstruction*, 1>>
WhileUtil::GetGTEsMapForWhileConditional(
    const HloComputation& while_conditional) {
  absl::flat_hash_map<int64_t, absl::InlinedVector<HloInstruction*, 1>> result;
  for (HloInstruction* user :
       while_conditional.parameter_instruction(0)->users()) {
    if (user->opcode() == HloOpcode::kGetTupleElement) {
      result[user->tuple_index()].push_back(user);
    }
  }
  return result;
}

/*static*/
absl::Status WhileUtil::IncrementWhileLoopTripCount(
    const HloInstruction& while_instruction, int64_t increment) {
  CHECK_EQ(while_instruction.opcode(), HloOpcode::kWhile);
  const HloComputation* while_body = while_instruction.while_body();
  HloComputation* while_conditional = while_instruction.while_condition();

  HloInstruction* compare = while_conditional->root_instruction();
  if (compare->opcode() != HloOpcode::kCompare) {
    return absl::InvalidArgumentError("While condition root is not a compare");
  }
  HloInstruction* induction_var;
  const HloInstruction* trip_count;
  if ((compare->comparison_direction() == ComparisonDirection::kGt) ||
      (compare->comparison_direction() == ComparisonDirection::kGe)) {
    induction_var = compare->mutable_operand(1);
    trip_count = compare->mutable_operand(0);
  } else if ((compare->comparison_direction() == ComparisonDirection::kLt) ||
             (compare->comparison_direction() == ComparisonDirection::kLe)) {
    induction_var = compare->mutable_operand(0);
    trip_count = compare->mutable_operand(1);
  } else {
    return absl::InvalidArgumentError("Unhandled comparison direction");
  }

  // Verify that the induction variable flows through directly inside the loop
  // condition.
  if (induction_var->user_count() > 1) {
    return absl::InvalidArgumentError(
        "Loop induction variable has multiple users");
  }
  if (induction_var->opcode() != HloOpcode::kGetTupleElement ||
      induction_var->operand(0) !=
          while_conditional->parameter_instruction(0)) {
    return absl::InvalidArgumentError(
        "Loop induction variable does not pass through unmodified through the "
        "condition body");
  }

  // Verify that the induction variable is being incremented exactly by 1 at the
  // loop body root tuple or aliased custom call root.
  bool found_induction_var = false;
  if (const HloInstruction* r = while_body->root_instruction();
      r->shape().IsTuple() &&
      r->operand_count() == ShapeUtil::TupleElementCount(r->shape())) {
    if (const int64_t i = induction_var->tuple_index();
        i < r->operand_count() &&
        (r->opcode() == HloOpcode::kTuple ||
         (r->opcode() == HloOpcode::kCustomCall &&
          absl::c_linear_search(
              r->output_operand_aliasing(),
              std::pair{ShapeIndex{i}, std::pair{i, ShapeIndex{}}})))) {
      found_induction_var = Match(
          r->operand(i),
          match::AddAnyOrder(
              match::GetTupleElement(match::Parameter(0)).WithTupleIndex(i),
              match::ConstantScalar(1)));
      if (!found_induction_var) {
        return absl::InvalidArgumentError(
            "Loop induction variable is not being incremented exactly by one "
            "(1)");
      }
    }
  }
  if (!found_induction_var) {
    return absl::InvalidArgumentError(
        "Could not match induction variable between loop body and condition");
  }

  // Verify that the trip count is:
  // a) A compile time constant.
  // b) A run-time constant.
  // c) A pure operation with operands that are either a) or b)
  if (trip_count->opcode() != HloOpcode::kConstant) {
    auto is_trip_count = [while_conditional](const HloInstruction* trip_count) {
      return trip_count->opcode() == HloOpcode::kGetTupleElement &&
             trip_count->operand(0) ==
                 while_conditional->parameter_instruction(0);
    };
    const HloInstruction* runtime_trip_count = nullptr;
    if (is_trip_count(trip_count)) {
      runtime_trip_count = trip_count;
    } else {
      if (trip_count->HasSideEffect()) {
        return absl::InvalidArgumentError(
            "Trip count passes through sideeffecting op");
      }
      for (HloInstruction* operand : trip_count->operands()) {
        if (operand->opcode() == HloOpcode::kConstant) {
          continue;
        } else if (is_trip_count(operand)) {
          // Check if we already found something that looks like the runtime
          // trip count.
          if (runtime_trip_count != nullptr) {
            return absl::InvalidArgumentError(
                "Could not identify trip count variable");
          }
          runtime_trip_count = operand;
        } else {
          return absl::InvalidArgumentError(
              "Trip count consists of non-constant variable");
        }
      }
    }
    // Verify that the runtime trip count stays constant through the while
    // body.
    auto invariant_gtes = GetInvariantGTEsForWhileBody(*while_body);
    if (!absl::c_any_of(invariant_gtes,
                        [runtime_trip_count](HloInstruction* invariant_gte) {
                          return invariant_gte->tuple_index() ==
                                 runtime_trip_count->tuple_index();
                        })) {
      return absl::InvalidArgumentError(
          "Trip count is not constant throughout the while loop");
    }
  }

  // Decrementing the induction var is equivalent to incrementing the
  // trip count.
  HloInstruction* trip_count_increment = while_conditional->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0(
          induction_var->shape().element_type(), -increment)));
  HloInstruction* decremented_induction_var = while_conditional->AddInstruction(
      HloInstruction::CreateBinary(induction_var->shape(), HloOpcode::kAdd,
                                   induction_var, trip_count_increment));
  return induction_var->ReplaceAllUsesWith(decremented_induction_var);
}

void AppendToWhileLoopOriginalValue(
    HloInstruction* while_instr,
    const HloInstruction::InstructionVector& new_while_input_tuple_elements) {
  absl::flat_hash_set<HloInstruction*> updated_instrs;
  auto append_to_original_value = [&](HloInstruction* instr,
                                      int64_t next_index) {
    if (instr == nullptr || !updated_instrs.insert(instr).second) {
      return;
    }
    std::shared_ptr<OriginalValue> old_original_value = instr->original_value();

    // Returns if neither the instruction nor any of its new tuple elements have
    // an original value.
    if (old_original_value == nullptr) {
      bool has_original_value = false;
      std::for_each(new_while_input_tuple_elements.begin(),
                    new_while_input_tuple_elements.end(),
                    [&has_original_value](const HloInstruction* instr) {
                      has_original_value |=
                          (instr != nullptr &&
                           instr->original_value() != nullptr &&
                           !instr->original_value()->IsEmpty());
                    });
      if (!has_original_value) {
        return;
      }
    }

    std::optional<std::string> call_hierarchy;
    if (old_original_value != nullptr) {
      call_hierarchy = old_original_value->call_hierarchy();
    } else if (instr->opcode() == HloOpcode::kWhile) {
      call_hierarchy = absl::StrCat(instr->name(), "#$");
    }

    std::shared_ptr<OriginalValue> new_original_value =
        std::make_shared<OriginalValue>(instr->shape(),
                                        std::move(call_hierarchy));
    if (old_original_value != nullptr) {
      if (!old_original_value->IsTuple()) {
        CHECK_EQ(next_index, 1)
            << "Expected next_index == 1 when converting non-tuple while loop "
               "to tuple: "
            << instr->ToString();
        CHECK_OK(new_original_value->mutable_tree()->CopyCompatibleSubtreeFrom(
            old_original_value->tree(), {}, {0}))
            << "Incompatible OriginalValue subtree when converting non-tuple "
               "while loop to tuple: "
            << instr->ToString();
      } else {
        int64_t old_tuple_size = old_original_value->tree().num_children();
        CHECK(old_tuple_size == next_index ||
              old_tuple_size == instr->shape().tuple_shapes().size())
            << "Unexpected old OriginalValue tuple size " << old_tuple_size
            << " vs next_index " << next_index << " and widened tuple size "
            << instr->shape().tuple_shapes().size()
            << " for instruction: " << instr->ToString();
        for (int64_t i = 0; i < old_tuple_size; ++i) {
          CHECK_OK(
              new_original_value->mutable_tree()->CopyCompatibleSubtreeFrom(
                  old_original_value->tree(), {i}, {i}))
              << "Incompatible OriginalValue subtree at index " << i << ": "
              << instr->ToString();
        }
      }
    }

    for (int64_t i = 0; i < new_while_input_tuple_elements.size(); ++i) {
      if (new_while_input_tuple_elements[i] != nullptr &&
          new_while_input_tuple_elements[i]->original_value() != nullptr) {
        CHECK_OK(new_original_value->mutable_tree()->CopyCompatibleSubtreeFrom(
            new_while_input_tuple_elements[i]->original_value()->tree(), {},
            {next_index + i}))
            << "Incompatible OriginalValue subtree for appended while input "
               "element "
            << i << ": " << new_while_input_tuple_elements[i]->ToString();
      }
    }
    CHECK(new_original_value->IsCompatibleWith(instr->shape()))
        << "OriginalValue is incompatible with instruction shape: "
        << instr->ToString();
    instr->set_original_value(new_original_value);
  };

  if (while_instr->opcode() != HloOpcode::kWhile) {
    return;
  }
  const Shape& while_shape = while_instr->shape();
  if (!while_shape.IsTuple()) {
    return;
  }
  // Calculates the start index for the new tuple elements in the new original
  // value.
  int64_t next_index =
      while_shape.tuple_shapes().size() - new_while_input_tuple_elements.size();
  append_to_original_value(while_instr->while_init(), next_index);
  append_to_original_value(while_instr, next_index);
  HloInstruction* body_root = while_instr->while_body()->root_instruction();
  if (body_root->shape().IsTuple() &&
      body_root->shape().tuple_shapes().size() ==
          while_shape.tuple_shapes().size()) {
    append_to_original_value(body_root, next_index);
  }
  if (while_instr->while_body()->num_parameters() == 1) {
    append_to_original_value(
        while_instr->while_body()->parameter_instruction(0), next_index);
  }
  if (while_instr->while_condition()->num_parameters() == 1) {
    append_to_original_value(
        while_instr->while_condition()->parameter_instruction(0), next_index);
  }
}

bool WhileUtil::IsUpdatedBufferWriteOnly(const HloInstruction* instr) {
  const HloComputation* computation = instr->parent();
  if (instr == computation->root_instruction()) {
    return true;
  }
  if (instr->user_count() == 0) {
    return false;
  }
  for (const HloInstruction* user : instr->users()) {
    if (user == computation->root_instruction()) {
      continue;
    }
    // If it feeds another DUS as the base buffer, recursively check that DUS.
    if (user->opcode() == HloOpcode::kDynamicUpdateSlice &&
        user->operand(0) == instr) {
      if (!IsUpdatedBufferWriteOnly(user)) {
        return false;
      }
    } else {
      // Any other user (e.g., a read, or being the update payload of a DUS) is
      // unsafe.
      return false;
    }
  }
  return true;
}

/* static */
absl::flat_hash_set<const HloComputation*>
WhileUtil::GetCopyDisabledWhileLoopComputations(const HloModule* module) {
  absl::flat_hash_set<const HloComputation*> disabled_comps;
  std::vector<const HloComputation*> worklist;
  for (const HloComputation* comp : module->computations()) {
    for (const HloInstruction* instr : comp->instructions()) {
      if (instr->opcode() == HloOpcode::kWhile &&
          frontend::HasDisableWhileLoopCopiesAttr(instr)) {
        worklist.push_back(instr->while_body());
        worklist.push_back(instr->while_condition());
      }
    }
  }
  while (!worklist.empty()) {
    const HloComputation* curr = worklist.back();
    worklist.pop_back();
    if (curr != nullptr && disabled_comps.insert(curr).second) {
      for (const HloInstruction* instr : curr->instructions()) {
        for (const HloComputation* called : instr->called_computations()) {
          worklist.push_back(called);
        }
      }
    }
  }
  return disabled_comps;
}
}  // namespace xla
