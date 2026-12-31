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

#include "xla/hlo/transforms/simplifiers/hlo_cse.h"

#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/hlo_pjrt_test_base.h"
#include "xla/tests/literal_test_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

namespace op = xla::testing::opcode_matchers;
namespace m = xla::match;

using ::testing::ElementsAre;
using ::testing::IsEmpty;

class HloCseTest : public HloTestBase {
 protected:
  HloCseTest() = default;
};

TEST_F(HloCseTest, CombineTwoConstants) {
  // Test that two identical constants are commoned.
  auto builder = HloComputation::Builder(TestName());
  auto constant1 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(42.0f)));
  auto constant2 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(42.0f)));
  builder.AddInstruction(HloInstruction::CreateBinary(
      constant1->shape(), HloOpcode::kAdd, constant1, constant2));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_EQ(3, computation->instruction_count());

  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_TRUE(cse.Run(module.get()).value());

  EXPECT_EQ(2, computation->instruction_count());
  HloInstruction* constant = *computation->instructions().begin();
  EXPECT_EQ(42.0f, constant->literal().Get<float>({}));

  ASSERT_OK_AND_ASSIGN(Literal result, Execute(module->Clone(), {}));
  auto expected = LiteralUtil::CreateR0<float>(84.0);
  EXPECT_TRUE(LiteralTestUtil::Near(expected, result, ErrorSpec(1e-4)));
}

TEST_F(HloCseTest, CombineTwoConstantsDifferentLayouts) {
  // Test that two identical constants with different layouts are *not*
  // combined.
  auto builder = HloComputation::Builder(TestName());
  auto constant1 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2WithLayout<float>(
          {{1.0, 2.0}, {3.0, 4.0}}, LayoutUtil::MakeLayout({0, 1}))));
  auto constant2 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2WithLayout<float>(
          {{1.0, 2.0}, {3.0, 4.0}}, LayoutUtil::MakeLayout({1, 0}))));
  auto add = builder.AddInstruction(HloInstruction::CreateBinary(
      constant1->shape(), HloOpcode::kAdd, constant1, constant2));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_EQ(3, computation->instruction_count());
  EXPECT_THAT(add, op::Add(constant1, constant2));

  HloCSE cse(/*is_layout_sensitive=*/true);
  EXPECT_FALSE(cse.Run(module.get()).value());

  EXPECT_EQ(3, computation->instruction_count());
  EXPECT_THAT(add, op::Add(constant1, constant2));

  ASSERT_OK_AND_ASSIGN(Literal result, Execute(module->Clone(), {}));
  auto expected = LiteralUtil::CreateR2<float>({{2.0, 4.0}, {6.0, 8.0}});
  EXPECT_TRUE(LiteralTestUtil::Near(expected, result, ErrorSpec(1e-4)));
}

TEST_F(HloCseTest, ConstantsSameValueDifferentType) {
  // Test that constants with the same value but different type are *not*
  // commoned.
  auto builder = HloComputation::Builder(TestName());
  std::vector<HloInstruction*> constants;
  constants.push_back(builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<uint32_t>(42))));
  constants.push_back(builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(42))));
  constants.push_back(builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<uint64_t>(42.0))));
  constants.push_back(builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int64_t>(42.0))));
  constants.push_back(builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<double>(42.0))));
  constants.push_back(builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(42.0f))));
  // Duplicate the float constant to verify something happens.
  constants.push_back(builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(42.0f))));

  const Shape shape_r0 = ShapeUtil::MakeShape(F32, {});
  for (int64_t i = 0; i < constants.size(); ++i) {
    constants[i] = builder.AddInstruction(
        HloInstruction::CreateConvert(shape_r0, constants[i]));
  }
  HloInstruction* root = builder.AddInstruction(HloInstruction::CreateBinary(
      shape_r0, HloOpcode::kAdd, constants[0], constants[1]));
  for (int64_t i = 2; i < constants.size(); ++i) {
    root = builder.AddInstruction(HloInstruction::CreateBinary(
        shape_r0, HloOpcode::kAdd, root, constants[i]));
  }

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_EQ(20, computation->instruction_count());

  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_TRUE(cse.Run(module.get()).value());

  // CSE will remove both the second float(42.0f) and the corresponding
  // convert/cast.
  EXPECT_EQ(18, computation->instruction_count());
}

TEST_F(HloCseTest, NonscalarConstants) {
  // Test that identical nonscalar constants are merged.
  auto builder = HloComputation::Builder(TestName());
  auto common_constant1 = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}})));
  auto common_constant2 = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}})));
  // Create a constant which has the same shape but a different value.
  auto uncommon_constant =
      builder.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR2<float>({{2.0, 4.0}, {6.0, 8.0}})));

  // Tie the constants together with a tuple. This makes it easier to refer to
  // the constant instructions via their use.
  auto tuple = builder.AddInstruction(HloInstruction::CreateTuple(
      {common_constant1, common_constant2, uncommon_constant}));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_EQ(4, computation->instruction_count());
  EXPECT_THAT(tuple,
              op::Tuple(common_constant1, common_constant2, uncommon_constant));

  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_TRUE(cse.Run(module.get()).value());

  EXPECT_EQ(3, computation->instruction_count());
  auto first_operand = tuple->operand(0);
  EXPECT_THAT(first_operand,
              ::testing::AnyOf(common_constant1, common_constant2));
  EXPECT_THAT(tuple,
              op::Tuple(first_operand, first_operand, uncommon_constant));
}

TEST_F(HloCseTest, IdenticalInstructions) {
  // Test that three identical instructions are commoned.
  auto builder = HloComputation::Builder(TestName());
  auto constant = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(42.0)));
  auto exp1 = builder.AddInstruction(HloInstruction::CreateUnary(
      constant->shape(), HloOpcode::kExp, constant));
  auto exp2 = builder.AddInstruction(HloInstruction::CreateUnary(
      constant->shape(), HloOpcode::kExp, constant));
  auto exp3 = builder.AddInstruction(HloInstruction::CreateUnary(
      constant->shape(), HloOpcode::kExp, constant));
  auto tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({exp1, exp2, exp3}));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_EQ(5, computation->instruction_count());
  EXPECT_THAT(tuple, op::Tuple(exp1, exp2, exp3));

  HloCSE cse(/*is_layout_sensitive=*/true);
  EXPECT_TRUE(cse.Run(module.get()).value());

  EXPECT_EQ(3, computation->instruction_count());
  auto first_operand = tuple->operand(0);
  EXPECT_THAT(first_operand, ::testing::AnyOf(exp1, exp2, exp3));
  EXPECT_THAT(tuple, op::Tuple(first_operand, first_operand, first_operand));
}

TEST_F(HloCseTest, CseSafeZeroOperandAttrIsRespected) {
  const char* const hlo_string = R"(
    HloModule m
    ENTRY entry {
      c1 = u64[] custom-call(), custom_call_target="GetRngSeed", frontend_attributes={_xla_cse_safe_zero_operand="true"}
      c2 = u64[] custom-call(), custom_call_target="GetRngSeed", frontend_attributes={_xla_cse_safe_zero_operand="true"}
      ROOT root = (u64[], u64[]) tuple(c1, c2)
    })";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&cse, m.get()));
  EXPECT_TRUE(changed);
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0), root->operand(1));
}

TEST_F(HloCseTest, RemovedDuplicateIotaOperandIsNotReused) {
  // `iota_b` is removed when the operands of `add` are deduplicated, so
  // `iota_c` must not be replaced with it.
  const char* const hlo_string = R"(
    HloModule m
    ENTRY entry {
      iota_a = s32[8] iota(), iota_dimension=0
      iota_b = s32[8] iota(), iota_dimension=0, frontend_attributes={_xla_cse_safe_zero_operand="true"}
      add = s32[8] add(iota_a, iota_b)
      iota_c = s32[8] iota(), iota_dimension=0, frontend_attributes={_xla_cse_safe_zero_operand="true"}
      ROOT root = (s32[8], s32[8]) tuple(add, iota_c)
    })";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_THAT(cse.Run(m.get()), absl_testing::IsOkAndHolds(true));
  HloComputation* entry = m->entry_computation();
  EXPECT_EQ(entry->root_instruction()->operand(1)->parent(), entry);
}

TEST_F(HloCseTest, RemovedUnusedIotaOperandIsNotReused) {
  // `iota_b` is removed together with `neg_b` when `neg_b` is replaced with
  // `neg_a`, so `iota_c` must not be replaced with it.
  const char* const hlo_string = R"(
    HloModule m
    ENTRY entry {
      iota_a = s32[8] iota(), iota_dimension=0
      neg_a = s32[8] negate(iota_a)
      iota_b = s32[8] iota(), iota_dimension=0, frontend_attributes={_xla_cse_safe_zero_operand="true"}
      neg_b = s32[8] negate(iota_b)
      add = s32[8] add(neg_a, neg_b)
      iota_c = s32[8] iota(), iota_dimension=0, frontend_attributes={_xla_cse_safe_zero_operand="true"}
      ROOT root = (s32[8], s32[8]) tuple(add, iota_c)
    })";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_THAT(cse.Run(m.get()), absl_testing::IsOkAndHolds(true));
  HloComputation* entry = m->entry_computation();
  EXPECT_EQ(entry->root_instruction()->operand(1)->parent(), entry);
}

// Test two identical while loops with same inputs
TEST_F(HloCseTest, WhileLoopsIdenticalConditionsAndBodiesSameInput) {
  const char* const hlo_string = R"(
    HloModule WhileLoopsIdenticalConditionsAndBodiesSameInput

    %body (param: (f32[], f32[])) -> (f32[], f32[]) {
      %param = (f32[], f32[]) parameter(0)
      %gte0 = get-tuple-element(%param), index=0
      %gte1 = get-tuple-element(%param), index=1
      %add = add(%gte0, %gte1)
      ROOT %tuple = tuple(%gte0, %add)
    }

    %condition {
      %param.1 = (f32[], f32[]) parameter(0)
      ROOT %constant = pred[] constant(false)
    }

    %condition.1 {
      %param.2 = (f32[], f32[]) parameter(0)
      ROOT %constant.1 = pred[] constant(false)
    }

    ENTRY %WhileLoopsIdenticalConditionsAndBodiesSameInput {
      %c0 = f32[] constant(1)
      %c1 = f32[] constant(2)
      %t = tuple(c0, c1)
      %while = while(%t), condition=%condition, body=%body
      %while.1 = while(%t), condition=%condition.1, body=%body
      ROOT r = tuple(while, while.1)
    })";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  auto computation = m->entry_computation();

  EXPECT_EQ(6, computation->instruction_count());
  HloCSE cse(true);
  EXPECT_TRUE(cse.Run(m.get()).value());
  EXPECT_EQ(5, computation->instruction_count());
}

// Test two while loops with same conditions, same inputs, but different
// bodies
TEST_F(HloCseTest, WhileLoopsIdenticalConditionsSameInputAndDifferentBodies) {
  const char* const hlo_string = R"(
    HloModule WhileLoopsIdenticalConditionsSameInputAndDifferentBodies

    %body {
      %param = (f32[], f32[]) parameter(0)
      %get-tuple-element = get-tuple-element(%param), index=0
      %get-tuple-element.1 = get-tuple-element(%param), index=1
      %add = add(%get-tuple-element, %get-tuple-element.1)
      ROOT %tuple = tuple(%get-tuple-element, %add)
    }

    %body2 {
      %param.1 = (f32[], f32[]) parameter(0)
      %get-tuple-element.2 = get-tuple-element(%param.1), index=0
      %get-tuple-element.3 = get-tuple-element(%param.1), index=1
      %sub = subtract(%get-tuple-element.2, %get-tuple-element.3)
      ROOT %tuple.2 = tuple(%get-tuple-element.2, %sub)
    }

    %condition (param.2: (f32[], f32[])) -> pred[] {
      %param.2 = (f32[], f32[]) parameter(0)
      ROOT %constant = pred[] constant(false)
    }

    %condition.1 (param.3: (f32[], f32[])) -> pred[] {
      %param.3 = (f32[], f32[]) parameter(0)
      ROOT %constant.1 = pred[] constant(false)
    }

    ENTRY %WhileLoopsIdenticalConditionsSameInputAndDifferentBodies {
      %constant.2 = f32[] constant(1)
      %constant.3 = f32[] constant(2)
      %tuple.1 = tuple(f32[] %constant.2, f32[] %constant.3)
      %while = while(%tuple.1), condition=%condition, body=%body
      ROOT %while.1 = while(%tuple.1), condition=%condition.1, body=%body2
    })";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  auto computation = m->entry_computation();

  EXPECT_EQ(5, computation->instruction_count());
  HloCSE cse(true);
  EXPECT_FALSE(cse.Run(m.get()).value());
  EXPECT_EQ(5, computation->instruction_count());
}

// Test two while loops with identical bodies and same inputs, but different
// conditions
TEST_F(HloCseTest, WhileLoopsIdenticalBodiesAndInputDifferentConditions) {
  const char* const hlo_string = R"(
    HloModule WhileLoopsIdenticalBodiesAndInputDifferentConditions

    %body {
      %param = (f32[], f32[]) parameter(0)
      %get-tuple-element = get-tuple-element(%param), index=0
      %get-tuple-element.1 = get-tuple-element((f32[], f32[]) %param), index=1
      %add = add(%get-tuple-element, %get-tuple-element.1)
      ROOT %tuple = tuple(%get-tuple-element, %add)
    }

    %condition {
      %param.1 = (f32[], f32[]) parameter(0)
      ROOT %constant = pred[] constant(false)
    }

    %condition.1 {
      %param.2 = (f32[], f32[]) parameter(0)
      ROOT %constant.1 = pred[] constant(true)
    }

    ENTRY %WhileLoopsIdenticalBodiesAndInputDifferentConditions {
      %constant.2 = f32[] constant(1)
      %constant.3 = f32[] constant(2)
      %tuple.1 = tuple(%constant.2, %constant.3)
      %while = while(%tuple.1), condition=%condition, body=%body
      ROOT %while.1 = while(%tuple.1), condition=%condition.1, body=%body
    })";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  auto computation = m->entry_computation();

  EXPECT_EQ(5, computation->instruction_count());
  HloCSE cse(true);
  EXPECT_FALSE(cse.Run(m.get()).value());
  EXPECT_EQ(5, computation->instruction_count());
}

TEST_F(HloCseTest, IdenticalInstructionsDifferentLayoutsSensitive) {
  // Test that two identical instructions with different layouts are *not*
  // commoned if the pass is layout sensitive.
  auto builder = HloComputation::Builder(TestName());
  auto constant = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}})));

  auto exp1 = builder.AddInstruction(HloInstruction::CreateUnary(
      constant->shape(), HloOpcode::kExp, constant));
  *exp1->mutable_shape()->mutable_layout() = LayoutUtil::MakeLayout({0, 1});

  auto exp2 = builder.AddInstruction(HloInstruction::CreateUnary(
      constant->shape(), HloOpcode::kExp, constant));
  *exp2->mutable_shape()->mutable_layout() = LayoutUtil::MakeLayout({1, 0});

  auto tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({exp1, exp2}));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_EQ(4, computation->instruction_count());
  EXPECT_THAT(tuple, op::Tuple(exp1, exp2));

  HloCSE cse(/*is_layout_sensitive=*/true);
  EXPECT_FALSE(cse.Run(module.get()).value());

  EXPECT_EQ(4, computation->instruction_count());
  EXPECT_THAT(tuple, op::Tuple(exp1, exp2));
}

TEST_F(HloCseTest, IdenticalInstructionsDifferentLayoutsInsensitive) {
  // Test that two identical instructions with different layouts are commoned if
  // the pass is layout insensitive.
  auto builder = HloComputation::Builder(TestName());
  auto constant = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}})));

  auto exp1 = builder.AddInstruction(HloInstruction::CreateUnary(
      constant->shape(), HloOpcode::kExp, constant));
  *exp1->mutable_shape()->mutable_layout() = LayoutUtil::MakeLayout({0, 1});

  auto exp2 = builder.AddInstruction(HloInstruction::CreateUnary(
      constant->shape(), HloOpcode::kExp, constant));
  *exp2->mutable_shape()->mutable_layout() = LayoutUtil::MakeLayout({1, 0});

  auto tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({exp1, exp2}));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_EQ(4, computation->instruction_count());
  EXPECT_THAT(tuple, op::Tuple(exp1, exp2));

  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_TRUE(cse.Run(module.get()).value());

  EXPECT_EQ(3, computation->instruction_count());
  auto first_operand = tuple->operand(0);
  EXPECT_THAT(first_operand, ::testing::AnyOf(exp1, exp2));
  EXPECT_THAT(tuple, op::Tuple(first_operand, first_operand));
}

TEST_F(HloCseTest, FusionInternalCSE) {
  // Test that we can CSE expressions that live within a fusion node
  // computation.
  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());

  const Shape shape_r0 = ShapeUtil::MakeShape(F32, {});
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, shape_r0, "p0"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, shape_r0, "p1"));
  auto add1 = builder.AddInstruction(
      HloInstruction::CreateBinary(shape_r0, HloOpcode::kAdd, param0, param1));
  auto add2 = builder.AddInstruction(
      HloInstruction::CreateBinary(shape_r0, HloOpcode::kAdd, param0, param1));
  auto mul = builder.AddInstruction(
      HloInstruction::CreateBinary(shape_r0, HloOpcode::kMultiply, add1, add2));

  auto computation = module->AddEntryComputation(builder.Build());
  auto fused_computation =
      computation
          ->CreateFusionInstruction({mul, add1, add2},
                                    HloInstruction::FusionKind::kLoop)
          ->fused_instructions_computation();

  EXPECT_EQ(5, fused_computation->instruction_count());
  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_TRUE(cse.Run(module.get()).value());
  EXPECT_EQ(4, fused_computation->instruction_count());

  auto root = fused_computation->root_instruction();
  EXPECT_THAT(root, op::Multiply(root->operand(0), root->operand(0)));
}

TEST_F(HloCseTest, IdenticalExpressions) {
  // Test that two identical expressions are commoned. Build the following
  // computation:
  //
  //   constant = 42.0
  //   negate1 = neg(constant)
  //   exp1 = exp(constant)
  //   add1 = add(negate1, exp1)
  //   negate2 = neg(constant)
  //   exp2 = exp(constant)
  //   add2 = add(negate2, exp2)
  //   tuple = tuple(add1, add2)
  //
  // The *1 instructions should be merged with the *2 instructions.
  auto builder = HloComputation::Builder(TestName());
  auto constant = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(42.0)));

  auto negate1 = builder.AddInstruction(HloInstruction::CreateUnary(
      constant->shape(), HloOpcode::kNegate, constant));
  auto exp1 = builder.AddInstruction(HloInstruction::CreateUnary(
      constant->shape(), HloOpcode::kExp, constant));
  auto add1 = builder.AddInstruction(HloInstruction::CreateBinary(
      constant->shape(), HloOpcode::kAdd, negate1, exp1));

  auto negate2 = builder.AddInstruction(HloInstruction::CreateUnary(
      constant->shape(), HloOpcode::kNegate, constant));
  auto exp2 = builder.AddInstruction(HloInstruction::CreateUnary(
      constant->shape(), HloOpcode::kExp, constant));
  auto add2 = builder.AddInstruction(HloInstruction::CreateBinary(
      constant->shape(), HloOpcode::kAdd, negate2, exp2));

  auto tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({add1, add2}));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  EXPECT_EQ(8, computation->instruction_count());
  EXPECT_THAT(tuple, op::Tuple(op::Add(negate1, exp1), op::Add(negate2, exp2)));

  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_TRUE(cse.Run(module.get()).value());

  EXPECT_EQ(5, computation->instruction_count());
  auto operand = tuple->operand(0);
  EXPECT_THAT(tuple, op::Tuple(operand, operand));
  EXPECT_THAT(operand, op::Add(op::Negate(), op::Exp()));
}

TEST_F(HloCseTest, DoNotCombineRng) {
  // Test that two RNG ops are not commoned.
  auto builder = HloComputation::Builder(TestName());
  auto constant1 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
  auto constant2 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0f)));
  auto rng1 = builder.AddInstruction(HloInstruction::CreateRng(
      ShapeUtil::MakeShape(F32, {}), RandomDistribution::RNG_UNIFORM,
      {constant1, constant2}));
  auto rng2 = builder.AddInstruction(HloInstruction::CreateRng(
      ShapeUtil::MakeShape(F32, {}), RandomDistribution::RNG_UNIFORM,
      {constant1, constant2}));

  builder.AddInstruction(HloInstruction::CreateBinary(
      constant1->shape(), HloOpcode::kAdd, rng1, rng2));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());

  HloInstruction* root = computation->root_instruction();
  EXPECT_THAT(root, op::Add(rng1, rng2));

  uint32_t count_before = computation->instruction_count();

  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_FALSE(cse.Run(module.get()).value());

  uint32_t count_after = computation->instruction_count();
  EXPECT_EQ(count_before, count_after);
  root = computation->root_instruction();
  EXPECT_THAT(root, op::Add(rng1, rng2));
}

TEST_F(HloCseTest, DoNotCombineOpsWithDifferentShardings) {
  const char* const hlo_string = R"(
HloModule module

ENTRY %entry {
  constant.68 = s32[1]{0} constant({0})
  custom-call.82 = s32[1]{0} custom-call(constant.68), custom_call_target="Sharding", sharding={replicated}
  custom-call.1343 = s32[1]{0} custom-call(constant.68), custom_call_target="Sharding", sharding={manual}
  custom-call.1344 = s32[8]{0} custom-call(custom-call.1343), custom_call_target="SPMDShardToFullShape", sharding={devices=[8]0,1,2,3,4,5,6,7}
  ROOT tuple = (s32[1]{0}, s32[8]{0}) tuple(custom-call.82, custom-call.1344)
})";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_FALSE(cse.Run(m.get()).value());
}

TEST_F(HloCseTest, CombineOpsWithSameSdyShardingFrontendAttrs) {
  constexpr absl::string_view hlo_string = R"(
HloModule module, frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["model"=2, "data"=8]>}}

ENTRY %entry {
  constant.68 = s32[1]{0} constant({0})
  custom-call.82 = s32[1]{0} custom-call(constant.68), custom_call_target="Sharding", frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<@mesh, [{\"data\"}]>]>"}
  custom-call.1343 = s32[1]{0} custom-call(constant.68), custom_call_target="Sharding", frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<@mesh, [{\"data\"}]>]>"}
  ROOT tuple = (s32[1]{0}, s32[1]{0}) tuple(custom-call.82, custom-call.1343)
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_TRUE(cse.Run(module.get()).value());
}

TEST_F(HloCseTest, DoNotCombineOpsWithDifferentSdyShardingFrontendAttrs) {
  constexpr absl::string_view hlo_string = R"(
HloModule module, frontend_attributes={xla.sdy.meshes={mesh = #sdy.mesh<["model"=2, "data"=8]>}}

ENTRY %entry {
  constant.68 = s32[1]{0} constant({0})
  custom-call.82 = s32[1]{0} custom-call(constant.68), custom_call_target="Sharding", frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<@mesh, [{}]>]>"}
  custom-call.1343 = s32[1]{0} custom-call(constant.68), custom_call_target="Sharding", frontend_attributes={xla.sdy.sharding="#sdy.sharding_per_value<[<@mesh, [{\"data\"}]>]>"}
  ROOT tuple = (s32[1]{0}, s32[1]{0}) tuple(custom-call.82, custom-call.1343)
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_FALSE(cse.Run(module.get()).value());
}

TEST_F(HloCseTest, DoNotCombineCallsToImpureFunctions) {
  // Test that two calls to an impure function are not commoned. RNG
  // is the source of the impurity.

  auto module = CreateNewVerifiedModule();

  // rng_function is an impure function because it does RNG.
  HloComputation* rng_function = nullptr;
  {
    Shape scalar_shape = ShapeUtil::MakeShape(F32, {});
    auto builder = HloComputation::Builder(TestName() + "_rng_fun");
    auto constant1 = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0.0f)));
    auto constant2 = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0f)));
    auto rng = builder.AddInstruction(HloInstruction::CreateRng(
        scalar_shape, RandomDistribution::RNG_UNIFORM, {constant1, constant2}));
    auto param = builder.AddInstruction(HloInstruction::CreateParameter(
        0, ShapeUtil::MakeShape(F32, {}), "param"));
    builder.AddInstruction(HloInstruction::CreateBinary(
        scalar_shape, HloOpcode::kAdd, rng, param));
    rng_function = module->AddEmbeddedComputation(builder.Build());
  }

  // Computation calls rng_function twice with the same parameter.
  HloComputation* computation = nullptr;
  {
    auto builder = HloComputation::Builder(TestName());
    auto constant = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>({5.0f})));
    auto rng1 = builder.AddInstruction(
        HloInstruction::CreateMap(constant->shape(), {constant}, rng_function));
    auto rng2 = builder.AddInstruction(
        HloInstruction::CreateMap(constant->shape(), {constant}, rng_function));
    builder.AddInstruction(HloInstruction::CreateBinary(
        constant->shape(), HloOpcode::kAdd, rng1, rng2));
    computation = module->AddEntryComputation(builder.Build());
  }

  EXPECT_EQ(4, computation->instruction_count());
  HloInstruction* root = computation->root_instruction();
  EXPECT_THAT(root, op::Add(op::Map(), op::Map()));

  VLOG(3) << "before: " << module->ToString();

  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_FALSE(cse.Run(module.get()).value());

  VLOG(3) << "after: " << module->ToString();

  EXPECT_EQ(4, computation->instruction_count());
  root = computation->root_instruction();
  EXPECT_THAT(root, op::Add(op::Map(op::Constant()), op::Map(op::Constant())));
}

TEST_F(HloCseTest, CopyOpCSE) {
  // cp1 can be replaced with cp0
  const char* const kModuleStr = R"(
  HloModule m
  ENTRY main {
    c = f32[] constant(0)
    b = f32[4,4] broadcast(c), dimensions={}
    cp0 = f32[4,4] copy(b)
    cp1 = f32[4,4] copy(b)
    ROOT t = (f32[4,4], f32[4,4]) tuple(cp0, cp1)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  HloCSE cse(/*is_layout_sensitive=*/false);
  ASSERT_OK_AND_ASSIGN(bool result, RunHloPass(&cse, module.get()));
  EXPECT_TRUE(result);
  HloInstruction* cp0;
  HloInstruction* cp1;

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Copy(&cp0), m::Copy(&cp1))));
  // compare Op pointers to make sure it the same single copyOp
  EXPECT_TRUE(cp0 == cp1);
}

TEST_F(HloCseTest, DontCSE_NonSafelyRemovableOp) {
  // cp1 is not SafelyRemovable (has control-predecessors)
  // Skip CSE
  const char* const kModuleStr = R"(
  HloModule m
  ENTRY main {
    p0 = f32[4,4] parameter(0)
    p1 = f32[4,4] parameter(1)
    c = f32[] constant(0)
    b = f32[4,4] broadcast(c), dimensions={}
    cp0 = f32[4,4] copy(b), control-predecessors={p0}
    cp1 = f32[4,4] copy(b), control-predecessors={p1}
    ROOT t = (f32[4,4], f32[4,4]) tuple(cp0, cp1)
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kModuleStr));
  // ignore_control_dependencies = false by default
  HloCSE cse(/*is_layout_sensitive=*/false);
  ASSERT_OK_AND_ASSIGN(bool result, RunHloPass(&cse, module.get()));
  EXPECT_FALSE(result);
}

TEST_F(HloCseTest, CompareComputations) {
  const char* const hlo_string = R"(
    HloModule m

    add_computation {
      add_lhs = f32[] parameter(0)
      add_rhs = f32[] parameter(1)
      ROOT add_root = add(add_lhs, add_rhs)
    }

    add_computation2 {
      add_lhs2 = f32[] parameter(0)
      add_rhs2 = f32[] parameter(1)
      ROOT add_root2 = add(add_lhs2, add_rhs2)
    }

    ENTRY entry {
      p = f32[10]{0} parameter(0)
      c = f32[] constant(0)
      r1 = reduce(p, c), dimensions={0}, to_apply=add_computation
      r2 = reduce(p, c), dimensions={0}, to_apply=add_computation2
      ROOT f2 = tuple(r1, r2)
    })";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_TRUE(cse.Run(m.get()).value());
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0), root->operand(1));
}

TEST_F(HloCseTest, Iota) {
  const char* const hlo_string = R"(
    HloModule m

    ENTRY entry {
      i1 = s64[16,16] iota(), iota_dimension=0
      i2 = s64[16,16] iota(), iota_dimension=0
      i3 = s64[17,16] iota(), iota_dimension=0
      i4 = s64[16,16] iota(), iota_dimension=1
      ROOT root = (s64[16,16], s64[16,16], s64[17,16], s64[16,16]) tuple(i1, i2, i3, i4)
    })";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&cse, m.get()));
  EXPECT_TRUE(changed);
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0), root->operand(1));
  EXPECT_NE(root->operand(0), root->operand(2));
  EXPECT_NE(root->operand(0), root->operand(3));
}

TEST_F(HloCseTest, OptimizationBarrier) {
  const char* const hlo_string = R"(
    HloModule m

    ENTRY entry {
      %param.0 = f32[] parameter(0)
      %param.1 = f32[] parameter(1)
      %add.0 = f32[] add(%param.0, %param.1)
      %cse_tmp.0 = (f32[], f32[], f32[]) tuple(%param.0, %param.1, %add.0)
      %cse_tmp.1 = (f32[], f32[], f32[]) opt-barrier(%cse_tmp.0)

      %param.0.1 = f32[] get-tuple-element(%cse_tmp.1), index=0
      %param.1.1 = f32[] get-tuple-element(%cse_tmp.1), index=1
      %add.0.1 = f32[] get-tuple-element(%cse_tmp.1), index=2

      %add.1 = f32[] add(%param.0.1, %param.1.1)
      ROOT %add.2 = f32[] add(%add.1, %add.0.1)
    })";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&cse, m.get()));
  EXPECT_FALSE(changed);
}

TEST_F(HloCseTest, OnlyScalar) {
  const char* const hlo_string = R"(
    HloModule m

    ENTRY entry {
      %const1 = f32[] constant(1)
      %const2 = f32[] constant(1)
      %const3 = f32[2] constant({1,2})
      %const4 = f32[2] constant({1,2})
      %add.0 = f32[] add(%const1, %const2)
      %add.1 = f32[2] add(%const3, %const4)
      ROOT out = (f32[], f32[2]) tuple(%add.0, %add.1)
    })";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(
      /*is_layout_sensitive=*/false,
      /*ignore_control_dependencies=*/false,
      /*should_eliminate_computation=*/nullptr,
      /*should_eliminate_instruction=*/
      [](const HloInstruction* instruction) {
        return HloCSE::ShouldEliminateInstruction(instruction) &&
               ShapeUtil::IsScalar(instruction->shape());
      },
      /*should_combine_constant=*/
      [](const HloInstruction* instruction) {
        return ShapeUtil::IsScalar(instruction->shape());
      });
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&cse, m.get()));
  EXPECT_TRUE(changed);
  EXPECT_EQ(absl::c_count_if(m->entry_computation()->instructions(),
                             [](const HloInstruction* instruction) {
                               return instruction->IsConstant();
                             }),
            3);
}

class HloCseCustomCallTest
    : public HloCseTest,
      public ::testing::WithParamInterface<std::tuple<
          std::string /*op1*/, std::string /*op2*/, bool /*should_cse*/>> {};

TEST_P(HloCseCustomCallTest, DoIt) {
  std::string op1 = std::get<0>(GetParam());
  std::string op2 = std::get<1>(GetParam());
  bool should_cse = std::get<2>(GetParam());

  const char* const hlo_string_tmpl = R"(
    HloModule m
    ENTRY entry {
      p0 = f32[1,1,1] parameter(0)

      op0 = $0
      op1 = $0
      op2 = $1
      ROOT root = tuple(op0, op1, op2)
    }
  )";
  std::string hlo_string = absl::Substitute(hlo_string_tmpl, op1, op2);
  SCOPED_TRACE(absl::StrCat("Module before CSE:\n", hlo_string));

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&cse, m.get()));

  SCOPED_TRACE(absl::StrCat("Module after CSE:\n", m->ToString()));
  EXPECT_EQ(changed, true);  // we always CSE op0 and op1, which are identical.
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0), root->operand(1))
      << "Identical ops should be CSE'ed";
  if (should_cse) {
    EXPECT_EQ(root->operand(0), root->operand(2)) << "Ops should be CSE'ed";
  } else {
    EXPECT_NE(root->operand(0), root->operand(2)) << "Ops should not be CSE'ed";
  }
}

static std::vector<
    std::tuple<std::string /*op1*/, std::string /*op2*/, bool /*should_cse*/>>
CustomCallTests() {
  auto build = [](absl::string_view args1, absl::string_view args2) {
    absl::string_view prefix =
        "f32[] custom-call(p0), custom_call_target=\"foo\", ";
    return std::make_tuple(absl::StrCat(prefix, args1),
                           absl::StrCat(prefix, args2), false);
  };
  return {
      {
          // metadata shouldn't prevent CSE
          "f32[] custom-call(p0), custom_call_target=\"foo\"",
          "f32[] custom-call(p0), custom_call_target=\"foo\", "
          "metadata={op_name=\"bar\"}",
          true,
      },
      {
          "f32[] custom-call(p0), custom_call_target=\"foo\"",
          "f32[] custom-call(p0, p0), custom_call_target=\"foo\"",
          false,
      },
      {
          "f32[1] custom-call(p0), custom_call_target=\"foo\"",
          "f32[2] custom-call(p0), custom_call_target=\"foo\"",
          false,
      },
      {
          "f32[] custom-call(p0), custom_call_target=\"foo\"",
          "f32[] custom-call(p0), custom_call_target=\"bar\"",
          false,
      },

      build("window={size=1}", "window={size=2}"),
      build("dim_labels=b0f_0oi->b0f", "dim_labels=b0f_0oi->bf0"),
      build("backend_config=\"foo\"", "backend_config=\"bar\""),
      build("literal=s32[] 0", "literal=s32[] 1"),
      build("literal=s32[] 0", "literal=f32[] 0"),
      build("operand_precision={high,default}",
            "operand_precision={high, high}"),
      build("api_version=API_VERSION_STATUS_RETURNING",
            "api_version=API_VERSION_ORIGINAL"),
      build("feature_group_count=0", "feature_group_count=1"),
  };
}

INSTANTIATE_TEST_SUITE_P(HloCseCustomCallTestSuite, HloCseCustomCallTest,
                         ::testing::ValuesIn(CustomCallTests()));

TEST_F(HloCseTest, CustomCallCalledComputations) {
  const char* const hlo_string = R"(
    HloModule m

    comp {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT maximum = f32[] maximum(lhs, rhs)
    }

    ENTRY entry {
      p0 = f32[] parameter(0)

      op0 = f32[] custom-call(p0), custom_call_target="foo", called_computations={comp}
      op1 = f32[] custom-call(p0), custom_call_target="foo", called_computations={comp, comp}
      ROOT root = tuple(op0, op1)
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&cse, m.get()));

  SCOPED_TRACE(absl::StrCat("Module after CSE:\n", m->ToString()));
  EXPECT_EQ(changed, false);
}

TEST_F(HloCseTest, CustomCallSideEffects) {
  const char* const hlo_string = R"(
    HloModule m

    ENTRY entry {
      p0 = f32[] parameter(0)

      op0 = f32[] custom-call(p0), custom_call_target="foo", custom_call_has_side_effect=true
      op1 = f32[] custom-call(p0), custom_call_target="foo", custom_call_has_side_effect=true
      ROOT root = tuple(op0, op1)
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&cse, m.get()));

  SCOPED_TRACE(absl::StrCat("Module after CSE:\n", m->ToString()));
  EXPECT_EQ(changed, false);
}

TEST_F(HloCseTest, IgnoreControlDependencies) {
  const char* const hlo_string = R"(
    HloModule m

    %add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT x = f32[] add(p0, p1)
    }

    ENTRY entry {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)

      ar0 = f32[] all-reduce(p0), replica_groups={}, to_apply=%add
      ar1 = f32[] all-reduce(p1), replica_groups={}, to_apply=%add, control-predecessors={ar0}
      ar2 = f32[] all-reduce(p0), replica_groups={}, to_apply=%add, control-predecessors={ar1}
      ROOT root = tuple(ar0, ar1, ar2)
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false,
             /*ignore_control_dependencies=*/true);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&cse, m.get()));

  SCOPED_TRACE(absl::StrCat("Module after CSE:\n", m->ToString()));
  EXPECT_EQ(changed, true);
}

TEST_F(HloCseTest, MultiOutputFusion) {
  const char* const hlo_string = R"(
    HloModule m

    f {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      add.0 = f32[] add(p0, p1)
      add.1 = f32[] add(p0, p1)
      ROOT res = (f32[], f32[]) tuple(add.0, add.1)
    }

    ENTRY entry {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      fusion = (f32[], f32[]) fusion(p0, p1), kind=kLoop, calls=f
      gte0 = f32[] get-tuple-element(fusion), index=0
      gte1 = f32[] get-tuple-element(fusion), index=1
      ROOT res = (f32[], f32[]) tuple(gte0, gte1)
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&cse, m.get()));

  SCOPED_TRACE(absl::StrCat("Module after CSE:\n", m->ToString()));
  EXPECT_EQ(changed, true);
  HloInstruction* root = m->entry_computation()->root_instruction();
  HloInstruction* add0;
  HloInstruction* add1;
  HloInstruction* gte0;
  HloInstruction* gte1;
  ASSERT_THAT(root, GmockMatch(m::Tuple(m::GetTupleElement(&gte0),
                                        m::GetTupleElement(&gte1))));
  EXPECT_EQ(gte0, gte1);
  EXPECT_EQ(gte0->tuple_index(), 0);
  const HloInstruction* fusion = gte0->operand(0);
  ASSERT_THAT(
      fusion->fused_expression_root(),
      GmockMatch(m::Tuple(m::Add(&add0, m::Parameter(0), m::Parameter(1)),
                          m::Add(&add1, m::Parameter(0), m::Parameter(1)))));
  EXPECT_EQ(add0, add1);
}

TEST_F(HloCseTest, ResultAccuracyCseKey) {
  const char* const hlo_string = R"(
    HloModule m
    ENTRY main.6 {
  Arg_0.1 = f32[4]{0} parameter(0), metadata={op_name="x"}
  Arg_0.2 = f32[4]{0} parameter(1), metadata={op_name="x"}
  exponential.2 = f32[4]{0} exponential(Arg_0.1), result_accuracy={tolerance={atol=0.03125,rtol=0.03125,ulps=2}}
  exponential.3 = f32[4]{0} exponential(Arg_0.2), result_accuracy={tolerance={atol=0.03125,rtol=0.03125,ulps=2}}
  exponential.4 = f32[4]{0} exponential(Arg_0.1), result_accuracy={mode=highest}
  exponential.5 = f32[4]{0} exponential(Arg_0.1), result_accuracy={mode=highest}
  ROOT t = tuple(exponential.2, exponential.3, exponential.4, exponential.5)
}
)";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));
  HloCSE cse(/*is_layout_sensitive=*/false);
  // same result accuracy, so one of the exponentials should be dropped
  EXPECT_THAT(cse.Run(m.get()), absl_testing::IsOkAndHolds(true));
  HloInstruction* root = m->entry_computation()->root_instruction();
  ASSERT_EQ(root->operand_count(), 4);
  EXPECT_NE(root->operand(0), root->operand(1));
  EXPECT_NE(root->operand(1), root->operand(2));
  // after CSE, should be tuple(exponential.2, exponential.3, exponential.4,
  // exponential.4)
  EXPECT_EQ(root->operand(2), root->operand(3));
}

TEST_F(HloCseTest, FusionCseKey) {
  constexpr absl::string_view kHlo = R"(
    HloModule m

    fused_comp.0 {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      mul = f32[4] multiply(p0, p1)
      ROOT add = f32[4] add(p0, mul)
    }

    fused_comp.1 {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      mul = f32[4] multiply(p0, p1)
      ROOT add = f32[4] add(p0, mul)
    }

    fused_comp.2 {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      sub = f32[4] subtract(p0, p1)
      ROOT add = f32[4] add(p0, sub)
    }

    fused_comp.3 {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      mul = f32[4] multiply(p1, p1)
      ROOT add = f32[4] add(p0, mul)
    }

    ENTRY main {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      f0 = f32[4] fusion(p0, p1), kind=kLoop, calls=fused_comp.0
      f1 = f32[4] fusion(p0, p1), kind=kLoop, calls=fused_comp.1
      f2 = f32[4] fusion(p0, p1), kind=kLoop, calls=fused_comp.2
      f3 = f32[4] fusion(p0, p1), kind=kLoop, calls=fused_comp.3
      ROOT t = tuple(f0, f1, f2, f3)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> m,
                       ParseAndReturnVerifiedModule(kHlo));
  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_THAT(cse.Run(m.get()), absl_testing::IsOkAndHolds(true));
  const HloInstruction* root = m->entry_computation()->root_instruction();
  ASSERT_EQ(root->operand_count(), 4);
  EXPECT_EQ(root->operand(0), root->operand(1));
  EXPECT_NE(root->operand(0), root->operand(2));
  EXPECT_NE(root->operand(0), root->operand(3));
  EXPECT_NE(root->operand(2), root->operand(3));
}

TEST_F(HloCseTest, ScalarCustomCallNoOperands) {
  constexpr absl::string_view kHlo = R"(
HloModule main

ENTRY main {
  custom-call.0 = s32[] custom-call(), custom_call_target="custom_call"
  custom-call.1 = s32[] custom-call(), custom_call_target="custom_call"
  ROOT tuple.0 = tuple(custom-call.0, custom-call.1)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloCSE cse(
      /*is_layout_sensitive=*/false, /*ignore_control_dependencies=*/false,
      /*should_eliminate_computation=*/nullptr,
      /*should_eliminate_instruction=*/[](const HloInstruction* instruction) {
        // Ignore that doing this is generally unsafe.
        return instruction->IsCustomCall("custom_call");
      });
  EXPECT_THAT(cse.Run(module.get()), absl_testing::IsOkAndHolds(true));

  // Same custom call should used for each tuple element.
  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kTuple);
  ASSERT_EQ(root->operands().size(), 2);
  EXPECT_EQ(root->operands()[0]->opcode(), HloOpcode::kCustomCall);
  EXPECT_EQ(root->operands()[0]->unique_id(), root->operands()[1]->unique_id());
}

TEST_F(HloCseTest, RaggedAllToAllsWithSingleUseAllocateBuffers) {
  const char* const hlo_string = R"(
    HloModule m, replica_count=8

    ENTRY test {
      input = f32[2,4] parameter(0)
      offsets = s32[8] parameter(1)
      sizes = s32[8] parameter(2)
      buffer0 = f32[16,4] custom-call(), custom_call_target="AllocateBuffer"
      buffer1 = f32[16,4] custom-call(), custom_call_target="AllocateBuffer"
      ra2a0 = f32[16,4] ragged-all-to-all(input, buffer0, offsets, sizes, offsets, sizes), replica_groups={{0,1,2,3,4,5,6,7}}
      ra2a1 = f32[16,4] ragged-all-to-all(input, buffer1, offsets, sizes, offsets, sizes), replica_groups={{0,1,2,3,4,5,6,7}}
      ROOT t = tuple(ra2a0, ra2a1)
    })";
  ASSERT_OK_AND_ASSIGN(
      auto m, ParseAndReturnVerifiedModule(hlo_string, /*replica_count=*/8));
  EXPECT_THAT(HloCSE(/*is_layout_sensitive=*/false).Run(m.get()),
              absl_testing::IsOkAndHolds(true));
  const HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0), root->operand(1));
  // The unused AllocateBuffer is removed together with its user.
  EXPECT_EQ(m->entry_computation()->instruction_count(), 6);
}

TEST_F(HloCseTest, RaggedAllToAllsWithAllocateBuffersDifferentInputs) {
  const char* const hlo_string = R"(
    HloModule m, replica_count=8

    ENTRY test {
      input0 = f32[2,4] parameter(0)
      input1 = f32[2,4] parameter(1)
      offsets = s32[8] parameter(2)
      sizes = s32[8] parameter(3)
      buffer0 = f32[16,4] custom-call(), custom_call_target="AllocateBuffer"
      buffer1 = f32[16,4] custom-call(), custom_call_target="AllocateBuffer"
      ra2a0 = f32[16,4] ragged-all-to-all(input0, buffer0, offsets, sizes, offsets, sizes), replica_groups={{0,1,2,3,4,5,6,7}}
      ra2a1 = f32[16,4] ragged-all-to-all(input1, buffer1, offsets, sizes, offsets, sizes), replica_groups={{0,1,2,3,4,5,6,7}}
      ROOT t = tuple(ra2a0, ra2a1)
    })";
  ASSERT_OK_AND_ASSIGN(
      auto m, ParseAndReturnVerifiedModule(hlo_string, /*replica_count=*/8));
  EXPECT_THAT(HloCSE(/*is_layout_sensitive=*/false).Run(m.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(HloCseTest, RaggedAllToAllsWithMultiUseAllocateBuffer) {
  const char* const hlo_string = R"(
    HloModule m, replica_count=8

    ENTRY test {
      input = f32[2,4] parameter(0)
      offsets = s32[8] parameter(1)
      sizes = s32[8] parameter(2)
      buffer0 = f32[16,4] custom-call(), custom_call_target="AllocateBuffer"
      buffer1 = f32[16,4] custom-call(), custom_call_target="AllocateBuffer"
      ra2a0 = f32[16,4] ragged-all-to-all(input, buffer0, offsets, sizes, offsets, sizes), replica_groups={{0,1,2,3,4,5,6,7}}
      ra2a1 = f32[16,4] ragged-all-to-all(input, buffer1, offsets, sizes, offsets, sizes), replica_groups={{0,1,2,3,4,5,6,7}}
      ROOT t = tuple(ra2a0, ra2a1, buffer0)
    })";
  ASSERT_OK_AND_ASSIGN(
      auto m, ParseAndReturnVerifiedModule(hlo_string, /*replica_count=*/8));
  EXPECT_THAT(HloCSE(/*is_layout_sensitive=*/false).Run(m.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(HloCseTest, PadsOfAllocateBuffersAreNotCombined) {
  const char* const hlo_string = R"(
    HloModule m, replica_count=8

    ENTRY test {
      input = f32[2,4] parameter(0)
      offsets = s32[8] parameter(1)
      sizes = s32[8] parameter(2)
      zero = f32[] constant(0)
      buffer0 = f32[15,4] custom-call(), custom_call_target="AllocateBuffer"
      buffer1 = f32[15,4] custom-call(), custom_call_target="AllocateBuffer"
      pad0 = f32[16,4] pad(buffer0, zero), padding=0_1x0_0
      pad1 = f32[16,4] pad(buffer1, zero), padding=0_1x0_0
      ra2a0 = f32[16,4] ragged-all-to-all(input, pad0, offsets, sizes, offsets, sizes), replica_groups={{0,1,2,3,4,5,6,7}}
      ra2a1 = f32[16,4] ragged-all-to-all(input, pad1, offsets, sizes, offsets, sizes), replica_groups={{0,1,2,3,4,5,6,7}}
      ROOT t = tuple(ra2a0, ra2a1)
    })";
  ASSERT_OK_AND_ASSIGN(
      auto m, ParseAndReturnVerifiedModule(hlo_string, /*replica_count=*/8));
  EXPECT_THAT(HloCSE(/*is_layout_sensitive=*/false).Run(m.get()),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(HloCseTest, AfterAllWithSideEffectingOperandsIsRemoved) {
  constexpr absl::string_view kHlo = R"(
    HloModule m

    ENTRY test {
      tok0 = token[] after-all()
      infeed = (f32[4], token[]) infeed(tok0)
      infeed_tok = token[] get-tuple-element(infeed), index=1
      custom_tok = token[] custom-call(tok0), custom_call_target="side_effect", custom_call_has_side_effect=true
      aa0 = token[] after-all(infeed_tok, custom_tok)
      aa1 = token[] after-all(infeed_tok, custom_tok)
      ROOT t = (token[], token[]) tuple(aa0, aa1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> m,
                       ParseAndReturnVerifiedModule(kHlo));
  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_THAT(cse.Run(m.get()), ::absl_testing::IsOkAndHolds(true));
  const HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0), root->operand(1));
  EXPECT_EQ(m->entry_computation()->instruction_count(), 6);
  EXPECT_THAT(cse.Run(m.get()), ::absl_testing::IsOkAndHolds(false));
}

class HloCseCommutativeOpTest
    : public HloCseTest,
      public ::testing::WithParamInterface<std::string /*op*/> {};

TEST_P(HloCseCommutativeOpTest, DoIt) {
  std::string op = GetParam();
  const char* kModuleStr = R"(
    HloModule m

    ENTRY test {
      p0 = s32[10] parameter(0)
      p1 = s32[10] parameter(1)
      op1 = s32[10] $0(p0, p1)
      op2 = s32[10] $0(p1, p0)
      ROOT t = tuple(op1, op2)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        absl::Substitute(kModuleStr, op)));
  ASSERT_TRUE(HloCSE(/*is_layout_sensitive=*/false).Run(module.get()).value());
  SCOPED_TRACE(module->ToString());

  const HloInstruction* op0;
  const HloInstruction* op1;
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Tuple(m::Op(&op0), m::Op(&op1))));
  EXPECT_EQ(op0, op1);
}

INSTANTIATE_TEST_SUITE_P(AlgebraicSimplifierCanonicalizeCommutativeTestSuite,
                         HloCseCommutativeOpTest,
                         ::testing::Values("add", "multiply", "and", "or",
                                           "xor", "minimum", "maximum"));

TEST_F(HloCseTest, CompareOrderPreserved) {
  constexpr absl::string_view kHlo = R"(
    HloModule m

    ENTRY entry {
      a = f64[4] parameter(0)
      b = f64[4] parameter(1)

      partial = pred[4] compare(a, b), direction=GT
      weak = pred[4] compare(a, b), direction=GT, order=WEAK
      total_0 = pred[4] compare(a, b), direction=GT, order=TOTAL
      total_1 = pred[4] compare(a, b), direction=GT, order=TOTAL

      ROOT root = tuple(partial, weak, total_0, total_1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kHlo));
  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_THAT(cse.Run(m.get()), ::absl_testing::IsOkAndHolds(true));

  const HloInstruction* root = m->entry_computation()->root_instruction();
  ASSERT_EQ(root->operand_count(), 4);
  EXPECT_NE(root->operand(0), root->operand(1));
  EXPECT_NE(root->operand(0), root->operand(2));
  EXPECT_NE(root->operand(1), root->operand(2));
  EXPECT_EQ(root->operand(2), root->operand(3));
}

TEST_F(HloCseTest, DontCombineConstantsWithControlPredecessors) {
  constexpr absl::string_view kHlo = R"(
    HloModule m

    ENTRY entry {
      p0 = f32[] parameter(0)
      exp = f32[] exponential(p0)
      c0 = f32[] constant(2)
      c1 = f32[] constant(2), control-predecessors={exp}
      ROOT root = (f32[], f32[]) tuple(c0, c1)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_THAT(RunHloPass(&cse, module.get()),
              absl_testing::IsOkAndHolds(false));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* exp = FindInstruction(module.get(), "exp");
  EXPECT_NE(root->operand(0), root->operand(1));
  EXPECT_THAT(root->operand(1)->control_predecessors(), ElementsAre(exp));
}

TEST_F(HloCseTest, ConstantWithControlPredecessorNotUsedAsRepresentative) {
  constexpr absl::string_view kHlo = R"(
    HloModule m

    ENTRY entry {
      p0 = f32[] parameter(0)
      exp = f32[] exponential(p0)
      c0 = f32[] constant(2), control-predecessors={exp}
      c1 = f32[] constant(2)
      c2 = f32[] constant(2)
      ROOT root = (f32[], f32[], f32[]) tuple(c0, c1, c2)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_THAT(RunHloPass(&cse, module.get()), absl_testing::IsOkAndHolds(true));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* exp = FindInstruction(module.get(), "exp");
  EXPECT_NE(root->operand(0), root->operand(1));
  EXPECT_EQ(root->operand(1), root->operand(2));
  EXPECT_THAT(root->operand(0)->control_predecessors(), ElementsAre(exp));
  EXPECT_THAT(root->operand(1)->control_predecessors(), IsEmpty());
}

TEST_F(HloCseTest, DontCombineConstantsWithControlSuccessors) {
  constexpr absl::string_view kHlo = R"(
    HloModule m

    ENTRY entry {
      p0 = f32[] parameter(0)
      c0 = f32[] constant(2)
      c1 = f32[] constant(2)
      exp = f32[] exponential(p0), control-predecessors={c1}
      ROOT root = (f32[], f32[], f32[]) tuple(c0, c1, exp)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloCSE cse(/*is_layout_sensitive=*/false);
  EXPECT_THAT(RunHloPass(&cse, module.get()),
              absl_testing::IsOkAndHolds(false));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_NE(root->operand(0), root->operand(1));
  EXPECT_THAT(root->operand(2)->control_predecessors(),
              ElementsAre(root->operand(1)));
}

TEST_F(HloCseTest, CombineConstantsIgnoreControlDependencies) {
  constexpr absl::string_view kHlo = R"(
    HloModule m

    ENTRY entry {
      p0 = f32[] parameter(0)
      ctrl_pred = f32[] exponential(p0)
      c0 = f32[] constant(2)
      c1 = f32[] constant(2), control-predecessors={ctrl_pred}
      ctrl_succ = f32[] negate(p0), control-predecessors={c1}
      ROOT root = (f32[], f32[], f32[]) tuple(c0, c1, ctrl_succ)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  HloCSE cse(/*is_layout_sensitive=*/false,
             /*ignore_control_dependencies=*/true);
  EXPECT_THAT(RunHloPass(&cse, module.get()), absl_testing::IsOkAndHolds(true));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* ctrl_pred = FindInstruction(module.get(), "ctrl_pred");
  EXPECT_EQ(root->operand(0), root->operand(1));
  EXPECT_THAT(root->operand(2)->control_predecessors(), ElementsAre(ctrl_pred));
}

TEST_F(HloCseTest, CombineConstantsIgnoreControlDependenciesNoCycle) {
  // Insert `c_late` into the computation before `c_early` even though
  // `c_late` control-depends on `add(p0, c_early)`. Topological iteration must
  // keep `c_early` as the representative to avoid creating a cycle.
  auto builder = HloComputation::Builder(TestName());
  const Shape scalar_f32 = ShapeUtil::MakeShape(F32, {});
  HloInstruction* p0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_f32, "p0"));
  HloInstruction* c_late = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(2.0f)));
  HloInstruction* c_early = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(2.0f)));
  HloInstruction* add = builder.AddInstruction(
      HloInstruction::CreateBinary(scalar_f32, HloOpcode::kAdd, p0, c_early));
  builder.AddInstruction(HloInstruction::CreateTuple({c_late, add}));

  std::unique_ptr<VerifiedHloModule> module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());
  ASSERT_OK(add->AddControlDependencyTo(c_late));

  HloCSE cse(/*is_layout_sensitive=*/false,
             /*ignore_control_dependencies=*/true);
  EXPECT_THAT(RunHloPass(&cse, module.get()), absl_testing::IsOkAndHolds(true));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0), c_early);
  EXPECT_EQ(root->operand(1)->operand(1), c_early);
}

}  // namespace
}  // namespace xla
