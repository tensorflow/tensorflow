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

#include "xla/hlo/transforms/simplifiers/zero_sized_hlo_elimination.h"

#include <memory>

#include <gmock/gmock.h>
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"
#include "xla/layout_util.h"
#include "xla/literal_util.h"
#include "xla/service/spmd/shardy/constants.h"
#include "xla/service/spmd/shardy/utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::Each;
using ::testing::Eq;
using ::testing::Property;

class ZeroSizedHloEliminationTest : public HloHardwareIndependentTestBase {
 protected:
  ZeroSizedHloEliminationTest()
      : HloHardwareIndependentTestBase(),
        builder_("zero_sized_computation"),
        zero_sized_param_(
            builder_.AddInstruction(HloInstruction::CreateParameter(
                0, ShapeUtil::MakeShape(F32, {3, 0}), "zero sized param"))) {}

  absl::StatusOr<bool> RunZeroSizedElimination() {
    module_ = CreateNewVerifiedModule("zero_sized_elimination_test_module");
    module_->AddEntryComputation(builder_.Build());
    return ZeroSizedHloElimination{}.Run(module_.get());
  }

  HloComputation::Builder builder_;
  HloInstruction* zero_sized_param_;
  std::unique_ptr<HloModule> module_;
};

TEST_F(ZeroSizedHloEliminationTest, EliminatedZeroSizedOp) {
  builder_.AddInstruction(HloInstruction::CreateUnary(
      zero_sized_param_->shape(), HloOpcode::kTanh, zero_sized_param_));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunZeroSizedElimination());
  EXPECT_TRUE(changed);
  EXPECT_EQ(module_->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kConstant);
}

TEST_F(ZeroSizedHloEliminationTest, ReplacesParameterUsesWithConstant) {
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunZeroSizedElimination());
  EXPECT_TRUE(changed);
  const HloComputation* entry = module_->entry_computation();
  ASSERT_EQ(entry->num_parameters(), 1);
  EXPECT_EQ(entry->parameter_instruction(0)->user_count(), 0);
  EXPECT_EQ(entry->root_instruction()->opcode(), HloOpcode::kConstant)
      << module_->ToString();
}

TEST_F(ZeroSizedHloEliminationTest, DoesNotEliminateSideEffects) {
  HloInstruction* token =
      builder_.AddInstruction(HloInstruction::CreateToken());
  HloInstruction* send = builder_.AddInstruction(
      HloInstruction::CreateSend(zero_sized_param_, token, /*channel_id*/ 0,
                                 /*is_host_transfer=*/false));
  HloInstruction* send_done =
      builder_.AddInstruction(HloInstruction::CreateSendDone(
          send, send->channel_id(), /*is_host_transfer=*/false));
  ASSERT_TRUE(RunZeroSizedElimination().status().ok());
  EXPECT_EQ(send_done->operand(0), send);
}

TEST_F(ZeroSizedHloEliminationTest,
       EliminatedSdyLocalToGlobalCustomCallWithSideEffects) {
  auto* custom_call = Cast<HloCustomCallInstruction>(
      builder_.AddInstruction(HloInstruction::CreateCustomCall(
          zero_sized_param_->shape(), {zero_sized_param_},
          sdy::toStringView(sdy::kLocalToGlobalShapeCallTargetName))));
  custom_call->set_custom_call_has_side_effect(true);
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunZeroSizedElimination());
  EXPECT_TRUE(changed);
  EXPECT_EQ(module_->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kConstant);
}

TEST_F(ZeroSizedHloEliminationTest, DoesNotEliminateConstant) {
  builder_.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR1({})));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunZeroSizedElimination());
  EXPECT_FALSE(changed);
}

TEST_F(ZeroSizedHloEliminationTest, ZeroSizedInstructionWithoutLayoutFolded) {
  Shape op_shape = ShapeUtil::MakeShape(F32, {4, 0});
  op_shape.clear_layout();
  HloInstruction* param1 = builder_.AddInstruction(
      HloInstruction::CreateParameter(1, op_shape, "zero sized param 1"));
  HloInstruction* param2 = builder_.AddInstruction(
      HloInstruction::CreateParameter(2, op_shape, "zero sized param 2"));
  builder_.AddInstruction(
      HloInstruction::CreateBinary(op_shape, HloOpcode::kAdd, param1, param2));
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunZeroSizedElimination());
  EXPECT_TRUE(changed);
  const HloComputation* entry = module_->entry_computation();
  EXPECT_THAT(entry->parameter_instructions(),
              Each(Property(&HloInstruction::user_count, Eq(0))));
  EXPECT_EQ(entry->root_instruction()->opcode(), HloOpcode::kConstant);
}

TEST_F(ZeroSizedHloEliminationTest,
       PreservesParameterShardingOnReplacementConstant) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule sharded_zero_sized_param

ENTRY main {
  %zero_param = f32[0,4] parameter(0), sharding={mesh['x'=2], [{}, {'x'}]}
  %data_param = f32[2,4] parameter(1), sharding={mesh['x'=2], [{}, {'x'}]}
  ROOT %cat = f32[2,4] concatenate(%zero_param, %data_param), dimensions={0}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* zero_param = entry->parameter_instruction(0);
  ASSERT_TRUE(zero_param->has_sharding());
  const HloSharding expected_sharding = zero_param->sharding();

  EXPECT_THAT(ZeroSizedHloElimination().Run(module.get()), IsOkAndHolds(true));
  EXPECT_EQ(zero_param->user_count(), 0);
  ASSERT_TRUE(zero_param->has_sharding());
  EXPECT_EQ(zero_param->sharding(), expected_sharding);
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kConcatenate);
  const HloInstruction* replacement = root->operand(0);
  EXPECT_EQ(replacement->opcode(), HloOpcode::kConstant);
  ASSERT_TRUE(replacement->has_sharding());
  EXPECT_EQ(replacement->sharding(), expected_sharding);
}

TEST_F(ZeroSizedHloEliminationTest,
       PreservesManualParameterShardingOnReplacementConstant) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule manual_zero_sized_param

ENTRY main {
  %zero_param = f32[0,2] parameter(0), sharding={mesh['x'=2], manual}
  %data_param = f32[2,2] parameter(1), sharding={mesh['x'=2], manual}
  ROOT %cat = f32[2,2] concatenate(%zero_param, %data_param), dimensions={0}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* zero_param = entry->parameter_instruction(0);
  ASSERT_TRUE(zero_param->has_sharding());
  const HloSharding expected_sharding = zero_param->sharding();

  EXPECT_THAT(ZeroSizedHloElimination().Run(module.get()), IsOkAndHolds(true));
  EXPECT_EQ(zero_param->user_count(), 0);
  ASSERT_TRUE(zero_param->has_sharding());
  EXPECT_EQ(zero_param->sharding(), expected_sharding);
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kConcatenate);
  const HloInstruction* replacement = root->operand(0);
  EXPECT_EQ(replacement->opcode(), HloOpcode::kConstant);
  ASSERT_TRUE(replacement->has_sharding());
  EXPECT_EQ(replacement->sharding(), expected_sharding);
  EXPECT_TRUE(replacement->sharding().IsManual());
}

TEST_F(ZeroSizedHloEliminationTest, PreservesShardingOnEliminatedZeroSizedOp) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule sharded_zero_sized_op

ENTRY main {
  %zero_param = f32[0,4] parameter(0), sharding={mesh['x'=2], [{}, {'x'}]}
  ROOT %tanh = f32[0,4] tanh(%zero_param), sharding={mesh['x'=2], [{}, {}]}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloSharding expected_sharding =
      module->entry_computation()->root_instruction()->sharding();

  EXPECT_THAT(ZeroSizedHloElimination().Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kConstant);
  ASSERT_TRUE(root->has_sharding());
  EXPECT_EQ(root->sharding(), expected_sharding);
}

TEST_F(ZeroSizedHloEliminationTest,
       ReplacesLayoutlessParameterUsesWithConstant) {
  Shape zero_shape = ShapeUtil::MakeShape(F32, {0, 4});
  zero_shape.clear_layout();
  HloComputation::Builder builder("layoutless_param");
  HloInstruction* zero_param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, zero_shape, "zero_param"));
  HloInstruction* data_param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          1, ShapeUtil::MakeShape(F32, {2, 4}), "data_param"));
  builder.AddInstruction(HloInstruction::CreateConcatenate(
      ShapeUtil::MakeShape(F32, {2, 4}), {zero_param, data_param},
      /*dimension=*/0));
  std::unique_ptr<HloModule> module =
      CreateNewVerifiedModule("layoutless_param_module");
  module->AddEntryComputation(builder.Build());

  EXPECT_THAT(ZeroSizedHloElimination().Run(module.get()), IsOkAndHolds(true));
  const HloComputation* entry = module->entry_computation();
  EXPECT_EQ(entry->parameter_instruction(0)->user_count(), 0);
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kConcatenate);
  const HloInstruction* replacement = root->operand(0);
  EXPECT_EQ(replacement->opcode(), HloOpcode::kConstant);
  EXPECT_TRUE(LayoutUtil::HasLayout(replacement->shape()));
}

}  // namespace
}  // namespace xla
