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

#include "xla/backends/cpu/transforms/cpu_instruction_fusion.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/simplifiers/transpose_folding.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/tests/test_utils.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace op = xla::testing::opcode_matchers;

namespace xla::cpu {
namespace {

class InstructionFusionTest : public HloHardwareIndependentTestBase {
 protected:
  AliasInfo alias_info_;
};

std::unique_ptr<HloInstruction> MakeDot(const Shape& shape, HloInstruction* lhs,
                                        HloInstruction* rhs) {
  DotDimensionNumbers dot_dnums;
  dot_dnums.add_lhs_contracting_dimensions(lhs->shape().dimensions().size() -
                                           1);
  dot_dnums.add_rhs_contracting_dimensions(0);
  PrecisionConfig precision_config;
  precision_config.mutable_operand_precision()->Resize(
      2, PrecisionConfig::DEFAULT);
  return HloInstruction::CreateDot(shape, lhs, rhs, dot_dnums,
                                   precision_config);
}

TEST_F(InstructionFusionTest, DotOperationFusion_Basic_0) {
  HloComputation::Builder builder(TestName());
  HloInstruction* arg0 = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {1024, 256}), "arg0"));
  HloInstruction* arg1 = builder.AddInstruction(HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(F32, {256}), "arg1"));

  HloInstruction* exp0 = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {1024, 256}), HloOpcode::kExp, arg0));
  HloInstruction* dot = builder.AddInstruction(
      MakeDot(ShapeUtil::MakeShape(F32, {1024}), exp0, arg1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  EXPECT_EQ(dot, computation->root_instruction());
  EXPECT_TRUE(CpuInstructionFusion(&alias_info_).Run(module.get()).value());
  EXPECT_THAT(computation->root_instruction(), op::Fusion());
}

TEST_F(InstructionFusionTest, DotOperationFusion_Basic_1) {
  HloComputation::Builder builder(TestName());
  HloInstruction* arg0 = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {256}), "arg0"));
  HloInstruction* arg1 = builder.AddInstruction(HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(F32, {256, 1024}), "arg1"));

  HloInstruction* exp1 = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {256, 1024}), HloOpcode::kExp, arg1));
  HloInstruction* dot = builder.AddInstruction(
      MakeDot(ShapeUtil::MakeShape(F32, {1024}), arg0, exp1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  EXPECT_EQ(dot, computation->root_instruction());
  EXPECT_TRUE(CpuInstructionFusion(&alias_info_).Run(module.get()).value());
  EXPECT_THAT(computation->root_instruction(), op::Fusion());
}

TEST_F(InstructionFusionTest, DotOperationFusion_Bitcast) {
  HloComputation::Builder builder(TestName());
  HloInstruction* arg0 = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {2, 512, 2, 128}), "arg0"));
  HloInstruction* arg1 = builder.AddInstruction(HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(F32, {256}), "arg1"));

  HloInstruction* exp0 = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {2, 512, 2, 128}), HloOpcode::kExp, arg0));
  HloInstruction* bitcast0 = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {1024, 256}), HloOpcode::kBitcast, exp0));
  HloInstruction* dot = builder.AddInstruction(
      MakeDot(ShapeUtil::MakeShape(F32, {1024}), bitcast0, arg1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  EXPECT_EQ(dot, computation->root_instruction());
  EXPECT_TRUE(CpuInstructionFusion(&alias_info_).Run(module.get()).value());
  EXPECT_THAT(computation->root_instruction(), op::Fusion());
}

TEST_F(InstructionFusionTest, DotOperationFusion_Reshape) {
  HloComputation::Builder builder(TestName());
  HloInstruction* arg0 = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {2, 512, 2, 128}), "arg0"));
  HloInstruction* arg1 = builder.AddInstruction(HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(F32, {256}), "arg1"));

  HloInstruction* exp0 = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {2, 512, 2, 128}), HloOpcode::kExp, arg0));
  HloInstruction* reshape0 =
      builder.AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(F32, {1024, 256}), exp0));
  HloInstruction* dot = builder.AddInstruction(
      MakeDot(ShapeUtil::MakeShape(F32, {1024}), reshape0, arg1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  EXPECT_EQ(dot, computation->root_instruction());
  EXPECT_TRUE(CpuInstructionFusion(&alias_info_).Run(module.get()).value());
  EXPECT_THAT(computation->root_instruction(), op::Fusion());
}

TEST_F(InstructionFusionTest, DotOperationFusion_TooLarge) {
  HloComputation::Builder builder(TestName());
  HloInstruction* arg0 = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {32 * 1024}), "arg0"));
  HloInstruction* arg1 = builder.AddInstruction(HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(F32, {32 * 1024, 256}), "arg1"));

  HloInstruction* exp1 = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {32 * 1024, 256}), HloOpcode::kExp, arg1));
  HloInstruction* dot = builder.AddInstruction(
      MakeDot(ShapeUtil::MakeShape(F32, {256}), arg0, exp1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  EXPECT_EQ(dot, computation->root_instruction());
  EXPECT_FALSE(CpuInstructionFusion(&alias_info_).Run(module.get()).value());
  EXPECT_EQ(dot, computation->root_instruction());
}

TEST_F(InstructionFusionTest, DotOperationFusion_ElementReuse) {
  HloComputation::Builder builder(TestName());
  HloInstruction* arg0 = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(F32, {2, 256}), "arg0"));
  HloInstruction* arg1 = builder.AddInstruction(HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(F32, {256, 1024}), "arg1"));

  HloInstruction* exp1 = builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {256, 1024}), HloOpcode::kExp, arg1));
  HloInstruction* dot = builder.AddInstruction(
      MakeDot(ShapeUtil::MakeShape(F32, {2, 1024}), arg0, exp1));

  auto module = CreateNewVerifiedModule();
  auto computation = module->AddEntryComputation(builder.Build());
  EXPECT_EQ(dot, computation->root_instruction());
  EXPECT_FALSE(CpuInstructionFusion(&alias_info_).Run(module.get()).value());
  EXPECT_EQ(dot, computation->root_instruction());
}

TEST_F(InstructionFusionTest, DotOperationFusion_TransposeFusion_RHS) {
  std::string hlo_string = R"(
HloModule DotOperationFusion_TransposeFusion

ENTRY DotOperationFusion_TransposeFusion {
  arg0 = f32[1,256] parameter(0)
  arg1 = f32[1024,256] parameter(1)
  exponential = f32[1024,256] exponential(arg1)
  transpose = f32[256,1024] transpose(exponential), dimensions={1,0}
  ROOT dot = f32[1,1024] dot(arg0, transpose), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* computation = module->entry_computation();

  ASSERT_OK_AND_ASSIGN(bool changed, TransposeFolding().Run(module.get()));
  ASSERT_TRUE(changed);
  ASSERT_THAT(computation->root_instruction(),
              op::Dot(op::Parameter(0), op::Exp(op::Parameter(1)),
                      /*lhs_contracting_dim=*/1, /*rhs_contracting_dim=*/1));
}

TEST_F(InstructionFusionTest, DotOperationFusion_TransposeFusion_LHS) {
  std::string hlo_string = R"(
HloModule DotOperationFusion_TransposeFusion

ENTRY DotOperationFusion_TransposeFusion {
  arg0 = f32[256,1] parameter(0)
  arg1 = f32[256,1024] parameter(1)
  transpose = f32[1,256] transpose(arg0), dimensions={1,0}
  exponential = f32[256,1024] exponential(arg1)
  ROOT dot = f32[1,1024] dot(transpose, exponential), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* computation = module->entry_computation();

  ASSERT_OK_AND_ASSIGN(bool changed, TransposeFolding().Run(module.get()));
  ASSERT_TRUE(changed);
  ASSERT_THAT(computation->root_instruction(),
              op::Dot(op::Parameter(0), op::Exp(op::Parameter(1)),
                      /*lhs_contracting_dim=*/0, /*rhs_contracting_dim=*/0));
}

TEST_F(InstructionFusionTest,
       DotOperationFusion_TransposeFusion_LHS_NonDefault) {
  std::string hlo_string = R"(
HloModule DotOperationFusion_TransposeFusion

ENTRY DotOperationFusion_TransposeFusion {
  arg0 = f32[1,256] parameter(0)
  arg1 = f32[256,1024] parameter(1)
  transpose = f32[256,1] transpose(arg0), dimensions={1,0}
  exponential = f32[256,1024] exponential(arg1)
  ROOT dot = f32[1,1024] dot(transpose, exponential), lhs_contracting_dims={0}, rhs_contracting_dims={0}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* computation = module->entry_computation();

  ASSERT_OK_AND_ASSIGN(bool changed, TransposeFolding().Run(module.get()));
  ASSERT_TRUE(changed);
  ASSERT_THAT(computation->root_instruction(),
              op::Dot(op::Parameter(0), op::Exp(op::Parameter(1)),
                      /*lhs_contracting_dim=*/1, /*rhs_contracting_dim=*/0));
}

class OpcodeFusionTest : public InstructionFusionTest {
 protected:
  bool RunFusion(HloModule* module) {
    absl::StatusOr<bool> did_fusion =
        CpuInstructionFusion(&alias_info_).Run(module);
    EXPECT_TRUE(did_fusion.ok());
    if (!did_fusion.ok()) {
      return false;
    }
    return *did_fusion;
  }

  // Runs CPU instruction fusion on the given module, and tests that the result
  // contains a fused op at the root with exactly the given multiset of opcodes.
  void RunFusionAndCheckOpcodesWereFused(
      HloModule* module, const std::multiset<HloOpcode>& expected_opcodes,
      HloInstruction::FusionKind fusion_kind =
          HloInstruction::FusionKind::kLoop) {
    auto computation = module->entry_computation();
    auto did_fusion = RunFusion(module);
    EXPECT_TRUE(did_fusion);

    HloInstruction* root = computation->root_instruction();
    ASSERT_THAT(root, op::Fusion());
    EXPECT_EQ(root->fusion_kind(), fusion_kind);

    std::vector<HloOpcode> fused_opcodes(root->fused_instruction_count());
    absl::c_transform(root->fused_instructions(), fused_opcodes.begin(),
                      [](const HloInstruction* hlo) { return hlo->opcode(); });

    EXPECT_EQ(
        std::multiset<HloOpcode>(fused_opcodes.begin(), fused_opcodes.end()),
        expected_opcodes);
  }

  HloComputation* CreateAdderToOne(HloModule* module) {
    HloComputation::Builder builder(TestName());
    HloInstruction* arg0 =
        builder.AddInstruction(HloInstruction::CreateParameter(
            0, ShapeUtil::MakeShape(F32, {}), "arg0"));
    HloInstruction* one = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
    builder.AddInstruction(HloInstruction::CreateBinary(
        ShapeUtil::MakeShape(F32, {}), HloOpcode::kAdd, arg0, one));
    return module->AddEmbeddedComputation(builder.Build());
  }

  HloComputation* CreateMax(HloModule* module) {
    HloComputation::Builder builder(TestName());
    HloInstruction* arg0 =
        builder.AddInstruction(HloInstruction::CreateParameter(
            0, ShapeUtil::MakeShape(F32, {}), "arg0"));
    HloInstruction* arg1 =
        builder.AddInstruction(HloInstruction::CreateParameter(
            1, ShapeUtil::MakeShape(F32, {}), "arg1"));
    builder.AddInstruction(HloInstruction::CreateBinary(
        ShapeUtil::MakeShape(F32, {}), HloOpcode::kMaximum, arg0, arg1));
    return module->AddEmbeddedComputation(builder.Build());
  }
};

TEST_F(OpcodeFusionTest, Exponential_Reshape_Negate) {
  HloComputation::Builder builder(TestName());
  Shape param_shape = ShapeUtil::MakeShape(F32, {1, 4});
  Shape result_shape = ShapeUtil::MakeShape(F32, {4});
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, param_shape, "param"));
  HloInstruction* exp1 = builder.AddInstruction(
      HloInstruction::CreateUnary(param_shape, HloOpcode::kExp, param0));
  HloInstruction* reshape2 =
      builder.AddInstruction(HloInstruction::CreateReshape(result_shape, exp1));
  builder.AddInstruction(
      HloInstruction::CreateUnary(result_shape, HloOpcode::kNegate, reshape2));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  RunFusionAndCheckOpcodesWereFused(
      module.get(), {HloOpcode::kNegate, HloOpcode::kReshape, HloOpcode::kExp,
                     HloOpcode::kParameter});
}

TEST_F(OpcodeFusionTest, Broadcast_Reshape_DynamicSlice_Tanh) {
  HloComputation::Builder builder(TestName());
  Shape param_shape = ShapeUtil::MakeShape(F32, {8});
  Shape starts_shape = ShapeUtil::MakeShape(S32, {});
  Shape broadcast_shape = ShapeUtil::MakeShape(F32, {1, 8, 8});
  Shape reshape_shape = ShapeUtil::MakeShape(F32, {8, 8});
  Shape dynamic_slice_shape = ShapeUtil::MakeShape(F32, {4, 4});
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, param_shape, "param"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, starts_shape, "starts"));
  HloInstruction* param2 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, starts_shape, "starts"));
  HloInstruction* broadcast2 = builder.AddInstruction(
      HloInstruction::CreateBroadcast(broadcast_shape, param0, {1}));
  HloInstruction* reshape3 = builder.AddInstruction(
      HloInstruction::CreateReshape(reshape_shape, broadcast2));
  HloInstruction* dynamic_slice4 =
      builder.AddInstruction(HloInstruction::CreateDynamicSlice(
          dynamic_slice_shape, reshape3, {param1, param2}, {4, 4}));
  builder.AddInstruction(HloInstruction::CreateUnary(
      dynamic_slice_shape, HloOpcode::kTanh, dynamic_slice4));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  RunFusionAndCheckOpcodesWereFused(
      module.get(),
      {HloOpcode::kTanh, HloOpcode::kDynamicSlice, HloOpcode::kReshape,
       HloOpcode::kBroadcast, HloOpcode::kParameter, HloOpcode::kParameter,
       HloOpcode::kParameter});
}

TEST_F(OpcodeFusionTest, Broadcast_Negate) {
  HloComputation::Builder builder(TestName());
  Shape param_shape = ShapeUtil::MakeShape(F32, {8});
  Shape result_shape = ShapeUtil::MakeShape(F32, {8, 8});
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, param_shape, "param"));
  HloInstruction* broadcast1 = builder.AddInstruction(
      HloInstruction::CreateBroadcast(result_shape, param0, {1}));
  builder.AddInstruction(HloInstruction::CreateUnary(
      result_shape, HloOpcode::kNegate, broadcast1));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  RunFusionAndCheckOpcodesWereFused(
      module.get(),
      {HloOpcode::kNegate, HloOpcode::kBroadcast, HloOpcode::kParameter});
}

struct TrigonometricFusionCase {
  absl::string_view name;
  absl::string_view hlo_template;
  std::vector<std::multiset<HloOpcode>> consumer_opcodes;
  bool expect_trig_fused;
};

class TrigonometricOpcodeFusionTest
    : public OpcodeFusionTest,
      public ::testing::WithParamInterface<
          std::tuple<HloOpcode, TrigonometricFusionCase>> {};

TEST_P(TrigonometricOpcodeFusionTest, FusionDecision) {
  const auto& [opcode, test_case] = GetParam();
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(absl::Substitute(
                           test_case.hlo_template, HloOpcodeString(opcode))));

  ASSERT_TRUE(RunFusion(module.get()));
  HloInstruction* root = module->entry_computation()->root_instruction();
  std::vector<const HloInstruction*> fusions;
  if (root->opcode() == HloOpcode::kTuple) {
    fusions.assign(root->operands().begin(), root->operands().end());
  } else {
    fusions.push_back(root);
  }

  ASSERT_EQ(fusions.size(), test_case.consumer_opcodes.size());
  for (int i = 0; i < static_cast<int>(fusions.size()); ++i) {
    ASSERT_THAT(fusions[i], op::Fusion());
    EXPECT_EQ(fusions[i]->fusion_kind(), HloInstruction::FusionKind::kLoop);
    std::multiset<HloOpcode> expected = test_case.consumer_opcodes[i];
    if (test_case.expect_trig_fused) {
      expected.insert(opcode);
    }
    std::multiset<HloOpcode> actual;
    for (const HloInstruction* hlo : fusions[i]->fused_instructions()) {
      actual.insert(hlo->opcode());
    }
    EXPECT_EQ(actual, expected);
  }
  EXPECT_EQ(absl::c_any_of(module->entry_computation()->instructions(),
                           [&](const HloInstruction* hlo) {
                             return hlo->opcode() == opcode;
                           }),
            !test_case.expect_trig_fused);
}

INSTANTIATE_TEST_SUITE_P(
    RealTrigonometric, TrigonometricOpcodeFusionTest,
    ::testing::Combine(::testing::Values(HloOpcode::kCos, HloOpcode::kSin,
                                         HloOpcode::kTan),
                       ::testing::Values(
                           TrigonometricFusionCase{
                               "NotFusedIntoBroadcast",
                               R"(
HloModule module
ENTRY main {
  %x = f32[64] parameter(0)
  %a = f32[8,64] parameter(1)
  %trig = f32[64] $0(%x)
  %broadcast = f32[8,64] broadcast(%trig), dimensions={1}
  ROOT %multiply = f32[8,64] multiply(%broadcast, %a)
})",
                               {{HloOpcode::kMultiply, HloOpcode::kBroadcast,
                                 HloOpcode::kParameter, HloOpcode::kParameter}},
                               /*expect_trig_fused=*/false},
                           TrigonometricFusionCase{
                               "EffectiveScalarFusedIntoBroadcast",
                               R"(
HloModule module
ENTRY main {
  %x = f32[1] parameter(0)
  %a = f32[8,1] parameter(1)
  %trig = f32[1] $0(%x)
  %broadcast = f32[8,1] broadcast(%trig), dimensions={1}
  ROOT %multiply = f32[8,1] multiply(%broadcast, %a)
})",
                               {{HloOpcode::kMultiply, HloOpcode::kBroadcast,
                                 HloOpcode::kParameter, HloOpcode::kParameter}},
                               /*expect_trig_fused=*/true},
                           TrigonometricFusionCase{
                               "FusedIntoDynamicSliceInput",
                               R"(
HloModule module
ENTRY main {
  %x = f32[64] parameter(0)
  %start = s32[] parameter(1)
  %trig = f32[64] $0(%x)
  ROOT %slice = f32[4] dynamic-slice(%trig, %start), dynamic_slice_sizes={4}
})",
                               {{HloOpcode::kDynamicSlice,
                                 HloOpcode::kParameter, HloOpcode::kParameter}},
                               /*expect_trig_fused=*/true},
                           TrigonometricFusionCase{
                               "DuplicatedIntoTwoNonReusingConsumers",
                               R"(
HloModule module
ENTRY main {
  %x = f32[64] parameter(0)
  %a = f32[64] parameter(1)
  %b = f32[64] parameter(2)
  %trig = f32[64] $0(%x)
  %add = f32[64] add(%trig, %a)
  %multiply = f32[64] multiply(%trig, %b)
  ROOT %out = (f32[64], f32[64]) tuple(%add, %multiply)
})",
                               {{HloOpcode::kAdd, HloOpcode::kParameter,
                                 HloOpcode::kParameter},
                                {HloOpcode::kMultiply, HloOpcode::kParameter,
                                 HloOpcode::kParameter}},
                               /*expect_trig_fused=*/true})),
    [](const ::testing::TestParamInfo<
        std::tuple<HloOpcode, TrigonometricFusionCase>>& info) {
      return absl::StrCat(std::get<1>(info.param).name, "_",
                          HloOpcodeString(std::get<0>(info.param)));
    });

TEST_F(OpcodeFusionTest, DynamicSlice_Negate) {
  HloComputation::Builder builder(TestName());
  Shape param_shape = ShapeUtil::MakeShape(F32, {4});
  Shape slice_shape = ShapeUtil::MakeShape(S32, {});
  Shape result_shape = ShapeUtil::MakeShape(F32, {2});
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, param_shape, "param"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, slice_shape, "starts"));
  HloInstruction* dynamic_slice2 = builder.AddInstruction(
      HloInstruction::CreateDynamicSlice(result_shape, param0, {param1}, {2}));
  builder.AddInstruction(HloInstruction::CreateUnary(
      result_shape, HloOpcode::kNegate, dynamic_slice2));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  RunFusionAndCheckOpcodesWereFused(
      module.get(), {HloOpcode::kNegate, HloOpcode::kDynamicSlice,
                     HloOpcode::kParameter, HloOpcode::kParameter});
}

TEST_F(OpcodeFusionTest, Exponential_Negate) {
  HloComputation::Builder builder(TestName());
  Shape param_shape = ShapeUtil::MakeShape(F32, {4});
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, param_shape, "param"));
  HloInstruction* exp1 = builder.AddInstruction(
      HloInstruction::CreateUnary(param_shape, HloOpcode::kExp, param0));
  builder.AddInstruction(
      HloInstruction::CreateUnary(param_shape, HloOpcode::kNegate, exp1));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  RunFusionAndCheckOpcodesWereFused(
      module.get(),
      {HloOpcode::kNegate, HloOpcode::kExp, HloOpcode::kParameter});
}

TEST_F(OpcodeFusionTest, Reshape_Negate) {
  HloComputation::Builder builder(TestName());
  Shape param_shape = ShapeUtil::MakeShape(F32, {4, 4});
  Shape result_shape = ShapeUtil::MakeShape(F32, {16});
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, param_shape, "param"));
  HloInstruction* reshape1 = builder.AddInstruction(
      HloInstruction::CreateReshape(result_shape, param0));
  builder.AddInstruction(
      HloInstruction::CreateUnary(result_shape, HloOpcode::kNegate, reshape1));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  RunFusionAndCheckOpcodesWereFused(
      module.get(),
      {HloOpcode::kNegate, HloOpcode::kReshape, HloOpcode::kParameter});
}

TEST_F(OpcodeFusionTest, Reverse_Negate) {
  HloComputation::Builder builder(TestName());
  Shape param_shape = ShapeUtil::MakeShape(F32, {8});
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, param_shape, "param"));
  HloInstruction* reverse1 = builder.AddInstruction(
      HloInstruction::CreateReverse(param_shape, param0, {0}));
  builder.AddInstruction(
      HloInstruction::CreateUnary(param_shape, HloOpcode::kNegate, reverse1));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  RunFusionAndCheckOpcodesWereFused(
      module.get(),
      {HloOpcode::kNegate, HloOpcode::kReverse, HloOpcode::kParameter});
}

TEST_F(OpcodeFusionTest, Slice_Negate) {
  HloComputation::Builder builder(TestName());
  Shape param_shape = ShapeUtil::MakeShape(F32, {4});
  Shape slice_shape = ShapeUtil::MakeShape(F32, {2});
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, param_shape, "param"));
  HloInstruction* slice1 = builder.AddInstruction(
      HloInstruction::CreateSlice(slice_shape, param0, {0}, {4}, {2}));
  builder.AddInstruction(HloInstruction::CreateUnary(
      ShapeUtil::MakeShape(F32, {2}), HloOpcode::kNegate, slice1));
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  RunFusionAndCheckOpcodesWereFused(
      module.get(),
      {HloOpcode::kNegate, HloOpcode::kSlice, HloOpcode::kParameter});
}

TEST_F(OpcodeFusionTest, Exponential_Transpose_Negate) {
  HloComputation::Builder builder(TestName());
  Shape param_shape = ShapeUtil::MakeShape(F32, {3, 4});
  Shape result_shape = ShapeUtil::MakeShape(F32, {4, 3});
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, param_shape, "param"));
  // InstructionFusion::ShouldFuse() precludes fusing a transpose whose operand
  // is a parameter, so create an operand between the parameter and transpose.
  HloInstruction* exp1 = builder.AddInstruction(
      HloInstruction::CreateUnary(param_shape, HloOpcode::kExp, param0));
  HloInstruction* transpose2 = builder.AddInstruction(
      HloInstruction::CreateTranspose(result_shape, exp1, {1, 0}));
  builder.AddInstruction(HloInstruction::CreateUnary(
      result_shape, HloOpcode::kNegate, transpose2));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  RunFusionAndCheckOpcodesWereFused(
      module.get(), {HloOpcode::kNegate, HloOpcode::kTranspose, HloOpcode::kExp,
                     HloOpcode::kParameter});
}

TEST_F(OpcodeFusionTest, UnaryMapOfExp) {
  auto module = CreateNewVerifiedModule();

  HloComputation::Builder builder(TestName());
  Shape shape = ShapeUtil::MakeShape(F32, {3, 4});
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, shape, "param"));

  HloInstruction* exp = builder.AddInstruction(
      HloInstruction::CreateUnary(shape, HloOpcode::kExp, param0));
  builder.AddInstruction(
      HloInstruction::CreateMap(shape, {exp}, CreateAdderToOne(module.get())));

  module->AddEntryComputation(builder.Build());

  RunFusionAndCheckOpcodesWereFused(
      module.get(), {HloOpcode::kParameter, HloOpcode::kExp, HloOpcode::kMap});
}

TEST_F(OpcodeFusionTest, BinaryMapOfExps) {
  auto module = CreateNewVerifiedModule();

  HloComputation::Builder builder(TestName());
  Shape shape = ShapeUtil::MakeShape(F32, {3, 4});
  HloInstruction* param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, shape, "param"));
  HloInstruction* param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, shape, "param"));

  HloInstruction* exp0 = builder.AddInstruction(
      HloInstruction::CreateUnary(shape, HloOpcode::kExp, param0));
  HloInstruction* exp1 = builder.AddInstruction(
      HloInstruction::CreateUnary(shape, HloOpcode::kExp, param1));

  builder.AddInstruction(
      HloInstruction::CreateMap(shape, {exp0, exp1}, CreateMax(module.get())));

  module->AddEntryComputation(builder.Build());

  RunFusionAndCheckOpcodesWereFused(
      module.get(), {HloOpcode::kParameter, HloOpcode::kParameter,
                     HloOpcode::kExp, HloOpcode::kExp, HloOpcode::kMap});
}

TEST_F(OpcodeFusionTest, DynamicSliceWithDynamicUpdateSlice) {
  auto module = CreateNewVerifiedModule();

  HloComputation::Builder builder(TestName());
  Shape full_shape = ShapeUtil::MakeShape(F32, {10, 100, 1000});
  Shape slice_shape = ShapeUtil::MakeShape(F32, {10, 1, 1000});

  std::vector<HloInstruction*> slice_indices, update_indices;
  for (int i = 0; i < 3; ++i) {
    slice_indices.push_back(
        builder.AddInstruction(HloInstruction::CreateParameter(
            1 + i, ShapeUtil::MakeShape(U32, {}), "slice_indices")));
    update_indices.push_back(
        builder.AddInstruction(HloInstruction::CreateParameter(
            5 + i, ShapeUtil::MakeShape(U32, {}), "update_indices")));
  }
  HloInstruction* slice =
      builder.AddInstruction(HloInstruction::CreateDynamicSlice(
          slice_shape,
          builder.AddInstruction(
              HloInstruction::CreateParameter(0, full_shape, "slice_from")),
          slice_indices,
          /*slice_sizes=*/{10, 1, 1000}));

  builder.AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
      full_shape,
      builder.AddInstruction(
          HloInstruction::CreateParameter(4, full_shape, "to_update")),
      slice, update_indices));

  module->AddEntryComputation(builder.Build());
  RunFusionAndCheckOpcodesWereFused(
      module.get(),
      {HloOpcode::kDynamicSlice, HloOpcode::kDynamicUpdateSlice,
       HloOpcode::kParameter, HloOpcode::kParameter, HloOpcode::kParameter,
       HloOpcode::kParameter, HloOpcode::kParameter, HloOpcode::kParameter,
       HloOpcode::kParameter, HloOpcode::kParameter});
}

TEST_F(OpcodeFusionTest, MessOfFusibleNodes) {
  auto module = CreateNewVerifiedModule();

  HloComputation::Builder builder(TestName());

  Shape full_shape = ShapeUtil::MakeShape(F32, {4, 100, 10, 100, 50});

  auto loop_idx = builder.AddInstruction(HloInstruction::CreateParameter(
      0, ShapeUtil::MakeShape(S32, {}), "param0"));
  auto param1 = builder.AddInstruction(HloInstruction::CreateParameter(
      1, ShapeUtil::MakeShape(S32, {}), "param1"));

  auto idx_choice = builder.AddInstruction(HloInstruction::CreateReshape(
      ShapeUtil::MakeShape(S32, {}),
      builder.AddInstruction(HloInstruction::CreateDynamicSlice(
          ShapeUtil::MakeShape(S32, {1}),
          builder.AddInstruction(HloInstruction::CreateParameter(
              2, ShapeUtil::MakeShape(S32, {4}), "param2")),
          {loop_idx},
          /*slice_sizes=*/{1}))));
  auto zero = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0(0)));

  auto slice = builder.AddInstruction(HloInstruction::CreateDynamicSlice(
      ShapeUtil::MakeShape(F32, {1, 100, 10, 100, 50}),
      builder.AddInstruction(HloInstruction::CreateParameter(
          3, ShapeUtil::MakeShape(F32, {100, 100, 10, 100, 50}), "param3")),
      {idx_choice, zero, zero, zero, zero},
      /*slice_sizes=*/{1, 100, 10, 100, 50}));

  builder.AddInstruction(HloInstruction::CreateDynamicUpdateSlice(
      full_shape,
      builder.AddInstruction(
          HloInstruction::CreateParameter(4, full_shape, "param4")),
      slice, {loop_idx, param1, param1, param1, param1}));

  module->AddEntryComputation(builder.Build());
  RunFusionAndCheckOpcodesWereFused(
      module.get(),
      {HloOpcode::kDynamicSlice, HloOpcode::kDynamicSlice,
       HloOpcode::kDynamicUpdateSlice, HloOpcode::kReshape,
       HloOpcode::kConstant, HloOpcode::kParameter, HloOpcode::kParameter,
       HloOpcode::kParameter, HloOpcode::kParameter, HloOpcode::kParameter});
}

void CreateComputationForDotAddOutputFusionTest(const std::string& test_name,
                                                HloModule* module, int m, int k,
                                                int n,
                                                bool add_extra_use_for_dot) {
  HloComputation::Builder builder(test_name);

  Shape dot_lhs_shape = ShapeUtil::MakeShape(F32, {m, k});
  Shape dot_rhs_shape = ShapeUtil::MakeShape(F32, {k, n});
  Shape dot_shape = ShapeUtil::MakeShape(F32, {m, n});
  if (m == 1) {
    dot_lhs_shape = ShapeUtil::MakeShape(F32, {k});
    dot_shape = ShapeUtil::MakeShape(F32, {n});
  } else if (n == 1) {
    dot_rhs_shape = ShapeUtil::MakeShape(F32, {k});
    dot_shape = ShapeUtil::MakeShape(F32, {m});
  }

  auto* dot_lhs = builder.AddInstruction(
      HloInstruction::CreateParameter(0, dot_lhs_shape, "param0"));
  auto* dot_rhs = builder.AddInstruction(
      HloInstruction::CreateParameter(1, dot_rhs_shape, "param1"));
  auto* addend = builder.AddInstruction(
      HloInstruction::CreateParameter(2, dot_shape, "param2"));

  auto* dot =
      builder.AddInstruction(CreateCanonicalDot(dot_shape, dot_lhs, dot_rhs));
  builder.AddInstruction(
      HloInstruction::CreateBinary(dot_shape, HloOpcode::kAdd, dot, addend));

  if (add_extra_use_for_dot) {
    auto* token = builder.AddInstruction(HloInstruction::CreateToken());
    builder.AddInstruction(
        HloInstruction::CreateOutfeed(dot_shape, dot, token, "no_config"));
  }

  module->AddEntryComputation(builder.Build());
}

TEST_F(OpcodeFusionTest, DotAddOutputFusion_1x50x19) {
  auto module = CreateNewVerifiedModule();
  CreateComputationForDotAddOutputFusionTest(TestName(), module.get(), /*m=*/1,
                                             /*k=*/50, /*n=*/19,
                                             /*add_extra_use_for_dot=*/false);

  RunFusionAndCheckOpcodesWereFused(
      module.get(),
      {HloOpcode::kDot, HloOpcode::kAdd, HloOpcode::kParameter,
       HloOpcode::kParameter, HloOpcode::kParameter},
      HloInstruction::FusionKind::kOutput);
}

TEST_F(OpcodeFusionTest, DotAddOutputFusion_19x50x1) {
  auto module = CreateNewVerifiedModule();
  CreateComputationForDotAddOutputFusionTest(TestName(), module.get(), /*m=*/19,
                                             /*k=*/50, /*n=*/1,
                                             /*add_extra_use_for_dot=*/false);

  RunFusionAndCheckOpcodesWereFused(
      module.get(),
      {HloOpcode::kDot, HloOpcode::kAdd, HloOpcode::kParameter,
       HloOpcode::kParameter, HloOpcode::kParameter},
      HloInstruction::FusionKind::kOutput);
}

TEST_F(OpcodeFusionTest, DotAddOutputFusion_19x50x19) {
  auto module = CreateNewVerifiedModule();
  CreateComputationForDotAddOutputFusionTest(TestName(), module.get(), /*m=*/19,
                                             /*k=*/50, /*n=*/19,
                                             /*add_extra_use_for_dot=*/false);

  ASSERT_OK_AND_ASSIGN(bool fused_something,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_FALSE(fused_something);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              Not(op::Fusion()));
}

TEST_F(OpcodeFusionTest, DotAddOutputFusion_19x50x1_multi_use) {
  auto module = CreateNewVerifiedModule();
  CreateComputationForDotAddOutputFusionTest(TestName(), module.get(), /*m=*/19,
                                             /*k=*/50, /*n=*/1,
                                             /*add_extra_use_for_dot=*/true);

  ASSERT_OK_AND_ASSIGN(bool fused_something,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_FALSE(fused_something);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              Not(op::Fusion()));
}

TEST_F(InstructionFusionTest,
       DotOperationFusion_DontOutputFuseDuplicateOperands) {
  absl::string_view module_string = R"(
HloModule module

ENTRY main {
  a = f32[50,60]{1,0} parameter(0)
  b = f32[60,1]{1,0} parameter(1)
  c = f32[50,1]{1,0} dot(a, b), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT d = f32[50,1]{1,0} add(c, c)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool fused_something,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_FALSE(fused_something);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              Not(op::Fusion()));
}

struct GatherLoopFusionTestSpec {
  std::string test_name;
  std::string hlo_computation_text;

  static std::string Name(
      const ::testing::TestParamInfo<GatherLoopFusionTestSpec>& info) {
    return info.param.test_name;
  }
};

class GatherLoopFusionTest
    : public OpcodeFusionTest,
      public ::testing::WithParamInterface<GatherLoopFusionTestSpec> {};

TEST_P(GatherLoopFusionTest, GatherLoopFusion) {
  const GatherLoopFusionTestSpec& spec = GetParam();
  std::string hlo_string = absl::StrCat("HloModule ", spec.test_name, "\n\n",
                                        spec.hlo_computation_text);
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  RunFusionAndCheckOpcodesWereFused(
      module.get(),
      {HloOpcode::kGather, HloOpcode::kAdd, HloOpcode::kBroadcast,
       HloOpcode::kConstant, HloOpcode::kParameter, HloOpcode::kParameter});
}

std::vector<GatherLoopFusionTestSpec> GetGatherLoopFusionTestSpecs() {
  std::vector<GatherLoopFusionTestSpec> result;

  result.push_back({"FusedTensorFlowGatherV2", R"(
ENTRY main {
  operand = s32[3,3] parameter(0)
  indices = s32[2] parameter(1)
  gather = s32[3,2] gather(operand, indices),
      offset_dims={0},
      collapsed_slice_dims={1},
      start_index_map={1},
      index_vector_dim=1,
      slice_sizes={3, 1}
  one = s32[] constant(1)
  one_broadcasted = s32[3,2] broadcast(one), dimensions={}
  ROOT result = s32[3,2]{1,0} add(gather, one_broadcasted)
}
)"});

  result.push_back({"FusedTensorFlowGatherMultipleBatchDims", R"(
ENTRY main {
  operand = s32[3,3] parameter(0)
  indices = s32[2,2] parameter(1)
  gather = s32[2,3,2] gather(operand, indices),
      offset_dims={1},
      collapsed_slice_dims={1},
      start_index_map={1},
      index_vector_dim=2,
      slice_sizes={3, 1}
  one = s32[] constant(1)
  one_broadcasted = s32[2,3,2] broadcast(one), dimensions={}
  ROOT result = s32[2,3,2]{2,1,0} add(gather, one_broadcasted)
}
)"});

  result.push_back({"FusedTensorFlowGatherNdMultipleBatchDims", R"(
ENTRY main {
  operand = s32[3,3] parameter(0)
  indices = s32[2,2,2] parameter(1)
  gather = s32[2,2] gather(operand, indices),
      offset_dims={},
      collapsed_slice_dims={0,1},
      start_index_map={0,1},
      index_vector_dim=2,
      slice_sizes={1, 1}
  one = s32[] constant(1)
  one_broadcasted = s32[2,2] broadcast(one), dimensions={}
  ROOT result = s32[2,2]{1,0} add(gather, one_broadcasted)
}
)"});

  result.push_back({"FusedTensorFlowGatherNd_0", R"(
ENTRY main {
  operand = s32[3,3,2] parameter(0)
  indices = s32[2,2] parameter(1)
  gather = s32[2,2] gather(operand, indices),
      offset_dims={1},
      collapsed_slice_dims={0,1},
      start_index_map={0,1},
      index_vector_dim=1,
      slice_sizes={1,1,2}
  one = s32[] constant(1)
  one_broadcasted = s32[2,2] broadcast(one), dimensions={}
  ROOT result = s32[2,2]{1,0} add(gather, one_broadcasted)
}
)"});

  result.push_back({"FusedTensorFlowGatherNd_1", R"(
ENTRY main {
  operand = s32[3,3,2] parameter(0)
  indices = s32[2,2] parameter(1)
  gather = s32[2,2] gather(operand, indices),
      offset_dims={1},
      collapsed_slice_dims={0,1},
      start_index_map={0,1},
      index_vector_dim=0,
      slice_sizes={1,1,2}
  one = s32[] constant(1)
  one_broadcasted = s32[2,2] broadcast(one), dimensions={}
  ROOT result = s32[2,2]{1,0} add(gather, one_broadcasted)
}
)"});

  result.push_back({"FusedDynamicSlice", R"(
ENTRY main {
  operand = s32[3,3] parameter(0)
  indices = s32[2] parameter(1)
  gather = s32[1,1] gather(operand, indices),
      offset_dims={0,1},
      collapsed_slice_dims={},
      start_index_map={0,1},
      index_vector_dim=0,
      slice_sizes={1,1}
  one = s32[] constant(1)
  one_broadcasted = s32[1,1] broadcast(one), dimensions={}
  ROOT result = s32[1,1]{1,0} add(gather, one_broadcasted)
}
)"});

  result.push_back({"FusedBatchDynamicSlice", R"(
ENTRY main {
  operand = s32[3,3] parameter(0)
  indices = s32[2,2] parameter(1)
  gather = s32[2,1,1] gather(operand, indices),
      offset_dims={1,2},
      collapsed_slice_dims={},
      start_index_map={0,1},
      index_vector_dim=0,
      slice_sizes={1,1}
  one = s32[] constant(1)
  one_broadcasted = s32[2,1,1] broadcast(one), dimensions={}
  ROOT result = s32[2,1,1]{2,1,0} add(gather, one_broadcasted)
}
)"});

  return result;
}

INSTANTIATE_TEST_SUITE_P(GatherLoopFusionTestInstantiation,
                         GatherLoopFusionTest,
                         ::testing::ValuesIn(GetGatherLoopFusionTestSpecs()),
                         GatherLoopFusionTestSpec::Name);

TEST_F(InstructionFusionTest, FuseReduceMajor) {
  absl::string_view module_string = R"(
HloModule module

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY main {
  a = f32[50,60]{1,0} parameter(0)
  b = f32[50,60]{1,0} parameter(1)
  c = f32[50,60]{1,0} add(a, b)
  init = f32[] constant(0)
  ROOT r = f32[60]{0} reduce(c, init), dimensions={0}, to_apply=add
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool fused_something,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_TRUE(fused_something);
  EXPECT_THAT(module->entry_computation()->root_instruction(), op::Fusion());
}

TEST_F(InstructionFusionTest, FuseReduceMinor) {
  absl::string_view module_string = R"(
HloModule module

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY main {
  a = f32[50,60]{1,0} parameter(0)
  b = f32[50,60]{1,0} parameter(1)
  c = f32[50,60]{1,0} add(a, b)
  init = f32[] constant(0)
  ROOT r = f32[] reduce(c, init), dimensions={0,1}, to_apply=add
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool fused_something,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_TRUE(fused_something);
  EXPECT_THAT(module->entry_computation()->root_instruction(), op::Fusion());
}

TEST_F(OpcodeFusionTest, BigConstantNotInFusion) {
  absl::string_view module_string = R"(
HloModule module

ENTRY main {
  a = f32[1000,1000]{1,0} parameter(0)
  b = f32[1000,1000]{1,0} constant({...})
  a_plus_b = f32[1000,1000]{1,0} add(a, b)
  c = f32[1000,1000]{1,0} constant({...})
  ROOT result = f32[1000,1000]{1,0} add(a_plus_b, c)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  RunFusionAndCheckOpcodesWereFused(
      module.get(), {HloOpcode::kParameter, HloOpcode::kParameter,
                     HloOpcode::kParameter, HloOpcode::kAdd, HloOpcode::kAdd});
}

TEST_F(OpcodeFusionTest, ScalarConstantInFusion) {
  absl::string_view module_string = R"(
HloModule module

ENTRY main {
  a = f32[1] parameter(0)
  b = f32[1] constant({...})
  a_plus_b = f32[1] add(a, b)
  c = f32[1] constant({...})
  ROOT result = f32[1] add(a_plus_b, c)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  RunFusionAndCheckOpcodesWereFused(
      module.get(), {HloOpcode::kParameter, HloOpcode::kConstant,
                     HloOpcode::kConstant, HloOpcode::kAdd, HloOpcode::kAdd});
}

TEST_F(InstructionFusionTest, SkipCustomFusionsBasic) {
  absl::string_view module_string = R"(
HloModule module

%fused_computation (param_0: f32[10,10], param_1: f32[10,10]) -> f32[10,10] {
  %param_0 = f32[10,10]{1,0} parameter(0)
  %param_1 = f32[10,10]{1,0} parameter(1)
  %add = f32[10,10]{1,0} add(f32[10,10]{1,0} %param_0, f32[10,10]{1,0} %param_1)
  %subtract = f32[10,10]{1,0} subtract(f32[10,10]{1,0} %param_0, f32[10,10]{1,0} %param_1)
  ROOT %multiply = f32[10,10]{1,0} multiply(f32[10,10]{1,0} %add, f32[10,10]{1,0} %subtract)
}

ENTRY %main (Arg_0: f32[10,10], Arg_1: f32[10,10]) -> f32[10,10] {
  %Arg_0 = f32[10,10]{1,0} parameter(0), metadata={op_name="x"}
  %Arg_1 = f32[10,10]{1,0} parameter(1), metadata={op_name="y"}
  ROOT %subtract_multiply_fusion = f32[10,10]{1,0} fusion(f32[10,10]{1,0} %Arg_0, f32[10,10]{1,0} %Arg_1), kind=kCustom, calls=%fused_computation
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(InstructionFusionTest, SkipCustomFusions) {
  absl::string_view module_string = R"(
HloModule module

%fused_computation (param_0: f32[10,10], param_1: f32[10,10]) -> f32[10,10] {
  %param_0 = f32[10,10] parameter(0)
  %param_1 = f32[10,10] parameter(1)
  %add = f32[10,10] add(f32[10,10] %param_0, f32[10,10] %param_1)
  %subtract = f32[10,10] subtract(f32[10,10] %param_0, f32[10,10] %param_1)
  ROOT %multiply = f32[10,10] multiply(f32[10,10] %add, f32[10,10] %subtract)
}

ENTRY %main (Arg_0: f32[10,10], Arg_1: f32[10,10]) -> f32[10,10] {
  %Arg_0 = f32[10,10] parameter(0)
  %Arg_1 = f32[10,10] parameter(1)
  %Add = f32[10,10] add(f32[10,10] %Arg_0, f32[10,10] %Arg_1)
  %Sub = f32[10,10] subtract(f32[10,10] %Arg_0, f32[10,10] %Arg_1)
  ROOT %subtract_multiply_fusion = f32[10,10] fusion(f32[10,10] %Add, f32[10,10] %Sub), kind=kCustom, calls=%fused_computation
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(InstructionFusionTest, SkipComputationsAttachedToCustomCalls) {
  absl::string_view module_string = R"(
HloModule module

%custom_computation (param_0: f32[10,10], param_1: f32[10,10]) -> f32[10,10] {
  %param_0 = f32[10,10]{1,0} parameter(0)
  %param_1 = f32[10,10]{1,0} parameter(1)
  %add = f32[10,10]{1,0} add(f32[10,10]{1,0} %param_0, f32[10,10]{1,0} %param_1)
  %subtract = f32[10,10]{1,0} subtract(f32[10,10]{1,0} %param_0, f32[10,10]{1,0} %param_1)
  ROOT %multiply = f32[10,10]{1,0} multiply(f32[10,10]{1,0} %add, f32[10,10]{1,0} %subtract)
}

ENTRY %main (Arg_0: f32[10,10], Arg_1: f32[10,10]) -> f32[10,10] {
  %Arg_0 = f32[10,10]{1,0} parameter(0), metadata={op_name="x"}
  %Arg_1 = f32[10,10]{1,0} parameter(1), metadata={op_name="y"}
  ROOT %custom_call = f32[10,10]{1,0} custom-call(f32[10,10]{1,0} %Arg_0, f32[10,10]{1,0} %Arg_1), custom_call_target="target", called_computations={%custom_computation}
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_FALSE(changed);
}

static constexpr absl::string_view kScatterModuleString = R"(
HloModule module

%scatter_max (param0: f32[], param1: f32[]) -> f32[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  %maximum.1 = f32[] maximum(f32[] lhs, f32[] rhs)
  %convert.8 = bf16[] convert(f32[] maximum.1)
  ROOT %convert.9 = f32[] convert(bf16[] convert.8)
}

ENTRY %main (arg0: f32[13,5,10,62], arg1: s32[3,1], arg2: f32[3,1,5,10,62])
    -> f32[13,5,10,62] {
  %arg0 = f32[13,5,10,62]{3,2,1,0} parameter(0)
  %arg1 = s32[3,1]{1,0} parameter(1)
  %arg2 = f32[3,1,5,10,62]{4,3,2,1,0} parameter(2)
  ROOT %scatter.2 = f32[13,5,10,62]{3,2,1,0} scatter(
      f32[13,5,10,62]{3,2,1,0} %arg0,
      s32[3,1]{1,0} %arg1,
      f32[3,1,5,10,62]{4,3,2,1,0} %arg2),
    update_window_dims={1,2,3,4}, inserted_window_dims={},
    scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=scatter_max
}
)";

TEST_F(InstructionFusionTest, SkipScatterComputations) {
  auto mod_config = GetModuleConfigForTest();
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        kScatterModuleString, mod_config));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_FALSE(changed);
}

static constexpr absl::string_view kReduceModuleString = R"(
  HloModule module

  %reduce_max (param0: f32[], param1: f32[]) -> f32[] {
    %lhs = f32[] parameter(0)
    %rhs = f32[] parameter(1)
    %maximum.1 = f32[] maximum(f32[] lhs, f32[] rhs)
    %convert.8 = bf16[] convert(f32[] maximum.1)
    ROOT %convert.9 = f32[] convert(bf16[] convert.8)
  }

  ENTRY %main (arg0: f32[13,5,10,62])
      -> f32[13,5,10] {
    %arg0 = f32[13,5,10,62]{3,2,1,0} parameter(0)
    %init = f32[] constant(0)
    ROOT %reduce = f32[13,5,10]{2,1,0} reduce(%arg0, %init),
                     dimensions={3}, to_apply=reduce_max
  }
)";

TEST_F(InstructionFusionTest, SkipReduceComputationsIfFusionEmitters) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kReduceModuleString));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_FALSE(changed);
}

bool FusionComputesShiftValueForReduce(const HloInstruction* fusion) {
  if (fusion->opcode() != HloOpcode::kFusion) {
    return false;
  }
  for (const HloInstruction* instr : fusion->fused_instructions()) {
    if (instr->opcode() != HloOpcode::kReduce) {
      continue;
    }
    // A split fusion recomputes the elementwise shift value inside the
    // reduce kernel, so the reduce's operand is the elementwise producer
    // (multiply, add, ...) rather than a fused parameter.
    if (instr->operand(0)->IsElementwise()) {
      return true;
    }
  }
  return false;
}

bool FusionRecomputesShiftValueForExpShift(const HloInstruction* fusion,
                                           const HloInstruction* dot) {
  if (fusion->opcode() != HloOpcode::kFusion) {
    return false;
  }
  const HloInstruction* subtract = nullptr;
  for (const HloInstruction* instr : fusion->fused_instructions()) {
    if (instr->opcode() == HloOpcode::kSubtract) {
      subtract = instr;
      break;
    }
  }
  if (subtract == nullptr) {
    return false;
  }
  // The shift value is the elementwise producer (multiply, add, ...) feeding
  // the exp-shift subtract.
  const HloInstruction* shift_value = subtract->operand(0);
  if (!shift_value->IsElementwise()) {
    return false;
  }
  const HloComputation* fused_computation =
      fusion->fused_instructions_computation();
  const HloInstruction* fusion_instr = fused_computation->FusionInstruction();
  for (int64_t i = 0; i < fusion_instr->operand_count(); ++i) {
    if (fusion_instr->operand(i) != dot) {
      continue;
    }
    const HloInstruction* param = fusion->fused_parameter(i);
    if (absl::c_linear_search(shift_value->operands(), param)) {
      return true;
    }
  }
  return false;
}

bool HasSplitCoupledReductionShiftExpFusion(const HloModule& module) {
  const HloComputation* entry = module.entry_computation();
  const HloInstruction* dot = nullptr;
  for (const HloInstruction* instr : entry->instructions()) {
    if (instr->opcode() == HloOpcode::kDot) {
      dot = instr;
      break;
    }
  }
  if (dot == nullptr) {
    return false;
  }

  const HloInstruction* reduce_fusion = nullptr;
  const HloInstruction* shift_fusion = nullptr;
  for (const HloInstruction* instr : entry->instructions()) {
    if (!instr->IsLoopFusion()) {
      continue;
    }
    if (FusionComputesShiftValueForReduce(instr)) {
      reduce_fusion = instr;
    }
    if (FusionRecomputesShiftValueForExpShift(instr, dot)) {
      shift_fusion = instr;
    }
  }
  return reduce_fusion != nullptr && shift_fusion != nullptr;
}

// Returns true if a bare instruction with the given opcode is still present in
// the entry computation (i.e. it was not fused/duplicated into consumers).
bool EntryHasStandaloneOp(const HloModule& module, HloOpcode opcode) {
  return absl::c_any_of(module.entry_computation()->instructions(),
                        [opcode](const HloInstruction* instr) {
                          return instr->opcode() == opcode;
                        });
}

TEST_F(InstructionFusionTest, AvoidSplitCoupledReductionShiftExpFusions) {
  absl::string_view module_string = R"(
HloModule module

%max (p0: f32[], p1: f32[]) -> f32[] {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %m = f32[] maximum(%p0, %p1)
}

ENTRY main {
  %lhs = f32[5,5] parameter(0)
  %rhs = f32[5,5] parameter(1)
  %dot = f32[5,5] dot(%lhs, %rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %scale = f32[] constant(0.44721359)
  %broadcast_scale = f32[5,5] broadcast(%scale), dimensions={}
  %multiply = f32[5,5] multiply(%dot, %broadcast_scale)
  %neg_inf = f32[] constant(-inf)
  %reduce_max = f32[5] reduce(%multiply, %neg_inf), dimensions={1}, to_apply=%max
  %broadcast_max = f32[5,5] broadcast(%reduce_max), dimensions={0}
  %subtract = f32[5,5] subtract(%multiply, %broadcast_max)
  ROOT %exp = f32[5,5] exponential(%subtract)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_FALSE(HasSplitCoupledReductionShiftExpFusion(*module));
}

// Conservatively treat any elementwise shift value as coupled. Multiply is
// the case with a known divergence mechanism (FMA contraction); other
// elementwise ops are included defensively.
TEST_F(InstructionFusionTest,
       AvoidSplitCoupledReductionShiftExpFusionsAddBias) {
  absl::string_view module_string = R"(
HloModule module

%max (p0: f32[], p1: f32[]) -> f32[] {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %m = f32[] maximum(%p0, %p1)
}

ENTRY main {
  %lhs = f32[5,5] parameter(0)
  %rhs = f32[5,5] parameter(1)
  %bias = f32[5,5] parameter(2)
  %dot = f32[5,5] dot(%lhs, %rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %add = f32[5,5] add(%dot, %bias)
  %neg_inf = f32[] constant(-inf)
  %reduce_max = f32[5] reduce(%add, %neg_inf), dimensions={1}, to_apply=%max
  %broadcast_max = f32[5,5] broadcast(%reduce_max), dimensions={0}
  %subtract = f32[5,5] subtract(%add, %broadcast_max)
  ROOT %exp = f32[5,5] exponential(%subtract)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_FALSE(HasSplitCoupledReductionShiftExpFusion(*module));
}

// Discrimination check: the shift value multiply feeds a *sum* reduce (not a
// max reduce), so it is not the numerically coupled stable-softmax pattern and
// the multiply should still be fused/duplicated normally, leaving no
// standalone multiply in the entry computation.
TEST_F(InstructionFusionTest, StillFusesMultiplyWithSumReduce) {
  absl::string_view module_string = R"(
HloModule module

%add (p0: f32[], p1: f32[]) -> f32[] {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %a = f32[] add(%p0, %p1)
}

ENTRY main {
  %lhs = f32[5,5] parameter(0)
  %rhs = f32[5,5] parameter(1)
  %dot = f32[5,5] dot(%lhs, %rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %scale = f32[] constant(0.44721359)
  %broadcast_scale = f32[5,5] broadcast(%scale), dimensions={}
  %multiply = f32[5,5] multiply(%dot, %broadcast_scale)
  %zero = f32[] constant(0)
  %reduce_sum = f32[5] reduce(%multiply, %zero), dimensions={1}, to_apply=%add
  %broadcast_sum = f32[5,5] broadcast(%reduce_sum), dimensions={0}
  %subtract = f32[5,5] subtract(%multiply, %broadcast_sum)
  ROOT %exp = f32[5,5] exponential(%subtract)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_FALSE(EntryHasStandaloneOp(*module, HloOpcode::kMultiply));
}

// Discrimination check: the multiply feeds a max reduce, but the subtract does
// not feed an exponential, so it is not the coupled stable-softmax pattern and
// the multiply should still be fused/duplicated normally, leaving no
// standalone multiply in the entry computation.
TEST_F(InstructionFusionTest, StillFusesMultiplyWhenSubtractDoesNotFeedExp) {
  absl::string_view module_string = R"(
HloModule module

%max (p0: f32[], p1: f32[]) -> f32[] {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %m = f32[] maximum(%p0, %p1)
}

ENTRY main {
  %lhs = f32[5,5] parameter(0)
  %rhs = f32[5,5] parameter(1)
  %dot = f32[5,5] dot(%lhs, %rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  %scale = f32[] constant(0.44721359)
  %broadcast_scale = f32[5,5] broadcast(%scale), dimensions={}
  %multiply = f32[5,5] multiply(%dot, %broadcast_scale)
  %neg_inf = f32[] constant(-inf)
  %reduce_max = f32[5] reduce(%multiply, %neg_inf), dimensions={1}, to_apply=%max
  %broadcast_max = f32[5,5] broadcast(%reduce_max), dimensions={0}
  %subtract = f32[5,5] subtract(%multiply, %broadcast_max)
  ROOT %negate = f32[5,5] negate(%subtract)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_FALSE(EntryHasStandaloneOp(*module, HloOpcode::kMultiply));
}

TEST_F(InstructionFusionTest,
       DoNotFuseMinorDimensionConcatenateWithSufficientBytes) {
  absl::string_view module_string = R"(
HloModule module

ENTRY main {
  %p0 = f32[16,32]{1,0} parameter(0)
  %p1 = f32[16,32]{1,0} parameter(1)
  %concat = f32[16,64]{1,0} concatenate(%p0, %p1), dimensions={1}
  ROOT %negate = f32[16,64]{1,0} negate(%concat)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_TRUE(EntryHasStandaloneOp(*module, HloOpcode::kConcatenate));
  EXPECT_TRUE(EntryHasStandaloneOp(*module, HloOpcode::kNegate));
}

TEST_F(InstructionFusionTest, FuseMinorDimensionConcatenateWithTinyBytes) {
  absl::string_view module_string = R"(
HloModule module

ENTRY main {
  %p0 = f32[4,2]{1,0} parameter(0)
  %p1 = f32[4,2]{1,0} parameter(1)
  %concat = f32[4,4]{1,0} concatenate(%p0, %p1), dimensions={1}
  ROOT %negate = f32[4,4]{1,0} negate(%concat)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_FALSE(EntryHasStandaloneOp(*module, HloOpcode::kConcatenate));
  EXPECT_FALSE(EntryHasStandaloneOp(*module, HloOpcode::kNegate));
}

TEST_F(InstructionFusionTest,
       FuseMinorDimensionConcatenateWithSmallTotalBytes) {
  absl::string_view module_string = R"(
HloModule module

ENTRY main {
  %p0 = f32[8,8]{1,0} parameter(0)
  %p1 = f32[8,8]{1,0} parameter(1)
  %concat = f32[8,16]{1,0} concatenate(%p0, %p1), dimensions={1}
  ROOT %negate = f32[8,16]{1,0} negate(%concat)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_FALSE(EntryHasStandaloneOp(*module, HloOpcode::kConcatenate));
  EXPECT_FALSE(EntryHasStandaloneOp(*module, HloOpcode::kNegate));
}

TEST_F(InstructionFusionTest,
       FuseMinorDimensionConcatenateWithNarrowOperandSlices) {
  // Mirrors YOLO detection heads: the output minor dimension is wide (85
  // elements), but two operands contribute only 2 elements per row.
  absl::string_view module_string = R"(
HloModule module

ENTRY main {
  %p0 = bf16[64,3,85]{2,1,0} parameter(0)
  %slice0 = bf16[64,3,2]{2,1,0} slice(%p0), slice={[0:64], [0:3], [0:2]}
  %slice1 = bf16[64,3,2]{2,1,0} slice(%p0), slice={[0:64], [0:3], [2:4]}
  %slice2 = bf16[64,3,81]{2,1,0} slice(%p0), slice={[0:64], [0:3], [4:85]}
  %neg0 = bf16[64,3,2]{2,1,0} negate(%slice0)
  %neg1 = bf16[64,3,2]{2,1,0} negate(%slice1)
  %neg2 = bf16[64,3,81]{2,1,0} negate(%slice2)
  %concat = bf16[64,3,85]{2,1,0} concatenate(%neg0, %neg1, %neg2), dimensions={2}
  ROOT %convert = f32[64,3,85]{2,1,0} convert(%concat)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(module_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_FALSE(EntryHasStandaloneOp(*module, HloOpcode::kConcatenate));
  EXPECT_FALSE(EntryHasStandaloneOp(*module, HloOpcode::kNegate));
  EXPECT_THAT(module->entry_computation()->root_instruction(), op::Fusion());
}

// A chain of pad+add accumulations (the shape of a stencil adjoint): with the
// default operand budget the chain must be split into several fusions, each
// within the budget; with the budget disabled it fuses into a single fusion.
std::string PadAccumulateChainHlo(int num_taps) {
  std::string params;
  std::string body;
  std::string prev;
  for (int i = 0; i < num_taps; ++i) {
    absl::StrAppend(&params, "  %p", i, " = f32[30,30] parameter(", i, ")\n");
    absl::StrAppend(&body, "  %m", i, " = f32[30,30] multiply(%p", i, ", %p", i,
                    ")\n");
    absl::StrAppend(&body, "  %pad", i, " = f32[34,34] pad(%m", i,
                    ", %zero), padding=", i % 4, "_", 4 - i % 4, "x",
                    (i + 1) % 4, "_", 4 - (i + 1) % 4, "\n");
    if (i == 0) {
      prev = "%pad0";
    } else {
      absl::StrAppend(&body, i + 1 == num_taps ? "  ROOT %acc" : "  %acc", i,
                      " = f32[34,34] add(", prev, ", %pad", i, ")\n");
      prev = absl::StrCat("%acc", i);
    }
  }
  return absl::StrCat("HloModule module\n\nENTRY main {\n", params,
                      "  %zero = f32[] constant(0)\n", body, "}\n");
}

int64_t MaxFusionOperandCount(const HloModule& module) {
  int64_t max_operands = 0;
  for (const HloInstruction* instruction :
       module.entry_computation()->instructions()) {
    if (instruction->opcode() == HloOpcode::kFusion) {
      max_operands =
          std::max<int64_t>(max_operands, instruction->operand_count());
    }
  }
  return max_operands;
}

int64_t FusionCount(const HloModule& module) {
  return absl::c_count_if(module.entry_computation()->instructions(),
                          [](const HloInstruction* instruction) {
                            return instruction->opcode() == HloOpcode::kFusion;
                          });
}

TEST_F(InstructionFusionTest, LoopFusionOperandBudgetSplitsLongPadChain) {
  constexpr int kNumTaps = 120;
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        PadAccumulateChainHlo(kNumTaps)));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  // Default budget: 96 operands per fusion. The shared scalar padding value
  // counts once, so the largest fusion lands exactly on the budget.
  EXPECT_EQ(MaxFusionOperandCount(*module), 96);
  EXPECT_GT(FusionCount(*module), 1);
}

TEST_F(InstructionFusionTest,
       LoopFusionOperandBudgetSplitsLongPadChainWithoutDuplication) {
  // may_duplicate=false is the multi-output fusion mode in which the
  // code-duplication check is skipped; the operand budget must still apply.
  constexpr int kNumTaps = 120;
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        PadAccumulateChainHlo(kNumTaps)));
  ASSERT_OK_AND_ASSIGN(
      bool changed, CpuInstructionFusion(&alias_info_, /*may_duplicate=*/false)
                        .Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_EQ(MaxFusionOperandCount(*module), 96);
  EXPECT_GT(FusionCount(*module), 1);
}

TEST_F(InstructionFusionTest, LoopFusionOperandBudgetIsConfigurable) {
  constexpr int kNumTaps = 120;
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        PadAccumulateChainHlo(kNumTaps)));
  DebugOptions debug_options = module->config().debug_options();
  auto& extra_options = *debug_options.mutable_xla_backend_extra_options();
  extra_options["xla_cpu_max_fusion_operands"] = "16";
  module->mutable_config().set_debug_options(debug_options);
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_EQ(MaxFusionOperandCount(*module), 16);
}

TEST_F(InstructionFusionTest, LoopFusionBudgetDisabledFusesWholeChain) {
  constexpr int kNumTaps = 120;
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        PadAccumulateChainHlo(kNumTaps)));
  DebugOptions debug_options = module->config().debug_options();
  auto& extra_options = *debug_options.mutable_xla_backend_extra_options();
  extra_options["xla_cpu_max_fusion_operands"] = "0";
  module->mutable_config().set_debug_options(debug_options);
  ASSERT_OK_AND_ASSIGN(bool changed,
                       CpuInstructionFusion(&alias_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_EQ(FusionCount(*module), 1);
  // All taps plus the shared scalar padding value.
  EXPECT_EQ(MaxFusionOperandCount(*module), kNumTaps + 1);
}

TEST_F(InstructionFusionTest, LoopFusionOperandBudgetRejectsMalformedValue) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(PadAccumulateChainHlo(4)));
  DebugOptions debug_options = module->config().debug_options();
  auto& extra_options = *debug_options.mutable_xla_backend_extra_options();
  extra_options["xla_cpu_max_fusion_operands"] = "many";
  module->mutable_config().set_debug_options(debug_options);
  EXPECT_THAT(CpuInstructionFusion(&alias_info_).Run(module.get()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace xla::cpu
