/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/service/value_range.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/constant_value.h"
#include "xla/service/hlo_module_config.h"

namespace xla {
namespace {

class ValueRangeTest : public HloHardwareIndependentTestBase {};

TEST_F(ValueRangeTest, AddedValue) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module

  ENTRY entry {
    c0 = s32[] constant(124)
    p0 = s32[] parameter(0)
    ROOT %a = s32[] add(p0, c0)
  }
  )";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* p0 = root->operand(0);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  fs.insert(
      std::make_pair(p0, Range{ConstantValue::GetZero(32, /*is_signed=*/true),
                               ConstantValue::GetSigned(5, 32),
                               ConstantValue::GetOne(32, /*is_signed=*/false),
                               /*is_linear=*/true}));
  auto range = RecursivelyIdentifyRange(root, fs);
  EXPECT_FALSE(range.IsEmpty());
  EXPECT_FALSE(range.IsSingleValue());
  EXPECT_TRUE(range.IsLinear());
  EXPECT_EQ(range.min().GetSignedValue(), 124);
  EXPECT_EQ(range.max()->GetSignedValue(), 124 + 5);
  EXPECT_EQ(range.step()->GetSignedValue(), 1);
}

TEST_F(ValueRangeTest, MultiplyValue) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module

  ENTRY entry {
    c0 = s32[] constant(1024)
    p0 = s32[] parameter(0)
    ROOT %a = s32[] multiply(p0, c0)
  }
  )";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* p0 = root->operand(0);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  // p0 has range min = 0, max = 32, step = 2.
  fs.insert(std::make_pair(
      p0, Range{/*min=*/ConstantValue::GetSigned(0, /*bitwidth=*/32),
                /*max=*/ConstantValue::GetSigned(32, /*bitwidth=*/32),
                /*step=*/ConstantValue::GetUnsigned(2, /*bitwidth=*/32),
                /*is_linear=*/true}));
  auto range = RecursivelyIdentifyRange(root, fs);
  EXPECT_FALSE(range.IsEmpty());
  EXPECT_FALSE(range.IsSingleValue());
  EXPECT_TRUE(range.IsLinear());
  EXPECT_EQ(range.min().GetSignedValue(), 0);
  EXPECT_EQ(range.max()->GetSignedValue(), 32 * 1024);
  EXPECT_EQ(range.step()->GetSignedValue(), 2 * 1024);
}

TEST_F(ValueRangeTest, MultiplyValueWithZero) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module

  ENTRY entry {
    c0 = s32[] constant(0)
    p0 = s32[] parameter(0)
    ROOT %a = s32[] multiply(p0, c0)
  }
  )";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* p0 = root->operand(0);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  // p0 has range min = 0, max = 32, step = 2.
  fs.insert(std::make_pair(
      p0, Range{/*min=*/ConstantValue::GetSigned(0, /*bitwidth=*/32),
                /*max=*/ConstantValue::GetSigned(32, /*bitwidth=*/32),
                /*step=*/ConstantValue::GetUnsigned(2, /*bitwidth=*/32),
                /*is_linear=*/true}));
  auto range = RecursivelyIdentifyRange(root, fs);
  EXPECT_FALSE(range.IsEmpty());
  EXPECT_TRUE(range.IsLinear());
  EXPECT_EQ(range.min().GetSignedValue(), 0);
  EXPECT_EQ(range.max()->GetSignedValue(), 0);
  // Step is 1 even though multiplier is zero.
  EXPECT_EQ(range.step()->GetSignedValue(), 1);
}

TEST_F(ValueRangeTest, MultiplyValuePassedToLoop) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module
  body.comp {
    p0 = (s32[], s32[]) parameter(0)
    gte = s32[] get-tuple-element(p0), index=0
    ROOT tuple = (s32[], s32[]) tuple(gte, gte)
  }
  cond.comp {
    p0 = (s32[], s32[]) parameter(0)
    ROOT out = pred[] constant(true)
  }
  ENTRY entry {
    c0 = s32[] constant(1024)
    p0 = s32[] parameter(0)
    %mul = s32[] multiply(p0, c0)
    tuple = (s32[], s32[]) tuple(%mul, %mul)
    ROOT out = (s32[], s32[]) while(tuple), condition=cond.comp,
    body=body.comp
  }
  )";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  ASSERT_OK_AND_ASSIGN(auto dataflow_analysis,
                       HloDataflowAnalysis::Run(*module, /*ssa_form=*/true));
  const HloInstruction* p0 =
      module->entry_computation()->parameter_instruction(0);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  // p0 has range min = 0, max = 32, step = 2.
  fs.insert(std::make_pair(
      p0, Range{/*min=*/ConstantValue::GetSigned(0, /*bitwidth=*/32),
                /*max=*/ConstantValue::GetSigned(32, /*bitwidth=*/32),
                /*step=*/ConstantValue::GetUnsigned(2, /*bitwidth=*/32),
                /*is_linear=*/true}));
  HloComputation* body = module->GetComputationWithName("body.comp");
  HloInstruction* gte = body->GetInstructionWithName("gte");
  auto range = RecursivelyIdentifyRange(gte, fs, dataflow_analysis.get());
  EXPECT_FALSE(range.IsEmpty());
  EXPECT_FALSE(range.IsSingleValue());
  EXPECT_TRUE(range.IsLinear());
  EXPECT_EQ(range.min().GetSignedValue(), 0);
  EXPECT_EQ(range.max()->GetSignedValue(), 32 * 1024);
  EXPECT_EQ(range.step()->GetSignedValue(), 2 * 1024);
}

TEST_F(ValueRangeTest, ConstantValuePred) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module
  ENTRY entry {
    false_pred = pred[] constant(false)
    true_pred = pred[] constant(true)
    ROOT out = tuple(false_pred, true_pred)
  }
  )";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  const HloInstruction* tuple = module->entry_computation()->root_instruction();
  absl::flat_hash_map<const HloInstruction*, Range> known_ranges;
  auto false_range = RecursivelyIdentifyRange(tuple->operand(0), known_ranges);
  VLOG(3) << "false_range: " << false_range.ToString();
  EXPECT_FALSE(false_range.IsEmpty());
  EXPECT_TRUE(false_range.IsSingleValue());
  EXPECT_TRUE(false_range.IsLinear());
  EXPECT_EQ(false_range.min().GetUnsignedValue(), 0);

  auto true_range = RecursivelyIdentifyRange(tuple->operand(1), known_ranges);
  VLOG(3) << "true_range: " << true_range.ToString();
  EXPECT_FALSE(true_range.IsEmpty());
  EXPECT_TRUE(true_range.IsSingleValue());
  EXPECT_TRUE(true_range.IsLinear());
  EXPECT_EQ(true_range.min().GetUnsignedValue(), 1);
}

TEST_F(ValueRangeTest, ConstantValueWithConditional) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module
  region1 {
    region1_param = s32[] parameter(0)
    region1_c0 = s32[] constant(1024)
    %add = s32[] add(region1_param, region1_c0)
    ROOT out = (s32[], s32[]) tuple(%add, %add)
  }
  region2 {
    region2_param = s32[] parameter(0)
    region2_c0 = s32[] constant(1024)
    %mult = s32[] multiply(region2_param, region2_c0)
    ROOT out = (s32[], s32[]) tuple(%mult, %mult)
  }
  ENTRY entry {
    p0 = s32[] parameter(0)
    branch_index = s32[] parameter(1)
    ROOT conditional.1 = (s32[], s32[]) conditional(branch_index, p0, p0),
    branch_computations={region1, region2}
  }
  )";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  ASSERT_OK_AND_ASSIGN(auto dataflow_analysis,
                       HloDataflowAnalysis::Run(*module, /*ssa_form=*/true));
  HloComputation* region1 = module->GetComputationWithName("region1");
  HloComputation* region2 = module->GetComputationWithName("region2");
  HloInstruction* add = region1->GetInstructionWithName("add");
  HloInstruction* mult = region2->GetInstructionWithName("mult");
  const HloInstruction* p0 =
      module->entry_computation()->parameter_instruction(0);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  // p0 has range min = 0, max = 32, step = 2.
  fs.insert(std::make_pair(
      p0, Range{/*min=*/ConstantValue::GetSigned(0, /*bitwidth=*/32),
                /*max=*/ConstantValue::GetSigned(32, /*bitwidth=*/32),
                /*step=*/ConstantValue::GetUnsigned(2, /*bitwidth=*/32),
                /*is_linear=*/true}));

  auto add_range = RecursivelyIdentifyRange(add, fs, dataflow_analysis.get());
  EXPECT_FALSE(add_range.IsEmpty());
  EXPECT_FALSE(add_range.IsSingleValue());
  EXPECT_TRUE(add_range.IsLinear());
  EXPECT_EQ(add_range.min().GetSignedValue(), 1024);
  EXPECT_EQ(add_range.max()->GetSignedValue(), 1024 + 32);
  EXPECT_EQ(add_range.step()->GetSignedValue(), 2);

  auto mult_range = RecursivelyIdentifyRange(mult, fs, dataflow_analysis.get());
  EXPECT_FALSE(mult_range.IsEmpty());
  EXPECT_FALSE(mult_range.IsSingleValue());
  EXPECT_TRUE(mult_range.IsLinear());
  EXPECT_EQ(mult_range.min().GetSignedValue(), 0);
  EXPECT_EQ(mult_range.max()->GetSignedValue(), 32 * 1024);
  EXPECT_EQ(mult_range.step()->GetSignedValue(), 2 * 1024);
}

TEST_F(ValueRangeTest, SelectValueWithCompareInConditional) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module
  region1 {
    region1_param = s32[] parameter(0)
    region1_c0 = s32[] constant(1024)
    %add = s32[] add(region1_param, region1_c0)

    compare_const = s32[] constant(1030)
    compare1 = pred[] compare(%add, compare_const), direction=LT
    select1 = s32[] select(compare1, region1_param, %add)

    ROOT out = (s32[], s32[]) tuple(%add, %add)
  }
  region2 {
    region2_param = s32[] parameter(0)
    region2_c0 = s32[] constant(1024)
    %mult = s32[] multiply(region2_param, region2_c0)

    compare_const = s32[] constant(5121)
    compare2 = pred[] compare(%mult, compare_const), direction=LT
    select2 = s32[] select(compare2, region2_param, %mult)

    ROOT out = (s32[], s32[]) tuple(%mult, %mult)
  }
  ENTRY entry {
    p0 = s32[] parameter(0)
    branch_index = s32[] parameter(1)
    ROOT conditional.1 = (s32[], s32[]) conditional(branch_index, p0, p0),
    branch_computations={region1, region2}
  }
  )";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  ASSERT_OK_AND_ASSIGN(auto dataflow_analysis,
                       HloDataflowAnalysis::Run(*module, /*ssa_form=*/true));
  HloComputation* region1 = module->GetComputationWithName("region1");
  HloComputation* region2 = module->GetComputationWithName("region2");
  HloInstruction* select1 = region1->GetInstructionWithName("select1");
  HloInstruction* select2 = region2->GetInstructionWithName("select2");
  const HloInstruction* p0 =
      module->entry_computation()->parameter_instruction(0);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  // p0 has range min = 0, max = 32, step = 2.
  fs.insert(std::make_pair(
      p0, Range{/*min=*/ConstantValue::GetSigned(0, /*bitwidth=*/32),
                /*max=*/ConstantValue::GetSigned(32, /*bitwidth=*/32),
                /*step=*/ConstantValue::GetUnsigned(2, /*bitwidth=*/32),
                /*is_linear=*/true}));

  auto select1_range =
      RecursivelyIdentifyRange(select1, fs, dataflow_analysis.get());
  auto select2_range =
      RecursivelyIdentifyRange(select2, fs, dataflow_analysis.get());
  // We expect the select ranges to be the same as the parameter range since
  // both selects return true values.
  EXPECT_EQ(select1_range, select2_range);
}

TEST_F(ValueRangeTest, AddedValueUnsigned) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  c0 = u16[] constant(32768)
  p0 = u16[] parameter(0)
  ROOT %a = u16[] add(p0, c0)
}
)";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* p0 = root->operand(0);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  fs.insert(std::make_pair(
      p0, Range{ConstantValue::GetZero(32, /*is_signed=*/false),
                ConstantValue::GetUnsigned(5, 32), /*is_linear=*/true}));
  auto range = RecursivelyIdentifyRange(root, fs);
  EXPECT_FALSE(range.IsEmpty());
  EXPECT_FALSE(range.IsSingleValue());
  EXPECT_TRUE(range.IsLinear());
  EXPECT_EQ(range.min().GetUnsignedValue(), 32768);
  EXPECT_EQ(range.max()->GetUnsignedValue(), 32773);
}

TEST_F(ValueRangeTest, SubtractValue) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  c0 = s32[] constant(124)
  p0 = s32[] parameter(0)
  ROOT %a = s32[] subtract(p0, c0)
}
)";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* p0 = root->operand(0);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  fs.insert(std::make_pair(
      p0, Range{ConstantValue::GetZero(32, /*is_signed=*/true),
                ConstantValue::GetSigned(5, 32), /*is_linear=*/true}));
  auto range = RecursivelyIdentifyRange(root, fs);
  EXPECT_FALSE(range.IsEmpty());
  EXPECT_FALSE(range.IsSingleValue());
  EXPECT_TRUE(range.IsLinear());
  EXPECT_EQ(range.min().GetSignedValue(), -124);
  EXPECT_EQ(range.max()->GetSignedValue(), -119);
}

TEST_F(ValueRangeTest, SelectValue) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  c0 = s32[] constant(124)
  p0 = s32[] parameter(0)
  c = pred[] compare(p0, c0), direction=LT
  %s = s32[] subtract(p0, c0)
  %a = s32[] add(c0, p0)
  ROOT slct = s32[] select(c, s, a)
}
)";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* p0 = root->operand(0)->operand(0);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  fs.insert(std::make_pair(
      p0, Range{ConstantValue::GetZero(32, /*is_signed=*/true),
                ConstantValue::GetSigned(5, 32), /*is_linear=*/true}));
  auto range = RecursivelyIdentifyRange(root, fs);
  EXPECT_FALSE(range.IsEmpty());
  EXPECT_FALSE(range.IsSingleValue());
  EXPECT_TRUE(range.IsLinear());
  EXPECT_EQ(range.max()->GetSignedValue(), -119);
  EXPECT_EQ(range.min().GetSignedValue(), -124);
}

TEST_F(ValueRangeTest, SelectValue2) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  c0 = s32[] constant(124)
  p0 = s32[] parameter(0)
  c = pred[] compare(c0, p0), direction=LT
  %s = s32[] subtract(p0, c0)
  %a = s32[] add(c0, p0)
  ROOT slct = s32[] select(c, s, a)
}
)";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* p0 = root->operand(0)->operand(1);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  fs.insert(std::make_pair(
      p0, Range{ConstantValue::GetZero(32, /*is_signed=*/true),
                ConstantValue::GetSigned(5, 32), /*is_linear=*/true}));
  auto range = RecursivelyIdentifyRange(root, fs);
  EXPECT_FALSE(range.IsEmpty());
  EXPECT_FALSE(range.IsSingleValue());
  EXPECT_TRUE(range.IsLinear());
  EXPECT_EQ(range.max()->GetSignedValue(), 129);
  EXPECT_EQ(range.min().GetSignedValue(), 124);
}

TEST_F(ValueRangeTest, SelectBoundedFromUnboundedRange) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = s32[] parameter(0)
  p1 = s32[] parameter(1)
  ROOT %s = s32[] subtract(p0, p1)
}
)";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* p0 =
      module->entry_computation()->parameter_instruction(0);
  const HloInstruction* p1 =
      module->entry_computation()->parameter_instruction(1);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  // p0 has range min = 1, max = Unknown, step = 2
  fs.insert(std::make_pair(
      p0, Range{/*min=*/ConstantValue::GetSigned(1, 32),
                /*max=*/std::nullopt,
                /*step=*/ConstantValue::GetUnsigned(2, /*bitwidth=*/32),
                /*is_linear=*/true}));
  // p1 has range min = 0, max = 10, step = 2
  fs.insert(std::make_pair(
      p1, Range{/*min=*/ConstantValue::GetZero(32, /*is_signed=*/true),
                /*max=*/ConstantValue::GetSigned(10, 32),
                /*step=*/ConstantValue::GetUnsigned(2, /*bitwidth=*/32),
                /*is_linear=*/true}));
  auto range = RecursivelyIdentifyRange(root, fs);
  EXPECT_FALSE(range.IsSingleValue());
  EXPECT_TRUE(range.IsLinear());
  EXPECT_FALSE(range.IsBounded());
  EXPECT_EQ(range.min().GetSignedValue(), 1 - 10);
}

TEST_F(ValueRangeTest, AddSubtractValue) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  c0 = s32[] constant(124)
  c1 = s32[] constant(12)
  c2 = s32[] constant(5)
  p0 = s32[] parameter(0)
  sub = s32[] subtract(p0, c0)
  a = s32[] add(sub, c1)
  sub2 = s32[] subtract(c2, a)
}
)";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* p0 = root->operand(1)->operand(0)->operand(0);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  fs.insert(std::make_pair(
      p0, Range{ConstantValue::GetZero(32, /*is_signed=*/true),
                ConstantValue::GetSigned(5, 32), /*is_linear=*/true}));
  auto range = RecursivelyIdentifyRange(root, fs);
  EXPECT_FALSE(range.IsEmpty());
  EXPECT_FALSE(range.IsSingleValue());
  EXPECT_TRUE(range.IsLinear());
  EXPECT_EQ(range.min().GetSignedValue(), 112);
  EXPECT_EQ(range.max()->GetSignedValue(), 117);
}

TEST_F(ValueRangeTest, SubtractWrapAroundValue) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  c0 = s16[] constant(124)
  p0 = s16[] parameter(0)
  ROOT %a = s16[] subtract(p0, c0)
}
)";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* p0 = root->operand(0);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  fs.insert(std::make_pair(p0, Range{ConstantValue::GetSigned(-32768, 16),
                                     ConstantValue::GetZero(16,
                                                            /*is_signed=*/true),
                                     /*is_linear=*/true}));
  auto range = RecursivelyIdentifyRange(root, fs);
  EXPECT_TRUE(range.IsEmpty());
  EXPECT_FALSE(range.IsSingleValue());
  EXPECT_FALSE(range.IsLinear());
}

TEST_F(ValueRangeTest, AddWrapAroundValue) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  c0 = s16[] constant(124)
  p0 = s16[] parameter(0)
  ROOT %a = s16[] add(p0, c0)
}
)";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* p0 = root->operand(0);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  fs.insert(std::make_pair(p0, Range{ConstantValue::GetZero(16,
                                                            /*is_signed=*/true),
                                     ConstantValue::GetSigned(32760, 16),
                                     /*is_linear=*/true}));
  auto range = RecursivelyIdentifyRange(root, fs);
  EXPECT_TRUE(range.IsEmpty());
  EXPECT_FALSE(range.IsSingleValue());
  EXPECT_FALSE(range.IsLinear());
}

TEST_F(ValueRangeTest, MultipleCallSites) {
  absl::string_view hlo_string = R"(
HloModule Module

call_computation {
  param0.call = s32[] parameter(0)
  ROOT add.call = s32[] add(param0.call, param0.call)
}

ENTRY main {
  c0 = s32[] constant(120)
  c1 = s32[] constant(53)
  call0 = s32[] call(c0), to_apply=call_computation
  call1 = s32[] call(c1), to_apply=call_computation
  ROOT add = s32[] add(call0, call1)
}
)";
  auto module =
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}).value();
  HloComputation* call_computation =
      module->GetComputationWithName("call_computation");
  HloComputation* entry_computation = module->entry_computation();

  HloInstruction* c0 = entry_computation->GetInstructionWithName("c0");
  HloInstruction* c1 = entry_computation->GetInstructionWithName("c1");
  HloInstruction* add_call =
      call_computation->GetInstructionWithName("add.call");

  absl::flat_hash_map<const HloInstruction*, Range> fs;
  ASSERT_OK_AND_ASSIGN(auto dataflow_analysis,
                       HloDataflowAnalysis::Run(*module, /*ssa_form=*/true));

  auto c0_range = RecursivelyIdentifyRange(c0, fs);
  auto c1_range = RecursivelyIdentifyRange(c1, fs);
  auto add_call_range =
      RecursivelyIdentifyRange(add_call, fs, dataflow_analysis.get());

  EXPECT_TRUE(c0_range.IsSingleValue());
  EXPECT_TRUE(c1_range.IsSingleValue());
  EXPECT_FALSE(add_call_range.IsSingleValue());
}

TEST_F(ValueRangeTest, ParameterInsideFusion) {
  constexpr absl::string_view hlo_string = R"hlo(
  HloModule module

  fused_computation {
    param = s32[] parameter(0)
    ROOT root = s32[] add(param, param)
  }

  ENTRY entry {
    p0 = s32[] parameter(0)
    ROOT fusion = s32[] fusion(p0), kind=kLoop, calls=fused_computation
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(
                                        hlo_string, HloModuleConfig{}));
  const HloInstruction* p0 =
      module->entry_computation()->parameter_instruction(0);
  HloComputation* fused_computation =
      module->GetComputationWithName("fused_computation");
  HloInstruction* root = fused_computation->root_instruction();

  absl::flat_hash_map<const HloInstruction*, Range> known_ranges;
  known_ranges.insert(std::make_pair(
      p0,
      Range{ConstantValue::GetSigned(1, 32), ConstantValue::GetSigned(5, 32),
            ConstantValue::GetOne(32, /*is_signed=*/false),
            /*is_linear=*/true}));
  auto range = RecursivelyIdentifyRange(root, known_ranges);
  EXPECT_EQ(range, (Range{ConstantValue::GetSigned(2, 32),
                          ConstantValue::GetSigned(10, 32),
                          ConstantValue::GetOne(32, /*is_signed=*/false),
                          /*is_linear=*/true}));
}

TEST_F(ValueRangeTest, EmptyRangeProperties) {
  Range empty_range;
  EXPECT_TRUE(empty_range.IsEmpty());
  EXPECT_FALSE(empty_range.IsBounded());
  EXPECT_FALSE(empty_range.IsStepKnown());
  EXPECT_FALSE(empty_range.IsSingleValue());
  EXPECT_EQ(empty_range, Range());
}

TEST_F(ValueRangeTest, CompareWithUnknownOperandsReturnsEmptyRange) {
  constexpr absl::string_view hlo_string = R"hlo(
  HloModule module

  ENTRY entry {
    p0 = s32[] parameter(0)
    c5 = s32[] constant(5)
    c0 = s32[] constant(0)
    cn5 = s32[] constant(-5)
    cmp_lt_pos = pred[] compare(p0, c5), direction=LT
    cmp_lt_zero = pred[] compare(p0, c0), direction=LT
    cmp_neg_lt = pred[] compare(cn5, p0), direction=LT
    ROOT out = (pred[], pred[], pred[]) tuple(cmp_lt_pos, cmp_lt_zero, cmp_neg_lt)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(
                                        hlo_string, HloModuleConfig{}));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  for (const HloInstruction* cmp : root->operands()) {
    absl::flat_hash_map<const HloInstruction*, Range> known_ranges;
    Range range = RecursivelyIdentifyRange(cmp, known_ranges);
    EXPECT_TRUE(range.IsEmpty()) << cmp->ToString();
    EXPECT_FALSE(range.IsBounded()) << cmp->ToString();
    EXPECT_FALSE(range.IsSingleValue()) << cmp->ToString();
  }
}

TEST_F(ValueRangeTest, SelectWithUnknownConditionReturnsEmptyRange) {
  constexpr absl::string_view hlo_string = R"hlo(
  HloModule module

  ENTRY entry {
    p0 = s32[] parameter(0)
    c5 = s32[] constant(5)
    lt = pred[] compare(p0, c5), direction=LT
    c0 = s32[] constant(0)
    c4 = s32[] constant(4)
    ROOT slct = s32[] select(lt, c0, c4)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(
                                        hlo_string, HloModuleConfig{}));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  absl::flat_hash_map<const HloInstruction*, Range> known_ranges;
  Range range = RecursivelyIdentifyRange(root, known_ranges);
  EXPECT_TRUE(range.IsEmpty());
  EXPECT_FALSE(range.IsBounded());
  EXPECT_FALSE(range.IsSingleValue());
}

TEST_F(ValueRangeTest, MultiplyValueWithNegativeConstant) {
  constexpr absl::string_view hlo_string = R"hlo(
  HloModule module

  ENTRY entry {
    c0 = s32[] constant(-1024)
    p0 = s32[] parameter(0)
    ROOT %a = s32[] multiply(p0, c0)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(
                                        hlo_string, HloModuleConfig{}));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* p0 = root->operand(0);
  absl::flat_hash_map<const HloInstruction*, Range> fs;
  fs.insert(std::make_pair(
      p0, Range{/*min=*/ConstantValue::GetSigned(2, /*bitwidth=*/32),
                /*max=*/ConstantValue::GetSigned(32, /*bitwidth=*/32),
                /*step=*/ConstantValue::GetSigned(2, /*bitwidth=*/32),
                /*is_linear=*/true}));
  Range range = RecursivelyIdentifyRange(root, fs);
  EXPECT_FALSE(range.IsEmpty());
  EXPECT_FALSE(range.IsSingleValue());
  EXPECT_TRUE(range.IsLinear());
  EXPECT_EQ(range.min().GetSignedValue(), -32 * 1024);
  EXPECT_EQ(range.max()->GetSignedValue(), -2 * 1024);
  EXPECT_EQ(range.step()->GetSignedValue(), 2 * 1024);

  absl::flat_hash_map<const HloInstruction*, Range> unbounded_fs;
  unbounded_fs.insert(std::make_pair(
      p0, Range{/*min=*/ConstantValue::GetSigned(2, /*bitwidth=*/32),
                /*max=*/std::nullopt,
                /*step=*/ConstantValue::GetSigned(2, /*bitwidth=*/32),
                /*is_linear=*/true}));
  Range unbounded_range = RecursivelyIdentifyRange(root, unbounded_fs);
  EXPECT_TRUE(unbounded_range.IsEmpty());

  absl::flat_hash_map<const HloInstruction*, Range> wrapped_fs;
  wrapped_fs.insert(std::make_pair(
      p0, Range{/*min=*/ConstantValue::GetSigned(0, /*bitwidth=*/32),
                /*max=*/ConstantValue::GetSigned(1 << 22, /*bitwidth=*/32),
                /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/32),
                /*is_linear=*/true}));
  Range wrapped_range = RecursivelyIdentifyRange(root, wrapped_fs);
  EXPECT_TRUE(wrapped_range.IsEmpty());
}

TEST_F(ValueRangeTest, CompareWithUnboundedOperandReturnsEmptyRange) {
  constexpr absl::string_view kHlo = R"hlo(
  HloModule module
  ENTRY entry {
    index = s32[] parameter(0)
    zero = s32[] constant(0)
    lt_zero = pred[] compare(index, zero), direction=LT
    gt_zero = pred[] compare(zero, index), direction=LT
    shifted = s32[] add(index, s32[] constant(255))
    norm = s32[] select(lt_zero, shifted, index)
    ROOT out = (pred[], pred[], s32[]) tuple(lt_zero, gt_zero, norm)
  })hlo";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kHlo, HloModuleConfig{}));
  auto* entry = module->entry_computation();
  absl::flat_hash_map<const HloInstruction*, Range> known_ranges = {
      {entry->parameter_instruction(0),
       Range{ConstantValue::GetSigned(0x3FFFFF80, 32), std::nullopt,
             ConstantValue::GetSigned(0x40000000, 64), /*is_linear=*/true}}};
  for (const HloInstruction* operand : entry->root_instruction()->operands()) {
    EXPECT_TRUE(RecursivelyIdentifyRange(operand, known_ranges).IsEmpty());
  }
}

TEST_F(ValueRangeTest, AddAndSubtractEndpointUnderflowReturnsEmptyRange) {
  constexpr absl::string_view hlo_string = R"hlo(
  HloModule module

  ENTRY entry {
    p0 = s32[] parameter(0)
    c3 = s32[] constant(3)
    sub = s32[] subtract(p0, c3)
    cmul = s32[] constant(715827882)
    mul = s32[] multiply(sub, cmul)
    c2 = s32[] constant(2)
    lhs = s32[] add(mul, c2)
    add_underflow = s32[] add(lhs, lhs)
    neg_lhs = s32[] negate(lhs)
    sub_underflow = s32[] subtract(lhs, neg_lhs)
    p1 = s32[] parameter(1)
    neg_min = s32[] negate(p1)
    c_min = s32[] constant(-2147483648)
    neg_const_min = s32[] negate(c_min)
    p2 = s32[] parameter(2)
    sub_unbounded = s32[] subtract(p2, p2)
    p3 = s32[] parameter(3)
    sub_unbounded_bounded_underflow = s32[] subtract(p3, lhs)
    p4 = s32[] parameter(4)
    p5 = s32[] parameter(5)
    add_max_overflow = s32[] add(p4, p5)
    p6 = s32[] parameter(6)
    p7 = s32[] parameter(7)
    add_unbounded_bounded_overflow = s32[] add(p6, p7)
    add_bounded_unbounded_overflow = s32[] add(p7, p6)
    p8 = s32[] parameter(8)
    sub_unbounded_bounded_overflow = s32[] subtract(p6, p8)
    p9 = s32[] parameter(9)
    sub_max_overflow = s32[] subtract(p4, p9)
    c_five = s32[] constant(5)
    neg_const_five = s32[] negate(c_five)
    ROOT out = (s32[], s32[], s32[], s32[], s32[], s32[], s32[], s32[], s32[],
                s32[], s32[], s32[]) tuple(
        add_underflow, sub_underflow, neg_min, neg_const_min, sub_unbounded,
        sub_unbounded_bounded_underflow, add_max_overflow,
        add_unbounded_bounded_overflow, add_bounded_unbounded_overflow,
        sub_unbounded_bounded_overflow, sub_max_overflow, neg_const_five)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* p0 =
      module->entry_computation()->parameter_instruction(0);
  const HloInstruction* p1 =
      module->entry_computation()->parameter_instruction(1);
  const HloInstruction* p2 =
      module->entry_computation()->parameter_instruction(2);
  const HloInstruction* p3 =
      module->entry_computation()->parameter_instruction(3);
  const HloInstruction* p4 =
      module->entry_computation()->parameter_instruction(4);
  const HloInstruction* p5 =
      module->entry_computation()->parameter_instruction(5);
  const HloInstruction* p6 =
      module->entry_computation()->parameter_instruction(6);
  const HloInstruction* p7 =
      module->entry_computation()->parameter_instruction(7);
  const HloInstruction* p8 =
      module->entry_computation()->parameter_instruction(8);
  const HloInstruction* p9 =
      module->entry_computation()->parameter_instruction(9);
  absl::flat_hash_map<const HloInstruction*, Range> known_ranges;
  known_ranges.insert(std::make_pair(
      p0, Range{/*min=*/ConstantValue::GetSigned(0, /*bitwidth=*/32),
                /*max=*/ConstantValue::GetSigned(4, /*bitwidth=*/32),
                /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/32),
                /*is_linear=*/true}));
  known_ranges.insert(std::make_pair(
      p1,
      Range{/*min=*/ConstantValue::GetSigned(-2147483648LL, /*bitwidth=*/32),
            /*max=*/ConstantValue::GetSigned(0, /*bitwidth=*/32),
            /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/32),
            /*is_linear=*/true}));
  known_ranges.insert(std::make_pair(
      p2, Range{/*min=*/ConstantValue::GetSigned(0, /*bitwidth=*/32),
                /*max=*/std::nullopt,
                /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/32),
                /*is_linear=*/true}));
  known_ranges.insert(std::make_pair(
      p3, Range{/*min=*/ConstantValue::GetSigned(-1500000000, /*bitwidth=*/32),
                /*max=*/std::nullopt,
                /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/32),
                /*is_linear=*/true}));
  known_ranges.insert(std::make_pair(
      p4, Range{/*min=*/ConstantValue::GetSigned(-2147483640, /*bitwidth=*/32),
                /*max=*/ConstantValue::GetSigned(2000000000, /*bitwidth=*/32),
                /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/32),
                /*is_linear=*/true}));
  known_ranges.insert(std::make_pair(
      p5, Range{/*min=*/ConstantValue::GetSigned(-5, /*bitwidth=*/32),
                /*max=*/ConstantValue::GetSigned(1000000000, /*bitwidth=*/32),
                /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/32),
                /*is_linear=*/true}));
  known_ranges.insert(std::make_pair(
      p6, Range{/*min=*/ConstantValue::GetSigned(2147483640, /*bitwidth=*/32),
                /*max=*/std::nullopt,
                /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/32),
                /*is_linear=*/true}));
  known_ranges.insert(std::make_pair(
      p7, Range{/*min=*/ConstantValue::GetSigned(0, /*bitwidth=*/32),
                /*max=*/ConstantValue::GetSigned(10, /*bitwidth=*/32),
                /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/32),
                /*is_linear=*/true}));
  known_ranges.insert(std::make_pair(
      p8, Range{/*min=*/ConstantValue::GetSigned(-10, /*bitwidth=*/32),
                /*max=*/ConstantValue::GetSigned(0, /*bitwidth=*/32),
                /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/32),
                /*is_linear=*/true}));
  known_ranges.insert(std::make_pair(
      p9, Range{/*min=*/ConstantValue::GetSigned(-200000000, /*bitwidth=*/32),
                /*max=*/ConstantValue::GetSigned(0, /*bitwidth=*/32),
                /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/32),
                /*is_linear=*/true}));
  for (int64_t i = 0; i < root->operand_count() - 1; ++i) {
    const HloInstruction* op = root->operand(i);
    absl::flat_hash_map<const HloInstruction*, Range> ranges = known_ranges;
    Range range = RecursivelyIdentifyRange(op, ranges);
    EXPECT_TRUE(range.IsEmpty())
        << op->ToString() << " -> " << range.ToString();
  }
  absl::flat_hash_map<const HloInstruction*, Range> neg_ranges = known_ranges;
  Range neg_range = RecursivelyIdentifyRange(
      root->operand(root->operand_count() - 1), neg_ranges);
  ASSERT_FALSE(neg_range.IsEmpty());
  EXPECT_TRUE(neg_range.IsSingleValue());
  EXPECT_EQ(neg_range.min(), ConstantValue::GetSigned(-5, 32));
  EXPECT_EQ(neg_range.step(), ConstantValue::GetOne(1, /*is_signed=*/false));
}

TEST_F(ValueRangeTest, Normalizes64BitSeededEndpointsToInstructionType) {
  constexpr absl::string_view hlo_string = R"hlo(
  HloModule module

  ENTRY entry {
    p_s32_min = s32[] parameter(0)
    neg_s32 = s32[] negate(p_s32_min)
    p_s32_large = s32[] parameter(1)
    add_s32_overflow = s32[] add(p_s32_large, p_s32_large)
    p_u32 = u32[] parameter(2)
    c2_u32 = u32[] constant(2)
    mul_u32_valid = u32[] multiply(p_u32, c2_u32)
    p_s32_bad_max = s32[] parameter(3)
    c1_s32 = s32[] constant(1)
    add_s32_bad_max = s32[] add(p_s32_bad_max, c1_s32)
    p_u32_bad_min = u32[] parameter(4)
    add_u32_bad_min = u32[] add(p_u32_bad_min, c2_u32)
    ROOT out = (s32[], s32[], u32[], s32[], u32[]) tuple(
        neg_s32, add_s32_overflow, mul_u32_valid, add_s32_bad_max,
        add_u32_bad_min)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnUnverifiedModule(hlo_string, HloModuleConfig{}));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* root = entry->root_instruction();
  absl::flat_hash_map<const HloInstruction*, Range> known_ranges;
  known_ranges.emplace(
      entry->parameter_instruction(0),
      Range{/*min=*/ConstantValue::GetSigned(-2147483648LL, /*bitwidth=*/64),
            /*max=*/ConstantValue::GetSigned(0, /*bitwidth=*/64),
            /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/64),
            /*is_linear=*/true});
  known_ranges.emplace(
      entry->parameter_instruction(1),
      Range{/*min=*/ConstantValue::GetSigned(1500000000LL, /*bitwidth=*/64),
            /*max=*/ConstantValue::GetSigned(2000000000LL, /*bitwidth=*/64),
            /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/64),
            /*is_linear=*/true});
  known_ranges.emplace(
      entry->parameter_instruction(2),
      Range{/*min=*/ConstantValue::GetSigned(0, /*bitwidth=*/64),
            /*max=*/ConstantValue::GetSigned(10, /*bitwidth=*/64),
            /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/64),
            /*is_linear=*/true});
  known_ranges.emplace(
      entry->parameter_instruction(3),
      Range{/*min=*/ConstantValue::GetSigned(0, /*bitwidth=*/64),
            /*max=*/ConstantValue::GetSigned(3000000000LL, /*bitwidth=*/64),
            /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/64),
            /*is_linear=*/true});
  known_ranges.emplace(
      entry->parameter_instruction(4),
      Range{/*min=*/ConstantValue::GetSigned(-1, /*bitwidth=*/64),
            /*max=*/ConstantValue::GetSigned(5, /*bitwidth=*/64),
            /*step=*/ConstantValue::GetSigned(1, /*bitwidth=*/64),
            /*is_linear=*/true});

  EXPECT_TRUE(
      RecursivelyIdentifyRange(root->operand(0), known_ranges).IsEmpty());
  EXPECT_TRUE(
      RecursivelyIdentifyRange(root->operand(1), known_ranges).IsEmpty());
  Range mul_range = RecursivelyIdentifyRange(root->operand(2), known_ranges);
  ASSERT_FALSE(mul_range.IsEmpty());
  ASSERT_TRUE(mul_range.IsBounded());
  EXPECT_EQ(mul_range.min(), ConstantValue::GetUnsigned(0, 32));
  EXPECT_EQ(*mul_range.max(), ConstantValue::GetUnsigned(20, 32));
  EXPECT_TRUE(
      RecursivelyIdentifyRange(root->operand(3), known_ranges).IsEmpty());
  EXPECT_TRUE(
      RecursivelyIdentifyRange(root->operand(4), known_ranges).IsEmpty());
}

TEST_F(ValueRangeTest, UnboundedRangeArithmeticChecksTypeMaxOverflow) {
  constexpr absl::string_view kHlo = R"hlo(
  HloModule module

  ENTRY entry {
    p_near_max = s32[] parameter(0)
    p_zero_to_ten = s32[] parameter(1)
    p_unb_zero = s32[] parameter(2)
    p_neg_ten_to_zero = s32[] parameter(3)
    p_hundred_unb = s32[] parameter(4)
    p_u32_unb = u32[] parameter(5)
    p_u32_zero_one = u32[] parameter(6)
    p_u8_ten_unb = u8[] parameter(7)
    p_u8_four_unb = u8[] parameter(8)
    p_u8_zero_five = u8[] parameter(9)
    p_s8_unb = s8[] parameter(10)
    p_s8_zero_one = s8[] parameter(11)
    p_s8_neg_five_zero = s8[] parameter(12)
    p_s64_unb = s64[] parameter(13)
    p_s64_zero_one = s64[] parameter(14)

    add_unb_bounded_wrap = s32[] add(p_near_max, p_zero_to_ten)
    add_bounded_unb_wrap = s32[] add(p_zero_to_ten, p_near_max)
    add_unb_unb_wrap = s32[] add(p_unb_zero, p_unb_zero)
    sub_unb_neg_wrap = s32[] subtract(p_near_max, p_neg_ten_to_zero)
    sub_zero_unb_neg_wrap = s32[] subtract(p_unb_zero, p_neg_ten_to_zero)
    c2_s32 = s32[] constant(2)
    mul_unb_two_wrap = s32[] multiply(p_unb_zero, c2_s32)
    add_u32_wrap = u32[] add(p_u32_unb, p_u32_zero_one)
    sub_u8_underflow = u8[] subtract(p_u8_four_unb, p_u8_zero_five)
    add_s8_wrap = s8[] add(p_s8_unb, p_s8_zero_one)
    add_s64_wrap = s64[] add(p_s64_unb, p_s64_zero_one)

    add_s32_valid = s32[] add(p_hundred_unb, p_neg_ten_to_zero)
    add_s32_valid_comm = s32[] add(p_neg_ten_to_zero, p_hundred_unb)
    c1_s32 = s32[] constant(1)
    mul_s32_one_valid = s32[] multiply(p_hundred_unb, c1_s32)
    c0_u32 = u32[] constant(0)
    add_u32_zero_valid = u32[] add(p_u32_unb, c0_u32)
    sub_u8_valid = u8[] subtract(p_u8_ten_unb, p_u8_zero_five)
    add_s8_valid = s8[] add(p_s8_unb, p_s8_neg_five_zero)
    sub_s64_valid = s64[] subtract(p_s64_unb, p_s64_zero_one)

    ROOT out = (s32[], s32[], s32[], s32[], s32[], s32[], u32[], u8[], s8[],
                s64[], s32[], s32[], s32[], u32[], u8[], s8[], s64[]) tuple(
        add_unb_bounded_wrap, add_bounded_unb_wrap, add_unb_unb_wrap,
        sub_unb_neg_wrap, sub_zero_unb_neg_wrap, mul_unb_two_wrap,
        add_u32_wrap, sub_u8_underflow, add_s8_wrap, add_s64_wrap,
        add_s32_valid, add_s32_valid_comm, mul_s32_one_valid,
        add_u32_zero_valid, sub_u8_valid, add_s8_valid, sub_s64_valid)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo, HloModuleConfig{}));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* root = entry->root_instruction();
  absl::flat_hash_map<const HloInstruction*, Range> known_ranges = {
      {entry->parameter_instruction(0),
       Range{ConstantValue::GetSigned(2147483630, 32), std::nullopt,
             ConstantValue::GetSigned(1, 32), /*is_linear=*/true}},
      {entry->parameter_instruction(1),
       Range{ConstantValue::GetSigned(0, 32), ConstantValue::GetSigned(10, 32),
             ConstantValue::GetSigned(1, 32), /*is_linear=*/true}},
      {entry->parameter_instruction(2),
       Range{ConstantValue::GetSigned(0, 32), std::nullopt,
             ConstantValue::GetSigned(1, 32), /*is_linear=*/true}},
      {entry->parameter_instruction(3),
       Range{ConstantValue::GetSigned(-10, 32), ConstantValue::GetSigned(0, 32),
             ConstantValue::GetSigned(1, 32), /*is_linear=*/true}},
      {entry->parameter_instruction(4),
       Range{ConstantValue::GetSigned(100, 32), std::nullopt,
             ConstantValue::GetSigned(1, 32), /*is_linear=*/true}},
      {entry->parameter_instruction(5),
       Range{ConstantValue::GetUnsigned(0, 32), std::nullopt,
             ConstantValue::GetUnsigned(1, 32), /*is_linear=*/true}},
      {entry->parameter_instruction(6),
       Range{ConstantValue::GetUnsigned(0, 32),
             ConstantValue::GetUnsigned(1, 32),
             ConstantValue::GetUnsigned(1, 32), /*is_linear=*/true}},
      {entry->parameter_instruction(7),
       Range{ConstantValue::GetUnsigned(10, 8), std::nullopt,
             ConstantValue::GetUnsigned(1, 8), /*is_linear=*/true}},
      {entry->parameter_instruction(8),
       Range{ConstantValue::GetUnsigned(4, 8), std::nullopt,
             ConstantValue::GetUnsigned(1, 8), /*is_linear=*/true}},
      {entry->parameter_instruction(9),
       Range{ConstantValue::GetUnsigned(0, 8), ConstantValue::GetUnsigned(5, 8),
             ConstantValue::GetUnsigned(1, 8), /*is_linear=*/true}},
      {entry->parameter_instruction(10),
       Range{ConstantValue::GetSigned(10, 8), std::nullopt,
             ConstantValue::GetSigned(1, 8), /*is_linear=*/true}},
      {entry->parameter_instruction(11),
       Range{ConstantValue::GetSigned(0, 8), ConstantValue::GetSigned(1, 8),
             ConstantValue::GetSigned(1, 8), /*is_linear=*/true}},
      {entry->parameter_instruction(12),
       Range{ConstantValue::GetSigned(-5, 8), ConstantValue::GetSigned(0, 8),
             ConstantValue::GetSigned(1, 8), /*is_linear=*/true}},
      {entry->parameter_instruction(13),
       Range{ConstantValue::GetSigned(10, 64), std::nullopt,
             ConstantValue::GetSigned(1, 64), /*is_linear=*/true}},
      {entry->parameter_instruction(14),
       Range{ConstantValue::GetSigned(0, 64), ConstantValue::GetSigned(1, 64),
             ConstantValue::GetSigned(1, 64), /*is_linear=*/true}},
  };
  for (int64_t i = 0; i < 10; ++i) {
    absl::flat_hash_map<const HloInstruction*, Range> ranges = known_ranges;
    Range range = RecursivelyIdentifyRange(root->operand(i), ranges);
    EXPECT_TRUE(range.IsEmpty())
        << root->operand(i)->ToString() << " -> " << range.ToString();
  }
  const ConstantValue kExpectedMins[] = {
      ConstantValue::GetSigned(90, 32),  ConstantValue::GetSigned(90, 32),
      ConstantValue::GetSigned(100, 32), ConstantValue::GetUnsigned(0, 32),
      ConstantValue::GetUnsigned(5, 8),  ConstantValue::GetSigned(5, 8),
      ConstantValue::GetSigned(9, 64),
  };
  for (int64_t i = 0; i < 7; ++i) {
    absl::flat_hash_map<const HloInstruction*, Range> ranges = known_ranges;
    Range range = RecursivelyIdentifyRange(root->operand(10 + i), ranges);
    ASSERT_FALSE(range.IsEmpty()) << root->operand(10 + i)->ToString();
    EXPECT_FALSE(range.IsBounded()) << root->operand(10 + i)->ToString();
    EXPECT_EQ(range.min(), kExpectedMins[i])
        << root->operand(10 + i)->ToString();
  }
}

TEST_F(ValueRangeTest, RejectsInvertedOperandRanges) {
  constexpr absl::string_view kHlo = R"hlo(
  HloModule module

  ENTRY entry {
    p_s32_inv = s32[] parameter(0)
    p_s32_sign_inv = s32[] parameter(1)
    p_u32_inv = u32[] parameter(2)
    p_s32_seeded_inv = s32[] parameter(3)
    c1_s32 = s32[] constant(1)
    c2_s32 = s32[] constant(2)
    c1_u32 = u32[] constant(1)

    add_inv = s32[] add(p_s32_inv, c1_s32)
    sub_inv = s32[] subtract(p_s32_inv, c1_s32)
    mul_inv = s32[] multiply(p_s32_inv, c2_s32)
    neg_inv = s32[] negate(p_s32_inv)
    add_sign_inv = s32[] add(p_s32_sign_inv, c1_s32)
    add_u32_inv = u32[] add(p_u32_inv, c1_u32)
    sub_u32_inv = u32[] subtract(p_u32_inv, c1_u32)
    add_seeded_inv = s32[] add(p_s32_seeded_inv, c1_s32)

    ROOT out = (s32[], s32[], s32[], s32[], s32[], u32[], u32[], s32[]) tuple(
        add_inv, sub_inv, mul_inv, neg_inv, add_sign_inv, add_u32_inv,
        sub_u32_inv, add_seeded_inv)
  }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHlo, HloModuleConfig{}));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* root = entry->root_instruction();
  absl::flat_hash_map<const HloInstruction*, Range> known_ranges = {
      {entry->parameter_instruction(0),
       Range{ConstantValue::GetSigned(5, 32), ConstantValue::GetSigned(2, 32),
             ConstantValue::GetSigned(1, 32), /*is_linear=*/true}},
      {entry->parameter_instruction(1),
       Range{ConstantValue::GetSigned(10, 32), ConstantValue::GetSigned(-5, 32),
             ConstantValue::GetSigned(1, 32), /*is_linear=*/true}},
      {entry->parameter_instruction(2),
       Range{ConstantValue::GetUnsigned(0xFFFFFFF0u, 32),
             ConstantValue::GetUnsigned(10, 32),
             ConstantValue::GetUnsigned(1, 32), /*is_linear=*/true}},
      {entry->parameter_instruction(3),
       Range{ConstantValue::GetSigned(5, 64), ConstantValue::GetSigned(2, 64),
             ConstantValue::GetSigned(1, 64), /*is_linear=*/true}},
  };
  for (const HloInstruction* op : root->operands()) {
    absl::flat_hash_map<const HloInstruction*, Range> ranges = known_ranges;
    Range range = RecursivelyIdentifyRange(op, ranges);
    EXPECT_TRUE(range.IsEmpty())
        << op->ToString() << " -> " << range.ToString();
  }
}

}  // namespace
}  // namespace xla
