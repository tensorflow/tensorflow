/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/cpu/transforms/cpu_multi_output_fusion.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_matchers.h"

namespace op = xla::testing::opcode_matchers;

namespace xla::cpu {
namespace {

class MultiOutputFusionTest : public HloHardwareIndependentTestBase {
 protected:
  AliasInfo alias_info_;
};

TEST_F(MultiOutputFusionTest, TrivialReusedInput) {
  // The current implementation of the multi-output fusion pass only fuses when
  // one of the instructions is a fusion.
  // TODO(willfroom): Fix this to enable fusing of two un-fused instructions.
  static constexpr absl::string_view kTrivialReusedInput = R"(
    HloModule module

    %add_fn {
      %arg0 = f32[100] parameter(0)
      %arg1 = f32[100] parameter(1)
      ROOT %add = f32[100] add(%arg0, %arg1)
    }


    ENTRY %main (arg0: f32[100], arg1: f32[100]) -> (f32[100], f32[100]) {
      %arg0 = f32[100] parameter(0)
      %arg1 = f32[100] parameter(1)
      %double = f32[100] fusion(%arg0, %arg1), kind=kLoop, calls=%add_fn
      %square = f32[100] multiply(%arg0, %arg1)
      ROOT %result = (f32[100], f32[100]) tuple(%double, %square)
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnVerifiedModule(kTrivialReusedInput));
  ASSERT_OK_AND_ASSIGN(
      bool changed, CpuMultiOutputFusion(&alias_info_).Run(hlo_module.get()));
  EXPECT_TRUE(changed);
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_THAT(entry_computation->instructions(),
              ::testing::Contains(op::Fusion()).Times(1));
  auto fusion_match = op::Fusion(op::Parameter(0), op::Parameter(1));
  EXPECT_THAT(entry_computation->root_instruction(),
              op::Tuple(op::GetTupleElement(fusion_match),
                        op::GetTupleElement(fusion_match)));
}

// Regression test for the scan-body fusion gate in
// InstructionFusion::ShouldFuseIntoMultiOutput.
TEST_F(MultiOutputFusionTest, DoesNotFuseInsideScanBody) {
  static constexpr absl::string_view kHloModule = R"(
    HloModule module

    %scan_body {
      %carry = f32[] parameter(0)
      %input = f32[] parameter(1)
      %abs1 = f32[] abs(%input)
      %mul1 = f32[] multiply(%abs1, %abs1)
      %mul2 = f32[] multiply(%abs1, %carry)
      %next = f32[] add(%mul1, %mul2)
      ROOT %t = (f32[], f32[]) tuple(%next, %next)
    }

    ENTRY %main (input: f32[128], init: f32[]) -> (f32[128], f32[]) {
      %input = f32[128]{0} parameter(0)
      %init = f32[] parameter(1)
      ROOT %scan = (f32[128]{0}, f32[]) scan(%input, %init), dimensions={0},
          num_carries=1, is_reverse=false, to_apply=%scan_body,
          is_associative=true
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(
      bool changed, CpuMultiOutputFusion(&alias_info_).Run(hlo_module.get()));
  EXPECT_FALSE(changed) << hlo_module->ToString();

  // Locate the scan body and verify it stays flat (no kFusion instructions).
  HloComputation* body = nullptr;
  for (HloComputation* c : hlo_module->MakeNonfusionComputations()) {
    if (c->name() == "scan_body") {
      body = c;
      break;
    }
  }
  ASSERT_NE(body, nullptr) << "Scan body computation not found";
  for (const HloInstruction* instr : body->instructions()) {
    EXPECT_NE(instr->opcode(), HloOpcode::kFusion)
        << "Found a kFusion inside a scan body: " << instr->ToString();
  }
}

TEST_F(MultiOutputFusionTest, DoesNotFuseInsideSortComparator) {
  static constexpr absl::string_view kHloModule = R"(
    HloModule module

    %cmp {
      %a = f32[] parameter(0)
      %b = f32[] parameter(1)
      %abs_a = f32[] abs(%a)
      %abs_b = f32[] abs(%b)
      %sum_a = f32[] add(%abs_a, %abs_a)
      %sum_b = f32[] add(%abs_b, %abs_b)
      ROOT %lt = pred[] compare(%sum_a, %sum_b), direction=LT
    }

    ENTRY %main (input: f32[128]) -> f32[128] {
      %input = f32[128]{0} parameter(0)
      ROOT %sorted = f32[128]{0} sort(%input), dimensions={0}, to_apply=%cmp
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(
      bool changed, CpuMultiOutputFusion(&alias_info_).Run(hlo_module.get()));
  EXPECT_FALSE(changed) << hlo_module->ToString();

  HloComputation* body = nullptr;
  for (HloComputation* c : hlo_module->MakeNonfusionComputations()) {
    if (c->name() == "cmp") {
      body = c;
      break;
    }
  }
  ASSERT_NE(body, nullptr) << "Sort comparator computation not found";
  for (const HloInstruction* instr : body->instructions()) {
    EXPECT_NE(instr->opcode(), HloOpcode::kFusion)
        << "Found a kFusion inside a sort comparator: " << instr->ToString();
  }
}

// Regression test for https://github.com/openxla/xla/issues/47367: merging
// scatter fusions creates a tuple-rooted fusion that bypasses the dedicated
// scatter emitter and crashes the loop emitter's indexing analysis.
TEST_F(MultiOutputFusionTest, DoesNotFuseScatterFusions) {
  static constexpr absl::string_view kHloModule = R"(
    HloModule module

    %add_a {
      %a = f32[] parameter(0)
      %b = f32[] parameter(1)
      ROOT %add = f32[] add(%a, %b)
    }

    %add_b {
      %a = f32[] parameter(0)
      %b = f32[] parameter(1)
      ROOT %add = f32[] add(%a, %b)
    }

    %scatter_a {
      %operand = f32[10,5] parameter(0)
      %indices = s32[24,1] parameter(1)
      %updates = f32[24,2,3] parameter(2)
      ROOT %scatter = f32[10,5] scatter(%operand, %indices, %updates),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=%add_a
    }

    %scatter_b {
      %operand = f32[10,5] parameter(0)
      %indices = s32[24,1] parameter(1)
      %updates = f32[24,2,3] parameter(2)
      ROOT %scatter = f32[10,5] scatter(%operand, %indices, %updates),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=%add_b
    }

    ENTRY %main {
      %arg0 = f32[10,5] parameter(0)
      %arg1 = f32[10,5] parameter(1)
      %indices = s32[24,1] parameter(2)
      %updates = f32[24,2,3] parameter(3)
      %scatter0 = f32[10,5] fusion(%arg0, %indices, %updates), kind=kLoop,
        calls=%scatter_a
      %scatter1 = f32[10,5] fusion(%arg1, %indices, %updates), kind=kLoop,
        calls=%scatter_b
      ROOT %sum = f32[10,5] add(%scatter0, %scatter1)
    }
  )";

  TF_ASSERT_OK_AND_ASSIGN(auto hlo_module,
                          ParseAndReturnVerifiedModule(kHloModule));
  TF_ASSERT_OK_AND_ASSIGN(
      bool changed, CpuMultiOutputFusion(&alias_info_).Run(hlo_module.get()));
  EXPECT_FALSE(changed) << hlo_module->ToString();
  int num_scatter_fusions = 0;
  for (const HloInstruction* instr :
       hlo_module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kFusion) {
      EXPECT_NE(instr->fused_expression_root()->opcode(), HloOpcode::kTuple)
          << "Scatter fusions must not be merged into a multi-output fusion: "
          << instr->ToString();
      num_scatter_fusions +=
          instr->fused_expression_root()->opcode() == HloOpcode::kScatter;
    }
  }
  EXPECT_EQ(num_scatter_fusions, 2);
}

TEST_F(MultiOutputFusionTest, DoesNotFuseInsideControlFlowNestedInMapBody) {
  static constexpr absl::string_view kHloModule = R"(
    HloModule module

    %add_fn {
      %a = f32[] parameter(0)
      %b = f32[] parameter(1)
      ROOT %add = f32[] add(%a, %b)
    }

    %while_cond {
      %s = (f32[], f32[]) parameter(0)
      %a = f32[] get-tuple-element(%s), index=0
      %limit = f32[] constant(10)
      ROOT %cmp = pred[] compare(%a, %limit), direction=LT
    }

    %while_body {
      %s = (f32[], f32[]) parameter(0)
      %a = f32[] get-tuple-element(%s), index=0
      %b = f32[] get-tuple-element(%s), index=1
      %double = f32[] fusion(%a, %b), kind=kLoop, calls=%add_fn
      %square = f32[] multiply(%a, %b)
      ROOT %next = (f32[], f32[]) tuple(%double, %square)
    }

    %mapper {
      %x = f32[] parameter(0)
      %init = (f32[], f32[]) tuple(%x, %x)
      %loop = (f32[], f32[]) while(%init),
          condition=%while_cond, body=%while_body
      %r0 = f32[] get-tuple-element(%loop), index=0
      %r1 = f32[] get-tuple-element(%loop), index=1
      ROOT %sum = f32[] add(%r0, %r1)
    }

    ENTRY %main {
      %input = f32[128]{0} parameter(0)
      ROOT %mapped = f32[128]{0} map(%input), dimensions={0}, to_apply=%mapper
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK_AND_ASSIGN(
      bool changed, CpuMultiOutputFusion(&alias_info_).Run(hlo_module.get()));
  EXPECT_FALSE(changed) << hlo_module->ToString();
}

}  // namespace
}  // namespace xla::cpu
