/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/hlo/transforms/expanders/shuffle_expander.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_matchers.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ShuffleExpanderTest = HloHardwareIndependentTestBase;
namespace m = testing::opcode_matchers;
using ::testing::ElementsAre;
using ::testing::IsEmpty;

TEST_F(ShuffleExpanderTest, ExpandsRotate1D) {
  const char* hlo_string = R"(
HloModule shuffle_module

ENTRY main {
  p0 = f32[4]{0} parameter(0)
  ROOT shuffle = f32[4]{0} shuffle(p0), dimensions={0}, mode=rotate, shifts={1}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  ShuffleExpander expander;
  EXPECT_THAT(expander.Run(module.get()), IsOkAndHolds(true));

  HloInstruction* p0 = module->entry_computation()->parameter_instruction(0);
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, m::Concatenate(m::Slice(m::Parameter(0)),
                                   m::Slice(m::Parameter(0))));
  EXPECT_EQ(root->concatenate_dimension(), 0);

  auto* slice0 = Cast<HloSliceInstruction>(root->operand(0));
  auto* slice1 = Cast<HloSliceInstruction>(root->operand(1));

  EXPECT_EQ(slice0->operand(0), p0);
  EXPECT_THAT(slice0->slice_starts(), ElementsAre(1));
  EXPECT_THAT(slice0->slice_limits(), ElementsAre(4));
  EXPECT_THAT(slice0->slice_strides(), ElementsAre(1));

  EXPECT_EQ(slice1->operand(0), p0);
  EXPECT_THAT(slice1->slice_starts(), ElementsAre(0));
  EXPECT_THAT(slice1->slice_limits(), ElementsAre(1));
  EXPECT_THAT(slice1->slice_strides(), ElementsAre(1));
}

TEST_F(ShuffleExpanderTest, ExpandsRotate2D) {
  const char* hlo_string = R"(
HloModule shuffle_module

ENTRY main {
  p0 = f32[2,3]{1,0} parameter(0)
  ROOT shuffle = f32[2,3]{1,0} shuffle(p0), dimensions={0,1}, mode=rotate, shifts={1,2}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ShuffleExpander expander;
  EXPECT_THAT(expander.Run(module.get()), IsOkAndHolds(true));

  HloInstruction* p0 = module->entry_computation()->parameter_instruction(0);
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, m::Concatenate(
                        m::Slice(m::Concatenate(m::Slice(m::Parameter(0)),
                                                m::Slice(m::Parameter(0)))),
                        m::Slice(m::Concatenate(m::Slice(m::Parameter(0)),
                                                m::Slice(m::Parameter(0))))));
  EXPECT_EQ(root->concatenate_dimension(), 1);

  // The rotation of dimension 0 by 1.
  auto* dim0_rotate =
      Cast<HloConcatenateInstruction>(root->operand(0)->operand(0));
  EXPECT_EQ(root->operand(1)->operand(0), dim0_rotate);
  EXPECT_EQ(dim0_rotate->concatenate_dimension(), 0);

  auto* dim0_slice0 = Cast<HloSliceInstruction>(dim0_rotate->operand(0));
  auto* dim0_slice1 = Cast<HloSliceInstruction>(dim0_rotate->operand(1));

  EXPECT_EQ(dim0_slice0->operand(0), p0);
  EXPECT_THAT(dim0_slice0->slice_starts(), ElementsAre(1, 0));
  EXPECT_THAT(dim0_slice0->slice_limits(), ElementsAre(2, 3));
  EXPECT_THAT(dim0_slice0->slice_strides(), ElementsAre(1, 1));

  EXPECT_EQ(dim0_slice1->operand(0), p0);
  EXPECT_THAT(dim0_slice1->slice_starts(), ElementsAre(0, 0));
  EXPECT_THAT(dim0_slice1->slice_limits(), ElementsAre(1, 3));
  EXPECT_THAT(dim0_slice1->slice_strides(), ElementsAre(1, 1));

  // The rotation of dimension 1 by 2.
  auto* dim1_slice0 = Cast<HloSliceInstruction>(root->operand(0));
  auto* dim1_slice1 = Cast<HloSliceInstruction>(root->operand(1));

  EXPECT_THAT(dim1_slice0->slice_starts(), ElementsAre(0, 2));
  EXPECT_THAT(dim1_slice0->slice_limits(), ElementsAre(2, 3));
  EXPECT_THAT(dim1_slice0->slice_strides(), ElementsAre(1, 1));

  EXPECT_THAT(dim1_slice1->slice_starts(), ElementsAre(0, 0));
  EXPECT_THAT(dim1_slice1->slice_limits(), ElementsAre(2, 2));
  EXPECT_THAT(dim1_slice1->slice_strides(), ElementsAre(1, 1));
}

TEST_F(ShuffleExpanderTest, SimplifiesZeroShiftRotate) {
  const char* hlo_string = R"(
HloModule shuffle_module

ENTRY main {
  p0 = f32[4]{0} parameter(0)
  ROOT shuffle = f32[4]{0} shuffle(p0), dimensions={0}, mode=rotate, shifts={0}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  ShuffleExpander expander;
  EXPECT_THAT(expander.Run(module.get()), IsOkAndHolds(true));

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kParameter);
}

TEST_F(ShuffleExpanderTest, ExpandsNegativeAndLargeShifts) {
  const std::string hlo_string = absl::StrCat(
      R"(
HloModule shuffle_module

ENTRY main {
  p0 = f32[4,5,3]{2,1,0} parameter(0)
  ROOT shuffle = f32[4,5,3]{2,1,0} shuffle(p0), dimensions={0,1,2}, mode=rotate,
    shifts={-1,7,)",
      std::numeric_limits<int64_t>::min(), R"(}
}
)");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  ShuffleExpander expander;
  EXPECT_THAT(expander.Run(module.get()), IsOkAndHolds(true));

  // shifts={-1, 7, INT64_MIN} mod {4, 5, 3} == {3, 2, 1}.
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kConcatenate);
  EXPECT_EQ(root->concatenate_dimension(), 2);
  auto* dim2_slice0 = Cast<HloSliceInstruction>(root->operand(0));
  auto* dim2_slice1 = Cast<HloSliceInstruction>(root->operand(1));
  EXPECT_THAT(dim2_slice0->slice_starts(), ElementsAre(0, 0, 1));
  EXPECT_THAT(dim2_slice0->slice_limits(), ElementsAre(4, 5, 3));
  EXPECT_THAT(dim2_slice1->slice_starts(), ElementsAre(0, 0, 0));
  EXPECT_THAT(dim2_slice1->slice_limits(), ElementsAre(4, 5, 1));

  auto* dim1_concat = Cast<HloConcatenateInstruction>(dim2_slice0->operand(0));
  EXPECT_EQ(dim1_concat->concatenate_dimension(), 1);
  auto* dim1_slice0 = Cast<HloSliceInstruction>(dim1_concat->operand(0));
  EXPECT_THAT(dim1_slice0->slice_starts(), ElementsAre(0, 2, 0));

  auto* dim0_concat = Cast<HloConcatenateInstruction>(dim1_slice0->operand(0));
  EXPECT_EQ(dim0_concat->concatenate_dimension(), 0);
  auto* dim0_slice0 = Cast<HloSliceInstruction>(dim0_concat->operand(0));
  EXPECT_THAT(dim0_slice0->slice_starts(), ElementsAre(3, 0, 0));
}

TEST_F(ShuffleExpanderTest, SimplifiesEmptyAndSizeOneDims) {
  const char* hlo_string = R"(
HloModule shuffle_module

ENTRY main {
  p0 = f32[0,1]{1,0} parameter(0)
  ROOT shuffle = f32[0,1]{1,0} shuffle(p0), dimensions={0,1}, mode=rotate, shifts={3,-2}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  ShuffleExpander expander;
  EXPECT_THAT(expander.Run(module.get()), IsOkAndHolds(true));
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kParameter);
}

TEST_F(ShuffleExpanderTest, ExpandsMixedZeroAndNonZeroMultiDimShifts) {
  const char* hlo_string = R"(
HloModule shuffle_module

ENTRY main {
  p0 = f32[4,5]{1,0} parameter(0)
  ROOT shuffle = f32[4,5]{1,0} shuffle(p0), dimensions={0,1}, mode=rotate, shifts={4,2}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  ShuffleExpander expander;
  EXPECT_THAT(expander.Run(module.get()), IsOkAndHolds(true));

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, m::Concatenate(m::Slice(m::Parameter(0)),
                                   m::Slice(m::Parameter(0))));
  EXPECT_EQ(root->concatenate_dimension(), 1);
  EXPECT_THAT(Cast<HloSliceInstruction>(root->operand(0))->slice_starts(),
              ElementsAre(0, 2));
}

TEST_F(ShuffleExpanderTest, RelaysControlDependenciesOnNonZeroShift) {
  const char* hlo_string = R"(
HloModule shuffle_module

ENTRY main {
  p0 = f32[4]{0} parameter(0)
  p1 = f32[4]{0} parameter(1)
  shuffle = f32[4]{0} shuffle(p0), dimensions={0}, mode=rotate, shifts={1},
    control-predecessors={p1}
  ROOT neg = f32[4]{0} negate(shuffle), control-predecessors={shuffle}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  ShuffleExpander expander;
  EXPECT_THAT(expander.Run(module.get()), IsOkAndHolds(true));

  HloInstruction* p1 = module->entry_computation()->parameter_instruction(1);
  HloInstruction* neg = module->entry_computation()->root_instruction();
  const HloInstruction* concat = neg->operand(0);
  EXPECT_THAT(concat, m::Concatenate(m::Slice(m::Parameter(0)),
                                     m::Slice(m::Parameter(0))));
  EXPECT_THAT(concat->control_predecessors(), ElementsAre(p1));
  EXPECT_THAT(concat->control_successors(), ElementsAre(neg));
}

TEST_F(ShuffleExpanderTest, RelaysControlDependenciesOnZeroShiftViaCopy) {
  const char* hlo_string = R"(
HloModule shuffle_module

ENTRY main {
  p0 = f32[4]{0} parameter(0)
  p1 = f32[4]{0} parameter(1)
  shuffle = f32[4]{0} shuffle(p0), dimensions={0}, mode=rotate, shifts={0},
    control-predecessors={p0, p1}
  ROOT neg = f32[4]{0} negate(shuffle), control-predecessors={shuffle}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  ShuffleExpander expander;
  EXPECT_THAT(expander.Run(module.get()), IsOkAndHolds(true));

  HloInstruction* p0 = module->entry_computation()->parameter_instruction(0);
  HloInstruction* p1 = module->entry_computation()->parameter_instruction(1);
  HloInstruction* neg = module->entry_computation()->root_instruction();
  const HloInstruction* copy = neg->operand(0);
  EXPECT_THAT(copy, m::Copy(m::Parameter(0)));
  EXPECT_THAT(copy->control_predecessors(), ElementsAre(p0, p1));
  EXPECT_THAT(copy->control_successors(), ElementsAre(neg));
  EXPECT_THAT(p0->control_predecessors(), IsEmpty());
}

TEST_F(ShuffleExpanderTest, SkipsDynamicDimensions) {
  const char* bounded_hlo = R"(
HloModule shuffle_module

ENTRY main {
  p0 = f32[<=4]{0} parameter(0)
  ROOT shuffle = f32[<=4]{0} shuffle(p0), dimensions={0}, mode=rotate, shifts={1}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> bounded_module,
                       ParseAndReturnVerifiedModule(bounded_hlo));
  ShuffleExpander expander;
  EXPECT_THAT(expander.Run(bounded_module.get()), IsOkAndHolds(false));
  EXPECT_EQ(bounded_module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kShuffle);

  const char* unbounded_hlo = R"(
HloModule shuffle_module

ENTRY main {
  p0 = f32[?,4]{1,0} parameter(0)
  ROOT shuffle = f32[?,4]{1,0} shuffle(p0), dimensions={1}, mode=rotate, shifts={1}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> unbounded_module,
                       ParseAndReturnUnverifiedModule(unbounded_hlo));
  EXPECT_THAT(expander.Run(unbounded_module.get()), IsOkAndHolds(false));
  EXPECT_EQ(unbounded_module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kShuffle);
}

TEST_F(ShuffleExpanderTest, PreservesFrontendAttributesAndSupportsExtraFilter) {
  const char* hlo_string = R"(
HloModule shuffle_module

ENTRY main {
  p0 = f32[4]{0} parameter(0)
  shuf0 = f32[4]{0} shuffle(p0), dimensions={0}, mode=rotate, shifts={1},
    frontend_attributes={foo="bar"}
  ROOT shuf1 = f32[4]{0} shuffle(shuf0), dimensions={0}, mode=rotate, shifts={2}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));

  ShuffleExpander expander([](const HloInstruction* inst) {
    return inst->frontend_attributes().map().contains("foo");
  });
  EXPECT_THAT(expander.Run(module.get()), IsOkAndHolds(true));

  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kShuffle);
  const HloInstruction* concat = root->operand(0);
  EXPECT_THAT(concat, m::Concatenate(m::Slice(m::Parameter(0)),
                                     m::Slice(m::Parameter(0))));
  EXPECT_EQ(concat->frontend_attributes().map().at("foo"), "bar");
  EXPECT_EQ(concat->operand(0)->frontend_attributes().map().at("foo"), "bar");
  EXPECT_EQ(concat->operand(1)->frontend_attributes().map().at("foo"), "bar");
}

}  // namespace
}  // namespace xla
