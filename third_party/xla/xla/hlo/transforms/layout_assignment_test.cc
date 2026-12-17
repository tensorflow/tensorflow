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

#include "xla/hlo/transforms/layout_assignment.h"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/testlib/test_helpers.h"
#include "xla/hlo/transforms/simplifiers/algebraic_simplifier.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/computation_layout.h"
#include "xla/service/hlo_value.h"
#include "xla/service/hlo_verifier.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

namespace m = xla::match;
using ::testing::ElementsAre;

absl::Status AssignLayoutsToComputation(HloModule* m) {
  if (!m->entry_computation_layout().result_layout().LayoutIsSet()) {
    m->mutable_entry_computation_layout()
        ->mutable_result_layout()
        ->SetToDefaultLayout();
  }
  LayoutAssignment layout_assignment(m->mutable_entry_computation_layout());
  return layout_assignment.Run(m).status();
}

class LayoutAssignmentTest : public HloHardwareIndependentTestBase {
 public:
  absl::Status RunLayoutAssignmentPass(HloModule* hlo_module) {
    HloPassPipeline pipeline("Interpreter");
    pipeline.AddPass<LayoutAssignment>(
        hlo_module->mutable_entry_computation_layout());

    return pipeline.Run(hlo_module).status();
  }

 protected:
  void AssignLayouts(HloModule* m,
                     ComputationLayout* entry_computation_layout) {
    LayoutAssignment layout_assignment(entry_computation_layout);
    EXPECT_IS_OK(layout_assignment.Run(m).status());
  }

  absl::StatusOr<bool> AssignLayoutsAndVerifyHlo(
      HloModule* m, ComputationLayout* entry_computation_layout) {
    LayoutAssignment layout_assignment(entry_computation_layout);
    EXPECT_IS_OK(layout_assignment.Run(m).status());
    HloVerifier verifier(/*layout_sensitive=*/true,
                         /*allow_mixed_precision=*/false);
    return verifier.Run(m);
  }
  std::vector<int64_t> LayoutOf(HloModule* m, absl::string_view name) {
    HloInstruction* instr = FindInstruction(m, name);
    CHECK(instr != nullptr) << name;
    auto minor_to_major = instr->shape().layout().minor_to_major();
    return std::vector<int64_t>(minor_to_major.begin(), minor_to_major.end());
  }

  void ExpectLayoutIs(const Shape& shape,
                      absl::Span<const int64_t> minor_to_major) {
    const Layout expected = LayoutUtil::MakeLayout(minor_to_major);
    EXPECT_TRUE(LayoutUtil::Equal(shape.layout(), expected))
        << "Expected layout " << expected << ", actual " << shape.layout();
  }

  void ExpectTupleLayoutIs(
      const Shape& shape,
      std::initializer_list<absl::Span<const int64_t>> minor_to_majors) {
    int i = 0;
    for (const absl::Span<const int64_t> minor_to_major : minor_to_majors) {
      const Layout expected = LayoutUtil::MakeLayout(minor_to_major);
      const Layout& actual = ShapeUtil::GetTupleElementShape(shape, i).layout();
      EXPECT_TRUE(LayoutUtil::Equal(actual, expected))
          << "Expected tuple element " << i << " layout " << expected
          << ", actual " << actual;
      ++i;
    }
  }
};

TEST_F(LayoutAssignmentTest, ComputationLayout) {
  // Verify the layouts of the root and parameter instructions of a computation
  // match the ComputationLayout for two different layouts.
  std::vector<std::vector<int64_t>> minor_to_majors = {{0, 1}, {1, 0}};
  for (auto& minor_to_major : minor_to_majors) {
    auto builder = HloComputation::Builder(TestName());
    Shape ashape = ShapeUtil::MakeShape(F32, {42, 12});
    auto param0 = builder.AddInstruction(
        HloInstruction::CreateParameter(0, ashape, "param0"));
    auto param1 = builder.AddInstruction(
        HloInstruction::CreateParameter(1, ashape, "param1"));
    auto add = builder.AddInstruction(
        HloInstruction::CreateBinary(ashape, HloOpcode::kAdd, param0, param1));
    auto m = CreateNewVerifiedModule();
    HloComputation* computation = m->AddEntryComputation(builder.Build());

    Layout layout = LayoutUtil::MakeLayout(minor_to_major);
    Shape shape(ashape);
    *shape.mutable_layout() = layout;
    const ShapeLayout shape_layout(shape);

    ComputationLayout computation_layout(computation->ComputeProgramShape());
    *computation_layout.mutable_parameter_layout(0) = shape_layout;
    *computation_layout.mutable_parameter_layout(1) = shape_layout;
    *computation_layout.mutable_result_layout() = shape_layout;
    AssignLayouts(m.get(), &computation_layout);
    EXPECT_TRUE(LayoutUtil::Equal(layout, param0->shape().layout()));
    EXPECT_TRUE(LayoutUtil::Equal(layout, param1->shape().layout()));
    EXPECT_TRUE(LayoutUtil::Equal(layout, add->shape().layout()));
  }
}

TEST_F(LayoutAssignmentTest, ComputationLayoutMixedLayout) {
  // Verify the layouts of the root and parameter instructions of a computation
  // match the ComputationLayout which has mixed layout.
  auto builder = HloComputation::Builder(TestName());
  Shape ashape = ShapeUtil::MakeShape(F32, {42, 12});
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ashape, "param0"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, ashape, "param1"));
  builder.AddInstruction(
      HloInstruction::CreateBinary(ashape, HloOpcode::kAdd, param0, param1));
  auto m = CreateNewVerifiedModule();
  HloComputation* computation = m->AddEntryComputation(builder.Build());

  Layout col_major_layout = LayoutUtil::MakeLayout({1, 0});
  Shape col_major_shape(ashape);
  *col_major_shape.mutable_layout() = col_major_layout;
  const ShapeLayout col_major(col_major_shape);

  Layout row_major_layout = LayoutUtil::MakeLayout({0, 1});
  Shape row_major_shape(ashape);
  *row_major_shape.mutable_layout() = row_major_layout;
  const ShapeLayout row_major(row_major_shape);

  ComputationLayout computation_layout(computation->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) = col_major;
  *computation_layout.mutable_parameter_layout(1) = row_major;
  *computation_layout.mutable_result_layout() = col_major;

  AssignLayouts(m.get(), &computation_layout);
  EXPECT_TRUE(LayoutUtil::Equal(col_major_layout, param0->shape().layout()));
  EXPECT_TRUE(LayoutUtil::Equal(row_major_layout, param1->shape().layout()));
  EXPECT_TRUE(LayoutUtil::Equal(
      col_major_layout, computation->root_instruction()->shape().layout()));
}

TEST_F(LayoutAssignmentTest, FusionInstruction) {
  // Verify that the layout of the fused parameters in a fusion instruction
  // match that of the fusion operands. Other fused instructions should have no
  // layout.
  std::vector<std::vector<int64_t>> minor_to_majors = {{0, 1}, {1, 0}};
  for (auto& minor_to_major : minor_to_majors) {
    auto builder = HloComputation::Builder(TestName());
    auto constant_literal1 = LiteralUtil::CreateR2WithLayout<float>(
        {{1.0, 2.0}, {3.0, 4.0}}, LayoutUtil::MakeLayout(minor_to_major));
    auto constant_literal2 = LiteralUtil::CreateR2WithLayout<float>(
        {{5.0, 6.0}, {7.0, 8.0}}, LayoutUtil::MakeLayout(minor_to_major));
    Shape ashape = constant_literal1.shape();

    auto constant1 = builder.AddInstruction(
        HloInstruction::CreateConstant(std::move(constant_literal1)));
    auto constant2 = builder.AddInstruction(
        HloInstruction::CreateConstant(std::move(constant_literal2)));
    auto add = builder.AddInstruction(HloInstruction::CreateBinary(
        ashape, HloOpcode::kAdd, constant1, constant2));
    auto negate1 = builder.AddInstruction(
        HloInstruction::CreateUnary(ashape, HloOpcode::kNegate, add));
    auto negate2 = builder.AddInstruction(
        HloInstruction::CreateUnary(ashape, HloOpcode::kNegate, negate1));

    auto m = CreateNewVerifiedModule();
    HloComputation* computation = m->AddEntryComputation(builder.Build());

    auto fusion = computation->CreateFusionInstruction(
        {negate2, negate1, add}, HloInstruction::FusionKind::kLoop);

    Layout layout = LayoutUtil::MakeLayout(minor_to_major);
    Shape shape(ashape);
    *shape.mutable_layout() = layout;
    const ShapeLayout shape_layout(shape);

    ComputationLayout computation_layout(computation->ComputeProgramShape());
    *computation_layout.mutable_result_layout() = shape_layout;

    AssignLayouts(m.get(), &computation_layout);

    EXPECT_TRUE(LayoutUtil::Equal(
        layout, fusion->fused_parameter(0)->shape().layout()));
    EXPECT_TRUE(LayoutUtil::Equal(
        layout, fusion->fused_parameter(1)->shape().layout()));
    EXPECT_TRUE(LayoutUtil::Equal(
        layout, fusion->fused_expression_root()->shape().layout()));

    // Inner fused node should not have layout.
    EXPECT_FALSE(LayoutUtil::HasLayout(
        fusion->fused_expression_root()->operand(0)->shape()));
  }
}

TEST_F(LayoutAssignmentTest, TupleLayout) {
  // Verify the layouts of a tuple are assigned properly (the element layouts
  // match their source).
  auto builder = HloComputation::Builder(TestName());
  auto constant0 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2WithLayout<float>(
          {{1.0, 2.0}, {3.0, 4.0}}, LayoutUtil::MakeLayout({0, 1}))));
  auto constant1 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2WithLayout<float>(
          {{1.0, 2.0}, {3.0, 4.0}}, LayoutUtil::MakeLayout({1, 0}))));
  auto tuple = builder.AddInstruction(
      HloInstruction::CreateTuple({constant0, constant1}));

  // To avoid having to construct a tuple layout in the ComputationLayout below,
  // make the result of the instruction be an array.
  auto get_element0 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(constant0->shape(), tuple, 0));
  auto negate = builder.AddInstruction(HloInstruction::CreateUnary(
      constant0->shape(), HloOpcode::kNegate, get_element0));

  auto m = CreateNewVerifiedModule();
  m->AddEntryComputation(builder.Build());

  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());

  AssignLayouts(m.get(), &computation_layout);

  EXPECT_TRUE(
      LayoutUtil::LayoutsInShapesEqual(constant0->shape(), constant1->shape()));

  EXPECT_TRUE(LayoutUtil::HasLayout(tuple->shape()));
  EXPECT_TRUE(LayoutUtil::LayoutsInShapesEqual(
      negate->shape(), computation_layout.result_layout().shape()));
  EXPECT_TRUE(LayoutUtil::LayoutsInShapesEqual(
      ShapeUtil::GetTupleElementShape(tuple->shape(), 1), constant1->shape()));
}

TEST_F(LayoutAssignmentTest, ConflictingLayoutTuple) {
  // Construct following computation which has conflicting layouts for two
  // elements of a tuple which share the same source logicalb buffer:
  //
  // %constant = Constant(...)
  // %inner_tuple = Tuple(%constant)
  // %nested_tuple = Tuple(%inner_tuple, %inner_tuple)
  //
  // Result layout col-major for the first element and row-major for the
  // second. This results in the conflict where the element of the inner_tuple
  // needs to be both col and row major. This is resolved by deep-copying the
  // tuple and assigning the layouts of the copied arrays as needed.
  auto builder = HloComputation::Builder(TestName());
  auto constant = builder.AddInstruction(HloInstruction::CreateConstant(
      LiteralUtil::CreateR2<float>({{1.0, 2.0}, {3.0, 4.0}})));
  auto inner_tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({constant}));
  auto nested_tuple = builder.AddInstruction(
      HloInstruction::CreateTuple({inner_tuple, inner_tuple}));

  auto m = CreateNewVerifiedModule();
  m->AddEntryComputation(builder.Build());

  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  Shape result_shape = nested_tuple->shape();
  *ShapeUtil::GetMutableSubshape(&result_shape, /*index=*/{0, 0}) =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 2}, {1, 0});
  *ShapeUtil::GetMutableSubshape(&result_shape, /*index=*/{1, 0}) =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 2}, {0, 1});
  CHECK_OK(computation_layout.mutable_result_layout()->CopyLayoutFromShape(
      result_shape));

  LayoutAssignment layout_assignment(&computation_layout);
  AssignLayouts(m.get(), &computation_layout);

  // Layout assignment should have deep copied the result of the computation to
  // address the layout conflict. This results in several Tuple() and
  // GetTupleElement() instructions. Running algebraic simplification should
  // clean up the code to something like:
  //
  //  %constant = Constant(...) layout={1,0}
  //  %tuple.0 = Tuple(%constant) layout=({1,0})
  //  %copy = Copy(%constant) layout={0,1}  # layout transposed
  //  %tuple.1 = Tuple(%copy) layout=({0,1})
  //  %tuple.2 = Tuple(%tuple.0, %tuple.1) layout=(({1,0}), ({0,1}))
  //
  AlgebraicSimplifierOptions options;
  options.set_enable_reshape_is_bitcast(false);
  options.set_is_layout_sensitive(true);
  EXPECT_TRUE(AlgebraicSimplifier(options).Run(m.get()).value());
  HloInstruction* root = m->entry_computation()->root_instruction();
  // Verify layout of the root and the root's operands.
  EXPECT_TRUE(ShapeUtil::Equal(result_shape, root->shape()));
  EXPECT_TRUE(ShapeUtil::Equal(ShapeUtil::GetSubshape(result_shape, {0}),
                               root->operand(0)->shape()));
  EXPECT_TRUE(ShapeUtil::Equal(ShapeUtil::GetSubshape(result_shape, {1}),
                               root->operand(1)->shape()));

  // Verify the structure of the HLO graph.
  EXPECT_THAT(root,
              GmockMatch(m::Tuple(m::Tuple(m::Op().Is(constant)),
                                  m::Tuple(m::Copy(m::Op().Is(constant))))));
}

TEST_F(LayoutAssignmentTest, ElementwiseAndReshape) {
  // param -> log -> reshape -> tanh
  auto builder = HloComputation::Builder(TestName());
  Shape ashape = ShapeUtil::MakeShape(F32, {1, 2, 3, 1});
  Shape bshape = ShapeUtil::MakeShape(F32, {3, 1, 2});
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ashape, "param"));
  auto log = builder.AddInstruction(
      HloInstruction::CreateUnary(ashape, HloOpcode::kLog, param));
  auto reshape =
      builder.AddInstruction(HloInstruction::CreateReshape(bshape, log));
  auto tanh = builder.AddInstruction(
      HloInstruction::CreateUnary(bshape, HloOpcode::kTanh, reshape));

  auto m = CreateNewVerifiedModule();
  HloComputation* computation = m->AddEntryComputation(builder.Build(tanh));

  Shape ashape_with_layout(ashape);
  Shape bshape_with_layout(bshape);
  *ashape_with_layout.mutable_layout() = LayoutUtil::MakeLayout({0, 2, 1, 3});
  *bshape_with_layout.mutable_layout() = LayoutUtil::MakeLayout({2, 1, 0});

  ComputationLayout computation_layout(computation->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ashape_with_layout);
  *computation_layout.mutable_result_layout() = ShapeLayout(bshape_with_layout);
  AssignLayouts(m.get(), &computation_layout);

  auto log_minor_to_major = log->shape().layout().minor_to_major();
  EXPECT_GT(PositionInContainer(log_minor_to_major, 1),
            PositionInContainer(log_minor_to_major, 2));

  auto reshape_minor_to_major = reshape->shape().layout().minor_to_major();
  EXPECT_GT(PositionInContainer(reshape_minor_to_major, 0),
            PositionInContainer(reshape_minor_to_major, 2));
}

// Test whether LayoutAssignment assigns layouts to elementwise operations to
// keep linear indices valid across them, and to transpositions to make them
// bitcasts.
TEST_F(LayoutAssignmentTest, ElementwiseAndTranspose) {
  // param -> log -> transpose -> tanh
  auto builder = HloComputation::Builder(TestName());
  Shape ashape = ShapeUtil::MakeShape(F32, {42, 12});
  Shape bshape = ShapeUtil::MakeShape(F32, {12, 42});
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ashape, "param"));
  auto log = builder.AddInstruction(
      HloInstruction::CreateUnary(ashape, HloOpcode::kLog, param));
  auto transpose = builder.AddInstruction(
      HloInstruction::CreateTranspose(bshape, log, {1, 0}));
  auto tanh = builder.AddInstruction(
      HloInstruction::CreateUnary(bshape, HloOpcode::kTanh, transpose));
  auto m = CreateNewVerifiedModule();
  auto computation = m->AddEntryComputation(builder.Build(tanh));

  Shape ashape_with_layout(ashape);
  Shape bshape_with_layout(bshape);
  *ashape_with_layout.mutable_layout() = LayoutUtil::MakeLayout({1, 0});
  *bshape_with_layout.mutable_layout() = LayoutUtil::MakeLayout({0, 1});

  ComputationLayout computation_layout(computation->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ashape_with_layout);
  *computation_layout.mutable_result_layout() = ShapeLayout(bshape_with_layout);
  AssignLayouts(m.get(), &computation_layout);

  EXPECT_TRUE(
      LayoutUtil::Equal(ashape_with_layout.layout(), log->shape().layout()));
  EXPECT_TRUE(LayoutUtil::Equal(bshape_with_layout.layout(),
                                transpose->shape().layout()));
  EXPECT_TRUE(
      LayoutUtil::Equal(bshape_with_layout.layout(), tanh->shape().layout()));
}

// Test whether LayoutAssignment assigns layouts to transpositions to make them
// bitcasts.
TEST_F(LayoutAssignmentTest, BroadcastAndTranspose) {
  // param -> broadcast -> transpose
  auto builder = HloComputation::Builder(TestName());
  Shape ashape = ShapeUtil::MakeShape(F32, {3, 4});
  Shape bshape = ShapeUtil::MakeShape(F32, {2, 3, 4});
  Shape cshape = ShapeUtil::MakeShape(F32, {4, 3, 2});
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ashape, "param"));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(bshape, param, {1, 2}));
  auto transpose = builder.AddInstruction(
      HloInstruction::CreateTranspose(cshape, broadcast, {2, 1, 0}));
  auto m = CreateNewVerifiedModule();
  HloComputation* computation =
      m->AddEntryComputation(builder.Build(transpose));

  Shape input_shape_with_layout(ashape);
  Shape output_shape_with_layout(cshape);
  *input_shape_with_layout.mutable_layout() = LayoutUtil::MakeLayout({1, 0});
  *output_shape_with_layout.mutable_layout() =
      LayoutUtil::MakeLayout({2, 1, 0});

  ComputationLayout computation_layout(computation->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(input_shape_with_layout);
  *computation_layout.mutable_result_layout() =
      ShapeLayout(output_shape_with_layout);
  AssignLayouts(m.get(), &computation_layout);

  EXPECT_THAT(broadcast->shape().layout().minor_to_major(),
              ElementsAre(0, 1, 2));
}

TEST_F(LayoutAssignmentTest, ReshapeOperandHasMultipleUsers) {
  // param[4] -> broadcast[3x4] ------> transpose[4x3]-------- -------> tuple
  //                            \                                     /
  //                             \-> tanh[3x4] -> broadcast2[2x3x4] -/
  //
  // The layout of `transpose` is set to {1,0} because it provides a buffer to
  // the computation result which has a fixed layout.. Therefore, `broadcast`
  // (the operand of transpose) is expected to have layout {0,1} so that the
  // transpose is a bitcast. Furthermore, `tanh` is expected to have the same
  // layout as `broadcast` (i.e. {0,1}) because `tanh` is elementwise.
  Shape f32_4 = ShapeUtil::MakeShape(F32, {4});
  Shape f32_34 = ShapeUtil::MakeShape(F32, {3, 4});
  Shape f32_43 = ShapeUtil::MakeShape(F32, {4, 3});
  Shape f32_234 = ShapeUtil::MakeShape(F32, {2, 3, 4});

  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, f32_4, "param"));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32_34, param, {1}));
  auto transpose = builder.AddInstruction(
      HloInstruction::CreateTranspose(f32_43, broadcast, {1, 0}));
  auto tanh = builder.AddInstruction(
      HloInstruction::CreateUnary(f32_34, HloOpcode::kTanh, broadcast));
  auto broadcast2 = builder.AddInstruction(
      HloInstruction::CreateBroadcast(f32_234, tanh, {1, 2}));
  auto tuple = builder.AddInstruction(
      HloInstruction::CreateTuple({transpose, broadcast2}));
  auto m = CreateNewVerifiedModule();
  HloComputation* computation = m->AddEntryComputation(builder.Build(tuple));

  ComputationLayout computation_layout(computation->ComputeProgramShape());
  Shape param_shape_with_layout(f32_4);
  Shape transpose_shape_with_layout(f32_43);
  Shape broadcast2_shape_with_layout(f32_234);
  *param_shape_with_layout.mutable_layout() = LayoutUtil::MakeLayout({0});
  *transpose_shape_with_layout.mutable_layout() =
      LayoutUtil::MakeLayout({1, 0});
  *broadcast2_shape_with_layout.mutable_layout() =
      LayoutUtil::MakeLayout({2, 1, 0});

  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(param_shape_with_layout);
  *computation_layout.mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeTupleShape(
          {transpose_shape_with_layout, broadcast2_shape_with_layout}));
  AssignLayouts(m.get(), &computation_layout);
  EXPECT_THAT(broadcast->shape().layout().minor_to_major(), ElementsAre(0, 1));
  EXPECT_THAT(transpose->shape().layout().minor_to_major(), ElementsAre(1, 0));
  EXPECT_THAT(tanh->shape().layout().minor_to_major(), ElementsAre(0, 1));
}

class OperandsMustBeTheSameLayoutAssignment : public LayoutAssignment {
 public:
  explicit OperandsMustBeTheSameLayoutAssignment(
      ComputationLayout* entry_computation_layout)
      : LayoutAssignment(entry_computation_layout) {}

 protected:
  absl::Status PropagateBufferConstraint(
      const BufferLayoutConstraint& buffer_constraint,
      LayoutConstraints* constraints) override {
    const HloValue& buffer = buffer_constraint.buffer();
    const HloInstruction* instruction = buffer.instruction();

    // Force the operands' layout to the output layout.
    for (int64_t operand_no = 0; operand_no < instruction->operand_count();
         ++operand_no) {
      const HloInstruction* operand = instruction->operand(operand_no);
      if (instruction->shape().dimensions().size() !=
          operand->shape().dimensions().size()) {
        continue;
      }
      ABSL_RETURN_IF_ERROR(SetArrayOperandLayout(buffer_constraint.layout(),
                                            instruction, operand_no,
                                            /*mandatory=*/true));
    }
    return PropagateBufferConstraintToUses(buffer_constraint, constraints);
  }
};

TEST_F(LayoutAssignmentTest, MakeOperandsTheSame) {
  // param0 -> concatenate -> reshape
  // param1   -^
  auto builder = HloComputation::Builder(TestName());
  Shape ashape = ShapeUtil::MakeShape(F32, {50, 1});
  Shape bshape = ShapeUtil::MakeShape(F32, {50, 2});
  Shape cshape = ShapeUtil::MakeShape(F32, {100});
  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ashape, "param"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, ashape, "param"));
  auto concatenate = builder.AddInstruction(
      HloInstruction::CreateConcatenate(bshape, {param0, param1}, 1));
  auto reshape = builder.AddInstruction(
      HloInstruction::CreateReshape(cshape, concatenate));
  auto m = CreateNewVerifiedModule();
  HloComputation* computation = m->AddEntryComputation(builder.Build(reshape));

  Shape param0_shape_with_layout(ashape);
  Shape param1_shape_with_layout(ashape);
  *param0_shape_with_layout.mutable_layout() = LayoutUtil::MakeLayout({0, 1});
  *param1_shape_with_layout.mutable_layout() = LayoutUtil::MakeLayout({1, 0});

  ComputationLayout computation_layout(computation->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(param0_shape_with_layout);
  *computation_layout.mutable_parameter_layout(1) =
      ShapeLayout(param1_shape_with_layout);
  OperandsMustBeTheSameLayoutAssignment layout_assignment(&computation_layout);
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());

  EXPECT_EQ(concatenate->operand(0)->shape().layout().minor_to_major(),
            concatenate->operand(1)->shape().layout().minor_to_major());
  EXPECT_EQ(concatenate->shape().layout().minor_to_major(),
            concatenate->operand(1)->shape().layout().minor_to_major());
}

// Test layout assignment of a transpose into a bitcast based on its operand.
TEST_F(LayoutAssignmentTest, TransposeToBitcastFromOperand) {
  auto builder = HloComputation::Builder(TestName());
  Shape input_shape_with_layout =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 5, 6, 7}, {2, 0, 3, 1});
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, input_shape_with_layout, "param"));
  auto transpose = builder.AddInstruction(HloInstruction::CreateTranspose(
      ShapeUtil::MakeShape(F32, {6, 7, 3, 5}), param, {2, 3, 0, 1}));
  auto m = CreateNewVerifiedModule();
  HloComputation* computation =
      m->AddEntryComputation(builder.Build(transpose));
  ComputationLayout computation_layout(computation->ComputeProgramShape());
  AssignLayouts(m.get(), &computation_layout);
  EXPECT_TRUE(ShapeUtil::TransposeIsBitcast(transpose->operand(0)->shape(),
                                            transpose->shape(), {2, 3, 0, 1}));
}
// Test layout assignment of a transpose into a bitcast based on its user.
TEST_F(LayoutAssignmentTest, TransposeToBitcastToUser) {
  auto builder = HloComputation::Builder(TestName());
  Shape input_shape = ShapeUtil::MakeShape(F32, {3, 5, 6, 7});
  auto constant = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0f)));
  auto broadcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(input_shape, constant, {}));
  auto transpose = builder.AddInstruction(HloInstruction::CreateTranspose(
      ShapeUtil::MakeShape(F32, {6, 7, 3, 5}), broadcast, {2, 3, 0, 1}));
  auto m = CreateNewVerifiedModule();
  HloComputation* computation =
      m->AddEntryComputation(builder.Build(transpose));
  ComputationLayout computation_layout(computation->ComputeProgramShape());
  AssignLayouts(m.get(), &computation_layout);
  EXPECT_TRUE(ShapeUtil::TransposeIsBitcast(transpose->operand(0)->shape(),
                                            transpose->shape(), {2, 3, 0, 1}));
}

// TransposeIsBitcast shouldn't be called without layout information.
TEST_F(LayoutAssignmentTest, TransposeIsBitcastFail) {
  auto builder = HloComputation::Builder(TestName());
  Shape input_shape = ShapeUtil::MakeShape(F32, {2, 2, 2});
  Shape input_shape_with_layout(input_shape);
  *input_shape_with_layout.mutable_layout() = LayoutUtil::MakeLayout({2, 1, 0});
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, input_shape_with_layout, "param"));
  auto hlo = builder.AddInstruction(
      HloInstruction::CreateTranspose(input_shape, param, {0, 2, 1}));
  // Clear the default layout assigned to the instruction.
  LayoutUtil::ClearLayout(hlo->mutable_shape());
  EXPECT_DEATH(ShapeUtil::TransposeIsBitcast(hlo->operand(0)->shape(),
                                             hlo->shape(), hlo->dimensions()),
               "has_layout");
}

// ReshapeIsBitcast shouldn't be called without layout information.
TEST_F(LayoutAssignmentTest, ReshapeIsBitcastFail) {
  auto builder = HloComputation::Builder(TestName());
  Shape input_shape = ShapeUtil::MakeShape(F32, {2, 2, 2});
  Shape input_shape_with_layout(input_shape);
  *input_shape_with_layout.mutable_layout() = LayoutUtil::MakeLayout({2, 1, 0});
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, input_shape_with_layout, "param"));
  auto hlo =
      builder.AddInstruction(HloInstruction::CreateReshape(input_shape, param));
  // Clear the default layout assigned to the instruction.
  LayoutUtil::ClearLayout(hlo->mutable_shape());
  EXPECT_DEATH(
      ShapeUtil::ReshapeIsBitcast(hlo->operand(0)->shape(), hlo->shape()),
      "has_layout");
}

// Check that the computation below doesn't crash the compiler.
//
// Within a fusion computation, only the parameters and result get assigned a
// layout.  When we run the algebraic simplifier on this computation post layout
// assignment, it should not call TransposeIsBitcast on the `transpose` node
// inside the fusion computation as TransposeIsBitcast checks both input_shape
// and output_shape have layouts.
TEST_F(LayoutAssignmentTest, TransposeWithinFusionDoesNotCrash) {
  const char* module_str = R"(
    HloModule test_module

    fused_computation {
      param_1 = f32[2,2,2]{2,1,0} parameter(1)
      transpose = f32[2,2,2]{2,1,0} transpose(param_1), dimensions={0,2,1}
      reduce_1 = f32[] parameter(0)
      broadcast_1 = f32[2,2,2]{2,1,0} broadcast(reduce_1), dimensions={}
      ROOT divide_1 = f32[2,2,2]{2,1,0} divide(transpose, broadcast_1)
    }

    ENTRY entry_computation {
      fusion.1 = f32[2,2,2]{2,1,0} parameter(1)
      reduce.1 = f32[] parameter(0)
      fusion.2 = f32[2,2,2]{2,1,0} fusion(reduce.1, fusion.1), kind=kLoop, calls=fused_computation
     ROOT tuple.1 = (f32[2,2,2]{2,1,0}) tuple(fusion.2)
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  EXPECT_OK(RunLayoutAssignmentPass(m.get()));
}

// A GTE inside of a fusion node inherits the layout of its operand (which
// should, if we keep following operands, eventually be a parameter).
TEST_F(LayoutAssignmentTest, GTEInheritsLayoutFromOperand) {
  const char* module_str = R"(
    HloModule test_module

    fused_computation {
      fparam = (f32[2,2,2], (f32[2,2,2], f32[2,2,2])) parameter(0)
      gte0 = f32[2,2,2] get-tuple-element(fparam), index=0
      gte1 = (f32[2,2,2], f32[2,2,2]) get-tuple-element(fparam), index=1
      gte1a = f32[2,2,2] get-tuple-element(gte1), index=0
      gte1b = f32[2,2,2] get-tuple-element(gte1), index=1
      add = f32[2,2,2] add(gte1a, gte1b)
      ROOT fresult = f32[2,2,2] add(gte0, add)
    }

    ENTRY entry_computation {
      param = (f32[2,2,2], (f32[2,2,2], f32[2,2,2])) parameter(0)
      ROOT fusion =
        f32[2,2,2] fusion(param), kind=kLoop, calls=fused_computation
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  Shape param_shape = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 2, 2}, {0, 1, 2}),
       ShapeUtil::MakeTupleShape({
           ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 2, 2}, {1, 2, 0}),
           ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 2, 2}, {2, 0, 1}),
       })});
  ASSERT_OK(computation_layout.mutable_parameter_layout(0)->CopyLayoutFromShape(
      param_shape));
  computation_layout.mutable_result_layout()->ResetLayout(
      LayoutUtil::MakeLayout({2, 1, 0}));
  AssignLayouts(m.get(), &computation_layout);

  EXPECT_THAT(LayoutOf(m.get(), "gte0"), ElementsAre(0, 1, 2));
  EXPECT_THAT(LayoutOf(m.get(), "gte1a"), ElementsAre(1, 2, 0));
  EXPECT_THAT(LayoutOf(m.get(), "gte1b"), ElementsAre(2, 0, 1));
  EXPECT_THAT(LayoutOf(m.get(), "fresult"), ElementsAre(2, 1, 0));
  EXPECT_THAT(FindInstruction(m.get(), "gte1")
                  ->shape()
                  .tuple_shapes(0)
                  .layout()
                  .minor_to_major(),
              ElementsAre(1, 2, 0));
  EXPECT_THAT(FindInstruction(m.get(), "gte1")
                  ->shape()
                  .tuple_shapes(1)
                  .layout()
                  .minor_to_major(),
              ElementsAre(2, 0, 1));
}

TEST_F(LayoutAssignmentTest, ConditionalAsymmetricLayout) {
  auto builder = HloComputation::Builder(TestName());
  auto m = CreateNewVerifiedModule();
  Shape shape = ShapeUtil::MakeShape(F32, {128, 8});
  Shape tshape = ShapeUtil::MakeTupleShape({shape, shape});
  Shape result_tshape = ShapeUtil::MakeTupleShape({shape});

  auto param0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, shape, "param0"));
  auto param1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, shape, "param1"));
  auto pred = builder.AddInstruction(HloInstruction::CreateParameter(
      2, ShapeUtil::MakeShape(PRED, {}), "param2"));
  auto tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({param0, param1}));

  auto true_builder = HloComputation::Builder(TestName() + "_TrueBranch");
  {
    auto param = true_builder.AddInstruction(
        HloInstruction::CreateParameter(0, tshape, "param"));
    auto gte0 = true_builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(shape, param, 0));
    auto gte1 = true_builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(shape, param, 1));
    auto add = true_builder.AddInstruction(
        HloInstruction::CreateBinary(shape, HloOpcode::kAdd, gte0, gte1));
    true_builder.AddInstruction(HloInstruction::CreateTuple({add}));
  }
  HloComputation* true_computation =
      m->AddEmbeddedComputation(true_builder.Build());

  auto false_builder = HloComputation::Builder(TestName() + "_FalseBranch");
  {
    Shape xshape = ShapeUtil::MakeShapeWithDenseLayout(F32, {128, 8}, {0, 1});
    false_builder.AddInstruction(
        HloInstruction::CreateParameter(0, tshape, "param"));
    // Using infeed as layout assignment does not mess up with it.
    auto token = false_builder.AddInstruction(HloInstruction::CreateToken());
    auto infeed = false_builder.AddInstruction(
        HloInstruction::CreateInfeed(xshape, token, ""));
    auto infeed_data = false_builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(xshape, infeed, 0));
    false_builder.AddInstruction(HloInstruction::CreateTuple({infeed_data}));
  }
  HloComputation* false_computation =
      m->AddEmbeddedComputation(false_builder.Build());
  builder.AddInstruction(HloInstruction::CreateConditional(
      result_tshape, pred, tuple, true_computation, tuple, false_computation));

  HloComputation* computation = m->AddEntryComputation(builder.Build());
  ComputationLayout computation_layout(computation->ComputeProgramShape());

  AssignLayouts(m.get(), &computation_layout);

  const HloInstruction* true_root = true_computation->root_instruction();
  const HloInstruction* false_root = false_computation->root_instruction();
  EXPECT_THAT(true_root->opcode(), HloOpcode::kTuple);
  EXPECT_THAT(false_root->opcode(), HloOpcode::kTuple);

  const HloInstruction* true_result = true_root->operand(0);
  const HloInstruction* false_result = false_root->operand(0);
  EXPECT_TRUE(LayoutUtil::Equal(true_result->shape().layout(),
                                false_result->shape().layout()));
  EXPECT_THAT(false_result->opcode(), HloOpcode::kCopy);
}

TEST_F(LayoutAssignmentTest, LayoutAssignmentToTupleSiblingOperand) {
  const char* const hlo_string = R"(
  HloModule Module

  true_branch {
    tparam = (f64[2,3], f64[2,3]) parameter(0)
    ROOT tgte = f64[2,3] get-tuple-element(tparam), index=1
  }

  false_branch {
    ROOT Arg = f64[2,3] parameter(0)
  }

  ENTRY entry {
    p0 = (f64[2,3], f64[2,3])  parameter(0)
    p1 = f64[2,3] parameter(1)
    constant = pred[] constant(true)
    ROOT conditional = f64[2,3] conditional(constant, p0, p1),
      true_computation=true_branch, false_computation=false_branch
  }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(hlo_string));

  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  LayoutAssignment layout_assignment(&computation_layout);
  absl::Status error_status = layout_assignment.Run(m.get()).status();
  EXPECT_TRUE(error_status.ok());
}

TEST_F(LayoutAssignmentTest, InternalErrorOnBitcast) {
  auto builder = HloComputation::Builder(TestName());
  auto constant0 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR2WithLayout<float>(
          {{1.0, 2.0}, {3.0, 4.0}}, LayoutUtil::MakeLayout({0, 1}))));
  builder.AddInstruction(
      HloInstruction::CreateBitcast(constant0->shape(), constant0));
  auto m = CreateNewVerifiedModule();
  m->AddEntryComputation(builder.Build());

  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  LayoutAssignment layout_assignment(&computation_layout);
  absl::Status error_status = layout_assignment.Run(m.get()).status();
  EXPECT_FALSE(error_status.ok());
  EXPECT_THAT(
      error_status.message(),
      ::testing::HasSubstr(
          "Unexpected bitcast operation seen during layout assignment"));
}

TEST_F(LayoutAssignmentTest, ChannelLayoutMismatch) {
  // Pin non matching layouts to parameter and root.
  const char* module_str = R"(
    HloModule test_module

    ENTRY entry_computation {
      param = (f32[2,2]) parameter(0)
      gte = f32[2,2] get-tuple-element(param), index=0
      token0 = token[] after-all()
      recv = (f32[2,2], u32[], token[]) recv(token0), channel_id=1
      recv-done = (f32[2,2], token[]) recv-done(recv), channel_id=1
      ROOT root = f32[2,2] get-tuple-element(recv-done), index=0
      send = (f32[2,2], u32[], token[]) send(gte, token0), channel_id=1
      send-done = token[] send-done(send), channel_id=1
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  Shape param_shape = ShapeUtil::MakeTupleShape(
      {ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 2}, {0, 1})});
  ASSERT_OK(computation_layout.mutable_parameter_layout(0)->CopyLayoutFromShape(
      param_shape));
  computation_layout.mutable_result_layout()->ResetLayout(
      LayoutUtil::MakeLayout({1, 0}));

  AssignLayouts(m.get(), &computation_layout);

  EXPECT_TRUE(ShapeUtil::Equal(FindInstruction(m.get(), "send")->shape(),
                               FindInstruction(m.get(), "recv")->shape()));
}

TEST_F(LayoutAssignmentTest, AllReduceSpmd) {
  // Pin non matching layouts to parameter and root.
  const char* module_str = R"(
    HloModule test_module, num_partitions=2

    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }

    ENTRY entry_computation {
      param = f32[2,2] parameter(0)
      ar.0 = f32[2,2] all-reduce(param),
        channel_id=1, replica_groups={{0}}, to_apply=add
      p1 = f32[2] parameter(1)
      ar.1 = f32[2] all-reduce(p1),
        channel_id=1, replica_groups={{0}}, to_apply=add
      ROOT t = tuple(ar.0, ar.1)
    })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  // Check that assign layouts does not crash with repeated channel_id and
  // different shapes.
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  AssignLayouts(m.get(), &computation_layout);
}

TEST_F(LayoutAssignmentTest, CopySliceOperandToAvoidImplicitLayoutChange) {
  const char* module_str = R"(
    HloModule CopySliceOperandToAvoidImplicitLayoutChange

    ENTRY CopySliceOperandToAvoidImplicitLayoutChange {
      par0 = f32[3,4]{1,0} parameter(0)
      par1 = f32[4,5]{0,1} parameter(1)
      slice0 = f32[3,4] slice(par1), slice={[1:4],[1:5]}
      ROOT add0 = f32[3,4]{1,0} add(par0,slice0)
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  EXPECT_OK(RunLayoutAssignmentPass(m.get()));
  HloInstruction* root = m->entry_computation()->root_instruction();
  Shape shape_copy = ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 5}, {1, 0});
  EXPECT_THAT(
      root,
      GmockMatch(m::Add(
          m::Parameter(),
          m::Slice(m::Copy(m::Parameter(1)).WithShapeEqualTo(&shape_copy)))));
}

TEST_F(LayoutAssignmentTest, BitcastConvertAddingDimensionDoesNotChangeLayout) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
e {
  a = f32[2,64]{0,1} parameter(0)
  b = u4[2,64,8]{1,2,0:E(4)} bitcast-convert(a)
})"));
  ASSERT_OK(AssignLayoutsToComputation(module.get()));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::BitcastConvert(
                  m::Copy(m::Parameter()).WithShape(F32, {2, 64}, {1, 0}))));
}

TEST_F(LayoutAssignmentTest,
       BitcastConvertRemovingDimensionDoesNotChangeLayout) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
e {
  a = s8[16,3,2]{2,1,0} parameter(0)
  b = u16[16,3]{0,1} bitcast-convert(a)
})"));
  ASSERT_OK(AssignLayoutsToComputation(module.get()));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::BitcastConvert(
          m::Copy(m::Parameter()).WithShape(S8, {16, 3, 2}, {2, 0, 1}))));
}

TEST_F(LayoutAssignmentTest, CopyDSliceOperandToAvoidImplicitLayoutChange) {
  const char* module_str = R"(
    HloModule CopyDSliceOperandToAvoidImplicitLayoutChange

    ENTRY CopyDSliceOperandToAvoidImplicitLayoutChange {
      par0 = f32[3,4]{1,0} parameter(0)
      par1 = f32[4,5]{0,1} parameter(1)
      par2 = s32[] parameter(2)
      par3 = s32[] parameter(3)
      dslice0 = f32[3,4] dynamic-slice(par1, par2, par3), dynamic_slice_sizes={3,4}
      ROOT add0 = f32[3,4]{1,0} add(par0,dslice0)
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  EXPECT_OK(RunLayoutAssignmentPass(m.get()));
  HloInstruction* root = m->entry_computation()->root_instruction();
  Shape shape_copy = ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 5}, {1, 0});
  EXPECT_THAT(root,
              GmockMatch(m::Add(
                  m::Parameter(),
                  m::DynamicSlice(
                      m::Copy(m::Parameter(1)).WithShapeEqualTo(&shape_copy),
                      m::Parameter(2), m::Parameter(3)))));
}

TEST_F(LayoutAssignmentTest, CopyConcatOperandToAvoidImplicitLayoutChange) {
  const char* module_str = R"(
    HloModule CopyConcatOperandToAvoidImplicitLayoutChange

    ENTRY CopyConcatOperandToAvoidImplicitLayoutChange {
      par0 = f32[3,8]{1,0} parameter(0)
      par1 = f32[3,5]{0,1} parameter(1)
      par2 = f32[3,3]{1,0} parameter(2)
      concat0 = f32[3,8] concatenate(f32[3,5] par1, f32[3,3] par2),
        dimensions={1}
      ROOT add0 = f32[3,8]{1,0} add(par0,concat0)
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  EXPECT_OK(RunLayoutAssignmentPass(m.get()));
  HloInstruction* root = m->entry_computation()->root_instruction();
  Shape shape_copy = ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 5}, {1, 0});
  EXPECT_THAT(
      root,
      GmockMatch(m::Add(
          m::Parameter(),
          m::Concatenate(m::Copy(m::Parameter(1)).WithShapeEqualTo(&shape_copy),
                         m::Parameter(2)))));
}

TEST_F(LayoutAssignmentTest,
       ConvolutionOperandWithImplicitLayoutChangeNotCopied) {
  const char* module_str = R"(
    HloModule ConvolutionOperandWithImplicitLayoutChangeNotCopied

    ENTRY ConvolutionOperandWithImplicitLayoutChangeNotCopied {
      par0 = f32[128,3,230,230]{2,3,1,0} parameter(0)
      par1 = f32[7,7,3,64]{3,2,0,1} parameter(1)
      ROOT convolution0 = f32[128,64,112,112]{3,2,1,0} convolution(par0, par1),
        window={size=7x7 stride=2x2}, dim_labels=bf01_01io->bf01,
        feature_group_count=1
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  EXPECT_OK(RunLayoutAssignmentPass(m.get()));
  HloInstruction* root = m->entry_computation()->root_instruction();
  EXPECT_THAT(root,
              GmockMatch(m::Convolution(m::Parameter(0), m::Parameter(1))));
}

TEST_F(LayoutAssignmentTest, PropagatingLayoutFromResultToOperand) {
  const char* module_str = R"(
    HloModule PropagatingLayoutFromResultToOperand

    ENTRY PropagatingLayoutFromResultToOperand {
      par0 = f32[4,5]{1,0} parameter(0)
      ROOT slice0 = f32[3,4]{0,1} slice(par0), slice={[1:4],[1:5]}
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  EXPECT_OK(RunLayoutAssignmentPass(m.get()));
  HloInstruction* root = m->entry_computation()->root_instruction();
  Shape shape_copy = ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 5}, {0, 1});
  EXPECT_THAT(root,
              GmockMatch(m::Slice(
                  m::Copy(m::Parameter(0)).WithShapeEqualTo(&shape_copy))));
}

TEST_F(LayoutAssignmentTest, TupleCopyOnLayoutMismatch) {
  // The first infeed uses layout {0,1}, while the second uses layout {1,0}.
  // The mismatch forces a copy of the tuple.  The tuple contains a token, so
  // layout assignment will fail if it tries to copy the whole tuple.
  const char* module_str = R"(
    HloModule TupleCopyOnLayoutMismatch

    condition.1 (tup: (s32[], token[], f32[512,1024]{0,1})) -> pred[] {
      tup.1 = (s32[], token[], f32[512,1024]{0,1}) parameter(0)
      counter.1 = s32[] get-tuple-element(tup.1), index=0
      five = s32[] constant(5)
      ROOT lt = pred[] compare(counter.1, five), direction=LT
    }

    body.2 (tup: (s32[], token[], f32[512,1024]{0,1})) -> (s32[], token[], f32[512,1024]{0,1}) {
      tup.2 = (s32[], token[], f32[512,1024]{0,1}) parameter(0)
      counter.2 = s32[] get-tuple-element(tup.2), index=0
      tok.2 = token[] get-tuple-element(tup.2), index=1

      ifeed.2 = (f32[512,1024]{1,0}, token[]) infeed(tok.2)
      next_tok = token[] get-tuple-element(ifeed.2), index=1
      next_buf = f32[512,1024]{1,0} get-tuple-element(ifeed.2), index=0

      one = s32[] constant(1)
      next_counter = s32[] add(counter.2, one)
      ROOT tup = (s32[], token[], f32[512,1024]{0,1}) tuple(next_counter, next_tok, next_buf)
    }

    ENTRY main () -> f32[512,1024]{0,1} {
      start_tok = token[] after-all()

      ifeed.3 = (f32[512,1024]{0,1}, token[]) infeed(start_tok)
      itok = token[] get-tuple-element(ifeed.3), index=1
      ibuf = f32[512,1024]{0,1} get-tuple-element(ifeed.3), index=0

      zero = s32[] constant(0)
      itup = (s32[], token[], f32[512,1024]{0,1}) tuple(zero, itok, ibuf)

      loop = (s32[], token[], f32[512,1024]{0,1}) while(itup), condition=condition.1, body=body.2
      ROOT result = f32[512,1024]{0,1} get-tuple-element(loop), index=2
    }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());

  // Sanity check to verify that there's a layout mismatch.
  EXPECT_THAT(LayoutOf(m.get(), "ibuf"), ElementsAre(0, 1));
  EXPECT_THAT(LayoutOf(m.get(), "next_buf"), ElementsAre(1, 0));

  AssignLayouts(m.get(), &computation_layout);
  SCOPED_TRACE(m->ToString());

  // Make sure that layout assignment did not magically eliminate the mismatch,
  // in which case the test didn't prove anything.
  Layout layout01 = LayoutUtil::MakeLayout({0, 1});
  const HloInstruction* loop = nullptr;
  ASSERT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::GetTupleElement(
                  m::Op(&loop)
                      .WithOpcode(HloOpcode::kWhile)
                      .WithOperand(0, m::Tuple(m::Op(), m::Op(),
                                               m::Copy(m::Op().WithShape(
                                                   m::Shape().WithLayoutEqualTo(
                                                       &layout01))))))));

  Layout layout10 = LayoutUtil::MakeLayout({1, 0});
  EXPECT_THAT(loop->while_body()->root_instruction(),
              GmockMatch(m::Tuple(
                  m::Op(), m::Op(),
                  m::Op().WithShape(m::Shape().WithLayoutEqualTo(&layout10)))));
}

TEST_F(LayoutAssignmentTest, CustomCallNotLayoutConstrained) {
  const char* module_str = R"(
HloModule CustomCallNotLayoutConstrained

ENTRY %CustomCallWithNotLayoutConstrained (p: f32[42,2,3]) -> f32[1,2,3,4] {
  %p = f32[42,2,3] parameter(0)
  ROOT %custom-call = f32[1,2,3,4] custom-call(f32[42,2,3] %p), custom_call_target="baz"
}
)";
  // Try with a couple different layouts. In each case the custom calls operand
  // and result layout should match that of the computation.
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<VerifiedHloModule> m,
        ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
    ComputationLayout computation_layout = m->entry_computation_layout();
    *computation_layout.mutable_parameter_layout(0) = ShapeLayout(
        ShapeUtil::MakeShapeWithDenseLayout(F32, {42, 2, 3}, {0, 2, 1}));
    *computation_layout.mutable_result_layout() = ShapeLayout(
        ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 2, 3, 4}, {3, 2, 0, 1}));
    AssignLayouts(m.get(), &computation_layout);

    HloInstruction* root = m->entry_computation()->root_instruction();
    ASSERT_THAT(root, GmockMatch(m::CustomCall(m::Parameter())));
    ExpectLayoutIs(root->shape(), {3, 2, 0, 1});
    ExpectLayoutIs(root->operand(0)->shape(), {0, 2, 1});
  }
  {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<VerifiedHloModule> m,
        ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
    ComputationLayout computation_layout = m->entry_computation_layout();
    *computation_layout.mutable_parameter_layout(0) = ShapeLayout(
        ShapeUtil::MakeShapeWithDenseLayout(F32, {42, 2, 3}, {0, 1, 2}));
    *computation_layout.mutable_result_layout() = ShapeLayout(
        ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 2, 3, 4}, {0, 2, 3, 1}));
    AssignLayouts(m.get(), &computation_layout);

    HloInstruction* root = m->entry_computation()->root_instruction();
    ASSERT_THAT(root, GmockMatch(m::CustomCall(m::Parameter())));
    ExpectLayoutIs(root->shape(), {0, 2, 3, 1});
    ExpectLayoutIs(root->operand(0)->shape(), {0, 1, 2});
  }
}

TEST_F(LayoutAssignmentTest, CustomCallLayoutConstrained) {
  const char* module_str = R"(
HloModule CustomCallLayoutConstrained

ENTRY %CustomCallWithLayoutConstraints (p0: f32[4,4], p1: f32[2,3]) -> f32[1,2,3,4] {
  %p0 = f32[4,4] parameter(0)
  %p1 = f32[2,3] parameter(1)
  ROOT %custom-call = f32[1,2,3,4]{3,2,0,1} custom-call(f32[4,4] %p0, f32[2,3] %p1), custom_call_target="baz", operand_layout_constraints={f32[4,4]{0,1}, f32[2,3]{1,0}}
}
)";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> m,
      ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
  ComputationLayout computation_layout = m->entry_computation_layout();
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 4}, {1, 0}));
  *computation_layout.mutable_parameter_layout(1) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 3}, {1, 0}));
  *computation_layout.mutable_result_layout() = ShapeLayout(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 2, 3, 4}, {2, 1, 0, 3}));
  AssignLayouts(m.get(), &computation_layout);

  // The custom call should be partially encapsulated in kCopy instructions
  // because of the layout mismatches.
  ASSERT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Copy(m::CustomCall(m::Copy(), m::Parameter()))));

  const HloInstruction* custom_call =
      m->entry_computation()->root_instruction()->operand(0);
  ExpectLayoutIs(custom_call->shape(), {3, 2, 0, 1});
  ExpectLayoutIs(custom_call->operand(0)->shape(), {0, 1});
  ExpectLayoutIs(custom_call->operand(1)->shape(), {1, 0});
}

TEST_F(LayoutAssignmentTest, CustomCallLayoutConstrainedAndElementwise) {
  const char* module_str = R"(
HloModule CustomCallLayoutConstrained

ENTRY %CustomCallWithLayoutConstraints (p0: f32[4,4], p1: f32[2,3]) -> f32[1,2,3,4] {
  p0 = f32[4,4] parameter(0)
  p1 = f32[2,3] parameter(1)
  cc = f32[1,2,3,4]{3,2,0,1} custom-call(f32[4,4] %p0, f32[2,3] %p1), custom_call_target="baz", operand_layout_constraints={f32[4,4]{0,1}, f32[2,3]{1,0}}
  ROOT e = f32[1,2,3,4] exponential(cc)
}
)";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> m,
      ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
  ComputationLayout computation_layout = m->entry_computation_layout();
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 4}, {1, 0}));
  *computation_layout.mutable_parameter_layout(1) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 3}, {1, 0}));
  *computation_layout.mutable_result_layout() = ShapeLayout(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 2, 3, 4}, {2, 1, 0, 3}));
  AssignLayouts(m.get(), &computation_layout);

  // The custom call should be partially encapsulated in kCopy instructions
  // because of the layout mismatches.
  ASSERT_THAT(
      m->entry_computation()->root_instruction(),
      GmockMatch(m::Copy(m::Exp(m::CustomCall(m::Copy(), m::Parameter())))));

  const HloInstruction* custom_call =
      m->entry_computation()->root_instruction()->operand(0)->operand(0);
  ExpectLayoutIs(custom_call->shape(), {3, 2, 0, 1});
  ExpectLayoutIs(custom_call->operand(0)->shape(), {0, 1});
  ExpectLayoutIs(custom_call->operand(1)->shape(), {1, 0});
}

TEST_F(LayoutAssignmentTest, CustomCallLayoutConstrainedAliasedOutput) {
  const char* module_str = R"(
HloModule customcall.4

ENTRY %customcall.4 (parameter.1: f32[8,128], parameter.2: f32[8,128]) -> f32[8,128] {
  %parameter.1 = f32[8,128]{1,0} parameter(0)
  %parameter.2 = f32[8,128]{1,0} parameter(1)
  ROOT %custom-call.3 = f32[8,128]{1,0} custom-call(f32[8,128]{1,0} %parameter.1, f32[8,128]{1,0} %parameter.2), custom_call_target="gpu_example_custom_call", operand_layout_constraints={f32[8,128]{1,0}, f32[8,128]{1,0}}, custom_call_has_side_effect=true, output_to_operand_aliasing={{}: (0, {})}
})";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> m,
      ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
  ComputationLayout computation_layout = m->entry_computation_layout();
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0}));
  *computation_layout.mutable_parameter_layout(1) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0}));
  *computation_layout.mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {1, 0}));
  AssignLayouts(m.get(), &computation_layout);

  const HloInstruction* custom_call =
      m->entry_computation()->root_instruction();
  ExpectLayoutIs(custom_call->shape(), {1, 0});
  ExpectLayoutIs(custom_call->operand(0)->shape(), {1, 0});
  ExpectLayoutIs(custom_call->operand(1)->shape(), {1, 0});
}

TEST_F(LayoutAssignmentTest, CustomCallLayoutConstrainedZeroOperands) {
  const char* module_str = R"(
HloModule CustomCallLayoutConstrainedZeroOperands

ENTRY %CustomCallLayoutConstrainedZeroOperands () -> f32[1,2,3,4] {
  ROOT %custom-call = f32[1,2,3,4]{3,2,0,1} custom-call(), custom_call_target="baz", operand_layout_constraints={}
}
)";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> m,
      ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
  ComputationLayout computation_layout = m->entry_computation_layout();
  *computation_layout.mutable_result_layout() = ShapeLayout(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 2, 3, 4}, {2, 1, 0, 3}));
  AssignLayouts(m.get(), &computation_layout);

  ASSERT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Copy(m::CustomCall())));

  const HloInstruction* custom_call =
      m->entry_computation()->root_instruction()->operand(0);
  ExpectLayoutIs(custom_call->shape(), {3, 2, 0, 1});
}

TEST_F(LayoutAssignmentTest, CustomCallLayoutConstrainedTupleOperand) {
  const char* module_str = R"(
HloModule CustomCallLayoutConstrainedTupleOperand

ENTRY %CustomCallLayoutConstrainedTupleOperand (p0: f32[4,4], p1: f32[2,3]) -> f32[1,2,3,4] {
  %p0 = f32[4,4] parameter(0)
  %p1 = f32[2,3] parameter(1)
  %tuple = (f32[4,4], f32[2,3]) tuple(%p0, %p1)
  ROOT %custom-call = f32[1,2,3,4]{3,2,0,1} custom-call(%tuple), custom_call_target="baz", operand_layout_constraints={(f32[4,4]{1,0}, f32[2,3]{0,1})}
}
)";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> m,
      ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
  ComputationLayout computation_layout = m->entry_computation_layout();
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 4}, {1, 0}));
  *computation_layout.mutable_parameter_layout(1) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 3}, {1, 0}));
  *computation_layout.mutable_result_layout() = ShapeLayout(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {1, 2, 3, 4}, {2, 1, 0, 3}));
  AssignLayouts(m.get(), &computation_layout);

  HloInstruction* root = m->entry_computation()->root_instruction();
  ExpectLayoutIs(root->shape(), {2, 1, 0, 3});

  ASSERT_THAT(m->entry_computation()->root_instruction(),
              GmockMatch(m::Copy(m::CustomCall(m::Tuple()))));

  const HloInstruction* custom_call =
      m->entry_computation()->root_instruction()->operand(0);
  ExpectLayoutIs(custom_call->shape(), {3, 2, 0, 1});
  ExpectTupleLayoutIs(custom_call->operand(0)->shape(), {{1, 0}, {0, 1}});
}

TEST_F(LayoutAssignmentTest, CustomCallLayoutConstrainedTupleResult) {
  const char* module_str = R"(
HloModule CustomCallLayoutConstrainedTupleResult

ENTRY %CustomCallLayoutConstrainedTupleResult (p0: f32[4,4]) -> (f32[4,4]{1,0}, f32[2,3]{0,1}) {
  %p0 = f32[4,4] parameter(0)
  ROOT %custom-call = (f32[4,4]{1,0}, f32[2,3]{0,1}) custom-call(%p0), custom_call_target="baz", operand_layout_constraints={f32[4,4]{1,0}}
}
)";
  // Try with a couple different layouts. In each case the custom calls operand
  // and result layout should match that of the computation.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> m,
      ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
  ComputationLayout computation_layout = m->entry_computation_layout();
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 4}, {1, 0}));
  *computation_layout.mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 4}, {1, 0}),
           ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 3}, {1, 0})}));
  AssignLayouts(m.get(), &computation_layout);

  ExpectTupleLayoutIs(m->result_shape(), {{1, 0}, {1, 0}});

  const HloInstruction* custom_call = FindInstruction(m.get(), "custom-call");
  ExpectTupleLayoutIs(custom_call->shape(), {{1, 0}, {0, 1}});
}

TEST_F(LayoutAssignmentTest, MemorySpaceRemoved) {
  const char* module_str = R"(
HloModule MixedHostDeviceResult

ENTRY %MixedHostDeviceResult {
  %p0 = f32[4,4] parameter(0)
  %d = f32[4,4]{1,0} custom-call(%p0), custom_call_target="MoveToDevice", metadata={}
  ROOT %tuple = (f32[4,4], f32[4,4]) tuple(%p0, %d)
}
)";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> m,
      ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
  ComputationLayout computation_layout = m->entry_computation_layout();

  // Set the parameter to be in host memory.
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(
          F32, {4, 4}, {1, 0}, /*tiles=*/{},
          /*tail_padding_alignment_in_elements=*/1, /*element_size_in_bits=*/0,
          Layout::kHostMemorySpace));
  // Set one result component to be in host memory, the other one on device.
  // Also make sure to request incompatible result layout so that the layout
  // assignment pass has to copy the layout from the entry computation layout.
  *computation_layout.mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeShapeWithDenseLayout(
               F32, {4, 4}, {1, 0}, /*tiles=*/{},
               /*tail_padding_alignment_in_elements=*/1,
               /*element_size_in_bits=*/0, Layout::kHostMemorySpace),
           ShapeUtil::MakeShapeWithDenseLayout(
               F32, {4, 4}, {0, 1}, /*tiles=*/{},
               /*tail_padding_alignment_in_elements=*/1,
               /*element_size_in_bits=*/0, Layout::kDefaultMemorySpace)}));
  AssignLayouts(m.get(), &computation_layout);

  // Verify that the memory space did not leak from the entry computation layout
  // to the parameter or to the result.
  Shape result_shape = m->entry_computation()->root_instruction()->shape();
  EXPECT_EQ(
      ShapeUtil::GetTupleElementShape(result_shape, 0).layout().memory_space(),
      Layout::kDefaultMemorySpace);
  EXPECT_EQ(
      ShapeUtil::GetTupleElementShape(result_shape, 1).layout().memory_space(),
      Layout::kDefaultMemorySpace);

  const HloInstruction* parameter = FindInstruction(m.get(), "p0");
  EXPECT_EQ(parameter->shape().layout().memory_space(),
            Layout::kDefaultMemorySpace);

  ExpectTupleLayoutIs(result_shape, {{1, 0}, {0, 1}});
}

TEST_F(LayoutAssignmentTest, PreservePartiallySetResultLayout) {
  const char* module_str = R"(
HloModule test_module

ENTRY %PreservePartiallySetResultLayout {
  %p0 = f32[8] parameter(0)
  %p1 = f32[8] parameter(1)
  ROOT %tuple = (f32[8], f32[8]) tuple(%p0, %p1)
}
)";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> m,
      ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
  ComputationLayout computation_layout = m->entry_computation_layout();

  // Set the first result layout to be in host memory space.
  Layout layout = LayoutUtil::MakeLayout({0});
  layout.set_memory_space(Layout::kHostMemorySpace);
  computation_layout.mutable_result_layout()->ResetLayout(layout, {0});
  // Clear layout for the second element of the tuple.
  computation_layout.mutable_result_layout()->Clear({1});

  EXPECT_FALSE(computation_layout.result_layout().LayoutIsSet());
  AssignLayouts(m.get(), &computation_layout);
  // Memory space should be preserved.
  EXPECT_EQ(computation_layout.result_layout()
                .shape()
                .tuple_shapes(0)
                .layout()
                .memory_space(),
            Layout::kHostMemorySpace);
  EXPECT_EQ(computation_layout.result_layout()
                .shape()
                .tuple_shapes(1)
                .layout()
                .memory_space(),
            Layout::kDefaultMemorySpace);
}

TEST_F(LayoutAssignmentTest, PartiallySetNestedResultLayoutInsertsCopy) {
  const char* module_str = R"(
HloModule test_module

ENTRY main {
  p0 = f32[2,3]{1,0} parameter(0)
  p1 = f32[4,5]{0,1} parameter(1)
  nested = (f32[2,3], f32[4,5]) tuple(p0, p1)
  ROOT result = ((f32[2,3], f32[4,5]), f32[2,3]) tuple(nested, p0)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout = module->entry_computation_layout();
  computation_layout.mutable_result_layout()->ResetLayout(
      LayoutUtil::MakeLayout({0, 1}), {0, 0});
  computation_layout.mutable_result_layout()->Clear({0, 1});
  computation_layout.mutable_result_layout()->Clear({1});

  LayoutAssignment layout_assignment(&computation_layout);
  ASSERT_OK_AND_ASSIGN(bool changed, layout_assignment.Run(module.get()));
  EXPECT_TRUE(changed);
  const Shape& result =
      module->entry_computation()->root_instruction()->shape();
  EXPECT_THAT(ShapeUtil::GetSubshape(result, {0, 0}).layout().minor_to_major(),
              ElementsAre(0, 1));
  EXPECT_THAT(ShapeUtil::GetSubshape(result, {0, 1}).layout().minor_to_major(),
              ElementsAre(0, 1));
  EXPECT_THAT(ShapeUtil::GetSubshape(result, {1}).layout().minor_to_major(),
              ElementsAre(1, 0));
  EXPECT_THAT(module->entry_computation()
                  ->parameter_instruction(0)
                  ->shape()
                  .layout()
                  .minor_to_major(),
              ElementsAre(1, 0));
  EXPECT_TRUE(computation_layout.result_layout().MatchesLayoutInShape(result));
}

TEST_F(LayoutAssignmentTest, PreservePartiallySetParameterLayout) {
  // Note the two parameters are passed as a single tuple.
  const char* module_str = R"(
HloModule test_module

ENTRY %PreservePartiallySetParameterLayout {
  %param0 = (f32[8], f32[8]) parameter(0)
  %gte0 = f32[8] get-tuple-element(%param0), index=0
  %gte1 = f32[8] get-tuple-element(%param0), index=1
  ROOT %add = f32[8] add(%gte0, %gte1)
}
)";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> m,
      ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
  ComputationLayout computation_layout = m->entry_computation_layout();

  // Set the first parameter layout to be in host memory space.
  Layout layout = LayoutUtil::MakeLayout({0});
  layout.set_memory_space(Layout::kHostMemorySpace);
  computation_layout.mutable_parameter_layout(0)->ResetLayout(layout, {0});
  // Clear layout for the second element of the parameter tuple.
  computation_layout.mutable_parameter_layout(0)->Clear({1});

  EXPECT_FALSE(computation_layout.parameter_layout(0).LayoutIsSet());
  AssignLayouts(m.get(), &computation_layout);
  // Memory space should be preserved.
  EXPECT_EQ(computation_layout.parameter_layout(0)
                .shape()
                .tuple_shapes(0)
                .layout()
                .memory_space(),
            Layout::kHostMemorySpace);
  EXPECT_EQ(computation_layout.parameter_layout(0)
                .shape()
                .tuple_shapes(1)
                .layout()
                .memory_space(),
            Layout::kDefaultMemorySpace);
}

TEST_F(LayoutAssignmentTest, PreserveMemorySpaceOnConflict) {
  const char* module_str = R"(
HloModule test_module

ENTRY %PreserveMemorySpaceOnConflict {
  %param0 = (f32[2,3], f32[2,3]) parameter(0)
  %gte0 = f32[2,3] get-tuple-element(%param0), index=0
  %gte1 = f32[2,3] get-tuple-element(%param0), index=1
  ROOT %tuple = (f32[2,3], f32[2,3]) tuple(%gte0, %gte1)
}
)";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> m,
      ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
  ComputationLayout computation_layout = m->entry_computation_layout();

  // Parameter Element 0: layout {0,1}, host memory space. Element 1: AUTO.
  Layout param_layout0 = LayoutUtil::MakeLayout({0, 1});
  param_layout0.set_memory_space(Layout::kHostMemorySpace);
  computation_layout.mutable_parameter_layout(0)->ResetLayout(param_layout0,
                                                              {0});
  computation_layout.mutable_parameter_layout(0)->Clear({1});

  // Result Element 0: layout {1,0}, host memory space. Element 1: AUTO.
  Layout result_layout0 = LayoutUtil::MakeLayout({1, 0});
  result_layout0.set_memory_space(Layout::kHostMemorySpace);
  computation_layout.mutable_result_layout()->ResetLayout(result_layout0, {0});
  computation_layout.mutable_result_layout()->Clear({1});

  EXPECT_FALSE(computation_layout.parameter_layout(0).LayoutIsSet());
  EXPECT_FALSE(computation_layout.result_layout().LayoutIsSet());

  // This should compile successfully despite the conflict on Element 0.
  AssignLayouts(m.get(), &computation_layout);

  // Memory space should be preserved for both parameter and result.
  EXPECT_EQ(computation_layout.parameter_layout(0)
                .shape()
                .tuple_shapes(0)
                .layout()
                .memory_space(),
            Layout::kHostMemorySpace);
  EXPECT_EQ(computation_layout.parameter_layout(0)
                .shape()
                .tuple_shapes(1)
                .layout()
                .memory_space(),
            Layout::kDefaultMemorySpace);
  EXPECT_EQ(computation_layout.result_layout()
                .shape()
                .tuple_shapes(0)
                .layout()
                .memory_space(),
            Layout::kHostMemorySpace);
  EXPECT_EQ(computation_layout.result_layout()
                .shape()
                .tuple_shapes(1)
                .layout()
                .memory_space(),
            Layout::kDefaultMemorySpace);

  // Parameter layouts are mandatory. Thus the first parameter's layout is
  // different from the second.
  EXPECT_THAT(computation_layout.parameter_layout(0)
                  .shape()
                  .tuple_shapes(0)
                  .layout()
                  .minor_to_major(),
              ElementsAre(0, 1));
  EXPECT_THAT(computation_layout.parameter_layout(0)
                  .shape()
                  .tuple_shapes(1)
                  .layout()
                  .minor_to_major(),
              ElementsAre(1, 0));
  // The constrained result keeps its requested layout even though another
  // result has AUTO layout. A copy reconciles the conflicting parameter layout.
  EXPECT_THAT(computation_layout.result_layout()
                  .shape()
                  .tuple_shapes(0)
                  .layout()
                  .minor_to_major(),
              ElementsAre(1, 0));
  EXPECT_THAT(computation_layout.result_layout()
                  .shape()
                  .tuple_shapes(1)
                  .layout()
                  .minor_to_major(),
              ElementsAre(1, 0));
}

TEST_F(LayoutAssignmentTest, PreserveMemorySpaceOnlyLayout) {
  const char* module_str = R"(
HloModule test_module

ENTRY %PreserveMemorySpaceOnlyLayout {
  %param0 = f32[8,1024]{:S(5)} parameter(0)
  ROOT %copy = f32[8,1024] copy(%param0)
}
)";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> m,
      ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
  EXPECT_IS_OK(AssignLayoutsAndVerifyHlo(
      m.get(), m->mutable_entry_computation_layout()));

  // Layout should be set now (minor_to_major assigned).
  EXPECT_TRUE(m->entry_computation_layout().parameter_layout(0).LayoutIsSet());
  EXPECT_TRUE(m->entry_computation_layout()
                  .parameter_layout(0)
                  .MinorToMajorInLayoutIsSet());
  // Memory space should be preserved in the module's entry computation layout.
  EXPECT_EQ(m->entry_computation_layout()
                .parameter_layout(0)
                .shape()
                .layout()
                .memory_space(),
            Layout::kHostMemorySpace);
}

TEST_F(LayoutAssignmentTest, PreserveMemorySpaceOnlyAutoLayoutWithAliasing) {
  const char* module_str = R"(
HloModule test_module,
  entry_computation_layout={(f32[16,1024,2,1]{:S(16)}, f32[16,1024,2,1]{:S(18)}, f32[16,1024,2,1]{3,2,1,0})->(f32[16,1024,2,1]{:S(17)}, f32[16,2,1024,1]{3,2,1,0})},
  input_output_alias={ {0}: (0, {}, may-alias) }

ENTRY %main {
  %p0 = f32[16,1024,2,1] parameter(0)
  %p1 = f32[16,1024,2,1] parameter(1)
  %p2 = f32[16,1024,2,1] parameter(2)
  %add = f32[16,1024,2,1] add(%p0, %p2)
  %t0 = f32[16,2,1024,1] transpose(%add), dimensions={0,2,1,3}
  %cc0 = f32[16,2,1024,1]{3,2,1,0} custom-call(%t0),
    custom_call_target="fixed_call",
    operand_layout_constraints={f32[16,2,1024,1]{3,2,1,0}}
  %out0 = f32[16,1024,2,1] transpose(%cc0), dimensions={0,2,1,3}
  %t1 = f32[16,2,1024,1] transpose(%p1), dimensions={0,2,1,3}
  %cc1 = f32[16,2,1024,1]{3,2,1,0} custom-call(%t1),
    custom_call_target="fixed_call",
    operand_layout_constraints={f32[16,2,1024,1]{3,2,1,0}}
  ROOT %root = (f32[16,1024,2,1], f32[16,2,1024,1]) tuple(%out0, %cc1)
}
)";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> m,
      ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
  ASSERT_OK(AssignLayoutsAndVerifyHlo(m.get(),
                                      m->mutable_entry_computation_layout()));

  // Both the aliased parameter/output pair (p0 -> out0) and the read-only AUTO
  // parameter (p1) must resolve to {3,1,2,0} while preserving each entry's
  // distinct memory space (16, 17, 18).
  const Shape& p0_shape =
      m->entry_computation_layout().parameter_layout(0).shape();
  const Shape& p1_shape =
      m->entry_computation_layout().parameter_layout(1).shape();
  const Shape& out0_shape =
      m->entry_computation_layout().result_layout().shape().tuple_shapes(0);

  EXPECT_THAT(p0_shape.layout().minor_to_major(), ElementsAre(3, 1, 2, 0));
  EXPECT_EQ(p0_shape.layout().memory_space(), 16);
  EXPECT_THAT(out0_shape.layout().minor_to_major(), ElementsAre(3, 1, 2, 0));
  EXPECT_EQ(out0_shape.layout().memory_space(), 17);
  EXPECT_THAT(p1_shape.layout().minor_to_major(), ElementsAre(3, 1, 2, 0));
  EXPECT_EQ(p1_shape.layout().memory_space(), 18);
}

TEST_F(LayoutAssignmentTest, MixedTupleMemorySpaceOnlyAutoAndFixedLayouts) {
  const char* module_str = R"(
HloModule test_module,
  entry_computation_layout={((f32[16,1024,2,1]{:S(16)}, f32[16,1024,2,1]{3,2,1,0}))->(f32[16,2,1024,1]{3,2,1,0}, f32[16,1024,2,1]{3,2,1,0})}

ENTRY %main {
  %p = (f32[16,1024,2,1], f32[16,1024,2,1]) parameter(0)
  %g0 = f32[16,1024,2,1] get-tuple-element(%p), index=0
  %g1 = f32[16,1024,2,1] get-tuple-element(%p), index=1
  %t0 = f32[16,2,1024,1] transpose(%g0), dimensions={0,2,1,3}
  %cc0 = f32[16,2,1024,1]{3,2,1,0} custom-call(%t0),
    custom_call_target="fixed_call",
    operand_layout_constraints={f32[16,2,1024,1]{3,2,1,0}}
  ROOT %root = (f32[16,2,1024,1], f32[16,1024,2,1]) tuple(%cc0, %g1)
}
)";
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> m,
      ParseAndReturnVerifiedModule(module_str, GetModuleConfigForTest()));
  ASSERT_OK(AssignLayoutsAndVerifyHlo(m.get(),
                                      m->mutable_entry_computation_layout()));

  const Shape& p_shape =
      m->entry_computation_layout().parameter_layout(0).shape();
  EXPECT_THAT(p_shape.tuple_shapes(0).layout().minor_to_major(),
              ElementsAre(3, 1, 2, 0));
  EXPECT_EQ(p_shape.tuple_shapes(0).layout().memory_space(), 16);
  EXPECT_THAT(p_shape.tuple_shapes(1).layout().minor_to_major(),
              ElementsAre(3, 2, 1, 0));
  EXPECT_EQ(p_shape.tuple_shapes(1).layout().memory_space(),
            Layout::kDefaultMemorySpace);
}

TEST_F(LayoutAssignmentTest, OverwriteDiamondShapedConstraintsX) {
  // Check that we handle a diamond-shaped graph correctly.
  //      transpose
  //       /    \
  //     add    |
  //       \    /
  //        tuple

  auto b = HloComputation::Builder(TestName());
  Shape ashape = ShapeUtil::MakeShape(F32, {12, 8});
  Shape bshape = ShapeUtil::MakeShape(F32, {8, 12});
  auto param0 =
      b.AddInstruction(HloInstruction::CreateParameter(0, bshape, "input"));
  auto param1 =
      b.AddInstruction(HloInstruction::CreateParameter(1, ashape, "input"));
  auto transpose =
      b.AddInstruction(HloInstruction::CreateTranspose(ashape, param0, {1, 0}));
  auto add = b.AddInstruction(
      HloInstruction::CreateBinary(ashape, HloOpcode::kAdd, transpose, param1));
  b.AddInstruction(HloInstruction::CreateTuple({add, transpose}));
  auto m = CreateNewVerifiedModule();
  m->AddEntryComputation(b.Build());
  Shape ashape_major =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {12, 8}, {1, 0});
  Shape ashape_minor =
      ShapeUtil::MakeShapeWithDenseLayout(F32, {12, 8}, {0, 1});
  *m->mutable_entry_computation_layout()->mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeTupleShape({ashape_major, ashape_minor}));
  const Layout r2_dim0major = LayoutUtil::MakeLayout({1, 0});
  ForceParameterLayout(m.get(), 0, r2_dim0major);
  ForceParameterLayout(m.get(), 1, r2_dim0major);
  ASSERT_OK(AssignLayoutsToComputation(m.get()));
  EXPECT_THAT(m->entry_computation()->root_instruction()->operand(0)->shape(),
              ashape_major);
  EXPECT_THAT(add->operand(0)->shape().layout().minor_to_major(),
              add->operand(1)->shape().layout().minor_to_major());
  EXPECT_THAT(transpose->shape().layout().minor_to_major(), ElementsAre(0, 1));
}

// Tests that the layout assignment supports layout-constrained all-reduce with
// different operand layouts (b/146056839).
TEST_F(LayoutAssignmentTest, LayoutConstrainedAllReduce) {
  const char* module_str = R"(
HloModule test_module

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY entry_computation {
  param = (f32[8,4]{0,1}, f32[16,2]{0,1}) parameter(0)
  gte0 = f32[8,4] get-tuple-element(param), index=0
  gte1 = f32[16,2] get-tuple-element(param), index=1
  crs = (f32[8,4]{0,1}, f32[16,2]{1,0}) all-reduce(gte0, gte1),
    replica_groups={}, constrain_layout=true, to_apply=add
  gte2 = f32[8,4] get-tuple-element(crs), index=0
  gte3 = f32[16,2] get-tuple-element(crs), index=1
  ROOT result = (f32[8,4]{1,0}, f32[16,2]{1,0}) tuple(gte2, gte3)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape(), /*ignore_layouts=*/false);

  AssignLayouts(m.get(), &computation_layout);

  const HloInstruction* crs = FindInstruction(m.get(), "crs");
  ExpectTupleLayoutIs(crs->shape(), {{0, 1}, {1, 0}});
  ExpectLayoutIs(crs->operand(0)->shape(), {0, 1});
  ExpectLayoutIs(crs->operand(1)->shape(), {1, 0});
}

TEST_F(LayoutAssignmentTest, LayoutConstrainedAllToAll) {
  const char* module_str = R"(
HloModule test_module

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY entry_computation {
  param = (f32[16,4]{0,1}, f32[16,4]{1,0}) parameter(0)
  gte0 = f32[16,4] get-tuple-element(param), index=0
  gte1 = f32[16,4] get-tuple-element(param), index=1
  alltoall = (f32[16,4]{1,0}, f32[16,4]{1,0}) all-reduce(gte0, gte1),
    replica_groups={{0,1}}, constrain_layout=true, to_apply=add
  gte2 = f32[16,4] get-tuple-element(alltoall), index=0
  gte3 = f32[16,4] get-tuple-element(alltoall), index=1
  ROOT concat = f32[16,8]{0,1} concatenate(gte2, gte3), dimensions={1}
}
)";

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> m,
      ParseAndReturnVerifiedModule(module_str, /*replica_count=*/2));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape(), /*ignore_layouts=*/false);

  AssignLayouts(m.get(), &computation_layout);

  const HloInstruction* alltoall = FindInstruction(m.get(), "alltoall");
  ExpectTupleLayoutIs(alltoall->shape(), {{1, 0}, {1, 0}});
  ExpectLayoutIs(alltoall->operand(0)->shape(), {1, 0});
  ExpectLayoutIs(alltoall->operand(1)->shape(), {1, 0});
}

TEST_F(LayoutAssignmentTest, DynamicRoot) {
  const char* module_str = R"(
HloModule test_module

ENTRY entry_computation {
  param = f32[1,<=16]{0,1} parameter(0)
  ROOT abs = f32[1,<=16]{0,1} abs(param)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape(), /*ignore_layouts=*/false);
  computation_layout.mutable_result_layout()->ClearDynamicShape();

  AssignLayouts(m.get(), &computation_layout);

  const HloInstruction* abs = FindInstruction(m.get(), "abs");
  ExpectLayoutIs(abs->operand(0)->shape(), {0, 1});
  ExpectLayoutIs(abs->shape(), {0, 1});
  EXPECT_TRUE(abs->shape().is_dynamic_dimension(1));
}

// Test the ability to avoid copying across computations by reversing
// computation traversal order.
TEST_F(LayoutAssignmentTest, ReverseComputationOrderAvoidCopy) {
  const char* module_str = R"(
HloModule ComputationLayoutAvoidCopy

call_1 {
  %arg_tuple.1 = (f32[93184,4]) parameter(0)
  %get-tuple-element.1 = f32[93184,4] get-tuple-element(%arg_tuple.1), index=0
  ROOT %reshape.8494 = f32[2,512,364]{2,1,0} reshape(f32[93184,4]{1,0}%get-tuple-element.1)
}

on_true {
  %arg_tuple.1 = (f32[93184,4]) parameter(0)
  %get-tuple-element.1 = f32[93184,4] get-tuple-element(%arg_tuple.1), index=0
  ROOT %reshape.8493 = f32[2,512,364]{2,1,0} reshape(f32[93184,4]{1,0}%get-tuple-element.1)
}

on_false {
  %arg_tuple.2 = (f32[93184,4]) parameter(0)
  %get-tuple-element.3 = f32[93184,4] get-tuple-element(%arg_tuple.2), index=0
  %reshape.9717 = f32[2,512,364]{2,1,0} reshape(f32[93184,4]{1,0}%get-tuple-element.3)
  ROOT %add = f32[2,512,364] add(%reshape.9717, %reshape.9717)
}

ENTRY main {
  pred.1 = pred[] parameter(0)
  arg.2 = f32[93184,4]{1,0} parameter(1)
  arg_tuple.11 = (f32[93184,4]{1,0}) tuple(arg.2)
  call.1 = f32[2,512,364] call(arg_tuple.11), to_apply=call_1
  conditional = f32[2,512,364] conditional(pred.1, arg_tuple.11, arg_tuple.11),
                     true_computation=on_true, false_computation=on_false
  ROOT add = f32[2,512,364] add(call.1, conditional)
}
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShape(PRED, {}));
  *computation_layout.mutable_parameter_layout(1) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {93184, 4}, {0, 1}));
  *computation_layout.mutable_result_layout() = ShapeLayout(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 512, 364}, {0, 1, 2}));
  LayoutAssignment layout_assignment(&computation_layout);
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());
  const HloInstruction* call_1 = FindInstruction(m.get(), "reshape.8494");
  ExpectLayoutIs(call_1->shape(), {0, 1, 2});
  const HloInstruction* on_true = FindInstruction(m.get(), "reshape.8493");
  ExpectLayoutIs(on_true->shape(), {0, 1, 2});
  const HloInstruction* on_false = FindInstruction(m.get(), "reshape.9717");
  ExpectLayoutIs(on_false->shape(), {0, 1, 2});
}

// Test the ability to propagate operand constraints across multiple operations.
TEST_F(LayoutAssignmentTest, PropagateOperandLayout) {
  const char* module_str = R"(
HloModule ComputationPropagateOperandLayout

%scalar_add_computation.1 (scalar_lhs.1: f32[], scalar_rhs.1: f32[]) -> f32[] {
  %scalar_lhs.1 = f32[]{:T(256)} parameter(0)
  %scalar_rhs.1 = f32[]{:T(256)} parameter(1)
  ROOT %add.25 = f32[]{:T(256)} add(f32[]{:T(256)} %scalar_lhs.1, f32[]{:T(256)} %scalar_rhs.1)
}

ENTRY main {
  %convolution-base-dilated = f32[64,243,243,10]{0,3,2,1:T(8,128)} parameter(0)
  %reduce.13 = f32[64,243,243]{2,1,0:T(8,128)} parameter(1)
  %divide.2 = f32[64,243,243,10]{2,3,1,0:T(8,128)} parameter(2)
  %reshape.32 = f32[384,10,1,1]{0,1,3,2:T(8,128)} parameter(3)
  %subtract = f32[64,243,243,384]{3,0,2,1:T(8,128)} parameter(4)
  %constant = f32[]{:T(256)} constant(3779136)
  %broadcast.71 = f32[64,243,243,384]{3,0,2,1:T(8,128)} parameter(5)
  %broadcast.46 = f32[64,243,243,10] broadcast(f32[64,243,243] %reduce.13), dimensions={0,1,2}
  %subtract.14 = f32[64,243,243,10] subtract(f32[64,243,243,10] %convolution-base-dilated, f32[64,243,243,10] %broadcast.46)
  %multiply.22 = f32[64,243,243,10] multiply(f32[64,243,243,10] %subtract.14, f32[64,243,243,10]{2,3,1,0:T(8,128)} %divide.2)
  %convolution.9 = f32[64,243,243,384] convolution(f32[64,243,243,10] %multiply.22, f32[384,10,1,1] %reshape.32), window={size=1x1}, dim_labels=01bf_oi01->01bf
  %reduce.14 = f32[384] reduce(f32[64,243,243,384] %convolution.9, f32[]{:T(256)} %constant), dimensions={0,1,2}, to_apply=%scalar_add_computation.1
  %multiply.24 = f32[64,243,243,384] multiply(f32[64,243,243,384] %convolution.9, f32[64,243,243,384] %subtract)
  %reduce.15 = f32[384] reduce(f32[64,243,243,384] %multiply.24, f32[] %constant), dimensions={0,1,2}, to_apply=%scalar_add_computation.1
  %broadcast.47 = f32[64,243,243,384] broadcast(f32[] %constant), dimensions={}
  %multiply.23 = f32[64,243,243,384] multiply(f32[64,243,243,384] %convolution.9, f32[64,243,243,384] %broadcast.47)
  %broadcast.48 = f32[64,243,243,384]{3,2,1,0:T(8,128)} broadcast(f32[384]{0:T(512)} %reduce.14), dimensions={3}
  %subtract.15 = f32[64,243,243,384] subtract(f32[64,243,243,384] %multiply.23, f32[64,243,243,384] %broadcast.48)
  %broadcast.50 = f32[64,243,243,384] broadcast(f32[384] %reduce.15), dimensions={3}
  %multiply.25 = f32[64,243,243,384] multiply(f32[64,243,243,384] %broadcast.50, f32[64,243,243,384] %subtract)
  %divide.7 = f32[64,243,243,384]{3,0,2,1:T(8,128)} divide(f32[64,243,243,384] %multiply.25, f32[64,243,243,384] %broadcast.71)
  ROOT %subtract.17 = f32[64,243,243,384]{3,0,2,1:T(8,128)} subtract(f32[64,243,243,384] %subtract.15, f32[64,243,243,384] %divide.7)
}
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {64, 243, 243, 10},
                                                      {0, 3, 2, 1}));
  *computation_layout.mutable_parameter_layout(1) = ShapeLayout(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {64, 243, 243}, {2, 1, 0}));
  *computation_layout.mutable_parameter_layout(2) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {64, 243, 243, 10},
                                                      {2, 3, 1, 0}));
  *computation_layout.mutable_parameter_layout(3) = ShapeLayout(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {384, 10, 1, 1}, {0, 1, 3, 2}));
  *computation_layout.mutable_parameter_layout(4) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {64, 243, 243, 384},
                                                      {3, 0, 2, 1}));
  *computation_layout.mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {64, 243, 243, 384},
                                                      {3, 0, 2, 1}));
  LayoutAssignment layout_assignment(&computation_layout);
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());
  const HloInstruction* subtract_15 = FindInstruction(m.get(), "subtract.15");
  ExpectLayoutIs(subtract_15->shape(), {3, 0, 2, 1});
  const HloInstruction* broadcast_46 = FindInstruction(m.get(), "broadcast.46");
  ExpectLayoutIs(broadcast_46->shape(), {2, 3, 1, 0});
  const HloInstruction* subtract_14 = FindInstruction(m.get(), "subtract.14");
  ExpectLayoutIs(subtract_14->shape(), {2, 3, 1, 0});
}

// Test the ability to propagate operand constraints across multiple operations.
TEST_F(LayoutAssignmentTest, PropagateOperandLayout2) {
  const char* module_str = R"(
 HloModule TensorFlowGather, entry_computation_layout={(f32[32,650]{1,0},s32[16,1,18]{0,1,2})->f32[16,1,18,32]{3,1,2,0}}

 ENTRY %main (operand: f32[32,650], indices: s32[16,1,18]) -> f32[16,1,18,32] {
   %operand = f32[32,650]{1,0} parameter(0)
   %transpose = f32[650,32]{0,1} transpose(f32[32,650]{1,0} %operand), dimensions={1,0}
   %indices = s32[16,1,18]{0,1,2} parameter(1)
   %reshape.1 = s32[288,1]{1,0} reshape(s32[16,1,18]{0,1,2} %indices)
   %gather.1 = f32[288,1,32]{2,1,0} gather(f32[650,32]{0,1} %transpose, s32[288,1]{1,0} %reshape.1), offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1, slice_sizes={1,32}
   ROOT %reshape.3 = f32[16,1,18,32]{3,2,1,0} reshape(f32[288,1,32]{2,1,0} %gather.1)
 } )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));

  LayoutAssignment layout_assignment(m->mutable_entry_computation_layout());
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());
  const HloInstruction* reshape_1 = FindInstruction(m.get(), "reshape.1");
  ExpectLayoutIs(reshape_1->shape(), {1, 0});
  const HloInstruction* reshape_3 = FindInstruction(m.get(), "reshape.3");
  ExpectLayoutIs(reshape_3->shape(), {3, 1, 2, 0});
}

// Different instructions should not share buffers when assigning layout.
TEST_F(LayoutAssignmentTest, BreakBufferAliasAcrossInstructions) {
  const char* module_str = R"(
 HloModule break_alias_test, entry_computation_layout={(f32[256,8]{0,1})->f32[256,8]{1,0}}

called_computation {
  init = f32[256,8]{1,0:T(8)} parameter(0)
  one = f32[] constant(1)
  ones = f32[256,8] broadcast(one), dimensions={}
  ROOT add = f32[256,8] add(init, ones)
}

ENTRY main {
  init = f32[256,8] parameter(0)
  ROOT start = f32[256,8]{1,0} custom-call(init), custom_call_target="baz", to_apply=called_computation, custom_call_has_side_effect=true, output_to_operand_aliasing={{}: (0, {})}, metadata={}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  LayoutAssignment layout_assignment(m->mutable_entry_computation_layout());
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());
  const HloInstruction* param =
      m->entry_computation()->parameter_instruction(0);
  ExpectLayoutIs(param->shape(), {0, 1});
  const HloInstruction* root = m->entry_computation()->root_instruction();
  ExpectLayoutIs(root->shape(), {1, 0});
  // Expecting a copy before custom call to reconcile the different layouts.
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kCopy);
}

// Test the ability to enforce a partially specified parameter constraint.
TEST_F(LayoutAssignmentTest, PartialEntryParameterLayout) {
  const char* module_str = R"(
 HloModule EntryLayout, entry_computation_layout={(f32[32,650]{1,0},s32[16,1,18]{0,1,2})->(f32[650,32]{1,0},s32[18,16,1]{0,1,2})}

 ENTRY %main {
   operand = f32[32,650] parameter(0)
   transpose = transpose(operand), dimensions={1,0}
   indices = s32[16,1,18] parameter(1)
   transpose_indices = transpose(indices), dimensions={2,0,1}
   ROOT t = tuple(transpose, transpose_indices)
 } )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  // Allow propagation only to parameter 0
  m->mutable_entry_computation_layout()->mutable_parameter_layout(0)->Clear();

  LayoutAssignment layout_assignment(m->mutable_entry_computation_layout());
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());
  // Assign bitcasting layout to parameter 0
  ExpectLayoutIs(m->entry_computation_layout().parameter_layout(0).shape(),
                 {0, 1});
  // Parameter layout that is set is unmodified.
  ExpectLayoutIs(m->entry_computation_layout().parameter_layout(1).shape(),
                 {0, 1, 2});
}

// Test the ability to enforce tuple constraint with no result constraint.
TEST_F(LayoutAssignmentTest, TupleEntryParameterLayoutNoResultConstraint) {
  const char* module_str = R"(
 HloModule EntryLayout, entry_computation_layout={((f32[32,650]{0,1},s32[16,1,18]{0,1,2}))->(f32[208,100]{1,0},s32[2,144]{1,0})}

 ENTRY %main {
   p = (f32[32,650],s32[16,1,18]) parameter(0)
   operand = f32[32,650] get-tuple-element(p), index=0
   reshape = f32[208,100] reshape(operand)
   indices = s32[16,1,18] get-tuple-element(p), index=1
   reshape_indices = s32[2,144] reshape(indices)
   ROOT t = tuple(reshape, reshape_indices)
 } )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  // Allow propagation only to parameter 0
  m->mutable_entry_computation_layout()->mutable_result_layout()->Clear();

  LayoutAssignment layout_assignment(m->mutable_entry_computation_layout());
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());
  // Assign bitcasting layout to parameter 0
  ExpectLayoutIs(
      m->entry_computation_layout().parameter_layout(0).shape().tuple_shapes(0),
      {0, 1});
  // Parameter layout that is set is unmodified.
  ExpectLayoutIs(
      m->entry_computation_layout().parameter_layout(0).shape().tuple_shapes(1),
      {0, 1, 2});
}

// Test the ability to enforce tuple constraint with no result constraint and
// one tuple element not specified.
TEST_F(LayoutAssignmentTest,
       PartialTupleEntryParameterLayoutNoResultConstraint) {
  const char* module_str = R"(
 HloModule EntryLayout, entry_computation_layout={((f32[32,650]{0,1},s32[16,1,18]{0,1,2}))->(f32[208,100]{1,0},s32[2,144]{1,0})}

 ENTRY %main {
   p = (f32[32,650],s32[16,1,18]) parameter(0)
   operand = f32[32,650] get-tuple-element(p), index=0
   reshape = f32[208,100] reshape(operand)
   indices = s32[16,1,18] get-tuple-element(p), index=1
   reshape_indices = s32[2,144] reshape(indices)
   ROOT t = tuple(reshape, reshape_indices)
 } )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  // Allow propagation only to parameter 0
  m->mutable_entry_computation_layout()->mutable_result_layout()->Clear();
  m->mutable_entry_computation_layout()->mutable_parameter_layout(0)->Clear(
      {1});

  LayoutAssignment layout_assignment(m->mutable_entry_computation_layout());
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());
  // Assign bitcasting layout to parameter 0
  ExpectLayoutIs(
      m->entry_computation_layout().parameter_layout(0).shape().tuple_shapes(0),
      {0, 1});
  // Parameter layout that is set is unmodified.
  ExpectLayoutIs(
      m->entry_computation_layout().parameter_layout(0).shape().tuple_shapes(1),
      {2, 1, 0});
}

// Test the ability to enforce aliasing .
TEST_F(LayoutAssignmentTest, AliasParameterAndOutput) {
  const char* module_str = R"(
 HloModule EntryAlias, input_output_alias={ {}: (0, {}, may-alias) }

 ENTRY %main {
   p0 = f32[65,65] parameter(0)
   p1 = f32[4225] parameter(1)
   r = f32[65,65] reshape(p1)
   a = add(p0,r)
   ROOT t = transpose(a), dimensions={1,0}
 } )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  m->mutable_entry_computation_layout()->SetToDefaultLayout();
  m->mutable_entry_computation_layout()->mutable_result_layout()->Clear();
  m->mutable_entry_computation_layout()->mutable_parameter_layout(0)->Clear();

  LayoutAssignment layout_assignment(m->mutable_entry_computation_layout());
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());
  EXPECT_EQ(m->entry_computation_layout().result_layout().shape(),
            m->entry_computation_layout().parameter_layout(0).shape());
}

// Test the ability to enforce aliasing .
TEST_F(LayoutAssignmentTest, AliasUnconstrainedParamterWithConstrainedOutput) {
  const char* module_str = R"(
 HloModule EntryAlias, input_output_alias={ {}: (0, {}, may-alias) }

 ENTRY %main {
   p0 = f32[65,65] parameter(0)
   p1 = f32[4225] parameter(1)
   r = f32[65,65] reshape(p1)
   a = add(p0,r)
   ROOT t = transpose(a), dimensions={1,0}
 } )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  m->mutable_entry_computation_layout()->SetToDefaultLayout();
  m->mutable_entry_computation_layout()->mutable_parameter_layout(0)->Clear();

  LayoutAssignment layout_assignment(m->mutable_entry_computation_layout());
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());
  EXPECT_EQ(m->entry_computation_layout().result_layout().shape(),
            m->entry_computation_layout().parameter_layout(0).shape());
}

TEST_F(LayoutAssignmentTest, AliasConstrainedParamterWithUnconstrainedOutput) {
  const char* module_str = R"(
 HloModule EntryAlias, input_output_alias={ {}: (0, {}, may-alias) }

 ENTRY %main {
   p0 = f32[65,65] parameter(0)
   p1 = f32[4225] parameter(1)
   r = f32[65,65] reshape(p1)
   a = add(p0,r)
   ROOT t = transpose(a), dimensions={1,0}
 } )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  m->mutable_entry_computation_layout()->SetToDefaultLayout();
  m->mutable_entry_computation_layout()->mutable_result_layout()->Clear();

  LayoutAssignment layout_assignment(m->mutable_entry_computation_layout());
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());
  EXPECT_EQ(m->entry_computation_layout().result_layout().shape(),
            m->entry_computation_layout().parameter_layout(0).shape());
}

TEST_F(LayoutAssignmentTest, NestedTupleInLoop) {
  const char* module_str = R"(
HloModule Module

condition  {
    p = (f32[100,100], (f32[100,100], u32[], token[])) parameter(0)
    ROOT lt = pred[] constant(1)
}

body {
    p = (f32[100,100], (f32[100,100], u32[], token[])) parameter(0)

    t1 = f32[100,100] get-tuple-element(p), index=0
    t = (f32[100,100], u32[], token[]) get-tuple-element(p), index=1
    sdone = token[] send-done(t), channel_id=1,
      frontend_attributes={
       _xla_send_recv_pipeline="0"
      }
    tk = token[] after-all()
    snd = (f32[100,100], u32[], token[]) send(t1, tk), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }
    a = add(t1, t1)
    ROOT tup =  tuple(a, snd)
}

ENTRY %main {
    p0 = f32[100,100] parameter(0)
    tk = token[] after-all()
    snd = (f32[100,100], u32[], token[]) send(p0, tk), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }
    t = tuple(p0, snd)
    loop = while(t), condition=condition, body=body
    ssend = (f32[100,100], u32[], token[]) get-tuple-element(loop), index=1
    sdone = token[] send-done(ssend), channel_id=1,
      frontend_attributes={
       _xla_send_recv_pipeline="0"
      }
    ROOT result = f32[100,100] get-tuple-element(loop), index=0
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));

  LayoutAssignment layout_assignment(m->mutable_entry_computation_layout());
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());
}

TEST_F(LayoutAssignmentTest, WorksWithWhileLoopWithoutLayout) {
  const char* module_str = R"(
HloModule t

while_condition {
  tuple = (f32[5,16], u32[]) parameter(0)
  i = u32[] get-tuple-element(tuple), index=1
  n = u32[] constant(8)
  ROOT predicate = pred[] compare(i, n), direction=LT
}

while_body {
  tuple = (f32[5,16], u32[]) parameter(0)
  input = f32[5,16] get-tuple-element(tuple), index=0
  i = u32[] get-tuple-element(tuple), index=1
  c1 = u32[] constant(1)
  i_ = add(i, c1)
  output = add(input, input)
  ROOT tuple1 = (f32[5,16], u32[]) tuple(output, i_)
}

ENTRY main {
  input = f32[5,16] parameter(0)
  c0 = u32[] constant(0)
  tuple = (f32[5,16], u32[]) tuple(input, c0)
  tuple_ = (f32[5,16], u32[]) while(tuple), condition=while_condition, body=while_body
  ROOT output_ = f32[5,16] get-tuple-element(tuple_), index=0
})";

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> m,
      ParseAndReturnUnverifiedModule(
          module_str, {}, HloParserOptions().set_fill_missing_layouts(false)));
  EXPECT_OK(RunLayoutAssignmentPass(m.get()));
}

TEST_F(LayoutAssignmentTest, RespectsDisableWhileLoopCopies) {
  const char* module_str = R"(
HloModule t

while_condition {
  tuple = (f32[5,16]{1,0}, u32[]) parameter(0)
  i = u32[] get-tuple-element(tuple), index=1
  n = u32[] constant(8)
  ROOT predicate = pred[] compare(i, n), direction=LT
}

while_body {
  tuple = (f32[5,16]{1,0}, u32[]) parameter(0)
  input = f32[5,16]{0,1} get-tuple-element(tuple), index=0
  i = u32[] get-tuple-element(tuple), index=1
  c1 = u32[] constant(1)
  i_ = add(i, c1)
  ROOT tuple1 = (f32[5,16]{0,1}, u32[]) tuple(input, i_)
}

ENTRY main {
  input = f32[5,16]{1,0} parameter(0)
  c0 = u32[] constant(0)
  tuple = (f32[5,16]{1,0}, u32[]) tuple(input, c0)
  tuple_ = (f32[5,16]{1,0}, u32[]) while(tuple), condition=while_condition, body=while_body, frontend_attributes={xla_disable_while_loop_copies="true"}
  ROOT output_ = f32[5,16]{1,0} get-tuple-element(tuple_), index=0
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  EXPECT_OK(RunLayoutAssignmentPass(m.get()));
  HloComputation* body = m->GetComputationWithName("while_body");
  ASSERT_NE(body, nullptr);
  EXPECT_NE(body->root_instruction()->opcode(), HloOpcode::kCopy);
}

TEST_F(LayoutAssignmentTest, RespectsDisableWhileLoopCopiesOperandConstraint) {
  const char* module_str = R"(
HloModule t

while_condition {
  tuple = (s32[2,8]{1,0}, u32[]) parameter(0)
  i = u32[] get-tuple-element(tuple), index=1
  n = u32[] constant(8)
  ROOT predicate = pred[] compare(i, n), direction=LT
}

while_body {
  tuple = (s32[2,8]{1,0}, u32[]) parameter(0)
  input = s32[2,8]{1,0} get-tuple-element(tuple), index=0
  i = u32[] get-tuple-element(tuple), index=1
  c1 = u32[] constant(1)
  i_ = add(i, c1)
  custom = s32[2,8]{0,1} custom-call(input), custom_call_target="baz",
    operand_layout_constraints={s32[2,8]{0,1}}
  ROOT tuple1 = (s32[2,8]{0,1}, u32[]) tuple(custom, i_)
}

ENTRY main {
  input = s32[2,8]{1,0} parameter(0)
  c0 = u32[] constant(0)
  tuple = (s32[2,8]{1,0}, u32[]) tuple(input, c0)
  tuple_ = (s32[2,8]{1,0}, u32[]) while(tuple), condition=while_condition, body=while_body, frontend_attributes={xla_disable_while_loop_copies="true"}
  ROOT output_ = s32[2,8]{1,0} get-tuple-element(tuple_), index=0
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  EXPECT_OK(RunLayoutAssignmentPass(m.get()));
  HloComputation* body = m->GetComputationWithName("while_body");
  ASSERT_NE(body, nullptr);
  for (HloInstruction* inst : body->instructions()) {
    EXPECT_NE(inst->opcode(), HloOpcode::kCopy);
  }
  const Shape& body_param_shape = body->parameter_instruction(0)->shape();
  ExpectLayoutIs(ShapeUtil::GetSubshape(body_param_shape, {0}), {0, 1});
}

TEST_F(LayoutAssignmentTest,
       RespectsDisableWhileLoopCopiesWithConditionalSubcomputation) {
  const char* module_str = R"(
HloModule t

while_condition {
  tuple = (s32[2,8]{1,0}, u32[], pred[]) parameter(0)
  i = u32[] get-tuple-element(tuple), index=1
  n = u32[] constant(8)
  ROOT predicate = pred[] compare(i, n), direction=LT
}

branch_true {
  arg = s32[2,8]{1,0} parameter(0)
  ROOT custom = s32[2,8]{0,1} custom-call(arg), custom_call_target="baz",
    operand_layout_constraints={s32[2,8]{0,1}}
}

branch_false {
  ROOT arg = s32[2,8]{1,0} parameter(0)
}

while_body {
  tuple = (s32[2,8]{1,0}, u32[], pred[]) parameter(0)
  input = s32[2,8]{1,0} get-tuple-element(tuple), index=0
  i = u32[] get-tuple-element(tuple), index=1
  p = pred[] get-tuple-element(tuple), index=2
  c1 = u32[] constant(1)
  i_ = add(i, c1)
  cond = s32[2,8]{0,1} conditional(p, input, input), true_computation=branch_true, false_computation=branch_false
  ROOT tuple1 = (s32[2,8]{0,1}, u32[], pred[]) tuple(cond, i_, p)
}

ENTRY main {
  input = s32[2,8]{1,0} parameter(0)
  c0 = u32[] constant(0)
  p0 = pred[] constant(true)
  tuple = (s32[2,8]{1,0}, u32[], pred[]) tuple(input, c0, p0)
  tuple_ = (s32[2,8]{1,0}, u32[], pred[]) while(tuple), condition=while_condition, body=while_body, frontend_attributes={xla_disable_while_loop_copies="true"}
  ROOT output_ = s32[2,8]{1,0} get-tuple-element(tuple_), index=0
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  EXPECT_OK(RunLayoutAssignmentPass(m.get()));

  HloComputation* body = m->GetComputationWithName("while_body");
  ASSERT_NE(body, nullptr);
  for (HloInstruction* inst : body->instructions()) {
    EXPECT_NE(inst->opcode(), HloOpcode::kCopy);
  }

  HloComputation* branch_true = m->GetComputationWithName("branch_true");
  ASSERT_NE(branch_true, nullptr);
  for (HloInstruction* inst : branch_true->instructions()) {
    EXPECT_NE(inst->opcode(), HloOpcode::kCopy);
  }
  ExpectLayoutIs(branch_true->parameter_instruction(0)->shape(), {0, 1});
  ExpectLayoutIs(branch_true->root_instruction()->shape(), {0, 1});

  HloComputation* branch_false = m->GetComputationWithName("branch_false");
  ASSERT_NE(branch_false, nullptr);
  for (HloInstruction* inst : branch_false->instructions()) {
    EXPECT_NE(inst->opcode(), HloOpcode::kCopy);
  }
  ExpectLayoutIs(branch_false->parameter_instruction(0)->shape(), {0, 1});
  ExpectLayoutIs(branch_false->root_instruction()->shape(), {0, 1});

  HloInstruction* cond = FindInstruction(m.get(), "cond");
  ASSERT_NE(cond, nullptr);
  ExpectLayoutIs(cond->shape(), {0, 1});

  const Shape& body_param_shape = body->parameter_instruction(0)->shape();
  ExpectLayoutIs(ShapeUtil::GetSubshape(body_param_shape, {0}), {0, 1});
  ExpectLayoutIs(ShapeUtil::GetSubshape(body->root_instruction()->shape(), {0}),
                 {0, 1});
}

// Verifies that in a while loop with xla_disable_while_loop_copies="true",
// layout constraints propagate through elementwise operations into and out of
// conditional subcomputations without inserting copies anywhere in the loop.
TEST_F(LayoutAssignmentTest,
       RespectsDisableWhileLoopCopiesWithConditionalElementwiseSubcomputation) {
  // The while loop body contains elementwise ops feeding a conditional, whose
  // branch_true contains elementwise ops feeding a {0, 1} constrained custom
  // call, while branch_false contains elementwise subtraction. The conditional
  // output is further consumed by elementwise addition before the loop root.
  const char* module_str = R"(
HloModule t

while_condition {
  tuple = (s32[2,8]{1,0}, u32[], pred[]) parameter(0)
  i = u32[] get-tuple-element(tuple), index=1
  n = u32[] constant(8)
  ROOT predicate = pred[] compare(i, n), direction=LT
}

branch_true {
  arg = (s32[2,8]{1,0}, s32[2,8]{1,0}) parameter(0)
  a = s32[2,8]{1,0} get-tuple-element(arg), index=0
  b = s32[2,8]{1,0} get-tuple-element(arg), index=1
  c = s32[2,8] add(a, b)
  d = s32[2,8] multiply(c, b)
  ROOT custom = s32[2,8]{0,1} custom-call(d), custom_call_target="baz",
    operand_layout_constraints={s32[2,8]{0,1}}
}

branch_false {
  arg = (s32[2,8]{1,0}, s32[2,8]{1,0}) parameter(0)
  a = s32[2,8]{1,0} get-tuple-element(arg), index=0
  b = s32[2,8]{1,0} get-tuple-element(arg), index=1
  ROOT sub = s32[2,8] subtract(a, b)
}

while_body {
  tuple = (s32[2,8]{1,0}, u32[], pred[]) parameter(0)
  input = s32[2,8]{1,0} get-tuple-element(tuple), index=0
  i = u32[] get-tuple-element(tuple), index=1
  p = pred[] get-tuple-element(tuple), index=2
  c1 = u32[] constant(1)
  i_ = add(i, c1)
  c2 = s32[] constant(2)
  bcast = s32[2,8] broadcast(c2), dimensions={}
  input_mul = s32[2,8] multiply(input, bcast)
  branch_arg = (s32[2,8], s32[2,8]) tuple(input, input_mul)
  cond = s32[2,8]{0,1} conditional(p, branch_arg, branch_arg), true_computation=branch_true, false_computation=branch_false
  cond_add = s32[2,8] add(cond, bcast)
  ROOT tuple1 = (s32[2,8]{0,1}, u32[], pred[]) tuple(cond_add, i_, p)
}

ENTRY main {
  input = s32[2,8]{1,0} parameter(0)
  c0 = u32[] constant(0)
  p0 = pred[] constant(true)
  tuple = (s32[2,8]{1,0}, u32[], pred[]) tuple(input, c0, p0)
  tuple_ = (s32[2,8]{1,0}, u32[], pred[]) while(tuple), condition=while_condition, body=while_body, frontend_attributes={xla_disable_while_loop_copies="true"}
  ROOT output_ = s32[2,8]{1,0} get-tuple-element(tuple_), index=0
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  EXPECT_OK(RunLayoutAssignmentPass(m.get()));

  // Verify no copies were inserted in the while loop body around the
  // conditional.
  HloComputation* body = m->GetComputationWithName("while_body");
  ASSERT_NE(body, nullptr);
  for (HloInstruction* inst : body->instructions()) {
    EXPECT_NE(inst->opcode(), HloOpcode::kCopy);
  }

  // Verify branch_true adopted {0, 1} throughout with no parameter copies.
  HloComputation* branch_true = m->GetComputationWithName("branch_true");
  ASSERT_NE(branch_true, nullptr);
  for (HloInstruction* inst : branch_true->instructions()) {
    EXPECT_NE(inst->opcode(), HloOpcode::kCopy);
  }
  ExpectLayoutIs(ShapeUtil::GetSubshape(
                     branch_true->parameter_instruction(0)->shape(), {0}),
                 {0, 1});
  ExpectLayoutIs(ShapeUtil::GetSubshape(
                     branch_true->parameter_instruction(0)->shape(), {1}),
                 {0, 1});
  ExpectLayoutIs(branch_true->root_instruction()->shape(), {0, 1});

  // Verify branch_false adopted {0, 1} matching branch_true without copies.
  HloComputation* branch_false = m->GetComputationWithName("branch_false");
  ASSERT_NE(branch_false, nullptr);
  for (HloInstruction* inst : branch_false->instructions()) {
    EXPECT_NE(inst->opcode(), HloOpcode::kCopy);
  }
  ExpectLayoutIs(ShapeUtil::GetSubshape(
                     branch_false->parameter_instruction(0)->shape(), {0}),
                 {0, 1});
  ExpectLayoutIs(ShapeUtil::GetSubshape(
                     branch_false->parameter_instruction(0)->shape(), {1}),
                 {0, 1});
  ExpectLayoutIs(branch_false->root_instruction()->shape(), {0, 1});

  // Verify the conditional instruction and while loop state share layout {0,
  // 1}.
  HloInstruction* cond = FindInstruction(m.get(), "cond");
  ASSERT_NE(cond, nullptr);
  ExpectLayoutIs(cond->shape(), {0, 1});

  const Shape& body_param_shape = body->parameter_instruction(0)->shape();
  ExpectLayoutIs(ShapeUtil::GetSubshape(body_param_shape, {0}), {0, 1});
  ExpectLayoutIs(ShapeUtil::GetSubshape(body->root_instruction()->shape(), {0}),
                 {0, 1});
}

TEST_F(LayoutAssignmentTest, HloBufferLayoutUnconstrained) {
  const char* module_str = R"(
  HloModule test
  ENTRY test_computation {
    c1 = s32[] constant(1)
    init = s32[2,8] broadcast(c1), dimensions={}
    b0 = b(s32[2,8]) custom-call(init), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    b1 = b(s32[2,8]) custom-call(b0), custom_call_target="CallBack_AddOne",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT v = s32[2,8] custom-call(b1), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(
                           module_str, /*config=*/{},
                           HloParserOptions().set_fill_missing_layouts(false)));

  ComputationLayout computation_layout = m->entry_computation_layout();
  AssignLayouts(m.get(), &computation_layout);

  // Verify that the computation result gets the default layout.
  const HloInstruction* custom_call =
      m->entry_computation()->root_instruction();
  ExpectLayoutIs(custom_call->shape(), {1, 0});
  ExpectLayoutIs(custom_call->operand(0)->shape(), {1, 0});
}

TEST_F(LayoutAssignmentTest, HloBufferLayoutConstrainedComputationOutput) {
  const char* module_str = R"(
  HloModule test
  ENTRY test_computation {
    c1 = s32[] constant(1)
    init = s32[2,8] broadcast(c1), dimensions={}
    b0 = b(s32[2,8]) custom-call(init), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    b1 = b(s32[2,8]) custom-call(b0), custom_call_target="CallBack_AddOne",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT v = s32[2,8] custom-call(b1), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(
                           module_str, /*config=*/{},
                           HloParserOptions().set_fill_missing_layouts(false)));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  *computation_layout.mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 8}, {0, 1}));
  AssignLayouts(m.get(), &computation_layout);

  // Verify that the computation result gets the layout set by
  // `computation_layout`.
  const HloInstruction* custom_call =
      m->entry_computation()->root_instruction();
  ExpectLayoutIs(custom_call->shape(), {0, 1});
  ExpectLayoutIs(custom_call->operand(0)->shape(), {0, 1});
}

TEST_F(LayoutAssignmentTest, CustomCallAliasingOperandToSimpleResult) {
  const char* module_str = R"(
  HloModule test
  ENTRY test_computation {
    param = s32[2,8] parameter(0)
    ROOT b0 = s32[2,8] custom-call(param),
      custom_call_target="something", output_to_operand_aliasing={{}: (0, {})}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(
                           module_str, /*config=*/{},
                           HloParserOptions().set_fill_missing_layouts(false)));
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  *computation_layout->mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 8}, {0, 1}));
  AssignLayouts(m.get(), computation_layout);
  // Verify that the computation result gets the parameterlayout.
  const HloInstruction* custom_call =
      m->entry_computation()->root_instruction();
  ExpectLayoutIs(custom_call->shape(), {0, 1});
  ExpectLayoutIs(custom_call->operand(0)->shape(), {0, 1});
}

TEST_F(LayoutAssignmentTest, CustomCallAliasingOperandToTupleResult) {
  const char* module_str = R"(
  HloModule test
  ENTRY test_computation {
    param = s32[2,8] parameter(0)
    ROOT b0 = (s32[2,8], s32[2,8]) custom-call(param),
      custom_call_target="something", output_to_operand_aliasing={{0}: (0, {})}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(
                           module_str, /*config=*/{},
                           HloParserOptions().set_fill_missing_layouts(false)));
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  *computation_layout->mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 8}, {0, 1}));
  AssignLayouts(m.get(), computation_layout);
  // Verify that result-0 gets the parameter layout, and result-1 gets the
  // default layout.
  const HloInstruction* custom_call =
      m->entry_computation()->root_instruction();
  ExpectLayoutIs(custom_call->shape().tuple_shapes(0), {0, 1});
  ExpectLayoutIs(custom_call->shape().tuple_shapes(1), {1, 0});
}

// This tests forward propagation in a buffer chain.
TEST_F(LayoutAssignmentTest, BufferChainLayoutConstrainedComputationInput) {
  const char* module_str = R"(
  HloModule test
  ENTRY test_computation {
    init = s32[2,8] parameter(0)
    b0 = b(s32[2,8]) custom-call(init), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    b1 = b(s32[2,8]) custom-call(b0), custom_call_target="CallBack_AddOne",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT v = s32[2,8] custom-call(b1), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(
                           module_str, /*config=*/{},
                           HloParserOptions().set_fill_missing_layouts(false)));
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  *computation_layout->mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 8}, {0, 1}));
  auto status = AssignLayoutsAndVerifyHlo(m.get(), computation_layout);
  EXPECT_TRUE(status.ok());
  EXPECT_EQ(FindInstruction(m.get(), HloOpcode::kCopy), nullptr);
  // Verify that Unpin custom-call gets the input parameter layout for its
  // operand and result.
  const HloInstruction* unpin = m->entry_computation()->root_instruction();
  ExpectLayoutIs(unpin->shape(), {0, 1});
  ExpectLayoutIs(unpin->operand(0)->shape(), {0, 1});
}

// This tests backward propagation in a buffer chain.
TEST_F(LayoutAssignmentTest, BufferChainLayoutConstrainedComputationOutput) {
  const char* module_str = R"(
  HloModule test
  ENTRY test_computation {
    init = s32[2,8] parameter(0)
    b0 = b(s32[2,8]) custom-call(init), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    b1 = b(s32[2,8]) custom-call(b0), custom_call_target="CallBack_AddOne",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT v = s32[2,8] custom-call(b1), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(
                           module_str, /*config=*/{},
                           HloParserOptions().set_fill_missing_layouts(false)));
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  *computation_layout->mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 8}, {0, 1}));
  auto status = AssignLayoutsAndVerifyHlo(m.get(), computation_layout);
  EXPECT_TRUE(status.ok());
  EXPECT_EQ(FindInstruction(m.get(), HloOpcode::kCopy), nullptr);
  // Verify that the Pin custom-call gets the computation result layout for its
  // operand and result.
  const HloInstruction* pin = FindInstruction(m.get(), "b0");
  ExpectLayoutIs(pin->shape(), {0, 1});
  ExpectLayoutIs(pin->operand(0)->shape(), {0, 1});
}

// This shows the correct way of specifying the layout of a buffer is to use
// the operand_layout_constraints attribute on the Pin instruction. This is
// because Pin is the starting point of a buffer chain, and layout assignment
// inserts a copy when it sees an operand with layout constraints, regardless
// whether the operand is a buffer or non-buffer.
TEST_F(LayoutAssignmentTest, BufferChainLayoutConstrainedPin) {
  const char* module_str = R"(
  HloModule test
  ENTRY test_computation {
    init = s32[2,8] parameter(0)
    b0 = b(s32[2,8]{0,1}) custom-call(init), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})},
      operand_layout_constraints={s32[2,8]{0,1}}
    b1 = b(s32[2,8]) custom-call(b0), custom_call_target="CallBack_AddOne",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT v = s32[2,8] custom-call(b1), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(
                           module_str, /*config=*/{},
                           HloParserOptions().set_fill_missing_layouts(false)));
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  auto status = AssignLayoutsAndVerifyHlo(m.get(), computation_layout);
  EXPECT_TRUE(status.ok());

  // Verify that the operand_layout_constraints is propagated to the Unpin
  // custom-call along the buffer chain.
  const HloInstruction* unpin = m->entry_computation()->root_instruction();
  ExpectLayoutIs(unpin->shape(), {0, 1});
  ExpectLayoutIs(unpin->operand(0)->shape(), {0, 1});

  // Verify that the operand of the Pin instruction is a copy with the needed
  // layout change.
  Layout layout01 = LayoutUtil::MakeLayout({0, 1});

  EXPECT_THAT(
      FindInstruction(m.get(), "b0"),
      GmockMatch(m::CustomCall(m::Copy(m::Parameter(0).WithShape(
                                   m::Shape().WithLayoutEqualTo(&layout01))))
                     .WithShape(m::Shape().WithLayoutEqualTo(&layout01))));
}

// This shows an incorrect way of specifying the layout of a buffer, causing a
// copy of the buffer.
TEST_F(LayoutAssignmentTest, BufferChainLayoutConstrainedNotPin) {
  const char* module_str = R"(
  HloModule test
  ENTRY test_computation {
    init = s32[2,8] parameter(0)
    b0 = b(s32[2,8]) custom-call(init), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})}
    b1 = b(s32[2,8]{0,1}) custom-call(b0), custom_call_target="CallBack_AddOne",
      output_to_operand_aliasing={{}: (0, {})},
      operand_layout_constraints={b(s32[2,8]{0,1})}
    ROOT v = s32[2,8] custom-call(b1), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";
  // We can't user VerifiedHloModule as its destructor gives an error for an
  // invalid HloModule..
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnUnverifiedModule(
                           module_str, /*config=*/{},
                           HloParserOptions().set_fill_missing_layouts(false)));
  HloVerifier verifier(/*layout_sensitive=*/false,
                       /*allow_mixed_precision=*/false);
  EXPECT_TRUE(verifier.Run(m.get()).ok());
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  auto status = AssignLayoutsAndVerifyHlo(m.get(), computation_layout);
  EXPECT_FALSE(status.ok());
  EXPECT_NE(FindInstruction(m.get(), HloOpcode::kCopy), nullptr);
  EXPECT_THAT(status.status().message(),
              ::testing::HasSubstr(
                  "Seen buffers while buffers aren't allowed in this context"));
}

// This shows that in general, inconsistent layout constraints for a buffer
// chain can cause a copy of the buffer and trigger verification errors.
TEST_F(LayoutAssignmentTest, BufferChainLayoutInconsistentConstrains) {
  const char* module_str = R"(
  HloModule test
  ENTRY test_computation {
    init = s32[2,8] parameter(0)
    b0 = b(s32[2,8]{0,1}) custom-call(init), custom_call_target="Pin",
      output_to_operand_aliasing={{}: (0, {})},
      operand_layout_constraints={s32[2,8]{0,1}}
    b1 = b(s32[2,8]) custom-call(b0), custom_call_target="CallBack_AddOne",
      output_to_operand_aliasing={{}: (0, {})}
    ROOT v = s32[2,8] custom-call(b1), custom_call_target="Unpin",
      output_to_operand_aliasing={{}: (0, {})}
  })";
  // We can't user VerifiedHloModule as its destructor gives an error for an
  // invalid HloModule..
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnUnverifiedModule(
                           module_str, /*config=*/{},
                           HloParserOptions().set_fill_missing_layouts(false)));
  HloVerifier verifier(/*layout_sensitive=*/false,
                       /*allow_mixed_precision=*/false);
  EXPECT_TRUE(verifier.Run(m.get()).ok());
  ComputationLayout computation_layout = m->entry_computation_layout();
  // Create a layout constraint for the result that is inconsistent with the
  // layout of buffer chain, to trigger a copy of the buffer.
  *computation_layout.mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(S32, {2, 8}, {1, 0}));

  auto status = AssignLayoutsAndVerifyHlo(m.get(), &computation_layout);
  EXPECT_FALSE(status.ok());
  EXPECT_NE(FindInstruction(m.get(), HloOpcode::kCopy), nullptr);
  EXPECT_THAT(status.status().message(),
              ::testing::HasSubstr(
                  "Seen buffers while buffers aren't allowed in this context"));
}

// Verifies that scan participates in standard layout propagation as a
// layout-preserving op. With no entry-layout constraint, scan's array operand
// and output should both end up with the default layout, with no copy
// inserted between them.
TEST_F(LayoutAssignmentTest, ScanLayoutAssignment1D) {
  const char* module_str = R"(
  HloModule scan_1d

  add {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    a = f32[] add(x, y)
    ROOT t = (f32[], f32[]) tuple(a, a)
  }

  ENTRY main {
    input = f32[100] parameter(0)
    init = f32[] constant(0)
    ROOT scan = (f32[100], f32[]) scan(input, init), dimensions={0},
      num_carries=1, is_associative=true, to_apply=add
  }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout = m->entry_computation_layout();
  EXPECT_IS_OK(AssignLayoutsAndVerifyHlo(m.get(), &computation_layout));

  const HloInstruction* scan = FindInstruction(m.get(), "scan");
  EXPECT_TRUE(LayoutUtil::HasLayout(scan->shape()));
  // Scan is layout-preserving: array operand layout must equal array output
  // layout.
  EXPECT_EQ(scan->operand(0)->shape().layout(),
            ShapeUtil::GetTupleElementShape(scan->shape(), 0).layout());
  // No copy should be needed between operand and scan.
  EXPECT_EQ(FindInstruction(m.get(), HloOpcode::kCopy), nullptr);
}

// Verifies that a constraint on the scan output (result_layout {0,1})
// propagates backward to the array operand without inserting a copy. This
// exercises the layout-preserving propagation of kScan.
TEST_F(LayoutAssignmentTest, ScanLayoutAssignment2D) {
  const char* module_str = R"(
  HloModule scan_2d, entry_computation_layout={(f32[100,200])->(f32[100,200]{0,1}, f32[200]{0})}

  add {
    x = f32[200] parameter(0)
    y = f32[200] parameter(1)
    a = f32[200] add(x, y)
    ROOT t = (f32[200], f32[200]) tuple(a, a)
  }

  ENTRY main {
    input = f32[100,200] parameter(0)
    zero = f32[] constant(0)
    init = f32[200] broadcast(zero), dimensions={}
    ROOT scan = (f32[100,200], f32[200]) scan(input, init), dimensions={0},
      num_carries=1, is_associative=true, to_apply=add
  }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  EXPECT_IS_OK(AssignLayoutsAndVerifyHlo(m.get(), computation_layout));

  const HloInstruction* scan = FindInstruction(m.get(), "scan");
  EXPECT_TRUE(LayoutUtil::HasLayout(scan->shape()));
  // Output layout {0,1} should propagate backward to the array operand of
  // scan, demonstrating that scan is layout-preserving.
  ExpectLayoutIs(ShapeUtil::GetTupleElementShape(scan->shape(), 0), {0, 1});
  ExpectLayoutIs(scan->operand(0)->shape(), {0, 1});
}

// Verifies that scan also propagates layouts cleanly in 3D when the scan
// dimension is not the major-most.
TEST_F(LayoutAssignmentTest, ScanLayoutAssignment3D) {
  const char* module_str = R"(
  HloModule scan_3d, entry_computation_layout={(f32[30,40,50])->(f32[30,40,50]{0,2,1}, f32[30,50]{0,1})}

  add {
    x = f32[30,50] parameter(0)
    y = f32[30,50] parameter(1)
    a = f32[30,50] add(x, y)
    ROOT t = (f32[30,50], f32[30,50]) tuple(a, a)
  }

  ENTRY main {
    input = f32[30,40,50] parameter(0)
    zero = f32[] constant(0)
    init = f32[30,50] broadcast(zero), dimensions={}
    ROOT scan = (f32[30,40,50], f32[30,50]) scan(input, init), dimensions={1},
      num_carries=1, is_associative=true, to_apply=add
  }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  EXPECT_IS_OK(AssignLayoutsAndVerifyHlo(m.get(), computation_layout));

  const HloInstruction* scan = FindInstruction(m.get(), "scan");
  EXPECT_TRUE(LayoutUtil::HasLayout(scan->shape()));
  // Output layout {0,2,1} should propagate backward to the array operand of
  // scan, demonstrating that scan is layout-preserving across the
  // non-major-most scan dim.
  ExpectLayoutIs(ShapeUtil::GetTupleElementShape(scan->shape(), 0), {0, 2, 1});
  ExpectLayoutIs(scan->operand(0)->shape(), {0, 2, 1});
}

TEST_F(LayoutAssignmentTest, CloneConditionalComputationWithMultipleCallsites) {
  const char* module_str = R"hlo(
  HloModule test

  %branch_comp (param: f32[2,8]) -> f32[2,8] {
    %param = f32[2,8] parameter(0)
    %c1 = f32[2,8] constant({{1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1}})
    ROOT %add = f32[2,8] add(%param, %c1)
  }

  ENTRY %main (param0: f32[2,8], pred_: pred[]) -> f32[2,8] {
    %param0 = f32[2,8] parameter(0)
    %pred_ = pred[] parameter(1)

    // Call the shared computation once directly
    %call = f32[2,8] call(%param0), to_apply=%branch_comp

    // Call it from a conditional
    %conditional = f32[2,8] conditional(%pred_, %param0, %param0), true_computation=%branch_comp, false_computation=%branch_comp
    ROOT %add = f32[2,8] add(%call, %conditional)
  }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  LayoutAssignment layout_assignment(computation_layout);
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());

  const HloComputation* branch_comp = FindComputation(m.get(), "branch_comp");
  ASSERT_NE(branch_comp, nullptr);
  const HloComputation* branch_comp_clone =
      FindComputation(m.get(), "branch_comp.clone");
  // Layout assignment clones the branch computation because the two callsites
  // have different layout constraints.

  // Verify that the cloned branch computation is present.
  ASSERT_NE(branch_comp_clone, nullptr);
}

TEST_F(LayoutAssignmentTest, CloneConditionalComputationDeterministicOrder) {
  constexpr absl::string_view kModuleStr = R"hlo(
  HloModule test

  %branch_comp (param: f32[2,8]) -> f32[2,8] {
    %param = f32[2,8] parameter(0)
    %c1 = f32[2,8] constant({{1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1}})
    ROOT %add = f32[2,8] add(%param, %c1)
  }

  %other_branch (param: f32[2,8]) -> f32[2,8] {
    ROOT %param = f32[2,8] parameter(0)
  }

  ENTRY %main (param0: f32[2,8], pred0: pred[], pred1: pred[], pred2: pred[]) -> f32[2,8] {
    %param0 = f32[2,8] parameter(0)
    %pred0 = pred[] parameter(1)
    %pred1 = pred[] parameter(2)
    %pred2 = pred[] parameter(3)
    %cond1 = f32[2,8] conditional(%pred0, %param0, %param0), true_computation=%branch_comp, false_computation=%other_branch
    %cond2 = f32[2,8] conditional(%pred1, %param0, %param0), true_computation=%branch_comp, false_computation=%other_branch
    %cond3 = f32[2,8] conditional(%pred2, %param0, %param0), true_computation=%branch_comp, false_computation=%other_branch
    %sum1 = f32[2,8] add(%cond1, %cond2)
    ROOT %sum2 = f32[2,8] add(%sum1, %cond3)
  }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(kModuleStr));
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  LayoutAssignment layout_assignment(computation_layout);
  ASSERT_OK(layout_assignment.Run(m.get()).status());

  const HloInstruction* cond1 = FindInstruction(m.get(), "cond1");
  const HloInstruction* cond2 = FindInstruction(m.get(), "cond2");
  const HloInstruction* cond3 = FindInstruction(m.get(), "cond3");
  ASSERT_NE(cond1, nullptr);
  ASSERT_NE(cond2, nullptr);
  ASSERT_NE(cond3, nullptr);

  EXPECT_EQ(cond1->branch_computation(0)->name(), "branch_comp");
  EXPECT_EQ(cond2->branch_computation(0)->name(), "branch_comp.clone");
  EXPECT_EQ(cond3->branch_computation(0)->name(), "branch_comp.clone.1");
  EXPECT_EQ(cond1->branch_computation(1)->name(), "other_branch");
  EXPECT_EQ(cond2->branch_computation(1)->name(), "other_branch.clone");
  EXPECT_EQ(cond3->branch_computation(1)->name(), "other_branch.clone.1");
}

TEST_F(LayoutAssignmentTest, SharedBranchComputationMismatch) {
  // LayoutAssignment forces all conditional branches to match the expected
  // layout from the largest branch (the branch computation with the highest
  // number of instructions). Here, %comp_large ({0,1}) has more instructions
  // than %comp_small_shared ({1,0}), so {0,1} is the expected layout for all
  // branches.
  const char* module_str = R"hlo(
  HloModule test

  %comp_large (param: f32[8,8]) -> f32[8,8] {
    %param = f32[8,8] parameter(0)
    %c1 = f32[8,8] constant(1)
    %add1 = f32[8,8] add(%param, %c1)
    %add2 = f32[8,8] add(%add1, %c1)
    ROOT %cc = f32[8,8]{0,1} custom-call(%add2), custom_call_target="LayoutConstraint", operand_layout_constraints={f32[8,8]{0,1}}
  }

  %comp_small_shared (param2: f32[8,8]) -> f32[8,8] {
    %param2 = f32[8,8] parameter(0)
    %c2 = f32[8,8] constant(1)
    %add = f32[8,8] add(%param2, %c2)
    ROOT %cc2 = f32[8,8]{1,0} custom-call(%add), custom_call_target="LayoutConstraint", operand_layout_constraints={f32[8,8]{1,0}}
  }

  ENTRY %main (param0: f32[8,8]{1,0}, pred_index: s32[]) -> f32[8,8]{1,0} {
    %param0 = f32[8,8]{1,0} parameter(0)
    %pred_index = s32[] parameter(1)
    ROOT %conditional = f32[8,8]{1,0} conditional(%pred_index, %param0, %param0, %param0), branch_computations={%comp_large, %comp_small_shared, %comp_small_shared}
  }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  LayoutAssignment layout_assignment(computation_layout);
  // Because %comp_small_shared ({1,0}) mismatches the expected layout from the
  // largest branch (%comp_large with {0,1}) and is shared across branches,
  // LayoutAssignment tries to record a mismatch for it multiple times.
  // This should not crash with a duplicate key error in InsertOrDie.
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());
}

TEST_F(LayoutAssignmentTest, VariadicReduceOutputFeedingConditional) {
  const char* module_str = R"hlo(
  HloModule test

  %add (a0: f32[], a1: s32[], b0: f32[], b1: s32[]) -> (f32[], s32[]) {
    %a0 = f32[] parameter(0)
    %a1 = s32[] parameter(1)
    %b0 = f32[] parameter(2)
    %b1 = s32[] parameter(3)
    %add0 = f32[] add(%a0, %b0)
    %add1 = s32[] add(%a1, %b1)
    ROOT %tuple = (f32[], s32[]) tuple(%add0, %add1)
  }

  %branch (param: s32[3,3]) -> s32[3,3] {
    %param = s32[3,3] parameter(0)
    ROOT %cc = s32[3,3]{0,1} custom-call(%param), custom_call_target="LayoutConstraint", operand_layout_constraints={s32[3,3]{0,1}}
  }

  ENTRY %main (p0: f32[3,3,3], p1: s32[3,3,3], index: s32[]) -> s32[3,3] {
    %p0 = f32[3,3,3] parameter(0)
    %p1 = s32[3,3,3] parameter(1)
    %index = s32[] parameter(2)
    %c0 = f32[] constant(0)
    %c1 = s32[] constant(0)
    %reduce = (f32[3,3], s32[3,3]) reduce(%p0, %p1, %c0, %c1), dimensions={0}, to_apply=%add
    %gte = s32[3,3] get-tuple-element(%reduce), index=1
    ROOT %conditional = s32[3,3] conditional(%index, %gte), branch_computations={%branch}
  }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  LayoutAssignment layout_assignment(computation_layout);
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());

  const Shape& shape = FindInstruction(m.get(), "reduce")->shape();
  EXPECT_TRUE(LayoutUtil::Equal(shape.tuple_shapes(0).layout(),
                                shape.tuple_shapes(1).layout()));
}

TEST_F(LayoutAssignmentTest, AsyncStartDoneMandatoryConstraints) {
  const char* module_str = R"hlo(
HloModule AsyncStartDoneMandatoryConstraints, entry_computation_layout={(f32[4,8]{0,1})->f32[4,8]{0,1}}

%async_comp (param: f32[4,8]) -> f32[4,8] {
  %param = f32[4,8]{0,1} parameter(0)
  ROOT %copy = f32[4,8]{0,1} copy(%param)
}

ENTRY %main (param: f32[4,8]) -> f32[4,8] {
  %param = f32[4,8]{0,1} parameter(0)
  %async_start = ((f32[4,8]{0,1}), f32[4,8]{0,1}, s32[]) async-start(%param), calls=%async_comp
  ROOT %async_done = f32[4,8]{0,1} async-done(%async_start)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  LayoutAssignment layout_assignment(computation_layout);
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());

  const HloInstruction* async_start =
      FindInstruction(m.get(), HloOpcode::kAsyncStart);
  ASSERT_NE(async_start, nullptr);
  EXPECT_TRUE(LayoutUtil::Equal(async_start->operand(0)->shape().layout(),
                                LayoutUtil::MakeLayout({0, 1})));

  const HloInstruction* async_done =
      FindInstruction(m.get(), HloOpcode::kAsyncDone);
  ASSERT_NE(async_done, nullptr);
  EXPECT_TRUE(LayoutUtil::Equal(async_done->shape().layout(),
                                LayoutUtil::MakeLayout({0, 1})));

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(m.get()).status());
}

TEST_F(LayoutAssignmentTest, AsyncDoneEntryRootLayoutMismatch) {
  const char* hlo = R"hlo(
HloModule AsyncDoneEntryRootLayoutMismatch,
  entry_computation_layout={(f32[2,3]{0,1})->f32[2,3]{1,0}}

body {
  body_param = f32[2,3]{0,1} parameter(0)
  ROOT op = f32[2,3]{0,1} custom-call(body_param),
    custom_call_target="test",
    operand_layout_constraints={f32[2,3]{0,1}}
}

ENTRY main {
  main_param = f32[2,3]{0,1} parameter(0)
  start = ((f32[2,3]{0,1}), f32[2,3]{0,1}, s32[])
    async-start(main_param), calls=body
  ROOT done = f32[2,3]{1,0} async-done(start)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  LayoutAssignment assignment(module->mutable_entry_computation_layout());
  ASSERT_OK(assignment.Run(module.get()).status());

  const HloComputation* body = module->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  const HloInstruction* wrapped_root = body->root_instruction();
  ASSERT_EQ(wrapped_root->opcode(), HloOpcode::kCustomCall);
  ExpectLayoutIs(wrapped_root->shape(), {0, 1});
  ExpectLayoutIs(wrapped_root->operand(0)->shape(), {0, 1});

  const HloComputation* entry = module->entry_computation();
  const HloInstruction* entry_root = entry->root_instruction();
  ASSERT_EQ(entry_root->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(entry_root->operand(0)->opcode(), HloOpcode::kAsyncDone);
  ExpectLayoutIs(entry_root->shape(), {1, 0});

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(module.get()).status());
}

TEST_F(LayoutAssignmentTest, AsyncDoneCallerOperandLayoutMismatch) {
  const char* hlo = R"hlo(
HloModule AsyncDoneCallerOperandLayoutMismatch,
  entry_computation_layout={(f32[2,3]{0,1})->f32[2,3]{1,0}}

body {
  body_param = f32[2,3]{0,1} parameter(0)
  ROOT op = f32[2,3]{0,1} custom-call(body_param),
    custom_call_target="test",
    operand_layout_constraints={f32[2,3]{0,1}}
}

ENTRY main {
  main_param = f32[2,3]{0,1} parameter(0)
  start = ((f32[2,3]{0,1}), f32[2,3]{0,1}, s32[])
    async-start(main_param), calls=body
  done = f32[2,3]{0,1} async-done(start)
  ROOT consumer = f32[2,3]{1,0} custom-call(done),
    custom_call_target="consumer",
    operand_layout_constraints={f32[2,3]{1,0}}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  LayoutAssignment assignment(module->mutable_entry_computation_layout());
  ASSERT_OK(assignment.Run(module.get()).status());

  const HloComputation* body = module->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  const HloInstruction* wrapped_root = body->root_instruction();
  ASSERT_EQ(wrapped_root->opcode(), HloOpcode::kCustomCall);
  ExpectLayoutIs(wrapped_root->shape(), {0, 1});
  ExpectLayoutIs(wrapped_root->operand(0)->shape(), {0, 1});

  const HloInstruction* consumer =
      module->entry_computation()->root_instruction();
  ASSERT_EQ(consumer->opcode(), HloOpcode::kCustomCall);
  const HloInstruction* copy = consumer->operand(0);
  ASSERT_EQ(copy->opcode(), HloOpcode::kCopy);
  ExpectLayoutIs(copy->shape(), {1, 0});
  const HloInstruction* done = copy->operand(0);
  ASSERT_EQ(done->opcode(), HloOpcode::kAsyncDone);
  ExpectLayoutIs(done->shape(), {0, 1});
  EXPECT_EQ(done->operand(0)->opcode(), HloOpcode::kAsyncStart);

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(module.get()).status());
}

TEST_F(LayoutAssignmentTest, AsyncStartDoneTupleMandatoryConstraints) {
  const char* module_str = R"hlo(
HloModule AsyncStartDoneTupleMandatoryConstraints, entry_computation_layout={( (f32[4,8]{0,1}, f32[8,16]{1,0}) )->(f32[4,8]{0,1}, f32[8,16]{1,0})}

%async_comp (param: (f32[4,8], f32[8,16])) -> (f32[4,8], f32[8,16]) {
  %param = (f32[4,8]{0,1}, f32[8,16]{1,0}) parameter(0)
  ROOT %copy = (f32[4,8]{0,1}, f32[8,16]{1,0}) copy(%param)
}

ENTRY %main (param: (f32[4,8], f32[8,16])) -> (f32[4,8], f32[8,16]) {
  %param = (f32[4,8]{0,1}, f32[8,16]{1,0}) parameter(0)
  %async_start = (( (f32[4,8]{0,1}, f32[8,16]{1,0}) ), (f32[4,8]{0,1}, f32[8,16]{1,0}), s32[]) async-start(%param), calls=%async_comp
  ROOT %async_done = (f32[4,8]{0,1}, f32[8,16]{1,0}) async-done(%async_start)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout* computation_layout = m->mutable_entry_computation_layout();
  LayoutAssignment layout_assignment(computation_layout);
  EXPECT_IS_OK(layout_assignment.Run(m.get()).status());

  const HloInstruction* async_start =
      FindInstruction(m.get(), HloOpcode::kAsyncStart);
  ASSERT_NE(async_start, nullptr);
  EXPECT_TRUE(LayoutUtil::Equal(
      ShapeUtil::GetSubshape(async_start->operand(0)->shape(), {0}).layout(),
      LayoutUtil::MakeLayout({0, 1})));
  EXPECT_TRUE(LayoutUtil::Equal(
      ShapeUtil::GetSubshape(async_start->operand(0)->shape(), {1}).layout(),
      LayoutUtil::MakeLayout({1, 0})));
  EXPECT_TRUE(LayoutUtil::Equal(
      ShapeUtil::GetSubshape(async_start->shape(), {1, 0}).layout(),
      LayoutUtil::MakeLayout({0, 1})));
  EXPECT_TRUE(LayoutUtil::Equal(
      ShapeUtil::GetSubshape(async_start->shape(), {1, 1}).layout(),
      LayoutUtil::MakeLayout({1, 0})));

  const HloInstruction* async_done =
      FindInstruction(m.get(), HloOpcode::kAsyncDone);
  ASSERT_NE(async_done, nullptr);
  EXPECT_TRUE(LayoutUtil::Equal(
      ShapeUtil::GetSubshape(async_done->shape(), {0}).layout(),
      LayoutUtil::MakeLayout({0, 1})));
  EXPECT_TRUE(LayoutUtil::Equal(
      ShapeUtil::GetSubshape(async_done->shape(), {1}).layout(),
      LayoutUtil::MakeLayout({1, 0})));

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(m.get()).status());
}

TEST_F(LayoutAssignmentTest,
       AsyncStartPreservesMandatoryCallerParameterLayout) {
  const char* hlo = R"(
HloModule AsyncStartPreservesMandatoryCallerParameterLayout,
  entry_computation_layout={(f32[2,3]{1,0})->f32[2,3]{0,1}}

body {
  body_param = f32[2,3]{0,1} parameter(0)
  ROOT op = f32[2,3]{0,1} custom-call(body_param),
    custom_call_target="test",
    operand_layout_constraints={f32[2,3]{0,1}}
}

ENTRY main {
  main_param = f32[2,3]{1,0} parameter(0)
  start = ((f32[2,3]{1,0}), f32[2,3]{1,0}, s32[])
    async-start(main_param), calls=body
  ROOT done = f32[2,3]{0,1} async-done(start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  LayoutAssignment assignment(module->mutable_entry_computation_layout());
  ASSERT_OK(assignment.Run(module.get()).status());

  // Parameter of main has the layout specified in the preexisting
  // entry_computation_layout.
  HloInstruction* main_param = FindInstruction(module.get(), "main_param");
  ASSERT_NE(main_param, nullptr);
  ExpectLayoutIs(main_param->shape(), {1, 0});

  // The first output aliases the operands and must have matching layouts.
  const HloInstruction* start = FindInstruction(module.get(), "start");
  ASSERT_NE(start, nullptr);
  EXPECT_TRUE(LayoutUtil::LayoutsInShapesEqual(
      ShapeUtil::GetSubshape(start->shape(), {0, 0}),
      start->operand(0)->shape()));

  // The custom call's inputs and outputs have the expected layouts.
  HloComputation* body = module->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  HloInstruction* op = body->root_instruction();
  ASSERT_NE(op, nullptr);

  ExpectLayoutIs(op->operand(0)->shape(), {0, 1});
  ExpectLayoutIs(op->shape(), {0, 1});

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(module.get()).status());
}

TEST_F(LayoutAssignmentTest,
       AsyncStartPreservesMandatoryCallerParameterLayoutMultipleOperands) {
  const char* hlo = R"(
HloModule AsyncStartPreservesMandatoryCallerParameterLayoutMultipleOperands,
  entry_computation_layout={(f32[2,3]{1,0}, (f32[4,5]{1,0}, (f32[6,7]{1,0})))->f32[2,3]{1,0}}

body {
  body_param0 = f32[2,3]{1,0} parameter(0)
  body_param1 = (f32[4,5]{1,0}, (f32[6,7]{0,1})) parameter(1)
  ROOT op = f32[2,3]{1,0} custom-call(body_param0, body_param1),
    custom_call_target="test",
    operand_layout_constraints={f32[2,3]{1,0}, (f32[4,5]{1,0}, (f32[6,7]{0,1}))}
}

ENTRY main {
  main_param0 = f32[2,3]{1,0} parameter(0)
  main_param1 = (f32[4,5]{1,0}, (f32[6,7]{1,0})) parameter(1)
  start = ((f32[2,3]{1,0}, (f32[4,5]{1,0}, (f32[6,7]{1,0}))), f32[2,3]{1,0}, s32[])
    async-start(main_param0, main_param1), calls=body
  ROOT done = f32[2,3]{1,0} async-done(start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  LayoutAssignment assignment(module->mutable_entry_computation_layout());
  ASSERT_OK(assignment.Run(module.get()).status());

  // Caller parameters retain their mandatory layouts.
  const HloInstruction* main_param0 =
      FindInstruction(module.get(), "main_param0");
  ASSERT_NE(main_param0, nullptr);
  ExpectLayoutIs(main_param0->shape(), {1, 0});

  const HloInstruction* main_param1 =
      FindInstruction(module.get(), "main_param1");
  ASSERT_NE(main_param1, nullptr);
  ExpectLayoutIs(ShapeUtil::GetSubshape(main_param1->shape(), {0}), {1, 0});
  ExpectLayoutIs(ShapeUtil::GetSubshape(main_param1->shape(), {1, 0}), {1, 0});

  // The first output aliases the operands and must have matching layouts.
  const HloInstruction* start = FindInstruction(module.get(), "start");
  ASSERT_NE(start, nullptr);
  ASSERT_EQ(start->operand_count(), 2);
  for (int64_t i = 0; i < start->operand_count(); ++i) {
    EXPECT_TRUE(LayoutUtil::LayoutsInShapesEqual(
        ShapeUtil::GetSubshape(start->shape(), {0, i}),
        start->operand(i)->shape()));
  }

  // The custom call's inputs and outputs have the expected layouts.
  HloComputation* body = module->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  HloInstruction* op = body->root_instruction();
  ASSERT_NE(op, nullptr);

  ExpectLayoutIs(op->operand(0)->shape(), {1, 0});
  ExpectLayoutIs(ShapeUtil::GetSubshape(op->operand(1)->shape(), {0}), {1, 0});
  ExpectLayoutIs(ShapeUtil::GetSubshape(op->operand(1)->shape(), {1, 0}),
                 {0, 1});
  ExpectLayoutIs(op->shape(), {1, 0});

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(module.get()).status());
}

TEST_F(LayoutAssignmentTest,
       AsyncStartPreservesMandatoryCallerCustomCallLayout) {
  const char* hlo = R"(
HloModule AsyncStartPreservesMandatoryCallerCustomCallLayout,
  entry_computation_layout={(f32[2,3]{0,1})->f32[2,3]{0,1}}

body {
  body_param = (f32[2,3]{1,0}, (f32[4,5]{0,1})) parameter(0)
  ROOT op = f32[2,3]{0,1} custom-call(body_param),
    custom_call_target="test",
    operand_layout_constraints={(f32[2,3]{0,1}, (f32[4,5]{1,0}))}
}

ENTRY main {
  main_param = f32[2,3]{0,1} parameter(0)
  async_start_input = (f32[2,3]{1,0}, (f32[4,5]{0,1})) custom-call(main_param),
    custom_call_target="make_input",
    operand_layout_constraints={f32[2,3]{0,1}}
  start = (((f32[2,3]{1,0}, (f32[4,5]{0,1}))), f32[2,3]{0,1}, s32[])
    async-start(async_start_input), calls=body
  ROOT done = f32[2,3]{0,1} async-done(start)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  LayoutAssignment assignment(module->mutable_entry_computation_layout());
  ASSERT_OK(assignment.Run(module.get()).status());

  // async_start_input's inputs and outputs have the expected layout.
  HloInstruction* async_start_input =
      FindInstruction(module.get(), "async_start_input");
  ASSERT_NE(async_start_input, nullptr);
  ExpectLayoutIs(ShapeUtil::GetSubshape(async_start_input->shape(), {0}),
                 {1, 0});
  ExpectLayoutIs(ShapeUtil::GetSubshape(async_start_input->shape(), {1, 0}),
                 {0, 1});
  ExpectLayoutIs(async_start_input->operand(0)->shape(), {0, 1});

  // The first output aliases the operands and must have matching layouts.
  const HloInstruction* start = FindInstruction(module.get(), "start");
  ASSERT_NE(start, nullptr);
  EXPECT_TRUE(LayoutUtil::LayoutsInShapesEqual(
      ShapeUtil::GetSubshape(start->shape(), {0, 0}),
      start->operand(0)->shape()));

  // The custom call's inputs and outputs have the expected layouts.
  HloComputation* body = module->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  HloInstruction* op = body->root_instruction();
  ASSERT_NE(op, nullptr);

  ExpectLayoutIs(ShapeUtil::GetSubshape(op->operand(0)->shape(), {0}), {0, 1});
  ExpectLayoutIs(ShapeUtil::GetSubshape(op->operand(0)->shape(), {1, 0}),
                 {1, 0});
  ExpectLayoutIs(op->shape(), {0, 1});

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(module.get()).status());
}

TEST_F(LayoutAssignmentTest, PropagateCallerConstraintIntoUnconstrainedCallee) {
  const char* module_str = R"hlo(
HloModule PropagateCallerConstraintIntoUnconstrainedCallee

%callee (p0: f32[4,8]) -> f32[4,8] {
  %p0 = f32[4,8] parameter(0)
  ROOT %add = f32[4,8] add(%p0, %p0)
}

ENTRY %main (param: f32[4,8]) -> f32[4,8] {
  %param = f32[4,8]{0,1} parameter(0)
  ROOT %call = f32[4,8] call(%param), to_apply=%callee
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 8}, {0, 1}));
  *computation_layout.mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 8}, {0, 1}));

  AssignLayouts(m.get(), &computation_layout);

  const HloInstruction* callee_param = FindInstruction(m.get(), "p0");
  ASSERT_NE(callee_param, nullptr);
  ExpectLayoutIs(callee_param->shape(), {0, 1});

  const HloInstruction* callee_add = FindInstruction(m.get(), "add");
  ASSERT_NE(callee_add, nullptr);
  ExpectLayoutIs(callee_add->shape(), {0, 1});

  EXPECT_EQ(FindInstruction(m.get(), HloOpcode::kCopy), nullptr);
}

TEST_F(LayoutAssignmentTest, PropagateCalleeConstraintIntoUnconstrainedCaller) {
  const char* module_str = R"hlo(
HloModule PropagateCalleeConstraintIntoUnconstrainedCaller

%callee (p0: f32[4,8]) -> f32[4,8] {
  %p0 = f32[4,8] parameter(0)
  ROOT %custom = f32[4,8]{0,1} custom-call(%p0), custom_call_target="foo", operand_layout_constraints={f32[4,8]{0,1}}
}

ENTRY %main (param: f32[4,8]) -> f32[4,8] {
  %param = f32[4,8] parameter(0)
  %neg = f32[4,8] negate(%param)
  ROOT %call = f32[4,8] call(%neg), to_apply=%callee
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  computation_layout.mutable_parameter_layout(0)->Clear();
  computation_layout.mutable_result_layout()->Clear();

  AssignLayouts(m.get(), &computation_layout);

  const HloInstruction* param = FindInstruction(m.get(), "param");
  ASSERT_NE(param, nullptr);
  ExpectLayoutIs(param->shape(), {0, 1});

  const HloInstruction* neg = FindInstruction(m.get(), "neg");
  ASSERT_NE(neg, nullptr);
  ExpectLayoutIs(neg->shape(), {0, 1});

  const HloInstruction* call = FindInstruction(m.get(), "call");
  ASSERT_NE(call, nullptr);
  ExpectLayoutIs(call->shape(), {0, 1});

  EXPECT_EQ(FindInstruction(m.get(), HloOpcode::kCopy), nullptr);
}

TEST_F(LayoutAssignmentTest,
       PropagateConditionalParameterBeforeRootAndLargestBranch) {
  const char* module_str = R"hlo(
HloModule PropagateConditionalParameterBeforeRootAndLargestBranch

%true_branch (p_true: f32[8,64]) -> f32[8,64] {
  %p_true = f32[8,64] parameter(0)
  %a0 = f32[8,64] add(%p_true, %p_true)
  %a1 = f32[8,64] multiply(%a0, %p_true)
  ROOT %custom_true = f32[8,64]{0,1} custom-call(%a1), custom_call_target="foo", operand_layout_constraints={f32[8,64]{0,1}}
}

%false_branch (p_false: f32[8,64]) -> f32[8,64] {
  %p_false = f32[8,64] parameter(0)
  ROOT %neg_false = f32[8,64] negate(%p_false)
}

ENTRY %main (branch_pred: pred[], x: f32[8,64], y: f32[8,64]) -> f32[8,64] {
  %branch_pred = pred[] parameter(0)
  %x = f32[8,64] parameter(1)
  %y = f32[8,64]{1,0} parameter(2)
  ROOT %cond = f32[8,64] conditional(%branch_pred, %x, %y), true_computation=%true_branch, false_computation=%false_branch
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  computation_layout.mutable_parameter_layout(1)->Clear();
  *computation_layout.mutable_parameter_layout(2) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 64}, {1, 0}));
  computation_layout.mutable_result_layout()->Clear();

  AssignLayouts(m.get(), &computation_layout);

  const HloInstruction* p_true = FindInstruction(m.get(), "p_true");
  ASSERT_NE(p_true, nullptr);
  ExpectLayoutIs(p_true->shape(), {0, 1});

  const HloInstruction* x = FindInstruction(m.get(), "x");
  ASSERT_NE(x, nullptr);
  ExpectLayoutIs(x->shape(), {0, 1});

  const HloInstruction* p_false = FindInstruction(m.get(), "p_false");
  ASSERT_NE(p_false, nullptr);
  ExpectLayoutIs(p_false->shape(), {1, 0});

  const HloInstruction* cond = FindInstruction(m.get(), "cond");
  ASSERT_NE(cond, nullptr);
  ExpectLayoutIs(cond->shape(), {0, 1});
}

TEST_F(LayoutAssignmentTest,
       PropagateAsyncStartConstraintIntoUnconstrainedWrappedComputation) {
  const char* module_str = R"hlo(
HloModule PropagateAsyncStartConstraintIntoUnconstrainedWrappedComputation,
  entry_computation_layout={(f32[4,8]{0,1})->f32[4,8]{0,1}}

%async_comp (p0: f32[4,8]) -> f32[4,8] {
  %p0 = f32[4,8] parameter(0)
  ROOT %neg = f32[4,8] negate(%p0)
}

ENTRY %main (param: f32[4,8]) -> f32[4,8] {
  %param = f32[4,8]{0,1} parameter(0)
  %async_start = ((f32[4,8]), f32[4,8], u32[]) async-start(%param), calls=%async_comp
  ROOT %async_done = f32[4,8] async-done(%async_start)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  AssignLayouts(m.get(), m->mutable_entry_computation_layout());

  const HloInstruction* async_param = FindInstruction(m.get(), "p0");
  ASSERT_NE(async_param, nullptr);
  ExpectLayoutIs(async_param->shape(), {0, 1});

  const HloInstruction* async_neg = FindInstruction(m.get(), "neg");
  ASSERT_NE(async_neg, nullptr);
  ExpectLayoutIs(async_neg->shape(), {0, 1});

  EXPECT_EQ(FindInstruction(m.get(), HloOpcode::kCopy), nullptr);

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(m.get()).status());
}

TEST_F(LayoutAssignmentTest,
       PropagateAsyncDoneComputationConstraintIntoUnconstrainedBody) {
  const char* module_str = R"hlo(
HloModule PropagateAsyncDoneComputationConstraintIntoUnconstrainedWrappedComputation,
  entry_computation_layout={()->f32[4,8]{0,1}}

%async_comp (p0: f32[4,8]) -> f32[4,8] {
  %p0 = f32[4,8] parameter(0)
  ROOT %neg = f32[4,8] negate(%p0)
}

ENTRY %main () -> f32[4,8] {
  %arg = f32[4,8] constant(1)
  %async_start = ((f32[4,8]), f32[4,8], u32[]) async-start(%arg), calls=%async_comp
  ROOT %async_done = f32[4,8] async-done(%async_start)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  AssignLayouts(m.get(), m->mutable_entry_computation_layout());

  const HloInstruction* async_param = FindInstruction(m.get(), "p0");
  ASSERT_NE(async_param, nullptr);
  ExpectLayoutIs(async_param->shape(), {0, 1});

  const HloInstruction* async_neg = FindInstruction(m.get(), "neg");
  ASSERT_NE(async_neg, nullptr);
  ExpectLayoutIs(async_neg->shape(), {0, 1});

  EXPECT_EQ(FindInstruction(m.get(), HloOpcode::kCopy), nullptr);

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(m.get()).status());
}

TEST_F(LayoutAssignmentTest,
       PropagateAsyncDoneUseConstraintIntoUnconstrainedWrappedComputation) {
  const char* module_str = R"hlo(
HloModule PropagateAsyncDoneUseConstraintIntoUnconstrainedWrappedComputation,
  entry_computation_layout={()->f32[4,8]{0,1}}

%async_comp (p0: f32[4,8]) -> f32[4,8] {
  %p0 = f32[4,8] parameter(0)
  ROOT %neg = f32[4,8] negate(%p0)
}

ENTRY %main () -> f32[4,8] {
  %arg = f32[4,8] constant(1)
  %async_start = ((f32[4,8]), f32[4,8], u32[]) async-start(%arg), calls=%async_comp
  %async_done = f32[4,8] async-done(%async_start)
  ROOT %custom-call = f32[4,8]{0,1} custom-call(%async_done),
    custom_call_target="some_target", operand_layout_constraints={f32[4,8]{0,1}}
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  AssignLayouts(m.get(), m->mutable_entry_computation_layout());

  const HloInstruction* async_param = FindInstruction(m.get(), "p0");
  ASSERT_NE(async_param, nullptr);
  ExpectLayoutIs(async_param->shape(), {0, 1});

  const HloInstruction* async_neg = FindInstruction(m.get(), "neg");
  ASSERT_NE(async_neg, nullptr);
  ExpectLayoutIs(async_neg->shape(), {0, 1});

  EXPECT_EQ(FindInstruction(m.get(), HloOpcode::kCopy), nullptr);

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(m.get()).status());
}

TEST_F(LayoutAssignmentTest,
       AsyncStartPropagatesLayoutsToReorderedAndRepeatedParameterUses) {
  const char* hlo = R"hlo(
HloModule AsyncStartPropagatesLayoutsToReorderedAndRepeatedParameterUses,
  entry_computation_layout={(f32[2,3]{0,1}, f32[2,3]{1,0})->f32[2,3]{0,1}}

body {
  p0 = f32[2,3] parameter(0)
  p1 = f32[2,3] parameter(1)
  ROOT op = f32[2,3] custom-call(p1, p0, p1), custom_call_target="test"
}

ENTRY main {
  main_param0 = f32[2,3]{0,1} parameter(0)
  main_param1 = f32[2,3]{1,0} parameter(1)
  start = ((f32[2,3], f32[2,3]), f32[2,3], s32[])
    async-start(main_param0, main_param1), calls=body
  ROOT done = f32[2,3] async-done(start)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  LayoutAssignment assignment(module->mutable_entry_computation_layout());
  ASSERT_OK(assignment.Run(module.get()).status());

  const HloComputation* body = module->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  const HloInstruction* wrapped_root = body->root_instruction();
  ASSERT_EQ(wrapped_root->opcode(), HloOpcode::kCustomCall);
  ASSERT_EQ(wrapped_root->operand_count(), 3);
  ExpectLayoutIs(wrapped_root->operand(0)->shape(), {1, 0});
  ExpectLayoutIs(wrapped_root->operand(1)->shape(), {0, 1});
  ExpectLayoutIs(wrapped_root->operand(2)->shape(), {1, 0});
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCopy), nullptr);

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(module.get()).status());
}

TEST_F(LayoutAssignmentTest,
       AsyncRootOverridesHigherPriorityParameterConstraint) {
  const char* hlo = R"hlo(
HloModule AsyncRootOverridesHigherPriorityParameterConstraint,
  entry_computation_layout={(f32[2,3]{0,1})->f32[2,3]{0,1}}

body {
  p = f32[2,3] parameter(0)
  ROOT op = f32[2,3]{0,1} custom-call(p), custom_call_target="test",
    operand_layout_constraints={f32[2,3]{0,1}}
}

ENTRY main {
  input = f32[2,3]{0,1} parameter(0)
  start = ((f32[2,3]), f32[2,3], s32[]) async-start(input), calls=body
  ROOT done = f32[2,3] async-done(start)
}
)hlo";

  // Use a subclass of layout assignment to set up a situation where the
  // parameter of body has a non-mandatory but high priority constraint that
  // conflicts with the root. The root constraints should override these
  // parameter constraints.
  class ConflictingParameterLayoutAssignment : public LayoutAssignment {
   public:
    using LayoutAssignment::LayoutAssignment;

   protected:
    absl::Status AddBackendConstraints(
        LayoutConstraints* constraints) override {
      HloComputation* computation = constraints->computation();
      if (!computation->IsAsyncComputation()) {
        return absl::OkStatus();
      }
      return SetInstructionLayout(
          LayoutUtil::MakeLayout({1, 0}), computation->parameter_instruction(0),
          /*mandatory=*/false, /*dfs=*/true, /*allow_alias=*/false,
          /*priority=*/10000);
    }
  };

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  ConflictingParameterLayoutAssignment assignment(
      module->mutable_entry_computation_layout());
  ASSERT_OK(assignment.Run(module.get()).status());

  // Parameter gets the root's required operand layout.
  const HloComputation* body = module->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  ExpectLayoutIs(body->parameter_instruction(0)->shape(), {0, 1});
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCopy), nullptr);

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(module.get()).status());
}

TEST_F(LayoutAssignmentTest, AsyncStartPropagatesRank1LayoutToParameter) {
  // Operand constraints on rank 1 operands are not propagated back to their
  // defining buffers, so the caller's tiled layout must reach the async
  // parameter directly.
  const char* hlo = R"hlo(
HloModule AsyncStartPropagatesRank1LayoutToParameter,
  entry_computation_layout={(f32[256]{0:T(128)})->f32[256]{0:T(128)}}

body {
  p = f32[256] parameter(0)
  ROOT op = f32[256] negate(p)
}

ENTRY main {
  input = f32[256]{0:T(128)} parameter(0)
  start = ((f32[256]), f32[256], s32[]) async-start(input), calls=body
  ROOT done = f32[256] async-done(start)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  LayoutAssignment assignment(module->mutable_entry_computation_layout());
  ASSERT_OK(assignment.Run(module.get()).status());

  const HloComputation* body = module->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  const HloInstruction* input =
      module->entry_computation()->parameter_instruction(0);
  EXPECT_EQ(body->parameter_instruction(0)->shape().layout(),
            input->shape().layout());
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCopy), nullptr);

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(module.get()).status());
}

TEST_F(LayoutAssignmentTest, AsyncParameterConstraintDoesNotPropagateToRoot) {
  const char* hlo = R"hlo(
HloModule AsyncParameterConstraintDoesNotPropagateToRoot,
  entry_computation_layout={(f32[2,3]{0,1})->f32[2,3]{0,1}}

body {
  p = f32[2,3] parameter(0)
  ROOT op = f32[2,3] negate(p)
}

ENTRY main {
  input = f32[2,3]{0,1} parameter(0)
  start = ((f32[2,3]), f32[2,3], s32[]) async-start(input), calls=body
  ROOT done = f32[2,3] async-done(start)
}
)hlo";

  // Give the async parameter a non-mandatory constraint that conflicts with
  // the caller. Parameters follow the root, so this constraint must not reach
  // the root and block the caller's constraints from shaping the body.
  class NonMandatoryParameterLayoutAssignment : public LayoutAssignment {
   public:
    using LayoutAssignment::LayoutAssignment;

   protected:
    absl::Status AddBackendConstraints(
        LayoutConstraints* constraints) override {
      HloComputation* computation = constraints->computation();
      if (!computation->IsAsyncComputation()) {
        return absl::OkStatus();
      }
      return SetInstructionLayout(LayoutUtil::MakeLayout({1, 0}),
                                  computation->parameter_instruction(0),
                                  /*mandatory=*/false, /*dfs=*/true,
                                  /*allow_alias=*/false);
    }
  };

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  NonMandatoryParameterLayoutAssignment assignment(
      module->mutable_entry_computation_layout());
  ASSERT_OK(assignment.Run(module.get()).status());

  const HloComputation* body = module->GetComputationWithName("body");
  ASSERT_NE(body, nullptr);
  ExpectLayoutIs(body->parameter_instruction(0)->shape(), {0, 1});
  ExpectLayoutIs(body->root_instruction()->shape(), {0, 1});
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCopy), nullptr);

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(module.get()).status());
}

TEST_F(LayoutAssignmentTest, AsyncComputationWithWhileRoot) {
  const char* hlo = R"hlo(
HloModule AsyncComputationWithWhileRoot,
  entry_computation_layout={(f32[2,3]{0,1})->f32[2,3]{1,0}}

loop_body {
  state = f32[2,3] parameter(0)
  ROOT op = f32[2,3]{1,0} custom-call(state), custom_call_target="test",
    operand_layout_constraints={f32[2,3]{0,1}}
}

loop_cond {
  cond_state = f32[2,3] parameter(0)
  ROOT stop = pred[] constant(false)
}

async_comp {
  p = f32[2,3] parameter(0)
  ROOT loop = f32[2,3] while(p), condition=loop_cond, body=loop_body
}

ENTRY main {
  input = f32[2,3]{0,1} parameter(0)
  start = ((f32[2,3]), f32[2,3], s32[]) async-start(input), calls=async_comp
  ROOT done = f32[2,3] async-done(start)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  LayoutAssignment assignment(module->mutable_entry_computation_layout());
  ASSERT_OK(assignment.Run(module.get()).status());

  const HloInstruction* loop = FindInstruction(module.get(), "loop");
  ASSERT_NE(loop, nullptr);
  ASSERT_EQ(loop->opcode(), HloOpcode::kWhile);
  const HloComputation* body = loop->while_body();
  EXPECT_TRUE(
      LayoutUtil::LayoutsInShapesEqual(body->parameter_instruction(0)->shape(),
                                       body->root_instruction()->shape()));
  EXPECT_TRUE(LayoutUtil::LayoutsInShapesEqual(
      body->root_instruction()->shape(), loop->shape()));
  EXPECT_TRUE(LayoutUtil::LayoutsInShapesEqual(
      loop->while_condition()->parameter_instruction(0)->shape(),
      loop->shape()));

  const HloInstruction* op = FindInstruction(module.get(), "op");
  ASSERT_NE(op, nullptr);
  ASSERT_EQ(op->opcode(), HloOpcode::kCustomCall);
  ExpectLayoutIs(op->operand(0)->shape(), {0, 1});
  ExpectLayoutIs(op->shape(), {1, 0});

  const HloComputation* entry = module->entry_computation();
  ExpectLayoutIs(entry->parameter_instruction(0)->shape(), {0, 1});
  ExpectLayoutIs(entry->root_instruction()->shape(), {1, 0});

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(module.get()).status());
}

TEST_F(LayoutAssignmentTest,
       MandatoryOperandConstraintOverridesHigherPriorityNonMandatory) {
  const char* hlo = R"hlo(
HloModule MandatoryOperandConstraintOverridesHigherPriorityNonMandatory,
  entry_computation_layout={(f32[2,3]{0,1})->f32[2,3]{1,0}}

ENTRY main {
  p = f32[2,3] parameter(0)
  ROOT op = f32[2,3]{1,0} custom-call(p), custom_call_target="test",
    operand_layout_constraints={f32[2,3]{1,0}}
}
)hlo";

  // Put a high-priority, non-mandatory constraint on the custom call operand.
  // The mandatory custom call constraint added afterwards at a lower priority
  // must replace it.
  class HighPriorityOperandLayoutAssignment : public LayoutAssignment {
   public:
    using LayoutAssignment::LayoutAssignment;

   protected:
    absl::Status AddBackendConstraints(
        LayoutConstraints* constraints) override {
      return SetArrayOperandLayout(
          LayoutUtil::MakeLayout({0, 1}),
          constraints->computation()->root_instruction(), /*operand_no=*/0,
          /*mandatory=*/false, /*dfs=*/true, /*priority=*/10000);
    }
  };

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  HighPriorityOperandLayoutAssignment assignment(
      module->mutable_entry_computation_layout());
  ASSERT_OK(assignment.Run(module.get()).status());

  const HloInstruction* op = FindInstruction(module.get(), "op");
  ASSERT_NE(op, nullptr);
  ExpectLayoutIs(op->operand(0)->shape(), {1, 0});
}

TEST_F(LayoutAssignmentTest,
       PropagateDefaultConstantLayoutAcrossCallDuringUnconstrainedAssignment) {
  const char* module_str = R"hlo(
HloModule PropagateDefaultConstantLayoutAcrossCallDuringUnconstrainedAssignment

%callee (p0: f32[4,8]) -> f32[8,4] {
  %p0 = f32[4,8] parameter(0)
  ROOT %t = f32[8,4] transpose(%p0), dimensions={1,0}
}

ENTRY %main (in: f32[4,8]) -> f32[8,4] {
  %in = f32[4,8] parameter(0)
  ROOT %call = f32[8,4] call(%in), to_apply=%callee
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  computation_layout.mutable_parameter_layout(0)->Clear();
  *computation_layout.mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 4}, {1, 0}));

  AssignLayouts(m.get(), &computation_layout);

  const HloInstruction* callee_param = FindInstruction(m.get(), "p0");
  ASSERT_NE(callee_param, nullptr);
  ExpectLayoutIs(callee_param->shape(), {0, 1});

  const HloInstruction* in = FindInstruction(m.get(), "in");
  ASSERT_NE(in, nullptr);
  ExpectLayoutIs(in->shape(), {0, 1});
}

TEST_F(LayoutAssignmentTest,
       CrossComputationOverridePreservesMandatoryUserOperandConstraint) {
  const char* module_str = R"hlo(
HloModule CrossComputationOverridePreservesMandatoryUserOperandConstraint

%cond (state: (s32[], f32[4,4])) -> pred[] {
  %state = (s32[], f32[4,4]) parameter(0)
  %i = s32[] get-tuple-element(%state), index=0
  %limit = s32[] constant(4)
  ROOT %cmp = pred[] compare(%i, %limit), direction=LT
}

%body (state: (s32[], f32[4,4])) -> (s32[], f32[4,4]) {
  %state = (s32[], f32[4,4]) parameter(0)
  %i = s32[] get-tuple-element(%state), index=0
  %mat = f32[4,4] get-tuple-element(%state), index=1
  %one = s32[] constant(1)
  %next_i = s32[] add(%i, %one)
  %custom_body = f32[4,4]{1,0} custom-call(%mat), custom_call_target="body_op", operand_layout_constraints={f32[4,4]{1,0}}
  ROOT %tuple = (s32[], f32[4,4]) tuple(%next_i, %custom_body)
}

ENTRY %main (init_mat: f32[4,4], rhs: f32[4,4]) -> f32[4,4] {
  %c0 = s32[] constant(0)
  %init_mat = f32[4,4]{1,0} parameter(0)
  %rhs = f32[4,4]{0,1} parameter(1)
  %init = (s32[], f32[4,4]) tuple(%c0, %init_mat)
  %while = (s32[], f32[4,4]) while(%init), condition=%cond, body=%body
  %factorized = f32[4,4] get-tuple-element(%while), index=1
  %trsm = f32[4,4] triangular-solve(%factorized, %rhs), lower=true, transpose_a=NO_TRANSPOSE
  ROOT %out = f32[4,4] negate(%trsm)
}
)hlo";

  class FortranTriangularSolveLayoutAssignment : public LayoutAssignment {
   public:
    using LayoutAssignment::LayoutAssignment;

   protected:
    absl::Status AddBackendConstraints(
        LayoutConstraints* constraints) override {
      for (HloInstruction* inst : constraints->computation()->instructions()) {
        if (inst->opcode() == HloOpcode::kTriangularSolve) {
          Shape fortran =
              ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 4}, {0, 1});
          ABSL_RETURN_IF_ERROR(SetOperandLayout(fortran, inst, 0));
          ABSL_RETURN_IF_ERROR(SetOperandLayout(fortran, inst, 1));
          ABSL_RETURN_IF_ERROR(SetInstructionLayout(fortran, inst));
        }
      }
      return absl::OkStatus();
    }
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 4}, {1, 0}));
  *computation_layout.mutable_parameter_layout(1) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 4}, {0, 1}));
  computation_layout.mutable_result_layout()->Clear();

  FortranTriangularSolveLayoutAssignment layout_assignment(&computation_layout);
  EXPECT_THAT(layout_assignment.Run(m.get()), absl_testing::IsOkAndHolds(true));

  const HloInstruction* trsm = FindInstruction(m.get(), "trsm");
  ASSERT_NE(trsm, nullptr);
  ExpectLayoutIs(trsm->operand(0)->shape(), {0, 1});
  ExpectLayoutIs(trsm->operand(1)->shape(), {0, 1});
  ExpectLayoutIs(trsm->shape(), {0, 1});
}

TEST_F(LayoutAssignmentTest,
       AsyncStartExcludedExecutionThreadWithUnconstrainedOutput) {
  const char* module_str = R"hlo(
HloModule AsyncStartExcludedExecutionThreadWithUnconstrainedOutput

%async_comp (p0: f32[8,128]) -> (f32[8,128], f32[8,128]) {
  %p0 = f32[8,128] parameter(0)
  %neg = f32[8,128] negate(%p0)
  ROOT %root = (f32[8,128], f32[8,128]) tuple(%p0, %neg)
}, execution_thread="parallel_thread"

ENTRY %main (param: f32[8,128]) -> f32[8,128] {
  %param = f32[8,128]{0,1} parameter(0)
  %async_start = ((f32[8,128]), (f32[8,128], f32[8,128]), u32[]) async-start(%param), async_execution_thread="parallel_thread", calls=%async_comp
  %async_done = (f32[8,128], f32[8,128]) async-done(%async_start)
  ROOT %gte = f32[8,128] get-tuple-element(%async_done), index=0
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {0, 1}));
  *computation_layout.mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {8, 128}, {0, 1}));

  LayoutAssignment layout_assignment(&computation_layout);
  EXPECT_THAT(
      layout_assignment.Run(m.get(), {HloInstruction::kMainExecutionThread}),
      absl_testing::IsOk());
  ExpectLayoutIs(FindInstruction(m.get(), "param")->shape(), {0, 1});
  ExpectLayoutIs(ShapeUtil::GetSubshape(
                     FindInstruction(m.get(), "async_start")->shape(), {0, 0}),
                 {0, 1});
  ExpectLayoutIs(ShapeUtil::GetSubshape(
                     FindInstruction(m.get(), "async_done")->shape(), {0}),
                 {0, 1});
  ExpectLayoutIs(FindInstruction(m.get(), "gte")->shape(), {0, 1});
}

TEST_F(LayoutAssignmentTest, NonFlatCallGraphChainedCallsForwardPropagation) {
  const char* module_str = R"hlo(
HloModule NonFlatCallGraphChainedCallsForwardPropagation

%foo (p0: f32[4,8]) -> f32[4,8] {
  %p0 = f32[4,8] parameter(0)
  ROOT %neg = f32[4,8] negate(%p0)
}

ENTRY %main (x: f32[4,8]) -> f32[4,8] {
  %x = f32[4,8]{0,1} parameter(0)
  %call0 = f32[4,8] call(%x), to_apply=%foo
  ROOT %call1 = f32[4,8] call(%call0), to_apply=%foo
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 8}, {0, 1}));
  computation_layout.mutable_result_layout()->Clear();

  AssignLayouts(m.get(), &computation_layout);

  ExpectLayoutIs(FindInstruction(m.get(), "p0")->shape(), {0, 1});
  ExpectLayoutIs(FindInstruction(m.get(), "neg")->shape(), {0, 1});
  ExpectLayoutIs(FindInstruction(m.get(), "call0")->shape(), {0, 1});
  ExpectLayoutIs(FindInstruction(m.get(), "call1")->shape(), {0, 1});
  EXPECT_EQ(FindInstruction(m.get(), HloOpcode::kCopy), nullptr);
}

TEST_F(LayoutAssignmentTest, NonFlatCallGraphChainedCallsBackwardPropagation) {
  const char* module_str = R"hlo(
HloModule NonFlatCallGraphChainedCallsBackwardPropagation

%foo (p0: f32[4,8]) -> f32[4,8] {
  %p0 = f32[4,8] parameter(0)
  ROOT %neg = f32[4,8] negate(%p0)
}

ENTRY %main (x: f32[4,8]) -> f32[4,8] {
  %x = f32[4,8] parameter(0)
  %call0 = f32[4,8] call(%x), to_apply=%foo
  ROOT %call1 = f32[4,8] call(%call0), to_apply=%foo
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  computation_layout.mutable_parameter_layout(0)->Clear();
  *computation_layout.mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 8}, {0, 1}));

  AssignLayouts(m.get(), &computation_layout);

  ExpectLayoutIs(FindInstruction(m.get(), "x")->shape(), {0, 1});
  ExpectLayoutIs(FindInstruction(m.get(), "p0")->shape(), {0, 1});
  ExpectLayoutIs(FindInstruction(m.get(), "neg")->shape(), {0, 1});
  ExpectLayoutIs(FindInstruction(m.get(), "call0")->shape(), {0, 1});
  ExpectLayoutIs(FindInstruction(m.get(), "call1")->shape(), {0, 1});
  EXPECT_EQ(FindInstruction(m.get(), HloOpcode::kCopy), nullptr);
}

TEST_F(LayoutAssignmentTest, NonFlatCallGraphChainedCallsConflictingLayouts) {
  const char* module_str = R"hlo(
HloModule NonFlatCallGraphChainedCallsConflictingLayouts

%foo (p0: f32[4,8]) -> f32[4,8] {
  %p0 = f32[4,8] parameter(0)
  ROOT %neg = f32[4,8] negate(%p0)
}

ENTRY %main (x: f32[4,8]) -> f32[4,8] {
  %x = f32[4,8]{0,1} parameter(0)
  %call0 = f32[4,8] call(%x), to_apply=%foo
  ROOT %call1 = f32[4,8] call(%call0), to_apply=%foo
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 8}, {0, 1}));
  *computation_layout.mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 8}, {1, 0}));

  AssignLayouts(m.get(), &computation_layout);

  ExpectLayoutIs(FindInstruction(m.get(), "x")->shape(), {0, 1});
  ExpectLayoutIs(m->entry_computation()->root_instruction()->shape(), {1, 0});
  EXPECT_NE(FindInstruction(m.get(), HloOpcode::kCopy), nullptr);
}

TEST_F(LayoutAssignmentTest,
       CrossComputationOverridePreservesMandatoryEntryParameterLayout) {
  const char* module_str = R"hlo(
HloModule CrossComputationOverridePreservesMandatoryEntryParameterLayout

%body (state: (f32[3,1], f32[3,1], f32[3,1])) -> (f32[3,1], f32[3,1], f32[3,1]) {
  %state = (f32[3,1], f32[3,1], f32[3,1]) parameter(0)
  %x = f32[3,1] get-tuple-element(%state), index=0
  %fx = f32[3,1] get-tuple-element(%state), index=1
  %y_in = f32[3,1] get-tuple-element(%state), index=2
  %step = f32[3,1]{0,1} custom-call(%fx), custom_call_target="PinnedSolve",
    operand_layout_constraints={f32[3,1]{0,1}}
  %x_next = f32[3,1] subtract(%x, %step)
  %fx_next = f32[3,1] subtract(%x_next, %y_in)
  ROOT %next = (f32[3,1], f32[3,1], f32[3,1]) tuple(%x_next, %fx_next, %y_in)
}

%cond (state: (f32[3,1], f32[3,1], f32[3,1])) -> pred[] {
  %state = (f32[3,1], f32[3,1], f32[3,1]) parameter(0)
  ROOT %p = pred[] constant(false)
}

ENTRY %main (y: f32[3,1]) -> f32[3,1] {
  %c = f32[] constant(-1)
  %bcast = f32[3,1] broadcast(%c), dimensions={}
  %y = f32[3,1]{1,0} parameter(0)
  %sub = f32[3,1] subtract(%bcast, %y)
  %sq = f32[3,1] multiply(%y, %y)
  %fx0 = f32[3,1] multiply(%sub, %sq)
  %init = (f32[3,1], f32[3,1], f32[3,1]) tuple(%bcast, %fx0, %y)
  %loop = (f32[3,1], f32[3,1], f32[3,1]) while(%init), condition=%cond, body=%body
  ROOT %out = f32[3,1] get-tuple-element(%loop), index=0
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 1}, {1, 0}));
  *computation_layout.mutable_result_layout() =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {3, 1}, {1, 0}));

  LayoutAssignment layout_assignment(&computation_layout);
  EXPECT_THAT(
      layout_assignment.Run(m.get(), {HloInstruction::kMainExecutionThread}),
      absl_testing::IsOk());
  ExpectLayoutIs(FindInstruction(m.get(), "y")->shape(), {1, 0});
  ExpectLayoutIs(FindInstruction(m.get(), "bcast")->shape(), {0, 1});
}

TEST_F(LayoutAssignmentTest,
       CrossComputationOverrideSkipsSmallerConcatenateOperand) {
  const char* module_str = R"hlo(
HloModule CrossComputationOverrideSkipsSmallerConcatenateOperand

%callee (p: f32[256,3,1]) -> f32[256,3,1,1] {
  %p = f32[256,3,1]{2,1,0} parameter(0)
  %pinned = f32[256,3,1]{2,1,0} custom-call(%p), custom_call_target="Pinned",
    operand_layout_constraints={f32[256,3,1]{2,1,0}}
  ROOT %r = f32[256,3,1,1] reshape(%pinned)
}

ENTRY %main (x: f32[256,3,1], y: f32[256,3,1,3]) -> f32[256,3,1,4] {
  %x = f32[256,3,1]{2,1,0} parameter(0)
  %call = f32[256,3,1,1] call(%x), to_apply=%callee
  %y = f32[256,3,1,3]{3,2,1,0} parameter(1)
  ROOT %concat = f32[256,3,1,4] concatenate(%call, %y), dimensions={3}
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape());
  *computation_layout.mutable_parameter_layout(0) = ShapeLayout(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {256, 3, 1}, {2, 1, 0}));
  *computation_layout.mutable_parameter_layout(1) = ShapeLayout(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {256, 3, 1, 3}, {3, 2, 1, 0}));
  *computation_layout.mutable_result_layout() = ShapeLayout(
      ShapeUtil::MakeShapeWithDenseLayout(F32, {256, 3, 1, 4}, {3, 2, 1, 0}));

  LayoutAssignment layout_assignment(&computation_layout);
  EXPECT_THAT(
      layout_assignment.Run(m.get(), {HloInstruction::kMainExecutionThread}),
      absl_testing::IsOk());
  const HloInstruction* concat = FindInstruction(m.get(), "concat");
  ASSERT_NE(concat, nullptr);
  ExpectLayoutIs(concat->shape(), {3, 2, 1, 0});
  ExpectLayoutIs(concat->operand(0)->shape(), {3, 2, 1, 0});
  ExpectLayoutIs(concat->operand(1)->shape(), {3, 2, 1, 0});
}

class NegotiatingLayoutAssignment : public LayoutAssignment {
 public:
  explicit NegotiatingLayoutAssignment(
      ComputationLayout* entry_computation_layout)
      : LayoutAssignment(entry_computation_layout) {}

  bool NegotiateLayout(const HloInstruction* instruction,
                       const Layout& new_layout, const Layout& existing_layout,
                       const HloInstruction* user,
                       const HloInstruction* from_user) override {
    if (instruction->opcode() == HloOpcode::kAdd &&
        Layout::Equal().MinorToMajorOnly()(new_layout,
                                           LayoutUtil::MakeLayout({0, 1}))) {
      return true;
    }
    return false;
  }

  Layout GetUnconstrainedLayout(const HloValue& buffer) override {
    if (buffer.shape().dimensions().size() == 2) {
      return LayoutUtil::MakeLayout({0, 1});
    }
    return LayoutAssignment::GetUnconstrainedLayout(buffer);
  }
};

TEST_F(LayoutAssignmentTest,
       NegotiatedOutputLayoutUpdatesHigherPriorityElementwiseOperands) {
  const char* module_str = R"hlo(
HloModule NegotiatedOutputLayoutUpdatesHigherPriorityElementwiseOperands

%callee (p0: f32[1024,32], p1: f32[1024,32], v: f32[1024]) -> (f32[1024,96], f32[1024,32], f32[1024,32]) {
  %p0 = f32[1024,32] parameter(0)
  %p1 = f32[1024,32] parameter(1)
  %v = f32[1024] parameter(2)
  %neg0 = f32[1024,32] negate(%p0)
  %neg1 = f32[1024,32] negate(%p1)
  %hint0 = f32[1024,32]{0,1} custom-call(%neg0), custom_call_target="Hint",
    operand_layout_constraints={f32[1024,32]{0,1}}
  %hint1 = f32[1024,32]{0,1} custom-call(%neg1), custom_call_target="Hint",
    operand_layout_constraints={f32[1024,32]{0,1}}
  %add = f32[1024,32] add(%p0, %p1)
  %big = f32[1024,64] broadcast(%v), dimensions={0}
  %concat = f32[1024,96] concatenate(%add, %big), dimensions={1}
  ROOT %out = (f32[1024,96], f32[1024,32], f32[1024,32]) tuple(%concat, %hint0, %hint1)
}

ENTRY %main (x: f32[1024,32], y: f32[1024,32], v: f32[1024]) -> (f32[1024,96], f32[1024,32], f32[1024,32]) {
  %x = f32[1024,32]{1,0} parameter(0)
  %y = f32[1024,32]{1,0} parameter(1)
  %v = f32[1024]{0} parameter(2)
  %pinned_x = f32[1024,32]{1,0} custom-call(%x), custom_call_target="Pinned",
    operand_layout_constraints={f32[1024,32]{1,0}}
  %pinned_y = f32[1024,32]{1,0} custom-call(%y), custom_call_target="Pinned",
    operand_layout_constraints={f32[1024,32]{1,0}}
  ROOT %call = (f32[1024,96], f32[1024,32], f32[1024,32]) call(%pinned_x, %pinned_y, %v), to_apply=%callee
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(module_str));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape(), /*ignore_layouts=*/true);
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {1024, 32}, {1, 0}));
  *computation_layout.mutable_parameter_layout(1) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {1024, 32}, {1, 0}));
  *computation_layout.mutable_parameter_layout(2) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {1024}, {0}));

  NegotiatingLayoutAssignment layout_assignment(&computation_layout);
  EXPECT_THAT(
      layout_assignment.Run(m.get(), {HloInstruction::kMainExecutionThread}),
      absl_testing::IsOk());
  const HloInstruction* add = FindInstruction(m.get(), "add");
  ASSERT_NE(add, nullptr);
  ExpectLayoutIs(add->shape(), {0, 1});
  ExpectLayoutIs(add->operand(0)->shape(), {0, 1});
  ExpectLayoutIs(add->operand(1)->shape(), {0, 1});
}

TEST_F(LayoutAssignmentTest,
       BroadcastOutputLayoutUpdatesHigherPriorityOperandConstraint) {
  constexpr absl::string_view kModuleStr = R"hlo(
HloModule BroadcastOutputLayoutUpdatesHigherPriorityOperandConstraint

%callee (p: f32[3,64,17]) -> f32[3,64,17] {
  %p = f32[3,64,17] parameter(0)
  ROOT %hint = f32[3,64,17]{1,0,2} custom-call(%p), custom_call_target="Hint",
    operand_layout_constraints={f32[3,64,17]{1,0,2}}
}

%reduce_add (lhs: f32[], rhs: f32[]) -> f32[] {
  %lhs = f32[] parameter(0)
  %rhs = f32[] parameter(1)
  ROOT %sum = f32[] add(%lhs, %rhs)
}

%callee2 (p2: f32[3,64,17]) -> f32[] {
  %p2 = f32[3,64,17] parameter(0)
  %bcast = f32[3,64,17,2] broadcast(%p2), dimensions={0,1,2}
  %zero = f32[] constant(0)
  ROOT %red = f32[] reduce(%bcast, %zero), dimensions={0,1,2,3},
    to_apply=%reduce_add
}

ENTRY %main (x: f32[3,64,17]) -> (f32[], f32[3,64,17]) {
  %x = f32[3,64,17]{2,1,0} parameter(0)
  %call = f32[3,64,17] call(%x), to_apply=%callee
  %call2 = f32[] call(%call), to_apply=%callee2
  ROOT %out = (f32[], f32[3,64,17]) tuple(%call2, %call)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(kModuleStr));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape(), /*ignore_layouts=*/true);

  LayoutAssignment layout_assignment(&computation_layout);
  EXPECT_THAT(
      layout_assignment.Run(m.get(), {HloInstruction::kMainExecutionThread}),
      absl_testing::IsOk());
  const HloInstruction* bcast = FindInstruction(m.get(), "bcast");
  ASSERT_NE(bcast, nullptr);
  ExpectLayoutIs(bcast->shape(), {3, 2, 1, 0});
  ExpectLayoutIs(bcast->operand(0)->shape(), {2, 1, 0});
}

class MandatoryTransposeLayoutAssignment : public LayoutAssignment {
 public:
  explicit MandatoryTransposeLayoutAssignment(
      ComputationLayout* entry_computation_layout)
      : LayoutAssignment(entry_computation_layout) {}

  bool OutputLayoutAlwaysPropagateToOperands(
      const HloInstruction* user) override {
    if (user->opcode() == HloOpcode::kTranspose) {
      return true;
    }
    return LayoutAssignment::OutputLayoutAlwaysPropagateToOperands(user);
  }

  bool NegotiateLayout(const HloInstruction* instruction,
                       const Layout& new_layout, const Layout& existing_layout,
                       const HloInstruction* user,
                       const HloInstruction* from_user) override {
    if (instruction->opcode() == HloOpcode::kCall &&
        Layout::Equal().MinorToMajorOnly()(new_layout,
                                           LayoutUtil::MakeLayout({0, 1}))) {
      return true;
    }
    if (instruction->opcode() == HloOpcode::kTranspose &&
        Layout::Equal().MinorToMajorOnly()(new_layout,
                                           LayoutUtil::MakeLayout({1, 0}))) {
      return true;
    }
    return false;
  }
};

TEST_F(LayoutAssignmentTest,
       MandatoryOutputLayoutPropagationUpdatesHigherPriorityOperandConstraint) {
  constexpr absl::string_view kModuleStr = R"hlo(
HloModule MandatoryOutputLayoutPropagationUpdatesHigherPriorityOperandConstraint

%producer (u: f32[8,128]) -> f32[8,128] {
  %u = f32[8,128] parameter(0)
  ROOT %pinned = f32[8,128]{1,0} custom-call(%u), custom_call_target="Pinned",
    operand_layout_constraints={f32[8,128]{1,0}}
}

ENTRY %main (x: f32[8,128], v: f32[128]) -> (f32[128,24], f32[8,128], f32[128,8]) {
  %x = f32[8,128]{1,0} parameter(0)
  %v = f32[128]{0} parameter(1)
  %p = f32[8,128] call(%x), to_apply=%producer
  %hint_p = f32[8,128]{0,1} custom-call(%p), custom_call_target="HintP",
    operand_layout_constraints={f32[8,128]{0,1}}
  %t = f32[128,8] transpose(%p), dimensions={1,0}
  %hint_t = f32[128,8]{0,1} custom-call(%t), custom_call_target="HintT",
    operand_layout_constraints={f32[128,8]{0,1}}
  %big = f32[128,16] broadcast(%v), dimensions={0}
  %concat = f32[128,24] concatenate(%t, %big), dimensions={1}
  ROOT %out = (f32[128,24], f32[8,128], f32[128,8]) tuple(%concat, %hint_p, %hint_t)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(kModuleStr));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape(), /*ignore_layouts=*/true);
  computation_layout.mutable_result_layout()->Clear();

  MandatoryTransposeLayoutAssignment layout_assignment(&computation_layout);
  EXPECT_THAT(
      layout_assignment.Run(m.get(), {HloInstruction::kMainExecutionThread}),
      absl_testing::IsOk());
  const HloInstruction* t = FindInstruction(m.get(), "t");
  ASSERT_NE(t, nullptr);
  ExpectLayoutIs(t->shape(), {1, 0});
  ExpectLayoutIs(t->operand(0)->shape(), {0, 1});
  EXPECT_TRUE(ShapeUtil::TransposeIsBitcast(t->operand(0)->shape(), t->shape(),
                                            {1, 0}));
}

TEST_F(LayoutAssignmentTest, BroadcastDoesNotLaunderNonMandatoryHintPriority) {
  constexpr absl::string_view kModuleStr = R"hlo(
HloModule BroadcastDoesNotLaunderNonMandatoryHintPriority

ENTRY %main (x: f32[4,8]) -> (f32[4,8,2], f32[4,8]) {
  %x = f32[4,8]{0,1} parameter(0)
  %def = f32[4,8] exponential(%x)
  %bcast = f32[4,8,2] broadcast(%def), dimensions={0,1}
  ROOT %out = (f32[4,8,2], f32[4,8]) tuple(%bcast, %def)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(kModuleStr));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape(), /*ignore_layouts=*/false);
  *computation_layout.mutable_parameter_layout(0) =
      ShapeLayout(ShapeUtil::MakeShapeWithDenseLayout(F32, {4, 8}, {0, 1}));
  computation_layout.mutable_result_layout()->Clear();

  MandatoryTransposeLayoutAssignment layout_assignment(&computation_layout);
  EXPECT_THAT(
      layout_assignment.Run(m.get(), {HloInstruction::kMainExecutionThread}),
      absl_testing::IsOk());
  const HloInstruction* def = FindInstruction(m.get(), "def");
  const HloInstruction* bcast = FindInstruction(m.get(), "bcast");
  ASSERT_NE(def, nullptr);
  ASSERT_NE(bcast, nullptr);
  ExpectLayoutIs(def->shape(), {0, 1});
  ExpectLayoutIs(bcast->shape(), {2, 1, 0});
  ExpectLayoutIs(bcast->operand(0)->shape(), {1, 0});
  EXPECT_EQ(bcast->operand(0)->opcode(), HloOpcode::kCopy);
}

TEST_F(LayoutAssignmentTest,
       BitcastConvertUpdatesHigherPriorityMandatoryOperandConstraint) {
  constexpr absl::string_view kModuleStr = R"hlo(
HloModule BitcastConvertUpdatesHigherPriorityMandatoryOperandConstraint

%callee (p: u32[3,64,17]) -> u32[3,64,17] {
  %p = u32[3,64,17] parameter(0)
  ROOT %hint = u32[3,64,17]{1,0,2} custom-call(%p), custom_call_target="Hint",
    operand_layout_constraints={u32[3,64,17]{1,0,2}}
}

%callee2 (p2: u32[3,64,17]) -> s16[3,64,17,2] {
  %p2 = u32[3,64,17] parameter(0)
  %bc = s16[3,64,17,2] bitcast-convert(%p2)
  ROOT %pin = s16[3,64,17,2]{1,3,2,0} custom-call(%bc),
    custom_call_target="Pinned",
    operand_layout_constraints={s16[3,64,17,2]{1,3,2,0}}
}

ENTRY %main (x: u32[3,64,17]) -> (s16[3,64,17,2], u32[3,64,17]) {
  %x = u32[3,64,17]{2,1,0} parameter(0)
  %call = u32[3,64,17] call(%x), to_apply=%callee
  %call2 = s16[3,64,17,2] call(%call), to_apply=%callee2
  ROOT %out = (s16[3,64,17,2], u32[3,64,17]) tuple(%call2, %call)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> m,
                       ParseAndReturnVerifiedModule(kModuleStr));
  ComputationLayout computation_layout(
      m->entry_computation()->ComputeProgramShape(), /*ignore_layouts=*/true);
  computation_layout.mutable_result_layout()->Clear();

  LayoutAssignment layout_assignment(&computation_layout);
  EXPECT_THAT(
      layout_assignment.Run(m.get(), {HloInstruction::kMainExecutionThread}),
      absl_testing::IsOk());
  const HloInstruction* bc = FindInstruction(m.get(), "bc");
  ASSERT_NE(bc, nullptr);
  ExpectLayoutIs(bc->shape(), {1, 3, 2, 0});
  ExpectLayoutIs(bc->operand(0)->shape(), {1, 2, 0});
}

TEST_F(LayoutAssignmentTest, SetsForwardedLayoutsAfterCopies) {
  // async_body's wrapped custom call requires {0,1} for its first operand and
  // {1,0} for its second, but p0 is {1,0}. A copy is inserted before
  // async-start for p0. The copy's layout must flow through every intermediary
  // between async-start and async-done (tuple, opt-barrier, get-tuple-element).
  const char* module_str = R"hlo(
HloModule SetsForwardedLayoutsAfterCopies,
  entry_computation_layout={(f32[4,4]{1,0}, f32[4,4]{1,0})->(f32[4,4]{0,1}, f32[4,4]{1,0})}

async_body {
  q0 = f32[4,4]{0,1} parameter(0)
  q1 = f32[4,4]{1,0} parameter(1)
  ROOT cc = f32[4,4]{0,1} custom-call(q0, q1), custom_call_target="impl",
    operand_layout_constraints={f32[4,4]{0,1}, f32[4,4]{1,0}}
}

ENTRY main {
  p0 = f32[4,4]{1,0} parameter(0)
  p1 = f32[4,4]{1,0} parameter(1)
  start = ((f32[4,4]{1,0}, f32[4,4]{1,0}), f32[4,4]{0,1}, s32[])
    async-start(p0, p1), calls=async_body
  tup = (((f32[4,4]{1,0}, f32[4,4]{1,0}), f32[4,4]{0,1}, s32[]), f32[4,4]{1,0})
    tuple(start, p0)
  barrier = (((f32[4,4]{1,0}, f32[4,4]{1,0}), f32[4,4]{0,1}, s32[]), f32[4,4]{1,0})
    opt-barrier(tup)
  start-gte = ((f32[4,4]{1,0}, f32[4,4]{1,0}), f32[4,4]{0,1}, s32[])
    get-tuple-element(barrier), index=0
  p0-gte = f32[4,4]{1,0} get-tuple-element(barrier), index=1
  done = f32[4,4]{0,1} async-done(start-gte)
  ROOT out = (f32[4,4]{0,1}, f32[4,4]{1,0}) tuple(done, p0-gte)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_str));
  ASSERT_OK(AssignLayoutsToComputation(module.get()));

  // The wrapped computation uses the custom call's constraints.
  EXPECT_THAT(LayoutOf(module.get(), "q0"), ElementsAre(0, 1));
  EXPECT_THAT(LayoutOf(module.get(), "q1"), ElementsAre(1, 0));
  EXPECT_THAT(LayoutOf(module.get(), "cc"), ElementsAre(0, 1));

  // Entry parameters keep their layouts. Only p0 needs a copy before
  // async-start.
  const HloInstruction* p0 = FindInstruction(module.get(), "p0");
  const HloInstruction* p1 = FindInstruction(module.get(), "p1");
  ASSERT_NE(p0, nullptr);
  ASSERT_NE(p1, nullptr);
  ExpectLayoutIs(p0->shape(), {1, 0});
  ExpectLayoutIs(p1->shape(), {1, 0});

  const HloInstruction* start = FindInstruction(module.get(), "start");
  ASSERT_NE(start, nullptr);
  const HloInstruction* copy = start->operand(0);
  ASSERT_EQ(copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(copy->operand(0), p0);
  ExpectLayoutIs(copy->shape(), {0, 1});
  EXPECT_EQ(start->operand(1), p1);

  // start has the expected layout.
  ExpectTupleLayoutIs(ShapeUtil::GetSubshape(start->shape(), {0}),
                      {{0, 1}, {1, 0}});
  ExpectLayoutIs(ShapeUtil::GetSubshape(start->shape(), {1}), {0, 1});

  // tup has the expected layout.
  const HloInstruction* tup = FindInstruction(module.get(), "tup");
  ASSERT_NE(tup, nullptr);
  ExpectTupleLayoutIs(ShapeUtil::GetSubshape(tup->shape(), {0, 0}),
                      {{0, 1}, {1, 0}});
  ExpectLayoutIs(ShapeUtil::GetSubshape(tup->shape(), {0, 1}), {0, 1});

  // barrier has the expected layout.
  const HloInstruction* barrier = FindInstruction(module.get(), "barrier");
  ASSERT_NE(barrier, nullptr);
  ExpectTupleLayoutIs(ShapeUtil::GetSubshape(barrier->shape(), {0, 0}),
                      {{0, 1}, {1, 0}});
  ExpectLayoutIs(ShapeUtil::GetSubshape(barrier->shape(), {0, 1}), {0, 1});

  // start-gte has the expected layout.
  const HloInstruction* start_gte = FindInstruction(module.get(), "start-gte");
  ASSERT_NE(start_gte, nullptr);
  ExpectTupleLayoutIs(ShapeUtil::GetSubshape(start_gte->shape(), {0}),
                      {{0, 1}, {1, 0}});
  ExpectLayoutIs(ShapeUtil::GetSubshape(start_gte->shape(), {1}), {0, 1});

  // p0-gte has the expected layout.
  const HloInstruction* p0_gte = FindInstruction(module.get(), "p0-gte");
  ASSERT_NE(p0_gte, nullptr);
  ExpectLayoutIs(p0_gte->shape(), {1, 0});

  // done has the expected layout and still consumes start-gte directly.
  const HloInstruction* done = FindInstruction(module.get(), "done");
  ASSERT_NE(done, nullptr);
  EXPECT_EQ(done->operand(0), start_gte);
  ExpectLayoutIs(done->shape(), {0, 1});

  HloVerifier verifier(/*layout_sensitive=*/true,
                       /*allow_mixed_precision=*/false);
  ASSERT_OK(verifier.Run(module.get()).status());
}

}  // namespace
}  // namespace xla
