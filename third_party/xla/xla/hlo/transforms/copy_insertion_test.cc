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
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/comparison_util.h"
#include "xla/debug_options_flags.h"
#include "xla/frontend_attributes.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/testlib/test_helpers.h"
#include "xla/hlo/transforms/copy_removal.h"
#include "xla/hlo/transforms/simplifiers/hlo_memory_scheduler.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal_util.h"
#include "xla/service/buffer_value.h"
#include "xla/service/hlo_buffer.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/xla_data.pb.h"

namespace op = xla::testing::opcode_matchers;

namespace xla {

// Reaches the private interference step so a test can run it on its own.
class CopyInsertionTestPeer {
 public:
  static absl::Status AddCopiesToResolveInterference(
      CopyInsertion& copy_insertion, HloModule* module) {
    return copy_insertion.AddCopiesToResolveInterference(
        module, /*execution_threads=*/{});
  }
};

namespace {

using ::testing::IsEmpty;
using ::testing::NotNull;
using ::testing::UnorderedElementsAre;

int64_t CountCopies(const HloComputation& computation) {
  int64_t count = 0;
  for (const auto& instruction : computation.instructions()) {
    if (instruction->opcode() == HloOpcode::kCopy) {
      count++;
    }
  }
  return count;
}

int64_t CountCopies(const HloModule& module) {
  int64_t count = 0;
  for (const auto& computation : module.computations()) {
    count += CountCopies(*computation);
  }
  return count;
}

int64_t CountControlEdges(const HloComputation& computation) {
  int64_t count = 0;
  for (const auto& instruction : computation.instructions()) {
    count += instruction->control_successors().size();
  }
  return count;
}

int64_t CountControlEdges(const HloModule& module) {
  int64_t count = 0;
  for (const auto& computation : module.computations()) {
    count += CountControlEdges(*computation);
  }
  return count;
}

class CopyInsertionTest : public HloHardwareIndependentTestBase {
 protected:
  void InsertCopies(HloModule* module) {
    CopyInsertion copy_insertion(&alias_info_);
    VLOG(3) << "Before copy inser: " << module->ToString();
    ASSERT_IS_OK(copy_insertion.Run(module).status());
    VLOG(2) << "After copy inser: " << module->ToString();
  }

  const Shape scalar_shape_ = ShapeUtil::MakeShape(F32, {});
  AliasInfo alias_info_;
};

TEST_F(CopyInsertionTest, SingleParameter) {
  // Computation is a single parameter passed into a tuple. The parameter should
  // be copied before entering the tuple.
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* x = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "x"));
  HloInstruction* tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({x}));

  EXPECT_THAT(x->users(), UnorderedElementsAre(tuple));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  InsertCopies(module.get());

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Tuple(op::Copy(x)));
}

TEST_F(CopyInsertionTest, SingleConstant) {
  // Computation is a single constant passed into a tuple. The parameter should
  // be copied before entering the tuple.
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* constant = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
  HloInstruction* tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({constant}));

  EXPECT_THAT(constant->users(), UnorderedElementsAre(tuple));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 1);

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Tuple(op::Copy(constant)));
}

TEST_F(CopyInsertionTest, ExistingCopiesNotRemoved) {
  // Verify that kCopy instructions which change layout and exist before
  // copy-insertion remain in the graph after copy-insertion.
  auto module = CreateNewVerifiedModule();

  auto builder = HloComputation::Builder(TestName());
  HloInstruction* constant =
      builder.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR2<float>({{0.f, 2.f}, {2.f, 4.f}})));
  auto minor_to_major = LayoutUtil::MinorToMajor(constant->shape());
  Layout reversed_layout =
      LayoutUtil::MakeLayoutFromMajorToMinor(minor_to_major);
  Shape copy_shape = constant->shape();
  *copy_shape.mutable_layout() = reversed_layout;
  HloInstruction* copy_1 = builder.AddInstruction(
      HloInstruction::CreateUnary(copy_shape, HloOpcode::kCopy, constant));
  HloInstruction* copy_2 = builder.AddInstruction(
      HloInstruction::CreateUnary(copy_shape, HloOpcode::kCopy, constant));
  HloInstruction* add = builder.AddInstruction(HloInstruction::CreateBinary(
      constant->shape(), HloOpcode::kAdd, copy_1, copy_2));
  builder.AddInstruction(
      HloInstruction::CreateUnary(add->shape(), HloOpcode::kCopy, add));

  module->AddEntryComputation(builder.Build());

  EXPECT_EQ(CountCopies(*module), 3);

  InsertCopies(module.get());

  EXPECT_EQ(CountCopies(*module), 2);

  EXPECT_EQ(module->entry_computation()->root_instruction(), add);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Add(op::Copy(op::Constant()), op::Copy(op::Constant())));
}

TEST_F(CopyInsertionTest, MultipleConstantsAndParameters) {
  // Create a computation with more than one constant and parameter. Only one of
  // each constant/parameter is pointed to by the output tuple. Only these
  // instructions should be copied.
  auto builder = HloComputation::Builder(TestName());

  HloInstruction* constant1 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
  HloInstruction* constant2 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(2.0)));

  HloInstruction* x = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {}), "x"));
  HloInstruction* y = builder.AddInstruction(
      HloInstruction::CreateParameter(1, ShapeUtil::MakeShape(F32, {}), "y"));

  HloInstruction* add = builder.AddInstruction(HloInstruction::CreateBinary(
      ShapeUtil::MakeShape(F32, {}), HloOpcode::kAdd, constant1, y));

  builder.AddInstruction(HloInstruction::CreateTuple({constant2, x, add}));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 2);

  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Tuple(op::Copy(constant2), op::Copy(x), op::Add(constant1, y)));
}

TEST_F(CopyInsertionTest, BitcastParameter) {
  // The output of a bitcast is its operand (same buffer), so a bitcast
  // parameter feeding the result must have a copy added.
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* x = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {4}), "x"));
  HloInstruction* bitcast = builder.AddInstruction(
      HloInstruction::CreateBitcast(ShapeUtil::MakeShape(F32, {2, 2}), x));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  EXPECT_THAT(x->users(), UnorderedElementsAre(bitcast));

  HloInstruction* old_root = module->entry_computation()->root_instruction();
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 1);

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Copy(old_root));
}

TEST_F(CopyInsertionTest, BitcastConstant) {
  // The output of a bitcast is its operand (same buffer), so a bitcast
  // constant feeding the result must have a copy added.
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* constant =
      builder.AddInstruction(HloInstruction::CreateConstant(
          LiteralUtil::CreateR1<float>({1.0, 42.0})));
  HloInstruction* bitcast = builder.AddInstruction(
      HloInstruction::CreateBitcast(ShapeUtil::MakeShape(F32, {2}), constant));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  EXPECT_THAT(constant->users(), UnorderedElementsAre(bitcast));

  HloInstruction* old_root = module->entry_computation()->root_instruction();
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 1);

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Copy(old_root));
}

TEST_F(CopyInsertionTest, BitcastTupleElementParameter) {
  // Same as BitcastParameter, but the bitcast is wrapped in a tuple.
  auto builder = HloComputation::Builder(TestName());
  HloInstruction* x = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {4}), "x"));
  HloInstruction* bitcast = builder.AddInstruction(
      HloInstruction::CreateBitcast(ShapeUtil::MakeShape(F32, {2, 2}), x));
  builder.AddInstruction(HloInstruction::CreateTuple({bitcast}));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  EXPECT_THAT(x->users(), UnorderedElementsAre(bitcast));

  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 1);

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Tuple(op::Copy(bitcast)));
}

TEST_F(CopyInsertionTest, NestedTupleParameter) {
  // Construct a trivial computation where the root of the computation is a
  // nested tuple-shaped parameter. The parameter should be deep copied and the
  // copy should be the root of the computation.
  auto builder = HloComputation::Builder(TestName());

  // Param shape is: ((F32[], S32[1,2,3]), F32[42])
  builder.AddInstruction(HloInstruction::CreateParameter(
      0,
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {}),
                                      ShapeUtil::MakeShape(S32, {1, 2, 3})}),
           ShapeUtil::MakeShape(F32, {42})}),
      "param0"));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  EXPECT_EQ(HloOpcode::kParameter,
            module->entry_computation()->root_instruction()->opcode());

  HloInstruction* old_root = module->entry_computation()->root_instruction();
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 3);

  HloInstruction* new_root = module->entry_computation()->root_instruction();
  EXPECT_NE(old_root, new_root);

  EXPECT_THAT(
      new_root,
      op::Tuple(
          op::Tuple(
              op::Copy(op::GetTupleElement(op::GetTupleElement(old_root))),
              op::Copy(op::GetTupleElement(op::GetTupleElement(old_root)))),
          op::Copy(op::GetTupleElement(old_root))));
}

TEST_F(CopyInsertionTest, ElementOfNestedTupleParameter) {
  // Construct a computation where the root of the computation is a tuple
  // element of a nested tuple-shaped parameter.
  auto builder = HloComputation::Builder(TestName());

  // Param shape is: ((F32[], S32[1,2,3]), F32[42])
  auto param = builder.AddInstruction(HloInstruction::CreateParameter(
      0,
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::MakeTupleShape({ShapeUtil::MakeShape(F32, {}),
                                      ShapeUtil::MakeShape(S32, {1, 2, 3})}),
           ShapeUtil::MakeShape(F32, {42})}),
      "param0"));

  // The return value of the computation is the zero-th element of the nested
  // tuple. This element is itself a tuple.
  auto gte = builder.AddInstruction(HloInstruction::CreateGetTupleElement(
      ShapeUtil::GetSubshape(param->shape(), {0}), param, 0));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  EXPECT_EQ(gte, module->entry_computation()->root_instruction());

  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 2);

  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Tuple(op::Copy(op::GetTupleElement(op::GetTupleElement(param))),
                op::Copy(op::GetTupleElement(op::GetTupleElement(param)))));
}

class WhileCopyInsertionTest : public CopyInsertionTest {
 protected:
  WhileCopyInsertionTest() : module_(CreateNewVerifiedModule()) {}

  // Builds a While condition computation which reads the induction variable
  // from the tuple parameter, and returns a predicate indicating whether this
  // value is less than the constant '10'.
  // The parameter 'nested' specifies the loop state shape from which to
  // read the induction variable.
  std::unique_ptr<HloComputation> BuildConditionComputation(
      const Shape& loop_state_shape) {
    auto builder = HloComputation::Builder(TestName() + ".Condition");
    auto limit_const = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(10)));
    auto loop_state = builder.AddInstruction(
        HloInstruction::CreateParameter(0, loop_state_shape, "loop_state"));
    auto induction_variable =
        builder.AddInstruction(HloInstruction::CreateGetTupleElement(
            limit_const->shape(), loop_state, 0));
    builder.AddInstruction(HloInstruction::CreateCompare(
        condition_result_shape_, induction_variable, limit_const,
        ComparisonDirection::kLt));
    return builder.Build();
  }

  // Builds a While body computation with one output tuple element dependent on
  // both input tuple elements.
  // EX:
  // Body({in0, in1})
  //   out0 = Add(in0, 1)
  //   out1 = Add(BCast(in0), in1)
  //   Tuple(out0, out1)
  std::unique_ptr<HloComputation> BuildDependentBodyComputation() {
    auto builder = HloComputation::Builder(TestName() + ".Body");
    // Create param instruction to access loop state.
    auto loop_state = builder.AddInstruction(
        HloInstruction::CreateParameter(0, loop_state_shape_, "loop_state"));
    // Update the induction variable GTE(0).
    auto induction_variable =
        builder.AddInstruction(HloInstruction::CreateGetTupleElement(
            induction_variable_shape_, loop_state, 0));
    auto inc = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(1)));
    auto add0 = builder.AddInstruction(HloInstruction::CreateBinary(
        induction_variable->shape(), HloOpcode::kAdd, induction_variable, inc));
    // Update data GTE(1).
    auto data = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(data_shape_, loop_state, 1));
    // Use 'induction_variable' in computation with no path to output tuple.
    Shape f32_scalar_shape = ShapeUtil::MakeShape(F32, {});
    auto convert = builder.AddInstruction(
        HloInstruction::CreateConvert(f32_scalar_shape, induction_variable));
    auto update = builder.AddInstruction(
        HloInstruction::CreateBroadcast(data_shape_, convert, {}));
    auto add1 = builder.AddInstruction(HloInstruction::CreateBinary(
        data_shape_, HloOpcode::kAdd, data, update));
    // Create output Tuple.
    builder.AddInstruction(HloInstruction::CreateTuple({add0, add1}));
    return builder.Build();
  }

  // Builds a While body computation with two output tuple elements dependent on
  // both input tuple elements.
  //
  // EX: Body({in0, in1, in2})
  //   out0 = Add(in0, 1)
  //   out1 = in1
  //   out2 = in2
  //   Tuple(out0, out1, out2)
  std::unique_ptr<HloComputation> BuildDependentBodyComputation2() {
    auto builder = HloComputation::Builder(TestName() + ".Body");

    const Shape& loop_state_shape = ShapeUtil::MakeTupleShape(
        {induction_variable_shape_, data_shape_, data_shape_});

    auto loop_state = builder.AddInstruction(
        HloInstruction::CreateParameter(0, loop_state_shape, "loop_state"));

    // Update the induction variable GTE(0).
    auto induction_variable =
        builder.AddInstruction(HloInstruction::CreateGetTupleElement(
            induction_variable_shape_, loop_state, 0));
    auto inc = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(1)));

    // add0 = Add(in0, 1)
    auto add0 = builder.AddInstruction(HloInstruction::CreateBinary(
        induction_variable->shape(), HloOpcode::kAdd, induction_variable, inc));
    // data1 = GTE(1).
    HloInstruction* data1 = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(data_shape_, loop_state, 1));

    // data2 = GTE(2).
    HloInstruction* data2 = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(data_shape_, loop_state, 2));

    // Create output Tuple.
    builder.AddInstruction(HloInstruction::CreateTuple({add0, data1, data2}));

    return builder.Build();
  }

  // Builds a While body computation with read-only tuple element 0.
  // EX:
  // Body({in0, in1})
  //   out0 = in0
  //   out1 = Add(BCast(in0), in1)
  //   Tuple(out0, out1)
  std::unique_ptr<HloComputation> BuildDependentBodyOneReadOnlyComputation() {
    auto builder = HloComputation::Builder(TestName() + ".Body");
    // Create param instruction to access loop state.
    auto loop_state = builder.AddInstruction(
        HloInstruction::CreateParameter(0, loop_state_shape_, "loop_state"));
    // Update the induction variable GTE(0).
    auto induction_variable =
        builder.AddInstruction(HloInstruction::CreateGetTupleElement(
            induction_variable_shape_, loop_state, 0));
    // Update data GTE(1).
    auto data = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(data_shape_, loop_state, 1));

    // Use 'induction_variable' in computation with no path to output tuple.
    Shape f32_scalar_shape = ShapeUtil::MakeShape(F32, {});
    auto convert = builder.AddInstruction(
        HloInstruction::CreateConvert(f32_scalar_shape, induction_variable));
    auto update = builder.AddInstruction(
        HloInstruction::CreateBroadcast(data_shape_, convert, {}));
    auto add1 = builder.AddInstruction(HloInstruction::CreateBinary(
        data_shape_, HloOpcode::kAdd, data, update));
    // Create output Tuple.
    builder.AddInstruction(
        HloInstruction::CreateTuple({induction_variable, add1}));
    return builder.Build();
  }

  // Builds a While body computation with independent outputs.
  // EX:
  // Body({in0, in1})
  //   out0 = Add(in0, 1)
  //   out1 = Add(in1, {1, 1, 1, 1, 1, 1, 1, 1})
  //   Tuple(out0, out1)
  std::unique_ptr<HloComputation> BuildIndependentBodyComputation(
      bool nested = false) {
    auto builder = HloComputation::Builder(TestName() + ".Body");
    // Create param instruction to access loop state.
    const Shape& loop_state_shape =
        nested ? nested_loop_state_shape_ : loop_state_shape_;

    auto loop_state = builder.AddInstruction(
        HloInstruction::CreateParameter(0, loop_state_shape, "loop_state"));
    // Update the induction variable GTE(0).
    auto induction_variable =
        builder.AddInstruction(HloInstruction::CreateGetTupleElement(
            induction_variable_shape_, loop_state, 0));
    auto inc = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(1)));
    // add0 = Add(in0, 1)
    auto add0 = builder.AddInstruction(HloInstruction::CreateBinary(
        induction_variable->shape(), HloOpcode::kAdd, induction_variable, inc));
    // Update data GTE(1).
    HloInstruction* data = nullptr;
    if (nested) {
      data = builder.AddInstruction(HloInstruction::CreateGetTupleElement(
          nested_tuple_shape_, loop_state, 1));
      data = builder.AddInstruction(
          HloInstruction::CreateGetTupleElement(data_shape_, data, 0));
    } else {
      data = builder.AddInstruction(
          HloInstruction::CreateGetTupleElement(data_shape_, loop_state, 1));
    }
    auto update = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>(
            {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f})));
    // add1 = Add(in1, {1, 1, 1, 1, 1, 1, 1, 1})
    auto add1 = builder.AddInstruction(HloInstruction::CreateBinary(
        data_shape_, HloOpcode::kAdd, data, update));
    // Create output Tuple.
    if (nested) {
      auto nested_tuple =
          builder.AddInstruction(HloInstruction::CreateTuple({add1, add1}));
      builder.AddInstruction(HloInstruction::CreateTuple({add0, nested_tuple}));
    } else {
      builder.AddInstruction(HloInstruction::CreateTuple({add0, add1}));
    }
    return builder.Build();
  }

  // Builds a While body computation with the following nested tuple
  // sub-computation:
  //                            |
  //                    GTE(loop_state, 1)
  //                       /           \
  // GTE(GTE(loop_state, 1), 0)     GTE(GTE(loop_state, 1), 1)
  //           |                              |
  //          Add                           Reverse
  //           |                              |
  std::unique_ptr<HloComputation> BuildNestedBodyComputation() {
    auto builder = HloComputation::Builder(TestName() + ".Body");
    // Create param instruction to access loop state.
    auto loop_state = builder.AddInstruction(HloInstruction::CreateParameter(
        0, nested_loop_state_shape_, "loop_state"));
    // Update GTE(0).
    auto gte0 = builder.AddInstruction(HloInstruction::CreateGetTupleElement(
        induction_variable_shape_, loop_state, 0));
    auto inc = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(1)));
    auto add0 = builder.AddInstruction(HloInstruction::CreateBinary(
        gte0->shape(), HloOpcode::kAdd, gte0, inc));

    // GTE(loop_state, 1)
    auto gte1 = builder.AddInstruction(HloInstruction::CreateGetTupleElement(
        nested_tuple_shape_, loop_state, 1));
    // GTE(GTE(loop_state, 1), 0) -> Add
    auto gte10 = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(data_shape_, gte1, 0));
    auto update10 = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>(
            {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f})));
    auto add10 = builder.AddInstruction(HloInstruction::CreateBinary(
        data_shape_, HloOpcode::kAdd, gte10, update10));

    // GTE(GTE(loop_state, 1), 1) -> Reverse
    auto gte11 = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(data_shape_, gte1, 1));
    auto rev11 = builder.AddInstruction(
        HloInstruction::CreateReverse(data_shape_, gte11, {0}));

    // Create output Tuple.
    auto inner_tuple =
        builder.AddInstruction(HloInstruction::CreateTuple({add10, rev11}));
    builder.AddInstruction(HloInstruction::CreateTuple({add0, inner_tuple}));
    return builder.Build();
  }

  // Builds a While instruction using 'condition' and 'body' sub-computations.
  // Init operand is initialized to zeros of appropriate shape.
  HloInstruction* BuildWhileInstruction(HloComputation* condition,
                                        HloComputation* body,
                                        bool nested = false) {
    auto builder = HloComputation::Builder(TestName() + ".While");
    auto induction_var_init = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(0)));

    auto data_init = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>(
            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f})));

    if (nested) {
      auto inner_init = builder.AddInstruction(
          HloInstruction::CreateTuple({data_init, data_init}));
      auto loop_state_init = builder.AddInstruction(
          HloInstruction::CreateTuple({induction_var_init, inner_init}));
      auto while_hlo = builder.AddInstruction(HloInstruction::CreateWhile(
          loop_state_init->shape(), condition, body, loop_state_init));
      module_->AddEntryComputation(builder.Build());
      return while_hlo;
    }

    auto loop_state_init = builder.AddInstruction(
        HloInstruction::CreateTuple({induction_var_init, data_init}));
    auto while_hlo = builder.AddInstruction(HloInstruction::CreateWhile(
        loop_state_shape_, condition, body, loop_state_init));
    module_->AddEntryComputation(builder.Build());
    return while_hlo;
  }

  HloInstruction* BuildWhileInstruction_InitPointsToConstant() {
    auto builder = HloComputation::Builder(TestName() + ".While");
    auto data_init = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>(
            {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f})));
    return BuildWhileInstructionWithCustomInit(loop_state_shape_, data_init,
                                               &builder);
  }

  HloInstruction* BuildWhileInstruction_InitPointsToParameter() {
    auto builder = HloComputation::Builder(TestName() + ".While");
    auto data_init = builder.AddInstruction(
        HloInstruction::CreateParameter(0, data_shape_, "data_init"));
    return BuildWhileInstructionWithCustomInit(loop_state_shape_, data_init,
                                               &builder);
  }

  HloInstruction* BuildWhileInstruction_InitPointsToNonDistinct() {
    auto builder = HloComputation::Builder(TestName() + ".While");

    auto one = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
    auto one_vec = builder.AddInstruction(
        HloInstruction::CreateBroadcast(data_shape_, one, {}));
    auto data_init =
        builder.AddInstruction(HloInstruction::CreateTuple({one_vec, one_vec}));

    return BuildWhileInstructionWithCustomInit(nested_loop_state_shape_,
                                               data_init, &builder);
  }

  HloInstruction* BuildWhileInstruction_InitPointsToInterfering() {
    auto builder = HloComputation::Builder(TestName() + ".While");
    auto one = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
    auto data_init = builder.AddInstruction(
        HloInstruction::CreateBroadcast(data_shape_, one, {}));
    auto one_vec = builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR1<float>(
            {1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f})));
    // Take a reference to 'data_init' to make it interfere with while result.
    auto add = builder.AddInstruction(HloInstruction::CreateBinary(
        data_shape_, HloOpcode::kAdd, data_init, one_vec));

    auto xla_while = BuildWhileInstructionWithCustomInit(loop_state_shape_,
                                                         data_init, &builder);

    // Add an additional binary operation operating on the while and the
    // interfering add so that neither operation is dead.
    auto gte = xla_while->parent()->AddInstruction(
        HloInstruction::CreateGetTupleElement(
            ShapeUtil::GetSubshape(xla_while->shape(), {1}), xla_while, 1));
    auto sub = xla_while->parent()->AddInstruction(HloInstruction::CreateBinary(
        data_shape_, HloOpcode::kSubtract, add, gte));
    auto gte0 = xla_while->parent()->AddInstruction(
        HloInstruction::CreateGetTupleElement(
            ShapeUtil::GetSubshape(xla_while->shape(), {0}), xla_while, 0));
    auto tuple = xla_while->parent()->AddInstruction(
        HloInstruction::CreateTuple({gte0, sub}));

    xla_while->parent()->set_root_instruction(tuple);

    return xla_while;
  }

  HloInstruction* BuildWhileInstructionWithCustomInit(
      const Shape& loop_state_shape, HloInstruction* data_init,
      HloComputation::Builder* builder) {
    const bool nested =
        ShapeUtil::Equal(loop_state_shape, nested_loop_state_shape_);
    auto induction_var_init = builder->AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(0)));
    auto condition = module_->AddEmbeddedComputation(
        BuildConditionComputation(loop_state_shape));
    auto body = module_->AddEmbeddedComputation(
        BuildIndependentBodyComputation(nested));
    auto loop_state_init = builder->AddInstruction(
        HloInstruction::CreateTuple({induction_var_init, data_init}));
    auto while_hlo = builder->AddInstruction(HloInstruction::CreateWhile(
        loop_state_shape, condition, body, loop_state_init));
    module_->AddEntryComputation(builder->Build());
    return while_hlo;
  }

  std::unique_ptr<HloModule> module_;
  Shape induction_variable_shape_ = ShapeUtil::MakeShape(S32, {});
  Shape data_shape_ = ShapeUtil::MakeShape(F32, {8});
  Shape loop_state_shape_ =
      ShapeUtil::MakeTupleShape({induction_variable_shape_, data_shape_});
  Shape nested_tuple_shape_ =
      ShapeUtil::MakeTupleShape({data_shape_, data_shape_});
  Shape nested_loop_state_shape_ = ShapeUtil::MakeTupleShape(
      {induction_variable_shape_, nested_tuple_shape_});
  Shape condition_result_shape_ = ShapeUtil::MakeShape(PRED, {});
};

// Tests while body computation with independent tuple elements:
//
//   While.Body({in0, in1})
//     out0 = Add(in0, 1)
//     out1 = Add(in1, {1, 1, 1, 1, 1, 1, 1, 1})
//     Tuple(out0, out1)
//
// CopyInsertion pass should not generate any copies.
//
TEST_F(WhileCopyInsertionTest, IndependentTupleElements) {
  auto condition = module_->AddEmbeddedComputation(
      BuildConditionComputation(loop_state_shape_));
  auto body =
      module_->AddEmbeddedComputation(BuildIndependentBodyComputation());
  auto while_hlo = BuildWhileInstruction(condition, body);

  InsertCopies(module_.get());

  // Body should have no copies as the adds can be done inplace.
  EXPECT_EQ(CountCopies(*body), 0);
  EXPECT_EQ(CountControlEdges(*module_), 0);

  // Both init indices need copies as they are constants.
  EXPECT_THAT(while_hlo->operand(0),
              op::Tuple(op::Copy(op::Constant()), op::Copy(op::Constant())));
}

TEST_F(WhileCopyInsertionTest, DisableWhileLoopCopiesReplicatedInitBuffers) {
  const std::string& hlo_string = R"(
HloModule ReplicatedInitBuffers

%Body (loop_state: (s32[], f32[8], f32[8])) -> (s32[], f32[8], f32[8]) {
  %loop_state = (s32[], f32[8], f32[8]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %c1 = s32[] constant(1)
  %next_indvar = s32[] add(%indvar, %c1)
  %v1 = f32[8] get-tuple-element(%loop_state), index=1
  %f1 = f32[] constant(1.0)
  %c_add = f32[8] broadcast(%f1)
  %next_v1 = f32[8] add(%v1, %c_add)
  %v2 = f32[8] get-tuple-element(%loop_state), index=2
  %next_v2 = f32[8] add(%v2, %c_add)
  ROOT %tuple = (s32[], f32[8], f32[8]) tuple(%next_indvar, %next_v1, %next_v2)
}

%Condition (loop_state: (s32[], f32[8], f32[8])) -> pred[] {
  %loop_state = (s32[], f32[8], f32[8]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %limit = s32[] constant(10)
  ROOT %cmp = pred[] compare(%indvar, %limit), direction=LT
}

ENTRY %WhileEntry () -> f32[8] {
  %c0 = s32[] constant(0)
  %indvar_init = s32[] negate(%c0)
  %zero = f32[] constant(0.0)
  %shared_init = f32[8] broadcast(%zero)
  %init_tuple = (s32[], f32[8], f32[8]) tuple(%indvar_init, %shared_init, %shared_init)
  %while = (s32[], f32[8], f32[8]) while(%init_tuple),
                condition=%Condition, body=%Body,
                frontend_attributes={xla_disable_while_loop_copies="true"}
  ROOT %out = f32[8] get-tuple-element(%while), index=1
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());

  // Loop body should have zero copies.
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("Body")), 0);
  EXPECT_EQ(CountControlEdges(*module), 0);

  // In init tuple, index 1 and index 2 share the same broadcast buffer.
  // The first occurrence of the buffer should not be copied, but the duplicate
  // index must be copied to ensure distinct buffers.
  auto while_hlo = module->entry_computation()->root_instruction()->operand(0);
  EXPECT_THAT(while_hlo->operand(0), op::Tuple(op::Negate(), op::Broadcast(),
                                               op::Copy(op::Broadcast())));
  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(WhileCopyInsertionTest, DisableWhileLoopCopiesDistinctInitBuffers) {
  const std::string& hlo_string = R"(
HloModule DistinctInitBuffers

%Body (loop_state: (s32[], f32[8], f32[8])) -> (s32[], f32[8], f32[8]) {
  %loop_state = (s32[], f32[8], f32[8]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %c1 = s32[] constant(1)
  %next_indvar = s32[] add(%indvar, %c1)
  %v1 = f32[8] get-tuple-element(%loop_state), index=1
  %f1 = f32[] constant(1.0)
  %c_add = f32[8] broadcast(%f1)
  %next_v1 = f32[8] add(%v1, %c_add)
  %v2 = f32[8] get-tuple-element(%loop_state), index=2
  %next_v2 = f32[8] add(%v2, %c_add)
  ROOT %tuple = (s32[], f32[8], f32[8]) tuple(%next_indvar, %next_v1, %next_v2)
}

%Condition (loop_state: (s32[], f32[8], f32[8])) -> pred[] {
  %loop_state = (s32[], f32[8], f32[8]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %limit = s32[] constant(10)
  ROOT %cmp = pred[] compare(%indvar, %limit), direction=LT
}

ENTRY %WhileEntry () -> f32[8] {
  %c0 = s32[] constant(0)
  %indvar_init = s32[] negate(%c0)
  %zero = f32[] constant(0.0)
  %one = f32[] constant(1.0)
  %init1 = f32[8] broadcast(%zero)
  %init2 = f32[8] broadcast(%one)
  %init_tuple = (s32[], f32[8], f32[8]) tuple(%indvar_init, %init1, %init2)
  %while = (s32[], f32[8], f32[8]) while(%init_tuple),
                condition=%Condition, body=%Body,
                frontend_attributes={xla_disable_while_loop_copies="true"}
  ROOT %out = f32[8] get-tuple-element(%while), index=1
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());

  // Loop body should have zero copies.
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("Body")), 0);
  EXPECT_EQ(CountControlEdges(*module), 0);

  // All buffers are distinct; no copies should be added anywhere.
  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(WhileCopyInsertionTest,
       DisableWhileLoopCopiesDisjointInPlaceTupleIndex) {
  const std::string& hlo_string = R"(
HloModule DisjointInPlaceTupleIndex

%Body (loop_state: (s32[], f32[16])) -> (s32[], f32[16]) {
  %loop_state = (s32[], f32[16]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %c1 = s32[] constant(1)
  %next_indvar = s32[] add(%indvar, %c1)
  %acc = f32[16] get-tuple-element(%loop_state), index=1
  %f1 = f32[] constant(1.0)
  %update = f32[4] broadcast(%f1)
  %c0 = s32[] constant(0)
  %dus = f32[16] dynamic-update-slice(%acc, %update, %c0),
      frontend_attributes={xla_disjoint_read_write_regions="true"}
  ROOT %tuple = (s32[], f32[16]) tuple(%next_indvar, %dus)
}

%Condition (loop_state: (s32[], f32[16])) -> pred[] {
  %loop_state = (s32[], f32[16]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %limit = s32[] constant(10)
  ROOT %cmp = pred[] compare(%indvar, %limit), direction=LT
}

ENTRY %WhileEntry () -> f32[16] {
  %c0 = s32[] constant(0)
  %indvar_init = s32[] negate(%c0)
  %zero = f32[] constant(0.0)
  %init_acc = f32[16] broadcast(%zero)
  %init_tuple = (s32[], f32[16]) tuple(%indvar_init, %init_acc)
  %while = (s32[], f32[16]) while(%init_tuple),
                condition=%Condition, body=%Body,
                frontend_attributes={xla_disable_while_loop_copies="true"}
  ROOT %out = f32[16] get-tuple-element(%while), index=1
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());

  // Loop body should have zero copies because the DUS has disjoint read/write
  // regions.
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("Body")), 0);
  EXPECT_EQ(CountControlEdges(*module), 0);
  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(WhileCopyInsertionTest,
       DisableWhileLoopCopiesNonDisjointInPlaceRetainsInitCopy) {
  const std::string& hlo_string = R"(
HloModule NonDisjointInPlaceRetainsInitCopy

%Body (loop_state: (s32[], f32[16])) -> (s32[], f32[16]) {
  %loop_state = (s32[], f32[16]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %c1 = s32[] constant(1)
  %next_indvar = s32[] add(%indvar, %c1)
  %acc = f32[16] get-tuple-element(%loop_state), index=1
  %f1 = f32[] constant(1.0)
  %update = f32[4] broadcast(%f1)
  %c0 = s32[] constant(0)
  %dus = f32[16] dynamic-update-slice(%acc, %update, %c0)
  ROOT %tuple = (s32[], f32[16]) tuple(%next_indvar, %dus)
}

%Condition (loop_state: (s32[], f32[16])) -> pred[] {
  %loop_state = (s32[], f32[16]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %limit = s32[] constant(10)
  ROOT %cmp = pred[] compare(%indvar, %limit), direction=LT
}

ENTRY %WhileEntry () -> (f32[16], f32[16]) {
  %c0 = s32[] constant(0)
  %indvar_init = s32[] negate(%c0)
  %zero = f32[] constant(0.0)
  %init_acc = f32[16] broadcast(%zero)
  %init_tuple = (s32[], f32[16]) tuple(%indvar_init, %init_acc)
  %while = (s32[], f32[16]) while(%init_tuple),
                condition=%Condition, body=%Body,
                frontend_attributes={xla_disable_while_loop_copies="true"}
  %out = f32[16] get-tuple-element(%while), index=1
  ROOT %root = (f32[16], f32[16]) tuple(%out, %init_acc)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());

  // Because DUS lacks disjoint read/write regions,
  // IsDisjointInPlaceWhileTupleIndex returns false. With %init_acc live across
  // the loop, the init copy is retained.
  auto while_hlo =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(while_hlo->operand(0),
              op::Tuple(op::Negate(), op::Copy(op::Broadcast())));
  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(WhileCopyInsertionTest,
       DisableWhileLoopCopiesCompetingReadersRetainsInitCopy) {
  const std::string& hlo_string = R"(
HloModule CompetingReadersRetainsInitCopy

%Body (loop_state: (s32[], f32[16])) -> (s32[], f32[16]) {
  %loop_state = (s32[], f32[16]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %c1 = s32[] constant(1)
  %next_indvar = s32[] add(%indvar, %c1)
  %acc = f32[16] get-tuple-element(%loop_state), index=1
  %c0 = s32[] constant(0)
  %slice = f32[4] dynamic-slice(%acc, %c0), dynamic_slice_sizes={4}
  %update = f32[4] negate(%slice)
  %dus = f32[16] dynamic-update-slice(%acc, %update, %c0),
      frontend_attributes={xla_disjoint_read_write_regions="true"}
  ROOT %tuple = (s32[], f32[16]) tuple(%next_indvar, %dus)
}

%Condition (loop_state: (s32[], f32[16])) -> pred[] {
  %loop_state = (s32[], f32[16]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %limit = s32[] constant(10)
  ROOT %cmp = pred[] compare(%indvar, %limit), direction=LT
}

ENTRY %WhileEntry () -> (f32[16], f32[16]) {
  %c0 = s32[] constant(0)
  %indvar_init = s32[] negate(%c0)
  %zero = f32[] constant(0.0)
  %init_acc = f32[16] broadcast(%zero)
  %init_tuple = (s32[], f32[16]) tuple(%indvar_init, %init_acc)
  %while = (s32[], f32[16]) while(%init_tuple),
                condition=%Condition, body=%Body,
                frontend_attributes={xla_disable_while_loop_copies="true"}
  %out = f32[16] get-tuple-element(%while), index=1
  ROOT %root = (f32[16], f32[16]) tuple(%out, %init_acc)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());

  // %acc has multiple users (dynamic-slice and DUS), so
  // IsDisjointInPlaceWhileTupleIndex returns false and init copy is retained
  // because %init_acc is live across the loop.
  auto while_hlo =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(while_hlo->operand(0),
              op::Tuple(op::Negate(), op::Copy(op::Broadcast())));
  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(WhileCopyInsertionTest,
       DisableWhileLoopCopiesDependentArraysRetainBodyCopies) {
  const std::string& hlo_string = R"(
HloModule DependentArraysRetainBodyCopies

%Body (loop_state: (s32[], f32[8], f32[8])) -> (s32[], f32[8], f32[8]) {
  %loop_state = (s32[], f32[8], f32[8]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %c1 = s32[] constant(1)
  %next_indvar = s32[] add(%indvar, %c1)
  %v1 = f32[8] get-tuple-element(%loop_state), index=1
  %v2 = f32[8] get-tuple-element(%loop_state), index=2
  %f1 = f32[] constant(1.0)
  %c_add = f32[8] broadcast(%f1)
  %out1 = f32[8] add(%v1, %c_add)
  %out2 = f32[8] add(%v1, %v2)
  ROOT %tuple = (s32[], f32[8], f32[8]) tuple(%next_indvar, %out1, %out2)
}

%Condition (loop_state: (s32[], f32[8], f32[8])) -> pred[] {
  %loop_state = (s32[], f32[8], f32[8]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %limit = s32[] constant(10)
  ROOT %cmp = pred[] compare(%indvar, %limit), direction=LT
}

ENTRY %WhileEntry () -> f32[8] {
  %c0 = s32[] constant(0)
  %indvar_init = s32[] negate(%c0)
  %zero = f32[] constant(0.0)
  %one = f32[] constant(1.0)
  %init1 = f32[8] broadcast(%zero)
  %init2 = f32[8] broadcast(%one)
  %init_tuple = (s32[], f32[8], f32[8]) tuple(%indvar_init, %init1, %init2)
  %while = (s32[], f32[8], f32[8]) while(%init_tuple),
                condition=%Condition, body=%Body,
                frontend_attributes={xla_disable_while_loop_copies="true"}
  ROOT %out = f32[8] get-tuple-element(%while), index=1
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());

  // In %Body, %v1 is read by both %out1 and %out2. Copy insertion orders %out2
  // before %out1 via a control dependency so %out1 can overwrite %v1 in place
  // without a copy.
  HloComputation* body = module->GetComputationWithName("Body");
  EXPECT_EQ(CountCopies(*body), 0);
  EXPECT_THAT(FindInstruction(module.get(), "out1")->control_predecessors(),
              ::testing::ElementsAre(FindInstruction(module.get(), "out2")));
}

TEST_F(WhileCopyInsertionTest, DisableWhileLoopCopiesAsyncPipelinedTupleIndex) {
  const std::string& hlo_string = R"(
HloModule AsyncPipelinedWhile

%Body (loop_state: (s32[], (f32[8], f32[8]))) -> (s32[], (f32[8], f32[8])) {
  %loop_state = (s32[], (f32[8], f32[8])) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %c1 = s32[] constant(1)
  %next_indvar = s32[] add(%indvar, %c1)
  %async_state = (f32[8], f32[8]) get-tuple-element(%loop_state), index=1
  %done = f32[8] collective-permute-done(%async_state)
  %next_async_start = (f32[8], f32[8]) collective-permute-start(%done),
      source_target_pairs={{0,1}},
      frontend_attributes={xla_disjoint_read_write_regions="true"}
  ROOT %tuple = (s32[], (f32[8], f32[8])) tuple(%next_indvar, %next_async_start)
}

%Condition (loop_state: (s32[], (f32[8], f32[8]))) -> pred[] {
  %loop_state = (s32[], (f32[8], f32[8])) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %limit = s32[] constant(10)
  ROOT %cmp = pred[] compare(%indvar, %limit), direction=LT
}

ENTRY %WhileEntry (init_data: f32[8]) -> f32[8] {
  %init_data = f32[8] parameter(0)
  %init_buf = f32[8] negate(%init_data)
  %c0 = s32[] constant(0)
  %indvar_init = s32[] negate(%c0)
  %async_start_init = (f32[8], f32[8]) collective-permute-start(%init_buf),
      source_target_pairs={{0,1}},
      frontend_attributes={xla_disjoint_read_write_regions="true"}
  %init_tuple = (s32[], (f32[8], f32[8])) tuple(%indvar_init, %async_start_init)
  %while = (s32[], (f32[8], f32[8])) while(%init_tuple),
                condition=%Condition, body=%Body,
                frontend_attributes={xla_disable_while_loop_copies="true"}
  %final_async_state = (f32[8], f32[8]) get-tuple-element(%while), index=1
  ROOT %final_done = f32[8] collective-permute-done(%final_async_state)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());

  // Loop body should have zero copies for the pipelined async state.
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("Body")), 0);
  EXPECT_EQ(CountControlEdges(*module), 0);
  // While loop operand tuple has no copies inserted around the loop.
  auto while_hlo =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(while_hlo->operand(0),
              op::Tuple(op::Negate(), op::CollectivePermuteStart(op::Copy())));
  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(WhileCopyInsertionTest, DisableWhileLoopCopiesDuplicateInitBuffers) {
  const std::string& hlo_string = R"(
HloModule DuplicateInitBuffers

%Body (loop_state: (s32[], f32[16], f32[16])) -> (s32[], f32[16], f32[16]) {
  %loop_state = (s32[], f32[16], f32[16]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %c1 = s32[] constant(1)
  %next_indvar = s32[] add(%indvar, %c1)
  %acc1 = f32[16] get-tuple-element(%loop_state), index=1
  %acc2 = f32[16] get-tuple-element(%loop_state), index=2
  %f1 = f32[] constant(1.0)
  %update = f32[4] broadcast(%f1)
  %c0 = s32[] constant(0)
  %dus1 = f32[16] dynamic-update-slice(%acc1, %update, %c0),
      frontend_attributes={xla_disjoint_read_write_regions="true"}
  %dus2 = f32[16] dynamic-update-slice(%acc2, %update, %c0),
      frontend_attributes={xla_disjoint_read_write_regions="true"}
  ROOT %tuple = (s32[], f32[16], f32[16]) tuple(%next_indvar, %dus1, %dus2)
}

%Condition (loop_state: (s32[], f32[16], f32[16])) -> pred[] {
  %loop_state = (s32[], f32[16], f32[16]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %limit = s32[] constant(10)
  ROOT %cmp = pred[] compare(%indvar, %limit), direction=LT
}

ENTRY %WhileEntry () -> (f32[16], f32[16]) {
  %c0 = s32[] constant(0)
  %indvar_init = s32[] negate(%c0)
  %zero = f32[] constant(0.0)
  %init_buf = f32[16] broadcast(%zero)
  %init_tuple = (s32[], f32[16], f32[16]) tuple(%indvar_init, %init_buf, %init_buf)
  %while = (s32[], f32[16], f32[16]) while(%init_tuple),
                condition=%Condition, body=%Body,
                frontend_attributes={xla_disable_while_loop_copies="true"}
  %out1 = f32[16] get-tuple-element(%while), index=1
  %out2 = f32[16] get-tuple-element(%while), index=2
  ROOT %root = (f32[16], f32[16]) tuple(%out1, %out2)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());

  // Loop body should have zero copies.
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("Body")), 0);
  EXPECT_EQ(CountControlEdges(*module), 0);
  // Exactly one copy outside the loop to separate duplicate init buffers.
  auto while_hlo =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(while_hlo->operand(0), op::Tuple(op::Negate(), op::Broadcast(),
                                               op::Copy(op::Broadcast())));
  EXPECT_EQ(CountCopies(*module), 1);
}

// %init_buf reaches the annotated loop twice: directly at index 2 and through
// the output of %first at index 1, which aliases the init of %first. The
// duplicate is only visible on the unmodified module: once %first has its init
// copied, %init_buf no longer shares a buffer with the output of %first.
constexpr absl::string_view kDuplicateInitBuffersThroughEarlierWhileHlo = R"(
HloModule DuplicateInitBuffersThroughEarlierWhile

%FirstBody (loop_state: (s32[], f32[16])) -> (s32[], f32[16]) {
  %loop_state = (s32[], f32[16]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %c1 = s32[] constant(1)
  %next_indvar = s32[] add(%indvar, %c1)
  %data = f32[16] get-tuple-element(%loop_state), index=1
  %f1 = f32[] constant(1.0)
  %c_add = f32[16] broadcast(%f1)
  %next_data = f32[16] add(%data, %c_add)
  ROOT %tuple = (s32[], f32[16]) tuple(%next_indvar, %next_data)
}

%FirstCondition (loop_state: (s32[], f32[16])) -> pred[] {
  %loop_state = (s32[], f32[16]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %limit = s32[] constant(10)
  ROOT %cmp = pred[] compare(%indvar, %limit), direction=LT
}

%Body (loop_state: (s32[], f32[16], f32[16])) -> (s32[], f32[16], f32[16]) {
  %loop_state = (s32[], f32[16], f32[16]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %c1 = s32[] constant(1)
  %next_indvar = s32[] add(%indvar, %c1)
  %acc1 = f32[16] get-tuple-element(%loop_state), index=1
  %acc2 = f32[16] get-tuple-element(%loop_state), index=2
  %f1 = f32[] constant(1.0)
  %update = f32[4] broadcast(%f1)
  %c0 = s32[] constant(0)
  %dus1 = f32[16] dynamic-update-slice(%acc1, %update, %c0),
      frontend_attributes={xla_disjoint_read_write_regions="true"}
  %dus2 = f32[16] dynamic-update-slice(%acc2, %update, %c0),
      frontend_attributes={xla_disjoint_read_write_regions="true"}
  ROOT %tuple = (s32[], f32[16], f32[16]) tuple(%next_indvar, %dus1, %dus2)
}

%Condition (loop_state: (s32[], f32[16], f32[16])) -> pred[] {
  %loop_state = (s32[], f32[16], f32[16]) parameter(0)
  %indvar = s32[] get-tuple-element(%loop_state), index=0
  %limit = s32[] constant(10)
  ROOT %cmp = pred[] compare(%indvar, %limit), direction=LT
}

ENTRY %WhileEntry () -> (f32[16], f32[16], f32[16]) {
  %c0 = s32[] constant(0)
  %indvar_init = s32[] negate(%c0)
  %zero = f32[] constant(0.0)
  %init_buf = f32[16] broadcast(%zero)
  %first_init = (s32[], f32[16]) tuple(%indvar_init, %init_buf)
  %first = (s32[], f32[16]) while(%first_init),
                condition=%FirstCondition, body=%FirstBody
  %first_data = f32[16] get-tuple-element(%first), index=1
  %init_tuple = (s32[], f32[16], f32[16]) tuple(%indvar_init, %first_data, %init_buf)
  %while = (s32[], f32[16], f32[16]) while(%init_tuple),
                condition=%Condition, body=%Body,
                frontend_attributes={xla_disable_while_loop_copies="true"}
  %out1 = f32[16] get-tuple-element(%while), index=1
  %out2 = f32[16] get-tuple-element(%while), index=2
  ROOT %root = (f32[16], f32[16], f32[16]) tuple(%out1, %out2, %init_buf)
}
)";

TEST_F(WhileCopyInsertionTest,
       DisableWhileLoopCopiesDuplicateInitBuffersThroughEarlierWhile) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(
                           kDuplicateInitBuffersThroughEarlierWhileHlo));
  InsertCopies(module.get());

  EXPECT_EQ(CountCopies(*module->GetComputationWithName("Body")), 0);
  // The duplicate at index 2 is copied; %init_buf is live out, so the in-place
  // update of index 2 could not run on its buffer.
  const HloInstruction* while_hlo =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(while_hlo->operand(0),
              op::Tuple(op::Negate(), op::GetTupleElement(op::While()),
                        op::Copy(op::Broadcast())));
}

// Same module through the interference step alone, so the copy cannot come
// from the alias analysis that later steps build.
TEST_F(WhileCopyInsertionTest,
       DisableWhileLoopCopiesDuplicateInitBuffersInterferenceStepOnly) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(
                           kDuplicateInitBuffersThroughEarlierWhileHlo));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_OK(CopyInsertionTestPeer::AddCopiesToResolveInterference(
      copy_insertion, module.get()));

  EXPECT_EQ(CountCopies(*module->GetComputationWithName("Body")), 0);
  // The step deep copies the init, which leaves get-tuple-element/tuple
  // rewraps for the tuple simplifier of the full pass; look through them.
  auto through_rewraps = [](const HloInstruction* instr) {
    while (instr->opcode() == HloOpcode::kGetTupleElement &&
           instr->operand(0)->opcode() == HloOpcode::kTuple) {
      instr = instr->operand(0)->operand(instr->tuple_index());
    }
    return instr;
  };
  const HloInstruction* while_hlo =
      module->entry_computation()->root_instruction()->operand(0)->operand(0);
  const HloInstruction* init = while_hlo->operand(0);
  ASSERT_EQ(init->opcode(), HloOpcode::kTuple);
  const HloInstruction* copy0 = through_rewraps(init->operand(0));
  ASSERT_THAT(copy0, op::Copy());
  EXPECT_THAT(through_rewraps(copy0->operand(0)), op::Negate());
  EXPECT_THAT(through_rewraps(init->operand(1)),
              op::GetTupleElement(op::While()));
  const HloInstruction* copy = through_rewraps(init->operand(2));
  ASSERT_THAT(copy, op::Copy());
  EXPECT_THAT(through_rewraps(copy->operand(0)), op::Broadcast());
}

TEST_F(WhileCopyInsertionTest,
       DisableWhileLoopCopiesSharedScalarAndNestedConstant) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule SharedScalarAndNestedConstant
%c1 (i: s32[]) -> pred[] { %i = s32[] parameter(0) ROOT %r = pred[] constant(true) }
%b1 (i: s32[]) -> s32[] { %i = s32[] parameter(0) %k = s32[] constant(1) ROOT %n = s32[] add(%i, %k) }
%c2 (i: s32[]) -> pred[] { %i = s32[] parameter(0) ROOT %r = pred[] constant(true) }
%b2 (i: s32[]) -> s32[] { %i = s32[] parameter(0) %k = s32[] constant(1) ROOT %n = s32[] add(%i, %k) }
%ic (i: s32[]) -> pred[] { %i = s32[] parameter(0) ROOT %r = pred[] constant(true) }
%ib (i: s32[]) -> s32[] { %i = s32[] parameter(0) %k = s32[] constant(1) ROOT %n = s32[] add(%i, %k) }
%oc (i: s32[]) -> pred[] { %i = s32[] parameter(0) ROOT %r = pred[] constant(true) }
%ob (i: s32[]) -> s32[] {
  %i = s32[] parameter(0)
  %c0_inner = s32[] constant(0)
  %inner = s32[] while(%c0_inner), condition=%ic, body=%ib, frontend_attributes={xla_disable_while_loop_copies="true"}
  ROOT %n = s32[] add(%i, %inner)
}
ENTRY %main () -> (s32[], s32[], s32[], s32[]) {
  %c0 = s32[] constant(0)
  %w1 = s32[] while(%c0), condition=%c1, body=%b1, frontend_attributes={xla_disable_while_loop_copies="true"}
  %w2 = s32[] while(%c0), condition=%c2, body=%b2, frontend_attributes={xla_disable_while_loop_copies="true"}
  %outer = s32[] while(%c0), condition=%oc, body=%ob, frontend_attributes={xla_disable_while_loop_copies="true"}
  ROOT %res = (s32[], s32[], s32[], s32[]) tuple(%w1, %w2, %outer, %c0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  InsertCopies(module.get());
  ASSERT_OK_AND_ASSIGN(auto aa,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  auto buf = [&](absl::string_view n) {
    return aa->GetUniqueBufferAt(FindInstruction(module.get(), n)).id();
  };
  EXPECT_NE(buf("c0"), buf("w1"));
  EXPECT_NE(buf("c0"), buf("w2"));
  EXPECT_NE(buf("w1"), buf("w2"));
  EXPECT_NE(buf("c0_inner"), buf("inner"));
  EXPECT_THAT(FindInstruction(module.get(), "inner")->operand(0),
              op::Copy(op::Constant()));
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("b1")), 0);
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("b2")), 0);
}

TEST_F(WhileCopyInsertionTest,
       DisableWhileLoopCopiesPrologueAsyncAndIntermediaries) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule PrologueAsyncAndIntermediaries
%ds (b: f32[8,8], r: s32[], c: s32[]) -> f32[4,4] {
  %b = f32[8,8] parameter(0)
  %r = s32[] parameter(1)
  %c = s32[] parameter(2)
  ROOT %out = f32[4,4] dynamic-slice(%b, %r, %c), dynamic_slice_sizes={4,4}
}
%Body (s: (s32[], f32[8,8], s32[], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), (s32[], ((f32[], f32[]))))) ->
      (s32[], f32[8,8], s32[], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), (s32[], ((f32[], f32[])))) {
  %s = (s32[], f32[8,8], s32[], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), (s32[], ((f32[], f32[])))) parameter(0)
  %i = s32[] get-tuple-element(%s), index=0
  %buf = f32[8,8] get-tuple-element(%s), index=1
  %col = s32[] get-tuple-element(%s), index=2
  %tok = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) get-tuple-element(%s), index=3
  %slice = f32[4,4] async-done(%tok)
  %w1 = (s32[], ((f32[], f32[]))) get-tuple-element(%s), index=4
  %sib = s32[] get-tuple-element(%w1), index=0
  %w2 = ((f32[], f32[])) get-tuple-element(%w1), index=1
  %cp_tok = (f32[], f32[]) get-tuple-element(%w2), index=0
  %cp_bar = (f32[], f32[]) opt-barrier(%cp_tok)
  %rewrap = ((f32[], f32[])) tuple(%cp_bar)
  %unwrap = (f32[], f32[]) get-tuple-element(%rewrap), index=0
  %done = f32[] collective-permute-done(%unwrap)
  %one = s32[] constant(1)
  %next_i = s32[] add(%i, %one)
  %next_sib = s32[] add(%sib, %one)
  %f1 = f32[] constant(1.0)
  %next_val = f32[] add(%done, %f1)
  %next_s = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) async-start(%buf, %next_i, %col), calls=%ds
  %next_tok = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) async-update(%next_s)
  %next_cp = (f32[], f32[]) collective-permute-start(%next_val), source_target_pairs={{0,1}}
  %next_bar = (f32[], f32[]) opt-barrier(%next_cp)
  %bw1 = ((f32[], f32[])) tuple(%next_bar)
  %bw2 = (((f32[], f32[]))) tuple(%bw1)
  %bg1 = ((f32[], f32[])) get-tuple-element(%bw2), index=0
  %bg2 = (f32[], f32[]) get-tuple-element(%bg1), index=0
  %next_w2 = ((f32[], f32[])) tuple(%bg2)
  %next_w1 = (s32[], ((f32[], f32[]))) tuple(%next_sib, %next_w2)
  ROOT %out = (s32[], f32[8,8], s32[], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), (s32[], ((f32[], f32[]))))
      tuple(%next_i, %buf, %col, %next_tok, %next_w1)
}
%Cond (s: (s32[], f32[8,8], s32[], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), (s32[], ((f32[], f32[]))))) -> pred[] {
  %s = (s32[], f32[8,8], s32[], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), (s32[], ((f32[], f32[])))) parameter(0)
  %i = s32[] get-tuple-element(%s), index=0
  %lim = s32[] constant(4)
  ROOT %cmp = pred[] compare(%i, %lim), direction=LT
}
ENTRY %main (buf: f32[8,8], x: f32[]) -> (f32[], s32[], f32[], s32[]) {
  %buf = f32[8,8] parameter(0)
  %x = f32[] parameter(1)
  %row0 = s32[] constant(0)
  %col_zero = s32[] constant(0)
  %prologue_start = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) async-start(%buf, %row0, %col_zero), calls=%ds
  %prologue = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) async-update(%prologue_start)
  %cp_pro = (f32[], f32[]) collective-permute-start(%x), source_target_pairs={{0,1}}
  %sh = (f32[], f32[]) custom-call(%cp_pro), custom_call_target="Sharding"
  %bar_init = (f32[], f32[]) opt-barrier(%sh)
  %tw1 = ((f32[], f32[])) tuple(%bar_init)
  %tw2 = (((f32[], f32[]))) tuple(%tw1)
  %tg1 = ((f32[], f32[])) get-tuple-element(%tw2), index=0
  %tg2 = (f32[], f32[]) get-tuple-element(%tg1), index=0
  %w2 = ((f32[], f32[])) tuple(%tg2)
  %w1 = (s32[], ((f32[], f32[]))) tuple(%row0, %w2)
  %init = (s32[], f32[8,8], s32[], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), (s32[], ((f32[], f32[]))))
      tuple(%row0, %buf, %col_zero, %prologue, %w1)
  %while = (s32[], f32[8,8], s32[], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), (s32[], ((f32[], f32[]))))
      while(%init), condition=%Cond, body=%Body,
      frontend_attributes={xla_disable_while_loop_copies="true"}
  %out_w1 = (s32[], ((f32[], f32[]))) get-tuple-element(%while), index=4
  %out_sib = s32[] get-tuple-element(%out_w1), index=0
  %out_w2 = ((f32[], f32[])) get-tuple-element(%out_w1), index=1
  %out_tok = (f32[], f32[]) get-tuple-element(%out_w2), index=0
  %final_done = f32[] collective-permute-done(%out_tok)
  ROOT %res = (f32[], s32[], f32[], s32[]) tuple(%final_done, %out_sib, %x, %row0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_OK(copy_insertion.Run(module.get()).status());
  ASSERT_OK(verifier().Run(module.get()).status());
  ASSERT_OK_AND_ASSIGN(auto aa,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  auto buf = [&](absl::string_view n, ShapeIndex i = {}) {
    return aa->GetUniqueBufferAt(FindInstruction(module.get(), n), i).id();
  };
  const HloInstruction* ps = FindInstruction(module.get(), "prologue_start");
  EXPECT_THAT(ps->operand(1), op::Copy(op::Constant()));
  EXPECT_EQ(ps->operand(2), FindInstruction(module.get(), "col_zero"));
  EXPECT_EQ(FindInstruction(module.get(), "cp_pro")->user_count(), 1);
  EXPECT_EQ(FindInstruction(module.get(), "bar_init")->user_count(), 1);
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("Body")), 0);
  EXPECT_NE(buf("row0"), buf("next_i"));
  EXPECT_NE(buf("row0"), buf("while", {0}));
  EXPECT_NE(buf("row0"), buf("while", {4, 0}));
  EXPECT_NE(buf("while", {0}), buf("while", {4, 0}));
  EXPECT_NE(buf("x"), buf("next_val"));
}

TEST_F(WhileCopyInsertionTest,
       DisableWhileLoopCopiesAsyncEmptyTuplePlaceholderAndSibling) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule AsyncEmptyTuplePlaceholderAndSibling
%fn_e () -> () { ROOT %out = () tuple() }
%fn_s (x: s32[]) -> s32[] {
  %x = s32[] parameter(0)
  ROOT %out = s32[] negate(%x)
}
%fn_p (p: (s32[], f32[4])) -> f32[4] {
  %p = (s32[], f32[4]) parameter(0)
  ROOT %b = f32[4] get-tuple-element(%p), index=1
}
%C (s: (s32[], ((), (), s32[]), (f32[], f32[]), (f32[], f32[]), s32[], ((s32[]), s32[], s32[]), (((s32[], f32[4])), f32[4], s32[]), b(f32[4]))) -> pred[] {
  %s = (s32[], ((), (), s32[]), (f32[], f32[]), (f32[], f32[]), s32[], ((s32[]), s32[], s32[]), (((s32[], f32[4])), f32[4], s32[]), b(f32[4])) parameter(0)
  ROOT %c = pred[] constant(true)
}
%B (s: (s32[], ((), (), s32[]), (f32[], f32[]), (f32[], f32[]), s32[], ((s32[]), s32[], s32[]), (((s32[], f32[4])), f32[4], s32[]), b(f32[4]))) ->
    (s32[], ((), (), s32[]), (f32[], f32[]), (f32[], f32[]), s32[], ((s32[]), s32[], s32[]), (((s32[], f32[4])), f32[4], s32[]), b(f32[4])) {
  %s = (s32[], ((), (), s32[]), (f32[], f32[]), (f32[], f32[]), s32[], ((s32[]), s32[], s32[]), (((s32[], f32[4])), f32[4], s32[]), b(f32[4])) parameter(0)
  %i = s32[] get-tuple-element(%s), index=0
  %e = ((), (), s32[]) get-tuple-element(%s), index=1
  %st1 = (f32[], f32[]) get-tuple-element(%s), index=3
  %sib = s32[] get-tuple-element(%s), index=4
  %as_s = ((s32[]), s32[], s32[]) get-tuple-element(%s), index=5
  %as_p = (((s32[], f32[4])), f32[4], s32[]) get-tuple-element(%s), index=6
  %eb = b(f32[4]) get-tuple-element(%s), index=7
  %de = () async-done(%e)
  %ds = f32[] collective-permute-done(%st1)
  %d_s = s32[] async-done(%as_s)
  %d_p = f32[4] async-done(%as_p)
  %ni = s32[] add(%i, %i)
  %nrot = f32[] add(%ds, %ds)
  %nv = s32[] add(%d_s, %i)
  %ne = ((), (), s32[]) async-start(), calls=%fn_e
  %ncp = (f32[], f32[]) collective-permute-start(%nrot), source_target_pairs={{0,1}}
  %nas_s = ((s32[]), s32[], s32[]) async-start(%nv), calls=%fn_s
  %np = (s32[], f32[4]) tuple(%ni, %d_p)
  %nas_p = (((s32[], f32[4])), f32[4], s32[]) async-start(%np), calls=%fn_p
  %neb = b(f32[4]) custom-call(%eb), custom_call_target="u", output_to_operand_aliasing={{}: (0, {})}
  ROOT %out = (s32[], ((), (), s32[]), (f32[], f32[]), (f32[], f32[]), s32[], ((s32[]), s32[], s32[]), (((s32[], f32[4])), f32[4], s32[]), b(f32[4]))
      tuple(%ni, %ne, %st1, %ncp, %sib, %nas_s, %nas_p, %neb)
}
ENTRY %main (a: f32[], x: s32[], vb: f32[4]) -> ((), f32[], s32[], s32[], f32[4], f32[4], f32[], s32[], s32[]) {
  %a = f32[] parameter(0)
  %x = s32[] parameter(1)
  %vb = f32[4] parameter(2)
  %c0 = s32[] constant(0)
  %ep = ((), (), s32[]) async-start(), calls=%fn_e
  %v0 = f32[] add(%a, %a)
  %v1 = f32[] negate(%a)
  %dummy = (f32[], f32[]) tuple(%v0, %v0)
  %pro_rot = (f32[], f32[]) collective-permute-start(%v1), source_target_pairs={{0,1}}
  %xs = s32[] add(%x, %x)
  %pro_s = ((s32[]), s32[], s32[]) async-start(%xs), calls=%fn_s
  %pro_args = (s32[]) get-tuple-element(%pro_s), index=0
  %side_in = s32[] get-tuple-element(%pro_args), index=0
  %p0 = s32[] add(%x, %c0)
  %pair = (s32[], f32[4]) tuple(%p0, %vb)
  %pro_p = (((s32[], f32[4])), f32[4], s32[]) async-start(%pair), calls=%fn_p
  %pin = b(f32[4]) custom-call(%vb), custom_call_target="Pin", output_to_operand_aliasing={{}: (0, {})}
  %init = (s32[], ((), (), s32[]), (f32[], f32[]), (f32[], f32[]), s32[], ((s32[]), s32[], s32[]), (((s32[], f32[4])), f32[4], s32[]), b(f32[4]))
      tuple(%c0, %ep, %dummy, %pro_rot, %side_in, %pro_s, %pro_p, %pin)
  %w = (s32[], ((), (), s32[]), (f32[], f32[]), (f32[], f32[]), s32[], ((s32[]), s32[], s32[]), (((s32[], f32[4])), f32[4], s32[]), b(f32[4]))
      while(%init), condition=%C, body=%B, frontend_attributes={xla_disable_while_loop_copies="true"}
  %oe = ((), (), s32[]) get-tuple-element(%w), index=1
  %or = (f32[], f32[]) get-tuple-element(%w), index=2
  %osib = s32[] get-tuple-element(%w), index=4
  %os = ((s32[]), s32[], s32[]) get-tuple-element(%w), index=5
  %op = (((s32[], f32[4])), f32[4], s32[]) get-tuple-element(%w), index=6
  %oeb = b(f32[4]) get-tuple-element(%w), index=7
  %de = () async-done(%oe)
  %dr = f32[] collective-permute-done(%or)
  %ds = s32[] async-done(%os)
  %dp = f32[4] async-done(%op)
  %unpin = f32[4] custom-call(%oeb), custom_call_target="Unpin", output_to_operand_aliasing={{}: (0, {})}
  ROOT %res = ((), f32[], s32[], s32[], f32[4], f32[4], f32[], s32[], s32[])
      tuple(%de, %dr, %osib, %ds, %dp, %unpin, %v0, %p0, %c0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_OK(copy_insertion.Run(module.get()).status());
  ASSERT_OK(verifier().Run(module.get()).status());
  ASSERT_OK_AND_ASSIGN(auto aa,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  auto buf = [&](absl::string_view n, ShapeIndex i = {}) {
    return aa->GetUniqueBufferAt(FindInstruction(module.get(), n), i).id();
  };
  EXPECT_EQ(FindInstruction(module.get(), "ep")->user_count(), 1);
  EXPECT_NE(buf("v0"), buf("nrot"));
  EXPECT_NE(buf("w", {4}), buf("nv"));
  EXPECT_NE(buf("p0"), buf("ni"));
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("B")), 0);
}

TEST_F(WhileCopyInsertionTest,
       DisableWhileLoopCopiesAllReduceDoneAndMixedAsyncInit) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule AllReduceDoneAndMixedAsyncInit
%add_f32 (x: f32[], y: f32[]) -> f32[] { %x = f32[] parameter(0) %y = f32[] parameter(1) ROOT %s = f32[] add(%x, %y) }
%fn_e (x: s32[]) -> () { %x = s32[] parameter(0) ROOT %out = () tuple() }
%CAr (s: (f32[4], f32[4], f32[4])) -> pred[] { %s = (f32[4], f32[4], f32[4]) parameter(0) ROOT %c = pred[] constant(true) }
%BAr (s: (f32[4], f32[4], f32[4])) -> (f32[4], f32[4], f32[4]) {
  %s = (f32[4], f32[4], f32[4]) parameter(0)
  %a = f32[4] get-tuple-element(%s), index=0
  %b = f32[4] get-tuple-element(%s), index=1
  %l = f32[4] get-tuple-element(%s), index=2
  %na = f32[4] add(%a, %b)
  %nb = f32[4] subtract(%a, %b)
  %d = f32[4] all-reduce-done(%l)
  %n = f32[4] negate(%d)
  %nl = f32[4] all-reduce-start(%n), to_apply=%add_f32
  ROOT %out = (f32[4], f32[4], f32[4]) tuple(%na, %nb, %nl)
}
%CM0 (s: (((s32[]), (), s32[]))) -> pred[] { %s = (((s32[]), (), s32[])) parameter(0) ROOT %c = pred[] constant(false) }
%BM0 (s: (((s32[]), (), s32[]))) -> (((s32[]), (), s32[])) {
  %s = (((s32[]), (), s32[])) parameter(0)
  %k = s32[] constant(1)
  %nv0 = s32[] add(%k, %k)
  %nas = ((s32[]), (), s32[]) async-start(%nv0), calls=%fn_e
  ROOT %out = (((s32[]), (), s32[])) tuple(%nas)
}
%CM1 (s: (((s32[]), (), s32[]))) -> pred[] { %s = (((s32[]), (), s32[])) parameter(0) ROOT %c = pred[] constant(true) }
%BM1 (s: (((s32[]), (), s32[]))) -> (((s32[]), (), s32[])) {
  %s = (((s32[]), (), s32[])) parameter(0)
  %t = ((s32[]), (), s32[]) get-tuple-element(%s), index=0
  %d = () async-done(%t)
  %k = s32[] constant(2)
  %nv1 = s32[] add(%k, %k)
  %nas = ((s32[]), (), s32[]) async-start(%nv1), calls=%fn_e
  ROOT %out = (((s32[]), (), s32[])) tuple(%nas)
}
ENTRY %main (va: f32[4], vb: f32[4], p: s32[]) -> (f32[4], f32[4], f32[4], ()) {
  %va = f32[4] parameter(0)
  %vb = f32[4] parameter(1)
  %p = s32[] parameter(2)
  %ar0 = f32[4] all-reduce-start(%va), to_apply=%add_f32
  %ard0 = f32[4] all-reduce-done(%ar0)
  %ar1 = f32[4] all-reduce-start(%vb), to_apply=%add_f32
  %ard1 = f32[4] all-reduce-done(%ar1)
  %live = f32[4] all-reduce-start(%vb), to_apply=%add_f32
  %ai = (f32[4], f32[4], f32[4]) tuple(%ard0, %ard1, %live)
  %w_ar = (f32[4], f32[4], f32[4]) while(%ai), condition=%CAr, body=%BAr, frontend_attributes={xla_disable_while_loop_copies="true"}
  %oa = f32[4] get-tuple-element(%w_ar), index=0
  %ol = f32[4] get-tuple-element(%w_ar), index=2
  %dl = f32[4] all-reduce-done(%ol)
  %c0 = s32[] constant(0)
  %t0 = (s32[]) tuple(%p)
  %emp = () tuple()
  %dum = ((s32[]), (), s32[]) tuple(%t0, %emp, %c0)
  %mi = (((s32[]), (), s32[])) tuple(%dum)
  %w0 = (((s32[]), (), s32[])) while(%mi), condition=%CM0, body=%BM0, frontend_attributes={xla_disable_while_loop_copies="true"}
  %w1 = (((s32[]), (), s32[])) while(%w0), condition=%CM1, body=%BM1, frontend_attributes={xla_disable_while_loop_copies="true"}
  %mt = ((s32[]), (), s32[]) get-tuple-element(%w1), index=0
  %dm = () async-done(%mt)
  ROOT %res = (f32[4], f32[4], f32[4], ()) tuple(%oa, %ard0, %dl, %dm)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_OK(copy_insertion.Run(module.get()).status());
  ASSERT_OK(verifier().Run(module.get()).status());
  ASSERT_OK_AND_ASSIGN(auto aa,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  auto buf = [&](const HloInstruction* inst, ShapeIndex i = {}) {
    return aa->GetUniqueBufferAt(inst, i).id();
  };
  // Completed all-reduce-done is not async-pipelined: retains init/body copies.
  EXPECT_NE(buf(FindInstruction(module.get(), "ard0")),
            buf(FindInstruction(module.get(), "w_ar"), {0}));
  EXPECT_GT(CountCopies(*module->GetComputationWithName("BAr")), 0);
  // Mixed async/non-async init leaves neither input nor sync context copied.
  const HloInstruction* w0 = FindInstruction(module.get(), "w0");
  const HloInstruction* w1 = FindInstruction(module.get(), "w1");
  EXPECT_EQ(buf(w1->operand(0), {0, 0, 0}), buf(w0, {0, 0, 0}));
  EXPECT_EQ(buf(w1->operand(0), {0, 2}), buf(w0, {0, 2}));
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("BM1")), 0);
}

TEST_F(WhileCopyInsertionTest,
       DisableWhileLoopCopiesDoesNotCopyColoringHintAsyncOperandSibling) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule ColoringHintAsyncOperandSibling
%ds (b: f32[8,8], r: s32[], c: s32[]) -> f32[4,4] {
  %b = f32[8,8] parameter(0)
  %r = s32[] parameter(1)
  %c = s32[] parameter(2)
  ROOT %out = f32[4,4] dynamic-slice(%b, %r, %c), dynamic_slice_sizes={4,4}
}
%Body (s: (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4])) ->
      (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4]) {
  %s = (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4]) parameter(0)
  %i = s32[] get-tuple-element(%s), index=0
  %buf = f32[8,8] get-tuple-element(%s), index=1
  %tok0 = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) get-tuple-element(%s), index=2
  %tok1 = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) get-tuple-element(%s), index=3
  %acc = f32[4,4] get-tuple-element(%s), index=4
  %slice0 = f32[4,4] async-done(%tok0)
  %slice1 = f32[4,4] async-done(%tok1)
  %sum_slice = f32[4,4] add(%slice0, %slice1)
  %next_acc = f32[4,4] add(%acc, %sum_slice)
  %one = s32[] constant(1)
  %zero = s32[] constant(0)
  %next_i = s32[] add(%i, %one)
  %hint0 = f32[8,8] custom-call(%buf), custom_call_target="tpu_custom_call",
      frontend_attributes={xla_coloring_hint="true"}
  %hint1 = f32[8,8] custom-call(%buf), custom_call_target="tpu_custom_call",
      frontend_attributes={xla_coloring_hint="true"}
  %next_tok0 = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) async-start(%hint0, %next_i, %zero), calls=%ds
  %next_tok1 = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) async-start(%hint1, %next_i, %zero), calls=%ds
  ROOT %out = (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4])
      tuple(%next_i, %buf, %next_tok0, %next_tok1, %next_acc)
}
%Cond (s: (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4])) -> pred[] {
  %s = (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4]) parameter(0)
  %i = s32[] get-tuple-element(%s), index=0
  %lim = s32[] constant(4)
  ROOT %cmp = pred[] compare(%i, %lim), direction=LT
}
ENTRY %main (entry_buf: f32[8,8], acc0: f32[4,4]) -> (f32[8,8], f32[4,4], s32[]) {
  %entry_buf = f32[8,8] parameter(0)
  %src = f32[8,8] add(%entry_buf, %entry_buf)
  %acc0 = f32[4,4] parameter(1)
  %c0 = s32[] constant(0)
  %init_hint = f32[8,8] custom-call(%src), custom_call_target="tpu_custom_call",
      frontend_attributes={xla_coloring_hint="true"}
  %prologue0 = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) async-start(%src, %c0, %c0), calls=%ds
  %prologue1 = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) async-start(%init_hint, %c0, %c0), calls=%ds
  %init = (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4])
      tuple(%c0, %src, %prologue0, %prologue1, %acc0)
  %w = (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4])
      while(%init), condition=%Cond, body=%Body,
      frontend_attributes={xla_disable_while_loop_copies="true"}
  %out_buf = f32[8,8] get-tuple-element(%w), index=1
  %out_tok0 = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) get-tuple-element(%w), index=2
  %out_tok1 = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) get-tuple-element(%w), index=3
  %last_slice0 = f32[4,4] async-done(%out_tok0)
  %last_slice1 = f32[4,4] async-done(%out_tok1)
  %last_sum = f32[4,4] add(%last_slice0, %last_slice1)
  %out_acc = f32[4,4] get-tuple-element(%w), index=4
  %sum = f32[4,4] add(%out_acc, %last_sum)
  ROOT %res = (f32[8,8], f32[4,4], s32[]) tuple(%out_buf, %sum, %c0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_OK(copy_insertion.Run(module.get()).status());
  ASSERT_OK(verifier().Run(module.get()).status());
  ASSERT_OK_AND_ASSIGN(auto aa,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  auto buf_id = [&](absl::string_view name, ShapeIndex idx = {}) {
    const HloInstruction* inst = FindInstruction(module.get(), name);
    CHECK_NE(inst, nullptr) << "Instruction not found: " << name;
    return aa->GetUniqueBufferAt(inst, idx).id();
  };
  const HloInstruction* src = FindInstruction(module.get(), "src");
  ASSERT_NE(src, nullptr);
  // Loop invariant non scalar tensor %src wrapped by read only coloring hints
  // must not be copied at init.
  EXPECT_EQ(buf_id("src"), buf_id("w", {1}));
  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kCopy) {
      EXPECT_FALSE(ShapeUtil::Equal(instr->shape(), src->shape()))
          << "Unexpected full tensor copy of %src: " << instr->ToString();
    }
  }
  // Modified scalar %c0 still stays isolated from the loop counter slot.
  EXPECT_NE(buf_id("c0"), buf_id("w", {0}));
}

TEST_F(WhileCopyInsertionTest,
       DisableWhileLoopCopiesIsolatesModifiedNonScalarAsyncOperandSibling) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule ModifiedNonScalarAsyncOperandSibling
%ds (b: f32[8,8], r: s32[], c: s32[]) -> f32[4,4] {
  %b = f32[8,8] parameter(0)
  %r = s32[] parameter(1)
  %c = s32[] parameter(2)
  ROOT %out = f32[4,4] dynamic-slice(%b, %r, %c), dynamic_slice_sizes={4,4}
}
%Body (s: (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4])) ->
      (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4]) {
  %s = (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4]) parameter(0)
  %i = s32[] get-tuple-element(%s), index=0
  %buf = f32[8,8] get-tuple-element(%s), index=1
  %tok = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) get-tuple-element(%s), index=2
  %acc = f32[4,4] get-tuple-element(%s), index=3
  %slice = f32[4,4] async-done(%tok)
  %next_acc = f32[4,4] add(%acc, %slice)
  %one = s32[] constant(1)
  %zero = s32[] constant(0)
  %next_i = s32[] add(%i, %one)
  %modified_buf = f32[8,8] add(%buf, %buf)
  %next_tok = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) async-start(%modified_buf, %next_i, %zero), calls=%ds
  ROOT %out = (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4])
      tuple(%next_i, %buf, %next_tok, %next_acc)
}
%Cond (s: (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4])) -> pred[] {
  %s = (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4]) parameter(0)
  %i = s32[] get-tuple-element(%s), index=0
  %lim = s32[] constant(4)
  ROOT %cmp = pred[] compare(%i, %lim), direction=LT
}
ENTRY %main (entry_buf: f32[8,8], acc0: f32[4,4]) -> (f32[8,8], f32[4,4], s32[]) {
  %entry_buf = f32[8,8] parameter(0)
  %src = f32[8,8] add(%entry_buf, %entry_buf)
  %acc0 = f32[4,4] parameter(1)
  %c0 = s32[] constant(0)
  %prologue = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) async-start(%src, %c0, %c0), calls=%ds
  %init = (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4])
      tuple(%c0, %src, %prologue, %acc0)
  %w = (s32[], f32[8,8], ((f32[8,8], s32[], s32[]), f32[4,4], s32[]), f32[4,4])
      while(%init), condition=%Cond, body=%Body,
      frontend_attributes={xla_disable_while_loop_copies="true"}
  %out_buf = f32[8,8] get-tuple-element(%w), index=1
  %out_tok = ((f32[8,8], s32[], s32[]), f32[4,4], s32[]) get-tuple-element(%w), index=2
  %last_slice = f32[4,4] async-done(%out_tok)
  %out_acc = f32[4,4] get-tuple-element(%w), index=3
  %sum = f32[4,4] add(%out_acc, %last_slice)
  ROOT %res = (f32[8,8], f32[4,4], s32[]) tuple(%out_buf, %sum, %c0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_OK(copy_insertion.Run(module.get()).status());
  ASSERT_OK(verifier().Run(module.get()).status());
  ASSERT_OK_AND_ASSIGN(auto aa,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  auto buf_id = [&](absl::string_view name, ShapeIndex idx = {}) {
    const HloInstruction* inst = FindInstruction(module.get(), name);
    CHECK_NE(inst, nullptr) << "Instruction not found: " << name;
    return aa->GetUniqueBufferAt(inst, idx).id();
  };
  // %w{1} is loop invariant %src, while %modified_buf is computed in %Body and
  // carried in %w{2,0,0}; they must not share the same HloBuffer.
  EXPECT_NE(buf_id("w", {1}), buf_id("modified_buf"));
}

// Tests Copy Insertion when a while feeds another while
//                         PARAMETER
//                        |        |
//                        GTE(0)   GTE(1)
//                        |        |
//                        X = CreateTuple(GTE(0), GTE(1))
//                                 |
//                        WHILE(X) (root)
TEST_F(WhileCopyInsertionTest, WhileFeedingWhileThruParameterWithCopies) {
  const std::string& hlo_string = R"(
HloModule DependentTupleElements

%Body {
  %loop_state.1 = (s32[], f32[8]) parameter(0)
  %get-tuple-element.1 = s32[] get-tuple-element(%loop_state.1), index=0
  %constant.1 = s32[] constant(1)
  %add = s32[] add(%get-tuple-element.1, %constant.1)
  %get-tuple-element.2 = f32[8] get-tuple-element(%loop_state.1), index=1
  %convert = f32[] convert(%get-tuple-element.1)
  %broadcast = f32[8] broadcast(%convert), dimensions={}
  %add.1 = f32[8] add(%get-tuple-element.2, %broadcast)
  ROOT %tuple = (s32[], f32[8]) tuple(%add, %add.1)
}

%Condition {
  %loop_state = (s32[], f32[8]) parameter(0)
  %get-tuple-element = s32[] get-tuple-element(%loop_state), index=0
  %constant = s32[] constant(10)
  ROOT %compare = pred[] compare(%get-tuple-element, %constant), direction=LT
}

ENTRY %While {
  %constant.2 = s32[] constant(0)
  %constant.3 = f32[8] constant({0, 0, 0, 0, 0, 0, 0, 0})
  %tuple.1 = (s32[], f32[8]) tuple(%constant.2, %constant.3)
  ROOT %while.1 = (s32[], f32[8]) while(%tuple.1),
                  condition=%Condition, body=%Body
}
)";
  auto module_ = ParseAndReturnVerifiedModule(hlo_string).value();
  auto while_hlo = module_->entry_computation()->root_instruction();
  // module_ and while_hlo are the pre-existing module and hlo, the below
  // code generates a clone of the existing while and replaces that while
  // with itself. The body of the new while calls the previous while
  HloComputation* outer_while_condition =
      module_->AddEmbeddedComputation(while_hlo->while_condition()->Clone());
  HloComputation* outer_while_body =
      module_->AddEmbeddedComputation(while_hlo->while_body()->Clone());
  HloInstruction* outer_while =
      while_hlo->parent()->AddInstruction(HloInstruction::CreateWhile(
          while_hlo->shape(), outer_while_condition, outer_while_body,
          while_hlo->mutable_operand(0)));
  HloInstruction* outer_param = outer_while_body->parameter_instruction(0);
  std::vector<HloInstruction*> materialized_gtes;
  for (int i = 0; i < outer_param->shape().tuple_shapes().size(); ++i) {
    materialized_gtes.push_back(
        outer_while_body->AddInstruction(HloInstruction::CreateGetTupleElement(
            outer_param->shape().tuple_shapes(i), outer_param, i)));
  }
  HloInstruction* dual_init = outer_while_body->AddInstruction(
      HloInstruction::CreateTuple(materialized_gtes));
  HloInstruction* dual_while =
      outer_while_body->AddInstruction(HloInstruction::CreateWhile(
          while_hlo->shape(), while_hlo->while_condition(),
          while_hlo->while_body(), dual_init));
  CHECK_OK(outer_while_body->ReplaceInstruction(
      outer_while_body->root_instruction(), dual_while));
  CHECK_OK(while_hlo->parent()->ReplaceInstruction(while_hlo, outer_while));
  InsertCopies(module_.get());
}

// Tests Copy Insertion when a while feeds another while
//                         PARAMETER
//                        |        |
//                         \      /
//                           WHILE(PARAMETER) (root)
TEST_F(WhileCopyInsertionTest, WhileFeedingWhileThruParameterNoCopies) {
  const std::string& hlo_string = R"(
HloModule DependentTupleElements

%Body {
  %loop_state.1 = (s32[], f32[8]) parameter(0)
  %get-tuple-element.1 = s32[] get-tuple-element(%loop_state.1), index=0
  %constant.1 = s32[] constant(1)
  %add = s32[] add(%get-tuple-element.1, %constant.1)
  %get-tuple-element.2 = f32[8] get-tuple-element(%loop_state.1), index=1
  %convert = f32[] convert(%get-tuple-element.1)
  %broadcast = f32[8] broadcast(%convert), dimensions={}
  %add.1 = f32[8] add(%get-tuple-element.2, %broadcast)
  ROOT %tuple = (s32[], f32[8]) tuple(%add, %add.1)
}

%Condition {
  %loop_state = (s32[], f32[8]) parameter(0)
  %get-tuple-element = s32[] get-tuple-element(%loop_state), index=0
  %constant = s32[] constant(10)
  ROOT %compare = pred[] compare(%get-tuple-element, %constant), direction=LT
}

ENTRY %While {
  %constant.2 = s32[] constant(0)
  %constant.3 = f32[8] constant({0, 0, 0, 0, 0, 0, 0, 0})
  %tuple.1 = (s32[], f32[8]) tuple(%constant.2, %constant.3)
  ROOT %while.1 = (s32[], f32[8]) while(%tuple.1),
      condition=%Condition, body=%Body
}
)";
  auto module_ = ParseAndReturnVerifiedModule(hlo_string).value();
  auto while_hlo = module_->entry_computation()->root_instruction();
  // module_ and while_hlo are the pre-existing module and hlo, the below
  // code generates a clone of the existing while and replaces that while
  // with itself. The body of the new while calls the previous while
  HloComputation* outer_while_condition =
      module_->AddEmbeddedComputation(while_hlo->while_condition()->Clone());
  HloComputation* outer_while_body =
      module_->AddEmbeddedComputation(while_hlo->while_body()->Clone());
  HloInstruction* outer_while =
      while_hlo->parent()->AddInstruction(HloInstruction::CreateWhile(
          while_hlo->shape(), outer_while_condition, outer_while_body,
          while_hlo->mutable_operand(0)));
  HloInstruction* outer_param = outer_while_body->parameter_instruction(0);
  HloInstruction* dual_while =
      outer_while_body->AddInstruction(HloInstruction::CreateWhile(
          while_hlo->shape(), while_hlo->while_condition(),
          while_hlo->while_body(), outer_param));
  CHECK_OK(outer_while_body->ReplaceInstruction(
      outer_while_body->root_instruction(), dual_while));
  CHECK_OK(while_hlo->parent()->ReplaceInstruction(while_hlo, outer_while));
  InsertCopies(module_.get());
}

// Tests Copy Insertion when a while feeds another while
//                         PARAMETER
//                        |        |
//                         \      /
//                           WHILE(PARAMETER) (root)
TEST_F(WhileCopyInsertionTest, WhileFeedingWhileThruParameterBig) {
  const std::string& hlo_string = R"(
HloModule DependentTupleElements

%Body {
  %loop_state.1 = (
    s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8],
    s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8]
  ) parameter(0)
  %get-tuple-element.1 = s32[] get-tuple-element(%loop_state.1), index=0
  %constant.1 = s32[] constant(1)
  %add = s32[] add(%get-tuple-element.1, %constant.1)
  %get-tuple-element.2 = f32[8] get-tuple-element(%loop_state.1), index=1
  %convert = f32[] convert(%get-tuple-element.1)
  %broadcast = f32[8] broadcast(%convert), dimensions={}
  %add.1 = f32[8] add(%get-tuple-element.2, %broadcast)
  ROOT %tuple = (
    s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8],
    s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8]
  ) tuple(
    %add, %add.1, %add, %add.1, %add, %add.1, %add, %add.1, %add, %add.1,
    %add, %add.1, %add, %add.1, %add, %add.1, %add, %add.1, %add, %add.1
  )
}

%Condition {
  %loop_state = (
    s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8],
    s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8]
  ) parameter(0)
  %get-tuple-element = s32[] get-tuple-element(%loop_state), index=0
  %constant = s32[] constant(10)
  ROOT %compare = pred[] compare(%get-tuple-element, %constant), direction=LT
}

ENTRY %While {
  %constant.2 = s32[] constant(0)
  %constant.3 = f32[8] constant({0, 0, 0, 0, 0, 0, 0, 0})
  %tuple.1 = (
    s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8],
    s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8]
  ) tuple(
    %constant.2, %constant.3, %constant.2, %constant.3, %constant.2,
    %constant.3, %constant.2, %constant.3, %constant.2, %constant.3,
    %constant.2, %constant.3, %constant.2, %constant.3, %constant.2,
    %constant.3, %constant.2, %constant.3, %constant.2, %constant.3
  )
  ROOT %while.1 = (
    s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8],
    s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8], s32[], f32[8]
  ) while(%tuple.1), condition=%Condition, body=%Body
}
)";

  auto module_ = ParseAndReturnVerifiedModule(hlo_string).value();
  auto while_hlo = module_->entry_computation()->root_instruction();
  // module_ and while_hlo are the pre-existing module and hlo, the below
  // code generates a clone of the existing while and replaces that while
  // with itself. The body of the new while calls the previous while
  HloComputation* outer_while_condition =
      module_->AddEmbeddedComputation(while_hlo->while_condition()->Clone());
  HloComputation* outer_while_body =
      module_->AddEmbeddedComputation(while_hlo->while_body()->Clone());
  HloInstruction* outer_while =
      while_hlo->parent()->AddInstruction(HloInstruction::CreateWhile(
          while_hlo->shape(), outer_while_condition, outer_while_body,
          while_hlo->mutable_operand(0)));
  HloInstruction* outer_param = outer_while_body->parameter_instruction(0);
  std::vector<HloInstruction*> materialized_gtes;
  for (int i = 0; i < outer_param->shape().tuple_shapes().size(); ++i) {
    materialized_gtes.push_back(
        outer_while_body->AddInstruction(HloInstruction::CreateGetTupleElement(
            outer_param->shape().tuple_shapes(i), outer_param, i)));
  }
  HloInstruction* dual_init = outer_while_body->AddInstruction(
      HloInstruction::CreateTuple(materialized_gtes));
  HloInstruction* dual_while =
      outer_while_body->AddInstruction(HloInstruction::CreateWhile(
          while_hlo->shape(), while_hlo->while_condition(),
          while_hlo->while_body(), dual_init));
  CHECK_OK(outer_while_body->ReplaceInstruction(
      outer_while_body->root_instruction(), dual_while));
  CHECK_OK(while_hlo->parent()->ReplaceInstruction(while_hlo, outer_while));
  InsertCopies(module_.get());
}

// Tests while body computation with dependent tuple elements:
//
//   While.Body({in0, in1})
//     out0 = Add(in0, 1)
//     out1 = Add(BCast(in0), in1)
//     Tuple(out0, out1)
//
// CopyInsertion pass should convert the root instruction to:
//
//     Tuple(Copy(out0), out1)
//
TEST_F(WhileCopyInsertionTest, DependentTupleElements) {
  auto condition = module_->AddEmbeddedComputation(
      BuildConditionComputation(loop_state_shape_));
  auto body = module_->AddEmbeddedComputation(BuildDependentBodyComputation());
  auto while_hlo = BuildWhileInstruction(condition, body);

  InsertCopies(module_.get());

  EXPECT_EQ(CountCopies(*body), 0);
  EXPECT_EQ(CountControlEdges(*body), 1);

  EXPECT_THAT(
      body->root_instruction(),
      op::Tuple(op::Add(), op::Add(op::GetTupleElement(), op::Broadcast())));

  HloInstruction* add = body->root_instruction()->mutable_operand(0);
  HloInstruction* bcast =
      body->root_instruction()->mutable_operand(1)->mutable_operand(1);
  ASSERT_EQ(add->opcode(), HloOpcode::kAdd);
  ASSERT_EQ(bcast->opcode(), HloOpcode::kBroadcast);

  EXPECT_THAT(
      while_hlo->while_body()->root_instruction(),
      op::Tuple(op::Add(op::GetTupleElement(), op::Constant()),
                op::Add(op::GetTupleElement(),
                        op::Broadcast(op::Convert(op::GetTupleElement())))));
  EXPECT_THAT(add->control_predecessors(),
              ::testing::ElementsAre(bcast->operand(0)));

  // Both init indices need copies as they are constants.
  EXPECT_THAT(while_hlo->operand(0),
              op::Tuple(op::Copy(op::Constant()), op::Copy(op::Constant())));
}

// Tests while body computation with read-only tuple element 0:
//
//                         PARAMETER
//                         /       \
//                      GTE(0)     GTE(1)
//                        |  \      |
//                        |   BCAST |
//                        |      \  |
//                        |       ADD
//                        |        |
//                         \      /
//                           TUPLE (root)
//
// CopyInsertion pass should not generate any copies for the while body.
TEST_F(WhileCopyInsertionTest, DependentTupleElements_OneReadOnly) {
  auto condition = module_->AddEmbeddedComputation(
      BuildConditionComputation(loop_state_shape_));
  auto body = module_->AddEmbeddedComputation(
      BuildDependentBodyOneReadOnlyComputation());
  BuildWhileInstruction(condition, body);

  InsertCopies(module_.get());

  // No copies or control edges should be inserted. The body is legal as is.
  EXPECT_EQ(CountCopies(*body), 0);
  EXPECT_EQ(CountControlEdges(*body), 0);
}

// Same as above, but with two while loops, sharing entry parameters.
TEST_F(WhileCopyInsertionTest,
       DependentTupleElements_OneReadOnly_TwoLoops_EntryParams) {
  auto condition1 = module_->AddEmbeddedComputation(
      BuildConditionComputation(loop_state_shape_));
  auto condition2 = module_->AddEmbeddedComputation(
      BuildConditionComputation(loop_state_shape_));
  auto body1 = module_->AddEmbeddedComputation(
      BuildDependentBodyOneReadOnlyComputation());
  auto body2 = module_->AddEmbeddedComputation(
      BuildDependentBodyOneReadOnlyComputation());

  auto builder = HloComputation::Builder(TestName() + ".While");
  auto iter_param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, induction_variable_shape_, "iter"));
  auto data_param = builder.AddInstruction(
      HloInstruction::CreateParameter(1, data_shape_, "data"));
  auto loop_init = builder.AddInstruction(
      HloInstruction::CreateTuple({iter_param, data_param}));

  auto while_hlo1 = builder.AddInstruction(HloInstruction::CreateWhile(
      loop_state_shape_, condition1, body1, loop_init));
  auto while_hlo2 = builder.AddInstruction(HloInstruction::CreateWhile(
      loop_state_shape_, condition2, body2, loop_init));

  // Add a couple elements from each of the while so both whiles are live.
  auto gte1 = builder.AddInstruction(HloInstruction::CreateGetTupleElement(
      ShapeUtil::GetSubshape(while_hlo1->shape(), {0}), while_hlo1, 0));
  auto gte2 = builder.AddInstruction(HloInstruction::CreateGetTupleElement(
      ShapeUtil::GetSubshape(while_hlo2->shape(), {0}), while_hlo2, 0));
  builder.AddInstruction(
      HloInstruction::CreateBinary(gte1->shape(), HloOpcode::kAdd, gte1, gte2));

  auto entry = module_->AddEntryComputation(builder.Build());

  InsertCopies(module_.get());

  // Neither body should have any copies or control edges in them.
  EXPECT_EQ(CountCopies(*body1), 0);
  EXPECT_EQ(CountCopies(*body2), 0);
  EXPECT_EQ(CountControlEdges(*body1), 0);
  EXPECT_EQ(CountControlEdges(*body2), 0);

  // Only two copies should be necessary. Each of the whiles should have
  // a copy of tuple element 1 (init value is a parameter, and the element is
  // not non-read-only) so each of the while bodies gets its own buffer to write
  // element 1 into.
  EXPECT_EQ(CountCopies(*entry), 2);

  EXPECT_EQ(while_hlo1->operand(0)->operand(1)->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(while_hlo2->operand(0)->operand(1)->opcode(), HloOpcode::kCopy);

  // The two copies of element 1 should be different.
  EXPECT_NE(while_hlo1->operand(0)->operand(1),
            while_hlo2->operand(0)->operand(1));
}

// Same as above, but with two while loops, sharing non-parameters.
TEST_F(WhileCopyInsertionTest,
       DependentTupleElements_OneReadOnly_TwoLoops_NonParams) {
  auto condition1 = module_->AddEmbeddedComputation(
      BuildConditionComputation(loop_state_shape_));
  auto condition2 = module_->AddEmbeddedComputation(
      BuildConditionComputation(loop_state_shape_));
  auto body1 = module_->AddEmbeddedComputation(
      BuildDependentBodyOneReadOnlyComputation());
  auto body2 = module_->AddEmbeddedComputation(
      BuildDependentBodyOneReadOnlyComputation());

  auto builder = HloComputation::Builder(TestName() + ".While");
  auto iter_param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, induction_variable_shape_, "iter"));
  auto data_param = builder.AddInstruction(
      HloInstruction::CreateParameter(1, data_shape_, "data"));
  // Add dummy ops to ensure loop_init elements aren't entry parameters.
  Shape f32_scalar_shape = ShapeUtil::MakeShape(F32, {});
  auto convert = builder.AddInstruction(
      HloInstruction::CreateConvert(f32_scalar_shape, iter_param));
  auto iter_value = builder.AddInstruction(
      HloInstruction::CreateUnary(convert->shape(), HloOpcode::kExp, convert));
  auto convert2 = builder.AddInstruction(
      HloInstruction::CreateConvert(induction_variable_shape_, iter_value));
  auto data_value = builder.AddInstruction(HloInstruction::CreateUnary(
      data_param->shape(), HloOpcode::kExp, data_param));
  auto loop_init = builder.AddInstruction(
      HloInstruction::CreateTuple({convert2, data_value}));

  auto while_hlo1 = builder.AddInstruction(HloInstruction::CreateWhile(
      loop_state_shape_, condition1, body1, loop_init));
  auto while_hlo2 = builder.AddInstruction(HloInstruction::CreateWhile(
      loop_state_shape_, condition2, body2, loop_init));

  // Add a couple elements from each of the while so both whiles are not dead.
  auto gte1 = builder.AddInstruction(HloInstruction::CreateGetTupleElement(
      ShapeUtil::GetSubshape(while_hlo1->shape(), {0}), while_hlo1, 0));
  auto gte2 = builder.AddInstruction(HloInstruction::CreateGetTupleElement(
      ShapeUtil::GetSubshape(while_hlo2->shape(), {0}), while_hlo2, 0));
  builder.AddInstruction(
      HloInstruction::CreateBinary(gte1->shape(), HloOpcode::kAdd, gte1, gte2));
  auto entry = module_->AddEntryComputation(builder.Build());

  InsertCopies(module_.get());

  // Ideally only one copy should be necessary. One of the whiles should
  // have a copy of tuple element 1 (the non-read-only element) so each of the
  // while bodies gets its own buffer to write element 1 into. However, the
  // analysis isn't perfect and adds an additional copy of element 0.
  EXPECT_EQ(CountCopies(*entry), 2);

  EXPECT_THAT(while_hlo1->operand(0),
              op::Tuple(op::Convert(op::Exp()), op::Copy(op::Exp())));
  EXPECT_THAT(while_hlo2->operand(0),
              op::Tuple(op::Convert(op::Exp()), op::Copy(op::Exp())));
}

// Tests while body computation with nested tuple elements:
//
//                            |
//                    GTE(loop_state, 1)
//                       /          \
// GTE(GTE(loop_state, 1), 0)     GTE(GTE(loop_state, 1), 1)
//           |                              |
//          Add                           Reverse
//           |                              |
//
// CopyInsertion pass will conceptually generate the following, but with the
// actual GTE and Tuple instructions optimized away:
//
//                    Tuple  // old root
//                   /     \
//                  /       \
//                GTE(0)   GTE(1)
//                  |       /  \
//                  |      /    \
//                  |    GTE(0) GTE(1)
//                  |       |    |
//                  |       |   Copy
//                  |       |    |
//                   \      |   /
//                    \    Tuple  // "inner" tuple.
//                     \    /
//                      \  /
//                     Tuple  // new root
//
TEST_F(WhileCopyInsertionTest, NestedTupleElements) {
  auto condition = module_->AddEmbeddedComputation(
      BuildConditionComputation(nested_loop_state_shape_));
  auto body = module_->AddEmbeddedComputation(BuildNestedBodyComputation());
  BuildWhileInstruction(condition, body, true);

  //  HloInstruction* old_root = body->root_instruction();
  InsertCopies(module_.get());

  // The only copy necessary is for the kReverse as it cannot be done
  // in-place (instruction can share buffer with operand). The other elements of
  // the loop state are kAdd instructions which can be done in-place.
  EXPECT_EQ(CountCopies(*body), 1);

  // Each element of the init needs a copy as all are constants.
  EXPECT_EQ(CountCopies(*module_), 4);

  // Either the kReverse itself must be copied or the operand of the kReverse
  // must be copied.
  if (body->root_instruction()->operand(1)->operand(1)->opcode() ==
      HloOpcode::kCopy) {
    EXPECT_THAT(
        body->root_instruction(),
        op::Tuple(op::Add(), op::Tuple(op::Add(), op::Copy(op::Reverse()))));
  } else {
    EXPECT_THAT(
        body->root_instruction(),
        op::Tuple(op::Add(), op::Tuple(op::Add(), op::Reverse(op::Copy()))));
  }
}

// Tests while init instruction which points-to a constant.
//
//     init = Tuple(Constant(S32, {}), Constant(F32, {8}))
//
// CopyInsertion pass should add copies for both constants.
//
TEST_F(WhileCopyInsertionTest, InitPointsToConstant) {
  auto while_hlo = BuildWhileInstruction_InitPointsToConstant();

  InsertCopies(module_.get());
  EXPECT_EQ(CountCopies(*while_hlo->while_body()), 0);
  EXPECT_EQ(CountCopies(*module_), 2);

  EXPECT_THAT(while_hlo->operand(0),
              op::Tuple(op::Copy(op::Constant()), op::Copy(op::Constant())));
}

// Tests while init instruction which points-to a parameter.
//
//     init = Tuple(Constant(S32, {}), Parameter(F32, {8}))
//
// CopyInsertion pass should add copies for both the constant and parameter.
//
TEST_F(WhileCopyInsertionTest, InitPointsToParameter) {
  auto while_hlo = BuildWhileInstruction_InitPointsToParameter();

  InsertCopies(module_.get());
  EXPECT_EQ(CountCopies(*while_hlo->while_body()), 0);
  EXPECT_EQ(CountCopies(*module_), 2);

  EXPECT_THAT(while_hlo->operand(0),
              op::Tuple(op::Copy(op::Constant()), op::Copy(op::Parameter())));
}

// Tests while init instruction which has a non-distinct points-to set.
//
//     init = Tuple(Constant(S32, {}), Tuple({vec_one, vec_one}))
//
// CopyInsertion pass will conceptually generate the following, but with some of
// the actual GTE and Tuple instructions optimized away:
//
//                    Tuple  // old init
//                   /     \
//                  /       \
//                GTE(0)   GTE(1)
//                  |       /  \
//                  |      /    \
//                  |    GTE(0) GTE(1)
//                  |       |    |
//                Copy   Copy   Copy
//                  |       |    |
//                   \      |   /
//                    \    Tuple
//                     \    /
//                      \  /
//                     Tuple  // new init
//
TEST_F(WhileCopyInsertionTest, InitPointsToNonDistinct) {
  auto while_hlo = BuildWhileInstruction_InitPointsToNonDistinct();

  InsertCopies(module_.get());

  // The entry computation requires two copies to resolve the non-distinctness
  // of two init elements and the constant passed in as one of the init
  // elements. Either element can be copied for the distinctness issue.
  EXPECT_EQ(CountCopies(*module_->entry_computation()), 2);
  if (while_hlo->operand(0)->operand(1)->operand(0)->opcode() ==
      HloOpcode::kCopy) {
    EXPECT_THAT(
        while_hlo->operand(0),
        op::Tuple(op::Copy(op::Constant()),
                  op::Tuple(op::Copy(op::Broadcast()), op::Broadcast())));
  } else {
    EXPECT_THAT(
        while_hlo->operand(0),
        op::Tuple(op::Copy(op::Constant()),
                  op::Tuple(op::Broadcast(), op::Copy(op::Broadcast()))));
  }

  // The body requires one copy because the buffer set is not distinct: the
  // result of one of the adds is written into two elements of the output of the
  // loop body. Either element might be copied.
  EXPECT_EQ(CountCopies(*while_hlo->while_body()), 1);
  if (while_hlo->while_body()
          ->root_instruction()
          ->operand(1)
          ->operand(0)
          ->opcode() == HloOpcode::kCopy) {
    EXPECT_THAT(
        while_hlo->while_body()->root_instruction(),
        op::Tuple(op::Add(), op::Tuple(op::Copy(op::Add()), op::Add())));
  } else {
    EXPECT_THAT(
        while_hlo->while_body()->root_instruction(),
        op::Tuple(op::Add(), op::Tuple(op::Add(), op::Copy(op::Add()))));
  }
}

// Tests while init instruction buffer which interferes with while result
// buffer.
//
//     init_data = Broadcast(...)
//     add_unrelated = Add(init_data) // takes a reference to cause interference
//     init = Tuple(Constant(S32, {}), init_data))
//
// CopyInsertion pass should copy both operands.
//
TEST_F(WhileCopyInsertionTest, InitPointsToInterfering) {
  auto while_hlo = BuildWhileInstruction_InitPointsToInterfering();

  InsertCopies(module_.get());
  EXPECT_EQ(CountCopies(*module_), 2);
  EXPECT_EQ(CountCopies(*while_hlo->while_body()), 0);

  EXPECT_THAT(while_hlo->operand(0),
              op::Tuple(op::Copy(op::Constant()), op::Copy(op::Broadcast())));
}

// Tests while init instruction buffer which has a non-distinct points-to set:
//
//     init = Tuple(Parameter(S32, {}), Parameter(F32, {8},
//                  Parameter(F32, {8})))
//
// where the second and third parameters are identical *and* the tuple shared
// by another while instruction.
//
// Verifies that the resulting point-to set is distinct in the resulting Tuple
// (non-identical Copies). In other words, verifies that copy sharing does not
// insert identical copies to the resulting tuple.
TEST_F(WhileCopyInsertionTest, InitPointsToNonDistinctUsedByTwoWhileLoops) {
  // Loop body that outputs tuple comprises two elements dependent on the init
  // tuple.
  const Shape& loop_state_shape = ShapeUtil::MakeTupleShape(
      {induction_variable_shape_, data_shape_, data_shape_});

  auto condition1 = module_->AddEmbeddedComputation(
      BuildConditionComputation(loop_state_shape));
  auto condition2 = module_->AddEmbeddedComputation(
      BuildConditionComputation(loop_state_shape));
  auto body1 =
      module_->AddEmbeddedComputation(BuildDependentBodyComputation2());
  auto body2 =
      module_->AddEmbeddedComputation(BuildDependentBodyComputation2());

  auto builder = HloComputation::Builder(TestName() + ".While");

  auto iter_param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, induction_variable_shape_, "iter"));
  auto data_param = builder.AddInstruction(
      HloInstruction::CreateParameter(1, data_shape_, "data"));

  // Loop init tuple contains two identical parameter buffers.
  auto loop_init = builder.AddInstruction(
      HloInstruction::CreateTuple({iter_param, data_param, data_param}));

  // Two while loops share the same loop init tuple.
  auto while_hlo1 = builder.AddInstruction(HloInstruction::CreateWhile(
      loop_state_shape, condition1, body1, loop_init));
  auto while_hlo2 = builder.AddInstruction(HloInstruction::CreateWhile(
      loop_state_shape, condition2, body2, loop_init));

  // Add add instruction so neither while is dead.
  auto gte1 = builder.AddInstruction(HloInstruction::CreateGetTupleElement(
      ShapeUtil::GetSubshape(while_hlo1->shape(), {0}), while_hlo1, 0));
  auto gte2 = builder.AddInstruction(HloInstruction::CreateGetTupleElement(
      ShapeUtil::GetSubshape(while_hlo1->shape(), {0}), while_hlo2, 0));
  builder.AddInstruction(
      HloInstruction::CreateBinary(gte1->shape(), HloOpcode::kAdd, gte1, gte2));

  module_->AddEntryComputation(builder.Build());

  InsertCopies(module_.get());

  // None of the bodies should have copies or control flow edges.
  EXPECT_EQ(CountCopies(*body1), 0);
  EXPECT_EQ(CountCopies(*body2), 0);

  // The loop bodies pass through elements 1 and 2 in the init tuple, so ideally
  // these should not need to be copied before either while. However, copy
  // insertion is not able to reason about the transparency of elements through
  // while bodies in all circumstances so extra copies are added (b/xxx).
  EXPECT_EQ(CountCopies(*module_->entry_computation()), 2);

  EXPECT_THAT(while_hlo1->operand(0),
              op::Tuple(op::Copy(), op::Parameter(), op::Parameter()));
  EXPECT_THAT(while_hlo2->operand(0),
              op::Tuple(op::Copy(), op::Parameter(), op::Parameter()));
}

TEST_F(CopyInsertionTest, SwizzlingWhile) {
  // Test a while instruction with a body which permutes its tuple parameter
  // elements.
  auto module = CreateNewVerifiedModule();
  const Shape loop_state_shape =
      ShapeUtil::MakeTupleShape({scalar_shape_, scalar_shape_});

  // Body simply interchanges the two tuple elements in the loop state.
  auto body_builder = HloComputation::Builder("body");
  auto body_param = body_builder.AddInstruction(
      HloInstruction::CreateParameter(0, loop_state_shape, "param"));
  auto body_element_0 = body_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, body_param, 0));
  auto body_element_1 = body_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, body_param, 1));
  body_builder.AddInstruction(
      HloInstruction::CreateTuple({body_element_1, body_element_0}));
  HloComputation* body = module->AddEmbeddedComputation(body_builder.Build());

  auto cond_builder = HloComputation::Builder("condition");
  cond_builder.AddInstruction(
      HloInstruction::CreateParameter(0, loop_state_shape, "param"));
  auto cond_constant = cond_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  cond_builder.AddInstruction(HloInstruction::CreateUnary(
      cond_constant->shape(), HloOpcode::kNot, cond_constant));
  HloComputation* condition =
      module->AddEmbeddedComputation(cond_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  auto constant1 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
  auto constant2 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(2.0)));
  auto tuple = builder.AddInstruction(
      HloInstruction::CreateTuple({constant1, constant2}));
  auto xla_while = builder.AddInstruction(
      HloInstruction::CreateWhile(loop_state_shape, condition, body, tuple));
  module->AddEntryComputation(builder.Build());

  InsertCopies(module.get());

  EXPECT_EQ(CountCopies(*module), 5);

  // Swapping two loop state elements in place needs three copies inside the
  // body, with a control edge ordering the temporary save of element 1 before
  // overwriting element 1 with element 0.
  EXPECT_EQ(CountCopies(*body), 3);
  EXPECT_EQ(CountControlEdges(*body), 2);

  EXPECT_THAT(body->root_instruction(),
              op::Tuple(op::Copy(op::Copy()), op::Copy(op::GetTupleElement())));
  EXPECT_THAT(
      body->root_instruction()->operand(1)->control_predecessors(),
      ::testing::ElementsAre(body->root_instruction()->operand(0)->operand(0)));

  EXPECT_EQ(CountCopies(*module->entry_computation()), 2);
  EXPECT_THAT(xla_while->operand(0), op::Tuple(op::Copy(), op::Copy()));
}

TEST_F(CopyInsertionTest, SwizzlingWhileDisabledCopies) {
  auto module = CreateNewVerifiedModule();
  const Shape loop_state_shape =
      ShapeUtil::MakeTupleShape({scalar_shape_, scalar_shape_});

  auto body_builder = HloComputation::Builder("body");
  auto body_param = body_builder.AddInstruction(
      HloInstruction::CreateParameter(0, loop_state_shape, "param"));
  auto body_element_0 = body_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, body_param, 0));
  auto body_element_1 = body_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, body_param, 1));
  body_builder.AddInstruction(
      HloInstruction::CreateTuple({body_element_1, body_element_0}));
  HloComputation* body = module->AddEmbeddedComputation(body_builder.Build());

  auto cond_builder = HloComputation::Builder("condition");
  cond_builder.AddInstruction(
      HloInstruction::CreateParameter(0, loop_state_shape, "param"));
  auto cond_constant = cond_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  cond_builder.AddInstruction(HloInstruction::CreateUnary(
      cond_constant->shape(), HloOpcode::kNot, cond_constant));
  HloComputation* condition =
      module->AddEmbeddedComputation(cond_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  auto constant1 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
  auto constant2 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(2.0)));
  auto tuple = builder.AddInstruction(
      HloInstruction::CreateTuple({constant1, constant2}));
  auto xla_while = builder.AddInstruction(
      HloInstruction::CreateWhile(loop_state_shape, condition, body, tuple));
  xla_while->set_frontend_attribute(frontend::kXlaDisableWhileLoopCopies,
                                    "true");
  module->AddEntryComputation(builder.Build());

  InsertCopies(module.get());

  EXPECT_EQ(CountCopies(*module), 3);
  EXPECT_EQ(CountCopies(*body), 0);
  EXPECT_EQ(CountControlEdges(*body), 0);
  EXPECT_EQ(CountCopies(*module->entry_computation()), 3);
  EXPECT_THAT(xla_while->operand(0), op::Tuple(op::Copy(), op::Copy()));
}

TEST_F(CopyInsertionTest, CrossingParameters) {
  // Test a case where two parameters' dataflow cross with each other while
  // input and output are aliased with same index:
  //
  //  (p0 ,  p1)
  //   | \   /|
  //   |  \ / |
  // alias X  alias
  //   |  / \ |
  //   | /   \|
  //  (p1  ,  p0)
  auto module = CreateNewVerifiedModule();
  const Shape tuple_shape =
      ShapeUtil::MakeTupleShape({scalar_shape_, scalar_shape_});

  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "0"));
  auto gte0 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, param, 0));
  auto gte1 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, param, 1));
  builder.AddInstruction(HloInstruction::CreateTuple({gte1, gte0}));
  module->AddEntryComputation(builder.Build());
  ASSERT_IS_OK(module->input_output_alias_config().SetUpAlias(
      /*output_index=*/{0}, /*param_number=*/0, /*param_index=*/{0}));
  ASSERT_IS_OK(module->input_output_alias_config().SetUpAlias(
      /*output_index=*/{1}, /*param_number=*/0, /*param_index=*/{1}));
  InsertCopies(module.get());

  // Swapping two aliased parameters needs three copies (one temporary save plus
  // the two output writes ordered by a control dependency).
  EXPECT_EQ(CountCopies(*module), 3);
  EXPECT_EQ(CountControlEdges(*module->entry_computation()), 2);
}

TEST_F(CopyInsertionTest, ParametersAliasing) {
  // Test a case where two parameters' dataflow don't interfere with each other
  // while aliased.
  //
  //  (p0 ,  p1)
  //   |      |
  //   |      |
  // alias   alias
  //   |      |
  //   |      |
  //  (p0 ,  p1)
  auto module = CreateNewVerifiedModule();
  const Shape tuple_shape =
      ShapeUtil::MakeTupleShape({scalar_shape_, scalar_shape_});

  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "p0"));
  auto gte0 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, param, 0));
  auto gte1 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, param, 1));
  builder.AddInstruction(HloInstruction::CreateTuple({gte0, gte1}));
  module->AddEntryComputation(builder.Build());
  ASSERT_IS_OK(module->input_output_alias_config().SetUpAlias(
      /*output_index=*/{0}, /*param_number=*/0, /*param_index=*/{0}));
  ASSERT_IS_OK(module->input_output_alias_config().SetUpAlias(
      /*output_index=*/{1}, /*param_number=*/0, /*param_index=*/{1}));
  InsertCopies(module.get());

  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(CopyInsertionTest, ParameterWithNoAliasing) {
  // Test a case where no parameter is aliased with result. In this case, copy
  // should be added
  //
  //  (p0 ,  p1)
  //   |      |
  //   |      |
  //   |      |
  //   |      |
  //   |      |
  //  (p0 ,  p1)
  auto module = CreateNewVerifiedModule();
  const Shape tuple_shape =
      ShapeUtil::MakeTupleShape({scalar_shape_, scalar_shape_});

  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "p0"));
  auto gte0 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, param, 0));
  auto gte1 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, param, 1));
  builder.AddInstruction(HloInstruction::CreateTuple({gte0, gte1}));
  module->AddEntryComputation(builder.Build());
  InsertCopies(module.get());

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Tuple(op::Copy(op::GetTupleElement(param, 0)),
                        op::Copy(op::GetTupleElement(param, 1))));

  EXPECT_EQ(CountCopies(*module), 2);
}

TEST_F(CopyInsertionTest, ParameterWithPartialAliasing) {
  // Test a case where one parameter is aliased with result while another one
  // isn't.
  //
  //  (p0 ,  p1)
  //   |      |
  //   |      |
  // alias    |
  //   |      |
  //   |      |
  //  (p0 ,  p1)
  auto module = CreateNewVerifiedModule();
  const Shape tuple_shape =
      ShapeUtil::MakeTupleShape({scalar_shape_, scalar_shape_});

  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "p0"));
  auto gte0 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, param, 0));
  auto gte1 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, param, 1));
  builder.AddInstruction(HloInstruction::CreateTuple({gte0, gte1}));
  module->AddEntryComputation(builder.Build());
  ASSERT_IS_OK(module->input_output_alias_config().SetUpAlias(
      /*output_index=*/{0}, /*param_number=*/0, /*param_index=*/{0}));
  InsertCopies(module.get());

  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Tuple(op::GetTupleElement(param, 0),
                        op::Copy(op::GetTupleElement(param, 1))));

  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(CopyInsertionTest, ParameterAndParallelOpsWithPartialAliasing) {
  // Test a case where one parameter is aliased with result while another one
  // isn't.
  //
  //   +-- (p0 ,  p1)
  //   |    |      |
  //   |    |      |
  // alias Negate  Negate
  //   |    |      |
  //   |    |      |
  //   +-- (p0 ,  p1)
  auto module = CreateNewVerifiedModule();
  const Shape tuple_shape =
      ShapeUtil::MakeTupleShape({scalar_shape_, scalar_shape_});

  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "p0"));
  auto gte0 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, param, 0));
  auto gte1 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, param, 1));

  auto negate0 = builder.AddInstruction(
      HloInstruction::CreateUnary(scalar_shape_, HloOpcode::kNegate, gte0));

  auto negate1 = builder.AddInstruction(
      HloInstruction::CreateUnary(scalar_shape_, HloOpcode::kNegate, gte1));
  builder.AddInstruction(HloInstruction::CreateTuple({negate0, negate1}));
  module->AddEntryComputation(builder.Build());
  ASSERT_IS_OK(module->input_output_alias_config().SetUpAlias(
      /*output_index=*/{0}, /*param_number=*/0, /*param_index=*/{0}));
  InsertCopies(module.get());

  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(CopyInsertionTest, ParameterAndOpsWithPartialAliasing) {
  // Test a case where one parameter is aliased with result while another one
  // isn't.
  //
  //   +-- (p0 ,  p1)
  //   |    |      |
  //   |    |      |
  // alias Negate  Negate
  //   |    |      |
  //   |    Add----+
  //   |    |      |
  //   +-- (p0 ,  p1)
  auto module = CreateNewVerifiedModule();
  const Shape tuple_shape =
      ShapeUtil::MakeTupleShape({scalar_shape_, scalar_shape_});

  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, tuple_shape, "p0"));
  auto gte0 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, param, 0));
  auto gte1 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, param, 1));

  auto negate0 = builder.AddInstruction(
      HloInstruction::CreateUnary(scalar_shape_, HloOpcode::kNegate, gte0));

  auto negate1 = builder.AddInstruction(
      HloInstruction::CreateUnary(scalar_shape_, HloOpcode::kNegate, gte1));

  auto add = builder.AddInstruction(HloInstruction::CreateBinary(
      scalar_shape_, HloOpcode::kAdd, negate0, negate1));
  builder.AddInstruction(HloInstruction::CreateTuple({add, negate1}));
  module->AddEntryComputation(builder.Build());
  ASSERT_IS_OK(module->input_output_alias_config().SetUpAlias(
      /*output_index=*/{0}, /*param_number=*/0, /*param_index=*/{0}));
  InsertCopies(module.get());

  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(CopyInsertionTest, SwizzlingWhileWithOneOp) {
  // Test a while instruction with a body which permutes its tuple parameter
  // elements and applies one operation to one of the elements. The addition of
  // the operation (instruction) on the element makes the live range of the
  // respective input and output elements different than if the instruction were
  // not there (as in the SwizzlingWhile test above).
  auto module = CreateNewVerifiedModule();
  const Shape loop_state_shape =
      ShapeUtil::MakeTupleShape({scalar_shape_, scalar_shape_});

  // Body interchanges the two tuple elements in the loop state and negates one
  // of them.
  auto body_builder = HloComputation::Builder("body");
  auto body_param = body_builder.AddInstruction(
      HloInstruction::CreateParameter(0, loop_state_shape, "param"));
  auto body_element_0 = body_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, body_param, 0));
  auto body_element_1 = body_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, body_param, 1));
  auto negate = body_builder.AddInstruction(HloInstruction::CreateUnary(
      scalar_shape_, HloOpcode::kNegate, body_element_1));
  body_builder.AddInstruction(
      HloInstruction::CreateTuple({negate, body_element_0}));
  HloComputation* body = module->AddEmbeddedComputation(body_builder.Build());

  auto cond_builder = HloComputation::Builder("condition");
  cond_builder.AddInstruction(
      HloInstruction::CreateParameter(0, loop_state_shape, "param"));
  auto cond_constant = cond_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  cond_builder.AddInstruction(HloInstruction::CreateUnary(
      cond_constant->shape(), HloOpcode::kNot, cond_constant));
  HloComputation* condition =
      module->AddEmbeddedComputation(cond_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  auto constant1 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
  auto constant2 = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(2.0)));
  auto tuple = builder.AddInstruction(
      HloInstruction::CreateTuple({constant1, constant2}));
  auto xla_while = builder.AddInstruction(
      HloInstruction::CreateWhile(loop_state_shape, condition, body, tuple));
  module->AddEntryComputation(builder.Build());

  InsertCopies(module.get());

  EXPECT_EQ(CountCopies(*module), 4);

  // Negating element 1 into a separate buffer frees element 1 to receive the
  // copy of element 0 directly once ordered after the temporary save of element
  // 0 and the negate.
  EXPECT_EQ(CountCopies(*body), 2);
  EXPECT_THAT(body->root_instruction(),
              op::Tuple(op::Copy(op::Negate(op::GetTupleElement())),
                        op::Copy(op::GetTupleElement())));
  EXPECT_THAT(body->root_instruction()->operand(0)->control_predecessors(),
              ::testing::ElementsAre(body->root_instruction()->operand(1)));
  EXPECT_THAT(
      body->root_instruction()->operand(1)->control_predecessors(),
      ::testing::ElementsAre(body->root_instruction()->operand(0)->operand(0)));

  EXPECT_EQ(CountCopies(*module->entry_computation()), 2);
  EXPECT_THAT(xla_while->operand(0), op::Tuple(op::Copy(), op::Copy()));
}

TEST_F(CopyInsertionTest, SwizzlingWhileSharedInput) {
  // Test a while instruction with a body which permutes it's tuple parameter
  // elements similar to SwizzlinWhile above. However, in this test the input to
  // the while body is a single constant (both loop state elements are the same
  // constant). This means no copies are necessary because both loop state
  // elements are the same so interchanging them is a no-op.
  auto module = CreateNewVerifiedModule();
  const Shape loop_state_shape =
      ShapeUtil::MakeTupleShape({scalar_shape_, scalar_shape_});

  // Body simply interchanges the two tuple elements in the loop state.
  auto body_builder = HloComputation::Builder("body");
  auto body_param = body_builder.AddInstruction(
      HloInstruction::CreateParameter(0, loop_state_shape, "param"));
  auto body_element_0 = body_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, body_param, 0));
  auto body_element_1 = body_builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(scalar_shape_, body_param, 1));
  body_builder.AddInstruction(
      HloInstruction::CreateTuple({body_element_1, body_element_0}));
  HloComputation* body = module->AddEmbeddedComputation(body_builder.Build());

  auto cond_builder = HloComputation::Builder("condition");
  cond_builder.AddInstruction(
      HloInstruction::CreateParameter(0, loop_state_shape, "param"));
  auto cond_constant = cond_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  cond_builder.AddInstruction(HloInstruction::CreateUnary(
      cond_constant->shape(), HloOpcode::kNot, cond_constant));
  HloComputation* condition =
      module->AddEmbeddedComputation(cond_builder.Build());

  auto builder = HloComputation::Builder(TestName());
  auto constant = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(1.0)));
  auto tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({constant, constant}));
  builder.AddInstruction(
      HloInstruction::CreateWhile(loop_state_shape, condition, body, tuple));
  module->AddEntryComputation(builder.Build());

  InsertCopies(module.get());

  EXPECT_EQ(CountCopies(*module), 2);
  EXPECT_EQ(CountCopies(*body), 0);

  EXPECT_EQ(CountCopies(*module->entry_computation()), 2);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Tuple(op::Copy(), op::Copy()));
}

TEST_F(CopyInsertionTest, SequentialWhiles) {
  // Construct a computation with a series of sequential while instructions
  // containing four loop state elements:
  //
  //   element 0 is passed to each while directly from an entry parameter.
  //
  //   element 1 is passed transparently in series through all the while bodies.
  //
  //   element 2 is negated in each while body. (in-place possible)
  //
  //   element 3 is reversed in each while body. (in-place not possible)
  //
  const Shape element_shape = ShapeUtil::MakeShape(F32, {42});
  const Shape loop_state_shape = ShapeUtil::MakeTupleShape(
      {element_shape, element_shape, element_shape, element_shape});

  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());
  auto param_0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, element_shape, "param_0"));
  auto param_1 = builder.AddInstruction(
      HloInstruction::CreateParameter(1, element_shape, "param_1"));
  auto param_2 = builder.AddInstruction(
      HloInstruction::CreateParameter(2, element_shape, "param_2"));
  auto param_3 = builder.AddInstruction(
      HloInstruction::CreateParameter(3, element_shape, "param_3"));

  // The number of sequential kWhile instructions.
  const int kNumWhiles = 3;

  HloInstruction* prev_element_1 = param_1;
  HloInstruction* prev_element_2 = param_2;
  HloInstruction* prev_element_3 = param_3;

  // Vector containing all of the while instructions.
  std::vector<const HloInstruction*> whiles;
  for (int i = 0; i < kNumWhiles; ++i) {
    auto body_builder = HloComputation::Builder("body");
    auto body_param = body_builder.AddInstruction(
        HloInstruction::CreateParameter(0, loop_state_shape, "param"));
    auto body_element_0 = body_builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(element_shape, body_param, 0));
    auto body_element_1 = body_builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(element_shape, body_param, 1));
    auto body_element_2 = body_builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(element_shape, body_param, 2));
    auto body_element_3 = body_builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(element_shape, body_param, 3));
    auto negate = body_builder.AddInstruction(HloInstruction::CreateUnary(
        element_shape, HloOpcode::kNegate, body_element_2));
    auto reverse = body_builder.AddInstruction(
        HloInstruction::CreateReverse(element_shape, body_element_3, {0}));
    body_builder.AddInstruction(HloInstruction::CreateTuple(
        {body_element_0, body_element_1, negate, reverse}));
    HloComputation* body = module->AddEmbeddedComputation(body_builder.Build());

    auto cond_builder = HloComputation::Builder("condition");
    cond_builder.AddInstruction(
        HloInstruction::CreateParameter(0, loop_state_shape, "param"));
    auto cond_constant = cond_builder.AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
    cond_builder.AddInstruction(HloInstruction::CreateUnary(
        cond_constant->shape(), HloOpcode::kNot, cond_constant));
    HloComputation* condition =
        module->AddEmbeddedComputation(cond_builder.Build());

    auto while_init = builder.AddInstruction(HloInstruction::CreateTuple(
        {param_0, prev_element_1, prev_element_2, prev_element_3}));

    auto xla_while = builder.AddInstruction(HloInstruction::CreateWhile(
        loop_state_shape, condition, body, while_init));
    whiles.push_back(xla_while);
    if (i != kNumWhiles - 1) {
      prev_element_1 = builder.AddInstruction(
          HloInstruction::CreateGetTupleElement(element_shape, xla_while, 1));
      prev_element_2 = builder.AddInstruction(
          HloInstruction::CreateGetTupleElement(element_shape, xla_while, 2));
      prev_element_3 = builder.AddInstruction(
          HloInstruction::CreateGetTupleElement(element_shape, xla_while, 3));
    }
  }

  module->AddEntryComputation(builder.Build());

  InsertCopies(module.get());

  // Each while body has one copy. And each loop state element is copied once in
  // the entry computation.
  EXPECT_EQ(CountCopies(*module), 4 + kNumWhiles);

  // Each while body should have exactly one copy for element three which is an
  // op (kReverse) which cannot be done in place.
  for (const HloInstruction* xla_while : whiles) {
    EXPECT_EQ(CountCopies(*xla_while->while_body()), 1);
  }

  EXPECT_THAT(whiles[0]->operand(0), op::Tuple(op::Parameter(), op::Parameter(),
                                               op::Copy(), op::Copy()));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Tuple(op::Copy(), op::Copy(), op::GetTupleElement(),
                        op::GetTupleElement()));
}

TEST_F(CopyInsertionTest, WhileBodyWithConstantRoot) {
  // Test a while body and condition which are each simply a constant (root of
  // computation is a constant). The body constant should be copied.
  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());
  auto param_0 = builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape_, "param_0"));

  auto body_builder = HloComputation::Builder("body");
  body_builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape_, "param"));
  body_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(123.0)));
  HloComputation* body = module->AddEmbeddedComputation(body_builder.Build());

  auto cond_builder = HloComputation::Builder("condition");
  cond_builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape_, "param"));
  cond_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  HloComputation* condition =
      module->AddEmbeddedComputation(cond_builder.Build());

  auto xla_while = builder.AddInstruction(
      HloInstruction::CreateWhile(scalar_shape_, condition, body, param_0));

  module->AddEntryComputation(builder.Build());

  InsertCopies(module.get());

  EXPECT_EQ(CountCopies(*module), 2);

  EXPECT_THAT(xla_while->operand(0), op::Copy(op::Parameter()));
  EXPECT_THAT(body->root_instruction(), op::Copy(op::Constant()));
  EXPECT_THAT(condition->root_instruction(), op::Constant());
}

TEST_F(CopyInsertionTest, TokensShouldNotBeCopied) {
  std::string module_string = R"(
HloModule TokensShouldNotBeCopied

%Body (param.1: (s32[], token[])) -> (s32[], token[]) {
  %param.1 = (s32[], token[]) parameter(0)
  %get-tuple-element.1 = s32[] get-tuple-element(%param.1), index=0
  %constant.1 = s32[] constant(1)
  %add = s32[] add(%get-tuple-element.1, %constant.1)
  %get-tuple-element.2 = token[] get-tuple-element(%param.1), index=1
  %after-all = token[] after-all(%get-tuple-element.2)
  ROOT %tuple = (s32[], token[]) tuple(%add, %after-all)
}

%Cond (param: (s32[], token[])) -> pred[] {
  %param = (s32[], token[]) parameter(0)
  %get-tuple-element = s32[] get-tuple-element(%param), index=0
  %constant = s32[] constant(42)
  ROOT %less-than = pred[] compare(%get-tuple-element, %constant), direction=LT
}

ENTRY %TokensShouldNotBeCopied () -> s32[] {
  %one = s32[] constant(1)
  %negative_one = s32[] negate(%one)
  %init_token = token[] after-all()
  %init_tuple = (s32[], token[]) tuple(%negative_one, %init_token)
  %while = (s32[], token[]) while(%init_tuple),
      condition=%Cond, body=%Body
  ROOT %root = s32[] get-tuple-element(%while), index=0
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(module_string));
  InsertCopies(module.get());

  // There should be no copies added because tokens should not be copied.
  EXPECT_EQ(CountCopies(*module), 0);
}

std::unique_ptr<HloComputation> MakeTrivialCondition(const Shape& shape) {
  auto builder = HloComputation::Builder("trivial_condition");
  builder.AddInstruction(
      HloInstruction::CreateParameter(0, shape, "loop_state"));
  auto constant = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(false)));
  builder.AddInstruction(HloInstruction::CreateUnary(
      constant->shape(), HloOpcode::kNot, constant));
  return builder.Build();
}

std::unique_ptr<HloComputation> MakeBenchmarkWhileBody() {
  auto builder = HloComputation::Builder("benchmark_loop_body");
  const Shape element_shape = ShapeUtil::MakeShape(F32, {42});
  const Shape loop_state_shape =
      ShapeUtil::MakeTupleShape({element_shape, element_shape, element_shape});
  HloInstruction* param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, loop_state_shape, "loop_state"));
  HloInstruction* element_0 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(element_shape, param, 0));
  HloInstruction* element_1 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(element_shape, param, 1));
  HloInstruction* element_2 = builder.AddInstruction(
      HloInstruction::CreateGetTupleElement(element_shape, param, 2));

  HloInstruction* rev_1 = builder.AddInstruction(
      HloInstruction::CreateReverse(element_shape, element_1, {0}));
  HloInstruction* add_1_2 = builder.AddInstruction(HloInstruction::CreateBinary(
      element_shape, HloOpcode::kAdd, element_1, element_2));

  builder.AddInstruction(
      HloInstruction::CreateTuple({element_0, rev_1, add_1_2}));
  return builder.Build();
}

void BM_SequentialWhiles(::testing::benchmark::State& state) {
  const int num_whiles = state.range(0);

  // This benchmark constructs a chain of sequential while instructions.
  // Timer starts automatically at the first iteration of this loop
  // and ends after the last one.
  for (auto s : state) {
    state.PauseTiming();
    HloModuleConfig config;
    config.set_debug_options(GetDebugOptionsFromFlags());
    HloModule module("BM_SequentialWhiles", config);

    auto builder = HloComputation::Builder("BM_SequentialWhiles");
    HloInstruction* x = builder.AddInstruction(HloInstruction::CreateParameter(
        0, ShapeUtil::MakeShape(F32, {42}), "x"));
    HloInstruction* y = builder.AddInstruction(HloInstruction::CreateParameter(
        1, ShapeUtil::MakeShape(F32, {42}), "y"));
    HloInstruction* z = builder.AddInstruction(HloInstruction::CreateParameter(
        2, ShapeUtil::MakeShape(F32, {42}), "z"));
    HloInstruction* init =
        builder.AddInstruction(HloInstruction::CreateTuple({x, y, z}));

    HloInstruction* prev_loop_state = init;
    for (int w = 0; w < num_whiles; ++w) {
      HloComputation* condition =
          module.AddEmbeddedComputation(MakeTrivialCondition(init->shape()));
      HloComputation* body =
          module.AddEmbeddedComputation(MakeBenchmarkWhileBody());
      prev_loop_state = builder.AddInstruction(HloInstruction::CreateWhile(
          init->shape(), condition, body, prev_loop_state));
    }
    module.AddEntryComputation(builder.Build());

    AliasInfo alias_info;
    CopyInsertion copy_insertion(&alias_info);

    state.ResumeTiming();
    ASSERT_IS_OK(copy_insertion.Run(&module).status());
    state.PauseTiming();

    // The entry computation should have three copies, and each body has one.
    ASSERT_EQ(CountCopies(module), 3 + num_whiles);
    state.ResumeTiming();
  }
}

void BM_ParallelWhiles(::testing::benchmark::State& state) {
  const int num_whiles = state.range(0);

  // This benchmark constructs a fan-out of parallel while instructions.
  for (auto s : state) {
    state.PauseTiming();
    HloModuleConfig config;
    config.set_debug_options(GetDebugOptionsFromFlags());
    HloModule module("BM_SequentialWhiles", config);

    auto builder = HloComputation::Builder("BM_ParallelWhiles");
    HloInstruction* x = builder.AddInstruction(HloInstruction::CreateParameter(
        0, ShapeUtil::MakeShape(F32, {42}), "x"));
    HloInstruction* y = builder.AddInstruction(HloInstruction::CreateParameter(
        1, ShapeUtil::MakeShape(F32, {42}), "y"));
    HloInstruction* z = builder.AddInstruction(HloInstruction::CreateParameter(
        2, ShapeUtil::MakeShape(F32, {42}), "z"));
    HloInstruction* init =
        builder.AddInstruction(HloInstruction::CreateTuple({x, y, z}));

    HloInstruction* sum = nullptr;
    for (int w = 0; w < num_whiles; ++w) {
      HloComputation* condition =
          module.AddEmbeddedComputation(MakeTrivialCondition(init->shape()));
      HloComputation* body =
          module.AddEmbeddedComputation(MakeBenchmarkWhileBody());

      HloInstruction* xla_while = builder.AddInstruction(
          HloInstruction::CreateWhile(init->shape(), condition, body, init));

      if (sum == nullptr) {
        sum = builder.AddInstruction(
            HloInstruction::CreateGetTupleElement(x->shape(), xla_while, 0));
      } else {
        HloInstruction* element_0 = builder.AddInstruction(
            HloInstruction::CreateGetTupleElement(x->shape(), xla_while, 0));
        sum = builder.AddInstruction(HloInstruction::CreateBinary(
            x->shape(), HloOpcode::kAdd, sum, element_0));
      }
    }
    module.AddEntryComputation(builder.Build());

    AliasInfo alias_info;
    CopyInsertion copy_insertion(&alias_info);

    state.ResumeTiming();
    ASSERT_IS_OK(copy_insertion.Run(&module).status());
    state.PauseTiming();

    // Each body receives of copy of two of the parameters (the corresponding
    // elements in the body are modified), and there is one copy in each body.
    ASSERT_EQ(CountCopies(module), 3 * num_whiles);
  }
}

std::unique_ptr<HloComputation> MakeBenchmarkWhileBody(
    const int num_tuple_inputs) {
  auto builder = HloComputation::Builder("benchmark_loop_body");
  const Shape element_shape = ShapeUtil::MakeShape(F32, {});
  std::vector<Shape> input_shape(num_tuple_inputs, element_shape);
  const Shape loop_state_shape = ShapeUtil::MakeTupleShape(input_shape);
  HloInstruction* param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, loop_state_shape, "loop_state"));
  std::vector<HloInstruction*> gte_nodes(num_tuple_inputs);
  for (int i = 0; i < num_tuple_inputs; ++i) {
    gte_nodes[i] = builder.AddInstruction(
        HloInstruction::CreateGetTupleElement(element_shape, param, i));
  }
  builder.AddInstruction(HloInstruction::CreateTuple(gte_nodes));
  return builder.Build();
}

void BM_ManyElementTuple(::testing::benchmark::State& state) {
  const int num_tuple_inputs = state.range(0);
  HloModuleConfig config;
  config.set_debug_options(GetDebugOptionsFromFlags());
  AliasInfo alias_info;
  CopyInsertion copy_insertion(&alias_info);
  const Shape element_shape = ShapeUtil::MakeShape(F32, {});
  std::vector<HloInstruction*> tuple_params(num_tuple_inputs);
  for (auto s : state) {
    state.PauseTiming();
    auto builder = HloComputation::Builder("BM_ParallelWhiles");
    HloModule module("BM_ManyElementTuple", config);
    for (int j = 0; j < num_tuple_inputs; ++j) {
      tuple_params[j] = builder.AddInstruction(
          HloInstruction::CreateParameter(j, element_shape, ""));
    }
    HloInstruction* init =
        builder.AddInstruction(HloInstruction::CreateTuple(tuple_params));
    HloComputation* condition =
        module.AddEmbeddedComputation(MakeTrivialCondition(init->shape()));
    HloComputation* body =
        module.AddEmbeddedComputation(MakeBenchmarkWhileBody(num_tuple_inputs));
    HloInstruction* xla_while = builder.AddInstruction(
        HloInstruction::CreateWhile(init->shape(), condition, body, init));
    builder.AddInstruction(HloInstruction::CreateGetTupleElement(
        ShapeUtil::MakeShape(F32, {}), xla_while, 0));
    module.AddEntryComputation(builder.Build());
    state.ResumeTiming();
    ASSERT_IS_OK(copy_insertion.Run(&module).status());
  }
}

BENCHMARK(BM_SequentialWhiles)->Arg(512)->Arg(1024)->Arg(2048)->Arg(4096);
BENCHMARK(BM_ParallelWhiles)->Arg(512)->Arg(1024)->Arg(2048)->Arg(4096);
BENCHMARK(BM_ManyElementTuple)->Arg(1024)->Arg(12288);

TEST_F(CopyInsertionTest, SimpleControlFlowTest) {
  const std::string& hlo_string = R"(
HloModule TestModule

if-body.v5 {
  constant.3 = s32[] constant(-1)
  p.1 = (s32[], (s32[], s32[], s32[]), (s32[])) parameter(0)
  get-tuple-element.18 = (s32[], s32[], s32[]) get-tuple-element(p.1), index=1
  get-tuple-element.65 = s32[] get-tuple-element(get-tuple-element.18), index=0
  get-tuple-element.66 = s32[] get-tuple-element(get-tuple-element.18), index=1
  add.3 = s32[] add(get-tuple-element.65, get-tuple-element.66)
  tuple.33 = (s32[]) tuple(add.3)
  ROOT tuple.34 = (s32[], (s32[], s32[], s32[]), (s32[])) tuple(constant.3,
      get-tuple-element.18, tuple.33)
}

if-condition.v4 {
  p.2 = (s32[], (s32[], s32[], s32[]), (s32[])) parameter(0)
  get-tuple-element.67 = s32[] get-tuple-element(p.2), index=0
  constant.4 = s32[] constant(0)
  ROOT equal-to = pred[] compare(get-tuple-element.67, constant.4), direction=EQ
}

_functionalize_body_1__.v28 {
  arg_tuple.4 = (s32[], s32[], s32[], s32[]) parameter(0)
  get-tuple-element.68 = s32[] get-tuple-element(arg_tuple.4), index=0
  constant.7 = s32[] constant(1)
  add.4 = s32[] add(get-tuple-element.68, constant.7)
  get-tuple-element.69 = s32[] get-tuple-element(arg_tuple.4), index=1
  get-tuple-element.70 = s32[] get-tuple-element(arg_tuple.4), index=2
  less-than-or-equal-to = pred[] compare(get-tuple-element.69,
      get-tuple-element.70), direction=LE
  constant.8 = s32[] constant(0)
  select = s32[] select(less-than-or-equal-to, constant.8, constant.7)
  get-tuple-element.71 = s32[] get-tuple-element(arg_tuple.4), index=3
  tuple.35 = (s32[], s32[], s32[]) tuple(get-tuple-element.69,
      get-tuple-element.71, get-tuple-element.70)
  tuple.36 = (s32[]) tuple(constant.8)
  tuple.37 = (s32[], (s32[], s32[], s32[]), (s32[])) tuple(select, tuple.35,
      tuple.36)
  while = (s32[], (s32[], s32[], s32[]), (s32[])) while(tuple.37),
      condition=if-condition.v4, body=if-body.v5
  get-tuple-element.72 = (s32[]) get-tuple-element(while), index=2
  get-tuple-element.73 = s32[] get-tuple-element(get-tuple-element.72), index=0
  ROOT tuple.38 = (s32[], s32[], s32[], s32[]) tuple(add.4,
      get-tuple-element.69, get-tuple-element.70, get-tuple-element.73)
}

cond_wrapper.v3.1 {
  inputs.1 = (s32[], s32[], s32[], s32[]) parameter(0)
  get-tuple-element.75 = s32[] get-tuple-element(inputs.1), index=0
  constant.11 = s32[] constant(7)
  ROOT less-than.2 = pred[] compare(get-tuple-element.75, constant.11),
      direction=LT
}

_functionalize_body_2__.v25 {
  arg_tuple.5 = (s32[], s32[], s32[], s32[], s32[]) parameter(0)
  get-tuple-element.76 = s32[] get-tuple-element(arg_tuple.5), index=0
  get-tuple-element.77 = s32[] get-tuple-element(arg_tuple.5), index=2
  get-tuple-element.78 = s32[] get-tuple-element(arg_tuple.5), index=3
  get-tuple-element.79 = s32[] get-tuple-element(arg_tuple.5), index=4
  tuple.39 = (s32[], s32[], s32[], s32[]) tuple(get-tuple-element.76,
      get-tuple-element.77, get-tuple-element.78, get-tuple-element.79)
  while.2 = (s32[], s32[], s32[], s32[]) while(tuple.39),
      condition=cond_wrapper.v3.1, body=_functionalize_body_1__.v28
  get-tuple-element.80 = s32[] get-tuple-element(while.2), index=0
  get-tuple-element.81 = s32[] get-tuple-element(arg_tuple.5), index=1
  constant.12 = s32[] constant(1)
  add.5 = s32[] add(get-tuple-element.81, constant.12)
  get-tuple-element.82 = s32[] get-tuple-element(while.2), index=3
  ROOT tuple.40 = (s32[], s32[], s32[], s32[],
      s32[]) tuple(get-tuple-element.80, add.5, get-tuple-element.77,
          get-tuple-element.78, get-tuple-element.82)
}

cond_wrapper.v3.2 {
  inputs.2 = (s32[], s32[], s32[], s32[], s32[]) parameter(0)
  get-tuple-element.83 = s32[] get-tuple-element(inputs.2), index=1
  constant.13 = s32[] constant(5)
  ROOT less-than.3 = pred[] compare(get-tuple-element.83, constant.13),
      direction=LT
}

ENTRY TestComputation {
  arg_tuple.6 = (s32[], s32[], s32[], s32[], s32[]) parameter(0)
  ROOT while.3 = (s32[], s32[], s32[], s32[], s32[]) while(arg_tuple.6),
      condition=cond_wrapper.v3.2, body=_functionalize_body_2__.v25
}
)";
  auto module = ParseAndReturnVerifiedModule(hlo_string).value();
  InsertCopies(module.get());
}

TEST_F(CopyInsertionTest, ControlFlowTest) {
  const std::string& hlo_string = R"(
HloModule TestModule

if-body.v5 {
  constant.3 = s32[] constant(-1)
  p.1 = (s32[], (s32[], s32[], s32[]), (s32[])) parameter(0)
  get-tuple-element.18 = (s32[], s32[], s32[]) get-tuple-element(p.1), index=1
  get-tuple-element.65 = s32[] get-tuple-element(get-tuple-element.18), index=0
  get-tuple-element.66 = s32[] get-tuple-element(get-tuple-element.18), index=1
  add.3 = s32[] add(get-tuple-element.65, get-tuple-element.66)
  tuple.33 = (s32[]) tuple(add.3)
  ROOT tuple.34 = (s32[], (s32[], s32[], s32[]), (s32[])) tuple(constant.3,
      get-tuple-element.18, tuple.33)
}

if-condition.v4 {
  p.2 = (s32[], (s32[], s32[], s32[]), (s32[])) parameter(0)
  get-tuple-element.67 = s32[] get-tuple-element(p.2), index=0
  constant.4 = s32[] constant(0)
  ROOT equal-to = pred[] compare(get-tuple-element.67, constant.4), direction=EQ
}

if-body.v5.1 {
  constant.5 = s32[] constant(-1)
  p.3 = (s32[], (s32[], s32[], s32[]), (s32[])) parameter(0)
  get-tuple-element.68 = (s32[], s32[], s32[]) get-tuple-element(p.3), index=1
  get-tuple-element.70 = s32[] get-tuple-element(get-tuple-element.68), index=2
  multiply.1 = s32[] multiply(get-tuple-element.70, get-tuple-element.70)
  tuple.35 = (s32[]) tuple(multiply.1)
  ROOT tuple.36 = (s32[], (s32[], s32[], s32[]), (s32[])) tuple(constant.5,
      get-tuple-element.68, tuple.35)
}

if-condition.v4.1 {
  p.4 = (s32[], (s32[], s32[], s32[]), (s32[])) parameter(0)
  get-tuple-element.71 = s32[] get-tuple-element(p.4), index=0
  constant.6 = s32[] constant(1)
  ROOT equal-to.1 = pred[] compare(get-tuple-element.71, constant.6),
      direction=EQ
}

_functionalize_body_1__.v28 {
  arg_tuple.4 = (s32[], s32[], s32[], s32[]) parameter(0)
  get-tuple-element.72 = s32[] get-tuple-element(arg_tuple.4), index=0
  constant.7 = s32[] constant(1)
  add.4 = s32[] add(get-tuple-element.72, constant.7)
  get-tuple-element.73 = s32[] get-tuple-element(arg_tuple.4), index=1
  get-tuple-element.74 = s32[] get-tuple-element(arg_tuple.4), index=2
  less-than-or-equal-to = pred[] compare(get-tuple-element.73,
      get-tuple-element.74), direction=LE
  constant.8 = s32[] constant(0)
  select = s32[] select(less-than-or-equal-to, constant.8, constant.7)
  get-tuple-element.75 = s32[] get-tuple-element(arg_tuple.4), index=3
  tuple.37 = (s32[], s32[], s32[]) tuple(get-tuple-element.73,
      get-tuple-element.75, get-tuple-element.74)
  tuple.38 = (s32[]) tuple(constant.8)
  tuple.39 = (s32[], (s32[], s32[], s32[]), (s32[])) tuple(select, tuple.37,
      tuple.38)
  while = (s32[], (s32[], s32[], s32[]), (s32[])) while(tuple.39),
      condition=if-condition.v4, body=if-body.v5
  while.1 = (s32[], (s32[], s32[], s32[]), (s32[])) while(while),
      condition=if-condition.v4.1, body=if-body.v5.1
  get-tuple-element.76 = (s32[]) get-tuple-element(while.1), index=2
  get-tuple-element.77 = s32[] get-tuple-element(get-tuple-element.76), index=0
  ROOT tuple.40 = (s32[], s32[], s32[], s32[]) tuple(add.4,
      get-tuple-element.73, get-tuple-element.74, get-tuple-element.77)
}

cond_wrapper.v3.1 {
  inputs.1 = (s32[], s32[], s32[], s32[]) parameter(0)
  get-tuple-element.78 = s32[] get-tuple-element(inputs.1), index=0
  constant.11 = s32[] constant(7)
  ROOT less-than.2 = pred[] compare(get-tuple-element.78, constant.11),
      direction=LT
}

_functionalize_body_2__.v25 {
  arg_tuple.5 = (s32[], s32[], s32[], s32[], s32[]) parameter(0)
  get-tuple-element.79 = s32[] get-tuple-element(arg_tuple.5), index=0
  get-tuple-element.80 = s32[] get-tuple-element(arg_tuple.5), index=2
  get-tuple-element.81 = s32[] get-tuple-element(arg_tuple.5), index=3
  get-tuple-element.82 = s32[] get-tuple-element(arg_tuple.5), index=4
  tuple.41 = (s32[], s32[], s32[], s32[]) tuple(get-tuple-element.79,
      get-tuple-element.80, get-tuple-element.81, get-tuple-element.82)
  while.2 = (s32[], s32[], s32[], s32[]) while(tuple.41),
      condition=cond_wrapper.v3.1, body=_functionalize_body_1__.v28
  get-tuple-element.83 = s32[] get-tuple-element(while.2), index=0
  get-tuple-element.84 = s32[] get-tuple-element(arg_tuple.5), index=1
  constant.12 = s32[] constant(1)
  add.5 = s32[] add(get-tuple-element.84, constant.12)
  get-tuple-element.85 = s32[] get-tuple-element(while.2), index=3
  ROOT tuple.42 = (s32[], s32[], s32[], s32[],
      s32[]) tuple(get-tuple-element.83, add.5, get-tuple-element.80,
          get-tuple-element.81, get-tuple-element.85)
}

cond_wrapper.v3.2 {
  inputs.2 = (s32[], s32[], s32[], s32[], s32[]) parameter(0)
  get-tuple-element.86 = s32[] get-tuple-element(inputs.2), index=1
  constant.13 = s32[] constant(5)
  ROOT less-than.3 = pred[] compare(get-tuple-element.86, constant.13),
      direction=LT
}

ENTRY TestComputation {
  arg_tuple.6 = (s32[], s32[], s32[], s32[], s32[]) parameter(0)
  ROOT while.3 = (s32[], s32[], s32[], s32[], s32[]) while(arg_tuple.6),
      condition=cond_wrapper.v3.2, body=_functionalize_body_2__.v25
}
)";
  auto module = ParseAndReturnVerifiedModule(hlo_string).value();
  InsertCopies(module.get());
}

TEST_F(CopyInsertionTest, NestedWhiles) {
  // Verify that only no unnecessary copies remain after copy insertion for
  // trivial nested whiles (b/112472605).
  const std::string& hlo_string = R"(
HloModule TestModule

cond.inner {
  ROOT param.cond.inner = pred[] parameter(0)
}

body.inner {
  param.body.inner = pred[] parameter(0)
  ROOT not = pred[] not(param.body.inner)
}

cond.outer {
  ROOT param.cond.outer = pred[] parameter(0)
}

body.outer {
  param.cond.outer = pred[] parameter(0)
  ROOT while = pred[] while(param.cond.outer), condition=cond.inner,
      body=body.inner
}

ENTRY TestComputation {
  entry_param = pred[] parameter(0)
  ROOT while = pred[] while(entry_param), condition=cond.outer, body=body.outer
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());

  // There should only be a single copy inserted, and it's in the entry
  // computation.
  EXPECT_EQ(CountCopies(*module), 1);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::While(op::Copy(op::Parameter())));
}

TEST_F(CopyInsertionTest, NestedWhilesWithParamRoot) {
  // Test that when the root of a computation is before other side-effecting
  // operation (e.g. when the while body computation parameter is the root), we
  // introduce an interference edge and copy at the level of this outer loop
  // body and not one level out.
  const std::string& hlo_string = R"(
HloModule TestModule

cond.inner {
  ROOT param.cond.inner = pred[] parameter(0)
}

body.inner {
  param.body.inner = pred[] parameter(0)
  ROOT not = pred[] not(param.body.inner)
}

cond.outer {
  ROOT param.cond.outer = pred[] parameter(0)
}

body.outer {
  ROOT param.cond.outer = pred[] parameter(0)
  while = pred[] while(param.cond.outer), condition=cond.inner, body=body.inner
  after-all = token[] after-all()
  outfeed = token[] outfeed(while, after-all)
}

ENTRY TestComputation {
  entry_param = pred[] parameter(0)
  while = pred[] while(entry_param), condition=cond.outer, body=body.outer
  ROOT not = pred[] not(while)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());

  // There should only be a single copy inserted, and it's in the outer while
  // loop body.
  EXPECT_EQ(CountCopies(*module), 1);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Not(op::While(op::Parameter())));
  HloInstruction* outfeed = FindInstruction(module.get(), "outfeed");
  EXPECT_THAT(outfeed, op::Outfeed(op::While(op::Copy(op::Parameter(0))),
                                   op::AfterAll()));
}

TEST_F(CopyInsertionTest, NestedWhilesWithParamRoot2) {
  // Test that when the root of a computation is before other side-effecting
  // operation (e.g. when the while body computation parameter is the root), we
  // introduce an interference edge and copy at the level of this outer loop
  // body and not one level out.
  const std::string& hlo_string = R"(
HloModule TestModule

cond.inner {
  param.cond.inner = (pred[], pred[]) parameter(0)
  ROOT gte = pred[] get-tuple-element(param.cond.inner), index=0
}

body.inner {
  param.body.inner = (pred[], pred[]) parameter(0)
  gte.0 = pred[] get-tuple-element(param.body.inner), index=0
  gte.1 = pred[] get-tuple-element(param.body.inner), index=1
  and = pred[] and(gte.0, gte.1)
  not = pred[] not(gte.1)
  ROOT root = (pred[], pred[]) tuple(and, not)
}

cond.outer {
  param.cond.outer = (pred[], pred[]) parameter(0)
  ROOT gte = pred[] get-tuple-element(param.cond.outer), index=0
}

body.outer {
  param.body.outer = (pred[], pred[]) parameter(0)
  gte.0 = pred[] get-tuple-element(param.body.outer), index=0
  gte.1 = pred[] get-tuple-element(param.body.outer), index=1
  while.inner = (pred[], pred[]) while(param.body.outer), condition=cond.inner,
      body=body.inner
  gte.2 = pred[] get-tuple-element(while.inner), index=0
  after-all = token[] after-all()
  outfeed = token[] outfeed(gte.2, after-all)
  ROOT root = (pred[], pred[]) tuple(gte.0, gte.1)
}

ENTRY TestComputation {
  entry_param.1 = pred[] parameter(0)
  entry_param.2 = pred[] parameter(1)
  tuple = (pred[], pred[]) tuple(entry_param.1, entry_param.2)
  while.outer = (pred[], pred[]) while(tuple), condition=cond.outer,
      body=body.outer
  gte = pred[] get-tuple-element(while.outer), index=0
  ROOT not = pred[] not(gte)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());

  HloInstruction* while_inner = FindInstruction(module.get(), "while.inner");
  EXPECT_THAT(
      while_inner,
      op::While(op::Tuple(op::Copy(op::GetTupleElement(op::Parameter(0))),
                          op::Copy(op::GetTupleElement(op::Parameter(0))))));
}

TEST_F(CopyInsertionTest, NestedWhileAndConditional2) {
  const std::string& hlo_string = R"(
HloModule TestModule

on_true
 {
  v1 = f32[2] parameter(0)
  v2 = f32[2] add(v1,v1)
  ROOT t1 = (f32[2], f32[2]) tuple(v1,v2)
}

on_false
 {
  v1 = f32[2] parameter(0)
  v2 = f32[2] multiply(v1,v1)
  ROOT t2 = (f32[2], f32[2]) tuple(v1,v2)
}

cond.outer {
  param.1 = (pred[], f32[2], f32[2]) parameter(0)
  ROOT param.cond.outer = pred[] get-tuple-element(param.1), index=0
}

body.outer {
  param.1 = (pred[], f32[2], f32[2]) parameter(0)
  pred.1 = pred[] get-tuple-element(param.1), index=0
  arg_tuple.11 = f32[2] get-tuple-element(param.1), index=1
  if = (f32[2], f32[2]) conditional(pred.1, arg_tuple.11, arg_tuple.11),
      true_computation=on_true, false_computation=on_false
  e1 = f32[2] get-tuple-element(if), index=0
  e2 = f32[2] get-tuple-element(if), index=1
  ROOT res = (pred[], f32[2], f32[2]) tuple(pred.1,e1, e2)
}

ENTRY TestComputation {
  entry_param.1 = pred[] parameter(0)
  float_param = f32[2] parameter(1)
  entry_param = (pred[], f32[2], f32[2]) tuple(entry_param.1, float_param,
      float_param)
  ROOT while = (pred[], f32[2], f32[2]) while(entry_param),
      condition=cond.outer, body=body.outer
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());

  // An extra copy must be kept inside the loop due to uses in the conditional.
  EXPECT_EQ(CountCopies(*module), 3);
}

TEST_F(CopyInsertionTest, NestedWhileAndConditional) {
  const std::string& hlo_string = R"(
HloModule TestModule

on_true
 {
  v1 = f32[2] parameter(0)
  ROOT v2 = f32[2] add(v1,v1)
}

on_false
 {
  v1 = f32[2] parameter(0)
  ROOT v2 = f32[2] multiply(v1,v1)
}

cond.outer {
  param.1 = (pred[], f32[2]) parameter(0)
  ROOT param.cond.outer = pred[] get-tuple-element(param.1), index=0
}

body.outer {
  param.1 = (pred[], f32[2]) parameter(0)
  pred.1 = pred[] get-tuple-element(param.1), index=0
  arg_tuple.11 = f32[2] get-tuple-element(param.1), index=1
  if = f32[2] conditional(pred.1, arg_tuple.11, arg_tuple.11),
      true_computation=on_true, false_computation=on_false
  ROOT res = (pred[], f32[2]) tuple(pred.1,if)
}

ENTRY TestComputation {
  entry_param.1 = pred[] parameter(0)
  float_param = f32[2] parameter(1)
  entry_param = (pred[], f32[2]) tuple(entry_param.1, float_param)
  ROOT while = (pred[], f32[2]) while(entry_param), condition=cond.outer,
      body=body.outer
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  VLOG(2) << module->ToString() << "\n";

  // There should only be two copies inserted, and in the entry and exit of the
  // computation.
  EXPECT_EQ(CountCopies(*module), 2);
}

TEST_F(CopyInsertionTest, FixpointComputationRequired) {
  const std::string& hlo_string = R"(
HloModule Module

fused_computation {
  param0 = f32[3,3,96,1] parameter(0)
  param1 = f32[] parameter(1)
  broadcast = f32[3,3,96,1] broadcast(param1), dimensions={}
  ROOT %add.0 = f32[3,3,96,1] add(param0, broadcast)
}

ENTRY entry_computation {
  arg0 = f32[3,3,96,1] parameter(0)
  arg1 = f32[] parameter(1)
  fusion = f32[3,3,96,1] fusion(arg0, arg1),
    kind=kLoop, calls=fused_computation
  negate = f32[] negate(arg1)
  ROOT tuple = (f32[3,3,96,1], f32[3,3,96,1], f32[], f32[]) tuple(
    f32[3,3,96,1] fusion,
    f32[3,3,96,1] arg0,
    f32[] negate,
    f32[] arg1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  // Set up the aliasing manually which normally would be set by
  // alias_passthrough_params pass.
  ASSERT_IS_OK(module->input_output_alias_config().SetUpAlias(
      /*output_index=*/{1},
      /*param_number=*/0,
      /*param_index=*/{}));
  ASSERT_IS_OK(module->input_output_alias_config().SetUpAlias(
      /*output_index=*/{3},
      /*param_number=*/1,
      /*param_index=*/{}));

  InsertCopies(module.get());

  // There should be no copies inserted.
  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(CopyInsertionTest, NoAliasCheckViolation) {
  const std::string& hlo_string = R"(
HloModule cluster

ENTRY Entry {
  %arg = f32[8,28,28,1] parameter(0)
  %bitcast.2 = f32[8,1,28,28] bitcast(%arg)
  ROOT %tuple.1 = (f32[8,1,28,28],
      f32[8,28,28,1]) tuple(%bitcast.2, %arg)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_IS_OK(module->input_output_alias_config().SetUpAlias(
      /*output_index=*/{1},
      /*param_number=*/0,
      /*param_index=*/{}));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(CopyInsertionTest, DynamicUpdateSliceNoCopy) {
  absl::string_view hlo_string = R"(
HloModule Module

ENTRY main {
  param = f32[1280,1,128] parameter(0)
  negate = f32[1280,1,128] negate(param)
  constant.1 = f32[] constant(0)
  broadcast.6 = f32[128,1,128] broadcast(constant.1), dimensions={}
  constant.3 = s32[] constant(0)
  ROOT dynamic-update-slice.5 = f32[1280,1,128] dynamic-update-slice(negate,
      broadcast.6, constant.3, constant.3, constant.3)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(CopyInsertionTest, FusedDynamicUpdateSliceNoCopy) {
  absl::string_view hlo_string = R"(
HloModule Module

fused_computation {
  param0 = f32[1280,1,128] parameter(0)
  constant.1 = f32[] constant(0)
  broadcast.6 = f32[128,1,128] broadcast(constant.1), dimensions={}
  constant.3 = s32[] constant(0)
  ROOT dynamic-update-slice.5 = f32[1280,1,128] dynamic-update-slice(param0,
      broadcast.6, constant.3, constant.3, constant.3)
}

ENTRY main {
  param = f32[1280,1,128] parameter(0)
  negate = f32[1280,1,128] negate(param)
  ROOT fusion = f32[1280,1,128] fusion(negate), kind=kLoop,
      calls=fused_computation
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(CopyInsertionTest, DynamicUpdateSliceCopy) {
  absl::string_view hlo_string = R"(
HloModule Module

ENTRY main {
  param = f32[1280,1,128] parameter(0)
  negate = f32[1280,1,128] negate(param)
  constant.1 = f32[] constant(0)
  broadcast.6 = f32[128,1,128] broadcast(constant.1), dimensions={}
  constant.3 = s32[] constant(0)
  add = f32[1280,1,128] add(negate, negate)
  dynamic-update-slice.5 = f32[1280,1,128] dynamic-update-slice(negate,
      broadcast.6, constant.3, constant.3, constant.3)
  ROOT tuple = (f32[1280,1,128], f32[1280,1,128]) tuple(add,
      dynamic-update-slice.5)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 0);
  EXPECT_THAT(FindInstruction(module.get(), "dynamic-update-slice.5")
                  ->control_predecessors(),
              ::testing::ElementsAre(FindInstruction(module.get(), "add")));
}

TEST_F(CopyInsertionTest, DynamicUpdateSliceParameterShareCopy) {
  absl::string_view hlo_string = R"(
HloModule Module

ENTRY main {
  param = f32[1280,1,128] parameter(0)
  constant.1 = f32[] constant(0)
  broadcast.6 = f32[128,1,128] broadcast(constant.1), dimensions={}
  constant.3 = s32[] constant(0)
  ROOT dynamic-update-slice.5 = f32[1280,1,128] dynamic-update-slice(param,
      broadcast.6, constant.3, constant.3, constant.3)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(CopyInsertionTest, FusedDynamicUpdateSliceCopy) {
  absl::string_view hlo_string = R"(
HloModule Module

fused_computation {
  param0 = f32[1280,1,128] parameter(0)
  constant.1 = f32[] constant(0)
  broadcast.6 = f32[128,1,128] broadcast(constant.1), dimensions={}
  constant.3 = s32[] constant(0)
  ROOT dynamic-update-slice.5 = f32[1280,1,128] dynamic-update-slice(param0,
      broadcast.6, constant.3, constant.3, constant.3)
}

ENTRY main {
  param = f32[1280,1,128] parameter(0)
  negate = f32[1280,1,128] negate(param)
  add = f32[1280,1,128] add(negate, negate)
  fusion = f32[1280,1,128] fusion(negate), kind=kLoop, calls=fused_computation
  ROOT tuple = (f32[1280,1,128], f32[1280,1,128]) tuple(negate, fusion)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(CopyInsertionTest, ChainDynamicUpdateSliceCopy) {
  absl::string_view hlo_string = R"(
HloModule Module

ENTRY main {
  state = (s32[], f32[1280,1,128]) parameter(0)
  constant.1 = f32[] constant(0)
  broadcast.6 = f32[128,1,128] broadcast(constant.1), dimensions={}
  get-tuple-element.4 = f32[1280,1,128] get-tuple-element(state), index=1
  get-tuple-element.3 = s32[] get-tuple-element(state), index=0
  constant.2 = s32[] constant(128)
  add.5 = s32[] add(get-tuple-element.3, constant.2)
  constant.3 = s32[] constant(0)
  dynamic-update-slice.5 = f32[1280,1,128] dynamic-update-slice(get-tuple-element.4, broadcast.6,
      constant.3,
      constant.3,
      constant.3)
  dynamic-update-slice.9 = f32[1280,1,128] dynamic-update-slice(dynamic-update-slice.5, broadcast.6,
      constant.3,
      constant.3,
      constant.3)
  ROOT tuple.85 = (s32[], f32[1280,1,128]) tuple(add.5, dynamic-update-slice.9)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(CopyInsertionTest, FusedDynamicUpdateSliceCopy2) {
  absl::string_view hlo_string = R"(
HloModule Module

fused_computation.1 {
  param0 = f32[1280,1,128] parameter(0)
  constant.1 = f32[] constant(0)
  broadcast.6 = f32[128,1,128] broadcast(constant.1), dimensions={}
  constant.3 = s32[] constant(0)
  ROOT dynamic-update-slice.5 = f32[1280,1,128] dynamic-update-slice(param0,
      broadcast.6, constant.3, constant.3, constant.3)
}

fused_computation.2 {
  param0 = f32[1280,1,128] parameter(0)
  param1 = f32[1280,1,128] parameter(1)
  slice = f32[128,1,128] slice(param1), slice={[0:128], [0:1], [0:128]}
  constant.3 = s32[] constant(0)
  ROOT dynamic-update-slice.5 = f32[1280,1,128] dynamic-update-slice(param0,
      slice, constant.3, constant.3, constant.3)
}

ENTRY main {
  param = f32[1280,1,128] parameter(0)
  negate = f32[1280,1,128] negate(param)
  add = f32[1280,1,128] add(negate, negate)
  fusion1 = f32[1280,1,128] fusion(negate), kind=kLoop,
      calls=fused_computation.1
  ROOT fusion2 = f32[1280,1,128] fusion(fusion1, negate), kind=kLoop,
      calls=fused_computation.2
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(CopyInsertionTest,
       FusedDynamicUpdateSliceMultiPositionBitcastRequiresCopy) {
  absl::string_view hlo_string = R"(
HloModule Module

fused_computation {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  rev = f32[8] reverse(p1), dimensions={0}
  slice = f32[3] slice(rev), slice={[0:3]}
  c0 = s32[] constant(0)
  ROOT dus = f32[8] dynamic-update-slice(p0, slice, c0)
}

ENTRY main {
  param = f32[8] parameter(0)
  negate = f32[8] negate(param)
  bc = f32[8] bitcast(negate)
  ROOT fusion = f32[8] fusion(negate, bc), kind=kLoop, calls=fused_computation
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 1);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Fusion(op::Copy(op::Negate()), op::Bitcast(op::Negate())));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> special_case_module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_THAT(copy_insertion.AddSpecialCaseCopies(special_case_module.get()),
              ::absl_testing::IsOk());
  EXPECT_EQ(CountCopies(*special_case_module), 1);
  EXPECT_THAT(special_case_module->entry_computation()->root_instruction(),
              op::Fusion(op::Negate(), op::Copy(op::Bitcast(op::Negate()))));
}

TEST_F(CopyInsertionTest, MultiOutputFusedDynamicUpdateSliceCopy) {
  // Tests multi-output fusion with two DUS outputs, requiring two copies.
  absl::string_view hlo_string = R"(
HloModule Module

fused_computation {
  param0 = f32[1280,1,128] parameter(0)
  param1 = f32[1280,1,128] parameter(1)
  param2 = f32[1280,1,128] parameter(2)
  constant.1 = f32[] constant(0)
  broadcast.6 = f32[128,1,128] broadcast(constant.1), dimensions={}
  constant.3 = s32[] constant(0)
  add.1 = f32[1280,1,128] add(param0, param0)
  dynamic-update-slice.5 = f32[1280,1,128] dynamic-update-slice(param1,
      broadcast.6, constant.3, constant.3, constant.3)
  dynamic-update-slice.6 = f32[1280,1,128] dynamic-update-slice(param2,
      broadcast.6, constant.3, constant.3, constant.3)
  ROOT tuple.1 = (f32[1280,1,128], f32[1280,1,128], f32[1280,1,128])
                tuple(add.1, dynamic-update-slice.5, dynamic-update-slice.6)
}

ENTRY main {
  param = f32[1280,1,128] parameter(0)
  negate0 = f32[1280,1,128] negate(param)
  negate1 = f32[1280,1,128] negate(param)
  negate2 = f32[1280,1,128] negate(param)
  fusion = (f32[1280,1,128], f32[1280,1,128], f32[1280,1,128]) fusion(negate0,
      negate1, negate2), kind=kLoop, calls=fused_computation
  gte0 = f32[1280,1,128] get-tuple-element(fusion), index=0
  gte1 = f32[1280,1,128] get-tuple-element(fusion), index=1
  gte2 = f32[1280,1,128] get-tuple-element(fusion), index=2
  add0 = f32[1280,1,128] add(negate0, gte0)
  add1 = f32[1280,1,128] add(negate1, gte1)
  add2 = f32[1280,1,128] add(negate2, gte2)
  ROOT tuple = (f32[1280,1,128], f32[1280,1,128], f32[1280,1,128]) tuple(add0,
      add1, add2)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 2);
}

TEST_F(CopyInsertionTest, MultiOutputFusedDynamicUpdateSliceNoCopy) {
  // Same as above, but negate1 is not used beyond fusion, so it only needs one
  // copy for negate0.
  absl::string_view hlo_string = R"(
HloModule Module

fused_computation {
  param0 = f32[1280,1,128] parameter(0)
  param1 = f32[1280,1,128] parameter(1)
  param2 = f32[1280,1,128] parameter(2)
  constant.1 = f32[] constant(0)
  broadcast.6 = f32[128,1,128] broadcast(constant.1), dimensions={}
  constant.3 = s32[] constant(0)
  add.1 = f32[1280,1,128] add(param0, param0)
  dynamic-update-slice.5 = f32[1280,1,128] dynamic-update-slice(param1,
      broadcast.6, constant.3, constant.3, constant.3)
  dynamic-update-slice.6 = f32[1280,1,128] dynamic-update-slice(param2,
      broadcast.6, constant.3, constant.3, constant.3)
  ROOT tuple.1 = (f32[1280,1,128], f32[1280,1,128],
      f32[1280,1,128]) tuple(add.1, dynamic-update-slice.5,
          dynamic-update-slice.6)
}

ENTRY main {
  param = f32[1280,1,128] parameter(0)
  negate0 = f32[1280,1,128] negate(param)
  negate1 = f32[1280,1,128] negate(param)
  negate2 = f32[1280,1,128] negate(param)
  fusion = (f32[1280,1,128], f32[1280,1,128], f32[1280,1,128]) fusion(negate0,
      negate1, negate2), kind=kLoop, calls=fused_computation
  gte0 = f32[1280,1,128] get-tuple-element(fusion), index=0
  gte1 = f32[1280,1,128] get-tuple-element(fusion), index=1
  gte2 = f32[1280,1,128] get-tuple-element(fusion), index=2
  add0 = f32[1280,1,128] add(negate0, gte0)
  add1 = f32[1280,1,128] add(gte1, gte1)
  add2 = f32[1280,1,128] add(negate2, gte2)
  ROOT tuple = (f32[1280,1,128], f32[1280,1,128], f32[1280,1,128]) tuple(add0,
      add1, add2)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(CopyInsertionTest, ScatterSharedOperand) {
  // If an in-place op has an additional operand that has the same value as the
  // in-place buffer, a copy needs to be inserted on one of these values only.
  absl::string_view hlo_string = R"(
HloModule Module

update_s32 {
  lhs = s32[] parameter(0)
  ROOT rhs = s32[] parameter(1)
}

fused_computation {
  iota.1 = s32[73729] iota(), iota_dimension=0
  ROOT indices.1 = s32[73729] reverse(iota.1), dimensions={0}
}

ENTRY main {
  iota.2 = s32[73729] iota(), iota_dimension=0
  fusion = s32[73729] fusion(), kind=kLoop, calls=fused_computation
  ROOT scatter = s32[73729] scatter(iota.2, fusion, iota.2),
      update_window_dims={}, inserted_window_dims={0},
      scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=update_s32
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 1);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Scatter(op::Copy(op::Iota()), op::Fusion(), op::Iota()));
}

TEST_F(CopyInsertionTest, ChainedInPlaceGatherScatterUpdatesElideAllCopies) {
  absl::string_view hlo_string = R"hlo(
HloModule Module

assign {
  lhs = f32[] parameter(0)
  ROOT rhs = f32[] parameter(1)
}

cond {
  s = (s32[], f32[8,4], s32[2,1], f32[2,4]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  limit = s32[] constant(4)
  ROOT lt = pred[] compare(i, limit), direction=LT
}

body {
  s = (s32[], f32[8,4], s32[2,1], f32[2,4]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  t0 = f32[8,4] get-tuple-element(s), index=1
  idx = s32[2,1] get-tuple-element(s), index=2
  upd = f32[2,4] get-tuple-element(s), index=3
  one = s32[] constant(1)
  i_next = s32[] add(i, one)
  g0 = f32[2,4] gather(t0, idx), offset_dims={1}, collapsed_slice_dims={0},
      start_index_map={0}, index_vector_dim=1, slice_sizes={1,4}
  upd0 = f32[2,4] add(g0, upd)
  t1 = f32[8,4] scatter(t0, idx, upd0), update_window_dims={1},
      inserted_window_dims={0}, scatter_dims_to_operand_dims={0},
      index_vector_dim=1, to_apply=assign
  g1 = f32[2,4] gather(t1, idx), offset_dims={1}, collapsed_slice_dims={0},
      start_index_map={0}, index_vector_dim=1, slice_sizes={1,4}
  upd1 = f32[2,4] add(g1, upd)
  t2 = f32[8,4] scatter(t1, idx, upd1), update_window_dims={1},
      inserted_window_dims={0}, scatter_dims_to_operand_dims={0},
      index_vector_dim=1, to_apply=assign
  g2 = f32[2,4] gather(t2, idx), offset_dims={1}, collapsed_slice_dims={0},
      start_index_map={0}, index_vector_dim=1, slice_sizes={1,4}
  upd2 = f32[2,4] add(g2, upd)
  t3 = f32[8,4] scatter(t2, idx, upd2), update_window_dims={1},
      inserted_window_dims={0}, scatter_dims_to_operand_dims={0},
      index_vector_dim=1, to_apply=assign
  ROOT out = (s32[], f32[8,4], s32[2,1], f32[2,4]) tuple(i_next, t3, idx, upd)
}

ENTRY main {
  t = f32[8,4] parameter(0)
  idx = s32[2,1] parameter(1)
  upd = f32[2,4] parameter(2)
  zero = s32[] constant(0)
  init = (s32[], f32[8,4], s32[2,1], f32[2,4]) tuple(zero, t, idx, upd)
  ROOT loop = (s32[], f32[8,4], s32[2,1], f32[2,4]) while(init),
      condition=cond, body=body
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("body")), 0);
}

TEST_F(CopyInsertionTest, ReaderStaysOrderedBeforeInPlaceOpAfterCopyRemoval) {
  // `reader` reaches the in place `t_next` only through `tup`, which
  // TupleSimplifier removes before copy removal. `t_next` overwrites `t` in
  // place, so `reader` must stay ordered before `t_next`.
  absl::string_view hlo_string = R"hlo(
HloModule Module

ENTRY main {
  p0 = f32[16,128] parameter(0)
  upd = f32[1,128] parameter(1)
  idx = s32[] parameter(2)
  c0 = s32[] constant(0)
  t = f32[16,128] add(p0, p0)
  reader = f32[16,128] negate(t)
  tup = (s32[], f32[16,128]) tuple(idx, reader)
  idx_gte = s32[] get-tuple-element(tup), index=0
  out_reader = f32[16,128] get-tuple-element(tup), index=1
  t_next = f32[16,128] dynamic-update-slice(t, upd, idx_gte, c0)
  ROOT out = (f32[16,128], f32[16,128]) tuple(t_next, out_reader)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_THAT(copy_insertion.Run(module.get()), absl_testing::IsOk());

  HloComputation* entry = module->entry_computation();
  const HloInstruction* reader = entry->GetInstructionWithName("reader");
  const HloInstruction* t_next = entry->GetInstructionWithName("t_next");
  EXPECT_EQ(CountCopies(*entry), 0);
  EXPECT_TRUE(HloReachabilityMap::Build(entry)->IsReachable(reader, t_next))
      << module->ToString();
}

TEST_F(CopyInsertionTest, VariadicScatterSharedOperand) {
  // If an in-place op has additional operand(s) that have the same value as the
  // in-place buffer, a copy needs to be inserted.
  absl::string_view hlo_string = R"(
HloModule Module

update_s32 {
  operand_0 = s32[] parameter(0)
  operand_1 = s32[] parameter(1)
  operand_2 = s32[] parameter(2)
  update_0 = s32[] parameter(3)
  update_1 = s32[] parameter(4)
  update_2 = s32[] parameter(5)
  ROOT tuple = (s32[], s32[], s32[]) tuple(update_0, update_1, update_2)
}

fused_computation {
  iota.1 = s32[73729] iota(), iota_dimension=0
  ROOT indices.1 = s32[73729] reverse(iota.1), dimensions={0}
}

ENTRY main {
  zero = s32[] constant(0)
  data = s32[73729] iota(), iota_dimension=0
  iota.2 = s32[73729] iota(), iota_dimension=0
  fusion = s32[73729] fusion(), kind=kLoop, calls=fused_computation
  ROOT scatter = (s32[73729], s32[73729], s32[73729])
                scatter(data, data, data, fusion, iota.2, iota.2, iota.2),
                        update_window_dims={}, inserted_window_dims={0},
                        scatter_dims_to_operand_dims={0}, index_vector_dim=1,
                        to_apply=update_s32
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()));
  ASSERT_IS_OK(copy_insertion.RemoveUnnecessaryCopies(module.get()));
  VLOG(2) << module->ToString();
  EXPECT_EQ(CountCopies(*module), 2);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Scatter(op::Iota(), op::Copy(op::Iota()), op::Copy(op::Iota()),
                  op::Fusion(), op::Iota(), op::Iota(), op::Iota()));
}

TEST_F(CopyInsertionTest, NestedWhileAndConditional3) {
  const std::string& hlo_string = R"(
HloModule TestModule

on_true.1 {
  ROOT v1 = f32[2] parameter(0)
}

on_false.1 {
  v1 = f32[2] parameter(0)
  ROOT v2 = f32[2] multiply(v1,v1)
}

on_true {
  v1 = f32[2] parameter(0)
  v2 = f32[2] add(v1,v1)
  v3 = (f32[2],f32[2]) tuple(v1,v2)
  v4 = f32[2] get-tuple-element(v3), index=1
  v5 = f32[2] multiply(v4,v2)
  ROOT t1 = (f32[2], f32[2]) tuple(v5,v2)
}

on_false {
  v1 = f32[2] parameter(0)
  v2 = f32[2] multiply(v1,v1)
  pred.1 = pred[] constant(true)
  v4 = f32[2] conditional(pred.1, v1, v2), true_computation=on_true.1,
      false_computation=on_false.1
  v5 = f32[2] multiply(v4,v2)
  ROOT t2 = (f32[2], f32[2]) tuple(v2,v5)

}

cond.outer {
  param.1 = (pred[], f32[2], f32[2]) parameter(0)
  ROOT param.cond.outer = pred[] get-tuple-element(param.1), index=0
}

body.outer {
  param.1 = (pred[], f32[2], f32[2]) parameter(0)
  pred.1 = pred[] get-tuple-element(param.1), index=0
  arg_tuple.11 = f32[2] get-tuple-element(param.1), index=1
  if = (f32[2], f32[2]) conditional(pred.1, arg_tuple.11, arg_tuple.11),
      true_computation=on_true, false_computation=on_false
  e1 = f32[2] get-tuple-element(if), index=0
  e2 = f32[2] get-tuple-element(if), index=1
  ROOT res = (pred[], f32[2], f32[2]) tuple(pred.1,e1, e2)
}

ENTRY TestComputation {
  entry_param.1 = pred[] parameter(0)
  float_param = f32[2] parameter(1)
  entry_param = (pred[], f32[2], f32[2]) tuple(entry_param.1, float_param,
      float_param)
  ROOT while = (pred[], f32[2], f32[2]) while(entry_param),
      condition=cond.outer, body=body.outer
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  // Three copies materialize the read only entry parameter tuple elements at
  // loop init, plus one copy inside the loop for uses in the conditional.
  EXPECT_EQ(CountCopies(*module), 4);
}

TEST_F(CopyInsertionTest, ConditionalBranchMustCopy1) {
  const std::string& hlo_string = R"(
HloModule TestModule

 branch_0_comp.5.clone {
 %parameter.0 = (s32[2]) parameter(0)
 %get-tuple-element = s32[2] get-tuple-element(%parameter.0),
     index=0
 %negate = s32[2] negate(%get-tuple-element)
 %copy = s32[2] copy(%negate)
 ROOT tuple.5 = (s32[2]) tuple(%copy)
 }

 branch_1_comp.12.clone {
  %parameter.4 = (s32[2]) parameter(0)
  %get-tuple-element.5 = s32[2] get-tuple-element(%parameter.4),
      index=0
  %copy.1 = s32[2] copy(%get-tuple-element.5)
  ROOT tuple.6 = (s32[2]) tuple(%copy.1)
 }

ENTRY TestComputation {
  %parameter.1 = s32[] parameter(0)
  %parameter.2 = s32[2] parameter(1)
  %parameter.3 = s32[2] parameter(2)
  %tuple.1 = (s32[2]) tuple(%parameter.3)
  %tuple.3 = (s32[2]) tuple(%parameter.2)
  %conditional.18 = (s32[2]) conditional(%parameter.1,
      %tuple.1, %tuple.3),
      branch_computations={%branch_0_comp.5.clone,
                          %branch_1_comp.12.clone}
  %gte.1 = s32[2] get-tuple-element(conditional.18), index=0
  ROOT tuple.4 = (s32[2],s32[2]) tuple(parameter.2, gte.1)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(3) << module->ToString();
  // The copy.1 must be kept due to modification in the other branch.
  auto conditional18 = FindInstruction(module.get(), "conditional.18");
  CHECK_NE(conditional18, nullptr);
  auto tuple6 = conditional18->branch_computation(1)->root_instruction();
  CHECK_EQ(tuple6->opcode(), HloOpcode::kTuple);
  auto copy1 = tuple6->operand(0);
  CHECK_EQ(copy1->opcode(), HloOpcode::kCopy);
}

TEST_F(CopyInsertionTest, ConditionalBranchMustCopy2) {
  const std::string& hlo_string = R"(
HloModule TestModule

 branch_0_comp.5.clone {
 %parameter.0 = (s32[2]) parameter(0)
 %get-tuple-element = s32[2] get-tuple-element(%parameter.0), index=0
 %negate = s32[2] negate(%get-tuple-element)
 %copy = s32[2] copy(%negate)
 ROOT tuple.5 = (s32[2]) tuple(%copy)
 }

 branch_1_comp.12.clone {
  %parameter.4 = (s32[2]) parameter(0)
  %get-tuple-element.5 = s32[2] get-tuple-element(%parameter.4),
      index=0
  %copy.1 = s32[2] copy(%get-tuple-element.5)
  %constant.1 = s32[] constant(0)
  %broadcast.6 = s32[2] broadcast(constant.1), dimensions={}
  dynamic-update-slice.5 = s32[2] dynamic-update-slice(%copy.1,
      %broadcast.6, %constant.1)
  %add.1 = s32[2] add(dynamic-update-slice.5, %copy.1)
  ROOT tuple.6 = (s32[2]) tuple(%add.1)
 }

ENTRY TestComputation {
  %parameter.1 = s32[] parameter(0)
  %parameter.2 = s32[2] parameter(1)
  %parameter.3 = s32[2] parameter(2)
  %tuple.1 = (s32[2]) tuple(%parameter.3)
  %tuple.3 = (s32[2]) tuple(%parameter.2)
  %conditional.18 = (s32[2]) conditional(%parameter.1,
      %tuple.1, %tuple.3), branch_computations={%branch_0_comp.5.clone,
          %branch_1_comp.12.clone}
  %gte.1 = s32[2] get-tuple-element(conditional.18), index=0
  ROOT tuple.4 = (s32[2],s32[2]) tuple(parameter.2, gte.1)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  // The copy.1 must be kept due to modification in the other branch.
  auto conditional18 = FindInstruction(module.get(), "conditional.18");
  CHECK_NE(conditional18, nullptr);
  auto tuple6 = conditional18->branch_computation(1)->root_instruction();
  CHECK_EQ(tuple6->opcode(), HloOpcode::kTuple);
  auto add1 = tuple6->operand(0);
  CHECK_EQ(add1->opcode(), HloOpcode::kAdd);
  auto dus = add1->operand(0);
  auto copy1 = dus->operand(0);
  CHECK_EQ(copy1->opcode(), HloOpcode::kCopy);
}

TEST_F(CopyInsertionTest, ConditionalBranchMustCopy3) {
  const std::string& hlo_string = R"(
HloModule primitive_computation_cond.19
%branch_0_comp.5.clone (parameter.0: (s32[2])) -> (s32[2]) {
  %parameter.0 = (s32[2]) parameter(0)
  %get-tuple-element = s32[2] get-tuple-element(%parameter.0),
      index=0
  %negate = s32[2] negate(%get-tuple-element)
  %copy = s32[2] copy(%negate)
  ROOT %tuple.5 = (s32[2]) tuple(%copy)
}

%branch_1_comp.12.clone (parameter.4: (s32[2])) -> (s32[2]) {
  %parameter.4 = (s32[2]) parameter(0)
  %get-tuple-element.5 = s32[2] get-tuple-element(%parameter.4), index=0
  %copy.1 = s32[2] copy(%get-tuple-element.5)
  ROOT %tuple.6 = (s32[2]) tuple(%copy.1)
}

ENTRY %primitive_computation_cond.19 (parameter.1: s32[], parameter.2: s32[2],
    parameter.3: s32[2]) -> (s32[2]) {
  %parameter.1 = s32[] parameter(0)
  %parameter.3 = s32[2] parameter(2)
  %tuple.1 = (s32[2]) tuple(%parameter.3)
  %parameter.2 = s32[2] parameter(1)
  %tuple.3 = (s32[2]) tuple(%parameter.2)
  ROOT %conditional.18 = (s32[2]) conditional(%parameter.1, %tuple.1, %tuple.3),
          branch_computations={%branch_0_comp.5.clone,
                              %branch_1_comp.12.clone}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(3) << module->ToString();
  // The copy.1 must be kept b/c aliasing of parameter and root is not allowed.
  auto conditional18 = FindInstruction(module.get(), "conditional.18");
  CHECK_NE(conditional18, nullptr);
  auto tuple6 = conditional18->branch_computation(1)->root_instruction();
  CHECK_EQ(tuple6->opcode(), HloOpcode::kTuple);
  auto copy1 = tuple6->operand(0);
  CHECK_EQ(copy1->opcode(), HloOpcode::kCopy);
}

TEST_F(CopyInsertionTest, ConditionalBranchDoNotCopy1) {
  const std::string& hlo_string = R"(
HloModule TestModule

 branch_0_comp.5.clone {
 %parameter.0 = (s32[2]) parameter(0)
 %get-tuple-element = s32[2] get-tuple-element(%parameter.0),
     index=0
 %negate = s32[2] negate(%get-tuple-element)
 %copy = s32[2] copy(%negate)
 ROOT tuple.5 = (s32[2]) tuple(%copy)
 }

 branch_1_comp.12.clone {
  %parameter.4 = (s32[2]) parameter(0)
  %get-tuple-element.5 = s32[2] get-tuple-element(%parameter.4),
      index=0
  %copy.1 = s32[2] copy(%get-tuple-element.5)
  ROOT tuple.6 = (s32[2]) tuple(%copy.1)
 }

ENTRY TestComputation {
  %parameter.1 = s32[] parameter(0)
  %parameter.2 = s32[2] parameter(1)
  %parameter.3 = s32[2] parameter(2)
  %tuple.1 = (s32[2]) tuple(%parameter.3)
  %tuple.3 = (s32[2]) tuple(%parameter.2)
  %conditional.18 = (s32[2]) conditional(%parameter.1,
      %tuple.1, %tuple.3), branch_computations={%branch_0_comp.5.clone,
          %branch_1_comp.12.clone}
  %gte.1 = s32[2] get-tuple-element(conditional.18), index=0
  ROOT tuple.4 = (s32[2],s32[2]) tuple(gte.1, gte.1)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(3) << module->ToString() << "\n";

  // The copy.1 must be kept due to modification in the other branch.
  auto conditional18 = FindInstruction(module.get(), "conditional.18");
  CHECK_NE(conditional18, nullptr);
  auto tuple6 = conditional18->branch_computation(1)->root_instruction();
  CHECK_EQ(tuple6->opcode(), HloOpcode::kParameter);
}

TEST_F(CopyInsertionTest, ConditionalWithMultiOutputFusion) {
  const std::string& hlo_string = R"(
HloModule TestModule

branch_0 {
  param_0 = f64[] parameter(0)
  negate.2 = f64[] negate(param_0)
  ROOT tuple = (f64[], f64[]) tuple(negate.2, negate.2)
}

fused_computation {
  param_0.1 = f64[] parameter(0)
  abs.2 = f64[] abs(param_0.1)
  negate.1 = f64[] negate(param_0.1)
  ROOT %tuple.2 = (f64[], f64[]) tuple(negate.1, abs.2)
}

branch_1 {
  param_0.2 = f64[] parameter(0)
  ROOT fusion = (f64[], f64[]) fusion(param_0.2), kind=kLoop,
      calls=%fused_computation
}

ENTRY main {
  pred.0 = s32[] parameter(0)
  param_1 = f64[] parameter(1)
  param_2 = f64[] parameter(2)
  ROOT conditional.0 = (f64[], f64[]) conditional(pred.0, param_1,
      f64[] param_2), branch_computations={%branch_0, %branch_1}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(3) << module->ToString();

  // `branch_0` returns the same result of `negate.2` twice. Normally the result
  // would be put into one buffer and tuple would return two pointers to the
  // same buffer.
  // `branch_1` returns two results of multi-output fusion that should be put
  // into different buffers.
  // One copy is inserted in `branch_0` to ensure that result are put into two
  // different buffers.
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("branch_0")), 1);

  EXPECT_EQ(CountCopies(*module->GetComputationWithName("branch_1")), 0);
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("main")), 0);
}

TEST_F(CopyInsertionTest, ConditionalWithVariadicReduce) {
  const std::string& hlo_string = R"(
HloModule TestModule

branch_0 {
  empty_tuple.0 = () parameter(0)
  c_0 = f64[] constant(0)
  ROOT tuple.3 = (f64[], f64[]) tuple(c_0, c_0)
}

fused_computation {
  param_0.1 = f64[] parameter(0)
  abs.2 = f64[] abs(param_0.1)
  negate.1 = f64[] negate(param_0.1)
  ROOT %tuple.2 = (f64[], f64[]) tuple(negate.1, abs.2)
}

reduce_region {
  param_0.0 = f64[] parameter(0)
  param_2.0 = f64[] parameter(2)
  add.1.0 = f64[] add(param_0.0, param_2.0)
  param_1.0 = f64[] parameter(1)
  param_3.0 = f64[] parameter(3)
  multiply.1.0 = f64[] multiply(param_1.0, param_3.0)
  ROOT tuple.0.0 = (f64[], f64[]) tuple(add.1.0, multiply.1.0)
}

branch_1 {
  c_0 = f64[] constant(0)
  param_0.1 = f64[128] parameter(0)
  ROOT reduce = (f64[], f64[]) reduce(param_0.1, param_0.1, c_0, c_0),
      dimensions={0}, to_apply=reduce_region
}

ENTRY main {
  pred.0 = s32[] parameter(0)
  empty_tuple = () tuple()
  param_2 = f64[128] parameter(1), sharding={replicated}
  ROOT conditional.0 = (f64[], f64[]) conditional(pred.0, empty_tuple,
      f64[128] param_2), branch_computations={%branch_0, %branch_1}
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(3) << module->ToString();

  // `branch_0` returns the same constant twice. Without copies it would return
  // pointers to read-only buffer for constant.
  // `branch_1` returns two results of a that should be put into different
  // buffers.
  // `conditional` needs to buffers for results, so the constant in `branch_0`
  // should be copied twice.
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("branch_0")), 2);
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("branch_1")), 0);
  EXPECT_EQ(CountCopies(*module->GetComputationWithName("main")), 0);
}

TEST_F(CopyInsertionTest, RootInstructionNotLast) {
  // This is a test for b/189219227. When the root instruction is scheduled not
  // as the last instruction, it still lives out. So, we make sure that the copy
  // after the root cannot be removed.
  const std::string& hlo_string = R"(
HloModule module, is_scheduled=true

body2 {
  p_body2 = (f32[2]) parameter(0)
  p_body2.1 = f32[2] get-tuple-element(p_body2), index=0
  add.3 = f32[2] add(p_body2.1, p_body2.1)
  ROOT root2 = (f32[2]) tuple(add.3)
}

condition2 {
  p_cond2 = (f32[2]) parameter(0)
  ROOT result = pred[] constant(true)
}

body {
  p_body = (f32[2]) parameter(0)
  p_body.1 = f32[2] get-tuple-element(p_body), index=0
  ROOT root = (f32[2]) tuple(p_body.1)
  copy = f32[2] copy(p_body.1)
  tuple = (f32[2]) tuple(copy)
  while.1 = (f32[2]) while(tuple), condition=condition2, body=body2
}

condition {
  p_cond = (f32[2]) parameter(0)
  ROOT result = pred[] constant(true)
}

ENTRY entry {
  const0 = f32[2] constant({1, 2})
  while_init = (f32[2]) tuple(const0)
  ROOT while.0 = (f32[2]) while(while_init), condition=condition, body=body
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.RemoveUnnecessaryCopies(module.get()));
  auto while_1 = FindInstruction(module.get(), "while.1");
  EXPECT_THAT(while_1, op::While(op::Tuple(op::Copy())));
}

// A view (a custom call colored `kViewColor` that addresses into its operand
// 0's buffer without storage of its own) is read by its readers, not at the
// view. With `view_color` set, copy removal counts those readers as uses of
// the viewed value: the loop carried stack's root copy protects the elementwise
// producer that would otherwise be merged into the stack's buffer between the
// view and its reader ($0 orders the reader after the producer). Without the
// option, or with the reader ordered before the producer, the copy is elided.
TEST_F(CopyInsertionTest, ViewReadersCountAsUsesOfTheViewedValue) {
  constexpr int64_t kViewColor = 5;
  constexpr absl::string_view kHloTemplate = R"(
HloModule view_readers, is_scheduled=true

cond {
  p = (s32[], f32[4,8], f32[1,8]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  n = s32[] constant(3)
  ROOT lt = pred[] compare(i, n), direction=LT
}

body {
  p = (s32[], f32[4,8], f32[1,8]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  stack = f32[4,8] get-tuple-element(p), index=1
  acc = f32[1,8] get-tuple-element(p), index=2
  c0 = s32[] constant(0)
  view = f32[1,8]{1,0:S(5)} custom-call(stack, i, c0), custom_call_target="view"
  one = f32[] constant(1)
  ones = f32[4,8] broadcast(one), dimensions={}
  $0
  acc_new = f32[1,8] add(acc, reader)
  one_s32 = s32[] constant(1)
  i_new = s32[] add(i, one_s32)
  copy = f32[4,8] copy(new_stack)
  ROOT t = (s32[], f32[4,8], f32[1,8]) tuple(i_new, copy, acc_new)
}

ENTRY entry {
  stack0 = f32[4,8] parameter(0)
  acc0 = f32[1,8] parameter(1)
  i0 = s32[] constant(0)
  init = (s32[], f32[4,8], f32[1,8]) tuple(i0, stack0, acc0)
  ROOT loop = (s32[], f32[4,8], f32[1,8]) while(init), condition=cond, body=body
}
)";
  constexpr absl::string_view kReaderAfterProducer =
      "new_stack = f32[4,8] add(stack, ones)\n"
      "  reader = f32[1,8] negate(view)";
  constexpr absl::string_view kReaderBeforeProducer =
      "reader = f32[1,8] negate(view)\n"
      "  new_stack = f32[4,8] add(stack, ones)";
  auto root_copy_survives =
      [&](absl::string_view order,
          std::optional<int64_t> view_color) -> absl::StatusOr<bool> {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(absl::Substitute(kHloTemplate, order)));
    CopyInsertion copy_insertion(&alias_info_,
                                 /*should_skip_removal=*/nullptr, view_color);
    ABSL_RETURN_IF_ERROR(copy_insertion.RemoveUnnecessaryCopies(module.get()));
    const HloInstruction* root =
        module->GetComputationWithName("body")->root_instruction();
    return root->operand(1)->opcode() == HloOpcode::kCopy;
  };
  EXPECT_THAT(root_copy_survives(kReaderAfterProducer, kViewColor),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(root_copy_survives(kReaderAfterProducer, std::nullopt),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(root_copy_survives(kReaderBeforeProducer, kViewColor),
              absl_testing::IsOkAndHolds(false));
}

// A view colored user that writes through the view (an in place op aliasing
// its output onto the view operand) is a reader at its own position, not a
// forwarder: the copies copy insertion places around it are elided exactly
// as without a view color, and the in place writer lands in the viewed
// buffer.
TEST_F(CopyInsertionTest, ViewWriterIsNotForwardedAsAView) {
  constexpr int64_t kViewColor = 5;
  constexpr absl::string_view kHlo = R"(
HloModule view_writer, is_scheduled=true

ENTRY entry {
  base = f32[4,8] parameter(0)
  update = f32[1,8] parameter(1)
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  view = f32[1,8]{1,0:S(5)} custom-call(base, c1, c0), custom_call_target="view"
  view_copy = f32[1,8]{1,0:S(5)} copy(view)
  writer = f32[1,8]{1,0:S(5)} custom-call(view_copy, update), custom_call_target="write_through_view", output_to_operand_aliasing={{}: (0, {})}
  base_copy = f32[4,8] copy(base)
  ROOT dus = f32[4,8] dynamic-update-slice(base_copy, writer, c1, c0)
}
)";
  for (std::optional<int64_t> view_color :
       {std::optional<int64_t>(kViewColor), std::optional<int64_t>()}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(kHlo));
    CopyInsertion copy_insertion(&alias_info_,
                                 /*should_skip_removal=*/nullptr, view_color);
    ASSERT_OK(copy_insertion.RemoveUnnecessaryCopies(module.get()));
    const HloInstruction* dus = module->entry_computation()->root_instruction();
    EXPECT_EQ(dus->operand(0)->name(), "base")
        << "view color " << view_color.value_or(-1) << ":\n"
        << module->ToString();
    EXPECT_EQ(dus->operand(1)->operand(0)->name(), "view")
        << "view color " << view_color.value_or(-1) << ":\n"
        << module->ToString();
  }
}

// The synthesized view uses are seeded from the viewed value only. A view's
// own readers are already its dataflow uses (through its bitcast position),
// so walking the view's view colored bitcast again would list every reader a
// second time and inflate the region analysis use counts.
TEST_F(CopyInsertionTest, ViewReadersAreListedOncePerValue) {
  constexpr int64_t kViewColor = 5;
  constexpr absl::string_view kHlo = R"(
HloModule view_readers_once, is_scheduled=true

ENTRY entry {
  stack = f32[4,8] parameter(0)
  i = s32[] parameter(1)
  c0 = s32[] constant(0)
  view = f32[1,8]{1,0:S(5)} custom-call(stack, i, c0), custom_call_target="view"
  row = f32[8]{0:S(5)} bitcast(view)
  reader = f32[8] negate(row)
  other = f32[8] exponential(row)
  ROOT t = (f32[8], f32[8]) tuple(reader, other)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  DependencyHloOrdering ordering(module.get());
  CopyRemover remover(*module, *alias_analysis, &alias_info_, &ordering,
                      /*execution_threads=*/{}, kViewColor);
  // One "<id> <name>, uses: ..." line per value in CopyRemover::ToString.
  auto uses_line_of = [&](absl::string_view name) -> std::string {
    for (absl::string_view line : absl::StrSplit(remover.ToString(), '\n')) {
      if (absl::StrContains(line, absl::StrCat(" ", name, ">, uses: "))) {
        return std::string(line);
      }
    }
    return "";
  };
  auto count = [](absl::string_view haystack, absl::string_view needle) {
    int n = 0;
    for (size_t pos = haystack.find(needle); pos != absl::string_view::npos;
         pos = haystack.find(needle, pos + needle.size())) {
      ++n;
    }
    return n;
  };
  const std::string stack_uses = uses_line_of("stack");
  const std::string view_uses = uses_line_of("view");
  ASSERT_FALSE(stack_uses.empty()) << remover.ToString();
  ASSERT_FALSE(view_uses.empty()) << remover.ToString();
  for (absl::string_view reader : {"reader, operand 0", "other, operand 0"}) {
    EXPECT_EQ(count(stack_uses, reader), 1) << stack_uses;
    EXPECT_EQ(count(view_uses, reader), 1) << view_uses;
  }
}

TEST_F(CopyInsertionTest, InPlaceCollectivePermuteCopy) {
  absl::string_view hlo_string = R"(
HloModule hlo_runner_test_0.1
ENTRY hlo_runner_test_0.1 {
    replica_id = u32[] replica-id()
    broadcast.0 = u32[2,8,128] broadcast(replica_id), dimensions={}
    constant.1 = u32[] constant(1000)
    broadcast.1 = u32[2,8,128] broadcast(constant.1), dimensions={}
    broadcast.2 = u32[4,8,128] broadcast(constant.1), dimensions={}
    constant.2 = s32[] constant(0)
    constant.3 = s32[] constant(1)
    tuple.input = (u32[2,8,128], u32[2,8,128]) tuple(broadcast.0, broadcast.0)
    tuple.output = (u32[2,8,128], u32[4,8,128]) tuple(broadcast.1, broadcast.2)
    tuple.2 = (s32[], s32[], s32[]) tuple(constant.2, constant.2, constant.2)
    tuple.3 = (s32[], s32[], s32[]) tuple(constant.3, constant.2, constant.2)
    tuple.4 = ((s32[], s32[], s32[]), (s32[], s32[], s32[])) tuple(tuple.2,
        tuple.3)
    constant.4 = s32[] constant(2)
    tuple.5 = (s32[], s32[], s32[]) tuple(constant.4, constant.2, constant.2)
    tuple.6 = ((s32[], s32[], s32[]), (s32[], s32[], s32[])) tuple(tuple.2,
        tuple.5)
    tuple.7 = ((s32[], s32[], s32[]), (s32[], s32[], s32[])) tuple(tuple.2,
        tuple.2)
    tuple.8 = (((s32[], s32[], s32[]), (s32[], s32[], s32[])),
        ((s32[], s32[], s32[]), (s32[], s32[], s32[]))) tuple(tuple.4, tuple.7)
    tuple.9 = (((s32[], s32[], s32[]), (s32[], s32[], s32[])),
        ((s32[], s32[], s32[]), (s32[], s32[], s32[]))) tuple(tuple.4, tuple.6)
    tuple.10 = (((s32[], s32[], s32[]), (s32[], s32[], s32[])),
        ((s32[], s32[], s32[]), (s32[], s32[], s32[]))) tuple(tuple.4, tuple.7)
    collective-permute.0 = (u32[2,8,128], u32[4,8,128]) collective-permute(
        tuple.input, tuple.output, tuple.8, tuple.9),
            source_target_pairs={{0,1},{1,2},{2,3},{3,0},{0,3},{3,2},{2,1},{1,0}},
            slice_sizes={{1,8,128},{1,8,128},{2,8,128},{2,8,128}}
    collective-permute.1 = (u32[2,8,128], u32[4,8,128]) collective-permute(
        tuple.input, tuple.output, tuple.8, tuple.10),
            source_target_pairs={{0,1},{1,2},{2,3},{3,0},{0,3},{3,2},{2,1},{1,0}},
            slice_sizes={{1,8,128},{1,8,128},{2,8,128},{2,8,128}}
    ROOT tuple = ((u32[2,8,128], u32[4,8,128]),
        (u32[2,8,128], u32[4,8,128])) tuple(collective-permute.0,
            collective-permute.1)
  }
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  EXPECT_EQ(CountCopies(*module), 4);
}

TEST_F(CopyInsertionTest, KeepCopyOfBroadcast) {
  absl::string_view hlo_string = R"(
HloModule Module

ENTRY main {
  param = f32[128,1,128] parameter(0)
  negate = f32[128,1,128] negate(param)
  constant.1 = f32[] constant(0)
  broadcast.6 = f32[128,1,128] broadcast(constant.1), dimensions={}
  broadcast.7 = f32[128,1,128] broadcast(constant.1), dimensions={}
  constant.3 = s32[] constant(0)
  dynamic-update-slice.5 = f32[128,1,128] dynamic-update-slice(broadcast.6,
      broadcast.7, constant.3, constant.3, constant.3)
  add1 = f32[128,1,128] add(dynamic-update-slice.5, dynamic-update-slice.5)
  dynamic-update-slice.4 = f32[128,1,128] dynamic-update-slice(broadcast.6,
      broadcast.7, constant.3, constant.3, constant.3)
  add2 = f32[128,1,128] add(dynamic-update-slice.4, dynamic-update-slice.4)
  tuple = (f32[128,1,128], f32[128,1,128]) tuple(add1, add2)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  EXPECT_EQ(CountCopies(*module), 2);
}

TEST_F(CopyInsertionTest, CustomCallAliasingCopyInsertedAliasedParam) {
  // The custom call specifies aliasing for an operand that is an input to the
  // computation, but it does not own that buffer so a precautionary copy
  // must be inserted.
  const char* const kModuleString = R"(
HloModule xla_computation_f

ENTRY xla_computation_f {
  parameter.1 = f32[2,3,4,5] parameter(0)
  parameter.2 = f32[2,3,4,5] parameter(1)
  ROOT custom-call = f32[2,3,4,5] custom-call(parameter.1, parameter.2),
                    custom_call_target="dm_softmax",
                    operand_layout_constraints={f32[2,3,4,5], f32[2,3,4,5]},
                    output_to_operand_aliasing={{}: (0, {})}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  InsertCopies(module.get());
  HloInstruction* custom_call = module->entry_computation()->root_instruction();
  EXPECT_THAT(custom_call->operand(0), op::Copy(op::Parameter(0)));
}

TEST_F(CopyInsertionTest, CustomCallAliasingCopyInsertedAliasedReuse) {
  // The custom call specifies aliasing for an operand that is later re-used
  // by a different instruction (add.2) A copy must be inserted so the correct
  // HloValue is passed to the add, and not the result of the aliased call.
  const char* const kModuleString = R"(
HloModule xla_computation_f

ENTRY xla_computation_f {
  parameter.1 = f32[2,3,4,5] parameter(0)
  parameter.2 = f32[2,3,4,5] parameter(1)
  add.1 = f32[2,3,4,5] add(parameter.1, parameter.2)
  custom-call = f32[2,3,4,5] custom-call(add.1, parameter.2),
                custom_call_target="dm_softmax",
                operand_layout_constraints={f32[2,3,4,5], f32[2,3,4,5]},
                output_to_operand_aliasing={{}: (0, {})}
  ROOT add.2 = f32[2,3,4,5] add(custom-call, add.1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  InsertCopies(module.get());
  HloInstruction* custom_call = FindInstruction(module.get(), "custom-call");
  CHECK_NE(custom_call, nullptr);
  EXPECT_THAT(custom_call->operand(0), op::Copy(op::Add()));
}

TEST_F(CopyInsertionTest, CustomCallAliasingCopyRemoved) {
  // This custom call aliases an intermediate result, and the value is never
  // reused. There is no need for a copy.
  const char* const kModuleString = R"(
HloModule xla_computation_f__1
ENTRY xla_computation_f {
  parameter.1 = f32[2,3,4,5] parameter(0)
  parameter.2 = f32[2,3,4,5] parameter(1)
  add = f32[2,3,4,5] add(parameter.1, parameter.2)
  ROOT custom-call = f32[2,3,4,5] custom-call(add, parameter.2),
                    custom_call_target="dm_softmax",
                    operand_layout_constraints={f32[2,3,4,5], f32[2,3,4,5]},
                    output_to_operand_aliasing={{}: (0, {})}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  InsertCopies(module.get());
  HloInstruction* custom_call = module->entry_computation()->root_instruction();
  EXPECT_THAT(custom_call->operand(0), op::Add());
}

TEST_F(CopyInsertionTest, ReverseInConditional) {
  const char* const kModuleString = R"(
HloModule jit_f.0

%region_0.4 (Arg_.5: u8[300,451,3]) -> (u8[300,451,3]) {
  %Arg_.5 = u8[300,451,3] parameter(0)
  ROOT %tuple = (u8[300,451,3]) tuple(%Arg_.5)
}

%region_1.9 (Arg_.10: u8[300,451,3]) -> (u8[300,451,3]) {
  %Arg_.10 = u8[300,451,3] parameter(0)
  %reverse = u8[300,451,3] reverse(%Arg_.10),
      dimensions={0}
  ROOT %tuple.1 = (u8[300,451,3]) tuple(%reverse)
}

ENTRY %main.13 (Arg_0.1: pred[], Arg_1.2: u8[300,451,3]) -> u8[300,451,3] {
  %Arg_0.1 = pred[] parameter(0)
  %convert.3 = s32[] convert(%Arg_0.1)
  %Arg_1.2 = u8[300,451,3] parameter(1)
  %conditional.12.clone = (u8[300,451,3]) conditional(%convert.3, %Arg_1.2,
      %Arg_1.2),
      branch_computations={%region_0.4,
      %region_1.9}
  ROOT %get-tuple-element = u8[300,451,3] get-tuple-element(%conditional.12.clone),
      index=0
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();
  HloInstruction* reverse = FindInstruction(module.get(), "reverse");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  EXPECT_NE(&alias_analysis->GetUniqueBufferAt(reverse),
            &alias_analysis->GetUniqueBufferAt(reverse->operand(0)));
  EXPECT_THAT(reverse->parent()->root_instruction()->operand(0),
              op::Copy(op::Reverse()));
}

TEST_F(CopyInsertionTest, InputOutputAliasCopy) {
  const char* const kModuleString = R"(
HloModule main_tf2xla.11, input_output_alias={ {0}: (0, {1}, may-alias) }

ENTRY %main_tf2xla.11 (arg_tuple.1: (f32[], f32[])) -> (f32[], f32[]) {
ROOT %arg_tuple.1 = (f32[], f32[]) parameter(0),
    parameter_replication={false,false}, sharding={{replicated}, {replicated}}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();
}

TEST_F(CopyInsertionTest, AddControlDependencyForInputOutputAlias) {
  const char* const kModuleString = R"(
HloModule test, input_output_alias={ {0}: (0, {}, may-alias), {1}: (1, {},
    may-alias) }

ENTRY test {
  x = f32[3] parameter(0)
  y = f32[3] parameter(1)
  add = f32[3] add(x, y)
  mul = f32[3] multiply(x, y)
  ROOT result = (f32[3], f32[3]) tuple(add, mul)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  EXPECT_EQ(CountCopies(*module), 1);
  EXPECT_EQ(CountControlEdges(*module), 2);

  HloInstruction* add_instr = FindInstruction(module.get(), HloOpcode::kAdd);
  HloInstruction* mul_instr =
      FindInstruction(module.get(), HloOpcode::kMultiply);
  HloInstruction* copy_instr = FindInstruction(module.get(), HloOpcode::kCopy);
  EXPECT_TRUE(add_instr->control_predecessors()[0] == mul_instr);
  EXPECT_TRUE(copy_instr->control_predecessors()[0] == add_instr);
}

TEST_F(CopyInsertionTest, SpecialCaseCopiesValueAtAliasedAndUnaliasedOutput) {
  // The same value is live out at index {0} and at the aliased index {1}. The
  // aliased index keeps the value and the other index is copied.
  const char* const kModuleString = R"hlo(
HloModule test, input_output_alias={ {1}: (0, {}, may-alias) }

ENTRY test {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  sub = f32[] subtract(p1, p1)
  ROOT root = (f32[], f32[]) tuple(sub, sub)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_OK(copy_insertion.AddSpecialCaseCopies(module.get()));
  EXPECT_EQ(CountCopies(*module), 1);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Tuple(op::Copy(op::GetTupleElement()), op::GetTupleElement()));
}

TEST_F(CopyInsertionTest, SpecialCaseCopiesValueAtTwoAliasedOutputs) {
  // The same value is live out at indices {0} and {1}, which are aliased to
  // different parameters. Index {0} is copied and index {1} keeps the value.
  const char* const kModuleString = R"hlo(
HloModule test, input_output_alias={ {0}: (0, {}, may-alias), {1}: (1, {}, may-alias) }

ENTRY test {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  p2 = f32[] parameter(2)
  sub = f32[] subtract(p2, p2)
  ROOT root = (f32[], f32[]) tuple(sub, sub)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_OK(copy_insertion.AddSpecialCaseCopies(module.get()));
  EXPECT_EQ(CountCopies(*module), 1);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Tuple(op::Copy(op::GetTupleElement()), op::GetTupleElement()));
}

TEST_F(CopyInsertionTest, SpecialCaseCopiesValueAtThreeAliasedOutputs) {
  // The same value is live out at index {0} and at indices {1} and {2}, which
  // are aliased to different parameters. Each aliased index owns its
  // parameter's buffer, so at most one index may keep the value.
  const char* const kModuleString = R"hlo(
HloModule test, input_output_alias={ {1}: (0, {}, may-alias), {2}: (1, {}, may-alias) }

ENTRY test {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  p2 = f32[] parameter(2)
  sub = f32[] subtract(p2, p2)
  ROOT root = (f32[], f32[], f32[]) tuple(sub, sub, sub)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_OK(copy_insertion.AddSpecialCaseCopies(module.get()));
  EXPECT_EQ(CountCopies(*module), 2);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      op::Tuple(op::Copy(op::GetTupleElement()),
                op::Copy(op::GetTupleElement()), op::GetTupleElement()));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  std::vector<const HloBuffer*> buffers;
  for (int64_t i = 0; i < 3; ++i) {
    std::vector<const HloBuffer*> buffers_at_index =
        alias_analysis->ComputeBuffersAt(root, {i});
    ASSERT_EQ(buffers_at_index.size(), 1);
    buffers.push_back(buffers_at_index[0]);
  }
  EXPECT_NE(buffers[0], buffers[1]);
  EXPECT_NE(buffers[0], buffers[2]);
  EXPECT_NE(buffers[1], buffers[2]);
}

TEST_F(CopyInsertionTest, AsyncCallDUSNoCopy) {
  const char* const kModuleString = R"(
HloModule async_call

%called_computation {
  %out_param = s32[1024] parameter(1)
  %input = s32[1024] parameter(0)
  %size = s32[] constant(256)
  %index = s32[] custom-call(), custom_call_target="Baz"
  %start = s32[] multiply(%size, %index)
  %input2 = s32[256] dynamic-slice(%input, %start), dynamic_slice_sizes={256}
  %output = s32[256] add(%input2, %input2)
  ROOT %output2 = s32[1024] dynamic-update-slice(%out_param, %output, %start)
}, execution_thread="foobar"

%async_wrapped {
  %async_param = s32[1024] parameter(0)
  %async_param.1 = s32[1024] parameter(1)
  ROOT %call = s32[1024] call(%async_param, %async_param.1),
      to_apply=%called_computation
}, execution_thread="foobar"

ENTRY %main {
  %input.1 = s32[1024] parameter(0)
  %buf = s32[1024] custom-call(), custom_call_target="AllocateBuffer"
  %async-start = ((s32[1024], s32[1024]), s32[1024],
      u32[]) async-start(%input.1, %buf),
          async_execution_thread="foobar", calls=%async_wrapped
  ROOT %async-done = s32[1024] async-done(%async-start),
      async_execution_thread="foobar", calls=%async_wrapped
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get(), {"foobar"}).status());
  VLOG(2) << module->ToString();
  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(CopyInsertionTest, AsyncCallDUSCopy) {
  const char* const kModuleString = R"(
HloModule async_call

%called_computation {
  %out_param = s32[1024] parameter(1)
  %input = s32[1024] parameter(0)
  %size = s32[] constant(256)
  %index = s32[] custom-call(), custom_call_target="Baz"
  %start = s32[] multiply(%size, %index)
  %input2 = s32[256] dynamic-slice(%input, %start), dynamic_slice_sizes={256}
  %output = s32[256] add(%input2, %input2)
  ROOT %output2 = s32[1024] dynamic-update-slice(%out_param, %output, %start)
}, execution_thread="foobar"

%async_wrapped {
  %async_param = s32[1024] parameter(0)
  %async_param.1 = s32[1024] parameter(1)
  ROOT %call = s32[1024] call(%async_param, %async_param.1),
      to_apply=%called_computation
}, execution_thread="foobar"

ENTRY %main {
  %input.1 = s32[1024] parameter(0)
  %input.2 = s32[1024] parameter(1)
  %async-start = ((s32[1024], s32[1024]), s32[1024],
      u32[]) async-start(%input.1, %input.2),
          async_execution_thread="foobar", calls=%async_wrapped
  ROOT %async-done = s32[1024] async-done(%async-start),
      async_execution_thread="foobar", calls=%async_wrapped
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get(), {"foobar"}).status());
  VLOG(2) << module->ToString();
  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(CopyInsertionTest, AsyncUpdateChainCrashReproducer) {
  const char* const kModuleString = R"(
HloModule Module

async_wrapped_computation {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  add = f32[16] add(p0, p1)
  ROOT tuple = (f32[16]) tuple(add)
}

ENTRY main {
  tc_operand0 = f32[16] parameter(0)
  tc_operand1 = f32[16] parameter(1)

  // async-start only binds tc_operand0 (subset!). Aliases both logical parameters.
  async_start = ((f32[16]), (), s32[]) async-start(tc_operand0),
    calls=async_wrapped_computation, async_execution_thread="sparsecore",
    output_to_operand_aliasing={{1, 0}: (0, {})}

  // async-update binds tc_operand1 (late binding!)
  async_update = ((f32[16], f32[16]), (f32[16])) async-update(async_start, tc_operand1)

  ROOT async_done = (f32[16]) async-done(async_update)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
}

TEST_F(CopyInsertionTest, AsyncUpdateMultipleOperands) {
  const char* const kModuleString = R"(
HloModule Module

async_wrapped_computation {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT cc = f32[16] custom-call(p0, p1), custom_call_target="foo", output_to_operand_aliasing={{}: (1, {})}
}

ENTRY main {
  constant = f32[16] constant(1.0)
  tc_operand1 = f32[16] parameter(0)

  async_start = ((), (), s32[]) async-start(),
    calls=async_wrapped_computation, async_execution_thread="sparsecore"

  async_update = ((f32[16], f32[16]), f32[16]) async-update(async_start, constant, tc_operand1)

  ROOT async_done = f32[16] async-done(async_update)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  EXPECT_GE(CountCopies(*module), 1);
}

TEST_F(CopyInsertionTest, AsyncUpdateIncrementalBinding) {
  const char* const kModuleString = R"(
HloModule Module

async_wrapped_computation {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT cc = f32[16] custom-call(p0, p1), custom_call_target="foo", output_to_operand_aliasing={{}: (1, {})}
}

ENTRY main {
  constant = f32[16] constant(1.0)
  tc_operand1 = f32[16] parameter(0)

  async_start = ((), (), s32[]) async-start(),
    calls=async_wrapped_computation, async_execution_thread="sparsecore"

  async_update.0 = ((f32[16]), (), s32[]) async-update(async_start, constant)
  async_update.1 = ((f32[16], f32[16]), f32[16]) async-update(async_update.0, tc_operand1)

  ROOT async_done = f32[16] async-done(async_update.1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  EXPECT_GE(CountCopies(*module), 1);
}

TEST_F(CopyInsertionTest, AsyncUpdateForwardedOperand) {
  const char* const kModuleString = R"(
HloModule Module

async_wrapped_computation {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  ROOT cc = f32[16] custom-call(p0, p1), custom_call_target="foo", output_to_operand_aliasing={{}: (0, {})}
}

ENTRY main {
  tc_operand0 = f32[16] parameter(0)
  constant = f32[16] constant(1.0)

  async_start = ((), (), s32[]) async-start(),
    calls=async_wrapped_computation, async_execution_thread="sparsecore"

  async_update.0 = ((f32[16]), (), s32[]) async-update(async_start, tc_operand0)
  async_update.1 = ((f32[16], f32[16]), f32[16]) async-update(async_update.0, constant)

  ROOT async_done = f32[16] async-done(async_update.1)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  EXPECT_GE(CountCopies(*module), 1);
}

TEST_F(CopyInsertionTest,
       RegionAnalysisDoesNotAddUnnecessaryCopyOfInputTupleElements) {
  const char* const kModuleString = R"(
HloModule while_aliasing, input_output_alias={ {0}: (0, {},
    may-alias), {1}: (1, {}, may-alias), {2}: (2, {}, may-alias) }

add {
  param_0 = f32[1,128] parameter(0)
  param_1 = f32[1,128] parameter(1)
  ROOT add = f32[1,128] add(param_0, param_1)
}

condition {
  input_tuple = (f32[1,128], f32[1,128], pred[]) parameter(0)
  ROOT cond = pred[] get-tuple-element(input_tuple), index=2
}

body {
  input_tuple = (f32[1,128], f32[1,128], pred[]) parameter(0)
  param_0 = f32[1,128] get-tuple-element(input_tuple), index=0
  param_1 = f32[1,128] get-tuple-element(input_tuple), index=1
  cond = pred[] get-tuple-element(input_tuple), index=2
  add = f32[1,128] add(param_0, param_1)
  c0 = f32[] constant(0)
  splat_c0 = f32[1,128] broadcast(c0), dimensions={}
  ROOT output_tuple = (f32[1,128], f32[1,128], pred[]) tuple(add, splat_c0,
      cond)
}

ENTRY main {
  param_0 = f32[1,128] parameter(0)
  param_1 = f32[1,128] parameter(1)
  param_2 = pred[] parameter(2)
  tuple = (f32[1,128], f32[1,128], pred[]) tuple(param_0, param_1, param_2)
  ROOT while = (f32[1,128], f32[1,128], pred[]) while(tuple),
      condition=condition, body=body
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(3) << module->ToString();

  // Both params of add should not be copy
  auto add = FindInstruction(module.get(), "add.1");
  EXPECT_NE(add, nullptr);
  EXPECT_EQ(add->operand(0)->opcode(), HloOpcode::kGetTupleElement);
  EXPECT_EQ(add->operand(1)->opcode(), HloOpcode::kGetTupleElement);
}

TEST_F(CopyInsertionTest,
       RegionAnalysisDoesNotAddCopyForNonUpdateParameterOfDynamicSliceUpdate) {
  const char* const kModuleString = R"(
HloModule while_aliasing, input_output_alias={ {0}: (0, {},
    may-alias), {1}: (1, {}, may-alias), {2}: (2, {}, may-alias), {3}: (3, {},
        may-alias) }

fused_computation {
  param_0 = f32[4,2,128,512] parameter(0)
  param_1 = f32[2,128,512] parameter(1)
  bitcast.1 = f32[1,2,128,512] bitcast(param_1)
  param_2 = s32[] parameter(2)
  constant.1 = s32[] constant(0)
  compare.1 = pred[] compare(param_2, constant.1), direction=LT
  constant.2 = s32[] constant(4)
  add.1 = s32[] add(param_2, constant.2)
  select.1 = s32[] select(compare.1, add.1, param_2)
  ROOT dynamic-update-slice.73 = f32[4,2,128,512] dynamic-update-slice(param_0,
      bitcast.1, select.1, constant.1, constant.1, constant.1)
}

condition {
  input_tuple = (s32[], f32[2,128,512], f32[4,2,128,512], pred[]) parameter(0)
  ROOT cond = pred[] get-tuple-element(input_tuple), index=3
}

body {
  input_tuple = (s32[], f32[2,128,512], f32[4,2,128,512], pred[]) parameter(0)
  get-tuple-element.0 = s32[] get-tuple-element(input_tuple), index=0
  get-tuple-element.1 = f32[4,2,128,512] get-tuple-element(input_tuple), index=2
  get-tuple-element.2 = f32[2,128,512] get-tuple-element(input_tuple), index=1
  fusion = f32[4,2,128,512] fusion(get-tuple-element.1, get-tuple-element.2,
      get-tuple-element.0), kind=kLoop, calls=fused_computation
  cond = pred[] get-tuple-element(input_tuple), index=3
  c0 = f32[] constant(0)
  fusion.1 = f32[2,128,512] broadcast(c0), dimensions={}
  ROOT output_tuple = (s32[], f32[2,128,512], f32[4,2,128,512],
      pred[]) tuple(get-tuple-element.0, fusion.1, fusion, cond)
}

ENTRY main {
  param_0 = f32[2,128,512] parameter(0)
  param_1 = f32[4,2,128,512] parameter(1)
  param_2 = pred[] parameter(2)
  param_3 = s32[] parameter(3)
  tuple = (s32[], f32[2,128,512], f32[4,2,128,512], pred[]) tuple(param_3,
      param_0, param_1, param_2)
  ROOT while = (s32[], f32[2,128,512], f32[4,2,128,512], pred[]) while(tuple),
      condition=condition, body=body
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(3) << module->ToString();

  // The param 1 of fusion should not be a copy
  auto fusion = FindInstruction(module.get(), "fusion");
  EXPECT_NE(fusion, nullptr);
  EXPECT_EQ(fusion->operand(1)->opcode(), HloOpcode::kGetTupleElement);
}

TEST_F(CopyInsertionTest, RegionAnalysisNoCopyOfAddOutputInsideWhileBody) {
  const char* const kModuleString = R"(
HloModule while_aliasing
condition {
  input_tuple = (f32[1,128], f32[1,128], pred[]) parameter(0)
  ROOT cond = pred[] get-tuple-element(input_tuple), index=2
}

body {
  input_tuple = (f32[1,128], f32[1,128], pred[]) parameter(0)
  param_0 = f32[1,128] get-tuple-element(input_tuple), index=0
  param_1 = f32[1,128] get-tuple-element(input_tuple), index=1
  cond = pred[] get-tuple-element(input_tuple), index=2
  c0 = f32[] constant(0)
  splat_c0 = f32[1,128] broadcast(c0), dimensions={}
  add = f32[1,128] add(splat_c0, param_1)
  add_1 = f32[1,128] add(splat_c0, splat_c0)
  ROOT output_tuple = (f32[1,128], f32[1,128], pred[]) tuple(add, add_1, cond)
}

ENTRY main {
  param_0 = f32[1,128] parameter(0)
  param_1 = f32[1,128] parameter(1)
  param_2 = pred[] parameter(2)
  tuple = (f32[1,128], f32[1,128], pred[]) tuple(param_0, param_1, param_2)
  ROOT while = (f32[1,128], f32[1,128], pred[]) while(tuple),
      condition=condition, body=body
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(3) << module->ToString();

  auto root = FindInstruction(module.get(), "tuple.3");
  EXPECT_NE(root, nullptr);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(2)->opcode(), HloOpcode::kGetTupleElement);
}

TEST_F(CopyInsertionTest, DontInsertCopiesInAsyncComputation) {
  constexpr absl::string_view kModuleString = R"(
HloModule test

%async_computation {
  %param_0 = f32[10,32,512] parameter(0)
  %param_1 = f32[1,32,512] parameter(1)
  %param_2 = s32[] parameter(2)
  %param_3 = s32[] parameter(3)
  %param_4 = s32[] parameter(4)
  ROOT %dynamic-update-slice.1 = f32[10,32,512]
    dynamic-update-slice(%param_0, %param_1, %param_2, %param_3, %param_4)
}

ENTRY %main {
  %param.1 = (s32[], f32[32,512],
              f32[10,32,512]) parameter(0)
  %get-tuple-element.132 = f32[10,32,512] get-tuple-element(
    %param.1), index=2
  %get-tuple-element.131 = f32[32,512] get-tuple-element(
    %param.1), index=1
  %cosine.0 = f32[32,512] cosine(%get-tuple-element.131)
  %reshape.6 = f32[1,32,512] reshape(%cosine.0)
  %get-tuple-element.130 = s32[] get-tuple-element(%param.1), index=0
  %constant.49 = s32[] constant(0)
  %compare.13 = pred[] compare(
      %get-tuple-element.130, %constant.49), direction=LT
  %constant.50 = s32[] constant(10)
  %add.22 = s32[] add(%get-tuple-element.130, %constant.50)
  %select.6 = s32[] select(
      %compare.13, %add.22, %get-tuple-element.130)
  %dynamic-update-slice-start = (
    (f32[10,32,512], f32[1,32,512],
     s32[], s32[], s32[]),
     f32[10,32,512], u32[]) async-start(
      %get-tuple-element.132, %reshape.6, %select.6,
      %constant.49, %constant.49), calls=%async_computation
  ROOT %dynamic-update-slice-done = f32[10,32,512]
    async-done(%dynamic-update-slice-start), calls=%async_computation
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  LOG(INFO) << module->ToString();

  auto* async_computation = module->GetComputationWithName("async_computation");
  ASSERT_THAT(async_computation, NotNull());
  EXPECT_EQ(CountCopies(*async_computation), 0);

  auto* main_computation = module->GetComputationWithName("main");
  ASSERT_THAT(main_computation, NotNull());
  EXPECT_EQ(CountCopies(*main_computation), 1);
}

TEST_F(CopyInsertionTest, AsyncDUSInLoop) {
  constexpr absl::string_view kModuleString = R"(
HloModule module

async_wrapped {
  async_param.1 = s32[1024] parameter(0)
  async_param.2 = s32[256] parameter(1)
  async_param.3 = s32[] parameter(2)
  ROOT dus = s32[1024] dynamic-update-slice(async_param.1, async_param.2,
      async_param.3)
}

condition {
  input_tuple = (s32[1024], s32[256], s32[], pred[]) parameter(0)
  ROOT cond = pred[] get-tuple-element(input_tuple), index=3
}

body {
  input_tuple = (s32[1024], s32[256], s32[], pred[]) parameter(0)
  input.1 = s32[1024] get-tuple-element(input_tuple), index=0
  input.2 = s32[256] get-tuple-element(input_tuple), index=1
  input.3 = s32[] get-tuple-element(input_tuple), index=2
  input.4 = pred[] get-tuple-element(input_tuple), index=3
  async-start = ((s32[1024], s32[256], s32[]), s32[1024],
      u32[]) async-start(input.1, input.2, input.3), calls=%async_wrapped
  async-done = s32[1024] async-done(async-start), calls=async_wrapped
  ROOT tuple = (s32[1024], s32[256], s32[], pred[]) tuple(async-done, input.2,
      input.3, input.4)
}

ENTRY main {
  input.1 = s32[256] parameter(0)
  input.2 = s32[] parameter(1)
  input.3 = pred[] parameter(2)
  broadcast = s32[1024] broadcast(input.2), dimensions={}
  while_tuple = (s32[1024], s32[256], s32[], pred[]) tuple(broadcast, input.1,
      input.2, input.3)
  while = (s32[1024], s32[256], s32[], pred[]) while(while_tuple),
      condition=condition, body=body
  ROOT gte = s32[1024] get-tuple-element(while), index=0
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();
  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(CopyInsertionTest, PartiallyPipelinedAsyncRecv) {
  constexpr absl::string_view kModuleString = R"(
HloModule test, entry_computation_layout={()->f32[16]}, num_partitions=4

while_body {
  param = ((f32[16], u32[], token[])) parameter(0)
  prev_recv = (f32[16], u32[], token[]) get-tuple-element(param), index=0
  recv_done = (f32[16], token[]) recv-done(prev_recv), channel_id=1
  after_all = token[] after-all()
  recv = (f32[16], u32[], token[]) recv(after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
  ROOT tuple = ((f32[16], u32[], token[])) tuple(recv)
}

// Infinite loop to keep IR small.
while_condition {
  param = ((f32[16], u32[], token[])) parameter(0)
  ROOT infinite_loop = pred[] constant(true)
}

ENTRY main_spmd {
  after_all = token[] after-all()
  recv = (f32[16], u32[], token[]) recv(after_all), channel_id=1,
          frontend_attributes={
            _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
  init = ((f32[16], u32[], token[])) tuple(recv)
  while = ((f32[16], u32[], token[])) while(init),
          condition=while_condition, body=while_body
  recv_ctx = (f32[16], u32[], token[]) get-tuple-element(while), index=0
  recv_done = (f32[16], token[]) recv-done(recv_ctx), channel_id=1
  ROOT result = f32[16] get-tuple-element(recv_done), index=0
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);

  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();

  // All async start/end will be ordered so that all copies are removable.
  EXPECT_EQ(CountCopies(*module), 0);

  // Expect control dependency from recv-done to recv.
  HloComputation* while_body =
      hlo_query::FindComputation(module.get(), "while_body");
  HloInstruction* recv_done =
      hlo_query::FindInstruction(while_body, HloOpcode::kRecvDone);
  HloInstruction* recv =
      hlo_query::FindInstruction(while_body, HloOpcode::kRecv);
  EXPECT_THAT(recv->control_predecessors(), UnorderedElementsAre(recv_done));
}

TEST_F(CopyInsertionTest, PartiallyPipelinedAsyncRecvMultipleUses) {
  constexpr absl::string_view kModuleString = R"(
HloModule test, entry_computation_layout={(f32[16])->f32[16]},
    num_partitions=4

while_body {
  param = ((f32[16], u32[], token[]), f32[16]) parameter(0)
  prev_recv = (f32[16], u32[], token[]) get-tuple-element(param), index=0
  recv_done = (f32[16], token[]) recv-done(prev_recv), channel_id=1
  recv_data = f32[16] get-tuple-element(recv_done), index=0
  after_all = token[] after-all()
  recv = (f32[16], u32[], token[]) recv(after_all), channel_id=1,
      frontend_attributes={
        _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}

  // `recv_data` is again here, which extends it's live range.
  ROOT tuple = ((f32[16], u32[], token[]), f32[16]) tuple(recv,
      recv_data)
}

// Infinite loop to keep IR small.
while_condition {
  param = ((f32[16], u32[], token[]), f32[16]) parameter(0)
  ROOT infinite_loop = pred[] constant(true)
}

ENTRY main_spmd {
  data = f32[16] parameter(0)
  after_all = token[] after-all()
  recv = (f32[16], u32[], token[]) recv(after_all), channel_id=1,
      frontend_attributes={
        _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
  init = ((f32[16], u32[], token[]), f32[16]) tuple(recv, data)
  while = ((f32[16], u32[], token[]), f32[16]) while(init),
      condition=while_condition, body=while_body
  recv_ctx = (f32[16], u32[], token[]) get-tuple-element(while), index=0
  recv_done = (f32[16], token[]) recv-done(recv_ctx), channel_id=1
  ROOT result = f32[16] get-tuple-element(recv_done), index=0
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);

  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();

  // All async start/end will be ordered so that all copies, except for an extra
  // use of the recv result, are removable. Additionally, there will be one copy
  // leading into the loop.
  HloComputation* while_body =
      hlo_query::FindComputation(module.get(), "while_body");
  EXPECT_EQ(CountCopies(*module), 2);
  EXPECT_EQ(CountCopies(*while_body), 1);

  // Expect control dependency from recv-done to recv.
  HloInstruction* recv_done =
      hlo_query::FindInstruction(while_body, HloOpcode::kRecvDone);
  HloInstruction* recv =
      hlo_query::FindInstruction(while_body, HloOpcode::kRecv);
  HloInstruction* recv_done_copy =
      hlo_query::FindInstruction(while_body, HloOpcode::kCopy);
  EXPECT_THAT(recv_done_copy, op::Copy(op::GetTupleElement(recv_done)));
  EXPECT_THAT(recv->control_predecessors(),
              UnorderedElementsAre(recv_done, recv_done_copy));
}

TEST_F(CopyInsertionTest, PartiallyPipelinedAsyncSendMultipleUses) {
  constexpr absl::string_view kModuleString = R"(
HloModule test, entry_computation_layout={(f32[16])->f32[16]},
    num_partitions=4

while_body {
  param = ((f32[16], u32[], token[]), f32[16]) parameter(0)
  prev_send = (f32[16], u32[], token[]) get-tuple-element(param), index=0
  data = f32[16] get-tuple-element(param), index=1
  send_done = (f32[16], token[]) send-done(prev_send), channel_id=1
  after_all = token[] after-all()
  send = (f32[16], u32[], token[]) send(data, after_all), channel_id=1,
      frontend_attributes={
        _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}

  // `data` is used again here, which extends it's live range beyond `send`.
  ROOT tuple = ((f32[16], u32[], token[]), f32[16]) tuple(send, data)
}

// Infinite loop to keep IR small.
while_condition {
  param = ((f32[16], u32[], token[]), f32[16]) parameter(0)
  ROOT infinite_loop = pred[] constant(true)
}

ENTRY main_spmd {
  data0 = f32[16] parameter(0)
  data1 = f32[16] add(data0, data0)
  after_all = token[] after-all()
  send = (f32[16], u32[], token[]) send(data1, after_all), channel_id=1,
      frontend_attributes={
        _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}
  init = ((f32[16], u32[], token[]), f32[16]) tuple(send, data1)
  while = ((f32[16], u32[], token[]), f32[16]) while(init),
      condition=while_condition, body=while_body
  send_ctx = (f32[16], u32[], token[]) get-tuple-element(while), index=0
  send_done = (f32[16], token[]) send-done(send_ctx), channel_id=1
  ROOT data2 = f32[16] get-tuple-element(while), index=1
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);

  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();

  // All async start/end will be ordered so that all copies, except for an extra
  // use of the send operand, are removable. Additionally, there will be one
  // copy leading into the loop.
  EXPECT_EQ(CountCopies(*module), 2);

  // For While-body, check for a copy of the send operand and a control
  // dependency from send-done to the copy.
  HloComputation* while_body =
      hlo_query::FindComputation(module.get(), "while_body");
  HloInstruction* send_done =
      hlo_query::FindInstruction(while_body, HloOpcode::kSendDone);
  HloInstruction* send =
      hlo_query::FindInstruction(while_body, HloOpcode::kSend);
  HloInstruction* send_operand_copy =
      hlo_query::FindInstruction(while_body, HloOpcode::kCopy);
  EXPECT_THAT(send, op::Send(send_operand_copy, op::AfterAll()));
  EXPECT_THAT(send_operand_copy->control_predecessors(),
              UnorderedElementsAre(send_done));

  // For main, check for a copy of the send operand feeding into the loop and
  // no control dependency from send-done to the copy.
  HloComputation* main = hlo_query::FindComputation(module.get(), "main_spmd");
  HloInstruction* send_main =
      hlo_query::FindInstruction(main, HloOpcode::kSend);
  HloInstruction* send_main_operand_copy =
      hlo_query::FindInstruction(main, HloOpcode::kCopy);
  EXPECT_THAT(send_main, op::Send(send_main_operand_copy, op::AfterAll()));
  EXPECT_TRUE(send_main_operand_copy->control_predecessors().empty());
}

TEST_F(CopyInsertionTest, PartiallyPipelinedAsyncSendRecvPipelineParallelism) {
  constexpr absl::string_view kModuleString = R"(
HloModule test, entry_computation_layout={(f32[16])->f32[16]},
    num_partitions=4

while_body {
  param = ((f32[16], u32[], token[]), (f32[16], u32[], token[]),
      f32[16], f32[16]) parameter(0)

  prev_fwd = f32[16] get-tuple-element(param), index=3

  prev_send = (f32[16], u32[], token[]) get-tuple-element(param), index=0
  send_done = (f32[16], token[]) send-done(prev_send), channel_id=1
  prev_recv = (f32[16], u32[], token[]) get-tuple-element(param), index=1
  recv_done = (f32[16], token[]) recv-done(prev_recv), channel_id=2

  fwd = f32[16] get-tuple-element(recv_done), index=0

  after_all = token[] after-all()
  send = (f32[16], u32[], token[]) send(prev_fwd, after_all),
      channel_id=1,
      frontend_attributes={
        _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}
  recv = (f32[16], u32[], token[]) recv(after_all), channel_id=2,
      frontend_attributes={
        _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}

  // Both, the data that was sent and the data that was received are live
  // until the end of the while loop.
  ROOT tuple = ((f32[16], u32[], token[]), (f32[16], u32[], token[]),
      f32[16], f32[16]) tuple(send, recv, prev_fwd, fwd)
}

// Infinite loop to keep IR small.
while_condition {
  param = ((f32[16], u32[], token[]), (f32[16], u32[], token[]),
      f32[16], f32[16]) parameter(0)
  ROOT infinite_loop = pred[] constant(true)
}

ENTRY main_spmd {
  data = f32[16] parameter(0)
  after_all = token[] after-all()
  recv = (f32[16], u32[], token[]) recv(after_all), channel_id=1,
      frontend_attributes={
        _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}
  send = (f32[16], u32[], token[]) send(data, after_all), channel_id=2,
      frontend_attributes={
        _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}
  init = ((f32[16], u32[], token[]), (f32[16], u32[], token[]),
      f32[16], f32[16]) tuple(send, recv, data, data)
  while = ((f32[16], u32[], token[]), (f32[16], u32[], token[]),
      f32[16], f32[16]) while(init), condition=while_condition,
      body=while_body
  recv_ctx = (f32[16], u32[], token[]) get-tuple-element(while), index=0
  recv_done = (f32[16], token[]) recv-done(recv_ctx), channel_id=1
  send_ctx = (f32[16], u32[], token[]) get-tuple-element(while), index=0
  send_done = (f32[16], token[]) send-done(send_ctx), channel_id=2
  ROOT data_ = f32[16] get-tuple-element(recv_done), index=0
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);

  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();

  // All async start/end will be ordered so that all copies but two are
  // removable:
  // - The copy for the extra use of the send operand.
  // - The copy for the extra use of the recv result.
  // The copy removal heuristic fails on removing one data copy, so the total
  // number of copies in the while loop body is 3.
  HloComputation* while_body =
      hlo_query::FindComputation(module.get(), "while_body");
  EXPECT_EQ(CountCopies(*module), 6);
  EXPECT_EQ(CountCopies(*while_body), 3);

  // Expect control dependency from send-done to send.
  HloInstruction* send_done =
      hlo_query::FindInstruction(while_body, HloOpcode::kSendDone);
  HloInstruction* send =
      hlo_query::FindInstruction(while_body, HloOpcode::kSend);
  HloInstruction* send_operand_copy = send->mutable_operand(0);
  EXPECT_THAT(send_operand_copy, op::Copy());
  EXPECT_THAT(send, op::Send(send_operand_copy, op::AfterAll()));
  EXPECT_THAT(send_operand_copy->control_predecessors(),
              UnorderedElementsAre(send_done));

  // Expect control dependency from recv-done to recv.
  HloInstruction* recv_done =
      hlo_query::FindInstruction(while_body, HloOpcode::kRecvDone);
  HloInstruction* recv =
      hlo_query::FindInstruction(while_body, HloOpcode::kRecv);
  HloInstruction* recv_done_copy = *absl::c_find_if(
      recv->control_predecessors(), HloPredicateIsOp<HloOpcode::kCopy>);
  EXPECT_THAT(recv_done_copy, op::Copy(op::GetTupleElement(recv_done)));
  EXPECT_THAT(recv->control_predecessors(),
              UnorderedElementsAre(recv_done, recv_done_copy));
}

TEST_F(CopyInsertionTest,
       PartiallyPipelinedAsyncSendRecvPipelineParallelismDirectFwd) {
  constexpr absl::string_view kModuleString = R"(
HloModule test, num_partitions=4

while_body {
  param = ((f32[16], u32[], token[]), (f32[16], u32[], token[]))
      parameter(0)

  send_ctx = (f32[16], u32[], token[]) get-tuple-element(param), index=0
  recv_ctx = (f32[16], u32[], token[]) get-tuple-element(param), index=1
  send_done = (f32[16], token[]) send-done(send_ctx), channel_id=1
  recv_done = (f32[16], token[]) recv-done(recv_ctx), channel_id=2

  data = f32[16] get-tuple-element(recv_done), index=0

  after_all = token[] after-all()
  send_ctx_ = (f32[16], u32[], token[]) send(data, after_all),
      channel_id=1,
      frontend_attributes={
        _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}
  recv_ctx_ = (f32[16], u32[], token[]) recv(after_all), channel_id=2,
      frontend_attributes={
        _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}

  ROOT tuple = ((f32[16], u32[], token[]), (f32[16], u32[], token[]))
      tuple(send_ctx_, recv_ctx_)
}

// Infinite loop to keep IR small.
while_condition {
  param = ((f32[16], u32[], token[]), (f32[16], u32[], token[]))
      parameter(0)
  ROOT infinite_loop = pred[] constant(true)
}

ENTRY main_spmd {
  data = f32[16] parameter(0)
  after_all = token[] after-all()
  send_ctx = (f32[16], u32[], token[]) send(data, after_all),
      channel_id=2,
      frontend_attributes={
        _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}
  recv_ctx = (f32[16], u32[], token[]) recv(after_all), channel_id=1,
      frontend_attributes={
        _xla_send_send_source_target_pairs={{0,1},{1,2},{2,3}}}
  init = ((f32[16], u32[], token[]), (f32[16], u32[], token[]))
      tuple(send_ctx, recv_ctx)
  while = ((f32[16], u32[], token[]), (f32[16], u32[], token[]))
      while(init), condition=while_condition, body=while_body
  recv_ctx_ = (f32[16], u32[], token[]) get-tuple-element(while), index=0
  recv_done = (f32[16], token[]) recv-done(recv_ctx_), channel_id=1
  send_ctx_ = (f32[16], u32[], token[]) get-tuple-element(while), index=1
  send_done = (f32[16], token[]) send-done(send_ctx_), channel_id=2
  ROOT data_ = f32[16] get-tuple-element(recv_done), index=0
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));

  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();

  // Expect that send and recv do not share the same buffer. Expect this to be
  // enforced by a copy before starting to send.
  HloComputation* while_body =
      hlo_query::FindComputation(module.get(), "while_body");
  EXPECT_EQ(CountCopies(*module), 2);
  EXPECT_EQ(CountCopies(*while_body), 1);
  HloInstruction* send =
      hlo_query::FindInstruction(while_body, HloOpcode::kSend);
  HloInstruction* recv_done =
      hlo_query::FindInstruction(while_body, HloOpcode::kRecvDone);
  EXPECT_THAT(
      send, op::Send(op::Copy(op::GetTupleElement(recv_done)), op::AfterAll()));
}

// Staightline non-copyable chain, with input to the start op. A copy is needed
// for transitioning from copyable to non-copyable.
TEST_F(CopyInsertionTest, NonCopyableOneChainOutsideWhileLoop) {
  constexpr absl::string_view kModuleString = R"(
HloModule test

ENTRY main {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  // Avoid directly using parameters to distinguish special copies from
  // non-copyable transitioning copies.
  d0 = f32[16] add(p0, p1)
  d1 = f32[16] add(p1, p1)
  pin-d0 = b(f32[16]) custom-call(d0), custom_call_target="Pin",
    output_to_operand_aliasing={{}:(0, {})}
  call = (b(f32[16]), u32[], token[])
    custom-call(pin-d0, d1), custom_call_target="update",
    output_to_operand_aliasing={{0}:(0, {})}
  noncopyable = b(f32[16]) get-tuple-element(call), index=0
  d2 = f32[16] custom-call(noncopyable), custom_call_target="Unpin",
    output_to_operand_aliasing={{}:(0, {})}
  // The control-predecessor prevents copy insertion from making r0 the
  // control predecessor of pin_d0 and remove the added copy.
  d3 = f32[16] add(d0, d1), control-predecessors={pin-d0}
  ROOT d4 = f32[16] add(d3, d2)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);

  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();
  EXPECT_EQ(CountCopies(*module), 1);
  HloInstruction* copy = FindInstruction(module.get(), HloOpcode::kCopy);
  HloInstruction* pin_d0 = FindInstruction(module.get(), "pin-d0");
  EXPECT_EQ(copy, pin_d0->operand(0));
}

// Similar to the previous test, but the non-copyable chain is completely
// inside a while-body.
TEST_F(CopyInsertionTest, NonCopyableOneChainInsideWhileLoop) {
  constexpr absl::string_view kModuleString = R"(
HloModule test

while_body {
  param = (f32[16], f32[16]) parameter(0)
  pw0 = f32[16] get-tuple-element(param), index=0
  pin-pw0 = b(f32[16]) custom-call(pw0), custom_call_target="Pin",
    output_to_operand_aliasing={{}:(0, {})}
  call = b(f32[16]) custom-call(pin-pw0), custom_call_target="update",
    output_to_operand_aliasing={{}: (0, {})}
  unpin-call = f32[16] custom-call(call), custom_call_target="Unpin",
    output_to_operand_aliasing={{}:(0, {})}
  pw1 = f32[16] get-tuple-element(param), index=1
  dw = f32[16] add(pw1, pw0), control-predecessors={pin-pw0}
  ROOT tuple = (f32[16], f32[16]) tuple(unpin-call, dw)
}

while_condition {
  pc = (f32[16], f32[16]) parameter(0)
  ROOT infinite_loop = pred[] constant(true)
}

ENTRY main {
  p0 = f32[16] parameter(0)
  // Avoid directly using p0 in the while-body to avoid copies.
  d0 = f32[16] add(p0, p0)
  d1 = f32[16] add(p0, p0)
  init = (f32[16], f32[16]) tuple(d0, d1)
  while = (f32[16], f32[16]) while(init), condition=while_condition,
      body=while_body
  d2 = f32[16] get-tuple-element(while), index=0
  d3 = f32[16] get-tuple-element(while), index=1
  ROOT d4 = f32[16] add(d2, d3)
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);

  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();
  EXPECT_EQ(CountCopies(*module), 2);
  // A copy of the pinned operand.
  HloInstruction* pin_pw0 = FindInstruction(module.get(), "pin-pw0");
  EXPECT_THAT(pin_pw0,
              op::CustomCall(op::Copy(op::GetTupleElement(op::Parameter(0)))));
  // A copy of the call1 result.
  HloInstruction* root = hlo_query::FindComputation(module.get(), "while_body")
                             ->root_instruction();
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kCopy);
}

// Similar to the previous test, but there are two non-copyable chains.
TEST_F(CopyInsertionTest, NonCopyableTwoChainsInsideWhileLoop) {
  constexpr absl::string_view kModuleString = R"(
HloModule test

while_body {
  param = (f32[16], f32[16]) parameter(0)
  pw0 = f32[16] get-tuple-element(param), index=0
  pin0-pw0 = b(f32[16]) custom-call(pw0), custom_call_target="Pin",
    output_to_operand_aliasing={{}:(0, {})}
  call0 = b(f32[16]) custom-call(pin0-pw0), custom_call_target="update0",
    output_to_operand_aliasing={{}: (0, {})}
  pin1-pw0 = b(f32[16]) custom-call(pw0), custom_call_target="Pin",
    output_to_operand_aliasing={{}:(0, {})}
  call1 = (b(f32[16]), b(f32[16])) custom-call(pin1-pw0, call0),
    custom_call_target="update1",
    output_to_operand_aliasing={{0}: (1, {}), {1}: (0, {})}
  call1-0 = b(f32[16]) get-tuple-element(call1), index=0
  unpin-call1-0 = f32[16] custom-call(call1-0), custom_call_target="Unpin",
    output_to_operand_aliasing={{}:(0, {})}
  call1-1 = b(f32[16]) get-tuple-element(call1), index=1
  call2 = b(f32[16]) custom-call(call1-1), custom_call_target="update2",
    output_to_operand_aliasing={{}: (0, {})}
  unpin-call2 = f32[16] custom-call(call2), custom_call_target="Unpin",
    output_to_operand_aliasing={{}:(0, {})}
  pw1 = f32[16] get-tuple-element(param), index=1
  dw0 = f32[16] add(pw1, pw0), control-predecessors={pin0-pw0, pin1-pw0}
  dw1 = f32[16] add(dw0, unpin-call1-0)
  ROOT tuple = (f32[16], f32[16]) tuple(unpin-call2, dw1)
}

while_condition {
  pc = (f32[16], f32[16]) parameter(0)
  ROOT infinite_loop = pred[] constant(true)
}

ENTRY main {
  p0 = f32[16] parameter(0)
  // Avoid directly using p0 in the while-body to avoid copies.
  d0 = f32[16] add(p0, p0)
  d1 = f32[16] add(p0, p0)
  init = (f32[16], f32[16]) tuple(d0, d1)
  while = (f32[16], f32[16]) while(init), condition=while_condition,
      body=while_body
  d2 = f32[16] get-tuple-element(while), index=0
  d3 = f32[16] get-tuple-element(while), index=1
  ROOT d4 = f32[16] add(d2, d3)
})";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);

  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();
  EXPECT_EQ(CountCopies(*module), 3);
  // A copy of the pin0-pw0 operand, for transitioning the non-copyable chain
  // containing pin0-pw0 -> call0(operand 0) -> call1(operand 1).
  HloInstruction* pin0_pw0 = FindInstruction(module.get(), "pin0-pw0");
  EXPECT_THAT(pin0_pw0,
              op::CustomCall(op::Copy(op::GetTupleElement(op::Parameter(0)))));
  // A copy of pin1-pw0 operand 0, for transitioning to the non-copyable chain
  // containing pin1-pw0 -> call1(operand 0) -> call2(operand 0).
  HloInstruction* pin1_pw0 = FindInstruction(module.get(), "pin1-pw0");
  EXPECT_EQ(pin1_pw0->operand(0)->opcode(), HloOpcode::kCopy);
  // A copy of the unpin-call2 result, for transitioning from non-copyable to
  // copyable at the end of the second chain. The copy for unpin-call1-1, for
  // transitioning from non-copyable to copyable at the end of the first chain
  // is removed.
  HloInstruction* root = hlo_query::FindComputation(module.get(), "while_body")
                             ->root_instruction();
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kCopy);
}

// This test is very similar to NonCopyableOneChainInsideWhileLoop, but the
// while-init and while-root both contain non-copyable values. This is a case
// where the non-copyable chain is partially inside the while-loop and partially
// outside the while-loop, but the part that is inside the while-loop is fully
// connected (from loop parameter all the way to the while-root). As such,
// no copy is needed inside the while-loop.
TEST_F(CopyInsertionTest, NonCopyableOneChainPartiallyInsideWhileLoop) {
  constexpr absl::string_view kModuleString = R"(
HloModule test

while_body {
  param = (b(f32[16]), f32[16]) parameter(0)
  pw0 = b(f32[16]) get-tuple-element(param), index=0
  call0 = b(f32[16]) custom-call(pw0), custom_call_target="update0",
    output_to_operand_aliasing={{}: (0, {})}
  call1 = b(f32[16]) custom-call(call0), custom_call_target="update1",
    output_to_operand_aliasing={{}: (0, {})}
  pw1 = f32[16] get-tuple-element(param), index=1
  dw = f32[16] add(pw1, pw1)
  ROOT tuple = (b(f32[16]), f32[16]) tuple(call1, dw)
}

while_condition {
  pc = (b(f32[16]), f32[16]) parameter(0)
  ROOT infinite_loop = pred[] constant(true)
}

ENTRY main {
  p0 = f32[16] parameter(0)
  // Avoid directly using p0 in the while-body to avoid copies.
  d0 = f32[16] add(p0, p0)
  d1 = f32[16] add(p0, p0)
  pin-d0 = b(f32[16]) custom-call(d0), custom_call_target="Pin",
    output_to_operand_aliasing={{}:(0, {})}
  init = (b(f32[16]), f32[16]) tuple(pin-d0, d1)
  while = (b(f32[16]), f32[16]) while(init), condition=while_condition,
      body=while_body
  noncopyable0 = b(f32[16]) get-tuple-element(while), index=0
  d2 = f32[16] custom-call(noncopyable0), custom_call_target="Unpin",
    output_to_operand_aliasing={{}:(0, {})}
  d3 = f32[16] get-tuple-element(while), index=1
  d4 = f32[16] add(d2, d3)
  ROOT d5 = f32[16] add(d4, d0)
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);

  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();
  EXPECT_EQ(CountCopies(*module), 1);
  // A copy for the pin-d0 operand.
  HloInstruction* pin_d0 = FindInstruction(module.get(), "pin-d0");
  const HloInstruction* copy = FindInstruction(module.get(), "copy");
  EXPECT_EQ(copy, pin_d0->operand(0));
}

// The pipelined non-copyable chain inside the while-loop are separated
// into two parts. This is similar to the pipelined Send/Recv cases.
TEST_F(CopyInsertionTest, NonCopyableChainPipelinedSeparatedParts) {
  constexpr absl::string_view kModuleString = R"(
HloModule test

while_body {
  param = (f32[16], b(f32[16])) parameter(0)
  noncopyable0-w = b(f32[16]) get-tuple-element(param), index=1
  pw1 = f32[16] get-tuple-element(param), index=0
  dw0 = f32[16] add(pw1, pw1)
  call0-w = (b(f32[16]), f32[16], token[])
    custom-call(noncopyable0-w, dw0), custom_call_target="update0",
    output_to_operand_aliasing={{0}:(0, {})}
  noncopyable1-w = b(f32[16]) get-tuple-element(call0-w), index=0
  dw1 = f32[16] get-tuple-element(call0-w), index=1
  dw2 = f32[16] add(pw1, dw1)
  dw3 = f32[16] add(dw2, dw2)
  pin-dw3 = b(f32[16]) custom-call(dw3), custom_call_target="Pin",
    output_to_operand_aliasing={{}:(0, {})}
  call1-w = (b(f32[16]), f32[16], token[])
    custom-call(dw2, pin-dw3), custom_call_target="update1",
    output_to_operand_aliasing={{0}:(1, {})}
  noncopyable2-w = b(f32[16]) get-tuple-element(call1-w), index=0
  dw4 = f32[16] get-tuple-element(call1-w), index=1
  unpin-noncopyable1-w = f32[16] custom-call(noncopyable1-w),
    custom_call_target="Unpin", output_to_operand_aliasing={{}:(0, {})}
  add = f32[16] add(dw4, unpin-noncopyable1-w) // keep noncopyable1-w alive.
  dw5 = f32[16] add(add, dw3) // Keep dw3 alive.
  ROOT tuple = (f32[16], b(f32[16])) tuple(dw5, noncopyable2-w)
}

// Infinite loop to keep IR small.
while_condition {
  pc = (f32[16], b(f32[16])) parameter(0)
  ROOT infinite_loop = pred[] constant(true)
}

ENTRY main {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  d0 = f32[16] add(p0, p1)
  d1 = f32[16] add(p1, p1)
  pin-d0 = b(f32[16]) custom-call(d0), custom_call_target="Pin",
    output_to_operand_aliasing={{}:(0, {})}
  call0 = (b(f32[16]), f32[16], token[])
    custom-call(pin-d0, d1), custom_call_target="update0",
    output_to_operand_aliasing={{0}:(0, {})}
  noncopyable0 = b(f32[16]) get-tuple-element(call0), index=0
  d2 = f32[16] get-tuple-element(call0), index=1
  init = (f32[16], b(f32[16])) tuple(d2, noncopyable0)
  while = (f32[16], b(f32[16])) while(init), condition=while_condition,
    body=while_body
  noncopyable1 = b(f32[16]) get-tuple-element(while), index=1
  d3 = f32[16] get-tuple-element(while), index=0
  call1 = (b(f32[16]), f32[16], token[])
    custom-call(noncopyable1), custom_call_target="update1",
    output_to_operand_aliasing={{0}:(0, {})}
  noncopyable2 = b(f32[16]) get-tuple-element(call1), index=0
  unpin = f32[16] custom-call(noncopyable2), custom_call_target="Unpin",
    output_to_operand_aliasing={{}:(0, {})}
  d4 = f32[16] add(d0, d3)
  d5 = f32[16] add(d1, unpin)
  ROOT result = (f32[16], f32[16]) tuple(d4, d5)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);

  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();
  EXPECT_EQ(CountCopies(*module), 3);
  // In while-body, a copy of call0-w result used as operand 1 in add
  // and a copy of the pin-dw3 operand.
  HloInstruction* add = FindInstruction(module.get(), "add");
  EXPECT_EQ(add->operand(1)->opcode(), HloOpcode::kCopy);
  HloInstruction* pin_dw3 = FindInstruction(module.get(), "pin-dw3");
  EXPECT_EQ(pin_dw3->operand(0)->opcode(), HloOpcode::kCopy);
  // A copy of the pin-d0 operand 0 in main.
  HloInstruction* pin_d0 = FindInstruction(module.get(), "pin-d0");
  EXPECT_EQ(pin_d0->operand(0)->opcode(), HloOpcode::kCopy);
}

// The pipelined non-copyable chain inside the while-loop is fully connected.
// There is no need to add copies for transitioning in/out of non-copyable
// inside the while-loop. There is one copy for transitioning in/out of
// non-copyable at the while-init.
TEST_F(CopyInsertionTest, NonCopyableChainPipelinedConnectedParts) {
  constexpr absl::string_view kModuleString = R"(
HloModule test

while_body {
  param = (b(f32[16]), f32[16]) parameter(0)
  noncopyable0-w = b(f32[16]) get-tuple-element(param), index=0
  pw1 = f32[16] get-tuple-element(param), index=1
  dw0 = f32[16] add(pw1, pw1)
  call0-w = (b(f32[16]), f32[16], token[])
    custom-call(noncopyable0-w, dw0), custom_call_target="update0",
    output_to_operand_aliasing={{0}:(0, {})}
  noncopyable1-w = b(f32[16]) get-tuple-element(call0-w), index=0
  dw1 = f32[16] get-tuple-element(call0-w), index=1
  dw2 = f32[16] add(pw1, dw1)
  call1-w = (b(f32[16]), f32[16], token[])
    custom-call(noncopyable1-w, dw2), custom_call_target="update1",
    output_to_operand_aliasing={{0}:(0, {})}
  noncopyable2-w = b(f32[16]) get-tuple-element(call1-w), index=0
  dw3 = f32[16] get-tuple-element(call1-w), index=1
  dw4 = f32[16] add(dw3, pw1)
  ROOT tuple = (b(f32[16]), f32[16]) tuple(noncopyable2-w, dw4)
}

// Infinite loop to keep IR small.
while_condition {
  param = (b(f32[16]), f32[16]) parameter(0)
  ROOT infinite_loop = pred[] constant(true)
}

ENTRY main {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  d0 = f32[16] add(p0, p1)
  d1 = f32[16] add(p1, p1)
  pin-d0 = b(f32[16]) custom-call(d0), custom_call_target="Pin",
    output_to_operand_aliasing={{}:(0, {})}
  call0 = (b(f32[16]), f32[16], token[])
    custom-call(pin-d0, d1), custom_call_target="update0",
    output_to_operand_aliasing={{0}:(0, {})}
  noncopyable0 = b(f32[16]) get-tuple-element(call0), index=0
  d2 = f32[16] get-tuple-element(call0), index=1
  init = (b(f32[16]), f32[16]) tuple(noncopyable0, d2)
  while = (b(f32[16]), f32[16]) while(init), condition=while_condition,
      body=while_body
  noncopyable1 = b(f32[16]) get-tuple-element(while), index=0
  d3 = f32[16] get-tuple-element(while), index=1
  call1 = (b(f32[16]), f32[16], token[])
    custom-call(noncopyable1), custom_call_target="update1",
    output_to_operand_aliasing={{0}:(0, {})}
  noncopyable2 = b(f32[16]) get-tuple-element(call1), index=0
  unpin = f32[16] custom-call(noncopyable2), custom_call_target="Unpin",
    output_to_operand_aliasing={{}:(0, {})}
  d4 = f32[16] add(d0, d3)
  d5 = f32[16] add(d1, unpin)
  ROOT result = (f32[16], f32[16]) tuple(d4, d5)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);

  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();
  EXPECT_EQ(CountCopies(*module), 1);
  // A copy of the pin-d0 operand.
  HloInstruction* pin_d0 = FindInstruction(module.get(), "pin-d0");
  EXPECT_EQ(pin_d0->operand(0)->opcode(), HloOpcode::kCopy);
}

TEST_F(CopyInsertionTest, AsyncNoCopyForChain) {
  constexpr absl::string_view kModuleString = R"(
HloModule Module, input_output_alias={ {0}: (0, {}, may-alias) }

async_computation {
  p0 = f32[10] parameter(0)
  ROOT tuple = (f32[10]) tuple(p0)
}

ENTRY Entry {
  p0 = f32[10] parameter(0)
  async-start = ((), (f32[10]), s32[]) async-start(), calls=async_computation
  async-update = ((f32[10]), (f32[10]), s32[]) async-update(async-start, p0)
  ROOT async-done = (f32[10]) async-done(async-update)
}
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,

                       ParseAndReturnVerifiedModule(kModuleString));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  VLOG(2) << module->ToString();
  // We should not insert any copies.
  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(CopyInsertionTest, ConditionalBranchRootReplicatedBuffers) {
  // (b/515404581): This test verifies that we do not unsoundly elide copies for
  // conditional branches returning the same buffers for two different tuple
  // elements.
  const std::string& hlo_string = R"(
HloModule TestModule

rw_branch_1 {
  p0 = (f32[4]) parameter(0)
  val = f32[4] get-tuple-element(p0), index=0
  c_upd = f32[4] constant({0,0,0,0})
  y = f32[4] custom-call(val, c_upd), custom_call_target="InplaceOp",
    output_to_operand_aliasing={{}:(0, {})}
  y_bitcast = f32[4] bitcast(y)
  ROOT t = (f32[4], f32[4]) tuple(y, y_bitcast)
}

ro_branch_1 {
  p0 = (f32[4]) parameter(0)
  val = f32[4] get-tuple-element(p0), index=0
  c1 = f32[4] constant({1,1,1,1})
  c2 = f32[4] constant({2,2,2,2})
  add1 = f32[4] add(val, c1)
  add2 = f32[4] add(val, c2)
  ROOT t = (f32[4], f32[4]) tuple(add1, add2)
}

rw_branch_2 {
  p0 = (f32[4]) parameter(0)
  val = f32[4] get-tuple-element(p0), index=0
  c_upd = f32[4] constant({0,0,0,0})
  y = f32[4] custom-call(val, c_upd), custom_call_target="InplaceOp",
    output_to_operand_aliasing={{}:(0, {})}
  y_bitcast = f32[4] bitcast(y)
  ROOT t = (f32[4], f32[4]) tuple(y, y_bitcast)
}

ro_branch_2 {
  p0 = (f32[4]) parameter(0)
  val = f32[4] get-tuple-element(p0), index=0
  c1 = f32[4] constant({1,1,1,1})
  c2 = f32[4] constant({2,2,2,2})
  add1 = f32[4] add(val, c1)
  add2 = f32[4] add(val, c2)
  ROOT t = (f32[4], f32[4]) tuple(add1, add2)
}

ENTRY entry {
  p0 = f32[4] parameter(0)
  cond_pred = pred[] parameter(1)
  cond_input = (f32[4]) tuple(p0)

  cond1 = (f32[4], f32[4]) conditional(cond_pred, cond_input, cond_input),
    true_computation=rw_branch_1, false_computation=ro_branch_1

  out1_0 = f32[4] get-tuple-element(cond1), index=0 // y
  out1_1 = f32[4] get-tuple-element(cond1), index=1 // y_bitcast

  barrier_input = (f32[4]) tuple(out1_1)
  barrier = (f32[4]) opt-barrier(barrier_input)
  barrier_0 = f32[4] get-tuple-element(barrier), index=0

  cond2_input = (f32[4]) tuple(out1_0) // uses out1_0 directly!
  cond2 = (f32[4], f32[4]) conditional(cond_pred, cond2_input, cond2_input),
    true_computation=rw_branch_2, false_computation=ro_branch_2

  out2_0 = f32[4] get-tuple-element(cond2), index=0
  out2_1 = f32[4] get-tuple-element(cond2), index=1

  add = f32[4] add(barrier_0, out2_1) // uses barrier output

  ROOT root = (f32[4], f32[4]) tuple(out2_0, add)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  auto size_fn = [](const BufferValue& buffer) {
    return ShapeUtil::ByteSizeOf(buffer.shape(), /*pointer_size=*/8);
  };
  HloMemoryScheduler scheduler(&alias_info_, size_fn);
  ASSERT_OK(scheduler.Run(module.get()).status());
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_OK(copy_insertion.Run(module.get()).status());
  LOG(ERROR) << "HLO MODULE AFTER INSERT COPIES:\n" << module->ToString();

  HloComputation* rw_branch_1 = module->GetComputationWithName("rw_branch_1");
  ASSERT_THAT(rw_branch_1, NotNull());
  EXPECT_EQ(CountCopies(*rw_branch_1), 1);

  HloComputation* rw_branch_2 = module->GetComputationWithName("rw_branch_2");
  ASSERT_THAT(rw_branch_2, NotNull());
  EXPECT_EQ(CountCopies(*rw_branch_2), 1);
}

TEST_F(CopyInsertionTest, ConditionalBranchRootReplicatedBuffersPassthrough) {
  // (b/515404581): This test verifies that we do not insert copies for
  // replicated root buffers in a conditional when all branches simply pass
  // through the input buffer without merging different values.
  const std::string& hlo_string = R"(
HloModule TestModule

passthrough_branch_1 {
  p0 = (f32[4]) parameter(0)
  val = f32[4] get-tuple-element(p0), index=0
  val_bitcast = f32[4] bitcast(val)
  ROOT t = (f32[4], f32[4]) tuple(val, val_bitcast)
}

passthrough_branch_2 {
  p0 = (f32[4]) parameter(0)
  val = f32[4] get-tuple-element(p0), index=0
  val_bitcast = f32[4] bitcast(val)
  ROOT t = (f32[4], f32[4]) tuple(val, val_bitcast)
}

passthrough_branch_3 {
  p0 = (f32[4]) parameter(0)
  val = f32[4] get-tuple-element(p0), index=0
  val_bitcast = f32[4] bitcast(val)
  ROOT t = (f32[4], f32[4]) tuple(val, val_bitcast)
}

passthrough_branch_4 {
  p0 = (f32[4]) parameter(0)
  val = f32[4] get-tuple-element(p0), index=0
  val_bitcast = f32[4] bitcast(val)
  ROOT t = (f32[4], f32[4]) tuple(val, val_bitcast)
}

ENTRY entry {
  p0 = f32[4] parameter(0)
  cond_pred = pred[] parameter(1)
  cond_input = (f32[4]) tuple(p0)

  cond1 = (f32[4], f32[4]) conditional(cond_pred, cond_input, cond_input),
    true_computation=passthrough_branch_1, false_computation=passthrough_branch_2

  out1_0 = f32[4] get-tuple-element(cond1), index=0 // val
  out1_1 = f32[4] get-tuple-element(cond1), index=1 // val_bitcast

  barrier_input = (f32[4]) tuple(out1_1)
  barrier = (f32[4]) opt-barrier(barrier_input)
  barrier_0 = f32[4] get-tuple-element(barrier), index=0

  cond2_input = (f32[4]) tuple(out1_0) // uses out1_0 directly!
  cond2 = (f32[4], f32[4]) conditional(cond_pred, cond2_input, cond2_input),
    true_computation=passthrough_branch_3, false_computation=passthrough_branch_4

  out2_0 = f32[4] get-tuple-element(cond2), index=0
  out2_1 = f32[4] get-tuple-element(cond2), index=1

  add = f32[4] add(barrier_0, out2_1) // uses barrier output

  ROOT root = (f32[4], f32[4]) tuple(out2_0, add)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  auto size_fn = [](const BufferValue& buffer) {
    return ShapeUtil::ByteSizeOf(buffer.shape(), /*pointer_size=*/8);
  };
  HloMemoryScheduler scheduler(&alias_info_, size_fn);
  ASSERT_OK(scheduler.Run(module.get()).status());
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_OK(copy_insertion.Run(module.get()).status());
  LOG(ERROR) << "HLO MODULE AFTER INSERT COPIES:\n" << module->ToString();

  HloComputation* passthrough_branch_1 =
      module->GetComputationWithName("passthrough_branch_1");
  ASSERT_THAT(passthrough_branch_1, NotNull());
  EXPECT_EQ(CountCopies(*passthrough_branch_1), 0);

  HloComputation* passthrough_branch_2 =
      module->GetComputationWithName("passthrough_branch_2");
  ASSERT_THAT(passthrough_branch_2, NotNull());
  EXPECT_EQ(CountCopies(*passthrough_branch_2), 0);

  HloComputation* passthrough_branch_3 =
      module->GetComputationWithName("passthrough_branch_3");
  ASSERT_THAT(passthrough_branch_3, NotNull());
  EXPECT_EQ(CountCopies(*passthrough_branch_3), 0);

  HloComputation* passthrough_branch_4 =
      module->GetComputationWithName("passthrough_branch_4");
  ASSERT_THAT(passthrough_branch_4, NotNull());
  EXPECT_EQ(CountCopies(*passthrough_branch_4), 0);
}

// A while loop whose body contains a conditional where one branch is a
// passthrough and the other performs an update. This is the HLO-level
// representation of lax.scan + lax.cond(passthrough) pattern from
// jax-ml/jax#38145 / #5986. The while-body should not introduce extra copies
// for the carry forwarded through the passthrough branch.
TEST_F(CopyInsertionTest, WhileBodyWithPassthroughCond) {
  const std::string& hlo_string = R"(
HloModule m

pass_through {
  p = (f32[8]) parameter(0)
  v = f32[8] get-tuple-element(p), index=0
  ROOT t = (f32[8]) tuple(v)
}

update_branch {
  p = (f32[8]) parameter(0)
  v = f32[8] get-tuple-element(p), index=0
  one = f32[8] constant({1,1,1,1,1,1,1,1})
  updated = f32[8] add(v, one)
  ROOT t = (f32[8]) tuple(updated)
}

cond {
  param = (s32[], f32[8]) parameter(0)
  i = s32[] get-tuple-element(param), index=0
  limit = s32[] constant(10)
  ROOT done = pred[] compare(i, limit), direction=LT
}

body {
  param = (s32[], f32[8]) parameter(0)
  i = s32[] get-tuple-element(param), index=0
  x = f32[8] get-tuple-element(param), index=1
  wrapped = (f32[8]) tuple(x)
  pred_val = pred[] constant(false)
  result = (f32[8]) conditional(pred_val, wrapped, wrapped),
    true_computation=pass_through,
    false_computation=update_branch
  new_x = f32[8] get-tuple-element(result), index=0
  i_next = s32[] add(i, s32[] constant(1))
  ROOT res = (s32[], f32[8]) tuple(i_next, new_x)
}

ENTRY main {
  i0 = s32[] constant(0)
  x0 = f32[8] constant({0,0,0,0,0,0,0,0})
  init = (s32[], f32[8]) tuple(i0, x0)
  w = (s32[], f32[8]) while(init), condition=cond, body=body
  ROOT out = f32[8] get-tuple-element(w), index=1
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  // The while loop introduces 2 copies for the loop-carried state (i and x);
  // these are necessary for while-loop semantics and independent of the
  // conditional. The conditional itself contributes 0 copies as verified by
  // CopyInsertionCondOrderTest.
  EXPECT_EQ(CountCopies(*module), 2);
}

// A two-branch conditional where one branch is a passthrough (identity) and
// the other does an in-place update. Copy elision should be independent of
// which position the passthrough branch occupies.
class CopyInsertionCondOrderTest : public CopyInsertionTest,
                                   public ::testing::WithParamInterface<bool> {
};

TEST_P(CopyInsertionCondOrderTest, PassthroughPositionIrrelevant) {
  const bool passthrough_first = GetParam();

  // Passthrough branch in position 0.
  constexpr absl::string_view kPassthroughFirst = R"(
HloModule m, input_output_alias={ {}: (1, {}, may-alias) }

branch_id {
  p1 = (f32[8]) parameter(0)
  v1 = f32[8] get-tuple-element(p1), index=0
  ROOT r1 = (f32[8]) tuple(v1)
}

branch_dus {
  p0 = (f32[8]) parameter(0)
  v0 = f32[8] get-tuple-element(p0), index=0
  one = f32[1] constant({1})
  idx = s32[] constant(0)
  dus = f32[8] dynamic-update-slice(v0, one, idx)
  ROOT r0 = (f32[8]) tuple(dus)
}

ENTRY main {
  b = s32[] parameter(0)
  x = f32[8] parameter(1)
  t = (f32[8]) tuple(x)
  cond = (f32[8]) conditional(b, t, t), branch_computations={branch_id, branch_dus}
  ROOT out = f32[8] get-tuple-element(cond), index=0
}
)";

  // Passthrough branch in position 1.
  constexpr absl::string_view kPassthroughSecond = R"(
HloModule m, input_output_alias={ {}: (1, {}, may-alias) }

branch_dus {
  p0 = (f32[8]) parameter(0)
  v0 = f32[8] get-tuple-element(p0), index=0
  one = f32[1] constant({1})
  idx = s32[] constant(0)
  dus = f32[8] dynamic-update-slice(v0, one, idx)
  ROOT r0 = (f32[8]) tuple(dus)
}

branch_id {
  p1 = (f32[8]) parameter(0)
  v1 = f32[8] get-tuple-element(p1), index=0
  ROOT r1 = (f32[8]) tuple(v1)
}

ENTRY main {
  b = s32[] parameter(0)
  x = f32[8] parameter(1)
  t = (f32[8]) tuple(x)
  cond = (f32[8]) conditional(b, t, t), branch_computations={branch_dus, branch_id}
  ROOT out = f32[8] get-tuple-element(cond), index=0
}
)";

  std::string hlo =
      std::string(passthrough_first ? kPassthroughFirst : kPassthroughSecond);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_IS_OK(copy_insertion.Run(module.get()).status());
  EXPECT_EQ(CountCopies(*module), 0);
}

TEST_F(CopyInsertionTest, DisjointInPlaceWhileLoopWithReadOnlySliceNoCopy) {
  // When a while loop is annotated with xla_disable_while_loop_copies and
  // xla_disjoint_read_write_regions, an in-place dynamic-update-slice on a
  // loop state element that also has a read-only dynamic-slice user should not
  // insert loop-state copies.
  absl::string_view hlo_string = R"(
HloModule DisjointWhileModule

while_cond {
  state = (s32[], f32[8]) parameter(0)
  iter = s32[] get-tuple-element(state), index=0
  limit = s32[] constant(4)
  ROOT cmp = pred[] compare(iter, limit), direction=LT
}

while_body {
  state = (s32[], f32[8]) parameter(0)
  iter = s32[] get-tuple-element(state), index=0
  c1 = s32[] constant(1)
  next_iter = s32[] add(iter, c1)
  buf = f32[8] get-tuple-element(state), index=1
  old_slice = f32[2] dynamic-slice(buf, iter), dynamic_slice_sizes={2}
  new_val = f32[2] constant({1.0, 2.0})
  p_cond = pred[] constant(true)
  pred_bcast = pred[2] broadcast(p_cond), dimensions={}
  update_slice = f32[2] select(pred_bcast, new_val, old_slice)
  updated_buf = f32[8] dynamic-update-slice(buf, update_slice, iter), frontend_attributes={xla_disjoint_read_write_regions="true"}
  ROOT next_state = (s32[], f32[8]) tuple(next_iter, updated_buf)
}

ENTRY main {
  c0 = s32[] constant(0)
  p0 = f32[8] parameter(0)
  init = (s32[], f32[8]) tuple(c0, p0)
  loop = (s32[], f32[8]) while(init), condition=while_cond, body=while_body, frontend_attributes={xla_disable_while_loop_copies="true", xla_disjoint_read_write_regions="true"}
  ROOT out = f32[8] get-tuple-element(loop), index=1
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  InsertCopies(module.get());
  HloComputation* while_body = module->GetComputationWithName("while_body");
  for (const HloInstruction* instr : while_body->instructions()) {
    EXPECT_NE(instr->opcode(), HloOpcode::kCopy);
  }
}

TEST_F(CopyInsertionTest,
       ConditionalBranchMustCopyWhenOperandReadAfterConditional) {
  absl::string_view hlo_string = R"(
HloModule ConditionalOperandReadAfter

branch_0 {
  p0 = (f32[4]) parameter(0)
  v0 = f32[4] get-tuple-element(p0), index=0
  bar = f32[4] opt-barrier(v0)
  ROOT r0 = (f32[4]) tuple(bar)
}

branch_1 {
  p1 = (f32[4]) parameter(0)
  v1 = f32[4] get-tuple-element(p1), index=0
  neg = f32[4] negate(v1)
  ROOT r1 = (f32[4]) tuple(neg)
}

ENTRY main {
  cond_pred = pred[] parameter(0)
  x = f32[4] parameter(1)
  e = f32[4] negate(x)
  t = (f32[4]) tuple(e)
  cond = (f32[4]) conditional(cond_pred, t, t),
    true_computation=branch_0, false_computation=branch_1
  k = f32[4] get-tuple-element(cond), index=0
  ROOT out = f32[4] add(e, k)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_THAT(copy_insertion.Run(module.get()), absl_testing::IsOk());

  HloComputation* branch_0 = module->GetComputationWithName("branch_0");
  HloComputation* branch_1 = module->GetComputationWithName("branch_1");
  ASSERT_NE(branch_0, nullptr);
  ASSERT_NE(branch_1, nullptr);
  EXPECT_EQ(CountCopies(*branch_0), 1);
  EXPECT_EQ(CountCopies(*branch_1), 0);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  const HloInstruction* e = FindInstruction(module.get(), "e");
  const HloInstruction* cond = FindInstruction(module.get(), "cond");
  ASSERT_NE(e, nullptr);
  ASSERT_NE(cond, nullptr);
  EXPECT_NE(&alias_analysis->GetUniqueBufferAt(e),
            &alias_analysis->GetUniqueBufferAt(cond, {0}));
}

TEST_F(CopyInsertionTest,
       ConditionalAllPassthroughBranchesElideCopiesWhenOperandReadAfter) {
  // Both branches pass `e` through unchanged via a tuple parameter and GTE, and
  // `e` is also read after the conditional. Because the GTE operand (`p0`/`p1`)
  // is a kParameter, it is not in `src_live_range`, whereas the inserted branch
  // root copies themselves are recorded as users in `src_live_range`. Checking
  // `region.contains(instr)` (without requiring `region.contains(operand)`)
  // allows both branch copies to be elided.
  absl::string_view hlo_string = R"(
HloModule ConditionalAllPassthroughOperandReadAfter

branch_0 {
  p0 = (f32[4]) parameter(0)
  v0 = f32[4] get-tuple-element(p0), index=0
  ROOT r0 = (f32[4]) tuple(v0)
}

branch_1 {
  p1 = (f32[4]) parameter(0)
  v1 = f32[4] get-tuple-element(p1), index=0
  ROOT r1 = (f32[4]) tuple(v1)
}

ENTRY main {
  cond_pred = pred[] parameter(0)
  x = f32[4] parameter(1)
  e = f32[4] negate(x)
  t = (f32[4]) tuple(e)
  cond = (f32[4]) conditional(cond_pred, t, t),
    true_computation=branch_0, false_computation=branch_1
  k = f32[4] get-tuple-element(cond), index=0
  ROOT out = f32[4] add(e, k)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_THAT(copy_insertion.Run(module.get()), absl_testing::IsOk());

  EXPECT_EQ(CountCopies(*module), 0);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  const HloInstruction* e = FindInstruction(module.get(), "e");
  const HloInstruction* cond = FindInstruction(module.get(), "cond");
  ASSERT_NE(e, nullptr);
  ASSERT_NE(cond, nullptr);
  EXPECT_EQ(&alias_analysis->GetUniqueBufferAt(e),
            &alias_analysis->GetUniqueBufferAt(cond, {0}));
}

TEST_F(CopyInsertionTest, DoesNotInsertCopiesInsideNestedFusionComputation) {
  constexpr absl::string_view kHlo = R"(
HloModule NestedFusionNoInternalCopy

dus_stage {
  p0 = s32[4,4] parameter(0)
  slice = s32[1,1] slice(p0), slice={[0:1], [0:1]}
  one = s32[1,1] constant({{1}})
  add = s32[1,1] add(slice, one)
  c1 = s32[] constant(1)
  c0 = s32[] constant(0)
  ROOT dus = s32[4,4] dynamic-update-slice(p0, add, c1, c0)
}

transpose_stage {
  p0 = s32[4,4] parameter(0)
  ROOT tr = s32[4,4] transpose(p0), dimensions={1,0}
}

outer_fusion_comp {
  outer_p0 = s32[4,4] parameter(0)
  stage_0 = s32[4,4] fusion(outer_p0), kind=kLoop, calls=dus_stage
  stage_1 = s32[4,4] fusion(stage_0), kind=kLoop, calls=transpose_stage
  ROOT out = (s32[4,4], s32[4,4]) tuple(stage_0, stage_1)
}

ENTRY main {
  p0 = s32[4,4] parameter(0)
  fused = (s32[4,4], s32[4,4]) fusion(p0), kind=kCustom, calls=outer_fusion_comp
  gte_0 = s32[4,4] get-tuple-element(fused), index=0
  gte_1 = s32[4,4] get-tuple-element(fused), index=1
  ROOT root = (s32[4,4], s32[4,4]) tuple(gte_1, gte_0)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  InsertCopies(module.get());

  HloComputation* outer_fusion_comp =
      module->GetComputationWithName("outer_fusion_comp");
  ASSERT_NE(outer_fusion_comp, nullptr);
  EXPECT_EQ(CountCopies(*outer_fusion_comp), 0);
  EXPECT_GT(CountCopies(*module->entry_computation()), 0);
}

TEST_F(CopyInsertionTest, RegionAnalysisElidesCopyWithManyUnorderedReaders) {
  absl::string_view hlo_string = R"hlo(
HloModule RegionAnalysisManyUnorderedReaders

ENTRY main {
  p0 = f32[16] parameter(0)
  upd = f32[1] parameter(1)
  idx = s32[] parameter(2)
  src = f32[16] add(p0, p0)
  r0 = f32[16] negate(src)
  r1 = f32[16] negate(src)
  r2 = f32[16] negate(src)
  r3 = f32[16] negate(src)
  r4 = f32[16] negate(src)
  r5 = f32[16] negate(src)
  r6 = f32[16] negate(src)
  r7 = f32[16] negate(src)
  anchor = f32[1] slice(r0), slice={[0:1]}
  upd_anchored = f32[1] add(upd, anchor)
  dus = f32[16] dynamic-update-slice(src, upd_anchored, idx)
  ROOT out = (f32[16], f32[16], f32[16], f32[16], f32[16],
              f32[16], f32[16], f32[16], f32[16])
      tuple(dus, r0, r1, r2, r3, r4, r5, r6, r7)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_THAT(copy_insertion.Run(module.get()), absl_testing::IsOk());

  EXPECT_EQ(CountCopies(*module), 0);
  HloComputation* entry = module->entry_computation();
  const HloInstruction* dus = entry->GetInstructionWithName("dus");
  ASSERT_NE(dus, nullptr);
  std::unique_ptr<HloReachabilityMap> reachability =
      HloReachabilityMap::Build(entry);
  for (int i = 0; i < 8; ++i) {
    const HloInstruction* reader =
        entry->GetInstructionWithName(absl::StrCat("r", i));
    ASSERT_NE(reader, nullptr);
    EXPECT_TRUE(reachability->IsReachable(reader, dus)) << reader->name();
  }
}

TEST_F(CopyInsertionTest,
       RegionAnalysisPreservesCopyWhenPostUpdateReadInterferes) {
  absl::string_view hlo_string = R"hlo(
HloModule RegionAnalysisPostUpdateReadInterferes

ENTRY main {
  p0 = f32[16] parameter(0)
  upd = f32[1] parameter(1)
  idx = s32[] parameter(2)
  src = f32[16] add(p0, p0)
  r0 = f32[16] negate(src)
  r1 = f32[16] negate(src)
  r2 = f32[16] negate(src)
  r3 = f32[16] negate(src)
  anchor = f32[1] slice(r0), slice={[0:1]}
  upd_anchored = f32[1] add(upd, anchor)
  dus = f32[16] dynamic-update-slice(src, upd_anchored, idx)
  post_read = f32[16] add(src, dus)
  ROOT out = (f32[16], f32[16], f32[16], f32[16], f32[16], f32[16])
      tuple(dus, post_read, r0, r1, r2, r3)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_THAT(copy_insertion.Run(module.get()), absl_testing::IsOk());

  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(CopyInsertionTest,
       RegionAnalysisElidesConditionalPassthroughIntoAsyncOp) {
  absl::string_view hlo_string = R"hlo(
HloModule ConditionalPassthroughIntoAsyncOp

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
}

while_cond {
  p = (s32[], f32[16]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  limit = s32[] constant(4)
  ROOT lt = pred[] compare(i, limit), direction=LT
}

while_body {
  p = (s32[], f32[16]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  acc = f32[16] get-tuple-element(p), index=1
  one = s32[] constant(1)
  next_i = s32[] add(i, one)
  next_acc = f32[16] add(acc, acc)
  ROOT out = (s32[], f32[16]) tuple(next_i, next_acc)
}

branch_zero {
  p = () parameter(0)
  z = f32[] constant(0)
  b = f32[16] broadcast(z), dimensions={}
  ROOT out = (f32[16]) tuple(b)
}

branch_passthrough {
  p = (f32[16]) parameter(0)
  v = f32[16] get-tuple-element(p), index=0
  ROOT out = (f32[16]) tuple(v)
}

rs_comp {
  p = f32[16] parameter(0)
  ROOT rs = f32[8] reduce-scatter(p), replica_groups={{0,1}}, dimensions={0},
      to_apply=add_f32
}

ENTRY main {
  branch_idx = s32[] parameter(0)
  c0 = s32[] constant(0)
  z = f32[] constant(0)
  init_acc = f32[16] broadcast(z), dimensions={}
  init = (s32[], f32[16]) tuple(c0, init_acc)
  loop = (s32[], f32[16]) while(init), condition=while_cond, body=while_body
  acc = f32[16] get-tuple-element(loop), index=1
  empty = () tuple()
  b1_arg = (f32[16]) tuple(acc)
  cond = (f32[16]) conditional(branch_idx, empty, b1_arg),
      branch_computations={branch_zero, branch_passthrough}
  cond_out = f32[16] get-tuple-element(cond), index=0
  rs_start = ((f32[16]), f32[8]) async-start(cond_out), calls=rs_comp
  ROOT rs_done = f32[8] async-done(rs_start)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_THAT(copy_insertion.Run(module.get()), absl_testing::IsOk());

  const HloComputation* branch_passthrough =
      module->GetComputationWithName("branch_passthrough");
  const HloComputation* branch_zero =
      module->GetComputationWithName("branch_zero");
  ASSERT_NE(branch_passthrough, nullptr);
  ASSERT_NE(branch_zero, nullptr);
  EXPECT_EQ(CountCopies(*branch_passthrough), 0);
  EXPECT_EQ(CountCopies(*branch_zero), 0);
}

TEST_F(CopyInsertionTest, RegionAnalysisHandlesHighFanoutConstantConditional) {
  constexpr int kNumOutputs = 1024;
  std::string types;
  std::string zero_elems;
  std::string true_ops;
  std::string true_elems;
  for (int i = 0; i < kNumOutputs; ++i) {
    if (i > 0) {
      absl::StrAppend(&types, ", ");
      absl::StrAppend(&zero_elems, ", ");
      absl::StrAppend(&true_elems, ", ");
    }
    absl::StrAppend(&types, "f32[]");
    absl::StrAppend(&zero_elems, "z");
    absl::StrAppend(&true_ops, "  k_", i, " = f32[] constant(", i + 1, ")\n");
    absl::StrAppend(&true_ops, "  val_", i, " = f32[] add(x, k_", i, ")\n");
    absl::StrAppend(&true_elems, "val_", i);
  }
  const std::string hlo_string = absl::StrCat(
      "HloModule high_fanout_constant_conditional\n\n"
      "false_branch {\n"
      "  p = () parameter(0)\n"
      "  z = f32[] constant(0)\n"
      "  ROOT t = (",
      types, ") tuple(", zero_elems,
      ")\n}\n\n"
      "true_branch {\n"
      "  x = f32[] parameter(0)\n",
      true_ops, "  ROOT t = (", types, ") tuple(", true_elems,
      ")\n}\n\n"
      "ENTRY main {\n"
      "  branch_idx = s32[] parameter(0)\n"
      "  x = f32[] parameter(1)\n"
      "  empty = () tuple()\n"
      "  ROOT out = (",
      types,
      ") conditional(branch_idx, empty, x), "
      "branch_computations={false_branch, true_branch}\n"
      "}\n");

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_THAT(copy_insertion.Run(module.get()), absl_testing::IsOk());

  const HloComputation* false_branch =
      module->GetComputationWithName("false_branch");
  const HloComputation* true_branch =
      module->GetComputationWithName("true_branch");
  ASSERT_NE(false_branch, nullptr);
  ASSERT_NE(true_branch, nullptr);
  EXPECT_EQ(CountCopies(*false_branch), kNumOutputs);
  EXPECT_EQ(CountCopies(*true_branch), 0);
}

TEST_F(CopyInsertionTest, MultiOutputInPlaceCustomCallKeepsDistinctBuffers) {
  absl::string_view hlo_string = R"hlo(
HloModule multi_output_in_place

fused_zero {
  c0 = f32[] constant(0)
  ROOT b = f32[1,2] broadcast(c0), dimensions={}
}

ENTRY main {
  p0 = f32[1,2] parameter(0)
  p1 = f32[1,2] parameter(1)
  zeros = f32[1,2] fusion(), kind=kLoop, calls=fused_zero
  ROOT call = (f32[1,2], f32[1,2]) custom-call(p0, p1, zeros, zeros),
      custom_call_target="MultiInPlace",
      output_to_operand_aliasing={{0}: (2, {}), {1}: (3, {})}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_THAT(copy_insertion.Run(module.get()), absl_testing::IsOk());

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  const HloInstruction* call = module->entry_computation()->root_instruction();
  EXPECT_NE(&alias_analysis->GetUniqueBufferAt(call, {0}),
            &alias_analysis->GetUniqueBufferAt(call, {1}));
  EXPECT_EQ(CountCopies(*module), 1);
}

TEST_F(CopyInsertionTest,
       RegionAnalysisDoesNotIntroduceControlDependencyCycleThroughDagEdge) {
  absl::string_view hlo_string = R"hlo(
HloModule no_control_dep_cycle

id_false {
  x = s32[] parameter(0)
  cf = s32[] constant(9)
  cf2 = s32[] constant(8)
  ROOT out = (s32[], s32[]) tuple(cf, cf2)
}

branch_true {
  bp = (s32[], s32[]) parameter(0)
  d_val = s32[] get-tuple-element(bp), index=0
  sh1 = s32[] get-tuple-element(bp), index=1
  sa = s32[] custom-call(sh1, d_val), custom_call_target="InPlace",
      output_to_operand_aliasing={{}: (0, {})},
      frontend_attributes={xla_disjoint_read_write_regions="true"}
  sb = s32[] negate(sh1),
      frontend_attributes={xla_disjoint_read_write_regions="true"}
  d3 = s32[] add(d_val, sb)
  ROOT out = (s32[], s32[]) tuple(sa, d3)
}

make_d0 {
  x = s32[] parameter(0)
  ROOT d0 = s32[] copy(x)
}

ENTRY main {
  p0 = s32[] parameter(0)
  p_false = s32[] parameter(1)
  idx_outer = s32[] parameter(2)
  d_call = s32[] call(p0), to_apply=make_d0
  bt_in = (s32[], s32[]) tuple(d_call, p0)
  mc = (s32[], s32[]) conditional(idx_outer, bt_in, p_false),
      branch_computations={branch_true, id_false}
  ROOT final = ((s32[], s32[])) tuple(mc)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_THAT(copy_insertion.Run(module.get()), absl_testing::IsOk());

  // Verify every computation remains a DAG across both data and control edges.
  for (const HloComputation* comp : module->computations()) {
    std::vector<HloInstruction*> postorder = comp->MakeInstructionPostOrder();
    ASSERT_EQ(postorder.size(), comp->instruction_count());
    for (const HloInstruction* instr : postorder) {
      auto instr_it = absl::c_find(postorder, instr);
      for (const HloInstruction* op : instr->operands()) {
        EXPECT_LT(absl::c_find(postorder, op), instr_it);
      }
      for (const HloInstruction* pred : instr->control_predecessors()) {
        EXPECT_LT(absl::c_find(postorder, pred), instr_it);
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(CondOrder, CopyInsertionCondOrderTest,
                         ::testing::Bool());

// Test-only predicate matching custom-call target "passthrough" for
// readability; production code has no special handling for this target name.
bool IsTestPassthroughCustomCall(const HloInstruction* inst) {
  return inst->IsCustomCall("passthrough");
}

// Verifies that copy removal keeps copies whose source is read or modified in
// place through array and tuple passthroughs (`a_copy`, `ic_copy`, and
// `ic_tup_copy`).
TEST_F(CopyInsertionTest,
       CopyRemoverKeepsCopiesReadOrModifiedThroughPassthroughs) {
  absl::string_view hlo_string = R"(
HloModule PassthroughInterference, is_scheduled=true

ENTRY main {
  p0 = f32[8,16]{1,0} parameter(0)
  p1 = f32[8,16]{1,0} parameter(1)
  u = f32[2,16]{1,0} parameter(2)
  z = s32[] constant(0)
  tok = token[] after-all()
  a = f32[8,16]{1,0} add(p0, p1)
  a_pass = f32[8,16]{1,0} custom-call(a), custom_call_target="passthrough"
  a_copy = f32[8,16]{1,0} copy(a)
  dus_a = f32[8,16]{1,0} dynamic-update-slice(a_copy, u, z, z)
  tanh_a = f32[8,16]{1,0} tanh(a_pass)
  outf = token[] outfeed(dus_a, tok)
  ic_base = f32[2,16]{1,0} add(u, u)
  ic_pass = f32[2,16]{1,0} custom-call(ic_base),
      custom_call_target="passthrough"
  ic_copy = f32[2,16]{1,0} copy(ic_base)
  dus_ic = f32[2,16]{1,0} dynamic-update-slice(ic_pass, ic_copy, z, z)
  ic_tup_base = f32[2,16]{1,0} add(u, dus_ic)
  ic_tup = (f32[2,16]{1,0}, f32[2,16]{1,0}) tuple(ic_tup_base, u)
  m_tup_ic = (f32[2,16]{1,0}, f32[2,16]{1,0}) custom-call(ic_tup),
      custom_call_target="passthrough"
  gte_ic = f32[2,16]{1,0} get-tuple-element(m_tup_ic), index=0
  ic_tup_copy = f32[2,16]{1,0} copy(ic_tup_base)
  dus_tup_ic = f32[2,16]{1,0} dynamic-update-slice(gte_ic, ic_tup_copy, z, z)
  ROOT root = (f32[8,16]{1,0}, f32[2,16]{1,0}, f32[2,16]{1,0})
      tuple(tanh_a, dus_ic, dus_tup_ic)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_,
                                             IsTestPassthroughCustomCall));
  SequentialHloOrdering ordering(module->schedule());
  CopyRemover copy_remover(*module, *alias_analysis, &alias_info_, &ordering,
                           /*execution_threads=*/{});
  EXPECT_FALSE(
      copy_remover.TryElideCopy(FindInstruction(module.get(), "a_copy")));
  EXPECT_FALSE(
      copy_remover.TryElideCopy(FindInstruction(module.get(), "ic_copy")));
  EXPECT_FALSE(
      copy_remover.TryElideCopy(FindInstruction(module.get(), "ic_tup_copy")));
}

// Verifies that copy removal keeps copies modified in place through
// passthroughs inside `kCall` and `async-start` callees.
TEST_F(CopyInsertionTest,
       CopyRemoverKeepsCopiesModifiedInCalleesThroughPassthroughs) {
  absl::string_view cross_comp_hlo = R"(
HloModule CrossComputationPassthroughTest, is_scheduled=true

ic_callee {
  ic_p0 = f32[8]{0} parameter(0)
  ic_u = f32[2]{0} parameter(1)
  cz = s32[] constant(0)
  m_inner = f32[8]{0} custom-call(ic_p0), custom_call_target="passthrough"
  ic_sub_copy = f32[8]{0} copy(ic_p0)
  ROOT dus_inner = f32[8]{0} dynamic-update-slice(m_inner, ic_sub_copy, cz)
}

async_ic_callee {
  aic_p0 = f32[8]{0} parameter(0)
  aic_u = f32[2]{0} parameter(1)
  acz = s32[] constant(0)
  m_ainner = f32[8]{0} custom-call(aic_p0), custom_call_target="passthrough"
  aic_sub_copy = f32[8]{0} copy(aic_p0)
  ROOT adus_inner = f32[8]{0} dynamic-update-slice(m_ainner, aic_sub_copy, acz)
}, execution_thread="parallel"

async_wrap_ic {
  awp0 = f32[8]{0} parameter(0)
  awp1 = f32[2]{0} parameter(1)
  ROOT acall_ic = f32[8]{0} call(awp0, awp1), to_apply=async_ic_callee
}, execution_thread="parallel"

ENTRY main {
  p_plain = f32[8]{0} parameter(0)
  u = f32[2]{0} parameter(1)
  ic_src = f32[8]{0} add(p_plain, p_plain)
  call_ic = f32[8]{0} call(ic_src, u), to_apply=ic_callee
  aic_src = f32[8]{0} add(p_plain, call_ic)
  astart_ic = ((f32[8]{0}, f32[2]{0}), f32[8]{0}, u32[])
      async-start(aic_src, u), async_execution_thread="parallel",
      calls=async_wrap_ic
  ROOT adone_ic = f32[8]{0} async-done(astart_ic)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> cc_mod,
                       ParseAndReturnVerifiedModule(cross_comp_hlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> cc_alias,
                       HloAliasAnalysis::Run(cc_mod.get(), &alias_info_,
                                             IsTestPassthroughCustomCall));
  SequentialHloOrdering cc_ordering(cc_mod->schedule());
  CopyRemover cc_remover(*cc_mod, *cc_alias, &alias_info_, &cc_ordering,
                         /*execution_threads=*/{});
  EXPECT_FALSE(
      cc_remover.TryElideCopy(FindInstruction(cc_mod.get(), "ic_sub_copy")));
  EXPECT_FALSE(
      cc_remover.TryElideCopy(FindInstruction(cc_mod.get(), "aic_sub_copy")));
}

// Verifies that AddViewUses forwards a view read through a passthrough, so
// `v_copy` is kept because `v_reader` reads view `v_view` through `v_pass`
// after `dus_v` updates the copy in place.
TEST_F(CopyInsertionTest, CopyRemoverForwardsViewUsesThroughPassthroughs) {
  absl::string_view hlo_string = R"(
HloModule PassthroughViewUses, is_scheduled=true

ENTRY main {
  p0 = f32[8,16]{1,0} parameter(0)
  p1 = f32[8,16]{1,0} parameter(1)
  u = f32[2,16]{1,0} parameter(2)
  z = s32[] constant(0)
  tok = token[] after-all()
  v_src = f32[8,16]{1,0} add(p0, p1)
  v_view = f32[2,16]{1,0:S(7)} dynamic-slice(v_src, z, z),
      dynamic_slice_sizes={2,16}
  v_pass = f32[2,16]{1,0:S(7)} custom-call(v_view),
      custom_call_target="passthrough"
  v_copy = f32[8,16]{1,0} copy(v_src)
  dus_v = f32[8,16]{1,0} dynamic-update-slice(v_copy, u, z, z)
  v_reader = f32[2,16]{1,0} negate(v_pass)
  outf_v = token[] outfeed(dus_v, tok)
  ROOT root = f32[2,16]{1,0} add(v_reader, u)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_,
                                             IsTestPassthroughCustomCall));
  SequentialHloOrdering ordering(module->schedule());
  CopyRemover copy_remover(*module, *alias_analysis, &alias_info_, &ordering,
                           /*execution_threads=*/{}, /*view_color=*/7);
  EXPECT_FALSE(
      copy_remover.TryElideCopy(FindInstruction(module.get(), "v_copy")));
}

// Verifies that a passthrough computation root stays live until its
// computation exits when the root is scheduled after an in-place update.
TEST_F(CopyInsertionTest, CopyRemoverKeepsPassthroughRootLiveUntilExit) {
  absl::string_view root_hlo = R"(
HloModule RootPassthroughElisionTest, is_scheduled=true

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  u = f32[2]{0} parameter(2)
  z = s32[] constant(0)
  tok = token[] after-all()
  x = f32[8]{0} add(p0, p1)
  c1 = f32[8]{0} copy(x)
  c_dus = f32[8]{0} copy(x)
  dus = f32[8]{0} dynamic-update-slice(c_dus, u, z)
  outf = token[] outfeed(dus, tok)
  m_root = f32[8]{0} custom-call(c1), custom_call_target="passthrough"
  ROOT c2 = f32[8]{0} copy(m_root)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> root_mod,
                       ParseAndReturnVerifiedModule(root_hlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> root_alias,
                       HloAliasAnalysis::Run(root_mod.get(), &alias_info_,
                                             IsTestPassthroughCustomCall));
  SequentialHloOrdering root_ordering(root_mod->schedule());
  CopyRemover root_remover(*root_mod, *root_alias, &alias_info_, &root_ordering,
                           /*execution_threads=*/{});
  EXPECT_TRUE(root_remover.TryElideCopy(FindInstruction(root_mod.get(), "c1")));
  ASSERT_OK(FindInstruction(root_mod.get(), "c1")
                ->ReplaceAllUsesWith(FindInstruction(root_mod.get(), "x")));
  EXPECT_TRUE(root_remover.TryElideCopy(FindInstruction(root_mod.get(), "c2")));
  root_mod->entry_computation()->set_root_instruction(
      FindInstruction(root_mod.get(), "m_root"));
  EXPECT_FALSE(
      root_remover.TryElideCopy(FindInstruction(root_mod.get(), "c_dus")));
}

// Verifies that `LiveRangeBefore` keeps a passthrough computation root live
// when an in-place update runs in a called subcomputation.
TEST_F(CopyInsertionTest,
       CopyRemoverKeepsPassthroughRootLiveAcrossCalleeUpdate) {
  absl::string_view root_call_hlo = R"(
HloModule RootPassthroughCallSubcompTest, is_scheduled=true

callee {
  cp0 = f32[8]{0} parameter(0)
  cp1 = f32[2]{0} parameter(1)
  cz = s32[] constant(0)
  ROOT cdus = f32[8]{0} dynamic-update-slice(cp0, cp1, cz)
}

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  u = f32[2]{0} parameter(2)
  tok = token[] after-all()
  x = f32[8]{0} add(p0, p1)
  c1 = f32[8]{0} copy(x)
  m_root = f32[8]{0} custom-call(c1), custom_call_target="passthrough"
  c_call = f32[8]{0} copy(x)
  call_op = f32[8]{0} call(c_call, u), to_apply=callee
  outf_call = token[] outfeed(call_op, tok)
  ROOT c2 = f32[8]{0} copy(m_root)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> root_call_mod,
                       ParseAndReturnVerifiedModule(root_call_hlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> root_call_alias,
                       HloAliasAnalysis::Run(root_call_mod.get(), &alias_info_,
                                             IsTestPassthroughCustomCall));
  SequentialHloOrdering root_call_ordering(root_call_mod->schedule());
  CopyRemover root_call_remover(*root_call_mod, *root_call_alias, &alias_info_,
                                &root_call_ordering, /*execution_threads=*/{});
  EXPECT_TRUE(root_call_remover.TryElideCopy(
      FindInstruction(root_call_mod.get(), "c1")));
  ASSERT_OK(
      FindInstruction(root_call_mod.get(), "c1")
          ->ReplaceAllUsesWith(FindInstruction(root_call_mod.get(), "x")));
  EXPECT_TRUE(root_call_remover.TryElideCopy(
      FindInstruction(root_call_mod.get(), "c2")));
  root_call_mod->entry_computation()->set_root_instruction(
      FindInstruction(root_call_mod.get(), "m_root"));
  EXPECT_FALSE(root_call_remover.TryElideCopy(
      FindInstruction(root_call_mod.get(), "c_call")));
}

// Verifies `same_list` copy elision (`merged.root_positions`) when an
// intervening conditional branch value lies between `src` and `dest` and `dest`
// holds a passthrough computation root whose root copy was already elided.
TEST_F(CopyInsertionTest,
       CopyRemoverKeepsPassthroughRootLiveInSameListElision) {
  absl::string_view same_list_hlo = R"(
HloModule SameListPassthroughRootTest, is_scheduled=true,
    input_output_alias={ {}: (1, {}) }

b0 {
  ROOT bp0 = f32[8]{0} parameter(0)
}

b1 {
  bp1 = f32[8]{0} parameter(0)
  ROOT b1_neg = f32[8]{0} negate(bp1)
}

ENTRY main {
  pred1 = pred[] parameter(0)
  p0 = f32[8]{0} parameter(1)
  p1 = f32[8]{0} parameter(2)
  tok = token[] after-all()
  cond0 = f32[8]{0} conditional(pred1, p0, p1),
      true_computation=b0, false_computation=b1
  outf = token[] outfeed(cond0, tok)
  c_mid = f32[8]{0} copy(p0)
  m_root = f32[8]{0} custom-call(c_mid), custom_call_target="passthrough"
  ROOT c_root = f32[8]{0} copy(m_root)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> same_mod,
                       ParseAndReturnVerifiedModule(same_list_hlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> same_alias,
                       HloAliasAnalysis::Run(same_mod.get(), &alias_info_,
                                             IsTestPassthroughCustomCall));
  SequentialHloOrdering same_ordering(same_mod->schedule());
  CopyRemover same_remover(*same_mod, *same_alias, &alias_info_, &same_ordering,
                           /*execution_threads=*/{});
  EXPECT_TRUE(
      same_remover.TryElideCopy(FindInstruction(same_mod.get(), "c_root")));
  same_mod->entry_computation()->set_root_instruction(
      FindInstruction(same_mod.get(), "m_root"));
  EXPECT_FALSE(
      same_remover.TryElideCopy(FindInstruction(same_mod.get(), "c_mid")));
}

// Verifies `ForceRuntimeOrder`'s `can_order` through array and tuple
// passthroughs and unordered root passthrough ordering on unscheduled modules.
TEST_F(CopyInsertionTest,
       CopyRemoverOrdersUnscheduledPassthroughsAndUnorderedRoot) {
  absl::string_view unscheduled_hlo = R"(
HloModule UnscheduledModifiesNonCopyTest

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  u = f32[2]{0} parameter(2)
  z = s32[] constant(0)
  tok = token[] after-all()
  x = f32[8]{0} add(p0, p1)
  x_pass = f32[8]{0} custom-call(x), custom_call_target="passthrough"
  dus = f32[8]{0} dynamic-update-slice(x_pass, u, z)
  c_save = f32[8]{0} copy(x)
  dus2 = f32[8]{0} dynamic-update-slice(c_save, u, z)
  outf = token[] outfeed(dus, tok)
  outf2 = token[] outfeed(dus2, outf)
  xt = f32[8]{0} subtract(p0, p1)
  tup_xt = (f32[8]{0}, f32[8]{0}) tuple(xt, p1)
  m_xt = (f32[8]{0}, f32[8]{0}) custom-call(tup_xt),
      custom_call_target="passthrough"
  gte_xt = f32[8]{0} get-tuple-element(m_xt), index=0
  dus_xt = f32[8]{0} dynamic-update-slice(gte_xt, u, z)
  c_save_tup = f32[8]{0} copy(xt)
  dus_xt2 = f32[8]{0} dynamic-update-slice(c_save_tup, u, z)
  outf_xt = token[] outfeed(dus_xt, outf2)
  outf_xt2 = token[] outfeed(dus_xt2, outf_xt)
  y = f32[8]{0} multiply(p0, p1)
  m_root = f32[8]{0} custom-call(y), custom_call_target="passthrough"
  c_dus_root = f32[8]{0} copy(y)
  dus_root = f32[8]{0} dynamic-update-slice(c_dus_root, u, z)
  outf3 = token[] outfeed(dus_root, outf_xt2)
  ROOT c_root = f32[8]{0} copy(m_root)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> unsch_mod,
                       ParseAndReturnVerifiedModule(unscheduled_hlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> unsch_alias,
                       HloAliasAnalysis::Run(unsch_mod.get(), &alias_info_,
                                             IsTestPassthroughCustomCall));
  DependencyHloOrdering dep_ordering(unsch_mod.get());
  CopyRemover unsch_remover(*unsch_mod, *unsch_alias, &alias_info_,
                            &dep_ordering, /*execution_threads=*/{});
  EXPECT_FALSE(
      unsch_remover.TryElideCopy(FindInstruction(unsch_mod.get(), "c_save")));
  EXPECT_FALSE(unsch_remover.TryElideCopy(
      FindInstruction(unsch_mod.get(), "c_save_tup")));
  EXPECT_TRUE(
      unsch_remover.TryElideCopy(FindInstruction(unsch_mod.get(), "c_root")));
  unsch_mod->entry_computation()->set_root_instruction(
      FindInstruction(unsch_mod.get(), "m_root"));
  EXPECT_FALSE(unsch_remover.TryElideCopy(
      FindInstruction(unsch_mod.get(), "c_dus_root")));
}

// Verifies overlap reporting without pushing an already ordered root
// definition into `unordered_ops` when another `src` use follows `dest`.
TEST_F(CopyInsertionTest, CopyRemoverReportsOverlapForFollowedRootDefinition) {
  absl::string_view root_def_hlo = R"(
HloModule RootDefinitionOverlapTest

branch_0 {
  ROOT p_b0 = f32[8]{0} parameter(0)
}

branch_1 {
  ROOT p_b1 = f32[8]{0} parameter(0)
}

ENTRY main {
  pred_param = pred[] parameter(0)
  p0 = f32[8]{0} parameter(1)
  ROOT r = (f32[8]{0}, f32[8]{0}) custom-call(p0), custom_call_target="two_out"
  gte0 = f32[8]{0} get-tuple-element(r), index=0
  gte1 = f32[8]{0} get-tuple-element(r), index=1
  instr2 = f32[8]{0} negate(gte1)
  idx = s32[] custom-call(instr2), custom_call_target="to_idx"
  u_use = f32[2]{0} dynamic-slice(gte0, idx), dynamic_slice_sizes={2}
  c = f32[8]{0} copy(gte0)
  cond = f32[8]{0} conditional(pred_param, instr2, c),
      true_computation=branch_0, false_computation=branch_1
  tok = token[] after-all()
  outf1 = token[] outfeed(u_use, tok)
  outf2 = token[] outfeed(cond, outf1)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> root_def_mod,
                       ParseAndReturnVerifiedModule(root_def_hlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> root_def_alias,
                       HloAliasAnalysis::Run(root_def_mod.get(), &alias_info_,
                                             IsTestPassthroughCustomCall));
  DependencyHloOrdering root_def_ordering(root_def_mod.get());
  CopyRemover root_def_remover(*root_def_mod, *root_def_alias, &alias_info_,
                               &root_def_ordering, /*execution_threads=*/{});
  EXPECT_FALSE(
      root_def_remover.TryElideCopy(FindInstruction(root_def_mod.get(), "c")));
}

// Verifies pure root definitions (`root_instr != def`) leave
// `value_definition` null so an unordered definition inside a called
// subcomputation does not set `r2.intercept` against an aliased
// entry root on modules without passthroughs.
TEST_F(CopyInsertionTest, CopyRemoverAllowsPureRootDefInSubcomputation) {
  absl::string_view aliased_root_hlo = R"(
HloModule PureRootDefNoSelfUseTest, input_output_alias={ {}: (1, {}) }

b0 {
  ROOT bp0 = f32[8]{0} parameter(0)
}

callee {
  cp1 = f32[8]{0} parameter(0)
  x = f32[8]{0} add(cp1, cp1)
  ROOT c_alias = f32[8]{0} copy(x)
}

b1 {
  bp1 = f32[8]{0} parameter(0)
  ROOT call_op = f32[8]{0} call(bp1), to_apply=callee
}

ENTRY main {
  pred_param = pred[] parameter(0)
  p0 = f32[8]{0} parameter(1)
  p1 = f32[8]{0} parameter(2)
  p2 = f32[8]{0} parameter(3)
  tok = token[] after-all()
  cond0 = f32[8]{0} conditional(pred_param, p0, p1),
      true_computation=b0, false_computation=b1
  outf = token[] outfeed(cond0, tok)
  ROOT r = f32[8]{0} negate(p2)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> aliased_mod,
                       ParseAndReturnVerifiedModule(aliased_root_hlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> aliased_alias,
                       HloAliasAnalysis::Run(aliased_mod.get(), &alias_info_));
  DependencyHloOrdering aliased_ordering(aliased_mod.get());
  CopyRemover aliased_remover(*aliased_mod, *aliased_alias, &alias_info_,
                              &aliased_ordering, /*execution_threads=*/{});
  EXPECT_TRUE(aliased_remover.TryElideCopy(
      FindInstruction(aliased_mod.get(), "c_alias")));
}

// Verifies `ForceRuntimeOrder`'s `can_order` through an SSA phi
// `kConditional` on an unscheduled module.
TEST_F(CopyInsertionTest, CopyRemoverOrdersUnscheduledPhiModifiesNonCopy) {
  absl::string_view phi_modifies_hlo = R"(
HloModule UnscheduledPhiModifiesNonCopyTest

b0 {
  ROOT bp0 = f32[8]{0} parameter(0)
}

b1 {
  ROOT bp1 = f32[8]{0} parameter(0)
}

ENTRY main {
  pred_param = pred[] parameter(0)
  p0 = f32[8]{0} parameter(1)
  p1 = f32[8]{0} parameter(2)
  u = f32[2]{0} parameter(3)
  z = s32[] constant(0)
  tok = token[] after-all()
  x = f32[8]{0} add(p0, p1)
  y = f32[8]{0} multiply(p0, p1)
  cond_phi = f32[8]{0} conditional(pred_param, x, y),
      true_computation=b0, false_computation=b1
  dus_phi = f32[8]{0} dynamic-update-slice(cond_phi, u, z)
  c_save_phi = f32[8]{0} copy(x)
  dus_save_phi = f32[8]{0} dynamic-update-slice(c_save_phi, u, z)
  outf1 = token[] outfeed(dus_phi, tok)
  ROOT outf2 = token[] outfeed(dus_save_phi, outf1)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> phi_mod,
                       ParseAndReturnVerifiedModule(phi_modifies_hlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> phi_alias,
                       HloAliasAnalysis::Run(phi_mod.get(), &alias_info_,
                                             IsTestPassthroughCustomCall));
  DependencyHloOrdering phi_ordering(phi_mod.get());
  CopyRemover phi_remover(*phi_mod, *phi_alias, &alias_info_, &phi_ordering,
                          /*execution_threads=*/{});
  EXPECT_FALSE(
      phi_remover.TryElideCopy(FindInstruction(phi_mod.get(), "c_save_phi")));
}

TEST_F(CopyInsertionTest, ElidesCopyAfterConditionalRoot) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule ConditionalRootFalseInterference, is_scheduled=true

b0 {
  bp0 = f32[8]{0} parameter(0)
  ROOT r0 = f32[8]{0} negate(bp0)
}

b1 {
  bp1 = f32[8]{0} parameter(0)
  ROOT r1 = f32[8]{0} add(bp1, bp1)
}

ENTRY main {
  pred_param = pred[] parameter(0)
  p0 = f32[8]{0} parameter(1)
  p1 = f32[8]{0} parameter(2)
  u = f32[2]{0} parameter(3)
  z = s32[] constant(0)
  cond = f32[8]{0} conditional(pred_param, p0, p1), true_computation=b0,
      false_computation=b1
  c = f32[8]{0} copy(cond)
  dus = f32[8]{0} dynamic-update-slice(c, u, z)
  ROOT out = f32[8]{0} negate(dus)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  SequentialHloOrdering ordering(module->schedule());
  CopyRemover copy_remover(*module, *alias_analysis, &alias_info_, &ordering,
                           /*execution_threads=*/{});
  EXPECT_TRUE(copy_remover.TryElideCopy(FindInstruction(module.get(), "c")));
}

TEST_F(CopyInsertionTest, RootAfterEndDoesNotForceBackwardControlOrder) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule RootAfterEndForcedOrderCycle

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  u = f32[2]{0} parameter(1)
  z = s32[] constant(0)
  ROOT r = f32[8]{0} add(p0, p0)
  c = f32[8]{0} copy(r)
  dus = f32[8]{0} dynamic-update-slice(c, u, z)
  tok = token[] after-all()
  outf = token[] outfeed(dus, tok)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  DependencyHloOrdering ordering(module.get());
  CopyRemover copy_remover(*module, *alias_analysis, &alias_info_, &ordering,
                           /*execution_threads=*/{});
  EXPECT_FALSE(copy_remover.TryElideCopy(FindInstruction(module.get(), "c")));
}

TEST_F(CopyInsertionTest, PreservesSecondCopyWhenRootCopyIsElidedFirst) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule ElidedRootCopyLosesRootPosition, is_scheduled=true

ENTRY main {
  p0 = f32[8]{0} parameter(0)
  p1 = f32[8]{0} parameter(1)
  u = f32[2]{0} parameter(2)
  z = s32[] constant(0)
  t = token[] after-all()
  x = f32[8]{0} add(p0, p1)
  ROOT c_root = f32[8]{0} copy(x)
  c2 = f32[8]{0} copy(x)
  dus = f32[8]{0} dynamic-update-slice(c2, u, z)
  outf = token[] outfeed(dus, t)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  SequentialHloOrdering ordering(module->schedule());
  CopyRemover copy_remover(*module, *alias_analysis, &alias_info_, &ordering,
                           /*execution_threads=*/{});
  HloInstruction* c_root = FindInstruction(module.get(), "c_root");
  EXPECT_TRUE(copy_remover.TryElideCopy(c_root));
  ASSERT_OK(c_root->ReplaceAllUsesWith(c_root->mutable_operand(0)));
  EXPECT_FALSE(copy_remover.TryElideCopy(FindInstruction(module.get(), "c2")));
}

TEST_F(CopyInsertionTest,
       DoesNotElideAliasedParamCopyBeforeNonInPlaceInstruction) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule AliasedParamNonInPlace, is_scheduled=true,
    input_output_alias={ {0}: (0, {}, may-alias) }

ENTRY main {
  p0 = f32[4,4]{1,0} parameter(0)
  copy = f32[4,4]{1,0} copy(p0)
  transpose = f32[4,4]{1,0} transpose(copy), dimensions={1,0}
  ROOT tuple = (f32[4,4]{1,0}) tuple(transpose)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  SequentialHloOrdering ordering(module->schedule());
  CopyRemover copy_remover(*module, *alias_analysis, &alias_info_, &ordering,
                           /*execution_threads=*/{});
  EXPECT_FALSE(
      copy_remover.TryElideCopy(FindInstruction(module.get(), "copy")));
}

TEST_F(CopyInsertionTest,
       DoesNotElideAliasedOutputCopyAfterNonInPlaceInstruction) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule AliasedOutputNonInPlace, is_scheduled=true,
    input_output_alias={ {0}: (0, {}, may-alias) }

ENTRY main {
  p0 = f32[4,4]{1,0} parameter(0)
  transpose = f32[4,4]{1,0} transpose(p0), dimensions={1,0}
  copy = f32[4,4]{1,0} copy(transpose)
  ROOT tuple = (f32[4,4]{1,0}) tuple(copy)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  SequentialHloOrdering ordering(module->schedule());
  CopyRemover copy_remover(*module, *alias_analysis, &alias_info_, &ordering,
                           /*execution_threads=*/{});
  EXPECT_FALSE(
      copy_remover.TryElideCopy(FindInstruction(module.get(), "copy")));
}

TEST_F(CopyInsertionTest, DoesNotElideCopyBeforeNonInPlaceWhileBodyOp) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule WhileBodyNonInPlace, is_scheduled=true

cond {
  cp = f32[4,4]{1,0} parameter(0)
  ROOT done = pred[] constant(false)
}

body {
  bp = f32[4,4]{1,0} parameter(0)
  c_body = f32[4,4]{1,0} copy(bp)
  ROOT transpose = f32[4,4]{1,0} transpose(c_body), dimensions={1,0}
}

ENTRY main {
  p0 = f32[4,4]{1,0} parameter(0)
  c_init = f32[4,4]{1,0} copy(p0)
  ROOT loop = f32[4,4]{1,0} while(c_init), condition=cond, body=body
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  SequentialHloOrdering ordering(module->schedule());
  CopyRemover copy_remover(*module, *alias_analysis, &alias_info_, &ordering,
                           /*execution_threads=*/{});
  EXPECT_FALSE(
      copy_remover.TryElideCopy(FindInstruction(module.get(), "c_body")));
}

TEST_F(CopyInsertionTest,
       DoesNotElideCopyWhenInPlaceUserAlsoReadsSourceOperand) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule InPlaceUserAlsoReadsSource

ENTRY main {
  p0 = f32[4,4]{1,0} parameter(0)
  c0 = s32[] constant(0)
  copy = f32[4,4]{1,0} copy(p0)
  ROOT dus = f32[4,4]{1,0} dynamic-update-slice(copy, p0, c0, c0)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  DependencyHloOrdering ordering(module.get());
  CopyRemover copy_remover(*module, *alias_analysis, &alias_info_, &ordering,
                           /*execution_threads=*/{});
  EXPECT_FALSE(
      copy_remover.TryElideCopy(FindInstruction(module.get(), "copy")));
}

TEST_F(CopyInsertionTest,
       ElidesAliasedParamCopyBeforeInPlaceOpWithUnorderedReader) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule AliasedParamInPlaceUnorderedReader,
    input_output_alias={ {0}: (0, {}, may-alias) }

ENTRY main {
  p0 = f32[4,4]{1,0} parameter(0)
  copy = f32[4,4]{1,0} copy(p0)
  reader = f32[4,4]{1,0} add(copy, copy)
  neg = f32[4,4]{1,0} negate(copy)
  ROOT tuple = (f32[4,4]{1,0}, f32[4,4]{1,0}) tuple(neg, reader)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  DependencyHloOrdering ordering(module.get());
  CopyRemover copy_remover(*module, *alias_analysis, &alias_info_, &ordering,
                           /*execution_threads=*/{});
  EXPECT_TRUE(copy_remover.TryElideCopy(FindInstruction(module.get(), "copy")));
  const HloInstruction* neg = FindInstruction(module.get(), "neg");
  const HloInstruction* reader = FindInstruction(module.get(), "reader");
  EXPECT_THAT(neg->control_predecessors(), ::testing::ElementsAre(reader));
}

TEST_F(CopyInsertionTest,
       PostSchedulingCopyRemovalPreservesAliasedParamTransposeCopies) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule AliasedParamScheduledTransposes, is_scheduled=true,
    input_output_alias={ {0}: (0, {}, may-alias), {1}: (1, {}, may-alias) }

ENTRY main {
  p0 = f32[4,4]{1,0} parameter(0)
  p1 = f32[4,4]{1,0} parameter(1)
  c0 = f32[4,4]{1,0} copy(p0)
  t0 = f32[4,4]{1,0} transpose(c0), dimensions={1,0}
  c1 = f32[4,4]{1,0} copy(p1)
  t1 = f32[4,4]{1,0} transpose(c1), dimensions={1,0}
  ROOT tuple = (f32[4,4]{1,0}, f32[4,4]{1,0}) tuple(t0, t1)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  CopyInsertion copy_insertion(&alias_info_);
  ASSERT_OK(copy_insertion.RemoveUnnecessaryCopies(module.get()));
  EXPECT_EQ(FindInstruction(module.get(), "t0")->operand(0),
            FindInstruction(module.get(), "c0"));
  EXPECT_EQ(FindInstruction(module.get(), "t1")->operand(0),
            FindInstruction(module.get(), "c1"));
}

}  // namespace
}  // namespace xla
