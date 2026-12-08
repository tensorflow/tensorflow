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

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "xla/backends/cpu/codegen/ir_compiler.h"
#include "xla/backends/cpu/codegen/target_machine_features.h"
#include "xla/backends/cpu/runtime/kernel_thunk.h"
#include "xla/backends/cpu/runtime/thunk.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/cpu/transforms/cpu_instruction_fusion.h"
#include "xla/codegen/device_spec.h"
#include "xla/debug_options_flags.h"
#include "xla/error_spec.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/cpu/cpu_compiler.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/service/executable.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/hlo_pjrt_test_base.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tsl/platform/test.h"
#include "xla/types.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace cpu {
namespace {

class CpuFusionTest : public HloTestBase {
 protected:
  ErrorSpec error_spec_{0.0001, 1e-5};
  AliasInfo alias_info_;

 private:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloTestBase::GetDebugOptionsForTest();
    debug_options.add_xla_disable_hlo_passes("layout-assignment");
    return debug_options;
  }
};

TEST_F(CpuFusionTest, FuseTwoElementwiseOps) {
  auto builder = HloComputation::Builder(TestName());
  auto input_literal1 = LiteralUtil::CreateR1<float>({1.0, 2.0, 3.0});
  auto input_literal2 = LiteralUtil::CreateR1<float>({-2.0, -42.0, 2.0});
  Shape vshape = input_literal1.shape();

  auto input1 = builder.AddInstruction(
      HloInstruction::CreateConstant(std::move(input_literal1)));
  auto input2 = builder.AddInstruction(
      HloInstruction::CreateConstant(std::move(input_literal2)));

  auto add1 = builder.AddInstruction(
      HloInstruction::CreateBinary(vshape, HloOpcode::kAdd, input1, input2));
  builder.AddInstruction(
      HloInstruction::CreateUnary(vshape, HloOpcode::kNegate, add1));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  CpuInstructionFusion fusion(&alias_info_);
  EXPECT_TRUE(fusion.Run(module.get()).value());

  // The computation root instruction was fused. Verify the fusion instruction
  // is now the root.
  auto computation = module->entry_computation();
  auto fusion_instruction = computation->root_instruction();
  EXPECT_EQ(HloOpcode::kFusion, fusion_instruction->opcode());
  EXPECT_EQ(HloOpcode::kNegate,
            fusion_instruction->fused_expression_root()->opcode());
  // There should be four fused instructions: 2 parameters, the add, and the
  // negate.
  EXPECT_EQ(4, fusion_instruction->fused_instruction_count());

  // Compile and execute the computation.
  ASSERT_OK_AND_ASSIGN(const Literal result, Execute(std::move(module), {}));

  // Check the output correctness.
  LiteralTestUtil::ExpectR1Near<float>({1.0, 40.0, -5.0}, result, error_spec_);
}

TEST_F(CpuFusionTest, FuseElementwiseOpChain) {
  auto builder = HloComputation::Builder(TestName());
  auto input_literal = LiteralUtil::CreateR1<float>({-1.5, -2.5, -3.0});
  Shape vshape = input_literal.shape();

  auto input = builder.AddInstruction(
      HloInstruction::CreateConstant(std::move(input_literal)));
  auto negate = builder.AddInstruction(
      HloInstruction::CreateUnary(vshape, HloOpcode::kNegate, input));
  auto ceil = builder.AddInstruction(
      HloInstruction::CreateUnary(vshape, HloOpcode::kCeil, negate));
  auto exp = builder.AddInstruction(
      HloInstruction::CreateUnary(vshape, HloOpcode::kExp, ceil));
  auto floor = builder.AddInstruction(
      HloInstruction::CreateUnary(vshape, HloOpcode::kFloor, exp));
  auto two = builder.AddInstruction(HloInstruction::CreateBroadcast(
      vshape,
      builder.AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(2.0))),
      {}));
  builder.AddInstruction(
      HloInstruction::CreateBinary(vshape, HloOpcode::kMultiply, two, floor));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  CpuInstructionFusion fusion(&alias_info_);
  EXPECT_TRUE(fusion.Run(module.get()).value());

  // The computation root instruction was fused. Verify the fusion instruction
  // is now the root.
  auto computation = module->entry_computation();
  auto fusion_instruction = computation->root_instruction();
  EXPECT_EQ(HloOpcode::kFusion, fusion_instruction->opcode());
  EXPECT_EQ(HloOpcode::kMultiply,
            fusion_instruction->fused_expression_root()->opcode());
  // There should be 8 fused instructions: 2 parameters and the fused
  // operations.
  EXPECT_EQ(8, fusion_instruction->fused_instruction_count());

  // Compile and execute the computation.
  ASSERT_OK_AND_ASSIGN(const Literal result, Execute(std::move(module), {}));

  // Check the output correctness.
  LiteralTestUtil::ExpectR1Near<float>({14.0, 40.0, 40.0}, result, error_spec_);
}

TEST_F(CpuFusionTest, ElementwiseOpChainWithNonfusibleInstruction) {
  // Test a chain of fusible ops with a non-fusible op (a reduce) thrown in the
  // middle.
  auto module = CreateNewVerifiedModule();
  auto builder = HloComputation::Builder(TestName());
  auto input_literal = LiteralUtil::CreateR1<float>({-1.5, -2.5, -3.0});
  Shape vshape = input_literal.shape();

  auto input = builder.AddInstruction(
      HloInstruction::CreateConstant(std::move(input_literal)));
  auto negate = builder.AddInstruction(
      HloInstruction::CreateUnary(vshape, HloOpcode::kNegate, input));
  auto ceil = builder.AddInstruction(
      HloInstruction::CreateUnary(vshape, HloOpcode::kCeil, negate));

  auto cshape = ShapeUtil::MakeShape(F32, {6});
  auto concatenate = builder.AddInstruction(
      HloInstruction::CreateConcatenate(cshape, {ceil, ceil}, /*dimension=*/0));

  // Build an x+y computation to use in a reduce.
  Shape r0f32 = ShapeUtil::MakeShape(F32, {});
  auto embedded_builder = HloComputation::Builder("f32+f32");
  embedded_builder.AddInstruction(HloInstruction::CreateBinary(
      r0f32, HloOpcode::kAdd,
      embedded_builder.AddInstruction(
          HloInstruction::CreateParameter(0, r0f32, "x")),
      embedded_builder.AddInstruction(
          HloInstruction::CreateParameter(1, r0f32, "y"))));
  auto add_f32 = module->AddEmbeddedComputation(embedded_builder.Build());

  Window window;
  WindowDimension* window_dimension = window.add_dimensions();
  window_dimension->set_size(1);
  window_dimension->set_stride(1);
  window_dimension->set_base_dilation(1);
  window_dimension->set_window_dilation(1);
  // This is a nop reduction.
  auto reduce = builder.AddInstruction(HloInstruction::CreateReduceWindow(
      cshape, concatenate,
      /*init_value=*/
      builder.AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(0))),
      window, add_f32));

  auto exp = builder.AddInstruction(
      HloInstruction::CreateUnary(cshape, HloOpcode::kExp, reduce));
  auto floor = builder.AddInstruction(
      HloInstruction::CreateUnary(cshape, HloOpcode::kFloor, exp));
  auto two = builder.AddInstruction(HloInstruction::CreateBroadcast(
      cshape,
      builder.AddInstruction(
          HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(2.0))),
      {}));
  builder.AddInstruction(
      HloInstruction::CreateBinary(cshape, HloOpcode::kMultiply, two, floor));

  module->AddEntryComputation(builder.Build());

  CpuInstructionFusion fusion(&alias_info_);
  EXPECT_TRUE(fusion.Run(module.get()).value());

  // The computation root instruction was fused. Verify the fusion instruction
  // is now the root.
  auto computation = module->entry_computation();

  auto fusion_instruction1 = computation->root_instruction();
  EXPECT_EQ(HloOpcode::kFusion, fusion_instruction1->opcode());
  EXPECT_EQ(HloOpcode::kMultiply,
            fusion_instruction1->fused_expression_root()->opcode());
  // There should be 6 fused instructions in the root fusion instruction: 2
  // parameters, multiply, floor, and exp.
  EXPECT_EQ(6, fusion_instruction1->fused_instruction_count())
      << fusion_instruction1->fused_instructions_computation()->ToString();

  auto fusion_instruction2 = reduce->operand(0);
  EXPECT_EQ(HloOpcode::kFusion, fusion_instruction1->opcode());
  EXPECT_EQ(HloOpcode::kConcatenate,
            fusion_instruction2->fused_expression_root()->opcode());
  // There should be 5 fused instructions in the second fusion instruction: 1
  // parameter, negate, ceil and concat.
  EXPECT_EQ(4, fusion_instruction2->fused_instruction_count())
      << fusion_instruction2->fused_instructions_computation()->ToString();

  // Compile and execute the computation.
  ASSERT_OK_AND_ASSIGN(const Literal result, Execute(std::move(module), {}));

  // Check the output correctness.
  LiteralTestUtil::ExpectR1Near<float>({14.0, 40.0, 40.0, 14.0, 40.0, 40.0},
                                       result, error_spec_);
}

TEST_F(CpuFusionTest, TestOperandOrderToAvoidDuplication) {
  // Test that the operands of an instruction to be fused are considered in the
  // proper order to avoid duplication. Test input:
  //
  //   constant = {...}
  //   negate    = neg(constant)
  //   ceil      = ceil(negate)
  //   add1      = add(negate, ceil)
  //   add2      = add(ceil, negate)
  //
  // In this example, the operands of both add1 and add2 should be fused in the
  // order {ceil, negate} even though they have different orders in their
  // operand vectors. Test for this problem by counting the number of nodes in
  // each fusion instruction to ensure that negate is not duplicated.
  auto builder = HloComputation::Builder(TestName());
  auto input_literal = LiteralUtil::CreateR1<float>({1.0, 2.0, 3.0});
  Shape vshape = input_literal.shape();

  auto constant = builder.AddInstruction(
      HloInstruction::CreateConstant(std::move(input_literal)));
  auto negate = builder.AddInstruction(
      HloInstruction::CreateUnary(vshape, HloOpcode::kNegate, constant));
  auto ceil = builder.AddInstruction(
      HloInstruction::CreateUnary(vshape, HloOpcode::kCeil, negate));

  auto add1 = builder.AddInstruction(
      HloInstruction::CreateBinary(vshape, HloOpcode::kMultiply, negate, ceil));
  auto add2 = builder.AddInstruction(
      HloInstruction::CreateBinary(vshape, HloOpcode::kMultiply, ceil, negate));

  // Tie together the two adds with a tuple to create a single root.
  auto result =
      builder.AddInstruction(HloInstruction::CreateTuple({add1, add2}));

  // Create computation and module.
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  // Run fusion.
  CpuInstructionFusion fusion(&alias_info_);
  EXPECT_TRUE(fusion.Run(module.get()).value());

  auto fusion1 = result->operand(0);
  auto fusion2 = result->operand(1);
  EXPECT_EQ(HloOpcode::kFusion, fusion1->opcode());
  EXPECT_EQ(HloOpcode::kFusion, fusion2->opcode());

  // Each fusion instruction should have 4 fused instruction inside: add, ceil,
  // negate, and the fused parameter.
  EXPECT_EQ(4, fusion1->fused_instruction_count());
  EXPECT_EQ(4, fusion2->fused_instruction_count());

  // The fusion has a single constant parameter.
  EXPECT_EQ(1, fusion1->operand_count());
  EXPECT_EQ(1, fusion2->operand_count());
}

TEST_F(CpuFusionTest, DoNotDuplicateExpensiveOps) {
  // Verify that expensive operations will not be fused if the fusion results in
  // duplication. Test code:
  //
  //   constant = 42.0
  //   exp1 = exp(constant)
  //   negate1 = negate(exp1)
  //   exp2 = exp(constant)
  //   negate2 = negate(exp2)
  //   tuple = tuple(negate1, negate2, exp2)
  //
  // exp1 should be fused down into negate1, but exp2 will not be fused into
  // negate2 because this will result in duplication of the expensive exp
  // computation. The duplication is caused by the other use of exp2 in the
  // tuple.
  auto builder = HloComputation::Builder(TestName());
  auto input_literal1 = LiteralUtil::CreateR1<float>({1.0, 2.0, 3.0});
  auto input_literal2 = LiteralUtil::CreateR1<float>({-2.0, -42.0, 2.0});
  auto constant = builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<float>(42.0)));
  Shape shape = constant->shape();

  auto exp1 = builder.AddInstruction(
      HloInstruction::CreateUnary(shape, HloOpcode::kExp, constant));
  auto negate1 = builder.AddInstruction(
      HloInstruction::CreateUnary(shape, HloOpcode::kNegate, exp1));

  auto exp2 = builder.AddInstruction(
      HloInstruction::CreateUnary(shape, HloOpcode::kExp, constant));
  auto negate2 = builder.AddInstruction(
      HloInstruction::CreateUnary(shape, HloOpcode::kNegate, exp2));

  auto tuple = builder.AddInstruction(
      HloInstruction::CreateTuple({negate1, negate2, exp2}));

  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(builder.Build());

  CpuInstructionFusion fusion(&alias_info_);
  EXPECT_TRUE(fusion.Run(module.get()).value());

  // The only fusion instruction should be operand 0 of the tuple (formerly
  // negate1).
  EXPECT_EQ(HloOpcode::kFusion, tuple->operand(0)->opcode());
  EXPECT_EQ(HloOpcode::kNegate, tuple->operand(1)->opcode());
  EXPECT_EQ(HloOpcode::kExp, tuple->operand(2)->opcode());

  auto fusion_inst = tuple->operand(0);
  // There should be three fused instructions: negate2, exp2, and the fused
  // constant.
  EXPECT_EQ(3, fusion_inst->fused_instruction_count());
  EXPECT_EQ(0, fusion_inst->operand_count());
}

TEST_F(CpuFusionTest, DynamicUpdateSliceOutOfPlace) {
  const char* const hlo_string = R"(
HloModule OutOfPlaceDus

dus_fusion {
  base = f32[4,4] parameter(0)
  update = f32[2,2] parameter(1)
  idx0 = s32[] parameter(2)
  idx1 = s32[] parameter(3)
  ROOT dus = f32[4,4] dynamic-update-slice(base, update, idx0, idx1)
}

ENTRY main {
  p0 = f32[4,4] parameter(0)
  p1 = f32[2,2] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  fusion = f32[4,4] fusion(p0, p1, p2, p3), kind=kLoop, calls=dus_fusion
  neg = f32[4,4] negate(p0)
  ROOT tuple = (f32[4,4], f32[4,4]) tuple(fusion, neg)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  auto p0_literal = LiteralUtil::CreateR2<float>({
      {1.0f, 2.0f, 3.0f, 4.0f},
      {5.0f, 6.0f, 7.0f, 8.0f},
      {9.0f, 10.0f, 11.0f, 12.0f},
      {13.0f, 14.0f, 15.0f, 16.0f},
  });
  auto p1_literal = LiteralUtil::CreateR2<float>({
      {100.0f, 200.0f},
      {300.0f, 400.0f},
  });
  auto p2_literal = LiteralUtil::CreateR0<int32_t>(1);
  auto p3_literal = LiteralUtil::CreateR0<int32_t>(1);

  ASSERT_OK_AND_ASSIGN(const Literal result,
                       Execute(std::move(module), {&p0_literal, &p1_literal,
                                                   &p2_literal, &p3_literal}));

  LiteralTestUtil::ExpectR2Near<float>({{1.0f, 2.0f, 3.0f, 4.0f},
                                        {5.0f, 100.0f, 200.0f, 8.0f},
                                        {9.0f, 300.0f, 400.0f, 12.0f},
                                        {13.0f, 14.0f, 15.0f, 16.0f}},
                                       LiteralSlice(result, {0}), error_spec_);

  LiteralTestUtil::ExpectR2Near<float>({{-1.0f, -2.0f, -3.0f, -4.0f},
                                        {-5.0f, -6.0f, -7.0f, -8.0f},
                                        {-9.0f, -10.0f, -11.0f, -12.0f},
                                        {-13.0f, -14.0f, -15.0f, -16.0f}},
                                       LiteralSlice(result, {1}), error_spec_);
}

TEST_F(CpuFusionTest, DynamicUpdateSliceOutOfPlaceWithBitcast) {
  const char* const hlo_string = R"(
HloModule OutOfPlaceDusWithBitcast

dus_fusion {
  base = f32[16] parameter(0)
  bitcast_base = f32[4,4] bitcast(base)
  update = f32[2,2] parameter(1)
  idx0 = s32[] parameter(2)
  idx1 = s32[] parameter(3)
  dus = f32[4,4] dynamic-update-slice(bitcast_base, update, idx0, idx1)
  ROOT bitcast_dus = f32[16] bitcast(dus)
}

ENTRY main {
  p0 = f32[16] parameter(0)
  p1 = f32[2,2] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  fusion = f32[16] fusion(p0, p1, p2, p3), kind=kLoop, calls=dus_fusion
  neg = f32[16] negate(p0)
  ROOT tuple = (f32[16], f32[16]) tuple(fusion, neg)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  auto p0_literal = LiteralUtil::CreateR1<float>({
      1.0f,
      2.0f,
      3.0f,
      4.0f,
      5.0f,
      6.0f,
      7.0f,
      8.0f,
      9.0f,
      10.0f,
      11.0f,
      12.0f,
      13.0f,
      14.0f,
      15.0f,
      16.0f,
  });
  auto p1_literal = LiteralUtil::CreateR2<float>({
      {100.0f, 200.0f},
      {300.0f, 400.0f},
  });
  auto p2_literal = LiteralUtil::CreateR0<int32_t>(1);
  auto p3_literal = LiteralUtil::CreateR0<int32_t>(1);

  ASSERT_OK_AND_ASSIGN(const Literal result,
                       Execute(std::move(module), {&p0_literal, &p1_literal,
                                                   &p2_literal, &p3_literal}));

  LiteralTestUtil::ExpectR1Near<float>(
      {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 100.0f, 200.0f, 8.0f, 9.0f, 300.0f, 400.0f,
       12.0f, 13.0f, 14.0f, 15.0f, 16.0f},
      LiteralSlice(result, {0}), error_spec_);

  LiteralTestUtil::ExpectR1Near<float>(
      {-1.0f, -2.0f, -3.0f, -4.0f, -5.0f, -6.0f, -7.0f, -8.0f, -9.0f, -10.0f,
       -11.0f, -12.0f, -13.0f, -14.0f, -15.0f, -16.0f},
      LiteralSlice(result, {1}), error_spec_);
}

TEST_F(CpuFusionTest, ScatterFusionZeroUpdates) {
  // Run an unfused variadic zero update scatter through the full CPU HLO
  // pipeline with algebraic simplification disabled so ScatterSimplifier,
  // FusionWrapper, CopyInsertion, and CpuScatterFusion all handle it.
  constexpr absl::string_view kUnfusedVariadicZeroUpdatesHlo = R"hlo(
    HloModule UnfusedVariadicZeroUpdates

    reducer {
      lhs0 = s32[] parameter(0)
      lhs1 = f64[] parameter(1)
      rhs0 = s32[] parameter(2)
      rhs1 = f64[] parameter(3)
      sum0 = s32[] add(lhs0, rhs0)
      sum1 = f64[] add(lhs1, rhs1)
      ROOT out = (s32[], f64[]) tuple(sum0, sum1)
    }

    ENTRY main {
      op0 = s32[3,2]{1,0} parameter(0)
      op1 = f64[3,2]{1,0} parameter(1)
      idx = s32[0]{0} parameter(2)
      upd0 = s32[0,2]{1,0} parameter(3)
      upd1 = f64[0,2]{1,0} parameter(4)
      ROOT scatter = (s32[3,2]{1,0}, f64[3,2]{1,0}) scatter(
          op0, op1, idx, upd0, upd1),
        update_window_dims={1},
        inserted_window_dims={0},
        scatter_dims_to_operand_dims={0},
        index_vector_dim=1,
        to_apply=reducer
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> variadic_module,
      ParseAndReturnVerifiedModule(kUnfusedVariadicZeroUpdatesHlo));
  variadic_module->mutable_config()
      .mutable_debug_options()
      .add_xla_disable_hlo_passes("algsimp");
  Literal operand = LiteralUtil::CreateR2<int32_t>({{1, 2}, {3, 4}, {5, 6}});
  Literal op1 =
      LiteralUtil::CreateR2<double>({{1.5, 2.5}, {3.5, 4.5}, {5.5, 6.5}});
  Literal idx_1d = LiteralUtil::CreateR1<int32_t>({});
  Literal upd0(ShapeUtil::MakeShape(S32, {0, 2}));
  Literal upd1(ShapeUtil::MakeShape(F64, {0, 2}));
  ASSERT_OK_AND_ASSIGN(const Literal variadic_result,
                       Execute(std::move(variadic_module),
                               {&operand, &op1, &idx_1d, &upd0, &upd1}));
  EXPECT_EQ(LiteralSlice(variadic_result, {0}), operand);
  EXPECT_EQ(LiteralSlice(variadic_result, {1}), op1);
}

TEST_F(CpuFusionTest, ScatterFusionZeroSizedUpdateSlice) {
  // Wrapped fusion on a zero sized operand (distinct from the unfused case
  // below because ZeroSizedHloElimination folds zero sized outputs).
  constexpr absl::string_view kZeroSizedOperandHlo = R"hlo(
    HloModule ScatterFusionZeroSliceZeroOperand

    add_s32 {
      lhs = s32[] parameter(0)
      rhs = s32[] parameter(1)
      ROOT sum = s32[] add(lhs, rhs)
    }

    scatter_computation {
      operand = s32[3,0]{1,0} parameter(0)
      indices = s32[2,1]{1,0} parameter(1)
      updates = s32[2,1,0]{2,1,0} parameter(2)
      ROOT scatter = s32[3,0]{1,0} scatter(operand, indices, updates),
        update_window_dims={1,2},
        inserted_window_dims={},
        scatter_dims_to_operand_dims={0},
        index_vector_dim=1,
        to_apply=add_s32
    }

    ENTRY main {
      p0 = s32[3,0]{1,0} parameter(0)
      operand_copy = s32[3,0]{1,0} copy(p0)
      p1 = s32[2,1]{1,0} parameter(1)
      p2 = s32[2,1,0]{2,1,0} parameter(2)
      ROOT wrapped_scatter = s32[3,0]{1,0} fusion(operand_copy, p1, p2),
        kind=kLoop, calls=scatter_computation
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> empty_operand_module,
                       ParseAndReturnVerifiedModule(kZeroSizedOperandHlo));
  Literal empty_operand(ShapeUtil::MakeShape(S32, {3, 0}));
  Literal empty_op_indices = LiteralUtil::CreateR2<int32_t>({{0}, {2}});
  Literal empty_op_updates(ShapeUtil::MakeShape(S32, {2, 1, 0}));
  ASSERT_OK_AND_ASSIGN(
      const Literal empty_result,
      Execute(std::move(empty_operand_module),
              {&empty_operand, &empty_op_indices, &empty_op_updates},
              /*run_hlo_passes=*/false));
  EXPECT_EQ(empty_result, empty_operand);

  // Full CPU HLO pipeline with algebraic simplification disabled on a zero
  // sized update slice into a populated operand.
  constexpr absl::string_view kUnfusedZeroSliceHlo = R"hlo(
    HloModule UnfusedZeroSliceScatter

    add_s32 {
      lhs = s32[] parameter(0)
      rhs = s32[] parameter(1)
      ROOT sum = s32[] add(lhs, rhs)
    }

    ENTRY main {
      operand = s32[3,4]{1,0} parameter(0)
      indices = s32[2,2]{1,0} parameter(1)
      updates = s32[2,0]{1,0} parameter(2)
      ROOT scatter = s32[3,4]{1,0} scatter(operand, indices, updates),
        update_window_dims={1},
        inserted_window_dims={0},
        scatter_dims_to_operand_dims={0,1},
        index_vector_dim=1,
        to_apply=add_s32
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> unfused_module,
                       ParseAndReturnVerifiedModule(kUnfusedZeroSliceHlo));
  unfused_module->mutable_config()
      .mutable_debug_options()
      .add_xla_disable_hlo_passes("algsimp");
  Literal operand = LiteralUtil::CreateR2<int32_t>(
      {{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}});
  Literal indices = LiteralUtil::CreateR2<int32_t>({{1, 2}, {9, 9}});
  Literal updates_2d(ShapeUtil::MakeShape(S32, {2, 0}));
  ASSERT_OK_AND_ASSIGN(
      const Literal unfused_result,
      Execute(std::move(unfused_module), {&operand, &indices, &updates_2d}));
  EXPECT_EQ(unfused_result, operand);
}

TEST_F(CpuFusionTest, ScatterFusionRankZeroScalarOperands) {
  // Unfused variadic rank 0 scatter going through the full CPU HLO pipeline
  // (ScatterSimplifier + FusionWrapper + CpuScatterFusion).
  constexpr absl::string_view kUnfusedVariadicRankZeroHlo = R"hlo(
    HloModule UnfusedVariadicRankZeroScatter

    reducer {
      lhs0 = s32[] parameter(0)
      lhs1 = f64[] parameter(1)
      rhs0 = s32[] parameter(2)
      rhs1 = f64[] parameter(3)
      sum0 = s32[] add(lhs0, rhs0)
      sum1 = f64[] add(lhs1, rhs1)
      ROOT out = (s32[], f64[]) tuple(sum0, sum1)
    }

    ENTRY main {
      op0 = s32[] parameter(0)
      op1 = f64[] parameter(1)
      idx = s32[2,2,0]{2,1,0} parameter(2)
      upd0 = s32[2,2]{1,0} parameter(3)
      upd1 = f64[2,2]{1,0} parameter(4)
      ROOT scatter = (s32[], f64[]) scatter(op0, op1, idx, upd0, upd1),
        update_window_dims={},
        inserted_window_dims={},
        scatter_dims_to_operand_dims={},
        index_vector_dim=2,
        to_apply=reducer
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> variadic_module,
      ParseAndReturnVerifiedModule(kUnfusedVariadicRankZeroHlo));
  Literal op0 = LiteralUtil::CreateR0<int32_t>(100);
  Literal op1 = LiteralUtil::CreateR0<double>(1.5);
  Literal idx_2x2(ShapeUtil::MakeShape(S32, {2, 2, 0}));
  Literal upd0 = LiteralUtil::CreateR2<int32_t>({{1, 2}, {3, 4}});
  Literal upd1 = LiteralUtil::CreateR2<double>({{0.5, 1.0}, {2.0, 3.0}});
  ASSERT_OK_AND_ASSIGN(const Literal variadic_result,
                       Execute(std::move(variadic_module),
                               {&op0, &op1, &idx_2x2, &upd0, &upd1}));
  EXPECT_EQ(LiteralSlice(variadic_result, {0}),
            LiteralUtil::CreateR0<int32_t>(110));
  LiteralTestUtil::ExpectR0Near<double>(8.0, LiteralSlice(variadic_result, {1}),
                                        error_spec_);

  // Wrapped fusion with zero updates into a rank 0 scalar operand.
  constexpr absl::string_view kZeroUpdatesScalarHlo = R"hlo(
    HloModule ScatterFusionRankZeroZeroUpdates

    add_s32 {
      lhs = s32[] parameter(0)
      rhs = s32[] parameter(1)
      ROOT sum = s32[] add(lhs, rhs)
    }

    scatter_computation {
      operand = s32[] parameter(0)
      indices = s32[0,0]{1,0} parameter(1)
      updates = s32[0]{0} parameter(2)
      ROOT scatter = s32[] scatter(operand, indices, updates),
        update_window_dims={},
        inserted_window_dims={},
        scatter_dims_to_operand_dims={},
        index_vector_dim=1,
        to_apply=add_s32
    }

    ENTRY main {
      p0 = s32[] parameter(0)
      operand_copy = s32[] copy(p0)
      p1 = s32[0,0]{1,0} parameter(1)
      p2 = s32[0]{0} parameter(2)
      ROOT wrapped_scatter = s32[] fusion(operand_copy, p1, p2),
        kind=kLoop, calls=scatter_computation
    }
  )hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> zero_upd_scalar_module,
                       ParseAndReturnVerifiedModule(kZeroUpdatesScalarHlo));
  Literal operand = LiteralUtil::CreateR0<int32_t>(10);
  Literal empty_scalar_idx(ShapeUtil::MakeShape(S32, {0, 0}));
  Literal empty_scalar_upd = LiteralUtil::CreateR1<int32_t>({});
  ASSERT_OK_AND_ASSIGN(const Literal zero_upd_scalar_result,
                       Execute(std::move(zero_upd_scalar_module),
                               {&operand, &empty_scalar_idx, &empty_scalar_upd},
                               /*run_hlo_passes=*/false));
  EXPECT_EQ(zero_upd_scalar_result, operand);
}

TEST_F(CpuFusionTest, ScatterFusionMixedWidthVariadic) {
  constexpr absl::string_view kMixedWidthVariadicHlo = R"hlo(
    HloModule ScatterFusionMixedWidthVariadic

    reducer {
      lhs0 = s8[] parameter(0)
      lhs1 = c128[] parameter(1)
      rhs0 = s8[] parameter(2)
      rhs1 = c128[] parameter(3)
      sum0 = s8[] add(lhs0, rhs0)
      sum1 = c128[] add(lhs1, rhs1)
      ROOT out = (s8[], c128[]) tuple(sum0, sum1)
    }

    ENTRY main {
      op0 = s8[3,8]{1,0} parameter(0)
      op1 = c128[3,8]{1,0} parameter(1)
      indices = s32[2,1]{1,0} parameter(2)
      upd0 = s8[2,1,8]{2,1,0} parameter(3)
      upd1 = c128[2,1,8]{2,1,0} parameter(4)
      ROOT scatter = (s8[3,8]{1,0}, c128[3,8]{1,0}) scatter(
          op0, op1, indices, upd0, upd1),
        update_window_dims={1,2},
        inserted_window_dims={},
        scatter_dims_to_operand_dims={0},
        index_vector_dim=1,
        to_apply=reducer
    }
  )hlo";

  Literal op0 =
      LiteralUtil::CreateR2<int8_t>({{1, 2, 3, 4, 5, 6, 7, 8},
                                     {10, 20, 30, 40, 50, 60, 70, 80},
                                     {-1, -2, -3, -4, -5, -6, -7, -8}});
  Literal op1 = LiteralUtil::CreateR2<complex128>(
      {{{1, -1}, {2, -2}, {3, -3}, {4, -4}, {5, -5}, {6, -6}, {7, -7}, {8, -8}},
       {{1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {6, 0}, {7, 0}, {8, 0}},
       {{0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {0, 6}, {0, 7}, {0, 8}}});
  Literal indices = LiteralUtil::CreateR2<int32_t>({{0}, {2}});
  Literal upd0 = LiteralUtil::CreateR3<int8_t>(
      {{{10, 10, 10, 10, 20, 20, 20, 20}}, {{1, 2, 3, 4, 5, 6, 7, 8}}});
  Literal upd1 = LiteralUtil::CreateR3<complex128>({{{{0.5, 1},
                                                      {0.5, 2},
                                                      {0.5, 3},
                                                      {0.5, 4},
                                                      {1.5, 5},
                                                      {1.5, 6},
                                                      {1.5, 7},
                                                      {1.5, 8}}},
                                                    {{{1, -1},
                                                      {2, -2},
                                                      {3, -3},
                                                      {4, -4},
                                                      {5, -5},
                                                      {6, -6},
                                                      {7, -7},
                                                      {8, -8}}}});

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kMixedWidthVariadicHlo));
  ASSERT_OK_AND_ASSIGN(
      const Literal result,
      Execute(std::move(module), {&op0, &op1, &indices, &upd0, &upd1}));
  EXPECT_EQ(LiteralSlice(result, {0}),
            LiteralUtil::CreateR2<int8_t>({{11, 12, 13, 14, 25, 26, 27, 28},
                                           {10, 20, 30, 40, 50, 60, 70, 80},
                                           {0, 0, 0, 0, 0, 0, 0, 0}}));
  EXPECT_EQ(
      LiteralSlice(result, {1}),
      LiteralUtil::CreateR2<complex128>(
          {{{1.5, 0},
            {2.5, 0},
            {3.5, 0},
            {4.5, 0},
            {6.5, 0},
            {7.5, 0},
            {8.5, 0},
            {9.5, 0}},
           {{1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {6, 0}, {7, 0}, {8, 0}},
           {{1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {6, 0}, {7, 0}, {8, 0}}}));
}

struct KernelThunkInfo {
  std::string kernel_name;
  uint64_t num_workgroups_x = 0;
};

class CpuScatterMultiWorkgroupTest : public HloTestBase {
 protected:
  static std::string Build1DScatterHlo(
      absl::string_view type, int64_t num_bins, int64_t num_updates,
      int64_t partitions, bool unique, absl::string_view reducer_body,
      absl::string_view index_type = "s32",
      absl::string_view layout_suffix = "",
      absl::string_view idx_layout_suffix = "") {
    return absl::Substitute(
        R"hlo(
      HloModule scatter
      reducer {
        lhs = $0[] parameter(0)
        rhs = $0[] parameter(1)
        $5
      }
      scatter_computation {
        operand = $0[$1]{0$7} parameter(0)
        indices = $6[$2,1]{1,0$8} parameter(1)
        updates = $0[$2,1]{1,0$7} parameter(2)
        ROOT scatter = $0[$1]{0$7} scatter(operand, indices, updates),
          update_window_dims={1}, inserted_window_dims={},
          scatter_dims_to_operand_dims={0}, index_vector_dim=1,
          unique_indices=$4, to_apply=reducer
      }
      ENTRY main {
        p0 = $0[$1]{0$7} parameter(0)
        c0 = $0[$1]{0$7} copy(p0)
        p1 = $6[$2,1]{1,0$8} parameter(1)
        p2 = $0[$2,1]{1,0$7} parameter(2)
        ROOT f = $0[$1]{0$7} fusion(c0, p1, p2),
          kind=kLoop, calls=scatter_computation,
          backend_config={"outer_dimension_partitions":["$3"]}
      }
    )hlo",
        type, num_bins, num_updates, partitions, unique ? "true" : "false",
        reducer_body, index_type, layout_suffix, idx_layout_suffix);
  }

  absl::StatusOr<std::vector<KernelThunkInfo>> CompileKernelThunks(
      absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    CpuCompiler compiler;
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Executable> executable,
        compiler.RunBackend(std::move(module), /*stream_exec=*/nullptr,
                            /*options=*/{}));
    std::vector<KernelThunkInfo> infos;
    absl::down_cast<CpuExecutable*>(executable.get())
        ->thunks()
        .thunk_sequence()
        .ForEach([&](const Thunk& thunk) {
          if (thunk.kind() == Thunk::Kind::kKernel) {
            const auto& kt = absl::down_cast<const KernelThunkBase&>(thunk);
            infos.push_back(
                {std::string(kt.kernel_name()), kt.num_workgroups().x});
          }
        });
    return infos;
  }

  absl::StatusOr<CpuDeviceSpec> HostCpuDeviceSpec() const {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<llvm::TargetMachine> tm,
                     IrCompiler::InferTargetMachine(
                         llvm::TargetOptions(), llvm::CodeGenOptLevel::Default,
                         TargetMachineOptions(GetDebugOptionsFromFlags())));
    return CpuDeviceSpecFromTargetMachine(*tm);
  }

  absl::StatusOr<Literal> ExecuteWithExpectedWorkGroups(
      absl::string_view hlo, absl::Span<const Literal* const> args,
      uint64_t expected_workgroups) {
    ABSL_ASSIGN_OR_RETURN(std::vector<KernelThunkInfo> infos,
                     CompileKernelThunks(hlo));
    if (infos.size() != 1 || infos[0].num_workgroups_x != expected_workgroups) {
      return absl::InternalError(absl::Substitute(
          "expected 1 kernel thunk with $0 workgroups, got $1 thunk(s) "
          "(first=$2)",
          expected_workgroups, infos.size(),
          infos.empty() ? 0 : infos[0].num_workgroups_x));
    }
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    return Execute(std::move(module), args, /*run_hlo_passes=*/false);
  }

  static Literal MakeCollidingIndices(int64_t n, int32_t bins) {
    Literal lit(ShapeUtil::MakeShape(S32, {n, 1}));
    for (int64_t i = 0; i < n; ++i) {
      int32_t v = static_cast<int32_t>((i * 7 + 3) % bins);
      if (i % 29 == 0) {
        v = -5;
      } else if (i % 31 == 0) {
        v = bins + 9;
      } else if (i == n - 1) {
        v = std::numeric_limits<int32_t>::max();
      } else if (i == n - 2) {
        v = std::numeric_limits<int32_t>::min();
      }
      lit.Set<int32_t>({i, 0}, v);
    }
    return lit;
  }

  static Literal MakeUniqueIndices(int64_t n, int32_t bins) {
    Literal lit(ShapeUtil::MakeShape(S32, {n, 1}));
    for (int64_t i = 0; i < n; ++i) {
      // Stride 5 is coprime with power of two `bins`.
      int32_t v = (i % 23 == 0) ? -1 : static_cast<int32_t>((i * 5 + 1) % bins);
      lit.Set<int32_t>({i, 0}, v);
    }
    return lit;
  }

  template <typename T>
  static Literal MakeIntLiteral(PrimitiveType type,
                                absl::Span<const int64_t> dims, int64_t seed) {
    Literal lit(ShapeUtil::MakeShape(type, dims));
    int64_t k = 0;
    for (T& cell : lit.data<T>()) {
      ++k;
      const int64_t raw = ((k * 13 + seed) % 11) - 5;
      cell = static_cast<T>(
          primitive_util::IsUnsignedIntegralType(type) ? (raw + 7) : raw);
    }
    return lit;
  }

  static uint64_t ExpectedAtomicWorkGroups(const CpuDeviceSpec& host_spec,
                                           PrimitiveType type,
                                           bool is_overwrite,
                                           uint64_t requested) {
    const int64_t max_bits = is_overwrite ? host_spec.max_atomic_store_bit_width
                                          : host_spec.max_atomic_rmw_bit_width;
    return primitive_util::ByteWidth(type) * 8 <= max_bits ? requested : 1;
  }

  template <typename T>
  void CheckOrderIndependentInt(PrimitiveType type, absl::string_view op,
                                const CpuDeviceSpec& host_spec) {
    const std::string ty = primitive_util::LowercasePrimitiveTypeName(type);
    const std::string body =
        absl::Substitute("ROOT r = $0[] $1(lhs, rhs)", ty, op);
    const uint64_t rmw_wg =
        ExpectedAtomicWorkGroups(host_spec, type, /*is_overwrite=*/false, 8);
    constexpr int64_t kBins = 17;
    constexpr int64_t kUpdates = 517;
    const Literal init = MakeIntLiteral<T>(type, {kBins}, 3);
    const Literal idx = MakeCollidingIndices(kUpdates, kBins);
    const Literal upd = MakeIntLiteral<T>(type, {kUpdates, 1}, 9);
    ASSERT_OK_AND_ASSIGN(
        Literal expected,
        ExecuteWithExpectedWorkGroups(
            Build1DScatterHlo(ty, kBins, kUpdates, 1, false, body),
            {&init, &idx, &upd}, /*expected_workgroups=*/1));
    ASSERT_OK_AND_ASSIGN(
        Literal actual,
        ExecuteWithExpectedWorkGroups(
            Build1DScatterHlo(ty, kBins, kUpdates, 8, false, body),
            {&init, &idx, &upd}, rmw_wg));
    EXPECT_EQ(actual, expected) << ty << " " << op;
  }
};

TEST_F(CpuScatterMultiWorkgroupTest, IntegerAndPredAtomics) {
  ASSERT_OK_AND_ASSIGN(const CpuDeviceSpec host_spec, HostCpuDeviceSpec());
  // Cover direct integer atomicrmw (signed and unsigned, widths 8..64, add,
  // subtract, min, max, bitwise) plus multiply (cmpxchg fallback).
  CheckOrderIndependentInt<int8_t>(S8, "add", host_spec);
  CheckOrderIndependentInt<uint8_t>(U8, "maximum", host_spec);
  CheckOrderIndependentInt<int16_t>(S16, "minimum", host_spec);
  CheckOrderIndependentInt<uint16_t>(U16, "xor", host_spec);
  for (absl::string_view op :
       {"add", "subtract", "multiply", "minimum", "maximum", "and", "or"}) {
    CheckOrderIndependentInt<int32_t>(S32, op, host_spec);
  }
  CheckOrderIndependentInt<uint32_t>(U32, "minimum", host_spec);
  CheckOrderIndependentInt<int64_t>(S64, "add", host_spec);
  CheckOrderIndependentInt<uint64_t>(U64, "multiply", host_spec);

  // Pred RMW (cmpxchg i8) and direct byte atomic store (no cmpxchg).
  constexpr int64_t kN = 64;
  Literal pred_init(ShapeUtil::MakeShape(PRED, {kN}));
  Literal pred_upd(ShapeUtil::MakeShape(PRED, {kN, 1}));
  for (int64_t i = 0; i < kN; ++i) {
    pred_init.Set<bool>({i}, (i % 3) == 0);
    pred_upd.Set<bool>({i, 0}, (i % 2) == 1);
  }
  const Literal col_idx = MakeCollidingIndices(kN, 13);
  const uint64_t pred_rmw_wg =
      ExpectedAtomicWorkGroups(host_spec, PRED, /*is_overwrite=*/false, 8);
  const uint64_t pred_ovw_wg =
      ExpectedAtomicWorkGroups(host_spec, PRED, /*is_overwrite=*/true, 8);
  ASSERT_OK_AND_ASSIGN(Literal pred_xor_want,
                       ExecuteWithExpectedWorkGroups(
                           Build1DScatterHlo("pred", kN, kN, 1, false,
                                             "ROOT r = pred[] xor(lhs, rhs)"),
                           {&pred_init, &col_idx, &pred_upd}, 1));
  ASSERT_OK_AND_ASSIGN(Literal pred_xor_got,
                       ExecuteWithExpectedWorkGroups(
                           Build1DScatterHlo("pred", kN, kN, 8, false,
                                             "ROOT r = pred[] xor(lhs, rhs)"),
                           {&pred_init, &col_idx, &pred_upd}, pred_rmw_wg));
  EXPECT_EQ(pred_xor_got, pred_xor_want);

  const Literal uniq_idx = MakeUniqueIndices(kN, kN);
  ASSERT_OK_AND_ASSIGN(Literal pred_ovw_want,
                       ExecuteWithExpectedWorkGroups(
                           Build1DScatterHlo("pred", kN, kN, 1, false,
                                             "ROOT r = pred[] copy(rhs)"),
                           {&pred_init, &uniq_idx, &pred_upd}, 1));
  ASSERT_OK_AND_ASSIGN(Literal pred_ovw_got,
                       ExecuteWithExpectedWorkGroups(
                           Build1DScatterHlo("pred", kN, kN, 8, false,
                                             "ROOT r = pred[] copy(rhs)"),
                           {&pred_init, &uniq_idx, &pred_upd}, pred_ovw_wg));
  EXPECT_EQ(pred_ovw_got, pred_ovw_want);

  // Unsigned index type treats values with high bit set as out of bounds.
  const Literal s32_init = MakeIntLiteral<int32_t>(S32, {16}, 1);
  const Literal s32_upd = MakeIntLiteral<int32_t>(S32, {kN, 1}, 5);
  Literal u32_idx(ShapeUtil::MakeShape(U32, {kN, 1}));
  for (int64_t i = 0; i < kN; ++i) {
    u32_idx.Set<uint32_t>(
        {i, 0}, (i % 7 == 0) ? 0xfffffff0u : static_cast<uint32_t>(i % 16));
  }
  ASSERT_OK_AND_ASSIGN(
      Literal u32_want,
      ExecuteWithExpectedWorkGroups(
          Build1DScatterHlo("s32", 16, kN, 1, false,
                            "ROOT r = s32[] add(lhs, rhs)", "u32"),
          {&s32_init, &u32_idx, &s32_upd}, 1));
  ASSERT_OK_AND_ASSIGN(
      Literal u32_got,
      ExecuteWithExpectedWorkGroups(
          Build1DScatterHlo("s32", 16, kN, 8, false,
                            "ROOT r = s32[] add(lhs, rhs)", "u32"),
          {&s32_init, &u32_idx, &s32_upd},
          ExpectedAtomicWorkGroups(host_spec, S32, /*is_overwrite=*/false, 8)));
  EXPECT_EQ(u32_got, u32_want);
}

TEST_F(CpuScatterMultiWorkgroupTest, FloatAndComplexAtomics) {
  ASSERT_OK_AND_ASSIGN(const CpuDeviceSpec host_spec, HostCpuDeviceSpec());
  constexpr int64_t kBins = 16;
  constexpr int64_t kUpdates = 257;
  const Literal col_idx = MakeCollidingIndices(kUpdates, kBins);
  const Literal uniq_idx = MakeUniqueIndices(64, 64);

  // Keep every reachable partial sum an exact dyadic fraction (multiples of
  // 0.25 within [-2, 2] for 2 bit mantissa f8e5m2, and small half integers for
  // bf16/f32/f64) so concurrent CAS addition matches sequential execution.
  auto check_real = [&](PrimitiveType type, auto sample_type) {
    using T = decltype(sample_type);
    const std::string ty = primitive_util::LowercasePrimitiveTypeName(type);
    Literal init(ShapeUtil::MakeShape(type, {kBins}));
    Literal upd(ShapeUtil::MakeShape(type, {kUpdates, 1}));
    for (int64_t i = 0; i < kBins; ++i) {
      const float val = type == F8E5M2 ? static_cast<float>((i % 5) - 2) * 0.25f
                                       : static_cast<float>(i - 4) * 0.5f;
      init.Set<T>({i}, static_cast<T>(val));
    }
    for (int64_t i = 0; i < kUpdates; ++i) {
      const float val =
          type == F8E5M2
              ? ((i % 5 == 0) ? static_cast<float>(((i / 5) % 3) - 1) * 0.25f
                              : 0.0f)
              : static_cast<float>((i % 3) - 1) * 0.5f;
      upd.Set<T>({i, 0}, static_cast<T>(val));
    }
    const std::string add_body =
        type == F8E5M2 ? "a = f32[] convert(lhs)\nb = f32[] convert(rhs)\n"
                         "s = f32[] add(a, b)\nROOT r = f8e5m2[] convert(s)"
                       : absl::Substitute("ROOT r = $0[] add(lhs, rhs)", ty);
    ASSERT_OK_AND_ASSIGN(
        Literal want,
        ExecuteWithExpectedWorkGroups(
            Build1DScatterHlo(ty, kBins, kUpdates, 1, false, add_body),
            {&init, &col_idx, &upd}, 1));
    ASSERT_OK_AND_ASSIGN(
        Literal got,
        ExecuteWithExpectedWorkGroups(
            Build1DScatterHlo(ty, kBins, kUpdates, 8, false, add_body),
            {&init, &col_idx, &upd},
            ExpectedAtomicWorkGroups(host_spec, type, /*is_overwrite=*/false,
                                     8)));
    EXPECT_EQ(got, want) << ty;

    Literal ovw_init(ShapeUtil::MakeShape(type, {64}));
    Literal ovw_upd(ShapeUtil::MakeShape(type, {64, 1}));
    for (int64_t i = 0; i < 64; ++i) {
      ovw_init.Set<T>({i}, static_cast<T>(-2.0f));
      ovw_upd.Set<T>({i, 0}, static_cast<T>(static_cast<float>(i % 8) * 0.5f));
    }
    const std::string ovw_body =
        absl::Substitute("ROOT r = $0[] copy(rhs)", ty);
    ASSERT_OK_AND_ASSIGN(Literal ovw_want,
                         ExecuteWithExpectedWorkGroups(
                             Build1DScatterHlo(ty, 64, 64, 1, false, ovw_body),
                             {&ovw_init, &uniq_idx, &ovw_upd}, 1));
    ASSERT_OK_AND_ASSIGN(Literal ovw_got,
                         ExecuteWithExpectedWorkGroups(
                             Build1DScatterHlo(ty, 64, 64, 8, false, ovw_body),
                             {&ovw_init, &uniq_idx, &ovw_upd},
                             ExpectedAtomicWorkGroups(
                                 host_spec, type, /*is_overwrite=*/true, 8)));
    EXPECT_EQ(ovw_got, ovw_want) << ty << " overwrite";
  };

  check_real(F8E5M2, tsl::float8_e5m2{});
  check_real(BF16, bfloat16{});
  check_real(F32, float{});
  check_real(F64, double{});

  auto check_complex = [&](PrimitiveType type, auto sample_type) {
    using T = decltype(sample_type);
    using R = typename T::value_type;
    const std::string ty = primitive_util::LowercasePrimitiveTypeName(type);
    const uint64_t add_wg =
        ExpectedAtomicWorkGroups(host_spec, type, /*is_overwrite=*/false, 8);
    const uint64_t ovw_wg =
        ExpectedAtomicWorkGroups(host_spec, type, /*is_overwrite=*/true, 8);
    Literal init(ShapeUtil::MakeShape(type, {kBins}));
    Literal upd(ShapeUtil::MakeShape(type, {kUpdates, 1}));
    for (int64_t i = 0; i < kBins; ++i) {
      init.Set<T>({i}, T(static_cast<R>(i), static_cast<R>(-i)));
    }
    for (int64_t i = 0; i < kUpdates; ++i) {
      upd.Set<T>({i, 0},
                 T(static_cast<R>((i % 5) - 2), static_cast<R>((i % 3) - 1)));
    }
    const std::string add_body =
        absl::Substitute("ROOT r = $0[] add(lhs, rhs)", ty);
    ASSERT_OK_AND_ASSIGN(
        Literal want,
        ExecuteWithExpectedWorkGroups(
            Build1DScatterHlo(ty, kBins, kUpdates, 1, false, add_body),
            {&init, &col_idx, &upd}, 1));
    ASSERT_OK_AND_ASSIGN(Literal got, ExecuteWithExpectedWorkGroups(
                                          Build1DScatterHlo(ty, kBins, kUpdates,
                                                            8, false, add_body),
                                          {&init, &col_idx, &upd}, add_wg));
    EXPECT_EQ(got, want) << ty << " add";

    // Colliding atomic overwrite must never tear real and imaginary halves.
    Literal ovw_upd(ShapeUtil::MakeShape(type, {kUpdates, 1}));
    for (int64_t i = 0; i < kUpdates; ++i) {
      const R re = static_cast<R>(i + 100);
      ovw_upd.Set<T>({i, 0}, T(re, -re - static_cast<R>(0.5)));
    }
    const std::string ovw_body =
        absl::Substitute("ROOT r = $0[] copy(rhs)", ty);
    ASSERT_OK_AND_ASSIGN(
        Literal ovw_got,
        ExecuteWithExpectedWorkGroups(
            Build1DScatterHlo(ty, kBins, kUpdates, 8, false, ovw_body),
            {&init, &col_idx, &ovw_upd}, ovw_wg));
    for (int64_t b = 0; b < kBins; ++b) {
      const T v = ovw_got.Get<T>({b});
      if (v != init.Get<T>({b})) {
        EXPECT_GE(v.real(), static_cast<R>(100)) << ty;
        EXPECT_LT(v.real(), static_cast<R>(100 + kUpdates)) << ty;
        EXPECT_EQ(v.imag(), -v.real() - static_cast<R>(0.5)) << ty;
      }
    }
  };
  check_complex(C64, complex64{});
  check_complex(C128, complex128{});
}

TEST_F(CpuScatterMultiWorkgroupTest, VariadicSlicesSubByteClampAndKernelCache) {
  // Unique variadic (s8, c128) slice runs across 4 workgroups; non unique
  // variadic clamps to 1 workgroup.
  auto make_variadic = [](bool unique) {
    return absl::Substitute(
        R"hlo(
      HloModule variadic_window
      red {
        a0 = s8[] parameter(0)
        a1 = c128[] parameter(1)
        b0 = s8[] parameter(2)
        b1 = c128[] parameter(3)
        sum0 = s8[] add(a0, b0)
        sum1 = c128[] add(a1, b1)
        ROOT t = (s8[], c128[]) tuple(sum0, sum1)
      }
      sc {
        op0 = s8[16,4]{1,0} parameter(0)
        op1 = c128[16,4]{1,0} parameter(1)
        idx = s32[12,1]{1,0} parameter(2)
        upd0 = s8[12,1,4]{2,1,0} parameter(3)
        upd1 = c128[12,1,4]{2,1,0} parameter(4)
        ROOT r = (s8[16,4]{1,0}, c128[16,4]{1,0})
          scatter(op0, op1, idx, upd0, upd1),
          update_window_dims={1,2}, inserted_window_dims={},
          scatter_dims_to_operand_dims={0}, index_vector_dim=1,
          unique_indices=$0, to_apply=red
      }
      ENTRY main {
        p0 = s8[16,4]{1,0} parameter(0)
        p1 = c128[16,4]{1,0} parameter(1)
        c0 = s8[16,4]{1,0} copy(p0)
        c1 = c128[16,4]{1,0} copy(p1)
        p2 = s32[12,1]{1,0} parameter(2)
        p3 = s8[12,1,4]{2,1,0} parameter(3)
        p4 = c128[12,1,4]{2,1,0} parameter(4)
        ROOT f = (s8[16,4]{1,0}, c128[16,4]{1,0}) fusion(c0, c1, p2, p3, p4),
          kind=kLoop, calls=sc,
          backend_config={"outer_dimension_partitions":["4"]}
      })hlo",
        unique ? "true" : "false");
  };
  const Literal v_op0 = MakeIntLiteral<int8_t>(S8, {16, 4}, 1);
  Literal v_op1(ShapeUtil::MakeShape(C128, {16, 4}));
  v_op1.PopulateWithValue(complex128(1.0, -2.0));
  const Literal v_idx = MakeUniqueIndices(12, 16);
  const Literal v_u0 = MakeIntLiteral<int8_t>(S8, {12, 1, 4}, 4);
  Literal v_u1(ShapeUtil::MakeShape(C128, {12, 1, 4}));
  v_u1.PopulateWithValue(complex128(0.5, 1.5));
  ASSERT_OK_AND_ASSIGN(
      Literal v_seq,
      ExecuteWithExpectedWorkGroups(make_variadic(false),
                                    {&v_op0, &v_op1, &v_idx, &v_u0, &v_u1}, 1));
  ASSERT_OK_AND_ASSIGN(
      Literal v_par,
      ExecuteWithExpectedWorkGroups(make_variadic(true),
                                    {&v_op0, &v_op1, &v_idx, &v_u0, &v_u1}, 4));
  EXPECT_EQ(v_par, v_seq);

  // Packed sub byte s4 scatter clamps to 1 workgroup even with unique indices.
  Literal s4_init(ShapeUtil::MakeShape(S4, {16}));
  Literal s4_upd(ShapeUtil::MakeShape(S4, {12, 1}));
  s4_init.PopulateWithValue(s4(1));
  s4_upd.PopulateWithValue(s4(-2));
  ASSERT_OK_AND_ASSIGN(
      Literal s4_res,
      ExecuteWithExpectedWorkGroups(
          Build1DScatterHlo("s4", 16, 12, 4, /*unique=*/true,
                            "ROOT r = s4[] copy(rhs)", "s32", ":E(4)"),
          {&s4_init, &v_idx, &s4_upd}, /*expected_workgroups=*/1));
  EXPECT_EQ(s4_res.Get<s4>({6}), s4(-2));

  // ThunkEmitter's kernel cache separates ["1"] and ["8"] scatter fusions and
  // reuses identical ["8"] scatter fusions.
  constexpr absl::string_view kCacheHlo = R"hlo(
    HloModule scatter_kernel_cache
    add_s32 {
      lhs = s32[] parameter(0)
      rhs = s32[] parameter(1)
      ROOT r = s32[] add(lhs, rhs)
    }
    sc_1 {
      op = s32[64]{0} parameter(0)
      idx = s32[64,1]{1,0} parameter(1)
      upd = s32[64,1]{1,0} parameter(2)
      ROOT r = s32[64]{0} scatter(op, idx, upd),
        update_window_dims={1}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_s32
    }
    sc_8a {
      op = s32[64]{0} parameter(0)
      idx = s32[64,1]{1,0} parameter(1)
      upd = s32[64,1]{1,0} parameter(2)
      ROOT r = s32[64]{0} scatter(op, idx, upd),
        update_window_dims={1}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_s32
    }
    sc_8b {
      op = s32[64]{0} parameter(0)
      idx = s32[64,1]{1,0} parameter(1)
      upd = s32[64,1]{1,0} parameter(2)
      ROOT r = s32[64]{0} scatter(op, idx, upd),
        update_window_dims={1}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_s32
    }
    ENTRY main {
      p0 = s32[64]{0} parameter(0)
      idx = s32[64,1]{1,0} parameter(1)
      upd = s32[64,1]{1,0} parameter(2)
      c1 = s32[64]{0} copy(p0)
      f1 = s32[64]{0} fusion(c1, idx, upd), kind=kLoop, calls=sc_1,
        backend_config={"outer_dimension_partitions":["1"]}
      c8a = s32[64]{0} copy(p0)
      f8a = s32[64]{0} fusion(c8a, idx, upd), kind=kLoop, calls=sc_8a,
        backend_config={"outer_dimension_partitions":["8"]}
      c8b = s32[64]{0} copy(p0)
      f8b = s32[64]{0} fusion(c8b, idx, upd), kind=kLoop, calls=sc_8b,
        backend_config={"outer_dimension_partitions":["8"]}
      ROOT out = (s32[64]{0}, s32[64]{0}, s32[64]{0}) tuple(f1, f8a, f8b)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(const CpuDeviceSpec host_spec, HostCpuDeviceSpec());
  const uint64_t s32_rmw_wg =
      ExpectedAtomicWorkGroups(host_spec, S32, /*is_overwrite=*/false, 8);
  ASSERT_OK_AND_ASSIGN(std::vector<KernelThunkInfo> thunks,
                       CompileKernelThunks(kCacheHlo));
  ASSERT_EQ(thunks.size(), 3);
  EXPECT_EQ(thunks[0].num_workgroups_x, 1u);
  EXPECT_EQ(thunks[1].num_workgroups_x, s32_rmw_wg);
  EXPECT_EQ(thunks[2].num_workgroups_x, s32_rmw_wg);
  EXPECT_NE(thunks[0].kernel_name, thunks[1].kernel_name);
  EXPECT_EQ(thunks[1].kernel_name, thunks[2].kernel_name);

  const Literal init = MakeIntLiteral<int32_t>(S32, {64}, 1);
  const Literal idx = MakeCollidingIndices(64, 8);
  const Literal upd = MakeIntLiteral<int32_t>(S32, {64, 1}, 7);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> cache_module,
                       ParseAndReturnVerifiedModule(kCacheHlo));
  ASSERT_OK_AND_ASSIGN(Literal cache_res,
                       Execute(std::move(cache_module), {&init, &idx, &upd},
                               /*run_hlo_passes=*/false));
  EXPECT_EQ(LiteralSlice(cache_res, {1}), LiteralSlice(cache_res, {0}));
  EXPECT_EQ(LiteralSlice(cache_res, {2}), LiteralSlice(cache_res, {0}));
}

TEST_F(CpuScatterMultiWorkgroupTest,
       DefaultPipelinePartitionsOrderIndependentAndKeepsFloatDeterministic) {
  auto compile_full_pipeline = [&](absl::string_view hlo)
      -> absl::StatusOr<std::vector<KernelThunkInfo>> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    CpuCompiler compiler;
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<HloModule> optimized,
        compiler.RunHloPasses(std::move(module), /*stream_exec=*/nullptr,
                              /*options=*/{}));
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<Executable> executable,
        compiler.RunBackend(std::move(optimized), /*stream_exec=*/nullptr,
                            /*options=*/{}));
    std::vector<KernelThunkInfo> infos;
    absl::down_cast<CpuExecutable*>(executable.get())
        ->thunks()
        .thunk_sequence()
        .ForEach([&](const Thunk& thunk) {
          if (thunk.kind() == Thunk::Kind::kKernel) {
            const auto& kt = absl::down_cast<const KernelThunkBase&>(thunk);
            infos.push_back(
                {std::string(kt.kernel_name()), kt.num_workgroups().x});
          }
        });
    return infos;
  };

  // Unique f32 slice scatter in a while body auto partitions and is not
  // serialized by SmallWhileLoopHoistingPass.
  constexpr absl::string_view kUniqueWhileHlo = R"hlo(
    HloModule unique_scatter_while
    add {
      a = f32[] parameter(0)
      b = f32[] parameter(1)
      ROOT r = f32[] add(a, b)
    }
    cond {
      st = (s32[], f32[4096,128], s32[4096,1], f32[4096,1,128]) parameter(0)
      i = s32[] get-tuple-element(st), index=0
      lim = s32[] constant(2)
      ROOT c = pred[] compare(i, lim), direction=LT
    }
    body {
      st = (s32[], f32[4096,128], s32[4096,1], f32[4096,1,128]) parameter(0)
      i = s32[] get-tuple-element(st), index=0
      buf = f32[4096,128] get-tuple-element(st), index=1
      idx = s32[4096,1] get-tuple-element(st), index=2
      upd = f32[4096,1,128] get-tuple-element(st), index=3
      one = s32[] constant(1)
      ni = s32[] add(i, one)
      nbuf = f32[4096,128] scatter(buf, idx, upd),
        update_window_dims={1,2}, inserted_window_dims={},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1,
        unique_indices=true, to_apply=add
      ROOT nst = (s32[], f32[4096,128], s32[4096,1], f32[4096,1,128])
        tuple(ni, nbuf, idx, upd)
    }
    ENTRY main {
      buf = f32[4096,128] parameter(0)
      idx = s32[4096,1] parameter(1)
      upd = f32[4096,1,128] parameter(2)
      z = s32[] constant(0)
      init = (s32[], f32[4096,128], s32[4096,1], f32[4096,1,128])
        tuple(z, buf, idx, upd)
      fin = (s32[], f32[4096,128], s32[4096,1], f32[4096,1,128])
        while(init), condition=cond, body=body
      ROOT out = f32[4096,128] get-tuple-element(fin), index=1
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::vector<KernelThunkInfo> unique_thunks,
                       compile_full_pipeline(kUniqueWhileHlo));
  bool has_parallel_scatter = false;
  for (const KernelThunkInfo& info : unique_thunks) {
    if (info.num_workgroups_x > 1) {
      has_parallel_scatter = true;
    }
  }
  EXPECT_TRUE(has_parallel_scatter);

  Literal u_buf(ShapeUtil::MakeShape(F32, {4096, 128}));
  u_buf.PopulateWithValue(1.0f);
  const Literal u_idx = MakeUniqueIndices(4096, 4096);
  Literal u_upd(ShapeUtil::MakeShape(F32, {4096, 1, 128}));
  u_upd.PopulateWithValue(2.5f);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> unique_mod,
                       ParseAndReturnVerifiedModule(kUniqueWhileHlo));
  ASSERT_OK_AND_ASSIGN(Literal unique_res, Execute(std::move(unique_mod),
                                                   {&u_buf, &u_idx, &u_upd}));
  const int32_t hit_row = u_idx.Get<int32_t>({1, 0});
  const int32_t skipped_row = (0 * 5 + 1) % 4096;
  EXPECT_EQ(unique_res.Get<float>({hit_row, 0}), 6.0f);
  EXPECT_EQ(unique_res.Get<float>({hit_row, 127}), 6.0f);
  EXPECT_EQ(unique_res.Get<float>({skipped_row, 0}), 1.0f);

  // DRAM resident non unique s32 scatter add (including outer operand reuse
  // separated by CopyInsertion) auto partitions and matches exact integer
  // accumulation.
  constexpr int64_t kDramS32Bins = 16777217;
  constexpr int64_t kDramS32Updates = 16384;
  constexpr absl::string_view kWideS32Hlo = R"hlo(
    HloModule wide_s32_auto_parallel
    add {
      a = s32[] parameter(0)
      b = s32[] parameter(1)
      ROOT r = s32[] add(a, b)
    }
    ENTRY main {
      hist = s32[16777217] parameter(0)
      idx = s32[16384,1] parameter(1)
      prefix = s32[16384] slice(hist), slice={[0:16384]}
      upd = s32[16384] add(prefix, prefix)
      ROOT r = s32[16777217] scatter(hist, idx, upd),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::vector<KernelThunkInfo> s32_thunks,
                       compile_full_pipeline(kWideS32Hlo));
  bool has_parallel_s32_scatter = false;
  for (const KernelThunkInfo& info : s32_thunks) {
    if (absl::StrContains(info.kernel_name, "scatter") &&
        info.num_workgroups_x > 1) {
      has_parallel_s32_scatter = true;
    }
  }
  EXPECT_TRUE(has_parallel_s32_scatter);

  Literal s32_hist(ShapeUtil::MakeShape(S32, {kDramS32Bins}));
  s32_hist.PopulateWithValue(3);
  const Literal s32_idx = MakeCollidingIndices(kDramS32Updates, 4096);
  std::vector<int32_t> expected_head(4096, 3);
  for (int64_t i = 0; i < kDramS32Updates; ++i) {
    const int32_t dst = s32_idx.Get<int32_t>({i, 0});
    if (dst >= 0 && dst < 4096) {
      expected_head[dst] += 6;
    }
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> s32_mod,
                       ParseAndReturnVerifiedModule(kWideS32Hlo));
  ASSERT_OK_AND_ASSIGN(Literal s32_res,
                       Execute(std::move(s32_mod), {&s32_hist, &s32_idx}));
  absl::Span<const int32_t> s32_out = s32_res.data<int32_t>();
  EXPECT_EQ(s32_out.first(4096), absl::MakeConstSpan(expected_head));
  EXPECT_EQ(s32_out[4096], 3);
  EXPECT_EQ(s32_out[kDramS32Bins - 1], 3);

  // Non unique bf16 histogram stays single workgroup under default flags and
  // reproduces identical bitwise results across repeated executions.
  constexpr absl::string_view kBf16HistHlo = R"hlo(
    HloModule bf16_hist_default_deterministic
    add {
      a = bf16[] parameter(0)
      b = bf16[] parameter(1)
      ROOT r = bf16[] add(a, b)
    }
    ENTRY main {
      hist = bf16[65536] parameter(0)
      idx = s32[131072,1] parameter(1)
      upd = bf16[131072] parameter(2)
      ROOT r = bf16[65536] scatter(hist, idx, upd),
        update_window_dims={}, inserted_window_dims={0},
        scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::vector<KernelThunkInfo> bf16_thunks,
                       compile_full_pipeline(kBf16HistHlo));
  ASSERT_EQ(bf16_thunks.size(), 1);
  EXPECT_EQ(bf16_thunks[0].num_workgroups_x, 1u);

  Literal bf16_hist(ShapeUtil::MakeShape(BF16, {65536}));
  bf16_hist.PopulateWithValue(static_cast<bfloat16>(0.0f));
  const Literal bf16_idx = MakeCollidingIndices(131072, 256);
  Literal bf16_upd(ShapeUtil::MakeShape(BF16, {131072}));
  for (int64_t i = 0; i < 131072; ++i) {
    bf16_upd.Set<bfloat16>(
        {i}, static_cast<bfloat16>(0.125f * static_cast<float>((i % 7) - 3) +
                                   0.03125f));
  }
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> bf16_mod0,
                       ParseAndReturnVerifiedModule(kBf16HistHlo));
  ASSERT_OK_AND_ASSIGN(
      Literal baseline,
      Execute(std::move(bf16_mod0), {&bf16_hist, &bf16_idx, &bf16_upd}));
  for (int run = 0; run < 4; ++run) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> bf16_mod,
                         ParseAndReturnVerifiedModule(kBf16HistHlo));
    ASSERT_OK_AND_ASSIGN(
        Literal repeat,
        Execute(std::move(bf16_mod), {&bf16_hist, &bf16_idx, &bf16_upd}));
    EXPECT_EQ(repeat, baseline) << "run " << run;
  }
}

}  // namespace
}  // namespace cpu
}  // namespace xla
