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

#include "xla/codegen/xtile/codegen/dot_algorithms.h"

#include <memory>
#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/xtile_dialect.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::xtile {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

class DotAlgorithmsTest : public HloHardwareIndependentTestBase {
 public:
  DotAlgorithmsTest() : b_(mlir::UnknownLoc::get(&ctx_), &ctx_) {
    ctx_.loadDialect<mlir::arith::ArithDialect,
                     mlir::stablehlo::StablehloDialect, xtile::XTileDialect>();
    module_ = xla::llvm_ir::CreateMlirModuleOp(b_.getLoc());
    b_.setInsertionPointToStart(module_->getBody());
  }

  mlir::MLIRContext ctx_;
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  mlir::ImplicitLocOpBuilder b_;
};

TEST_F(DotAlgorithmsTest, EmitSingleTileDotDefaultToBF16) {
  auto kHloText = R"hlo(
    HloModule test
    ENTRY test {
      p0 = f32[32,32] parameter(0)
      p1 = f32[32,32] parameter(1)
      ROOT dot = f32[32,32] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));

  auto* dot_instr = xla::Cast<HloDotInstruction>(
      module->entry_computation()->root_instruction());

  // Set the flag in debug options.
  DebugOptions debug_options = module->config().debug_options();
  debug_options.set_xla_gpu_default_to_alg_dot_bf16_bf16_f32(true);
  module->mutable_config().set_debug_options(debug_options);

  // Setup operands.
  auto type = mlir::RankedTensorType::get({32, 32}, b_.getF32Type());
  DotOperands operands;
  operands.lhs = b_.create<mlir::stablehlo::ConstantOp>(
      mlir::DenseElementsAttr::get(type, 1.0f));
  operands.rhs = b_.create<mlir::stablehlo::ConstantOp>(
      mlir::DenseElementsAttr::get(type, 1.0f));
  operands.accumulator = b_.create<mlir::stablehlo::ConstantOp>(
      mlir::DenseElementsAttr::get(type, 0.0f));

  ASSERT_OK_AND_ASSIGN(mlir::Value result,
                       EmitSingleTileDot(b_, *dot_instr, operands));

  // The result should be an addition.
  auto add_op = mlir::dyn_cast<mlir::arith::AddFOp>(result.getDefiningOp());
  ASSERT_TRUE(add_op);

  // One of the operands of the addition should be the dot operation.
  auto dot_op = mlir::dyn_cast<mlir::stablehlo::DotGeneralOp>(
      add_op.getRhs().getDefiningOp());
  ASSERT_TRUE(dot_op);

  // Verify that dot operands are BF16.
  EXPECT_TRUE(mlir::cast<mlir::ShapedType>(dot_op.getLhs().getType())
                  .getElementType()
                  .isBF16());
  EXPECT_TRUE(mlir::cast<mlir::ShapedType>(dot_op.getRhs().getType())
                  .getElementType()
                  .isBF16());
}

TEST_F(DotAlgorithmsTest, EmitSingleTileDotHighestPrecision) {
  auto kHloText = R"hlo(
    HloModule test
    ENTRY test {
      p0 = f32[32,32] parameter(0)
      p1 = f32[32,32] parameter(1)
      ROOT dot = f32[32,32] dot(p0, p1),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0},
        operand_precision={highest,highest}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));

  auto* dot_instr = xla::Cast<HloDotInstruction>(
      module->entry_computation()->root_instruction());

  // Set the flag in debug options.
  DebugOptions debug_options = module->config().debug_options();
  debug_options.set_xla_gpu_default_to_alg_dot_bf16_bf16_f32(true);
  module->mutable_config().set_debug_options(debug_options);

  // Setup operands.
  auto type = mlir::RankedTensorType::get({32, 32}, b_.getF32Type());
  DotOperands operands;
  operands.lhs = b_.create<mlir::stablehlo::ConstantOp>(
      mlir::DenseElementsAttr::get(type, 1.0f));
  operands.rhs = b_.create<mlir::stablehlo::ConstantOp>(
      mlir::DenseElementsAttr::get(type, 1.0f));
  operands.accumulator = b_.create<mlir::stablehlo::ConstantOp>(
      mlir::DenseElementsAttr::get(type, 0.0f));

  ASSERT_OK_AND_ASSIGN(mlir::Value result,
                       EmitSingleTileDot(b_, *dot_instr, operands));

  // The result should be an addition.
  auto add_op = mlir::dyn_cast<mlir::arith::AddFOp>(result.getDefiningOp());
  ASSERT_TRUE(add_op);

  // One of the operands of the addition should be the dot operation.
  auto dot_op = mlir::dyn_cast<mlir::stablehlo::DotGeneralOp>(
      add_op.getRhs().getDefiningOp());
  ASSERT_TRUE(dot_op);

  // Verify that dot operands are F32 (highest precision respected).
  EXPECT_TRUE(mlir::cast<mlir::ShapedType>(dot_op.getLhs().getType())
                  .getElementType()
                  .isF32());
  EXPECT_TRUE(mlir::cast<mlir::ShapedType>(dot_op.getRhs().getType())
                  .getElementType()
                  .isF32());
}

TEST_F(DotAlgorithmsTest, EmitSingleTileDotPreservesBF16X9Algorithm) {
  constexpr char kHloText[] = R"hlo(
    HloModule test
    ENTRY test {
      p0 = f32[32,32] parameter(0)
      p1 = f32[32,32] parameter(1)
      ROOT dot = f32[32,32] dot(p0, p1),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0},
        algorithm=dot_bf16_bf16_f32_x9
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  auto* dot_instr = xla::Cast<HloDotInstruction>(
      module->entry_computation()->root_instruction());

  auto type = mlir::RankedTensorType::get({32, 32}, b_.getF32Type());
  DotOperands operands;
  operands.lhs = mlir::stablehlo::ConstantOp::create(
      b_, mlir::DenseElementsAttr::get(type, 1.0f));
  operands.rhs = mlir::stablehlo::ConstantOp::create(
      b_, mlir::DenseElementsAttr::get(type, 1.0f));
  operands.accumulator = mlir::stablehlo::ConstantOp::create(
      b_, mlir::DenseElementsAttr::get(type, 0.0f));

  ASSERT_OK_AND_ASSIGN(mlir::Value result,
                       EmitSingleTileDot(b_, *dot_instr, operands));

  auto add_op = mlir::dyn_cast<mlir::arith::AddFOp>(result.getDefiningOp());
  ASSERT_TRUE(add_op);
  auto dot_op = mlir::dyn_cast<mlir::stablehlo::DotGeneralOp>(
      add_op.getRhs().getDefiningOp());
  ASSERT_TRUE(dot_op);

  std::optional<mlir::stablehlo::DotAlgorithmAttr> algorithm =
      dot_op.getAlgorithm();
  ASSERT_TRUE(algorithm.has_value());
  EXPECT_TRUE(algorithm->getLhsPrecisionType().isBF16());
  EXPECT_TRUE(algorithm->getRhsPrecisionType().isBF16());
  EXPECT_TRUE(algorithm->getAccumulationType().isF32());
  EXPECT_EQ(algorithm->getLhsComponentCount(), 1);
  EXPECT_EQ(algorithm->getRhsComponentCount(), 1);
  EXPECT_EQ(algorithm->getNumPrimitiveOperations(), 9);
  EXPECT_FALSE(algorithm->getAllowImpreciseAccumulation());
}

TEST_F(DotAlgorithmsTest, SignedIntegerAccumulatorTypeDependsOnIsCpu) {
  auto kHloText = R"hlo(
    HloModule test
    ENTRY test {
      p0 = s32[32,32] parameter(0)
      p1 = s32[32,32] parameter(1)
      ROOT dot = s32[32,32] dot(p0, p1),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  auto* dot_instr = xla::Cast<HloDotInstruction>(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(mlir::Type gpu_acc_type,
                       GetDotAccumulatorType(b_, *dot_instr));
  EXPECT_TRUE(gpu_acc_type.isF32());

  ASSERT_OK_AND_ASSIGN(mlir::Type cpu_acc_type,
                       GetDotAccumulatorType(b_, *dot_instr, /*is_cpu=*/true));
  EXPECT_TRUE(cpu_acc_type.isSignlessInteger(32));
}

TEST_F(DotAlgorithmsTest, UnsignedIntegerAccumulatorTypeDependsOnIsCpu) {
  auto kHloText = R"hlo(
    HloModule test_u32
    ENTRY test {
      p0 = u32[32,32] parameter(0)
      p1 = u32[32,32] parameter(1)
      ROOT dot = u32[32,32] dot(p0, p1),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  auto* dot_instr = xla::Cast<HloDotInstruction>(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(mlir::Type gpu_acc_type,
                       GetDotAccumulatorType(b_, *dot_instr));
  EXPECT_TRUE(gpu_acc_type.isF32());

  ASSERT_OK_AND_ASSIGN(mlir::Type cpu_acc_type,
                       GetDotAccumulatorType(b_, *dot_instr, /*is_cpu=*/true));
  EXPECT_TRUE(cpu_acc_type.isSignlessInteger(32));
}

TEST_F(DotAlgorithmsTest, EmitSingleTileDotMismatchedAccumulatorReturnsError) {
  constexpr absl::string_view kHloText = R"hlo(
    HloModule test
    ENTRY test {
      p0 = bf16[32,32] parameter(0)
      p1 = bf16[32,32] parameter(1)
      ROOT dot = bf16[32,32] dot(p0, p1),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0},
        algorithm=dot_bf16_bf16_f32
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  auto* dot_instr = xla::Cast<HloDotInstruction>(
      module->entry_computation()->root_instruction());

  DotOperands operands;
  operands.lhs = CreateConst(b_, b_.getBF16Type(), 1.0f, {32, 32});
  operands.rhs = CreateConst(b_, b_.getBF16Type(), 1.0f, {32, 32});
  // Expected accumulator type is f32, not bf16.
  operands.accumulator = CreateConst(b_, b_.getBF16Type(), 0.0f, {32, 32});

  EXPECT_THAT(
      EmitSingleTileDot(b_, *dot_instr, operands),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("Expected dot accumulator element type to be f32, "
                         "but got bf16")));
}

constexpr absl::string_view kS32DotHlo = R"hlo(
  HloModule test
  ENTRY test {
    p0 = s32[32,32] parameter(0)
    p1 = s32[32,32] parameter(1)
    ROOT dot = s32[32,32] dot(p0, p1),
      lhs_contracting_dims={1},
      rhs_contracting_dims={0}
  }
)hlo";

TEST_F(DotAlgorithmsTest, EmitSingleTileDotCpuIntegerUsesI32Accumulator) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kS32DotHlo));
  auto* dot_instr = xla::Cast<HloDotInstruction>(
      module->entry_computation()->root_instruction());

  mlir::Value lhs = CreateConst(b_, b_.getI32Type(), 1, {32, 32});
  mlir::Value rhs = CreateConst(b_, b_.getI32Type(), 1, {32, 32});
  mlir::Value i32_acc = CreateConst(b_, b_.getI32Type(), 0, {32, 32});

  ASSERT_OK_AND_ASSIGN(
      mlir::Value result,
      EmitSingleTileDot(b_, *dot_instr, DotOperands{lhs, rhs, i32_acc},
                        /*is_cpu=*/true));
  EXPECT_TRUE(mlir::isa<mlir::arith::AddIOp>(result.getDefiningOp()));
  EXPECT_EQ(mlir::cast<mlir::ShapedType>(result.getType()).getElementType(),
            b_.getI32Type());
}

TEST_F(DotAlgorithmsTest, EmitSingleTileDotCpuIntegerRejectsF32Accumulator) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kS32DotHlo));
  auto* dot_instr = xla::Cast<HloDotInstruction>(
      module->entry_computation()->root_instruction());

  mlir::Value lhs = CreateConst(b_, b_.getI32Type(), 1, {32, 32});
  mlir::Value rhs = CreateConst(b_, b_.getI32Type(), 1, {32, 32});
  mlir::Value f32_acc = CreateConst(b_, b_.getF32Type(), 0.0f, {32, 32});

  EXPECT_THAT(
      EmitSingleTileDot(b_, *dot_instr, DotOperands{lhs, rhs, f32_acc},
                        /*is_cpu=*/true),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("Expected dot accumulator element type to be i32, "
                         "but got f32")));
}

TEST_F(DotAlgorithmsTest, EmitSingleTileDotGpuIntegerUsesF32Accumulator) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kS32DotHlo));
  auto* dot_instr = xla::Cast<HloDotInstruction>(
      module->entry_computation()->root_instruction());

  mlir::Value lhs = CreateConst(b_, b_.getI32Type(), 1, {32, 32});
  mlir::Value rhs = CreateConst(b_, b_.getI32Type(), 1, {32, 32});
  mlir::Value f32_acc = CreateConst(b_, b_.getF32Type(), 0.0f, {32, 32});

  ASSERT_OK_AND_ASSIGN(
      mlir::Value result,
      EmitSingleTileDot(b_, *dot_instr, DotOperands{lhs, rhs, f32_acc},
                        /*is_cpu=*/false));
  EXPECT_TRUE(mlir::isa<mlir::arith::AddFOp>(result.getDefiningOp()));
  EXPECT_EQ(mlir::cast<mlir::ShapedType>(result.getType()).getElementType(),
            b_.getF32Type());
}

TEST_F(DotAlgorithmsTest, EmitSingleTileDotGpuIntegerRejectsI32Accumulator) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kS32DotHlo));
  auto* dot_instr = xla::Cast<HloDotInstruction>(
      module->entry_computation()->root_instruction());

  mlir::Value lhs = CreateConst(b_, b_.getI32Type(), 1, {32, 32});
  mlir::Value rhs = CreateConst(b_, b_.getI32Type(), 1, {32, 32});
  mlir::Value i32_acc = CreateConst(b_, b_.getI32Type(), 0, {32, 32});

  EXPECT_THAT(
      EmitSingleTileDot(b_, *dot_instr, DotOperands{lhs, rhs, i32_acc},
                        /*is_cpu=*/false),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("Expected dot accumulator element type to be f32, "
                         "but got i32")));
}

struct DotAccumulatorTestCase {
  std::string name;
  std::string lhs_type;
  std::string rhs_type;
  std::string out_type;
  std::string algorithm_attr;
  PrimitiveType expected_acc_type;
};

class DotAlgorithmsAccumulatorTest
    : public DotAlgorithmsTest,
      public testing::WithParamInterface<DotAccumulatorTestCase> {};

TEST_P(DotAlgorithmsAccumulatorTest, ResultMatchesAccumulator) {
  const DotAccumulatorTestCase& test_case = GetParam();
  std::string hlo_text = absl::Substitute(
      R"hlo(
        HloModule test_$0
        ENTRY test {
          p0 = $1[32,32] parameter(0)
          p1 = $2[32,32] parameter(1)
          ROOT dot = $3[32,32] dot(p0, p1),
            lhs_contracting_dims={1}, rhs_contracting_dims={0}$4
        }
      )hlo",
      test_case.name, test_case.lhs_type, test_case.rhs_type,
      test_case.out_type,
      test_case.algorithm_attr.empty()
          ? ""
          : absl::StrCat(", algorithm=", test_case.algorithm_attr));

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  auto* dot_instr = xla::Cast<HloDotInstruction>(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      mlir::Type expected_acc_type,
      PrimitiveTypeToMlirType(b_, test_case.expected_acc_type));
  ASSERT_OK_AND_ASSIGN(mlir::Type acc_type,
                       GetDotAccumulatorType(b_, *dot_instr));
  ASSERT_EQ(acc_type, expected_acc_type);

  ASSERT_OK_AND_ASSIGN(mlir::Type lhs_type,
                       PrimitiveTypeToMlirType(
                           b_, dot_instr->operand(0)->shape().element_type()));
  ASSERT_OK_AND_ASSIGN(mlir::Type rhs_type,
                       PrimitiveTypeToMlirType(
                           b_, dot_instr->operand(1)->shape().element_type()));

  DotOperands operands{
      CreateConst(b_, lhs_type, 1, {32, 32}),
      CreateConst(b_, rhs_type, 1, {32, 32}),
      CreateConst(b_, acc_type, 0, {32, 32}),
  };
  ASSERT_OK_AND_ASSIGN(mlir::Value result,
                       EmitSingleTileDot(b_, *dot_instr, operands));
  EXPECT_EQ(mlir::cast<mlir::ShapedType>(result.getType()).getElementType(),
            expected_acc_type);
  if (mlir::isa<mlir::IntegerType>(expected_acc_type)) {
    EXPECT_TRUE(mlir::isa<mlir::arith::AddIOp>(result.getDefiningOp()));
  } else {
    EXPECT_TRUE(mlir::isa<mlir::arith::AddFOp>(result.getDefiningOp()));
  }
}

INSTANTIATE_TEST_SUITE_P(
    AcrossAlgorithms, DotAlgorithmsAccumulatorTest,
    testing::ValuesIn<DotAccumulatorTestCase>({
        {.name = "F16",
         .lhs_type = "f16",
         .rhs_type = "f16",
         .out_type = "f16",
         .algorithm_attr = "dot_f16_f16_f16",
         .expected_acc_type = F16},
        {.name = "BF16",
         .lhs_type = "bf16",
         .rhs_type = "bf16",
         .out_type = "bf16",
         .algorithm_attr = "dot_bf16_bf16_bf16",
         .expected_acc_type = BF16},
        {.name = "TF32",
         .lhs_type = "f32",
         .rhs_type = "f32",
         .out_type = "f32",
         .algorithm_attr = "dot_tf32_tf32_f32",
         .expected_acc_type = F32},
        {.name = "F64",
         .lhs_type = "f64",
         .rhs_type = "f64",
         .out_type = "f64",
         .algorithm_attr = "dot_f64_f64_f64",
         .expected_acc_type = F64},
        {.name = "BF16F32",
         .lhs_type = "bf16",
         .rhs_type = "bf16",
         .out_type = "bf16",
         .algorithm_attr = "dot_bf16_bf16_f32",
         .expected_acc_type = F32},
        {.name = "F8E4M3FN",
         .lhs_type = "f8e4m3fn",
         .rhs_type = "f8e4m3fn",
         .out_type = "f32",
         .expected_acc_type = F32},
        {.name = "S8",
         .lhs_type = "s8",
         .rhs_type = "s8",
         .out_type = "s32",
         .expected_acc_type = S32},
    }),
    [](const testing::TestParamInfo<DotAccumulatorTestCase>& info) {
      return info.param.name;
    });

}  // namespace
}  // namespace xla::xtile
