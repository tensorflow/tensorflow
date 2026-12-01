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

#include <gmock/gmock.h>
#include <gtest/gtest.h>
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

namespace xla::xtile {
namespace {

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

}  // namespace
}  // namespace xla::xtile
