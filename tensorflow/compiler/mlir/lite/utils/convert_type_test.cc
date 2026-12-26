/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/compiler/mlir/lite/utils/convert_type.h"

#include <gtest/gtest.h>
#include "mlir/Dialect/Quant/IR/Quant.h"  // from @llvm-project
#include "mlir/Dialect/Quant/IR/QuantTypes.h"  // from @llvm-project
#include "mlir/IR/Block.h"  // from @llvm-project
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/IR/Location.h"  // from @llvm-project
#include "mlir/IR/MLIRContext.h"  // from @llvm-project
#include "mlir/IR/OwningOpRef.h"  // from @llvm-project
#include "mlir/IR/Types.h"  // from @llvm-project
#include "mlir/IR/Value.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"
#include "tensorflow/compiler/mlir/lite/ir/tfl_types.h"
#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"
#include "tensorflow/compiler/mlir/lite/utils/tf_convert_type.h"
#include "tensorflow/core/ir/types/dialect.h"

namespace tflite {
namespace {

class ConvertTypeTest : public ::testing::Test {
 protected:
  ConvertTypeTest() : builder_(&context_) {
    context_
        .loadDialect<mlir::TFL::TensorFlowLiteDialect,
                     mlir::quant::QuantDialect, mlir::tf_type::TFTypeDialect>();
  }

  mlir::MLIRContext context_;
  mlir::Builder builder_;
};

TEST_F(ConvertTypeTest, ConvertElementTypeReturnsTflTypes) {
  EXPECT_TRUE(mlir::isa<mlir::TFL::StringType>(
      ConvertElementType(TensorType_STRING, builder_)));
  EXPECT_TRUE(mlir::isa<mlir::TFL::ResourceType>(
      ConvertElementType(TensorType_RESOURCE, builder_)));
  EXPECT_TRUE(mlir::isa<mlir::TFL::VariantType>(
      ConvertElementType(TensorType_VARIANT, builder_)));
  EXPECT_TRUE(ConvertElementType(TensorType_INT8, builder_).isInteger(8));
}

TEST_F(ConvertTypeTest, ConvertElementTypeToTfTypeReturnsTfTypes) {
  EXPECT_TRUE(mlir::isa<mlir::tf_type::StringType>(
      ConvertElementTypeToTfType(TensorType_STRING, builder_)));
  EXPECT_TRUE(mlir::isa<mlir::tf_type::ResourceType>(
      ConvertElementTypeToTfType(TensorType_RESOURCE, builder_)));
  EXPECT_TRUE(mlir::isa<mlir::tf_type::VariantType>(
      ConvertElementTypeToTfType(TensorType_VARIANT, builder_)));
  EXPECT_TRUE(ConvertElementTypeToTfType(TensorType_FLOAT32, builder_).isF32());
}

TEST_F(ConvertTypeTest, ConvertTypeToTensorTypeAcceptsTflAndTfTypes) {
  EXPECT_EQ(ConvertTypeToTensorType(mlir::TFL::StringType::get(&context_)),
            TensorType_STRING);
  EXPECT_EQ(ConvertTypeToTensorType(mlir::TFL::Quint8Type::get(&context_)),
            TensorType_UINT8);
  EXPECT_EQ(ConvertTypeToTensorType(mlir::TFL::ResourceType::get(&context_)),
            TensorType_RESOURCE);
  EXPECT_EQ(ConvertTypeToTensorType(mlir::TFL::VariantType::get(&context_)),
            TensorType_VARIANT);
  EXPECT_EQ(ConvertTypeToTensorType(mlir::tf_type::StringType::get(&context_)),
            TensorType_STRING);
  EXPECT_EQ(ConvertTypeToTensorType(mlir::tf_type::Quint8Type::get(&context_)),
            TensorType_UINT8);
  EXPECT_EQ(
      ConvertTypeToTensorType(mlir::tf_type::ResourceType::get(&context_)),
      TensorType_RESOURCE);
  EXPECT_EQ(ConvertTypeToTensorType(mlir::tf_type::VariantType::get(&context_)),
            TensorType_VARIANT);
}

TEST_F(ConvertTypeTest, NotFromQuantOpOrSameQuantTypeChecksQuantizedValues) {
  auto q_scale_1 = mlir::quant::UniformQuantizedType::get(
      mlir::quant::QuantizationFlags::Signed, builder_.getI8Type(),
      builder_.getF32Type(), /*scale=*/0.01, /*zeroPoint=*/0,
      /*storageTypeMin=*/-128, /*storageTypeMax=*/127);
  auto q_scale_2 = mlir::quant::UniformQuantizedType::get(
      mlir::quant::QuantizationFlags::Signed, builder_.getI8Type(),
      builder_.getF32Type(), /*scale=*/0.05, /*zeroPoint=*/0,
      /*storageTypeMin=*/-128, /*storageTypeMax=*/127);
  auto q_zp_1 = mlir::quant::UniformQuantizedType::get(
      mlir::quant::QuantizationFlags::Signed, builder_.getI8Type(),
      builder_.getF32Type(), /*scale=*/0.01, /*zeroPoint=*/1,
      /*storageTypeMin=*/-128, /*storageTypeMax=*/127);

  auto f32_tensor = mlir::RankedTensorType::get({2, 4}, builder_.getF32Type());
  auto q1_tensor = mlir::RankedTensorType::get({2, 4}, q_scale_1);
  auto q1_other_shape = mlir::RankedTensorType::get({1, 8}, q_scale_1);
  auto q2_tensor = mlir::RankedTensorType::get({2, 4}, q_scale_2);
  auto q_zp_tensor = mlir::RankedTensorType::get({2, 4}, q_zp_1);

  auto loc = builder_.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(loc);
  mlir::Block* block = module->getBody();
  mlir::Value q1_arg = block->addArgument(q1_tensor, loc);
  mlir::Value f32_arg = block->addArgument(f32_tensor, loc);

  // Quantized value not produced by QuantizeOp must match quant element type.
  EXPECT_TRUE(
      NotFromQuantOpOrSameQuantType(q1_arg, mlir::TypeAttr::get(q1_tensor)));
  EXPECT_TRUE(NotFromQuantOpOrSameQuantType(
      q1_arg, mlir::TypeAttr::get(q1_other_shape)));
  EXPECT_FALSE(
      NotFromQuantOpOrSameQuantType(q1_arg, mlir::TypeAttr::get(q2_tensor)));
  EXPECT_FALSE(
      NotFromQuantOpOrSameQuantType(q1_arg, mlir::TypeAttr::get(q_zp_tensor)));

  // Unquantized values remain unconstrained.
  EXPECT_TRUE(
      NotFromQuantOpOrSameQuantType(f32_arg, mlir::TypeAttr::get(q2_tensor)));

  // QuantizeOp output continues to compare qtype attributes.
  mlir::OpBuilder op_builder = mlir::OpBuilder::atBlockEnd(block);
  auto q_op = mlir::TFL::QuantizeOp::create(op_builder, loc, q1_tensor, f32_arg,
                                            mlir::TypeAttr::get(q1_tensor));
  EXPECT_TRUE(NotFromQuantOpOrSameQuantType(q_op.getResult(),
                                            mlir::TypeAttr::get(q1_tensor)));
  EXPECT_FALSE(NotFromQuantOpOrSameQuantType(q_op.getResult(),
                                             mlir::TypeAttr::get(q2_tensor)));

  // Different storage bitwidth must not match.
  auto q_i16 = mlir::quant::UniformQuantizedType::get(
      mlir::quant::QuantizationFlags::Signed, builder_.getIntegerType(16),
      builder_.getF32Type(), /*scale=*/0.01, /*zeroPoint=*/0,
      /*storageTypeMin=*/-32768, /*storageTypeMax=*/32767);
  auto q_i16_tensor = mlir::RankedTensorType::get({2, 4}, q_i16);
  EXPECT_FALSE(
      NotFromQuantOpOrSameQuantType(q1_arg, mlir::TypeAttr::get(q_i16_tensor)));

  // Per-axis quantized types must match scales and axes.
  auto q_per_axis_1 = mlir::quant::UniformQuantizedPerAxisType::get(
      mlir::quant::QuantizationFlags::Signed, builder_.getI8Type(),
      builder_.getF32Type(), /*scales=*/{0.01, 0.02}, /*zeroPoints=*/{0, 0},
      /*quantizedDimension=*/0, /*storageTypeMin=*/-128,
      /*storageTypeMax=*/127);
  auto q_per_axis_2 = mlir::quant::UniformQuantizedPerAxisType::get(
      mlir::quant::QuantizationFlags::Signed, builder_.getI8Type(),
      builder_.getF32Type(), /*scales=*/{0.01, 0.03}, /*zeroPoints=*/{0, 0},
      /*quantizedDimension=*/0, /*storageTypeMin=*/-128,
      /*storageTypeMax=*/127);
  auto q_pa1_tensor = mlir::RankedTensorType::get({2, 4}, q_per_axis_1);
  auto q_pa2_tensor = mlir::RankedTensorType::get({2, 4}, q_per_axis_2);
  mlir::Value q_pa1_arg = block->addArgument(q_pa1_tensor, loc);
  EXPECT_TRUE(NotFromQuantOpOrSameQuantType(q_pa1_arg,
                                            mlir::TypeAttr::get(q_pa1_tensor)));
  EXPECT_FALSE(NotFromQuantOpOrSameQuantType(
      q_pa1_arg, mlir::TypeAttr::get(q_pa2_tensor)));

  // Non-QuantizedType DequantizeOp inputs (f16, f8) must not match quantized
  // target types.
  auto f16_tensor = mlir::RankedTensorType::get({2, 4}, builder_.getF16Type());
  auto f8_tensor = mlir::RankedTensorType::get(
      {2, 4}, mlir::Float8E4M3FNType::get(&context_));
  mlir::Value f16_arg = block->addArgument(f16_tensor, loc);
  mlir::Value f8_arg = block->addArgument(f8_tensor, loc);
  EXPECT_FALSE(
      NotFromQuantOpOrSameQuantType(f16_arg, mlir::TypeAttr::get(q1_tensor)));
  EXPECT_FALSE(
      NotFromQuantOpOrSameQuantType(f8_arg, mlir::TypeAttr::get(q1_tensor)));
}

}  // namespace
}  // namespace tflite
