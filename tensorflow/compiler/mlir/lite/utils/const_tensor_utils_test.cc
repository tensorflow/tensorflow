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

#include "tensorflow/compiler/mlir/lite/utils/const_tensor_utils.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributeInterfaces.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/IR/MLIRContext.h"  // from @llvm-project
#include "mlir/IR/Types.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"
#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"

namespace mlir {
namespace TFL {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

struct BlockwiseTensorOptions {
  std::vector<int32_t> shape;
  int32_t block_size = 0;
  std::vector<int32_t> block_shape;
  int32_t quantized_dimension = 0;
  int32_t scales_idx = 0;
  int32_t zero_points_idx = -1;
};

tflite::TensorT MakeBlockwiseTensor(BlockwiseTensorOptions options) {
  tflite::TensorT tensor;
  tensor.type = tflite::TensorType_INT4;
  tensor.shape = std::move(options.shape);
  tensor.has_rank = true;
  tensor.quantization = std::make_unique<tflite::QuantizationParametersT>();
  tensor.quantization->quantized_dimension = options.quantized_dimension;
  tflite::BlockwiseQuantizationT blockwise;
  blockwise.scales = options.scales_idx;
  blockwise.zero_points = options.zero_points_idx;
  blockwise.block_size = options.block_size;
  blockwise.block_shape = std::move(options.block_shape);
  tensor.quantization->details.Set(std::move(blockwise));
  return tensor;
}

std::vector<uint8_t> EncodeFloat32(llvm::ArrayRef<float> values) {
  std::vector<uint8_t> bytes;
  bytes.reserve(values.size() * sizeof(uint32_t));
  for (float value : values) {
    const uint32_t bits = absl::bit_cast<uint32_t>(value);
    for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
      bytes.push_back(static_cast<uint8_t>((bits >> (byte_idx * 8)) & 0xff));
    }
  }
  return bytes;
}

std::vector<uint8_t> EncodeInt32(llvm::ArrayRef<int32_t> values) {
  std::vector<uint8_t> bytes;
  bytes.reserve(values.size() * sizeof(uint32_t));
  for (int32_t value : values) {
    const uint32_t bits = static_cast<uint32_t>(value);
    for (int byte_idx = 0; byte_idx < 4; ++byte_idx) {
      bytes.push_back(static_cast<uint8_t>((bits >> (byte_idx * 8)) & 0xff));
    }
  }
  return bytes;
}

std::unique_ptr<tflite::TensorT> MakeParamTensor(tflite::TensorType type,
                                                 std::vector<int32_t> shape) {
  auto tensor = std::make_unique<tflite::TensorT>();
  tensor->type = type;
  tensor->shape = std::move(shape);
  tensor->has_rank = true;
  return tensor;
}

TEST(ConstTensorUtilsBlockwiseTest, HasBlockwiseQuantizationDetectsAllForms) {
  tflite::TensorT plain;
  EXPECT_FALSE(HasBlockwiseQuantization(plain));

  tflite::TensorT affine;
  affine.quantization = std::make_unique<tflite::QuantizationParametersT>();
  affine.quantization->scale = {0.5f};
  affine.quantization->zero_point = {0};
  EXPECT_FALSE(HasBlockwiseQuantization(affine));

  EXPECT_TRUE(HasBlockwiseQuantization(
      MakeBlockwiseTensor({.shape = {2, 64}, .block_size = 64})));
  EXPECT_TRUE(HasBlockwiseQuantization(
      MakeBlockwiseTensor({.shape = {2, 64}, .block_shape = {1, 64}})));

  // Malformed union with BlockwiseQuantization type tag and null payload must
  // still be flagged so callers never fall back to unquantized handling.
  tflite::TensorT malformed;
  malformed.quantization = std::make_unique<tflite::QuantizationParametersT>();
  malformed.quantization->details.type =
      tflite::QuantizationDetails_BlockwiseQuantization;
  EXPECT_TRUE(HasBlockwiseQuantization(malformed));
}

TEST(ConstTensorUtilsBlockwiseTest, ResolveBlockwiseShapeValidCases) {
  // Explicit V2 block_shape (static and dynamic tensor dimensions).
  EXPECT_THAT(
      ResolveBlockwiseShape(
          MakeBlockwiseTensor(
              {.shape = {4, 64}, .block_size = 32, .block_shape = {2, 64}}),
          {4, 64}, {2, 1}),
      IsOkAndHolds(ElementsAre(2, 64)));
  EXPECT_THAT(
      ResolveBlockwiseShape(
          MakeBlockwiseTensor({.shape = {1, -1}, .block_shape = {1, 64}}),
          {1, mlir::ShapedType::kDynamic}, {1, 2}),
      IsOkAndHolds(ElementsAre(1, 64)));

  // Rank-matched legacy V1 shapes.
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {64, 1}, .block_size = 64}),
                  {64, 1}, {1, 1}),
              IsOkAndHolds(ElementsAre(64, 1)));
  // Single candidate axis with no axis strictly differing from tensor shape and
  // block_size > 1.
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {4, 1}, .block_size = 64}),
                  {4, 1}, {4, 1}),
              IsOkAndHolds(ElementsAre(1, 64)));
  EXPECT_THAT(
      ResolveBlockwiseShape(
          MakeBlockwiseTensor(
              {.shape = {1, 1}, .block_size = 64, .quantized_dimension = 0}),
          {1, 1}, {1, 1}),
      IsOkAndHolds(ElementsAre(1, 64)));
  EXPECT_THAT(
      ResolveBlockwiseShape(
          MakeBlockwiseTensor(
              {.shape = {1, 1}, .block_size = 64, .quantized_dimension = 1}),
          {1, 1}, {1, 1}),
      IsOkAndHolds(ElementsAre(64, 1)));
  EXPECT_THAT(
      ResolveBlockwiseShape(
          MakeBlockwiseTensor(
              {.shape = {1, 1}, .block_size = 64, .quantized_dimension = -1}),
          {1, 1}, {1, 1}),
      IsOkAndHolds(ElementsAre(64, 1)));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {4, 8}, .block_size = 1}),
                  {4, 8}, {4, 8}),
              IsOkAndHolds(ElementsAre(1, 1)));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {2, 70}, .block_size = 64}),
                  {2, 70}, {2, 2}),
              IsOkAndHolds(ElementsAre(1, 64)));
  EXPECT_THAT(
      ResolveBlockwiseShape(
          MakeBlockwiseTensor({.shape = {64}, .block_size = 32}), {64}, {2}),
      IsOkAndHolds(ElementsAre(32)));

  // Flattened 1D legacy V1 scales (last-axis blocking).
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {2, 70}, .block_size = 64}),
                  {2, 70}, {4}),
              IsOkAndHolds(ElementsAre(1, 64)));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {2, 2, 128}, .block_size = 64}),
                  {2, 2, 128}, {8}),
              IsOkAndHolds(ElementsAre(1, 1, 64)));
}

TEST(ConstTensorUtilsBlockwiseTest, ResolveBlockwiseShapeInvalidCases) {
  tflite::TensorT plain;
  EXPECT_THAT(ResolveBlockwiseShape(plain, {2, 128}, {2, 2}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  tflite::TensorT malformed;
  malformed.quantization = std::make_unique<tflite::QuantizationParametersT>();
  malformed.quantization->details.type =
      tflite::QuantizationDetails_BlockwiseQuantization;
  EXPECT_THAT(ResolveBlockwiseShape(malformed, {2, 128}, {2, 2}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Invalid legacy V1 metadata and shapes.
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {2, 128}, .block_size = 0}),
                  {2, 128}, {2, 2}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {}, .block_size = 64}), {}, {}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {2, 128}, .block_size = 64}),
                  {2, 128}, {3}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {2, 128}, .block_size = 64}),
                  {2, 128}, {0}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {2, 128}, .block_size = 64}),
                  {2, mlir::ShapedType::kDynamic}, {4}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {1, 1}, .block_size = 1}),
                  {int64_t{1} << 40, int64_t{1} << 40}, {1}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {2, 128}, .block_size = 64}),
                  {2, 128}, {1, 2, 2}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {2, 128}, .block_size = 64}),
                  {2, 128}, {2, 0}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {-1, 128}, .block_size = 64}),
                  {mlir::ShapedType::kDynamic, 128}, {1, 2}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {2, 128}, .block_size = 64}),
                  {2, 128}, {2, 3}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {4, 128}, .block_size = 64}),
                  {4, 128}, {1, 2}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveBlockwiseShape(
                  MakeBlockwiseTensor({.shape = {4, 128}, .block_size = 64}),
                  {4, 128}, {4, 128}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Invalid explicit V2 block_shape (rank mismatch and non-positive entries).
  EXPECT_THAT(
      ResolveBlockwiseShape(
          MakeBlockwiseTensor({.shape = {2, 64}, .block_shape = {1, 1, 64}}),
          {2, 64}, {1, 1, 1}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      ResolveBlockwiseShape(
          MakeBlockwiseTensor({.shape = {2, 64}, .block_shape = {1, 64}}),
          {2, 64}, {2}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      ResolveBlockwiseShape(
          MakeBlockwiseTensor({.shape = {2, 64}, .block_shape = {0, 64}}),
          {2, 64}, {2, 1}),
      StatusIs(absl::StatusCode::kInvalidArgument));
  // Raw TFLite -1 (instead of mlir::ShapedType::kDynamic) must be rejected.
  EXPECT_THAT(
      ResolveBlockwiseShape(
          MakeBlockwiseTensor({.shape = {1, -1}, .block_shape = {1, 64}}),
          {1, -1}, {1, 1}),
      StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ConstTensorUtilsBlockwiseTest, GetTensorTypeGuardsAndShapeValidation) {
  MLIRContext context;
  context.loadDialect<TensorFlowLiteDialect>();
  Builder builder(&context);

  tflite::TensorT v1_tensor =
      MakeBlockwiseTensor({.shape = {2, 64}, .block_size = 64});
  EXPECT_THAT(GetTensorType(v1_tensor, builder, /*is_constant=*/true,
                            /*is_intermediate=*/false, /*get_storage=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument));

  absl::StatusOr<mlir::TensorType> storage_type =
      GetTensorType(v1_tensor, builder, /*is_constant=*/true,
                    /*is_intermediate=*/false, /*get_storage=*/true);
  ASSERT_THAT(storage_type, IsOk());
  auto ranked = mlir::dyn_cast<RankedTensorType>(*storage_type);
  ASSERT_NE(ranked, nullptr);
  EXPECT_THAT(ranked.getShape(), ElementsAre(2, 64));
  EXPECT_TRUE(ranked.getElementType().isSignlessInteger(4));

  absl::StatusOr<mlir::TensorType> intermediate_storage =
      GetTensorType(v1_tensor, builder, /*is_constant=*/false,
                    /*is_intermediate=*/true, /*get_storage=*/true);
  ASSERT_THAT(intermediate_storage, IsOk());
  auto intermediate_ranked =
      mlir::dyn_cast<RankedTensorType>(*intermediate_storage);
  ASSERT_NE(intermediate_ranked, nullptr);
  EXPECT_THAT(intermediate_ranked.getShape(), ElementsAre(2, 64));
  EXPECT_TRUE(intermediate_ranked.getElementType().isSignlessInteger(4));

  tflite::TensorT bad_shape;
  bad_shape.type = tflite::TensorType_FLOAT32;
  bad_shape.shape = {2, -2};
  bad_shape.has_rank = true;
  EXPECT_THAT(GetTensorType(bad_shape, builder),
              StatusIs(absl::StatusCode::kInvalidArgument));

  tflite::TensorT bad_signature;
  bad_signature.type = tflite::TensorType_FLOAT32;
  bad_signature.shape = {2, 4};
  bad_signature.shape_signature = {2, -2};
  bad_signature.has_rank = true;
  EXPECT_THAT(GetTensorType(bad_signature, builder),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ConstTensorUtilsBlockwiseTest, GetCheckedTensorSizeInBytesChecksOverflow) {
  MLIRContext context;
  Builder builder(&context);

  EXPECT_THAT(GetCheckedTensorSizeInBytes(
                  RankedTensorType::get({}, builder.getF32Type())),
              IsOkAndHolds(4));
  EXPECT_THAT(GetCheckedTensorSizeInBytes(
                  RankedTensorType::get({}, builder.getIntegerType(4))),
              IsOkAndHolds(1));
  EXPECT_THAT(GetCheckedTensorSizeInBytes(
                  RankedTensorType::get({}, builder.getI1Type())),
              IsOkAndHolds(1));
  EXPECT_THAT(GetCheckedTensorSizeInBytes(
                  RankedTensorType::get({2, 0}, builder.getF32Type())),
              IsOkAndHolds(0));
  EXPECT_THAT(GetCheckedTensorSizeInBytes(
                  RankedTensorType::get({3}, builder.getIntegerType(4))),
              IsOkAndHolds(2));
  EXPECT_THAT(GetCheckedTensorSizeInBytes(
                  RankedTensorType::get({2, 3}, builder.getIntegerType(4))),
              IsOkAndHolds(3));
  EXPECT_THAT(GetCheckedTensorSizeInBytes(
                  RankedTensorType::get({5}, builder.getIntegerType(2))),
              IsOkAndHolds(2));
  EXPECT_THAT(GetCheckedTensorSizeInBytes(
                  RankedTensorType::get({3}, builder.getI1Type())),
              IsOkAndHolds(3));
  EXPECT_THAT(GetCheckedTensorSizeInBytes(
                  RankedTensorType::get({2, 4}, builder.getF16Type())),
              IsOkAndHolds(16));

  EXPECT_THAT(GetCheckedTensorSizeInBytes(RankedTensorType::get(
                  {1 << 30, 1 << 30}, builder.getF16Type())),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("bit size overflows")));
  EXPECT_THAT(
      GetCheckedTensorSizeInBytes(RankedTensorType::get(
          {int64_t{1} << 40, int64_t{1} << 40}, builder.getIntegerType(4))),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("element count overflows")));
  EXPECT_THAT(GetCheckedTensorSizeInBytes(RankedTensorType::get(
                  {int64_t{1} << 30, int64_t{1} << 30, 8, 0},
                  builder.getIntegerType(4))),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("element count overflows")));
  EXPECT_THAT(
      GetCheckedTensorSizeInBytes(RankedTensorType::get(
          {int64_t{1} << 30, int64_t{1} << 30, 8}, builder.getI1Type())),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("element count overflows")));
  EXPECT_THAT(GetCheckedTensorSizeInBytes(RankedTensorType::get(
                  {2, mlir::ShapedType::kDynamic}, builder.getF32Type())),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(GetCheckedTensorSizeInBytes(
                  RankedTensorType::get({2}, builder.getIndexType())),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ConstTensorUtilsBlockwiseTest,
     GetBlockwiseQuantizedTypeValidatesParamsAndSupportsDynamicV2) {
  MLIRContext context;
  context.loadDialect<TensorFlowLiteDialect>();
  Builder builder(&context);

  const std::vector<uint8_t> scale_bytes = EncodeFloat32({0.5f, 1.0f});
  const std::vector<uint8_t> empty_bytes;
  const std::vector<uint8_t> dummy_bytes = {1, 2};
  auto get_buffer =
      [&](int32_t idx) -> absl::StatusOr<llvm::ArrayRef<uint8_t>> {
    if (idx == 0 || idx == 12) return scale_bytes;
    if (idx == 1 || idx == 9) return empty_bytes;
    return dummy_bytes;
  };

  std::vector<std::unique_ptr<tflite::TensorT>> subgraph_tensors;
  // 0: valid f32 scales [2, 1].
  subgraph_tensors.push_back(
      MakeParamTensor(tflite::TensorType_FLOAT32, {2, 1}));
  // 1: overflowing f16 shape {2^30, 2^30}.
  subgraph_tensors.push_back(
      MakeParamTensor(tflite::TensorType_FLOAT16, {1 << 30, 1 << 30}));
  // 2: unsupported STRING scales with non-empty buffer.
  subgraph_tensors.push_back(
      MakeParamTensor(tflite::TensorType_STRING, {2, 1}));
  // 3: unsupported BOOL (i1) zero points.
  subgraph_tensors.push_back(MakeParamTensor(tflite::TensorType_BOOL, {2, 1}));
  // 4: sparse scales tensor.
  auto sparse_scales = MakeParamTensor(tflite::TensorType_FLOAT32, {2, 1});
  sparse_scales->sparsity = std::make_unique<tflite::SparsityParametersT>();
  subgraph_tensors.push_back(std::move(sparse_scales));
  // 5: variable scales tensor.
  auto var_scales = MakeParamTensor(tflite::TensorType_FLOAT32, {2, 1});
  var_scales->is_variable = true;
  subgraph_tensors.push_back(std::move(var_scales));
  // 6: affine-quantized scales tensor (with empty scale to guard against
  // crash).
  auto affine_scales = MakeParamTensor(tflite::TensorType_INT8, {2, 1});
  affine_scales->quantization =
      std::make_unique<tflite::QuantizationParametersT>();
  affine_scales->quantization->zero_point = {0};
  subgraph_tensors.push_back(std::move(affine_scales));
  // 7: out-of-range TensorType enum byte (pins default UB guard).
  subgraph_tensors.push_back(
      MakeParamTensor(static_cast<tflite::TensorType>(99), {2, 1}));
  // 8: self-referential blockwise-quantized scales tensor.
  subgraph_tensors.push_back(
      std::make_unique<tflite::TensorT>(MakeBlockwiseTensor(
          {.shape = {2, 1}, .block_size = 1, .scales_idx = 8})));
  // 9: f32 scales [2, 1] backed by an empty buffer.
  subgraph_tensors.push_back(
      MakeParamTensor(tflite::TensorType_FLOAT32, {2, 1}));
  // 10: scale-only scales tensor (with empty zero_point).
  auto scale_only_scales = MakeParamTensor(tflite::TensorType_FLOAT32, {2, 1});
  scale_only_scales->quantization =
      std::make_unique<tflite::QuantizationParametersT>();
  scale_only_scales->quantization->scale = {0.5f};
  subgraph_tensors.push_back(std::move(scale_only_scales));
  // 11: non-blockwise QuantizationDetails scales tensor.
  auto custom_quant_scales = MakeParamTensor(tflite::TensorType_INT8, {2, 1});
  custom_quant_scales->quantization =
      std::make_unique<tflite::QuantizationParametersT>();
  custom_quant_scales->quantization->details.Set(tflite::CustomQuantizationT{});
  subgraph_tensors.push_back(std::move(custom_quant_scales));
  // 12: valid scales tensor with non-null empty QuantizationParametersT.
  auto empty_quant_scales = MakeParamTensor(tflite::TensorType_FLOAT32, {2, 1});
  empty_quant_scales->quantization =
      std::make_unique<tflite::QuantizationParametersT>();
  subgraph_tensors.push_back(std::move(empty_quant_scales));

  const mlir::Type i4_type = builder.getIntegerType(4);

  EXPECT_THAT(GetBlockwiseQuantizedType(
                  MakeBlockwiseTensor(
                      {.shape = {2, 64}, .block_size = 64, .scales_idx = 99}),
                  {2, 64}, builder, i4_type, subgraph_tensors, get_buffer),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("invalid scales tensor index")));
  EXPECT_THAT(
      GetBlockwiseQuantizedType(
          MakeBlockwiseTensor(
              {.shape = {2, 64}, .block_size = 64, .zero_points_idx = -2}),
          {2, 64}, builder, i4_type, subgraph_tensors, get_buffer),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      GetBlockwiseQuantizedType(
          MakeBlockwiseTensor(
              {.shape = {2, 64}, .block_size = 64, .scales_idx = 1}),
          {2, 64}, builder, i4_type, subgraph_tensors, get_buffer),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("overflows")));
  EXPECT_THAT(GetBlockwiseQuantizedType(
                  MakeBlockwiseTensor(
                      {.shape = {2, 64}, .block_size = 64, .scales_idx = 2}),
                  {2, 64}, builder, i4_type, subgraph_tensors, get_buffer),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported type")));
  EXPECT_THAT(
      GetBlockwiseQuantizedType(
          MakeBlockwiseTensor(
              {.shape = {2, 64}, .block_size = 64, .zero_points_idx = 3}),
          {2, 64}, builder, i4_type, subgraph_tensors, get_buffer),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("unsupported type")));
  EXPECT_THAT(
      GetBlockwiseQuantizedType(
          MakeBlockwiseTensor(
              {.shape = {2, 64}, .block_size = 64, .scales_idx = 4}),
          {2, 64}, builder, i4_type, subgraph_tensors, get_buffer),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("sparse")));
  EXPECT_THAT(
      GetBlockwiseQuantizedType(
          MakeBlockwiseTensor(
              {.shape = {2, 64}, .block_size = 64, .scales_idx = 5}),
          {2, 64}, builder, i4_type, subgraph_tensors, get_buffer),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("variable")));
  EXPECT_THAT(
      GetBlockwiseQuantizedType(
          MakeBlockwiseTensor(
              {.shape = {2, 64}, .block_size = 64, .scales_idx = 6}),
          {2, 64}, builder, i4_type, subgraph_tensors, get_buffer),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("quantized")));
  EXPECT_THAT(GetBlockwiseQuantizedType(
                  MakeBlockwiseTensor(
                      {.shape = {2, 64}, .block_size = 64, .scales_idx = 7}),
                  {2, 64}, builder, i4_type, subgraph_tensors, get_buffer),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("unsupported type")));
  EXPECT_THAT(GetBlockwiseQuantizedType(
                  MakeBlockwiseTensor(
                      {.shape = {2, 64}, .block_size = 64, .scales_idx = 8}),
                  {2, 64}, builder, i4_type, subgraph_tensors, get_buffer),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("scales tensor cannot be quantized")));
  EXPECT_THAT(GetBlockwiseQuantizedType(
                  MakeBlockwiseTensor(
                      {.shape = {2, 64}, .block_size = 64, .scales_idx = 9}),
                  {2, 64}, builder, i4_type, subgraph_tensors, get_buffer),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("does not match expected size")));
  EXPECT_THAT(
      GetBlockwiseQuantizedType(
          MakeBlockwiseTensor(
              {.shape = {2, 64}, .block_size = 64, .scales_idx = 10}),
          {2, 64}, builder, i4_type, subgraph_tensors, get_buffer),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("quantized")));
  EXPECT_THAT(
      GetBlockwiseQuantizedType(
          MakeBlockwiseTensor(
              {.shape = {2, 64}, .block_size = 64, .scales_idx = 11}),
          {2, 64}, builder, i4_type, subgraph_tensors, get_buffer),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("quantized")));

  // Explicit V2 with MLIR kDynamic skips extent verification on the dynamic
  // axis without wrapping raw -1 to UINT64_MAX.
  absl::StatusOr<mlir::Type> dynamic_v2 = GetBlockwiseQuantizedType(
      MakeBlockwiseTensor({.shape = {2, -1}, .block_shape = {1, 64}}),
      {2, mlir::ShapedType::kDynamic}, builder, i4_type, subgraph_tensors,
      get_buffer);
  ASSERT_THAT(dynamic_v2, IsOk());
  auto bw_type = mlir::dyn_cast<BlockwiseQuantType>(*dynamic_v2);
  ASSERT_NE(bw_type, nullptr);
  EXPECT_THAT(bw_type.getBlockShape(), ElementsAre(1, 64));

  // Non-null empty QuantizationParametersT (empty scale, empty zero_point,
  // QuantizationDetails_NONE) is treated as unquantized.
  absl::StatusOr<mlir::Type> empty_quant_result = GetBlockwiseQuantizedType(
      MakeBlockwiseTensor(
          {.shape = {2, -1}, .block_shape = {1, 64}, .scales_idx = 12}),
      {2, mlir::ShapedType::kDynamic}, builder, i4_type, subgraph_tensors,
      get_buffer);
  ASSERT_THAT(empty_quant_result, IsOkAndHolds(*dynamic_v2));
  auto empty_quant_bw_type =
      mlir::dyn_cast<BlockwiseQuantType>(*empty_quant_result);
  ASSERT_NE(empty_quant_bw_type, nullptr);
  EXPECT_EQ(empty_quant_bw_type.getStorageType(), i4_type);
  EXPECT_EQ(empty_quant_bw_type.getExpressedType(), builder.getF32Type());
  EXPECT_THAT(empty_quant_bw_type.getBlockShape(), ElementsAre(1, 64));
  EXPECT_THAT(empty_quant_bw_type.getScales().getShapedType().getShape(),
              ElementsAre(2, 1));
  auto scale_values = empty_quant_bw_type.getScales().getValues<float>();
  EXPECT_THAT(std::vector<float>(scale_values.begin(), scale_values.end()),
              ElementsAre(0.5f, 1.0f));
  EXPECT_EQ(empty_quant_bw_type.getZeroPoints(), nullptr);
}

TEST(ConstTensorUtilsBlockwiseTest,
     GetBlockwiseQuantizedTypeReshapesFlattened1DParams) {
  MLIRContext context;
  context.loadDialect<TensorFlowLiteDialect>();
  Builder builder(&context);

  const std::vector<uint8_t> scale_bytes =
      EncodeFloat32({0.25f, 0.5f, 1.0f, 1.5f});
  const std::vector<uint8_t> broadcast_zp_bytes = EncodeInt32({2});
  const std::vector<uint8_t> mismatched_zp_bytes = EncodeInt32({0, 0, 0});
  const std::vector<uint8_t> full_grid_zp_bytes = EncodeInt32({1, -2, 3, -4});
  auto get_buffer =
      [&](int32_t idx) -> absl::StatusOr<llvm::ArrayRef<uint8_t>> {
    if (idx == 0) return scale_bytes;
    if (idx == 1) return broadcast_zp_bytes;
    if (idx == 2) return mismatched_zp_bytes;
    return full_grid_zp_bytes;
  };

  std::vector<std::unique_ptr<tflite::TensorT>> subgraph_tensors;
  subgraph_tensors.push_back(MakeParamTensor(tflite::TensorType_FLOAT32, {4}));
  subgraph_tensors.push_back(MakeParamTensor(tflite::TensorType_INT32, {1}));
  subgraph_tensors.push_back(MakeParamTensor(tflite::TensorType_INT32, {3}));
  subgraph_tensors.push_back(MakeParamTensor(tflite::TensorType_INT32, {4}));
  const mlir::Type i4_type = builder.getIntegerType(4);

  absl::StatusOr<mlir::Type> broadcast_result = GetBlockwiseQuantizedType(
      MakeBlockwiseTensor({.shape = {2, 128},
                           .block_size = 64,
                           .scales_idx = 0,
                           .zero_points_idx = 1}),
      {2, 128}, builder, i4_type, subgraph_tensors, get_buffer);
  ASSERT_THAT(broadcast_result, IsOk());
  auto bw_type = mlir::dyn_cast<BlockwiseQuantType>(*broadcast_result);
  ASSERT_NE(bw_type, nullptr);
  EXPECT_THAT(bw_type.getBlockShape(), ElementsAre(1, 64));
  EXPECT_THAT(bw_type.getScales().getShapedType().getShape(),
              ElementsAre(2, 2));
  ASSERT_NE(bw_type.getZeroPoints(), nullptr);
  EXPECT_THAT(bw_type.getZeroPoints().getShapedType().getShape(),
              ElementsAre(1, 1));
  auto zp_values = bw_type.getZeroPoints().getValues<int32_t>();
  EXPECT_THAT(std::vector<int32_t>(zp_values.begin(), zp_values.end()),
              ElementsAre(2));

  absl::StatusOr<mlir::Type> full_grid_result = GetBlockwiseQuantizedType(
      MakeBlockwiseTensor({.shape = {2, 128},
                           .block_size = 64,
                           .scales_idx = 0,
                           .zero_points_idx = 3}),
      {2, 128}, builder, i4_type, subgraph_tensors, get_buffer);
  ASSERT_THAT(full_grid_result, IsOk());
  auto full_grid_bw_type =
      mlir::dyn_cast<BlockwiseQuantType>(*full_grid_result);
  ASSERT_NE(full_grid_bw_type, nullptr);
  EXPECT_THAT(full_grid_bw_type.getBlockShape(), ElementsAre(1, 64));
  EXPECT_THAT(full_grid_bw_type.getScales().getShapedType().getShape(),
              ElementsAre(2, 2));
  ASSERT_NE(full_grid_bw_type.getZeroPoints(), nullptr);
  EXPECT_THAT(full_grid_bw_type.getZeroPoints().getShapedType().getShape(),
              ElementsAre(2, 2));
  auto full_grid_zp_values =
      full_grid_bw_type.getZeroPoints().getValues<int32_t>();
  EXPECT_THAT(std::vector<int32_t>(full_grid_zp_values.begin(),
                                   full_grid_zp_values.end()),
              ElementsAre(1, -2, 3, -4));

  EXPECT_THAT(GetBlockwiseQuantizedType(
                  MakeBlockwiseTensor({.shape = {2, 128},
                                       .block_size = 64,
                                       .scales_idx = 0,
                                       .zero_points_idx = 2}),
                  {2, 128}, builder, i4_type, subgraph_tensors, get_buffer),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Invalid blockwise quantization parameters")));
}

}  // namespace
}  // namespace TFL
}  // namespace mlir
