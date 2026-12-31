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

// Tests DEQUANTIZE on constant tensors quantized with N-D blockwise
// quantization (`BlockwiseQuantization.block_shape`). The models run with the
// delegates the tests are run with (see `KernelTestDelegateProviders`).

#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "Eigen/Core"  // from @eigen_archive
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/kernels/test_util.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace tflite {
namespace {

using ::testing::ElementsAreArray;

// Returns the raw bytes of `values`.
template <typename T>
std::vector<uint8_t> Bytes(const std::vector<T>& values) {
  std::vector<uint8_t> bytes(values.size() * sizeof(T));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

std::vector<uint8_t> F16Bytes(const std::vector<float>& values) {
  std::vector<uint16_t> halves;
  for (float value : values) {
    halves.push_back(Eigen::numext::bit_cast<uint16_t>(Eigen::half(value)));
  }
  return Bytes(halves);
}

// Packs signed 4-bit values two per byte, low nibble first.
std::vector<uint8_t> PackInt4(const std::vector<int8_t>& values) {
  std::vector<uint8_t> packed((values.size() + 1) / 2, 0);
  for (size_t i = 0; i < values.size(); ++i) {
    const uint8_t nibble = static_cast<uint8_t>(values[i]) & 0x0F;
    packed[i / 2] |= (i % 2 == 0) ? nibble : static_cast<uint8_t>(nibble << 4);
  }
  return packed;
}

// N-D blockwise quantization with `block_shape` and `scales` of `scale_type`
// and shape `scale_shape`, and zero points of 0.
BlockShapeQuantization BlockShape(std::vector<int> block_shape,
                                  std::vector<int> scale_shape,
                                  std::vector<uint8_t> scale_data,
                                  TensorType scale_type = TensorType_FLOAT32) {
  BlockShapeQuantization quantization;
  quantization.block_shape = std::move(block_shape);
  quantization.scale_type = scale_type;
  quantization.scale_shape = std::move(scale_shape);
  quantization.scale_data = std::move(scale_data);
  return quantization;
}

// Adds zero points of `type` and `shape` to `quantization`.
BlockShapeQuantization WithZeroPoints(BlockShapeQuantization quantization,
                                      std::vector<int> shape,
                                      std::vector<uint8_t> data,
                                      TensorType type = TensorType_INT32) {
  quantization.zero_point_type = type;
  quantization.zero_point_shape = std::move(shape);
  quantization.zero_point_data = std::move(data);
  return quantization;
}

// DEQUANTIZE of a constant blockwise quantized input.
class BlockwiseDequantizeOpModel : public SingleOpModel {
 public:
  BlockwiseDequantizeOpModel(TensorType type, const std::vector<int>& shape,
                             const std::vector<uint8_t>& data,
                             const BlockShapeQuantization& quantization) {
    AddConstBlockwiseInput(type, shape, data, quantization);
    output_ = AddOutput({TensorType_FLOAT32, shape});
    SetBuiltinOp(BuiltinOperator_DEQUANTIZE, BuiltinOptions_DequantizeOptions,
                 CreateDequantizeOptions(builder_).Union());
    // Allocated in `AllocateAndInvoke()` so that invalid parameters can be
    // tested.
    BuildInterpreter(/*input_shapes=*/{}, /*num_threads=*/-1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false, /*allocate_and_delegate=*/false);
  }

  TfLiteStatus AllocateAndInvoke() {
    TF_LITE_ENSURE_STATUS(ApplyDelegate());
    TF_LITE_ENSURE_STATUS(AllocateTensors());
    return Invoke();
  }

  std::vector<float> GetOutput() { return ExtractVector<float>(output_); }

 private:
  int output_;
};

// FULLY_CONNECTED(input, DEQUANTIZE(weights)) with float `input` of shape
// [1, k] and constant int8 `weights` of shape [n, k] holding `weights_data`.
class BlockwiseDequantizeFullyConnectedOpModel : public MultiOpModel {
 public:
  BlockwiseDequantizeFullyConnectedOpModel(
      int n, int k, const std::vector<int8_t>& weights_data,
      const BlockShapeQuantization& quantization) {
    input_ = AddInput({TensorType_FLOAT32, {1, k}});
    const int weights = AddConstBlockwiseInput(
        TensorType_INT8, {n, k}, Bytes(weights_data), quantization);
    const int dequantized_weights =
        AddInnerTensor<float>({TensorType_FLOAT32, {n, k}});
    output_ = AddOutput({TensorType_FLOAT32, {1, n}});
    AddBuiltinOp(BuiltinOperator_DEQUANTIZE, BuiltinOptions_DequantizeOptions,
                 CreateDequantizeOptions(builder_).Union(), {weights},
                 {dequantized_weights});
    AddBuiltinOp(
        BuiltinOperator_FULLY_CONNECTED, BuiltinOptions_FullyConnectedOptions,
        CreateFullyConnectedOptions(builder_).Union(),
        {input_, dequantized_weights, kTfLiteOptionalTensor}, {output_});
    // Delegated and allocated in `Allocate()`, so that failures to apply a
    // delegate are reported.
    BuildInterpreter({GetShape(input_)}, /*num_threads=*/-1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false, /*allocate_and_delegate=*/false);
  }

  TfLiteStatus Allocate() {
    TF_LITE_ENSURE_STATUS(ApplyDelegate());
    return AllocateTensors();
  }

  void SetInput(const std::vector<float>& values) {
    PopulateTensor(input_, values);
  }

  std::vector<float> GetOutput() { return ExtractVector<float>(output_); }

 private:
  int input_;
  int output_;
};

TEST(BlockwiseDequantizeTest, GroupedChannels) {
  // Two adjacent rows share a scale: block_shape = [2, 4] on a [4, 4] tensor.
  BlockwiseDequantizeOpModel m(
      TensorType_INT8, {4, 4},
      Bytes<int8_t>({1, 2, 3, 4, 5, 6, 7, 8, -1, -2, -3, -4, -5, -6, -7, -8}),
      BlockShape(/*block_shape=*/{2, 4}, /*scale_shape=*/{2, 1},
                 Bytes<float>({0.5f, 0.25f})));
  ASSERT_EQ(m.AllocateAndInvoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, -0.25, -0.5,
                                  -0.75, -1, -1.25, -1.5, -1.75, -2})));
}

TEST(BlockwiseDequantizeTest, PerChannelAndBlockedWithBroadcastZeroPoint) {
  // One scale per row and per block of 2 columns, and a zero point that is
  // shared by all rows (extent 1 on axis 0).
  BlockwiseDequantizeOpModel m(
      TensorType_INT8, {2, 4}, Bytes<int8_t>({1, 2, 3, 4, -1, -2, -3, -4}),
      WithZeroPoints(BlockShape(/*block_shape=*/{1, 2}, /*scale_shape=*/{2, 2},
                                Bytes<float>({1, 2, 3, 4})),
                     /*shape=*/{1, 2}, Bytes<int32_t>({1, -1})));
  ASSERT_EQ(m.AllocateAndInvoke(), kTfLiteOk);
  // Row 0: (1-1)*1, (2-1)*1, (3+1)*2, (4+1)*2.
  // Row 1: (-1-1)*3, (-2-1)*3, (-3+1)*4, (-4+1)*4.
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear({0, 1, 8, 10, -6, -9, -8, -12})));
}

TEST(BlockwiseDequantizeTest, Int4) {
  BlockwiseDequantizeOpModel m(
      TensorType_INT4, {2, 4}, PackInt4({1, 2, 3, 4, -1, -2, -3, -4}),
      WithZeroPoints(BlockShape(/*block_shape=*/{1, 2}, /*scale_shape=*/{2, 2},
                                Bytes<float>({1, 2, 3, 4})),
                     /*shape=*/{1, 2}, Bytes<int32_t>({1, -1})));
  ASSERT_EQ(m.AllocateAndInvoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear({0, 1, 8, 10, -6, -9, -8, -12})));
}

TEST(BlockwiseDequantizeTest, PartialBlocks) {
  // 5 columns in blocks of 2: the last block only has one column.
  BlockwiseDequantizeOpModel m(
      TensorType_INT8, {1, 5}, Bytes<int8_t>({1, 1, 1, 1, 1}),
      BlockShape(/*block_shape=*/{1, 2},
                 /*scale_shape=*/{1, 3}, Bytes<float>({1, 2, 3})));
  ASSERT_EQ(m.AllocateAndInvoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear({1, 1, 2, 2, 3})));
}

TEST(BlockwiseDequantizeTest, Rank3) {
  // [2, 2, 4] with one scale per (expert, block of 2 columns), shared across
  // the middle axis.
  BlockwiseDequantizeOpModel m(
      TensorType_INT8, {2, 2, 4},
      Bytes<int8_t>({1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2}),
      BlockShape(/*block_shape=*/{1, 2, 2}, /*scale_shape=*/{2, 1, 2},
                 Bytes<float>({1, 10, 100, 1000})));
  ASSERT_EQ(m.AllocateAndInvoke(), kTfLiteOk);
  EXPECT_THAT(
      m.GetOutput(),
      ElementsAreArray(ArrayFloatNear({1, 1, 10, 10, 2, 2, 20, 20, 100, 100,
                                       1000, 1000, 200, 200, 2000, 2000})));
}

TEST(BlockwiseDequantizeTest, F16ScalesAndFloatZeroPoint) {
  // A grid centered between the integers: w = (q + 0.5) * scale.
  BlockwiseDequantizeOpModel m(
      TensorType_INT8, {2, 2}, Bytes<int8_t>({-2, 1, -1, 0}),
      WithZeroPoints(BlockShape(/*block_shape=*/{1, 2},
                                /*scale_shape=*/{2, 1}, F16Bytes({1.0f, 2.0f}),
                                TensorType_FLOAT16),
                     /*shape=*/{1, 1}, Bytes<float>({-0.5f}),
                     TensorType_FLOAT32));
  ASSERT_EQ(m.AllocateAndInvoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear({-1.5, 1.5, -1, 1})));
}

TEST(BlockwiseDequantizeTest, FeedsFullyConnected) {
  // Each row of the [2, 4] weights has 2 blocks of 2 elements.
  BlockwiseDequantizeFullyConnectedOpModel m(
      /*n=*/2, /*k=*/4, {1, 2, 3, 4, -1, -2, -3, -4},
      BlockShape(/*block_shape=*/{1, 2}, /*scale_shape=*/{2, 2},
                 Bytes<float>({1, 2, 3, 4})));
  ASSERT_EQ(m.Allocate(), kTfLiteOk);
  m.SetInput({1, 1, 1, 1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  // Dequantized weights: [[1, 2, 6, 8], [-3, -6, -12, -16]].
  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear({17, -37})));
}

TEST(BlockwiseDequantizeTest, RejectsScalesNotShapedLikeTheBlockGrid) {
  // 2 blocks per row, but 3 scales per row.
  BlockwiseDequantizeOpModel m(
      TensorType_INT8, {2, 4}, Bytes<int8_t>({1, 2, 3, 4, 5, 6, 7, 8}),
      BlockShape(/*block_shape=*/{1, 2}, /*scale_shape=*/{2, 3},
                 Bytes<float>({1, 2, 3, 4, 5, 6})));
  // The builtin kernel rejects the parameters. No delegate is applied: a
  // delegate may fail to apply to such a model.
  EXPECT_NE(m.AllocateTensors(), kTfLiteOk);
}

}  // namespace
}  // namespace tflite
