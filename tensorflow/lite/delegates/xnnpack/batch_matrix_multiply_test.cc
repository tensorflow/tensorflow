/* Copyright 2023 The TensorFlow Authors. All Rights Reserved.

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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/base.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/string.h"  // from @flatbuffers
#include "tensorflow/compiler/mlir/lite/schema/schema_conversion_utils.h"
#include "tensorflow/lite/c/c_api_types.h"
#include "tensorflow/lite/core/interpreter_builder.h"
#include "tensorflow/lite/core/kernels/register.h"
#include "tensorflow/lite/delegates/xnnpack/batch_matrix_multiply_tester.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

namespace tflite {
namespace xnnpack {

class BatchMatrixMultiplyTest : public testing::Test {
 public:
  // std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
  auto get_delegate(int num_threads = 1) {
    TfLiteXNNPackDelegateOptions delegate_options =
        TfLiteXNNPackDelegateOptionsDefault();
    delegate_options.flags |=
        TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_LATEST_OPERATORS;
    delegate_options.num_threads = num_threads;
    return std::unique_ptr<TfLiteDelegate,
                           decltype(&TfLiteXNNPackDelegateDelete)>(
        TfLiteXNNPackDelegateCreate(&delegate_options),
        TfLiteXNNPackDelegateDelete);
  }

  int32_t shape_rng() {
    return std::uniform_int_distribution<int32_t>(2, 5)(rng_);
  }
  int32_t channels_rng() {
    return std::uniform_int_distribution<int32_t>(2, 9)(rng_);
  }

 private:
  std::random_device random_device_;
  std::mt19937 rng_ = std::mt19937(random_device_());
};

TEST_F(BatchMatrixMultiplyTest, 3D) {
  const auto batch = shape_rng();
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate();

  BatchMatrixMultiplyTester()
      .InputADims({batch, height, input_channels})
      .InputBDims({batch, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, DynamicallyQuantizedPerChannelWeights2D) {
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate();

  BatchMatrixMultiplyTester()
      .InputADims({height, input_channels})
      .InputBDims({input_channels, output_channels})
      .InputBQuant(BatchMatrixMultiplyTester::kChannel)
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest,
       DynamicallyQuantizedPerChannelWeights2DTransposeB) {
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate();

  BatchMatrixMultiplyTester()
      .InputADims({height, input_channels})
      .InputBDims({output_channels, input_channels})
      .InputBQuant(BatchMatrixMultiplyTester::kChannel)
      .TransposeB(true)
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, DynamicallyQuantizedPerTensorWeights3D) {
  const auto batch = shape_rng();
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate();

  BatchMatrixMultiplyTester()
      .InputADims({batch, height, input_channels})
      .InputBDims({batch, input_channels, output_channels})
      .InputBQuant(BatchMatrixMultiplyTester::kTensor)
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest,
       DynamicallyQuantizedPerTensorWeights3DTransposeB) {
  const auto batch = shape_rng();
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate();

  BatchMatrixMultiplyTester()
      .InputADims({batch, height, input_channels})
      .InputBDims({batch, output_channels, input_channels})
      .InputBQuant(BatchMatrixMultiplyTester::kTensor)
      .TransposeB(true)
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, DynamicallyQuantizedPerChannelWeights3D) {
  const auto batch = shape_rng();
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate();

  BatchMatrixMultiplyTester()
      .InputADims({batch, height, input_channels})
      .InputBDims({batch, input_channels, output_channels})
      .InputBQuant(BatchMatrixMultiplyTester::kChannel)
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest,
       DynamicallyQuantizedPerChannelWeights3DTransposeB) {
  const auto batch = shape_rng();
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate();

  BatchMatrixMultiplyTester()
      .InputADims({batch, height, input_channels})
      .InputBDims({batch, output_channels, input_channels})
      .InputBQuant(BatchMatrixMultiplyTester::kChannel)
      .TransposeB(true)
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, BroadcastOne3D) {
  const auto batch = shape_rng();
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate();

  BatchMatrixMultiplyTester()
      .InputADims({batch, height, input_channels})
      .InputBDims({1, input_channels, output_channels})
      .Test(xnnpack_delegate.get());

  BatchMatrixMultiplyTester()
      .InputADims({1, height, input_channels})
      .InputBDims({batch, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, BroadcastImplicit3D) {
  const auto batch = shape_rng();
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate();

  BatchMatrixMultiplyTester()
      .InputADims({batch, height, input_channels})
      .InputBDims({input_channels, output_channels})
      .Test(xnnpack_delegate.get());

  BatchMatrixMultiplyTester()
      .InputADims({height, input_channels})
      .InputBDims({batch, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, 4D) {
  const auto outer_batch = shape_rng();
  const auto inner_batch = shape_rng();
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate();

  BatchMatrixMultiplyTester()
      .InputADims({outer_batch, inner_batch, height, input_channels})
      .InputBDims({outer_batch, inner_batch, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, BroadcastOne4D) {
  const auto outer_batch = shape_rng();
  const auto inner_batch = shape_rng();
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate();

  BatchMatrixMultiplyTester()
      .InputADims({1, inner_batch, height, input_channels})
      .InputBDims({outer_batch, inner_batch, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
  BatchMatrixMultiplyTester()
      .InputADims({outer_batch, inner_batch, height, input_channels})
      .InputBDims({1, inner_batch, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
  BatchMatrixMultiplyTester()
      .InputADims({outer_batch, 1, height, input_channels})
      .InputBDims({outer_batch, inner_batch, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
  BatchMatrixMultiplyTester()
      .InputADims({outer_batch, inner_batch, height, input_channels})
      .InputBDims({outer_batch, 1, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
  BatchMatrixMultiplyTester()
      .InputADims({1, 1, height, input_channels})
      .InputBDims({outer_batch, inner_batch, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
  BatchMatrixMultiplyTester()
      .InputADims({outer_batch, inner_batch, height, input_channels})
      .InputBDims({1, 1, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, BroadcastImplicit4D) {
  const auto outer_batch = shape_rng();
  const auto inner_batch = shape_rng();
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate();

  BatchMatrixMultiplyTester()
      .InputADims({inner_batch, height, input_channels})
      .InputBDims({outer_batch, inner_batch, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
  BatchMatrixMultiplyTester()
      .InputADims({outer_batch, inner_batch, height, input_channels})
      .InputBDims({inner_batch, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
  BatchMatrixMultiplyTester()
      .InputADims({height, input_channels})
      .InputBDims({outer_batch, inner_batch, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
  BatchMatrixMultiplyTester()
      .InputADims({outer_batch, inner_batch, height, input_channels})
      .InputBDims({input_channels, output_channels})
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, 4D_TransposeB) {
  const auto outer_batch = shape_rng();
  const auto inner_batch = shape_rng();
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate();

  BatchMatrixMultiplyTester()
      .InputADims({outer_batch, inner_batch, height, input_channels})
      .InputBDims({outer_batch, inner_batch, output_channels, input_channels})
      .TransposeB(true)
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, MultiThreading) {
  const auto batch = shape_rng();
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();
  auto xnnpack_delegate = get_delegate(/*num_threads=*/2);

  BatchMatrixMultiplyTester()
      .InputADims({batch, height, input_channels})
      .InputBDims({batch, input_channels, output_channels})
      .Test(xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, WeightsCache) {
  TfLiteXNNPackDelegateOptions delegate_options =
      TfLiteXNNPackDelegateOptionsDefault();
  std::unique_ptr<TfLiteXNNPackDelegateWeightsCache,
                  decltype(&TfLiteXNNPackDelegateWeightsCacheDelete)>
      weights_cache(TfLiteXNNPackDelegateWeightsCacheCreate(),
                    TfLiteXNNPackDelegateWeightsCacheDelete);
  delegate_options.weights_cache = weights_cache.get();
  delegate_options.flags |=
      TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_LATEST_OPERATORS;
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(&delegate_options),
                       TfLiteXNNPackDelegateDelete);

  const auto batch = shape_rng();
  const auto height = shape_rng();
  const auto input_channels = channels_rng();
  const auto output_channels = channels_rng();

  BatchMatrixMultiplyTester()
      .InputADims({batch, height, input_channels})
      .InputBDims({batch, input_channels, output_channels})
      .WeightsCache(weights_cache.get())
      .Test(xnnpack_delegate.get());
}

// Builds a TFLite FlatBuffer model containing two BatchMatMul ops that share a
// single quantized INT8 weight tensor (input_b). This exercises the scale-
// expansion deduplication logic in the XNNPACK delegate.
std::vector<char> CreateSharedWeightsModel(
    const std::vector<int32_t>& input_a_shape,
    const std::vector<int32_t>& input_b_shape,
    const std::vector<int32_t>& output_shape,
    const std::vector<int8_t>& quantized_weights,
    const std::vector<float>& scales, const std::vector<int64_t>& zero_points,
    int quantized_dimension) {
  flatbuffers::FlatBufferBuilder builder;

  std::vector<flatbuffers::Offset<OperatorCode>> operator_codes{
      {CreateOperatorCode(builder, BuiltinOperator_BATCH_MATMUL)}};

  std::vector<flatbuffers::Offset<Buffer>> buffers{
      {CreateBuffer(builder, builder.CreateVector({})),
       CreateBuffer(builder, builder.CreateVector({})),
       CreateBuffer(builder, builder.CreateVector(
                                 reinterpret_cast<const uint8_t*>(
                                     quantized_weights.data()),
                                 sizeof(int8_t) * quantized_weights.size()))}};

  std::vector<flatbuffers::Offset<Tensor>> tensors;

  // Tensor 0: Input A1 (FLOAT32)
  tensors.emplace_back(CreateTensor(
      builder,
      builder.CreateVector<int32_t>(input_a_shape.data(), input_a_shape.size()),
      TensorType_FLOAT32, /*buffer=*/0));

  // Tensor 1: Input A2 (FLOAT32)
  tensors.emplace_back(CreateTensor(
      builder,
      builder.CreateVector<int32_t>(input_a_shape.data(), input_a_shape.size()),
      TensorType_FLOAT32, /*buffer=*/0));

  // Tensor 2: Shared Input B (INT8, Quantized, Buffer 2)
  flatbuffers::Offset<tflite::QuantizationParameters>
      filter_quantization_params = CreateQuantizationParameters(
          builder, /*min=*/0, /*max=*/0, builder.CreateVector<float>(scales),
          builder.CreateVector<int64_t>(zero_points),
          /*details_type=*/QuantizationDetails_NONE,
          /*details=*/0, quantized_dimension);

  tensors.emplace_back(CreateTensor(
      builder,
      builder.CreateVector<int32_t>(input_b_shape.data(), input_b_shape.size()),
      /*type=*/TensorType_INT8,
      /*buffer=*/2,
      /*name=*/0, filter_quantization_params));

  // Tensor 3: Output 1 (FLOAT32)
  tensors.emplace_back(CreateTensor(
      builder,
      builder.CreateVector<int32_t>(output_shape.data(), output_shape.size()),
      TensorType_FLOAT32, /*buffer=*/0));

  // Tensor 4: Output 2 (FLOAT32)
  tensors.emplace_back(CreateTensor(
      builder,
      builder.CreateVector<int32_t>(output_shape.data(), output_shape.size()),
      TensorType_FLOAT32, /*buffer=*/0));

  std::vector<flatbuffers::Offset<Operator>> operators;

  // Op 0: BMM (input_a1, input_b) -> output1
  std::vector<int32_t> op0_inputs{{0, 2}};
  std::array<int32_t, 1> op0_outputs{{3}};
  flatbuffers::Offset<BatchMatMulOptions> batch_matmul_options0 =
      CreateBatchMatMulOptions(builder, /*adj_x=*/false, /*adj_y=*/false);
  operators.emplace_back(CreateOperator(
      builder, /*opcode_index=*/0,
      builder.CreateVector<int32_t>(op0_inputs.data(), op0_inputs.size()),
      builder.CreateVector<int32_t>(op0_outputs.data(), op0_outputs.size()),
      BuiltinOptions_BatchMatMulOptions, batch_matmul_options0.Union()));

  // Op 1: BMM (input_a2, input_b) -> output2
  std::vector<int32_t> op1_inputs{{1, 2}};
  std::array<int32_t, 1> op1_outputs{{4}};
  flatbuffers::Offset<BatchMatMulOptions> batch_matmul_options1 =
      CreateBatchMatMulOptions(builder, /*adj_x=*/false, /*adj_y=*/false);
  operators.emplace_back(CreateOperator(
      builder, /*opcode_index=*/0,
      builder.CreateVector<int32_t>(op1_inputs.data(), op1_inputs.size()),
      builder.CreateVector<int32_t>(op1_outputs.data(), op1_outputs.size()),
      BuiltinOptions_BatchMatMulOptions, batch_matmul_options1.Union()));

  std::array<int32_t, 2> subgraph_inputs{{0, 1}};
  std::array<int32_t, 2> subgraph_outputs{{3, 4}};
  flatbuffers::Offset<SubGraph> subgraph = CreateSubGraph(
      builder, builder.CreateVector(tensors.data(), tensors.size()),
      builder.CreateVector<int32_t>(subgraph_inputs.data(),
                                    subgraph_inputs.size()),
      builder.CreateVector<int32_t>(subgraph_outputs.data(),
                                    subgraph_outputs.size()),
      builder.CreateVector(operators.data(), operators.size()));

  flatbuffers::Offset<flatbuffers::String> description =
      builder.CreateString("Shared Batch Matrix Multiply model");

  flatbuffers::Offset<Model> model_buffer = CreateModel(
      builder, TFLITE_SCHEMA_VERSION,
      builder.CreateVector(operator_codes.data(), operator_codes.size()),
      builder.CreateVector(&subgraph, 1), description,
      builder.CreateVector(buffers.data(), buffers.size()));

  builder.Finish(model_buffer);

  return std::vector<char>(builder.GetBufferPointer(),
                           builder.GetBufferPointer() + builder.GetSize());
}

// Regression test for memory safety (ASAN/UAF) when multiple BatchMatMul ops
// share a single dynamically quantized weight tensor across delegate
// invocations.
TEST_F(BatchMatrixMultiplyTest, SharedDynamicallyQuantizedWeights) {
  const std::vector<int32_t> input_a_shape = {2, 3};
  const std::vector<int32_t> input_b_shape = {3, 4};
  const std::vector<int32_t> output_shape = {2, 4};

  const int32_t input_a_size = 2 * 3;
  const size_t output_size = 2 * 4;

  std::vector<float> scales = {0.1f};
  std::vector<int64_t> zero_points = {0};
  int quantized_dimension = 0;

  std::vector<int8_t> quantized_weights = {1,  2,  3, 4, -1, -2,
                                           -3, -4, 0, 1, -1, 2};

  std::vector<char> buffer = CreateSharedWeightsModel(
      input_a_shape, input_b_shape, output_shape, quantized_weights, scales,
      zero_points, quantized_dimension);

  const Model* model = GetModel(buffer.data());

  std::unique_ptr<Interpreter> delegate_interpreter;
  ASSERT_EQ(
      InterpreterBuilder(
          model,
          ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates())(
          &delegate_interpreter),
      kTfLiteOk);
  std::unique_ptr<Interpreter> default_interpreter;
  ASSERT_EQ(
      InterpreterBuilder(
          model,
          ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates())(
          &default_interpreter),
      kTfLiteOk);

  ASSERT_TRUE(delegate_interpreter);
  ASSERT_TRUE(default_interpreter);

  ASSERT_EQ(delegate_interpreter->inputs().size(), 2);
  ASSERT_EQ(default_interpreter->inputs().size(), 2);

  ASSERT_EQ(delegate_interpreter->outputs().size(), 2);
  ASSERT_EQ(default_interpreter->outputs().size(), 2);

  ASSERT_EQ(delegate_interpreter->AllocateTensors(), kTfLiteOk);
  ASSERT_EQ(default_interpreter->AllocateTensors(), kTfLiteOk);

  auto xnnpack_delegate = get_delegate();
  ASSERT_EQ(
      delegate_interpreter->ModifyGraphWithDelegate(xnnpack_delegate.get()),
      kTfLiteOk);

  auto rng = std::mt19937(0);
  auto input_rng_f32 = std::bind(
      std::uniform_real_distribution<float>(-1.0f, 1.0f), std::ref(rng));

  float* default_input1_data =
      default_interpreter->typed_input_tensor<float>(0);
  std::generate_n(default_input1_data, input_a_size, std::ref(input_rng_f32));
  float* delegate_input1_data =
      delegate_interpreter->typed_input_tensor<float>(0);
  std::copy_n(default_input1_data, input_a_size, delegate_input1_data);

  float* default_input2_data =
      default_interpreter->typed_input_tensor<float>(1);
  std::generate_n(default_input2_data, input_a_size, std::ref(input_rng_f32));
  float* delegate_input2_data =
      delegate_interpreter->typed_input_tensor<float>(1);
  std::copy_n(default_input2_data, input_a_size, delegate_input2_data);

  ASSERT_EQ(default_interpreter->Invoke(), kTfLiteOk);
  ASSERT_EQ(delegate_interpreter->Invoke(), kTfLiteOk);

  float* default_output1_data =
      default_interpreter->typed_output_tensor<float>(0);
  float* delegate_output1_data =
      delegate_interpreter->typed_output_tensor<float>(0);
  float* default_output2_data =
      default_interpreter->typed_output_tensor<float>(1);
  float* delegate_output2_data =
      delegate_interpreter->typed_output_tensor<float>(1);

  // Error tolerance derived from k * (scale_a * scale_b) where reduction dim
  // k=3 and maximum quantization scale step is 0.5f / 127.
  const float max_abs_error = 3 * 0.5f / 127;
  for (size_t i = 0; i < output_size; i++) {
    EXPECT_NEAR(default_output1_data[i], delegate_output1_data[i],
                max_abs_error);
    EXPECT_NEAR(default_output2_data[i], delegate_output2_data[i],
                max_abs_error);
  }
}

TEST_F(BatchMatrixMultiplyTest, SharedPerChannelDynamicallyQuantizedWeights) {
  const std::vector<int32_t> input_a_shape = {2, 3};
  const std::vector<int32_t> input_b_shape = {3, 4};
  const std::vector<int32_t> output_shape = {2, 4};

  const int32_t input_a_size = 2 * 3;
  const size_t output_size = 2 * 4;

  std::vector<float> scales = {0.1f, 0.2f, 0.3f, 0.4f};
  std::vector<int64_t> zero_points = {0, 0, 0, 0};
  int quantized_dimension = 1;

  std::vector<int8_t> quantized_weights = {1,  2,  3, 4, -1, -2,
                                           -3, -4, 0, 1, -1, 2};

  std::vector<char> buffer = CreateSharedWeightsModel(
      input_a_shape, input_b_shape, output_shape, quantized_weights, scales,
      zero_points, quantized_dimension);

  const Model* model = GetModel(buffer.data());

  std::unique_ptr<Interpreter> delegate_interpreter;
  ASSERT_EQ(
      InterpreterBuilder(
          model,
          ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates())(
          &delegate_interpreter),
      kTfLiteOk);
  std::unique_ptr<Interpreter> default_interpreter;
  ASSERT_EQ(
      InterpreterBuilder(
          model,
          ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates())(
          &default_interpreter),
      kTfLiteOk);

  ASSERT_TRUE(delegate_interpreter);
  ASSERT_TRUE(default_interpreter);

  ASSERT_EQ(delegate_interpreter->inputs().size(), 2);
  ASSERT_EQ(default_interpreter->inputs().size(), 2);

  ASSERT_EQ(delegate_interpreter->outputs().size(), 2);
  ASSERT_EQ(default_interpreter->outputs().size(), 2);

  ASSERT_EQ(delegate_interpreter->AllocateTensors(), kTfLiteOk);
  ASSERT_EQ(default_interpreter->AllocateTensors(), kTfLiteOk);

  auto xnnpack_delegate = get_delegate();
  ASSERT_EQ(
      delegate_interpreter->ModifyGraphWithDelegate(xnnpack_delegate.get()),
      kTfLiteOk);

  auto rng = std::mt19937(0);
  auto input_rng_f32 = std::bind(
      std::uniform_real_distribution<float>(-1.0f, 1.0f), std::ref(rng));

  float* default_input1_data =
      default_interpreter->typed_input_tensor<float>(0);
  std::generate_n(default_input1_data, input_a_size, std::ref(input_rng_f32));
  float* delegate_input1_data =
      delegate_interpreter->typed_input_tensor<float>(0);
  std::copy_n(default_input1_data, input_a_size, delegate_input1_data);

  float* default_input2_data =
      default_interpreter->typed_input_tensor<float>(1);
  std::generate_n(default_input2_data, input_a_size, std::ref(input_rng_f32));
  float* delegate_input2_data =
      delegate_interpreter->typed_input_tensor<float>(1);
  std::copy_n(default_input2_data, input_a_size, delegate_input2_data);

  ASSERT_EQ(default_interpreter->Invoke(), kTfLiteOk);
  ASSERT_EQ(delegate_interpreter->Invoke(), kTfLiteOk);

  float* default_output1_data =
      default_interpreter->typed_output_tensor<float>(0);
  float* delegate_output1_data =
      delegate_interpreter->typed_output_tensor<float>(0);
  float* default_output2_data =
      default_interpreter->typed_output_tensor<float>(1);
  float* delegate_output2_data =
      delegate_interpreter->typed_output_tensor<float>(1);

  // Error tolerance derived from k * (scale_a * scale_b) where reduction dim
  // k=3 and maximum quantization scale step is 0.5f / 127.
  const float max_abs_error = 3 * 0.5f / 127;
  for (size_t i = 0; i < output_size; i++) {
    EXPECT_NEAR(default_output1_data[i], delegate_output1_data[i],
                max_abs_error);
    EXPECT_NEAR(default_output2_data[i], delegate_output2_data[i],
                max_abs_error);
  }
}

struct TensorQuantConfig {
  std::vector<float> scales;
  std::vector<int64_t> zero_points;
  int quantized_dimension = 0;
};

std::vector<char> CreateSingleBatchMatMulModel(
    TensorType input_a_type, const std::vector<int32_t>& input_a_shape,
    const TensorQuantConfig& input_a_quant, TensorType input_b_type,
    const std::vector<int32_t>& input_b_shape,
    const TensorQuantConfig& input_b_quant,
    const std::vector<int8_t>& const_input_b_data, TensorType output_type,
    const std::vector<int32_t>& output_shape,
    const TensorQuantConfig& output_quant, bool adj_y = false) {
  flatbuffers::FlatBufferBuilder builder;

  std::vector<flatbuffers::Offset<OperatorCode>> operator_codes{
      {CreateOperatorCode(builder, BuiltinOperator_BATCH_MATMUL)}};

  std::vector<flatbuffers::Offset<Buffer>> buffers{
      {CreateBuffer(builder, builder.CreateVector({})),
       CreateBuffer(builder, builder.CreateVector({}))}};
  uint32_t input_b_buffer = 0;
  if (!const_input_b_data.empty()) {
    input_b_buffer = buffers.size();
    buffers.emplace_back(CreateBuffer(
        builder,
        builder.CreateVector(
            reinterpret_cast<const uint8_t*>(const_input_b_data.data()),
            sizeof(int8_t) * const_input_b_data.size())));
  }

  auto make_quant = [&](const TensorQuantConfig& q)
      -> flatbuffers::Offset<tflite::QuantizationParameters> {
    if (q.scales.empty() && q.zero_points.empty()) {
      return 0;
    }
    return CreateQuantizationParameters(
        builder, /*min=*/0, /*max=*/0, builder.CreateVector<float>(q.scales),
        builder.CreateVector<int64_t>(q.zero_points),
        /*details_type=*/QuantizationDetails_NONE, /*details=*/0,
        q.quantized_dimension);
  };

  std::vector<flatbuffers::Offset<Tensor>> tensors;
  tensors.emplace_back(CreateTensor(
      builder,
      builder.CreateVector<int32_t>(input_a_shape.data(), input_a_shape.size()),
      input_a_type, /*buffer=*/0, /*name=*/0, make_quant(input_a_quant)));
  tensors.emplace_back(CreateTensor(
      builder,
      builder.CreateVector<int32_t>(input_b_shape.data(), input_b_shape.size()),
      input_b_type, /*buffer=*/input_b_buffer, /*name=*/0,
      make_quant(input_b_quant)));
  tensors.emplace_back(CreateTensor(
      builder,
      builder.CreateVector<int32_t>(output_shape.data(), output_shape.size()),
      output_type, /*buffer=*/0, /*name=*/0, make_quant(output_quant)));

  std::array<int32_t, 2> op_inputs{{0, 1}};
  std::array<int32_t, 1> op_outputs{{2}};
  flatbuffers::Offset<BatchMatMulOptions> options =
      CreateBatchMatMulOptions(builder, /*adj_x=*/false, adj_y);
  flatbuffers::Offset<Operator> op = CreateOperator(
      builder, /*opcode_index=*/0,
      builder.CreateVector<int32_t>(op_inputs.data(), op_inputs.size()),
      builder.CreateVector<int32_t>(op_outputs.data(), op_outputs.size()),
      BuiltinOptions_BatchMatMulOptions, options.Union());

  std::vector<int32_t> subgraph_inputs = const_input_b_data.empty()
                                             ? std::vector<int32_t>{0, 1}
                                             : std::vector<int32_t>{0};
  std::array<int32_t, 1> subgraph_outputs{{2}};
  flatbuffers::Offset<SubGraph> subgraph = CreateSubGraph(
      builder, builder.CreateVector(tensors.data(), tensors.size()),
      builder.CreateVector<int32_t>(subgraph_inputs.data(),
                                    subgraph_inputs.size()),
      builder.CreateVector<int32_t>(subgraph_outputs.data(),
                                    subgraph_outputs.size()),
      builder.CreateVector(&op, 1));

  flatbuffers::Offset<flatbuffers::String> description =
      builder.CreateString("Batch Matrix Multiply validation model");
  flatbuffers::Offset<Model> model_buffer = CreateModel(
      builder, TFLITE_SCHEMA_VERSION,
      builder.CreateVector(operator_codes.data(), operator_codes.size()),
      builder.CreateVector(&subgraph, 1), description,
      builder.CreateVector(buffers.data(), buffers.size()));
  builder.Finish(model_buffer);
  return std::vector<char>(builder.GetBufferPointer(),
                           builder.GetBufferPointer() + builder.GetSize());
}

// Creates an XNNPACK delegate with QS8 and QU8 enabled so quantized BMM
// validation paths are exercised directly.
auto CreateQuantizedBatchMatMulDelegate() {
  TfLiteXNNPackDelegateOptions delegate_options =
      TfLiteXNNPackDelegateOptionsDefault();
  delegate_options.flags |=
      TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_LATEST_OPERATORS |
      TFLITE_XNNPACK_DELEGATE_FLAG_QS8 | TFLITE_XNNPACK_DELEGATE_FLAG_QU8;
  delegate_options.num_threads = 1;
  return std::unique_ptr<TfLiteDelegate,
                         decltype(&TfLiteXNNPackDelegateDelete)>(
      TfLiteXNNPackDelegateCreate(&delegate_options),
      TfLiteXNNPackDelegateDelete);
}

// Verifies XNNPACK declines delegation (causing kTfLiteDelegateError under
// XNNPACK_DELEGATE_TEST_MODE) and that CPU fallback rejects the invalid model.
void ExpectXnnpackDeclinesAndCpuRejects(const std::vector<char>& buffer,
                                        TfLiteDelegate* delegate) {
  const Model* model = GetModel(buffer.data());

  // 1. Isolate XNNPACK's VisitBatchMatMulNode using a no-op CPU registration.
  // Because this test links xnnpack_delegate_test_mode, rejecting an op in
  // VisitBatchMatMulNode surfaces as kTfLiteDelegateError rather than silent
  // CPU fallback.
  {
    ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
    static TfLiteRegistration noop_registration = {
        /*init=*/nullptr,
        /*free=*/nullptr,
        /*prepare=*/[](TfLiteContext*, TfLiteNode*) { return kTfLiteOk; },
        /*invoke=*/[](TfLiteContext*, TfLiteNode*) { return kTfLiteOk; },
    };
    resolver.AddBuiltin(BuiltinOperator_BATCH_MATMUL, &noop_registration,
                        /*min_version=*/1, /*max_version=*/5);
    std::unique_ptr<Interpreter> interpreter;
    ASSERT_EQ(InterpreterBuilder(model, resolver)(&interpreter), kTfLiteOk);
    ASSERT_TRUE(interpreter);
    ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
    EXPECT_EQ(interpreter->ModifyGraphWithDelegate(delegate),
              kTfLiteDelegateError);
    EXPECT_FALSE(interpreter->primary_subgraph().IsFullyDelegated());
  }

  // 2. End-to-end with real CPU fallback rejects the invalid model cleanly.
  {
    std::unique_ptr<Interpreter> interpreter;
    ASSERT_EQ(
        InterpreterBuilder(
            model,
            ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates())(
            &interpreter),
        kTfLiteOk);
    ASSERT_TRUE(interpreter);
    EXPECT_EQ(interpreter->AllocateTensors(), kTfLiteError);
  }
}

TEST_F(BatchMatrixMultiplyTest, DeclinesInt8InputsWithInt16Output) {
  auto xnnpack_delegate = CreateQuantizedBatchMatMulDelegate();
  std::vector<char> buffer = CreateSingleBatchMatMulModel(
      TensorType_INT8, {1, 3, 4}, {{2.0f / 255.0f}, {-1}}, TensorType_INT8,
      {1, 5, 4}, {{2.0f / 255.0f}, {0}}, {}, TensorType_INT16, {1, 3, 5},
      {{1.0f / 32767.0f}, {0}}, /*adj_y=*/true);
  ExpectXnnpackDeclinesAndCpuRejects(buffer, xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, DeclinesInt8InputsWithFloat32Output) {
  auto xnnpack_delegate = CreateQuantizedBatchMatMulDelegate();
  std::vector<char> buffer = CreateSingleBatchMatMulModel(
      TensorType_INT8, {1, 2, 3}, {{0.5f}, {0}}, TensorType_INT8, {1, 3, 4},
      {{0.5f}, {0}}, {}, TensorType_FLOAT32, {1, 2, 4}, {});
  const Model* model = GetModel(buffer.data());
  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(
      InterpreterBuilder(
          model,
          ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates())(
          &interpreter),
      kTfLiteOk);
  ASSERT_TRUE(interpreter);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  EXPECT_EQ(interpreter->ModifyGraphWithDelegate(xnnpack_delegate.get()),
            kTfLiteDelegateError);
  EXPECT_FALSE(interpreter->primary_subgraph().IsFullyDelegated());
}

TEST_F(BatchMatrixMultiplyTest, DeclinesFloat32InputsWithInt8Output) {
  auto xnnpack_delegate = CreateQuantizedBatchMatMulDelegate();
  std::vector<char> buffer = CreateSingleBatchMatMulModel(
      TensorType_FLOAT32, {1, 2, 3}, {}, TensorType_FLOAT32, {1, 3, 4}, {}, {},
      TensorType_INT8, {1, 2, 4}, {{0.5f}, {0}});
  ExpectXnnpackDeclinesAndCpuRejects(buffer, xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, DeclinesDynamicQuantWithInt8Output) {
  auto xnnpack_delegate = CreateQuantizedBatchMatMulDelegate();
  std::vector<int8_t> weights(12, 1);
  std::vector<char> buffer = CreateSingleBatchMatMulModel(
      TensorType_FLOAT32, {2, 3}, {}, TensorType_INT8, {3, 4}, {{0.1f}, {0}},
      weights, TensorType_INT8, {2, 4}, {{0.1f}, {0}});
  ExpectXnnpackDeclinesAndCpuRejects(buffer, xnnpack_delegate.get());
}

TEST_F(BatchMatrixMultiplyTest, DeclinesDynamicQuantWithNonZeroRhsZeroPoint) {
  auto xnnpack_delegate = CreateQuantizedBatchMatMulDelegate();
  std::vector<int8_t> weights(12, 1);
  // Per-tensor non-zero RHS zero point.
  std::vector<char> per_tensor_buffer = CreateSingleBatchMatMulModel(
      TensorType_FLOAT32, {2, 3}, {}, TensorType_INT8, {3, 4}, {{0.1f}, {3}},
      weights, TensorType_FLOAT32, {2, 4}, {});
  ExpectXnnpackDeclinesAndCpuRejects(per_tensor_buffer, xnnpack_delegate.get());

  // Per-channel non-zero RHS zero point at a non-zero index.
  std::vector<char> per_channel_buffer = CreateSingleBatchMatMulModel(
      TensorType_FLOAT32, {2, 3}, {}, TensorType_INT8, {3, 4},
      {{0.1f, 0.2f, 0.3f, 0.4f}, {0, 0, 2, 0}, /*quantized_dimension=*/1},
      weights, TensorType_FLOAT32, {2, 4}, {});
  ExpectXnnpackDeclinesAndCpuRejects(per_channel_buffer,
                                     xnnpack_delegate.get());
}

// Verifies XNNPACK declines delegation (causing kTfLiteDelegateError under
// XNNPACK_DELEGATE_TEST_MODE) while the model remains valid for CPU execution.
void ExpectXnnpackDeclines(const std::vector<char>& buffer,
                           TfLiteDelegate* delegate,
                           bool allocate_before_delegate = true) {
  const Model* model = GetModel(buffer.data());
  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(
      InterpreterBuilder(
          model,
          ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates())(
          &interpreter),
      kTfLiteOk);
  ASSERT_TRUE(interpreter);
  if (allocate_before_delegate) {
    ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
    EXPECT_EQ(interpreter->ModifyGraphWithDelegate(delegate),
              kTfLiteDelegateError);
    EXPECT_FALSE(interpreter->primary_subgraph().IsFullyDelegated());
  } else {
    // Under XNNPACK_DELEGATE_TEST_MODE, ModifyGraphWithDelegate() before
    // AllocateTensors() creates a delegate node whose Subgraph::Create fails
    // (with data.raw_const == nullptr), surfacing as kTfLiteError in
    // AllocateTensors().
    ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate), kTfLiteOk);
    EXPECT_EQ(interpreter->AllocateTensors(), kTfLiteError);
  }
}

TEST_F(BatchMatrixMultiplyTest, DeclinesDynamicQuantWithNonStaticRhs) {
  auto xnnpack_delegate = CreateQuantizedBatchMatMulDelegate();
  // Per-channel non-static INT8 RHS must not be delegated because XNNPACK binds
  // input_b as a static weight tensor during subgraph creation.
  std::vector<char> per_channel_buffer = CreateSingleBatchMatMulModel(
      TensorType_FLOAT32, {1, 2, 4}, {}, TensorType_INT8, {1, 4, 4},
      {{0.25f, 0.5f, 1.0f, 2.0f}, {0, 0, 0, 0}, /*quantized_dimension=*/2}, {},
      TensorType_FLOAT32, {1, 2, 4}, {});
  ExpectXnnpackDeclines(per_channel_buffer, xnnpack_delegate.get(),
                        /*allocate_before_delegate=*/true);
  ExpectXnnpackDeclines(per_channel_buffer, xnnpack_delegate.get(),
                        /*allocate_before_delegate=*/false);

  // Per-tensor non-static INT8 RHS must also be declined.
  std::vector<char> per_tensor_buffer = CreateSingleBatchMatMulModel(
      TensorType_FLOAT32, {1, 2, 4}, {}, TensorType_INT8, {1, 4, 4},
      {{0.5f}, {0}}, {}, TensorType_FLOAT32, {1, 2, 4}, {});
  ExpectXnnpackDeclines(per_tensor_buffer, xnnpack_delegate.get(),
                        /*allocate_before_delegate=*/true);

  // Transposed (adj_y=true) non-static INT8 RHS must also be declined.
  std::vector<char> adj_y_buffer = CreateSingleBatchMatMulModel(
      TensorType_FLOAT32, {1, 2, 4}, {}, TensorType_INT8, {1, 4, 4},
      {{0.25f, 0.5f, 1.0f, 2.0f}, {0, 0, 0, 0}, /*quantized_dimension=*/1}, {},
      TensorType_FLOAT32, {1, 2, 4}, {}, /*adj_y=*/true);
  ExpectXnnpackDeclines(adj_y_buffer, xnnpack_delegate.get(),
                        /*allocate_before_delegate=*/true);
}

TEST_F(BatchMatrixMultiplyTest, DeclinesUInt8InputsAndOutput) {
  auto xnnpack_delegate = CreateQuantizedBatchMatMulDelegate();
  std::vector<char> buffer = CreateSingleBatchMatMulModel(
      TensorType_UINT8, {1, 2, 3}, {{0.5f}, {128}}, TensorType_UINT8, {1, 3, 4},
      {{0.5f}, {128}}, {}, TensorType_UINT8, {1, 2, 4}, {{0.5f}, {128}});
  ExpectXnnpackDeclinesAndCpuRejects(buffer, xnnpack_delegate.get());
}

}  // namespace xnnpack
}  // namespace tflite
