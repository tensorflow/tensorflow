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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "tensorflow/compiler/mlir/lite/schema/schema_conversion_utils.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/core/interpreter_builder.h"
#include "tensorflow/lite/core/kernels/register.h"
#include "tensorflow/lite/delegates/ynnpack/ynnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

namespace tflite {
namespace ynnpack {
namespace {

TfLiteStatus PrepareUnarySameShape(TfLiteContext* context, TfLiteNode* node) {
  if (node->inputs->size != 1 || node->outputs->size != 1) {
    return kTfLiteError;
  }
  const TfLiteTensor* input = &context->tensors[node->inputs->data[0]];
  TfLiteTensor* output = &context->tensors[node->outputs->data[0]];
  output->type = input->type;
  return context->ResizeTensor(context, output,
                               TfLiteIntArrayCopy(input->dims));
}

TfLiteStatus FailIfNotDelegatedEval(TfLiteContext* context, TfLiteNode* node) {
  return kTfLiteError;
}

TfLiteRegistration* RegisterUnimplementedCbrt() {
  static TfLiteRegistration r = {/*init=*/nullptr, /*free=*/nullptr,
                                 PrepareUnarySameShape, FailIfNotDelegatedEval};
  return &r;
}

std::vector<char> CreateSingleUnaryOpModel(
    BuiltinOperator unary_op, const std::vector<int32_t>& shape,
    TensorType tensor_type = TensorType_FLOAT32) {
  flatbuffers::FlatBufferBuilder builder;
  flatbuffers::Offset<OperatorCode> operator_code =
      CreateOperatorCode(builder, unary_op);

  const std::array<flatbuffers::Offset<Buffer>, 1> buffers{{
      CreateBuffer(builder, builder.CreateVector({})),
  }};

  const std::array<flatbuffers::Offset<Tensor>, 2> tensors{{
      CreateTensor(builder,
                   builder.CreateVector<int32_t>(shape.data(), shape.size()),
                   tensor_type),
      CreateTensor(builder,
                   builder.CreateVector<int32_t>(shape.data(), shape.size()),
                   tensor_type),
  }};

  const std::array<int32_t, 1> op_inputs{{0}};
  const std::array<int32_t, 1> op_outputs{{1}};
  flatbuffers::Offset<Operator> op = CreateOperator(
      builder, /*opcode_index=*/0,
      builder.CreateVector<int32_t>(op_inputs.data(), op_inputs.size()),
      builder.CreateVector<int32_t>(op_outputs.data(), op_outputs.size()));

  const std::array<int32_t, 1> subgraph_inputs{{0}};
  const std::array<int32_t, 1> subgraph_outputs{{1}};
  flatbuffers::Offset<SubGraph> subgraph = CreateSubGraph(
      builder, builder.CreateVector(tensors.data(), tensors.size()),
      builder.CreateVector<int32_t>(subgraph_inputs.data(),
                                    subgraph_inputs.size()),
      builder.CreateVector<int32_t>(subgraph_outputs.data(),
                                    subgraph_outputs.size()),
      builder.CreateVector(&op, 1));

  flatbuffers::Offset<Model> model_buffer = CreateModel(
      builder, TFLITE_SCHEMA_VERSION, builder.CreateVector(&operator_code, 1),
      builder.CreateVector(&subgraph, 1),
      builder.CreateString("YNNPACK unary operator model"),
      builder.CreateVector(buffers.data(), buffers.size()));

  builder.Finish(model_buffer);
  return std::vector<char>(builder.GetBufferPointer(),
                           builder.GetBufferPointer() + builder.GetSize());
}

void RunStablehloCbrtTest(const std::vector<int32_t>& shape,
                          const std::vector<float>& inputs,
                          int num_threads = 1) {
  std::vector<char> buffer =
      CreateSingleUnaryOpModel(BuiltinOperator_STABLEHLO_CBRT, shape);
  const Model* model = GetModel(buffer.data());

  ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  if (resolver.FindOp(BuiltinOperator_STABLEHLO_CBRT, /*version=*/1) ==
      nullptr) {
    resolver.AddBuiltin(BuiltinOperator_STABLEHLO_CBRT,
                        RegisterUnimplementedCbrt());
  }

  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(model, resolver)(&interpreter), kTfLiteOk);
  ASSERT_TRUE(interpreter);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  TfLiteYNNPackDelegateOptions opts = TfLiteYNNPackDelegateOptionsDefault();
  opts.num_threads = num_threads;
  auto delegate = TfLiteYNNPackDelegateCreateUnique(&opts);
  ASSERT_TRUE(delegate);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate.get()), kTfLiteOk);

  // Verify the single op was delegated to YNNPACK.
  ASSERT_EQ(interpreter->execution_plan().size(), 1);
  const auto* node_and_reg =
      interpreter->node_and_registration(interpreter->execution_plan()[0]);
  ASSERT_TRUE(node_and_reg != nullptr);
  EXPECT_STREQ(node_and_reg->second.custom_name, "YNNPackDelegate");

  float* input_data = interpreter->typed_input_tensor<float>(0);
  ASSERT_TRUE(input_data != nullptr);
  absl::c_copy(inputs, input_data);

  ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);

  const float* output_data = interpreter->typed_output_tensor<float>(0);
  ASSERT_TRUE(output_data != nullptr);
  constexpr float kToleranceScale =
      10.0f * std::numeric_limits<float>::epsilon();
  for (size_t i = 0; i < inputs.size(); ++i) {
    const float expected = std::cbrt(inputs[i]);
    if (std::isnan(expected)) {
      EXPECT_TRUE(std::isnan(output_data[i])) << "at index " << i;
    } else if (std::isinf(expected)) {
      EXPECT_EQ(output_data[i], expected) << "at index " << i;
    } else {
      EXPECT_NEAR(output_data[i], expected,
                  std::max(std::abs(expected), std::abs(output_data[i])) *
                      kToleranceScale)
          << "at index " << i << " for input " << inputs[i];
    }
  }
}

TEST(YnnpackElementwiseTest, StablehloCbrtSpecialValues) {
  const std::vector<float> inputs = {
      0.0f,
      -0.0f,
      1.0f,
      -1.0f,
      8.0f,
      -27.0f,
      std::numeric_limits<float>::min(),
      -std::numeric_limits<float>::min(),
      std::numeric_limits<float>::max(),
      -std::numeric_limits<float>::max(),
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };
  RunStablehloCbrtTest({static_cast<int32_t>(inputs.size())}, inputs);
}

TEST(YnnpackElementwiseTest, StablehloCbrtRandom4D) {
  const std::vector<int32_t> shape = {2, 3, 5, 7};
  const size_t size =
      absl::c_accumulate(shape, size_t{1}, std::multiplies<size_t>());
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-15.0f, 15.0f);
  std::vector<float> inputs(size);
  absl::c_generate(inputs, [&]() { return dist(rng); });
  RunStablehloCbrtTest(shape, inputs);
}

TEST(YnnpackElementwiseTest, StablehloCbrtMultiThreaded) {
  const std::vector<int32_t> shape = {4, 8, 16};
  const size_t size =
      absl::c_accumulate(shape, size_t{1}, std::multiplies<size_t>());
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
  std::vector<float> inputs(size);
  absl::c_generate(inputs, [&]() { return dist(rng); });
  RunStablehloCbrtTest(shape, inputs, /*num_threads=*/2);
}

TEST(YnnpackElementwiseTest, StablehloCbrtUnsupportedTypesNotDelegated) {
  for (TensorType tensor_type : {TensorType_FLOAT64, TensorType_INT32}) {
    std::vector<char> buffer = CreateSingleUnaryOpModel(
        BuiltinOperator_STABLEHLO_CBRT, {4}, tensor_type);
    const Model* model = GetModel(buffer.data());

    ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
    if (resolver.FindOp(BuiltinOperator_STABLEHLO_CBRT, /*version=*/1) ==
        nullptr) {
      resolver.AddBuiltin(BuiltinOperator_STABLEHLO_CBRT,
                          RegisterUnimplementedCbrt());
    }

    std::unique_ptr<Interpreter> interpreter;
    ASSERT_EQ(InterpreterBuilder(model, resolver)(&interpreter), kTfLiteOk);
    ASSERT_TRUE(interpreter);
    ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

    TfLiteYNNPackDelegateOptions opts = TfLiteYNNPackDelegateOptionsDefault();
    auto delegate = TfLiteYNNPackDelegateCreateUnique(&opts);
    ASSERT_TRUE(delegate);
    ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate.get()), kTfLiteOk);

    // Unsupported types must remain on the original (non-delegated) node.
    ASSERT_EQ(interpreter->execution_plan().size(), 1);
    const auto* node_and_reg =
        interpreter->node_and_registration(interpreter->execution_plan()[0]);
    ASSERT_TRUE(node_and_reg != nullptr);
    EXPECT_EQ(node_and_reg->second.custom_name, nullptr);
  }
}

}  // namespace
}  // namespace ynnpack
}  // namespace tflite
