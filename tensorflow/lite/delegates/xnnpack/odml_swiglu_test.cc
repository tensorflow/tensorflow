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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensorflow/compiler/mlir/lite/schema/schema_conversion_utils.h"
#include "tensorflow/lite/c/c_api_types.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/core/interpreter_builder.h"
#include "tensorflow/lite/core/kernels/register.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

namespace tflite {
namespace xnnpack {
namespace {

struct SwigluModelConfig {
  std::vector<int32_t> input0_shape;
  std::optional<std::vector<int32_t>> input1_shape;
  std::optional<std::vector<int32_t>> output_shape;
  TensorType tensor_type = TensorType_FLOAT32;
  std::optional<int64_t> gate_size;
  std::optional<std::string> activation;
  std::optional<std::vector<uint8_t>> raw_attributes;
};

std::vector<char> CreateSwigluModel(const SwigluModelConfig& config) {
  const bool two_inputs = config.input1_shape.has_value();
  std::vector<int32_t> output_shape;
  if (config.output_shape.has_value()) {
    output_shape = *config.output_shape;
  } else if (two_inputs) {
    output_shape = config.input0_shape;
  } else {
    output_shape = config.input0_shape;
    output_shape.back() /= 2;
  }

  flatbuffers::FlatBufferBuilder builder;

  std::vector<flatbuffers::Offset<OperatorCode>> operator_codes;
  operator_codes.push_back(
      CreateOperatorCode(builder, BuiltinOperator_STABLEHLO_COMPOSITE));

  std::vector<flatbuffers::Offset<Buffer>> buffers;
  buffers.push_back(CreateBuffer(builder, builder.CreateVector({})));

  std::vector<flatbuffers::Offset<Tensor>> tensors;
  tensors.push_back(
      CreateTensor(builder, builder.CreateVector<int32_t>(config.input0_shape),
                   config.tensor_type));
  std::vector<int32_t> op_inputs = {0};
  std::vector<int32_t> subgraph_inputs = {0};
  int32_t output_tensor_idx = 1;
  if (two_inputs) {
    tensors.push_back(CreateTensor(
        builder, builder.CreateVector<int32_t>(*config.input1_shape),
        config.tensor_type));
    op_inputs.push_back(1);
    subgraph_inputs.push_back(1);
    output_tensor_idx = 2;
  }
  tensors.push_back(CreateTensor(builder,
                                 builder.CreateVector<int32_t>(output_shape),
                                 config.tensor_type));

  std::vector<uint8_t> attr_buf;
  if (config.raw_attributes.has_value()) {
    attr_buf = *config.raw_attributes;
  } else {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      if (config.gate_size.has_value()) {
        fbb.Int("gate_size", *config.gate_size);
      }
      if (config.activation.has_value()) {
        fbb.String("activation", *config.activation);
      }
    });
    fbb.Finish();
    attr_buf = fbb.GetBuffer();
  }

  auto composite_options = CreateStableHLOCompositeOptionsDirect(
      builder, "odml.swiglu", /*decomposition_subgraph_index=*/1, &attr_buf);

  std::vector<flatbuffers::Offset<Operator>> operators;
  operators.push_back(CreateOperator(
      builder, /*opcode_index=*/0, builder.CreateVector<int32_t>(op_inputs),
      builder.CreateVector<int32_t>({output_tensor_idx}), BuiltinOptions_NONE,
      0, /*custom_options=*/0, CustomOptionsFormat_FLEXBUFFERS,
      /*mutating_variable_inputs=*/0,
      /*intermediates=*/0, /*large_custom_options_offset=*/0,
      /*large_custom_options_size=*/0,
      BuiltinOptions2_StableHLOCompositeOptions, composite_options.Union()));

  // Minimal dummy decomposition subgraph (index 1); XNNPACK delegates the
  // composite node directly and never executes it.
  std::vector<flatbuffers::Offset<Tensor>> decomp_tensors;
  decomp_tensors.push_back(
      CreateTensor(builder, builder.CreateVector<int32_t>(config.input0_shape),
                   config.tensor_type));
  std::vector<int32_t> decomp_inputs = {0};
  int32_t decomp_output = 1;
  if (two_inputs) {
    decomp_tensors.push_back(CreateTensor(
        builder, builder.CreateVector<int32_t>(*config.input1_shape),
        config.tensor_type));
    decomp_inputs.push_back(1);
    decomp_output = 2;
  }
  decomp_tensors.push_back(
      CreateTensor(builder, builder.CreateVector<int32_t>(output_shape),
                   config.tensor_type));

  std::vector<flatbuffers::Offset<SubGraph>> subgraphs;
  subgraphs.push_back(
      CreateSubGraph(builder, builder.CreateVector(tensors),
                     builder.CreateVector<int32_t>(subgraph_inputs),
                     builder.CreateVector<int32_t>({output_tensor_idx}),
                     builder.CreateVector(operators)));
  subgraphs.push_back(
      CreateSubGraph(builder, builder.CreateVector(decomp_tensors),
                     builder.CreateVector<int32_t>(decomp_inputs),
                     builder.CreateVector<int32_t>({decomp_output}),
                     builder.CreateVector<flatbuffers::Offset<Operator>>({})));

  auto model = CreateModel(
      builder, TFLITE_SCHEMA_VERSION, builder.CreateVector(operator_codes),
      builder.CreateVector(subgraphs),
      builder.CreateString("odml.swiglu model"), builder.CreateVector(buffers));
  builder.Finish(model);
  return std::vector<char>(builder.GetBufferPointer(),
                           builder.GetBufferPointer() + builder.GetSize());
}

float ComputeActivation(float x, const std::string& activation) {
  if (activation == "gelu_tanh" || activation == "gelu_pytorch_tanh") {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * x *
           (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
  }
  if (activation == "gelu") {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + std::erf(x * kInvSqrt2));
  }
  return x / (1.0f + std::exp(-x));
}

void RunAndVerifySwiglu(const SwigluModelConfig& config,
                        uint32_t delegate_flags = 0, float tolerance = 1e-4f) {
  std::vector<char> buffer = CreateSwigluModel(config);
  const Model* model = GetModel(buffer.data());

  TfLiteXNNPackDelegateOptions options = TfLiteXNNPackDelegateOptionsDefault();
  options.flags = delegate_flags;
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(&options),
                       TfLiteXNNPackDelegateDelete);
  ASSERT_NE(xnnpack_delegate, nullptr);

  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(
      InterpreterBuilder(
          model, ops::builtin::BuiltinOpResolverWithoutDefaultDelegates())(
          &interpreter),
      kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(xnnpack_delegate.get()),
            kTfLiteOk);

  ASSERT_EQ(interpreter->execution_plan().size(), 1);
  const int delegated_node = interpreter->execution_plan()[0];
  const auto* node_and_reg = interpreter->node_and_registration(delegated_node);
  ASSERT_NE(node_and_reg, nullptr);
  EXPECT_EQ(node_and_reg->first.delegate, xnnpack_delegate.get());

  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

  const std::string activation = config.activation.value_or("silu");
  const bool two_inputs = config.input1_shape.has_value();

  TfLiteTensor* in0 = interpreter->input_tensor(0);
  const size_t in0_elems = NumElements(in0);
  float* in0_data = interpreter->typed_input_tensor<float>(0);
  for (size_t i = 0; i < in0_elems; ++i) {
    in0_data[i] = dist(rng);
  }

  float* in1_data = nullptr;
  if (two_inputs) {
    TfLiteTensor* in1 = interpreter->input_tensor(1);
    in1_data = interpreter->typed_input_tensor<float>(1);
    for (size_t i = 0; i < NumElements(in1); ++i) {
      in1_data[i] = dist(rng);
    }
  }

  ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);

  TfLiteTensor* out = interpreter->output_tensor(0);
  const float* out_data = interpreter->typed_output_tensor<float>(0);
  const size_t out_elems = NumElements(out);

  if (two_inputs) {
    for (size_t i = 0; i < out_elems; ++i) {
      const float expected =
          ComputeActivation(in0_data[i], activation) * in1_data[i];
      EXPECT_NEAR(out_data[i], expected, tolerance) << "at index " << i;
    }
  } else {
    const size_t gate_dim = out->dims->data[out->dims->size - 1];
    const size_t num_rows = out_elems / gate_dim;
    for (size_t r = 0; r < num_rows; ++r) {
      for (size_t c = 0; c < gate_dim; ++c) {
        const float gate = in0_data[r * (2 * gate_dim) + c];
        const float up = in0_data[r * (2 * gate_dim) + gate_dim + c];
        const float expected = ComputeActivation(gate, activation) * up;
        EXPECT_NEAR(out_data[r * gate_dim + c], expected, tolerance)
            << "at row " << r << " col " << c;
      }
    }
  }
}

void ExpectNotDelegated(const SwigluModelConfig& config) {
  std::vector<char> buffer = CreateSwigluModel(config);
  const Model* model = GetModel(buffer.data());

  TfLiteXNNPackDelegateOptions options = TfLiteXNNPackDelegateOptionsDefault();
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(&options),
                       TfLiteXNNPackDelegateDelete);
  ASSERT_NE(xnnpack_delegate, nullptr);

  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(
      InterpreterBuilder(
          model, ops::builtin::BuiltinOpResolverWithoutDefaultDelegates())(
          &interpreter),
      kTfLiteOk);
  ASSERT_NE(interpreter, nullptr);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  // In :xnnpack_delegate_test_mode, unsupported nodes fail delegation with
  // kTfLiteDelegateError instead of silently falling back.
  EXPECT_EQ(interpreter->ModifyGraphWithDelegate(xnnpack_delegate.get()),
            kTfLiteDelegateError);
}

TEST(OdmlSwigluTest, SingleInputSiluDefault) {
  RunAndVerifySwiglu({.input0_shape = {1, 4, 32}, .gate_size = 16});
}

TEST(OdmlSwigluTest, SingleInputSiluNoAttributes) {
  RunAndVerifySwiglu({.input0_shape = {2, 3, 24}});
}

TEST(OdmlSwigluTest, SingleInputGeluTanh) {
  RunAndVerifySwiglu(
      {.input0_shape = {1, 4, 32}, .gate_size = 16, .activation = "gelu_tanh"});
}

TEST(OdmlSwigluTest, SingleInputGeluPytorchTanh) {
  RunAndVerifySwiglu({.input0_shape = {1, 4, 32},
                      .gate_size = 16,
                      .activation = "gelu_pytorch_tanh"});
}

TEST(OdmlSwigluTest, SingleInputExactGelu) {
  RunAndVerifySwiglu(
      {.input0_shape = {1, 4, 32}, .gate_size = 16, .activation = "gelu"});
}

TEST(OdmlSwigluTest, TwoInputSilu) {
  RunAndVerifySwiglu({.input0_shape = {1, 4, 16},
                      .input1_shape = std::vector<int32_t>{1, 4, 16}});
}

TEST(OdmlSwigluTest, TwoInputGeluTanh) {
  RunAndVerifySwiglu({.input0_shape = {1, 4, 16},
                      .input1_shape = std::vector<int32_t>{1, 4, 16},
                      .activation = "gelu_tanh"});
}

TEST(OdmlSwigluTest, ForceFp16SiluAndGeluTanh) {
  RunAndVerifySwiglu({.input0_shape = {1, 4, 32}, .gate_size = 16},
                     TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16,
                     /*tolerance=*/2e-2f);
  RunAndVerifySwiglu(
      {.input0_shape = {1, 4, 32}, .gate_size = 16, .activation = "gelu_tanh"},
      TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16,
      /*tolerance=*/2e-2f);
}

TEST(OdmlSwigluTest, DynamicReshape) {
  SwigluModelConfig config{.input0_shape = {1, 2, 16}, .gate_size = 8};
  std::vector<char> buffer = CreateSwigluModel(config);
  const Model* model = GetModel(buffer.data());

  TfLiteXNNPackDelegateOptions options = TfLiteXNNPackDelegateOptionsDefault();
  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack_delegate(TfLiteXNNPackDelegateCreate(&options),
                       TfLiteXNNPackDelegateDelete);
  ASSERT_NE(xnnpack_delegate, nullptr);

  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(
      InterpreterBuilder(
          model, ops::builtin::BuiltinOpResolverWithoutDefaultDelegates())(
          &interpreter),
      kTfLiteOk);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(xnnpack_delegate.get()),
            kTfLiteOk);
  ASSERT_EQ(interpreter->execution_plan().size(), 1);
  ASSERT_EQ(interpreter->ResizeInputTensor(0, {2, 5, 16}), kTfLiteOk);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

  float* in_data = interpreter->typed_input_tensor<float>(0);
  for (size_t i = 0; i < 2 * 5 * 16; ++i) {
    in_data[i] = static_cast<float>(i % 11) * 0.25f - 1.25f;
  }
  ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);

  const float* out_data = interpreter->typed_output_tensor<float>(0);
  for (size_t r = 0; r < 10; ++r) {
    for (size_t c = 0; c < 8; ++c) {
      const float gate = in_data[r * 16 + c];
      const float up = in_data[r * 16 + 8 + c];
      EXPECT_NEAR(out_data[r * 8 + c], ComputeActivation(gate, "silu") * up,
                  1e-4f);
    }
  }
}

TEST(OdmlSwigluTest, RejectsInvalidConfigurations) {
  // Odd input last dim / non-2x split.
  ExpectNotDelegated({.input0_shape = {1, 2, 15},
                      .output_shape = std::vector<int32_t>{1, 2, 7}});
  // Mismatched gate_size attribute.
  ExpectNotDelegated({.input0_shape = {1, 2, 16}, .gate_size = 6});
  // Unknown activation attribute.
  ExpectNotDelegated({.input0_shape = {1, 2, 16}, .activation = "relu"});
  // Malformed flexbuffer attributes.
  ExpectNotDelegated(
      {.input0_shape = {1, 2, 16},
       .raw_attributes = std::vector<uint8_t>{0xff, 0xff, 0xff}});
  // Two-input shape mismatch.
  ExpectNotDelegated({.input0_shape = {1, 2, 8},
                      .input1_shape = std::vector<int32_t>{1, 2, 16},
                      .output_shape = std::vector<int32_t>{1, 2, 8}});
  // Two-input mismatched gate_size attribute.
  ExpectNotDelegated({.input0_shape = {1, 2, 8},
                      .input1_shape = std::vector<int32_t>{1, 2, 8},
                      .output_shape = std::vector<int32_t>{1, 2, 8},
                      .gate_size = 4});
  // Unknown flexbuffer attribute key.
  flexbuffers::Builder unknown_attr_fbb;
  unknown_attr_fbb.Map([&]() {
    unknown_attr_fbb.Int("gate_size", 8);
    unknown_attr_fbb.Float("alpha", 1.5f);
  });
  unknown_attr_fbb.Finish();
  ExpectNotDelegated({.input0_shape = {1, 2, 16},
                      .raw_attributes = unknown_attr_fbb.GetBuffer()});
}

}  // namespace
}  // namespace xnnpack
}  // namespace tflite
