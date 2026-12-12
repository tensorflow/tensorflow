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
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "Eigen/Core"  // from @eigen_archive
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "tensorflow/compiler/mlir/lite/schema/schema_conversion_utils.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/core/interpreter_builder.h"
#include "tensorflow/lite/core/kernels/register.h"
#include "tensorflow/lite/core/subgraph.h"
#include "tensorflow/lite/delegates/ynnpack/ynnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/model_builder.h"
#include "tensorflow/lite/op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

namespace tflite {
namespace ynnpack {
namespace {

auto MakeYnnpackDelegate(bool static_shape = false) {
  TfLiteYNNPackDelegateOptions options = TfLiteYNNPackDelegateOptionsDefault();
  options.static_shape = static_shape;
  return TfLiteYNNPackDelegateCreateUnique(&options);
}

std::vector<char> CreateSingleCastModel(
    const std::vector<int32_t>& shape, TensorType in_type, TensorType out_type,
    const std::vector<uint8_t>* const_input = nullptr,
    bool quantized_in = false, bool quantized_out = false, float scale = 0.25f,
    int64_t zp = 2) {
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<OperatorCode>> op_codes = {
      CreateOperatorCode(builder, BuiltinOperator_CAST),
  };
  std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBuffer(builder, builder.CreateVector<uint8_t>({})),
  };
  uint32_t in_buf_idx = 0;
  if (const_input != nullptr) {
    in_buf_idx = 1;
    buffers.push_back(
        CreateBuffer(builder, builder.CreateVector(*const_input)));
  }
  auto make_quant = [&](bool enabled) {
    if (!enabled) {
      return flatbuffers::Offset<QuantizationParameters>(0);
    }
    return CreateQuantizationParameters(builder, /*min=*/0, /*max=*/0,
                                        builder.CreateVector<float>({scale}),
                                        builder.CreateVector<int64_t>({zp}));
  };
  std::vector<flatbuffers::Offset<Tensor>> tensors = {
      CreateTensor(builder, builder.CreateVector(shape), in_type, in_buf_idx,
                   /*name=*/0, make_quant(quantized_in)),
      CreateTensor(builder, builder.CreateVector(shape), out_type, 0,
                   /*name=*/0, make_quant(quantized_out)),
  };
  auto cast_opts = CreateCastOptions(builder, in_type, out_type).Union();
  std::vector<flatbuffers::Offset<Operator>> ops = {
      CreateOperator(builder, 0, builder.CreateVector<int32_t>({0}),
                     builder.CreateVector<int32_t>({1}),
                     BuiltinOptions_CastOptions, cast_opts),
  };
  std::vector<int32_t> sg_inputs;
  if (const_input == nullptr) {
    sg_inputs.push_back(0);
  }
  auto sg = CreateSubGraph(
      builder, builder.CreateVector(tensors), builder.CreateVector(sg_inputs),
      builder.CreateVector<int32_t>({1}), builder.CreateVector(ops));
  auto model = CreateModel(
      builder, TFLITE_SCHEMA_VERSION, builder.CreateVector(op_codes),
      builder.CreateVector({sg}), builder.CreateString("ynnpack_cast_test"),
      builder.CreateVector(buffers));
  builder.Finish(model, ModelIdentifier());
  const char* data = reinterpret_cast<const char*>(builder.GetBufferPointer());
  return std::vector<char>(data, data + builder.GetSize());
}

std::unique_ptr<Interpreter> BuildInterpreter(const std::vector<char>& buffer,
                                              const OpResolver& resolver,
                                              TfLiteDelegate* delegate) {
  auto model =
      FlatBufferModel::VerifyAndBuildFromBuffer(buffer.data(), buffer.size());
  if (model == nullptr) {
    return nullptr;
  }
  std::unique_ptr<Interpreter> interpreter;
  if (InterpreterBuilder(*model, resolver)(&interpreter) != kTfLiteOk ||
      interpreter == nullptr) {
    return nullptr;
  }
  if (delegate != nullptr &&
      interpreter->ModifyGraphWithDelegate(delegate) != kTfLiteOk) {
    return nullptr;
  }
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    return nullptr;
  }
  return interpreter;
}

int CountYnnpackPartitions(const Interpreter& interpreter,
                           int subgraph_idx = 0) {
  const Subgraph* sg = interpreter.subgraph(subgraph_idx);
  int count = 0;
  for (int node_idx : sg->execution_plan()) {
    const auto* pair = sg->node_and_registration(node_idx);
    if (pair != nullptr && pair->second.custom_name != nullptr &&
        std::strcmp(pair->second.custom_name, "YNNPackDelegate") == 0) {
      ++count;
    }
  }
  return count;
}

bool IsFullyDelegated(const Interpreter& interpreter, int subgraph_idx = 0) {
  const Subgraph* sg = interpreter.subgraph(subgraph_idx);
  return sg->execution_plan().size() == 1 &&
         CountYnnpackPartitions(interpreter, subgraph_idx) == 1;
}

float HalfBitsToFloat(uint16_t bits) {
  Eigen::half h;
  std::memcpy(&h, &bits, sizeof(bits));
  return static_cast<float>(h);
}

uint16_t FloatToBFloat16Bits(float v) {
  Eigen::bfloat16 bf(v);
  uint16_t bits = 0;
  std::memcpy(&bits, &bf, sizeof(bits));
  return bits;
}

float BFloat16BitsToFloat(uint16_t bits) {
  Eigen::bfloat16 bf;
  std::memcpy(&bf, &bits, sizeof(bits));
  return static_cast<float>(bf);
}

void ExpectFloatCloseOrSpecial(float actual, float expected) {
  if (std::isnan(expected)) {
    EXPECT_TRUE(std::isnan(actual));
  } else if (std::isinf(expected)) {
    EXPECT_TRUE(std::isinf(actual));
    EXPECT_EQ(std::signbit(actual), std::signbit(expected));
  } else if (expected == 0.0f) {
    EXPECT_EQ(actual, 0.0f);
    EXPECT_EQ(std::signbit(actual), std::signbit(expected));
  } else {
    EXPECT_FLOAT_EQ(actual, expected);
  }
}

TEST(YnnpackCastTest, Float32ToFloat16AndBackDelegated) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  const std::vector<float> input = {
      0.0f,
      -0.0f,
      1.0f,
      -2.5f,
      3.1415926f,
      6.1035156e-5f,
      5.9604645e-8f,
      65504.0f,
      100000.0f,
      -100000.0f,
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };
  auto f32_to_f16 =
      CreateSingleCastModel({static_cast<int32_t>(input.size())},
                            TensorType_FLOAT32, TensorType_FLOAT16);
  auto delegate = MakeYnnpackDelegate();
  auto interp = BuildInterpreter(f32_to_f16, resolver, delegate.get());
  auto ref = BuildInterpreter(f32_to_f16, resolver, /*delegate=*/nullptr);
  ASSERT_NE(interp, nullptr);
  ASSERT_NE(ref, nullptr);
  EXPECT_TRUE(IsFullyDelegated(*interp));

  std::memcpy(interp->typed_input_tensor<float>(0), input.data(),
              input.size() * sizeof(float));
  std::memcpy(ref->typed_input_tensor<float>(0), input.data(),
              input.size() * sizeof(float));
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  ASSERT_EQ(ref->Invoke(), kTfLiteOk);

  const auto* out_h =
      reinterpret_cast<const uint16_t*>(interp->output_tensor(0)->data.raw);
  const auto* exp_h =
      reinterpret_cast<const uint16_t*>(ref->output_tensor(0)->data.raw);
  for (size_t i = 0; i < input.size(); ++i) {
    ExpectFloatCloseOrSpecial(HalfBitsToFloat(out_h[i]),
                              HalfBitsToFloat(exp_h[i]));
  }

  auto f16_to_f32 =
      CreateSingleCastModel({static_cast<int32_t>(input.size())},
                            TensorType_FLOAT16, TensorType_FLOAT32);
  auto delegate2 = MakeYnnpackDelegate();
  auto interp2 = BuildInterpreter(f16_to_f32, resolver, delegate2.get());
  auto ref2 = BuildInterpreter(f16_to_f32, resolver, /*delegate=*/nullptr);
  ASSERT_NE(interp2, nullptr);
  ASSERT_NE(ref2, nullptr);
  EXPECT_TRUE(IsFullyDelegated(*interp2));

  std::memcpy(interp2->input_tensor(0)->data.raw, exp_h,
              input.size() * sizeof(uint16_t));
  std::memcpy(ref2->input_tensor(0)->data.raw, exp_h,
              input.size() * sizeof(uint16_t));
  ASSERT_EQ(interp2->Invoke(), kTfLiteOk);
  ASSERT_EQ(ref2->Invoke(), kTfLiteOk);
  for (size_t i = 0; i < input.size(); ++i) {
    ExpectFloatCloseOrSpecial(interp2->typed_output_tensor<float>(0)[i],
                              ref2->typed_output_tensor<float>(0)[i]);
  }
}

TEST(YnnpackCastTest, BFloat16AndUnquantizedIntToFloatDelegated) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  {
    auto model =
        CreateSingleCastModel({4}, TensorType_BFLOAT16, TensorType_FLOAT32);
    auto delegate = MakeYnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp));
    const std::vector<float> vals = {-2.5f, 0.0f, 1.5f, 42.0f};
    auto* in = reinterpret_cast<uint16_t*>(interp->input_tensor(0)->data.raw);
    for (size_t i = 0; i < vals.size(); ++i) {
      in[i] = FloatToBFloat16Bits(vals[i]);
    }
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    for (size_t i = 0; i < vals.size(); ++i) {
      EXPECT_FLOAT_EQ(interp->typed_output_tensor<float>(0)[i],
                      BFloat16BitsToFloat(in[i]));
    }
  }
  {
    auto model =
        CreateSingleCastModel({4}, TensorType_INT8, TensorType_FLOAT32);
    auto delegate = MakeYnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp));
    const std::vector<int8_t> vals = {-4, 0, 4, 127};
    std::memcpy(interp->typed_input_tensor<int8_t>(0), vals.data(),
                vals.size());
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    for (size_t i = 0; i < vals.size(); ++i) {
      EXPECT_FLOAT_EQ(interp->typed_output_tensor<float>(0)[i],
                      static_cast<float>(vals[i]));
    }
  }
}

TEST(YnnpackCastTest, RejectsQuantizedCastsAndPreservesRawValues) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;

  // Quantized INT8 -> FLOAT32 must cast raw integer values without applying
  // scale/zero_point.
  {
    auto model = CreateSingleCastModel(
        {4}, TensorType_INT8, TensorType_FLOAT32, /*const_input=*/nullptr,
        /*quantized_in=*/true, /*quantized_out=*/false, /*scale=*/0.25f,
        /*zp=*/2);
    auto delegate = MakeYnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    auto ref = BuildInterpreter(model, resolver, /*delegate=*/nullptr);
    ASSERT_NE(interp, nullptr);
    ASSERT_NE(ref, nullptr);
    EXPECT_EQ(CountYnnpackPartitions(*interp), 0);

    const std::vector<int8_t> vals = {-4, 0, 4, 12};
    std::memcpy(interp->typed_input_tensor<int8_t>(0), vals.data(),
                vals.size());
    std::memcpy(ref->typed_input_tensor<int8_t>(0), vals.data(), vals.size());
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    ASSERT_EQ(ref->Invoke(), kTfLiteOk);
    for (size_t i = 0; i < vals.size(); ++i) {
      EXPECT_FLOAT_EQ(interp->typed_output_tensor<float>(0)[i],
                      ref->typed_output_tensor<float>(0)[i]);
      EXPECT_FLOAT_EQ(interp->typed_output_tensor<float>(0)[i],
                      static_cast<float>(vals[i]));
    }
  }

  // Quantized UINT8 -> FLOAT32.
  {
    auto model = CreateSingleCastModel(
        {4}, TensorType_UINT8, TensorType_FLOAT32, /*const_input=*/nullptr,
        /*quantized_in=*/true, /*quantized_out=*/false, /*scale=*/0.5f,
        /*zp=*/10);
    auto delegate = MakeYnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_EQ(CountYnnpackPartitions(*interp), 0);
  }

  // Unquantized INT32 -> quantized INT8 must not re-quantize.
  {
    auto model = CreateSingleCastModel(
        {4}, TensorType_INT32, TensorType_INT8, /*const_input=*/nullptr,
        /*quantized_in=*/false, /*quantized_out=*/true, /*scale=*/0.25f,
        /*zp=*/2);
    auto delegate = MakeYnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    auto ref = BuildInterpreter(model, resolver, /*delegate=*/nullptr);
    ASSERT_NE(interp, nullptr);
    ASSERT_NE(ref, nullptr);
    EXPECT_EQ(CountYnnpackPartitions(*interp), 0);

    const std::vector<int32_t> vals = {-4, 0, 4, 12};
    std::memcpy(interp->typed_input_tensor<int32_t>(0), vals.data(),
                vals.size() * sizeof(int32_t));
    std::memcpy(ref->typed_input_tensor<int32_t>(0), vals.data(),
                vals.size() * sizeof(int32_t));
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    ASSERT_EQ(ref->Invoke(), kTfLiteOk);
    for (size_t i = 0; i < vals.size(); ++i) {
      EXPECT_EQ(interp->typed_output_tensor<int8_t>(0)[i],
                ref->typed_output_tensor<int8_t>(0)[i]);
      EXPECT_EQ(interp->typed_output_tensor<int8_t>(0)[i],
                static_cast<int8_t>(vals[i]));
    }
  }
}

TEST(YnnpackCastTest, RejectsAllFloatToIntCastsAndTruncates) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  struct Case {
    TensorType in_type;
    TensorType out_type;
  };
  const std::vector<Case> cases = {
      {TensorType_FLOAT32, TensorType_INT32},
      {TensorType_FLOAT32, TensorType_INT8},
      {TensorType_FLOAT32, TensorType_UINT8},
      {TensorType_FLOAT16, TensorType_INT32},
      {TensorType_BFLOAT16, TensorType_INT32},
      {TensorType_BFLOAT16, TensorType_INT8},
      {TensorType_BFLOAT16, TensorType_UINT8},
      {TensorType_FLOAT64, TensorType_INT32},
      {TensorType_FLOAT64, TensorType_INT8},
      {TensorType_FLOAT64, TensorType_UINT8},
  };
  for (const Case& c : cases) {
    auto model = CreateSingleCastModel({4}, c.in_type, c.out_type);
    auto delegate = MakeYnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_EQ(CountYnnpackPartitions(*interp), 0)
        << "in=" << EnumNameTensorType(c.in_type)
        << " out=" << EnumNameTensorType(c.out_type);
  }

  // Verify BF16 -> INT32 truncates toward zero instead of rounding.
  {
    auto model =
        CreateSingleCastModel({4}, TensorType_BFLOAT16, TensorType_INT32);
    auto delegate = MakeYnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    auto* in = reinterpret_cast<uint16_t*>(interp->input_tensor(0)->data.raw);
    in[0] = FloatToBFloat16Bits(-1.75f);
    in[1] = FloatToBFloat16Bits(-0.75f);
    in[2] = FloatToBFloat16Bits(0.75f);
    in[3] = FloatToBFloat16Bits(1.75f);
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    const int32_t* out = interp->typed_output_tensor<int32_t>(0);
    EXPECT_EQ(out[0], -1);
    EXPECT_EQ(out[1], 0);
    EXPECT_EQ(out[2], 0);
    EXPECT_EQ(out[3], 1);
  }

  // Verify FLOAT64 -> INT32 truncates toward zero instead of rounding.
  {
    auto model =
        CreateSingleCastModel({4}, TensorType_FLOAT64, TensorType_INT32);
    auto delegate = MakeYnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    double* in = interp->typed_input_tensor<double>(0);
    in[0] = -1.75;
    in[1] = -0.75;
    in[2] = 0.75;
    in[3] = 1.75;
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    const int32_t* out = interp->typed_output_tensor<int32_t>(0);
    EXPECT_EQ(out[0], -1);
    EXPECT_EQ(out[1], 0);
    EXPECT_EQ(out[2], 0);
    EXPECT_EQ(out[3], 1);
  }
}

TEST(YnnpackCastTest, RejectsConstantAndPersistentRoCasts) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;

  const std::vector<float> const_f32 = {1.0f, -2.0f, 3.0f, 4.0f};
  const auto* const_f32_bytes =
      reinterpret_cast<const uint8_t*>(const_f32.data());
  const std::vector<uint8_t> const_bytes(
      const_f32_bytes, const_f32_bytes + const_f32.size() * sizeof(float));
  {
    auto model = CreateSingleCastModel({4}, TensorType_FLOAT32,
                                       TensorType_FLOAT16, &const_bytes);
    auto delegate = MakeYnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_EQ(CountYnnpackPartitions(*interp), 0);
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  }

  for (bool static_shape : {false, true}) {
    auto model =
        CreateSingleCastModel({4}, TensorType_FLOAT32, TensorType_FLOAT16);
    auto fb =
        FlatBufferModel::VerifyAndBuildFromBuffer(model.data(), model.size());
    ASSERT_NE(fb, nullptr);
    std::unique_ptr<Interpreter> interp;
    ASSERT_EQ(InterpreterBuilder(*fb, resolver)(&interp), kTfLiteOk);
    ASSERT_NE(interp, nullptr);
    interp->input_tensor(0)->allocation_type = kTfLitePersistentRo;
    auto delegate = MakeYnnpackDelegate(static_shape);
    ASSERT_EQ(interp->ModifyGraphWithDelegate(delegate.get()), kTfLiteOk);
    EXPECT_EQ(CountYnnpackPartitions(*interp), 0)
        << "static_shape=" << static_shape;
  }
}

TEST(YnnpackCastTest, RejectsOptionalTensorIndices) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  struct IndexPair {
    int32_t in_idx;
    int32_t out_idx;
  };
  for (const IndexPair pair : {IndexPair{kTfLiteOptionalTensor, 0},
                               IndexPair{0, kTfLiteOptionalTensor}}) {
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<OperatorCode>> op_codes = {
        CreateOperatorCode(builder, BuiltinOperator_CAST),
    };
    std::vector<flatbuffers::Offset<Buffer>> buffers = {
        CreateBuffer(builder, builder.CreateVector<uint8_t>({})),
    };
    auto shape = builder.CreateVector<int32_t>({4});
    std::vector<flatbuffers::Offset<Tensor>> tensors = {
        CreateTensor(builder, shape, TensorType_FLOAT32, 0),
    };
    std::vector<flatbuffers::Offset<Operator>> ops = {
        CreateOperator(
            builder, 0, builder.CreateVector<int32_t>({pair.in_idx}),
            builder.CreateVector<int32_t>({pair.out_idx}),
            BuiltinOptions_CastOptions,
            CreateCastOptions(builder, TensorType_FLOAT32, TensorType_FLOAT32)
                .Union()),
    };
    auto sg_inputs = pair.in_idx >= 0
                         ? builder.CreateVector<int32_t>({pair.in_idx})
                         : builder.CreateVector<int32_t>({});
    auto sg_outputs = pair.out_idx >= 0
                          ? builder.CreateVector<int32_t>({pair.out_idx})
                          : builder.CreateVector<int32_t>({});
    auto sg = CreateSubGraph(builder, builder.CreateVector(tensors), sg_inputs,
                             sg_outputs, builder.CreateVector(ops));
    auto model_offset = CreateModel(
        builder, TFLITE_SCHEMA_VERSION, builder.CreateVector(op_codes),
        builder.CreateVector({sg}), builder.CreateString("ynnpack_cast_test"),
        builder.CreateVector(buffers));
    builder.Finish(model_offset, ModelIdentifier());
    const char* data =
        reinterpret_cast<const char*>(builder.GetBufferPointer());
    const std::vector<char> model(data, data + builder.GetSize());

    auto fb =
        FlatBufferModel::VerifyAndBuildFromBuffer(model.data(), model.size());
    ASSERT_NE(fb, nullptr);
    std::unique_ptr<Interpreter> interp;
    ASSERT_EQ(InterpreterBuilder(*fb, resolver)(&interp), kTfLiteOk);
    ASSERT_NE(interp, nullptr);
    auto delegate = MakeYnnpackDelegate();
    const TfLiteStatus delegate_status =
        interp->ModifyGraphWithDelegate(delegate.get());
    EXPECT_EQ(CountYnnpackPartitions(*interp), 0);
    if (delegate_status == kTfLiteOk) {
      EXPECT_EQ(interp->AllocateTensors(), kTfLiteError);
    }
  }
}

}  // namespace
}  // namespace ynnpack
}  // namespace tflite
