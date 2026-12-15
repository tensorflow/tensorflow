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
#include <utility>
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
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/model_builder.h"
#include "tensorflow/lite/op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

namespace tflite {
namespace xnnpack {
namespace {

using DelegatePtr =
    std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>;

DelegatePtr MakeXnnpackDelegate(uint32_t extra_flags = 0) {
  TfLiteXNNPackDelegateOptions options = TfLiteXNNPackDelegateOptionsDefault();
  options.flags |= TFLITE_XNNPACK_DELEGATE_FLAG_QS8 |
                   TFLITE_XNNPACK_DELEGATE_FLAG_QU8 | extra_flags;
  return DelegatePtr(TfLiteXNNPackDelegateCreate(&options),
                     &TfLiteXNNPackDelegateDelete);
}

std::vector<char> FinishModel(
    flatbuffers::FlatBufferBuilder& builder,
    const std::vector<flatbuffers::Offset<OperatorCode>>& op_codes,
    const std::vector<flatbuffers::Offset<SubGraph>>& subgraphs,
    const std::vector<flatbuffers::Offset<Buffer>>& buffers) {
  auto model = CreateModel(
      builder, TFLITE_SCHEMA_VERSION, builder.CreateVector(op_codes),
      builder.CreateVector(subgraphs), builder.CreateString("cast_test"),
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

int CountXnnpackPartitions(const Interpreter& interpreter,
                           int subgraph_idx = 0) {
  const Subgraph* sg = interpreter.subgraph(subgraph_idx);
  int count = 0;
  for (int node_idx : sg->execution_plan()) {
    const auto* pair = sg->node_and_registration(node_idx);
    if (pair != nullptr && pair->second.custom_name != nullptr &&
        std::strcmp(pair->second.custom_name, "TfLiteXNNPackDelegate") == 0) {
      ++count;
    }
  }
  return count;
}

bool IsFullyDelegated(const Interpreter& interpreter, int subgraph_idx = 0) {
  const Subgraph* sg = interpreter.subgraph(subgraph_idx);
  return sg->execution_plan().size() == 1 &&
         CountXnnpackPartitions(interpreter, subgraph_idx) == 1;
}

std::vector<char> CreateSingleCastModel(
    const std::vector<int32_t>& shape, TensorType in_type, TensorType out_type,
    const std::vector<uint8_t>* const_input = nullptr,
    bool quantized_in = false, float in_scale = 0.25f, int64_t in_zp = 0) {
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
  flatbuffers::Offset<QuantizationParameters> in_quant = 0;
  if (quantized_in) {
    in_quant = CreateQuantizationParameters(
        builder, /*min=*/0, /*max=*/0, builder.CreateVector<float>({in_scale}),
        builder.CreateVector<int64_t>({in_zp}));
  }
  std::vector<flatbuffers::Offset<Tensor>> tensors = {
      CreateTensor(builder, builder.CreateVector(shape), in_type, in_buf_idx,
                   /*name=*/0, in_quant),
      CreateTensor(builder, builder.CreateVector(shape), out_type, 0),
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
  return FinishModel(builder, op_codes, {sg}, buffers);
}

uint16_t FloatToHalfBits(float v) {
  Eigen::half h(v);
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

float HalfBitsToFloat(uint16_t bits) {
  Eigen::half h;
  std::memcpy(&h, &bits, sizeof(bits));
  return static_cast<float>(h);
}

void ExpectFloatCloseOrSpecial(float actual, float expected, float tol = 0.0f) {
  if (std::isnan(expected)) {
    EXPECT_TRUE(std::isnan(actual));
  } else if (std::isinf(expected)) {
    EXPECT_TRUE(std::isinf(actual));
    EXPECT_EQ(std::signbit(actual), std::signbit(expected));
  } else if (expected == 0.0f) {
    EXPECT_EQ(actual, 0.0f);
    EXPECT_EQ(std::signbit(actual), std::signbit(expected));
  } else if (tol == 0.0f) {
    EXPECT_FLOAT_EQ(actual, expected);
  } else {
    EXPECT_NEAR(actual, expected, tol);
  }
}

TEST(CastTest, Float32ToFloat16EdgeValues) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  const std::vector<float> input = {
      0.0f,
      -0.0f,
      1.0f,
      -2.5f,
      3.1415926f,
      6.1035156e-5f,  // smallest normal FP16
      5.9604645e-8f,  // smallest subnormal FP16
      65504.0f,       // max finite FP16
      100000.0f,      // overflow to +inf
      -100000.0f,     // overflow to -inf
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };
  auto model = CreateSingleCastModel({static_cast<int32_t>(input.size())},
                                     TensorType_FLOAT32, TensorType_FLOAT16);
  auto delegate = MakeXnnpackDelegate();
  auto interp = BuildInterpreter(model, resolver, delegate.get());
  auto ref = BuildInterpreter(model, resolver, /*delegate=*/nullptr);
  ASSERT_NE(interp, nullptr);
  ASSERT_NE(ref, nullptr);
  EXPECT_TRUE(IsFullyDelegated(*interp));

  std::memcpy(interp->typed_input_tensor<float>(0), input.data(),
              input.size() * sizeof(float));
  std::memcpy(ref->typed_input_tensor<float>(0), input.data(),
              input.size() * sizeof(float));
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  ASSERT_EQ(ref->Invoke(), kTfLiteOk);

  const auto* out =
      reinterpret_cast<const uint16_t*>(interp->output_tensor(0)->data.raw);
  const auto* exp =
      reinterpret_cast<const uint16_t*>(ref->output_tensor(0)->data.raw);
  for (size_t i = 0; i < input.size(); ++i) {
    ExpectFloatCloseOrSpecial(HalfBitsToFloat(out[i]), HalfBitsToFloat(exp[i]));
  }
}

TEST(CastTest, Float16ToFloat32EdgeValues) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  const std::vector<uint16_t> input = {
      0x0000,  // +0.0
      0x8000,  // -0.0
      0x0001,  // smallest subnormal
      0x0400,  // smallest normal
      0x3C00,  // 1.0
      0xC200,  // -3.0
      0x7BFF,  // 65504.0
      0xFBFF,  // -65504.0
      0x7C00,  // +inf
      0xFC00,  // -inf
      0x7E00,  // qNaN
  };
  auto model = CreateSingleCastModel({static_cast<int32_t>(input.size())},
                                     TensorType_FLOAT16, TensorType_FLOAT32);
  auto delegate = MakeXnnpackDelegate();
  auto interp = BuildInterpreter(model, resolver, delegate.get());
  auto ref = BuildInterpreter(model, resolver, /*delegate=*/nullptr);
  ASSERT_NE(interp, nullptr);
  ASSERT_NE(ref, nullptr);
  EXPECT_TRUE(IsFullyDelegated(*interp));

  std::memcpy(interp->input_tensor(0)->data.raw, input.data(),
              input.size() * sizeof(uint16_t));
  std::memcpy(ref->input_tensor(0)->data.raw, input.data(),
              input.size() * sizeof(uint16_t));
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  ASSERT_EQ(ref->Invoke(), kTfLiteOk);

  const float* out = interp->typed_output_tensor<float>(0);
  const float* exp = ref->typed_output_tensor<float>(0);
  for (size_t i = 0; i < input.size(); ++i) {
    ExpectFloatCloseOrSpecial(out[i], exp[i]);
  }
}

TEST(CastTest, IdentityFloatCasts) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  {
    auto model =
        CreateSingleCastModel({2, 3}, TensorType_FLOAT32, TensorType_FLOAT32);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp));
    const std::vector<float> in = {-3.5f, -0.0f, 0.0f, 1.25f, 42.0f, 1e-6f};
    std::memcpy(interp->typed_input_tensor<float>(0), in.data(),
                in.size() * sizeof(float));
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    const float* out = interp->typed_output_tensor<float>(0);
    for (size_t i = 0; i < in.size(); ++i) {
      ExpectFloatCloseOrSpecial(out[i], in[i]);
    }
  }
  {
    auto model =
        CreateSingleCastModel({2, 3}, TensorType_FLOAT16, TensorType_FLOAT16);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp));
    const std::vector<uint16_t> in = {
        FloatToHalfBits(-3.5f), FloatToHalfBits(-0.0f), FloatToHalfBits(0.0f),
        FloatToHalfBits(1.25f), FloatToHalfBits(42.0f), FloatToHalfBits(0.5f),
    };
    std::memcpy(interp->input_tensor(0)->data.raw, in.data(),
                in.size() * sizeof(uint16_t));
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    const auto* out =
        reinterpret_cast<const uint16_t*>(interp->output_tensor(0)->data.raw);
    for (size_t i = 0; i < in.size(); ++i) {
      EXPECT_EQ(out[i], in[i]);
    }
  }
}

TEST(CastTest, ZeroDimScalarAndMultiDim) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  for (const std::vector<int32_t>& shape :
       std::vector<std::vector<int32_t>>{{}, {2, 3, 4, 5}}) {
    size_t num_elems = 1;
    for (int32_t d : shape) num_elems *= static_cast<size_t>(d);

    auto f32_to_f16 =
        CreateSingleCastModel(shape, TensorType_FLOAT32, TensorType_FLOAT16);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(f32_to_f16, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp));
    float* in_ptr = interp->typed_input_tensor<float>(0);
    for (size_t i = 0; i < num_elems; ++i) {
      in_ptr[i] = static_cast<float>(static_cast<int>(i) - 30) * 0.25f;
    }
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    const auto* out_h =
        reinterpret_cast<const uint16_t*>(interp->output_tensor(0)->data.raw);
    for (size_t i = 0; i < num_elems; ++i) {
      EXPECT_EQ(out_h[i], FloatToHalfBits(in_ptr[i]));
    }

    auto f16_to_f32 =
        CreateSingleCastModel(shape, TensorType_FLOAT16, TensorType_FLOAT32);
    auto delegate2 = MakeXnnpackDelegate();
    auto interp2 = BuildInterpreter(f16_to_f32, resolver, delegate2.get());
    ASSERT_NE(interp2, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp2));
    auto* in_h =
        reinterpret_cast<uint16_t*>(interp2->input_tensor(0)->data.raw);
    for (size_t i = 0; i < num_elems; ++i) {
      in_h[i] = FloatToHalfBits(static_cast<float>(i) * 0.5f - 10.0f);
    }
    ASSERT_EQ(interp2->Invoke(), kTfLiteOk);
    const float* out_f = interp2->typed_output_tensor<float>(0);
    for (size_t i = 0; i < num_elems; ++i) {
      EXPECT_FLOAT_EQ(out_f[i], HalfBitsToFloat(in_h[i]));
    }
  }
}

TEST(CastTest, DynamicShapeResize) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  auto model =
      CreateSingleCastModel({1, 4}, TensorType_FLOAT16, TensorType_FLOAT32);
  auto delegate = MakeXnnpackDelegate();
  auto interp = BuildInterpreter(model, resolver, delegate.get());
  ASSERT_NE(interp, nullptr);
  EXPECT_TRUE(IsFullyDelegated(*interp));

  ASSERT_EQ(interp->ResizeInputTensor(interp->inputs()[0], {3, 7}), kTfLiteOk);
  ASSERT_EQ(interp->AllocateTensors(), kTfLiteOk);
  auto* in = reinterpret_cast<uint16_t*>(interp->input_tensor(0)->data.raw);
  for (int i = 0; i < 21; ++i) {
    in[i] = FloatToHalfBits(static_cast<float>(i - 10) * 0.5f);
  }
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  const float* out = interp->typed_output_tensor<float>(0);
  for (int i = 0; i < 21; ++i) {
    EXPECT_FLOAT_EQ(out[i], HalfBitsToFloat(in[i]));
  }
}

TEST(CastTest, MixedPrecisionChainMergesAndForceFp16) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  // Build: ADD(F16) -> CAST(F16->F32) -> ABS(F32) -> CAST(F32->F16) -> NEG(F16)
  // Expect all 5 ops to merge into a single XNNPACK delegate kernel.
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<OperatorCode>> op_codes = {
      CreateOperatorCode(builder, BuiltinOperator_ADD),
      CreateOperatorCode(builder, BuiltinOperator_CAST),
      CreateOperatorCode(builder, BuiltinOperator_ABS),
      CreateOperatorCode(builder, BuiltinOperator_NEG),
  };
  std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBuffer(builder, builder.CreateVector<uint8_t>({})),
  };
  auto shape = builder.CreateVector<int32_t>({2, 8});
  std::vector<flatbuffers::Offset<Tensor>> tensors = {
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
      CreateTensor(builder, shape, TensorType_FLOAT32, 0),
      CreateTensor(builder, shape, TensorType_FLOAT32, 0),
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
  };
  std::vector<flatbuffers::Offset<Operator>> ops = {
      CreateOperator(builder, 0, builder.CreateVector<int32_t>({0, 1}),
                     builder.CreateVector<int32_t>({2}),
                     BuiltinOptions_AddOptions,
                     CreateAddOptions(builder).Union()),
      CreateOperator(
          builder, 1, builder.CreateVector<int32_t>({2}),
          builder.CreateVector<int32_t>({3}), BuiltinOptions_CastOptions,
          CreateCastOptions(builder, TensorType_FLOAT16, TensorType_FLOAT32)
              .Union()),
      CreateOperator(builder, 2, builder.CreateVector<int32_t>({3}),
                     builder.CreateVector<int32_t>({4})),
      CreateOperator(
          builder, 1, builder.CreateVector<int32_t>({4}),
          builder.CreateVector<int32_t>({5}), BuiltinOptions_CastOptions,
          CreateCastOptions(builder, TensorType_FLOAT32, TensorType_FLOAT16)
              .Union()),
      CreateOperator(builder, 3, builder.CreateVector<int32_t>({5}),
                     builder.CreateVector<int32_t>({6})),
  };
  auto sg = CreateSubGraph(builder, builder.CreateVector(tensors),
                           builder.CreateVector<int32_t>({0, 1}),
                           builder.CreateVector<int32_t>({6}),
                           builder.CreateVector(ops));
  auto model = FinishModel(builder, op_codes, {sg}, buffers);

  auto ref = BuildInterpreter(model, resolver, /*delegate=*/nullptr);
  ASSERT_NE(ref, nullptr);
  for (uint32_t flags :
       std::vector<uint32_t>{0, TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16}) {
    auto delegate = MakeXnnpackDelegate(flags);
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp));

    auto* a = reinterpret_cast<uint16_t*>(interp->input_tensor(0)->data.raw);
    auto* b = reinterpret_cast<uint16_t*>(interp->input_tensor(1)->data.raw);
    auto* ra = reinterpret_cast<uint16_t*>(ref->input_tensor(0)->data.raw);
    auto* rb = reinterpret_cast<uint16_t*>(ref->input_tensor(1)->data.raw);
    for (int i = 0; i < 16; ++i) {
      a[i] = ra[i] = FloatToHalfBits(static_cast<float>(i - 8) * 0.5f);
      b[i] = rb[i] = FloatToHalfBits(static_cast<float>(3 - i) * 0.25f);
    }
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    ASSERT_EQ(ref->Invoke(), kTfLiteOk);
    const auto* out =
        reinterpret_cast<const uint16_t*>(interp->output_tensor(0)->data.raw);
    const auto* exp =
        reinterpret_cast<const uint16_t*>(ref->output_tensor(0)->data.raw);
    for (int i = 0; i < 16; ++i) {
      EXPECT_NEAR(HalfBitsToFloat(out[i]), HalfBitsToFloat(exp[i]), 1e-2f);
    }
  }

  // Also test single-op F32->F16 and F16->F32 casts under FORCE_FP16.
  for (auto [in_t, out_t] : std::vector<std::pair<TensorType, TensorType>>{
           {TensorType_FLOAT32, TensorType_FLOAT16},
           {TensorType_FLOAT16, TensorType_FLOAT32},
           {TensorType_FLOAT32, TensorType_FLOAT32},
           {TensorType_FLOAT16, TensorType_FLOAT16}}) {
    auto single = CreateSingleCastModel({4}, in_t, out_t);
    auto delegate =
        MakeXnnpackDelegate(TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16);
    auto interp = BuildInterpreter(single, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_TRUE(IsFullyDelegated(*interp));
    if (in_t == TensorType_FLOAT32) {
      float* p = interp->typed_input_tensor<float>(0);
      p[0] = -2.0f;
      p[1] = 0.0f;
      p[2] = 1.5f;
      p[3] = 3.25f;
    } else {
      auto* p = reinterpret_cast<uint16_t*>(interp->input_tensor(0)->data.raw);
      p[0] = FloatToHalfBits(-2.0f);
      p[1] = FloatToHalfBits(0.0f);
      p[2] = FloatToHalfBits(1.5f);
      p[3] = FloatToHalfBits(3.25f);
    }
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
    const std::vector<float> expected = {-2.0f, 0.0f, 1.5f, 3.25f};
    for (int i = 0; i < 4; ++i) {
      float actual = (out_t == TensorType_FLOAT32)
                         ? interp->typed_output_tensor<float>(0)[i]
                         : HalfBitsToFloat(reinterpret_cast<const uint16_t*>(
                               interp->output_tensor(0)->data.raw)[i]);
      EXPECT_FLOAT_EQ(actual, expected[i]);
    }
  }
}

TEST(CastTest, RejectsConstantAndNonFloatCasts) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;

  // Constant MmapRo FP32 -> FP16 must stay non-delegated.
  const std::vector<float> const_f32 = {1.0f, -2.0f, 3.0f, 4.0f};
  const auto* const_f32_bytes =
      reinterpret_cast<const uint8_t*>(const_f32.data());
  const std::vector<uint8_t> const_bytes(
      const_f32_bytes, const_f32_bytes + const_f32.size() * sizeof(float));
  {
    auto model = CreateSingleCastModel({4}, TensorType_FLOAT32,
                                       TensorType_FLOAT16, &const_bytes);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_EQ(CountXnnpackPartitions(*interp), 0);
    ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  }

  // PersistentRo FP32 -> FP16 must stay non-delegated.
  {
    auto model =
        CreateSingleCastModel({4}, TensorType_FLOAT32, TensorType_FLOAT16);
    auto fb =
        FlatBufferModel::VerifyAndBuildFromBuffer(model.data(), model.size());
    ASSERT_NE(fb, nullptr);
    std::unique_ptr<Interpreter> interp;
    ASSERT_EQ(InterpreterBuilder(*fb, resolver)(&interp), kTfLiteOk);
    ASSERT_NE(interp, nullptr);
    interp->input_tensor(0)->allocation_type = kTfLitePersistentRo;
    auto delegate = MakeXnnpackDelegate();
    ASSERT_EQ(interp->ModifyGraphWithDelegate(delegate.get()), kTfLiteOk);
    EXPECT_EQ(CountXnnpackPartitions(*interp), 0);
  }

  // Non-float casts (INT32, INT8, UINT8, BOOL, INT64, FLOAT64, BFLOAT16) must
  // stay non-delegated.
  struct Case {
    TensorType in_type;
    TensorType out_type;
    bool quantized;
  };
  const std::vector<Case> cases = {
      {TensorType_INT32, TensorType_FLOAT32, false},
      {TensorType_FLOAT32, TensorType_INT32, false},
      {TensorType_INT8, TensorType_FLOAT32, false},
      {TensorType_INT8, TensorType_FLOAT32, true},
      {TensorType_UINT8, TensorType_FLOAT32, true},
      {TensorType_BOOL, TensorType_FLOAT32, false},
      {TensorType_FLOAT32, TensorType_BOOL, false},
      {TensorType_INT64, TensorType_FLOAT32, false},
      {TensorType_FLOAT64, TensorType_FLOAT32, false},
      {TensorType_BFLOAT16, TensorType_FLOAT32, false},
      {TensorType_FLOAT32, TensorType_BFLOAT16, false},
  };
  for (const Case& c : cases) {
    auto model = CreateSingleCastModel({4}, c.in_type, c.out_type,
                                       /*const_input=*/nullptr, c.quantized);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_EQ(CountXnnpackPartitions(*interp), 0);
  }

  // Rank exceeding XNN_MAX_TENSOR_DIMS must stay non-delegated.
  {
    auto model = CreateSingleCastModel({1, 1, 1, 1, 1, 1, 1},
                                       TensorType_FLOAT32, TensorType_FLOAT16);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_EQ(CountXnnpackPartitions(*interp), 0);
  }

  // Quasi-static input (DEQUANTIZE of static INT8 weight -> CAST F32->F16)
  // must not delegate the CAST node.
  {
    flatbuffers::FlatBufferBuilder builder;
    std::vector<flatbuffers::Offset<OperatorCode>> op_codes = {
        CreateOperatorCode(builder, BuiltinOperator_DEQUANTIZE),
        CreateOperatorCode(builder, BuiltinOperator_CAST),
    };
    const std::vector<uint8_t> weight_bytes = {1, 2, 3, 4};
    std::vector<flatbuffers::Offset<Buffer>> buffers = {
        CreateBuffer(builder, builder.CreateVector<uint8_t>({})),
        CreateBuffer(builder, builder.CreateVector(weight_bytes)),
    };
    auto quant = CreateQuantizationParameters(
        builder, 0, 0, builder.CreateVector<float>({0.5f}),
        builder.CreateVector<int64_t>({0}));
    auto shape = builder.CreateVector<int32_t>({4});
    std::vector<flatbuffers::Offset<Tensor>> tensors = {
        CreateTensor(builder, shape, TensorType_INT8, 1, 0, quant),
        CreateTensor(builder, shape, TensorType_FLOAT32, 0),
        CreateTensor(builder, shape, TensorType_FLOAT16, 0),
    };
    std::vector<flatbuffers::Offset<Operator>> ops = {
        CreateOperator(builder, 0, builder.CreateVector<int32_t>({0}),
                       builder.CreateVector<int32_t>({1})),
        CreateOperator(
            builder, 1, builder.CreateVector<int32_t>({1}),
            builder.CreateVector<int32_t>({2}), BuiltinOptions_CastOptions,
            CreateCastOptions(builder, TensorType_FLOAT32, TensorType_FLOAT16)
                .Union()),
    };
    auto sg = CreateSubGraph(builder, builder.CreateVector(tensors),
                             builder.CreateVector<int32_t>({}),
                             builder.CreateVector<int32_t>({2}),
                             builder.CreateVector(ops));
    auto model = FinishModel(builder, op_codes, {sg}, buffers);
    auto delegate = MakeXnnpackDelegate();
    auto interp = BuildInterpreter(model, resolver, delegate.get());
    ASSERT_NE(interp, nullptr);
    EXPECT_EQ(CountXnnpackPartitions(*interp), 0);
  }
}

TEST(CastTest, RejectsOptionalTensorIndices) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  for (const auto [in_idx, out_idx] : std::vector<std::pair<int32_t, int32_t>>{
           {kTfLiteOptionalTensor, 0}, {0, kTfLiteOptionalTensor}}) {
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
            builder, 0, builder.CreateVector<int32_t>({in_idx}),
            builder.CreateVector<int32_t>({out_idx}),
            BuiltinOptions_CastOptions,
            CreateCastOptions(builder, TensorType_FLOAT32, TensorType_FLOAT32)
                .Union()),
    };
    auto sg_inputs = in_idx >= 0 ? builder.CreateVector<int32_t>({in_idx})
                                 : builder.CreateVector<int32_t>({});
    auto sg_outputs = out_idx >= 0 ? builder.CreateVector<int32_t>({out_idx})
                                   : builder.CreateVector<int32_t>({});
    auto sg = CreateSubGraph(builder, builder.CreateVector(tensors), sg_inputs,
                             sg_outputs, builder.CreateVector(ops));
    auto model = FinishModel(builder, op_codes, {sg}, buffers);

    auto fb =
        FlatBufferModel::VerifyAndBuildFromBuffer(model.data(), model.size());
    ASSERT_NE(fb, nullptr);
    std::unique_ptr<Interpreter> interp;
    ASSERT_EQ(InterpreterBuilder(*fb, resolver)(&interp), kTfLiteOk);
    ASSERT_NE(interp, nullptr);
    auto delegate = MakeXnnpackDelegate();
    const TfLiteStatus delegate_status =
        interp->ModifyGraphWithDelegate(delegate.get());
    EXPECT_EQ(CountXnnpackPartitions(*interp), 0);
    if (delegate_status == kTfLiteOk) {
      EXPECT_EQ(interp->AllocateTensors(), kTfLiteError);
    }
  }
}

TEST(CastTest, DequantizeInt4ToFloat16ThenCastToFloat32NotCorrupted) {
  // Regression test: TFLite's built-in DEQUANTIZE Prepare() unconditionally
  // overwrites output->type = kTfLiteFloat32. When a non-delegated
  // DEQUANTIZE(INT4 -> FLOAT16) feeds CAST(FLOAT16 -> FLOAT32), XNNPACK must
  // not delegate the CAST against the stale pre-Prepare FLOAT16 type, while
  // downstream FP32 ops after CAST can still be delegated.
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<OperatorCode>> op_codes = {
      CreateOperatorCode(builder, BuiltinOperator_DEQUANTIZE),
      CreateOperatorCode(builder, BuiltinOperator_CAST),
      CreateOperatorCode(builder, BuiltinOperator_ABS),
      CreateOperatorCode(builder, BuiltinOperator_QUANTIZE),
  };
  std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBuffer(builder, builder.CreateVector<uint8_t>({})),
  };
  auto quant_in = CreateQuantizationParameters(
      builder, 0, 0, builder.CreateVector<float>({0.375f}),
      builder.CreateVector<int64_t>({0}));
  auto quant_out = CreateQuantizationParameters(
      builder, 0, 0, builder.CreateVector<float>({0.375f}),
      builder.CreateVector<int64_t>({0}));
  auto shape = builder.CreateVector<int32_t>({2, 4});
  std::vector<flatbuffers::Offset<Tensor>> tensors = {
      // t0: INT4 input (8 elements packed into 4 bytes)
      CreateTensor(builder, shape, TensorType_INT4, 0, 0, quant_in),
      // t1: declared FLOAT16 in flatbuffer; overwritten to FLOAT32 by
      // TFLite dequantize::Prepare()
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
      // t2: FLOAT32 output of CAST
      CreateTensor(builder, shape, TensorType_FLOAT32, 0),
      // t3: FLOAT32 output of ABS (delegable downstream op)
      CreateTensor(builder, shape, TensorType_FLOAT32, 0),
      // t4: INT4 output of QUANTIZE
      CreateTensor(builder, shape, TensorType_INT4, 0, 0, quant_out),
  };
  std::vector<flatbuffers::Offset<Operator>> ops = {
      CreateOperator(builder, 0, builder.CreateVector<int32_t>({0}),
                     builder.CreateVector<int32_t>({1})),
      CreateOperator(
          builder, 1, builder.CreateVector<int32_t>({1}),
          builder.CreateVector<int32_t>({2}), BuiltinOptions_CastOptions,
          CreateCastOptions(builder, TensorType_FLOAT16, TensorType_FLOAT32)
              .Union()),
      CreateOperator(builder, 2, builder.CreateVector<int32_t>({2}),
                     builder.CreateVector<int32_t>({3})),
      CreateOperator(builder, 3, builder.CreateVector<int32_t>({3}),
                     builder.CreateVector<int32_t>({4})),
  };
  auto sg = CreateSubGraph(builder, builder.CreateVector(tensors),
                           builder.CreateVector<int32_t>({0}),
                           builder.CreateVector<int32_t>({3, 4}),
                           builder.CreateVector(ops));
  auto model = FinishModel(builder, op_codes, {sg}, buffers);

  auto delegate = MakeXnnpackDelegate();
  auto interp = BuildInterpreter(model, resolver, delegate.get());
  auto ref = BuildInterpreter(model, resolver, /*delegate=*/nullptr);
  ASSERT_NE(interp, nullptr);
  ASSERT_NE(ref, nullptr);
  // DEQUANTIZE, CAST, and QUANTIZE(INT4) stay on TFLite; ABS is delegated.
  EXPECT_EQ(CountXnnpackPartitions(*interp), 1);

  // Pack signed 4-bit values: [-1, 0, 1, -2, 3, -4, 5, -7] (low nibble first).
  const std::vector<uint8_t> packed_i4 = {0x0F, 0xE1, 0xC3, 0x95};
  ASSERT_EQ(interp->input_tensor(0)->bytes, packed_i4.size());
  std::memcpy(interp->input_tensor(0)->data.raw, packed_i4.data(),
              packed_i4.size());
  std::memcpy(ref->input_tensor(0)->data.raw, packed_i4.data(),
              packed_i4.size());
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  ASSERT_EQ(ref->Invoke(), kTfLiteOk);

  const float* out_f32 = interp->typed_output_tensor<float>(0);
  const float* exp_f32 = ref->typed_output_tensor<float>(0);
  for (int i = 0; i < 8; ++i) {
    EXPECT_FALSE(std::isnan(out_f32[i]));
    EXPECT_FLOAT_EQ(out_f32[i], exp_f32[i]);
  }
  const uint8_t* out_i4 = interp->output_tensor(1)->data.uint8;
  const uint8_t* exp_i4 = ref->output_tensor(1)->data.uint8;
  for (size_t i = 0; i < packed_i4.size(); ++i) {
    EXPECT_EQ(out_i4[i], exp_i4[i]);
  }
}

TEST(CastTest, DequantizeInt4ToFloat16TransitiveConsumerNotDelegated) {
  // Non-delegated DEQUANTIZE(INT4 -> FLOAT16) -> GATHER(FLOAT16 -> FLOAT16) ->
  // CAST(FLOAT16 -> FLOAT32). GATHER::Prepare() propagates input->type
  // (FLOAT32), so CAST must also stay non-delegated.
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<OperatorCode>> op_codes = {
      CreateOperatorCode(builder, BuiltinOperator_DEQUANTIZE),
      CreateOperatorCode(builder, BuiltinOperator_GATHER),
      CreateOperatorCode(builder, BuiltinOperator_CAST),
  };
  const std::vector<int32_t> indices = {1, 0};
  std::vector<uint8_t> idx_bytes(indices.size() * sizeof(int32_t));
  for (size_t i = 0; i < indices.size(); ++i) {
    std::memcpy(&idx_bytes[i * sizeof(int32_t)], &indices[i], sizeof(int32_t));
  }
  std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBuffer(builder, builder.CreateVector<uint8_t>({})),
      CreateBuffer(builder, builder.CreateVector(idx_bytes)),
  };
  auto quant_in = CreateQuantizationParameters(
      builder, 0, 0, builder.CreateVector<float>({0.5f}),
      builder.CreateVector<int64_t>({0}));
  auto shape = builder.CreateVector<int32_t>({2, 4});
  auto idx_shape = builder.CreateVector<int32_t>({2});
  std::vector<flatbuffers::Offset<Tensor>> tensors = {
      CreateTensor(builder, shape, TensorType_INT4, 0, 0, quant_in),
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
      CreateTensor(builder, idx_shape, TensorType_INT32, 1),
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
      CreateTensor(builder, shape, TensorType_FLOAT32, 0),
  };
  std::vector<flatbuffers::Offset<Operator>> ops = {
      CreateOperator(builder, 0, builder.CreateVector<int32_t>({0}),
                     builder.CreateVector<int32_t>({1})),
      CreateOperator(builder, 1, builder.CreateVector<int32_t>({1, 2}),
                     builder.CreateVector<int32_t>({3}),
                     BuiltinOptions_GatherOptions,
                     CreateGatherOptions(builder, /*axis=*/0).Union()),
      CreateOperator(
          builder, 2, builder.CreateVector<int32_t>({3}),
          builder.CreateVector<int32_t>({4}), BuiltinOptions_CastOptions,
          CreateCastOptions(builder, TensorType_FLOAT16, TensorType_FLOAT32)
              .Union()),
  };
  auto sg = CreateSubGraph(builder, builder.CreateVector(tensors),
                           builder.CreateVector<int32_t>({0}),
                           builder.CreateVector<int32_t>({4}),
                           builder.CreateVector(ops));
  auto model = FinishModel(builder, op_codes, {sg}, buffers);

  auto delegate = MakeXnnpackDelegate();
  auto interp = BuildInterpreter(model, resolver, delegate.get());
  auto ref = BuildInterpreter(model, resolver, /*delegate=*/nullptr);
  ASSERT_NE(interp, nullptr);
  ASSERT_NE(ref, nullptr);
  EXPECT_EQ(CountXnnpackPartitions(*interp), 0);

  const std::vector<uint8_t> packed_i4 = {0x12, 0x34, 0xF5, 0xE6};
  std::memcpy(interp->input_tensor(0)->data.raw, packed_i4.data(),
              packed_i4.size());
  std::memcpy(ref->input_tensor(0)->data.raw, packed_i4.data(),
              packed_i4.size());
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  ASSERT_EQ(ref->Invoke(), kTfLiteOk);

  const float* out = interp->typed_output_tensor<float>(0);
  const float* exp = ref->typed_output_tensor<float>(0);
  for (int i = 0; i < 8; ++i) {
    EXPECT_FLOAT_EQ(out[i], exp[i]);
  }
}

TEST(CastTest, DequantizeInt8ToFloat16ThenCastToFloat32Merges) {
  // Delegated DEQUANTIZE(INT8 -> FLOAT16) does not run TFLite's
  // dequantize::Prepare(), so DEQUANTIZE + CAST should merge into a single
  // XNNPACK partition.
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  flatbuffers::FlatBufferBuilder builder;
  std::vector<flatbuffers::Offset<OperatorCode>> op_codes = {
      CreateOperatorCode(builder, BuiltinOperator_DEQUANTIZE),
      CreateOperatorCode(builder, BuiltinOperator_CAST),
  };
  std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBuffer(builder, builder.CreateVector<uint8_t>({})),
  };
  auto quant_in = CreateQuantizationParameters(
      builder, 0, 0, builder.CreateVector<float>({0.25f}),
      builder.CreateVector<int64_t>({0}));
  auto shape = builder.CreateVector<int32_t>({8});
  std::vector<flatbuffers::Offset<Tensor>> tensors = {
      CreateTensor(builder, shape, TensorType_INT8, 0, 0, quant_in),
      CreateTensor(builder, shape, TensorType_FLOAT16, 0),
      CreateTensor(builder, shape, TensorType_FLOAT32, 0),
  };
  std::vector<flatbuffers::Offset<Operator>> ops = {
      CreateOperator(builder, 0, builder.CreateVector<int32_t>({0}),
                     builder.CreateVector<int32_t>({1})),
      CreateOperator(
          builder, 1, builder.CreateVector<int32_t>({1}),
          builder.CreateVector<int32_t>({2}), BuiltinOptions_CastOptions,
          CreateCastOptions(builder, TensorType_FLOAT16, TensorType_FLOAT32)
              .Union()),
  };
  auto sg = CreateSubGraph(builder, builder.CreateVector(tensors),
                           builder.CreateVector<int32_t>({0}),
                           builder.CreateVector<int32_t>({2}),
                           builder.CreateVector(ops));
  auto model = FinishModel(builder, op_codes, {sg}, buffers);

  auto delegate = MakeXnnpackDelegate();
  auto interp = BuildInterpreter(model, resolver, delegate.get());
  auto ref = BuildInterpreter(model, resolver, /*delegate=*/nullptr);
  ASSERT_NE(interp, nullptr);
  ASSERT_NE(ref, nullptr);
  EXPECT_TRUE(IsFullyDelegated(*interp));

  const std::vector<int8_t> input = {-12, -3, -1, 0, 1, 2, 7, 15};
  std::memcpy(interp->typed_input_tensor<int8_t>(0), input.data(),
              input.size());
  std::memcpy(ref->typed_input_tensor<int8_t>(0), input.data(), input.size());
  ASSERT_EQ(interp->Invoke(), kTfLiteOk);
  ASSERT_EQ(ref->Invoke(), kTfLiteOk);

  const float* out = interp->typed_output_tensor<float>(0);
  const float* exp = ref->typed_output_tensor<float>(0);
  for (size_t i = 0; i < input.size(); ++i) {
    EXPECT_NEAR(out[i], exp[i], 1e-2f);
  }
}

void VerifyPrepareDetectsExternalTypeMutation(bool mutate_output,
                                              TfLiteType mutated_type) {
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  auto model =
      CreateSingleCastModel({4}, TensorType_FLOAT16, TensorType_FLOAT32);
  auto fb =
      FlatBufferModel::VerifyAndBuildFromBuffer(model.data(), model.size());
  ASSERT_NE(fb, nullptr);
  std::unique_ptr<Interpreter> interp;
  ASSERT_EQ(InterpreterBuilder(*fb, resolver)(&interp), kTfLiteOk);
  ASSERT_NE(interp, nullptr);
  auto delegate = MakeXnnpackDelegate();
  ASSERT_EQ(interp->ModifyGraphWithDelegate(delegate.get()), kTfLiteOk);
  ASSERT_TRUE(IsFullyDelegated(*interp));
  // Simulate an external tensor's type mutating after SubgraphInit has compiled
  // the XNNPACK runtime.
  TfLiteTensor* tensor =
      mutate_output ? interp->output_tensor(0) : interp->input_tensor(0);
  tensor->type = mutated_type;
  EXPECT_EQ(interp->AllocateTensors(), kTfLiteError);
}

TEST(CastTest, ExternalInputTypeMutationDetectedInPrepare) {
  VerifyPrepareDetectsExternalTypeMutation(/*mutate_output=*/false,
                                           kTfLiteFloat32);
}

TEST(CastTest, ExternalOutputTypeMutationDetectedInPrepare) {
  VerifyPrepareDetectsExternalTypeMutation(/*mutate_output=*/true,
                                           kTfLiteFloat16);
}

}  // namespace
}  // namespace xnnpack
}  // namespace tflite
