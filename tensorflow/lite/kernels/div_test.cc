/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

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
#include <stdint.h>

#include <limits>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/kernels/test_util.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace tflite {
namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::IsNan;

class BaseDivOpModel : public SingleOpModel {
 public:
  BaseDivOpModel(const TensorData& input1, const TensorData& input2,
                 const TensorData& output,
                 ActivationFunctionType activation_type) {
    input1_ = AddInput(input1);
    input2_ = AddInput(input2);
    output_ = AddOutput(output);
    SetBuiltinOp(BuiltinOperator_DIV, BuiltinOptions_DivOptions,
                 CreateDivOptions(builder_, activation_type).Union());
    BuildInterpreter({GetShape(input1_), GetShape(input2_)});
  }

  int input1() { return input1_; }
  int input2() { return input2_; }

 protected:
  int input1_;
  int input2_;
  int output_;
};

template <typename T>
class DivOpModel : public BaseDivOpModel {
 public:
  using BaseDivOpModel::BaseDivOpModel;

  std::vector<T> GetOutput() { return ExtractVector<T>(output_); }
};

template <typename T>
class FloatDivTest : public ::testing::Test {};

using FloatDivTestTypes = ::testing::Types<float, half, Eigen::bfloat16>;
TYPED_TEST_SUITE(FloatDivTest, FloatDivTestTypes);

class IntegerDivOpModel : public BaseDivOpModel {
 public:
  using BaseDivOpModel::BaseDivOpModel;

  std::vector<int32_t> GetOutput() { return ExtractVector<int32_t>(output_); }
};

class QuantizedDivOpModel : public BaseDivOpModel {
 public:
  using BaseDivOpModel::BaseDivOpModel;

  template <typename integer_dtype>
  std::vector<float> GetDequantizedOutput() {
    return Dequantize<integer_dtype>(ExtractVector<integer_dtype>(output_),
                                     GetScale(output_), GetZeroPoint(output_));
  }
};

// For quantized Div, the error shouldn't exceed (2*step + step^2).
inline float GetTolerance(int min, int max) {
  const float kQuantizedStep = (max - min) / 255.0f;
  const float kQuantizedTolerance =
      2.0f * kQuantizedStep + kQuantizedStep * kQuantizedStep;
  return kQuantizedTolerance;
}

TYPED_TEST(FloatDivTest, NoActivationInplaceInput0) {
  using T = TypeParam;
  DivOpModel<T> m({GetTensorType<T>(), {1, 2, 2, 1}},
                  {GetTensorType<T>(), {1, 2, 2, 1}}, {GetTensorType<T>(), {}},
                  ActivationFunctionType_NONE);
  m.template PopulateTensor<T>(m.input1(), {-0.2, 0.2, -1.2, 0.8});
  m.template PopulateTensor<T>(m.input2(), {0.5, 0.2, -1.5, 0.5});
  const int kInplaceInputTensorIdx = 0;
  const int kInplaceOutputTensorIdx = 0;
  const TfLiteTensor* input_tensor = m.GetInputTensor(kInplaceInputTensorIdx);
  TfLiteTensor* output_tensor = m.GetOutputTensor(kInplaceOutputTensorIdx);
  output_tensor->data.data = input_tensor->data.data;
  TFLITE_INVOKE_AND_CHECK(T, &m);
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(
                  {-0.4, 1.0, 0.8, 1.6},
                  static_cast<float>(NumericLimits<T>::epsilon() * 10))));
  EXPECT_EQ(output_tensor->data.data, input_tensor->data.data);
}

TYPED_TEST(FloatDivTest, NoActivationInplaceInput1) {
  using T = TypeParam;
  DivOpModel<T> m({GetTensorType<T>(), {1, 2, 2, 1}},
                  {GetTensorType<T>(), {1, 2, 2, 1}}, {GetTensorType<T>(), {}},
                  ActivationFunctionType_NONE);
  m.template PopulateTensor<T>(m.input1(), {-0.2, 0.2, -1.2, 0.8});
  m.template PopulateTensor<T>(m.input2(), {0.5, 0.2, -1.5, 0.5});
  const int kInplaceInputTensorIdx = 1;
  const int kInplaceOutputTensorIdx = 0;
  const TfLiteTensor* input_tensor = m.GetInputTensor(kInplaceInputTensorIdx);
  TfLiteTensor* output_tensor = m.GetOutputTensor(kInplaceOutputTensorIdx);
  output_tensor->data.data = input_tensor->data.data;
  TFLITE_INVOKE_AND_CHECK(T, &m);
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(
                  {-0.4, 1.0, 0.8, 1.6},
                  static_cast<float>(NumericLimits<T>::epsilon() * 10))));
  EXPECT_EQ(output_tensor->data.data, input_tensor->data.data);
}

TYPED_TEST(FloatDivTest, NoActivation) {
  using T = TypeParam;
  DivOpModel<T> m({GetTensorType<T>(), {1, 2, 2, 1}},
                  {GetTensorType<T>(), {1, 2, 2, 1}}, {GetTensorType<T>(), {}},
                  ActivationFunctionType_NONE);
  m.template PopulateTensor<T>(m.input1(), {-0.2, 0.2, -1.2, 0.8});
  m.template PopulateTensor<T>(m.input2(), {0.5, 0.2, -1.5, 0.5});
  TFLITE_INVOKE_AND_CHECK(T, &m);
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(
                  {-0.4, 1.0, 0.8, 1.6},
                  static_cast<float>(NumericLimits<T>::epsilon() * 10))));
}

TYPED_TEST(FloatDivTest, ActivationRELU_N1_TO_1) {
  using T = TypeParam;
  DivOpModel<T> m({GetTensorType<T>(), {1, 2, 2, 1}},
                  {GetTensorType<T>(), {1, 2, 2, 1}}, {GetTensorType<T>(), {}},
                  ActivationFunctionType_RELU_N1_TO_1);
  m.template PopulateTensor<T>(m.input1(), {-0.2, 0.2, -1.2, 0.8});
  m.template PopulateTensor<T>(m.input2(), {0.1, 0.2, -1.5, 0.5});
  TFLITE_INVOKE_AND_CHECK(T, &m);
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(
                  {-1.0, 1.0, 0.8, 1.0},
                  static_cast<float>(NumericLimits<T>::epsilon() * 10))));
}

TYPED_TEST(FloatDivTest, VariousInputShapes) {
  using T = TypeParam;
  std::vector<std::vector<int>> test_shapes = {
      {6}, {2, 3}, {2, 1, 3}, {1, 3, 1, 2}};
  for (int i = 0; i < test_shapes.size(); ++i) {
    DivOpModel<T> m({GetTensorType<T>(), test_shapes[i]},
                    {GetTensorType<T>(), test_shapes[i]},
                    {GetTensorType<T>(), {}}, ActivationFunctionType_NONE);
    m.template PopulateTensor<T>(m.input1(), {-2.0, 0.2, 0.3, 0.8, 1.1, -2.0});
    m.template PopulateTensor<T>(m.input2(), {0.1, 0.2, 0.6, 0.5, -1.1, -0.1});
    TFLITE_INVOKE_AND_CHECK(T, &m);
    EXPECT_THAT(m.GetOutput(),
                ElementsAreArray(ArrayFloatNear(
                    {-20.0, 1.0, 0.5, 1.6, -1.0, 20.0},
                    static_cast<float>(NumericLimits<T>::epsilon() * 10))))
        << "With shape number " << i;
  }
}

TYPED_TEST(FloatDivTest, WithBroadcast) {
  using T = TypeParam;
  std::vector<std::vector<int>> test_shapes = {
      {8}, {2, 4}, {2, 1, 4}, {1, 2, 2, 2}};
  for (int i = 0; i < test_shapes.size(); ++i) {
    DivOpModel<T> m({GetTensorType<T>(), test_shapes[i]},
                    {GetTensorType<T>(), {}},  // always a scalar
                    {GetTensorType<T>(), {}}, ActivationFunctionType_NONE);
    m.template PopulateTensor<T>(
        m.input1(), {-0.2, 0.2, 0.07, 0.08, 0.11, -0.123, -0.32, 0.54});
    m.template PopulateTensor<T>(m.input2(), {0.1});
    TFLITE_INVOKE_AND_CHECK(T, &m);
    EXPECT_THAT(m.GetOutput(),
                ElementsAreArray(ArrayFloatNear(
                    {-2.0, 2.0, 0.7, 0.8, 1.1, -1.23, -3.2, 5.4},
                    static_cast<float>(NumericLimits<T>::epsilon() * 10))))
        << "With shape number " << i;
  }
}

TYPED_TEST(FloatDivTest, WithBroadcast5D) {
  using T = TypeParam;
  std::vector<std::vector<int>> test_shapes = {{1, 2, 1, 2, 2}};
  for (int i = 0; i < test_shapes.size(); ++i) {
    DivOpModel<T> m({GetTensorType<T>(), test_shapes[i]},
                    {GetTensorType<T>(), {}},  // always a scalar
                    {GetTensorType<T>(), {}}, ActivationFunctionType_NONE);
    m.template PopulateTensor<T>(
        m.input1(), {-0.2, 0.2, 0.07, 0.08, 0.11, -0.123, -0.32, 0.54});
    m.template PopulateTensor<T>(m.input2(), {0.1});
    TFLITE_INVOKE_AND_CHECK(T, &m);
    EXPECT_THAT(m.GetOutput(),
                ElementsAreArray(ArrayFloatNear(
                    {-2.0, 2.0, 0.7, 0.8, 1.1, -1.23, -3.2, 5.4},
                    static_cast<float>(NumericLimits<T>::epsilon() * 10))))
        << "With shape number " << i;
  }
}

TYPED_TEST(FloatDivTest, WithBroadcast6D) {
  using T = TypeParam;
  DivOpModel<T> m({GetTensorType<T>(), {1, 2, 1, 1, 2, 2}},
                  {GetTensorType<T>(), {1, 1, 2}}, {GetTensorType<T>(), {}},
                  ActivationFunctionType_NONE);
  m.template PopulateTensor<T>(m.input1(), {2, 6, 4, 12, 6, 18, 8, 24});
  m.template PopulateTensor<T>(m.input2(), {2, 3});
  TFLITE_INVOKE_AND_CHECK(T, &m);
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(
                  {1, 2, 2, 4, 3, 6, 4, 8},
                  static_cast<float>(NumericLimits<T>::epsilon() * 10))));
}

// Regression tests for https://github.com/google-ai-edge/LiteRT/issues/9021:
// float division by zero must produce IEEE-754 infinities (as in TF) instead
// of being clamped to -/+FLT_MAX when no bounded activation is fused.
constexpr float kInf = std::numeric_limits<float>::infinity();

TEST(FloatDivByZeroTest, NoActivationReturnsInfinity) {
  DivOpModel<float> m({TensorType_FLOAT32, {1, 2, 2, 1}},
                      {TensorType_FLOAT32, {1, 2, 2, 1}},
                      {TensorType_FLOAT32, {}}, ActivationFunctionType_NONE);
  m.PopulateTensor<float>(m.input1(), {1.0f, 2.0f, -3.0f, 4.0f});
  m.PopulateTensor<float>(m.input2(), {0.0f, 0.0f, 0.0f, -0.0f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(), ElementsAre(kInf, kInf, -kInf, -kInf));
}

TEST(FloatDivByZeroTest, BroadcastNoActivationReturnsInfinity) {
  // Exact reproduction from the issue: [[1], [2]] / [[0]].
  DivOpModel<float> m({TensorType_FLOAT32, {2, 1}},
                      {TensorType_FLOAT32, {1, 1}}, {TensorType_FLOAT32, {}},
                      ActivationFunctionType_NONE);
  m.PopulateTensor<float>(m.input1(), {1.0f, 2.0f});
  m.PopulateTensor<float>(m.input2(), {0.0f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(), ElementsAre(kInf, kInf));
}

TEST(FloatDivByZeroTest, ZeroByZeroReturnsNan) {
  DivOpModel<float> m({TensorType_FLOAT32, {2}}, {TensorType_FLOAT32, {2}},
                      {TensorType_FLOAT32, {}}, ActivationFunctionType_NONE);
  m.PopulateTensor<float>(m.input1(), {0.0f, 1.0f});
  m.PopulateTensor<float>(m.input2(), {0.0f, 0.0f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(), ElementsAre(IsNan(), kInf));
}

TEST(FloatDivByZeroTest, ReluKeepsPositiveInfinity) {
  DivOpModel<float> m({TensorType_FLOAT32, {2}}, {TensorType_FLOAT32, {1}},
                      {TensorType_FLOAT32, {}}, ActivationFunctionType_RELU);
  m.PopulateTensor<float>(m.input1(), {1.0f, -1.0f});
  m.PopulateTensor<float>(m.input2(), {0.0f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(), ElementsAre(kInf, 0.0f));
}

TEST(FloatDivByZeroTest, BoundedActivationsStillClamp) {
  DivOpModel<float> relu6({TensorType_FLOAT32, {2}}, {TensorType_FLOAT32, {1}},
                          {TensorType_FLOAT32, {}},
                          ActivationFunctionType_RELU6);
  relu6.PopulateTensor<float>(relu6.input1(), {1.0f, -1.0f});
  relu6.PopulateTensor<float>(relu6.input2(), {0.0f});
  ASSERT_EQ(relu6.Invoke(), kTfLiteOk);
  EXPECT_THAT(relu6.GetOutput(), ElementsAre(6.0f, 0.0f));

  DivOpModel<float> relu_n1_to_1(
      {TensorType_FLOAT32, {2}}, {TensorType_FLOAT32, {1}},
      {TensorType_FLOAT32, {}}, ActivationFunctionType_RELU_N1_TO_1);
  relu_n1_to_1.PopulateTensor<float>(relu_n1_to_1.input1(), {1.0f, -1.0f});
  relu_n1_to_1.PopulateTensor<float>(relu_n1_to_1.input2(), {0.0f});
  ASSERT_EQ(relu_n1_to_1.Invoke(), kTfLiteOk);
  EXPECT_THAT(relu_n1_to_1.GetOutput(), ElementsAre(1.0f, -1.0f));
}

TEST(FloatDivByZeroTest, LargeFiniteResultsAreNotAffected) {
  const float kMax = std::numeric_limits<float>::max();
  DivOpModel<float> m({TensorType_FLOAT32, {3}}, {TensorType_FLOAT32, {3}},
                      {TensorType_FLOAT32, {}}, ActivationFunctionType_NONE);
  m.PopulateTensor<float>(m.input1(), {kMax, -kMax, kMax});
  m.PopulateTensor<float>(m.input2(), {1.0f, 1.0f, 0.5f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  // FLT_MAX / 0.5 overflows to +inf per IEEE-754.
  EXPECT_THAT(m.GetOutput(), ElementsAre(kMax, -kMax, kInf));
}

TEST(IntegerDivOpTest, NoActivation) {
  IntegerDivOpModel m({TensorType_INT32, {1, 2, 2, 1}},
                      {TensorType_INT32, {1, 2, 2, 1}}, {TensorType_INT32, {}},
                      ActivationFunctionType_NONE);
  m.PopulateTensor<int32_t>(m.input1(), {-2, 2, -15, 8});
  m.PopulateTensor<int32_t>(m.input2(), {5, -2, -3, 5});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(), ElementsAreArray({0, -1, 5, 1}));
}

TEST(IntegerDivOpTest, ActivationRELU_N1_TO_1) {
  IntegerDivOpModel m({TensorType_INT32, {1, 2, 2, 1}},
                      {TensorType_INT32, {1, 2, 2, 1}}, {TensorType_INT32, {}},
                      ActivationFunctionType_RELU_N1_TO_1);
  m.PopulateTensor<int32_t>(m.input1(), {-2, 2, -12, 8});
  m.PopulateTensor<int32_t>(m.input2(), {1, 2, -15, 5});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(), ElementsAreArray({-1, 1, 0, 1}));
}

TEST(IntegerDivOpTest, VariousInputShapes) {
  std::vector<std::vector<int>> test_shapes = {
      {6}, {2, 3}, {2, 1, 3}, {1, 3, 1, 2}};
  for (int i = 0; i < test_shapes.size(); ++i) {
    IntegerDivOpModel m({TensorType_INT32, test_shapes[i]},
                        {TensorType_INT32, test_shapes[i]},
                        {TensorType_INT32, {}}, ActivationFunctionType_NONE);
    m.PopulateTensor<int32_t>(m.input1(), {-20, 2, 3, 8, 11, -20});
    m.PopulateTensor<int32_t>(m.input2(), {1, 2, 6, 5, -11, -1});
    ASSERT_EQ(m.Invoke(), kTfLiteOk);
    EXPECT_THAT(m.GetOutput(), ElementsAreArray({-20, 1, 0, 1, -1, 20}))
        << "With shape number " << i;
  }
}

TEST(IntegerDivOpTest, WithBroadcast) {
  std::vector<std::vector<int>> test_shapes = {
      {8}, {2, 4}, {2, 1, 4}, {1, 4, 1, 2}, {1, 2, 1, 2, 2}};
  for (int i = 0; i < test_shapes.size(); ++i) {
    IntegerDivOpModel m({TensorType_INT32, test_shapes[i]},
                        {TensorType_INT32, {}},  // always a scalar
                        {TensorType_INT32, {}}, ActivationFunctionType_NONE);
    m.PopulateTensor<int32_t>(m.input1(), {-20, 21, 7, 8, 11, -123, -42, -48});
    m.PopulateTensor<int32_t>(m.input2(), {3});
    ASSERT_EQ(m.Invoke(), kTfLiteOk);
    EXPECT_THAT(m.GetOutput(),
                ElementsAreArray({-6, 7, 2, 2, 3, -41, -14, -16}))
        << "With shape number " << i;
  }
}

template <TensorType tensor_type, typename integer_dtype>
void QuantizedNoActivation() {
  const float kQuantizedTolerance = GetTolerance(-1.0, 1.0);
  QuantizedDivOpModel m({tensor_type, {1, 2, 2, 1}, -1.0, 1.0},
                        {tensor_type, {1, 2, 2, 1}, -1.0, 1.0},
                        {tensor_type, {}, -1.0, 1.0},
                        ActivationFunctionType_NONE);
  m.QuantizeAndPopulate<integer_dtype>(m.input1(), {-0.8, -0.2, 0.3, 0.7});
  m.QuantizeAndPopulate<integer_dtype>(m.input2(), {-0.8, 0.4, 0.8, 1.0});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetDequantizedOutput<integer_dtype>(),
              ElementsAreArray(ArrayFloatNear({1.0, -0.5, 0.375, 0.7},
                                              kQuantizedTolerance)));
}

TEST(QuantizedDivOpTest, QuantizedNoActivationUInt8) {
  QuantizedNoActivation<TensorType_UINT8, uint8_t>();
}

TEST(QuantizedDivOpTest, QuantizedNoActivationInt8) {
  QuantizedNoActivation<TensorType_INT8, int8_t>();
}

TEST(QuantizedDivOpTest, SmallQuotientsInt8) {
  for (bool broadcast : {false, true}) {
    SCOPED_TRACE(broadcast);
    for (int8_t divisor : {-128, 4, 8, 64, 127}) {
      SCOPED_TRACE(static_cast<int>(divisor));
      const std::vector<int> input2_shape = {broadcast ? 1 : 3};
      QuantizedDivOpModel m({TensorType_INT8, {3}, 0, 0, 1.0f},
                            {TensorType_INT8, input2_shape, 0, 0, 1.0f},
                            {TensorType_INT8, {}, 0, 0, 1.0f},
                            ActivationFunctionType_NONE);
      m.PopulateTensor<int8_t>(m.input1(), {-1, 0, 1});
      m.PopulateTensor<int8_t>(m.input2(),
                               std::vector<int8_t>(broadcast ? 1 : 3, divisor));
      ASSERT_EQ(m.Invoke(), kTfLiteOk);
      EXPECT_THAT(m.GetDequantizedOutput<int8_t>(),
                  ElementsAreArray({0.0f, 0.0f, 0.0f}));
    }
  }
}

TEST(QuantizedDivOpTest, QuantizedNoActivationInt16) {
  QuantizedNoActivation<TensorType_INT16, int16_t>();
}

template <TensorType tensor_type, typename integer_dtype>
void QuantizedActivationRELU_N1_TO_1() {
  const float kQuantizedTolerance = GetTolerance(-1.0, 1.0);
  const std::vector<std::vector<float>> inputs1 = {{-0.8, 0.2, 0.9, 0.7},
                                                   {-0.5, 0.2, 0.6, 0.3}};
  const std::vector<std::vector<float>> inputs2 = {{0.6, 0.4, 0.9, -0.8},
                                                   {0.6, 0.5, -0.8, 0.5}};
  const std::vector<std::vector<float>> results = {{-1.0, 0.5, 1.0, -0.875},
                                                   {-0.833, 0.4, -0.75, 0.6}};
  for (int i = 0; i < inputs1.size(); ++i) {
    QuantizedDivOpModel m({tensor_type, {1, 2, 2, 1}, -1.0, 1.0},
                          {tensor_type, {1, 2, 2, 1}, -1.0, 1.0},
                          {tensor_type, {}, -1.0, 1.0},
                          ActivationFunctionType_RELU_N1_TO_1);
    m.QuantizeAndPopulate<integer_dtype>(m.input1(), inputs1[i]);
    m.QuantizeAndPopulate<integer_dtype>(m.input2(), inputs2[i]);
    ASSERT_EQ(m.Invoke(), kTfLiteOk);
    EXPECT_THAT(
        m.GetDequantizedOutput<integer_dtype>(),
        ElementsAreArray(ArrayFloatNear(results[i], kQuantizedTolerance)))
        << "With test number " << i;
  }
}

TEST(QuantizedDivOpTest, QuantizedActivationRELU_N1_TO_1UInt8) {
  QuantizedActivationRELU_N1_TO_1<TensorType_UINT8, uint8_t>();
}

TEST(QuantizedDivOpTest, QuantizedActivationRELU_N1_TO_1Int8) {
  QuantizedActivationRELU_N1_TO_1<TensorType_INT8, int8_t>();
}

TEST(QuantizedDivOpTest, QuantizedActivationRELU_N1_TO_1Int16) {
  QuantizedActivationRELU_N1_TO_1<TensorType_INT16, int16_t>();
}

template <TensorType tensor_type, typename integer_dtype>
void QuantizedVariousInputShapes() {
  const float kQuantizedTolerance = GetTolerance(-3.0, 3.0);
  const std::vector<std::vector<int>> test_shapes = {
      {6}, {2, 3}, {2, 1, 3}, {1, 3, 1, 2}};
  for (int i = 0; i < test_shapes.size(); ++i) {
    QuantizedDivOpModel m({tensor_type, test_shapes[i], -3.0, 3.0},
                          {tensor_type, test_shapes[i], -3.0, 3.0},
                          {tensor_type, {}, -3.0, 3.0},
                          ActivationFunctionType_NONE);
    m.QuantizeAndPopulate<integer_dtype>(m.input1(),
                                         {-2.0, 0.2, 1.7, 0.9, 0.4, 2.0});
    m.QuantizeAndPopulate<integer_dtype>(m.input2(),
                                         {1.3, 0.3, 1.1, 0.4, -1.1, 1.9});
    ASSERT_EQ(m.Invoke(), kTfLiteOk);
    EXPECT_THAT(
        m.GetDequantizedOutput<integer_dtype>(),
        ElementsAreArray(ArrayFloatNear(
            {-1.538, 0.667, 1.545, 2.25, -0.364, 1.053}, kQuantizedTolerance)))
        << "With shape number " << i;
  }
}

TEST(QuantizedDivOpTest, QuantizedVariousInputShapesUInt8) {
  QuantizedVariousInputShapes<TensorType_UINT8, uint8_t>();
}

TEST(QuantizedDivOpTest, QuantizedVariousInputShapesInt8) {
  QuantizedVariousInputShapes<TensorType_INT8, int8_t>();
}

TEST(QuantizedDivOpTest, QuantizedVariousInputShapesInt16) {
  QuantizedVariousInputShapes<TensorType_INT16, int16_t>();
}

template <TensorType tensor_type, typename integer_dtype>
void QuantizedWithBroadcast() {
  const float kQuantizedTolerance = GetTolerance(-3.0, 3.0);
  const std::vector<std::vector<int>> test_shapes = {
      {8}, {2, 4}, {2, 1, 4}, {1, 4, 1, 2}, {1, 2, 1, 2, 2}};
  for (int i = 0; i < test_shapes.size(); ++i) {
    QuantizedDivOpModel m(
        {tensor_type, test_shapes[i], -3.0, 3.0}, {tensor_type, {}, -3.0, 3.0},
        {tensor_type, {}, -3.0, 3.0}, ActivationFunctionType_NONE);
    m.QuantizeAndPopulate<integer_dtype>(
        m.input1(), {-2.0, 0.2, 0.7, 0.8, -0.5, 1.1, -1.3, 1.2});
    m.QuantizeAndPopulate<integer_dtype>(m.input2(), {0.7});
    ASSERT_EQ(m.Invoke(), kTfLiteOk);
    EXPECT_THAT(m.GetDequantizedOutput<integer_dtype>(),
                ElementsAreArray(ArrayFloatNear(
                    {-2.857, 0.286, 1.0, 1.143, -0.714, 1.571, -1.857, 1.714},
                    kQuantizedTolerance)))
        << "With shape number " << i;
  }
}

TEST(QuantizedDivOpTest, QuantizedWithBroadcastUInt8) {
  QuantizedWithBroadcast<TensorType_UINT8, uint8_t>();
}

TEST(QuantizedDivOpTest, QuantizedWithBroadcastInt8) {
  QuantizedWithBroadcast<TensorType_INT8, int8_t>();
}

TEST(QuantizedDivOpTest, QuantizedWithBroadcastInt16) {
  QuantizedWithBroadcast<TensorType_INT16, int16_t>();
}

// Tests for signed integer overflow guard (INT32_MIN / -1).
// This exercises the fix for
// https://github.com/tensorflow/tensorflow/issues/124409

TEST(IntegerDivOpTest, Int32MinDivNegOne_Saturates) {
  // INT32_MIN / -1 would overflow to +2147483648 which can't fit in int32.
  // The fix saturates this to INT32_MAX (2147483647).
  IntegerDivOpModel m({TensorType_INT32, {1, 1, 4, 1}},
                      {TensorType_INT32, {1, 1, 4, 1}}, {TensorType_INT32, {}},
                      ActivationFunctionType_NONE);
  const int32_t int32_min = std::numeric_limits<int32_t>::min();  // -2147483648
  const int32_t int32_max = std::numeric_limits<int32_t>::max();  //  2147483647
  m.PopulateTensor<int32_t>(m.input1(), {int32_min, int32_min, -10, 10});
  m.PopulateTensor<int32_t>(m.input2(), {-1, 1, -1, -1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(), ElementsAreArray({int32_max, int32_min, 10, -10}));
}

TEST(IntegerDivOpTest, Int32MinDivNegOne_Broadcast) {
  // Test the broadcast path with INT32_MIN / -1.
  IntegerDivOpModel m({TensorType_INT32, {1, 1, 4, 1}},
                      {TensorType_INT32, {}},  // scalar broadcast
                      {TensorType_INT32, {}}, ActivationFunctionType_NONE);
  const int32_t int32_min = std::numeric_limits<int32_t>::min();
  const int32_t int32_max = std::numeric_limits<int32_t>::max();
  m.PopulateTensor<int32_t>(m.input1(), {int32_min, -100, 0, 100});
  m.PopulateTensor<int32_t>(m.input2(), {-1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(), ElementsAreArray({int32_max, 100, 0, -100}));
}

TEST(IntegerDivOpTest, NormalNegOneDivision) {
  // Verify that dividing normal values by -1 still works correctly.
  IntegerDivOpModel m({TensorType_INT32, {1, 2, 2, 1}},
                      {TensorType_INT32, {1, 2, 2, 1}}, {TensorType_INT32, {}},
                      ActivationFunctionType_NONE);
  m.PopulateTensor<int32_t>(m.input1(), {-100, 50, 0, 2147483647});
  m.PopulateTensor<int32_t>(m.input2(), {-1, -1, -1, -1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput(), ElementsAreArray({100, -50, 0, -2147483647}));
}

// END overflow guard tests

TEST(QuantizedDivOpTest, AsymmetricQuantizedDivisorZeroCheck) {
  // Case 1: Divisor is real 0.0 (quantized to -128). This should FAIL.
  {
    QuantizedDivOpModel m({TensorType_INT8, {1, 1}, -1.0, 1.0},
                          {TensorType_INT8, {1, 1}, 0.0, 2.0},
                          {TensorType_INT8, {}, -1.0, 1.0},
                          ActivationFunctionType_NONE);
    m.QuantizeAndPopulate<int8_t>(m.input1(), {1.0});
    m.QuantizeAndPopulate<int8_t>(m.input2(), {0.0});
    ASSERT_NE(m.Invoke(), kTfLiteOk);
  }

  // Case 2: Divisor is real 1.0 (quantized to ~0). This should PASS.
  {
    QuantizedDivOpModel m({TensorType_INT8, {1, 1}, -1.0, 1.0},
                          {TensorType_INT8, {1, 1}, 0.0, 2.0},
                          {TensorType_INT8, {}, -1.0, 1.0},
                          ActivationFunctionType_NONE);
    m.QuantizeAndPopulate<int8_t>(m.input1(), {1.0});
    m.QuantizeAndPopulate<int8_t>(m.input2(), {1.0});
    ASSERT_EQ(m.Invoke(), kTfLiteOk);
  }
}

}  // namespace
}  // namespace tflite
