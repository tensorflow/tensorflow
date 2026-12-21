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

#include <algorithm>
#include <complex>
#include <initializer_list>
#include <limits>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/random/random.h"
#include "absl/types/span.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/core/c/c_api_types.h"
#include "tensorflow/lite/kernels/cast_test_common.h"
#if defined(TFLITE_ENABLE_EXTRA_REFERENCE_KERNELS)
#include "tensorflow/lite/kernels/internal/float8.h"
#endif
#include "tensorflow/lite/kernels/internal/portable_tensor_utils.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/kernels/test_util.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/types/half.h"

namespace tflite {
namespace {

using ::testing::ElementsAreArray;

#if defined(TFLITE_ENABLE_EXTRA_REFERENCE_KERNELS)
template <typename Float8T>
std::vector<uint8_t> Float8Bytes(std::initializer_list<float> values) {
  std::vector<uint8_t> result;
  result.reserve(values.size());
  for (float value : values) {
    result.push_back(Float8T::ConvertFrom(value).rep());
  }
  return result;
}

template <typename Float8T>
std::vector<float> Float8Values(const std::vector<uint8_t>& bytes) {
  std::vector<float> result;
  result.reserve(bytes.size());
  for (uint8_t byte : bytes) {
    result.push_back(static_cast<float>(Float8T::FromRep(byte)));
  }
  return result;
}

void SetRawInput(CastOpModel* model, const std::vector<uint8_t>& data) {
  TfLiteTensor* tensor = model->GetInputTensor(0);
  ASSERT_EQ(tensor->bytes, data.size());
  std::memcpy(tensor->data.uint8, data.data(), data.size());
}

std::vector<uint8_t> GetRawOutput(CastOpModel* model) {
  const TfLiteTensor* tensor = model->GetOutputTensor(0);
  return std::vector<uint8_t>(tensor->data.uint8,
                              tensor->data.uint8 + tensor->bytes);
}

template <typename Float8T>
void TestCastInt4ToFloat8(TensorType output_type) {
  CastOpModel m({TensorType_INT4, {7}}, {output_type, {7}});
  m.Set4BitInput({-8, -3, -1, 0, 1, 3, 7});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(GetRawOutput(&m), ElementsAreArray(Float8Bytes<Float8T>(
                                    {-8.f, -3.f, -1.f, 0.f, 1.f, 3.f, 7.f})));
}

template <typename Float8T>
void TestCastInt2ToFloat8(TensorType output_type) {
  CastOpModel m({TensorType_INT2, {7}}, {output_type, {7}});
  m.Set2BitInput({-2, -1, 0, 1, -2, -1, 0});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(GetRawOutput(&m), ElementsAreArray(Float8Bytes<Float8T>(
                                    {-2.f, -1.f, 0.f, 1.f, -2.f, -1.f, 0.f})));
}

template <typename Float8T>
void TestCastUInt4ToFloat8(TensorType output_type) {
  CastOpModel m({TensorType_UINT4, {7}}, {output_type, {7}});
  m.SetUInt4Input({0, 1, 3, 7, 8, 12, 15});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(GetRawOutput(&m), ElementsAreArray(Float8Bytes<Float8T>(
                                    {0.f, 1.f, 3.f, 7.f, 8.f, 12.f, 15.f})));
}
#endif

TEST(CastOpModel, CastInt4ToFloat) {
  CastOpModel m({TensorType_INT4, {2, 3}}, {TensorType_FLOAT32, {2, 3}});
  m.Set4BitInput({1, 2, 3, 4, 5, 6});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              Pointwise(FloatingPointEq(), {1.f, 2.f, 3.f, 4.f, 5.f, 6.f}));
}

TEST(CastOpModel, CastOddInt4ToFloat) {
  CastOpModel m({TensorType_INT4, {7}}, {TensorType_FLOAT32, {7}});
  m.Set4BitInput({-8, -3, -1, 0, 1, 3, 7});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      m.ExtractVector<float>(m.output()),
      Pointwise(FloatingPointEq(), {-8.f, -3.f, -1.f, 0.f, 1.f, 3.f, 7.f}));
}

TEST(CastOpModel, CastInt4ToFloatLarge) {
  int num_elements = 40;
  absl::BitGen bitgen;
  auto i8rng = [&] {
    return absl::Uniform<int8_t>(absl::IntervalClosed, bitgen, -8, 7);
  };
  std::vector<int8_t> input(num_elements);
  std::generate(input.begin(), input.end(), i8rng);
  CastOpModel m({TensorType_INT4, {num_elements}},
                {TensorType_FLOAT32, {num_elements}});
  m.Set4BitInput(input);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  for (int i = 0; i < input.size(); ++i) {
    EXPECT_EQ(m.ExtractVector<float>(m.output())[i], input[i]);
  }
}

#if defined(TFLITE_ENABLE_EXTRA_REFERENCE_KERNELS)
TEST(CastOpModel, CastInt4ToFloat8E4M3FN) {
  TestCastInt4ToFloat8<float8_internal::Float8E4M3FN>(TensorType_FLOAT8_E4M3FN);
}

TEST(CastOpModel, CastInt4ToFloat8E5M2) {
  TestCastInt4ToFloat8<float8_internal::Float8E5M2>(TensorType_FLOAT8_E5M2);
}
#endif

TEST(CastOpModel, CastInt2ToFloat) {
  CastOpModel m({TensorType_INT2, {2, 4}}, {TensorType_FLOAT32, {2, 4}});
  m.Set2BitInput({1, 0, -1, -2, 1, 0, -1, -2});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              Pointwise(FloatingPointEq(),
                        {1.f, 0.f, -1.f, -2.f, 1.f, 0.f, -1.f, -2.f}));
}

TEST(CastOpModel, CastInt2ToFloatLarge) {
  int num_elements = 40;
  absl::BitGen bitgen;
  auto i2rng = [&] {
    return absl::Uniform<int8_t>(absl::IntervalClosed, bitgen, -2, 1);
  };
  std::vector<int8_t> input(num_elements);
  std::generate(input.begin(), input.end(), i2rng);
  CastOpModel m({TensorType_INT2, {num_elements}},
                {TensorType_FLOAT32, {num_elements}});
  m.Set2BitInput(input);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  for (int i = 0; i < input.size(); ++i) {
    EXPECT_EQ(m.ExtractVector<float>(m.output())[i], input[i]);
  }
}

#if defined(TFLITE_ENABLE_EXTRA_REFERENCE_KERNELS)
TEST(CastOpModel, CastInt2ToFloat8E4M3FN) {
  TestCastInt2ToFloat8<float8_internal::Float8E4M3FN>(TensorType_FLOAT8_E4M3FN);
}

TEST(CastOpModel, CastInt2ToFloat8E5M2) {
  TestCastInt2ToFloat8<float8_internal::Float8E5M2>(TensorType_FLOAT8_E5M2);
}
#endif

TEST(CastOpModel, CastInt2ToInt32) {
  CastOpModel m({TensorType_INT2, {7}}, {TensorType_INT32, {7}});
  m.Set2BitInput({1, 0, -1, -2, 1, 0, -1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int32_t>(m.output()),
              ElementsAreArray({1, 0, -1, -2, 1, 0, -1}));
}

TEST(CastOpModel, CastInt2ToInt8) {
  CastOpModel m({TensorType_INT2, {2, 4}}, {TensorType_INT8, {2, 4}});
  m.Set2BitInput({-2, -1, 0, 1, 1, 0, -1, -2});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int8_t>(m.output()),
              ElementsAreArray({-2, -1, 0, 1, 1, 0, -1, -2}));
}

TEST(CastOpModel, CastInt4ToInt32) {
  CastOpModel m({TensorType_INT4, {7}}, {TensorType_INT32, {7}});
  m.Set4BitInput({-8, -3, -1, 0, 1, 3, 7});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int32_t>(m.output()),
              ElementsAreArray({-8, -3, -1, 0, 1, 3, 7}));
}

TEST(CastOpModel, CastUInt4ToInt32) {
  CastOpModel m({TensorType_UINT4, {7}}, {TensorType_INT32, {7}});
  m.SetUInt4Input({0, 1, 3, 7, 8, 12, 15});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int32_t>(m.output()),
              ElementsAreArray({0, 1, 3, 7, 8, 12, 15}));
}

TEST(CastOpModel, CastInt4ToFloat16) {
  CastOpModel m({TensorType_INT4, {4}}, {TensorType_FLOAT16, {4}});
  m.Set4BitInput({-8, -1, 0, 7});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<half>(m.output()),
              ElementsAreArray({half(-8.f), half(-1.f), half(0.f), half(7.f)}));
}

TEST(CastOpModel, CastInt4ToBool) {
  CastOpModel m({TensorType_INT4, {5}}, {TensorType_BOOL, {5}});
  m.Set4BitInput({-8, -1, 0, 1, 7});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<bool>(m.output()),
              ElementsAreArray({true, true, false, true, true}));
}

TEST(CastOpModel, CastInt4ToInt64) {
  CastOpModel m({TensorType_INT4, {5}}, {TensorType_INT64, {5}});
  m.Set4BitInput({-8, -1, 0, 1, 7});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int64_t>(m.output()),
              ElementsAreArray({-8, -1, 0, 1, 7}));
}

TEST(CastOpModel, CastInt2ToInt16) {
  CastOpModel m({TensorType_INT2, {6}}, {TensorType_INT16, {6}});
  m.Set2BitInput({-2, -1, 0, 1, -2, 1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int16_t>(m.output()),
              ElementsAreArray({-2, -1, 0, 1, -2, 1}));
}

TEST(CastOpModel, CastInt4ToInt4Unsupported) {
  CastOpModel m({TensorType_INT4, {4}}, {TensorType_INT4, {4}});
  m.Set4BitInput({-8, -1, 0, 7});
  EXPECT_NE(m.Invoke(), kTfLiteOk);
}

TEST(CastOpModel, CastFloatToInt4) {
  CastOpModel m({TensorType_FLOAT32, {2, 4}}, {TensorType_INT4, {2, 4}});
  m.PopulateTensor<float>(m.input(), {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, -8.f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  TfLiteTensor* output = m.GetOutputTensor(0);
  int num_elements = NumElements(output);
  std::vector<int8_t> unpacked_output(num_elements);
  tensor_utils::UnpackPackedIntToInt8(
      reinterpret_cast<int8_t*>(output->data.data), num_elements,
      /*bit_width=*/4, unpacked_output.data());
  EXPECT_THAT(unpacked_output, ElementsAreArray({1, 2, 3, 4, 5, 6, 7, -8}));
}

TEST(CastOpModel, CastFloatToInt4Clamp) {
  CastOpModel m({TensorType_FLOAT32, {1, 4}}, {TensorType_INT4, {1, 4}});
  m.PopulateTensor<float>(m.input(), {100.f, -100.f, 7.9f, -8.9f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  TfLiteTensor* output = m.GetOutputTensor(0);
  int num_elements = NumElements(output);
  std::vector<int8_t> unpacked_output(num_elements);
  tensor_utils::UnpackPackedIntToInt8(
      reinterpret_cast<int8_t*>(output->data.data), num_elements,
      /*bit_width=*/4, unpacked_output.data());
  EXPECT_THAT(unpacked_output, ElementsAreArray({7, -8, 7, -8}));
}

TEST(CastOpModel, CastFloatToInt2) {
  CastOpModel m({TensorType_FLOAT32, {2, 4}}, {TensorType_INT2, {2, 4}});
  m.PopulateTensor<float>(m.input(),
                          {1.f, 0.f, -1.f, -2.f, 1.f, 0.f, -1.f, -2.f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  TfLiteTensor* output = m.GetOutputTensor(0);
  int num_elements = NumElements(output);
  std::vector<int8_t> unpacked_output(num_elements);
  tensor_utils::UnpackPackedIntToInt8(
      reinterpret_cast<int8_t*>(output->data.data), num_elements,
      /*bit_width=*/2, unpacked_output.data());
  EXPECT_THAT(unpacked_output, ElementsAreArray({1, 0, -1, -2, 1, 0, -1, -2}));
}

TEST(CastOpModel, CastFloatToInt2Clamp) {
  CastOpModel m({TensorType_FLOAT32, {1, 4}}, {TensorType_INT2, {1, 4}});
  m.PopulateTensor<float>(m.input(), {100.f, -100.f, 1.9f, -2.9f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  TfLiteTensor* output = m.GetOutputTensor(0);
  int num_elements = NumElements(output);
  std::vector<int8_t> unpacked_output(num_elements);
  tensor_utils::UnpackPackedIntToInt8(
      reinterpret_cast<int8_t*>(output->data.data), num_elements,
      /*bit_width=*/2, unpacked_output.data());
  EXPECT_THAT(unpacked_output, ElementsAreArray({1, -2, 1, -2}));
}

TEST(CastOpModel, CastFloatToUint8Infinity) {
  CastOpModel m({TensorType_FLOAT32, {2}}, {TensorType_UINT8, {2}});
  m.PopulateTensor<float>(m.input(), {std::numeric_limits<float>::infinity(),
                                      -std::numeric_limits<float>::infinity()});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<uint8_t>(m.output()),
              ElementsAreArray({std::numeric_limits<uint8_t>::max(),
                                std::numeric_limits<uint8_t>::min()}));
}

TEST(CastOpModel, CastFloatToInt16Infinity) {
  CastOpModel m({TensorType_FLOAT32, {2}}, {TensorType_INT16, {2}});
  m.PopulateTensor<float>(m.input(), {std::numeric_limits<float>::infinity(),
                                      -std::numeric_limits<float>::infinity()});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int16_t>(m.output()),
              ElementsAreArray({std::numeric_limits<int16_t>::max(),
                                std::numeric_limits<int16_t>::min()}));
}

TEST(CastOpModel, CastFloatToInt32Infinity) {
  CastOpModel m({TensorType_FLOAT32, {2}}, {TensorType_INT32, {2}});
  m.PopulateTensor<float>(m.input(), {std::numeric_limits<float>::infinity(),
                                      -std::numeric_limits<float>::infinity()});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int32_t>(m.output()),
              ElementsAreArray({std::numeric_limits<int32_t>::max(),
                                std::numeric_limits<int32_t>::min()}));
}

TEST(CastOpModel, CastFloatToIntegerOutOfRange) {
  {
    CastOpModel m({TensorType_FLOAT32, {2}}, {TensorType_INT64, {2}});
    m.PopulateTensor<float>(m.input(),
                            {std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity()});
    ASSERT_EQ(m.Invoke(), kTfLiteOk);
    EXPECT_THAT(m.ExtractVector<int64_t>(m.output()),
                ElementsAreArray({std::numeric_limits<int64_t>::max(),
                                  std::numeric_limits<int64_t>::min()}));
  }
  {
    CastOpModel m({TensorType_FLOAT32, {2}}, {TensorType_UINT32, {2}});
    m.PopulateTensor<float>(m.input(),
                            {std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity()});
    ASSERT_EQ(m.Invoke(), kTfLiteOk);
    EXPECT_THAT(m.ExtractVector<uint32_t>(m.output()),
                ElementsAreArray({std::numeric_limits<uint32_t>::max(),
                                  std::numeric_limits<uint32_t>::min()}));
  }
  {
    CastOpModel m({TensorType_FLOAT32, {2}}, {TensorType_INT8, {2}});
    m.PopulateTensor<float>(m.input(),
                            {std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity()});
    ASSERT_EQ(m.Invoke(), kTfLiteOk);
    EXPECT_THAT(m.ExtractVector<int8_t>(m.output()),
                ElementsAreArray({std::numeric_limits<int8_t>::max(),
                                  std::numeric_limits<int8_t>::min()}));
  }
}

TEST(CastOpModel, CastFloatToIntegerNaN) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  {
    CastOpModel m({TensorType_FLOAT32, {1}}, {TensorType_INT16, {1}});
    m.PopulateTensor<float>(m.input(), {nan});
    ASSERT_EQ(m.Invoke(), kTfLiteOk);
    EXPECT_THAT(m.ExtractVector<int16_t>(m.output()),
                ElementsAreArray({std::numeric_limits<int16_t>::max()}));
  }
  {
    CastOpModel m({TensorType_FLOAT32, {1}}, {TensorType_UINT8, {1}});
    m.PopulateTensor<float>(m.input(), {nan});
    ASSERT_EQ(m.Invoke(), kTfLiteOk);
    EXPECT_THAT(m.ExtractVector<uint8_t>(m.output()),
                ElementsAreArray({std::numeric_limits<uint8_t>::max()}));
  }
}

TEST(CastOpModel, CastInt16ToFloat) {
  CastOpModel m({TensorType_INT16, {2, 3}}, {TensorType_FLOAT32, {2, 3}});
  m.PopulateTensor<int16_t>(m.input(), {100, 200, 300, 400, 500, 600});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      m.ExtractVector<float>(m.output()),
      Pointwise(FloatingPointEq(), {100.f, 200.f, 300.f, 400.f, 500.f, 600.f}));
}

TEST(CastOpModel, CastInt16ToInt32) {
  CastOpModel m({TensorType_INT16, {2, 3}}, {TensorType_INT32, {2, 3}});
  m.PopulateTensor<int16_t>(m.input(), {100, 200, 300, 400, 500, 600});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int32_t>(m.output()),
              ElementsAreArray({100, 200, 300, 400, 500, 600}));
}

TEST(CastOpModel, CastInt32ToFloat) {
  CastOpModel m({TensorType_INT32, {2, 3}}, {TensorType_FLOAT32, {2, 3}});
  m.PopulateTensor<int32_t>(m.input(), {100, 200, 300, 400, 500, 600});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      m.ExtractVector<float>(m.output()),
      Pointwise(FloatingPointEq(), {100.f, 200.f, 300.f, 400.f, 500.f, 600.f}));
}

TEST(CastOpModel, CastFloatToInt32) {
  CastOpModel m({TensorType_FLOAT32, {3, 2}}, {TensorType_INT32, {3, 2}});
  m.PopulateTensor<float>(m.input(), {100.f, 20.f, 3.f, 0.4f, 0.999f, 1.1f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int32_t>(m.output()),
              ElementsAreArray({100, 20, 3, 0, 0, 1}));
}

TEST(CastOpModel, CastFloatToInt16) {
  CastOpModel m({TensorType_FLOAT32, {3, 2}}, {TensorType_INT16, {3, 2}});
  m.PopulateTensor<float>(m.input(), {100.f, 20.f, 3.f, 0.4f, 0.999f, 1.1f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int16_t>(m.output()),
              ElementsAreArray({100, 20, 3, 0, 0, 1}));
}

TEST(CastOpModel, CastInt64ToFloat) {
  CastOpModel m({TensorType_INT64, {2, 3}}, {TensorType_FLOAT32, {2, 3}});
  m.PopulateTensor<int64_t>(m.input(), {100, 200, 300, 400, 500, 600});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      m.ExtractVector<float>(m.output()),
      Pointwise(FloatingPointEq(), {100.f, 200.f, 300.f, 400.f, 500.f, 600.f}));
}

TEST(CastOpModel, CastFloatToInt64) {
  CastOpModel m({TensorType_FLOAT32, {3, 2}}, {TensorType_INT64, {3, 2}});
  m.PopulateTensor<float>(m.input(), {100.f, 20.f, 3.f, 0.4f, 0.999f, 1.1f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int64_t>(m.output()),
              ElementsAreArray({100, 20, 3, 0, 0, 1}));
}

TEST(CastOpModel, CastFloatToBool) {
  CastOpModel m({TensorType_FLOAT32, {3, 2}}, {TensorType_BOOL, {3, 2}});
  m.PopulateTensor<float>(m.input(), {100.f, -1.0f, 0.f, 0.4f, 0.999f, 1.1f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<bool>(m.output()),
              ElementsAreArray({true, true, false, true, true, true}));
}

TEST(CastOpModel, CastBoolToFloat) {
  CastOpModel m({TensorType_BOOL, {3, 2}}, {TensorType_FLOAT32, {3, 2}});
  m.PopulateTensor<bool>(m.input(), {true, true, false, true, false, true});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              Pointwise(FloatingPointEq(), {1.f, 1.0f, 0.f, 1.0f, 0.0f, 1.0f}));
}

TEST(CastOpModel, CastFloatToUInt8) {
  CastOpModel m({TensorType_FLOAT32, {3, 2}}, {TensorType_UINT8, {3, 2}});
  m.PopulateTensor<float>(m.input(), {100.f, 1.0f, 0.f, 0.4f, 1.999f, 1.1f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<uint8_t>(m.output()),
              ElementsAreArray({100, 1, 0, 0, 1, 1}));
}

TEST(CastOpModel, CastUInt8ToFloat) {
  CastOpModel m({TensorType_UINT8, {3, 2}}, {TensorType_FLOAT32, {3, 2}});
  m.PopulateTensor<uint8_t>(m.input(), {123, 0, 1, 2, 3, 4});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              Pointwise(FloatingPointEq(), {123.f, 0.f, 1.f, 2.f, 3.f, 4.f}));
}

TEST(CastOpModel, CastFloatToUInt16) {
  CastOpModel m({TensorType_FLOAT32, {3, 2}}, {TensorType_UINT16, {3, 2}});
  m.PopulateTensor<float>(m.input(), {100.f, 1.0f, 0.f, 0.4f, 1.999f, 1.1f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<uint16_t>(m.output()),
              ElementsAreArray({100, 1, 0, 0, 1, 1}));
}

TEST(CastOpModel, CastUInt16ToFloat) {
  CastOpModel m({TensorType_UINT16, {3, 2}}, {TensorType_FLOAT32, {3, 2}});
  m.PopulateTensor<uint16_t>(m.input(), {123, 0, 1, 2, 3, 4});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              Pointwise(FloatingPointEq(), {123.f, 0.f, 1.f, 2.f, 3.f, 4.f}));
}

TEST(CastOpModel, CastInt32ToUInt8) {
  CastOpModel m({TensorType_INT32, {3, 2}}, {TensorType_UINT8, {3, 2}});
  m.PopulateTensor<int32_t>(m.input(), {100, 1, 200, 2, 255, 3});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<uint8_t>(m.output()),
              ElementsAreArray({100, 1, 200, 2, 255, 3}));
}

TEST(CastOpModel, CastUInt8ToInt32) {
  CastOpModel m({TensorType_UINT8, {3, 2}}, {TensorType_INT32, {3, 2}});
  m.PopulateTensor<uint8_t>(m.input(), {100, 1, 200, 2, 255, 3});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int32_t>(m.output()),
              ElementsAreArray({100, 1, 200, 2, 255, 3}));
}

TEST(CastOpModel, CastComplex64ToFloat) {
  CastOpModel m({TensorType_COMPLEX64, {2, 3}}, {TensorType_FLOAT32, {2, 3}});
  m.PopulateTensor<std::complex<float>>(
      m.input(),
      {std::complex<float>(1.0f, 11.0f), std::complex<float>(2.0f, 12.0f),
       std::complex<float>(3.0f, 13.0f), std::complex<float>(4.0f, 14.0f),
       std::complex<float>(5.0f, 15.0f), std::complex<float>(6.0f, 16.0f)});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      m.ExtractVector<float>(m.output()),
      Pointwise(FloatingPointEq(), {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}));
}

TEST(CastOpModel, CastFloatToComplex64) {
  CastOpModel m({TensorType_FLOAT32, {2, 3}}, {TensorType_COMPLEX64, {2, 3}});
  m.PopulateTensor<float>(m.input(), {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      m.ExtractVector<std::complex<float>>(m.output()),
      ElementsAreArray(
          {std::complex<float>(1.0f, 0.0f), std::complex<float>(2.0f, 0.0f),
           std::complex<float>(3.0f, 0.0f), std::complex<float>(4.0f, 0.0f),
           std::complex<float>(5.0f, 0.0f), std::complex<float>(6.0f, 0.0f)}));
}

TEST(CastOpModel, CastComplex64ToInt) {
  CastOpModel m({TensorType_COMPLEX64, {2, 3}}, {TensorType_INT32, {2, 3}});
  m.PopulateTensor<std::complex<float>>(
      m.input(),
      {std::complex<float>(1.0f, 11.0f), std::complex<float>(2.0f, 12.0f),
       std::complex<float>(3.0f, 13.0f), std::complex<float>(4.0f, 14.0f),
       std::complex<float>(5.0f, 15.0f), std::complex<float>(6.0f, 16.0f)});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int>(m.output()),
              ElementsAreArray({1, 2, 3, 4, 5, 6}));
}

TEST(CastOpModel, CastIntToComplex64) {
  CastOpModel m({TensorType_INT32, {2, 3}}, {TensorType_COMPLEX64, {2, 3}});
  m.PopulateTensor<int>(m.input(), {1, 2, 3, 4, 5, 6});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      m.ExtractVector<std::complex<float>>(m.output()),
      ElementsAreArray(
          {std::complex<float>(1.0f, 0.0f), std::complex<float>(2.0f, 0.0f),
           std::complex<float>(3.0f, 0.0f), std::complex<float>(4.0f, 0.0f),
           std::complex<float>(5.0f, 0.0f), std::complex<float>(6.0f, 0.0f)}));
}

TEST(CastOpModel, CastComplex64ToComplex64) {
  CastOpModel m({TensorType_COMPLEX64, {2, 3}}, {TensorType_COMPLEX64, {2, 3}});
  m.PopulateTensor<std::complex<float>>(
      m.input(),
      {std::complex<float>(1.0f, 11.0f), std::complex<float>(2.0f, 12.0f),
       std::complex<float>(3.0f, 13.0f), std::complex<float>(4.0f, 14.0f),
       std::complex<float>(5.0f, 15.0f), std::complex<float>(6.0f, 16.0f)});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      m.ExtractVector<std::complex<float>>(m.output()),
      ElementsAreArray(
          {std::complex<float>(1.0f, 11.0f), std::complex<float>(2.0f, 12.0f),
           std::complex<float>(3.0f, 13.0f), std::complex<float>(4.0f, 14.0f),
           std::complex<float>(5.0f, 15.0f),
           std::complex<float>(6.0f, 16.0f)}));
}

TEST(CastOpModel, CastUInt32ToInt32) {
  CastOpModel m({TensorType_UINT32, {2, 3}}, {TensorType_INT32, {2, 3}});
  m.PopulateTensor<uint32_t>(m.input(), {100, 200, 300, 400, 500, 600});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int32_t>(m.output()),
              ElementsAreArray({100, 200, 300, 400, 500, 600}));
}

TEST(CastOpModel, CastInt32ToUInt32) {
  CastOpModel m({TensorType_INT32, {2, 3}}, {TensorType_UINT32, {2, 3}});
  m.PopulateTensor<int32_t>(m.input(), {100, 200, 300, 400, 500, 600});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<uint32_t>(m.output()),
              ElementsAreArray({100, 200, 300, 400, 500, 600}));
}

TEST(CastOpModel, CastUInt8ToInt8) {
  CastOpModel m({TensorType_UINT8, {2, 3}}, {TensorType_INT8, {2, 3}});
  m.PopulateTensor<uint8_t>(m.input(), {10, 20, 30, 40, 50, 60});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int8_t>(m.output()),
              ElementsAreArray({10, 20, 30, 40, 50, 60}));
}

TEST(CastOpModel, CastInt8ToUInt8) {
  CastOpModel m({TensorType_INT8, {2, 3}}, {TensorType_UINT8, {2, 3}});
  m.PopulateTensor<int8_t>(m.input(), {10, 20, 30, 40, 50, 60});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<uint8_t>(m.output()),
              ElementsAreArray({10, 20, 30, 40, 50, 60}));
}

TEST(CastOpModel, CastUInt16ToInt16) {
  CastOpModel m({TensorType_UINT16, {2, 3}}, {TensorType_INT16, {2, 3}});
  m.PopulateTensor<uint16_t>(m.input(), {10, 20, 30, 40, 50, 60});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int16_t>(m.output()),
              ElementsAreArray({10, 20, 30, 40, 50, 60}));
}

TEST(CastOpModel, CastInt16ToUInt16) {
  CastOpModel m({TensorType_INT16, {2, 3}}, {TensorType_UINT16, {2, 3}});
  m.PopulateTensor<int16_t>(m.input(), {10, 20, 30, 40, 50, 60});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<uint16_t>(m.output()),
              ElementsAreArray({10, 20, 30, 40, 50, 60}));
}

TEST(CastOpModel, CastFloatToFloat16) {
  CastOpModel m({TensorType_FLOAT32, {3, 2}}, {TensorType_FLOAT16, {3, 2}});
  m.PopulateTensor<float>(m.input(), {100.f, 1.0f, 0.f, 0.4f, 1.999f, 1.1f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      m.ExtractVector<half>(m.output()),
      ElementsAreArray({static_cast<half>(100.f), static_cast<half>(1.0f),
                        static_cast<half>(0.f), static_cast<half>(0.4f),
                        static_cast<half>(1.999f), static_cast<half>(1.1f)}));
}

TEST(CastOpModel, CastFloatToBFloat16) {
  CastOpModel m({TensorType_FLOAT32, {3, 2}}, {TensorType_BFLOAT16, {3, 2}});
  m.PopulateTensor<float>(m.input(), {100.f, 1.0f, 0.f, 0.4f, 1.999f, 1.1f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<Eigen::bfloat16>(m.output()),
              ElementsAreArray({static_cast<Eigen::bfloat16>(100.f),
                                static_cast<Eigen::bfloat16>(1.0f),
                                static_cast<Eigen::bfloat16>(0.f),
                                static_cast<Eigen::bfloat16>(0.4f),
                                static_cast<Eigen::bfloat16>(1.999f),
                                static_cast<Eigen::bfloat16>(1.1f)}));
}

#if defined(TFLITE_ENABLE_EXTRA_REFERENCE_KERNELS)
TEST(CastOpModel, CastFloatToFloat8E4M3FN) {
  CastOpModel m({TensorType_FLOAT32, {2, 3}},
                {TensorType_FLOAT8_E4M3FN, {2, 3}});
  m.PopulateTensor<float>(m.input(), {-2.f, -1.f, -0.5f, 0.f, 1.f, 16.f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(GetRawOutput(&m),
              ElementsAreArray(Float8Bytes<float8_internal::Float8E4M3FN>(
                  {-2.f, -1.f, -0.5f, 0.f, 1.f, 16.f})));
}

TEST(CastOpModel, CastFloatToFloat8E5M2) {
  CastOpModel m({TensorType_FLOAT32, {2, 3}}, {TensorType_FLOAT8_E5M2, {2, 3}});
  m.PopulateTensor<float>(m.input(), {-2.f, -1.f, -0.5f, 0.f, 1.f, 16.f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(GetRawOutput(&m),
              ElementsAreArray(Float8Bytes<float8_internal::Float8E5M2>(
                  {-2.f, -1.f, -0.5f, 0.f, 1.f, 16.f})));
}
#endif

TEST(CastOpModel, CastFloat16ToFloat) {
  CastOpModel m({TensorType_FLOAT16, {3, 2}}, {TensorType_FLOAT32, {3, 2}});
  m.PopulateTensor<half>(m.input(),
                         {static_cast<half>(100.f), static_cast<half>(1.0f),
                          static_cast<half>(0.f), static_cast<half>(0.4f),
                          static_cast<half>(1.999f), static_cast<half>(1.1f)});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              ElementsAreArray(ArrayFloatNear(
                  {100.f, 1.0f, 0.f, 0.399902344f, 1.99902344f, 1.09960938f},
                  /*max_abs_err=*/0.05f)));
}

TEST(CastOpModel, CastBFloat16ToFloat) {
  CastOpModel m({TensorType_BFLOAT16, {3, 2}}, {TensorType_FLOAT32, {3, 2}});
  m.PopulateTensor<Eigen::bfloat16>(
      m.input(),
      {static_cast<Eigen::bfloat16>(100.f), static_cast<Eigen::bfloat16>(1.0f),
       static_cast<Eigen::bfloat16>(0.f), static_cast<Eigen::bfloat16>(0.4f),
       static_cast<Eigen::bfloat16>(1.999f),
       static_cast<Eigen::bfloat16>(1.1)});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              ElementsAreArray(ArrayFloatNear(
                  {100.f, 1.0f, 0.f, 0.400390625f, 2.f, 1.1015625f},
                  /*max_abs_err=*/0.05f)));
}

#if defined(TFLITE_ENABLE_EXTRA_REFERENCE_KERNELS)
TEST(CastOpModel, CastFloat8E4M3FNToFloat) {
  CastOpModel m({TensorType_FLOAT8_E4M3FN, {2, 3}},
                {TensorType_FLOAT32, {2, 3}});
  const std::vector<uint8_t> input = Float8Bytes<float8_internal::Float8E4M3FN>(
      {-2.f, -1.f, -0.5f, 0.f, 1.f, 16.f});
  SetRawInput(&m, input);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              Pointwise(FloatingPointEq(),
                        Float8Values<float8_internal::Float8E4M3FN>(input)));
}

TEST(CastOpModel, CastFloat8E5M2ToFloat) {
  CastOpModel m({TensorType_FLOAT8_E5M2, {2, 3}}, {TensorType_FLOAT32, {2, 3}});
  const std::vector<uint8_t> input = Float8Bytes<float8_internal::Float8E5M2>(
      {-2.f, -1.f, -0.5f, 0.f, 1.f, 16.f});
  SetRawInput(&m, input);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              Pointwise(FloatingPointEq(),
                        Float8Values<float8_internal::Float8E5M2>(input)));
}

TEST(CastOpModel, CastFloat8E4M3FNToIntegerOutOfRange) {
  CastOpModel m({TensorType_FLOAT8_E4M3FN, {2}}, {TensorType_INT8, {2}});
  const std::vector<uint8_t> input =
      Float8Bytes<float8_internal::Float8E4M3FN>({448.f, -448.f});
  SetRawInput(&m, input);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int8_t>(m.output()),
              ElementsAreArray({std::numeric_limits<int8_t>::max(),
                                std::numeric_limits<int8_t>::min()}));
}

TEST(CastOpModel, CastFloat8E5M2ToIntegerOutOfRange) {
  CastOpModel m({TensorType_FLOAT8_E5M2, {2}}, {TensorType_INT8, {2}});
  const std::vector<uint8_t> input =
      Float8Bytes<float8_internal::Float8E5M2>({57344.f, -57344.f});
  SetRawInput(&m, input);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int8_t>(m.output()),
              ElementsAreArray({std::numeric_limits<int8_t>::max(),
                                std::numeric_limits<int8_t>::min()}));
}
#endif

TEST(CastOpModel, CastFloat16ToInt32) {
  CastOpModel m({TensorType_FLOAT16, {1, 6}}, {TensorType_INT32, {1, 6}});
  m.PopulateTensor<half>(m.input(),
                         {static_cast<half>(100.f), static_cast<half>(20.f),
                          static_cast<half>(3.f), static_cast<half>(0.4f),
                          static_cast<half>(0.999f), static_cast<half>(1.1f)});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int32_t>(m.output()),
              ElementsAreArray({100, 20, 3, 0, 0, 1}));
}

TEST(CastOpModel, CastFloat16ToIntegerNaN) {
  CastOpModel m({TensorType_FLOAT16, {1}}, {TensorType_UINT16, {1}});
  m.PopulateTensor<half>(m.input(), {half::from_bits(0x7e00)});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<uint16_t>(m.output()),
              ElementsAreArray({std::numeric_limits<uint16_t>::max()}));
}

TEST(CastOpModel, CastInt32ToFloat16) {
  CastOpModel m({TensorType_INT32, {1, 6}}, {TensorType_FLOAT16, {1, 6}});
  m.PopulateTensor<int32_t>(m.input(), {100, 20, 3, 0, 1, -1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      m.ExtractVector<half>(m.output()),
      ElementsAreArray({static_cast<half>(100.f), static_cast<half>(20.f),
                        static_cast<half>(3.f), static_cast<half>(0.f),
                        static_cast<half>(1.f), static_cast<half>(-1.f)}));
}

TEST(CastOpModel, CastFloat16ToBFloat16) {
  CastOpModel m({TensorType_FLOAT16, {1, 6}}, {TensorType_BFLOAT16, {1, 6}});
  m.PopulateTensor<half>(m.input(),
                         {static_cast<half>(100.f), static_cast<half>(20.f),
                          static_cast<half>(3.f), static_cast<half>(0.4f),
                          static_cast<half>(0.999f), static_cast<half>(1.1f)});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<Eigen::bfloat16>(m.output()),
              ElementsAreArray({static_cast<Eigen::bfloat16>(100.f),
                                static_cast<Eigen::bfloat16>(20.f),
                                static_cast<Eigen::bfloat16>(3.f),
                                static_cast<Eigen::bfloat16>(0.4f),
                                static_cast<Eigen::bfloat16>(0.999f),
                                static_cast<Eigen::bfloat16>(1.1f)}));
}

TEST(CastOpModel, CastBFloat16ToFloat16) {
  CastOpModel m({TensorType_BFLOAT16, {1, 6}}, {TensorType_FLOAT16, {1, 6}});
  m.PopulateTensor<Eigen::bfloat16>(
      m.input(),
      {static_cast<Eigen::bfloat16>(100.f), static_cast<Eigen::bfloat16>(20.f),
       static_cast<Eigen::bfloat16>(3.f), static_cast<Eigen::bfloat16>(0.4f),
       static_cast<Eigen::bfloat16>(0.999f),
       static_cast<Eigen::bfloat16>(1.1f)});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<half>(m.output()),
              ElementsAreArray(ArrayFloatNear(
                  {static_cast<half>(100.f), static_cast<half>(20.f),
                   static_cast<half>(3.f), static_cast<half>(0.4f),
                   static_cast<half>(0.999f), static_cast<half>(1.1f)},
                  /*max_abs_err=*/0.05f)));
}

TEST(CastOpModel, CastUint4ToFloat) {
  CastOpModel m({TensorType_UINT4, {1, 6}}, {TensorType_FLOAT32, {1, 6}});
  m.SetUInt4Input({15, 0, 1, 8, 7, 2});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              ElementsAreArray({15.f, 0.f, 1.f, 8.f, 7.f, 2.f}));
}

TEST(CastOpModel, CastOddUint4ToFloat) {
  CastOpModel m({TensorType_UINT4, {7}}, {TensorType_FLOAT32, {7}});
  m.SetUInt4Input({15, 0, 1, 8, 7, 2, 12});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              ElementsAreArray({15.f, 0.f, 1.f, 8.f, 7.f, 2.f, 12.f}));
}

#if defined(TFLITE_ENABLE_EXTRA_REFERENCE_KERNELS)
TEST(CastOpModel, CastUint4ToFloat8E4M3FN) {
  TestCastUInt4ToFloat8<float8_internal::Float8E4M3FN>(
      TensorType_FLOAT8_E4M3FN);
}

TEST(CastOpModel, CastUint4ToFloat8E5M2) {
  TestCastUInt4ToFloat8<float8_internal::Float8E5M2>(TensorType_FLOAT8_E5M2);
}
#endif

TEST(CastOpModel, CastFloatToUint4) {
  CastOpModel m({TensorType_FLOAT32, {1, 6}}, {TensorType_UINT4, {1, 6}});
  m.PopulateTensor<float>(m.input(), {15.f, 0.f, 1.f, 8.f, 7.f, 2.f});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  std::vector<int8_t> unpacked(6);
  tensor_utils::UnpackPackedIntToInt8(
      reinterpret_cast<const int8_t*>(m.GetOutputTensor(0)->data.int8), 6,
      /*bit_width=*/4, unpacked.data(), /*unpack_unsigned=*/true);
  EXPECT_THAT(unpacked, ElementsAreArray({15, 0, 1, 8, 7, 2}));
}

TEST(CastOpModel, CastConstInputCachingWorks) {
  // This tests the implementation of a performance optimization. If that
  // optimization is changed, this test will likely break/need to be updated.
  //
  // We are relying on the fact that casting a constant input can be cached and
  // that the output tensor does not need to be updated on every call.
  CastOpModel m({TensorType_INT8, {2, 3}},
                std::vector<int8_t>{10, 20, 30, 40, 50, 60},
                {TensorType_FLOAT32, {2, 3}});
  EXPECT_EQ(m.GetOutputTensor(0)->allocation_type, kTfLiteArenaRwPersistent);
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              ElementsAreArray({10, 20, 30, 40, 50, 60}));
  // We are cheating here. If the values of the output tensor are cached then if
  // we modify the cache and call the op again the output tensor values should
  // not change.
  float* output_data =
      reinterpret_cast<float*>(m.GetOutputTensor(0)->data.data);
  for (int i = 0; i < 6; ++i) {
    ++output_data[i];
  }
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              ElementsAreArray({11, 21, 31, 41, 51, 61}));
}

TEST(CastOpModel, CastInt8ToFloat) {
  CastOpModel m({TensorType_INT8, {4}}, {TensorType_FLOAT32, {4}});
  m.PopulateTensor<int8_t>(m.input(), {-4, 0, 4, 127});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              Pointwise(FloatingPointEq(), {-4.f, 0.f, 4.f, 127.f}));
}

TEST(CastOpModel, CastQuantizedInt8ToFloat) {
  CastOpModel m({TensorType_INT8,
                 {4},
                 /*min=*/0,
                 /*max=*/0,
                 /*scale=*/0.25f,
                 /*zero_point=*/2},
                {TensorType_FLOAT32, {4}});
  m.PopulateTensor<int8_t>(m.input(), {-4, 0, 4, 12});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              Pointwise(FloatingPointEq(), {-4.f, 0.f, 4.f, 12.f}));
}

TEST(CastOpModel, CastQuantizedUInt8ToFloat) {
  CastOpModel m({TensorType_UINT8,
                 {4},
                 /*min=*/0,
                 /*max=*/0,
                 /*scale=*/0.5f,
                 /*zero_point=*/10},
                {TensorType_FLOAT32, {4}});
  m.PopulateTensor<uint8_t>(m.input(), {0, 10, 20, 40});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<float>(m.output()),
              Pointwise(FloatingPointEq(), {0.f, 10.f, 20.f, 40.f}));
}

TEST(CastOpModel, CastInt32ToQuantizedInt8) {
  CastOpModel m({TensorType_INT32, {4}}, {TensorType_INT8,
                                          {4},
                                          /*min=*/0,
                                          /*max=*/0,
                                          /*scale=*/0.25f,
                                          /*zero_point=*/2});
  m.PopulateTensor<int32_t>(m.input(), {-4, 0, 4, 12});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int8_t>(m.output()),
              ElementsAreArray({-4, 0, 4, 12}));
}

TEST(CastOpModel, CastQuantizedInt8ToQuantizedInt8) {
  CastOpModel m({TensorType_INT8,
                 {4},
                 /*min=*/0,
                 /*max=*/0,
                 /*scale=*/0.25f,
                 /*zero_point=*/2},
                {TensorType_INT8,
                 {4},
                 /*min=*/0,
                 /*max=*/0,
                 /*scale=*/0.5f,
                 /*zero_point=*/-3});
  m.PopulateTensor<int8_t>(m.input(), {-4, 0, 4, 12});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int8_t>(m.output()),
              ElementsAreArray({-4, 0, 4, 12}));
}

TEST(CastOpModel, CastBFloat16ToInt32) {
  CastOpModel m({TensorType_BFLOAT16, {4}}, {TensorType_INT32, {4}});
  m.PopulateTensor<Eigen::bfloat16>(m.input(),
                                    {static_cast<Eigen::bfloat16>(-1.75f),
                                     static_cast<Eigen::bfloat16>(-0.75f),
                                     static_cast<Eigen::bfloat16>(0.75f),
                                     static_cast<Eigen::bfloat16>(1.75f)});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int32_t>(m.output()),
              ElementsAreArray({-1, 0, 0, 1}));
}

TEST(CastOpModel, CastBFloat16ToInt8) {
  CastOpModel m({TensorType_BFLOAT16, {4}}, {TensorType_INT8, {4}});
  m.PopulateTensor<Eigen::bfloat16>(m.input(),
                                    {static_cast<Eigen::bfloat16>(-1.75f),
                                     static_cast<Eigen::bfloat16>(-0.75f),
                                     static_cast<Eigen::bfloat16>(0.75f),
                                     static_cast<Eigen::bfloat16>(1.75f)});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int8_t>(m.output()),
              ElementsAreArray({-1, 0, 0, 1}));
}

TEST(CastOpModel, CastBFloat16ToUInt8) {
  CastOpModel m({TensorType_BFLOAT16, {4}}, {TensorType_UINT8, {4}});
  m.PopulateTensor<Eigen::bfloat16>(
      m.input(),
      {static_cast<Eigen::bfloat16>(0.75f), static_cast<Eigen::bfloat16>(1.75f),
       static_cast<Eigen::bfloat16>(2.75f),
       static_cast<Eigen::bfloat16>(3.75f)});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<uint8_t>(m.output()),
              ElementsAreArray({0, 1, 2, 3}));
}

TEST(CastOpModel, CastFloat64ToInt32) {
  CastOpModel m({TensorType_FLOAT64, {4}}, {TensorType_INT32, {4}});
  m.PopulateTensor<double>(m.input(), {-1.75, -0.75, 0.75, 1.75});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int32_t>(m.output()),
              ElementsAreArray({-1, 0, 0, 1}));
}

TEST(CastOpModel, CastFloat64ToInt8) {
  CastOpModel m({TensorType_FLOAT64, {4}}, {TensorType_INT8, {4}});
  m.PopulateTensor<double>(m.input(), {-1.75, -0.75, 0.75, 1.75});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<int8_t>(m.output()),
              ElementsAreArray({-1, 0, 0, 1}));
}

TEST(CastOpModel, CastFloat64ToUInt8) {
  CastOpModel m({TensorType_FLOAT64, {4}}, {TensorType_UINT8, {4}});
  m.PopulateTensor<double>(m.input(), {0.75, 1.75, 2.75, 3.75});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.ExtractVector<uint8_t>(m.output()),
              ElementsAreArray({0, 1, 2, 3}));
}

}  // namespace
}  // namespace tflite
