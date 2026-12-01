/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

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
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "benchmark/benchmark.h"  // from @com_google_benchmark
#include "Eigen/Core"  // from @eigen_archive
#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/core/interpreter.h"
#include "tensorflow/lite/kernels/subgraph_test_util.h"
#include "tensorflow/lite/kernels/test_util.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/types/half.h"

namespace tflite {
namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;

class DynamicUpdateSliceOpModel : public SingleOpModel {
 public:
  DynamicUpdateSliceOpModel(const TensorData& operand, const TensorData& update,
                            const TensorData& start_indices) {
    input_ = AddInput(operand);
    update_ = AddInput(update);
    start_indices_ = AddInput(start_indices);
    output_ = AddOutput(operand.type);
    SetBuiltinOp(BuiltinOperator_DYNAMIC_UPDATE_SLICE,
                 BuiltinOptions_DynamicUpdateSliceOptions,
                 CreateDynamicUpdateSliceOptions(builder_).Union());
    BuildInterpreter(
        {GetShape(input_), GetShape(update_), GetShape(start_indices_)});
  }

  template <typename T>
  void SetInput(std::initializer_list<T> data) {
    PopulateTensor<T>(input_, data);
  }

  template <typename T>
  void SetUpdate(std::initializer_list<T> data) {
    PopulateTensor<T>(update_, data);
  }

  void SetStringInput(std::initializer_list<string> data) {
    PopulateStringTensor(input_, data);
  }

  template <typename T>
  void SetStartIndices(std::initializer_list<T> data) {
    PopulateTensor<T>(start_indices_, data);
  }

  template <typename T>
  void SetInput(const std::vector<T>& data) {
    PopulateTensor<T>(input_, data);
  }

  template <typename T>
  void SetUpdate(const std::vector<T>& data) {
    PopulateTensor<T>(update_, data);
  }

  template <typename T>
  void SetStartIndices(const std::vector<T>& data) {
    PopulateTensor<T>(start_indices_, data);
  }

  template <typename T>
  std::vector<T> GetOutput() {
    return ExtractVector<T>(output_);
  }

  std::vector<string> GetStringOutput() {
    return ExtractVector<string>(output_);
  }
  std::vector<int> GetOutputShape() { return GetTensorShape(output_); }

  void Populate4bit(int index, std::initializer_list<int8_t> data) {
    TfLiteTensor* t = interpreter_->tensor(index);
    ASSERT_NE(t, nullptr);
    ASSERT_NE(t->data.data, nullptr);
    const size_t packed_bytes = (data.size() + 1) / 2;
    ASSERT_GE(t->bytes, packed_bytes);
    std::vector<uint8_t> packed(packed_bytes, 0);
    size_t i = 0;
    for (int8_t val : data) {
      const uint8_t nibble = static_cast<uint8_t>(val) & 0x0F;
      if (i % 2 == 0) {
        packed[i / 2] |= nibble;
      } else {
        packed[i / 2] |= static_cast<uint8_t>(nibble << 4);
      }
      ++i;
    }
    std::memcpy(t->data.data, packed.data(), packed_bytes);
  }

  void SetInput4bit(std::initializer_list<int8_t> data) {
    Populate4bit(input_, data);
  }

  void SetUpdate4bit(std::initializer_list<int8_t> data) {
    Populate4bit(update_, data);
  }

  std::vector<int8_t> GetOutput4bit() {
    TfLiteTensor* t = interpreter_->tensor(output_);
    std::vector<int8_t> output;
    int num_elements = 1;
    for (int i = 0; i < t->dims->size; ++i) {
      num_elements *= t->dims->data[i];
    }
    output.resize(num_elements);
    const int8_t* raw = reinterpret_cast<const int8_t*>(t->data.raw);
    for (int i = 0; i < num_elements; ++i) {
      if (i % 2 == 0) {
        output[i] = raw[i / 2] & 0x0F;
        if (output[i] & 0x08) output[i] |= 0xF0;
      } else {
        output[i] = (raw[i / 2] >> 4) & 0x0F;
        if (output[i] & 0x08) output[i] |= 0xF0;
      }
    }
    return output;
  }

  std::vector<uint8_t> GetOutputUint4() {
    TfLiteTensor* t = interpreter_->tensor(output_);
    int num_elements = 1;
    for (int i = 0; i < t->dims->size; ++i) {
      num_elements *= t->dims->data[i];
    }
    std::vector<uint8_t> output(num_elements);
    const uint8_t* raw = static_cast<const uint8_t*>(t->data.data);
    for (int i = 0; i < num_elements; ++i) {
      if (i % 2 == 0) {
        output[i] = raw[i / 2] & 0x0F;
      } else {
        output[i] = (raw[i / 2] >> 4) & 0x0F;
      }
    }
    return output;
  }

 protected:
  int input_;
  int update_;
  int start_indices_;
  int output_;
};

TEST(DynamicUpdateSliceOpTest, SimpleTestF32InPlaceInput) {
  DynamicUpdateSliceOpModel m({TensorType_FLOAT32, {3, 3}},
                              {TensorType_FLOAT32, {2, 1}},
                              {TensorType_INT32, {2}});
  m.SetInput<float>({1, 2, 3,  //
                     4, 5, 6,  //
                     7, 8, 9});
  m.SetUpdate<float>({-1, -2});
  m.SetStartIndices<int32_t>({1, 1});
  const int kInplaceInputTensorIdx = 0;
  const int kInplaceOutputTensorIdx = 0;
  const TfLiteTensor* input_tensor = m.GetInputTensor(kInplaceInputTensorIdx);
  TfLiteTensor* output_tensor = m.GetOutputTensor(kInplaceOutputTensorIdx);
  output_tensor->data.data = input_tensor->data.data;
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput<float>(),
              ElementsAreArray(ArrayFloatNear({1, 2, 3,   //
                                               4, -1, 6,  //
                                               7, -2, 9})));
  EXPECT_EQ(output_tensor->data.data, input_tensor->data.data);
}

TEST(DynamicUpdateSliceOpTest, SimpleTestF16InPlaceInput) {
  DynamicUpdateSliceOpModel m({TensorType_FLOAT16, {3, 3}},
                              {TensorType_FLOAT16, {2, 1}},
                              {TensorType_INT32, {2}});
  m.SetInput<half>({half(1), half(2), half(3), half(4), half(5), half(6),
                    half(7), half(8), half(9)});
  m.SetUpdate<half>({half(-1), half(-2)});
  m.SetStartIndices<int32_t>({1, 1});
  const int kInplaceInputTensorIdx = 0;
  const int kInplaceOutputTensorIdx = 0;
  const TfLiteTensor* input_tensor = m.GetInputTensor(kInplaceInputTensorIdx);
  TfLiteTensor* output_tensor = m.GetOutputTensor(kInplaceOutputTensorIdx);
  output_tensor->data.data = input_tensor->data.data;
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput<half>(),
              ElementsAreArray(
                  ArrayFloatNear({half(1), half(2), half(3), half(4), half(-1),
                                  half(6), half(7), half(-2), half(9)})));
  EXPECT_EQ(output_tensor->data.data, input_tensor->data.data);
}

TEST(DynamicUpdateSliceOpTest, SimpleTestBF16) {
  DynamicUpdateSliceOpModel m({TensorType_BFLOAT16, {3, 3}},
                              {TensorType_BFLOAT16, {2, 1}},
                              {TensorType_INT32, {2}});
  m.SetInput<Eigen::bfloat16>(
      {Eigen::bfloat16(1.0f), Eigen::bfloat16(2.0f), Eigen::bfloat16(3.0f),
       Eigen::bfloat16(4.0f), Eigen::bfloat16(5.0f), Eigen::bfloat16(6.0f),
       Eigen::bfloat16(7.0f), Eigen::bfloat16(8.0f), Eigen::bfloat16(9.0f)});
  m.SetUpdate<Eigen::bfloat16>(
      {Eigen::bfloat16(-1.0f), Eigen::bfloat16(-2.0f)});
  m.SetStartIndices<int32_t>({1, 1});
  const int kInplaceInputTensorIdx = 0;
  const int kInplaceOutputTensorIdx = 0;
  const TfLiteTensor* input_tensor = m.GetInputTensor(kInplaceInputTensorIdx);
  TfLiteTensor* output_tensor = m.GetOutputTensor(kInplaceOutputTensorIdx);
  output_tensor->data.data = input_tensor->data.data;
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      m.GetOutput<Eigen::bfloat16>(),
      ElementsAreArray(ArrayFloatNear(
          {Eigen::bfloat16(1.0f), Eigen::bfloat16(2.0f), Eigen::bfloat16(3.0f),
           Eigen::bfloat16(4.0f), Eigen::bfloat16(-1.0f), Eigen::bfloat16(6.0f),
           Eigen::bfloat16(7.0f), Eigen::bfloat16(-2.0f),
           Eigen::bfloat16(9.0f)})));
  EXPECT_EQ(output_tensor->data.data, input_tensor->data.data);
}

TEST(DynamicUpdateSliceOpTest, SimpleTestF32) {
  DynamicUpdateSliceOpModel m({TensorType_FLOAT32, {3, 3}},
                              {TensorType_FLOAT32, {2, 1}},
                              {TensorType_INT32, {2}});
  m.SetInput<float>({1, 2, 3,  //
                     4, 5, 6,  //
                     7, 8, 9});
  m.SetUpdate<float>({-1, -2});
  m.SetStartIndices<int32_t>({1, 1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput<float>(),
              ElementsAreArray(ArrayFloatNear({1, 2, 3,   //
                                               4, -1, 6,  //
                                               7, -2, 9})));
}

TEST(DynamicUpdateSliceOpTest, SimpleTestI1) {
  DynamicUpdateSliceOpModel m({TensorType_BOOL, {3, 3}},
                              {TensorType_BOOL, {2, 1}},
                              {TensorType_INT32, {2}});
  m.SetInput<bool>({true, true, true,  //
                    true, true, true,  //
                    true, true, true});
  m.SetUpdate<bool>({false, false});
  m.SetStartIndices<int32_t>({1, 1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput<bool>(), ElementsAreArray({true, true, true,   //
                                                     true, false, true,  //
                                                     true, false, true}));
}

TEST(DynamicUpdateSliceOpTest, SimpleTestI8) {
  DynamicUpdateSliceOpModel m({TensorType_INT8, {3, 3}},
                              {TensorType_INT8, {2, 1}},
                              {TensorType_INT32, {2}});
  m.SetInput<int8_t>({1, 2, 3,  //
                      4, 5, 6,  //
                      7, 8, 9});
  m.SetUpdate<int8_t>({-1, -2});
  m.SetStartIndices<int32_t>({1, 1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAreArray({1, 2, 3,   //
                                                       4, -1, 6,  //
                                                       7, -2, 9}));
}

TEST(DynamicUpdateSliceOpTest, SimpleTestInt4) {
  DynamicUpdateSliceOpModel m({TensorType_INT4, {3, 3}},
                              {TensorType_INT4, {1, 2}},
                              {TensorType_INT32, {2}});
  // Values must be in [-8, 7] range for 4-bit.
  m.SetInput4bit({1, 2, 3,  //
                  4, 5, 6,  //
                  7, 0, 1});
  m.SetUpdate4bit({-1, -2});
  m.SetStartIndices<int32_t>({1, 1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput4bit(), ElementsAreArray({1, 2, 3,    //
                                                   4, -1, -2,  //
                                                   7, 0, 1}));
}

TEST(DynamicUpdateSliceOpTest, SimpleTestUInt4) {
  DynamicUpdateSliceOpModel m({TensorType_UINT4, {3, 3}},
                              {TensorType_UINT4, {1, 2}},
                              {TensorType_INT32, {2}});
  // Values cover the full unsigned 4-bit [0, 15] range.
  m.SetInput4bit({0, 1, 2,   //
                  8, 9, 10,  //
                  13, 14, 15});
  m.SetUpdate4bit({11, 12});
  m.SetStartIndices<int32_t>({1, 1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutputUint4(), ElementsAreArray({0, 1, 2,    //
                                                    8, 11, 12,  //
                                                    13, 14, 15}));
}

TEST(DynamicUpdateSliceOpTest, SimpleTestI16) {
  DynamicUpdateSliceOpModel m({TensorType_INT16, {3, 3}},
                              {TensorType_INT16, {2, 1}},
                              {TensorType_INT32, {2}});
  m.SetInput<int16_t>({1, 2, 3,  //
                       4, 5, 6,  //
                       7, 8, 9});
  m.SetUpdate<int16_t>({-1, -2});
  m.SetStartIndices<int32_t>({1, 1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput<int16_t>(), ElementsAreArray({1, 2, 3,   //
                                                        4, -1, 6,  //
                                                        7, -2, 9}));
}

TEST(DynamicUpdateSliceOpTest, SimpleTestI32) {
  DynamicUpdateSliceOpModel m({TensorType_INT32, {3, 3}},
                              {TensorType_INT32, {2, 1}},
                              {TensorType_INT32, {2}});
  m.SetInput<int32_t>({1, 2, 3,  //
                       4, 5, 6,  //
                       7, 8, 9});
  m.SetUpdate<int32_t>({-1, -2});
  m.SetStartIndices<int32_t>({1, 1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput<int32_t>(), ElementsAreArray({1, 2, 3,   //
                                                        4, -1, 6,  //
                                                        7, -2, 9}));
}

TEST(DynamicUpdateSliceOpTest, ZeroSizeTestI32) {
  DynamicUpdateSliceOpModel m({TensorType_INT32, {3, 3}},
                              {TensorType_INT32, {2, 0}},
                              {TensorType_INT32, {2}});
  m.SetInput<int32_t>({1, 2, 3,  //
                       4, 5, 6,  //
                       7, 8, 9});
  m.SetStartIndices<int32_t>({1, 1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput<int32_t>(), ElementsAreArray({1, 2, 3,  //
                                                        4, 5, 6,  //
                                                        7, 8, 9}));
}

TEST(DynamicUpdateSliceOpTest, SimpleTestI64) {
  DynamicUpdateSliceOpModel m({TensorType_INT64, {3, 3}},
                              {TensorType_INT64, {2, 1}},
                              {TensorType_INT32, {2}});
  m.SetInput<int64_t>({1, 2, 3,  //
                       4, 5, 6,  //
                       7, 8, 9});
  m.SetUpdate<int64_t>({-1, -2});
  m.SetStartIndices<int32_t>({1, 1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput<int64_t>(), ElementsAreArray({1, 2, 3,   //
                                                        4, -1, 6,  //
                                                        7, -2, 9}));
}

TEST(DynamicUpdateSliceOpTest, SimpleTestI64Indices) {
  DynamicUpdateSliceOpModel m({TensorType_INT64, {3, 3}},
                              {TensorType_INT64, {2, 1}},
                              {TensorType_INT64, {2}});
  m.SetInput<int64_t>({1, 2, 3,  //
                       4, 5, 6,  //
                       7, 8, 9});
  m.SetUpdate<int64_t>({-1, -2});
  m.SetStartIndices<int64_t>({1, 1});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput<int64_t>(), ElementsAreArray({1, 2, 3,   //
                                                        4, -1, 6,  //
                                                        7, -2, 9}));
}

TEST(DynamicUpdateSliceOpTest, BoundaryTest) {
  DynamicUpdateSliceOpModel m({TensorType_FLOAT32, {3, 3}},
                              {TensorType_FLOAT32, {2, 2}},
                              {TensorType_INT32, {2}});
  m.SetInput<float>({1, 2, 3,  //
                     4, 5, 6,  //
                     7, 8, 9});
  m.SetUpdate<float>({-1, -2,  //
                      -3, -4});
  m.SetStartIndices<int32_t>({2, 2});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput<float>(),
              ElementsAreArray(ArrayFloatNear({1, 2, 3,    //
                                               4, -1, -2,  //
                                               7, -3, -4})));
}

TEST(DynamicUpdateSliceOpTest, UpdateShapeTooLargeTest) {
  EXPECT_DEATH_IF_SUPPORTED(
      DynamicUpdateSliceOpModel({TensorType_FLOAT32, {3, 3}},
                                {TensorType_FLOAT32, {4, 2}},
                                {TensorType_INT32, {2}}),
      "SizeOfDimension\\(update, i\\) <= SizeOfDimension\\(operand, "
      "i\\) was not true.");
}

// Sets up an interpreter and a graph to test inplace use of input tensors for
// the operation's output.
class DynamicUpdateSliceGraphModel {
 public:
  static constexpr struct InPlaceGraph {
  } kInPlaceGraph{};
  static constexpr struct NotInPlaceGraph {
  } kNotInPlaceGraph{};

  DynamicUpdateSliceGraphModel(InPlaceGraph, bool multiple_consumers) {
    builder_.BuildInplaceDynamicUpdateSliceSubgraph(
        interpreter_.primary_subgraph(), multiple_consumers);
    SetUpInterpreter();
  }

  explicit DynamicUpdateSliceGraphModel(NotInPlaceGraph) {
    builder_.BuildInputDynamicUpdateSliceSubgraph(
        interpreter_.primary_subgraph());
    SetUpInterpreter();
  }

  void SetUpInterpreter() {
    interpreter_.ResizeInputTensor(interpreter_.inputs()[0], {2, 3});
    interpreter_.ResizeInputTensor(interpreter_.inputs()[1], {1, 3});
    interpreter_.ResizeInputTensor(interpreter_.inputs()[2], {2});
    CHECK_EQ(interpreter_.AllocateTensors(), kTfLiteOk);
    subgraph_test_util::FillIntTensor(&GetInputTensor(0), {0, 0, 0, 0, 0, 0});
    subgraph_test_util::FillIntTensor(&GetInputTensor(1), {3, 3, 3});
    subgraph_test_util::FillIntTensor(&GetInputTensor(2), {1, 0});
  }

  Interpreter& GetInterpreter() { return interpreter_; }

  // Get a tensor given its internal index.
  TfLiteTensor& GetTensor(int index) { return *interpreter_.tensor(index); }

  // Get an input tensor given the declaration order.
  TfLiteTensor& GetInputTensor(int index) {
    return GetTensor(interpreter_.inputs()[index]);
  }

  // Get an output tensor given the declaration order.
  TfLiteTensor& GetOutputTensor(int index) {
    return GetTensor(interpreter_.outputs()[index]);
  }

 protected:
  Interpreter interpreter_;
  // The builder serves as an RAII guard for some of the tensor buffers and must
  // live until the end of the test.
  subgraph_test_util::SubgraphBuilder builder_;
};

absl::Span<int> ShapeOf(const TfLiteTensor& tensor) {
  if (!tensor.dims) {
    return {};
  }
  return absl::Span<int>(tensor.dims->data, tensor.dims->size);
}

template <class T>
absl::Span<int32_t> DataOf(const TfLiteTensor& tensor) {
  return absl::Span<int>(tensor.data.i32, tensor.bytes / sizeof(T));
}

TEST(DynamicUpdateSliceOpTest, DoNotReuseGraphInputBuffer) {
  auto model = DynamicUpdateSliceGraphModel(
      DynamicUpdateSliceGraphModel::kNotInPlaceGraph);
  ASSERT_EQ(model.GetInterpreter().Invoke(), kTfLiteOk);

  const TfLiteTensor& output = model.GetOutputTensor(0);
  EXPECT_THAT(ShapeOf(output), ElementsAre(2, 3));
  EXPECT_THAT(DataOf<int32_t>(output), ElementsAre(1, 1, 1, 4, 4, 4));

  const TfLiteTensor& input0 = model.GetInputTensor(0);
  const TfLiteTensor& intermediate = model.GetTensor(5);
  EXPECT_NE(input0.data.data, intermediate.data.data);
}

TEST(DynamicUpdateSliceOpTest, OnlyShareBufferForASingleConsumer) {
  for (bool multiple_consumers : {true, false}) {
    auto model = DynamicUpdateSliceGraphModel(
        DynamicUpdateSliceGraphModel::kInPlaceGraph, multiple_consumers);
    ASSERT_EQ(model.GetInterpreter().Invoke(), kTfLiteOk);

    const TfLiteTensor& output = model.GetOutputTensor(0);
    EXPECT_THAT(ShapeOf(output), ElementsAre(2, 3));
    EXPECT_THAT(DataOf<int32_t>(output), ElementsAre(2, 2, 2, 4, 4, 4));

    const TfLiteTensor& intermediate0 = model.GetTensor(5);
    const TfLiteTensor& intermediate1 = model.GetTensor(6);
    if (multiple_consumers) {
      EXPECT_NE(intermediate0.data.data, intermediate1.data.data);
    } else {
      EXPECT_EQ(intermediate0.data.data, intermediate1.data.data);
    }
  }
}

}  // namespace
}  // namespace tflite

void BM_DynamicUpdateSlice(benchmark::State& state) {
  const int batch = state.range(0);
  const int seq_len = state.range(1);
  const int hidden_size = state.range(2);
  const int update_len = state.range(3);

  tflite::DynamicUpdateSliceOpModel m(
      {tflite::TensorType_FLOAT32, {batch, seq_len, hidden_size}},
      {tflite::TensorType_FLOAT32, {batch, update_len, hidden_size}},
      {tflite::TensorType_INT32, {3}});

  std::vector<float> input_data(batch * seq_len * hidden_size, 1.0f);
  std::vector<float> update_data(batch * update_len * hidden_size, 2.0f);
  m.SetInput(input_data);
  m.SetUpdate(update_data);
  m.SetStartIndices<int32_t>({0, seq_len / 2, 0});

  for (auto _ : state) {
    m.Invoke();
  }
}
BENCHMARK(BM_DynamicUpdateSlice)
    ->Args({1, 384, 1024, 1})
    ->Args({1, 384, 1024, 10})
    ->Args({1, 384, 1024, 100});
