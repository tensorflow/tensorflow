/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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
#include <stddef.h>
#include <stdint.h>

#include <initializer_list>
#include <limits>
#include <map>
#include <numeric>
#include <type_traits>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "tensorflow/lite/c/c_api_types.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/test_util.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/string_type.h"
#include "tensorflow/lite/types/half.h"

namespace tflite {

namespace ops {
namespace builtin {

TfLiteRegistration* Register_BATCH_MATMUL_REF();

}  // namespace builtin
}  // namespace ops

namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;

template <typename T>
tflite::TensorType GetTFLiteType() {
  if (std::is_same<T, int8_t>::value) {
    return TensorType_INT8;
  }
  if (std::is_same<T, int16_t>::value) {
    return TensorType_INT16;
  }
  if (std::is_same<T, int32_t>::value) {
    return TensorType_INT32;
  }
  return TensorType_FLOAT32;
}

template <typename T>
class BatchMatMulOpModel : public SingleOpModel {
 public:
  BatchMatMulOpModel(const TensorData& lhs, const TensorData& rhs,
                     bool adj_x = false, bool adj_y = false,
                     bool allocate_and_delegate = true) {
    lhs_id_ = AddInput(lhs);
    rhs_id_ = AddInput(rhs);
    output_id_ = AddOutput(GetTFLiteType<T>());
    SetBuiltinOp(BuiltinOperator_BATCH_MATMUL,
                 BuiltinOptions_BatchMatMulOptions,
                 CreateBatchMatMulOptions(builder_, adj_x, adj_y).Union());
    BuildInterpreter({GetShape(lhs_id_), GetShape(rhs_id_)}, /*num_threads=*/-1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/true, allocate_and_delegate);
  }

  int lhs() const { return lhs_id_; }
  int rhs() const { return rhs_id_; }
  std::vector<T> GetOutput() { return ExtractVector<T>(output_id_); }
  std::vector<int32_t> GetOutputShape() { return GetTensorShape(output_id_); }

 protected:
  int lhs_id_;
  int rhs_id_;
  int output_id_;
};

TEST(BatchMatMulOpTest, Float32Test_Ones) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {3, 2, 1, 4}},
                                  {TensorType_FLOAT32, {3, 1, 4, 1}});
  std::vector<float> lhs(24);
  std::iota(lhs.begin(), lhs.end(), 1);
  std::vector<float> rhs(12);
  std::iota(rhs.begin(), rhs.end(), 1);
  std::vector<float> res{30, 70, 278, 382, 782, 950};
  model.PopulateTensor<float>(model.lhs(), lhs);
  model.PopulateTensor<float>(model.rhs(), rhs);
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput(), ElementsAreArray(res));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({3, 2, 1, 1}));
}

TEST(BatchMatMulOpTest, Float32Test_Flatten) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {3, 2, 2, 4}},
                                  {TensorType_FLOAT32, {3, 1, 4, 1}});
  std::vector<float> lhs(48);
  std::iota(lhs.begin(), lhs.end(), 1);
  std::vector<float> rhs(12);
  std::iota(rhs.begin(), rhs.end(), 1);
  std::vector<float> res{30,  70,  110,  150,  486,  590,
                         694, 798, 1454, 1622, 1790, 1958};
  model.PopulateTensor<float>(model.lhs(), lhs);
  model.PopulateTensor<float>(model.rhs(), rhs);
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput(), ElementsAreArray(res));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({3, 2, 2, 1}));
}

TEST(BatchMatMulOpTest, Float32Test_Simple) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {1, 2, 3}},
                                  {TensorType_FLOAT32, {1, 3, 4}});
  model.PopulateTensor<float>(model.lhs(), {1, 2, 3, 4, 5, 6});
  model.PopulateTensor<float>(model.rhs(),
                              {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18});
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput(),
              Pointwise(FloatingPointEq(),
                        {74., 80., 86., 92., 173., 188., 203., 218.}));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({1, 2, 4}));
}

TEST(BatchMatMulOpTest, Int8Test_Simple) {
  BatchMatMulOpModel<int32_t> model({TensorType_INT8, {1, 2, 3}},
                                    {TensorType_INT8, {1, 3, 4}});
  model.PopulateTensor<int8_t>(model.lhs(), {1, 2, 3, 4, 5, 6});
  model.PopulateTensor<int8_t>(model.rhs(),
                               {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18});
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput(),
              ElementsAreArray({74, 80, 86, 92, 173, 188, 203, 218}));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({1, 2, 4}));
}

TEST(BatchMatMulOpTest, Int8Test_LargeElement) {
  BatchMatMulOpModel<int32_t> model({TensorType_INT8, {1, 2, 3}},
                                    {TensorType_INT8, {1, 3, 4}});
  model.PopulateTensor<int8_t>(model.lhs(), {121, 122, 123, 124, 125, 126});
  model.PopulateTensor<int8_t>(model.rhs(), {117, 118, 119, 110, 111, 112, 113,
                                             114, 115, 116, 117, 118});
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput(),
              ElementsAreArray(
                  {41844, 42210, 42576, 41732, 42873, 43248, 43623, 42758}));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({1, 2, 4}));
}

TEST(BatchMatMulOpTest, Float32Test_SimpleRHSAdjoint) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {1, 2, 3}},
                                  {TensorType_FLOAT32, {1, 4, 3}}, false, true);
  model.PopulateTensor<float>(model.lhs(), {1, 2, 3, 4, 5, 6});
  model.PopulateTensor<float>(model.rhs(),
                              {7, 11, 15, 8, 12, 16, 9, 13, 17, 10, 14, 18});
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput(),
              Pointwise(FloatingPointEq(),
                        {74., 80., 86., 92., 173., 188., 203., 218.}));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({1, 2, 4}));
}

TEST(BatchMatMulOpTest, Float32Test_SimpleLHSAdjoint) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {1, 3, 2}},
                                  {TensorType_FLOAT32, {1, 3, 4}}, true, false);
  model.PopulateTensor<float>(model.lhs(), {1, 4, 2, 5, 3, 6});
  model.PopulateTensor<float>(model.rhs(),
                              {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18});
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput(),
              Pointwise(FloatingPointEq(),
                        {74., 80., 86., 92., 173., 188., 203., 218.}));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({1, 2, 4}));
}

TEST(BatchMatMulOpTest, Float32Test_BatchSizeTwo) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {2, 2, 3}},
                                  {TensorType_FLOAT32, {2, 3, 4}});
  model.PopulateTensor<float>(model.lhs(),
                              {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  model.PopulateTensor<float>(model.rhs(),
                              {7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18,
                               19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30});
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput(),
              Pointwise(FloatingPointEq(),
                        {74., 80., 86., 92., 173., 188., 203., 218., 560., 584.,
                         608., 632., 767., 800., 833., 866.}));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({2, 2, 4}));
}

TEST(BatchMatMulOpTest, Float32Test_Broadcast) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {2, 2, 3}},
                                  {TensorType_FLOAT32, {3, 4}});
  model.PopulateTensor<float>(model.lhs(),
                              {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  model.PopulateTensor<float>(model.rhs(),
                              {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18});

  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput(),
              Pointwise(FloatingPointEq(),
                        {74., 80., 86., 92., 173., 188., 203., 218., 272., 296.,
                         320., 344., 371., 404., 437., 470.}));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({2, 2, 4}));
}

TEST(BatchMatMulOpTest, Float32Test_BroadcastLHSAdjoint) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {2, 3, 2}},
                                  {TensorType_FLOAT32, {3, 4}}, true, false);
  model.PopulateTensor<float>(model.lhs(),
                              {1, 4, 2, 5, 3, 6, 7, 10, 8, 11, 9, 12});
  model.PopulateTensor<float>(model.rhs(),
                              {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18});

  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput(),
              Pointwise(FloatingPointEq(),
                        {74., 80., 86., 92., 173., 188., 203., 218., 272., 296.,
                         320., 344., 371., 404., 437., 470.}));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({2, 2, 4}));
}

TEST(BatchMatMulOpTest, Float32Test_Broadcast2) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {2, 1, 3, 2}},
                                  {TensorType_FLOAT32, {3, 2, 4}});
  model.PopulateTensor<float>(model.lhs(),
                              {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  model.PopulateTensor<float>(model.rhs(),
                              {7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18,
                               19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30});

  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      model.GetOutput(),
      Pointwise(
          FloatingPointEq(),
          {29.,  32.,  35.,  38.,  65.,  72.,  79.,  86.,  101., 112., 123.,
           134., 53.,  56.,  59.,  62.,  121., 128., 135., 142., 189., 200.,
           211., 222., 77.,  80.,  83.,  86.,  177., 184., 191., 198., 277.,
           288., 299., 310., 137., 152., 167., 182., 173., 192., 211., 230.,
           209., 232., 255., 278., 257., 272., 287., 302., 325., 344., 363.,
           382., 393., 416., 439., 462., 377., 392., 407., 422., 477., 496.,
           515., 534., 577., 600., 623., 646.}));

  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({2, 3, 3, 4}));
}

TEST(BatchMatMulOpTest, Float32Test_Broadcast2LHSAdjoint) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {2, 1, 2, 3}},
                                  {TensorType_FLOAT32, {3, 2, 4}}, true, false);
  model.PopulateTensor<float>(model.lhs(),
                              {1, 3, 5, 2, 4, 6, 7, 9, 11, 8, 10, 12});
  model.PopulateTensor<float>(model.rhs(),
                              {7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18,
                               19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30});

  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      model.GetOutput(),
      Pointwise(
          FloatingPointEq(),
          {29.,  32.,  35.,  38.,  65.,  72.,  79.,  86.,  101., 112., 123.,
           134., 53.,  56.,  59.,  62.,  121., 128., 135., 142., 189., 200.,
           211., 222., 77.,  80.,  83.,  86.,  177., 184., 191., 198., 277.,
           288., 299., 310., 137., 152., 167., 182., 173., 192., 211., 230.,
           209., 232., 255., 278., 257., 272., 287., 302., 325., 344., 363.,
           382., 393., 416., 439., 462., 377., 392., 407., 422., 477., 496.,
           515., 534., 577., 600., 623., 646.}));

  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({2, 3, 3, 4}));
}

TEST(BatchMatMulOpTest, Float32Test_Broadcast2RHSAdjoint) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {2, 1, 3, 2}},
                                  {TensorType_FLOAT32, {3, 4, 2}}, false, true);
  model.PopulateTensor<float>(model.lhs(),
                              {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  model.PopulateTensor<float>(model.rhs(),
                              {7,  11, 8,  12, 9,  13, 10, 14, 15, 19, 16, 20,
                               17, 21, 18, 22, 23, 27, 24, 28, 25, 29, 26, 30});
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      model.GetOutput(),
      Pointwise(
          FloatingPointEq(),
          {29.,  32.,  35.,  38.,  65.,  72.,  79.,  86.,  101., 112., 123.,
           134., 53.,  56.,  59.,  62.,  121., 128., 135., 142., 189., 200.,
           211., 222., 77.,  80.,  83.,  86.,  177., 184., 191., 198., 277.,
           288., 299., 310., 137., 152., 167., 182., 173., 192., 211., 230.,
           209., 232., 255., 278., 257., 272., 287., 302., 325., 344., 363.,
           382., 393., 416., 439., 462., 377., 392., 407., 422., 477., 496.,
           515., 534., 577., 600., 623., 646.}));

  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({2, 3, 3, 4}));
}

TEST(BatchMatMulOpTest, Float32Test_Broadcast2BothAdjoint) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {2, 1, 2, 3}},
                                  {TensorType_FLOAT32, {3, 4, 2}}, true, true);
  model.PopulateTensor<float>(model.lhs(),
                              {1, 3, 5, 2, 4, 6, 7, 9, 11, 8, 10, 12});
  model.PopulateTensor<float>(model.rhs(),
                              {7,  11, 8,  12, 9,  13, 10, 14, 15, 19, 16, 20,
                               17, 21, 18, 22, 23, 27, 24, 28, 25, 29, 26, 30});
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      model.GetOutput(),
      Pointwise(
          FloatingPointEq(),
          {29.,  32.,  35.,  38.,  65.,  72.,  79.,  86.,  101., 112., 123.,
           134., 53.,  56.,  59.,  62.,  121., 128., 135., 142., 189., 200.,
           211., 222., 77.,  80.,  83.,  86.,  177., 184., 191., 198., 277.,
           288., 299., 310., 137., 152., 167., 182., 173., 192., 211., 230.,
           209., 232., 255., 278., 257., 272., 287., 302., 325., 344., 363.,
           382., 393., 416., 439., 462., 377., 392., 407., 422., 477., 496.,
           515., 534., 577., 600., 623., 646.}));

  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({2, 3, 3, 4}));
}

TEST(BatchMatMulOpTest, Float32Test_Broadcast3DAdjXOptimization) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {4, 3, 2, 3, 2}},
                                  {TensorType_FLOAT32, {4, 3, 1, 3, 2}},
                                  /*adj_x=*/true, /*adj_y=*/false);
  std::vector<float> lhs(288);
  for (int i = 0; i < 288; ++i) {
    lhs[i] = (i % 12) + 1;
  }
  std::vector<float> rhs(72);
  for (int i = 0; i < 72; ++i) {
    rhs[i] = (i % 6) + 1;
  }

  std::vector<float> res_block{
      35, 44, 44, 56, 89, 116, 98, 128,
  };
  std::vector<float> res;
  for (int i = 0; i < 12; ++i) {
    res.insert(res.end(), res_block.begin(), res_block.end());
  }

  model.PopulateTensor<float>(model.lhs(), lhs);
  model.PopulateTensor<float>(model.rhs(), rhs);
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput(), ElementsAreArray(res));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({4, 3, 2, 2, 2}));
}

TEST(BatchMatMulOpTest, Float32Test_BroadcastFromRHS) {
  BatchMatMulOpModel<float> model({TensorType_FLOAT32, {4, 5}},
                                  {TensorType_FLOAT32, {3, 1, 5, 2}});
  model.PopulateTensor<float>(
      model.lhs(),
      {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20});
  model.PopulateTensor<float>(
      model.rhs(),
      {7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
       22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36});

  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(
      model.GetOutput(),
      Pointwise(FloatingPointEq(),
                {185., 200., 460.,  500.,  735.,  800.,  1010., 1100.,
                 335., 350., 860.,  900.,  1385., 1450., 1910., 2000.,
                 485., 500., 1260., 1300., 2035., 2100., 2810., 2900.}));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({3, 1, 4, 2}));
}

class ConstRHSBatchMatMulOpModel : public MultiOpModel {
 public:
  ConstRHSBatchMatMulOpModel(const TensorData& lhs,
                             std::initializer_list<int> rhs_shape,
                             std::initializer_list<float> rhs_data,
                             bool adj_x = false, bool adj_y = false) {
    lhs_id_ = AddInput(lhs);
    rhs_id_ = AddConstInput<float>(TensorType_FLOAT32, rhs_data, rhs_shape);
    matmul_output_id_ = AddOutput(lhs.type);
    std::vector<int> matmul_inputs{lhs_id_, rhs_id_};
    std::vector<int> matmul_outputs{matmul_output_id_};
    AddBuiltinOp(BuiltinOperator_BATCH_MATMUL,
                 BuiltinOptions_BatchMatMulOptions,
                 CreateBatchMatMulOptions(builder_, adj_x, adj_y).Union(),
                 matmul_inputs, matmul_outputs);

    // Without following ops (not limited to neg), temporary allocation with
    // kTfLiteArenaRw tends to re-claim the same memory across each evaluation,
    // and no other ops will modify values at that memory address because no
    // other memory allocations take place. Therefore, it's likely that results
    // are correct even if constant transposed RHS is allocated with
    // kTfLiteArenaRw. We thus use a dummy op to make sure constant transposed
    // RHS behaves correctly.
    neg_output_id_ = AddOutput(lhs.type);
    std::vector<int> neg_inputs{matmul_output_id_};
    std::vector<int> neg_outputs{neg_output_id_};
    AddBuiltinOp(BuiltinOperator_NEG, BuiltinOptions_NegOptions,
                 CreateNegOptions(builder_).Union(), neg_inputs, neg_outputs);
    BuildInterpreter({GetShape(lhs_id_), GetShape(rhs_id_)});
  }

  int lhs() const { return lhs_id_; }
  std::vector<float> GetOutput() {
    return ExtractVector<float>(neg_output_id_);
  }
  std::vector<int32_t> GetOutputShape() {
    return GetTensorShape(neg_output_id_);
  }

 protected:
  int lhs_id_;
  int rhs_id_;
  int matmul_output_id_;
  int neg_output_id_;
};

TEST(ConstRHSBatchMatMulOpModel, RHSNotAdjoint) {
  ConstRHSBatchMatMulOpModel model({TensorType_FLOAT32, {1, 6, 2}}, {2, 3},
                                   {6, 3, 7, 4, 6, 9});
  model.PopulateTensor<float>(model.lhs(),
                              {6, 3, 7, 4, 6, 9, 2, 6, 7, 4, 3, 7});
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput(),
              ElementsAreArray({-48, -36, -69, -58, -45, -85, -72, -72, -123,
                                -36, -42, -68, -58, -45, -85, -46, -51, -84}));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({1, 6, 3}));
  // Eval twice to make sure constant transposed RHS is persistent.
  model.PopulateTensor<float>(model.lhs(),
                              {6, 3, 7, 4, 6, 9, 2, 6, 7, 4, 3, 7});
  ASSERT_EQ(model.Invoke(), kTfLiteOk);
  EXPECT_THAT(model.GetOutput(),
              ElementsAreArray({-48, -36, -69, -58, -45, -85, -72, -72, -123,
                                -36, -42, -68, -58, -45, -85, -46, -51, -84}));
  EXPECT_THAT(model.GetOutputShape(), ElementsAreArray({1, 6, 3}));
}

// In the hybrid model the weights are quantized int8. But the input
// and output are expected to be in float precision.
class HybridBatchMatMulOpModel : public SingleOpModel {
 public:
  HybridBatchMatMulOpModel(int units, int batches, const TensorData& lhs,
                           const TensorData& rhs,
                           const TensorData& output = {TensorType_FLOAT32},
                           bool asymmetric_quantize_inputs = true,
                           bool adj_x = false, bool adj_y = false)
      : units_(units), batches_(batches) {
    int total_input_size = 1;
    for (size_t i = 0; i < lhs.shape.size(); ++i) {
      total_input_size *= lhs.shape[i];
    }
    input_size_ = total_input_size / batches_;

    lhs_id_ = AddInput(lhs);
    rhs_id_ = AddInput(rhs);

    output_id_ = AddOutput(output);

    SetBuiltinOp(BuiltinOperator_BATCH_MATMUL,
                 BuiltinOptions_BatchMatMulOptions,
                 CreateBatchMatMulOptions(builder_, adj_x, adj_y,
                                          asymmetric_quantize_inputs)
                     .Union());
    BuildInterpreter({GetShape(lhs_id_), GetShape(rhs_id_)},
                     /*num_threads=*/-1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/false);
  }
  void SetWeights(const std::vector<float>& data) {
    SymmetricQuantizeAndPopulate(rhs_id_, data);
    AllocateAndDelegate(true);
  }

  void SetSignedWeights(std::initializer_list<float> f) {
    SignedSymmetricQuantizeAndPopulate(rhs_id_, f);
    AllocateAndDelegate(true);
  }

  void SetInput(const std::vector<float>& f) { PopulateTensor(lhs_id_, f); }
  std::vector<float> GetOutput() { return ExtractVector<float>(output_id_); }
  std::vector<int> GetOutputShape() { return GetTensorShape(output_id_); }

  int input_size() { return input_size_; }
  int num_units() { return units_; }
  int num_batches() { return batches_; }

  int lhs() const { return lhs_id_; }
  int rhs() const { return rhs_id_; }

 protected:
  int lhs_id_;
  int rhs_id_;
  int output_id_;
  int units_;
  int batches_;
  int input_size_;
};

TEST(HybridAsymmetricBatchMatMulOpTest, SimpleTestQuantizedInt8) {
  HybridBatchMatMulOpModel m(
      /*units=*/3, /*batches=*/2,
      /*lhs=*/{TensorType_FLOAT32, {2, 10}},
      /*rhs=*/{TensorType_INT8, {10, 3}, 0, 0, 10.0 / 127.0, 0});

  m.SetSignedWeights({
      1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5,  5,  5,
      6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10,
  });

  m.SetInput({
      11, 12, 13, 14, 15, 16, 17, 18,  -19, -20,  // batch 1, 0
      11, 12, 13, 14, 15, 16, 17, -18, 19,  -20,  // batch 1, 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     193,
                                     193,
                                     193,
                                     247,
                                     247,
                                     247,
                                 },
                                 /*max_abs_err=*/3.f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 3}));
}

TEST(HybridAsymmetricBatchMatMulOpTest, MultipleNumBatchQuantizedInt8) {
  // need 4 scale factors
  HybridBatchMatMulOpModel m(
      /*units=*/10, /*batches=*/4,
      /*lhs=*/{TensorType_FLOAT32, {1, 2, 2, 3}},
      /*rhs=*/{TensorType_INT8, {3, 10}, 0, 0, 10.0 / 127.0, 0});

  m.SetSignedWeights({
      1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
      1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
  });

  m.SetInput({
      11, 12, 13,  // batch 1, 0
      11, 12, 13,  // batch 1, 1
      11, 12, 13,  // batch 1, 2
      11, 12, 13,  // batch 1, 3
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(
                  {
                      73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73,
                      73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73,
                      73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73, 73,
                  },
                  /*max_abs_err=*/0.64f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({1, 2, 2, 10}));
}

TEST(HybridAsymmetricBatchMatMulOpTest, RegressionTestQuantizedInt8) {
  HybridBatchMatMulOpModel m(
      /*units=*/10, /*batches=*/2,
      /*lhs=*/{TensorType_FLOAT32, {2, 3}},
      /*rhs=*/{TensorType_INT8, {3, 10}, 0, 0, 10.0 / 127.0, 0});

  m.SetSignedWeights({
      1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
      1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
  });

  m.SetInput({
      11, 12, 13,  // batch 1, 0
      11, 12, 13,  // batch 1, 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     73, 73, 73, 73, 73, 73, 73, 73, 73, 73,
                                     73, 73, 73, 73, 73, 73, 73, 73, 73, 73,
                                 },
                                 /*max_abs_err=*/0.64f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 10}));
}

// Test if batch_size and num_units are set correctly in InitializeTemporaries.
// Intentionally set batches and units to be greater than accum dim size, since
// if batch_size/num_units is set to accum dim size which is wrong (instead of
// batches/units), scratch scaling_factors/accum_scratch will be allocated to
// smaller size than required and make wrong operation result, so that we can
// check this thoroughly.
TEST(HybridAsymmetricBatchMatMulOpTest,
     TestQuantizedInt8BatchesAndUnitsGreaterThanAccumDimSize) {
  HybridBatchMatMulOpModel m(
      /*units=*/8, /*batches=*/6,
      /*lhs=*/{TensorType_FLOAT32, {6, 3}},
      /*rhs=*/{TensorType_INT8, {3, 8}, 0, 0, 10.0 / 127.0, 0});

  m.SetSignedWeights(
      {1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3});

  m.SetInput({
      11, 12, 13,  // batch 1, 0
      11, 12, 13,  // batch 1, 1
      11, 12, 13,  // batch 1, 2
      11, 12, 13,  // batch 1, 3
      11, 12, 13,  // batch 1, 4
      11, 12, 13,  // batch 1, 5
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(
      m.GetOutput(),
      ElementsAreArray(ArrayFloatNear(
          {74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74,
           74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74,
           74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74},
          /*max_abs_err=*/0.15f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({6, 8}));
}

// Test if batch_size and num_units are set correctly in InitializeTemporaries,
// where adj_x is true.
TEST(HybridAsymmetricBatchMatMulOpTest,
     TestQuantizedInt8BatchesAndUnitsGreaterThanAccumDimSizeAdjX) {
  HybridBatchMatMulOpModel m(
      /*units=*/8, /*batches=*/6,
      /*lhs=*/{TensorType_FLOAT32, {3, 6}},
      /*rhs=*/{TensorType_INT8, {3, 8}, 0, 0, 10.0 / 127.0, 0},
      /*output=*/{TensorType_FLOAT32},
      /*asymmetric_quantize_inputs=*/true,
      /*adj_x=*/true);

  m.SetSignedWeights(
      {1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3});

  m.SetInput(
      {11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13});

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(
      m.GetOutput(),
      ElementsAreArray(ArrayFloatNear(
          {74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74,
           74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74,
           74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74},
          /*max_abs_err=*/0.15f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({6, 8}));
}

// Test if batch_size and num_units are set correctly in
// InitializeTemporaries, where adj_y is true.
TEST(HybridAsymmetricBatchMatMulOpTest,
     TestQuantizedInt8BatchesAndUnitsGreaterThanAccumDimSizeAdjY) {
  HybridBatchMatMulOpModel m(
      /*units=*/8, /*batches=*/6,
      /*lhs=*/{TensorType_FLOAT32, {6, 3}},
      /*rhs=*/{TensorType_INT8, {8, 3}, 0, 0, 10.0 / 127.0, 0},
      /*output=*/{TensorType_FLOAT32},
      /*asymmetric_quantize_inputs=*/true,
      /*adj_x=*/false,
      /*adj_y=*/true);

  m.SetSignedWeights(
      {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3});

  m.SetInput({
      11, 12, 13,  // batch 1, 0
      11, 12, 13,  // batch 1, 1
      11, 12, 13,  // batch 1, 2
      11, 12, 13,  // batch 1, 3
      11, 12, 13,  // batch 1, 4
      11, 12, 13,  // batch 1, 5
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(
      m.GetOutput(),
      ElementsAreArray(ArrayFloatNear(
          {74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74,
           74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74,
           74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74},
          /*max_abs_err=*/0.15f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({6, 8}));
}

// Test if batch_size and num_units are set correctly in
// InitializeTemporaries, where both adj_x and adj_y are true.
TEST(HybridAsymmetricBatchMatMulOpTest,
     TestQuantizedInt8BatchesAndUnitsGreaterThanAccumDimSizeAdjXAdjY) {
  HybridBatchMatMulOpModel m(
      /*units=*/8, /*batches=*/6,
      /*lhs=*/{TensorType_FLOAT32, {3, 6}},
      /*rhs=*/{TensorType_INT8, {8, 3}, 0, 0, 10.0 / 127.0, 0},
      /*output=*/{TensorType_FLOAT32},
      /*asymmetric_quantize_inputs=*/true,
      /*adj_x=*/true,
      /*adj_y=*/true);

  m.SetSignedWeights(
      {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3});

  m.SetInput(
      {11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13});

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(
      m.GetOutput(),
      ElementsAreArray(ArrayFloatNear(
          {74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74,
           74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74,
           74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74, 74},
          /*max_abs_err=*/0.15f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({6, 8}));
}

TEST(HybridAsymmetricBatchMatMulOpTest, QuantizedInt8BroadcastWeights) {
  HybridBatchMatMulOpModel m(
      /*units=*/3, /*batches=*/2,
      /*lhs=*/{TensorType_FLOAT32, {2, 2, 10}},
      /*rhs=*/{TensorType_INT8, {10, 3}, 0, 0, 10.0 / 127.0, 0});

  m.SetSignedWeights({
      1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5,  5,  5,
      6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10,
  });

  m.SetInput({
      1,  2,  3,  4,  5,  6,  7,  8,   -9,  -10,  // batch 0, 0
      1,  2,  3,  4,  5,  6,  7,  -8,  9,   -10,  // batch 0, 1
      11, 12, 13, 14, 15, 16, 17, 18,  -19, -20,  // batch 1, 0
      11, 12, 13, 14, 15, 16, 17, -18, 19,  -20,  // batch 1, 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     23, 23, 23,     //
                                     57, 57, 57,     //
                                     193, 193, 193,  //
                                     247, 247, 247,  //
                                 },
                                 /*max_abs_err=*/3.f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 2, 3}));
}

TEST(HybridAsymmetricBatchMatMulOpTest, QuantizedInt8BroadcastBigWeights) {
  HybridBatchMatMulOpModel m(
      /*units=*/9, /*batches=*/2,
      /*lhs=*/{TensorType_FLOAT32, {2, 2, 10}},
      /*rhs=*/{TensorType_INT8, {10, 9}, 0, 0, 10.0 / 127.0, 0});

  m.SetSignedWeights({
      1,  1,  1,  17, 17, 17, 26, 26, 26,  //
      2,  2,  2,  18, 18, 18, 27, 27, 27,  //
      3,  3,  3,  19, 19, 19, 28, 28, 28,  //
      4,  4,  4,  20, 20, 20, 29, 29, 29,  //
      5,  5,  5,  21, 21, 21, 30, 30, 30,  //
      6,  6,  6,  22, 22, 22, 31, 31, 31,  //
      7,  7,  7,  23, 23, 23, 32, 32, 32,  //
      8,  8,  8,  24, 24, 24, 33, 33, 33,  //
      9,  9,  9,  25, 25, 25, 34, 34, 34,  //
      10, 10, 10, 26, 26, 26, 35, 35, 35,
  });

  m.SetInput({
      1,  2,  3,  4,  5,  6,  7,  8,   -9,  -10,  // batch 0, 0
      1,  2,  3,  4,  5,  6,  7,  -8,  9,   -10,  // batch 0, 1
      11, 12, 13, 14, 15, 16, 17, 18,  -19, -20,  // batch 1, 0
      11, 12, 13, 14, 15, 16, 17, -18, 19,  -20,  // batch 1, 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(
                  {
                      23,  23,  23,  295,  295,  295,  448,  448,  448,   //
                      57,  57,  57,  361,  361,  361,  532,  532,  532,   //
                      193, 193, 193, 1425, 1425, 1425, 2118, 2118, 2118,  //
                      247, 247, 247, 1511, 1511, 1511, 2222, 2222, 2222   //
                  },
                  /*max_abs_err=*/10.0f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 2, 9}));
}

TEST(HybridAsymmetricBatchMatMulOpTest, QuantizedInt8BroadcastInputs) {
  HybridBatchMatMulOpModel m(
      /*units=*/3, /*batches=*/2,
      /*lhs=*/{TensorType_FLOAT32, {2, 10}},
      /*rhs=*/{TensorType_INT8, {2, 10, 3}, 0, 0, 10.0 / 127.0, 0});

  m.SetSignedWeights({
      1,  -3, 1,   //
      2,  -2, 2,   //
      3,  -1, 3,   //
      4,  0,  4,   //
      5,  1,  5,   //
      6,  2,  6,   //
      7,  3,  7,   //
      8,  4,  8,   //
      9,  5,  9,   //
      10, 6,  10,  //

      1,  1,  1,  //
      2,  2,  2,  //
      3,  3,  3,  //
      4,  4,  4,  //
      5,  5,  5,  //
      6,  6,  6,  //
      7,  7,  7,  //
      8,  8,  8,  //
      9,  9,  9,  //
      10, 10, 10,
  });

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // batch 0, 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // batch 0, 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     23, -45, 23,  //
                                     57, -19, 57,  //
                                     23, 23, 23,   //
                                     57, 57, 57,   //
                                 },
                                 /*max_abs_err=*/1.5f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 2, 3}));
}

TEST(HybridSymmetricBatchMatMulOpTest, SimpleTestQuantizedInt8) {
  HybridBatchMatMulOpModel m(
      /*units=*/3, /*batches=*/2,
      /*lhs=*/{TensorType_FLOAT32, {2, 10}},
      /*rhs=*/{TensorType_INT8, {10, 3}, 0, 0, 10.0 / 127.0, 0},
      /*output=*/{TensorType_FLOAT32}, /*asymmetric_quantize_inputs=*/false);

  m.SetSignedWeights({
      1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5,  5,  5,
      6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10,
  });

  m.SetInput({
      11, 12, 13, 14, 15, 16, 17, 18,  -19, -20,  // batch 1, 0
      11, 12, 13, 14, 15, 16, 17, -18, 19,  -20,  // batch 1, 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     193,
                                     193,
                                     193,
                                     247,
                                     247,
                                     247,
                                 },
                                 /*max_abs_err=*/1.5f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 3}));
}

TEST(HybridSymmetricBatchMatMulOpTest, QuantizedInt8BroadcastWeights) {
  HybridBatchMatMulOpModel m(
      /*units=*/3, /*batches=*/2,
      /*lhs=*/{TensorType_FLOAT32, {2, 2, 10}},
      /*rhs=*/{TensorType_INT8, {10, 3}, 0, 0, 10.0 / 127.0, 0},
      /*output=*/{TensorType_FLOAT32}, /*asymmetric_quantize_inputs=*/false);

  m.SetSignedWeights({
      1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5,  5,  5,
      6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10,
  });

  m.SetInput({
      1,  2,  3,  4,  5,  6,  7,  8,   -9,  -10,  // batch 0, 0
      1,  2,  3,  4,  5,  6,  7,  -8,  9,   -10,  // batch 0, 1
      11, 12, 13, 14, 15, 16, 17, 18,  -19, -20,  // batch 1, 0
      11, 12, 13, 14, 15, 16, 17, -18, 19,  -20,  // batch 1, 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     23, 23, 23,     //
                                     57, 57, 57,     //
                                     193, 193, 193,  //
                                     247, 247, 247,  //
                                 },
                                 /*max_abs_err=*/1.5f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 2, 3}));
}

TEST(HybridSymmetricBatchMatMulOpTest, QuantizedInt8BroadcastBigWeights) {
  HybridBatchMatMulOpModel m(
      /*units=*/9, /*batches=*/2,
      /*lhs=*/{TensorType_FLOAT32, {2, 2, 10}},
      /*rhs=*/{TensorType_INT8, {10, 9}, 0, 0, 10.0 / 127.0, 0},
      {TensorType_FLOAT32}, false);

  m.SetSignedWeights({
      1,  1,  1,  17, 17, 17, 26, 26, 26,  //
      2,  2,  2,  18, 18, 18, 27, 27, 27,  //
      3,  3,  3,  19, 19, 19, 28, 28, 28,  //
      4,  4,  4,  20, 20, 20, 29, 29, 29,  //
      5,  5,  5,  21, 21, 21, 30, 30, 30,  //
      6,  6,  6,  22, 22, 22, 31, 31, 31,  //
      7,  7,  7,  23, 23, 23, 32, 32, 32,  //
      8,  8,  8,  24, 24, 24, 33, 33, 33,  //
      9,  9,  9,  25, 25, 25, 34, 34, 34,  //
      10, 10, 10, 26, 26, 26, 35, 35, 35,
  });

  m.SetInput({
      1,  2,  3,  4,  5,  6,  7,  8,   -9,  -10,  // batch 0, 0
      1,  2,  3,  4,  5,  6,  7,  -8,  9,   -10,  // batch 0, 1
      11, 12, 13, 14, 15, 16, 17, 18,  -19, -20,  // batch 1, 0
      11, 12, 13, 14, 15, 16, 17, -18, 19,  -20,  // batch 1, 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear(
                  {
                      23,  23,  23,  295,  295,  295,  448,  448,  448,   //
                      57,  57,  57,  361,  361,  361,  532,  532,  532,   //
                      193, 193, 193, 1425, 1425, 1425, 2118, 2118, 2118,  //
                      247, 247, 247, 1511, 1511, 1511, 2222, 2222, 2222   //
                  },
                  /*max_abs_err=*/10.0f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 2, 9}));
}

TEST(HybridSymmetricBatchMatMulOpTest, QuantizedInt8BroadcastInputs) {
  HybridBatchMatMulOpModel m(
      /*units=*/3, /*batches=*/2,
      /*lhs=*/{TensorType_FLOAT32, {2, 10}},
      /*rhs=*/{TensorType_INT8, {2, 10, 3}, 0, 0, 10.0 / 127.0, 0},
      {TensorType_FLOAT32}, false);

  m.SetSignedWeights({
      1,  -3, 1,   //
      2,  -2, 2,   //
      3,  -1, 3,   //
      4,  0,  4,   //
      5,  1,  5,   //
      6,  2,  6,   //
      7,  3,  7,   //
      8,  4,  8,   //
      9,  5,  9,   //
      10, 6,  10,  //

      1,  1,  1,  //
      2,  2,  2,  //
      3,  3,  3,  //
      4,  4,  4,  //
      5,  5,  5,  //
      6,  6,  6,  //
      7,  7,  7,  //
      8,  8,  8,  //
      9,  9,  9,  //
      10, 10, 10,
  });

  m.SetInput({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // batch 0, 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // batch 0, 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetOutput(), ElementsAreArray(ArrayFloatNear(
                                 {
                                     23, -45, 23,  //
                                     57, -19, 57,  //
                                     23, 23, 23,   //
                                     57, 57, 57,   //
                                 },
                                 /*max_abs_err=*/1.5f)));
  EXPECT_THAT(m.GetOutputShape(), ElementsAreArray({2, 2, 3}));
}

TEST(HybridBatchMatMulOpTest, RejectsBlockwiseQuantizedRhs) {
  // The kernel only implements affine quantization. A blockwise right-hand
  // side has no per-tensor scale, so the hybrid kernel would silently compute
  // zeros.
  TensorData rhs(TensorType_INT8, {2, 32});
  rhs.per_channel_quantization_scales = {0.5f, 0.25f};
  rhs.per_block_quantization = 32;
  BatchMatMulOpModel<float> m(/*lhs=*/{TensorType_FLOAT32, {1, 2}}, rhs,
                              /*adj_x=*/false,
                              /*adj_y=*/false,
                              /*allocate_and_delegate=*/false);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(HybridBatchMatMulOpTest, FailsForRhsWithoutQuantizationParameters) {
  // The hybrid kernel needs the right-hand side's scale. Without quantization
  // parameters it used to carry on with a scale of 0 and return zeros.
  BatchMatMulOpModel<float> m(/*lhs=*/{TensorType_FLOAT32, {1, 2}},
                              /*rhs=*/{TensorType_INT8, {2, 3}},
                              /*adj_x=*/false,
                              /*adj_y=*/false,
                              /*allocate_and_delegate=*/false);
  ASSERT_EQ(m.AllocateTensors(), kTfLiteOk);
  m.PopulateTensor<float>(m.lhs(), {1, 2});
  m.PopulateTensor<int8_t>(m.rhs(), {1, 2, 3, 4, 5, 6});
  EXPECT_EQ(m.Invoke(), kTfLiteError);
}

TEST(HybridBatchMatMulOpTest, RejectsRhsWithPerTensorZeroPoint) {
  // The hybrid kernel doesn't implement zero points for the right-hand side,
  // so it would silently ignore them.
  BatchMatMulOpModel<float> m(
      /*lhs=*/{TensorType_FLOAT32, {1, 2}},
      /*rhs=*/{TensorType_INT8, {2, 3}, 0, 0, /*scale=*/0.5f, /*zero_point=*/3},
      /*adj_x=*/false, /*adj_y=*/false, /*allocate_and_delegate=*/false);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(HybridBatchMatMulOpTest, RejectsRhsWithPerChannelZeroPoints) {
  BatchMatMulOpModel<float> m(
      /*lhs=*/{TensorType_FLOAT32, {1, 2}},
      /*rhs=*/
      {TensorType_INT8,
       {2, 3},
       /*min=*/0.0f,
       /*max=*/0.0f,
       /*scale=*/0.0f,
       /*zero_point=*/0,
       /*per_channel_quantization=*/true,
       /*per_channel_quantization_scales=*/{0.5f, 0.5f, 0.5f},
       /*per_channel_quantization_offsets=*/{0, 1, 0},
       /*channel_index=*/1},
      /*adj_x=*/false, /*adj_y=*/false, /*allocate_and_delegate=*/false);
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

class QuantizedBatchMatMulOpModel : public SingleOpModel {
 public:
  QuantizedBatchMatMulOpModel(const TensorData& lhs, const TensorData& rhs,
                              const TensorData& output = {TensorType_INT8},
                              bool adj_x = false, bool adj_y = false) {
    lhs_id_ = AddInput(lhs);
    rhs_id_ = AddInput(rhs);

    output_id_ = AddOutput(output);

    SetBuiltinOp(BuiltinOperator_BATCH_MATMUL,
                 BuiltinOptions_BatchMatMulOptions,
                 CreateBatchMatMulOptions(builder_, adj_x, adj_y).Union());
    BuildInterpreter({GetShape(lhs_id_), GetShape(rhs_id_)});
  }

  template <typename T>
  void SetWeights(const std::vector<float>& data) {
    QuantizeAndPopulate<T>(rhs_id_, data);
  }

  template <typename T>
  void SetInput(const std::vector<float>& data) {
    QuantizeAndPopulate<T>(lhs_id_, data);
  }

  template <typename T>
  std::vector<T> GetOutput() {
    return ExtractVector<T>(output_id_);
  }

  template <typename T>
  std::vector<float> GetDequantizedOutput() {
    return Dequantize<T>(ExtractVector<T>(output_id_), GetScale(output_id_),
                         GetZeroPoint(output_id_));
  }

  int lhs() const { return lhs_id_; }
  int rhs() const { return rhs_id_; }

 protected:
  int lhs_id_;
  int rhs_id_;
  int output_id_;
};

TEST(QuantizedBatchMatMulOpTest, SimpleTestQuantizedInt8) {
  QuantizedBatchMatMulOpModel m(
      /*lhs=*/{TensorType_INT8, {2, 10}, -63.5, 64},
      /*rhs=*/{TensorType_INT8, {10, 3}, -63.5, 64},
      /*output=*/{TensorType_INT8, {}, -127, 128});

  m.SetWeights<int8_t>({
      1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5,  5,  5,
      6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10,
  });

  m.SetInput<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int8_t>(),
              ElementsAreArray(ArrayFloatNear({23, 23, 23, 57, 57, 57})));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAre(22, 22, 22, 56, 56, 56));
}

TEST(QuantizedBatchMatMulOpTest, SimpleTestQuantizedInt8AdjRHS) {
  QuantizedBatchMatMulOpModel m(
      /*lhs=*/{TensorType_INT8, {2, 10}, -63.5, 64},
      /*rhs=*/{TensorType_INT8, {3, 10}, -63.5, 64},
      /*output=*/{TensorType_INT8, {}, -127, 128}, false, true);

  m.SetWeights<int8_t>({
      1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5,  5,  5,
      6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10,
  });

  m.SetInput<int8_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int8_t>(),
              ElementsAreArray(ArrayFloatNear({14, 65, 128, 20, 95, 128})));
  EXPECT_THAT(m.GetOutput<int8_t>(), ElementsAre(13, 64, 127, 19, 94, 127));
}

TEST(QuantizedBatchMatMulOpTest, SimpleTestQuantizedInt16) {
  const float inputs_scale = 10.0 / std::numeric_limits<int16_t>::max();
  const float output_scale = 1.0;
  const int32_t zero_point = 0;

  QuantizedBatchMatMulOpModel m(
      /*lhs=*/{TensorType_INT16, {2, 10}, 0, 0, inputs_scale, zero_point},
      /*rhs=*/{TensorType_INT16, {10, 3}, 0, 0, inputs_scale, zero_point},
      /*output=*/{TensorType_INT16, {}, 0, 0, output_scale, zero_point});

  m.SetWeights<int16_t>({
      1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5,  5,  5,
      6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10,
  });

  m.SetInput<int16_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
              ElementsAreArray(ArrayFloatNear({23, 23, 23, 57, 57, 57})));
  EXPECT_THAT(m.GetOutput<int16_t>(), ElementsAre(23, 23, 23, 57, 57, 57));
}

TEST(QuantizedBatchMatMulOpTest, SimpleTestQuantizedInt16Int8) {
  const float inputs_scale = 1.0;
  const float weights_scale = 1.0;
  const float output_scale = 1.0;
  const int32_t zero_point = 0;

  QuantizedBatchMatMulOpModel m(
      /*lhs=*/{TensorType_INT16, {2, 10}, 0, 0, inputs_scale, zero_point},
      /*rhs=*/{TensorType_INT8, {10, 3}, 0, 0, weights_scale, zero_point},
      /*output=*/{TensorType_INT16, {}, 0, 0, output_scale, zero_point});

  m.SetWeights<int8_t>({
      1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5,  5,  5,
      6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10,
  });

  m.SetInput<int16_t>({
      1, 2, 3, 4, 5, 6, 7, 8,  -9, -10,  // b = 0
      1, 2, 3, 4, 5, 6, 7, -8, 9,  -10,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
              ElementsAreArray(ArrayFloatNear({23, 23, 23, 57, 57, 57})));
  EXPECT_THAT(m.GetOutput<int16_t>(), ElementsAre(23, 23, 23, 57, 57, 57));
}

TEST(QuantizedBatchMatMulOpTest, SimpleTestQuantizedInt16Int8WithScales) {
  const float inputs_scale = 0.5;
  const float weights_scale = 2.0;
  const float output_scale = 0.25;
  const int32_t zero_point = 0;

  QuantizedBatchMatMulOpModel m(
      /*lhs=*/{TensorType_INT16, {2, 10}, 0, 0, inputs_scale, zero_point},
      /*rhs=*/{TensorType_INT8, {10, 3}, 0, 0, weights_scale, zero_point},
      /*output=*/{TensorType_INT16, {}, 0, 0, output_scale, zero_point});

  m.SetWeights<int8_t>({
      2,  2,  2,  4,  4,  4,  6,  6,  6,  8,  8,  8,  10, 10, 10,
      12, 12, 12, 14, 14, 14, 16, 16, 16, 18, 18, 18, 20, 20, 20,
  });

  m.SetInput<int16_t>({
      0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0,  -4.5, -5.0,  // b = 0
      0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, -4.0, 4.5,  -5.0,  // b = 1
  });

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  // Accumulator for b=0: 23. Combined Scale = (0.5 * 2.0) / 0.25 = 4.0.
  // Quantized output: 23 * 4 = 92.
  // Accumulator for b=1: 57. Combined Scale = 4.0.
  // Quantized output: 57 * 4 = 228.
  EXPECT_THAT(m.GetOutput<int16_t>(), ElementsAre(92, 92, 92, 228, 228, 228));
  EXPECT_THAT(m.GetDequantizedOutput<int16_t>(),
              ElementsAreArray(ArrayFloatNear({23, 23, 23, 57, 57, 57})));
}

TEST(QuantizedBatchMatMulOpTest, Int8ToFloat32WithAsymmetricZeroPoints) {
  const float lhs_scale = 0.25f;
  const int32_t lhs_zp = -3;
  const float rhs_scale = 0.5f;
  const int32_t rhs_zp = 2;

  QuantizedBatchMatMulOpModel m(
      /*lhs=*/{TensorType_INT8, {2, 3}, 0, 0, lhs_scale, lhs_zp},
      /*rhs=*/{TensorType_INT8, {3, 4}, 0, 0, rhs_scale, rhs_zp},
      /*output=*/{TensorType_FLOAT32});

  const std::vector<int8_t> lhs_q = {1, -5, 7, -3, 0, 9};
  const std::vector<int8_t> rhs_q = {2, -2, 6, 0, -4, 4, 2, -6, 10, 2, -2, 8};
  m.PopulateTensor<int8_t>(m.lhs(), lhs_q);
  m.PopulateTensor<int8_t>(m.rhs(), rhs_q);

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  std::vector<float> expected;
  for (int row = 0; row < 2; ++row) {
    for (int col = 0; col < 4; ++col) {
      double acc = 0.0;
      for (int k = 0; k < 3; ++k) {
        const double x =
            lhs_scale * (static_cast<int32_t>(lhs_q[row * 3 + k]) - lhs_zp);
        const double w =
            rhs_scale * (static_cast<int32_t>(rhs_q[k * 4 + col]) - rhs_zp);
        acc += x * w;
      }
      expected.push_back(static_cast<float>(acc));
    }
  }
  EXPECT_THAT(m.GetOutput<float>(),
              ElementsAreArray(ArrayFloatNear(expected, 1e-5f)));
}

TEST(QuantizedBatchMatMulOpTest, Int8ToFloat16WithAsymmetricZeroPoints) {
  const float lhs_scale = 0.25f;
  const int32_t lhs_zp = -3;
  const float rhs_scale = 0.5f;
  const int32_t rhs_zp = 2;

  QuantizedBatchMatMulOpModel m(
      /*lhs=*/{TensorType_INT8, {2, 3}, 0, 0, lhs_scale, lhs_zp},
      /*rhs=*/{TensorType_INT8, {3, 4}, 0, 0, rhs_scale, rhs_zp},
      /*output=*/{TensorType_FLOAT16});

  const std::vector<int8_t> lhs_q = {1, -5, 7, -3, 0, 9};
  const std::vector<int8_t> rhs_q = {2, -2, 6, 0, -4, 4, 2, -6, 10, 2, -2, 8};
  m.PopulateTensor<int8_t>(m.lhs(), lhs_q);
  m.PopulateTensor<int8_t>(m.rhs(), rhs_q);

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  std::vector<float> expected;
  for (int row = 0; row < 2; ++row) {
    for (int col = 0; col < 4; ++col) {
      double acc = 0.0;
      for (int k = 0; k < 3; ++k) {
        const double x =
            lhs_scale * (static_cast<int32_t>(lhs_q[row * 3 + k]) - lhs_zp);
        const double w =
            rhs_scale * (static_cast<int32_t>(rhs_q[k * 4 + col]) - rhs_zp);
        acc += x * w;
      }
      expected.push_back(static_cast<float>(half(static_cast<float>(acc))));
    }
  }
  std::vector<float> actual;
  for (half v : m.GetOutput<half>()) {
    actual.push_back(static_cast<float>(v));
  }
  EXPECT_THAT(actual, ElementsAreArray(ArrayFloatNear(expected, 1e-3f)));
}

TEST(QuantizedBatchMatMulOpTest, Int8ToFloat32BroadcastBatchAndAdjoints) {
  const float lhs_scale = 0.125f;
  const int32_t lhs_zp = 5;
  const float rhs_scale = 0.5f;
  const int32_t rhs_zp = -4;

  // LHS: [2, 1, K=3, M=2] with adj_x = true -> effective [2, 1, M=2, K=3]
  // RHS: [3, N=2, K=3] with adj_y = true -> effective [1, 3, K=3, N=2]
  // Output: [2, 3, 2, 2]
  QuantizedBatchMatMulOpModel m(
      /*lhs=*/{TensorType_INT8, {2, 1, 3, 2}, 0, 0, lhs_scale, lhs_zp},
      /*rhs=*/{TensorType_INT8, {3, 2, 3}, 0, 0, rhs_scale, rhs_zp},
      /*output=*/{TensorType_FLOAT32}, /*adj_x=*/true, /*adj_y=*/true);

  const std::vector<int8_t> lhs_q = {
      // b0=0 (K=3 x M=2):
      6,
      2,
      9,
      5,
      1,
      8,
      // b0=1 (K=3 x M=2):
      3,
      7,
      5,
      1,
      10,
      4,
  };
  const std::vector<int8_t> rhs_q = {
      // b1=0 (N=2 x K=3):
      -2,
      0,
      -6,
      4,
      -4,
      2,
      // b1=1 (N=2 x K=3):
      1,
      -3,
      -5,
      -1,
      3,
      -7,
      // b1=2 (N=2 x K=3):
      -4,
      2,
      0,
      6,
      -2,
      -8,
  };
  m.PopulateTensor<int8_t>(m.lhs(), lhs_q);
  m.PopulateTensor<int8_t>(m.rhs(), rhs_q);

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  std::vector<float> expected;
  for (int b0 = 0; b0 < 2; ++b0) {
    for (int b1 = 0; b1 < 3; ++b1) {
      for (int row = 0; row < 2; ++row) {
        for (int col = 0; col < 2; ++col) {
          double acc = 0.0;
          for (int k = 0; k < 3; ++k) {
            const double x =
                lhs_scale *
                (static_cast<int32_t>(lhs_q[(b0 * 3 + k) * 2 + row]) - lhs_zp);
            const double w =
                rhs_scale *
                (static_cast<int32_t>(rhs_q[(b1 * 2 + col) * 3 + k]) - rhs_zp);
            acc += x * w;
          }
          expected.push_back(static_cast<float>(acc));
        }
      }
    }
  }
  EXPECT_THAT(m.GetOutput<float>(),
              ElementsAreArray(ArrayFloatNear(expected, 1e-5f)));
}

TEST(QuantizedBatchMatMulOpTest, Int8ToFloat32BroadcastRhsUnitBatch) {
  // Exercises the !adj_x rhs-unit-batch compression path in Eval().
  const float lhs_scale = 0.5f;
  const int32_t lhs_zp = -1;
  const float rhs_scale = 0.25f;
  const int32_t rhs_zp = 3;

  QuantizedBatchMatMulOpModel m(
      /*lhs=*/{TensorType_INT8, {2, 2, 3}, 0, 0, lhs_scale, lhs_zp},
      /*rhs=*/{TensorType_INT8, {1, 3, 2}, 0, 0, rhs_scale, rhs_zp},
      /*output=*/{TensorType_FLOAT32});

  const std::vector<int8_t> lhs_q = {1, -3, 5, 2, 0, -2, -4, 3, 1, 0, -1, 4};
  const std::vector<int8_t> rhs_q = {5, 1, -1, 7, 3, -5};
  m.PopulateTensor<int8_t>(m.lhs(), lhs_q);
  m.PopulateTensor<int8_t>(m.rhs(), rhs_q);

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  std::vector<float> expected;
  for (int b = 0; b < 2; ++b) {
    for (int row = 0; row < 2; ++row) {
      for (int col = 0; col < 2; ++col) {
        double acc = 0.0;
        for (int k = 0; k < 3; ++k) {
          const double x =
              lhs_scale *
              (static_cast<int32_t>(lhs_q[(b * 2 + row) * 3 + k]) - lhs_zp);
          const double w =
              rhs_scale * (static_cast<int32_t>(rhs_q[k * 2 + col]) - rhs_zp);
          acc += x * w;
        }
        expected.push_back(static_cast<float>(acc));
      }
    }
  }
  EXPECT_THAT(m.GetOutput<float>(),
              ElementsAreArray(ArrayFloatNear(expected, 1e-5f)));
}

TEST(QuantizedBatchMatMulOpTest, Int8ToFloat32DynamicRhsUpdatesAcrossInvokes) {
  const float lhs_scale = 0.25f;
  const int32_t lhs_zp = -3;
  const float rhs_scale = 0.5f;
  const int32_t rhs_zp = 2;

  for (bool adj_y : {false, true}) {
    // Batched QK^T-like shape: LHS [2, 2, 3], RHS [2, 3, 2] (!adj_y) or
    // [2, 2, 3] (adj_y), output [2, 2, 2].
    const std::vector<int> rhs_shape =
        adj_y ? std::vector<int>{2, 2, 3} : std::vector<int>{2, 3, 2};
    QuantizedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_INT8, {2, 2, 3}, 0, 0, lhs_scale, lhs_zp},
        /*rhs=*/{TensorType_INT8, rhs_shape, 0, 0, rhs_scale, rhs_zp},
        /*output=*/{TensorType_FLOAT32}, /*adj_x=*/false, /*adj_y=*/adj_y);

    const std::vector<int8_t> lhs_q = {1, -5, 7, -3, 0, 9, 4, -2, 6, -1, 3, -4};
    const std::vector<std::vector<int8_t>> rhs_batches = {
        {2, -2, 6, 0, -4, 4, 2, -6, 10, 2, -2, 8},
        {-7, 5, -1, 9, 3, -3, 6, 1, -8, 4, 0, -5},
    };
    m.PopulateTensor<int8_t>(m.lhs(), lhs_q);

    for (const auto& rhs_q : rhs_batches) {
      m.PopulateTensor<int8_t>(m.rhs(), rhs_q);
      ASSERT_EQ(m.Invoke(), kTfLiteOk);

      std::vector<float> expected;
      for (int b = 0; b < 2; ++b) {
        for (int row = 0; row < 2; ++row) {
          for (int col = 0; col < 2; ++col) {
            double acc = 0.0;
            for (int k = 0; k < 3; ++k) {
              const double x =
                  lhs_scale *
                  (static_cast<int32_t>(lhs_q[(b * 2 + row) * 3 + k]) - lhs_zp);
              const int rhs_idx =
                  adj_y ? (b * 2 + col) * 3 + k : (b * 3 + k) * 2 + col;
              const double w =
                  rhs_scale * (static_cast<int32_t>(rhs_q[rhs_idx]) - rhs_zp);
              acc += x * w;
            }
            expected.push_back(static_cast<float>(acc));
          }
        }
      }
      EXPECT_THAT(m.GetOutput<float>(),
                  ElementsAreArray(ArrayFloatNear(expected, 1e-5f)));
    }
  }
}

TEST(QuantizedBatchMatMulOpTest, Int8ToFloat16DynamicRhsUpdatesAcrossInvokes) {
  const float lhs_scale = 0.25f;
  const int32_t lhs_zp = -3;
  const float rhs_scale = 0.5f;
  const int32_t rhs_zp = 2;

  for (bool adj_y : {false, true}) {
    const std::vector<int> rhs_shape =
        adj_y ? std::vector<int>{2, 2, 3} : std::vector<int>{2, 3, 2};
    QuantizedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_INT8, {2, 2, 3}, 0, 0, lhs_scale, lhs_zp},
        /*rhs=*/{TensorType_INT8, rhs_shape, 0, 0, rhs_scale, rhs_zp},
        /*output=*/{TensorType_FLOAT16}, /*adj_x=*/false, /*adj_y=*/adj_y);

    const std::vector<int8_t> lhs_q = {1, -5, 7, -3, 0, 9, 4, -2, 6, -1, 3, -4};
    const std::vector<std::vector<int8_t>> rhs_batches = {
        {2, -2, 6, 0, -4, 4, 2, -6, 10, 2, -2, 8},
        {-7, 5, -1, 9, 3, -3, 6, 1, -8, 4, 0, -5},
    };
    m.PopulateTensor<int8_t>(m.lhs(), lhs_q);

    for (const auto& rhs_q : rhs_batches) {
      m.PopulateTensor<int8_t>(m.rhs(), rhs_q);
      ASSERT_EQ(m.Invoke(), kTfLiteOk);

      std::vector<float> expected;
      for (int b = 0; b < 2; ++b) {
        for (int row = 0; row < 2; ++row) {
          for (int col = 0; col < 2; ++col) {
            double acc = 0.0;
            for (int k = 0; k < 3; ++k) {
              const double x =
                  lhs_scale *
                  (static_cast<int32_t>(lhs_q[(b * 2 + row) * 3 + k]) - lhs_zp);
              const int rhs_idx =
                  adj_y ? (b * 2 + col) * 3 + k : (b * 3 + k) * 2 + col;
              const double w =
                  rhs_scale * (static_cast<int32_t>(rhs_q[rhs_idx]) - rhs_zp);
              acc += x * w;
            }
            expected.push_back(
                static_cast<float>(half(static_cast<float>(acc))));
          }
        }
      }
      std::vector<float> actual;
      for (half v : m.GetOutput<half>()) {
        actual.push_back(static_cast<float>(v));
      }
      EXPECT_THAT(actual, ElementsAreArray(ArrayFloatNear(expected, 1e-3f)));
    }
  }
}

TEST(QuantizedBatchMatMulOpTest, Int8ToInt32RawAccumulationUnchanged) {
  // Regression test: int8 -> int32 output keeps raw EvalInt8Int32 semantics
  // (ignoring input scales).
  QuantizedBatchMatMulOpModel m(
      /*lhs=*/{TensorType_INT8, {1, 2, 3}, 0, 0, 0.25f, 0},
      /*rhs=*/{TensorType_INT8, {1, 3, 2}, 0, 0, 0.5f, 0},
      /*output=*/{TensorType_INT32});

  m.PopulateTensor<int8_t>(m.lhs(), {1, 2, 3, 4, 5, 6});
  m.PopulateTensor<int8_t>(m.rhs(), {7, 8, 9, 10, 11, 12});

  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  // Raw dot products:
  // [1*7 + 2*9 + 3*11, 1*8 + 2*10 + 3*12] = [58, 64]
  // [4*7 + 5*9 + 6*11, 4*8 + 5*10 + 6*12] = [139, 154]
  EXPECT_THAT(m.GetOutput<int32_t>(), ElementsAre(58, 64, 139, 154));
}

class UnallocatedBatchMatMulOpModel : public SingleOpModel {
 public:
  UnallocatedBatchMatMulOpModel(const TensorData& lhs, const TensorData& rhs,
                                const TensorData& output, bool adj_x = false,
                                bool adj_y = false,
                                bool apply_delegate = false) {
    lhs_id_ = AddInput(lhs);
    rhs_id_ = AddInput(rhs);
    output_id_ = AddOutput(output);
    SetBuiltinOp(BuiltinOperator_BATCH_MATMUL,
                 BuiltinOptions_BatchMatMulOptions,
                 CreateBatchMatMulOptions(builder_, adj_x, adj_y,
                                          /*asymmetric_quantize_inputs=*/true)
                     .Union());
    if (!apply_delegate) {
      SetBypassDefaultDelegates();
    }
    BuildInterpreter({GetShape(lhs_id_), GetShape(rhs_id_)},
                     /*num_threads=*/1, /*allow_fp32_relax_to_fp16=*/false,
                     apply_delegate, /*allocate_and_delegate=*/false);
  }

  int lhs() const { return lhs_id_; }
  int rhs() const { return rhs_id_; }
  template <typename T>
  std::vector<T> GetOutput() {
    return ExtractVector<T>(output_id_);
  }

  using SingleOpModel::AllocateTensors;

 protected:
  int lhs_id_;
  int rhs_id_;
  int output_id_;
};

TEST(BatchMatMulOpTest, RejectsRank1InputInPrepare) {
  UnallocatedBatchMatMulOpModel rank1_model(
      /*lhs=*/{TensorType_FLOAT32, {3}},
      /*rhs=*/{TensorType_INT8, {3, 4}, 0, 0, 1.0f, 0},
      /*output=*/{TensorType_FLOAT32});
  EXPECT_EQ(rank1_model.AllocateTensors(), kTfLiteError);
}

TEST(BatchMatMulOpTest, RejectsRank6InputInPrepare) {
  UnallocatedBatchMatMulOpModel rank6_model(
      /*lhs=*/{TensorType_FLOAT32, {1, 1, 1, 1, 2, 3}},
      /*rhs=*/{TensorType_INT8, {1, 1, 1, 1, 3, 4}, 0, 0, 1.0f, 0},
      /*output=*/{TensorType_FLOAT32});
  EXPECT_EQ(rank6_model.AllocateTensors(), kTfLiteError);
}

TEST(BatchMatMulOpTest, RejectsInt8InputsWithInt16Output) {
  const TensorData lhs = {TensorType_INT8, {1, 3, 4}, 0, 0, 2.0f / 255.0f, -1};
  const TensorData rhs = {TensorType_INT8, {1, 5, 4}, 0, 0, 2.0f / 255.0f, -1};
  const TensorData output = {TensorType_INT16, {}, 0, 0, 1.0f / 32767.0f, 0};

  UnallocatedBatchMatMulOpModel cpu_model(lhs, rhs, output, /*adj_x=*/false,
                                          /*adj_y=*/true,
                                          /*apply_delegate=*/false);
  EXPECT_EQ(cpu_model.AllocateTensors(), kTfLiteError);

  UnallocatedBatchMatMulOpModel delegated_model(lhs, rhs, output,
                                                /*adj_x=*/false, /*adj_y=*/true,
                                                /*apply_delegate=*/true);
  EXPECT_EQ(delegated_model.AllocateTensors(), kTfLiteError);
}

TEST(BatchMatMulOpTest, RejectsMismatchedOutputTypes) {
  // FLOAT32 x FLOAT32 -> INT16 and INT8
  {
    UnallocatedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_FLOAT32, {1, 2, 3}},
        /*rhs=*/{TensorType_FLOAT32, {1, 3, 4}},
        /*output=*/{TensorType_INT16});
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }
  {
    UnallocatedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_FLOAT32, {1, 2, 3}},
        /*rhs=*/{TensorType_FLOAT32, {1, 3, 4}},
        /*output=*/{TensorType_INT8});
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }
  // FLOAT32 x INT8 (hybrid) -> INT16
  {
    UnallocatedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_FLOAT32, {1, 2, 3}},
        /*rhs=*/{TensorType_INT8, {1, 3, 4}, 0, 0, 0.5f, 0},
        /*output=*/{TensorType_INT16});
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }
  // INT16 x INT16 -> INT8 and INT32
  {
    UnallocatedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_INT16, {1, 2, 3}, 0, 0, 0.5f, 0},
        /*rhs=*/{TensorType_INT16, {1, 3, 4}, 0, 0, 0.5f, 0},
        /*output=*/{TensorType_INT8, {}, 0, 0, 0.5f, 0});
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }
  {
    UnallocatedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_INT16, {1, 2, 3}, 0, 0, 0.5f, 0},
        /*rhs=*/{TensorType_INT16, {1, 3, 4}, 0, 0, 0.5f, 0},
        /*output=*/{TensorType_INT32});
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }
  // INT16 x INT8 -> INT8 and INT32
  {
    UnallocatedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_INT16, {1, 2, 3}, 0, 0, 0.5f, 0},
        /*rhs=*/{TensorType_INT8, {1, 3, 4}, 0, 0, 0.5f, 0},
        /*output=*/{TensorType_INT8, {}, 0, 0, 0.5f, 0});
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }
  {
    UnallocatedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_INT16, {1, 2, 3}, 0, 0, 0.5f, 0},
        /*rhs=*/{TensorType_INT8, {1, 3, 4}, 0, 0, 0.5f, 0},
        /*output=*/{TensorType_INT32});
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }
}

TEST(BatchMatMulOpTest, Int8InputsInt32OutputRejectsNonZeroZeroPoints) {
  // Non-zero LHS per-tensor zero point.
  {
    UnallocatedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_INT8, {1, 2, 3}, 0, 0, 0.5f, 1},
        /*rhs=*/{TensorType_INT8, {1, 3, 4}, 0, 0, 0.5f, 0},
        /*output=*/{TensorType_INT32});
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }
  // Non-zero RHS per-tensor zero point.
  {
    UnallocatedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_INT8, {1, 2, 3}, 0, 0, 0.5f, 0},
        /*rhs=*/{TensorType_INT8, {1, 3, 4}, 0, 0, 0.5f, -2},
        /*output=*/{TensorType_INT32});
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }
  // Non-zero RHS per-channel zero point.
  {
    UnallocatedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_INT8, {1, 2, 3}, 0, 0, 0.5f, 0},
        /*rhs=*/
        {TensorType_INT8,
         {1, 3, 4},
         /*min=*/0.0f,
         /*max=*/0.0f,
         /*scale=*/0.0f,
         /*zero_point=*/0,
         /*per_channel_quantization=*/true,
         /*per_channel_quantization_scales=*/{0.5f, 0.5f, 0.5f, 0.5f},
         /*per_channel_quantization_offsets=*/{0, 1, 0, 0},
         /*channel_index=*/2},
        /*output=*/{TensorType_INT32});
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }
  // Non-zero output zero point.
  {
    UnallocatedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_INT8, {1, 2, 3}, 0, 0, 0.5f, 0},
        /*rhs=*/{TensorType_INT8, {1, 3, 4}, 0, 0, 0.5f, 0},
        /*output=*/{TensorType_INT32, {}, 0, 0, 0.25f, 5});
    EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
  }
}

TEST(BatchMatMulOpTest, Int8InputsInt32OutputAllowsZeroAffineZeroPoints) {
  UnallocatedBatchMatMulOpModel m(
      /*lhs=*/{TensorType_INT8, {1, 2, 3}, 0, 0, 0.5f, 0},
      /*rhs=*/{TensorType_INT8, {1, 3, 4}, 0, 0, 0.5f, 0},
      /*output=*/{TensorType_INT32, {}, 0, 0, 0.25f, 0});
  ASSERT_EQ(m.AllocateTensors(), kTfLiteOk);
  m.PopulateTensor<int8_t>(m.lhs(), {1, 2, 3, 4, 5, 6});
  m.PopulateTensor<int8_t>(m.rhs(),
                           {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18});
  ASSERT_EQ(m.Invoke(), kTfLiteOk);
  EXPECT_THAT(m.GetOutput<int32_t>(),
              ElementsAreArray({74, 80, 86, 92, 173, 188, 203, 218}));
}

TEST(QuantizedBatchMatMulOpTest, Int8ToFloat32RejectsPerChannelRhs) {
  UnallocatedBatchMatMulOpModel m(
      /*lhs=*/{TensorType_INT8, {1, 2, 3}, 0, 0, 0.25f, 0},
      /*rhs=*/
      {TensorType_INT8,
       {1, 3, 2},
       /*min=*/0.0f,
       /*max=*/0.0f,
       /*scale=*/0.0f,
       /*zero_point=*/0,
       /*per_channel_quantization=*/true,
       /*per_channel_quantization_scales=*/{0.5f, 0.25f},
       /*per_channel_quantization_offsets=*/{0, 0},
       /*channel_index=*/2},
      /*output=*/{TensorType_FLOAT32});
  EXPECT_EQ(m.AllocateTensors(), kTfLiteError);
}

TEST(QuantizedBatchMatMulOpTest, Int8ToFloat32LargeAccumDepthNoInt32Overflow) {
  // With asymmetric int8 zero points, each (x - zx) * (w - zw) product can
  // reach 255 * 255 = 65025, so K = 40000 accumulates to +/-2,601,000,000,
  // which exceeds signed int32_t range (+/-2,147,483,647).
  constexpr int kAccumDepth = 40000;
  constexpr float kLhsScale = 1.0f / 256.0f;
  constexpr float kRhsScale = 1.0f / 256.0f;

  struct Case {
    int8_t lhs_val;
    int32_t lhs_zp;
    int8_t rhs_val;
    int32_t rhs_zp;
  };
  const std::vector<Case> cases = {
      // Positive overflow case: (127 - (-128)) * (127 - (-128)) = +65025.
      {/*lhs_val=*/127, /*lhs_zp=*/-128, /*rhs_val=*/127, /*rhs_zp=*/-128},
      // Negative overflow case: (-128 - 127) * (127 - (-128)) = -65025.
      {/*lhs_val=*/-128, /*lhs_zp=*/127, /*rhs_val=*/127, /*rhs_zp=*/-128},
  };

  for (const Case& tc : cases) {
    QuantizedBatchMatMulOpModel m(
        /*lhs=*/{TensorType_INT8,
                 {1, 1, kAccumDepth},
                 0,
                 0,
                 kLhsScale,
                 tc.lhs_zp},
        /*rhs=*/
        {TensorType_INT8, {1, kAccumDepth, 1}, 0, 0, kRhsScale, tc.rhs_zp},
        /*output=*/{TensorType_FLOAT32});

    const std::vector<int8_t> lhs_q(kAccumDepth, tc.lhs_val);
    const std::vector<int8_t> rhs_q(kAccumDepth, tc.rhs_val);
    m.PopulateTensor<int8_t>(m.lhs(), lhs_q);
    m.PopulateTensor<int8_t>(m.rhs(), rhs_q);

    ASSERT_EQ(m.Invoke(), kTfLiteOk);

    int64_t expected_acc = 0;
    for (int k = 0; k < kAccumDepth; ++k) {
      expected_acc +=
          static_cast<int64_t>(static_cast<int32_t>(lhs_q[k]) - tc.lhs_zp) *
          (static_cast<int32_t>(rhs_q[k]) - tc.rhs_zp);
    }
    const float expected = static_cast<float>(
        static_cast<double>(expected_acc) * static_cast<double>(kLhsScale) *
        static_cast<double>(kRhsScale));
    EXPECT_THAT(m.GetOutput<float>(),
                ElementsAreArray(ArrayFloatNear({expected}, 1e-3f)));
  }
}
class MultiAxisBatchMatMulOpModel : public SingleOpModel {
 public:
  MultiAxisBatchMatMulOpModel(int batch, int m, int k, int n, int block_size,
                              const std::vector<float>& scales,
                              const std::vector<int8_t>& b_data)
      : batch_(batch), m_(m), k_(k), n_(n), block_size_(block_size) {
    lhs_id_ = AddInput({TensorType_FLOAT32, {batch, m, k}});

    int num_blocks = block_size > 0 ? (k / block_size) : 1;
    TensorData b_tensor_data;
    b_tensor_data.type = TensorType_INT8;
    b_tensor_data.shape = {batch, k, n};
    b_tensor_data.per_channel_quantization_scales = scales;
    b_tensor_data.per_block_quantization = block_size;
    b_tensor_data.multi_axis_quantization = true;
    b_tensor_data.quantized_dimensions = {2};
    if (block_size > 0) {
      b_tensor_data.scale_shape = {batch, n, num_blocks};
    } else {
      b_tensor_data.scale_shape = {n};
    }

    rhs_id_ = AddConstInput(b_tensor_data, b_data);
    output_id_ = AddOutput({TensorType_FLOAT32, {batch, m, n}});

    SetBuiltinOp(BuiltinOperator_BATCH_MATMUL,
                 BuiltinOptions_BatchMatMulOptions,
                 CreateBatchMatMulOptions(builder_, /*adj_x=*/false,
                                          /*adj_y=*/false,
                                          /*asymmetric_quantize_inputs=*/true)
                     .Union());

    BuildInterpreter({{batch, m, k}, {batch, k, n}}, /*num_threads=*/-1,
                     /*allow_fp32_relax_to_fp16=*/false,
                     /*apply_delegate=*/true, /*allocate_and_delegate=*/false);
  }

  void SetInput(const std::vector<float>& data) {
    PopulateTensor(lhs_id_, data);
  }

  std::vector<float> GetOutput() { return ExtractVector<float>(output_id_); }

 protected:
  int batch_;
  int m_;
  int k_;
  int n_;
  int block_size_;
  int lhs_id_;
  int rhs_id_;
  int output_id_;
};

TEST(MultiAxisBatchMatMulTest, MatchesHandComputedResultBlockwise) {
  // batch=1, m=1, k=32, n=2, block_size=16.
  // num_blocks = 2, num_scales = 1 * 2 * 2 = 4.
  // scale shape is [batch, n, num_blocks] = [1, 2, 2].
  const std::vector<float> scales = {0.1f, 0.2f, 0.3f, 0.4f};
  // RHS data has shape [1, 32, 2]:
  // For l in 0..15: row l has values {1, -1}
  // For l in 16..31: row l has values {2, 3}
  std::vector<int8_t> rhs(32 * 2);
  for (int l = 0; l < 16; ++l) {
    rhs[l * 2 + 0] = 1;
    rhs[l * 2 + 1] = -1;
  }
  for (int l = 16; l < 32; ++l) {
    rhs[l * 2 + 0] = 2;
    rhs[l * 2 + 1] = 3;
  }

  MultiAxisBatchMatMulOpModel m(
      /*batch=*/1, /*m=*/1, /*k=*/32, /*n=*/2, /*block_size=*/16, scales, rhs);

  // Applying a delegate that doesn't support dynamic tensors prepares the graph
  // with the CPU kernel first, which rejects multi-axis quantization. Report
  // that as an incompatibility between the model and the delegate.
  if (m.ApplyDelegate() != kTfLiteOk) {
    m.SetDelegateApplicationStatus(kTfLiteApplicationError);
    GTEST_SKIP() << "The delegate can't be applied to the multi-axis quantized "
                    "graph.";
  }
  if (m.CountOpsExecutedByCpuKernel() > 0) {
    GTEST_SKIP() << "No delegate runs the multi-axis quantized op, which the "
                    "CPU kernel rejects.";
  }
  ASSERT_EQ(m.AllocateTensors(), kTfLiteOk);

  std::vector<float> lhs(32, 1.0f);
  m.SetInput(lhs);

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  // Output channel 0 (j=0):
  //   Block 0 (l in 0..15): 16 * 1.0 * 1 * 0.1 = 1.6
  //   Block 1 (l in 16..31): 16 * 1.0 * 2 * 0.2 = 6.4
  //   Total = 8.0
  // Output channel 1 (j=1):
  //   Block 0 (l in 0..15): 16 * 1.0 * -1 * 0.3 = -4.8
  //   Block 1 (l in 16..31): 16 * 1.0 * 3 * 0.4 = 19.2
  //   Total = 14.4
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear({8.0f, 14.4f}, 1e-4f)));
}

TEST(MultiAxisBatchMatMulTest, MatchesHandComputedResultPerChannel) {
  // batch=1, m=1, k=16, n=2, block_size=0.
  // num_blocks = 1, num_scales = 1 * 2 * 1 = 2.
  const std::vector<float> scales = {0.25f, 0.5f};
  std::vector<int8_t> rhs(16 * 2);
  for (int l = 0; l < 16; ++l) {
    rhs[l * 2 + 0] = 1;
    rhs[l * 2 + 1] = -2;
  }

  MultiAxisBatchMatMulOpModel m(
      /*batch=*/1, /*m=*/1, /*k=*/16, /*n=*/2, /*block_size=*/0, scales, rhs);

  // Applying a delegate that doesn't support dynamic tensors prepares the graph
  // with the CPU kernel first, which rejects multi-axis quantization. Report
  // that as an incompatibility between the model and the delegate.
  if (m.ApplyDelegate() != kTfLiteOk) {
    m.SetDelegateApplicationStatus(kTfLiteApplicationError);
    GTEST_SKIP() << "The delegate can't be applied to the multi-axis quantized "
                    "graph.";
  }
  if (m.CountOpsExecutedByCpuKernel() > 0) {
    GTEST_SKIP() << "No delegate runs the multi-axis quantized op, which the "
                    "CPU kernel rejects.";
  }
  ASSERT_EQ(m.AllocateTensors(), kTfLiteOk);

  std::vector<float> lhs(16, 2.0f);
  m.SetInput(lhs);

  ASSERT_EQ(m.Invoke(), kTfLiteOk);

  // Output channel 0: 16 * 2.0 * 1 * 0.25 = 8.0
  // Output channel 1: 16 * 2.0 * -2 * 0.5 = -32.0
  EXPECT_THAT(m.GetOutput(),
              ElementsAreArray(ArrayFloatNear({8.0f, -32.0f}, 1e-4f)));
}

}  // namespace
}  // namespace tflite
