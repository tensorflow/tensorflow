/* Copyright 2015 The TensorFlow Authors. All Rights Reserved.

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
#include <cstdint>
#include <limits>
#include <string>

#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "tensorflow/core/framework/allocator.h"
#include "tensorflow/core/framework/fake_input.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/tensor_util.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/kernels/ops_util.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/lib/strings/str_util.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {

class CropAndResizeOpTest : public OpsTestBase {
 protected:
  template <typename T>
  void MakeOp(float extrapolation_value, const std::string& method) {
    TF_EXPECT_OK(NodeDefBuilder("crop_and_resize_op", "CropAndResize")
                     .Input(FakeInput(DataTypeToEnum<T>::value))
                     .Input(FakeInput(DT_FLOAT))
                     .Input(FakeInput(DT_INT32))
                     .Input(FakeInput(DT_INT32))
                     .Attr("extrapolation_value", extrapolation_value)
                     .Attr("method", method)
                     .Finalize(node_def()));
    TF_EXPECT_OK(InitOp());
  }

  template <typename T>
  void MakeGradImageOp(const std::string& method) {
    TF_EXPECT_OK(NodeDefBuilder("crop_and_resize_grad_image_op",
                                "CropAndResizeGradImage")
                     .Input(FakeInput(DT_FLOAT))
                     .Input(FakeInput(DT_FLOAT))
                     .Input(FakeInput(DT_INT32))
                     .Input(FakeInput(DT_INT32))
                     .Attr("T", DataTypeToEnum<T>::value)
                     .Attr("method", method)
                     .Finalize(node_def()));
    TF_EXPECT_OK(InitOp());
  }

  template <typename T>
  void MakeGradBoxesOp() {
    TF_EXPECT_OK(NodeDefBuilder("crop_and_resize_grad_boxes_op",
                                "CropAndResizeGradBoxes")
                     .Input(FakeInput(DT_FLOAT))
                     .Input(FakeInput(DataTypeToEnum<T>::value))
                     .Input(FakeInput(DT_FLOAT))
                     .Input(FakeInput(DT_INT32))
                     .Attr("method", "bilinear")
                     .Finalize(node_def()));
    TF_EXPECT_OK(InitOp());
  }
};

#define REGISTER_TEST(T)                                               \
  TEST_F(CropAndResizeOpTest, TestCropAndResize##T) {                  \
    MakeOp<T>(0, "bilinear");                                          \
    AddInputFromArray<T>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});     \
    AddInputFromArray<float>(TensorShape({1, 4}), {0, 0, 1, 1});       \
    AddInputFromArray<int32>(TensorShape({1}), {0});                   \
    AddInputFromArray<int32>(TensorShape({2}), {1, 1});                \
    TF_ASSERT_OK(RunOpKernel());                                       \
                                                                       \
    Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 1, 1, 1})); \
    test::FillValues<float>(&expected, {2.5});                         \
    test::ExpectTensorEqual<float>(expected, *GetOutput(0));           \
  }                                                                    \
                                                                       \
  TEST_F(CropAndResizeOpTest, TestCropAndResize##T##nearest) {         \
    MakeOp<T>(0, "nearest");                                           \
    AddInputFromArray<T>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});     \
    AddInputFromArray<float>(TensorShape({1, 4}), {0, 0, 1, 1});       \
    AddInputFromArray<int32>(TensorShape({1}), {0});                   \
    AddInputFromArray<int32>(TensorShape({2}), {1, 1});                \
    TF_ASSERT_OK(RunOpKernel());                                       \
                                                                       \
    Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 1, 1, 1})); \
    test::FillValues<float>(&expected, {4.0});                         \
    test::ExpectTensorEqual<float>(expected, *GetOutput(0));           \
  }

REGISTER_TEST(float)
REGISTER_TEST(double)
REGISTER_TEST(uint8_t)
REGISTER_TEST(uint16_t)
REGISTER_TEST(int8_t)
REGISTER_TEST(int16_t)
REGISTER_TEST(int32_t)
REGISTER_TEST(int64_t)

#undef REGISTER_TEST

TEST_F(CropAndResizeOpTest, TestCropAndResize2x2To1x1Uint8) {
  MakeOp<uint8_t>(0, "bilinear");
  // Input:
  //  1, 2
  //  3, 4
  AddInputFromArray<uint8_t>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});
  AddInputFromArray<float>(TensorShape({1, 4}), {0, 0, 1, 1});
  AddInputFromArray<int32_t>(TensorShape({1}), {0});
  AddInputFromArray<int32_t>(TensorShape({2}), {1, 1});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 1, 1, 1}));
  test::FillValues<float>(&expected, {2.5});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResize2x2To1x1Uint8NearestNeibor) {
  MakeOp<uint8_t>(0, "nearest");
  // Input:
  //  1, 2
  //  3, 4
  AddInputFromArray<uint8_t>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});
  AddInputFromArray<float>(TensorShape({1, 4}), {0, 0, 1, 1});
  AddInputFromArray<int32_t>(TensorShape({1}), {0});
  AddInputFromArray<int32_t>(TensorShape({2}), {1, 1});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 1, 1, 1}));
  test::FillValues<float>(&expected, {4.0});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResize2x2To1x1Flipped) {
  MakeOp<float>(0, "bilinear");
  // Input:
  //  1, 2
  //  3, 4
  AddInputFromArray<float>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});
  AddInputFromArray<float>(TensorShape({1, 4}), {1, 1, 0, 0});
  AddInputFromArray<int32_t>(TensorShape({1}), {0});
  AddInputFromArray<int32_t>(TensorShape({2}), {1, 1});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 1, 1, 1}));
  test::FillValues<float>(&expected, {2.5});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResize2x2To1x1FlippedNearestNeighbor) {
  MakeOp<float>(0, "nearest");
  // Input:
  //  1, 2
  //  3, 4
  AddInputFromArray<float>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});
  AddInputFromArray<float>(TensorShape({1, 4}), {1, 1, 0, 0});
  AddInputFromArray<int32_t>(TensorShape({1}), {0});
  AddInputFromArray<int32_t>(TensorShape({2}), {1, 1});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 1, 1, 1}));
  test::FillValues<float>(&expected, {4.0});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResize2x2To3x3) {
  MakeOp<float>(0, "bilinear");
  // Input:
  //  1, 2
  //  3, 4
  AddInputFromArray<float>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});
  AddInputFromArray<float>(TensorShape({1, 4}), {0, 0, 1, 1});
  AddInputFromArray<int32_t>(TensorShape({1}), {0});
  AddInputFromArray<int32_t>(TensorShape({2}), {3, 3});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 3, 3, 1}));
  // clang-format off
  test::FillValues<float>(&expected,
    {1,  1.5,  2,
     2,  2.5,  3,
     3,  3.5,  4});
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResize2x2To3x3NearestNeighbor) {
  MakeOp<float>(0, "nearest");
  // Input:
  //  1, 2
  //  3, 4
  AddInputFromArray<float>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});
  AddInputFromArray<float>(TensorShape({1, 4}), {0, 0, 1, 1});
  AddInputFromArray<int32_t>(TensorShape({1}), {0});
  AddInputFromArray<int32_t>(TensorShape({2}), {3, 3});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 3, 3, 1}));
  // clang-format off
  test::FillValues<float>(&expected,
    {1,  2,  2,
     3,  4,  4,
     3,  4,  4});
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResize2x2To3x3Flipped) {
  MakeOp<float>(0, "bilinear");
  // Input:
  //  1, 2
  //  3, 4
  AddInputFromArray<float>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});
  AddInputFromArray<float>(TensorShape({1, 4}), {1, 1, 0, 0});
  AddInputFromArray<int32_t>(TensorShape({1}), {0});
  AddInputFromArray<int32_t>(TensorShape({2}), {3, 3});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 3, 3, 1}));
  // clang-format off
  test::FillValues<float>(&expected,
    {4,  3.5,  3,
     3,  2.5,  2,
     2,  1.5,  1});
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResize2x2To3x3FlippedNearestNeighbor) {
  MakeOp<float>(0, "nearest");
  // Input:
  //  1, 2
  //  3, 4
  AddInputFromArray<float>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});
  AddInputFromArray<float>(TensorShape({1, 4}), {1, 1, 0, 0});
  AddInputFromArray<int32_t>(TensorShape({1}), {0});
  AddInputFromArray<int32_t>(TensorShape({2}), {3, 3});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 3, 3, 1}));
  // clang-format off
  test::FillValues<float>(&expected,
    {4,  4,  3,
     4,  4,  3,
     2,  2,  1});
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResize3x3To2x2) {
  MakeOp<float>(0, "bilinear");
  // Input:
  //  1, 2, 3
  //  4, 5, 6
  //  7, 8, 9
  AddInputFromArray<float>(TensorShape({1, 3, 3, 1}),
                           {1, 2, 3, 4, 5, 6, 7, 8, 9});
  AddInputFromArray<float>(TensorShape({2, 4}), {0, 0, 1, 1, 0, 0, 0.5, 0.5});
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {2, 2});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({2, 2, 2, 1}));

  // clang-format off
  test::FillValues<float>(&expected,
    {1,  3,
     7,  9,
     1,  2,
     4,  5});
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResize3x3To2x2NearestNeighbor) {
  MakeOp<float>(0, "nearest");
  // Input:
  //  1, 2, 3
  //  4, 5, 6
  //  7, 8, 9
  AddInputFromArray<float>(TensorShape({1, 3, 3, 1}),
                           {1, 2, 3, 4, 5, 6, 7, 8, 9});
  AddInputFromArray<float>(TensorShape({2, 4}), {0, 0, 1, 1, 0, 0, 0.5, 0.5});
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {2, 2});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({2, 2, 2, 1}));

  // clang-format off
  test::FillValues<float>(&expected,
    {1,  3,
     7,  9,
     1,  2,
     4,  5});
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResize3x3To2x2Flipped) {
  MakeOp<float>(0, "bilinear");
  // Input:
  //  1, 2, 3
  //  4, 5, 6
  //  7, 8, 9
  AddInputFromArray<float>(TensorShape({1, 3, 3, 1}),
                           {1, 2, 3, 4, 5, 6, 7, 8, 9});
  AddInputFromArray<float>(TensorShape({2, 4}), {1, 1, 0, 0, 0.5, 0.5, 0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {2, 2});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({2, 2, 2, 1}));

  // clang-format off
  test::FillValues<float>(&expected,
    {9,  7,
     3,  1,
     5,  4,
     2,  1});
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResize3x3To2x2FlippedNearestNeighbor) {
  MakeOp<float>(0, "nearest");
  // Input:
  //  1, 2, 3
  //  4, 5, 6
  //  7, 8, 9
  AddInputFromArray<float>(TensorShape({1, 3, 3, 1}),
                           {1, 2, 3, 4, 5, 6, 7, 8, 9});
  AddInputFromArray<float>(TensorShape({2, 4}), {1, 1, 0, 0, 0.5, 0.5, 0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {2, 2});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({2, 2, 2, 1}));

  // clang-format off
  test::FillValues<float>(&expected,
    {9,  7,
     3,  1,
     5,  4,
     2,  1});
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResize2x2To3x3Extrapolated) {
  const float v = -1;
  MakeOp<float>(v, "bilinear");
  // Input:
  //  1, 2
  //  3, 4
  AddInputFromArray<float>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});
  AddInputFromArray<float>(TensorShape({1, 4}), {-1, -1, 1, 1});
  AddInputFromArray<int32_t>(TensorShape({1}), {0});
  AddInputFromArray<int32_t>(TensorShape({2}), {3, 3});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 3, 3, 1}));
  // clang-format off
  test::FillValues<float>(&expected,
    {v,  v,  v,
     v,  1,  2,
     v,  3,  4});
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResize2x2To3x3NoCrop) {
  MakeOp<float>(0, "bilinear");
  // Input:
  //  1, 2
  //  3, 4
  AddInputFromArray<float>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});
  AddInputFromArray<float>(TensorShape({0, 4}), {});
  AddInputFromArray<int32_t>(TensorShape({0}), {});
  AddInputFromArray<int32_t>(TensorShape({2}), {3, 3});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({0, 3, 3, 1}));
  // clang-format off
  test::FillValues<float>(&expected, {});
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestInvalidInputShape) {
  MakeOp<float>(0, "bilinear");
  AddInputFromArray<float>(TensorShape({2, 2, 1}), {1, 2, 3, 4});
  AddInputFromArray<float>(TensorShape({1, 4}), {0, 0, 1, 1});
  AddInputFromArray<int32_t>(TensorShape({1}), {0});
  AddInputFromArray<int32_t>(TensorShape({2}), {4, 4});
  absl::Status s = RunOpKernel();
  ASSERT_FALSE(s.ok());
  EXPECT_TRUE(absl::StrContains(s.ToString(), "input image must be 4-D")) << s;
}

TEST_F(CropAndResizeOpTest, TestInvalidBoxIndexShape) {
  MakeOp<float>(0, "bilinear");
  AddInputFromArray<float>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});
  AddInputFromArray<float>(TensorShape({1, 4}), {0, 0, 1, 1});
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {4, 4});
  absl::Status s = RunOpKernel();
  ASSERT_FALSE(s.ok());
  EXPECT_TRUE(
      absl::StrContains(s.ToString(), "box_index has incompatible shape"))
      << s;
}

TEST_F(CropAndResizeOpTest, TestInvalidBoxIndex) {
  MakeOp<float>(0, "bilinear");
  AddInputFromArray<float>(TensorShape({1, 2, 2, 1}), {1, 2, 3, 4});
  AddInputFromArray<float>(TensorShape({1, 4}), {0, 0, 1, 1});
  AddInputFromArray<int32_t>(TensorShape({1}), {1});
  AddInputFromArray<int32_t>(TensorShape({2}), {3, 3});
  absl::Status s = RunOpKernel();
  ASSERT_FALSE(s.ok());
  EXPECT_TRUE(absl::StrContains(s.ToString(),
                                "box_index has values outside [0, batch_size)"))
      << s;
}

TEST_F(CropAndResizeOpTest, TestWithSharding) {
  MakeOp<float>(0, "bilinear");
  // Generate a relatively large input (999x999) so that sharding happens.
  const int kLength = 999;  // Length of the input. Must use an odd number.
  const int kHalf = (kLength + 1) / 2;  // Half size for the cropped result.

  // Input:
  //  0, 1, 2, ..., 998
  //  0, 1, 2, ..., 998
  //  ... (altogether 999 lines)
  //  0, 1, 2, ..., 998
  AddInput<float>(TensorShape({1, kLength, kLength, 1}),
                  [=](int i) -> float { return i % kLength; });
  AddInputFromArray<float>(TensorShape({2, 4}),
                           {0, 0, 0.5, 0.5, 0.5, 0.5, 1, 1});
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {kHalf, kHalf});

  TF_ASSERT_OK(RunOpKernel());

  // Generate result tensor.
  // Result 1:
  //  0, 1, 2, ..., 499
  //  ... (altogether 500 lines)
  //  0, 1, 2, ..., 499
  Tensor result1(allocator(), DT_FLOAT, TensorShape({1, kHalf, kHalf, 1}));
  test::FillFn<float>(&result1, [=](int i) -> float { return i % kHalf; });

  // Result 2:
  //  499, 500, 501, ..., 998
  //  ... (altogether 500 lines)
  //  499, 500, 501, ..., 998
  Tensor result2(allocator(), DT_FLOAT, TensorShape({1, kHalf, kHalf, 1}));
  test::FillFn<float>(&result2,
                      [=](int i) -> float { return i % kHalf + kHalf - 1; });

  // Expected result is the concat of the two tensors.
  Tensor expected(allocator(), DT_FLOAT, TensorShape({2, kHalf, kHalf, 1}));
  TF_ASSERT_OK(tensor::Concat({result1, result2}, &expected));

  // Compare result.
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResizeNonFiniteHeightScale) {
  const float v = -2.5f;
  const float kMaxFloat = std::numeric_limits<float>::max();
  const float kLowestFloat = std::numeric_limits<float>::lowest();
  MakeOp<float>(v, "bilinear");
  // Input:
  //  1, 2, 3
  //  4, 5, 6
  //  7, 8, 9
  AddInputFromArray<float>(TensorShape({1, 3, 3, 1}),
                           {1, 2, 3, 4, 5, 6, 7, 8, 9});
  // Box 0 is in range. Boxes 1-4 are finite, but their y scale becomes
  // +/-inf, producing NaN in_y via 0 * (+/-inf) or (+/-inf) + (-/+inf).
  AddInputFromArray<float>(
      TensorShape({5, 4}),
      {
          0.0f,         0.0f, 1.0f,         1.0f,  // valid
          0.0f,         0.0f, kMaxFloat,    1.0f,  // +inf scale
          kLowestFloat, 0.0f, 0.0f,         1.0f,  // -inf + inf
          0.0f,         0.0f, kLowestFloat, 1.0f,  // -inf scale
          kMaxFloat,    0.0f, 0.0f,         1.0f,  // +inf - inf
      });
  AddInputFromArray<int32_t>(TensorShape({5}), {0, 0, 0, 0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {2, 2});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({5, 2, 2, 1}));
  // clang-format off
  test::FillValues<float>(&expected, {
      1, 3, 7, 9,
      v, v, v, v,
      v, v, v, v,
      v, v, v, v,
      v, v, v, v,
  });
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResizeNonFiniteWidthScaleBilinear) {
  const float v = -2.5f;
  const float kMaxFloat = std::numeric_limits<float>::max();
  const float kLowestFloat = std::numeric_limits<float>::lowest();
  MakeOp<float>(v, "bilinear");
  AddInputFromArray<float>(TensorShape({1, 3, 3, 1}),
                           {1, 2, 3, 4, 5, 6, 7, 8, 9});
  // All boxes have valid y coordinates [0, 1] so execution reaches the
  // bilinear x-coordinate guard. Boxes 1-4 produce +/-inf width_scale and NaN
  // in_x coordinates.
  AddInputFromArray<float>(
      TensorShape({5, 4}),
      {
          0.0f, 0.0f,         1.0f, 1.0f,          // valid
          0.0f, 0.0f,         1.0f, kMaxFloat,     // +inf scale
          0.0f, kLowestFloat, 1.0f, 0.0f,          // -inf + inf
          0.0f, 0.0f,         1.0f, kLowestFloat,  // -inf scale
          0.0f, kMaxFloat,    1.0f, 0.0f,          // +inf - inf
      });
  AddInputFromArray<int32_t>(TensorShape({5}), {0, 0, 0, 0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {2, 2});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({5, 2, 2, 1}));
  // clang-format off
  test::FillValues<float>(&expected, {
      1, 3, 7, 9,
      v, v, v, v,
      v, v, v, v,
      v, v, v, v,
      v, v, v, v,
  });
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResizeNonFiniteWidthScaleNearest) {
  const float v = -2.5f;
  const float kMaxFloat = std::numeric_limits<float>::max();
  const float kLowestFloat = std::numeric_limits<float>::lowest();
  MakeOp<float>(v, "nearest");
  AddInputFromArray<float>(TensorShape({1, 3, 3, 1}),
                           {1, 2, 3, 4, 5, 6, 7, 8, 9});
  // Boxes 1-4 have valid y coordinates so execution reaches the nearest-mode
  // x-coordinate guard; Box 5 exercises the y-coordinate guard in nearest mode.
  AddInputFromArray<float>(
      TensorShape({6, 4}),
      {
          0.0f, 0.0f,         1.0f,      1.0f,          // valid
          0.0f, 0.0f,         1.0f,      kMaxFloat,     // +inf x scale
          0.0f, kLowestFloat, 1.0f,      0.0f,          // -inf + inf x
          0.0f, 0.0f,         1.0f,      kLowestFloat,  // -inf x scale
          0.0f, kMaxFloat,    1.0f,      0.0f,          // +inf - inf x
          0.0f, 0.0f,         kMaxFloat, 1.0f,          // +inf y scale
      });
  AddInputFromArray<int32_t>(TensorShape({6}), {0, 0, 0, 0, 0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {2, 2});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({6, 2, 2, 1}));
  // clang-format off
  test::FillValues<float>(&expected, {
      1, 3, 7, 9,
      v, v, v, v,
      v, v, v, v,
      v, v, v, v,
      v, v, v, v,
      v, v, v, v,
  });
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest,
       TestCropAndResizeSinglePixelImageNonFiniteCoordinateBilinear) {
  const float v = -2.5f;
  const float kMaxFloat = std::numeric_limits<float>::max();
  MakeOp<float>(v, "bilinear");
  AddInputFromArray<float>(TensorShape({1, 1, 1, 2}), {7.0f, 8.0f});
  // With a 1x1 image and 1x1 crop, (y1 + y2) or (x1 + x2) becomes +inf and
  // 0.5 * (+inf) * 0 yields NaN.
  // clang-format off
  AddInputFromArray<float>(
      TensorShape({3, 4}),
      {
          0.0f,      0.0f,      1.0f,      1.0f,       // valid
          kMaxFloat, 0.0f,      kMaxFloat, 1.0f,       // NaN in_y
          0.0f,      kMaxFloat, 1.0f,      kMaxFloat,  // NaN in_x
      });
  // clang-format on
  AddInputFromArray<int32_t>(TensorShape({3}), {0, 0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {1, 1});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({3, 1, 1, 2}));
  test::FillValues<float>(&expected, {7.0f, 8.0f, v, v, v, v});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest,
       TestCropAndResizeSinglePixelImageNonFiniteCoordinateNearest) {
  const float v = -2.5f;
  const float kMaxFloat = std::numeric_limits<float>::max();
  const float kLowestFloat = std::numeric_limits<float>::lowest();
  MakeOp<float>(v, "nearest");
  AddInputFromArray<float>(TensorShape({1, 1, 1, 2}), {7.0f, 8.0f});
  // With a 1x1 image and 2x2 crop, (y2 - y1) or (x2 - x1) becomes +inf and
  // (+inf) * (1 - 1) yields NaN scale.
  // clang-format off
  AddInputFromArray<float>(
      TensorShape({3, 4}),
      {
          0.0f,         0.0f,         1.0f,      1.0f,       // valid
          kLowestFloat, 0.0f,         kMaxFloat, 1.0f,       // NaN in_y
          0.0f,         kLowestFloat, 1.0f,      kMaxFloat,  // NaN in_x
      });
  // clang-format on
  AddInputFromArray<int32_t>(TensorShape({3}), {0, 0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {2, 2});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({3, 2, 2, 2}));
  // clang-format off
  test::FillValues<float>(&expected, {
      7.0f, 8.0f, 7.0f, 8.0f, 7.0f, 8.0f, 7.0f, 8.0f,
      v, v, v, v, v, v, v, v,
      v, v, v, v, v, v, v, v,
  });
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResizeLargeHeightUpperBoundBilinear) {
  // (1 << 24) + 3 = 16777219 rounds up to 16777220.0f in float32;
  // MaxCoordinate steps back to 16777218.0f so indices stay within [0, kDim-1].
  constexpr int kDim = (1 << 24) + 4;
  constexpr float kExtrap = -2.5f;
  const float kBelowOne = std::nextafter(1.0f, 0.0f);
  MakeOp<uint8_t>(kExtrap, "bilinear");
  AddInput<uint8_t>(TensorShape({1, kDim, 1, 1}),
                    [](int i) -> uint8_t { return i == kDim - 2 ? 7 : 1; });
  // clang-format off
  AddInputFromArray<float>(
      TensorShape({2, 4}),
      {
          0.0f,      0.0f, 1.0f,      1.0f,  // y=1 -> 16777220 (extrapolated)
          kBelowOne, 0.0f, kBelowOne, 1.0f,  // y -> 16777218 (in bounds)
      });
  // clang-format on
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {2, 1});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({2, 2, 1, 1}));
  test::FillValues<float>(&expected, {1.0f, kExtrap, 7.0f, 7.0f});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResizeLargeHeightUpperBoundNearest) {
  constexpr int kDim = (1 << 24) + 4;
  constexpr float kExtrap = -2.5f;
  const float kBelowOne = std::nextafter(1.0f, 0.0f);
  MakeOp<uint8_t>(kExtrap, "nearest");
  AddInput<uint8_t>(TensorShape({1, kDim, 1, 1}),
                    [](int i) -> uint8_t { return i == kDim - 2 ? 7 : 1; });
  // clang-format off
  AddInputFromArray<float>(
      TensorShape({2, 4}),
      {
          0.0f,      0.0f, 1.0f,      1.0f,  // y=1 -> 16777220 (extrapolated)
          kBelowOne, 0.0f, kBelowOne, 1.0f,  // y -> 16777218 (in bounds)
      });
  // clang-format on
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {2, 1});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({2, 2, 1, 1}));
  test::FillValues<float>(&expected, {1.0f, kExtrap, 7.0f, 7.0f});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResizeLargeWidthUpperBoundBilinear) {
  constexpr int kDim = (1 << 24) + 4;
  constexpr float kExtrap = -2.5f;
  const float kBelowOne = std::nextafter(1.0f, 0.0f);
  MakeOp<uint8_t>(kExtrap, "bilinear");
  AddInput<uint8_t>(TensorShape({1, 1, kDim, 1}),
                    [](int i) -> uint8_t { return i == kDim - 2 ? 7 : 1; });
  // clang-format off
  AddInputFromArray<float>(
      TensorShape({2, 4}),
      {
          0.0f, 0.0f,      1.0f, 1.0f,       // x=1 -> 16777220 (extrapolated)
          0.0f, kBelowOne, 1.0f, kBelowOne,  // x -> 16777218 (in bounds)
      });
  // clang-format on
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {1, 2});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({2, 1, 2, 1}));
  test::FillValues<float>(&expected, {1.0f, kExtrap, 7.0f, 7.0f});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResizeLargeWidthUpperBoundNearest) {
  constexpr int kDim = (1 << 24) + 4;
  constexpr float kExtrap = -2.5f;
  const float kBelowOne = std::nextafter(1.0f, 0.0f);
  MakeOp<uint8_t>(kExtrap, "nearest");
  AddInput<uint8_t>(TensorShape({1, 1, kDim, 1}),
                    [](int i) -> uint8_t { return i == kDim - 2 ? 7 : 1; });
  // clang-format off
  AddInputFromArray<float>(
      TensorShape({2, 4}),
      {
          0.0f, 0.0f,      1.0f, 1.0f,       // x=1 -> 16777220 (extrapolated)
          0.0f, kBelowOne, 1.0f, kBelowOne,  // x -> 16777218 (in bounds)
      });
  // clang-format on
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({2}), {1, 2});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({2, 1, 2, 1}));
  test::FillValues<float>(&expected, {1.0f, kExtrap, 7.0f, 7.0f});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest,
       TestCropAndResizeGradImageLargeHeightUpperBoundBilinear) {
  constexpr int kDim = (1 << 24) + 4;
  const float kBelowOne = std::nextafter(1.0f, 0.0f);
  MakeGradImageOp<float>("bilinear");
  AddInputFromArray<float>(TensorShape({2, 2, 1, 1}),
                           {3.0f, 5.0f, 7.0f, 11.0f});
  // clang-format off
  AddInputFromArray<float>(
      TensorShape({2, 4}),
      {
          0.0f,      0.0f, 1.0f,      1.0f,  // y=1 -> 16777220 (skipped)
          kBelowOne, 0.0f, kBelowOne, 1.0f,  // y -> 16777218 (in bounds)
      });
  // clang-format on
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({4}), {1, kDim, 1, 1});
  TF_ASSERT_OK(RunOpKernel());

  const auto output = GetOutput(0)->flat<float>();
  ASSERT_EQ(output.size(), kDim);
  EXPECT_EQ(output(0), 3.0f);
  EXPECT_EQ(output(kDim - 2), 18.0f);
  EXPECT_EQ(output(kDim - 1), 0.0f);
  int non_zero_count = 0;
  for (int i = 0; i < kDim; ++i) {
    if (output(i) != 0.0f) {
      ++non_zero_count;
    }
  }
  EXPECT_EQ(non_zero_count, 2);
}

TEST_F(CropAndResizeOpTest,
       TestCropAndResizeGradImageLargeHeightUpperBoundNearest) {
  constexpr int kDim = (1 << 24) + 4;
  const float kBelowOne = std::nextafter(1.0f, 0.0f);
  MakeGradImageOp<float>("nearest");
  AddInputFromArray<float>(TensorShape({2, 2, 1, 1}),
                           {3.0f, 5.0f, 7.0f, 11.0f});
  // clang-format off
  AddInputFromArray<float>(
      TensorShape({2, 4}),
      {
          0.0f,      0.0f, 1.0f,      1.0f,  // y=1 -> 16777220 (skipped)
          kBelowOne, 0.0f, kBelowOne, 1.0f,  // y -> 16777218 (in bounds)
      });
  // clang-format on
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({4}), {1, kDim, 1, 1});
  TF_ASSERT_OK(RunOpKernel());

  const auto output = GetOutput(0)->flat<float>();
  ASSERT_EQ(output.size(), kDim);
  EXPECT_EQ(output(0), 3.0f);
  EXPECT_EQ(output(kDim - 2), 18.0f);
  EXPECT_EQ(output(kDim - 1), 0.0f);
  int non_zero_count = 0;
  for (int i = 0; i < kDim; ++i) {
    if (output(i) != 0.0f) {
      ++non_zero_count;
    }
  }
  EXPECT_EQ(non_zero_count, 2);
}

TEST_F(CropAndResizeOpTest,
       TestCropAndResizeGradImageLargeWidthUpperBoundBilinear) {
  constexpr int kDim = (1 << 24) + 4;
  const float kBelowOne = std::nextafter(1.0f, 0.0f);
  MakeGradImageOp<float>("bilinear");
  AddInputFromArray<float>(TensorShape({2, 1, 2, 1}),
                           {3.0f, 5.0f, 7.0f, 11.0f});
  // clang-format off
  AddInputFromArray<float>(
      TensorShape({2, 4}),
      {
          0.0f, 0.0f,      1.0f, 1.0f,       // x=1 -> 16777220 (skipped)
          0.0f, kBelowOne, 1.0f, kBelowOne,  // x -> 16777218 (in bounds)
      });
  // clang-format on
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({4}), {1, 1, kDim, 1});
  TF_ASSERT_OK(RunOpKernel());

  const auto output = GetOutput(0)->flat<float>();
  ASSERT_EQ(output.size(), kDim);
  EXPECT_EQ(output(0), 3.0f);
  EXPECT_EQ(output(kDim - 2), 18.0f);
  EXPECT_EQ(output(kDim - 1), 0.0f);
  int non_zero_count = 0;
  for (int i = 0; i < kDim; ++i) {
    if (output(i) != 0.0f) {
      ++non_zero_count;
    }
  }
  EXPECT_EQ(non_zero_count, 2);
}

TEST_F(CropAndResizeOpTest,
       TestCropAndResizeGradImageLargeWidthUpperBoundNearest) {
  constexpr int kDim = (1 << 24) + 4;
  const float kBelowOne = std::nextafter(1.0f, 0.0f);
  MakeGradImageOp<float>("nearest");
  AddInputFromArray<float>(TensorShape({2, 1, 2, 1}),
                           {3.0f, 5.0f, 7.0f, 11.0f});
  // clang-format off
  AddInputFromArray<float>(
      TensorShape({2, 4}),
      {
          0.0f, 0.0f,      1.0f, 1.0f,       // x=1 -> 16777220 (skipped)
          0.0f, kBelowOne, 1.0f, kBelowOne,  // x -> 16777218 (in bounds)
      });
  // clang-format on
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  AddInputFromArray<int32_t>(TensorShape({4}), {1, 1, kDim, 1});
  TF_ASSERT_OK(RunOpKernel());

  const auto output = GetOutput(0)->flat<float>();
  ASSERT_EQ(output.size(), kDim);
  EXPECT_EQ(output(0), 3.0f);
  EXPECT_EQ(output(kDim - 2), 18.0f);
  EXPECT_EQ(output(kDim - 1), 0.0f);
  int non_zero_count = 0;
  for (int i = 0; i < kDim; ++i) {
    if (output(i) != 0.0f) {
      ++non_zero_count;
    }
  }
  EXPECT_EQ(non_zero_count, 2);
}

TEST_F(CropAndResizeOpTest, TestCropAndResizeGradBoxesLargeHeightUpperBound) {
  constexpr int kDim = (1 << 24) + 4;
  const float kBelowOne = std::nextafter(1.0f, 0.0f);
  MakeGradBoxesOp<uint8_t>();
  AddInputFromArray<float>(TensorShape({2, 1, 1, 1}), {2.0f, 2.0f});
  // Row kDim - 2 has horizontal values {1, 5} so in-bounds x interpolation
  // produces non-zero dx1/dx2 gradients when y = 16777218 stays in bounds.
  AddInput<uint8_t>(TensorShape({1, kDim, 2, 1}), [](int i) -> uint8_t {
    return i == 2 * (kDim - 2) + 1 ? 5 : 1;
  });
  // clang-format off
  AddInputFromArray<float>(
      TensorShape({2, 4}),
      {
          1.0f,      0.0f, 1.0f,      1.0f,  // y -> 16777220 (skipped)
          kBelowOne, 0.0f, kBelowOne, 1.0f,  // y -> 16777218 (in bounds)
      });
  // clang-format on
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({2, 4}));
  // clang-format off
  test::FillValues<float>(&expected, {
      0.0f, 0.0f, 0.0f, 0.0f,
      0.0f, 4.0f, 0.0f, 4.0f,
  });
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(CropAndResizeOpTest, TestCropAndResizeGradBoxesLargeWidthUpperBound) {
  constexpr int kDim = (1 << 24) + 4;
  const float kBelowOne = std::nextafter(1.0f, 0.0f);
  MakeGradBoxesOp<uint8_t>();
  AddInputFromArray<float>(TensorShape({2, 1, 1, 1}), {2.0f, 2.0f});
  // Column kDim - 2 has vertical values {1, 5} so in-bounds y interpolation
  // produces non-zero dy1/dy2 gradients when x = 16777218 stays in bounds.
  AddInput<uint8_t>(TensorShape({1, 2, kDim, 1}), [](int i) -> uint8_t {
    return i == kDim + (kDim - 2) ? 5 : 1;
  });
  // clang-format off
  AddInputFromArray<float>(
      TensorShape({2, 4}),
      {
          0.0f, 1.0f,      1.0f, 1.0f,       // x -> 16777220 (skipped)
          0.0f, kBelowOne, 1.0f, kBelowOne,  // x -> 16777218 (in bounds)
      });
  // clang-format on
  AddInputFromArray<int32_t>(TensorShape({2}), {0, 0});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({2, 4}));
  // clang-format off
  test::FillValues<float>(&expected, {
      0.0f, 0.0f, 0.0f, 0.0f,
      4.0f, 0.0f, 4.0f, 0.0f,
  });
  // clang-format on
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

}  // namespace tensorflow
