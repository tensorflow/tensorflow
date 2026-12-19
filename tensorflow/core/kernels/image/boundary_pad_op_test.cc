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

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "tensorflow/core/framework/fake_input.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace {

// Reference mapping from a padded coordinate to the unpadded coordinate it
// copies, independent of the Eigen implementation.
int64_t RefInputCoord(const std::string& mode, int64_t k, int64_t before,
                      int64_t size) {
  k -= before;
  if (mode == "CIRCULAR") return ((k % size) + size) % size;
  return k < 0 ? 0 : (k >= size ? size - 1 : k);
}

class BoundaryPadOpTest : public OpsTestBase {
 protected:
  template <typename T>
  void MakeOp(const std::string& op, const std::string& mode,
              DataType paddings_type = DT_INT32) {
    TF_EXPECT_OK(NodeDefBuilder("boundary_pad_op", op)
                     .Input(FakeInput(DataTypeToEnum<T>::value))
                     .Input(FakeInput(paddings_type))
                     .Attr("mode", mode)
                     .Finalize(node_def()));
    TF_EXPECT_OK(InitOp());
  }
};

#define REGISTER_TEST(T)                                                     \
  TEST_F(BoundaryPadOpTest, TestBoundaryPadCircular##T) {                    \
    MakeOp<T>("BoundaryPad", "CIRCULAR");                                    \
    AddInputFromArray<T>(TensorShape({1, 2, 3, 1}), {1, 2, 3, 4, 5, 6});     \
    AddInputFromArray<int32>(TensorShape({4, 2}), {0, 0, 1, 1, 2, 2, 0, 0}); \
    TF_ASSERT_OK(RunOpKernel());                                             \
                                                                             \
    Tensor expected(allocator(), DataTypeToEnum<T>::value,                   \
                    TensorShape({1, 4, 7, 1}));                              \
    test::FillValues<T>(&expected,                                           \
                        {5, 6, 4, 5, 6, 4, 5, 2, 3, 1, 2, 3, 1, 2,           \
                         5, 6, 4, 5, 6, 4, 5, 2, 3, 1, 2, 3, 1, 2});         \
    test::ExpectTensorEqual<T>(expected, *GetOutput(0));                     \
  }                                                                          \
                                                                             \
  TEST_F(BoundaryPadOpTest, TestBoundaryPadEdge##T) {                        \
    MakeOp<T>("BoundaryPad", "EDGE");                                        \
    AddInputFromArray<T>(TensorShape({1, 2, 3, 1}), {1, 2, 3, 4, 5, 6});     \
    AddInputFromArray<int32>(TensorShape({4, 2}), {0, 0, 1, 1, 2, 2, 0, 0}); \
    TF_ASSERT_OK(RunOpKernel());                                             \
                                                                             \
    Tensor expected(allocator(), DataTypeToEnum<T>::value,                   \
                    TensorShape({1, 4, 7, 1}));                              \
    test::FillValues<T>(&expected,                                           \
                        {1, 1, 1, 2, 3, 3, 3, 1, 1, 1, 2, 3, 3, 3,           \
                         4, 4, 4, 5, 6, 6, 6, 4, 4, 4, 5, 6, 6, 6});         \
    test::ExpectTensorEqual<T>(expected, *GetOutput(0));                     \
  }

REGISTER_TEST(float)
REGISTER_TEST(double)
REGISTER_TEST(quint8)
REGISTER_TEST(qint8)
REGISTER_TEST(qint32)
REGISTER_TEST(uint8_t)
REGISTER_TEST(uint16_t)
REGISTER_TEST(int8_t)
REGISTER_TEST(int16_t)
REGISTER_TEST(int32_t)
REGISTER_TEST(int64_t)

#undef REGISTER_TEST

TEST_F(BoundaryPadOpTest, TestEdgePaddingLargerThanInput) {
  MakeOp<float>("BoundaryPad", "EDGE");
  AddInputFromArray<float>(TensorShape({2}), {7, 8});
  AddInputFromArray<int32>(TensorShape({1, 2}), {3, 4});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({9}));
  test::FillValues<float>(&expected, {7, 7, 7, 7, 8, 8, 8, 8, 8});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(BoundaryPadOpTest, TestCircularPaddingEqualToInput) {
  MakeOp<float>("BoundaryPad", "CIRCULAR");
  AddInputFromArray<float>(TensorShape({3}), {1, 2, 3});
  AddInputFromArray<int32>(TensorShape({1, 2}), {3, 3});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({9}));
  test::FillValues<float>(&expected, {1, 2, 3, 1, 2, 3, 1, 2, 3});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(BoundaryPadOpTest, TestCircularPaddingTooLarge) {
  MakeOp<float>("BoundaryPad", "CIRCULAR");
  AddInputFromArray<float>(TensorShape({3}), {1, 2, 3});
  AddInputFromArray<int32>(TensorShape({1, 2}), {0, 4});
  const absl::Status status = RunOpKernel();
  EXPECT_TRUE(absl::IsInvalidArgument(status)) << status;
}

TEST_F(BoundaryPadOpTest, TestEdgeEmptyDimension) {
  MakeOp<float>("BoundaryPad", "EDGE");
  AddInputFromArray<float>(TensorShape({0}), {});
  AddInputFromArray<int32>(TensorShape({1, 2}), {1, 0});
  const absl::Status status = RunOpKernel();
  EXPECT_TRUE(absl::IsInvalidArgument(status)) << status;
}

TEST_F(BoundaryPadOpTest, TestNegativePadding) {
  MakeOp<float>("BoundaryPad", "EDGE");
  AddInputFromArray<float>(TensorShape({3}), {1, 2, 3});
  AddInputFromArray<int32>(TensorShape({1, 2}), {-1, 0});
  const absl::Status status = RunOpKernel();
  EXPECT_TRUE(absl::IsInvalidArgument(status)) << status;
}

TEST_F(BoundaryPadOpTest, TestInvalidMode) {
  TF_EXPECT_OK(NodeDefBuilder("boundary_pad_op", "BoundaryPad")
                   .Input(FakeInput(DT_FLOAT))
                   .Input(FakeInput(DT_INT32))
                   .Attr("mode", "REFLECT")
                   .Finalize(node_def()));
  EXPECT_FALSE(InitOp().ok());
}

// Compares a rank-3 pad (big enough to exercise the vectorized path) against
// the reference coordinate mapping, for both modes and both paddings types.
TEST_F(BoundaryPadOpTest, TestLargeInputMatchesReference) {
  const std::array<int64_t, 3> in_dims = {3, 37, 129};
  const std::array<std::array<int64_t, 2>, 3> pads = {
      {{1, 2}, {5, 0}, {13, 29}}};
  for (const std::string mode : {"CIRCULAR", "EDGE"}) {
    for (const DataType paddings_type : {DT_INT32, DT_INT64}) {
      SCOPED_TRACE(mode);
      inputs_.clear();
      MakeOp<float>("BoundaryPad", mode, paddings_type);
      AddInput<float>(TensorShape({in_dims[0], in_dims[1], in_dims[2]}),
                      [](int i) -> float { return i; });
      if (paddings_type == DT_INT32) {
        AddInputFromArray<int32>(TensorShape({3, 2}),
                                 {1, 2, 5, 0, 13, 29});
      } else {
        AddInputFromArray<int64_t>(TensorShape({3, 2}),
                                   {1, 2, 5, 0, 13, 29});
      }
      TF_ASSERT_OK(RunOpKernel());

      std::array<int64_t, 3> out_dims;
      for (int d = 0; d < 3; ++d) {
        out_dims[d] = pads[d][0] + in_dims[d] + pads[d][1];
      }
      Tensor expected(allocator(), DT_FLOAT,
                      TensorShape({out_dims[0], out_dims[1], out_dims[2]}));
      auto e = expected.tensor<float, 3>();
      for (int64_t i = 0; i < out_dims[0]; ++i) {
        for (int64_t j = 0; j < out_dims[1]; ++j) {
          for (int64_t k = 0; k < out_dims[2]; ++k) {
            const int64_t a = RefInputCoord(mode, i, pads[0][0], in_dims[0]);
            const int64_t b = RefInputCoord(mode, j, pads[1][0], in_dims[1]);
            const int64_t c = RefInputCoord(mode, k, pads[2][0], in_dims[2]);
            e(i, j, k) = (a * in_dims[1] + b) * in_dims[2] + c;
          }
        }
      }
      test::ExpectTensorEqual<float>(expected, *GetOutput(0));
    }
  }
}

TEST_F(BoundaryPadOpTest, TestGradEdge1D) {
  MakeOp<float>("BoundaryPadGrad", "EDGE");
  AddInputFromArray<float>(TensorShape({5}), {1, 2, 3, 4, 5});
  AddInputFromArray<int32>(TensorShape({1, 2}), {1, 2});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({2}));
  test::FillValues<float>(&expected, {3, 12});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(BoundaryPadOpTest, TestGradCircular1D) {
  MakeOp<float>("BoundaryPadGrad", "CIRCULAR");
  AddInputFromArray<float>(TensorShape({6}), {1, 2, 3, 4, 5, 6});
  AddInputFromArray<int32>(TensorShape({1, 2}), {2, 1});
  TF_ASSERT_OK(RunOpKernel());

  // Padded positions 0, 1 copy input 1, 2; padded position 5 copies input 0.
  Tensor expected(allocator(), DT_FLOAT, TensorShape({3}));
  test::FillValues<float>(&expected, {3 + 6, 4 + 1, 5 + 2});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(BoundaryPadOpTest, TestGradTotalPaddingTooLarge) {
  MakeOp<float>("BoundaryPadGrad", "EDGE");
  AddInputFromArray<float>(TensorShape({3}), {1, 2, 3});
  AddInputFromArray<int32>(TensorShape({1, 2}), {2, 2});
  const absl::Status status = RunOpKernel();
  EXPECT_TRUE(absl::IsInvalidArgument(status)) << status;
}

// The gradient must scatter-add each padded value into the input element it
// was copied from.
TEST_F(BoundaryPadOpTest, TestGradMatchesReference) {
  const std::array<int64_t, 3> out_dims = {2, 5, 7};  // Unpadded shape.
  const std::array<std::array<int64_t, 2>, 3> pads = {
      {{1, 2}, {5, 3}, {0, 7}}};
  std::array<int64_t, 3> in_dims;
  for (int d = 0; d < 3; ++d) {
    in_dims[d] = pads[d][0] + out_dims[d] + pads[d][1];
  }
  for (const std::string mode : {"CIRCULAR", "EDGE"}) {
    SCOPED_TRACE(mode);
    inputs_.clear();
    MakeOp<double>("BoundaryPadGrad", mode, DT_INT64);
    AddInput<double>(TensorShape({in_dims[0], in_dims[1], in_dims[2]}),
                     [](int i) -> double { return (i * 7919) % 1009; });
    AddInputFromArray<int64_t>(TensorShape({3, 2}), {1, 2, 5, 3, 0, 7});
    TF_ASSERT_OK(RunOpKernel());

    const auto grad = inputs_[0].tensor->tensor<double, 3>();
    Tensor expected(allocator(), DT_DOUBLE,
                    TensorShape({out_dims[0], out_dims[1], out_dims[2]}));
    auto e = expected.tensor<double, 3>();
    e.setZero();
    for (int64_t i = 0; i < in_dims[0]; ++i) {
      for (int64_t j = 0; j < in_dims[1]; ++j) {
        for (int64_t k = 0; k < in_dims[2]; ++k) {
          e(RefInputCoord(mode, i, pads[0][0], out_dims[0]),
            RefInputCoord(mode, j, pads[1][0], out_dims[1]),
            RefInputCoord(mode, k, pads[2][0], out_dims[2])) += grad(i, j, k);
        }
      }
    }
    test::ExpectTensorEqual<double>(expected, *GetOutput(0));
  }
}

}  // namespace
}  // namespace tensorflow
