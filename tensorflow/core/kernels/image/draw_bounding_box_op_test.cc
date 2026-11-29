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

#include <cfloat>
#include <cstdint>
#include <limits>
#include <vector>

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

class DrawBoundingBoxOpTest : public OpsTestBase {
 protected:
  template <typename T>
  void MakeDrawBoundingBoxesOp() {
    TF_ASSERT_OK(NodeDefBuilder("draw_bounding_boxes", "DrawBoundingBoxes")
                     .Input(FakeInput(DataTypeToEnum<T>::value))
                     .Input(FakeInput(DT_FLOAT))
                     .Attr("T", DataTypeToEnum<T>::value)
                     .Finalize(node_def()));
    TF_ASSERT_OK(InitOp());
  }

  template <typename T>
  void MakeDrawBoundingBoxesV2Op() {
    TF_ASSERT_OK(NodeDefBuilder("draw_bounding_boxes_v2", "DrawBoundingBoxesV2")
                     .Input(FakeInput(DataTypeToEnum<T>::value))
                     .Input(FakeInput(DT_FLOAT))
                     .Input(FakeInput(DT_FLOAT))
                     .Attr("T", DataTypeToEnum<T>::value)
                     .Finalize(node_def()));
    TF_ASSERT_OK(InitOp());
  }

  void RunGraySingleBox(int64_t height, int64_t width,
                        const std::vector<float>& box) {
    MakeDrawBoundingBoxesOp<float>();
    AddInputFromArray<float>(TensorShape({1, height, width, 1}),
                             std::vector<float>(height * width, 0.0f));
    AddInputFromArray<float>(TensorShape({1, 1, 4}), box);
    TF_ASSERT_OK(RunOpKernel());
    ASSERT_NE(GetOutput(0), nullptr);
    EXPECT_EQ(GetOutput(0)->shape(), TensorShape({1, height, width, 1}));
  }
};

TEST_F(DrawBoundingBoxOpTest, ValidBoxDrawsBorder) {
  MakeDrawBoundingBoxesOp<float>();
  // 4x4 RGB image initialized to zero; default color 0 is yellow (1, 1, 0).
  AddInputFromArray<float>(TensorShape({1, 4, 4, 3}),
                           std::vector<float>(4 * 4 * 3, 0.0f));
  AddInputFromArray<float>(TensorShape({1, 1, 4}), {0.0f, 0.0f, 1.0f, 1.0f});
  TF_ASSERT_OK(RunOpKernel());
  ASSERT_NE(GetOutput(0), nullptr);
  EXPECT_EQ(GetOutput(0)->shape(), TensorShape({1, 4, 4, 3}));

  std::vector<float> expected_vals(4 * 4 * 3, 0.0f);
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      if (r == 0 || r == 3 || c == 0 || c == 3) {
        expected_vals[(r * 4 + c) * 3 + 0] = 1.0f;
        expected_vals[(r * 4 + c) * 3 + 1] = 1.0f;
        expected_vals[(r * 4 + c) * 3 + 2] = 0.0f;
      }
    }
  }
  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 4, 4, 3}));
  test::FillValues<float>(&expected, expected_vals);
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, ValidBoxV2CustomColorHalf) {
  MakeDrawBoundingBoxesV2Op<Eigen::half>();
  AddInputFromArray<Eigen::half>(
      TensorShape({1, 3, 3, 3}),
      std::vector<Eigen::half>(3 * 3 * 3, Eigen::half(0.0f)));
  AddInputFromArray<float>(TensorShape({1, 1, 4}), {0.0f, 0.0f, 1.0f, 1.0f});
  AddInputFromArray<float>(TensorShape({1, 4}), {0.25f, 0.5f, 0.75f, 1.0f});
  TF_ASSERT_OK(RunOpKernel());

  std::vector<Eigen::half> expected_vals(3 * 3 * 3, Eigen::half(0.0f));
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      if (r == 0 || r == 2 || c == 0 || c == 2) {
        expected_vals[(r * 3 + c) * 3 + 0] = Eigen::half(0.25f);
        expected_vals[(r * 3 + c) * 3 + 1] = Eigen::half(0.5f);
        expected_vals[(r * 3 + c) * 3 + 2] = Eigen::half(0.75f);
      }
    }
  }
  Tensor expected(allocator(), DT_HALF, TensorShape({1, 3, 3, 3}));
  test::FillValues<Eigen::half>(&expected, expected_vals);
  test::ExpectTensorEqual<Eigen::half>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, ValidPartiallyOutsideBoxClipsEdges) {
  // Top and left edges lie outside [-0.5 * 3 = -1.5 -> -1], so only bottom
  // (row 1, cols 0..1) and right (rows 0..1, col 1) are drawn.
  RunGraySingleBox(4, 4, {-0.5f, -0.5f, 0.5f, 0.5f});

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 4, 4, 1}));
  test::FillValues<float>(&expected, {
                                         0.0f,
                                         1.0f,
                                         0.0f,
                                         0.0f,  // row 0
                                         1.0f,
                                         1.0f,
                                         0.0f,
                                         0.0f,  // row 1
                                         0.0f,
                                         0.0f,
                                         0.0f,
                                         0.0f,  // row 2
                                         0.0f,
                                         0.0f,
                                         0.0f,
                                         0.0f,  // row 3
                                     });
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, ValidFractionalCoordTruncatesToZero) {
  // -0.1f * 3 = -0.3f truncates toward zero to index 0, so top/left lines draw.
  RunGraySingleBox(4, 4, {-0.1f, -0.1f, 0.5f, 0.5f});

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 4, 4, 1}));
  test::FillValues<float>(&expected, {
                                         1.0f,
                                         1.0f,
                                         0.0f,
                                         0.0f,  // row 0
                                         1.0f,
                                         1.0f,
                                         0.0f,
                                         0.0f,  // row 1
                                         0.0f,
                                         0.0f,
                                         0.0f,
                                         0.0f,  // row 2
                                         0.0f,
                                         0.0f,
                                         0.0f,
                                         0.0f,  // row 3
                                     });
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, ValidInvertedAndOutsideBoxesSkipped) {
  MakeDrawBoundingBoxesOp<float>();
  AddInputFromArray<float>(TensorShape({1, 4, 4, 1}),
                           std::vector<float>(16, 0.0f));
  AddInputFromArray<float>(TensorShape({1, 2, 4}), {
                                                       0.8f,
                                                       0.0f,
                                                       0.2f,
                                                       1.0f,
                                                       2.0f,
                                                       0.0f,
                                                       3.0f,
                                                       1.0f,
                                                   });
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 4, 4, 1}));
  test::FillValues<float>(&expected, std::vector<float>(16, 0.0f));
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, OverflowYMinDoesNotWrapAndDraw) {
  // Huge positive y_min must remain >= height (inverted/outside) rather than
  // overflowing int64_t and wrapping negative to draw a spurious box.
  RunGraySingleBox(4, 4, {2.71828446e23f, 0.0f, 0.5f, 0.5f});

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 4, 4, 1}));
  test::FillValues<float>(&expected, std::vector<float>(16, 0.0f));
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, OverflowXMinDoesNotWrapAndDraw) {
  RunGraySingleBox(4, 4, {0.0f, 1e30f, 0.5f, 0.5f});

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 4, 4, 1}));
  test::FillValues<float>(&expected, std::vector<float>(16, 0.0f));
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, OverflowYMaxClampsWithoutWrapping) {
  // y_min=0 (row 0), y_max=1e30 (clamped to height=5 -> outside bottom),
  // x_min=0.25 (col 1), x_max=0.75 (col 3): top, left, and right edges draw.
  RunGraySingleBox(5, 5, {0.0f, 0.25f, 1e30f, 0.75f});

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 5, 5, 1}));
  test::FillValues<float>(&expected, {
                                         0.0f, 1.0f, 1.0f, 1.0f, 0.0f,  // row 0
                                         0.0f, 1.0f, 0.0f, 1.0f, 0.0f,  // row 1
                                         0.0f, 1.0f, 0.0f, 1.0f, 0.0f,  // row 2
                                         0.0f, 1.0f, 0.0f, 1.0f, 0.0f,  // row 3
                                         0.0f, 1.0f, 0.0f, 1.0f, 0.0f,  // row 4
                                     });
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, OverflowXMaxClampsWithoutWrapping) {
  // y_min=0.25 (row 1), y_max=0.75 (row 3), x_min=0 (col 0),
  // x_max=2.71821061e23f (clamped to width=5 -> outside right): top, bottom,
  // and left edges draw without float-to-int64 overflow.
  RunGraySingleBox(5, 5, {0.25f, 0.0f, 0.75f, 2.71821061e23f});

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 5, 5, 1}));
  test::FillValues<float>(&expected, {
                                         0.0f, 0.0f, 0.0f, 0.0f, 0.0f,  // row 0
                                         1.0f, 1.0f, 1.0f, 1.0f, 1.0f,  // row 1
                                         1.0f, 0.0f, 0.0f, 0.0f, 0.0f,  // row 2
                                         1.0f, 1.0f, 1.0f, 1.0f, 1.0f,  // row 3
                                         0.0f, 0.0f, 0.0f, 0.0f, 0.0f,  // row 4
                                     });
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, NegativeOverflowAndFltMaxClampedWithoutUB) {
  // Exercise negative overflow and FLT_MAX/-FLT_MAX across all four coords:
  // box 0: [-FLT_MAX, 0.25, 0.5, 0.75] -> bottom (row 2, col 1..3), left/right
  //        (row 0..2, col 1 & 3).
  // box 1: [-1e30, -1e30, -1e29, -1e29] -> outside, skipped.
  // box 2: [0.5, 0.0, -1e30, 0.5] -> inverted, skipped.
  // box 3: [FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX] -> outside, skipped.
  MakeDrawBoundingBoxesOp<float>();
  AddInputFromArray<float>(TensorShape({1, 5, 5, 1}),
                           std::vector<float>(25, 0.0f));
  AddInputFromArray<float>(
      TensorShape({1, 4, 4}),
      {
          -FLT_MAX, 0.25f, 0.5f, 0.75f,       // clipped top
          -1e30f, -1e30f, -1e29f, -1e29f,     // completely outside
          0.5f, 0.0f, -1e30f, 0.5f,           // inverted
          FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX  // completely outside
      });
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 5, 5, 1}));
  test::FillValues<float>(&expected, {
                                         0.0f, 1.0f, 0.0f, 1.0f, 0.0f,  // row 0
                                         0.0f, 1.0f, 0.0f, 1.0f, 0.0f,  // row 1
                                         0.0f, 1.0f, 1.0f, 1.0f, 0.0f,  // row 2
                                         0.0f, 0.0f, 0.0f, 0.0f, 0.0f,  // row 3
                                         0.0f, 0.0f, 0.0f, 0.0f, 0.0f,  // row 4
                                     });
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, NaNCoordinateBoxIsSkipped) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  MakeDrawBoundingBoxesOp<float>();
  AddInputFromArray<float>(TensorShape({1, 4, 4, 1}),
                           std::vector<float>(16, 0.0f));
  // First five boxes each contain NaN and must be skipped; the final box is a
  // valid point box at (2, 2) confirming subsequent boxes still render.
  AddInputFromArray<float>(TensorShape({1, 6, 4}),
                           {
                               nan,  0.0f, 0.5f, 0.5f,  // y_min NaN
                               0.0f, nan,  0.5f, 0.5f,  // x_min NaN
                               0.0f, 0.0f, nan,  0.5f,  // y_max NaN
                               0.0f, 0.0f, 0.5f, nan,   // x_max NaN
                               nan,  nan,  nan,  nan,   // all NaN
                               0.7f, 0.7f, 0.7f, 0.7f,  // valid point (2, 2)
                           });
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 4, 4, 1}));
  test::FillValues<float>(&expected, {
                                         0.0f,
                                         0.0f,
                                         0.0f,
                                         0.0f,  // row 0
                                         0.0f,
                                         0.0f,
                                         0.0f,
                                         0.0f,  // row 1
                                         0.0f,
                                         0.0f,
                                         1.0f,
                                         0.0f,  // row 2
                                         0.0f,
                                         0.0f,
                                         0.0f,
                                         0.0f,  // row 3
                                     });
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, InfinityCoordinatesHandledWithoutWrap) {
  const float inf = std::numeric_limits<float>::infinity();
  MakeDrawBoundingBoxesOp<float>();
  AddInputFromArray<float>(TensorShape({1, 4, 4, 1}),
                           std::vector<float>(16, 0.0f));
  // Box 0 (+Inf y_min) and box 1 (+Inf x_min) are inverted/outside; box 2
  // (all +Inf) and box 3 (all -Inf) are outside; box 4 spans [-Inf, +Inf]
  // vertically with cols [1, 2], drawing vertical lines at cols 1 and 2 only.
  AddInputFromArray<float>(TensorShape({1, 5, 4}),
                           {
                               inf,  0.0f, 0.5f, 0.5f,  // y_min +Inf
                               0.0f, inf,  0.5f, 0.5f,  // x_min +Inf
                               inf,  inf,  inf,  inf,   // all +Inf
                               -inf, -inf, -inf, -inf,  // all -Inf
                               -inf, 0.4f, inf,  0.7f,  // cols 1 and 2
                           });
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 4, 4, 1}));
  test::FillValues<float>(&expected, {
                                         0.0f,
                                         1.0f,
                                         1.0f,
                                         0.0f,  // row 0
                                         0.0f,
                                         1.0f,
                                         1.0f,
                                         0.0f,  // row 1
                                         0.0f,
                                         1.0f,
                                         1.0f,
                                         0.0f,  // row 2
                                         0.0f,
                                         1.0f,
                                         1.0f,
                                         0.0f,  // row 3
                                     });
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, SinglePixelAxisInfinityWithoutWrap) {
  const float inf = std::numeric_limits<float>::infinity();
  // On a 1x4 image, height - 1 == 0; (+Inf) * 0 must not become NaN and wrap.
  MakeDrawBoundingBoxesOp<float>();
  AddInputFromArray<float>(TensorShape({1, 1, 4, 1}), {0.0f, 0.0f, 0.0f, 0.0f});
  // Box 0 (+Inf y_min) is inverted/outside; box 1 spans [-Inf, +Inf] along y
  // and [0, 1] along x, drawing left and right pixels at cols 0 and 3.
  AddInputFromArray<float>(TensorShape({1, 2, 4}), {
                                                       inf,
                                                       0.0f,
                                                       0.5f,
                                                       1.0f,
                                                       -inf,
                                                       0.0f,
                                                       inf,
                                                       1.0f,
                                                   });
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 1, 4, 1}));
  test::FillValues<float>(&expected, {1.0f, 0.0f, 0.0f, 1.0f});
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, EmptyHeightOverflowDoesNotWrap) {
  // On an empty-height image (height == 0), extreme coordinates must skip
  // cleanly with OK rather than overflowing (-1e30 * -1) and wrapping to
  // INT64_MIN.
  MakeDrawBoundingBoxesOp<float>();
  AddInputFromArray<float>(TensorShape({1, 0, 4, 1}), {});
  AddInputFromArray<float>(TensorShape({1, 1, 4}), {-1e30f, 0.0f, 0.0f, 1.0f});
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 0, 4, 1}));
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, ZeroHeightImageSkipsNormalAndInvertedBoxes) {
  const float inf = std::numeric_limits<float>::infinity();
  // On a zero-height image, normal, inverted, and infinite boxes (including
  // [1.0, 0.0, 0.0, 1.0], which previously tripped max_box_row_clamp >= 0)
  // must skip cleanly with OK.
  MakeDrawBoundingBoxesOp<float>();
  AddInputFromArray<float>(TensorShape({1, 0, 4, 3}), {});
  AddInputFromArray<float>(TensorShape({1, 4, 4}),
                           {
                               0.0f, 0.0f, 1.0f, 1.0f,     // normal
                               1.0f, 0.0f, 0.0f, 1.0f,     // inverted y
                               -inf, 0.0f, inf, 1.0f,      // infinite y
                               0.25f, 0.75f, 0.75f, 0.25f  // inverted x
                           });
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 0, 4, 3}));
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

TEST_F(DrawBoundingBoxOpTest, ZeroWidthImageSkipsNormalAndInvertedBoxes) {
  const float inf = std::numeric_limits<float>::infinity();
  // On a zero-width image, normal, inverted, and infinite boxes (including
  // [0.0, 1.0, 1.0, 0.0], which previously tripped max_box_col_clamp >= 0)
  // must skip cleanly with OK.
  MakeDrawBoundingBoxesOp<float>();
  AddInputFromArray<float>(TensorShape({1, 4, 0, 3}), {});
  AddInputFromArray<float>(TensorShape({1, 4, 4}),
                           {
                               0.0f, 0.0f, 1.0f, 1.0f,  // normal
                               0.0f, 1.0f, 1.0f, 0.0f,  // inverted x
                               0.0f, -inf, 1.0f, inf,   // infinite x
                               1.0f, 0.0f, 0.0f, 1.0f   // inverted y
                           });
  TF_ASSERT_OK(RunOpKernel());

  Tensor expected(allocator(), DT_FLOAT, TensorShape({1, 4, 0, 3}));
  test::ExpectTensorEqual<float>(expected, *GetOutput(0));
}

}  // namespace
}  // namespace tensorflow
