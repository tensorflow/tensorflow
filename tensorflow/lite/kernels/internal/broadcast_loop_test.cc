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

#include "tensorflow/lite/kernels/internal/reference/broadcast_loop.h"

#include <cstddef>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>
#include "tensorflow/lite/kernels/internal/runtime_shape.h"

namespace tflite {
namespace reference_ops {
namespace {

TEST(BroadcastLoopTest, SupportsMaxRank) {
  const RuntimeShape input1_shape({2, 1, 2, 1, 2, 1, 2, 1});
  const RuntimeShape input2_shape({1, 2, 1, 2, 1, 2, 1, 2});
  const RuntimeShape output_shape({2, 2, 2, 2, 2, 2, 2, 2});

  std::vector<int> input1(input1_shape.FlatSize());
  std::vector<int> input2(input2_shape.FlatSize());
  std::vector<int> output(output_shape.FlatSize());
  std::iota(input1.begin(), input1.end(), 0);
  std::iota(input2.begin(), input2.end(), 100);

  BroadcastBinaryOpSimple(input1_shape, input1.data(), input2_shape,
                          input2.data(), output_shape, output.data(),
                          [](int a, int b) { return a + b; });

  for (size_t output_index = 0; output_index < output.size(); ++output_index) {
    size_t remaining_index = output_index;
    size_t input1_index = 0;
    size_t input2_index = 0;
    size_t input1_stride = 1;
    size_t input2_stride = 1;
    for (int dim = output_shape.DimensionsCount() - 1; dim >= 0; --dim) {
      const size_t output_dim = static_cast<size_t>(output_shape.Dims(dim));
      const size_t coordinate = remaining_index % output_dim;
      remaining_index /= output_dim;
      if (input1_shape.Dims(dim) != 1) {
        input1_index += coordinate * input1_stride;
      }
      if (input2_shape.Dims(dim) != 1) {
        input2_index += coordinate * input2_stride;
      }
      input1_stride *= static_cast<size_t>(input1_shape.Dims(dim));
      input2_stride *= static_cast<size_t>(input2_shape.Dims(dim));
    }
    EXPECT_EQ(output[output_index], input1[input1_index] + input2[input2_index])
        << "output index " << output_index;
  }
}

TEST(BroadcastLoopTest, ScalarShapesApplyOpOnce) {
  const RuntimeShape scalar_shape;
  const int input1 = 3;
  const int input2 = 4;
  int output = 0;
  int calls = 0;

  BroadcastBinaryOpSimple(scalar_shape, &input1, scalar_shape, &input2,
                          scalar_shape, &output, [&calls](int a, int b) {
                            ++calls;
                            return a * 10 + b;
                          });

  EXPECT_EQ(calls, 1);
  EXPECT_EQ(output, 34);
}

TEST(BroadcastLoopTest, EmptyDimensionDoesNotCallOp) {
  const RuntimeShape input1_shape({2, 0, 3});
  const RuntimeShape input2_shape({1, 1, 3});
  const RuntimeShape output_shape({2, 0, 3});
  const std::vector<int> input2 = {1, 2, 3};
  int unused = 0;
  int calls = 0;

  BroadcastBinaryOpSimple(input1_shape, &unused, input2_shape, input2.data(),
                          output_shape, &unused, [&calls](int a, int b) {
                            ++calls;
                            return a + b;
                          });

  EXPECT_EQ(calls, 0);
}

TEST(BroadcastLoopTest, PlanIsScalarForRankZero) {
  const RuntimeShape scalar_shape;
  BroadcastLoopPlan plan;

  EXPECT_EQ(
      ComputeBroadcastLoopPlan(scalar_shape, scalar_shape, scalar_shape, &plan),
      BroadcastLoopKind::kScalar);
}

TEST(BroadcastLoopTest, PlanIsEmptyForEmptyDimension) {
  BroadcastLoopPlan plan;

  EXPECT_EQ(
      ComputeBroadcastLoopPlan(RuntimeShape({2, 0, 3}), RuntimeShape({1, 1, 3}),
                               RuntimeShape({2, 0, 3}), &plan),
      BroadcastLoopKind::kEmpty);
}

TEST(BroadcastLoopTest, PlanFusesAllDimensionsWithoutBroadcast) {
  const RuntimeShape shape({2, 3, 4});
  BroadcastLoopPlan plan;

  ASSERT_EQ(ComputeBroadcastLoopPlan(shape, shape, shape, &plan),
            BroadcastLoopKind::kLoop);

  ASSERT_EQ(plan.next_dim_idx, 0);
  EXPECT_EQ(plan.o_shape[0], 24);
  EXPECT_EQ(plan.a_strides[0], 1);
  EXPECT_EQ(plan.b_strides[0], 1);
  EXPECT_EQ(plan.o_strides[0], 1);
}

TEST(BroadcastLoopTest, PlanStartsNewLoopWhereBroadcastingStarts) {
  BroadcastLoopPlan plan;

  // The second input is broadcast along the two outer dimensions, which can
  // be fused with each other but not with the innermost one.
  ASSERT_EQ(
      ComputeBroadcastLoopPlan(RuntimeShape({2, 3, 4}), RuntimeShape({1, 1, 4}),
                               RuntimeShape({2, 3, 4}), &plan),
      BroadcastLoopKind::kLoop);

  ASSERT_EQ(plan.next_dim_idx, 1);
  EXPECT_EQ(plan.o_shape[0], 4);
  EXPECT_EQ(plan.a_strides[0], 1);
  EXPECT_EQ(plan.b_strides[0], 1);
  EXPECT_EQ(plan.o_strides[0], 1);
  EXPECT_EQ(plan.o_shape[1], 6);
  EXPECT_EQ(plan.a_strides[1], 4);
  EXPECT_EQ(plan.b_strides[1], 0);
  EXPECT_EQ(plan.o_strides[1], 4);
}

#if GTEST_HAS_DEATH_TEST
TEST(BroadcastLoopTest, RankGreaterThanMaxRankDies) {
  const RuntimeShape input1_shape({2, 1, 2, 1, 2, 1, 2, 1, 2});
  const RuntimeShape input2_shape({1, 2, 1, 2, 1, 2, 1, 2, 1});
  const RuntimeShape output_shape({2, 2, 2, 2, 2, 2, 2, 2, 2});

  std::vector<int> input1(input1_shape.FlatSize());
  std::vector<int> input2(input2_shape.FlatSize());
  std::vector<int> output(output_shape.FlatSize());

  EXPECT_DEATH(
      BroadcastBinaryOpSimple(input1_shape, input1.data(), input2_shape,
                              input2.data(), output_shape, output.data(),
                              [](int a, int b) { return a + b; }),
      "");
}
#endif  // GTEST_HAS_DEATH_TEST

}  // namespace
}  // namespace reference_ops
}  // namespace tflite
