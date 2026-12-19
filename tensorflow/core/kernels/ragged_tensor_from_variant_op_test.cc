/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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
#include <cstdint>
#include <utility>
#include <vector>

#include "absl/strings/match.h"
#include "tensorflow/core/framework/fake_input.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/shape_inference.h"
#include "tensorflow/core/framework/shape_inference_testutil.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/variant.h"
#include "tensorflow/core/framework/variant_encode_decode.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/kernels/ragged_tensor_variant.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace {

class RaggedTensorFromVariantKernelTest : public ::tensorflow::OpsTestBase {
 protected:
  // Builds the tensorflow test graph for the RaggedTensorFromVariant op, and
  // populates the variant input with the given values.
  template <typename VALUE_TYPE, typename SPLIT_TYPE>
  void BuildDecodeRaggedTensorGraph(
      const int input_ragged_rank, const int output_ragged_rank,
      const TensorShape& variant_shape,
      const std::vector<Variant>& variant_values) {
    const auto value_dtype = DataTypeToEnum<VALUE_TYPE>::v();
    const auto split_dtype = DataTypeToEnum<SPLIT_TYPE>::v();
    TF_ASSERT_OK(NodeDefBuilder("tested_op", "RaggedTensorFromVariant")
                     .Input(FakeInput(DT_VARIANT))
                     .Attr("input_ragged_rank", input_ragged_rank)
                     .Attr("output_ragged_rank", output_ragged_rank)
                     .Attr("Tvalues", value_dtype)
                     .Attr("Tsplits", split_dtype)
                     .Finalize(node_def()));
    TF_ASSERT_OK(InitOp());
    AddInputFromArray<Variant>(variant_shape, variant_values);
  }

  template <typename VALUE_TYPE, typename SPLIT_TYPE>
  RaggedTensorVariant CreateVariantFromRagged(
      const std::vector<std::vector<SPLIT_TYPE>>& ragged_splits,
      const TensorShape& ragged_values_shape,
      const std::vector<VALUE_TYPE>& ragged_values) {
    RaggedTensorVariant encoded;
    for (auto ragged_split : ragged_splits) {
      int splits_size = ragged_split.size();
      Tensor splits(DataTypeToEnum<SPLIT_TYPE>::v(),
                    TensorShape({splits_size}));
      test::FillValues<SPLIT_TYPE>(&splits, ragged_split);
      encoded.append_splits(splits);
    }
    Tensor values(DataTypeToEnum<VALUE_TYPE>::v(), ragged_values_shape);
    test::FillValues<VALUE_TYPE>(&values, ragged_values);
    encoded.set_values(values);
    return encoded;
  }
};

TEST_F(RaggedTensorFromVariantKernelTest, ScalarInput) {
  const std::vector<int64_t> split_1 = {0, 1, 2, 3, 4, 5};
  const std::vector<int64_t> split_2 = {0, 1, 2, 5, 6, 7};
  const std::vector<int> values = {0, 1, 1, 2, 2, 3, 4};

  auto encoded_variant = CreateVariantFromRagged<int, int64_t>(
      {split_1, split_2}, TensorShape({7}), values);
  Tensor expected_splits_1(DT_INT64, TensorShape({6}));
  Tensor expected_splits_2(DT_INT64, TensorShape({6}));
  Tensor expected_values(DT_INT32, TensorShape({7}));

  test::FillValues<int64_t>(&expected_splits_1, split_1);
  test::FillValues<int64_t>(&expected_splits_2, split_2);
  test::FillValues<int>(&expected_values, values);

  int input_ragged_rank = 2;
  int output_ragged_rank = 2;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({}),
      {encoded_variant});
  TF_ASSERT_OK(RunOpKernel());

  test::ExpectTensorEqual<int64_t>(*GetOutput(0), expected_splits_1);
  test::ExpectTensorEqual<int64_t>(*GetOutput(1), expected_splits_2);
  test::ExpectTensorEqual<int>(*GetOutput(2), expected_values);
}

TEST_F(RaggedTensorFromVariantKernelTest, OneInputElement) {
  const std::vector<int64_t> split_1 = {0, 1, 2, 3, 4, 5};
  const std::vector<int64_t> split_2 = {0, 1, 2, 5, 6, 7};
  const std::vector<int> values = {0, 1, 1, 2, 2, 3, 4};
  const std::vector<int64_t> batched_splits_1 = {0, 5};

  auto encoded_variant = CreateVariantFromRagged<int, int64_t>(
      {split_1, split_2}, TensorShape({7}), values);
  Tensor expected_splits_1(DT_INT64, TensorShape({2}));
  Tensor expected_splits_2(DT_INT64, TensorShape({6}));
  Tensor expected_splits_3(DT_INT64, TensorShape({6}));
  Tensor expected_values(DT_INT32, TensorShape({7}));

  test::FillValues<int64_t>(&expected_splits_1, batched_splits_1);
  test::FillValues<int64_t>(&expected_splits_2, split_1);
  test::FillValues<int64_t>(&expected_splits_3, split_2);
  test::FillValues<int>(&expected_values, values);

  int input_ragged_rank = 2;
  int output_ragged_rank = 3;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({1}),
      {encoded_variant});
  TF_ASSERT_OK(RunOpKernel());

  test::ExpectTensorEqual<int64_t>(*GetOutput(0), expected_splits_1);
  test::ExpectTensorEqual<int64_t>(*GetOutput(1), expected_splits_2);
  test::ExpectTensorEqual<int64_t>(*GetOutput(2), expected_splits_3);
  test::ExpectTensorEqual<int>(*GetOutput(3), expected_values);
}

TEST_F(RaggedTensorFromVariantKernelTest, TensorIn2DOut) {
  // component_1 = [x, x, x]
  // component_2 = []
  // component_3 = [x, x]
  // component_4 = []
  // batched_ragged =
  // [[component_1, component_2], [component_3, component_4]]
  // [
  //   [ [x, x, x], []  ],
  //   [ [x, x],    [x] ]
  // ]
  const std::vector<int> values_1 = {1, 2, 3};
  const std::vector<int> values_2 = {};
  const std::vector<int> values_3 = {4, 5};
  const std::vector<int> values_4 = {6};
  const std::vector<int64_t> batched_splits_1 = {0, 2, 4};
  const std::vector<int64_t> batched_splits_2 = {0, 3, 3, 5, 6};
  const std::vector<int> batched_values = {1, 2, 3, 4, 5, 6};

  auto component_variant_1 =
      CreateVariantFromRagged<int, int64_t>({}, TensorShape({3}), values_1);
  auto component_variant_2 =
      CreateVariantFromRagged<int, int64_t>({}, TensorShape({0}), values_2);
  auto component_variant_3 =
      CreateVariantFromRagged<int, int64_t>({}, TensorShape({2}), values_3);
  auto component_variant_4 =
      CreateVariantFromRagged<int, int64_t>({}, TensorShape({1}), values_4);

  Tensor expected_splits_1(DT_INT64, TensorShape({3}));
  Tensor expected_splits_2(DT_INT64, TensorShape({5}));
  Tensor expected_values(DT_INT32, TensorShape({6}));

  test::FillValues<int64_t>(&expected_splits_1, batched_splits_1);
  test::FillValues<int64_t>(&expected_splits_2, batched_splits_2);
  test::FillValues<int>(&expected_values, batched_values);

  int input_ragged_rank = 0;
  int output_ragged_rank = 2;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({2, 2}),
      {component_variant_1, component_variant_2, component_variant_3,
       component_variant_4});
  TF_ASSERT_OK(RunOpKernel());

  test::ExpectTensorEqual<int64_t>(*GetOutput(0), expected_splits_1);
  test::ExpectTensorEqual<int64_t>(*GetOutput(1), expected_splits_2);
  test::ExpectTensorEqual<int>(*GetOutput(2), expected_values);
}

TEST_F(RaggedTensorFromVariantKernelTest, NonEmpty1DIn3DOut) {
  // ragged_component_1 = [[x]]
  // ragged_component_2 = [[x], [x]]
  // ragged_component_3 = [[x, x]]
  // ragged_component_4 = [[x, x], [x]]
  // ragged_component_5 = [[x], [x, x]]
  // batched_ragged = [[rc1, rc2, rc3, rc4, rc5], [rc4, rc5, rc1, rc3, rc2]]
  const std::vector<int64_t> component_split_1_1 = {0, 1};
  const std::vector<int64_t> component_split_2_1 = {0, 1, 2};
  const std::vector<int64_t> component_split_3_1 = {0, 2};
  const std::vector<int64_t> component_split_4_1 = {0, 2, 3};
  const std::vector<int64_t> component_split_5_1 = {0, 1, 3};
  const std::vector<int> component_values_1 = {0};
  const std::vector<int> component_values_2 = {0, 1};
  const std::vector<int> component_values_3 = {0, 1};
  const std::vector<int> component_values_4 = {0, 1, 2};
  const std::vector<int> component_values_5 = {0, 1, 2};

  const std::vector<int64_t> batched_splits_1 = {0, 5, 10};
  const std::vector<int64_t> batched_splits_2 = {0,  1,  3,  4,  6, 8,
                                                 10, 12, 13, 14, 16};
  const std::vector<int64_t> batched_splits_3 = {
      0, 1, 2, 3, 5, 7, 8, 9, 11, 13, 14, 15, 17, 18, 20, 21, 22};
  const std::vector<int> batched_values = {0, 0, 1, 0, 1, 0, 1, 2, 0, 1, 2,
                                           0, 1, 2, 0, 1, 2, 0, 0, 1, 0, 1};

  Tensor expected_splits_1(DT_INT64, TensorShape({3}));
  Tensor expected_splits_2(DT_INT64, TensorShape({11}));
  Tensor expected_splits_3(DT_INT64, TensorShape({17}));
  Tensor expected_values(DT_INT32, TensorShape({22}));

  test::FillValues<int64_t>(&expected_splits_1, batched_splits_1);
  test::FillValues<int64_t>(&expected_splits_2, batched_splits_2);
  test::FillValues<int64_t>(&expected_splits_3, batched_splits_3);
  test::FillValues<int>(&expected_values, batched_values);

  auto variant_component_1 = CreateVariantFromRagged<int, int64_t>(
      {component_split_1_1}, TensorShape({1}), component_values_1);
  auto variant_component_2 = CreateVariantFromRagged<int, int64_t>(
      {component_split_2_1}, TensorShape({2}), component_values_2);
  auto variant_component_3 = CreateVariantFromRagged<int, int64_t>(
      {component_split_3_1}, TensorShape({2}), component_values_3);
  auto variant_component_4 = CreateVariantFromRagged<int, int64_t>(
      {component_split_4_1}, TensorShape({3}), component_values_4);
  auto variant_component_5 = CreateVariantFromRagged<int, int64_t>(
      {component_split_5_1}, TensorShape({3}), component_values_5);
  int input_ragged_rank = 1;
  int output_ragged_rank = 3;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({2, 5}),
      {variant_component_1, variant_component_2, variant_component_3,
       variant_component_4, variant_component_5, variant_component_4,
       variant_component_5, variant_component_1, variant_component_3,
       variant_component_2});
  TF_ASSERT_OK(RunOpKernel());

  test::ExpectTensorEqual<int64_t>(*GetOutput(0), expected_splits_1);
  test::ExpectTensorEqual<int64_t>(*GetOutput(1), expected_splits_2);
  test::ExpectTensorEqual<int64_t>(*GetOutput(2), expected_splits_3);
  test::ExpectTensorEqual<int>(*GetOutput(3), expected_values);
}

TEST_F(RaggedTensorFromVariantKernelTest,
       NonEmpty2DIn4DOutInferredInputRaggedRank) {
  // ragged_component_1 =
  // [
  //   [ [x]            ],
  //   [ [x],    [x]    ],
  //   [ [x, x]         ],
  //   [ [x, x], [x]    ],
  //   [ [x],    [x, x] ]
  // ]
  // ragged_component_2 =
  // [
  //   [ [x, x], [x]    ],
  //   [ [x],    [x, x] ],
  //   [ [x]            ],
  //   [ [x, x]         ],
  //   [ [x],    [x]    ]
  // ]
  // batched_ragged = [[rc1, rc2], [rc2, rc1]]
  const std::vector<int64_t> component_split_1_1 = {0, 1, 3, 4, 6, 8};
  const std::vector<int64_t> component_split_1_2 = {0, 1, 2, 3, 5, 7, 8, 9, 11};
  const std::vector<int64_t> component_split_2_1 = {0, 2, 4, 5, 6, 8};
  const std::vector<int64_t> component_split_2_2 = {0, 2, 3,  4, 6,
                                                    7, 9, 10, 11};
  const std::vector<int> component_values_1 = {0, 0, 1, 0, 1, 0, 1, 2, 0, 1, 2};
  const std::vector<int> component_values_2 = {0, 1, 2, 0, 1, 2, 0, 0, 1, 0, 1};
  const std::vector<int64_t> batched_splits_1 = {0, 2, 4};
  const std::vector<int64_t> batched_splits_2 = {0, 5, 10, 15, 20};
  const std::vector<int64_t> batched_splits_3 = {0,  1,  3,  4,  6,  8,  10,
                                                 12, 13, 14, 16, 18, 20, 21,
                                                 22, 24, 25, 27, 28, 30, 32};
  const std::vector<int64_t> batched_splits_4 = {
      0,  1,  2,  3,  5,  7,  8,  9,  11, 13, 14, 15, 17, 18, 20, 21, 22,
      24, 25, 26, 28, 29, 31, 32, 33, 34, 35, 36, 38, 40, 41, 42, 44};
  const std::vector<int> batched_values = {
      0, 0, 1, 0, 1, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 1, 0, 1,
      0, 1, 2, 0, 1, 2, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 2, 0, 1, 2};

  Tensor expected_splits_1(DT_INT64, TensorShape({3}));
  Tensor expected_splits_2(DT_INT64, TensorShape({5}));
  Tensor expected_splits_3(DT_INT64, TensorShape({21}));
  Tensor expected_splits_4(DT_INT64, TensorShape({33}));
  Tensor expected_values(DT_INT32, TensorShape({44}));
  test::FillValues<int64_t>(&expected_splits_1, batched_splits_1);
  test::FillValues<int64_t>(&expected_splits_2, batched_splits_2);
  test::FillValues<int64_t>(&expected_splits_3, batched_splits_3);
  test::FillValues<int64_t>(&expected_splits_4, batched_splits_4);
  test::FillValues<int>(&expected_values, batched_values);

  auto variant_component_1 = CreateVariantFromRagged<int, int64_t>(
      {component_split_1_1, component_split_1_2}, TensorShape({11}),
      component_values_1);
  auto variant_component_2 = CreateVariantFromRagged<int, int64_t>(
      {component_split_2_1, component_split_2_2}, TensorShape({11}),
      component_values_2);
  int input_ragged_rank = -1;
  int output_ragged_rank = 4;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({2, 2}),
      {variant_component_1, variant_component_2, variant_component_2,
       variant_component_1});
  TF_ASSERT_OK(RunOpKernel());

  test::ExpectTensorEqual<int64_t>(*GetOutput(0), expected_splits_1);
  test::ExpectTensorEqual<int64_t>(*GetOutput(1), expected_splits_2);
  test::ExpectTensorEqual<int64_t>(*GetOutput(2), expected_splits_3);
  test::ExpectTensorEqual<int64_t>(*GetOutput(3), expected_splits_4);
  test::ExpectTensorEqual<int>(*GetOutput(4), expected_values);
}

TEST_F(RaggedTensorFromVariantKernelTest, EmptyRow1DIn2DOut) {
  // ragged_component_1 = [[x, x, x], []]
  // ragged_component_2 = []
  // batched_ragged = [rc1, rc2] = [[[x, x, x], []], []]
  const std::vector<int64_t> component_split_1_1 = {0, 3, 3};
  const std::vector<int> component_values_1 = {1, 2, 3};
  const std::vector<int64_t> component_split_2_1 = {0};
  const std::vector<int64_t> batched_splits_1 = {0, 2, 2};
  const std::vector<int64_t> batched_splits_2 = {0, 3, 3};
  const std::vector<int> batched_values = {1, 2, 3};

  Tensor expected_splits_1(DT_INT64, TensorShape({3}));
  Tensor expected_splits_2(DT_INT64, TensorShape({3}));
  Tensor expected_values(DT_INT32, TensorShape({3}));
  test::FillValues<int64_t>(&expected_splits_1, batched_splits_1);
  test::FillValues<int64_t>(&expected_splits_2, batched_splits_2);
  test::FillValues<int>(&expected_values, batched_values);

  auto variant_component_1 = CreateVariantFromRagged<int, int64_t>(
      {component_split_1_1}, TensorShape({3}), component_values_1);
  auto variant_component_2 = CreateVariantFromRagged<int, int64_t>(
      {component_split_2_1}, TensorShape({0}), {});  // Empty row.
  int input_ragged_rank = 1;
  int output_ragged_rank = 2;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({2}),
      {variant_component_1, variant_component_2});
  TF_ASSERT_OK(RunOpKernel());

  test::ExpectTensorEqual<int64_t>(*GetOutput(0), expected_splits_1);
  test::ExpectTensorEqual<int64_t>(*GetOutput(1), expected_splits_2);
  test::ExpectTensorEqual<int>(*GetOutput(2), expected_values);
}

TEST_F(RaggedTensorFromVariantKernelTest, NDValues1DIn2DOut) {
  // ragged_component_1 = [[x]]
  // ragged_component_1 = [[x], [x]]
  // batched_ragged = [rc1, rc2] = [[[x]], [[x], [x]]]
  const std::vector<int64_t> component_split_1_1 = {0, 1};
  const std::vector<int> component_values_1 = {1, 2};
  const std::vector<int64_t> component_split_2_1 = {0, 1, 2};
  const std::vector<int> component_values_2 = {1, 2, 3, 4};
  const std::vector<int64_t> batched_splits_1 = {0, 1, 3};
  const std::vector<int64_t> batched_splits_2 = {0, 1, 2, 3};
  const std::vector<int> batched_values = {1, 2, 1, 2, 3, 4};

  Tensor expected_splits_1(DT_INT64, TensorShape({3}));
  Tensor expected_splits_2(DT_INT64, TensorShape({4}));
  Tensor expected_values(DT_INT32, TensorShape({3, 2}));
  test::FillValues<int64_t>(&expected_splits_1, batched_splits_1);
  test::FillValues<int64_t>(&expected_splits_2, batched_splits_2);
  test::FillValues<int>(&expected_values, batched_values);

  auto variant_component_1 = CreateVariantFromRagged<int, int64_t>(
      {component_split_1_1}, TensorShape({1, 2}), component_values_1);
  auto variant_component_2 = CreateVariantFromRagged<int, int64_t>(
      {component_split_2_1}, TensorShape({2, 2}), component_values_2);
  int input_ragged_rank = 1;
  int output_ragged_rank = 2;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({2}),
      {variant_component_1, variant_component_2});

  TF_ASSERT_OK(RunOpKernel());
  test::ExpectTensorEqual<int64_t>(*GetOutput(0), expected_splits_1);
  test::ExpectTensorEqual<int64_t>(*GetOutput(1), expected_splits_2);
  test::ExpectTensorEqual<int>(*GetOutput(2), expected_values);
}

TEST_F(RaggedTensorFromVariantKernelTest, NonEmpty1DIn3DOutInt32Splits) {
  // ragged_component_1 = [[x]]
  // ragged_component_2 = [[x], [x]]
  // ragged_component_3 = [[x, x]]
  // ragged_component_4 = [[x, x], [x]]
  // ragged_component_5 = [[x], [x, x]]
  // batched_ragged = [[rc1, rc2, rc3, rc4, rc5], [rc4, rc5, rc1, rc3, rc2]]
  const std::vector<int> component_split_1_1 = {0, 1};
  const std::vector<int> component_split_2_1 = {0, 1, 2};
  const std::vector<int> component_split_3_1 = {0, 2};
  const std::vector<int> component_split_4_1 = {0, 2, 3};
  const std::vector<int> component_split_5_1 = {0, 1, 3};
  const std::vector<int> component_values_1 = {0};
  const std::vector<int> component_values_2 = {0, 1};
  const std::vector<int> component_values_3 = {0, 1};
  const std::vector<int> component_values_4 = {0, 1, 2};
  const std::vector<int> component_values_5 = {0, 1, 2};

  const std::vector<int> batched_splits_1 = {0, 5, 10};
  const std::vector<int> batched_splits_2 = {0,  1,  3,  4,  6, 8,
                                             10, 12, 13, 14, 16};
  const std::vector<int> batched_splits_3 = {0,  1,  2,  3,  5,  7,  8,  9, 11,
                                             13, 14, 15, 17, 18, 20, 21, 22};
  const std::vector<int> batched_values = {0, 0, 1, 0, 1, 0, 1, 2, 0, 1, 2,
                                           0, 1, 2, 0, 1, 2, 0, 0, 1, 0, 1};

  Tensor expected_splits_1(DT_INT32, TensorShape({3}));
  Tensor expected_splits_2(DT_INT32, TensorShape({11}));
  Tensor expected_splits_3(DT_INT32, TensorShape({17}));
  Tensor expected_values(DT_INT32, TensorShape({22}));

  test::FillValues<int>(&expected_splits_1, batched_splits_1);
  test::FillValues<int>(&expected_splits_2, batched_splits_2);
  test::FillValues<int>(&expected_splits_3, batched_splits_3);
  test::FillValues<int>(&expected_values, batched_values);

  auto variant_component_1 = CreateVariantFromRagged<int, int>(
      {component_split_1_1}, TensorShape({1}), component_values_1);
  auto variant_component_2 = CreateVariantFromRagged<int, int>(
      {component_split_2_1}, TensorShape({2}), component_values_2);
  auto variant_component_3 = CreateVariantFromRagged<int, int>(
      {component_split_3_1}, TensorShape({2}), component_values_3);
  auto variant_component_4 = CreateVariantFromRagged<int, int>(
      {component_split_4_1}, TensorShape({3}), component_values_4);
  auto variant_component_5 = CreateVariantFromRagged<int, int>(
      {component_split_5_1}, TensorShape({3}), component_values_5);
  int input_ragged_rank = 1;
  int output_ragged_rank = 3;
  BuildDecodeRaggedTensorGraph<int, int>(
      input_ragged_rank, output_ragged_rank, TensorShape({2, 5}),
      {variant_component_1, variant_component_2, variant_component_3,
       variant_component_4, variant_component_5, variant_component_4,
       variant_component_5, variant_component_1, variant_component_3,
       variant_component_2});
  TF_ASSERT_OK(RunOpKernel());

  test::ExpectTensorEqual<int>(*GetOutput(0), expected_splits_1);
  test::ExpectTensorEqual<int>(*GetOutput(1), expected_splits_2);
  test::ExpectTensorEqual<int>(*GetOutput(2), expected_splits_3);
  test::ExpectTensorEqual<int>(*GetOutput(3), expected_values);
}

// Tests for invalid inputs.
TEST_F(RaggedTensorFromVariantKernelTest, InvalidInferredInputRaggedRank) {
  auto component_variant_1 =
      CreateVariantFromRagged<int, int64_t>({}, TensorShape({3}), {1, 2, 3});
  auto component_variant_2 =
      CreateVariantFromRagged<int, int64_t>({}, TensorShape({0}), {});
  auto component_variant_3 =
      CreateVariantFromRagged<int, int64_t>({}, TensorShape({2}), {1, 2});
  auto component_variant_4 =
      CreateVariantFromRagged<int, int64_t>({}, TensorShape({1}), {1});

  int input_ragged_rank = -1;
  int output_ragged_rank = 2;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({1, 1, 1, 4}),
      {component_variant_1, component_variant_2, component_variant_3,
       component_variant_4});
  EXPECT_TRUE(
      absl::StartsWith(RunOpKernel().message(),
                       "Inferred input_ragged_rank (output_ragged_rank - "
                       "encoded_variant.dims()) must be >= 0"));
}

TEST_F(RaggedTensorFromVariantKernelTest, InputDimsAndRaggedRankAttrsMismatch) {
  const std::vector<int64_t> component_split_1_1 = {0, 1};
  const std::vector<int64_t> component_split_2_1 = {0, 1, 2};
  const std::vector<int> component_values_1 = {0};
  const std::vector<int> component_values_2 = {0, 1};

  auto variant_component_1 = CreateVariantFromRagged<int, int64_t>(
      {component_split_1_1}, TensorShape({1}), component_values_1);
  auto variant_component_2 = CreateVariantFromRagged<int, int64_t>(
      {component_split_2_1}, TensorShape({2}), component_values_2);

  int input_ragged_rank = 1;
  int output_ragged_rank = 4;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({2}),
      {variant_component_1, variant_component_2});
  EXPECT_TRUE(absl::StartsWith(RunOpKernel().message(),
                               "output_ragged_rank must be equal to "
                               "input_ragged_rank + encoded_ragged.dims()"));
}

TEST_F(RaggedTensorFromVariantKernelTest, InputDoesNotHoldRaggedTensorVariant) {
  int input_ragged_rank = 1;
  int output_ragged_rank = 2;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({2}), {1, 2});
  EXPECT_TRUE(absl::StartsWith(
      RunOpKernel().message(),
      "Input Variant element at index 0 doesn't hold a RaggedTensorVariant"));
}

TEST_F(RaggedTensorFromVariantKernelTest,
       InputScalarElementDoesNotMatchInputRaggedRank) {
  const std::vector<int64_t> component_split_1_1 = {0, 1};
  const std::vector<int> component_values_1 = {1, 2};
  auto variant_component_1 = CreateVariantFromRagged<int, int64_t>(
      {component_split_1_1}, TensorShape({1, 2}), component_values_1);

  int input_ragged_rank = 2;
  int output_ragged_rank = 3;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({1}),
      {variant_component_1});
  EXPECT_TRUE(
      absl::StartsWith(RunOpKernel().message(),
                       "Encoded input RaggedTensorVariant has ragged_rank=1.  "
                       "Expected ragged_rank=2."));
}

TEST_F(RaggedTensorFromVariantKernelTest, RaggedSplitTypeMismatch) {
  const std::vector<int64_t> component_split_1_1 = {0, 1};
  const std::vector<int> component_values_1 = {0};

  auto variant_component_1 = CreateVariantFromRagged<int, int64_t>(
      {component_split_1_1}, TensorShape({1}), component_values_1);

  int input_ragged_rank = 1;
  int output_ragged_rank = 2;
  BuildDecodeRaggedTensorGraph<int, int>(input_ragged_rank, output_ragged_rank,
                                         TensorShape({1}),
                                         {variant_component_1});
  EXPECT_TRUE(absl::StartsWith(
      RunOpKernel().message(),
      "Expected row_splits Tensor dtype: int32, found: int64"));
}

TEST_F(RaggedTensorFromVariantKernelTest, RaggedSplitRankNotOne) {
  RaggedTensorVariant encoded(Tensor(DT_INT32, {2}),
                              {Tensor(DT_INT64, {2, 1})});
  test::FillValues<int64_t>(encoded.mutable_splits(0), {1, 2});
  test::FillValues<int>(encoded.mutable_values(), {1, 2});

  int input_ragged_rank = 1;
  int output_ragged_rank = 2;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({1}), {encoded});
  EXPECT_TRUE(absl::StartsWith(RunOpKernel().message(),
                               "Ragged splits must have rank 1"));
}

TEST_F(RaggedTensorFromVariantKernelTest, RaggedSplitEmpty) {
  const std::vector<int64_t> component_split_1_1 = {};
  const std::vector<int> component_values_1 = {0};

  auto variant_component_1 = CreateVariantFromRagged<int, int64_t>(
      {component_split_1_1}, TensorShape({1}), component_values_1);

  int input_ragged_rank = 1;
  int output_ragged_rank = 2;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({1}),
      {variant_component_1});
  EXPECT_TRUE(absl::StartsWith(RunOpKernel().message(),
                               "Ragged splits must have at least one element"));
}

TEST_F(RaggedTensorFromVariantKernelTest, RaggedValuesTypeMismatch) {
  const std::vector<int64_t> component_split_1_1 = {0, 1};
  const std::vector<int> component_values_1 = {0};
  auto variant_component_1 = CreateVariantFromRagged<int, int64_t>(
      {component_split_1_1}, TensorShape({1}), component_values_1);
  int input_ragged_rank = 1;
  int output_ragged_rank = 2;
  BuildDecodeRaggedTensorGraph<tstring, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({1}),
      {variant_component_1});
  EXPECT_TRUE(
      absl::StartsWith(RunOpKernel().message(),
                       "Expected values Tensor dtype: string, found: int32"));
}

TEST_F(RaggedTensorFromVariantKernelTest, RaggedValuesRankNotGreaterThanOne) {
  auto variant_component_1 =
      CreateVariantFromRagged<int, int64_t>({{0, 1}}, TensorShape({}), {1});
  int input_ragged_rank = 1;
  int output_ragged_rank = 2;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({1}),
      {variant_component_1});
  EXPECT_TRUE(absl::StartsWith(RunOpKernel().message(),
                               "Ragged values must have rank >= 1"));
}

TEST_F(RaggedTensorFromVariantKernelTest, RaggedValuesRankMismatch) {
  const std::vector<int64_t> component_split_1_1 = {0, 1};
  const std::vector<int64_t> component_split_2_1 = {0, 1, 2};
  const std::vector<int> component_values_1 = {0};
  const std::vector<int> component_values_2 = {0, 1, 2, 3};

  auto variant_component_1 = CreateVariantFromRagged<int, int64_t>(
      {component_split_1_1}, TensorShape({1}), component_values_1);
  auto variant_component_2 = CreateVariantFromRagged<int, int64_t>(
      {component_split_2_1}, TensorShape({2, 2}), component_values_2);
  int input_ragged_rank = 1;
  int output_ragged_rank = 2;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({2}),
      {variant_component_1, variant_component_2});
  EXPECT_TRUE(absl::StartsWith(RunOpKernel().message(),
                               "Rank of values must match for all components"));
}

TEST_F(RaggedTensorFromVariantKernelTest, OutputRaggedRank0) {
  auto variant_component_1 =
      CreateVariantFromRagged<int, int64_t>({}, TensorShape({4}), {0, 1, 2, 3});
  auto variant_component_2 =
      CreateVariantFromRagged<int, int64_t>({}, TensorShape({4}), {4, 5, 6, 7});
  int input_ragged_rank = -1;
  int output_ragged_rank = 0;

  Tensor expected_values(DT_INT32, TensorShape({2, 4}));
  test::FillValues<int>(&expected_values, {0, 1, 2, 3, 4, 5, 6, 7});

  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({2}),
      {variant_component_1, variant_component_2});
  TF_ASSERT_OK(RunOpKernel());
  test::ExpectTensorEqual<int>(*GetOutput(0), expected_values);
}

TEST_F(RaggedTensorFromVariantKernelTest, OutputRaggedRank0Empty) {
  int input_ragged_rank = -1;
  int output_ragged_rank = 0;

  Tensor expected_values(DT_INT32, TensorShape({0}));
  test::FillValues<int>(&expected_values, {});

  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({0}), {});
  TF_ASSERT_OK(RunOpKernel());
  test::ExpectTensorEqual<int>(*GetOutput(0), expected_values);
}

TEST_F(RaggedTensorFromVariantKernelTest, ShapeFnTest) {
  ShapeInferenceTestOp op("RaggedTensorFromVariant");

  // Tests with input_ragged_rank == 0.
  (*op.node_def.mutable_attr())["input_ragged_rank"].set_i(0);
  (*op.node_def.mutable_attr())["output_ragged_rank"].set_i(1);
  INFER_OK(op, "?", "[?];?");
  INFER_OK(op, "[?]", "[?];?");
  INFER_ERROR("Shape must be rank 1 but is rank 2", op, "[?,?]");

  // Tests with input_ragged_rank == 1.
  (*op.node_def.mutable_attr())["input_ragged_rank"].set_i(1);

  (*op.node_def.mutable_attr())["output_ragged_rank"].set_i(1);
  INFER_OK(op, "?", "[?];?");
  INFER_ERROR("Shape must be rank 0 but is rank 1", op, "[?]");
  INFER_ERROR("Shape must be rank 0 but is rank 2", op, "[?,?]");

  (*op.node_def.mutable_attr())["output_ragged_rank"].set_i(2);
  INFER_OK(op, "?", "[?];[?];?");
  INFER_OK(op, "[?]", "[?];[?];?");
  INFER_ERROR("Shape must be rank 1 but is rank 2", op, "[?,?]");

  (*op.node_def.mutable_attr())["output_ragged_rank"].set_i(3);
  INFER_OK(op, "?", "[?];[?];[?];?");
  INFER_ERROR("Shape must be rank 2 but is rank 1", op, "[?]");
  INFER_OK(op, "[?,?]", "[?];[?];[?];?");
  INFER_ERROR("Shape must be rank 2 but is rank 3", op, "[?,?,?]");

  // Tests with input_ragged_rank == 3.
  (*op.node_def.mutable_attr())["input_ragged_rank"].set_i(3);

  (*op.node_def.mutable_attr())["output_ragged_rank"].set_i(3);
  INFER_OK(op, "?", "[?];[?];[?];?");
  INFER_ERROR("Shape must be rank 0 but is rank 1", op, "[?]");

  (*op.node_def.mutable_attr())["output_ragged_rank"].set_i(4);
  INFER_OK(op, "?", "[?];[?];[?];[?];?");
  INFER_OK(op, "[?]", "[?];[?];[?];[?];?");
  INFER_ERROR("Shape must be rank 1 but is rank 2", op, "[?,?]");

  (*op.node_def.mutable_attr())["output_ragged_rank"].set_i(5);
  INFER_OK(op, "?", "[?];[?];[?];[?];[?];?");
  INFER_ERROR("Shape must be rank 2 but is rank 1", op, "[?]");
  INFER_OK(op, "[?,?]", "[?];[?];[?];[?];[?];?");

  (*op.node_def.mutable_attr())["output_ragged_rank"].set_i(6);
  INFER_OK(op, "?", "[?];[?];[?];[?];[?];[?];?");
  INFER_ERROR("Shape must be rank 3 but is rank 1", op, "[?]");
  INFER_ERROR("Shape must be rank 3 but is rank 2", op, "[?,?]");
  INFER_OK(op, "[?,?,?]", "[?];[?];[?];[?];[?];[?];?");
}

TEST_F(RaggedTensorFromVariantKernelTest, 2DValuesTensorIn1DOut) {
  // [
  //   [
  //     [[x, x], [x, x]],
  //     [[x, x], [x, x]]
  //   ],
  //   [[[x, x], [x, x]]],
  //   [],
  //   [
  //     [[x, x], [x, x]],
  //     [[x, x], [x, x]]
  //   ]
  // ]
  const std::vector<int64_t> batched_splits_1 = {0, 2, 3, 3, 5};
  const std::vector<int> batched_values = {1, 1, 1, 1, 2, 2, 2, 2, 3, 3,
                                           3, 3, 4, 4, 4, 4, 5, 5, 5, 5};

  auto variant_component_1 = CreateVariantFromRagged<int, int64_t>(
      {}, TensorShape({2, 2, 2}), {1, 1, 1, 1, 2, 2, 2, 2});
  auto variant_component_2 = CreateVariantFromRagged<int, int64_t>(
      {}, TensorShape({1, 2, 2}), {3, 3, 3, 3});
  auto variant_component_3 =
      CreateVariantFromRagged<int, int64_t>({}, TensorShape({0, 2, 2}), {});
  auto variant_component_4 = CreateVariantFromRagged<int, int64_t>(
      {}, TensorShape({2, 2, 2}), {4, 4, 4, 4, 5, 5, 5, 5});

  Tensor expected_splits_1(DT_INT64, TensorShape({5}));
  Tensor expected_values(DT_INT32, TensorShape({5, 2, 2}));
  test::FillValues<int64_t>(&expected_splits_1, batched_splits_1);
  test::FillValues<int>(&expected_values, batched_values);

  int input_ragged_rank = 0;
  int output_ragged_rank = 1;
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      input_ragged_rank, output_ragged_rank, TensorShape({4}),
      {variant_component_1, variant_component_2, variant_component_3,
       variant_component_4});
  TF_ASSERT_OK(RunOpKernel());

  test::ExpectTensorEqual<int64_t>(*GetOutput(0), expected_splits_1);
  test::ExpectTensorEqual<int>(*GetOutput(1), expected_values);
}

TEST_F(RaggedTensorFromVariantKernelTest,
       ShallowSharedVariantBatchBelowLimitControl) {
  Tensor shared_values(DT_UINT8, TensorShape({1024}));
  shared_values.flat<uint8_t>().setConstant(0x5a);
  RaggedTensorVariant component(shared_values, {});
  std::vector<Variant> batch(64, Variant(component));
  EXPECT_EQ(
      batch.front().get<RaggedTensorVariant>()->values().tensor_data().data(),
      batch.back().get<RaggedTensorVariant>()->values().tensor_data().data());

  BuildDecodeRaggedTensorGraph<uint8_t, int64_t>(
      /*input_ragged_rank=*/0, /*output_ragged_rank=*/1, TensorShape({64}),
      batch);
  TF_ASSERT_OK(RunOpKernel());
  EXPECT_EQ(GetOutput(0)->shape(), TensorShape({65}));
  EXPECT_EQ(GetOutput(1)->shape(), TensorShape({64 * 1024}));
}

TEST_F(RaggedTensorFromVariantKernelTest, StackedValuesSizeOverflowRejected) {
  // 4096 shallow-shared copies of a [1048577] uint8 tensor have cumulative
  // values_size = 4096 * 1048577 = 2^32 + 4096, which exceeds INT32_MAX.
  Tensor shared_values(DT_UINT8, TensorShape({1048577}));
  shared_values.flat<uint8_t>().setConstant(0x41);
  RaggedTensorVariant component(shared_values, {});
  std::vector<Variant> batch(4096, Variant(component));

  BuildDecodeRaggedTensorGraph<uint8_t, int64_t>(
      /*input_ragged_rank=*/0, /*output_ragged_rank=*/1, TensorShape({4096}),
      batch);
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), error::INVALID_ARGUMENT) << status;
  EXPECT_TRUE(absl::StrContains(
      status.message(), "Stacked ragged values size exceeds supported range"))
      << status;
}

TEST_F(RaggedTensorFromVariantKernelTest, StackedSplitsSizeOverflowRejected) {
  // 4096 shallow-shared copies of a rank-1 ragged component with 1048578
  // splits have cumulative split_size = 1 + 4096 * 1048577 = 2^32 + 4097,
  // which exceeds INT32_MAX.
  Tensor shared_splits(DT_INT64, TensorShape({1048578}));
  auto splits_flat = shared_splits.flat<int64_t>();
  splits_flat.setZero();
  splits_flat(1048577) = 1;
  Tensor shared_values(DT_UINT8, TensorShape({1}));
  shared_values.flat<uint8_t>()(0) = 7;

  RaggedTensorVariant component(shared_values, {shared_splits});
  std::vector<Variant> batch(4096, Variant(component));

  BuildDecodeRaggedTensorGraph<uint8_t, int64_t>(
      /*input_ragged_rank=*/1, /*output_ragged_rank=*/2, TensorShape({4096}),
      batch);
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), error::INVALID_ARGUMENT) << status;
  EXPECT_TRUE(absl::StrContains(
      status.message(), "Stacked ragged split size exceeds supported range"))
      << status;
}

TEST_F(RaggedTensorFromVariantKernelTest,
       OuterBatchSplitStepOverflowInt32Rejected) {
  // A 3D zero-element encoded_variant with shape [65536, 65536, 0] and
  // Tsplits=int32 has outer batch split step j * split_diff = 32768 * 65536 =
  // 2147483648 at j = 32768, which exceeds INT32_MAX.
  BuildDecodeRaggedTensorGraph<int, int32_t>(
      /*input_ragged_rank=*/0, /*output_ragged_rank=*/3,
      TensorShape({65536, 65536, 0}), {});
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), error::INVALID_ARGUMENT) << status;
  EXPECT_TRUE(absl::StrContains(status.message(),
                                "Ragged split value exceeds supported range"))
      << status;
}

TEST_F(RaggedTensorFromVariantKernelTest,
       OuterSplitValueOverflowInt32Rejected) {
  // 2048 shallow-shared copies of a [1048577] uint8 component with
  // Tsplits=int32 have outer split sum 2048 * 1048577 = 2147485696, which
  // exceeds INT32_MAX.
  Tensor shared_values(DT_UINT8, TensorShape({1048577}));
  shared_values.flat<uint8_t>().setZero();
  RaggedTensorVariant component(shared_values, {});
  std::vector<Variant> batch(2048, Variant(component));

  BuildDecodeRaggedTensorGraph<uint8_t, int32_t>(
      /*input_ragged_rank=*/0, /*output_ragged_rank=*/1, TensorShape({2048}),
      batch);
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), error::INVALID_ARGUMENT) << status;
  EXPECT_TRUE(absl::StrContains(status.message(),
                                "Ragged split value exceeds supported range"))
      << status;
}

TEST_F(RaggedTensorFromVariantKernelTest,
       InnerComponentSplitOffsetOverflowInt32Rejected) {
  // 2048 shallow-shared copies of a rank-1 ragged component with int32 splits
  // [0, 1048577] have cumulative inner split offset 2048 * 1048577 =
  // 2147485696, which exceeds INT32_MAX.
  Tensor shared_splits(DT_INT32, TensorShape({2}));
  shared_splits.vec<int32_t>()(0) = 0;
  shared_splits.vec<int32_t>()(1) = 1048577;
  Tensor shared_values(DT_UINT8, TensorShape({1}));
  shared_values.flat<uint8_t>()(0) = 1;
  RaggedTensorVariant component(shared_values, {shared_splits});
  std::vector<Variant> batch(2048, Variant(component));

  BuildDecodeRaggedTensorGraph<uint8_t, int32_t>(
      /*input_ragged_rank=*/1, /*output_ragged_rank=*/2, TensorShape({2048}),
      batch);
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), error::INVALID_ARGUMENT) << status;
  EXPECT_TRUE(absl::StrContains(status.message(),
                                "Ragged split value exceeds supported range"))
      << status;
}

TEST_F(RaggedTensorFromVariantKernelTest,
       InnerComponentSplitOffsetUnderflowInt32Rejected) {
  Tensor neg_splits(DT_INT32, TensorShape({2}));
  neg_splits.vec<int32_t>()(0) = 0;
  neg_splits.vec<int32_t>()(1) = -1073741825;
  Tensor shared_values(DT_UINT8, TensorShape({1}));
  shared_values.flat<uint8_t>()(0) = 1;
  RaggedTensorVariant neg_component(shared_values, {neg_splits});
  BuildDecodeRaggedTensorGraph<uint8_t, int32_t>(
      /*input_ragged_rank=*/1, /*output_ragged_rank=*/2, TensorShape({2}),
      {Variant(neg_component), Variant(neg_component)});
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), error::INVALID_ARGUMENT) << status;
  EXPECT_TRUE(absl::StrContains(status.message(),
                                "Ragged split value exceeds supported range"))
      << status;
}

TEST_F(RaggedTensorFromVariantKernelTest,
       OversizedZeroElementValuesDimRejected) {
  Tensor empty_values(DT_INT32, TensorShape({2147483648LL, 0}));
  RaggedTensorVariant component(empty_values, {});
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      /*input_ragged_rank=*/0, /*output_ragged_rank=*/1, TensorShape({1}),
      {Variant(component)});
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), error::INVALID_ARGUMENT) << status;
  EXPECT_TRUE(absl::StrContains(
      status.message(), "Stacked ragged values size exceeds supported range"))
      << status;
}

TEST_F(RaggedTensorFromVariantKernelTest,
       OversizedZeroElementEncodedDimRejected) {
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      /*input_ragged_rank=*/0, /*output_ragged_rank=*/2,
      TensorShape({2147483648LL, 0}), {});
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), error::INVALID_ARGUMENT) << status;
  EXPECT_TRUE(absl::StrContains(status.message(),
                                "encoded_variant dimension 0 has size"))
      << status;
}

TEST_F(RaggedTensorFromVariantKernelTest,
       MaxRankMinusOneNonRaggedStackSucceeds) {
  std::vector<int64_t> dims_253(TensorShape::MaxDimensions() - 1, 1);
  Tensor values_253(DT_INT32, TensorShape(dims_253));
  values_253.flat<int>()(0) = 42;
  RaggedTensorVariant component_253(values_253, {});
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      /*input_ragged_rank=*/-1, /*output_ragged_rank=*/0, TensorShape({1}),
      {Variant(component_253)});
  TF_ASSERT_OK(RunOpKernel());
  EXPECT_EQ(GetOutput(0)->dims(), TensorShape::MaxDimensions());
}

TEST_F(RaggedTensorFromVariantKernelTest, MaxRankNonRaggedStackRejected) {
  std::vector<int64_t> dims_254(TensorShape::MaxDimensions(), 1);
  Tensor values_254(DT_INT32, TensorShape(dims_254));
  values_254.flat<int>()(0) = 42;
  RaggedTensorVariant component_254(values_254, {});
  BuildDecodeRaggedTensorGraph<int, int64_t>(
      /*input_ragged_rank=*/-1, /*output_ragged_rank=*/0, TensorShape({1}),
      {Variant(component_254)});
  const absl::Status status = RunOpKernel();
  EXPECT_EQ(status.code(), error::INVALID_ARGUMENT) << status;
  EXPECT_TRUE(absl::StrContains(status.message(), "maximum allowed")) << status;
}
}  // namespace
}  // namespace tensorflow
