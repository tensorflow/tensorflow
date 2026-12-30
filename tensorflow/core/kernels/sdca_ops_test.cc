/* Copyright 2016 The TensorFlow Authors. All Rights Reserved.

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
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "tensorflow/core/common_runtime/kernel_benchmark_testlib.h"
#include "tensorflow/core/framework/fake_input.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/graph/node_builder.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/lib/random/random.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/platform/test_benchmark.h"
#include "tensorflow/core/public/session_options.h"

namespace tensorflow {

namespace {

const SessionOptions* GetSingleThreadedOptions() {
  static const SessionOptions* const kSessionOptions = []() {
    SessionOptions* const result = new SessionOptions();
    result->config.set_intra_op_parallelism_threads(1);
    result->config.set_inter_op_parallelism_threads(1);
    result->config.add_session_inter_op_thread_pool()->set_num_threads(1);
    return result;
  }();
  return kSessionOptions;
}

const SessionOptions* GetMultiThreadedOptions() {
  static const SessionOptions* const kSessionOptions = []() {
    SessionOptions* const result = new SessionOptions();
    result->config.set_intra_op_parallelism_threads(0);  // Auto-configured.
    result->config.set_inter_op_parallelism_threads(0);  // Auto-configured.
    result->config.add_session_inter_op_thread_pool()->set_num_threads(
        0);  // Auto-configured.
    return result;
  }();
  return kSessionOptions;
}

Node* Var(Graph* const g, const int n) {
  return test::graph::Var(g, DT_FLOAT, TensorShape({n}));
}

// Returns a vector of size 'nodes' with each node being of size 'node_size'.
std::vector<Node*> VarVector(Graph* const g, const int nodes,
                             const int node_size) {
  std::vector<Node*> result;
  result.reserve(nodes);
  for (int i = 0; i < nodes; ++i) {
    result.push_back(Var(g, node_size));
  }
  return result;
}

Node* Zeros(Graph* const g, const TensorShape& shape) {
  Tensor data(DT_FLOAT, shape);
  data.flat<float>().setZero();
  return test::graph::Constant(g, data);
}

Node* Zeros(Graph* const g, const int n) { return Zeros(g, TensorShape({n})); }

Node* Ones(Graph* const g, const int n) {
  Tensor data(DT_FLOAT, TensorShape({n}));
  test::FillFn<float>(&data, [](const int i) { return 1.0f; });
  return test::graph::Constant(g, data);
}

Node* SparseIndices(Graph* const g, const int sparse_features_per_group) {
  Tensor data(DT_INT64, TensorShape({sparse_features_per_group}));
  test::FillFn<int64_t>(&data, [&](const int i) { return i; });
  return test::graph::Constant(g, data);
}

Node* SparseExampleIndices(Graph* const g, const int sparse_features_per_group,
                           const int num_examples) {
  const int x_size = num_examples * 4;
  Tensor data(DT_INT64, TensorShape({x_size}));
  test::FillFn<int64_t>(&data, [&](const int i) { return i / 4; });
  return test::graph::Constant(g, data);
}

Node* SparseFeatureIndices(Graph* const g, const int sparse_features_per_group,
                           const int num_examples) {
  const int x_size = num_examples * 4;
  Tensor data(DT_INT64, TensorShape({x_size}));
  test::FillFn<int64_t>(
      &data, [&](const int i) { return i % sparse_features_per_group; });
  return test::graph::Constant(g, data);
}

Node* RandomZeroOrOne(Graph* const g, const int n) {
  Tensor data(DT_FLOAT, TensorShape({n}));
  test::FillFn<float>(&data, [](const int i) {
    // Fill with 0.0 or 1.0 at random.
    return (random::New64() % 2) == 0 ? 0.0f : 1.0f;
  });
  return test::graph::Constant(g, data);
}

Node* RandomZeroOrOneMatrix(Graph* const g, const int n, int d) {
  Tensor data(DT_FLOAT, TensorShape({n, d}));
  test::FillFn<float>(&data, [](const int i) {
    // Fill with 0.0 or 1.0 at random.
    return (random::New64() % 2) == 0 ? 0.0f : 1.0f;
  });
  return test::graph::Constant(g, data);
}

void GetGraphs(const int32_t num_examples,
               const int32_t num_sparse_feature_groups,
               const int32_t sparse_features_per_group,
               const int32_t num_dense_feature_groups,
               const int32_t dense_features_per_group, Graph** const init_g,
               Graph** train_g) {
  {
    // Build initialization graph
    Graph* g = new Graph(OpRegistry::Global());

    // These nodes have to be created first, and in the same way as the
    // nodes in the graph below.
    std::vector<Node*> sparse_weight_nodes =
        VarVector(g, num_sparse_feature_groups, sparse_features_per_group);
    std::vector<Node*> dense_weight_nodes =
        VarVector(g, num_dense_feature_groups, dense_features_per_group);
    Node* const multi_zero = Zeros(g, sparse_features_per_group);
    for (Node* n : sparse_weight_nodes) {
      test::graph::Assign(g, n, multi_zero);
    }
    Node* const zero = Zeros(g, dense_features_per_group);
    for (Node* n : dense_weight_nodes) {
      test::graph::Assign(g, n, zero);
    }

    *init_g = g;
  }

  {
    // Build execution graph
    Graph* g = new Graph(OpRegistry::Global());

    // These nodes have to be created first, and in the same way as the
    // nodes in the graph above.
    std::vector<Node*> sparse_weight_nodes =
        VarVector(g, num_sparse_feature_groups, sparse_features_per_group);
    std::vector<Node*> dense_weight_nodes =
        VarVector(g, num_dense_feature_groups, dense_features_per_group);

    std::vector<NodeBuilder::NodeOut> sparse_indices;
    std::vector<NodeBuilder::NodeOut> sparse_weights;
    for (Node* n : sparse_weight_nodes) {
      sparse_indices.push_back(
          NodeBuilder::NodeOut(SparseIndices(g, sparse_features_per_group)));
      sparse_weights.push_back(NodeBuilder::NodeOut(n));
    }
    std::vector<NodeBuilder::NodeOut> dense_weights;
    dense_weights.reserve(dense_weight_nodes.size());
    for (Node* n : dense_weight_nodes) {
      dense_weights.push_back(NodeBuilder::NodeOut(n));
    }

    std::vector<NodeBuilder::NodeOut> sparse_example_indices;
    std::vector<NodeBuilder::NodeOut> sparse_feature_indices;
    std::vector<NodeBuilder::NodeOut> sparse_values;
    sparse_example_indices.reserve(num_sparse_feature_groups);
    for (int i = 0; i < num_sparse_feature_groups; ++i) {
      sparse_example_indices.push_back(NodeBuilder::NodeOut(
          SparseExampleIndices(g, sparse_features_per_group, num_examples)));
    }
    sparse_feature_indices.reserve(num_sparse_feature_groups);
    for (int i = 0; i < num_sparse_feature_groups; ++i) {
      sparse_feature_indices.push_back(NodeBuilder::NodeOut(
          SparseFeatureIndices(g, sparse_features_per_group, num_examples)));
    }
    sparse_values.reserve(num_sparse_feature_groups);
    for (int i = 0; i < num_sparse_feature_groups; ++i) {
      sparse_values.push_back(
          NodeBuilder::NodeOut(RandomZeroOrOne(g, num_examples * 4)));
    }

    std::vector<NodeBuilder::NodeOut> dense_features;
    dense_features.reserve(num_dense_feature_groups);
    for (int i = 0; i < num_dense_feature_groups; ++i) {
      dense_features.push_back(NodeBuilder::NodeOut(
          RandomZeroOrOneMatrix(g, num_examples, dense_features_per_group)));
    }

    Node* const weights = Ones(g, num_examples);
    Node* const labels = RandomZeroOrOne(g, num_examples);
    Node* const example_state_data = Zeros(g, TensorShape({num_examples, 4}));

    Node* sdca = nullptr;
    TF_CHECK_OK(
        NodeBuilder(g->NewName("sdca"), "SdcaOptimizer")
            .Attr("loss_type", "logistic_loss")
            .Attr("num_sparse_features", num_sparse_feature_groups)
            .Attr("num_sparse_features_with_values", num_sparse_feature_groups)
            .Attr("num_dense_features", num_dense_feature_groups)
            .Attr("l1", 0.0)
            .Attr("l2", 1.0)
            .Attr("num_loss_partitions", 1)
            .Attr("num_inner_iterations", 2)
            .Input(sparse_example_indices)
            .Input(sparse_feature_indices)
            .Input(sparse_values)
            .Input(dense_features)
            .Input(weights)
            .Input(labels)
            .Input(sparse_indices)
            .Input(sparse_weights)
            .Input(dense_weights)
            .Input(example_state_data)
            .Finalize(g, &sdca));

    *train_g = g;
  }
}

void BM_SDCA(::testing::benchmark::State& state) {
  const int num_examples = state.range(0);
  Graph* init = nullptr;
  Graph* train = nullptr;
  GetGraphs(num_examples, 20 /* sparse feature groups */,
            5 /* sparse features per group */, 1 /* dense feature groups*/,
            20 /* dense features per group */, &init, &train);
  test::Benchmark("cpu", train, GetSingleThreadedOptions(), init, nullptr, "",
                  /*old_benchmark_api*/ false)
      .Run(state);
}

void BM_SDCA_LARGE_DENSE(::testing::benchmark::State& state) {
  const int num_examples = state.range(0);

  Graph* init = nullptr;
  Graph* train = nullptr;
  GetGraphs(num_examples, 0 /* sparse feature groups */,
            0 /* sparse features per group */, 5 /* dense feature groups*/,
            200000 /* dense features per group */, &init, &train);
  test::Benchmark("cpu", train, GetSingleThreadedOptions(), init, nullptr, "",
                  /*old_benchmark_api*/ false)
      .Run(state);
}

void BM_SDCA_LARGE_SPARSE(::testing::benchmark::State& state) {
  const int num_examples = state.range(0);

  Graph* init = nullptr;
  Graph* train = nullptr;
  GetGraphs(num_examples, 65 /* sparse feature groups */,
            1e6 /* sparse features per group */, 0 /* dense feature groups*/,
            0 /* dense features per group */, &init, &train);
  test::Benchmark("cpu", train, GetMultiThreadedOptions(), init, nullptr, "",
                  /*old_benchmark_api*/ false)
      .Run(state);
}
}  // namespace

BENCHMARK(BM_SDCA)->Arg(128)->Arg(256)->Arg(512)->Arg(1024);
BENCHMARK(BM_SDCA_LARGE_DENSE)->Arg(128)->Arg(256)->Arg(512)->Arg(1024);
BENCHMARK(BM_SDCA_LARGE_SPARSE)->Arg(128)->Arg(256)->Arg(512)->Arg(1024);

namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

class SdcaOptimizerOpTest : public OpsTestBase,
                            public ::testing::WithParamInterface<std::string> {
 protected:
  void BuildSdcaOp(int num_sparse_features, int num_sparse_features_with_values,
                   int num_dense_features) {
    const std::string& op_name = GetParam();
    const absl::string_view adaptive_attr =
        op_name == "SdcaOptimizer" ? "adaptative" : "adaptive";
    TF_ASSERT_OK(
        NodeDefBuilder("sdca_op", op_name)
            .Attr("loss_type", "logistic_loss")
            .Attr(adaptive_attr, false)
            .Attr("num_sparse_features", num_sparse_features)
            .Attr("num_sparse_features_with_values",
                  num_sparse_features_with_values)
            .Attr("num_dense_features", num_dense_features)
            .Attr("l1", 0.0f)
            .Attr("l2", 1.0f)
            .Attr("num_loss_partitions", 1)
            .Attr("num_inner_iterations", 1)
            .Input(FakeInput(num_sparse_features, DT_INT64))
            .Input(FakeInput(num_sparse_features, DT_INT64))
            .Input(FakeInput(num_sparse_features_with_values, DT_FLOAT))
            .Input(FakeInput(num_dense_features, DT_FLOAT))
            .Input(FakeInput(DT_FLOAT))
            .Input(FakeInput(DT_FLOAT))
            .Input(FakeInput(num_sparse_features, DT_INT64))
            .Input(FakeInput(num_sparse_features, DT_FLOAT))
            .Input(FakeInput(num_dense_features, DT_FLOAT))
            .Input(FakeInput(DT_FLOAT))
            .Finalize(node_def()));
    TF_ASSERT_OK(InitOp());
  }
};

TEST_P(SdcaOptimizerOpTest, ValidSparseAndDenseInputs) {
  BuildSdcaOp(/*num_sparse_features=*/1,
              /*num_sparse_features_with_values=*/1,
              /*num_dense_features=*/1);
  // sparse_example_indices
  AddInputFromArray<int64_t>(TensorShape({2}), {0, 1});
  // sparse_feature_indices
  AddInputFromArray<int64_t>(TensorShape({2}), {0, 1});
  // sparse_feature_values
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 2.0f});
  // dense_features: 2 examples x 2 features
  AddInputFromArray<float>(TensorShape({2, 2}), {1.0f, 0.5f, -0.5f, 1.0f});
  // example_weights
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 0.0f});
  // sparse_indices
  AddInputFromArray<int64_t>(TensorShape({2}), {0, 1});
  // sparse_weights (2D shape with matching element count)
  AddInputFromArray<float>(TensorShape({1, 2}), {0.0f, 0.0f});
  // dense_weights
  AddInputFromArray<float>(TensorShape({2}), {0.0f, 0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({2, 4}),
                           {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

  TF_ASSERT_OK(RunOpKernel());
  ASSERT_NE(GetOutput(0), nullptr);
  ASSERT_NE(GetOutput(1), nullptr);
  ASSERT_NE(GetOutput(2), nullptr);
  EXPECT_EQ(GetOutput(0)->shape(), TensorShape({2, 4}));
  EXPECT_EQ(GetOutput(1)->shape(), TensorShape({1, 2}));
  EXPECT_EQ(GetOutput(2)->shape(), TensorShape({2}));
}

TEST_P(SdcaOptimizerOpTest, SparseIndicesLongerThanSparseWeights) {
  BuildSdcaOp(/*num_sparse_features=*/1,
              /*num_sparse_features_with_values=*/0,
              /*num_dense_features=*/0);
  // sparse_example_indices
  AddInputFromArray<int64_t>(TensorShape({1}), {0});
  // sparse_feature_indices
  AddInputFromArray<int64_t>(TensorShape({1}), {2});
  // example_weights
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // sparse_indices has 3 elements, while sparse_weights has only 1.
  AddInputFromArray<int64_t>(TensorShape({3}), {0, 1, 2});
  AddInputFromArray<float>(TensorShape({1}), {0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({1, 4}), {0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("at index 0 must have the same number of elements")));
}

TEST_P(SdcaOptimizerOpTest, SparseIndicesShorterThanSparseWeights) {
  BuildSdcaOp(/*num_sparse_features=*/1,
              /*num_sparse_features_with_values=*/0,
              /*num_dense_features=*/0);
  // sparse_example_indices
  AddInputFromArray<int64_t>(TensorShape({1}), {0});
  // sparse_feature_indices
  AddInputFromArray<int64_t>(TensorShape({1}), {0});
  // example_weights
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // sparse_indices has 1 element, while sparse_weights has 3.
  AddInputFromArray<int64_t>(TensorShape({1}), {0});
  AddInputFromArray<float>(TensorShape({3}), {0.0f, 0.0f, 0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({1, 4}), {0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("at index 0 must have the same number of elements")));
}

TEST_P(SdcaOptimizerOpTest, SparseIndicesMismatchInSecondFeatureGroup) {
  BuildSdcaOp(/*num_sparse_features=*/2,
              /*num_sparse_features_with_values=*/0,
              /*num_dense_features=*/0);
  // sparse_example_indices (2 groups)
  AddInputFromArray<int64_t>(TensorShape({1}), {0});
  AddInputFromArray<int64_t>(TensorShape({1}), {0});
  // sparse_feature_indices (2 groups)
  AddInputFromArray<int64_t>(TensorShape({1}), {0});
  AddInputFromArray<int64_t>(TensorShape({1}), {1});
  // example_weights
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // sparse_indices (group 0 matches, group 1 has 2 elements vs 1 weight)
  AddInputFromArray<int64_t>(TensorShape({1}), {0});
  AddInputFromArray<int64_t>(TensorShape({2}), {0, 1});
  // sparse_weights
  AddInputFromArray<float>(TensorShape({1}), {0.0f});
  AddInputFromArray<float>(TensorShape({1}), {0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({1, 4}), {0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("at index 1 must have the same number of elements")));
  EXPECT_EQ(GetOutput(1), nullptr);
  EXPECT_EQ(GetOutput(2), nullptr);
}

TEST_P(SdcaOptimizerOpTest, EmptySparseIndicesWithNonEmptySparseWeights) {
  BuildSdcaOp(/*num_sparse_features=*/1,
              /*num_sparse_features_with_values=*/0,
              /*num_dense_features=*/0);
  // sparse_example_indices
  AddInputFromArray<int64_t>(TensorShape({0}), {});
  // sparse_feature_indices
  AddInputFromArray<int64_t>(TensorShape({0}), {});
  // example_weights
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // sparse_indices is empty while sparse_weights has 1 element.
  AddInputFromArray<int64_t>(TensorShape({0}), {});
  AddInputFromArray<float>(TensorShape({1}), {0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({1, 4}), {0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("at index 0 must have the same number of elements")));
}

TEST_P(SdcaOptimizerOpTest, NonEmptySparseIndicesWithEmptySparseWeights) {
  BuildSdcaOp(/*num_sparse_features=*/1,
              /*num_sparse_features_with_values=*/0,
              /*num_dense_features=*/0);
  // sparse_example_indices
  AddInputFromArray<int64_t>(TensorShape({0}), {});
  // sparse_feature_indices
  AddInputFromArray<int64_t>(TensorShape({0}), {});
  // example_weights
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // sparse_indices has 1 element while sparse_weights is empty.
  AddInputFromArray<int64_t>(TensorShape({1}), {0});
  AddInputFromArray<float>(TensorShape({0}), {});
  // example_state_data
  AddInputFromArray<float>(TensorShape({1, 4}), {0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("at index 0 must have the same number of elements")));
}

TEST_P(SdcaOptimizerOpTest, EmptySparseTensorsWithNonEmptyExamples) {
  BuildSdcaOp(/*num_sparse_features=*/1,
              /*num_sparse_features_with_values=*/1,
              /*num_dense_features=*/0);
  // Empty sparse inputs with 1 example.
  AddInputFromArray<int64_t>(TensorShape({0}), {});
  AddInputFromArray<int64_t>(TensorShape({0}), {});
  AddInputFromArray<float>(TensorShape({0}), {});
  // example_weights
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // sparse_indices and sparse_weights are both empty.
  AddInputFromArray<int64_t>(TensorShape({0}), {});
  AddInputFromArray<float>(TensorShape({0}), {});
  // example_state_data
  AddInputFromArray<float>(TensorShape({1, 4}), {0.0f, 0.0f, 0.0f, 0.0f});

  TF_ASSERT_OK(RunOpKernel());
  ASSERT_NE(GetOutput(0), nullptr);
  ASSERT_NE(GetOutput(1), nullptr);
  EXPECT_EQ(GetOutput(0)->shape(), TensorShape({1, 4}));
  EXPECT_EQ(GetOutput(1)->shape(), TensorShape({0}));
}

TEST_P(SdcaOptimizerOpTest, SparseFeatureValuesEmptyMismatch) {
  BuildSdcaOp(/*num_sparse_features=*/1,
              /*num_sparse_features_with_values=*/1,
              /*num_dense_features=*/0);
  // sparse_example_indices and sparse_feature_indices have 2 elements.
  AddInputFromArray<int64_t>(TensorShape({2}), {0, 1});
  AddInputFromArray<int64_t>(TensorShape({2}), {0, 1});
  // sparse_feature_values is empty.
  AddInputFromArray<float>(TensorShape({0}), {});
  // example_weights
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 0.0f});
  // sparse_indices and sparse_weights
  AddInputFromArray<int64_t>(TensorShape({2}), {0, 1});
  AddInputFromArray<float>(TensorShape({2}), {0.0f, 0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({2, 4}),
                           {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("sparse_feature_values and sparse_example_indices at "
                         "index 0 must have the same number of elements")));
}

TEST_P(SdcaOptimizerOpTest, SparseFeatureValuesShorterThanExampleIndices) {
  BuildSdcaOp(/*num_sparse_features=*/1,
              /*num_sparse_features_with_values=*/1,
              /*num_dense_features=*/0);
  // sparse_example_indices and sparse_feature_indices have 2 elements.
  AddInputFromArray<int64_t>(TensorShape({2}), {0, 1});
  AddInputFromArray<int64_t>(TensorShape({2}), {0, 1});
  // sparse_feature_values has only 1 element.
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // example_weights
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 0.0f});
  // sparse_indices and sparse_weights
  AddInputFromArray<int64_t>(TensorShape({2}), {0, 1});
  AddInputFromArray<float>(TensorShape({2}), {0.0f, 0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({2, 4}),
                           {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("sparse_feature_values and sparse_example_indices at "
                         "index 0 must have the same number of elements")));
}

TEST_P(SdcaOptimizerOpTest, SparseFeatureValuesLongerThanExampleIndices) {
  BuildSdcaOp(/*num_sparse_features=*/1,
              /*num_sparse_features_with_values=*/1,
              /*num_dense_features=*/0);
  // sparse_example_indices and sparse_feature_indices have 1 element.
  AddInputFromArray<int64_t>(TensorShape({1}), {0});
  AddInputFromArray<int64_t>(TensorShape({1}), {0});
  // sparse_feature_values has 3 elements.
  AddInputFromArray<float>(TensorShape({3}), {1.0f, 2.0f, 3.0f});
  // example_weights
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({1}), {1.0f});
  // sparse_indices and sparse_weights
  AddInputFromArray<int64_t>(TensorShape({1}), {0});
  AddInputFromArray<float>(TensorShape({1}), {0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({1, 4}), {0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("sparse_feature_values and sparse_example_indices at "
                         "index 0 must have the same number of elements")));
}

TEST_P(SdcaOptimizerOpTest, DenseFeaturesFewerRowsThanExamples) {
  BuildSdcaOp(/*num_sparse_features=*/0,
              /*num_sparse_features_with_values=*/0,
              /*num_dense_features=*/1);
  // dense_features has 1 row, while there are 2 examples.
  AddInputFromArray<float>(TensorShape({1, 2}), {1.0f, 2.0f});
  // example_weights
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 0.0f});
  // dense_weights
  AddInputFromArray<float>(TensorShape({2}), {0.0f, 0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({2, 4}),
                           {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Dense features at index 0 must have 2 rows")));
}

TEST_P(SdcaOptimizerOpTest, DenseFeaturesMoreRowsThanExamples) {
  BuildSdcaOp(/*num_sparse_features=*/0,
              /*num_sparse_features_with_values=*/0,
              /*num_dense_features=*/1);
  // dense_features has 3 rows, while there are 2 examples.
  AddInputFromArray<float>(TensorShape({3, 2}),
                           {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  // example_weights
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 0.0f});
  // dense_weights
  AddInputFromArray<float>(TensorShape({2}), {0.0f, 0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({2, 4}),
                           {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Dense features at index 0 must have 2 rows")));
}

TEST_P(SdcaOptimizerOpTest, DenseFeaturesMismatchInSecondFeatureGroup) {
  BuildSdcaOp(/*num_sparse_features=*/0,
              /*num_sparse_features_with_values=*/0,
              /*num_dense_features=*/2);
  // dense_features: group 0 has 2 rows (matches), group 1 has 1 row.
  AddInputFromArray<float>(TensorShape({2, 1}), {1.0f, 2.0f});
  AddInputFromArray<float>(TensorShape({1, 1}), {1.0f});
  // example_weights
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 0.0f});
  // dense_weights
  AddInputFromArray<float>(TensorShape({1}), {0.0f});
  AddInputFromArray<float>(TensorShape({1}), {0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({2, 4}),
                           {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Dense features at index 1 must have 2 rows")));
}

TEST_P(SdcaOptimizerOpTest, DenseFeaturesFewerColumnsThanWeights) {
  BuildSdcaOp(/*num_sparse_features=*/0,
              /*num_sparse_features_with_values=*/0,
              /*num_dense_features=*/1);
  // dense_features has 1 column, while dense_weights has 4 parameters.
  AddInputFromArray<float>(TensorShape({2, 1}), {1.0f, 2.0f});
  // example_weights
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 0.0f});
  // dense_weights
  AddInputFromArray<float>(TensorShape({4}), {0.0f, 0.0f, 0.0f, 0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({2, 4}),
                           {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Dense features at index 0 must have 4 columns")));
}

TEST_P(SdcaOptimizerOpTest, DenseFeaturesMoreColumnsThanWeights) {
  BuildSdcaOp(/*num_sparse_features=*/0,
              /*num_sparse_features_with_values=*/0,
              /*num_dense_features=*/1);
  // dense_features has 3 columns, while dense_weights has 2 parameters.
  AddInputFromArray<float>(TensorShape({2, 3}),
                           {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  // example_weights
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 0.0f});
  // dense_weights
  AddInputFromArray<float>(TensorShape({2}), {0.0f, 0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({2, 4}),
                           {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("More dense features than we have parameters for: 3")));
}

TEST_P(SdcaOptimizerOpTest, ZeroExamplesWithMatchingEmptyDenseFeatures) {
  BuildSdcaOp(/*num_sparse_features=*/0,
              /*num_sparse_features_with_values=*/0,
              /*num_dense_features=*/1);
  // dense_features has 0 rows matching 0 examples.
  AddInputFromArray<float>(TensorShape({0, 2}), {});
  // example_weights
  AddInputFromArray<float>(TensorShape({0}), {});
  // example_labels
  AddInputFromArray<float>(TensorShape({0}), {});
  // dense_weights
  AddInputFromArray<float>(TensorShape({2}), {0.0f, 0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({0, 4}), {});

  TF_ASSERT_OK(RunOpKernel());
  ASSERT_NE(GetOutput(0), nullptr);
  ASSERT_NE(GetOutput(1), nullptr);
  EXPECT_EQ(GetOutput(0)->shape(), TensorShape({0, 4}));
  EXPECT_EQ(GetOutput(1)->shape(), TensorShape({2}));
}

TEST_P(SdcaOptimizerOpTest, ZeroExamplesWithNonEmptyDenseFeatures) {
  BuildSdcaOp(/*num_sparse_features=*/0,
              /*num_sparse_features_with_values=*/0,
              /*num_dense_features=*/1);
  // dense_features has 1 row, while there are 0 examples.
  AddInputFromArray<float>(TensorShape({1, 2}), {1.0f, 2.0f});
  // example_weights
  AddInputFromArray<float>(TensorShape({0}), {});
  // example_labels
  AddInputFromArray<float>(TensorShape({0}), {});
  // dense_weights
  AddInputFromArray<float>(TensorShape({2}), {0.0f, 0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({0, 4}), {});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Dense features at index 0 must have 0 rows")));
}

TEST_P(SdcaOptimizerOpTest, NonZeroExamplesWithZeroRowDenseFeatures) {
  BuildSdcaOp(/*num_sparse_features=*/0,
              /*num_sparse_features_with_values=*/0,
              /*num_dense_features=*/1);
  // dense_features has 0 rows, while there are 2 examples.
  AddInputFromArray<float>(TensorShape({0, 2}), {});
  // example_weights
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 1.0f});
  // example_labels
  AddInputFromArray<float>(TensorShape({2}), {1.0f, 0.0f});
  // dense_weights
  AddInputFromArray<float>(TensorShape({2}), {0.0f, 0.0f});
  // example_state_data
  AddInputFromArray<float>(TensorShape({2, 4}),
                           {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

  EXPECT_THAT(
      RunOpKernel(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Dense features at index 0 must have 2 rows")));
}

INSTANTIATE_TEST_SUITE_P(SdcaOps, SdcaOptimizerOpTest,
                         ::testing::Values("SdcaOptimizer", "SdcaOptimizerV2"));

}  // namespace

}  // namespace tensorflow
