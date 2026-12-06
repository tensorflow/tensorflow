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

#include <cstdint>
#include <string>
#include <vector>

#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "tensorflow/core/framework/attr_value.pb.h"
#include "tensorflow/core/framework/graph.pb.h"
#include "tensorflow/core/framework/node_def.pb.h"
#include "tensorflow/core/framework/tensor.pb.h"
#include "tensorflow/core/framework/tensor_shape.pb.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/grappler/grappler_item.h"
#include "tensorflow/core/grappler/optimizers/arithmetic_optimizer.h"
#include "tensorflow/core/grappler/optimizers/arithmetic_optimizer_test_utils.h"
#include "tensorflow/core/grappler/utils.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {
namespace grappler {
namespace {

// Every op accepted by IsAnyMatMul.
const std::vector<std::string>& MatMulTypes() {
  static const std::vector<std::string>* const kTypes =
      new std::vector<std::string>{"MatMul",          "SparseMatMul",
                                   "BatchMatMul",     "BatchMatMulV2",
                                   "QuantizedMatMul", "QuantizedMatMulV2"};
  return *kTypes;
}

// Adds a node without attributes to `graph`.
NodeDef* AddMatMulFoldNode(GraphDef* graph, const std::string& name,
                           const std::string& op,
                           const std::vector<std::string>& inputs) {
  NodeDef* node = graph->add_node();
  node->set_name(name);
  node->set_op(op);
  for (const std::string& input : inputs) {
    node->add_input(input);
  }
  return node;
}

// Adds a 1-D DT_INT32 Const permutation node to `graph`.
void AddConstPermInt32Node(GraphDef* graph, const std::string& name,
                           const std::vector<int>& values) {
  NodeDef* node = AddMatMulFoldNode(graph, name, "Const", {});
  (*node->mutable_attr())["dtype"].set_type(DT_INT32);
  TensorProto* tensor = (*node->mutable_attr())["value"].mutable_tensor();
  tensor->set_dtype(DT_INT32);
  tensor->mutable_tensor_shape()->add_dim()->set_size(values.size());
  for (int value : values) {
    tensor->add_int_val(value);
  }
}

// Adds a 1-D DT_INT64 Const permutation node to `graph`.
void AddConstPermInt64Node(GraphDef* graph, const std::string& name,
                           const std::vector<int64_t>& values) {
  NodeDef* node = AddMatMulFoldNode(graph, name, "Const", {});
  (*node->mutable_attr())["dtype"].set_type(DT_INT64);
  TensorProto* tensor = (*node->mutable_attr())["value"].mutable_tensor();
  tensor->set_dtype(DT_INT64);
  tensor->mutable_tensor_shape()->add_dim()->set_size(values.size());
  for (int64_t value : values) {
    tensor->add_int64_val(value);
  }
}

// Returns valid regular inputs for `matmul_type` given matrix operands `lhs`
// and `rhs`. QuantizedMatMul takes four extra quantization range inputs.
std::vector<std::string> ValidMatMulInputs(const std::string& matmul_type,
                                           const std::string& lhs,
                                           const std::string& rhs) {
  if (matmul_type == "QuantizedMatMul") {
    return {lhs, rhs, "min_a", "max_a", "min_b", "max_b"};
  }
  return {lhs, rhs};
}

// Adds placeholder nodes referenced by ValidMatMulInputs.
void AddQuantizedRangeNodes(GraphDef* graph) {
  for (const std::string& name : {"min_a", "max_a", "min_b", "max_b"}) {
    AddMatMulFoldNode(graph, name, "Placeholder", {});
  }
}

// Checks that `actual` holds the exact nodes of `expected` matched by literal
// node name (including names starting with '^'), with identical op, device,
// attribute count, and inputs.
void ExpectGraphUnchanged(const GraphDef& expected, const GraphDef& actual) {
  ASSERT_EQ(actual.node_size(), expected.node_size());
  for (const NodeDef& want : expected.node()) {
    const NodeDef* got = nullptr;
    for (const NodeDef& candidate : actual.node()) {
      if (candidate.name() == want.name()) {
        got = &candidate;
        break;
      }
    }
    ASSERT_NE(got, nullptr) << want.name();
    EXPECT_EQ(got->op(), want.op()) << want.name();
    EXPECT_EQ(got->device(), want.device()) << want.name();
    EXPECT_EQ(got->attr_size(), want.attr_size()) << want.name();
    ASSERT_EQ(got->input_size(), want.input_size()) << want.name();
    for (int i = 0; i < want.input_size(); ++i) {
      EXPECT_EQ(got->input(i), want.input(i)) << want.name();
    }
  }
}

TEST_F(ArithmeticOptimizerTest, FoldTransposeIntoMatMulValidEveryMatMulType) {
  GrapplerItem item;
  AddMatMulFoldNode(&item.graph, "a", "Placeholder", {});
  AddMatMulFoldNode(&item.graph, "b", "Placeholder", {});
  AddMatMulFoldNode(&item.graph, "ctrl_tr", "NoOp", {});
  AddMatMulFoldNode(&item.graph, "ctrl_mm", "NoOp", {});
  AddQuantizedRangeNodes(&item.graph);
  AddConstPermInt32Node(&item.graph, "perm32", {1, 0});
  AddConstPermInt64Node(&item.graph, "perm64", {1, 0});

  for (const std::string& matmul_type : MatMulTypes()) {
    const std::string name = absl::StrCat("matmul_", matmul_type);
    const std::string trans_a = absl::StrCat(name, "_trans_a");
    const std::string trans_b = absl::StrCat(name, "_trans_b");
    // Exercise both int32 and int64 permutations, both Transpose and
    // ConjugateTranspose, and valid trailing control inputs on both nodes.
    AddMatMulFoldNode(&item.graph, trans_a, "Transpose",
                      {"a", "perm32", "^ctrl_tr"});
    AddMatMulFoldNode(&item.graph, trans_b, "ConjugateTranspose",
                      {"b", "perm64"});
    std::vector<std::string> inputs =
        ValidMatMulInputs(matmul_type, trans_a, trans_b);
    inputs.push_back("^ctrl_mm");
    AddMatMulFoldNode(&item.graph, name, matmul_type, inputs);
    AddMatMulFoldNode(&item.graph, absl::StrCat(name, "_output"), "Identity",
                      {name});
    item.fetch.push_back(absl::StrCat(name, "_output"));
  }
  // QuantizedMatMulV2 also supports six regular inputs (with min/max ranges).
  AddMatMulFoldNode(&item.graph, "qmmv2_6_trans_a", "Transpose",
                    {"a", "perm32"});
  AddMatMulFoldNode(
      &item.graph, "qmmv2_6", "QuantizedMatMulV2",
      {"qmmv2_6_trans_a", "b", "min_a", "max_a", "min_b", "max_b", "^ctrl_mm"});
  AddMatMulFoldNode(&item.graph, "qmmv2_6_output", "Identity", {"qmmv2_6"});
  item.fetch.push_back("qmmv2_6_output");

  GraphDef output;
  ArithmeticOptimizer optimizer;
  EnableOnlyFoldTransposeIntoMatMul(&optimizer);
  TF_ASSERT_OK(optimizer.Optimize(/*cluster=*/nullptr, item, &output));
  NodeMap node_map(&output);

  for (const std::string& matmul_type : MatMulTypes()) {
    const std::string name = absl::StrCat("matmul_", matmul_type);
    const NodeDef* folded = node_map.GetNode(
        absl::StrCat("ArithmeticOptimizer/FoldTransposeIntoMatMul_", name));
    ASSERT_NE(folded, nullptr) << matmul_type;
    EXPECT_EQ(folded->op(), matmul_type);
    const int expected_regular = (matmul_type == "QuantizedMatMul") ? 6 : 2;
    ASSERT_EQ(folded->input_size(), expected_regular + 2) << matmul_type;
    EXPECT_EQ(folded->input(0), "a") << matmul_type;
    EXPECT_EQ(folded->input(1), "b") << matmul_type;
    if (matmul_type == "QuantizedMatMul") {
      EXPECT_EQ(folded->input(2), "min_a");
      EXPECT_EQ(folded->input(3), "max_a");
      EXPECT_EQ(folded->input(4), "min_b");
      EXPECT_EQ(folded->input(5), "max_b");
    }
    EXPECT_EQ(folded->input(expected_regular), "^ctrl_mm") << matmul_type;
    EXPECT_EQ(folded->input(expected_regular + 1), "^ctrl_tr") << matmul_type;
    const std::string attr_a =
        absl::StrContains(matmul_type, "BatchMatMul") ? "adj_x" : "transpose_a";
    const std::string attr_b =
        absl::StrContains(matmul_type, "BatchMatMul") ? "adj_y" : "transpose_b";
    EXPECT_TRUE(folded->attr().at(attr_a).b()) << matmul_type;
    EXPECT_TRUE(folded->attr().at(attr_b).b()) << matmul_type;
  }

  const NodeDef* folded_qmmv2_6 =
      node_map.GetNode("ArithmeticOptimizer/FoldTransposeIntoMatMul_qmmv2_6");
  ASSERT_NE(folded_qmmv2_6, nullptr);
  ASSERT_EQ(folded_qmmv2_6->input_size(), 7);
  EXPECT_EQ(folded_qmmv2_6->input(0), "a");
  EXPECT_EQ(folded_qmmv2_6->input(1), "b");
  EXPECT_EQ(folded_qmmv2_6->input(6), "^ctrl_mm");
  EXPECT_TRUE(folded_qmmv2_6->attr().at("transpose_a").b());
}

TEST_F(ArithmeticOptimizerTest, FoldTransposeIntoMatMulIgnoresMissingInputs) {
  for (const std::string& matmul_type : MatMulTypes()) {
    GrapplerItem item;
    AddMatMulFoldNode(&item.graph, "a", "Placeholder", {});
    AddMatMulFoldNode(&item.graph, "b", "Placeholder", {});
    AddQuantizedRangeNodes(&item.graph);
    AddConstPermInt32Node(&item.graph, "perm", {1, 0});
    AddMatMulFoldNode(&item.graph, "trans_a", "Transpose", {"a", "perm"});
    AddMatMulFoldNode(&item.graph, "matmul_without_inputs", matmul_type, {});
    AddMatMulFoldNode(&item.graph, "matmul_with_one_input", matmul_type,
                      {"trans_a"});
    std::vector<std::string> targets = {"matmul_without_inputs",
                                        "matmul_with_one_input"};
    if (matmul_type == "QuantizedMatMul") {
      AddMatMulFoldNode(&item.graph, "qmm_two_inputs", matmul_type,
                        {"trans_a", "b"});
      AddMatMulFoldNode(&item.graph, "qmm_five_inputs", matmul_type,
                        {"trans_a", "b", "min_a", "max_a", "min_b"});
      targets.push_back("qmm_two_inputs");
      targets.push_back("qmm_five_inputs");
    }
    for (const std::string& name : targets) {
      AddMatMulFoldNode(&item.graph, absl::StrCat(name, "_output"), "Identity",
                        {name});
      item.fetch.push_back(absl::StrCat(name, "_output"));
    }

    GraphDef output;
    ArithmeticOptimizer optimizer;
    EnableOnlyFoldTransposeIntoMatMul(&optimizer);
    TF_ASSERT_OK(optimizer.Optimize(/*cluster=*/nullptr, item, &output));

    ExpectGraphUnchanged(item.graph, output);
  }
}

TEST_F(ArithmeticOptimizerTest,
       FoldTransposeIntoMatMulIgnoresControlAndExcessInputsOnMatMul) {
  for (const std::string& matmul_type : MatMulTypes()) {
    GrapplerItem item;
    AddMatMulFoldNode(&item.graph, "a", "Placeholder", {});
    AddMatMulFoldNode(&item.graph, "b", "Placeholder", {});
    AddMatMulFoldNode(&item.graph, "extra", "Placeholder", {});
    AddMatMulFoldNode(&item.graph, "ctrl", "NoOp", {});
    AddQuantizedRangeNodes(&item.graph);
    AddConstPermInt32Node(&item.graph, "perm", {1, 0});
    AddMatMulFoldNode(&item.graph, "trans_a", "Transpose", {"a", "perm"});
    AddMatMulFoldNode(&item.graph, "trans_b", "Transpose", {"b", "perm"});

    auto add_case = [&](const std::string& name,
                        const std::vector<std::string>& inputs) {
      AddMatMulFoldNode(&item.graph, name, matmul_type, inputs);
      AddMatMulFoldNode(&item.graph, absl::StrCat(name, "_output"), "Identity",
                        {name});
      item.fetch.push_back(absl::StrCat(name, "_output"));
    };

    // Control inputs in data slots 0 and/or 1.
    add_case("mm_ctrl_slot1", {"a", "^trans_b"});
    add_case("mm_ctrl_slot0", {"^trans_a", "b"});
    add_case("mm_ctrl_both", {"^trans_a", "^trans_b"});
    // Interleaved control input before a data input.
    add_case("mm_interleaved_ctrl", {"trans_a", "^ctrl", "b"});
    std::vector<std::string> trailing_after_ctrl =
        ValidMatMulInputs(matmul_type, "trans_a", "b");
    trailing_after_ctrl.push_back("^ctrl");
    trailing_after_ctrl.push_back("extra");
    add_case("mm_data_after_ctrl", trailing_after_ctrl);

    if (matmul_type == "QuantizedMatMul") {
      // Six-entry QuantizedMatMul with a control input in slot 0, 1, or 5.
      add_case("qmm_ctrl_slot0_six",
               {"^trans_a", "b", "min_a", "max_a", "min_b", "max_b"});
      add_case("qmm_ctrl_slot1_six",
               {"a", "^trans_b", "min_a", "max_a", "min_b", "max_b"});
      add_case("qmm_ctrl_slot5",
               {"trans_a", "b", "min_a", "max_a", "min_b", "^ctrl"});
      // Seven regular inputs (excess regular arity).
      add_case("qmm_excess_input",
               {"trans_a", "b", "min_a", "max_a", "min_b", "max_b", "extra"});
    } else if (matmul_type != "QuantizedMatMulV2") {
      // Three regular inputs on a 2-input MatMul op.
      add_case("mm_excess_input", {"trans_a", "b", "extra"});
    }

    GraphDef output;
    ArithmeticOptimizer optimizer;
    EnableOnlyFoldTransposeIntoMatMul(&optimizer);
    TF_ASSERT_OK(optimizer.Optimize(/*cluster=*/nullptr, item, &output));

    ExpectGraphUnchanged(item.graph, output);
  }
}

TEST_F(ArithmeticOptimizerTest,
       FoldTransposeIntoMatMulIgnoresMalformedTransposeInputs) {
  for (const std::string& transpose_op : {"Transpose", "ConjugateTranspose"}) {
    GrapplerItem item;
    AddMatMulFoldNode(&item.graph, "a", "Placeholder", {});
    AddMatMulFoldNode(&item.graph, "b", "Placeholder", {});
    AddMatMulFoldNode(&item.graph, "extra", "Placeholder", {});
    AddMatMulFoldNode(&item.graph, "ctrl", "NoOp", {});
    AddConstPermInt32Node(&item.graph, "perm", {1, 0});

    auto add_pair = [&](const std::string& tag,
                        const std::vector<std::string>& transpose_inputs,
                        bool on_lhs) {
      const std::string tr_name = absl::StrCat("tr_", tag);
      const std::string mm_name = absl::StrCat("mm_", tag);
      AddMatMulFoldNode(&item.graph, tr_name, transpose_op, transpose_inputs);
      if (on_lhs) {
        AddMatMulFoldNode(&item.graph, mm_name, "MatMul", {tr_name, "b"});
      } else {
        AddMatMulFoldNode(&item.graph, mm_name, "MatMul", {"a", tr_name});
      }
      AddMatMulFoldNode(&item.graph, absl::StrCat(mm_name, "_output"),
                        "Identity", {mm_name});
      item.fetch.push_back(absl::StrCat(mm_name, "_output"));
    };

    // Missing inputs (0 and 1 inputs), tested on both LHS and RHS.
    add_pair("no_inputs_rhs", {}, /*on_lhs=*/false);
    add_pair("no_perm_lhs", {"a"}, /*on_lhs=*/true);
    // Control inputs in slot 0, slot 1, or both slots.
    add_pair("ctrl_perm_lhs", {"a", "^perm"}, /*on_lhs=*/true);
    add_pair("ctrl_data_lhs", {"^a", "perm"}, /*on_lhs=*/true);
    add_pair("ctrl_both_rhs", {"^b", "^perm"}, /*on_lhs=*/false);
    // Interleaved control input and excess regular input.
    add_pair("interleaved_ctrl_lhs", {"a", "^ctrl", "perm"}, /*on_lhs=*/true);
    add_pair("data_after_ctrl_rhs", {"b", "perm", "^ctrl", "extra"},
             /*on_lhs=*/false);
    add_pair("excess_input_lhs", {"a", "perm", "extra"}, /*on_lhs=*/true);

    GraphDef output;
    ArithmeticOptimizer optimizer;
    EnableOnlyFoldTransposeIntoMatMul(&optimizer);
    TF_ASSERT_OK(optimizer.Optimize(/*cluster=*/nullptr, item, &output));

    ExpectGraphUnchanged(item.graph, output);
  }
}

TEST_F(ArithmeticOptimizerTest,
       FoldTransposeIntoMatMulIgnoresNullPermNodeLookup) {
  GrapplerItem item;
  AddMatMulFoldNode(&item.graph, "a", "Placeholder", {});
  AddMatMulFoldNode(&item.graph, "b", "Placeholder", {});
  // A Const node literally named "^p" referenced via "^p:0" passes
  // TopologicalSort (ParseTensorName("^p:0").node() == "^p"), whereas
  // NodeMap::GetNode("^p:0") strips the leading '^' and returns nullptr.
  AddConstPermInt32Node(&item.graph, "^p", {1, 0});
  AddMatMulFoldNode(&item.graph, "trans_a", "Transpose", {"a", "^p:0"});
  AddMatMulFoldNode(&item.graph, "conj_trans_b", "ConjugateTranspose",
                    {"b", "^p:0"});
  AddMatMulFoldNode(&item.graph, "mm_a", "MatMul", {"trans_a", "b"});
  AddMatMulFoldNode(&item.graph, "mm_b", "MatMul", {"a", "conj_trans_b"});
  AddMatMulFoldNode(&item.graph, "mm_a_output", "Identity", {"mm_a"});
  AddMatMulFoldNode(&item.graph, "mm_b_output", "Identity", {"mm_b"});
  item.fetch = {"mm_a_output", "mm_b_output"};

  GraphDef output;
  ArithmeticOptimizer optimizer;
  EnableOnlyFoldTransposeIntoMatMul(&optimizer);
  TF_ASSERT_OK(optimizer.Optimize(/*cluster=*/nullptr, item, &output));

  ExpectGraphUnchanged(item.graph, output);
}

TEST_F(ArithmeticOptimizerTest,
       FoldTransposeIntoMatMulStillFoldsNextToMalformedNodes) {
  GrapplerItem item;
  AddMatMulFoldNode(&item.graph, "a", "Placeholder", {});
  AddMatMulFoldNode(&item.graph, "b", "Placeholder", {});
  AddConstPermInt32Node(&item.graph, "perm", {1, 0});
  AddConstPermInt32Node(&item.graph, "^p", {1, 0});

  // Well-formed MatMul(Transpose(a, perm), b) alongside malformed nodes.
  AddMatMulFoldNode(&item.graph, "trans_a", "Transpose", {"a", "perm"});
  AddMatMulFoldNode(&item.graph, "matmul", "MatMul", {"trans_a", "b"});
  AddMatMulFoldNode(&item.graph, "identity", "Identity", {"matmul"});

  AddMatMulFoldNode(&item.graph, "malformed_transpose_noperm", "Transpose",
                    {"a"});
  AddMatMulFoldNode(&item.graph, "malformed_transpose_ctrl", "Transpose",
                    {"a", "^perm"});
  AddMatMulFoldNode(&item.graph, "malformed_transpose_null_perm", "Transpose",
                    {"a", "^p:0"});
  AddMatMulFoldNode(&item.graph, "malformed_matmul", "MatMul",
                    {"malformed_transpose_noperm", "^trans_a"});
  AddMatMulFoldNode(&item.graph, "malformed_mm_ctrl_tr", "MatMul",
                    {"malformed_transpose_ctrl", "b"});
  AddMatMulFoldNode(&item.graph, "malformed_mm_null_perm", "MatMul",
                    {"malformed_transpose_null_perm", "b"});
  AddMatMulFoldNode(&item.graph, "malformed_output", "Identity",
                    {"malformed_matmul"});
  AddMatMulFoldNode(&item.graph, "malformed_ctrl_tr_output", "Identity",
                    {"malformed_mm_ctrl_tr"});
  AddMatMulFoldNode(&item.graph, "malformed_null_perm_output", "Identity",
                    {"malformed_mm_null_perm"});
  item.fetch = {"identity", "malformed_output", "malformed_ctrl_tr_output",
                "malformed_null_perm_output"};

  GraphDef output;
  ArithmeticOptimizer optimizer;
  EnableOnlyFoldTransposeIntoMatMul(&optimizer);
  TF_ASSERT_OK(optimizer.Optimize(/*cluster=*/nullptr, item, &output));
  NodeMap node_map(&output);

  const NodeDef* folded =
      node_map.GetNode("ArithmeticOptimizer/FoldTransposeIntoMatMul_matmul");
  ASSERT_NE(folded, nullptr);
  ASSERT_EQ(folded->input_size(), 2);
  EXPECT_EQ(folded->input(0), "a");
  EXPECT_EQ(folded->input(1), "b");
  EXPECT_TRUE(folded->attr().at("transpose_a").b());

  const NodeDef* malformed_matmul = node_map.GetNode("malformed_matmul");
  ASSERT_NE(malformed_matmul, nullptr);
  ASSERT_EQ(malformed_matmul->input_size(), 2);
  EXPECT_EQ(malformed_matmul->input(0), "malformed_transpose_noperm");
  EXPECT_EQ(malformed_matmul->input(1), "^trans_a");

  const NodeDef* malformed_mm_ctrl_tr =
      node_map.GetNode("malformed_mm_ctrl_tr");
  ASSERT_NE(malformed_mm_ctrl_tr, nullptr);
  ASSERT_EQ(malformed_mm_ctrl_tr->input_size(), 2);
  EXPECT_EQ(malformed_mm_ctrl_tr->input(0), "malformed_transpose_ctrl");
  EXPECT_EQ(malformed_mm_ctrl_tr->input(1), "b");

  const NodeDef* malformed_mm_null_perm =
      node_map.GetNode("malformed_mm_null_perm");
  ASSERT_NE(malformed_mm_null_perm, nullptr);
  ASSERT_EQ(malformed_mm_null_perm->input_size(), 2);
  EXPECT_EQ(malformed_mm_null_perm->input(0), "malformed_transpose_null_perm");
  EXPECT_EQ(malformed_mm_null_perm->input(1), "b");
}

}  // namespace
}  // namespace grappler
}  // namespace tensorflow
