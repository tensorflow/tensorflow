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

// Tests that the XNNPACK delegate rejects nodes whose input or output list is
// shorter than the operator requires, instead of reading past the node's
// `TfLiteIntArray` and using the result as a tensor index.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/core/c/builtin_op_data.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"

namespace tflite {
namespace xnnpack {
namespace {

TfLiteStatus NoOpPrepare(TfLiteContext* context, TfLiteNode* node) {
  return kTfLiteOk;
}

TfLiteStatus NoOpInvoke(TfLiteContext* context, TfLiteNode* node) {
  return kTfLiteOk;
}

// Builds a single-node graph whose node has `num_inputs` inputs and
// `num_outputs` outputs, applies the XNNPACK delegate and checks that the node
// was left to the reference kernel.
void ExpectNotDelegated(int builtin_code, int num_inputs, int num_outputs,
                        void* builtin_data, uint32_t flags = 0) {
  Interpreter interpreter;
  constexpr int kNumTensors = 6;
  int first_tensor = -1;
  ASSERT_EQ(interpreter.AddTensors(kNumTensors, &first_tensor), kTfLiteOk);
  ASSERT_EQ(first_tensor, 0);
  for (int i = 0; i < kNumTensors; ++i) {
    ASSERT_EQ(interpreter.SetTensorParametersReadWrite(
                  i, kTfLiteFloat32, "", {4, 4}, TfLiteQuantization{}),
              kTfLiteOk);
  }

  std::vector<int> inputs;
  for (int i = 0; i < num_inputs; ++i) inputs.push_back(i);
  std::vector<int> outputs;
  for (int i = 0; i < num_outputs; ++i) outputs.push_back(kNumTensors - 1 - i);

  TfLiteRegistration registration = {};
  registration.builtin_code = builtin_code;
  registration.version = 1;
  registration.prepare = NoOpPrepare;
  registration.invoke = NoOpInvoke;

  ASSERT_EQ(interpreter.SetInputs({0}), kTfLiteOk);
  ASSERT_EQ(interpreter.SetOutputs({kNumTensors - 1}), kTfLiteOk);
  ASSERT_EQ(interpreter.AddNodeWithParameters(inputs, outputs, nullptr, 0,
                                              builtin_data, &registration),
            kTfLiteOk);

  TfLiteXNNPackDelegateOptions options = TfLiteXNNPackDelegateOptionsDefault();
  options.flags |= flags;
  std::unique_ptr<TfLiteDelegate, void (*)(TfLiteDelegate*)> delegate(
      TfLiteXNNPackDelegateCreate(&options), TfLiteXNNPackDelegateDelete);
  ASSERT_NE(delegate, nullptr);

  // The delegate must not claim the malformed node. Applying it may fail
  // outright (no node left to delegate), which is fine as long as nothing is
  // read out of bounds while deciding.
  if (interpreter.ModifyGraphWithDelegate(delegate.get()) != kTfLiteOk) return;
  for (int node_index : interpreter.execution_plan()) {
    const auto* node_and_registration =
        interpreter.node_and_registration(node_index);
    ASSERT_NE(node_and_registration, nullptr);
    const char* custom_name = node_and_registration->second.custom_name;
    if (custom_name != nullptr) {
      EXPECT_STRNE(custom_name, "TfLiteXNNPackDelegate");
    }
  }
}

template <typename T>
T* Params(const T& value) {
  T* params = static_cast<T*>(std::malloc(sizeof(T)));
  std::memcpy(params, &value, sizeof(T));
  return params;
}

TEST(NodeArity, BatchMatMulWithoutInputs) {
  ExpectNotDelegated(kTfLiteBuiltinBatchMatmul, /*num_inputs=*/0,
                     /*num_outputs=*/1, Params(TfLiteBatchMatMulParams{}));
}

TEST(NodeArity, BatchMatMulWithOneInput) {
  ExpectNotDelegated(kTfLiteBuiltinBatchMatmul, /*num_inputs=*/1,
                     /*num_outputs=*/1, Params(TfLiteBatchMatMulParams{}));
}

TEST(NodeArity, BatchMatMulWithoutOutputs) {
  ExpectNotDelegated(kTfLiteBuiltinBatchMatmul, /*num_inputs=*/2,
                     /*num_outputs=*/0, Params(TfLiteBatchMatMulParams{}));
}

TEST(NodeArity, SliceWithOneInput) {
  ExpectNotDelegated(kTfLiteBuiltinSlice, /*num_inputs=*/1, /*num_outputs=*/1,
                     nullptr);
}

TEST(NodeArity, StridedSliceWithTwoInputs) {
  ExpectNotDelegated(kTfLiteBuiltinStridedSlice, /*num_inputs=*/2,
                     /*num_outputs=*/1, Params(TfLiteStridedSliceParams{}));
}

TEST(NodeArity, AssignVariableWithOneInput) {
  ExpectNotDelegated(kTfLiteBuiltinAssignVariable, /*num_inputs=*/1,
                     /*num_outputs=*/0, nullptr,
                     TFLITE_XNNPACK_DELEGATE_FLAG_VARIABLE_OPERATORS);
}

TEST(NodeArity, ReadVariableWithoutInputs) {
  ExpectNotDelegated(kTfLiteBuiltinReadVariable, /*num_inputs=*/0,
                     /*num_outputs=*/1, nullptr,
                     TFLITE_XNNPACK_DELEGATE_FLAG_VARIABLE_OPERATORS);
}

TEST(NodeArity, VarHandleWithoutOutputs) {
  ExpectNotDelegated(kTfLiteBuiltinVarHandle, /*num_inputs=*/0,
                     /*num_outputs=*/0,
                     Params(TfLiteVarHandleParams{"container", "shared_name"}),
                     TFLITE_XNNPACK_DELEGATE_FLAG_VARIABLE_OPERATORS);
}

}  // namespace
}  // namespace xnnpack
}  // namespace tflite
