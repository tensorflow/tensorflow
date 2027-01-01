/* Copyright 2026 Google LLC.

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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "fp16.h"  // from @FP16
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/c/c_api_types.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/core/interpreter_builder.h"
#include "tensorflow/lite/core/kernels/register.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

namespace tflite {
namespace xnnpack {
namespace {

// Builds a [1, N] model:
//   sparse_fp16_weights -> DENSIFY -> DEQUANTIZE (f16 -> f32)
// If `consumers` is empty, the DEQUANTIZE output is the subgraph output.
// Otherwise, each consumer op takes (subgraph_input, dequantized_weights) and
// produces a subgraph output.
std::vector<char> BuildSparseUnpackModel(
    const std::vector<float>& weights_f32,
    const std::vector<BuiltinOperator>& consumers) {
  flatbuffers::FlatBufferBuilder builder;

  std::vector<uint16_t> weights_fp16;
  weights_fp16.reserve(weights_f32.size());
  for (float v : weights_f32) {
    weights_fp16.push_back(fp16_ieee_from_fp32_value(v));
  }

  const std::vector<flatbuffers::Offset<Buffer>> buffers = {
      CreateBuffer(builder, builder.CreateVector({})),
      CreateBuffer(builder,
                   builder.CreateVector(
                       reinterpret_cast<const uint8_t*>(weights_fp16.data()),
                       sizeof(uint16_t) * weights_fp16.size())),
  };

  const std::vector<int32_t> shape = {1,
                                      static_cast<int32_t>(weights_f32.size())};
  const std::vector<int32_t> traversal = {0, 1};
  const std::vector<flatbuffers::Offset<DimensionMetadata>> dim_metadata = {
      CreateDimensionMetadata(builder, DimensionType_DENSE, shape[0]),
      CreateDimensionMetadata(builder, DimensionType_DENSE, shape[1]),
  };
  const auto sparsity = CreateSparsityParameters(
      builder, builder.CreateVector(traversal), /*block_map=*/0,
      builder.CreateVector(dim_metadata));

  // Tensors: 0=sparse_fp16, 1=dense_fp16, 2=dequant_f32,
  //          3=runtime_input (if consumers non-empty), 4+i=consumer outputs.
  std::vector<flatbuffers::Offset<Tensor>> tensors = {
      CreateTensor(builder, builder.CreateVector(shape), TensorType_FLOAT16,
                   /*buffer=*/1, /*name=*/0, /*quantization=*/0,
                   /*is_variable=*/false, sparsity),
      CreateTensor(builder, builder.CreateVector(shape), TensorType_FLOAT16),
      CreateTensor(builder, builder.CreateVector(shape), TensorType_FLOAT32),
  };

  std::vector<flatbuffers::Offset<OperatorCode>> op_codes = {
      CreateOperatorCode(builder, BuiltinOperator_DENSIFY),
      CreateOperatorCode(builder, BuiltinOperator_DEQUANTIZE),
  };
  std::vector<flatbuffers::Offset<Operator>> ops = {
      CreateOperator(builder, /*opcode_index=*/0,
                     builder.CreateVector<int32_t>({0}),
                     builder.CreateVector<int32_t>({1})),
      CreateOperator(builder, /*opcode_index=*/1,
                     builder.CreateVector<int32_t>({1}),
                     builder.CreateVector<int32_t>({2})),
  };

  std::vector<int32_t> sg_inputs;
  std::vector<int32_t> sg_outputs;
  if (consumers.empty()) {
    sg_outputs.push_back(2);
  } else {
    constexpr int32_t kInputTensor = 3;
    tensors.push_back(
        CreateTensor(builder, builder.CreateVector(shape), TensorType_FLOAT32));
    sg_inputs.push_back(kInputTensor);
    for (BuiltinOperator op_code : consumers) {
      const uint32_t op_code_idx = static_cast<uint32_t>(op_codes.size());
      const int32_t out_tensor = static_cast<int32_t>(tensors.size());
      op_codes.push_back(CreateOperatorCode(builder, op_code));
      tensors.push_back(CreateTensor(builder, builder.CreateVector(shape),
                                     TensorType_FLOAT32));
      sg_outputs.push_back(out_tensor);
      if (op_code == BuiltinOperator_ADD) {
        ops.push_back(CreateOperator(
            builder, op_code_idx,
            builder.CreateVector<int32_t>({kInputTensor, 2}),
            builder.CreateVector<int32_t>({out_tensor}),
            BuiltinOptions_AddOptions, CreateAddOptions(builder).Union()));
      } else {
        ops.push_back(
            CreateOperator(builder, op_code_idx,
                           builder.CreateVector<int32_t>({kInputTensor, 2}),
                           builder.CreateVector<int32_t>({out_tensor})));
      }
    }
  }

  const auto subgraph = CreateSubGraph(
      builder, builder.CreateVector(tensors), builder.CreateVector(sg_inputs),
      builder.CreateVector(sg_outputs), builder.CreateVector(ops));
  builder.Finish(CreateModel(builder, TFLITE_SCHEMA_VERSION,
                             builder.CreateVector(op_codes),
                             builder.CreateVector(&subgraph, 1),
                             builder.CreateString("sparse_unpack_fallback"),
                             builder.CreateVector(buffers)));
  return std::vector<char>(builder.GetBufferPointer(),
                           builder.GetBufferPointer() + builder.GetSize());
}

// Minimal mock delegate that claims only ADD, modeling a prior delegate (e.g.
// LITERT_OPENGL) that rejects DENSIFY and DEQUANTIZE.
struct MockAddData {
  int lhs = -1;
  int rhs = -1;
  int out = -1;
};

TfLiteDelegate CreateMockPriorAddDelegate() {
  TfLiteDelegate delegate = TfLiteDelegateCreate();
  delegate.Prepare = [](TfLiteContext* context,
                        TfLiteDelegate* d) -> TfLiteStatus {
    TfLiteIntArray* plan = nullptr;
    if (context->GetExecutionPlan(context, &plan) != kTfLiteOk) {
      return kTfLiteError;
    }
    TfLiteIntArray* to_replace = TfLiteIntArrayCreate(plan->size);
    to_replace->size = 0;
    for (int i = 0; i < plan->size; ++i) {
      TfLiteNode* node = nullptr;
      TfLiteRegistration* reg = nullptr;
      if (context->GetNodeAndRegistration(context, plan->data[i], &node,
                                          &reg) == kTfLiteOk &&
          reg->builtin_code == kTfLiteBuiltinAdd) {
        to_replace->data[to_replace->size++] = plan->data[i];
      }
    }
    const TfLiteRegistration kReg = {
        /*init=*/[](TfLiteContext* ctx, const char* buf, size_t) -> void* {
          const auto* params =
              reinterpret_cast<const TfLiteDelegateParams*>(buf);
          auto* data = new MockAddData();
          TfLiteNode* n = nullptr;
          TfLiteRegistration* r = nullptr;
          if (params->nodes_to_replace->size == 1 &&
              ctx->GetNodeAndRegistration(ctx,
                                          params->nodes_to_replace->data[0], &n,
                                          &r) == kTfLiteOk) {
            data->lhs = n->inputs->data[0];
            data->rhs = n->inputs->data[1];
            data->out = n->outputs->data[0];
          }
          return data;
        },
        /*free=*/
        [](TfLiteContext*, void* buf) {
          delete static_cast<MockAddData*>(buf);
        },
        /*prepare=*/[](TfLiteContext*, TfLiteNode*) { return kTfLiteOk; },
        /*invoke=*/
        [](TfLiteContext* ctx, TfLiteNode* node) -> TfLiteStatus {
          const auto* data = static_cast<const MockAddData*>(node->user_data);
          const float* lhs = ctx->tensors[data->lhs].data.f;
          const float* rhs = ctx->tensors[data->rhs].data.f;
          float* out = ctx->tensors[data->out].data.f;
          const size_t n = ctx->tensors[data->out].bytes / sizeof(float);
          for (size_t i = 0; i < n; ++i) {
            out[i] = lhs[i] + rhs[i];
          }
          return kTfLiteOk;
        },
        /*profiling_string=*/nullptr,
        /*builtin_code=*/0,
        /*custom_name=*/"MockPriorAddDelegate",
        /*version=*/1,
    };
    const TfLiteStatus status = context->ReplaceNodeSubsetsWithDelegateKernels(
        context, kReg, to_replace, d);
    TfLiteIntArrayFree(to_replace);
    return status;
  };
  return delegate;
}

void RunAndCompare(const std::vector<char>& model_buf,
                   const std::vector<float>& input,
                   TfLiteDelegate* prior_delegate = nullptr,
                   bool expect_no_xnnpack_partition = true) {
  const Model* model = GetModel(model_buf.data());
  ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;

  std::unique_ptr<Interpreter> ref;
  ASSERT_EQ(InterpreterBuilder(model, resolver)(&ref), kTfLiteOk);
  ASSERT_EQ(ref->AllocateTensors(), kTfLiteOk);

  std::unique_ptr<TfLiteDelegate, decltype(&TfLiteXNNPackDelegateDelete)>
      xnnpack(TfLiteXNNPackDelegateCreate(nullptr),
              TfLiteXNNPackDelegateDelete);
  std::unique_ptr<Interpreter> delegated;
  ASSERT_EQ(InterpreterBuilder(model, resolver)(&delegated), kTfLiteOk);
  if (prior_delegate != nullptr) {
    ASSERT_EQ(delegated->ModifyGraphWithDelegate(prior_delegate), kTfLiteOk);
  }
  ASSERT_EQ(delegated->ModifyGraphWithDelegate(xnnpack.get()), kTfLiteOk);
  ASSERT_EQ(delegated->AllocateTensors(), kTfLiteOk);

  if (expect_no_xnnpack_partition) {
    for (int node_idx : delegated->execution_plan()) {
      const TfLiteRegistration& reg =
          delegated->node_and_registration(node_idx)->second;
      if (reg.custom_name != nullptr) {
        EXPECT_STRNE(reg.custom_name, "TfLiteXNNPackDelegate");
      }
    }
  }

  if (!input.empty()) {
    const size_t bytes = input.size() * sizeof(float);
    std::memcpy(ref->typed_input_tensor<float>(0), input.data(), bytes);
    std::memcpy(delegated->typed_input_tensor<float>(0), input.data(), bytes);
  }
  ASSERT_EQ(ref->Invoke(), kTfLiteOk);
  ASSERT_EQ(delegated->Invoke(), kTfLiteOk);

  for (size_t out_idx = 0; out_idx < ref->outputs().size(); ++out_idx) {
    const float* ref_out = ref->typed_output_tensor<float>(out_idx);
    const float* actual_out = delegated->typed_output_tensor<float>(out_idx);
    const size_t n = ref->output_tensor(out_idx)->bytes / sizeof(float);
    for (size_t i = 0; i < n; ++i) {
      EXPECT_NEAR(actual_out[i], ref_out[i], 1e-5f)
          << "output " << out_idx << " index " << i;
    }
  }
}

// Reproduces b/589604958: a prior delegate claims ADD and rejects DENSIFY +
// DEQUANTIZE, so fallback XNNPACK must keep DENSIFY undelegated.
TEST(StaticUnpackFallbackTest, DensifyDequantizeFeedingPriorDelegate) {
  const auto model = BuildSparseUnpackModel(
      /*weights_f32=*/{1.5f, -2.0f, 3.0f, 0.5f}, {BuiltinOperator_ADD});
  TfLiteDelegate prior_delegate = CreateMockPriorAddDelegate();
  RunAndCompare(model, /*input=*/{2.0f, 4.0f, -1.0f, 0.5f}, &prior_delegate);
}

// Pure-CPU repro: DENSIFY -> DEQUANTIZE feeding an unsupported builtin (POW).
TEST(StaticUnpackFallbackTest, DensifyDequantizeFeedingUnsupportedBuiltinOp) {
  const auto model = BuildSparseUnpackModel(
      /*weights_f32=*/{2.0f, 3.0f, 0.5f, 4.0f}, {BuiltinOperator_POW});
  RunAndCompare(model, /*input=*/{2.0f, 3.0f, 4.0f, 1.5f});
}

// Shared sparse weights feeding both undelegated POW and XNNPACK-delegated ADD.
TEST(StaticUnpackFallbackTest,
     DensifyDequantizeSharedBetweenDelegatedAndNonDelegatedOps) {
  const auto model = BuildSparseUnpackModel(
      /*weights_f32=*/{2.0f, 3.0f, 0.5f, 4.0f},
      {BuiltinOperator_POW, BuiltinOperator_ADD});
  RunAndCompare(model, /*input=*/{2.0f, 3.0f, 4.0f, 1.5f},
                /*prior_delegate=*/nullptr,
                /*expect_no_xnnpack_partition=*/false);
}

// Standalone DENSIFY -> DEQUANTIZE producing a subgraph output directly.
TEST(StaticUnpackFallbackTest, StandaloneDensifyDequantizeSubgraphOutput) {
  const auto model = BuildSparseUnpackModel(
      /*weights_f32=*/{1.5f, -2.5f, 3.25f, 4.0f}, /*consumers=*/{});
  RunAndCompare(model, /*input=*/{});
}

}  // namespace
}  // namespace xnnpack
}  // namespace tflite
