/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/delegates/xnnpack/odml_sdpa_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "flatbuffers/flexbuffers.h"
#include <gtest/gtest.h>
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/string.h"  // from @flatbuffers
#include "flatbuffers/util.h"  // from @flatbuffers
#include "tensorflow/compiler/mlir/lite/schema/schema_conversion_utils.h"
#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"
#include "tensorflow/lite/core/interpreter_builder.h"
#include "tensorflow/lite/core/kernels/register.h"
#include "tensorflow/lite/experimental/genai/genai_ops.h"
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

namespace tflite {
namespace xnnpack {

std::vector<int32_t> ODMLSDPATester::OutputShape() const {
  std::vector<int32_t> output_shape = QueryShape();
  return output_shape;
}

void ODMLSDPATester::Test(TfLiteDelegate* delegate) const {
  // Test for SDPA XNNPACK delegate vs TfLite Reference SDPA op.
  std::random_device random_device;
  auto rng = std::mt19937(random_device());
  auto input_rng =
      std::bind(std::uniform_real_distribution<float>(), std::ref(rng));

  std::vector<char> buffer = CreateTfLiteModel();
  const Model* model = GetModel(buffer.data());

  std::unique_ptr<Interpreter> delegate_interpreter;
  auto resolver =
      ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates();
  resolver.AddCustom("odml.scaled_dot_product_attention",
                     tflite::ops::custom::Register_SDPA());
  ASSERT_EQ(InterpreterBuilder(model, resolver)(&delegate_interpreter),
            kTfLiteOk);
  std::unique_ptr<Interpreter> default_interpreter;
  ASSERT_EQ(InterpreterBuilder(model, resolver)(&default_interpreter),
            kTfLiteOk);

  ASSERT_TRUE(delegate_interpreter);
  ASSERT_TRUE(default_interpreter);

  ASSERT_EQ(delegate_interpreter->inputs().size(), 4);
  ASSERT_EQ(default_interpreter->inputs().size(), 4);

  ASSERT_EQ(delegate_interpreter->outputs().size(), 1);
  ASSERT_EQ(default_interpreter->outputs().size(), 1);

  ASSERT_EQ(delegate_interpreter->AllocateTensors(), kTfLiteOk);
  ASSERT_EQ(default_interpreter->AllocateTensors(), kTfLiteOk);

  ASSERT_EQ(delegate_interpreter->ModifyGraphWithDelegate(delegate), kTfLiteOk);

  for (size_t i = 0; i < delegate_interpreter->inputs().size(); ++i) {
    const TfLiteTensor* delegate_input_tensor = delegate_interpreter->tensor(i);
    const size_t num_elts = NumElements(delegate_input_tensor);
    float* const delegate_input_data =
        delegate_interpreter->typed_input_tensor<float>(i);
    float* const default_input_data =
        default_interpreter->typed_input_tensor<float>(i);
    std::generate_n(delegate_input_data, num_elts, std::ref(input_rng));
    std::copy_n(delegate_input_data, num_elts, default_input_data);
  }

  ASSERT_EQ(delegate_interpreter->Invoke(), kTfLiteOk);
  ASSERT_EQ(default_interpreter->Invoke(), kTfLiteOk);

  float* delegate_output_data =
      delegate_interpreter->typed_output_tensor<float>(0);
  float* default_output_data =
      default_interpreter->typed_output_tensor<float>(0);
  const int32_t output_size =
      NumElements(delegate_interpreter->output_tensor(0));

  for (size_t i = 0; i < output_size; i++) {
    ASSERT_NEAR(default_output_data[i], delegate_output_data[i],
                std::numeric_limits<float>::epsilon() *
                    std::max(std::abs(default_output_data[i]) * 20.0f, 1.0f));
  }
}

std::vector<char> ODMLSDPATester::CreateTfLiteModel() const {
  if (!model_name_.empty() && model_name_ != kOdmlSdpaCustom) {
    const char kTestModelFolder[] =
        "tensorflow/lite/delegates/xnnpack/";
    const std::string test_model =
        kTestModelFolder + model_name_ + ".tflite.bin";
    std::string model_data;
    if (!flatbuffers::LoadFile(test_model.c_str(), /*binary=*/true,
                               &model_data)) {
      ADD_FAILURE() << "file not loaded: " << test_model;
    }
    return std::vector<char>(model_data.begin(), model_data.end());
  } else {
    flatbuffers::FlatBufferBuilder builder;
    flatbuffers::Offset<OperatorCode> operator_code = CreateOperatorCode(
        builder, BuiltinOperator_CUSTOM,
        builder.CreateString("odml.scaled_dot_product_attention"));

    const std::array<flatbuffers::Offset<Buffer>, 1> buffers{{
        CreateBuffer(builder, builder.CreateVector({})),
    }};

    const std::array<flatbuffers::Offset<Tensor>, 5> tensors{{
        CreateTensor(builder,
                     builder.CreateVector<int32_t>(QueryShape().data(),
                                                   QueryShape().size()),
                     TensorType_FLOAT32),
        CreateTensor(
            builder,
            builder.CreateVector<int32_t>(KeyShape().data(), KeyShape().size()),
            TensorType_FLOAT32),
        CreateTensor(builder,
                     builder.CreateVector<int32_t>(ValueShape().data(),
                                                   ValueShape().size()),
                     TensorType_FLOAT32),
        CreateTensor(builder,
                     builder.CreateVector<int32_t>(MaskShape().data(),
                                                   MaskShape().size()),
                     TensorType_FLOAT32),
        CreateTensor(builder,
                     builder.CreateVector<int32_t>(OutputShape().data(),
                                                   OutputShape().size()),
                     TensorType_FLOAT32),
    }};

    auto fbb = std::make_unique<flexbuffers::Builder>();
    float scale = 1 / sqrt(QueryShape().data()[QueryShape().size() - 1]);
    fbb->Map([&]() { fbb->Float("scale", scale); });
    fbb->Finish();

    const std::array<int32_t, 4> op_inputs{{0, 1, 2, 3}};
    const std::array<int32_t, 1> op_outputs{{4}};
    flatbuffers::Offset<Operator> op = CreateOperator(
        builder, /*opcode_index=*/0,
        builder.CreateVector<int32_t>(op_inputs.data(), op_inputs.size()),
        builder.CreateVector<int32_t>(op_outputs.data(), op_outputs.size()),
        tflite::BuiltinOptions_NONE, 0,
        builder.CreateVector<uint8_t>(
            reinterpret_cast<const uint8_t*>(fbb->GetBuffer().data()),
            fbb->GetSize()));

    const std::array<int32_t, 4> subgraph_inputs{{0, 1, 2, 3}};
    const std::array<int32_t, 1> subgraph_outputs{{4}};
    flatbuffers::Offset<SubGraph> subgraph = CreateSubGraph(
        builder, builder.CreateVector(tensors.data(), tensors.size()),
        builder.CreateVector<int32_t>(subgraph_inputs.data(),
                                      subgraph_inputs.size()),
        builder.CreateVector<int32_t>(subgraph_outputs.data(),
                                      subgraph_outputs.size()),
        builder.CreateVector(&op, 1));

    flatbuffers::Offset<flatbuffers::String> description =
        builder.CreateString("ODML SDPA model");

    flatbuffers::Offset<Model> model_buffer = CreateModel(
        builder, TFLITE_SCHEMA_VERSION, builder.CreateVector(&operator_code, 1),
        builder.CreateVector(&subgraph, 1), description,
        builder.CreateVector(buffers.data(), buffers.size()));

    builder.Finish(model_buffer);

    return std::vector<char>(builder.GetBufferPointer(),
                             builder.GetBufferPointer() + builder.GetSize());
  }
}

int32_t ODMLSDPATester::ComputeSize(const std::vector<int32_t>& shape) {
  return std::accumulate(shape.cbegin(), shape.cend(), 1,
                         std::multiplies<int32_t>());
}

namespace {

TensorType ToSchemaTensorType(TfLiteType type) {
  switch (type) {
    case kTfLiteFloat32:
      return TensorType_FLOAT32;
    case kTfLiteInt32:
      return TensorType_INT32;
    case kTfLiteInt64:
      return TensorType_INT64;
    case kTfLiteBool:
      return TensorType_BOOL;
    case kTfLiteInt8:
      return TensorType_INT8;
    default:
      ADD_FAILURE() << "Unsupported test tensor type: " << type;
      return TensorType_FLOAT32;
  }
}

TfLiteRegistration* RegisterFailIfNotDelegatedSdpa() {
  static TfLiteRegistration reg = {
      /*init=*/nullptr,
      /*free=*/nullptr,
      /*prepare=*/
      [](TfLiteContext* context, TfLiteNode* node) -> TfLiteStatus {
        return kTfLiteOk;
      },
      /*invoke=*/
      [](TfLiteContext* context, TfLiteNode* node) -> TfLiteStatus {
        ADD_FAILURE() << "Dynamic SDPA op was not delegated to XNNPACK!";
        return kTfLiteError;
      },
      /*profiling_string=*/nullptr,
      /*builtin_code=*/0,
      /*custom_name=*/"odml.scaled_dot_product_attention",
      /*version=*/1,
  };
  return &reg;
}

TfLiteRegistration* RegisterFailIfNotDelegatedSdpaTransposed() {
  static TfLiteRegistration reg = {
      /*init=*/nullptr,
      /*free=*/nullptr,
      /*prepare=*/
      [](TfLiteContext* context, TfLiteNode* node) -> TfLiteStatus {
        return kTfLiteOk;
      },
      /*invoke=*/
      [](TfLiteContext* context, TfLiteNode* node) -> TfLiteStatus {
        ADD_FAILURE()
            << "Dynamic SDPA transposed op was not delegated to XNNPACK!";
        return kTfLiteError;
      },
      /*profiling_string=*/nullptr,
      /*builtin_code=*/0,
      /*custom_name=*/"odml.sdpa_transposed",
      /*version=*/1,
  };
  return &reg;
}

constexpr float kReferenceBoolMaskFillValue = -10000.0f;

// Reference CPU SDPA over the active prefix [0, s_active) only, never reading
// indices >= s_active in K, V, or mask.
std::vector<float> ReferenceDynamicSdpa(
    const float* q, const float* k, const float* v, const float* float_mask,
    const uint8_t* bool_mask, DynamicSDPATester::Layout layout,
    const std::vector<int32_t>& q_shape, const std::vector<int32_t>& k_shape,
    const std::vector<int32_t>& mask_shape, size_t s_active, float scale,
    bool has_logit_cap, float logit_cap) {
  const bool is_transposed = (layout == DynamicSDPATester::Layout::kTransposed);
  const size_t batch = static_cast<size_t>(q_shape[0]);
  const size_t t_len =
      static_cast<size_t>(is_transposed ? q_shape[2] : q_shape[1]);
  const size_t q_heads =
      static_cast<size_t>(is_transposed ? q_shape[1] : q_shape[2]);
  const size_t head_dim = static_cast<size_t>(q_shape[3]);
  const size_t s_max =
      static_cast<size_t>(is_transposed ? k_shape[2] : k_shape[1]);
  const size_t kv_heads =
      static_cast<size_t>(is_transposed ? k_shape[1] : k_shape[2]);
  const size_t heads_per_group = q_heads / kv_heads;

  // Broadcast mask dims right-aligned against [B, N_q, T, S_max].
  std::array<size_t, 4> mask_dims = {1, 1, 1, 1};
  std::array<size_t, 4> mask_strides = {0, 0, 0, 0};
  const bool has_mask = (float_mask != nullptr || bool_mask != nullptr);
  if (has_mask) {
    const size_t rank = mask_shape.size();
    for (size_t d = 0; d < rank; ++d) {
      mask_dims[4 - rank + d] = static_cast<size_t>(mask_shape[d]);
    }
    size_t stride = 1;
    for (int d = 3; d >= 0; --d) {
      mask_strides[d] = (mask_dims[d] == 1) ? 0 : stride;
      stride *= mask_dims[d];
    }
  }

  std::vector<float> out(batch * t_len * q_heads * head_dim, 0.0f);
  std::vector<double> logits(s_active);
  std::vector<double> probs(s_active);

  for (size_t b = 0; b < batch; ++b) {
    for (size_t t = 0; t < t_len; ++t) {
      for (size_t qh = 0; qh < q_heads; ++qh) {
        const size_t kvh = qh / heads_per_group;
        const float* q_vec =
            is_transposed ? (q + (((b * q_heads + qh) * t_len + t) * head_dim))
                          : (q + (((b * t_len + t) * q_heads + qh) * head_dim));

        double max_logit = -std::numeric_limits<double>::infinity();
        for (size_t s = 0; s < s_active; ++s) {
          const float* k_vec =
              is_transposed
                  ? (k + (((b * kv_heads + kvh) * s_max + s) * head_dim))
                  : (k + (((b * s_max + s) * kv_heads + kvh) * head_dim));
          double dot = 0.0;
          for (size_t d = 0; d < head_dim; ++d) {
            dot += static_cast<double>(q_vec[d]) * static_cast<double>(scale) *
                   static_cast<double>(k_vec[d]);
          }
          if (has_logit_cap) {
            dot = static_cast<double>(logit_cap) *
                  std::tanh(dot / static_cast<double>(logit_cap));
          }
          if (has_mask) {
            const size_t mask_idx = b * mask_strides[0] + qh * mask_strides[1] +
                                    t * mask_strides[2] + s * mask_strides[3];
            if (bool_mask != nullptr) {
              dot += (bool_mask[mask_idx] != 0)
                         ? 0.0
                         : static_cast<double>(kReferenceBoolMaskFillValue);
            } else {
              dot += static_cast<double>(float_mask[mask_idx]);
            }
          }
          logits[s] = dot;
          max_logit = std::max(max_logit, dot);
        }

        double denom = 0.0;
        for (size_t s = 0; s < s_active; ++s) {
          probs[s] = std::exp(logits[s] - max_logit);
          denom += probs[s];
        }
        for (size_t s = 0; s < s_active; ++s) {
          probs[s] /= denom;
        }

        float* out_vec =
            is_transposed
                ? (out.data() + (((b * q_heads + qh) * t_len + t) * head_dim))
                : (out.data() + (((b * t_len + t) * q_heads + qh) * head_dim));
        for (size_t d = 0; d < head_dim; ++d) {
          double acc = 0.0;
          for (size_t s = 0; s < s_active; ++s) {
            const float v_val =
                is_transposed
                    ? v[(((b * kv_heads + kvh) * head_dim + d) * s_max + s)]
                    : v[(((b * s_max + s) * kv_heads + kvh) * head_dim + d)];
            acc += probs[s] * static_cast<double>(v_val);
          }
          out_vec[d] = static_cast<float>(acc);
        }
      }
    }
  }
  return out;
}

void FillActivePrefixAndPoisonTailK(float* data,
                                    DynamicSDPATester::Layout layout,
                                    const std::vector<int32_t>& shape,
                                    size_t s_active, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  if (layout == DynamicSDPATester::Layout::kSeqMajor) {
    const size_t batch = static_cast<size_t>(shape[0]);
    const size_t s_max = static_cast<size_t>(shape[1]);
    const size_t kv_heads = static_cast<size_t>(shape[2]);
    const size_t head_dim = static_cast<size_t>(shape[3]);
    const size_t inner = kv_heads * head_dim;
    for (size_t b = 0; b < batch; ++b) {
      for (size_t s = 0; s < s_max; ++s) {
        float* dst = data + (b * s_max + s) * inner;
        if (s < s_active) {
          for (size_t i = 0; i < inner; ++i) {
            dst[i] = dist(rng);
          }
        } else {
          std::fill_n(dst, inner, nan_val);
        }
      }
    }
    return;
  }
  // Transposed K: [B, N_kv, S_max, H].
  const size_t outer =
      static_cast<size_t>(shape[0]) * static_cast<size_t>(shape[1]);
  const size_t s_max = static_cast<size_t>(shape[2]);
  const size_t head_dim = static_cast<size_t>(shape[3]);
  for (size_t o = 0; o < outer; ++o) {
    for (size_t s = 0; s < s_max; ++s) {
      float* dst = data + (o * s_max + s) * head_dim;
      if (s < s_active) {
        for (size_t d = 0; d < head_dim; ++d) {
          dst[d] = dist(rng);
        }
      } else {
        std::fill_n(dst, head_dim, nan_val);
      }
    }
  }
}

void FillActivePrefixAndPoisonTailV(float* data,
                                    DynamicSDPATester::Layout layout,
                                    const std::vector<int32_t>& shape,
                                    size_t s_active, std::mt19937& rng) {
  if (layout == DynamicSDPATester::Layout::kSeqMajor) {
    FillActivePrefixAndPoisonTailK(data, layout, shape, s_active, rng);
    return;
  }
  // Transposed V: [B, N_kv, H, S_max].
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  const size_t outer = static_cast<size_t>(shape[0]) *
                       static_cast<size_t>(shape[1]) *
                       static_cast<size_t>(shape[2]);
  const size_t s_max = static_cast<size_t>(shape[3]);
  for (size_t o = 0; o < outer; ++o) {
    float* row = data + o * s_max;
    for (size_t s = 0; s < s_max; ++s) {
      row[s] = (s < s_active) ? dist(rng) : nan_val;
    }
  }
}

void FillActivePrefixAndPoisonTailMask(float* data,
                                       const std::vector<int32_t>& shape,
                                       size_t s_active, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-2.0f, 0.0f);
  const size_t s_max = static_cast<size_t>(shape.back());
  size_t outer = 1;
  for (size_t d = 0; d + 1 < shape.size(); ++d) {
    outer *= static_cast<size_t>(shape[d]);
  }
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  for (size_t r = 0; r < outer; ++r) {
    float* row = data + r * s_max;
    for (size_t s = 0; s < s_max; ++s) {
      row[s] = (s < s_active) ? dist(rng) : nan_val;
    }
  }
}

void FillActivePrefixAndPoisonTailBoolMask(uint8_t* data,
                                           const std::vector<int32_t>& shape,
                                           size_t s_active) {
  const size_t s_max = static_cast<size_t>(shape.back());
  size_t outer = 1;
  for (size_t d = 0; d + 1 < shape.size(); ++d) {
    outer *= static_cast<size_t>(shape[d]);
  }
  for (size_t r = 0; r < outer; ++r) {
    uint8_t* row = data + r * s_max;
    for (size_t s = 0; s < s_max; ++s) {
      if (s < s_active) {
        // Ensure at least index 0 is attended so softmax is well-defined, while
        // mixing attended (true) and masked-out (false) positions.
        row[s] = (s == 0 || ((r + s) % 3 != 2)) ? 1 : 0;
      } else {
        // Set inactive tail positions to true so reading past s_active would
        // attend to NaN-poisoned K/V slots and immediately fail the test.
        row[s] = 1;
      }
    }
  }
}

void WriteParamTensor(TfLiteTensor* param_tensor, int64_t active_tokens) {
  const int64_t num_elts = NumElements(param_tensor);
  ASSERT_GE(num_elts, 1);
  if (param_tensor->type == kTfLiteInt32) {
    int32_t* dst = param_tensor->data.i32;
    if (num_elts >= 2) {
      // Put a decoy value at index 0 to verify index 1 is read for multi-elem
      // param tensors (e.g., [1, 1, 1, 7]).
      std::fill_n(dst, num_elts, int32_t{999});
      dst[1] = static_cast<int32_t>(active_tokens);
    } else {
      dst[0] = static_cast<int32_t>(active_tokens);
    }
  } else if (param_tensor->type == kTfLiteInt64) {
    int64_t* dst = param_tensor->data.i64;
    if (num_elts >= 2) {
      std::fill_n(dst, num_elts, int64_t{999});
      dst[1] = active_tokens;
    } else {
      dst[0] = active_tokens;
    }
  } else {
    FAIL() << "Unexpected param tensor type: " << param_tensor->type;
  }
}

}  // namespace

std::vector<char> DynamicSDPATester::CreateTfLiteModel() const {
  flatbuffers::FlatBufferBuilder builder;
  const char* op_name = (layout_ == Layout::kTransposed)
                            ? "odml.sdpa_transposed"
                            : "odml.scaled_dot_product_attention";

  std::vector<flatbuffers::Offset<OperatorCode>> operator_codes;
  if (op_kind_ == OpKind::kStablehloComposite) {
    operator_codes.push_back(
        CreateOperatorCode(builder, BuiltinOperator_STABLEHLO_COMPOSITE));
  } else {
    operator_codes.push_back(CreateOperatorCode(builder, BuiltinOperator_CUSTOM,
                                                builder.CreateString(op_name)));
  }
  if (surround_with_add_ops_) {
    operator_codes.push_back(CreateOperatorCode(builder, BuiltinOperator_ADD));
  }

  std::vector<flatbuffers::Offset<Buffer>> buffers;
  buffers.push_back(CreateBuffer(builder, builder.CreateVector({})));
  uint32_t bias_buffer_idx = 0;
  if (surround_with_add_ops_) {
    const float bias_val = 0.25f;
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(&bias_val);
    bias_buffer_idx = static_cast<uint32_t>(buffers.size());
    buffers.push_back(CreateBuffer(
        builder, builder.CreateVector<uint8_t>(raw, sizeof(float))));
  }

  const TensorType qkv_schema_type = ToSchemaTensorType(qkv_type_);
  const TensorType mask_schema_type = ToSchemaTensorType(mask_type_);
  const TensorType param_schema_type = ToSchemaTensorType(param_type_);

  std::vector<flatbuffers::Offset<Tensor>> tensors;
  auto add_tensor = [&](const std::vector<int32_t>& shape, TensorType type,
                        uint32_t buffer_idx = 0,
                        bool with_dummy_quant = false) -> int32_t {
    const int32_t idx = static_cast<int32_t>(tensors.size());
    flatbuffers::Offset<QuantizationParameters> quant = 0;
    if (with_dummy_quant) {
      quant = CreateQuantizationParameters(builder, /*min=*/0, /*max=*/0,
                                           builder.CreateVector<float>({1.0f}),
                                           builder.CreateVector<int64_t>({0}));
    }
    tensors.push_back(CreateTensor(
        builder, builder.CreateVector<int32_t>(shape), type, buffer_idx,
        /*name=*/0, quant));
    return idx;
  };

  const int32_t q_in_idx = add_tensor(query_shape_, qkv_schema_type);
  const int32_t k_idx = add_tensor(key_shape_, qkv_schema_type);
  const int32_t v_idx = add_tensor(value_shape_, qkv_schema_type);

  std::vector<int32_t> subgraph_inputs = {q_in_idx, k_idx, v_idx};
  int32_t mask_idx = kTfLiteOptionalTensor;
  if (mask_shape_.has_value()) {
    mask_idx = add_tensor(*mask_shape_, mask_schema_type);
    subgraph_inputs.push_back(mask_idx);
  }
  int32_t param_idx = kTfLiteOptionalTensor;
  if (with_param_) {
    param_idx = add_tensor(param_shape_, param_schema_type,
                           /*buffer_idx=*/0, quantize_param_);
    subgraph_inputs.push_back(param_idx);
  }

  int32_t sdpa_q_idx = q_in_idx;
  int32_t sdpa_out_idx = add_tensor(query_shape_, qkv_schema_type);
  int32_t final_out_idx = sdpa_out_idx;
  int32_t bias_idx = -1;

  std::vector<flatbuffers::Offset<Operator>> operators;
  if (surround_with_add_ops_) {
    bias_idx = add_tensor({1}, TensorType_FLOAT32, bias_buffer_idx);
    sdpa_q_idx = add_tensor(query_shape_, qkv_schema_type);
    final_out_idx = add_tensor(query_shape_, qkv_schema_type);

    auto add_opts = CreateAddOptions(builder, ActivationFunctionType_NONE);
    operators.push_back(
        CreateOperator(builder, /*opcode_index=*/1,
                       builder.CreateVector<int32_t>({q_in_idx, bias_idx}),
                       builder.CreateVector<int32_t>({sdpa_q_idx}),
                       BuiltinOptions_AddOptions, add_opts.Union()));
  }

  std::vector<int32_t> sdpa_inputs = {sdpa_q_idx, k_idx, v_idx};
  if (mask_shape_.has_value()) {
    sdpa_inputs.push_back(mask_idx);
    if (with_param_) {
      sdpa_inputs.push_back(param_idx);
    }
  } else if (optional_null_mask_) {
    sdpa_inputs.push_back(kTfLiteOptionalTensor);
    if (with_param_) {
      sdpa_inputs.push_back(param_idx);
    }
  } else if (with_param_) {
    sdpa_inputs.push_back(param_idx);
  }

  std::vector<uint8_t> attr_buf;
  if (!empty_attributes_) {
    flexbuffers::Builder fbb;
    fbb.Map([&]() {
      if (scale_.has_value()) {
        if (scale_as_double_) {
          fbb.Double("scale", static_cast<double>(*scale_));
        } else {
          fbb.Float("scale", *scale_);
        }
      }
      if (logit_cap_.has_value()) {
        fbb.Float("logit_cap", *logit_cap_);
      }
      if (softcap_.has_value()) {
        fbb.Float("softcap", *softcap_);
      }
      if (k_ts_idx_.has_value()) {
        fbb.Int("k_ts_idx", *k_ts_idx_);
      }
      if (v_ts_idx_.has_value()) {
        fbb.Int("v_ts_idx", *v_ts_idx_);
      }
    });
    fbb.Finish();
    attr_buf = fbb.GetBuffer();
  }

  if (op_kind_ == OpKind::kStablehloComposite) {
    auto composite_options = CreateStableHLOCompositeOptionsDirect(
        builder, op_name,
        /*decomposition_subgraph_index=*/1, &attr_buf);
    operators.push_back(CreateOperator(
        builder, /*opcode_index=*/0, builder.CreateVector<int32_t>(sdpa_inputs),
        builder.CreateVector<int32_t>({sdpa_out_idx}), BuiltinOptions_NONE, 0,
        /*custom_options=*/0, CustomOptionsFormat_FLEXBUFFERS,
        /*mutating_variable_inputs=*/0, /*intermediates=*/0,
        /*large_custom_options_offset=*/0, /*large_custom_options_size=*/0,
        BuiltinOptions2_StableHLOCompositeOptions, composite_options.Union()));
  } else {
    operators.push_back(CreateOperator(
        builder, /*opcode_index=*/0, builder.CreateVector<int32_t>(sdpa_inputs),
        builder.CreateVector<int32_t>({sdpa_out_idx}), BuiltinOptions_NONE, 0,
        builder.CreateVector<uint8_t>(attr_buf)));
  }

  if (surround_with_add_ops_) {
    auto add_opts = CreateAddOptions(builder, ActivationFunctionType_NONE);
    operators.push_back(
        CreateOperator(builder, /*opcode_index=*/1,
                       builder.CreateVector<int32_t>({sdpa_out_idx, bias_idx}),
                       builder.CreateVector<int32_t>({final_out_idx}),
                       BuiltinOptions_AddOptions, add_opts.Union()));
  }

  std::vector<flatbuffers::Offset<SubGraph>> subgraphs;
  subgraphs.push_back(
      CreateSubGraph(builder, builder.CreateVector(tensors),
                     builder.CreateVector<int32_t>(subgraph_inputs),
                     builder.CreateVector<int32_t>({final_out_idx}),
                     builder.CreateVector(operators)));

  if (op_kind_ == OpKind::kStablehloComposite) {
    // Minimal dummy decomposition subgraph (index 1); XNNPACK delegates the
    // composite node directly and never executes it.
    std::vector<flatbuffers::Offset<Tensor>> decomp_tensors;
    std::vector<int32_t> decomp_inputs;
    auto add_decomp_tensor = [&](const std::vector<int32_t>& shape,
                                 TensorType type) -> int32_t {
      const int32_t idx = static_cast<int32_t>(decomp_tensors.size());
      decomp_tensors.push_back(
          CreateTensor(builder, builder.CreateVector<int32_t>(shape), type));
      return idx;
    };
    decomp_inputs.push_back(add_decomp_tensor(query_shape_, qkv_schema_type));
    decomp_inputs.push_back(add_decomp_tensor(key_shape_, qkv_schema_type));
    decomp_inputs.push_back(add_decomp_tensor(value_shape_, qkv_schema_type));
    if (mask_shape_.has_value()) {
      decomp_inputs.push_back(
          add_decomp_tensor(*mask_shape_, mask_schema_type));
    } else if (optional_null_mask_) {
      // STABLEHLO_COMPOSITE Prepare() requires the decomposition subgraph to
      // have the same input count as the composite node.
      decomp_inputs.push_back(add_decomp_tensor({1}, TensorType_FLOAT32));
    }
    if (with_param_) {
      decomp_inputs.push_back(
          add_decomp_tensor(param_shape_, param_schema_type));
    }
    const int32_t decomp_out = add_decomp_tensor(query_shape_, qkv_schema_type);
    subgraphs.push_back(CreateSubGraph(
        builder, builder.CreateVector(decomp_tensors),
        builder.CreateVector<int32_t>(decomp_inputs),
        builder.CreateVector<int32_t>({decomp_out}),
        builder.CreateVector<flatbuffers::Offset<Operator>>({})));
  }

  flatbuffers::Offset<Model> model_buffer = CreateModel(
      builder, TFLITE_SCHEMA_VERSION, builder.CreateVector(operator_codes),
      builder.CreateVector(subgraphs), builder.CreateString("Dynamic SDPA"),
      builder.CreateVector(buffers));
  builder.Finish(model_buffer);
  return std::vector<char>(builder.GetBufferPointer(),
                           builder.GetBufferPointer() + builder.GetSize());
}

void DynamicSDPATester::Test(TfLiteDelegate* delegate) const {
  std::vector<char> buffer = CreateTfLiteModel();
  const Model* model = GetModel(buffer.data());

  auto resolver =
      ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates();
  resolver.AddCustom("odml.scaled_dot_product_attention",
                     RegisterFailIfNotDelegatedSdpa());
  resolver.AddCustom("odml.sdpa_transposed",
                     RegisterFailIfNotDelegatedSdpaTransposed());

  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(model, resolver)(&interpreter), kTfLiteOk);
  ASSERT_TRUE(interpreter);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate), kTfLiteOk);

  // Confirm all ops in the execution plan were delegated to XNNPACK.
  ASSERT_FALSE(interpreter->execution_plan().empty());
  if (!surround_with_add_ops_ || !with_param_) {
    // Static SDPA (no param) is inlined into the main XNNPACK partition even
    // when surrounded by ADD ops.
    ASSERT_EQ(interpreter->execution_plan().size(), 1);
  }
  for (int node_idx : interpreter->execution_plan()) {
    const auto* node_and_reg = interpreter->node_and_registration(node_idx);
    ASSERT_NE(node_and_reg, nullptr);
    ASSERT_NE(node_and_reg->second.custom_name, nullptr);
    ASSERT_STREQ(node_and_reg->second.custom_name, "TfLiteXNNPackDelegate");
  }

  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> q_dist(-1.0f, 1.0f);

  const float default_scale =
      (layout_ == Layout::kTransposed)
          ? 1.0f
          : (1.0f / std::sqrt(static_cast<float>(query_shape_[3])));
  const float effective_scale = scale_.value_or(default_scale);
  const std::optional<float> effective_cap_opt =
      logit_cap_.has_value() ? logit_cap_ : softcap_;
  const bool has_cap =
      effective_cap_opt.has_value() && *effective_cap_opt > 0.0f;
  const float effective_cap = effective_cap_opt.value_or(0.0f);
  const size_t s_max = static_cast<size_t>(
      layout_ == Layout::kTransposed ? key_shape_[2] : key_shape_[1]);
  const int mask_input_pos = mask_shape_.has_value() ? 3 : -1;
  const int param_input_pos =
      with_param_ ? (mask_shape_.has_value() ? 4 : 3) : -1;
  const std::vector<int64_t> steps =
      with_param_ ? active_token_steps_
                  : std::vector<int64_t>{static_cast<int64_t>(s_max)};

  for (int64_t raw_active_tokens : steps) {
    const size_t expected_s_active =
        (raw_active_tokens > 0)
            ? std::min<size_t>(static_cast<size_t>(raw_active_tokens), s_max)
            : s_max;

    float* q_data = interpreter->typed_input_tensor<float>(0);
    const size_t q_elts =
        static_cast<size_t>(ODMLSDPATester::ComputeSize(query_shape_));
    for (size_t i = 0; i < q_elts; ++i) {
      q_data[i] = q_dist(rng);
    }

    float* k_data = interpreter->typed_input_tensor<float>(1);
    float* v_data = interpreter->typed_input_tensor<float>(2);
    FillActivePrefixAndPoisonTailK(k_data, layout_, key_shape_,
                                   expected_s_active, rng);
    FillActivePrefixAndPoisonTailV(v_data, layout_, value_shape_,
                                   expected_s_active, rng);

    const float* float_mask_ptr = nullptr;
    const uint8_t* bool_mask_ptr = nullptr;
    if (mask_input_pos >= 0) {
      if (mask_type_ == kTfLiteBool) {
        uint8_t* mask_data = reinterpret_cast<uint8_t*>(
            interpreter->input_tensor(mask_input_pos)->data.raw);
        FillActivePrefixAndPoisonTailBoolMask(mask_data, *mask_shape_,
                                              expected_s_active);
        bool_mask_ptr = mask_data;
      } else {
        float* mask_data =
            interpreter->typed_input_tensor<float>(mask_input_pos);
        FillActivePrefixAndPoisonTailMask(mask_data, *mask_shape_,
                                          expected_s_active, rng);
        float_mask_ptr = mask_data;
      }
    }

    if (param_input_pos >= 0) {
      WriteParamTensor(interpreter->input_tensor(param_input_pos),
                       raw_active_tokens);
    }

    ASSERT_EQ(interpreter->Invoke(), kTfLiteOk)
        << "Invoke failed for active_tokens=" << raw_active_tokens;

    std::vector<float> ref_q(q_data, q_data + q_elts);
    if (surround_with_add_ops_) {
      for (float& x : ref_q) x += 0.25f;
    }
    std::vector<float> expected = ReferenceDynamicSdpa(
        ref_q.data(), k_data, v_data, float_mask_ptr, bool_mask_ptr, layout_,
        query_shape_, key_shape_, mask_shape_.value_or(std::vector<int32_t>{}),
        expected_s_active, effective_scale, has_cap, effective_cap);
    if (surround_with_add_ops_) {
      for (float& x : expected) x += 0.25f;
    }

    const float* actual = interpreter->typed_output_tensor<float>(0);
    ASSERT_EQ(NumElements(interpreter->output_tensor(0)),
              static_cast<int64_t>(expected.size()));
    for (size_t i = 0; i < expected.size(); ++i) {
      ASSERT_TRUE(std::isfinite(actual[i]))
          << "Non-finite output at index " << i
          << " for active_tokens=" << raw_active_tokens;
      ASSERT_NEAR(expected[i], actual[i],
                  std::max(1e-4f, std::abs(expected[i]) * 1e-4f))
          << "Mismatch at index " << i
          << " for active_tokens=" << raw_active_tokens;
    }
  }
}

void DynamicSDPATester::ExpectDelegationRejected(
    TfLiteDelegate* delegate) const {
  std::vector<char> buffer = CreateTfLiteModel();
  const Model* model = GetModel(buffer.data());

  auto resolver =
      ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates();
  resolver.AddCustom("odml.scaled_dot_product_attention",
                     RegisterFailIfNotDelegatedSdpa());
  resolver.AddCustom("odml.sdpa_transposed",
                     RegisterFailIfNotDelegatedSdpaTransposed());

  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(model, resolver)(&interpreter), kTfLiteOk);
  ASSERT_TRUE(interpreter);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  const TfLiteStatus status = interpreter->ModifyGraphWithDelegate(delegate);
  if (status == kTfLiteOk) {
    // In non-test-mode builds, unsupported nodes fall back cleanly without
    // being replaced by the delegate.
    ASSERT_EQ(interpreter->execution_plan().size(), 1);
    const auto* node_and_reg =
        interpreter->node_and_registration(interpreter->execution_plan()[0]);
    ASSERT_NE(node_and_reg, nullptr);
    EXPECT_EQ(node_and_reg->first.delegate, nullptr);
  } else {
    // In XNNPACK_DELEGATE_TEST_MODE builds, unsupported nodes fail delegation.
    EXPECT_EQ(status, kTfLiteDelegateError);
  }
}

void DynamicSDPATester::TestResizeTransitions(TfLiteDelegate* delegate) const {
  std::vector<char> buffer = CreateTfLiteModel();
  const Model* model = GetModel(buffer.data());

  auto resolver =
      ::tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates();
  resolver.AddCustom("odml.scaled_dot_product_attention",
                     RegisterFailIfNotDelegatedSdpa());
  resolver.AddCustom("odml.sdpa_transposed",
                     RegisterFailIfNotDelegatedSdpaTransposed());

  std::unique_ptr<Interpreter> interpreter;
  ASSERT_EQ(InterpreterBuilder(model, resolver)(&interpreter), kTfLiteOk);
  ASSERT_TRUE(interpreter);
  ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
  ASSERT_EQ(interpreter->ModifyGraphWithDelegate(delegate), kTfLiteOk);
  ASSERT_EQ(interpreter->execution_plan().size(), 1);

  std::mt19937 rng(67890);
  std::uniform_real_distribution<float> q_dist(-1.0f, 1.0f);

  struct ResizeStep {
    std::vector<int32_t> q_shape;
    std::vector<int32_t> k_shape;
    std::vector<int32_t> v_shape;
    std::vector<int32_t> mask_shape;
    int64_t active_tokens;
  };
  const std::vector<ResizeStep> steps =
      (layout_ == Layout::kTransposed)
          ? std::vector<ResizeStep>{
                // Initial B=1, MQA (kv_heads=1 -> FC fast path), T=1.
                {{1, 4, 1, 8}, {1, 1, 16, 8}, {1, 1, 8, 16}, {1, 1, 1, 16}, 5},
                // Switch to GQA decode (T=1, 4D GQA-fold).
                {{1, 4, 1, 8}, {1, 2, 16, 8}, {1, 2, 8, 16}, {1, 1, 1, 16}, 7},
                // Switch to GQA prefill (T=3, 5D GQA-batch).
                {{1, 4, 3, 8}, {1, 2, 16, 8}, {1, 2, 8, 16}, {1, 1, 3, 16}, 9},
                // Switch to batched B=2, kv_heads=1, S_max=20.
                {{2, 4, 2, 8}, {2, 1, 20, 8}, {2, 1, 8, 20}, {2, 1, 2, 20}, 11},
                // Resize S_max only (no rebuild required).
                {{2, 4, 2, 8}, {2, 1, 24, 8}, {2, 1, 8, 24}, {2, 1, 2, 24}, 7},
            }
          : std::vector<ResizeStep>{
                // Initial B=1, T=1, MQA (kv_heads=1 -> FC fast path).
                {{1, 1, 4, 8}, {1, 16, 1, 8}, {1, 16, 1, 8}, {1, 1, 1, 16}, 5},
                // Resize T from 1 to 3 (chunked prefill, outer_mask_rows > 1).
                {{1, 3, 4, 8}, {1, 16, 1, 8}, {1, 16, 1, 8}, {1, 1, 3, 16}, 9},
                // Resize B from 1 to 2 and S_max from 16 to 20 (transitions
                // from MQA FC to batched GQA BMM and reallocates scratch).
                {{2, 2, 4, 8}, {2, 20, 1, 8}, {2, 20, 1, 8}, {2, 1, 2, 20}, 11},
                // Resize S_max only (no rebuild required).
                {{2, 2, 4, 8}, {2, 24, 1, 8}, {2, 24, 1, 8}, {2, 1, 2, 24}, 7},
            };

  for (const auto& step : steps) {
    ASSERT_EQ(
        interpreter->ResizeInputTensor(interpreter->inputs()[0], step.q_shape),
        kTfLiteOk);
    ASSERT_EQ(
        interpreter->ResizeInputTensor(interpreter->inputs()[1], step.k_shape),
        kTfLiteOk);
    ASSERT_EQ(
        interpreter->ResizeInputTensor(interpreter->inputs()[2], step.v_shape),
        kTfLiteOk);
    if (mask_shape_.has_value()) {
      ASSERT_EQ(interpreter->ResizeInputTensor(interpreter->inputs()[3],
                                               step.mask_shape),
                kTfLiteOk);
    }
    ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);

    const TfLiteTensor* out_tensor = interpreter->output_tensor(0);
    ASSERT_EQ(out_tensor->dims->size, 4);
    for (int d = 0; d < 4; ++d) {
      ASSERT_EQ(out_tensor->dims->data[d], step.q_shape[d]);
    }

    float* q_data = interpreter->typed_input_tensor<float>(0);
    const size_t q_elts =
        static_cast<size_t>(ODMLSDPATester::ComputeSize(step.q_shape));
    for (size_t i = 0; i < q_elts; ++i) {
      q_data[i] = q_dist(rng);
    }
    float* k_data = interpreter->typed_input_tensor<float>(1);
    float* v_data = interpreter->typed_input_tensor<float>(2);
    const size_t s_active = static_cast<size_t>(step.active_tokens);
    FillActivePrefixAndPoisonTailK(k_data, layout_, step.k_shape, s_active,
                                   rng);
    FillActivePrefixAndPoisonTailV(v_data, layout_, step.v_shape, s_active,
                                   rng);

    const float* float_mask_ptr = nullptr;
    const uint8_t* bool_mask_ptr = nullptr;
    if (mask_shape_.has_value()) {
      if (mask_type_ == kTfLiteBool) {
        uint8_t* mask_data =
            reinterpret_cast<uint8_t*>(interpreter->input_tensor(3)->data.raw);
        FillActivePrefixAndPoisonTailBoolMask(mask_data, step.mask_shape,
                                              s_active);
        bool_mask_ptr = mask_data;
      } else {
        float* mask_data = interpreter->typed_input_tensor<float>(3);
        FillActivePrefixAndPoisonTailMask(mask_data, step.mask_shape, s_active,
                                          rng);
        float_mask_ptr = mask_data;
      }
    }
    const int param_pos = mask_shape_.has_value() ? 4 : 3;
    WriteParamTensor(interpreter->input_tensor(param_pos), step.active_tokens);

    ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);

    const float default_scale =
        (layout_ == Layout::kTransposed)
            ? 1.0f
            : (1.0f / std::sqrt(static_cast<float>(step.q_shape[3])));
    const float effective_scale = scale_.value_or(default_scale);
    const std::optional<float> effective_cap_opt =
        logit_cap_.has_value() ? logit_cap_ : softcap_;
    const bool has_cap =
        effective_cap_opt.has_value() && *effective_cap_opt > 0.0f;
    const std::vector<float> expected = ReferenceDynamicSdpa(
        q_data, k_data, v_data, float_mask_ptr, bool_mask_ptr, layout_,
        step.q_shape, step.k_shape,
        mask_shape_.has_value() ? step.mask_shape : std::vector<int32_t>{},
        s_active, effective_scale, has_cap, effective_cap_opt.value_or(0.0f));

    const float* actual = interpreter->typed_output_tensor<float>(0);
    for (size_t i = 0; i < expected.size(); ++i) {
      ASSERT_TRUE(std::isfinite(actual[i]));
      ASSERT_NEAR(expected[i], actual[i],
                  std::max(1e-4f, std::abs(expected[i]) * 1e-4f));
    }
  }
}

}  // namespace xnnpack
}  // namespace tflite
