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
#include "tensorflow/lite/delegates/xnnpack/runtime_sdpa_delegate_kernel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>  // NOLINT: We don't have `absl::Mutex`.
#include <unordered_map>
#include <utility>
#include <vector>

#include "xnnpack.h"  // from @XNNPACK
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "pthreadpool.h"  // from @pthreadpool
#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/core/c/builtin_op_data.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/delegates/xnnpack/flexbuffers_util.h"
#include "tensorflow/lite/kernels/kernel_util.h"

// NOLINTBEGIN(*-runtime-unneeded-pointer-stability-check): We use
// `std::unordered_map` and friends since we don't want to add a dependency on
// `absl`.

namespace tflite {
namespace xnnpack {
namespace {

const float kConstantClampData = 0.f;

constexpr char kOdmlSDPA[] = "odml.scaled_dot_product_attention";
constexpr char kOdmlSdpaTransposed[] = "odml.sdpa_transposed";
constexpr float kBoolMaskFillValue = -10000.0f;

bool CheckedMultiplySize(size_t a, size_t b, size_t* out) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    return false;
  }
  *out = a * b;
  return true;
}

enum class SdpaLayout {
  // Q: [B, T, N_q, H], K/V: [B, S, N_kv, H], Out: [B, T, N_q, H].
  kSeqMajor,
  // Q: [B, N_q, T, H], K: [B, N_kv, S, H], V: [B, N_kv, H, S],
  // Out: [B, N_q, T, H].
  kTransposed,
};

const char* SdpaOpName(SdpaLayout layout) {
  return (layout == SdpaLayout::kSeqMajor) ? kOdmlSDPA : kOdmlSdpaTransposed;
}

struct SdpaInputs {
  int q_index = kTfLiteOptionalTensor;
  int k_index = kTfLiteOptionalTensor;
  int v_index = kTfLiteOptionalTensor;
  int mask_index = kTfLiteOptionalTensor;
  int param_index = kTfLiteOptionalTensor;
};

struct SdpaAttributes {
  float scale = 1.0f;
  bool scale_specified = false;
  const float* scale_ptr = nullptr;
  float logit_cap = 0.0f;
  bool has_logit_cap = false;
  const float* cap_ptr = nullptr;
};

struct SdpaShapes {
  SdpaLayout layout = SdpaLayout::kSeqMajor;
  size_t batch = 0;
  size_t input_seq_len = 0;
  size_t max_seq_len = 0;
  size_t q_heads = 0;
  size_t kv_heads = 0;
  size_t head_dim = 0;
  bool mask_is_bool = false;
  size_t mask_rank = 0;
  std::array<size_t, 4> mask_dims = {0, 0, 0, 0};
  // Right-aligned 4D mask dims against [B, N_q, T, S_max].
  std::array<size_t, 4> mask_dims_4d = {1, 1, 1, 1};
  size_t outer_mask_rows = 1;
  size_t kv_full_bytes = 0;
  size_t mask_input_bytes = 0;
};

float DefaultSdpaScale(const SdpaShapes& shapes) {
  return (shapes.layout == SdpaLayout::kSeqMajor)
             ? (1.0f / std::sqrt(static_cast<float>(shapes.head_dim)))
             : 1.0f;
}

struct RuntimeSdpaExternalShape {
  size_t num_dims = 0;
  std::array<size_t, 5> dims = {0, 0, 0, 0, 0};
};

struct RuntimeSdpaExternalDims {
  RuntimeSdpaExternalShape q;
  RuntimeSdpaExternalShape k;
  RuntimeSdpaExternalShape v;
  RuntimeSdpaExternalShape out;
  RuntimeSdpaExternalShape mask;
};

RuntimeSdpaExternalDims ComputeRuntimeSdpaExternalDims(const SdpaShapes& shapes,
                                                       size_t seq_len) {
  RuntimeSdpaExternalDims ext;
  const size_t b = shapes.batch;
  const size_t t = shapes.input_seq_len;
  const size_t n_q = shapes.q_heads;
  const size_t n_kv = shapes.kv_heads;
  const size_t h = shapes.head_dim;

  if (shapes.layout == SdpaLayout::kSeqMajor) {
    ext.q = {4, {b, t, n_q, h, 0}};
    ext.k = {4, {b, seq_len, n_kv, h, 0}};
    ext.v = {4, {b, seq_len, n_kv, h, 0}};
    ext.out = ext.q;
    if (shapes.mask_rank > 0) {
      ext.mask.num_dims = shapes.mask_rank;
      for (size_t d = 0; d < shapes.mask_rank; ++d) {
        ext.mask.dims[d] = shapes.mask_dims[d];
      }
      ext.mask.dims[shapes.mask_rank - 1] = seq_len;
    }
    return ext;
  }

  // Transposed layout: Q [B, N_q, T, H], K [B, N_kv, S, H], V [B, N_kv, H, S],
  // Out [B, N_q, T, H]. Reinterpret contiguous dimensions directly in external
  // shapes so MQA, decode GQA, prefill GQA, and MHA all execute with zero
  // transposes and zero reshapes.
  const bool is_mqa = (b == 1 && n_kv == 1);
  const bool is_gqa = !is_mqa && (n_kv != n_q);
  if (is_mqa) {
    ext.q = {4, {1, n_q, t, h, 0}};
    ext.k = {2, {seq_len, h, 0, 0, 0}};
    ext.v = {2, {h, seq_len, 0, 0, 0}};
    ext.out = ext.q;
    if (shapes.mask_rank > 0) {
      ext.mask.num_dims = shapes.mask_rank;
      for (size_t d = 0; d < shapes.mask_rank; ++d) {
        ext.mask.dims[d] = shapes.mask_dims[d];
      }
      ext.mask.dims[shapes.mask_rank - 1] = seq_len;
    }
  } else if (is_gqa && t == 1) {
    // Decode GQA: fold query heads per KV group into M so BMM runs with M = g
    // instead of M = 1. Memory layout of [B, N_q, 1, H] matches [B, N_kv, g,
    // H].
    const size_t g = n_q / n_kv;
    ext.q = {4, {b, n_kv, g, h, 0}};
    ext.k = {4, {b, n_kv, seq_len, h, 0}};
    ext.v = {4, {b, n_kv, h, seq_len, 0}};
    ext.out = ext.q;
    if (shapes.mask_rank > 0) {
      const size_t m_b = shapes.mask_dims_4d[0];
      const size_t m_n = shapes.mask_dims_4d[1];
      if (m_n == 1) {
        ext.mask = {4, {m_b, 1, 1, seq_len, 0}};
      } else {
        ext.mask = {4, {m_b, n_kv, g, seq_len, 0}};
      }
    }
  } else if (is_gqa) {
    // Prefill GQA (T > 1): view Q/Out as 5D [B, N_kv, g, T, H] and K/V with
    // broadcast axis 2 = 1 so every op runs directly in 5D without reshapes.
    const size_t g = n_q / n_kv;
    ext.q = {5, {b, n_kv, g, t, h}};
    ext.k = {5, {b, n_kv, 1, seq_len, h}};
    ext.v = {5, {b, n_kv, 1, h, seq_len}};
    ext.out = ext.q;
    if (shapes.mask_rank > 0) {
      const size_t m_b = shapes.mask_dims_4d[0];
      const size_t m_n = shapes.mask_dims_4d[1];
      const size_t m_t = shapes.mask_dims_4d[2];
      if (m_n == 1) {
        ext.mask = {5, {m_b, 1, 1, m_t, seq_len}};
      } else {
        ext.mask = {5, {m_b, n_kv, g, m_t, seq_len}};
      }
    }
  } else {
    // MHA (N_q == N_kv, not MQA).
    ext.q = {4, {b, n_q, t, h, 0}};
    ext.k = {4, {b, n_kv, seq_len, h, 0}};
    ext.v = {4, {b, n_kv, h, seq_len, 0}};
    ext.out = ext.q;
    if (shapes.mask_rank > 0) {
      ext.mask.num_dims = shapes.mask_rank;
      for (size_t d = 0; d < shapes.mask_rank; ++d) {
        ext.mask.dims[d] = shapes.mask_dims[d];
      }
      ext.mask.dims[shapes.mask_rank - 1] = seq_len;
    }
  }
  return ext;
}

bool MatchOdmlSdpaName(const char* name, SdpaLayout* layout_out) {
  if (name == nullptr) {
    return false;
  }
  if (strcmp(name, kOdmlSDPA) == 0) {
    if (layout_out != nullptr) {
      *layout_out = SdpaLayout::kSeqMajor;
    }
    return true;
  }
  if (strcmp(name, kOdmlSdpaTransposed) == 0) {
    if (layout_out != nullptr) {
      *layout_out = SdpaLayout::kTransposed;
    }
    return true;
  }
  return false;
}

bool MatchOdmlSdpaNode(const TfLiteRegistration* registration,
                       const TfLiteNode* node, SdpaLayout* layout_out,
                       const uint8_t** attr_buffer, size_t* attr_buffer_size) {
  if (registration == nullptr || node == nullptr) {
    return false;
  }
  if (registration->builtin_code == kTfLiteBuiltinStablehloComposite &&
      node->builtin_data != nullptr) {
    const auto* composite_params =
        static_cast<const TfLiteStablehloCompositeParams*>(node->builtin_data);
    if (MatchOdmlSdpaName(composite_params->name, layout_out)) {
      if (attr_buffer != nullptr) {
        *attr_buffer = composite_params->attributes;
      }
      if (attr_buffer_size != nullptr) {
        *attr_buffer_size = composite_params->attributes_size;
      }
      return true;
    }
  } else if (registration->builtin_code == kTfLiteBuiltinCustom &&
             MatchOdmlSdpaName(registration->custom_name, layout_out)) {
    if (attr_buffer != nullptr) {
      *attr_buffer =
          reinterpret_cast<const uint8_t*>(node->custom_initial_data);
    }
    if (attr_buffer_size != nullptr) {
      *attr_buffer_size = node->custom_initial_data_size;
    }
    return true;
  }
  return false;
}

bool ParseSdpaInputs(const TfLiteContext* context, const TfLiteNode* node,
                     SdpaInputs* out) {
  if (context == nullptr || node == nullptr || node->inputs == nullptr ||
      node->outputs == nullptr || out == nullptr) {
    return false;
  }
  if (node->inputs->size < 3 || node->inputs->size > 5 ||
      node->outputs->size != 1) {
    return false;
  }
  auto is_valid_tensor_index = [context](int idx) {
    return idx >= 0 && static_cast<size_t>(idx) < context->tensors_size;
  };
  SdpaInputs inputs;
  inputs.q_index = node->inputs->data[0];
  inputs.k_index = node->inputs->data[1];
  inputs.v_index = node->inputs->data[2];
  if (!is_valid_tensor_index(inputs.q_index) ||
      !is_valid_tensor_index(inputs.k_index) ||
      !is_valid_tensor_index(inputs.v_index) ||
      !is_valid_tensor_index(node->outputs->data[0])) {
    return false;
  }
  if (node->inputs->size == 4) {
    const int idx3 = node->inputs->data[3];
    if (idx3 != kTfLiteOptionalTensor) {
      if (!is_valid_tensor_index(idx3)) {
        return false;
      }
      const TfLiteTensor& tensor3 = context->tensors[idx3];
      if (tensor3.type == kTfLiteInt32 || tensor3.type == kTfLiteInt64) {
        inputs.param_index = idx3;
      } else {
        inputs.mask_index = idx3;
      }
    }
  } else if (node->inputs->size == 5) {
    const int idx3 = node->inputs->data[3];
    if (idx3 != kTfLiteOptionalTensor) {
      if (!is_valid_tensor_index(idx3)) {
        return false;
      }
      inputs.mask_index = idx3;
    }
    const int idx4 = node->inputs->data[4];
    if (idx4 != kTfLiteOptionalTensor) {
      if (!is_valid_tensor_index(idx4)) {
        return false;
      }
      inputs.param_index = idx4;
    }
  }
  *out = inputs;
  return true;
}

bool ParseFiniteFloatAttr(const flexbuffers::Map& flexbuffer_map,
                          const char* key, float* value_out,
                          bool* specified_out = nullptr,
                          const float** float_ptr_out = nullptr) {
  const flexbuffers::Reference ref = flexbuffer_map[key];
  if (ref.IsNull()) {
    if (specified_out != nullptr) {
      *specified_out = false;
    }
    if (float_ptr_out != nullptr) {
      *float_ptr_out = nullptr;
    }
    return true;
  }
  if (!ref.IsNumeric()) {
    return false;
  }
  const double value = ref.AsDouble();
  if (!std::isfinite(value) ||
      std::abs(value) >
          static_cast<double>(std::numeric_limits<float>::max())) {
    return false;
  }
  if (value_out != nullptr) {
    *value_out = static_cast<float>(value);
  }
  if (specified_out != nullptr) {
    *specified_out = true;
  }
  if (float_ptr_out != nullptr) {
    *float_ptr_out = ref.As<FloatPointer>().ptr;
  }
  return true;
}

bool ParseOptionalExpectedIntAttr(const flexbuffers::Map& flexbuffer_map,
                                  const char* key, int64_t expected_value) {
  const flexbuffers::Reference ref = flexbuffer_map[key];
  if (ref.IsNull()) {
    return true;
  }
  return ref.IsIntOrUint() && ref.AsInt64() == expected_value;
}

bool ParseSdpaAttributes(const uint8_t* buffer, size_t buffer_size,
                         SdpaLayout layout, SdpaAttributes* out) {
  if (out == nullptr) {
    return false;
  }
  SdpaAttributes attrs;
  if (buffer == nullptr || buffer_size == 0) {
    *out = attrs;
    return true;
  }
  const flexbuffers::Reference root = flexbuffers::GetRoot(buffer, buffer_size);
  if (!root.IsMap()) {
    return false;
  }
  const flexbuffers::Map flexbuffer_map = root.AsMap();
  float softcap = 0.0f;
  const float* softcap_ptr = nullptr;
  bool logit_cap_specified = false;
  bool softcap_specified = false;
  if (!ParseFiniteFloatAttr(flexbuffer_map, "scale", &attrs.scale,
                            &attrs.scale_specified, &attrs.scale_ptr) ||
      !ParseFiniteFloatAttr(flexbuffer_map, "logit_cap", &attrs.logit_cap,
                            &logit_cap_specified, &attrs.cap_ptr) ||
      !ParseFiniteFloatAttr(flexbuffer_map, "softcap", &softcap,
                            &softcap_specified, &softcap_ptr)) {
    return false;
  }
  if (logit_cap_specified && softcap_specified && attrs.logit_cap != softcap) {
    return false;
  }
  if (!logit_cap_specified && softcap_specified) {
    attrs.logit_cap = softcap;
    attrs.cap_ptr = softcap_ptr;
  }
  if (layout == SdpaLayout::kTransposed) {
    if (!ParseOptionalExpectedIntAttr(flexbuffer_map, "k_ts_idx", 2) ||
        !ParseOptionalExpectedIntAttr(flexbuffer_map, "v_ts_idx", 3)) {
      return false;
    }
  }
  attrs.has_logit_cap = attrs.logit_cap > 0.0f;
  *out = attrs;
  return true;
}

TfLiteStatus ValidateSdpaTensors(TfLiteContext* context, SdpaLayout layout,
                                 const SdpaInputs& inputs, int output_index,
                                 bool require_param, bool allow_bool_mask,
                                 SdpaShapes* out) {
  auto is_valid_tensor_index = [context](int idx) {
    return idx >= 0 && static_cast<size_t>(idx) < context->tensors_size;
  };
  TF_LITE_ENSURE(context, is_valid_tensor_index(inputs.q_index));
  TF_LITE_ENSURE(context, is_valid_tensor_index(inputs.k_index));
  TF_LITE_ENSURE(context, is_valid_tensor_index(inputs.v_index));
  TF_LITE_ENSURE(context, is_valid_tensor_index(output_index));
  if (require_param) {
    TF_LITE_ENSURE(context, is_valid_tensor_index(inputs.param_index));
  } else {
    TF_LITE_ENSURE_EQ(context, inputs.param_index, kTfLiteOptionalTensor);
  }

  const TfLiteTensor& q = context->tensors[inputs.q_index];
  const TfLiteTensor& k = context->tensors[inputs.k_index];
  const TfLiteTensor& v = context->tensors[inputs.v_index];
  const TfLiteTensor& output = context->tensors[output_index];

  TF_LITE_ENSURE_EQ(context, q.type, kTfLiteFloat32);
  TF_LITE_ENSURE_EQ(context, k.type, kTfLiteFloat32);
  TF_LITE_ENSURE_EQ(context, v.type, kTfLiteFloat32);
  TF_LITE_ENSURE_EQ(context, output.type, kTfLiteFloat32);
  TF_LITE_ENSURE(context, q.sparsity == nullptr && k.sparsity == nullptr &&
                              v.sparsity == nullptr &&
                              output.sparsity == nullptr);

  TF_LITE_ENSURE(context, q.dims != nullptr && q.dims->size == 4);
  TF_LITE_ENSURE(context, k.dims != nullptr && k.dims->size == 4);
  TF_LITE_ENSURE(context, v.dims != nullptr && v.dims->size == 4);
  for (int i = 0; i < 4; ++i) {
    TF_LITE_ENSURE(context, q.dims->data[i] > 0);
    TF_LITE_ENSURE(context, k.dims->data[i] > 0);
    TF_LITE_ENSURE(context, v.dims->data[i] > 0);
  }

  size_t batch = 0;
  size_t input_seq_len = 0;
  size_t q_heads = 0;
  size_t head_dim = 0;
  size_t max_seq_len = 0;
  size_t kv_heads = 0;
  if (layout == SdpaLayout::kSeqMajor) {
    batch = static_cast<size_t>(q.dims->data[0]);
    input_seq_len = static_cast<size_t>(q.dims->data[1]);
    q_heads = static_cast<size_t>(q.dims->data[2]);
    head_dim = static_cast<size_t>(q.dims->data[3]);
    max_seq_len = static_cast<size_t>(k.dims->data[1]);
    kv_heads = static_cast<size_t>(k.dims->data[2]);

    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(k.dims->data[0]), batch);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(v.dims->data[0]), batch);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(v.dims->data[1]),
                      max_seq_len);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(v.dims->data[2]), kv_heads);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(k.dims->data[3]), head_dim);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(v.dims->data[3]), head_dim);
  } else {
    // Transposed: Q [B, N_q, T, H], K [B, N_kv, S_max, H],
    // V [B, N_kv, H, S_max].
    batch = static_cast<size_t>(q.dims->data[0]);
    q_heads = static_cast<size_t>(q.dims->data[1]);
    input_seq_len = static_cast<size_t>(q.dims->data[2]);
    head_dim = static_cast<size_t>(q.dims->data[3]);
    kv_heads = static_cast<size_t>(k.dims->data[1]);
    max_seq_len = static_cast<size_t>(k.dims->data[2]);

    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(k.dims->data[0]), batch);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(k.dims->data[3]), head_dim);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(v.dims->data[0]), batch);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(v.dims->data[1]), kv_heads);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(v.dims->data[2]), head_dim);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(v.dims->data[3]),
                      max_seq_len);
  }
  TF_LITE_ENSURE_EQ(context, q_heads % kv_heads, 0);

  // Check Q and KV byte sizes for size_t overflow.
  size_t q_bytes = 0;
  TF_LITE_ENSURE(context, CheckedMultiplySize(batch, input_seq_len, &q_bytes));
  TF_LITE_ENSURE(context, CheckedMultiplySize(q_bytes, q_heads, &q_bytes));
  TF_LITE_ENSURE(context, CheckedMultiplySize(q_bytes, head_dim, &q_bytes));
  TF_LITE_ENSURE(context,
                 CheckedMultiplySize(q_bytes, sizeof(float), &q_bytes));

  size_t kv_bytes = 0;
  TF_LITE_ENSURE(context, CheckedMultiplySize(batch, max_seq_len, &kv_bytes));
  TF_LITE_ENSURE(context, CheckedMultiplySize(kv_bytes, kv_heads, &kv_bytes));
  TF_LITE_ENSURE(context, CheckedMultiplySize(kv_bytes, head_dim, &kv_bytes));
  TF_LITE_ENSURE(context,
                 CheckedMultiplySize(kv_bytes, sizeof(float), &kv_bytes));
  TF_LITE_ENSURE(context, kv_bytes <= std::numeric_limits<size_t>::max() -
                                          XNN_EXTRA_BYTES);

  if (require_param) {
    const TfLiteTensor& param = context->tensors[inputs.param_index];
    TF_LITE_ENSURE(context,
                   param.type == kTfLiteInt32 || param.type == kTfLiteInt64);
    TF_LITE_ENSURE_EQ(context, param.quantization.type, kTfLiteNoQuantization);
    TF_LITE_ENSURE(context, param.sparsity == nullptr && param.dims != nullptr);
    for (int i = 0; i < param.dims->size; ++i) {
      TF_LITE_ENSURE(context, param.dims->data[i] > 0);
    }
    TF_LITE_ENSURE(context, NumElements(&param) >= 1);
  }

  SdpaShapes shapes;
  shapes.layout = layout;
  shapes.batch = batch;
  shapes.input_seq_len = input_seq_len;
  shapes.max_seq_len = max_seq_len;
  shapes.q_heads = q_heads;
  shapes.kv_heads = kv_heads;
  shapes.head_dim = head_dim;
  shapes.kv_full_bytes = kv_bytes;

  // Validate optional mask tensor.
  if (inputs.mask_index != kTfLiteOptionalTensor) {
    TF_LITE_ENSURE(context, is_valid_tensor_index(inputs.mask_index));
    const TfLiteTensor& mask = context->tensors[inputs.mask_index];
    TF_LITE_ENSURE(context, mask.type == kTfLiteFloat32 ||
                                (allow_bool_mask && mask.type == kTfLiteBool));
    TF_LITE_ENSURE(context, mask.sparsity == nullptr && mask.dims != nullptr);
    TF_LITE_ENSURE(context, mask.dims->size >= 1 && mask.dims->size <= 4);

    const bool mask_is_bool = (mask.type == kTfLiteBool);
    const size_t mask_rank = static_cast<size_t>(mask.dims->size);
    const std::array<size_t, 4> target_dims = {batch, q_heads, input_seq_len,
                                               max_seq_len};
    size_t outer_rows = 1;
    for (size_t d = 0; d < mask_rank; ++d) {
      TF_LITE_ENSURE(context, mask.dims->data[d] > 0);
      const size_t dim = static_cast<size_t>(mask.dims->data[d]);
      shapes.mask_dims[d] = dim;
      shapes.mask_dims_4d[4 - mask_rank + d] = dim;
      if (d == mask_rank - 1) {
        TF_LITE_ENSURE_EQ(context, dim, max_seq_len);
      } else {
        const size_t target_dim = target_dims[4 - mask_rank + d];
        TF_LITE_ENSURE(context, dim == 1 || dim == target_dim);
        TF_LITE_ENSURE(context,
                       CheckedMultiplySize(outer_rows, dim, &outer_rows));
      }
    }
    size_t mask_elements = 0;
    TF_LITE_ENSURE(
        context, CheckedMultiplySize(outer_rows, max_seq_len, &mask_elements));
    size_t mask_float_bytes = 0;
    TF_LITE_ENSURE(context, CheckedMultiplySize(mask_elements, sizeof(float),
                                                &mask_float_bytes));
    TF_LITE_ENSURE(context,
                   mask_float_bytes <=
                       std::numeric_limits<size_t>::max() - XNN_EXTRA_BYTES);
    const size_t mask_input_bytes =
        mask_is_bool ? mask_elements * sizeof(bool) : mask_float_bytes;

    shapes.mask_is_bool = mask_is_bool;
    shapes.mask_rank = mask_rank;
    shapes.outer_mask_rows = outer_rows;
    shapes.mask_input_bytes = mask_input_bytes;
  }

  if (out != nullptr) {
    *out = shapes;
  }
  return kTfLiteOk;
}

TfLiteStatus DefineFp32Tensor(xnn_subgraph_t subgraph,
                              TfLiteContext* logging_context, const float* data,
                              uint32_t* id_out) {
  TF_LITE_ENSURE_EQ(
      logging_context, xnn_status_success,
      xnn_define_tensor_value(subgraph, xnn_datatype_fp32, /*num_dims=*/0,
                              /*dims=*/nullptr, data, XNN_INVALID_VALUE_ID,
                              /*flags=*/0, id_out));
  return kTfLiteOk;
}

// Defines a scalar FP32 constant in `subgraph`. When `data_ptr` is non-null
// (persistent FlatBuffer or kernel-owned storage), references it directly;
// otherwise synthesizes `value` by clamping global `kConstantClampData`.
TfLiteStatus DefineScalarConstant(xnn_subgraph_t subgraph,
                                  TfLiteContext* logging_context,
                                  const float* data_ptr, float value,
                                  uint32_t* id_out) {
  if (data_ptr != nullptr) {
    return DefineFp32Tensor(subgraph, logging_context, data_ptr, id_out);
  }
  uint32_t orig_id = XNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_OK(logging_context,
                    DefineFp32Tensor(subgraph, logging_context,
                                     &kConstantClampData, &orig_id));
  TF_LITE_ENSURE_OK(logging_context, DefineFp32Tensor(subgraph, logging_context,
                                                      nullptr, id_out));
  xnn_unary_params clamp_params;
  clamp_params.clamp.min = value;
  clamp_params.clamp.max = value;
  TF_LITE_ENSURE_EQ(logging_context, xnn_status_success,
                    xnn_define_unary(subgraph, xnn_unary_clamp, &clamp_params,
                                     orig_id, *id_out, /*flags=*/0));
  return kTfLiteOk;
}

template <size_t N>
TfLiteStatus DefineStaticReshape(xnn_subgraph_t subgraph,
                                 TfLiteContext* logging_context,
                                 const std::array<size_t, N>& dims,
                                 uint32_t input_id, uint32_t* output_id) {
  if (*output_id == XNN_INVALID_VALUE_ID) {
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineFp32Tensor(subgraph, logging_context, nullptr, output_id));
  }
  TF_LITE_ENSURE_EQ(logging_context, xnn_status_success,
                    xnn_define_static_reshape(subgraph, dims.size(),
                                              dims.data(), input_id, *output_id,
                                              /*flags=*/0));
  return kTfLiteOk;
}

TfLiteStatus DefineStaticTranspose4D(xnn_subgraph_t subgraph,
                                     TfLiteContext* logging_context,
                                     const std::array<size_t, 4>& perm,
                                     uint32_t input_id, uint32_t* output_id) {
  if (*output_id == XNN_INVALID_VALUE_ID) {
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineFp32Tensor(subgraph, logging_context, nullptr, output_id));
  }
  TF_LITE_ENSURE_EQ(
      logging_context, xnn_status_success,
      xnn_define_static_transpose(subgraph, perm.size(), perm.data(), input_id,
                                  *output_id, /*flags=*/0));
  return kTfLiteOk;
}

template <typename Fn>
void Parallelize1D(pthreadpool_t threadpool, size_t count, size_t item_bytes,
                   const Fn& fn) {
  constexpr size_t kMinParallelBytes = 64 * 1024;
  if (count * item_bytes >= kMinParallelBytes) {
    pthreadpool_parallelize_1d_tile_1d_dynamic(threadpool, fn, count,
                                               /*tile=*/1);
    return;
  }
  fn(0, count);
}

TfLiteStatus SliceFloatsToScratch(
    TfLiteContext* context, pthreadpool_t threadpool,
    const TfLiteTensor& tensor, size_t required_bytes, size_t outer_slices,
    size_t full_slice_floats, size_t active_slice_floats, size_t extra_floats,
    std::vector<float>& scratch, void** out_ptr) {
  TF_LITE_ENSURE(context, tensor.bytes >= required_bytes);
  const size_t needed_floats = outer_slices * active_slice_floats;
  if (scratch.size() < needed_floats + extra_floats) {
    scratch.resize(needed_floats + extra_floats);
  }
  const float* src = reinterpret_cast<const float*>(tensor.data.raw_const);
  float* dst = scratch.data();
  const size_t active_slice_bytes = active_slice_floats * sizeof(float);
  Parallelize1D(threadpool, outer_slices, active_slice_bytes,
                [src, dst, full_slice_floats, active_slice_floats,
                 active_slice_bytes](size_t start, size_t count) {
                  for (size_t i = start; i < start + count; ++i) {
                    std::memcpy(dst + i * active_slice_floats,
                                src + i * full_slice_floats,
                                active_slice_bytes);
                  }
                });
  *out_ptr = dst;
  return kTfLiteOk;
}

TfLiteStatus ConvertBoolMaskToScratch(
    TfLiteContext* context, pthreadpool_t threadpool, const TfLiteTensor& mask,
    size_t required_bytes, size_t outer_rows, size_t full_cols,
    size_t active_cols, size_t extra_floats, std::vector<float>& scratch,
    void** out_ptr) {
  static_assert(sizeof(bool) == sizeof(uint8_t),
                "TFLite bool tensors must be 1 byte per element.");
  TF_LITE_ENSURE(context, mask.bytes >= required_bytes);
  const size_t needed_floats = outer_rows * active_cols;
  if (scratch.size() < needed_floats + extra_floats) {
    scratch.resize(needed_floats + extra_floats);
  }
  const uint8_t* src_base =
      reinterpret_cast<const uint8_t*>(mask.data.raw_const);
  float* dst_base = scratch.data();
  Parallelize1D(
      threadpool, outer_rows, active_cols * sizeof(float),
      [src_base, dst_base, full_cols, active_cols](size_t start, size_t count) {
        for (size_t r = start; r < start + count; ++r) {
          const uint8_t* src_row = src_base + r * full_cols;
          float* dst_row = dst_base + r * active_cols;
          for (size_t s = 0; s < active_cols; ++s) {
            dst_row[s] = (src_row[s] != 0) ? 0.0f : kBoolMaskFillValue;
          }
        }
      });
  *out_ptr = dst_base;
  return kTfLiteOk;
}

// Builds the core attention XNNPACK subgraph shared across static and dynamic
// `odml.scaled_dot_product_attention` and `odml.sdpa_transposed`:
//   optional query scale -> BMM/FC (QK^T) -> optional logit_cap ->
//   optional mask add -> softmax -> BMM/FC (PV).
// Expects `query_id`, `key_id`, `value_id`, `atten_mask_id` (if valid), and
// `output_id` to already carry compatible MQA / GQA / MHA shapes.
TfLiteStatus DefineAttentionCore(
    xnn_subgraph_t subgraph, TfLiteContext* logging_context,
    const char* op_name, int node_index, uint32_t query_id, uint32_t key_id,
    uint32_t value_id, uint32_t atten_mask_id, uint32_t output_id, bool is_mqa,
    const float* scale_ptr, float scale_val, bool has_cap, const float* cap_ptr,
    float cap_val) {
  const float default_out_min = -std::numeric_limits<float>::infinity();
  const float default_out_max = std::numeric_limits<float>::infinity();

  uint32_t q_scaled_id = query_id;
  if (scale_val != 1.0f) {
    uint32_t scale_val_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(logging_context,
                      DefineScalarConstant(subgraph, logging_context, scale_ptr,
                                           scale_val, &scale_val_id));
    q_scaled_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineFp32Tensor(subgraph, logging_context, nullptr, &q_scaled_id));
    TF_LITE_ENSURE_EQ(
        logging_context, xnn_status_success,
        xnn_define_binary(subgraph, xnn_binary_multiply, /*params=*/nullptr,
                          query_id, scale_val_id, q_scaled_id, /*flags=*/0));
  }

  uint32_t logits_id = XNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_OK(logging_context, DefineFp32Tensor(subgraph, logging_context,
                                                      nullptr, &logits_id));
  if (is_mqa) {
    TF_LITE_ENSURE_EQ(
        logging_context, xnn_status_success,
        xnn_define_fully_connected(subgraph, default_out_min, default_out_max,
                                   q_scaled_id, key_id, XNN_INVALID_VALUE_ID,
                                   logits_id, /*flags=*/0));
  } else {
    TF_LITE_ENSURE_EQ(logging_context, xnn_status_success,
                      xnn_define_batch_matrix_multiply(
                          subgraph, q_scaled_id, key_id, logits_id,
                          /*flags=*/XNN_FLAG_TRANSPOSE_B));
  }

  if (has_cap) {
    uint32_t cap_val_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(logging_context,
                      DefineScalarConstant(subgraph, logging_context, cap_ptr,
                                           cap_val, &cap_val_id));
    uint32_t cap_div_out_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineFp32Tensor(subgraph, logging_context, nullptr, &cap_div_out_id));
    TF_LITE_ENSURE_EQ(
        logging_context, xnn_status_success,
        xnn_define_binary(subgraph, xnn_binary_divide, /*params=*/nullptr,
                          logits_id, cap_val_id, cap_div_out_id, /*flags=*/0));
    uint32_t cap_tanh_out_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineFp32Tensor(subgraph, logging_context, nullptr, &cap_tanh_out_id));
    TF_LITE_ENSURE_EQ(
        logging_context, xnn_status_success,
        xnn_define_unary(subgraph, xnn_unary_tanh, /*params=*/nullptr,
                         cap_div_out_id, cap_tanh_out_id, /*flags=*/0));
    uint32_t cap_logits_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineFp32Tensor(subgraph, logging_context, nullptr, &cap_logits_id));
    TF_LITE_ENSURE_EQ(
        logging_context, xnn_status_success,
        xnn_define_binary(subgraph, xnn_binary_multiply, /*params=*/nullptr,
                          cap_tanh_out_id, cap_val_id, cap_logits_id,
                          /*flags=*/0));
    logits_id = cap_logits_id;
  }

  uint32_t masked_logits_id = logits_id;
  if (atten_mask_id != XNN_INVALID_VALUE_ID) {
    TF_LITE_ENSURE_OK(logging_context,
                      DefineFp32Tensor(subgraph, logging_context, nullptr,
                                       &masked_logits_id));
    TF_LITE_ENSURE_EQ(
        logging_context, xnn_status_success,
        xnn_define_binary(subgraph, xnn_binary_add, /*params=*/nullptr,
                          logits_id, atten_mask_id, masked_logits_id,
                          /*flags=*/0));
  }

  uint32_t probs_id = XNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_OK(logging_context, DefineFp32Tensor(subgraph, logging_context,
                                                      nullptr, &probs_id));
  TF_LITE_ENSURE_EQ(
      logging_context, xnn_status_success,
      xnn_define_softmax(subgraph, masked_logits_id, probs_id, /*flags=*/0));

  const xnn_status status =
      is_mqa ? xnn_define_fully_connected(
                   subgraph, default_out_min, default_out_max, probs_id,
                   value_id, XNN_INVALID_VALUE_ID, output_id, /*flags=*/0)
             : xnn_define_batch_matrix_multiply(subgraph, probs_id, value_id,
                                                output_id,
                                                /*flags=*/XNN_FLAG_TRANSPOSE_B);
  if (status != xnn_status_success) {
    TF_LITE_KERNEL_LOG(logging_context, "failed to delegate %s node #%d",
                       op_name, node_index);
    return kTfLiteError;
  }
  return kTfLiteOk;
}

// Adapts 4D Q/K/V/mask/Out tensors for `odml.scaled_dot_product_attention`
// (static or dynamic) and static `odml.sdpa_transposed`, then delegates the
// attention math to `DefineAttentionCore`.
TfLiteStatus DefineLayoutAdaptedAttentionSubgraph(
    xnn_subgraph_t subgraph, TfLiteContext* logging_context, int node_index,
    const SdpaShapes& shapes, uint32_t query_id, uint32_t key_id,
    uint32_t value_id, uint32_t atten_mask_id, uint32_t output_id,
    const float* scale_ptr, float scale_val, bool has_cap, const float* cap_ptr,
    float cap_val) {
  const size_t b = shapes.batch;
  const size_t t = shapes.input_seq_len;
  const size_t n_q = shapes.q_heads;
  const size_t n_kv = shapes.kv_heads;
  const size_t h = shapes.head_dim;
  const bool is_seq_major = (shapes.layout == SdpaLayout::kSeqMajor);
  // Gate the MQA fully-connected fast path on batch == 1 so batch > 1 with
  // kv_heads == 1 safely uses the batched GQA/MHA path.
  const bool is_mqa = (b == 1 && n_kv == 1);
  const bool is_gqa = !is_mqa && (n_kv != n_q);
  const bool is_decode_gqa = is_gqa && (t == 1);

  uint32_t core_q_id = query_id;
  uint32_t core_k_id = key_id;
  uint32_t core_v_id = value_id;
  uint32_t core_mask_id = atten_mask_id;

  if (is_seq_major) {
    const std::array<size_t, 4> perm_btnh_to_bnth = {0, 2, 1, 3};
    const std::array<size_t, 4> perm_bsnh_to_bnhs = {0, 2, 3, 1};
    // For decode GQA (T == 1), [B, 1, N_q, H] has the same contiguous memory
    // layout as [B, N_kv, g, H], so Q can be reshaped directly without
    // transposing.
    if (!is_decode_gqa) {
      uint32_t perm_q_id = XNN_INVALID_VALUE_ID;
      TF_LITE_ENSURE_OK(
          logging_context,
          DefineStaticTranspose4D(subgraph, logging_context, perm_btnh_to_bnth,
                                  core_q_id, &perm_q_id));
      core_q_id = perm_q_id;
    }

    uint32_t perm_k_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineStaticTranspose4D(subgraph, logging_context, perm_btnh_to_bnth,
                                core_k_id, &perm_k_id));
    core_k_id = perm_k_id;

    uint32_t perm_v_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineStaticTranspose4D(subgraph, logging_context, perm_bsnh_to_bnhs,
                                core_v_id, &perm_v_id));
    core_v_id = perm_v_id;
  }

  // Reshape K/V/Q/mask into target MQA / decode-GQA / prefill-GQA shapes.
  uint32_t core_out_id = output_id;
  if (is_mqa) {
    uint32_t k_2d_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineStaticReshape(subgraph, logging_context,
                            std::array<size_t, 2>{0, h}, core_k_id, &k_2d_id));
    core_k_id = k_2d_id;

    uint32_t v_2d_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineStaticReshape(subgraph, logging_context,
                            std::array<size_t, 2>{h, 0}, core_v_id, &v_2d_id));
    core_v_id = v_2d_id;
  } else if (is_decode_gqa) {
    const size_t g = n_q / n_kv;
    uint32_t q_folded_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(logging_context,
                      DefineStaticReshape(subgraph, logging_context,
                                          std::array<size_t, 4>{b, n_kv, g, h},
                                          core_q_id, &q_folded_id));
    core_q_id = q_folded_id;

    if (core_mask_id != XNN_INVALID_VALUE_ID && shapes.mask_dims_4d[1] > 1) {
      uint32_t mask_folded_id = XNN_INVALID_VALUE_ID;
      TF_LITE_ENSURE_OK(
          logging_context,
          DefineStaticReshape(
              subgraph, logging_context,
              std::array<size_t, 4>{shapes.mask_dims_4d[0], n_kv, g, 0},
              core_mask_id, &mask_folded_id));
      core_mask_id = mask_folded_id;
    }
  } else if (is_gqa) {
    const size_t g = n_q / n_kv;
    uint32_t q_5d_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineStaticReshape(subgraph, logging_context,
                            std::array<size_t, 5>{b, n_kv, g, t, h}, core_q_id,
                            &q_5d_id));
    core_q_id = q_5d_id;

    uint32_t k_5d_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineStaticReshape(subgraph, logging_context,
                            std::array<size_t, 5>{b, n_kv, 1, 0, h}, core_k_id,
                            &k_5d_id));
    core_k_id = k_5d_id;

    uint32_t v_5d_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineStaticReshape(subgraph, logging_context,
                            std::array<size_t, 5>{b, n_kv, 1, h, 0}, core_v_id,
                            &v_5d_id));
    core_v_id = v_5d_id;

    if (core_mask_id != XNN_INVALID_VALUE_ID) {
      const size_t m_b = shapes.mask_dims_4d[0];
      const size_t m_n = shapes.mask_dims_4d[1];
      const size_t m_t = shapes.mask_dims_4d[2];
      // Masks with rank <= 2, or with m_b == 1 and m_n == 1, right-align and
      // broadcast natively into 5D [B, N_kv, g, T, S] without reshaping.
      if (m_n > 1 || (shapes.mask_rank == 4 && m_b > 1)) {
        uint32_t mask_5d_id = XNN_INVALID_VALUE_ID;
        TF_LITE_ENSURE_OK(
            logging_context,
            DefineStaticReshape(
                subgraph, logging_context,
                std::array<size_t, 5>{m_b, (m_n == 1) ? size_t{1} : n_kv,
                                      (m_n == 1) ? size_t{1} : g, m_t, 0},
                core_mask_id, &mask_5d_id));
        core_mask_id = mask_5d_id;
      }
    }
  }

  const bool need_output_postprocess = is_seq_major || is_gqa;
  if (need_output_postprocess) {
    core_out_id = XNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_OK(
        logging_context,
        DefineFp32Tensor(subgraph, logging_context, nullptr, &core_out_id));
  }

  TF_LITE_ENSURE_OK(
      logging_context,
      DefineAttentionCore(subgraph, logging_context, SdpaOpName(shapes.layout),
                          node_index, core_q_id, core_k_id, core_v_id,
                          core_mask_id, core_out_id, is_mqa, scale_ptr,
                          scale_val, has_cap, cap_ptr, cap_val));

  if (!need_output_postprocess) {
    return kTfLiteOk;
  }

  if (is_decode_gqa) {
    // [B, N_kv, g, H] matches both [B, 1, N_q, H] (seq-major) and
    // [B, N_q, 1, H] (transposed) in memory, so a single reshape suffices.
    const std::array<size_t, 4> out_dims =
        is_seq_major ? std::array<size_t, 4>{b, 1, n_q, h}
                     : std::array<size_t, 4>{b, n_q, 1, h};
    uint32_t target_id = output_id;
    return DefineStaticReshape(subgraph, logging_context, out_dims, core_out_id,
                               &target_id);
  }

  uint32_t bnth_out_id = core_out_id;
  if (is_gqa) {
    uint32_t reshaped_id = is_seq_major ? XNN_INVALID_VALUE_ID : output_id;
    TF_LITE_ENSURE_OK(logging_context,
                      DefineStaticReshape(subgraph, logging_context,
                                          std::array<size_t, 4>{b, n_q, t, h},
                                          core_out_id, &reshaped_id));
    if (!is_seq_major) {
      return kTfLiteOk;
    }
    bnth_out_id = reshaped_id;
  }

  // BNTH -> BTNH.
  uint32_t target_id = output_id;
  return DefineStaticTranspose4D(subgraph, logging_context,
                                 std::array<size_t, 4>{0, 2, 1, 3}, bnth_out_id,
                                 &target_id);
}

}  // namespace

bool IsOdmlSdpaNode(const TfLiteRegistration* registration,
                    const TfLiteNode* node) {
  return MatchOdmlSdpaNode(registration, node, /*layout_out=*/nullptr,
                           /*attr_buffer=*/nullptr,
                           /*attr_buffer_size=*/nullptr);
}

TfLiteStatus VisitStaticSdpaNode(
    xnn_subgraph_t subgraph, TfLiteContext* context, int node_index,
    const TfLiteNode* node, const TfLiteRegistration* registration,
    const std::unordered_map<int, uint32_t>& input_output_tensors) {
  SdpaLayout layout = SdpaLayout::kSeqMajor;
  const uint8_t* attr_buffer = nullptr;
  size_t attr_buffer_size = 0;
  TF_LITE_ENSURE(context, MatchOdmlSdpaNode(registration, node, &layout,
                                            &attr_buffer, &attr_buffer_size));
  SdpaInputs inputs;
  TF_LITE_ENSURE(context, ParseSdpaInputs(context, node, &inputs));
  SdpaAttributes attrs;
  TF_LITE_ENSURE(context, ParseSdpaAttributes(attr_buffer, attr_buffer_size,
                                              layout, &attrs));
  SdpaShapes shapes;
  TF_LITE_ENSURE_OK(
      context,
      ValidateSdpaTensors(context, layout, inputs, node->outputs->data[0],
                          /*require_param=*/false,
                          /*allow_bool_mask=*/false, &shapes));
  if (subgraph == nullptr) {
    return kTfLiteOk;
  }

  const uint32_t query_id = input_output_tensors.at(inputs.q_index);
  const uint32_t key_id = input_output_tensors.at(inputs.k_index);
  const uint32_t value_id = input_output_tensors.at(inputs.v_index);
  const uint32_t atten_mask_id =
      (inputs.mask_index != kTfLiteOptionalTensor)
          ? input_output_tensors.at(inputs.mask_index)
          : XNN_INVALID_VALUE_ID;
  const uint32_t output_id = input_output_tensors.at(node->outputs->data[0]);
  const float scale_val =
      attrs.scale_specified ? attrs.scale : DefaultSdpaScale(shapes);
  const float* scale_ptr = attrs.scale_specified ? attrs.scale_ptr : nullptr;
  return DefineLayoutAdaptedAttentionSubgraph(
      subgraph, context, node_index, shapes, query_id, key_id, value_id,
      atten_mask_id, output_id, scale_ptr, scale_val, attrs.has_logit_cap,
      attrs.has_logit_cap ? attrs.cap_ptr : nullptr, attrs.logit_cap);
}

class RuntimeSdpaDelegateKernel::Impl {
 public:
  static constexpr uint32_t kQueryExternalId = 0;
  static constexpr uint32_t kKeyExternalId = 1;
  static constexpr uint32_t kValueExternalId = 2;
  static constexpr uint32_t kOutputExternalId = 3;
  static constexpr uint32_t kMaskExternalId = 4;
  static constexpr size_t kExtraFloats =
      (XNN_EXTRA_BYTES + sizeof(float) - 1) / sizeof(float);

  static std::unique_ptr<Impl> Create(TfLiteContext* context,
                                      const TfLiteDelegateParams* params,
                                      Options options) {
    if (context == nullptr || params == nullptr ||
        params->nodes_to_replace == nullptr ||
        params->nodes_to_replace->size != 1) {
      return nullptr;
    }
    const int node_index = params->nodes_to_replace->data[0];
    TfLiteNode* node = nullptr;
    TfLiteRegistration* registration = nullptr;
    if (context->GetNodeAndRegistration(context, node_index, &node,
                                        &registration) != kTfLiteOk) {
      return nullptr;
    }
    SdpaLayout layout = SdpaLayout::kSeqMajor;
    const uint8_t* attr_buffer = nullptr;
    size_t attr_buffer_size = 0;
    if (!MatchOdmlSdpaNode(registration, node, &layout, &attr_buffer,
                           &attr_buffer_size)) {
      return nullptr;
    }
    SdpaInputs inputs;
    SdpaAttributes attrs;
    SdpaShapes shapes;
    if (!node || !node->outputs || !ParseSdpaInputs(context, node, &inputs) ||
        inputs.param_index == kTfLiteOptionalTensor ||
        !ParseSdpaAttributes(attr_buffer, attr_buffer_size, layout, &attrs) ||
        ValidateSdpaTensors(context, layout, inputs, node->outputs->data[0],
                            /*require_param=*/true, /*allow_bool_mask=*/true,
                            &shapes) != kTfLiteOk) {
      return nullptr;
    }

    auto impl =
        std::unique_ptr<Impl>(new Impl(std::move(options), node_index, inputs,
                                       node->outputs->data[0], attrs, shapes));
    if (impl->BuildRuntime(context) != kTfLiteOk) {
      return nullptr;
    }
    return impl;
  }

  ~Impl() {
    if (workspace_mutex_ != nullptr && runtime_ != nullptr) {
      std::lock_guard<std::mutex> lock(  // NOLINT: We don't have `absl::Mutex`.
          *workspace_mutex_);
      runtime_.reset();
    }
  }

  TfLiteStatus Prepare(TfLiteContext* context) {
    SdpaShapes new_shapes;
    TF_LITE_ENSURE_OK(
        context, ValidateSdpaTensors(context, shapes_.layout, inputs_,
                                     output_index_, /*require_param=*/true,
                                     /*allow_bool_mask=*/true, &new_shapes));

    TfLiteTensor& output = context->tensors[output_index_];
    const std::array<int, 4> expected_out_dims =
        (new_shapes.layout == SdpaLayout::kSeqMajor)
            ? std::array<int, 4>{static_cast<int>(new_shapes.batch),
                                 static_cast<int>(new_shapes.input_seq_len),
                                 static_cast<int>(new_shapes.q_heads),
                                 static_cast<int>(new_shapes.head_dim)}
            : std::array<int, 4>{static_cast<int>(new_shapes.batch),
                                 static_cast<int>(new_shapes.q_heads),
                                 static_cast<int>(new_shapes.input_seq_len),
                                 static_cast<int>(new_shapes.head_dim)};
    const bool output_shape_matches =
        output.dims != nullptr && output.dims->size == 4 &&
        output.dims->data[0] == expected_out_dims[0] &&
        output.dims->data[1] == expected_out_dims[1] &&
        output.dims->data[2] == expected_out_dims[2] &&
        output.dims->data[3] == expected_out_dims[3];
    if (!output_shape_matches) {
      TfLiteIntArray* output_shape = TfLiteIntArrayCreate(4);
      TF_LITE_ENSURE(context, output_shape != nullptr);
      for (int i = 0; i < 4; ++i) {
        output_shape->data[i] = expected_out_dims[i];
      }
      TF_LITE_ENSURE_OK(context,
                        context->ResizeTensor(context, &output, output_shape));
    }

    bool mask_outer_dims_changed = (new_shapes.mask_rank != shapes_.mask_rank);
    if (!mask_outer_dims_changed && new_shapes.mask_rank > 1) {
      for (size_t d = 0; d + 1 < new_shapes.mask_rank; ++d) {
        if (new_shapes.mask_dims[d] != shapes_.mask_dims[d]) {
          mask_outer_dims_changed = true;
          break;
        }
      }
    }
    const bool need_rebuild =
        runtime_ == nullptr || new_shapes.batch != shapes_.batch ||
        new_shapes.input_seq_len != shapes_.input_seq_len ||
        new_shapes.q_heads != shapes_.q_heads ||
        new_shapes.kv_heads != shapes_.kv_heads ||
        new_shapes.head_dim != shapes_.head_dim || mask_outer_dims_changed;

    shapes_ = new_shapes;
    if (need_rebuild) {
      if (!scale_specified_) {
        scale_ = DefaultSdpaScale(shapes_);
      }
      TF_LITE_ENSURE_OK(context, BuildRuntime(context));
    }

    // Pre-size the shared workspace at full S_max so runtime shrinking never
    // needs to grow the workspace during Invoke().
    {
      std::lock_guard<std::mutex> lock(  // NOLINT: We don't have `absl::Mutex`.
          *workspace_mutex_);
      TF_LITE_ENSURE(context, runtime_ != nullptr);
      const RuntimeSdpaExternalDims ext =
          ComputeRuntimeSdpaExternalDims(shapes_, shapes_.max_seq_len);
      TF_LITE_ENSURE_EQ(
          context, xnn_status_success,
          xnn_reshape_external_value(runtime_.get(), kQueryExternalId,
                                     ext.q.num_dims, ext.q.dims.data()));
      TF_LITE_ENSURE_EQ(
          context, xnn_status_success,
          xnn_reshape_external_value(runtime_.get(), kKeyExternalId,
                                     ext.k.num_dims, ext.k.dims.data()));
      TF_LITE_ENSURE_EQ(
          context, xnn_status_success,
          xnn_reshape_external_value(runtime_.get(), kValueExternalId,
                                     ext.v.num_dims, ext.v.dims.data()));
      if (inputs_.mask_index != kTfLiteOptionalTensor) {
        TF_LITE_ENSURE_EQ(context, xnn_status_success,
                          xnn_reshape_external_value(
                              runtime_.get(), kMaskExternalId,
                              ext.mask.num_dims, ext.mask.dims.data()));
      }
      if (xnn_reshape_runtime(runtime_.get()) != xnn_status_success) {
        TF_LITE_KERNEL_LOG(
            context, "XNNPack delegate failed to reshape dynamic SDPA runtime");
        return kTfLiteError;
      }
    }

    last_s_active_ = shapes_.max_seq_len;
    need_setup_ = true;
    cached_external_ptrs_.fill(nullptr);
    return kTfLiteOk;
  }

  TfLiteStatus Invoke(TfLiteContext* context) {
    const TfLiteTensor& q = context->tensors[inputs_.q_index];
    const TfLiteTensor& k = context->tensors[inputs_.k_index];
    const TfLiteTensor& v = context->tensors[inputs_.v_index];
    const TfLiteTensor& param = context->tensors[inputs_.param_index];
    TfLiteTensor& output = context->tensors[output_index_];

    TF_LITE_ENSURE(context, q.data.raw != nullptr && k.data.raw != nullptr &&
                                v.data.raw != nullptr &&
                                output.data.raw != nullptr);

    size_t s_active = shapes_.max_seq_len;
    const int64_t num_param_elements = NumElements(&param);
    if (num_param_elements > 0 && param.data.raw != nullptr) {
      const size_t index = (num_param_elements >= 2) ? 1 : 0;
      int64_t active_tokens = 0;
      if (param.type == kTfLiteInt32 &&
          param.bytes >= (index + 1) * sizeof(int32_t)) {
        active_tokens = reinterpret_cast<const int32_t*>(param.data.raw)[index];
      } else if (param.type == kTfLiteInt64 &&
                 param.bytes >= (index + 1) * sizeof(int64_t)) {
        active_tokens = reinterpret_cast<const int64_t*>(param.data.raw)[index];
      }
      if (active_tokens > 0) {
        s_active = std::min<size_t>(static_cast<size_t>(active_tokens),
                                    shapes_.max_seq_len);
      }
    }

    std::lock_guard<std::mutex> lock(  // NOLINT: We don't have `absl::Mutex`.
        *workspace_mutex_);
    if (runtime_ == nullptr) {
      TF_LITE_KERNEL_LOG(context, "XNNPACK dynamic SDPA runtime is null.");
      return kTfLiteError;
    }

    void* q_ptr = q.data.raw;
    void* k_ptr = k.data.raw;
    void* v_ptr = v.data.raw;
    void* out_ptr = output.data.raw;
    void* mask_ptr = nullptr;

    // Slice K and V along the sequence axis. When outer_slices == 1 (or
    // s_active == max_seq_len), the active prefix is contiguous at offset 0 so
    // we pass the TFLite tensor pointer directly (zero copy).
    if (s_active < shapes_.max_seq_len) {
      const size_t k_outer_slices = (shapes_.layout == SdpaLayout::kSeqMajor)
                                        ? shapes_.batch
                                        : (shapes_.batch * shapes_.kv_heads);
      const size_t k_inner_floats = (shapes_.layout == SdpaLayout::kSeqMajor)
                                        ? (shapes_.kv_heads * shapes_.head_dim)
                                        : shapes_.head_dim;
      if (k_outer_slices > 1) {
        TF_LITE_ENSURE_OK(
            context,
            SliceFloatsToScratch(
                context, threadpool_, k, shapes_.kv_full_bytes, k_outer_slices,
                shapes_.max_seq_len * k_inner_floats, s_active * k_inner_floats,
                kExtraFloats, scratch_->k_scratch, &k_ptr));
      }

      const size_t v_outer_slices =
          (shapes_.layout == SdpaLayout::kSeqMajor)
              ? shapes_.batch
              : (shapes_.batch * shapes_.kv_heads * shapes_.head_dim);
      const size_t v_inner_floats = (shapes_.layout == SdpaLayout::kSeqMajor)
                                        ? (shapes_.kv_heads * shapes_.head_dim)
                                        : 1;
      if (v_outer_slices > 1) {
        TF_LITE_ENSURE_OK(
            context,
            SliceFloatsToScratch(
                context, threadpool_, v, shapes_.kv_full_bytes, v_outer_slices,
                shapes_.max_seq_len * v_inner_floats, s_active * v_inner_floats,
                kExtraFloats, scratch_->v_scratch, &v_ptr));
      }
    }

    if (inputs_.mask_index != kTfLiteOptionalTensor) {
      const TfLiteTensor& mask = context->tensors[inputs_.mask_index];
      TF_LITE_ENSURE(context, mask.data.raw != nullptr);
      if (shapes_.mask_is_bool) {
        TF_LITE_ENSURE_OK(
            context, ConvertBoolMaskToScratch(
                         context, threadpool_, mask, shapes_.mask_input_bytes,
                         shapes_.outer_mask_rows, shapes_.max_seq_len, s_active,
                         kExtraFloats, scratch_->mask_scratch, &mask_ptr));
      } else if (shapes_.outer_mask_rows > 1 &&
                 s_active < shapes_.max_seq_len) {
        TF_LITE_ENSURE_OK(
            context, SliceFloatsToScratch(
                         context, threadpool_, mask, shapes_.mask_input_bytes,
                         shapes_.outer_mask_rows, shapes_.max_seq_len, s_active,
                         kExtraFloats, scratch_->mask_scratch, &mask_ptr));
      } else {
        mask_ptr = mask.data.raw;
      }
    }

    if (s_active != last_s_active_) {
      last_s_active_ = 0;
      need_setup_ = true;
      const RuntimeSdpaExternalDims ext =
          ComputeRuntimeSdpaExternalDims(shapes_, s_active);
      if (xnn_reshape_external_value(runtime_.get(), kKeyExternalId,
                                     ext.k.num_dims,
                                     ext.k.dims.data()) != xnn_status_success ||
          xnn_reshape_external_value(runtime_.get(), kValueExternalId,
                                     ext.v.num_dims,
                                     ext.v.dims.data()) != xnn_status_success) {
        TF_LITE_KERNEL_LOG(context,
                           "failed to reshape XNNPACK dynamic SDPA K/V values");
        return kTfLiteError;
      }
      if (inputs_.mask_index != kTfLiteOptionalTensor) {
        if (xnn_reshape_external_value(
                runtime_.get(), kMaskExternalId, ext.mask.num_dims,
                ext.mask.dims.data()) != xnn_status_success) {
          TF_LITE_KERNEL_LOG(
              context, "failed to reshape XNNPACK dynamic SDPA mask value");
          return kTfLiteError;
        }
      }
      if (xnn_reshape_runtime(runtime_.get()) != xnn_status_success) {
        TF_LITE_KERNEL_LOG(context,
                           "failed to reshape XNNPACK dynamic SDPA runtime");
        return kTfLiteError;
      }
      last_s_active_ = s_active;
    }

    const size_t num_external =
        (inputs_.mask_index != kTfLiteOptionalTensor) ? 5 : 4;
    const std::array<void*, 5> current_ptrs = {q_ptr, k_ptr, v_ptr, out_ptr,
                                               mask_ptr};
    if (!need_setup_) {
      for (size_t i = 0; i < num_external; ++i) {
        if (current_ptrs[i] != cached_external_ptrs_[i]) {
          need_setup_ = true;
          break;
        }
      }
    }
    if (need_setup_) {
      std::array<xnn_external_value, 5> external_values;
      external_values[0] = {kQueryExternalId, q_ptr};
      external_values[1] = {kKeyExternalId, k_ptr};
      external_values[2] = {kValueExternalId, v_ptr};
      external_values[3] = {kOutputExternalId, out_ptr};
      if (inputs_.mask_index != kTfLiteOptionalTensor) {
        external_values[4] = {kMaskExternalId, mask_ptr};
      }
      if (xnn_setup_runtime_v2(runtime_.get(), num_external,
                               external_values.data()) != xnn_status_success) {
        TF_LITE_KERNEL_LOG(context,
                           "failed to setup XNNPACK dynamic SDPA runtime");
        return kTfLiteError;
      }
      cached_external_ptrs_ = current_ptrs;
      need_setup_ = false;
    }

    if (xnn_invoke_runtime(runtime_.get()) != xnn_status_success) {
      TF_LITE_KERNEL_LOG(context,
                         "failed to invoke XNNPACK dynamic SDPA runtime");
      return kTfLiteError;
    }

    if (context->profiler != nullptr && add_events_to_profiler_ != nullptr) {
      if (add_events_to_profiler_(
              reinterpret_cast<Profiler*>(context->profiler), runtime_.get()) !=
          kTfLiteOk) {
        TF_LITE_KERNEL_LOG(context,
                           "failed to get XNNPACK profile information.");
      }
    }
    return kTfLiteOk;
  }

 private:
  Impl(Options options, int node_index, const SdpaInputs& inputs,
       int output_index, const SdpaAttributes& attrs, const SdpaShapes& shapes)
      : node_index_(node_index),
        inputs_(inputs),
        output_index_(output_index),
        scale_specified_(attrs.scale_specified),
        scale_(attrs.scale_specified ? attrs.scale : DefaultSdpaScale(shapes)),
        logit_cap_(attrs.logit_cap),
        has_logit_cap_(attrs.has_logit_cap),
        shapes_(shapes),
        workspace_(options.workspace),
        threadpool_(options.threadpool),
        runtime_flags_(options.runtime_flags),
        consistent_arithmetic_(options.consistent_arithmetic),
        add_events_to_profiler_(options.add_events_to_profiler),
        workspace_mutex_(
            options.workspace_mutex != nullptr
                ? std::move(options.workspace_mutex)
                : std::make_shared<std::mutex>()),  // NOLINT: We don't have
                                                    // `absl::Mutex`.
        scratch_(options.scratch != nullptr ? std::move(options.scratch)
                                            : std::make_shared<Scratch>()) {}

  TfLiteStatus BuildRuntime(TfLiteContext* context) {
    const bool has_mask = (inputs_.mask_index != kTfLiteOptionalTensor);
    const uint32_t num_external = has_mask ? 5 : 4;
    xnn_subgraph_t subgraph_ptr = nullptr;
    if (xnn_create_subgraph(/*external_value_ids=*/num_external, /*flags=*/0,
                            &subgraph_ptr) != xnn_status_success) {
      TF_LITE_KERNEL_LOG(context,
                         "failed to create XNNPACK subgraph for dynamic SDPA");
      return kTfLiteError;
    }
    std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> subgraph(
        subgraph_ptr, &xnn_delete_subgraph);

    const RuntimeSdpaExternalDims ext =
        ComputeRuntimeSdpaExternalDims(shapes_, shapes_.max_seq_len);
    uint32_t q_id = XNN_INVALID_VALUE_ID;
    uint32_t k_id = XNN_INVALID_VALUE_ID;
    uint32_t v_id = XNN_INVALID_VALUE_ID;
    uint32_t out_id = XNN_INVALID_VALUE_ID;
    uint32_t mask_id = XNN_INVALID_VALUE_ID;

    TF_LITE_ENSURE_EQ(
        context, xnn_status_success,
        xnn_define_tensor_value(subgraph.get(), xnn_datatype_fp32,
                                ext.q.num_dims, ext.q.dims.data(),
                                /*data=*/nullptr, kQueryExternalId,
                                XNN_VALUE_FLAG_EXTERNAL_INPUT, &q_id));
    TF_LITE_ENSURE_EQ(
        context, xnn_status_success,
        xnn_define_tensor_value(subgraph.get(), xnn_datatype_fp32,
                                ext.k.num_dims, ext.k.dims.data(),
                                /*data=*/nullptr, kKeyExternalId,
                                XNN_VALUE_FLAG_EXTERNAL_INPUT, &k_id));
    TF_LITE_ENSURE_EQ(
        context, xnn_status_success,
        xnn_define_tensor_value(subgraph.get(), xnn_datatype_fp32,
                                ext.v.num_dims, ext.v.dims.data(),
                                /*data=*/nullptr, kValueExternalId,
                                XNN_VALUE_FLAG_EXTERNAL_INPUT, &v_id));
    TF_LITE_ENSURE_EQ(
        context, xnn_status_success,
        xnn_define_tensor_value(subgraph.get(), xnn_datatype_fp32,
                                ext.out.num_dims, ext.out.dims.data(),
                                /*data=*/nullptr, kOutputExternalId,
                                XNN_VALUE_FLAG_EXTERNAL_OUTPUT, &out_id));
    if (has_mask) {
      TF_LITE_ENSURE_EQ(
          context, xnn_status_success,
          xnn_define_tensor_value(subgraph.get(), xnn_datatype_fp32,
                                  ext.mask.num_dims, ext.mask.dims.data(),
                                  /*data=*/nullptr, kMaskExternalId,
                                  XNN_VALUE_FLAG_EXTERNAL_INPUT, &mask_id));
    }

    if (shapes_.layout == SdpaLayout::kTransposed) {
      // Transposed external values already carry target MQA / decode-GQA /
      // prefill-GQA / MHA shapes, requiring zero transposes and zero reshapes.
      const bool is_mqa = (shapes_.batch == 1 && shapes_.kv_heads == 1);
      TF_LITE_ENSURE_OK(
          context, DefineAttentionCore(
                       subgraph.get(), context, kOdmlSdpaTransposed,
                       node_index_, q_id, k_id, v_id, mask_id, out_id, is_mqa,
                       &scale_, scale_, has_logit_cap_,
                       has_logit_cap_ ? &logit_cap_ : nullptr, logit_cap_));
    } else {
      TF_LITE_ENSURE_OK(
          context,
          DefineLayoutAdaptedAttentionSubgraph(
              subgraph.get(), context, node_index_, shapes_, q_id, k_id, v_id,
              mask_id, out_id, &scale_, scale_, has_logit_cap_,
              has_logit_cap_ ? &logit_cap_ : nullptr, logit_cap_));
    }

    uint32_t flags = XNN_FLAG_DONT_SPIN_WORKERS;
    if (consistent_arithmetic_) {
      flags |= XNN_FLAG_SLOW_CONSISTENT_ARITHMETIC;
    }
    if (context->profiler != nullptr) {
      flags |= XNN_FLAG_BASIC_PROFILING;
    }
    flags |= runtime_flags_;

    xnn_runtime_t runtime_ptr = nullptr;
    {
      std::lock_guard<std::mutex> lock(  // NOLINT: We don't have `absl::Mutex`.
          *workspace_mutex_);
      const xnn_status status =
          xnn_create_runtime_v4(subgraph.get(), /*weights_cache=*/nullptr,
                                workspace_, threadpool_, flags, &runtime_ptr);
      if (status != xnn_status_success) {
        TF_LITE_KERNEL_LOG(context,
                           "failed to create XNNPACK runtime for dynamic SDPA");
        return kTfLiteError;
      }
      // Replace runtime_ under workspace_mutex_ before replacing subgraph_ so
      // the previous runtime is always destroyed before its subgraph.
      runtime_.reset(runtime_ptr);
    }
    subgraph_ = std::move(subgraph);
    last_s_active_ = 0;
    need_setup_ = true;
    cached_external_ptrs_.fill(nullptr);
    return kTfLiteOk;
  }

  int node_index_ = -1;
  SdpaInputs inputs_;
  int output_index_ = kTfLiteOptionalTensor;
  bool scale_specified_ = false;
  // Static scalar storage referenced by the XNNPACK subgraph; declared before
  // subgraph_ and runtime_ so these outlive both during destruction.
  float scale_ = 1.0f;
  float logit_cap_ = 0.0f;
  bool has_logit_cap_ = false;
  SdpaShapes shapes_;
  xnn_workspace_t workspace_ = nullptr;
  pthreadpool_t threadpool_ = nullptr;
  uint32_t runtime_flags_ = 0;
  bool consistent_arithmetic_ = false;
  TfLiteStatus (*add_events_to_profiler_)(Profiler*, xnn_runtime_t) = nullptr;
  std::shared_ptr<std::mutex>  // NOLINT: We don't have `absl::Mutex`.
      workspace_mutex_;
  std::shared_ptr<Scratch> scratch_;
  std::unique_ptr<xnn_subgraph, decltype(&xnn_delete_subgraph)> subgraph_{
      nullptr, &xnn_delete_subgraph};
  std::unique_ptr<xnn_runtime, decltype(&xnn_delete_runtime)> runtime_{
      nullptr, &xnn_delete_runtime};
  size_t last_s_active_ = 0;
  bool need_setup_ = true;
  std::array<void*, 5> cached_external_ptrs_ = {nullptr, nullptr, nullptr,
                                                nullptr, nullptr};
};

RuntimeSdpaDelegateKernel::RuntimeSdpaDelegateKernel(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

RuntimeSdpaDelegateKernel::~RuntimeSdpaDelegateKernel() = default;

bool RuntimeSdpaDelegateKernel::IsRuntimeSdpaNode(
    const TfLiteContext* context, const TfLiteRegistration* registration,
    const TfLiteNode* node) {
  if (!MatchOdmlSdpaNode(registration, node, /*layout_out=*/nullptr,
                         /*attr_buffer=*/nullptr,
                         /*attr_buffer_size=*/nullptr)) {
    return false;
  }
  SdpaInputs inputs;
  if (!ParseSdpaInputs(context, node, &inputs)) {
    return false;
  }
  return inputs.param_index != kTfLiteOptionalTensor;
}

TfLiteStatus RuntimeSdpaDelegateKernel::IsSupported(
    TfLiteContext* context, const TfLiteNode* node,
    const TfLiteRegistration* registration, int /*node_index*/) {
  SdpaLayout layout = SdpaLayout::kSeqMajor;
  const uint8_t* attr_buffer = nullptr;
  size_t attr_buffer_size = 0;
  TF_LITE_ENSURE(context, MatchOdmlSdpaNode(registration, node, &layout,
                                            &attr_buffer, &attr_buffer_size));
  SdpaInputs inputs;
  TF_LITE_ENSURE(context, ParseSdpaInputs(context, node, &inputs));
  TF_LITE_ENSURE(context, inputs.param_index != kTfLiteOptionalTensor);
  SdpaAttributes attrs;
  TF_LITE_ENSURE(context, ParseSdpaAttributes(attr_buffer, attr_buffer_size,
                                              layout, &attrs));
  return ValidateSdpaTensors(context, layout, inputs, node->outputs->data[0],
                             /*require_param=*/true,
                             /*allow_bool_mask=*/true, /*out=*/nullptr);
}

std::unique_ptr<RuntimeSdpaDelegateKernel> RuntimeSdpaDelegateKernel::Create(
    TfLiteContext* context, const TfLiteDelegateParams* params,
    Options options) {
  std::unique_ptr<Impl> impl =
      Impl::Create(context, params, std::move(options));
  if (impl == nullptr) {
    return nullptr;
  }
  return std::unique_ptr<RuntimeSdpaDelegateKernel>(
      new RuntimeSdpaDelegateKernel(std::move(impl)));
}

TfLiteStatus RuntimeSdpaDelegateKernel::Prepare(TfLiteContext* context) {
  return impl_->Prepare(context);
}

TfLiteStatus RuntimeSdpaDelegateKernel::Invoke(TfLiteContext* context) {
  return impl_->Invoke(context);
}

}  // namespace xnnpack
}  // namespace tflite

// NOLINTEND(*-runtime-unneeded-pointer-stability-check)
