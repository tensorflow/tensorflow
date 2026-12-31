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

#include "tensorflow/lite/delegates/ynnpack/cache_update.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>

#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/core/c/builtin_op_data.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/delegates/ynnpack/utils.h"
#include "tensorflow/lite/kernels/kernel_util.h"

namespace tflite {
namespace ynnpack {
namespace {

constexpr int kMinInputs = 5;
constexpr int kNumOutputs = 2;

struct CacheUpdateAttributes {
  bool is_ring_buffer = false;
  int k_cache_ts_idx = 2;
  int v_cache_ts_idx = 3;
  int k_update_ts_idx = 2;
  int v_update_ts_idx = 2;
  int token_index_offset_param_idx = 0;
};

size_t CacheElementSize(TfLiteType type) {
  switch (type) {
    case kTfLiteInt8:
    case kTfLiteUInt8:
    case kTfLiteBool:
      return 1;
    case kTfLiteFloat16:
    case kTfLiteBFloat16:
    case kTfLiteInt16:
    case kTfLiteUInt16:
      return 2;
    case kTfLiteFloat32:
    case kTfLiteInt32:
    case kTfLiteUInt32:
      return 4;
    case kTfLiteFloat64:
    case kTfLiteInt64:
    case kTfLiteUInt64:
      return 8;
    default:
      return 0;
  }
}

bool IsValidDenseTensor(const TfLiteTensor& t) {
  if (t.dims == nullptr || t.sparsity != nullptr) {
    return false;
  }
  int64_t n = 1;
  for (int i = 0; i < NumDimensions(&t); ++i) {
    const int d = SizeOfDimension(&t, i);
    if (d <= 0) {
      return false;
    }
    n *= d;
    if (n > std::numeric_limits<int32_t>::max()) {
      return false;
    }
  }
  return true;
}

bool ReadCacheUpdateAttributes(const TfLiteStablehloCompositeParams* params,
                               CacheUpdateAttributes* attr) {
  if (params->attributes == nullptr || params->attributes_size == 0) {
    return true;
  }
  if (!flexbuffers::VerifyBuffer(params->attributes, params->attributes_size)) {
    return false;
  }
  const flexbuffers::Reference root =
      flexbuffers::GetRoot(params->attributes, params->attributes_size);
  if (!root.IsMap()) {
    return false;
  }
  const flexbuffers::Map map = root.AsMap();
  auto read_ts_idx = [&](const char* key, int* value) {
    const flexbuffers::Reference ref = map[key];
    if (ref.IsNull()) return true;
    if (!ref.IsIntOrUint()) return false;
    const int64_t v = ref.AsInt64();
    if (v != 2 && v != 3) return false;
    *value = static_cast<int>(v);
    return true;
  };
  auto read_nonneg_int = [&](const char* key, int* value) {
    const flexbuffers::Reference ref = map[key];
    if (ref.IsNull()) return true;
    if (!ref.IsIntOrUint()) return false;
    const int64_t v = ref.AsInt64();
    if (v < 0 || v > 1024) return false;
    *value = static_cast<int>(v);
    return true;
  };
  const flexbuffers::Reference ring_ref = map["is_ring_buffer"];
  if (!ring_ref.IsNull()) {
    if (ring_ref.IsBool()) {
      attr->is_ring_buffer = ring_ref.AsBool();
    } else if (ring_ref.IsIntOrUint()) {
      attr->is_ring_buffer = ring_ref.AsInt64() != 0;
    } else {
      return false;
    }
  }
  return read_ts_idx("k_cache_ts_idx", &attr->k_cache_ts_idx) &&
         read_ts_idx("v_cache_ts_idx", &attr->v_cache_ts_idx) &&
         read_ts_idx("k_update_ts_idx", &attr->k_update_ts_idx) &&
         read_ts_idx("v_update_ts_idx", &attr->v_update_ts_idx) &&
         read_nonneg_int("token_index_offset_param_idx",
                         &attr->token_index_offset_param_idx);
}

bool ValidateShapesAndTypes(const TfLiteContext* context, const int* inputs,
                            int num_inputs, const int* outputs, int num_outputs,
                            const CacheUpdateAttributes& attr) {
  if (inputs == nullptr || outputs == nullptr || num_inputs < kMinInputs ||
      num_outputs != kNumOutputs) {
    return false;
  }
  for (int i = 0; i < kMinInputs; ++i) {
    if (inputs[i] < 0 || inputs[i] >= context->tensors_size) {
      return false;
    }
  }
  for (int i = 0; i < kNumOutputs; ++i) {
    if (outputs[i] < 0 || outputs[i] >= context->tensors_size) {
      return false;
    }
  }

  const TfLiteTensor& src_k = context->tensors[inputs[0]];
  const TfLiteTensor& src_v = context->tensors[inputs[1]];
  const TfLiteTensor& params = context->tensors[inputs[2]];
  const TfLiteTensor& cache_k = context->tensors[inputs[3]];
  const TfLiteTensor& cache_v = context->tensors[inputs[4]];
  const TfLiteTensor& out_k = context->tensors[outputs[0]];
  const TfLiteTensor& out_v = context->tensors[outputs[1]];

  if (!IsValidDenseTensor(src_k) || !IsValidDenseTensor(src_v) ||
      !IsValidDenseTensor(params) || !IsValidDenseTensor(cache_k) ||
      !IsValidDenseTensor(cache_v) || out_k.sparsity != nullptr ||
      out_v.sparsity != nullptr) {
    return false;
  }

  if (CacheElementSize(src_k.type) == 0 || CacheElementSize(src_v.type) == 0 ||
      cache_k.type != src_k.type || out_k.type != src_k.type ||
      cache_v.type != src_v.type || out_v.type != src_v.type ||
      !QuantizationParamsEqual(src_k, cache_k) ||
      !QuantizationParamsEqual(cache_k, out_k) ||
      !QuantizationParamsEqual(src_v, cache_v) ||
      !QuantizationParamsEqual(cache_v, out_v)) {
    return false;
  }
  if (params.type != kTfLiteInt32) {
    return false;
  }
  const int min_params = std::max(attr.is_ring_buffer ? 4 : 0,
                                  attr.token_index_offset_param_idx + 1);
  if (NumElements(&params) < min_params) {
    return false;
  }
  if (NumDimensions(&src_k) != 4 || NumDimensions(&src_v) != 4 ||
      NumDimensions(&cache_k) != 4 || NumDimensions(&cache_v) != 4) {
    return false;
  }
  const int k_cache_heads =
      SizeOfDimension(&cache_k, 0) * SizeOfDimension(&cache_k, 1);
  const int v_cache_heads =
      SizeOfDimension(&cache_v, 0) * SizeOfDimension(&cache_v, 1);
  const int k_src_heads =
      SizeOfDimension(&src_k, 0) * SizeOfDimension(&src_k, 1);
  const int v_src_heads =
      SizeOfDimension(&src_v, 0) * SizeOfDimension(&src_v, 1);
  if ((k_src_heads != 1 && k_src_heads != k_cache_heads) ||
      (v_src_heads != 1 && v_src_heads != v_cache_heads)) {
    return false;
  }
  if (SizeOfDimension(&src_k, 5 - attr.k_update_ts_idx) !=
          SizeOfDimension(&cache_k, 5 - attr.k_cache_ts_idx) ||
      SizeOfDimension(&src_v, 5 - attr.v_update_ts_idx) !=
          SizeOfDimension(&cache_v, 5 - attr.v_cache_ts_idx)) {
    return false;
  }
  return SizeOfDimension(&cache_k, attr.k_cache_ts_idx) > 0 &&
         SizeOfDimension(&cache_v, attr.v_cache_ts_idx) > 0;
}

template <typename ElemT>
void WriteCacheSlice(const ElemT* src, ElemT* dst, int num_cache_heads,
                     int num_src_heads, int cache_size, int head_dim,
                     int update_tokens, int cache_ts_idx, int update_ts_idx,
                     bool is_ring_buffer, int token_offset, int update_length) {
  const int effective_tokens =
      is_ring_buffer ? std::min(update_tokens, std::max(0, update_length))
                     : update_tokens;
  const size_t cache_head_stride =
      static_cast<size_t>(cache_size) * static_cast<size_t>(head_dim);
  const size_t src_head_stride =
      static_cast<size_t>(update_tokens) * static_cast<size_t>(head_dim);
  for (int h = 0; h < num_cache_heads; ++h) {
    const int src_h = h % num_src_heads;
    const ElemT* src_head = src + static_cast<size_t>(src_h) * src_head_stride;
    ElemT* dst_head = dst + static_cast<size_t>(h) * cache_head_stride;
    for (int t = 0; t < effective_tokens; ++t) {
      int64_t dst_t = static_cast<int64_t>(token_offset) + t;
      if (is_ring_buffer) {
        dst_t %= cache_size;
        if (dst_t < 0) {
          dst_t += cache_size;
        }
      } else if (dst_t < 0 || dst_t >= cache_size) {
        continue;
      }
      if (cache_ts_idx == 2 && update_ts_idx == 2) {
        std::memcpy(dst_head + static_cast<size_t>(dst_t) * head_dim,
                    src_head + static_cast<size_t>(t) * head_dim,
                    static_cast<size_t>(head_dim) * sizeof(ElemT));
      } else if (cache_ts_idx == 3 && update_ts_idx == 2) {
        const ElemT* s = src_head + static_cast<size_t>(t) * head_dim;
        for (int i = 0; i < head_dim; ++i) {
          dst_head[static_cast<size_t>(i) * cache_size + dst_t] = s[i];
        }
      } else if (cache_ts_idx == 2 && update_ts_idx == 3) {
        ElemT* d = dst_head + static_cast<size_t>(dst_t) * head_dim;
        for (int i = 0; i < head_dim; ++i) {
          d[i] = src_head[static_cast<size_t>(i) * update_tokens + t];
        }
      } else {
        for (int i = 0; i < head_dim; ++i) {
          dst_head[static_cast<size_t>(i) * cache_size + dst_t] =
              src_head[static_cast<size_t>(i) * update_tokens + t];
        }
      }
    }
  }
}

class CacheUpdateKernel {
 public:
  static std::unique_ptr<CacheUpdateKernel> Create(
      TfLiteContext* context, const TfLiteDelegateParams* params) {
    if (params == nullptr || params->nodes_to_replace == nullptr ||
        params->nodes_to_replace->size != 1) {
      return nullptr;
    }
    const int node_index = params->nodes_to_replace->data[0];
    TfLiteNode* node = nullptr;
    TfLiteRegistration* registration = nullptr;
    if (context->GetNodeAndRegistration(context, node_index, &node,
                                        &registration) != kTfLiteOk ||
        node == nullptr || node->inputs == nullptr ||
        node->outputs == nullptr || !IsCacheUpdate(registration, node)) {
      return nullptr;
    }
    const auto* composite_params =
        static_cast<const TfLiteStablehloCompositeParams*>(node->builtin_data);
    CacheUpdateAttributes attr;
    if (!ReadCacheUpdateAttributes(composite_params, &attr) ||
        !ValidateShapesAndTypes(context, node->inputs->data, node->inputs->size,
                                node->outputs->data, node->outputs->size,
                                attr)) {
      return nullptr;
    }
    return std::unique_ptr<CacheUpdateKernel>(
        new CacheUpdateKernel(node, attr));
  }

  TfLiteStatus Prepare(TfLiteContext* context) {
    if (!ValidateShapesAndTypes(context, inputs_, kMinInputs, outputs_,
                                kNumOutputs, attr_)) {
      return kTfLiteError;
    }
    for (int i = 0; i < kNumOutputs; ++i) {
      const TfLiteTensor& cache = context->tensors[inputs_[3 + i]];
      TfLiteTensor& out = context->tensors[outputs_[i]];
      if (out.dims == nullptr || !TfLiteIntArrayEqual(out.dims, cache.dims)) {
        TF_LITE_ENSURE_STATUS(context->ResizeTensor(
            context, &out, TfLiteIntArrayCopy(cache.dims)));
      }
    }
    return kTfLiteOk;
  }

  TfLiteStatus Invoke(TfLiteContext* context) {
    const TfLiteTensor& src_k = context->tensors[inputs_[0]];
    const TfLiteTensor& src_v = context->tensors[inputs_[1]];
    const TfLiteTensor& params = context->tensors[inputs_[2]];
    const TfLiteTensor& cache_k = context->tensors[inputs_[3]];
    const TfLiteTensor& cache_v = context->tensors[inputs_[4]];
    TfLiteTensor& out_k = context->tensors[outputs_[0]];
    TfLiteTensor& out_v = context->tensors[outputs_[1]];

    if (src_k.data.raw_const == nullptr || src_v.data.raw_const == nullptr ||
        params.data.raw_const == nullptr || cache_k.data.raw_const == nullptr ||
        cache_v.data.raw_const == nullptr || out_k.data.raw == nullptr ||
        out_v.data.raw == nullptr) {
      return kTfLiteError;
    }
    if (out_k.bytes != cache_k.bytes || out_v.bytes != cache_v.bytes) {
      return kTfLiteError;
    }

    if (out_k.data.raw != cache_k.data.raw && cache_k.bytes > 0) {
      std::memcpy(out_k.data.raw, cache_k.data.raw, cache_k.bytes);
    }
    if (out_v.data.raw != cache_v.data.raw && cache_v.bytes > 0) {
      std::memcpy(out_v.data.raw, cache_v.data.raw, cache_v.bytes);
    }

    const int32_t* param_data = params.data.i32;
    const int token_offset = param_data[attr_.token_index_offset_param_idx];
    const int update_length = attr_.is_ring_buffer ? param_data[3] : 0;

    auto dispatch = [&](const TfLiteTensor& src, const TfLiteTensor& cache,
                        TfLiteTensor& out, int cache_ts_idx,
                        int update_ts_idx) {
      const int cache_heads =
          SizeOfDimension(&cache, 0) * SizeOfDimension(&cache, 1);
      const int src_heads = SizeOfDimension(&src, 0) * SizeOfDimension(&src, 1);
      const int cache_size = SizeOfDimension(&cache, cache_ts_idx);
      const int head_dim = SizeOfDimension(&cache, 5 - cache_ts_idx);
      const int update_tokens = SizeOfDimension(&src, update_ts_idx);
      switch (CacheElementSize(src.type)) {
        case 1:
          WriteCacheSlice(reinterpret_cast<const uint8_t*>(src.data.raw_const),
                          reinterpret_cast<uint8_t*>(out.data.raw), cache_heads,
                          src_heads, cache_size, head_dim, update_tokens,
                          cache_ts_idx, update_ts_idx, attr_.is_ring_buffer,
                          token_offset, update_length);
          break;
        case 2:
          WriteCacheSlice(reinterpret_cast<const uint16_t*>(src.data.raw_const),
                          reinterpret_cast<uint16_t*>(out.data.raw),
                          cache_heads, src_heads, cache_size, head_dim,
                          update_tokens, cache_ts_idx, update_ts_idx,
                          attr_.is_ring_buffer, token_offset, update_length);
          break;
        case 4:
          WriteCacheSlice(reinterpret_cast<const uint32_t*>(src.data.raw_const),
                          reinterpret_cast<uint32_t*>(out.data.raw),
                          cache_heads, src_heads, cache_size, head_dim,
                          update_tokens, cache_ts_idx, update_ts_idx,
                          attr_.is_ring_buffer, token_offset, update_length);
          break;
        case 8:
          WriteCacheSlice(reinterpret_cast<const uint64_t*>(src.data.raw_const),
                          reinterpret_cast<uint64_t*>(out.data.raw),
                          cache_heads, src_heads, cache_size, head_dim,
                          update_tokens, cache_ts_idx, update_ts_idx,
                          attr_.is_ring_buffer, token_offset, update_length);
          break;
        default:
          break;
      }
    };

    dispatch(src_k, cache_k, out_k, attr_.k_cache_ts_idx,
             attr_.k_update_ts_idx);
    dispatch(src_v, cache_v, out_v, attr_.v_cache_ts_idx,
             attr_.v_update_ts_idx);
    return kTfLiteOk;
  }

 private:
  CacheUpdateKernel(const TfLiteNode* node, const CacheUpdateAttributes& attr)
      : attr_(attr) {
    for (int i = 0; i < kMinInputs; ++i) {
      inputs_[i] = node->inputs->data[i];
    }
    for (int i = 0; i < kNumOutputs; ++i) {
      outputs_[i] = node->outputs->data[i];
    }
  }

  CacheUpdateAttributes attr_;
  int inputs_[kMinInputs];
  int outputs_[kNumOutputs];
};

}  // namespace

bool IsCacheUpdate(const TfLiteRegistration* registration,
                   const TfLiteNode* node) {
  if (registration == nullptr || node == nullptr ||
      registration->builtin_code != kTfLiteBuiltinStablehloComposite ||
      node->builtin_data == nullptr) {
    return false;
  }
  const auto* composite_params =
      static_cast<const TfLiteStablehloCompositeParams*>(node->builtin_data);
  return composite_params->name != nullptr &&
         strcmp(composite_params->name, "odml.cache_update") == 0;
}

TfLiteStatus IsCacheUpdateSupported(const TfLiteRegistration* registration,
                                    const TfLiteNode* node,
                                    TfLiteContext* context) {
  TF_LITE_ENSURE(context, IsCacheUpdate(registration, node));
  TF_LITE_ENSURE(context, node->inputs != nullptr && node->outputs != nullptr);
  const auto* composite_params =
      static_cast<const TfLiteStablehloCompositeParams*>(node->builtin_data);
  CacheUpdateAttributes attr;
  TF_LITE_ENSURE(context, ReadCacheUpdateAttributes(composite_params, &attr));
  TF_LITE_ENSURE(context, ValidateShapesAndTypes(
                              context, node->inputs->data, node->inputs->size,
                              node->outputs->data, node->outputs->size, attr));
  return kTfLiteOk;
}

TfLiteRegistration GetCacheUpdateKernelRegistration() {
  TfLiteRegistration reg = {};
  reg.custom_name = "YNNPackCacheUpdate";
  reg.builtin_code = kTfLiteBuiltinDelegate;
  reg.free = [](TfLiteContext* context, void* buffer) {
    delete reinterpret_cast<CacheUpdateKernel*>(buffer);
  };
  reg.init = [](TfLiteContext* context, const char* buffer,
                size_t length) -> void* {
    const auto* params = reinterpret_cast<const TfLiteDelegateParams*>(buffer);
    auto kernel = CacheUpdateKernel::Create(context, params);
    if (!kernel) {
      return TfLiteKernelInitFailed();
    }
    return kernel.release();
  };
  reg.prepare = [](TfLiteContext* context, TfLiteNode* node) -> TfLiteStatus {
    if (node->user_data == nullptr) {
      return kTfLiteError;
    }
    return reinterpret_cast<CacheUpdateKernel*>(node->user_data)
        ->Prepare(context);
  };
  reg.invoke = [](TfLiteContext* context, TfLiteNode* node) -> TfLiteStatus {
    return reinterpret_cast<CacheUpdateKernel*>(node->user_data)
        ->Invoke(context);
  };
  return reg;
}

}  // namespace ynnpack
}  // namespace tflite
