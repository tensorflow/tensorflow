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
#include "tensorflow/lite/delegates/xnnpack/moe_delegate_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xnnpack.h"  // from @XNNPACK
#include "absl/base/thread_annotations.h"
#include "absl/synchronization/mutex.h"
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "pthreadpool.h"  // from @pthreadpool
#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/core/c/builtin_op_data.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/delegates/xnnpack/moe_block_scale.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"

namespace tflite {
namespace xnnpack {
namespace {

constexpr char kMoeCustomOp[] = "moe";
constexpr int kInvalidTensorId = -1;
constexpr uintptr_t kMoeXnnpackWorkspaceAlignment = 128;

struct MoeExpertsAttributes {
  enum class WeightType {
    kFp32,
    kInt8,
    kInt4,
    kInt2,
  };
  enum class Activation {
    kGelu,
    kGeluTanh,
    kSilu,
    // gpt-oss: (clamp(ff1, -limit, limit) + 1) * g * sigmoid(alpha * g) with
    // g = min(gate, limit).
    kSwigluOai,
  };

  int num_experts = 0;
  int num_active_experts = 0;
  int model_dim = 0;
  int hidden_dim = 0;
  WeightType weight_type = WeightType::kFp32;
  Activation activation = Activation::kGelu;
  float gate_softcap = 0.0f;
  float up_softcap = 0.0f;
  // Used by kSwigluOai only; the defaults are gpt-oss's.
  float swiglu_alpha = 1.702f;
  float swiglu_limit = 7.0f;
  // Scalar weight zero point read from kTfLiteBlockwiseQuantizationV2 on int2
  // weight tensors (e.g. -0.5f for centered int2).
  float weight_zero_point = 0.0f;
  int hidden_rot_q2_input_index = -1;
  int hidden_rot_q1_input_index = -1;
};

struct MoeExpertsAssignment {
  int token = 0;
  int route = 0;
};

struct MoeScaleView {
  const void* data = nullptr;
  size_t elements = 0;
  TfLiteType type = kTfLiteNoType;
};

inline bool IsSupportedScaleType(TfLiteType type) {
  return type == kTfLiteFloat32 || type == kTfLiteFloat16;
}

inline MoeScaleView MakeScaleView(const TfLiteContext* context, int tensor_id) {
  if (tensor_id == kInvalidTensorId) {
    return {};
  }
  const TfLiteTensor& tensor = context->tensors[tensor_id];
  return {tensor.data.raw, static_cast<size_t>(NumElements(&tensor)),
          tensor.type};
}

inline float ReadMoeScale(const MoeScaleView& scale, size_t index) {
  if (scale.type == kTfLiteFloat16) {
    return LoadMoeScale(static_cast<const uint16_t*>(scale.data), index);
  }
  return LoadMoeScale(static_cast<const float*>(scale.data), index);
}

// Scratch buffers used only during `Invoke()`. Sharing them across the MoE
// nodes belonging to the same delegate/subgraph avoids retaining ~35 MB per
// layer across all MoE layers.
struct MoeScratchBuffers {
  std::vector<int> expert_counts;
  std::vector<int> expert_offsets;
  std::vector<int> write_offsets;
  std::vector<int> normalized_experts;
  std::vector<MoeExpertsAssignment> assignments;
  std::vector<float> routed_src;
  std::vector<float> gate_up;
  std::vector<float> hidden;
  std::vector<float> hidden_rot_tmp;
  std::vector<float> hidden_rot_out;
  std::vector<float> down;
  std::vector<float> kernel_buffer;
  std::vector<char> workspace;
};

class MoeScratchPool {
 public:
  std::unique_ptr<MoeScratchBuffers> Acquire() {
    absl::MutexLock lock(mutex_);
    if (!free_list_.empty()) {
      std::unique_ptr<MoeScratchBuffers> buf = std::move(free_list_.back());
      free_list_.pop_back();
      return buf;
    }
    return std::make_unique<MoeScratchBuffers>();
  }

  void Release(std::unique_ptr<MoeScratchBuffers> buf) {
    if (buf == nullptr) {
      return;
    }
    absl::MutexLock lock(mutex_);
    free_list_.push_back(std::move(buf));
  }

 private:
  absl::Mutex mutex_;
  std::vector<std::unique_ptr<MoeScratchBuffers>> free_list_
      ABSL_GUARDED_BY(mutex_);
};

class ScopedScratchBuffers {
 public:
  explicit ScopedScratchBuffers(MoeScratchPool* pool)
      : pool_(pool), buf_(pool->Acquire()) {}

  ~ScopedScratchBuffers() { pool_->Release(std::move(buf_)); }

  ScopedScratchBuffers(const ScopedScratchBuffers&) = delete;
  ScopedScratchBuffers& operator=(const ScopedScratchBuffers&) = delete;

  MoeScratchBuffers* get() const { return buf_.get(); }

 private:
  MoeScratchPool* pool_;
  std::unique_ptr<MoeScratchBuffers> buf_;
};

std::shared_ptr<MoeScratchPool> GetOrCreateScratchPool(const void* key) {
  struct Registry {
    absl::Mutex mutex;
    std::unordered_map<const void*, std::weak_ptr<MoeScratchPool>> pools
        ABSL_GUARDED_BY(mutex);
  };
  static Registry* const registry = new Registry();

  absl::MutexLock lock(registry->mutex);
  auto it = registry->pools.find(key);
  if (it != registry->pools.end()) {
    if (std::shared_ptr<MoeScratchPool> existing = it->second.lock()) {
      return existing;
    }
  }
  for (auto iter = registry->pools.begin(); iter != registry->pools.end();) {
    if (iter->second.expired()) {
      iter = registry->pools.erase(iter);
    } else {
      ++iter;
    }
  }
  auto created = std::make_shared<MoeScratchPool>();
  registry->pools[key] = created;
  return created;
}

}  // namespace

class MoeExpertsDelegateKernel::Impl {
 public:
  using XnnOperatorPtr =
      std::unique_ptr<xnn_operator, decltype(&xnn_delete_operator)>;

  static bool IsMoeExpertsNode(const TfLiteRegistration* registration,
                               const TfLiteNode* node) {
    (void)node;
    return registration->builtin_code == kTfLiteBuiltinCustom &&
           registration->custom_name != nullptr &&
           std::strcmp(registration->custom_name, kMoeCustomOp) == 0;
  }

  static TfLiteStatus IsSupported(TfLiteContext* context,
                                  const TfLiteNode* node,
                                  const TfLiteRegistration* registration,
                                  int node_index) {
    if (!IsMoeExpertsNode(registration, node)) {
      return kTfLiteError;
    }
    MoeExpertsAttributes attr;
    if (!ReadAttributes(context, node, registration, node_index, &attr)) {
      return kTfLiteError;
    }
    if (node->inputs == nullptr || node->outputs == nullptr) {
      TF_LITE_KERNEL_LOG(context, "%s node #%d has null inputs or outputs",
                         kMoeCustomOp, node_index);
      return kTfLiteError;
    }
    const bool is_quantized =
        attr.weight_type == MoeExpertsAttributes::WeightType::kInt8 ||
        attr.weight_type == MoeExpertsAttributes::WeightType::kInt4 ||
        attr.weight_type == MoeExpertsAttributes::WeightType::kInt2;
    const int base_inputs = is_quantized ? 10 : 7;
    const int num_inputs = node->inputs->size;
    const int q2_idx = attr.hidden_rot_q2_input_index;
    const int q1_idx = attr.hidden_rot_q1_input_index;
    const int expected_inputs =
        base_inputs + (q2_idx >= 0 ? 1 : 0) + (q1_idx >= 0 ? 1 : 0);
    if (num_inputs != expected_inputs || node->outputs->size != 1) {
      TF_LITE_KERNEL_LOG(context, "%s node #%d expects %d inputs and 1 output",
                         kMoeCustomOp, node_index, expected_inputs);
      return kTfLiteError;
    }
    if ((q2_idx >= 0 && (q2_idx < base_inputs || q2_idx >= num_inputs)) ||
        (q1_idx >= 0 &&
         (q1_idx < base_inputs || q1_idx >= num_inputs || q1_idx == q2_idx))) {
      TF_LITE_KERNEL_LOG(
          context,
          "%s node #%d has out-of-range hidden_rot input indices (%d, %d)",
          kMoeCustomOp, node_index, q2_idx, q1_idx);
      return kTfLiteError;
    }
    const TfLiteTensor* src = &context->tensors[node->inputs->data[0]];
    const TfLiteTensor* top_weights = &context->tensors[node->inputs->data[1]];
    const TfLiteTensor* top_indices = &context->tensors[node->inputs->data[2]];
    const TfLiteTensor* output = &context->tensors[node->outputs->data[0]];

    if (src->type != kTfLiteFloat32 || top_weights->type != kTfLiteFloat32 ||
        top_indices->type != kTfLiteInt32 || output->type != kTfLiteFloat32) {
      TF_LITE_KERNEL_LOG(
          context,
          "%s node #%d requires fp32 activations and int32 top_indices",
          kMoeCustomOp, node_index);
      return kTfLiteError;
    }

    auto read_weight_zero_point = [&](const TfLiteTensor* t, const char* name,
                                      float* out_zp) -> bool {
      *out_zp = 0.0f;
      if (t->quantization.type != kTfLiteBlockwiseQuantizationV2 ||
          t->quantization.params == nullptr) {
        return true;
      }
      const auto* v2 = static_cast<const TfLiteBlockwiseQuantizationV2*>(
          t->quantization.params);
      if (v2->zero_point == kTfLiteOptionalTensor) {
        return true;
      }
      if (v2->zero_point < 0 ||
          static_cast<size_t>(v2->zero_point) >= context->tensors_size) {
        TF_LITE_KERNEL_LOG(
            context, "%s node #%d %s zero_point tensor index out of range",
            kMoeCustomOp, node_index, name);
        return false;
      }
      const TfLiteTensor& zp = context->tensors[v2->zero_point];
      if (zp.allocation_type != kTfLiteMmapRo || zp.dims == nullptr) {
        TF_LITE_KERNEL_LOG(
            context, "%s node #%d %s zero_point must be a constant tensor",
            kMoeCustomOp, node_index, name);
        return false;
      }
      const int num_elements = NumElements(&zp);
      if (num_elements < 0) {
        TF_LITE_KERNEL_LOG(context,
                           "%s node #%d %s zero_point has invalid dimensions",
                           kMoeCustomOp, node_index, name);
        return false;
      }
      auto check_zp_buffer = [&](size_t elem_size) -> bool {
        if (num_elements == 0) {
          return true;
        }
        if (zp.data.raw == nullptr ||
            zp.bytes < static_cast<size_t>(num_elements) * elem_size) {
          TF_LITE_KERNEL_LOG(
              context,
              "%s node #%d %s zero_point tensor has null or truncated data",
              kMoeCustomOp, node_index, name);
          return false;
        }
        return true;
      };
      if (zp.type == kTfLiteInt8) {
        if (!check_zp_buffer(sizeof(int8_t))) {
          return false;
        }
        for (int i = 0; i < num_elements; ++i) {
          if (zp.data.int8[i] != 0) {
            TF_LITE_KERNEL_LOG(context,
                               "%s node #%d %s non-zero int8 zero_point",
                               kMoeCustomOp, node_index, name);
            return false;
          }
        }
        return true;
      }
      if (zp.type == kTfLiteInt32) {
        if (!check_zp_buffer(sizeof(int32_t))) {
          return false;
        }
        for (int i = 0; i < num_elements; ++i) {
          if (zp.data.i32[i] != 0) {
            TF_LITE_KERNEL_LOG(context,
                               "%s node #%d %s non-zero int32 zero_point",
                               kMoeCustomOp, node_index, name);
            return false;
          }
        }
        return true;
      }
      if (zp.type == kTfLiteFloat32 &&
          attr.weight_type == MoeExpertsAttributes::WeightType::kInt2 &&
          num_elements > 0) {
        if (!check_zp_buffer(sizeof(float))) {
          return false;
        }
        const float zp0 = zp.data.f[0];
        if (!std::isfinite(zp0)) {
          TF_LITE_KERNEL_LOG(context,
                             "%s node #%d %s zero_point must be finite",
                             kMoeCustomOp, node_index, name);
          return false;
        }
        for (int i = 1; i < num_elements; ++i) {
          if (zp.data.f[i] != zp0) {
            TF_LITE_KERNEL_LOG(
                context, "%s node #%d %s requires uniform scalar zero_point",
                kMoeCustomOp, node_index, name);
            return false;
          }
        }
        *out_zp = zp0;
        return true;
      }
      TF_LITE_KERNEL_LOG(context,
                         "%s node #%d %s unsupported zero_point tensor type",
                         kMoeCustomOp, node_index, name);
      return false;
    };

    std::optional<float> expected_zp;
    auto check_weight_tensor = [&](int idx, size_t expected_elements,
                                   const char* name) -> bool {
      const TfLiteTensor* t = &context->tensors[node->inputs->data[idx]];
      if (attr.weight_type == MoeExpertsAttributes::WeightType::kFp32) {
        if (t->type != kTfLiteFloat32) {
          TF_LITE_KERNEL_LOG(context, "%s node #%d %s requires fp32 type",
                             kMoeCustomOp, node_index, name);
          return false;
        }
      } else if (attr.weight_type == MoeExpertsAttributes::WeightType::kInt8) {
        if (t->type != kTfLiteInt8) {
          TF_LITE_KERNEL_LOG(context, "%s node #%d %s requires int8 type",
                             kMoeCustomOp, node_index, name);
          return false;
        }
      } else if (attr.weight_type == MoeExpertsAttributes::WeightType::kInt4) {
        if (t->type != kTfLiteInt4 && t->type != kTfLiteInt8) {
          TF_LITE_KERNEL_LOG(context,
                             "%s node #%d %s requires int4 or int8 type",
                             kMoeCustomOp, node_index, name);
          return false;
        }
      } else if (attr.weight_type == MoeExpertsAttributes::WeightType::kInt2) {
        if (t->type != kTfLiteInt2 && t->type != kTfLiteInt8) {
          TF_LITE_KERNEL_LOG(context,
                             "%s node #%d %s requires int2 or int8 type",
                             kMoeCustomOp, node_index, name);
          return false;
        }
      }
      if (t->allocation_type != kTfLiteMmapRo) {
        TF_LITE_KERNEL_LOG(
            context, "%s node #%d %s (input #%d) must be a constant tensor",
            kMoeCustomOp, node_index, name, idx);
        return false;
      }
      if (t->dims == nullptr) {
        TF_LITE_KERNEL_LOG(context,
                           "%s node #%d %s (input #%d) has null dimensions",
                           kMoeCustomOp, node_index, name, idx);
        return false;
      }
      const int count = NumElements(t);
      const int expected_count =
          (t->type == kTfLiteInt8 &&
           attr.weight_type == MoeExpertsAttributes::WeightType::kInt4)
              ? static_cast<int>((expected_elements + 1) / 2)
          : (t->type == kTfLiteInt8 &&
             attr.weight_type == MoeExpertsAttributes::WeightType::kInt2)
              ? static_cast<int>((expected_elements + 3) / 4)
              : static_cast<int>(expected_elements);
      if (count != expected_count) {
        TF_LITE_KERNEL_LOG(
            context,
            "%s node #%d %s element count %d does not match expected %d",
            kMoeCustomOp, node_index, name, count, expected_count);
        return false;
      }
      if (is_quantized) {
        float zp = 0.0f;
        if (!read_weight_zero_point(t, name, &zp)) {
          return false;
        }
        if (!expected_zp.has_value()) {
          expected_zp = zp;
        } else if (*expected_zp != zp) {
          TF_LITE_KERNEL_LOG(context,
                             "%s node #%d weight zero points must match across "
                             "gate/ff1/linear",
                             kMoeCustomOp, node_index);
          return false;
        }
      }
      return true;
    };

    auto check_scale_tensor = [&](int idx, size_t num_rows,
                                  const char* name) -> bool {
      const TfLiteTensor* t = &context->tensors[node->inputs->data[idx]];
      if (!IsSupportedScaleType(t->type) ||
          t->allocation_type != kTfLiteMmapRo || t->dims == nullptr) {
        TF_LITE_KERNEL_LOG(
            context, "%s node #%d %s must be a constant fp32 or fp16 tensor",
            kMoeCustomOp, node_index, name);
        return false;
      }
      const int count = NumElements(t);
      // One scale per row is per-output-channel quantization; any exact
      // multiple of the row count is blockwise, with that multiple being the
      // number of blocks along the input axis.
      if (attr.weight_type == MoeExpertsAttributes::WeightType::kInt8 ||
          attr.weight_type == MoeExpertsAttributes::WeightType::kInt4 ||
          attr.weight_type == MoeExpertsAttributes::WeightType::kInt2) {
        if (count <= 0 || (static_cast<size_t>(count) % num_rows != 0)) {
          TF_LITE_KERNEL_LOG(
              context,
              "%s node #%d %s element count %d is not a multiple of rows %zu",
              kMoeCustomOp, node_index, name, count, num_rows);
          return false;
        }
      }
      return true;
    };

    auto check_per_expert_scale = [&](int idx, size_t expected_elements,
                                      const char* name) -> bool {
      const TfLiteTensor* t = &context->tensors[node->inputs->data[idx]];
      if (!IsSupportedScaleType(t->type) ||
          t->allocation_type != kTfLiteMmapRo || t->dims == nullptr ||
          NumElements(t) != static_cast<int>(expected_elements)) {
        TF_LITE_KERNEL_LOG(context,
                           "%s node #%d %s invalid per_expert_scale tensor",
                           kMoeCustomOp, node_index, name);
        return false;
      }
      return true;
    };

    const size_t hidden_dim = static_cast<size_t>(attr.hidden_dim);
    const size_t model_dim = static_cast<size_t>(attr.model_dim);
    const size_t num_experts = static_cast<size_t>(attr.num_experts);
    if (attr.weight_type == MoeExpertsAttributes::WeightType::kInt2 &&
        (model_dim % 4 != 0 || hidden_dim % 4 != 0)) {
      TF_LITE_KERNEL_LOG(
          context,
          "%s node #%d int2 weights require model_dim (%zu) and hidden_dim "
          "(%zu) to be multiples of 4",
          kMoeCustomOp, node_index, model_dim, hidden_dim);
      return kTfLiteError;
    }

    const size_t gate_ff1_elements = hidden_dim * num_experts * model_dim;
    const size_t linear_elements = model_dim * num_experts * hidden_dim;
    const size_t gate_ff1_rows = hidden_dim * num_experts;
    const size_t linear_rows = model_dim * num_experts;
    const size_t per_expert_scales = num_experts;

    int idx = 3;
    if (!check_weight_tensor(idx++, gate_ff1_elements, "gate_weight")) {
      return kTfLiteError;
    }
    if (is_quantized &&
        !check_scale_tensor(idx++, gate_ff1_rows, "gate_scale")) {
      return kTfLiteError;
    }
    if (!check_weight_tensor(idx++, gate_ff1_elements, "ff1_weight")) {
      return kTfLiteError;
    }
    if (is_quantized &&
        !check_scale_tensor(idx++, gate_ff1_rows, "ff1_scale")) {
      return kTfLiteError;
    }
    if (!check_weight_tensor(idx++, linear_elements, "linear_weight")) {
      return kTfLiteError;
    }
    if (is_quantized &&
        !check_scale_tensor(idx++, linear_rows, "linear_scale")) {
      return kTfLiteError;
    }
    if (!check_per_expert_scale(idx++, per_expert_scales, "per_expert_scale")) {
      return kTfLiteError;
    }
    if (q2_idx >= 0) {
      const int q2_tensor_id = node->inputs->data[q2_idx];
      if (q2_tensor_id < 0 ||
          static_cast<size_t>(q2_tensor_id) >= context->tensors_size) {
        TF_LITE_KERNEL_LOG(
            context, "%s node #%d hidden_rot_q2 tensor index out of range",
            kMoeCustomOp, node_index);
        return kTfLiteError;
      }
      const TfLiteTensor* q2 = &context->tensors[q2_tensor_id];
      if (!IsSupportedScaleType(q2->type) ||
          q2->allocation_type != kTfLiteMmapRo || q2->dims == nullptr ||
          q2->dims->size != 2 || q2->dims->data[0] != q2->dims->data[1] ||
          q2->dims->data[0] <= 0 ||
          hidden_dim % static_cast<size_t>(q2->dims->data[0]) != 0) {
        TF_LITE_KERNEL_LOG(context, "%s node #%d invalid hidden_rot_q2 tensor",
                           kMoeCustomOp, node_index);
        return kTfLiteError;
      }
      const size_t d = static_cast<size_t>(q2->dims->data[0]);
      if (q1_idx >= 0) {
        const int q1_tensor_id = node->inputs->data[q1_idx];
        if (q1_tensor_id < 0 ||
            static_cast<size_t>(q1_tensor_id) >= context->tensors_size) {
          TF_LITE_KERNEL_LOG(
              context, "%s node #%d hidden_rot_q1 tensor index out of range",
              kMoeCustomOp, node_index);
          return kTfLiteError;
        }
        const TfLiteTensor* q1 = &context->tensors[q1_tensor_id];
        const size_t expected_m = hidden_dim / d;
        if (!IsSupportedScaleType(q1->type) ||
            q1->allocation_type != kTfLiteMmapRo || q1->dims == nullptr ||
            q1->dims->size != 2 ||
            static_cast<size_t>(q1->dims->data[0]) != expected_m ||
            static_cast<size_t>(q1->dims->data[1]) != expected_m) {
          TF_LITE_KERNEL_LOG(context,
                             "%s node #%d invalid hidden_rot_q1 tensor",
                             kMoeCustomOp, node_index);
          return kTfLiteError;
        }
      }
    }
    return kTfLiteOk;
  }

  static std::unique_ptr<Impl> Create(TfLiteContext* context,
                                      const TfLiteDelegateParams* params,
                                      pthreadpool_t threadpool) {
    if (params->nodes_to_replace == nullptr ||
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
    if (node == nullptr ||
        IsSupported(context, node, registration, node_index) != kTfLiteOk) {
      return nullptr;
    }

    MoeExpertsAttributes attr;
    if (!ReadAttributes(context, node, registration, node_index, &attr)) {
      return nullptr;
    }
    if (attr.weight_type == MoeExpertsAttributes::WeightType::kInt2) {
      const TfLiteTensor* gate_weight =
          &context->tensors[node->inputs->data[3]];
      if (gate_weight->quantization.type == kTfLiteBlockwiseQuantizationV2 &&
          gate_weight->quantization.params != nullptr) {
        const auto* v2 = static_cast<const TfLiteBlockwiseQuantizationV2*>(
            gate_weight->quantization.params);
        if (v2->zero_point != kTfLiteOptionalTensor && v2->zero_point >= 0 &&
            static_cast<size_t>(v2->zero_point) < context->tensors_size) {
          const TfLiteTensor& zp = context->tensors[v2->zero_point];
          if (zp.type == kTfLiteFloat32 && NumElements(&zp) > 0 &&
              zp.data.f != nullptr && zp.bytes >= sizeof(float)) {
            attr.weight_zero_point = zp.data.f[0];
          }
        }
      }
    }

    XnnOperatorPtr gate_up_fc(nullptr, &xnn_delete_operator);
    XnnOperatorPtr linear_fc(nullptr, &xnn_delete_operator);
    if (!CreateDynamicFullyConnected(context, node_index, &gate_up_fc) ||
        !CreateDynamicFullyConnected(context, node_index, &linear_fc)) {
      return nullptr;
    }

    int gate_weight_id = kInvalidTensorId;
    int gate_scale_id = kInvalidTensorId;
    int ff1_weight_id = kInvalidTensorId;
    int ff1_scale_id = kInvalidTensorId;
    int linear_weight_id = kInvalidTensorId;
    int linear_scale_id = kInvalidTensorId;
    int per_expert_scale_id = kInvalidTensorId;
    int hidden_rot_q2_id = kInvalidTensorId;
    int hidden_rot_q1_id = kInvalidTensorId;
    if (attr.weight_type == MoeExpertsAttributes::WeightType::kInt8 ||
        attr.weight_type == MoeExpertsAttributes::WeightType::kInt4 ||
        attr.weight_type == MoeExpertsAttributes::WeightType::kInt2) {
      gate_weight_id = node->inputs->data[3];
      gate_scale_id = node->inputs->data[4];
      ff1_weight_id = node->inputs->data[5];
      ff1_scale_id = node->inputs->data[6];
      linear_weight_id = node->inputs->data[7];
      linear_scale_id = node->inputs->data[8];
      per_expert_scale_id = node->inputs->data[9];
    } else {
      gate_weight_id = node->inputs->data[3];
      ff1_weight_id = node->inputs->data[4];
      linear_weight_id = node->inputs->data[5];
      per_expert_scale_id = node->inputs->data[6];
    }
    if (attr.hidden_rot_q2_input_index >= 0) {
      hidden_rot_q2_id = node->inputs->data[attr.hidden_rot_q2_input_index];
    }
    if (attr.hidden_rot_q1_input_index >= 0) {
      hidden_rot_q1_id = node->inputs->data[attr.hidden_rot_q1_input_index];
    }

    const void* pool_key = params->delegate != nullptr
                               ? static_cast<const void*>(params->delegate)
                               : static_cast<const void*>(context);
    std::shared_ptr<MoeScratchPool> scratch_pool =
        GetOrCreateScratchPool(pool_key);

    return std::unique_ptr<Impl>(
        new Impl(attr, node->inputs->data[0], node->inputs->data[1],
                 node->inputs->data[2], gate_weight_id, gate_scale_id,
                 ff1_weight_id, ff1_scale_id, linear_weight_id, linear_scale_id,
                 per_expert_scale_id, hidden_rot_q2_id, hidden_rot_q1_id,
                 node->outputs->data[0], std::move(gate_up_fc),
                 std::move(linear_fc), threadpool, std::move(scratch_pool)));
  }

  TfLiteStatus Prepare(TfLiteContext* context) {
    const TfLiteTensor& src = context->tensors[src_id_];
    TfLiteTensor& output = context->tensors[output_id_];
    if (src.dims != nullptr && output.dims != nullptr &&
        !TfLiteIntArrayEqual(src.dims, output.dims)) {
      TfLiteIntArray* new_shape = TfLiteIntArrayCopy(src.dims);
      return context->ResizeTensor(context, &output, new_shape);
    }
    return kTfLiteOk;
  }

  TfLiteStatus Invoke(TfLiteContext* context) {
    const TfLiteTensor& src_tensor = context->tensors[src_id_];
    const TfLiteTensor& top_weights_tensor = context->tensors[top_weights_id_];
    const TfLiteTensor& top_indices_tensor = context->tensors[top_indices_id_];
    const TfLiteTensor& gate_weight_tensor = context->tensors[gate_weight_id_];
    const TfLiteTensor& ff1_weight_tensor = context->tensors[ff1_weight_id_];
    const TfLiteTensor& linear_weight_tensor =
        context->tensors[linear_weight_id_];
    TfLiteTensor& output_tensor = context->tensors[output_id_];

    const int src_elements = NumElements(&src_tensor);
    if (src_elements % attr_.model_dim != 0) {
      TF_LITE_KERNEL_LOG(context, "%s src element count is not divisible by %d",
                         kMoeCustomOp, attr_.model_dim);
      return kTfLiteError;
    }
    const int tokens = src_elements / attr_.model_dim;
    if (NumElements(&top_weights_tensor) != tokens * attr_.num_active_experts ||
        NumElements(&top_indices_tensor) != tokens * attr_.num_active_experts ||
        NumElements(&output_tensor) != tokens * attr_.model_dim) {
      TF_LITE_KERNEL_LOG(context,
                         "%s runtime tensor sizes do not match parsed attrs",
                         kMoeCustomOp);
      return kTfLiteError;
    }

    const float* src = GetTensorData<float>(&src_tensor);
    const float* top_weights = GetTensorData<float>(&top_weights_tensor);
    const int32_t* top_indices = GetTensorData<int32_t>(&top_indices_tensor);
    const void* gate_weight = gate_weight_tensor.data.raw;
    const MoeScaleView gate_scale = MakeScaleView(context, gate_scale_id_);
    const void* ff1_weight = ff1_weight_tensor.data.raw;
    const MoeScaleView ff1_scale = MakeScaleView(context, ff1_scale_id_);
    const void* linear_weight = linear_weight_tensor.data.raw;
    const MoeScaleView linear_scale = MakeScaleView(context, linear_scale_id_);
    const MoeScaleView per_expert_scale =
        MakeScaleView(context, per_expert_scale_id_);
    const MoeScaleView hidden_rot_q2 =
        MakeScaleView(context, hidden_rot_q2_id_);
    const MoeScaleView hidden_rot_q1 =
        MakeScaleView(context, hidden_rot_q1_id_);
    const size_t hidden_rot_d =
        hidden_rot_q2_id_ != kInvalidTensorId
            ? static_cast<size_t>(
                  context->tensors[hidden_rot_q2_id_].dims->data[0])
            : 0;
    float* output = GetTensorData<float>(&output_tensor);
    if (src == nullptr || top_weights == nullptr || top_indices == nullptr ||
        gate_weight == nullptr || ff1_weight == nullptr ||
        linear_weight == nullptr || per_expert_scale.data == nullptr ||
        output == nullptr) {
      TF_LITE_KERNEL_LOG(context, "%s received a null tensor data pointer",
                         kMoeCustomOp);
      return kTfLiteError;
    }
    if ((attr_.weight_type == MoeExpertsAttributes::WeightType::kInt8 ||
         attr_.weight_type == MoeExpertsAttributes::WeightType::kInt4 ||
         attr_.weight_type == MoeExpertsAttributes::WeightType::kInt2) &&
        (gate_scale.data == nullptr || ff1_scale.data == nullptr ||
         linear_scale.data == nullptr)) {
      TF_LITE_KERNEL_LOG(context,
                         "%s quantized mode received null scale pointers",
                         kMoeCustomOp);
      return kTfLiteError;
    }

    if ((hidden_rot_q2_id_ != kInvalidTensorId &&
         hidden_rot_q2.data == nullptr) ||
        (hidden_rot_q1_id_ != kInvalidTensorId &&
         hidden_rot_q1.data == nullptr)) {
      TF_LITE_KERNEL_LOG(
          context, "%s hidden rotation mode received null rotation pointers",
          kMoeCustomOp);
      return kTfLiteError;
    }

    ScopedScratchBuffers scratch_guard(scratch_pool_.get());
    MoeScratchBuffers* scratch = scratch_guard.get();

    std::fill(output, output + tokens * attr_.model_dim, 0.0f);
    const int dispatches = tokens * attr_.num_active_experts;
    if (!BuildExpertAssignments(context, top_indices, tokens, dispatches,
                                scratch)) {
      return kTfLiteError;
    }

    for (int expert = 0; expert < attr_.num_experts; ++expert) {
      const int begin = scratch->expert_offsets[expert];
      const int end = scratch->expert_offsets[expert + 1];
      const int routed_tokens = end - begin;
      if (routed_tokens == 0) {
        continue;
      }
      if (!RunExpert(context, expert, scratch->assignments.data() + begin,
                     routed_tokens, src, top_weights, gate_weight, gate_scale,
                     ff1_weight, ff1_scale, linear_weight, linear_scale,
                     per_expert_scale, hidden_rot_q2, hidden_rot_q1,
                     hidden_rot_d, output, scratch)) {
        return kTfLiteError;
      }
    }
    return kTfLiteOk;
  }

 private:
  Impl(MoeExpertsAttributes attr, int src_id, int top_weights_id,
       int top_indices_id, int gate_weight_id, int gate_scale_id,
       int ff1_weight_id, int ff1_scale_id, int linear_weight_id,
       int linear_scale_id, int per_expert_scale_id, int hidden_rot_q2_id,
       int hidden_rot_q1_id, int output_id, XnnOperatorPtr gate_up_fc,
       XnnOperatorPtr linear_fc, pthreadpool_t threadpool,
       std::shared_ptr<MoeScratchPool> scratch_pool)
      : attr_(attr),
        src_id_(src_id),
        top_weights_id_(top_weights_id),
        top_indices_id_(top_indices_id),
        gate_weight_id_(gate_weight_id),
        gate_scale_id_(gate_scale_id),
        ff1_weight_id_(ff1_weight_id),
        ff1_scale_id_(ff1_scale_id),
        linear_weight_id_(linear_weight_id),
        linear_scale_id_(linear_scale_id),
        per_expert_scale_id_(per_expert_scale_id),
        hidden_rot_q2_id_(hidden_rot_q2_id),
        hidden_rot_q1_id_(hidden_rot_q1_id),
        output_id_(output_id),
        gate_up_fc_(std::move(gate_up_fc)),
        linear_fc_(std::move(linear_fc)),
        threadpool_(threadpool),
        scratch_pool_(std::move(scratch_pool)) {}

  template <typename Fn>
  static void ParallelFor(pthreadpool_t threadpool, size_t count,
                          size_t tile_size, Fn&& fn) {
    if (count == 0) {
      return;
    }
    if (threadpool == nullptr || count <= tile_size) {
      fn(0, count);
      return;
    }
    using FnType = std::decay_t<Fn>;
    pthreadpool_parallelize_1d_tile_1d(
        threadpool,
        [](void* ctx, size_t offset, size_t size) {
          (*static_cast<FnType*>(ctx))(offset, size);
        },
        &fn, count, tile_size, /*flags=*/0);
  }

  static std::optional<flexbuffers::Map> ReadAttributeMap(
      TfLiteContext* context, const TfLiteNode* node,
      const TfLiteRegistration* registration, int node_index) {
    if (registration->builtin_code == kTfLiteBuiltinCustom) {
      if (node->custom_initial_data == nullptr ||
          node->custom_initial_data_size == 0) {
        TF_LITE_KERNEL_LOG(context, "%s node #%d is missing custom options",
                           kMoeCustomOp, node_index);
        return std::nullopt;
      }
      return flexbuffers::GetRoot(
                 static_cast<const uint8_t*>(node->custom_initial_data),
                 node->custom_initial_data_size)
          .AsMap();
    }
    return std::nullopt;
  }

  static bool ReadAttributes(TfLiteContext* context, const TfLiteNode* node,
                             const TfLiteRegistration* registration,
                             int node_index, MoeExpertsAttributes* attr) {
    std::optional<flexbuffers::Map> map =
        ReadAttributeMap(context, node, registration, node_index);
    if (!map.has_value()) {
      return false;
    }
    for (const char* key : {"num_experts", "num_active_experts", "model_dim",
                            "hidden_dim", "weight_type"}) {
      if ((*map)[key].IsNull()) {
        TF_LITE_KERNEL_LOG(context, "%s node #%d is missing attribute %s",
                           kMoeCustomOp, node_index, key);
        return false;
      }
    }
    const std::string weight_type = (*map)["weight_type"].AsString().str();
    if (weight_type == "fp32") {
      attr->weight_type = MoeExpertsAttributes::WeightType::kFp32;
    } else if (weight_type == "int8") {
      attr->weight_type = MoeExpertsAttributes::WeightType::kInt8;
    } else if (weight_type == "int4") {
      attr->weight_type = MoeExpertsAttributes::WeightType::kInt4;
    } else if (weight_type == "int2") {
      attr->weight_type = MoeExpertsAttributes::WeightType::kInt2;
    } else {
      TF_LITE_KERNEL_LOG(context,
                         "%s node #%d has unsupported weight_type '%s'",
                         kMoeCustomOp, node_index, weight_type.c_str());
      return false;
    }
    if (!(*map)["activation"].IsNull()) {
      const std::string act = (*map)["activation"].AsString().str();
      if (act == "gelu") {
        attr->activation = MoeExpertsAttributes::Activation::kGelu;
      } else if (act == "gelu_tanh") {
        attr->activation = MoeExpertsAttributes::Activation::kGeluTanh;
      } else if (act == "silu") {
        attr->activation = MoeExpertsAttributes::Activation::kSilu;
      } else if (act == "swiglu_oai") {
        attr->activation = MoeExpertsAttributes::Activation::kSwigluOai;
        if (!(*map)["swiglu_alpha"].IsNull()) {
          attr->swiglu_alpha = (*map)["swiglu_alpha"].AsFloat();
        }
        if (!(*map)["swiglu_limit"].IsNull()) {
          attr->swiglu_limit = (*map)["swiglu_limit"].AsFloat();
        }
        if (!std::isfinite(attr->swiglu_alpha) ||
            !std::isfinite(attr->swiglu_limit) || attr->swiglu_limit <= 0.0f) {
          TF_LITE_KERNEL_LOG(context, "%s node #%d has invalid swiglu options",
                             kMoeCustomOp, node_index);
          return false;
        }
      } else {
        TF_LITE_KERNEL_LOG(context, "%s node #%d unsupported activation='%s'",
                           kMoeCustomOp, node_index, act.c_str());
        return false;
      }
    }
    if (attr->activation != MoeExpertsAttributes::Activation::kSwigluOai) {
      const flexbuffers::TypedVector keys = map->Keys();
      for (size_t i = 0; i < keys.size(); ++i) {
        const char* key = keys[i].AsKey();
        if (std::strcmp(key, "swiglu_alpha") == 0 ||
            std::strcmp(key, "swiglu_limit") == 0) {
          TF_LITE_KERNEL_LOG(
              context,
              "%s node #%d swiglu options require swiglu_oai activation",
              kMoeCustomOp, node_index);
          return false;
        }
      }
    }
    attr->num_experts = (*map)["num_experts"].AsInt32();
    attr->num_active_experts = (*map)["num_active_experts"].AsInt32();
    attr->model_dim = (*map)["model_dim"].AsInt32();
    attr->hidden_dim = (*map)["hidden_dim"].AsInt32();
    if (!(*map)["gate_softcap"].IsNull()) {
      attr->gate_softcap = (*map)["gate_softcap"].AsFloat();
    }
    if (!(*map)["up_softcap"].IsNull()) {
      attr->up_softcap = (*map)["up_softcap"].AsFloat();
    }
    if (!(*map)["hidden_rot_q2_input_index"].IsNull()) {
      attr->hidden_rot_q2_input_index =
          (*map)["hidden_rot_q2_input_index"].AsInt32();
    }
    if (!(*map)["hidden_rot_q1_input_index"].IsNull()) {
      attr->hidden_rot_q1_input_index =
          (*map)["hidden_rot_q1_input_index"].AsInt32();
    }
    if (attr->hidden_rot_q1_input_index >= 0 &&
        attr->hidden_rot_q2_input_index < 0) {
      TF_LITE_KERNEL_LOG(context,
                         "%s node #%d hidden_rot_q1_input_index requires "
                         "hidden_rot_q2_input_index",
                         kMoeCustomOp, node_index);
      return false;
    }
    if (!std::isfinite(attr->gate_softcap) || attr->gate_softcap < 0.0f ||
        !std::isfinite(attr->up_softcap) || attr->up_softcap < 0.0f) {
      TF_LITE_KERNEL_LOG(context, "%s node #%d has invalid softcap",
                         kMoeCustomOp, node_index);
      return false;
    }
    if ((attr->gate_softcap > 0.0f || attr->up_softcap > 0.0f) &&
        attr->activation != MoeExpertsAttributes::Activation::kSilu) {
      TF_LITE_KERNEL_LOG(context,
                         "%s node #%d softcaps require silu activation",
                         kMoeCustomOp, node_index);
      return false;
    }
    if (attr->num_experts <= 0 || attr->num_active_experts <= 0 ||
        attr->num_active_experts > attr->num_experts || attr->model_dim <= 0 ||
        attr->hidden_dim <= 0) {
      TF_LITE_KERNEL_LOG(context, "%s node #%d has invalid dimensions",
                         kMoeCustomOp, node_index);
      return false;
    }
    const uint64_t max_int = std::numeric_limits<int>::max();
    const uint64_t num_experts_64 = static_cast<uint64_t>(attr->num_experts);
    const uint64_t model_dim_64 = static_cast<uint64_t>(attr->model_dim);
    const uint64_t hidden_dim_64 = static_cast<uint64_t>(attr->hidden_dim);
    if (num_experts_64 * hidden_dim_64 > max_int ||
        num_experts_64 * model_dim_64 > max_int ||
        num_experts_64 * hidden_dim_64 * model_dim_64 > max_int) {
      TF_LITE_KERNEL_LOG(context,
                         "%s node #%d dimensions exceed maximum bounds",
                         kMoeCustomOp, node_index);
      return false;
    }
    return true;
  }

  static bool CreateDynamicFullyConnected(TfLiteContext* context,
                                          int node_index, XnnOperatorPtr* op) {
    xnn_operator_t raw_op = nullptr;
    const xnn_status status = xnn_create_dynamic_fully_connected_nc_f32(
        /*output_min=*/-std::numeric_limits<float>::infinity(),
        /*output_max=*/+std::numeric_limits<float>::infinity(),
        /*flags=*/0, &raw_op);
    if (status != xnn_status_success) {
      TF_LITE_KERNEL_LOG(context,
                         "failed to create XNNPACK dynamic FC for %s node #%d",
                         kMoeCustomOp, node_index);
      return false;
    }
    *op = XnnOperatorPtr(raw_op, &xnn_delete_operator);
    return true;
  }

  static float Gelu(float x) {
    // TODO: lower this to xnn unary gelu once the expert body is expressed
    // as a subgraph instead of host-stitched dynamic FC calls.
    return 0.5f * x * std::erfc(x * -0.70710678118654752440f);
  }

  static float GeluTanh(float x) {
    const float kAlpha = 0.7978845608028654f;  // sqrt(2/pi)
    const float kBeta = 0.044715f;
    const float inner = kAlpha * x * (1.0f + kBeta * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
  }

  static float Silu(float x) { return x / (1.0f + std::exp(-x)); }

  static float Softcap(float x, float cap) { return std::tanh(x / cap) * cap; }

  // The expert's hidden value from its gate and ff1 projections.
  float Activate(float gate, float ff1) const {
    using Activation = MoeExpertsAttributes::Activation;
    switch (attr_.activation) {
      case Activation::kGelu: {
        const float up =
            attr_.up_softcap > 0.0f ? Softcap(ff1, attr_.up_softcap) : ff1;
        return Gelu(gate) * up;
      }
      case Activation::kGeluTanh: {
        const float up =
            attr_.up_softcap > 0.0f ? Softcap(ff1, attr_.up_softcap) : ff1;
        return GeluTanh(gate) * up;
      }
      case Activation::kSilu: {
        const float up =
            attr_.up_softcap > 0.0f ? Softcap(ff1, attr_.up_softcap) : ff1;
        if (attr_.gate_softcap > 0.0f) {
          const float activated_gate =
              Softcap(gate, attr_.gate_softcap) / (1.0f + std::exp(-gate));
          return activated_gate * up;
        }
        return Silu(gate) * up;
      }
      case Activation::kSwigluOai: {
        const float limit = attr_.swiglu_limit;
        const float g = std::min(gate, limit);
        const float u = std::clamp(ff1, -limit, limit);
        return (u + 1.0f) * (g / (1.0f + std::exp(-attr_.swiglu_alpha * g)));
      }
    }
    return std::numeric_limits<float>::quiet_NaN();
  }

  // True when the gate input is the ff1 input (the same weights and scales),
  // as in a model whose experts are not gated and pass one projection as both.
  // The gate projection then equals the ff1 projection and is not computed.
  static bool GateIsFf1(const void* gate_weight, const MoeScaleView& gate_scale,
                        const void* ff1_weight, const MoeScaleView& ff1_scale) {
    return gate_weight == ff1_weight && gate_scale.data == ff1_scale.data &&
           gate_scale.elements == ff1_scale.elements &&
           gate_scale.type == ff1_scale.type;
  }
  static void* AlignWorkspace(void* ptr) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = (address + kMoeXnnpackWorkspaceAlignment - 1) &
                              ~(kMoeXnnpackWorkspaceAlignment - 1);
    return reinterpret_cast<void*>(aligned);
  }

  template <typename T>
  static void EnsureSize(std::vector<T>* buffer, size_t size) {
    if (buffer->size() < size) {
      buffer->resize(size);
    }
  }

  bool BuildExpertAssignments(TfLiteContext* context,
                              const int32_t* top_indices, size_t tokens,
                              size_t dispatches, MoeScratchBuffers* scratch) {
    const size_t num_experts = static_cast<size_t>(attr_.num_experts);
    const size_t num_active_experts =
        static_cast<size_t>(attr_.num_active_experts);
    EnsureSize(&scratch->expert_counts, num_experts);
    std::fill(scratch->expert_counts.begin(),
              scratch->expert_counts.begin() + num_experts, 0);
    EnsureSize(&scratch->normalized_experts, dispatches);

    for (size_t token = 0; token < tokens; ++token) {
      for (size_t route = 0; route < num_active_experts; ++route) {
        const size_t dispatch = token * num_active_experts + route;
        int expert = top_indices[dispatch];
        if (expert < 0) {
          expert += attr_.num_experts;
        }
        if (expert < 0 || expert >= attr_.num_experts) {
          TF_LITE_KERNEL_LOG(context, "%s expert index %d is out of range",
                             kMoeCustomOp, expert);
          return false;
        }
        scratch->normalized_experts[dispatch] = expert;
        ++scratch->expert_counts[expert];
      }
    }

    EnsureSize(&scratch->expert_offsets, num_experts + 1);
    scratch->expert_offsets[0] = 0;
    for (size_t expert = 0; expert < num_experts; ++expert) {
      scratch->expert_offsets[expert + 1] =
          scratch->expert_offsets[expert] + scratch->expert_counts[expert];
    }

    EnsureSize(&scratch->write_offsets, num_experts);
    std::copy_n(scratch->expert_offsets.begin(), num_experts,
                scratch->write_offsets.begin());
    EnsureSize(&scratch->assignments, dispatches);
    for (size_t token = 0; token < tokens; ++token) {
      for (size_t route = 0; route < num_active_experts; ++route) {
        const size_t dispatch = token * num_active_experts + route;
        const int expert = scratch->normalized_experts[dispatch];
        scratch->assignments[scratch->write_offsets[expert]++] = {
            static_cast<int>(token), static_cast<int>(route)};
      }
    }
    return true;
  }

  static void CopyExpertWeightRowsRange(const float* weight, size_t num_experts,
                                        size_t expert, size_t out_begin,
                                        size_t out_end, size_t input_channels,
                                        float* dst) {
    for (size_t out = out_begin; out < out_end; ++out) {
      const size_t row_idx = out * num_experts + expert;
      const float* src = weight + row_idx * input_channels;
      std::memcpy(dst + out * input_channels, src,
                  input_channels * sizeof(float));
    }
  }

  static float DotExpertWeightRowFp32(const float* src_row,
                                      size_t input_channels,
                                      const float* input) {
    float sum = 0.0f;
    TFLITE_XNNPACK_MOE_VECTORIZE_LOOP
    for (size_t in = 0; in < input_channels; ++in) {
      sum += src_row[in] * input[in];
    }
    return sum;
  }

  static void CopyAndDequantizeExpertWeightRowsInt2RangeDispatch(
      const int8_t* weight, const MoeScaleView& scale, size_t num_experts,
      size_t expert, size_t output_channels, size_t out_begin, size_t out_end,
      size_t input_channels, float zero_point, float* dst) {
    if (scale.type == kTfLiteFloat16) {
      CopyAndDequantizeExpertWeightRowsInt2Range(
          weight, static_cast<const uint16_t*>(scale.data), scale.elements,
          num_experts, expert, output_channels, out_begin, out_end,
          input_channels, zero_point, dst);
    } else {
      CopyAndDequantizeExpertWeightRowsInt2Range(
          weight, static_cast<const float*>(scale.data), scale.elements,
          num_experts, expert, output_channels, out_begin, out_end,
          input_channels, zero_point, dst);
    }
  }

  static void CopyAndDequantizeExpertWeightRowsInt4RangeDispatch(
      const int8_t* weight, const MoeScaleView& scale, size_t num_experts,
      size_t expert, size_t output_channels, size_t out_begin, size_t out_end,
      size_t input_channels, float* dst) {
    if (scale.type == kTfLiteFloat16) {
      CopyAndDequantizeExpertWeightRowsInt4Range(
          weight, static_cast<const uint16_t*>(scale.data), scale.elements,
          num_experts, expert, output_channels, out_begin, out_end,
          input_channels, dst);
    } else {
      CopyAndDequantizeExpertWeightRowsInt4Range(
          weight, static_cast<const float*>(scale.data), scale.elements,
          num_experts, expert, output_channels, out_begin, out_end,
          input_channels, dst);
    }
  }

  static void CopyAndDequantizeExpertWeightRowsInt8RangeDispatch(
      const int8_t* weight, const MoeScaleView& scale, size_t num_experts,
      size_t expert, size_t output_channels, size_t out_begin, size_t out_end,
      size_t input_channels, float* dst) {
    if (scale.type == kTfLiteFloat16) {
      CopyAndDequantizeExpertWeightRowsInt8Range(
          weight, static_cast<const uint16_t*>(scale.data), scale.elements,
          num_experts, expert, output_channels, out_begin, out_end,
          input_channels, dst);
    } else {
      CopyAndDequantizeExpertWeightRowsInt8Range(
          weight, static_cast<const float*>(scale.data), scale.elements,
          num_experts, expert, output_channels, out_begin, out_end,
          input_channels, dst);
    }
  }

  float DotExpertWeightRow(const void* weight, const MoeScaleView& scale,
                           const BlockScaleLayout& layout, size_t num_experts,
                           size_t expert, size_t out, size_t input_channels,
                           const float* input) const {
    const size_t row_idx = out * num_experts + expert;
    if (attr_.weight_type == MoeExpertsAttributes::WeightType::kInt2) {
      const int8_t* src_row_packed =
          static_cast<const int8_t*>(weight) + (row_idx * input_channels) / 4;
      if (scale.type == kTfLiteFloat16) {
        const uint16_t* row_scales = static_cast<const uint16_t*>(scale.data) +
                                     row_idx * layout.groups_per_row;
        return DotDequantizeExpertWeightRowInt2(src_row_packed, row_scales,
                                                layout, input_channels,
                                                attr_.weight_zero_point, input);
      }
      const float* row_scales = static_cast<const float*>(scale.data) +
                                row_idx * layout.groups_per_row;
      return DotDequantizeExpertWeightRowInt2(src_row_packed, row_scales,
                                              layout, input_channels,
                                              attr_.weight_zero_point, input);
    }
    if (attr_.weight_type == MoeExpertsAttributes::WeightType::kInt4) {
      const int8_t* src_row_packed =
          static_cast<const int8_t*>(weight) + (row_idx * input_channels) / 2;
      if (scale.type == kTfLiteFloat16) {
        const uint16_t* row_scales = static_cast<const uint16_t*>(scale.data) +
                                     row_idx * layout.groups_per_row;
        return DotDequantizeExpertWeightRowInt4(src_row_packed, row_scales,
                                                layout, input_channels, input);
      }
      const float* row_scales = static_cast<const float*>(scale.data) +
                                row_idx * layout.groups_per_row;
      return DotDequantizeExpertWeightRowInt4(src_row_packed, row_scales,
                                              layout, input_channels, input);
    }
    if (attr_.weight_type == MoeExpertsAttributes::WeightType::kInt8) {
      const int8_t* src_row =
          static_cast<const int8_t*>(weight) + row_idx * input_channels;
      if (scale.type == kTfLiteFloat16) {
        const uint16_t* row_scales = static_cast<const uint16_t*>(scale.data) +
                                     row_idx * layout.groups_per_row;
        return DotDequantizeExpertWeightRowInt8(src_row, row_scales, layout,
                                                input_channels, input);
      }
      const float* row_scales = static_cast<const float*>(scale.data) +
                                row_idx * layout.groups_per_row;
      return DotDequantizeExpertWeightRowInt8(src_row, row_scales, layout,
                                              input_channels, input);
    }
    const float* src_row =
        static_cast<const float*>(weight) + row_idx * input_channels;
    return DotExpertWeightRowFp32(src_row, input_channels, input);
  }

  void CopyGateUpExpertWeight(const void* gate_weight,
                              const MoeScaleView& gate_scale,
                              const void* ff1_weight,
                              const MoeScaleView& ff1_scale, size_t expert,
                              MoeScratchBuffers* scratch) {
    const size_t hidden_dim = static_cast<size_t>(attr_.hidden_dim);
    const size_t model_dim = static_cast<size_t>(attr_.model_dim);
    const size_t num_experts = static_cast<size_t>(attr_.num_experts);
    const size_t rows = 2 * hidden_dim;
    EnsureSize(&scratch->kernel_buffer, rows * model_dim);
    float* gate_dst = scratch->kernel_buffer.data();
    float* ff1_dst = gate_dst + hidden_dim * model_dim;

    constexpr size_t kRowTile = 16;
    if (attr_.weight_type == MoeExpertsAttributes::WeightType::kInt2) {
      ParallelFor(threadpool_, hidden_dim, kRowTile,
                  [&](size_t offset, size_t size) {
                    const size_t out_end = offset + size;
                    CopyAndDequantizeExpertWeightRowsInt2RangeDispatch(
                        static_cast<const int8_t*>(gate_weight), gate_scale,
                        num_experts, expert, hidden_dim, offset, out_end,
                        model_dim, attr_.weight_zero_point, gate_dst);
                    CopyAndDequantizeExpertWeightRowsInt2RangeDispatch(
                        static_cast<const int8_t*>(ff1_weight), ff1_scale,
                        num_experts, expert, hidden_dim, offset, out_end,
                        model_dim, attr_.weight_zero_point, ff1_dst);
                  });
    } else if (attr_.weight_type == MoeExpertsAttributes::WeightType::kInt4) {
      ParallelFor(threadpool_, hidden_dim, kRowTile,
                  [&](size_t offset, size_t size) {
                    const size_t out_end = offset + size;
                    CopyAndDequantizeExpertWeightRowsInt4RangeDispatch(
                        static_cast<const int8_t*>(gate_weight), gate_scale,
                        num_experts, expert, hidden_dim, offset, out_end,
                        model_dim, gate_dst);
                    CopyAndDequantizeExpertWeightRowsInt4RangeDispatch(
                        static_cast<const int8_t*>(ff1_weight), ff1_scale,
                        num_experts, expert, hidden_dim, offset, out_end,
                        model_dim, ff1_dst);
                  });
    } else if (attr_.weight_type == MoeExpertsAttributes::WeightType::kInt8) {
      ParallelFor(threadpool_, hidden_dim, kRowTile,
                  [&](size_t offset, size_t size) {
                    const size_t out_end = offset + size;
                    CopyAndDequantizeExpertWeightRowsInt8RangeDispatch(
                        static_cast<const int8_t*>(gate_weight), gate_scale,
                        num_experts, expert, hidden_dim, offset, out_end,
                        model_dim, gate_dst);
                    CopyAndDequantizeExpertWeightRowsInt8RangeDispatch(
                        static_cast<const int8_t*>(ff1_weight), ff1_scale,
                        num_experts, expert, hidden_dim, offset, out_end,
                        model_dim, ff1_dst);
                  });
    } else {
      ParallelFor(
          threadpool_, hidden_dim, kRowTile, [&](size_t offset, size_t size) {
            const size_t out_end = offset + size;
            CopyExpertWeightRowsRange(static_cast<const float*>(gate_weight),
                                      num_experts, expert, offset, out_end,
                                      model_dim, gate_dst);
            CopyExpertWeightRowsRange(static_cast<const float*>(ff1_weight),
                                      num_experts, expert, offset, out_end,
                                      model_dim, ff1_dst);
          });
    }
  }

  void CopyExpertWeight(const void* weight, const MoeScaleView& scale,
                        size_t expert, size_t output_channels,
                        size_t input_channels, MoeScratchBuffers* scratch) {
    const size_t num_experts = static_cast<size_t>(attr_.num_experts);
    EnsureSize(&scratch->kernel_buffer, output_channels * input_channels);
    float* dst = scratch->kernel_buffer.data();
    constexpr size_t kRowTile = 16;
    if (attr_.weight_type == MoeExpertsAttributes::WeightType::kInt2) {
      ParallelFor(threadpool_, output_channels, kRowTile,
                  [&](size_t offset, size_t size) {
                    CopyAndDequantizeExpertWeightRowsInt2RangeDispatch(
                        static_cast<const int8_t*>(weight), scale, num_experts,
                        expert, output_channels, offset, offset + size,
                        input_channels, attr_.weight_zero_point, dst);
                  });
    } else if (attr_.weight_type == MoeExpertsAttributes::WeightType::kInt4) {
      ParallelFor(threadpool_, output_channels, kRowTile,
                  [&](size_t offset, size_t size) {
                    CopyAndDequantizeExpertWeightRowsInt4RangeDispatch(
                        static_cast<const int8_t*>(weight), scale, num_experts,
                        expert, output_channels, offset, offset + size,
                        input_channels, dst);
                  });
    } else if (attr_.weight_type == MoeExpertsAttributes::WeightType::kInt8) {
      ParallelFor(threadpool_, output_channels, kRowTile,
                  [&](size_t offset, size_t size) {
                    CopyAndDequantizeExpertWeightRowsInt8RangeDispatch(
                        static_cast<const int8_t*>(weight), scale, num_experts,
                        expert, output_channels, offset, offset + size,
                        input_channels, dst);
                  });
    } else {
      ParallelFor(threadpool_, output_channels, kRowTile,
                  [&](size_t offset, size_t size) {
                    CopyExpertWeightRowsRange(
                        static_cast<const float*>(weight), num_experts, expert,
                        offset, offset + size, input_channels, dst);
                  });
    }
  }

  bool RunDynamicFullyConnected(TfLiteContext* context, xnn_operator_t op,
                                int batch_size, int input_channels,
                                int output_channels, const float* input,
                                const float* kernel, float* output,
                                MoeScratchBuffers* scratch) {
    size_t workspace_size = 0;
    xnn_status status = xnn_reshape_dynamic_fully_connected_nc_f32(
        op, static_cast<size_t>(batch_size),
        static_cast<size_t>(input_channels),
        static_cast<size_t>(output_channels),
        static_cast<size_t>(input_channels),
        static_cast<size_t>(output_channels), &workspace_size, threadpool_);
    if (status != xnn_status_success) {
      TF_LITE_KERNEL_LOG(context, "%s failed to reshape dynamic FC",
                         kMoeCustomOp);
      return false;
    }
    if (workspace_size == 0) {
      TF_LITE_KERNEL_LOG(context, "%s dynamic FC returned empty workspace",
                         kMoeCustomOp);
      return false;
    }
    EnsureSize(&scratch->workspace,
               workspace_size + kMoeXnnpackWorkspaceAlignment - 1);
    char* workspace =
        static_cast<char*>(AlignWorkspace(scratch->workspace.data()));
    status = xnn_setup_dynamic_fully_connected_nc_f32(
        op, workspace, input, kernel, /*bias=*/nullptr, output);
    if (status != xnn_status_success) {
      TF_LITE_KERNEL_LOG(context, "%s failed to setup dynamic FC",
                         kMoeCustomOp);
      return false;
    }
    status = xnn_run_operator(op, threadpool_);
    if (status != xnn_status_success) {
      TF_LITE_KERNEL_LOG(context, "%s failed to run dynamic FC", kMoeCustomOp);
      return false;
    }
    return true;
  }

  // Applies optional Kronecker rotation `R = Q1 (x) Q2` to a single token's
  // `hidden` vector (`[hidden_dim]`, reshaped as `[m, d]`). `hidden_rot_q2`
  // stores `Q2^T` (`[d, d]` row-major) and `hidden_rot_q1` stores `Q1`
  // (`[m, m]` row-major). Writes the rotated vector into `out` (`[hidden_dim]`,
  // which may alias `hidden`), using `tmp` (`[hidden_dim]`) as scratch.
  static void ApplyHiddenRotationToken(const float* hidden, size_t hidden_dim,
                                       const MoeScaleView& hidden_rot_q2,
                                       const MoeScaleView& hidden_rot_q1,
                                       size_t d, float* tmp, float* out) {
    const size_t m = hidden_dim / d;
    float* stage1_dst = (hidden_rot_q1.data != nullptr) ? tmp : out;
    for (size_t b = 0; b < m; ++b) {
      const float* x_blk = hidden + b * d;
      float* y_blk = stage1_dst + b * d;
      for (size_t o = 0; o < d; ++o) {
        float sum = 0.0f;
        const size_t q2_row = o * d;
        if (hidden_rot_q2.type == kTfLiteFloat32) {
          const float* q2_ptr =
              static_cast<const float*>(hidden_rot_q2.data) + q2_row;
          TFLITE_XNNPACK_MOE_VECTORIZE_LOOP
          for (size_t i = 0; i < d; ++i) {
            sum += x_blk[i] * q2_ptr[i];
          }
        } else {
          for (size_t i = 0; i < d; ++i) {
            sum += x_blk[i] * ReadMoeScale(hidden_rot_q2, q2_row + i);
          }
        }
        y_blk[o] = sum;
      }
    }
    if (hidden_rot_q1.data == nullptr) {
      return;
    }
    for (size_t o = 0; o < m; ++o) {
      float* out_blk = out + o * d;
      std::fill(out_blk, out_blk + d, 0.0f);
      const size_t q1_row = o * m;
      for (size_t k = 0; k < m; ++k) {
        const float coeff = ReadMoeScale(hidden_rot_q1, q1_row + k);
        const float* tmp_blk = tmp + k * d;
        TFLITE_XNNPACK_MOE_VECTORIZE_LOOP
        for (size_t j = 0; j < d; ++j) {
          out_blk[j] += coeff * tmp_blk[j];
        }
      }
    }
  }

  // Fast path when a single token is routed to `expert` (e.g. decode). Computes
  // the gate/ff1 and linear projections directly from the (quantized) expert
  // rows without materializing or repacking a dense FP32 weight matrix.
  void RunExpertSingleToken(
      size_t expert, const MoeExpertsAssignment& assignment, const float* src,
      const float* top_weights, const void* gate_weight,
      const MoeScaleView& gate_scale, const void* ff1_weight,
      const MoeScaleView& ff1_scale, const void* linear_weight,
      const MoeScaleView& linear_scale, const MoeScaleView& per_expert_scale,
      const MoeScaleView& hidden_rot_q2, const MoeScaleView& hidden_rot_q1,
      size_t hidden_rot_d, float* output, MoeScratchBuffers* scratch) {
    const size_t model_dim = static_cast<size_t>(attr_.model_dim);
    const size_t hidden_dim = static_cast<size_t>(attr_.hidden_dim);
    const size_t num_experts = static_cast<size_t>(attr_.num_experts);
    const size_t num_active_experts =
        static_cast<size_t>(attr_.num_active_experts);
    const size_t token = static_cast<size_t>(assignment.token);
    const size_t route = static_cast<size_t>(assignment.route);
    const float* token_src = src + token * model_dim;

    EnsureSize(&scratch->hidden, hidden_dim);
    float* hidden = scratch->hidden.data();

    const size_t gate_ff1_rows = hidden_dim * num_experts;
    const BlockScaleLayout gate_layout =
        ResolveBlockScaleLayout(gate_scale.elements, gate_ff1_rows, model_dim);
    const BlockScaleLayout ff1_layout =
        ResolveBlockScaleLayout(ff1_scale.elements, gate_ff1_rows, model_dim);

    const bool gate_is_ff1 =
        GateIsFf1(gate_weight, gate_scale, ff1_weight, ff1_scale);
    constexpr size_t kHiddenTile = 16;
    ParallelFor(threadpool_, hidden_dim, kHiddenTile,
                [&](size_t offset, size_t size) {
                  const size_t end = offset + size;
                  for (size_t out = offset; out < end; ++out) {
                    const float ff1_val = DotExpertWeightRow(
                        ff1_weight, ff1_scale, ff1_layout, num_experts, expert,
                        out, model_dim, token_src);
                    const float gate_val =
                        gate_is_ff1 ? ff1_val
                                    : DotExpertWeightRow(
                                          gate_weight, gate_scale, gate_layout,
                                          num_experts, expert, out, model_dim,
                                          token_src);
                    hidden[out] = Activate(gate_val, ff1_val);
                  }
                });

    const float* down_input = hidden;
    if (hidden_rot_q2.data != nullptr) {
      EnsureSize(&scratch->hidden_rot_tmp, hidden_dim);
      EnsureSize(&scratch->hidden_rot_out, hidden_dim);
      ApplyHiddenRotationToken(hidden, hidden_dim, hidden_rot_q2, hidden_rot_q1,
                               hidden_rot_d, scratch->hidden_rot_tmp.data(),
                               scratch->hidden_rot_out.data());
      down_input = scratch->hidden_rot_out.data();
    }

    const size_t linear_rows = model_dim * num_experts;
    const BlockScaleLayout linear_layout =
        ResolveBlockScaleLayout(linear_scale.elements, linear_rows, hidden_dim);
    const float route_scale = ReadMoeScale(per_expert_scale, expert) *
                              top_weights[token * num_active_experts + route];
    float* token_output = output + token * model_dim;

    constexpr size_t kModelTile = 32;
    ParallelFor(threadpool_, model_dim, kModelTile,
                [&](size_t offset, size_t size) {
                  const size_t end = offset + size;
                  for (size_t out = offset; out < end; ++out) {
                    const float down_val = DotExpertWeightRow(
                        linear_weight, linear_scale, linear_layout, num_experts,
                        expert, out, hidden_dim, down_input);
                    token_output[out] += down_val * route_scale;
                  }
                });
  }

  bool RunExpert(TfLiteContext* context, int expert,
                 const MoeExpertsAssignment* expert_assignments,
                 int routed_tokens, const float* src, const float* top_weights,
                 const void* gate_weight, const MoeScaleView& gate_scale,
                 const void* ff1_weight, const MoeScaleView& ff1_scale,
                 const void* linear_weight, const MoeScaleView& linear_scale,
                 const MoeScaleView& per_expert_scale,
                 const MoeScaleView& hidden_rot_q2,
                 const MoeScaleView& hidden_rot_q1, size_t hidden_rot_d,
                 float* output, MoeScratchBuffers* scratch) {
    if (routed_tokens == 1) {
      RunExpertSingleToken(static_cast<size_t>(expert), expert_assignments[0],
                           src, top_weights, gate_weight, gate_scale,
                           ff1_weight, ff1_scale, linear_weight, linear_scale,
                           per_expert_scale, hidden_rot_q2, hidden_rot_q1,
                           hidden_rot_d, output, scratch);
      return true;
    }

    const size_t model_dim = static_cast<size_t>(attr_.model_dim);
    const size_t hidden_dim = static_cast<size_t>(attr_.hidden_dim);
    const size_t num_active_experts =
        static_cast<size_t>(attr_.num_active_experts);
    const size_t tokens = static_cast<size_t>(routed_tokens);
    EnsureSize(&scratch->routed_src, tokens * model_dim);
    EnsureSize(&scratch->gate_up, tokens * 2 * hidden_dim);
    EnsureSize(&scratch->hidden, tokens * hidden_dim);
    EnsureSize(&scratch->down, tokens * model_dim);

    // TODO: lower this token dispatch as a gather-style delegate op. Keeping it
    // here preserves correctness while XNNPACK lacks a ragged/grouped gather.
    for (size_t i = 0; i < tokens; ++i) {
      const size_t token = static_cast<size_t>(expert_assignments[i].token);
      const float* token_src = src + token * model_dim;
      std::memcpy(scratch->routed_src.data() + i * model_dim, token_src,
                  model_dim * sizeof(float));
    }

    // A gate that is ff1 needs only the ff1 rows: half the weights to
    // dequantize and half the fully connected work.
    const bool gate_is_ff1 =
        GateIsFf1(gate_weight, gate_scale, ff1_weight, ff1_scale);
    const size_t gate_up_channels = gate_is_ff1 ? hidden_dim : 2 * hidden_dim;
    if (gate_is_ff1) {
      CopyExpertWeight(ff1_weight, ff1_scale, static_cast<size_t>(expert),
                       hidden_dim, model_dim, scratch);
    } else {
      CopyGateUpExpertWeight(gate_weight, gate_scale, ff1_weight, ff1_scale,
                             static_cast<size_t>(expert), scratch);
    }
    if (!RunDynamicFullyConnected(
            context, gate_up_fc_.get(), routed_tokens, attr_.model_dim,
            static_cast<int>(gate_up_channels), scratch->routed_src.data(),
            scratch->kernel_buffer.data(), scratch->gate_up.data(), scratch)) {
      return false;
    }

    constexpr size_t kTokenTile = 4;
    ParallelFor(threadpool_, tokens, kTokenTile,
                [&](size_t offset, size_t size) {
                  const size_t end = offset + size;
                  for (size_t token = offset; token < end; ++token) {
                    const float* gate =
                        scratch->gate_up.data() + token * gate_up_channels;
                    const float* ff1 = gate_is_ff1 ? gate : gate + hidden_dim;
                    float* hidden = scratch->hidden.data() + token * hidden_dim;
                    for (size_t dim = 0; dim < hidden_dim; ++dim) {
                      hidden[dim] = Activate(gate[dim], ff1[dim]);
                    }
                  }
                });

    const float* down_input = scratch->hidden.data();
    if (hidden_rot_q2.data != nullptr) {
      EnsureSize(&scratch->hidden_rot_tmp, tokens * hidden_dim);
      EnsureSize(&scratch->hidden_rot_out, tokens * hidden_dim);
      ParallelFor(
          threadpool_, tokens, kTokenTile, [&](size_t offset, size_t size) {
            const size_t end = offset + size;
            for (size_t token = offset; token < end; ++token) {
              ApplyHiddenRotationToken(
                  scratch->hidden.data() + token * hidden_dim, hidden_dim,
                  hidden_rot_q2, hidden_rot_q1, hidden_rot_d,
                  scratch->hidden_rot_tmp.data() + token * hidden_dim,
                  scratch->hidden_rot_out.data() + token * hidden_dim);
            }
          });
      down_input = scratch->hidden_rot_out.data();
    }

    CopyExpertWeight(linear_weight, linear_scale, static_cast<size_t>(expert),
                     model_dim, hidden_dim, scratch);
    if (!RunDynamicFullyConnected(context, linear_fc_.get(), routed_tokens,
                                  attr_.hidden_dim, attr_.model_dim, down_input,
                                  scratch->kernel_buffer.data(),
                                  scratch->down.data(), scratch)) {
      return false;
    }

    const float expert_scale =
        ReadMoeScale(per_expert_scale, static_cast<size_t>(expert));
    // TODO: lower this route-weighted scatter-add as a delegate op once the
    // XNNPACK path has a reusable primitive for ragged MoE combine.
    for (size_t i = 0; i < tokens; ++i) {
      const size_t token = static_cast<size_t>(expert_assignments[i].token);
      const size_t route = static_cast<size_t>(expert_assignments[i].route);
      const float route_scale =
          expert_scale * top_weights[token * num_active_experts + route];
      float* token_output = output + token * model_dim;
      const float* token_down = scratch->down.data() + i * model_dim;
      for (size_t dim = 0; dim < model_dim; ++dim) {
        token_output[dim] += token_down[dim] * route_scale;
      }
    }
    return true;
  }

  MoeExpertsAttributes attr_;
  int src_id_ = kInvalidTensorId;
  int top_weights_id_ = kInvalidTensorId;
  int top_indices_id_ = kInvalidTensorId;
  int gate_weight_id_ = kInvalidTensorId;
  int gate_scale_id_ = kInvalidTensorId;
  int ff1_weight_id_ = kInvalidTensorId;
  int ff1_scale_id_ = kInvalidTensorId;
  int linear_weight_id_ = kInvalidTensorId;
  int linear_scale_id_ = kInvalidTensorId;
  int per_expert_scale_id_ = kInvalidTensorId;
  int hidden_rot_q2_id_ = kInvalidTensorId;
  int hidden_rot_q1_id_ = kInvalidTensorId;
  int output_id_ = kInvalidTensorId;
  XnnOperatorPtr gate_up_fc_{nullptr, &xnn_delete_operator};
  XnnOperatorPtr linear_fc_{nullptr, &xnn_delete_operator};
  pthreadpool_t threadpool_ = nullptr;
  std::shared_ptr<MoeScratchPool> scratch_pool_;
};

MoeExpertsDelegateKernel::MoeExpertsDelegateKernel(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

MoeExpertsDelegateKernel::~MoeExpertsDelegateKernel() = default;

bool MoeExpertsDelegateKernel::IsMoeExpertsNode(
    const TfLiteRegistration* registration, const TfLiteNode* node) {
  return Impl::IsMoeExpertsNode(registration, node);
}

TfLiteStatus MoeExpertsDelegateKernel::IsSupported(
    TfLiteContext* context, const TfLiteNode* node,
    const TfLiteRegistration* registration, int node_index) {
  return Impl::IsSupported(context, node, registration, node_index);
}

std::unique_ptr<MoeExpertsDelegateKernel> MoeExpertsDelegateKernel::Create(
    TfLiteContext* context, const TfLiteDelegateParams* params,
    pthreadpool_t threadpool) {
  std::unique_ptr<Impl> impl = Impl::Create(context, params, threadpool);
  if (impl == nullptr) {
    return nullptr;
  }
  return std::unique_ptr<MoeExpertsDelegateKernel>(
      new MoeExpertsDelegateKernel(std::move(impl)));
}

TfLiteStatus MoeExpertsDelegateKernel::Prepare(TfLiteContext* context) {
  return impl_->Prepare(context);
}

TfLiteStatus MoeExpertsDelegateKernel::Invoke(TfLiteContext* context) {
  return impl_->Invoke(context);
}

}  // namespace xnnpack
}  // namespace tflite
