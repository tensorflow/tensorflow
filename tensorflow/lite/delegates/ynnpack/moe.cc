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

#include "tensorflow/lite/delegates/ynnpack/moe.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "ynnpack/composites/composites.h"  // from @XNNPACK
#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/builtin_ops.h"
#include "tensorflow/lite/core/c/builtin_op_data.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/delegates/ynnpack/utils.h"
#include "tensorflow/lite/delegates/ynnpack/ynnpack_delegate.h"
#include "tensorflow/lite/kernels/kernel_util.h"

namespace tflite {
namespace ynnpack {
namespace {

// The MoE op comes in two input layouts:
//  - the base layout: tokens, routing weights, expert indices, gate/up/down
//    weights and the output scale.
//  - the extended layout, which additionally carries an explicit per-expert
//    scale tensor for each of the gate/up/down weights.
constexpr int kNumInputsWithoutWeightScales = 7;
constexpr int kNumInputsWithWeightScales = 10;

// Positions of the MoE inputs in `node->inputs`. The `*_scale` indices are
// `-1` unless the op uses the extended layout.
struct MoeInputIndices {
  int tokens;
  int routing_weights;
  int expert_indices;
  int gate;
  int gate_scale;
  int up;
  int up_scale;
  int down;
  int down_scale;
  int scale;
};

MoeInputIndices GetInputIndices(bool has_weight_scales) {
  return MoeInputIndices{
      /*tokens=*/0,
      /*routing_weights=*/1,
      /*expert_indices=*/2,
      /*gate=*/3,
      /*gate_scale=*/has_weight_scales ? 4 : -1,
      /*up=*/has_weight_scales ? 5 : 4,
      /*up_scale=*/has_weight_scales ? 6 : -1,
      /*down=*/has_weight_scales ? 7 : 5,
      /*down_scale=*/has_weight_scales ? 8 : -1,
      /*scale=*/has_weight_scales ? 9 : 6,
  };
}

bool Is16BitFloatType(TfLiteType type) {
  return type == kTfLiteFloat16 || type == kTfLiteBFloat16;
}

bool IsFloatType(TfLiteType type) {
  return type == kTfLiteFloat32 || Is16BitFloatType(type);
}

// Weight types that make the MoE subgraph run in dynamically quantized mode.
bool IsQuantizedWeightType(TfLiteType type) {
  return type == kTfLiteInt8 || type == kTfLiteInt4 || type == kTfLiteInt2;
}

// Converts `value_id` to `to`, or leaves it alone if it already has that type.
TfLiteStatus ConvertIfNeeded(TfLiteContext* context, ynn_subgraph_t subgraph,
                             TfLiteType from, TfLiteType to,
                             uint32_t& value_id) {
  if (from == to) {
    return kTfLiteOk;
  }
  uint32_t converted = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(
      ynn_define_convert(subgraph, value_id, GetYnnType(to), &converted, 0));
  value_id = converted;
  return kTfLiteOk;
}

// One of the gate/up/down weight tensors, together with the graph values
// derived from it.
struct WeightValues {
  int tensor_index;
  // Index of the explicit per-expert scale tensor, or `-1` if the op does not
  // carry one.
  int scale_tensor_index;
  // Weights, after transposition to [E, D_in, D_out].
  uint32_t value_id = YNN_INVALID_VALUE_ID;
  // Quantization parameters, invalid for float weights.
  uint32_t scale_id = YNN_INVALID_VALUE_ID;
  uint32_t zero_point_id = YNN_INVALID_VALUE_ID;

  bool is_blockwise = false;
  size_t block_size = 0;
};

// The three weight tensors, in the order they appear in `node->inputs` and in
// the order the subgraph consumes them.
enum WeightKind { kGate = 0, kUp = 1, kDown = 2 };
constexpr int kNumWeights = 3;

enum class MoeActivation {
  kGeluTanh,
  kGelu,
  kSilu,
};

struct MoeSoftcaps {
  float gate = 0.0f;
  float up = 0.0f;
};

std::optional<MoeActivation> ParseMoeActivation(const flexbuffers::Map& map,
                                                bool is_custom_op) {
  if (map["activation"].IsNull()) {
    return is_custom_op ? MoeActivation::kGelu : MoeActivation::kGeluTanh;
  }
  const std::string act = map["activation"].AsString().str();
  if (act == "gelu_tanh") {
    return MoeActivation::kGeluTanh;
  }
  if (act == "gelu") {
    return MoeActivation::kGelu;
  }
  if (act == "silu" || act == "swish") {
    return MoeActivation::kSilu;
  }
  return std::nullopt;
}

std::optional<MoeSoftcaps> ParseMoeSoftcaps(const flexbuffers::Map& map,
                                            MoeActivation activation) {
  MoeSoftcaps softcaps;
  const flexbuffers::Reference gate_ref = map["gate_softcap"];
  if (!gate_ref.IsNull()) {
    if (!gate_ref.IsNumeric()) return std::nullopt;
    softcaps.gate = gate_ref.AsFloat();
  }
  const flexbuffers::Reference up_ref = map["up_softcap"];
  if (!up_ref.IsNull()) {
    if (!up_ref.IsNumeric()) return std::nullopt;
    softcaps.up = up_ref.AsFloat();
  }
  if (!std::isfinite(softcaps.gate) || softcaps.gate < 0.0f ||
      !std::isfinite(softcaps.up) || softcaps.up < 0.0f) {
    return std::nullopt;
  }
  if ((softcaps.gate > 0.0f || softcaps.up > 0.0f) &&
      activation != MoeActivation::kSilu) {
    return std::nullopt;
  }
  return softcaps;
}

// Whether the weight tensor `w` is supported when the op carries an explicit
// per-expert weight scale tensor (`scale_tensor_index >= 0`). With explicit
// scales, the lowering ignores the quantization of `w`, which then may also be
// a multi-axis or blockwise quantization that restates the explicit scales, per
// output channel and expert (or blockwise along the input axis).
bool IsExplicitScaleWeightSupported(
    TfLiteContext* context, const TfLiteTensor& w, int scale_tensor_index,
    const TfLiteYNNPackDelegateOptions& options) {
  if (w.quantization.type == kTfLiteBlockwiseQuantization ||
      w.quantization.type == kTfLiteBlockwiseQuantizationV2) {
    if (scale_tensor_index < 0) {
      return false;
    }
    MatMulWeightQuantization weight_quant;
    if (GetMatMulWeightQuantization(context, w, /*k_axis=*/3, /*n_axis=*/0,
                                    options.enable_blockwise_quantization,
                                    &weight_quant) != kTfLiteOk) {
      return false;
    }
    return weight_quant.scale_tensor_index == scale_tensor_index &&
           weight_quant.zp_tensor_index == -1;
  }
  if (w.quantization.type != kTfLiteMultiAxisQuantization) {
    return IsTensorSupported(w, /*allow_per_channel=*/true);
  }
  const auto* params =
      static_cast<const TfLiteMultiAxisQuantization*>(w.quantization.params);
  if (scale_tensor_index < 0 || params == nullptr ||
      params->scales != scale_tensor_index || params->blocksize < 0 ||
      params->quantized_dimensions == nullptr ||
      params->quantized_dimensions->size != 2 ||
      params->quantized_dimensions->data[0] != 0 ||
      params->quantized_dimensions->data[1] != 1) {
    return false;
  }
  if (params->blocksize > 0) {
    if (!options.enable_blockwise_quantization || w.dims == nullptr ||
        w.dims->size != 4 || w.dims->data[3] % params->blocksize != 0) {
      return false;
    }
  }
  int resolved_zp_idx = -1;
  if (ResolveZeroPointTensorIndex(context, w, params->scales,
                                  params->zero_points,
                                  &resolved_zp_idx) != kTfLiteOk ||
      resolved_zp_idx != -1) {
    return false;
  }
  return IsTensorTypeSupported(w);
}

TfLiteStatus DefineMoeWeightQuantization(TfLiteContext* context,
                                         ynn_subgraph_t subgraph,
                                         TensorToValueIdMap& tensor_to_value_id,
                                         bool has_weight_scales,
                                         WeightValues& w) {
  const TfLiteTensor& tensor = context->tensors[w.tensor_index];
  if (has_weight_scales) {
    const TfLiteTensor& weight_scale = context->tensors[w.scale_tensor_index];
    const uint32_t weight_scale_val = GetOrCreateValueId(
        context, subgraph, tensor_to_value_id, w.scale_tensor_index);
    if (weight_scale.dims->data[3] > 1) {
      w.is_blockwise = true;
      w.block_size = tensor.dims->data[3] / weight_scale.dims->data[3];
      const int32_t perm_scale[] = {1, 0, 3};
      TF_LITE_ENSURE_YNN_STATUS(ynn_define_static_transpose(
          subgraph, 3, perm_scale, weight_scale_val, &w.scale_id, 0));
    } else {
      const int32_t perm_2d[] = {1, 0};
      TF_LITE_ENSURE_YNN_STATUS(ynn_define_static_transpose(
          subgraph, 2, perm_2d, weight_scale_val, &w.scale_id, 0));
    }
    return kTfLiteOk;
  }

  MatMulWeightQuantization weight_quant;
  TF_LITE_ENSURE_STATUS(
      GetMatMulWeightQuantization(context, tensor, /*k_axis=*/3, /*n_axis=*/0,
                                  /*allow_blockwise=*/true, &weight_quant));
  if (weight_quant.block_size > 0) {
    w.is_blockwise = true;
    w.block_size = weight_quant.block_size;
    // Drop the unit axis 2 from 4D [N, E, 1, K / block_size] to
    // [E, N, K / block_size] (and insert leading broadcast dims if
    // `zero_point` has lower rank).
    const int32_t perm_scale[] = {-3, -4, -1};
    if (weight_quant.zp_tensor_index >= 0) {
      const uint32_t raw_zp_val = GetOrCreateValueId(
          context, subgraph, tensor_to_value_id, weight_quant.zp_tensor_index);
      TF_LITE_ENSURE_YNN_STATUS(ynn_define_static_transpose(
          subgraph, 3, perm_scale, raw_zp_val, &w.zero_point_id, 0));
    }

    const uint32_t raw_scale_val = GetOrCreateValueId(
        context, subgraph, tensor_to_value_id, weight_quant.scale_tensor_index);
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_static_transpose(
        subgraph, 3, perm_scale, raw_scale_val, &w.scale_id, 0));
  } else if (weight_quant.scale_tensor_index >= 0) {
    // Non-blockwise tensor-backed quantization (MultiAxis with
    // blocksize == 0 or full-K BlockwiseV2): 4D [N|1, E|1, 1, 1] ->
    // 2D [E|1, N|1].
    const int32_t perm_2d[] = {-3, -4};
    const uint32_t raw_scale_val = GetOrCreateValueId(
        context, subgraph, tensor_to_value_id, weight_quant.scale_tensor_index);
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_static_transpose(
        subgraph, 2, perm_2d, raw_scale_val, &w.scale_id, 0));
    if (weight_quant.zp_tensor_index >= 0) {
      const uint32_t raw_zp_val = GetOrCreateValueId(
          context, subgraph, tensor_to_value_id, weight_quant.zp_tensor_index);
      TF_LITE_ENSURE_YNN_STATUS(ynn_define_static_transpose(
          subgraph, 2, perm_2d, raw_zp_val, &w.zero_point_id, 0));
    }
  } else {
    TF_LITE_ENSURE_STATUS(DefineQuantizationParams(
        context, subgraph, tensor, &w.scale_id, &w.zero_point_id));
    if (weight_quant.has_weight_layout) {
      const int32_t perm_1d[] = {0};
      for (uint32_t* id : {&w.scale_id, &w.zero_point_id}) {
        if (*id == YNN_INVALID_VALUE_ID) continue;
        uint32_t transposed_id = YNN_INVALID_VALUE_ID;
        TF_LITE_ENSURE_YNN_STATUS(ynn_define_static_transpose(
            subgraph, 1, perm_1d, *id, &transposed_id, 0));
        *id = transposed_id;
      }
    }
  }
  return kTfLiteOk;
}

TfLiteStatus DefineMoeRaggedDot(TfLiteContext* context, ynn_subgraph_t subgraph,
                                bool is_quantized, uint32_t slot_expert_id,
                                uint32_t a_id, uint32_t a_zp_id,
                                uint32_t a_scale_id, const WeightValues& w,
                                uint32_t* out_id) {
  if (!is_quantized) {
    TF_LITE_ENSURE_YNN_STATUS(
        ynn_define_ragged_dot(subgraph, /*num_k_dims=*/1, a_id, w.value_id,
                              YNN_INVALID_VALUE_ID, slot_expert_id, out_id, 0));
    return kTfLiteOk;
  }

  const uint32_t dot_flags =
      (context->tensors[w.tensor_index].type == kTfLiteInt8 &&
       w.zero_point_id == YNN_INVALID_VALUE_ID)
          ? YNN_NODE_FLAG_SYMMETRIC_B
          : 0;
  if (w.is_blockwise) {
    TF_LITE_ENSURE_YNN_STATUS(ynn::define_blockwise_dot(
        subgraph, a_id, a_zp_id, a_scale_id, w.value_id, w.zero_point_id,
        w.scale_id, w.block_size, /*bias_id=*/YNN_INVALID_VALUE_ID,
        ynn_type_fp32, *out_id, dot_flags, slot_expert_id));
    return kTfLiteOk;
  }

  // Compute per-expert column sums sum_b [E, N] = sum_k b[e, k, n] as
  // dot(1, w), which reuses `pack_b(w)` with the ragged dot below and avoids
  // reducing over the non-innermost K dimension.
  const int8_t one = 1;
  uint32_t one_id = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(
      ynn_define_tensor(subgraph, ynn_type_int8, 0, nullptr, &one,
                        YNN_VALUE_FLAG_COPY_DATA, &one_id));
  uint32_t sum_b_expanded = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_dot(subgraph, /*num_k_dims=*/1, one_id,
                                           w.value_id, YNN_INVALID_VALUE_ID,
                                           &sum_b_expanded, dot_flags));
  const int32_t slice_axis = -2;
  const int64_t slice_begin = 0;
  uint32_t sum_b = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_static_slice(
      subgraph, 1, &slice_axis, &slice_begin, nullptr, nullptr, sum_b_expanded,
      &sum_b, YNN_NODE_FLAG_SLICE_DIMS));

  const int32_t gather_axis_0 = 0;
  uint32_t sum_b_gathered = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_gather(subgraph, 1, &gather_axis_0, 2,
                                              sum_b, slot_expert_id,
                                              &sum_b_gathered, 0));

  uint32_t dot_zp = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(
      subgraph, ynn_binary_multiply, a_zp_id, sum_b_gathered, &dot_zp, 0));
  const int32_t zero = 0;
  uint32_t zero_id = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(
      ynn_define_tensor(subgraph, ynn_type_int32, 0, nullptr, &zero,
                        YNN_VALUE_FLAG_COPY_DATA, &zero_id));
  uint32_t accum_init = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(subgraph, ynn_binary_subtract,
                                              zero_id, dot_zp, &accum_init, 0));

  uint32_t dot_out = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(
      ynn_define_ragged_dot(subgraph, /*num_k_dims=*/1, a_id, w.value_id,
                            accum_init, slot_expert_id, &dot_out, dot_flags));

  const int32_t gather_expert_axis = -2;
  if (w.zero_point_id != YNN_INVALID_VALUE_ID) {
    const int32_t reduce_axis_a_k = -1;
    uint32_t sum_a = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_reduce(
        subgraph, ynn_reduce_sum, 1, &reduce_axis_a_k, a_id,
        YNN_INVALID_VALUE_ID, &sum_a, YNN_NODE_FLAG_KEEP_DIMS));
    const int32_t k_dim = context->tensors[w.tensor_index].dims->data[3];
    uint32_t k_id = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_YNN_STATUS(
        ynn_define_tensor(subgraph, ynn_type_int32, 0, nullptr, &k_dim,
                          YNN_VALUE_FLAG_COPY_DATA, &k_id));
    uint32_t a_zp_k = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(subgraph, ynn_binary_multiply,
                                                a_zp_id, k_id, &a_zp_k, 0));
    uint32_t sum_a_shifted = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(
        subgraph, ynn_binary_subtract, sum_a, a_zp_k, &sum_a_shifted, 0));
    uint32_t w_zp_for_mul = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_YNN_STATUS(
        ynn_define_gather(subgraph, 1, &gather_expert_axis, 2, w.zero_point_id,
                          slot_expert_id, &w_zp_for_mul, 0));
    uint32_t b_zp_term = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(subgraph, ynn_binary_multiply,
                                                sum_a_shifted, w_zp_for_mul,
                                                &b_zp_term, 0));
    uint32_t adjusted_dot = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(
        subgraph, ynn_binary_subtract, dot_out, b_zp_term, &adjusted_dot, 0));
    dot_out = adjusted_dot;
  }

  uint32_t dot_fp32 = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(
      ynn_define_convert(subgraph, dot_out, ynn_type_fp32, &dot_fp32, 0));

  uint32_t dot_scaled = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(
      subgraph, ynn_binary_multiply, dot_fp32, a_scale_id, &dot_scaled, 0));

  uint32_t w_scale_for_mul = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_gather(subgraph, 1, &gather_expert_axis,
                                              2, w.scale_id, slot_expert_id,
                                              &w_scale_for_mul, 0));

  TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(
      subgraph, ynn_binary_multiply, dot_scaled, w_scale_for_mul, out_id, 0));
  return kTfLiteOk;
}

TfLiteStatus ApplySoftcap(TfLiteContext* context, ynn_subgraph_t subgraph,
                          uint32_t x_id, float cap, uint32_t* out_id) {
  uint32_t inv_cap_id = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_STATUS(DefineScalarConstant(context, subgraph, ynn_type_fp32,
                                             1.0 / cap, &inv_cap_id));
  uint32_t scaled_id = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(subgraph, ynn_binary_multiply,
                                              x_id, inv_cap_id, &scaled_id, 0));
  uint32_t tanh_id = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(
      ynn_define_unary(subgraph, ynn_unary_tanh, scaled_id, &tanh_id, 0));
  uint32_t cap_id = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_STATUS(
      DefineScalarConstant(context, subgraph, ynn_type_fp32, cap, &cap_id));
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(subgraph, ynn_binary_multiply,
                                              tanh_id, cap_id, out_id, 0));
  return kTfLiteOk;
}

TfLiteStatus DefineMoeActivationAndGateMul(TfLiteContext* context,
                                           ynn_subgraph_t subgraph,
                                           MoeActivation activation,
                                           const MoeSoftcaps& softcaps,
                                           uint32_t gate, uint32_t up,
                                           uint32_t* mid_out) {
  uint32_t act_gate = YNN_INVALID_VALUE_ID;
  switch (activation) {
    case MoeActivation::kGeluTanh:
      TF_LITE_ENSURE_YNN_STATUS(
          ynn::define_approx_gelu(subgraph, gate, act_gate));
      break;
    case MoeActivation::kGelu:
      TF_LITE_ENSURE_YNN_STATUS(ynn::define_gelu(subgraph, gate, act_gate));
      break;
    case MoeActivation::kSilu: {
      uint32_t sig_gate = YNN_INVALID_VALUE_ID;
      TF_LITE_ENSURE_YNN_STATUS(
          ynn_define_unary(subgraph, ynn_unary_sigmoid, gate, &sig_gate, 0));
      uint32_t gate_val = gate;
      if (softcaps.gate > 0.0f) {
        gate_val = YNN_INVALID_VALUE_ID;
        TF_LITE_ENSURE_STATUS(
            ApplySoftcap(context, subgraph, gate, softcaps.gate, &gate_val));
      }
      TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(
          subgraph, ynn_binary_multiply, gate_val, sig_gate, &act_gate, 0));
      break;
    }
  }

  uint32_t up_val = up;
  if (softcaps.up > 0.0f) {
    up_val = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_STATUS(
        ApplySoftcap(context, subgraph, up, softcaps.up, &up_val));
  }

  TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(subgraph, ynn_binary_multiply,
                                              act_gate, up_val, mid_out, 0));
  return kTfLiteOk;
}

}  // namespace

bool IsMoe(const TfLiteRegistration* registration, const TfLiteNode* node) {
  if (registration == nullptr || node == nullptr) {
    return false;
  }
  if (registration->builtin_code == kTfLiteBuiltinStablehloComposite &&
      node->builtin_data != nullptr) {
    const auto* composite_params =
        static_cast<const TfLiteStablehloCompositeParams*>(node->builtin_data);
    return composite_params->name != nullptr &&
           strcmp(composite_params->name, "odml.moe_experts") == 0;
  }
  if (registration->builtin_code == kTfLiteBuiltinCustom &&
      registration->custom_name != nullptr) {
    return strcmp(registration->custom_name, "moe") == 0;
  }
  return false;
}

TfLiteStatus IsMoeSupported(const TfLiteRegistration* registration,
                            const TfLiteNode* node, TfLiteContext* context,
                            const TfLiteYNNPackDelegateOptions& options) {
  TF_LITE_ENSURE(context, IsMoe(registration, node));
  TF_LITE_ENSURE(context, node->inputs != nullptr && node->outputs != nullptr);
  TF_LITE_ENSURE(context, node->inputs->size == kNumInputsWithoutWeightScales ||
                              node->inputs->size == kNumInputsWithWeightScales);
  TF_LITE_ENSURE_EQ(context, node->outputs->size, 1);

  const std::optional<flexbuffers::Map> maybe_attr_map =
      GetFlexBufferMap(registration, node);
  TF_LITE_ENSURE(context, maybe_attr_map.has_value());
  const flexbuffers::Map attr_map = *maybe_attr_map;
  const std::optional<MoeActivation> activation = ParseMoeActivation(
      attr_map, registration->builtin_code == kTfLiteBuiltinCustom);
  TF_LITE_ENSURE(context, activation.has_value());
  TF_LITE_ENSURE(context, ParseMoeSoftcaps(attr_map, *activation).has_value());
  if (!attr_map["renormalized_top_weights"].IsNull()) {
    TF_LITE_ENSURE(context, attr_map["renormalized_top_weights"].AsBool());
  }

  for (int i = 0; i < node->inputs->size; ++i) {
    const int idx = node->inputs->data[i];
    TF_LITE_ENSURE(context, idx >= 0 && idx < context->tensors_size);
  }
  const int out_idx = node->outputs->data[0];
  TF_LITE_ENSURE(context, out_idx >= 0 && out_idx < context->tensors_size);

  const bool has_weight_scales =
      node->inputs->size == kNumInputsWithWeightScales;
  const MoeInputIndices idx = GetInputIndices(has_weight_scales);

  const TfLiteTensor& tokens = context->tensors[node->inputs->data[idx.tokens]];
  const TfLiteTensor& routing_weights =
      context->tensors[node->inputs->data[idx.routing_weights]];
  const TfLiteTensor& expert_indices =
      context->tensors[node->inputs->data[idx.expert_indices]];
  const TfLiteTensor& gate_weights =
      context->tensors[node->inputs->data[idx.gate]];
  const TfLiteTensor& up_weights = context->tensors[node->inputs->data[idx.up]];
  const TfLiteTensor& down_weights =
      context->tensors[node->inputs->data[idx.down]];
  const TfLiteTensor& scale = context->tensors[node->inputs->data[idx.scale]];
  const TfLiteTensor& output = context->tensors[out_idx];

  TF_LITE_ENSURE(context, IsTensorSupported(tokens));
  TF_LITE_ENSURE(context, IsTensorSupported(routing_weights));
  TF_LITE_ENSURE(context, IsTensorSupported(expert_indices));
  TF_LITE_ENSURE(context, IsTensorSupported(scale));
  TF_LITE_ENSURE(context, IsTensorSupported(output));

  TF_LITE_ENSURE(context, tflite::IsConstantTensor(&scale));

  TF_LITE_ENSURE(context, IsFloatType(tokens.type));
  TF_LITE_ENSURE(context, IsFloatType(routing_weights.type));
  TF_LITE_ENSURE_EQ(context, expert_indices.type, kTfLiteInt32);
  TF_LITE_ENSURE(context, IsFloatType(scale.type));
  TF_LITE_ENSURE(context, IsFloatType(output.type));
  TF_LITE_ENSURE_EQ(context, tokens.type, output.type);

  const TfLiteTensor* weights[] = {&gate_weights, &up_weights, &down_weights};
  const int weight_scale_indices[] = {idx.gate_scale, idx.up_scale,
                                      idx.down_scale};
  for (int i = 0; i < kNumWeights; ++i) {
    const TfLiteTensor* w = weights[i];
    const int scale_tensor_index =
        has_weight_scales ? node->inputs->data[weight_scale_indices[i]] : -1;
    TF_LITE_ENSURE(context, IsTensorTypeSupported(*w));
    TF_LITE_ENSURE(context, tflite::IsConstantTensor(w));
    TF_LITE_ENSURE(context,
                   IsFloatType(w->type) || IsQuantizedWeightType(w->type));
    TF_LITE_ENSURE_EQ(context, w->type, gate_weights.type);
    TF_LITE_ENSURE(context, w->dims != nullptr && w->dims->size == 4);
    TF_LITE_ENSURE_EQ(context, w->dims->data[2], 1);

    if (has_weight_scales) {
      TF_LITE_ENSURE(context, IsExplicitScaleWeightSupported(
                                  context, *w, scale_tensor_index, options));
    } else if (IsQuantizedWeightType(w->type)) {
      TF_LITE_ENSURE(context, IsQuantized(*w));
      MatMulWeightQuantization weight_quant;
      TF_LITE_ENSURE_STATUS(GetMatMulWeightQuantization(
          context, *w, /*k_axis=*/3, /*n_axis=*/0,
          options.enable_blockwise_quantization, &weight_quant));
      if (weight_quant.scale_tensor_index >= 0 &&
          !weight_quant.has_weight_layout) {
        const TfLiteTensor& scale_tensor =
            context->tensors[weight_quant.scale_tensor_index];
        TF_LITE_ENSURE_EQ(context, scale_tensor.dims->size, 4);
        TF_LITE_ENSURE(context,
                       scale_tensor.dims->data[0] == 1 ||
                           scale_tensor.dims->data[0] == w->dims->data[0]);
        TF_LITE_ENSURE(context,
                       scale_tensor.dims->data[1] == 1 ||
                           scale_tensor.dims->data[1] == w->dims->data[1]);
        TF_LITE_ENSURE_EQ(context, scale_tensor.dims->data[2], 1);
        const int expected_k_blocks =
            weight_quant.block_size > 0
                ? w->dims->data[3] / weight_quant.block_size
                : 1;
        TF_LITE_ENSURE_EQ(context, scale_tensor.dims->data[3],
                          expected_k_blocks);
      }
    } else {
      TF_LITE_ENSURE(context, IsTensorSupported(*w));
    }
  }

  const int num_experts = gate_weights.dims->data[1];
  const int d_mid = gate_weights.dims->data[0];
  const int d_in = gate_weights.dims->data[3];
  TF_LITE_ENSURE(context, num_experts > 0 && d_mid > 0 && d_in > 0);
  TF_LITE_ENSURE_EQ(context, up_weights.dims->data[0], d_mid);
  TF_LITE_ENSURE_EQ(context, up_weights.dims->data[1], num_experts);
  TF_LITE_ENSURE_EQ(context, up_weights.dims->data[3], d_in);
  TF_LITE_ENSURE_EQ(context, down_weights.dims->data[0], d_in);
  TF_LITE_ENSURE_EQ(context, down_weights.dims->data[1], num_experts);
  TF_LITE_ENSURE_EQ(context, down_weights.dims->data[3], d_mid);

  const size_t num_scale_elements = tflite::NumElements(&scale);
  TF_LITE_ENSURE(context,
                 num_scale_elements == 1 ||
                     num_scale_elements == static_cast<size_t>(num_experts));

  if (has_weight_scales) {
    TF_LITE_ENSURE(context, IsQuantizedWeightType(gate_weights.type));
    const int scale_indices[] = {idx.gate_scale, idx.up_scale, idx.down_scale};
    for (int i = 0; i < kNumWeights; ++i) {
      const TfLiteTensor& weight_scale =
          context->tensors[node->inputs->data[scale_indices[i]]];
      TF_LITE_ENSURE(context, IsTensorSupported(weight_scale));
      TF_LITE_ENSURE(context, tflite::IsConstantTensor(&weight_scale));
      TF_LITE_ENSURE(context, IsFloatType(weight_scale.type));
      TF_LITE_ENSURE(context, weight_scale.dims != nullptr &&
                                  weight_scale.dims->size == 4);
      TF_LITE_ENSURE_EQ(context, weight_scale.dims->data[0],
                        weights[i]->dims->data[0]);
      TF_LITE_ENSURE_EQ(context, weight_scale.dims->data[1], num_experts);
      TF_LITE_ENSURE_EQ(context, weight_scale.dims->data[2], 1);
      const int num_blocks = weight_scale.dims->data[3];
      TF_LITE_ENSURE(context, num_blocks > 0);
      TF_LITE_ENSURE_EQ(context, weights[i]->dims->data[3] % num_blocks, 0);
      if (num_blocks > 1) {
        TF_LITE_ENSURE(context, options.enable_blockwise_quantization);
      }
      if (weights[i]->quantization.type == kTfLiteMultiAxisQuantization) {
        const auto* ma_params = static_cast<const TfLiteMultiAxisQuantization*>(
            weights[i]->quantization.params);
        if (ma_params->blocksize > 0) {
          TF_LITE_ENSURE_EQ(context, num_blocks,
                            weights[i]->dims->data[3] / ma_params->blocksize);
        }
      } else if (weights[i]->quantization.type ==
                     kTfLiteBlockwiseQuantization ||
                 weights[i]->quantization.type ==
                     kTfLiteBlockwiseQuantizationV2) {
        MatMulWeightQuantization weight_quant;
        TF_LITE_ENSURE_STATUS(GetMatMulWeightQuantization(
            context, *weights[i], /*k_axis=*/3, /*n_axis=*/0,
            options.enable_blockwise_quantization, &weight_quant));
        const int expected_blocks =
            weight_quant.block_size > 0
                ? weights[i]->dims->data[3] / weight_quant.block_size
                : 1;
        TF_LITE_ENSURE_EQ(context, num_blocks, expected_blocks);
      }
    }
  }

  TF_LITE_ENSURE(context, tokens.dims != nullptr && tokens.dims->size == 3);
  TF_LITE_ENSURE(context, routing_weights.dims != nullptr &&
                              routing_weights.dims->size == 3);
  TF_LITE_ENSURE(context, expert_indices.dims != nullptr &&
                              expert_indices.dims->size == 3);
  TF_LITE_ENSURE(context, output.dims != nullptr && output.dims->size == 3);
  TF_LITE_ENSURE_EQ(context, tokens.dims->data[2], d_in);
  TF_LITE_ENSURE_EQ(context, output.dims->data[2], d_in);
  TF_LITE_ENSURE(context, tokens.dims->data[0] > 0 && tokens.dims->data[1] > 0);
  TF_LITE_ENSURE(context, expert_indices.dims->data[2] > 0);
  TF_LITE_ENSURE_EQ(context, routing_weights.dims->data[2],
                    expert_indices.dims->data[2]);
  TF_LITE_ENSURE_EQ(context, routing_weights.dims->data[0],
                    tokens.dims->data[0]);
  TF_LITE_ENSURE_EQ(context, routing_weights.dims->data[1],
                    tokens.dims->data[1]);
  TF_LITE_ENSURE_EQ(context, expert_indices.dims->data[0],
                    tokens.dims->data[0]);
  TF_LITE_ENSURE_EQ(context, expert_indices.dims->data[1],
                    tokens.dims->data[1]);
  TF_LITE_ENSURE_EQ(context, output.dims->data[0], tokens.dims->data[0]);
  TF_LITE_ENSURE_EQ(context, output.dims->data[1], tokens.dims->data[1]);

  if (registration->builtin_code == kTfLiteBuiltinCustom) {
    TF_LITE_ENSURE(context, node->custom_initial_data != nullptr &&
                                node->custom_initial_data_size > 0);
    for (const char* key : {"num_experts", "num_active_experts", "model_dim",
                            "hidden_dim", "weight_type"}) {
      TF_LITE_ENSURE(context, !attr_map[key].IsNull());
    }
    const int attr_num_experts = attr_map["num_experts"].AsInt32();
    const int attr_num_active_experts =
        attr_map["num_active_experts"].AsInt32();
    const int attr_model_dim = attr_map["model_dim"].AsInt32();
    const int attr_hidden_dim = attr_map["hidden_dim"].AsInt32();
    TF_LITE_ENSURE_EQ(context, attr_num_experts, num_experts);
    TF_LITE_ENSURE_EQ(context, attr_num_active_experts,
                      expert_indices.dims->data[2]);
    TF_LITE_ENSURE(context, attr_num_active_experts <= attr_num_experts);
    TF_LITE_ENSURE_EQ(context, attr_model_dim, d_in);
    TF_LITE_ENSURE_EQ(context, attr_hidden_dim, d_mid);

    const std::string weight_type = attr_map["weight_type"].AsString().str();
    if (weight_type == "fp32") {
      TF_LITE_ENSURE(context,
                     !has_weight_scales && gate_weights.type == kTfLiteFloat32);
    } else if (weight_type == "int8") {
      TF_LITE_ENSURE(context,
                     has_weight_scales && gate_weights.type == kTfLiteInt8);
    } else if (weight_type == "int4") {
      TF_LITE_ENSURE(context,
                     has_weight_scales && gate_weights.type == kTfLiteInt4);
    } else {
      return kTfLiteError;
    }
  }

  // Sub-byte weights pack several values into one byte along the innermost
  // dimension. `IsTensorSupported` checks that for the layout the weights
  // arrive in, but `DefineMoeNode` transposes [X, E, 1, Y] to [E, Y, X], which
  // makes the leading dimension the innermost one, so it has to hold a whole
  // number of bytes too.
  const int weights_per_byte =
      static_cast<int>(YnnTypeElementCount(GetYnnType(gate_weights.type)));
  if (weights_per_byte > 1) {
    for (const TfLiteTensor* w : weights) {
      TF_LITE_ENSURE_EQ(context, w->dims->data[0] % weights_per_byte, 0);
    }
  }

  return kTfLiteOk;
}

TfLiteStatus DefineMoeNode(TfLiteContext* context, ynn_subgraph_t subgraph,
                           TensorToValueIdMap& tensor_to_value_id,
                           uint32_t& next_external_id, MoeDispatch& dispatch,
                           const NodeInfo& node) {
  TF_LITE_ENSURE(context, node.inputs.size() == kNumInputsWithoutWeightScales ||
                              node.inputs.size() == kNumInputsWithWeightScales);
  TF_LITE_ENSURE_EQ(context, node.outputs.size(), 1);

  const bool has_weight_scales =
      node.inputs.size() == kNumInputsWithWeightScales;
  const MoeInputIndices idx = GetInputIndices(has_weight_scales);

  const TfLiteTensor& tokens = context->tensors[node.inputs[idx.tokens]];
  const TfLiteTensor& routing_weights =
      context->tensors[node.inputs[idx.routing_weights]];
  const TfLiteTensor& expert_indices =
      context->tensors[node.inputs[idx.expert_indices]];
  const TfLiteTensor& gate_weights = context->tensors[node.inputs[idx.gate]];
  const TfLiteTensor& scale = context->tensors[node.inputs[idx.scale]];

  TF_LITE_ENSURE(context, IsFloatType(tokens.type));
  TF_LITE_ENSURE(context, IsFloatType(routing_weights.type));
  TF_LITE_ENSURE_EQ(context, expert_indices.type, kTfLiteInt32);
  TF_LITE_ENSURE(context, IsFloatType(scale.type));

  const int num_experts = gate_weights.dims->data[1];

  TF_LITE_ENSURE(context, tflite::NumElements(&scale) == 1 ||
                              tflite::NumElements(&scale) == num_experts);

  const bool is_quantized = IsQuantizedWeightType(gate_weights.type);

  // A float dot needs both operands in the same type: YNNPACK has fp32, fp16
  // and bf16 kernels, all of which accumulate in fp32, but none for a mixed
  // pair.
  // TODO: If YNNPACK adds mixed-type float dot kernels, remove this conversion.
  const TfLiteType dot_float_type =
      tokens.type == gate_weights.type ? tokens.type : kTfLiteFloat32;

  WeightValues weights[kNumWeights] = {
      {node.inputs[idx.gate],
       has_weight_scales ? node.inputs[idx.gate_scale] : -1},
      {node.inputs[idx.up], has_weight_scales ? node.inputs[idx.up_scale] : -1},
      {node.inputs[idx.down],
       has_weight_scales ? node.inputs[idx.down_scale] : -1},
  };

  uint32_t scale_val = GetOrCreateValueId(context, subgraph, tensor_to_value_id,
                                          node.inputs[idx.scale]);

  // 1. Transpose constant weights from 4D [*, E, 1, *] to 3D [E, *, *],
  // dropping the unit axis 2 so the expert dimension E is on axis 0 and the
  // reduction dimension is on the second-to-last axis.
  const int32_t perm_3d[] = {1, 3, 0};
  constexpr size_t kRankWeights = 3;
  for (WeightValues& w : weights) {
    const uint32_t weights_val = GetOrCreateValueId(
        context, subgraph, tensor_to_value_id, w.tensor_index);
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_static_transpose(
        subgraph, kRankWeights, perm_3d, weights_val, &w.value_id, 0));
  }

  if (is_quantized) {
    for (WeightValues& w : weights) {
      TF_LITE_ENSURE_STATUS(DefineMoeWeightQuantization(
          context, subgraph, tensor_to_value_id, has_weight_scales, w));
    }
  }

  uint32_t tokens_val = GetOrCreateValueId(
      context, subgraph, tensor_to_value_id, node.inputs[idx.tokens]);
  uint32_t routing_weights_val = GetOrCreateValueId(
      context, subgraph, tensor_to_value_id, node.inputs[idx.routing_weights]);
  uint32_t expert_indices_val = GetOrCreateValueId(
      context, subgraph, tensor_to_value_id, node.inputs[idx.expert_indices]);
  uint32_t output_val = YNN_INVALID_VALUE_ID;
  auto out_it = tensor_to_value_id.find(node.outputs[0]);
  if (out_it != tensor_to_value_id.end()) {
    output_val = out_it->second;
  }

  // 2. Routing weights & scale: [B, N, K]
  uint32_t scale_1d = YNN_INVALID_VALUE_ID;
  if (scale.dims != nullptr && scale.dims->size > 1) {
    int32_t perm_last_axis[] = {scale.dims->size - 1};
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_static_transpose(
        subgraph, 1, perm_last_axis, scale_val, &scale_1d, 0));
  } else {
    scale_1d = scale_val;
  }

  int32_t gather_axis_0 = 0;
  uint32_t rw_scaled = routing_weights_val;
  size_t num_scale_elements = tflite::NumElements(&scale);
  if (num_scale_elements == 1) {
    rw_scaled = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(subgraph, ynn_binary_multiply,
                                                routing_weights_val, scale_1d,
                                                &rw_scaled, 0));
  } else if (num_scale_elements == static_cast<size_t>(num_experts)) {
    uint32_t scale_gathered = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_gather(subgraph, 1, &gather_axis_0, 3,
                                                scale_1d, expert_indices_val,
                                                &scale_gathered, 0));

    rw_scaled = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(subgraph, ynn_binary_multiply,
                                                routing_weights_val,
                                                scale_gathered, &rw_scaled, 0));
  }

  if (!is_quantized) {
    for (WeightValues& w : weights) {
      TF_LITE_ENSURE_STATUS(ConvertIfNeeded(
          context, subgraph, context->tensors[w.tensor_index].type,
          dot_float_type, w.value_id));
    }
  }

  auto dynamic_quantize = [&](uint32_t input_id, uint32_t* quant_id,
                              uint32_t* zp_id,
                              uint32_t* scale_id) -> TfLiteStatus {
    int32_t reduce_axis_last = -1;
    uint32_t min_max_id = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_reduce(
        subgraph, ynn_reduce_min_max, 1, &reduce_axis_last, input_id,
        YNN_INVALID_VALUE_ID, &min_max_id, YNN_NODE_FLAG_KEEP_DIMS));

    TF_LITE_ENSURE_YNN_STATUS(ynn_define_dynamic_quantization(
        subgraph, min_max_id, ynn_type_int8, zp_id, scale_id, 0));

    TF_LITE_ENSURE_YNN_STATUS(ynn_define_quantize(
        subgraph, input_id, ynn_type_int8, *zp_id, *scale_id, quant_id, 0));
    return kTfLiteOk;
  };

  // 3. Define external inputs for host-partitioned `(token, expert)` routing
  // so each expert `e` computes a contiguous run of rows via
  // `ynn_define_ragged_dot`.
  dispatch.tokens_tensor_index = node.inputs[idx.tokens];
  dispatch.routing_weights_tensor_index = node.inputs[idx.routing_weights];
  dispatch.expert_indices_tensor_index = node.inputs[idx.expert_indices];
  dispatch.num_experts = num_experts;
  dispatch.slot_token_id = next_external_id++;
  dispatch.slot_expert_id = next_external_id++;
  dispatch.token_slot_id = next_external_id++;

  const size_t slot_dims[2] = {0, 1};
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_tensor(
      subgraph, ynn_type_int32, 2, slot_dims, nullptr,
      YNN_VALUE_FLAG_EXTERNAL_INPUT, &dispatch.slot_token_id));
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_tensor(
      subgraph, ynn_type_int32, 2, slot_dims, nullptr,
      YNN_VALUE_FLAG_EXTERNAL_INPUT, &dispatch.slot_expert_id));
  const size_t token_slot_dims[4] = {0, 0, 0, 1};
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_tensor(
      subgraph, ynn_type_int32, 4, token_slot_dims, nullptr,
      YNN_VALUE_FLAG_EXTERNAL_INPUT, &dispatch.token_slot_id));

  // [B, N, D_in] -> [T, D_in]
  uint32_t tokens_flat = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(
      ynn_define_fuse_dim(subgraph, 0, 2, tokens_val, &tokens_flat, 0));

  // Quantize the tokens before gathering them, so that each token is only
  // quantized once. [T, D_in] gathered by [R, 1] -> [R, D_in], and the
  // quantization parameters [T, 1] -> [R, 1].
  auto gather_slots = [&](uint32_t input, uint32_t* output) -> TfLiteStatus {
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_gather(subgraph, 1, &gather_axis_0, 2,
                                                input, dispatch.slot_token_id,
                                                output, 0));
    return kTfLiteOk;
  };
  uint32_t a = YNN_INVALID_VALUE_ID;
  uint32_t a_zp = YNN_INVALID_VALUE_ID;
  uint32_t a_scale = YNN_INVALID_VALUE_ID;
  if (is_quantized) {
    uint32_t tokens_q = YNN_INVALID_VALUE_ID;
    uint32_t tokens_zp = YNN_INVALID_VALUE_ID;
    uint32_t tokens_scale = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_STATUS(
        dynamic_quantize(tokens_flat, &tokens_q, &tokens_zp, &tokens_scale));
    TF_LITE_ENSURE_STATUS(gather_slots(tokens_q, &a));
    TF_LITE_ENSURE_STATUS(gather_slots(tokens_zp, &a_zp));
    TF_LITE_ENSURE_STATUS(gather_slots(tokens_scale, &a_scale));
  } else {
    TF_LITE_ENSURE_STATUS(ConvertIfNeeded(context, subgraph, tokens.type,
                                          dot_float_type, tokens_flat));
    TF_LITE_ENSURE_STATUS(gather_slots(tokens_flat, &a));
  }

  // 4. [R, D_in] x [E, D_in, *] -> [R, *] via ragged_dot.
  uint32_t gate = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_STATUS(DefineMoeRaggedDot(context, subgraph, is_quantized,
                                           dispatch.slot_expert_id, a, a_zp,
                                           a_scale, weights[kGate], &gate));

  const std::optional<flexbuffers::Map> maybe_attr_map = GetFlexBufferMap(node);
  TF_LITE_ENSURE(context, maybe_attr_map.has_value());
  const flexbuffers::Map attr_map = *maybe_attr_map;
  if (node.builtin_code == kTfLiteBuiltinCustom) {
    TF_LITE_ENSURE(context, !attr_map["num_active_experts"].IsNull());
    dispatch.fixed_top_k = attr_map["num_active_experts"].AsInt32();
  }

  const std::optional<MoeActivation> activation =
      ParseMoeActivation(attr_map, node.builtin_code == kTfLiteBuiltinCustom);
  TF_LITE_ENSURE(context, activation.has_value());
  const std::optional<MoeSoftcaps> softcaps =
      ParseMoeSoftcaps(attr_map, *activation);
  TF_LITE_ENSURE(context, softcaps.has_value());

  uint32_t up = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_STATUS(DefineMoeRaggedDot(context, subgraph, is_quantized,
                                           dispatch.slot_expert_id, a, a_zp,
                                           a_scale, weights[kUp], &up));

  uint32_t mid = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_STATUS(DefineMoeActivationAndGateMul(
      context, subgraph, *activation, *softcaps, gate, up, &mid));

  uint32_t mid_in = mid;
  uint32_t mid_zp = YNN_INVALID_VALUE_ID;
  uint32_t mid_scale = YNN_INVALID_VALUE_ID;
  if (is_quantized) {
    mid_in = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_STATUS(dynamic_quantize(mid, &mid_in, &mid_zp, &mid_scale));
  } else {
    TF_LITE_ENSURE_STATUS(ConvertIfNeeded(context, subgraph, kTfLiteFloat32,
                                          dot_float_type, mid_in));
  }

  uint32_t expert_out = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_STATUS(DefineMoeRaggedDot(
      context, subgraph, is_quantized, dispatch.slot_expert_id, mid_in, mid_zp,
      mid_scale, weights[kDown], &expert_out));

  // 5. Combine: [R, D_out] gathered by [B, N, K, 1] -> [B, N, K, D_out],
  // weighted by routing weights [B, N, K, 1], and reduced over K ->
  // [B, N, D_out].
  uint32_t token_out = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(
      ynn_define_gather(subgraph, 1, &gather_axis_0, 4, expert_out,
                        dispatch.token_slot_id, &token_out, 0));
  const int32_t expand_axis_3 = 3;
  uint32_t rw_4d = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_static_expand_dims(
      subgraph, 1, &expand_axis_3, rw_scaled, &rw_4d, 0));
  uint32_t weighted_out = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_YNN_STATUS(ynn_define_binary(
      subgraph, ynn_binary_multiply, token_out, rw_4d, &weighted_out, 0));
  const int32_t reduce_axis_2 = 2;
  const TfLiteTensor& output = context->tensors[node.outputs[0]];
  if (out_it != tensor_to_value_id.end() && output.type != kTfLiteFloat32) {
    uint32_t out_fp32 = YNN_INVALID_VALUE_ID;
    TF_LITE_ENSURE_YNN_STATUS(
        ynn_define_reduce(subgraph, ynn_reduce_sum, 1, &reduce_axis_2,
                          weighted_out, YNN_INVALID_VALUE_ID, &out_fp32, 0));
    TF_LITE_ENSURE_YNN_STATUS(ynn_define_convert(
        subgraph, out_fp32, GetYnnType(output.type), &output_val, 0));
  } else {
    TF_LITE_ENSURE_YNN_STATUS(
        ynn_define_reduce(subgraph, ynn_reduce_sum, 1, &reduce_axis_2,
                          weighted_out, YNN_INVALID_VALUE_ID, &output_val, 0));
    if (out_it == tensor_to_value_id.end()) {
      TF_LITE_ENSURE_STATUS(ConvertIfNeeded(context, subgraph, kTfLiteFloat32,
                                            output.type, output_val));
    }
  }

  tensor_to_value_id[node.outputs[0]] = output_val;

  return kTfLiteOk;
}

TfLiteStatus SetMoeDispatchShapes(TfLiteContext* context, ynn_runtime_t runtime,
                                  MoeDispatch& dispatch) {
  TF_LITE_ENSURE(context, dispatch.expert_indices_tensor_index >= 0 &&
                              dispatch.expert_indices_tensor_index <
                                  context->tensors_size);
  const TfLiteTensor& expert_indices =
      context->tensors[dispatch.expert_indices_tensor_index];
  TF_LITE_ENSURE(context, expert_indices.dims != nullptr &&
                              expert_indices.dims->size == 3 &&
                              expert_indices.dims->data[0] > 0 &&
                              expert_indices.dims->data[1] > 0 &&
                              expert_indices.dims->data[2] > 0);
  const size_t batch_size = static_cast<size_t>(expert_indices.dims->data[0]);
  const size_t seq_len = static_cast<size_t>(expert_indices.dims->data[1]);
  const size_t top_k = static_cast<size_t>(expert_indices.dims->data[2]);
  if (dispatch.fixed_top_k > 0) {
    TF_LITE_ENSURE_EQ(context, top_k,
                      static_cast<size_t>(dispatch.fixed_top_k));
  }
  dispatch.top_k = static_cast<int>(top_k);
  TF_LITE_ENSURE(context,
                 seq_len <= std::numeric_limits<size_t>::max() / batch_size);
  const size_t num_tokens = batch_size * seq_len;
  TF_LITE_ENSURE(context,
                 top_k <= std::numeric_limits<size_t>::max() / num_tokens);
  const size_t num_selected = num_tokens * top_k;

  if (dispatch.tokens_tensor_index >= 0) {
    const TfLiteTensor& tokens = context->tensors[dispatch.tokens_tensor_index];
    TF_LITE_ENSURE(context, tokens.dims != nullptr && tokens.dims->size == 3);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(tokens.dims->data[0]),
                      batch_size);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(tokens.dims->data[1]),
                      seq_len);
  }
  if (dispatch.routing_weights_tensor_index >= 0) {
    const TfLiteTensor& rw =
        context->tensors[dispatch.routing_weights_tensor_index];
    TF_LITE_ENSURE(context, rw.dims != nullptr && rw.dims->size == 3);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(rw.dims->data[0]),
                      batch_size);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(rw.dims->data[1]), seq_len);
    TF_LITE_ENSURE_EQ(context, static_cast<size_t>(rw.dims->data[2]), top_k);
  }

  const size_t slot_dims[2] = {num_selected, 1};
  TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_shape(
      runtime, dispatch.slot_token_id, 2, slot_dims));
  TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_shape(
      runtime, dispatch.slot_expert_id, 2, slot_dims));
  const size_t token_slot_dims[4] = {batch_size, seq_len, top_k, 1};
  TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_shape(
      runtime, dispatch.token_slot_id, 4, token_slot_dims));
  return kTfLiteOk;
}

TfLiteStatus SetupMoeDispatch(TfLiteContext* context, ynn_runtime_t runtime,
                              MoeDispatch& dispatch) {
  const TfLiteTensor& expert_indices =
      context->tensors[dispatch.expert_indices_tensor_index];
  TF_LITE_ENSURE_EQ(context, expert_indices.type, kTfLiteInt32);
  const int32_t* expert_indices_data = expert_indices.data.i32;
  TF_LITE_ENSURE(context, dispatch.top_k > 0);
  const size_t top_k = static_cast<size_t>(dispatch.top_k);
  const size_t num_selected =
      static_cast<size_t>(tflite::NumElements(&expert_indices));
  TF_LITE_ENSURE_EQ(context, num_selected % top_k, 0);
  const size_t num_tokens = num_selected / top_k;
  TF_LITE_ENSURE(context, num_selected == 0 || expert_indices_data != nullptr);
  const int num_experts = dispatch.num_experts;
  const size_t max_slots =
      static_cast<size_t>(std::numeric_limits<int32_t>::max());
  TF_LITE_ENSURE(context, num_selected <= max_slots);

  // Count selections per expert and compute group offsets via prefix sum.
  dispatch.group_offsets.assign(num_experts, 0);
  for (size_t i = 0; i < num_selected; ++i) {
    const int32_t e = expert_indices_data[i];
    TF_LITE_ENSURE_MSG(context, 0 <= e && e < num_experts,
                       "MoE expert index out of range");
    ++dispatch.group_offsets[e];
  }

  int32_t offset = 0;
  for (int e = 0; e < num_experts; ++e) {
    const int32_t count = dispatch.group_offsets[e];
    dispatch.group_offsets[e] = offset;
    offset += count;
  }

  dispatch.slot_token.assign(num_selected, 0);
  dispatch.slot_expert.assign(num_selected, 0);
  dispatch.token_slot.resize(num_selected);

  for (size_t t = 0; t < num_tokens; ++t) {
    const int32_t* row = expert_indices_data + t * top_k;
    int32_t* out_slots = dispatch.token_slot.data() + t * top_k;
    for (size_t k = 0; k < top_k; ++k) {
      const int32_t e = row[k];
      const int32_t slot = dispatch.group_offsets[e]++;
      out_slots[k] = slot;
      dispatch.slot_token[slot] = static_cast<int32_t>(t);
      dispatch.slot_expert[slot] = e;
    }
  }

  TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_data(
      runtime, dispatch.slot_token_id, dispatch.slot_token.data()));
  TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_data(
      runtime, dispatch.slot_expert_id, dispatch.slot_expert.data()));
  TF_LITE_ENSURE_YNN_STATUS(ynn_set_external_value_data(
      runtime, dispatch.token_slot_id, dispatch.token_slot.data()));
  return kTfLiteOk;
}

}  // namespace ynnpack
}  // namespace tflite
