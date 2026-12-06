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

#ifndef TENSORFLOW_LITE_DELEGATES_YNNPACK_UTILS_H_
#define TENSORFLOW_LITE_DELEGATES_YNNPACK_UTILS_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "absl/container/flat_hash_map.h"
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "tensorflow/lite/core/c/builtin_op_data.h"
#include "tensorflow/lite/core/c/common.h"

#define TF_LITE_ENSURE_YNN_STATUS(x) \
  TF_LITE_ENSURE(context, (x) == ynn_status_success)

namespace tflite {
namespace ynnpack {

using TensorToValueIdMap = absl::flat_hash_map<int, uint32_t>;

enum class CompositeOpType {
  kNone = 0,
  kRuntimeBmm,
  kSdpa,
  kMoe,
  kGatedDeltaBlock,
  kGatedDeltaUpdate,
};

struct NodeInfo {
  int node_index;
  int builtin_code;
  std::vector<int> inputs;
  std::vector<int> outputs;
  TfLiteFusedActivation activation;
  CompositeOpType composite_op_type = CompositeOpType::kNone;
  // Op parameters captured from the TfLiteNode/TfLiteRegistration when the
  // delegate kernel is initialized. `TfLiteContext::GetNodeAndRegistration` is
  // only available while the delegate is being applied, but the YNNPACK
  // subgraph may need to be rebuilt later from `Prepare` (e.g. after an input
  // tensor is resized), so everything needed to define nodes is cached here.
  // These point at memory owned by the TfLite node (or model), which outlives
  // the delegate kernel.
  const void* builtin_data = nullptr;
  const char* custom_name = nullptr;
  const void* custom_initial_data = nullptr;
  int custom_initial_data_size = 0;
};

struct DummyInputInfo {
  int param_tensor_index;
  uint32_t dummy_val_id;
  int seq_axis;
  size_t full_dims[YNN_MAX_TENSOR_RANK];
  size_t rank;
};

// Generic helpers
ynn_type GetYnnType(TfLiteType type);
size_t YnnTypeElementCount(ynn_type type);
ynn_unary_operator GetYnnUnaryOperator(int builtin_code);
ynn_binary_operator GetYnnBinaryOperator(int builtin_code);
ynn_reduce_operator GetYnnReduceOperator(int builtin_code);
bool IsUnaryOp(int builtin_code);
bool IsBinaryOp(int builtin_code);
bool IsStablehloOp(int builtin_code);
bool IsQuantized(const TfLiteTensor& tensor);
// Check if a tensor is constant, or if `allow_prepare` is true, that a tensor
// is constant between `Prepare` calls.
bool IsConstant(const TfLiteTensor& tensor, bool allow_prepare = false);
bool IsSupportedQuantization(const TfLiteTensor& tensor,
                             bool allow_per_channel = false);
bool IsTensorTypeSupported(const TfLiteTensor& tensor);
bool IsTensorSupported(const TfLiteTensor& tensor,
                       bool allow_per_channel = false);
bool QuantizationParamsEqual(const TfLiteTensor& tensor1,
                             const TfLiteTensor& tensor2);
bool IsActivationSupported(TfLiteFusedActivation activation,
                           TfLiteType output_type);
TfLiteFusedActivation GetFusedActivation(const TfLiteRegistration* registration,
                                         const TfLiteNode* node);

// Returns the custom/composite op attributes of `node` as a flexbuffer map, an
// empty map if no attributes are present, or `std::nullopt` if the attribute
// buffer is malformed or not a map.
std::optional<flexbuffers::Map> GetFlexBufferMap(const NodeInfo& node);
std::optional<flexbuffers::Map> GetFlexBufferMap(
    const TfLiteRegistration* registration, const TfLiteNode* node);

// Find a dummy input we can use for a particular runtime_bmm op. Often, many
// runtime_bmm ops use the same params tensor, which can share a dummy input.
TfLiteStatus GetOrCreateDummyInput(TfLiteContext* context,
                                   ynn_subgraph_t subgraph,
                                   uint32_t& next_external_id,
                                   std::vector<DummyInputInfo>& dummy_inputs,
                                   int param_tensor_index, int seq_axis,
                                   size_t rank, const size_t* full_dims,
                                   ynn_type type, uint32_t* dummy_val_id_out);

TfLiteStatus GetTfLiteTensorValueAsDouble(TfLiteContext* context,
                                          const TfLiteTensor& tensor, int index,
                                          double* value);

// YNNPACK graph building helpers
TfLiteStatus DefineYnnStencil(TfLiteContext* context, ynn_subgraph_t subgraph,
                              const TfLiteTensor& input_tensor,
                              uint32_t input_id, size_t filter_height,
                              size_t filter_width, size_t stride_height,
                              size_t stride_width, size_t dilation_height,
                              size_t dilation_width, TfLitePadding padding,
                              float padding_value, uint32_t* stencil_id);

TfLiteStatus DefineScalarConstant(TfLiteContext* context,
                                  ynn_subgraph_t subgraph, ynn_type type,
                                  double value, uint32_t* id_out);

// Defines quantization parameters (scale and zero point) for a tensor in the
// YNNPACK subgraph. Supports per-tensor (rank 0) and per-channel affine
// quantization (rank matching `tensor`, broadcasting along non-quantized axes).
// Blockwise and multi-axis quantization are handled by op-specific builders.
// If the tensor is not quantized, returns `kTfLiteOk` and leaves `scale_id` and
// `zp_id` set to `YNN_INVALID_VALUE_ID`.
TfLiteStatus DefineQuantizationParams(TfLiteContext* context,
                                      ynn_subgraph_t subgraph,
                                      const TfLiteTensor& tensor,
                                      uint32_t* scale_id, uint32_t* zp_id);

// Validates `scale_idx` and resolves optional `zp_idx` (`BlockwiseQuantization`
// or `MultiAxisQuantization`) to `-1` when absent or to a validated constant
// integer tensor index whose shape is broadcast-compatible with `scale_tensor`
// (trailing-aligned axes equal to `1` or `scale_tensor`'s extent). FlatBuffers
// leaves omitted `int` fields at `0` rather than `-1`, so `zp_idx == 0` is
// treated as absent unless `tensors[0]` is a valid constant integer zero-point
// tensor distinct from `quantized_tensor` and `scale_idx` with the same rank
// as `scale_tensor` and broadcast-compatible extents.
TfLiteStatus ResolveZeroPointTensorIndex(TfLiteContext* context,
                                         const TfLiteTensor& quantized_tensor,
                                         int scale_idx, int zp_idx,
                                         int* resolved_zp_idx);

struct MatMulWeightQuantization {
  // Tensor indices for tensor-backed quantization (Blockwise, MultiAxis,
  // BlockwiseV2); -1 for Affine/legacy or unquantized.
  int scale_tensor_index = -1;
  int zp_tensor_index = -1;
  // > 0 when quantization varies along K and needs ynn::define_blockwise_dot.
  int block_size = 0;
  // True when scale/zp tensors are rank-N in weights' dimension order
  // (per-channel Affine or BlockwiseV2), rather than scalar or
  // [..., N, num_blocks] (Blockwise v1 / MultiAxis).
  bool has_weight_layout = false;
};

// Validates and parses quantization parameters for matmul/dot weights reduced
// along `k_axis` with output channel axis `n_axis`. Enforces `allow_blockwise`
// when quantization varies along `k_axis`.
TfLiteStatus GetMatMulWeightQuantization(TfLiteContext* context,
                                         const TfLiteTensor& weights,
                                         int k_axis, int n_axis,
                                         bool allow_blockwise,
                                         MatMulWeightQuantization* info);

TfLiteStatus ApplyActivation(TfLiteContext* context, ynn_subgraph_t subgraph,
                             TfLiteFusedActivation activation,
                             uint32_t input_id, uint32_t& output_id,
                             int output_tensor_index, ynn_type internal_type);

TfLiteStatus ApplyClamp(TfLiteContext* context, ynn_subgraph_t subgraph,
                        double min_val, double max_val, uint32_t input_id,
                        uint32_t& output_id, int output_tensor_index,
                        ynn_type internal_type);

TfLiteStatus DequantizeIfNeeded(TfLiteContext* context, ynn_subgraph_t subgraph,
                                TensorToValueIdMap& tensor_to_value_id,
                                int tensor_index, uint32_t val_id,
                                uint32_t* float_val_id);

TfLiteStatus Quantize(TfLiteContext* context, ynn_subgraph_t subgraph,
                      TensorToValueIdMap& tensor_to_value_id, int tensor_index,
                      uint32_t float_val_id, uint32_t quant_val_id);

uint32_t GetOrCreateValueId(TfLiteContext* context, ynn_subgraph_t subgraph,
                            TensorToValueIdMap& mapping, int tensor_index);

TfLiteStatus ImplementMutualBroadcasting(TfLiteContext* context,
                                         ynn_subgraph_t subgraph, int rank_a,
                                         int rank_b, int exclude_a,
                                         int exclude_b, uint32_t& current_a_id,
                                         uint32_t& current_b_id);

// Template helper for decomposed unary nodes
template <typename F>
TfLiteStatus DefineDecomposedUnaryNode(TfLiteContext* context,
                                       ynn_subgraph_t subgraph,
                                       TensorToValueIdMap& tensor_to_value_id,
                                       const NodeInfo& node,
                                       F&& define_float_subgraph) {
  TF_LITE_ENSURE_EQ(context, node.inputs.size(), 1);
  TF_LITE_ENSURE_EQ(context, node.outputs.size(), 1);

  int input_tensor_index = node.inputs[0];
  int output_tensor_index = node.outputs[0];

  uint32_t input_val_id = GetOrCreateValueId(
      context, subgraph, tensor_to_value_id, input_tensor_index);
  TF_LITE_ENSURE(context, input_val_id != YNN_INVALID_VALUE_ID);
  uint32_t output_val_id = GetOrCreateValueId(
      context, subgraph, tensor_to_value_id, output_tensor_index);
  TF_LITE_ENSURE(context, output_val_id != YNN_INVALID_VALUE_ID);

  const TfLiteTensor& output_tensor = context->tensors[output_tensor_index];
  bool is_output_quantized = IsQuantized(output_tensor);
  TfLiteFusedActivation activation = node.activation;

  uint32_t float_input_val_id = YNN_INVALID_VALUE_ID;
  TF_LITE_ENSURE_STATUS(DequantizeIfNeeded(
      context, subgraph, tensor_to_value_id, input_tensor_index, input_val_id,
      &float_input_val_id));

  ynn_type internal_type = IsQuantized(output_tensor)
                               ? ynn_type_fp32
                               : GetYnnType(output_tensor.type);
  uint32_t float_output_val_id = YNN_INVALID_VALUE_ID;

  if (!is_output_quantized && activation == kTfLiteActNone) {
    float_output_val_id = output_val_id;
  }

  TF_LITE_ENSURE_STATUS(
      define_float_subgraph(float_input_val_id, float_output_val_id));

  uint32_t active_output_val_id = float_output_val_id;

  if (activation != kTfLiteActNone) {
    uint32_t activation_output_val_id = output_val_id;
    if (is_output_quantized) {
      activation_output_val_id = YNN_INVALID_VALUE_ID;
    }
    TF_LITE_ENSURE_STATUS(ApplyActivation(
        context, subgraph, activation, float_output_val_id,
        activation_output_val_id, output_tensor_index, internal_type));
    active_output_val_id = activation_output_val_id;
  }

  if (is_output_quantized) {
    TF_LITE_ENSURE_STATUS(Quantize(context, subgraph, tensor_to_value_id,
                                   output_tensor_index, active_output_val_id,
                                   output_val_id));
  }

  return kTfLiteOk;
}

}  // namespace ynnpack
}  // namespace tflite

#endif  // TENSORFLOW_LITE_DELEGATES_YNNPACK_UTILS_H_
