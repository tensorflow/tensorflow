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

#include "xla/backends/gpu/hlo/transforms/cudnn_custom_call_compiler.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/transforms/block_scaling_rewriter.h"
#include "xla/backends/gpu/hlo/utils/determinism.h"
#include "xla/backends/gpu/hlo/utils/fingerprint_utils.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_clone_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/cuda/cuda_dnn.h"
#include "xla/stream_executor/cuda/cudnn_frontend_helpers.h"
#include "xla/stream_executor/cuda/cudnn_sdpa_score_mod.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/engine_options.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

namespace {
namespace m = match;

inline absl::StatusOr<CudnnfMHAMaskKind> AsCudnnFmhaMaskKind(
    CudnnfMHABackendConfig_MaskType mask_type) {
  switch (mask_type) {
    case CudnnfMHABackendConfig::NO_MASK:
      return CudnnfMHAMaskKind::kNoMask;
    case CudnnfMHABackendConfig::PADDING:
      return CudnnfMHAMaskKind::kPadding;
    case CudnnfMHABackendConfig::CAUSAL:
      return CudnnfMHAMaskKind::kCausal;
    case CudnnfMHABackendConfig::PADDING_CAUSAL:
      return CudnnfMHAMaskKind::kPaddingCausal;
    case CudnnfMHABackendConfig::ALIBI:
      return CudnnfMHAMaskKind::kAlibi;
    default:
      return xla::Internal("Unknown fmha mask kind.");
  }
}

absl::StatusOr<se::dnn::FMHAMaskKind> GetDNNFmhaMaskKindFromCudnnFmhaMaskKind(
    CudnnfMHAMaskKind kind) {
  switch (kind) {
    case CudnnfMHAMaskKind::kNoMask:
      return se::dnn::NO_MASK;
    case CudnnfMHAMaskKind::kPadding:
      return se::dnn::PADDING;
    case CudnnfMHAMaskKind::kCausal:
      return se::dnn::CAUSAL;
    case CudnnfMHAMaskKind::kPaddingCausal:
      return se::dnn::PADDING_CAUSAL;
    case CudnnfMHAMaskKind::kAlibi:
      return se::dnn::ALIBI;
    default:
      return Internal("Unexpected fmha mask kind");
  }
}

using se::dnn::DataType;
using se::dnn::MatmulTensorDescriptor;
using se::dnn::TensorDescriptor;

absl::StatusOr<TensorDescriptor> TensorDescriptorFor(const Shape& shape) {
  ABSL_ASSIGN_OR_RETURN(const DataType type,
                   GetDNNDataTypeFromPrimitiveType(shape.element_type()));
  return TensorDescriptor::For(type, shape.dimensions(),
                               shape.layout().minor_to_major());
}

enum Side { LHS, RHS };

absl::StatusOr<MatmulTensorDescriptor> MatmulTensorDescriptorFor(
    const Shape& shape, const DotDimensionNumbers& dnums, const Side side) {
  ABSL_ASSIGN_OR_RETURN(const DataType type,
                   GetDNNDataTypeFromPrimitiveType(shape.element_type()));
  return MatmulTensorDescriptor::For(
      type, shape.dimensions(), shape.layout().minor_to_major(),
      (side == LHS) ? dnums.lhs_batch_dimensions()
                    : dnums.rhs_batch_dimensions(),
      (side == LHS) ? dnums.lhs_contracting_dimensions()
                    : dnums.rhs_contracting_dimensions());
}

absl::StatusOr<se::gpu::CudnnGraph> BuildGraphForCustomCallToForwardFMHA(
    const se::DeviceDescription& gpu_device_info,
    HloCustomCallInstruction* custom_call) {
  ABSL_ASSIGN_OR_RETURN(const xla::gpu::CudnnfMHAKind kind,
                   xla::gpu::GetCudnnfMHAKind(custom_call));
  ABSL_ASSIGN_OR_RETURN(const auto gpu_config,
                   custom_call->backend_config<xla::gpu::GpuBackendConfig>());
  const xla::gpu::CudnnfMHABackendConfig& config =
      gpu_config.cudnn_fmha_backend_config();

  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor q,
      MatmulTensorDescriptorFor(custom_call->operand(0)->shape(),
                                config.bmm1_dot_dimension_numbers(), LHS));
  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor k,
      MatmulTensorDescriptorFor(custom_call->operand(1)->shape(),
                                config.bmm1_dot_dimension_numbers(), RHS));
  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor v,
      MatmulTensorDescriptorFor(custom_call->operand(2)->shape(),
                                config.bmm2_dot_dimension_numbers(), RHS));
  ABSL_ASSIGN_OR_RETURN(
      TensorDescriptor output,
      TensorDescriptorFor(ShapeUtil::GetSubshape(custom_call->shape(), {0})));

  std::optional<se::dnn::TensorDescriptor> activation;
  const bool has_activation =
      xla::ShapeUtil::TupleElementCount(custom_call->shape()) == 3;
  if (has_activation) {
    ABSL_ASSIGN_OR_RETURN(activation, TensorDescriptorFor(ShapeUtil::GetSubshape(
                                     custom_call->shape(), {1})));
  }

  int input_index = 3;
  std::optional<se::dnn::TensorDescriptor> bias;
  if (kind == CudnnfMHAKind::kScaleBiasSoftmax ||
      kind == CudnnfMHAKind::kScaleBiasSoftmaxDropout) {
    const HloInstruction& bias_hlo = *custom_call->operand(3);
    ABSL_ASSIGN_OR_RETURN(bias, TensorDescriptorFor(bias_hlo.shape()));
    input_index++;
  }

  const double dropout_rate = config.dropout_rate();

  ABSL_ASSIGN_OR_RETURN(CudnnfMHAMaskKind cudnn_mask_type,
                   AsCudnnFmhaMaskKind(config.mask_type()));
  ABSL_ASSIGN_OR_RETURN(se::dnn::FMHAMaskKind dnn_mask_type,
                   GetDNNFmhaMaskKindFromCudnnFmhaMaskKind(cudnn_mask_type));

  const int sliding_window_length = config.sliding_window_length();
  const int max_seg_per_batch = config.max_seg_per_batch();
  const bool is_paged_attention = config.is_paged_attention();

  if (config.mask_type() == xla::gpu::CudnnfMHABackendConfig::PADDING ||
      config.mask_type() == xla::gpu::CudnnfMHABackendConfig::PADDING_CAUSAL ||
      max_seg_per_batch > 1 || is_paged_attention) {
    // skip q_seqlen and kv_seqlen
    input_index += 2;
  }

  if (max_seg_per_batch > 1) {
    // skip q_offsets and kv_offsets
    input_index += 2;
  }

  std::optional<se::dnn::TensorDescriptor> page_table_k;
  std::optional<se::dnn::TensorDescriptor> page_table_v;
  if (is_paged_attention) {
    ABSL_ASSIGN_OR_RETURN(
        page_table_k,
        TensorDescriptorFor(custom_call->operand(input_index++)->shape()));
    ABSL_ASSIGN_OR_RETURN(
        page_table_v,
        TensorDescriptorFor(custom_call->operand(input_index++)->shape()));
  }

  auto computations = custom_call->called_computations();
  const HloComputation* score_mod_fwd_comp = nullptr;
  std::unique_ptr<stream_executor::gpu::ScoreModFunc> score_mod;
  TF_RET_CHECK(computations.size() <= 1);
  if (computations.size() == 1) {
    score_mod_fwd_comp = computations[0];
    score_mod = std::make_unique<stream_executor::gpu::ScoreModFunc>(
        score_mod_fwd_comp, nullptr);
    input_index += score_mod_fwd_comp->num_parameters() - 1;
  }
  TF_RET_CHECK(input_index == custom_call->operand_count());
  ABSL_ASSIGN_OR_RETURN(
      se::gpu::CudnnGraph graph,
      se::gpu::GetCudnnFlashAttentionOperationGraph(
          gpu_device_info, q, k, v, output, bias, activation, page_table_k,
          page_table_v, static_cast<float>(config.fmha_scale()),
          dropout_rate > 0.0, dropout_rate, dnn_mask_type,
          sliding_window_length, max_seg_per_batch, std::move(score_mod)));
  return graph;
}

absl::StatusOr<se::gpu::CudnnGraph> BuildGraphForCustomCallToForwardFMHAF8(
    const se::DeviceDescription& gpu_device_info,
    HloCustomCallInstruction* custom_call) {
  ABSL_ASSIGN_OR_RETURN(const auto gpu_config,
                   custom_call->backend_config<xla::gpu::GpuBackendConfig>());
  const xla::gpu::CudnnfMHABackendConfig& config =
      gpu_config.cudnn_fmha_backend_config();
  ABSL_ASSIGN_OR_RETURN(Shape intermediate_tensor_shape,
                   Shape::FromProto(config.intermediate_tensor_shape()));

  ABSL_ASSIGN_OR_RETURN(CudnnfMHAMaskKind cudnn_mask_type,
                   AsCudnnFmhaMaskKind(config.mask_type()));
  ABSL_ASSIGN_OR_RETURN(se::dnn::FMHAMaskKind dnn_mask_type,
                   GetDNNFmhaMaskKindFromCudnnFmhaMaskKind(cudnn_mask_type));
  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor q,
      MatmulTensorDescriptorFor(custom_call->operand(0)->shape(),
                                config.bmm1_dot_dimension_numbers(), LHS));
  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor k,
      MatmulTensorDescriptorFor(custom_call->operand(1)->shape(),
                                config.bmm1_dot_dimension_numbers(), RHS));
  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor v,
      MatmulTensorDescriptorFor(custom_call->operand(2)->shape(),
                                config.bmm2_dot_dimension_numbers(), RHS));
  ABSL_ASSIGN_OR_RETURN(
      TensorDescriptor output,
      TensorDescriptorFor(ShapeUtil::GetSubshape(custom_call->shape(), {0})));

  std::optional<se::dnn::TensorDescriptor> activation;
  bool has_activation =
      xla::ShapeUtil::TupleElementCount(custom_call->shape()) == 5;
  if (has_activation) {
    ABSL_ASSIGN_OR_RETURN(activation, TensorDescriptorFor(ShapeUtil::GetSubshape(
                                     custom_call->shape(), {3})));
  }
  ABSL_ASSIGN_OR_RETURN(se::gpu::CudnnGraph graph,
                   se::gpu::GetCudnnFlashAttentionF8OperationGraph(
                       gpu_device_info, q, k, v, output, activation,
                       static_cast<float>(config.fmha_scale()), dnn_mask_type));
  return graph;
}

absl::StatusOr<se::gpu::CudnnGraph> BuildGraphForCustomCallToBackwardFMHA(
    const se::DeviceDescription& gpu_device_info,
    HloCustomCallInstruction* custom_call) {
  ABSL_ASSIGN_OR_RETURN(auto gpu_config,
                   custom_call->backend_config<xla::gpu::GpuBackendConfig>());
  xla::gpu::CudnnfMHABackendConfig& config =
      *gpu_config.mutable_cudnn_fmha_backend_config();

  ABSL_ASSIGN_OR_RETURN(const CudnnfMHAKind kind, GetCudnnfMHAKind(custom_call));

  const bool has_bias = kind == CudnnfMHAKind::kBackwardScaleBiasSoftmax ||
                        kind == CudnnfMHAKind::kBackwardScaleBiasSoftmaxDropout;
  const int max_seg_per_batch = config.max_seg_per_batch();
  const bool has_seqlen =
      config.mask_type() == xla::gpu::CudnnfMHABackendConfig::PADDING ||
      config.mask_type() == xla::gpu::CudnnfMHABackendConfig::PADDING_CAUSAL ||
      max_seg_per_batch > 1;
  const bool has_offsets = max_seg_per_batch > 1;

  // Required operands: q, k, v, p (softmax_aux), d_output, fwd_output.
  int64_t expected_operand_count = 6;
  if (has_bias) {
    ++expected_operand_count;
  }
  if (has_seqlen) {
    expected_operand_count += 2;
  }
  if (has_offsets) {
    expected_operand_count += 2;
  }

  auto computations = custom_call->called_computations();
  if (computations.size() > 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Expected at most 1 called computation for ",
        custom_call->custom_call_target(), ", got ", computations.size()));
  }
  if (custom_call->operand_count() < expected_operand_count) {
    return absl::InvalidArgumentError(
        absl::StrCat("Expected ", computations.empty() ? "" : "at least ",
                     expected_operand_count, " operands for ",
                     custom_call->custom_call_target(), ", got ",
                     custom_call->operand_count()));
  }

  const HloComputation* score_mod_fwd_comp = nullptr;
  const HloComputation* score_mod_bwd_comp = nullptr;
  std::unique_ptr<stream_executor::gpu::ScoreModFunc> score_mod;
  if (computations.size() == 1) {
    score_mod_bwd_comp = computations[0];
    HloInstruction* softmax_aux = custom_call->mutable_operand(3);
    HloInstruction* fwd_custom_call;
    if (!Match(softmax_aux,
               m::GetTupleElement(m::CustomCall(&fwd_custom_call), 1))) {
      return absl::InternalError("Can't find fmha fwd custom call.");
    }
    if (fwd_custom_call->called_computations().empty()) {
      return absl::InvalidArgumentError(
          "Expected forward fMHA custom call to have a score_mod computation.");
    }
    score_mod_fwd_comp = fwd_custom_call->called_computations()[0];
    if (score_mod_fwd_comp->num_parameters() < 1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Expected score_mod forward computation to have at least 1 "
          "parameter, got ",
          score_mod_fwd_comp->num_parameters()));
    }
    if (score_mod_bwd_comp->num_parameters() < 1 ||
        score_mod_bwd_comp->num_parameters() >
            score_mod_fwd_comp->num_parameters() + 1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Expected score_mod backward computation to have between 1 and ",
          score_mod_fwd_comp->num_parameters() + 1, " parameters, got ",
          score_mod_bwd_comp->num_parameters()));
    }
    score_mod = std::make_unique<stream_executor::gpu::ScoreModFunc>(
        score_mod_fwd_comp, score_mod_bwd_comp);
    expected_operand_count += score_mod_fwd_comp->num_parameters() - 1;
  }
  if (custom_call->operand_count() != expected_operand_count) {
    return absl::InvalidArgumentError(
        absl::StrCat("Expected ", expected_operand_count, " operands for ",
                     custom_call->custom_call_target(), ", got ",
                     custom_call->operand_count()));
  }

  if (!custom_call->shape().IsTuple()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Expected tuple output shape for ", custom_call->custom_call_target(),
        ", got ", custom_call->shape().ToString()));
  }
  const int64_t output_tuple_size =
      static_cast<int64_t>(custom_call->shape().tuple_shapes().size());
  if (output_tuple_size != 4 && !(has_bias && output_tuple_size == 5)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Expected ", has_bias ? "4 or 5" : "4", " output tuple elements for ",
        custom_call->custom_call_target(), ", got ", output_tuple_size));
  }

  int input_index = 0;
  const Shape& q_shape = custom_call->operand(input_index++)->shape();
  const Shape& k_shape = custom_call->operand(input_index++)->shape();
  const Shape& v_shape = custom_call->operand(input_index++)->shape();
  ABSL_ASSIGN_OR_RETURN(const Shape p_shape,
                   Shape::FromProto(config.intermediate_tensor_shape()));
  ++input_index;
  const Shape& d_output_shape = custom_call->operand(input_index++)->shape();

  std::optional<Shape> bias_shape;
  if (has_bias) {
    bias_shape = custom_call->operand(input_index++)->shape();
  }

  int output_index = 0;
  const Shape& dq_shape =
      ShapeUtil::GetSubshape(custom_call->shape(), {output_index++});
  const Shape& dk_shape =
      ShapeUtil::GetSubshape(custom_call->shape(), {output_index++});
  const Shape& dv_shape =
      ShapeUtil::GetSubshape(custom_call->shape(), {output_index++});
  const bool has_dbias = output_tuple_size == 5;
  std::optional<Shape> dbias_shape;
  if (has_dbias) {
    dbias_shape =
        ShapeUtil::GetSubshape(custom_call->shape(), {output_index++});
  }
  // The last one is the workspace.
  TF_RET_CHECK(output_index == output_tuple_size - 1);

  const bool force_deterministic =
      RequireDeterminism(custom_call->GetModule()->config());
  config.set_force_deterministic(force_deterministic);
  ABSL_RETURN_IF_ERROR(custom_call->set_backend_config(gpu_config));

  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor q,
      MatmulTensorDescriptorFor(
          q_shape, config.bmm1_grad_gemm1_dot_dimension_numbers(), RHS));
  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor k,
      MatmulTensorDescriptorFor(
          k_shape, config.bmm1_grad_gemm2_dot_dimension_numbers(), RHS));
  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor p,
      MatmulTensorDescriptorFor(
          p_shape, config.bmm2_grad_gemm1_dot_dimension_numbers(), LHS));
  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor v,
      MatmulTensorDescriptorFor(
          v_shape, config.bmm2_grad_gemm2_dot_dimension_numbers(), RHS));
  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor d_output,
      MatmulTensorDescriptorFor(
          d_output_shape, config.bmm2_grad_gemm1_dot_dimension_numbers(), RHS));

  ABSL_ASSIGN_OR_RETURN(TensorDescriptor dq, TensorDescriptorFor(dq_shape));
  ABSL_ASSIGN_OR_RETURN(TensorDescriptor dk, TensorDescriptorFor(dk_shape));
  ABSL_ASSIGN_OR_RETURN(TensorDescriptor dv, TensorDescriptorFor(dv_shape));

  std::optional<se::dnn::TensorDescriptor> bias;
  std::optional<se::dnn::TensorDescriptor> dbias;
  if (bias_shape.has_value()) {
    ABSL_ASSIGN_OR_RETURN(bias, TensorDescriptorFor(*bias_shape));
  }

  if (dbias_shape.has_value()) {
    ABSL_ASSIGN_OR_RETURN(dbias, TensorDescriptorFor(*dbias_shape));
  }

  const double dropout_rate = config.dropout_rate();

  ABSL_ASSIGN_OR_RETURN(CudnnfMHAMaskKind cudnn_mask_type,
                   AsCudnnFmhaMaskKind(config.mask_type()));
  ABSL_ASSIGN_OR_RETURN(se::dnn::FMHAMaskKind dnn_mask_type,
                   GetDNNFmhaMaskKindFromCudnnFmhaMaskKind(cudnn_mask_type));

  const int sliding_window_length = config.sliding_window_length();

  ABSL_ASSIGN_OR_RETURN(
      se::gpu::CudnnGraph graph,
      se::gpu::GetCudnnFlashAttentionBackwardOperationGraph(
          gpu_device_info, q, k, p, v, d_output, dq, dk, dv, bias, dbias,
          dropout_rate, config.seed(), config.fmha_scale(), dropout_rate > 0.0,
          bias.has_value(), dnn_mask_type, force_deterministic,
          sliding_window_length, max_seg_per_batch, std::move(score_mod)));
  return graph;
}

absl::StatusOr<se::gpu::CudnnGraph> BuildGraphForCustomCallToBackwardFMHAF8(
    const se::DeviceDescription& gpu_device_info,
    HloCustomCallInstruction* custom_call) {
  ABSL_ASSIGN_OR_RETURN(auto gpu_config,
                   custom_call->backend_config<xla::gpu::GpuBackendConfig>());
  xla::gpu::CudnnfMHABackendConfig& config =
      *gpu_config.mutable_cudnn_fmha_backend_config();

  Shape q_shape = custom_call->operand(0)->shape();
  Shape k_shape = custom_call->operand(1)->shape();
  Shape v_shape = custom_call->operand(2)->shape();

  Shape fwd_output_shape = custom_call->operand(3)->shape();
  Shape d_output_shape = custom_call->operand(4)->shape();

  ABSL_ASSIGN_OR_RETURN(Shape p_shape,
                   Shape::FromProto(config.intermediate_tensor_shape()));

  Shape dq_shape = ShapeUtil::GetSubshape(custom_call->shape(), {0});
  Shape dk_shape = ShapeUtil::GetSubshape(custom_call->shape(), {1});
  Shape dv_shape = ShapeUtil::GetSubshape(custom_call->shape(), {2});

  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor q,
      MatmulTensorDescriptorFor(
          q_shape, config.bmm1_grad_gemm1_dot_dimension_numbers(), RHS));
  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor k,
      MatmulTensorDescriptorFor(
          k_shape, config.bmm1_grad_gemm2_dot_dimension_numbers(), RHS));
  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor p,
      MatmulTensorDescriptorFor(
          p_shape, config.bmm2_grad_gemm1_dot_dimension_numbers(), LHS));
  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor v,
      MatmulTensorDescriptorFor(
          v_shape, config.bmm2_grad_gemm2_dot_dimension_numbers(), RHS));
  ABSL_ASSIGN_OR_RETURN(
      MatmulTensorDescriptor d_output,
      MatmulTensorDescriptorFor(
          d_output_shape, config.bmm2_grad_gemm1_dot_dimension_numbers(), RHS));

  ABSL_ASSIGN_OR_RETURN(TensorDescriptor dq, TensorDescriptorFor(dq_shape));
  ABSL_ASSIGN_OR_RETURN(TensorDescriptor dk, TensorDescriptorFor(dk_shape));
  ABSL_ASSIGN_OR_RETURN(TensorDescriptor dv, TensorDescriptorFor(dv_shape));
  // 3 gradients, 4 amaxs and one workspace
  TF_RET_CHECK(8 == custom_call->shape().tuple_shapes().size());

  ABSL_RETURN_IF_ERROR(custom_call->set_backend_config(gpu_config));

  ABSL_ASSIGN_OR_RETURN(CudnnfMHAMaskKind cudnn_mask_type,
                   AsCudnnFmhaMaskKind(config.mask_type()));
  ABSL_ASSIGN_OR_RETURN(se::dnn::FMHAMaskKind dnn_mask_type,
                   GetDNNFmhaMaskKindFromCudnnFmhaMaskKind(cudnn_mask_type));
  ABSL_ASSIGN_OR_RETURN(se::gpu::CudnnGraph graph,
                   se::gpu::GetCudnnFlashAttentionBackwardF8OperationGraph(
                       gpu_device_info, q, k, p, v, d_output, dq, dk, dv,
                       config.fmha_scale(), dnn_mask_type));
  return graph;
}

absl::StatusOr<se::gpu::CudnnGraph> BuildGraphForCustomCallToBlockScaledDot(
    const se::DeviceDescription& gpu_device_info,
    HloCustomCallInstruction* custom_call) {
  const bool has_global_scale = custom_call->operand_count() == 5;
  TF_RET_CHECK(custom_call->operand_count() == 4 || has_global_scale);
  TF_RET_CHECK(custom_call->shape().tuple_shapes().size() == 2);

  ABSL_ASSIGN_OR_RETURN(TensorDescriptor lhs_data,
                   TensorDescriptorFor(custom_call->operand(0)->shape()));
  ABSL_ASSIGN_OR_RETURN(TensorDescriptor rhs_data,
                   TensorDescriptorFor(custom_call->operand(1)->shape()));
  ABSL_ASSIGN_OR_RETURN(TensorDescriptor lhs_scale,
                   TensorDescriptorFor(custom_call->operand(2)->shape()));
  ABSL_ASSIGN_OR_RETURN(TensorDescriptor rhs_scale,
                   TensorDescriptorFor(custom_call->operand(3)->shape()));

  DataType result_type;
  switch (custom_call->shape().tuple_shapes(0).element_type()) {
    case PrimitiveType::F32:
      result_type = DataType::kFloat;
      break;
    case PrimitiveType::F16:
      result_type = DataType::kHalf;
      break;
    case PrimitiveType::BF16:
      result_type = DataType::kBF16;
      break;
    default:
      return absl::InternalError("Unsupported data type for block scaled dot");
  }

  // cuDNN currently supports MXFP8 (block size 32, E8M0FNU scales) and NVFP4
  // (block size 16, E4M3FN scales).
  TF_RET_CHECK(lhs_scale.type() == rhs_scale.type());
  TF_RET_CHECK(lhs_scale.type() == DataType::kF8E8M0FNU ||
               lhs_scale.type() == DataType::kF8E4M3FN);
  const int block_size = lhs_scale.type() == DataType::kF8E8M0FNU
                             ? BlockScalingRewriter::kBlockSizeMXFP8
                             : BlockScalingRewriter::kBlockSizeNVFP4;

  ABSL_ASSIGN_OR_RETURN(se::gpu::CudnnGraph graph,
                   se::gpu::GetCudnnBlockScaledDotOperationGraph(
                       gpu_device_info, lhs_data, lhs_scale, rhs_data,
                       rhs_scale, result_type, block_size, has_global_scale));
  return graph;
}

absl::StatusOr<se::gpu::CudnnGraph> BuildOperationGraphForCustomCall(
    const se::DeviceDescription& gpu_device_info,
    HloCustomCallInstruction* custom_call) {
  if (IsFwdCustomCallTofMHA(*custom_call)) {
    return BuildGraphForCustomCallToForwardFMHA(gpu_device_info, custom_call);
  }
  if (IsFwdCustomCallTofMHAF8(*custom_call)) {
    return BuildGraphForCustomCallToForwardFMHAF8(gpu_device_info, custom_call);
  }
  if (IsBwdCustomCallTofMHA(*custom_call)) {
    return BuildGraphForCustomCallToBackwardFMHA(gpu_device_info, custom_call);
  }
  if (IsBwdCustomCallTofMHAF8(*custom_call)) {
    return BuildGraphForCustomCallToBackwardFMHAF8(gpu_device_info,
                                                   custom_call);
  }
  TF_RET_CHECK(IsCustomCallToBlockScaledDot(*custom_call));
  return BuildGraphForCustomCallToBlockScaledDot(gpu_device_info, custom_call);
}

absl::StatusOr<se::gpu::CudnnGraph> HloCustomCallToCuDnnGraph(
    se::dnn::DnnSupport* dnn_support,
    const se::DeviceDescription& gpu_device_info,
    HloCustomCallInstruction* custom_call) {
  ABSL_ASSIGN_OR_RETURN(
      se::gpu::CudnnGraph graph,
      BuildOperationGraphForCustomCall(gpu_device_info, custom_call));
  const bool require_determinism =
      IsBwdCustomCallTofMHA(*custom_call) &&
      RequireDeterminism(custom_call->GetModule()->config());
  ABSL_RETURN_IF_ERROR(
      graph.Prepare(dnn_support, gpu_device_info,
                    se::EngineOptions{require_determinism,
                                      /*allow_tf32=*/true,
                                      /*require_command_buffer=*/false}));
  ABSL_RETURN_IF_ERROR(
      graph.Build(dnn_support, gpu_device_info, /*plan_id=*/std::nullopt));
  return graph;
}

class CuDnnCustomCallVisitor : public DfsHloRewriteVisitor {
 public:
  explicit CuDnnCustomCallVisitor(se::StreamExecutor* stream_exec,
                                  const se::DeviceDescription& gpu_device_info,
                                  BinaryMap& compilation_results)
      : stream_exec_(stream_exec),
        gpu_device_info_(gpu_device_info),
        compilation_results_(compilation_results) {}

  void AddWorkspace(HloInstruction& hlo, int64_t workspace_size) {
    if (workspace_size == 0) {
      return;
    }
    VLOG(4) << "Applying workspace size " << workspace_size << " to "
            << hlo.ToString();
    Shape* shape = hlo.mutable_shape();
    shape->mutable_tuple_shapes()->back().set_dimensions(0, workspace_size);
  }

  absl::Status HandleCustomCall(HloInstruction* hlo) override {
    if (!IsCustomCallTofMHA(*hlo) && !IsCustomCallTofMHAF8(*hlo) &&
        !IsCustomCallToBlockScaledDot(*hlo)) {
      return absl::OkStatus();
    }

    ABSL_ASSIGN_OR_RETURN(const std::string fingerprint_without_workspace,
                     FingerprintWithBackendConfig<GpuBackendConfig>(*hlo));
    auto workspace_size_it =
        workspace_sizes_.find(fingerprint_without_workspace);
    if (workspace_size_it == workspace_sizes_.cend()) {
      ABSL_ASSIGN_OR_RETURN(
          se::dnn::DnnSupport * dnn_support,
          ResolveCudnnSupport(hlo->GetModule()->config().debug_options(),
                              stream_exec_, gpu_device_info_.dnn_version()),
          _ << "failed to resolve cuDNN support for custom call: "
            << hlo->custom_call_target());
      ABSL_ASSIGN_OR_RETURN(
          se::gpu::CudnnGraph graph,
          HloCustomCallToCuDnnGraph(dnn_support, gpu_device_info_,
                                    DynCast<HloCustomCallInstruction>(hlo)));

      const int64_t workspace_size = graph.Graph().get_workspace_size();
      workspace_sizes_.insert(workspace_size_it,
                              {fingerprint_without_workspace, workspace_size});
      AddWorkspace(*hlo, workspace_size);

      std::vector<uint8_t> serialized_graph;
      RETURN_IF_CUDNN_FRONTEND_ERROR(graph.Graph().serialize(serialized_graph));
      // Compute a new fingerprint with a potential workspace for the
      // compilation results to match a fingerprint computed by the emitter.
      ABSL_ASSIGN_OR_RETURN(const std::string fingerprint_with_workspace,
                       FingerprintWithBackendConfig<GpuBackendConfig>(*hlo));
      compilation_results_[fingerprint_with_workspace] =
          std::string(reinterpret_cast<char*>(serialized_graph.data()),
                      serialized_graph.size());
    } else {
      VLOG(4) << "Cache hit.";
      AddWorkspace(*hlo, workspace_size_it->second);
    }

    MarkAsChanged();
    return absl::OkStatus();
  }

 private:
  se::StreamExecutor* stream_exec_;
  const se::DeviceDescription& gpu_device_info_;
  BinaryMap& compilation_results_;
  absl::flat_hash_map<std::string, int64_t> workspace_sizes_;
};

}  // namespace

absl::StatusOr<bool> CuDnnCustomCallCompiler::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_SCOPED_LOGGING_TIMER_LEVEL("cuDNN custom call compiler", 8);
  return CuDnnCustomCallVisitor(stream_exec_, gpu_device_info_,
                                compilation_results_)
      .RunOnModule(module, execution_threads);
}

}  // namespace gpu
}  // namespace xla
