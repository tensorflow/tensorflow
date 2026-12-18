/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "Eigen/Core"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/ml_dtypes.h"

namespace xla {
namespace gpu {
namespace {
constexpr absl::string_view kCuDnnFusionKind = "__cudnn$fusion";

// Returns the smallest integer >= 0 that's not in the given set of numbers.
//
// For example, FindMissingDnum({1, 0, 3, 4}) returns 2.
//
// This is useful for handling DataLayout::kBatchDepthYX4, which repesents a
// layout [N, C/k, H, W, k] for some constant k, usually 4 or 32.
// ConvolutionDimensionNumbers doesn't explicitly say which dimension is `k`,
// but we can infer it by finding the first dnum that isn't otherwise mentioned
// in the dnums.
int64_t FindMissingDnum(absl::Span<const int64_t> vals) {
  for (int i = 0; i < vals.size(); i++) {
    if (!absl::c_linear_search(vals, i)) {
      return i;
    }
  }
  return vals.size();
}

absl::StatusOr<Layout> DataLayoutToXlaLayout(
    stream_executor::dnn::DataLayout data_layout, int64_t batch_dimension,
    int64_t feature_dimension, absl::Span<int64_t const> spatial_dimensions) {
  std::vector<int64_t> layout;
  switch (data_layout) {
    case stream_executor::dnn::DataLayout::kBatchDepthYX:  // NCHW
      layout.push_back(batch_dimension);
      layout.push_back(feature_dimension);
      layout.insert(layout.end(), spatial_dimensions.begin(),
                    spatial_dimensions.end());
      break;
    case stream_executor::dnn::DataLayout::kBatchDepthYX4:   // NCHW_VECT_C
    case stream_executor::dnn::DataLayout::kBatchDepthYX32:  // NCHW_VECT_C
      layout.push_back(batch_dimension);
      layout.push_back(feature_dimension);
      layout.insert(layout.end(), spatial_dimensions.begin(),
                    spatial_dimensions.end());
      layout.push_back(FindMissingDnum(layout));
      break;
    case stream_executor::dnn::DataLayout::kBatchYXDepth:  // NHWC
      layout.push_back(batch_dimension);
      layout.insert(layout.end(), spatial_dimensions.begin(),
                    spatial_dimensions.end());
      layout.push_back(feature_dimension);
      break;
    default:
      return Internal("Invalid layout %s",
                      stream_executor::dnn::DataLayoutString(data_layout));
  }
  return LayoutUtil::MakeLayoutFromMajorToMinor(layout);
}
}  // namespace

absl::StatusOr<stream_executor::dnn::DnnSupport* absl_nullable>
ResolveCudnnSupport(const DebugOptions& debug_options,
                    stream_executor::StreamExecutor* absl_nullable stream_exec,
                    stream_executor::SemanticVersion dnn_version) {
  const DebugOptions::CudnnDevicelessCompilationMode mode =
      debug_options.xla_gpu_cudnn_deviceless_compilation_mode();
  const bool use_deviceless =
      mode == DebugOptions::CUDNN_DEVICELESS_COMPILATION_ALWAYS ||
      (mode == DebugOptions::CUDNN_DEVICELESS_COMPILATION_AUTO &&
       stream_exec == nullptr);
  if (use_deviceless) {
    // TODO(b/568668570): Guard with cuDNN version 9.23.
    if (dnn_version < stream_executor::SemanticVersion(9, 8, 0)) {
      return absl::FailedPreconditionError(
          "Deviceless cuDNN compilation requires cuDNN >= 9.8");
    }
    return nullptr;
  }
  if (stream_exec == nullptr) {
    return absl::InvalidArgumentError(
        "StreamExecutor is null and deviceless cuDNN compilation is not "
        "enabled");
  }
  stream_executor::dnn::DnnSupport* dnn_support = stream_exec->AsDnn();
  if (dnn_support == nullptr) {
    return absl::FailedPreconditionError("DnnSupport is null");
  }
  return dnn_support;
}

bool IsCudnnFusion(const HloInstruction& hlo) {
  if (hlo.opcode() != HloOpcode::kFusion) {
    return false;
  }

  if (hlo.fusion_kind() != HloInstruction::FusionKind::kCustom) {
    return false;
  }

  auto gpu_config = hlo.backend_config<GpuBackendConfig>();
  if (gpu_config.ok()) {
    return gpu_config->fusion_backend_config().kind() == kCuDnnFusionKind;
  }
  return false;
}

bool IsCustomCallToDnnConvolution(const HloInstruction& hlo) {
  if (hlo.opcode() != HloOpcode::kCustomCall) {
    return false;
  }
  const auto& target = hlo.custom_call_target();
  return target == kCudnnConvForwardCallTarget ||
         target == kCudnnConvForwardGraphCallTarget ||
         target == kCudnnConvBackwardInputCallTarget ||
         target == kCudnnConvBackwardFilterCallTarget ||
         target == kCudnnConvBiasActivationForwardCallTarget;
}

bool IsCudnnConvolutionReorder(const HloInstruction& hlo) {
  if (hlo.opcode() != HloOpcode::kCustomCall) {
    return false;
  }
  const auto& target = hlo.custom_call_target();
  return target == kCudnnConvReorderFilterCallTarget ||
         target == kCudnnConvReorderFilterAndBiasCallTarget;
}

bool IsCustomCallToDnnNorm(const HloInstruction& hlo) {
  if (hlo.opcode() != HloOpcode::kCustomCall) {
    return false;
  }
  const auto& target = hlo.custom_call_target();
  return target == kCudnnNormCallTarget;
}

bool IsFwdCustomCallTofMHAF8(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kCustomCall &&
         hlo.custom_call_target() == kCudnnfMHASoftmaxF8CallTarget;
}

bool IsBwdCustomCallTofMHAF8(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kCustomCall &&
         hlo.custom_call_target() == kCudnnfMHASoftmaxBackwardF8CallTarget;
}

bool IsFwdCustomCallTofMHA(const HloInstruction& hlo) {
  if (hlo.opcode() != HloOpcode::kCustomCall) {
    return false;
  }
  const auto& target = hlo.custom_call_target();
  return target == kCudnnfMHASoftmaxCallTarget ||
         target == kCudnnfMHASoftmaxDropoutCallTarget ||
         target == kCudnnfMHAScaleBiasSoftmaxCallTarget ||
         target == kCudnnfMHAScaleBiasSoftmaxDropoutCallTarget;
}

bool IsBwdCustomCallTofMHA(const HloInstruction& hlo) {
  if (hlo.opcode() != HloOpcode::kCustomCall) {
    return false;
  }
  const auto& target = hlo.custom_call_target();
  return target == kCudnnfMHASoftmaxBackwardCallTarget ||
         target == kCudnnfMHASoftmaxDropoutBackwardCallTarget ||
         target == kCudnnfMHAScaleBiasSoftmaxBackwardCallTarget ||
         target == kCudnnfMHAScaleBiasSoftmaxDropoutBackwardCallTarget;
}

bool MHACallHasDropout(const absl::string_view fmha_call_name) {
  return fmha_call_name == kCudnnfMHASoftmaxDropoutCallTarget ||
         fmha_call_name == kCudnnfMHASoftmaxDropoutBackwardCallTarget ||
         fmha_call_name == kCudnnfMHAScaleBiasSoftmaxDropoutCallTarget ||
         fmha_call_name == kCudnnfMHAScaleBiasSoftmaxDropoutBackwardCallTarget;
}

bool IsCustomCallTofMHA(const HloInstruction& hlo) {
  return (IsFwdCustomCallTofMHA(hlo) || IsBwdCustomCallTofMHA(hlo));
}

bool IsCustomCallTofMHAF8(const HloInstruction& hlo) {
  return IsFwdCustomCallTofMHAF8(hlo) || IsBwdCustomCallTofMHAF8(hlo);
}

bool IsCustomCallToBlockScaledDot(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kCustomCall &&
         hlo.custom_call_target() == kCudnnBlockScaledDotCallTarget;
}

absl::StatusOr<CudnnConvKind> GetCudnnConvKind(
    const HloCustomCallInstruction* instr) {
  absl::string_view target = instr->custom_call_target();
  if (target == kCudnnConvForwardCallTarget) {
    return CudnnConvKind::kForward;
  }
  if (target == kCudnnConvForwardGraphCallTarget) {
    return CudnnConvKind::kForwardGraph;
  }
  if (target == kCudnnConvBackwardInputCallTarget) {
    return CudnnConvKind::kBackwardInput;
  }
  if (target == kCudnnConvBackwardFilterCallTarget) {
    return CudnnConvKind::kBackwardFilter;
  }
  if (target == kCudnnConvBiasActivationForwardCallTarget) {
    return CudnnConvKind::kForwardActivation;
  }
  return Internal("Unexpected call target: %s", target);
}

std::string CudnnConvKindToString(CudnnConvKind kind) {
  switch (kind) {
    case CudnnConvKind::kForward:
      return "forward";
    case CudnnConvKind::kBackwardFilter:
      return "backward_filter";
    case CudnnConvKind::kBackwardInput:
      return "backward_input";
    case CudnnConvKind::kForwardActivation:
      return "forward with activation";
    case CudnnConvKind::kForwardGraph:
      return "forward with pointwise operations";
  }
}

stream_executor::dnn::ConvolutionKind CudnnConvKindToProto(CudnnConvKind kind) {
  switch (kind) {
    case CudnnConvKind::kBackwardFilter:
      return stream_executor::dnn::BACKWARD_FILTER;
    case CudnnConvKind::kBackwardInput:
      return stream_executor::dnn::BACKWARD_DATA;
    case CudnnConvKind::kForward:
      return stream_executor::dnn::FORWARD;
    case CudnnConvKind::kForwardActivation:
      return stream_executor::dnn::FORWARD_BIAS_ACTIVATION;
    case CudnnConvKind::kForwardGraph:
      return stream_executor::dnn::FORWARD_GRAPH;
      // No default case to ensure that all cases are handled at compile time.
  }
}

absl::StatusOr<CudnnConvKind> CudnnConvKindFromProto(
    stream_executor::dnn::ConvolutionKind kind) {
  switch (kind) {
    case stream_executor::dnn::BACKWARD_FILTER:
      return CudnnConvKind::kBackwardFilter;
    case stream_executor::dnn::BACKWARD_DATA:
      return CudnnConvKind::kBackwardInput;
    case stream_executor::dnn::FORWARD:
      return CudnnConvKind::kForward;
    case stream_executor::dnn::FORWARD_BIAS_ACTIVATION:
      return CudnnConvKind::kForwardActivation;
    case stream_executor::dnn::FORWARD_GRAPH:
      return CudnnConvKind::kForwardGraph;
    default:
      break;
  }
  return Internal("Unexpected convolution kind");
}

absl::StatusOr<std::tuple<Layout, Layout, Layout>>
StreamExecutorConvLayoutsToXlaLayouts(const ConvolutionDimensionNumbers& dnums,
                                      stream_executor::dnn::DataLayout input,
                                      stream_executor::dnn::FilterLayout filter,
                                      stream_executor::dnn::DataLayout output) {
  ABSL_ASSIGN_OR_RETURN(Layout input_layout,
                   DataLayoutToXlaLayout(input, dnums.input_batch_dimension(),
                                         dnums.input_feature_dimension(),
                                         dnums.input_spatial_dimensions()));
  ABSL_ASSIGN_OR_RETURN(Layout output_layout,
                   DataLayoutToXlaLayout(output, dnums.output_batch_dimension(),
                                         dnums.output_feature_dimension(),
                                         dnums.output_spatial_dimensions()));

  std::vector<int64_t> filter_layout;
  switch (filter) {
    case stream_executor::dnn::FilterLayout::kOutputInputYX:  // OIHW
      filter_layout.push_back(dnums.kernel_output_feature_dimension());
      filter_layout.push_back(dnums.kernel_input_feature_dimension());
      filter_layout.insert(filter_layout.end(),
                           dnums.kernel_spatial_dimensions().begin(),
                           dnums.kernel_spatial_dimensions().end());
      break;
    case stream_executor::dnn::FilterLayout::kOutputInputYX4:  // OIHW_VECT_C
      filter_layout.push_back(dnums.kernel_output_feature_dimension());
      filter_layout.push_back(dnums.kernel_input_feature_dimension());
      filter_layout.insert(filter_layout.end(),
                           dnums.kernel_spatial_dimensions().begin(),
                           dnums.kernel_spatial_dimensions().end());
      filter_layout.push_back(FindMissingDnum(filter_layout));
      break;
    case stream_executor::dnn::FilterLayout::kOutputYXInput:  // OHWI
      filter_layout.push_back(dnums.kernel_output_feature_dimension());
      filter_layout.insert(filter_layout.end(),
                           dnums.kernel_spatial_dimensions().begin(),
                           dnums.kernel_spatial_dimensions().end());
      filter_layout.push_back(dnums.kernel_input_feature_dimension());
      break;
    default:
      return Internal("Invalid filter layout %s for conv with dnums %s,",
                      stream_executor::dnn::FilterLayoutString(filter),
                      ConvolutionDimensionNumbersToString(dnums));
  }

  return std::make_tuple(input_layout,
                         LayoutUtil::MakeLayoutFromMajorToMinor(filter_layout),
                         output_layout);
}

absl::StatusOr<stream_executor::dnn::DataType> GetDNNDataTypeFromPrimitiveType(
    PrimitiveType type) {
  switch (type) {
    case F16:
      return stream_executor::dnn::ToDataType<Eigen::half>::value;
    case F32:
      return stream_executor::dnn::ToDataType<float>::value;
    case F64:
      return stream_executor::dnn::ToDataType<double>::value;
    case S8:
      return stream_executor::dnn::ToDataType<int8_t>::value;
    case S32:
      return stream_executor::dnn::ToDataType<int32_t>::value;
    case BF16:
      return stream_executor::dnn::ToDataType<Eigen::bfloat16>::value;
    case F8E4M3FN:
      return stream_executor::dnn::ToDataType<tsl::float8_e4m3fn>::value;
    case F8E5M2:
      return stream_executor::dnn::ToDataType<tsl::float8_e5m2>::value;
    case F4E2M1FN:
      return stream_executor::dnn::ToDataType<tsl::float4_e2m1fn>::value;
    case F8E8M0FNU:
      return stream_executor::dnn::ToDataType<tsl::float8_e8m0fnu>::value;
    default:
      break;
  }
  return Internal("Unsupported datatype");
}

absl::StatusOr<CudnnfMHAKind> GetCudnnfMHAKind(
    const HloCustomCallInstruction* instr) {
  absl::string_view target = instr->custom_call_target();
  if (target == kCudnnfMHASoftmaxDropoutCallTarget) {
    return CudnnfMHAKind::kSoftmaxDropout;
  }
  if (target == kCudnnfMHASoftmaxCallTarget) {
    return CudnnfMHAKind::kSoftmax;
  }
  if (target == kCudnnfMHAScaleBiasSoftmaxCallTarget) {
    return CudnnfMHAKind::kScaleBiasSoftmax;
  }
  if (target == kCudnnfMHAScaleBiasSoftmaxDropoutCallTarget) {
    return CudnnfMHAKind::kScaleBiasSoftmaxDropout;
  }
  if (target == kCudnnfMHASoftmaxF8CallTarget) {
    return CudnnfMHAKind::kSoftmaxF8;
  }
  // backward
  if (target == kCudnnfMHASoftmaxDropoutBackwardCallTarget) {
    return CudnnfMHAKind::kBackwardSoftmaxDropout;
  }
  if (target == kCudnnfMHASoftmaxBackwardF8CallTarget) {
    return CudnnfMHAKind::kBackwardSoftmaxF8;
  }
  if (target == kCudnnfMHASoftmaxBackwardCallTarget) {
    return CudnnfMHAKind::kBackwardSoftmax;
  }
  if (target == kCudnnfMHAScaleBiasSoftmaxBackwardCallTarget) {
    return CudnnfMHAKind::kBackwardScaleBiasSoftmax;
  }
  if (target == kCudnnfMHAScaleBiasSoftmaxDropoutBackwardCallTarget) {
    return CudnnfMHAKind::kBackwardScaleBiasSoftmaxDropout;
  }
  return Internal("Unexpected call target: %s", target);
}

std::string CudnnfMHAKindToString(CudnnfMHAKind kind) {
  switch (kind) {
    case CudnnfMHAKind::kSoftmaxF8:
      return "fmha_softmax_f8";
    case CudnnfMHAKind::kSoftmax:
      return "fmha_softmax";
    case CudnnfMHAKind::kSoftmaxDropout:
      return "fmha_softmax_with_dropout";
    case CudnnfMHAKind::kScaleBiasSoftmaxDropout:
      return "fmha_bias_softmax_with_dropout";
    case CudnnfMHAKind::kScaleBiasSoftmax:
      return "fmha_bias_softmax";
    // backward
    case CudnnfMHAKind::kBackwardSoftmaxF8:
      return "fmha_softmax_backward_f8";
    case CudnnfMHAKind::kBackwardSoftmax:
      return "fmha_softmax_backward";
    case CudnnfMHAKind::kBackwardSoftmaxDropout:
      return "fmha_softmax_with_dropout_backward";
    case CudnnfMHAKind::kBackwardScaleBiasSoftmaxDropout:
      return "fmha_bias_softmax_with_dropout_backward";
    case CudnnfMHAKind::kBackwardScaleBiasSoftmax:
      return "fmha_bias_softmax_backward";
  }
}

absl::StatusOr<std::string> GetFMHAInstructionPrefix(
    const std::string& custom_call_target) {
  if (custom_call_target == kCudnnfMHASoftmaxDropoutCallTarget) {
    return "fmha-bmm-softmax-dropout-bmm";
  }
  if (custom_call_target == kCudnnfMHASoftmaxCallTarget) {
    return "fmha-bmm-softmax-bmm";
  }
  if (custom_call_target == kCudnnfMHAScaleBiasSoftmaxCallTarget) {
    return "fmha-bmm-scale-bias-softmax-bmm";
  }
  if (custom_call_target == kCudnnfMHAScaleBiasSoftmaxDropoutCallTarget) {
    return "fmha-bmm-scale-bias-softmax-dropout-bmm";
  }

  // Backward calls
  if (custom_call_target == kCudnnfMHASoftmaxDropoutBackwardCallTarget) {
    return "fmha-bmm-softmax-dropout-bmm-backward";
  }
  if (custom_call_target == kCudnnfMHASoftmaxBackwardCallTarget) {
    return "fmha-bmm-softmax-bmm-backward";
  }
  if (custom_call_target == kCudnnfMHAScaleBiasSoftmaxBackwardCallTarget) {
    return "fmha-bmm-scale-bias-softmax-bmm-backward";
  }
  if (custom_call_target ==
      kCudnnfMHAScaleBiasSoftmaxDropoutBackwardCallTarget) {
    return "fmha-bmm-scale-bias-softmax-dropout-bmm-backward";
  }
  return Internal("Unexpected call target: %s", custom_call_target);
}

// Give fmha instruction a more useful name than "custom-call.42".
absl::Status SetFMHAInstructionName(HloModule* module, HloInstruction* fmha) {
  ABSL_ASSIGN_OR_RETURN(std::string fmha_prefix,
                   GetFMHAInstructionPrefix(fmha->custom_call_target()));
  module->SetAndUniquifyInstrName(fmha, fmha_prefix);
  return absl::OkStatus();
}

}  // namespace gpu
}  // namespace xla
