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

#include <string>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {
constexpr absl::string_view kCuDnnFusionKind = "__cudnn$fusion";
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
