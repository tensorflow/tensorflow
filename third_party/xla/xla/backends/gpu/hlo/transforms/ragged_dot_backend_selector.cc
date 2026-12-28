/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/ragged_dot_backend_selector.h"

#include <functional>

#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/utils/ragged_dot_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/decision.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/gpu_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

// Whether cuDNN has an execution plan for `ragged_dot`, the half of cuDNN
// eligibility that SelectRaggedDotBackends cannot answer on its own.
Decision CanCuDnnLower(const HloInstruction& ragged_dot,
                       const std::function<Decision(const HloInstruction*)>&
                           is_supported_by_cudnn_fusion) {
  if (is_supported_by_cudnn_fusion == nullptr) {
    return Decision::Forbid("no cuDNN ragged-dot support callback");
  }
  return is_supported_by_cudnn_fusion(&ragged_dot);
}

}  // namespace

absl::InlinedVector<RaggedDotBackend, 3> SelectRaggedDotBackends(
    const HloInstruction& ragged_dot,
    const se::GpuComputeCapability& gpu_compute_capability,
    se::dnn::VersionInfo cudnn_version, se::SemanticVersion toolkit_version,
    const DebugOptions& debug_options) {
  absl::InlinedVector<RaggedDotBackend, 3> backends;
  if (debug_options.xla_gpu_experimental_use_ragged_dot_fusion() &&
      !debug_options.xla_gpu_experimental_disable_binary_libraries() &&
      IsCudnnSupportedRaggedDot(gpu_compute_capability, cudnn_version,
                                toolkit_version, ragged_dot)) {
    backends.push_back(RAGGED_DOT_BACKEND_CUDNN);
  }
  if (debug_options.xla_gpu_experimental_use_ragged_dot_grouped_gemm() &&
      // NOLINTNEXTLINE(clang-diagnostic-deprecated-declarations)
      debug_options.xla_gpu_enable_cublaslt() &&
      IsGpublasLtSupportedGroupedMatMul(gpu_compute_capability, ragged_dot)) {
    backends.push_back(RAGGED_DOT_BACKEND_GPUBLASLT);
  }
  if (debug_options.xla_gpu_experimental_triton_ragged_dot() &&
      IsTritonSupportedRaggedDot(gpu_compute_capability, ragged_dot)) {
    backends.push_back(RAGGED_DOT_BACKEND_TRITON);
  }
  return backends;
}

absl::StatusOr<bool> RaggedDotBackendSelector::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  const DebugOptions& debug_options = module->config().debug_options();
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() != HloOpcode::kRaggedDot) {
        continue;
      }
      absl::InlinedVector<RaggedDotBackend, 3> backends =
          SelectRaggedDotBackends(*instruction, gpu_compute_capability_,
                                  cudnn_version_, toolkit_version_,
                                  debug_options);
      if (!backends.empty() && backends.front() == RAGGED_DOT_BACKEND_CUDNN) {
        Decision decision =
            CanCuDnnLower(*instruction, is_supported_by_cudnn_fusion_);
        if (decision.IsForbidden()) {
          VLOG(3) << "Not using cuDNN fusion for " << instruction->name()
                  << ": " << decision.Explain();
          backends.erase(backends.begin());
        }
      }
      RaggedDotBackend backend =
          backends.empty() ? RAGGED_DOT_BACKEND_EXPAND : backends.front();
      if (GetRaggedDotBackend(*instruction) == backend) {
        continue;
      }
      ABSL_RETURN_IF_ERROR(SetRaggedDotBackend(instruction, backend));
      changed = true;
    }
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
