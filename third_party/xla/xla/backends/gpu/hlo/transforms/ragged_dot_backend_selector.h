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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_RAGGED_DOT_BACKEND_SELECTOR_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_RAGGED_DOT_BACKEND_SELECTOR_H_

#include <functional>
#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/service/decision.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/gpu_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

// Backends that can lower `ragged_dot`, most preferred first; empty means
// expand.  A leading cuDNN still needs the pass's probe to confirm it.
absl::InlinedVector<RaggedDotBackend, 3> SelectRaggedDotBackends(
    const HloInstruction& ragged_dot,
    const se::GpuComputeCapability& gpu_compute_capability,
    se::dnn::VersionInfo cudnn_version, se::SemanticVersion toolkit_version,
    const DebugOptions& debug_options);

// Records on every ragged-dot which backend owns it; see SetRaggedDotBackend.
// RaggedDotRewriter, GemmRewriter and RaggedDotFusionRewriter read that
// annotation rather than re-deriving the choice, so this pass must run before
// all three.
class RaggedDotBackendSelector : public HloModulePass {
 public:
  // `is_supported_by_cudnn_fusion` is consulted for every ragged-dot that cuDNN
  // claims on the version/dtype/mode gates; cuDNN keeps the ragged-dot only if
  // the callback is set and returns an allowed Decision, otherwise the next
  // backend takes over. The callback lets the caller probe cuDNN (which does
  // call into cuDNN) without this pass depending on cuDNN targets.
  explicit RaggedDotBackendSelector(
      se::GpuComputeCapability gpu_compute_capability,
      se::dnn::VersionInfo cudnn_version = se::dnn::VersionInfo(),
      se::SemanticVersion toolkit_version = {0, 0, 0},
      std::function<Decision(const HloInstruction*)>
          is_supported_by_cudnn_fusion = nullptr)
      : gpu_compute_capability_(gpu_compute_capability),
        cudnn_version_(cudnn_version),
        toolkit_version_(toolkit_version),
        is_supported_by_cudnn_fusion_(std::move(is_supported_by_cudnn_fusion)) {
  }

  absl::string_view name() const override {
    return "ragged-dot-backend-selector";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  se::GpuComputeCapability gpu_compute_capability_;
  se::dnn::VersionInfo cudnn_version_;
  se::SemanticVersion toolkit_version_;
  std::function<Decision(const HloInstruction*)> is_supported_by_cudnn_fusion_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_RAGGED_DOT_BACKEND_SELECTOR_H_
