/* Copyright 2025 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_CORE_AUTOTUNER_CUBLASLT_H_
#define XLA_BACKENDS_GPU_CORE_AUTOTUNER_CUBLASLT_H_

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/core/autotuner/gpu_codegen_backend.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/compiler.h"
#include "xla/shape.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

// A codegen backend for cuBLASLt.
// This backend is used to autotune cuBLASLt algorithms.
//
// The CublasLt backend requires a fusion instruction with a cuBLASLt custom
// call.
// CuBLASLt custom calls are represented as:
// ```
//   %custom-call.1 = .. custom-call(...),
//   custom_call_target="__cublas$lt&matmul"
// ```
class CublasLtBackend : public GpuCodegenBackend {
 public:
  explicit CublasLtBackend(
      stream_executor::StreamExecutor* stream_executor,
      const DebugOptions* debug_options, Compiler* compiler,
      const Compiler::GpuTargetConfig* target_config,
      SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool)
      : GpuCodegenBackend(autotuner::Backend::CUBLASLT, debug_options, compiler,
                          target_config, stream_executor,
                          /*uses_last_output_for_scratch=*/true),
        symbolic_expr_context_pool_(symbolic_expr_context_pool) {}

  absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
  GetSupportedConfigs(const HloInstruction& instr) override;

  absl::StatusOr<std::vector<std::optional<absl::Duration>>> EstimateConfigs(
      const HloInstruction& instr,
      absl::Span<const BackendConfig* absl_nonnull const> configs) override;

  absl::StatusOr<std::unique_ptr<BackendConfig>> GetDefaultConfig(
      const HloInstruction& instr) override;

  absl::Status ApplyConfig(HloInstruction& instr,
                           const BackendConfig& config) override;

  std::string version() const override {
    return target_config().device_description.runtime_version().ToString();
  }

 private:
  bool IsSupported(const HloInstruction& instr) override;

  SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_CORE_AUTOTUNER_CUBLASLT_H_
