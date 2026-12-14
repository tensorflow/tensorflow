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

#ifndef XLA_BACKENDS_CORE_AUTOTUNER_CODEGEN_ORCHESTRATOR_H_
#define XLA_BACKENDS_CORE_AUTOTUNER_CODEGEN_ORCHESTRATOR_H_

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/autotune_cache.pb.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/executable.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla {

// Orchestrates the config retrieval and compilation across all the registered
// codegen backends.
class CodegenOrchestrator {
 public:
  struct Options {
    // Whether to allow or discard configs that ptxas warns will spill
    // registers.
    std::function<bool(const HloInstruction&, autotuner::Backend)>
        allow_reg_spills_fn =
            [](const HloInstruction&, autotuner::Backend) { return false; };
    // File containing a list of serialized configs to override supported
    // configs for all instructions.
    std::string candidate_configs_file = "";
  };

  // TODO(b/444398084): Unify Cache::Config and CodegenOrchestrator::Config
  struct Config {
    CodegenBackend* codegen_backend;
    std::unique_ptr<BackendConfig> backend_config;

    std::string ToString() const;
  };

  struct EstimatedConfig {
    Config config;
    std::optional<absl::Duration> estimated_runtime;
  };

  struct MaybeExecutableCandidate {
    Config config;
    absl::StatusOr<std::unique_ptr<Executable>> executable;
  };

  static absl::StatusOr<std::unique_ptr<CodegenOrchestrator>> Create(
      std::vector<std::unique_ptr<CodegenBackend>> codegen_backends,
      Options options);

  // Returns all supported configs across all registered backends.
  absl::StatusOr<std::vector<Config>> GetSupportedConfigs(
      const HloInstruction& instr) const;

  // Returns the supported configs of `backends` with their runtime estimates.
  // Registered backends that are not in `backends` are skipped.
  absl::StatusOr<std::vector<EstimatedConfig>> GetSupportedConfigsWithEstimates(
      const HloInstruction& instr,
      absl::Span<const autotuner::Backend> backends) const;

  // Returns the default config from the first backend that supports it.
  absl::StatusOr<Config> GetDefaultConfig(const HloInstruction& instr) const;

  // Compiles all configs in parallel (if thread pool is present) and returns
  // their executable status.
  tsl::Future<std::vector<MaybeExecutableCandidate>> CompileAll(
      const HloInstruction& instr, std::vector<Config> configs,
      tsl::thread::ThreadPool* thread_pool = nullptr) const;

  // Applies the configuration to the instruction using the appropriate backend.
  absl::Status ApplyConfig(HloInstruction& instr, const Config& config) const;

  // Compiles a single config.
  absl::StatusOr<std::unique_ptr<Executable>> Compile(
      const HloInstruction& instr, const Config& config) const;

  // TODO(b/444398084): Unify Cache::Config and CodegenOrchestrator::Config and
  // remove this api.
  const std::vector<std::unique_ptr<CodegenBackend>>& codegen_backends() const {
    return codegen_backends_;
  }

 private:
  CodegenOrchestrator(
      std::vector<std::unique_ptr<CodegenBackend>> codegen_backends,
      Options options, std::vector<autotuner::Config> candidate_configs = {})
      : codegen_backends_(std::move(codegen_backends)),
        options_(std::move(options)),
        candidate_configs_(std::move(candidate_configs)) {}

  absl::Status IsValidExecutable(
      const absl::StatusOr<std::unique_ptr<Executable>>& executable,
      const HloInstruction& instr, const Config& config) const;

  std::vector<std::unique_ptr<CodegenBackend>> codegen_backends_;
  Options options_;
  std::vector<autotuner::Config> candidate_configs_;
};

}  // namespace xla

#endif  // XLA_BACKENDS_CORE_AUTOTUNER_CODEGEN_ORCHESTRATOR_H_
