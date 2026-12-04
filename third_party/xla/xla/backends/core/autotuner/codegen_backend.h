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

#ifndef XLA_BACKENDS_CORE_AUTOTUNER_CODEGEN_BACKEND_H_
#define XLA_BACKENDS_CORE_AUTOTUNER_CODEGEN_BACKEND_H_

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/core/autotuner/backend_config.pb.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/service/executable.h"

namespace xla {

using BackendConfig = autotuner::BackendConfig;

// Interface for a codegen backend which can compile HLO instructions with
// different configurations. This can be used to get the supported configs, and
// compile HLO instructions with different configs.
class CodegenBackend {
 public:
  virtual ~CodegenBackend() = default;

  virtual absl::string_view name() const = 0;

  virtual autotuner::Backend backend() const = 0;

  virtual std::string version() const = 0;

  // Returns all supported configs for the given HLO instruction.
  // May be called with null stream executor in deviceless mode.
  virtual absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
  GetSupportedConfigs(const HloInstruction& instr) = 0;

  // Returns estimates for passed configs, same order and count.
  // Configs without estimates have nullopt entries.
  // Errors out for unsupported instructions or wrong config types or if
  // estimation is unsupported.
  // May be called with null stream executor in deviceless mode.
  virtual absl::StatusOr<std::vector<std::optional<absl::Duration>>>
  EstimateConfigs(const HloInstruction& instr,
                  absl::Span<const BackendConfig* absl_nonnull const> configs) {
    return absl::UnimplementedError("Not implemented.");
  }

  // Returns a default config for the given HLO instruction.
  // Returns absl::UnimplementedError if no default config is available.
  virtual absl::StatusOr<std::unique_ptr<BackendConfig>> GetDefaultConfig(
      const HloInstruction& instr) {
    return absl::UnimplementedError("Not implemented.");
  }

  // Wraps the HLO instruction in a module, applies the given config, and
  // compiles it.
  virtual absl::StatusOr<std::unique_ptr<Executable>> Compile(
      const HloInstruction& instr, const BackendConfig& config) = 0;

  // Apply config to the given HLO instruction.
  // This can rarely lead to the instruction being replaced by new ones in the
  // parent computation. Please check the documentation of the specific backend
  // to understand if this is the case.
  virtual absl::Status ApplyConfig(HloInstruction& instr,
                                   const BackendConfig& config) = 0;

  // Returns true if the backend can produce numerically wrong results.
  virtual bool CanProduceWrongResults() const = 0;
};

}  // namespace xla

#endif  // XLA_BACKENDS_CORE_AUTOTUNER_CODEGEN_BACKEND_H_
