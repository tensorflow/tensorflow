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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_CONFIG_AWARE_CSE_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_CONFIG_AWARE_CSE_H_

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {
namespace gpu {

// Runs HloCSE on fusion computations and drops the `sequential_tile_sizes` of
// Triton fusions whose sequential dimensions CSE removed, e.g. by merging
// reduces that producer fusion duplicated into a scan fusion.
//
// TODO(b/538986250): This is a temporary workaround until the new generic
// config is available. Then this pass should be removed and HloCSE be used
// directly again.
class ConfigAwareCSE : public HloModulePass {
 public:
  explicit ConfigAwareCSE(
      SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool)
      : symbolic_expr_context_pool_(symbolic_expr_context_pool) {}

  absl::string_view name() const override { return "config-aware-cse"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_CONFIG_AWARE_CSE_H_
