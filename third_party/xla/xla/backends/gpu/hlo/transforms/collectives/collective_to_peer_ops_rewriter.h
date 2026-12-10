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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_COLLECTIVES_COLLECTIVE_TO_PEER_OPS_REWRITER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_COLLECTIVES_COLLECTIVE_TO_PEER_OPS_REWRITER_H_

#include "absl/base/attributes.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/service/gpu_topology.h"

namespace xla::gpu {

// Rewrites one one-shot all-gather into broadcast -> @all_to_all -> bitcast,
// in whatever computation it sits in.
// Example: f32[8,16] gather on dim 1, 2 GPUs:
//   broadcast -> f32[2,8,16]{2,0,1} -> @all_to_all -> bitcast -> f32[8,32]
absl::Status RewriteOneShotAllGather(HloAllGatherInstruction* ag,
                                     const xtile::AllToAllConfig& groups);

// Rewrites one-shot all-gather Triton collective fusions into peer ops.
// - Replaces the all-gather with @all_to_all custom calls (see peer_ops.h).
// - Records symmetric memory mode in collective_peer_ops_config.
// - Leaves two-shot all-gathers unchanged.
class CollectiveToPeerOpsRewriter : public HloModulePass {
 public:
  explicit CollectiveToPeerOpsRewriter(
      const GpuTopology& gpu_topology ABSL_ATTRIBUTE_LIFETIME_BOUND)
      : gpu_topology_(gpu_topology) {}

  absl::string_view name() const override {
    return "collective-to-peer-ops-rewriter";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  const GpuTopology& gpu_topology_;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_COLLECTIVES_COLLECTIVE_TO_PEER_OPS_REWRITER_H_
