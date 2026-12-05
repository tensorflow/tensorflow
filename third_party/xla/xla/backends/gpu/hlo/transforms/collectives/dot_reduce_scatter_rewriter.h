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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_COLLECTIVES_DOT_REDUCE_SCATTER_REWRITER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_COLLECTIVES_DOT_REDUCE_SCATTER_REWRITER_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla::gpu {

// Replaces a batched dot followed by a sum reduce-scatter with an all-to-all
// and an all-gather of the dot operands followed by a local dot that produces
// the output shard directly. This reassociates the local dot with the
// inter-partition sum, which can change floating-point rounding and overflow.
// The pass is explicitly opt-in. The target is the FSDP / ZeRO-3 backward pass
// on MoE expert weights with few tokens per expert per GPU.
//
// Supported patterns: a dot with exactly one batch dimension (larger than one)
// and one free dimension per operand, whose only user is a sum reduce-scatter.
// Both operands and results must have the same type: BF16, F16, F32, or F64.
// The reduce-scatter must use the full, ordered partition group (one replica
// group {0, ..., N-1} with global device IDs and replica_count == 1). Devices
// may span NVLink domains. Collectives with explicit combining, scheduling,
// stream, or communication-domain annotations are left unchanged. The rewrite
// applies only when the estimated communication savings pass the profitability
// thresholds.
class DotReduceScatterRewriter : public HloModulePass {
 public:
  absl::string_view name() const override {
    return "dot-reduce-scatter-rewriter";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_COLLECTIVES_DOT_REDUCE_SCATTER_REWRITER_H_
