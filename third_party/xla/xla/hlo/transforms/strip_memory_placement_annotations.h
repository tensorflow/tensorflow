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
#ifndef XLA_HLO_TRANSFORMS_STRIP_MEMORY_PLACEMENT_ANNOTATIONS_H_
#define XLA_HLO_TRANSFORMS_STRIP_MEMORY_PLACEMENT_ANNOTATIONS_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

// Pass that strips memory placement annotations (`annotate_device_placement`,
// `MoveToHost`, `MoveToDevice`) from the HLO module.
//
// Each annotation must have a single operand with a compatible shape.
// - Under `ShardingMode::kPreShardingPropagation` (default), an unsharded
//   annotation forwards its operand, and a sharded annotation copies its
//   sharding onto an unsharded operand.
// - Under `ShardingMode::kPostShardingPropagation`, operands are never mutated
//   in place: an unsharded annotation or operand is treated as implicitly
//   replicated (except unsharded `kRng`, `kReverse`, and `kGetTupleElement`
//   operands, whose implicit shardings `SpmdPartitioner` derives separately).
// - When the annotation and operand have differing shardings (or an unsharded
//   non-implicitly-replicated operand under `kPostShardingPropagation`):
//   - For array shapes, inserts a `kCopy` carrying the annotation's sharding
//     (if present), metadata, and original value (without propagating
//     memory-placement frontend attributes).
//   - For tuple shapes, returns an `InvalidArgumentError`.
//   - For other non-array shapes (e.g., `token[]`, `opaque[]`), forwards the
//     operand directly.
class StripMemoryPlacementAnnotations : public HloModulePass {
 public:
  enum class ShardingMode {
    kPreShardingPropagation,
    kPostShardingPropagation,
  };

  explicit StripMemoryPlacementAnnotations(
      ShardingMode sharding_mode = ShardingMode::kPreShardingPropagation)
      : sharding_mode_(sharding_mode) {}

  absl::string_view name() const override {
    return "strip-memory-placement-annotations";
  }

  using HloModulePass::Run;
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  ShardingMode sharding_mode_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_STRIP_MEMORY_PLACEMENT_ANNOTATIONS_H_
