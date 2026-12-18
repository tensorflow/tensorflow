/* Copyright 2017 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_CPU_TRANSFORMS_CPU_INSTRUCTION_FUSION_H_
#define XLA_BACKENDS_CPU_TRANSFORMS_CPU_INSTRUCTION_FUSION_H_

#include <cstdint>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/cpu/core/cpu_options.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/service/fusion_node_indexing_evaluation.h"

namespace xla {
namespace cpu {

class CpuInstructionFusion : public InstructionFusion {
 public:
  explicit CpuInstructionFusion(const AliasInfo* alias_info,
                                bool may_duplicate = true)
      : InstructionFusion(CpuInstructionFusion::IsExpensive, alias_info,
                          may_duplicate) {}
  ~CpuInstructionFusion() override = default;

  // Returns the threshold for a constant to be considered a large constant.
  static constexpr int64_t GetLargeConstantThresholdBytes() {
    constexpr int64_t kLargeConstantThresholdBytes = 10000;
    return kLargeConstantThresholdBytes;
  }

 protected:
  FusionDecision ShouldFuse(HloInstruction* consumer,
                            int64_t operand_index) override;
  HloInstructionSet ComputeGloballyUnfusible(
      absl::Span<HloInstruction* const> post_order,
      const HloReachabilityMap& reachability) override;
  HloInstruction::FusionKind ChooseKind(
      const HloInstruction* producer, const HloInstruction* consumer) override;

  absl::StatusOr<bool> RunImpl(HloModule* module,
                               const absl::flat_hash_set<absl::string_view>&
                                   execution_threads) override {
    fusion_node_evaluations_.clear();
    ABSL_ASSIGN_OR_RETURN(max_fusion_operands_,
                     options::MaxFusionOperands(module->config()));
    ComputeInstructionsToSkip(module, execution_threads);
    return InstructionFusion::RunImpl(module, execution_threads);
  }

 private:
  static bool IsExpensive(const HloInstruction& instruction);

  HloInstruction* FuseInstruction(HloInstruction* fusion_instruction,
                                  HloInstruction* producer) override;

  bool ShouldSkip(const HloInstruction* inst) const;
  void ComputeInstructionsToSkip(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads);

  // Keep track of the number of times each instruction inside a fusion node is
  // indexed with different index vectors.
  absl::flat_hash_map<const HloInstruction*, FusionNodeIndexingEvaluation>
      fusion_node_evaluations_;

  absl::flat_hash_set<const HloInstruction*> instructions_to_skip_;

  // Maximum number of distinct operands of a loop fusion, read from the
  // module's xla_backend_extra_options in RunImpl (<= 0 disables the check).
  int64_t max_fusion_operands_ = 96;
};

}  // namespace cpu
}  // namespace xla

#endif  // XLA_BACKENDS_CPU_TRANSFORMS_CPU_INSTRUCTION_FUSION_H_
