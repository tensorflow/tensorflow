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

#ifndef XLA_BACKENDS_CPU_TRANSFORMS_PARALLEL_TASK_ASSIGNMENT_H_
#define XLA_BACKENDS_CPU_TRANSFORMS_PARALLEL_TASK_ASSIGNMENT_H_

#include <cstdint>
#include <memory>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/codegen/target_machine_features.h"
#include "xla/backends/cpu/hlo/analysis/cost_model/parallel_cost_model.h"  // IWYU pragma: export
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/service/hlo_cost_analysis.h"

namespace xla::cpu {

// Computes target intra op parallel task counts for eligible HLO instructions
// in a post layout assignment `HloModule`.
class ParallelTaskAssignment {
 public:
  // `max_parallelism`: maximum parallel task count per instruction.
  // `shape_size`: target shape byte size function used by the cost model.
  // `module`: the containing post layout assignment HloModule.
  ParallelTaskAssignment(int64_t max_parallelism,
                         const HloCostAnalysis::ShapeSizeFunction& shape_size,
                         HloModule* module,
                         const TargetMachineFeatures* target_machine_features);
  ~ParallelTaskAssignment() = default;

  // Computes and returns the target parallel task count for `instruction`.
  int64_t GetTargetParallelTaskCount(HloInstruction* instruction);

 private:
  int64_t max_parallelism_;
  std::unique_ptr<ParallelCostModel> cost_model_;
  const TargetMachineFeatures& target_machine_features_;
};

// Assigns intra op parallel dimension partitions (`outer_dimension_partitions`
// in `BackendConfig`) to eligible post layout assignment HLO instructions in
// the entry computation and in computations reachable through `kWhile`,
// `kConditional`, and `kCall` control flow.
class ParallelTaskAssigner : public HloModulePass {
 public:
  // `max_parallelism`: maximum parallel task count per instruction.
  // `shape_size`: target shape byte size function used by the cost model.
  ParallelTaskAssigner(int64_t max_parallelism,
                       const HloCostAnalysis::ShapeSizeFunction& shape_size,
                       const TargetMachineFeatures* target_machine_features)
      : max_parallelism_(max_parallelism),
        shape_size_function_(shape_size),
        target_machine_features_(*target_machine_features) {}
  ~ParallelTaskAssigner() override = default;

  absl::string_view name() const override {
    return "cpu-parallel-task-assigner";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  using HloToParallelTasks =
      absl::flat_hash_map<const HloInstruction*, int64_t>;

  // Writes `outer_dimension_partitions` from `hlo_to_parallel_tasks` onto
  // reachable HLOs in `module`. Returns true if any instruction was modified.
  bool AssignParallelTasks(HloModule* module,
                           const HloToParallelTasks& hlo_to_parallel_tasks);
  bool AssignParallelTasksHelper(
      HloModule* module, HloComputation* computation,
      const HloToParallelTasks& hlo_to_parallel_tasks);

  // Populates `hlo_to_parallel_tasks` for parallelizable instructions in
  // `module`.
  void ComputeTargetParallelTasks(HloModule* module,
                                  HloToParallelTasks* hlo_to_parallel_tasks);

  int64_t max_parallelism_;
  HloCostAnalysis::ShapeSizeFunction shape_size_function_;
  const TargetMachineFeatures& target_machine_features_;
};

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_TRANSFORMS_PARALLEL_TASK_ASSIGNMENT_H_
