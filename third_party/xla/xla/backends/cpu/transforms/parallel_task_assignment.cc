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

#include "xla/backends/cpu/transforms/parallel_task_assignment.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/codegen/target_machine_features.h"
#include "xla/backends/cpu/codegen/tiled/tiled_fusion_support.h"
#include "xla/backends/cpu/codegen/work_dimensions_util.h"
#include "xla/backends/cpu/core/backend_config.pb.h"
#include "xla/backends/cpu/core/cpu_options.h"
#include "xla/backends/cpu/hlo/analysis/cost_model/parallel_cost_model.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/cpu/ir_emission_utils.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"
#include "xla/shape_partition.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/platform.h"

namespace xla::cpu {
namespace {

bool MayBeImplementedAsInPlaceDynamicUpdateSlice(const HloInstruction& instr) {
  absl::StatusOr<BackendConfig> backend_config =
      instr.backend_config<BackendConfig>();
  if (backend_config.ok() &&
      !backend_config->outer_dimension_partitions().empty()) {
    return false;
  }
  if (instr.opcode() == HloOpcode::kDynamicUpdateSlice) {
    return true;
  }
  return instr.opcode() == HloOpcode::kFusion &&
         IsCpuDynamicUpdateSliceFusion(*Cast<HloFusionInstruction>(&instr));
}

// Returns the parallel task count for a wrapped single-dot tiled GEMV or GEMM
// `kLoop` fusion (`FusionWrapper`), matching `DotOpEmitter`'s task heuristics:
//  - Inner GEMV: at least `kFmaPerTask` FMAs per task, capped at 8 tasks.
//  - Inner GEMM: 1 task per inner GEMM.
//  - Batched dots: parallelize across batch dimensions only when an inner
//    operand exceeds `kParallelBatchThreshold` elements.
// Returns `std::nullopt` for non-dot fusions and dots lowered via the naive
// loop emitter so they continue using the cost model.
std::optional<int64_t> GetTiledDotParallelTaskCount(
    const HloInstruction& instruction, int64_t max_parallelism) {
  static constexpr int64_t kParallelBatchThreshold = 32768;
  static constexpr int64_t kMaxGemvTasks = 8;
  static constexpr int64_t kFmaPerTask = [] {
    if constexpr (tsl::kIsDebugBuild) {
      return int64_t{1} << 12;  // 4096 FMA/task
    } else {
      return int64_t{1} << 17;  // 128K FMA/task (~512KB of f32)
    }
  }();

  if (!instruction.IsLoopFusion()) {
    return std::nullopt;
  }
  if (instruction.GetModule() != nullptr &&
      !options::EnableTiledEmitter(instruction.GetModule()->config())) {
    return std::nullopt;
  }

  const HloInstruction* dot = nullptr;
  for (const HloInstruction* instr : instruction.fused_instructions()) {
    if (instr->opcode() == HloOpcode::kParameter) {
      continue;
    }
    if (instr->opcode() != HloOpcode::kDot || dot != nullptr) {
      return std::nullopt;
    }
    dot = instr;
  }
  if (dot == nullptr || !IsSupportedTiledDot(*dot)) {
    return std::nullopt;
  }

  const Shape& lhs_shape = dot->operand(0)->shape();
  const Shape& rhs_shape = dot->operand(1)->shape();
  const DotDimensionNumbers& dnums = dot->dot_dimension_numbers();

  int64_t batch_size = 1;
  for (int64_t dim : dnums.lhs_batch_dimensions()) {
    batch_size *= lhs_shape.dimensions(dim);
  }
  int64_t k = lhs_shape.dimensions(dnums.lhs_contracting_dimensions(0));
  int64_t inner_lhs_elements = ShapeUtil::ElementsIn(lhs_shape) / batch_size;
  int64_t inner_rhs_elements = ShapeUtil::ElementsIn(rhs_shape) / batch_size;
  int64_t lhs_free_size = inner_lhs_elements / k;
  int64_t rhs_free_size = inner_rhs_elements / k;

  int64_t inner_tasks = 1;
  if (lhs_free_size == 1 || rhs_free_size == 1) {
    int64_t m = std::max(lhs_free_size, rhs_free_size);
    int64_t m_per_task = CeilOfRatio(kFmaPerTask, k);
    inner_tasks = std::min(CeilOfRatio(m, m_per_task), kMaxGemvTasks);
  }

  max_parallelism = std::max<int64_t>(1, max_parallelism);
  int64_t capped_inner = std::min(inner_tasks, max_parallelism);
  if (batch_size > 1 && (inner_lhs_elements > kParallelBatchThreshold ||
                         inner_rhs_elements > kParallelBatchThreshold)) {
    if (batch_size >= CeilOfRatio(max_parallelism, capped_inner)) {
      return max_parallelism;
    }
    return batch_size * capped_inner;
  }
  return capped_inner;
}

}  // namespace

ParallelTaskAssignment::ParallelTaskAssignment(
    int64_t max_parallelism,
    const HloCostAnalysis::ShapeSizeFunction& shape_size, HloModule* module,
    const TargetMachineFeatures* target_machine_features)
    : max_parallelism_(max_parallelism),
      cost_model_(CreateDefaultParallelCostModel(
          max_parallelism, shape_size, *module, *target_machine_features)),
      target_machine_features_(*target_machine_features) {
  VLOG(1) << "ParallelTaskAssignment max_parallelism: " << max_parallelism;
}

int64_t ParallelTaskAssignment::GetTargetParallelTaskCount(
    HloInstruction* instruction) {
  // Skip instructions with internal library threading (kDot, Eigen kConv, kFft,
  // kCustomCall), non thread safe state (kRng, infeed/outfeed), tuple outputs
  // outside multi output loop and scatter fusions, many operand narrow
  // concatenates, and fusions emitted by DynamicUpdateSliceKernelEmitter.
  const HloOpcode opcode = instruction->opcode();
  if (MayBeImplementedAsInPlaceDynamicUpdateSlice(*instruction) ||
      IsManyOperandNarrowConcatenate(*instruction) ||
      opcode == HloOpcode::kRng || opcode == HloOpcode::kConstant) {
    return 1;
  }

  // Skip custom fusions; evaluate eligible scatter fusions directly via their
  // update dimension and contention aware scatter cost model.
  if (opcode == HloOpcode::kFusion) {
    if (instruction->fusion_kind() == HloInstruction::FusionKind::kCustom) {
      return 1;
    }
    if (IsCpuScatterFusion(*instruction)) {
      return cost_model_->GetParallelTaskCount(instruction);
    }
  }

  if (instruction->shape().IsTuple() && !instruction->IsLoopFusion()) {
    return 1;
  }

  if (std::optional<int64_t> dot_tasks =
          GetTiledDotParallelTaskCount(*instruction, max_parallelism_)) {
    return *dot_tasks;
  }

  if (instruction->IsElementwise() || instruction->IsLoopFusion() ||
      opcode == HloOpcode::kBroadcast || opcode == HloOpcode::kConcatenate ||
      opcode == HloOpcode::kDynamicSlice ||
      opcode == HloOpcode::kDynamicUpdateSlice ||
      opcode == HloOpcode::kGather || opcode == HloOpcode::kIota ||
      opcode == HloOpcode::kPad || opcode == HloOpcode::kReduce ||
      opcode == HloOpcode::kReduceWindow || opcode == HloOpcode::kReshape ||
      opcode == HloOpcode::kReverse || opcode == HloOpcode::kSlice ||
      opcode == HloOpcode::kTranspose ||
      (opcode == HloOpcode::kConvolution &&
       !PotentiallyImplementedAsEigenConvolution(*instruction,
                                                 target_machine_features_))) {
    return cost_model_->GetParallelTaskCount(instruction);
  }

  return 1;
}

absl::StatusOr<bool> ParallelTaskAssigner::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& /*execution_threads*/) {
  XLA_VLOG_LINES(2, "ParallelTaskAssigner ENTRY");
  XLA_VLOG_LINES(3, module->ToString());

  HloToParallelTasks hlo_to_parallel_tasks;
  ComputeTargetParallelTasks(module, &hlo_to_parallel_tasks);
  bool changed = AssignParallelTasks(module, hlo_to_parallel_tasks);

  XLA_VLOG_LINES(2, "ParallelTaskAssigner EXIT");
  XLA_VLOG_LINES(3, module->ToString());
  return changed;
}

bool ParallelTaskAssigner::AssignParallelTasks(
    HloModule* module, const HloToParallelTasks& hlo_to_parallel_tasks) {
  return AssignParallelTasksHelper(module, module->entry_computation(),
                                   hlo_to_parallel_tasks);
}

bool ParallelTaskAssigner::AssignParallelTasksHelper(
    HloModule* module, HloComputation* computation,
    const HloToParallelTasks& hlo_to_parallel_tasks) {
  bool changed = false;
  for (HloInstruction* instruction : computation->instructions()) {
    if (instruction->opcode() == HloOpcode::kWhile) {
      changed |= AssignParallelTasksHelper(module, instruction->while_body(),
                                           hlo_to_parallel_tasks);
      continue;
    }
    if (instruction->opcode() == HloOpcode::kConditional) {
      for (HloComputation* branch : instruction->branch_computations()) {
        changed |=
            AssignParallelTasksHelper(module, branch, hlo_to_parallel_tasks);
      }
      continue;
    }
    if (instruction->opcode() == HloOpcode::kCall) {
      changed |= AssignParallelTasksHelper(module, instruction->to_apply(),
                                           hlo_to_parallel_tasks);
      continue;
    }

    const auto it = hlo_to_parallel_tasks.find(instruction);
    if (it == hlo_to_parallel_tasks.end()) {
      continue;
    }
    const int64_t target_parallel_task_count = it->second;
    std::vector<int64_t> dim_partition_counts;
    int64_t total_partition_count = 1;
    if (IsCpuScatterFusion(*instruction)) {
      // Partition scatter fusions along num_updates rather than the destination
      // shape so rank 0 destinations, variadic tuples, and narrow histograms
      // with many updates partition cleanly while scatters with few updates
      // never create idle tasks.
      total_partition_count = GetCpuScatterMaxWorkGroups(
          *Cast<HloFusionInstruction>(instruction), target_parallel_task_count,
          target_machine_features_.device_spec());
      dim_partition_counts = {total_partition_count};
    } else {
      const Shape& indexing_shape =
          CpuWorkPartitioner::ForInstruction(*instruction).indexing_shape();
      dim_partition_counts = ShapePartitionAssigner(indexing_shape)
                                 .Run(target_parallel_task_count);
      total_partition_count =
          ShapePartitionAssigner::GetTotalPartitionCount(dim_partition_counts);
    }
    if (total_partition_count <= 1) {
      continue;
    }

    BackendConfig backend_config;
    backend_config.mutable_outer_dimension_partitions()->Assign(
        dim_partition_counts.begin(), dim_partition_counts.end());
    CHECK_OK(instruction->set_backend_config(backend_config));

    VLOG(2) << "Assigned parallel task count: " << total_partition_count
            << " to instruction: " << instruction->name();
    changed = true;
  }
  return changed;
}

void ParallelTaskAssigner::ComputeTargetParallelTasks(
    HloModule* module, HloToParallelTasks* hlo_to_parallel_tasks) {
  ParallelTaskAssignment parallel_task_assignment(max_parallelism_,
                                                  shape_size_function_, module,
                                                  &target_machine_features_);

  for (HloComputation* computation : module->MakeNonfusionComputations()) {
    for (HloInstruction* instruction : computation->instructions()) {
      const int64_t target_parallel_task_count =
          parallel_task_assignment.GetTargetParallelTaskCount(instruction);
      if (target_parallel_task_count > 1) {
        hlo_to_parallel_tasks->emplace(instruction, target_parallel_task_count);
      }
    }
  }
}

}  // namespace xla::cpu
