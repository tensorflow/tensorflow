/* Copyright 2024 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/sol_gpu_cost_model_stats_collection.h"

#include <cstdint>
#include <memory>
#include <utility>

#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profiles.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/sol_latency_estimator.h"
#include "xla/backends/gpu/hlo/transforms/hlo_scheduling/gpu_hlo_schedule.h"
#include "xla/backends/gpu/hlo/transforms/hlo_scheduling/gpu_latency_hiding_scheduler.h"
#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::gpu {

namespace {

// Returns true if successfully set the reification cost.
bool SetReificationCost(HloInstruction* instr, double cost_us) {
  auto gpu_config = instr->backend_config<GpuBackendConfig>();
  if (!gpu_config.ok()) {
    return false;
  }
  auto reification_cost = gpu_config->add_reification_cost();
  VLOG(3) << "Setting exec_time_us=" << cost_us << " for " << instr->name()
          << " in SolGpuCostModelStatsCollection";
  reification_cost->set_exec_time_us(cost_us);
  reification_cost->set_name("sol");
  if (instr->opcode() == HloOpcode::kAsyncStart &&
      instr->async_wrapped_instruction() != nullptr) {
    VLOG(9) << "AsyncStart: Setting reification cost for async start "
            << instr->ToString() << " computation:"
            << instr->async_wrapped_computation()->ToString();
    return SetReificationCost(
        instr->async_wrapped_computation()->root_instruction(), cost_us);
  }
  return instr->set_backend_config(*gpu_config).ok();
}

// Returns true if reification cost has been successfully recorded.
bool RecordReificationCost(HloInstruction& instr,
                           SolLatencyEstimator& estimator) {
  if (instr.user_count() == 1) {
    HloGraphNode from(&instr, /*original_position=*/-1);
    HloGraphNode to(instr.users()[0], /*original_position=*/-1);
    if (estimator.IsAsyncPair(from, to)) {
      VLOG(10) << "Recording reification cost for async pair from: "
               << instr.ToString() << " to: " << instr.users()[0]->ToString();
      return SetReificationCost(&instr, estimator.GetLatencyBetween(from, to));
    }
  }
  VLOG(10) << "Recording reification cost for single node: "
           << instr.ToString();
  return SetReificationCost(&instr, estimator.NodeCost(&instr));
}

}  // namespace

absl::StatusOr<bool> SolGpuCostModelStatsCollection::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  // Default op profile, device warp size.
  auto cost_analysis = std::make_unique<GpuHloCostAnalysis>(
      GpuHloCostAnalysis::Options{
          shape_size_in_bytes_fn_,
          /*per_second_rates=*/{},
          /*min_latencies_seconds=*/{},
          /*count_multiple_input_accesses=*/true,
      },
      HloOpProfiles::Singleton().GetDefaultProfile(),
      device_info_.threads_per_warp());
  CHECK_OK(module->entry_computation()->Accept(cost_analysis.get()));
  uint64_t memory_limit =
      GetSchedulerMemoryLimit(*module, device_info_, pointer_size_);

  SchedulerConfig scheduler_config = MakeGPUSchedulerConfig(
      memory_limit,
      module->config()
          .debug_options()
          .xla_gpu_experimental_parallel_collective_overlap_limit(),
      module->config()
          .debug_options()
          .xla_gpu_experimental_parallel_scale_up_collective_overlap_limit(),
      module->config()
          .debug_options()
          .xla_gpu_experimental_parallel_async_compute_limit());
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<SolLatencyEstimator> estimator,
                   SolLatencyEstimator::Create(
                       scheduler_config,
                       std::make_unique<GpuLatencyEstimator>(pointer_size_),
                       device_info_, shape_size_in_bytes_fn_,
                       module->entry_computation(), std::move(cost_analysis)));

  for (HloComputation* comp : module->MakeComputationPostOrder()) {
    for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
      if (instr->opcode() != HloOpcode::kFusion &&
          !hlo_query::IsAsyncCollectiveStartOp(instr) &&
          !IsCublasLtGemm(*instr) && !IsTritonGemm(*instr)) {
        continue;
      }
      if (!RecordReificationCost(*instr, *estimator)) {
        VLOG(2) << "Cannot record reification cost for: " << instr->ToString();
      }
    }
  }

  return false;
}

}  // namespace xla::gpu
