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

#include "xla/backends/gpu/hlo/transforms/collective_ptable_stats_collection.h"

#include <memory>
#include <string>

#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/collective_interpolator.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profile.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profiles.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/sol_gpu_cost_model.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/status.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::gpu {

namespace {

absl::StatusOr<HloInstructionProfileList> CollectProfiles(
    const std::string& perf_table_path,
    const se::DeviceDescription& device_info) {
  DeviceHloInstructionProfiles profile;

  ABSL_RETURN_IF_ERROR(tsl::Env::Default()->FileExists(perf_table_path));
  ABSL_RETURN_IF_ERROR(tsl::ReadTextOrBinaryProto(tsl::Env::Default(),
                                             perf_table_path, &profile));
  std::string key = HloOpProfiles::GetDeviceSpecificProfileName(device_info);

  if (!profile.entries().contains(key)) {
    return absl::NotFoundError(absl::StrCat("Cannot find key: ", key));
  }
  return profile.entries().at(key);
}

}  // namespace

absl::StatusOr<bool> CollectivePerfTableStatsCollection::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  ABSL_ASSIGN_OR_RETURN(HloInstructionProfileList profiles,
                   CollectProfiles(perf_table_path_, device_info_));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<CollectiveInterpolator> interpolator,
      CollectiveInterpolator::Create(
          SolGPUCostModel::GetConfig(module, device_info_).gpus_per_node,
          profiles, device_info_));
  hlo_query::ForEachInstructionWithPred(
      *module,
      [](const HloInstruction* instr) {
        return hlo_query::IsCollectiveCommunicationOp(instr->opcode());
      },
      [&](HloInstruction* instr) {
        // Generate exec time for a collective.
        HloCollectiveInstruction* coll_instr =
            Cast<HloCollectiveInstruction>(instr);
        auto estimation = interpolator->EstimatedRuntime(*coll_instr);
        if (!estimation.ok()) {
          LOG(WARNING) << "No estimation for: " << coll_instr->ToString()
                       << ". Reason: " << estimation.status();
          return;
        }
        absl::Duration exec_time = *estimation;

        // Set it in the `CollectiveBackendConfig`.
        auto gpu_config = instr->backend_config<GpuBackendConfig>();
        CHECK_OK(gpu_config.status())
            << "Cannot parse backend config: " << instr->ToString();
        auto reification_cost = gpu_config->add_reification_cost();
        reification_cost->set_exec_time_us(
            absl::ToDoubleMicroseconds(exec_time));
        *reification_cost->mutable_name() = name();
        CHECK_OK(instr->set_backend_config(*gpu_config));
      });

  return false;
}

}  // namespace xla::gpu
