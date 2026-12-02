/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/hlo/transforms/collectives/reduce_scatter_decomposer.h"

#include <sys/types.h>

#include <cstdint>
#include <optional>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/collective_op_group_mode.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/collective_decomposer_utils.h"
#include "xla/xla_data.pb.h"

namespace xla {

absl::StatusOr<bool> ReduceScatterDecomposer::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  int64_t next_channel_id = hlo_query::NextChannelId(*module);

  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    if (computation->IsAsyncComputation()) {
      // TODO: b/501070020 - Support async reduce-scatter.
      continue;
    }
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      auto* rs = DynCast<HloReduceScatterInstruction>(instruction);
      if (!rs || !rs->shape().IsArray()) {
        continue;
      }

      std::optional<int64_t> channel_id;
      if (rs->channel_id()) {
        channel_id = next_channel_id++;
      }
      if (should_decompose_ && !should_decompose_(rs)) {
        continue;
      }

      VLOG(2) << "Decompose: " << rs->ToString();
      // Create an all-reduce
      HloComputation* apply_clone = module->AddComputationAndUnifyNamesAndIds(
          rs->to_apply()->Clone(), /*is_entry=*/false);
      HloInstruction* ar = computation->AddInstruction(
          HloInstruction::CreateAllReduce(
              rs->operand(0)->shape(), rs->operands(), apply_clone,
              rs->device_list(), rs->constrain_layout(), channel_id,
              rs->use_global_device_ids()),
          &rs->metadata(), &rs->frontend_attributes());

      // Create start indices for a dynamic slice to decompose the all-reduce
      // results.
      ABSL_ASSIGN_OR_RETURN(CollectiveOpGroupMode group_mode,
                       GetCollectiveOpGroupMode(rs->channel_id().has_value(),
                                                rs->use_global_device_ids()));
      ABSL_ASSIGN_OR_RETURN(
          std::vector<HloInstruction*> start_indices,
          CreateStartIndicesForCollectiveDecomposition(
              group_mode, rs->replica_groups(), rs->shape(),
              rs->scatter_dimension(), computation, update_layout_));

      HloInstruction* ds = computation->AddInstruction(
          HloInstruction::CreateDynamicSlice(rs->shape(), ar, start_indices,
                                             rs->shape().dimensions()),
          &rs->metadata());

      ABSL_RETURN_IF_ERROR(rs->CopyAllControlDepsTo(ar, ds));
      ABSL_RETURN_IF_ERROR(rs->DropAllControlDeps());
      ABSL_RETURN_IF_ERROR(
          computation
              ->ReplaceInstruction(rs, ds, /*preserve_sharding=*/false,
                                   /*relay_control_dependency=*/false,
                                   /*remove_unused_operands=*/false,
                                   /*preserve_frontend_attributes=*/false)
              .status());
      changed = true;
    }
  }
  return changed;
}

}  // namespace xla
