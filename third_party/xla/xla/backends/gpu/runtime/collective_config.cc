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

#include "xla/backends/gpu/runtime/collective_config.h"

#include <cstdint>
#include <optional>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "xla/backends/gpu/runtime/collective_thunk.pb.h"
#include "xla/hlo/ir/collective_op_group_mode.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

// Returns if the collective communication operation is degenerate because all
// the groups formed by the operation are singleton. A given op can be
// degenerate under several conditions, corresponding to the modes supported
// in GetParticipatingDevices().
//   1. no channel id, use_global_device_ids = false:
//         degenerate if replica_groups are singleton, or groups empty and
//         replica_count == 1.
//   2. channel_id is set, use_global_device_ids = false:
//         degenerate if replica_groups are singleton and num_partitions == 1,
//         or groups empty and num_replicas == 1 && num_partitions == 1.
//   3. channel_id is set, use_global_device_ids = true (flattened-ids):
//         degenerate if replica_groups are singleton (groups cannot be empty).
//   4. no channel id, no use_global_device_ids:
//         identical to 1.
//   5. channel_id is set, no use_global_device_ids:
//         degenerate if replica_groups are singleton or group empty and
//         num_partitions == 1 (since replica groups contain partition ids).
//
bool CollectiveConfig::IsDegenerate(int64_t replica_count,
                                    int64_t partition_count) const {
  bool groups_empty = replica_groups.empty();

  // check if all replica_groups are singleton. If not, then the operation is
  // not degenerate.
  bool all_groups_singleton =
      !groups_empty &&
      absl::c_all_of(replica_groups, [](const ReplicaGroup& group) {
        return group.replica_ids_size() == 1;
      });

  switch (group_mode) {
    case CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA:
      return all_groups_singleton || (groups_empty && replica_count == 1);
    case CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_PARTITION:
      return all_groups_singleton || (groups_empty && partition_count == 1);
    case CollectiveOpGroupMode::
        COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA_AND_PARTITION:
      return (all_groups_singleton && partition_count == 1) ||
             (groups_empty && replica_count == 1 && partition_count == 1);
    case CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID:
      CHECK(!groups_empty)
          << "replica groups cannot be empty if use_global_device_ids = true";
      return all_groups_singleton;
    default:
      CHECK(0) << "Invalid collective op mode";
      return false;
  }
}

CollectiveConfigProto CollectiveConfig::ToProto() const {
  CollectiveConfigProto proto;

  proto.mutable_operand_element_type()->Assign(operand_element_type.begin(),
                                               operand_element_type.end());
  proto.mutable_replica_groups()->Assign(replica_groups.begin(),
                                         replica_groups.end());

  proto.set_group_mode(group_mode);
  proto.set_use_symmetric_buffer(use_symmetric_buffer);

  return proto;
}

CollectiveConfig CollectiveConfig::FromProto(
    const CollectiveConfigProto& proto) {
  CollectiveConfig config;

  config.operand_element_type.reserve(proto.operand_element_type_size());
  for (int element_type : proto.operand_element_type()) {
    config.operand_element_type.push_back(
        static_cast<PrimitiveType>(element_type));
  }

  config.replica_groups.assign(proto.replica_groups().begin(),
                               proto.replica_groups().end());

  config.group_mode = proto.group_mode();
  config.use_symmetric_buffer = proto.use_symmetric_buffer();
  return config;
}

CollectiveConfig GetCollectiveConfig(
    const HloInstruction* hlo, std::optional<bool> use_global_device_ids) {
  CollectiveConfig config;
  config.operand_element_type.reserve(hlo->operands().size());
  for (const HloInstruction* operand : hlo->operands()) {
    config.operand_element_type.push_back(operand->shape().element_type());
  }
  config.replica_groups = hlo->replica_groups();

  absl::StatusOr<CollectiveOpGroupMode> group_mode = GetCollectiveOpGroupMode(
      hlo->channel_id().has_value(), use_global_device_ids);
  CHECK_OK(group_mode);
  config.group_mode = *group_mode;

  config.use_symmetric_buffer =
      hlo->GetModule() && IsNcclSymmetricBuffersEnabledForCollective(
                              hlo, hlo->GetModule()->config().debug_options());
  return config;
}

}  // namespace xla::gpu
