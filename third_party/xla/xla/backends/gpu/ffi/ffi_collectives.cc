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

#include "xla/backends/gpu/ffi/ffi_collectives.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/runtime/collective_clique_requests.h"
#include "xla/backends/gpu/runtime/collective_cliques.h"
#include "xla/backends/gpu/runtime/collective_execution.h"
#include "xla/backends/gpu/runtime/collective_memory.h"
#include "xla/backends/gpu/runtime/collective_memory_requests.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/symmetric_memory.h"
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/collectives_c_api.h"
#include "xla/ffi/ffi_interop.h"
#include "xla/runtime/device_id.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

absl::Status ActualStructSizeIsGreaterOrEqual(absl::string_view struct_name,
                                              size_t expected, size_t actual) {
  if (actual < expected) {
    return InvalidArgument("Unexpected %s size: expected %zu, got %zu",
                           struct_name, expected, actual);
  }
  if (actual > expected) {
    VLOG(2) << "Unexpected " << struct_name << " size: expected " << expected
            << ", got " << actual << ". Check installed software versions.";
  }
  return absl::OkStatus();
}

absl::StatusOr<CollectiveOpGroupMode> ToCollectiveOpGroupMode(
    XLA_FFI_CollectiveGroupMode group_mode) {
  switch (group_mode) {
    case XLA_FFI_GROUP_CROSS_REPLICA:
      return CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA;
    case XLA_FFI_GROUP_CROSS_PARTITION:
      return CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_PARTITION;
    case XLA_FFI_GROUP_CROSS_REPLICA_AND_PARTITION:
      return CollectiveOpGroupMode::
          COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA_AND_PARTITION;
    case XLA_FFI_GROUP_FLATTENED_ID:
      return CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID;
    default:
      return InvalidArgument("Invalid collective group mode: %d",
                             static_cast<int>(group_mode));
  }
}

absl::StatusOr<std::vector<ReplicaGroup>> ToReplicaGroups(
    const XLA_FFI_ReplicaGroup* groups, size_t num_groups) {
  if (groups == nullptr && num_groups != 0) {
    return InvalidArgument("groups must be set when num_groups is non-zero");
  }

  std::vector<ReplicaGroup> replica_groups;
  replica_groups.reserve(num_groups);
  for (size_t i = 0; i < num_groups; ++i) {
    if (groups[i].ids == nullptr && groups[i].size != 0) {
      return InvalidArgument(
          "group ids must be set when group size is non-zero");
    }
    ReplicaGroup replica_group;
    for (size_t j = 0; j < groups[i].size; ++j) {
      replica_group.add_replica_ids(groups[i].ids[j]);
    }
    replica_groups.push_back(std::move(replica_group));
  }
  return replica_groups;
}

absl::StatusOr<GpuCliqueKey> GetCliqueKey(
    const CollectiveParams& params, XLA_FFI_CollectiveGroupMode group_mode,
    const std::vector<ReplicaGroup>& replica_groups, int64_t communication_id) {
  if (communication_id < 0) {
    return InvalidArgument("communication_id must be non-negative");
  }
  ABSL_ASSIGN_OR_RETURN(CollectiveOpGroupMode mode,
                   ToCollectiveOpGroupMode(group_mode));
  return GetGpuCliqueKey(params, replica_groups, mode,
                         CommunicationId(communication_id));
}

absl::StatusOr<std::vector<std::vector<GlobalDeviceId>>> GetDeviceGroups(
    const CollectiveParams& params, XLA_FFI_CollectiveGroupMode group_mode,
    const std::vector<ReplicaGroup>& replica_groups) {
  TF_RET_CHECK(params.device_assn != nullptr)
      << "Device assignment is required for GPU communicator FFI calls";

  ABSL_ASSIGN_OR_RETURN(CollectiveOpGroupMode mode,
                   ToCollectiveOpGroupMode(group_mode));

  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::vector<GlobalDeviceId>> device_groups,
      GetParticipatingDevicesGroups(*params.device_assn, replica_groups, mode));

  for (auto& group : device_groups) {
    absl::c_sort(group);
  }
  absl::c_sort(device_groups);
  return device_groups;
}

GpuCollectivesState* AsState(const XLA_FFI_Collectives_Extension* self) {
  if (self == nullptr) {
    return nullptr;
  }
  return reinterpret_cast<GpuCollectivesState*>(self->state);
}

absl::Status CommunicatorRequestImpl(const XLA_FFI_Collectives_Extension* self,
                                     XLA_FFI_Communicator_Request_Args* args) {
  if (self == nullptr) {
    return InvalidArgument("Collectives extension is not available");
  }
  if (args == nullptr) {
    return InvalidArgument("XLA_FFI_Communicator_Request_Args is null");
  }
  ABSL_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "XLA_FFI_Communicator_Request_Args",
      XLA_FFI_Communicator_Request_Args_STRUCT_SIZE, args->struct_size));

  GpuCollectivesState* state = AsState(self);
  if (state == nullptr || state->collective_params == nullptr) {
    return InvalidArgument("Collective params are not available");
  }
  if (state->collective_clique_requests == nullptr) {
    return FailedPrecondition(
        "GPU communicator request is only available during the prepare stage");
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<ReplicaGroup> replica_groups,
                   ToReplicaGroups(args->groups, args->num_groups));
  ABSL_ASSIGN_OR_RETURN(GpuCliqueKey clique_key,
                   GetCliqueKey(*state->collective_params, args->group_mode,
                                replica_groups, args->communication_id));
  ABSL_ASSIGN_OR_RETURN(std::vector<std::vector<GlobalDeviceId>> device_groups,
                   GetDeviceGroups(*state->collective_params, args->group_mode,
                                   replica_groups));
  return state->collective_clique_requests->RequestClique(clique_key,
                                                          device_groups);
}

absl::Status CommunicatorGetImpl(const XLA_FFI_Collectives_Extension* self,
                                 XLA_FFI_Communicator_Get_Args* args) {
  if (self == nullptr) {
    return InvalidArgument("Collectives extension is not available");
  }
  if (args == nullptr) {
    return InvalidArgument("XLA_FFI_Communicator_Get_Args is null");
  }
  constexpr size_t kV02ArgSize =
      XLA_FFI_STRUCT_SIZE(XLA_FFI_Communicator_Get_Args, communicator);
  constexpr size_t kV03ArgSize =
      XLA_FFI_STRUCT_SIZE(XLA_FFI_Communicator_Get_Args, size);
  const size_t required_size =
      args->struct_size <= kV02ArgSize ? kV02ArgSize : kV03ArgSize;
  ABSL_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "XLA_FFI_Communicator_Get_Args", required_size, args->struct_size));
  const bool has_rank_info = args->struct_size >= kV03ArgSize;

  GpuCollectivesState* state = AsState(self);
  if (state == nullptr || state->collective_params == nullptr) {
    return InvalidArgument("Collective params are not available");
  }
  if (state->collective_cliques == nullptr) {
    return FailedPrecondition(
        "GPU communicator get is only available after cliques are acquired");
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<ReplicaGroup> replica_groups,
                   ToReplicaGroups(args->groups, args->num_groups));
  ABSL_ASSIGN_OR_RETURN(GpuCliqueKey clique_key,
                   GetCliqueKey(*state->collective_params, args->group_mode,
                                replica_groups, args->communication_id));
  GlobalDeviceId device_id = state->collective_params->global_device_id;
  std::optional<RankId> rank = clique_key.rank(device_id);
  if (!rank.has_value()) {
    return InvalidArgument("Rank not found for device %v", device_id);
  }
  ABSL_ASSIGN_OR_RETURN(GpuCommunicator * comm,
                   state->collective_cliques->GetComm(clique_key, *rank));

  PlatformCommunicatorHandle platform_comm = comm->platform_comm();
  if (platform_comm.handle == nullptr) {
    return Unimplemented("Platform communicator handle is not available");
  }
  if (has_rank_info &&
      clique_key.num_devices() >
          static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    return absl::OutOfRangeError("Communicator size exceeds int32 range");
  }

  args->communicator =
      reinterpret_cast<XLA_FFI_Communicator*>(platform_comm.handle);
  if (has_rank_info) {
    args->rank = static_cast<int32_t>(rank->value());
    args->size = static_cast<int32_t>(clique_key.num_devices());
  }
  return absl::OkStatus();
}

XLA_FFI_Error* CommunicatorRequest(const XLA_FFI_Collectives_Extension* self,
                                   XLA_FFI_Communicator_Request_Args* args) {
  return ffi::CreateError(CommunicatorRequestImpl(self, args));
}

XLA_FFI_Error* CommunicatorGet(const XLA_FFI_Collectives_Extension* self,
                               XLA_FFI_Communicator_Get_Args* args) {
  return ffi::CreateError(CommunicatorGetImpl(self, args));
}

absl::Status WindowRequestImpl(const XLA_FFI_Collectives_Extension* self,
                               XLA_FFI_Window_Request_Args* args) {
  if (self == nullptr) {
    return InvalidArgument("Collectives extension is not available");
  }
  if (args == nullptr) {
    return InvalidArgument("XLA_FFI_Window_Request_Args is null");
  }
  ABSL_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "XLA_FFI_Window_Request_Args", XLA_FFI_Window_Request_Args_STRUCT_SIZE,
      args->struct_size));

  GpuCollectivesState* state = AsState(self);
  if (state == nullptr || state->collective_params == nullptr) {
    return InvalidArgument("Collective params are not available");
  }
  if (state->collective_memory_requests == nullptr ||
      state->collective_clique_requests == nullptr) {
    return FailedPrecondition(
        "GPU collective memory window request is only available during the "
        "prepare stage");
  }
  if (args->regions == nullptr && args->num_regions != 0) {
    return InvalidArgument("regions must be set when num_regions is non-zero");
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<ReplicaGroup> replica_groups,
                   ToReplicaGroups(args->groups, args->num_groups));
  ABSL_ASSIGN_OR_RETURN(GpuCliqueKey clique_key,
                   GetCliqueKey(*state->collective_params, args->group_mode,
                                replica_groups, args->communication_id));

  const std::vector<GpuCliqueKey> requested_cliques =
      state->collective_clique_requests->RequestedCliques();
  if (absl::c_find(requested_cliques, clique_key) == requested_cliques.end()) {
    return FailedPrecondition(
        "GPU collective memory window request for clique %s requires the "
        "clique to be requested first via request_communicator",
        clique_key.ToString());
  }

  std::vector<se::DeviceAddressBase> addrs;
  addrs.reserve(args->num_regions);
  for (size_t i = 0; i < args->num_regions; ++i) {
    if (args->regions[i].buffer == nullptr) {
      return InvalidArgument("regions[%d].buffer must not be null", i);
    }
    addrs.emplace_back(const_cast<void*>(args->regions[i].buffer),
                       args->regions[i].byte_size);
  }
  return state->collective_memory_requests->RequestSymmetricAddresses(
      clique_key, absl::MakeConstSpan(addrs));
}

absl::Status WindowGetImpl(const XLA_FFI_Collectives_Extension* self,
                           XLA_FFI_Window_Get_Args* args) {
  if (self == nullptr) {
    return InvalidArgument("Collectives extension is not available");
  }
  if (args == nullptr) {
    return InvalidArgument("XLA_FFI_Window_Get_Args is null");
  }
  ABSL_RETURN_IF_ERROR(ActualStructSizeIsGreaterOrEqual(
      "XLA_FFI_Window_Get_Args", XLA_FFI_Window_Get_Args_STRUCT_SIZE,
      args->struct_size));

  GpuCollectivesState* state = AsState(self);
  if (state == nullptr || state->collective_params == nullptr) {
    return InvalidArgument("Collective params are not available");
  }
  if (state->collective_memory == nullptr) {
    return FailedPrecondition(
        "GPU collective memory window get is only available after collective "
        "memory is acquired");
  }

  ABSL_ASSIGN_OR_RETURN(std::vector<ReplicaGroup> replica_groups,
                   ToReplicaGroups(args->groups, args->num_groups));
  ABSL_ASSIGN_OR_RETURN(GpuCliqueKey clique_key,
                   GetCliqueKey(*state->collective_params, args->group_mode,
                                replica_groups, args->communication_id));

  if (args->buffer == nullptr) {
    return InvalidArgument("buffer must not be null");
  }

  se::DeviceAddressBase addr(const_cast<void*>(args->buffer), 0);
  auto [sym_mem, offset] =
      state->collective_memory->FindSymmetricMemory(clique_key, addr);
  if (sym_mem == nullptr) {
    return NotFound(
        "No symmetric memory registered for the given buffer address");
  }
  args->window = reinterpret_cast<XLA_FFI_Window*>(sym_mem->PackKernelArg());
  args->window_offset = offset;
  return absl::OkStatus();
}

XLA_FFI_Error* WindowRequest(const XLA_FFI_Collectives_Extension* self,
                             XLA_FFI_Window_Request_Args* args) {
  return ffi::CreateError(WindowRequestImpl(self, args));
}

XLA_FFI_Error* WindowGet(const XLA_FFI_Collectives_Extension* self,
                         XLA_FFI_Window_Get_Args* args) {
  return ffi::CreateError(WindowGetImpl(self, args));
}

}  // namespace

XLA_FFI_Collectives_Extension MakeCollectivesExtension(
    GpuCollectivesState* state) {
  XLA_FFI_Collectives_Extension ext;
  ext.extension_base = XLA_FFI_Extension{
      /*struct_size=*/sizeof(XLA_FFI_Collectives_Extension),
      /*id=*/
      XLA_FFI_ExtensionId{
          /*extension_type=*/XLA_FFI_Extension_Collectives,
          /*major_version=*/XLA_FFI_Extension_Collectives_MajorVersion,
          /*minor_version=*/XLA_FFI_Extension_Collectives_MinorVersion},
      /*next=*/nullptr,
  };
  ext.state = reinterpret_cast<XLA_FFI_CollectivesState*>(state);
  ext.request_communicator = CommunicatorRequest;
  ext.get_communicator = CommunicatorGet;
  ext.request_window = WindowRequest;
  ext.get_window = WindowGet;
  return ext;
}

}  // namespace xla::gpu
