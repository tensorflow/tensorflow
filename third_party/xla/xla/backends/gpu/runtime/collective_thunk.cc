/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/backends/gpu/runtime/collective_thunk.h"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/call_once.h"
#include "absl/base/casts.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/runtime/annotation.h"
#include "xla/backends/gpu/runtime/buffer_allocations.h"
#include "xla/backends/gpu/runtime/collective_execution.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/collective_thunk.pb.h"
#include "xla/backends/gpu/runtime/command.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/collective_op_group_mode.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout.h"
#include "xla/primitive_util.h"
#include "xla/runtime/buffer_use.h"
#include "xla/runtime/device_id.h"
#include "xla/runtime/logical_device_id.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/device_assignment.h"
#include "xla/service/rendezvous.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/command_buffer.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/trace_command_buffer_factory.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/profiler/lib/scoped_annotation.h"

namespace xla::gpu {
namespace {

bool IsTypeSupportedBy(PrimitiveType element_type, Thunk::Kind reduction_op) {
  switch (element_type) {
    case S8:
    case PRED:
    case U8:
    case S32:
    case U32:
    case S64:
    case U64:
    case F8E5M2:
    case F8E4M3FN:
    case F16:
    case F32:
    case F64:
    case BF16:
    case C64:
    case C128:
      return true;
    case S16:
    case U16:
      // 16-bit integer reductions are not directly supported by NCCL and cannot
      // be implicitly converted into other 16-bit types like ncclFloat16 as
      // they involve actual computation and not just data movement.
    case F8E5M2FNUZ:
    case F8E4M3FNUZ:
    case F8E5M3FNU:
    case F8E8M0FNU:
      return !IsReductionCollective(reduction_op);
    default:
      return false;
  }
}

ShapeIndex GetCollectiveResultShapeIndex(const HloInstruction* collective,
                                         int64_t operand_index) {
  const bool has_nested_result =
      HloPredicateIsOp<HloOpcode::kAllGatherStart,
                       HloOpcode::kCollectivePermuteStart>(collective);
  const Shape& result_shape = has_nested_result
                                  ? collective->shape().tuple_shapes(1)
                                  : collective->shape();

  ShapeIndex result_index;
  if (has_nested_result) {
    result_index.push_back(1);
  }
  if (result_shape.IsTuple()) {
    result_index.push_back(operand_index);
  }
  return result_index;
}

}  // namespace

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
//   4. no channel_id, no use_global_device_ids:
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

  config.group_mode = GetCollectiveOpGroupMode(hlo->channel_id().has_value(),
                                               use_global_device_ids)
                          .value();

  config.use_symmetric_buffer =
      hlo->GetModule() && IsNcclSymmetricBuffersEnabledForCollective(
                              hlo, hlo->GetModule()->config().debug_options());
  return config;
}

CollectiveThunk::CollectiveThunk(Kind kind, ThunkInfo thunk_info,
                                 std::vector<Buffer> buffers,
                                 CommunicationId communication_id,
                                 CollectivesMode collectives_mode)
    : Command(kind, std::move(thunk_info)),
      buffers_(std::move(buffers)),
      communication_id_(communication_id),
      collectives_mode_(collectives_mode) {}

bool CollectiveThunk::use_private_memory() const {
  return collectives_mode_ == DebugOptions::COLLECTIVES_PRIVATE_MEMORY ||
         collectives_mode_ == DebugOptions::COLLECTIVES_MODE_INVALID;
}
bool CollectiveThunk::use_symmetric_memory() const {
  return collectives_mode_ == DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY;
}
bool CollectiveThunk::use_peer_memory() const {
  return collectives_mode_ == DebugOptions::COLLECTIVES_PEER_MEMORY;
}

absl::StatusOr<GpuCliqueKey> GetCollectiveGpuCliqueKey(
    const CollectiveParams& params, const CollectiveConfig& collective_config,
    CommunicationId communication_id) {
  return GetGpuCliqueKey(params, collective_config.replica_groups,
                         collective_config.group_mode, communication_id);
}

absl::StatusOr<std::vector<DeviceBufferPair>> ConvertToDeviceBuffers(
    const BufferAllocations* buffer_allocations,
    const std::vector<CollectiveThunk::Buffer>& buffers,
    const std::vector<PrimitiveType>& element_types) {
  if (buffers.size() != element_types.size()) {
    return FailedPrecondition("Mismatch in operand buffer counts.");
  }

  std::vector<DeviceBufferPair> device_buffers;
  device_buffers.reserve(buffers.size());
  for (int i = 0; i < buffers.size(); ++i) {
    device_buffers.emplace_back(DeviceBufferPair{
        element_types[i], buffers[i].element_count,
        buffer_allocations->GetDeviceAddress(buffers[i].source_buffer.slice),
        buffer_allocations->GetDeviceAddress(
            buffers[i].destination_buffer.slice),
        buffers[i].source_memory_space, buffers[i].destination_memory_space});
  }
  return device_buffers;
}

absl::StatusOr<std::vector<CollectiveThunk::Buffer>> GetCollectiveBuffers(
    const BufferAssignment& buffer_assignment, const HloInstruction* inst,
    Thunk::Kind kind, const bool has_dynamic_root) {
  int64_t operand_count = inst->operand_count();
  std::vector<CollectiveThunk::Buffer> buffers;
  buffers.reserve(operand_count);

  // Adds a source and destination buffers pair to `buffers`.
  auto add_buffer = [&](const HloInstruction* src, const HloInstruction* dst,
                        const ShapeIndex& dst_shape_index) -> absl::Status {
    const Shape& src_shape = src->shape();
    const Shape& dst_shape =
        ShapeUtil::GetSubshape(dst->shape(), dst_shape_index);

    ABSL_ASSIGN_OR_RETURN(auto src_slice,
                     buffer_assignment.GetUniqueSlice(src, /*index=*/{}));
    ABSL_ASSIGN_OR_RETURN(auto dst_slice,
                     buffer_assignment.GetUniqueSlice(dst, dst_shape_index));

    buffers.push_back(CollectiveThunk::Buffer{
        /*element_count=*/ShapeUtil::ElementsIn(src_shape),
        /*source_buffer=*/{src_slice, src_shape},
        /*destination_buffer=*/{dst_slice, dst_shape},
        /*source_memory_space=*/src_shape.layout().memory_space(),
        /*destination_memory_space=*/dst_shape.layout().memory_space()});
    return absl::OkStatus();
  };

  if (kind == Thunk::Kind::kAllGather) {
    // Start operations return a tuple of (<<inputs>>, <<outputs>>)
    // where outputs can be a tuple itself (if operation has
    // multiple operands).
    for (int64_t i = 0; i < operand_count; i++) {
      ShapeIndex idx = GetCollectiveResultShapeIndex(inst, i);
      ABSL_RETURN_IF_ERROR(add_buffer(inst->operand(i), inst, idx));
    }
  } else if (kind == Thunk::Kind::kRaggedAllToAll) {
    // RaggedAllToAll operation has 6 operands: input, output,
    // input_offset, send_size, output_offset, recv_size. `output`
    // operand is aliased with the instruction result. All other
    // operands are not aliased.
    ABSL_RETURN_IF_ERROR(
        add_buffer(inst->operand(0), inst->operand(0), ShapeIndex({})));
    ABSL_RETURN_IF_ERROR(add_buffer(inst->operand(1), inst,
                               GetCollectiveResultShapeIndex(inst, 0)));

    for (int64_t i = 2; i < operand_count; i++) {
      ABSL_RETURN_IF_ERROR(
          add_buffer(inst->operand(i), inst->operand(i), ShapeIndex({})));
    }
  } else {
    // For other operations simply zip operands with results.
    //
    // A collective-broadcast or collective-reduce with a dynamic root carries
    // an extra trailing operand: a 1-D S32 vector holding the runtime-selected
    // root rank for each data operand. That operand has no corresponding
    // output, so it is not zipped with a result; instead it is mapped to its
    // own allocation and consumed separately by the thunk.
    int64_t num_data_operands =
        has_dynamic_root ? operand_count - 1 : operand_count;
    for (int64_t i = 0; i < num_data_operands; i++) {
      ShapeIndex idx = GetCollectiveResultShapeIndex(inst, i);
      ABSL_RETURN_IF_ERROR(add_buffer(inst->operand(i), inst, idx));
    }
    if (has_dynamic_root) {
      const HloInstruction* roots = inst->operand(operand_count - 1);
      ABSL_RETURN_IF_ERROR(add_buffer(roots, roots, ShapeIndex({})));
    }
  }
  return buffers;
}

absl::StatusOr<CollectiveBufferProto> CollectiveThunk::Buffer::ToProto() const {
  CollectiveBufferProto proto;
  proto.set_element_count(element_count);
  ABSL_ASSIGN_OR_RETURN(*proto.mutable_source_buffer(), source_buffer.ToProto());
  ABSL_ASSIGN_OR_RETURN(*proto.mutable_destination_buffer(),
                   destination_buffer.ToProto());
  proto.set_source_memory_space(source_memory_space);
  proto.set_destination_memory_space(destination_memory_space);
  return proto;
}

absl::StatusOr<CollectiveThunk::Buffer> CollectiveThunk::Buffer::FromProto(
    const CollectiveBufferProto& buffer_proto,
    absl::Span<const BufferAllocation> buffer_allocations) {
  CollectiveThunk::Buffer res;
  res.element_count = buffer_proto.element_count();
  ABSL_ASSIGN_OR_RETURN(
      res.source_buffer,
      ShapedSlice::FromProto(buffer_proto.source_buffer(), buffer_allocations));
  ABSL_ASSIGN_OR_RETURN(res.destination_buffer,
                   ShapedSlice::FromProto(buffer_proto.destination_buffer(),
                                          buffer_allocations));
  res.source_memory_space = buffer_proto.source_memory_space();
  res.destination_memory_space = buffer_proto.destination_memory_space();
  return res;
}

absl::Status CollectiveThunk::Prepare(const PrepareParams& params) {
  TF_RET_CHECK(params.collective_params &&
               params.collective_params->device_assn)
      << "Collective parameters and device assignment are required for "
         "collective thunk execution";

  // Device groups depend only on device assignment and replica groups, both
  // constant for the thunk's lifetime (device assignment is owned by
  // PjRtExecutable and never changes between executions). Compute once.
  absl::call_once(device_groups_once_, [&] {
    device_groups_ = GetParticipatingDevicesGroups(
        *params.collective_params->device_assn, config().replica_groups,
        config().group_mode);
    if (device_groups_.ok()) {
      absl::c_for_each(*device_groups_, [](auto& g) { absl::c_sort(g); });
      absl::c_sort(*device_groups_);
    }
  });

  ABSL_RETURN_IF_ERROR(device_groups_.status());

  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(*params.collective_params, config().replica_groups,
                      config().group_mode, communication_id_));

  ABSL_RETURN_IF_ERROR(params.collective_clique_requests->RequestClique(
      clique_key, *device_groups_, GetCliqueRequirements(clique_key, params)));

  if (CanUseSymmetricBuffer() && config().use_symmetric_buffer) {
    for (const Buffer& buffer : buffers_) {
      if (buffer.source_memory_space == Layout::kCollectiveMemorySpace) {
        ABSL_RETURN_IF_ERROR(
            params.collective_memory_requests->RequestSymmetricAllocation(
                clique_key, buffer.source_buffer.slice.index()));
      }

      if (buffer.destination_memory_space == Layout::kCollectiveMemorySpace) {
        ABSL_RETURN_IF_ERROR(
            params.collective_memory_requests->RequestSymmetricAllocation(
                clique_key, buffer.destination_buffer.slice.index()));
      }
    }
  }

  return PrepareCollective(params, clique_key);
}

absl::Status CollectiveThunk::FirstCallRendezvous(
    const ExecuteParams& params, const GpuCliqueKey& clique_key,
    absl::string_view label, RendezvousFlag& flag) {
  if (!RequiresRendezvous() || flag.IsCompleted()) {
    return absl::OkStatus();
  }

  int32_t device_ordinal = params.stream->parent()->device_ordinal();
  size_t num_local_participants = clique_key.num_local_participants();
  auto global_device_id = params.collective_params->global_device_id;
  RankId rank = clique_key.rank(global_device_id).value_or(RankId(-1));

  XLA_VLOG_DEVICE(1, device_ordinal) << absl::StreamFormat(
      "First call rendezvous %s %v; run_id=%d; num_local_participants=%d; "
      "rank=%d; clique_key=%s",
      label, kind(), params.collective_params->run_id.ToInt(),
      num_local_participants, rank.value(), clique_key.ToString());

  auto rendezvous_key = FirstCallRendezvousKey{clique_key};
  auto rendezvous_name = absl::StrFormat(
      "[%d] first call %s collective operation: kind=%v; run_id=%ld",
      device_ordinal, label, kind(), params.collective_params->run_id.ToInt());

  const xla::DebugOptions debug_options = xla::GetDebugOptionsFromFlags();

  return Rendezvous(
      flag, rendezvous_name, rendezvous_key, num_local_participants,
      /*warn_stuck_timeout=*/
      absl::Seconds(
          debug_options
              .xla_gpu_first_collective_call_warn_stuck_timeout_seconds()),
      /*terminate_timeout=*/
      absl::Seconds(
          debug_options
              .xla_gpu_first_collective_call_terminate_timeout_seconds()));
}

absl::Status CollectiveThunk::RunWithCommAndRendezvous(
    const ExecuteParams& params,
    absl::FunctionRef<absl::Status(const GpuCliqueKey&, Communicator&)> fn) {
  ABSL_ASSIGN_OR_RETURN(
      GpuCliqueKey clique_key,
      GetGpuCliqueKey(*params.collective_params, config().replica_groups,
                      config().group_mode, communication_id_));
  ABSL_ASSIGN_OR_RETURN(Communicator * comm,
                   params.collective_cliques->GetComm(
                       clique_key, params.collective_params->global_device_id));
  DCHECK(comm) << "Failed to get communicator for collective operation";

  ABSL_RETURN_IF_ERROR(FirstCallRendezvous(params, clique_key, "before",
                                      pre_call_rendezvous_flag_));
  ABSL_RETURN_IF_ERROR(fn(clique_key, *comm));
  ABSL_RETURN_IF_ERROR(FirstCallRendezvous(params, clique_key, "after",
                                      post_call_rendezvous_flag_));
  return absl::OkStatus();
}

absl::Status CollectiveThunk::ExecuteOnStream(const ExecuteParams& params) {
  XLA_VLOG_DEVICE(1, params.stream->parent()->device_ordinal())
      << absl::StreamFormat("Starting %v.", kind());

  return RunWithCommAndRendezvous(
      params, [&](const GpuCliqueKey& clique_key, Communicator& comm) {
        return RunCollective(params, clique_key, *params.stream, comm);
      });
}

absl::StatusOr<const se::CommandBuffer::Command*> CollectiveThunk::Record(
    const ExecuteParams& execute_params, const RecordParams& record_params,
    RecordAction record_action, se::CommandBuffer* command_buffer) {
  std::unique_ptr<se::CommandBuffer> nested_cmd;
  ABSL_RETURN_IF_ERROR(RunWithCommAndRendezvous(
      execute_params,
      [&](const GpuCliqueKey& clique_key, Communicator& comm) -> absl::Status {
        ABSL_ASSIGN_OR_RETURN(
            nested_cmd,
            se::TraceCommandBufferFactory::Create(
                execute_params.stream->parent(),
                execute_params.command_buffer_trace_stream,
                [&](se::Stream* stream) {
                  std::optional<tsl::profiler::ScopedAnnotation> annotation =
                      std::holds_alternative<RecordUpdate>(record_action)
                          ? GetInstructionAnnotation(profile_annotation())
                          : std::nullopt;
                  ExecuteParams record_execute_params = execute_params;
                  record_execute_params.launch_ordering = nullptr;
                  return RunCollective(record_execute_params, clique_key,
                                       *stream, comm);
                }));
        return absl::OkStatus();
      }));

  ABSL_RETURN_IF_ERROR(nested_cmd->SetPriority(se::StreamPriority::Highest));

  if (auto* create = std::get_if<RecordCreate>(&record_action)) {
    return command_buffer->CreateChildCommand(*nested_cmd,
                                              create->dependencies);
  }
  if (auto* update = std::get_if<RecordUpdate>(&record_action)) {
    ABSL_RETURN_IF_ERROR(
        command_buffer->UpdateChildCommand(update->command, *nested_cmd));
    return update->command;
  }
  return Internal("Invalid record action");
}

Thunk::BufferUses CollectiveThunk::buffer_uses() const {
  BufferUses uses;
  uses.reserve(buffers_.size() * 2);
  for (const Buffer& buffer : buffers_) {
    uses.push_back(BufferUse::Read(buffer.source_buffer.slice,
                                   buffer.source_buffer.shape));
    uses.push_back(BufferUse::Write(buffer.destination_buffer.slice,
                                    buffer.destination_buffer.shape));
  }
  return uses;
}

absl::StatusOr<GpuCliqueKey> CollectiveThunk::GetCliqueKey(
    const ExecuteParams& params) const {
  return GetGpuCliqueKey(*params.collective_params, config().replica_groups,
                         config().group_mode, communication_id_);
}

std::string CollectiveThunk::GetDeviceString(
    const CollectiveParams& collective_params) {
  GlobalDeviceId global_device_id = collective_params.global_device_id;
  LogicalDeviceId logical_id =
      collective_params.device_assn->LogicalIdForDevice(global_device_id)
          .value();
  return absl::StrFormat("(r%d, p%d) : GlobalID %d, ord %d",
                         logical_id.replica_id, logical_id.computation_id,
                         global_device_id.value(),
                         collective_params.local_device_id.value());
}

absl::Status IsValidOperand(Shape shape, Thunk::Kind reduction_op) {
  if (!shape.IsArray()) {
    return absl::AbortedError(
        absl::StrFormat("input is not a dense array: %s",
                        shape.ToString(/*print_layout=*/true)));
  }
  if (!IsTypeSupportedBy(shape.element_type(), reduction_op)) {
    return absl::AbortedError(absl::StrFormat(
        "element type %s not supported by NCCL",
        primitive_util::LowercasePrimitiveTypeName(shape.element_type())));
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> CollectiveThunk::CommSupportsLaunchCompletion(
    const ExecuteParams& params, absl::Span<const Buffer> buffers) const {
  if (absl::c_none_of(buffers,
                      [](const Buffer& b) { return b.element_count > 0; })) {
    return false;
  }
  ABSL_ASSIGN_OR_RETURN(GpuCliqueKey clique_key, GetCliqueKey(params));
  ABSL_ASSIGN_OR_RETURN(Communicator * comm,
                   params.collective_cliques->GetComm(
                       clique_key, params.collective_params->global_device_id));
  auto* gpu_comm = absl::down_cast<GpuCommunicator*>(comm);
  ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm->NumRanks());
  return num_ranks > 1 && gpu_comm->SupportsLaunchCompletion();
}

// The event must record after the last launch of this thunk. The launch order
// inside one group is not the call order, so the event goes on one call that
// launches alone after the group of the other calls.
absl::Status LaunchInGroups(
    GpuCommunicator& comm, absl::Span<const DeviceBufferPair> buffers,
    absl::FunctionRef<absl::StatusOr<stream_executor::Event*>()>
        take_launch_event,
    absl::FunctionRef<absl::Status(int64_t, stream_executor::Event*)> launch) {
  std::optional<int64_t> alone;  // the call that runs alone, with the event
  auto others = [&]() -> absl::Status {
    for (int64_t i = 0; i < buffers.size(); ++i) {
      if (i != alone) {
        ABSL_RETURN_IF_ERROR(launch(i, nullptr));
      }
    }
    return absl::OkStatus();
  };
  if (buffers.empty()) {
    return comm.GroupExecute(others).Await();
  }
  auto by_size = [](const DeviceBufferPair& a, const DeviceBufferPair& b) {
    // Prefer non-zero-element buffers so `alone` never selects a zero-count
    // call that NCCL skips without recording a launch-completion event.
    if ((a.element_count > 0) != (b.element_count > 0)) {
      return a.element_count == 0;
    }
    return a.source_buffer.size() < b.source_buffer.size();
  };
  int64_t max_idx = absl::c_max_element(buffers, by_size) - buffers.begin();
  if (buffers[max_idx].element_count == 0) {
    return comm.GroupExecute(others).Await();
  }
  ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm.NumRanks());
  if (num_ranks <= 1 || !comm.SupportsLaunchCompletion()) {
    return comm.GroupExecute(others).Await();
  }
  ABSL_ASSIGN_OR_RETURN(stream_executor::Event * launch_event, take_launch_event());
  // No event, launch the group directly.
  if (launch_event == nullptr) {
    return comm.GroupExecute(others).Await();
  }
  alone = max_idx;
  // The other calls go first in their own group, skipped the alone call.
  if (buffers.size() > 1) {
    ABSL_RETURN_IF_ERROR(comm.GroupExecute(others).Await());
  }
  // The largest call goes alone.
  return comm.GroupExecute([&] { return launch(*alone, launch_event); })
      .Await();
}

}  // namespace xla::gpu
