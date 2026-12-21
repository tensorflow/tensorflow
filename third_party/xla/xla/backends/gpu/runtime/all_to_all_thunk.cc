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

#include "xla/backends/gpu/runtime/all_to_all_thunk.h"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"
#include "xla/backends/gpu/runtime/collective_cliques.h"
#include "xla/backends/gpu/runtime/collective_execution.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/collective_thunk.pb.h"
#include "xla/backends/gpu/runtime/per_device_state.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/rendezvous.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

AllToAllConfig GetAllToAllConfig(const HloAllToAllInstruction* instr) {
  AllToAllConfig config;
  config.config = GetCollectiveConfig(instr, std::nullopt);
  config.has_split_dimension = instr->split_dimension().has_value();
  return config;
}

// Contains the values that are passed between host threads with rendezvous.
struct BufferRendezvousValue {
  uint16_t rank;
  uint64_t buffer;
  se::Event* event;
};

struct AllToAllSendRecvBuffers {
  absl::InlinedVector<se::DeviceAddressBase, 4> send;
  absl::InlinedVector<se::DeviceAddressBase, 4> recv;
  size_t count;
};

absl::StatusOr<AllToAllSendRecvBuffers> BuildAllToAllSendRecvBuffers(
    bool has_split_dimension, absl::Span<const DeviceBufferPair> buffers,
    int32_t num_ranks) {
  AllToAllSendRecvBuffers result;
  if (has_split_dimension) {
    PrimitiveType element_type = buffers[0].element_type;
    int64_t element_count = buffers[0].element_count;
    TF_RET_CHECK(element_count % num_ranks == 0)
        << "Buffer element count must be an exact multiple of the number of "
           "participants";
    result.count = element_count / num_ranks;
    for (const DeviceBufferPair& buffer : buffers) {
      for (int peer = 0; peer < num_ranks; ++peer) {
        result.send.push_back(
            GpuCollectives::Slice(buffer.source_buffer, element_type,
                                  peer * result.count, result.count));
        result.recv.push_back(
            GpuCollectives::Slice(buffer.destination_buffer, element_type,
                                  peer * result.count, result.count));
      }
    }
  } else {
    result.count = buffers[0].element_count;
    for (const DeviceBufferPair& buffer : buffers) {
      result.send.push_back(buffer.source_buffer);
      result.recv.push_back(buffer.destination_buffer);
    }
  }
  return result;
}

}  // namespace

AllToAllThunk::AllToAllThunk(ThunkInfo thunk_info, const AllToAllConfig& config,
                             std::vector<CollectiveThunk::Buffer> buffers,
                             bool p2p_memcpy_enabled, int devices_per_host)
    : CollectiveThunk(Thunk::kAllToAll, thunk_info, std::move(buffers)),
      config_(config),
      p2p_memcpy_enabled_(p2p_memcpy_enabled),
      per_device_states_(devices_per_host) {
  CHECK_EQ(config_.config.operand_element_type.size(), this->buffers().size());
}

AllToAllThunk::AllToAllThunk(ThunkInfo thunk_info,
                             const HloAllToAllInstruction* instr,
                             std::vector<CollectiveThunk::Buffer> buffers,
                             bool p2p_memcpy_enabled, int devices_per_host)
    : CollectiveThunk(Thunk::kAllToAll, thunk_info, std::move(buffers)),
      config_(GetAllToAllConfig(instr)),
      p2p_memcpy_enabled_(p2p_memcpy_enabled),
      per_device_states_(devices_per_host) {
  CHECK_EQ(config_.config.operand_element_type.size(), this->buffers().size());
}

/*static*/ absl::Status AllToAllThunk::CheckImplementable(
    const HloAllToAllInstruction* instr, int64_t replica_count,
    int64_t partition_count) {
  auto status = [&instr]() -> absl::Status {
    std::optional<uint64_t> split_dim = instr->split_dimension();
    for (HloInstruction* operand : instr->operands()) {
      Shape shape = operand->shape();
      ABSL_RETURN_IF_ERROR(IsValidOperand(shape, Thunk::kAllToAll));
      if (split_dim &&
          !ShapeUtil::IsEffectivelyMostMajorDimension(shape, *split_dim)) {
        return absl::UnimplementedError(absl::Substitute(
            "all-to-all split dim $0 is not the most major in input shape $1",
            *split_dim, shape.ToString(/*print_layout=*/true)));
      }
    }
    return absl::OkStatus();
  };
  return AddOpDescription<AllToAllThunk>(status(), instr, replica_count,
                                         partition_count);
}

/*static*/ CollectiveOpGroupMode AllToAllThunk::GetGroupMode(
    const HloAllToAllInstruction* instr) {
  return GetAllToAllConfig(instr).config.group_mode;
}

absl::Status AllToAllThunk::Initialize(const InitializeParams& params) {
  CHECK_GT(params.local_device_count, 0);
  XLA_VLOG_DEVICE(5, params.executor->device_ordinal())
      << "Local device count : " << params.local_device_count;

  if (IsAllReplicasLocal(params.local_device_count,
                         config_.config.replica_groups,
                         config_.config.group_mode) &&
      p2p_memcpy_enabled_) {
    ABSL_ASSIGN_OR_RETURN(
        GpuCliqueKey clique_key,
        GetGpuCliqueKey(*params.collective_params, config().replica_groups,
                        config().group_mode, communication_id()));

    ABSL_ASSIGN_OR_RETURN(
        Communicator * comm,
        params.collective_cliques->GetComm(
            clique_key, params.collective_params->global_device_id));

    ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm->NumRanks());

    se::StreamExecutor* executor = params.executor;
    ABSL_ASSIGN_OR_RETURN(DeviceState * state, per_device_states_.GetOrCreate(
                                              executor->device_ordinal()));
    if (!state->receive_pointer_map) {
      ABSL_ASSIGN_OR_RETURN(
          state->receive_pointer_map,
          executor->HostMemoryAllocate(num_ranks * sizeof(uint64_t)));
    }
    if (!state->event) {
      ABSL_ASSIGN_OR_RETURN(state->event, executor->CreateEvent());
    }
    std::optional<RankId> rank =
        clique_key.rank(params.collective_params->global_device_id);
    size_t chunk_element_count = buffers()[0].element_count / num_ranks;
    ABSL_ASSIGN_OR_RETURN(
        std::vector<DeviceBufferPair> device_buffers,
        ConvertToDeviceBuffers(params.buffer_allocations, buffers(),
                               config_.config.operand_element_type));
    if (config_.has_split_dimension) {
      CHECK_EQ(device_buffers.size(), 1);
    }
    for (int peer = 0; peer < num_ranks; ++peer) {
      BufferRendezvousValue buffer_rendezvous_value;
      buffer_rendezvous_value.rank = rank.value().value();
      buffer_rendezvous_value.event = state->event.get();
      int buffer_idx = (rank.value().value() + peer) % num_ranks;
      if (config_.has_split_dimension) {
        buffer_rendezvous_value.buffer = reinterpret_cast<uint64_t>(
            GpuCollectives::Slice(
                se::DeviceAddressBase(device_buffers[0].destination_buffer),
                device_buffers[0].element_type,
                buffer_idx * chunk_element_count, chunk_element_count)
                .opaque());
      } else {
        buffer_rendezvous_value.buffer = reinterpret_cast<uint64_t>(
            device_buffers[buffer_idx].destination_buffer.opaque());
      }
      ABSL_ASSIGN_OR_RETURN(
          std::shared_ptr<std::vector<BufferRendezvousValue>>
              rendezvous_results,
          Rendezvous<std::vector<BufferRendezvousValue>>(
              /*name=*/"memcpy all-to-all address population",
              /*key=*/clique_key,
              /*value=*/buffer_rendezvous_value,
              /*num_threads=*/num_ranks,
              [num_ranks](
                  absl::Span<const BufferRendezvousValue* const> values) {
                std::vector<BufferRendezvousValue> values_copy(num_ranks);
                for (const auto& value : values) {
                  values_copy.at(value->rank) = *value;
                }
                return values_copy;
              }));
      int peer_buffer_idx =
          (rank.value().value() - peer + num_ranks) % num_ranks;
      uint64_t* recv_ptr = reinterpret_cast<uint64_t*>(
          state->receive_pointer_map->address().opaque());
      recv_ptr[config_.has_split_dimension ? peer_buffer_idx : peer] =
          (*rendezvous_results)[peer_buffer_idx].buffer;
      if (peer == 0 && state->events.empty()) {
        state->events.reserve(num_ranks);
        for (const BufferRendezvousValue& result : *rendezvous_results) {
          state->events.push_back(result.event);
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<bool> AllToAllThunk::SupportsLaunchCompletion(
    const ExecuteParams& params) const {
  // Split CollectiveGroupThunk groups only on rank-uniform conditions; tuple
  // all-to-all pointer contiguity can vary across ranks and cause group
  // boundary mismatches. RMA/Copy-Engine collectives do not record launch
  // events.
  if (buffers().empty() || !config_.has_split_dimension ||
      buffers().size() != 1 || buffers()[0].IsRMA() ||
      buffers()[0].element_count == 0) {
    return false;
  }
  if (p2p_memcpy_enabled_ && params.collective_params->local_device_count > 0 &&
      IsAllReplicasLocal(params.collective_params->local_device_count,
                         config_.config.replica_groups,
                         config_.config.group_mode)) {
    return false;
  }
  ABSL_ASSIGN_OR_RETURN(GpuCliqueKey clique_key, GetCliqueKey(params));
  ABSL_ASSIGN_OR_RETURN(Communicator * comm,
                   params.collective_cliques->GetComm(
                       clique_key, params.collective_params->global_device_id));
  auto* gpu_comm = absl::down_cast<GpuCommunicator*>(comm);
  ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm->NumRanks());
  if (num_ranks <= 1 || buffers()[0].element_count % num_ranks != 0) {
    return false;
  }
  return gpu_comm->SupportsLaunchCompletion();
}

absl::Status AllToAllThunk::RunCollective(const ExecuteParams& params,
                                          const GpuCliqueKey& clique_key,
                                          se::Stream& stream,
                                          Communicator& comm) {
  ABSL_ASSIGN_OR_RETURN(std::vector<DeviceBufferPair> device_buffers,
                   ConvertToDeviceBuffers(params.buffer_allocations, buffers(),
                                          config_.config.operand_element_type));

  if (p2p_memcpy_enabled_ && params.collective_params->local_device_count > 0 &&
      IsAllReplicasLocal(params.collective_params->local_device_count,
                         config_.config.replica_groups,
                         config_.config.group_mode)) {
    DeviceState* state =
        per_device_states_.Find(stream.parent()->device_ordinal());
    TF_RET_CHECK(state != nullptr);
    uint64_t* receive_pointer_map = reinterpret_cast<uint64_t*>(
        state->receive_pointer_map->address().opaque());
    std::optional<RankId> rank =
        clique_key.rank(params.collective_params->global_device_id);
    return xla::gpu::RunMemCpyAllToAll(config_.has_split_dimension,
                                       device_buffers, stream, comm,
                                       receive_pointer_map, clique_key, *rank,
                                       state->event.get(), state->events);
  }
  return xla::gpu::RunAllToAll(
      config_.has_split_dimension, device_buffers, stream, comm,
      [&] { return params.TakeLaunchEvent(this, &stream); });
}

absl::StatusOr<std::unique_ptr<AllToAllThunk>> AllToAllThunk::FromProto(
    ThunkInfo thunk_info, const AllToAllThunkProto& thunk_proto,
    absl::Span<const BufferAllocation> buffer_allocations,
    int devices_per_host) {
  std::vector<CollectiveThunk::Buffer> buffers;
  buffers.reserve(thunk_proto.buffers_size());
  for (const CollectiveBufferProto& proto : thunk_proto.buffers()) {
    ABSL_ASSIGN_OR_RETURN(
        CollectiveThunk::Buffer buffer,
        CollectiveThunk::Buffer::FromProto(proto, buffer_allocations));
    buffers.push_back(buffer);
  }

  CollectiveConfig config =
      CollectiveConfig::FromProto(thunk_proto.collective_config());

  return std::make_unique<AllToAllThunk>(
      std::move(thunk_info),
      AllToAllConfig{config, thunk_proto.has_split_dimension()}, buffers,
      thunk_proto.p2p_memcpy_enabled(), devices_per_host);
}

absl::StatusOr<ThunkProto> AllToAllThunk::ToProto() const {
  ThunkProto proto;
  *proto.mutable_thunk_info() = thunk_info().ToProto();

  AllToAllThunkProto* thunk_proto = proto.mutable_all_to_all_thunk();

  for (const Buffer& buffer : buffers()) {
    ABSL_ASSIGN_OR_RETURN(*thunk_proto->add_buffers(), buffer.ToProto());
  }

  *thunk_proto->mutable_collective_config() = config_.config.ToProto();

  thunk_proto->set_has_split_dimension(has_split_dimension());
  thunk_proto->set_p2p_memcpy_enabled(p2p_memcpy_enabled_);

  return proto;
}

absl::Status RunAllToAll(
    bool has_split_dimension, std::vector<DeviceBufferPair>& buffers,
    se::Stream& stream, Communicator& comm,
    absl::FunctionRef<absl::StatusOr<se::Event*>()> take_launch_event) {
  int device_ordinal = stream.parent()->device_ordinal();
  XLA_VLOG_DEVICE(3, device_ordinal)
      << "Performing all-to-all, has_split_dimension: " << has_split_dimension;

  ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm.NumRanks());

  PrimitiveType element_type = buffers[0].element_type;
  int64_t element_count = buffers[0].element_count;

  // All buffers must have the same element type and count.
  bool all_buffers_match = absl::c_all_of(buffers, [&](const auto& buffer) {
    return buffer.element_type == element_type &&
           buffer.element_count == element_count;
  });

  if (!all_buffers_match) {
    return InvalidArgument(
        "All buffers must have the same element type and count");
  }

  // AllToAll can operate in two modes. Either it specifies a split dimension,
  // in which case inputs are split and outputs concatenated in that dimension
  // (here, we only support dimension 0), or it takes a list of inputs
  // and produces a tuple of outputs.
  ABSL_ASSIGN_OR_RETURN(
      AllToAllSendRecvBuffers send_recv,
      BuildAllToAllSendRecvBuffers(has_split_dimension, buffers, num_ranks));

  bool is_rma = absl::c_all_of(
      buffers, [](const DeviceBufferPair& buffer) { return buffer.IsRMA(); });

  auto* gpu_comm = absl::down_cast<GpuCommunicator*>(&comm);
  // An event without a launch that records it must not be taken.
  // RMA/Copy-Engine, single-rank, and zero-element collectives do not record
  // launch-completion events.
  se::Event* launch_event = nullptr;
  if (!is_rma && num_ranks > 1 && send_recv.count > 0 &&
      gpu_comm->AllToAllSupportsLaunchCompletion(send_recv.send,
                                                 send_recv.recv)) {
    ABSL_ASSIGN_OR_RETURN(launch_event, take_launch_event());
  }
  auto future = gpu_comm->GroupExecute([&]() -> absl::Status {
    return gpu_comm->LaunchAllToAll(
        std::move(send_recv.send), std::move(send_recv.recv), element_type,
        send_recv.count, GpuCollectives::On(stream, launch_event), is_rma);
  });
  ABSL_RETURN_IF_ERROR(future.Await());

  return absl::OkStatus();
}

// Syncs the execution progress across all devices.
absl::Status SyncProgress(absl::string_view name,
                          const GpuCliqueKey& clique_key, RankId rank,
                          int64_t num_ranks, se::Stream& stream,
                          se::Event* event,
                          absl::Span<se::Event* const> events) {
  // Record event for this device.
  ABSL_RETURN_IF_ERROR(stream.RecordEvent(event));

  // Rendezvous to make sure that all devices have called RecordEvent before any
  // device calls WaitFor on another stream.
  std::string finish_rendezvous_key =
      absl::StrFormat("finish %s for rank %d, clique %s", name, rank.value(),
                      clique_key.ToString());
  ABSL_RETURN_IF_ERROR(Rendezvous(/*name=*/finish_rendezvous_key,
                             /*key=*/clique_key,
                             /*num_threads=*/num_ranks));

  // Wait for all devices to reach the corresponding events.
  for (se::Event* e : events) {
    ABSL_RETURN_IF_ERROR(stream.WaitFor(e));
  }
  return absl::OkStatus();
}

absl::Status RunMemCpyAllToAll(bool has_split_dimension,
                               std::vector<DeviceBufferPair>& buffers,
                               se::Stream& stream, Communicator& comm,
                               uint64_t receive_pointer_map[],
                               const GpuCliqueKey& clique_key, RankId rank,
                               se::Event* event,
                               absl::Span<se::Event* const> events) {
  int device_ordinal = stream.parent()->device_ordinal();
  XLA_VLOG_DEVICE(3, device_ordinal) << "Performing mem-copy-all-to-all";
  ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm.NumRanks());
  ABSL_RETURN_IF_ERROR(SyncProgress("before memcpy all-to-all", clique_key, rank,
                               num_ranks, stream, event, events));

  // AllToAll can operate in two modes. Either it specifies a split dimension,
  // in which case inputs are split and outputs concatenated in that dimension
  // (here, we only support dimension 0), or it takes a list of inputs
  // and produces a tuple of outputs.
  if (has_split_dimension) {
    for (DeviceBufferPair& buffer : buffers) {
      TF_RET_CHECK(buffer.element_count % num_ranks == 0)
          << "Buffer was not an exact multiple of the number of participants.";
      size_t chunk_element_count = buffer.element_count / num_ranks;

      for (int peer = 0; peer < num_ranks; ++peer) {
        se::DeviceAddressBase send_slice = GpuCollectives::Slice(
            buffer.source_buffer, buffer.element_type,
            peer * chunk_element_count, chunk_element_count);
        se::DeviceAddressBase dst_addr =
            se::DeviceAddressBase((void*)receive_pointer_map[peer]);
        ABSL_RETURN_IF_ERROR(
            stream.MemcpyD2D(&dst_addr, send_slice, send_slice.size()));
      }
    }
  } else {
    TF_RET_CHECK(buffers.size() == num_ranks)
        << "Number of inputs didn't match the number of participants.";

    for (int peer = 0; peer < num_ranks; ++peer) {
      // receive_pointer_map[peer] is the output buffer that rank
      // `rank - peer` keeps for this rank (see Initialize), so it receives
      // input `rank - peer`.
      auto buffer_idx = (rank.value() - peer + num_ranks) % num_ranks;
      se::DeviceAddressBase dst_addr =
          se::DeviceAddressBase((void*)receive_pointer_map[peer]);
      ABSL_RETURN_IF_ERROR(
          stream.MemcpyD2D(&dst_addr, buffers[buffer_idx].source_buffer,
                           buffers[buffer_idx].source_buffer.size()));
    }
  }

  ABSL_RETURN_IF_ERROR(SyncProgress("after memcpy all-to-all", clique_key, rank,
                               num_ranks, stream, event, events));

  return absl::OkStatus();
}

}  // namespace gpu
}  // namespace xla
