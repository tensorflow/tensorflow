/* Copyright 2024 The OpenXLA Authors. All Rights Reserved.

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

#include "xla/backends/gpu/runtime/collective_broadcast_thunk.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/collective_thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/service/buffer_allocation.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/stream.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

CollectiveBroadcastThunk::CollectiveBroadcastThunk(ThunkInfo thunk_info,
                                                   CollectiveConfig config,
                                                   std::vector<Buffer> buffers,
                                                   int devices_per_host,
                                                   bool has_dynamic_root)
    : CollectiveThunk(Thunk::kCollectiveBroadcast, thunk_info,
                      std::move(buffers)),
      config_(config),
      per_device_cb_metadata_(devices_per_host),
      has_dynamic_root_(has_dynamic_root) {}

CollectiveBroadcastThunk::CollectiveBroadcastThunk(
    ThunkInfo thunk_info, const HloCollectiveBroadcastInstruction* instr,
    std::vector<Buffer> buffers, int devices_per_host, bool p2p_memcpy_enabled,
    bool has_dynamic_root)
    : CollectiveThunk(Thunk::kCollectiveBroadcast, thunk_info,
                      std::move(buffers)),
      config_(GetCollectiveConfig(instr, std::nullopt)),
      per_device_cb_metadata_(devices_per_host),
      has_dynamic_root_(has_dynamic_root) {}

/*static*/ absl::Status CollectiveBroadcastThunk::CheckImplementable(
    const HloInstruction* instr, int64_t replica_count,
    int64_t partition_count) {
  return absl::OkStatus();
}

/*static*/ CollectiveOpGroupMode CollectiveBroadcastThunk::GetGroupMode(
    const HloCollectiveBroadcastInstruction* inst) {
  return GetCollectiveConfig(inst, std::nullopt).group_mode;
}

absl::Status CollectiveBroadcastThunk::Initialize(
    const InitializeParams& params) {
  if (!has_dynamic_root_) {
    return absl::OkStatus();
  }
  se::StreamExecutor* executor = params.executor;
  return per_device_cb_metadata_.GetOrCreateAndInitialize(
      executor->device_ordinal(),
      [&](CollectiveBroadcastMetadata* cb_metadata) -> absl::Status {
        // The last buffer holds the runtime-selected root ranks (one S32 per
        // broadcast); all other buffers are the data being broadcast.
        cb_metadata->num_roots = buffers().size() - 1;
        ABSL_ASSIGN_OR_RETURN(std::unique_ptr<se::MemoryAllocation> alloc,
                         executor->HostMemoryAllocate(cb_metadata->num_roots *
                                                      sizeof(int32_t)));
        cb_metadata->bcast_roots = std::move(alloc);
        return absl::OkStatus();
      });
}

absl::StatusOr<std::unique_ptr<CollectiveBroadcastThunk>>
CollectiveBroadcastThunk::FromProto(
    ThunkInfo thunk_info, const CollectiveBroadcastThunkProto& thunk_proto,
    absl::Span<const BufferAllocation> buffer_allocations,
    int devices_per_host) {
  CollectiveConfig config =
      CollectiveConfig::FromProto(thunk_proto.collective_config());

  std::vector<CollectiveThunk::Buffer> buffers;
  buffers.reserve(thunk_proto.buffers_size());
  for (const CollectiveBufferProto& proto : thunk_proto.buffers()) {
    ABSL_ASSIGN_OR_RETURN(
        CollectiveThunk::Buffer buffer,
        CollectiveThunk::Buffer::FromProto(proto, buffer_allocations));
    buffers.push_back(buffer);
  }

  return std::make_unique<CollectiveBroadcastThunk>(
      std::move(thunk_info), config, std::move(buffers), devices_per_host,
      thunk_proto.has_dynamic_root());
}

absl::StatusOr<ThunkProto> CollectiveBroadcastThunk::ToProto() const {
  ThunkProto proto;
  *proto.mutable_thunk_info() = thunk_info().ToProto();

  CollectiveBroadcastThunkProto* thunk_proto =
      proto.mutable_collective_broadcast_thunk();

  for (const Buffer& buffer : buffers()) {
    ABSL_ASSIGN_OR_RETURN(*thunk_proto->add_buffers(), buffer.ToProto());
  }

  *thunk_proto->mutable_collective_config() = config_.ToProto();
  thunk_proto->set_has_dynamic_root(has_dynamic_root_);

  return proto;
}

absl::StatusOr<bool> CollectiveBroadcastThunk::SupportsLaunchCompletion(
    const ExecuteParams& params) const {
  CollectiveBroadcastMetadata* cb_metadata =
      per_device_cb_metadata_.Find(params.stream->parent()->device_ordinal());
  const int64_t num_broadcasts = (has_dynamic_root_ && cb_metadata)
                                     ? buffers().size() - 1
                                     : buffers().size();
  return CommSupportsLaunchCompletion(
      params, absl::MakeConstSpan(buffers()).subspan(0, num_broadcasts));
}

absl::Status CollectiveBroadcastThunk::RunCollective(
    const ExecuteParams& params, const GpuCliqueKey& clique_key,
    se::Stream& stream, Communicator& comm) {
  ABSL_ASSIGN_OR_RETURN(std::vector<DeviceBufferPair> device_buffers,
                   ConvertToDeviceBuffers(params.buffer_allocations, buffers(),
                                          config_.operand_element_type));
  CollectiveBroadcastMetadata* cb_metadata =
      per_device_cb_metadata_.Find(stream.parent()->device_ordinal());

  return ::xla::gpu::RunCollectiveBroadcast(
      device_buffers, stream, comm, cb_metadata, has_dynamic_root_,
      [&] { return params.TakeLaunchEvent(this, &stream); });
}

absl::Status RunCollectiveBroadcast(
    std::vector<DeviceBufferPair>& buffers, se::Stream& stream,
    Communicator& comm, CollectiveBroadcastMetadata* cb_metadata,
    bool has_dynamic_root,
    absl::FunctionRef<absl::StatusOr<se::Event*>()> take_launch_event) {
  if (has_dynamic_root && cb_metadata) {
    DeviceBufferPair& roots_device_buffer = buffers.back();
    CHECK(cb_metadata->bcast_roots != nullptr);
    ABSL_RETURN_IF_ERROR(stream.Memcpy(cb_metadata->bcast_roots->address().opaque(),
                                  roots_device_buffer.source_buffer,
                                  roots_device_buffer.source_buffer.size()));
    // Wait for the copies to complete.
    if (absl::Status blocked = stream.BlockHostUntilDone(); !blocked.ok()) {
      return absl::InternalError(
          absl::StrFormat("Failed to copy dynamic roots on stream %p: %s",
                          &stream, blocked.message()));
    }
  }
  // With a dynamic root, the last buffer only carries the per-broadcast root
  // ranks and must not itself be broadcast.
  const int64_t num_broadcasts =
      (has_dynamic_root && cb_metadata) ? buffers.size() - 1 : buffers.size();
  auto* gpu_comm = absl::down_cast<GpuCommunicator*>(&comm);
  return LaunchInGroups(
      *gpu_comm, absl::MakeConstSpan(buffers.data(), num_broadcasts),
      take_launch_event, [&](int64_t i, se::Event* event) -> absl::Status {
        const DeviceBufferPair& buffer = buffers[i];
        RankId root = RankId(0);  // the first id of the replica group
        // With a dynamic root the last buffer holds a root rank per broadcast.
        if (has_dynamic_root && cb_metadata) {
          int32_t* roots_ptr = reinterpret_cast<int32_t*>(
              cb_metadata->bcast_roots->address().opaque());
          root = RankId(roots_ptr[i]);
        }
        se::DeviceAddressBase src_addr = buffer.source_buffer;
        se::DeviceAddressBase dest_addr = buffer.destination_buffer;
        // Broadcast does not support RMA kernels currently.
        return gpu_comm->LaunchBroadcast(
            src_addr, dest_addr, buffer.element_type, buffer.element_count,
            root, GpuCollectives::On(stream, event), /*is_rma=*/false);
      });
}

}  // namespace xla::gpu
