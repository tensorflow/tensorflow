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

#include "xla/backends/gpu/runtime/ragged_all_to_all_thunk.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/collectives/gxl_communicator.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/ici_bandwidth.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"
#include "xla/backends/gpu/runtime/annotation.h"
#include "xla/backends/gpu/runtime/collective_clique_requests.h"
#include "xla/backends/gpu/runtime/collective_cliques.h"
#include "xla/backends/gpu/runtime/collective_memory.h"
#include "xla/backends/gpu/runtime/collective_memory_requests.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/collective_thunk.pb.h"
#include "xla/backends/gpu/runtime/command_state.h"
#include "xla/backends/gpu/runtime/multi_gpu_barrier.h"
#include "xla/backends/gpu/runtime/ragged_all_to_all.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/core/collectives/symmetric_memory.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/primitive_util.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/rendezvous.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/gpu/multi_gpu_barrier_kernel.h"
#include "xla/stream_executor/gpu/ragged_all_to_all_device_kernel.h"
#include "xla/stream_executor/gpu/ragged_all_to_all_kernel.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/memory_allocator.h"
#include "xla/stream_executor/memory_space.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/trace_command_buffer_factory.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/profiler/lib/scoped_annotation.h"

namespace xla {
namespace gpu {
namespace {

// Per-element cost weights for the LSA copy loop's CTA scheduling. The
// kernel does a cost-weighted range partition using these two weights:
//
//   local_write_cost  = kLocalCopyCost
//   remote_write_cost = kLocalCopyCost * (hbm_bw / (active_links *
//   per_link_bw))
//                                      * fabric_cost_weight
//
// The bare bandwidth ratio assumes the fabric runs at peak and ignores
// local-write overheads (coalescing, SM dispatch) that compress the
// *effective* cost ratio seen by CTA scheduling. `fabric_cost_weight` is
// an empirical scalar applied to that ratio: higher value => higher
// remote-write cost => more CTAs assigned to remote work. The default
// 0.22 was fitted on GB200. The flag
// xla_gpu_experimental_ragged_all_to_all_fabric_cost_weight overrides it.
// When no per-link bandwidth model is available, both weights are equal,
// giving an unweighted byte-balanced partition.

inline constexpr float kDefaultFabricCostWeight = 0.22f;

struct RaggedAllToAllCostWeights {
  int32_t local_write_cost;
  int32_t remote_write_cost;
};

RaggedAllToAllCostWeights RaggedAllToAllComputeCostWeights(
    const se::DeviceDescription& desc, float fabric_cost_weight) {
  const int32_t local_cost = static_cast<int32_t>(se::gpu::kLocalCopyCost);
  const int64_t active_links = desc.device_interconnect_info().active_links;
  const absl::StatusOr<double> per_link_gbps = GetIciBandwidthPerLaneGbps(desc);
  if (active_links <= 0 || !per_link_gbps.ok() || *per_link_gbps <= 0.0) {
    return {local_cost, local_cost};
  }
  const double per_link_bytes_per_sec = *per_link_gbps * 1e9;
  const int64_t hbm_bytes_per_sec = desc.memory_bandwidth();
  const float weight = (fabric_cost_weight > 0.0f && fabric_cost_weight <= 1.0f)
                           ? fabric_cost_weight
                           : kDefaultFabricCostWeight;
  const double fabric_bytes_per_sec =
      static_cast<double>(active_links) * per_link_bytes_per_sec;
  const double peak_ratio =
      static_cast<double>(hbm_bytes_per_sec) / fabric_bytes_per_sec;
  const int64_t remote_cost = static_cast<int64_t>(std::llround(
      static_cast<double>(se::gpu::kLocalCopyCost) * peak_ratio * weight));
  return {local_cost, static_cast<int32_t>(std::max<int64_t>(
                          se::gpu::kLocalCopyCost, remote_cost))};
}

// RaggedAllToAll has 4 operands with ragged tensor metadata: input_offsets,
// send_sizes, output_offsets, and recv_sizes.
constexpr int64_t kNumRaggedMetadataOperands = 4;

struct RaggedAllToAllCommandState : CommandState {
  struct RecordedNodes {
    const se::CommandBuffer::Command* pre_barrier = nullptr;
    const se::CommandBuffer::Command* kernel = nullptr;
  };
  // Maps the final (post-barrier) command node returned by Record(Create) to
  // the preceding pre-barrier and RaggedAllToAll kernel launch nodes.
  absl::flat_hash_map<const se::CommandBuffer::Command*, RecordedNodes>
      recorded_nodes;
};

int64_t BarrierSignalBufferBytes() {
  return se::gpu::MultiGpuBarrierKernel::kMaxPeers * sizeof(uint32_t);
}

absl::Status ZeroBarrierSignalBuffers(
    se::Stream& stream, se::DeviceAddressBase barrier_signal_buffer,
    se::DeviceAddressBase barrier_signal_value) {
  ABSL_RETURN_IF_ERROR(
      stream.MemZero(&barrier_signal_buffer, barrier_signal_buffer.size()));
  ABSL_RETURN_IF_ERROR(
      stream.MemZero(&barrier_signal_value, barrier_signal_value.size()));
  return stream.BlockHostUntilDone();
}

absl::StatusOr<std::shared_ptr<std::vector<RaggedAllToAllRendezvousValue>>>
RendezvousRaggedAllToAllBuffers(
    int device_ordinal, RankId rank, const GpuCliqueKey& clique_key,
    absl::Span<DeviceBufferPair const> device_buffers,
    const se::DeviceAddressBase& barrier_signal_buffer) {
  const se::DeviceAddressBase& output_buffer =
      device_buffers[1].destination_buffer;
  return RendezvousResources(device_ordinal, rank, clique_key, output_buffer,
                             barrier_signal_buffer);
}

RaggedAllToAllConfig GetRaggedAllToAllConfig(
    const HloRaggedAllToAllInstruction* instr) {
  RaggedAllToAllConfig config;
  config.config = GetCollectiveConfig(instr, std::nullopt);

  const Shape& input_size_shape = instr->operand(2)->shape();
  config.num_total_updates = input_size_shape.dimensions(0);
  config.num_input_rows = instr->operand(0)->shape().dimensions(0);
  config.num_row_elements =
      ShapeUtil::ElementsIn(instr->shape()) / instr->shape().dimensions(0);

  const DebugOptions& debug_options =
      instr->GetModule()->config().debug_options();
  const RaggedAllToAllImplSelection selection =
      ResolveRaggedAllToAllImpl(debug_options);
  config.one_shot_kernel_enabled = selection.one_shot_kernel;
  config.use_multi_gpu_barrier_with_nccl_in_one_shot_kernel =
      selection.barrier_with_nccl;
  config.use_device_kernel = selection.use_device_kernel;
  config.fabric_cost_weight =
      debug_options.xla_gpu_experimental_ragged_all_to_all_fabric_cost_weight();
  config.allow_fallback_to_nccl = selection.allow_nccl_fallback;
  config.enable_gxl = selection.enable_gxl;
  config.collectives_mode = selection.collectives_mode;
  if (selection.force_symmetric_buffer) {
    config.config.use_symmetric_buffer = true;
  }

  int64_t fast_interconnect_slice_size_override =
      instr->GetModule()
          ->config()
          .debug_options()
          .xla_gpu_unsupported_override_fast_interconnect_slice_size();

  // proto3 doesn't distinguish between unset and zero, so we do the
  // check here.
  if (fast_interconnect_slice_size_override > 0) {
    config.fast_interconnect_slice_size_override =
        fast_interconnect_slice_size_override;
  }

  return config;
}

// Loads the offsets and sizes of the input and output ragged tensors from
// device memory.
//
// The parameter `ragged_metadata_allocs` is a vector of pointers to the buffers
// in the host memory allocated by StreamExecutor to copy data from the device
// memory.
absl::Status LoadRaggedTensorMetadata(
    se::Stream& stream, absl::Span<DeviceBufferPair const> buffers,
    int64_t num_total_updates,
    absl::Span<int64_t* const> ragged_metadata_allocs) {
  const uint64_t metadata_bytes =
      static_cast<uint64_t>(num_total_updates) * sizeof(int64_t);
  for (int64_t i = 0; i < kNumRaggedMetadataOperands; ++i) {
    const se::DeviceAddressBase& metadata_buffer = buffers[i + 2].source_buffer;
    TF_RET_CHECK(metadata_buffer.size() >= metadata_bytes)
        << "RaggedAllToAll metadata buffer " << i << " has "
        << metadata_buffer.size() << " bytes, expected at least "
        << metadata_bytes << " bytes";
    ABSL_RETURN_IF_ERROR(stream.Memcpy(ragged_metadata_allocs[i], metadata_buffer,
                                  metadata_bytes));
  }

  // Wait for the copies to complete.
  if (absl::Status blocked = stream.BlockHostUntilDone(); !blocked.ok()) {
    return absl::InternalError(absl::StrFormat(
        "Failed to complete all kernels launched on stream %p: %s", &stream,
        blocked.message()));
  }

  return absl::OkStatus();
}

// Runs AllToAll on a buffer that contains ragged tensor metadata.
absl::Status RunAllToAllOnIndexBuffer(
    const se::DeviceAddressBase& source_buffer, int64_t num_updates_per_replica,
    const se::DeviceAddressBase& destination_buffer, PrimitiveType element_type,
    se::Stream& stream, Communicator& comm) {
  ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm.NumRanks());
  auto* gpu_comm = absl::down_cast<GpuCommunicator*>(&comm);

  Future<> future = gpu_comm->GroupExecute([&]() -> absl::Status {
    for (int peer = 0; peer < num_ranks; ++peer) {
      int64_t offset = peer * num_updates_per_replica;
      se::DeviceAddressBase send_slice =
          GpuCollectives::Slice(source_buffer, element_type, offset,
                                /*count=*/num_updates_per_replica);
      se::DeviceAddressBase recv_slice =
          GpuCollectives::Slice(destination_buffer, element_type, offset,
                                /*count=*/num_updates_per_replica);
      ABSL_RETURN_IF_ERROR(gpu_comm->LaunchSend(send_slice, element_type,
                                           /*count=*/num_updates_per_replica,
                                           RankId(peer),
                                           GpuCollectives::On(stream)));
      ABSL_RETURN_IF_ERROR(gpu_comm->LaunchRecv(recv_slice, element_type,
                                           /*count=*/num_updates_per_replica,
                                           RankId(peer),
                                           GpuCollectives::On(stream)));
    }
    return absl::OkStatus();
  });
  ABSL_RETURN_IF_ERROR(future.Await());
  return stream.BlockHostUntilDone();
}

// Helper to launch the MultiGpuBarrierKernel.
absl::Status LaunchMultiGpuBarrier(
    se::Stream* stream, RankId rank, int64_t num_ranks,
    const std::vector<RaggedAllToAllRendezvousValue>& participants,
    se::DeviceAddressBase local_barrier_signal_value) {
  std::vector<se::DeviceAddressBase> barrier_peer_addresses;
  barrier_peer_addresses.reserve(participants.size());
  for (const auto& participant : participants) {
    barrier_peer_addresses.push_back(participant.barrier_signal_buffer);
  }
  return xla::gpu::LaunchMultiGpuBarrier(stream, num_ranks, rank,
                                         std::move(barrier_peer_addresses),
                                         local_barrier_signal_value);
}

absl::Status CheckRaggedAllToAllBounds(
    se::Stream& stream, int64_t num_total_updates, int64_t num_row_elements,
    const SymmetricMemory* output_sym_mem, size_t output_sym_offset,
    absl::Span<DeviceBufferPair const> buffers) {
  int device_ordinal = stream.parent()->device_ordinal();
  se::StreamExecutor* stream_executor = stream.parent();

  ABSL_RETURN_IF_ERROR(stream.BlockHostUntilDone());

  se::DeviceAddressBase input_buffer = buffers[0].source_buffer;
  PrimitiveType element_type = buffers[0].element_type;

  // Fetch buffers
  size_t copy_bytes = num_total_updates * sizeof(int64_t);
  se::DeviceAddressBase input_offsets_buffer = buffers[2].source_buffer;
  se::DeviceAddressBase send_sizes_buffer = buffers[3].source_buffer;
  se::DeviceAddressBase output_offsets_buffer = buffers[4].source_buffer;
  se::DeviceAddressBase recv_sizes_buffer = buffers[5].source_buffer;

  std::vector<int64_t> input_offsets_host(num_total_updates);
  std::vector<int64_t> send_sizes_host(num_total_updates);
  std::vector<int64_t> output_offsets_host(num_total_updates);
  std::vector<int64_t> recv_sizes_host(num_total_updates);

  ABSL_RETURN_IF_ERROR(stream_executor->SynchronousMemcpyD2H(
      input_offsets_buffer, copy_bytes, input_offsets_host.data()));

  ABSL_RETURN_IF_ERROR(stream_executor->SynchronousMemcpyD2H(
      send_sizes_buffer, copy_bytes, send_sizes_host.data()));

  ABSL_RETURN_IF_ERROR(stream_executor->SynchronousMemcpyD2H(
      output_offsets_buffer, copy_bytes, output_offsets_host.data()));

  ABSL_RETURN_IF_ERROR(stream_executor->SynchronousMemcpyD2H(
      recv_sizes_buffer, copy_bytes, recv_sizes_host.data()));

  int64_t max_read_index = 0;
  int64_t max_write_index = 0;
  int64_t total_recv_elements = 0;
  for (size_t i = 0; i < num_total_updates; ++i) {
    int64_t in_offset = input_offsets_host[i];
    int64_t out_offset = output_offsets_host[i];
    int64_t send_sz = send_sizes_host[i];
    int64_t recv_sz = recv_sizes_host[i];

    TF_RET_CHECK(in_offset >= 0 && out_offset >= 0)
        << "RaggedAllToAll: Negative offsets detected! (in_offset=" << in_offset
        << ", out_offset=" << out_offset << ", index=" << i << ")";

    TF_RET_CHECK(send_sz >= 0 && recv_sz >= 0)
        << "RaggedAllToAll: Negative sizes detected! (send_sz=" << send_sz
        << ", recv_sz=" << recv_sz << ", index=" << i << ")";

    max_read_index = std::max(max_read_index, in_offset + send_sz);
    max_write_index = std::max(max_write_index, out_offset + send_sz);
    total_recv_elements += recv_sz;
  }

  size_t element_width = primitive_util::ByteWidth(element_type);

  size_t max_read_bytes =
      static_cast<size_t>(max_read_index) * num_row_elements * element_width;

  size_t max_write_bytes =
      static_cast<size_t>(max_write_index) * num_row_elements * element_width;

  size_t min_expected_recv_bytes = static_cast<size_t>(total_recv_elements) *
                                   num_row_elements * element_width;

  size_t actual_input_size = input_buffer.size();
  se::DeviceAddressBase output_buffer = buffers[1].destination_buffer;
  size_t actual_output_size = output_buffer.size();
  size_t sym_mem_size = output_sym_mem->addr().size();

  // Check Out-of-Bounds Reads
  TF_RET_CHECK(max_read_bytes <= actual_input_size)
      << "RaggedAllToAll: READ violation detected! "
      << "Input read requires " << max_read_bytes
      << " bytes, but the input buffer is only " << actual_input_size
      << " bytes. Kernel launch aborted to prevent "
         "CUDA_ERROR_ILLEGAL_ADDRESS.";

  // Check Out-of-Bounds Writes against both the destination buffer slice and
  // the enclosing symmetric memory window.
  TF_RET_CHECK(max_write_bytes <= actual_output_size &&
               output_sym_offset <= sym_mem_size &&
               max_write_bytes <= sym_mem_size - output_sym_offset)
      << "RaggedAllToAll: WRITE violation detected! "
      << "Output writes require " << max_write_bytes
      << " bytes at symmetric window offset " << output_sym_offset
      << ", but the destination buffer is " << actual_output_size
      << " bytes and the symmetric memory window is " << sym_mem_size
      << " bytes. Kernel launch aborted to prevent "
         "CUDA_ERROR_ILLEGAL_ADDRESS.";

  // Check recv_sizes
  TF_RET_CHECK(min_expected_recv_bytes <= actual_output_size)
      << "RaggedAllToAll RECV size sanity check failed! "
      << "The user's recv_sizes tensor expects to receive a total of "
      << min_expected_recv_bytes
      << " bytes, but the local output buffer is only " << actual_output_size
      << " bytes. Downstream ops will overflow.";

  XLA_VLOG_DEVICE(5, device_ordinal)
      << "RaggedAllToAll: Bounds check passed. "
      << "max_read_bytes/actual_input_size: " << max_read_bytes << "/"
      << actual_input_size
      << ",  max_write_bytes/actual_output_size: " << max_write_bytes << "/"
      << actual_output_size << ",  min_expected_recv_bytes/actual_output_size: "
      << min_expected_recv_bytes << "/" << actual_output_size;

  return absl::OkStatus();
}

// Executes a RaggedAllToAll collective operation using communicator host-side
// API (Send/Recv or Put/Signal).
//
// The downside if this implementation that it requires host to block the device
// stream, copy ragged metadata to host, and then perform several host-side
// collective operations.
//
// This implementation can be used as a reference implementation for testing or
// debugging, but should not be used in production, because of slow performance
// and potential hang issues.
//
// Consider using other optimization and implementations of RaggedAllToAll, like
// one-shot kernel and multi-host decomposer.
//
// Arguments:
//  - ragged_metadata_allocs: Host-side pointers used to exchange row sizes
//    between ranks before the main data transfer.
//  - output_offsets_device_buffer: Device buffer where the calculated
//    destination offsets will be written.
absl::Status RunNcclFallbackRaggedAllToAll(
    int64_t ragged_row_element_size, int64_t num_total_updates,
    const std::vector<DeviceBufferPair>& original_buffers, se::Stream& stream,
    Communicator& comm, absl::Span<int64_t* const> ragged_metadata_allocs,
    const se::DeviceAddressBase& output_offsets_device_buffer,
    CollectiveThunk::CollectivesMode collectives_mode,
    SymmetricMemory* output_symmetric_memory, size_t output_base_offset,
    int64_t rank) {
  int device_ordinal = stream.parent()->device_ordinal();
  XLA_VLOG_DEVICE(3, device_ordinal)
      << "Performing NCCL fallback ragged-all-to-all from device ordinal: "
      << device_ordinal;
  ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm.NumRanks());

  auto* gpu_comm = absl::down_cast<GpuCommunicator*>(&comm);

  std::vector<DeviceBufferPair> buffers = original_buffers;

  int64_t num_updates_per_replica = num_total_updates / num_ranks;

  bool use_put_path =
      collectives_mode == DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY &&
      output_symmetric_memory != nullptr;

  if (!use_put_path) {
    // `output_offsets` of the RaggedAllToAll instruction are sharded in a way,
    // that `output_offset[i]` is an offset in the i-th peer output buffer. To
    // make it work for NCCL model with send/recv, we need to know offsets in
    // the local output buffer. To get the correct offsets we perform an
    // AllToAll on the output_offsets buffer.
    DeviceBufferPair& output_offsets_buffer_pair = buffers[4];
    ABSL_RETURN_IF_ERROR(RunAllToAllOnIndexBuffer(
        output_offsets_buffer_pair.source_buffer, num_updates_per_replica,
        output_offsets_device_buffer, output_offsets_buffer_pair.element_type,
        stream, comm));
    output_offsets_buffer_pair.source_buffer = output_offsets_device_buffer;
  }

  ABSL_RETURN_IF_ERROR(LoadRaggedTensorMetadata(stream, buffers, num_total_updates,
                                           ragged_metadata_allocs));

  const int64_t* input_offsets = ragged_metadata_allocs[0];
  const int64_t* send_sizes = ragged_metadata_allocs[1];
  const int64_t* output_offsets = ragged_metadata_allocs[2];
  const int64_t* recv_sizes = ragged_metadata_allocs[3];

  if (use_put_path) {
    XLA_VLOG_DEVICE(3, device_ordinal)
        << "RunFallbackNcclRaggedAllToAll: using Put+Signal path";
    PrimitiveType element_type = buffers[0].element_type;
    int64_t element_byte_width = primitive_util::ByteWidth(element_type);
    se::DeviceAddressBase input_buffer = buffers[0].source_buffer;

    // WaitSignal observes puts sent by `peer` to this rank, so its op_cnt must
    // be the number of nonzero receives expected from that peer.
    std::vector<int> puts_from_peer(num_ranks, 0);
    for (int peer = 0; peer < num_ranks; ++peer) {
      for (int64_t i = 0; i < num_updates_per_replica; ++i) {
        const int64_t idx = peer * num_updates_per_replica + i;
        puts_from_peer[peer] += recv_sizes[idx] != 0;
      }
    }

    Future<> future = gpu_comm->GroupExecute([&]() -> absl::Status {
      for (int peer = 0; peer < num_ranks; ++peer) {
        for (int64_t i = 0; i < num_updates_per_replica; ++i) {
          const int64_t idx = peer * num_updates_per_replica + i;
          const int64_t send_count = send_sizes[idx] * ragged_row_element_size;

          // Skip zero-size sends: NCCL still pays ~12 us per LaunchPut even
          // at count=0, causing O(n_devices) cost for sparse neighbor patterns.
          if (send_count == 0) continue;

          const se::DeviceAddressBase send_slice = GpuCollectives::Slice(
              input_buffer, element_type,
              input_offsets[idx] * ragged_row_element_size, send_count);

          const size_t byte_offset =
              output_base_offset + output_offsets[idx] *
                                       ragged_row_element_size *
                                       element_byte_width;
          const size_t byte_count = send_count * element_byte_width;

          ABSL_RETURN_IF_ERROR(gpu_comm->LaunchPut(
              send_slice, output_symmetric_memory, byte_offset, byte_count,
              RankId(peer), GpuCollectives::On(stream)));
        }
      }
      return absl::OkStatus();
    });
    ABSL_RETURN_IF_ERROR(future.Await());

    GpuSignalDesc signal_desc(/*sig_idx=*/0, /*ctx=*/0);
    for (int peer = 0; peer < num_ranks; ++peer) {
      if (puts_from_peer[peer] == 0) continue;
      ABSL_RETURN_IF_ERROR(comm.WaitSignal(RankId(peer),
                                      /*op_cnt=*/puts_from_peer[peer],
                                      signal_desc, GpuCollectives::On(stream))
                          .Await());
    }

    return absl::OkStatus();
  }

  XLA_VLOG_DEVICE(3, device_ordinal)
      << "RunFallbackNcclRaggedAllToAll: using Send/Recv path";

  Future<> future = gpu_comm->GroupExecute([&]() -> absl::Status {
    PrimitiveType element_type = buffers[0].element_type;

    se::DeviceAddressBase input_buffer = buffers[0].source_buffer;
    se::DeviceAddressBase output_buffer = buffers[1].destination_buffer;

    for (int64_t i = 0; i < num_updates_per_replica; ++i) {
      for (int peer = 0; peer < num_ranks; ++peer) {
        int64_t idx = peer * num_updates_per_replica + i;

        // Send and receive refer to different slots. Skip each zero-size
        // operation independently: NCCL pays ~12 us per LaunchSend/LaunchRecv
        // even at count=0, causing O(n_devices) cost for sparse neighbor
        // patterns (issue #46982).
        if (send_sizes[idx] != 0) {
          se::DeviceAddressBase send_slice = GpuCollectives::Slice(
              input_buffer, element_type,
              input_offsets[idx] * ragged_row_element_size,
              send_sizes[idx] * ragged_row_element_size);
          ABSL_RETURN_IF_ERROR(
              gpu_comm->LaunchSend(send_slice, element_type,
                                   send_sizes[idx] * ragged_row_element_size,
                                   RankId(peer), GpuCollectives::On(stream)));
        }

        if (recv_sizes[idx] != 0) {
          se::DeviceAddressBase recv_slice = GpuCollectives::Slice(
              output_buffer, element_type,
              output_offsets[idx] * ragged_row_element_size,
              recv_sizes[idx] * ragged_row_element_size);
          ABSL_RETURN_IF_ERROR(
              gpu_comm->LaunchRecv(recv_slice, element_type,
                                   recv_sizes[idx] * ragged_row_element_size,
                                   RankId(peer), GpuCollectives::On(stream)));
        }
      }
    }

    return absl::OkStatus();
  });
  return future.Await();
}

absl::StatusOr<std::pair<SymmetricMemory*, size_t>> FindOutputSymmetricMemory(
    const CollectiveMemory* collective_memory, const GpuCliqueKey& clique_key,
    se::DeviceAddressBase output_buffer) {
  if (collective_memory == nullptr) {
    return absl::InvalidArgumentError(
        "RaggedAllToAllThunk with symmetric memory requires collective memory");
  }
  auto [output_sym_mem, output_sym_offset] =
      collective_memory->FindSymmetricMemory(clique_key, output_buffer);
  if (output_sym_mem == nullptr) {
    return Internal(
        "Symmetric memory not found for destination buffer in clique %v",
        clique_key);
  }
  return std::make_pair(output_sym_mem, output_sym_offset);
}

// Returns whether `thunk` is eligible for the symmetric-memory kernel at
// Prepare time, before `is_single_lsa_domain` is determined from the
// communicator. `ShouldUseSymmetricMemoryKernel` adds that runtime check.
bool MayUseSymmetricMemoryKernel(const RaggedAllToAllThunk& thunk,
                                 const GpuCliqueKey& clique_key) {
  const int64_t num_ranks = clique_key.num_devices();
  const std::optional<int64_t> slice_size =
      thunk.ragged_all_to_all_config().fast_interconnect_slice_size_override;
  return thunk.IsSymmetricMemoryKernelSupported() && num_ranks > 1 &&
         (!slice_size.has_value() ||
          IsLocalReplicaGroup(*slice_size, clique_key.devices()));
}

bool ShouldUseSymmetricMemoryKernel(const RaggedAllToAllThunk& thunk,
                                    const RaggedAllToAllStreamState* state) {
  if (state == nullptr || !state->is_single_lsa_domain.has_value()) {
    return false;
  }
  return MayUseSymmetricMemoryKernel(thunk, state->clique_key) &&
         *state->is_single_lsa_domain;
}

absl::StatusOr<const se::CommandBuffer::Command*>
RecordRaggedAllToAllWithSymmetricMemory(
    const RaggedAllToAllThunk& thunk,
    const Thunk::ExecuteParams& execute_params,
    const Command::RecordParams& record_params,
    const Command::RecordAction& record_action,
    se::CommandBuffer* command_buffer, RaggedAllToAllStreamState* state,
    absl::Span<DeviceBufferPair const> device_buffers) {
  TF_RET_CHECK(static_cast<bool>(state->sym_mem_kernel))
      << "RaggedAllToAllThunk::Record: symmetric-memory kernel was not "
         "loaded during Initialize";
  const GpuCliqueKey& clique_key = state->clique_key;
  ABSL_ASSIGN_OR_RETURN(
      auto output_sym,
      FindOutputSymmetricMemory(execute_params.collective_memory, clique_key,
                                device_buffers[1].destination_buffer));
  auto [output_sym_mem, output_sym_offset] = output_sym;

  ABSL_ASSIGN_OR_RETURN(
      Communicator * comm,
      execute_params.collective_cliques->GetComm(clique_key, state->rank));
  auto* gpu_comm = absl::down_cast<GpuCommunicator*>(comm);

  const RaggedAllToAllConfig& config = thunk.ragged_all_to_all_config();
  const int64_t num_ranks = clique_key.num_devices();
  const int64_t num_updates_per_replica = config.num_total_updates / num_ranks;
  PrimitiveType element_type = device_buffers[0].element_type;
  se::DeviceAddressBase input_buffer = device_buffers[0].source_buffer;
  se::DeviceAddressBase output_buffer = device_buffers[1].destination_buffer;
  XLA_VLOG_DEVICE(4, state->device_ordinal)
      << "Performing one-shot ragged-all-to-all "
         "with NCCL barrier. input buffer: ("
      << input_buffer.opaque() << ", size=" << input_buffer.size()
      << ") output buffer: (" << output_buffer.opaque()
      << ", size=" << output_buffer.size() << ")"
      << " output sym memory (handle=" << output_sym_mem
      << ", address=" << output_sym_mem->addr().opaque()
      << ", size=" << output_sym_mem->addr().size()
      << ", sym_offset=" << output_sym_offset << ")";

  RaggedAllToAllCommandState* cmd_state =
      record_params.state.GetOrCreate<RaggedAllToAllCommandState>(
          &thunk, command_buffer);

  const se::CommandBuffer::Command* pre_barrier_cmd = nullptr;
  const se::CommandBuffer::Command* kernel_cmd = nullptr;
  const se::CommandBuffer::Command* post_barrier_cmd = nullptr;
  absl::Span<const se::CommandBuffer::Command* const> initial_deps;

  if (auto* create = std::get_if<Command::RecordCreate>(&record_action)) {
    initial_deps = create->dependencies;
  } else if (auto* update =
                 std::get_if<Command::RecordUpdate>(&record_action)) {
    auto it = cmd_state->recorded_nodes.find(update->command);
    TF_RET_CHECK(it != cmd_state->recorded_nodes.end())
        << "Missing recorded nodes for RaggedAllToAllThunk update";
    pre_barrier_cmd = it->second.pre_barrier;
    kernel_cmd = it->second.kernel;
    post_barrier_cmd = update->command;
  } else {
    return Internal("Invalid record action");
  }

  auto dep_if_create = [&](const se::CommandBuffer::Command* existing,
                           const se::CommandBuffer::Command* const& dep) {
    return existing == nullptr
               ? absl::MakeConstSpan(&dep, 1)
               : absl::Span<const se::CommandBuffer::Command* const>{};
  };

  ABSL_ASSIGN_OR_RETURN(const se::CommandBuffer::Command* pre_barrier,
                   gpu_comm->RecordMultiGpuBarrier(
                       command_buffer, pre_barrier_cmd, initial_deps));
  ABSL_ASSIGN_OR_RETURN(
      const se::CommandBuffer::Command* kernel,
      RecordRaggedAllToAllWithSymmetricMemoryKernel(
          command_buffer, state->sym_mem_kernel, element_type, input_buffer,
          output_sym_mem, output_sym_offset, device_buffers[2].source_buffer,
          device_buffers[3].source_buffer, device_buffers[4].source_buffer,
          num_ranks, num_updates_per_replica, config.num_input_rows,
          config.num_row_elements, kernel_cmd,
          dep_if_create(kernel_cmd, pre_barrier)));
  ABSL_ASSIGN_OR_RETURN(
      const se::CommandBuffer::Command* post_barrier,
      gpu_comm->RecordMultiGpuBarrier(command_buffer, post_barrier_cmd,
                                      dep_if_create(post_barrier_cmd, kernel)));

  if (std::holds_alternative<Command::RecordCreate>(record_action)) {
    cmd_state->recorded_nodes[post_barrier] =
        RaggedAllToAllCommandState::RecordedNodes{pre_barrier, kernel};
  }
  return post_barrier;
}

}  // namespace

RaggedAllToAllThunk::RaggedAllToAllThunk(
    ThunkInfo thunk_info, const HloRaggedAllToAllInstruction* instr,
    std::vector<CollectiveThunk::Buffer> buffers, bool p2p_memcpy_enabled,
    int devices_per_host)
    : RaggedAllToAllThunk(std::move(thunk_info), GetRaggedAllToAllConfig(instr),
                          std::move(buffers), devices_per_host) {}

RaggedAllToAllThunk::RaggedAllToAllThunk(
    ThunkInfo thunk_info, const RaggedAllToAllConfig& config,
    std::vector<CollectiveThunk::Buffer> buffers, int devices_per_host)
    : CollectiveThunk(Thunk::kRaggedAllToAll, thunk_info, std::move(buffers),
                      CommunicationId(0), config.collectives_mode),
      config_(config),
      per_device_states_(devices_per_host) {
  CHECK_EQ(config_.config.operand_element_type.size(), this->buffers().size());
}

/*static*/ absl::Status RaggedAllToAllThunk::CheckImplementable(
    const HloRaggedAllToAllInstruction* instr, int64_t replica_count,
    int64_t partition_count) {
  auto status = [&instr]() -> absl::Status {
    for (HloInstruction* operand : instr->operands()) {
      Shape shape = operand->shape();
      ABSL_RETURN_IF_ERROR(IsValidOperand(shape, Thunk::kRaggedAllToAll));
    }

    if (!ShapeUtil::IsEffectivelyMostMajorDimension(instr->shape(), 0)) {
      return absl::UnimplementedError(absl::Substitute(
          "ragged-all-to-all must have the ragged dimension (0) in the most "
          "major position in the layout $0.",
          instr->shape().layout().ToString()));
    }

    if (instr->operand(2)->shape().element_type() != S64) {
      return absl::InvalidArgumentError(
          "RaggedAllToAllDecomposer only supports S64 offsets. Was "
          "`ragged-all-to-all-canonicalizer` pass executed?");
    }

    return absl::OkStatus();
  };
  return AddOpDescription<RaggedAllToAllThunk>(status(), instr, replica_count,
                                               partition_count);
}

/*static*/ CollectiveOpGroupMode RaggedAllToAllThunk::GetGroupMode(
    const HloRaggedAllToAllInstruction* instr) {
  return GetRaggedAllToAllConfig(instr).config.group_mode;
}

CollectiveCliqueRequests::CliqueRequirements
RaggedAllToAllThunk::GetCliqueRequirements(const GpuCliqueKey& clique_key,
                                           const PrepareParams& params) {
  CollectiveCliqueRequests::CliqueRequirements clique_reqs;
  if (UsesDeviceKernel()) {
    const int core_count = params.executor->GetDeviceDescription().core_count();
    clique_reqs.dev_comm = DeviceKernelLsaDevCommRequirements(core_count);
  }
  if (MayUseSymmetricMemoryKernel(*this, clique_key)) {
    clique_reqs.barrier_reqs = CollectiveCliqueRequests::BarrierRequirements();
    clique_reqs.barrier_reqs->use_cross_device_barrier = true;
  }
  if (config_.enable_gxl) {
    clique_reqs.use_gxl = true;
  }
  return clique_reqs;
}

absl::Status RaggedAllToAllThunk::Initialize(const InitializeParams& params) {
  se::StreamExecutor* executor = params.executor;
  ABSL_RETURN_IF_ERROR(per_device_states_.GetOrCreateAndInitialize(
      executor->device_ordinal(),
      [&](RaggedAllToAllStreamState* state) -> absl::Status {
        ABSL_ASSIGN_OR_RETURN(GpuCliqueKey clique_key,
                         GetCollectiveGpuCliqueKey(*params.collective_params,
                                                   config_.config));
        const std::optional<RankId> rank =
            clique_key.rank(params.collective_params->global_device_id);

        *state = RaggedAllToAllStreamState(executor->device_ordinal(),
                                           rank.value(), std::move(clique_key));

        // The GXL communicator runs the whole op, so none of the kernel or
        // fallback state below is needed; kernel_strategy stays kNone.
        if (config_.enable_gxl) {
          ABSL_ASSIGN_OR_RETURN(auto* comm, params.collective_cliques->GetComm(
                                           state->clique_key, state->rank));
          if (absl::down_cast<GpuCommunicator*>(comm)->gxl_communicator() !=
              nullptr) {
            return absl::OkStatus();
          }
        }

        // Allocate buffers only if fallback to NCCL is allowed. The fallback
        // should not be enabled, unless explicitly requested by the user.
        if (config_.allow_fallback_to_nccl) {
          // Allocate temp buffers in the host memory to load the sizes and
          // offsets of ragged tensors from device memory.
          for (int64_t i = 0; i < kNumRaggedMetadataOperands; ++i) {
            ABSL_ASSIGN_OR_RETURN(std::unique_ptr<se::MemoryAllocation> alloc,
                             executor->HostMemoryAllocate(
                                 config_.num_total_updates * sizeof(int64_t)));
            state->host_buffer_allocs.push_back(std::move(alloc));
          }

          const uint64_t output_offsets_buffer_bytes =
              static_cast<uint64_t>(config_.num_total_updates) *
              sizeof(int64_t);
          ABSL_ASSIGN_OR_RETURN(
              state->output_offsets_device_buffer,
              params.buffer_allocations->memory_allocator()->Allocate(
                  executor->device_ordinal(), output_offsets_buffer_bytes));

          if (output_offsets_buffer_bytes > 0 &&
              state->output_offsets_device_buffer.is_null()) {
            return absl::InternalError(
                "Failed to allocate output offsets buffer.");
          }
        }

        if ((use_multi_gpu_barrier_with_nccl_in_one_shot_kernel() &&
             state->clique_key.num_devices() > 1) ||
            config_.use_device_kernel) {
          if (config_.fast_interconnect_slice_size_override.has_value()) {
            state->is_single_lsa_domain = IsLocalReplicaGroup(
                *config_.fast_interconnect_slice_size_override,
                state->clique_key.devices());
          } else {
            ABSL_ASSIGN_OR_RETURN(auto* comm, params.collective_cliques->GetComm(
                                             state->clique_key, state->rank));

            std::optional<int> lsa_size = comm->LsaSize();
            if (lsa_size.has_value()) {
              state->is_single_lsa_domain =
                  *lsa_size == state->clique_key.num_devices();
            }
            XLA_VLOG_DEVICE(3, state->device_ordinal)
                << "lsa_size: "
                << (lsa_size.has_value() ? absl::StrCat(*lsa_size) : "null");
          }
        }
        XLA_VLOG_DEVICE(3, state->device_ordinal)
            << "is_single_lsa_domain: "
            << (state->is_single_lsa_domain.has_value()
                    ? (*state->is_single_lsa_domain ? "true" : "false")
                    : "null");

        ABSL_ASSIGN_OR_RETURN(
            bool peer_access_enabled,
            params.collective_cliques->peer_access_enabled(state->clique_key));
        state->kernel_strategy = SelectKernelStrategy(
            *state, params.local_device_count, peer_access_enabled);

        if (state->kernel_strategy ==
            RaggedAllToAllKernelStrategy::kSymmetricMemory) {
          ABSL_ASSIGN_OR_RETURN(state->sym_mem_kernel,
                           LoadRaggedAllToAllWithSymmetricMemoryKernel(
                               executor, config_.config.operand_element_type[0],
                               config_.num_row_elements));
        } else if (state->kernel_strategy ==
                   RaggedAllToAllKernelStrategy::kPeerAccess) {
          using MultiGpuBarrierKernel = se::gpu::MultiGpuBarrierKernel;

          ABSL_ASSIGN_OR_RETURN(
              std::unique_ptr<se::MemoryAllocator> collective_allocator,
              executor->CreateMemoryAllocator(se::MemorySpace::kCollective));

          // We allocate kMaxPeers to be safe and avoid bounds issues,
          // aligning with the fixed-size kernel logic.
          ABSL_ASSIGN_OR_RETURN(
              state->barrier_signal_buffer,
              collective_allocator->Allocate(BarrierSignalBufferBytes()));

          // This value acts as the local step counter.
          ABSL_ASSIGN_OR_RETURN(state->barrier_signal_value,
                           collective_allocator->Allocate(sizeof(uint32_t)));

          ABSL_ASSIGN_OR_RETURN(
              state->output_buffer_ptr_storage,
              collective_allocator->Allocate(MultiGpuBarrierKernel::kMaxPeers *
                                             sizeof(void*)));

          ABSL_RETURN_IF_ERROR(ZeroBarrierSignalBuffers(
              *params.stream, state->barrier_signal_buffer->address(),
              state->barrier_signal_value->address()));

          ABSL_ASSIGN_OR_RETURN(
              std::vector<DeviceBufferPair> device_buffers,
              ConvertToDeviceBuffers(params.buffer_allocations, buffers(),
                                     config_.config.operand_element_type));
        }

        return absl::OkStatus();
      }));
  RaggedAllToAllStreamState* state =
      per_device_states_.Find(executor->device_ordinal());

  // If the symmetric memory handlers are not initialized, initialize it.
  // This can happen in two scenarios:
  //   1. This is the first time the thunk is initialized.
  //   2. Original NCCL communicator was destroyed and symmetric memory handler
  //      was released. NCCL communicator can be destroyed in comm splitting
  //      process, but generally it should not change between executions, so
  //      it's safe to cache the symmetric handler.
  if (state->kernel_strategy == RaggedAllToAllKernelStrategy::kPeerAccess) {
    // Rendezvous - Exchange output pointers and barrier signal buffers.
    ABSL_ASSIGN_OR_RETURN(
        std::vector<DeviceBufferPair> device_buffers,
        ConvertToDeviceBuffers(params.buffer_allocations, buffers(),
                               config_.config.operand_element_type));

    ABSL_ASSIGN_OR_RETURN(
        state->participants,
        RendezvousRaggedAllToAllBuffers(
            state->device_ordinal, state->rank, state->clique_key,
            device_buffers, state->barrier_signal_buffer->address()));
  }
  return absl::OkStatus();
}

absl::StatusOr<const se::CommandBuffer::Command*> RaggedAllToAllThunk::Record(
    const ExecuteParams& execute_params, const RecordParams& record_params,
    RecordAction record_action, se::CommandBuffer* command_buffer) {
  se::StreamExecutor* executor = execute_params.stream->parent();

  if (!execute_params.collective_params || !execute_params.collective_cliques) {
    return absl::InvalidArgumentError(
        "RaggedAllToAllThunk requires collective parameters and cliques");
  }

  ABSL_ASSIGN_OR_RETURN(GpuCliqueKey clique_key,
                   GetCollectiveGpuCliqueKey(*execute_params.collective_params,
                                             config_.config));

  int device_ordinal = executor->device_ordinal();
  const std::optional<RankId> rank_opt =
      clique_key.rank(execute_params.collective_params->global_device_id);
  TF_RET_CHECK(rank_opt.has_value())
      << "RaggedAllToAllThunk::Record: Current device is not part of the "
         "clique";
  RankId rank = rank_opt.value();

  if (config_.enable_gxl) {
    ABSL_ASSIGN_OR_RETURN(
        Communicator * comm,
        execute_params.collective_cliques->GetComm(clique_key, rank));
    if (absl::down_cast<GpuCommunicator*>(comm)->gxl_communicator() !=
        nullptr) {
      // Traces RunCollective, which dispatches to the GXL communicator.
      return CollectiveThunk::Record(execute_params, record_params,
                                     record_action, command_buffer);
    }
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<DeviceBufferPair> device_buffers,
      ConvertToDeviceBuffers(execute_params.buffer_allocations, buffers(),
                             config_.config.operand_element_type));

  RaggedAllToAllStreamState* state = per_device_states_.Find(device_ordinal);
  TF_RET_CHECK(state != nullptr)
      << "RaggedAllToAllThunk::Record: Initialize must be called first";

  if (state->kernel_strategy ==
      RaggedAllToAllKernelStrategy::kSymmetricMemory) {
    return RecordRaggedAllToAllWithSymmetricMemory(
        *this, execute_params, record_params, record_action, command_buffer,
        state, device_buffers);
  }

  TF_RET_CHECK(state->kernel_strategy ==
               RaggedAllToAllKernelStrategy::kPeerAccess)
      << "RaggedAllToAllThunk::Record: requires the symmetric-memory or "
         "peer-access kernel strategy";

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<se::CommandBuffer> nested_cmd,
      se::TraceCommandBufferFactory::Create(
          executor, execute_params.command_buffer_trace_stream,
          [&](se::Stream* stream) -> absl::Status {
            std::optional<tsl::profiler::ScopedAnnotation> annotation =
                std::holds_alternative<RecordUpdate>(record_action)
                    ? GetInstructionAnnotation(profile_annotation())
                    : std::nullopt;
            // Re-exchange the output buffer pointers, since a RecordUpdate
            // may bring buffer addresses that differ from those exchanged in
            // Initialize. The barrier buffers are reused from Initialize.
            ABSL_ASSIGN_OR_RETURN(
                std::shared_ptr<std::vector<RaggedAllToAllRendezvousValue>>
                    participants,
                RendezvousRaggedAllToAllBuffers(
                    device_ordinal, rank, clique_key, device_buffers,
                    state->barrier_signal_buffer->address()));
            return RunOneShotRaggedAllToAll(
                clique_key, *stream, rank,
                state->barrier_signal_buffer->address(),
                state->barrier_signal_value->address(),
                config_.num_total_updates, config_.num_input_rows,
                config_.num_row_elements, device_buffers, *participants);
          }));

  if (priority() != se::StreamPriority::Default) {
    ABSL_RETURN_IF_ERROR(nested_cmd->SetPriority(priority()));
  }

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

bool RaggedAllToAllThunk::IsOneShotKernelSupported() const {
  if (config_.config.replica_groups.empty() ||
      config_.config.operand_element_type.empty()) {
    return false;
  }

  // In a collective, the number of ranks/outputs matches the size of the
  // replica group.
  int64_t num_outputs = config_.config.replica_groups[0].replica_ids_size();
  PrimitiveType element_type = config_.config.operand_element_type[0];

  return IsRaggedAllToAllKernelSupported(num_outputs, element_type);
}

bool RaggedAllToAllThunk::IsSymmetricMemoryKernelSupported() const {
  if (config_.enable_gxl || UsesDeviceKernel() ||
      !is_one_shot_kernel_enabled() ||
      !use_multi_gpu_barrier_with_nccl_in_one_shot_kernel() ||
      config_.config.replica_groups.empty() ||
      config_.config.operand_element_type.empty()) {
    return false;
  }

  int64_t num_outputs = config_.config.replica_groups[0].replica_ids_size();
  if (num_outputs <= 1 ||
      num_outputs > se::gpu::MultiGpuBarrierWithNcclKernel::kMaxPeers) {
    return false;
  }

  PrimitiveType element_type = config_.config.operand_element_type[0];
  if (!IsRaggedAllToAllWithSymmetricMemoryKernelSupported(element_type)) {
    return false;
  }

  return true;
}

absl::StatusOr<std::unique_ptr<RaggedAllToAllThunk>>
RaggedAllToAllThunk::FromProto(
    ThunkInfo thunk_info, const RaggedAllToAllThunkProto& thunk_proto,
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

  std::optional<int64_t> fast_interconnect_slice_size_override;
  if (thunk_proto.fast_interconnect_slice_size_override() > 0) {
    fast_interconnect_slice_size_override =
        thunk_proto.fast_interconnect_slice_size_override();
  }

  return std::make_unique<RaggedAllToAllThunk>(
      std::move(thunk_info),
      RaggedAllToAllConfig{
          config, thunk_proto.num_total_updates(), thunk_proto.num_input_rows(),
          thunk_proto.num_row_elements(), thunk_proto.one_shot_kernel_enabled(),
          thunk_proto.use_multi_gpu_barrier_with_nccl_in_one_shot_kernel(),
          thunk_proto.allow_fallback_to_nccl(), thunk_proto.collectives_mode(),
          thunk_proto.use_device_kernel(),
          fast_interconnect_slice_size_override, thunk_proto.enable_gxl(),
          thunk_proto.fabric_cost_weight()},
      std::move(buffers), devices_per_host);
}

absl::StatusOr<ThunkProto> RaggedAllToAllThunk::ToProto() const {
  ThunkProto proto;
  *proto.mutable_thunk_info() = thunk_info().ToProto();

  RaggedAllToAllThunkProto* thunk_proto =
      proto.mutable_ragged_all_to_all_thunk();

  for (const Buffer& buffer : buffers()) {
    ABSL_ASSIGN_OR_RETURN(*thunk_proto->add_buffers(), buffer.ToProto());
  }

  *thunk_proto->mutable_collective_config() = config_.config.ToProto();

  thunk_proto->set_num_total_updates(config_.num_total_updates);
  thunk_proto->set_num_input_rows(config_.num_input_rows);
  thunk_proto->set_num_row_elements(config_.num_row_elements);
  thunk_proto->set_one_shot_kernel_enabled(is_one_shot_kernel_enabled());
  thunk_proto->set_use_multi_gpu_barrier_with_nccl_in_one_shot_kernel(
      use_multi_gpu_barrier_with_nccl_in_one_shot_kernel());
  thunk_proto->set_allow_fallback_to_nccl(config_.allow_fallback_to_nccl);
  thunk_proto->set_collectives_mode(collectives_mode());
  thunk_proto->set_use_device_kernel(config_.use_device_kernel);
  thunk_proto->set_fast_interconnect_slice_size_override(
      config_.fast_interconnect_slice_size_override.value_or(0));
  thunk_proto->set_enable_gxl(config_.enable_gxl);
  thunk_proto->set_fabric_cost_weight(config_.fabric_cost_weight);

  return proto;
}

absl::StatusOr<bool> RaggedAllToAllThunk::SupportsLaunchCompletion(
    const ExecuteParams& params) const {
  ABSL_ASSIGN_OR_RETURN(GpuCliqueKey clique_key, GetCliqueKey(params));
  ABSL_ASSIGN_OR_RETURN(Communicator * comm,
                   params.collective_cliques->GetComm(
                       clique_key, params.collective_params->global_device_id));
  auto* gpu_comm = absl::down_cast<GpuCommunicator*>(comm);
  if (config_.enable_gxl && gpu_comm->gxl_communicator() != nullptr) {
    return false;
  }
  RaggedAllToAllStreamState* state =
      per_device_states_.Find(params.stream->parent()->device_ordinal());
  if (state == nullptr) {
    return false;
  }
  if (UsesDeviceKernel() && gpu_comm->SupportsDeviceComm() &&
      params.collective_memory != nullptr &&
      state->is_single_lsa_domain.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        std::vector<DeviceBufferPair> device_buffers,
        ConvertToDeviceBuffers(params.buffer_allocations, buffers(),
                               config_.config.operand_element_type));
    auto [input_sym, input_offset] =
        params.collective_memory->FindSymmetricMemory(
            clique_key, device_buffers[0].source_buffer);
    auto [output_sym, output_offset] =
        params.collective_memory->FindSymmetricMemory(
            clique_key, device_buffers[1].destination_buffer);
    if (input_sym != nullptr && output_sym != nullptr) {
      if (*state->is_single_lsa_domain || gpu_comm->SupportsGin()) {
        return true;
      }
    }
  }
  return state->kernel_strategy ==
             RaggedAllToAllKernelStrategy::kSymmetricMemory ||
         state->kernel_strategy == RaggedAllToAllKernelStrategy::kPeerAccess;
}

absl::Status RaggedAllToAllThunk::RunCollective(const ExecuteParams& params,
                                                const GpuCliqueKey& clique_key,
                                                se::Stream& stream,
                                                Communicator& comm) {
  ABSL_ASSIGN_OR_RETURN(std::vector<DeviceBufferPair> device_buffers,
                   ConvertToDeviceBuffers(params.buffer_allocations, buffers(),
                                          config_.config.operand_element_type));

  RaggedAllToAllStreamState* state =
      per_device_states_.Find(stream.parent()->device_ordinal());
  TF_RET_CHECK(state != nullptr);

  auto* gpu_comm = absl::down_cast<GpuCommunicator*>(&comm);
  if (config_.enable_gxl && gpu_comm->gxl_communicator() != nullptr) {
    GxlCommunicator* gxl_nccl_comm = gpu_comm->gxl_communicator();
    return gxl_nccl_comm->RunRaggedAllToAllGxl(
        &stream, device_buffers[0].element_type,
        device_buffers[0].source_buffer, device_buffers[1].destination_buffer,
        device_buffers[2].source_buffer, device_buffers[3].source_buffer,
        device_buffers[4].source_buffer, device_buffers[5].source_buffer,
        config_.num_row_elements, config_.num_total_updates,
        state->rank.value());
  }

  if (UsesDeviceKernel() && gpu_comm->SupportsDeviceComm() &&
      params.collective_memory != nullptr &&
      state->is_single_lsa_domain.has_value()) {
    auto [input_sym, input_offset] =
        params.collective_memory->FindSymmetricMemory(
            clique_key, device_buffers[0].source_buffer);
    auto [output_sym, output_offset] =
        params.collective_memory->FindSymmetricMemory(
            clique_key, device_buffers[1].destination_buffer);

    if (input_sym != nullptr && output_sym != nullptr) {
      ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm.NumRanks());
      const se::DeviceDescription& device_description =
          stream.parent()->GetDeviceDescription();
      const int core_count = device_description.core_count();

      const bool has_remote_peers = !*state->is_single_lsa_domain;
      if (has_remote_peers && !gpu_comm->SupportsGin()) {
        XLA_VLOG_DEVICE(3, state->device_ordinal)
            << "Device kernel skipped: is_single_lsa_domain=false"
            << " num_ranks=" << num_ranks << " requires GIN";
      } else {
        const bool gin = has_remote_peers && gpu_comm->SupportsGin();
        ABSL_ASSIGN_OR_RETURN(
            GpuDeviceCommunicator * dev_comm,
            params.collective_cliques->GetDeviceComm(
                clique_key, state->rank,
                has_remote_peers
                    ? DeviceKernelDevCommRequirements(core_count)
                    : DeviceKernelLsaDevCommRequirements(core_count)));

        const int64_t num_updates_per_replica =
            config_.num_total_updates / num_ranks;
        // Remote peers are reached via GIN puts; local peers via LSA copies.
        // Without GIN, all peers are local (`is_single_lsa_domain` is true).
        const int64_t num_active_updates = num_ranks * num_updates_per_replica;
        const int32_t cta_count =
            DeviceKernelLaunchCtaCount(core_count, num_active_updates);
        const PrimitiveType element_type = device_buffers[0].element_type;

        const int32_t granted_cft_caps = dev_comm->granted_cft_caps();
        const bool cft_granted =
            (granted_cft_caps & GpuDeviceCommunicator::kGpuCftCapUnicast) != 0;

        XLA_VLOG_DEVICE(3, state->device_ordinal)
            << "Device kernel: is_single_lsa_domain="
            << *state->is_single_lsa_domain << " num_ranks=" << num_ranks
            << " gin=" << gin << " cta_count=" << cta_count
            << " num_updates_per_replica=" << num_updates_per_replica
            << " num_row_elements=" << config_.num_row_elements
            << " element_type="
            << primitive_util::LowercasePrimitiveTypeName(element_type)
            << " path=" << (gin ? "gin" : "lsa-only") << " granted_cft_caps=0x"
            << absl::Hex(granted_cft_caps) << " cft_granted=" << cft_granted;

        const RaggedAllToAllCostWeights cost_weights =
            RaggedAllToAllComputeCostWeights(device_description,
                                             config_.fabric_cost_weight);
        ABSL_ASSIGN_OR_RETURN(se::Event * launch_event,
                         params.TakeLaunchEvent(this, &stream));
        return RunDeviceRaggedAllToAllKernel(
            &stream, element_type, dev_comm, input_sym, output_sym,
            device_buffers[2].source_buffer, device_buffers[3].source_buffer,
            device_buffers[4].source_buffer, num_ranks, num_updates_per_replica,
            config_.num_row_elements, cta_count,
            static_cast<int64_t>(input_offset),
            static_cast<int64_t>(output_offset), cost_weights.local_write_cost,
            cost_weights.remote_write_cost, cft_granted, launch_event);
      }
    }
  }

  switch (state->kernel_strategy) {
    case RaggedAllToAllKernelStrategy::kSymmetricMemory: {
      TF_RET_CHECK(static_cast<bool>(state->sym_mem_kernel))
          << "RaggedAllToAllThunk::RunCollective: symmetric-memory kernel was "
             "not loaded during Initialize";
      ABSL_ASSIGN_OR_RETURN(
          auto output_sym,
          FindOutputSymmetricMemory(params.collective_memory, clique_key,
                                    device_buffers[1].destination_buffer));
      auto [output_sym_mem, output_sym_offset] = output_sym;
      ABSL_ASSIGN_OR_RETURN(se::Event * launch_event,
                       params.TakeLaunchEvent(this, &stream));
      return RunOneShotRaggedAllToAllWithNccl(
          clique_key, stream, state->rank, gpu_comm, state->sym_mem_kernel,
          output_sym_mem, output_sym_offset, config_.num_total_updates,
          config_.num_input_rows, config_.num_row_elements, device_buffers,
          launch_event);
    }
    case RaggedAllToAllKernelStrategy::kPeerAccess: {
      TF_RET_CHECK(state->participants != nullptr)
          << "RaggedAllToAllThunk::RunCollective: participants were not "
             "exchanged during Initialize";
      ABSL_ASSIGN_OR_RETURN(se::Event * launch_event,
                       params.TakeLaunchEvent(this, &stream));
      return RunOneShotRaggedAllToAll(
          clique_key, stream, state->rank,
          state->barrier_signal_buffer
              ->address(),  // Buff peers write signals to
          state->barrier_signal_value
              ->address(),  // Local monotonic step counter
          config_.num_total_updates, config_.num_input_rows,
          config_.num_row_elements, device_buffers, *state->participants,
          launch_event);
    }
    case RaggedAllToAllKernelStrategy::kNone:
      break;
  }

  SymmetricMemory* output_sym_mem = nullptr;
  size_t output_base_offset = 0;
  if (use_symmetric_memory() && params.collective_memory) {
    auto [sym, offset] = params.collective_memory->FindSymmetricMemory(
        clique_key, device_buffers[1].destination_buffer);
    output_sym_mem = sym;
    output_base_offset = offset;
    XLA_VLOG_DEVICE(3, stream.parent()->device_ordinal())
        << "RaggedAllToAllThunk::RunCollective: FindSymmetricMemory "
        << "returned sym=" << (sym ? "non-null" : "NULL")
        << " offset=" << offset;
  }

  if (!config_.allow_fallback_to_nccl) {
    return InvalidArgument(
        "RaggedAllToAll fallback to NCCL is not allowed. This is likely "
        "unintentional and caused by a misconfiguration or bug. Select the "
        "implementation with `xla_gpu_ragged_all_to_all_impl`: one_shot "
        "(default; one-shot kernel, NCCL barrier, and the multi-host "
        "decomposer), device_kernel (LSA locally and GIN remotely; the "
        "multi-host decomposer is not run), or nccl_fallback when host NCCL "
        "Send/Recv is intentional. On MNNVL systems (e.g., GB200/GB300), "
        "one_shot needs the NCCL barrier. Cross-host traffic needs one_shot "
        "or device_kernel. Deprecated per-kernel flags are still honored "
        "only when impl is one_shot.");
  }

  // Get buffer allocs to load sizes and offsets of ragged tensors from device
  // memory.
  absl::InlinedVector<int64_t*, 8> ragged_metadata_allocs(
      kNumRaggedMetadataOperands);
  for (int64_t i = 0; i < kNumRaggedMetadataOperands; ++i) {
    ragged_metadata_allocs[i] = reinterpret_cast<int64_t*>(
        state->host_buffer_allocs[i]->address().opaque());
  }

  return RunNcclFallbackRaggedAllToAll(
      config_.num_row_elements, config_.num_total_updates, device_buffers,
      stream, comm, ragged_metadata_allocs,
      state->output_offsets_device_buffer.cref(), collectives_mode(),
      output_sym_mem, output_base_offset, state->rank.value());
}

// Executes the rendezvous to exchange buffer addresses and barrier signal
// buffers.
absl::StatusOr<std::shared_ptr<std::vector<RaggedAllToAllRendezvousValue>>>
RendezvousResources(int device_ordinal, RankId rank,
                    const GpuCliqueKey& clique_key,
                    const se::DeviceAddressBase& output_buffer,
                    const se::DeviceAddressBase& barrier_signal_buffer) {
  int64_t num_ranks = clique_key.num_local_participants();

  RaggedAllToAllRendezvousValue rendezvous_value;
  rendezvous_value.rank = rank;
  rendezvous_value.output_buffer = output_buffer;
  rendezvous_value.barrier_signal_buffer = barrier_signal_buffer;

  auto rendezvous_fn =
      [](absl::Span<const RaggedAllToAllRendezvousValue* const> values) {
        std::vector<RaggedAllToAllRendezvousValue> values_copy;
        for (const auto& value : values) {
          values_copy.push_back(*value);
        }
        // Sort to make sure that values are in the same order as the devices
        // are ordered in the communicator.
        absl::c_sort(values_copy);
        return values_copy;
      };

  auto rendezvous_name = absl::StrFormat(
      "[%d] [rank=%v] One-shot ragged-all-to-all rendezvous, clique: %v",
      device_ordinal, rank, clique_key);

  return Rendezvous<std::vector<RaggedAllToAllRendezvousValue>>(
      rendezvous_name, clique_key, rendezvous_value, num_ranks, rendezvous_fn);
}

absl::Status RaggedAllToAllThunk::PrepareCollective(
    const PrepareParams& params, const GpuCliqueKey& clique_key) {
  if (MayUseSymmetricMemoryKernel(*this, clique_key) ||
      use_symmetric_memory()) {
    // Request symmetric memory for the output buffer only.
    const Buffer& output_buffer = buffers()[1];
    ABSL_RETURN_IF_ERROR(
        params.collective_memory_requests->RequestSymmetricAllocationSlice(
            clique_key, output_buffer.destination_buffer.slice));
  }

  if (UsesDeviceKernel()) {
    const Buffer& input_buf = buffers()[0];
    ABSL_RETURN_IF_ERROR(
        params.collective_memory_requests->RequestSymmetricAllocation(
            clique_key, input_buf.source_buffer.slice.index()));
    const Buffer& output_buf = buffers()[1];
    ABSL_RETURN_IF_ERROR(
        params.collective_memory_requests->RequestSymmetricAllocationSlice(
            clique_key, output_buf.destination_buffer.slice));

    ABSL_RETURN_IF_ERROR(device_groups().status());
    CollectiveCliqueRequests::CliqueRequirements gin_reqs;
    gin_reqs.dev_comm = DeviceKernelDevCommRequirements(
        params.executor->GetDeviceDescription().core_count());
    ABSL_RETURN_IF_ERROR(params.collective_clique_requests->RequestClique(
        clique_key, *device_groups(), gin_reqs));
  }

  return absl::OkStatus();
}

struct CharFormatter {
  void operator()(std::string* out, char c) const {
    // Append the character to the output string
    absl::StrAppend(out, static_cast<int>(c));
  }
};

// Executes the RaggedAllToAll collective using a "One-Shot" kernel with
// explicit device-side synchronization.
// The execution flow is:
// Prerequisite: Rendezvous - Exchange output buffers and barrier signal
// buffers with peers.
// 1. Pre-Kernel Barrier: Wait until all peers are ready to receive data.
// 2. Execution: Run the RaggedAllToAll kernel (direct P2P writes).
// 3. Post-Kernel Barrier: Wait until all peers have finished writing.
absl::Status RunOneShotRaggedAllToAllWithNccl(
    const GpuCliqueKey& clique_key, se::Stream& stream, RankId rank,
    GpuCommunicator* comm, RaggedAllToAllWithSymmetricMemoryKernelType& kernel,
    SymmetricMemory* output_sym_mem, size_t output_sym_offset,
    int64_t num_total_updates, int64_t num_input_rows, int64_t num_row_elements,
    absl::Span<DeviceBufferPair const> buffers, se::Event* launch_event) {
  int device_ordinal = stream.parent()->device_ordinal();
  const int64_t num_ranks = clique_key.num_devices();

  XLA_VLOG_DEVICE(3, device_ordinal)
      << "RaggedAllToAll (One-Shot NCCL) STARTED. Rank: " << rank.value()
      << ", Total Updates: " << num_total_updates;

  PrimitiveType element_type = buffers[0].element_type;
  se::DeviceAddressBase input_buffer = buffers[0].source_buffer;
  se::DeviceAddressBase output_buffer = buffers[1].destination_buffer;
  XLA_VLOG_DEVICE(4, device_ordinal)
      << "Performing one-shot ragged-all-to-all "
         "with NCCL barrier. input buffer: ("
      << input_buffer.opaque() << ", size=" << input_buffer.size()
      << ") output buffer: (" << output_buffer.opaque()
      << ", size=" << output_buffer.size() << ")"
      << " output sym memory (handle=" << output_sym_mem
      << ", address=" << output_sym_mem->addr().opaque()
      << ", size=" << output_sym_mem->addr().size()
      << ", sym_offset=" << output_sym_offset << ")";

  // 1. Barrier (Pre-Kernel)
  // Global synchronization before P2P writes.
  // Ensures that all peers have reached this point and their output buffers
  // are ready to receive data. This prevents the kernel from attempting to
  // write to a peer's memory before that peer has completed the rendezvous
  // setup.
  ABSL_RETURN_IF_ERROR(comm->LaunchMultiGpuBarrier(GpuCollectives::On(stream)));

  // 2. Execution of RunRaggedAllToAllKernel
  const int64_t num_updates_per_replica = num_total_updates / num_ranks;

  if (VLOG_IS_ON(5)) {
    ABSL_RETURN_IF_ERROR(CheckRaggedAllToAllBounds(stream, num_total_updates,
                                              num_row_elements, output_sym_mem,
                                              output_sym_offset, buffers));
  }

  ABSL_RETURN_IF_ERROR(RunRaggedAllToAllWithSymmetricMemoryKernel(
      &stream, kernel, element_type, input_buffer, output_sym_mem,
      output_sym_offset, buffers[2].source_buffer, buffers[3].source_buffer,
      buffers[4].source_buffer, num_ranks, num_updates_per_replica,
      num_input_rows, num_row_elements, launch_event));

  // 3. Barrier (Post-Kernel)
  // Global synchronization to ensure data consistency.
  // We wait for all peers to signal completion.
  // This guarantees that all P2P writes to our output buffer are complete and
  // safe to consume.
  ABSL_RETURN_IF_ERROR(comm->LaunchMultiGpuBarrier(GpuCollectives::On(stream)));

  XLA_VLOG_DEVICE(3, device_ordinal)
      << "RaggedAllToAll (One-Shot NCCL) FINISHED. Rank: " << rank.value();

  if (VLOG_IS_ON(6)) {
    ABSL_RETURN_IF_ERROR(stream.BlockHostUntilDone());

    se::StreamExecutor* stream_executor = stream.parent();
    std::vector<char> input_buffer_host;
    input_buffer_host.resize(input_buffer.size());
    ABSL_RETURN_IF_ERROR(stream_executor->SynchronousMemcpyD2H(
        input_buffer, input_buffer.size(), input_buffer_host.data()));
    XLA_VLOG_DEVICE(6, device_ordinal)
        << "Ragged-all-to-all with NCCL input buffer: "
        << absl::StrJoin(input_buffer_host, ",", CharFormatter{});

    std::vector<char> output_buffer_host;
    output_buffer_host.resize(output_buffer.size());
    ABSL_RETURN_IF_ERROR(stream_executor->SynchronousMemcpyD2H(
        output_buffer, output_buffer.size(), output_buffer_host.data()));
    XLA_VLOG_DEVICE(6, device_ordinal)
        << "Ragged-all-to-all with NCCL output before kernel: "
        << absl::StrJoin(output_buffer_host, ",", CharFormatter{});
  }

  return absl::OkStatus();
}

// Executes the RaggedAllToAll collective using a "One-Shot" kernel with
// explicit device-side synchronization.
// The execution flow is:
// Prerequisite: Rendezvous - Exchange output buffers and barrier signal
// buffers with peers.
// 1. Pre-Kernel Barrier: Wait until all peers are ready to receive data.
// 2. Execution: Run the RaggedAllToAll kernel (direct P2P writes).
// 3. Post-Kernel Barrier: Wait until all peers have finished writing.
absl::Status RunOneShotRaggedAllToAll(
    const GpuCliqueKey& clique_key, se::Stream& stream, RankId rank,
    const se::DeviceAddressBase& barrier_signal_buffer,
    const se::DeviceAddressBase& barrier_signal_value,
    int64_t num_total_updates, int64_t num_input_rows, int64_t num_row_elements,
    absl::Span<DeviceBufferPair const> buffers,
    const std::vector<RaggedAllToAllRendezvousValue>& participants,
    se::Event* launch_event) {
  int device_ordinal = stream.parent()->device_ordinal();
  const int64_t num_ranks = clique_key.num_local_participants();

  XLA_VLOG_DEVICE(3, device_ordinal)
      << "Performing one-shot ragged-all-to-all rank: " << rank.value();

  PrimitiveType element_type = buffers[0].element_type;
  se::DeviceAddressBase input_buffer = buffers[0].source_buffer;

  // 1. Barrier (Pre-Kernel)
  // Global synchronization before P2P writes.
  // Ensures that all peers have reached this point and their output buffers are
  // ready to receive data. This prevents the kernel from attempting to write
  // to a peer's memory before that peer has completed the rendezvous setup.
  ABSL_RETURN_IF_ERROR(LaunchMultiGpuBarrier(&stream, rank, num_ranks, participants,
                                        barrier_signal_value));

  // 2. Execution of RunRaggedAllToAllKernel
  const int64_t num_updates_per_replica = num_total_updates / num_ranks;

  stream_executor::gpu::RaggedAllToAllOutputPtrs output_ptrs;
  for (int i = 0; i < participants.size(); ++i) {
    output_ptrs[i] = participants[i].output_buffer.opaque();
  }

  ABSL_RETURN_IF_ERROR(RunRaggedAllToAllKernel(
      &stream, element_type, input_buffer, output_ptrs,
      buffers[2].source_buffer, buffers[3].source_buffer,
      buffers[4].source_buffer, num_ranks, num_updates_per_replica,
      num_input_rows, num_row_elements, launch_event));

  // 3. Barrier (Post-Kernel)
  // Global synchronization to ensure data consistency.
  // We wait for all peers to signal completion.
  // This guarantees that all P2P writes to our output buffer are complete and
  // safe to consume.
  ABSL_RETURN_IF_ERROR(LaunchMultiGpuBarrier(&stream, rank, num_ranks, participants,
                                        barrier_signal_value));

  return absl::OkStatus();
}

bool RaggedAllToAllThunk::is_local(int device_count) const {
  return IsAllReplicasLocal(device_count, config_.config.replica_groups,
                            config_.config.group_mode);
}

RaggedAllToAllKernelStrategy RaggedAllToAllThunk::SelectKernelStrategy(
    const RaggedAllToAllStreamState& state, int local_device_count,
    bool peer_access_enabled) const {
  if (ShouldUseSymmetricMemoryKernel(*this, &state)) {
    return RaggedAllToAllKernelStrategy::kSymmetricMemory;
  }
  if (is_one_shot_kernel_enabled() && IsOneShotKernelSupported() &&
      is_local(local_device_count) && peer_access_enabled) {
    return RaggedAllToAllKernelStrategy::kPeerAccess;
  }
  return RaggedAllToAllKernelStrategy::kNone;
}

}  // namespace gpu
}  // namespace xla
