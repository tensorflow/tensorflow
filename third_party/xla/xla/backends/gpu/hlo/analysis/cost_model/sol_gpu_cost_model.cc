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

#include "xla/backends/gpu/hlo/analysis/cost_model/sol_gpu_cost_model.h"

#include <cmath>
#include <cstdint>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/time/time.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_collective_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/runtime/all_reduce.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/collective_utils.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/all_reduce_kernel.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

constexpr double kHeaderOverhead = 0.025;

constexpr char kUnknownKey[] = "<unknown>";

static auto& device_to_cfg =
    *(new absl::flat_hash_map<std::string, SolGPUCostModel::Config>({
        {
            "NVIDIA H100 80GB HBM3",
            {
                /*nccl_op_launch_time=*/absl::Microseconds(
                    100.0f * kDefaultNcclCostModelCoeff),
                /*nic_speed_gbps=*/
                55.56f * kDefaultNcclCostModelCoeff,
                /*chunk_prep_time=*/
                absl::Microseconds(13.34f * kDefaultNcclCostModelCoeff),
                /*rtt=*/
                absl::Microseconds(68.89f * kDefaultNcclCostModelCoeff),
                /*gpus_per_node=*/8,
                /*chunk_size_bytes=*/kDefaultNcclCostModelChunkSizeBytes,
                /*partition_size=*/0,
                // nvlink_bw_per_lane_gbps is filled dynamically in
                // GetPlatformConfig via GetIciBandwidthPerLaneGbps.
                /*nvlink_bw_per_lane_gbps=*/0.0,
                /*nvlink_barrier_latency=*/absl::Nanoseconds(1500),
            },
        },
        {
            "NVIDIA B200",
            {
                /*nccl_op_launch_time=*/absl::Microseconds(
                    100.0f * kDefaultNcclCostModelCoeff),
                /*nic_speed_gbps=*/
                111.12f * kDefaultNcclCostModelCoeff,
                /*chunk_prep_time=*/
                absl::Microseconds(4.45f * kDefaultNcclCostModelCoeff),
                /*rtt=*/
                absl::Microseconds(46.67f * kDefaultNcclCostModelCoeff),
                /*gpus_per_node=*/8,
                /*chunk_size_bytes=*/kDefaultNcclCostModelChunkSizeBytes,
                /*partition_size=*/0,
                /*nvlink_bw_per_lane_gbps=*/0.0,
                /*nvlink_barrier_latency=*/absl::Microseconds(1),
            },
        },
        {
            kUnknownKey,
            {
                /*nccl_op_launch_time=*/absl::Microseconds(
                    100.0f * kDefaultNcclCostModelCoeff),
                /*nic_speed_gbps=*/
                111.12f * kDefaultNcclCostModelCoeff,
                /*chunk_prep_time=*/
                absl::Microseconds(13.34f * kDefaultNcclCostModelCoeff),
                /*rtt=*/
                absl::Microseconds(68.89f * kDefaultNcclCostModelCoeff),
                /*gpus_per_node=*/8,
                /*chunk_size_bytes=*/kDefaultNcclCostModelChunkSizeBytes,
                /*partition_size=*/0,
                /*nvlink_bw_per_lane_gbps=*/0.0,
                /*nvlink_barrier_latency=*/absl::Nanoseconds(1500),
            },
        },
    }));

// Returns the number of rounds for the given collective type.
int NumRounds(const SolGPUCostModel::CollectiveType& coll_type) {
  // AllReduce requires ReduceScatter and AllGather, so it has 2 rounds.
  return coll_type == SolGPUCostModel::CollectiveType::kAllReduce ? 2 : 1;
}

SolGPUCostModel::Config GetPlatformConfig(
    const se::DeviceDescription& device_info) {
  std::string key = device_info.name();
  SolGPUCostModel::Config config;
  if (!device_to_cfg.contains(key)) {
    VLOG(1) << "No SoL config found for device: " << device_info.name()
            << ". Using default config.";
    config = device_to_cfg[kUnknownKey];
  } else {
    VLOG(2) << "[SoL] Using config for device: " << device_info.name();
    config = device_to_cfg[key];
  }
  // Populate NVLink bandwidth from CudaBandwidthSettings /
  // RocmBandwidthSettings so that it stays consistent with the NCCL collective
  // cost model.
  absl::StatusOr<double> nvlink_bw =
      GpuPerformanceWithCollectiveModel::GetIciBandwidthPerLaneGbps(
          device_info);
  if (nvlink_bw.ok()) {
    config.nvlink_bw_per_lane_gbps = *nvlink_bw;
  } else {
    LOG(WARNING) << "[SoL] Could not determine NVLink bandwidth per lane: "
                 << nvlink_bw.status()
                 << ". NVLink-based cost estimates will be unavailable.";
    config.nvlink_bw_per_lane_gbps = 0.0;
  }
  VLOG(2) << "[SoL] NVLink bw per lane: " << config.nvlink_bw_per_lane_gbps
          << " GB/s, barrier: " << config.nvlink_barrier_latency;
  return config;
}

}  // namespace

/*static*/ SolGPUCostModel::Config SolGPUCostModel::GetConfig(
    const HloModule* module, const se::DeviceDescription& device_info) {
  SolGPUCostModel::Config config = GetPlatformConfig(device_info);
  const auto& extra_options =
      module->config()
          .debug_options()
          .xla_gpu_analytical_latency_estimator_options();
  for (const auto& [option_name, option_value] : extra_options) {
    int64_t value;
    double value_d;
    VLOG(2) << "[SoL] extra option: " << option_name << " is " << option_value;
    if (option_name == kSolNcclOpLaunchUs &&
        absl::SimpleAtoi(option_value, &value) && value > 0) {
      config.nccl_op_launch_time = absl::Microseconds(value);
    } else if (option_name == kSolNicSpeedGbps &&
               absl::SimpleAtod(option_value, &value_d) && value_d > 0.0) {
      config.nic_speed_gbps = value_d;
    } else if (option_name == kSolChunkPrepUs &&
               absl::SimpleAtoi(option_value, &value) && value > 0) {
      config.chunk_prep_time = absl::Microseconds(value);
    } else if (option_name == kSolRttUs &&
               absl::SimpleAtoi(option_value, &value) && value > 0) {
      config.rtt = absl::Microseconds(value);
    } else if (option_name == kSolGpusPerNode &&
               absl::SimpleAtoi(option_value, &value) && value > 0) {
      config.gpus_per_node = value;
    } else if (option_name == kSolChunkSizeBytes &&
               absl::SimpleAtoi(option_value, &value) && value > 0) {
      config.chunk_size_bytes = value;
    } else if (option_name == kSolPartitionSize &&
               absl::SimpleAtoi(option_value, &value) && value > 0) {
      config.partition_size = value;
    }
  }
  return config;
}

SolGPUCostModel::SolGPUCostModel(const Config& sys_config)
    : xla_flag_config_(sys_config) {
  VLOG(2) << "[SoL] NIC speed: " << xla_flag_config_.nic_speed_gbps;
  VLOG(2) << "[SoL] RTT: " << xla_flag_config_.rtt;
  VLOG(2) << "[SoL] Chunk preparation time: "
          << xla_flag_config_.chunk_prep_time;
  VLOG(2) << "[SoL] NCCL op launch time: "
          << xla_flag_config_.nccl_op_launch_time;
  VLOG(2) << "[SoL] GPUs per node: " << xla_flag_config_.gpus_per_node;
}

// This is a insignificant term, and we are making it consistent
// with the existing formula.
absl::Duration SolGPUCostModel::ChunkPrepLatency(
    const int64_t per_gpu_msg_size_bytes) const {
  return std::ceil(static_cast<double>(per_gpu_msg_size_bytes) /
                   xla_flag_config_.chunk_size_bytes) *
         xla_flag_config_.chunk_prep_time;
}

absl::Duration SolGPUCostModel::TransferDuration(
    const int64_t per_gpu_msg_size_bytes) const {
  // x1e6 to convert secs to microseconds;
  // x10^9 to convert Gbytes/sec to bytes/sec
  const long double ret =
      (1e6 * static_cast<long double>(per_gpu_msg_size_bytes)) /
      (1e9 * xla_flag_config_.nic_speed_gbps);
  return absl::Microseconds(ret * (1 + kHeaderOverhead));
}

absl::StatusOr<absl::Duration> SolGPUCostModel::RingLatency(
    const int64_t buff_size_bytes, const int num_nodes,
    const CollectiveType& coll_type, const int num_communicators) const {
  ABSL_ASSIGN_OR_RETURN(int num_gpus,
                   NumGpusPerComm(num_nodes, coll_type, num_communicators));

  int64_t per_gpu_msg_size_bytes;
  if (coll_type == CollectiveType::kSendRecv) {
    per_gpu_msg_size_bytes = buff_size_bytes;
  } else {
    per_gpu_msg_size_bytes = buff_size_bytes / num_gpus;
  }

  // This is the number of GPUs per communicator per node. We assume that each
  // GPU has a NIC, and this is also the number of NICs per communicator per
  // node.
  // Note that this happens to be correct value (i.e. 1) for SendRecv.
  int num_gpus_per_node = num_gpus / num_nodes;

  // In each channel, consider one GPU next to the Ethernet link. Below is the
  // sum of 3 time costs for each piece of data of size
  // `per_gpu_msg_size_bytes`
  //
  // 1. transfer duration defined by the NIC bandwidth,
  // 2. chunk preparation latency, and
  // 3. RTT
  //
  // then followed by two factors:
  //
  // 1. Multiply by `num_gpus - 1`, as `num_gpus - 1` pieces of data will be
  //    sent over the link in AllGather.
  // 2. Divide by `num_gpus_per_node` as there are `num_gpus_per_node` NICs
  // and
  //    GPUs in each node for parallelism.
  //
  // Better estimates of terms like this will come in future versions
  // of the SoL model.
  absl::Duration ret = TransferDuration(per_gpu_msg_size_bytes) +
                       ChunkPrepLatency(per_gpu_msg_size_bytes) +
                       xla_flag_config_.rtt;
  ret *= (num_gpus - 1.0) / static_cast<long double>(num_gpus_per_node);
  // Multiply by the number of rounds, which is different for AllReduce.
  ret = ret * NumRounds(coll_type);

  // Time to initiate the collective.
  return ret + xla_flag_config_.nccl_op_launch_time;
}

absl::StatusOr<absl::Duration> SolGPUCostModel::AllToAllLatency(
    const int64_t buff_size_bytes, const int num_nodes,
    const int num_communicators) const {
  ABSL_ASSIGN_OR_RETURN(
      int num_gpus,
      NumGpusPerComm(num_nodes, SolGPUCostModel::CollectiveType::kAllToAll,
                     num_communicators));

  const int num_gpus_per_node = num_gpus / num_nodes;
  // Each GPU sends to (num_gpus_per_node * (num_nodes-1)) peers off-node.
  const int inter_node_peers_per_gpu = num_gpus_per_node * (num_nodes - 1);
  // Sending buff_size_bytes / (num_gpus - 1) bytes to each peer off-node.
  const int64_t per_peer_bytes = buff_size_bytes / (num_gpus - 1);
  absl::Duration per_peer_duration = TransferDuration(per_peer_bytes) +
                                     ChunkPrepLatency(per_peer_bytes) +
                                     xla_flag_config_.rtt;
  absl::Duration total = inter_node_peers_per_gpu * per_peer_duration;

  return total + xla_flag_config_.nccl_op_launch_time;
}

// Helper functions
absl::StatusOr<int> SolGPUCostModel::NumGpusPerComm(
    int num_nodes, const CollectiveType& coll_type,
    const int num_communicators) const {
  if (coll_type == CollectiveType::kSendRecv) {
    return 2;
  }
  if (xla_flag_config_.gpus_per_node % num_communicators != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Unexpected number of communicators: ", num_communicators,
                     ". Does not divide gpus_per_node w/o a remainder: ",
                     xla_flag_config_.gpus_per_node));
  }
  return num_nodes * xla_flag_config_.gpus_per_node / num_communicators;
}

absl::StatusOr<absl::Duration> SolGPUCostModel::IntraNodeAllReduceLatency(
    const int64_t size_bytes, const int num_gpus,
    const int active_nvlink_links) const {
  if (active_nvlink_links <= 0) {
    return absl::InvalidArgumentError(
        "IntraNodeAllReduceLatency requires active NVLink / xGMI links "
        "(got 0). Intra-node collective kernels use P2P symmetric memory.");
  }
  if (xla_flag_config_.nvlink_bw_per_lane_gbps <= 0.0) {
    return absl::InvalidArgumentError(
        "nvlink_bw_per_lane_gbps must be > 0 for IntraNodeAllReduceLatency.");
  }

  // Aggregate unidirectional NVLink bandwidth available to this GPU.
  const double bw_bytes_per_sec =
      active_nvlink_links * xla_flag_config_.nvlink_bw_per_lane_gbps * 1e9;

  // Derive the strategy from the total read bytes, mirroring
  // GetAllReduceStrategy() in all_reduce.cc (thresholds: 4 MB for one-shot,
  // 32 MB for two-shot).
  using stream_executor::gpu::AllReduceStrategy;
  const AllReduceStrategy strategy =
      GetAllReduceStrategy(size_bytes, num_gpus, /*is_multimem_enabled=*/false);

  const absl::Duration launch = GpuPerformanceModelBase::kKernelLaunchOverhead;
  const absl::Duration barrier = xla_flag_config_.nvlink_barrier_latency;

  switch (strategy) {
    case AllReduceStrategy::kOneShot: {
      // All GPUs simultaneously read (N-1) copies of the full buffer from
      // peers via NVLink P2P.  The inbound traffic per GPU is:
      //   (N-1) * size_bytes  (all in parallel)
      const double transfer_bytes =
          static_cast<double>(num_gpus - 1) * size_bytes;
      const absl::Duration transfer =
          absl::Seconds(transfer_bytes / bw_bytes_per_sec);
      return launch + transfer + barrier;
    }
    case AllReduceStrategy::kTwoShot: {
      // Two phases, each transferring (N-1)/N * size_bytes per GPU:
      //   Phase 1 (ReduceScatter-like): each GPU reads its own shard from
      //                                  N-1 peers.
      //   Phase 2 (AllGather-like): each GPU reads the reduced results from
      //                              N-1 peers.
      const double per_phase_bytes =
          static_cast<double>(num_gpus - 1) * size_bytes / num_gpus;
      const absl::Duration phase_transfer =
          absl::Seconds(per_phase_bytes / bw_bytes_per_sec);
      return launch + 2 * (phase_transfer + barrier);
    }
    default:
      // kMultimem is not yet modelled; fall back to launch overhead only.
      LOG(WARNING)
          << "[SoL] IntraNodeAllReduceLatency: unmodelled strategy for "
             "size_bytes="
          << size_bytes
          << "; returning launch overhead only. This may cause the "
             "scheduler to under-estimate the actual latency.";
      return launch;
  }
}

}  // namespace gpu
}  // namespace xla
