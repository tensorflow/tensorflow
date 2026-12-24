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

#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/bit.h"
#include "xla/backends/gpu/codegen/triton/triton_build_config.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/replica_group.h"
#include "xla/layout_util.h"
#include "xla/runtime/device_id.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/device_assignment.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/side_effect_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_description.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

// Computes a map from source partition ID to a set of target partition IDs for
// a collective-permute instruction. A partition ID is computed by dividing the
// device (replica) ID by the number of devices per host.
absl::flat_hash_map<int64_t, absl::flat_hash_set<int64_t>>
GetSourceToTargetsNodeMap(const HloCollectivePermuteInstruction& instr,
                          int num_devices_per_partition) {
  absl::flat_hash_map<int64_t, absl::flat_hash_set<int64_t>>
      source_to_targets_partition_map;
  for (const auto& [source, target] : instr.source_target_pairs()) {
    int64_t source_partition = source / num_devices_per_partition;
    int64_t target_partition = target / num_devices_per_partition;
    source_to_targets_partition_map[source_partition].insert(target_partition);
  }
  return source_to_targets_partition_map;
}

struct CollectiveMetadata {
  // map for ops with `replica_groups`, e.g. all-gather.
  absl::flat_hash_map<int64_t, size_t> partition_to_participant_count;
  int num_devices_per_partition;
  int64_t replica_count;
};

bool SameParticipantCounts(const absl::flat_hash_map<int64_t, size_t>& lhs,
                           const absl::flat_hash_map<int64_t, size_t>& rhs) {
  std::vector<size_t> lhs_counts, rhs_counts;
  lhs_counts.reserve(lhs.size());
  for (const auto& [_, v] : lhs) {
    lhs_counts.push_back(v);
  }

  rhs_counts.reserve(rhs.size());
  for (const auto& [_, v] : rhs) {
    rhs_counts.push_back(v);
  }
  absl::c_sort(lhs_counts);
  absl::c_sort(rhs_counts);
  return lhs_counts == rhs_counts;
}

absl::StatusOr<CollectiveMetadata> CommunicationContext(
    const HloCollectiveInstruction& instr, int num_devices_per_partition) {
  absl::flat_hash_map<int64_t, size_t> partition_to_participant_count;

  for (const ReplicaGroup& replica_group :
       instr.device_list()->replica_groups()) {
    absl::flat_hash_map<int64_t, size_t> buffer;
    for (int64_t rank : replica_group.replica_ids()) {
      int64_t partition_id = rank / num_devices_per_partition;
      buffer[partition_id]++;
    }
    if (!partition_to_participant_count.empty() &&
        !SameParticipantCounts(buffer, partition_to_participant_count)) {
      return absl::FailedPreconditionError(absl::StrCat(
          "Non homogenous replica group: ", instr.device_list()->ToString()));
    }
    if (partition_to_participant_count.empty()) {
      partition_to_participant_count = buffer;
    }
  }
  return CollectiveMetadata{partition_to_participant_count,
                            num_devices_per_partition,
                            instr.GetModule()->config().replica_count()};
}

bool IsSingleHost(const CollectiveMetadata& pattern) {
  if (pattern.partition_to_participant_count.size() == 1) {
    return true;
  }
  return pattern.replica_count > 0 &&
         pattern.partition_to_participant_count.empty() &&
         pattern.replica_count <= pattern.num_devices_per_partition;
}

bool IsWorldLevelCommunication(const CollectiveMetadata& pattern) {
  if (!IsSingleHost(pattern) &&
      pattern.partition_to_participant_count.empty()) {
    return true;
  }
  return absl::c_all_of(
      pattern.partition_to_participant_count, [&pattern](const auto& elem) {
        const auto& [partition_id, participant_count] = elem;
        return participant_count == pattern.num_devices_per_partition;
      });
}

bool IsNonWorldLevelCommunication(const CollectiveMetadata& pattern) {
  return !IsSingleHost(pattern) && !IsWorldLevelCommunication(pattern);
}

// Properties of a collective-permute instruction, categorizing its
// communication pattern.
struct CollectivePermuteProperty {
  std::vector<std::pair<int64_t, int64_t>> intra_partition_source_target_pairs;
  std::vector<std::pair<int64_t, int64_t>> inter_partition_source_target_pairs;
  // If true, at least one device both sends and receives data. If false, every
  // device involved in the collective-permute either only sends or only
  // receives data.
  bool has_devices_with_two_edges = false;
  // True if for every pair (s,t) in source_target_pairs, the pair (t,s) is
  // also present in source_target_pairs.
  bool is_all_mutual = false;
};

// TODO(b/460155942): remove the optional wrapper once the HLO verifier stop
// supporting empty source-target pairs.
std::optional<CollectivePermuteProperty> GetCollectivePermuteProperty(
    const HloCollectivePermuteInstruction& instr,
    int64_t num_devices_per_partition) {
  CHECK_GT(num_devices_per_partition, 0);
  if (instr.source_target_pairs().empty()) {
    return std::nullopt;
  }

  CollectivePermuteProperty property;
  absl::flat_hash_set<int64_t> sources, targets;
  absl::flat_hash_set<std::pair<int64_t, int64_t>> pairs_set;
  absl::c_for_each(instr.source_target_pairs(),
                   [&](const auto& pair) { pairs_set.insert(pair); });

  property.is_all_mutual = true;

  for (const auto& [source, target] : instr.source_target_pairs()) {
    sources.insert(source);
    targets.insert(target);

    bool is_intra_partition = (source / num_devices_per_partition ==
                               target / num_devices_per_partition);

    if (is_intra_partition) {
      property.intra_partition_source_target_pairs.push_back({source, target});
    } else {
      property.inter_partition_source_target_pairs.push_back({source, target});
    }
    // If anyone of the pair (t,s) is not present in source_target_pairs, the
    // communication pattern is not all-mutual.
    if (property.is_all_mutual && !pairs_set.contains({target, source})) {
      property.is_all_mutual = false;
    }
  }

  // If any source device is a target device, then it has two edges.
  for (int64_t source : sources) {
    if (targets.contains(source)) {
      property.has_devices_with_two_edges = true;
      break;
    }
  }

  return property;
}

template <typename DeviceRangeT>
bool IsLocalReplicaGroupImpl(int64_t num_devices_per_host,
                             const DeviceRangeT& devices) {
  static constexpr auto get_id = []<typename T>(const T& device) {
    if constexpr (std::is_same_v<T, GlobalDeviceId>) {
      return device.value();
    } else {
      return device;
    }
  };
  if (num_devices_per_host <= 0) {
    LOG(WARNING) << "num_devices_per_host must be positive when verifying "
                    "locality, got "
                 << num_devices_per_host;
    return false;
  }
  if (devices.empty()) {
    LOG(WARNING) << "Device list was empty to when verifying locality.";
    return false;
  }
  const int64_t target_host = get_id(devices[0]) / num_devices_per_host;
  return absl::c_all_of(devices, [&](const auto& device) {
    return get_id(device) / num_devices_per_host == target_host;
  });
}

// Returns true if xla_gpu_unsupported_use_cross_host_one_shot_kernel is enabled
// for the given collective op type.
bool IsCrossHostOneShotKernelEnabled(
    const DebugOptions& debug_options,
    std::optional<DebugOptions::CollectiveOpType> op_type) {
  if (!op_type.has_value()) {
    return false;
  }
  return absl::c_linear_search(
             debug_options.xla_gpu_unsupported_use_cross_host_one_shot_kernel(),
             *op_type) ||
         absl::c_linear_search(
             debug_options.xla_gpu_unsupported_use_cross_host_one_shot_kernel(),
             DebugOptions::ALLCOLLECTIVES);
}

}  // namespace

CollectivePermuteCostModelType GetCollectivePermuteCostModelType(
    const HloCollectivePermuteInstruction& instr,
    int64_t num_devices_per_partition) {
  std::optional<CollectivePermuteProperty> property =
      GetCollectivePermuteProperty(instr, num_devices_per_partition);
  if (!property) {
    return CollectivePermuteCostModelType::kUnknown;
  }

  if (!property->inter_partition_source_target_pairs.empty()) {
    if (property->has_devices_with_two_edges) {
      return property->is_all_mutual ? CollectivePermuteCostModelType::
                                           kInterPartitionTwoWayAllMutual
                                     : CollectivePermuteCostModelType::
                                           kInterPartitionTwoWayHasNonMutual;
    }
    return CollectivePermuteCostModelType::kInterPartitionOneWay;
  }

  if (property->has_devices_with_two_edges) {
    return property->is_all_mutual
               ? CollectivePermuteCostModelType::kIntraPartitionTwoWayAllMutual
               : CollectivePermuteCostModelType::
                     kIntraPartitionTwoWayHasNonMutual;
  }
  return CollectivePermuteCostModelType::kIntraPartitionOneWay;
}

bool IsGPUSyncCollective(const HloInstruction& instr) {
  auto backend_config = instr.backend_config<GpuBackendConfig>();
  if (!backend_config.ok()) {
    return false;
  }
  return backend_config->collective_backend_config().is_sync();
}

absl::StatusOr<GPUCommunicationType> CommunicationType(
    int num_devices_per_partition, const HloChannelInstruction& instr,
    const se::GpuComputeCapability& gpu_version) {
  const bool is_supported_rocm =
      gpu_version.IsRocm() &&
      gpu_version.rocm_compute_capability()->gfx9_mi300_series();
  if (!gpu_version.IsCuda() && !is_supported_rocm) {
    return absl::FailedPreconditionError(
        "Only CUDA and ROCm gfx942 (MI300) and gfx950 (MI350) are supported.");
  }

  if (const auto* collective = DynCast<HloCollectiveInstruction>(&instr)) {
    ABSL_ASSIGN_OR_RETURN(
        CollectiveMetadata comm,
        CommunicationContext(*collective, num_devices_per_partition));
    if (IsSingleHost(comm)) {
      return GPUCommunicationType::SINGLE_PARTITION;
    }
    if (IsWorldLevelCommunication(comm)) {
      return GPUCommunicationType::MULTI_HOST_WORLD_LEVEL;
    }
    if (IsNonWorldLevelCommunication(comm)) {
      return GPUCommunicationType::MULTI_HOST_NON_WORLD_LEVEL;
    }
  } else if (const auto* collective_permute =
                 DynCast<HloCollectivePermuteInstruction>(&instr)) {
    const auto source_to_targets_partition_map = GetSourceToTargetsNodeMap(
        *collective_permute, num_devices_per_partition);
    for (const auto& [source_partition, target_partition_set] :
         source_to_targets_partition_map) {
      if (target_partition_set.size() > 1) {
        return GPUCommunicationType::MULTI_HOST_NON_WORLD_LEVEL;
      }
      CHECK_EQ(target_partition_set.size(), 1);
      if (source_partition != *target_partition_set.begin()) {
        return GPUCommunicationType::MULTI_HOST_NON_WORLD_LEVEL;
      }
    }
    return GPUCommunicationType::SINGLE_PARTITION;
  } else {
    return absl::FailedPreconditionError(
        "Cannot determine communication type for non-collective channel "
        "instruction");
  }

  return GPUCommunicationType::UNDEFINED;
}

bool IsIntraNVLinkDomain(const HloModuleConfig& config, int64_t slice_size) {
  int device_count = config.num_partitions() * config.replica_count();
  bool is_intra = device_count <= slice_size;
  VLOG(1) << "IsIntraNVLinkDomain: device_count=" << device_count
          << " slice_size=" << slice_size << " is_intra=" << is_intra;
  return is_intra;
}

bool IsSpmdGenerated(const HloInstruction& instr) {
  auto attr = instr.get_frontend_attribute(kSpmdGeneratedAttr);
  if (attr.has_value() && attr.value() == "true") {
    return true;
  }
  auto backend_config = instr.backend_config<GpuBackendConfig>();
  if (!backend_config.ok()) {
    return false;
  }
  return backend_config->collective_backend_config().is_spmd_generated();
}

bool IsLsaPossible(const GpuTopology& gpu_topology) {
  return gpu_topology.has_gpu_target_config() &&
         gpu_topology.gpu_target_config()
             .device_description.gpu_compute_capability()
             .IsCuda();
}

int64_t GetCollectiveKernelDomainSize(
    const GpuTopology& gpu_topology, const DebugOptions& debug_options,
    std::optional<DebugOptions::CollectiveOpType> op_type) {
  const int64_t num_devices_per_process =
      gpu_topology.num_devices_per_process();
  const int64_t slice_size = gpu_topology.slice_size();
  if (IsLsaPossible(gpu_topology) &&
      IsCrossHostOneShotKernelEnabled(debug_options, op_type) &&
      num_devices_per_process > 0 && slice_size > num_devices_per_process) {
    return slice_size;
  }
  return num_devices_per_process;
}

bool IsLocalReplicaGroup(int64_t num_devices_per_host,
                         absl::Span<const GlobalDeviceId> devices) {
  return IsLocalReplicaGroupImpl(num_devices_per_host, devices);
}

bool IsAllReplicasLocal(int64_t gpus_per_host,
                        absl::Span<const ReplicaGroup> replica_groups,
                        CollectiveOpGroupMode group_mode,
                        const DeviceAssignment* device_assignment) {
  if (VLOG_IS_ON(3)) {
    VLOG(3) << "IsAllReplicasLocal: gpus_per_host=" << gpus_per_host
            << ", replica_groups=" << ReplicaGroupsToString(replica_groups)
            << ", device_assignment="
            << (device_assignment != nullptr ? device_assignment->ToString()
                                             : "nullptr");
  }
  // functional_hlo_runner assigns 0 for device assignments for multi-host
  // cases. In this case we ignore the assignment.
  // See LoadAndCompile in functional_hlo_runner.cc for more details.
  const bool has_device_assignment =
      [](const DeviceAssignment* device_assignment) {
        if (device_assignment == nullptr) {
          return false;
        }
        return !absl::c_all_of(*device_assignment,
                               [](int64_t v) { return v == 0; });
      }(device_assignment);
  if (has_device_assignment) {
    auto status_or_groups = GetParticipatingDevicesGroups(
        *device_assignment, replica_groups, group_mode);
    if (!status_or_groups.ok()) {
      LOG(WARNING) << "Failed to get participating devices groups: "
                   << status_or_groups.status();
      return false;
    }
    return absl::c_all_of(*status_or_groups, [&](const auto& group) {
      return IsLocalReplicaGroupImpl(gpus_per_host, group);
    });
  }
  return absl::c_all_of(replica_groups, [&](const auto& group) {
    return IsLocalReplicaGroupImpl(gpus_per_host, group.replica_ids());
  });
}

absl::StatusOr<bool> IsCollectiveSingleHost(
    const GpuTopology& gpu_topology, const HloInstruction& instruction,
    const DeviceAssignment* device_assignment) {
  const auto* collective = DynCast<HloCollectiveInstruction>(&instruction);
  CHECK(collective != nullptr)
      << "Instruction is not a collective instruction: " << instruction.name();
  if (device_assignment == nullptr && instruction.GetModule() != nullptr &&
      instruction.GetModule()->config().has_static_device_assignment()) {
    device_assignment =
        &instruction.GetModule()->config().static_device_assignment();
  }
  ABSL_ASSIGN_OR_RETURN(const CollectiveOpGroupMode group_mode,
                   GetCollectiveOpGroupMode(collective));
  return IsAllReplicasLocal(gpu_topology.num_devices_per_process(),
                            collective->replica_groups(), group_mode,
                            device_assignment);
}

absl::StatusOr<bool> IsCrossHostCollectiveKernelPossible(
    const GpuTopology& gpu_topology, const HloInstruction& instruction,
    const DeviceAssignment* device_assignment) {
  const auto* collective = DynCast<HloCollectiveInstruction>(&instruction);
  CHECK(collective != nullptr)
      << "Instruction is not a collective instruction: " << instruction.name();
  if (device_assignment == nullptr && instruction.GetModule() != nullptr &&
      instruction.GetModule()->config().has_static_device_assignment()) {
    device_assignment =
        &instruction.GetModule()->config().static_device_assignment();
  }
  const DebugOptions& debug_options =
      instruction.GetModule() != nullptr
          ? instruction.GetModule()->config().debug_options()
          : DebugOptions::default_instance();
  if (!IsCrossHostOneShotKernelEnabled(debug_options,
                                       GetCollectiveOpType(&instruction)) ||
      gpu_topology.num_devices_per_process() <= 0 ||
      gpu_topology.slice_size() <= gpu_topology.num_devices_per_process()) {
    return false;
  }
  ABSL_ASSIGN_OR_RETURN(const CollectiveOpGroupMode group_mode,
                   GetCollectiveOpGroupMode(collective));
  return IsAllReplicasLocal(gpu_topology.slice_size(),
                            collective->replica_groups(), group_mode,
                            device_assignment);
}

bool AreAllReplicasOnSameSlice(
    const GpuTopology& gpu_topology, const DebugOptions& debug_options,
    std::optional<DebugOptions::CollectiveOpType> op_type,
    absl::Span<const ReplicaGroup> replica_groups,
    CollectiveOpGroupMode group_mode,
    const DeviceAssignment* device_assignment) {
  return IsAllReplicasLocal(
      GetCollectiveKernelDomainSize(gpu_topology, debug_options, op_type),
      replica_groups, group_mode, device_assignment);
}

absl::StatusOr<bool> AreAllReplicasOnSameSlice(
    const GpuTopology& gpu_topology, const HloInstruction& instruction,
    const DeviceAssignment* device_assignment) {
  ABSL_ASSIGN_OR_RETURN(
      const bool is_single_host,
      IsCollectiveSingleHost(gpu_topology, instruction, device_assignment));
  if (is_single_host) {
    return true;
  }
  ABSL_ASSIGN_OR_RETURN(const bool is_cross_host_possible,
                   IsCrossHostCollectiveKernelPossible(
                       gpu_topology, instruction, device_assignment));
  return is_cross_host_possible && IsLsaPossible(gpu_topology);
}

bool IsAllReplicasLocal(const GpuTopology& gpu_topology,
                        absl::Span<const ReplicaGroup> replica_groups,
                        CollectiveOpGroupMode group_mode,
                        const DeviceAssignment* device_assignment) {
  return IsAllReplicasLocal(gpu_topology.num_devices_per_process(),
                            replica_groups, group_mode, device_assignment);
}

bool IsCollectiveFusion(const HloInstruction& instr) {
  const HloInstruction* target =
      instr.IsAsynchronous() ? instr.async_wrapped_instruction() : &instr;
  if (target == nullptr || !target->IsCustomFusion()) {
    return false;
  }
  return IsGpuFusionKind(*target, kTritonCollectiveFusionKind);
}

bool IsTritonCollectiveKernel(
    CollectiveBackendConfig::CollectiveKernelStrategy kernel_strategy) {
  return kernel_strategy ==
             CollectiveBackendConfig::KERNEL_STRATEGY_TRITON_ONE_SHOT ||
         kernel_strategy ==
             CollectiveBackendConfig::KERNEL_STRATEGY_TRITON_TWO_SHOT;
}

bool IsTritonTwoShotAllGather(const HloInstruction& instr) {
  if (instr.opcode() == HloOpcode::kAllGather) {
    absl::StatusOr<GpuBackendConfig> gpu_config =
        instr.backend_config<GpuBackendConfig>();
    return gpu_config.ok() &&
           gpu_config->collective_backend_config().kernel_strategy() ==
               CollectiveBackendConfig::KERNEL_STRATEGY_TRITON_TWO_SHOT;
  }
  return instr.IsCustomFusion() &&
         absl::c_any_of(instr.fused_instructions_computation()->instructions(),
                        [](const HloInstruction* fused) {
                          return IsTritonTwoShotAllGather(*fused);
                        });
}

absl::StatusOr<absl::flat_hash_set<HloOpcode>> OpcodesForTritonCollectives(
    const DebugOptions& debug_options) {
  if (!IsTritonEnabledInBuild()) {
    return absl::flat_hash_set<HloOpcode>{};
  }
  absl::flat_hash_set<HloOpcode> instructions_to_annotate;
  for (auto collective :
       debug_options.xla_gpu_experimental_use_collective_kernels()) {
    switch (collective) {
      case xla::DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE: {
        instructions_to_annotate.insert(HloOpcode::kAllReduce);
        instructions_to_annotate.insert(HloOpcode::kAllReduceStart);
        break;
      }
      case xla::DebugOptions::COLLECTIVE_KERNEL_ALL_GATHER:
        instructions_to_annotate.insert(HloOpcode::kAllGather);
        break;
      case xla::DebugOptions::COLLECTIVE_KERNEL_REDUCE_SCATTER:
        instructions_to_annotate.insert(HloOpcode::kReduceScatter);
        break;
      case xla::DebugOptions::COLLECTIVE_KERNEL_ALL_TO_ALL:
        instructions_to_annotate.insert(HloOpcode::kAllToAll);
        break;
      case xla::DebugOptions::COLLECTIVE_KERNEL_ALL_COLLECTIVES:
        instructions_to_annotate.insert(HloOpcode::kAllGather);
        instructions_to_annotate.insert(HloOpcode::kAllReduce);
        instructions_to_annotate.insert(HloOpcode::kAllReduceStart);
        instructions_to_annotate.insert(HloOpcode::kAllToAll);
        instructions_to_annotate.insert(HloOpcode::kReduceScatter);
        break;
      default:
        return absl::InvalidArgumentError(absl::StrFormat(
            "Unsupported collective: %s",
            xla::DebugOptions::CollectiveKernelType_Name(collective)));
    }
  }
  return instructions_to_annotate;
}

absl::Status ValidateCollectiveKernelDeviceAndGroup(
    const se::DeviceDescription& device_info, int64_t num_devices,
    bool is_local, absl::Span<const ReplicaGroup> replica_groups,
    CollectiveKernelRocmSupport rocm_support) {
  const bool allow_rocm = rocm_support == CollectiveKernelRocmSupport::kAllowed;
  const bool is_supported_device =
      device_info.cuda_compute_capability().IsAtLeastHopper() ||
      (allow_rocm && device_info.gpu_compute_capability().IsRocm());
  if (!is_supported_device) {
    if (allow_rocm) {
      return absl::UnimplementedError(absl::StrFormat(
          "Triton collective codegen requires CUDA compute capability >= 9.0 "
          "(Hopper or newer) or a supported ROCm device. Got: %s.",
          device_info.gpu_compute_capability().ToString()));
    }
    return absl::UnimplementedError(absl::StrFormat(
        "Triton collective codegen requires CUDA compute capability >= 9.0. "
        "Got: %s.",
        device_info.gpu_compute_capability().ToString()));
  }
  // ROCm: the cross-device barrier relies on a system-scope release store
  // becoming visible to peers without extra cache maintenance, which gfx90a
  // does not guarantee.
  if (const se::RocmComputeCapability* rocm_cc =
          device_info.gpu_compute_capability().rocm_compute_capability();
      rocm_cc != nullptr && !rocm_cc->has_peer_visible_atomics()) {
    return absl::UnimplementedError(
        absl::StrCat("Collective kernels are not supported on ",
                     rocm_cc->gfx_version(), "."));
  }
  if (device_info.device_interconnect_info().active_links <= 0) {
    return absl::UnimplementedError(
        "Collective kernels are only supported on devices with NVLink/UALink "
        "support.");
  }
  if (replica_groups.empty()) {
    return absl::UnimplementedError(
        "Replica groups must be explicitly provided for collective kernels.");
  }
  if (!is_local) {
    return absl::UnimplementedError(
        "Cross-host symmetric memory collectives are not supported.");
  }
  if (num_devices <= 0) {
    return absl::UnimplementedError(absl::StrFormat(
        "Collective kernels require a positive number of devices. Got %d.",
        num_devices));
  }
  if (num_devices == 1) {
    return absl::UnimplementedError(
        "Degenerate collectives with a single device per replica group are not "
        "supported by collective kernels.");
  }
  if (!llvm::has_single_bit(static_cast<uint64_t>(num_devices))) {
    return absl::UnimplementedError(absl::StrFormat(
        "Collective kernels are only supported for power of 2 number of "
        "devices. Got %d.",
        num_devices));
  }
  return absl::OkStatus();
}

llvm::SmallVector<int64_t> GreedyPowerOfTwoTiles(const Shape& output_shape,
                                                 int32_t num_blocks) {
  CHECK_GT(num_blocks, 0) << "num_blocks must be positive. Was " << num_blocks;
  // Rank fits in int32_t.
  const auto rank = static_cast<int32_t>(output_shape.dimensions().size());
  const llvm::ArrayRef<const int64_t> minor_to_major =
      LayoutUtil::MinorToMajor(output_shape);
  llvm::SmallVector<int64_t, 4> tile_sizes(rank);
  // NB: Unsigned because llvm::bit_<> functions expect unsigned.
  uint64_t remaining_blocks = num_blocks;
  // Iterate from most major to most minor to keep memory contiguous for each
  // block.
  for (int32_t i = rank - 1; i >= 0; --i) {
    const auto dim = static_cast<int32_t>(minor_to_major[i]);
    const uint64_t dim_size = output_shape.dimensions(dim);
    // Largest power-of-two k <= std::min(dim_size, remaining_blocks).
    const uint64_t k = std::max(
        uint64_t{1}, llvm::bit_floor(std::min(remaining_blocks, dim_size)));
    // Round up number of tiles in this dimension to power of two.
    tile_sizes[dim] =
        static_cast<int64_t>(llvm::bit_ceil(xla::CeilOfRatio(dim_size, k)));
    const uint64_t blocks_used =
        xla::CeilOfRatio(dim_size, static_cast<uint64_t>(tile_sizes[dim]));
    remaining_blocks = xla::FloorOfRatio(remaining_blocks, blocks_used);
  }
  return tile_sizes;
}

absl::Span<const Shape> GetOutputShapes(const HloInstruction& instr) {
  return instr.shape().IsTuple()
             ? absl::MakeConstSpan(instr.shape().tuple_shapes())
             : absl::MakeConstSpan(&instr.shape(), 1);
}

absl::StatusOr<llvm::SmallVector<int64_t>> GetCollectiveOutputTile(
    const Shape& output_shape, int64_t collective_dim, int64_t num_devices,
    int32_t blocks_per_rank) {
  TF_RET_CHECK(output_shape.dimensions(collective_dim) % num_devices == 0)
      << "Collective output " << output_shape.ToString()
      << " must be divisible by " << num_devices << " along dimension "
      << collective_dim;
  const int64_t per_rank_size =
      output_shape.dimensions(collective_dim) / num_devices;
  Shape per_rank_shape = output_shape;
  per_rank_shape.set_dimensions(collective_dim, per_rank_size);
  if (!LayoutUtil::HasLayout(per_rank_shape)) {
    LayoutUtil::SetToDefaultLayout(&per_rank_shape);
  }
  llvm::SmallVector<int64_t> tile_sizes =
      GreedyPowerOfTwoTiles(per_rank_shape, blocks_per_rank);
  tile_sizes[collective_dim] = std::min(
      tile_sizes[collective_dim], static_cast<int64_t>(llvm::bit_floor(
                                      static_cast<uint64_t>(per_rank_size))));
  return tile_sizes;
}

absl::StatusOr<std::vector<llvm::SmallVector<int64_t>>>
GetCollectiveOutputTiles(const HloInstruction& instr, int64_t collective_dim,
                         int64_t num_devices, int32_t num_blocks) {
  const int32_t blocks_per_rank =
      std::max<int32_t>(1, num_blocks / static_cast<int32_t>(num_devices));
  const absl::Span<const Shape> output_shapes = GetOutputShapes(instr);
  std::vector<llvm::SmallVector<int64_t>> tiles;
  tiles.reserve(output_shapes.size());
  for (const Shape& output_shape : output_shapes) {
    ABSL_ASSIGN_OR_RETURN(llvm::SmallVector<int64_t> tile_sizes,
                     GetCollectiveOutputTile(output_shape, collective_dim,
                                             num_devices, blocks_per_rank));
    tiles.push_back(std::move(tile_sizes));
  }
  return tiles;
}

}  // namespace gpu
}  // namespace xla
