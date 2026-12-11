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

#include "xla/backends/gpu/hlo/analysis/cost_model/collective_interpolator.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/functional/overload.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/default_collective_perf_table.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profile.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profiles.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/interpolator.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/replica_group.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

namespace {

absl::string_view GetDefaultCollectivePerfTable() {
  const struct FileToc* toc = config::default_collective_perf_table_create();
  for (size_t i = 0; i < config::default_collective_perf_table_size(); ++i) {
    if (absl::string_view(toc[i].name) == "default_collective_perf_table.pb") {
      return absl::string_view(toc[i].data, toc[i].size);
    }
  }
  LOG(FATAL) << "Embedded file not found: default_collective_perf_table.pb";
}

static const DeviceHloInstructionProfiles& Profile() {
  static const DeviceHloInstructionProfiles* profile = []() {
    auto* profile = new DeviceHloInstructionProfiles();
    CHECK(profile->ParseFromArray(GetDefaultCollectivePerfTable().data(),
                                  GetDefaultCollectivePerfTable().size()))
        << "Cannot parse a default profile.";
    return profile;
  }();
  return *profile;
}

constexpr int64_t kMaxDefaultTransferSizeBytes = 1 << 30;

constexpr int64_t kMinDefaultTransferSizeBytes = 1 << 10;

constexpr int64_t kMaxDefaultNumberOfParticipatingDevices = 8;

constexpr int64_t kMinDefaultNumberOfParticipatingDevices = 2;

// Collective op specification info, for all-gather, all-reduce, reduce-scatter,
// etc.
struct CollectiveOpSpecInfo {
  CollectiveDeviceList collective_device_list;
  GPUCommunicationType collective_comm;
};

// Collective permute op specification info, for collective-permute, etc.
struct PermuteOpSpecInfo {
  CollectivePermuteCostModelType permute_type;
};

struct InterpolationSpecification {
  HloOpcode opcode;
  int64_t num_devices;
  int64_t transfer_size;
  PrimitiveType data_type;
  std::variant<CollectiveOpSpecInfo, PermuteOpSpecInfo> collective_params;
};

// Returns number of participating devices in an input `device_list`. Supports
// only `iota_replica_group_list`.
absl::StatusOr<int> GetNumParticipatingDevices(
    const CollectiveDeviceListBase& device_list) {
  if (device_list.version() != CollectiveDeviceListVersion::kIota &&
      device_list.version() != CollectiveDeviceListVersion::kListOfLists) {
    return absl::FailedPreconditionError(
        "Only iota or list of lists device assignment is supported.");
  }
  return device_list.num_devices_per_group();
}

absl::StatusOr<InterpolationSpecification> Spec(
    int num_devices_per_partition, const HloInstructionProfile& profile,
    const se::DeviceDescription& device_info) {
  auto module = CollectiveInterpolator::ConstructModule(profile);
  if (module == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Cannot construct module from profile: ", profile.DebugString()));
  }
  auto instr = module->entry_computation()->root_instruction();

  if (instr->opcode() == HloOpcode::kCollectivePermute) {
    auto* cp = Cast<HloCollectivePermuteInstruction>(instr);
    GpuHloCostAnalysis analysis(GpuHloCostAnalysis::Options(), device_info);
    ABSL_RETURN_IF_ERROR(cp->Accept(&analysis));
    int64_t bytes_transferred = analysis.BytesTransferred(*cp);
    CollectivePermuteCostModelType permute_type =
        GetCollectivePermuteCostModelType(*cp, num_devices_per_partition);
    VLOG(10) << "Spec permute_type: " << static_cast<int>(permute_type);
    return InterpolationSpecification{/*opcode=*/cp->opcode(),
                                      /*num_devices=*/2,
                                      /*transfer_size=*/bytes_transferred,
                                      /*data_type=*/cp->shape().element_type(),
                                      /*collective_params=*/
                                      PermuteOpSpecInfo{permute_type}};
  }

  auto collective = Cast<HloCollectiveInstruction>(instr);
  GpuHloCostAnalysis analysis(GpuHloCostAnalysis::Options(), device_info);
  ABSL_RETURN_IF_ERROR(collective->Accept(&analysis));
  int64_t bytes_transferred = analysis.BytesTransferred(*collective);
  ABSL_ASSIGN_OR_RETURN(GPUCommunicationType comm,
                   CommunicationType(num_devices_per_partition, *collective,
                                     device_info.gpu_compute_capability()));
  ABSL_ASSIGN_OR_RETURN(int num_devices,
                   GetNumParticipatingDevices(*collective->device_list()));

  CollectiveDeviceList list_of_devices =
      ConvertToV1CollectiveDeviceList(*collective->device_list());

  return InterpolationSpecification{
      /*opcode=*/collective->opcode(),
      /*num_devices=*/num_devices,
      /*transfer_size=*/bytes_transferred,
      /*data_type=*/collective->shape().element_type(),
      /*collective_params=*/
      CollectiveOpSpecInfo{list_of_devices, comm}};
}

std::optional<CollectiveDeviceList> ParseCollectiveDeviceList(
    const HloInstructionProfile& profile) {
  absl::StatusOr<IotaReplicaGroupList> iota = IotaReplicaGroupList::FromProto(
      profile.instruction().iota_collective_device_list());
  if (!iota.ok()) {
    VLOG(1) << "Cannot parse iota collective device list: " << iota.status()
            << " " << profile.DebugString();
    return std::nullopt;
  }
  return CollectiveDeviceList(iota->flattened_replica_groups());
}

std::unique_ptr<HloModule> AllReduceModule(
    const HloInstructionProfile& profile) {
  HloModuleConfig config;
  auto module = std::make_unique<HloModule>("m", config);
  auto shape = Shape::FromProto(profile.instruction().shape());
  if (!shape.ok()) {
    VLOG(1) << "Cannot parse shape: " << profile.DebugString();
    return nullptr;
  }

  HloComputation::Builder wrapped_computation("wrapped_computation");
  HloComputation::Builder entry_builder("entry");
  Shape s(shape->element_type(), /*dimensions=*/{});
  HloInstruction* a = wrapped_computation.AddInstruction(
      HloInstruction::CreateParameter(0, s, "p0.1"));
  HloInstruction* b = wrapped_computation.AddInstruction(
      HloInstruction::CreateParameter(1, s, "p0.2"));
  // We are just assuming some wrapped computation, we do not save this
  // information with performance tables for now so it does not matter what
  // to_apply op we construct here.
  wrapped_computation.AddInstruction(
      HloInstruction::CreateBinary(s, HloOpcode::kAdd, a, b));

  std::optional<CollectiveDeviceList> collective_device_list =
      ParseCollectiveDeviceList(profile);
  if (!collective_device_list.has_value()) {
    return nullptr;
  }

  HloComputation* subcomp =
      module->AddEmbeddedComputation(wrapped_computation.Build());
  HloInstruction* p0 = entry_builder.AddInstruction(
      HloInstruction::CreateParameter(0, *shape, "p0"));
  entry_builder.AddInstruction(HloInstruction::CreateAllReduce(
      *shape, {p0}, subcomp,
      std::make_shared<CollectiveDeviceList>(
          *std::move(collective_device_list)),
      profile.instruction().constrain_layout(),
      profile.instruction().channel_id(),
      profile.instruction().use_global_device_ids()));
  module->AddEntryComputation(entry_builder.Build());
  return module;
}

std::unique_ptr<HloModule> ReduceScatterModule(
    const HloInstructionProfile& profile) {
  HloModuleConfig config;
  auto module = std::make_unique<HloModule>("m", config);
  auto shape = Shape::FromProto(profile.instruction().shape());
  if (!shape.ok()) {
    VLOG(1) << "Cannot parse shape: " << profile.DebugString();
    return nullptr;
  }

  HloComputation::Builder wrapped_computation("wrapped_computation");
  HloComputation::Builder entry_builder("entry");
  Shape s(shape->element_type(), /*dimensions=*/{});
  HloInstruction* a = wrapped_computation.AddInstruction(
      HloInstruction::CreateParameter(0, s, "p0.1"));
  HloInstruction* b = wrapped_computation.AddInstruction(
      HloInstruction::CreateParameter(1, s, "p0.2"));
  // We are just assuming some wrapped computation, we do not save this
  // information with performance tables for now so it does not matter what
  // to_apply op we construct here.
  wrapped_computation.AddInstruction(
      HloInstruction::CreateBinary(s, HloOpcode::kAdd, a, b));

  std::optional<CollectiveDeviceList> collective_device_list =
      ParseCollectiveDeviceList(profile);
  if (!collective_device_list.has_value()) {
    return nullptr;
  }

  HloComputation* subcomp =
      module->AddEmbeddedComputation(wrapped_computation.Build());
  if (shape->dimensions().size() != 1) {
    VLOG(1) << "Unsupported number of dimensions: " << profile.DebugString();
    return nullptr;
  }
  std::vector<int64_t> new_dims(shape->dimensions().begin(),
                                shape->dimensions().end());
  auto num_participating_devices =
      GetNumParticipatingDevices(*collective_device_list);
  if (!num_participating_devices.ok()) {
    VLOG(1) << "Cannot get num participating devices: "
            << profile.DebugString();
    return nullptr;
  }
  new_dims[0] = new_dims.front() * *num_participating_devices;
  Shape p_shape = ShapeUtil::MakeShape(shape->element_type(), new_dims);
  HloInstruction* p0 = entry_builder.AddInstruction(
      HloInstruction::CreateParameter(0, p_shape, "p0"));
  entry_builder.AddInstruction(HloInstruction::CreateReduceScatter(
      *shape, {p0}, subcomp,
      std::make_shared<CollectiveDeviceList>(
          *std::move(collective_device_list)),
      profile.instruction().constrain_layout(),
      profile.instruction().channel_id(),
      profile.instruction().use_global_device_ids(),
      /*scatter_dimension=*/0));
  module->AddEntryComputation(entry_builder.Build());
  return module;
}

std::unique_ptr<HloModule> AllGatherModule(
    const HloInstructionProfile& profile) {
  HloModuleConfig config;
  auto module = std::make_unique<HloModule>("m", config);
  auto shape = Shape::FromProto(profile.instruction().shape());
  if (!shape.ok()) {
    VLOG(1) << "Cannot parse shape: " << profile.DebugString();
    return nullptr;
  }

  HloComputation::Builder entry_builder("entry");

  std::optional<CollectiveDeviceList> collective_device_list =
      ParseCollectiveDeviceList(profile);
  if (!collective_device_list.has_value()) {
    return nullptr;
  }

  if (shape->dimensions().size() != 1) {
    VLOG(1) << "Unsupported number of dimensions: " << profile.DebugString();
    return nullptr;
  }
  auto num_participating_devices =
      GetNumParticipatingDevices(*collective_device_list);
  if (!num_participating_devices.ok()) {
    VLOG(1) << "Cannot get num participating devices: "
            << profile.DebugString();
    return nullptr;
  }
  std::vector<int64_t> new_dims(shape->dimensions().begin(),
                                shape->dimensions().end());
  new_dims[0] = new_dims.front() / *num_participating_devices;
  Shape p_shape = ShapeUtil::MakeShape(shape->element_type(), new_dims);
  HloInstruction* p0 = entry_builder.AddInstruction(
      HloInstruction::CreateParameter(0, p_shape, "p0"));
  entry_builder.AddInstruction(HloInstruction::CreateAllGather(
      *shape, {p0}, /*all_gather_dimension=*/0,
      std::make_shared<CollectiveDeviceList>(
          *std::move(collective_device_list)),
      profile.instruction().constrain_layout(),
      profile.instruction().channel_id(),
      profile.instruction().use_global_device_ids()));
  module->AddEntryComputation(entry_builder.Build());
  return module;
}

std::unique_ptr<HloModule> AllToAllModule(
    const HloInstructionProfile& profile) {
  HloModuleConfig config;
  auto module = std::make_unique<HloModule>("m", config);
  auto shape = Shape::FromProto(profile.instruction().shape());
  if (!shape.ok()) {
    VLOG(1) << "Cannot parse shape: " << profile.DebugString();
    return nullptr;
  }

  HloComputation::Builder entry_builder("entry");
  std::optional<CollectiveDeviceList> collective_device_list =
      ParseCollectiveDeviceList(profile);
  if (!collective_device_list.has_value()) {
    return nullptr;
  }

  HloInstruction* p0 = entry_builder.AddInstruction(
      HloInstruction::CreateParameter(0, *shape, "p0"));
  entry_builder.AddInstruction(HloInstruction::CreateAllToAll(
      *shape, {p0},
      std::make_shared<CollectiveDeviceList>(
          *std::move(collective_device_list)),
      profile.instruction().constrain_layout(),
      profile.instruction().channel_id(),
      profile.instruction().use_global_device_ids()));
  module->AddEntryComputation(entry_builder.Build());
  return module;
}

std::unique_ptr<HloModule> CollectivePermuteModule(
    const HloInstructionProfile& profile) {
  HloModuleConfig config;

  auto module = std::make_unique<HloModule>("m", config);
  absl::StatusOr<Shape> shape = Shape::FromProto(profile.instruction().shape());
  if (!shape.ok()) {
    VLOG(1) << "Cannot parse shape: " << profile.DebugString();
    return nullptr;
  }

  HloComputation::Builder entry_builder("entry");
  HloInstruction* p0 = entry_builder.AddInstruction(
      HloInstruction::CreateParameter(0, *shape, "p0"));
  std::vector<std::pair<int64_t, int64_t>> pairs;
  for (const auto& pair : profile.instruction().source_target_pairs()) {
    pairs.push_back({pair.source(), pair.target()});
  }
  entry_builder.AddInstruction(HloInstruction::CreateCollectivePermute(
      *shape, p0, pairs, profile.instruction().channel_id()));
  module->AddEntryComputation(entry_builder.Build());
  return module;
}

std::optional<std::unique_ptr<CollectiveDeviceListBase>> CanonicalDeviceList(
    const HloCollectiveInstruction& instr) {
  const CollectiveDeviceListBase& device_list = *instr.device_list();
  if (device_list.version() == CollectiveDeviceListVersion::kIota) {
    return device_list.Clone();
  }

  auto num_groups_and_devices = GetReplicaGroupCountAndSize(&instr);
  if (!num_groups_and_devices.ok() || !num_groups_and_devices->has_value()) {
    VLOG(1) << "Failed to determine a number of devices participating in "
               "the collective: "
            << instr.ToString();
    return std::nullopt;
  }

  IotaReplicaGroupList iota((*num_groups_and_devices)->first,
                            (*num_groups_and_devices)->second);
  return std::make_unique<CollectiveDeviceList>(
      iota.flattened_replica_groups());
}

HloOpcode AsyncToSyncOpcode(const HloCollectiveInstruction& instr) {
  HloOpcode opcode = instr.opcode();
  switch (opcode) {
    case HloOpcode::kAllGatherStart:
      return HloOpcode::kAllGather;
    case HloOpcode::kAllReduceStart:
      return HloOpcode::kAllReduce;
    case HloOpcode::kAsyncStart:
      if (instr.async_wrapped_opcode() == HloOpcode::kReduceScatter) {
        return HloOpcode::kReduceScatter;
      };
      break;
    default:
      break;
  }
  return opcode;
}

absl::StatusOr<HloInstructionProfileList> ReadDefaultProfiles(
    const se::DeviceDescription& device_info) {
  std::string key = HloOpProfiles::GetDeviceSpecificProfileName(device_info);
  // B300 has the same NVLink domain connectivity as B200. They can share the
  // same table since the performance table only covers the NVLink domain.
  if (key == "sm_103_B300") {
    key = "sm_100_B200";
  }

  if (!Profile().entries().contains(key)) {
    return absl::NotFoundError(absl::StrCat("Cannot find key: ", key));
  }
  return Profile().entries().at(key);
}

int64_t GetBytesTransferred(const HloInstruction& instr,
                            const se::DeviceDescription& device_info,
                            const GpuHloCostAnalysis* analysis) {
  if (analysis != nullptr) {
    return analysis->BytesTransferred(instr);
  }
  GpuHloCostAnalysis adhoc(GpuHloCostAnalysis::Options(), device_info);
  CHECK_OK(instr.Accept(&adhoc));
  return adhoc.BytesTransferred(instr);
}

bool RequiresAccumulation(HloOpcode opcode) {
  switch (opcode) {
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kAllReduce:
    case HloOpcode::kReduceScatter:
      return true;
    default:
      return false;
  }
}

absl::StatusOr<std::unique_ptr<
    absl::flat_hash_map<CollectiveInterpolator::ExactInterpolatorKey,
                        std::unique_ptr<InterpolatorBase<int64_t, 1>>>>>
ConstructExactInterpolators(int num_devices_per_partition,
                            const HloInstructionProfileList& profiles,
                            const se::DeviceDescription& device_info) {
  auto exact_interpolators = std::make_unique<
      absl::flat_hash_map<CollectiveInterpolator::ExactInterpolatorKey,
                          std::unique_ptr<InterpolatorBase<int64_t, 1>>>>();

  for (auto& profile : profiles.entries()) {
    ABSL_ASSIGN_OR_RETURN(InterpolationSpecification spec,
                     Spec(num_devices_per_partition, profile, device_info));
    // Construct exact interpolators.
    CollectiveInterpolator::ExactInterpolatorKey exact_key = std::visit(
        absl::Overload{[&](PermuteOpSpecInfo permute_op_info) {
                         return CollectiveInterpolator::ExactInterpolatorKey{
                             /*opcode=*/spec.opcode,
                             /*collective_params=*/permute_op_info.permute_type,
                             /*data_type=*/std::nullopt};
                       },
                       [&](const CollectiveOpSpecInfo& op_info) {
                         return CollectiveInterpolator::ExactInterpolatorKey{
                             /*opcode=*/spec.opcode,
                             /*collective_params=*/
                             op_info.collective_device_list,
                             /*data_type=*/
                             RequiresAccumulation(spec.opcode)
                                 ? std::make_optional(spec.data_type)
                                 : std::nullopt};
                       }},
        spec.collective_params);
    auto exact_it = exact_interpolators->find(exact_key);
    if (exact_it == exact_interpolators->end()) {
      auto interpolator = std::make_unique<
          EuclideanComplementInterpolator<int64_t, 1>>(
          /*next_context=*/std::array<int64_t, 1>{-1},
          /*next_power_context=*/std::array<int64_t, 1>{1},
          /*max_context=*/std::array<int64_t, 1>{kMaxDefaultTransferSizeBytes},
          /*min_context=*/std::array<int64_t, 1>{kMinDefaultTransferSizeBytes});

      (*exact_interpolators)[exact_key] = std::move(interpolator);
    }
    std::array<int64_t, 1> exact_point = {spec.transfer_size};
    exact_interpolators->at(exact_key)->Add(
        exact_point, profile.network_throughput_bytes_per_sec());
  }
  return exact_interpolators;
}

absl::StatusOr<std::unique_ptr<
    absl::flat_hash_map<CollectiveInterpolator::ExactInterpolatorKey,
                        std::unique_ptr<InterpolatorBase<int64_t, 1>>>>>
ConstructExactNNInterpolators(int num_devices_per_partition,
                              const HloInstructionProfileList& profiles,
                              const se::DeviceDescription& device_info) {
  VLOG(10) << "ConstructExactNNInterpolators called.";
  auto exact_interpolators = std::make_unique<
      absl::flat_hash_map<CollectiveInterpolator::ExactInterpolatorKey,
                          std::unique_ptr<InterpolatorBase<int64_t, 1>>>>();

  for (auto& profile : profiles.entries()) {
    VLOG(10) << "Processing profile: " << profile.DebugString();
    ABSL_ASSIGN_OR_RETURN(InterpolationSpecification spec,
                     Spec(num_devices_per_partition, profile, device_info));
    std::visit(absl::Overload{
                   [&](PermuteOpSpecInfo permute_op_info) {
                     VLOG(10) << "  Spec: opcode=" << spec.opcode
                              << ", num_devices=" << spec.num_devices
                              << ", transfer_size=" << spec.transfer_size
                              << ", data_type=" << spec.data_type
                              << ", permute_type="
                              << static_cast<int>(permute_op_info.permute_type);
                   },
                   [&](const CollectiveOpSpecInfo& op_info) {
                     VLOG(10) << "  Spec: opcode=" << spec.opcode
                              << ", num_devices=" << spec.num_devices
                              << ", transfer_size=" << spec.transfer_size
                              << ", data_type=" << spec.data_type
                              << ", permute_type=nullopt";
                   }},
               spec.collective_params);

    // Construct exact interpolators.
    CollectiveInterpolator::ExactInterpolatorKey exact_key = std::visit(
        absl::Overload{[&](PermuteOpSpecInfo permute_op_info) {
                         return CollectiveInterpolator::ExactInterpolatorKey{
                             /*opcode=*/spec.opcode,
                             /*collective_params=*/permute_op_info.permute_type,
                             /*data_type=*/std::nullopt};
                       },
                       [&](const CollectiveOpSpecInfo& op_info) {
                         return CollectiveInterpolator::ExactInterpolatorKey{
                             /*opcode=*/spec.opcode,
                             /*collective_params=*/
                             op_info.collective_device_list,
                             /*data_type=*/spec.data_type};
                       }},
        spec.collective_params);
    VLOG(10) << "  Constructed exact_key: opcode=" << exact_key.opcode
             << ", data_type="
             << (exact_key.data_type.has_value()
                     ? std::to_string(static_cast<int>(*exact_key.data_type))
                     : "nullopt");

    auto exact_it = exact_interpolators->find(exact_key);
    if (exact_it == exact_interpolators->end()) {
      VLOG(10) << "  Exact interpolator not found for key, creating new one.";
      auto interpolator =
          std::make_unique<EuclideanNNInterpolator<int64_t, 1>>();
      (*exact_interpolators)[exact_key] = std::move(interpolator);
    } else {
      VLOG(10) << "  Exact interpolator found for key.";
    }
    std::array<int64_t, 1> exact_point = {spec.transfer_size};
    VLOG(10) << "  Adding point {" << exact_point[0] << "} with throughput: "
             << profile.network_throughput_bytes_per_sec();
    exact_interpolators->at(exact_key)->Add(
        exact_point, profile.network_throughput_bytes_per_sec());
  }
  VLOG(10) << "ConstructExactNNInterpolators finished. Total keys: "
           << exact_interpolators->size();
  return exact_interpolators;
}

absl::StatusOr<std::unique_ptr<
    absl::flat_hash_map<CollectiveInterpolator::FallbackInterpolatorKey,
                        std::unique_ptr<InterpolatorBase<int64_t, 2>>>>>
ConstructFallbackInterpolators(int num_devices_per_partition,
                               const HloInstructionProfileList& profiles,
                               const se::DeviceDescription& device_info) {
  auto fallback_interpolators = std::make_unique<
      absl::flat_hash_map<CollectiveInterpolator::FallbackInterpolatorKey,
                          std::unique_ptr<InterpolatorBase<int64_t, 2>>>>();

  for (auto& profile : profiles.entries()) {
    ABSL_ASSIGN_OR_RETURN(InterpolationSpecification spec,
                     Spec(num_devices_per_partition, profile, device_info));
    std::optional<GPUCommunicationType> collective_comm;
    std::visit(absl::Overload{[&](PermuteOpSpecInfo permute_op_info) {},
                              [&](const CollectiveOpSpecInfo& op_info) {
                                collective_comm = op_info.collective_comm;
                              }},
               spec.collective_params);

    if (!collective_comm.has_value()) {
      // Collective-permute uses exact interpolation only.
      continue;
    }

    CollectiveInterpolator::FallbackInterpolatorKey key{
        /*opcode=*/spec.opcode,
        /*communication_type=*/collective_comm.value(),
    };
    auto it = fallback_interpolators->find(key);
    if (it == fallback_interpolators->end()) {
      // For fallback interpolators, we initialize a EuclideanComplement
      // Interpolator with default min/max context values.
      auto interpolator =
          std::make_unique<EuclideanComplementInterpolator<int64_t, 2>>(
              /*next_context=*/std::array<int64_t, 2>{-1, -1},
              /*next_power_context=*/std::array<int64_t, 2>{1, 1},
              /*max_context=*/
              std::array<int64_t, 2>{kMaxDefaultTransferSizeBytes,
                                     kMaxDefaultNumberOfParticipatingDevices},
              /*min_context=*/
              std::array<int64_t, 2>{kMinDefaultTransferSizeBytes,
                                     kMinDefaultNumberOfParticipatingDevices});

      (*fallback_interpolators)[key] = std::move(interpolator);
    }
    std::array<int64_t, 2> point = {spec.transfer_size, spec.num_devices};
    fallback_interpolators->at(key)->Add(
        point, profile.network_throughput_bytes_per_sec());
  }
  return fallback_interpolators;
}

absl::StatusOr<std::unique_ptr<
    absl::flat_hash_map<CollectiveInterpolator::FallbackInterpolatorKey,
                        std::unique_ptr<InterpolatorBase<int64_t, 2>>>>>
ConstructFallbackNNInterpolators(int num_devices_per_partition,
                                 const HloInstructionProfileList& profiles,
                                 const se::DeviceDescription& device_info) {
  auto fallback_interpolators = std::make_unique<
      absl::flat_hash_map<CollectiveInterpolator::FallbackInterpolatorKey,
                          std::unique_ptr<InterpolatorBase<int64_t, 2>>>>();

  for (auto& profile : profiles.entries()) {
    ABSL_ASSIGN_OR_RETURN(InterpolationSpecification spec,
                     Spec(num_devices_per_partition, profile, device_info));
    std::optional<GPUCommunicationType> collective_comm;
    std::visit(absl::Overload{[&](PermuteOpSpecInfo permute_op_info) {},
                              [&](const CollectiveOpSpecInfo& op_info) {
                                collective_comm = op_info.collective_comm;
                              }},
               spec.collective_params);

    if (!collective_comm.has_value()) {
      // Collective-permute uses exact interpolation only.
      continue;
    }

    CollectiveInterpolator::FallbackInterpolatorKey key{
        /*opcode=*/spec.opcode,
        /*communication_type=*/collective_comm.value(),
    };
    auto it = fallback_interpolators->find(key);
    if (it == fallback_interpolators->end()) {
      // For fallback NN interpolators, we initialize a EuclideanNNInterpolator
      // without default min/max context values.
      auto interpolator =
          std::make_unique<EuclideanNNInterpolator<int64_t, 2>>();

      (*fallback_interpolators)[key] = std::move(interpolator);
    }
    std::array<int64_t, 2> point = {spec.transfer_size, spec.num_devices};
    fallback_interpolators->at(key)->Add(
        point, profile.network_throughput_bytes_per_sec());
  }
  return fallback_interpolators;
}

}  // namespace

// We can get rid of `analysis` being nullptr once we get rid of stats
// collection passes.
/*static*/ absl::StatusOr<std::unique_ptr<CollectiveInterpolator>>
CollectiveInterpolator::Create(int num_devices_per_partition,
                               const se::DeviceDescription& device_info,
                               const GpuHloCostAnalysis* analysis) {
  ABSL_ASSIGN_OR_RETURN(HloInstructionProfileList profiles,
                   ReadDefaultProfiles(device_info));
  int table_partition_size = profiles.partition_size() > 0
                                 ? profiles.partition_size()
                                 : num_devices_per_partition;

  ABSL_ASSIGN_OR_RETURN(
      auto exact_interpolators,
      ConstructExactInterpolators(table_partition_size, profiles, device_info));

  ABSL_ASSIGN_OR_RETURN(auto fallback_interpolators,
                   ConstructFallbackInterpolators(table_partition_size,
                                                  profiles, device_info));

  return std::unique_ptr<CollectiveInterpolator>(new CollectiveInterpolator(
      std::move(exact_interpolators), std::move(fallback_interpolators),
      device_info, num_devices_per_partition, analysis));
}

/*static*/ absl::StatusOr<std::unique_ptr<CollectiveInterpolator>>
CollectiveInterpolator::Create(int num_devices_per_partition,
                               const HloInstructionProfileList& profiles,
                               const se::DeviceDescription& device_info,
                               const GpuHloCostAnalysis* analysis) {
  int table_partition_size = profiles.partition_size() > 0
                                 ? profiles.partition_size()
                                 : num_devices_per_partition;
  ABSL_ASSIGN_OR_RETURN(auto exact_interpolators,
                   ConstructExactNNInterpolators(table_partition_size, profiles,
                                                 device_info));

  ABSL_ASSIGN_OR_RETURN(auto fallback_interpolators,
                   ConstructFallbackNNInterpolators(table_partition_size,
                                                    profiles, device_info));

  return std::unique_ptr<CollectiveInterpolator>(new CollectiveInterpolator(
      std::move(exact_interpolators), std::move(fallback_interpolators),
      device_info, num_devices_per_partition, analysis));
}

absl::StatusOr<absl::Duration> CollectiveInterpolator::EstimatedRuntime(
    const HloInstruction& instr) const {
  // Exact interpolation.
  int64_t bytes_transferred =
      GetBytesTransferred(instr, device_info_, analysis_);

  if (instr.opcode() == HloOpcode::kCollectivePermute ||
      instr.opcode() == HloOpcode::kCollectivePermuteStart) {
    auto* cp = Cast<HloCollectivePermuteInstruction>(&instr);
    const CollectivePermuteCostModelType& permute_type =
        GetCollectivePermuteCostModelType(
            *cp, /*num_devices_per_partition=*/cp->GetModule()
                     ->config()
                     .num_partitions());

    VLOG(10) << "EstimatedRuntime permute_type: "
             << static_cast<int>(permute_type)
             << " for instr: " << instr.ToString() << " num_partitions:"
             << cp->GetModule()->config().num_partitions();
    ExactInterpolatorKey exact_key{
        /*opcode=*/HloOpcode::kCollectivePermute,
        /*collective_params=*/permute_type,
        /*data_type=*/std::nullopt,
    };
    VLOG(10) << "Checking exact interpolator for CollectivePermute. Opcode: "
             << instr.opcode()
             << ", PermuteType: " << static_cast<int>(permute_type)
             << ", BytesTransferred: " << bytes_transferred;
    if (exact_interpolators_->contains(exact_key)) {
      VLOG(10) << "Exact interpolator found for CollectivePermute.";
      std::array<int64_t, 1> point({bytes_transferred});
      return absl::Seconds(1.0 * bytes_transferred /
                           exact_interpolators_->at(exact_key)->Eval(point));
    }
    VLOG(10) << "Exact interpolator NOT found for CollectivePermute.";
    return absl::NotFoundError(
        absl::StrCat("Cannot find key for instr: ", instr.ToString()));
  }
  auto* collective = Cast<HloCollectiveInstruction>(&instr);
  std::optional<std::unique_ptr<CollectiveDeviceListBase>> devices =
      CanonicalDeviceList(*collective);
  if (devices.has_value()) {
    CollectiveDeviceList list_of_devices =
        ConvertToV1CollectiveDeviceList(*devices.value());

    ExactInterpolatorKey exact_key{
        /*opcode=*/instr.opcode(),
        /*collective_params=*/list_of_devices,
        /*data_type=*/
        RequiresAccumulation(instr.opcode())
            ? std::make_optional(instr.shape().element_type())
            : std::nullopt,
    };

    if (exact_interpolators_->contains(exact_key)) {
      std::array<int64_t, 1> point({bytes_transferred});
      return absl::Seconds(1.0 * bytes_transferred /
                           exact_interpolators_->at(exact_key)->Eval(point));
    }
  }
  // No fallback needed for permute.
  if (instr.opcode() == HloOpcode::kCollectivePermute) {
    return absl::NotFoundError(
        absl::StrCat("Cannot find key for instr: ", instr.ToString()));
  }
  auto* channel_instr = Cast<HloChannelInstruction>(&instr);
  ABSL_ASSIGN_OR_RETURN(auto comm,
                   CommunicationType(num_devices_per_partition_, *channel_instr,
                                     device_info_.gpu_compute_capability()));
  ABSL_ASSIGN_OR_RETURN(auto num_devices, GetReplicaGroupCountAndSize(&instr));
  std::array<int64_t, 2> point({bytes_transferred, num_devices->second});
  HloOpcode opcode = instr.opcode();
  if (instr.opcode() == HloOpcode::kAllGatherStart) {
    opcode = HloOpcode::kAllGather;
  } else if (instr.opcode() == HloOpcode::kAllReduceStart) {
    opcode = HloOpcode::kAllReduce;
  } else if (instr.opcode() == HloOpcode::kAsyncStart) {
    if (instr.async_wrapped_opcode() == HloOpcode::kReduceScatter) {
      opcode = HloOpcode::kReduceScatter;
    }
  }

  CollectiveInterpolator::FallbackInterpolatorKey key{
      /*opcode=*/opcode,
      /*communication_type=*/comm,
  };
  if (!fallback_interpolators_->contains(key)) {
    return absl::NotFoundError(
        absl::StrCat("Cannot find key for instr: ", instr.ToString()));
  }
  return absl::Seconds(1.0 * bytes_transferred /
                       fallback_interpolators_->at(key)->Eval(point));
}

/*static*/ std::unique_ptr<HloModule> CollectiveInterpolator::ConstructModule(
    const HloInstructionProfile& profile) {
  switch (*StringToHloOpcode(profile.instruction().opcode())) {
    case HloOpcode::kCollectivePermute:
      return CollectivePermuteModule(profile);
    case HloOpcode::kAllReduce:
    case HloOpcode::kAllReduceStart:
      return AllReduceModule(profile);
    case HloOpcode::kReduceScatter:
      return ReduceScatterModule(profile);
    case HloOpcode::kAllGather:
    case HloOpcode::kAllGatherStart:
      return AllGatherModule(profile);
    case HloOpcode::kAllToAll:
      return AllToAllModule(profile);
    default:
      LOG(FATAL) << "Unsupported profile instruction: "
                 << profile.DebugString();
  }
  return nullptr;
}

}  // namespace xla::gpu
