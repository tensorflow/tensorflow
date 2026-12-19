/* Copyright 2017 The OpenXLA Authors.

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
#include "xla/python/xplane_to_profile_instructions.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/profiler/gpu/gpu_kernel_launch.pb.h"
#include "xla/backends/profiler/gpu/kernel_details_parser.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_profiling_utils.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/types.h"
#include "xla/tsl/profiler/convert/xla_op_utils.h"
#include "xla/tsl/profiler/utils/file_system_utils.h"
#include "xla/tsl/profiler/utils/tf_xplane_visitor.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "xla/xla.pb.h"
#include "tsl/platform/protobuf.h"
#include "tsl/profiler/protobuf/profiled_instructions.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace xla {

namespace {

constexpr char kXPlanePb[] = "xplane.pb";

using tensorflow::profiler::XPlane;
using tensorflow::profiler::XSpace;
using tsl::profiler::CreateTfXPlaneVisitor;
using tsl::profiler::FindPlanesWithPrefix;
using tsl::profiler::FindPlaneWithName;
using tsl::profiler::GetStatTypeStr;
using tsl::profiler::HostEventType;
using tsl::profiler::IsInternalEvent;
using tsl::profiler::ProfilerJoinPath;
using tsl::profiler::StatType;
using tsl::profiler::XEventMetadataVisitor;
using tsl::profiler::XEventVisitor;
using tsl::profiler::XLineVisitor;
using tsl::profiler::XPlaneVisitor;
using tsl::profiler::XStatVisitor;
using xla::profiler::GpuInstructionKernelsProto;
using xla::profiler::GpuKernelCollector;
using xla::profiler::GpuKernelLaunchProto;
using xla::profiler::ParseKernelDetails;

struct HloLatencySpan {
  int64_t start_ps, end_ps;
  // The GPU kernels launched in the span, with their start times.
  std::vector<std::pair<int64_t, GpuKernelLaunchProto>> kernel_launches;
  // Whether the span launched a kernel whose details could not be parsed, so
  // `kernel_launches` is incomplete.
  bool has_unparsed_kernel = false;
};

struct HloOpInstance {
  std::string name_and_fingerprint;
  int64_t instance_id;

  bool operator==(const HloOpInstance& other) const = default;

  template <typename H>
  friend H AbslHashValue(H h, const HloOpInstance& op_instance) {
    return H::combine(std::move(h), op_instance.name_and_fingerprint,
                      op_instance.instance_id);
  }
};

// What the profile needs to know about an HLO module.
struct HloModuleInfo {
  // The fingerprint of the module before latency hiding scheduling.
  std::optional<std::string> fingerprint;
  // The name under which the latency hiding scheduler saw each instruction,
  // for instructions whose name differs, e.g. synchronous collectives created
  // from asynchronous ones after scheduling.
  absl::flat_hash_map<std::string, std::string> scheduling_names;
};

struct SumAndTotal {
  double sum = 0.0;
  int64_t total = 0;
  GpuKernelCollector kernels;
  // Whether some execution ran on a host whose profile does not record kernel
  // details, so its kernels are unknown.
  bool has_unrecorded_execution = false;
  // Whether some execution launched a kernel whose details could not be
  // parsed, so `kernels` is incomplete.
  bool has_unparsed_kernel = false;
};

// Records the latency of each HLO instruction in `hlo_latency_info`, the
// modules whose instructions it could not find a fingerprint for in
// `modules_without_fingerprint`, and sets `has_kernel_details` if any event
// carries kernel details.
void GetXPlaneLatencyInfo(
    const XPlaneVisitor& xplane,
    const absl::flat_hash_map<std::string, HloModuleInfo>& hlo_module_info,
    absl::flat_hash_map<HloOpInstance, HloLatencySpan>* hlo_latency_info,
    absl::btree_set<std::string>* modules_without_fingerprint,
    bool* has_kernel_details) {
  // Iterate events.
  xplane.ForEachLine([hlo_latency_info, &hlo_module_info,
                      modules_without_fingerprint,
                      has_kernel_details](const XLineVisitor& xline) {
    if (xline.DisplayName() == tsl::profiler::kXlaAsyncOpLineName) {
      return;
    }
    xline.ForEachEvent([hlo_latency_info, &hlo_module_info,
                        modules_without_fingerprint,
                        has_kernel_details](const XEventVisitor& xevent) {
      int64_t event_type =
          xevent.Type().value_or(HostEventType::kUnknownHostEventType);
      if (IsInternalEvent(event_type)) {
        return;
      }
      std::optional<std::string> hlo_name = std::nullopt;
      std::optional<std::string> hlo_module_name = std::nullopt;
      std::optional<int64_t> program_id = std::nullopt;
      std::optional<int64_t> scope_range_id = std::nullopt;
      bool has_details = false;
      std::optional<GpuKernelLaunchProto> kernel_launch = std::nullopt;

      auto for_each_stat = [&](const XStatVisitor& stat) {
        if (stat.ValueCase() == tsl::profiler::XStat::VALUE_NOT_SET) {
          return;
        }
        // Store latency information for HLOs.
        if (stat.Name() == GetStatTypeStr(StatType::kHloOp)) {
          hlo_name = stat.ToString();
        }
        if (stat.Name() == GetStatTypeStr(StatType::kProgramId)) {
          program_id = stat.IntValue();
        }
        if (stat.Name() == GetStatTypeStr(StatType::kHloModule)) {
          hlo_module_name = stat.ToString();
        }
        if (stat.Name() == GetStatTypeStr(StatType::kScopeRangeId)) {
          scope_range_id = stat.IntValue();
        }
        if (stat.Name() == GetStatTypeStr(StatType::kKernelDetails)) {
          has_details = true;
          kernel_launch = ParseKernelDetails(stat.StrOrRefValue());
        }
      };
      xevent.Metadata().ForEachStat(for_each_stat);
      xevent.ForEachStat(for_each_stat);
      if (!hlo_name.has_value() || !hlo_module_name.has_value()) {
        return;
      }

      std::string module_key = hlo_module_name.value();
      if (program_id.has_value()) {
        module_key = tsl::profiler::HloModuleNameWithProgramId(
            hlo_module_name.value(), program_id.value());
      }
      // Record the cost under the name that the scheduler uses.
      std::string key = hlo_name.value();
      if (auto it = hlo_module_info.find(module_key);
          it != hlo_module_info.end()) {
        const HloModuleInfo& info = it->second;
        if (auto name_it = info.scheduling_names.find(key);
            name_it != info.scheduling_names.end()) {
          key = name_it->second;
        }
        if (info.fingerprint.has_value()) {
          key = FingerprintedCostName(*info.fingerprint, key);
        } else {
          modules_without_fingerprint->insert(module_key);
        }
      } else {
        modules_without_fingerprint->insert(module_key);
      }
      // Store the enclosing [start, end] range for device activity with
      // this fingerprint + name + scope_id. This ensures that ops that
      // produce >1 activity fragment are accounted for properly, as the
      // fragments will share a scope_id but separate instances of the op
      // will not. If there is no scope_range_id, use the timestamp as a
      // ~unique key to disable merging spans.
      auto [it, inserted] = hlo_latency_info->try_emplace(
          HloOpInstance{key, scope_range_id.value_or(xevent.TimestampPs())},
          HloLatencySpan{xevent.TimestampPs(), xevent.EndTimestampPs()});
      if (!inserted) {
        it->second.start_ps =
            std::min(it->second.start_ps, xevent.TimestampPs());
        it->second.end_ps =
            std::max(it->second.end_ps, xevent.EndTimestampPs());
      }
      if (has_details) {
        *has_kernel_details = true;
        if (!kernel_launch.has_value()) {
          it->second.has_unparsed_kernel = true;
        }
      }
      if (kernel_launch.has_value()) {
        kernel_launch->set_kernel_name(xevent.Name());
        kernel_launch->set_duration_us(
            static_cast<double>(xevent.DurationPs()) / 1e6);
        it->second.kernel_launches.emplace_back(xevent.TimestampPs(),
                                                *std::move(kernel_launch));
      }
    });
  });
}

void GetXPlaneHloModuleInfo(
    const XPlaneVisitor& xplane,
    absl::flat_hash_map<std::string, HloModuleInfo>* hlo_module_info) {
  // Iterate events.
  xplane.ForEachEventMetadata([&](const XEventMetadataVisitor& event_metadata) {
    event_metadata.ForEachStat([&](const XStatVisitor& stat) {
      xla::HloProto hlo_proto;
      if (tsl::ParseProtoUnlimited(&hlo_proto, stat.BytesValue().data(),
                                   stat.BytesValue().size())) {
        const xla::HloModuleProto& hlo_module_proto = hlo_proto.hlo_module();

        HloModuleInfo info;
        info.fingerprint = GetHloModuleFingerprint(
            hlo_module_proto, HloModuleFingerprintStage::kBeforeScheduling);
        for (const xla::HloComputationProto& computation :
             hlo_module_proto.computations()) {
          for (const xla::HloInstructionProto& instruction :
               computation.instructions()) {
            const std::string& scheduling_name =
                instruction.metadata().scheduling_name();
            if (!scheduling_name.empty() &&
                scheduling_name != instruction.name()) {
              info.scheduling_names[instruction.name()] = scheduling_name;
            }
          }
        }
        if (info.fingerprint.has_value() || !info.scheduling_names.empty()) {
          std::string key_with_id = tsl::profiler::HloModuleNameWithProgramId(
              hlo_module_proto.name(), hlo_module_proto.id());
          (*hlo_module_info)[key_with_id] = std::move(info);
        }
      }
    });
  });
}

}  // namespace

absl::Status ConvertXplaneUnderLogdirToProfiledInstructionsProto(
    const std::string& logdir, tensorflow::profiler::ProfiledInstructionsProto*
                                   profiled_instructions_proto) {
  // Find the xplane files for each host under logdir.
  std::vector<std::string> children_path;
  ABSL_RETURN_IF_ERROR(tsl::Env::Default()->GetChildren(logdir, &children_path));
  if (children_path.empty()) {
    return absl::NotFoundError(
        absl::StrCat("Could not find file under: ", logdir));
  }
  std::vector<tensorflow::profiler::XSpace> xspaces;
  for (const std::string& child_path : children_path) {
    if (absl::StrContains(child_path, kXPlanePb)) {
      std::string xspace_path = ProfilerJoinPath(logdir, child_path);
      tensorflow::profiler::XSpace xspace;
      ABSL_RETURN_IF_ERROR(
          ReadBinaryProto(tsl::Env::Default(), xspace_path, &xspace));
      xspaces.push_back(xspace);
    }
  }

  return ConvertXplaneToProfiledInstructionsProto(std::move(xspaces),
                                                  profiled_instructions_proto);
}

absl::Status ConvertXplaneToProfiledInstructionsProto(
    std::vector<tensorflow::profiler::XSpace> xspaces,
    tensorflow::profiler::ProfiledInstructionsProto*
        profiled_instructions_proto,
    bool require_fingerprints) {
  absl::flat_hash_map<std::string, HloModuleInfo> hlo_module_info;
  absl::flat_hash_map<std::string, SumAndTotal> duration_stats;
  absl::btree_set<std::string> modules_without_fingerprint;
  // Iterate through each host.
  for (const XSpace& xspace : xspaces) {
    const XPlane* metadata_plane =
        FindPlaneWithName(xspace, tsl::profiler::kMetadataPlaneName);
    if (metadata_plane != nullptr) {
      XPlaneVisitor xplane = CreateTfXPlaneVisitor(metadata_plane);
      GetXPlaneHloModuleInfo(xplane, &hlo_module_info);
    }
    std::vector<const XPlane*> device_planes =
        FindPlanesWithPrefix(xspace, tsl::profiler::kGpuPlanePrefix);
    // We don't expect GPU and TPU planes and custom devices to be present in
    // the same XSpace.
    if (device_planes.empty()) {
      device_planes =
          FindPlanesWithPrefix(xspace, tsl::profiler::kTpuPlanePrefix);
    }
    if (device_planes.empty()) {
      device_planes =
          FindPlanesWithPrefix(xspace, tsl::profiler::kCustomPlanePrefix);
    }
    // Go over each device plane; hlo_latency_info is per-host to avoid
    // assuming scope_range_id is unique across hosts.
    absl::flat_hash_map<HloOpInstance, HloLatencySpan> hlo_latency_info;
    // Whether the host's profile records kernel details, which profiles made
    // before they were recorded do not.
    bool has_kernel_details = false;
    for (const XPlane* device_plane : device_planes) {
      XPlaneVisitor xplane = CreateTfXPlaneVisitor(device_plane);
      GetXPlaneLatencyInfo(xplane, hlo_module_info, &hlo_latency_info,
                           &modules_without_fingerprint, &has_kernel_details);
    }
    // Visit executions in time order so that each instruction's kernels are
    // recorded in the order they were first launched.
    std::vector<std::pair<const HloOpInstance*, HloLatencySpan*>> spans;
    spans.reserve(hlo_latency_info.size());
    for (auto& [key, span] : hlo_latency_info) {
      spans.emplace_back(&key, &span);
    }
    // Break ties on the end time and then on the map key, which is unique, so
    // that the order does not depend on the iteration order of
    // `hlo_latency_info`.
    absl::c_sort(spans, [](const auto& a, const auto& b) {
      return std::tie(a.second->start_ps, a.second->end_ps,
                      a.first->name_and_fingerprint, a.first->instance_id) <
             std::tie(b.second->start_ps, b.second->end_ps,
                      b.first->name_and_fingerprint, b.first->instance_id);
    });
    // The kernels each instruction launched on this host, with their start
    // times. Executions can overlap, so they are put in launch order across
    // all executions rather than execution by execution.
    absl::flat_hash_map<
        absl::string_view,
        std::vector<std::pair<int64_t, const GpuKernelLaunchProto*>>>
        kernel_launches;
    for (auto& [key, span] : spans) {
      SumAndTotal& stats = duration_stats[key->name_and_fingerprint];
      stats.sum += static_cast<double>(span->end_ps - span->start_ps) / 1e6;
      ++stats.total;
      stats.has_unrecorded_execution |= !has_kernel_details;
      stats.has_unparsed_kernel |= span->has_unparsed_kernel;
      auto& launches = kernel_launches[key->name_and_fingerprint];
      for (const auto& [start_ps, launch] : span->kernel_launches) {
        launches.emplace_back(start_ps, &launch);
      }
    }
    for (auto& [name, launches] : kernel_launches) {
      // Ties keep the order of `spans`, which is deterministic.
      absl::c_stable_sort(launches, [](const auto& a, const auto& b) {
        return a.first < b.first;
      });
      SumAndTotal& stats = duration_stats[name];
      for (const auto& [start_ps, launch] : launches) {
        stats.kernels.Add(*launch);
      }
    }
  }

  if (require_fingerprints && !modules_without_fingerprint.empty()) {
    return absl::FailedPreconditionError(absl::StrCat(
        "The profile has instructions of modules without a fingerprint, whose "
        "costs would apply to any module: ",
        absl::StrJoin(modules_without_fingerprint, ", ")));
  }

  // Get the mean duration for each hlo and store into the proto.
  for (const auto& [name, stats] : duration_stats) {
    auto* cost = profiled_instructions_proto->add_costs();
    cost->set_name(name);
    cost->set_cost_us(stats.sum / stats.total);
    if (stats.has_unparsed_kernel || stats.has_unrecorded_execution) {
      // The kernels are incomplete or unknown; an incomplete list would be
      // taken for a complete one.
      continue;
    }
    // Each kernel's time per execution of the instruction, averaged over all
    // of its executions. An empty list means the instruction launched no
    // kernels, which is recorded so that it is not mistaken for a profile
    // without kernel details.
    cost->mutable_platform_specific_info()->PackFrom(
        stats.kernels.Build([&](absl::Span<const double> durations_us) {
          return absl::c_accumulate(durations_us, 0.0) / stats.total;
        }));
  }

  return absl::OkStatus();
}

}  // namespace xla
