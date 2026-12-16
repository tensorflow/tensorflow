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

#include "xla/python/aggregate_profile.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/types/span.h"
#include "xla/backends/profiler/gpu/gpu_kernel_launch.pb.h"
#include "xla/backends/profiler/gpu/kernel_details_parser.h"
#include "xla/python/xplane_to_profile_instructions.h"
#include "tsl/profiler/protobuf/profiled_instructions.pb.h"

namespace xla {
namespace {

// Returns the `percentile` of `values`, which must not be empty.
double Percentile(std::vector<double> values, int percentile) {
  int index = 0;
  if (values.size() > 1) {
    absl::c_sort(values);
    index = percentile / 100.0 * (values.size() - 1);
  }
  return values[index];
}

// The platform-specific info recorded for one instruction across profiles.
struct PlatformSpecificInfo {
  // GPU profiles: the kernels from all profiles.
  profiler::GpuKernelCollector gpu_kernels;
  // The number of profiles that recorded the kernels of the instruction. A
  // kernel missing from some of them did not launch there and counts as 0 us.
  // Profiles that recorded no kernels, e.g. ones made before kernels were
  // recorded, are not counted.
  int64_t num_gpu_profiles = 0;
  // Other platforms: the first value seen.
  std::optional<google::protobuf::Any> other;
};

void AddPlatformSpecificInfo(const google::protobuf::Any& info,
                             PlatformSpecificInfo& merged) {
  // GPU profiles record the kernels each instruction launched; merge those
  // from all profiles.
  if (info.Is<profiler::GpuInstructionKernelsProto>()) {
    profiler::GpuInstructionKernelsProto kernels;
    if (info.UnpackTo(&kernels)) {
      ++merged.num_gpu_profiles;
      for (const profiler::GpuKernelLaunchProto& kernel : kernels.kernels()) {
        merged.gpu_kernels.Add(kernel);
      }
    }
    return;
  }
  if (!merged.other.has_value()) {
    merged.other = info;
  }
}

}  // namespace

void AggregateProfiledInstructionsProto(
    absl::Span<const tensorflow::profiler::ProfiledInstructionsProto> profiles,
    int percentile,
    tensorflow::profiler::ProfiledInstructionsProto* result_profile) {
  if (percentile < 0 || percentile > 100) {
    return;
  }

  absl::flat_hash_map<std::string, HloLatencyInfo> hlo_latency_info;
  absl::flat_hash_map<std::string, PlatformSpecificInfo> platform_specific_info;
  // Store costs information from each profile to the hash map.
  for (const auto& profile : profiles) {
    for (const auto& cost : profile.costs()) {
      hlo_latency_info[cost.name()].durations.emplace_back(cost.cost_us());
      if (cost.has_platform_specific_info()) {
        AddPlatformSpecificInfo(cost.platform_specific_info(),
                                platform_specific_info[cost.name()]);
      }
    }
  }
  for (const auto& iter : hlo_latency_info) {
    auto* cost = result_profile->add_costs();
    cost->set_cost_us(Percentile(iter.second.durations, percentile));
    cost->set_name(iter.first);
    auto it = platform_specific_info.find(iter.first);
    if (it == platform_specific_info.end()) {
      continue;
    }
    if (it->second.num_gpu_profiles > 0) {
      // GPU profiles: like the cost, each kernel's duration is the percentile
      // across the profiles that recorded the instruction's kernels, with 0 us
      // for those in which the kernel did not launch.
      const int64_t num_gpu_profiles = it->second.num_gpu_profiles;
      cost->mutable_platform_specific_info()->PackFrom(
          it->second.gpu_kernels.Build([&](absl::Span<const double> durations) {
            std::vector<double> values(durations.begin(), durations.end());
            if (values.size() < static_cast<size_t>(num_gpu_profiles)) {
              values.resize(num_gpu_profiles, 0.0);
            }
            return Percentile(std::move(values), percentile);
          }));
    } else if (it->second.other.has_value()) {
      *cost->mutable_platform_specific_info() = *it->second.other;
    }
  }
}

}  // namespace xla
