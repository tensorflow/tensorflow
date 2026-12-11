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

#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profiles.h"

#include <array>
#include <memory>
#include <string>
#include <utility>

#include "absl/log/check.h"
#include "absl/memory/memory.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/text_format.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profile.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profiles_data.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "tsl/platform/protobuf.h"

namespace xla {
namespace gpu {

/*static*/ const HloOpProfiles& HloOpProfiles::Singleton() {
  static const auto* hlo_op_profiles =
      HloOpProfiles::Load(kDeviceHloOpProfiles,
                          /*default_profile_name=*/"sm_86")
          .release();
  return *hlo_op_profiles;
}

/*static*/ std::string HloOpProfiles::GetProfileName(
    const stream_executor::DeviceDescription& device_info) {
  if (auto* ptr =
          device_info.gpu_compute_capability().cuda_compute_capability()) {
    return absl::StrCat("sm_", ptr->major, ptr->minor);
  }
  if (auto* ptr =
          device_info.gpu_compute_capability().rocm_compute_capability()) {
    return ptr->gfx_version();
  }
  return "<unknown>";
}

/*static*/ std::string HloOpProfiles::GetDeviceSpecificProfileName(
    const stream_executor::DeviceDescription& device_info) {
  std::string profile_name = GetProfileName(device_info);
  std::array<absl::string_view, 2> candidates;
  if (profile_name == "sm_100") {
    candidates = {"GB200", "B200"};
  } else if (profile_name == "sm_103") {
    candidates = {"GB300", "B300"};
  } else {
    return profile_name;
  }
  const auto tokens =
      absl::StrSplit(device_info.name(), ' ', absl::SkipEmpty());
  absl::string_view device;
  for (absl::string_view candidate : candidates) {
    for (absl::string_view token : tokens) {
      if (token == candidate) {
        device = candidate;
      }
    }
  }
  if (!device.empty()) {
    absl::StrAppend(&profile_name, "_", device);
  }
  absl::string_view previous_token;
  for (absl::string_view token : tokens) {
    if (previous_token == "MIG") {
      absl::StrAppend(&profile_name, "_", token);
    }
    previous_token = token;
  }
  return profile_name;
}

/*static*/ std::unique_ptr<HloOpProfiles> HloOpProfiles::Load(
    absl::string_view profiles_text_proto,
    absl::string_view default_profile_name) {
  ProfilesNestedMap profiles_map;
  DeviceHloInstructionProfiles all_device_profiles;
  CHECK(tsl::protobuf::TextFormat::ParseFromString(profiles_text_proto,
                                                   &all_device_profiles));
  for (const auto& device_profile : all_device_profiles.entries()) {
    for (const auto& entry : device_profile.second.entries()) {
      auto op_code = StringToHloOpcode(entry.instruction().opcode()).value();
      auto element_type = entry.instruction().shape().element_type();

      profiles_map[device_profile.first][std::make_pair(
          op_code, element_type)] = entry.clock_cycles();
    }
  }
  return absl::WrapUnique(
      new HloOpProfiles(std::move(profiles_map), default_profile_name));
}

const HloOpProfiles::HloOpProfile& HloOpProfiles::GetProfile(
    const stream_executor::DeviceDescription& device_info) const {
  auto it = profiles_.find(GetProfileName(device_info));
  if (it != profiles_.end()) {
    return it->second;
  }
  return default_profile_;
}

}  // namespace gpu
}  // namespace xla
