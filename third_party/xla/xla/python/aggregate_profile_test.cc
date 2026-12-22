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

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "google/protobuf/wrappers.pb.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/profiler/gpu/gpu_kernel_launch.pb.h"
#include "xla/tsl/platform/test.h"
#include "tsl/profiler/protobuf/profiled_instructions.pb.h"

namespace xla {
namespace {

using tensorflow::profiler::ProfiledInstructionsProto;
using ::xla::profiler::GpuInstructionKernelsProto;
using ::xla::profiler::GpuKernelLaunchProto;

TEST(AggregateProfiledInstructionsProtoTest, aggregateAndGetPercentile) {
  tensorflow::profiler::ProfiledInstructionsProto profile_a;
  {
    auto* cost_a = profile_a.add_costs();
    cost_a->set_cost_us(10);
    cost_a->set_name("reduce");
  }
  {
    auto* cost_a = profile_a.add_costs();
    cost_a->set_cost_us(30);
    cost_a->set_name("copy");
  }

  tensorflow::profiler::ProfiledInstructionsProto profile_c;
  {
    auto* cost_c = profile_c.add_costs();
    cost_c->set_cost_us(30);
    cost_c->set_name("reduce");
  }

  std::vector<tensorflow::profiler::ProfiledInstructionsProto> profiles = {
      profile_a, profile_c};

  std::vector<int> custom_call_costs = {0,  10, 20, 30, 40, 50,
                                        60, 70, 80, 90, 100};
  for (int cost : custom_call_costs) {
    tensorflow::profiler::ProfiledInstructionsProto profile_custom_call;
    {
      auto* cost_c = profile_custom_call.add_costs();
      cost_c->set_cost_us(cost);
      cost_c->set_name("custom-call");
    }

    profiles.push_back(profile_custom_call);
  }
  tensorflow::profiler::ProfiledInstructionsProto result_90th;
  AggregateProfiledInstructionsProto(absl::MakeConstSpan(profiles), 90,
                                     &result_90th);

  EXPECT_EQ(result_90th.costs_size(), 3);
  std::map<std::string, float> costs;
  for (const auto& cost : result_90th.costs()) {
    costs[cost.name()] = cost.cost_us();
  }
  EXPECT_EQ(costs["copy"], 30);
  EXPECT_EQ(costs["custom-call"], 90);
  EXPECT_EQ(costs["reduce"], 10);

  tensorflow::profiler::ProfiledInstructionsProto result_10th;
  AggregateProfiledInstructionsProto(absl::MakeConstSpan(profiles), 10,
                                     &result_10th);

  EXPECT_EQ(result_10th.costs_size(), 3);
  for (const auto& cost : result_10th.costs()) {
    costs[cost.name()] = cost.cost_us();
  }
  EXPECT_EQ(costs["copy"], 30);
  EXPECT_EQ(costs["custom-call"], 10);
  EXPECT_EQ(costs["reduce"], 10);
}

TEST(AggregateProfiledInstructionsProtoTest, getIncorrectPercentile) {
  tensorflow::profiler::ProfiledInstructionsProto profile_a;
  {
    auto* cost_a = profile_a.add_costs();
    cost_a->set_cost_us(10);
    cost_a->set_name("reduce");
  }

  std::vector<tensorflow::profiler::ProfiledInstructionsProto> profiles = {
      profile_a};
  tensorflow::profiler::ProfiledInstructionsProto result;
  AggregateProfiledInstructionsProto(absl::MakeConstSpan(profiles), -1,
                                     &result);
  EXPECT_EQ(result.costs_size(), 0);
  AggregateProfiledInstructionsProto(absl::MakeConstSpan(profiles), 101,
                                     &result);
  EXPECT_EQ(result.costs_size(), 0);

  AggregateProfiledInstructionsProto(absl::MakeConstSpan(profiles), 100,
                                     &result);
  EXPECT_EQ(result.costs_size(), 1);
}

GpuKernelLaunchProto Kernel(absl::string_view name, double duration_us) {
  GpuKernelLaunchProto kernel;
  kernel.set_kernel_name(name);
  kernel.set_num_blocks(128);
  kernel.set_duration_us(duration_us);
  return kernel;
}

TEST(AggregateProfiledInstructionsProtoTest, MergesKernelLaunches) {
  auto add_cost = [](ProfiledInstructionsProto& profile, absl::string_view name,
                     std::vector<GpuKernelLaunchProto> kernels) {
    auto* cost = profile.add_costs();
    cost->set_name(name);
    cost->set_cost_us(10);
    if (!kernels.empty()) {
      GpuInstructionKernelsProto info;
      for (GpuKernelLaunchProto& kernel : kernels) {
        *info.add_kernels() = std::move(kernel);
      }
      cost->mutable_platform_specific_info()->PackFrom(info);
    }
  };
  std::vector<ProfiledInstructionsProto> profiles(3);
  // A profile without kernels, e.g. one recorded before they were, does not
  // erase what the others recorded.
  add_cost(profiles[0], "gemm", {});
  add_cost(profiles[1], "gemm", {Kernel("nvjet", 10), Kernel("reduce", 1)});
  add_cost(profiles[2], "gemm", {Kernel("nvjet", 30)});
  add_cost(profiles[0], "copy", {});
  // Info of another type keeps its first value.
  auto add_other = [](ProfiledInstructionsProto& profile,
                      absl::string_view value) {
    google::protobuf::StringValue other;
    other.set_value(value);
    auto* cost = profile.add_costs();
    cost->set_name("other");
    cost->set_cost_us(10);
    cost->mutable_platform_specific_info()->PackFrom(other);
  };
  add_other(profiles[0], "first");
  add_other(profiles[1], "second");

  ProfiledInstructionsProto result;
  AggregateProfiledInstructionsProto(absl::MakeConstSpan(profiles), 100,
                                     &result);
  ASSERT_EQ(result.costs_size(), 3);
  for (const auto& cost : result.costs()) {
    if (cost.name() == "gemm") {
      GpuInstructionKernelsProto kernels;
      ASSERT_TRUE(cost.platform_specific_info().UnpackTo(&kernels));
      ASSERT_EQ(kernels.kernels_size(), 2);
      EXPECT_EQ(kernels.kernels(0).kernel_name(), "nvjet");
      // The 100th percentile across the profiles that recorded kernels.
      EXPECT_EQ(kernels.kernels(0).duration_us(), 30);
      EXPECT_EQ(kernels.kernels(0).num_blocks(), 128);
      EXPECT_EQ(kernels.kernels(1).kernel_name(), "reduce");
      EXPECT_EQ(kernels.kernels(1).duration_us(), 1);
    } else if (cost.name() == "other") {
      google::protobuf::StringValue other;
      ASSERT_TRUE(cost.platform_specific_info().UnpackTo(&other));
      EXPECT_EQ(other.value(), "first");
    } else {
      EXPECT_EQ(cost.name(), "copy");
      EXPECT_FALSE(cost.has_platform_specific_info());
    }
  }
}

TEST(AggregateProfiledInstructionsProtoTest,
     KernelMissingFromAProfileWithKernelsCountsAsZero) {
  auto add_cost = [](ProfiledInstructionsProto& profile,
                     std::vector<GpuKernelLaunchProto> kernels) {
    auto* cost = profile.add_costs();
    cost->set_name("while");
    cost->set_cost_us(100);
    if (!kernels.empty()) {
      GpuInstructionKernelsProto info;
      for (GpuKernelLaunchProto& kernel : kernels) {
        *info.add_kernels() = std::move(kernel);
      }
      cost->mutable_platform_specific_info()->PackFrom(info);
    }
  };

  std::vector<ProfiledInstructionsProto> profiles(6);
  add_cost(profiles[0], {Kernel("main", 10), Kernel("aux", 50)});
  add_cost(profiles[1], {Kernel("main", 10), Kernel("aux", 70)});
  add_cost(profiles[2], {Kernel("main", 10)});
  add_cost(profiles[3], {});
  add_cost(profiles[4], {});
  add_cost(profiles[5], {});

  auto aux_duration_us = [&](int percentile) {
    ProfiledInstructionsProto result;
    AggregateProfiledInstructionsProto(absl::MakeConstSpan(profiles),
                                       percentile, &result);
    EXPECT_EQ(result.costs_size(), 1);
    GpuInstructionKernelsProto kernels;
    EXPECT_TRUE(result.costs(0).platform_specific_info().UnpackTo(&kernels));
    EXPECT_EQ(kernels.kernels_size(), 2);
    EXPECT_EQ(kernels.kernels(1).kernel_name(), "aux");
    return kernels.kernels(1).duration_us();
  };
  // Durations {0, 50, 70}.
  EXPECT_EQ(aux_duration_us(0), 0);
  EXPECT_EQ(aux_duration_us(50), 50);
  EXPECT_EQ(aux_duration_us(100), 70);

  // A kernel that launched in only one of the profiles has a median of 0.
  profiles[1].clear_costs();
  add_cost(profiles[1], {Kernel("main", 10)});
  EXPECT_EQ(aux_duration_us(50), 0);
  EXPECT_EQ(aux_duration_us(100), 50);
}

TEST(AggregateProfiledInstructionsProtoTest, KeepsInstructionWithoutKernels) {
  // Profiles that recorded that the instruction launched no kernels.
  std::vector<ProfiledInstructionsProto> profiles(2);
  for (ProfiledInstructionsProto& profile : profiles) {
    auto* cost = profile.add_costs();
    cost->set_name("copy");
    cost->set_cost_us(1);
    cost->mutable_platform_specific_info()->PackFrom(
        GpuInstructionKernelsProto());
  }
  // A profile that ran the kernel once does not outweigh one that did not.
  auto* cost = profiles[1].mutable_costs(0);
  GpuInstructionKernelsProto info;
  *info.add_kernels() = Kernel("aux", 50);
  cost->mutable_platform_specific_info()->PackFrom(info);

  ProfiledInstructionsProto result;
  AggregateProfiledInstructionsProto(absl::MakeConstSpan(profiles), 50,
                                     &result);
  ASSERT_EQ(result.costs_size(), 1);
  GpuInstructionKernelsProto kernels;
  ASSERT_TRUE(result.costs(0).platform_specific_info().UnpackTo(&kernels));
  ASSERT_EQ(kernels.kernels_size(), 1);
  EXPECT_EQ(kernels.kernels(0).duration_us(), 0);

  // With no kernels in any profile, the result still records that.
  profiles.resize(1);
  result.Clear();
  AggregateProfiledInstructionsProto(absl::MakeConstSpan(profiles), 50,
                                     &result);
  ASSERT_EQ(result.costs_size(), 1);
  ASSERT_TRUE(result.costs(0).platform_specific_info().UnpackTo(&kernels));
  EXPECT_EQ(kernels.kernels_size(), 0);
}

}  // namespace
}  // namespace xla
