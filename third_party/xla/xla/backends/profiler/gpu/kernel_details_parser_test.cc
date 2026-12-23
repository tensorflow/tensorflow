/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/backends/profiler/gpu/kernel_details_parser.h"

#include <cstdint>
#include <optional>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/profiler/gpu/gpu_kernel_launch.pb.h"

namespace xla::profiler {
namespace {

TEST(KernelDetailsParserTest, ParsesCuptiKernelDetails) {
  std::optional<GpuKernelLaunchProto> launch = ParseKernelDetails(
      "regs:255 static_shared:56 dynamic_shared:213240 grid:128,1,1 "
      "block:256,1,1 occ_pct:12.5");
  ASSERT_TRUE(launch.has_value());
  EXPECT_EQ(launch->num_blocks(), 128);
  EXPECT_EQ(launch->threads_per_block(), 256);
  EXPECT_EQ(launch->registers_per_thread(), 255);
  EXPECT_EQ(launch->shared_memory_bytes(), 56 + 213240);
  EXPECT_EQ(launch->theoretical_occupancy_pct(), 12.5);
}

TEST(KernelDetailsParserTest, IgnoresUnknownKeys) {
  std::optional<GpuKernelLaunchProto> launch = ParseKernelDetails(
      "regs:32 static_shared:0 dynamic_shared:0 grid:64,2,1 block:256,1,1 "
      "new_key:7 occ_pct:50");
  ASSERT_TRUE(launch.has_value());
  EXPECT_EQ(launch->num_blocks(), 128);
  EXPECT_EQ(launch->threads_per_block(), 256);
  EXPECT_EQ(launch->theoretical_occupancy_pct(), 50);
}

TEST(KernelDetailsParserTest, MultipliesGridAndBlockDims) {
  std::optional<GpuKernelLaunchProto> launch =
      ParseKernelDetails("grid:64,32,2 block:32,4,2");
  ASSERT_TRUE(launch.has_value());
  EXPECT_EQ(launch->num_blocks(), 64 * 32 * 2);
  EXPECT_EQ(launch->threads_per_block(), 32 * 4 * 2);
}

TEST(KernelDetailsParserTest, RejectsMissingOrMalformedDims) {
  EXPECT_FALSE(ParseKernelDetails("regs:16 block:1,1,1").has_value());
  EXPECT_FALSE(ParseKernelDetails("regs:16 grid:1,1,1").has_value());
  EXPECT_FALSE(ParseKernelDetails("grid:abc block:1,1,1").has_value());
  EXPECT_FALSE(ParseKernelDetails("grid:1,-1,1 block:1,1,1").has_value());
  // Unknown dimensions, which the ROCm collector reports as 0.
  EXPECT_FALSE(ParseKernelDetails("grid:0,1,1 block:1,1,1").has_value());
  EXPECT_FALSE(ParseKernelDetails("grid:1,1,1 block:0,1,1").has_value());
  // A product that overflows int64_t.
  EXPECT_FALSE(ParseKernelDetails("grid:4294967296,4294967296,1 block:1,1,1")
                   .has_value());
  EXPECT_FALSE(ParseKernelDetails("").has_value());
}

TEST(KernelDetailsParserTest, RejectsInvalidOrOverflowingFields) {
  EXPECT_FALSE(
      ParseKernelDetails("regs:-1 grid:1,1,1 block:1,1,1").has_value());
  EXPECT_FALSE(
      ParseKernelDetails("regs:abc grid:1,1,1 block:1,1,1").has_value());
  EXPECT_FALSE(ParseKernelDetails("static_shared:-1 grid:1,1,1 block:1,1,1")
                   .has_value());
  EXPECT_FALSE(ParseKernelDetails("dynamic_shared:-1 grid:1,1,1 block:1,1,1")
                   .has_value());
  EXPECT_FALSE(
      ParseKernelDetails(
          "static_shared:9223372036854775807 dynamic_shared:1 grid:1,1,1 "
          "block:1,1,1")
          .has_value());
  EXPECT_FALSE(
      ParseKernelDetails("occ_pct:-0.5 grid:1,1,1 block:1,1,1").has_value());
  EXPECT_FALSE(
      ParseKernelDetails("occ_pct:nan grid:1,1,1 block:1,1,1").has_value());
  EXPECT_FALSE(
      ParseKernelDetails("occ_pct:inf grid:1,1,1 block:1,1,1").has_value());
  EXPECT_FALSE(
      ParseKernelDetails("occ_pct:-inf grid:1,1,1 block:1,1,1").has_value());
  EXPECT_FALSE(
      ParseKernelDetails("occ_pct:abc grid:1,1,1 block:1,1,1").has_value());
}

GpuKernelLaunchProto Launch(absl::string_view name, int64_t num_blocks,
                            double duration_us) {
  GpuKernelLaunchProto launch;
  launch.set_kernel_name(name);
  launch.set_num_blocks(num_blocks);
  launch.set_duration_us(duration_us);
  return launch;
}

double Sum(absl::Span<const double> values) {
  double sum = 0;
  for (double value : values) {
    sum += value;
  }
  return sum;
}

TEST(GpuKernelCollectorTest, MergesLaunchesOfTheSameKernelAndConfig) {
  GpuKernelCollector collector;
  EXPECT_TRUE(collector.empty());
  collector.Add(Launch("gemm", 128, 10));
  collector.Add(Launch("reduce", 4, 2));
  collector.Add(Launch("gemm", 128, 12));
  // The same kernel with another launch configuration is a separate entry.
  collector.Add(Launch("gemm", 256, 20));
  EXPECT_FALSE(collector.empty());

  GpuInstructionKernelsProto kernels = collector.Build(Sum);
  ASSERT_EQ(kernels.kernels_size(), 3);
  EXPECT_EQ(kernels.kernels(0).kernel_name(), "gemm");
  EXPECT_EQ(kernels.kernels(0).num_blocks(), 128);
  EXPECT_EQ(kernels.kernels(0).duration_us(), 22);
  EXPECT_EQ(kernels.kernels(1).kernel_name(), "reduce");
  EXPECT_EQ(kernels.kernels(1).duration_us(), 2);
  EXPECT_EQ(kernels.kernels(2).kernel_name(), "gemm");
  EXPECT_EQ(kernels.kernels(2).num_blocks(), 256);
  EXPECT_EQ(kernels.kernels(2).duration_us(), 20);
}

TEST(GpuKernelCollectorTest, ReducesDurations) {
  GpuKernelCollector collector;
  collector.Add(Launch("gemm", 128, 10));
  collector.Add(Launch("gemm", 128, 30));
  GpuInstructionKernelsProto kernels =
      collector.Build([](absl::Span<const double> durations) {
        return Sum(durations) / durations.size();
      });
  ASSERT_EQ(kernels.kernels_size(), 1);
  EXPECT_EQ(kernels.kernels(0).duration_us(), 20);
}

}  // namespace
}  // namespace xla::profiler
