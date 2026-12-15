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

#include "xla/tsl/profiler/utils/xplane_schema.h"

#include <optional>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"

namespace tsl {
namespace profiler {
namespace {

using ::testing::Eq;
using ::testing::Optional;

TEST(XPlaneSchemaTest, AllStatTypesHaveRoundTripMapping) {
  for (int i = StatType::kFirstStatType; i <= StatType::kLastStatType; ++i) {
    const StatType stat_type = static_cast<StatType>(i);
    const absl::string_view stat_name = GetStatTypeStr(stat_type);
    EXPECT_FALSE(stat_name.empty());
    EXPECT_THAT(FindStatType(stat_name), Optional(stat_type));
    EXPECT_TRUE(IsStatType(stat_type, stat_name));
  }
}

TEST(XPlaneSchemaTest, MxuAndVpuFlopsStats) {
  EXPECT_THAT(GetStatTypeStr(StatType::kMxuFlops), Eq("mxu_flops"));
  EXPECT_THAT(FindStatType("mxu_flops"), Optional(StatType::kMxuFlops));
  EXPECT_TRUE(IsStatType(StatType::kMxuFlops, "mxu_flops"));
  EXPECT_TRUE(IsInternalStat(StatType::kMxuFlops));

  EXPECT_THAT(GetStatTypeStr(StatType::kVpuFlops), Eq("vpu_flops"));
  EXPECT_THAT(FindStatType("vpu_flops"), Optional(StatType::kVpuFlops));
  EXPECT_TRUE(IsStatType(StatType::kVpuFlops, "vpu_flops"));
  EXPECT_TRUE(IsInternalStat(StatType::kVpuFlops));
}

TEST(XPlaneSchemaTest, MxuAndVpuPeakThroughputStats) {
  EXPECT_THAT(GetStatTypeStr(StatType::kDevCapPeakMxuTeraflopsPerSecond),
              Eq("peak_mxu_teraflops_per_second"));
  EXPECT_THAT(FindStatType("peak_mxu_teraflops_per_second"),
              Optional(StatType::kDevCapPeakMxuTeraflopsPerSecond));
  EXPECT_TRUE(IsStatType(StatType::kDevCapPeakMxuTeraflopsPerSecond,
                         "peak_mxu_teraflops_per_second"));
  EXPECT_FALSE(IsInternalStat(StatType::kDevCapPeakMxuTeraflopsPerSecond));

  EXPECT_THAT(GetStatTypeStr(StatType::kDevCapPeakVpuTeraflopsPerSecond),
              Eq("peak_vpu_teraflops_per_second"));
  EXPECT_THAT(FindStatType("peak_vpu_teraflops_per_second"),
              Optional(StatType::kDevCapPeakVpuTeraflopsPerSecond));
  EXPECT_TRUE(IsStatType(StatType::kDevCapPeakVpuTeraflopsPerSecond,
                         "peak_vpu_teraflops_per_second"));
  EXPECT_FALSE(IsInternalStat(StatType::kDevCapPeakVpuTeraflopsPerSecond));
}

TEST(XPlaneSchemaTest, IsInternalStatNulloptReturnsFalse) {
  EXPECT_FALSE(IsInternalStat(std::nullopt));
}

}  // namespace
}  // namespace profiler
}  // namespace tsl
