/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profiler.h"

#include <unordered_set>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

class HloOpProfilerTest : public HloPjRtGpuTestBase {
 protected:
  void SetUp() override {
    if (IsRocm()) {
      GTEST_SKIP() << "Test timeouts in rocm";  // TODO ROCm fix timeout
    }

    const auto& cap = device_description().gpu_compute_capability();
    if (!cap.IsCuda()) {
      GTEST_SKIP() << "Not built with --config=cuda";
    }
  }

  bool IsRocm() const {
    return device_description().gpu_compute_capability().IsRocm();
  }
};

TEST_F(HloOpProfilerTest, BasicMeasurementsAreCorrect) {
  HloOpProfiler profiler(&test_runner(), &device_description());
  // f32 is fast but measurable.
  EXPECT_GT(profiler.MeasureClockCyclesPerOp(HloOpcode::kAdd, F32)
                .value()
                .clock_cycles(),
            0);
  // f64 divide is somewhat slow.
  EXPECT_GT(profiler.MeasureClockCyclesPerOp(HloOpcode::kDivide, F64)
                .value()
                .clock_cycles(),
            IsRocm() ? 100 : 280);
  // c128 sqrt is slow.
  EXPECT_GT(profiler.MeasureClockCyclesPerOp(HloOpcode::kSqrt, C128)
                .value()
                .clock_cycles(),
            1000);
}

TEST_F(HloOpProfilerTest, UnsupportedCombinationsDoNotCrash) {
  HloOpProfiler profiler(&test_runner(), &device_description());
  EXPECT_THAT(profiler.MeasureClockCyclesPerOp(HloOpcode::kCbrt, S8),
              absl_testing::StatusIs(tsl::error::INVALID_ARGUMENT));
}

TEST_F(HloOpProfilerTest, PowerCalibration) {
  HloOpProfiler profiler(&test_runner(), &device_description());
  EXPECT_FALSE(HloOpProfiler::Unsupported().count(HloOpcode::kPower));
  auto profile = profiler.MeasureClockCyclesPerOp(HloOpcode::kPower, F32);
  ASSERT_OK(profile);
  EXPECT_GT(profile->clock_cycles(), 0);
}

TEST_F(HloOpProfilerTest, AllSupportedCombinationsAreMeasurable) {
  absl::flat_hash_set<HloOpcode> FloatTypes = {
      // go/keep-sorted start
      HloOpcode::kAtan2,
      HloOpcode::kCbrt,
      HloOpcode::kCeil,
      HloOpcode::kCos,
      HloOpcode::kErf,
      HloOpcode::kExp,
      HloOpcode::kExpm1,
      HloOpcode::kFloor,
      HloOpcode::kImag,
      HloOpcode::kIsFinite,
      HloOpcode::kLog,
      HloOpcode::kLog1p,
      HloOpcode::kLogistic,
      HloOpcode::kPower,
      HloOpcode::kReal,
      HloOpcode::kRoundNearestAfz,
      HloOpcode::kRoundNearestEven,
      HloOpcode::kRsqrt,
      HloOpcode::kSin,
      HloOpcode::kSqrt,
      HloOpcode::kTan,
      HloOpcode::kTanh
      // go/keep-sorted end
  };
  absl::flat_hash_set<HloOpcode> MeasurebleInFloat = {
      // go/keep-sorted start
      HloOpcode::kAdd,
      HloOpcode::kMultiply,
      HloOpcode::kSubtract,
      // go/keep-sorted end
  };

  // TODO(esjoblom): These ops fail with too fast to measure on ROCm
  // but let's just skip them for now.
  const std::unordered_set<HloOpcode> skip_on_rocm = {
      HloOpcode::kPopulationCount,
      HloOpcode::kRoundNearestAfz,
      HloOpcode::kRoundNearestEven,
  };

  FloatTypes.insert(MeasurebleInFloat.begin(), MeasurebleInFloat.end());
  HloOpProfiler profiler(&test_runner(), &device_description());

  const bool is_rocm = IsRocm();
  for (const HloOpcode op : HloOpProfiler::AllSupportedOps()) {
    if (!HloOpProfiler::TooFastToMeasure().count(op) &&
        !HloOpProfiler::Unsupported().count(op) &&
        !(is_rocm && skip_on_rocm.count(op))) {
      auto Type = FloatTypes.count(op) ? F32 : S32;
      EXPECT_OK(profiler.MeasureClockCyclesPerOp(op, Type));
    }
  }
}

}  // namespace
}  // namespace gpu
}  // namespace xla
