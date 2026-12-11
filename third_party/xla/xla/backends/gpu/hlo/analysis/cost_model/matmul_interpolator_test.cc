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

#include "xla/backends/gpu/hlo/analysis/cost_model/matmul_interpolator.h"

#include <time.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "google/protobuf/text_format.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profile.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::testing::Test;
using ::testing::TestParamInfo;
using ::testing::TestWithParam;
using ::testing::ValuesIn;

struct DotContext {
  HloInstruction* dot;
  std::unique_ptr<HloModule> module;
};

struct DotSpec {
  int b;
  int m;
  int n;
  int k;
  absl::string_view lhs_type;
  absl::string_view rhs_type;
  absl::string_view result_type;
  int64_t clock_cycles;
};

absl::StatusOr<DotContext> Dot(int64_t b, int64_t m, int64_t n, int64_t k,
                               absl::string_view lhs_type,
                               absl::string_view rhs_type,
                               absl::string_view result_type) {
  absl::string_view kTemplate = R"(
    HloModule m

    ENTRY r {
      lhs = $4[$0,$1,$2] parameter(0)
      rhs = $5[$0,$2,$3] parameter(1)
      ROOT _ = $6[$0,$1,$3] dot(lhs,rhs),
       lhs_contracting_dims={2}, rhs_contracting_dims={1},
       lhs_batch_dims={0}, rhs_batch_dims={0}
    })";
  ABSL_ASSIGN_OR_RETURN(auto module, ParseAndReturnUnverifiedModule(absl::Substitute(
                                    kTemplate, b, m, k, n, lhs_type, rhs_type,
                                    result_type)));
  return DotContext{
      /*dot=*/module->entry_computation()->root_instruction(),
      /*module=*/std::move(module),
  };
}

// Generates a Dot HLO instruction with S8 data type.
absl::StatusOr<DotContext> DotS8(int b, int m, int n, int k) {
  // Template uses $0=b, $1=m, $2=k, $3=n for dimensions.
  return Dot(b, m, n, k, /*lhs_type=*/"s8", /*rhs_type=*/"s8",
             /*result_type=*/"s8");
}

// Generates a Dot HLO instruction with BF16 data type.
absl::StatusOr<DotContext> DotBF16(int b, int m, int n, int k) {
  return Dot(b, m, n, k, /*lhs_type=*/"bf16", /*rhs_type=*/"bf16",
             /*result_type=*/"bf16");
}

struct ParametrizedTestCase {
  std::string test_name;
  DotSpec spec;
  absl::Duration expected_duration;
};

class MatmulInterpolatorParamTest : public TestWithParam<ParametrizedTestCase> {
 public:
  MatmulInterpolatorParamTest()
      : device_info_(TestGpuDeviceInfo::RTXA6000DeviceInfo()) {}

  void SetUp() override {
    absl::StatusOr<HloInstructionProfileList> profiles =
        DotInterpolationSpace(interpolation_space_);
    CHECK_OK(profiles.status()) << "Cannot generate interpolation space.";
    absl::StatusOr<std::unique_ptr<const MatmulInterpolator>> interpolator =
        MatmulInterpolator::Create(*std::move(profiles), device_info_);
    CHECK_OK(interpolator.status()) << "Cannot construct interpolator.";
    interpolator_ = std::move(*interpolator);
  }

 protected:
  void AddProfileEntry(DotContext dot_context, int64_t clock_cycles,
                       HloInstructionProfileList& list) {
    HloInstructionProfile profile;
    *profile.mutable_instruction() = dot_context.dot->ToProto();
    *profile.add_operands() = dot_context.dot->operands()[0]->ToProto();
    *profile.add_operands() = dot_context.dot->operands()[1]->ToProto();
    profile.set_clock_cycles(clock_cycles);
    *list.add_entries() = std::move(profile);
  }

  absl::StatusOr<HloInstructionProfileList> DotInterpolationSpace(
      absl::Span<const DotSpec> specs) {
    HloInstructionProfileList list;
    for (DotSpec spec : specs) {
      ABSL_ASSIGN_OR_RETURN(DotContext dot_context,
                       Dot(spec.b, spec.m, spec.n, spec.k, spec.lhs_type,
                           spec.rhs_type, spec.result_type));
      AddProfileEntry(std::move(dot_context), spec.clock_cycles, list);
    }
    return list;
  }

  const MatmulInterpolator& interpolator() { return *interpolator_; }

 private:
  int64_t ClockCycles(absl::Duration runtime) {
    return absl::ToInt64Nanoseconds(runtime) * device_info_.clock_rate_ghz();
  }

  const se::DeviceDescription device_info_;
  const std::vector<DotSpec> interpolation_space_ = {
      DotSpec{
          /*b=*/1,
          /*m=*/256,
          /*n=*/1024,
          /*k=*/512,
          /*lhs_type=*/"f32",
          /*rhs_type=*/"f32",
          /*result_type=*/"f32",
          /*clock_cycles=*/ClockCycles(absl::Seconds(1)),
      },
      DotSpec{
          /*b=*/1,
          /*m=*/256,
          /*n=*/2048,
          /*k=*/512,
          /*lhs_type=*/"f32",
          /*rhs_type=*/"f32",
          /*result_type=*/"f32",
          /*clock_cycles=*/ClockCycles(absl::Seconds(2)),
      },
      DotSpec{
          /*b=*/1,
          /*m=*/64,
          /*n=*/2048,
          /*k=*/512,
          /*lhs_type=*/"f32",
          /*rhs_type=*/"f32",
          /*result_type=*/"f32",
          /*clock_cycles=*/ClockCycles(absl::Seconds(3)),
      },
      DotSpec{
          /*b=*/2,
          /*m=*/256,
          /*n=*/1024,
          /*k=*/512,
          /*lhs_type=*/"f32",
          /*rhs_type=*/"f32",
          /*result_type=*/"f32",
          /*clock_cycles=*/ClockCycles(absl::Seconds(4)),
      },
      DotSpec{
          /*b=*/2,
          /*m=*/256,
          /*n=*/2048,
          /*k=*/512,
          /*lhs_type=*/"f32",
          /*rhs_type=*/"f32",
          /*result_type=*/"f32",
          /*clock_cycles=*/ClockCycles(absl::Seconds(5)),
      },
  };
  std::unique_ptr<const MatmulInterpolator> interpolator_;
};

TEST_P(MatmulInterpolatorParamTest,
       MatmulInteprolatorNextNeighbourInterpolation) {
  const auto& [_, spec, expected_duration] = GetParam();
  ASSERT_OK_AND_ASSIGN(DotContext context, Dot(spec.b, spec.m, spec.n, spec.k,
                                               "f32", "f32", "f32"));
  EXPECT_EQ(absl::Trunc(*interpolator().EstimatedRuntime(*context.dot),
                        absl::Milliseconds(1)),
            expected_duration);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulInterpolatorTestInstantiation, MatmulInterpolatorParamTest,
    ValuesIn<ParametrizedTestCase>({
        /*Interpolates to b=1,m=256,n=1024,k=512*/
        {
            /*test_name=*/"smallest_dims_extrapolate", /*spec=*/
            {
                /*b=*/1,
                /*m=*/64,
                /*n=*/64,
                /*k=*/64,
                /*lhs_type=*/"f32",
                /*rhs_type=*/"f32",
                /*result_type=*/"f32",
            },
            /*expected_duration=*/absl::Milliseconds(1),
        },
        /*Interpolates to b=2,m=256,n=2048,k=512*/
        {
            /*test_name=*/"highest_dims_extrapolate", /*spec=*/
            {
                /*b=*/4,
                /*m=*/512,
                /*n=*/2048,
                /*k=*/1024,
                /*lhs_type=*/"f32",
                /*rhs_type=*/"f32",
                /*result_type=*/"f32",
            },
            /*expected_duration=*/absl::Seconds(40),
        },
        /*Interpolates to b=1,m=64,n=2048,k=512*/
        {
            /*test_name=*/"m_interpolate", /*spec=*/
            {
                /*b=*/2,
                /*m=*/128,
                /*n=*/2048,
                /*k=*/512,
                /*lhs_type=*/"f32",
                /*rhs_type=*/"f32",
                /*result_type=*/"f32",
            },
            /*expected_duration=*/absl::Seconds(12),
        },
        /*Interpolates to b=2,m=256,n=2048,k=512*/
        {
            /*test_name=*/"m_extrapolate", /*spec=*/
            {
                /*b=*/2,
                /*m=*/512,
                /*n=*/2048,
                /*k=*/512,
                /*lhs_type=*/"f32",
                /*rhs_type=*/"f32",
                /*result_type=*/"f32",
            },
            /*expected_duration=*/absl::Seconds(10),
        },
        /*Interpolates to b=2,m=256,n=2048,k=512*/
        {
            /*test_name=*/"n_extrapolate", /*spec=*/
            {
                /*b=*/2,
                /*m=*/256,
                /*n=*/4096,
                /*k=*/512,
                /*lhs_type=*/"f32",
                /*rhs_type=*/"f32",
                /*result_type=*/"f32",
            },
            /*expected_duration=*/absl::Seconds(10),
        },
        /*Interpolates to b=2,m=256,n=2048,k=512*/
        {
            /*test_name=*/"k_extrapolate", /*spec=*/
            {
                /*b=*/2,
                /*m=*/256,
                /*n=*/2048,
                /*k=*/1024,
                /*lhs_type=*/"f32",
                /*rhs_type=*/"f32",
                /*result_type=*/"f32",
            },
            /*expected_duration=*/absl::Seconds(10),
        },
    }),
    [](const TestParamInfo<MatmulInterpolatorParamTest::ParamType>& info) {
      return info.param.test_name;
    });

class MatmulInterpolatorDefaultTableTest
    : public TestWithParam<ParametrizedTestCase> {
 public:
  std::unique_ptr<MatmulInterpolator> GetMatmulInterpolator(
      const se::DeviceDescription device_info) {
    absl::StatusOr<std::unique_ptr<MatmulInterpolator>> interpolator_status =
        MatmulInterpolator::Create(device_info);
    CHECK_OK(interpolator_status.status())
        << "Cannot construct interpolator from default table.";
    return std::move(*interpolator_status);
  }

  std::unique_ptr<MatmulInterpolator> GetMatmulInterpolatorH100() {
    return GetMatmulInterpolator(
        TestGpuDeviceInfo::RTXA6000DeviceInfo(se::CudaComputeCapability(9, 0)));
  }

  std::unique_ptr<MatmulInterpolator> GetMatmulInterpolatorB200() {
    return GetMatmulInterpolator(TestGpuDeviceInfo::B200SXMDeviceInfo());
  }

  std::unique_ptr<MatmulInterpolator> GetMatmulInterpolatorGB200() {
    se::DeviceDescription device_info;
    device_info.set_name("NVIDIA GB200");
    device_info.set_gpu_compute_capability(
        se::GpuComputeCapability(se::CudaComputeCapability(10, 0)));
    return GetMatmulInterpolator(device_info);
  }

  std::unique_ptr<MatmulInterpolator> GetMatmulInterpolatorB300() {
    se::DeviceDescription device_info;
    device_info.set_name("NVIDIA B300 SXM6 AC");
    device_info.set_gpu_compute_capability(
        se::GpuComputeCapability(se::CudaComputeCapability(10, 3)));
    return GetMatmulInterpolator(device_info);
  }

  std::unique_ptr<MatmulInterpolator> GetMatmulInterpolatorGB300() {
    se::DeviceDescription device_info;
    device_info.set_name("NVIDIA GB300");
    device_info.set_gpu_compute_capability(
        se::GpuComputeCapability(se::CudaComputeCapability(10, 3)));
    return GetMatmulInterpolator(device_info);
  }

  std::unique_ptr<MatmulInterpolator> GetMatmulInterpolatorGfx942() {
    return GetMatmulInterpolator(TestGpuDeviceInfo::AMDMI300DeviceInfo());
  }

  std::unique_ptr<MatmulInterpolator> GetMatmulInterpolatorSm107() {
    return GetMatmulInterpolator(TestGpuDeviceInfo::VRNVL72DeviceInfo());
  }

  std::unique_ptr<MatmulInterpolator> GetMatmulInterpolatorGfx950() {
    return GetMatmulInterpolator(TestGpuDeviceInfo::AMDMI350DeviceInfo());
  }
};

using GB200DefaultTableTest = MatmulInterpolatorDefaultTableTest;

TEST_P(GB200DefaultTableTest, EstimatesExactRuntime) {
  const auto& [_, spec, expected_duration] = GetParam();
  ASSERT_OK_AND_ASSIGN(DotContext context,
                       Dot(spec.b, spec.m, spec.n, spec.k, spec.lhs_type,
                           spec.rhs_type, spec.result_type));
  std::optional<absl::Duration> runtime =
      GetMatmulInterpolatorGB200()->EstimatedRuntime(*context.dot);
  ASSERT_TRUE(runtime.has_value());
  EXPECT_NEAR(absl::ToDoubleNanoseconds(*runtime),
              absl::ToDoubleNanoseconds(expected_duration), 1.0);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulInterpolatorDefaultTableTestInstantiationGB200, GB200DefaultTableTest,
    ValuesIn<ParametrizedTestCase>({
        {
            /*test_name=*/"bf16_bf16_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(310163),
        },
        {
            /*test_name=*/"f32_f32_f32",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f32",
             /*rhs_type=*/"f32",
             /*result_type=*/"f32",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(570468),
        },
        {
            /*test_name=*/"f8e4m3fn_f8e4m3fn_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(177921),
        },
        {
            /*test_name=*/"f8e4m3fn_f8e5m2_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e5m2",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(175473),
        },
        {
            /*test_name=*/"f8e5m2_f8e4m3fn_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f8e5m2",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(176113),
        },
    }),
    [](const TestParamInfo<MatmulInterpolatorDefaultTableTest::ParamType>&
           info) { return info.param.test_name; });

using B300DefaultTableTest = MatmulInterpolatorDefaultTableTest;

TEST_P(B300DefaultTableTest, EstimatesExactRuntime) {
  const auto& [_, spec, expected_duration] = GetParam();
  ASSERT_OK_AND_ASSIGN(DotContext context,
                       Dot(spec.b, spec.m, spec.n, spec.k, spec.lhs_type,
                           spec.rhs_type, spec.result_type));
  std::optional<absl::Duration> runtime =
      GetMatmulInterpolatorB300()->EstimatedRuntime(*context.dot);
  ASSERT_TRUE(runtime.has_value());
  EXPECT_NEAR(absl::ToDoubleNanoseconds(*runtime),
              absl::ToDoubleNanoseconds(expected_duration), 1.0);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulInterpolatorDefaultTableTestInstantiationB300, B300DefaultTableTest,
    ValuesIn<ParametrizedTestCase>({
        {
            /*test_name=*/"bf16_bf16_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(273489),
        },
        {
            /*test_name=*/"f32_f32_f32",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f32",
             /*rhs_type=*/"f32",
             /*result_type=*/"f32",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(532008),
        },
        {
            /*test_name=*/"f8e4m3fn_f8e4m3fn_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(145601),
        },
        {
            /*test_name=*/"f8e4m3fn_f8e5m2_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e5m2",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(145489),
        },
        {
            /*test_name=*/"f8e5m2_f8e4m3fn_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f8e5m2",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(145393),
        },
    }),
    [](const TestParamInfo<MatmulInterpolatorDefaultTableTest::ParamType>&
           info) { return info.param.test_name; });

using GB300DefaultTableTest = MatmulInterpolatorDefaultTableTest;

TEST_P(GB300DefaultTableTest, EstimatesExactRuntime) {
  const auto& [_, spec, expected_duration] = GetParam();
  ASSERT_OK_AND_ASSIGN(DotContext context,
                       Dot(spec.b, spec.m, spec.n, spec.k, spec.lhs_type,
                           spec.rhs_type, spec.result_type));
  std::optional<absl::Duration> runtime =
      GetMatmulInterpolatorGB300()->EstimatedRuntime(*context.dot);
  ASSERT_TRUE(runtime.has_value());
  EXPECT_NEAR(absl::ToDoubleNanoseconds(*runtime),
              absl::ToDoubleNanoseconds(expected_duration), 1.0);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulInterpolatorDefaultTableTestInstantiationGB300, GB300DefaultTableTest,
    ValuesIn<ParametrizedTestCase>({
        {
            /*test_name=*/"bf16_bf16_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(264977),
        },
        {
            /*test_name=*/"f32_f32_f32",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f32",
             /*rhs_type=*/"f32",
             /*result_type=*/"f32",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(512242),
        },
        {
            /*test_name=*/"f8e4m3fn_f8e4m3fn_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(143217),
        },
        {
            /*test_name=*/"f8e4m3fn_f8e5m2_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e5m2",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(144593),
        },
        {
            /*test_name=*/"f8e5m2_f8e4m3fn_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f8e5m2",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(142305),
        },
    }),
    [](const TestParamInfo<MatmulInterpolatorDefaultTableTest::ParamType>&
           info) { return info.param.test_name; });

using H100BF16Test = MatmulInterpolatorDefaultTableTest;

TEST_P(H100BF16Test, EstimatesRuntimeForBF16) {
  const auto& [_, spec, expected_duration] = GetParam();
  ASSERT_OK_AND_ASSIGN(DotContext context,
                       DotBF16(spec.b, spec.m, spec.n, spec.k));
  // Compare with nanosecond precision.
  EXPECT_EQ(
      absl::Trunc(*GetMatmulInterpolatorH100()->EstimatedRuntime(*context.dot),
                  absl::Microseconds(1)),
      expected_duration);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulInterpolatorDefaultTableTestInstantiation, H100BF16Test,
    ValuesIn<ParametrizedTestCase>({
        {
            /*test_name=*/"exact_match1_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Microseconds(12),
        },
        {
            /*test_name=*/"exact_match2_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/256, /*n=*/1024, /*k=*/256,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Microseconds(6),
        },
        {
            /*test_name=*/"exact_match3_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/4096, /*n=*/2048, /*k=*/4096,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Microseconds(90),
        },
        {
            /*test_name=*/"extrapolate_small_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/64, /*n=*/64, /*k=*/64,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            // Expected duration based on nearest point (1,256,256,256)
            // flops/sec and scaling by new dimensions.
            /*expected_duration=*/absl::Microseconds(0),
        },
        {
            /*test_name=*/"extrapolate_slightly_larger_k_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/513,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            // Expected duration based on (1,1024,4096,512) flops/sec and
            // scaling k.
            /*expected_duration=*/absl::Microseconds(12),
        },
        {
            /*test_name=*/"interpolate_mid_n_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/2048, /*k=*/512,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            // Expected duration based on linear interpolation of flops/sec
            // between (1,1024,1024,512) and (1,1024,4096,512).
            /*expected_duration=*/absl::Microseconds(8),
        },
    }),
    [](const TestParamInfo<MatmulInterpolatorDefaultTableTest::ParamType>&
           info) { return info.param.test_name; });

using B200BF16Test = MatmulInterpolatorDefaultTableTest;

TEST_P(B200BF16Test, EstimatesRuntimeForBF16) {
  const auto& [_, spec, expected_duration] = GetParam();
  ASSERT_OK_AND_ASSIGN(DotContext context,
                       DotBF16(spec.b, spec.m, spec.n, spec.k));
  // Compare with nanosecond precision.
  EXPECT_EQ(
      absl::Trunc(*GetMatmulInterpolatorB200()->EstimatedRuntime(*context.dot),
                  absl::Microseconds(1)),
      expected_duration);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulInterpolatorDefaultTableTestInstantiation, B200BF16Test,
    ValuesIn<ParametrizedTestCase>({
        {
            /*test_name=*/"exact_match1_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Microseconds(9),
        },
        {
            /*test_name=*/"exact_match2_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/256, /*n=*/1024, /*k=*/256,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Microseconds(6),
        },
    }),
    [](const TestParamInfo<MatmulInterpolatorDefaultTableTest::ParamType>&
           info) { return info.param.test_name; });

using Sm107DefaultTableTest = MatmulInterpolatorDefaultTableTest;

TEST_P(Sm107DefaultTableTest, EstimatesExactRuntime) {
  const auto& [_, spec, expected_duration] = GetParam();
  ASSERT_OK_AND_ASSIGN(DotContext context,
                       Dot(spec.b, spec.m, spec.n, spec.k, spec.lhs_type,
                           spec.rhs_type, spec.result_type));
  std::optional<absl::Duration> runtime =
      GetMatmulInterpolatorSm107()->EstimatedRuntime(*context.dot);
  ASSERT_TRUE(runtime.has_value());
  EXPECT_NEAR(absl::ToDoubleNanoseconds(*runtime),
              absl::ToDoubleNanoseconds(expected_duration), 1.0);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulInterpolatorDefaultTableTestInstantiationSm107, Sm107DefaultTableTest,
    ValuesIn<ParametrizedTestCase>({
        {
            /*test_name=*/"bf16_bf16_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(153664),
        },
        {
            /*test_name=*/"f32_f32_f32",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f32",
             /*rhs_type=*/"f32",
             /*result_type=*/"f32",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(292353),
        },
        {
            /*test_name=*/"f8e4m3fn_f8e4m3fn_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(68721),
        },
        {
            /*test_name=*/"f8e4m3fn_f8e5m2_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e5m2",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(69041),
        },
        {
            /*test_name=*/"f8e5m2_f8e4m3fn_bf16",
            /*spec=*/
            {/*b=*/4, /*m=*/4096, /*n=*/4096, /*k=*/4096,
             /*lhs_type=*/"f8e5m2",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(68689),
        },
    }),
    [](const TestParamInfo<MatmulInterpolatorDefaultTableTest::ParamType>&
           info) { return info.param.test_name; });

using H100S8Test = MatmulInterpolatorDefaultTableTest;

TEST_P(H100S8Test, EstimatesRuntimeForS8) {
  const auto& [_, spec, expected_duration] = GetParam();
  ASSERT_OK_AND_ASSIGN(DotContext context,
                       DotS8(spec.b, spec.m, spec.n, spec.k));
  // Compare with nanosecond precision.
  EXPECT_EQ(
      absl::Trunc(*GetMatmulInterpolatorH100()->EstimatedRuntime(*context.dot),
                  absl::Microseconds(1)),
      expected_duration);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulInterpolatorDefaultTableTestInstantiationS8, H100S8Test,
    ValuesIn<ParametrizedTestCase>({
        {
            /*test_name=*/"extrapolate_small_s8",
            /*spec=*/
            {/*b=*/1, /*m=*/64, /*n=*/64, /*k=*/64,
             /*lhs_type=*/"s8",
             /*rhs_type=*/"s8",
             /*result_type=*/"s8",
             /*clock_cycles=*/0},
            // Expected duration based on nearest point (1,512,512,512)
            // flops/sec and scaling by new dimensions.
            /*expected_duration=*/absl::Microseconds(0),
        },
        {
            /*test_name=*/"interpolate_larger_s8",
            /*spec=*/
            {/*b=*/1, /*m=*/2048, /*n=*/2048, /*k=*/2048,
             /*lhs_type=*/"s8",
             /*rhs_type=*/"s8",
             /*result_type=*/"s8",
             /*clock_cycles=*/0},
            // Expected duration based on nearest point (1,2048,2048,2048)
            // flops/sec and scaling by new dimensions.
            /*expected_duration=*/absl::Microseconds(67),
        },
        {
            /*test_name=*/"interpolate_larger_batch_s8",
            /*spec=*/
            {/*b=*/8, /*m=*/2048, /*n=*/2048, /*k=*/2048,
             /*lhs_type=*/"s8",
             /*rhs_type=*/"s8",
             /*result_type=*/"s8",
             /*clock_cycles=*/0},
            // Expected duration based on nearest point (1,2048,2048,2048)
            // flops/sec and scaling by new dimensions.
            /*expected_duration=*/absl::Microseconds(275),
        },
    }),
    [](const TestParamInfo<MatmulInterpolatorDefaultTableTest::ParamType>&
           info) { return info.param.test_name; });

using B200S8Test = MatmulInterpolatorDefaultTableTest;

TEST_P(B200S8Test, EstimatesRuntimeForS8) {
  const auto& [_, spec, expected_duration] = GetParam();
  ASSERT_OK_AND_ASSIGN(DotContext context,
                       DotS8(spec.b, spec.m, spec.n, spec.k));
  // Compare with nanosecond precision.
  EXPECT_EQ(
      absl::Trunc(*GetMatmulInterpolatorB200()->EstimatedRuntime(*context.dot),
                  absl::Microseconds(1)),
      expected_duration);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulInterpolatorDefaultTableTestInstantiationS8, B200S8Test,
    ValuesIn<ParametrizedTestCase>({
        {
            /*test_name=*/"exact_match1_s8",
            /*spec=*/
            {/*b=*/1, /*m=*/512, /*n=*/512, /*k=*/512,
             /*lhs_type=*/"s8",
             /*rhs_type=*/"s8",
             /*result_type=*/"s8",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Microseconds(39),
        },
        {
            /*test_name=*/"exact_match2_s8",
            /*spec=*/
            {/*b=*/1, /*m=*/2048, /*n=*/2048, /*k=*/2048,
             /*lhs_type=*/"s8",
             /*rhs_type=*/"s8",
             /*result_type=*/"s8",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Microseconds(59),
        },
    }),
    [](const TestParamInfo<MatmulInterpolatorDefaultTableTest::ParamType>&
           info) { return info.param.test_name; });

using H100F8Test = MatmulInterpolatorDefaultTableTest;

TEST_P(H100F8Test, EstimatesRuntimeForF8) {
  const auto& [_, spec, expected_duration] = GetParam();
  ASSERT_OK_AND_ASSIGN(DotContext context,
                       Dot(spec.b, spec.m, spec.n, spec.k, spec.lhs_type,
                           spec.rhs_type, spec.result_type));
  // Compare with nanosecond precision.
  EXPECT_EQ(
      absl::Trunc(*GetMatmulInterpolatorH100()->EstimatedRuntime(*context.dot),
                  absl::Microseconds(1)),
      expected_duration);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulInterpolatorDefaultTableTestInstantiationF8, H100F8Test,
    ValuesIn<ParametrizedTestCase>({
        {
            /*test_name=*/"extrapolate_small_f8e4m3fn_f8e4m3fn_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/64, /*n=*/64, /*k=*/64,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            // Expected duration based on nearest point (1,512,512,512)
            // flops/sec and scaling by new dimensions.
            /*expected_duration=*/absl::Microseconds(0),
        },
        {
            /*test_name=*/"interpolate_larger_f8e4m3fn_f8e4m3fn_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/2048, /*n=*/2048, /*k=*/2048,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            // Expected duration based on nearest point (1,2048,2048,2048)
            // flops/sec and scaling by new dimensions.
            /*expected_duration=*/absl::Microseconds(12),
        },
    }),
    [](const TestParamInfo<MatmulInterpolatorDefaultTableTest::ParamType>&
           info) { return info.param.test_name; });

using B200F8Test = MatmulInterpolatorDefaultTableTest;

TEST_P(B200F8Test, EstimatesRuntimeForF8) {
  const auto& [_, spec, expected_duration] = GetParam();
  ASSERT_OK_AND_ASSIGN(DotContext context,
                       Dot(spec.b, spec.m, spec.n, spec.k, spec.lhs_type,
                           spec.rhs_type, spec.result_type));
  // Compare with nanosecond precision.
  EXPECT_EQ(
      absl::Trunc(*GetMatmulInterpolatorB200()->EstimatedRuntime(*context.dot),
                  absl::Microseconds(1)),
      expected_duration);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulInterpolatorDefaultTableTestInstantiationF8, B200F8Test,
    ValuesIn<ParametrizedTestCase>({
        {
            /*test_name=*/"exact_match1_f8e4m3fn_f8e5m2_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/512, /*n=*/512, /*k=*/512,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e5m2",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Microseconds(5),
        },
        {
            /*test_name=*/"exact_match2_f8e4m3fn_f8e4m3fn_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/2048, /*n=*/2048, /*k=*/2048,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Microseconds(12),
        },
    }),
    [](const TestParamInfo<MatmulInterpolatorDefaultTableTest::ParamType>&
           info) { return info.param.test_name; });

using Gfx942DefaultTableTest = MatmulInterpolatorDefaultTableTest;

TEST_P(Gfx942DefaultTableTest, EstimatesExactRuntime) {
  const auto& [_, spec, expected_duration] = GetParam();
  ASSERT_OK_AND_ASSIGN(DotContext context,
                       Dot(spec.b, spec.m, spec.n, spec.k, spec.lhs_type,
                           spec.rhs_type, spec.result_type));
  std::unique_ptr<MatmulInterpolator> interpolator =
      GetMatmulInterpolatorGfx942();
  std::optional<absl::Duration> runtime =
      interpolator->EstimatedRuntime(*context.dot);
  ASSERT_TRUE(runtime.has_value());
  EXPECT_NEAR(absl::ToDoubleNanoseconds(*runtime),
              absl::ToDoubleNanoseconds(expected_duration), 1.0);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulInterpolatorDefaultTableTestInstantiationGfx942,
    Gfx942DefaultTableTest,
    ValuesIn<ParametrizedTestCase>({
        {
            /*test_name=*/"bf16_bf16_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(18387),
        },
        {
            /*test_name=*/"f16_f16_f16",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"f16",
             /*rhs_type=*/"f16",
             /*result_type=*/"f16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(15724),
        },
        {
            /*test_name=*/"f32_f32_f32",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"f32",
             /*rhs_type=*/"f32",
             /*result_type=*/"f32",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(38197),
        },
        {
            /*test_name=*/"f8e4m3fnuz_f8e4m3fnuz_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"f8e4m3fnuz",
             /*rhs_type=*/"f8e4m3fnuz",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(19309),
        },
        {
            /*test_name=*/"f8e4m3fnuz_f8e4m3fnuz_f8e4m3fnuz",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"f8e4m3fnuz",
             /*rhs_type=*/"f8e4m3fnuz",
             /*result_type=*/"f8e4m3fnuz",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(19169),
        },
        {
            /*test_name=*/"f8e5m2fnuz_f8e4m3fnuz_f32",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"f8e5m2fnuz",
             /*rhs_type=*/"f8e4m3fnuz",
             /*result_type=*/"f32",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(10656),
        },
    }),
    [](const TestParamInfo<MatmulInterpolatorDefaultTableTest::ParamType>&
           info) { return info.param.test_name; });

TEST(DefaultMatmulPerfTableTest, Gfx942InterpolatesBetweenGridPoints) {
  se::DeviceDescription device_info = TestGpuDeviceInfo::AMDMI300DeviceInfo();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MatmulInterpolator> interpolator,
                       MatmulInterpolator::Create(device_info));
  ASSERT_OK_AND_ASSIGN(
      DotContext context,
      Dot(/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/768, /*lhs_type=*/"bf16",
          /*rhs_type=*/"bf16", /*result_type=*/"bf16"));
  ASSERT_TRUE(interpolator->EstimatedRuntime(*context.dot).has_value());
  absl::Duration runtime = *interpolator->EstimatedRuntime(*context.dot);
  EXPECT_GT(runtime, absl::Nanoseconds(18387));
  EXPECT_LT(runtime, absl::Nanoseconds(25497));
}

using Gfx950DefaultTableTest = MatmulInterpolatorDefaultTableTest;

TEST_P(Gfx950DefaultTableTest, EstimatesExactRuntime) {
  const auto& [_, spec, expected_duration] = GetParam();
  ASSERT_OK_AND_ASSIGN(DotContext context,
                       Dot(spec.b, spec.m, spec.n, spec.k, spec.lhs_type,
                           spec.rhs_type, spec.result_type));
  std::unique_ptr<MatmulInterpolator> interpolator =
      GetMatmulInterpolatorGfx950();
  std::optional<absl::Duration> runtime =
      interpolator->EstimatedRuntime(*context.dot);
  ASSERT_TRUE(runtime.has_value());
  EXPECT_NEAR(absl::ToDoubleNanoseconds(*runtime),
              absl::ToDoubleNanoseconds(expected_duration), 1.0);
}

INSTANTIATE_TEST_SUITE_P(
    MatmulInterpolatorDefaultTableTestInstantiationGfx950,
    Gfx950DefaultTableTest,
    ValuesIn<ParametrizedTestCase>({
        {
            /*test_name=*/"bf16_bf16_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"bf16",
             /*rhs_type=*/"bf16",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(11180),
        },
        {
            /*test_name=*/"f16_f16_f16",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"f16",
             /*rhs_type=*/"f16",
             /*result_type=*/"f16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(11980),
        },
        {
            /*test_name=*/"f32_f32_f32",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"f32",
             /*rhs_type=*/"f32",
             /*result_type=*/"f32",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(39301),
        },
        {
            /*test_name=*/"f8e4m3fn_f8e4m3fn_bf16",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"bf16",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(7980),
        },
        {
            /*test_name=*/"f8e4m3fn_f8e4m3fn_f8e4m3fn",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"f8e4m3fn",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"f8e4m3fn",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(9201),
        },
        {
            /*test_name=*/"f8e5m2_f8e4m3fn_f32",
            /*spec=*/
            {/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/512,
             /*lhs_type=*/"f8e5m2",
             /*rhs_type=*/"f8e4m3fn",
             /*result_type=*/"f32",
             /*clock_cycles=*/0},
            /*expected_duration=*/absl::Nanoseconds(8400),
        },
    }),
    [](const TestParamInfo<MatmulInterpolatorDefaultTableTest::ParamType>&
           info) { return info.param.test_name; });

TEST(DefaultMatmulPerfTableTest, Gfx950InterpolatesBetweenGridPoints) {
  se::DeviceDescription device_info = TestGpuDeviceInfo::AMDMI350DeviceInfo();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MatmulInterpolator> interpolator,
                       MatmulInterpolator::Create(device_info));
  ASSERT_OK_AND_ASSIGN(
      DotContext context,
      Dot(/*b=*/1, /*m=*/1024, /*n=*/4096, /*k=*/768, /*lhs_type=*/"bf16",
          /*rhs_type=*/"bf16", /*result_type=*/"bf16"));
  ASSERT_TRUE(interpolator->EstimatedRuntime(*context.dot).has_value());
  absl::Duration runtime = *interpolator->EstimatedRuntime(*context.dot);
  EXPECT_GT(runtime, absl::Nanoseconds(11180));
  EXPECT_LT(runtime, absl::Nanoseconds(16640));
}

class MatmulInterpolatorTest : public Test {
 public:
  void SetUp() override {
    constexpr char perf_table[] = R"pb(
      entries {
        instruction {
          opcode: "dot"
          shape {
            element_type: BF16
            dimensions: 1
            dimensions: 1024
            dimensions: 1024
          }
          dot_dimension_numbers {
            lhs_contracting_dimensions: 2
            rhs_contracting_dimensions: 1
            lhs_batch_dimensions: 0
            rhs_batch_dimensions: 0
          }
          id: 2
          operand_ids: 0
          operand_ids: 1
        }
        operands {
          name: "lhs"
          opcode: "parameter"
          shape {
            element_type: BF16
            dimensions: 1
            dimensions: 1024
            dimensions: 1024
          }
        }
        operands {
          name: "rhs"
          opcode: "parameter"
          shape {
            element_type: BF16
            dimensions: 1
            dimensions: 1024
            dimensions: 1024
          }
          parameter_number: 1
          id: 1
        }
        clock_cycles: 1410000000
      }
    )pb";
    HloInstructionProfileList profiles;
    CHECK(tsl::protobuf::TextFormat::ParseFromString(perf_table, &profiles));
    interpolator_ = *MatmulInterpolator::Create(
        profiles, TestGpuDeviceInfo::RTXA6000DeviceInfo());
  }

 protected:
  MatmulInterpolator& interpolator() { return *interpolator_; }

 private:
  std::unique_ptr<MatmulInterpolator> interpolator_;
};

TEST_F(MatmulInterpolatorTest, SupportsCublasCustomCalls) {
  absl::string_view hlo = R"(
    HloModule m

    ENTRY e {
      p0 = bf16[1024,1024] parameter(0)
      p1 = bf16[1024,1024] parameter(1)
      ROOT _ =  (bf16[1024,1024], s8[2097152]{0}) custom-call(p0,p1),
        custom_call_target="__cublas$lt$matmul",
        backend_config={
          "gemm_backend_config":{
            "alpha_real":1,
            "beta":1,
            "dot_dimension_numbers": {
              "lhs_contracting_dimensions":["1"],
              "rhs_contracting_dimensions":["1"],
              "lhs_batch_dimensions":[],
              "rhs_batch_dimensions":[]
            }
          }
        }
    }
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  const HloInstruction& custom_call =
      *module->entry_computation()->root_instruction();
  EXPECT_EQ(*interpolator().EstimatedRuntime(custom_call), absl::Seconds(1));
}

TEST_F(MatmulInterpolatorTest, SupportsDotTritonFusion) {
  absl::string_view hlo = R"(
    HloModule m

    comp {
      p0 = bf16[1024,1024] parameter(0)
      p1 = bf16[1024,1024] parameter(1)
      ROOT dot = bf16[1024,1024] dot(p0,p1), lhs_contracting_dims={0}, rhs_contracting_dims={1}
    }

    ENTRY e {
      p0 = bf16[1024,1024] parameter(0)
      p1 = bf16[1024,1024] parameter(1)
      ROOT _ =  bf16[1024,1024] fusion(p0,p1),
        kind=kCustom,
        calls=comp,
        backend_config={
          "fusion_backend_config": {
            "kind":"__triton_gemm",
            "triton_gemm_config":{
              "block_m":"128",
              "block_n":"128",
              "block_k":"64",
              "num_stages":"1",
              "num_warps":"8",
              "num_ctas":"1"
            }
          },
        }
    }
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  const HloInstruction& custom_call =
      *module->entry_computation()->root_instruction();
  EXPECT_EQ(*interpolator().EstimatedRuntime(custom_call), absl::Seconds(1));
}

TEST_F(MatmulInterpolatorTest, SupportsDotTritonNestedGemmFusion) {
  absl::string_view hlo = R"(
    HloModule m

    comp {
      p0 = bf16[1024,1024] parameter(0)
      p1 = bf16[1024,1024] parameter(1)
      ROOT dot = bf16[1024,1024] dot(p0,p1), lhs_contracting_dims={0}, rhs_contracting_dims={1}
    }

    ENTRY e {
      p0 = bf16[1024,1024] parameter(0)
      p1 = bf16[1024,1024] parameter(1)
      ROOT _ =  bf16[1024,1024] fusion(p0,p1),
        kind=kCustom,
        calls=comp,
        backend_config={
          "fusion_backend_config": {
            "kind":"__triton_nested_gemm_fusion",
            "block_level_fusion_config":{
              "output_tiles":[{"sizes":["64","32"]}],
              "num_stages":"2",
              "num_warps":"8",
              "num_ctas":"1"
            }
          }
        }
    }
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnUnverifiedModule(hlo));
  const HloInstruction& custom_call =
      *module->entry_computation()->root_instruction();
  EXPECT_EQ(*interpolator().EstimatedRuntime(custom_call), absl::Seconds(1));
}

TEST(DefaultMatmulPerfTableTest, EstimatesRuntimeForLargeDimensions) {
  se::DeviceDescription device_info =
      TestGpuDeviceInfo::RTXA6000DeviceInfo(se::CudaComputeCapability(9, 0));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MatmulInterpolator> interpolator,
                       MatmulInterpolator::Create(device_info));

  // m * sizeof(f32) == 2^32, which previously overflowed 32-bit signed int to
  // 0.
  ASSERT_OK_AND_ASSIGN(
      DotContext f32_ctx,
      Dot(/*b=*/1, /*m=*/int64_t{1} << 30, /*n=*/1024, /*k=*/512,
          /*lhs_type=*/"f32", /*rhs_type=*/"f32", /*result_type=*/"f32"));
  std::optional<absl::Duration> f32_runtime =
      interpolator->EstimatedRuntime(*f32_ctx.dot);
  ASSERT_TRUE(f32_runtime.has_value());
  EXPECT_GT(*f32_runtime, absl::ZeroDuration());

  // Dimension > INT32_MAX (and byte-scaled m > UINT32_MAX) exercises >32-bit
  // spec extraction while keeping int64_t Norm2 and FLOP arithmetic in range.
  ASSERT_OK_AND_ASSIGN(
      DotContext bf16_ctx,
      Dot(/*b=*/1, /*m=*/(int64_t{1} << 31) + 1024, /*n=*/1024, /*k=*/512,
          /*lhs_type=*/"bf16", /*rhs_type=*/"bf16", /*result_type=*/"bf16"));
  std::optional<absl::Duration> bf16_runtime =
      interpolator->EstimatedRuntime(*bf16_ctx.dot);
  ASSERT_TRUE(bf16_runtime.has_value());
  EXPECT_GT(*bf16_runtime, absl::Seconds(1));

  // Unlisted dtype exercises fallback_interpolator_ path in EstimatedRuntime.
  ASSERT_OK_AND_ASSIGN(
      DotContext s8_ctx,
      Dot(/*b=*/1, /*m=*/(int64_t{1} << 31) + 1024, /*n=*/1024, /*k=*/512,
          /*lhs_type=*/"s8", /*rhs_type=*/"s8", /*result_type=*/"s8"));
  std::optional<absl::Duration> s8_runtime =
      interpolator->EstimatedRuntime(*s8_ctx.dot);
  ASSERT_TRUE(s8_runtime.has_value());
  EXPECT_GT(*s8_runtime, absl::Seconds(1));
}

TEST_F(MatmulInterpolatorTest, EstimatesRuntimeForLargeDimensions) {
  ASSERT_OK_AND_ASSIGN(
      DotContext ctx,
      Dot(/*b=*/1, /*m=*/(int64_t{1} << 30) + 512, /*n=*/1024, /*k=*/512,
          /*lhs_type=*/"bf16", /*rhs_type=*/"bf16", /*result_type=*/"bf16"));
  std::optional<absl::Duration> runtime =
      interpolator().EstimatedRuntime(*ctx.dot);
  ASSERT_TRUE(runtime.has_value());
  EXPECT_GT(*runtime, absl::Seconds(1000));
}

}  // namespace
}  // namespace xla::gpu
