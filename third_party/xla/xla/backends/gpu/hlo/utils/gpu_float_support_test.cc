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

#include "xla/backends/gpu/hlo/utils/gpu_float_support.h"

#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/test_helpers.h"
#include "xla/hlo/transforms/simplifiers/float_normalization.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/hlo_verifier.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

class FloatSupportTest : public HloHardwareIndependentTestBase {
 protected:
  FloatSupportTest()
      : HloHardwareIndependentTestBase(
            /*verifier_layout_sensitive=*/false,
            /*allow_mixed_precision_in_hlo_verifier=*/true) {}

  bool Normalize(HloModule* module, se::GpuComputeCapability cc,
                 PrimitiveType low_precision_type,
                 PrimitiveType high_precision_type) {
    GpuFloatSupport float_support(cc, low_precision_type, high_precision_type);
    FloatNormalization normalization(&float_support);
    absl::StatusOr<bool> result = normalization.Run(module);
    EXPECT_IS_OK(result.status());

    HloVerifier verifier(/*layout_sensitive=*/false,
                         /*allow_mixed_precision=*/true);
    EXPECT_IS_OK(verifier.Run(module).status());

    return result.value();
  }

  std::unique_ptr<HloComputation> CreateComputation(PrimitiveType lhs_type,
                                                    PrimitiveType rhs_type,
                                                    PrimitiveType result_type) {
    auto builder = HloComputation::Builder(TestName());
    Shape lhs_shape = ShapeUtil::MakeShape(lhs_type, {3, 3});
    Shape rhs_shape = ShapeUtil::MakeShape(rhs_type, {3, 3});
    Shape result_shape = ShapeUtil::MakeShape(result_type, {3, 3});

    HloInstruction* a = builder.AddInstruction(
        HloInstruction::CreateParameter(0, lhs_shape, "a"));
    HloInstruction* b = builder.AddInstruction(
        HloInstruction::CreateParameter(1, rhs_shape, "b"));
    PrecisionConfig precision_config;
    DotDimensionNumbers dot_dnums;
    dot_dnums.add_lhs_contracting_dimensions(1);
    dot_dnums.add_rhs_contracting_dimensions(1);

    builder.AddInstruction(HloInstruction::CreateDot(
        result_shape, a, b, dot_dnums, precision_config));

    return builder.Build();
  }

  void TestDotConversion(PrimitiveType lhs_type, PrimitiveType rhs_type,
                         PrimitiveType result_type, se::GpuComputeCapability cc,
                         bool should_convert_lhs, bool should_convert_rhs,
                         PrimitiveType low_precision_type,
                         PrimitiveType high_precision_type = F16) {
    auto module = CreateNewVerifiedModule();
    auto computation = module->AddEntryComputation(
        CreateComputation(lhs_type, rhs_type, result_type));

    EXPECT_EQ(
        Normalize(module.get(), cc, low_precision_type, high_precision_type),
        should_convert_lhs || should_convert_rhs);

    EXPECT_EQ(computation->root_instruction()->opcode(), HloOpcode::kDot);
    EXPECT_EQ(computation->root_instruction()->operand(0)->opcode() ==
                  HloOpcode::kConvert,
              should_convert_lhs);
    EXPECT_EQ(computation->root_instruction()->operand(1)->opcode() ==
                  HloOpcode::kConvert,
              should_convert_rhs);
  }

  void TestTritonFusedDot(PrimitiveType lhs_type, PrimitiveType rhs_type,
                          PrimitiveType result_type,
                          se::GpuComputeCapability cc, bool should_convert_lhs,
                          bool should_convert_rhs,
                          PrimitiveType low_precision_type,
                          PrimitiveType high_precision_type = F16) {
    auto module = CreateNewVerifiedModule();

    auto computation = module->AddComputationAndUnifyNamesAndIds(
        CreateComputation(lhs_type, rhs_type, result_type), /*is_entry=*/false);

    Shape lhs_shape = ShapeUtil::MakeShape(lhs_type, {3, 3});
    Shape rhs_shape = ShapeUtil::MakeShape(rhs_type, {3, 3});
    Shape result_shape = ShapeUtil::MakeShape(result_type, {3, 3});

    auto builder = HloComputation::Builder("main");
    HloInstruction* a = builder.AddInstruction(
        HloInstruction::CreateParameter(0, lhs_shape, "a"));
    HloInstruction* b = builder.AddInstruction(
        HloInstruction::CreateParameter(1, rhs_shape, "b"));
    HloInstruction* fusion =
        builder.AddInstruction(HloInstruction::CreateFusion(
            result_shape, HloInstruction::FusionKind::kCustom, {a, b},
            computation));
    GpuBackendConfig config;
    config.mutable_fusion_backend_config()->set_kind(
        std::string(kTritonGemmFusionKind));
    CHECK_OK(fusion->set_backend_config(config));

    module->AddEntryComputation(builder.Build());

    EXPECT_EQ(
        Normalize(module.get(), cc, low_precision_type, high_precision_type),
        should_convert_lhs || should_convert_rhs);
    EXPECT_EQ(computation->root_instruction()->opcode(), HloOpcode::kDot);
    EXPECT_EQ(computation->root_instruction()->operand(0)->opcode() ==
                  HloOpcode::kConvert,
              should_convert_lhs);
    EXPECT_EQ(computation->root_instruction()->operand(1)->opcode() ==
                  HloOpcode::kConvert,
              should_convert_rhs);
  }
};

TEST_F(FloatSupportTest, ShouldAlwaysConvertFp8Dot) {
  TestDotConversion(
      F8E4M3FN, F8E4M3FN, F16,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/true, F8E4M3FN);

  TestDotConversion(
      F8E4M3FN, F8E4M3FN, F32,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/true, F8E4M3FN);

  TestDotConversion(
      F8E4M3FN, F8E4M3FN, F16,
      se::GpuComputeCapability{se::CudaComputeCapability::Ampere()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/true, F8E4M3FN);

  TestDotConversion(
      F8E4M3FN, F8E4M3FN, F32,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/true, F8E4M3FN);

  TestDotConversion(
      F8E5M2, F8E5M2, F16,
      se::GpuComputeCapability{se::CudaComputeCapability::Ampere()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/true, F8E5M2);

  TestDotConversion(
      F8E5M2, F8E5M2, F32,
      se::GpuComputeCapability{se::CudaComputeCapability::Ampere()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/true, F8E5M2);

  TestDotConversion(
      F8E5M2, F8E4M3FN, F16,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/false, F8E5M2);

  TestDotConversion(
      F8E5M2, F8E4M3FN, F32,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/false, F8E5M2);

  TestDotConversion(
      F8E5M2, F16, F16,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/false, F8E5M2);

  TestDotConversion(
      F8E5M2, F16, F32,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/false, F8E5M2);
}

TEST_F(FloatSupportTest, ShouldConvertTritonUnsupportedFp8Dot) {
  TestTritonFusedDot(
      F8E4M3FN, F8E4M3FN, F16,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/true, F8E4M3FN);

  TestTritonFusedDot(
      F8E4M3FN, F8E4M3FN, F32,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/false,
      /*should_convert_rhs=*/false, F8E4M3FN);

  TestTritonFusedDot(
      F8E4M3FN, F8E4M3FN, F16,
      se::GpuComputeCapability{se::CudaComputeCapability::Ampere()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/true, F8E4M3FN);

  TestTritonFusedDot(
      F8E4M3FN, F8E4M3FN, F32,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/false,
      /*should_convert_rhs=*/false, F8E4M3FN);

  TestTritonFusedDot(
      F8E5M2, F8E5M2, F16,
      se::GpuComputeCapability{se::CudaComputeCapability::Ampere()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/true, F8E5M2);

  TestTritonFusedDot(
      F8E5M2, F8E5M2, F32,
      se::GpuComputeCapability{se::CudaComputeCapability::Ampere()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/true, F8E5M2);

  TestTritonFusedDot(
      F8E5M2, F8E4M3FN, F16,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/false, F8E5M2);

  TestTritonFusedDot(
      F8E5M2, F8E4M3FN, F32,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/false,
      /*should_convert_rhs=*/false, F8E5M2);

  TestTritonFusedDot(
      F8E5M2, F16, F16,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/false, F8E5M2);

  TestTritonFusedDot(
      F8E5M2, F16, F32,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/true,
      /*should_convert_rhs=*/false, F8E5M2);
}

struct DotTestParam {
  std::string gpu_version;
  PrimitiveType lhs_type;
  PrimitiveType rhs_type;
  PrimitiveType result_type;
  bool should_convert_lhs;
  bool should_convert_rhs;
  PrimitiveType low_precision_type;
};

std::string DotTestParamToString(
    const ::testing::TestParamInfo<DotTestParam>& info) {
  const auto& p = info.param;
  std::string norm_suffix;
  if (p.should_convert_lhs && p.should_convert_rhs) {
    norm_suffix = "_NormBoth";
  } else if (p.should_convert_lhs) {
    norm_suffix = "_NormLhs";
  } else if (p.should_convert_rhs) {
    norm_suffix = "_NormRhs";
  }
  return absl::StrCat(p.gpu_version, "_", PrimitiveType_Name(p.lhs_type), "_",
                      PrimitiveType_Name(p.rhs_type), "_",
                      PrimitiveType_Name(p.result_type), "_",
                      PrimitiveType_Name(p.low_precision_type), norm_suffix);
}

class StandaloneDotTest : public FloatSupportTest,
                          public ::testing::WithParamInterface<DotTestParam> {};

TEST_P(StandaloneDotTest, Fp8DotConversion) {
  const auto& param = GetParam();
  auto cc = se::RocmComputeCapability(param.gpu_version);
  TestDotConversion(param.lhs_type, param.rhs_type, param.result_type,
                    se::GpuComputeCapability(cc), param.should_convert_lhs,
                    param.should_convert_rhs, param.low_precision_type);
}

INSTANTIATE_TEST_SUITE_P(
    FloatSupportTestRocm, StandaloneDotTest,
    ::testing::Values(
        // MI300 (gfx942) - NANOO FP8 types
        // Homogeneous F8E4M3FNUZ
        DotTestParam{"gfx942", F8E4M3FNUZ, F8E4M3FNUZ, F16, true, true,
                     F8E4M3FNUZ},
        DotTestParam{"gfx942", F8E4M3FNUZ, F8E4M3FNUZ, F32, true, true,
                     F8E4M3FNUZ},
        // Homogeneous F8E5M2FNUZ
        DotTestParam{"gfx942", F8E5M2FNUZ, F8E5M2FNUZ, F16, true, true,
                     F8E5M2FNUZ},
        DotTestParam{"gfx942", F8E5M2FNUZ, F8E5M2FNUZ, F32, true, true,
                     F8E5M2FNUZ},
        // Mixed FNUZ - normalizing F8E5M2FNUZ
        DotTestParam{"gfx942", F8E5M2FNUZ, F8E4M3FNUZ, F16, true, false,
                     F8E5M2FNUZ},
        DotTestParam{"gfx942", F8E5M2FNUZ, F8E4M3FNUZ, F32, true, false,
                     F8E5M2FNUZ},
        // Mixed FNUZ - normalizing F8E4M3FNUZ
        DotTestParam{"gfx942", F8E5M2FNUZ, F8E4M3FNUZ, F16, false, true,
                     F8E4M3FNUZ},
        DotTestParam{"gfx942", F8E5M2FNUZ, F8E4M3FNUZ, F32, false, true,
                     F8E4M3FNUZ},
        // MI350 (gfx950) - OCP FP8 types
        // Homogeneous F8E4M3FN
        DotTestParam{"gfx950", F8E4M3FN, F8E4M3FN, F16, true, true, F8E4M3FN},
        DotTestParam{"gfx950", F8E4M3FN, F8E4M3FN, F32, true, true, F8E4M3FN},
        // Homogeneous F8E5M2
        DotTestParam{"gfx950", F8E5M2, F8E5M2, F16, true, true, F8E5M2},
        DotTestParam{"gfx950", F8E5M2, F8E5M2, F32, true, true, F8E5M2},
        // Mixed OCP - normalizing F8E5M2
        DotTestParam{"gfx950", F8E5M2, F8E4M3FN, F16, true, false, F8E5M2},
        DotTestParam{"gfx950", F8E5M2, F8E4M3FN, F32, true, false, F8E5M2},
        // Mixed OCP - normalizing F8E4M3FN
        DotTestParam{"gfx950", F8E5M2, F8E4M3FN, F16, false, true, F8E4M3FN},
        DotTestParam{"gfx950", F8E5M2, F8E4M3FN, F32, false, true, F8E4M3FN}),
    DotTestParamToString);

class TritonFusedDotTest : public FloatSupportTest,
                           public ::testing::WithParamInterface<DotTestParam> {
};

TEST_P(TritonFusedDotTest, Fp8DotConversion) {
  const auto& param = GetParam();
  auto cc = se::RocmComputeCapability(param.gpu_version);
  TestTritonFusedDot(param.lhs_type, param.rhs_type, param.result_type,
                     se::GpuComputeCapability(cc), param.should_convert_lhs,
                     param.should_convert_rhs, param.low_precision_type);
}

INSTANTIATE_TEST_SUITE_P(
    FloatSupportTestRocm, TritonFusedDotTest,
    ::testing::Values(
        // MI300 (gfx942) - NANOO FP8 types (supported)
        // F8E4M3FNUZ - F16 output needs conversion, F32 does not
        DotTestParam{"gfx942", F8E4M3FNUZ, F8E4M3FNUZ, F16, true, true,
                     F8E4M3FNUZ},
        DotTestParam{"gfx942", F8E4M3FNUZ, F8E4M3FNUZ, F32, false, false,
                     F8E4M3FNUZ},
        // F8E5M2FNUZ - F16 output needs conversion, F32 does not
        DotTestParam{"gfx942", F8E5M2FNUZ, F8E5M2FNUZ, F16, true, true,
                     F8E5M2FNUZ},
        DotTestParam{"gfx942", F8E5M2FNUZ, F8E5M2FNUZ, F32, false, false,
                     F8E5M2FNUZ},
        // Mixed FNUZ - normalizing F8E5M2FNUZ
        DotTestParam{"gfx942", F8E5M2FNUZ, F8E4M3FNUZ, F16, true, false,
                     F8E5M2FNUZ},
        DotTestParam{"gfx942", F8E5M2FNUZ, F8E4M3FNUZ, F32, false, false,
                     F8E5M2FNUZ},
        // Mixed FNUZ - normalizing F8E4M3FNUZ
        DotTestParam{"gfx942", F8E5M2FNUZ, F8E4M3FNUZ, F16, false, true,
                     F8E4M3FNUZ},
        DotTestParam{"gfx942", F8E5M2FNUZ, F8E4M3FNUZ, F32, false, false,
                     F8E4M3FNUZ},
        // MI300 (gfx942) - OCP FP8 types (unsupported, always convert)
        DotTestParam{"gfx942", F8E4M3FN, F8E4M3FN, F32, true, true, F8E4M3FN},
        DotTestParam{"gfx942", F8E5M2, F8E5M2, F32, true, true, F8E5M2},
        // MI350 (gfx950) - OCP FP8 types (supported)
        // F8E4M3FN - F16 output needs conversion, F32 does not
        DotTestParam{"gfx950", F8E4M3FN, F8E4M3FN, F16, true, true, F8E4M3FN},
        DotTestParam{"gfx950", F8E4M3FN, F8E4M3FN, F32, false, false, F8E4M3FN},
        // F8E5M2 - F16 output needs conversion, F32 does not
        DotTestParam{"gfx950", F8E5M2, F8E5M2, F16, true, true, F8E5M2},
        DotTestParam{"gfx950", F8E5M2, F8E5M2, F32, false, false, F8E5M2},
        // Mixed OCP - normalizing F8E5M2
        DotTestParam{"gfx950", F8E5M2, F8E4M3FN, F16, true, false, F8E5M2},
        DotTestParam{"gfx950", F8E5M2, F8E4M3FN, F32, false, false, F8E5M2},
        // Mixed OCP - normalizing F8E4M3FN
        DotTestParam{"gfx950", F8E5M2, F8E4M3FN, F16, false, true, F8E4M3FN},
        DotTestParam{"gfx950", F8E5M2, F8E4M3FN, F32, false, false, F8E4M3FN},
        // MI350 (gfx950) - NANOO FP8 types (unsupported, always convert)
        DotTestParam{"gfx950", F8E4M3FNUZ, F8E4M3FNUZ, F32, true, true,
                     F8E4M3FNUZ},
        DotTestParam{"gfx950", F8E5M2FNUZ, F8E5M2FNUZ, F32, true, true,
                     F8E5M2FNUZ}),
    DotTestParamToString);

TEST_F(FloatSupportTest, ShouldKeepBf16OnAmpere) {
  TestDotConversion(
      BF16, BF16, F32,
      se::GpuComputeCapability{se::CudaComputeCapability::Ampere()},
      /*should_convert_lhs=*/false,
      /*should_convert_rhs=*/false, BF16);
}

TEST_F(FloatSupportTest, ShouldKeepBf16OnHopper) {
  TestDotConversion(
      BF16, BF16, F32,
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
      /*should_convert_lhs=*/false,
      /*should_convert_rhs=*/false, BF16);
}

TEST_F(FloatSupportTest, Bf16ReducePrecisionIsNotNormalized) {
  auto cc = se::CudaComputeCapability::Ampere();
  constexpr absl::string_view kHloModule = R"(
HloModule m

ENTRY main {
  p0 = bf16[] parameter(0)
  ROOT r = bf16[] reduce-precision(p0), exponent_bits=8, mantissa_bits=7
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloModule));
  EXPECT_FALSE(
      Normalize(module.get(), se::GpuComputeCapability{cc}, BF16, F32));
}

TEST_F(FloatSupportTest, Bf16TotalOrderSortIsNotNormalized) {
  const char* hlo_text = R"(
// The following resembles the output of the ComparisonExpander pass.
total_order_comparator {
  p0 = bf16[] parameter(0)
  convert0 = f32[] convert(p0)
  bitcast-convert0 = s32[] bitcast-convert(convert0)
  zero = s32[] constant(0)
  compare0 = pred[] compare(bitcast-convert0, zero), direction=LT
  maxint = s32[] constant(2147483647)
  xor0 = s32[] xor(maxint, bitcast-convert0)
  select0 = s32[] select(compare0, xor0, bitcast-convert0)
  p1 = bf16[] parameter(1)
  convert1 = f32[] convert(p1)
  bitcast-convert1 = s32[] bitcast-convert(convert1)
  compare1 = pred[] compare(bitcast-convert1, zero), direction=LT
  xor1 = s32[] xor(maxint, bitcast-convert1)
  select1 = s32[] select(compare1, xor1, bitcast-convert1)
  ROOT compare = pred[] compare(select0, select1), direction=LT
}

ENTRY sort {
  p0 = bf16[1024]{0} parameter(0)
  ROOT sort = bf16[1024]{0} sort(p0), dimensions={0}, is_stable=false, to_apply=total_order_comparator
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
  EXPECT_FALSE(Normalize(
      module.get(),
      se::GpuComputeCapability{se::CudaComputeCapability::Volta()}, BF16, F32));
  EXPECT_FALSE(
      Normalize(module.get(),
                se::GpuComputeCapability{se::CudaComputeCapability::Ampere()},
                BF16, F32));
  EXPECT_FALSE(
      Normalize(module.get(),
                se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
                BF16, F32));
}

TEST_F(FloatSupportTest, Bf16ExpIsNotNormalized) {
  auto cc = se::CudaComputeCapability::Ampere();
  constexpr absl::string_view kHloModule = R"(
HloModule m

ENTRY main {
  p0 = bf16[] parameter(0)
  ROOT r = bf16[] exponential(p0)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloModule));
  EXPECT_FALSE(
      Normalize(module.get(), se::GpuComputeCapability{cc}, BF16, F32));
}

TEST_F(FloatSupportTest, Bf16LogIsNotNormalized) {
  auto cc = se::CudaComputeCapability::Ampere();
  constexpr absl::string_view kHloModule = R"(
HloModule m

ENTRY main {
  p0 = bf16[] parameter(0)
  ROOT r = bf16[] log(p0)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloModule));
  EXPECT_FALSE(
      Normalize(module.get(), se::GpuComputeCapability{cc}, BF16, F32));
}

TEST_F(FloatSupportTest, Bf16MinimumIsOnlyNormalizedPreAmpere) {
  constexpr absl::string_view kHloModule = R"(
HloModule m

ENTRY main {
  p0 = bf16[] parameter(0)
  p1 = bf16[] parameter(1)
  ROOT r = bf16[] minimum(p0, p1)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloModule));
  EXPECT_FALSE(
      Normalize(module.get(),
                se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
                BF16, F32));
  EXPECT_FALSE(
      Normalize(module.get(),
                se::GpuComputeCapability{se::CudaComputeCapability::Ampere()},
                BF16, F32));
  EXPECT_TRUE(Normalize(
      module.get(),
      se::GpuComputeCapability{se::CudaComputeCapability::Volta()}, BF16, F32));
}

TEST_F(FloatSupportTest, Bf16MaximumIsOnlyNormalizedPreAmpere) {
  constexpr absl::string_view kHloModule = R"(
HloModule m

ENTRY main {
  p0 = bf16[] parameter(0)
  p1 = bf16[] parameter(1)
  ROOT r = bf16[] maximum(p0, p1)
})";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloModule));
  EXPECT_FALSE(
      Normalize(module.get(),
                se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
                BF16, F32));
  EXPECT_FALSE(
      Normalize(module.get(),
                se::GpuComputeCapability{se::CudaComputeCapability::Ampere()},
                BF16, F32));
  EXPECT_TRUE(Normalize(
      module.get(),
      se::GpuComputeCapability{se::CudaComputeCapability::Volta()}, BF16, F32));
}

class Bf16UnaryOpTest : public FloatSupportTest,
                        public ::testing::WithParamInterface<HloOpcode> {};

TEST_P(Bf16UnaryOpTest, IsOnlyNormalizedPreAmpere) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(
                           absl::Substitute(R"(
entry {
  a = bf16[] parameter(0)
  r = bf16[] $0(a)
})",
                                            HloOpcodeString(GetParam()))));
  EXPECT_FALSE(
      Normalize(module.get(),
                se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
                BF16, F32));
  EXPECT_FALSE(
      Normalize(module.get(),
                se::GpuComputeCapability{se::CudaComputeCapability::Ampere()},
                BF16, F32));
  EXPECT_TRUE(Normalize(
      module.get(),
      se::GpuComputeCapability{se::CudaComputeCapability::Volta()}, BF16, F32));
}

INSTANTIATE_TEST_SUITE_P(Bf16UnaryOps, Bf16UnaryOpTest,
                         ::testing::Values(HloOpcode::kNegate,
                                           HloOpcode::kAbs));

TEST_F(FloatSupportTest,
       BF16ReductionOnHopperIsOnlyNormalizedIfReducerIsUnsupported) {
  auto cc = se::CudaComputeCapability::Hopper();
  constexpr absl::string_view kHloModuleTemplate = R"(
HloModule m

reducer {
  p0 = bf16[] parameter(0)
  p1 = bf16[] parameter(1)
  ROOT reducer = bf16[] $0(p0, p1)
}

ENTRY main {
  p0 = bf16[1024] parameter(0)
  init = bf16[] constant(1337)
  ROOT r = bf16[] reduce(p0, init), dimensions={0}, to_apply=reducer
})";

  // add.bf16 was added in Hopper.
  ASSERT_OK_AND_ASSIGN(auto module_with_supported_reducer,
                       ParseAndReturnVerifiedModule(
                           absl::Substitute(kHloModuleTemplate, "add")));
  EXPECT_FALSE(Normalize(module_with_supported_reducer.get(),
                         se::GpuComputeCapability{cc}, BF16, F32));

  // There is no bf16 instruction for divide, however.
  ASSERT_OK_AND_ASSIGN(auto module_with_unsupported_reducer,
                       ParseAndReturnVerifiedModule(
                           absl::Substitute(kHloModuleTemplate, "divide")));
  EXPECT_TRUE(Normalize(module_with_unsupported_reducer.get(),
                        se::GpuComputeCapability{cc}, BF16, F32));
}

TEST_F(FloatSupportTest, BF16LogAndExpOnRocmAreNotNormalized) {
  // bf16 log and exp are lowered as log2 / exp2 evaluated in f32 and rounded to
  // bf16 once. That needs only the f32 transcendentals every AMD GPU has, so
  // these ops are kept as bf16 regardless of the architecture.
  constexpr absl::string_view kHloModule = R"(
HloModule module

ENTRY main {
      p0 = bf16[4] parameter(0)
      ROOT r = bf16[4] $0(p0)
})";

  for (const char* gfx :
       {"gfx90a", "gfx942", "gfx1100", "gfx1200", "gfx1250"}) {
    auto cc = se::RocmComputeCapability(gfx);
    for (absl::string_view op : {"log", "exponential"}) {
      ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                            absl::Substitute(kHloModule, op)));
      EXPECT_FALSE(
          Normalize(module.get(), se::GpuComputeCapability{cc}, BF16, F32))
          << "bf16 " << op << " should not be normalized on " << gfx;
    }
  }
}

TEST_F(FloatSupportTest, BF16TranscendentalsOnGfx1250AreNotNormalized) {
  // gfx1250 has native bf16 transcendental instructions, so these bf16 ops
  // should be kept as bf16 instead of being upcast to f32.
  constexpr absl::string_view kHloModule = R"(
HloModule module

ENTRY main {
      p0 = bf16[4] parameter(0)
      ROOT r = bf16[4] $0(p0)
})";

  for (const char* gfx : {"gfx1250", "gfx1250-strict"}) {
    auto cc = se::RocmComputeCapability(gfx);
    for (absl::string_view op :
         {"exponential", "log", "sqrt", "rsqrt", "tanh"}) {
      ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                            absl::Substitute(kHloModule, op)));
      EXPECT_FALSE(
          Normalize(module.get(), se::GpuComputeCapability{cc}, BF16, F32))
          << "bf16 " << op << " should not be normalized on " << gfx;
    }

    // sine has a native bf16 hardware instruction (v_sin_bf16) but is not yet
    // wired up in XLA (no lowering / gate), so it is still normalized to f32.
    ASSERT_OK_AND_ASSIGN(
        auto module_sin,
        ParseAndReturnVerifiedModule(absl::Substitute(kHloModule, "sine")));
    EXPECT_TRUE(
        Normalize(module_sin.get(), se::GpuComputeCapability{cc}, BF16, F32));
  }
}

TEST_F(FloatSupportTest, BF16TranscendentalsWithoutNativeSupportAreNormalized) {
  // Unlike exp and log, these ops are only kept as bf16 where a native bf16
  // instruction computes them directly, so without one they are upcast to f32.
  auto cc = se::RocmComputeCapability("gfx942");
  constexpr absl::string_view kHloModule = R"(
HloModule module

ENTRY main {
      p0 = bf16[4] parameter(0)
      ROOT r = bf16[4] $0(p0)
})";

  for (absl::string_view op : {"sqrt", "rsqrt", "tanh"}) {
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                          absl::Substitute(kHloModule, op)));
    EXPECT_TRUE(
        Normalize(module.get(), se::GpuComputeCapability{cc}, BF16, F32))
        << "bf16 " << op << " should be normalized on gfx942";
  }
}

TEST_F(FloatSupportTest, ScaledDotIsIgnored) {
  auto cc = se::CudaComputeCapability::Hopper();
  constexpr absl::string_view kHloModule = R"(
    HloModule ScaledDotIsIgnored

    ENTRY main {
      lhs = bf16[1024, 1024] parameter(0)
      rhs = bf16[1024, 1024] parameter(1)
      lhs_scale = bf16[1, 1] parameter(2)
      rhs_scale = bf16[1, 1] parameter(3)
      ROOT r = bf16[1024, 1024] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
         lhs_contracting_dims={1},
         rhs_contracting_dims={1}
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloModule));
  EXPECT_FALSE(
      Normalize(module.get(), se::GpuComputeCapability{cc}, BF16, F32));
}

TEST_F(FloatSupportTest, MixedPrecisionRaggedDotIsNotNormalized) {
  auto cc = se::CudaComputeCapability::Hopper();
  constexpr absl::string_view kHloModule = R"(
    HloModule MixedPrecisionRaggedDot

    ENTRY main {
      lhs = bf16[64,9] parameter(0)
      rhs = bf16[2,9,8] parameter(1)
      gs = s64[2] parameter(2)
      ROOT rd = f32[64,8] ragged-dot(lhs, rhs, gs),
          lhs_contracting_dims={1}, rhs_contracting_dims={1},
          lhs_ragged_dims={0}, rhs_group_dims={0}
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloModule));
  EXPECT_FALSE(
      Normalize(module.get(), se::GpuComputeCapability{cc}, BF16, F32));
}

TEST_F(FloatSupportTest, AllToAllSplitDimensionS4IsNormalized) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    HloModule m

    ENTRY main {
      p0 = s4[128,128]{1,0:E(4)} parameter(0)
      ROOT r = s4[128,128]{1,0:E(4)} all-to-all(p0), replica_groups={{0,1}}, dimensions={0}
    }
  )"));
  EXPECT_TRUE(Normalize(
      module.get(),
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()}, S4, S8));
}

TEST_F(FloatSupportTest, AllToAllTupleShapeS4IsNormalized) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    HloModule m

    ENTRY main {
      p0 = s4[128,128]{1,0:E(4)} parameter(0)
      p1 = s4[128,128]{1,0:E(4)} parameter(1)
      ROOT r = (s4[128,128]{1,0:E(4)}, s4[128,128]{1,0:E(4)}) all-to-all(p0, p1), replica_groups={{0,1}}
    }
  )"));
  EXPECT_TRUE(Normalize(
      module.get(),
      se::GpuComputeCapability{se::CudaComputeCapability::Hopper()}, S4, S8));
}

TEST_F(FloatSupportTest, BF16FmaIsNotNormalizedOutsideTriton) {
  constexpr absl::string_view kHloModule = R"(
HloModule module

ENTRY main {
  p0 = bf16[4] parameter(0)
  p1 = bf16[4] parameter(1)
  p2 = bf16[4] parameter(2)
  ROOT r = bf16[4] fma(p0, p1, p2)
})";

  for (se::GpuComputeCapability cc :
       {se::GpuComputeCapability{se::CudaComputeCapability::Volta()},
        se::GpuComputeCapability{se::CudaComputeCapability::Ampere()},
        se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
        se::GpuComputeCapability{se::RocmComputeCapability("gfx942")},
        se::GpuComputeCapability{se::RocmComputeCapability("gfx1250")}}) {
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloModule));
    EXPECT_FALSE(Normalize(module.get(), cc, BF16, F32))
        << "bf16 fma should not be normalized outside Triton";
  }
}

TEST_F(FloatSupportTest, F8FmaIsNotNormalized) {
  for (auto [type_name, low_precision_type] :
       {std::pair<absl::string_view, PrimitiveType>{"f8e4m3fn", F8E4M3FN},
        std::pair<absl::string_view, PrimitiveType>{"f8e5m2", F8E5M2}}) {
    const std::string hlo_text = absl::Substitute(R"(
HloModule module

ENTRY main {
  p0 = $0[4] parameter(0)
  p1 = $0[4] parameter(1)
  p2 = $0[4] parameter(2)
  ROOT r = $0[4] fma(p0, p1, p2)
})",
                                                  type_name);
    ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_text));
    EXPECT_FALSE(
        Normalize(module.get(),
                  se::GpuComputeCapability{se::CudaComputeCapability::Hopper()},
                  low_precision_type, F16))
        << type_name << " fma should not be normalized to f16";
  }
}

TEST_F(FloatSupportTest, F32FmaIsNotSupportedAsLowPrecisionBf16) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule module

ENTRY main {
  p0 = f32[4] parameter(0)
  p1 = f32[4] parameter(1)
  p2 = f32[4] parameter(2)
  ROOT r = f32[4] fma(p0, p1, p2)
})"));
  const HloInstruction* fma = module->entry_computation()->root_instruction();
  GpuFloatSupport float_support(
      se::GpuComputeCapability{se::CudaComputeCapability::Ampere()}, BF16, F32);
  EXPECT_FALSE(float_support.SupportsLowPrecisionOperand(*fma, 0));
  EXPECT_FALSE(float_support.SupportsLowPrecisionOutput(*fma));
}

}  // namespace
}  // namespace xla::gpu
