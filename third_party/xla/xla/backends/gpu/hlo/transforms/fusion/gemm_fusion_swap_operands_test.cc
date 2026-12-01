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

#include "xla/backends/gpu/hlo/transforms/fusion/gemm_fusion_swap_operands.h"

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

class SwapOperandsTest : public HloHardwareIndependentTestBase {};

TEST_F(SwapOperandsTest, CodeGeneratingMovesToLhs) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule DotLayout

fcomp {
    p0 = bf16[64,768,320]{2,1,0} parameter(0)

    p1 = s4[64,448,320]{2,1,0} parameter(1)
    p1.c = bf16[64,448,320]{2,1,0} convert(p1)

    ROOT dot = bf16[64,768,448]{2,1,0} dot(p0, p1.c),
      lhs_batch_dims={0}, lhs_contracting_dims={2},
      rhs_batch_dims={0}, rhs_contracting_dims={2}
}

ENTRY main {
  p0 = bf16[64,768,320]{2,1,0} parameter(0)
  p1 = s4[64,448,320]{2,1,0} parameter(1)
  ROOT fusion = bf16[64,768,448]{2,1,0} fusion(p0, p1),
    kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
CHECK: bf16[64,448,768]{1,2,0} dot
CHECK-NEXT: bf16[64,768,448]{2,1,0} bitcast)"),
              IsOkAndHolds(true));
}

TEST_F(SwapOperandsTest, CodeGeneratingMovesToLhsMultipleNoncontracting) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule DotLayout

fcomp {
    p0 = bf16[768,96,320]{2,1,0} parameter(0)
    p0.r = bf16[73728,320]{1,0} reshape(p0)

    p1 = s4[448,320]{1,0} parameter(1)
    p1.c = bf16[448,320]{1,0} convert(p1)

    dot = bf16[73728,448]{1,0} dot(p0.r, p1.c),
      lhs_contracting_dims={1},
      rhs_contracting_dims={1}

    ROOT res = bf16[768,96,448]{2,1,0} bitcast(dot)
}

ENTRY main {
  p0 = bf16[768,96,320]{2,1,0} parameter(0)
  p1 = s4[448,320]{1,0} parameter(1)
  ROOT fusion = bf16[768,96,448]{2,1,0} fusion(p0, p1),
    kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
CHECK: bf16[448,73728]{0,1} dot
CHECK-NEXT: bf16[73728,448]{1,0} bitcast)"),
              IsOkAndHolds(true));
}

// In cases where the non-contracting dimension is split, we can still swap the
// operands since the Triton emitter can now handle multiple non-contracting
// dimensions.
TEST_F(SwapOperandsTest, MultipleNoncontractingIsSwapped) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule DotLayout

fcomp {
    p0 = bf16[768,96,320]{2,1,0} parameter(0)

    p1 = s4[448,320]{1,0} parameter(1)
    p1.c = bf16[448,320]{1,0} convert(p1)

    ROOT dot = bf16[768,96,448]{2,1,0} dot(p0, p1.c),
      lhs_contracting_dims={2},
      rhs_contracting_dims={1}
}

ENTRY main {
  p0 = bf16[768,96,320]{2,1,0} parameter(0)
  p1 = s4[448,320]{1,0} parameter(1)
  ROOT fusion = bf16[768,96,448]{2,1,0} fusion(p0, p1),
    kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(true));
}

TEST_F(SwapOperandsTest, DoNotSwapSmallRhsNoncontracting) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule DotLayout

fcomp {
    p0 = bf16[64,768,320]{2,1,0} parameter(0)

    p1 = s4[64,32,320]{2,1,0} parameter(1)
    p1.c = bf16[64,32,320]{2,1,0} convert(p1)

    ROOT dot = bf16[64,768,32]{2,1,0} dot(p0, p1.c),
      lhs_batch_dims={0}, lhs_contracting_dims={2},
      rhs_batch_dims={0}, rhs_contracting_dims={2}
}

ENTRY main {
  p0 = bf16[64,768,320]{2,1,0} parameter(0)
  p1 = s4[64,32,320]{2,1,0} parameter(1)
  ROOT fusion = bf16[64,768,32]{2,1,0} fusion(p0, p1),
    kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SwapOperandsTest, BothNonCodeGeneratingSwapSmallLhs) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule DotLayout

fcomp {
    p0 = bf16[64,32,320]{2,1,0} parameter(0)
    p1 = bf16[64,448,320]{2,1,0} parameter(1)

    ROOT dot = bf16[64,32,448]{2,1,0} dot(p0, p1),
      lhs_batch_dims={0}, lhs_contracting_dims={2},
      rhs_batch_dims={0}, rhs_contracting_dims={2}
}

ENTRY main {
  p0 = bf16[64,32,320]{2,1,0} parameter(0)
  p1 = bf16[64,448,320]{2,1,0} parameter(1)
  ROOT fusion = bf16[64,32,448]{2,1,0} fusion(p0, p1),
    kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
CHECK: bf16[64,448,32]{1,2,0} dot
CHECK-NEXT: bf16[64,32,448]{2,1,0} bitcast)"),
              IsOkAndHolds(true));
}

TEST_F(SwapOperandsTest, BothCodeGeneratingSwapSmallLhs) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule DotLayout

fcomp {
    p0 = s4[64,32,320]{2,1,0} parameter(0)
    p0.c = bf16[64,32,320]{2,1,0} convert(p0)
    p1 = s4[64,448,320]{2,1,0} parameter(1)
    p1.c = bf16[64,448,320]{2,1,0} convert(p1)

    ROOT dot = bf16[64,32,448]{2,1,0} dot(p0.c, p1.c),
      lhs_batch_dims={0}, lhs_contracting_dims={2},
      rhs_batch_dims={0}, rhs_contracting_dims={2}
}

ENTRY main {
  p0 = s4[64,32,320]{2,1,0} parameter(0)
  p1 = s4[64,448,320]{2,1,0} parameter(1)
  ROOT fusion = bf16[64,32,448]{2,1,0} fusion(p0, p1),
    kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
CHECK: bf16[64,448,32]{1,2,0} dot
CHECK-NEXT: bf16[64,32,448]{2,1,0} bitcast)"),
              IsOkAndHolds(true));
}

TEST_F(SwapOperandsTest, BothCodeGeneratingSwapLargerRhs) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule DotLayout

fcomp {
    p0 = f32[256,10240]{1,0} parameter(0)
    p1 = bf16[10240]{0} parameter(1)
    p2 = s8[16384,10240]{1,0} parameter(2)
    c1 = f32[10240]{0} convert(p1)
    b1 = f32[256,10240]{1,0} broadcast(c1), dimensions={1}
    lhs = f32[256,10240]{1,0} multiply(p0, b1)
    rhs = f32[16384,10240]{1,0} convert(p2)

    ROOT dot = f32[256,16384]{1,0} dot(lhs, rhs),
      lhs_contracting_dims={1}, rhs_contracting_dims={1}
}

ENTRY main {
  p0 = f32[256,10240]{1,0} parameter(0)
  p1 = bf16[10240]{0} parameter(1)
  p2 = s8[16384,10240]{1,0} parameter(2)
  ROOT fusion = f32[256,16384]{1,0} fusion(p0, p1, p2),
    kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
CHECK: f32[16384,256]{0,1} dot(%rhs, %lhs)
CHECK-NEXT: f32[256,16384]{1,0} bitcast)"),
              IsOkAndHolds(true));
  // Running again is a no-op because the larger operand is now on the LHS.
  EXPECT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SwapOperandsTest,
       BothCodeGeneratingMultipleNonContractingSwapLargerRhs) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule DotLayout

fcomp {
    p0 = f32[32,8,10240]{2,1,0} parameter(0)
    p1 = bf16[10240]{0} parameter(1)
    p2 = s8[16,1024,10240]{2,1,0} parameter(2)
    c1 = f32[10240]{0} convert(p1)
    b1 = f32[32,8,10240]{2,1,0} broadcast(c1), dimensions={2}
    lhs = f32[32,8,10240]{2,1,0} multiply(p0, b1)
    rhs = f32[16,1024,10240]{2,1,0} convert(p2)

    ROOT dot = f32[32,8,16,1024]{3,2,1,0} dot(lhs, rhs),
      lhs_contracting_dims={2}, rhs_contracting_dims={2}
}

ENTRY main {
  p0 = f32[32,8,10240]{2,1,0} parameter(0)
  p1 = bf16[10240]{0} parameter(1)
  p2 = s8[16,1024,10240]{2,1,0} parameter(2)
  ROOT fusion = f32[32,8,16,1024]{3,2,1,0} fusion(p0, p1, p2),
    kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
CHECK: f32[16,1024,32,8]{1,0,3,2} dot(%rhs, %lhs)
CHECK-NEXT: f32[32,8,16,1024]{3,2,1,0} bitcast)"),
              IsOkAndHolds(true));
}

TEST_F(SwapOperandsTest, BothCodeGeneratingDoNotSwapEqualOrLargerLhs) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule DotLayout

fcomp {
    p0 = f32[256,10240]{1,0} parameter(0)
    p1 = bf16[10240]{0} parameter(1)
    p2 = s8[256,10240]{1,0} parameter(2)
    c1 = f32[10240]{0} convert(p1)
    b1 = f32[256,10240]{1,0} broadcast(c1), dimensions={1}
    lhs = f32[256,10240]{1,0} multiply(p0, b1)
    rhs = f32[256,10240]{1,0} convert(p2)

    ROOT dot = f32[256,256]{1,0} dot(lhs, rhs),
      lhs_contracting_dims={1}, rhs_contracting_dims={1}
}

ENTRY main {
  p0 = f32[256,10240]{1,0} parameter(0)
  p1 = bf16[10240]{0} parameter(1)
  p2 = s8[256,10240]{1,0} parameter(2)
  ROOT fusion = f32[256,256]{1,0} fusion(p0, p1, p2),
    kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SwapOperandsTest, LhsCodeGeneratingOnlyDoNotSwapLargerRhs) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule DotLayout

fcomp {
    p0 = s8[256,10240]{1,0} parameter(0)
    lhs = f32[256,10240]{1,0} convert(p0)
    rhs = f32[16384,10240]{1,0} parameter(1)

    ROOT dot = f32[256,16384]{1,0} dot(lhs, rhs),
      lhs_contracting_dims={1}, rhs_contracting_dims={1}
}

ENTRY main {
  p0 = s8[256,10240]{1,0} parameter(0)
  rhs = f32[16384,10240]{1,0} parameter(1)
  ROOT fusion = f32[256,16384]{1,0} fusion(p0, rhs),
    kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SwapOperandsTest, BothNonCodeGeneratingDoNotSwapIfBothLarge) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule DotLayout

fcomp {
    p0 = bf16[64,256,320]{2,1,0} parameter(0)
    p1 = bf16[64,448,320]{2,1,0} parameter(1)

    ROOT dot = bf16[64,256,448]{2,1,0} dot(p0, p1),
      lhs_batch_dims={0}, lhs_contracting_dims={2},
      rhs_batch_dims={0}, rhs_contracting_dims={2}
}

ENTRY main {
  p0 = bf16[64,256,320]{2,1,0} parameter(0)
  p1 = bf16[64,448,320]{2,1,0} parameter(1)
  ROOT fusion = bf16[64,256,448]{2,1,0} fusion(p0, p1),
    kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SwapOperandsTest, BothNonCodeGeneratingDoNotSwapIfBothSmall) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule DotLayout

fcomp {
    p0 = bf16[64,32,320]{2,1,0} parameter(0)
    p1 = bf16[64,48,320]{2,1,0} parameter(1)

    ROOT dot = bf16[64,32,48]{2,1,0} dot(p0, p1),
      lhs_batch_dims={0}, lhs_contracting_dims={2},
      rhs_batch_dims={0}, rhs_contracting_dims={2}
}

ENTRY main {
  p0 = bf16[64,32,320]{2,1,0} parameter(0)
  p1 = bf16[64,48,320]{2,1,0} parameter(1)
  ROOT fusion = bf16[64,32,48]{2,1,0} fusion(p0, p1),
    kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(false));
}

TEST_F(SwapOperandsTest, MultipleParameterIsFine) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule MultipleParameterIsFine

fcomp {
  p0 = bf16[8,1536]{1,0} parameter(0)
  p1 = s8[1536,1536]{1,0} parameter(1)
  p2 = s8[1536,1536]{1,0} parameter(2)
  c1 = s8[1536,3072]{1,0} concatenate(s8[1536,1536]{1,0} p1, s8[1536,1536]{1,0} p2), dimensions={1}
  c2 = bf16[1536,3072]{1,0} convert(s8[1536,3072]{1,0} c1)
  ROOT %dot.2515 = bf16[8,3072]{1,0} dot(bf16[8,1536]{1,0} p0, bf16[1536,3072]{1,0} c2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY main {
  p0 = bf16[8,1536]{1,0} parameter(0)
  p1 = s8[1536,1536]{1,0} parameter(1)
  p2 = s8[1536,1536]{1,0} parameter(2)
  ROOT %micro_kernel = bf16[8,3072]{1,0} fusion(p0, p1, p2), kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(true));
}

TEST_F(SwapOperandsTest, MultipleLhsNonContractingDims) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule MultipleLhsNonContractingDims

%fused_computation (param_0: bf16[4,8,2048,1,1], param_1.3: s8[2048,12288], param_2: s8[2048,12288]) -> bf16[4,8,1,1,24576] {
  %param_0 = bf16[4,8,2048,1,1]{4,3,2,1,0} parameter(0)
  %param_1.3 = s8[2048,12288]{1,0} parameter(1)
  %param_2 = s8[2048,12288]{1,0} parameter(2)
  %concatenate.0 = s8[2048,24576]{1,0} concatenate(%param_1.3, %param_2), dimensions={1}
  %bitcast.1358 = s8[24576,2048]{0,1} bitcast(%concatenate.0)
  %convert.130 = bf16[24576,2048]{0,1} convert(%bitcast.1358)
  ROOT %dot.0 = bf16[4,8,1,1,24576]{4,3,2,1,0} dot(%param_0, %convert.130), lhs_contracting_dims={2}, rhs_contracting_dims={1}
}

ENTRY main {
  p0 = bf16[4,8,2048,1,1]{4,3,2,1,0} parameter(0)
  p1 = s8[2048,12288]{1,0} parameter(1)
  p2 = s8[2048,12288]{1,0} parameter(2)
  ROOT %fusion = bf16[4,8,1,1,24576]{4,3,2,1,0} fusion(p0, p1, p2), kind=kCustom, calls=%fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(true));
}

std::string HloWithOperandPrecision(absl::string_view operand_precision) {
  return absl::StrFormat(R"(
HloModule SwapOperandPrecision

fcomp {
  lhs = f32[32,64]{1,0} parameter(0)
  rhs = f32[128,64]{1,0} parameter(1)
  ROOT dot = f32[32,128]{1,0} dot(lhs, rhs),
      lhs_contracting_dims={1}, rhs_contracting_dims={1},
      operand_precision={%s}
}

ENTRY main {
  lhs = f32[32,64]{1,0} parameter(0)
  rhs = f32[128,64]{1,0} parameter(1)
  ROOT fusion = f32[32,128]{1,0} fusion(lhs, rhs), kind=kCustom,
      calls=fcomp,
      backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
}
)",
                         operand_precision);
}

TEST_F(SwapOperandsTest, SwapsPerOperandPrecision) {
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(HloWithOperandPrecision("high,highest")));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
CHECK: dot(%rhs, %lhs), lhs_contracting_dims={1}, rhs_contracting_dims={1}, operand_precision={highest,high}
)"),
              IsOkAndHolds(true));
}

TEST_F(SwapOperandsTest, SwapsSinglePerOperandPrecision) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        HloWithOperandPrecision("high")));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
CHECK: dot(%rhs, %lhs), lhs_contracting_dims={1}, rhs_contracting_dims={1}, operand_precision={default,high}
)"),
              IsOkAndHolds(true));
}

TEST_F(SwapOperandsTest, SwapsOperandsWithEmptyPrecisionConfig) {
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(HloWithOperandPrecision("")));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
CHECK: dot(%rhs, %lhs), lhs_contracting_dims={1}, rhs_contracting_dims={1}{{$}}
)"),
              IsOkAndHolds(true));
}

TEST_F(SwapOperandsTest, RejectsTooManyOperandPrecisionEntries) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(
                           HloWithOperandPrecision("high,default,high")));
  EXPECT_THAT(
      GemmFusionSwapOperands().Run(module.get()),
      StatusIs(
          absl::StatusCode::kInternal,
          HasSubstr(
              "Dot has 3 operand precision entries; expected at most 2.")));
}

TEST_F(SwapOperandsTest, SwappedDotKeepsFrontendAttributes) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule DotLayout

fcomp {
    p0 = bf16[64,768,320]{2,1,0} parameter(0)

    p1 = s4[64,448,320]{2,1,0} parameter(1)
    p1.c = bf16[64,448,320]{2,1,0} convert(p1)

    ROOT dot = bf16[64,768,448]{2,1,0} dot(p0, p1.c),
      lhs_batch_dims={0}, lhs_contracting_dims={2},
      rhs_batch_dims={0}, rhs_contracting_dims={2},
      frontend_attributes={_scheduling_group_id="1"}
}

ENTRY main {
  p0 = bf16[64,768,320]{2,1,0} parameter(0)
  p1 = s4[64,448,320]{2,1,0} parameter(1)
  ROOT fusion = bf16[64,768,448]{2,1,0} fusion(p0, p1),
    kind=kCustom, calls=fcomp,
    backend_config={"fusion_backend_config":{"kind":"__triton_gemm"}}
})"));
  ASSERT_THAT(GemmFusionSwapOperands().Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
CHECK: bf16[64,448,768]{1,2,0} dot
CHECK-SAME: frontend_attributes={_scheduling_group_id="1"}
CHECK-NEXT: bf16[64,768,448]{2,1,0} bitcast)"),
              IsOkAndHolds(true));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
