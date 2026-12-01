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

#include "xla/backends/cpu/codegen/tiled/tiled_fusion_support.h"

#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/xla_data.pb.h"

namespace xla::cpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

class TiledFusionSupportTest : public HloHardwareIndependentTestBase {
 protected:
  absl::Status CheckFusionSupported(absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    const auto* fusion = Cast<HloFusionInstruction>(
        module->entry_computation()->root_instruction());
    return CheckTiledFusionSupported(*fusion);
  }

  absl::Status CheckTensorRanks(absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    const auto* fusion = Cast<HloFusionInstruction>(
        module->entry_computation()->root_instruction());
    return VerifyTensorRanks(*fusion);
  }
};

TEST_F(TiledFusionSupportTest, SupportedTilingTypes) {
  for (PrimitiveType type : {PRED, S8, S16, S32, S64, U8, U16, U32, U64, F16,
                             BF16, F32, F64, C64, C128}) {
    EXPECT_TRUE(IsSupportedTilingType(type)) << type;
  }
  for (PrimitiveType type : {S1, U1, S2, U2, S4, U4, F4E2M1FN, F6E2M3FN,
                             F6E3M2FN, F8E4M3FN, F8E5M2, F8E8M0FNU}) {
    EXPECT_FALSE(IsSupportedTilingType(type)) << type;
  }
}

TEST_F(TiledFusionSupportTest, InstructionAndShapeConstraints) {
  // Multi output fusion is rejected.
  EXPECT_THAT(
      CheckFusionSupported(R"hlo(
    HloModule mof
    fused {
      p0 = f32[16] parameter(0)
      a = f32[16] add(p0, p0)
      b = f32[16] multiply(p0, p0)
      ROOT t = (f32[16], f32[16]) tuple(a, b)
    }
    ENTRY main {
      p0 = f32[16] parameter(0)
      ROOT f = (f32[16], f32[16]) fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Multi-output fusions")));

  // Tuple operand is rejected.
  EXPECT_THAT(
      CheckFusionSupported(R"hlo(
    HloModule tuple_operand
    fused {
      p0 = (f32[16]) parameter(0)
      ROOT gte = f32[16] get-tuple-element(p0), index=0
    }
    ENTRY main {
      p0 = (f32[16]) parameter(0)
      ROOT f = f32[16] fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"),
      StatusIs(absl::StatusCode::kInternal, HasSubstr("Non-array operands")));

  // PRED -> U8 convert is rejected, while PRED -> F32 convert is supported.
  EXPECT_THAT(CheckFusionSupported(R"hlo(
    HloModule pred_to_u8
    fused {
      p0 = pred[16] parameter(0)
      ROOT c = u8[16] convert(p0)
    }
    ENTRY main {
      p0 = pred[16] parameter(0)
      ROOT f = u8[16] fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("not supported by the tiled CPU emitter")));
  EXPECT_THAT(CheckFusionSupported(R"hlo(
    HloModule pred_to_f32
    fused {
      p0 = pred[16] parameter(0)
      ROOT c = f32[16] convert(p0)
    }
    ENTRY main {
      p0 = pred[16] parameter(0)
      ROOT f = f32[16] fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"),
              IsOk());

  // Type changing PRED bitcast is rejected, while F32 -> S32 bitcast is ok.
  EXPECT_THAT(CheckFusionSupported(R"hlo(
    HloModule pred_to_u8_bitcast
    fused {
      p0 = pred[16] parameter(0)
      ROOT bc = u8[16] bitcast(p0)
    }
    ENTRY main {
      p0 = pred[16] parameter(0)
      ROOT f = u8[16] fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("not supported by the tiled CPU emitter")));
  EXPECT_THAT(CheckFusionSupported(R"hlo(
    HloModule f32_to_s32_bitcast
    fused {
      p0 = f32[16] parameter(0)
      ROOT bc = s32[16] bitcast(p0)
    }
    ENTRY main {
      p0 = f32[16] parameter(0)
      ROOT f = s32[16] fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"),
              IsOk());

  // Complex elementwise allowlist: add/abs allowed, exp rejected.
  EXPECT_THAT(CheckFusionSupported(R"hlo(
    HloModule complex_allowed
    fused {
      p0 = c64[16] parameter(0)
      sum = c64[16] add(p0, p0)
      ROOT mag = f32[16] abs(sum)
    }
    ENTRY main {
      p0 = c64[16] parameter(0)
      ROOT f = f32[16] fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"),
              IsOk());
  EXPECT_THAT(CheckFusionSupported(R"hlo(
    HloModule complex_exp
    fused {
      p0 = c64[16] parameter(0)
      ROOT e = c64[16] exponential(p0)
    }
    ENTRY main {
      p0 = c64[16] parameter(0)
      ROOT f = c64[16] fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("not supported by the tiled CPU emitter")));

  // Tiled GEMV and GEMM dots are accepted; small 2D dots routed to the naive
  // loop emitter are rejected.
  EXPECT_THAT(CheckFusionSupported(R"hlo(
    HloModule tiled_gemv_allowed
    fused {
      lhs = f32[64,32] parameter(0)
      rhs = f32[32] parameter(1)
      ROOT d = f32[64] dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      lhs = f32[64,32] parameter(0)
      rhs = f32[32] parameter(1)
      ROOT f = f32[64] fusion(lhs, rhs), kind=kLoop, calls=fused
    }
  )hlo"),
              IsOk());
  EXPECT_THAT(CheckFusionSupported(R"hlo(
    HloModule tiled_gemm_allowed
    fused {
      lhs = f32[16,32] parameter(0)
      rhs = f32[32,16] parameter(1)
      ROOT d = f32[16,16] dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      lhs = f32[16,32] parameter(0)
      rhs = f32[32,16] parameter(1)
      ROOT f = f32[16,16] fusion(lhs, rhs), kind=kLoop, calls=fused
    }
  )hlo"),
              IsOk());
  EXPECT_THAT(CheckFusionSupported(R"hlo(
    HloModule small_naive_dot_rejected
    fused {
      lhs = f32[2,2] parameter(0)
      rhs = f32[2,2] parameter(1)
      ROOT d = f32[2,2] dot(lhs, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      lhs = f32[2,2] parameter(0)
      rhs = f32[2,2] parameter(1)
      ROOT f = f32[2,2] fusion(lhs, rhs), kind=kLoop, calls=fused
    }
  )hlo"),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("not supported by the tiled CPU emitter")));

  // Broadcast, non scalar constant, and sub byte element types are rejected.
  EXPECT_THAT(CheckFusionSupported(R"hlo(
    HloModule broadcast_rejected
    fused {
      c = f32[] constant(1.0)
      ROOT b = f32[16] broadcast(c), dimensions={}
    }
    ENTRY main {
      ROOT f = f32[16] fusion(), kind=kLoop, calls=fused
    }
  )hlo"),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("not supported by the tiled CPU emitter")));
  EXPECT_THAT(CheckFusionSupported(R"hlo(
    HloModule non_scalar_constant_rejected
    fused {
      ROOT c = f32[2] constant({1.0, 2.0})
    }
    ENTRY main {
      ROOT f = f32[2] fusion(), kind=kLoop, calls=fused
    }
  )hlo"),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("not supported by the tiled CPU emitter")));
  EXPECT_THAT(CheckFusionSupported(R"hlo(
    HloModule sub_byte_rejected
    fused {
      p0 = s4[16] parameter(0)
      ROOT out = s4[16] add(p0, p0)
    }
    ENTRY main {
      p0 = s4[16] parameter(0)
      ROOT f = s4[16] fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("has a type, which is not supported")));
}

TEST_F(TiledFusionSupportTest, VerifyTensorRanksBoundary) {
  EXPECT_THAT(CheckTensorRanks(R"hlo(
    HloModule rank8
    fused {
      p0 = f32[2,1,1,1,1,1,1,2] parameter(0)
      ROOT out = f32[2,1,1,1,1,1,1,2] add(p0, p0)
    }
    ENTRY main {
      p0 = f32[2,1,1,1,1,1,1,2] parameter(0)
      ROOT f = f32[2,1,1,1,1,1,1,2] fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"),
              IsOk());

  EXPECT_THAT(CheckTensorRanks(R"hlo(
    HloModule rank9
    fused {
      p0 = f32[2,1,1,1,1,1,1,1,2] parameter(0)
      ROOT out = f32[2,1,1,1,1,1,1,1,2] add(p0, p0)
    }
    ENTRY main {
      p0 = f32[2,1,1,1,1,1,1,1,2] parameter(0)
      ROOT f = f32[2,1,1,1,1,1,1,1,2] fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("tensor rank too large")));

  EXPECT_THAT(CheckTensorRanks(R"hlo(
    HloModule tuple_rank8
    fused {
      p0 = f32[16] parameter(0)
      ROOT t = (f32[16], f32[16]) tuple(p0, p0)
    }
    ENTRY main {
      p0 = f32[16] parameter(0)
      ROOT f = (f32[16], f32[16]) fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"),
              IsOk());

  EXPECT_THAT(CheckTensorRanks(R"hlo(
    HloModule tuple_rank9
    fused {
      p0 = (f32[2,1,1,1,1,1,1,1,2]) parameter(0)
      ROOT gte = f32[2,1,1,1,1,1,1,1,2] get-tuple-element(p0), index=0
    }
    ENTRY main {
      p0 = (f32[2,1,1,1,1,1,1,1,2]) parameter(0)
      ROOT f = f32[2,1,1,1,1,1,1,1,2] fusion(p0), kind=kLoop, calls=fused
    }
  )hlo"),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("tensor rank too large")));
}

}  // namespace
}  // namespace xla::cpu
