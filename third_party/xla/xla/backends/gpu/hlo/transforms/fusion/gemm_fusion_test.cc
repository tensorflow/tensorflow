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

#include "xla/backends/gpu/hlo/transforms/fusion/gemm_fusion.h"

#include <memory>
#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/autotuning.pb.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/pattern_matcher.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::Contains;
using ::testing::Each;
using ::testing::Not;
using ::testing::UnorderedElementsAre;

namespace m = ::xla::match;

auto ParamOrBitcastParam() {
  return m::AnyOf<HloInstruction>(m::Parameter(), m::Bitcast(m::Parameter()));
}

auto TransposeOrBitcastTranspose() {
  return m::AnyOf<HloInstruction>(m::Transpose(m::Parameter()),
                                  m::Bitcast(m::Transpose(m::Parameter())));
}

template <typename Pattern>
auto TransposeOrTransposeBitcast(Pattern pattern) {
  return m::AnyOf<HloInstruction>(m::Transpose(pattern),
                                  m::Transpose(m::Bitcast(pattern)));
}

class GemmFusionTest : public HloHardwareIndependentTestBase {
 public:
  GemmFusionTest()
      : HloHardwareIndependentTestBase(
            /*verifier_layout_sensitive=*/true,
            /*allow_mixed_precision_in_hlo_verifier=*/false) {}

  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        HloHardwareIndependentTestBase::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_triton_gemm_any(false);
    debug_options.set_xla_gpu_gemm_rewrite_size_threshold(0);
    return debug_options;
  }

  se::DeviceDescription device_info_{TestGpuDeviceInfo::H100SXMDeviceInfo()};

  void MatchHloModule(HloModule& module, absl::string_view pattern) {
    ASSERT_OK_AND_ASSIGN(bool filecheck_result,
                         RunFileCheck(module.ToString(), pattern));
    EXPECT_TRUE(filecheck_result);
  }
};

TEST_F(GemmFusionTest, TransposeSubdimensionGroup) {
  // This HLO is artificial because unnecessary reshapes get optimized
  // out during compilation. It tests the ability of GemmFusion
  // to handle transposes of groups of subdimensions.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[32,3] parameter(0)
  t1 = f32[3,32] transpose(p0), dimensions={1,0}
  r1 = f32[3,8,4] reshape(t1)
  r0 = f32[3,32] reshape(r1)
  p1 = f16[32,7] parameter(1)
  c1 = f32[32,7] convert(p1)
  ROOT d = f32[3,7] dot(r0, c1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Op(), m::Op())));
}

TEST_F(GemmFusionTest, BitcastIsHoistedAboveElementwise) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[32,3] parameter(0)
  p1 = s8[8,28] parameter(1)
  c1 = f32[8,28] convert(p1)
  b1 = f32[32,7] bitcast(c1)
  ROOT d = f32[3,7] dot(p0, b1),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Bitcast(m::Parameter()))));
}

TEST_F(GemmFusionTest, BitcastIsHoistedAboveMultiOperandElementwise) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[32,3] parameter(0)
  p1 = f16[8,28] parameter(1)
  p2 = f16[8,28] parameter(2)
  c1 = f16[8,28] add(p1, p2)
  b1 = f16[32,7] bitcast(c1)
  ROOT d = f16[3,7] dot(p0, b1),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(), m::Bitcast(m::Parameter()),
                                   m::Bitcast(m::Parameter()))));
}

TEST_F(GemmFusionTest, BitcastIsNotHoistedAboveLayoutChangingCopy) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[2,3]{0,1} parameter(0)
  p1 = f32[2,2]{1,0} parameter(1)
  copy = f32[2,3]{1,0} copy(p0)
  bitcast = f32[3,2]{1,0} bitcast(copy)
  ROOT dot = f32[3,2]{1,0} dot(bitcast, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  Literal lhs = LiteralUtil::CreateR2<float>({{0, 1, 2}, {3, 4, 5}});
  lhs = lhs.Relayout(
      module->entry_computation()->parameter_instruction(0)->shape());
  Literal rhs = LiteralUtil::CreateR2<float>({{1, 0}, {0, 1}});
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       HloEvaluator().Evaluate(*module, {&lhs, &rhs}));

  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  ASSERT_OK(module->Verify());

  ASSERT_OK_AND_ASSIGN(Literal actual,
                       HloEvaluator().Evaluate(*module, {&lhs, &rhs}));
  EXPECT_EQ(expected, actual);
}

TEST_F(GemmFusionTest, BitcastIsHoistedAboveBroadcast) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[32,3] parameter(0)
  p1 = f32[8,4] parameter(1)
  br = f32[8,4,7] broadcast(p1), dimensions={0,1}
  b1 = f32[32,7] bitcast(br)
  ROOT d = f32[3,7] dot(p0, b1),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Bitcast(m::Parameter()))));
}

TEST_F(GemmFusionTest, BitcastIsHoistedAboveTranspose) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[7,6] parameter(0)
  transpose = f32[6,7] transpose(p0), dimensions={1,0}
  bitcast = f32[2,3,7] bitcast(transpose)
  p1 = f32[2,5,7] parameter(1)
  ROOT result = f32[2,3,5] dot(bitcast, p1),
    lhs_contracting_dims={2}, lhs_batch_dims={0},
    rhs_contracting_dims={2}, rhs_batch_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Bitcast(m::Parameter()))));
}

TEST_F(GemmFusionTest, BitcastSinksPastElementwise) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[32,6] parameter(0)
  p1 = f32[32,7] parameter(1)
  d = f32[6,7] dot(p0, p1),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
  b1 = f32[14,3] bitcast(d)
  ROOT c1 = s8[14,3] convert(b1)
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::Fusion())));
}

TEST_F(GemmFusionTest, BitcastDoesNotSinkPastLayoutChangingCopy) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[3,2]{1,0} parameter(0)
  p1 = f32[2,2]{1,0} parameter(1)
  dot = f32[3,2]{1,0} dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  bitcast = f32[2,3]{1,0} bitcast(dot)
  ROOT copy = f32[2,3]{0,1} copy(bitcast)
})"));
  Literal lhs = LiteralUtil::CreateR2<float>({{0, 1}, {2, 3}, {4, 5}});
  Literal rhs = LiteralUtil::CreateR2<float>({{1, 0}, {0, 1}});
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       HloEvaluator().Evaluate(*module, {&lhs, &rhs}));

  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  ASSERT_OK(module->Verify());

  ASSERT_OK_AND_ASSIGN(Literal actual,
                       HloEvaluator().Evaluate(*module, {&lhs, &rhs}));
  EXPECT_EQ(expected, actual);
}

TEST_F(GemmFusionTest, MultipleBitcastsSink) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[32,16] parameter(0)
  p1 = f32[32,14] parameter(1)
  d = f32[16,14] dot(p0, p1),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
  b1 = f32[8,2,14] bitcast(d)
  b2 = f32[8,2,7,2] bitcast(b1)
  b3 = f32[4,2,2,7,2] bitcast(b2)
  ROOT c1 = s8[4,2,2,7,2] convert(b3)
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::Fusion())));
  MatchHloModule(*module, R"(
; CHECK-NOT: bitcast
; CHECK: ENTRY
)");
}

TEST_F(GemmFusionTest, BitcastSinksPastBroadcast) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[3,7] parameter(0)
  p1 = f32[5,7] parameter(1)
  dot = f32[3,5] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={1}
  bitcast = f32[15] bitcast(dot)
  ROOT broadcast = f32[2,15,6] broadcast(bitcast), dimensions={1}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::Fusion())));
}

TEST_F(GemmFusionTest, BitcastSinksPastTranspose) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[2,3,7] parameter(0)
  p1 = f32[2,5,7] parameter(1)
  dot = f32[2,3,5] dot(p0, p1),
    lhs_contracting_dims={2}, lhs_batch_dims={0},
    rhs_contracting_dims={2}, rhs_batch_dims={0}
  bitcast = f32[6,5] bitcast(dot)
  ROOT transpose = f32[5,6] transpose(bitcast), dimensions={1,0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::Fusion())));
}

TEST_F(GemmFusionTest, UnhoistedBitcastCanStillBeFused) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[257] parameter(0)
  c0 = f32[257] convert(p0)
  sl = f32[256] slice(c0), slice={[0:256]}
  bi = f32[16,16] bitcast(sl)
  p1 = f32[16,7] parameter(1)
  ROOT d = f32[16,7] dot(bi, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, UnhoistedBitcastIsNotFusedAtEdge) {
  // The bitcast/reshape cannot be hoisted above the concat, but all are
  // included in the search space. When it cannot tile the concat, the fusion
  // cuts off before the concat. We need to make sure the bitcast is on the
  // outside of the fusion to give the best tiling options.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[64,4,4] parameter(0)
  p2 = f32[64,4,4] parameter(2)
  c = f32[64,4,8] concatenate(p0, p2), dimensions={2}
  r1 = f32[16,16,8] reshape(c)
  bi = f32[256,8] bitcast(r1)
  p1 = s8[8,7] parameter(1)
  c1 = f32[8,7] convert(p1)
  ROOT d = f32[256,7] dot(bi, c1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // Confirm the bitcast is on the outside of the fusion.
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Bitcast(m::Concatenate()), m::Parameter())));
}

TEST_F(GemmFusionTest, UnsunkBitcastIsNotFusedAtRoot) {
  // The bitcast/reshape cannot be sunk below the concat, but all are included
  // in the search space. When it cannot tile the reshape, and cuts off the
  // fusion between the bitcast & the reshape. We need to make sure the bitcast
  // is on the outside of the fusion to give the best tiling options.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[16,8] parameter(0)
  p1 = s8[8,7] parameter(1)
  c1 = f32[8,7] convert(p1)
  d = f32[16,7] dot(p0, c1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  b1 = f32[2,8,7] bitcast(d)
  p2 = f32[4,4,7] parameter(2)
  r1 = f32[4,4,7] reshape(b1)
  ROOT c = f32[8,4,7] concatenate(r1, p2), dimensions={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // Confirm the bitcast is on the outside of the fusion.
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Concatenate(m::Reshape(m::Bitcast(m::Fusion())),
                                        m::Parameter())));
}

TEST_F(GemmFusionTest, PartiallySunkBitcastIsNotFusedAtRoot) {
  // The bitcast/reshape cannot be sunk below the concat, but all are included
  // in the search space. When it cannot tile the reshape, the fusion cuts off
  // between the bitcast & the reshape. We need to make sure the bitcast
  // is on the outside of the fusion to give the best tiling options.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[16,8] parameter(0)
  p1 = s8[8,7] parameter(1)
  c1 = f32[8,7] convert(p1)
  d = f32[16,7] dot(p0, c1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  b1 = f32[2,8,7] bitcast(d)
  n1 = f32[2,8,7] negate(b1)
  p2 = f32[4,4,7] parameter(2)
  r1 = f32[4,4,7] reshape(n1)
  ROOT c = f32[8,4,7] concatenate(r1, p2), dimensions={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // Confirm the bitcast is on the outside of the fusion.
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Concatenate(m::Reshape(m::Bitcast(m::Fusion())),
                                        m::Parameter())));
}

TEST_F(GemmFusionTest, BitcastOperandOfUserOfDotIsHoisted) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[32,6] parameter(0)
  p1 = f32[32,7] parameter(1)
  d = f32[6,7] dot(p0, p1),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
  p2 = f32[2,3] parameter(2)
  b1 = f32[6] bitcast(p2)
  br = f32[6,7] broadcast(b1), dimensions={0}
  ROOT a = f32[6,7] add(d, br)
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(), m::Parameter(),
                                   m::Bitcast(m::Parameter()))));
}

TEST_F(GemmFusionTest, BitcastIsBothSunkAndHoisted) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[32,6] parameter(0)
  p1 = f32[32,7] parameter(1)
  d = f32[6,7] dot(p0, p1),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
  b1 = f32[3,14] bitcast(d)
  p2 = f32[3,14] parameter(2)
  ROOT a = f32[3,14] add(b1, p2)
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Bitcast(m::Fusion(m::Bitcast(m::Parameter()),
                                      m::Parameter(), m::Parameter()))));
}

// The epilogue of `d0` absorbs `b1`, the only user of `d1`. `d1` must still be
// fused even though the instruction through which it was reachable is removed.
TEST_F(GemmFusionTest, DotWhoseUserIsFusedIntoAnotherDotEpilogueIsFused) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[32,6] parameter(0)
  p1 = f32[32,14] parameter(1)
  d0 = f32[6,14] dot(p0, p1),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
  p2 = f32[32,42] parameter(2)
  p3 = f32[32,2] parameter(3)
  d1 = f32[42,2] dot(p2, p3),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
  b1 = f32[6,14] bitcast(d1)
  ROOT m = f32[6,14] multiply(d0, b1)
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->instructions(),
              Each(Not(GmockMatch(m::Dot()))));
}

TEST_F(GemmFusionTest, BitcastIsHoistedAboveConstants) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[16,2,3] parameter(0)
  constant2 = f32[1,1] constant({{1}})
  broadcast2 = f32[1,1,16,2,3] broadcast(constant2), dimensions={1,0}
  reshape2 = f32[16,2,3] reshape(broadcast2)
  add2 = f32[16,2,3] add(p0, reshape2)
  reshape1 = f32[32,3] reshape(add2)
  p1 = s8[8,28] parameter(1)
  constant = s8[] constant(5)
  broadcast = s8[8,28] broadcast(constant), dimensions={}
  add = s8[8,28] add(p1, broadcast)
  c1 = f32[8,28] convert(add)
  b1 = f32[32,7] bitcast(c1)
  ROOT d = f32[3,7] dot(reshape1, b1),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Bitcast(m::Parameter()),
                                   m::Bitcast(m::Parameter()))));
  MatchHloModule(*module, R"(
; CHECK-NOT: bitcast
; CHECK-NOT: reshape
; CHECK: ENTRY
)");
}

TEST_F(GemmFusionTest, DoNotHoistBitcastOverParameterWithNonBitcastUsers) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = bf16[32,12] parameter(0)
  t2 = bf16[12,32] transpose(p0), dimensions={1,0}
  b1 = bf16[32,3,4] bitcast(p0)
  t1 = bf16[32,4,3] transpose(b1), dimensions={0,2,1}
  ROOT d = bf16[4,3,12] dot(t1, t2),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter())));
}

TEST_F(GemmFusionTest, HoistBitcastOverMultipleEqualBitcasts) {
  // This is an example of when a single bitcast turns into 2 different bitcasts
  // due to hoisting over a binary operation, but then they come from the same
  // parameter, and should still get hoisted.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = bf16[32,12] parameter(0)
  e = bf16[32,12] exponential(p0)
  c = bf16[] constant(7)
  b = bf16[32,12] broadcast(c), dimensions={}
  m = bf16[32,12] add(p0, b)
  a = bf16[32,12] add(e, m)
  bc = bf16[12,32] bitcast(a)
  p1 = bf16[32,3] parameter(1)
  ROOT d = bf16[12,3] dot(bc, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(), m::Bitcast(m::Parameter()),
                                   m::Bitcast(m::Parameter()))));
}

TEST_F(GemmFusionTest, HoistBitcastOverParameterWithMultipleBitcastUsers) {
  // Regression test for b/524943134.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[32,3] parameter(0)
  p1 = f32[8,28] parameter(1)
  b1 = f32[32,7] bitcast(p1)
  b2 = f32[32,7] bitcast(p1)
  add = f32[32,7] add(b1, b2)
  ROOT d = f32[3,7] dot(p0, add),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(), m::Bitcast(m::Parameter()),
                                   m::Bitcast(m::Parameter()))));
}

TEST_F(GemmFusionTest, HoistBitcastAcrossTransposeWithTrivialDimension) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = f32[42,1]{1,0} parameter(0)
  t = f32[1,42]{1,0} transpose(p0), dimensions={1,0}
  b0 = f32[1,2,21,1]{3,2,1,0} bitcast(t)
  b1 = f32[2,21,1]{2,1,0} bitcast(b0)
  p1 = f32[2,1,42]{2,1,0} parameter(1)
  ROOT d = f32[2,21,42]{2,1,0} dot(b1, p1), lhs_batch_dims={0},
    rhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_contracting_dims={1}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  MatchHloModule(*module, R"(
; CHECK: %fused_computation
; CHECK-NOT: bitcast
; CHECK: f32[2,21,1]{2,1,0} transpose({{.*}}), dimensions={0,1,2}
; CHECK-NOT: bitcast
; CHECK: ENTRY
; CHECK: %[[B:.*]] = f32[2,21,1]{{.*}} bitcast
; CHECK: fusion({{.*}}, %[[B]])
)");
}

TEST_F(GemmFusionTest, BitcastChain) {
  // This HLO is artificial because unnecessary reshapes get optimized
  // out during compilation. It tests the ability of GemmFusion
  // to handle various kinds of bitcasts.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = s8[60,5] parameter(0)
  r0 = s8[3,20,5] reshape(p0)
  c0 = f16[3,20,5] convert(r0)
  p1 = f16[3,200] parameter(1)
  r12 = f16[600] reshape(p1)
  r11 = f16[30,20] reshape(r12)
  r1 = f16[3,10,20] reshape(r11)
  ROOT d = f16[3,5,10] dot(c0, r1),
    lhs_contracting_dims={1}, rhs_contracting_dims={2},
    lhs_batch_dims={0}, rhs_batch_dims={0}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(ParamOrBitcastParam(), ParamOrBitcastParam())));
}

TEST_F(GemmFusionTest, SplitDimensionTwice) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = s8[4,2,32,4,2] parameter(0)
  r1 = s8[8,32,8] reshape(p0)
  t1 = s8[32,8,8] transpose(r1), dimensions={1,0,2}
  r0 = s8[32,64] reshape(t1)
  c1 = f16[32,64] convert(r0)
  p1 = s8[32,32] parameter(1)
  c0 = f16[32,32] convert(p1)
  ROOT d = f16[64,32] dot(c1, c0),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(ParamOrBitcastParam(), ParamOrBitcastParam())));
}

TEST_F(GemmFusionTest, FuseDotWithTrivialNoncontractingDim) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = s8[60,5] parameter(0)
  r0 = s8[3,20,5] reshape(p0)
  c0 = f16[3,20,5] convert(r0)
  p1 = f16[3,1,20] parameter(1)
  ROOT d = f16[3,5,1] dot(c0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={2},
    lhs_batch_dims={0}, rhs_batch_dims={0}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(ParamOrBitcastParam(), ParamOrBitcastParam())));
}

TEST_F(GemmFusionTest, FuseSliceOfParameterWithOtherUsers) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = f32[97,121] parameter(0)
  s0 = f32[7,101] slice(p0), slice={[3:10], [10:111]}
  p1 = f32[101,16] parameter(1)
  d = f32[16,7] dot(p1, s0),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}
  sout1 = f32[3,33] slice(p0), slice={[10:13], [20:53]}
  ROOT t = tuple(d, sout1)
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
}

TEST_F(GemmFusionTest, FuseSliceWithOtherUsersWhenDotHasSmallK) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = bf16[512,3584]{1,0} parameter(0)
  p1 = bf16[3584,14400]{0,1} parameter(1)
  p2 = bf16[64,14336]{1,0} parameter(2)

  d0 = bf16[512,14400]{1,0} dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  sl0 = bf16[512,14336]{1,0} slice(d0), slice={[0:512], [0:14336]}

  sl1 = bf16[512,64]{1,0} slice(d0), slice={[0:512], [14336:14400]}
  d1 = bf16[512,14336]{1,0} dot(sl1, p2), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT a0 = bf16[512,14336]{1,0} add(sl0, d1)
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));

  // Check that the second dot is fused and the fusion contains sl1.
  // We make no assumptions about other fusions.
  const HloInstruction* fusion_d1 = nullptr;
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Add(m::Op(), m::Fusion(&fusion_d1))));
  EXPECT_THAT(
      fusion_d1->called_computations()[0]->root_instruction(),
      GmockMatch(m::Dot(m::Slice(m::Parameter()).WithShape(BF16, {512, 64}),
                        m::Parameter())));
}

TEST_F(GemmFusionTest, DoNotFuseSliceOfMixedDimensions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = bf16[768,64] parameter(0)
  s0 = bf16[768,32] slice(p0), slice={[0:768], [0:32]}
  b0 = bf16[256,3,32] reshape(s0)
  b1 = bf16[256,96] reshape(b0)
  p1 = s8[256,96] parameter(1)
  c1 = bf16[256,96] convert(p1)
  ROOT d = bf16[96,96] dot(b1, c1),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Fusion()));
  // The slice and the reshapes above it must stay outside the fusion.
  EXPECT_THAT(
      root->operands(),
      UnorderedElementsAre(
          GmockMatch(m::Parameter(1)),
          GmockMatch(m::Bitcast(m::Reshape(m::Slice(m::Parameter(0)))))));
}

TEST_F(GemmFusionTest, DoNotFuseSlicesOfNonMajorFragments) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = f32[2,2,256,256] parameter(0)
  s0 = f32[1,1,256,256] slice(p0),
    slice={[0:1], [0:1], [0:256], [0:256]}
  r0 = f32[256,256] reshape(s0)
  p1 = f16[2,2,256,256] parameter(1)
  sout1 = f16[1,1,256,256] slice(p1),
    slice={[0:1], [0:1], [0:256], [0:256]}
  r1 = f16[256,256] reshape(sout1)
  ROOT d = f32[256,256] dot(r0, r1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(false));
}

TEST_F(GemmFusionTest, DynamicSliceIsFused) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  dot_lhs = f32[2,18] parameter(0)
  dynamic_slice_input = f32[2,64,2] parameter(1)
  start_index0 = s32[] parameter(2)
  start_index1_2 = s32[] constant(0)
  dynamic_slice = f32[1,64,2] dynamic-slice(dynamic_slice_input, start_index0, start_index1_2, start_index1_2),
                  dynamic_slice_sizes={1,64,2}
  reshape = f32[64,2] reshape(dynamic_slice)
  ROOT dot = f16[18,64] dot(dot_lhs, reshape),
             lhs_contracting_dims={0}, rhs_contracting_dims={1}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // The scalar constant offset is fused into the computation.
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch((m::Fusion(m::Parameter(), m::Parameter(), m::Parameter()))));
}

TEST_F(GemmFusionTest, DynamicSliceOfLargeOperandIsFused) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  dot_lhs = bf16[1024,4096] parameter(0)
  weights = bf16[32,4096,4096] parameter(1)
  layer = s32[] parameter(2)
  c0 = s32[] constant(0)
  dynamic_slice = bf16[1,4096,4096] dynamic-slice(weights, layer, c0, c0),
                  dynamic_slice_sizes={1,4096,4096}
  reshape = bf16[4096,4096] reshape(dynamic_slice)
  ROOT dot = bf16[1024,4096] dot(dot_lhs, reshape),
             lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch((m::Fusion(m::Parameter(), m::Parameter(), m::Parameter()))));
}

TEST_F(GemmFusionTest, ConvertOfDynamicSliceOfParameterIsFused) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  dot_lhs = bf16[16,4096] parameter(0)
  weights = f32[32,4096,4096] parameter(1)
  layer = s32[] parameter(2)
  c0 = s32[] constant(0)
  dynamic_slice = f32[1,4096,4096] dynamic-slice(weights, layer, c0, c0),
                  dynamic_slice_sizes={1,4096,4096}
  reshape = f32[4096,4096] reshape(dynamic_slice)
  convert = bf16[4096,4096] convert(reshape)
  ROOT dot = bf16[16,4096] dot(dot_lhs, convert),
             lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // The GEMM reads the f32 weights itself instead of a converted copy.
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch((m::Fusion(m::Parameter(), m::Parameter(), m::Parameter()))));
}

TEST_F(GemmFusionTest, ConvertOfLoopCarriedDynamicSliceIsFused) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
body {
  p = (s32[], bf16[16,256], f32[4,256,256], bf16[16,256]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = bf16[16,256] get-tuple-element(p), index=1
  w = f32[4,256,256] get-tuple-element(p), index=2
  c0 = s32[] constant(0)
  ds = f32[1,256,256] dynamic-slice(w, i, c0, c0), dynamic_slice_sizes={1,256,256}
  r = f32[256,256] reshape(ds)
  wb = bf16[256,256] convert(r)
  d = bf16[16,256] dot(x, wb), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  c1 = s32[] constant(1)
  next = s32[] add(i, c1)
  ROOT t = (s32[], bf16[16,256], f32[4,256,256], bf16[16,256]) tuple(next, x, w, d)
}

cond {
  p = (s32[], bf16[16,256], f32[4,256,256], bf16[16,256]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  c4 = s32[] constant(4)
  ROOT lt = pred[] compare(i, c4), direction=LT
}

ENTRY e {
  c0 = s32[] constant(0)
  x = bf16[16,256] parameter(0)
  w = f32[4,256,256] parameter(1)
  y = bf16[16,256] parameter(2)
  init = (s32[], bf16[16,256], f32[4,256,256], bf16[16,256]) tuple(c0, x, w, y)
  ROOT loop = (s32[], bf16[16,256], f32[4,256,256], bf16[16,256]) while(init),
              condition=cond, body=body
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // The weights are also passed through the root tuple; that is not a second
  // reader, so the convert and the dynamic slice still go into the GEMM.
  const HloInstruction* dot_fusion =
      module->GetComputationWithName("body")->root_instruction()->operand(3);
  ASSERT_EQ(dot_fusion->opcode(), HloOpcode::kFusion);
  for (const HloInstruction* operand : dot_fusion->operands()) {
    EXPECT_EQ(operand->opcode(), HloOpcode::kGetTupleElement)
        << operand->ToString();
  }
}

TEST_F(GemmFusionTest, DynamicSlicesAreFusedEvenIfTheyShareIndices) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = f32[2,64,2] parameter(0)
  p1 = s32[] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  ds0 = f32[1,64,2] dynamic-slice(p0, p1, p2, p3), dynamic_slice_sizes={1,64,2}
  a = f32[64,2] reshape(ds0)
  ds1 = f32[1,64,2] dynamic-slice(p0, p3, p2, p1), dynamic_slice_sizes={1,64,2}
  b = f32[64,2] reshape(ds1)
  ROOT d = f16[64,64] dot(a, b),
           lhs_contracting_dims={1}, rhs_contracting_dims={1}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // Shared operands, including the scalar offsets, are not duplicated.
  // TODO(b/339814210): Don't count scalar parameters towards dot fusion
  // parameter limit.
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch((m::Fusion(m::Parameter(), m::Parameter(),
                                    m::Parameter(), m::Parameter()))));
}

TEST_F(GemmFusionTest, DynamicSliceOfNonMajorFragmentsIsFused) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  dot_lhs = f32[2,4]{1,0} parameter(0)
  dynamic_slice_input = f32[4,5,2]{2,1,0} parameter(1)
  c0 = s32[] constant(0)
  c2 = s32[] constant(2)
  dynamic_slice = f32[4,1,2]{2,1,0} dynamic-slice(dynamic_slice_input, c0, c2, c0),
                  dynamic_slice_sizes={4,1,2}
  reshape = f32[4,2]{1,0} reshape(dynamic_slice)
  ROOT dot = f32[4,4]{1,0} dot(dot_lhs, reshape),
             lhs_contracting_dims={0}, rhs_contracting_dims={1}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch((m::Fusion(m::Parameter(), m::Parameter()))));
}

TEST_F(GemmFusionTest, CanFuseDynamicSliceOfContractingDimIfItIsMajor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  dot_lhs = f32[2,4]{1,0} parameter(0)
  dynamic_slice_input = f32[5,5]{1,0} parameter(1)
  start_index0 = s32[] constant(2)
  start_index1 = s32[] constant(0)
  dynamic_slice = f32[2,5]{1,0} dynamic-slice(dynamic_slice_input, start_index0, start_index1),
                  dynamic_slice_sizes={2,5}
  ROOT d = f32[4,5]{1,0} dot(dot_lhs, dynamic_slice),
           lhs_contracting_dims={0}, rhs_contracting_dims={0}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // The scalar constant offsets are fused into the computation.
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch((m::Fusion(m::Parameter(), m::Parameter()))));
}

TEST_F(GemmFusionTest, MultipleUsesAreHandled) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  c = f32[] constant(1)
  b = f32[6,8] broadcast(c), dimensions={}
  p0 = f32[6,8] parameter(0)
  a1 = f32[6,8] add(p0, b)
  e = f32[6,8] exponential(a1)
  a2 = f32[6,8] add(e, b)
  d = f32[6,8] divide(b, a2)
  p2 = f16[8,6] parameter(1)
  cv = f32[8,6] convert(p2)
  ROOT r = f32[6,6] dot(d, cv),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, BinaryElementwiseOfBroadcastIsFused) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p2 = f32[3072] parameter(2)
  b = f32[8192,3072] broadcast(p2), dimensions={1}
  p0 = f16[8192,3072] parameter(0)
  p0c = f32[8192,3072] convert(p0)
  a = f32[8192,3072] add(p0c, b)
  p1 = f32[3072,768] parameter(1)
  ROOT r = f32[8192,768] dot(a, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, BinaryElementwiseOfUnsupportedBroadcastIsNotFused) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p2 = f32[768] parameter(2)
  b = f32[8192,768,4] broadcast(p2), dimensions={1}
  s = f32[8192,3072] bitcast(b)
  p0 = f16[8192,3072] parameter(0)
  p0c = f32[8192,3072] convert(p0)
  a = f32[8192,3072] add(p0c, s)
  p1 = f16[3072,768] parameter(1)
  p1c = f32[3072,768] convert(p1)
  ROOT r = f32[8192,768] dot(a, p1c),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Fusion()));
  EXPECT_THAT(
      root->operands(),
      UnorderedElementsAre(GmockMatch(m::Add()), GmockMatch(m::Parameter(1))));
}

TEST_F(GemmFusionTest, ConcatenationDivisibleBy64IsFused) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = bf16[8192,1]{1,0} parameter(0)
  p1 = bf16[2752,8192]{1,0} parameter(1)
  p2 = bf16[2752,8192]{1,0} parameter(2)
  concat = bf16[5504,8192]{1,0} concatenate(p1, p2), dimensions={0}
  bitcast = bf16[8192,5504]{0,1} bitcast(concat)
  ROOT r = f32[1,5504]{1,0} dot(p0, bitcast),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, PadIsFused) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = bf16[1000,1024]{1,0} parameter(0)
  c0 = bf16[] constant(0)
  pad = bf16[1024,1024]{1,0} pad(p0, c0), padding=0_24x0_0
  p1 = bf16[1024,512]{1,0} parameter(1)
  ROOT r = bf16[1024,512]{1,0} dot(pad, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, ReshapeToScalarIsHandled) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = s8[5,3] parameter(0)
  c = f16[5,3] convert(p0)
  p1 = f16[1] parameter(1)
  r = f16[] reshape(p1)
  b = f16[5,7] broadcast(r)
  ROOT d = f16[3,7] dot(c, b),
    lhs_contracting_dims={0}, rhs_contracting_dims={0}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(), ParamOrBitcastParam())));
}

TEST_F(GemmFusionTest, DoNotFuseTooManyParameters) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  tmp_0 = f32[] constant(1)
  tmp_1 = f32[3,49]{1,0} broadcast(tmp_0), dimensions={}
  tmp_2 = f32[3,49]{1,0} parameter(6)
  tmp_3 = f32[] constant(0)
  tmp_4 = f32[3,49]{1,0} broadcast(tmp_3), dimensions={}
  tmp_5 = pred[3,49]{1,0} compare(tmp_2, tmp_4), direction=GT
  tmp_6 = f32[3,49]{1,0} convert(tmp_5)
  tmp_7 = f32[3,49]{1,0} subtract(tmp_1, tmp_6)
  tmp_8 = s32[] parameter(13)
  tmp_9 = f32[] convert(tmp_8)
  tmp_10 = f32[] maximum(tmp_9, tmp_0)
  tmp_11 = f32[] divide(tmp_3, tmp_10)
  tmp_12 = f32[3,49]{1,0} broadcast(tmp_11), dimensions={}
  tmp_13 = pred[3,49]{1,0} parameter(7)
  tmp_14 = pred[3,49]{1,0} parameter(10)
  tmp_15 = pred[3,49]{1,0} and(tmp_13, tmp_14)
  tmp_16 = f32[3,49]{1,0} convert(tmp_15)
  tmp_17 = f32[3,49]{1,0} multiply(tmp_12, tmp_16)
  tmp_18 = f32[3,49]{1,0} negate(tmp_17)
  tmp_19 = f32[3,49]{1,0} multiply(tmp_7, tmp_18)
  tmp_20 = f32[3,49]{1,0} parameter(19)
  tmp_21 = f32[3,49]{1,0} subtract(tmp_1, tmp_20)
  tmp_22 = f32[3,49]{1,0} divide(tmp_19, tmp_21)
  tmp_23 = f32[3,49]{1,0} negate(tmp_22)
  tmp_24 = f32[3,49]{1,0} negate(tmp_6)
  tmp_25 = f32[3,49]{1,0} multiply(tmp_24, tmp_17)
  tmp_26 = f32[3,49]{1,0} divide(tmp_25, tmp_20)
  tmp_27 = f32[3,49]{1,0} add(tmp_23, tmp_26)
  tmp_28 = f32[3,49]{1,0} parameter(18)
  tmp_29 = f32[3,49]{1,0} multiply(tmp_27, tmp_28)
  tmp_30 = f32[3,49]{1,0} parameter(17)
  tmp_31 = f32[3,49]{1,0} multiply(tmp_29, tmp_30)
  tmp_32 = f32[3,49]{1,0} parameter(16)
  tmp_33 = f32[3,49]{1,0} multiply(tmp_31, tmp_32)
  tmp_34 = f32[3,49]{1,0} parameter(15)
  tmp_35 = f32[3,49]{1,0} add(tmp_33, tmp_34)
  tmp_36 = f32[3,49]{1,0} parameter(14)
  tmp_37 = f32[3,49]{1,0} add(tmp_35, tmp_36)
  tmp_38 = f32[1,1]{1,0} constant({ {0} })
  tmp_39 = f32[1,1]{1,0} broadcast(tmp_38), dimensions={0,1}
  tmp_40 = f32[] reshape(tmp_39)
  tmp_41 = f32[3,32]{1,0} broadcast(tmp_40), dimensions={}
  tmp_42 = u32[48]{0} parameter(11)
  tmp_43 = u32[48]{0} parameter(5)
  tmp_44 = u32[96]{0} concatenate(tmp_42, tmp_43), dimensions={0}
  tmp_45 = u32[3,32]{1,0} reshape(tmp_44)
  tmp_46 = u32[96]{0} reshape(tmp_45)
  tmp_47 = u32[] constant(1)
  tmp_48 = u32[3,32]{1,0} broadcast(tmp_47), dimensions={}
  tmp_49 = u32[96]{0} reshape(tmp_48)
  tmp_50 = u32[96]{0} shift-right-logical(tmp_46, tmp_49)
  tmp_51 = u32[3,32]{1,0} reshape(tmp_50)
  tmp_52 = u32[3,32]{1,0} or(tmp_51, tmp_48)
  tmp_53 = f32[3,32]{1,0} bitcast-convert(tmp_52)
  tmp_54 = f32[3,32]{1,0} broadcast(tmp_0), dimensions={}
  tmp_55 = f32[3,32]{1,0} subtract(tmp_53, tmp_54)
  tmp_56 = f32[1,1]{1,0} constant({ {1} })
  tmp_57 = f32[1,1]{1,0} broadcast(tmp_56), dimensions={0,1}
  tmp_58 = f32[] reshape(tmp_57)
  tmp_59 = f32[3,32]{1,0} broadcast(tmp_58), dimensions={}
  tmp_60 = f32[3,32]{1,0} multiply(tmp_55, tmp_59)
  tmp_61 = f32[3,32]{1,0} add(tmp_60, tmp_41)
  tmp_62 = f32[3,32]{1,0} maximum(tmp_41, tmp_61)
  tmp_63 = f32[3,32]{1,0} broadcast(tmp_3), dimensions={}
  tmp_64 = pred[3,32]{1,0} compare(tmp_62, tmp_63), direction=LT
  tmp_65 = f32[3,32]{1,0} convert(tmp_64)
  tmp_66 = f32[3,49]{1,0} parameter(9)
  tmp_67 = f32[49]{0} parameter(4)
  tmp_68 = f32[3,49]{1,0} broadcast(tmp_67), dimensions={1}
  tmp_69 = f32[3,49]{1,0} add(tmp_66, tmp_68)
  tmp_70 = f32[1,49]{1,0} parameter(12)
  tmp_71 = f32[1,49]{1,0} broadcast(tmp_0), dimensions={}
  tmp_72 = f32[1,49]{1,0} divide(tmp_70, tmp_71)
  tmp_73 = f32[1,49]{1,0} broadcast(tmp_72), dimensions={0,1}
  tmp_74 = f32[49]{0} reshape(tmp_73)
  tmp_75 = f32[3,49]{1,0} broadcast(tmp_74), dimensions={1}
  tmp_76 = f32[3,49]{1,0} subtract(tmp_69, tmp_75)
  tmp_77 = f32[1,49]{1,0} parameter(3)
  tmp_78 = f32[1,49]{1,0} parameter(8)
  tmp_79 = f32[1,49]{1,0} divide(tmp_78, tmp_71)
  tmp_80 = f32[1,49]{1,0} multiply(tmp_72, tmp_72)
  tmp_81 = f32[1,49]{1,0} subtract(tmp_79, tmp_80)
  tmp_82 = f32[1,49]{1,0} add(tmp_81, tmp_71)
  tmp_83 = f32[1,49]{1,0} rsqrt(tmp_82)
  tmp_84 = f32[1,49]{1,0} multiply(tmp_77, tmp_83)
  tmp_85 = f32[1,49]{1,0} broadcast(tmp_84), dimensions={0,1}
  tmp_86 = f32[49]{0} reshape(tmp_85)
  tmp_87 = f32[3,49]{1,0} broadcast(tmp_86), dimensions={1}
  tmp_88 = f32[3,49]{1,0} multiply(tmp_76, tmp_87)
  tmp_89 = f32[1,49]{1,0} parameter(2)
  tmp_90 = f32[1,49]{1,0} broadcast(tmp_89), dimensions={0,1}
  tmp_91 = f32[49]{0} reshape(tmp_90)
  tmp_92 = f32[3,49]{1,0} broadcast(tmp_91), dimensions={1}
  tmp_93 = f32[3,49]{1,0} add(tmp_88, tmp_92)
  tmp_94 = f32[49,32]{1,0} parameter(1)
  tmp_95 = f32[3,32]{1,0} dot(tmp_93, tmp_94), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  tmp_96 = f32[32]{0} parameter(0)
  tmp_97 = f32[3,32]{1,0} broadcast(tmp_96), dimensions={1}
  tmp_98 = f32[3,32]{1,0} add(tmp_95, tmp_97)
  tmp_99 = f32[3,32]{1,0} multiply(tmp_65, tmp_98)
  tmp_100 = f32[3,32]{1,0} divide(tmp_99, tmp_63)
  tmp_101 = f32[3,32]{1,0} maximum(tmp_100, tmp_63)
  ROOT tmp_102 = f32[49,32]{1,0} dot(tmp_37, tmp_101), lhs_contracting_dims={0}, rhs_contracting_dims={0}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kFusion);
  EXPECT_EQ(module->entry_computation()->root_instruction()->fusion_kind(),
            HloInstruction::FusionKind::kCustom);
  EXPECT_LE(module->entry_computation()->root_instruction()->operand_count(),
            GemmFusion::kMaxParameterPerDotOperand * 2);
}

TEST_F(GemmFusionTest, DoNotFuseTooManyParametersForConcat) {
  static_assert(GemmFusion::kMaxParameterPerDotOperand == 4,
                "We have to update this test.");
  // The concat shouldn't overgo the allowed parameter limit.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  a = f32[3,3]{1,0} parameter(0)
  b = f32[3,3]{1,0} parameter(1)
  c = f32[3,3]{1,0} parameter(2)
  d = f32[3,3]{1,0} parameter(3)
  e = f32[3,3]{1,0} parameter(4)
  f = f16[3,3]{1,0} parameter(5)
  concat = f32[15,3]{1,0} concatenate(a, b, c, d, e), dimensions={0}
  convert = f32[3,3]{1,0} convert(f)
  ROOT dot = f32[15,3]{1,0} dot(concat, convert), lhs_contracting_dims={1}, rhs_contracting_dims={1}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kFusion);
  EXPECT_EQ(module->entry_computation()->root_instruction()->fusion_kind(),
            HloInstruction::FusionKind::kCustom);
  EXPECT_LE(module->entry_computation()->root_instruction()->operand_count(),
            GemmFusion::kMaxParameterPerDotOperand + 1);
}

TEST_F(GemmFusionTest,
       InstructionsReachableFromMultipleOperandsAreHandledCorrectly) {
  static_assert(GemmFusion::kMaxParameterPerDotOperand == 4,
                "We have to update this test.");
  // There was a bug that some dead code was generated into some fusions in a
  // specific edge case. When some instructions were reachable both through the
  // LHS and the RHS operands, the BFS (Breadth-first search) through the LHS1
  // operand "marked" one operation as non-fusible because it would exceed the
  // limit on fusion parameters per operand. But the BFS through the RHS operand
  // went through that node and fused some more operands. So the resulting
  // fusion was not connected and caused errors. This test case checks that such
  // configurations generate a correct HLO now.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  a = f32[2,4]{1,0} parameter(0)
  b = f32[2,4]{1,0} parameter(1)
  c = f32[2,4]{1,0} parameter(2)
  d = f32[2,4]{1,0} parameter(3)
  e = f32[2,4]{1,0} parameter(4)
  add0 = f32[2,4]{1,0} add(a, b)
  add1 = f32[2,4]{1,0} add(add0, c)
  add2 = f32[2,4]{1,0} add(add1, d)
  add3 = f32[2,4]{1,0} add(add2, e)
  ROOT r = f32[2,2]{1,0} dot(add3, add0),
           lhs_contracting_dims={1}, rhs_contracting_dims={1}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // ~VerifiedHloModule() will verify the module.
}

TEST_F(GemmFusionTest, OperationsAddingMoreParametersGetMultipleTries) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
e {
  p0 = f32[2,2] parameter(0)
  c0 = f32[] constant(12345)
  b0 = f32[2,2] broadcast(c0), dimensions={}
  m0 = f32[2,2] multiply(p0, b0)
  c1 = f32[] constant(34567)
  b1 = f32[2,2] broadcast(c1), dimensions={}
  a0 = f32[2,2] add(m0, b1)
  b3 = f32[2,2,2] broadcast(a0), dimensions={0,1}
  p2 = f32[2,2,2] parameter(2)
  m2 = f32[2,2,2] multiply(p2, b3)
  p1 = f32[2]{0} parameter(1)
  c2 = f32[] constant(5678)
  b2 = f32[2] broadcast(c2), dimensions={}
  a1 = f32[2]{0} add(p1, b2)
  b4 = f32[2,2,2] broadcast(a1), dimensions={2}
  m1 = f32[2,2,2] multiply(m2, b4)
  b = f32[4,2] bitcast(m1)
  p3 = f16[2,2] parameter(3)
  p3c = f32[2,2] convert(p3)
  ROOT r = f32[4,2] dot(b, p3c),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch((m::Fusion(ParamOrBitcastParam(), ParamOrBitcastParam(),
                            ParamOrBitcastParam(), ParamOrBitcastParam()))));
}

TEST_F(GemmFusionTest, GemmFusionBailsOutPreAmpere) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = f32[2,53] parameter(0)
  p0e = f32[2,53] exponential(p0)
  p1 = s16[53,2] parameter(1)
  p1c = f32[53,2] convert(p1)
  ROOT dot = f32[2,2] dot(p0e, p1c),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  EXPECT_THAT(
      GemmFusion(TestGpuDeviceInfo::A100SXMDeviceInfo(se::CudaComputeCapability{
                     se::CudaComputeCapability::kVolta, 0}))
          .Run(module.get()),
      absl_testing::StatusIs(
          absl::StatusCode::kFailedPrecondition,
          ::testing::HasSubstr("Triton support is only enabled for Ampere GPUs "
                               "(compute capability 8.0) and up, but got")));
}

TEST_F(GemmFusionTest, GemmFusionSucceedsOnNonCudaGpu) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
ENTRY e {
  p0 = f32[2,53] parameter(0)
  p0e = f32[2,53] exponential(p0)
  p1 = s16[53,2] parameter(1)
  p1c = f32[53,2] convert(p1)
  ROOT dot = f32[2,2] dot(p0e, p1c),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  EXPECT_TRUE(GemmFusion(TestGpuDeviceInfo::AMDMI210DeviceInfo())
                  .Run(module.get())
                  .ok());
}

TEST_F(GemmFusionTest, ParameterUsedElementwiseTwiceIsFused) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule t

ENTRY e {
  p0 = f32[2,35] parameter(0)
  p0n = f32[2,35] negate(p0)
  p0e = f32[2,35] exponential(p0)
  a = f32[2,35] add(p0e, p0n)
  p1 = f16[35,2] parameter(1)
  p1c = f32[35,2] convert(p1)
  ROOT dot = f32[2,2] dot(a, p1c),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch((m::Fusion(m::Parameter(), m::Parameter()))));
}

TEST_F(GemmFusionTest, ParameterUsedNonElementwiseTwiceIsFusedOnBothPaths) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule t

ENTRY e {
  p0 = f32[4,4] parameter(0)
  p0t = f32[4,4] transpose(p0), dimensions={1,0}
  a = f32[4,4] add(p0, p0t)
  p1 = f16[4,5] parameter(1)
  p1c = f32[4,5] convert(p1)
  ROOT dot = f32[4,5] dot(a, p1c),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // `p0` is passed to the fusion only once even though it is read in two
  // different ways.
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch((m::Fusion(m::Parameter(), m::Parameter()))));
}

TEST_F(GemmFusionTest, NarrowingConversionIsAlwaysBetterToFuse) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
sum {
  x = f16[] parameter(0)
  y = f16[] parameter(1)
  ROOT add = f16[] add(x, y)
}

ENTRY e {
  p0 = s8[512,512] parameter(0)
  c0 = f16[512,512] convert(p0)
  p1 = f16[512,500] parameter(1)
  dot0 = f16[512,500] dot(c0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  zero = f16[] constant(0)
  red = f16[512] reduce(dot0, zero), dimensions={1}, to_apply=sum
  bcast = f16[512,512] broadcast(red), dimensions={0}
  n = f16[512,512] negate(c0)
  ROOT a = f16[512,512] add(bcast, n)
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // Check that even when a narrowing convert is used twice and both instances
  // cannot be fused, we still fuse even though it means duplicating the
  // convert.
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Add(m::Broadcast(m::Reduce(
                                    m::Fusion(m::Parameter(), m::Parameter()),
                                    m::Constant())),
                                m::Negate())));
}

TEST_F(GemmFusionTest, IndivisibleConcatenationIsNotFused) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
e {
  p0 = s8[124,1024] parameter(0)
  p1 = s8[124,1001] parameter(1)
  cat = s8[124,2025] concatenate(p0, p1), dimensions={1}
  cvt = f16[124,2025] convert(cat)
  p2 = f16[123,124] parameter(2)
  ROOT d = f16[2025,123] dot(cvt, p2),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Fusion()));
  EXPECT_THAT(root->operands(),
              UnorderedElementsAre(GmockMatch(m::Concatenate()),
                                   GmockMatch(m::Parameter())));
}

TEST_F(GemmFusionTest, ConcatenationOfContractingIsNotFused) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
e {
  p0 = s8[124,1024] parameter(0)
  p1 = s8[124,1024] parameter(1)
  cat = s8[124,2048] concatenate(p0, p1), dimensions={1}
  cvt = f16[124,2048] convert(cat)
  p2 = f16[123,2048] parameter(2)
  ROOT d = f16[124,123] dot(cvt, p2),
    lhs_contracting_dims={1}, rhs_contracting_dims={1}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(root, GmockMatch(m::Fusion()));
  EXPECT_THAT(root->operands(),
              UnorderedElementsAre(GmockMatch(m::Concatenate()),
                                   GmockMatch(m::Parameter())));
}

TEST_F(GemmFusionTest, ConcatenationOfBatchIsFused) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
e {
  p0 = s8[124,1024,50] parameter(0)
  p1 = s8[124,1024,50] parameter(1)
  cat = s8[124,2048,50] concatenate(p0, p1), dimensions={1}
  cvt = f16[124,2048,50] convert(cat)
  p2 = f16[123,2048,50] parameter(2)
  ROOT d = f16[2048,124,123] dot(cvt, p2),
    lhs_batch_dims={1}, rhs_batch_dims={1},
    lhs_contracting_dims={2}, rhs_contracting_dims={2}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch((m::Fusion(m::Parameter(), m::Parameter(), m::Parameter()))));
}

TEST_F(GemmFusionTest, DifferentConcatenationOfSameParametersIsFused) {
  // The same inputs are read differently by the two concatenations, but each of
  // them is passed to the fusion only once.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
e {
  p0 = s8[128,2] parameter(0)
  p1 = s8[128,2] parameter(1)
  cat0 = s8[256,2] concatenate(p0, p1), dimensions={0}
  cvt0 = f16[256,2] convert(cat0)
  cat1 = s8[256,2] concatenate(p1, p0), dimensions={0}
  n1 = s8[256,2] negate(cat1)
  cvt1 = f16[256,2] convert(n1)
  a = f16[256,2] add(cvt1, cvt0)
  p2 = f16[2,18] parameter(2)
  ROOT d = f16[18,256] dot(p2, a),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch((m::Fusion(m::Parameter(), m::Parameter(), m::Parameter()))));
}

TEST_F(GemmFusionTest, CopiesDotMetadataToFusionOp) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[2,18] parameter(0)
  p1 = s8[256,2] parameter(1)
  c = f16[256,2] convert(p1)
  ROOT d = f16[18,256] dot(p0, c),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}, metadata={op_name="foo"}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_EQ(
      module->entry_computation()->root_instruction()->metadata().op_name(),
      "foo");
}

TEST_F(GemmFusionTest, ElementwiseAddIsFusedInEpilogue) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY e {
  p0 = f16[2,18] parameter(0)
  p1 = f16[256,2] parameter(1)
  d = f16[18,256] dot(p0, p1),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}
  p2 = f16[] parameter(2)
  b = f16[18,256] broadcast(f16[] p2)
  ROOT a = f16[18,256] add(d, b)
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch((m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())
                      .WithFusionKind(HloInstruction::FusionKind::kCustom))));
}

TEST_F(GemmFusionTest, FusesBroadcastOfScalarEpilogues) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY e {
  p0 = f16[2,18] parameter(0)
  p1 = f16[256,2] parameter(1)
  d = f16[18,256] dot(p0, p1),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}
  p2 = f16[1] parameter(2)
  p3 = f16[1] parameter(3)
  m0 = f16[1] multiply(f16[1] p2, f16[1] p3)
  bc = f16[] bitcast(m0)
  b = f16[18,256] broadcast(f16[] bc)
  ROOT m = f16[18,256] multiply(d, b)
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch((m::Fusion(m::Parameter(), m::Parameter(),
                            ParamOrBitcastParam(), ParamOrBitcastParam()))));
}

TEST_F(GemmFusionTest, BroadcastsOfParametersAreFusedAsEpilogueInputs) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
e {
  p0 = f16[4,55] parameter(0)
  p1 = f16[123,55] parameter(1)
  d = f16[4,123] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={1}
  p2 = (f16[123,1], f16[456]) parameter(2)
  g = get-tuple-element(p2), index=0
  t = f16[123] bitcast(g)
  b = f16[4,123] broadcast(t), dimensions={1}
  m = f16[4,123] multiply(d, b)
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch((m::Fusion(m::Parameter(), m::Parameter(),
                                    m::AnyOf<HloInstruction>(
                                        m::GetTupleElement(),
                                        m::Bitcast(m::GetTupleElement()))))));
}

// A test fixture class for testing the threshold for small matrices.
class SmallDotGemmFusionTest : public GemmFusionTest {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = GemmFusionTest::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_gemm_rewrite_size_threshold(100);
    return debug_options;
  }
};

TEST_F(SmallDotGemmFusionTest, SkipSmallMatrixMultiplicationRewrite) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[2,10] parameter(0)
  p1 = s8[10,2] parameter(1)
  c = f16[10,2] convert(p1)
  ROOT d = f16[10,10] dot(p0, c),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(false));

  MatchHloModule(*module, R"(
; CHECK-LABEL: ENTRY %e ({{.*}}: f16[2,10], {{.*}}: s8[10,2]) -> f16[10,10] {
; CHECK-NEXT: [[P0:%[^ ]+]] = f16[2,10]{1,0} parameter(0)
; CHECK-NEXT: [[P1:%[^ ]+]] = s8[10,2]{1,0} parameter(1)
; CHECK-NEXT: [[C:%[^ ]+]] = f16[10,2]{1,0} convert([[P1]])
; CHECK:      ROOT {{.*}} = f16[10,10]{1,0} dot([[P0]], [[C]])
})");
}

TEST_F(SmallDotGemmFusionTest, LargeMatrixMultiplicationIsRewritten) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[2,18] parameter(0)
  p1 = s8[50,2] parameter(1)
  c = f16[50,2] convert(p1)
  ROOT d = f16[18,50] dot(p0, c),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}
})"));

  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));

  MatchHloModule(*module, R"(
; CHECK-LABEL: ENTRY %e ({{.*}}: f16[2,18], {{.*}}: s8[50,2]) -> f16[18,50] {
; CHECK-NEXT: [[P0:%[^ ]+]] = f16[2,18]{1,0} parameter(0)
; CHECK-NEXT: [[P1:%[^ ]+]] = s8[50,2]{1,0} parameter(1)
; CHECK:      ROOT {{.*}} = f16[18,50]{1,0}
; CHECK:        fusion([[P0]], [[P1]]),
; CHECK:        kind=kCustom
; CHECK:        __triton_gemm
})");
}

TEST_F(GemmFusionTest, Int4DotIsRewritten) {
  constexpr auto kInt4Dot = R"(
    ENTRY e {
      p0 = bf16[16,16] parameter(0)
      p1 = s4[16,16] parameter(1)
      p1c = bf16[16,16] convert(p1)
      ROOT dot = bf16[16,16] dot(p0, p1c),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kInt4Dot));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
}

TEST_F(GemmFusionTest, Int4ConcatPlusConvertIsRewritten) {
  const std::string kInt4Dot = R"(
    ENTRY main {
      lhs1 = s4[4,1024]{1,0} parameter(0)
      lhs2 = s4[4,1024]{1,0} parameter(1)
      rhs = bf16[1024,4]{1,0} parameter(2)
      lhs_concat = s4[8,1024]{1,0} concatenate(lhs1, lhs2), dimensions={0}
      lhs_converted = bf16[8,1024]{1,0} convert(lhs_concat)
      ROOT dot = bf16[8,4]{1,0} dot(lhs_converted, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kInt4Dot));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));

  // Check that the fusion is present and that the lhs is not converted.
  MatchHloModule(*module, R"(
CHECK: gemm_fusion_dot_computation
CHECK:  %[[LHS:.*]] = s4[8,1024]{1,0} parameter
CHECK: ENTRY
CHECK: %[[LHS_CONCAT:.*]] = s4[8,1024]{1,0} concatenate(%{{.+}}, %{{.+}}), dimensions={0}
CHECK: ROOT {{.*}} = bf16[8,4]{1,0} fusion(
CHECK-SAME: %[[LHS_CONCAT]]
})");
}

TEST_F(GemmFusionTest, Int4ConvertPlusNegateIsRewritten) {
  const std::string kInt4Dot = R"(
    ENTRY main {
      lhs = s4[8,1024]{1,0} parameter(0)
      rhs = f32[1024,4]{1,0} parameter(1)
      lhs_converted = f32[8,1024]{1,0} convert(lhs)
      lhs_negated = f32[8,1024]{1,0} negate(lhs_converted)
      ROOT dot = f32[8,4]{1,0} dot(lhs_negated, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kInt4Dot));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // Check that the fusion is present and that convert and negation is fused in
  // it.
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, Int4WithMinorBatchDimIsNotRewritten) {
  constexpr absl::string_view kInt4Dot = R"(
    ENTRY main {
      lhs = s4[8,1024,16]{2,1,0} parameter(0)
      lhs_converted = bf16[8,1024,16]{2,1,0} convert(lhs)
      rhs = bf16[16,1024,64]{2,1,0} parameter(1)
      ROOT dot = bf16[16,8,64]{2,1,0} dot(lhs_converted, rhs),
        lhs_batch_dims={2},
        lhs_contracting_dims={1},
        rhs_batch_dims={0},
        rhs_contracting_dims={1}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kInt4Dot));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(false));
}

TEST_F(GemmFusionTest, Int4WithMinorBatchDimAndOperandTransposeIsNotRewritten) {
  constexpr absl::string_view kInt4Dot = R"(
    ENTRY main {
      lhs = s4[1024,8,16]{2,1,0} parameter(0)
      lhs_tr = s4[8,1024,16]{2,1,0} transpose(lhs), dimensions={1,0,2}
      lhs_converted = bf16[8,1024,16]{2,1,0} convert(lhs_tr)
      rhs = bf16[16,1024,64]{2,1,0} parameter(1)
      ROOT dot = bf16[16,8,64]{2,1,0} dot(lhs_converted, rhs),
        lhs_batch_dims={2},
        lhs_contracting_dims={1},
        rhs_batch_dims={0},
        rhs_contracting_dims={1}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kInt4Dot));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(false));
}

TEST_F(GemmFusionTest,
       Int4ContractingInvariantOperandWithMinorBatchDimIsNotRewritten) {
  constexpr absl::string_view kInt4Dot = R"(
    ENTRY main {
      lhs = s4[2,4,64]{2,1,0} parameter(0)
      lhs_converted = bf16[2,4,64]{2,1,0} convert(lhs)
      scale = s4[2,4]{0,1} parameter(1)
      scale_converted = bf16[2,4]{0,1} convert(scale)
      scale_bcast = bf16[2,4,64]{2,1,0} broadcast(scale_converted),
        dimensions={0,1}
      lhs_scaled = bf16[2,4,64]{2,1,0} multiply(lhs_converted, scale_bcast)
      rhs = bf16[2,64,8]{2,1,0} parameter(2)
      ROOT dot = bf16[2,4,8]{2,1,0} dot(lhs_scaled, rhs),
        lhs_batch_dims={0},
        lhs_contracting_dims={2},
        rhs_batch_dims={0},
        rhs_contracting_dims={1}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kInt4Dot));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(false));
}

TEST_F(GemmFusionTest, Int4WithMinorContractingDimIsRewritten) {
  constexpr absl::string_view kInt4Dot = R"(
    ENTRY main {
      lhs = s4[16,8,1024]{2,1,0} parameter(0)
      lhs_converted = bf16[16,8,1024]{2,1,0} convert(lhs)
      rhs = bf16[16,1024,64]{2,1,0} parameter(1)
      ROOT dot = bf16[16,8,64]{2,1,0} dot(lhs_converted, rhs),
        lhs_batch_dims={0},
        lhs_contracting_dims={2},
        rhs_batch_dims={0},
        rhs_contracting_dims={1}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kInt4Dot));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
}

TEST_F(GemmFusionTest, Int4WithMinorNonContractingDimIsRewritten) {
  constexpr absl::string_view kInt4Dot = R"(
    ENTRY main {
      lhs = s4[16,1024,8]{2,1,0} parameter(0)
      lhs_converted = bf16[16,1024,8]{2,1,0} convert(lhs)
      rhs = bf16[16,1024,64]{2,1,0} parameter(1)
      ROOT dot = bf16[16,8,64]{2,1,0} dot(lhs_converted, rhs),
        lhs_batch_dims={0},
        lhs_contracting_dims={1},
        rhs_batch_dims={0},
        rhs_contracting_dims={1}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kInt4Dot));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
}

TEST_F(GemmFusionTest, Int4WithMinorReshapedBatchDimIsNotRewritten) {
  constexpr absl::string_view kInt4Dot = R"(
    ENTRY main {
      lhs = s4[1024,64,4,2]{3,2,1,0} parameter(0)
      lhs_bc = s4[1024,64,8]{2,1,0} bitcast(lhs)
      lhs_converted = bf16[1024,64,8]{2,1,0} convert(lhs_bc)
      rhs = bf16[8,64,16]{2,1,0} parameter(1)
      ROOT dot = bf16[8,1024,16]{2,1,0} dot(lhs_converted, rhs),
        lhs_batch_dims={2},
        lhs_contracting_dims={1},
        rhs_batch_dims={0},
        rhs_contracting_dims={1}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kInt4Dot));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(false));
}

TEST_F(GemmFusionTest,
       Int4WithMinorReshapedBatchAndNonContractingDimIsRewritten) {
  constexpr absl::string_view kInt4Dot = R"(
    ENTRY main {
      lhs = s4[8192,64]{0,1} parameter(0)
      lhs_converted = bf16[8192,64]{0,1} convert(lhs)
      lhs_reshaped = bf16[8,64,1024]{2,1,0} reshape(lhs_converted)
      rhs = bf16[8,64,16]{2,1,0} parameter(1)
      ROOT dot = bf16[8,1024,16]{2,1,0} dot(lhs_reshaped, rhs),
        lhs_batch_dims={0},
        lhs_contracting_dims={1},
        rhs_batch_dims={0},
        rhs_contracting_dims={1}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kInt4Dot));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
}

TEST_F(GemmFusionTest, Int4WithUntileableMinorNonContractingDimIsNotRewritten) {
  constexpr absl::string_view kInt4Dot = R"(
    ENTRY main {
      lhs = s4[128,64,192]{0,1,2} parameter(0)
      lhs_converted = bf16[128,64,192]{0,1,2} convert(lhs)
      lhs_transposed = bf16[128,192,64]{2,1,0} transpose(lhs_converted), dimensions={0,2,1}
      lhs_bitcast = bf16[24576,64]{1,0} bitcast(lhs_transposed)
      rhs = bf16[256,64]{1,0} parameter(1)
      ROOT dot = bf16[24576,256]{1,0} dot(lhs_bitcast, rhs),
        lhs_contracting_dims={1}, rhs_contracting_dims={1}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kInt4Dot));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(false));
}

TEST_F(GemmFusionTest, ScaledDotIsFused) {
  constexpr absl::string_view kHloText = R"(
    HloModule ScaledDotIsFused

    ENTRY entry {
     lhs = bf16[4,4] parameter(0)
     rhs = bf16[4,4] parameter(1)
     lhs_scale = bf16[1,1] parameter(2)
     rhs_scale = bf16[1,1] parameter(3)
     ROOT dot = bf16[4,4] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
         lhs_contracting_dims={1},
         rhs_contracting_dims={1},
         metadata={op_name="foo"}
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  ASSERT_OK_AND_ASSIGN(auto result, GemmFusion(device_info_).Run(module.get()));
  EXPECT_TRUE(result);

  constexpr absl::string_view kExpectedHloText = R"(
    CHECK: %[[FUSION_DOT:.*]] (
    CHECK:   %[[LHS:.*]] = bf16[4,4]{1,0} parameter(0)
    CHECK:   %[[RHS:.*]] = bf16[4,4]{1,0} parameter(1)
    CHECK:   %[[LHS_SCALE:.*]] = bf16[1,1]{1,0} parameter(2)
    CHECK:   %[[RHS_SCALE:.*]] = bf16[1,1]{1,0} parameter(3)
    CHECK:   ROOT %dot.1 = bf16[4,4]{1,0} scaled-dot(
    CHECK:       %[[LHS]], %[[RHS]], %[[LHS_SCALE]], %[[RHS_SCALE]]),
    CHECK:     lhs_contracting_dims={1},
    CHECK:     rhs_contracting_dims={1},
    CHECK:     metadata={op_name="foo"}
    CHECK: }
    CHECK: ENTRY
    CHECK:   ROOT %[[FUSION:.*]] = bf16[4,4]{1,0} fusion(
    CHECK:     kind=kCustom,
    CHECK:     calls=%[[FUSION_DOT]]
    CHECK:     {"kind":"__triton_gemm"}
  )";
  MatchHloModule(*module, kExpectedHloText);
}

// The autotuner picks the backend: with Triton disabled for scaled dots, the
// fusion still competes in CUDNN_FISSION and CUBLASLT_FISSION.
TEST_F(GemmFusionTest, ScaledDotIsFusedWhenScaledDotWithTritonDisabled) {
  constexpr absl::string_view kHloText = R"hlo(
    HloModule m

    ENTRY entry {
      lhs = f8e4m3fn[4,32] parameter(0)
      rhs = f8e4m3fn[4,32] parameter(1)
      lhs_scale = f8e8m0fnu[4,1] parameter(2)
      rhs_scale = f8e8m0fnu[4,1] parameter(3)
      ROOT dot = bf16[4,4] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
          lhs_contracting_dims={1}, rhs_contracting_dims={1}
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_scaled_dot_with_triton(false);
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
}

TEST_F(GemmFusionTest, ScaledDotScaleBroadcastsAreFusedOnRocm) {
  constexpr absl::string_view kHloText = R"(
    HloModule m

    ENTRY e {
      lhs = f8e4m3fn[3,128,128] parameter(0)
      rhs = f8e4m3fn[3,128,128] parameter(1)
      lhs_scale = f8e8m0fnu[3,128] parameter(2)
      lhs_scale_broadcast = f8e8m0fnu[3,128,4] broadcast(lhs_scale),
          dimensions={0,1}
      rhs_scale = f8e8m0fnu[3,128] parameter(3)
      rhs_scale_broadcast = f8e8m0fnu[3,128,4] broadcast(rhs_scale),
          dimensions={0,1}
      ROOT dot = bf16[3,128,128] scaled-dot(lhs, rhs, lhs_scale_broadcast,
          rhs_scale_broadcast),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={2}
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHloText));
  EXPECT_THAT(
      GemmFusion(TestGpuDeviceInfo::AMDMI350DeviceInfo()).Run(module.get()),
      IsOkAndHolds(true));
  MatchHloModule(*module, R"(
    CHECK: f8e8m0fnu[3,128,4]{2,1,0} broadcast(
    CHECK: f8e8m0fnu[3,128,4]{2,1,0} broadcast(
    CHECK: ROOT {{.*}} scaled-dot(
    CHECK: ENTRY
    CHECK-NOT: broadcast(
    CHECK: ROOT {{.*}} fusion(
  )");
}

TEST_F(GemmFusionTest, SkipNonFusibleComputations) {
  const char* hlo_text = R"(
HloModule module

reducer {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  lhs = f32[2,2] broadcast(p0), dimensions={}
  rhs = f32[2,2] broadcast(p1), dimensions={}
  dot = f32[2,2] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  slice = f32[1,1] slice(dot), slice={[0:1:1], [0:1:1]}
  ROOT reshape = f32[] reshape(slice)
}

ENTRY main {
  p0 = f32[10] parameter(0)
  zero = f32[] constant(0.0)
  ROOT reduce = f32[] reduce(p0, zero), dimensions={0}, to_apply=reducer
}
)";
  // Expect no change.
  RunAndFilecheckHloRewrite(hlo_text, GemmFusion(device_info_), std::nullopt);
}

TEST_F(GemmFusionTest, TransposeFusesInConcatGemm) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule module

ENTRY main {
  p_lhs = bf16[512,6144] parameter(0)
  p_q = s8[32,6144,256] parameter(1)
  p_kv = s8[2,8,6144,256] parameter(2)

  // Q path (offset 0)
  trans_q = s8[6144,32,256] transpose(p_q), dimensions={1,0,2}
  bitcast_q = s8[6144,8192] bitcast(trans_q)

  // KV path (offset 8192)
  trans_kv = s8[6144,2,8,256] transpose(p_kv), dimensions={2,0,1,3}
  bitcast_kv = s8[6144,4096] bitcast(trans_kv)

  cat = s8[6144,12288] concatenate(bitcast_q, bitcast_kv), dimensions={1}
  cvt = bf16[6144,12288] convert(cat)

  ROOT d = bf16[512,12288] dot(p_lhs, cvt),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)"));

  ASSERT_OK_AND_ASSIGN(bool changed,
                       GemmFusion(device_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, TransposeDoesNotFuseInConcatGemmIfUnaligned) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule module

ENTRY main {
  p_lhs = bf16[512,6144] parameter(0)
  p_q = s8[30,6144,273] parameter(1)
  p_kv = s8[2,8,6144,256] parameter(2)

  // Q path (offset 0)
  trans_q = s8[6144,30,273] transpose(p_q), dimensions={1,0,2}
  bitcast_q = s8[6144,8190] bitcast(trans_q)

  // KV path (offset 8190 - unaligned!)
  trans_kv = s8[6144,2,8,256] transpose(p_kv), dimensions={2,0,1,3}
  bitcast_kv = s8[6144,4096] bitcast(trans_kv)

  cat = s8[6144,12286] concatenate(bitcast_q, bitcast_kv), dimensions={1}
  cvt = bf16[6144,12286] convert(cat)

  ROOT d = bf16[512,12286] dot(p_lhs, cvt),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)"));

  ASSERT_OK_AND_ASSIGN(bool changed,
                       GemmFusion(device_info_).Run(module.get()));
  EXPECT_TRUE(changed);

  // Transpose and bitcast are not fused.
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(
                  m::Parameter(),
                  m::Concatenate(m::Bitcast(m::Transpose(m::Parameter())),
                                 m::Bitcast(m::Transpose(m::Parameter()))))));
}

TEST_F(GemmFusionTest, TransposeDoesNotFuseInConcatGemmIfNonMajorPhysicalDim) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule module

ENTRY main {
  p_lhs = bf16[512,3584] parameter(0)
  p_p1 = bf16[14336,3584] parameter(1)
  p_p2 = bf16[3584,64]{1,0} parameter(2)

  trans2 = bf16[64,3584]{1,0} transpose(p_p2), dimensions={1,0}
  cat = bf16[14400,3584]{1,0} concatenate(p_p1, trans2), dimensions={0}
  bitcast_cat = bf16[3584,14400]{0,1} bitcast(cat)

  ROOT d = bf16[14400,512]{0,1} dot(bitcast_cat, p_lhs),
    lhs_contracting_dims={0}, rhs_contracting_dims={1}
}
)"));

  ASSERT_OK_AND_ASSIGN(bool changed,
                       GemmFusion(device_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  EXPECT_THAT(fusion, GmockMatch(m::Fusion()));
  EXPECT_THAT(fusion->operands(),
              ::testing::UnorderedElementsAre(
                  GmockMatch(m::Parameter(0)), GmockMatch(m::Parameter(1)),
                  GmockMatch(m::Transpose(m::Parameter(2)))));
}

TEST_F(GemmFusionTest, InstructionWithCalledComputationsIsSkipped) {
  // Tests that reduce instruction (which has called computations) is not fused.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

add_fn (x: f32[], y: f32[]) -> f32[] {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

ENTRY e {
  p0 = f32[32,1] parameter(0)
  p1 = f32[32,1,32] parameter(1)
  p2 = f32[32,1] parameter(2)
  c0 = f32[] constant(0)
  profitable = f32[32,1] log(p2)
  reduced = f32[1,32] reduce(p1, c0), to_apply=add_fn, dimensions={0}
  ROOT d = f32[32,32] dot(profitable, reduced),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kFusion);
  EXPECT_THAT(root->operands(),
              ::testing::UnorderedElementsAre(GmockMatch(m::Parameter()),
                                              GmockMatch(m::Reduce())));
}

TEST_F(GemmFusionTest, UnprofitableOperand) {
  // Tests that a large elementwise operation with multiple users is not fused.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[32,32] parameter(0)
  p1 = f32[32,32] parameter(1)
  p2 = f32[32,32] parameter(2)
  p3 = f32[32,32] parameter(3)
  unprofitable = f32[32,32] add(p1, p2)
  other = f32[32,32] log(p1)
  profitable = f32[32,32] log(p3)
  ROOT d = f32[32,32] dot(profitable, unprofitable),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // Confirm unprofitable add was not fused.
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kFusion);
  EXPECT_THAT(root->operands(),
              ::testing::UnorderedElementsAre(GmockMatch(m::Parameter()),
                                              GmockMatch(m::Add())));
}

TEST_F(GemmFusionTest, UnprofitableOperandWithBroadcastException) {
  // Tests that a large elementwise operation is fused even if unprofitable
  // if it is a binary elementwise with a broadcast of a parameter/constant.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[32,32] parameter(0)
  p1 = f32[32] parameter(1)
  p2 = f32[32,32] parameter(2)
  b1 = f32[32,32] broadcast(p1), dimensions={0}
  add1 = f32[32,32] add(b1, p2)
  other = f32[32] log(p1)
  ROOT d = f32[32,32] dot(p0, add1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, PowerOperandWithSingleUserIsFused) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[8192,3072] parameter(0)
  p2 = f32[3072] parameter(2)
  b = f32[8192,3072] broadcast(p2), dimensions={1}
  pow = f32[8192,3072] power(p0, b)
  p1 = f32[3072,768] parameter(1)
  ROOT r = f32[8192,768] dot(pow, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, FusionShouldNotDuplicatePowerOp) {
  // Elementwise operations with broadcast operands are usually fused, however
  // with multiple users it can result in executing the op twice.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[124,1024] parameter(0)
  constant1 = f16[] constant(2)
  broadcast1 = f16[124,1024] broadcast(constant1)
  pow = f16[124,1024] power(p0, broadcast1)

  p1 = s8[1024,124] parameter(1)
  c = f16[1024,124] convert(p1)
  dot1 = f16[124,124] dot(pow, c),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}

  ROOT d = (f16[124,1024],f16[124,124]) tuple(pow, dot1)
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  MatchHloModule(*module, R"(
; CHECK: power(
; CHECK-NOT: power(
)");
}

TEST_F(GemmFusionTest, UnprofitableConvertOutput) {
  // Tests that a convert that increases size (bf16->f32) is not fused
  // because it is unprofitable as an epilogue.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = bf16[32,32] parameter(0)
  p1 = bf16[32,32] parameter(1)
  p2 = bf16[32,32] parameter(2)

  profitable = bf16[32,32] log(p0)
  d = bf16[32,32] dot(profitable, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  c = f32[32,32] convert(d)
  ROOT l = f32[32,32] log(c)
})"));

  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  // Check the convert was not fused.
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Log(
                  m::Convert(m::Fusion(m::Parameter(), m::Parameter())))));
}

// Regression test for a crash/verifier failure when hoisting type-changing
// bitcasts.
TEST_F(GemmFusionTest, TypeChangingBitcastIsNotHoisted) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[1024,1024] parameter(0)
  p1 = u32[1024,1024] parameter(1)
  c1 = u32[] constant(1)
  broadcast = u32[1024,1024] broadcast(c1), dimensions={}
  or1 = u32[1024,1024] or(p1, broadcast)
  b1 = f32[1024,1024] bitcast(or1)
  ROOT d = f32[1024,1024] dot(p0, b1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  EXPECT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
}

TEST_F(GemmFusionTest, DisallowTransposeSplittingLhsContracting) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = bf16[16,4096,256]{2,1,0} parameter(0)
  t0 = bf16[4096,16,256]{2,1,0} transpose(p0), dimensions={1,0,2}
  b0 = bf16[4096,4096]{1,0} bitcast(t0)
  p1 = s8[4096,512]{1,0} parameter(1)
  cvt_rhs = bf16[4096,512]{1,0} convert(p1)
  ROOT dot = bf16[4096,512]{1,0} dot(b0, cvt_rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  EXPECT_THAT(fusion, GmockMatch(m::Fusion()));
  EXPECT_THAT(fusion->operands(),
              ::testing::UnorderedElementsAre(
                  GmockMatch(m::Parameter()),
                  GmockMatch(TransposeOrBitcastTranspose())));
}

TEST_F(GemmFusionTest, AllowTransposeSplittingLhsNoncontracting) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p1 = bf16[16,4096,256]{2,1,0} parameter(1)
  t1 = bf16[4096,16,256]{2,1,0} transpose(p1), dimensions={1,0,2}
  b1 = bf16[4096,4096]{1,0} bitcast(t1)
  p2 = bf16[2,4,4096,256]{3,2,1,0} parameter(2)
  t2 = bf16[4096,2,4,256]{3,2,1,0} transpose(p2), dimensions={2,0,1,3}
  b2 = bf16[4096,2048]{1,0} bitcast(t2)
  c = bf16[4096,6144]{1,0} concatenate(b1, b2), dimensions={1}
  p0 = bf16[512,4096]{1,0} parameter(0)
  ROOT dot = bf16[6144,512]{0,1} dot(c, p0), lhs_contracting_dims={0}, rhs_contracting_dims={1}
}
)"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, DisallowTransposeSplittingUncoalescedRhsNoncontracting) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = s8[512,4096]{1,0} parameter(0)
  cvt_lhs = bf16[512,4096]{1,0} convert(p0)
  p1 = bf16[16,4096,3]{2,1,0} parameter(1)
  t1 = bf16[4096,16,3]{2,1,0} transpose(p1), dimensions={1,0,2}
  b1 = bf16[4096,48]{1,0} bitcast(t1)
  ROOT dot = bf16[512,48]{1,0} dot(cvt_lhs, b1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  auto* fusion = module->entry_computation()->root_instruction();
  EXPECT_THAT(fusion, GmockMatch(m::Fusion()));
  EXPECT_THAT(fusion->operands(),
              ::testing::UnorderedElementsAre(
                  GmockMatch(m::Parameter()),
                  GmockMatch(TransposeOrBitcastTranspose())));
}

TEST_F(GemmFusionTest, DisallowTransposeSwappingRhsNoncontracting) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule module

ENTRY main {
  p_lhs = s8[8,2,4]{2,1,0} parameter(0)
  cvt_lhs = bf16[8,2,4]{2,1,0} convert(p_lhs)
  p_rhs = bf16[1,2,8,8,2]{4,3,2,1,0} parameter(1)

  trans = bf16[1,2,2,8,8]{4,3,2,1,0} transpose(p_rhs), dimensions={0,1,4,3,2}
  bitcast = bf16[2,16,8]{2,1,0} bitcast(trans)

  ROOT dot.1403 = bf16[2,4,16]{2,1,0} dot(cvt_lhs, bitcast),
    lhs_batch_dims={1}, lhs_contracting_dims={0},
    rhs_batch_dims={0}, rhs_contracting_dims={2}
}
)"));

  ASSERT_OK_AND_ASSIGN(bool changed,
                       GemmFusion(device_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  auto* fusion = module->entry_computation()->root_instruction();
  EXPECT_THAT(fusion, GmockMatch(m::Fusion()));
  EXPECT_THAT(fusion->operands(),
              ::testing::UnorderedElementsAre(
                  GmockMatch(m::Parameter()),
                  GmockMatch(TransposeOrBitcastTranspose())));
}

TEST_F(GemmFusionTest, AllowTransposeSwappingBatch) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule module

ENTRY main {
  p_lhs = s8[8,128,64]{2,1,0} parameter(0)
  cvt_lhs = bf16[8,128,64]{2,1,0} convert(p_lhs)
  p_rhs = bf16[2,4,1,16,128]{4,3,2,1,0} parameter(1)

  trans = bf16[4,2,1,16,128]{4,3,2,1,0} transpose(p_rhs), dimensions={1,0,2,3,4}
  bitcast = bf16[8,16,128]{2,1,0} bitcast(trans)

  ROOT dot = bf16[8,64,16]{2,1,0} dot(cvt_lhs, bitcast),
    lhs_batch_dims={0}, lhs_contracting_dims={1},
    rhs_batch_dims={0}, rhs_contracting_dims={2}
}
)"));

  ASSERT_OK_AND_ASSIGN(bool changed,
                       GemmFusion(device_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  auto* fusion = module->entry_computation()->root_instruction();
  EXPECT_THAT(fusion, GmockMatch(m::Fusion(m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, DisallowTransposeInterleavingBatch) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule module

ENTRY main {
  p_lhs = s8[16,64,1024]{2,1,0} parameter(0)
  cvt_lhs = bf16[16,64,1024]{2,1,0} convert(p_lhs)
  p_rhs = bf16[4,16,4,64,32]{4,3,2,1,0} parameter(1)

  trans = bf16[4,4,16,64,32]{4,3,2,1,0} transpose(p_rhs), dimensions={0,2,1,3,4}
  bitcast = bf16[16,1024,32]{2,1,0} bitcast(trans)

  ROOT dot = bf16[16,64,32]{2,1,0} dot(cvt_lhs, bitcast),
    lhs_batch_dims={0}, lhs_contracting_dims={2},
    rhs_batch_dims={0}, rhs_contracting_dims={1}
}
)"));

  ASSERT_OK_AND_ASSIGN(bool changed,
                       GemmFusion(device_info_).Run(module.get()));
  EXPECT_TRUE(changed);
  auto* fusion = module->entry_computation()->root_instruction();
  EXPECT_THAT(fusion, GmockMatch(m::Fusion()));
  EXPECT_THAT(fusion->operands(),
              ::testing::UnorderedElementsAre(
                  GmockMatch(m::Parameter()),
                  GmockMatch(TransposeOrBitcastTranspose())));
}

TEST_F(GemmFusionTest, DisallowEpilogueTransposeSplittingRhsNcDims) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[8,64,32]{2,1,0} parameter(0)
  c0 = f32[8,64,32]{2,1,0} convert(p0)
  p1 = f32[8,64,16]{2,1,0} parameter(1)
  dot = f32[8,32,16]{2,1,0} dot(c0, p1),
    lhs_batch_dims={0}, lhs_contracting_dims={1},
    rhs_batch_dims={0}, rhs_contracting_dims={1}
  bitcast = f32[8,32,2,8]{3,2,1,0} bitcast(dot)
  // Transpose splits RHS non-contracting dimension N (dims 2,3) by interleaving
  // batch dimension B (dim 0) between them as [N0, B, N1, M].
  ROOT transpose = f32[2,8,8,32]{3,2,1,0} transpose(bitcast),
    dimensions={2,0,3,1}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(TransposeOrTransposeBitcast(m::Fusion())));
}

TEST_F(GemmFusionTest, AllowEpilogueTransposeSplittingBatchDims) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[8,64,32]{2,1,0} parameter(0)
  c0 = f32[8,64,32]{2,1,0} convert(p0)
  p1 = f32[8,64,16]{2,1,0} parameter(1)
  dot = f32[8,32,16]{2,1,0} dot(c0, p1),
    lhs_batch_dims={0}, lhs_contracting_dims={1},
    rhs_batch_dims={0}, rhs_contracting_dims={1}
  bitcast = f32[2,4,32,16]{3,2,1,0} bitcast(dot)
  // Transpose splits batch dimension B (dims 0,1) by interleaving LHS
  // non-contracting dimension M (dim 2) between them as [B0, M, B1, N].
  // Because batch dimensions are tiled to 1 and N stays minor-most, fusing
  // this transpose is profitable.
  ROOT transpose = f32[2,32,4,16]{3,2,1,0} transpose(bitcast),
    dimensions={0,2,1,3}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(1), m::Parameter(0))));
}

TEST_F(GemmFusionTest, DisallowEpilogueTransposeSplittingLhsNcDims) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[32,64]{1,0} parameter(0)
  c0 = f32[32,64]{1,0} convert(p0)
  p1 = f32[16,64]{1,0} parameter(1)
  dot = f32[32,16]{1,0} dot(c0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={1}
  bitcast = f32[4,8,16]{2,1,0} bitcast(dot)
  // Transpose splits LHS non-contracting dimension M (dims 0,1) by interleaving
  // RHS non-contracting dimension N (dim 2) between them as [M0, N, M1].
  ROOT transpose = f32[4,16,8]{2,1,0} transpose(bitcast), dimensions={0,2,1}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(TransposeOrTransposeBitcast(m::Fusion())));
}

TEST_F(GemmFusionTest, AllowEpilogueTransposeWithSwapsWithinDimensionGroup) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[32,64]{1,0} parameter(0)
  p1 = f32[64,64]{1,0} parameter(1)
  dot = f32[32,64]{1,0} dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={1}
  bitcast = f32[1,1,32,16,4]{4,3,2,1,0} bitcast(dot)
  // Transposing {0,1,4,3,2} swaps non-contracting groups (M, N) -> (N, M)
  // while keeping each group internally contiguous, which is permitted.
  ROOT transpose = f32[1,1,4,16,32]{4,3,2,1,0} transpose(bitcast),
    dimensions={0,1,4,3,2}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion()));
}

TEST_F(GemmFusionTest, DoNotFuseNonContractingTransposeIfProducerCanAbsorbIt) {
  // The transpose only reorders the sub-dimensions of the LHS non-contracting
  // dimension, and its producer (a normalization) is not fused into the GEMM.
  // The transpose saves no memory traffic in the GEMM fusion, so it is left for
  // its producer, while the bias + ReLU epilogue is still fused.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[16,8,3,64]{3,2,1,0} parameter(0)
  p1 = f16[16,8,3]{2,1,0} parameter(1)
  rsqrt = f16[16,8,3]{2,1,0} rsqrt(p1)
  scale = f16[16,8,3,64]{3,2,1,0} broadcast(rsqrt), dimensions={0,1,2}
  normalized = f16[16,8,3,64]{3,2,1,0} multiply(p0, scale)
  transpose = f16[3,16,8,64]{3,2,1,0} transpose(normalized),
    dimensions={2,0,1,3}
  bitcast = f16[384,64]{1,0} bitcast(transpose)
  p2 = f16[64,64]{1,0} parameter(2)
  dot = f16[384,64]{1,0} dot(bitcast, p2),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  p3 = f16[64]{0} parameter(3)
  bias = f16[384,64]{1,0} broadcast(p3), dimensions={1}
  add = f16[384,64]{1,0} add(dot, bias)
  zero = f16[] constant(0)
  zeros = f16[384,64]{1,0} broadcast(zero), dimensions={}
  ROOT relu = f16[384,64]{1,0} maximum(add, zeros)
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_THAT(fusion, GmockMatch(m::Fusion()));
  EXPECT_THAT(fusion->fused_expression_root(), GmockMatch(m::Maximum()));
  EXPECT_THAT(fusion->operands(),
              Contains(GmockMatch(m::AnyOf<HloInstruction>(
                  m::Transpose(m::Multiply()),
                  m::Bitcast(m::Transpose(m::Multiply()))))));
}

TEST_F(GemmFusionTest, FuseNonContractingTransposeIfProducerIsFused) {
  // The producer (a multiply by a broadcast parameter) is fused into the GEMM,
  // so the transpose is fused as well.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[16,8,3,64]{3,2,1,0} parameter(0)
  p1 = f16[16,8,3]{2,1,0} parameter(1)
  scale = f16[16,8,3,64]{3,2,1,0} broadcast(p1), dimensions={0,1,2}
  scaled = f16[16,8,3,64]{3,2,1,0} multiply(p0, scale)
  transpose = f16[3,16,8,64]{3,2,1,0} transpose(scaled), dimensions={2,0,1,3}
  bitcast = f16[384,64]{1,0} bitcast(transpose)
  p2 = f16[64,64]{1,0} parameter(2)
  ROOT dot = f16[384,64]{1,0} dot(bitcast, p2),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_THAT(fusion, GmockMatch(m::Fusion()));
  EXPECT_THAT(fusion->operands(), Each(GmockMatch(ParamOrBitcastParam())));
}

TEST_F(GemmFusionTest, FuseTransposeKeepingNonContractingDimensionContiguous) {
  // The transpose only swaps the batch and non-contracting dimensions.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[128,8,64]{2,1,0} parameter(0)
  p1 = f16[128,8]{1,0} parameter(1)
  rsqrt = f16[128,8]{1,0} rsqrt(p1)
  scale = f16[128,8,64]{2,1,0} broadcast(rsqrt), dimensions={0,1}
  normalized = f16[128,8,64]{2,1,0} multiply(p0, scale)
  transpose = f16[8,128,64]{2,1,0} transpose(normalized), dimensions={1,0,2}
  p2 = f16[8,64,32]{2,1,0} parameter(2)
  ROOT dot = f16[8,128,32]{2,1,0} dot(transpose, p2),
    lhs_batch_dims={0}, lhs_contracting_dims={2},
    rhs_batch_dims={0}, rhs_contracting_dims={1}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_THAT(fusion, GmockMatch(m::Fusion()));
  EXPECT_THAT(fusion->operands(),
              UnorderedElementsAre(GmockMatch(m::Multiply()),
                                   GmockMatch(m::Parameter())));
}

TEST_F(GemmFusionTest, FuseNonContractingTransposeMovingMinorDimension) {
  // The contracting dimension is interleaved between the two parts of the
  // non-contracting dimension, but the transpose also moves the minor
  // dimension, so it would not be free to fuse into the producer.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[3,64,128]{2,1,0} parameter(0)
  p1 = f16[3,64]{1,0} parameter(1)
  rsqrt = f16[3,64]{1,0} rsqrt(p1)
  scale = f16[3,64,128]{2,1,0} broadcast(rsqrt), dimensions={0,1}
  normalized = f16[3,64,128]{2,1,0} multiply(p0, scale)
  transpose = f16[3,128,64]{2,1,0} transpose(normalized), dimensions={0,2,1}
  bitcast = f16[384,64]{1,0} bitcast(transpose)
  p2 = f16[64,64]{1,0} parameter(2)
  ROOT dot = f16[384,64]{1,0} dot(bitcast, p2),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_THAT(fusion, GmockMatch(m::Fusion()));
  EXPECT_THAT(fusion->operands(),
              UnorderedElementsAre(GmockMatch(m::Multiply()),
                                   GmockMatch(m::Parameter())));
}

TEST_F(GemmFusionTest, DoNotFuseEpilogueTransposeIfUserCanAbsorbIt) {
  // The transpose only reorders the sub-dimensions of the LHS non-contracting
  // dimension, so it is left for its user (a residual add) to absorb, even
  // though the user could be fused into the GEMM otherwise. The bias is still
  // fused.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[3072,64]{1,0} parameter(0)
  p1 = f16[64,32]{1,0} parameter(1)
  dot = f16[3072,32]{1,0} dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  p2 = f16[32]{0} parameter(2)
  bias = f16[3072,32]{1,0} broadcast(p2), dimensions={1}
  add = f16[3072,32]{1,0} add(dot, bias)
  bitcast = f16[3,16,64,32]{3,2,1,0} bitcast(add)
  transpose = f16[16,64,3,32]{3,2,1,0} transpose(bitcast),
    dimensions={1,2,0,3}
  p3 = f16[16,64,3,32]{3,2,1,0} parameter(3)
  ROOT sum = f16[16,64,3,32]{3,2,1,0} add(p3, transpose)
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* fusion = nullptr;
  ASSERT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Add(m::Parameter(), TransposeOrTransposeBitcast(
                                                    m::Fusion(&fusion)))));
  EXPECT_THAT(fusion->fused_expression_root(), GmockMatch(m::Add()));
}

TEST_F(GemmFusionTest, FuseEpilogueTransposeIfRoot) {
  // There is no user kernel that could absorb the transpose.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[3072,64]{1,0} parameter(0)
  p1 = f16[64,32]{1,0} parameter(1)
  dot = f16[3072,32]{1,0} dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  bitcast = f16[3,16,64,32]{3,2,1,0} bitcast(dot)
  ROOT transpose = f16[16,64,3,32]{3,2,1,0} transpose(bitcast),
    dimensions={1,2,0,3}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_THAT(fusion, GmockMatch(m::Fusion()));
  EXPECT_THAT(fusion->fused_expression_root(), GmockMatch(m::Transpose()));
}

TEST_F(GemmFusionTest, ConcatResetTrackerCrash) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[20]{0} parameter(0)
  t0 = f32[20]{0} transpose(p0), dimensions={0}
  b0 = f32[10, 20]{1,0} broadcast(t0), dimensions={1}
  p1 = f32[20, 30]{1,0} parameter(1)
  ROOT dot = f32[10, 30]{1,0} dot(b0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}
)"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, FuseTransposeAboveBroadcast) {
  // Subchannel dequantization pattern: the scales are transposed and then
  // broadcast along part of the contracting dimension.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  w = s8[2,64,2048]{2,1,0} parameter(0)
  w_f32 = f32[2,64,2048]{2,1,0} convert(w)
  w_split = f32[2,64,8,256]{3,2,1,0} bitcast(w_f32)
  s = f32[2,8,64]{2,1,0} parameter(1)
  s_t = f32[2,64,8]{2,1,0} transpose(s), dimensions={0,2,1}
  s_b = f32[2,64,8,256]{3,2,1,0} broadcast(s_t), dimensions={0,1,2}
  w_scaled = f32[2,64,8,256]{3,2,1,0} multiply(w_split, s_b)
  lhs = f32[2,64,2048]{2,1,0} bitcast(w_scaled)
  rhs = f32[2,2048,64]{2,1,0} parameter(2)
  ROOT dot = f32[2,64,64]{2,1,0} dot(lhs, rhs),
    lhs_batch_dims={0}, lhs_contracting_dims={2},
    rhs_batch_dims={0}, rhs_contracting_dims={1}
})"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_subchannel_dequantisation_fusion(true);
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest,
       DoNotFuseTransposeAboveBroadcastSplittingContractingDimension) {
  // The broadcast operand's contracting dimensions (4 and 2) are separated by
  // a non-contracting dimension in the input of the transpose.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  w = s8[2,64,2048]{2,1,0} parameter(0)
  w_f32 = f32[2,64,2048]{2,1,0} convert(w)
  w_split = f32[2,64,4,2,256]{4,3,2,1,0} bitcast(w_f32)
  s = f32[2,2,64,4]{3,2,1,0} parameter(1)
  s_t = f32[2,64,4,2]{3,2,1,0} transpose(s), dimensions={0,2,3,1}
  s_b = f32[2,64,4,2,256]{4,3,2,1,0} broadcast(s_t), dimensions={0,1,2,3}
  w_scaled = f32[2,64,4,2,256]{4,3,2,1,0} multiply(w_split, s_b)
  lhs = f32[2,64,2048]{2,1,0} bitcast(w_scaled)
  rhs = f32[2,2048,64]{2,1,0} parameter(2)
  ROOT dot = f32[2,64,64]{2,1,0} dot(lhs, rhs),
    lhs_batch_dims={0}, lhs_contracting_dims={2},
    rhs_batch_dims={0}, rhs_contracting_dims={1}
})"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_subchannel_dequantisation_fusion(true);
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_THAT(fusion, GmockMatch(m::Fusion()));
  EXPECT_THAT(fusion->operands(),
              Contains(GmockMatch(TransposeOrBitcastTranspose())));
}

TEST_F(GemmFusionTest, FuseTransposeAboveBroadcastWithSwappedBatchDimensions) {
  // The batch dimensions are swapped between the broadcast and the dot, which
  // is fine since batch dimensions are allowed to be swapped.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  s = f32[64,2,3]{2,1,0} parameter(0)
  s_t = f32[2,3,64]{2,1,0} transpose(s), dimensions={1,2,0}
  s_b = f32[2,3,64,128]{3,2,1,0} broadcast(s_t), dimensions={0,1,2}
  s_bt = f32[3,2,64,128]{3,2,1,0} transpose(s_b), dimensions={1,0,2,3}
  w = f32[3,2,64,128]{3,2,1,0} parameter(1)
  lhs = f32[3,2,64,128]{3,2,1,0} multiply(w, s_bt)
  rhs = f32[3,2,128,32]{3,2,1,0} parameter(2)
  ROOT dot = f32[3,2,64,32]{3,2,1,0} dot(lhs, rhs),
    lhs_batch_dims={0,1}, lhs_contracting_dims={3},
    rhs_batch_dims={0,1}, rhs_contracting_dims={2}
})"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_subchannel_dequantisation_fusion(true);
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest,
       DoNotFuseTransposeAboveBroadcastWithSwappedRhsNonContractingDimensions) {
  // The RHS non-contracting dimensions are swapped between the broadcast and
  // the dot (allowed because the minor dimension is coalesced). Relative to
  // the dot, `s_t` keeps the non-contracting dimensions swapped and makes the
  // batch dimension minor, so `s_t` must not be fused.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  lhs = f32[2,64,128]{2,1,0} parameter(0)
  s = f32[32,4,2]{2,1,0} parameter(1)
  s_t = f32[2,32,4]{2,1,0} transpose(s), dimensions={2,0,1}
  s_b = f32[2,128,32,4]{3,2,1,0} broadcast(s_t), dimensions={0,2,3}
  w = f32[2,128,32,4]{3,2,1,0} parameter(2)
  w_scaled = f32[2,128,32,4]{3,2,1,0} multiply(w, s_b)
  rhs = f32[2,128,4,32]{3,2,1,0} transpose(w_scaled), dimensions={0,1,3,2}
  ROOT dot = f32[2,64,4,32]{3,2,1,0} dot(lhs, rhs),
    lhs_batch_dims={0}, lhs_contracting_dims={2},
    rhs_batch_dims={0}, rhs_contracting_dims={1}
})"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_subchannel_dequantisation_fusion(true);
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  ASSERT_THAT(fusion, GmockMatch(m::Fusion()));
  EXPECT_THAT(fusion->operands(),
              Contains(GmockMatch(TransposeOrBitcastTranspose())));
}

TEST_F(GemmFusionTest,
       FuseTransposeAboveBroadcastCancellingRhsNonContractingSwap) {
  // `rhs` swaps the RHS non-contracting dimensions below the broadcast, and
  // `s_t` swaps them back above the broadcast, so in `s` the RHS
  // non-contracting dimensions are contiguous and in dot order.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  lhs = f32[2,64,128]{2,1,0} parameter(0)
  s = f32[2,4,32]{2,1,0} parameter(1)
  s_t = f32[2,32,4]{2,1,0} transpose(s), dimensions={0,2,1}
  s_b = f32[2,128,32,4]{3,2,1,0} broadcast(s_t), dimensions={0,2,3}
  w = f32[2,128,32,4]{3,2,1,0} parameter(2)
  w_scaled = f32[2,128,32,4]{3,2,1,0} multiply(w, s_b)
  rhs = f32[2,128,4,32]{3,2,1,0} transpose(w_scaled), dimensions={0,1,3,2}
  ROOT dot = f32[2,64,4,32]{3,2,1,0} dot(lhs, rhs),
    lhs_batch_dims={0}, lhs_contracting_dims={2},
    rhs_batch_dims={0}, rhs_contracting_dims={1}
})"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_subchannel_dequantisation_fusion(true);
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, HoistBitcastOverTypeConvertingBitcast) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[8,8]{1,0} parameter(0)
  p1 = u32[64]{0} parameter(1)
  p2 = u32[64]{0} parameter(2)
  or0 = u32[64]{0} or(p1, p2)
  b0 = f32[64]{0} bitcast(or0)
  b1 = f32[8,8]{1,0} bitcast(b0)
  ROOT d = f32[8,8]{1,0} dot(p0, b1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())));
  // Confirm that the chained bitcasts (b1: f32[8,8] <- b0: f32[64] <- or0:
  // u32[64]) are collapsed into a single type-converting bitcast (%bitcast =
  // f32[8,8] bitcast(or0)) inside the fused computation, without crashing on
  // shape element type mismatches.
  MatchHloModule(*module, R"(
; CHECK: %{{.*}}gemm_fusion_d_computation
; CHECK-DAG: %[[P1:.*]] = u32[64]{0} parameter(1)
; CHECK-DAG: %[[P2:.*]] = u32[64]{0} parameter(2)
; CHECK: %[[OR:.*]] = u32[64]{0} or(%[[P1]], %[[P2]])
; CHECK: %[[BC:.*]] = f32[8,8]{1,0} bitcast(%[[OR]])
; CHECK: ROOT %{{.*}} = f32[8,8]{1,0} dot(%{{.*}}, %[[BC]])
)");
}

TEST_F(GemmFusionTest, DoNotFuseConcatOnContractingDimension) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[128,8] parameter(0)
  p1 = f32[128,8] parameter(1)
  concat = f32[128,16] concatenate(p0, p1), dimensions={1}
  p2 = f32[16,64] parameter(2)
  ROOT d = f32[128,64] dot(concat, p2),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));

  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Concatenate(), m::Parameter())));
}

TEST_F(GemmFusionTest, FuseConcatOnNonContractingDimension) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[64,16] parameter(0)
  p1 = f32[64,16] parameter(1)
  concat = f32[128,16] concatenate(p0, p1), dimensions={0}
  p2 = f32[16,64] parameter(2)
  ROOT d = f32[128,64] dot(concat, p2),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));

  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(), m::Parameter(), m::Parameter())));
}

TEST_F(GemmFusionTest, DoNotFuseIndivisibleConcat) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[65,16] parameter(0)
  p1 = f32[64,16] parameter(1)
  concat = f32[129,16] concatenate(p0, p1), dimensions={0}
  p2 = f32[16,64] parameter(2)
  ROOT d = f32[129,64] dot(concat, p2),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
})"));

  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Concatenate(), m::Parameter())));
}

// The LHS non-contracting dimension of size 24 is formed by a transposed
// [3, 8] pair of dimensions, where the dimension of size 3 is the major one.
// Fusing the transpose results in a fusion that is tileable in theory, but not
// with any of the power-of-2 tile sizes that we use (b/559517319).
TEST_F(GemmFusionTest, DoNotFuseIfNoDefaultTilingSatisfiesConstraints) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[8,8,64,3]{3,2,1,0} parameter(0)
  transpose = f32[8,3,8,64]{3,2,1,0} transpose(p0), dimensions={0,3,1,2}
  bitcast = f32[24,512]{1,0} bitcast(transpose)
  reshape.0 = f32[24,8,64]{2,1,0} reshape(bitcast)
  p1 = f32[512,512]{1,0} parameter(1)
  reshape.1 = f32[8,64,512]{2,1,0} reshape(p1)
  ROOT dot = f32[8,24,512]{2,1,0} dot(reshape.0, reshape.1),
    lhs_batch_dims={1}, lhs_contracting_dims={2},
    rhs_batch_dims={0}, rhs_contracting_dims={1}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Bitcast(m::Bitcast(m::Transpose(m::Parameter()))),
                           m::Bitcast(m::Parameter()))));
}

TEST_F(GemmFusionTest, DoNotFuseConcatenateUser) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[8,150,150] parameter(0)
  p1 = f32[150,8,32] parameter(1)
  dot = f32[8,150,32] dot(p0, p1),
    lhs_batch_dims={0}, lhs_contracting_dims={1},
    rhs_batch_dims={1}, rhs_contracting_dims={0}
  b0 = f32[1,8,150,32] bitcast(dot)
  t = f32[1,150,8,32] transpose(b0), dimensions={0,2,1,3}
  b1 = f32[1,150,256] bitcast(t)
  p2 = f32[1,150,128] parameter(2)
  c = f32[1,150,384] concatenate(p2, b1), dimensions={2}
  ROOT r = f32[150,384] bitcast(c)
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::Concatenate(
                  m::Parameter(),
                  m::Bitcast(m::Fusion(m::Parameter(), m::Parameter()))))));
}

TEST_F(GemmFusionTest, DoNotFuseCollective) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = bf16[8,64,128] parameter(0)
  a2a = bf16[8,64,128] all-to-all(p0),
    replica_groups={{0,1,2,3,4,5,6,7}}, dimensions={0}
  p1 = bf16[8,128,256] parameter(1)
  ROOT dot = bf16[8,64,256] dot(a2a, p1),
    lhs_batch_dims={0}, lhs_contracting_dims={2},
    rhs_batch_dims={0}, rhs_contracting_dims={1}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::AllToAll(m::Parameter()), m::Parameter())));
}

TEST_F(GemmFusionTest, DoNotFuseNonDefaultLayoutSplitContractingTranspose) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[5,8]{1,0} parameter(0)
  p1 = s8[3,2,4]{2,0,1} parameter(1)  // physical: s8[2,3,4]
  t = s8[2,3,4]{2,0,1} transpose(p1), dimensions={1,0,2}  // physical: s8[3,2,4]
  b = s8[3,8]{1,0} bitcast(t)
  c = f16[3,8]{1,0} convert(b)
  ROOT d = f16[5,3]{1,0} dot(p0, c),
    lhs_contracting_dims={1}, rhs_contracting_dims={1}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(0),
                                   m::Bitcast(m::Transpose(m::Parameter(1))))));
}

TEST_F(GemmFusionTest, DoNotFuseNonDefaultLayoutSplitOutputTranspose) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[8,16]{1,0} parameter(0)
  p1 = f16[16,3]{1,0} parameter(1)
  d = f16[8,3]{1,0} dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  b = f16[2,4,3]{2,1,0} bitcast(d)
  ROOT t = f16[4,2,3]{0,2,1} transpose(b), dimensions={1,0,2}  // physical: f16[2,3,4]
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Transpose(
                  m::Bitcast(m::Fusion(m::Parameter(0), m::Parameter(1))))));
}

TEST_F(GemmFusionTest, FuseNonDefaultLayoutContiguousContractingTranspose) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[5,8]{1,0} parameter(0)
  p1 = s8[2,3,4]{1,2,0} parameter(1)  // physical: s8[2,4,3]
  t = s8[3,2,4]{2,1,0} transpose(p1), dimensions={1,0,2}
  b = s8[3,8]{1,0} bitcast(t)
  c = f16[3,8]{1,0} convert(b)
  ROOT d = f16[5,3]{1,0} dot(p0, c),
    lhs_contracting_dims={1}, rhs_contracting_dims={1}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(0), m::Parameter(1))));
}

TEST_F(GemmFusionTest, FuseNonDefaultLayoutContiguousOutputTranspose) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[8,16]{1,0} parameter(0)
  p1 = f16[16,3]{1,0} parameter(1)
  d = f16[8,3]{1,0} dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  b = f16[2,4,3]{2,1,0} bitcast(d)
  ROOT t = f16[2,3,4]{2,0,1} transpose(b), dimensions={0,2,1}  // physical: f16[3,2,4]
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(0), m::Parameter(1))));
}

TEST_F(GemmFusionTest, DoNotFuseTransposeThroughLayoutChangingElementwise) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[5,8]{1,0} parameter(0)
  p1 = s8[3,2,4]{2,0,1} parameter(1)  // physical: s8[2,3,4]
  t = s8[2,3,4]{2,1,0} transpose(p1), dimensions={1,0,2}
  c = f16[2,3,4]{2,0,1} convert(t)  // physical: f16[3,2,4]
  b = f16[3,8]{1,0} bitcast(c)
  ROOT d = f16[5,3]{1,0} dot(p0, b),
    lhs_contracting_dims={1}, rhs_contracting_dims={1}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(0), m::Transpose(m::Parameter(1)))));
}

TEST_F(GemmFusionTest, DoNotFuseOutputTransposeAfterLayoutChangingElementwise) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f16[8,16]{1,0} parameter(0)
  p1 = f16[16,3]{1,0} parameter(1)
  d = f16[8,3]{1,0} dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  b = f16[2,4,3]{2,1,0} bitcast(d)
  c = f32[2,4,3]{2,0,1} convert(b)  // physical: f32[4,2,3]
  ROOT t = f32[4,2,3]{0,2,1} transpose(c), dimensions={1,0,2}  // physical: f32[2,3,4]
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Transpose(m::Fusion(m::Parameter(0), m::Parameter(1)))));
}

TEST_F(GemmFusionTest, FuseNonAdjacentBatchDimInputTranspose) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[16,120,32,4,32]{4,3,2,1,0} parameter(0)
  t0 = f32[16,120,4,32,32]{4,3,2,1,0} transpose(p0), dimensions={0,1,3,2,4}
  b0 = f32[16,120,32,4,32]{4,2,3,1,0} bitcast(t0)
  p1 = f32[16,120,128,4,32]{4,3,2,1,0} parameter(1)
  t1 = f32[16,120,4,128,32]{4,3,2,1,0} transpose(p1), dimensions={0,1,3,2,4}
  b1 = f32[16,120,128,4,32]{4,2,3,1,0} bitcast(t1)
  ROOT d = f32[16,120,4,32,128]{4,3,2,1,0} dot(b0, b1),
    lhs_batch_dims={0,1,3}, lhs_contracting_dims={4},
    rhs_batch_dims={0,1,3}, rhs_contracting_dims={4}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Bitcast(m::Parameter(0)),
                                   m::Bitcast(m::Parameter(1)))));
}

TEST_F(GemmFusionTest, DoNotFuseNonAdjacentMinorMostBatchDimInputTranspose) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[16,32,32,4]{3,2,1,0} parameter(0)
  t0 = f32[16,4,32,32]{3,2,1,0} transpose(p0), dimensions={0,3,1,2}
  p1 = f32[16,4,128,32]{3,2,1,0} parameter(1)
  ROOT d = f32[16,4,32,128]{3,2,1,0} dot(t0, p1),
    lhs_batch_dims={0,1}, lhs_contracting_dims={3},
    rhs_batch_dims={0,1}, rhs_contracting_dims={3}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Transpose(m::Parameter(0)), m::Parameter(1))));
}

TEST_F(GemmFusionTest, FuseNonAdjacentBatchDimOutputTranspose) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[16,120,4,32,128]{4,3,2,1,0} parameter(0)
  p1 = f32[16,120,4,128,32]{4,3,2,1,0} parameter(1)
  d = f32[16,120,4,32,32]{4,3,2,1,0} dot(p0, p1),
    lhs_batch_dims={0,1,2}, lhs_contracting_dims={4},
    rhs_batch_dims={0,1,2}, rhs_contracting_dims={3}
  ROOT t = f32[16,120,32,4,32]{4,3,2,1,0} transpose(d), dimensions={0,1,3,2,4}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Fusion(m::Parameter(0), m::Parameter(1))));
}

TEST_F(GemmFusionTest, DoNotFuseNonAdjacentMinorMostBatchDimOutputTranspose) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[16,4,32,128]{3,2,1,0} parameter(0)
  p1 = f32[16,4,128,32]{3,2,1,0} parameter(1)
  d = f32[16,4,32,32]{3,2,1,0} dot(p0, p1),
    lhs_batch_dims={0,1}, lhs_contracting_dims={3},
    rhs_batch_dims={0,1}, rhs_contracting_dims={2}
  ROOT t = f32[16,32,32,4]{3,2,1,0} transpose(d), dimensions={0,2,3,1}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Transpose(m::Fusion(m::Parameter(0), m::Parameter(1)))));
}

TEST_F(GemmFusionTest, FuseMergedNonAdjacentBatchDimInputTranspose) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY e {
  p0 = f32[1920,32,4,32]{3,2,1,0} parameter(0)
  r0 = f32[16,120,32,4,32]{4,3,2,1,0} bitcast(p0)
  t0 = f32[16,120,4,32,32]{4,3,2,1,0} transpose(r0), dimensions={0,1,3,2,4}
  b0 = f32[16,120,32,4,32]{4,2,3,1,0} bitcast(t0)
  p1 = f32[16,120,4,128,32]{4,3,2,1,0} parameter(1)
  ROOT d = f32[16,120,4,32,128]{4,3,2,1,0} dot(b0, p1),
    lhs_batch_dims={0,1,3}, lhs_contracting_dims={4},
    rhs_batch_dims={0,1,2}, rhs_contracting_dims={4}
})"));
  ASSERT_THAT(GemmFusion(device_info_).Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      GmockMatch(m::Fusion(m::Parameter(1), m::Bitcast(m::Parameter(0)))));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
