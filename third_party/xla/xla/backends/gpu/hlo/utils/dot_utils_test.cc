/* Copyright 2022 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/utils/dot_utils.h"

#include <memory>

#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/layout_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::gpu {
namespace {

using GetMatrixSizeRewriteThresholdTest = HloHardwareIndependentTestBase;

TEST_F(GetMatrixSizeRewriteThresholdTest, MatMulTooSmallForRewrite) {
  const char* hlo_text = R"(
HloModule DotFuncModule

ENTRY DotFunc {
  x = f32[100,30,3] parameter(0)
  y = f32[100,3,3] parameter(1)
  ROOT dot = f32[100,30,3] dot(x, y), lhs_contracting_dims={2}, rhs_contracting_dims={1}, lhs_batch_dims={0}, rhs_batch_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsMatrixMultiplicationTooSmallForRewriting(*dot, 100),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(GetMatrixSizeRewriteThresholdTest, MatMulSupportedByClassicalEmitters) {
  const char* hlo_text = R"(
HloModule DotFuncModule

ENTRY DotFunc {
  x = f32[100,30,3] parameter(0)
  y = f32[100,3,3] parameter(1)
  ROOT dot = f32[100,30,3] dot(x, y), lhs_contracting_dims={2}, rhs_contracting_dims={1}, lhs_batch_dims={0}, rhs_batch_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_TRUE(IsDotSupportedByClassicalEmitters(*dot));
}

TEST_F(GetMatrixSizeRewriteThresholdTest,
       MatMulUnsupportedByClassicalEmitters) {
  const char* hlo_text = R"(
HloModule DotFuncModule

ENTRY DotFunc {
  x = s8[100,30,3] parameter(0)
  y = s8[100,3,3] parameter(1)
  ROOT dot = s32[100,30,3] dot(x, y), lhs_contracting_dims={2}, rhs_contracting_dims={1}, lhs_batch_dims={0}, rhs_batch_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_FALSE(IsDotSupportedByClassicalEmitters(*dot));
}

TEST_F(GetMatrixSizeRewriteThresholdTest, MatMulLeftLargeEnoughForRewrite) {
  const char* hlo_text = R"(
HloModule DotFuncModule

ENTRY DotFunc {
  x = f32[50,2] parameter(0)
  y = f32[2,2] parameter(1)
  ROOT dot = f32[50,2] dot(x, y), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsMatrixMultiplicationTooSmallForRewriting(*dot, 100),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(GetMatrixSizeRewriteThresholdTest, MatMulRightLargeEnoughForRewrite) {
  const char* hlo_text = R"(
HloModule DotFuncModule

ENTRY DotFunc {
  x = f32[2,2] parameter(0)
  y = f32[2,50] parameter(1)
  ROOT dot = f32[2,50] dot(x, y), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsMatrixMultiplicationTooSmallForRewriting(*dot, 100),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(GetMatrixSizeRewriteThresholdTest, MatMulTogetherLargeEnoughForRewrite) {
  const char* hlo_text = R"(
HloModule DotFuncModule

ENTRY DotFunc {
  x = f32[4,16] parameter(0)
  y = f32[16,4] parameter(1)
  ROOT dot = f32[4,4] dot(x, y), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  auto dot = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsMatrixMultiplicationTooSmallForRewriting(*dot, 100),
              absl_testing::IsOkAndHolds(false));
}

class DotRequiresMinorContractingDimsTest
    : public HloHardwareIndependentTestBase {
 protected:
  bool Requires(absl::string_view lhs, absl::string_view rhs,
                absl::string_view out, const se::CudaComputeCapability& cc) {
    absl::StatusOr<std::unique_ptr<HloModule>> module =
        ParseAndReturnVerifiedModule(absl::Substitute(R"(
      ENTRY e {
        x = $0[2,3] parameter(0)
        y = $1[3,4] parameter(1)
        ROOT dot = $2[2,4] dot(x, y), lhs_contracting_dims={1},
          rhs_contracting_dims={0}
      })",
                                                      lhs, rhs, out));
    CHECK_OK(module);
    return DotRequiresMinorContractingDims(
        *(*module)->entry_computation()->root_instruction(),
        se::GpuComputeCapability(cc));
  }
};

TEST_F(DotRequiresMinorContractingDimsTest, S8ToS32) {
  EXPECT_TRUE(Requires("s8", "s8", "s32", se::CudaComputeCapability::Hopper()));
  EXPECT_FALSE(
      Requires("s8", "s8", "f32", se::CudaComputeCapability::Hopper()));
}

TEST_F(DotRequiresMinorContractingDimsTest, Fp8BeforeBlackwell) {
  EXPECT_TRUE(Requires("f8e4m3fn", "f8e4m3fn", "f32",
                       se::CudaComputeCapability::Hopper()));
  EXPECT_FALSE(Requires("f8e4m3fn", "f8e4m3fn", "f32",
                        se::CudaComputeCapability::Blackwell()));
}

TEST_F(DotRequiresMinorContractingDimsTest, Float) {
  EXPECT_FALSE(
      Requires("f32", "f32", "f32", se::CudaComputeCapability::Hopper()));
}

TEST(AreContractingDimsMinorTest, Works) {
  EXPECT_TRUE(AreContractingDimsMinor(LayoutUtil::MakeLayout({2, 1, 0}), {2}));
  EXPECT_FALSE(AreContractingDimsMinor(LayoutUtil::MakeLayout({2, 1, 0}), {1}));
  EXPECT_TRUE(
      AreContractingDimsMinor(LayoutUtil::MakeLayout({1, 2, 0}), {2, 1}));
  EXPECT_FALSE(
      AreContractingDimsMinor(LayoutUtil::MakeLayout({1, 0, 2}), {2, 1}));
}

}  // namespace
}  // namespace xla::gpu
