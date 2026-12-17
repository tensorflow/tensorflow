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

#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/tsl/platform/statusor.h"

namespace xla::gpu {
namespace {

class CublasSupportUtilsTest : public HloHardwareIndependentTestBase {};

TEST_F(CublasSupportUtilsTest, OrdinaryMatmul) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,20,30,40] parameter(0)
    p1 = f32[10,20,50,40] parameter(1)
    ROOT t = f32[10,20,30,50] dot(p0, p1),
        lhs_batch_dims={0,1}, lhs_contracting_dims={3},
        rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, true),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(CublasSupportUtilsTest, SingletonNoncontractingDim) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,20,1,40] parameter(0)
    p1 = f32[10,20,50,40] parameter(1)
    ROOT t = f32[10,20,1,50] dot(p0, p1),
        lhs_batch_dims={0,1}, lhs_contracting_dims={3},
        rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, true),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasSupportUtilsTest, BothOperandsHaveSingletonNoncontractingDims) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,20,1,40] parameter(0)
    p1 = f32[10,20,1,40] parameter(1)
    ROOT t = f32[10,20,1,1] dot(p0, p1),
        lhs_batch_dims={0,1}, lhs_contracting_dims={3},
        rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, true),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasSupportUtilsTest, OneSideDoesntHaveNoncontractingDims) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,20,40] parameter(0)
    p1 = f32[10,20,2,40] parameter(1)
    ROOT t = f32[10,20,2] dot(p0, p1),
        lhs_batch_dims={0,1}, lhs_contracting_dims={2},
        rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, true),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasSupportUtilsTest,
       OneSideMissesNoncontractingDimsOtherIsSingleton) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,20,40] parameter(0)
    p1 = f32[10,20,1,40] parameter(1)
    ROOT t = f32[10,20,1] dot(p0, p1),
        lhs_batch_dims={0,1}, lhs_contracting_dims={2},
        rhs_batch_dims={0,1}, rhs_contracting_dims={3}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, true),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasSupportUtilsTest, NoNonContractingDims) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,20,40] parameter(0)
    p1 = f32[10,20,40] parameter(1)
    ROOT t = f32[10,20] dot(p0, p1),
        lhs_batch_dims={0,1}, lhs_contracting_dims={2},
        rhs_batch_dims={0,1}, rhs_contracting_dims={2}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, true),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(false));
}

TEST_F(CublasSupportUtilsTest, LogicallyMinorBatchDimIsSupported) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[30,40,10]{1,0,2} parameter(0)
    p1 = f32[10,40,50] parameter(1)
    ROOT t = f32[10,30,50] dot(p0, p1),
        lhs_batch_dims={2}, lhs_contracting_dims={1},
        rhs_batch_dims={0}, rhs_contracting_dims={1}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(CublasSupportUtilsTest, PhysicallyMinorBatchDimIsNotSupported) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f32[10,30,40]{0,2,1} parameter(0)
    p1 = f32[10,40,50] parameter(1)
    ROOT t = f32[10,30,50] dot(p0, p1),
        lhs_batch_dims={0}, lhs_contracting_dims={2},
        rhs_batch_dims={0}, rhs_contracting_dims={1}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false, /*is_normalized=*/false),
              absl_testing::IsOkAndHolds(true));
}

TEST_F(CublasSupportUtilsTest,
       UnnormalizedMultipleContractingAndNonContractingDims) {
  const char* hlo_string = R"(
  HloModule t

  ENTRY entry {
    p0 = f16[10,20,8,64] parameter(0)
    p1 = f16[50,8,64] parameter(1)
    ROOT t = f32[10,20,50] dot(p0, p1),
        lhs_contracting_dims={2,3}, rhs_contracting_dims={1,2}
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  auto* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false, /*is_normalized=*/true),
              absl_testing::IsOkAndHolds(false));
  EXPECT_THAT(IsCublasSupportedMatMul(*root, false, /*is_normalized=*/false),
              absl_testing::IsOkAndHolds(true));
}

}  // namespace
}  // namespace xla::gpu
