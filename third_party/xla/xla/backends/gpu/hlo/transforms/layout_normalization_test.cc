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

#include "xla/backends/gpu/hlo/transforms/layout_normalization.h"

#include <functional>
#include <memory>
#include <optional>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/expanders/scatter_simplifier.h"
#include "xla/hlo/transforms/hlo_verifier.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

class LayoutNormalizationTest : public HloHardwareIndependentTestBase {
 public:
  void CheckLayoutNormalization(
      absl::string_view hlo, std::optional<absl::string_view> expected,
      std::function<void(HloModule*)> after_pass_checks = nullptr) {
    RunAndFilecheckHloRewrite(hlo, LayoutNormalization{}, expected,
                              after_pass_checks);
  }
};

TEST_F(LayoutNormalizationTest, TestDefault) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  p = f32[5,4]{0,1} parameter(0)
  ROOT o = f32[5,4]{0,1} abs(p)
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK:  [[p_0:%[^ ]+]] = f32[5,4]{0,1} parameter(0)
// CHECK:  [[bitcast_1:%[^ ]+]] = f32[4,5]{1,0} bitcast([[p_0]])
// CHECK:  [[abs_2:%[^ ]+]] = f32[4,5]{1,0} abs([[bitcast_1]])
// CHECK:  ROOT [[bitcast_2_3:%[^ ]+]] = f32[5,4]{0,1} bitcast([[abs_2]])
)");
}

TEST_F(LayoutNormalizationTest,
       TestInstructionsWithNormalizedLayoutAreSkipped) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  p = f32[5,4]{1,0} parameter(0)
  ROOT o = f32[5,4]{1,0} abs(p)
}
)";
  CheckLayoutNormalization(hlo, /*expected=*/std::nullopt);
}

TEST_F(LayoutNormalizationTest, TestUnary) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  p = f32[5,4]{0,1} parameter(0)
  a = f32[5,4]{0,1} abs(p)
  ROOT b = f32[5,4]{0,1} sqrt(a)
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK:  [[p_0:%[^ ]+]] = f32[5,4]{0,1} parameter(0)
// CHECK:  [[bitcast_1:%[^ ]+]] = f32[4,5]{1,0} bitcast([[p_0]])
// CHECK:  [[abs_2:%[^ ]+]] = f32[4,5]{1,0} abs([[bitcast_1]])
// CHECK:  [[sqrt_3:%[^ ]+]] = f32[4,5]{1,0} sqrt([[abs_2]])
// CHECK:  ROOT [[bitcast_3_4:%[^ ]+]] = f32[5,4]{0,1} bitcast([[sqrt_3]])
)");
}

TEST_F(LayoutNormalizationTest, TestUnaryDegenerateDimensions) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  p = f32[5,1,4,1]{0,1,2,3} parameter(0)
  ROOT o = f32[5,1,4,1]{0,1,2,3} abs(p)
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK:  [[p_0:%[^ ]+]] = f32[5,1,4,1]{0,1,2,3} parameter(0)
// CHECK:  [[bitcast_1:%[^ ]+]] = f32[1,4,1,5]{3,2,1,0} bitcast([[p_0]])
// CHECK:  [[abs_2:%[^ ]+]] = f32[1,4,1,5]{3,2,1,0} abs([[bitcast_1]])
// CHECK:  ROOT [[bitcast_2_3:%[^ ]+]] = f32[5,1,4,1]{0,1,2,3} bitcast([[abs_2]])
)");
}

TEST_F(LayoutNormalizationTest, TestBinary) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[5,4]{0,1} parameter(0)
  b = f32[5,4]{0,1} parameter(1)
  c = add(a, b)
  ROOT out = sqrt(c)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK:  [[a_0:%[^ ]+]] = f32[5,4]{0,1} parameter(0)
// CHECK:  [[bitcast_1:%[^ ]+]] = f32[4,5]{1,0} bitcast([[a_0]])
// CHECK:  [[b_2:%[^ ]+]] = f32[5,4]{0,1} parameter(1)
// CHECK:  [[bitcast_2_3:%[^ ]+]] = f32[4,5]{1,0} bitcast([[b_2]])
// CHECK:  [[add_4:%[^ ]+]] = f32[4,5]{1,0} add([[bitcast_1]], [[bitcast_2_3]])
// CHECK:  [[sqrt_5:%[^ ]+]] = f32[4,5]{1,0} sqrt([[add_4]])
// CHECK:  ROOT [[bitcast_5_6:%[^ ]+]] = f32[5,4]{0,1} bitcast([[sqrt_5]])
)");
}

TEST_F(LayoutNormalizationTest, Reshape) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[5,4]{0,1} parameter(0)
  ROOT b = f32[5,2,2]{0,2,1} reshape(a)
})";

  CheckLayoutNormalization(hlo, R"(
// CHECK:  [[a_0:%[^ ]+]] = f32[5,4]{0,1} parameter(0)
// CHECK:  [[bitcast_1:%[^ ]+]] = f32[4,5]{1,0} bitcast([[a_0]])
// CHECK:  [[reshape_2:%[^ ]+]] = f32[2,2,5]{2,1,0} reshape([[bitcast_1]])
// CHECK:  ROOT [[bitcast_2_3:%[^ ]+]] = f32[5,2,2]{0,2,1} bitcast([[reshape_2]])
)");
}

TEST_F(LayoutNormalizationTest, Transpose) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[5,4]{1,0} parameter(0)
  t = f32[4,5]{0,1} transpose(a), dimensions={1,0}
  ROOT out = f32[4,5]{0,1} abs(t)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[a_0:%[^ ]+]] = f32[5,4]{1,0} parameter(0)
// CHECK: [[abs_2:%[^ ]+]] = f32[5,4]{1,0} abs([[a_0]])
// CHECK: ROOT [[bitcast_3_3:%[^ ]+]] = f32[4,5]{0,1} bitcast([[abs_2]])
)");
}

TEST_F(LayoutNormalizationTest, PhysicalTranspose) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  p = f64[3,4,5]{0,1,2} parameter(0)
  t = f32[5,4,3]{2,0,1} transpose(p), dimensions={2,1,0}
  ROOT out = abs(t)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[bitcast_0:%[^ ]+]] = f64[5,4,3]{2,1,0} bitcast([[p_1:%[^ ]+]])
// CHECK: [[transpose_2:%[^ ]+]] = f32[4,5,3]{2,1,0} transpose([[bitcast_0]]), dimensions={1,0,2}
// CHECK: [[abs_3:%[^ ]+]] = f32[4,5,3]{2,1,0} abs([[transpose_2]])
)");
}

TEST_F(LayoutNormalizationTest, PhysicalTransposeDegenerate) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  p = f32[3,4,5,1]{0,1,2,3} parameter(0)
  t = f32[5,1,4,3]{3,2,0,1} transpose(p), dimensions={2,3,1,0}
  ROOT out = abs(t)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[bitcast_0:%[^ ]+]] = f32[1,5,4,3]{3,2,1,0} bitcast([[p_1:%[^ ]+]])
// CHECK: [[abs_3:%[^ ]+]] = f32[1,5,4,3]{3,2,1,0} abs([[bitcast_0]])
)");
}

TEST_F(LayoutNormalizationTest, Copy) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  p = f32[3,4,5]{0,1,2} parameter(0)
  t = f32[3,4,5]{2,1,0} copy(p)
  ROOT out = abs(t)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[p_0:%[^ ]+]] = f32[3,4,5]{0,1,2} parameter(0)
// CHECK: [[bitcast_1:%[^ ]+]] = f32[5,4,3]{2,1,0} bitcast([[p_0]])
// CHECK: [[transpose_2:%[^ ]+]] = f32[3,4,5]{2,1,0} transpose([[bitcast_1]]), dimensions={2,1,0}
// CHECK: [[abs_3:%[^ ]+]] = f32[3,4,5]{2,1,0} abs([[transpose_2]])
)");
}

TEST_F(LayoutNormalizationTest, CopyDegenerate) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  p = f32[3,1,4,1,5]{0,1,2,3,4} parameter(0)
  t = f32[3,1,4,1,5]{4,3,2,1,0} copy(p)
  ROOT out = abs(t)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[p_0:%[^ ]+]] = f32[3,1,4,1,5]{0,1,2,3,4} parameter(0)
// CHECK: [[bitcast_1:%[^ ]+]] = f32[5,1,4,1,3]{4,3,2,1,0} bitcast([[p_0]])
// CHECK: [[transpose_2:%[^ ]+]] = f32[3,1,4,1,5]{4,3,2,1,0} transpose([[bitcast_1]]), dimensions={4,3,2,1,0}
// CHECK: [[abs_3:%[^ ]+]] = f32[3,1,4,1,5]{4,3,2,1,0} abs([[transpose_2]])
)");
}

TEST_F(LayoutNormalizationTest, Broadcast) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[4,5]{0,1} parameter(0)
  b = f32[4,3,2,5]{0,1,2,3} broadcast(a), dimensions={0,3}
  ROOT out = abs(b)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[broadcast_0:%[^ ]+]] = f32[5,2,3,4]{3,2,1,0} broadcast([[bitcast_1:%[^ ]+]]), dimensions={0,3}
// CHECK: [[abs_2:%[^ ]+]] = f32[5,2,3,4]{3,2,1,0} abs([[broadcast_0]])
)");
}

TEST_F(LayoutNormalizationTest, BroadcastOperandLayoutNotInverseOfItself) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[4,3,5]{0,2,1} parameter(0)
  b = f32[4,3,2,5]{0,1,2,3} broadcast(a), dimensions={0,1,3}
  ROOT out = abs(b)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[bitcast_1:%[^ ]+]] = f32[3,5,4]{2,1,0} bitcast
// CHECK: [[broadcast_0:%[^ ]+]] = f32[5,2,3,4]{3,2,1,0} broadcast([[bitcast_1]]), dimensions={2,0,3}
// CHECK: [[abs_2:%[^ ]+]] = f32[5,2,3,4]{3,2,1,0} abs([[broadcast_0]])
)");
}

TEST_F(LayoutNormalizationTest, BroadcastCustomOutputLayout) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[2,3]{1,0} parameter(0)
  b = f32[2,4,3]{1,2,0} broadcast(a), dimensions={0,2}
  ROOT out = f32[2,4,3]{1,2,0} abs(b)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[a_0:%[^ ]+]] = f32[2,3]{1,0} parameter(0)
// CHECK: [[broadcast_2:%[^ ]+]] = f32[2,3,4]{2,1,0} broadcast([[a_0]]), dimensions={0,1}
// CHECK: [[abs_3:%[^ ]+]] = f32[2,3,4]{2,1,0} abs([[broadcast_2]])
// CHECK: ROOT [[bitcast_3_4:%[^ ]+]] = f32[2,4,3]{1,2,0} bitcast([[abs_3]])
)");
}

TEST_F(LayoutNormalizationTest, BroadcastUnsortedDimensions) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[2,3]{1,0} parameter(0)
  b = f32[3,4,2]{2,1,0} broadcast(a), dimensions={2,0}
  ROOT out = f32[3,4,2]{2,1,0} abs(b)
}
)";

  CheckLayoutNormalization(hlo, std::nullopt);
}

TEST_F(LayoutNormalizationTest, BroadcastCustomOutputLayoutWithDegenerate) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[9]{0} parameter(0)
  b = f32[2,1,4,9]{2,0,1,3} broadcast(a), dimensions={3}
  ROOT out = f32[2,1,4,9]{2,0,1,3} abs(b)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[a:%[^ ]+]] = f32[9]{0} parameter(0)
// CHECK: [[broadcast_2:%[^ ]+]] = f32[9,1,2,4]{3,2,1,0} broadcast([[a]]), dimensions={0}
// CHECK: [[abs_3:%[^ ]+]] = f32[9,1,2,4]{3,2,1,0} abs([[broadcast_2]])
// CHECK: ROOT [[bitcast_3_4:%[^ ]+]] = f32[2,1,4,9]{2,0,1,3} bitcast([[abs_3]])
)");
}

TEST_F(LayoutNormalizationTest, BroadcastWithDegenerate) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[1,4,5]{0,1,2} parameter(0)
  b = f32[1,4,3,1,2,5,1]{0,1,2,3,4,5,6} broadcast(a), dimensions={0,1,5}
  ROOT out = abs(b)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK:  [[broadcast_0:%[^ ]+]] = f32[1,5,2,1,3,4,1]{6,5,4,3,2,1,0} broadcast([[bitcast_1:%[^ ]+]]), dimensions={1,5,6}
// CHECK:  [[abs_2:%[^ ]+]] = f32[1,5,2,1,3,4,1]{6,5,4,3,2,1,0} abs([[broadcast_0]])
)");
}

TEST_F(LayoutNormalizationTest, IotaCustomOutputLayout) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[2,4,3]{1,2,0} iota(), iota_dimension=2
  ROOT out = abs(a)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[iota_2:%[^ ]+]] = f32[2,3,4]{2,1,0} iota(), iota_dimension=1
// CHECK: [[abs_3:%[^ ]+]] = f32[2,3,4]{2,1,0} abs([[iota_2]])
// CHECK: ROOT [[bitcast_3_4:%[^ ]+]] = f32[2,4,3]{1,2,0} bitcast([[abs_3]])
)");
}

TEST_F(LayoutNormalizationTest, Concatenate) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[4,5]{0,1} parameter(0)
  b = f32[4,5]{0,1} parameter(1)
  c = f32[8,5]{0,1} concatenate(a, b), dimensions={0}
  ROOT out = abs(c)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[a_0:%[^ ]+]] = f32[4,5]{0,1} parameter(0)
// CHECK: [[bitcast_1:%[^ ]+]] = f32[5,4]{1,0} bitcast([[a_0]])
// CHECK: [[b_2:%[^ ]+]] = f32[4,5]{0,1} parameter(1)
// CHECK: [[bitcast_2_3:%[^ ]+]] = f32[5,4]{1,0} bitcast([[b_2]])
// CHECK: [[concatenate_4:%[^ ]+]] = f32[5,8]{1,0} concatenate([[bitcast_1]], [[bitcast_2_3]]), dimensions={1}
// CHECK: [[abs_5:%[^ ]+]] = f32[5,8]{1,0} abs([[concatenate_4]])
)");
}

TEST_F(LayoutNormalizationTest, ConcatenateDegenerateDim) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[1,4,5]{0,1,2} parameter(0)
  b = f32[1,4,5]{0,1,2} parameter(1)
  c = f32[2,4,5]{0,1,2} concatenate(a, b), dimensions={0}
  ROOT out = abs(c)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[a_0:%[^ ]+]] = f32[1,4,5]{0,1,2} parameter(0)
// CHECK: [[bitcast_1:%[^ ]+]] = f32[5,4,1]{2,1,0} bitcast([[a_0]])
// CHECK: [[b_3:%[^ ]+]] = f32[1,4,5]{0,1,2} parameter(1)
// CHECK: [[bitcast_2:%[^ ]+]] = f32[5,4,1]{2,1,0} bitcast([[b_3]])
// CHECK: [[concatenate_6:%[^ ]+]] = f32[5,4,2]{2,1,0} concatenate([[bitcast_1]], [[bitcast_2]]), dimensions={2}
// CHECK: [[abs_7:%[^ ]+]] = f32[5,4,2]{2,1,0} abs([[concatenate_6]])
)");
}

TEST_F(LayoutNormalizationTest, ConcatenateOneDegenerateDim) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[1,5]{0,1} parameter(0)
  b = f32[2,5]{0,1} parameter(1)
  c = f32[3,5]{0,1} concatenate(a, b), dimensions={0}
  ROOT out = abs(c)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[a_0:%[^ ]+]] = f32[1,5]{0,1} parameter(0)
// CHECK: [[bitcast_1:%[^ ]+]] = f32[5,1]{1,0} bitcast([[a_0]])
// CHECK: [[b_3:%[^ ]+]] = f32[2,5]{0,1} parameter(1)
// CHECK: [[bitcast_2_4:%[^ ]+]] = f32[5,2]{1,0} bitcast([[b_3]])
// CHECK: [[concatenate_5:%[^ ]+]] = f32[5,3]{1,0} concatenate([[bitcast_1]], [[bitcast_2_4]]), dimensions={1}
// CHECK: [[abs_6:%[^ ]+]] = f32[5,3]{1,0} abs([[concatenate_5]])
// CHECK: ROOT [[bitcast_6_7:%[^ ]+]] = f32[3,5]{0,1} bitcast([[abs_6]])
)");
}

TEST_F(LayoutNormalizationTest, ConcatenateOneDegenerateDimOfMany) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[1,5,1,4]{0,1,3,2} parameter(0)
  b = f32[1,5,1,4]{0,1,3,2} parameter(1)
  c = f32[2,5,1,4]{0,1,3,2} concatenate(a, b), dimensions={0}
  ROOT out = abs(c)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[a_0:%[^ ]+]] = f32[1,5,1,4]{0,1,3,2} parameter(0)
// CHECK: [[bitcast_1:%[^ ]+]] = f32[1,4,5,1]{3,2,1,0} bitcast([[a_0]])
// CHECK: [[b_3:%[^ ]+]] = f32[1,5,1,4]{0,1,3,2} parameter(1)
// CHECK: [[bitcast_2_4:%[^ ]+]] = f32[1,4,5,1]{3,2,1,0} bitcast([[b_3]])
// CHECK: [[concatenate_6:%[^ ]+]] = f32[1,4,5,2]{3,2,1,0} concatenate([[bitcast_1]], [[bitcast_2_4]]), dimensions={3}
// CHECK: [[abs_7:%[^ ]+]] = f32[1,4,5,2]{3,2,1,0} abs([[concatenate_6]])
// CHECK: ROOT [[bitcast_7_8:%[^ ]+]] = f32[2,5,1,4]{0,1,3,2} bitcast([[abs_7]])
)");
}

TEST_F(LayoutNormalizationTest, ConcatenateOtherDegenerateDim) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[1,5]{0,1} parameter(0)
  b = f32[1,5]{0,1} parameter(1)
  c = f32[1,10]{0,1} concatenate(a, b), dimensions={1}
  ROOT out = abs(c)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[a_0:%[^ ]+]] = f32[1,5]{0,1} parameter(0)
// CHECK: [[bitcast_1:%[^ ]+]] = f32[5,1]{1,0} bitcast([[a_0]])
// CHECK: [[b_2:%[^ ]+]] = f32[1,5]{0,1} parameter(1)
// CHECK: [[bitcast_2_3:%[^ ]+]] = f32[5,1]{1,0} bitcast([[b_2]])
// CHECK: [[concatenate_4:%[^ ]+]] = f32[10,1]{1,0} concatenate([[bitcast_1]], [[bitcast_2_3]]), dimensions={0}
// CHECK: [[abs_5:%[^ ]+]] = f32[10,1]{1,0} abs([[concatenate_4]])
// CHECK: ROOT [[bitcast_5_6:%[^ ]+]] = f32[1,10]{0,1} bitcast([[abs_5]])
)");
}

TEST_F(LayoutNormalizationTest, Reverse) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[2,3,5]{0,2,1} parameter(0)
  b = f32[2,3,5]{0,2,1} reverse(a), dimensions={0,1}
  ROOT out = abs(b)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[a_0:%[^ ]+]] = f32[2,3,5]{0,2,1} parameter(0)
// CHECK: [[bitcast_1:%[^ ]+]] = f32[3,5,2]{2,1,0} bitcast([[a_0]])
// CHECK: [[reverse_2:%[^ ]+]] = f32[3,5,2]{2,1,0} reverse([[bitcast_1]]), dimensions={0,2}
// CHECK: [[abs_3:%[^ ]+]] = f32[3,5,2]{2,1,0} abs([[reverse_2]])
)");
}

TEST_F(LayoutNormalizationTest, ReverseDegenerateDimensions) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[1,3,5]{0,2,1} parameter(0)
  b = f32[1,3,5]{1,2,0} reverse(a), dimensions={0,1}
  ROOT out = abs(b)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[reverse_0:%[^ ]+]] = f32[3,5,1]{2,1,0} reverse([[bitcast_1:%[^ ]+]]), dimensions={0,2}
// CHECK: [[abs_2:%[^ ]+]] = f32[3,5,1]{2,1,0} abs([[reverse_0]])
)");
}

TEST_F(LayoutNormalizationTest, Pad) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[1,3,5,7]{0,2,1,3} parameter(0)
  z = f32[] constant(0)
  b = f32[1,13,15,7]{0,2,1,3} pad(a, z), padding=0_0x5_5x5_5x0_0
  ROOT out = abs(b)
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: [[pad_0:%[^ ]+]] = f32[7,13,15,1]{3,2,1,0} pad([[bitcast_1:%[^ ]+]], [[bitcast_3_2:%[^ ]+]]), padding=0_0x5_5x5_5x0_0
// CHECK: [[abs_3:%[^ ]+]] = f32[7,13,15,1]{3,2,1,0} abs([[pad_0]])
// CHECK: ROOT [[bitcast_5_4:%[^ ]+]] = f32[1,13,15,7]{0,2,1,3} bitcast([[abs_3]])
)");
}

TEST_F(LayoutNormalizationTest, PadDegenerate) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[1,3,5]{0,2,1} parameter(0)
  z = f32[] constant(0)
  b = f32[11,13,15]{0,2,1} pad(a, z), padding=5_5x5_5x5_5
  ROOT out = abs(b)
}

)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: [[pad_3:%[^ ]+]] = f32[13,15,11]{2,1,0} pad([[bitcast_4_4:%[^ ]+]], [[bitcast_3_2:%[^ ]+]]), padding=5_5x5_5x5_5
// CHECK: [[abs_5:%[^ ]+]] = f32[13,15,11]{2,1,0} abs([[pad_3]])
)");
}

TEST_F(LayoutNormalizationTest, PadOtherDimDegenerate) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = f32[1,3,5,1]{0,2,1,3} parameter(0)
  z = f32[] constant(0)
  b = f32[11,13,7,1]{0,2,1,3} pad(a, z), padding=5_5x5_5x1_1x0_0
  ROOT out = abs(b)
}

)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: [[pad_6:%[^ ]+]] = f32[1,13,7,11]{3,2,1,0} pad([[bitcast_4_2:%[^ ]+]], [[bitcast_3_5:%[^ ]+]]), padding=0_0x5_5x1_1x5_5
// CHECK: [[abs_7:%[^ ]+]] = f32[1,13,7,11]{3,2,1,0} abs([[pad_6]])
)");
}

TEST_F(LayoutNormalizationTest, ReduceWindow) {
  const char* hlo = R"(
HloModule R2Window

mul {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT mul = f32[] multiply(lhs, rhs)
}

ENTRY R2Window {
  operand = f32[256,384]{0,1} parameter(0)
  constant = f32[] constant(1)
  ROOT reduce-window = f32[256,384]{0,1} reduce-window(operand, constant), window={size=2x3 pad=0_1x1_1}, to_apply=mul
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: [[reduce_window_1_0:%[^ ]+]] = f32[384,256]{1,0} reduce-window([[bitcast_5_1:%[^ ]+]], [[bitcast_8_2:%[^ ]+]]), window={size=3x2 pad=1_1x0_1}, to_apply=[[mul_3:%[^ ]+]]
  )");
}

TEST_F(LayoutNormalizationTest, Constant) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  p = f32[5,4]{0,1} parameter(0)
  c = f32[5,4]{0,1} constant({{1,2,3,4},{5,6,7,8},{9,10,11,12},{13,14,15,16},{17,18,19,20}})
  ROOT o = f32[5,4]{0,1} add(p, c)
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: [[p_0:%[^ ]+]] = f32[5,4]{0,1} parameter(0)
// CHECK-NEXT: [[bitcast_1:%[^ ]+]] = f32[4,5]{1,0} bitcast([[p_0]])
// CHECK-NEXT: [[constant_2:%[^ ]+]] = f32[4,5]{1,0} constant(
// CHECK-SAME{LITERAL}:                { { 1, 5, 9, 13, 17 }, { 2, 6, 10, 14, 18 }, { 3, 7, 11, 15, 19 }, { 4, 8, 12, 16, 20 } })
// CHECK-NEXT: [[add_3:%[^ ]+]] = f32[4,5]{1,0} add([[bitcast_1]], [[constant_2]])
// CHECK-NEXT: ROOT [[bitcast_3_4:%[^ ]+]] = f32[5,4]{0,1} bitcast([[add_3]])
  )");
}

TEST_F(LayoutNormalizationTest, ZeroSizedConstant) {
  const char* hlo = R"(
  HloModule zero_sized_constant, entry_computation_layout={()->s32[0,179]{0,1}}
  ENTRY main() -> s32[0,179] {
    ROOT %constant = s32[0,179]{1,0} constant({  })
  })";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  ASSERT_OK_AND_ASSIGN(auto status, LayoutNormalization().Run(module.get()));
  EXPECT_FALSE(status);
}

TEST_F(LayoutNormalizationTest, ConstantAvoidRevisitOfUser) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  c = f32[5,4]{0,1} constant({{1,2,3,4},{5,6,7,8},{9,10,11,12},{13,14,15,16},{17,18,19,20}})
  s = f32[5,4]{0,1} sine(c)
  t = f32[5,4]{0,1} tanh(s)
  ROOT o = f32[5,4]{0,1} add(s, t)
}
)";
  // If we allowed visiting the normalized user 's' of the constant, we would
  // run into a CHECK failure, because the constant was normalized in-place and
  // therefore would not be revisited.
  CheckLayoutNormalization(hlo, R"(
// CHECK: [[constant_2:%[^ ]+]] = f32[4,5]{1,0} constant(
// CHECK-SAME{LITERAL}:           { { 1, 5, 9, 13, 17 }, { 2, 6, 10, 14, 18 }, { 3, 7, 11, 15, 19 }, { 4, 8, 12, 16, 20 } })
// CHECK-NEXT: [[sine:%[^ ]+]] = f32[4,5]{1,0} sine([[constant_2]])
// CHECK-NEXT: [[bitcast_1:%[^ ]+]] = f32[5,4]{0,1} bitcast([[sine]])
// CHECK-NEXT: [[bitcast_2:%[^ ]+]] = f32[4,5]{1,0} bitcast([[bitcast_1]])
// CHECK-NEXT: [[tanh:%[^ ]+]] = f32[4,5]{1,0} tanh([[bitcast_2]])
// CHECK-NEXT: [[add_3:%[^ ]+]] = f32[4,5]{1,0} add([[bitcast_2]], [[tanh]])
// CHECK-NEXT: ROOT [[bitcast_3_4:%[^ ]+]] = f32[5,4]{0,1} bitcast([[add_3]])
  )");
}

TEST_F(LayoutNormalizationTest, Slice) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  input = f32[1,17,9,9]{1,3,2,0} parameter(0)
  ROOT converted = f32[1,4,6,6]{1,3,2,0} slice(input), slice={[0:1],[0:4],[0:6],[0:6]}
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: [[input_0:%[^ ]+]] = f32[1,17,9,9]{1,3,2,0} parameter(0)
// CHECK-NEXT: [[bitcast_1:%[^ ]+]] = f32[1,9,9,17]{3,2,1,0} bitcast([[input_0]])
// CHECK-NEXT: [[slice_2:%[^ ]+]] = f32[1,6,6,4]{3,2,1,0} slice([[bitcast_1]]), slice={[0:1], [0:6], [0:6], [0:4]}
// CHECK-NEXT: ROOT [[bitcast_3_4:%[^ ]+]] = f32[1,4,6,6]{1,3,2,0} bitcast([[slice_2]])
  )");
}

TEST_F(LayoutNormalizationTest, Select) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  lhs = f32[1,17,9,9]{1,3,2,0} parameter(0)
  rhs = f32[1,17,9,9]{1,3,2,0} parameter(1)
  p = pred[1,17,9,9]{1,3,2,0} parameter(2)
  ROOT out = f32[1,17,9,9]{1,3,2,0} select(p, lhs, rhs), metadata={op_name="test"}
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: f32[1,9,9,17]{3,2,1,0} select({{.*}}, {{.*}}, {{.*}}), metadata={op_name="test"}
)");
}

TEST_F(LayoutNormalizationTest, SelectScalarPredicate) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  lhs = f32[1,17,9,9]{1,3,2,0} parameter(0)
  rhs = f32[1,17,9,9]{1,3,2,0} parameter(1)
  p = pred[] parameter(2)
  ROOT out = f32[1,17,9,9]{1,3,2,0} select(p, lhs, rhs), metadata={op_name="test"}
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: f32[1,9,9,17]{3,2,1,0} select({{.*}}, {{.*}}, {{.*}}), metadata={op_name="test"}
)");
}

TEST_F(LayoutNormalizationTest, DynamicSlice) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  input = f32[3,4,32]{1,0,2} parameter(0)
  p1 = s32[] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  ROOT out = f32[1,4,32]{1,0,2} dynamic-slice(input, p1, p2, p3), dynamic_slice_sizes={1,4,32}, metadata={op_name="test"}
}
  )";
  CheckLayoutNormalization(hlo, R"(
// CHECK: f32[32,1,4]{2,1,0} dynamic-slice({{.*}}, {{.*}}, {{.*}}, {{.*}}), dynamic_slice_sizes={32,1,4}, metadata={op_name="test"}
)");
}

TEST_F(LayoutNormalizationTest, DynamicSliceHasDegenerate) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  input = f32[1,4,32]{1,0,2} parameter(0)
  p1 = s32[] parameter(1)
  p2 = s32[] parameter(2)
  p3 = s32[] parameter(3)
  ROOT out = f32[1,4,32]{1,0,2} dynamic-slice(input, p1, p2, p3), dynamic_slice_sizes={1,4,32}, metadata={op_name="test"}
}
  )";
  CheckLayoutNormalization(hlo, R"(
// CHECK: f32[32,1,4]{2,1,0} dynamic-slice({{.*}}, {{.*}}, {{.*}}), dynamic_slice_sizes={32,1,4}, metadata={op_name="test"}
)");
}

TEST_F(LayoutNormalizationTest, DynamicUpdateSlice) {
  const char* hlo = R"(
HloModule m

ENTRY main {
  to_update = f32[3,1,32]{1,0,2} parameter(0)
  updates = f32[1,1,32]{1,0,2} parameter(1)
  p0 = s32[] parameter(2)
  p1 = s32[] parameter(3)
  p2 = s32[] parameter(4)

  ROOT out = f32[3,1,32]{1,0,2} dynamic-update-slice(to_update, updates, p0, p1, p2), metadata={op_name="test"}
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: f32[32,3,1]{2,1,0} dynamic-update-slice({{.*}}, {{.*}}, {{.*}}, {{.*}}), metadata={op_name="test"}
)");
}

TEST_F(LayoutNormalizationTest, DynamicUpdateSliceNonDeg) {
  const char* hlo = R"(
HloModule m

ENTRY main {
  to_update = f32[5,3,32]{1,0,2} parameter(0)
  updates = f32[1,1,32]{1,0,2} parameter(1)
  p0 = s32[] parameter(2)
  p1 = s32[] parameter(3)
  p2 = s32[] parameter(4)

  ROOT out = f32[5,3,32]{1,0,2} dynamic-update-slice(to_update, updates, p0, p1, p2), metadata={op_name="test"}
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: f32[32,5,3]{2,1,0} dynamic-update-slice
)");
}

TEST_F(LayoutNormalizationTest, Clamp) {
  const char* hlo = R"(
HloModule m

ENTRY main {
  lb = f32[64,1,32]{1,0,2} parameter(0)
  in = f32[64,1,32]{1,0,2} parameter(1)
  ub = f32[64,1,32]{1,0,2} parameter(2)
  ROOT out = f32[64,1,32]{1,0,2} clamp(f32[64,1,32]{1,0,2} lb, f32[64,1,32]{1,0,2} in, f32[64,1,32]{1,0,2} ub), metadata={op_name="test"}
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: f32[32,64,1]{2,1,0} clamp({{.*}}, {{.*}}, {{.*}}), metadata={op_name="test"}
)");
}

TEST_F(LayoutNormalizationTest, ClampScalarBounds) {
  const char* hlo = R"(
HloModule m

ENTRY main {
  lb = f32[] parameter(0)
  in = f32[64,1,32]{1,0,2} parameter(1)
  ub = f32[] parameter(2)
  ROOT out = f32[64,1,32]{1,0,2} clamp(f32[] lb, f32[64,1,32]{1,0,2} in, f32[] ub), metadata={op_name="test"}
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: f32[32,64,1]{2,1,0} clamp({{.*}}, {{.*}}, {{.*}}), metadata={op_name="test"}
)");
}

TEST_F(LayoutNormalizationTest, ClampScalarLb) {
  const char* hlo = R"(
HloModule m

ENTRY main {
  lb = f32[] parameter(0)
  in = f32[64,1,32]{1,0,2} parameter(1)
  ub = f32[64,1,32]{1,0,2} parameter(2)
  ROOT out = f32[64,1,32]{1,0,2} clamp(f32[] lb, f32[64,1,32]{1,0,2} in, f32[64,1,32]{1,0,2} ub), metadata={op_name="test"}
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: f32[32,64,1]{2,1,0} clamp({{.*}}, {{.*}}, {{.*}}), metadata={op_name="test"}
)");
}

TEST_F(LayoutNormalizationTest,
       BitcastConvertToWiderTypeGetsDefaultOutputLayout) {
  CheckLayoutNormalization(R"(
e {
  a = u32[3,5,2]{2,0,1} parameter(0)
  b = u64[3,5]{0,1} bitcast-convert(a)
})",
                           R"(
CHECK: u32[3,5,2]{2,0,1} parameter(0)
CHECK-NEXT: u32[5,3,2]{2,1,0} bitcast
CHECK-NEXT: u64[5,3]{1,0} bitcast-convert
CHECK-NEXT: u64[3,5]{0,1} bitcast
)");
}

TEST_F(LayoutNormalizationTest,
       BitcastConvertToNarrowerTypeGetsDefaultOutputLayout) {
  CheckLayoutNormalization(R"(
e {
  a = u64[3,5]{0,1} parameter(0)
  b = u32[3,5,2]{2,0,1} bitcast-convert(a)
})",
                           R"(
CHECK: u64[3,5]{0,1} parameter(0)
CHECK-NEXT: u64[5,3]{1,0} bitcast
CHECK-NEXT: u32[5,3,2]{2,1,0} bitcast-convert
CHECK-NEXT: u32[3,5,2]{2,0,1} bitcast
)");
}

TEST_F(LayoutNormalizationTest,
       BitcastConvertFromNonContiguousDimensionIsNotNormalized) {
  CheckLayoutNormalization(R"(
e {
a = u32[3,5,2]{0,2,1} parameter(0)
b = u64[3,5]{0,1} bitcast-convert(a)
})",
                           R"(
CHECK: u32[3,5,2]{0,2,1} parameter(0)
CHECK-NEXT: u32[5,2,3]{2,1,0} bitcast
CHECK-NEXT: u32[3,5,2]{0,2,1} bitcast
CHECK-NEXT: u64[3,5]{0,1} bitcast-convert
)");
}

TEST_F(LayoutNormalizationTest, Scatter) {
  const char* hlo = R"(
HloModule simplified_scatter

region_0.10 {
  Arg_0.11 = s16[] parameter(0)
  Arg_1.12 = s16[] parameter(1)
  ROOT maximum.13 = s16[] maximum(Arg_0.11, Arg_1.12)
}

ENTRY main.17 {
  p0 = s16[3,2,2,14,16]{0,1,4,3,2} parameter(0)
  p1 = s32[2,11]{0,1} parameter(1)
  p2 = s16[11,3,5]{2,0,1} parameter(2)
  ROOT scatter = s16[3,2,2,14,16]{0,1,4,3,2} scatter(p0, p1, p2), update_window_dims={1,2}, inserted_window_dims={1,2,3}, scatter_dims_to_operand_dims={4,0}, index_vector_dim=0, to_apply=region_0.10
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: scatter({{.*}}),
// CHECK-SAME: update_window_dims={2,0}, inserted_window_dims={0,1,3}, scatter_dims_to_operand_dims={2,4}, index_vector_dim=1, to_apply=%region_0.10
)",
                           // Run the ScatterSimplifier afterwards, otherwise
                           // the verifier will complain!
                           [](HloModule* module) {
                             CHECK_OK(ScatterSimplifier().Run(module).status());
                           });
}

TEST_F(LayoutNormalizationTest, SimplifiedScatter) {
  const char* hlo = R"(
HloModule simplified_scatter

region_0.10 {
  Arg_0.11 = s16[] parameter(0)
  Arg_1.12 = s16[] parameter(1)
  ROOT maximum.13 = s16[] maximum(Arg_0.11, Arg_1.12)
}

ENTRY main.17 {
  p0 = s16[16,3,2,2,14]{0,4,3,2,1} parameter(0)
  p1 = s32[528,2]{1,0} parameter(1)
  p2 = s16[528,5,3,1,1,1]{1,2,0,5,4,3} parameter(2)
  ROOT scatter = s16[16,3,2,2,14]{0,4,3,2,1} scatter(p0, p1, p2), update_window_dims={1,2,3,4,5}, inserted_window_dims={}, scatter_dims_to_operand_dims={0,1}, index_vector_dim=1, to_apply=region_0.10
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: scatter({{.*}}),
// CHECK-SAME: update_window_dims={4,0,1,2,5}, inserted_window_dims={}, scatter_dims_to_operand_dims={4,0}, index_vector_dim=1, to_apply=%region_0.10
)",
                           // Run the ScatterSimplifier afterwards, otherwise
                           // the verifier will complain!
                           [](HloModule* module) {
                             CHECK_OK(ScatterSimplifier().Run(module).status());
                           });
}

TEST_F(LayoutNormalizationTest, VariadicScatter) {
  const char* hlo = R"(
HloModule simplified_scatter

region_0.10 {
  Arg_0.11 = s16[] parameter(0)
  Arg_1.12 = s16[] parameter(1)
  Arg_2.13 = s16[] parameter(2)
  Arg_3.14 = s16[] parameter(3)
  maximum.15 = s16[] maximum(Arg_0.11, Arg_1.12)
  maximum.16 = s16[] maximum(Arg_2.13, Arg_3.14)
  ROOT res = (s16[], s16[]) tuple(maximum.15, maximum.16)
}

ENTRY main.17 {
  p0 = s16[16,3,2,2,14]{0,4,3,2,1} parameter(0)
  p1 = s16[16,3,2,2,14]{0,4,3,2,1} parameter(1)
  p2 = s32[528,2]{1,0} parameter(2)
  p3 = s16[528,5,3,1,1,1]{1,2,0,5,4,3} parameter(3)
  p4 = s16[528,5,3,1,1,1]{1,2,0,5,4,3} parameter(4)
  ROOT scatter = (s16[16,3,2,2,14]{0,4,3,2,1}, s16[16,3,2,2,14]{0,4,3,2,1}) scatter(p0, p1, p2, p3, p4), update_window_dims={1,2,3,4,5}, inserted_window_dims={}, scatter_dims_to_operand_dims={0,1}, index_vector_dim=1, to_apply=region_0.10
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: scatter({{.*}}),
// CHECK-SAME: update_window_dims={4,0,1,2,5}, inserted_window_dims={}, scatter_dims_to_operand_dims={4,0}, index_vector_dim=1, to_apply=%region_0.10
)",
                           // Run the ScatterSimplifier afterwards, otherwise
                           // the verifier will complain!
                           [](HloModule* module) {
                             CHECK_OK(ScatterSimplifier().Run(module).status());
                           });
}

TEST_F(LayoutNormalizationTest, CompareInt4) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  a = s4[10,11]{0,1:E(4)} parameter(0)
  b = s4[10,11]{0,1:E(4)} parameter(1)
  ROOT out = pred[10,11]{0,1} compare(a, b), direction=EQ
}
)";

  CheckLayoutNormalization(hlo, R"(
// CHECK: pred[11,10]{1,0} compare({{.*}})
)");
}

TEST_F(LayoutNormalizationTest, RegressionJaxB25759) {
  const char* hlo = R"(
HloModule repro

ENTRY main {
  p0 = f32[2,3,2,2]{2,1,3,0} parameter(0)
  p1 = f32[2,2,2,3] parameter(1)
  transpose = f32[2,3,2,2]{2,1,3,0} transpose(p1), dimensions={0,3,1,2}
  ROOT multiply = f32[2,3,2,2]{2,1,3,0} multiply(p0, transpose)
})";

  CheckLayoutNormalization(hlo, R"(
// CHECK: %[[TRANSPOSE:.*]] = f32[2,2,3,2]{3,2,1,0} transpose
// CHECK: multiply({{.*}}, %[[TRANSPOSE]])
)");
}

TEST_F(LayoutNormalizationTest, GetTupleElementDoesNotTriggerChange) {
  const char* hlo = R"(
HloModule module

ENTRY main {
  p0 = f32[2,2]{1,0} parameter(0)
  tuple = (f32[2,2]{1,0}) tuple(p0)
  ROOT gte = f32[2,2]{1,0} get-tuple-element(tuple), index=0
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  LayoutNormalization layout_normalization;
  ASSERT_OK_AND_ASSIGN(bool changed, layout_normalization.Run(module.get()));

  EXPECT_FALSE(changed);
}

TEST_F(LayoutNormalizationTest, Convolution) {
  const char* hlo = R"(
HloModule m

ENTRY main {
  p0 = f32[2,3,3,1]{1,2,3,0} parameter(0)
  p1 = f32[1,1,1,32]{3,2,1,0} parameter(1)
  ROOT conv = f32[2,3,3,32]{1,2,3,0} convolution(p0, p1), window={size=1x1}, dim_labels=b01f_01io->b01f
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: %[[P0:.*]] = f32[2,3,3,1]{1,2,3,0} parameter(0)
// CHECK: %[[OP0:.*]] = f32[2,1,3,3]{3,2,1,0} bitcast(%[[P0]])
// CHECK: %[[P1:.*]] = f32[1,1,1,32]{3,2,1,0} parameter(1)
// CHECK: %[[CONV:.*]] = f32[2,32,3,3]{3,2,1,0} convolution({{.*}}, %[[P1]]), window={size=1x1}, dim_labels=bf10_01io->bf10
// CHECK: f32[2,3,3,32]{1,2,3,0} bitcast(%[[CONV]])
)");
}

TEST_F(LayoutNormalizationTest, ConvolutionRank3) {
  const char* hlo = R"(
HloModule m

ENTRY main {
  p0 = f32[2,3,1]{1,2,0} parameter(0)
  p1 = f32[1,1,32]{2,1,0} parameter(1)
  ROOT conv = f32[2,3,32]{1,2,0} convolution(p0, p1), window={size=1}, dim_labels=b0f_0io->b0f
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: %[[OP0:.*]] = f32[2,1,3]{2,1,0} bitcast
// CHECK: %[[CONV:.*]] = f32[2,32,3]{2,1,0} convolution({{.*}}, %[[P1:.*]]), window={size=1}, dim_labels=bf0_0io->bf0
// CHECK: f32[2,3,32]{1,2,0} bitcast(%[[CONV]])
)");
}

TEST_F(LayoutNormalizationTest, ConvolutionRank5) {
  const char* hlo = R"(
HloModule m

ENTRY main {
  p0 = f32[2,3,4,5,1]{1,2,3,4,0} parameter(0)
  p1 = f32[1,1,1,1,32]{4,3,2,1,0} parameter(1)
  ROOT conv = f32[2,3,4,5,32]{1,2,3,4,0} convolution(p0, p1), window={size=1x1x1}, dim_labels=b012f_012io->b012f
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: %[[OP0:.*]] = f32[2,1,5,4,3]{4,3,2,1,0} bitcast
// CHECK: %[[CONV:.*]] = f32[2,32,5,4,3]{4,3,2,1,0} convolution({{.*}}, %[[P1:.*]]), window={size=1x1x1}, dim_labels=bf210_012io->bf210
// CHECK: f32[2,3,4,5,32]{1,2,3,4,0} bitcast(%[[CONV]])
)");
}

TEST_F(LayoutNormalizationTest, ConvolutionWithFilterNormalization) {
  const char* hlo = R"(
HloModule m

ENTRY main {
  p0 = f32[2,3,3,1]{3,2,1,0} parameter(0)
  p1 = f32[1,1,1,32]{0,1,2,3} parameter(1)
  ROOT conv = f32[2,3,3,32]{3,2,1,0} convolution(p0, p1), window={size=1x1}, dim_labels=b01f_01io->b01f
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: %[[P1:.*]] = f32[1,1,1,32]{0,1,2,3} parameter(1)
// CHECK: %[[OP1:.*]] = f32[32,1,1,1]{3,2,1,0} bitcast(%[[P1]])
// CHECK: %[[CONV:.*]] = f32[2,3,3,32]{3,2,1,0} convolution(%[[P0:.*]], {{.*}}), window={size=1x1}, dim_labels=b01f_oi10->b01f
)");
}

TEST_F(LayoutNormalizationTest, NoBitcastsInMainThreadAsyncComputation) {
  const char* hlo = R"(
HloModule module

async_comp {
  p = f32[5,4]{0,1} parameter(0)
  ROOT abs = f32[5,4]{0,1} abs(p)
}

ENTRY main {
  p0 = f32[5,4]{0,1} parameter(0)
  start = ((f32[5,4]{0,1}), f32[5,4]{0,1}, s32[]) async-start(p0), calls=async_comp
  done = f32[5,4]{0,1} async-done(start)
  ROOT neg = f32[5,4]{0,1} negate(done)
}
)";
  // abs-{start,done} is syntactic sugar for async_comp, printed only while it
  // is still a single instruction (i.e. no bitcasts were inserted).
  CheckLayoutNormalization(hlo, R"(
// CHECK: abs-start(
// CHECK: abs-done(
// CHECK: f32[4,5]{1,0} negate(
)");
}

TEST_F(LayoutNormalizationTest, NonMainThreadAsyncComputationIsNormalized) {
  const char* hlo = R"(
HloModule module

async_comp {
  p = f32[5,4]{0,1} parameter(0)
  ROOT abs = f32[5,4]{0,1} abs(p)
}, execution_thread="parallel"

ENTRY main {
  p0 = f32[5,4]{0,1} parameter(0)
  start = ((f32[5,4]{0,1}), f32[5,4]{0,1}, s32[]) async-start(p0), calls=async_comp, async_execution_thread="parallel"
  ROOT done = f32[5,4]{0,1} async-done(start)
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: async_comp
// CHECK: %[[P:.*]] = f32[5,4]{0,1} parameter(0)
// CHECK: %[[B:.*]] = f32[4,5]{1,0} bitcast(%[[P]])
// CHECK: %[[ABS:.*]] = f32[4,5]{1,0} abs(%[[B]])
// CHECK: ROOT {{.*}} = f32[5,4]{0,1} bitcast(%[[ABS]])
)");
}

TEST_F(LayoutNormalizationTest, CollectivesGroupAsyncComputationIsNormalized) {
  const char* hlo = R"(
HloModule module

async_comp {
  p = f32[5,4]{0,1} parameter(0)
  abs = f32[5,4]{0,1} abs(p)
  ROOT neg = f32[5,4]{0,1} negate(abs)
}

ENTRY main {
  p0 = f32[5,4]{0,1} parameter(0)
  start = ((f32[5,4]{0,1}), f32[5,4]{0,1}, s32[]) async-start(p0), calls=async_comp, frontend_attributes={_collectives_group=""}
  ROOT done = f32[5,4]{0,1} async-done(start)
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: async_comp
// CHECK: %[[P:.*]] = f32[5,4]{0,1} parameter(0)
// CHECK: %[[B:.*]] = f32[4,5]{1,0} bitcast(%[[P]])
// CHECK: %[[ABS:.*]] = f32[4,5]{1,0} abs(%[[B]])
// CHECK: %[[NEG:.*]] = f32[4,5]{1,0} negate(%[[ABS]])
// CHECK: ROOT {{.*}} = f32[5,4]{0,1} bitcast(%[[NEG]])
)");
}

TEST_F(LayoutNormalizationTest, NoBitcastsInMainThreadAsyncBarrierComputation) {
  const char* hlo = R"(
HloModule module

barrier_comp {
  p = (f32[5,4]{0,1}) parameter(0)
  gte = f32[5,4]{0,1} get-tuple-element(p), index=0
  ROOT t = (f32[5,4]{0,1}) tuple(gte)
}

ENTRY main {
  p0 = f32[5,4]{0,1} parameter(0)
  t = (f32[5,4]{0,1}) tuple(p0)
  start = (((f32[5,4]{0,1})), (f32[5,4]{0,1}), s32[]) async-start(t), calls=barrier_comp
  ROOT done = (f32[5,4]{0,1}) async-done(start)
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: barrier_comp
// CHECK-NEXT: parameter(0)
// CHECK-NEXT: get-tuple-element(
// CHECK-NEXT: ROOT {{.*}} tuple(
// CHECK: ENTRY
// CHECK: f32[4,5]{1,0} bitcast(
)");
}

TEST_F(LayoutNormalizationTest, CudnnConvForward) {
  const char* hlo = R"(
HloModule TestModule

ENTRY TestComputation {
  param_0 = f32[2,128,1,378]{3,2,1,0} parameter(0)
  param_1 = f32[1,5,128,128]{1,0,2,3} parameter(1)
  ROOT custom-call.1 = (f32[2,128,1,378]{3,2,1,0}, u8[0]{0}) custom-call(param_0, param_1), window={size=1x5 pad=0_0x2_2}, dim_labels=bf01_01io->bf01, custom_call_target="__cudnn$convForward", backend_config={"cudnn_conv_backend_config":{"conv_result_scale":1}}
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: %[[P0:.*]] = f32[2,128,1,378]{3,2,1,0} parameter(0)
// CHECK: %[[BC0:.*]] = f32[2,128,1,378]{3,2,1,0} bitcast(%[[P0]])
// CHECK: %[[P1:.*]] = f32[1,5,128,128]{1,0,2,3} parameter(1)
// CHECK: %[[BC1:.*]] = f32[128,128,1,5]{3,2,1,0} bitcast({{.*}})
// CHECK: %[[CONV:.*]] = (f32[2,128,1,378]{3,2,1,0}, u8[0]{0}) custom-call(%[[BC0]], {{.*}}), window={size=1x5 pad=0_0x2_2}, dim_labels=bf01_oi01->bf01, custom_call_target="__cudnn$convForward", backend_config={"cudnn_conv_backend_config":{"conv_result_scale":1}}
// CHECK: %[[GTE0:.*]] = f32[2,128,1,378]{3,2,1,0} get-tuple-element(%[[CONV]]), index=0
// CHECK: %[[OUT0:.*]] = f32[2,128,1,378]{3,2,1,0} bitcast(%[[GTE0]])
// CHECK: %[[GTE1:.*]] = u8[0]{0} get-tuple-element(%[[CONV]]), index=1
// CHECK: %[[OUT1:.*]] = u8[0]{0} bitcast(%[[GTE1]])
// CHECK: ROOT {{.*}} = (f32[2,128,1,378]{3,2,1,0}, u8[0]{0}) tuple(%[[OUT0]], %[[OUT1]])
)");
}

TEST_F(LayoutNormalizationTest, CudnnConvBackwardInput) {
  const char* hlo = R"(
HloModule TestModule

ENTRY TestComputation {
  param_0 = f32[1,20,257]{1,2,0} parameter(0)
  param_1 = f32[31,257,136]{0,2,1} parameter(1)
  ROOT custom-call.1 = (f32[1,23,136]{1,2,0}, u8[0]{0}) custom-call(param_0, param_1), window={size=31 stride=2 pad=23_23}, dim_labels=b0f_0oi->b0f, custom_call_target="__cudnn$convBackwardInput", backend_config={"cudnn_conv_backend_config":{"conv_result_scale":1}}
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: %[[P0:.*]] = f32[1,20,257]{1,2,0} parameter(0)
// CHECK: %[[BC0:.*]] = f32[1,257,20]{2,1,0} bitcast(%[[P0]])
// CHECK: %[[P1:.*]] = f32[31,257,136]{0,2,1} parameter(1)
// CHECK: %[[BC1:.*]] = f32[257,136,31]{2,1,0} bitcast(%[[P1]])
// CHECK: %[[CONV:.*]] = (f32[1,136,23]{2,1,0}, u8[0]{0}) custom-call({{.*}}, {{.*}}), window={size=31 stride=2 pad=23_23}, dim_labels=bf0_oi0->bf0, custom_call_target="__cudnn$convBackwardInput"
// CHECK: %[[GTE0:.*]] = f32[1,136,23]{2,1,0} get-tuple-element(%[[CONV]]), index=0
// CHECK: %[[OUT0:.*]] = f32[1,23,136]{1,2,0} bitcast(%[[GTE0]])
// CHECK: %[[GTE1:.*]] = u8[0]{0} get-tuple-element(%[[CONV]]), index=1
// CHECK: %[[OUT1:.*]] = u8[0]{0} bitcast(%[[GTE1]])
// CHECK: ROOT {{.*}} = (f32[1,23,136]{1,2,0}, u8[0]{0}) tuple(%[[OUT0]], %[[OUT1]])
)");
}

TEST_F(LayoutNormalizationTest, CudnnConvBackwardFilter) {
  const char* hlo = R"(
HloModule TestModule

ENTRY TestComputation {
  param_0 = f32[2,5,7,16]{1,2,3,0} parameter(0)
  param_1 = f32[2,5,7,32]{1,2,3,0} parameter(1)
  ROOT custom-call.1 = (f32[3,3,16,32]{1,0,2,3}, u8[0]{0}) custom-call(param_0, param_1), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f, custom_call_target="__cudnn$convBackwardFilter", backend_config={"cudnn_conv_backend_config":{"conv_result_scale":1}}
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: %[[P0:.*]] = f32[2,5,7,16]{1,2,3,0} parameter(0)
// CHECK: %[[BC0:.*]] = f32[2,16,7,5]{3,2,1,0} bitcast(%[[P0]])
// CHECK: %[[P1:.*]] = f32[2,5,7,32]{1,2,3,0} parameter(1)
// CHECK: %[[BC1:.*]] = f32[2,32,7,5]{3,2,1,0} bitcast(%[[P1]])
// CHECK: %[[CONV:.*]] = (f32[32,16,3,3]{3,2,1,0}, u8[0]{0}) custom-call({{.*}}, {{.*}}), window={size=3x3 pad=1_1x1_1}, dim_labels=bf10_oi01->bf10, custom_call_target="__cudnn$convBackwardFilter"
// CHECK: %[[GTE0:.*]] = f32[32,16,3,3]{3,2,1,0} get-tuple-element(%[[CONV]]), index=0
// CHECK: %[[OUT0:.*]] = f32[3,3,16,32]{1,0,2,3} bitcast(%[[GTE0]])
// CHECK: %[[GTE1:.*]] = u8[0]{0} get-tuple-element(%[[CONV]]), index=1
// CHECK: %[[OUT1:.*]] = u8[0]{0} bitcast(%[[GTE1]])
// CHECK: ROOT {{.*}} = (f32[3,3,16,32]{1,0,2,3}, u8[0]{0}) tuple(%[[OUT0]], %[[OUT1]])
)");
}

TEST_F(LayoutNormalizationTest, CudnnConvBiasActivationForward3D) {
  const char* hlo = R"(
HloModule TestModule

ENTRY TestComputation {
  p0 = f32[8,4,5,5,1]{3,2,1,4,0} parameter(0)
  p1 = f32[3,3,3,1,32]{2,1,0,3,4} parameter(1)
  bias = f32[32]{0} parameter(2)
  ROOT conv = (f32[8,4,5,5,32]{3,2,1,4,0}, u8[0]{0}) custom-call(p0, p1, bias), window={size=3x3x3 pad=1_1x1_1x1_1}, dim_labels=b012f_012io->b012f, custom_call_target="__cudnn$convBiasActivationForward", backend_config={"cudnn_conv_backend_config":{"activation_mode":"kRelu","conv_result_scale":1}}
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: %[[P0:.*]] = f32[8,4,5,5,1]{3,2,1,4,0} parameter(0)
// CHECK: %[[BC0:.*]] = f32[8,1,4,5,5]{4,3,2,1,0} bitcast(%[[P0]])
// CHECK: %[[P1:.*]] = f32[3,3,3,1,32]{2,1,0,3,4} parameter(1)
// CHECK: %[[BC1:.*]] = f32[32,1,3,3,3]{4,3,2,1,0} bitcast(%[[P1]])
// CHECK: %[[BIAS:.*]] = f32[32]{0} parameter(2)
// CHECK: %[[BC2:.*]] = f32[32]{0} bitcast(%[[BIAS]])
// CHECK: %[[CONV:.*]] = (f32[8,32,4,5,5]{4,3,2,1,0}, u8[0]{0}) custom-call({{.*}}, {{.*}}, %[[BC2]]), window={size=3x3x3 pad=1_1x1_1x1_1}, dim_labels=bf012_oi012->bf012, custom_call_target="__cudnn$convBiasActivationForward", backend_config={"cudnn_conv_backend_config":{"activation_mode":"kRelu","conv_result_scale":1}}
// CHECK: %[[GTE0:.*]] = f32[8,32,4,5,5]{4,3,2,1,0} get-tuple-element(%[[CONV]]), index=0
// CHECK: %[[OUT0:.*]] = f32[8,4,5,5,32]{3,2,1,4,0} bitcast(%[[GTE0]])
// CHECK: %[[GTE1:.*]] = u8[0]{0} get-tuple-element(%[[CONV]]), index=1
// CHECK: %[[OUT1:.*]] = u8[0]{0} bitcast(%[[GTE1]])
// CHECK: ROOT {{.*}} = (f32[8,4,5,5,32]{3,2,1,4,0}, u8[0]{0}) tuple(%[[OUT0]], %[[OUT1]])
)");
}

TEST_F(LayoutNormalizationTest, CudnnConvForwardGraphFp8) {
  const char* hlo = R"(
HloModule Test

ENTRY Test {
  input.1 = f8e4m3fn[2,1,378,128]{3,2,1,0} parameter(0)
  filter.1 = f8e4m3fn[128,1,5,128]{1,0,2,3} parameter(1)
  input_scale.1 = f32[] parameter(2)
  filter_scale.1 = f32[] parameter(3)
  z_scale.1 = f32[] parameter(4)
  ROOT cudnn-conv = (f8e4m3fn[2,1,378,128]{3,2,1,0}, f32[], u8[0]{0}) custom-call(input.1, filter.1, input_scale.1, filter_scale.1, z_scale.1), window={size=1x5 pad=0_0x2_2}, dim_labels=b01f_o01i->b01f, custom_call_target="__cudnn$convForwardGraph", backend_config={"cudnn_conv_backend_config":{"conv_result_scale":1,"serialized_graph":"28:[f32]conv();30:[f32]scale(28);32:[f32]scale(30);16:[f8e4m3fn]scale(32);25:[f32]amax(32);"}}
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: %[[FILTER:.*]] = f8e4m3fn[128,1,5,128]{1,0,2,3} parameter(1)
// CHECK: %[[BC_FILTER:.*]] = f8e4m3fn[128,5,128,1]{3,2,1,0} bitcast(%[[FILTER]])
// CHECK: %[[CONV:.*]] = (f8e4m3fn[2,1,378,128]{3,2,1,0}, f32[], u8[0]{0}) custom-call({{.*}}, {{.*}}, {{.*}}, {{.*}}, {{.*}}), window={size=1x5 pad=0_0x2_2}, dim_labels=b01f_i1o0->b01f, custom_call_target="__cudnn$convForwardGraph"
// CHECK: %[[GTE0:.*]] = f8e4m3fn[2,1,378,128]{3,2,1,0} get-tuple-element(%[[CONV]]), index=0
// CHECK: %[[OUT0:.*]] = f8e4m3fn[2,1,378,128]{3,2,1,0} bitcast(%[[GTE0]])
// CHECK: %[[GTE1:.*]] = f32[] get-tuple-element(%[[CONV]]), index=1
// CHECK: %[[OUT1:.*]] = f32[] bitcast(%[[GTE1]])
// CHECK: %[[GTE2:.*]] = u8[0]{0} get-tuple-element(%[[CONV]]), index=2
// CHECK: %[[OUT2:.*]] = u8[0]{0} bitcast(%[[GTE2]])
// CHECK: ROOT {{.*}} = (f8e4m3fn[2,1,378,128]{3,2,1,0}, f32[], u8[0]{0}) tuple(%[[OUT0]], %[[OUT1]], %[[OUT2]])
)");
}

TEST_F(LayoutNormalizationTest, CudnnConvNonTupleOutput) {
  const char* hlo = R"(
HloModule TestModule

ENTRY TestComputation {
  p0 = f32[2,3,3,1]{1,2,3,0} parameter(0)
  p1 = f32[1,1,1,32]{3,2,1,0} parameter(1)
  ROOT conv = f32[2,3,3,32]{1,2,3,0} custom-call(p0, p1), window={size=1x1}, dim_labels=b01f_01io->b01f, custom_call_target="__cudnn$convForward"
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: %[[P0:.*]] = f32[2,3,3,1]{1,2,3,0} parameter(0)
// CHECK: %[[BC0:.*]] = f32[2,1,3,3]{3,2,1,0} bitcast(%[[P0]])
// CHECK: %[[P1:.*]] = f32[1,1,1,32]{3,2,1,0} parameter(1)
// CHECK: %[[BC1:.*]] = f32[1,1,1,32]{3,2,1,0} bitcast(%[[P1]])
// CHECK: %[[CONV:.*]] = f32[2,32,3,3]{3,2,1,0} custom-call({{.*}}, %[[BC1]]), window={size=1x1}, dim_labels=bf10_01io->bf10, custom_call_target="__cudnn$convForward"
// CHECK: ROOT {{.*}} = f32[2,3,3,32]{1,2,3,0} bitcast(%[[CONV]])
)");
}

TEST_F(LayoutNormalizationTest, CudnnConvAlreadyNormalized) {
  const char* hlo = R"(
HloModule TestModule

ENTRY TestComputation {
  param_0 = f32[2,128,1,378]{3,2,1,0} parameter(0)
  param_1 = f32[128,128,1,5]{3,2,1,0} parameter(1)
  ROOT custom-call.1 = (f32[2,128,1,378]{3,2,1,0}, u8[0]{0}) custom-call(param_0, param_1), window={size=1x5 pad=0_0x2_2}, dim_labels=bf01_oi01->bf01, custom_call_target="__cudnn$convForward", backend_config={"cudnn_conv_backend_config":{"conv_result_scale":1}}
}
)";
  CheckLayoutNormalization(hlo, std::nullopt);
}

TEST_F(LayoutNormalizationTest, NonCudnnCustomCallFallsBackToDefault) {
  const char* hlo = R"(
HloModule TestModule

ENTRY TestComputation {
  p0 = f32[5,4]{0,1} parameter(0)
  cc = f32[5,4]{0,1} custom-call(p0), custom_call_target="foo"
  ROOT o = f32[5,4]{0,1} abs(cc)
}
)";
  CheckLayoutNormalization(hlo, R"(
// CHECK: %[[P0:.*]] = f32[5,4]{0,1} parameter(0)
// CHECK: %[[CC:.*]] = f32[5,4]{0,1} custom-call({{.*}}), custom_call_target="foo"
// CHECK: %[[BC:.*]] = f32[4,5]{1,0} bitcast(%[[CC]])
// CHECK: %[[ABS:.*]] = f32[4,5]{1,0} abs(%[[BC]])
// CHECK: ROOT {{.*}} = f32[5,4]{0,1} bitcast(%[[ABS]])
)");
}

TEST_F(LayoutNormalizationTest, VerifierRejectsLayoutChangingCopyInEntry) {
  constexpr absl::string_view kHloText = R"hlo(
    HloModule layout_changing_copy

    ENTRY main {
      p = f32[4,8]{1,0} parameter(0)
      ROOT c = f32[4,8]{0,1} copy(p)
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHloText));
  HloVerifier verifier(EnableGPULayoutChecks(HloVerifierOpts{}));
  EXPECT_THAT(verifier.Run(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Instruction shouldn't change layouts")));
}

TEST_F(LayoutNormalizationTest, VerifierRejectsLayoutChangingCopyInFusion) {
  constexpr absl::string_view kHloText = R"hlo(
    HloModule layout_changing_copy_in_fusion

    fused_comp {
      p = f32[4,8]{1,0} parameter(0)
      ROOT c = f32[4,8]{0,1} copy(p)
    }

    ENTRY main {
      p = f32[4,8]{1,0} parameter(0)
      ROOT f = f32[4,8]{0,1} fusion(p), kind=kLoop, calls=fused_comp
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHloText));
  HloVerifier verifier(EnableGPULayoutChecks(HloVerifierOpts{}));
  EXPECT_THAT(verifier.Run(module.get()),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Instruction shouldn't change layouts")));
}

TEST_F(LayoutNormalizationTest,
       VerifierAllowsLayoutPreservingAndMemorySpaceCopies) {
  constexpr absl::string_view kHloText = R"hlo(
    HloModule valid_copies

    ENTRY main {
      p = f32[4,8]{1,0} parameter(0)
      c0 = f32[4,8]{1,0} copy(p)
      c1 = f32[4,8]{1,0:S(5)} copy(c0)
      c2 = f32[4,8]{1,0} copy(c1)
      c3 = f32[4,8]{1,0:S(1)} copy(c2)
      c4 = f32[4,8]{1,0} copy(c3)
      c5 = f32[4,8]{1,0:S(7)} copy(c4)
      ROOT c6 = f32[4,8]{1,0} copy(c5)
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHloText));
  HloVerifier verifier(EnableGPULayoutChecks(HloVerifierOpts{}));
  EXPECT_THAT(verifier.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(LayoutNormalizationTest,
       VerifierAllowsLayoutChangingCopyInRestrictedAsyncComputation) {
  constexpr absl::string_view kHloText = R"hlo(
    HloModule async_copy

    async_copy_comp {
      p = f32[4,8]{1,0} parameter(0)
      ROOT c = f32[4,8]{0,1} copy(p)
    }

    ENTRY main {
      p = f32[4,8]{1,0} parameter(0)
      start = ((f32[4,8]{1,0}), f32[4,8]{0,1}) async-start(p),
        calls=async_copy_comp
      ROOT done = f32[4,8]{0,1} async-done(start)
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnUnverifiedModule(kHloText));
  HloVerifier verifier(EnableGPULayoutChecks(HloVerifierOpts{}));
  EXPECT_THAT(verifier.Run(module.get()), IsOkAndHolds(false));
}

}  // namespace
}  // namespace xla::gpu
