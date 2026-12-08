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

#include "xla/hlo/transforms/simplifiers/copy_to_transpose_rewriter.h"

#include <optional>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"

namespace xla {
namespace {

class CopyToTransposeRewriterTest : public HloHardwareIndependentTestBase {
 public:
  void CheckRewrite(absl::string_view hlo,
                    std::optional<absl::string_view> expected) {
    RunAndFilecheckHloRewrite(hlo, CopyToTransposeRewriter{}, expected);
  }
};

TEST_F(CopyToTransposeRewriterTest, CopyFromDescendingLayout) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p = f32[3,4,5]{2,1,0} parameter(0)
  ROOT copy = f32[3,4,5]{0,1,2} copy(p)
}
)";

  CheckRewrite(kHlo, R"(
// CHECK: [[p:%[^ ]+]] = f32[3,4,5]{2,1,0} parameter(0)
// CHECK: [[transpose:%[^ ]+]] = f32[5,4,3]{2,1,0} transpose([[p]]), dimensions={2,1,0}
// CHECK: ROOT {{.*}} = f32[3,4,5]{0,1,2} bitcast([[transpose]])
// CHECK-NOT: copy(
)");
}

TEST_F(CopyToTransposeRewriterTest, CopyBetweenNonDescendingLayouts) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p = f32[3,4,5]{0,1,2} parameter(0)
  ROOT copy = f32[3,4,5]{1,0,2} copy(p)
}
)";

  CheckRewrite(kHlo, R"(
// CHECK: [[p:%[^ ]+]] = f32[3,4,5]{0,1,2} parameter(0)
// CHECK: [[transpose:%[^ ]+]] = f32[4,3,5]{0,1,2} transpose([[p]]), dimensions={1,0,2}
// CHECK: ROOT {{.*}} = f32[3,4,5]{1,0,2} bitcast([[transpose]])
// CHECK-NOT: copy(
)");
}

TEST_F(CopyToTransposeRewriterTest, CopyWithUsers) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p = f32[3,4]{1,0} parameter(0)
  copy = f32[3,4]{0,1} copy(p)
  ROOT abs = f32[3,4]{0,1} abs(copy)
}
)";

  CheckRewrite(kHlo, R"(
// CHECK: [[p:%[^ ]+]] = f32[3,4]{1,0} parameter(0)
// CHECK: [[transpose:%[^ ]+]] = f32[4,3]{1,0} transpose([[p]]), dimensions={1,0}
// CHECK: [[bitcast:%[^ ]+]] = f32[3,4]{0,1} bitcast([[transpose]])
// CHECK: ROOT {{.*}} = f32[3,4]{0,1} abs([[bitcast]])
)");
}

TEST_F(CopyToTransposeRewriterTest, CopyWithDegenerateDimensions) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p = f32[3,1,4,1,5]{4,3,2,1,0} parameter(0)
  ROOT copy = f32[3,1,4,1,5]{0,1,2,3,4} copy(p)
}
)";

  CheckRewrite(kHlo, R"(
// CHECK: [[p:%[^ ]+]] = f32[3,1,4,1,5]{4,3,2,1,0} parameter(0)
// CHECK: [[transpose:%[^ ]+]] = f32[5,1,4,1,3]{4,3,2,1,0} transpose([[p]]), dimensions={4,3,2,1,0}
// CHECK: ROOT {{.*}} = f32[3,1,4,1,5]{0,1,2,3,4} bitcast([[transpose]])
)");
}

TEST_F(CopyToTransposeRewriterTest, CopyToDescendingLayout) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p = f32[3,4,5]{0,1,2} parameter(0)
  ROOT copy = f32[3,4,5]{2,1,0} copy(p)
}
)";

  CheckRewrite(kHlo, R"(
// CHECK: [[p:%[^ ]+]] = f32[3,4,5]{0,1,2} parameter(0)
// CHECK: [[transpose:%[^ ]+]] = f32[5,4,3]{0,1,2} transpose([[p]]), dimensions={2,1,0}
// CHECK: ROOT {{.*}} = f32[3,4,5]{2,1,0} bitcast([[transpose]])
// CHECK-NOT: copy(
)");
}

TEST_F(CopyToTransposeRewriterTest,
       CopyOnlyMovingDegenerateDimsBecomesBitcast) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p = f32[1,1,2,2]{1,3,2,0} parameter(0)
  ROOT copy = f32[1,1,2,2]{3,2,1,0} copy(p)
}
)";

  CheckRewrite(kHlo, R"(
// CHECK: [[p:%[^ ]+]] = f32[1,1,2,2]{1,3,2,0} parameter(0)
// CHECK: ROOT {{.*}} = f32[1,1,2,2]{3,2,1,0} bitcast([[p]])
// CHECK-NOT: transpose(
// CHECK-NOT: copy(
)");
}

TEST_F(CopyToTransposeRewriterTest, CopyWithDynamicDimension) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p = f32[<=3,4]{1,0} parameter(0)
  ROOT copy = f32[<=3,4]{0,1} copy(p)
}
)";

  CheckRewrite(kHlo, R"(
// CHECK: [[p:%[^ ]+]] = f32[<=3,4]{1,0} parameter(0)
// CHECK: [[transpose:%[^ ]+]] = f32[4,<=3]{1,0} transpose([[p]]), dimensions={1,0}
// CHECK: ROOT {{.*}} = f32[<=3,4]{0,1} bitcast([[transpose]])
// CHECK-NOT: copy(
)");
}

TEST_F(CopyToTransposeRewriterTest, ControlDepsOnBitcastCopyArePreserved) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p = f32[1,1,2,2]{1,3,2,0} parameter(0)
  ctrl_pred = f32[1,1,2,2]{1,3,2,0} abs(p)
  copy = f32[1,1,2,2]{3,2,1,0} copy(p), control-predecessors={ctrl_pred}
  ctrl_succ = f32[1,1,2,2]{1,3,2,0} negate(ctrl_pred), control-predecessors={copy}
  ROOT out = (f32[1,1,2,2]{3,2,1,0}, f32[1,1,2,2]{1,3,2,0}) tuple(copy, ctrl_succ)
}
)";

  CheckRewrite(kHlo, R"(
// CHECK: [[p:%[^ ]+]] = f32[1,1,2,2]{1,3,2,0} parameter(0)
// CHECK: [[pred:%[^ ]+]] = f32[1,1,2,2]{1,3,2,0} abs([[p]])
// CHECK: [[bitcast:%[^ ]+]] = f32[1,1,2,2]{3,2,1,0} bitcast([[p]]), control-predecessors={[[pred]]}
// CHECK: [[succ:%[^ ]+]] = f32[1,1,2,2]{1,3,2,0} negate([[pred]]), control-predecessors={[[bitcast]]}
// CHECK-NOT: transpose(
// CHECK-NOT: copy(
)");
}

TEST_F(CopyToTransposeRewriterTest, ControlDepsOnTransposeCopyArePreserved) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p = f32[3,4]{1,0} parameter(0)
  ctrl_pred = f32[3,4]{1,0} abs(p)
  copy = f32[3,4]{0,1} copy(p), control-predecessors={ctrl_pred}
  ctrl_succ = f32[3,4]{1,0} negate(ctrl_pred), control-predecessors={copy}
  ROOT out = (f32[3,4]{0,1}, f32[3,4]{1,0}) tuple(copy, ctrl_succ)
}
)";

  CheckRewrite(kHlo, R"(
// CHECK: [[p:%[^ ]+]] = f32[3,4]{1,0} parameter(0)
// CHECK: [[pred:%[^ ]+]] = f32[3,4]{1,0} abs([[p]])
// CHECK: [[transpose:%[^ ]+]] = f32[4,3]{1,0} transpose([[p]]), dimensions={1,0}, control-predecessors={[[pred]]}
// CHECK: [[bitcast:%[^ ]+]] = f32[3,4]{0,1} bitcast([[transpose]])
// CHECK: [[succ:%[^ ]+]] = f32[3,4]{1,0} negate([[pred]]), control-predecessors={[[bitcast]]}
// CHECK-NOT: copy(
)");
}

TEST_F(CopyToTransposeRewriterTest, CopyKeepingLayoutIsKept) {
  constexpr absl::string_view kHlo = R"(
HloModule module

ENTRY main {
  p = f32[3,4,5]{0,1,2} parameter(0)
  ROOT copy = f32[3,4,5]{0,1,2} copy(p)
}
)";

  CheckRewrite(kHlo, /*expected=*/std::nullopt);
}

}  // namespace
}  // namespace xla
