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

#include "xla/hlo/parallel/hlo_parallel_utils.h"

#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"

namespace xla::parallel {
namespace {

using HloParallelUtilsTest = HloHardwareIndependentTestBase;

TEST_F(HloParallelUtilsTest, XlaLatePredicatesDistinguishLateFromOtherOps) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule predicates_test

late_callee {
  p0 = f32[8,8]{1,0} parameter(0)
  ROOT out = f32[8,8]{1,0} negate(p0)
}

early_callee {
  p0 = f32[8,8]{1,0} parameter(0)
  ROOT out = f32[8,8]{1,0} abs(p0)
}

false_callee {
  p0 = f32[8,8]{1,0} parameter(0)
  ROOT out = f32[8,8]{1,0} exponential(p0)
}

plain_callee {
  p0 = f32[8,8]{1,0} parameter(0)
  ROOT out = f32[8,8]{1,0} tanh(p0)
}

ENTRY main {
  x = f32[8,8]{1,0} parameter(0)
  c_late = f32[8,8]{1,0} call(x), to_apply=late_callee, frontend_attributes={inlineable="xla_late"}
  c_early = f32[8,8]{1,0} call(c_late), to_apply=early_callee, frontend_attributes={inlineable="xla_early"}
  c_false = f32[8,8]{1,0} call(c_early), to_apply=false_callee, frontend_attributes={inlineable="false"}
  c_plain = f32[8,8]{1,0} call(c_false), to_apply=plain_callee
  non_call = f32[8,8]{1,0} negate(c_plain), frontend_attributes={inlineable="xla_late"}
  ROOT res = f32[8,8]{1,0} add(c_late, non_call)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  const HloInstruction* c_late =
      module->entry_computation()->GetInstructionWithName("c_late");
  const HloInstruction* c_early =
      module->entry_computation()->GetInstructionWithName("c_early");
  const HloInstruction* c_false =
      module->entry_computation()->GetInstructionWithName("c_false");
  const HloInstruction* c_plain =
      module->entry_computation()->GetInstructionWithName("c_plain");
  const HloInstruction* non_call =
      module->entry_computation()->GetInstructionWithName("non_call");

  EXPECT_EQ(c_early->get_frontend_attribute(kInlineableAttr),
            kXlaEarlyInlinePolicy);
  EXPECT_TRUE(HasXlaLateInlineableAttr(c_late));
  EXPECT_FALSE(HasXlaLateInlineableAttr(c_early));
  EXPECT_FALSE(HasXlaLateInlineableAttr(c_false));
  EXPECT_FALSE(HasXlaLateInlineableAttr(c_plain));
  EXPECT_TRUE(HasXlaLateInlineableAttr(non_call));

  EXPECT_TRUE(IsXlaLateCall(c_late));
  EXPECT_FALSE(IsXlaLateCall(c_early));
  EXPECT_FALSE(IsXlaLateCall(c_false));
  EXPECT_FALSE(IsXlaLateCall(c_plain));
  EXPECT_FALSE(IsXlaLateCall(non_call));
}

}  // namespace
}  // namespace xla::parallel
