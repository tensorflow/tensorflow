/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/sanitize_constant_names.h"

#include <cstdint>
#include <memory>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/literal_util.h"
#include "xla/service/pattern_matcher.h"

namespace xla {
namespace gpu {
namespace {

namespace m = ::xla::match;
using SanitizeConstantNamesTest = HloHardwareIndependentTestBase;

TEST_F(SanitizeConstantNamesTest, InstructionNameWithHyphenSanitized) {
  const char* const kHloString = R"(
    HloModule HyphenInInstructionName
      ENTRY kernelEntry {
        ROOT equal-to = s32[2]{0} constant({42, 73})
    })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloString));

  EXPECT_TRUE(SanitizeConstantNames().Run(module.get()).value());
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->name(), "equal_to");
}

TEST_F(SanitizeConstantNamesTest, InstructionNameWithDotSanitized) {
  const char* const kHloString = R"(
    HloModule HyphenInInstructionName
      ENTRY kernelEntry {
        ROOT equal.to = s32[2]{0} constant({42, 73})
    })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloString));

  EXPECT_TRUE(SanitizeConstantNames().Run(module.get()).value());
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->name(), "equal_to");
}

TEST_F(SanitizeConstantNamesTest, NewInstructionNameRegisteredWithModule) {
  const char* const kHloString = R"(
    HloModule HyphenInInstructionName
      ENTRY kernelEntry {
        ROOT equal.to = s32[2]{0} constant({42, 73})
    })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloString));

  EXPECT_TRUE(SanitizeConstantNames().Run(module.get()).value());
  HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->name(), "equal_to");

  auto constant_instr =
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(1));
  constant_instr->SetAndSanitizeName("equal_to");
  module->entry_computation()->AddInstruction(std::move(constant_instr));

  EXPECT_THAT(FindInstruction(module.get(), "equal_to.1"),
              GmockMatch(m::Constant()));
}

TEST_F(SanitizeConstantNamesTest, BufferSanitizedNameCollisionResolved) {
  const char* const kHloString = R"(
    HloModule BufferSanitizedName
      ENTRY kernelEntry {
      equal.to = s32[2]{0} constant({42, 73})
      equal-to = s32[2]{0} constant({67, 3})
      ROOT equal_to = s32[2]{0} add(equal.to, equal-to)
    })";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloString));

  EXPECT_TRUE(SanitizeConstantNames().Run(module.get()).value());
  EXPECT_THAT(FindInstruction(module.get(), "equal_to_1"),
              GmockMatch(m::Constant()));
  EXPECT_THAT(FindInstruction(module.get(), "equal_to_2"),
              GmockMatch(m::Constant()));
}

TEST_F(SanitizeConstantNamesTest, IgnoresExecutionThreadFilter) {
  constexpr absl::string_view kHloText = R"(
    HloModule m

      parallel {
        ROOT c.1 = f32[] constant(41)
      }

      ENTRY main {
        ROOT c = f32[] constant(42)
      }
  )";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloText));

  HloComputation* parallel = module->GetComputationWithName("parallel");
  ASSERT_NE(parallel, nullptr);
  parallel->SetExecutionThread(HloInstruction::kParallelExecutionThread);

  SanitizeConstantNames pass;
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      pass.Run(module.get(), {HloInstruction::kMainExecutionThread}));

  EXPECT_TRUE(changed);
  EXPECT_EQ(parallel->root_instruction()->name(), "c_1");
}

}  // namespace
}  // namespace gpu
}  // namespace xla
