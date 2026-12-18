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
#include "xla/hlo/transforms/strip_memory_placement_annotations.h"

#include <memory>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_original_value.h"
#include "xla/hlo/ir/hlo_sharding.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

using StripMemoryPlacementAnnotationsTest = HloHardwareIndependentTestBase;

TEST_F(StripMemoryPlacementAnnotationsTest, StripAnnotateDevicePlacement) {
  const std::string hlo_string = R"(
HloModule main

ENTRY main {
  p0 = f32[4]{0} parameter(0)
  annotate = f32[4]{0} custom-call(p0), custom_call_target="annotate_device_placement"
  ROOT add = f32[4]{0} add(annotate, annotate)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  StripMemoryPlacementAnnotations pass;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, pass.Run(module.get()));
  EXPECT_TRUE(changed);

  // Verify custom-call is gone and add uses parameter p0 directly.
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kParameter);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kParameter);
}

TEST_F(StripMemoryPlacementAnnotationsTest, StripMoveToHostAndDevice) {
  const std::string hlo_string = R"(
HloModule main

ENTRY main {
  p0 = f32[4]{0} parameter(0)
  to_host = f32[4]{0} custom-call(p0), custom_call_target="MoveToHost"
  to_device = f32[4]{0} custom-call(to_host), custom_call_target="MoveToDevice"
  ROOT add = f32[4]{0} add(to_device, to_device)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  StripMemoryPlacementAnnotations pass;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, pass.Run(module.get()));
  EXPECT_TRUE(changed);

  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kParameter);
  EXPECT_EQ(root->operand(1)->opcode(), HloOpcode::kParameter);
}

TEST_F(StripMemoryPlacementAnnotationsTest, NoStripUnrelatedCustomCall) {
  const std::string hlo_string = R"(
HloModule main

ENTRY main {
  p0 = f32[4]{0} parameter(0)
  unrelated = f32[4]{0} custom-call(p0), custom_call_target="SomeUnrelatedTarget"
  ROOT add = f32[4]{0} add(unrelated, unrelated)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  StripMemoryPlacementAnnotations pass;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, pass.Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(StripMemoryPlacementAnnotationsTest, StripAnnotationAtRoot) {
  const std::string hlo_string = R"(
HloModule main

ENTRY main {
  p0 = f32[4]{0} parameter(0)
  ROOT annotate = f32[4]{0} custom-call(p0), custom_call_target="annotate_device_placement"
}
)";
  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  StripMemoryPlacementAnnotations pass;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, pass.Run(module.get()));
  EXPECT_TRUE(changed);

  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kParameter);
}

TEST_F(StripMemoryPlacementAnnotationsTest, EmitsCopyWhenShardingDiffers) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = f32[4]{0} parameter(0), sharding={mesh['x'=2], [{'x'}]}
  %annotate = f32[4]{0} custom-call(%p0),
    custom_call_target="annotate_device_placement",
    custom_call_has_side_effect=true,
    frontend_attributes={_xla_buffer_placement="device"},
    metadata={op_name="my_annotate"},
    origin={{"my_origin"}},
    sharding={mesh['x'=2], [{}]}
  ROOT %add = f32[4]{0} add(%annotate, %annotate)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();
  const HloSharding expected_param_sharding =
      entry->parameter_instruction(0)->sharding();
  const HloInstruction* annotate = FindInstruction(module.get(), "annotate");
  ASSERT_NE(annotate, nullptr);
  const HloSharding expected_annotate_sharding = annotate->sharding();
  ASSERT_NE(annotate->original_value(), nullptr);
  const std::shared_ptr<OriginalValue> expected_original_value =
      annotate->original_value();

  EXPECT_THAT(StripMemoryPlacementAnnotations().Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kAdd);
  const HloInstruction* copy = root->operand(0);
  EXPECT_EQ(root->operand(1), copy);
  ASSERT_EQ(copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(copy->operand(0), entry->parameter_instruction(0));
  ASSERT_TRUE(copy->has_sharding());
  EXPECT_EQ(copy->sharding(), expected_annotate_sharding);
  EXPECT_EQ(copy->metadata().op_name(), "my_annotate");
  ASSERT_NE(copy->original_value(), nullptr);
  EXPECT_EQ(*copy->original_value(), *expected_original_value);
  EXPECT_FALSE(copy->has_frontend_attributes());
  ASSERT_TRUE(entry->parameter_instruction(0)->has_sharding());
  EXPECT_EQ(entry->parameter_instruction(0)->sharding(),
            expected_param_sharding);
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       EmitsCopyWhenShardingDiffersAtRoot) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = f32[4]{0} parameter(0), sharding={mesh['x'=2], [{'x'}]}
  ROOT %annotate = f32[4]{0} custom-call(%p0),
    custom_call_target="annotate_device_placement",
    custom_call_has_side_effect=true,
    frontend_attributes={_xla_buffer_placement="device"},
    sharding={mesh['x'=2], [{}]}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();
  const HloSharding expected_param_sharding =
      entry->parameter_instruction(0)->sharding();
  const HloSharding expected_root_sharding =
      entry->root_instruction()->sharding();

  EXPECT_THAT(StripMemoryPlacementAnnotations().Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(root->operand(0), entry->parameter_instruction(0));
  ASSERT_TRUE(root->has_sharding());
  EXPECT_EQ(root->sharding(), expected_root_sharding);
  EXPECT_FALSE(root->has_frontend_attributes());
  ASSERT_TRUE(entry->parameter_instruction(0)->has_sharding());
  EXPECT_EQ(entry->parameter_instruction(0)->sharding(),
            expected_param_sharding);
}

TEST_F(StripMemoryPlacementAnnotationsTest, NoCopyWhenShardingMatches) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = f32[4]{0} parameter(0), sharding={mesh['x'=2], [{'x'}]}
  %to_host = f32[4]{0} custom-call(%p0), custom_call_target="MoveToHost",
    sharding={mesh['x'=2], [{'x'}]}
  %to_device = f32[4]{0} custom-call(%to_host),
    custom_call_target="MoveToDevice", sharding={mesh['x'=2], [{'x'}]}
  ROOT %add = f32[4]{0} add(%to_device, %to_device)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();
  const HloSharding expected_sharding =
      entry->parameter_instruction(0)->sharding();

  EXPECT_THAT(StripMemoryPlacementAnnotations().Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCopy), nullptr);
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(0), entry->parameter_instruction(0));
  EXPECT_EQ(root->operand(1), entry->parameter_instruction(0));
  ASSERT_TRUE(entry->parameter_instruction(0)->has_sharding());
  EXPECT_EQ(entry->parameter_instruction(0)->sharding(), expected_sharding);
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       PropagatesShardingToUnshardedOperand) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = f32[4]{0} parameter(0)
  %annotate = f32[4]{0} custom-call(%p0),
    custom_call_target="annotate_device_placement",
    sharding={mesh['x'=2], [{'x'}]}
  ROOT %add = f32[4]{0} add(%annotate, %annotate)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* annotate = FindInstruction(module.get(), "annotate");
  ASSERT_NE(annotate, nullptr);
  const HloSharding expected_sharding = annotate->sharding();

  EXPECT_THAT(StripMemoryPlacementAnnotations().Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCopy), nullptr);
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(0), entry->parameter_instruction(0));
  EXPECT_EQ(root->operand(1), entry->parameter_instruction(0));
  ASSERT_TRUE(entry->parameter_instruction(0)->has_sharding());
  EXPECT_EQ(entry->parameter_instruction(0)->sharding(), expected_sharding);
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       ForwardsShardedOperandWhenAnnotationIsUnsharded) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = f32[4]{0} parameter(0), sharding={mesh['x'=2], [{'x'}]}
  %annotate = f32[4]{0} custom-call(%p0),
    custom_call_target="annotate_device_placement"
  ROOT %add = f32[4]{0} add(%annotate, %annotate)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();
  ASSERT_TRUE(entry->parameter_instruction(0)->has_sharding());
  const HloSharding expected_sharding =
      entry->parameter_instruction(0)->sharding();

  EXPECT_THAT(StripMemoryPlacementAnnotations().Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCopy), nullptr);
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(0), entry->parameter_instruction(0));
  EXPECT_EQ(root->operand(1), entry->parameter_instruction(0));
  ASSERT_TRUE(entry->parameter_instruction(0)->has_sharding());
  EXPECT_EQ(entry->parameter_instruction(0)->sharding(), expected_sharding);
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       ReturnsErrorWhenShardingDiffersOnTupleOfArrays) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = (f32[4]{0}, f32[4]{0}) parameter(0),
    sharding={{mesh['x'=2], [{'x'}]}, {mesh['x'=2], [{'x'}]}}
  ROOT %annotate = (f32[4]{0}, f32[4]{0}) custom-call(%p0),
    custom_call_target="annotate_device_placement",
    sharding={{mesh['x'=2], [{}]}, {mesh['x'=2], [{}]}}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  EXPECT_THAT(
      StripMemoryPlacementAnnotations().Run(module.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("tuple shape cannot have a different sharding from "
                         "its operand")));
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       NoCopyWhenShardingDiffersOnOpaqueShape) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = opaque[] parameter(0), sharding={replicated}
  ROOT %annotate = opaque[] custom-call(%p0),
    custom_call_target="annotate_device_placement",
    sharding={maximal device=0}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  EXPECT_THAT(StripMemoryPlacementAnnotations().Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCopy), nullptr);
  const HloComputation* entry = module->entry_computation();
  EXPECT_EQ(entry->root_instruction(), entry->parameter_instruction(0));
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       NoCopyWhenShardingDiffersOnTokenShape) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = token[] parameter(0), sharding={replicated}
  ROOT %annotate = token[] custom-call(%p0),
    custom_call_target="annotate_device_placement",
    sharding={maximal device=0}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  EXPECT_THAT(StripMemoryPlacementAnnotations().Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCopy), nullptr);
  const HloComputation* entry = module->entry_computation();
  EXPECT_EQ(entry->root_instruction(), entry->parameter_instruction(0));
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       ReturnsErrorWhenShardingDiffersOnTupleContainingToken) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = (f32[4]{0}, token[]) parameter(0),
    sharding={{replicated}, {replicated}}
  ROOT %annotate = (f32[4]{0}, token[]) custom-call(%p0),
    custom_call_target="annotate_device_placement",
    sharding={{devices=[2]<=[2]}, {replicated}}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  EXPECT_THAT(
      StripMemoryPlacementAnnotations().Run(module.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("tuple shape cannot have a different sharding from "
                         "its operand")));
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       ReturnsErrorWhenShardingDiffersOnEmptyTuple) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = () parameter(0), sharding={{replicated}}
  ROOT %annotate = () custom-call(%p0),
    custom_call_target="annotate_device_placement",
    sharding={{maximal device=0}}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  EXPECT_THAT(
      StripMemoryPlacementAnnotations().Run(module.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("tuple shape cannot have a different sharding from "
                         "its operand")));
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       ReturnsErrorOnIncompatibleOperandShape) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = f32[4]{0} parameter(0)
  ROOT %annotate = f32[8]{0} custom-call(%p0),
    custom_call_target="annotate_device_placement"
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));

  EXPECT_THAT(
      StripMemoryPlacementAnnotations().Run(module.get()),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("Memory placement custom call shape must match "
                         "operand shape")));
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       PostPropagationEmitsCopyForShardedAnnotationOnUnshardedOperand) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = f32[4]{0} parameter(0)
  %annotate = f32[4]{0} custom-call(%p0),
    custom_call_target="annotate_device_placement",
    custom_call_has_side_effect=true,
    frontend_attributes={_xla_buffer_placement="device"},
    metadata={op_name="my_annotate"},
    origin={{"my_origin"}},
    sharding={mesh['x'=2], [{'x'}]}
  ROOT %add = f32[4]{0} add(%p0, %annotate)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* annotate = FindInstruction(module.get(), "annotate");
  ASSERT_NE(annotate, nullptr);
  const HloSharding expected_sharding = annotate->sharding();
  ASSERT_NE(annotate->original_value(), nullptr);
  const std::shared_ptr<OriginalValue> expected_original_value =
      annotate->original_value();

  EXPECT_THAT(StripMemoryPlacementAnnotations(
                  StripMemoryPlacementAnnotations::ShardingMode::
                      kPostShardingPropagation)
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  const HloInstruction* param = entry->parameter_instruction(0);
  EXPECT_FALSE(param->has_sharding());
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(0), param);
  const HloInstruction* copy = root->operand(1);
  ASSERT_EQ(copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(copy->operand(0), param);
  ASSERT_TRUE(copy->has_sharding());
  EXPECT_EQ(copy->sharding(), expected_sharding);
  EXPECT_EQ(copy->metadata().op_name(), "my_annotate");
  ASSERT_NE(copy->original_value(), nullptr);
  EXPECT_EQ(*copy->original_value(), *expected_original_value);
  EXPECT_FALSE(copy->has_frontend_attributes());
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       PostPropagationEmitsUnshardedCopyForUnshardedAnnotationOnShardedOp) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = f32[4]{0} parameter(0), sharding={mesh['x'=2], [{'x'}]}
  ROOT %annotate = f32[4]{0} custom-call(%p0),
    custom_call_target="annotate_device_placement",
    metadata={op_name="my_annotate"}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();
  const HloSharding expected_param_sharding =
      entry->parameter_instruction(0)->sharding();

  EXPECT_THAT(StripMemoryPlacementAnnotations(
                  StripMemoryPlacementAnnotations::ShardingMode::
                      kPostShardingPropagation)
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(root->operand(0), entry->parameter_instruction(0));
  EXPECT_FALSE(root->has_sharding());
  EXPECT_EQ(root->metadata().op_name(), "my_annotate");
  ASSERT_TRUE(entry->parameter_instruction(0)->has_sharding());
  EXPECT_EQ(entry->parameter_instruction(0)->sharding(),
            expected_param_sharding);
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       PostPropagationNoCopyWhenMatchingImplicitReplicated) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = f32[4]{0} parameter(0)
  %a0 = f32[4]{0} custom-call(%p0),
    custom_call_target="annotate_device_placement",
    sharding={mesh['x'=2], [{}]}
  %p1 = f32[4]{0} parameter(1), sharding={mesh['x'=2], [{}]}
  %a1 = f32[4]{0} custom-call(%p1),
    custom_call_target="annotate_device_placement"
  ROOT %add = f32[4]{0} add(%a0, %a1)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();

  EXPECT_THAT(StripMemoryPlacementAnnotations(
                  StripMemoryPlacementAnnotations::ShardingMode::
                      kPostShardingPropagation)
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCopy), nullptr);
  EXPECT_FALSE(entry->parameter_instruction(0)->has_sharding());
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(0), entry->parameter_instruction(0));
  EXPECT_EQ(root->operand(1), entry->parameter_instruction(1));
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       PostPropagationEmitsCopyForReplicatedAnnotationOnUnshardedGte) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %t = (f32[4]{0}, f32[4]{0}) parameter(0),
    sharding={{devices=[2]<=[2]}, {replicated}}
  %gte = f32[4]{0} get-tuple-element(%t), index=0
  ROOT %annotate = f32[4]{0} custom-call(%gte),
    custom_call_target="annotate_device_placement",
    sharding={replicated}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* gte = FindInstruction(module.get(), "gte");
  ASSERT_NE(gte, nullptr);
  const HloSharding expected_root_sharding =
      entry->root_instruction()->sharding();

  EXPECT_THAT(StripMemoryPlacementAnnotations(
                  StripMemoryPlacementAnnotations::ShardingMode::
                      kPostShardingPropagation)
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  EXPECT_FALSE(gte->has_sharding());
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(root->operand(0), gte);
  ASSERT_TRUE(root->has_sharding());
  EXPECT_EQ(root->sharding(), expected_root_sharding);
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       PostPropagationReturnsErrorForShardedTupleOnUnshardedOperand) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = (f32[4]{0}, f32[4]{0}) parameter(0)
  ROOT %annotate = (f32[4]{0}, f32[4]{0}) custom-call(%p0),
    custom_call_target="annotate_device_placement",
    sharding={{mesh['x'=2], [{'x'}]}, {mesh['x'=2], [{}]}}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();

  EXPECT_THAT(
      StripMemoryPlacementAnnotations(
          StripMemoryPlacementAnnotations::ShardingMode::
              kPostShardingPropagation)
          .Run(module.get()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("tuple shape cannot have a different sharding from "
                         "its operand")));
  EXPECT_FALSE(entry->parameter_instruction(0)->has_sharding());
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       PostPropagationBothUnshardedForwardsReplicatedAndCopiesGte) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = f32[4]{0} parameter(0)
  %a0 = f32[4]{0} custom-call(%p0),
    custom_call_target="annotate_device_placement"
  %t = (f32[4]{0}, f32[4]{0}) parameter(1),
    sharding={{devices=[2]<=[2]}, {replicated}}
  %gte = f32[4]{0} get-tuple-element(%t), index=0
  %a1 = f32[4]{0} custom-call(%gte),
    custom_call_target="annotate_device_placement"
  ROOT %add = f32[4]{0} add(%a0, %a1)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* gte = FindInstruction(module.get(), "gte");
  ASSERT_NE(gte, nullptr);

  EXPECT_THAT(StripMemoryPlacementAnnotations(
                  StripMemoryPlacementAnnotations::ShardingMode::
                      kPostShardingPropagation)
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  EXPECT_FALSE(entry->parameter_instruction(0)->has_sharding());
  EXPECT_FALSE(gte->has_sharding());
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(0), entry->parameter_instruction(0));
  const HloInstruction* copy = root->operand(1);
  ASSERT_EQ(copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(copy->operand(0), gte);
  EXPECT_FALSE(copy->has_sharding());
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       PostPropagationEmitsCopyForUnshardedRngAndReverse) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %zero = f32[] constant(0.0)
  %one = f32[] constant(1.0)
  %rng = f32[4]{0} rng(%zero, %one), distribution=rng_uniform
  %a_rng = f32[4]{0} custom-call(%rng),
    custom_call_target="annotate_device_placement",
    sharding={replicated}
  %p0 = f32[4]{0} parameter(0), sharding={devices=[2]<=[2]}
  %rev = f32[4]{0} reverse(%p0), dimensions={0}
  %a_rev = f32[4]{0} custom-call(%rev),
    custom_call_target="annotate_device_placement"
  ROOT %add = f32[4]{0} add(%a_rng, %a_rev)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* rng = FindInstruction(module.get(), "rng");
  const HloInstruction* rev = FindInstruction(module.get(), "rev");
  const HloInstruction* a_rng = FindInstruction(module.get(), "a_rng");
  ASSERT_NE(rng, nullptr);
  ASSERT_NE(rev, nullptr);
  ASSERT_NE(a_rng, nullptr);
  const HloSharding expected_rng_copy_sharding = a_rng->sharding();

  EXPECT_THAT(StripMemoryPlacementAnnotations(
                  StripMemoryPlacementAnnotations::ShardingMode::
                      kPostShardingPropagation)
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  EXPECT_FALSE(rng->has_sharding());
  EXPECT_FALSE(rev->has_sharding());
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kAdd);
  const HloInstruction* rng_copy = root->operand(0);
  ASSERT_EQ(rng_copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(rng_copy->operand(0), rng);
  ASSERT_TRUE(rng_copy->has_sharding());
  EXPECT_EQ(rng_copy->sharding(), expected_rng_copy_sharding);
  const HloInstruction* rev_copy = root->operand(1);
  ASSERT_EQ(rev_copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(rev_copy->operand(0), rev);
  EXPECT_FALSE(rev_copy->has_sharding());
}

TEST_F(StripMemoryPlacementAnnotationsTest,
       PostPropagationHandlesBothShardedMatchingAndDiffering) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main

ENTRY main {
  %p0 = f32[4]{0} parameter(0), sharding={mesh['x'=2], [{'x'}]}
  %same = f32[4]{0} custom-call(%p0),
    custom_call_target="annotate_device_placement",
    sharding={mesh['x'=2], [{'x'}]}
  %diff = f32[4]{0} custom-call(%p0),
    custom_call_target="annotate_device_placement",
    sharding={mesh['x'=2], [{}]}
  ROOT %add = f32[4]{0} add(%same, %diff)
}
)hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  const HloComputation* entry = module->entry_computation();
  const HloInstruction* diff = FindInstruction(module.get(), "diff");
  ASSERT_NE(diff, nullptr);
  const HloSharding expected_param_sharding =
      entry->parameter_instruction(0)->sharding();
  const HloSharding expected_diff_sharding = diff->sharding();

  EXPECT_THAT(StripMemoryPlacementAnnotations(
                  StripMemoryPlacementAnnotations::ShardingMode::
                      kPostShardingPropagation)
                  .Run(module.get()),
              IsOkAndHolds(true));
  EXPECT_EQ(FindInstruction(module.get(), HloOpcode::kCustomCall), nullptr);
  const HloInstruction* root = entry->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(root->operand(0), entry->parameter_instruction(0));
  const HloInstruction* copy = root->operand(1);
  ASSERT_EQ(copy->opcode(), HloOpcode::kCopy);
  EXPECT_EQ(copy->operand(0), entry->parameter_instruction(0));
  ASSERT_TRUE(copy->has_sharding());
  EXPECT_EQ(copy->sharding(), expected_diff_sharding);
  ASSERT_TRUE(entry->parameter_instruction(0)->has_sharding());
  EXPECT_EQ(entry->parameter_instruction(0)->sharding(),
            expected_param_sharding);
}

}  // namespace
}  // namespace xla
