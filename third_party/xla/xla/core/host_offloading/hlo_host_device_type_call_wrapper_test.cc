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

#include "xla/core/host_offloading/hlo_host_device_type_call_wrapper.h"

#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/memory_annotations.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;

class HloHostDeviceTypeCallWrapperTest : public HloHardwareIndependentTestBase {
 protected:
  static absl::StatusOr<bool> RunWrapper(HloModule* module) {
    HloHostDeviceTypeCallWrapper::Options options;
    options.set_backend_config_fn = [](HloInstruction*) {
      return absl::OkStatus();
    };
    options.clear_backend_config_device_type = [](HloInstruction*) {
      return absl::OkStatus();
    };
    HloHostDeviceTypeCallWrapper pass(options);
    return pass.Run(module);
  }
};

TEST_F(HloHostDeviceTypeCallWrapperTest,
       MoveAnnotationToCallerNonTupleDeterministicOrder) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule test

host_comp {
  p = s32[4] parameter(0)
  add = s32[4] add(p, p)
  ROOT annot = s32[4] custom-call(add),
      custom_call_target="annotate_device_placement",
      custom_call_has_side_effect=true,
      frontend_attributes={_xla_buffer_placement="pinned_host"}
}

ENTRY main {
  p0 = s32[4] parameter(0)
  p1 = s32[4] parameter(1)
  p2 = s32[4] parameter(2)
  call_a = s32[4] call(p0), to_apply=host_comp,
      frontend_attributes={_xla_compute_type="host"}
  call_b = s32[4] call(p1), to_apply=host_comp,
      frontend_attributes={_xla_compute_type="host"}
  call_c = s32[4] call(p2), to_apply=host_comp,
      frontend_attributes={_xla_compute_type="host"}
  ROOT out = (s32[4], s32[4], s32[4]) tuple(call_a, call_b, call_c)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunWrapper(module.get()), IsOkAndHolds(true));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kTuple);
  ASSERT_EQ(root->operand_count(), 3);
  const HloInstruction* moved_a = root->operand(0);
  const HloInstruction* moved_b = root->operand(1);
  const HloInstruction* moved_c = root->operand(2);
  EXPECT_TRUE(moved_a->IsCustomCall(memory_annotations::kDevicePlacement));
  EXPECT_TRUE(moved_b->IsCustomCall(memory_annotations::kDevicePlacement));
  EXPECT_TRUE(moved_c->IsCustomCall(memory_annotations::kDevicePlacement));
  EXPECT_EQ(moved_a->name(), "annot.move_to_caller");
  EXPECT_EQ(moved_b->name(), "annot.move_to_caller.1");
  EXPECT_EQ(moved_c->name(), "annot.move_to_caller.2");
  EXPECT_LT(moved_a->unique_id(), moved_b->unique_id());
  EXPECT_LT(moved_b->unique_id(), moved_c->unique_id());
}

TEST_F(HloHostDeviceTypeCallWrapperTest,
       MoveAnnotationsToCallerTupleDeterministicOrder) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule test

host_comp {
  p = s32[4] parameter(0)
  add = s32[4] add(p, p)
  annot = s32[4] custom-call(add),
      custom_call_target="annotate_device_placement",
      custom_call_has_side_effect=true,
      frontend_attributes={_xla_buffer_placement="pinned_host"}
  ROOT t = (s32[4], s32[4]) tuple(annot, add)
}

ENTRY main {
  p0 = s32[4] parameter(0)
  p1 = s32[4] parameter(1)
  p2 = s32[4] parameter(2)
  call_a = (s32[4], s32[4]) call(p0), to_apply=host_comp,
      frontend_attributes={_xla_compute_type="host"}
  call_b = (s32[4], s32[4]) call(p1), to_apply=host_comp,
      frontend_attributes={_xla_compute_type="host"}
  call_c = (s32[4], s32[4]) call(p2), to_apply=host_comp,
      frontend_attributes={_xla_compute_type="host"}
  gte_a = s32[4] get-tuple-element(call_a), index=0
  gte_b = s32[4] get-tuple-element(call_b), index=0
  gte_c = s32[4] get-tuple-element(call_c), index=0
  ROOT out = (s32[4], s32[4], s32[4]) tuple(gte_a, gte_b, gte_c)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  EXPECT_THAT(RunWrapper(module.get()), IsOkAndHolds(true));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kTuple);
  ASSERT_EQ(root->operand_count(), 3);
  const HloInstruction* moved_a = root->operand(0);
  const HloInstruction* moved_b = root->operand(1);
  const HloInstruction* moved_c = root->operand(2);
  EXPECT_TRUE(moved_a->IsCustomCall(memory_annotations::kDevicePlacement));
  EXPECT_TRUE(moved_b->IsCustomCall(memory_annotations::kDevicePlacement));
  EXPECT_TRUE(moved_c->IsCustomCall(memory_annotations::kDevicePlacement));
  EXPECT_EQ(moved_a->name(), "annot.move_to_caller");
  EXPECT_EQ(moved_b->name(), "annot.move_to_caller.1");
  EXPECT_EQ(moved_c->name(), "annot.move_to_caller.2");
  EXPECT_LT(moved_a->unique_id(), moved_b->unique_id());
  EXPECT_LT(moved_b->unique_id(), moved_c->unique_id());
}

}  // namespace
}  // namespace xla
