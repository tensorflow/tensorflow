/* Copyright 2020 The OpenXLA Authors.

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

#include "xla/service/spmd/schedule_aware_collective_ops_cse.h"

#include <cstdint>
#include <memory>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace spmd {
namespace {

using ::absl_testing::IsOkAndHolds;

class CollectiveOpsCseTest : public HloHardwareIndependentTestBase {
 public:
  absl::StatusOr<std::unique_ptr<HloModule>> RunPass(
      absl::string_view hlo_module, int64_t distance_threshold = 100) {
    ABSL_ASSIGN_OR_RETURN(auto module, ParseAndReturnVerifiedModule(
                                      hlo_module, GetModuleConfigForTest()));
    HloPassPipeline pipeline("all-gather-cse");
    pipeline.AddPass<ScheduleAwareCollectiveOpsCSE>(distance_threshold,
                                                    /*for_replicas=*/false);
    ABSL_RETURN_IF_ERROR(pipeline.Run(module.get()).status());
    return absl::StatusOr<std::unique_ptr<HloModule>>(std::move(module));
  }
};

TEST_F(CollectiveOpsCseTest, SimpleCseAllGather) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  param0 = s32[1,8]{1,0} parameter(0)
  ag1 = s32[2,8]{1,0} all-gather(param0), replica_groups={{0,1}}, dimensions={0},
    channel_id=0, use_global_device_ids=true
  ag2 = s32[2,8]{1,0} all-gather(param0), replica_groups={{0,1}}, dimensions={0},
    channel_id=1, use_global_device_ids=true
  ROOT tuple = (s32[2,8]{1,0}, s32[2,8]{1,0}) tuple(ag1, ag2)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  HloInstruction* tuple = module->entry_computation()->root_instruction();
  EXPECT_EQ(tuple->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(tuple->operand_count(), 2);
  EXPECT_EQ(tuple->operand(0), tuple->operand(1));
}

TEST_F(CollectiveOpsCseTest, SimpleCseCollectivePermute) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  param0 = s32[2,8]{1,0} parameter(0)
  cp1 = s32[2,8]{1,0} collective-permute(param0), source_target_pairs={{0,1},{1,0}},
    channel_id=0
  cp2 = s32[2,8]{1,0} collective-permute(param0), source_target_pairs={{0,1},{1,0}},
    channel_id=1
  ROOT tuple = (s32[2,8]{1,0}, s32[2,8]{1,0}) tuple(cp1, cp2)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  HloInstruction* tuple = module->entry_computation()->root_instruction();
  EXPECT_EQ(tuple->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(tuple->operand_count(), 2);
  EXPECT_EQ(tuple->operand(0), tuple->operand(1));
}

TEST_F(CollectiveOpsCseTest, SimpleCseAllToAll) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  param0 = s32[2,8]{1,0} parameter(0)
  a2a1 = s32[2,8]{1,0} all-to-all(param0), replica_groups={{0,1}}, dimensions={0},
    channel_id=0
  a2a2 = s32[2,8]{1,0} all-to-all(param0), replica_groups={{0,1}}, dimensions={0},
    channel_id=1
  ROOT tuple = (s32[2,8]{1,0}, s32[2,8]{1,0}) tuple(a2a1, a2a2)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  HloInstruction* tuple = module->entry_computation()->root_instruction();
  EXPECT_EQ(tuple->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(tuple->operand_count(), 2);
  EXPECT_EQ(tuple->operand(0), tuple->operand(1));
}

TEST_F(CollectiveOpsCseTest, SimpleCseReshapeLookthroughAllGather) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  param0 = s32[8]{0} parameter(0)
  rshp = s32[1,8]{1,0} reshape(param0)
  rshp2 = s32[1,8]{1,0} reshape(param0)
  ag1 = s32[2,8]{1,0} all-gather(rshp), replica_groups={{0,1}}, dimensions={0},
    channel_id=0, use_global_device_ids=true
  ag2 = s32[2,8]{1,0} all-gather(rshp2), replica_groups={{0,1}}, dimensions={0},
    channel_id=1, use_global_device_ids=true
  ROOT tuple = (s32[2,8]{1,0}, s32[2,8]{1,0}) tuple(ag1, ag2)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  HloInstruction* tuple = module->entry_computation()->root_instruction();
  EXPECT_EQ(tuple->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(tuple->operand_count(), 2);
  EXPECT_EQ(tuple->operand(0), tuple->operand(1));
}

TEST_F(CollectiveOpsCseTest, SimpleCseReshapeLookthroughCollectivePermute) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  param0 = s32[8]{0} parameter(0)
  rshp = s32[1,8]{1,0} reshape(param0)
  rshp2 = s32[1,8]{1,0} reshape(param0)
  cp1 = s32[1,8]{1,0} collective-permute(rshp), source_target_pairs={{0,1},{1,0}},
    channel_id=0
  cp2 = s32[1,8]{1,0} collective-permute(rshp2), source_target_pairs={{0,1},{1,0}},
    channel_id=1
  ROOT tuple = (s32[1,8]{1,0}, s32[1,8]{1,0}) tuple(cp1, cp2)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  HloInstruction* tuple = module->entry_computation()->root_instruction();
  EXPECT_EQ(tuple->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(tuple->operand_count(), 2);
  EXPECT_EQ(tuple->operand(0), tuple->operand(1));
}

TEST_F(CollectiveOpsCseTest, SimpleCseReshapeLookthroughAllToAll) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  param0 = s32[8]{0} parameter(0)
  rshp = s32[1,8]{1,0} reshape(param0)
  rshp2 = s32[1,8]{1,0} reshape(param0)
  a2a1 = s32[1,8]{1,0} all-to-all(rshp), replica_groups={{0,1}}, dimensions={1},
    channel_id=0
  a2a2 = s32[1,8]{1,0} all-to-all(rshp2), replica_groups={{0,1}}, dimensions={1},
    channel_id=1
  ROOT tuple = (s32[1,8]{1,0}, s32[1,8]{1,0}) tuple(a2a1, a2a2)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  HloInstruction* tuple = module->entry_computation()->root_instruction();
  EXPECT_EQ(tuple->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(tuple->operand_count(), 2);
  EXPECT_EQ(tuple->operand(0), tuple->operand(1));
}

TEST_F(CollectiveOpsCseTest, PreservesFrontendAttributesAcrossCollectives) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule module

ENTRY entry {
  p0 = bf16[1,8]{1,0} parameter(0)
  p1 = bf16[2,8]{1,0} parameter(1)
  ag_plain = bf16[2,8]{1,0} all-gather(p0), replica_groups={{0,1}},
    dimensions={0}, channel_id=0, use_global_device_ids=true,
    frontend_attributes={is_spmd_generated="true"}
  ag_strict_0 = bf16[2,8]{1,0} all-gather(p0), replica_groups={{0,1}},
    dimensions={0}, channel_id=1, use_global_device_ids=true,
    frontend_attributes={allow_excess_precision="false",k="v"}
  ag_strict_1 = bf16[2,8]{1,0} all-gather(p0), replica_groups={{0,1}},
    dimensions={0}, channel_id=2, use_global_device_ids=true,
    frontend_attributes={k="v",allow_excess_precision="false",is_spmd_generated="true"}
  ag_true = bf16[2,8]{1,0} all-gather(p0), replica_groups={{0,1}},
    dimensions={0}, channel_id=3, use_global_device_ids=true,
    frontend_attributes={allow_excess_precision="true",k="v"}
  cp_strict = bf16[2,8]{1,0} collective-permute(p1),
    source_target_pairs={{0,1},{1,0}}, channel_id=4,
    frontend_attributes={_xla_compute_type="host"}
  cp_plain = bf16[2,8]{1,0} collective-permute(p1),
    source_target_pairs={{0,1},{1,0}}, channel_id=5
  a2a_g0 = bf16[2,8]{1,0} all-to-all(p1), replica_groups={{0,1}},
    dimensions={0}, channel_id=6,
    frontend_attributes={collective_group_key="g0",_xla_cse_safe_zero_operand="true"}
  a2a_g1 = bf16[2,8]{1,0} all-to-all(p1), replica_groups={{0,1}},
    dimensions={0}, channel_id=7,
    frontend_attributes={collective_group_key="g1"}
  ROOT out = (bf16[2,8]{1,0}, bf16[2,8]{1,0}, bf16[2,8]{1,0}, bf16[2,8]{1,0},
              bf16[2,8]{1,0}, bf16[2,8]{1,0}, bf16[2,8]{1,0}, bf16[2,8]{1,0})
    tuple(ag_plain, ag_strict_0, ag_strict_1, ag_true,
          cp_strict, cp_plain, a2a_g0, a2a_g1)
})hlo";
  absl::StatusOr<std::unique_ptr<HloModule>> module_status = RunPass(kHlo);
  ASSERT_TRUE(module_status.ok());
  std::unique_ptr<HloModule> module = std::move(module_status).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->operand_count(), 8);
  EXPECT_NE(root->operand(0), root->operand(1));
  EXPECT_EQ(root->operand(1), root->operand(2));
  EXPECT_EQ(root->operand(1)->get_frontend_attribute("allow_excess_precision"),
            "false");
  EXPECT_NE(root->operand(0), root->operand(3));
  EXPECT_NE(root->operand(1), root->operand(3));
  EXPECT_NE(root->operand(4), root->operand(5));
  EXPECT_FALSE(root->operand(5)->has_frontend_attributes());
  EXPECT_EQ(root->operand(6), root->operand(7));
}

TEST_F(CollectiveOpsCseTest, PreservesFrontendAttributesOnBypassedReshapes) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule module

ENTRY entry {
  p0 = bf16[8]{0} parameter(0)
  rshp_spmd = bf16[1,8]{1,0} reshape(p0),
    frontend_attributes={is_spmd_generated="true"}
  rshp_plain = bf16[1,8]{1,0} reshape(p0)
  rshp_strict = bf16[1,8]{1,0} reshape(p0),
    frontend_attributes={allow_excess_precision="false"}
  ag_spmd = bf16[2,8]{1,0} all-gather(rshp_spmd), replica_groups={{0,1}},
    dimensions={0}, channel_id=0, use_global_device_ids=true
  ag_plain = bf16[2,8]{1,0} all-gather(rshp_plain), replica_groups={{0,1}},
    dimensions={0}, channel_id=1, use_global_device_ids=true
  ag_strict = bf16[2,8]{1,0} all-gather(rshp_strict), replica_groups={{0,1}},
    dimensions={0}, channel_id=2, use_global_device_ids=true
  rshp_chain_plain = bf16[1,1,8]{2,1,0} reshape(rshp_plain)
  rshp_chain_strict_0 = bf16[1,1,8]{2,1,0} reshape(rshp_strict)
  rshp_chain_strict_1 = bf16[1,1,8]{2,1,0} reshape(rshp_strict)
  ag_chain_plain = bf16[2,1,8]{2,1,0} all-gather(rshp_chain_plain),
    replica_groups={{0,1}}, dimensions={0}, channel_id=3,
    use_global_device_ids=true
  ag_chain_strict_0 = bf16[2,1,8]{2,1,0} all-gather(rshp_chain_strict_0),
    replica_groups={{0,1}}, dimensions={0}, channel_id=4,
    use_global_device_ids=true
  ag_chain_strict_1 = bf16[2,1,8]{2,1,0} all-gather(rshp_chain_strict_1),
    replica_groups={{0,1}}, dimensions={0}, channel_id=5,
    use_global_device_ids=true
  ROOT out = (bf16[2,8]{1,0}, bf16[2,8]{1,0}, bf16[2,8]{1,0},
              bf16[2,1,8]{2,1,0}, bf16[2,1,8]{2,1,0}, bf16[2,1,8]{2,1,0})
    tuple(ag_spmd, ag_plain, ag_strict,
          ag_chain_plain, ag_chain_strict_0, ag_chain_strict_1)
})hlo";
  absl::StatusOr<std::unique_ptr<HloModule>> module_status = RunPass(kHlo);
  ASSERT_TRUE(module_status.ok());
  std::unique_ptr<HloModule> module = std::move(module_status).value();
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->operand_count(), 6);
  EXPECT_EQ(root->operand(0), root->operand(1));
  EXPECT_NE(root->operand(0), root->operand(2));
  EXPECT_EQ(root->operand(2)->operand(0)->get_frontend_attribute(
                "allow_excess_precision"),
            "false");
  EXPECT_NE(root->operand(3), root->operand(4));
  EXPECT_EQ(root->operand(4), root->operand(5));
  EXPECT_EQ(root->operand(4)->operand(0)->operand(0)->get_frontend_attribute(
                "allow_excess_precision"),
            "false");
}

TEST_F(CollectiveOpsCseTest, SimpleNoCseInvalidReshapes) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  param0 = s32[8]{0} parameter(0)
  rshp = s32[2,4]{1,0} reshape(param0)
  rshp2 = s32[2,4]{1,0} reshape(param0)
  ag1 = s32[4,4]{1,0} all-gather(rshp), replica_groups={{0,1}}, dimensions={0},
    channel_id=0, use_global_device_ids=true
  ag2 = s32[4,4]{1,0} all-gather(rshp2), replica_groups={{0,1}}, dimensions={0},
    channel_id=1, use_global_device_ids=true
  ROOT tuple = (s32[4,4]{1,0}, s32[4,4]{1,0}) tuple(ag1, ag2)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  HloInstruction* tuple = module->entry_computation()->root_instruction();
  EXPECT_EQ(tuple->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(tuple->operand_count(), 2);
  EXPECT_NE(tuple->operand(0), tuple->operand(1));
}

TEST_F(CollectiveOpsCseTest, SimpleCseDifferentDim) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  param0 = s32[1,8]{1,0} parameter(0)
  ag1 = s32[1,16]{1,0} all-gather(param0), replica_groups={{0,1}}, dimensions={1},
    channel_id=0, use_global_device_ids=true
  ag2 = s32[1,16]{1,0} all-gather(param0), replica_groups={{0,1}},
    dimensions={1}, channel_id=1, use_global_device_ids=true
  ROOT tuple = (s32[1,16]{1,0}, s32[1,16]{1,0}) tuple(ag1, ag2)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  HloInstruction* tuple = module->entry_computation()->root_instruction();
  EXPECT_EQ(tuple->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(tuple->operand_count(), 2);
  EXPECT_EQ(tuple->operand(0), tuple->operand(1));
}

TEST_F(CollectiveOpsCseTest, SimpleCseDifferentDimReshapeLookthrough) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  param0 = s32[8]{0} parameter(0)
  rshp = s32[1,8]{1,0} reshape(param0)
  rshp2 = s32[1,8]{1,0} reshape(param0)
  ag1 = s32[1,16]{1,0} all-gather(rshp), replica_groups={{0,1}}, dimensions={1},
    channel_id=0, use_global_device_ids=true
  ag2 = s32[1,16]{1,0} all-gather(rshp2), replica_groups={{0,1}},
    dimensions={1}, channel_id=1, use_global_device_ids=true
  ROOT tuple = (s32[1,16]{1,0}, s32[1,16]{1,0}) tuple(ag1, ag2)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  HloInstruction* tuple = module->entry_computation()->root_instruction();
  EXPECT_EQ(tuple->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(tuple->operand_count(), 2);
  EXPECT_EQ(tuple->operand(0), tuple->operand(1));
}

TEST_F(CollectiveOpsCseTest, NoCseGlobalDevice) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  param0 = s32[1,8]{1,0} parameter(0)
  ag1 = s32[2,8]{1,0} all-gather(param0), replica_groups={{0,1}}, dimensions={0},
    channel_id=0, use_global_device_ids=true
  ag2 = s32[2,8]{1,0} all-gather(param0), replica_groups={{0},{1}}, dimensions={0},
    channel_id=1, use_global_device_ids=false
  ROOT tuple = (s32[2,8]{1,0}, s32[2,8]{1,0}) tuple(ag1, ag2)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  HloInstruction* tuple = module->entry_computation()->root_instruction();
  EXPECT_EQ(tuple->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(tuple->operand_count(), 2);
  EXPECT_NE(tuple->operand(0), tuple->operand(1));
}

TEST_F(CollectiveOpsCseTest, NoCseChannelIdMismatch) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  param0 = s32[1,8]{1,0} parameter(0)
  ag1 = s32[1,16]{1,0} all-gather(param0), replica_groups={{0,1}}, dimensions={1},
    channel_id=0
  ag2 = s32[1,16]{1,0} all-gather(param0), replica_groups={{0,1}},
    dimensions={1}
  ROOT tuple = (s32[1,16]{1,0}, s32[1,16]{1,0}) tuple(ag1, ag2)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  HloInstruction* tuple = module->entry_computation()->root_instruction();
  EXPECT_EQ(tuple->opcode(), HloOpcode::kTuple);
  EXPECT_EQ(tuple->operand_count(), 2);
  EXPECT_NE(tuple->operand(0), tuple->operand(1));
}

TEST_F(CollectiveOpsCseTest, StrictlyIntraComputation) {
  absl::string_view hlo_string = R"(
HloModule module

// CHECK-LABEL: sub_comp
sub_comp {
  param_sub = s32[1,8]{1,0} parameter(0)
  // CHECK: %[[ag_inner:.*]] = s32[2,8]{1,0} all-gather(
  ag_inner = s32[2,8]{1,0} all-gather(param_sub), replica_groups={{0,1}}, dimensions={0},
    channel_id=0, use_global_device_ids=true
  // CHECK: ROOT {{.*}} copy(%[[ag_inner]])
  ROOT root_sub = s32[2,8]{1,0} copy(ag_inner)
}

// CHECK-LABEL: ENTRY %entry
ENTRY entry {
  param0 = s32[1,8]{1,0} parameter(0)
  // CHECK: %[[ag_outer:.*]] = s32[2,8]{1,0} all-gather(
  ag_outer = s32[2,8]{1,0} all-gather(param0), replica_groups={{0,1}}, dimensions={0},
    channel_id=0, use_global_device_ids=true
  // CHECK: %[[call_res:.*]] = s32[2,8]{1,0} call(
  call_res = s32[2,8]{1,0} call(param0), to_apply=sub_comp
  // CHECK: ROOT {{.*}} tuple(%[[ag_outer]], %[[call_res]])
  ROOT tuple = (s32[2,8]{1,0}, s32[2,8]{1,0}) tuple(ag_outer, call_res)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  EXPECT_TRUE(RunFileCheck(module->ToString(), hlo_string).value());
}

TEST_F(CollectiveOpsCseTest, StrictlyCollectiveOpsNoCallCse) {
  absl::string_view hlo_string = R"(
HloModule module

sub_comp {
  param_sub = s32[1,8]{1,0} parameter(0)
  ROOT res = s32[2,8]{1,0} all-gather(param_sub), replica_groups={{0,1}}, dimensions={0},
    channel_id=0, use_global_device_ids=true
}

// CHECK-LABEL: ENTRY %entry
ENTRY entry {
  param0 = s32[1,8]{1,0} parameter(0)
  // CHECK: %[[call1:.*]] = s32[2,8]{1,0} call(
  call1 = s32[2,8]{1,0} call(param0), to_apply=sub_comp
  // CHECK: %[[call2:.*]] = s32[2,8]{1,0} call(
  call2 = s32[2,8]{1,0} call(param0), to_apply=sub_comp
  // CHECK: ROOT {{.*}} tuple(%[[call1]], %[[call2]])
  ROOT tuple = (s32[2,8]{1,0}, s32[2,8]{1,0}) tuple(call1, call2)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  EXPECT_TRUE(RunFileCheck(module->ToString(), hlo_string).value());
}

TEST_F(CollectiveOpsCseTest, NoCseNonCollectiveOps) {
  absl::string_view hlo_string = R"(
HloModule module

// CHECK-LABEL: ENTRY %entry
ENTRY entry {
  param0 = s32[1,8]{1,0} parameter(0)
  // CHECK: %[[add1:.*]] = s32[1,8]{1,0} add(
  add1 = s32[1,8]{1,0} add(param0, param0)
  // CHECK: %[[add2:.*]] = s32[1,8]{1,0} add(
  add2 = s32[1,8]{1,0} add(param0, param0)
  // CHECK: ROOT {{.*}} tuple(%[[add1]], %[[add2]])
  ROOT tuple = (s32[1,8]{1,0}, s32[1,8]{1,0}) tuple(add1, add2)
})";
  auto module_status = RunPass(hlo_string);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  EXPECT_TRUE(RunFileCheck(module->ToString(), hlo_string).value());
}

TEST_F(CollectiveOpsCseTest, MultipleCollectivesWithDistantPredecessor) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  param0 = s32[1,8]{1,0} parameter(0)
  ag0 = s32[2,8]{1,0} all-gather(param0), replica_groups={{0,1}}, dimensions={0},
    channel_id=0, use_global_device_ids=true
  chain0 = s32[2,8]{1,0} negate(ag0)
  chain1 = s32[2,8]{1,0} negate(chain0)
  chain2 = s32[2,8]{1,0} negate(chain1)
  chain3 = s32[2,8]{1,0} negate(chain2)
  chain4 = s32[2,8]{1,0} negate(chain3)
  chain5 = s32[2,8]{1,0} negate(chain4)
  ag1 = s32[2,8]{1,0} all-gather(param0), replica_groups={{0,1}}, dimensions={0},
    channel_id=0, use_global_device_ids=true
  ag2 = s32[2,8]{1,0} all-gather(param0), replica_groups={{0,1}}, dimensions={0},
    channel_id=0, use_global_device_ids=true
  add1 = s32[2,8]{1,0} add(chain5, ag1)
  add2 = s32[2,8]{1,0} add(chain5, ag2)
  ROOT tuple = (s32[2,8]{1,0}, s32[2,8]{1,0}) tuple(add1, add2)
})";
  // Run with distance_threshold = 3
  auto module_status = RunPass(hlo_string, /*distance_threshold=*/3);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  HloInstruction* tuple = module->entry_computation()->root_instruction();
  EXPECT_EQ(tuple->opcode(), HloOpcode::kTuple);
  HloInstruction* add1 = tuple->mutable_operand(0);
  HloInstruction* add2 = tuple->mutable_operand(1);
  EXPECT_EQ(add1->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(add2->opcode(), HloOpcode::kAdd);
  // ag1 and ag2 are close to each other, so ag2 should have been replaced with
  // ag1!
  EXPECT_EQ(add1->operand(1), add2->operand(1));
}

TEST_F(CollectiveOpsCseTest, DistantAllToAllCseIgnoresSchedule) {
  absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  param0 = s32[2,8]{1,0} parameter(0)
  a2a0 = s32[2,8]{1,0} all-to-all(param0), replica_groups={{0,1}}, dimensions={0},
    channel_id=0
  chain0 = s32[2,8]{1,0} negate(a2a0)
  chain1 = s32[2,8]{1,0} negate(chain0)
  chain2 = s32[2,8]{1,0} negate(chain1)
  chain3 = s32[2,8]{1,0} negate(chain2)
  chain4 = s32[2,8]{1,0} negate(chain3)
  chain5 = s32[2,8]{1,0} negate(chain4)
  a2a1 = s32[2,8]{1,0} all-to-all(param0), replica_groups={{0,1}}, dimensions={0},
    channel_id=1
  ROOT add = s32[2,8]{1,0} add(chain5, a2a1)
})";
  // Even with distance_threshold = 1, a2a1 should be replaced by a2a0.
  auto module_status = RunPass(hlo_string, /*distance_threshold=*/1);
  EXPECT_TRUE(module_status.status().ok());
  auto module = std::move(module_status).value();
  HloInstruction* add = module->entry_computation()->root_instruction();
  EXPECT_EQ(add->opcode(), HloOpcode::kAdd);
  EXPECT_EQ(add->operand(1)->opcode(), HloOpcode::kAllToAll);
  EXPECT_EQ(add->operand(1)->channel_id(), 0);
}

TEST_F(CollectiveOpsCseTest, SimpleCseDynamicUpdateSliceAllReduce) {
  absl::string_view hlo_string = R"(
HloModule module
or_comp {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT or = pred[] or(lhs, rhs)
}
// CHECK-LABEL: ENTRY %entry
// CHECK: %[[DUS:.*]] = pred[6]{0} dynamic-update-slice(
// CHECK: %[[AR1:.*]] = pred[6]{0} all-reduce(%[[DUS]]), channel_id=80,
// CHECK-SAME: to_apply=%or_comp
// CHECK: ROOT %tuple = (pred[6]{0}, pred[6]{0}) tuple(%[[AR1]], %[[AR1]])
ENTRY entry {
  zero = pred[] constant(false)
  bcast = pred[6]{0} broadcast(zero), dimensions={}
  update = pred[3]{0} parameter(0)
  idx = s32[] parameter(1)
  dus = pred[6]{0} dynamic-update-slice(bcast, update, idx)
  ar1 = pred[6]{0} all-reduce(dus), replica_groups={{0,1}},
    channel_id=80, use_global_device_ids=true, to_apply=or_comp
  ar2 = pred[6]{0} all-reduce(dus), replica_groups={{0,1}},
    channel_id=90, use_global_device_ids=true, to_apply=or_comp
  ROOT tuple = (pred[6]{0}, pred[6]{0}) tuple(ar1, ar2)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ScheduleAwareCollectiveOpsCSE pass(/*distance_threshold=*/100,
                                     /*for_replicas=*/false);
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

TEST_F(CollectiveOpsCseTest,
       NoCseDynamicUpdateSliceAllReduceDifferentToApplyComputations) {
  absl::string_view hlo_string = R"(
HloModule module
or_comp_1 {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT or = pred[] or(lhs, rhs)
}
or_comp_2 {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT or = pred[] or(lhs, rhs)
}
ENTRY entry {
  zero = pred[] constant(false)
  bcast = pred[6]{0} broadcast(zero), dimensions={}
  update = pred[3]{0} parameter(0)
  idx = s32[] parameter(1)
  dus = pred[6]{0} dynamic-update-slice(bcast, update, idx)
  ar1 = pred[6]{0} all-reduce(dus), replica_groups={{0,1}},
    channel_id=80, use_global_device_ids=true, to_apply=or_comp_1
  ar2 = pred[6]{0} all-reduce(dus), replica_groups={{0,1}},
    channel_id=90, use_global_device_ids=true, to_apply=or_comp_2
  ROOT tuple = (pred[6]{0}, pred[6]{0}) tuple(ar1, ar2)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ScheduleAwareCollectiveOpsCSE pass(/*distance_threshold=*/100,
                                     /*for_replicas=*/false);
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(CollectiveOpsCseTest, NoCseAllReduceDifferentToApplyComputations) {
  absl::string_view hlo_string = R"(
HloModule module
or_comp_1 {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT or = pred[] or(lhs, rhs)
}
or_comp_2 {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT or = pred[] or(lhs, rhs)
}
ENTRY entry {
  param0 = pred[6]{0} parameter(0)
  ar1 = pred[6]{0} all-reduce(param0), replica_groups={{0,1}},
    channel_id=80, use_global_device_ids=true, to_apply=or_comp_1
  ar2 = pred[6]{0} all-reduce(param0), replica_groups={{0,1}},
    channel_id=90, use_global_device_ids=true, to_apply=or_comp_2
  ROOT tuple = (pred[6]{0}, pred[6]{0}) tuple(ar1, ar2)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ScheduleAwareCollectiveOpsCSE pass(/*distance_threshold=*/100,
                                     /*for_replicas=*/false);
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(CollectiveOpsCseTest, NoCseAllReduceDifferentReductionOps) {
  absl::string_view hlo_string = R"(
HloModule module
or_comp {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT or = pred[] or(lhs, rhs)
}
and_comp {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT and = pred[] and(lhs, rhs)
}
ENTRY entry {
  param0 = pred[6]{0} parameter(0)
  ar1 = pred[6]{0} all-reduce(param0), replica_groups={{0,1}},
    channel_id=80, use_global_device_ids=true, to_apply=or_comp
  ar2 = pred[6]{0} all-reduce(param0), replica_groups={{0,1}},
    channel_id=90, use_global_device_ids=true, to_apply=and_comp
  ROOT tuple = (pred[6]{0}, pred[6]{0}) tuple(ar1, ar2)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ScheduleAwareCollectiveOpsCSE pass(/*distance_threshold=*/100,
                                     /*for_replicas=*/false);
  // TODO(b/567069441): Currently passes because general array-shaped
  // all-reduce ops are skipped; remove once ScheduleAwareCollectiveOpsCSE
  // handles them and exercises `to_apply` inequality here.
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(CollectiveOpsCseTest, DistantAllReduceRespectsDistanceThreshold) {
  absl::string_view hlo_string = R"(
HloModule module
add_comp {
  lhs = s32[] parameter(0)
  rhs = s32[] parameter(1)
  ROOT add = s32[] add(lhs, rhs)
}
ENTRY entry {
  param0 = s32[2,8]{1,0} parameter(0)
  ar0 = s32[2,8]{1,0} all-reduce(param0), replica_groups={{0,1}},
    channel_id=1, use_global_device_ids=true, to_apply=add_comp
  chain0 = s32[2,8]{1,0} negate(ar0)
  chain1 = s32[2,8]{1,0} negate(chain0)
  chain2 = s32[2,8]{1,0} negate(chain1)
  chain3 = s32[2,8]{1,0} negate(chain2)
  chain4 = s32[2,8]{1,0} negate(chain3)
  chain5 = s32[2,8]{1,0} negate(chain4)
  ar1 = s32[2,8]{1,0} all-reduce(param0), replica_groups={{0,1}},
    channel_id=2, use_global_device_ids=true, to_apply=add_comp
  ROOT add = s32[2,8]{1,0} add(chain5, ar1)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ScheduleAwareCollectiveOpsCSE pass(/*distance_threshold=*/1,
                                     /*for_replicas=*/false);
  // TODO(b/567069441): Currently passes because general array-shaped
  // all-reduce ops are skipped; remove once ScheduleAwareCollectiveOpsCSE
  // handles them and enforces `distance_threshold` here.
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(CollectiveOpsCseTest, NoCseWithControlDependencies) {
  absl::string_view hlo_string = R"(
HloModule module
add_comp {
  lhs = s32[] parameter(0)
  rhs = s32[] parameter(1)
  ROOT add = s32[] add(lhs, rhs)
}
ENTRY entry {
  param0 = s32[2,8]{1,0} parameter(0)
  param1 = s32[2,8]{1,0} parameter(1)
  ar0 = s32[2,8]{1,0} all-reduce(param0), replica_groups={{0,1}},
    channel_id=1, use_global_device_ids=true, to_apply=add_comp
  ar1 = s32[2,8]{1,0} all-reduce(param1), replica_groups={{0,1}},
    channel_id=2, use_global_device_ids=true, to_apply=add_comp,
    control-predecessors={ar0}
  ar2 = s32[2,8]{1,0} all-reduce(param0), replica_groups={{0,1}},
    channel_id=3, use_global_device_ids=true, to_apply=add_comp,
    control-predecessors={ar1}
  ROOT tuple = (s32[2,8]{1,0}, s32[2,8]{1,0}, s32[2,8]{1,0}) tuple(ar0, ar1, ar2)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ScheduleAwareCollectiveOpsCSE pass(/*distance_threshold=*/100,
                                     /*for_replicas=*/false);
  // TODO(b/567069441): Currently passes because general array-shaped
  // all-reduce ops are skipped; remove once ScheduleAwareCollectiveOpsCSE
  // handles them and guards against control dependencies here.
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(CollectiveOpsCseTest, CseAllGatherWithControlDependencies) {
  absl::string_view hlo_string = R"(
HloModule module
// CHECK-LABEL: ENTRY %entry
// CHECK: %[[AG0:.*]] = s32[2,8]{1,0} all-gather(%param0), channel_id=1,
// CHECK: %[[AG1:.*]] = s32[2,8]{1,0} all-gather(%param1), channel_id=2,
// CHECK-SAME: control-predecessors={%[[AG0]]}
// CHECK: ROOT %tuple = (s32[2,8]{1,0}, s32[2,8]{1,0}, s32[2,8]{1,0}) tuple(%[[AG0]], %[[AG1]], %[[AG0]])
ENTRY entry {
  param0 = s32[1,8]{1,0} parameter(0)
  param1 = s32[1,8]{1,0} parameter(1)
  ag0 = s32[2,8]{1,0} all-gather(param0), replica_groups={{0,1}},
    dimensions={0}, channel_id=1, use_global_device_ids=true
  ag1 = s32[2,8]{1,0} all-gather(param1), replica_groups={{0,1}},
    dimensions={0}, channel_id=2, use_global_device_ids=true,
    control-predecessors={ag0}
  ag2 = s32[2,8]{1,0} all-gather(param0), replica_groups={{0,1}},
    dimensions={0}, channel_id=3, use_global_device_ids=true,
    control-predecessors={ag1}
  ROOT tuple = (s32[2,8]{1,0}, s32[2,8]{1,0}, s32[2,8]{1,0}) tuple(ag0, ag1, ag2)
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ScheduleAwareCollectiveOpsCSE pass(/*distance_threshold=*/100,
                                     /*for_replicas=*/false);
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), hlo_string), IsOkAndHolds(true));
}

}  // namespace
}  // namespace spmd
}  // namespace xla
