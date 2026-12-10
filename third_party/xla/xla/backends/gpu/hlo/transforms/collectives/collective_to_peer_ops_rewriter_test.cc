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

#include "xla/backends/gpu/hlo/transforms/collectives/collective_to_peer_ops_rewriter.h"

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "xla/codegen/xtile/peer_ops.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;

constexpr absl::string_view kSingleOperandDim0Hlo = R"hlo(
  HloModule m, replica_count=2

  ENTRY e {
    p0 = f32[16,8]{1,0} parameter(0)
    ROOT ag = f32[32,8]{1,0} all-gather(p0),
        replica_groups={{0,1}}, dimensions={0}
  }
)hlo";

constexpr absl::string_view kSingleOperandDim0Checks = R"(
  CHECK-NOT: all-gather(
  CHECK:     f32[2,16,8]{2,1,0} broadcast(
  CHECK:     f32[2,16,8]{2,1,0} custom-call({{.*}}), custom_call_target="__xla_xtile$all_to_all"
  CHECK-NOT: transpose(
  CHECK:     ROOT {{.*}} = f32[32,8]{1,0} bitcast(
)";

constexpr absl::string_view kDim1BitcastsThroughPeerLayoutHlo = R"hlo(
  HloModule m, replica_count=2

  ENTRY e {
    p0 = f32[8,16]{1,0} parameter(0)
    ROOT ag = f32[8,32]{1,0} all-gather(p0),
        replica_groups={{0,1}}, dimensions={1}
  }
)hlo";

constexpr absl::string_view kDim1BitcastsThroughPeerLayoutChecks = R"(
  CHECK:     f32[2,8,16]{2,0,1} custom-call({{.*}}), custom_call_target="__xla_xtile$all_to_all"
  CHECK-NOT: transpose(
  CHECK:     ROOT {{.*}} = f32[8,32]{1,0} bitcast(
)";

constexpr absl::string_view kNonDefaultLayoutHlo = R"hlo(
  HloModule m, replica_count=2

  ENTRY e {
    p0 = f32[8,16]{0,1} parameter(0)
    ROOT ag = f32[8,32]{0,1} all-gather(p0),
        replica_groups={{0,1}}, dimensions={1}
  }
)hlo";

constexpr absl::string_view kNonDefaultLayoutChecks = R"(
  CHECK:     f32[2,8,16]{1,2,0} custom-call({{.*}}), custom_call_target="__xla_xtile$all_to_all"
  CHECK-NOT: transpose(
  CHECK:     ROOT {{.*}} = f32[8,32]{0,1} bitcast(
)";

constexpr absl::string_view kRank3MidDimHlo = R"hlo(
  HloModule m, replica_count=2

  ENTRY e {
    p0 = f32[4,8,6]{2,1,0} parameter(0)
    ROOT ag = f32[4,16,6]{2,1,0} all-gather(p0),
        replica_groups={{0,1}}, dimensions={1}
  }
)hlo";

constexpr absl::string_view kRank3MidDimChecks = R"(
  CHECK:     f32[2,4,8,6]{3,2,0,1} custom-call({{.*}}), custom_call_target="__xla_xtile$all_to_all"
  CHECK-NOT: transpose(
  CHECK:     ROOT {{.*}} = f32[4,16,6]{2,1,0} bitcast(
)";

constexpr absl::string_view kTupleHlo = R"hlo(
  HloModule m, replica_count=2

  ENTRY e {
    p0 = f32[16]{0} parameter(0)
    p1 = s32[8]{0} parameter(1)
    ag = (f32[32]{0}, s32[16]{0}) all-gather(p0, p1),
        replica_groups={{0,1}}, dimensions={0}
    g0 = f32[32]{0} get-tuple-element(ag), index=0
    g1 = s32[16]{0} get-tuple-element(ag), index=1
    ROOT out = (f32[32]{0}, s32[16]{0}) tuple(g0, g1)
  }
)hlo";

constexpr absl::string_view kTupleChecks = R"(
  CHECK-NOT: all-gather(
  CHECK-NOT: get-tuple-element(
  CHECK:     f32[2,16]{1,0} custom-call({{.*}}), custom_call_target="__xla_xtile$all_to_all"
  CHECK:     [[B0:%.*]] = f32[32]{0} bitcast(
  CHECK:     s32[2,8]{1,0} custom-call({{.*}}), custom_call_target="__xla_xtile$all_to_all"
  CHECK:     [[B1:%.*]] = s32[16]{0} bitcast(
  CHECK-NOT: tuple(
  CHECK:     ROOT {{.*}} = (f32[32]{0}, s32[16]{0}) tuple([[B0]], [[B1]])
)";

constexpr absl::string_view kTupleRootHlo = R"hlo(
  HloModule m, replica_count=2

  ENTRY e {
    p0 = f32[16]{0} parameter(0)
    p1 = s32[8]{0} parameter(1)
    ROOT ag = (f32[32]{0}, s32[16]{0}) all-gather(p0, p1),
        replica_groups={{0,1}}, dimensions={0}
  }
)hlo";

constexpr absl::string_view kTupleRootChecks = R"(
  CHECK-NOT: all-gather(
  CHECK:     f32[2,16]{1,0} custom-call({{.*}}), custom_call_target="__xla_xtile$all_to_all"
  CHECK:     s32[2,8]{1,0} custom-call({{.*}}), custom_call_target="__xla_xtile$all_to_all"
  CHECK:     ROOT {{.*}} = (f32[32]{0}, s32[16]{0}) tuple(
)";

constexpr absl::string_view kRejectsControlDependenciesHlo = R"hlo(
  HloModule m, replica_count=2

  ENTRY e {
    p0 = f32[16,8]{1,0} parameter(0)
    neg = f32[16,8]{1,0} negate(p0)
    ROOT ag = f32[32,8]{1,0} all-gather(p0),
        replica_groups={{0,1}}, dimensions={0}, control-predecessors={neg}
  }
)hlo";

struct RewriteHelperCase {
  std::string name;
  absl::string_view hlo, filecheck;
};

xtile::AllToAllConfig MakeCrossReplicaGroups() {
  xtile::AllToAllConfig groups;
  auto* g = groups.mutable_device_list()->add_replica_groups();
  g->add_replica_ids(0);
  g->add_replica_ids(1);
  groups.set_group_mode(COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA);
  return groups;
}

class RewriteHelperBase : public HloHardwareIndependentTestBase {};

class RewriteHelperTest
    : public RewriteHelperBase,
      public testing::WithParamInterface<RewriteHelperCase> {};

TEST_P(RewriteHelperTest, RewritesOneShotAllGatherInPlace) {
  const RewriteHelperCase& tc = GetParam();
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(tc.hlo));
  auto* ag = Cast<HloAllGatherInstruction>(
      FindInstruction(module.get(), HloOpcode::kAllGather));
  ASSERT_NE(ag, nullptr);
  ASSERT_OK(RewriteOneShotAllGather(ag, MakeCrossReplicaGroups()));
  EXPECT_THAT(RunFileCheck(module->ToString(), tc.filecheck),
              IsOkAndHolds(true));
  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    if (xtile::IsXTileAllToAll(instr)) {
      ASSERT_OK_AND_ASSIGN(auto cfg,
                           instr->backend_config<xtile::AllToAllConfig>());
      EXPECT_EQ(cfg.device_list().replica_groups_size(), 1);
      EXPECT_TRUE(cfg.has_group_mode());
      EXPECT_EQ(cfg.group_mode(), COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    ValidRewrites, RewriteHelperTest,
    testing::ValuesIn<RewriteHelperCase>({
        {.name = "SingleOperandDim0",
         .hlo = kSingleOperandDim0Hlo,
         .filecheck = kSingleOperandDim0Checks},
        {.name = "Dim1BitcastsThroughPeerLayout",
         .hlo = kDim1BitcastsThroughPeerLayoutHlo,
         .filecheck = kDim1BitcastsThroughPeerLayoutChecks},
        {.name = "NonDefaultLayoutColumnMajor",
         .hlo = kNonDefaultLayoutHlo,
         .filecheck = kNonDefaultLayoutChecks},
        {.name = "Rank3MidDim",
         .hlo = kRank3MidDimHlo,
         .filecheck = kRank3MidDimChecks},
        {.name = "Tuple", .hlo = kTupleHlo, .filecheck = kTupleChecks},
        {.name = "TupleRoot",
         .hlo = kTupleRootHlo,
         .filecheck = kTupleRootChecks},
    }),
    [](const auto& info) { return info.param.name; });

TEST_F(RewriteHelperBase, RejectsControlDependencies) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(
                                        kRejectsControlDependenciesHlo));
  auto* ag = Cast<HloAllGatherInstruction>(
      FindInstruction(module.get(), HloOpcode::kAllGather));
  EXPECT_THAT(RewriteOneShotAllGather(ag, MakeCrossReplicaGroups()),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(RewriteHelperBase, RejectsMissingLayout) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kTupleHlo));
  auto* ag = Cast<HloAllGatherInstruction>(
      FindInstruction(module.get(), HloOpcode::kAllGather));
  ag->mutable_shape()->mutable_tuple_shapes(1)->clear_layout();
  EXPECT_THAT(RewriteOneShotAllGather(ag, MakeCrossReplicaGroups()),
              StatusIs(absl::StatusCode::kUnimplemented));
}

}  // namespace
}  // namespace xla::gpu
