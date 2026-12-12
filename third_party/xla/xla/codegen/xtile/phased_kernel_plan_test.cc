/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#include "xla/codegen/xtile/phased_kernel_plan.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/codegen/xtile/peer_ops.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/xla_data.pb.h"

namespace xla::xtile {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
// Returns an AllToAllConfig in JSON with one group of GPUs 0..w-1.
std::string GroupsJson(int64_t w, absl::string_view mode) {
  std::vector<int64_t> ids(w);
  absl::c_iota(ids, 0);
  return absl::StrFormat(
      R"({"device_list":{"replica_groups":[{"replica_ids":[%s]}]},)"
      R"("group_mode":"COLLECTIVE_OP_GROUP_MODE_%s"})",
      absl::StrJoin(ids, ","), mode);
}

// Fills %1$s with the @all_to_all target name and %2$s with a config for one
// group of GPUs 0..w-1. Example: PeerHlo(kHlo, 2) for an exchange on 2 GPUs.
std::string PeerHlo(const absl::FormatSpec<std::string, std::string>& hlo,
                    int64_t w) {
  return absl::StrFormat(hlo, std::string(kXTileAllToAllCustomCallTarget),
                         GroupsJson(w, "CROSS_REPLICA"));
}

// Fills %1$s, %2$s as above, and %3$s with `extra`. Example: a second config.
std::string PeerHlo(
    const absl::FormatSpec<std::string, std::string, std::string>& hlo,
    int64_t w, absl::string_view extra) {
  return absl::StrFormat(hlo, std::string(kXTileAllToAllCustomCallTarget),
                         GroupsJson(w, "CROSS_REPLICA"), std::string(extra));
}

std::string JoinNames(absl::Span<const HloInstruction* const> instrs) {
  std::vector<absl::string_view> names;
  names.reserve(instrs.size());
  for (const HloInstruction* instr : instrs) {
    names.push_back(instr->name());
  }
  return absl::StrJoin(names, ", ");
}

// Formats each node of `g` in post-order, keeping params/reads in build order.
// Example: "0: send x0, stage 0, params {p0}, reads {}".
std::vector<std::string> DescribeGraph(const PeerOpGraph& g) {
  std::vector<std::string> lines;
  lines.reserve(g.nodes.size());
  for (size_t id = 0; id < g.nodes.size(); ++id) {
    const PeerOpNode& n = g.nodes[id];
    std::string role =
        n.sends()
            ? absl::StrCat("send ", n.root->name())
            : absl::StrFormat("output %d %s", *n.output_index, n.root->name());
    lines.push_back(absl::StrFormat(
        "%zu: %s, stage %d, params {%s}, reads {%s}", id, role, n.stage,
        JoinNames(n.params), JoinNames(n.tile_boundaries)));
  }
  return lines;
}

// Formats each edge of `g` as "from->to". Example: edge 0->1 -> "0->1".
std::vector<std::string> DescribeEdges(const PeerOpGraph& g) {
  std::vector<std::string> lines;
  lines.reserve(g.edges.size());
  for (const PeerOpEdge& e : g.edges) {
    lines.push_back(absl::StrFormat("%d->%d", e.from, e.to));
  }
  return lines;
}

// Formats incoming edge indices for every node of `g`. Example: "2: {1, 2}".
std::vector<std::string> DescribeIncomingEdges(const PeerOpGraph& g) {
  std::vector<std::string> lines;
  lines.reserve(g.incoming_edges.size());
  for (size_t n = 0; n < g.incoming_edges.size(); ++n) {
    lines.push_back(absl::StrFormat("%zu: {%s}", n,
                                    absl::StrJoin(g.incoming_edges[n], ", ")));
  }
  return lines;
}

class PhasedKernelPlanTest : public HloHardwareIndependentTestBase {
 protected:
  const HloFusionInstruction* ParseFusion(absl::string_view hlo,
                                          int64_t replica_count,
                                          int64_t num_partitions) {
    absl::StatusOr<std::unique_ptr<VerifiedHloModule>> module =
        ParseAndReturnVerifiedModule(hlo, replica_count, num_partitions);
    CHECK_OK(module);
    modules_.push_back(*std::move(module));
    return Cast<HloFusionInstruction>(
        modules_.back()->entry_computation()->root_instruction());
  }

  const HloFusionInstruction* ParseFusion(absl::string_view hlo) {
    return ParseFusion(hlo, /*replica_count=*/1, /*num_partitions=*/1);
  }

  std::vector<std::unique_ptr<HloModule>> modules_;
};

constexpr absl::string_view kCrossReplicaAndPartitionConfig =
    R"({"device_list":{"replica_groups":[{"replica_ids":[0,1]}]},)"
    R"("group_mode":"COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA_AND_PARTITION"})";

constexpr char kSingleExchangeHlo[] = R"(
  HloModule m
  f {
    p0 = %3$s parameter(0)
    ROOT x = %3$s custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
  }
  ENTRY e {
    p0 = %3$s parameter(0)
    ROOT f = %3$s fusion(p0), kind=kCustom, calls=f
  })";

constexpr char kTwoExchangesHlo[] = R"(
  HloModule m
  f {
    p0 = f32[2,8] parameter(0)
    p1 = f32[2,8] parameter(1)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(p1), custom_call_target="%1$s", backend_config=%3$s
    ROOT t = (f32[2,8], f32[2,8]) tuple(ld0, ld1)
  }
  ENTRY e {
    p0 = f32[2,8] parameter(0)
    p1 = f32[2,8] parameter(1)
    ROOT f = (f32[2,8], f32[2,8]) fusion(p0, p1), kind=kCustom, calls=f
  })";

TEST_F(PhasedKernelPlanTest, BuildsGraphForDiamondAndTwoStageChain) {
  constexpr char kHlo[] = R"(
    HloModule m
    f {
      p0 = f32[64] parameter(0)
      b0 = f32[2,64] broadcast(p0), dimensions={1}
      x0 = f32[2,64] custom-call(b0), custom_call_target="%1$s", backend_config=%2$s
      x1 = f32[2,64] custom-call(x0), custom_call_target="%1$s", backend_config=%2$s
      sum = f32[2,64] add(x0, x1)
      ROOT out = f32[128] reshape(sum)
    }
    ENTRY e {
      p0 = f32[64] parameter(0)
      ROOT f = f32[128] fusion(p0), kind=kCustom, calls=f
    })";
  const HloFusionInstruction* fusion = ParseFusion(PeerHlo(kHlo, 2));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  EXPECT_EQ(graph.world_size, 2);
  EXPECT_EQ(graph.num_stages, 3);
  EXPECT_THAT(
      DescribeGraph(graph),
      ElementsAre("0: send x0, stage 0, params {p0}, reads {}",
                  "1: send x1, stage 1, params {}, reads {x0}",
                  "2: output 0 out, stage 2, params {}, reads {x1, x0}"));
  EXPECT_THAT(DescribeEdges(graph), ElementsAre("0->1", "1->2", "0->2"));
  EXPECT_THAT(DescribeIncomingEdges(graph),
              ElementsAre("0: {}", "1: {0}", "2: {1, 2}"));
  EXPECT_THAT(graph.output_node_ids, ElementsAre(2));
  ASSERT_EQ(graph.exchanges.size(), 2);
  EXPECT_EQ(graph.exchanges[0]->name(), "x0");
  EXPECT_EQ(graph.exchanges[1]->name(), "x1");
  EXPECT_EQ(graph.groups.group_mode(), COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA);
  ASSERT_EQ(graph.groups.device_list().replica_groups_size(), 1);
  EXPECT_THAT(graph.groups.device_list().replica_groups(0).replica_ids(),
              ElementsAre(0, 1));
}

TEST_F(PhasedKernelPlanTest, CountsPartitionsInCrossReplicaAndPartitionMode) {
  // Each id is a replica running one GPU per partition: group {0, 1} with 2
  // partitions is 4 GPUs.
  ASSERT_OK_AND_ASSIGN(
      PeerOpGraph graph,
      BuildPeerOpGraph(*ParseFusion(
          absl::StrFormat(kSingleExchangeHlo, kXTileAllToAllCustomCallTarget,
                          kCrossReplicaAndPartitionConfig, "f32[4,8]"),
          /*replica_count=*/2, /*num_partitions=*/2)));
  EXPECT_EQ(graph.world_size, 4);
}

TEST_F(PhasedKernelPlanTest, BuildsGraphForTupleRootWithIndependentOutput) {
  constexpr char kHlo[] = R"(
    HloModule m
    f {
      p0 = f32[2,8] parameter(0)
      p1 = f32[2,8] parameter(1)
      x = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
      neg_x = f32[2,8] negate(x)
      neg_p1 = f32[2,8] negate(p1)
      ROOT t = (f32[2,8], f32[2,8]) tuple(neg_x, neg_p1)
    }
    ENTRY e {
      p0 = f32[2,8] parameter(0)
      p1 = f32[2,8] parameter(1)
      ROOT f = (f32[2,8], f32[2,8]) fusion(p0, p1), kind=kCustom, calls=f
    })";
  const HloFusionInstruction* fusion = ParseFusion(PeerHlo(kHlo, 2));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  EXPECT_THAT(
      DescribeGraph(graph),
      ElementsAre("0: send x, stage 0, params {p0}, reads {}",
                  "1: output 0 neg_x, stage 1, params {}, reads {x}",
                  "2: output 1 neg_p1, stage 0, params {p1}, reads {}"));
  EXPECT_THAT(DescribeEdges(graph), ElementsAre("0->1"));
  EXPECT_THAT(DescribeIncomingEdges(graph),
              ElementsAre("0: {}", "1: {0}", "2: {}"));
  EXPECT_THAT(graph.output_node_ids, ElementsAre(1, 2));
}

TEST_F(PhasedKernelPlanTest, ParameterFeedsBothSendAndOutputNodes) {
  constexpr char kHlo[] = R"(
    HloModule m
    f {
      p0 = f32[2,8] parameter(0)
      x = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
      neg_x = f32[2,8] negate(x)
      neg_p0 = f32[2,8] negate(p0)
      ROOT t = (f32[2,8], f32[2,8]) tuple(neg_x, neg_p0)
    }
    ENTRY e {
      p0 = f32[2,8] parameter(0)
      ROOT f = (f32[2,8], f32[2,8]) fusion(p0), kind=kCustom, calls=f
    })";
  const HloFusionInstruction* fusion = ParseFusion(PeerHlo(kHlo, 2));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  EXPECT_THAT(
      DescribeGraph(graph),
      ElementsAre("0: send x, stage 0, params {p0}, reads {}",
                  "1: output 0 neg_x, stage 1, params {}, reads {x}",
                  "2: output 1 neg_p0, stage 0, params {p0}, reads {}"));
}

TEST_F(PhasedKernelPlanTest, NodeReadsSameExchangeTwiceDeduplicatesEdge) {
  constexpr char kHlo[] = R"(
    HloModule m
    f {
      p0 = f32[2,8] parameter(0)
      x0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
      ROOT sum = f32[2,8] add(x0, x0)
    }
    ENTRY e {
      p0 = f32[2,8] parameter(0)
      ROOT f = f32[2,8] fusion(p0), kind=kCustom, calls=f
    })";
  const HloFusionInstruction* fusion = ParseFusion(PeerHlo(kHlo, 2));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  EXPECT_THAT(DescribeGraph(graph),
              ElementsAre("0: send x0, stage 0, params {p0}, reads {}",
                          "1: output 0 sum, stage 1, params {}, reads {x0}"));
  EXPECT_THAT(DescribeEdges(graph), ElementsAre("0->1"));
  EXPECT_THAT(DescribeIncomingEdges(graph), ElementsAre("0: {}", "1: {0}"));
}

struct InvalidGraphCase {
  std::string name;
  std::string hlo;
  std::string err;
  int64_t replica_count = 1;
  int64_t num_partitions = 1;
};
class InvalidPeerOpGraphTest
    : public PhasedKernelPlanTest,
      public testing::WithParamInterface<InvalidGraphCase> {};

TEST_P(InvalidPeerOpGraphTest, RejectsInvalidPeerOps) {
  const InvalidGraphCase& tc = GetParam();
  EXPECT_THAT(BuildPeerOpGraph(
                  *ParseFusion(tc.hlo, tc.replica_count, tc.num_partitions)),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr(tc.err)));
}

INSTANTIATE_TEST_SUITE_P(
    InvalidPeerOpGraphTests, InvalidPeerOpGraphTest,
    testing::ValuesIn<InvalidGraphCase>({
        {.name = "EmptyTupleRoot",
         .hlo = R"(
           HloModule m
           f {
             ROOT t = () tuple()
           }
           ENTRY e {
             ROOT f = () fusion(), kind=kCustom, calls=f
           })",
         .err = "Fusion has no outputs."},
        {.name = "NoPeerOps",
         .hlo = R"(
           HloModule m
           f {
             p0 = f32[2,8] parameter(0)
             ROOT r = f32[2,8] negate(p0)
           }
           ENTRY e {
             p0 = f32[2,8] parameter(0)
             ROOT f = f32[2,8] fusion(p0), kind=kCustom, calls=f
           })",
         .err = "no peer ops"},
        {.name = "DuplicateOutput",
         .hlo = PeerHlo(R"(
           HloModule m
           f {
             p0 = f32[2,8] parameter(0)
             ld = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             ROOT t = (f32[2,8], f32[2,8]) tuple(ld, ld)
           }
           ENTRY e {
             p0 = f32[2,8] parameter(0)
             ROOT f = (f32[2,8], f32[2,8]) fusion(p0), kind=kCustom, calls=f
           })",
                        2),
         .err = "Duplicate fusion output"},
        {.name = "ShapeChangingAllToAll",
         .hlo = PeerHlo(R"(
           HloModule m
           f {
             p0 = f32[2,8] parameter(0)
             ROOT x = f32[2,4] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
           }
           ENTRY e {
             p0 = f32[2,8] parameter(0)
             ROOT f = f32[2,4] fusion(p0), kind=kCustom, calls=f
           })",
                        2),
         .err = "Invalid all-to-all"},
        {.name = "LayoutChangingAllToAll",
         .hlo = PeerHlo(R"(
           HloModule m
           f {
             p0 = f32[2,8]{0,1} parameter(0)
             ROOT x = f32[2,8]{1,0} custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
           }
           ENTRY e {
             p0 = f32[2,8]{0,1} parameter(0)
             ROOT f = f32[2,8]{1,0} fusion(p0), kind=kCustom, calls=f
           })",
                        2),
         .err = "Invalid all-to-all"},
        {.name = "GroupSizeIsNotWorldSize",
         .hlo = PeerHlo(kSingleExchangeHlo, 4, absl::string_view("f32[2,8]")),
         .err = "Invalid all-to-all"},
        {.name = "MissingGroups",
         .hlo = absl::StrFormat(R"(
           HloModule m
           f {
             p0 = f32[2,8] parameter(0)
             ROOT x = f32[2,8] custom-call(p0), custom_call_target="%1$s"
           }
           ENTRY e {
             p0 = f32[2,8] parameter(0)
             ROOT f = f32[2,8] fusion(p0), kind=kCustom, calls=f
           })",
                                kXTileAllToAllCustomCallTarget),
         .err = "Invalid all-to-all"},
        {.name = "MissingGroupMode",
         .hlo = absl::StrFormat(
             kSingleExchangeHlo, kXTileAllToAllCustomCallTarget,
             R"({"device_list":{"replica_groups":[{"replica_ids":[0,1]}]}})",
             "f32[2,8]"),
         .err = "Invalid all-to-all"},
        {.name = "EmptyGroups",
         .hlo = absl::StrFormat(
             kSingleExchangeHlo, kXTileAllToAllCustomCallTarget,
             R"({"group_mode":"COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA"})",
             "f32[2,8]"),
         .err = "Invalid all-to-all"},
        {.name = "MismatchedGroups",
         .hlo = PeerHlo(kTwoExchangesHlo, 2, GroupsJson(2, "FLATTENED_ID")),
         .err = "same GPU groups"},
        {.name = "MismatchedGroupIds",
         .hlo = PeerHlo(
             kTwoExchangesHlo, 2,
             R"({"device_list":{"replica_groups":[{"replica_ids":[1,0]}]},)"
             R"("group_mode":"COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA"})"),
         .err = "same GPU groups"},
        {.name = "MismatchedWorldSize",
         .hlo = PeerHlo(R"(
           HloModule m
           f {
             p0 = f32[2,8] parameter(0)
             p1 = f32[4,8] parameter(1)
             ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             ld1 = f32[4,8] custom-call(p1), custom_call_target="%1$s", backend_config=%3$s
             ROOT t = (f32[2,8], f32[4,8]) tuple(ld0, ld1)
           }
           ENTRY e {
             p0 = f32[2,8] parameter(0)
             p1 = f32[4,8] parameter(1)
             ROOT f = (f32[2,8], f32[4,8]) fusion(p0, p1), kind=kCustom, calls=f
           })",
                        2, GroupsJson(4, "CROSS_REPLICA")),
         .err = "Mismatched world_size"},
        {.name = "CrossReplicaAndPartitionGroupSize",
         .hlo = absl::StrFormat(kSingleExchangeHlo,
                                kXTileAllToAllCustomCallTarget,
                                kCrossReplicaAndPartitionConfig, "f32[2,8]"),
         .err = "Invalid all-to-all",
         .replica_count = 2,
         .num_partitions = 2},
    }),
    [](const auto& info) { return info.param.name; });

}  // namespace
}  // namespace xla::xtile
