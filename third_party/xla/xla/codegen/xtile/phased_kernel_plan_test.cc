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
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/source_location.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/codegen/xtile/ir/xtile_attrs.h"
#include "xla/codegen/xtile/peer_ops.h"
#include "xla/hlo/analysis/tiling/scheduling.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/xla_data.pb.h"

namespace xla::xtile {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::EndsWith;
using ::testing::Field;
using ::testing::FieldsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Optional;
using ::testing::Property;
using ::testing::VariantWith;

constexpr int64_t kTestMaxTileElements = int64_t{1} << 20;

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
std::string PeerHlo(absl::string_view hlo, int64_t w) {
  auto fmt = absl::ParsedFormat<'s', 's'>::New(hlo);
  CHECK(fmt != nullptr) << hlo;
  return absl::StrFormat(*fmt, std::string(kXTileAllToAllCustomCallTarget),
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

  // Parses a fused computation and wraps it in an entry that calls it, so
  // tests only write the fusion's insides.
  // Example: "ENTRY f { p0 = f32[2,8] parameter(0) ... }" ->
  //   ENTRY e { p0 = f32[2,8] parameter(0)
  //             ROOT f = f32[2,8] fusion(p0), kind=kCustom, calls=f }
  //  - Other computations (e.g. `add` for a reduce) go before `ENTRY f`.
  //  - The entry's parameters copy the fusion's parameters in order.
  absl::StatusOr<const HloFusionInstruction*> ParseFusionBody(
      absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    HloComputation* body = module->entry_computation();
    HloComputation::Builder builder("e");
    std::vector<HloInstruction*> params;
    for (const HloInstruction* p : body->parameter_instructions()) {
      params.push_back(builder.AddInstruction(HloInstruction::CreateParameter(
          p->parameter_number(), p->shape(), p->name())));
    }
    auto* fusion = Cast<HloFusionInstruction>(
        builder.AddInstruction(HloInstruction::CreateFusion(
            body->root_instruction()->shape(),
            HloInstruction::FusionKind::kCustom, params, body)));
    module->ReplaceEntryComputation(
        module->AddEmbeddedComputation(builder.Build()));
    modules_.push_back(std::move(module));
    return fusion;
  }

  // Builds and tiles `hlo` (aborting on setup errors), then plans the kernel.
  absl::StatusOr<PhasedKernelPlan> PlanHlo(
      absl::string_view hlo, const std::vector<std::vector<int64_t>>& tiles,
      const PhasedKernelPlanOptions& options) {
    absl::StatusOr<const HloFusionInstruction*> fusion = ParseFusionBody(hlo);
    CHECK_OK(fusion);
    absl::StatusOr<PeerOpGraph> graph = BuildPeerOpGraph(**fusion);
    CHECK_OK(graph);
    absl::StatusOr<PeerOpTiling> tiling =
        TilePeerOpGraph(*graph, tiles, kTestMaxTileElements, &mlir_context_);
    CHECK_OK(tiling);
    return BuildPhasedKernelPlan(*graph, *tiling, options);
  }

  mlir::MLIRContext mlir_context_;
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

constexpr absl::string_view kSingleExchangeBodyHlo = R"(
  ENTRY f {
    p0 = %3$s parameter(0)
    ROOT x = %3$s custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
  })";

constexpr absl::string_view kDiamondAndTwoStageChainHlo = R"(
  ENTRY f {
    p0 = f32[64] parameter(0)
    b0 = f32[2,64] broadcast(p0), dimensions={1}
    x0 = f32[2,64] custom-call(b0), custom_call_target="%1$s", backend_config=%2$s
    x1 = f32[2,64] custom-call(x0), custom_call_target="%1$s", backend_config=%2$s
    sum = f32[2,64] add(x0, x1)
    ROOT out = f32[128] reshape(sum)
  })";

TEST_F(PhasedKernelPlanTest, BuildsGraphForDiamondAndTwoStageChain) {
  ASSERT_OK_AND_ASSIGN(
      const HloFusionInstruction* fusion,
      ParseFusionBody(PeerHlo(kDiamondAndTwoStageChainHlo, 2)));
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
  EXPECT_EQ(graph.exchange_index.size(), 2);
  EXPECT_EQ(graph.exchange_index.at(graph.exchanges[0]), 0);
  EXPECT_EQ(graph.exchange_index.at(graph.exchanges[1]), 1);
  EXPECT_EQ(graph.groups.group_mode(), COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA);
  ASSERT_EQ(graph.groups.device_list().replica_groups_size(), 1);
  EXPECT_THAT(graph.groups.device_list().replica_groups(0).replica_ids(),
              ElementsAre(0, 1));
}

TEST_F(PhasedKernelPlanTest, TilesDiamondAndTwoStageChain) {
  ASSERT_OK_AND_ASSIGN(
      const HloFusionInstruction* fusion,
      ParseFusionBody(PeerHlo(kDiamondAndTwoStageChainHlo, 2)));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  ASSERT_OK_AND_ASSIGN(
      PeerOpTiling tiling,
      TilePeerOpGraph(graph, {{16}}, kTestMaxTileElements, &mlir_context_));
  ASSERT_EQ(tiling.nodes.size(), 3);
  for (int i = 0; i < 3; ++i) {
    EXPECT_THAT(tiling.nodes[i].peer_dim, Optional(0));
    EXPECT_EQ(tiling.nodes[i].num_tiles, 8);
  }
  EXPECT_THAT(tiling.nodes[0].tile_sizes, ElementsAre(1, 16));
  EXPECT_THAT(tiling.nodes[1].tile_sizes, ElementsAre(1, 16));
  EXPECT_THAT(tiling.nodes[2].tile_sizes, ElementsAre(16));
  EXPECT_THAT(tiling.nodes[0].dim_tile_counts, ElementsAre(1, 4));
  EXPECT_THAT(tiling.nodes[1].dim_tile_counts, ElementsAre(1, 4));
  EXPECT_THAT(tiling.nodes[2].dim_tile_counts, ElementsAre(4));
  EXPECT_THAT(tiling.edge_needs,
              ElementsAre(EdgePeerNeed::kOnePeer, EdgePeerNeed::kOnePeer,
                          EdgePeerNeed::kOnePeer));

  ASSERT_EQ(tiling.edge_tiled_loads.size(), graph.edges.size());
  for (size_t e = 0; e < graph.edges.size(); ++e) {
    const PeerOpEdge& edge = graph.edges[e];
    ASSERT_EQ(tiling.edge_tiled_loads[e].size(), 1);
    const TiledHloInstruction* load = tiling.edge_tiled_loads[e][0];
    ASSERT_NE(load, nullptr);
    EXPECT_EQ(load->hlo(), graph.nodes[edge.from].root);
    EXPECT_THAT(tiling.nodes[edge.to].tiled.instructions(), Contains(load));
  }
}

TEST_F(PhasedKernelPlanTest, TilesMultipleCompatibleLoadsInOneReader) {
  constexpr absl::string_view kHlo = R"(
    ENTRY f {
      p0 = f32[2,8] parameter(0)
      x = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
      slice0 = f32[2,4] slice(x), slice={[0:2], [0:4]}
      slice1 = f32[2,4] slice(x), slice={[0:2], [4:8]}
      ROOT out = f32[2,4] add(slice0, slice1)
    })";
  ASSERT_OK_AND_ASSIGN(const HloFusionInstruction* fusion,
                       ParseFusionBody(PeerHlo(kHlo, 2)));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  ASSERT_EQ(graph.exchanges.size(), 1);
  ASSERT_OK_AND_ASSIGN(
      PeerOpTiling tiling,
      TilePeerOpGraph(graph, {{1, 4}}, kTestMaxTileElements, &mlir_context_));
  ASSERT_EQ(tiling.nodes.size(), 2);
  EXPECT_THAT(tiling.nodes[0].tile_sizes, ElementsAre(1, 4));
  ASSERT_EQ(tiling.edge_tiled_loads.size(), 1);
  ASSERT_EQ(tiling.edge_tiled_loads[0].size(), 2);
  ASSERT_NE(tiling.edge_tiled_loads[0][0], nullptr);
  ASSERT_NE(tiling.edge_tiled_loads[0][1], nullptr);
  EXPECT_NE(tiling.edge_tiled_loads[0][0], tiling.edge_tiled_loads[0][1]);
  EXPECT_EQ(tiling.edge_tiled_loads[0][0]->hlo(), graph.exchanges[0]);
  EXPECT_EQ(tiling.edge_tiled_loads[0][1]->hlo(), graph.exchanges[0]);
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

std::vector<std::optional<int64_t>> SequentialTileSizes(
    const PeerOpTiling& tiling) {
  std::vector<std::optional<int64_t>> sizes;
  for (const TilingSpace::DimensionInfo& dim :
       tiling.nodes.back().tiled.tiling_space().dimensions()) {
    if (dim.type == TilingSpace::DimensionSemantics::kSequential) {
      sizes.push_back(dim.tile_size);
    }
  }
  return sizes;
}

struct PeerOpTilingCase {
  std::string name;
  std::string hlo;
  std::vector<std::vector<int64_t>> out_tiles;
  std::vector<std::vector<int64_t>> expected_tile_sizes;
  std::optional<int64_t> expected_loop_tile;
};
class PeerOpTilingTest : public PhasedKernelPlanTest,
                         public testing::WithParamInterface<PeerOpTilingCase> {
};

TEST_P(PeerOpTilingTest, TilesPeerOpGraph) {
  const PeerOpTilingCase& tc = GetParam();
  ASSERT_OK_AND_ASSIGN(const HloFusionInstruction* fusion,
                       ParseFusionBody(tc.hlo));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  ASSERT_OK_AND_ASSIGN(PeerOpTiling tiling,
                       TilePeerOpGraph(graph, tc.out_tiles,
                                       kTestMaxTileElements, &mlir_context_));
  ASSERT_EQ(tiling.nodes.size(), tc.expected_tile_sizes.size());
  for (size_t i = 0; i < tiling.nodes.size(); ++i) {
    EXPECT_THAT(tiling.nodes[i].tile_sizes,
                ElementsAreArray(tc.expected_tile_sizes[i]));
  }
  if (tc.expected_loop_tile.has_value()) {
    EXPECT_THAT(SequentialTileSizes(tiling),
                ElementsAre(Optional(*tc.expected_loop_tile)));
  }
}

INSTANTIATE_TEST_SUITE_P(
    PeerOpTilingTests, PeerOpTilingTest,
    testing::ValuesIn<PeerOpTilingCase>({
        {.name = "RoundsOutputTileSizesUpToPowerOfTwo",
         .hlo = PeerHlo(kSingleExchangeBodyHlo, 2, "f32[2,8]"),
         .out_tiles = {{1, 3}},
         .expected_tile_sizes = {{1, 4}, {1, 4}}},
        {.name = "ZeroSizedReduceDim",
         .hlo = PeerHlo(R"(
           add {
             a = f32[] parameter(0)
             b = f32[] parameter(1)
             ROOT s = f32[] add(a, b)
           }
           ENTRY f {
             p0 = f32[2,4] parameter(0)
             p1 = f32[2,0] parameter(1)
             x = f32[2,4] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             z = f32[] constant(0)
             r = f32[2] reduce(p1, z), dimensions={1}, to_apply=add
             b = f32[2,4] broadcast(r), dimensions={0}
             ROOT out = f32[2,4] add(x, b)
           })",
                        2),
         .out_tiles = {{1, 4}},
         .expected_tile_sizes = {{1, 4}, {1, 4}}},
        {.name = "TupleRootWithIndependentOutput",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,8] parameter(0)
             p1 = f32[2,8] parameter(1)
             x = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             neg_x = f32[2,8] negate(x)
             neg_p1 = f32[2,8] negate(p1)
             ROOT t = (f32[2,8], f32[2,8]) tuple(neg_x, neg_p1)
           })",
                        2),
         .out_tiles = {{1, 4}, {2, 8}},
         .expected_tile_sizes = {{1, 4}, {1, 4}, {2, 8}}},
        {.name = "PreservesAndRoundsNonReduceSequentialTileSize",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,6] parameter(0)
             x = f32[2,6] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             p1 = f32[6,4] parameter(1)
             ROOT out = f32[2,4] dot(x, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
           })",
                        2),
         .out_tiles = {{1, 4}},
         .expected_tile_sizes = {{1, 8}, {1, 4}},
         .expected_loop_tile = 8},
        {.name = "AllowsCombinedSubgraphTileAboveMaxElements",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,512,16] parameter(0)
             x = f32[2,512,16] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             p1 = f32[2,16,1024] parameter(1)
             ROOT out = f32[2,512,1024] dot(x, p1), lhs_batch_dims={0},
               lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}
           })",
                        2),
         .out_tiles = {{1, 512, 1024}},
         .expected_tile_sizes = {{1, 512, 16}, {1, 512, 1024}},
         .expected_loop_tile = 16},
    }),
    [](const auto& info) { return info.param.name; });

struct ReduceTilingCase {
  std::string name;
  std::string hlo;
  std::vector<int64_t> out_tile;
  std::vector<int64_t> expected_send_tile;
  std::vector<std::optional<int64_t>> expected_seq_tiles;
};
class ReducePeerOpTilingTest
    : public PhasedKernelPlanTest,
      public testing::WithParamInterface<ReduceTilingCase> {};

TEST_P(ReducePeerOpTilingTest, PicksUnitTileOnlyWhenReducingGpuDim) {
  const ReduceTilingCase& tc = GetParam();
  ASSERT_OK_AND_ASSIGN(const HloFusionInstruction* fusion,
                       ParseFusionBody(tc.hlo));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  ASSERT_OK_AND_ASSIGN(PeerOpTiling tiling,
                       TilePeerOpGraph(graph, {tc.out_tile},
                                       kTestMaxTileElements, &mlir_context_));
  EXPECT_THAT(tiling.nodes[0].tile_sizes,
              ElementsAreArray(tc.expected_send_tile));
  EXPECT_THAT(SequentialTileSizes(tiling),
              ElementsAreArray(tc.expected_seq_tiles));
}

INSTANTIATE_TEST_SUITE_P(ReducePeerOpTilingTests, ReducePeerOpTilingTest,
                         testing::ValuesIn<ReduceTilingCase>({
                             {.name = "GpuDim",
                              .hlo = PeerHlo(R"(
           add {
             a = f32[] parameter(0)
             b = f32[] parameter(1)
             ROOT s = f32[] add(a, b)
           }
           ENTRY f {
             p0 = f32[256] parameter(0)
             r = f32[4,64] reshape(p0)
             ld = f32[4,64] custom-call(r), custom_call_target="%1$s", backend_config=%2$s
             z = f32[] constant(0)
             ROOT out = f32[64] reduce(ld, z), dimensions={0}, to_apply=add
           })",
                                             4),
                              .out_tile = {16},
                              .expected_send_tile = {1, 16},
                              .expected_seq_tiles = {1}},
                             {.name = "NonGpuDim",
                              .hlo = PeerHlo(R"(
           add {
             a = f32[] parameter(0)
             b = f32[] parameter(1)
             ROOT s = f32[] add(a, b)
           }
           ENTRY f {
             p0 = f32[128] parameter(0)
             r = f32[2,64] reshape(p0)
             x = f32[2,64] custom-call(r), custom_call_target="%1$s", backend_config=%2$s
             z = f32[] constant(0)
             ROOT out = f32[2] reduce(x, z), dimensions={1}, to_apply=add
           })",
                                             2),
                              .out_tile = {1},
                              .expected_send_tile = {1, 64},
                              .expected_seq_tiles = {64}},
                             {.name = "TransposedGpuDim",
                              .hlo = PeerHlo(R"(
           add {
             a = f32[] parameter(0)
             b = f32[] parameter(1)
             ROOT s = f32[] add(a, b)
           }
           ENTRY f {
             p0 = f32[256] parameter(0)
             r = f32[4,64] reshape(p0)
             x = f32[4,64] custom-call(r), custom_call_target="%1$s", backend_config=%2$s
             t = f32[64,4] transpose(x), dimensions={1,0}
             z = f32[] constant(0)
             ROOT out = f32[64] reduce(t, z), dimensions={1}, to_apply=add
           })",
                                             4),
                              .out_tile = {16},
                              .expected_send_tile = {1, 16},
                              .expected_seq_tiles = {1}},
                             {.name = "GpuAndNonGpuDims",
                              .hlo = PeerHlo(R"(
           add {
             a = f32[] parameter(0)
             b = f32[] parameter(1)
             ROOT s = f32[] add(a, b)
           }
           ENTRY f {
             p0 = f32[4,8,16] parameter(0)
             x = f32[4,8,16] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             z = f32[] constant(0)
             ROOT out = f32[16] reduce(x, z), dimensions={0,1}, to_apply=add
           })",
                                             4),
                              .out_tile = {8},
                              .expected_send_tile = {1, 8, 8},
                              .expected_seq_tiles = {1, 8}},
                             {.name = "VariadicGpuDim",
                              .hlo = PeerHlo(R"(
           add2 {
             a0 = f32[] parameter(0)
             a1 = f32[] parameter(1)
             b0 = f32[] parameter(2)
             b1 = f32[] parameter(3)
             sum0 = f32[] add(a0, b0)
             sum1 = f32[] add(a1, b1)
             ROOT t = (f32[], f32[]) tuple(sum0, sum1)
           }
           ENTRY f {
             p0 = f32[256] parameter(0)
             r = f32[4,64] reshape(p0)
             ld = f32[4,64] custom-call(r), custom_call_target="%1$s", backend_config=%2$s
             z = f32[] constant(0)
             red = (f32[64], f32[64]) reduce(r, ld, z, z), dimensions={0}, to_apply=add2
             ROOT out = f32[64] get-tuple-element(red), index=0
           })",
                                             4),
                              .out_tile = {16},
                              .expected_send_tile = {1, 16},
                              .expected_seq_tiles = {1}},
                         }),
                         [](const auto& info) { return info.param.name; });

struct PeerAlignmentCase {
  std::string name;
  std::string hlo;
  std::vector<std::vector<int64_t>> out_tiles;
  std::optional<int64_t> expected_peer_dim;
  std::vector<EdgePeerNeed> expected_needs;
  std::vector<int64_t> expected_dim_tile_counts;
  int64_t expected_num_tiles;
  std::optional<int64_t> expected_edge0_loads = std::nullopt;
};
class PeerOpTilingAlignmentTest
    : public PhasedKernelPlanTest,
      public testing::WithParamInterface<PeerAlignmentCase> {};

TEST_P(PeerOpTilingAlignmentTest, ClassifiesPeerDimAndEdgeNeed) {
  const PeerAlignmentCase& tc = GetParam();
  ASSERT_OK_AND_ASSIGN(const HloFusionInstruction* fusion,
                       ParseFusionBody(tc.hlo));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  ASSERT_OK_AND_ASSIGN(PeerOpTiling tiling,
                       TilePeerOpGraph(graph, tc.out_tiles,
                                       kTestMaxTileElements, &mlir_context_));
  EXPECT_EQ(tiling.nodes[0].peer_dim,
            graph.world_size > 1 ? std::optional<int64_t>(0) : std::nullopt);
  EXPECT_EQ(tiling.nodes.back().peer_dim, tc.expected_peer_dim);
  EXPECT_THAT(tiling.nodes.back().dim_tile_counts,
              ElementsAreArray(tc.expected_dim_tile_counts));
  EXPECT_EQ(tiling.nodes.back().num_tiles, tc.expected_num_tiles);
  EXPECT_THAT(tiling.edge_needs, ElementsAreArray(tc.expected_needs));
  if (tc.expected_edge0_loads.has_value()) {
    EXPECT_EQ(tiling.edge_tiled_loads[0].size(), *tc.expected_edge0_loads);
  }
}

constexpr absl::string_view kWorldSizeOneHlo = R"(
  ENTRY f {
    p0 = f32[64] parameter(0)
    b = f32[1,64] broadcast(p0), dimensions={1}
    ld = f32[1,64] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
    ROOT out = f32[64] bitcast(ld)
  })";

constexpr absl::string_view kReduceScatterHlo = R"(
  add {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT s = f32[] add(a, b)
  }
  ENTRY f {
    p0 = f32[256] parameter(0)
    r = f32[4,64] reshape(p0)
    ld = f32[4,64] custom-call(r), custom_call_target="%1$s", backend_config=%2$s
    z = f32[] constant(0)
    ROOT out = f32[64] reduce(ld, z), dimensions={0}, to_apply=add
  })";

INSTANTIATE_TEST_SUITE_P(
    PeerOpTilingAlignmentTests, PeerOpTilingAlignmentTest,
    testing::ValuesIn<PeerAlignmentCase>({
        {.name = "AllGatherDim0",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[64,32] parameter(0)
             b = f32[4,64,32] broadcast(p0), dimensions={1,2}
             ld = f32[4,64,32] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             ROOT out = f32[256,32] bitcast(ld)
           })",
                        4),
         .out_tiles = {{16, 32}},
         .expected_peer_dim = 0,
         .expected_needs = {EdgePeerNeed::kOnePeer},
         .expected_dim_tile_counts = {4, 1},
         .expected_num_tiles = 16},
        {.name = "AllGatherDim1",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[32,64] parameter(0)
             b = f32[4,32,64] broadcast(p0), dimensions={1,2}
             ld = f32[4,32,64] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             tr = f32[32,4,64] transpose(ld), dimensions={1,0,2}
             ROOT out = f32[32,256] reshape(tr)
           })",
                        4),
         .out_tiles = {{32, 16}},
         .expected_peer_dim = 1,
         .expected_needs = {EdgePeerNeed::kOnePeer},
         .expected_dim_tile_counts = {1, 4},
         .expected_num_tiles = 16},
        {.name = "ReduceScatterOverPeerDim",
         .hlo = PeerHlo(kReduceScatterHlo, 4),
         .out_tiles = {{16}},
         .expected_peer_dim = std::nullopt,
         .expected_needs = {EdgePeerNeed::kAllPeers},
         .expected_dim_tile_counts = {4},
         .expected_num_tiles = 4},
        {.name = "ReversePeerDim",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[64] parameter(0)
             b = f32[2,64] broadcast(p0), dimensions={1}
             ld = f32[2,64] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             rev = f32[2,64] reverse(ld), dimensions={0}
             ROOT out = f32[128] reshape(rev)
           })",
                        2),
         .out_tiles = {{16}},
         .expected_peer_dim = std::nullopt,
         .expected_needs = {EdgePeerNeed::kAllPeers},
         .expected_dim_tile_counts = {8},
         .expected_num_tiles = 8},
        {.name = "InnerPeerReshape",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[64] parameter(0)
             b = f32[2,64] broadcast(p0), dimensions={1}
             ld = f32[2,64] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             tr = f32[64,2] transpose(ld), dimensions={1,0}
             ROOT out = f32[128] reshape(tr)
           })",
                        2),
         .out_tiles = {{1}},
         .expected_peer_dim = std::nullopt,
         .expected_needs = {EdgePeerNeed::kAllPeers},
         .expected_dim_tile_counts = {128},
         .expected_num_tiles = 128},
        {.name = "WorldSizeOne",
         .hlo = PeerHlo(kWorldSizeOneHlo, 1),
         .out_tiles = {{16}},
         .expected_peer_dim = std::nullopt,
         .expected_needs = {EdgePeerNeed::kAllPeers},
         .expected_dim_tile_counts = {4},
         .expected_num_tiles = 4},
        {.name = "UnalignedPeerSlice",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[8] parameter(0)
             p1 = f32[8] parameter(1)
             b = f32[2,8] broadcast(p0), dimensions={1}
             ld = f32[2,8] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             r = f32[16] reshape(ld)
             ROOT out = f32[24] concatenate(r, p1), dimensions={0}
           })",
                        2),
         .out_tiles = {{8}},
         .expected_peer_dim = std::nullopt,
         .expected_needs = {EdgePeerNeed::kAllPeers},
         .expected_dim_tile_counts = {3},
         .expected_num_tiles = 3},
        {.name = "TwoExchangesDifferentPeerDims",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,2,64] parameter(0)
             p1 = f32[2,2,64] parameter(1)
             x0 = f32[2,2,64] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             x1 = f32[2,2,64] custom-call(p1), custom_call_target="%1$s", backend_config=%2$s
             tr = f32[2,2,64] transpose(x1), dimensions={1,0,2}
             ROOT out = f32[2,2,64] add(x0, tr)
           })",
                        2),
         .out_tiles = {{1, 1, 64}},
         .expected_peer_dim = std::nullopt,
         .expected_needs = {EdgePeerNeed::kAllPeers, EdgePeerNeed::kAllPeers},
         .expected_dim_tile_counts = {2, 2, 1},
         .expected_num_tiles = 4},
        {.name = "OneEdgeTwoLoadsDifferentDims",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,2,64] parameter(0)
             x0 = f32[2,2,64] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             tr = f32[2,2,64] transpose(x0), dimensions={1,0,2}
             ROOT out = f32[2,2,64] add(x0, tr)
           })",
                        2),
         .out_tiles = {{1, 1, 64}},
         .expected_peer_dim = std::nullopt,
         .expected_needs = {EdgePeerNeed::kAllPeers},
         .expected_dim_tile_counts = {2, 2, 1},
         .expected_num_tiles = 4,
         .expected_edge0_loads = 2},
        {.name = "TwoLoadsSamePeerDimOnOneEdge",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,2,64] parameter(0)
             x0 = f32[2,2,64] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             sl0 = f32[2,1,64] slice(x0), slice={[0:2],[0:1],[0:64]}
             sl1 = f32[2,1,64] slice(x0), slice={[0:2],[1:2],[0:64]}
             ROOT out = f32[2,1,64] add(sl0, sl1)
           })",
                        2),
         .out_tiles = {{1, 1, 64}},
         .expected_peer_dim = 0,
         .expected_needs = {EdgePeerNeed::kOnePeer},
         .expected_dim_tile_counts = {1, 1, 1},
         .expected_num_tiles = 2,
         .expected_edge0_loads = 2},
        {.name = "SendNodeReadsNonZeroPeerDim",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,2,64] parameter(0)
             x0 = f32[2,2,64] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             tr = f32[2,2,64] transpose(x0), dimensions={1,0,2}
             x1 = f32[2,2,64] custom-call(tr), custom_call_target="%1$s", backend_config=%2$s
             ROOT out = f32[2,2,64] negate(x1)
           })",
                        2),
         .out_tiles = {{1, 1, 64}},
         .expected_peer_dim = 0,
         .expected_needs = {EdgePeerNeed::kAllPeers, EdgePeerNeed::kOnePeer},
         .expected_dim_tile_counts = {1, 2, 1},
         .expected_num_tiles = 4},
        {.name = "OneEdgeAlignedAndReversedLoads",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,64] parameter(0)
             x = f32[2,64] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             rev = f32[2,64] reverse(x), dimensions={0}
             ROOT out = f32[2,64] add(x, rev)
           })",
                        2),
         .out_tiles = {{1, 64}},
         .expected_peer_dim = std::nullopt,
         .expected_needs = {EdgePeerNeed::kAllPeers},
         .expected_dim_tile_counts = {2, 1},
         .expected_num_tiles = 2},
        {.name = "AlignedEdgeAndUnalignedEdge",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,64] parameter(0)
             p1 = f32[2,64] parameter(1)
             x0 = f32[2,64] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             x1 = f32[2,64] custom-call(p1), custom_call_target="%1$s", backend_config=%2$s
             rev = f32[2,64] reverse(x1), dimensions={0}
             ROOT out = f32[2,64] add(x0, rev)
           })",
                        2),
         .out_tiles = {{1, 64}},
         .expected_peer_dim = std::nullopt,
         .expected_needs = {EdgePeerNeed::kAllPeers, EdgePeerNeed::kAllPeers},
         .expected_dim_tile_counts = {2, 1},
         .expected_num_tiles = 2},
        {.name = "IndependentOutputHasNoPeerDim",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,64] parameter(0)
             p1 = f32[2,64] parameter(1)
             x = f32[2,64] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             n0 = f32[2,64] negate(x)
             n1 = f32[2,64] negate(p1)
             ROOT t = (f32[2,64], f32[2,64]) tuple(n0, n1)
           })",
                        2),
         .out_tiles = {{1, 64}, {1, 64}},
         .expected_peer_dim = std::nullopt,
         .expected_needs = {EdgePeerNeed::kOnePeer},
         .expected_dim_tile_counts = {2, 1},
         .expected_num_tiles = 2},
    }),
    [](const auto& info) { return info.param.name; });
struct InvalidTilingCase {
  std::string name;
  std::string hlo;
  std::vector<std::vector<int64_t>> out_tiles;
  std::string err;
};
class InvalidPeerOpTilingTest
    : public PhasedKernelPlanTest,
      public testing::WithParamInterface<InvalidTilingCase> {};

TEST_P(InvalidPeerOpTilingTest, RejectsInvalidTiling) {
  const InvalidTilingCase& tc = GetParam();
  ASSERT_OK_AND_ASSIGN(const HloFusionInstruction* fusion,
                       ParseFusionBody(tc.hlo));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  absl::StatusOr<PeerOpTiling> tiling = TilePeerOpGraph(
      graph, tc.out_tiles, kTestMaxTileElements, &mlir_context_);
  EXPECT_THAT(tiling,
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr(tc.err)));
  if (tc.name == "TileExceedsMaxElements" && !tiling.ok()) {
    EXPECT_THAT(tiling.status().GetSourceLocations(),
                AllOf(Not(IsEmpty()),
                      Each(Property(&absl::SourceLocation::file_name,
                                    EndsWith("phased_kernel_plan.cc")))));
  }
}

INSTANTIATE_TEST_SUITE_P(
    InvalidPeerOpTilingTests, InvalidPeerOpTilingTest,
    testing::ValuesIn<InvalidTilingCase>({
        {.name = "OutputTileCountMismatch",
         .hlo = PeerHlo(kSingleExchangeBodyHlo, 2, "f32[2,8]"),
         .out_tiles = {},
         .err = "Expected one output tile per root."},
        {.name = "OutputTileRankMismatch",
         .hlo = PeerHlo(kSingleExchangeBodyHlo, 2, "f32[2,8]"),
         .out_tiles = {{8}},
         .err = "tile rank does not match array shape"},
        {.name = "TileExceedsMaxElements",
         .hlo = PeerHlo(kSingleExchangeBodyHlo, 2, "f32[2,2048,1024]"),
         .out_tiles = {{1, 2048, 1024}},
         .err = "1048576-element limit"},
        {.name = "ZeroSizedDimension",
         .hlo = PeerHlo(kSingleExchangeBodyHlo, 2, "f32[2,0]"),
         .out_tiles = {{1, 1}},
         .err = "shape dims must be > 0"},
        {.name = "TileSpansMultiplePeers",
         .hlo = PeerHlo(kSingleExchangeBodyHlo, 2, "f32[2,8]"),
         .out_tiles = {{2, 8}},
         .err = "Tile spans multiple peers"},
        {.name = "TileSpansMultiplePeersOnSendNode",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,8] parameter(0)
             x = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             ROOT out = f32[2,8] negate(x)
           })",
                        2),
         .out_tiles = {{2, 8}},
         .err = "Tile spans multiple peers"},
        {.name = "ConflictingTilesAcrossReaders",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,64] parameter(0)
             x = f32[2,64] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             n0 = f32[2,64] negate(x)
             n1 = f32[2,64] exponential(x)
             ROOT t = (f32[2,64], f32[2,64]) tuple(n0, n1)
           })",
                        2),
         .out_tiles = {{1, 16}, {1, 32}},
         .err = "Conflicting tiles for"},
        {.name = "ConflictingTilesWithinReader",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,8] parameter(0)
             x = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             tx = f32[8,2] transpose(x), dimensions={1,0}
             ROOT out = f32[2,2] dot(x, tx), lhs_contracting_dims={1}, rhs_contracting_dims={0}
           })",
                        2),
         .out_tiles = {{1, 2}},
         .err = "Conflicting tiles for"},
        {.name = "UndefinedReduceIndexingMap",
         .hlo = PeerHlo(R"(
           add {
             a = f32[] parameter(0)
             b = f32[] parameter(1)
             ROOT s = f32[] add(a, b)
           }
           ENTRY f {
             p0 = f32[256] parameter(0)
             r = f32[4,64] reshape(p0)
             x = f32[4,64] custom-call(r), custom_call_target="%1$s", backend_config=%2$s
             c = f32[4,64] custom-call(x), custom_call_target="opaque"
             z = f32[] constant(0)
             ROOT out = f32[64] reduce(c, z), dimensions={0}, to_apply=add
           })",
                        4),
         .out_tiles = {{16}},
         .err = "Undefined indexing map"},
    }),
    [](const auto& info) { return info.param.name; });

PeerSchedule Schedule(int32_t num_blocks, int32_t num_groups,
                      int32_t start_block, int64_t tiles_per_group) {
  return {.num_blocks = num_blocks,
          .num_groups = num_groups,
          .start_block = start_block,
          .tiles_per_group = tiles_per_group};
}

// One ResolveEdgeBarrier case.
//  - Defaults match a 2-GPU, 4-block, kAllPeers, kSame edge expecting an error
//    (expected == nullopt means InvalidArgumentError).
struct BarrierCase {
  std::string name;
  PeerSchedule producer;
  PeerSchedule consumer;
  EdgePeerNeed need = EdgePeerNeed::kAllPeers;
  TileOrder tile_order = TileOrder::kSame;
  int32_t world_size = 2;
  int64_t grid_size = 4;
  std::optional<BarrierStep> expected = std::nullopt;
};

std::vector<BarrierCase> BarrierCases() {
  constexpr EdgePeerNeed kOnePeer = EdgePeerNeed::kOnePeer;
  constexpr EdgePeerNeed kNone = EdgePeerNeed::kNone;
  constexpr TileOrder kDifferent = TileOrder::kDifferent;
  const BarrierStep symmetric{BarrierMode::kSymmetric, 0};
  const BarrierStep pairwise_1{BarrierMode::kPairwiseSymmetric, 1};
  const BarrierStep pairwise_2{BarrierMode::kPairwiseSymmetric, 2};
  const BarrierStep producer_1{BarrierMode::kProducerSymmetric, 1};
  const BarrierStep producer_2{BarrierMode::kProducerSymmetric, 2};
  // Common 4-tile-per-group schedules on 2 GPUs.
  const PeerSchedule grouped = Schedule(4, 2, 0, 4);
  const PeerSchedule one_per_group = Schedule(2, 2, 0, 4);
  const PeerSchedule one_block = Schedule(1, 1, 0, 4);
  const PeerSchedule two_blocks = Schedule(2, 1, 0, 4);
  const PeerSchedule four_blocks = Schedule(4, 1, 0, 4);
  const PeerSchedule three_groups = Schedule(6, 3, 0, 4);
  return {
      // Pairwise: kOnePeer with matching grouped sender and reader.
      {.name = "Pairwise",
       .producer = grouped,
       .consumer = grouped,
       .need = kOnePeer,
       .expected = pairwise_2},
      {.name = "PairwiseFourGpus",
       .producer = Schedule(8, 4, 0, 4),
       .consumer = Schedule(8, 4, 0, 4),
       .need = kOnePeer,
       .world_size = 4,
       .grid_size = 8,
       .expected = pairwise_2},
      {.name = "PairwiseOneBlockPerGroupTransposed",
       .producer = one_per_group,
       .consumer = one_per_group,
       .need = kOnePeer,
       .tile_order = kDifferent,
       .grid_size = 2,
       .expected = pairwise_1},
      {.name = "PairwiseDoubleGrid",
       .producer = grouped,
       .consumer = grouped,
       .need = kOnePeer,
       .grid_size = 8,
       .expected = pairwise_2},
      {.name = "PairwiseTransposedRejected",
       .producer = grouped,
       .consumer = grouped,
       .need = kOnePeer,
       .tile_order = kDifferent},
      {.name = "PairwiseReaderStart",
       .producer = grouped,
       .consumer = Schedule(4, 2, 1, 4),
       .need = kOnePeer},
      {.name = "PairwiseGridNotMultiple",
       .producer = grouped,
       .consumer = grouped,
       .need = kOnePeer,
       .grid_size = 5},
      {.name = "PairwiseZeroGrid",
       .producer = grouped,
       .consumer = grouped,
       .need = kOnePeer,
       .grid_size = 0},
      {.name = "FewerReaderTiles",
       .producer = grouped,
       .consumer = Schedule(4, 2, 0, 2),
       .need = kOnePeer},
      {.name = "OnePeerUngroupedReader",
       .producer = grouped,
       .consumer = four_blocks,
       .need = kOnePeer},
      // Producer-symmetric: kAllPeers with a grouped sender.
      {.name = "ProducerSymmetric",
       .producer = grouped,
       .consumer = grouped,
       .expected = producer_2},
      {.name = "ProducerSymmetricUngroupedReader",
       .producer = grouped,
       .consumer = two_blocks,
       .expected = producer_2},
      {.name = "OneBlockPerGroupGroupedReader",
       .producer = one_per_group,
       .consumer = one_per_group,
       .tile_order = kDifferent,
       .grid_size = 2,
       .expected = producer_1},
      {.name = "OneBlockPerGroupUngroupedReader",
       .producer = one_per_group,
       .consumer = two_blocks,
       .tile_order = kDifferent,
       .grid_size = 2,
       .expected = producer_1},
      {.name = "ReaderStartsAtBlock1",
       .producer = grouped,
       .consumer = Schedule(4, 2, 1, 4)},
      {.name = "UngroupedReaderBlocksDifferFromStride",
       .producer = grouped,
       .consumer = four_blocks},
      {.name = "GroupedReaderBlocksDifferFromSender",
       .producer = grouped,
       .consumer = one_per_group},
      {.name = "GroupedReaderFewerBlocksThanGpus",
       .producer = one_per_group,
       .consumer = Schedule(1, 2, 0, 4),
       .grid_size = 2},
      {.name = "Stride1MoreReaderBlocksThanSender",
       .producer = one_per_group,
       .consumer = four_blocks},
      // Symmetric: 1 GPU or 1 sender block.
      {.name = "OneSenderBlock",
       .producer = one_block,
       .consumer = one_block,
       .tile_order = kDifferent,
       .grid_size = 1,
       .expected = symmetric},
      {.name = "OneGpu",
       .producer = two_blocks,
       .consumer = two_blocks,
       .world_size = 1,
       .grid_size = 2,
       .expected = symmetric},
      {.name = "ReaderStartsAtBlock1On1Gpu",
       .producer = two_blocks,
       .consumer = Schedule(2, 1, 1, 4),
       .world_size = 1,
       .grid_size = 2},
      {.name = "SymmetricBlockCountMismatch",
       .producer = one_block,
       .consumer = two_blocks,
       .grid_size = 2},
      {.name = "SymmetricGridSmallerThanBlocks",
       .producer = two_blocks,
       .consumer = two_blocks,
       .world_size = 1,
       .grid_size = 1},
      {.name = "UngroupedOnManyGpus",
       .producer = four_blocks,
       .consumer = four_blocks},
      // Invalid inputs or non-GPU edges.
      {.name = "NoPeerNeed",
       .producer = grouped,
       .consumer = grouped,
       .need = kNone},
      {.name = "NoPeerNeedOn1Gpu",
       .producer = two_blocks,
       .consumer = two_blocks,
       .need = kNone,
       .world_size = 1,
       .grid_size = 2},
      {.name = "ThreeGroupsOn2Gpus",
       .producer = three_groups,
       .consumer = three_groups,
       .need = kOnePeer,
       .grid_size = 6},
      {.name = "ZeroGpus",
       .producer = two_blocks,
       .consumer = two_blocks,
       .world_size = 0,
       .grid_size = 2},
      {.name = "GroupedSenderBlocksNotMultipleOfWorldSize",
       .producer = Schedule(3, 2, 0, 4),
       .consumer = Schedule(3, 2, 0, 4),
       .need = kOnePeer,
       .grid_size = 6},
  };
}

class ResolveEdgeBarrierTest : public testing::TestWithParam<BarrierCase> {};

TEST_P(ResolveEdgeBarrierTest, PicksCheapestSafeBarrier) {
  const BarrierCase& test_case = GetParam();
  absl::StatusOr<BarrierStep> got = ResolveEdgeBarrier(
      test_case.producer, test_case.consumer, test_case.need,
      test_case.tile_order, test_case.world_size, test_case.grid_size);
  if (test_case.expected.has_value()) {
    EXPECT_THAT(got,
                IsOkAndHolds(FieldsAre(test_case.expected->mode,
                                       test_case.expected->signal_stride)));
  } else {
    EXPECT_THAT(got, StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

INSTANTIATE_TEST_SUITE_P(ResolveEdgeBarrierTests, ResolveEdgeBarrierTest,
                         testing::ValuesIn(BarrierCases()),
                         [](const auto& info) { return info.param.name; });

TEST_F(PhasedKernelPlanTest, MergeEdgeBarriers) {
  const BarrierStep pairwise{BarrierMode::kPairwiseSymmetric, 2};
  const BarrierStep producer_symmetric{BarrierMode::kProducerSymmetric, 2};
  const BarrierStep consumer_symmetric{BarrierMode::kConsumerSymmetric, 2};
  const BarrierStep symmetric{BarrierMode::kSymmetric, 0};
  EXPECT_THAT(MergeEdgeBarriers(pairwise, pairwise),
              Optional(FieldsAre(BarrierMode::kPairwiseSymmetric, 2)));
  EXPECT_THAT(MergeEdgeBarriers(symmetric, symmetric),
              Optional(FieldsAre(BarrierMode::kSymmetric, 0)));
  EXPECT_THAT(MergeEdgeBarriers(pairwise, producer_symmetric),
              Optional(FieldsAre(BarrierMode::kProducerSymmetric, 2)));
  EXPECT_THAT(MergeEdgeBarriers(producer_symmetric, pairwise),
              Optional(FieldsAre(BarrierMode::kProducerSymmetric, 2)));
  const std::vector<std::pair<BarrierStep, BarrierStep>> incompatible = {
      {pairwise, {BarrierMode::kPairwiseSymmetric, 1}},
      {pairwise, {BarrierMode::kProducerSymmetric, 1}},
      {symmetric, producer_symmetric},
      {pairwise, symmetric},
      {pairwise, consumer_symmetric},
      {producer_symmetric, consumer_symmetric},
      {symmetric, {BarrierMode::kPairwiseSymmetric, 0}},
      {symmetric, {BarrierMode::kProducerSymmetric, 0}},
  };
  for (const auto& [a, b] : incompatible) {
    EXPECT_EQ(MergeEdgeBarriers(a, b), std::nullopt);
  }
}

// One CompareTileOrder case (checks edge 0).
//  - out_tile: tile size of the fusion output.
//  - hlo must have at least one @all_to_all edge.
struct TileOrderCase {
  std::string name;
  std::string hlo;
  std::vector<int64_t> out_tile;
  TileOrder expected_order;
};

class CompareTileOrderTest : public PhasedKernelPlanTest,
                             public testing::WithParamInterface<TileOrderCase> {
};

TEST_P(CompareTileOrderTest, MatchesSenderAndReaderTileOrder) {
  const TileOrderCase& test_case = GetParam();
  ASSERT_OK_AND_ASSIGN(const HloFusionInstruction* fusion,
                       ParseFusionBody(test_case.hlo));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  ASSERT_OK_AND_ASSIGN(PeerOpTiling tiling,
                       TilePeerOpGraph(graph, {test_case.out_tile},
                                       kTestMaxTileElements, &mlir_context_));
  ASSERT_THAT(graph.edges, Not(IsEmpty()));
  ASSERT_THAT(tiling.edge_tiled_loads[0], Not(IsEmpty()));
  EXPECT_EQ(CompareTileOrder(graph, tiling, /*edge_index=*/0),
            test_case.expected_order);
}

// 1-D exchange on 2 GPUs; %3$s is the rest of the body after `ld`.
constexpr absl::string_view kExchange64Hlo = R"(
  ENTRY f {
    p0 = f32[64] parameter(0)
    b = f32[2,64] broadcast(p0), dimensions={1}
    ld = f32[2,64] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
    %3$s
  })";

// 2 GPUs, f32[128,64] reduced over dim 1; %3$s is extra reduce attributes.
constexpr absl::string_view kReduceRowsHlo = R"(
  add {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT s = f32[] add(a, b)
  }
  ENTRY f {
    p0 = f32[64,64] parameter(0)
    b = f32[2,64,64] broadcast(p0), dimensions={1,2}
    ld = f32[2,64,64] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
    r = f32[128,64] reshape(ld)
    z = f32[] constant(0)
    ROOT out = f32[128] reduce(r, z), dimensions={1}, to_apply=add%3$s
  })";

INSTANTIATE_TEST_SUITE_P(
    CompareTileOrderTests, CompareTileOrderTest,
    testing::ValuesIn<TileOrderCase>({
        {.name = "NestedReshape4x4x8To128",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[4,4,8] parameter(0)
             b = f32[2,4,4,8] broadcast(p0), dimensions={1,2,3}
             ld = f32[2,4,4,8] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             ROOT out = f32[256] bitcast(ld)
           })",
                        2),
         .out_tile = {8},
         .expected_order = TileOrder::kSame},
        {.name = "NestedReshape2x4x8To64",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,4,8] parameter(0)
             b = f32[2,2,4,8] broadcast(p0), dimensions={1,2,3}
             ld = f32[2,2,4,8] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             ROOT out = f32[128] bitcast(ld)
           })",
                        2),
         .out_tile = {1},
         .expected_order = TileOrder::kSame},
        {.name = "AllGatherDim1",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[64,16] parameter(0)
             b = f32[2,64,16] broadcast(p0), dimensions={1,2}
             ld = f32[2,64,16] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             tr = f32[64,2,16] transpose(ld), dimensions={1,0,2}
             ROOT out = f32[64,32] reshape(tr)
           })",
                        2),
         .out_tile = {16, 8},
         .expected_order = TileOrder::kSame},
        {.name = "ReduceScatter",
         .hlo = PeerHlo(kReduceScatterHlo, 4),
         .out_tile = {16},
         .expected_order = TileOrder::kSame},
        {.name = "SingleStepReduceOverDataDim",
         .hlo = PeerHlo(kReduceRowsHlo, 2, ""),
         .out_tile = {16},
         .expected_order = TileOrder::kSame},
        // 4 reduce steps of 16 columns: one reader tile reads 4 sender tiles.
        {.name = "RejectsMultiStepReduceOverDataDim",
         .hlo = PeerHlo(kReduceRowsHlo, 2,
                        R"(, backend_config={"sizes":["16"]})"),
         .out_tile = {64},
         .expected_order = TileOrder::kDifferent},
        {.name = "RejectsGpuDimInDataOffset",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,2,64] parameter(0)
             x0 = f32[2,2,64] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             tr = f32[2,2,64] transpose(x0), dimensions={1,0,2}
             sl = f32[2,1,64] slice(tr), slice={[0:2],[0:1],[0:64]}
             x1 = f32[2,1,64] custom-call(sl), custom_call_target="%1$s", backend_config=%2$s
             ROOT out = f32[2,1,64] negate(x1)
           })",
                        2),
         .out_tile = {1, 1, 64},
         .expected_order = TileOrder::kDifferent},
        {.name = "WorldSizeOne",
         .hlo = PeerHlo(kWorldSizeOneHlo, 1),
         .out_tile = {16},
         .expected_order = TileOrder::kSame},
        {.name = "RejectsRuntimeOffset",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[64] parameter(0)
             p1 = s32[] parameter(1)
             b = f32[2,64] broadcast(p0), dimensions={1}
             ld = f32[2,64] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             z = s32[] constant(0)
             ds = f32[2,32] dynamic-slice(ld, z, p1), dynamic_slice_sizes={2,32}
             ROOT out = f32[64] reshape(ds)
           })",
                        2),
         .out_tile = {16},
         .expected_order = TileOrder::kDifferent},
        {.name = "RejectsTransposedDataDims",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[32,32] parameter(0)
             b = f32[2,32,32] broadcast(p0), dimensions={1,2}
             ld = f32[2,32,32] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             tr = f32[2,32,32] transpose(ld), dimensions={0,2,1}
             ROOT out = f32[64,32] bitcast(tr)
           })",
                        2),
         .out_tile = {16, 16},
         .expected_order = TileOrder::kDifferent},
        {.name = "Exchange64Reshape",
         .hlo = PeerHlo(kExchange64Hlo, 2, "ROOT out = f32[128] reshape(ld)"),
         .out_tile = {16},
         .expected_order = TileOrder::kSame},
        {.name = "RejectsReverseDataDim",
         .hlo = PeerHlo(kExchange64Hlo, 2,
                        R"(rev = f32[2,64] reverse(ld), dimensions={1}
                           ROOT out = f32[128] reshape(rev))"),
         .out_tile = {16},
         .expected_order = TileOrder::kDifferent},
        {.name = "RejectsUnalignedSlice",
         .hlo = PeerHlo(kExchange64Hlo, 2,
                        R"(sl = f32[2,32] slice(ld), slice={[0:2],[8:40]}
                           ROOT out = f32[64] reshape(sl))"),
         .out_tile = {16},
         .expected_order = TileOrder::kDifferent},
        {.name = "RejectsStridedLoad",
         .hlo = PeerHlo(kExchange64Hlo, 2,
                        R"(sl = f32[2,32] slice(ld), slice={[0:2],[0:64:2]}
                           ROOT out = f32[64] reshape(sl))"),
         .out_tile = {32},
         .expected_order = TileOrder::kDifferent},
        {.name = "RejectsMultiLoadSecondLoadReversed",
         .hlo = PeerHlo(kExchange64Hlo, 2,
                        R"(rev = f32[2,64] reverse(ld), dimensions={1}
                           sum = f32[2,64] add(ld, rev)
                           ROOT out = f32[128] reshape(sum))"),
         .out_tile = {16},
         .expected_order = TileOrder::kDifferent},
        {.name = "RejectsZeroSizedSequentialDim",
         .hlo = PeerHlo(R"(
           add {
             a = f32[] parameter(0)
             b = f32[] parameter(1)
             ROOT s = f32[] add(a, b)
           }
           ENTRY f {
             p0 = f32[2,4] parameter(0)
             p1 = f32[2,0] parameter(1)
             x = f32[2,4] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             rev = f32[2,4] reverse(x), dimensions={1}
             z = f32[] constant(0)
             r = f32[2] reduce(p1, z), dimensions={1}, to_apply=add
             b = f32[2,4] broadcast(r), dimensions={0}
             ROOT out = f32[2,4] add(rev, b)
           })",
                        2),
         .out_tile = {1, 1},
         .expected_order = TileOrder::kDifferent},
    }),
    [](const auto& info) { return info.param.name; });

struct SchedulePhasesCase {
  std::string name;
  std::string hlo;
  std::vector<std::vector<int64_t>> out_tiles;
  int64_t max_num_blocks;
  std::vector<std::vector<ComputePhase>> expected_stages;
};
class SchedulePhasesTest
    : public PhasedKernelPlanTest,
      public testing::WithParamInterface<SchedulePhasesCase> {};

TEST_P(SchedulePhasesTest, SplitsStagesAndAssignsBlocks) {
  const SchedulePhasesCase& test_case = GetParam();
  ASSERT_OK_AND_ASSIGN(const HloFusionInstruction* fusion,
                       ParseFusionBody(test_case.hlo));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  ASSERT_OK_AND_ASSIGN(PeerOpTiling tiling,
                       TilePeerOpGraph(graph, test_case.out_tiles,
                                       kTestMaxTileElements, &mlir_context_));
  ASSERT_OK_AND_ASSIGN(std::vector<ComputeStep> stages,
                       SchedulePhases(graph, tiling, test_case.max_num_blocks));
  ASSERT_EQ(stages.size(), test_case.expected_stages.size());
  for (size_t s = 0; s < stages.size(); ++s) {
    const std::vector<ComputePhase>& got = stages[s].phases;
    const std::vector<ComputePhase>& want = test_case.expected_stages[s];
    ASSERT_EQ(got.size(), want.size()) << "stage " << s;
    for (size_t p = 0; p < got.size(); ++p) {
      SCOPED_TRACE(absl::StrCat("stage ", s, ", phase ", p));
      EXPECT_EQ(got[p].node_ids, want[p].node_ids);
      const PeerSchedule& sched = want[p].schedule;
      EXPECT_THAT(got[p].schedule, FieldsAre(sched.num_blocks, sched.num_groups,
                                             sched.start_block, sched.group_dim,
                                             sched.tiles_per_group));
    }
  }
}

// Three exchanges in stage 0 feeding two outputs in stage 1.
constexpr absl::string_view kThreeExchangesHlo = R"(
  ENTRY f {
    p0 = f32[2,32] parameter(0)
    x0 = f32[2,32] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    x1 = f32[2,32] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    x2 = f32[2,32] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    s = f32[2,32] add(x0, x1)
    ROOT t = (f32[2,32], f32[2,32]) tuple(s, x2)
  })";

INSTANTIATE_TEST_SUITE_P(
    SchedulePhasesTests, SchedulePhasesTest,
    testing::ValuesIn<SchedulePhasesCase>({
        {.name = "WorldSizeOne",
         .hlo = PeerHlo(kWorldSizeOneHlo, 1),
         .out_tiles = {{16}},
         .max_num_blocks = std::numeric_limits<int32_t>::max(),
         .expected_stages = {
             {{.schedule = {
                   .num_blocks = 4, .num_groups = 1, .tiles_per_group = 4},
               .node_ids = {0}}},
             {{.schedule = {
                   .num_blocks = 4, .num_groups = 1, .tiles_per_group = 4},
               .node_ids = {1}}}}},
        {.name = "SplitByDistinctPeerDims",
         .hlo = PeerHlo(kExchange64Hlo, 2,
                        "tr = f32[64,2] transpose(ld), dimensions={1,0}\n"
                        "ROOT t = (f32[2,64], f32[64,2]) tuple(ld, tr)"),
         .out_tiles = {{1, 2}, {2, 1}},
         .max_num_blocks = 128,
         .expected_stages = {
             {{.schedule = {
                   .num_blocks = 64, .num_groups = 2, .tiles_per_group = 32},
               .node_ids = {0}}},
             {{.schedule = {
                   .num_blocks = 128, .num_groups = 2, .tiles_per_group = 32},
               .node_ids = {1}},
              {.schedule = {.num_blocks = 128,
                            .num_groups = 2,
                            .start_block = 32,
                            .group_dim = 1,
                            .tiles_per_group = 32},
               .node_ids = {2}}}}},
        {.name = "UnsplitReduceScatter",
         .hlo = PeerHlo(kReduceScatterHlo, 4),
         .out_tiles = {{16}},
         .max_num_blocks = 128,
         .expected_stages = {
             {{.schedule = {
                   .num_blocks = 16, .num_groups = 4, .tiles_per_group = 4},
               .node_ids = {0}}},
             {{.schedule = {
                   .num_blocks = 4, .num_groups = 1, .tiles_per_group = 4},
               .node_ids = {1}}}}},
        {.name = "CapsSplitAndUnsplitBlocks",
         .hlo = PeerHlo(kReduceScatterHlo, 4),
         .out_tiles = {{8}},
         .max_num_blocks = 4,
         .expected_stages = {
             {{.schedule = {
                   .num_blocks = 4, .num_groups = 4, .tiles_per_group = 8},
               .node_ids = {0}}},
             {{.schedule = {
                   .num_blocks = 4, .num_groups = 1, .tiles_per_group = 8},
               .node_ids = {1}}}}},
        {.name = "RoundsCappedSplitBlocksDownToMultipleOfWorldSize",
         .hlo = PeerHlo(kReduceScatterHlo, 4),
         .out_tiles = {{4}},
         .max_num_blocks = 10,
         .expected_stages = {
             {{.schedule = {
                   .num_blocks = 8, .num_groups = 4, .tiles_per_group = 16},
               .node_ids = {0}}},
             {{.schedule = {
                   .num_blocks = 10, .num_groups = 1, .tiles_per_group = 16},
               .node_ids = {1}}}}},
        {.name = "ThreePhasesInOneStageRotateStartBlock",
         .hlo = PeerHlo(kThreeExchangesHlo, 2),
         .out_tiles = {{1, 16}, {1, 32}},
         .max_num_blocks = 6,
         .expected_stages = {
             {{.schedule = {
                   .num_blocks = 6, .num_groups = 2, .tiles_per_group = 2},
               .node_ids = {0}},
              {.schedule = {.num_blocks = 6,
                            .num_groups = 2,
                            .start_block = 2,
                            .tiles_per_group = 2},
               .node_ids = {1}},
              {.schedule = {.num_blocks = 6,
                            .num_groups = 2,
                            .start_block = 1,
                            .tiles_per_group = 1},
               .node_ids = {3}}},
             {{.schedule = {
                   .num_blocks = 6, .num_groups = 2, .tiles_per_group = 2},
               .node_ids = {2}},
              {.schedule = {.num_blocks = 6,
                            .num_groups = 2,
                            .start_block = 2,
                            .tiles_per_group = 1},
               .node_ids = {4}}}}},
        {.name = "SumsMultiplePhasesBelowCap",
         .hlo = PeerHlo(kThreeExchangesHlo, 2),
         .out_tiles = {{1, 16}, {1, 32}},
         .max_num_blocks = 128,
         .expected_stages = {
             {{.schedule = {
                   .num_blocks = 10, .num_groups = 2, .tiles_per_group = 2},
               .node_ids = {0}},
              {.schedule = {.num_blocks = 10,
                            .num_groups = 2,
                            .start_block = 2,
                            .tiles_per_group = 2},
               .node_ids = {1}},
              {.schedule = {.num_blocks = 10,
                            .num_groups = 2,
                            .start_block = 4,
                            .tiles_per_group = 1},
               .node_ids = {3}}},
             {{.schedule = {
                   .num_blocks = 6, .num_groups = 2, .tiles_per_group = 2},
               .node_ids = {2}},
              {.schedule = {.num_blocks = 6,
                            .num_groups = 2,
                            .start_block = 2,
                            .tiles_per_group = 1},
               .node_ids = {4}}}}},
        {.name = "ExactInt32MaxTilesPerBlock",
         .hlo = PeerHlo(kSingleExchangeBodyHlo, 1, "f32[1,2147483647]"),
         .out_tiles = {{1, 1}},
         .max_num_blocks = 1,
         .expected_stages = {{{.schedule = {.num_blocks = 1,
                                            .num_groups = 1,
                                            .tiles_per_group = 2147483647},
                               .node_ids = {0}}},
                             {{.schedule = {.num_blocks = 1,
                                            .num_groups = 1,
                                            .tiles_per_group = 2147483647},
                               .node_ids = {1}}}}},
        {.name = "ExactInt32MaxTilesPerBlockAcrossMultipleBlocksAndGpus",
         .hlo = PeerHlo(kSingleExchangeBodyHlo, 2, "f32[2,4294967294]"),
         .out_tiles = {{1, 1}},
         .max_num_blocks = 4,
         .expected_stages = {
             {{.schedule = {.num_blocks = 4,
                            .num_groups = 2,
                            .tiles_per_group = int64_t{4294967294}},
               .node_ids = {0}}},
             {{.schedule = {.num_blocks = 4,
                            .num_groups = 2,
                            .tiles_per_group = int64_t{4294967294}},
               .node_ids = {1}}}}},
    }),
    [](const auto& info) { return info.param.name; });

struct InvalidSchedulePhasesCase {
  std::string name;
  std::string hlo;
  std::vector<std::vector<int64_t>> out_tiles;
  int64_t max_num_blocks;
  absl::StatusCode expected_status = absl::StatusCode::kInvalidArgument;
  std::string expected_error;
};
class InvalidSchedulePhasesTest
    : public PhasedKernelPlanTest,
      public testing::WithParamInterface<InvalidSchedulePhasesCase> {};

TEST_P(InvalidSchedulePhasesTest, RejectsInvalidSchedule) {
  const InvalidSchedulePhasesCase& test_case = GetParam();
  ASSERT_OK_AND_ASSIGN(const HloFusionInstruction* fusion,
                       ParseFusionBody(test_case.hlo));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  ASSERT_OK_AND_ASSIGN(PeerOpTiling tiling,
                       TilePeerOpGraph(graph, test_case.out_tiles,
                                       kTestMaxTileElements, &mlir_context_));
  EXPECT_THAT(
      SchedulePhases(graph, tiling, test_case.max_num_blocks),
      StatusIs(test_case.expected_status, HasSubstr(test_case.expected_error)));
}

INSTANTIATE_TEST_SUITE_P(
    InvalidSchedulePhasesTests, InvalidSchedulePhasesTest,
    testing::ValuesIn<InvalidSchedulePhasesCase>({
        {.name = "RejectsNonPositiveMaxBlocks",
         .hlo = PeerHlo(kWorldSizeOneHlo, 1),
         .out_tiles = {{16}},
         .max_num_blocks = 0,
         .expected_error = "max_num_blocks"},
        {.name = "RejectsMaxBlocksOverInt32Max",
         .hlo = PeerHlo(kWorldSizeOneHlo, 1),
         .out_tiles = {{16}},
         .max_num_blocks = int64_t{std::numeric_limits<int32_t>::max()} + 1,
         .expected_error = "max_num_blocks"},
        {.name = "RejectsWorldSizeExceedsMaxBlocks",
         .hlo = PeerHlo(kSingleExchangeBodyHlo, 2, "f32[2,16]"),
         .out_tiles = {{1, 16}},
         .max_num_blocks = 1,
         .expected_error = "Cannot fit plan"},
        {.name = "RejectsMixedSplitAndUnsplitStage",
         .hlo = PeerHlo(kExchange64Hlo, 2,
                        "n = f32[64] negate(p0)\n"
                        "ROOT t = (f32[2,64], f32[64]) tuple(ld, n)"),
         .out_tiles = {{1, 64}, {64}},
         .max_num_blocks = 128,
         .expected_status = absl::StatusCode::kUnimplemented,
         .expected_error = "Mixed GPU-split and unsplit"},
        {.name = "RejectsMixedUnsplitAndSplitStage",
         .hlo = PeerHlo(kExchange64Hlo, 2,
                        "n = f32[64] negate(p0)\n"
                        "ROOT t = (f32[64], f32[2,64]) tuple(n, ld)"),
         .out_tiles = {{64}, {1, 64}},
         .max_num_blocks = 128,
         .expected_status = absl::StatusCode::kUnimplemented,
         .expected_error = "Mixed GPU-split and unsplit"},
        {.name = "RejectsMoreThanInt32MaxTilesPerBlock",
         .hlo = PeerHlo(kSingleExchangeBodyHlo, 1, "f32[1,4294967295]"),
         .out_tiles = {{1, 1}},
         .max_num_blocks = 2,
         .expected_error = "INT32_MAX tiles per block"},
    }),
    [](const auto& info) { return info.param.name; });

// One BuildPhasedKernelPlan case.
//  - Non-empty `expected_error` expects InvalidArgumentError containing it.
//  - Otherwise expects `expected_steps` in plan order (node ids for a compute
//    step, or a BarrierStep), and `grid_size == expected_grid_size`.
struct BuildPlanCase {
  std::string name;
  std::string hlo;
  std::vector<std::vector<int64_t>> out_tiles;
  std::optional<int32_t> max_num_blocks;
  int64_t expected_grid_size = 0;
  std::vector<std::variant<std::vector<int32_t>, BarrierStep>> expected_steps;
  std::string expected_error;
};

class BuildPhasedKernelPlanTest
    : public PhasedKernelPlanTest,
      public testing::WithParamInterface<BuildPlanCase> {};

TEST_P(BuildPhasedKernelPlanTest, BuildsStagesAndBarriers) {
  const BuildPlanCase& tc = GetParam();
  PhasedKernelPlanOptions options;
  if (tc.max_num_blocks.has_value()) {
    options.max_num_blocks = *tc.max_num_blocks;
  }
  absl::StatusOr<PhasedKernelPlan> plan =
      PlanHlo(tc.hlo, tc.out_tiles, options);
  if (!tc.expected_error.empty()) {
    EXPECT_THAT(plan, StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr(tc.expected_error)));
    return;
  }
  ASSERT_OK(plan);
  EXPECT_EQ(plan->grid_size, tc.expected_grid_size);
  auto match_stage = [](const std::vector<int32_t>& ids) {
    std::vector<testing::Matcher<const ComputePhase&>> phases;
    phases.reserve(ids.size());
    for (int32_t id : ids) {
      phases.push_back(Field(&ComputePhase::node_ids, ElementsAre(id)));
    }
    return VariantWith<ComputeStep>(
        Field(&ComputeStep::phases, ElementsAreArray(phases)));
  };
  std::vector<testing::Matcher<const PhasedKernelStep&>> want;
  want.reserve(tc.expected_steps.size());
  for (const auto& step : tc.expected_steps) {
    if (const auto* b = std::get_if<BarrierStep>(&step)) {
      want.push_back(
          VariantWith<BarrierStep>(FieldsAre(b->mode, b->signal_stride)));
    } else {
      want.push_back(match_stage(std::get<std::vector<int32_t>>(step)));
    }
  }
  EXPECT_THAT(plan->steps, ElementsAreArray(want));
}

INSTANTIATE_TEST_SUITE_P(
    BuildPhasedKernelPlanTests, BuildPhasedKernelPlanTest,
    testing::ValuesIn<BuildPlanCase>({
        {.name = "AllToAllRootIsSplitIntoSendAndOutput",
         .hlo = PeerHlo(kSingleExchangeBodyHlo, 2, "f32[2,8]"),
         .out_tiles = {{1, 8}},
         .expected_grid_size = 2,
         .expected_steps = {std::vector<int32_t>{0},
                            BarrierStep{BarrierMode::kPairwiseSymmetric, 1},
                            std::vector<int32_t>{1}}},
        {.name = "ReduceScatterProducerSymmetric",
         .hlo = PeerHlo(kReduceScatterHlo, 4),
         .out_tiles = {{16}},
         .expected_grid_size = 16,
         .expected_steps = {std::vector<int32_t>{0},
                            BarrierStep{BarrierMode::kProducerSymmetric, 4},
                            std::vector<int32_t>{1}}},
        {.name = "WorldSizeOneSymmetric",
         .hlo = PeerHlo(kWorldSizeOneHlo, 1),
         .out_tiles = {{16}},
         .expected_grid_size = 4,
         .expected_steps = {std::vector<int32_t>{0},
                            BarrierStep{BarrierMode::kSymmetric, 0},
                            std::vector<int32_t>{1}}},
        {.name = "MergesPairwiseAndProducerSymmetric",
         .hlo = PeerHlo(R"(
           add {
             a = f32[] parameter(0)
             b = f32[] parameter(1)
             ROOT s = f32[] add(a, b)
           }
           ENTRY f {
             p0 = f32[64] parameter(0)
             b = f32[2,64] broadcast(p0), dimensions={1}
             x0 = f32[2,64] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             x1 = f32[2,64] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             z = f32[] constant(0)
             red = f32[64] reduce(x1, z), dimensions={0}, to_apply=add
             rb = f32[2,64] broadcast(red), dimensions={1}
             sum = f32[2,64] add(x0, rb)
             x2 = f32[2,64] custom-call(sum), custom_call_target="%1$s", backend_config=%2$s
             ROOT out = f32[64] reduce(x2, z), dimensions={0}, to_apply=add
           })",
                        2),
         .out_tiles = {{16}},
         .max_num_blocks = 8,
         .expected_grid_size = 8,
         .expected_steps = {std::vector<int32_t>{0, 1},
                            BarrierStep{BarrierMode::kProducerSymmetric, 4},
                            std::vector<int32_t>{2},
                            BarrierStep{BarrierMode::kProducerSymmetric, 4},
                            std::vector<int32_t>{3}}},
        {.name = "MultiStageCompatiblePairwiseBarriers",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[64] parameter(0)
             b = f32[2,64] broadcast(p0), dimensions={1}
             ld0 = f32[2,64] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             neg = f32[2,64] negate(ld0)
             ld1 = f32[2,64] custom-call(neg), custom_call_target="%1$s", backend_config=%2$s
             ROOT out = f32[128] bitcast(ld1)
           })",
                        2),
         .out_tiles = {{16}},
         .expected_grid_size = 8,
         .expected_steps = {std::vector<int32_t>{0},
                            BarrierStep{BarrierMode::kPairwiseSymmetric, 4},
                            std::vector<int32_t>{1},
                            BarrierStep{BarrierMode::kPairwiseSymmetric, 4},
                            std::vector<int32_t>{2}}},
        {.name = "PromotesPairwiseToProducerSymmetricAcrossBoundaries",
         .hlo = PeerHlo(R"(
           add {
             a = f32[] parameter(0)
             b = f32[] parameter(1)
             ROOT s = f32[] add(a, b)
           }
           ENTRY f {
             p0 = f32[64] parameter(0)
             b = f32[2,64] broadcast(p0), dimensions={1}
             x0 = f32[2,64] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             neg = f32[2,64] negate(x0)
             x1 = f32[2,64] custom-call(neg), custom_call_target="%1$s", backend_config=%2$s
             z = f32[] constant(0)
             ROOT out = f32[64] reduce(x1, z), dimensions={0}, to_apply=add
           })",
                        2),
         .out_tiles = {{16}},
         .expected_grid_size = 8,
         .expected_steps = {std::vector<int32_t>{0},
                            BarrierStep{BarrierMode::kProducerSymmetric, 4},
                            std::vector<int32_t>{1},
                            BarrierStep{BarrierMode::kProducerSymmetric, 4},
                            std::vector<int32_t>{2}}},
        {.name = "PromotesProducerThenPairwiseToProducerSymmetric",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[16] parameter(0)
             r0 = f32[2,8] reshape(p0)
             ld0 = f32[2,8] custom-call(r0), custom_call_target="%1$s", backend_config=%2$s
             rev = f32[2,8] reverse(ld0), dimensions={0}
             rs = f32[16] reshape(rev)
             sl = f32[8] slice(rs), slice={[0:8]}
             b1 = f32[2,8] broadcast(sl), dimensions={1}
             ld1 = f32[2,8] custom-call(b1), custom_call_target="%1$s", backend_config=%2$s
             ROOT out = f32[16] bitcast(ld1)
           })",
                        2),
         .out_tiles = {{8}},
         .expected_grid_size = 2,
         .expected_steps = {std::vector<int32_t>{0},
                            BarrierStep{BarrierMode::kProducerSymmetric, 1},
                            std::vector<int32_t>{1},
                            BarrierStep{BarrierMode::kProducerSymmetric, 1},
                            std::vector<int32_t>{2}}},
        {.name = "MultiPhaseStagesWithMatchingRotatedStarts",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,32] parameter(0)
             x0 = f32[2,32] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             x1 = f32[2,32] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             ROOT t = (f32[2,32], f32[2,32]) tuple(x0, x1)
           })",
                        2),
         .out_tiles = {{1, 32}, {1, 32}},
         .expected_grid_size = 4,
         .expected_steps = {std::vector<int32_t>{0, 2},
                            BarrierStep{BarrierMode::kPairwiseSymmetric, 2},
                            std::vector<int32_t>{1, 3}}},
        {.name = "RejectsReverseDataDim",
         .hlo = PeerHlo(kExchange64Hlo, 2,
                        "rev = f32[2,64] reverse(ld), dimensions={1}\n"
                        "ROOT out = f32[128] reshape(rev)"),
         .out_tiles = {{16}},
         .expected_error = "No valid barrier mode"},
        {.name = "RejectsMismatchedStartBlockInSecondPhase",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[2,32] parameter(0)
             x0 = f32[2,32] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             x1 = f32[2,32] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             n0 = f32[2,32] negate(x0)
             a0 = f32[2,32] add(x0, x1)
             ROOT t = (f32[2,32], f32[2,32]) tuple(n0, a0)
           })",
                        2),
         .out_tiles = {{1, 32}, {1, 32}},
         .expected_error = "No valid barrier mode"},
    }),
    [](const auto& info) { return info.param.name; });

struct ExpectedPhase {
  std::optional<PeerSchedule> schedule;
  int32_t unroll_factor = 1;
  std::vector<int32_t> node_ids;
  std::optional<int32_t> max_count;
  std::optional<int32_t> tiles_per_step;
  std::optional<std::vector<size_t>> expected_schedule_ranks;
  std::optional<std::vector<int64_t>> expected_first;
  std::optional<std::vector<int64_t>> expected_count;
};

struct OutputPhasePlanCase {
  std::string name;
  std::string hlo;
  std::vector<std::vector<int64_t>> out_tiles;
  int32_t max_num_blocks = 2;
  PhaseCombining phase_combining = PhaseCombining::kBatch;
  // Default budget below any tile size keeps batching rows at unroll_factor = 1
  // so only the dedicated unroll-factor rows exercise the unroll-factor logic.
  int64_t max_bytes_in_flight = 1;
  std::vector<ExpectedPhase> expected_phases;
};

class OutputPhaseBatchAndUnrollTest
    : public PhasedKernelPlanTest,
      public testing::WithParamInterface<OutputPhasePlanCase> {};

TEST_P(OutputPhaseBatchAndUnrollTest, PlansOutputPhases) {
  const OutputPhasePlanCase& tc = GetParam();
  ASSERT_OK_AND_ASSIGN(
      PhasedKernelPlan plan,
      PlanHlo(tc.hlo, tc.out_tiles,
              {.max_num_blocks = tc.max_num_blocks,
               .phase_combining = tc.phase_combining,
               .max_bytes_in_flight = tc.max_bytes_in_flight}));
  for (const PhasedKernelStep& plan_step : plan.steps) {
    if (const auto* compute = std::get_if<ComputeStep>(&plan_step)) {
      for (const ComputePhase& p : compute->phases) {
        EXPECT_FALSE(p.is_loop);
        EXPECT_EQ(p.schedules.size(), p.node_ids.size());
        EXPECT_TRUE(p.block_tiles.first);
        EXPECT_TRUE(p.block_tiles.count);
        EXPECT_GT(p.block_tiles.max_count, 0);
      }
    }
  }
  // Stage 1 is at index 2 (stage 0, barrier, stage 1, ...).
  constexpr size_t kStage1StepIndex = 2;
  ASSERT_GT(plan.steps.size(), kStage1StepIndex);
  ASSERT_TRUE(
      std::holds_alternative<ComputeStep>(plan.steps[kStage1StepIndex]));
  const auto& step = std::get<ComputeStep>(plan.steps[kStage1StepIndex]);
  ASSERT_EQ(step.phases.size(), tc.expected_phases.size());
  for (size_t i = 0; i < tc.expected_phases.size(); ++i) {
    SCOPED_TRACE(absl::StrCat("phase ", i));
    const ComputePhase& phase = step.phases[i];
    const ExpectedPhase& expected = tc.expected_phases[i];
    if (expected.schedule.has_value()) {
      const PeerSchedule& sched = *expected.schedule;
      EXPECT_THAT(phase.schedule, FieldsAre(sched.num_blocks, sched.num_groups,
                                            sched.start_block, sched.group_dim,
                                            sched.tiles_per_group));
    }
    EXPECT_EQ(phase.unroll_factor, expected.unroll_factor);
    EXPECT_EQ(phase.node_ids, expected.node_ids);
    if (expected.max_count.has_value()) {
      EXPECT_EQ(phase.block_tiles.max_count, *expected.max_count);
    }
    if (expected.tiles_per_step.has_value()) {
      EXPECT_EQ(phase.tiles_per_step(), *expected.tiles_per_step);
    }
    if (expected.expected_first.has_value()) {
      ASSERT_TRUE(phase.block_tiles.first);
      ASSERT_TRUE(phase.block_tiles.count);
      std::vector<int64_t> firsts;
      std::vector<int64_t> counts;
      for (int64_t pid = 0; pid < phase.schedule.num_blocks; ++pid) {
        firsts.push_back(phase.block_tiles.first.Evaluate({pid}));
        counts.push_back(phase.block_tiles.count.Evaluate({pid}));
      }
      EXPECT_EQ(firsts, *expected.expected_first);
      ASSERT_TRUE(expected.expected_count.has_value());
      EXPECT_EQ(counts, *expected.expected_count);
      ASSERT_TRUE(expected.expected_schedule_ranks.has_value());
      ASSERT_EQ(phase.schedules.size(),
                expected.expected_schedule_ranks->size());
      for (size_t j = 0; j < phase.schedules.size(); ++j) {
        SCOPED_TRACE(absl::StrCat("schedule ", j));
        const xla::Schedule& sched = phase.schedules[j];
        EXPECT_EQ(sched.num_pids, phase.schedule.num_blocks);
        EXPECT_EQ(sched.num_tiles, phase.schedule.num_tiles());
        EXPECT_EQ(sched.num_tiles_per_pid, phase.block_tiles.max_count);
        EXPECT_EQ(sched.dim_id_to_pid_expr.size(),
                  (*expected.expected_schedule_ranks)[j]);
        ASSERT_TRUE(sched.first_tile_in_group_expr);
        ASSERT_TRUE(sched.num_tiles_for_pid_expr);
        for (int64_t pid = 0; pid < phase.schedule.num_blocks; ++pid) {
          EXPECT_EQ(sched.first_tile_in_group_expr.Evaluate({pid}),
                    firsts[pid]);
          EXPECT_EQ(sched.num_tiles_for_pid_expr.Evaluate({pid}), counts[pid]);
        }
      }
    }
  }
}

// 3 outputs on 2 GPUs, each reading its own exchange: r2 (s32[64]),
// r0 (s32[16]), r1 (f32[16,8]).
constexpr absl::string_view kThreeExchangeOutputsHlo = R"(
  ENTRY f {
    p0 = s32[8] parameter(0)
    p1 = f32[8,8] parameter(1)
    p2 = s32[32] parameter(2)
    b0 = s32[2,8] broadcast(p0), dimensions={1}
    b1 = f32[2,8,8] broadcast(p1), dimensions={1,2}
    b2 = s32[2,32] broadcast(p2), dimensions={1}
    ld0 = s32[2,8] custom-call(b0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8,8] custom-call(b1), custom_call_target="%1$s", backend_config=%2$s
    ld2 = s32[2,32] custom-call(b2), custom_call_target="%1$s", backend_config=%2$s
    r0 = s32[16] bitcast(ld0)
    r1 = f32[16,8] bitcast(ld1)
    r2 = s32[64] bitcast(ld2)
    ROOT t = (s32[64], s32[16], f32[16,8]) tuple(r2, r0, r1)
  })";

// Two chained exchanges on 2 GPUs so stage 1 holds two send nodes (nodes 1, 4).
constexpr absl::string_view kTwoStageSendsHlo = R"(
  ENTRY f {
    p0 = f32[8] parameter(0)
    b = f32[2,8] broadcast(p0), dimensions={1}
    ld0 = f32[2,8] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
    n0 = f32[2,8] negate(ld0)
    n1 = f32[2,8] negate(ld1)
    x0 = f32[2,8] custom-call(n0), custom_call_target="%1$s", backend_config=%2$s
    x1 = f32[2,8] custom-call(n1), custom_call_target="%1$s", backend_config=%2$s
    r0 = f32[16] bitcast(x0)
    r1 = f32[16] bitcast(x1)
    ROOT t = (f32[16], f32[16]) tuple(r0, r1)
  })";

INSTANTIATE_TEST_SUITE_P(
    OutputPhaseBatchAndUnrollTests, OutputPhaseBatchAndUnrollTest,
    testing::ValuesIn<OutputPhasePlanCase>({
        {.name = "DisabledLeavesPhasesUnbatched",
         .hlo = PeerHlo(kThreeExchangeOutputsHlo, 2),
         .out_tiles = {{16}, {8}, {8, 8}},
         .phase_combining = PhaseCombining::kNone,
         .expected_phases = {
             {.node_ids = {1}}, {.node_ids = {3}}, {.node_ids = {5}}}},
        {.name = "SkipsDifferentTileCounts",
         .hlo = PeerHlo(kThreeExchangeOutputsHlo, 2),
         .out_tiles = {{16}, {8}, {8, 8}},
         .expected_phases = {{.node_ids = {3, 5}}, {.node_ids = {1}}}},
        {.name = "BatchesSameNonZeroStartBlock",
         .hlo = PeerHlo(kThreeExchangeOutputsHlo, 2),
         .out_tiles = {{32}, {4}, {4, 8}},
         .max_num_blocks = 4,
         .expected_phases = {
             {.schedule = Schedule(4, 2, 1, 2),
              .node_ids = {3, 5},
              .max_count = 1,
              .tiles_per_step = 1,
              .expected_schedule_ranks = {{1, 2}},
              .expected_first = {{1, 0, 1, 0}},
              .expected_count = {{1, 1, 1, 1}}},
             {.schedule = Schedule(4, 2, 0, 1), .node_ids = {1}}}},
        {.name = "SkipsDifferentStartBlock",
         .hlo = PeerHlo(kThreeExchangeOutputsHlo, 2),
         .out_tiles = {{32}, {8}, {8, 8}},
         .max_num_blocks = 6,
         .expected_phases = {
             {.node_ids = {1}}, {.node_ids = {3}}, {.node_ids = {5}}}},
        {.name = "SkipsMismatchedGroupDim",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[8,8] parameter(0)
             b = f32[2,8,8] broadcast(p0), dimensions={1,2}
             ld0 = f32[2,8,8] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             ld1 = f32[2,8,8] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             ld2 = f32[2,8,8] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             r0 = f32[16,8] bitcast(ld0)
             tr1 = f32[8,2,8] transpose(ld1), dimensions={1,0,2}
             r1 = f32[8,16] reshape(tr1)
             r2 = f32[16,8] bitcast(ld2)
             ROOT t = (f32[16,8], f32[8,16], f32[16,8]) tuple(r0, r1, r2)
           })",
                        2),
         .out_tiles = {{8, 8}, {8, 8}, {8, 8}},
         .expected_phases = {{.node_ids = {1, 5}}, {.node_ids = {3}}}},
        {.name = "SkipsSendNodes",
         .hlo = PeerHlo(kTwoStageSendsHlo, 2),
         .out_tiles = {{8}, {8}},
         .expected_phases = {{.node_ids = {1}}, {.node_ids = {4}}}},
        {.name = "SkipsSendNodeBetweenMatchingOutputs",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[8] parameter(0)
             b = f32[2,8] broadcast(p0), dimensions={1}
             ld0 = f32[2,8] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
             out0 = f32[16] bitcast(ld0)
             n0 = f32[2,8] negate(ld0)
             x0 = f32[2,8] custom-call(n0), custom_call_target="%1$s", backend_config=%2$s
             out1 = f32[16] bitcast(x0)
             a0 = f32[2,8] abs(ld0)
             out2 = f32[16] bitcast(a0)
             ROOT t = (f32[16], f32[16], f32[16]) tuple(out0, out1, out2)
           })",
                        2),
         .out_tiles = {{8}, {8}, {8}},
         .expected_phases = {{.node_ids = {1, 4}}, {.node_ids = {2}}}},
        {.name = "UnrollFactorAppliesToSendPhases",
         .hlo = PeerHlo(kTwoStageSendsHlo, 2),
         .out_tiles = {{4}, {4}},
         .max_bytes_in_flight = 64,
         .expected_phases = {{.unroll_factor = 2, .node_ids = {1}},
                             {.unroll_factor = 2, .node_ids = {4}}}},
        {.name = "UnrollFactorRoundsBudgetDownToPowerOfTwo",
         .hlo = PeerHlo(kExchange64Hlo, 2, "ROOT r0 = f32[128] bitcast(ld)"),
         .out_tiles = {{4}},
         .phase_combining = PhaseCombining::kNone,
         .max_bytes_in_flight = 112,
         .expected_phases = {{.unroll_factor = 4,
                              .node_ids = {1},
                              .max_count = 16,
                              .tiles_per_step = 4}}},
        {.name = "UnrollFactorCappedByTilesPerBlockWithoutRounding",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[20] parameter(0)
             b0 = f32[2,20] broadcast(p0), dimensions={1}
             ld0 = f32[2,20] custom-call(b0), custom_call_target="%1$s", backend_config=%2$s
             ROOT r0 = f32[40] bitcast(ld0)
           })",
                        2),
         .out_tiles = {{4}},
         .max_num_blocks = 4,
         .max_bytes_in_flight = 64,
         .expected_phases = {{.unroll_factor = 3, .node_ids = {1}}}},
        {.name = "UnrollFactorUsesLargestTileInBatch",
         .hlo = PeerHlo(kThreeExchangeOutputsHlo, 2),
         .out_tiles = {{16}, {4}, {4, 8}},
         .max_bytes_in_flight = 256,
         .expected_phases = {{.unroll_factor = 2,
                              .node_ids = {1, 3, 5},
                              .max_count = 2,
                              .tiles_per_step = 1}}},
        {.name = "UnrollFactorCapCountsEveryNodeInBatch",
         .hlo = PeerHlo(kThreeExchangeOutputsHlo, 2),
         .out_tiles = {{16}, {4}, {4, 8}},
         .max_bytes_in_flight = 1024,
         .expected_phases = {{.unroll_factor = 6,
                              .node_ids = {1, 3, 5},
                              .max_count = 2,
                              .tiles_per_step = 2}}},
        {.name = "UnrollFactorClampsToOneWhenTileExceedsBudget",
         .hlo = PeerHlo(kExchange64Hlo, 2, "ROOT r0 = f32[128] bitcast(ld)"),
         .out_tiles = {{4}},
         .max_bytes_in_flight = 8,
         .expected_phases = {{.unroll_factor = 1, .node_ids = {1}}}},
        {.name = "UnrollFactorClampsToInt32Max",
         .hlo = PeerHlo(R"(
           ENTRY f {
             p0 = f32[1,1073741824] parameter(0)
             x0 = f32[1,1073741824] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             n0 = f32[1,1073741824] negate(x0)
             a0 = f32[1,1073741824] abs(x0)
             ROOT t = (f32[1,1073741824], f32[1,1073741824]) tuple(n0, a0)
           })",
                        1),
         .out_tiles = {{1, 1}, {1, 1}},
         .max_num_blocks = 1,
         .max_bytes_in_flight = std::numeric_limits<int64_t>::max(),
         .expected_phases = {
             {.unroll_factor = std::numeric_limits<int32_t>::max(),
              .node_ids = {1, 2}}}},
    }),
    [](const auto& info) { return info.param.name; });

TEST_F(PhasedKernelPlanTest, RejectsNonPositiveMaxBytesInFlight) {
  const std::string hlo =
      PeerHlo(kExchange64Hlo, 2, "ROOT r0 = f32[128] bitcast(ld)");
  EXPECT_THAT(PlanHlo(hlo, {{4}}, {.max_bytes_in_flight = 0}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PlanHlo(hlo, {{4}}, {.max_bytes_in_flight = -1}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(PhasedKernelPlanTest, ComputePhaseTilesPerStep) {
  EXPECT_EQ((ComputePhase{.unroll_factor = 4}).tiles_per_step(), 1);
  EXPECT_EQ(
      (ComputePhase{.unroll_factor = 0, .node_ids = {0}}).tiles_per_step(), 1);
  EXPECT_EQ((ComputePhase{.unroll_factor = 4, .node_ids = {0, 1, 2}})
                .tiles_per_step(),
            1);
  EXPECT_EQ((ComputePhase{.unroll_factor = 8, .node_ids = {0, 1, 2}})
                .tiles_per_step(),
            2);
  EXPECT_EQ(
      (ComputePhase{.unroll_factor = 4, .node_ids = {0, 1, 2}, .is_loop = true})
          .tiles_per_step(),
      4);
}

constexpr absl::string_view kConsecutiveParamsHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    p1 = f32[2,8] parameter(1)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(p1), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8]) tuple(ld0, ld1)
  })";

constexpr absl::string_view kNonConsecutiveParamsHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    p1 = f32[2,8] parameter(1)
    p2 = f32[2,8] parameter(2)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(p2), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8], f32[2,8]) tuple(ld0, ld1, p1)
  })";

constexpr absl::string_view kParamVsNonParamHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    p1 = f32[2,8] parameter(1)
    n1 = f32[2,8] negate(p1)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(n1), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8]) tuple(ld0, ld1)
  })";

constexpr absl::string_view kSharedParamHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    n0 = f32[2,8] negate(p0)
    ld0 = f32[2,8] custom-call(n0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(n0), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8]) tuple(ld0, ld1)
  })";

constexpr absl::string_view kOutputIndexGapHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    out0 = f32[16] bitcast(ld0)
    mid = f32[16] negate(out0)
    out1 = f32[16] bitcast(ld1)
    ROOT t = (f32[16], f32[16], f32[16]) tuple(out0, mid, out1)
  })";

constexpr absl::string_view kSharedConstantHlo = R"(
  ENTRY f {
    c0 = f32[] constant(0)
    b = f32[2,8] broadcast(c0), dimensions={}
    ld0 = f32[2,8] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(b), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8]) tuple(ld0, ld1)
  })";

constexpr absl::string_view kSharedSideEffectOpHlo = R"(
  ENTRY f {
    c0 = f32[] constant(0)
    c1 = f32[] constant(1)
    r = f32[2,8] rng(c0, c1), distribution=rng_uniform
    ld0 = f32[2,8] custom-call(r), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(r), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8]) tuple(ld0, ld1)
  })";

constexpr absl::string_view kPureNonAllToAllCustomCallHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    p1 = f32[2,8] parameter(1)
    cc0 = f32[2,8] custom-call(p0), custom_call_target="pure_op"
    cc1 = f32[2,8] custom-call(p1), custom_call_target="pure_op"
    ld0 = f32[2,8] custom-call(cc0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(cc1), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8]) tuple(ld0, ld1)
  })";

constexpr absl::string_view kConsistentParamMappingHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    p1 = f32[2,8] parameter(1)
    a0 = f32[2,8] add(p0, p0)
    a1 = f32[2,8] add(p1, p1)
    ld0 = f32[2,8] custom-call(a0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(a1), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8]) tuple(ld0, ld1)
  })";

constexpr absl::string_view kOverlappingParamsHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    p1 = f32[2,8] parameter(1)
    p2 = f32[2,8] parameter(2)
    a0 = f32[2,8] add(p0, p1)
    a1 = f32[2,8] add(p1, p2)
    ld0 = f32[2,8] custom-call(a0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(a1), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8]) tuple(ld0, ld1)
  })";

constexpr absl::string_view kInconsistentParamMappingHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    p1 = f32[2,8] parameter(1)
    p2 = f32[2,8] parameter(2)
    a0 = f32[2,8] add(p0, p0)
    a1 = f32[2,8] add(p1, p2)
    ld0 = f32[2,8] custom-call(a0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(a1), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8]) tuple(ld0, ld1)
  })";

constexpr absl::string_view kReduceComputationsHlo = R"(
  add0 { a = f32[] parameter(0) b = f32[] parameter(1) ROOT s = f32[] add(a, b) }
  add1 { a = f32[] parameter(0) b = f32[] parameter(1) ROOT s = f32[] add(a, b) }
  mul0 { a = f32[] parameter(0) b = f32[] parameter(1) ROOT m = f32[] multiply(a, b) }
  ENTRY f {
    p0 = f32[2,8,4] parameter(0)
    p1 = f32[2,8,4] parameter(1)
    p2 = f32[2,8,4] parameter(2)
    z = f32[] constant(0)
    r0 = f32[2,8] reduce(p0, z), dimensions={2}, to_apply=add0
    r1 = f32[2,8] reduce(p1, z), dimensions={2}, to_apply=add1
    r2 = f32[2,8] reduce(p2, z), dimensions={2}, to_apply=mul0
    ld0 = f32[2,8] custom-call(r0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(r1), custom_call_target="%1$s", backend_config=%2$s
    ld2 = f32[2,8] custom-call(r2), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8], f32[2,8]) tuple(ld0, ld1, ld2)
  })";

constexpr absl::string_view kDifferentParamShapesHlo = R"(
  ENTRY f {
    p0 = f32[2,4,2] parameter(0)
    p1 = f32[2,2,4] parameter(1)
    b0 = f32[2,8] bitcast(p0)
    b1 = f32[2,8] bitcast(p1)
    ld0 = f32[2,8] custom-call(b0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(b1), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8]) tuple(ld0, ld1)
  })";

constexpr absl::string_view kOutputIsAllToAllHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8]) tuple(ld0, ld1)
  })";

constexpr absl::string_view kSameExchangeIndexHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    out0 = f32[16] bitcast(ld0)
    out1 = f32[16] bitcast(ld0)
    ROOT t = (f32[16], f32[16]) tuple(out0, out1)
  })";

constexpr absl::string_view kNonAllToAllCustomCallHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    cc = f32[2,8] custom-call(ld0), custom_call_target="other"
    out0 = f32[16] bitcast(ld0)
    out1 = f32[16] bitcast(cc)
    ROOT t = (f32[16], f32[16]) tuple(out0, out1)
  })";

constexpr absl::string_view kDifferentExchangeShapesHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    p1 = f32[2,4,2] parameter(1)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,4,2] custom-call(p1), custom_call_target="%1$s", backend_config=%2$s
    out0 = f32[16] bitcast(ld0)
    out1 = f32[16] bitcast(ld1)
    ROOT t = (f32[16], f32[16]) tuple(out0, out1)
  })";

constexpr absl::string_view kChainedExchangesInterleaveHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    p1 = f32[2,8] parameter(1)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(p1), custom_call_target="%1$s", backend_config=%2$s
    x0 = f32[2,8] custom-call(ld0), custom_call_target="%1$s", backend_config=%2$s
    x1 = f32[2,8] custom-call(ld1), custom_call_target="%1$s", backend_config=%2$s
    out0 = f32[16] bitcast(x0)
    out1 = f32[16] bitcast(x1)
    ROOT t = (f32[16], f32[16]) tuple(out0, out1)
  })";

constexpr absl::string_view kChainedSendStopsAtReceivedDataHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    x0 = f32[2,8] custom-call(ld0), custom_call_target="%1$s", backend_config=%2$s
    x1 = f32[2,8] custom-call(ld1), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8], f32[2,8], f32[2,8]) tuple(ld0, ld1, x0, x1)
  })";

constexpr absl::string_view kStageChainHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    x0 = f32[2,8] custom-call(ld0), custom_call_target="%1$s", backend_config=%2$s
    x1 = f32[2,8] custom-call(x0), custom_call_target="%1$s", backend_config=%2$s
    ROOT t = (f32[2,8], f32[2,8]) tuple(ld0, x1)
  })";

absl::StatusOr<int32_t> FindNode(const PeerOpGraph& g, absl::string_view name,
                                 bool sends) {
  auto it = absl::c_find_if(g.nodes, [&](const PeerOpNode& n) {
    return n.root->name() == name && n.sends() == sends;
  });
  if (it == g.nodes.end()) {
    return absl::NotFoundError(absl::StrCat("node not found: ", name));
  }
  return static_cast<int32_t>(it - g.nodes.begin());
}

// Whether the first and second node send or write a fusion output.
enum class NodeKind { kBothSend, kBothWriteOutput, kOutputThenSend };

// The two nodes passed to AreConsecutiveOpsMergeable, found by the name of
// the instruction each node writes.
// Example: first = "ld0", second = "ld1", kind = kBothSend picks the nodes
// that send ld0 and ld1.
struct MergeCase {
  std::string name;
  absl::string_view hlo;
  std::string first;
  std::string second;
  NodeKind kind;
  bool mergeable;
};

class ConsecutiveOpsMergeableTest
    : public PhasedKernelPlanTest,
      public testing::WithParamInterface<MergeCase> {};

TEST_P(ConsecutiveOpsMergeableTest, ChecksMergeability) {
  const MergeCase& tc = GetParam();
  ASSERT_OK_AND_ASSIGN(const HloFusionInstruction* f,
                       ParseFusionBody(PeerHlo(tc.hlo, 2)));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph g, BuildPeerOpGraph(*f));
  const bool first_sends = tc.kind == NodeKind::kBothSend;
  const bool second_sends = tc.kind != NodeKind::kBothWriteOutput;
  ASSERT_OK_AND_ASSIGN(int32_t first_id, FindNode(g, tc.first, first_sends));
  ASSERT_OK_AND_ASSIGN(int32_t second_id, FindNode(g, tc.second, second_sends));
  EXPECT_EQ(
      AreConsecutiveOpsMergeable(g, g.nodes[first_id], g.nodes[second_id]),
      tc.mergeable);
}

INSTANTIATE_TEST_SUITE_P(
    ConsecutiveOpsMergeableTests, ConsecutiveOpsMergeableTest,
    testing::ValuesIn<MergeCase>({
        {"ConsecutiveParams", kConsecutiveParamsHlo, "ld0", "ld1",
         NodeKind::kBothSend, true},
        {"NonConsecutiveParams", kNonConsecutiveParamsHlo, "ld0", "ld1",
         NodeKind::kBothSend, false},
        {"ParamVsNonParam", kParamVsNonParamHlo, "ld0", "ld1",
         NodeKind::kBothSend, false},
        {"SharedParam", kSharedParamHlo, "ld0", "ld1", NodeKind::kBothSend,
         false},
        {"OutputIndexGap", kOutputIndexGapHlo, "out0", "out1",
         NodeKind::kBothWriteOutput, false},
        {"SharedConstant", kSharedConstantHlo, "ld0", "ld1",
         NodeKind::kBothSend, true},
        {"SharedSideEffectOp", kSharedSideEffectOpHlo, "ld0", "ld1",
         NodeKind::kBothSend, false},
        {"PureNonAllToAllCustomCall", kPureNonAllToAllCustomCallHlo, "ld0",
         "ld1", NodeKind::kBothSend, true},
        {"ConsistentParamMapping", kConsistentParamMappingHlo, "ld0", "ld1",
         NodeKind::kBothSend, true},
        {"OverlappingParams", kOverlappingParamsHlo, "ld0", "ld1",
         NodeKind::kBothSend, true},
        {"InconsistentParamMapping", kInconsistentParamMappingHlo, "ld0", "ld1",
         NodeKind::kBothSend, false},
        {"IdenticalReduceComputations", kReduceComputationsHlo, "ld0", "ld1",
         NodeKind::kBothSend, true},
        {"DifferentReduceComputations", kReduceComputationsHlo, "ld1", "ld2",
         NodeKind::kBothSend, false},
        {"DifferentParamShapes", kDifferentParamShapesHlo, "ld0", "ld1",
         NodeKind::kBothSend, false},
        {"OutputIsAllToAll", kOutputIsAllToAllHlo, "ld0", "ld1",
         NodeKind::kBothWriteOutput, true},
        {"SameExchangeIndex", kSameExchangeIndexHlo, "out0", "out1",
         NodeKind::kBothWriteOutput, false},
        {"NonAllToAllCustomCall", kNonAllToAllCustomCallHlo, "out0", "out1",
         NodeKind::kBothWriteOutput, false},
        {"DifferentExchangeShapes", kDifferentExchangeShapesHlo, "out0", "out1",
         NodeKind::kBothWriteOutput, false},
        {"ChainedExchangesInterleave", kChainedExchangesInterleaveHlo, "ld0",
         "ld1", NodeKind::kBothSend, false},
        {"ChainedSendStopsAtReceivedData", kChainedSendStopsAtReceivedDataHlo,
         "x0", "x1", NodeKind::kBothSend, true},
        {"DifferentStages", kStageChainHlo, "x0", "x1", NodeKind::kBothSend,
         false},
        {"OutputVsSendSameStage", kStageChainHlo, "ld0", "x0",
         NodeKind::kOutputThenSend, false},
    }),
    [](const auto& info) { return info.param.name; });

constexpr absl::string_view kSoleReaderHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    ROOT out0 = f32[16] bitcast(ld0)
  })";

constexpr absl::string_view kReaderWithSecondExchangeHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    p1 = f32[2,8] parameter(1)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    ld1 = f32[2,8] custom-call(p1), custom_call_target="%1$s", backend_config=%2$s
    ROOT out0 = f32[2,8] add(ld0, ld1)
  })";

constexpr absl::string_view kTwoReadersHlo = R"(
  ENTRY f {
    p0 = f32[2,8] parameter(0)
    ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
    out0 = f32[2,8] negate(ld0)
    out1 = f32[2,8] abs(ld0)
    ROOT t = (f32[2,8], f32[2,8]) tuple(out0, out1)
  })";

// Picks the node passed to OnlyReader by instruction name and whether it sends.
struct OnlyReaderCase {
  std::string name;
  absl::string_view hlo;
  std::string node;
  bool node_sends;
  std::optional<std::string> expected_reader;
};

class OnlyReaderTest : public PhasedKernelPlanTest,
                       public testing::WithParamInterface<OnlyReaderCase> {};

TEST_P(OnlyReaderTest, FindsSoleReader) {
  const OnlyReaderCase& tc = GetParam();
  ASSERT_OK_AND_ASSIGN(const HloFusionInstruction* f,
                       ParseFusionBody(PeerHlo(tc.hlo, 2)));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph g, BuildPeerOpGraph(*f));
  ASSERT_OK_AND_ASSIGN(int32_t node_id, FindNode(g, tc.node, tc.node_sends));
  if (tc.expected_reader.has_value()) {
    ASSERT_OK_AND_ASSIGN(int32_t expected_id,
                         FindNode(g, *tc.expected_reader, /*sends=*/false));
    EXPECT_EQ(OnlyReader(g, node_id), expected_id);
  } else {
    EXPECT_EQ(OnlyReader(g, node_id), std::nullopt);
  }
}

INSTANTIATE_TEST_SUITE_P(
    OnlyReaderTests, OnlyReaderTest,
    testing::ValuesIn<OnlyReaderCase>({
        {"OutputNodeHasNoReader", kSoleReaderHlo, "out0", false, std::nullopt},
        {"SoleReaderFound", kSoleReaderHlo, "ld0", true, "out0"},
        {"ReaderWithSecondExchangeReturnsNullopt", kReaderWithSecondExchangeHlo,
         "ld0", true, std::nullopt},
        {"TwoReadersReturnsNullopt", kTwoReadersHlo, "ld0", true, std::nullopt},
    }),
    [](const auto& info) { return info.param.name; });

struct MergeSameShapeCase {
  std::string name;
  absl::string_view hlo;
  std::vector<std::vector<int64_t>> out_tiles;
  // Expected number of nodes in each phase, per stage.
  std::vector<std::vector<size_t>> stage_node_counts;
};

class MergeSameShapeTest
    : public PhasedKernelPlanTest,
      public testing::WithParamInterface<MergeSameShapeCase> {};

TEST_P(MergeSameShapeTest, MergesOrKeepsSeparateSameShapeOps) {
  const MergeSameShapeCase& tc = GetParam();
  ASSERT_OK_AND_ASSIGN(
      PhasedKernelPlan plan,
      PlanHlo(PeerHlo(tc.hlo, 2), tc.out_tiles,
              {.max_num_blocks = 4, .phase_combining = PhaseCombining::kLoop}));
  ASSERT_EQ(plan.steps.size(), tc.stage_node_counts.size() * 2 - 1);
  for (size_t s = 0; s < tc.stage_node_counts.size(); ++s) {
    const ComputeStep& step = std::get<ComputeStep>(plan.steps[s * 2]);
    std::vector<size_t> counts;
    for (const ComputePhase& p : step.phases) {
      counts.push_back(p.node_ids.size());
      EXPECT_EQ(p.is_loop, p.node_ids.size() > 1);
      if (p.is_loop) {
        EXPECT_TRUE(absl::c_is_sorted(p.node_ids));
        ASSERT_EQ(p.schedules.size(), 1);
        EXPECT_EQ(p.schedules[0].num_pids, p.schedule.num_groups);
        EXPECT_EQ(
            p.schedules[0].num_tiles,
            p.schedule.num_tiles() / static_cast<int64_t>(p.node_ids.size()));
        EXPECT_EQ(p.unroll_factor, p.schedule.MaxTilesPerBlock());
      }
    }
    EXPECT_THAT(counts, ElementsAreArray(tc.stage_node_counts[s]))
        << "stage " << s;
  }
}

INSTANTIATE_TEST_SUITE_P(
    MergeSameShapeTests, MergeSameShapeTest,
    testing::ValuesIn<MergeSameShapeCase>({
        {.name = "SharedConstantMerges",
         .hlo = kSharedConstantHlo,
         .out_tiles = {{1, 4}, {1, 4}},
         .stage_node_counts = {{2}, {2}}},
        {.name = "DifferentTileSizesNotMerged",
         .hlo = kConsecutiveParamsHlo,
         .out_tiles = {{1, 4}, {1, 8}},
         .stage_node_counts = {{1, 1}, {1, 1}}},
        {.name = "DifferentSourcePhasesNotMerged",
         .hlo = kParamVsNonParamHlo,
         .out_tiles = {{1, 4}, {1, 4}},
         .stage_node_counts = {{1, 1}, {1, 1}}},
        {.name = "UnmergedGroupDoesNotBlockOtherGroup",
         .hlo = R"(
           ENTRY f {
             p0 = f32[2,8] parameter(0)
             p1 = f32[2,8] parameter(1)
             p2 = f32[2,8] parameter(2)
             p3 = f32[2,8] parameter(3)
             ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             ld1 = f32[2,8] custom-call(p1), custom_call_target="%1$s", backend_config=%2$s
             ld2 = f32[2,8] custom-call(p2), custom_call_target="%1$s", backend_config=%2$s
             ld3 = f32[2,8] custom-call(p3), custom_call_target="%1$s", backend_config=%2$s
             r0 = f32[16] bitcast(ld0)
             r1 = f32[16] bitcast(ld1)
             n1 = f32[16] negate(r1)
             r2 = f32[16] bitcast(ld2)
             r3 = f32[16] bitcast(ld3)
             ROOT t = (f32[16], f32[16], f32[16], f32[16]) tuple(r0, n1, r2, r3)
           })",
         .out_tiles = {{4}, {4}, {4}, {4}},
         .stage_node_counts = {{1, 1, 2}, {1, 1, 2}}},
        {.name = "ReadersOfTwoExchangesNotMerged",
         .hlo = R"(
           ENTRY f {
             p0 = f32[2,8] parameter(0)
             p1 = f32[2,8] parameter(1)
             p2 = f32[2,8] parameter(2)
             ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             ld1 = f32[2,8] custom-call(p1), custom_call_target="%1$s", backend_config=%2$s
             ld2 = f32[2,8] custom-call(p2), custom_call_target="%1$s", backend_config=%2$s
             a0 = f32[2,8] add(ld0, ld1)
             a1 = f32[2,8] add(ld1, ld2)
             r0 = f32[16] bitcast(a0)
             r1 = f32[16] bitcast(a1)
             ROOT t = (f32[16], f32[16]) tuple(r0, r1)
           })",
         .out_tiles = {{4}, {4}},
         .stage_node_counts = {{1, 1, 1}, {1, 1}}},
        {.name = "OutputIsAllToAllMerges",
         .hlo = kConsecutiveParamsHlo,
         .out_tiles = {{1, 4}, {1, 4}},
         .stage_node_counts = {{2}, {2}}},
        {.name = "TransposedOutputsMerge",
         .hlo = R"(
           ENTRY f {
             p0 = f32[2,8] parameter(0)
             p1 = f32[2,8] parameter(1)
             ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             ld1 = f32[2,8] custom-call(p1), custom_call_target="%1$s", backend_config=%2$s
             tr0 = f32[8,2] transpose(ld0), dimensions={1,0}
             tr1 = f32[8,2] transpose(ld1), dimensions={1,0}
             ROOT t = (f32[8,2], f32[8,2]) tuple(tr0, tr1)
           })",
         .out_tiles = {{2, 1}, {2, 1}},
         .stage_node_counts = {{2}, {2}}},
        {.name = "FeederWithTwoReadersNotMerged",
         .hlo = R"(
           ENTRY f {
             p0 = f32[2,8] parameter(0)
             p1 = f32[2,8] parameter(1)
             p2 = f32[2,8] parameter(2)
             ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s", backend_config=%2$s
             ld1 = f32[2,8] custom-call(p1), custom_call_target="%1$s", backend_config=%2$s
             ld2 = f32[2,8] custom-call(p2), custom_call_target="%1$s", backend_config=%2$s
             r0 = f32[16] bitcast(ld0)
             r1 = f32[16] bitcast(ld1)
             r2 = f32[16] bitcast(ld2)
             extra = f32[2,8] negate(ld1)
             ROOT t = (f32[16], f32[16], f32[16], f32[2,8]) tuple(r0, r1, r2, extra)
           })",
         .out_tiles = {{4}, {4}, {4}, {1, 4}},
         .stage_node_counts = {{1, 1, 1}, {1, 1, 1, 1}}},
        {.name = "ThreeStagesMerge",
         .hlo = R"(
           ENTRY f {
             p0 = f32[2,8] parameter(0)
             p1 = f32[2,8] parameter(1)
             ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s",
               backend_config=%2$s
             ld1 = f32[2,8] custom-call(p1), custom_call_target="%1$s",
               backend_config=%2$s, control-predecessors={ld0}
             x0 = f32[2,8] custom-call(ld0), custom_call_target="%1$s",
               backend_config=%2$s, control-predecessors={ld1}
             x1 = f32[2,8] custom-call(ld1), custom_call_target="%1$s",
               backend_config=%2$s
             out0 = f32[16] bitcast(x0)
             out1 = f32[16] bitcast(x1)
             ROOT t = (f32[16], f32[16]) tuple(out0, out1)
           })",
         .out_tiles = {{4}, {4}},
         .stage_node_counts = {{2}, {2}, {2}}},
        {.name = "ControlPredecessorUnmergeableStage1PreventsStage0Merge",
         .hlo = R"(
           ENTRY f {
             p0 = f32[2,8] parameter(0)
             p1 = f32[2,8] parameter(1)
             ld0 = f32[2,8] custom-call(p0), custom_call_target="%1$s",
               backend_config=%2$s
             ld1 = f32[2,8] custom-call(p1), custom_call_target="%1$s",
               backend_config=%2$s, control-predecessors={ld0}
             x0 = f32[2,8] custom-call(ld0), custom_call_target="%1$s",
               backend_config=%2$s, control-predecessors={ld1}
             x1 = f32[2,8] custom-call(ld1), custom_call_target="%1$s",
               backend_config=%2$s
             n1 = f32[2,8] negate(x1)
             r0 = f32[16] bitcast(x0)
             r1 = f32[16] bitcast(n1)
             ROOT t = (f32[16], f32[16]) tuple(r0, r1)
           })",
         .out_tiles = {{4}, {4}},
         .stage_node_counts = {{1, 1}, {1, 1}, {1, 1}}},
        {.name = "LoopStartsAfterSmallerOutput",
         .hlo = R"(
           ENTRY f {
             p0 = f32[2,4] parameter(0)
             p1 = f32[2,8] parameter(1)
             p2 = f32[2,8] parameter(2)
             ld0 = f32[2,4] custom-call(p0), custom_call_target="%1$s",
               backend_config=%2$s
             ld1 = f32[2,8] custom-call(p1), custom_call_target="%1$s",
               backend_config=%2$s
             ld2 = f32[2,8] custom-call(p2), custom_call_target="%1$s",
               backend_config=%2$s
             ROOT t = (f32[2,4], f32[2,8], f32[2,8]) tuple(ld0, ld1, ld2)
           })",
         .out_tiles = {{1, 4}, {1, 4}, {1, 4}},
         .stage_node_counts = {{1, 2}, {1, 2}}},
    }),
    [](const auto& info) { return info.param.name; });

TEST_F(PhasedKernelPlanTest, BuildPhasedKernelPlanRejectsMismatchedTiling) {
  const std::string hlo =
      PeerHlo(kExchange64Hlo, 2, "ROOT r0 = f32[128] bitcast(ld)");
  ASSERT_OK_AND_ASSIGN(const HloFusionInstruction* fusion,
                       ParseFusionBody(hlo));
  ASSERT_OK_AND_ASSIGN(PeerOpGraph graph, BuildPeerOpGraph(*fusion));
  ASSERT_OK_AND_ASSIGN(
      PeerOpTiling tiling,
      TilePeerOpGraph(graph, {{4}}, kTestMaxTileElements, &mlir_context_));
  const PhasedKernelPlanOptions opts;
  PeerOpGraph empty_graph;
  empty_graph.world_size = 2;
  empty_graph.num_stages = 1;
  EXPECT_THAT(BuildPhasedKernelPlan(empty_graph, PeerOpTiling{}, opts),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("graph: 0")));

  ASSERT_FALSE(tiling.nodes.empty());
  tiling.nodes.pop_back();
  EXPECT_THAT(BuildPhasedKernelPlan(graph, tiling, opts),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("tiling: ")));
}
}  // namespace
}  // namespace xla::xtile
