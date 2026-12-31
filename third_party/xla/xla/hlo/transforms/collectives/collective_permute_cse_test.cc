/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/hlo/transforms/collectives/collective_permute_cse.h"

#include <optional>

#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/tsl/platform/test.h"

namespace xla {
namespace {

class CollectivePermuteCSETest : public HloHardwareIndependentTestBase {
 public:
  void CheckCollectivePermuteCSE(absl::string_view hlo,
                                 std::optional<absl::string_view> expected,
                                 bool enable_enzyme_comms_opt = false) {
    auto config = GetModuleConfigForTest();
    config.mutable_debug_options().set_xla_enable_enzyme_comms_opt(
        enable_enzyme_comms_opt);
    RunAndFilecheckHloRewrite(
        hlo, CollectivePermuteCSE{}, expected, [](HloModule*) {}, &config);
  }
};

TEST_F(CollectivePermuteCSETest, RemovesIdenticalPermutes) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  ROOT root = (f32[100], f32[100]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[P0]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[C1]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, SortedPairsMatch) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}, {1,2}}
  c2 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{1,2}, {0,1}}
  ROOT root = (f32[100], f32[100]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[P0]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[C1]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, SubsetPermuteSlices) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  slice0 = f32[50] slice(p0), slice={[0:50]}
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[50] collective-permute(slice0), channel_id=1, source_target_pairs={{0,1}}
  ROOT root = (f32[100], f32[50]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[P0]])
// CHECK: %[[SLICE:.*]] = {{.*}} slice(%[[C1]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[SLICE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, SubsetPermuteSlicesSmallBeforeLarge) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  slice0 = f32[50] slice(p0), slice={[0:50]}
  c2 = f32[50] collective-permute(slice0), channel_id=1, source_target_pairs={{0,1}}
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  ROOT root = (f32[100], f32[50]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[P0]])
// CHECK: %[[SLICE:.*]] = {{.*}} slice(%[[C1]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[SLICE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, SubsetPermuteSlicesSmallBeforeLargeMultiple) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  slice0 = f32[50] slice(p0), slice={[0:50]}
  c2 = f32[50] collective-permute(slice0), channel_id=1, source_target_pairs={{0,1}}
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  c3 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  ROOT root = (f32[100], f32[50], f32[100]) tuple(c1, c2, c3)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[P0]])
// CHECK: %[[SLICE:.*]] = {{.*}} slice(%[[C1]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[SLICE]], %[[C1]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest,
       SubsetPermuteSlicesSmallBeforeLargeReachability) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  slice0 = f32[50] slice(p0), slice={[0:50]}
  c2 = f32[50] collective-permute(slice0), channel_id=1, source_target_pairs={{0,1}}
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}, control-predecessors={c2}
  ROOT root = (f32[100], f32[50]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[P0]])
// CHECK: %[[SLICE:.*]] = {{.*}} slice(%[[C1]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[SLICE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, DoesNotSubsumePermuteWithControlPredecessor) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  q = f32[100] parameter(1)
  w = f32[100] add(q, q)
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[100] collective-permute(p0), channel_id=2, source_target_pairs={{0,1}}, control-predecessors={w}
  ROOT root = (f32[100], f32[100], f32[100]) tuple(c1, c2, w)
}
)";
  const absl::string_view expected = R"(
// CHECK-NOT: collective-permute(
// CHECK: %[[C2:.*]] = f32[100]{{.*}} collective-permute(%p0), {{.*}}control-predecessors={%w}
// CHECK-NOT: collective-permute(
// CHECK: ROOT {{.*}} tuple(%[[C2]], %[[C2]], %w)
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, DoesNotSubsumePermuteWithControlSuccessor) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  q = f32[100] parameter(1)
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[100] collective-permute(p0), channel_id=2, source_target_pairs={{0,1}}
  w = f32[100] add(q, q), control-predecessors={c2}
  ROOT root = (f32[100], f32[100], f32[100]) tuple(c1, c2, w)
}
)";
  const absl::string_view expected = R"(
// CHECK-NOT: collective-permute(
// CHECK: %[[C2:.*]] = f32[100]{{.*}} collective-permute(%p0)
// CHECK-NOT: collective-permute(
// CHECK: %w = f32[100]{{.*}} add(%q, %q), control-predecessors={%[[C2]]}
// CHECK: ROOT {{.*}} tuple(%[[C2]], %[[C2]], %w)
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest,
       DoesNotSubsumeSubsetPairsWithControlPredecessor) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  q = f32[100] parameter(1)
  w = f32[100] add(q, q)
  c1 = f32[100] collective-permute(p0), channel_id=1, source_target_pairs={{0,1},{1,0}}
  c2 = f32[100] collective-permute(p0), channel_id=2, source_target_pairs={{0,1}}, control-predecessors={w}
  ROOT root = (f32[100], f32[100], f32[100]) tuple(c1, c2, w)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, SubsetPermuteTwoSlices) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[100] parameter(0)
  slice_large = f32[80] slice(p0), slice={[10:90]}
  slice_small = f32[50] slice(p0), slice={[20:70]}
  c_large = f32[80] collective-permute(slice_large), channel_id=1, source_target_pairs={{0,1}}
  c_small = f32[50] collective-permute(slice_small), channel_id=1, source_target_pairs={{0,1}}
  ROOT root = (f32[80], f32[50]) tuple(c_large, c_small)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = {{.*}} parameter(0)
// CHECK: %[[S1:.*]] = {{.*}} slice(%[[P0]]), slice={[10:90]}
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[S1]])
// CHECK: %[[S2:.*]] = {{.*}} slice(%[[C1]])
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[S2]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, SubsetPermuteSliceOfSlicedOperand) {
  // The small slice's bounds are relative to the large permute's operand, which
  // is itself a slice with a non-zero start.
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[1,8] parameter(0)
  large = f32[1,2] slice(p0), slice={[0:1], [1:3]}
  c_large = f32[1,2] collective-permute(large), channel_id=1, source_target_pairs={{1,0},{2,1},{3,2}}
  small = f32[1,1] slice(large), slice={[0:1], [0:1]}
  c_small = f32[1,1] collective-permute(small), channel_id=2, source_target_pairs={{1,0},{2,1},{3,2}}
  ROOT root = (f32[1,2], f32[1,1]) tuple(c_large, c_small)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[LARGE:.*]] = {{.*}} slice(%{{.*}}), slice={[0:1], [1:3]}
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[LARGE]])
// CHECK: %[[SLICE:.*]] = f32[1,1]{{.*}} slice(%[[C1]]), slice={[0:1], [0:1]}
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[SLICE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, NestedSliceContained) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  large = f32[4,50] slice(p0), slice={[0:4], [0:50]}
  c1 = f32[4,50] collective-permute(large), channel_id=1, source_target_pairs={{0,1}}
  levels = f32[2,100] slice(p0), slice={[1:3], [0:100]}
  small = f32[1,50] slice(levels), slice={[0:1], [0:50]}
  c2 = f32[1,50] collective-permute(small), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,50], f32[1,50]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[LARGE:.*]] = {{.*}} slice(%{{.*}}), slice={[0:4], [0:50]}
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(%[[LARGE]])
// CHECK: %[[SLICE:.*]] = f32[1,50]{{.*}} slice(%[[C1]]), slice={[1:2], [0:50]}
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[SLICE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, NestedSlicesSameWindow) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[1,100] slice(p0), slice={[1:2], [0:100]}
  c1 = f32[1,100] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  levels = f32[2,100] slice(p0), slice={[1:3], [0:100]}
  w2 = f32[1,100] slice(levels), slice={[0:1], [0:100]}
  c2 = f32[1,100] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[1,100], f32[1,100]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[C1:.*]] = {{.*}} collective-permute(
// CHECK-NOT: collective-permute(
// CHECK: ROOT {{.*}} tuple(%[[C1]], %[[C1]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, AdjacentWindowsUnionIsWholeArray) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[3,100] slice(p0), slice={[0:3], [0:100]}
  w2 = f32[3,100] slice(p0), slice={[1:4], [0:100]}
  c1 = f32[3,100] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[3,100] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[3,100], f32[3,100]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = f32[4,100]{{.*}} parameter(0)
// CHECK: %[[CP:.*]] = f32[4,100]{{.*}} collective-permute(%[[P0]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[3,100]{{.*}} slice(%[[CP]]), slice={[0:3], [0:100]}
// CHECK-DAG: %[[B:.*]] = f32[3,100]{{.*}} slice(%[[CP]]), slice={[1:4], [0:100]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, AdjacentWindowsUnionIsSlice) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[1,50] slice(p0), slice={[0:1], [0:50]}
  w2 = f32[1,50] slice(p0), slice={[1:2], [0:50]}
  c1 = f32[1,50] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[1,50] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[1,50], f32[1,50]) tuple(c1, c2)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = f32[4,100]{{.*}} parameter(0)
// CHECK: %[[U:.*]] = f32[2,50]{{.*}} slice(%[[P0]]), slice={[0:2], [0:50]}
// CHECK: %[[CP:.*]] = f32[2,50]{{.*}} collective-permute(%[[U]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[1,50]{{.*}} slice(%[[CP]]), slice={[0:1], [0:50]}
// CHECK-DAG: %[[B:.*]] = f32[1,50]{{.*}} slice(%[[CP]]), slice={[1:2], [0:50]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, ThreeWindowsUnion) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[1,100] slice(p0), slice={[0:1], [0:100]}
  w2 = f32[1,100] slice(p0), slice={[1:2], [0:100]}
  w3 = f32[3,100] slice(p0), slice={[1:4], [0:100]}
  c1 = f32[1,100] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[1,100] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  c3 = f32[3,100] collective-permute(w3), channel_id=3, source_target_pairs={{0,1}}
  ROOT root = (f32[1,100], f32[1,100], f32[3,100]) tuple(c1, c2, c3)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[P0:.*]] = f32[4,100]{{.*}} parameter(0)
// CHECK: %[[CP:.*]] = f32[4,100]{{.*}} collective-permute(%[[P0]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[1,100]{{.*}} slice(%[[CP]]), slice={[0:1], [0:100]}
// CHECK-DAG: %[[B:.*]] = f32[1,100]{{.*}} slice(%[[CP]]), slice={[1:2], [0:100]}
// CHECK-DAG: %[[C:.*]] = f32[3,100]{{.*}} slice(%[[CP]]), slice={[1:4], [0:100]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]], %[[C]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected);
}

TEST_F(CollectivePermuteCSETest, DisjointWindowsNotMerged) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[1,100] slice(p0), slice={[0:1], [0:100]}
  w2 = f32[1,100] slice(p0), slice={[2:3], [0:100]}
  c1 = f32[1,100] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[1,100] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[1,100], f32[1,100]) tuple(c1, c2)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt);
}

TEST_F(CollectivePermuteCSETest, WindowsDifferingInTwoDimsNotMerged) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[1,50] slice(p0), slice={[0:1], [0:50]}
  w2 = f32[1,50] slice(p0), slice={[1:2], [50:100]}
  c1 = f32[1,50] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[1,50] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[1,50], f32[1,50]) tuple(c1, c2)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt);
}

TEST_F(CollectivePermuteCSETest, AdjacentWindowsDifferentPairsNotMerged) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[1,100] slice(p0), slice={[0:1], [0:100]}
  w2 = f32[1,100] slice(p0), slice={[1:2], [0:100]}
  c1 = f32[1,100] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[1,100] collective-permute(w2), channel_id=2, source_target_pairs={{1,0}}
  ROOT root = (f32[1,100], f32[1,100]) tuple(c1, c2)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt);
}

TEST_F(CollectivePermuteCSETest, StridedSliceChainNotComposed) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[8,100] parameter(0)
  even = f32[4,100] slice(p0), slice={[0:8:2], [0:100]}
  w1 = f32[1,100] slice(even), slice={[0:1], [0:100]}
  w2 = f32[1,100] slice(p0), slice={[1:2], [0:100]}
  c1 = f32[1,100] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[1,100] collective-permute(w2), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[1,100], f32[1,100]) tuple(c1, c2)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt);
}

TEST_F(CollectivePermuteCSETest,
       DoesNotMergeCrossPartitionWithCrossReplicaOfSameOperand) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  cp_partition = f32[4,10] collective-permute(x), channel_id=1, source_target_pairs={{0,1},{1,0}}
  cp_replica = f32[4,10] collective-permute(x), source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,10], f32[4,10]) tuple(cp_partition, cp_replica)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/false);
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, SubsumeThroughConcatenates) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  s_large = f32[4,4] slice(x), slice={[0:4], [0:4]}
  cp_large = f32[4,4] collective-permute(s_large), channel_id=1, source_target_pairs={{0,1},{1,0}}
  interior = f32[4,8] slice(x), slice={[0:4], [1:9]}
  cat = f32[4,12] concatenate(cp_large, interior), dimensions={1}
  stacked = f32[8,12] concatenate(cat, cat), dimensions={0}
  s_small = f32[4,2] slice(stacked), slice={[4:8], [5:7]}
  cp_small = f32[4,2] collective-permute(s_small), channel_id=2, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[8,12], f32[4,2]) tuple(stacked, cp_small)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CP_LARGE:.*]] = f32[4,4]{{.*}} collective-permute(%s_large)
// CHECK-NOT: collective-permute(
// CHECK: %[[SLICE:.*]] = f32[4,2]{{.*}} slice(%[[CP_LARGE]]), slice={[0:4], [2:4]}
// CHECK: ROOT {{.*}} tuple(%stacked, %[[SLICE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/false);
}

TEST_F(CollectivePermuteCSETest, DoesNotUnionWindowsThroughConcatenates) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  h = f32[4,2] parameter(1)
  cat_a = f32[4,12] concatenate(x, h), dimensions={1}
  cat_b = f32[4,12] concatenate(h, x), dimensions={1}
  s_a = f32[4,2] slice(cat_a), slice={[0:4], [0:2]}
  s_b = f32[4,2] slice(cat_b), slice={[0:4], [4:6]}
  cp_a = f32[4,2] collective-permute(s_a), channel_id=1, source_target_pairs={{0,1},{1,0}}
  cp_b = f32[4,2] collective-permute(s_b), channel_id=2, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(cp_a, cp_b)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, DoesNotPeelDynamicConcatenate) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  d = f32[4,<=6] parameter(0)
  x = f32[4,10] parameter(1)
  s_large = f32[4,4] slice(x), slice={[0:4], [0:4]}
  cp_large = f32[4,4] collective-permute(s_large), channel_id=1, source_target_pairs={{0,1},{1,0}}
  cat = f32[4,<=16] concatenate(d, x), dimensions={1}
  s_small = f32[4,1] slice(cat), slice={[0:4], [6:7]}
  cp_small = f32[4,1] collective-permute(s_small), channel_id=2, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,4], f32[4,1]) tuple(cp_large, cp_small)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, DoesNotPeelWindowSpanningOperands) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  h = f32[4,2] parameter(0)
  x = f32[4,10] parameter(1)
  y = f32[4,10] parameter(2)
  cat_x = f32[4,12] concatenate(h, x), dimensions={1}
  cat_y = f32[4,12] concatenate(h, y), dimensions={1}
  s_x = f32[4,2] slice(cat_x), slice={[0:4], [1:3]}
  s_y = f32[4,2] slice(cat_y), slice={[0:4], [1:3]}
  cp_x = f32[4,2] collective-permute(s_x), channel_id=1, source_target_pairs={{0,1},{1,0}}
  cp_y = f32[4,2] collective-permute(s_y), channel_id=2, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(cp_x, cp_y)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, DoesNotFormCycleThroughConcatenate) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  s_halo = f32[4,2] slice(x), slice={[0:4], [0:2]}
  cp_halo = f32[4,2] collective-permute(s_halo), channel_id=1, source_target_pairs={{0,1},{1,0}}
  cat = f32[4,12] concatenate(cp_halo, x), dimensions={1}
  s_behind = f32[4,4] slice(cat), slice={[0:4], [2:6]}
  cp_behind = f32[4,4] collective-permute(s_behind), channel_id=2, source_target_pairs={{0,1},{1,0}}
  s_direct = f32[4,4] slice(x), slice={[0:4], [0:4]}
  cp_direct = f32[4,4] collective-permute(s_direct), channel_id=3, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,12], f32[4,4], f32[4,4]) tuple(cat, cp_behind, cp_direct)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CP:.*]] = f32[4,4]{{.*}} collective-permute(%s_direct)
// CHECK: %[[HALO:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK: %cat = f32[4,12]{{.*}} concatenate(%[[HALO]], %x)
// CHECK: ROOT {{.*}} tuple(%cat, %[[CP]], %[[CP]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, SubsumeSubsetPairsCrossReplica) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  cp_large = f32[4,10] collective-permute(x), source_target_pairs={{0,1},{1,2},{2,3}}
  s_small = f32[4,2] slice(x), slice={[0:4], [0:2]}
  cp_small = f32[4,2] collective-permute(s_small), source_target_pairs={{0,1},{1,2}}
  ROOT root = (f32[4,10], f32[4,2]) tuple(cp_large, cp_small)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CP_LARGE:.*]] = f32[4,10]{{.*}} collective-permute(%x)
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[SLICE:.*]] = f32[4,2]{{.*}} slice(%[[CP_LARGE]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[RID:.*]] = u32[] replica-id()
// CHECK-DAG: %[[TABLE:.*]] = pred[4]{{.*}} constant({0, 1, 1, 0})
// CHECK-DAG: %[[ENTRY:.*]] = pred[1]{{.*}} dynamic-slice(%[[TABLE]], %[[RID]]), dynamic_slice_sizes={1}
// CHECK-DAG: %[[TARGET:.*]] = pred[] reshape(%[[ENTRY]])
// CHECK-DAG: %[[PRED:.*]] = pred[4,2]{{.*}} broadcast(%[[TARGET]]), dimensions={}
// CHECK-DAG: %[[Z:.*]] = f32[] constant(0)
// CHECK-DAG: %[[ZB:.*]] = f32[4,2]{{.*}} broadcast(%[[Z]]), dimensions={}
// CHECK: %[[SEL:.*]] = f32[4,2]{{.*}} select(%[[PRED]], %[[SLICE]], %[[ZB]])
// CHECK: ROOT {{.*}} tuple(%[[CP_LARGE]], %[[SEL]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/false);
}

TEST_F(CollectivePermuteCSETest, SubsumeSubsetPairsSameOperandFirstIsSubset) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  cp_sub = f32[4,10] collective-permute(x), channel_id=1, source_target_pairs={{0,1}}
  cp_all = f32[4,10] collective-permute(x), channel_id=2, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,10], f32[4,10]) tuple(cp_sub, cp_all)
}
)";
  const absl::string_view expected = R"(
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[CP:.*]] = f32[4,10]{{.*}} collective-permute(%x), channel_id=2
// CHECK-DAG: %[[PID:.*]] = u32[] partition-id()
// CHECK-DAG: %[[TABLE:.*]] = pred[3]{{.*}} constant({0, 1, 0})
// CHECK-DAG: %[[ENTRY:.*]] = pred[1]{{.*}} dynamic-slice(%[[TABLE]], %[[PID]]), dynamic_slice_sizes={1}
// CHECK-DAG: %[[TARGET:.*]] = pred[] reshape(%[[ENTRY]])
// CHECK-DAG: %[[PRED:.*]] = pred[4,10]{{.*}} broadcast(%[[TARGET]]), dimensions={}
// CHECK-DAG: %[[Z:.*]] = f32[] constant(0)
// CHECK-DAG: %[[ZB:.*]] = f32[4,10]{{.*}} broadcast(%[[Z]]), dimensions={}
// CHECK-NOT: collective-permute(
// CHECK: %[[SEL:.*]] = f32[4,10]{{.*}} select(%[[PRED]], %[[CP]], %[[ZB]])
// CHECK: ROOT {{.*}} tuple(%[[SEL]], %[[CP]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/false);
}

TEST_F(CollectivePermuteCSETest, SubsumeSubsetPairsWhenSmallPrecedesLarge) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  s_small = f32[4,2] slice(x), slice={[0:4], [1:3]}
  cp_small = f32[4,2] collective-permute(s_small), channel_id=1, source_target_pairs={{1,0}}
  s_large = f32[4,4] slice(x), slice={[0:4], [0:4]}
  cp_large = f32[4,4] collective-permute(s_large), channel_id=2, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,2], f32[4,4]) tuple(cp_small, cp_large)
}
)";
  const absl::string_view expected = R"(
// CHECK-DAG: %[[PID:.*]] = u32[] partition-id()
// CHECK-DAG: %[[TABLE:.*]] = pred[2]{{.*}} constant({1, 0})
// CHECK-DAG: %[[ENTRY:.*]] = pred[1]{{.*}} dynamic-slice(%[[TABLE]], %[[PID]]), dynamic_slice_sizes={1}
// CHECK-DAG: %[[TARGET:.*]] = pred[] reshape(%[[ENTRY]])
// CHECK-DAG: %[[PRED:.*]] = pred[4,2]{{.*}} broadcast(%[[TARGET]]), dimensions={}
// CHECK-DAG: %[[CP_LARGE:.*]] = f32[4,4]{{.*}} collective-permute(%s_large)
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[SLICE:.*]] = f32[4,2]{{.*}} slice(%[[CP_LARGE]]), slice={[0:4], [1:3]}
// CHECK-DAG: %[[Z:.*]] = f32[] constant(0)
// CHECK-DAG: %[[ZB:.*]] = f32[4,2]{{.*}} broadcast(%[[Z]]), dimensions={}
// CHECK: %[[SEL:.*]] = f32[4,2]{{.*}} select(%[[PRED]], %[[SLICE]], %[[ZB]])
// CHECK: ROOT {{.*}} tuple(%[[SEL]], %[[CP_LARGE]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, DoesNotMixCrossPartitionAndCrossReplica) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  cp_large = f32[4,10] collective-permute(x), channel_id=1, source_target_pairs={{0,1},{1,0}}
  s_small = f32[4,2] slice(x), slice={[0:4], [0:2]}
  cp_small = f32[4,2] collective-permute(s_small), source_target_pairs={{0,1}}
  ROOT root = (f32[4,10], f32[4,2]) tuple(cp_large, cp_small)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, DoesNotSubsumeWiderWindowWithFewerPairs) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  cp_wide = f32[4,10] collective-permute(x), channel_id=1, source_target_pairs={{0,1}}
  s_narrow = f32[4,2] slice(x), slice={[0:4], [0:2]}
  cp_narrow = f32[4,2] collective-permute(s_narrow), channel_id=2, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[4,10], f32[4,2]) tuple(cp_wide, cp_narrow)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, DoesNotUnionAdjacentWindowsWithSubsetPairs) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  w1 = f32[1,100] slice(p0), slice={[0:1], [0:100]}
  w2 = f32[1,100] slice(p0), slice={[1:2], [0:100]}
  c1 = f32[1,100] collective-permute(w1), channel_id=1, source_target_pairs={{0,1}}
  c2 = f32[1,100] collective-permute(w2), channel_id=2, source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[1,100], f32[1,100]) tuple(c1, c2)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, DoesNotSubsumeSubsetPairsWithDynamicShape) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,<=10] parameter(0)
  cp_large = f32[4,<=10] collective-permute(x), channel_id=1, source_target_pairs={{0,1},{1,0}}
  cp_small = f32[4,<=10] collective-permute(x), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,<=10], f32[4,<=10]) tuple(cp_large, cp_small)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, DoesNotSubsumeSubsetPairsWithLargeTargetId) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,10] parameter(0)
  cp_large = f32[4,10] collective-permute(x), channel_id=1, source_target_pairs={{0,1},{1,100000}}
  cp_small = f32[4,10] collective-permute(x), channel_id=2, source_target_pairs={{1,100000}}
  ROOT root = (f32[4,10], f32[4,10]) tuple(cp_large, cp_small)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, SubsumeSubsetPairsThroughConcatenateWithMask) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,56,56] parameter(0)
  s_large = f32[4,3,56] slice(x), slice={[0:4], [0:3], [0:56]}
  cp_large = f32[4,3,56] collective-permute(s_large), channel_id=1, source_target_pairs={{0,1},{1,0},{2,3},{3,2}}
  s_hi = f32[4,3,56] slice(x), slice={[0:4], [53:56], [0:56]}
  cp_hi = f32[4,3,56] collective-permute(s_hi), channel_id=2, source_target_pairs={{0,1},{1,0},{2,3},{3,2}}
  cat = f32[4,62,56] concatenate(cp_hi, x, cp_large), dimensions={1}
  mid = f32[4,56,56] slice(cat), slice={[0:4], [3:59], [0:56]}
  s_small = f32[1,1,56] slice(mid), slice={[3:4], [0:1], [0:56]}
  cp_small = f32[1,1,56] collective-permute(s_small), channel_id=3, source_target_pairs={{1,0},{3,2}}
  ROOT root = (f32[4,62,56], f32[1,1,56]) tuple(cat, cp_small)
}
)";
  const absl::string_view expected = R"(
// CHECK-DAG: %[[CP_HI:.*]] = f32[4,3,56]{{.*}} collective-permute(%s_hi)
// CHECK-DAG: %[[CP_LARGE:.*]] = f32[4,3,56]{{.*}} collective-permute(%s_large)
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[SLICE:.*]] = f32[1,1,56]{{.*}} slice(%[[CP_LARGE]]), slice={[3:4], [0:1], [0:56]}
// CHECK-DAG: %[[PID:.*]] = u32[] partition-id()
// CHECK-DAG: %[[TABLE:.*]] = pred[4]{{.*}} constant({1, 0, 1, 0})
// CHECK-DAG: %[[ENTRY:.*]] = pred[1]{{.*}} dynamic-slice(%[[TABLE]], %[[PID]]), dynamic_slice_sizes={1}
// CHECK-DAG: %[[TARGET:.*]] = pred[] reshape(%[[ENTRY]])
// CHECK-DAG: %[[PRED:.*]] = pred[1,1,56]{{.*}} broadcast(%[[TARGET]]), dimensions={}
// CHECK-DAG: %[[Z:.*]] = f32[] constant(0)
// CHECK-DAG: %[[ZB:.*]] = f32[1,1,56]{{.*}} broadcast(%[[Z]]), dimensions={}
// CHECK: %[[SEL:.*]] = f32[1,1,56]{{.*}} select(%[[PRED]], %[[SLICE]], %[[ZB]])
// CHECK: ROOT {{.*}} tuple(%cat, %[[SEL]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/false);
}

TEST_F(CollectivePermuteCSETest, PairedHiLoSlicesFromX64SplitFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = u64[4,100] parameter(0)
  lo = f32[4,100] custom-call(p0), custom_call_target="X64SplitLow"
  hi = f32[4,100] custom-call(p0), custom_call_target="X64SplitHigh"
  s_lo = f32[4,2] slice(lo), slice={[0:4], [0:2]}
  s_hi = f32[4,2] slice(hi), slice={[0:4], [0:2]}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=1, source_target_pairs={{0,1}}
  c_hi = f32[4,2] collective-permute(s_hi), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_lo, c_hi)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       PairedHiLoSlicesNotFusedAcrossPartitionsAndReplicas) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = u64[4,100] parameter(0)
  lo = f32[4,100] custom-call(p0), custom_call_target="X64SplitLow"
  hi = f32[4,100] custom-call(p0), custom_call_target="X64SplitHigh"
  s_lo = f32[4,2] slice(lo), slice={[0:4], [0:2]}
  s_hi = f32[4,2] slice(hi), slice={[0:4], [0:2]}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=1, source_target_pairs={{0,1}}
  c_hi = f32[4,2] collective-permute(s_hi), source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_lo, c_hi)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, PairedHiLoSlicesFromFastTwoSumFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  a = f32[4,100] parameter(0)
  b = f32[4,100] parameter(1)
  cond = pred[4,100] parameter(2)
  zero = f32[4,100] parameter(3)
  hi_raw = f32[4,100] add(a, b)
  t = f32[4,100] subtract(hi_raw, a)
  lo_raw = f32[4,100] subtract(b, t)
  hi = f32[4,100] select(cond, hi_raw, zero)
  lo = f32[4,100] select(cond, lo_raw, zero)
  s_hi = f32[4,2] slice(hi), slice={[0:4], [0:2]}
  s_lo = f32[4,2] slice(lo), slice={[0:4], [0:2]}
  c_hi = f32[4,2] collective-permute(s_hi), channel_id=1, source_target_pairs={{0,1}}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_hi, c_lo)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, PairedHiLoSlicesFromKnuthTwoSumFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  lhs = f32[4,100] parameter(0)
  rhs = f32[4,100] parameter(1)
  hi = f32[4,100] add(lhs, rhs)
  rhs_virtual = f32[4,100] subtract(hi, lhs)
  lhs_virtual = f32[4,100] subtract(hi, rhs_virtual)
  lhs_error = f32[4,100] subtract(lhs, lhs_virtual)
  rhs_error = f32[4,100] subtract(rhs, rhs_virtual)
  lo = f32[4,100] add(lhs_error, rhs_error)
  s_hi = f32[4,2] slice(hi), slice={[0:4], [0:2]}
  s_lo = f32[4,2] slice(lo), slice={[0:4], [0:2]}
  c_hi = f32[4,2] collective-permute(s_hi), channel_id=1, source_target_pairs={{0,1}}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_hi, c_lo)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       PairedHiLoSlicesFromAdjacentGetTupleElementFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  t = (f32[4,100], f32[4,100]) parameter(0)
  hi = f32[4,100] get-tuple-element(t), index=0
  lo = f32[4,100] get-tuple-element(t), index=1
  s_hi = f32[4,2] slice(hi), slice={[0:4], [98:100]}
  s_lo = f32[4,2] slice(lo), slice={[0:4], [98:100]}
  c_hi = f32[4,2] collective-permute(s_hi), channel_id=1, source_target_pairs={{0,1}}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_hi, c_lo)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, PairedHiLoSlicesNotFusedWhenFlagDisabled) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = u64[4,100] parameter(0)
  lo = f32[4,100] custom-call(p0), custom_call_target="X64SplitLow"
  hi = f32[4,100] custom-call(p0), custom_call_target="X64SplitHigh"
  s_lo = f32[4,2] slice(lo), slice={[0:4], [0:2]}
  s_hi = f32[4,2] slice(hi), slice={[0:4], [0:2]}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=1, source_target_pairs={{0,1}}
  c_hi = f32[4,2] collective-permute(s_hi), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_lo, c_hi)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/false);
}

TEST_F(CollectivePermuteCSETest, PairedFusionSeesEarlierSubsumption) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p = (f32[4,10], f32[4,10]) parameter(0)
  u = f32[4,2] parameter(1)
  i0 = s32[] constant(0)
  hi = f32[4,10] get-tuple-element(p), index=0
  lo = f32[4,10] get-tuple-element(p), index=1
  upd_hi = f32[4,10] dynamic-update-slice(hi, u, i0, i0)
  s_hi = f32[4,2] slice(upd_hi), slice={[0:4], [2:4]}
  c_hi = f32[4,2] collective-permute(s_hi), channel_id=1, source_target_pairs={{0,1}}
  c_dup = f32[4,2] collective-permute(s_hi), channel_id=2, source_target_pairs={{0,1}}
  upd_lo = f32[4,10] dynamic-update-slice(lo, c_hi, i0, i0)
  s_lo = f32[4,2] slice(upd_lo), slice={[0:4], [2:4]}
  c_lo = f32[4,2] collective-permute(s_lo), channel_id=3, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2], f32[4,2]) tuple(c_hi, c_dup, c_lo)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[C_HI:.*]] = f32[4,2]{{.*}} collective-permute(%s_hi)
// CHECK: %[[C_LO:.*]] = f32[4,2]{{.*}} collective-permute(%s_lo)
// CHECK: ROOT {{.*}} tuple(%[[C_HI]], %[[C_HI]], %[[C_LO]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       RemoveControlDependenciesSeesEarlierSubsumption) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  y = f32[4,10] parameter(0)
  x = f32[4,2] slice(y), slice={[0:4], [0:2]}
  cp1 = f32[4,2] collective-permute(x), channel_id=1, source_target_pairs={{0,1}}
  u = f32[4,2] add(cp1, cp1)
  cp2 = f32[4,2] collective-permute(x), channel_id=2, source_target_pairs={{0,1}}
  cp3 = f32[4,10] collective-permute(y), channel_id=3, source_target_pairs={{0,1}}, control-predecessors={u}
  ROOT root = (f32[4,2], f32[4,2], f32[4,10]) tuple(u, cp2, cp3)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CP3:.*]] = f32[4,10]{{.*}} collective-permute(%y)
// CHECK-NOT: control-predecessors
// CHECK-NOT: collective-permute(
// CHECK: %[[SLICE:.*]] = f32[4,2]{{.*}} slice(%[[CP3]]), slice={[0:4], [0:2]}
// CHECK: %u = f32[4,2]{{.*}} add(%[[SLICE]], %[[SLICE]])
// CHECK: ROOT {{.*}} tuple(%u, %[[SLICE]], %[[CP3]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/false);
}

TEST_F(CollectivePermuteCSETest, UnpairedParametersNotFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  p0 = f32[4,100] parameter(0)
  p1 = f32[4,100] parameter(1)
  slice0 = f32[4,2] slice(p0), slice={[0:4], [0:2]}
  slice1 = f32[4,2] slice(p1), slice={[0:4], [0:2]}
  c0 = f32[4,2] collective-permute(slice0), channel_id=1, source_target_pairs={{0,1}}
  c1 = f32[4,2] collective-permute(slice1), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c0, c1)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, PairedSlicesThroughBinaryArithmeticFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  t = (f32[4,100], f32[4,100]) parameter(0)
  d0 = f32[4,100] parameter(1)
  d1 = f32[4,100] parameter(2)
  a = f32[4,100] get-tuple-element(t), index=0
  b = f32[4,100] get-tuple-element(t), index=1
  sum_a = f32[4,100] add(a, d0)
  sum_b = f32[4,100] add(b, d1)
  s_a = f32[4,2] slice(sum_a), slice={[0:4], [98:100]}
  s_b = f32[4,2] slice(sum_b), slice={[0:4], [98:100]}
  c_a = f32[4,2] collective-permute(s_a), channel_id=1, source_target_pairs={{0,1}}
  c_b = f32[4,2] collective-permute(s_b), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_a, c_b)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, PairedSlicesThroughEquivalentCallsFused) {
  const absl::string_view hlo_string = R"(
HloModule module

%body_a (x: f32[4,100], idx: s32[4]) -> f32[4,100] {
  x = f32[4,100] parameter(0)
  idx = s32[4] parameter(1)
  c0 = s32[] constant(0)
  bc = s32[4] broadcast(c0), dimensions={}
  eq = pred[4] compare(idx, bc), direction=EQ
  beq = pred[4,100] broadcast(eq), dimensions={0}
  neg = f32[4,100] negate(x)
  ROOT sel = f32[4,100] select(beq, neg, x)
}

%body_b (x: f32[4,100], idx: s32[4]) -> f32[4,100] {
  x = f32[4,100] parameter(0)
  idx = s32[4] parameter(1)
  c0 = s32[] constant(0)
  bc = s32[4] broadcast(c0), dimensions={}
  eq = pred[4] compare(idx, bc), direction=EQ
  beq = pred[4,100] broadcast(eq), dimensions={0}
  neg = f32[4,100] negate(x)
  ROOT sel = f32[4,100] select(beq, neg, x)
}

ENTRY entry {
  t = (f32[4,100], f32[4,100]) parameter(0)
  idx = s32[4] iota(), iota_dimension=0
  idx_a = s32[4] copy(idx)
  idx_b = s32[4] copy(idx)
  a = f32[4,100] get-tuple-element(t), index=0
  b = f32[4,100] get-tuple-element(t), index=1
  call_a = f32[4,100] call(a, idx_a), to_apply=%body_a
  call_b = f32[4,100] call(b, idx_b), to_apply=%body_b
  s_a = f32[4,2] slice(call_a), slice={[0:4], [0:2]}
  s_b = f32[4,2] slice(call_b), slice={[0:4], [0:2]}
  c_a = f32[4,2] collective-permute(s_a), channel_id=1, source_target_pairs={{0,1}}
  c_b = f32[4,2] collective-permute(s_b), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_a, c_b)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, PairedSlicesThroughDifferentCallsNotFused) {
  const absl::string_view hlo_string = R"(
HloModule module

%body_a (x: f32[4,100]) -> f32[4,100] {
  x = f32[4,100] parameter(0)
  ROOT r = f32[4,100] negate(x)
}

%body_b (x: f32[4,100]) -> f32[4,100] {
  x = f32[4,100] parameter(0)
  ROOT r = f32[4,100] abs(x)
}

ENTRY entry {
  t = (f32[4,100], f32[4,100]) parameter(0)
  a = f32[4,100] get-tuple-element(t), index=0
  b = f32[4,100] get-tuple-element(t), index=1
  call_a = f32[4,100] call(a), to_apply=%body_a
  call_b = f32[4,100] call(b), to_apply=%body_b
  s_a = f32[4,2] slice(call_a), slice={[0:4], [0:2]}
  s_b = f32[4,2] slice(call_b), slice={[0:4], [0:2]}
  c_a = f32[4,2] collective-permute(s_a), channel_id=1, source_target_pairs={{0,1}}
  c_b = f32[4,2] collective-permute(s_b), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_a, c_b)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, PairedSlicesThroughSameCalleeFused) {
  const absl::string_view hlo_string = R"(
HloModule module

%body (x: f32[4,100], scale: f32[4,100]) -> f32[4,100] {
  x = f32[4,100] parameter(0)
  scale = f32[4,100] parameter(1)
  ROOT r = f32[4,100] maximum(x, scale)
}

ENTRY entry {
  t = (f32[4,100], f32[4,100]) parameter(0)
  scale = f32[4,100] parameter(1)
  a = f32[4,100] get-tuple-element(t), index=0
  b = f32[4,100] get-tuple-element(t), index=1
  call_a = f32[4,100] call(a, scale), to_apply=%body
  call_b = f32[4,100] call(b, scale), to_apply=%body
  s_a = f32[4,2] slice(call_a), slice={[0:4], [0:2]}
  s_b = f32[4,2] slice(call_b), slice={[0:4], [0:2]}
  c_a = f32[4,2] collective-permute(s_a), channel_id=1, source_target_pairs={{0,1}}
  c_b = f32[4,2] collective-permute(s_b), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_a, c_b)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       PairedSlicesThroughCallsWithUnrelatedOperandNotFused) {
  const absl::string_view hlo_string = R"(
HloModule module

%body (x: f32[4,100], scale: f32[4,100]) -> f32[4,100] {
  x = f32[4,100] parameter(0)
  scale = f32[4,100] parameter(1)
  ROOT r = f32[4,100] maximum(x, scale)
}

ENTRY entry {
  t = (f32[4,100], f32[4,100]) parameter(0)
  scale_a = f32[4,100] parameter(1)
  scale_b = f32[4,100] parameter(2)
  a = f32[4,100] get-tuple-element(t), index=0
  b = f32[4,100] get-tuple-element(t), index=1
  call_a = f32[4,100] call(a, scale_a), to_apply=%body
  call_b = f32[4,100] call(b, scale_b), to_apply=%body
  s_a = f32[4,2] slice(call_a), slice={[0:4], [0:2]}
  s_b = f32[4,2] slice(call_b), slice={[0:4], [0:2]}
  c_a = f32[4,2] collective-permute(s_a), channel_id=1, source_target_pairs={{0,1}}
  c_b = f32[4,2] collective-permute(s_b), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_a, c_b)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       PairedSlicesThroughCallsWithAllEquivalentOperandsNotFused) {
  const absl::string_view hlo_string = R"(
HloModule module

%body_a (x: f32[4,100]) -> f32[4,100] {
  x = f32[4,100] parameter(0)
  ROOT r = f32[4,100] negate(x)
}

%body_b (x: f32[4,100]) -> f32[4,100] {
  x = f32[4,100] parameter(0)
  ROOT r = f32[4,100] negate(x)
}

ENTRY entry {
  p = f32[4,100] parameter(0)
  p_a = f32[4,100] copy(p)
  p_b = f32[4,100] copy(p)
  call_a = f32[4,100] call(p_a), to_apply=%body_a
  call_b = f32[4,100] call(p_b), to_apply=%body_b
  s_a = f32[4,2] slice(call_a), slice={[0:4], [0:2]}
  s_b = f32[4,2] slice(call_b), slice={[0:4], [0:2]}
  c_a = f32[4,2] collective-permute(s_a), channel_id=1, source_target_pairs={{0,1}}
  c_b = f32[4,2] collective-permute(s_b), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_a, c_b)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       PairedSlicesThroughPadAndConcatenateWithEquivalentOperandsFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  t = (f32[4,100], f32[4,100]) parameter(0)
  edge = f32[4,1] parameter(1)
  a = f32[4,100] get-tuple-element(t), index=0
  b = f32[4,100] get-tuple-element(t), index=1
  zero_a = f32[] constant(0)
  zero_b = f32[] constant(0)
  pad_a = f32[4,101] pad(a, zero_a), padding=0_0x0_1
  pad_b = f32[4,101] pad(b, zero_b), padding=0_0x0_1
  cat_a = f32[4,102] concatenate(pad_a, edge), dimensions={1}
  cat_b = f32[4,102] concatenate(pad_b, edge), dimensions={1}
  s_a = f32[4,2] slice(cat_a), slice={[0:4], [0:2]}
  s_b = f32[4,2] slice(cat_b), slice={[0:4], [0:2]}
  c_a = f32[4,2] collective-permute(s_a), channel_id=1, source_target_pairs={{0,1}}
  c_b = f32[4,2] collective-permute(s_b), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_a, c_b)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       PairedSlicesThroughSelectAndDynamicSlicesWithEquivalentOperandsFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  t = (f32[4,100], f32[4,100]) parameter(0)
  base = f32[4,100] parameter(1)
  other = f32[4,100] parameter(2)
  mask = pred[4,100] parameter(3)
  mask_a = pred[4,100] copy(mask)
  mask_b = pred[4,100] copy(mask)
  a = f32[4,100] get-tuple-element(t), index=0
  b = f32[4,100] get-tuple-element(t), index=1
  sel_a = f32[4,100] select(mask_a, a, other)
  sel_b = f32[4,100] select(mask_b, b, other)
  i_a = s32[] constant(0)
  j_a = s32[] constant(1)
  i_b = s32[] constant(0)
  j_b = s32[] constant(1)
  ds_a = f32[4,50] dynamic-slice(sel_a, i_a, j_a), dynamic_slice_sizes={4,50}
  ds_b = f32[4,50] dynamic-slice(sel_b, i_b, j_b), dynamic_slice_sizes={4,50}
  dus_a = f32[4,100] dynamic-update-slice(base, ds_a, i_a, j_a)
  dus_b = f32[4,100] dynamic-update-slice(base, ds_b, i_b, j_b)
  s_a = f32[4,2] slice(dus_a), slice={[0:4], [0:2]}
  s_b = f32[4,2] slice(dus_b), slice={[0:4], [0:2]}
  c_a = f32[4,2] collective-permute(s_a), channel_id=1, source_target_pairs={{0,1}}
  c_b = f32[4,2] collective-permute(s_b), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_a, c_b)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       PairedFusionThroughArithmeticSeesEarlierSubsumption) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  t = (f32[4,100], f32[4,100]) parameter(0)
  d = f32[4,100] parameter(1)
  zero = f32[] constant(0)
  u = f32[4,100] get-tuple-element(t), index=0
  v = f32[4,100] get-tuple-element(t), index=1
  x = f32[4,100] add(u, d)
  xs = f32[4,2] slice(x), slice={[0:4], [0:2]}
  c_large = f32[4,100] collective-permute(x), channel_id=1, source_target_pairs={{0,1}}
  c_small = f32[4,2] collective-permute(xs), channel_id=2, source_target_pairs={{0,1}}
  halo = f32[4,100] pad(c_small, zero), padding=0_0x0_98
  y = f32[4,100] add(v, halo)
  b = f32[4,100] collective-permute(y), channel_id=3, source_target_pairs={{0,1}}
  ROOT root = (f32[4,100], f32[4,100]) tuple(c_large, b)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[C_LARGE:.*]] = f32[4,100]{{.*}} collective-permute(%x)
// CHECK-NOT: concatenate(
// CHECK: %[[B:.*]] = f32[4,100]{{.*}} collective-permute(%y)
// CHECK-NOT: concatenate(
// CHECK: ROOT {{.*}} tuple(%[[C_LARGE]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest,
       PairedSlicesThroughCommutedAddAndConstantSelectFused) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  t = (f32[4,100], f32[4,100]) parameter(0)
  d0 = f32[4,100] parameter(1)
  d1 = f32[4,100] parameter(2)
  mask = pred[4,100] parameter(3)
  zero = f32[] constant(0)
  bzero = f32[4,100] broadcast(zero), dimensions={}
  a = f32[4,100] get-tuple-element(t), index=0
  b = f32[4,100] get-tuple-element(t), index=1
  ma = f32[4,100] multiply(a, d0)
  mb = f32[4,100] multiply(d1, b)
  sb = f32[4,100] select(mask, mb, bzero)
  sum_a = f32[4,100] add(ma, d0)
  sum_b = f32[4,100] add(d1, sb)
  s_a = f32[4,2] slice(sum_a), slice={[0:4], [98:100]}
  s_b = f32[4,2] slice(sum_b), slice={[0:4], [98:100]}
  c_a = f32[4,2] collective-permute(s_a), channel_id=1, source_target_pairs={{0,1}}
  c_b = f32[4,2] collective-permute(s_b), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_a, c_b)
}
)";
  const absl::string_view expected = R"(
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%{{.*}}, %{{.*}}), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-NOT: collective-permute(
// CHECK-DAG: %[[A:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[B:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[A]], %[[B]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/false);
}

TEST_F(CollectivePermuteCSETest,
       SameRootUnderConstantSelectNotFusedAsPairedRoots) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  x = f32[4,100] parameter(0)
  mask = pred[4,100] parameter(1)
  zero = f32[] constant(0)
  bzero = f32[4,100] broadcast(zero), dimensions={}
  sx = f32[4,100] select(mask, x, bzero)
  sl0 = f32[4,2] slice(x), slice={[0:4], [0:2]}
  sl1 = f32[4,2] slice(sx), slice={[0:4], [0:2]}
  c0 = f32[4,2] collective-permute(sl0), channel_id=1, source_target_pairs={{0,1}}
  c1 = f32[4,2] collective-permute(sl1), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c0, c1)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

TEST_F(CollectivePermuteCSETest, DepthTruncatedPairDoesNotPoisonCache) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  t = (f32[4,10], f32[4,10]) parameter(0)
  a0 = f32[4,10] get-tuple-element(t), index=0
  b0 = f32[4,10] get-tuple-element(t), index=1
  a1 = f32[4,10] negate(a0)
  b1 = f32[4,10] negate(b0)
  a2 = f32[4,10] negate(a1)
  b2 = f32[4,10] negate(b1)
  a3 = f32[4,10] negate(a2)
  b3 = f32[4,10] negate(b2)
  a4 = f32[4,10] negate(a3)
  b4 = f32[4,10] negate(b3)
  a5 = f32[4,10] negate(a4)
  b5 = f32[4,10] negate(b4)
  a6 = f32[4,10] negate(a5)
  b6 = f32[4,10] negate(b5)
  a7 = f32[4,10] negate(a6)
  b7 = f32[4,10] negate(b6)
  a8 = f32[4,10] negate(a7)
  b8 = f32[4,10] negate(b7)
  a9 = f32[4,10] negate(a8)
  b9 = f32[4,10] negate(b8)
  a10 = f32[4,10] negate(a9)
  b10 = f32[4,10] negate(b9)
  a11 = f32[4,10] negate(a10)
  b11 = f32[4,10] negate(b10)
  a12 = f32[4,10] negate(a11)
  b12 = f32[4,10] negate(b11)
  a13 = f32[4,10] negate(a12)
  b13 = f32[4,10] negate(b12)
  a14 = f32[4,10] negate(a13)
  b14 = f32[4,10] negate(b13)
  a15 = f32[4,10] negate(a14)
  b15 = f32[4,10] negate(b14)
  a16 = f32[4,10] negate(a15)
  b16 = f32[4,10] negate(b15)
  a17 = f32[4,10] negate(a16)
  b17 = f32[4,10] negate(b16)
  sd_a = f32[4,2] slice(a17), slice={[0:4], [0:2]}
  sd_b = f32[4,2] slice(b17), slice={[0:4], [0:2]}
  cd_a = f32[4,2] collective-permute(sd_a), channel_id=1, source_target_pairs={{0,1}}
  cd_b = f32[4,2] collective-permute(sd_b), channel_id=2, source_target_pairs={{0,1}}
  ss_a = f32[4,2] slice(a1), slice={[0:4], [2:4]}
  ss_b = f32[4,2] slice(b1), slice={[0:4], [2:4]}
  cs_a = f32[4,2] collective-permute(ss_a), channel_id=3, source_target_pairs={{0,1}}
  cs_b = f32[4,2] collective-permute(ss_b), channel_id=4, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2], f32[4,2], f32[4,2]) tuple(cd_a, cd_b, cs_a, cs_b)
}
)";
  const absl::string_view expected = R"(
// CHECK-DAG: %[[CD_A:.*]] = f32[4,2]{{.*}} collective-permute(%sd_a)
// CHECK-DAG: %[[CD_B:.*]] = f32[4,2]{{.*}} collective-permute(%sd_b)
// CHECK: %[[CONCAT:.*]] = f32[8,2]{{.*}} concatenate(%ss_a, %ss_b), dimensions={0}
// CHECK: %[[CP:.*]] = f32[8,2]{{.*}} collective-permute(%[[CONCAT]])
// CHECK-DAG: %[[SA:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[0:4], [0:2]}
// CHECK-DAG: %[[SB:.*]] = f32[4,2]{{.*}} slice(%[[CP]]), slice={[4:8], [0:2]}
// CHECK: ROOT {{.*}} tuple(%[[CD_A]], %[[CD_B]], %[[SA]], %[[SB]])
)";
  CheckCollectivePermuteCSE(hlo_string, expected,
                            /*enable_enzyme_comms_opt=*/true);
}

// Every operand order of two adds of a value with itself leads to the same
// pair one level down, and the depth limit keeps the answers out of the cache:
// without the visit limit this query visits (4^17 - 1) / 3 pairs.
TEST_F(CollectivePermuteCSETest, VisitLimitBoundsCommutedOperandSearch) {
  const absl::string_view hlo_string = R"(
HloModule module

ENTRY entry {
  a0 = f32[4,10] parameter(0)
  b0 = f32[4,10] parameter(1)
  a1 = f32[4,10] add(a0, a0)
  b1 = f32[4,10] add(b0, b0)
  a2 = f32[4,10] add(a1, a1)
  b2 = f32[4,10] add(b1, b1)
  a3 = f32[4,10] add(a2, a2)
  b3 = f32[4,10] add(b2, b2)
  a4 = f32[4,10] add(a3, a3)
  b4 = f32[4,10] add(b3, b3)
  a5 = f32[4,10] add(a4, a4)
  b5 = f32[4,10] add(b4, b4)
  a6 = f32[4,10] add(a5, a5)
  b6 = f32[4,10] add(b5, b5)
  a7 = f32[4,10] add(a6, a6)
  b7 = f32[4,10] add(b6, b6)
  a8 = f32[4,10] add(a7, a7)
  b8 = f32[4,10] add(b7, b7)
  a9 = f32[4,10] add(a8, a8)
  b9 = f32[4,10] add(b8, b8)
  a10 = f32[4,10] add(a9, a9)
  b10 = f32[4,10] add(b9, b9)
  a11 = f32[4,10] add(a10, a10)
  b11 = f32[4,10] add(b10, b10)
  a12 = f32[4,10] add(a11, a11)
  b12 = f32[4,10] add(b11, b11)
  a13 = f32[4,10] add(a12, a12)
  b13 = f32[4,10] add(b12, b12)
  a14 = f32[4,10] add(a13, a13)
  b14 = f32[4,10] add(b13, b13)
  a15 = f32[4,10] add(a14, a14)
  b15 = f32[4,10] add(b14, b14)
  a16 = f32[4,10] add(a15, a15)
  b16 = f32[4,10] add(b15, b15)
  a17 = f32[4,10] add(a16, a16)
  b17 = f32[4,10] add(b16, b16)
  s_a = f32[4,2] slice(a17), slice={[0:4], [0:2]}
  s_b = f32[4,2] slice(b17), slice={[0:4], [0:2]}
  c_a = f32[4,2] collective-permute(s_a), channel_id=1, source_target_pairs={{0,1}}
  c_b = f32[4,2] collective-permute(s_b), channel_id=2, source_target_pairs={{0,1}}
  ROOT root = (f32[4,2], f32[4,2]) tuple(c_a, c_b)
}
)";
  CheckCollectivePermuteCSE(hlo_string, std::nullopt,
                            /*enable_enzyme_comms_opt=*/true);
}

}  // namespace
}  // namespace xla
