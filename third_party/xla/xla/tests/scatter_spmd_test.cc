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

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo_module_config.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/tests/literal_test_util.h"

namespace xla {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::AllOf;
using ::testing::Each;
using ::testing::SizeIs;

MATCHER_P(NearOrEqualTo, expected, "") {
  const ::testing::AssertionResult result =
      LiteralTestUtil::NearOrEqual(*expected, arg, ErrorSpec{1e-4, 1e-4});
  if (!result) {
    *result_listener << result.message();
    return false;
  }
  return true;
}

class ScatterSpmdTest : public HloTestBase {
 protected:
  absl::StatusOr<std::vector<Literal>> RunSpmd4Partitions(
      absl::string_view hlo_string,
      absl::Span<const Literal* const> arguments) {
    DeviceAssignment device_assignment(/*replica_count=*/1,
                                       /*computation_count=*/4);
    for (int64_t p = 0; p < 4; ++p) {
      device_assignment(0, p) = p;
    }
    HloModuleConfig config = GetModuleConfigForTest(
        /*replica_count=*/1, /*num_partitions=*/4, device_assignment);
    config.set_use_spmd_partitioning(true);
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(hlo_string, config));
    return ExecuteReplicated(std::move(module), arguments, /*num_devices=*/4,
                             &device_assignment, /*run_hlo_passes=*/true,
                             /*use_threads=*/true);
  }
};

TEST_F(ScatterSpmdTest, IndexPassthroughScatterUnevenPartialReplicate) {
  constexpr absl::string_view kHloString = R"(
HloModule test

min_f32 (lhs: f32[], rhs: f32[]) -> f32[] {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT min = f32[] minimum(lhs, rhs)
}

ENTRY main {
  p0 = f32[8,8] parameter(0), sharding={replicated}
  p1 = s32[5,2] parameter(1), sharding={replicated}
  p2 = f32[5] parameter(2), sharding={replicated}
  indices = s32[5,2] custom-call(p1), custom_call_target="Sharding", sharding={devices=[1,2,2]0,2,1,3 last_tile_dim_replicate}
  updates = f32[5] custom-call(p2), custom_call_target="Sharding", sharding={devices=[2,2]0,1,2,3 last_tile_dim_replicate}
  ROOT scatter = f32[8,8] scatter(p0, indices, updates),
      update_window_dims={},
      inserted_window_dims={0,1},
      scatter_dims_to_operand_dims={0,1},
      index_vector_dim=1,
      to_apply=min_f32,
      sharding={replicated}
}
)";
  Literal input = LiteralUtil::CreateFull<float>({8, 8}, 77.0f);
  Literal indices =
      LiteralUtil::CreateR2<int32_t>({{7, 1}, {2, 3}, {3, 5}, {5, 2}, {1, 7}});
  Literal updates =
      LiteralUtil::CreateR1<float>({10.0f, 20.0f, 30.0f, 40.0f, 50.0f});
  Literal expected = LiteralUtil::CreateFull<float>({8, 8}, 77.0f);
  expected.Set<float>({7, 1}, 10.0f);
  expected.Set<float>({2, 3}, 20.0f);
  expected.Set<float>({3, 5}, 30.0f);
  expected.Set<float>({5, 2}, 40.0f);
  expected.Set<float>({1, 7}, 50.0f);
  EXPECT_THAT(RunSpmd4Partitions(kHloString, {&input, &indices, &updates}),
              IsOkAndHolds(AllOf(SizeIs(4), Each(NearOrEqualTo(&expected)))));
}

TEST_F(ScatterSpmdTest, IndexPassthroughScatterPartialReplicateHaloExchange) {
  constexpr absl::string_view kHloString = R"(
HloModule test

min_f32 (lhs: f32[], rhs: f32[]) -> f32[] {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT min = f32[] minimum(lhs, rhs)
}

ENTRY main {
  p0 = f32[8,4] parameter(0), sharding={replicated}
  p1 = s32[6,1] parameter(1), sharding={replicated}
  p2 = f32[6,4] parameter(2), sharding={replicated}
  indices = s32[6,1] custom-call(p1), custom_call_target="Sharding", sharding={devices=[2,1,2]0,1,2,3 last_tile_dim_replicate}
  updates = f32[6,4] custom-call(p2), custom_call_target="Sharding", sharding={devices=[4,1]0,1,2,3}
  ROOT scatter = f32[8,4] scatter(p0, indices, updates),
      update_window_dims={1},
      inserted_window_dims={0},
      scatter_dims_to_operand_dims={0},
      index_vector_dim=1,
      to_apply=min_f32,
      sharding={replicated}
}
)";
  Literal input = LiteralUtil::CreateFull<float>({8, 4}, 77.0f);
  Literal indices =
      LiteralUtil::CreateR2<int32_t>({{7}, {2}, {3}, {5}, {1}, {4}});
  Literal updates =
      LiteralUtil::CreateR2<float>({{10.0f, 11.0f, 12.0f, 13.0f},
                                    {20.0f, 21.0f, 22.0f, 23.0f},
                                    {30.0f, 31.0f, 32.0f, 33.0f},
                                    {40.0f, 41.0f, 42.0f, 43.0f},
                                    {50.0f, 51.0f, 52.0f, 53.0f},
                                    {60.0f, 61.0f, 62.0f, 63.0f}});
  Literal expected = LiteralUtil::CreateFull<float>({8, 4}, 77.0f);
  for (int64_t col = 0; col < 4; ++col) {
    expected.Set<float>({7, col}, 10.0f + col);
    expected.Set<float>({2, col}, 20.0f + col);
    expected.Set<float>({3, col}, 30.0f + col);
    expected.Set<float>({5, col}, 40.0f + col);
    expected.Set<float>({1, col}, 50.0f + col);
    expected.Set<float>({4, col}, 60.0f + col);
  }
  EXPECT_THAT(RunSpmd4Partitions(kHloString, {&input, &indices, &updates}),
              IsOkAndHolds(AllOf(SizeIs(4), Each(NearOrEqualTo(&expected)))));
}

TEST_F(ScatterSpmdTest, IndexPassthroughScatterPartialReplicateAllToAll) {
  constexpr absl::string_view kHloString = R"(
HloModule test

min_f32 (lhs: f32[], rhs: f32[]) -> f32[] {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT min = f32[] minimum(lhs, rhs)
}

ENTRY main {
  p0 = f32[8,2] parameter(0), sharding={replicated}
  p1 = s32[5,4,1] parameter(1), sharding={replicated}
  p2 = f32[5,4,2] parameter(2), sharding={replicated}
  indices = s32[5,4,1] custom-call(p1), custom_call_target="Sharding", sharding={devices=[1,2,1,2]0,1,2,3 last_tile_dim_replicate}
  updates = f32[5,4,2] custom-call(p2), custom_call_target="Sharding", sharding={devices=[2,2,1]0,1,2,3}
  ROOT scatter = f32[8,2] scatter(p0, indices, updates),
      update_window_dims={2},
      inserted_window_dims={0},
      scatter_dims_to_operand_dims={0},
      index_vector_dim=2,
      to_apply=min_f32,
      sharding={replicated}
}
)";
  Literal input = LiteralUtil::CreateFull<float>({8, 2}, 77.0f);
  Literal indices = LiteralUtil::CreateR3<int32_t>({{{7}, {1}, {2}, {3}},
                                                    {{2}, {4}, {5}, {6}},
                                                    {{3}, {6}, {1}, {7}},
                                                    {{5}, {7}, {4}, {2}},
                                                    {{1}, {3}, {7}, {5}}});
  Literal updates = LiteralUtil::CreateFull<float>({5, 4, 2}, 10.0f);
  Literal expected = LiteralUtil::CreateFull<float>({8, 2}, 10.0f);
  expected.Set<float>({0, 0}, 77.0f);
  expected.Set<float>({0, 1}, 77.0f);
  EXPECT_THAT(RunSpmd4Partitions(kHloString, {&input, &indices, &updates}),
              IsOkAndHolds(AllOf(SizeIs(4), Each(NearOrEqualTo(&expected)))));
}

TEST_F(ScatterSpmdTest, IndexPassthroughScatterAllToAllUnevenPad) {
  constexpr absl::string_view kHloString = R"(
HloModule test

min_f32 (lhs: f32[], rhs: f32[]) -> f32[] {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT min = f32[] minimum(lhs, rhs)
}

ENTRY main {
  p0 = f32[8,2] parameter(0), sharding={replicated}
  p1 = s32[5,4,1] parameter(1), sharding={replicated}
  p2 = f32[5,4,2] parameter(2), sharding={replicated}
  indices = s32[5,4,1] custom-call(p1), custom_call_target="Sharding", sharding={devices=[1,4,1]0,1,2,3}
  updates = f32[5,4,2] custom-call(p2), custom_call_target="Sharding", sharding={devices=[4,1,1]0,1,2,3}
  ROOT scatter = f32[8,2] scatter(p0, indices, updates),
      update_window_dims={2},
      inserted_window_dims={0},
      scatter_dims_to_operand_dims={0},
      index_vector_dim=2,
      to_apply=min_f32,
      sharding={replicated}
}
)";
  Literal input = LiteralUtil::CreateFull<float>({8, 2}, 77.0f);
  Literal indices = LiteralUtil::CreateR3<int32_t>({{{7}, {1}, {2}, {3}},
                                                    {{2}, {4}, {5}, {6}},
                                                    {{3}, {6}, {1}, {7}},
                                                    {{5}, {7}, {4}, {2}},
                                                    {{1}, {3}, {7}, {5}}});
  Literal updates = LiteralUtil::CreateFull<float>({5, 4, 2}, 10.0f);
  Literal expected = LiteralUtil::CreateFull<float>({8, 2}, 10.0f);
  expected.Set<float>({0, 0}, 77.0f);
  expected.Set<float>({0, 1}, 77.0f);
  EXPECT_THAT(RunSpmd4Partitions(kHloString, {&input, &indices, &updates}),
              IsOkAndHolds(AllOf(SizeIs(4), Each(NearOrEqualTo(&expected)))));
}

TEST_F(ScatterSpmdTest, IndexPassthroughScatterBroadcastIndexUneven) {
  constexpr absl::string_view kHloString = R"(
HloModule test

min_f32 (lhs: f32[], rhs: f32[]) -> f32[] {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT min = f32[] minimum(lhs, rhs)
}

ENTRY main {
  p0 = f32[8,4] parameter(0), sharding={replicated}
  p1 = s32[] parameter(1), sharding={replicated}
  p2 = f32[5,4] parameter(2), sharding={replicated}
  indices = s32[5,1] broadcast(p1), dimensions={}, sharding={replicated}
  updates = f32[5,4] custom-call(p2), custom_call_target="Sharding", sharding={devices=[4,1]0,1,2,3}
  ROOT scatter = f32[8,4] scatter(p0, indices, updates),
      update_window_dims={1},
      inserted_window_dims={0},
      scatter_dims_to_operand_dims={0},
      index_vector_dim=1,
      to_apply=min_f32,
      sharding={replicated}
}
)";
  Literal input = LiteralUtil::CreateFull<float>({8, 4}, 77.0f);
  Literal scalar_idx = LiteralUtil::CreateR0<int32_t>(3);
  Literal updates =
      LiteralUtil::CreateR2<float>({{10.0f, 11.0f, 12.0f, 13.0f},
                                    {20.0f, 21.0f, 22.0f, 23.0f},
                                    {30.0f, 31.0f, 32.0f, 33.0f},
                                    {40.0f, 41.0f, 42.0f, 43.0f},
                                    {50.0f, 51.0f, 52.0f, 53.0f}});
  Literal expected = LiteralUtil::CreateFull<float>({8, 4}, 77.0f);
  for (int64_t col = 0; col < 4; ++col) {
    expected.Set<float>({3, col}, 10.0f + col);
  }
  EXPECT_THAT(RunSpmd4Partitions(kHloString, {&input, &scalar_idx, &updates}),
              IsOkAndHolds(AllOf(SizeIs(4), Each(NearOrEqualTo(&expected)))));
}

}  // namespace
}  // namespace xla
