/* Copyright 2024 The OpenXLA Authors.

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
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/tests/hlo_test_base.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/test.h"

namespace xla {
namespace {

class NcclGroupExecutionTest : public HloTestBase,
                               public ::testing::WithParamInterface<bool> {
 public:
  NcclGroupExecutionTest() {
    VLOG(1) << "Running with " << test_runner().device_count() << " devices";
  }

 protected:
  // Compiles `hlo` with HLO passes and runs it on `num_replicas` devices.
  absl::StatusOr<std::vector<Literal>> ParseAndExecuteReplicated(
      absl::string_view hlo, int64_t num_replicas) {
    HloModuleConfig config = GetModuleConfigForTest(num_replicas);
    config.mutable_debug_options()
        .set_xla_gpu_experimental_explicit_launch_ordering(GetParam());
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo, config));
    return ExecuteReplicated(std::move(module), absl::Span<Literal* const>{},
                             num_replicas, /*use_threads=*/true,
                             /*run_hlo_passes=*/true);
  }
};

TEST_P(NcclGroupExecutionTest, NcclGroupSendRecvNoWhileLoop) {
  // TODO (rosiezou): remove the channel_id=0 workaround once it is optional.
  const absl::string_view kModuleStr = R"(
  HloModule module_main, entry_computation_layout={()->(f32[], f32[])}

  wrapped_send_recv {
    param0 = f32[] parameter(0)
    param1 = token[] parameter(1)
    send1 = (f32[], u32[], token[]) send(param0, param1), channel_id=0,
      frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2}}}
    param2 = f32[] parameter(2)
    param3 = token[] parameter(3)
    send2 = (f32[], u32[], token[]) send(param2, param3), channel_id=0,
      frontend_attributes={_xla_send_recv_source_target_pairs={{2,3}}}
    param4 = token[] parameter(4)
    recv1 = (f32[], u32[], token[]) recv(param4), channel_id=0,
      frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2}}}
    param5 = token[] parameter(5)
    recv2 = (f32[], u32[], token[]) recv(param5), channel_id=0,
      frontend_attributes={_xla_send_recv_source_target_pairs={{2,3}}}
    ROOT out = ((f32[], u32[], token[]), (f32[], u32[], token[]),
      (f32[], u32[], token[]), (f32[], u32[], token[]))
      tuple(send1, send2, recv1, recv2)
  }

  ENTRY main {
    data1 = f32[] constant(10)
    after-all1 = token[] after-all()
    data2 = f32[] constant(20)
    after-all2 = token[] after-all()
    async-comp-start = ((f32[], token[], f32[], token[], token[], token[]),
      ((f32[], u32[], token[]), (f32[], u32[], token[]),
      (f32[], u32[], token[]), (f32[], u32[], token[])), s32[])
      async-start(data1, after-all1, data2, after-all2, after-all1, after-all2),
      calls=wrapped_send_recv, frontend_attributes={_collectives_group=""}
    async-comp-done = ((f32[], u32[], token[]), (f32[], u32[], token[]),
      (f32[], u32[], token[]), (f32[], u32[], token[]))
      async-done(async-comp-start)
    recv-context1 = (f32[], u32[], token[])
      get-tuple-element(async-comp-done), index=2
    data-out1 = f32[] get-tuple-element(recv-context1), index=0
    recv-context2 = (f32[], u32[], token[])
      get-tuple-element(async-comp-done), index=3
    data-out2 = f32[] get-tuple-element(recv-context2), index=0
    c100 = f32[] constant(100)
    res1 = f32[] dot(data-out1, c100)
    res2 = f32[] dot(data-out2, c100)
    ROOT out = (f32[], f32[]) tuple(res1, res2)
  }

  )";
  const int64_t kNumReplicas = 4;
  if (test_runner().device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << test_runner().device_count() << " available)";
  }

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  config.mutable_debug_options()
      .set_xla_gpu_experimental_explicit_launch_ordering(GetParam());
  std::unique_ptr<VerifiedHloModule> module;
  ASSERT_OK_AND_ASSIGN(module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));
  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> results,
      ExecuteReplicated(std::move(module), absl::Span<Literal* const>{},
                        kNumReplicas, /*use_threads=*/true));
  ASSERT_EQ(results.size(), kNumReplicas);
  // TODO (rosiezou): remove the string comparison once a tuple comparison
  // function is available in LiteralTestUtil.
  EXPECT_EQ(results[0].ToStringWithoutShapeOneline(), "( 0, 0 )");
  EXPECT_EQ(results[1].ToStringWithoutShapeOneline(), "( 1000, 0 )");
  EXPECT_EQ(results[2].ToStringWithoutShapeOneline(), "( 1000, 0 )");
  EXPECT_EQ(results[3].ToStringWithoutShapeOneline(), "( 0, 2000 )");
}

TEST_P(NcclGroupExecutionTest, BidirectionalCommunication) {
  const absl::string_view kModuleStr = R"(
  HloModule module_main, replica_count=4,
    entry_computation_layout={()->(u32[], u32[])}

  bidirectional_ring {
    a = u32[] parameter(0)
    done = u32[] collective-permute(a),
      source_target_pairs={{0,1},{1,2},{2,3},{3,0}}
    done.1 = u32[] collective-permute(a),
      source_target_pairs={{0,3},{1,0},{2,1},{3,2}}
    ROOT tuple = (u32[], u32[]) tuple(done, done.1)
  }

  ENTRY main {
    id = u32[] replica-id()
    async-comm-start = ((u32[]), (u32[], u32[])) async-start(id),
      calls=bidirectional_ring, frontend_attributes={_collectives_group=""}
    ROOT async-comm-done = (u32[], u32[]) async-done(async-comm-start)
  }

  )";
  const int64_t kNumReplicas = 4;
  if (test_runner().device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << test_runner().device_count() << " available)";
  }

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  config.mutable_debug_options()
      .set_xla_gpu_experimental_explicit_launch_ordering(GetParam());
  std::unique_ptr<VerifiedHloModule> module;
  ASSERT_OK_AND_ASSIGN(module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));
  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> results,
      ExecuteReplicated(std::move(module), absl::Span<Literal* const>{},
                        kNumReplicas, /*use_threads=*/true));
  ASSERT_EQ(results.size(), kNumReplicas);
  EXPECT_EQ(results[0].ToStringWithoutShapeOneline(), "( 3, 1 )");
  EXPECT_EQ(results[1].ToStringWithoutShapeOneline(), "( 0, 2 )");
  EXPECT_EQ(results[2].ToStringWithoutShapeOneline(), "( 1, 3 )");
  EXPECT_EQ(results[3].ToStringWithoutShapeOneline(), "( 2, 0 )");
}

// Collectives with the same `collective_group_key` run as one collectives
// group. The two all-reduces are combined, and the concatenate and slices that
// make the combined all-reduce contiguous must stay outside of the group. `x`
// is read after the group completes.
TEST_P(NcclGroupExecutionTest, AllReduceGroup) {
  constexpr absl::string_view kHlo = R"hlo(
  HloModule test, replica_count=2

  add {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT sum = f32[] add(a, b)
  }

  ENTRY main {
    id = u32[] replica-id()
    id.f32 = f32[] convert(id)
    rank = f32[1] reshape(id.f32)
    one = f32[1] constant({1})
    x = f32[1] add(rank, one)
    y = f32[1] add(x, x)
    ar.x = f32[1] all-reduce(x), replica_groups={{0,1}}, to_apply=add,
      frontend_attributes={collective_group_key="g0"}
    ar.y = f32[1] all-reduce(y), replica_groups={{0,1}}, to_apply=add,
      frontend_attributes={collective_group_key="g0"}
    ag.x = f32[2] all-gather(x), dimensions={0}, replica_groups={{0,1}},
      frontend_attributes={collective_group_key="g0"}
    x.times.ar = f32[1] multiply(x, ar.x)
    ROOT result = f32[5] concatenate(ar.x, ar.y, x.times.ar, ag.x),
      dimensions={0}
  })hlo";

  constexpr int64_t kNumReplicas = 2;
  if (test_runner().device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices";
  }

  ASSERT_OK_AND_ASSIGN(std::vector<Literal> results,
                       ParseAndExecuteReplicated(kHlo, kNumReplicas));
  ASSERT_EQ(results.size(), kNumReplicas);
  // {all-reduce(x), all-reduce(y), x * all-reduce(x), all-gather(x)[2]} with
  // x = rank + 1.
  EXPECT_EQ(results[0], LiteralUtil::CreateR1<float>({3, 6, 3, 1, 2}));
  EXPECT_EQ(results[1], LiteralUtil::CreateR1<float>({3, 6, 6, 1, 2}));
}

// Same as above with an all-gather, a reduce-scatter and an all-reduce.
TEST_P(NcclGroupExecutionTest, MixedCollectiveGroup) {
  constexpr absl::string_view kHlo = R"hlo(
  HloModule test, replica_count=2

  add {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT sum = f32[] add(a, b)
  }

  ENTRY main {
    id = u32[] replica-id()
    id.f32 = f32[] convert(id)
    rank = f32[1] reshape(id.f32)
    one = f32[1] constant({1})
    x = f32[1] add(rank, one)
    y = f32[2] concatenate(rank, x), dimensions={0}
    ag = f32[2] all-gather(x), dimensions={0}, replica_groups={{0,1}},
      frontend_attributes={collective_group_key="g0"}
    rs = f32[1] reduce-scatter(y), dimensions={0}, replica_groups={{0,1}},
      to_apply=add, frontend_attributes={collective_group_key="g0"}
    ar = f32[1] all-reduce(x), replica_groups={{0,1}}, to_apply=add,
      frontend_attributes={collective_group_key="g0"}
    x.times.ar = f32[1] multiply(x, ar)
    ROOT result = f32[5] concatenate(ag, rs, ar, x.times.ar), dimensions={0}
  })hlo";

  constexpr int64_t kNumReplicas = 2;
  if (test_runner().device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices";
  }

  ASSERT_OK_AND_ASSIGN(std::vector<Literal> results,
                       ParseAndExecuteReplicated(kHlo, kNumReplicas));
  ASSERT_EQ(results.size(), kNumReplicas);
  // {all-gather(x)[2], reduce-scatter(y), all-reduce(x), x * all-reduce(x)}
  // with x = rank + 1 and y = {rank, rank + 1}.
  EXPECT_EQ(results[0], LiteralUtil::CreateR1<float>({1, 2, 1, 3, 3}));
  EXPECT_EQ(results[1], LiteralUtil::CreateR1<float>({1, 2, 3, 3, 6}));
}

INSTANTIATE_TEST_SUITE_P(ExplicitLaunchOrdering, NcclGroupExecutionTest,
                         ::testing::Bool());

}  // namespace

}  // namespace xla
