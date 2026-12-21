/* Copyright 2023 The OpenXLA Authors.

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

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include "absl/base/nullability.h"
#include "absl/log/check.h"
#include "absl/log/globals.h"
#include "absl/log/log.h"
#include "absl/log/log_entry.h"
#include "absl/log/log_sink.h"
#include "absl/log/log_sink_registry.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "xla/array.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_domain.h"
#include "xla/backends/gpu/tests/collective_ops_e2e_test_base.h"
#include "xla/debug_options_flags.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tests/test_utils.h"
#include "xla/tsl/platform/status_matchers.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/util/command_line_flags.h"
#include "xla/types.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

namespace op = ::xla::testing::opcode_matchers;
namespace m = ::xla::match;
using ::testing::NotNull;

bool IsAsync(const HloInstruction* absl_nonnull inst) {
  CHECK_NE(inst, nullptr);
  return !inst->backend_config<gpu::GpuBackendConfig>()
              .value()
              .collective_backend_config()
              .is_sync();
}

const HloInstruction* FindCollectiveStart(const HloModule* module,
                                          HloOpcode collective_opcode) {
  for (const HloComputation* computation : module->computations()) {
    for (const HloInstruction* instr : computation->instructions()) {
      if (instr->opcode() == HloOpcode::kAsyncStart &&
          instr->async_wrapped_instruction()->opcode() == collective_opcode) {
        return instr;
      }
    }
  }
  return nullptr;
}

const HloInstruction* FindCollectiveDone(const HloModule* module,
                                         HloOpcode collective_opcode) {
  const HloInstruction* start = FindCollectiveStart(module, collective_opcode);
  if (start == nullptr) {
    return nullptr;
  }
  for (const HloInstruction* user : start->users()) {
    if (user->opcode() == HloOpcode::kAsyncDone) {
      return user;
    }
  }
  return nullptr;
}

std::vector<const HloInstruction*> FindCollectiveStarts(
    const HloModule* module, HloOpcode collective_opcode) {
  std::vector<const HloInstruction*> result;
  for (const HloComputation* computation : module->computations()) {
    for (const HloInstruction* instr : computation->instructions()) {
      if (instr->opcode() == HloOpcode::kAsyncStart &&
          instr->async_wrapped_instruction()->opcode() == collective_opcode) {
        result.push_back(instr);
      }
    }
  }
  return result;
}

class CollectiveOpsTestE2E : public CollectiveOpsE2ETestBase {
 public:
  explicit CollectiveOpsTestE2E(size_t memory_size = 128 * kMB,
                                size_t collectives_memory_size = 128 * kMB)
      : CollectiveOpsE2ETestBase(memory_size, collectives_memory_size) {}

  bool HasFp8Support() {
    if (Capability().IsCuda()) {
      return Capability().cuda_compute_capability()->IsAtLeast(8, 9);
    }
    // TODO(Intel-tf): Update this when FP8 is supported.
    if (Capability().IsOneAPI()) return false;
    return Capability().rocm_compute_capability()->has_fp8_support() &&
           GetDebugOptionsForTest().xla_gpu_enable_cublaslt();
  }

  // Ref:
  // https://rocm.docs.amd.com/projects/HIP/en/latest/reference/low_fp_types.html#id4
  bool IsNanooFp8Only() {
    return Capability().IsRocm() &&
           Capability().rocm_compute_capability()->has_nanoo_fp8_support() &&
           !Capability().rocm_compute_capability()->has_ocp_fp8_support();
  }

  void CollectiveOpsVerifyF8Matmul(absl::string_view hlo_text,
                                   const DebugOptions& options) {
    if (!HasFp8Support()) {
      return;
    }
    const int64_t kNumReplicas = 1;
    const int64_t kNumPartitions = 4;
    if (device_count() < kNumReplicas * kNumPartitions) {
      GTEST_SKIP() << "Test requires at least " << kNumReplicas * kNumPartitions
                   << " devices (" << device_count() << " available)";
    }

    HloModuleConfig config = GetModuleConfigForTest(
        /*replica_count=*/kNumReplicas, /*num_partitions=*/kNumPartitions);
    config.set_debug_options(options);
    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnVerifiedModule(hlo_text, config));

    ASSERT_OK_AND_ASSIGN(auto executable,
                         CreateExecutable(std::move(module),
                                          /*run_hlo_passes=*/true));
    ASSERT_OK_AND_ASSIGN(const HloModule* const hlo_module,
                         test_runner().HloModuleFromWrapped(executable.get()));
    std::vector<HloInstruction*> gemm_ops =
        FindInstructions(hlo_module, HloOpcode::kCustomCall);
    for (HloInstruction* gemm_op : gemm_ops) {
      EXPECT_EQ(gemm_op->custom_call_target(), "__cublas$lt$matmul$f8");
    }
  }
};

class AsyncCollectiveOps
    : public CollectiveOpsWithFlagsBase,
      public ::testing::WithParamInterface<std::tuple<bool, bool>> {
 public:
  AsyncCollectiveOps()
      : CollectiveOpsWithFlagsBase(
            /*enable_async=*/std::get<0>(GetParam()),
            /*enable_p2p_memcpy=*/false,
            /*enable_symmetric_buffer=*/std::get<1>(GetParam()),
            /*memory_size=*/8 * kGB,
            /*collectives_memory_size=*/std::get<1>(GetParam()) ? 8 * kGB : 0) {
  }

 protected:
  void SetUp() override {
    CollectiveOpsWithFlagsBase::SetUp();
    if (!IsHopperAndHigher() && enable_symmetric_buffer_) {
      GTEST_SKIP() << "Test requires Hopper or higher";
    }
  }

  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        CollectiveOpsWithFlagsBase::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_emit_collective_reduce(true);
    return debug_options;
  }
};

class MemcpyCollectiveOps : public CollectiveOpsWithFlagsBase,
                            public ::testing::WithParamInterface<bool> {
 public:
  MemcpyCollectiveOps()
      : CollectiveOpsWithFlagsBase(/*enable_async=*/true,
                                   /*enable_p2p_memcpy=*/GetParam(),
                                   /*enable_symmetric_buffer=*/false,
                                   /*memory_size=*/32 * kMB,
                                   /*collectives_memory_size=*/0) {}
};

class AsyncMemcpyCollectiveOps
    : public CollectiveOpsWithFlagsBase,
      public ::testing::WithParamInterface<std::tuple<bool, bool>> {
 public:
  AsyncMemcpyCollectiveOps()
      : CollectiveOpsWithFlagsBase(
            /*enable_async=*/std::get<0>(GetParam()),
            /*enable_p2p_memcpy=*/std::get<1>(GetParam()),
            /*enable_symmetric_buffer=*/false,
            /*memory_size=*/32 * kMB,
            /*collectives_memory_size=*/0) {}
};

std::string GetAsyncTestName(bool is_async) {
  return is_async ? "async" : "sync";
}

std::string GetMemcpyTestName(bool is_memcpy) {
  return is_memcpy ? "memcpy" : "nccl";
}

std::string GetAsyncTestSuiteName(
    const ::testing::TestParamInfo<std::tuple<bool, bool>>& info) {
  std::string test_name = GetAsyncTestName(std::get<0>(info.param));
  if (std::get<1>(info.param)) {
    test_name += "_symmetric";
  }
  return test_name;
}

std::string GetMemcpyTestSuiteName(const ::testing::TestParamInfo<bool>& info) {
  return GetMemcpyTestName(info.param);
}

std::string GetAsyncMemcpyTestSuiteName(
    const ::testing::TestParamInfo<std::tuple<bool, bool>>& info) {
  return absl::StrCat(GetAsyncTestName(std::get<0>(info.param)), "_",
                      GetMemcpyTestName(std::get<1>(info.param)));
}

// Parameterized test class for collectives with memory mode. Iterates over
// supported collectives memory modes and async/sync.
class CollectivesModeOps
    : public CollectiveOpsE2ETestBase,
      public ::testing::WithParamInterface<
          std::tuple<bool, DebugOptions::CollectivesMode>> {
 public:
  CollectivesModeOps()
      : CollectiveOpsE2ETestBase(
            /*memory_size=*/32 * kMB,
            /*collectives_memory_size=*/RequiresCollectiveMemory() ? 32 * kMB
                                                                   : 0),
        enable_async_(std::get<0>(GetParam())),
        collectives_mode_(std::get<1>(GetParam())) {}

 protected:
  void SetUp() override {
    CollectiveOpsE2ETestBase::SetUp();
    if (!IsHopperAndHigher() &&
        (collectives_mode_ == DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY ||
         collectives_mode_ == DebugOptions::COLLECTIVES_PEER_MEMORY)) {
      GTEST_SKIP() << "Test requires Hopper or higher";
    }
  }

  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        CollectiveOpsE2ETestBase::GetDebugOptionsForTest();
    if (enable_async_) {
      debug_options.add_xla_disable_hlo_passes(
          "gpu-convert-async-collectives-to-sync");
    } else {
      debug_options.add_xla_gpu_disable_async_collectives(
          DebugOptions::COLLECTIVEPERMUTE);
      debug_options.add_xla_gpu_disable_async_collectives(
          DebugOptions::ALLGATHER);
    }
    debug_options.set_xla_gpu_collective_permute_mode(collectives_mode_);
    debug_options.set_xla_gpu_all_gather_mode(collectives_mode_);
    if (RequiresCollectiveMemory()) {
      debug_options.set_xla_gpu_experimental_nccl_window_symmetric(true);
    }
    return debug_options;
  }

  bool enable_async() const { return enable_async_; }
  DebugOptions::CollectivesMode collectives_mode() { return collectives_mode_; }

 private:
  static bool RequiresCollectiveMemory() {
    auto mode = std::get<1>(GetParam());
    return mode == DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY;
  }

  bool enable_async_;
  DebugOptions::CollectivesMode collectives_mode_;
};

std::string GetCollectivesModeTestName(DebugOptions::CollectivesMode mode) {
  switch (mode) {
    case DebugOptions::COLLECTIVES_PRIVATE_MEMORY:
      return "private";
    case DebugOptions::COLLECTIVES_PEER_MEMORY:
      return "peer";
    case DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY:
      return "symmetric";
    default:
      return absl::StrCat("mode_", static_cast<int>(mode));
  }
}

std::string GetCollectivesModeTestSuiteName(
    const ::testing::TestParamInfo<
        std::tuple<bool, DebugOptions::CollectivesMode>>& info) {
  return absl::StrCat(GetAsyncTestName(std::get<0>(info.param)), "_",
                      GetCollectivesModeTestName(std::get<1>(info.param)));
}

TEST_P(AsyncCollectiveOps, AsyncAllReduce) {
  const absl::string_view kModuleStr = R"(
      HloModule test

      apply_op {
        x = u32[] parameter(0)
        y = u32[] parameter(1)
        ROOT apply_op = u32[] add(x, y)
      }

      ENTRY test_computation {
        id = u32[] replica-id()
        ROOT all-reduce = u32[] all-reduce(id), to_apply=apply_op
      }
    )";

  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  const bool enable_async_all_reduce = enable_async_;

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  if (enable_async_all_reduce) {
    const HloInstruction* all_reduce_start =
        FindCollectiveStart(hlo_module, HloOpcode::kAllReduce);
    const HloInstruction* all_reduce_done =
        FindCollectiveDone(hlo_module, HloOpcode::kAllReduce);
    EXPECT_THAT(all_reduce_start, NotNull());
    EXPECT_THAT(all_reduce_done, NotNull());
  } else {
    EXPECT_THAT(FindInstruction(hlo_module, HloOpcode::kAllReduce), NotNull());
  }

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  // sum [0, num_devices)
  const uint32_t expected = kNumReplicas * (kNumReplicas - 1) / 2;
  for (int i = 0; i < kNumReplicas; ++i) {
    LiteralTestUtil::ExpectR0Equal<uint32_t>(expected, results[i]);
  }
}

TEST_F(CollectiveOpsTestE2E, MixedCollectiveDomains) {
  const absl::string_view kModuleStr = R"(
    HloModule test, replica_count=2

    add {
      x = u32[] parameter(0)
      y = u32[] parameter(1)
      ROOT sum = u32[] add(x, y)
    }

    ENTRY main {
      id = u32[] replica-id()
      id_vector = u32[1] reshape(id)
      ar = u32[] all-reduce(id), replica_groups={{0,1}}, to_apply=add,
        frontend_attributes={collective_communication_domain="scale_up_fabric"}
      ag = u32[2] all-gather(id_vector), replica_groups={{0,1}}, dimensions={0}
      cp = u32[] collective-permute(id), source_target_pairs={{0,1},{1,0}},
        frontend_attributes={collective_communication_domain="scale_up_fabric"}
      ROOT result = (u32[], u32[2], u32[]) tuple(ar, ag, cp)
    }
  )";
  constexpr int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_experimental_enable_collective_multi_streaming(
      true);
  HloModuleConfig config = GetModuleConfigForTest(kNumReplicas);
  config.set_debug_options(debug_options);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));
  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloInstruction* all_reduce =
      FindInstruction(execution_result.optimized_module, HloOpcode::kAllReduce);
  const HloInstruction* all_gather =
      FindInstruction(execution_result.optimized_module, HloOpcode::kAllGather);
  const HloInstruction* collective_permute = FindInstruction(
      execution_result.optimized_module, HloOpcode::kCollectivePermute);
  ASSERT_THAT(all_reduce, NotNull());
  ASSERT_THAT(all_gather, NotNull());
  ASSERT_THAT(collective_permute, NotNull());

  ASSERT_OK_AND_ASSIGN(gpu::GpuBackendConfig all_reduce_config,
                       all_reduce->backend_config<gpu::GpuBackendConfig>());
  ASSERT_OK_AND_ASSIGN(gpu::GpuBackendConfig all_gather_config,
                       all_gather->backend_config<gpu::GpuBackendConfig>());
  ASSERT_OK_AND_ASSIGN(
      gpu::GpuBackendConfig collective_permute_config,
      collective_permute->backend_config<gpu::GpuBackendConfig>());
  EXPECT_EQ(
      all_reduce_config.collective_backend_config().communication_domain(),
      gpu::kScaleUpFabricCollectiveDomain);
  EXPECT_EQ(
      all_gather_config.collective_backend_config().communication_domain(),
      gpu::kUnspecifiedCollectiveDomain);
  EXPECT_EQ(collective_permute_config.collective_backend_config()
                .communication_domain(),
            gpu::kScaleUpFabricCollectiveDomain);

  ASSERT_EQ(execution_result.results.size(), kNumReplicas);
  for (int i = 0; i < kNumReplicas; ++i) {
    std::vector<Literal> elements =
        execution_result.results[i].DecomposeTuple();
    ASSERT_EQ(elements.size(), 3);
    LiteralTestUtil::ExpectR0Equal<uint32_t>(1, elements[0]);
    LiteralTestUtil::ExpectR1Equal<uint32_t>({0, 1}, elements[1]);
    LiteralTestUtil::ExpectR0Equal<uint32_t>(1 - i, elements[2]);
  }
}

TEST_P(AsyncCollectiveOps, AsyncCollectiveBroadcast) {
  const absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    replica = u32[] replica-id()
    ten = u32[] constant(10)
    sum = u32[] add(replica, ten)
    p = u32[2] broadcast(sum), dimensions={}
    bcast = u32[2] collective-broadcast(p), replica_groups={{1, 0}}
    ROOT res = copy(bcast)
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  const bool enable_async_collective_broadcast = enable_async_;
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  if (enable_async_collective_broadcast) {
    HloInstruction* cb_start =
        FindInstruction(hlo_module, HloOpcode::kAsyncStart);
    HloInstruction* cb_done =
        FindInstruction(hlo_module, HloOpcode::kAsyncDone);
    EXPECT_THAT(cb_start, NotNull());
    EXPECT_THAT(cb_done, NotNull());
  } else {
    EXPECT_THAT(FindInstruction(hlo_module, HloOpcode::kCollectiveBroadcast),
                NotNull());
  }

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({11, 11}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({11, 11}, results[1]);
}

TEST_P(AsyncCollectiveOps, AsyncCollectiveBroadcastDynamicRoot) {
  // The broadcast root rank is not encoded in `replica_groups` (whose first
  // member would be the static root); instead it is supplied at run time by the
  // trailing S32 operand. With `replica_groups={{0, 1}}` a static broadcast
  // would source from replica 0 (value 10), so selecting root rank 1 at run
  // time (replica 1, value 11) proves the root is chosen dynamically.
  constexpr absl::string_view kModuleTemplate = R"(
  HloModule test
  ENTRY test_computation {
    replica = u32[] replica-id()
    ten = u32[] constant(10)
    sum = u32[] add(replica, ten)
    p = u32[2] broadcast(sum), dimensions={}
    root = s32[1] constant({$0})
    bcast = u32[2] collective-broadcast(p, root),
        replica_groups={{0, 1}}, has_dynamic_root=true
    ROOT res = copy(bcast)
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  // (root rank -> broadcast value seen by every replica).
  for (const auto& [root_rank, expected] :
       std::vector<std::pair<int, uint32_t>>{{0, 10}, {1, 11}}) {
    ASSERT_OK_AND_ASSIGN(
        auto module,
        ParseAndReturnVerifiedModule(
            absl::Substitute(kModuleTemplate, root_rank), kNumReplicas));

    ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                         ExecuteReplicated(std::move(module)));

    const HloModule* hlo_module = execution_result.optimized_module;
    if (enable_async_) {
      HloInstruction* cb_start =
          FindInstruction(hlo_module, HloOpcode::kAsyncStart);
      HloInstruction* cb_done =
          FindInstruction(hlo_module, HloOpcode::kAsyncDone);
      ASSERT_THAT(cb_start, NotNull());
      ASSERT_THAT(cb_done, NotNull());
      EXPECT_TRUE(Cast<HloCollectiveBroadcastInstruction>(
                      cb_start->async_wrapped_instruction())
                      ->has_dynamic_root());
    } else {
      HloInstruction* cb =
          FindInstruction(hlo_module, HloOpcode::kCollectiveBroadcast);
      ASSERT_THAT(cb, NotNull());
      EXPECT_TRUE(
          Cast<HloCollectiveBroadcastInstruction>(cb)->has_dynamic_root());
    }

    const std::vector<Literal>& results = execution_result.results;
    ASSERT_EQ(results.size(), kNumReplicas);
    for (int i = 0; i < kNumReplicas; ++i) {
      LiteralTestUtil::ExpectR1Equal<uint32_t>({expected, expected},
                                               results[i]);
    }
  }
}

TEST_P(AsyncCollectiveOps, AsyncCollectiveReduce) {
  // collective-reduce reduces across the replica group and writes the result
  // only to the root rank (rank 0 of the group by default), unlike all-reduce.
  const absl::string_view kModuleStr = R"(
  HloModule test
  apply_op {
    x = u32[] parameter(0)
    y = u32[] parameter(1)
    ROOT apply_op = u32[] add(x, y)
  }
  ENTRY test_computation {
    id = u32[] replica-id()
    one = u32[] constant(1)
    val = u32[] add(id, one)
    ROOT cr = u32[] collective-reduce(val), replica_groups={{0, 1}},
        to_apply=apply_op
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  if (enable_async_) {
    const HloInstruction* cr_start =
        FindCollectiveStart(hlo_module, HloOpcode::kCollectiveReduce);
    const HloInstruction* cr_done =
        FindCollectiveDone(hlo_module, HloOpcode::kCollectiveReduce);
    EXPECT_THAT(cr_start, NotNull());
    EXPECT_THAT(cr_done, NotNull());
  } else {
    EXPECT_THAT(FindInstruction(hlo_module, HloOpcode::kCollectiveReduce),
                NotNull());
  }

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  // Sum of (replica_id + 1) over replicas {0, 1} = 1 + 2 = 3, written to the
  // root rank (replica 0). Non-root outputs are left undefined by the reduce.
  LiteralTestUtil::ExpectR0Equal<uint32_t>(3, results[0]);
}

TEST_P(AsyncCollectiveOps, AsyncCollectiveReduceDynamicRoot) {
  // The reduce root is supplied at run time by the trailing S32 operand. With
  // `replica_groups={{0, 1}}` a static reduce would write to replica 0, so
  // selecting root rank 1 at run time proves the root is chosen dynamically.
  const absl::string_view kModuleStr = R"(
  HloModule test
  apply_op {
    x = u32[] parameter(0)
    y = u32[] parameter(1)
    ROOT apply_op = u32[] add(x, y)
  }
  ENTRY test_computation {
    id = u32[] replica-id()
    one = u32[] constant(1)
    val = u32[] add(id, one)
    p = u32[2] broadcast(val), dimensions={}
    root = s32[1] constant({1})
    ROOT cr = u32[2] collective-reduce(p, root), replica_groups={{0, 1}},
        to_apply=apply_op, has_dynamic_root=true
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  if (enable_async_) {
    const HloInstruction* cr_start =
        FindCollectiveStart(hlo_module, HloOpcode::kCollectiveReduce);
    EXPECT_THAT(cr_start, NotNull());
    if (cr_start != nullptr) {
      EXPECT_TRUE(Cast<HloCollectiveReduceInstruction>(
                      cr_start->async_wrapped_instruction())
                      ->has_dynamic_root());
    }
  } else {
    const HloInstruction* cr_sync =
        FindInstruction(hlo_module, HloOpcode::kCollectiveReduce);
    EXPECT_THAT(cr_sync, NotNull());
    if (cr_sync != nullptr) {
      EXPECT_TRUE(
          Cast<HloCollectiveReduceInstruction>(cr_sync)->has_dynamic_root());
    }
  }

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  // Reduced sum (3) is written to the runtime-selected root rank (replica 1).
  LiteralTestUtil::ExpectR1Equal<uint32_t>({3, 3}, results[1]);
}

TEST_P(CollectivesModeOps, AllGather) {
  const absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    id = u32[] replica-id()
    id2 = u32[1, 2] broadcast(id), dimensions={}
    a0 = u32[1, 2] constant({{10, 15}})
    a1 = u32[1, 2] add(id2, a0)
    allgather = u32[2, 2] all-gather(a1), dimensions={0}
    ROOT out = u32[4] reshape(allgather)
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  if (enable_async()) {
    const HloInstruction* all_gather_start =
        FindCollectiveStart(hlo_module, HloOpcode::kAllGather);
    const HloInstruction* all_gather_done =
        FindCollectiveDone(hlo_module, HloOpcode::kAllGather);
    EXPECT_THAT(all_gather_start, NotNull());
    EXPECT_THAT(all_gather_done, NotNull());
  } else {
    EXPECT_THAT(FindInstruction(hlo_module, HloOpcode::kAllGather), NotNull());
  }

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  for (const Literal& result : results) {
    LiteralTestUtil::ExpectR1Equal<uint32_t>({10, 15, 11, 16}, result);
  }
}

TEST_P(CollectivesModeOps, AllGatherMixedTypes) {
  const absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    id = u32[] replica-id()
    id2 = u32[1, 2] broadcast(id), dimensions={}
    a0 = u32[1, 2] constant({{10, 15}})
    a1 = u32[1, 2] add(id2, a0)
    a2 = f32[1, 2] convert(a1)
    allgather = (u32[2, 2], f32[2,2]) all-gather(a1, a2), dimensions={0}
    gte0 = u32[2,2] get-tuple-element(allgather), index=0
    gte1 = f32[2,2] get-tuple-element(allgather), index=1
    out0 = u32[4] reshape(gte0)
    out1 = f32[4] reshape(gte1)
    ROOT out = (u32[4], f32[4]) tuple(out0, out1)
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  if (enable_async()) {
    const HloInstruction* all_gather_start =
        FindCollectiveStart(hlo_module, HloOpcode::kAllGather);
    const HloInstruction* all_gather_done =
        FindCollectiveDone(hlo_module, HloOpcode::kAllGather);
    EXPECT_THAT(all_gather_start, NotNull());
    EXPECT_THAT(all_gather_done, NotNull());
  } else {
    EXPECT_THAT(FindInstruction(hlo_module, HloOpcode::kAllGather), NotNull());
  }

  std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  for (Literal& result : results) {
    std::vector<Literal> tuple_results = result.DecomposeTuple();
    LiteralTestUtil::ExpectR1Equal<uint32_t>({10, 15, 11, 16},
                                             tuple_results[0]);
    LiteralTestUtil::ExpectR1Equal<float>({10.0, 15.0, 11.0, 16.0},
                                          tuple_results[1]);
  }
}

// Extend multi-input AllGather coverage to large BF16 buffers and four GPUs.
class AllGatherGroupedTest : public CollectiveOpsE2ETestBase {
 public:
  AllGatherGroupedTest()
      : CollectiveOpsE2ETestBase(/*memory_size=*/256 * kMB,
                                 /*collectives_memory_size=*/128 * kMB) {}

 protected:
  static constexpr int kNumReplicas = 4;
  static constexpr int kNumBuffers = 2;
  static constexpr int64_t kElementsPerRank = 8388608;

  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions options = CollectiveOpsE2ETestBase::GetDebugOptionsForTest();
    // Use synchronous AllGather with private memory and no graph capture.
    options.add_xla_gpu_disable_async_collectives(DebugOptions::ALLGATHER);
    options.set_xla_gpu_all_gather_mode(
        DebugOptions::COLLECTIVES_PRIVATE_MEMORY);
    options.clear_xla_gpu_enable_command_buffer();
    return options;
  }

  static Literal MakeInput(int buffer, int rank) {
    Literal input = Literal::CreateFromShape(
        ShapeUtil::MakeShape(BF16, {kElementsPerRank}));
    // All values are integers in [0, 127], exactly representable in BF16.
    std::mt19937 rng(buffer * kNumReplicas + rank);
    std::uniform_int_distribution<int> distribution(0, 15);
    const int base = (buffer * kNumReplicas + rank) * 16;
    absl::Span<bfloat16> data = input.data<bfloat16>();
    for (int64_t i = 0; i < kElementsPerRank; ++i) {
      data[i] = bfloat16(static_cast<float>(base + distribution(rng)));
    }
    return input;
  }
};

TEST_F(AllGatherGroupedTest, LargeTwoInputs4GpuBF16) {
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  // Gather two 16 MiB inputs per rank using two calls in the same group.
  constexpr absl::string_view kHlo = R"(
HloModule grouped_all_gather

ENTRY main {
  a = bf16[8388608]{0} parameter(0)
  b = bf16[8388608]{0} parameter(1)
  ROOT gathered = (bf16[33554432]{0}, bf16[33554432]{0})
    all-gather(a, b), dimensions={0},
    replica_groups={{0,1,2,3}}
}
)";
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kHlo, kNumReplicas));

  // Prepare inputs and expected outputs.
  std::vector<std::vector<Literal>> inputs(kNumReplicas);
  Literal expected = Literal::CreateFromShape(
      module->entry_computation()->root_instruction()->shape());
  for (int buffer = 0; buffer < kNumBuffers; ++buffer) {
    for (int rank = 0; rank < kNumReplicas; ++rank) {
      inputs[rank].push_back(MakeInput(buffer, rank));
      const auto data = inputs[rank].back().data<bfloat16>();
      std::copy(
          data.begin(), data.end(),
          expected.data<bfloat16>({buffer}).begin() + rank * kElementsPerRank);
    }
  }
  std::vector<std::vector<Literal*>> arguments(kNumReplicas);
  for (int rank = 0; rank < kNumReplicas; ++rank) {
    arguments[rank].reserve(kNumBuffers);
    for (int buffer = 0; buffer < kNumBuffers; ++buffer) {
      arguments[rank].push_back(&inputs[rank][buffer]);
    }
  }

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution,
                       ExecuteReplicated(std::move(module), arguments));

  // Check that one AllGather with two inputs remains after compilation.
  int all_gather_count = 0;
  for (const HloComputation* computation :
       execution.optimized_module->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kAllGather) {
        ++all_gather_count;
        EXPECT_EQ(instruction->operand_count(), kNumBuffers);
      }
    }
  }
  EXPECT_EQ(all_gather_count, 1);

  ASSERT_EQ(execution.results.size(), kNumReplicas);
  for (int rank = 0; rank < kNumReplicas; ++rank) {
    EXPECT_TRUE(LiteralTestUtil::Equal(expected, execution.results[rank]))
        << "destination rank " << rank;
  }
}

TEST_P(CollectivesModeOps, CollectivePermute) {
  const absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    replica = u32[] replica-id()
    ten = u32[] constant(10)
    sum = u32[] add(replica, ten)
    p = u32[2] broadcast(sum), dimensions={}
    permute = u32[2] collective-permute(p), source_target_pairs={{1,0}, {0,1}}
    ROOT copy = u32[2] copy(permute)
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  if (enable_async()) {
    const HloInstruction* cp_start =
        FindCollectiveStart(hlo_module, HloOpcode::kCollectivePermute);
    const HloInstruction* cp_done =
        FindCollectiveDone(hlo_module, HloOpcode::kCollectivePermute);
    ASSERT_THAT(cp_start, NotNull());
    ASSERT_THAT(cp_done, NotNull());
  } else {
    EXPECT_THAT(FindInstruction(hlo_module, HloOpcode::kCollectivePermute),
                NotNull());
  }

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({11, 11}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({10, 10}, results[1]);
}

// Verifies that collective-permute works correctly when the input is a
// parameter (allocated in default memory space S(0)) and the result is returned
// directly. The copy insertion pass must insert copies to move parameter data
// into collective memory space when required.
TEST_P(CollectivesModeOps, CollectivePermuteOnParameters) {
  const absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    p = u32[2] parameter(0)
    ROOT permute = u32[2] collective-permute(p), source_target_pairs={{1,0}, {0,1}}
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  // Replica 0 gets {10, 10}, replica 1 gets {11, 11}.
  auto arg0 = LiteralUtil::CreateR1<uint32_t>({10, 10});
  auto arg1 = LiteralUtil::CreateR1<uint32_t>({11, 11});
  std::vector<std::vector<Literal*>> args = {{&arg0}, {&arg1}};

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module), args));

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  // After permute: replica 0 receives from replica 1, replica 1 from replica 0.
  LiteralTestUtil::ExpectR1Equal<uint32_t>({11, 11}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({10, 10}, results[1]);
}

TEST_P(CollectivesModeOps, CombinedCollectivePermute) {
  const absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    replica = u32[] replica-id()
    ten = u32[] constant(10)
    sum = u32[] add(replica, ten)
    replica.1 = u32[2] broadcast(replica), dimensions={}
    sum.1 = u32[2] broadcast(sum), dimensions={}
    permute = (u32[2], u32[2]) collective-permute(replica.1, sum.1), source_target_pairs={{1,0}, {0,1}}
    gte0 = get-tuple-element(permute), index=0
    gte1 = get-tuple-element(permute), index=1
    ROOT concat = u32[4] concatenate(gte0, gte1), dimensions={0}
  }
  )";
  const int64_t kNumReplicas = 2;

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  if (enable_async()) {
    const HloInstruction* cp_start =
        FindCollectiveStart(hlo_module, HloOpcode::kCollectivePermute);
    const HloInstruction* cp_done =
        FindCollectiveDone(hlo_module, HloOpcode::kCollectivePermute);
    EXPECT_THAT(cp_start, NotNull());
    EXPECT_THAT(cp_done, NotNull());
  } else {
    EXPECT_THAT(FindInstruction(hlo_module, HloOpcode::kCollectivePermute),
                NotNull());
  }

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({1, 1, 11, 11}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({0, 0, 10, 10}, results[1]);
}

TEST_P(CollectivesModeOps, CollectivePermuteCombiner) {
  const absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    replica = u32[] replica-id()
    ten = u32[] constant(10)
    sum = u32[] add(replica, ten)
    replica.1 = u32[2] broadcast(replica), dimensions={}
    sum.1 = u32[2] broadcast(sum), dimensions={}
    replica.2 = u32[2] add(replica.1, replica.1)
    permute.0 = u32[2] collective-permute(replica.1), source_target_pairs={{0,1}, {1, 2}, {2, 3}, {3, 0}}
    permute.1 = u32[2] collective-permute(replica.2), source_target_pairs={{0,1}, {1, 2}, {2, 3}, {3, 0}}
    permute.2 = u32[2] collective-permute(sum.1), source_target_pairs={{0,1}, {1, 2}, {2, 3}, {3, 0}}
    ROOT concat = u32[6] concatenate(permute.0, permute.1, permute.2), dimensions={0}
  }
  )";
  const int64_t kNumReplicas = 4;
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));
  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  if (enable_async()) {
    const HloInstruction* cp_start =
        FindCollectiveStart(hlo_module, HloOpcode::kCollectivePermute);
    const HloInstruction* cp_done =
        FindCollectiveDone(hlo_module, HloOpcode::kCollectivePermute);

    EXPECT_THAT(cp_start, NotNull());
    // Count the number of collective permute start instructions in the module
    const int cp_start_count =
        FindCollectiveStarts(hlo_module, HloOpcode::kCollectivePermute).size();
    EXPECT_EQ(cp_start_count, 1)
        << "Expected exactly one CollectivePermuteStart instruction";

    // Expect 3 collective permute instructions combined into one.
    EXPECT_EQ(cp_start->operand_count(), 3);
    EXPECT_THAT(cp_done, NotNull());
  } else {
    const HloInstruction* cp =
        FindInstruction(hlo_module, HloOpcode::kCollectivePermute);
    EXPECT_THAT(cp, NotNull());
    EXPECT_EQ(cp->operand_count(), 3);
  }

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({3, 3, 6, 6, 13, 13}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({0, 0, 0, 0, 10, 10}, results[1]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({1, 1, 2, 2, 11, 11}, results[2]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({2, 2, 4, 4, 12, 12}, results[3]);
}

TEST_F(CollectiveOpsTestE2E, CollectiveGroupAllReduceDifferentReplicaGroups) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  add {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(x, y)
  }

  grouped_all_reduce {
    p0 = f32[4] parameter(0)
    p1 = f32[4] parameter(1)
    all = f32[4] all-reduce(p0),
      replica_groups={{0,1,2,3}}, to_apply=add
    pair01_23 = f32[4] all-reduce(p1),
      replica_groups={{0,1},{2,3}}, to_apply=add
    ROOT tuple = (f32[4], f32[4]) tuple(all, pair01_23)
  }

  ENTRY main {
    p0 = f32[4] parameter(0)
    p1 = f32[4] parameter(1)
    start = ((f32[4], f32[4]), (f32[4], f32[4])) async-start(p0, p1),
      calls=grouped_all_reduce, frontend_attributes={_collectives_group=""}
    ROOT done = (f32[4], f32[4]) async-done(start)
  }
  )";
  const int64_t kNumReplicas = 4;
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));

  std::vector<Literal> all_args;
  std::vector<Literal> pair_args;
  all_args.reserve(kNumReplicas);
  pair_args.reserve(kNumReplicas);
  for (int64_t replica = 0; replica < kNumReplicas; ++replica) {
    all_args.push_back(LiteralUtil::CreateR1<float>(
        {static_cast<float>(replica), static_cast<float>(replica),
         static_cast<float>(replica), static_cast<float>(replica)}));
    pair_args.push_back(LiteralUtil::CreateR1<float>(
        {static_cast<float>(replica), static_cast<float>(replica),
         static_cast<float>(replica), static_cast<float>(replica)}));
  }

  std::vector<std::vector<Literal*>> args(kNumReplicas);
  for (int64_t replica = 0; replica < kNumReplicas; ++replica) {
    args[replica] = {&all_args[replica], &pair_args[replica]};
  }

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module), args));

  std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  std::vector<Literal> replica0 = results[0].DecomposeTuple();
  ASSERT_EQ(replica0.size(), 2);
  LiteralTestUtil::ExpectR1Equal<float>({6, 6, 6, 6}, replica0[0]);
  LiteralTestUtil::ExpectR1Equal<float>({1, 1, 1, 1}, replica0[1]);

  std::vector<Literal> replica1 = results[1].DecomposeTuple();
  ASSERT_EQ(replica1.size(), 2);
  LiteralTestUtil::ExpectR1Equal<float>({6, 6, 6, 6}, replica1[0]);
  LiteralTestUtil::ExpectR1Equal<float>({1, 1, 1, 1}, replica1[1]);

  std::vector<Literal> replica2 = results[2].DecomposeTuple();
  ASSERT_EQ(replica2.size(), 2);
  LiteralTestUtil::ExpectR1Equal<float>({6, 6, 6, 6}, replica2[0]);
  LiteralTestUtil::ExpectR1Equal<float>({5, 5, 5, 5}, replica2[1]);

  std::vector<Literal> replica3 = results[3].DecomposeTuple();
  ASSERT_EQ(replica3.size(), 2);
  LiteralTestUtil::ExpectR1Equal<float>({6, 6, 6, 6}, replica3[0]);
  LiteralTestUtil::ExpectR1Equal<float>({5, 5, 5, 5}, replica3[1]);
}

TEST_F(CollectiveOpsTestE2E, CollectiveGroupWithDegenerateAllReduce) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  add {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(x, y)
  }

  grouped_all_reduce {
    p0 = f32[4] parameter(0)
    p1 = f32[4] parameter(1)
    all = f32[4] all-reduce(p0),
      replica_groups={{0,1}}, to_apply=add
    singleton = f32[4] all-reduce(p1),
      replica_groups={{0},{1}}, to_apply=add
    ROOT tuple = (f32[4], f32[4]) tuple(all, singleton)
  }

  ENTRY main {
    p0 = f32[4] parameter(0)
    p1 = f32[4] parameter(1)
    start = ((f32[4], f32[4]), (f32[4], f32[4])) async-start(p0, p1),
      calls=grouped_all_reduce, frontend_attributes={_collectives_group=""}
    ROOT done = (f32[4], f32[4]) async-done(start)
  }
  )";
  const int64_t kNumReplicas = 2;
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));

  std::vector<Literal> all_args;
  std::vector<Literal> singleton_args;
  all_args.reserve(kNumReplicas);
  singleton_args.reserve(kNumReplicas);
  for (int64_t replica = 0; replica < kNumReplicas; ++replica) {
    all_args.push_back(
        LiteralUtil::CreateR1<float>({static_cast<float>(replica), 1, 2, 3}));
    singleton_args.push_back(LiteralUtil::CreateR1<float>(
        {static_cast<float>(replica + 10), 11, 12, 13}));
  }

  std::vector<std::vector<Literal*>> args(kNumReplicas);
  for (int64_t replica = 0; replica < kNumReplicas; ++replica) {
    args[replica] = {&all_args[replica], &singleton_args[replica]};
  }

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module), args));

  std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  for (int64_t replica = 0; replica < kNumReplicas; ++replica) {
    std::vector<Literal> result = results[replica].DecomposeTuple();
    ASSERT_EQ(result.size(), 2);
    LiteralTestUtil::ExpectR1Equal<float>({1, 2, 4, 6}, result[0]);
    LiteralTestUtil::ExpectR1Equal<float>(
        {static_cast<float>(replica + 10), 11, 12, 13}, result[1]);
  }
}

TEST_F(CollectiveOpsTestE2E, AsyncVariadicAllReduce) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  add {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(x, y)
  }

  variadic_all_reduce {
    p0 = f32[4] parameter(0)
    p1 = f32[4] parameter(1)
    ROOT all-reduce = (f32[4], f32[4]) all-reduce(p0, p1),
      replica_groups={}, to_apply=add
  }

  ENTRY main {
    p0 = f32[4] parameter(0)
    p1 = f32[4] parameter(1)
    start = ((f32[4], f32[4]), (f32[4], f32[4])) async-start(p0, p1),
      calls=variadic_all_reduce
    ROOT done = (f32[4], f32[4]) async-done(start)
  }
  )";

  const int64_t kNumReplicas = 2;
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  // Disable all-reduce-contiguous pass to avoid rewriting the variadic
  // all-reduce in a concatenate, slice and contiguous all-reduce.
  config.mutable_debug_options().add_xla_disable_hlo_passes(
      "all-reduce-contiguous");

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));

  std::vector<Literal> p0_args;
  std::vector<Literal> p1_args;
  p0_args.reserve(kNumReplicas);
  p1_args.reserve(kNumReplicas);

  p0_args.push_back(LiteralUtil::CreateR1<float>({1, 2, 3, 4}));
  p1_args.push_back(LiteralUtil::CreateR1<float>({10, 20, 30, 40}));

  p0_args.push_back(LiteralUtil::CreateR1<float>({5, 6, 7, 8}));
  p1_args.push_back(LiteralUtil::CreateR1<float>({50, 60, 70, 80}));

  std::vector<std::vector<Literal*>> args(kNumReplicas);
  for (int64_t replica = 0; replica < kNumReplicas; ++replica) {
    args[replica] = {&p0_args[replica], &p1_args[replica]};
  }

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module), args));

  std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  for (int64_t replica = 0; replica < kNumReplicas; ++replica) {
    std::vector<Literal> tuple_elements = results[replica].DecomposeTuple();
    ASSERT_EQ(tuple_elements.size(), 2);
    LiteralTestUtil::ExpectR1Equal<float>({6, 8, 10, 12}, tuple_elements[0]);
    LiteralTestUtil::ExpectR1Equal<float>({60, 80, 100, 120},
                                          tuple_elements[1]);
  }
}

TEST_P(AsyncCollectiveOps, AsyncReduceScatter) {
  const absl::string_view kModuleStr = R"(
  HloModule test
  add {
    lhs = u32[] parameter(0)
    rhs = u32[] parameter(1)
    ROOT add = u32[] add(lhs, rhs)
  }

  ENTRY main {
    c0 = u32[8] constant({1, 2, 3, 4, 5, 6, 7, 8})
    c1 = u32[8] constant({10, 11, 12, 13, 14, 15, 16, 17})
    zero = u32[] constant(0)
    id = u32[] replica-id()
    p = pred[] compare(id, zero), direction=EQ
    pb = pred[8] broadcast(p), dimensions={}
    // data = c0 for replica 0 and c1 for replica 1
    data = u32[8] select(pb, c0, c1)
    ROOT ars = u32[4] reduce-scatter(data), replica_groups={},
                      dimensions={0}, to_apply=add
  }
  )";

  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  const bool enable_async_reduce_scatter = enable_async_;
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  if (enable_async_reduce_scatter) {
    HloInstruction* rs_start =
        FindInstruction(hlo_module, HloOpcode::kAsyncStart);
    HloInstruction* rs_done =
        FindInstruction(hlo_module, HloOpcode::kAsyncDone);
    ASSERT_THAT(rs_start, NotNull());
    ASSERT_THAT(rs_done, NotNull());
    HloAsyncInstruction* rs_start_async = Cast<HloAsyncInstruction>(rs_start);
    EXPECT_EQ(rs_start_async->async_wrapped_opcode(),
              HloOpcode::kReduceScatter);
  } else {
    EXPECT_THAT(FindInstruction(hlo_module, HloOpcode::kReduceScatter),
                NotNull());
  }

  const std::vector<Literal>& results = execution_result.results;
  LiteralTestUtil::ExpectR1Equal<uint32_t>({11, 13, 15, 17}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({19, 21, 23, 25}, results[1]);
}

TEST_P(AsyncCollectiveOps, AsyncAllToAllWithSplitDim) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  ENTRY test_computation {
    id = u32[] replica-id()
    id2 = u32[2] broadcast(id), dimensions={}
    a0 = u32[2] constant({10, 15})
    a1 = u32[2] add(id2, a0)
    ROOT a2a = u32[2] all-to-all(u32[2] a1), dimensions={0}
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  const bool enable_async_all_to_all = enable_async_;
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  if (enable_async_all_to_all) {
    HloInstruction* a2a_start =
        FindInstruction(hlo_module, HloOpcode::kAsyncStart);
    HloInstruction* a2a_done =
        FindInstruction(hlo_module, HloOpcode::kAsyncDone);
    ASSERT_THAT(a2a_start, NotNull());
    ASSERT_THAT(a2a_done, NotNull());
    HloAsyncInstruction* a2a_start_async = Cast<HloAsyncInstruction>(a2a_start);
    EXPECT_EQ(a2a_start_async->async_wrapped_opcode(), HloOpcode::kAllToAll);
  } else {
    EXPECT_THAT(FindInstruction(hlo_module, HloOpcode::kAllToAll), NotNull());
  }

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({10, 11}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({15, 16}, results[1]);
}

TEST_F(CollectiveOpsTestE2E, AsyncAllToAllMemCpyWithSplitDim) {
  const absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    id = u32[] replica-id()
    id2 = u32[2, 2] broadcast(id), dimensions={}
    a0 = u32[2, 2] constant({{10, 15}, {20, 25}})
    a1 = u32[2, 2] add(id2, a0)
    all2all = u32[2, 2] all-to-all(a1), dimensions={0}
    ROOT out = u32[4] reshape(all2all)
  }
  )";
  const int64_t kNumReplicas = 2;

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  config.mutable_debug_options().set_xla_gpu_use_memcpy_local_p2p(true);

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));
  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* executable_module = execution_result.optimized_module;
  // Verify that the all-to-all is not decomposed into a tuple all-to-all.
  const HloInstruction* all_to_all =
      FindInstruction(executable_module, HloOpcode::kAllToAll);
  EXPECT_THAT(all_to_all, op::Shape("u32[2, 2]"));

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({10, 15, 11, 16}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({20, 25, 21, 26}, results[1]);
}

TEST_P(AsyncCollectiveOps, AsyncAllToAllWithoutSplitDim) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  ENTRY test_computation {
    id = u32[] replica-id()
    id2 = u32[2] broadcast(id), dimensions={}
    a0 = u32[2] constant({10, 15})
    a1 = u32[2] add(id2, a0)
    a2 = u32[2] constant({4, 4})
    a3 = u32[2] multiply(a1, a2)
    // r0 : a1 = {10, 15}, a2 = {40, 60)
    // r1 : a1 = {11, 16}, a1 = {44, 64}
    // r0: a2a element 0 = {10, 15}, a2a element 1 = {11, 16}
    // r0: a2a element 0 = {40, 60}, a2a element 1 = {44, 64}
    a2a = (u32[2], u32[2]) all-to-all(u32[2] a1, u32[2] a3), replica_groups={{0,1}}
    gte0 = get-tuple-element(a2a), index=0
    gte1 = get-tuple-element(a2a), index=1
    ROOT x = u32[4] concatenate(gte0, gte1), dimensions={0}
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  const bool enable_async_all_to_all = enable_async_;
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  if (enable_async_all_to_all) {
    HloInstruction* a2a_start =
        FindInstruction(hlo_module, HloOpcode::kAsyncStart);
    HloInstruction* a2a_done =
        FindInstruction(hlo_module, HloOpcode::kAsyncDone);
    ASSERT_THAT(a2a_start, NotNull());
    ASSERT_THAT(a2a_done, NotNull());
    HloAsyncInstruction* a2a_start_async = Cast<HloAsyncInstruction>(a2a_start);
    EXPECT_EQ(a2a_start_async->async_wrapped_opcode(), HloOpcode::kAllToAll);
  } else {
    EXPECT_THAT(FindInstruction(hlo_module, HloOpcode::kAllToAll), NotNull());
  }

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({10, 15, 11, 16}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({40, 60, 44, 64}, results[1]);
}

TEST_P(AsyncCollectiveOps, AsyncAllToAllMemCpyWithoutSplitDim) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  ENTRY test_computation {
    id = u32[] replica-id()
    id2 = u32[2] broadcast(id), dimensions={}
    a0 = u32[2] constant({10, 15})
    a1 = u32[2] add(id2, a0)
    a2 = u32[2] constant({4, 4})
    a3 = u32[2] multiply(a1, a2)
    // r0 : a1 = {10, 15}, a2 = {40, 60)
    // r1 : a1 = {11, 16}, a1 = {44, 64}
    // r0: a2a element 0 = {10, 15}, a2a element 1 = {11, 16}
    // r0: a2a element 0 = {40, 60}, a2a element 1 = {44, 64}
    a2a = (u32[2], u32[2]) all-to-all(u32[2] a1, u32[2] a3), replica_groups={{0,1}}
    gte0 = get-tuple-element(a2a), index=0
    gte1 = get-tuple-element(a2a), index=1
    ROOT x = u32[4] concatenate(gte0, gte1), dimensions={0}
  }
  )";
  const int64_t kNumReplicas = 2;
  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  config.mutable_debug_options().set_xla_gpu_use_memcpy_local_p2p(true);

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({10, 15, 11, 16}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({40, 60, 44, 64}, results[1]);
}

TEST_P(AsyncCollectiveOps, AsyncAllToAllNumberOfElementsLargerThanInt32Max) {
  const absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    id = u32[] replica-id()
    id_u8 = u8[] convert(id)
    a0 = u8[2,32768,32768] broadcast(id_u8), dimensions={}
    ROOT a2a = u8[2,32768,32768] all-to-all(u8[2,32768,32768] a0),
      replica_groups={{0,1}}, dimensions={0}
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  const bool enable_async_all_to_all = enable_async_;
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  if (enable_async_all_to_all) {
    HloInstruction* a2a_start =
        FindInstruction(hlo_module, HloOpcode::kAsyncStart);
    HloInstruction* a2a_done =
        FindInstruction(hlo_module, HloOpcode::kAsyncDone);
    ASSERT_THAT(a2a_start, NotNull());
    ASSERT_THAT(a2a_done, NotNull());
    HloAsyncInstruction* a2a_start_async = Cast<HloAsyncInstruction>(a2a_start);
    EXPECT_EQ(a2a_start_async->async_wrapped_opcode(), HloOpcode::kAllToAll);
  } else {
    EXPECT_THAT(FindInstruction(hlo_module, HloOpcode::kAllToAll), NotNull());
  }

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  // Sanity check only a few elements in each result, because checking all 2GB
  // would take too long.
  EXPECT_EQ(results[0].Get<uint8_t>({0, 0, 0}), 0);
  EXPECT_EQ(results[0].Get<uint8_t>({1, 0, 0}), 1);

  EXPECT_EQ(results[1].Get<uint8_t>({0, 0, 0}), 0);
  EXPECT_EQ(results[1].Get<uint8_t>({1, 0, 0}), 1);
}

TEST_P(AsyncCollectiveOps, AsyncRaggedAllToAll_2GPUs_BF16) {
  const absl::string_view kModuleStr = R"(
HloModule test
ENTRY entry {
  input = bf16[2] constant({4., 8.})
  output = bf16[2] constant({0., 0.})
  input_offsets = s64[2] constant({0, 1})
  send_sizes = s64[2] constant({1, 1})
  c0 = s64[2] constant({0, 0})
  replica_id = u32[] replica-id()
  replica_id_s64 = s64[] convert(replica_id)
  broadcast_replica_id = s64[2] broadcast(replica_id_s64), dimensions={}
  output_offsets = s64[2] add(broadcast_replica_id, c0)
  recv_sizes = s64[2] constant({1, 1})
  ROOT ragged-all-to-all = bf16[2] ragged-all-to-all(input, output,
    input_offsets, send_sizes, output_offsets, recv_sizes),
    replica_groups={{0,1}}
}
)";

  if (!IsHopperAndHigher()) {
    GTEST_SKIP() << "Test requires Hopper or later.";
  }

  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  const bool enable_async_ragged_all_to_all = enable_async_;
  if (enable_async_ragged_all_to_all) {
    HloInstruction* ra2a_start =
        FindInstruction(hlo_module, HloOpcode::kAsyncStart);
    HloInstruction* ra2a_done =
        FindInstruction(hlo_module, HloOpcode::kAsyncDone);
    ASSERT_THAT(ra2a_start, NotNull());
    ASSERT_THAT(ra2a_done, NotNull());

    HloAsyncInstruction* ra2a_start_async =
        Cast<HloAsyncInstruction>(ra2a_start);
    EXPECT_EQ(ra2a_start_async->async_wrapped_opcode(),
              HloOpcode::kRaggedAllToAll);

    // Check that the element type of ragged-all-to-all was not changed from
    // bf16.
    EXPECT_EQ(
        ra2a_start_async->async_wrapped_instruction()->shape().element_type(),
        BF16);
  } else {
    HloInstruction* ra2a =
        FindInstruction(hlo_module, HloOpcode::kRaggedAllToAll);
    ASSERT_THAT(ra2a, NotNull());
    EXPECT_EQ(ra2a->shape().element_type(), BF16);
  }

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  const bfloat16 four = static_cast<bfloat16>(4.);
  const bfloat16 eight = static_cast<bfloat16>(8.);
  LiteralTestUtil::ExpectR1Equal<bfloat16>({four, four}, results[0]);
  LiteralTestUtil::ExpectR1Equal<bfloat16>({eight, eight}, results[1]);
}

TEST_P(AsyncMemcpyCollectiveOps, AsyncAllToAllMultipleReplicaGroups) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  ENTRY test_computation {
    id = u32[] replica-id()
    id2 = u32[2] broadcast(id), dimensions={}
    a0 = u32[2] constant({10, 20})
    a1 = u32[2] add(id2, a0)
    ROOT a2a = u32[2] all-to-all(u32[2] a1), dimensions={0}, replica_groups={{0,3},{1,2}}
  }
  )";
  const int64_t kNumReplicas = 4;
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({10, 13}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({11, 12}, results[1]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({21, 22}, results[2]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({20, 23}, results[3]);
}

TEST_P(AsyncMemcpyCollectiveOps, AsyncAllToAllDegenerateWithSplitDim) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  ENTRY test_computation {
    id = u32[] replica-id()
    id2 = u32[2] broadcast(id), dimensions={}
    a0 = u32[2] constant({10, 20})
    a1 = u32[2] add(id2, a0)
    ROOT a2a = u32[2] all-to-all(u32[2] a1), dimensions={0}, replica_groups={{0},{1}}
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({10, 20}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({11, 21}, results[1]);
}

TEST_P(AsyncMemcpyCollectiveOps, AsyncAllToAllDegenerateWithoutSplitDim) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  ENTRY test_computation {
    id = u32[] replica-id()
    id2 = u32[2] broadcast(id), dimensions={}
    a0 = u32[2] constant({10, 20})
    a1 = u32[2] add(id2, a0)
    a2a = (u32[2]) all-to-all(u32[2] a1), replica_groups={{0},{1}}
    ROOT gte0 = get-tuple-element(a2a), index=0
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({10, 20}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({11, 21}, results[1]);
}

TEST_P(MemcpyCollectiveOps, AllToAll8Gpus) {
  // Module computes the a2a of (10*replica-id + iota).
  const absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    id = u32[] replica-id()
    ten = u32[] constant(10)
    id_times_ten = u32[] multiply(id, ten)
    broadcast = u32[16] broadcast(id_times_ten), dimensions={}
    iota = u32[16] iota(), iota_dimension=0
    added = u32[16] add(broadcast, iota)
    ROOT all2all = u32[16] all-to-all(added), dimensions={0}
  }
  )";
  const int64_t kNumReplicas = 8;
  const int64_t kNumPartitions = 1;
  if (device_count() < kNumReplicas * kNumPartitions) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas * kNumPartitions
                 << " devices (" << device_count() << " available)";
  }

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));
  const std::vector<Literal>& results = execution_result.results;

  Array<uint32_t> expected({16});
  expected.SetValues(
      {0, 1, 10, 11, 20, 21, 30, 31, 40, 41, 50, 51, 60, 61, 70, 71});
  for (int device_id = 0; device_id < kNumReplicas; ++device_id) {
    LiteralTestUtil::ExpectR1Equal<uint32_t>(
        absl::MakeSpan(expected.data(), expected.num_elements()),
        results[device_id]);
    expected.Each(
        [&](absl::Span<const int64_t> indices, uint32_t* val) { *val += 2; });
  }
}

// Tuple form (no split dimension). Groups of two ranks cannot tell a peer from
// its mirror, so this needs at least three ranks to catch a wrong pairing.
TEST_P(MemcpyCollectiveOps, AllToAllTuple4Gpus) {
  // Replica r sends {10*r + j, 10*r + j} as tuple operand j, so replica r
  // receives {10*j + r, 10*j + r} as tuple element j.
  const absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    id = u32[] replica-id()
    ten = u32[] constant(10)
    id_times_ten = u32[] multiply(id, ten)
    base = u32[2] broadcast(id_times_ten), dimensions={}
    c0 = u32[2] constant({0, 0})
    c1 = u32[2] constant({1, 1})
    c2 = u32[2] constant({2, 2})
    c3 = u32[2] constant({3, 3})
    in0 = u32[2] add(base, c0)
    in1 = u32[2] add(base, c1)
    in2 = u32[2] add(base, c2)
    in3 = u32[2] add(base, c3)
    a2a = (u32[2], u32[2], u32[2], u32[2]) all-to-all(in0, in1, in2, in3),
      replica_groups={{0,1,2,3}}
    gte0 = u32[2] get-tuple-element(a2a), index=0
    gte1 = u32[2] get-tuple-element(a2a), index=1
    gte2 = u32[2] get-tuple-element(a2a), index=2
    gte3 = u32[2] get-tuple-element(a2a), index=3
    ROOT out = u32[8] concatenate(gte0, gte1, gte2, gte3), dimensions={0}
  }
  )";
  const int64_t kNumReplicas = 4;
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  for (uint32_t r = 0; r < kNumReplicas; ++r) {
    LiteralTestUtil::ExpectR1Equal<uint32_t>(
        {r, r, 10 + r, 10 + r, 20 + r, 20 + r, 30 + r, 30 + r}, results[r]);
  }
}

TEST_P(AsyncCollectiveOps, MatmulReplicated) {
  // collective_permute = f32[16,32]{1,0} collective-permute(x_unscaled),
  // source_target_pairs={{0,1}, {1,2}, {2,3}, {3,0}}
  absl::string_view kModuleReplicatedStr = R"(
    HloModule test

    ENTRY test {
      x_f32 = f32[16,32] parameter(0)
      y_f32 = f32[16,32] parameter(1)
      replica_id = u32[] replica-id()
      addend = f32[] convert(replica_id)
      addend_bcast = f32[16,32] broadcast(addend), dimensions={}
      x_add = f32[16,32] add(addend_bcast, x_f32)
      ROOT dot_a = f32[16,16] dot(x_add, y_f32), lhs_contracting_dims={1}, rhs_contracting_dims={1}
   }
  )";

  absl::string_view kModuleSingleStr = R"(
    HloModule test

    ENTRY test {
      x_f32 = f32[16,32] parameter(0)
      y_f32 = f32[16,32] parameter(1)
      replica_id = u32[] parameter(2)
      addend = f32[] convert(replica_id)
      addend_bcast = f32[16,32] broadcast(addend), dimensions={}
      x_add = f32[16,32] add(addend_bcast, x_f32)
      ROOT dot_a = f32[16,16] dot(x_add, y_f32), lhs_contracting_dims={1}, rhs_contracting_dims={1}
   }
  )";
  const int64_t kNumReplicas = 4;
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  bool enable_cublaslt = std::get<0>(GetParam());
  VLOG(0) << "Running with CUBLAS enabled: " << enable_cublaslt;
  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  config.mutable_debug_options().set_xla_gpu_enable_cublaslt(enable_cublaslt);

  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(kModuleReplicatedStr, config));

  auto fake_arguments = xla::MakeFakeArguments(module.get()).value();
  std::vector<Literal*> fake_ptrs(fake_arguments.size());
  for (int i = 0; i < fake_arguments.size(); i++) {
    fake_ptrs[i] = &fake_arguments[i];
  }
  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module), fake_ptrs));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);

  HloModuleConfig ref_config = GetModuleConfigForTest(/*replica_count=*/1);
  ref_config.mutable_debug_options().set_xla_gpu_enable_cublaslt(
      enable_cublaslt);
  ASSERT_OK_AND_ASSIGN(auto ref_module, ParseAndReturnVerifiedModule(
                                            kModuleSingleStr, ref_config));
  ASSERT_OK_AND_ASSIGN(auto ref_exec,
                       CreateExecutable(std::move(ref_module), true));

  ErrorSpec error_spec{5e-3, 5e-3};
  fake_ptrs.push_back(nullptr);
  for (int i = 0; i < kNumReplicas; i++) {
    auto replica_id =
        LiteralUtil::CreateFullWithDescendingLayout<uint32_t>({}, i);
    fake_ptrs.back() = &replica_id;
    ASSERT_OK_AND_ASSIGN(auto res, test_runner().ExecuteWithExecutable(
                                       ref_exec.get(), fake_ptrs));
    EXPECT_TRUE(LiteralTestUtil::Near(res, results[i], error_spec));
  }
}

// Regression test: collective-permute inside a while loop must produce correct
// results on every iteration. With one-sided mode (Put+WaitSignal), the NCCL
// signal counter is cumulative -- WaitSignal(opCnt=N) waits until the total
// signals received reaches N. If opCnt is not tracked cumulatively across loop
// iterations, WaitSignal returns immediately on iteration 2+ and reads stale
// data.
TEST_P(CollectivesModeOps, CollectivePermuteInWhileLoop) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  body {
    param = (u32[], u32[2]) parameter(0)
    i = u32[] get-tuple-element(param), index=0
    data = u32[2] get-tuple-element(param), index=1
    // Add replica-id before the permute so each iteration's contribution
    // from both replicas is visible in the final result, making the test
    // sensitive to data corruption.
    replica = u32[] replica-id()
    replica_bcast = u32[2] broadcast(replica), dimensions={}
    data_plus_rid = u32[2] add(data, replica_bcast)
    permuted = u32[2] collective-permute(data_plus_rid), source_target_pairs={{0,1},{1,0}}
    one = u32[] constant(1)
    i_next = u32[] add(i, one)
    ROOT tuple = (u32[], u32[2]) tuple(i_next, permuted)
  }

  cond {
    param = (u32[], u32[2]) parameter(0)
    i = u32[] get-tuple-element(param), index=0
    limit = u32[] constant(4)
    ROOT lt = pred[] compare(i, limit), direction=LT
  }

  ENTRY test_computation {
    replica = u32[] replica-id()
    ten = u32[] constant(10)
    init_data = u32[] add(replica, ten)
    bcast = u32[2] broadcast(init_data), dimensions={}
    zero = u32[] constant(0)
    init = (u32[], u32[2]) tuple(zero, bcast)
    loop = (u32[], u32[2]) while(init), condition=cond, body=body
    ROOT result = u32[2] get-tuple-element(loop), index=1
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  // Trace through 4 iterations with replica 0 (r=0) and replica 1 (r=1):
  //   Init:  r0=[10,10]  r1=[11,11]
  //   Iter1: +r then swap: r0=10+0=10, r1=11+1=12, swap → r0=12, r1=10
  //   Iter2: +r then swap: r0=12+0=12, r1=10+1=11, swap → r0=11, r1=12
  //   Iter3: +r then swap: r0=11+0=11, r1=12+1=13, swap → r0=13, r1=11
  //   Iter4: +r then swap: r0=13+0=13, r1=11+1=12, swap → r0=12, r1=13
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({12, 12}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({13, 13}, results[1]);
}

// Regression test: combined collective-permute with 2 buffers inside a while
// loop. This exercises the buffer coloring fix where while-loop aliasing
// combined with the async-start tuple output shape causes tuple sub-elements
// to be incorrectly colored as kDefault while their aliased values get
// kCollective.
TEST_P(CollectivesModeOps, CombinedCollectivePermuteInWhileLoop) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  body {
    param = (u32[], u32[2], f32[2]) parameter(0)
    i = u32[] get-tuple-element(param), index=0
    data0 = u32[2] get-tuple-element(param), index=1
    data1 = f32[2] get-tuple-element(param), index=2
    permuted = (u32[2], f32[2]) collective-permute(data0, data1),
      source_target_pairs={{0,1},{1,0}}
    perm0 = u32[2] get-tuple-element(permuted), index=0
    perm1 = f32[2] get-tuple-element(permuted), index=1
    one = u32[] constant(1)
    i_next = u32[] add(i, one)
    ROOT tuple = (u32[], u32[2], f32[2]) tuple(i_next, perm0, perm1)
  }

  cond {
    param = (u32[], u32[2], f32[2]) parameter(0)
    i = u32[] get-tuple-element(param), index=0
    limit = u32[] constant(4)
    ROOT lt = pred[] compare(i, limit), direction=LT
  }

  ENTRY test_computation {
    replica = u32[] replica-id()
    ten = u32[] constant(10)
    init_u = u32[] add(replica, ten)
    bcast_u = u32[2] broadcast(init_u), dimensions={}
    init_f = f32[] convert(init_u)
    bcast_f = f32[2] broadcast(init_f), dimensions={}
    zero = u32[] constant(0)
    init = (u32[], u32[2], f32[2]) tuple(zero, bcast_u, bcast_f)
    loop = (u32[], u32[2], f32[2]) while(init), condition=cond, body=body
    result0 = u32[2] get-tuple-element(loop), index=1
    result1 = f32[2] get-tuple-element(loop), index=2
    ROOT out = (u32[2], f32[2]) tuple(result0, result1)
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices";

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  // 4 iterations of pure swap (even number → back to original):
  //   Init:  r0=[10,10],[10.0,10.0]  r1=[11,11],[11.0,11.0]
  //   After 4 swaps → back to initial state.
  std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  std::vector<Literal> r0 = results[0].DecomposeTuple();
  std::vector<Literal> r1 = results[1].DecomposeTuple();
  LiteralTestUtil::ExpectR1Equal<uint32_t>({10, 10}, r0[0]);
  LiteralTestUtil::ExpectR1Equal<float>({10.0, 10.0}, r0[1]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({11, 11}, r1[0]);
  LiteralTestUtil::ExpectR1Equal<float>({11.0, 11.0}, r1[1]);
}

// Collectives and compute in a while loop under explicit launch ordering.
TEST_F(CollectiveOpsTestE2E, ExplicitLaunchOrderingWhileLoopWithCollectives) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  add {
    x = u32[] parameter(0)
    y = u32[] parameter(1)
    ROOT sum = u32[] add(x, y)
  }

  body {
    param = (u32[], u32[2]) parameter(0)
    i = u32[] get-tuple-element(param), index=0
    data = u32[2] get-tuple-element(param), index=1
    replica = u32[] replica-id()
    replica_bcast = u32[2] broadcast(replica), dimensions={}
    shifted = u32[2] add(data, replica_bcast)
    reduced = u32[2] all-reduce(shifted), replica_groups={{0,1}}, to_apply=add
    weighted = u32[2] multiply(data, replica_bcast)
    weighted_twice = u32[4] concatenate(weighted, weighted), dimensions={0}
    permuted = u32[2] collective-permute(shifted), source_target_pairs={{0,1},{1,0}}
    mixed = u32[2] add(permuted, reduced)
    gathered = u32[4] all-gather(mixed), dimensions={0}, replica_groups={{0,1}}
    gathered_weighted = u32[8] all-gather(weighted_twice), dimensions={0}, replica_groups={{0,1}}
    sliced = u32[2] slice(gathered), slice={[1:3]}
    floor = u32[2] slice(gathered_weighted), slice={[4:6]}
    next = u32[2] maximum(sliced, floor)
    one = u32[] constant(1)
    i_next = u32[] add(i, one)
    ROOT tuple = (u32[], u32[2]) tuple(i_next, next)
  }

  cond {
    param = (u32[], u32[2]) parameter(0)
    i = u32[] get-tuple-element(param), index=0
    limit = u32[] constant(4)
    ROOT lt = pred[] compare(i, limit), direction=LT
  }

  ENTRY test_computation {
    zero = u32[] constant(0)
    init_data = u32[2] broadcast(zero), dimensions={}
    init = (u32[], u32[2]) tuple(zero, init_data)
    loop = (u32[], u32[2]) while(init), condition=cond, body=body
    ROOT result = u32[2] get-tuple-element(loop), index=1
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices";

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  config.mutable_debug_options()
      .set_xla_gpu_experimental_explicit_launch_ordering(true);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));
  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  // Each iteration adds the replica id to data, all-reduces that, permutes it
  // to the other replica, adds both, all-gathers, keeps elements 1 and 2 but at
  // least data times replica id from a larger second all-gather, combined too.
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({50, 70}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({50, 70}, results[1]);
}

// The members of a collectives group each record a launch event.
TEST_F(CollectiveOpsTestE2E, ExplicitLaunchOrderingCollectivesGroup) {
  const absl::string_view kModuleStr = R"(
  HloModule collective_group_repro, replica_count=2
  add {
    lhs = f32[] parameter(0)
    rhs = f32[] parameter(1)
    ROOT sum = f32[] add(lhs, rhs)
  }
  grouped_collectives {
    p0 = f32[16] parameter(0)
    p1 = f32[16] parameter(1)
    ar = f32[16] all-reduce(p0), replica_groups={{0,1}}, to_apply=add
    ag = f32[32] all-gather(p1), dimensions={0}, replica_groups={{0,1}}
    ROOT out = (f32[16], f32[32]) tuple(ar, ag)
  }
  ENTRY main {
    p0 = f32[16] parameter(0)
    p1 = f32[16] parameter(1)
    start = ((f32[16], f32[16]), (f32[16], f32[32])) async-start(p0, p1),
      calls=grouped_collectives, frontend_attributes={_collectives_group=""}
    ROOT done = (f32[16], f32[32]) async-done(start)
  }
  )";
  ASSERT_GE(device_count(), 2);
  HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/2);
  config.mutable_debug_options()
      .set_xla_gpu_experimental_explicit_launch_ordering(true);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));

  Literal ones = LiteralUtil::CreateFull<float>({16}, 1);
  std::vector<std::vector<Literal*>> args(2, {&ones, &ones});
  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module), args));
  ASSERT_EQ(execution_result.results.size(), 2);
  for (Literal& result : execution_result.results) {
    std::vector<Literal> parts = result.DecomposeTuple();
    LiteralTestUtil::ExpectR1Equal<float>(std::vector<float>(16, 2), parts[0]);
    LiteralTestUtil::ExpectR1Equal<float>(std::vector<float>(32, 1), parts[1]);
  }
}

// A collective inside a command buffer cannot record a launch event.
TEST_F(CollectiveOpsTestE2E,
       ExplicitLaunchOrderingRejectsCollectivesInCommandBuffers) {
  using ::testing::HasSubstr;
  const absl::string_view kModuleStr = R"(
  HloModule test

  add {
    x = u32[] parameter(0)
    y = u32[] parameter(1)
    ROOT sum = u32[] add(x, y)
  }

  ENTRY test_computation {
    replica = u32[] replica-id()
    data = u32[2] broadcast(replica), dimensions={}
    reduced = u32[2] all-reduce(data), replica_groups={{0,1}}, to_apply=add
    ROOT doubled = u32[2] add(reduced, reduced)
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices";

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  DebugOptions& debug_options = config.mutable_debug_options();
  debug_options.set_xla_gpu_experimental_explicit_launch_ordering(true);
  debug_options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));
  EXPECT_THAT(ExecuteReplicated(std::move(module)).status(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("command buffer")));
}

// Explicit launch ordering leaves collective kernels outside command buffers
// even though COLLECTIVES_KERNEL is enabled by default.
TEST_F(CollectiveOpsTestE2E,
       ExplicitLaunchOrderingWithDefaultCommandBufferCollectivesKernel) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  add {
    x = u32[] parameter(0)
    y = u32[] parameter(1)
    ROOT sum = u32[] add(x, y)
  }

  ENTRY test_computation {
    replica = u32[] replica-id()
    data = u32[2] broadcast(replica), dimensions={}
    reduced = u32[2] all-reduce(data), replica_groups={{0,1}}, to_apply=add
    ROOT doubled = u32[2] add(reduced, reduced)
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices";

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  DebugOptions& debug_options = config.mutable_debug_options();
  debug_options.set_xla_gpu_experimental_explicit_launch_ordering(true);
  debug_options.add_xla_gpu_experimental_use_collective_kernels(
      DebugOptions::COLLECTIVE_KERNEL_ALL_REDUCE);
  debug_options.set_xla_gpu_graph_min_graph_size(1);

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));
  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({2, 2}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({2, 2}, results[1]);
}

INSTANTIATE_TEST_SUITE_P(AsyncCollectiveOps, AsyncCollectiveOps,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Bool()),
                         GetAsyncTestSuiteName);

INSTANTIATE_TEST_SUITE_P(MemcpyCollectiveOps, MemcpyCollectiveOps,
                         ::testing::Bool(), GetMemcpyTestSuiteName);

INSTANTIATE_TEST_SUITE_P(AsyncMemcpyCollectiveOps, AsyncMemcpyCollectiveOps,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Bool()),
                         GetAsyncMemcpyTestSuiteName);

INSTANTIATE_TEST_SUITE_P(
    CollectivesModeOps, CollectivesModeOps,
    ::testing::Combine(
        ::testing::Bool(),
        ::testing::Values(DebugOptions::COLLECTIVES_PRIVATE_MEMORY,
                          DebugOptions::COLLECTIVES_PEER_MEMORY,
                          DebugOptions::COLLECTIVES_SYMMETRIC_MEMORY)),
    GetCollectivesModeTestSuiteName);

// Tests for HLO level transforms.
TEST_F(CollectiveOpsTestE2E, WhileLoopReduceScatterCodeMotion) {
  const absl::string_view kModuleStr = R"(
  HloModule test

  %add {
    %x = u32[] parameter(0)
    %y = u32[] parameter(1)
    ROOT %add = u32[] add(%x, %y)
  }

  %cond {
    %param = (u32[], u32[2], u32[1]) parameter(0)
    %count = get-tuple-element(%param), index=0
    %limit = u32[] constant(3)
    ROOT %result = pred[] compare(%count, %limit), direction=LT
  }

  %body {
    %param = (u32[], u32[2], u32[1]) parameter(0)

    %count = u32[] get-tuple-element(%param), index=0
    %increment = u32[] constant(1)
    %new_count = u32[] add(%count, %increment)

    // iter0: replica0 = {10, 15}, replica1 = {11, 16}
    // iter1: replica0 = {11, 17}, replica1 = {12, 18}
    // iter2: replica0 = {12, 19}, replica1 = {13, 20}

    %rs_input = u32[2] get-tuple-element(%param), index=1

    // iter0: replica0 = 21, replica1 = 31
    // iter1: replica0 = 23, replica1 = 35
    // iter2: replicq0 = 25, replica1 = 39
    %rs = u32[1] reduce-scatter(%rs_input), replica_groups={{0,1}}, to_apply=%add, dimensions={0}

    // iter0: replica0 = 5, replica1 = 5
    // iter1: replica0 = 26, replica1 = 36
    // iter2: replica0 = 49, replica1 = 70
    %old_accum = u32[1] get-tuple-element(%param), index=2

    // iter0: replica0 = 26, replica1 = 36
    // iter1: replica0 = 49, replica1 = 71
    // iter2: replica0 = 74, replica1 = 110
    %new_accum = u32[1] add(%rs, %old_accum)

    %input_inc = u32[2] constant({1, 2})

    // iter0: replica0 = {11, 17}, replica1 = {12, 18}
    // iter1: replica0 = {12, 19}, replica1 = {13, 20}
    // iter2: replica0 = {13, 21}, replica1 = {14, 22}
    %new_rs_input = u32[2] add(%rs_input, %input_inc)

    ROOT ret = (u32[], u32[2], u32[1]) tuple(%new_count, %new_rs_input, %new_accum)
  }

  ENTRY test_computation {
    // loop that executes 3 times.
    %count = u32[] constant(0)
    %id = u32[] replica-id()
    %id2 = u32[2] broadcast(id), dimensions={}
    %a0 = u32[2] constant({10, 15})
    // replica0: {10, 15}, replica1 : {11, 16}
    %init_rs_input = u32[2] add(id2, a0)
    %init_rs_accum = u32[1] constant({5})
    %while_init = (u32[], u32[2], u32[1]) tuple(%count, %init_rs_input, %init_rs_accum)
    %while_result = (u32[], u32[2], u32[1]) while(%while_init), body=%body, condition=%cond
    ROOT gte = u32[1] get-tuple-element(%while_result), index=2
  }
  )";

  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  config.mutable_debug_options()
      .set_xla_gpu_enable_while_loop_reduce_scatter_code_motion(true);

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));
  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* executable_module = execution_result.optimized_module;

  // Verify that the reduce-scatter get hoisted out of the while loop.
  const HloInstruction* while_loop =
      FindInstruction(executable_module, HloOpcode::kWhile);
  ASSERT_THAT(while_loop, NotNull());
  const HloInstruction* reduce_scatter =
      FindInstruction(executable_module, HloOpcode::kReduceScatter);
  ASSERT_THAT(reduce_scatter, NotNull());

  // Verify that the reduce-scatter has been hoisted out of the while loop and
  // into the entry computation.
  const HloComputation* entry = executable_module->entry_computation();
  EXPECT_EQ(reduce_scatter->parent(), entry);

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({74}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({110}, results[1]);
}

// Verify that all-to-all with split dims is not decomposed to tuples.
TEST_F(CollectiveOpsTestE2E, NoAllToAllDecomposition) {
  const absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    id = u32[] replica-id()
    id2 = u32[2, 2] broadcast(id), dimensions={}
    a0 = u32[2, 2] constant({{10, 15}, {20, 25}})
    a1 = u32[2, 2] add(id2, a0)
    all2all = u32[2, 2] all-to-all(a1), replica_groups={{0,1}}, dimensions={0}
    ROOT out = u32[4] reshape(all2all)
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));
  const HloModule* executable_module = execution_result.optimized_module;

  // Verify that the all-to-all is not decomposed into a tuple all-to-all.
  const HloInstruction* all_to_all =
      FindInstruction(executable_module, HloOpcode::kAllToAll);
  EXPECT_THAT(all_to_all, op::Shape("u32[2, 2]"));

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({10, 15, 11, 16}, results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>({20, 25, 21, 26}, results[1]);
}

// Verify that collectives won't be transformed into async ones.
TEST_F(CollectiveOpsTestE2E, NoAsyncCollectives) {
  const absl::string_view kModuleStr = R"(
  HloModule test
  apply_op {
    x = u32[] parameter(0)
    y = u32[] parameter(1)
    ROOT apply_op = u32[] add(x, y)
  }

  ENTRY test_computation {
    id = u32[] replica-id()
    id2 = u32[2, 2] broadcast(id), dimensions={}
    a0 = u32[2, 2] constant({{10, 15}, {20, 25}})
    a1 = u32[2, 2] add(id2, a0)
    all2all = u32[2, 2] all-to-all(a1), replica_groups={{0,1}}, dimensions={0}
    ROOT ag = u32[2, 2] all-reduce(all2all), replica_groups={{0,1}}, to_apply=apply_op
  }
  )";
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  config.mutable_debug_options().add_xla_disable_hlo_passes(
      "gpu-convert-async-collectives-to-sync");
  config.mutable_debug_options().add_xla_gpu_disable_async_collectives(
      DebugOptions::ALLCOLLECTIVES);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));

  ASSERT_OK_AND_ASSIGN(auto executable,
                       CreateExecutable(std::move(module),
                                        /*run_hlo_passes=*/true));
  ASSERT_OK_AND_ASSIGN(const HloModule* const executable_module,
                       test_runner().HloModuleFromWrapped(executable.get()));

  // Verify that the all-to-all is a sync collective.
  const HloInstruction* all_to_all =
      FindCollectiveStart(executable_module, HloOpcode::kAllToAll);
  EXPECT_FALSE(IsAsync(all_to_all));

  // Verify that the all-reduce is a sync collective.
  const HloInstruction* all_reduce =
      FindCollectiveStart(executable_module, HloOpcode::kAllReduce);

  EXPECT_FALSE(IsAsync(all_reduce));
}

TEST_F(CollectiveOpsTestE2E, HostMemoryOffloadingWithDonation) {
  const absl::string_view kModuleStr = R"(
  HloModule test, entry_computation_layout={(f32[128,128]{1,0})->f32[128,128]{1,0:S(5)}}

  ENTRY test_computation {
    p0 = f32[128,128] parameter(0)
    ROOT copy.4 = f32[128,128]{1,0:S(5)} copy(p0)
  }
  )";

  const int64_t kNumReplicas = 1;

  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  config.mutable_debug_options().set_xla_gpu_enable_host_memory_offloading(
      true);

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnUnverifiedModule(kModuleStr, config));

  ASSERT_OK(module->input_output_alias_config().SetUpAlias(
      /*output_index=*/{},
      /*param_number=*/0,
      /*param_index=*/{},
      /*kind=*/HloInputOutputAliasConfig::AliasKind::kMustAlias));

  auto executable_or = CreateExecutable(std::move(module),
                                        /*run_hlo_passes=*/false);

  EXPECT_FALSE(executable_or.ok())
      << "Expected buffer assignment error but compilation succeeded";

  std::string error_message = executable_or.status().ToString();
  EXPECT_TRUE(absl::StrContains(
      error_message, "Shape and memory space of the result at index {} "))
      << "(f32[128,128]) must be the same as the shape and memory space"
      << "of aliased parameter 0 at index {} (f32[128,128])" << error_message;
}

// E2E tests comparing the results of windowed einsum and non-windowed cases.
class CollectiveOpsTestE2EWindowedNonWindowed : public CollectiveOpsTestE2E {
 public:
  CollectiveOpsTestE2EWindowedNonWindowed()
      : CollectiveOpsTestE2E(/*memory_size=*/4 * kGB,
                             /*collectives_memory_size=*/0) {}

  void CollectiveOpsCompareWindowedNonWindowed(
      absl::string_view hlo_text, bool disable_dot_merger = false,
      bool enable_a2a_rewrite = false) {
    const int64_t kNumReplicas = 1;
    const int64_t kNumPartitions = 4;
    if (device_count() < kNumReplicas * kNumPartitions) {
      GTEST_SKIP() << "Test requires at least " << kNumReplicas * kNumPartitions
                   << " devices (" << device_count() << " available)";
    }

    HloModuleConfig config = GetModuleConfigForTest(
        /*replica_count=*/kNumReplicas, /*num_partitions=*/kNumPartitions);

    DebugOptions debug_options = config.mutable_debug_options();
    debug_options.set_xla_gpu_graph_min_graph_size(200);
    debug_options.set_xla_gpu_enable_triton_gemm(false);
    if (disable_dot_merger) {
      debug_options.add_xla_disable_hlo_passes("dot-merger");
    }

    // Run with reference config.
    ASSERT_OK_AND_ASSIGN(auto ref_module,
                         ParseAndReturnVerifiedModule(hlo_text, config));
    ASSERT_OK_AND_ASSIGN(auto ref_executable,
                         CreateExecutable(std::move(ref_module),
                                          /*run_hlo_passes=*/true));
    ASSERT_OK_AND_ASSIGN(
        const HloModule* ref_optimized_module,
        test_runner().HloModuleFromWrapped(ref_executable.get()));

    auto fake_ref_arguments =
        xla::MakeFakeArguments(ref_optimized_module).value();
    std::vector<Literal*> ref_fake_ptrs(fake_ref_arguments.size());
    for (int i = 0; i < fake_ref_arguments.size(); i++) {
      ref_fake_ptrs[i] = &fake_ref_arguments[i];
    }
    std::vector<std::vector<Literal*>> ref_fake_ptrs_replicated(
        kNumReplicas * kNumPartitions, ref_fake_ptrs);

    ASSERT_OK_AND_ASSIGN(
        std::vector<Literal> ref_results,
        ExecuteReplicated(ref_executable.get(), ref_fake_ptrs_replicated));

    debug_options.set_xla_gpu_threshold_for_windowed_einsum_mib(0);
    debug_options.set_xla_gpu_multi_streamed_windowed_einsum(true);
    debug_options.set_xla_gpu_experimental_enable_alltoall_windowed_einsum(
        enable_a2a_rewrite);
    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnVerifiedModule(hlo_text, config));

    ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                         ExecuteReplicated(std::move(module), ref_fake_ptrs));
    const std::vector<Literal>& results = execution_result.results;
    ASSERT_EQ(results.size(), kNumPartitions);

    ASSERT_EQ(ref_results.size(), kNumPartitions);
    ErrorSpec error_spec{1e-2, 1e-2};
    // Results should be the same between windowed einsum and non-windowed cases
    for (int i = 0; i < kNumPartitions; i++) {
      EXPECT_TRUE(
          LiteralTestUtil::Near(ref_results[i], results[i], error_spec));
    }
  }
};

// Test that collective multi-streaming works correctly.
TEST_F(CollectiveOpsTestE2E, CollectiveMultiStreaming) {
  const absl::string_view kModuleStr = R"(
  HloModule test
  ENTRY test_computation {
    id = u32[] replica-id()
    id_mat = u32[2,2] broadcast(id), dimensions={}
    a2a = u32[2,2] all-to-all(u32[2,2] id_mat), replica_groups={{0,1},{2,3}}, dimensions={0}
    ag_start = (u32[2,2], u32[4,2]) all-gather-start(u32[2,2] id_mat), replica_groups={{0,2},{1,3}}, dimensions={0}
    add.1 = u32[2,2] add(id_mat, id_mat)
    ag_done = u32[4,2] all-gather-done(ag_start)
    a2a_reshape = u32[4] reshape(a2a)
    ag_reshape = u32[8] reshape(ag_done)
    add_reshape.1 = u32[4] reshape(add.1)
    ROOT out = (u32[4], u32[8], u32[4]) tuple(a2a_reshape, ag_reshape, add_reshape.1)
  }
  )";
  const int64_t kNumReplicas = 4;
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  DebugOptions debug_options = GetDebugOptionsForTest();
  debug_options.set_xla_gpu_experimental_parallel_collective_overlap_limit(2);
  debug_options.set_xla_gpu_experimental_enable_collective_multi_streaming(
      true);
  HloModuleConfig config =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas);
  config.set_debug_options(debug_options);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, config));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));
  const HloModule* executable_module = execution_result.optimized_module;
  ASSERT_NE(executable_module, nullptr);
  ASSERT_TRUE(executable_module->has_schedule());
  ASSERT_EQ(execution_result.results.size(), kNumReplicas);

  // Check replica 0 outputs
  std::vector<Literal> result_0_elems =
      execution_result.results[0].DecomposeTuple();
  ASSERT_EQ(result_0_elems.size(), 3);
  // Flatten of [[0,0], [1,1]] = [0,0,1,1]
  LiteralTestUtil::ExpectR1Equal<uint32_t>({0, 0, 1, 1}, result_0_elems[0]);
  // Flatten of [[0,0], [0,0], [2,2], [2,2]] = [0,0,0,0,2,2,2,2]
  LiteralTestUtil::ExpectR1Equal<uint32_t>({0, 0, 0, 0, 2, 2, 2, 2},
                                           result_0_elems[1]);
  // Flatten of [[0,0], [0,0]] = [0,0,0,0]
  LiteralTestUtil::ExpectR1Equal<uint32_t>({0, 0, 0, 0}, result_0_elems[2]);
}

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed,
       WindowedEinsumE2EAllgatherMultiConsumer) {
  absl::string_view kModuleReplicatedStr = R"(
HloModule pjit__unnamed_wrapped_function_, entry_computation_layout={(bf16[2,16,48]{2,1,0}, bf16[48,192]{1,0}, bf16[48,192]{1,0}, bf16[192,48]{1,0})->bf16[2,16,48]{2,1,0}}, allow_spmd_sharding_propagation_to_parameters={false,false,false,false}, num_partitions=4

ENTRY main.12 {
  Arg_0.1 = bf16[2,16,48]{2,1,0} parameter(0), sharding={devices=[1,4,1]<=[4]}
  Arg_1.2 = bf16[48,192]{1,0} parameter(1), sharding={devices=[1,4]<=[4]}
  dot.5 = bf16[2,16,192]{2,1,0} dot(Arg_0.1, Arg_1.2), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  custom-call.7 = bf16[2,16,192]{2,1,0} custom-call(dot.5), custom_call_target="Sharding", sharding={devices=[1,1,4]<=[4]}
  Arg_2.3 = bf16[48,192]{1,0} parameter(2), sharding={devices=[1,4]<=[4]}
  dot.6 = bf16[2,16,192]{2,1,0} dot(Arg_0.1, Arg_2.3), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  add.8 = bf16[2,16,192]{2,1,0} add(custom-call.7, dot.6)
  Arg_3.4 = bf16[192,48]{1,0} parameter(3), sharding={devices=[4,1]<=[4]}
  dot.9 = bf16[2,16,48]{2,1,0} dot(add.8, Arg_3.4), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  tuple.10 = (bf16[2,16,48]{2,1,0}) tuple(dot.9)
  ROOT get-tuple-element.11 = bf16[2,16,48]{2,1,0} get-tuple-element(tuple.10), index=0, sharding={devices=[1,4,1]<=[4]}
} // main.12
)";

  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr);
}

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed, WindowedEinsumE2EAllGatherF8) {
  if (IsNanooFp8Only()) {
    GTEST_SKIP() << "Test requires OCP FP8 (f8e4m3fn) support.";
  }
  absl::string_view kModuleReplicatedStr = R"(
HloModule pjit__unnamed_wrapped_function_, entry_computation_layout={(f8e4m3fn[2,16,48]{2,1,0}, f8e4m3fn[48,192]{1,0}, bf16[], bf16[])->bf16[2,16,192]{2,1,0}}, allow_spmd_sharding_propagation_to_parameters={false,false,false,false}, num_partitions=4

ENTRY main {
  lhs = f8e4m3fn[2,16,48]{2,1,0} parameter(0), sharding={devices=[1,4,1]<=[4]}
  rhs = f8e4m3fn[48,192]{1,0} parameter(1), sharding={devices=[1,4]<=[4]}
  scale_lhs = bf16[] parameter(2)
  scale_rhs = bf16[] parameter(3)
  scale_lhs_bcast = bf16[2,16,48]{2,1,0} broadcast(scale_lhs), dimensions={}
  scale_rhs_bcast = bf16[48,192]{1,0} broadcast(scale_rhs), dimensions={}
  lhs_bf16 = bf16[2,16,48]{2,1,0} convert(lhs)
  rhs_bf16 = bf16[48,192]{1,0} convert(rhs)
  lhs_scaled = bf16[2,16,48]{2,1,0} multiply(scale_lhs_bcast, lhs_bf16)
  rhs_scaled = bf16[48,192]{1,0} multiply(scale_rhs_bcast, rhs_bf16)
  dot = bf16[2,16,192]{2,1,0} dot(lhs_scaled, rhs_scaled), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  ROOT custom-call = bf16[2,16,192]{2,1,0} custom-call(dot), custom_call_target="Sharding", sharding={devices=[1,1,4]<=[4]}
} // main
)";

  // Disable the dot merger pass which can prevent the creation of FP8 GEMM
  // Custom Calls.
  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr,
                                          /*disable_dot_merger=*/true);

  // Verify the creation of FP8 GEMM Custom Calls on Hopper and newer
  // architectures.
  DebugOptions opts = GetDebugOptionsForTest();
  opts.set_xla_gpu_threshold_for_windowed_einsum_mib(0);
  opts.set_xla_gpu_multi_streamed_windowed_einsum(true);
  opts.set_xla_gpu_graph_min_graph_size(200);
  opts.set_xla_gpu_enable_triton_gemm(false);
  opts.add_xla_disable_hlo_passes("dot-merger");
  CollectiveOpsVerifyF8Matmul(kModuleReplicatedStr, opts);
}

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed,
       WindowedEinsumE2EAllGatherReshapeF8) {
  if (IsNanooFp8Only()) {
    GTEST_SKIP() << "Test requires OCP FP8 (f8e4m3fn) support.";
  }
  absl::string_view kModuleReplicatedStr = R"(
HloModule windowed_einsum_e2e_all_gather_multi_consumer_f8, entry_computation_layout={(f8e4m3fn[2,16,48]{2,1,0}, f8e4m3fn[2,24,192]{2,1,0}, bf16[], bf16[])->bf16[2,16,192]{2,1,0}}, allow_spmd_sharding_propagation_to_parameters={false,false,false,false}, num_partitions=4

ENTRY main {
  lhs = f8e4m3fn[2,16,48]{2,1,0} parameter(0), sharding={devices=[1,4,1]<=[4]}
  rhs = f8e4m3fn[2,24,192]{2,1,0} parameter(1), sharding={devices=[1,1,4]<=[4]}
  scale_lhs = bf16[] parameter(2)
  scale_rhs = bf16[] parameter(3)
  scale_lhs_bcast = bf16[2,16,48]{2,1,0} broadcast(scale_rhs), dimensions={}
  scale_rhs_bcast = bf16[2,24,192]{2,1,0} broadcast(scale_lhs), dimensions={}
  lhs_bf16 = bf16[2,16,48]{2,1,0} convert(lhs)
  rhs_bf16 = bf16[2,24,192]{2,1,0} convert(rhs)
  lhs_scaled = bf16[2,16,48]{2,1,0} multiply(scale_lhs_bcast, lhs_bf16)
  rhs_scaled = bf16[2,24,192]{2,1,0} multiply(scale_rhs_bcast, rhs_bf16)
  rhs_reshaped = bf16[48,192]{1,0} reshape(rhs_scaled)
  dot = bf16[2,16,192]{2,1,0} dot(lhs_scaled, rhs_reshaped), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  ROOT custom-call = bf16[2,16,192]{2,1,0} custom-call(dot), custom_call_target="Sharding", sharding={devices=[1,1,4]<=[4]}
} // main
)";

  // Disable the dot merger pass which can prevent the creation of FP8 GEMM
  // Custom Calls.
  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr,
                                          /*disable_dot_merger=*/true);

  // Verify the creation of FP8 GEMM Custom Calls on Hopper and newer
  // architectures.
  DebugOptions opts = GetDebugOptionsForTest();
  opts.set_xla_gpu_threshold_for_windowed_einsum_mib(0);
  opts.set_xla_gpu_multi_streamed_windowed_einsum(true);
  opts.set_xla_gpu_graph_min_graph_size(200);
  opts.set_xla_gpu_enable_triton_gemm(false);
  opts.add_xla_disable_hlo_passes("dot-merger");
  CollectiveOpsVerifyF8Matmul(kModuleReplicatedStr, opts);
}

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed,
       WindowedEinsumE2EAllGatherMultiConsumerF8) {
  if (IsNanooFp8Only()) {
    GTEST_SKIP() << "Test requires OCP FP8 (f8e4m3fn) support.";
  }
  absl::string_view kModuleReplicatedStr = R"(
HloModule windowed_einsum_e2e_all_gather_multi_consumer_f8, entry_computation_layout={(f8e4m3fn[2,16,48]{2,1,0}, f8e4m3fn[48,192]{1,0}, f8e4m3fn[48,192]{1,0}, bf16[], bf16[], bf16[])->bf16[2,16,192]{2,1,0}}, allow_spmd_sharding_propagation_to_parameters={false,false,false,false}, num_partitions=4

ENTRY main {
  lhs = f8e4m3fn[2,16,48]{2,1,0} parameter(0), sharding={devices=[1,4,1]<=[4]}
  rhs0 = f8e4m3fn[48,192]{1,0} parameter(1), sharding={devices=[1,4]<=[4]}
  scale_lhs = bf16[] parameter(3)
  scale_rhs0 = bf16[] parameter(4)
  scale_lhs_bcast = bf16[2,16,48]{2,1,0} broadcast(scale_lhs), dimensions={}
  scale_rhs0_bcast = bf16[48,192]{1,0} broadcast(scale_rhs0), dimensions={}
  lhs_bf16 = bf16[2,16,48]{2,1,0} convert(lhs)
  rhs0_bf16 = bf16[48,192]{1,0} convert(rhs0)
  lhs_scaled = bf16[2,16,48]{2,1,0} multiply(scale_lhs_bcast, lhs_bf16)
  rhs0_scaled = bf16[48,192]{1,0} multiply(scale_rhs0_bcast, rhs0_bf16)
  dot0 = bf16[2,16,192]{2,1,0} dot(lhs_scaled, rhs0_scaled), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  rhs1 = f8e4m3fn[48,192]{1,0} parameter(2), sharding={devices=[1,4]<=[4]}
  scale_rhs1 = bf16[] parameter(5)
  scale_rhs1_bcast = bf16[48,192]{1,0} broadcast(scale_rhs1), dimensions={}
  rhs1_bf16 = bf16[48,192]{1,0} convert(rhs1)
  rhs1_scaled = bf16[48,192]{1,0} multiply(scale_rhs1_bcast, rhs1_bf16)
  dot1 = bf16[2,16,192]{2,1,0} dot(lhs_scaled, rhs1_scaled), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  ROOT add = bf16[2,16,192]{2,1,0} add(dot0, dot1)
} // main
)";

  // Disable the dot merger pass which can prevent the creation of FP8 GEMM
  // Custom Calls.
  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr,
                                          /*disable_dot_merger=*/true);

  // Verify the creation of FP8 GEMM Custom Calls on Hopper and newer
  // architectures.
  DebugOptions opts = GetDebugOptionsForTest();
  opts.set_xla_gpu_threshold_for_windowed_einsum_mib(0);
  opts.set_xla_gpu_multi_streamed_windowed_einsum(true);
  opts.set_xla_gpu_graph_min_graph_size(200);
  opts.set_xla_gpu_enable_triton_gemm(false);
  opts.add_xla_disable_hlo_passes("dot-merger");
  CollectiveOpsVerifyF8Matmul(kModuleReplicatedStr, opts);
}

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed,
       WindowedEinsumE2EReduceScatterF8) {
  if (IsNanooFp8Only()) {
    GTEST_SKIP() << "Test requires OCP FP8 (f8e4m3fn) support.";
  }
  absl::string_view kModuleReplicatedStr = R"(
HloModule pjit__unnamed_wrapped_function_, entry_computation_layout={(f8e4m3fn[2,16,192]{2,1,0}, f8e4m3fn[192,48]{1,0}, bf16[], bf16[])->bf16[2,16,48]{2,1,0}}, allow_spmd_sharding_propagation_to_parameters={false,false,false,false}, num_partitions=4

ENTRY main {
  lhs = f8e4m3fn[2,16,192]{2,1,0} parameter(0), sharding={devices=[1,1,4]<=[4]}
  rhs = f8e4m3fn[192,48]{1,0} parameter(1), sharding={devices=[4,1]<=[4]}
  scale_lhs = bf16[] parameter(2)
  scale_rhs = bf16[] parameter(3)
  scale_lhs_bcast = bf16[2,16,192]{2,1,0} broadcast(scale_lhs), dimensions={}
  scale_rhs_bcast = bf16[192,48]{1,0} broadcast(scale_rhs), dimensions={}
  lhs_bf16 = bf16[2,16,192]{2,1,0} convert(lhs)
  rhs_bf16 = bf16[192,48]{1,0} convert(rhs)
  lhs_scaled = bf16[2,16,192]{2,1,0} multiply(scale_lhs_bcast, lhs_bf16)
  rhs_scaled = bf16[192,48]{1,0} multiply(scale_rhs_bcast, rhs_bf16)
  dot = bf16[2,16,48]{2,1,0} dot(lhs_scaled, rhs_scaled), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  ROOT custom-call = bf16[2,16,48]{2,1,0} custom-call(dot), custom_call_target="Sharding", sharding={devices=[1,4,1]<=[4]}
} // main
)";

  // Disable the dot merger pass which can prevent the creation of FP8 GEMM
  // Custom Calls.
  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr,
                                          /*disable_dot_merger=*/true);

  // Verify the creation of FP8 GEMM Custom Calls on Hopper and newer
  // architectures.
  DebugOptions opts = GetDebugOptionsForTest();
  opts.set_xla_gpu_threshold_for_windowed_einsum_mib(0);
  opts.set_xla_gpu_multi_streamed_windowed_einsum(true);
  opts.set_xla_gpu_graph_min_graph_size(200);
  opts.set_xla_gpu_enable_triton_gemm(false);
  opts.add_xla_disable_hlo_passes("dot-merger");
  CollectiveOpsVerifyF8Matmul(kModuleReplicatedStr, opts);
}

// FNUZ FP8 (f8e4m3fnuz/f8e5m2fnuz) variants of the windowed einsum tests
// for platforms that only support FNUZ/NANOO FP8, not OCP FP8.
// Ref:
// https://rocm.docs.amd.com/projects/HIP/en/latest/reference/low_fp_types.html#id4

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed,
       WindowedEinsumE2EAllGatherFnuzF8) {
  if (!IsNanooFp8Only()) {
    GTEST_SKIP() << "Test requires NANOO FP8 (f8e4m3fnuz) support.";
  }
  absl::string_view kModuleReplicatedStr = R"(
HloModule pjit__unnamed_wrapped_function_, entry_computation_layout={(f8e4m3fnuz[2,16,48]{2,1,0}, f8e4m3fnuz[48,192]{1,0}, bf16[], bf16[])->bf16[2,16,192]{2,1,0}}, allow_spmd_sharding_propagation_to_parameters={false,false,false,false}, num_partitions=4

ENTRY main {
  lhs = f8e4m3fnuz[2,16,48]{2,1,0} parameter(0), sharding={devices=[1,4,1]<=[4]}
  rhs = f8e4m3fnuz[48,192]{1,0} parameter(1), sharding={devices=[1,4]<=[4]}
  scale_lhs = bf16[] parameter(2)
  scale_rhs = bf16[] parameter(3)
  scale_lhs_bcast = bf16[2,16,48]{2,1,0} broadcast(scale_lhs), dimensions={}
  scale_rhs_bcast = bf16[48,192]{1,0} broadcast(scale_rhs), dimensions={}
  lhs_bf16 = bf16[2,16,48]{2,1,0} convert(lhs)
  rhs_bf16 = bf16[48,192]{1,0} convert(rhs)
  lhs_scaled = bf16[2,16,48]{2,1,0} multiply(scale_lhs_bcast, lhs_bf16)
  rhs_scaled = bf16[48,192]{1,0} multiply(scale_rhs_bcast, rhs_bf16)
  dot = bf16[2,16,192]{2,1,0} dot(lhs_scaled, rhs_scaled), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  ROOT custom-call = bf16[2,16,192]{2,1,0} custom-call(dot), custom_call_target="Sharding", sharding={devices=[1,1,4]<=[4]}
} // main
)";

  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr,
                                          /*disable_dot_merger=*/true);

  DebugOptions opts = GetDebugOptionsForTest();
  opts.set_xla_gpu_threshold_for_windowed_einsum_mib(0);
  opts.set_xla_gpu_multi_streamed_windowed_einsum(true);
  opts.set_xla_gpu_graph_min_graph_size(200);
  opts.set_xla_gpu_enable_triton_gemm(false);
  opts.add_xla_disable_hlo_passes("dot-merger");
  CollectiveOpsVerifyF8Matmul(kModuleReplicatedStr, opts);
}

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed,
       WindowedEinsumE2EAllGatherReshapeFnuzF8) {
  if (!IsNanooFp8Only()) {
    GTEST_SKIP() << "Test requires NANOO FP8 (f8e4m3fnuz) support.";
  }
  absl::string_view kModuleReplicatedStr = R"(
HloModule windowed_einsum_e2e_all_gather_reshape_fnuz_f8, entry_computation_layout={(f8e4m3fnuz[2,16,48]{2,1,0}, f8e4m3fnuz[2,24,192]{2,1,0}, bf16[], bf16[])->bf16[2,16,192]{2,1,0}}, allow_spmd_sharding_propagation_to_parameters={false,false,false,false}, num_partitions=4

ENTRY main {
  lhs = f8e4m3fnuz[2,16,48]{2,1,0} parameter(0), sharding={devices=[1,4,1]<=[4]}
  rhs = f8e4m3fnuz[2,24,192]{2,1,0} parameter(1), sharding={devices=[1,1,4]<=[4]}
  scale_lhs = bf16[] parameter(2)
  scale_rhs = bf16[] parameter(3)
  scale_lhs_bcast = bf16[2,16,48]{2,1,0} broadcast(scale_rhs), dimensions={}
  scale_rhs_bcast = bf16[2,24,192]{2,1,0} broadcast(scale_lhs), dimensions={}
  lhs_bf16 = bf16[2,16,48]{2,1,0} convert(lhs)
  rhs_bf16 = bf16[2,24,192]{2,1,0} convert(rhs)
  lhs_scaled = bf16[2,16,48]{2,1,0} multiply(scale_lhs_bcast, lhs_bf16)
  rhs_scaled = bf16[2,24,192]{2,1,0} multiply(scale_rhs_bcast, rhs_bf16)
  rhs_reshaped = bf16[48,192]{1,0} reshape(rhs_scaled)
  dot = bf16[2,16,192]{2,1,0} dot(lhs_scaled, rhs_reshaped), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  ROOT custom-call = bf16[2,16,192]{2,1,0} custom-call(dot), custom_call_target="Sharding", sharding={devices=[1,1,4]<=[4]}
} // main
)";

  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr,
                                          /*disable_dot_merger=*/true);

  DebugOptions opts = GetDebugOptionsForTest();
  opts.set_xla_gpu_threshold_for_windowed_einsum_mib(0);
  opts.set_xla_gpu_multi_streamed_windowed_einsum(true);
  opts.set_xla_gpu_graph_min_graph_size(200);
  opts.set_xla_gpu_enable_triton_gemm(false);
  opts.add_xla_disable_hlo_passes("dot-merger");
  CollectiveOpsVerifyF8Matmul(kModuleReplicatedStr, opts);
}

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed,
       WindowedEinsumE2EAllGatherMultiConsumerFnuzF8) {
  if (!IsNanooFp8Only()) {
    GTEST_SKIP() << "Test requires NANOO FP8 (f8e4m3fnuz) support.";
  }
  absl::string_view kModuleReplicatedStr = R"(
HloModule windowed_einsum_e2e_all_gather_multi_consumer_fnuz_f8, entry_computation_layout={(f8e4m3fnuz[2,16,48]{2,1,0}, f8e4m3fnuz[48,192]{1,0}, f8e4m3fnuz[48,192]{1,0}, bf16[], bf16[], bf16[])->bf16[2,16,192]{2,1,0}}, allow_spmd_sharding_propagation_to_parameters={false,false,false,false}, num_partitions=4

ENTRY main {
  lhs = f8e4m3fnuz[2,16,48]{2,1,0} parameter(0), sharding={devices=[1,4,1]<=[4]}
  rhs0 = f8e4m3fnuz[48,192]{1,0} parameter(1), sharding={devices=[1,4]<=[4]}
  scale_lhs = bf16[] parameter(3)
  scale_rhs0 = bf16[] parameter(4)
  scale_lhs_bcast = bf16[2,16,48]{2,1,0} broadcast(scale_lhs), dimensions={}
  scale_rhs0_bcast = bf16[48,192]{1,0} broadcast(scale_rhs0), dimensions={}
  lhs_bf16 = bf16[2,16,48]{2,1,0} convert(lhs)
  rhs0_bf16 = bf16[48,192]{1,0} convert(rhs0)
  lhs_scaled = bf16[2,16,48]{2,1,0} multiply(scale_lhs_bcast, lhs_bf16)
  rhs0_scaled = bf16[48,192]{1,0} multiply(scale_rhs0_bcast, rhs0_bf16)
  dot0 = bf16[2,16,192]{2,1,0} dot(lhs_scaled, rhs0_scaled), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  rhs1 = f8e4m3fnuz[48,192]{1,0} parameter(2), sharding={devices=[1,4]<=[4]}
  scale_rhs1 = bf16[] parameter(5)
  scale_rhs1_bcast = bf16[48,192]{1,0} broadcast(scale_rhs1), dimensions={}
  rhs1_bf16 = bf16[48,192]{1,0} convert(rhs1)
  rhs1_scaled = bf16[48,192]{1,0} multiply(scale_rhs1_bcast, rhs1_bf16)
  dot1 = bf16[2,16,192]{2,1,0} dot(lhs_scaled, rhs1_scaled), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  ROOT add = bf16[2,16,192]{2,1,0} add(dot0, dot1)
} // main
)";

  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr,
                                          /*disable_dot_merger=*/true);

  DebugOptions opts = GetDebugOptionsForTest();
  opts.set_xla_gpu_threshold_for_windowed_einsum_mib(0);
  opts.set_xla_gpu_multi_streamed_windowed_einsum(true);
  opts.set_xla_gpu_graph_min_graph_size(200);
  opts.set_xla_gpu_enable_triton_gemm(false);
  opts.add_xla_disable_hlo_passes("dot-merger");
  CollectiveOpsVerifyF8Matmul(kModuleReplicatedStr, opts);
}

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed,
       WindowedEinsumE2EReduceScatterFnuzF8) {
  if (!IsNanooFp8Only()) {
    GTEST_SKIP() << "Test requires NANOO FP8 (f8e4m3fnuz) support.";
  }
  absl::string_view kModuleReplicatedStr = R"(
HloModule pjit__unnamed_wrapped_function_, entry_computation_layout={(f8e4m3fnuz[2,16,192]{2,1,0}, f8e4m3fnuz[192,48]{1,0}, bf16[], bf16[])->bf16[2,16,48]{2,1,0}}, allow_spmd_sharding_propagation_to_parameters={false,false,false,false}, num_partitions=4

ENTRY main {
  lhs = f8e4m3fnuz[2,16,192]{2,1,0} parameter(0), sharding={devices=[1,1,4]<=[4]}
  rhs = f8e4m3fnuz[192,48]{1,0} parameter(1), sharding={devices=[4,1]<=[4]}
  scale_lhs = bf16[] parameter(2)
  scale_rhs = bf16[] parameter(3)
  scale_lhs_bcast = bf16[2,16,192]{2,1,0} broadcast(scale_lhs), dimensions={}
  scale_rhs_bcast = bf16[192,48]{1,0} broadcast(scale_rhs), dimensions={}
  lhs_bf16 = bf16[2,16,192]{2,1,0} convert(lhs)
  rhs_bf16 = bf16[192,48]{1,0} convert(rhs)
  lhs_scaled = bf16[2,16,192]{2,1,0} multiply(scale_lhs_bcast, lhs_bf16)
  rhs_scaled = bf16[192,48]{1,0} multiply(scale_rhs_bcast, rhs_bf16)
  dot = bf16[2,16,48]{2,1,0} dot(lhs_scaled, rhs_scaled), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  ROOT custom-call = bf16[2,16,48]{2,1,0} custom-call(dot), custom_call_target="Sharding", sharding={devices=[1,4,1]<=[4]}
} // main
)";

  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr,
                                          /*disable_dot_merger=*/true);

  DebugOptions opts = GetDebugOptionsForTest();
  opts.set_xla_gpu_threshold_for_windowed_einsum_mib(0);
  opts.set_xla_gpu_multi_streamed_windowed_einsum(true);
  opts.set_xla_gpu_graph_min_graph_size(200);
  opts.set_xla_gpu_enable_triton_gemm(false);
  opts.add_xla_disable_hlo_passes("dot-merger");
  CollectiveOpsVerifyF8Matmul(kModuleReplicatedStr, opts);
}

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed,
       WindowedEinsumE2EAllToAllDecompose) {
  absl::string_view kModuleReplicatedStr = R"(
HloModule pjit__unnamed_wrapped_function_, entry_computation_layout={(bf16[1,128,64]{2,1,0}, bf16[1,4,64,128]{3,2,1,0})->bf16[1,4,64,64]{3,2,1,0}}, num_partitions=4

ENTRY main.9_spmd {
  param0 = bf16[1,128,64]{2,1,0} parameter(0)
  param1 = bf16[1,4,64,128]{3,2,1,0} parameter(1)
  all-to-all = bf16[1,4,64,128]{3,2,1,0} all-to-all(param1), channel_id=4, replica_groups={{0,1,2,3}}, dimensions={1}
  ROOT dot.12 = bf16[1,4,64,64]{3,2,1,0} dot(all-to-all, param0), lhs_batch_dims={0}, lhs_contracting_dims={3}, rhs_batch_dims={0}, rhs_contracting_dims={1}
}
)";

  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr);
}

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed,
       WindowedEinsumE2EAllToAllTransposeDecompose) {
  absl::string_view kModuleReplicatedStr = R"(
HloModule pjit__unnamed_wrapped_function_, entry_computation_layout={(bf16[1,64,128]{2,1,0}, bf16[1,1,64,4,1,32]{5,4,3,2,1,0})->bf16[1,4,32,128]{3,2,1,0}}, num_partitions=4
ENTRY main.9_spmd {
  param.9 = bf16[1,64,128]{2,1,0} parameter(0)
  param.10 = bf16[1,1,64,4,1,32]{5,4,3,2,1,0} parameter(1)
  all-to-all = bf16[1,1,64,4,1,32]{5,4,3,2,1,0} all-to-all(param.10), channel_id=4, replica_groups={{0,1,2,3}}, dimensions={3}
  transpose.15 = bf16[1,4,1,64,1,32]{5,4,1,3,2,0} transpose(all-to-all), dimensions={0,3,1,2,4,5}
  reshape.2170 = bf16[1,4,64,1,32]{4,3,2,1,0} reshape(transpose.15)
  reshape.2173 = bf16[4,64,1,32]{3,2,1,0} reshape(reshape.2170)
  transpose.16 = bf16[1,4,32,64]{2,0,3,1} transpose(reshape.2173), dimensions={2,0,3,1}
  copy.53 = bf16[1,4,32,64]{3,2,1,0} copy(transpose.16)
  ROOT dot.12 = bf16[1,4,32,128]{3,2,1,0} dot(copy.53, param.9), lhs_batch_dims={0}, lhs_contracting_dims={3}, rhs_batch_dims={0}, rhs_contracting_dims={1}
}
)";

  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr,
                                          /*disable_dot_merger=*/false,
                                          /*enable_a2a_rewrite=*/true);
}

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed,
       WindowedEinsumE2EGemmAllToAllDecompose) {
  absl::string_view kModuleReplicatedStr = R"(
HloModule pjit__unnamed_wrapped_function_, entry_computation_layout={(bf16[1,64,128]{2,1,0}, bf16[1,4,32,128]{3,2,1,0})->bf16[1,4,32,64]{3,2,1,0}}, num_partitions=4

ENTRY main.9_spmd {
  param.9 = bf16[1,64,128]{2,1,0} parameter(0)
  param.10 = bf16[1,4,32,128]{3,2,1,0} parameter(1)
  dot.12 = bf16[1,4,32,64]{3,2,1,0} dot(param.10, param.9), lhs_batch_dims={0}, lhs_contracting_dims={3}, rhs_batch_dims={0}, rhs_contracting_dims={2}
  ROOT all-to-all = bf16[1,4,32,64]{3,2,1,0} all-to-all(dot.12), channel_id=4, replica_groups={{0,1,2,3}}, dimensions={1}
}
)";

  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr,
                                          /*disable_dot_merger=*/false,
                                          /*enable_a2a_rewrite=*/true);
}

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed,
       WindowedEinsumE2EGemmAllToAllTransposeDecompose) {
  absl::string_view kModuleReplicatedStr = R"(
HloModule pjit__unnamed_wrapped_function_, entry_computation_layout={(bf16[1,4,32,128]{3,2,1,0}, bf16[1,128,64]{2,1,0})->bf16[1,4,1,1,32,64]{5,4,3,2,1,0}}, num_partitions=4

ENTRY main.9_spmd {
  param.9 = bf16[1,4,32,128]{3,2,1,0} parameter(0)
  param.10 = bf16[1,128,64]{2,1,0} parameter(1)
  dot.13 = bf16[1,4,32,64]{3,2,1,0} dot(param.9, param.10), lhs_batch_dims={0}, lhs_contracting_dims={3}, rhs_batch_dims={0}, rhs_contracting_dims={1}
  copy.55 = bf16[1,4,32,64]{3,2,1,0} copy(dot.13)
  transpose.17 = bf16[4,1,32,64]{3,2,0,1} transpose(copy.55), dimensions={1,0,2,3}
  copy.56 = bf16[4,1,32,64]{3,2,1,0} copy(transpose.17)
  reshape.2216 = bf16[1,4,1,32,64]{4,3,2,1,0} reshape(copy.56)
  reshape.2219 = bf16[1,4,1,1,32,64]{5,4,3,2,1,0} reshape(reshape.2216)
  ROOT all-to-all.1 = bf16[1,4,1,1,32,64]{5,4,3,2,1,0} all-to-all(reshape.2219), channel_id=7, replica_groups={{0,1,2,3}}, dimensions={1}
}
)";

  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr,
                                          /*disable_dot_merger=*/false,
                                          /*enable_a2a_rewrite=*/true);
}

TEST_F(CollectiveOpsTestE2EWindowedNonWindowed, WindowedEinsumE2EPartial) {
  absl::string_view kModuleReplicatedStr = R"(
HloModule pjit__unnamed_wrapped_function_, entry_computation_layout={(f32[8,2048,3264]{2,1,0}, f32[3264,2176]{1,0})->f32[8,2048,2176]{2,1,0}}, num_partitions=4

ENTRY entry {
  p0 = f32[8,2048,3264]{2,1,0} parameter(0), sharding={devices=[2,2,1]<=[4]}
  p1 = f32[3264,2176]{1,0} parameter(1), sharding={devices=[1,2,2]<=[2,2]T(1,0) last_tile_dim_replicate}
  dot = f32[8,2048,2176]{2,1,0} dot(f32[8,2048,3264]{2,1,0} p0, f32[3264,2176]{1,0} p1), lhs_contracting_dims={2}, rhs_contracting_dims={0}
  ROOT custom-call = f32[8,2048,2176]{2,1,0} custom-call(dot), custom_call_target="Sharding", sharding={devices=[2,1,2]<=[4]}
})";

  CollectiveOpsCompareWindowedNonWindowed(kModuleReplicatedStr,
                                          /*disable_dot_merger=*/false,
                                          /*enable_a2a_rewrite=*/true);
}

TEST_F(CollectiveOpsTestE2E, CollectivePipelinerF8) {
  if (!HasFp8Support()) {
    GTEST_SKIP() << "Test requires FP8 support.";
  }
  if (IsNanooFp8Only()) {
    GTEST_SKIP() << "Test requires OCP FP8 (f8e4m3fn) support.";
  }

  absl::string_view kModuleReplicatedStr = R"(
HloModule module, entry_computation_layout={(bf16[128,128], bf16[32,128], bf16[], bf16[])->bf16[512,128]}, allow_spmd_sharding_propagation_to_parameters={false,false,false,false}, num_partitions=4
while_cond {
  input = (s32[], bf16[128,128], bf16[32,128], bf16[], bf16[], bf16[512,128]) parameter(0)
  loop_counter = s32[] get-tuple-element(input), index=0
  c4 = s32[] constant(4)
  ROOT compare = pred[] compare(loop_counter, c4), direction=LT
}
while_body {
  input = (s32[], bf16[128,128], bf16[32,128], bf16[], bf16[], bf16[512,128]) parameter(0)
  loop_counter = s32[] get-tuple-element(input), index=0
  lhs = bf16[128,128] get-tuple-element(input), index=1
  rhs = bf16[32,128] get-tuple-element(input), index=2
  partial_dot_output = bf16[512,128] get-tuple-element(input), index=5
  lhs_f8 = f8e4m3fn[128,128] convert(lhs)
  rhs_f8 = f8e4m3fn[32,128] convert(rhs)
  lhs_bf16 = bf16[128,128] convert(lhs_f8)
  rhs_bf16 = bf16[32,128] convert(rhs_f8)
  scale_lhs = bf16[] get-tuple-element(input), index=3
  scale_rhs = bf16[] get-tuple-element(input), index=4
  scale_lhs_bcast = bf16[128,128] broadcast(scale_lhs), dimensions={}
  scale_rhs_bcast = bf16[32,128] broadcast(scale_rhs), dimensions={}
  lhs_scaled = bf16[128,128] multiply(lhs_bf16, scale_lhs_bcast)
  rhs_scaled = bf16[32,128] multiply(rhs_bf16, scale_rhs_bcast)
  rhs_scaled_all_gathered = bf16[128,128] all-gather(rhs_scaled), channel_id=1, use_global_device_ids=true, dimensions={0}, replica_groups={{0,1,2,3}}
  dot = bf16[128,128] dot(lhs_scaled, rhs_scaled_all_gathered), lhs_contracting_dims={1}, rhs_contracting_dims={1}
  c0 = s32[] constant(0)
  size = s32[] constant(128)
  iteration_offset = s32[] multiply(loop_counter, size)
  updated_dot_output = bf16[512,128] dynamic-update-slice(partial_dot_output, dot, iteration_offset, c0)
  c1 = s32[] constant(1)
  loop_counter_plus_one = s32[] add(loop_counter, c1)
  ROOT tuple = (s32[], bf16[128,128], bf16[32,128], bf16[], bf16[], bf16[512,128]) tuple(loop_counter_plus_one, lhs, rhs, scale_lhs, scale_rhs, updated_dot_output)
}
ENTRY entry {
  c0 = s32[] constant(0)
  lhs = bf16[128,128] parameter(0)
  rhs = bf16[32,128] parameter(1)
  scale_lhs = bf16[] parameter(2)
  scale_rhs = bf16[] parameter(3)
  result_buffer = bf16[512,128] constant(0.)
  while_input = (s32[], bf16[128,128], bf16[32,128], bf16[], bf16[], bf16[512,128]) tuple(c0, lhs, rhs, scale_lhs, scale_rhs, result_buffer)
  while = (s32[], bf16[128,128], bf16[32,128], bf16[], bf16[], bf16[512,128]) while(while_input), condition=while_cond, body=while_body
  ROOT dot_output = bf16[512,128] get-tuple-element(while), index=5
}
)";

  auto opts = GetDebugOptionsForTest();
  opts.set_xla_gpu_enable_triton_gemm(false);
  CollectiveOpsVerifyF8Matmul(kModuleReplicatedStr, opts);
}

TEST_F(CollectiveOpsTestE2E, CollectivePipelinerFnuzF8) {
  if (!IsNanooFp8Only()) {
    GTEST_SKIP() << "Test requires NANOO FP8 (f8e4m3fnuz) support.";
  }

  absl::string_view kModuleReplicatedStr = R"(
HloModule module, entry_computation_layout={(bf16[128,128], bf16[32,128], bf16[], bf16[])->bf16[512,128]}, allow_spmd_sharding_propagation_to_parameters={false,false,false,false}, num_partitions=4
while_cond {
  input = (s32[], bf16[128,128], bf16[32,128], bf16[], bf16[], bf16[512,128]) parameter(0)
  loop_counter = s32[] get-tuple-element(input), index=0
  c4 = s32[] constant(4)
  ROOT compare = pred[] compare(loop_counter, c4), direction=LT
}
while_body {
  input = (s32[], bf16[128,128], bf16[32,128], bf16[], bf16[], bf16[512,128]) parameter(0)
  loop_counter = s32[] get-tuple-element(input), index=0
  lhs = bf16[128,128] get-tuple-element(input), index=1
  rhs = bf16[32,128] get-tuple-element(input), index=2
  partial_dot_output = bf16[512,128] get-tuple-element(input), index=5
  lhs_f8 = f8e4m3fnuz[128,128] convert(lhs)
  rhs_f8 = f8e4m3fnuz[32,128] convert(rhs)
  lhs_bf16 = bf16[128,128] convert(lhs_f8)
  rhs_bf16 = bf16[32,128] convert(rhs_f8)
  scale_lhs = bf16[] get-tuple-element(input), index=3
  scale_rhs = bf16[] get-tuple-element(input), index=4
  scale_lhs_bcast = bf16[128,128] broadcast(scale_lhs), dimensions={}
  scale_rhs_bcast = bf16[32,128] broadcast(scale_rhs), dimensions={}
  lhs_scaled = bf16[128,128] multiply(lhs_bf16, scale_lhs_bcast)
  rhs_scaled = bf16[32,128] multiply(rhs_bf16, scale_rhs_bcast)
  rhs_scaled_all_gathered = bf16[128,128] all-gather(rhs_scaled), channel_id=1, use_global_device_ids=true, dimensions={0}, replica_groups={{0,1,2,3}}
  dot = bf16[128,128] dot(lhs_scaled, rhs_scaled_all_gathered), lhs_contracting_dims={1}, rhs_contracting_dims={1}
  c0 = s32[] constant(0)
  size = s32[] constant(128)
  iteration_offset = s32[] multiply(loop_counter, size)
  updated_dot_output = bf16[512,128] dynamic-update-slice(partial_dot_output, dot, iteration_offset, c0)
  c1 = s32[] constant(1)
  loop_counter_plus_one = s32[] add(loop_counter, c1)
  ROOT tuple = (s32[], bf16[128,128], bf16[32,128], bf16[], bf16[], bf16[512,128]) tuple(loop_counter_plus_one, lhs, rhs, scale_lhs, scale_rhs, updated_dot_output)
}
ENTRY entry {
  c0 = s32[] constant(0)
  lhs = bf16[128,128] parameter(0)
  rhs = bf16[32,128] parameter(1)
  scale_lhs = bf16[] parameter(2)
  scale_rhs = bf16[] parameter(3)
  result_buffer = bf16[512,128] constant(0.)
  while_input = (s32[], bf16[128,128], bf16[32,128], bf16[], bf16[], bf16[512,128]) tuple(c0, lhs, rhs, scale_lhs, scale_rhs, result_buffer)
  while = (s32[], bf16[128,128], bf16[32,128], bf16[], bf16[], bf16[512,128]) while(while_input), condition=while_cond, body=while_body
  ROOT dot_output = bf16[512,128] get-tuple-element(while), index=5
}
)";

  auto opts = GetDebugOptionsForTest();
  opts.set_xla_gpu_enable_triton_gemm(false);
  CollectiveOpsVerifyF8Matmul(kModuleReplicatedStr, opts);
}

// E2E tests comparing the results with and without pipelining of collectives.
class CollectiveOpsTestE2EPipelinedNonPipelined : public CollectiveOpsTestE2E {
 public:
  void CollectiveOpsComparePipelinedNonPipelined(absl::string_view hlo_string) {
    const int64_t kNumReplicas = 1;
    const int64_t kNumPartitions = 2;
    ASSERT_GE(device_count(), kNumReplicas * kNumPartitions)
        << "Test requires at least " << kNumReplicas * kNumPartitions
        << " devices (" << device_count() << " available)";

    HloModuleConfig config =
        GetModuleConfigForTest(kNumReplicas, kNumPartitions);
    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnVerifiedModule(hlo_string, config));
    auto fake_arguments = xla::MakeFakeArguments(module.get()).value();
    std::vector<Literal*> fake_ptrs(fake_arguments.size());
    for (int i = 0; i < fake_arguments.size(); ++i) {
      fake_ptrs[i] = &fake_arguments[i];
    }

    ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                         ExecuteReplicated(std::move(module), fake_ptrs));
    const std::vector<Literal>& results = execution_result.results;
    ASSERT_EQ(results.size(), kNumPartitions);

    HloModuleConfig ref_config =
        GetModuleConfigForTest(kNumReplicas, kNumPartitions);
    DebugOptions& ref_opts = ref_config.mutable_debug_options();
    ref_opts.set_xla_gpu_pipeline_all_reduce(
        DebugOptions::COLLECTIVE_PIPELINING_MODE_OFF);
    ref_opts.set_xla_gpu_pipeline_all_gather(
        DebugOptions::COLLECTIVE_PIPELINING_MODE_OFF);
    ref_opts.set_xla_gpu_pipeline_reduce_scatter(
        DebugOptions::COLLECTIVE_PIPELINING_MODE_OFF);

    ASSERT_OK_AND_ASSIGN(auto ref_module,
                         ParseAndReturnVerifiedModule(hlo_string, ref_config));
    auto fake_ref_arguments = xla::MakeFakeArguments(ref_module.get()).value();
    std::vector<Literal*> ref_fake_ptrs(fake_ref_arguments.size());
    for (int i = 0; i < fake_ref_arguments.size(); ++i) {
      ref_fake_ptrs[i] = &fake_ref_arguments[i];
    }

    ASSERT_OK_AND_ASSIGN(
        ExecutionResult ref_execution_result,
        ExecuteReplicated(std::move(ref_module), ref_fake_ptrs));
    const std::vector<Literal>& ref_results = ref_execution_result.results;
    ASSERT_EQ(ref_results.size(), kNumPartitions);
    ErrorSpec error_spec{1e-5, 1e-5};
    // Expect same results with and without pipelining of collectives.
    for (int i = 0; i < kNumPartitions; ++i) {
      EXPECT_TRUE(
          LiteralTestUtil::Near(ref_results[i], results[i], error_spec));
    }
  }
};

TEST_F(CollectiveOpsTestE2EPipelinedNonPipelined, CollectivePipelinerForward) {
  constexpr absl::string_view hlo_string = R"(
HloModule module, entry_computation_layout={(bf16[5,8,16])->bf16[5,8,16]}, allow_spmd_sharding_propagation_to_parameters={false,false}, num_partitions=2

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[5,8,16], bf16[5,8,16]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  c5 = s32[] constant(5)
  ROOT cmp = pred[] compare(loop_index, c5), direction=LT
}

while_body {
  param = (s32[], bf16[5,8,16], bf16[5,8,16]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  partial_output = bf16[5,8,16] get-tuple-element(param), index=1
  slice_input = bf16[5,8,16] get-tuple-element(param), index=2
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  next_loop_index = s32[] add(loop_index, c1)
  dynamic_slice = bf16[1,8,16] dynamic-slice(slice_input, loop_index, c0, c0), dynamic_slice_sizes={1,8,16}
  all_reduce = bf16[1,8,16] all-reduce(dynamic_slice), replica_groups={}, to_apply=add, channel_id=1
  updated_partial_output = bf16[5,8,16] dynamic-update-slice(partial_output, all_reduce, loop_index, c0, c0)
  ROOT tuple = (s32[], bf16[5,8,16], bf16[5,8,16]) tuple(next_loop_index, updated_partial_output, slice_input)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[5,8,16] parameter(0)
  tuple = (s32[], bf16[5,8,16], bf16[5,8,16]) tuple(c0, p0, p0)
  while = (s32[], bf16[5,8,16], bf16[5,8,16]) while(tuple), condition=while_cond, body=while_body
  ROOT gte = bf16[5,8,16] get-tuple-element(while), index=1
}
)";

  CollectiveOpsComparePipelinedNonPipelined(hlo_string);
}

TEST_F(CollectiveOpsTestE2EPipelinedNonPipelined,
       CollectivePipelinerForwardElementwise) {
  constexpr absl::string_view hlo_string = R"(
HloModule module, entry_computation_layout={(bf16[5,8,16], bf16[])->bf16[5,8,16]}, allow_spmd_sharding_propagation_to_parameters={false,false}, num_partitions=2

add {
  lhs = bf16[] parameter(0)
  rhs = bf16[] parameter(1)
  ROOT add = bf16[] add(lhs, rhs)
}

while_cond {
  param = (s32[], bf16[5,8,16], bf16[5,8,16], bf16[]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  c5 = s32[] constant(5)
  ROOT cmp = pred[] compare(loop_index, c5), direction=LT
}

while_body {
  param = (s32[], bf16[5,8,16], bf16[5,8,16], bf16[]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  partial_output = bf16[5,8,16] get-tuple-element(param), index=1
  slice_input = bf16[5,8,16] get-tuple-element(param), index=2
  scale = bf16[] get-tuple-element(param), index=3
  scale_bcast = bf16[1,8,16] broadcast(scale), dimensions={}
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  next_loop_index = s32[] add(loop_index, c1)
  dynamic_slice = bf16[1,8,16] dynamic-slice(slice_input, loop_index, c0, c0), dynamic_slice_sizes={1,8,16}
  all_reduce = bf16[1,8,16] all-reduce(dynamic_slice), replica_groups={}, to_apply=add, channel_id=1
  all_reduce_scaled = bf16[1,8,16] multiply(all_reduce, scale_bcast)
  updated_partial_output = bf16[5,8,16] dynamic-update-slice(partial_output, all_reduce_scaled, loop_index, c0, c0)
  ROOT tuple = (s32[], bf16[5,8,16], bf16[5,8,16], bf16[]) tuple(next_loop_index, updated_partial_output, slice_input, scale)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[5,8,16] parameter(0)
  p1 = bf16[] parameter(1)
  tuple = (s32[], bf16[5,8,16], bf16[5,8,16], bf16[]) tuple(c0, p0, p0, p1)
  while = (s32[], bf16[5,8,16], bf16[5,8,16], bf16[]) while(tuple), condition=while_cond, body=while_body
  ROOT gte = bf16[5,8,16] get-tuple-element(while), index=1
}
)";

  CollectiveOpsComparePipelinedNonPipelined(hlo_string);
}

TEST_F(CollectiveOpsTestE2EPipelinedNonPipelined, CollectivePipelinerBackward) {
  constexpr absl::string_view hlo_string = R"(
HloModule module, entry_computation_layout={(bf16[5,4,16], bf16[5,1,2,16])->bf16[5,4,16]}, allow_spmd_sharding_propagation_to_parameters={false,false}, num_partitions=2

while_cond {
  param = (s32[], bf16[5,4,16], bf16[5,1,2,16]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  c5 = s32[] constant(5)
  ROOT cmp = pred[] compare(loop_index, c5), direction=LT
}

while_body {
  param = (s32[], bf16[5,4,16], bf16[5,1,2,16]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  partial_output = bf16[5,4,16] get-tuple-element(param), index=1
  slice_input = bf16[5,1,2,16] get-tuple-element(param), index=2
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  next_loop_index = s32[] add(loop_index, c1)
  dynamic_slice = bf16[1,1,2,16] dynamic-slice(slice_input, loop_index, c0, c0, c0), dynamic_slice_sizes={1,1,2,16}
  dynamic_slice_reshape = bf16[1,2,16] reshape(dynamic_slice)
  all_gather = bf16[1,4,16] all-gather(dynamic_slice_reshape), dimensions={1}, replica_groups={}
  updated_partial_output = bf16[5,4,16] dynamic-update-slice(partial_output, all_gather, loop_index, c0, c0)
  ROOT tuple = (s32[], bf16[5,4,16], bf16[5,1,2,16]) tuple(next_loop_index, updated_partial_output, slice_input)
}

ENTRY entry {
  c0 = s32[] constant(0)
  p0 = bf16[5,4,16] parameter(0)
  p1 = bf16[5,1,2,16] parameter(1)
  tuple = (s32[], bf16[5,4,16], bf16[5,1,2,16]) tuple(c0, p0, p1)
  while = (s32[], bf16[5,4,16], bf16[5,1,2,16]) while(tuple), condition=while_cond, body=while_body
  ROOT gte = bf16[5,4,16] get-tuple-element(while), index=1
}
)";

  CollectiveOpsComparePipelinedNonPipelined(hlo_string);
}

TEST_F(CollectiveOpsTestE2EPipelinedNonPipelined,
       CollectivePipelinerBackwardStartFromOne) {
  constexpr absl::string_view hlo_string = R"(
HloModule module, entry_computation_layout={(bf16[5,4,16], bf16[5,1,2,16])->bf16[5,4,16]}, allow_spmd_sharding_propagation_to_parameters={false,false}, num_partitions=2

while_cond {
  param = (s32[], bf16[5,4,16], bf16[5,1,2,16]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  c6 = s32[] constant(6)
  ROOT cmp = pred[] compare(loop_index, c6), direction=LT
}

while_body {
  param = (s32[], bf16[5,4,16], bf16[5,1,2,16]) parameter(0)
  loop_index = s32[] get-tuple-element(param), index=0
  partial_output = bf16[5,4,16] get-tuple-element(param), index=1
  slice_input = bf16[5,1,2,16] get-tuple-element(param), index=2
  c0 = s32[] constant(0)
  c1 = s32[] constant(1)
  next_loop_index = s32[] add(loop_index, c1)
  loop_index_minus_one = s32[] subtract(loop_index, c1)
  dynamic_slice = bf16[1,1,2,16] dynamic-slice(slice_input, loop_index_minus_one, c0, c0, c0), dynamic_slice_sizes={1,1,2,16}
  dynamic_slice_reshape = bf16[1,2,16] reshape(dynamic_slice)
  all_gather = bf16[1,4,16] all-gather(dynamic_slice_reshape), dimensions={1}, replica_groups={}
  updated_partial_output = bf16[5,4,16] dynamic-update-slice(partial_output, all_gather, loop_index_minus_one, c0, c0)
  ROOT tuple = (s32[], bf16[5,4,16], bf16[5,1,2,16]) tuple(next_loop_index, updated_partial_output, slice_input)
}

ENTRY entry {
  c1 = s32[] constant(1)
  p0 = bf16[5,4,16] parameter(0)
  p1 = bf16[5,1,2,16] parameter(1)
  tuple = (s32[], bf16[5,4,16], bf16[5,1,2,16]) tuple(c1, p0, p1)
  while = (s32[], bf16[5,4,16], bf16[5,1,2,16]) while(tuple), condition=while_cond, body=while_body
  ROOT gte = bf16[5,4,16] get-tuple-element(while), index=1
}
)";

  CollectiveOpsComparePipelinedNonPipelined(hlo_string);
}

TEST_F(CollectiveOpsTestE2E, AllToAllQuantizeCollectiveQuantizer) {
  absl::string_view kModuleReplicatedStr = R"(
HloModule pjit__unnamed_wrapped_function_, entry_computation_layout={()->bf16[2]}, num_partitions=2
ENTRY entry {
  input = f32[2] constant({2., 4.})
  scale = f32[] constant(2.)
  scale_bcast = f32[2] broadcast(scale), dimensions={}
  input_scaled = f32[2] multiply(input, scale_bcast)
  all-to-all = f32[2] all-to-all(input_scaled), channel_id=1, replica_groups={{0,1}}, dimensions={0}
  ROOT convert = bf16[2] convert(all-to-all)
}
)";

  const int64_t kNumReplicas = 1;
  const int64_t kNumPartitions = 2;
  ASSERT_GE(device_count(), kNumReplicas * kNumPartitions)
      << "Test requires at least " << kNumReplicas * kNumPartitions
      << " devices (" << device_count() << " available)";

  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(kModuleReplicatedStr,
                                                kNumReplicas, kNumPartitions));
  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  HloInstruction* all_to_all =
      FindInstruction(hlo_module, HloOpcode::kAllToAll);
  EXPECT_THAT(all_to_all, NotNull());
  EXPECT_EQ(all_to_all->shape().element_type(), BF16);

  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumPartitions);
  const bfloat16 four = static_cast<bfloat16>(4.);
  const bfloat16 eight = static_cast<bfloat16>(8.);
  LiteralTestUtil::ExpectR1Equal<bfloat16>({four, four}, results[0]);
  LiteralTestUtil::ExpectR1Equal<bfloat16>({eight, eight}, results[1]);
}

TEST_F(CollectiveOpsTestE2E, DequantizeAllToAllCollectiveQuantizer) {
  absl::string_view kModuleReplicatedStr = R"(
HloModule pjit__unnamed_wrapped_function_, entry_computation_layout={()->f32[2]}, num_partitions=2
ENTRY entry {
  input = bf16[2] constant({2., 4.})
  input_f32 = f32[2] convert(input)
  scale = f32[] constant(2.)
  scale_bcast = f32[2] broadcast(scale), dimensions={}
  input_scaled = f32[2] multiply(input_f32, scale_bcast)
  ROOT all-to-all = f32[2] all-to-all(input_scaled), channel_id=1, replica_groups={{0,1}}, dimensions={0}
}
)";

  const int64_t kNumReplicas = 1;
  const int64_t kNumPartitions = 2;
  ASSERT_GE(device_count(), kNumReplicas * kNumPartitions)
      << "Test requires at least " << kNumReplicas * kNumPartitions
      << " devices (" << device_count() << " available)";

  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(kModuleReplicatedStr,
                                                kNumReplicas, kNumPartitions));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  // Verify that the element type of the all-to-all has been changed to BF16.
  const HloModule* hlo_module = execution_result.optimized_module;
  HloInstruction* all_to_all =
      FindInstruction(hlo_module, HloOpcode::kAllToAll);
  EXPECT_THAT(all_to_all, NotNull());
  EXPECT_EQ(all_to_all->shape().element_type(), BF16);

  // Execute the test on 2 partitions.
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumPartitions);
  LiteralTestUtil::ExpectR1Equal<float>({4., 4.}, results[0]);
  LiteralTestUtil::ExpectR1Equal<float>({8., 8.}, results[1]);
}

TEST_F(CollectiveOpsTestE2E, AllGatherQuantizeCollectiveQuantizer) {
  absl::string_view kModuleReplicatedStr = R"(
HloModule module, entry_computation_layout={(f32[2], f32[1])->bf16[4]}, num_partitions=4
max {
    a = f32[] parameter(0)
    b = f32[] parameter(1)
    ROOT max = f32[] maximum(a, b)
  }

ENTRY entry {
  param = f32[2] parameter(0)
  all-gather = f32[4] all-gather(param), dimensions={0}, replica_groups={{0,1},{2,3}}, channel_id=1, use_global_device_ids=true
  scale = f32[1] parameter(1), sharding={devices=[4]<=[4]}
  scalar_scale = f32[] reshape(scale)
  all_reduced_scale = f32[] all-reduce(scalar_scale), to_apply=max, replica_groups={{0,1},{2,3}}, channel_id=2, use_global_device_ids=true
  scale_bcast = f32[4] broadcast(all_reduced_scale), dimensions={}
  divide = f32[4] divide(all-gather, scale_bcast)
  clamp_lower = f32[] constant(-448.0)
  clamp_lower_bcast = f32[4] broadcast(clamp_lower), dimensions={}
  clamp_upper = f32[] constant(448.0)
  clamp_upper_bcast = f32[4] broadcast(clamp_upper), dimensions={}
  clamp = f32[4] clamp(clamp_lower_bcast, divide, clamp_upper_bcast)
  ROOT convert = bf16[4] convert(clamp)
}
)";

  const int64_t kNumReplicas = 1;
  const int64_t kNumPartitions = 4;
  if (device_count() < kNumReplicas * kNumPartitions) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas * kNumPartitions
                 << " devices (" << device_count() << " available)";
  }

  HloModuleConfig config = GetModuleConfigForTest(
      /*replica_count=*/kNumReplicas, /*num_partitions=*/kNumPartitions);
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(kModuleReplicatedStr, config));

  ASSERT_OK_AND_ASSIGN(
      auto executable,
      CreateExecutable(std::move(module), /*run_hlo_passes=*/true));
  ASSERT_OK_AND_ASSIGN(const HloModule* const hlo_module,
                       test_runner().HloModuleFromWrapped(executable.get()));
  const HloInstruction* all_gather =
      FindInstruction(hlo_module, HloOpcode::kAllGather);

  ASSERT_THAT(all_gather, NotNull());
  EXPECT_EQ(all_gather->operand(0)->shape().element_type(), BF16);
  EXPECT_EQ(all_gather->shape().element_type(), BF16);
}

TEST_F(CollectiveOpsTestE2E, AllGatherConvertWithAbsMaxReduction) {
  // The output of the all-gather is converted to a narrower type and reduced
  // to its maximum absolute value. The reduction is replaced with an
  // all-reduce and the narrow type is gathered. The all-gather is large enough
  // for its narrowing to make up for the all-reduce.
  absl::string_view kModuleStr = R"(
HloModule module
max {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT max = f32[] maximum(a, b)
}

ENTRY entry {
  replica_id = u32[] replica-id()
  replica_id_f32 = f32[] convert(replica_id)
  replica_id_bcast = f32[2] broadcast(replica_id_f32), dimensions={}
  base = f32[2] constant({1., -2.})
  step = f32[2] constant({3., -6.})
  offset = f32[2] multiply(step, replica_id_bcast)
  row = f32[2] add(base, offset)
  shard = f32[3145728,2] broadcast(row), dimensions={1}
  all-gather = f32[6291456,2] all-gather(shard), dimensions={0}
  convert = bf16[6291456,2] convert(all-gather)
  rows = bf16[2,2] slice(convert), slice={[0:6291456:6291455], [0:2]}
  abs = f32[6291456,2] abs(all-gather)
  init = f32[] constant(-inf)
  amax = f32[] reduce(abs, init), dimensions={0,1}, to_apply=max
  ROOT tuple = (bf16[2,2], f32[]) tuple(rows, amax)
}
)";

  const int64_t kNumReplicas = 2;
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kModuleStr, kNumReplicas));
  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module)));

  const HloModule* hlo_module = execution_result.optimized_module;
  const HloInstruction* all_gather =
      FindInstruction(hlo_module, HloOpcode::kAllGather);
  ASSERT_THAT(all_gather, NotNull());
  EXPECT_EQ(all_gather->operand(0)->shape().element_type(), BF16);
  EXPECT_THAT(FindInstruction(hlo_module, HloOpcode::kAllReduce), NotNull());

  // The rows of the shards are {1, -2} and {4, -8}, so the maximum absolute
  // value is 8. The first and the last row of the gathered rows are returned.
  std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumReplicas);
  for (Literal& result : results) {
    std::vector<Literal> tuple_results = result.DecomposeTuple();
    LiteralTestUtil::ExpectR2Equal<bfloat16>(
        {{static_cast<bfloat16>(1.), static_cast<bfloat16>(-2.)},
         {static_cast<bfloat16>(4.), static_cast<bfloat16>(-8.)}},
        tuple_results[0]);
    LiteralTestUtil::ExpectR0Equal<float>(8., tuple_results[1]);
  }
}

TEST_F(CollectiveOpsTestE2E, NoErrorOnDuplicateChannelId) {
  absl::string_view kModuleReplicatedStr = R"(
HloModule pjit__unnamed_wrapped_function_, entry_computation_layout={(f32[4,32,128]{2,1,0})->(f32[4,32,128]{2,1,0}, f32[4,32,128]{2,1,0})}, num_partitions=4
ENTRY entry {
  param = f32[4,32,128]{2,1,0} parameter(0)
  all-to-all = f32[4,32,128]{2,1,0} all-to-all(param), channel_id=1, replica_groups={{0,1,2,3}}, dimensions={1}
  all-to-all.1 = f32[4,32,128]{2,1,0} all-to-all(param), channel_id=1, replica_groups={{0,1,2,3}}, dimensions={0}
  ROOT tuple = (f32[4,32,128]{2,1,0}, f32[4,32,128]{2,1,0}) tuple(all-to-all, all-to-all.1)
}
)";

  const int64_t kNumReplicas = 1;
  const int64_t kNumPartitions = 4;
  if (device_count() < kNumReplicas * kNumPartitions) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas * kNumPartitions
                 << " devices (" << device_count() << " available)";
  }

  if (device_count() < kNumReplicas * kNumPartitions) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas * kNumPartitions
                 << " devices (" << device_count() << " available)";
  }

  HloModuleConfig config = GetModuleConfigForTest(
      /*replica_count=*/kNumReplicas, /*num_partitions=*/kNumPartitions);

  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(kModuleReplicatedStr, config));

  ASSERT_OK_AND_ASSIGN(auto executable,
                       CreateExecutable(std::move(module),
                                        /*run_hlo_passes=*/true));

  ASSERT_OK_AND_ASSIGN(const HloModule* const hlo_module,
                       test_runner().HloModuleFromWrapped(executable.get()));
  EXPECT_NE(hlo_module, nullptr);
}

TEST_F(CollectiveOpsTestE2E, MemcpyP2pWhileLoopCorrectness) {
  absl::string_view hlo_string = R"(
HloModule MemcpyP2pWhileLoopCorrectness, entry_computation_layout={(bf16[128,96]{1,0})->(bf16[32,384]{1,0}, bf16[32,384]{1,0})}, allow_spmd_sharding_propagation_to_output={true,true}, num_partitions=4

None.4 {
  Arg_1.6 = bf16[32,96]{1,0} parameter(1)
  Arg_0.5 = bf16[32,96]{1,0} parameter(0)
  collective-permute.9 = bf16[32,96]{1,0} collective-permute(Arg_0.5), channel_id=1, source_target_pairs={{0,1},{1,2},{2,3},{3,0}}
  constant.7 = bf16[] constant(2)
  broadcast.8 = bf16[32,96]{1,0} broadcast(constant.7), dimensions={}
  multiply.10 = bf16[32,96]{1,0} multiply(Arg_0.5, broadcast.8)
  ROOT tuple.11 = (bf16[32,96]{1,0}, bf16[32,96]{1,0}) tuple(collective-permute.9, multiply.10)
} // None.4

region_0.12 {
  arg_tuple.13 = (s32[], bf16[32,96]{1,0}, bf16[32,96]{1,0}) parameter(0)
  get-tuple-element.14 = s32[] get-tuple-element(arg_tuple.13), index=0
  constant.17 = s32[] constant(1)
  add.21 = s32[] add(get-tuple-element.14, constant.17)
  get-tuple-element.15 = bf16[32,96]{1,0} get-tuple-element(arg_tuple.13), index=1
  get-tuple-element.16 = bf16[32,96]{1,0} get-tuple-element(arg_tuple.13), index=2
  call.18 = (bf16[32,96]{1,0}, bf16[32,96]{1,0}) call(get-tuple-element.15, get-tuple-element.16), to_apply=None.4
  get-tuple-element.19 = bf16[32,96]{1,0} get-tuple-element(call.18), index=0
  get-tuple-element.20 = bf16[32,96]{1,0} get-tuple-element(call.18), index=1
  ROOT tuple.22 = (s32[], bf16[32,96]{1,0}, bf16[32,96]{1,0}) tuple(add.21, get-tuple-element.19, get-tuple-element.20)
} // region_0.12

region_1.23 {
  arg_tuple.24 = (s32[], bf16[32,96]{1,0}, bf16[32,96]{1,0}) parameter(0)
  get-tuple-element.26 = bf16[32,96]{1,0} get-tuple-element(arg_tuple.24), index=1
  get-tuple-element.27 = bf16[32,96]{1,0} get-tuple-element(arg_tuple.24), index=2
  get-tuple-element.25 = s32[] get-tuple-element(arg_tuple.24), index=0
  constant.28 = s32[] constant(3)
  ROOT compare.29 = pred[] compare(get-tuple-element.25, constant.28), direction=LT
} // region_1.23

shmap_body.30 {
  constant.32 = s32[] constant(0)
  Arg_0.31 = bf16[32,96]{1,0} parameter(0)
  constant.33 = bf16[] constant(0)
  broadcast.34 = bf16[32,96]{1,0} broadcast(constant.33), dimensions={}
  tuple.35 = (s32[], bf16[32,96]{1,0}, bf16[32,96]{1,0}) tuple(constant.32, Arg_0.31, broadcast.34)
  while.36 = (s32[], bf16[32,96]{1,0}, bf16[32,96]{1,0}) while(tuple.35), condition=region_1.23, body=region_0.12
  get-tuple-element.37 = s32[] get-tuple-element(while.36), index=0
  get-tuple-element.38 = bf16[32,96]{1,0} get-tuple-element(while.36), index=1
  get-tuple-element.39 = bf16[32,96]{1,0} get-tuple-element(while.36), index=2
  ROOT tuple.40 = (bf16[32,96]{1,0}, bf16[32,96]{1,0}) tuple(get-tuple-element.38, get-tuple-element.39)
} // shmap_body.30

ENTRY main.49 {
  Arg_0.1 = bf16[128,96]{1,0} parameter(0), sharding={devices=[4,1]<=[4]}
  custom-call.2 = bf16[128,96]{1,0} custom-call(Arg_0.1), custom_call_target="Sharding", sharding={devices=[4,1]<=[4]}
  custom-call.3 = bf16[32,96]{1,0} custom-call(custom-call.2), custom_call_target="SPMDFullToShardShape", sharding={manual}
  call.41 = (bf16[32,96]{1,0}, bf16[32,96]{1,0}) call(custom-call.3), to_apply=shmap_body.30
  get-tuple-element.42 = bf16[32,96]{1,0} get-tuple-element(call.41), index=0
  custom-call.44 = bf16[32,96]{1,0} custom-call(get-tuple-element.42), custom_call_target="Sharding", sharding={manual}
  custom-call.45 = bf16[32,384]{1,0} custom-call(custom-call.44), custom_call_target="SPMDShardToFullShape", sharding={devices=[1,4]<=[4]}
  get-tuple-element.43 = bf16[32,96]{1,0} get-tuple-element(call.41), index=1
  custom-call.46 = bf16[32,96]{1,0} custom-call(get-tuple-element.43), custom_call_target="Sharding", sharding={manual}
  custom-call.47 = bf16[32,384]{1,0} custom-call(custom-call.46), custom_call_target="SPMDShardToFullShape", sharding={devices=[1,4]<=[4]}
  ROOT tuple.48 = (bf16[32,384]{1,0}, bf16[32,384]{1,0}) tuple(custom-call.45, custom-call.47)
} // main.49
)";

  const int64_t kNumReplicas = 1;
  const int64_t kNumPartitions = 4;
  if (device_count() < kNumReplicas * kNumPartitions) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas * kNumPartitions
                 << " devices (" << device_count() << " available)";
  }

  HloModuleConfig config = GetModuleConfigForTest(kNumReplicas, kNumPartitions);
  config.mutable_debug_options().set_xla_gpu_use_memcpy_local_p2p(true);

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, config));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OpaqueExecutable> executable,
                       CreateExecutable(std::move(module),
                                        /*run_hlo_passes=*/true));

  ASSERT_OK_AND_ASSIGN(const HloModule* optimized_module,
                       test_runner().HloModuleFromWrapped(executable.get()));

  ASSERT_OK_AND_ASSIGN(auto fake_arguments,
                       xla::MakeFakeArguments(optimized_module));
  std::vector<Literal*> fake_ptrs(fake_arguments.size());
  for (int i = 0; i < fake_arguments.size(); ++i) {
    fake_ptrs[i] = &fake_arguments[i];
  }

  std::vector<std::vector<Literal*>> fake_ptrs_replicated(
      kNumReplicas * kNumPartitions, fake_ptrs);

  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> results,
      ExecuteReplicated(executable.get(), fake_ptrs_replicated));
  ASSERT_EQ(results.size(), kNumPartitions);

  HloModuleConfig ref_config =
      GetModuleConfigForTest(kNumReplicas, kNumPartitions);
  ref_config.mutable_debug_options().set_xla_gpu_use_memcpy_local_p2p(false);

  ASSERT_OK_AND_ASSIGN(auto ref_module,
                       ParseAndReturnVerifiedModule(hlo_string, ref_config));

  ASSERT_OK_AND_ASSIGN(ExecutionResult ref_execution_result,
                       ExecuteReplicated(std::move(ref_module), fake_ptrs));
  const std::vector<Literal>& ref_results = ref_execution_result.results;
  ASSERT_EQ(ref_results.size(), kNumPartitions);
  ErrorSpec error_spec{1e-5, 1e-5};
  // Expect same results with and without pipelining of collectives.
  for (int i = 0; i < kNumPartitions; ++i) {
    EXPECT_TRUE(LiteralTestUtil::Near(ref_results[i], results[i], error_spec));
  }
}

TEST_F(CollectiveOpsTestE2E, MemcpyP2pLargeMessage) {
  absl::string_view hlo_string = R"(
HloModule MemcpyP2pLargeMessage, entry_computation_layout={(bf16[256,16000]{1,0})->bf16[256,16000]{1,0}}, num_partitions=4

ENTRY main {
  Arg_0.5 = bf16[256,16000]{1,0} parameter(0)
  collective-permute.0 = bf16[256,16000]{1,0} collective-permute(Arg_0.5), channel_id=1, source_target_pairs={{0,1},{1,2},{2,3},{3,0}}
  collective-permute.1 = bf16[256,16000]{1,0} collective-permute(collective-permute.0), channel_id=2, source_target_pairs={{0,3},{1,0},{2,1},{3,2}}
  collective-permute.2 = bf16[256,16000]{1,0} collective-permute(collective-permute.1), channel_id=3, source_target_pairs={{0,3},{1,0},{2,1},{3,2}}
  collective-permute.3 = bf16[256,16000]{1,0} collective-permute(collective-permute.2), channel_id=4, source_target_pairs={{0,3},{1,0},{2,1},{3,2}}
  collective-permute.4 = bf16[256,16000]{1,0} collective-permute(collective-permute.3), channel_id=5, source_target_pairs={{0,3},{1,0},{2,1},{3,2}}
  collective-permute.5 = bf16[256,16000]{1,0} collective-permute(collective-permute.4), channel_id=6, source_target_pairs={{0,3},{1,0},{2,1},{3,2}}
  collective-permute.6 = bf16[256,16000]{1,0} collective-permute(collective-permute.5), channel_id=7, source_target_pairs={{0,3},{1,0},{2,1},{3,2}}
  collective-permute.7 = bf16[256,16000]{1,0} collective-permute(collective-permute.6), channel_id=8, source_target_pairs={{0,3},{1,0},{2,1},{3,2}}

  constant.0 = bf16[] constant(2)
  broadcast.0 = bf16[256,16000]{1,0} broadcast(constant.0), dimensions={}
  collective-permute.8 = bf16[256,16000]{1,0} collective-permute(broadcast.0), channel_id=6, source_target_pairs={{0,1},{1,2},{2,3},{3,0}}
  collective-permute.9 = bf16[256,16000]{1,0} collective-permute(collective-permute.8), channel_id=9, source_target_pairs={{0,1},{1,2},{2,3},{3,0}}
  collective-permute.10 = bf16[256,16000]{1,0} collective-permute(collective-permute.9), channel_id=10, source_target_pairs={{0,1},{1,2},{2,3},{3,0}}
  collective-permute.11 = bf16[256,16000]{1,0} collective-permute(collective-permute.10), channel_id=11, source_target_pairs={{0,1},{1,2},{2,3},{3,0}}

  ROOT multiply.10 = bf16[256,16000]{1,0} multiply(collective-permute.7, collective-permute.11)
} // main
)";

  const int64_t kNumReplicas = 1;
  const int64_t kNumPartitions = 4;
  if (device_count() < kNumReplicas * kNumPartitions) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas * kNumPartitions
                 << " devices (" << device_count() << " available)";
  }

  HloModuleConfig config = GetModuleConfigForTest(kNumReplicas, kNumPartitions);
  config.mutable_debug_options().set_xla_gpu_use_memcpy_local_p2p(true);
  config.mutable_debug_options().add_xla_disable_hlo_passes(
      "gpu-convert-async-collectives-to-sync");
  config.set_use_spmd_partitioning(false);

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, config));
  auto fake_arguments = xla::MakeFakeArguments(module.get()).value();
  std::vector<Literal*> fake_ptrs(fake_arguments.size());
  for (int i = 0; i < fake_arguments.size(); ++i) {
    fake_ptrs[i] = &fake_arguments[i];
  }

  HloModuleConfig ref_config =
      GetModuleConfigForTest(kNumReplicas, kNumPartitions);
  ref_config.mutable_debug_options().set_xla_gpu_use_memcpy_local_p2p(false);

  ASSERT_OK_AND_ASSIGN(auto ref_module,
                       ParseAndReturnVerifiedModule(hlo_string, ref_config));
  auto fake_ref_arguments = xla::MakeFakeArguments(ref_module.get()).value();
  std::vector<Literal*> ref_fake_ptrs(fake_ref_arguments.size());
  for (int i = 0; i < fake_ref_arguments.size(); ++i) {
    ref_fake_ptrs[i] = &fake_ref_arguments[i];
  }

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(module), fake_ptrs));
  const std::vector<Literal>& results = execution_result.results;
  ASSERT_EQ(results.size(), kNumPartitions);

  ASSERT_OK_AND_ASSIGN(ExecutionResult ref_execution_result,
                       ExecuteReplicated(std::move(ref_module), ref_fake_ptrs));
  const std::vector<Literal>& ref_results = ref_execution_result.results;
  ASSERT_EQ(ref_results.size(), kNumPartitions);
  ErrorSpec error_spec{1e-5, 1e-5};
  // Expect same results with and without pipelining of collectives.
  for (int i = 0; i < kNumPartitions; ++i) {
    EXPECT_TRUE(LiteralTestUtil::Near(ref_results[i], results[i], error_spec));
  }
}

TEST_F(CollectiveOpsTestE2E, AllgatherMemspaceWithNcclUserBuffer) {
  absl::string_view hlo_string = R"(
HloModule AllgatherMemspaceWithNcclUserBuffer, entry_computation_layout={(bf16[1024,1024]{1,0},bf16[1024,1024]{1,0})->bf16[4096,1024]{1,0}}, num_partitions=4
all_gather_computation {
  arg = bf16[1024,1024]{1,0} parameter(0)
  ROOT all-gather = bf16[4096,1024]{1,0} all-gather(arg), dimensions={0}
}
ENTRY main {
  Arg_1 = bf16[1024,1024]{1,0} parameter(0)
  Arg_2 = bf16[1024,1024]{1,0} parameter(1)
  add = bf16[1024,1024]{1,0} add(Arg_1, Arg_2)
  all-gather-start = ((bf16[1024,1024]{1,0}), bf16[4096,1024]{1,0}) async-start(add), calls=all_gather_computation
  all-gather-done = bf16[4096,1024]{1,0} async-done(all-gather-start)
  ROOT add2 = bf16[4096,1024]{1,0} add(all-gather-done, all-gather-done)
} // main
)";

  const int64_t kNumReplicas = 1;
  const int64_t kNumPartitions = 4;
  if (device_count() < kNumReplicas * kNumPartitions) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas * kNumPartitions
                 << " devices (" << device_count() << " available)";
  }

  HloModuleConfig config = GetModuleConfigForTest(kNumReplicas, kNumPartitions);
  config.mutable_debug_options().set_xla_gpu_enable_nccl_user_buffers(true);
  config.mutable_debug_options().add_xla_disable_hlo_passes(
      "gpu-convert-async-collectives-to-sync");
  config.set_use_spmd_partitioning(false);

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, config));
  ASSERT_OK_AND_ASSIGN(auto executable,
                       CreateExecutable(std::move(module),
                                        /*run_hlo_passes=*/false));
  ASSERT_OK_AND_ASSIGN(const HloModule* const executable_module,
                       test_runner().HloModuleFromWrapped(executable.get()));
  const HloInstruction* ag_start =
      FindCollectiveStarts(executable_module, HloOpcode::kAllGather).at(0);
  // Both ag and its producer should have collective memory space.
  EXPECT_EQ(ag_start->shape().tuple_shapes()[1].layout().memory_space(),
            Layout::kCollectiveMemorySpace);
  EXPECT_EQ(ag_start->operand(0)->shape().layout().memory_space(),
            Layout::kCollectiveMemorySpace);
}

TEST_F(CollectiveOpsTestE2E,
       CollectiveConsumingConstantAndModuleShouldHaveCopies) {
  absl::string_view hlo_string = R"(
HloModule CollectiveCopies, entry_computation_layout={(bf16[1024,1024]{1,0})->(bf16[1024,1024]{1,0}, bf16[])}, num_partitions=4
apply_op {
x = bf16[] parameter(0)
y = bf16[] parameter(1)
ROOT apply_op = bf16[] add(x, y)
}
ENTRY main {
Arg_1 = bf16[1024,1024]{1,0} parameter(0)
constant0 = bf16[] constant(10)
all-reduce-start.const = bf16[] all-reduce-start(constant0), to_apply=apply_op, replica_groups={{0,1,2,3}}
all-reduce-done.const = bf16[] all-reduce-done(all-reduce-start.const)
all-reduce-start = bf16[1024,1024]{1,0} all-reduce-start(Arg_1), to_apply=apply_op, replica_groups={{0,1,2,3}}
all-reduce-done = bf16[1024,1024]{1,0} all-reduce-done(all-reduce-start)
ROOT tuple = (bf16[1024,1024]{1,0}, bf16[]) tuple(all-reduce-done, all-reduce-done.const)
} // main
)";

  const int64_t kNumReplicas = 1;
  const int64_t kNumPartitions = 4;
  if (device_count() < kNumReplicas * kNumPartitions) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas * kNumPartitions
                 << " devices (" << device_count() << " available)";
  }

  HloModuleConfig config = GetModuleConfigForTest(kNumReplicas, kNumPartitions);
  config.mutable_debug_options().set_xla_gpu_enable_nccl_user_buffers(true);
  config.mutable_debug_options().add_xla_disable_hlo_passes(
      "gpu-convert-async-collectives-to-sync");
  config.set_use_spmd_partitioning(false);

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, config));
  ASSERT_OK_AND_ASSIGN(auto executable,
                       CreateExecutable(std::move(module),
                                        /*run_hlo_passes=*/false));
  ASSERT_OK_AND_ASSIGN(const HloModule* const executable_module,
                       test_runner().HloModuleFromWrapped(executable.get()));
  std::vector<const HloInstruction*> all_ar =
      FindCollectiveStarts(executable_module, HloOpcode::kAllReduce);
  // Both allreduces should have their operands copied to collective memory
  // space.
  for (auto ar : all_ar) {
    EXPECT_EQ(ar->operand(0)->opcode(), HloOpcode::kCopy);
    EXPECT_EQ(ar->operand(0)->shape().layout().memory_space(),
              Layout::kCollectiveMemorySpace);
  }
}

TEST_F(CollectiveOpsTestE2E, OptimizedSubByteAllGatherOnDim0OutputIsCorrect) {
  constexpr int kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  ASSERT_OK_AND_ASSIGN(auto unoptimized_module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m, replica_count=2

    e {
      a = s4[2,4]{1,0:E(4)} constant({{0,1,2,3},{4,5,5,4}})
      b = s4[4,4]{1,0:E(4)} all-gather(a), dimensions={0}
    })",
                                                    kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(unoptimized_module)));

  const HloModule* module = execution_result.optimized_module;
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Bitcast(m::AllGather().WithShape(S8, {4, 2}))));

  const Literal expected_result =
      LiteralUtil::CreateR2<s4>({{s4(0), s4(1), s4(2), s4(3)},
                                 {s4(4), s4(5), s4(5), s4(4)},
                                 {s4(0), s4(1), s4(2), s4(3)},
                                 {s4(4), s4(5), s4(5), s4(4)}});

  const std::vector<Literal>& result = execution_result.results;
  ASSERT_EQ(result.size(), kNumReplicas);
  for (int i = 0; i < kNumReplicas; ++i) {
    EXPECT_TRUE(LiteralTestUtil::Equal(expected_result, result[i]))
        << "Results differ at replica " << i;
  }
}

TEST_F(CollectiveOpsTestE2E, OptimizedSubByteAllGatherOnDim1OutputIsCorrect) {
  constexpr int kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "Test requires at least " << kNumReplicas << " devices ("
      << device_count() << " available)";

  ASSERT_OK_AND_ASSIGN(auto unoptimized_module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m, replica_count=2

    e {
      a = s4[4,2]{1,0:E(4)} constant({{0,1},{2,3},{4,5},{5,4}})
      b = s4[4,4]{1,0:E(4)} all-gather(a), dimensions={1}
    })",
                                                    kNumReplicas));

  ASSERT_OK_AND_ASSIGN(ExecutionResult execution_result,
                       ExecuteReplicated(std::move(unoptimized_module)));

  const HloModule* module = execution_result.optimized_module;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      root,
      GmockMatch(m::Fusion(m::Bitcast(m::AllGather().WithShape(S8, {2, 4})))));
  EXPECT_THAT(root->fused_expression_root(),
              GmockMatch(m::Transpose(m::Parameter())));

  const Literal expected_result =
      LiteralUtil::CreateR2<s4>({{s4(0), s4(1), s4(0), s4(1)},
                                 {s4(2), s4(3), s4(2), s4(3)},
                                 {s4(4), s4(5), s4(4), s4(5)},
                                 {s4(5), s4(4), s4(5), s4(4)}});

  const std::vector<Literal>& result = execution_result.results;
  ASSERT_EQ(result.size(), kNumReplicas);
  for (int i = 0; i < kNumReplicas; ++i) {
    EXPECT_TRUE(LiteralTestUtil::Equal(expected_result, result[i]))
        << "Results differ at replica " << i;
  }
}

TEST_F(CollectiveOpsTestE2E, AllGatherOnChangedDimensionIsCorrect) {
  const int64_t kNumReplicas = 2;
  ASSERT_GE(device_count(), kNumReplicas)
      << "The test requires at least " << kNumReplicas << " devices";

  ASSERT_OK_AND_ASSIGN(auto unoptimized_module,
                       ParseAndReturnVerifiedModule(R"(
  HloModule m, replica_count=2
  e {
    a = u32[2,2,3] constant({{{0,1,2},{3,4,5}},{{6,7,8},{9,10,11}}})
    g = u32[2,4,3] all-gather(a), dimensions={1}
  })",
                                                    kNumReplicas));
  ASSERT_OK_AND_ASSIGN(auto executable,
                       CreateExecutable(std::move(unoptimized_module),
                                        /*run_hlo_passes=*/true));
  ASSERT_OK_AND_ASSIGN(const HloModule* module,
                       test_runner().HloModuleFromWrapped(executable.get()));
  const HloInstruction* root = module->entry_computation()->root_instruction();

  EXPECT_THAT(root, GmockMatch(m::Fusion(
                        m::Bitcast(m::AllGather(m::Bitcast(m::Constant()))))));
  EXPECT_THAT(root->fused_expression_root(),
              GmockMatch(m::Transpose(m::Parameter())));

  ASSERT_OK_AND_ASSIGN(std::vector<Literal> results,
                       ExecuteReplicated(executable.get(), {{}, {}}));
  ASSERT_EQ(results.size(), kNumReplicas);
  Literal expected = LiteralUtil::CreateR3<uint32_t>(
      {{{0, 1, 2}, {3, 4, 5}, {0, 1, 2}, {3, 4, 5}},
       {{6, 7, 8}, {9, 10, 11}, {6, 7, 8}, {9, 10, 11}}});
  for (const Literal& result : results) {
    EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
  }
}

TEST_F(CollectiveOpsTestE2E, MultipleModuleDifferentDeviceGroupsShouldRun) {
  const absl::string_view kModuleStr_1 = R"(
  HloModule test

  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY test_computation {
    param_0 = f32[8] parameter(0)
    ROOT all-reduce = f32[8] all-reduce(param_0), to_apply=apply_op, replica_groups={{0,1}}
  }
  )";
  const absl::string_view kModuleStr_2 = R"(
  HloModule test

  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY test_computation {
    param_0 = f32[8] parameter(0)
    all-reduce.1 = f32[8] all-reduce(param_0), to_apply=apply_op, replica_groups={{0,1}, {2,3}}
    all-reduce.2 = f32[8] all-reduce(all-reduce.1), to_apply=apply_op, replica_groups={{0,1}, {2,3}}
    all-reduce.3 = f32[8] all-reduce(all-reduce.2), to_apply=apply_op, replica_groups={{0,1}, {2,3}}
    ROOT all-reduce.4 = f32[8] all-reduce(all-reduce.3), to_apply=apply_op, replica_groups={{0,1,2,3}}
  }
  )";

  const int64_t kNumReplicas_1 = 2;
  const int64_t kNumReplicas_2 = 4;
  if (device_count() < kNumReplicas_2) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas_2 << " devices ("
                 << device_count() << " available)";
  }

  HloModuleConfig config_1 =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas_1);
  HloModuleConfig config_2 =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas_2);

  ASSERT_OK_AND_ASSIGN(auto module_1,
                       ParseAndReturnVerifiedModule(kModuleStr_1, config_1));

  ASSERT_OK_AND_ASSIGN(auto module_2,
                       ParseAndReturnVerifiedModule(kModuleStr_2, config_2));

  int64_t num_elements_1 = ShapeUtil::ElementsIn(
      module_1->entry_computation()->parameter_instructions()[0]->shape());

  int64_t num_elements_2 = ShapeUtil::ElementsIn(
      module_2->entry_computation()->parameter_instructions()[0]->shape());

  Array<float> input1_1({num_elements_1}), input1_2({num_elements_1});
  input1_1.FillRandom(1.0f, 10.0f, /*seed=*/0);
  input1_2.FillRandom(1.0f, 10.0f, /*seed=*/1);

  Literal input_literal1_1 = LiteralUtil::CreateFromArray(input1_1);
  Literal input_literal1_2 = LiteralUtil::CreateFromArray(input1_2);

  ASSERT_OK_AND_ASSIGN(
      ExecutionResult execution_result_1,
      ExecuteReplicated(std::move(module_1),
                        std::vector<std::vector<Literal*>>{
                            {&input_literal1_1}, {&input_literal1_2}}));

  Array<float> input2_1({num_elements_2}), input2_2({num_elements_2}),
      input2_3({num_elements_2}), input2_4({num_elements_2});
  input2_1.FillRandom(1.0f, 10.0f, /*seed=*/0);
  input2_2.FillRandom(1.0f, 10.0f, /*seed=*/1);
  input2_3.FillRandom(1.0f, 10.0f, /*seed=*/2);
  input2_4.FillRandom(1.0f, 10.0f, /*seed=*/3);

  Literal input_literal2_1 = LiteralUtil::CreateFromArray(input2_1);
  Literal input_literal2_2 = LiteralUtil::CreateFromArray(input2_2);
  Literal input_literal2_3 = LiteralUtil::CreateFromArray(input2_3);
  Literal input_literal2_4 = LiteralUtil::CreateFromArray(input2_4);

  ASSERT_OK_AND_ASSIGN(
      ExecutionResult execution_result_2,
      ExecuteReplicated(std::move(module_2), std::vector<std::vector<Literal*>>{
                                                 {&input_literal2_1},
                                                 {&input_literal2_2},
                                                 {&input_literal2_3},
                                                 {&input_literal2_4}}));
}

TEST_F(CollectiveOpsTestE2E, CustomCollectiveCallShouldRun) {
  const absl::string_view kModuleStr_1 = R"(
  HloModule test

  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }
  sub {
    lhs = f32[4] parameter(0)
    rhs = f32[4] parameter(1)
    ROOT sub = f32[4] subtract(lhs, rhs)
  }
  ENTRY test_computation {
    param_0 = f32[4] parameter(0)
    all-reduce = f32[4] all-reduce(param_0), to_apply=apply_op, replica_groups={{0,1}}
    call1 = f32[4] call(param_0, param_0), to_apply=sub, frontend_attributes={_xla_stream_annotation="collective", inlineable="false"}
    ROOT add =  f32[4] add(call1, all-reduce)
  }
  )";

  const int64_t kNumReplicas_1 = 2;
  if (device_count() < kNumReplicas_1) {
    GTEST_SKIP() << "Test requires at least " << kNumReplicas_1 << " devices ("
                 << device_count() << " available)";
  }

  HloModuleConfig config_1 =
      GetModuleConfigForTest(/*replica_count=*/kNumReplicas_1);

  ASSERT_OK_AND_ASSIGN(auto module_1,
                       ParseAndReturnVerifiedModule(kModuleStr_1, config_1));

  int64_t num_elements_1 = ShapeUtil::ElementsIn(
      module_1->entry_computation()->parameter_instructions()[0]->shape());

  Array<float> input1_1({num_elements_1}), input1_2({num_elements_1});
  input1_1.Fill(1.0f);
  input1_2.Fill(1.0f);

  Literal input_literal1_1 = LiteralUtil::CreateFromArray(input1_1);
  Literal input_literal1_2 = LiteralUtil::CreateFromArray(input1_2);

  ASSERT_OK_AND_ASSIGN(
      ExecutionResult execution_result_1,
      ExecuteReplicated(std::move(module_1),
                        std::vector<std::vector<Literal*>>{
                            {&input_literal1_1}, {&input_literal1_2}}));
  Literal expected = LiteralUtil::CreateR1<float>({2, 2, 2, 2});
  for (const Literal& result : execution_result_1.results) {
    EXPECT_TRUE(LiteralTestUtil::Equal(expected, result));
  }
}

class SymmetricBufferCollectiveOpsTest : public CollectiveOpsTestE2E {
 public:
  SymmetricBufferCollectiveOpsTest()
      : CollectiveOpsTestE2E(/*memory_size=*/128 * kMB,
                             /*collectives_memory_size=*/64 * kMB) {}

  void SetUp() override {
    CollectiveOpsTestE2E::SetUp();
    if (!IsHopperAndHigher()) {
      GTEST_SKIP() << "Test requires Hopper or higher";
    }
  }

  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions options = CollectiveOpsTestE2E::GetDebugOptionsForTest();
    options.set_xla_gpu_enable_nccl_user_buffers(true);
    auto* filter =
        options.add_xla_enable_nccl_symmetric_buffers_for_collectives();
    filter->set_collective(DebugOptions::ALLCOLLECTIVES);
    return options;
  }
};

TEST_F(SymmetricBufferCollectiveOpsTest, AllReduceWithSymmetricBuffers) {
  absl::string_view hlo_string = R"(
HloModule AllReduceSymmetric, entry_computation_layout={(f32[128]{0})->f32[128]{0}}, replica_count=2
apply_op {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT apply_op = f32[] add(x, y)
}
ENTRY main {
  input = f32[128]{0} parameter(0)
  ROOT all-reduce-start = f32[128]{0} all-reduce(input), to_apply=apply_op, replica_groups={{0,1}}
})";

  const int64_t kNumReplicas = 2;
  const int64_t kNumPartitions = 1;
  if (device_count() < kNumReplicas * kNumPartitions) {
    GTEST_SKIP() << "Test requires " << kNumReplicas * kNumPartitions
                 << " devices (" << device_count() << " available)";
  }

  HloModuleConfig config = GetModuleConfigForTest(kNumReplicas, kNumPartitions);
  config.set_debug_options(GetDebugOptionsForTest());

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, config));

  auto input = LiteralUtil::CreateR1<float>(std::vector<float>(128, 1.0f));
  std::vector<Literal*> args = {&input};
  std::vector<std::vector<Literal*>> replica_args(kNumReplicas, args);
  ASSERT_OK_AND_ASSIGN(ExecutionResult result,
                       ExecuteReplicated(std::move(module), replica_args));

  for (const auto& literal : result.results) {
    EXPECT_TRUE(LiteralTestUtil::Near(
        LiteralUtil::CreateR1<float>(std::vector<float>(128, 2.0f)), literal,
        ErrorSpec(1e-4)));
  }
}

TEST_F(SymmetricBufferCollectiveOpsTest, FlagSelectsEachCollectiveKind) {
  absl::string_view hlo_string = R"hlo(
HloModule test
add {
  x = u32[] parameter(0)
  y = u32[] parameter(1)
  ROOT add = u32[] add(x, y)
}
ENTRY main {
  id = u32[] replica-id()
  ten = u32[] constant(10)
  id10 = u32[] add(id, ten)
  data = u32[2] broadcast(id), dimensions={}
  data10 = u32[2] broadcast(id10), dimensions={}
  ar = u32[2] all-reduce(data), replica_groups={{0,1}}, to_apply=add
  ag = u32[4] all-gather(data), replica_groups={{0,1}}, dimensions={0}
  rs = u32[1] reduce-scatter(data), replica_groups={}, dimensions={0}, to_apply=add
  a2a = u32[2] all-to-all(data), dimensions={0}
  permute = (u32[2], u32[2]) collective-permute(data, data10), source_target_pairs={{1,0},{0,1}}
  permute0 = u32[2] get-tuple-element(permute), index=0
  permute1 = u32[2] get-tuple-element(permute), index=1
  ROOT out = u32[13] concatenate(ar, ag, rs, a2a, permute0, permute1), dimensions={0}
}
)hlo";

  const int64_t kNumReplicas = 2;
  if (device_count() < kNumReplicas) {
    GTEST_SKIP() << "Test requires " << kNumReplicas << " devices ("
                 << device_count() << " available)";
  }

  DebugOptions options = CollectiveOpsTestE2E::GetDebugOptionsForTest();
  std::vector<tsl::Flag> flags;
  MakeDebugOptionsFlags(&flags, &options);
  std::vector<std::string> args = {
      "--xla_gpu_use_symmetric_memory_for_collectives=all",
      "--xla_gpu_temp_buffer_use_collective_color=false"};
  ASSERT_TRUE(tsl::Flags::Parse(args, flags));
  HloModuleConfig config = GetModuleConfigForTest(kNumReplicas);
  config.set_debug_options(options);

  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(hlo_string, config));
  ASSERT_OK_AND_ASSIGN(ExecutionResult result,
                       ExecuteReplicated(std::move(module)));

  LiteralTestUtil::ExpectR1Equal<uint32_t>(
      {1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 11, 11}, result.results[0]);
  LiteralTestUtil::ExpectR1Equal<uint32_t>(
      {1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 10, 10}, result.results[1]);

  int collectives = 0;
  for (const HloComputation* computation :
       result.optimized_module->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      switch (instruction->opcode()) {
        case HloOpcode::kAllReduce:
        case HloOpcode::kAllReduceStart:
        case HloOpcode::kAllGather:
        case HloOpcode::kAllGatherStart:
        case HloOpcode::kReduceScatter:
        case HloOpcode::kAllToAll:
        case HloOpcode::kCollectivePermute:
        case HloOpcode::kCollectivePermuteStart:
          ++collectives;
          ShapeUtil::ForEachSubshape(
              instruction->shape(),
              [&](const Shape& subshape, const ShapeIndex&) {
                if (subshape.IsArray()) {
                  EXPECT_EQ(subshape.layout().memory_space(),
                            Layout::kCollectiveMemorySpace)
                      << instruction->ToString();
                }
              });
          break;
        default:
          break;
      }
    }
  }
  EXPECT_EQ(collectives, 5);
}

class CommandBufferRecordCounter : public absl::LogSink {
 public:
  void Send(const absl::LogEntry& entry) override {
    if (absl::StrContains(entry.text_message(),
                          "Abandon previously acquired clique")) {
      abandon_count_.fetch_add(1, std::memory_order_relaxed);
    }
    if (absl::StrContains(entry.text_message(),
                          "Initialized command buffer on device #")) {
      record_count_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  int64_t abandon_count() const {
    return abandon_count_.load(std::memory_order_relaxed);
  }

  int64_t record_count() const {
    return record_count_.load(std::memory_order_relaxed);
  }

  void Reset() {
    abandon_count_.store(0, std::memory_order_relaxed);
    record_count_.store(0, std::memory_order_relaxed);
  }

 private:
  std::atomic<int64_t> abandon_count_{0};
  std::atomic<int64_t> record_count_{0};
};

class CommandBufferCliqueEvictionTest : public CollectiveOpsTestE2E {
 public:
  static constexpr int64_t kNumReplicas = 4;
  static constexpr int64_t kNumPartitions = 1;

  // Sub-group module: collective over {{0,2},{1,3}} captured into a CUDA graph.
  static constexpr absl::string_view kSubHlo = R"(
HloModule SubCliqueAllReduce, replica_count=4

apply_op {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT sum = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[128]{0} parameter(0)
  ROOT ar = f32[128]{0} all-reduce(p0), replica_groups={{0,2},{1,3}}, to_apply=apply_op
}
)";

  // Trigger module: uses two independent inputs so HLO simplification preserves
  // both collectives. Acquires world clique {{0,1,2,3}} first and then
  // sub-clique {{0,2},{1,3}} in the same run so `AcquireClique` splits {{0,2}}
  // and {{1,3}} from {{0,1,2,3}}, abandoning the standalone sub-cliques and
  // evicting their previously captured command buffers.
  static constexpr absl::string_view kSplitTriggerHlo = R"(
HloModule SplitTriggerAllReduce, replica_count=4

apply_op {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT sum = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[128]{0} parameter(0)
  p1 = f32[128]{0} parameter(1)
  world = f32[128]{0} all-reduce(p0), replica_groups={{0,1,2,3}}, to_apply=apply_op
  sub = f32[128]{0} all-reduce(p1), replica_groups={{0,2},{1,3}}, to_apply=apply_op
  ROOT out = f32[128]{0} add(world, sub)
}
)";

  CommandBufferCliqueEvictionTest()
      : CollectiveOpsTestE2E(/*memory_size=*/128 * kMB,
                             /*collectives_memory_size=*/64 * kMB) {}

  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions options = CollectiveOpsTestE2E::GetDebugOptionsForTest();
    options.clear_xla_gpu_enable_command_buffer();
    options.add_xla_gpu_enable_command_buffer(DebugOptions::FUSION);
    options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES);
    options.add_xla_gpu_enable_command_buffer(DebugOptions::COLLECTIVES_KERNEL);
    options.clear_xla_gpu_experimental_use_collective_kernels();
    options.set_xla_gpu_graph_min_graph_size(1);
    options.set_xla_gpu_enable_nccl_comm_splitting(true);
    return options;
  }

 protected:
  void SetUp() override {
    CollectiveOpsTestE2E::SetUp();
    if (device_count() < kNumReplicas * kNumPartitions) {
      GTEST_SKIP() << "Test requires " << kNumReplicas * kNumPartitions
                   << " devices (" << device_count() << " available)";
    }

    prev_cb_vlog_ = absl::SetVLogLevel("command_buffer_thunk", 3);
    prev_cliques_vlog_ = absl::SetVLogLevel("gpu_cliques", 3);
    absl::AddLogSink(&counter_);
    log_sink_added_ = true;

    std::vector<Literal*> sub_args = {&input0_};
    sub_replica_args_ =
        std::vector<std::vector<Literal*>>(kNumReplicas, sub_args);
    std::vector<Literal*> trigger_args = {&input0_, &input1_};
    trigger_replica_args_ =
        std::vector<std::vector<Literal*>>(kNumReplicas, trigger_args);
  }

  void TearDown() override {
    if (log_sink_added_) {
      absl::RemoveLogSink(&counter_);
      absl::SetVLogLevel("gpu_cliques", prev_cliques_vlog_);
      absl::SetVLogLevel("command_buffer_thunk", prev_cb_vlog_);
    }
    CollectiveOpsTestE2E::TearDown();
  }

  absl::StatusOr<std::unique_ptr<OpaqueExecutable>> CreateSubExecutable(
      bool enable_command_buffers = true) {
    HloModuleConfig config =
        GetModuleConfigForTest(kNumReplicas, kNumPartitions);
    DebugOptions options = GetDebugOptionsForTest();
    if (!enable_command_buffers) {
      options.clear_xla_gpu_enable_command_buffer();
    }
    config.set_debug_options(options);
    auto module = ParseAndReturnVerifiedModule(kSubHlo, config);
    if (!module.ok()) {
      return module.status();
    }
    return CreateExecutable(std::move(*module), /*run_hlo_passes=*/true);
  }

  absl::StatusOr<std::unique_ptr<OpaqueExecutable>>
  CreateSplitTriggerExecutable() {
    HloModuleConfig config =
        GetModuleConfigForTest(kNumReplicas, kNumPartitions);
    DebugOptions options = GetDebugOptionsForTest();
    options.clear_xla_gpu_enable_command_buffer();
    config.set_debug_options(options);
    auto module = ParseAndReturnVerifiedModule(kSplitTriggerHlo, config);
    if (!module.ok()) {
      return module.status();
    }
    return CreateExecutable(std::move(*module), /*run_hlo_passes=*/true);
  }

  void VerifyResults(absl::Span<const Literal> results,
                     const Literal& expected) {
    ASSERT_EQ(results.size(), kNumReplicas);
    for (const Literal& r : results) {
      EXPECT_TRUE(LiteralTestUtil::Equal(expected, r));
    }
  }

  CommandBufferRecordCounter counter_;
  bool log_sink_added_ = false;
  int prev_cb_vlog_ = 0;
  int prev_cliques_vlog_ = 0;
  Literal input0_ = LiteralUtil::CreateR1<float>(std::vector<float>(128, 1.0f));
  Literal input1_ = LiteralUtil::CreateR1<float>(std::vector<float>(128, 2.0f));
  Literal expected_sub_ =
      LiteralUtil::CreateR1<float>(std::vector<float>(128, 2.0f));
  Literal expected_trigger_ =
      LiteralUtil::CreateR1<float>(std::vector<float>(128, 8.0f));
  std::vector<std::vector<Literal*>> sub_replica_args_;
  std::vector<std::vector<Literal*>> trigger_replica_args_;
};

TEST_F(CommandBufferCliqueEvictionTest,
       RecapturesCommandBufferAfterPreexistingCliqueSplit4Gpu) {
  // Step 0: Create standalone cliques {{0,2}} and {{1,3}} with a
  // non-command-buffer executable *before* `sub_exec` (and its
  // `CommandBufferThunk`) exist.
  ASSERT_OK_AND_ASSIGN(auto eager_sub_exec,
                       CreateSubExecutable(/*enable_command_buffers=*/false));
  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> preexisting_clique_results,
      ExecuteReplicated(eager_sub_exec.get(), sub_replica_args_,
                        /*run_hlo_passes=*/true));
  VerifyResults(preexisting_clique_results, expected_sub_);

  // Step 1: Instantiate executables, warm up `sub_exec` (iteration 1), and
  // record initial command buffers across all 4 GPUs on standalone cliques
  // {{0,2}} and {{1,3}} (iteration 2).
  ASSERT_OK_AND_ASSIGN(auto sub_exec, CreateSubExecutable());
  ASSERT_OK_AND_ASSIGN(auto split_trigger_exec, CreateSplitTriggerExecutable());

  ASSERT_OK_AND_ASSIGN(std::vector<Literal> warmup_results,
                       ExecuteReplicated(sub_exec.get(), sub_replica_args_,
                                         /*run_hlo_passes=*/true));
  VerifyResults(warmup_results, expected_sub_);

  counter_.Reset();
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> initial_capture_results,
                       ExecuteReplicated(sub_exec.get(), sub_replica_args_,
                                         /*run_hlo_passes=*/true));
  VerifyResults(initial_capture_results, expected_sub_);
  EXPECT_EQ(counter_.record_count(), kNumReplicas);

  // Step 2: Execute `split_trigger_exec` to acquire world super-clique
  // {{0,1,2,3}} and split {{0,2}} and {{1,3}} from it, abandoning the two
  // standalone sub-cliques and destroying the tied command buffers on all
  // 4 devices before `ncclCommDestroy`.
  counter_.Reset();
  ASSERT_OK_AND_ASSIGN(
      std::vector<Literal> trigger_results,
      ExecuteReplicated(split_trigger_exec.get(), trigger_replica_args_,
                        /*run_hlo_passes=*/true));
  VerifyResults(trigger_results, expected_trigger_);
  EXPECT_EQ(counter_.abandon_count(), 2);

  // Step 3: Re-executing `sub_exec` on the split child communicators runs one
  // warmup iteration and re-captures fresh command buffers on all 4 devices
  // on the following iteration.
  counter_.Reset();
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> post_split_warmup_results,
                       ExecuteReplicated(sub_exec.get(), sub_replica_args_,
                                         /*run_hlo_passes=*/true));
  VerifyResults(post_split_warmup_results, expected_sub_);
  EXPECT_EQ(counter_.record_count(), 0);

  counter_.Reset();
  ASSERT_OK_AND_ASSIGN(std::vector<Literal> recaptured_results,
                       ExecuteReplicated(sub_exec.get(), sub_replica_args_,
                                         /*run_hlo_passes=*/true));
  VerifyResults(recaptured_results, expected_sub_);
  EXPECT_EQ(counter_.record_count(), kNumReplicas);
}

}  // namespace
}  // namespace xla
