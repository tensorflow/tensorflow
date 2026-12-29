/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/hlo/transforms/simplifiers/hlo_rematerialization.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/simplifiers/hlo_memory_scheduler.h"
#include "xla/hlo/transforms/simplifiers/hlo_rematerialization_data_structures.h"
#include "xla/hlo/transforms/simplifiers/hlo_rematerialization_test_utils.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/layout.h"
#include "xla/service/buffer_value.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

namespace op = xla::testing::opcode_matchers;

using ::absl_testing::IsOkAndHolds;
using ::testing::_;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::Key;
using ::testing::Not;
using ::testing::Pair;
using ::testing::Property;
using ::testing::StartsWith;
using ::testing::StrEq;
using ::testing::UnorderedElementsAre;

class AsyncRematerializationTest : public RematerializationTestBase {
 protected:
  absl::StatusOr<bool> RunHloRematerialization(
      int64_t memory_limit_bytes, HloModule* module,
      const absl::flat_hash_map<HloComputation*, int64_t>&
          async_computation_parallelism,
      int64_t min_remat_size = 0) {
    TF_EXPECT_OK(verifier().Run(module).status());
    if (!module->has_schedule()) {
      HloMemoryScheduler scheduler(&alias_info_, [](const BufferValue& buffer) {
        return ByteSizeOf(buffer.shape());
      });
      TF_EXPECT_OK(scheduler.Run(module).status());
    }
    HloRematerialization::RematerializationModeConfig config(
        /*recompute=*/true, /*compress=*/true, /*host_offload=*/false);
    auto shape_size_func = [](const Shape& shape) { return ByteSizeOf(shape); };
    HloCostAnalysis cost_analysis(shape_size_func);
    HloRematerialization::Options options(
        cost_analysis, config, memory_limit_bytes,
        /*block_size_limit=*/1, /*block_rematerialization_factor=*/1,
        min_remat_size, /*compact_shape_function=*/nullptr,
        /*host_memory_offload_config=*/std::nullopt,
        /*async_computation_parallelism=*/async_computation_parallelism);
    HloRematerialization::RematerializationSizes sizes;
    HloRematerialization remat(options, sizes);
    return remat.Run(module, {HloInstruction::kMainExecutionThread});
  }

  static constexpr int64_t kNumParallelThreads = 16;
};

TEST_F(AsyncRematerializationTest, AsyncComputation) {
  constexpr absl::string_view hlo = R"(
HloModule async, is_scheduled=true

%offload_computation {
  %param = f32[1]{0} parameter(0)
  %reshape = f32[] reshape(f32[1]{0} %param)
  %broadcast = f32[1024]{0} broadcast(f32[] %reshape), dimensions={}
  %negate = f32[1024]{0} negate(f32[1024]{0} %broadcast)
  %concatenate = f32[2048]{0} concatenate(f32[1024]{0} %negate, f32[1024]{0} %negate), dimensions={0}
  %slice = f32[1]{0} slice(f32[2048]{0} %concatenate), slice={[0:1]}
  %concatenate.1 = f32[1025]{0} concatenate(f32[1024]{0} %broadcast, f32[1]{0} %slice), dimensions={0}
  ROOT %slice.1 = f32[1]{0} slice(f32[1025]{0} %concatenate.1), slice={[0:1]}
}

%main_computation {
  %param = f32[1]{0} parameter(0)
  %reshape = f32[] reshape(f32[1]{0} %param)
  %broadcast = f32[1024]{0} broadcast(f32[] %reshape), dimensions={}
  %negate = f32[1024]{0} negate(f32[1024]{0} %broadcast)
  %concatenate = f32[2048]{0} concatenate(f32[1024]{0} %negate, f32[1024]{0} %negate), dimensions={0}
  %slice = f32[1]{0} slice(f32[2048]{0} %concatenate), slice={[0:1]}
  %concatenate.1 = f32[1025]{0} concatenate(f32[1024]{0} %broadcast, f32[1]{0} %slice), dimensions={0}
  ROOT %slice.1 = f32[1]{0} slice(f32[1025]{0} %concatenate.1), slice={[0:1]}
}

ENTRY %main {
  %param = f32[1]{0} parameter(0)
  %call-start = ((f32[1]{0}), f32[1]{0}, s32[]) call-start(f32[1]{0} %param), to_apply=%offload_computation, async_execution_thread="offload"
  %call-done = f32[1]{0} call-done(((f32[1]{0}), f32[1]{0}, s32[]) %call-start)
  ROOT %call = f32[1]{0} call(f32[1]{0} %call-done), to_apply=%main_computation
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));

  HloInstruction* call_start = FindInstruction(module.get(), "call-start");
  // Computation requires 16KB without rematerialization, but uses only 12KB
  // with rematerialization so pick a memory limit between these values (14KB).
  // Asynchronous computation will run on 16 devices and we do not rematerialize
  // it, so it will reserve 16 * 16Kb from the memory limit.
  TF_ASSERT_OK_AND_ASSIGN(
      bool changed,
      RunHloRematerialization(
          /*memory_limit_bytes=*/kNumParallelThreads * 16 * 1024 + 14 * 1024,
          module.get(),
          {{call_start->async_wrapped_computation(), kNumParallelThreads}}));
  EXPECT_TRUE(changed);
}

// Inherits methods to create rematerializable computations. See
// RematerializationTestBase for more.
class RecomputeAndCompressHloRematerializationTest
    : public RematerializationTestBase {
 protected:
  absl::StatusOr<bool> RunHloRematerialization(
      int64_t memory_limit_bytes, HloModule* module, int64_t min_remat_size = 0,
      HloRematerialization::RematAlgorithm remat_algorithm =
          HloRematerialization::RematAlgorithm::kAlwaysRemat,
      int block_size_limit = 1,
      absl::AnyInvocable<absl::Status(HloInstruction*, HloInstruction*)>
          on_rematerialized = nullptr,
      HloRematerialization::RematerializationSizes* sizes = nullptr,
      const AliasInfo* alias_info = nullptr,
      const absl::flat_hash_set<absl::string_view>& execution_threads = {},
      bool remat_recomputed_instructions = false) {
    TF_EXPECT_OK(verifier().Run(module).status());
    if (!module->has_schedule()) {
      HloMemoryScheduler scheduler(&alias_info_, [](const BufferValue& buffer) {
        return ByteSizeOf(buffer.shape());
      });
      TF_EXPECT_OK(scheduler.Run(module).status());
    }

    // First, get a set of instruction names before running remat.
    for (const HloComputation* computation : module->computations()) {
      before_computation_names_.insert(computation->name());
      for (const HloInstruction* instruction : computation->instructions()) {
        before_instruction_names_.insert(instruction->name());
      }
    }

    // Run remat.
    HloRematerialization::RematerializationModeConfig config(
        /*recompute=*/true, /*compress=*/true, /*host_offload=*/false);
    auto shape_size_func = [](const Shape& shape) { return ByteSizeOf(shape); };
    HloCostAnalysis cost_analysis(shape_size_func);
    HloRematerialization::Options options(
        cost_analysis, config, memory_limit_bytes, block_size_limit,
        /*block_rematerialization_factor=*/1, min_remat_size,
        /*compact_shape_function=*/nullptr,
        /*host_memory_offload_config=*/std::nullopt,
        /*async_computation_parallelism=*/{},
        /*remat_algorithm=*/remat_algorithm);
    options.alias_info = alias_info;
    options.remat_recomputed_instructions = remat_recomputed_instructions;
    HloRematerialization::RematerializationSizes sizes_local;
    HloRematerialization::RematerializationSizes& sizes_ref =
        sizes != nullptr ? *sizes : sizes_local;
    HloRematerialization remat(options, sizes_ref,
                               std::move(on_rematerialized));
    absl::StatusOr<bool> result = remat.Run(module, execution_threads);

    // Finally, get a set of instruction names after running remat.
    for (const HloComputation* computation : module->computations()) {
      if (!before_computation_names_.contains(computation->name())) {
        // This computation was cloned by remat. Skip.
        continue;
      }
      for (const HloInstruction* instruction : computation->instructions()) {
        after_instruction_names_.insert(instruction->name());
      }
    }

    return result;
  }

  void CheckForRematInInstructionNames(absl::string_view test_case_name) {
    constexpr const absl::string_view kRematInstructionNameMustContain =
        ".remat";
    for (const auto& instruction_name : after_instruction_names_) {
      if (!before_instruction_names_.contains(instruction_name)) {
        // This is a newly inserted instruction by remat, check that it contains
        // the target name.
        EXPECT_TRUE(absl::StrContains(instruction_name,
                                      kRematInstructionNameMustContain))
            << "[" << test_case_name << "] Instruction \"" << instruction_name
            << "\" must contain \"" << kRematInstructionNameMustContain << "\"";
      }
    }
  }

 private:
  absl::flat_hash_set<absl::string_view> before_computation_names_;
  absl::flat_hash_set<absl::string_view> before_instruction_names_;
  absl::flat_hash_set<absl::string_view> after_instruction_names_;
};

// Test rematerialization of a single computation produced by
// MakeRematerializableComputation.
TEST_F(RecomputeAndCompressHloRematerializationTest, SingleComputation) {
  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputation(MakeRematerializableComputation());

  // Find and save the original broadcast instruction which should be
  // rematerialized.
  const HloInstruction* slice = computation->root_instruction();
  ASSERT_THAT(slice, op::Slice(op::Concatenate(op::Broadcast(_), _)));
  const HloInstruction* concat = slice->operand(0);
  const HloInstruction* bcast = concat->operand(0);

  // Computation requires 16KB without rematerialization, but uses only 12KB
  // with rematerialization so pick a memory limit between these values (14KB).
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/14 * 1024, module.get()));
  EXPECT_TRUE(changed);

  // Root should not have changed.
  EXPECT_EQ(computation->root_instruction(), slice);

  // The broadcast should have been rematerialized.
  const HloInstruction* remat_bcast = concat->operand(0);
  EXPECT_THAT(remat_bcast, op::Broadcast(::testing::Ne(bcast)));

  // The rematerialized broadcast should be immediate before the concat in the
  // sequence.
  EXPECT_EQ(module->schedule()
                .sequence(computation)
                .instructions()[computation->instruction_count() - 2],
            concat);
  EXPECT_EQ(module->schedule()
                .sequence(computation)
                .instructions()[computation->instruction_count() - 3],
            remat_bcast);
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

// Test rematerialization of a single computation that contains nodes that
// doesn't contain node worth using remat.
TEST_F(RecomputeAndCompressHloRematerializationTest,
       SingleComputationNoWorthRemat) {
  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputation(MakeRematerializableComputation());

  // Find and save the original broadcast instruction which should be
  // rematerialized.
  const HloInstruction* slice = computation->root_instruction();
  ASSERT_THAT(slice, op::Slice(op::Concatenate(op::Broadcast(_), _)));

  // Set the minimum remat size to 14KiB, meaning no nodes should be remat.
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/14 * 1024, module.get(),
                              /*min_remat_size=*/14 * 1024));
  EXPECT_FALSE(changed);
}

// Test rematerialization of a single computation produced by
// MakeRematerializableComputation but with a sufficiently high memory limit
// such that no instructions are rematerialized.
TEST_F(RecomputeAndCompressHloRematerializationTest,
       SingleComputationNoRematerialization) {
  auto module = CreateNewVerifiedModule();
  HloComputation* computation =
      module->AddEntryComputation(MakeRematerializableComputation());

  EXPECT_EQ(computation->instruction_count(), 8);

  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/20 * 1024, module.get()));

  // No instructions should have been materialized.
  EXPECT_FALSE(changed);
  EXPECT_EQ(computation->instruction_count(), 8);
}

// Test rematerialization of a computation which calls another computation via a
// while. Both the entry computation and while body computation can have memory
// usage reduced via rematerialization however the memory limit is set such that
// only one computation needs to have an instruction rematerialized. The entry
// computation should be the one chosen because rematerialization in the while
// will presumably be more expensive.
TEST_F(RecomputeAndCompressHloRematerializationTest, RematerializeAroundWhile) {
  auto module = CreateNewVerifiedModule();

  auto cond_builder = HloComputation::Builder(TestName() + ".cond");
  cond_builder.AddInstruction(
      HloInstruction::CreateParameter(0, vec1_shape_, "param"));
  cond_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));
  HloComputation* while_cond =
      module->AddEmbeddedComputation(cond_builder.Build());

  HloComputation* body_computation = module->AddEmbeddedComputation(
      MakeRematerializableComputation(/*suffix=*/".body"));
  HloComputation* entry_computation =
      module->AddEntryComputation(MakeRematerializableWhileComputation(
          while_cond, /*while_body=*/body_computation));

  EXPECT_EQ(entry_computation->instruction_count(), 7);
  EXPECT_EQ(body_computation->instruction_count(), 8);

  // The body computation uses 16KB and the entry computation uses 2KB at the
  // while so the peak memory use of the module is 18KB. Set the memory limit a
  // bit lower (17KB) to force rematerialization of the entry computation.
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/17 * 1024, module.get()));
  EXPECT_TRUE(changed);

  // Only the entry computation should have a rematerialized instruction added.
  EXPECT_EQ(entry_computation->instruction_count(), 8);
  EXPECT_EQ(body_computation->instruction_count(), 8);
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

// Test rematerialization of a computation which calls another computation via a
// while. Both the entry computation and while body computation should have
// computations rematerialized.
TEST_F(RecomputeAndCompressHloRematerializationTest,
       RematerializeEntryAndWhileBody) {
  auto module = CreateNewVerifiedModule();

  auto cond_builder = HloComputation::Builder(TestName() + ".cond");
  cond_builder.AddInstruction(
      HloInstruction::CreateParameter(0, vec1_shape_, "param"));
  cond_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));
  HloComputation* while_cond =
      module->AddEmbeddedComputation(cond_builder.Build());

  HloComputation* body_computation = module->AddEmbeddedComputation(
      MakeRematerializableComputation(/*suffix=*/".body"));
  HloComputation* entry_computation =
      module->AddEntryComputation(MakeRematerializableWhileComputation(
          while_cond, /*while_body=*/body_computation));

  EXPECT_EQ(entry_computation->instruction_count(), 7);
  EXPECT_EQ(body_computation->instruction_count(), 8);

  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/15 * 1024, module.get()));
  EXPECT_TRUE(changed);

  // Both computations should have rematerialized instructions added.
  EXPECT_EQ(entry_computation->instruction_count(), 9);
  EXPECT_EQ(body_computation->instruction_count(), 9);
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

// Test rematerialization of a doubly nested computation. All computations
// should have an instruction rematerialized.
TEST_F(RecomputeAndCompressHloRematerializationTest,
       RematerializeNestedComputations) {
  auto module = CreateNewVerifiedModule();

  auto cond_builder = HloComputation::Builder(TestName() + ".cond");
  cond_builder.AddInstruction(
      HloInstruction::CreateParameter(0, vec1_shape_, "param"));
  cond_builder.AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR0<bool>(true)));
  HloComputation* while_cond =
      module->AddEmbeddedComputation(cond_builder.Build());
  HloComputation* while_cond_copy =
      module->AddEmbeddedComputation(while_cond->Clone());

  HloComputation* inner_computation = module->AddEmbeddedComputation(
      MakeRematerializableComputation(/*suffix=*/".inner"));
  HloComputation* middle_computation =
      module->AddEmbeddedComputation(MakeRematerializableWhileComputation(
          while_cond, /*while_body=*/inner_computation,
          /*suffix=*/".middle"));
  HloComputation* entry_computation =
      module->AddEntryComputation(MakeRematerializableWhileComputation(
          while_cond_copy, /*while_body=*/middle_computation));

  EXPECT_EQ(entry_computation->instruction_count(), 7);
  EXPECT_EQ(middle_computation->instruction_count(), 7);
  EXPECT_EQ(inner_computation->instruction_count(), 8);

  // If all computations are maximally rematerialized then peak memory usage is
  // ~12K so pick something slightly larger.
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/13 * 1024, module.get()));
  EXPECT_TRUE(changed);

  // All computations should have rematerialized instructions added.
  EXPECT_EQ(entry_computation->instruction_count(), 9);
  EXPECT_EQ(middle_computation->instruction_count(), 9);
  EXPECT_EQ(inner_computation->instruction_count(), 9);
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

TEST_F(RecomputeAndCompressHloRematerializationTest, RngNotRematerialized) {
  // Test that a single rng is not rematerialized:
  //
  // Entry computation:
  //   F32[] %param = {...}
  //   F32[1024] rng = rng(param)
  //   F32[1024] tanh = tanh(rng)
  //   F32[1024] exp = exp(rng)
  //   F32[1024] add_0 = add(rng, tanh)              // LIVE: add_0 + rng +
  //                                                 //       tanh + exp
  //
  //   F32[1024] add_1 = add(rng, add(exp, add_0))   // LIVE: add_1 + add_0 +
  //                                                 //       rng + tanh + exp
  //
  //   F32[1024] add_2 = add(rng, add(tanh, add_1))  // LIVE: add_2 + add_1 +
  //                                                 //       rng + tanh + exp
  auto module = CreateNewVerifiedModule();

  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape_, "param"));
  auto rng = builder.AddInstruction(HloInstruction::CreateRng(
      vec1024_shape_, RandomDistribution::RNG_UNIFORM, {param, param}));
  auto tanh = builder.AddInstruction(
      HloInstruction::CreateUnary(vec1024_shape_, HloOpcode::kTanh, rng));
  auto exp = builder.AddInstruction(
      HloInstruction::CreateUnary(vec1024_shape_, HloOpcode::kExp, rng));
  auto add_0 = builder.AddInstruction(
      HloInstruction::CreateBinary(vec1024_shape_, HloOpcode::kAdd, rng, tanh));
  auto add_1 = builder.AddInstruction(HloInstruction::CreateBinary(
      vec1024_shape_, HloOpcode::kAdd, rng,
      builder.AddInstruction(HloInstruction::CreateBinary(
          vec1024_shape_, HloOpcode::kAdd, exp, add_0))));
  builder.AddInstruction(HloInstruction::CreateBinary(
      vec1024_shape_, HloOpcode::kAdd, rng,
      builder.AddInstruction(HloInstruction::CreateBinary(
          vec1024_shape_, HloOpcode::kAdd, tanh, add_1))));
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());

  auto count_rngs = [](const HloComputation* computation) {
    int64_t rng_count = 0;
    for (auto* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kRng) {
        ++rng_count;
      }
    }
    return rng_count;
  };
  // Before rematerialization there should be a single broadcast rng in
  // the graph.
  ASSERT_EQ(count_rngs(entry_computation), 1);
  const int64_t original_instruction_count =
      entry_computation->instruction_count();
  // Pick a memory limit some where between 24KB (initial peak memory including
  // parameter and output) and 20KB (peak memory possible with
  // rematerialization).
  TF_ASSERT_OK_AND_ASSIGN(
      bool changed,
      RunHloRematerialization(
          /*memory_limit_bytes=*/4 * ByteSizeOf(vec1024_shape_), module.get()));
  EXPECT_TRUE(changed);
  // The rng should not have been rematerialized.
  EXPECT_EQ(count_rngs(entry_computation), 1);
  // There should have been rematerialization.
  EXPECT_GT(entry_computation->instruction_count(), original_instruction_count);
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       InstructionRematerializedMultipleTimes) {
  auto module = CreateNewVerifiedModule();
  InstrRemattedMultipleTimesGraph graph =
      MakeInstrRemattedMultipleTimesComputation(module.get());

  auto count_broadcasts = [](const HloComputation* computation) {
    int64_t bcast_count = 0;
    for (auto* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kBroadcast) {
        bcast_count++;
      }
    }
    return bcast_count;
  };

  // Before rematerialization there should be a single broadcast instruction in
  // the graph.
  EXPECT_EQ(count_broadcasts(graph.entry_computation), 1);
  EXPECT_EQ(graph.entry_computation->instruction_count(), 9);

  EXPECT_EQ(graph.add_2->operand(0), graph.bcast);
  EXPECT_EQ(graph.add_3->operand(0), graph.bcast);
  EXPECT_EQ(graph.add_4->operand(0), graph.bcast);

  // Pick a memory limit some where between 24KB (initial peak memory including
  // parameter and output) and 20KB (peak memory possible with
  // rematerialization).
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/22 * 1024, module.get()));
  EXPECT_TRUE(changed);

  // The broadcast should have been rematerialized 3 times.
  EXPECT_EQ(count_broadcasts(graph.entry_computation), 4);
  EXPECT_EQ(graph.entry_computation->instruction_count(), 12);

  // The operands of add_2, add_3, and add_4 should all be rematerialized
  // broadcasts.
  EXPECT_NE(graph.add_2->operand(0), graph.bcast);
  EXPECT_THAT(graph.add_2->operand(0), op::Broadcast(graph.param));
  EXPECT_NE(graph.add_3->operand(0), graph.bcast);
  EXPECT_THAT(graph.add_3->operand(0), op::Broadcast(graph.param));
  EXPECT_NE(graph.add_4->operand(0), graph.bcast);
  EXPECT_THAT(graph.add_4->operand(0), op::Broadcast(graph.param));
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

TEST_F(RecomputeAndCompressHloRematerializationTest, CopyNotRematerialized) {
  // Test that copies are not rematerialized.
  auto module = CreateNewVerifiedModule();

  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, vec1024_shape_, "param"));

  auto copy = builder.AddInstruction(
      HloInstruction::CreateUnary(vec1024_shape_, HloOpcode::kCopy, param));

  auto negate_a_1 = builder.AddInstruction(
      HloInstruction::CreateUnary(vec1024_shape_, HloOpcode::kNegate, copy));

  auto negate_a_2 = builder.AddInstruction(HloInstruction::CreateUnary(
      vec1024_shape_, HloOpcode::kNegate, negate_a_1));

  auto negate_b_1 = builder.AddInstruction(
      HloInstruction::CreateUnary(vec1024_shape_, HloOpcode::kNegate, copy));

  auto negate_b_2 = builder.AddInstruction(HloInstruction::CreateUnary(
      vec1024_shape_, HloOpcode::kNegate, negate_b_1));

  builder.AddInstruction(HloInstruction::CreateTuple({negate_a_2, negate_b_2}));

  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());

  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/1 * 1024, module.get()));

  auto count_copies = [](const HloComputation* computation) {
    int64_t copy_count = 0;
    for (auto* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kCopy) {
        copy_count++;
      }
    }
    return copy_count;
  };
  EXPECT_TRUE(changed);

  EXPECT_EQ(count_copies(entry_computation), 1);
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

// Test rematerialization of values through bitcasts
// Its expected that the broadcast gets rematerialized
TEST_F(RecomputeAndCompressHloRematerializationTest, ThroughBitcastRemat) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

ENTRY %mycomp (param: f32[1]) -> f32[1] {
  %param = f32[1]{0} parameter(0)
  %reshape = f32[] reshape(f32[1]{0} %param)
  %broadcast = f32[1024,1]{1,0} broadcast(f32[] %reshape), dimensions={}
  %bitcast = f32[1024]{0} bitcast(f32[1024,1]{1,0} %broadcast)
  %negate = f32[1024,1]{1,0} negate(f32[1024,1]{1,0} %broadcast)
  %concatenate = f32[2048,1]{1,0} concatenate(f32[1024,1]{1,0} %negate, f32[1024,1]{1,0} %negate), dimensions={0}
  %slice = f32[1,1]{1,0} slice(f32[2048,1]{1,0} %concatenate), slice={[0:1], [0:1]}
  %bitcast.1 = f32[1]{0} bitcast(f32[1,1]{1,0} %slice)
  %concatenate.1 = f32[1025]{0} concatenate(f32[1024]{0} %bitcast, f32[1]{0} %bitcast.1), dimensions={0}
  ROOT %slice.1 = f32[1]{0} slice(f32[1025]{0} %concatenate.1), slice={[0:1]}
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  auto* computation = module->entry_computation();
  // Find and save the original broadcast instruction which should be
  // rematerialized.
  const HloInstruction* slice = computation->root_instruction();
  ASSERT_THAT(slice,
              op::Slice(op::Concatenate(op::Bitcast(op::Broadcast(_)), _)));
  const HloInstruction* concat = slice->operand(0);
  const HloInstruction* bcast = concat->operand(0)->operand(0);

  // Computation requires 16KB without rematerialization, but uses only 12KB
  // with rematerialization so pick a memory limit between these values (14KB).
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/14 * 1024, module.get()));
  EXPECT_TRUE(changed);

  // Root should not have changed.
  EXPECT_EQ(computation->root_instruction(), slice);

  // The bitcast for the rematerialized broadcast
  const HloInstruction* remat_bitcast = concat->operand(0);
  // The broadcast should have been rematerialized.
  const HloInstruction* remat_broadcast = remat_bitcast->operand(0);

  EXPECT_THAT(remat_broadcast, op::Broadcast(::testing::Ne(bcast)));

  // The rematerialized broadcast should be immediately before its bitcast
  // and the bitcast before the concatenate in the sequence.
  EXPECT_EQ(module->schedule()
                .sequence(computation)
                .instructions()[computation->instruction_count() - 2],
            concat);
  EXPECT_EQ(module->schedule()
                .sequence(computation)
                .instructions()[computation->instruction_count() - 3],
            remat_bitcast);
  EXPECT_EQ(module->schedule()
                .sequence(computation)
                .instructions()[computation->instruction_count() - 4],
            remat_broadcast);
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

// Test that the "deny list for move remats" engages when we rematerialize
// through bitcasts.
TEST_F(RecomputeAndCompressHloRematerializationTest,
       ThroughBitcastRematInfiniteLoop) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

ENTRY %mycomp (param: f32[1]) -> f32[1024] {
  %param = f32[1]{0} parameter(0)
  %reshape = f32[] reshape(f32[1]{0} %param)
  %broadcast = f32[1024,1]{1,0} broadcast(f32[] %reshape), dimensions={}
  %bitcast = f32[1024]{0} bitcast(f32[1024,1]{1,0} %broadcast)
  %broadcast2 = f32[1024,1]{1,0} broadcast(f32[] %reshape), dimensions={}
  %bitcast2 = f32[1024]{0} bitcast(f32[1024,1]{1,0} %broadcast2)
  ROOT %add = f32[1024]{0} add(f32[1024]{0} %bitcast, f32[1024]{0} %bitcast2)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  auto* computation = module->entry_computation();
  // Find and save the original broadcasts instruction which should be
  // rematerialized.
  const HloInstruction* add = computation->root_instruction();
  // Run with a low rematerialization limit that cannot be satisfied to make
  // sure that we don't get stuck in a loop trying to lower it.
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/1024, module.get()));
  ASSERT_THAT(add, op::Add(op::Bitcast(op::Broadcast(_)),
                           op::Bitcast(op::Broadcast(_))));
  EXPECT_TRUE(changed);
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

TEST_F(RecomputeAndCompressHloRematerializationTest, RematTupleShape) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

%add_mul_comp {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %x = f32[1024]{0} broadcast(f32[] %p0), dimensions={}
  %y = f32[1024]{0} broadcast(f32[] %p1), dimensions={}
  %add = f32[1024] add(%x, %y)
  %mul = f32[1024] multiply(%x, %y)
  ROOT %out = (f32[1024], f32[1024]) tuple(%add, %mul)
}

ENTRY %entry {
  %param.0 = f32[] parameter(0)
  %param.1 = f32[] parameter(1)
  %fus = (f32[1024]{0}, f32[1024]{0}) fusion(%param.0, %param.1), kind=kLoop,
    calls=%add_mul_comp
  %gte.1 = f32[1024]{0} get-tuple-element(%fus), index=0
  %add = f32[1024]{0} add(f32[1024]{0} %gte.1, f32[1024]{0} %gte.1)
  %broadcast.1 = f32[1024]{0} broadcast(f32[] %param.0), dimensions={}
  %mul = f32[1024]{0} multiply(f32[1024]{0} %add, f32[1024]{0} %broadcast.1)
  %gte.2 = f32[1024]{0} get-tuple-element(%fus), index=1
  ROOT %add.2 = f32[1024]{0} add(f32[1024]{0} %mul, f32[1024]{0} %gte.2)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  const HloComputation* computation = module->entry_computation();
  const HloInstruction* add = computation->root_instruction();
  ASSERT_THAT(add, op::Add(op::Multiply(), op::GetTupleElement(op::Fusion())));
  const HloInstruction* fusion = add->operand(0)->operand(0);
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/11 * 1024, module.get()));
  EXPECT_TRUE(changed);
  ASSERT_THAT(
      add, op::Add(op::Multiply(), AllOf(op::Fusion(), ::testing::Ne(fusion))));
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

TEST_F(RecomputeAndCompressHloRematerializationTest, RematTupleShapeDoubleUse) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

%add_mul_comp {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %x = f32[1024]{0} broadcast(f32[] %p0), dimensions={}
  %y = f32[1024]{0} broadcast(f32[] %p1), dimensions={}
  %add = f32[1024] add(%x, %y)
  %mul = f32[1024] multiply(%x, %y)
  ROOT %out = (f32[1024], f32[1024]) tuple(%add, %mul)
}

ENTRY %entry {
  %param.0 = f32[] parameter(0)
  %param.1 = f32[] parameter(1)
  %fus = (f32[1024]{0}, f32[1024]{0}) fusion(%param.0, %param.1), kind=kLoop,
    calls=%add_mul_comp
  %gte.1 = f32[1024]{0} get-tuple-element(%fus), index=0
  %add = f32[1024]{0} add(f32[1024]{0} %gte.1, f32[1024]{0} %gte.1)
  %broadcast.1 = f32[1024]{0} broadcast(f32[] %param.0), dimensions={}
  %mul = f32[1024]{0} multiply(f32[1024]{0} %add, f32[1024]{0} %broadcast.1)
  %gte.2 = f32[1024]{0} get-tuple-element(%fus), index=1
  %gte.3 = f32[1024]{0} get-tuple-element(%fus), index=0
  %add.2 = f32[1024]{0} add(f32[1024]{0} %mul, f32[1024]{0} %gte.2)
  ROOT %mul.2 = f32[1024]{0} multiply(f32[1024]{0} %add.2, f32[1024]{0} %gte.3)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  const HloComputation* computation = module->entry_computation();
  const HloInstruction* add = computation->root_instruction();
  ASSERT_THAT(add, op::Multiply(op::Add(op::Multiply(),
                                        op::GetTupleElement(op::Fusion())),
                                op::GetTupleElement(op::Fusion())));
  const HloInstruction* fusion = add->operand(0)->operand(0);
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/11 * 1024, module.get()));
  EXPECT_TRUE(changed);
  ASSERT_THAT(
      add,
      op::Multiply(
          op::Add(op::Multiply(), op::GetTupleElement(AllOf(
                                      op::Fusion(), ::testing::Ne(fusion)))),
          op::GetTupleElement(AllOf(op::Fusion(), ::testing::Ne(fusion)))));
  // Check that the rematerialized fusion is the same for both ops.
  EXPECT_EQ(add->operand(0)->operand(1)->operand(0),
            add->operand(1)->operand(0));
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       RematTupleShapeThroughBitcasts) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

%add_mul_comp {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %x = f32[1024]{0} broadcast(f32[] %p0), dimensions={}
  %y = f32[1024]{0} broadcast(f32[] %p1), dimensions={}
  %add = f32[1024] add(%x, %y)
  %mul = f32[1024] multiply(%x, %y)
  ROOT %out = (f32[1024], f32[1024]) tuple(%add, %mul)
}

ENTRY %entry {
  %param.0 = f32[] parameter(0)
  %param.1 = f32[] parameter(1)
  %fus = (f32[1024]{0}, f32[1024]{0}) fusion(%param.0, %param.1), kind=kLoop,
    calls=%add_mul_comp
  %gte.1 = f32[1024]{0} get-tuple-element(%fus), index=0
  %add = f32[1024]{0} add(f32[1024]{0} %gte.1, f32[1024]{0} %gte.1)
  %broadcast.1 = f32[1024]{0} broadcast(f32[] %param.0), dimensions={}
  %mul = f32[1024]{0} multiply(f32[1024]{0} %add, f32[1024]{0} %broadcast.1)
  %gte.2 = f32[1024]{0} get-tuple-element(%fus), index=1
  %bc.1 = f32[1024,1]{0,1} bitcast(%mul)
  %bc.2 = f32[1024,1]{0,1} bitcast(%gte.2)
  ROOT %add.2 = f32[1024,1]{0,1} add(f32[1024,1]{0,1} %bc.1,
    f32[1024,1]{0,1} %bc.2)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  const HloComputation* computation = module->entry_computation();
  const HloInstruction* add = computation->root_instruction();
  ASSERT_THAT(add, op::Add(op::Bitcast(op::Multiply()),
                           op::Bitcast(op::GetTupleElement(op::Fusion()))));
  const HloInstruction* fusion = add->operand(0)->operand(0)->operand(0);
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/11 * 1024, module.get()));
  EXPECT_TRUE(changed);
  ASSERT_THAT(add,
              op::Add(op::Bitcast(op::Multiply()),
                      op::Bitcast(AllOf(op::Fusion(), ::testing::Ne(fusion)))));
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

TEST_F(RecomputeAndCompressHloRematerializationTest, RematThroughTuple) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

%add_mul_comp {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %x = f32[1024]{0} broadcast(f32[] %p0), dimensions={}
  %y = f32[1024]{0} broadcast(f32[] %p1), dimensions={}
  %add = f32[1024] add(%x, %y)
  %mul = f32[1024] multiply(%x, %y)
  ROOT %out = (f32[1024], f32[1024]) tuple(%add, %mul)
}

ENTRY %entry {
  %param.0 = f32[] parameter(0)
  %param.1 = f32[] parameter(1)
  %fus = (f32[1024]{0}, f32[1024]{0}) fusion(%param.0, %param.1), kind=kLoop,
    calls=%add_mul_comp
  %gte.1 = f32[1024]{0} get-tuple-element(%fus), index=0
  %gte.3 = f32[1024]{0} get-tuple-element(%fus), index=1
  %add = f32[1024]{0} add(f32[1024]{0} %gte.1, f32[1024]{0} %gte.3)
  %broadcast.1 = f32[1024]{0} broadcast(f32[] %param.0), dimensions={}
  %mul = f32[1024]{0} multiply(f32[1024]{0} %add, f32[1024]{0} %broadcast.1)
  %tpl = (f32[1024]{0}, f32[1024]{0}) tuple(%gte.1, %add)
  %bc.1 = f32[1024,1]{0,1} bitcast(%mul)
  %gte.2 = f32[1024]{0} get-tuple-element(%tpl), index=0
  ROOT %add.2 = f32[1024]{0} add(f32[1024]{0} %gte.2, f32[1024]{0} %add)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  const HloComputation* computation = module->entry_computation();
  const HloInstruction* add = computation->root_instruction();
  ASSERT_THAT(add, op::Add(op::GetTupleElement(
                               op::Tuple(op::GetTupleElement(op::Fusion()), _)),
                           op::Add()));
  const HloInstruction* tuple = add->operand(0)->operand(0);
  const HloInstruction* fusion = tuple->operand(0)->operand(0);
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/11 * 1024, module.get()));
  EXPECT_TRUE(changed);
  ASSERT_THAT(add, op::Add(AllOf(op::Fusion(), ::testing::Ne(tuple),
                                 ::testing::Ne(fusion)),
                           op::Add()));
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

// Make sure when rematerializing all-gathers we increment channel_ids properly.
TEST_F(RecomputeAndCompressHloRematerializationTest, AllGatherChannelId) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

ENTRY %mycomp (param: f32[1]) -> f32[1] {
  %param = f32[1]{0} parameter(0)
  %reshape = f32[] reshape(f32[1]{0} %param)
  %broadcast = f32[256,1]{1,0} broadcast(f32[] %reshape), dimensions={}
  %ag = f32[1024,1]{1,0} all-gather(f32[256,1]{1,0} %broadcast), dimensions={0},
    channel_id=1, replica_groups={{0,1,2,3}}, use_global_device_ids=true
  %bitcast = f32[1024]{0} bitcast(f32[1024,1]{1,0} %ag)
  %negate = f32[1024,1]{1,0} negate(f32[1024,1]{1,0} %ag)
  %concatenate = f32[2048,1]{1,0} concatenate(f32[1024,1]{1,0} %negate,
    f32[1024,1]{1,0} %negate), dimensions={0}
  %slice = f32[1,1]{1,0} slice(f32[2048,1]{1,0} %concatenate),
    slice={[0:1], [0:1]}
  %bitcast.1 = f32[1]{0} bitcast(f32[1,1]{1,0} %slice)
  %concatenate.1 = f32[1025]{0} concatenate(f32[1024]{0} %bitcast,
    f32[1]{0} %bitcast.1), dimensions={0}
  ROOT %slice.1 = f32[1]{0} slice(f32[1025]{0} %concatenate.1), slice={[0:1]}
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  auto* computation = module->entry_computation();
  // Find and save the original broadcast instruction which should be
  // rematerialized.
  const HloInstruction* slice = computation->root_instruction();
  ASSERT_THAT(slice, op::Slice(op::Concatenate(
                         op::Bitcast(op::AllGather(op::Broadcast(_))), _)));

  // Computation requires 16KB without rematerialization, but uses only 12KB
  // with rematerialization so pick a memory limit between these values (14KB).
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/14 * 1024, module.get()));
  EXPECT_TRUE(changed);

  // Root should not have changed.
  EXPECT_EQ(computation->root_instruction(), slice);

  // Original all-gather.
  const HloInstruction* original_ag = FindInstruction(module.get(), "ag");
  // The all-gather should have been rematerialized
  const HloInstruction* remat_ag = FindInstruction(module.get(), "ag.remat");

  EXPECT_NE(remat_ag, nullptr);
  EXPECT_TRUE(original_ag->channel_id().has_value());
  EXPECT_TRUE(remat_ag->channel_id().has_value());
  EXPECT_EQ(*remat_ag->channel_id(), *original_ag->channel_id() + 1);
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

TEST_F(RecomputeAndCompressHloRematerializationTest, RematTupleArgFusion) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

%add_mul_comp {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %x = f32[1024]{0} broadcast(f32[] %p0), dimensions={}
  %y = f32[1024]{0} broadcast(f32[] %p1), dimensions={}
  %add = f32[1024] add(%x, %y)
  %mul = f32[1024] multiply(%x, %y)
  ROOT %out = (f32[1024], f32[1024]) tuple(%add, %mul)
}

%add_comp {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %add = add(%p0, %p1)
}

%add_tuple_comp {
  %p = (f32[1024]{0}, f32[1024]{0}) parameter(0)
  %p0 = get-tuple-element(%p), index=0
  %p1 = get-tuple-element(%p), index=1
  ROOT %add = add(%p0, %p1)
}

ENTRY %entry {
  %param.0 = f32[] parameter(0)
  %param.1 = f32[] parameter(1)
  %fus = (f32[1024]{0}, f32[1024]{0}) fusion(%param.0, %param.1), kind=kLoop,
    calls=%add_mul_comp
  %gte.1 = f32[1024]{0} get-tuple-element(%fus), index=0
  %gte.3 = f32[1024]{0} get-tuple-element(%fus), index=1
  %add.0 = f32[1024]{0} add(f32[1024]{0} %gte.1, f32[1024]{0} %gte.3)
  %broadcast.1 = f32[1024]{0} broadcast(f32[] %param.0), dimensions={}
  %add.1 = f32[1024]{0} add(f32[1024]{0} %add.0, f32[1024]{0} %broadcast.1)
  %c = f32[] constant(0)
  %reduce = f32[] reduce(%add.1, %c), dimensions={0}, to_apply=add_comp
  %fus.1 = f32[1024]{0} fusion(%fus), kind=kLoop, calls=%add_tuple_comp
  ROOT %tuple = tuple(%reduce, %fus.1)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  const HloComputation* computation = module->entry_computation();
  const HloInstruction* root = computation->root_instruction();
  ASSERT_THAT(root, op::Tuple(op::Reduce(), op::Fusion(op::Fusion())));
  const HloInstruction* fusion1 = root->operand(1);
  const HloInstruction* fusion0 = fusion1->operand(0);
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/11 * 1024, module.get()));
  EXPECT_TRUE(changed);
  ASSERT_THAT(
      root, op::Tuple(op::Reduce(),
                      op::Fusion(AllOf(op::Fusion(), ::testing::Ne(fusion0)))));
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       RematFusionUpdateSchedule) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

%custom_call_comp {
  %p = f32[1024]{0} parameter(0)
  ROOT %n = f32[1024]{0} negate(p)
}

%add_mul_comp {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %x = f32[1024]{0} broadcast(f32[] %p0), dimensions={}
  %y = f32[1024]{0} broadcast(f32[] %p1), dimensions={}
  %add = f32[1024] add(%x, %y)
  %mul = f32[1024] multiply(%x, %y)
  %c = f32[1024] custom-call(%mul), custom_call_target="SomeCall", called_computations={custom_call_comp}
  ROOT %out = (f32[1024], f32[1024]) tuple(%add, %c)
}

ENTRY %entry {
  %param.0 = f32[] parameter(0)
  %param.1 = f32[] parameter(1)
  %fus = (f32[1024]{0}, f32[1024]{0}) fusion(%param.0, %param.1), kind=kLoop,
    calls=%add_mul_comp
  %gte.1 = f32[1024]{0} get-tuple-element(%fus), index=0
  %add = f32[1024]{0} add(f32[1024]{0} %gte.1, f32[1024]{0} %gte.1)
  %broadcast.1 = f32[1024]{0} broadcast(f32[] %param.0), dimensions={}
  %mul = f32[1024]{0} multiply(f32[1024]{0} %add, f32[1024]{0} %broadcast.1)
  %gte.2 = f32[1024]{0} get-tuple-element(%fus), index=1
  %gte.3 = f32[1024]{0} get-tuple-element(%fus), index=0
  %add.2 = f32[1024]{0} add(f32[1024]{0} %mul, f32[1024]{0} %gte.2)
  ROOT %mul.2 = f32[1024]{0} multiply(f32[1024]{0} %add.2, f32[1024]{0} %gte.3)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));
  const HloComputation* computation = module->entry_computation();
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/11 * 1024, module.get()));
  EXPECT_TRUE(changed);
  XLA_VLOG_LINES(1, module->ToString());
  const HloInstruction* add = computation->root_instruction();
  const HloInstruction* fusion = add->operand(0)->operand(0);
  ASSERT_THAT(
      add,
      op::Multiply(
          op::Add(op::Multiply(), op::GetTupleElement(AllOf(
                                      op::Fusion(), ::testing::Ne(fusion)))),
          op::GetTupleElement(AllOf(op::Fusion(), ::testing::Ne(fusion)))));
  // Check that the rematerialized fusion is the same for both ops.
  const HloInstruction* fusion0 = add->operand(0)->operand(1)->operand(0);
  const HloInstruction* fusion1 = add->operand(1)->operand(0);
  auto it = std::find_if(fusion0->fused_instructions().begin(),
                         fusion0->fused_instructions().end(),
                         [](const HloInstruction* instr) {
                           return instr->opcode() == HloOpcode::kCustomCall;
                         });
  ASSERT_NE(it, fusion0->fused_instructions().end());
  auto it2 = std::find_if(fusion1->fused_instructions().begin(),
                          fusion1->fused_instructions().end(),
                          [](const HloInstruction* instr) {
                            return instr->opcode() == HloOpcode::kCustomCall;
                          });
  ASSERT_NE(it2, fusion1->fused_instructions().end());
  EXPECT_TRUE(module->schedule().is_computation_scheduled(
      (*it)->called_computations()[0]));
  EXPECT_TRUE(module->schedule().is_computation_scheduled(
      (*it2)->called_computations()[0]));
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

class CompressingRematerializationTest : public RematerializationTestBase {
 protected:
  // A special shape size function, which pads the most minor dimension to 64.
  static int64_t ShapeSizePadMinorTo64(const Shape& shape) {
    if (shape.IsTuple()) {
      // Size of a tuple is 4 bytes.
      return 4;
    }
    Shape descending_shape =
        ShapeUtil::MakeShapeWithDescendingLayoutAndSamePhysicalLayout(shape);
    int64_t size =
        ShapeUtil::ByteSizeOfPrimitiveType(descending_shape.element_type());
    for (int64_t i = 0; i < descending_shape.dimensions().size(); ++i) {
      int64_t dim = descending_shape.dimensions(i);
      if (i == descending_shape.dimensions().size() - 1) {
        dim = RoundUpTo<int64_t>(dim, 64);
      }
      size *= dim;
    }
    return size;
  }

  // Swap the layout of the two most-minor dimensions if the second-minor
  // dimension is bigger than the most-minor dimension.
  static absl::StatusOr<Shape> ChooseCompactLayoutForShape(const Shape& shape) {
    if (shape.dimensions().size() != 2) {
      return shape;
    }
    Shape result = shape;
    Layout layout = result.layout();
    int64_t most_minor_index = layout.minor_to_major()[0];
    int64_t second_minor_index = layout.minor_to_major()[1];
    int64_t most_minor = result.dimensions(most_minor_index);
    int64_t second_minor = result.dimensions(second_minor_index);
    if (most_minor < second_minor) {
      Layout new_layout = layout;
      new_layout.set_minor_to_major(0, second_minor_index);
      new_layout.set_minor_to_major(1, most_minor_index);
      *result.mutable_layout() = new_layout;
    }
    return result;
  }

  absl::StatusOr<bool> RunHloRematerialization(int64_t memory_limit_bytes,
                                               HloModule* module,
                                               int64_t min_remat_size = 0) {
    TF_EXPECT_OK(verifier().Run(module).status());
    HloRematerialization::RematerializationModeConfig config(
        /*recompute=*/false, /*compress=*/true, /*host_offload=*/false);
    auto shape_size_func = [](const Shape& shape) {
      return ShapeSizePadMinorTo64(shape);
    };
    HloCostAnalysis cost_analysis(shape_size_func);
    HloRematerialization::Options options(
        cost_analysis, config, memory_limit_bytes,
        /*block_size_limit=*/1, /*block_rematerialization_factor=*/1,
        min_remat_size, ChooseCompactLayoutForShape,
        /*host_memory_offload_config=*/std::nullopt,
        /*async_computation_parallelism=*/{});
    HloRematerialization::RematerializationSizes sizes;
    HloRematerialization remat(options, sizes);
    return remat.Run(module);
  }
};

// Test rematerialization only remats big buffer that pass certain limits.
TEST_F(CompressingRematerializationTest, OnlyRematBigBuffer) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

%add_float {
  %x = f32[] parameter(0)
  %y = f32[] parameter(1)
  ROOT %add = f32[] add(f32[] %x, f32[] %y)
}

ENTRY %entry {
  %param.0 = f32[] parameter(0)
  %constant = f32[] constant(0)
  %broadcast.0 = f32[64,2]{1,0} broadcast(f32[] %param.0), dimensions={}
  %broadcast.1 = f32[10,2]{1,0} broadcast(f32[] %param.0), dimensions={}
  %negate = f32[64,2]{1,0} negate(f32[64,2]{1,0} broadcast.0)
  %reduce.0 = f32[] reduce(f32[64,2]{1,0} %negate, f32[] %constant), dimensions={1, 0}, to_apply=%add_float
  %reduce.1 = f32[] reduce(f32[64,2]{1,0} %broadcast.0, f32[] %constant), dimensions={1, 0}, to_apply=%add_float
  %reduce.2 = f32[] reduce(f32[10,2]{1,0} %broadcast.1, f32[] %constant), dimensions={1, 0}, to_apply=%add_float
  %add = f32[] add(f32[] %reduce.0, f32[] %reduce.1)
  ROOT %add.2 = f32[] add(f32[] %add, f32[] %reduce.2)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  // Only rematerialize buffers which have shaep f32[64, 2]. Buffers with shape
  // f32[10, 2] are ignored.
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunHloRematerialization(
                                            /*memory_limit_bytes=*/30 * 1024,
                                            module.get(), 10 * 1024));
  EXPECT_TRUE(changed);
  HloInstruction* broadcast =
      module->entry_computation()->GetInstructionWithName("broadcast.0");
  HloInstruction* broadcast_2 =
      module->entry_computation()->GetInstructionWithName("broadcast.1");
  HloInstruction* reduce =
      module->entry_computation()->GetInstructionWithName("reduce.1");
  HloInstruction* reduce_2 =
      module->entry_computation()->GetInstructionWithName("reduce.2");
  EXPECT_THAT(reduce,
              op::Reduce(op::Copy(op::Copy(broadcast)), op::Constant()));
  EXPECT_THAT(reduce_2, op::Reduce(broadcast_2, op::Constant()));
}

// Test rematerialization of a single instruction.
TEST_F(CompressingRematerializationTest, SingleRemat) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

%add_float {
  %x = f32[] parameter(0)
  %y = f32[] parameter(1)
  ROOT %add = f32[] add(f32[] %x, f32[] %y)
}

ENTRY %entry {
  %param.0 = f32[] parameter(0)
  %constant = f32[] constant(0)
  %broadcast.0 = f32[64,2]{1,0} broadcast(f32[] %param.0), dimensions={}
  %negate = f32[64,2]{1,0} negate(f32[64,2]{1,0} broadcast.0)
  %reduce.0 = f32[] reduce(f32[64,2]{1,0} %negate, f32[] %constant), dimensions={1, 0}, to_apply=%add_float
  %reduce.1 = f32[] reduce(f32[64,2]{1,0} %broadcast.0, f32[] %constant), dimensions={1, 0}, to_apply=%add_float
  %add = f32[] add(f32[] %reduce.0, f32[] %reduce.1)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/30 * 1024, module.get()));
  EXPECT_TRUE(changed);
  HloInstruction* broadcast =
      module->entry_computation()->GetInstructionWithName("broadcast.0");
  HloInstruction* reduce =
      module->entry_computation()->GetInstructionWithName("reduce.1");
  EXPECT_THAT(reduce,
              op::Reduce(op::Copy(op::Copy(broadcast)), op::Constant()));
}

// Test a pathological case where the peak memory is largely due to a single
// tensor (broadcast.0) and compressing it would actually increase the peak
// memory.
TEST_F(CompressingRematerializationTest, AvoidPathologicalCompress) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

%add_float {
  %x = f32[] parameter(0)
  %y = f32[] parameter(1)
  ROOT %add = f32[] add(f32[] %x, f32[] %y)
}

ENTRY %entry {
  %param.0 = f32[] parameter(0)
  %constant = f32[] constant(0)
  %broadcast.0 = f32[63,60]{1,0} broadcast(f32[] %param.0), dimensions={}
  %broadcast.1 = f32[16,64]{1,0} broadcast(f32[] %param.0), dimensions={}
  %reduce.0 = f32[] reduce(%broadcast.1, f32[] %constant), dimensions={1, 0}, to_apply=%add_float
  %reduce.1 = f32[] reduce(%broadcast.0, f32[] %constant), dimensions={1, 0}, to_apply=%add_float
  %add = f32[] add(f32[] %reduce.0, f32[] %reduce.1)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/16 * 1024, module.get()));
  EXPECT_FALSE(changed);
  HloInstruction* broadcast =
      module->entry_computation()->GetInstructionWithName("broadcast.0");
  HloInstruction* reduce =
      module->entry_computation()->GetInstructionWithName("reduce.1");
  EXPECT_THAT(reduce, op::Reduce(broadcast, op::Constant()));
}

TEST_F(CompressingRematerializationTest, AllUsersUseSameCopy) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

%add_float {
  %x = f32[] parameter(0)
  %y = f32[] parameter(1)
  ROOT %add = f32[] add(f32[] %x, f32[] %y)
}

ENTRY %entry {
  %param.0 = f32[] parameter(0)
  %constant = f32[] constant(0)
  %broadcast.0 = f32[64,2]{1,0} broadcast(f32[] %param.0), dimensions={}
  %negate = f32[64,2]{1,0} negate(f32[64,2]{1,0} broadcast.0)
  %reduce.0 = f32[] reduce(f32[64,2]{1,0} %negate, f32[] %constant), dimensions={1, 0}, to_apply=%add_float
  %reduce.1 = f32[] reduce(f32[64,2]{1,0} %negate, f32[] %constant), dimensions={1, 0}, to_apply=%add_float
  %reduce.2 = f32[] reduce(f32[64,2]{1,0} %broadcast.0, f32[] %constant), dimensions={1, 0}, to_apply=%add_float
  %add = f32[] add(f32[] %reduce.0, f32[] %reduce.1)
  %reduce.3 = f32[] reduce(f32[64,2]{1,0} %broadcast.0, f32[] %constant), dimensions={1, 0}, to_apply=%add_float
  %add.2 = f32[] add(f32[] %reduce.2, f32[] %reduce.3)
  ROOT %tuple = (f32[], f32[]) tuple (f32[] add, f32[] add.2)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/30 * 1024, module.get()));
  EXPECT_TRUE(changed);

  HloInstruction* broadcast =
      module->entry_computation()->GetInstructionWithName("broadcast.0");

  // Both reduces reuse the same copy instruction.
  HloInstruction* reduce_2 =
      module->entry_computation()->GetInstructionWithName("reduce.2");

  HloInstruction* reduce_3 =
      module->entry_computation()->GetInstructionWithName("reduce.3");

  EXPECT_THAT(reduce_2,
              op::Reduce(op::Copy(op::Copy(broadcast)), op::Constant()));

  EXPECT_THAT(reduce_3,
              op::Reduce(op::Copy(op::Copy(broadcast)), op::Constant()));
}

class OffloadingRematerializationTest : public RematerializationTestBase {
 protected:
  absl::StatusOr<bool> RunHloRematerialization(int64_t memory_limit_bytes,
                                               HloModule* module,
                                               int64_t min_remat_size = 0) {
    TF_EXPECT_OK(verifier().Run(module).status());
    if (!module->has_schedule()) {
      HloMemoryScheduler scheduler(&alias_info_, [](const BufferValue& buffer) {
        return ByteSizeOf(buffer.shape());
      });
      TF_EXPECT_OK(scheduler.Run(module).status());
    }
    // Create a configuration where any compute is much much slower than any
    // number of number of copies.
    HloCostAnalysis::Options hlo_cost_analysis_options;
    hlo_cost_analysis_options.shape_size = [](const Shape& shape) {
      return ByteSizeOf(shape);
    };
    hlo_cost_analysis_options.set_flops_per_second(flops_per_second_);
    hlo_cost_analysis_options.set_transcendentals_per_second(
        transcendentals_per_second_);
    HloCostAnalysis cost_analysis(hlo_cost_analysis_options);
    HloRematerialization::RematerializationModeConfig config(
        /*recompute=*/false, /*compress=*/false, /*host_offload=*/true);
    HloRematerialization::HostMemoryOffloadConfig host_memory_offload_config(
        kHostMemorySpaceColor, copy_to_host_speed_, copy_from_host_speed_);
    HloRematerialization::Options options(
        cost_analysis, config, memory_limit_bytes,
        /*block_size_limit=*/1, /*block_rematerialization_factor=*/1,
        min_remat_size, /*compact_shape_function=*/nullptr,
        host_memory_offload_config,
        /*async_computation_parallelism=*/{});
    HloRematerialization::RematerializationSizes sizes;
    HloRematerialization remat(options, sizes);
    return remat.Run(module);
  }
  void SetCopyToHostSpeed(float val) { copy_to_host_speed_ = val; }
  void SetCopyFromHostSpeed(float val) { copy_from_host_speed_ = val; }
  void SetFlopsPerSecond(float val) { flops_per_second_ = val; }
  void SetTranscendentalsPerSecond(float val) {
    transcendentals_per_second_ = val;
  }

  static constexpr const int64_t kHostMemorySpaceColor{5};

 private:
  float copy_to_host_speed_{1.0f};
  float copy_from_host_speed_{1.0f};
  float flops_per_second_{1.0f};
  float transcendentals_per_second_{1.0f};
};

TEST_F(OffloadingRematerializationTest, BasicSuccessfulHostOffload) {
  const std::string& hlo_string = R"(
HloModule MyModule, is_scheduled=true, entry_computation_layout={(f32[1024]{0}, f32[1024]{0})->f32[1024]{0}}

ENTRY MyModule {
  param_0 = f32[1024]{0} parameter(0)
  param_1 = f32[1024]{0} parameter(1)
  res_3 = f32[1024]{0} add(param_0, param_1)
  res_4 = f32[1024]{0} tanh(res_3)
  res_5 = f32[1024]{0} tanh(res_4)
  res_6 = f32[1024]{0} tanh(res_5)
  res_7 = f32[1024]{0} add(res_6, res_6)
  res_8 = f32[1024]{0} add(res_7, res_5)
  res_9 = f32[1024]{0} add(res_8, res_4)
  res_10 = f32[1024]{0} add(res_9, res_3)
  ROOT res_11 = f32[1024]{0} tanh(res_10)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  // Set some "hardware" constants so that we can test that instructions are
  // placed in the places we expect.
  SetCopyToHostSpeed(4.0 * 1024);
  SetCopyFromHostSpeed(4.0 * 1024);
  SetFlopsPerSecond(2 * 1024);
  SetTranscendentalsPerSecond(2 * 1024);

  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/10 * 1024, module.get()));
  ASSERT_TRUE(changed);

  // The module should still have a schedule.
  ASSERT_TRUE(module->has_schedule());

  // Verify that exactly two instructions are rematerialized.
  auto res_3_matcher = op::Add(op::Parameter(), op::Parameter());
  auto res_3_rematted_matcher = op::AsyncCopy(
      xla::Layout::kDefaultMemorySpace, kHostMemorySpaceColor,
      op::AsyncCopy(kHostMemorySpaceColor, xla::Layout::kDefaultMemorySpace,
                    res_3_matcher));
  auto res_4_matcher = op::Tanh(res_3_matcher);
  auto res_4_rematted_matcher = op::AsyncCopy(
      xla::Layout::kDefaultMemorySpace, kHostMemorySpaceColor,
      op::AsyncCopy(kHostMemorySpaceColor, xla::Layout::kDefaultMemorySpace,
                    res_4_matcher));
  auto res_5_matcher = op::Tanh(res_4_matcher);
  auto res_6_matcher = op::Tanh(res_5_matcher);
  auto res_7_matcher = op::Add(res_6_matcher, res_6_matcher);
  auto res_8_matcher = op::Add(res_7_matcher, res_5_matcher);
  auto res_9_matcher = op::Add(res_8_matcher, res_4_rematted_matcher);
  auto res_10_matcher = op::Add(res_9_matcher, res_3_rematted_matcher);

  const auto instruction_sequence =
      module->schedule().sequence(module->entry_computation());
  ASSERT_THAT(instruction_sequence.instructions().back(),
              op::Tanh(res_10_matcher));
}

TEST_F(OffloadingRematerializationTest, SkipOffloadWhenBitcastIsInvolved) {
  const std::string& hlo_string = R"(
HloModule MyModule, is_scheduled=true, entry_computation_layout={(f32[1024]{0}, f32[1024]{0})->f32[1024]{0}}

ENTRY MyModule {
  param_0 = f32[1024]{0} parameter(0)
  param_1 = f32[1024]{0} parameter(1)
  res_3 = f32[1024]{0} add(param_0, param_1)
  bitcast = f32[1024]{0} bitcast(res_3)
  res_4 = f32[1024]{0} tanh(res_3)
  res_5 = f32[1024]{0} tanh(res_4)
  res_6 = f32[1024]{0} tanh(res_5)
  res_7 = f32[1024]{0} add(res_6, res_6)
  res_8 = f32[1024]{0} add(res_7, res_5)
  res_9 = f32[1024]{0} add(res_8, res_4)
  res_10 = f32[1024]{0} add(res_9, bitcast)
  ROOT res_11 = f32[1024]{0} tanh(res_10)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(auto module,
                          ParseAndReturnVerifiedModule(hlo_string));

  // Set some "hardware" constants so that we can test that instructions are
  // placed in the places we expect.
  SetCopyToHostSpeed(4.0 * 1024);
  SetCopyFromHostSpeed(4.0 * 1024);
  SetFlopsPerSecond(2 * 1024);
  SetTranscendentalsPerSecond(2 * 1024);

  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/10 * 1024, module.get()));
  ASSERT_TRUE(changed);

  // The module should still have a schedule.
  ASSERT_TRUE(module->has_schedule());

  // Verify that exactly one instruction is rematerialized. Once we handle
  // bitcasts, res_3 can be rematted, but not currently.
  auto res_3_matcher = op::Add(op::Parameter(), op::Parameter());
  auto res_4_matcher = op::Tanh(res_3_matcher);
  auto res_4_rematted_matcher = op::AsyncCopy(
      xla::Layout::kDefaultMemorySpace, kHostMemorySpaceColor,
      op::AsyncCopy(kHostMemorySpaceColor, xla::Layout::kDefaultMemorySpace,
                    res_4_matcher));
  auto res_5_matcher = op::Tanh(res_4_matcher);
  auto res_6_matcher = op::Tanh(res_5_matcher);
  auto res_7_matcher = op::Add(res_6_matcher, res_6_matcher);
  auto res_8_matcher = op::Add(res_7_matcher, res_5_matcher);
  auto res_9_matcher = op::Add(res_8_matcher, res_4_rematted_matcher);
  auto res_10_matcher = op::Add(res_9_matcher, op::Bitcast(res_3_matcher));

  const auto instruction_sequence =
      module->schedule().sequence(module->entry_computation());
  ASSERT_THAT(instruction_sequence.instructions().back(),
              op::Tanh(res_10_matcher));
}

// res_3 is only used by an already placed async-start, so host offload must
// skip it instead of crashing.
TEST_F(OffloadingRematerializationTest, SkipOffloadWhenOnlyUserIsAsyncStart) {
  constexpr absl::string_view hlo_string = R"hlo(
HloModule MyModule, is_scheduled=true, entry_computation_layout={(f32[1024]{0}, f32[1024]{0})->f32[1024]{0}}

async_computation {
  param_0 = f32[1024]{0} parameter(0)
  ROOT negate = f32[1024]{0} negate(param_0)
}

ENTRY MyModule {
  param_0 = f32[1024]{0} parameter(0)
  param_1 = f32[1024]{0} parameter(1)
  res_3 = f32[1024]{0} add(param_0, param_1)
  async-start = ((f32[1024]{0}), f32[1024]{0}, s32[]) async-start(res_3), calls=async_computation
  res_4 = f32[1024]{0} tanh(param_0)
  res_5 = f32[1024]{0} tanh(res_4)
  res_6 = f32[1024]{0} tanh(res_5)
  res_7 = f32[1024]{0} add(res_6, res_6)
  res_8 = f32[1024]{0} add(res_7, res_5)
  res_9 = f32[1024]{0} add(res_8, res_4)
  async-done = f32[1024]{0} async-done(async-start)
  ROOT res_10 = f32[1024]{0} add(res_9, async-done)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  SetCopyToHostSpeed(4.0 * 1024);
  SetCopyFromHostSpeed(4.0 * 1024);
  SetFlopsPerSecond(2 * 1024);
  SetTranscendentalsPerSecond(2 * 1024);

  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloRematerialization(
                           /*memory_limit_bytes=*/10 * 1024, module.get()));
  ASSERT_TRUE(changed);
  ASSERT_TRUE(module->has_schedule());

  // res_3 is skipped (it gets no copy-start user); res_4 is offloaded instead.
  HloInstruction* res_3 = FindInstruction(module.get(), "res_3");
  EXPECT_THAT(res_3->users(), ElementsAre(op::AsyncStart()));
  auto res_4_rematted_matcher = op::AsyncCopy(
      xla::Layout::kDefaultMemorySpace, kHostMemorySpaceColor,
      op::AsyncCopy(kHostMemorySpaceColor, xla::Layout::kDefaultMemorySpace,
                    op::Tanh(op::Parameter())));
  auto res_9_matcher = op::Add(op::Add(), res_4_rematted_matcher);

  const auto instruction_sequence =
      module->schedule().sequence(module->entry_computation());
  EXPECT_THAT(instruction_sequence.instructions().back(),
              op::Add(res_9_matcher, op::AsyncDone(op::AsyncStart(res_3))));
}

// res_3 also has a direct user after the placed async-start, so the copy back
// could be placed, but the async-done would still read the original buffer.
TEST_F(OffloadingRematerializationTest,
       SkipOffloadWhenAsyncStartIsPlacedBeforeDirectUser) {
  constexpr absl::string_view hlo_string = R"hlo(
HloModule MyModule, is_scheduled=true, entry_computation_layout={(f32[1024]{0}, f32[1024]{0})->f32[1024]{0}}

async_computation {
  param_0 = f32[1024]{0} parameter(0)
  ROOT negate = f32[1024]{0} negate(param_0)
}

ENTRY MyModule {
  param_0 = f32[1024]{0} parameter(0)
  param_1 = f32[1024]{0} parameter(1)
  res_3 = f32[1024]{0} add(param_0, param_1)
  async-start = ((f32[1024]{0}), f32[1024]{0}, s32[]) async-start(res_3), calls=async_computation
  res_4 = f32[1024]{0} tanh(param_0)
  res_5 = f32[1024]{0} tanh(res_4)
  res_6 = f32[1024]{0} tanh(res_5)
  res_7 = f32[1024]{0} add(res_6, res_6)
  res_8 = f32[1024]{0} add(res_7, res_5)
  res_9 = f32[1024]{0} add(res_8, res_4)
  async-done = f32[1024]{0} async-done(async-start)
  res_10 = f32[1024]{0} add(res_9, async-done)
  ROOT res_11 = f32[1024]{0} add(res_10, res_3)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));

  SetCopyToHostSpeed(4.0 * 1024);
  SetCopyFromHostSpeed(4.0 * 1024);
  SetFlopsPerSecond(2 * 1024);
  SetTranscendentalsPerSecond(2 * 1024);

  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloRematerialization(
                           /*memory_limit_bytes=*/10 * 1024, module.get()));
  ASSERT_TRUE(changed);
  ASSERT_TRUE(module->has_schedule());

  // res_3 is skipped (it gets no copy-start user); res_4 is offloaded instead.
  HloInstruction* res_3 = FindInstruction(module.get(), "res_3");
  EXPECT_THAT(res_3->users(),
              UnorderedElementsAre(op::AsyncStart(), op::Add()));
  auto res_4_rematted_matcher = op::AsyncCopy(
      xla::Layout::kDefaultMemorySpace, kHostMemorySpaceColor,
      op::AsyncCopy(kHostMemorySpaceColor, xla::Layout::kDefaultMemorySpace,
                    op::Tanh(op::Parameter())));
  auto res_9_matcher = op::Add(op::Add(), res_4_rematted_matcher);

  const auto instruction_sequence =
      module->schedule().sequence(module->entry_computation());
  EXPECT_THAT(
      instruction_sequence.instructions().back(),
      op::Add(op::Add(res_9_matcher, op::AsyncDone(op::AsyncStart(res_3))),
              res_3));
}

class IndirectUseTest : public RecomputeAndCompressHloRematerializationTest,
                        public ::testing::WithParamInterface<bool> {};

TEST_P(IndirectUseTest, IndirectUseRematerialized) {
  // Test that an rematerializable instruction is rematerialized if it has
  // indirect use
  // Module:
  //
  // Entry computation:
  //   F32[] %param = {...}
  //   F32[1024] %bcast = broadcast(%param)
  //   F32[1024] %add_1 = add(%bcast, bcast)
  //   F32[1024] %call = call(Subcomputation, {%add_1})
  //   F32[1024] %add_2 = add(%bcast, call)
  //   {F32[1024], F32[1024]} %tuple = tuple(%bcast, %add_2)
  //   F32[1024] %gte = GetTupleElement(%tuple, 0)
  //   F32[1024] %negate = negate(%gte)
  //
  // Subcomputation:
  //   F32[1024] %param = {...}
  //   F32[2048] %concat = concat({%param, %param})
  //   F32[1024] %slice = slice(%concat)
  //
  // The value %bcast is live across the call and rematerialization of %bcast
  // across that point would reduce peak memory use by 4KB.
  //
  // This test is parameterized on whether the broadcast has an indirect use
  // or not. The indirect use is controlled by the index of the GetTupleElement
  // instruction. If the element is 0, then the %negate operand aliases %bcast
  // (ie %bcast is used indirectly by %negate), otherwise the %negate operand
  // aliases %add_2.
  const bool indirectly_used = GetParam();
  auto module = CreateNewVerifiedModule();

  HloComputation* subcomputation = nullptr;
  {
    auto builder = HloComputation::Builder(TestName() + ".subcomputation");
    auto param = builder.AddInstruction(
        HloInstruction::CreateParameter(0, vec1024_shape_, "param"));
    auto concat = builder.AddInstruction(HloInstruction::CreateConcatenate(
        ShapeUtil::MakeShape(xla::F32, {2048}), {param, param},
        /*dimension=*/0));
    builder.AddInstruction(HloInstruction::CreateSlice(
        vec1024_shape_, concat, /*start_indices=*/{0},
        /*limit_indices=*/{1024}, /*strides=*/{1}));
    subcomputation = module->AddEmbeddedComputation(builder.Build());
  }

  auto builder = HloComputation::Builder(TestName());
  auto param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape_, "param"));
  auto bcast = builder.AddInstruction(
      HloInstruction::CreateBroadcast(vec1024_shape_, param, {}));
  auto add_1 = builder.AddInstruction(HloInstruction::CreateBinary(
      vec1024_shape_, HloOpcode::kAdd, bcast, bcast));
  auto call_1 = builder.AddInstruction(
      HloInstruction::CreateCall(vec1024_shape_, {add_1}, subcomputation));
  auto add_2 = builder.AddInstruction(HloInstruction::CreateBinary(
      vec1024_shape_, HloOpcode::kAdd, bcast, call_1));
  auto tuple =
      builder.AddInstruction(HloInstruction::CreateTuple({bcast, add_2}));
  auto gte = builder.AddInstruction(HloInstruction::CreateGetTupleElement(
      vec1024_shape_, tuple, indirectly_used ? 0 : 1));
  builder.AddInstruction(
      HloInstruction::CreateUnary(vec1024_shape_, HloOpcode::kNegate, gte));
  HloComputation* entry_computation =
      module->AddEntryComputation(builder.Build());

  EXPECT_EQ(entry_computation->instruction_count(), 8);

  // Pick a memory limit some where between 24KB (initial peak memory
  // including parameter and output) and 20KB (peak memory possible with
  // rematerialization).
  TF_ASSERT_OK_AND_ASSIGN(bool changed,
                          RunHloRematerialization(
                              /*memory_limit_bytes=*/22 * 1024, module.get()));
  // Rematerialization should only occur if the rematerializable instruction
  // has no indirect uses.
  if (indirectly_used) {
    EXPECT_TRUE(changed);
    EXPECT_EQ(entry_computation->instruction_count(), 3);
  } else {
    EXPECT_TRUE(changed);
    EXPECT_EQ(entry_computation->instruction_count(), 9);
  }
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

INSTANTIATE_TEST_SUITE_P(IndirectUseTestInstantiation, IndirectUseTest,
                         ::testing::Values(true, false));

using RematerializationDCETest = HloHardwareIndependentTestBase;

TEST_F(RematerializationDCETest, DCEHasToRunTillFixedPoint) {
  TF_ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

f1 {
  tmp_0 = f32[3,9] parameter(0)
  tmp_2 = s32[] parameter(1)
  tmp_4 = s32[] constant(0)
  tmp_5 = f32[1,9] dynamic-slice(tmp_0, tmp_2, tmp_4), dynamic_slice_sizes={1,9}
  tmp_6 = f32[9] bitcast(tmp_5)
  tmp_7 = f32[] constant(-inf)
  tmp_8 = f32[] reduce(tmp_6, tmp_7), dimensions={0}, to_apply={
    tmp_0 = f32[] parameter(0)
    tmp_1 = f32[] parameter(1)
    tmp_2 = f32[] maximum(tmp_0, tmp_1)
  }
}

f2 {
  a = f32[] parameter(0)
  b = f32[] constant(1)
  c = f32[] divide(b, a)
  d = f32[1] bitcast(c)
  e = tuple(d, b)
}

e {
  a = s32[] parameter(1)
  b = f32[3,9] parameter(0)
  c = f32[] fusion(b, a), kind=kInput, calls=f1
  d = (f32[1], f32[]) fusion(c),
    kind=kLoop, calls=f2
  e = f32[] get-tuple-element(d), index=1
})"));

  HloCostAnalysis cost_analysis(HloCostAnalysis::DefaultShapeSize);
  HloRematerialization::RematerializationSizes sizes;
  HloRematerialization remat(
      HloRematerialization::Options(
          cost_analysis,
          HloRematerialization::RematerializationModeConfig(
              /*recompute=*/true,
              /*compress=*/false,
              /*host_offload=*/false),
          /*memory_limit_bytes=*/1,
          /*block_size_limit=*/1, /*block_rematerialization_factor=*/1,
          /*min_remat_size=*/0, /*compact_shape_function=*/nullptr),
      sizes);
  EXPECT_THAT(remat.Run(module.get(), {HloInstruction::kMainExecutionThread}),
              absl_testing::IsOkAndHolds(true));
  EXPECT_THAT(HloDCE().Run(module.get()), absl_testing::IsOkAndHolds(false));
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       PeakFirstRematerializationWorks) {
  const std::string& hlo_string = R"(
HloModule MyModule, is_scheduled=true, entry_computation_layout={(f32[1024]{0}, f32[1024]{0})->f32[1024]{0}}

ENTRY MyModule {
  param_0 = f32[1024]{0} parameter(0)
  param_1 = f32[1024]{0} parameter(1)
  constant_0 = f32[16384]{0} broadcast(f32[] constant(1)), dimensions={}
  constant_1 = f32[16384]{0} broadcast(f32[] constant(2)), dimensions={}
  constant_source_8 = f32[] constant(8)
  constant_mega_8 = f32[262144]{0} broadcast(f32[] constant_source_8), dimensions={}
  constant_mega_8_slice_x = f32[1024]{0} slice(constant_mega_8), slice={[0:1024]}
  constant_1_slice_x = f32[1024]{0} slice(constant_1), slice={[0:1024]}
  constant_x = f32[1024]{0} add(constant_mega_8_slice_x, constant_1_slice_x)
  constant_mega_8_slice_0 = f32[1024]{0} slice(constant_mega_8), slice={[0:1024]}
  constant_mega_8_slice_1 = f32[1024]{0} slice(constant_mega_8), slice={[1024:2048]}
  res_param_add = f32[1024]{0} add(param_0, param_1)
  constant_x_and_res_param_add = f32[1024]{0} add(constant_x, res_param_add)
  constant_mega_add = f32[1024]{0} add(constant_mega_8_slice_0, constant_mega_8_slice_1)
  op_1 = f32[16384]{0} tanh(constant_0)
  op_2 = f32[16384]{0} tanh(op_1)
  op_3 = f32[16384]{0} tanh(op_2)
  op_4 = f32[16384]{0} tanh(op_3)
  tan_res = f32[1024]{0} slice(op_4), slice={[0:1024]}
  res_1 = f32[1024]{0} add(res_param_add, tan_res)
  constant_source_8_user = f32[1024]{0} broadcast(constant_source_8), dimensions={}
  res_2 = f32[1024]{0} add(constant_source_8_user, res_1)
  ROOT res = f32[1024]{0} add(res_2, constant_x_and_res_param_add)
}
)";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));

  // Rematerialize with a low memory limit.
  TF_ASSERT_OK_AND_ASSIGN(
      bool changed, RunHloRematerialization(
                        /*memory_limit_bytes=*/100 * 1024, module.get(),
                        /*min_remat_size=*/0,
                        HloRematerialization::RematAlgorithm::kPeakPriority));

  EXPECT_TRUE(changed);

  std::vector<absl::string_view> instruction_names_in_order;
  for (auto* instruction : module->schedule()
                               .sequence(module->entry_computation())
                               .instructions()) {
    instruction_names_in_order.push_back(instruction->name());
  }

  // Should remat largest instruction.
  EXPECT_THAT(instruction_names_in_order, Not(Contains("constant_0")));

  // Should not remat after a peak
  EXPECT_THAT(instruction_names_in_order, Not(Contains("res_param_add.remat")));
  EXPECT_THAT(instruction_names_in_order, Not(Contains("constant_1.remat2")));

  // Should place constant_0.remat right before user op_1 to
  // minimize peak memory.
  EXPECT_THAT(instruction_names_in_order, Contains("constant_0.remat"));
  EXPECT_THAT(instruction_names_in_order, Contains("op_1"));

  EXPECT_THAT(std::find(instruction_names_in_order.begin(),
                        instruction_names_in_order.end(), "constant_0.remat") +
                  1,
              Eq(std::find(instruction_names_in_order.begin(),
                           instruction_names_in_order.end(), "op_1")));
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       PeakFirstRematerializesSmallValuesAndSubComputations) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

%call_convoluted (param_0: f32[1024], param_1: f32[1024]) -> f32[1024] {
  %constant_source_8 = f32[] constant(8)
  %constant_source_8_user = f32[1024]{0} broadcast(%constant_source_8), dimensions={}
  %param_0 = f32[1024]{0} parameter(0)
  %param_1 = f32[1024]{0} parameter(1)
  %res_param_add = f32[1024]{0} add(%param_0, %param_1)
  %constant.anon = f32[] constant(1)
  %constant_0 = f32[16384]{0} broadcast(%constant.anon), dimensions={}
  %op_1 = f32[16384]{0} tanh(%constant_0)
  %op_2 = f32[16384]{0} tanh(%op_1)
  %op_3 = f32[16384]{0} tanh(%op_2)
  %op_4 = f32[16384]{0} tanh(%op_3)
  %tan_res = f32[1024]{0} slice(%op_4), slice={[0:1024]}
  %res_1 = f32[1024]{0} add(%res_param_add, %tan_res)
  %res_3 = f32[1024]{0} add(%constant_source_8_user, %res_1)
  %constant_x = f32[1024]{0} broadcast(%constant_source_8), dimensions={}
  %constant_x_and_res_param_add = f32[1024]{0} add(%constant_x, %res_param_add)
  ROOT %res = f32[1024]{0} add(%res_3, %constant_x_and_res_param_add)
}

%call_comp (p: f32[1024], p_2: f32[1024]) -> f32[1024] {
  %p = f32[1024]{0} parameter(0)
  %p_2 = f32[1024]{0} parameter(1)
  %call_convoluted = f32[1024]{0} call(%p, %p_2), to_apply=%call_convoluted
  ROOT %n = f32[1024]{0} negate(%call_convoluted)
}

%add_mul_comp (p0: f32[], p1: f32[]) -> f32[1024] {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %p0_bcast = f32[1024]{0} broadcast(%p0), dimensions={}
  %p1_bcast = f32[1024]{0} broadcast(%p1), dimensions={}
  %res_comp = f32[1024]{0} call(%p0_bcast, %p1_bcast), to_apply=%call_comp
  ROOT %res_mul = f32[1024]{0} multiply(%res_comp, %res_comp)
}

ENTRY %entry (param.0: f32[], param.1: f32[]) -> f32[1024] {
  %param.0 = f32[] parameter(0)
  %param.1 = f32[] parameter(1)
  %res = f32[1024]{0} call(%param.0, %param.1), to_apply=%add_mul_comp
  ROOT %res_2 = f32[1024]{0} negate(%res)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));

  // Rematerialize with a low memory limit and min_remat_size.
  TF_ASSERT_OK_AND_ASSIGN(
      bool changed, RunHloRematerialization(
                        /*memory_limit_bytes=*/0, module.get(),
                        /*min_remat_size=*/0,
                        HloRematerialization::RematAlgorithm::kPeakPriority));

  EXPECT_TRUE(changed);
}

// Test that the rematerialization callback is called on the original and
// rematerialized instructions.
TEST_F(RecomputeAndCompressHloRematerializationTest, RematCallbackIsCalled) {
  const std::string& hlo_string = R"(
HloModule fusion, is_scheduled=true

%call_convoluted (param_0: f32[1024], param_1: f32[1024]) -> f32[1024] {
  %constant_source_8 = f32[] constant(8)
  %constant_source_8_user = f32[1024]{0} broadcast(%constant_source_8), dimensions={}
  %param_0 = f32[1024]{0} parameter(0)
  %param_1 = f32[1024]{0} parameter(1)
  %res_param_add = f32[1024]{0} add(%param_0, %param_1)
  %constant.anon = f32[] constant(1)
  %constant_0 = f32[16384]{0} broadcast(%constant.anon), dimensions={}
  %op_1 = f32[16384]{0} tanh(%constant_0)
  %op_2 = f32[16384]{0} tanh(%op_1)
  %op_3 = f32[16384]{0} tanh(%op_2)
  %op_4 = f32[16384]{0} tanh(%op_3)
  %tan_res = f32[1024]{0} slice(%op_4), slice={[0:1024]}
  %res_1 = f32[1024]{0} add(%res_param_add, %tan_res)
  %res_3 = f32[1024]{0} add(%constant_source_8_user, %res_1)
  %constant_x = f32[1024]{0} broadcast(%constant_source_8), dimensions={}
  %constant_x_and_res_param_add = f32[1024]{0} add(%constant_x, %res_param_add)
  ROOT %res = f32[1024]{0} add(%res_3, %constant_x_and_res_param_add)
}

%call_comp (p: f32[1024], p_2: f32[1024]) -> f32[1024] {
  %p = f32[1024]{0} parameter(0)
  %p_2 = f32[1024]{0} parameter(1)
  %call_convoluted = f32[1024]{0} call(%p, %p_2), to_apply=%call_convoluted
  ROOT %n = f32[1024]{0} negate(%call_convoluted)
}

%add_mul_comp (p0: f32[], p1: f32[]) -> f32[1024] {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %p0_bcast = f32[1024]{0} broadcast(%p0), dimensions={}
  %p1_bcast = f32[1024]{0} broadcast(%p1), dimensions={}
  %res_comp = f32[1024]{0} call(%p0_bcast, %p1_bcast), to_apply=%call_comp
  ROOT %res_mul = f32[1024]{0} multiply(%res_comp, %res_comp)
}

ENTRY %entry (param.0: f32[], param.1: f32[]) -> f32[1024] {
  %param.0 = f32[] parameter(0)
  %param.1 = f32[] parameter(1)
  %res = f32[1024]{0} call(%param.0, %param.1), to_apply=%add_mul_comp
  ROOT %res_2 = f32[1024]{0} negate(%res)
}
)";

  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));

  int64_t remat_group_id = 0;
  absl::flat_hash_map<std::string, int64_t> remat_group_id_map;
  absl::AnyInvocable<absl::Status(HloInstruction*, HloInstruction*)>
      rematerialization_callback =
          [&](HloInstruction* original, HloInstruction* remat) -> absl::Status {
    auto [it, inserted] =
        remat_group_id_map.try_emplace(original->name(), remat_group_id);
    const int64_t current_group_id = it->second;
    if (inserted) {
      remat_group_id++;
    }
    remat_group_id_map[remat->name()] = current_group_id;
    return absl::OkStatus();
  };
  TF_ASSERT_OK_AND_ASSIGN(
      bool changed,
      RunHloRematerialization(
          /*memory_limit_bytes=*/14 * 1024, module.get(),
          /*min_remat_size=*/0,
          /*remat_algorithm=*/
          HloRematerialization::RematAlgorithm::kAlwaysRemat,
          /*block_size_limit=*/1,
          /*on_rematerialized=*/std::move(rematerialization_callback)));
  EXPECT_TRUE(changed);

  // Hash map of original instruction name to vector of its rematerialized
  // instruction names.
  absl::flat_hash_map<std::string, std::vector<std::string>> remat_groups = {};
  for (const HloComputation* computation : module->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      absl::string_view instruction_name = instruction->name();

      size_t remat_pos = instruction_name.find(".remat");

      if (remat_pos != absl::string_view::npos) {
        // Extract the original name by taking the substring before ".remat".
        absl::string_view original_name = instruction_name.substr(0, remat_pos);
        remat_groups[original_name].push_back(std::string(instruction_name));
      }
    }
  }

  EXPECT_THAT(
      remat_groups,
      UnorderedElementsAre(
          Pair("constant_x", ElementsAre(HasSubstr("constant_x.remat"))),
          Pair("constant_source_8_user",
               ElementsAre(HasSubstr("constant_source_8_user.remat"))),
          Pair("res_param_add", ElementsAre(HasSubstr("res_param_add.remat"),
                                            HasSubstr("res_param_add.remat"))),
          Pair("p1_bcast", ElementsAre(HasSubstr("p1_bcast.remat"))),
          Pair("p0_bcast", ElementsAre(HasSubstr("p0_bcast.remat")))));

  // Check that the original and rematerialized instructions have the same
  // group id.
  for (const auto& [original_name, remat_names] : remat_groups) {
    auto original_it = remat_group_id_map.find(original_name);
    for (const auto& remat_name : remat_names) {
      auto remat_it = remat_group_id_map.find(remat_name);
      EXPECT_NE(original_it, remat_group_id_map.end())
          << "original: " << original_name;
      EXPECT_NE(remat_it, remat_group_id_map.end()) << "remat: " << remat_name;
      EXPECT_EQ(original_it->second, remat_it->second)
          << "original: " << original_name << " remat: " << remat_name;
    }
  }
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       PeakPriorityRematIgnoresDeadInstructionsInPlaceBefore) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(R"(
  HloModule fusion, is_scheduled=true

ENTRY %entry (param.0: f32[], param.1: f32[]) -> f32[1024] {
  %constant_source_8 = f32[] constant(8)
  %param_0 = f32[1024]{0} parameter(0)
  %param_1 = f32[1024]{0} parameter(1)
  %constant.anon = f32[] constant(1)
  %constant_0 = f32[16384]{0} broadcast(%constant.anon), dimensions={}
  %constant_1 = f32[16384]{0} broadcast(%constant.anon), dimensions={}
  %op_1 = f32[16384]{0} tanh(%constant_0)
  %op_2 = f32[16384]{0} tanh(%op_1)
  %op_3 = f32[16384]{0} add(%op_1, %op_2)
  %op_5 = f32[16384]{0} add(%op_3, %op_3)
  %op_6 = f32[16384]{0} add(%op_3, %op_5)
  %f4651 = f32[16384]{0} add(%constant_0, %constant_1)
  %f4653 = f32[16384]{0} add(%constant_0, %constant_1)
  %bitcast_f4651_f16 = f16[32768]{0} bitcast(%f4651)
  %bitcast_f4653_f16 = f16[32768]{0} bitcast(%f4653)
  %bitcast_f4653_f16_2 = f16[32768]{0} bitcast(%f4653)
  %f16_f_sum = f16[32768]{0} add(%bitcast_f4651_f16, %bitcast_f4651_f16)
  %f32_f_sum_bitcast = f32[16384]{0} bitcast(%f16_f_sum)
  %f16_f_sum_2 = f16[32768]{0} add(%bitcast_f4653_f16_2, %bitcast_f4653_f16_2)
  %f32_f_sum_bitcast_2 = f32[16384]{0} bitcast(%f16_f_sum_2)
  %tan_res = f32[1024]{0} slice(%op_6), slice={[0:1024]}
  %add_tan_res = f32[1024]{0} add(%tan_res, %tan_res)
  %add_tan_res_2 = f32[1024]{0} add(%add_tan_res, %add_tan_res)
  %add_tan_res_3 = f32[1024]{0} add(%add_tan_res_2, %add_tan_res)
  %add_tan_res_4 = f32[1024]{0} add(%add_tan_res_3, %add_tan_res)
  %add_tan_res_5 = f32[1024]{0} add(%add_tan_res_4, %add_tan_res)
  %add_tan_res_6 = f32[1024]{0} add(%add_tan_res_5, %add_tan_res)
  %add_tan_res_7 = f32[1024]{0} add(%add_tan_res_6, %add_tan_res)
  %res_param_add.remat = f32[1024]{0} add(%param_0, %param_1)
  %res_1 = f32[1024]{0} add(%res_param_add.remat, %add_tan_res_7)
  %constant_source_8_user.remat = f32[1024]{0} broadcast(%constant_source_8), dimensions={}
  %res_3 = f32[1024]{0} add(%constant_source_8_user.remat, %res_1)
  %constant_source_8_user_2.remat = f32[1024]{0} broadcast(%constant_source_8), dimensions={}
  %res_3_2 = f32[1024]{0} add(%constant_source_8_user_2.remat, %res_3)
  %constant_x = f32[1024]{0} broadcast(%constant_source_8), dimensions={}
  %constant_x_and_res_param_add = f32[1024]{0} add(%constant_x, %res_param_add.remat)
  %slice_f_sum_2 = f32[1024]{0} slice(%f32_f_sum_bitcast_2), slice={[0:1024]}
  %res_4 = f32[1024]{0} add(%res_3_2, %constant_x_and_res_param_add)
  %slice_f_sum = f32[1024]{0} slice(%f32_f_sum_bitcast), slice={[0:1024]}
  %tan_f4651 = f32[1024]{0} slice(%slice_f_sum), slice={[0:1024]}
  %tan_f4653 = f32[1024]{0} slice(%f4653), slice={[0:1024]}
  %res_5 = f32[1024]{0} add(%tan_f4651, %res_4)
  %res_6 = f32[1024]{0} add(%tan_f4653, %res_5)
  %res_7 = f32[1024]{0} add(%slice_f_sum, %res_6)
  %res_8 = f32[1024]{0} add(%slice_f_sum_2, %res_7)
  ROOT %res = f32[1024]{0} add(%res_3, %res_8)
}
)"));
  TF_ASSERT_OK_AND_ASSIGN(
      bool changed, RunHloRematerialization(
                        /*memory_limit_bytes=*/25 * 1024, module.get(),
                        /*min_remat_size=*/0,
                        HloRematerialization::RematAlgorithm::kPeakPriority,
                        /*block_size_limit=*/32));

  EXPECT_TRUE(changed);
  EXPECT_OK(verifier().Run(module.get()).status());

  absl::flat_hash_map<std::string, int> instruction_name_to_index;
  int instruction_index = 0;
  for (HloInstruction* instruction : module->schedule()
                                         .sequence(module->entry_computation())
                                         .instructions()) {
    instruction_name_to_index[instruction->name()] = instruction_index;
    instruction_index++;
  }

  EXPECT_THAT(instruction_name_to_index,
              AllOf(Contains(Key("f4653.remat")), Contains(Key("f4651.remat")),
                    Contains(Key("tan_f4653")), Contains(Key("op_1.remat")),
                    Contains(Key("op_6.remat"))));

  // Check that f4653.remat is placed immediately before a bitcast using it
  // instead of being placed in the old position of f.4651, which was killed by
  // rematerialization.
  EXPECT_THAT(instruction_name_to_index["f4653.remat"],
              Gt(instruction_name_to_index["f4651.remat"]));
  EXPECT_THAT(instruction_name_to_index["bitcast.remat.2"],
              Eq(instruction_name_to_index["f4653.remat"] + 1));
  EXPECT_THAT(module->entry_computation()
                  ->GetInstructionWithName("bitcast.remat.2")
                  ->operand(0)
                  ->name(),
              Eq("f4653.remat"));
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       PeakPriorityRematRemovesMultiBranchDeadIndirectUserTree) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
  HloModule fusion, is_scheduled=true

%fusion_computation (p0: f32[16384], p1: f32[16384]) -> (f32[16384], f32[16384]) {
  %p0 = f32[16384]{0} parameter(0)
  %p1 = f32[16384]{0} parameter(1)
  %add0 = f32[16384]{0} add(%p0, %p1)
  %add1 = f32[16384]{0} add(%p0, %p1)
  ROOT %t = (f32[16384]{0}, f32[16384]{0}) tuple(%add0, %add1)
}

ENTRY %entry {
  %c = f32[] constant(1.0)
  %c0 = f32[16384]{0} broadcast(%c), dimensions={}
  %c1 = f32[16384]{0} broadcast(%c), dimensions={}
  %f4651 = (f32[16384]{0}, f32[16384]{0}) fusion(%c0, %c1), kind=kLoop, calls=%fusion_computation
  %gte_0 = f32[16384]{0} get-tuple-element(%f4651), index=0
  %gte_1 = f32[16384]{0} get-tuple-element(%f4651), index=1
  %bitcast_0a = f16[32768]{0} bitcast(%gte_0)
  %bitcast_0b = f16[32768]{0} bitcast(%gte_0)
  %bitcast_1 = f16[32768]{0} bitcast(%gte_1)
  %b0 = f32[16384]{0} broadcast(%c), dimensions={}
  %b1 = f32[16384]{0} broadcast(%c), dimensions={}
  %peak = f32[16384]{0} add(%b0, %b1)
  %peak_small = f32[1024]{0} slice(%peak), slice={[0:1024]}
  %f16_sum_0 = f16[32768]{0} add(%bitcast_0a, %bitcast_0b)
  %f16_sum_1 = f16[32768]{0} add(%bitcast_1, %bitcast_1)
  %slice_0 = f16[1024]{0} slice(%f16_sum_0), slice={[0:1024]}
  %slice_1 = f16[1024]{0} slice(%f16_sum_1), slice={[0:1024]}
  %f32_0 = f32[1024]{0} convert(%slice_0)
  %f32_1 = f32[1024]{0} convert(%slice_1)
  %consumer = f32[1024]{0} add(%f32_0, %f32_1)
  ROOT %res = f32[1024]{0} add(%consumer, %peak_small)
}
)hlo"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloRematerialization(
                           /*memory_limit_bytes=*/250 * 1024, module.get(),
                           /*min_remat_size=*/0,
                           HloRematerialization::RematAlgorithm::kPeakPriority,
                           /*block_size_limit=*/32));

  EXPECT_TRUE(changed);
  EXPECT_OK(verifier().Run(module.get()).status());

  // Check that the original instruction and its multi-branch indirect user tree
  // (fusion -> {gte_0 -> {bitcast_0a, bitcast_0b}, gte_1 -> bitcast_1}) were
  // all cleanly deleted when killed by rematerialization.
  auto instruction_is_deleted = [&](absl::string_view name) {
    return module->entry_computation()->GetInstructionWithName(name) == nullptr;
  };
  EXPECT_TRUE(instruction_is_deleted("f4651"));
  EXPECT_TRUE(instruction_is_deleted("gte_0"));
  EXPECT_TRUE(instruction_is_deleted("gte_1"));
  EXPECT_TRUE(instruction_is_deleted("bitcast_0a"));
  EXPECT_TRUE(instruction_is_deleted("bitcast_0b"));
  EXPECT_TRUE(instruction_is_deleted("bitcast_1"));

  // Check that the rematerialized instruction exists.
  EXPECT_NE(module->entry_computation()->GetInstructionWithName("f4651.remat"),
            nullptr);

  // Check that the consumers were rewired to rematerialized bitcasts.
  const HloInstruction* f16_sum_0 =
      module->entry_computation()->GetInstructionWithName("f16_sum_0");
  ASSERT_NE(f16_sum_0, nullptr);
  EXPECT_THAT(f16_sum_0->operand(0)->name(), StartsWith("bitcast.remat"));
  EXPECT_THAT(f16_sum_0->operand(1)->name(), StartsWith("bitcast.remat"));

  const HloInstruction* f16_sum_1 =
      module->entry_computation()->GetInstructionWithName("f16_sum_1");
  ASSERT_NE(f16_sum_1, nullptr);
  EXPECT_THAT(f16_sum_1->operand(0)->name(), StartsWith("bitcast.remat"));
  EXPECT_THAT(f16_sum_1->operand(1)->name(), StartsWith("bitcast.remat"));
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       PeakPriorityRematPreservesInstructionWithLiveEarlyUse) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
  HloModule fusion, is_scheduled=true

%fusion_computation (p0: f32[16384], p1: f32[16384]) -> (f32[16384], f32[16384]) {
  %p0 = f32[16384]{0} parameter(0)
  %p1 = f32[16384]{0} parameter(1)
  %add0 = f32[16384]{0} add(%p0, %p1)
  %add1 = f32[16384]{0} add(%p0, %p1)
  ROOT %t = (f32[16384]{0}, f32[16384]{0}) tuple(%add0, %add1)
}

ENTRY %entry {
  %c = f32[] constant(1.0)
  %c0 = f32[16384]{0} broadcast(%c), dimensions={}
  %c1 = f32[16384]{0} broadcast(%c), dimensions={}
  %f4651 = (f32[16384]{0}, f32[16384]{0}) fusion(%c0, %c1), kind=kLoop, calls=%fusion_computation
  %gte_0 = f32[16384]{0} get-tuple-element(%f4651), index=0
  %bitcast_0 = f16[32768]{0} bitcast(%gte_0)
  %early_sum = f16[32768]{0} add(%bitcast_0, %bitcast_0)
  %early_slice = f16[1024]{0} slice(%early_sum), slice={[0:1024]}
  %early_use = f16[1024]{0} custom-call(%early_slice), custom_call_target="LiveUser"
  %b0 = f32[16384]{0} broadcast(%c), dimensions={}
  %b1 = f32[16384]{0} broadcast(%c), dimensions={}
  %peak = f32[16384]{0} add(%b0, %b1)
  %peak_small = f32[1024]{0} slice(%peak), slice={[0:1024]}
  %late_sum = f16[32768]{0} add(%bitcast_0, %bitcast_0)
  %late_slice = f16[1024]{0} slice(%late_sum), slice={[0:1024]}
  %early_f32 = f32[1024]{0} convert(%early_use)
  %late_f32 = f32[1024]{0} convert(%late_slice)
  %sum = f32[1024]{0} add(%early_f32, %late_f32)
  ROOT %res = f32[1024]{0} add(%sum, %peak_small)
}
)hlo"));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloRematerialization(
                           /*memory_limit_bytes=*/250 * 1024, module.get(),
                           /*min_remat_size=*/0,
                           HloRematerialization::RematAlgorithm::kPeakPriority,
                           /*block_size_limit=*/32));

  EXPECT_TRUE(changed);
  EXPECT_OK(verifier().Run(module.get()).status());

  // Check that the original fusion and bitcast are NOT deleted because
  // early_sum still consumes bitcast_0 before the peak.
  EXPECT_NE(module->entry_computation()->GetInstructionWithName("f4651"),
            nullptr);
  EXPECT_NE(module->entry_computation()->GetInstructionWithName("bitcast_0"),
            nullptr);

  // Check that the rematerialized instruction exists.
  EXPECT_NE(module->entry_computation()->GetInstructionWithName("f4651.remat"),
            nullptr);

  // Check that early_sum uses the original instruction, while late_sum
  // has been rewired to the rematerialized instruction.
  const HloInstruction* early_sum =
      module->entry_computation()->GetInstructionWithName("early_sum");
  ASSERT_NE(early_sum, nullptr);
  EXPECT_EQ(early_sum->operand(0)->name(), "bitcast_0");
  EXPECT_EQ(early_sum->operand(1)->name(), "bitcast_0");

  const HloInstruction* late_sum =
      module->entry_computation()->GetInstructionWithName("late_sum");
  ASSERT_NE(late_sum, nullptr);
  EXPECT_EQ(late_sum->operand(0)->name(), "bitcast.remat");
  EXPECT_THAT(late_sum->operand(1)->name(), StartsWith("bitcast.remat"));
}

// Verifies that InsertAfterInstructions breaks ties among items sharing the
// maximum position number by inserting after the last one in list order.
TEST_F(RecomputeAndCompressHloRematerializationTest,
       InsertAfterInstructionsBreaksEqualPositionTies) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule tie_break

ENTRY %entry (p: f32[4]) -> f32[4] {
  %p = f32[4]{0} parameter(0)
  %a = f32[4]{0} negate(%p)
  %b = f32[4]{0} negate(%a)
  ROOT %c = f32[4]{0} negate(%b)
}
)hlo"));
  HloComputation* entry = module->entry_computation();
  HloInstruction* p_inst = entry->GetInstructionWithName("p");
  HloInstruction* a_inst = entry->GetInstructionWithName("a");
  HloInstruction* b_inst = entry->GetInstructionWithName("b");
  HloInstruction* c_inst = entry->GetInstructionWithName("c");
  ASSERT_NE(p_inst, nullptr);
  ASSERT_NE(a_inst, nullptr);
  ASSERT_NE(b_inst, nullptr);
  ASSERT_NE(c_inst, nullptr);

  HloRematInstructionList list(
      HloInstructionSequence({p_inst, a_inst, b_inst, c_inst}));
  HloRematItem* a = list.GetItem(a_inst);
  HloRematItem* b = list.GetItem(b_inst);

  auto make_item = [&](absl::string_view name) {
    HloInstruction* inst =
        entry->AddInstruction(HloInstruction::CreateUnary(
                                  p_inst->shape(), HloOpcode::kNegate, p_inst),
                              name);
    return list.CreateItem(inst);
  };
  // Insert t1 and t2 before b so t1, t2, and b all share b's position number:
  // [p(0), a(1), t1(2), t2(2), b(2), c(3)].
  HloRematItem* t1 = make_item("t1");
  HloRematItem* t2 = make_item("t2");
  list.InsertBeforeInstructions(t1, {b});
  list.InsertBeforeInstructions(t2, {b});

  // t1 and t2 tie at the max position (2), with b also sharing position 2
  // after them. Scanning forward reaches b, then walking backward lands on t2.
  HloRematItem* after_t2 = make_item("after_t2");
  list.InsertAfterInstructions(after_t2, {a, t1, t2});

  // When b itself is in after_instructions after t1, insert after b rather
  // than stopping at the first max-position item t1.
  HloRematItem* after_b = make_item("after_b");
  list.InsertAfterInstructions(after_b, {t1, b, a});

  std::vector<std::string> order;
  for (HloRematItem* item = list.first(); item != nullptr;
       item = list.next(item)) {
    order.push_back(std::string(item->instruction->name()));
  }
  EXPECT_THAT(order, ElementsAre("p", "a", "t1", "t2", "after_t2", "b",
                                 "after_b", "c"));
}

// Verifies that CompressInstruction places the compressed copy after the latest
// placed user of the original instruction rather than immediately after its
// definition, avoiding overlapping live ranges across earlier placed uses.
TEST_F(RecomputeAndCompressHloRematerializationTest,
       CompressInstructionPlacedAfterLastPlacedUser) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule compress_place, is_scheduled=true

ENTRY %entry (p: f32[8,256]{0,1}) -> f32[16] {
  %p = f32[8,256]{0,1} parameter(0)
  %x = f32[8,256]{0,1} add(%p, %p)
  %mid = f32[1536]{0} custom-call(%p), custom_call_target="Mid"
  %early_use = f32[16]{0} custom-call(%x, %mid), custom_call_target="EarlyUse"
  %peak = f32[2048]{0} custom-call(%early_use), custom_call_target="Peak"
  %peak_small = f32[16]{0} custom-call(%peak), custom_call_target="PeakSmall"
  ROOT %late_use = f32[16]{0} custom-call(%x, %peak_small), custom_call_target="LateUse"
}
)hlo"));
  // Model layout {0,1} as 8 KiB (padded) and compact layout {1,0} as 4 KiB.
  auto shape_size_func = [](const Shape& shape) -> int64_t {
    if (shape.IsArray() && shape.dimensions().size() == 2 &&
        shape.has_layout() && shape.layout().minor_to_major(0) == 1) {
      return ShapeUtil::ByteSizeOf(shape) / 2;
    }
    return ShapeUtil::ByteSizeOf(shape);
  };
  auto compact_shape_func = [](const Shape& shape) -> absl::StatusOr<Shape> {
    if (shape.IsArray() && shape.dimensions().size() == 2) {
      Shape compact = shape;
      *compact.mutable_layout() = LayoutUtil::MakeLayout({1, 0});
      return compact;
    }
    return shape;
  };

  HloCostAnalysis cost_analysis(shape_size_func);
  HloRematerialization::RematerializationModeConfig config(
      /*recompute=*/false, /*compress=*/true, /*host_offload=*/false);
  HloRematerialization::Options options(
      cost_analysis, config, /*memory_limit_bytes=*/15 * 1024,
      /*block_size_limit=*/1, /*block_rematerialization_factor=*/1,
      /*min_remat_size=*/0, compact_shape_func,
      /*host_memory_offload_config=*/std::nullopt,
      /*async_computation_parallelism=*/{},
      HloRematerialization::RematAlgorithm::kPeakPriority);
  HloRematerialization::RematerializationSizes sizes;
  HloRematerialization remat(options, sizes);
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      remat.Run(module.get(), {HloInstruction::kMainExecutionThread}));
  EXPECT_TRUE(changed);
  EXPECT_OK(verifier().Run(module.get()).status());

  absl::flat_hash_map<std::string, int> index_by_name;
  int idx = 0;
  for (const HloInstruction* inst : module->schedule()
                                        .sequence(module->entry_computation())
                                        .instructions()) {
    index_by_name[std::string(inst->name())] = idx++;
  }
  ASSERT_TRUE(index_by_name.contains("x.remat_compressed"));
  ASSERT_TRUE(index_by_name.contains("early_use"));
  ASSERT_TRUE(index_by_name.contains("peak"));
  EXPECT_GT(index_by_name["x.remat_compressed"], index_by_name["early_use"]);
  EXPECT_LT(index_by_name["x.remat_compressed"], index_by_name["peak"]);
  // Peak must stay <= 15 KiB (x=8K + mid=6K = 14K; placing compressed before
  // mid would spike to 8K + 4K + 6K = 18K).
  EXPECT_LE(sizes.after_bytes, 15 * 1024);
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       PeakFirstRematerializesAtSamePeak) {
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(R"(
HloModule fusion, is_scheduled=true

%call_convoluted (param_0: f32[1024], param_1: f32[1024]) -> f32[1024] {
  %constant_source_8 = f32[] constant(8)
  %constant_source_8_user = f32[1024]{0} broadcast(%constant_source_8), dimensions={}
  %param_0 = f32[1024]{0} parameter(0)
  %constant_source_8_user_2 = f32[1024]{0} broadcast(%constant_source_8), dimensions={}
  %param_1 = f32[1024]{0} parameter(1)
  %res_param_add = f32[1024]{0} add(%param_0, %param_1)
  %constant.anon = f32[] constant(1)
  %constant_0 = f32[16384]{0} broadcast(%constant.anon), dimensions={}
  %op_1 = f32[16384]{0} tanh(%constant_0)
  %op_2 = f32[16384]{0} tanh(%op_1)
  %op_3 = f32[16384]{0} tanh(%op_2)
  %op_4 = f32[16384]{0} tanh(%op_3)
  %tan_res = f32[1024]{0} slice(%op_4), slice={[0:1024]}
  %res_1 = f32[1024]{0} add(%res_param_add, %tan_res)
  %res_3 = f32[1024]{0} add(%constant_source_8_user, %res_1)
  %res_3_2 = f32[1024]{0} add(%constant_source_8_user_2, %res_3)
  %constant_x = f32[1024]{0} broadcast(%constant_source_8), dimensions={}
  %constant_x_and_res_param_add = f32[1024]{0} add(%constant_x, %res_param_add)
  %res_4 = f32[1024]{0} add(%res_3_2, %constant_x_and_res_param_add)
  ROOT %res = f32[1024]{0} add(%res_3, %res_4)
}

%call_comp (p: f32[1024], p_2: f32[1024]) -> f32[1024] {
  %p = f32[1024]{0} parameter(0)
  %p_2 = f32[1024]{0} parameter(1)
  %call_convoluted = f32[1024]{0} call(%p, %p_2), to_apply=%call_convoluted
  ROOT %n = f32[1024]{0} negate(%call_convoluted)
}

%add_mul_comp (p0: f32[], p1: f32[]) -> f32[1024] {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %p0_bcast = f32[1024]{0} broadcast(%p0), dimensions={}
  %p1_bcast = f32[1024]{0} broadcast(%p1), dimensions={}
  %res_comp = f32[1024]{0} call(%p0_bcast, %p1_bcast), to_apply=%call_comp
  ROOT %res_mul = f32[1024]{0} multiply(%res_comp, %res_comp)
}

ENTRY %entry (param.0: f32[], param.1: f32[]) -> f32[1024] {
  %param.0 = f32[] parameter(0)
  %param.1 = f32[] parameter(1)
  %res = f32[1024]{0} call(%param.0, %param.1), to_apply=%add_mul_comp
  ROOT %res_2 = f32[1024]{0} negate(%res)
}
)"));

  // Rematerialize with a low memory limit and min_remat_size.
  EXPECT_THAT(RunHloRematerialization(
                  /*memory_limit_bytes=*/0, module.get(),
                  /*min_remat_size=*/0,
                  HloRematerialization::RematAlgorithm::kPeakPriority),
              IsOkAndHolds(true));

  const std::vector<HloInstruction*>& call_convoluted_instructions =
      module->schedule()
          .sequence(module->GetComputationWithName("call_convoluted"))
          .instructions();

  EXPECT_THAT(call_convoluted_instructions,
              AllOf(
                  // Should remat a large instruction.
                  Not(Contains(Property(&HloInstruction::name,
                                        StrEq("constant_source_8_user")))),
                  // Should not remat after a peak
                  Not(Contains(Property(&HloInstruction::name,
                                        StrEq("constant_x.remat2")))),
                  // Should remat both constant_source_8_user even with them
                  // being associated with the same peak.
                  Contains(Property(&HloInstruction::name,
                                    StrEq("constant_source_8_user.remat"))),
                  Contains(Property(&HloInstruction::name,
                                    StrEq("constant_source_8_user_2.remat")))));
}

// Returns a module in which %src is used after each of two peaks, Peak1
// (144 KiB) and then Peak2 (128 KiB). %src is also used before Peak1 if
// `used_before_peak1`, so that recomputing it at Peak1 is not a move.
std::string TwoPeaksHlo(bool used_before_peak1) {
  return absl::Substitute(R"hlo(
HloModule two_peaks, is_scheduled=true

ENTRY %entry (p0: f32[]) -> f32[16] {
  %p0 = f32[] parameter(0)
  %src = f32[16384]{0} broadcast(%p0), dimensions={}
  %use0 = f32[16]{0} custom-call($0), custom_call_target="Use0"
  %peak1 = f32[36864]{0} custom-call(%use0), custom_call_target="Peak1"
  %peak1_small = f32[16]{0} custom-call(%peak1), custom_call_target="Peak1Small"
  %use1 = f32[16]{0} custom-call(%src, %peak1_small), custom_call_target="Use1"
  %peak2 = f32[32768]{0} custom-call(%use1), custom_call_target="Peak2"
  %peak2_small = f32[16]{0} custom-call(%peak2), custom_call_target="Peak2Small"
  %use2 = f32[16]{0} custom-call(%src, %peak2_small), custom_call_target="Use2"
  %s01 = f32[16]{0} add(%use0, %use1)
  ROOT %out = f32[16]{0} add(%s01, %use2)
}
)hlo",
                          used_before_peak1 ? "%src" : "%p0");
}

// TwoPeaksHlo peaks at ~144 KiB if %src (64 KiB) is rematerialized at both
// peaks and at ~192 KiB if it is rematerialized at Peak1 only.
constexpr int64_t kTwoPeaksMemoryLimit = 152 * 1024;

TEST_F(RecomputeAndCompressHloRematerializationTest,
       PeakPriorityRematsRecomputedInstructionAgainIfEnabled) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(TwoPeaksHlo(/*used_before_peak1=*/true)));
  HloRematerialization::RematerializationSizes sizes;
  EXPECT_THAT(RunHloRematerialization(
                  kTwoPeaksMemoryLimit, module.get(), /*min_remat_size=*/0,
                  HloRematerialization::RematAlgorithm::kPeakPriority,
                  /*block_size_limit=*/1, /*on_rematerialized=*/nullptr, &sizes,
                  /*alias_info=*/nullptr, /*execution_threads=*/{},
                  /*remat_recomputed_instructions=*/true),
              IsOkAndHolds(true));
  EXPECT_OK(verifier().Run(module.get()).status());

  EXPECT_LE(sizes.after_bytes, kTwoPeaksMemoryLimit);
  EXPECT_NE(FindInstruction(module.get(), "use1")->operand(0),
            FindInstruction(module.get(), "use2")->operand(0));
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       PeakPriorityDoesNotRematRecomputedInstructionAgainByDefault) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(TwoPeaksHlo(/*used_before_peak1=*/true)));
  HloRematerialization::RematerializationSizes sizes;
  EXPECT_THAT(
      RunHloRematerialization(
          kTwoPeaksMemoryLimit, module.get(), /*min_remat_size=*/0,
          HloRematerialization::RematAlgorithm::kPeakPriority,
          /*block_size_limit=*/1, /*on_rematerialized=*/nullptr, &sizes),
      IsOkAndHolds(true));

  EXPECT_GT(sizes.after_bytes, kTwoPeaksMemoryLimit);
  EXPECT_EQ(FindInstruction(module.get(), "use1")->operand(0),
            FindInstruction(module.get(), "use2")->operand(0));
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       PeakPriorityDoesNotRematMovedInstructionAgain) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(TwoPeaksHlo(/*used_before_peak1=*/false)));
  HloRematerialization::RematerializationSizes sizes;
  EXPECT_THAT(RunHloRematerialization(
                  kTwoPeaksMemoryLimit, module.get(), /*min_remat_size=*/0,
                  HloRematerialization::RematAlgorithm::kPeakPriority,
                  /*block_size_limit=*/1, /*on_rematerialized=*/nullptr, &sizes,
                  /*alias_info=*/nullptr, /*execution_threads=*/{},
                  /*remat_recomputed_instructions=*/true),
              IsOkAndHolds(true));

  // Recomputing %src at Peak1 is a move, so it is not recomputed at Peak2.
  EXPECT_EQ(FindInstruction(module.get(), "src"), nullptr);
  EXPECT_GT(sizes.after_bytes, kTwoPeaksMemoryLimit);
  EXPECT_EQ(FindInstruction(module.get(), "use1")->operand(0),
            FindInstruction(module.get(), "use2")->operand(0));
}

class TestHloRematerialization : public HloRematerialization {
 public:
  using HloRematerialization::HloRematerialization;
  using HloRematerialization::start_time_;
  using HloRematerialization::warned_too_little_progress_;
  using HloRematerialization::warned_too_long_;

  bool simulate_long_run_ = false;

  absl::StatusOr<RematAlgorithmFunction> GetRematAlgorithmFunction(
      RematAlgorithm remat_algorithm) override {
    if (simulate_long_run_) {
      ABSL_ASSIGN_OR_RETURN(
          RematAlgorithmFunction base_func,
          HloRematerialization::GetRematAlgorithmFunction(remat_algorithm));
      return
          [this, base_func = std::move(base_func)](
              HloComputation* computation, HloSchedule* schedule,
              int64_t memory_limit_bytes, int64_t min_remat_size,
              const absl::flat_hash_set<absl::string_view>& execution_threads)
              -> absl::StatusOr<bool> {
            start_time_ = absl::Now() - absl::Minutes(5);
            return base_func(computation, schedule, memory_limit_bytes,
                             min_remat_size, execution_threads);
          };
    }
    return HloRematerialization::GetRematAlgorithmFunction(remat_algorithm);
  }
};

TEST_F(RecomputeAndCompressHloRematerializationTest, WarningWhenTakingTooLong) {
  auto module = CreateNewVerifiedModule();
  module->AddEntryComputation(MakeRematerializableComputation());

  // Set memory limit low enough to trigger rematerialization.
  int64_t memory_limit_bytes = 12 * 1024;
  int block_size_limit = 1;

  HloMemoryScheduler scheduler(&alias_info_, [](const BufferValue& buffer) {
    return ByteSizeOf(buffer.shape());
  });
  EXPECT_OK(scheduler.Run(module.get()).status());

  HloRematerialization::RematerializationModeConfig config(
      /*recompute=*/true, /*compress=*/true, /*host_offload=*/false);
  auto shape_size_func = [](const Shape& shape) { return ByteSizeOf(shape); };
  HloCostAnalysis cost_analysis(shape_size_func);
  HloRematerialization::Options options(
      cost_analysis, config, memory_limit_bytes, block_size_limit,
      /*block_rematerialization_factor=*/1, /*min_remat_size=*/0,
      /*compact_shape_function=*/nullptr,
      /*host_memory_offload_config=*/std::nullopt,
      /*async_computation_parallelism=*/{},
      /*remat_algorithm=*/
      HloRematerialization::RematAlgorithm::kAlwaysRemat);
  HloRematerialization::RematerializationSizes sizes;

  TestHloRematerialization remat(options, sizes);
  // Enable mock long run behavior to set start_time_ inside the algorithm
  // execution.
  remat.simulate_long_run_ = true;
  remat.warned_too_long_ = false;

  absl::StatusOr<bool> result = remat.Run(module.get());
  EXPECT_OK(result.status());
  EXPECT_TRUE(remat.warned_too_long_);
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       WarningWhenTooLittleProgress) {
  // Use the module from PeakFirstRematerializesAtSamePeak, but with larger tanh
  // shapes (131072 instead of 16384) to make peak memory around 1MB, so saving
  // 4KB (c8_u) is < 1% and triggers the progress warning.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule fusion, is_scheduled=true

%call_convoluted (param_0: f32[1024], param_1: f32[1024]) -> f32[1024] {
  %c8 = f32[] constant(8)
  %c8_u = f32[1024]{0} broadcast(%c8), dimensions={}
  %param_0 = f32[1024]{0} parameter(0)
  %c8_u2 = f32[1024]{0} broadcast(%c8), dimensions={}
  %param_1 = f32[1024]{0} parameter(1)
  %res_param_add = f32[1024]{0} add(%param_0, %param_1)
  %constant.anon = f32[] constant(1)
  %constant_0 = f32[131072]{0} broadcast(%constant.anon), dimensions={}
  %op_1 = f32[131072]{0} tanh(%constant_0)
  %op_2 = f32[131072]{0} tanh(%op_1)
  %op_3 = f32[131072]{0} tanh(%op_2)
  %op_4 = f32[131072]{0} tanh(%op_3)
  %tan_res = f32[1024]{0} slice(%op_4), slice={[0:1024]}
  %res_1 = f32[1024]{0} add(%res_param_add, %tan_res)
  %res_3 = f32[1024]{0} add(%c8_u, %res_1)
  %res_3_2 = f32[1024]{0} add(%c8_u2, %res_3)
  %constant_x = f32[1024]{0} broadcast(%c8), dimensions={}
  %cx_add = f32[1024]{0} add(%constant_x, %res_param_add)
  %res_4 = f32[1024]{0} add(%res_3_2, %cx_add)
  ROOT %res = f32[1024]{0} add(%res_3, %res_4)
}

%call_comp (p: f32[1024], p_2: f32[1024]) -> f32[1024] {
  %p = f32[1024]{0} parameter(0)
  %p_2 = f32[1024]{0} parameter(1)
  %call_convoluted = f32[1024]{0} call(%p, %p_2), to_apply=%call_convoluted
  ROOT %n = f32[1024]{0} negate(%call_convoluted)
}

%add_mul_comp (p0: f32[], p1: f32[]) -> f32[1024] {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %p0_bcast = f32[1024]{0} broadcast(%p0), dimensions={}
  %p1_bcast = f32[1024]{0} broadcast(%p1), dimensions={}
  %res_comp = f32[1024]{0} call(%p0_bcast, %p1_bcast), to_apply=%call_comp
  ROOT %res_mul = f32[1024]{0} multiply(%res_comp, %res_comp)
}

ENTRY %entry (param.0: f32[], param.1: f32[]) -> f32[1024] {
  %param.0 = f32[] parameter(0)
  %param.1 = f32[] parameter(1)
  %res = f32[1024]{0} call(%param.0, %param.1), to_apply=%add_mul_comp
  ROOT %res_2 = f32[1024]{0} negate(%res)
}
)"));

  int64_t memory_limit_bytes = 0;
  int block_size_limit = 1;

  HloRematerialization::RematerializationModeConfig config(
      /*recompute=*/true, /*compress=*/true, /*host_offload=*/false);
  auto shape_size_func = [](const Shape& shape) { return ByteSizeOf(shape); };
  HloCostAnalysis cost_analysis(shape_size_func);
  HloRematerialization::Options options(
      cost_analysis, config, memory_limit_bytes, block_size_limit,
      /*block_rematerialization_factor=*/1, /*min_remat_size=*/0,
      /*compact_shape_function=*/nullptr,
      /*host_memory_offload_config=*/std::nullopt,
      /*async_computation_parallelism=*/{},
      /*remat_algorithm=*/
      HloRematerialization::RematAlgorithm::kPeakPriority);
  HloRematerialization::RematerializationSizes sizes;

  TestHloRematerialization remat(options, sizes);
  remat.warned_too_little_progress_ = false;

  absl::StatusOr<bool> result = remat.Run(module.get());
  EXPECT_OK(result.status());
  EXPECT_TRUE(remat.warned_too_little_progress_);
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       EntryComputationWithExcludedExecutionThreadDoesNotCrash) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule module, is_scheduled=true

ENTRY %main {
  %param.0 = f32[1024] parameter(0)
  ROOT %res = f32[1024] negate(%param.0)
}, execution_thread="host"
)"));

  int64_t memory_limit_bytes = 10000;
  int block_size_limit = 1;

  HloRematerialization::RematerializationModeConfig config(
      /*recompute=*/true, /*compress=*/true, /*host_offload=*/false);
  auto shape_size_func = [](const Shape& shape) { return ByteSizeOf(shape); };
  HloCostAnalysis cost_analysis(shape_size_func);
  HloRematerialization::Options options(
      cost_analysis, config, memory_limit_bytes, block_size_limit,
      /*block_rematerialization_factor=*/1, /*min_remat_size=*/0,
      /*compact_shape_function=*/nullptr,
      /*host_memory_offload_config=*/std::nullopt,
      /*async_computation_parallelism=*/{},
      /*remat_algorithm=*/
      HloRematerialization::RematAlgorithm::kPeakPriority);
  HloRematerialization::RematerializationSizes sizes;

  HloRematerialization remat(options, sizes);
  EXPECT_OK(remat.Run(module.get(), /*execution_threads=*/{"device"}).status());
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       DuplicateOperandLoopFusion) {
  const std::string& hlo_string = R"hlo(
HloModule DuplicateOperandLoopFusion, is_scheduled=true

%fused_producer {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %p2 = f32[] parameter(2)
  %bcast0 = f32[16384]{0} broadcast(%p0), dimensions={}
  %bcast1 = f32[16384]{0} broadcast(%p1), dimensions={}
  %bcast2 = f32[16384]{0} broadcast(%p2), dimensions={}
  ROOT %producer_tuple = (f32[16384]{0}, f32[16384]{0}, f32[16384]{0}) tuple(%bcast0, %bcast1, %bcast2)
}

%add_comp {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %add = f32[] add(%p0, %p1)
}

%fused_computation (param_0: (f32[16384], f32[16384], f32[16384]), param_1: (f32[16384], f32[16384], f32[16384])) -> f32[16384] {
  %param_0 = (f32[16384]{0}, f32[16384]{0}, f32[16384]{0}) parameter(0)
  %param_1 = (f32[16384]{0}, f32[16384]{0}, f32[16384]{0}) parameter(1)
  %gte0 = f32[16384]{0} get-tuple-element(%param_0), index=0
  %gte1 = f32[16384]{0} get-tuple-element(%param_1), index=1
  ROOT %add = f32[16384]{0} add(%gte0, %gte1)
}

ENTRY %entry {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %p2 = f32[] parameter(2)
  %tuple = (f32[16384]{0}, f32[16384]{0}, f32[16384]{0}) fusion(%p0, %p1, %p2), kind=kLoop, calls=%fused_producer
  %early_gte0 = f32[16384]{0} get-tuple-element(%tuple), index=0
  %early_gte1 = f32[16384]{0} get-tuple-element(%tuple), index=1
  %early_add = f32[16384]{0} add(%early_gte0, %early_gte1)
  %broadcast_peak = f32[16384]{0} broadcast(%p0), dimensions={}
  %mid_add = f32[16384]{0} add(%early_add, %broadcast_peak)
  %c0 = f32[] constant(0)
  %reduce = f32[] reduce(%mid_add, %c0), dimensions={0}, to_apply=%add_comp
  %fusion = f32[16384]{0} fusion(%tuple, %tuple), kind=kLoop, calls=%fused_computation
  ROOT %out = (f32[], f32[16384]{0}) tuple(%reduce, %fusion)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloRematerialization::RematerializationSizes sizes;
  constexpr int64_t kMemoryLimitBytes = 270 * 1024;
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloRematerialization(
                           kMemoryLimitBytes, module.get(),
                           /*min_remat_size=*/0,
                           HloRematerialization::RematAlgorithm::kAlwaysRemat,
                           /*block_size_limit=*/1,
                           /*on_rematerialized=*/nullptr, &sizes));
  EXPECT_TRUE(changed);

  // Initial memory pressure exceeded the limit, requiring rematerialization.
  EXPECT_GT(sizes.before_bytes, kMemoryLimitBytes);

  // Rematerialization reduced the memory footprint below the limit.
  EXPECT_GT(sizes.before_bytes, sizes.after_bytes);
  EXPECT_LE(sizes.after_bytes, kMemoryLimitBytes);

  const std::vector<HloInstruction*>& instructions =
      module->schedule().sequence(module->entry_computation()).instructions();

  // The tuple fusion should have been rematerialized, while retaining the
  // original tuple instruction for pre-peak consumers.
  EXPECT_THAT(
      instructions,
      AllOf(Contains(Property(&HloInstruction::name, StrEq("tuple"))),
            Contains(Property(&HloInstruction::name, StrEq("tuple.remat"))),
            Contains(Property(&HloInstruction::name, StrEq("fusion")))));

  // Pre-peak consumers still use the original tuple instruction.
  const HloInstruction* early_gte0 =
      module->entry_computation()->GetInstructionWithName("early_gte0");
  ASSERT_NE(early_gte0, nullptr);
  EXPECT_EQ(early_gte0->operand(0)->name(), "tuple");

  const HloInstruction* early_gte1 =
      module->entry_computation()->GetInstructionWithName("early_gte1");
  ASSERT_NE(early_gte1, nullptr);
  EXPECT_EQ(early_gte1->operand(0)->name(), "tuple");

  // The consumer loop fusion with duplicate operands now uses the
  // rematerialized tuple instruction for both operands.
  const HloInstruction* fusion =
      module->entry_computation()->GetInstructionWithName("fusion");
  ASSERT_NE(fusion, nullptr);
  EXPECT_EQ(fusion->operand(0)->name(), "tuple.remat");
  EXPECT_EQ(fusion->operand(1)->name(), "tuple.remat");

  // The rematerialized instruction should be placed immediately before the
  // consumer fusion in the schedule.
  auto remat_it = absl::c_find_if(instructions, [](const HloInstruction* inst) {
    return inst->name() == "tuple.remat";
  });
  ASSERT_NE(remat_it, instructions.end());
  ASSERT_NE(std::next(remat_it), instructions.end());
  EXPECT_EQ(*std::next(remat_it), fusion);

  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       LoopFusionRootParameterOutput) {
  const std::string& hlo_string = R"hlo(
HloModule LoopFusionRootParameterOutput, is_scheduled=true

%fused_producer {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %p2 = f32[] parameter(2)
  %bcast0 = f32[16384]{0} broadcast(%p0), dimensions={}
  %bcast1 = f32[16384]{0} broadcast(%p1), dimensions={}
  %bcast2 = f32[16384]{0} broadcast(%p2), dimensions={}
  ROOT %producer_tuple = (f32[16384]{0}, f32[16384]{0}, f32[16384]{0}) tuple(%bcast0, %bcast1, %bcast2)
}

%add_comp {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %add = f32[] add(%p0, %p1)
}

%fused_root_consumer (param: (f32[16384], f32[16384], f32[16384])) -> f32[16384] {
  %param = (f32[16384]{0}, f32[16384]{0}, f32[16384]{0}) parameter(0)
  ROOT %gte0 = f32[16384]{0} get-tuple-element(%param), index=0
}

ENTRY %entry {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %p2 = f32[] parameter(2)
  %tuple = (f32[16384]{0}, f32[16384]{0}, f32[16384]{0}) fusion(%p0, %p1, %p2), kind=kLoop, calls=%fused_producer
  %early_gte0 = f32[16384]{0} get-tuple-element(%tuple), index=0
  %early_gte1 = f32[16384]{0} get-tuple-element(%tuple), index=1
  %early_add = f32[16384]{0} add(%early_gte0, %early_gte1)
  %broadcast_peak = f32[16384]{0} broadcast(%p0), dimensions={}
  %mid_add = f32[16384]{0} add(%early_add, %broadcast_peak)
  %c0 = f32[] constant(0)
  %reduce = f32[] reduce(%mid_add, %c0), dimensions={0}, to_apply=%add_comp
  %consumer_fusion = f32[16384]{0} fusion(%tuple), kind=kLoop, calls=%fused_root_consumer
  ROOT %out = (f32[], f32[16384]{0}) tuple(%reduce, %consumer_fusion)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloRematerialization::RematerializationSizes sizes;
  constexpr int64_t kMemoryLimitBytes = 270 * 1024;
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloRematerialization(
                           kMemoryLimitBytes, module.get(),
                           /*min_remat_size=*/0,
                           HloRematerialization::RematAlgorithm::kAlwaysRemat,
                           /*block_size_limit=*/1,
                           /*on_rematerialized=*/nullptr, &sizes));
  EXPECT_TRUE(changed);

  EXPECT_GT(sizes.before_bytes, kMemoryLimitBytes);
  EXPECT_GT(sizes.before_bytes, sizes.after_bytes);
  EXPECT_LE(sizes.after_bytes, kMemoryLimitBytes);

  const std::vector<HloInstruction*>& instructions =
      module->schedule().sequence(module->entry_computation()).instructions();

  EXPECT_THAT(
      instructions,
      AllOf(
          Contains(Property(&HloInstruction::name, StrEq("tuple"))),
          Contains(Property(&HloInstruction::name, StrEq("tuple.remat"))),
          Contains(Property(&HloInstruction::name, StrEq("consumer_fusion")))));

  const HloInstruction* early_gte0 =
      module->entry_computation()->GetInstructionWithName("early_gte0");
  ASSERT_NE(early_gte0, nullptr);
  EXPECT_EQ(early_gte0->operand(0)->name(), "tuple");

  const HloInstruction* early_gte1 =
      module->entry_computation()->GetInstructionWithName("early_gte1");
  ASSERT_NE(early_gte1, nullptr);
  EXPECT_EQ(early_gte1->operand(0)->name(), "tuple");

  const HloInstruction* consumer_fusion =
      module->entry_computation()->GetInstructionWithName("consumer_fusion");
  ASSERT_NE(consumer_fusion, nullptr);
  EXPECT_EQ(consumer_fusion->operand(0)->name(), "tuple.remat");

  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       BlockRematSharedDeadOperand) {
  constexpr absl::string_view hlo_string = R"hlo(
HloModule BlockRematSharedDeadOperand, is_scheduled=true

ENTRY %entry {
  %param = f32[] parameter(0)
  %shared_dead = f32[1024]{0} custom-call(%param), custom_call_target="Producer"
  %cand0 = f32[1024]{0} negate(%shared_dead)
  %cand1 = f32[1024]{0} abs(%shared_dead)
  %early_use = f32[1024]{0} custom-call(%cand0, %cand1), custom_call_target="EarlyUse"
  %peak_op = f32[1024]{0} custom-call(%early_use), custom_call_target="Peak"
  %final_op = f32[1024]{0} custom-call(%peak_op), custom_call_target="Final"
  %late_use = f32[1024]{0} add(%cand0, %cand1)
  ROOT %out = (f32[1024]{0}, f32[1024]{0}) tuple(%final_op, %late_use)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloRematerialization::RematerializationSizes sizes;
  constexpr int64_t kMemoryLimitBytes = 20 * 1024 + 16;
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloRematerialization(
                           kMemoryLimitBytes, module.get(),
                           /*min_remat_size=*/0,
                           HloRematerialization::RematAlgorithm::kAlwaysRemat,
                           /*block_size_limit=*/2,
                           /*on_rematerialized=*/nullptr, &sizes));
  EXPECT_TRUE(changed);
  EXPECT_EQ(sizes.before_bytes, 24 * 1024 + 16);
  EXPECT_EQ(sizes.after_bytes, 20 * 1024 + 16);

  const HloInstruction* late_use =
      module->entry_computation()->GetInstructionWithName("late_use");
  ASSERT_NE(late_use, nullptr);
  EXPECT_EQ(late_use->operand(0)->name(), "cand0.remat");
  EXPECT_EQ(late_use->operand(1)->name(), "cand1.remat");

  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       UnusedTupleElementAcrossCallAndWhile) {
  const std::string& hlo_string = R"hlo(
HloModule UnusedTupleElementAcrossCallAndWhile, is_scheduled=true

%peak_callee (p: f32[1024]) -> f32[1024] {
  %p = f32[1024]{0} parameter(0)
  %concat = f32[2048]{0} concatenate(%p, %p), dimensions={0}
  ROOT %slice = f32[1024]{0} slice(%concat), slice={[0:1024]}
}

%while_cond (state: (f32[1024], f32[1024])) -> pred[] {
  %state = (f32[1024]{0}, f32[1024]{0}) parameter(0)
  %gte1 = f32[1024]{0} get-tuple-element(%state), index=1
  ROOT %c = pred[] constant(false)
}

%while_body (state: (f32[1024], f32[1024])) -> (f32[1024], f32[1024]) {
  %state = (f32[1024]{0}, f32[1024]{0}) parameter(0)
  %gte0 = f32[1024]{0} get-tuple-element(%state), index=0
  %gte1 = f32[1024]{0} get-tuple-element(%state), index=1
  %neg1 = f32[1024]{0} negate(%gte1)
  ROOT %next = (f32[1024]{0}, f32[1024]{0}) tuple(%gte0, %neg1)
}

%tuple_callee (state: (f32[1024], f32[1024])) -> f32[1024] {
  %state = (f32[1024]{0}, f32[1024]{0}) parameter(0)
  %gte1 = f32[1024]{0} get-tuple-element(%state), index=1
  ROOT %neg = f32[1024]{0} negate(%gte1)
}

ENTRY %entry {
  %param = f32[] parameter(0)
  %bcast = f32[1024]{0} broadcast(%param), dimensions={}
  %add1 = f32[1024]{0} add(%bcast, %bcast)
  %peak_call = f32[1024]{0} call(%add1), to_apply=%peak_callee
  %add2 = f32[1024]{0} add(%bcast, %peak_call)
  %state = (f32[1024]{0}, f32[1024]{0}) tuple(%bcast, %add2)
  %while_inst = (f32[1024]{0}, f32[1024]{0}) while(%state), condition=%while_cond, body=%while_body
  ROOT %out = f32[1024]{0} call(%while_inst), to_apply=%tuple_callee
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloRematerialization(
                           /*memory_limit_bytes=*/22 * 1024, module.get()));
  EXPECT_TRUE(changed);
  EXPECT_NE(module->entry_computation()->GetInstructionWithName("bcast.remat"),
            nullptr);
  CheckForRematInInstructionNames(
      ::testing::UnitTest::GetInstance()->current_test_info()->name());
}

TEST_F(RecomputeAndCompressHloRematerializationTest,
       PassthroughCallOutputReusesOperandBuffer) {
  const std::string& hlo_string = R"hlo(
HloModule PassthroughCallOutputReusesOperandBuffer, is_scheduled=true

%passthrough_callee (p0: f32[16384], p1: f32[16384]) -> (f32[16384], f32[16384]) {
  %p0 = f32[16384]{0} parameter(0)
  %p1 = f32[16384]{0} parameter(1)
  %neg = f32[16384]{0} negate(%p1)
  ROOT %out = (f32[16384]{0}, f32[16384]{0}) tuple(%p0, %neg)
}

ENTRY %entry {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  %a = f32[16384]{0} broadcast(%p0), dimensions={}
  %b = f32[16384]{0} broadcast(%p1), dimensions={}
  %call = (f32[16384]{0}, f32[16384]{0}) call(%a, %b), to_apply=%passthrough_callee
  %gte0 = f32[16384]{0} get-tuple-element(%call), index=0
  %gte1 = f32[16384]{0} get-tuple-element(%call), index=1
  ROOT %sum = f32[16384]{0} add(%gte0, %gte1)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloRematerialization::RematerializationSizes sizes;
  // At %call, %a (64KB), %b (64KB), and the non passthrough output element 1 of
  // %call (64KB) are live alongside the 64KB module output reservation,
  // totaling 256KB (plus small scalar/tuple overhead). Without passthrough
  // buffer reuse, element 0 of %call would be double counted for an extra 64KB
  // (320KB total).
  constexpr int64_t kMemoryLimitBytes = 260 * 1024;
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloRematerialization(
                           kMemoryLimitBytes, module.get(),
                           /*min_remat_size=*/0,
                           HloRematerialization::RematAlgorithm::kAlwaysRemat,
                           /*block_size_limit=*/1,
                           /*on_rematerialized=*/nullptr, &sizes));
  EXPECT_FALSE(changed);
  EXPECT_LE(sizes.before_bytes, kMemoryLimitBytes);
}

// Rematerialization with Options::alias_info set, under both algorithms.
class RematWithAliasInfoTest
    : public RecomputeAndCompressHloRematerializationTest,
      public ::testing::WithParamInterface<
          HloRematerialization::RematAlgorithm> {
 protected:
  absl::StatusOr<bool> Run(
      HloModule* module, int64_t memory_limit_bytes, int block_size_limit = 1,
      HloRematerialization::RematerializationSizes* sizes = nullptr,
      const absl::flat_hash_set<absl::string_view>& execution_threads = {}) {
    ABSL_ASSIGN_OR_RETURN(
        bool changed,
        RunHloRematerialization(memory_limit_bytes, module,
                                /*min_remat_size=*/0, GetParam(),
                                block_size_limit, /*on_rematerialized=*/nullptr,
                                sizes, &alias_info_, execution_threads));
    TF_EXPECT_OK(verifier().Run(module).status());
    return changed;
  }

  // Expects that no reader of `value_name` (at `value_index`) runs after
  // `writer_name`, which overwrites its storage.
  void ExpectNoReadAfterOverwrite(HloComputation* computation,
                                  absl::string_view value_name,
                                  absl::string_view writer_name,
                                  const ShapeIndex& value_index = {}) {
    const HloInstruction* value =
        computation->GetInstructionWithName(value_name);
    const HloInstruction* writer =
        computation->GetInstructionWithName(writer_name);
    ASSERT_NE(value, nullptr);
    ASSERT_NE(writer, nullptr);
    const HloModule& module = *computation->parent();
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloAliasAnalysis> alias_analysis,
                         HloAliasAnalysis::Run(&module, &alias_info_));
    ASSERT_EQ(&alias_analysis->GetUniqueBufferAt(value, value_index),
              &alias_analysis->GetUniqueBufferAt(writer));
    absl::flat_hash_map<const HloInstruction*, int64_t> position;
    const HloInstructionSequence& sequence =
        module.schedule().sequence(computation);
    for (int64_t i = 0; i < sequence.size(); ++i) {
      position[sequence.instructions()[i]] = i;
    }
    for (const HloInstruction* reader : value->users()) {
      if (reader != computation->root_instruction()) {
        EXPECT_LE(position.at(reader), position.at(writer))
            << reader->name() << " reads %" << value_name << " after %"
            << writer_name << " overwrote it:\n"
            << computation->ToString();
      }
    }
  }
};

// Returns a scheduled module with `entry` as the entry computation body.
std::string EntryModule(absl::string_view entry,
                        absl::string_view computations = "") {
  return absl::Substitute(R"hlo(
HloModule m, is_scheduled=true

%add_f32 (a: f32[], b: f32[]) -> f32[] {
  %a = f32[] parameter(0)
  %b = f32[] parameter(1)
  ROOT %add = f32[] add(%a, %b)
}
$1
ENTRY %entry {
$0
}
)hlo",
                          entry, computations);
}

// Returns a scheduled module with a while loop carrying (%h, %acc), where %h
// has shape `carry`. `body` defines %h_next and %acc_next from them. The
// entry copies the initial values, so %h and %h_next share storage.
std::string WhileModule(absl::string_view carry, absl::string_view body,
                        absl::string_view computations = "") {
  return absl::Substitute(R"hlo(
HloModule m, is_scheduled=true

%add_f32 (a: f32[], b: f32[]) -> f32[] {
  %a = f32[] parameter(0)
  %b = f32[] parameter(1)
  ROOT %add = f32[] add(%a, %b)
}
$2
%body (p: ($0, f32[])) -> ($0, f32[]) {
  %p = ($0, f32[]) parameter(0)
  %h = $0 get-tuple-element(%p), index=0
  %acc = f32[] get-tuple-element(%p), index=1
$1
  ROOT %root = ($0, f32[]) tuple(%h_next, %acc_next)
}

%cond (p: ($0, f32[])) -> pred[] {
  %p = ($0, f32[]) parameter(0)
  ROOT %c = pred[] constant(true)
}

ENTRY %entry {
  %x = $0 parameter(0)
  %cx = $0 copy(%x)
  %z = f32[] constant(0)
  %cz = f32[] copy(%z)
  %init = ($0, f32[]) tuple(%cx, %cz)
  %w = ($0, f32[]) while(%init), condition=%cond, body=%body
  ROOT %out = f32[] get-tuple-element(%w), index=1
}
)hlo",
                          carry, body, computations);
}

// %r is recomputed after %h_next overwrote %h, so it reads a copy of %h saved
// before %h_next.
TEST_P(RematWithAliasInfoTest, RecomputationReadsSavedCopyOfOverwrittenCarry) {
  const std::string hlo_string = WhileModule("f32[1024]{0}", R"(
  %r = f32[4096]{0} concatenate(%h, %h, %h, %h), dimensions={0}
  %r_slice = f32[1024]{0} slice(%r), slice={[0:1024]}
  %two = f32[] constant(2)
  %two_b = f32[1024]{0} broadcast(%two), dimensions={}
  %h_next = f32[1024]{0} multiply(%r_slice, %two_b)
  %peak = f32[9216]{0} custom-call(%h_next), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %red = f32[] reduce(%r, %sum), dimensions={0}, to_apply=%add_f32
  %acc_next = f32[] add(%acc, %red))");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* body = module->GetComputationWithName("body");
  // The body peaks at ~52KB. Recomputing %r (16KB) from a 4KB copy fits.
  constexpr int64_t kMemoryLimitBytes = 46 * 1024;
  HloRematerialization::RematerializationSizes sizes;
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), kMemoryLimitBytes,
                                         /*block_size_limit=*/1, &sizes));
  EXPECT_TRUE(changed);
  EXPECT_LE(sizes.after_bytes, kMemoryLimitBytes);
  const HloInstruction* r_remat =
      body->GetInstructionWithName("red")->operand(0);
  EXPECT_EQ(r_remat->name(), "r.remat");
  const HloInstruction* saved = r_remat->operand(0);
  EXPECT_THAT(saved, op::Copy(op::GetTupleElement(op::Parameter(0), 0)));
  EXPECT_THAT(r_remat->operands(), Each(saved));
  EXPECT_THAT(saved->control_successors(),
              Contains(body->GetInstructionWithName("h_next")));
  ExpectNoReadAfterOverwrite(body, "h", "h_next");
}

// %h_next overwrites %h after the peak, so the recomputation of %r is placed
// before %h_next.
TEST_P(RematWithAliasInfoTest, RecomputationIsPlacedBeforeOverwrite) {
  const std::string hlo_string = WhileModule("f32[1024]{0}", R"(
  %zero = f32[] constant(0)
  %r = f32[4096]{0} concatenate(%h, %h, %h, %h), dimensions={0}
  %r_sum = f32[] reduce(%r, %zero), dimensions={0}, to_apply=%add_f32
  %peak = f32[9216]{0} custom-call(%r_sum), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %h_next = f32[1024]{0} broadcast(%sum), dimensions={}
  %red = f32[] reduce(%r, %sum), dimensions={0}, to_apply=%add_f32
  %acc_next = f32[] add(%acc, %red))");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* body = module->GetComputationWithName("body");
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), 44 * 1024));
  EXPECT_TRUE(changed);
  const HloInstruction* r_remat =
      body->GetInstructionWithName("red")->operand(0);
  EXPECT_EQ(r_remat->name(), "r.remat");
  EXPECT_THAT(r_remat->control_successors(),
              Contains(body->GetInstructionWithName("h_next")));
  ExpectNoReadAfterOverwrite(body, "h", "h_next");
}

// Recomputing %r needs a copy of %h as large as %r, so it saves nothing.
TEST_P(RematWithAliasInfoTest, SavedCopyAsLargeAsCandidateIsRejected) {
  const std::string hlo_string = WhileModule("f32[1024]{0}", R"(
  %r = f32[1024]{0} negate(%h)
  %two = f32[] constant(2)
  %two_b = f32[1024]{0} broadcast(%two), dimensions={}
  %h_next = f32[1024]{0} multiply(%r, %two_b)
  %peak = f32[8192]{0} custom-call(%h_next), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %r_sum = f32[] reduce(%r, %sum), dimensions={0}, to_apply=%add_f32
  %acc_next = f32[] add(%acc, %r_sum))");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), 20 * 1024));
  EXPECT_FALSE(changed);
}

// The copy of %h counts toward memory usage, so %r2 must be recomputed too.
TEST_P(RematWithAliasInfoTest, SavedCopyCountsTowardMemoryUsage) {
  const std::string hlo_string = WhileModule("f32[1024]{0}", R"(
  %r = f32[4096]{0} concatenate(%h, %h, %h, %h), dimensions={0}
  %r_slice = f32[1024]{0} slice(%r), slice={[0:1024]}
  %two = f32[] constant(2)
  %r2 = f32[2048]{0} broadcast(%two), dimensions={}
  %r2_slice = f32[1024]{0} slice(%r2), slice={[0:1024]}
  %h_next = f32[1024]{0} multiply(%r_slice, %r2_slice)
  %peak = f32[9216]{0} custom-call(%h_next), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %u_r = f32[] reduce(%r, %sum), dimensions={0}, to_apply=%add_f32
  %u_r2 = f32[] reduce(%r2, %u_r), dimensions={0}, to_apply=%add_f32
  %acc_next = f32[] add(%acc, %u_r2))");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* body = module->GetComputationWithName("body");
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), 50 * 1024));
  EXPECT_TRUE(changed);
  EXPECT_EQ(body->GetInstructionWithName("u_r2")->operand(0)->name(),
            "r2.remat");
}

// %r1 has no placed users, but needs a copy of %h, so it is no free move.
TEST_P(RematWithAliasInfoTest, CandidateNeedingSavedCopyIsNotZeroCostMove) {
  const std::string hlo_string = WhileModule("f32[1024]{0}", R"(
  %r1 = f32[2048]{0} concatenate(%h, %h), dimensions={0}
  %two = f32[] constant(2)
  %r2 = f32[4096]{0} broadcast(%two), dimensions={}
  %h_next = f32[1024]{0} slice(%r2), slice={[0:1024]}
  %peak = f32[8192]{0} custom-call(%h_next), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %u_r1 = f32[] reduce(%r1, %sum), dimensions={0}, to_apply=%add_f32
  %u_r2 = f32[] reduce(%r2, %u_r1), dimensions={0}, to_apply=%add_f32
  %acc_next = f32[] add(%acc, %u_r2))");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* body = module->GetComputationWithName("body");
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), 48 * 1024));
  EXPECT_TRUE(changed);
  EXPECT_EQ(body->GetInstructionWithName("u_r2")->operand(0)->name(),
            "r2.remat");
  EXPECT_EQ(body->GetInstructionWithName("u_r1")->operand(0)->name(), "r1");
}

// %r reads %h directly and through a bitcast, which one copy can't replace.
TEST_P(RematWithAliasInfoTest, OperandReadThroughBitcastIsNotSaved) {
  const std::string hlo_string = WhileModule("f32[1024]{0}", R"(
  %hb = f32[32,32]{1,0} bitcast(%h)
  %r = f32[4096]{0} fusion(%h, %hb), kind=kLoop, calls=%fused
  %r_slice = f32[1024]{0} slice(%r), slice={[0:1024]}
  %two = f32[] constant(2)
  %two_b = f32[1024]{0} broadcast(%two), dimensions={}
  %h_next = f32[1024]{0} multiply(%r_slice, %two_b)
  %peak = f32[9216]{0} custom-call(%h_next), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %red = f32[] reduce(%r, %sum), dimensions={0}, to_apply=%add_f32
  %acc_next = f32[] add(%acc, %red))",
                                             R"(
%fused (p0: f32[1024], p1: f32[32,32]) -> f32[4096] {
  %p0 = f32[1024]{0} parameter(0)
  %p1 = f32[32,32]{1,0} parameter(1)
  %p1_flat = f32[1024]{0} reshape(%p1)
  ROOT %c = f32[4096]{0} concatenate(%p0, %p1_flat, %p0, %p1_flat), dimensions={0}
})");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* body = module->GetComputationWithName("body");
  ASSERT_OK(Run(module.get(), 44 * 1024).status());
  ExpectNoReadAfterOverwrite(body, "h", "h_next");
  ExpectNoReadAfterOverwrite(body, "hb", "h_next");
}

// Each item of a block that reads %h pays for its own copy of %h.
TEST_P(RematWithAliasInfoTest, BlockReadingOverwrittenOperandDoesNotRaisePeak) {
  const std::string hlo_string = WhileModule("f32[1536]{0}", R"(
  %r1 = f32[1024]{0} slice(%h), slice={[0:1024]}
  %r2 = f32[1024]{0} slice(%h), slice={[512:1536]}
  %r1_s = f32[1536]{0} pad(%r1, %acc), padding=0_512
  %h_next = f32[1536]{0} negate(%r1_s)
  %peak = f32[8192]{0} custom-call(%acc), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %use_1 = f32[] reduce(%r1, %sum), dimensions={0}, to_apply=%add_f32
  %use_2 = f32[] reduce(%r2, %sum), dimensions={0}, to_apply=%add_f32
  %acc_next = f32[] add(%use_1, %use_2))");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* body = module->GetComputationWithName("body");
  HloRematerialization::RematerializationSizes sizes;
  ASSERT_OK(
      Run(module.get(), 38 * 1024, /*block_size_limit=*/2, &sizes).status());
  EXPECT_LE(sizes.after_bytes, sizes.before_bytes);
  ExpectNoReadAfterOverwrite(body, "h", "h_next");
}

// %dus overwrites %h, so it is not moved past the readers of %h.
TEST_P(RematWithAliasInfoTest, OverwritingInstructionIsNotRematerialized) {
  const std::string hlo_string = WhileModule("f32[4096]{0}", R"(
  %zero_idx = s32[] constant(0)
  %zero = f32[] constant(0)
  %r = f32[2048]{0} slice(%h), slice={[0:2048]}
  %r_early = f32[] reduce(%r, %zero), dimensions={0}, to_apply=%add_f32
  %upd = f32[16]{0} broadcast(%acc), dimensions={}
  %dus = f32[4096]{0} dynamic-update-slice(%h, %upd, %zero_idx)
  %peak = f32[8192]{0} custom-call(%r_early), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %u_dus = f32[] reduce(%dus, %sum), dimensions={0}, to_apply=%add_f32
  %acc_next = f32[] reduce(%r, %u_dus), dimensions={0}, to_apply=%add_f32
  %h_next = f32[4096]{0} broadcast(%acc_next), dimensions={})");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* body = module->GetComputationWithName("body");
  ASSERT_OK(Run(module.get(), 50 * 1024).status());
  EXPECT_EQ(body->GetInstructionWithName("u_dus")->operand(0)->name(), "dus");
  ExpectNoReadAfterOverwrite(body, "h", "dus");
}

// %dus overwrites %x at the peak. %r is recomputed from a copy of %x made
// before %dus.
TEST_P(RematWithAliasInfoTest, SavedCopyGoesBeforeOverwriterAtPeak) {
  const std::string hlo_string = EntryModule(R"(
  %param = f32[4096]{0} parameter(0)
  %zero_idx = s32[] constant(0)
  %zero = f32[] constant(0)
  %x = f32[4096]{0} copy(%param)
  %r = f32[8192]{0} concatenate(%x, %x), dimensions={0}
  %r_early = f32[] reduce(%r, %zero), dimensions={0}, to_apply=%add_f32
  %upd = f32[4096]{0} broadcast(%r_early), dimensions={}
  %dus = f32[4096]{0} dynamic-update-slice(%x, %upd, %zero_idx)
  %dus_sum = f32[] reduce(%dus, %zero), dimensions={0}, to_apply=%add_f32
  %r_late = f32[] reduce(%r, %dus_sum), dimensions={0}, to_apply=%add_f32
  ROOT %out = f32[] negate(%r_late))");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* entry = module->entry_computation();
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), 68 * 1024));
  EXPECT_TRUE(changed);
  EXPECT_THAT(entry->GetInstructionWithName("r_late")->operand(0),
              op::Concatenate(op::Copy(op::Copy(op::Parameter(0))),
                              op::Copy(op::Copy(op::Parameter(0)))));
  ExpectNoReadAfterOverwrite(entry, "x", "dus");
}

// The copy of %x is charged once, not again as an extended live range.
TEST_P(RematWithAliasInfoTest, SavedCopyIsChargedOnce) {
  const std::string hlo_string = EntryModule(R"(
  %param = f32[2048]{0} parameter(0)
  %upd = f32[16]{0} parameter(1)
  %zero_idx = s32[] constant(0)
  %zero = f32[] constant(0)
  %x = f32[2048]{0} copy(%param)
  %r = f32[4096]{0} concatenate(%x, %x), dimensions={0}
  %dus = f32[2048]{0} dynamic-update-slice(%x, %upd, %zero_idx)
  %dus_sum = f32[] reduce(%dus, %zero), dimensions={0}, to_apply=%add_f32
  %peak = f32[8192]{0} custom-call(%dus_sum), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %r_sum = f32[] reduce(%r, %sum), dimensions={0}, to_apply=%add_f32
  ROOT %out = f32[] negate(%r_sum))");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), 42 * 1024));
  EXPECT_TRUE(changed);
  ExpectNoReadAfterOverwrite(module->entry_computation(), "x", "dus");
}

// %dus overwrites %x, so %x is not recomputed.
TEST_P(RematWithAliasInfoTest, OverwrittenValueIsNotRematerialized) {
  const std::string hlo_string = EntryModule(R"(
  %s = f32[] parameter(0)
  %upd = f32[16]{0} parameter(1)
  %zero_idx = s32[] constant(0)
  %zero = f32[] constant(0)
  %x = f32[1024]{0} broadcast(%s), dimensions={}
  %p1 = f32[16384]{0} custom-call(%s), custom_call_target="Peak1"
  %p1_sum = f32[] custom-call(%p1), custom_call_target="Sink1"
  %r = f32[4096]{0} concatenate(%x, %x, %x, %x), dimensions={0}
  %r_early = f32[] reduce(%r, %zero), dimensions={0}, to_apply=%add_f32
  %dus = f32[1024]{0} dynamic-update-slice(%x, %upd, %zero_idx)
  %dus_sum = f32[] reduce(%dus, %zero), dimensions={0}, to_apply=%add_f32
  %p2 = f32[13312]{0} custom-call(%p1_sum, %r_early), custom_call_target="Peak2"
  %sum = f32[] custom-call(%p2), custom_call_target="Sink2"
  %red = f32[] reduce(%r, %sum), dimensions={0}, to_apply=%add_f32
  ROOT %out = f32[] add(%red, %dus_sum))");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* entry = module->entry_computation();
  ASSERT_OK(Run(module.get(), 65 * 1024).status());
  EXPECT_EQ(entry->GetInstructionWithName("dus")->operand(0)->name(), "x");
  ExpectNoReadAfterOverwrite(entry, "x", "dus");
}

// %x is an unused fusion operand, so no copy of it is made; %w0 is overwritten
// after %w by %dus, so %r saves %w0 before %dus.
TEST_P(RematWithAliasInfoTest, UnusedOperandIsNotSavedAndWhileOutputIsSaved) {
  const std::string hlo_string = EntryModule(R"(
  %arg = f32[1024]{0} parameter(0)
  %upd = f32[16]{0} parameter(1)
  %zero_idx = s32[] constant(0)
  %zero = f32[] constant(0)
  %x = f32[1024]{0} copy(%arg)
  %z = f32[] copy(%zero)
  %init = (f32[1024]{0}, f32[]) tuple(%x, %z)
  %w = (f32[1024]{0}, f32[]) while(%init), condition=%w_cond, body=%w_body
  %w0 = f32[1024]{0} get-tuple-element(%w), index=0
  %r = f32[4096]{0} fusion(%w0, %x), kind=kLoop, calls=%fused
  %dus = f32[1024]{0} dynamic-update-slice(%w0, %upd, %zero_idx)
  %dus_sum = f32[] reduce(%dus, %zero), dimensions={0}, to_apply=%add_f32
  %peak = f32[8192]{0} custom-call(%dus_sum), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %r_late = f32[] reduce(%r, %sum), dimensions={0}, to_apply=%add_f32
  ROOT %out = f32[] negate(%r_late))",
                                             R"(
%fused (fp0: f32[1024], fp1: f32[1024]) -> f32[4096] {
  %fp0 = f32[1024]{0} parameter(0)
  %fp1 = f32[1024]{0} parameter(1)
  %pair = (f32[1024]{0}, f32[1024]{0}) tuple(%fp0, %fp1)
  %used = f32[1024]{0} get-tuple-element(%pair), index=0
  ROOT %fc = f32[4096]{0} concatenate(%used, %used, %used, %used), dimensions={0}
}

%w_body (wp: (f32[1024], f32[])) -> (f32[1024], f32[]) {
  %wp = (f32[1024]{0}, f32[]) parameter(0)
  %wh = f32[1024]{0} get-tuple-element(%wp), index=0
  %wacc = f32[] get-tuple-element(%wp), index=1
  %wh_next = f32[1024]{0} negate(%wh)
  ROOT %wroot = (f32[1024]{0}, f32[]) tuple(%wh_next, %wacc)
}

%w_cond (wp: (f32[1024], f32[])) -> pred[] {
  %wp = (f32[1024]{0}, f32[]) parameter(0)
  ROOT %wc = pred[] constant(false)
})");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* entry = module->entry_computation();
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), 44 * 1024));
  EXPECT_TRUE(changed);
  const HloInstruction* r_remat =
      entry->GetInstructionWithName("r_late")->operand(0);
  EXPECT_THAT(r_remat->operand(0),
              op::Copy(op::GetTupleElement(op::While(), 0)));
  EXPECT_EQ(r_remat->operand(1), entry->GetInstructionWithName("x"));
  ExpectNoReadAfterOverwrite(entry, "w0", "dus");
}

// Recomputing an in place update would apply it twice, even inside a block.
TEST_P(RematWithAliasInfoTest, InPlaceUpdateIsNotRematerialized) {
  const std::string hlo_string = EntryModule(R"(
  %param = f32[4096]{0} parameter(0)
  %idx = s32[1]{0} constant({0})
  %one = f32[] constant(1)
  %zero = f32[] constant(0)
  %pre = f32[4096]{0} broadcast(%one), dimensions={}
  %scat = f32[4096]{0} scatter(%param, %idx, %one), update_window_dims={}, inserted_window_dims={0}, scatter_dims_to_operand_dims={0}, index_vector_dim=0, to_apply=%add_f32
  %pre_1 = f32[] reduce(%pre, %zero), dimensions={0}, to_apply=%add_f32
  %use_1 = f32[] reduce(%scat, %pre_1), dimensions={0}, to_apply=%add_f32
  %peak = f32[8192]{0} custom-call(%use_1), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %pre_2 = f32[] reduce(%pre, %sum), dimensions={0}, to_apply=%add_f32
  %use_2 = f32[] reduce(%scat, %pre_2), dimensions={0}, to_apply=%add_f32
  ROOT %out = f32[] negate(%use_2))");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  ASSERT_OK(Run(module.get(), 40 * 1024, /*block_size_limit=*/2).status());
  EXPECT_EQ(module->entry_computation()
                ->GetInstructionWithName("use_2")
                ->operand(0)
                ->name(),
            "scat");
}

// %bcast only feeds in place %scat, so %bcast can be rematerialized across the
// first peak while %scat stays pinned across the second peak.
TEST_P(RematWithAliasInfoTest,
       SoleOperandOfInPlaceUpdateRematsWhileWriterStaysPinned) {
  const std::string hlo_string = EntryModule(R"(
  %idx = s32[1]{0} constant({0})
  %one = f32[] constant(1)
  %zero = f32[] constant(0)
  %bcast = f32[4096]{0} broadcast(%zero), dimensions={}
  %p1 = f32[12288]{0} custom-call(%one), custom_call_target="Peak1"
  %sink1 = f32[] custom-call(%p1), custom_call_target="Sink1"
  %scat = f32[4096]{0} scatter(%bcast, %idx, %sink1), update_window_dims={}, inserted_window_dims={0}, scatter_dims_to_operand_dims={0}, index_vector_dim=0, to_apply=%add_f32
  %use_1 = f32[] reduce(%scat, %zero), dimensions={0}, to_apply=%add_f32
  %p2 = f32[10240]{0} custom-call(%use_1), custom_call_target="Peak2"
  %sink2 = f32[] custom-call(%p2), custom_call_target="Sink2"
  %use_2 = f32[] reduce(%scat, %sink2), dimensions={0}, to_apply=%add_f32
  ROOT %out = f32[] negate(%use_2))");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* entry = module->entry_computation();
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), 52 * 1024));
  EXPECT_TRUE(changed);
  const HloInstruction* scat = entry->GetInstructionWithName("scat");
  EXPECT_EQ(scat->operand(0)->name(), "bcast.remat");
  EXPECT_EQ(entry->GetInstructionWithName("use_2")->operand(0), scat);
}

// %h_next is a call whose callee defines the new carry value; %r still reads a
// copy of %h saved before %h_next.
TEST_P(RematWithAliasInfoTest, OverwriterDefinedInCalleeTriggersSavedCopy) {
  const std::string hlo_string = WhileModule("f32[1024]{0}", R"(
  %r = f32[4096]{0} concatenate(%h, %h, %h, %h), dimensions={0}
  %h_next = f32[1024]{0} call(%h), to_apply=%callee
  %peak = f32[9216]{0} custom-call(%h_next), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %red = f32[] reduce(%r, %sum), dimensions={0}, to_apply=%add_f32
  %acc_next = f32[] add(%acc, %red))",
                                             R"(
%callee (cp: f32[1024]) -> f32[1024] {
  %cp = f32[1024]{0} parameter(0)
  %two = f32[] constant(2)
  %two_b = f32[1024]{0} broadcast(%two), dimensions={}
  ROOT %cm = f32[1024]{0} multiply(%cp, %two_b)
})");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* body = module->GetComputationWithName("body");
  constexpr int64_t kMemoryLimitBytes = 46 * 1024;
  HloRematerialization::RematerializationSizes sizes;
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), kMemoryLimitBytes,
                                         /*block_size_limit=*/1, &sizes));
  EXPECT_TRUE(changed);
  EXPECT_LE(sizes.after_bytes, kMemoryLimitBytes);
  const HloInstruction* r_remat =
      body->GetInstructionWithName("red")->operand(0);
  EXPECT_EQ(r_remat->name(), "r.remat");
  const HloInstruction* saved = r_remat->operand(0);
  EXPECT_THAT(saved, op::Copy(op::GetTupleElement(op::Parameter(0), 0)));
  EXPECT_THAT(r_remat->operands(), Each(saved));
  EXPECT_THAT(saved->control_successors(),
              Contains(body->GetInstructionWithName("h_next")));
  ExpectNoReadAfterOverwrite(body, "h", "h_next");
}

// %c_sum calls %callee, which updates %x in place without returning it; %r in
// %entry saves %x before %c_sum, and %cr in %callee saves %cp before %dus.
TEST_P(RematWithAliasInfoTest,
       InPlaceOverwriteInsideCalleeTriggersSavedCopies) {
  const std::string hlo_string = EntryModule(R"(
  %param = f32[1024]{0} parameter(0)
  %x = f32[1024]{0} copy(%param)
  %r = f32[4096]{0} concatenate(%x, %x, %x, %x), dimensions={0}
  %c_sum = f32[] call(%x), to_apply=%callee
  %peak = f32[8192]{0} custom-call(%c_sum), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %r_late = f32[] reduce(%r, %sum), dimensions={0}, to_apply=%add_f32
  ROOT %out = f32[] negate(%r_late))",
                                             R"(
%callee (cp: f32[1024]) -> f32[] {
  %cp = f32[1024]{0} parameter(0)
  %zero_idx = s32[] constant(0)
  %cr = f32[4096]{0} concatenate(%cp, %cp, %cp, %cp), dimensions={0}
  %cr_slice = f32[16]{0} slice(%cr), slice={[0:16]}
  %dus = f32[1024]{0} dynamic-update-slice(%cp, %cr_slice, %zero_idx)
  %cpeak = f32[8192]{0} custom-call(%dus), custom_call_target="Peak"
  %csum = f32[] custom-call(%cpeak), custom_call_target="Sink"
  ROOT %cr_late = f32[] reduce(%cr, %csum), dimensions={0}, to_apply=%add_f32
})");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* entry = module->entry_computation();
  HloComputation* callee = module->GetComputationWithName("callee");
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), 42 * 1024));
  EXPECT_TRUE(changed);
  const HloInstruction* entry_saved =
      entry->GetInstructionWithName("r_late")->operand(0)->operand(0);
  EXPECT_THAT(entry_saved, op::Copy(op::Copy(op::Parameter(0))));
  EXPECT_THAT(entry_saved->control_successors(),
              Contains(entry->GetInstructionWithName("c_sum")));
  const HloInstruction* callee_saved =
      callee->root_instruction()->operand(0)->operand(0);
  EXPECT_THAT(callee_saved, op::Copy(op::Parameter(0)));
  ExpectNoReadAfterOverwrite(callee, "cp", "dus");
}

// %r reads %h through tuple %th and is not recomputed after %h_next overwrites
// %h.
TEST_P(RematWithAliasInfoTest, TupleOperandWithPlacedOverwriteIsNotRecomputed) {
  const std::string hlo_string = WhileModule("f32[1024]{0}", R"(
  %th = (f32[1024]{0}, f32[]) tuple(%h, %acc)
  %r = f32[4096]{0} fusion(%th), kind=kLoop, calls=%fused
  %r_slice = f32[1024]{0} slice(%r), slice={[0:1024]}
  %two = f32[] constant(2)
  %two_b = f32[1024]{0} broadcast(%two), dimensions={}
  %h_next = f32[1024]{0} multiply(%r_slice, %two_b)
  %peak = f32[9216]{0} custom-call(%h_next), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %red = f32[] reduce(%r, %sum), dimensions={0}, to_apply=%add_f32
  %acc_next = f32[] add(%acc, %red))",
                                             R"(
%fused (fp: (f32[1024], f32[])) -> f32[4096] {
  %fp = (f32[1024]{0}, f32[]) parameter(0)
  %fh = f32[1024]{0} get-tuple-element(%fp), index=0
  ROOT %fc = f32[4096]{0} concatenate(%fh, %fh, %fh, %fh), dimensions={0}
})");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* body = module->GetComputationWithName("body");
  ASSERT_OK(Run(module.get(), 46 * 1024).status());
  EXPECT_EQ(body->GetInstructionWithName("red")->operand(0)->name(), "r");
  ExpectNoReadAfterOverwrite(body, "th", "h_next", {0});
}

// %r reads %h through tuple %th when %h_next has not run yet, so %r.remat is
// placed before %h_next.
TEST_P(RematWithAliasInfoTest,
       TupleOperandWithUnplacedOverwriteIsPlacedBeforeWriter) {
  const std::string hlo_string = WhileModule("f32[1024]{0}", R"(
  %zero = f32[] constant(0)
  %th = (f32[1024]{0}, f32[]) tuple(%h, %acc)
  %r = f32[4096]{0} fusion(%th), kind=kLoop, calls=%fused
  %r_sum = f32[] reduce(%r, %zero), dimensions={0}, to_apply=%add_f32
  %peak = f32[9216]{0} custom-call(%r_sum), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %h_next = f32[1024]{0} broadcast(%sum), dimensions={}
  %red = f32[] reduce(%r, %sum), dimensions={0}, to_apply=%add_f32
  %acc_next = f32[] add(%acc, %red))",
                                             R"(
%fused (fp: (f32[1024], f32[])) -> f32[4096] {
  %fp = (f32[1024]{0}, f32[]) parameter(0)
  %fh = f32[1024]{0} get-tuple-element(%fp), index=0
  ROOT %fc = f32[4096]{0} concatenate(%fh, %fh, %fh, %fh), dimensions={0}
})");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* body = module->GetComputationWithName("body");
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), 44 * 1024));
  EXPECT_TRUE(changed);
  const HloInstruction* r_remat =
      body->GetInstructionWithName("red")->operand(0);
  EXPECT_EQ(r_remat->name(), "r.remat");
  EXPECT_THAT(r_remat->control_successors(),
              Contains(body->GetInstructionWithName("h_next")));
  ExpectNoReadAfterOverwrite(body, "th", "h_next", {0});
}

// %as starts an async in place update of %x; %r saves %x before %as, while
// %ad_r reading %ad after %as needs no copy of %ad before %as.
TEST_P(RematWithAliasInfoTest, AsyncInPlaceOverwriteTriggersSavedCopy) {
  const std::string hlo_string = EntryModule(R"(
  %param = f32[1024]{0} parameter(0)
  %x = f32[1024]{0} copy(%param)
  %r = f32[4096]{0} concatenate(%x, %x, %x, %x), dimensions={0}
  %r_slice = f32[16]{0} slice(%r), slice={[0:16]}
  %as = ((f32[1024]{0}, f32[16]{0}), f32[1024]{0}, s32[]) async-start(%x, %r_slice), async_execution_thread="async", calls=%dus_comp
  %ad = f32[1024]{0} async-done(%as)
  %ad_r = f32[4096]{0} concatenate(%ad, %ad, %ad, %ad), dimensions={0}
  %peak = f32[8192]{0} custom-call(%ad), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  %ad_sum = f32[] reduce(%ad_r, %sum), dimensions={0}, to_apply=%add_f32
  %r_late = f32[] reduce(%r, %ad_sum), dimensions={0}, to_apply=%add_f32
  ROOT %out = f32[] negate(%r_late))",
                                             R"(
%dus_comp (ap: f32[1024], aupd: f32[16]) -> f32[1024] {
  %ap = f32[1024]{0} parameter(0)
  %aupd = f32[16]{0} parameter(1)
  %azero = s32[] constant(0)
  ROOT %adus = f32[1024]{0} dynamic-update-slice(%ap, %aupd, %azero)
}, execution_thread="async")");
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* entry = module->entry_computation();
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), 42 * 1024));
  EXPECT_TRUE(changed);
  const HloInstruction* saved =
      entry->GetInstructionWithName("r_late")->operand(0)->operand(0);
  EXPECT_THAT(saved, op::Copy(op::Copy(op::Parameter(0))));
  EXPECT_THAT(saved->control_successors(),
              Contains(entry->GetInstructionWithName("as")));
  EXPECT_EQ(entry->GetInstructionWithName("ad_sum")->operand(0)->operand(0),
            entry->GetInstructionWithName("ad"));
}

// Overwrites are still tracked in %device_comp when %entry is on an excluded
// execution thread.
TEST_P(RematWithAliasInfoTest, ExcludedEntryThreadStillTracksOverwrites) {
  const std::string hlo_string = R"hlo(
HloModule m, is_scheduled=true

%add_f32 (a: f32[], b: f32[]) -> f32[] {
  %a = f32[] parameter(0)
  %b = f32[] parameter(1)
  ROOT %add = f32[] add(%a, %b)
}

%device_comp (dp: f32[1024]) -> f32[] {
  %dp = f32[1024]{0} parameter(0)
  %zero_idx = s32[] constant(0)
  %x = f32[1024]{0} copy(%dp)
  %r = f32[4096]{0} concatenate(%x, %x, %x, %x), dimensions={0}
  %r_slice = f32[16]{0} slice(%r), slice={[0:16]}
  %dus = f32[1024]{0} dynamic-update-slice(%x, %r_slice, %zero_idx)
  %peak = f32[8192]{0} custom-call(%dus), custom_call_target="Peak"
  %sum = f32[] custom-call(%peak), custom_call_target="Sink"
  ROOT %red = f32[] reduce(%r, %sum), dimensions={0}, to_apply=%add_f32
}, execution_thread="device"

ENTRY %entry {
  %p = f32[1024]{0} parameter(0)
  %as = ((f32[1024]{0}), f32[], s32[]) async-start(%p), async_execution_thread="device", calls=%device_comp
  ROOT %ad = f32[] async-done(%as)
}, execution_thread="host"
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* device = module->GetComputationWithName("device_comp");
  ASSERT_OK_AND_ASSIGN(
      bool changed, Run(module.get(), 42 * 1024, /*block_size_limit=*/1,
                        /*sizes=*/nullptr, /*execution_threads=*/{"device"}));
  if (GetParam() == HloRematerialization::RematAlgorithm::kPeakPriority) {
    EXPECT_TRUE(changed);
  }
  ExpectNoReadAfterOverwrite(device, "x", "dus");
}

// In a conditional branch, an in-place DUS fusion overwrites a parameter
// element. A reader smaller than the parameter is not rematerialized past the
// DUS fusion, a larger reader saves a pre-overwrite copy of the parameter, and
// the DUS fusion itself is not cloned.
TEST_P(RematWithAliasInfoTest,
       ConditionalBranchInPlaceDusFusionProtectsParameterReaders) {
  const std::string hlo_string = R"hlo(
HloModule m, is_scheduled=true

%slice_fusion (p: f32[4096]) -> f32[2048] {
  %p = f32[4096]{0} parameter(0)
  ROOT %s = f32[2048]{0} slice(%p), slice={[0:2048]}
}

%concat_fusion (p: f32[4096]) -> f32[8192] {
  %p = f32[4096]{0} parameter(0)
  ROOT %c = f32[8192]{0} concatenate(%p, %p), dimensions={0}
}

%dus_fusion_body (p0: f32[4096], p1: f32[2048], p2: s32[]) -> f32[4096] {
  %p0 = f32[4096]{0} parameter(0)
  %p1 = f32[2048]{0} parameter(1)
  %p2 = s32[] parameter(2)
  ROOT %d = f32[4096]{0} dynamic-update-slice(%p0, %p1, %p2)
}

%dus_fusion_body_2 (p0: f32[4096], p1: f32[2048], p2: s32[]) -> f32[4096] {
  %p0 = f32[4096]{0} parameter(0)
  %p1 = f32[2048]{0} parameter(1)
  %p2 = s32[] parameter(2)
  ROOT %d = f32[4096]{0} dynamic-update-slice(%p0, %p1, %p2)
}

%true_branch (arg: (f32[4096])) -> (f32[4096]) {
  %arg = (f32[4096]{0}) parameter(0)
  %h = f32[4096]{0} get-tuple-element(%arg), index=0
  %zero_idx = s32[] constant(0)
  %small_reader = f32[2048]{0} fusion(%h), kind=kLoop, calls=%slice_fusion
  %big_reader = f32[8192]{0} fusion(%h), kind=kLoop, calls=%concat_fusion
  %upd = f32[2048]{0} custom-call(%small_reader, %big_reader), custom_call_target="Gemm"
  %dus_fusion = f32[4096]{0} fusion(%h, %upd, %zero_idx), kind=kLoop, calls=%dus_fusion_body
  %mid = f32[1024]{0} custom-call(%dus_fusion), custom_call_target="Mid"
  %peak = f32[8192]{0} custom-call(%mid), custom_call_target="Peak"
  %peak_summary = f32[] custom-call(%peak), custom_call_target="PeakSummary"
  %sink = f32[2048]{0} custom-call(%peak_summary, %small_reader, %big_reader), custom_call_target="Matmul"
  %dus_fusion_2 = f32[4096]{0} fusion(%dus_fusion, %sink, %zero_idx), kind=kLoop, calls=%dus_fusion_body_2
  ROOT %out = (f32[4096]{0}) tuple(%dus_fusion_2)
}

%false_branch (arg_false: (f32[4096])) -> (f32[4096]) {
  ROOT %arg_false = (f32[4096]{0}) parameter(0)
}

ENTRY %entry {
  %cond_pred = pred[] parameter(0)
  %x = f32[4096]{0} parameter(1)
  %copy_x = f32[4096]{0} copy(%x)
  %arg = (f32[4096]{0}) tuple(%copy_x)
  %cond = (f32[4096]{0}) conditional(%cond_pred, %arg, %arg), true_computation=%true_branch, false_computation=%false_branch
  ROOT %res = f32[4096]{0} get-tuple-element(%cond), index=0
}
)hlo";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  HloComputation* true_branch = module->GetComputationWithName("true_branch");
  ASSERT_NE(true_branch, nullptr);
  ASSERT_OK_AND_ASSIGN(bool changed, Run(module.get(), 96 * 1024));
  EXPECT_TRUE(changed);

  const HloInstruction* dus_fusion =
      true_branch->GetInstructionWithName("dus_fusion");
  const HloInstruction* dus_fusion_2 =
      true_branch->GetInstructionWithName("dus_fusion_2");
  const HloInstruction* sink = true_branch->GetInstructionWithName("sink");
  ASSERT_NE(dus_fusion, nullptr);
  ASSERT_NE(dus_fusion_2, nullptr);
  ASSERT_NE(sink, nullptr);

  // In-place DUS fusion is pinned and not cloned.
  EXPECT_EQ(dus_fusion_2->operand(0), dus_fusion);
  // Small reader (8 KiB) is not rematerialized past the 16 KiB overwrite.
  EXPECT_EQ(sink->operand(1)->name(), "small_reader");
  // Large reader (32 KiB) is rematerialized using a copy saved before
  // %dus_fusion.
  const HloInstruction* big_remat = sink->operand(2);
  EXPECT_EQ(big_remat->name(), "big_reader.remat");
  const HloInstruction* saved_copy = big_remat->operand(0);
  EXPECT_THAT(saved_copy, op::Copy(op::GetTupleElement(op::Parameter(0), 0)));
  EXPECT_THAT(saved_copy->control_successors(), Contains(dus_fusion));
  ExpectNoReadAfterOverwrite(true_branch, "h", "dus_fusion");
}

INSTANTIATE_TEST_SUITE_P(
    Algorithms, RematWithAliasInfoTest,
    ::testing::Values(HloRematerialization::RematAlgorithm::kAlwaysRemat,
                      HloRematerialization::RematAlgorithm::kPeakPriority));

}  // namespace
}  // namespace xla
