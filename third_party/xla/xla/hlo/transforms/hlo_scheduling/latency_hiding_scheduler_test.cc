/* Copyright 2022 The OpenXLA Authors.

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

#include "xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/debug_options_flags.h"
#include "xla/frontend_attributes.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_alias_analysis.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/collectives/async_collective_creator.h"
#include "xla/hlo/transforms/legalize_scheduling_annotations.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {

namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

constexpr int kMaxConcurrentAsyncCollectivePermutes = 5;

int PositionInVector(absl::Span<HloInstruction* const> vec,
                     const HloInstruction* element) {
  return std::distance(vec.begin(), absl::c_find(vec, element));
}

bool MaxConcurrentCollectivePermutesBelowThreshold(
    absl::Span<HloInstruction* const> instruction_sequence) {
  int max_concurrent_collective_permutes = 0;
  int num_concurrent_collective_permutes = 0;
  for (HloInstruction* instruction : instruction_sequence) {
    if (instruction->opcode() == HloOpcode::kCollectivePermuteStart) {
      num_concurrent_collective_permutes += 1;
      max_concurrent_collective_permutes =
          std::max(max_concurrent_collective_permutes,
                   num_concurrent_collective_permutes);
    }
    if (instruction->opcode() == HloOpcode::kCollectivePermuteDone) {
      num_concurrent_collective_permutes -= 1;
    }
  }
  int max_num_collective_permutes_threshold =
      kMaxConcurrentAsyncCollectivePermutes;
  return max_concurrent_collective_permutes <=
         max_num_collective_permutes_threshold;
}

int GetIndex(absl::Span<HloInstruction* const> instruction_sequence,
             absl::string_view hlo_name) {
  return absl::c_find_if(instruction_sequence,
                         [hlo_name](HloInstruction* instruction) {
                           return instruction->name() == hlo_name;
                         }) -
         instruction_sequence.begin();
}

int GetOpcodeIndexUsingMetaData(
    HloOpcode opcode, absl::Span<HloInstruction* const> instruction_sequence,
    absl::string_view metadata_name) {
  return absl::c_find_if(instruction_sequence,
                         [metadata_name, opcode](HloInstruction* instruction) {
                           return instruction->metadata().op_name() ==
                                      metadata_name &&
                                  instruction->opcode() == opcode;
                         }) -
         instruction_sequence.begin();
}

SchedulerConfig GetDefaultSchedConfig() {
  SchedulerConfig sched_cfg;
  sched_cfg.collective_permute_overlap_limit =
      kMaxConcurrentAsyncCollectivePermutes;
  sched_cfg.send_recv_overlap_limit = INT32_MAX;
  return sched_cfg;
}

class TestLatencyEstimator : public LatencyEstimator {
 public:
  TimeCost GetLatencyBetween(const HloGraphNode& from,
                             const HloGraphNode& target) const override {
    static constexpr TimeCost kLowLatency = 1.0;
    if (from.GetInstr().opcode() == HloOpcode::kCollectivePermuteStart &&
        target.GetInstr().opcode() == HloOpcode::kCollectivePermuteDone) {
      return kLowLatency *
             ShapeUtil::ElementsIn(from.GetInstr().operand(0)->shape());
    }
    return kLowLatency;
  }
  TimeCost NodeCost(const HloInstruction* instr) const override {
    if (instr->IsLoopFusion()) {
      return instr->shape().IsTuple()
                 ? kMediumCost
                 : kLowCost * ShapeUtil::ElementsIn(instr->shape());
    }
    if (instr->IsOutputFusion() || instr->opcode() == HloOpcode::kConvolution) {
      return instr->shape().IsTuple()
                 ? kHighCost
                 : kMediumCost * ShapeUtil::ElementsIn(instr->shape());
    }
    return kLowCost;
  }
  int CyclesPerMicrosecond() const override { return 1; }

 public:
  static constexpr TimeCost kLowCost = 1.0;
  static constexpr TimeCost kMediumCost = 1000.0;
  static constexpr TimeCost kHighCost = 5000.0;
};

// Adds a custom call to `computation`, with the `latency_metadata` frontend
// attribute set to `latency_metadata` when provided, and returns the latency
// `TestLatencyEstimator` derives from it.
std::optional<LatencyEstimator::TimeCost> SetAndReturnCustomCallLatency(
    HloComputation* computation,
    std::optional<absl::string_view> latency_metadata) {
  TestLatencyEstimator estimator;
  HloInstruction* custom_call = computation->AddInstruction(
      HloInstruction::CreateCustomCall(ShapeUtil::MakeShape(F32, {1}), {},
                                       "test_target", "test_backend_config"));
  if (latency_metadata.has_value()) {
    custom_call->set_frontend_attribute(frontend::kXlaLatencyMetadata,
                                        *latency_metadata);
  }
  return estimator.GetLatencyFromMetadata(*custom_call);
}

TEST(LatencyEstimatorTest, GetLatencyFromMetadata) {
  VerifiedHloModule hlo_module("test_module", HloModuleConfig(),
                               /*verifier_layout_sensitive=*/false,
                               /*allow_mixed_precision_in_hlo_verifier=*/true,
                               /*shape_size_function=*/{});
  HloComputation::Builder builder("test_computation");
  HloInstruction* param = builder.AddInstruction(
      HloInstruction::CreateParameter(0, ShapeUtil::MakeShape(F32, {1}), "p0"));
  HloComputation* computation =
      hlo_module.AddEntryComputation(builder.Build(param));

  // Test case 1: Metadata present and valid.
  {
    std::optional<LatencyEstimator::TimeCost> latency =
        SetAndReturnCustomCallLatency(computation, "1000");
    ASSERT_TRUE(latency.has_value());
    // 1000 ns * 1 cycle/us / 1000 = 1 cycle.
    EXPECT_NEAR(*latency, 1.0, 1e-6);
  }

  // Test case 2: Metadata present but invalid or negative.
  {
    EXPECT_DEATH(SetAndReturnCustomCallLatency(computation, "invalid"),
                 "Failed to parse latency_metadata");
    EXPECT_DEATH(SetAndReturnCustomCallLatency(computation, "1500.5"),
                 "Failed to parse latency_metadata");
    EXPECT_DEATH(SetAndReturnCustomCallLatency(computation, "-10"),
                 "Expected latency_metadata to be non-negative");
  }

  // Test case 3: Metadata missing.
  {
    std::optional<LatencyEstimator::TimeCost> latency =
        SetAndReturnCustomCallLatency(computation, std::nullopt);
    EXPECT_FALSE(latency.has_value());
  }

  // Test case 4: Metadata present and zero.
  {
    std::optional<LatencyEstimator::TimeCost> latency =
        SetAndReturnCustomCallLatency(computation, "0");
    ASSERT_TRUE(latency.has_value());
    EXPECT_EQ(*latency, 0.0);
  }
}

absl::StatusOr<bool> RunScheduler(
    HloModule* module, SchedulerConfig sched_config = GetDefaultSchedConfig(),
    std::unique_ptr<LatencyEstimator> latency_estimator =
        std::make_unique<ApproximateLatencyEstimator>(),
    std::unique_ptr<AsyncTracker> async_tracker = nullptr,
    std::unique_ptr<LegalizeSchedulingAnnotations::Config> legalizer_config =
        nullptr,
    bool skip_async_collective_creator = false) {
  AsyncCollectiveCreator::CollectiveCreatorConfig config{
      /*convert_all_reduce=*/HloPredicateTrue,
      /*convert_all_gather=*/HloPredicateTrue,
      /*convert_collective_broadcast=*/HloPredicateTrue,
      /*convert_collective_permute=*/HloPredicateTrue};
  bool value = false;
  if (!skip_async_collective_creator) {
    ABSL_ASSIGN_OR_RETURN(value,
                     AsyncCollectiveCreator(std::move(config)).Run(module));
  }
  if (!legalizer_config) {
    legalizer_config =
        std::make_unique<LegalizeSchedulingAnnotations::Config>();
  }
  ABSL_ASSIGN_OR_RETURN(
      value,
      LegalizeSchedulingAnnotations(std::move(*legalizer_config)).Run(module));
  HloCostAnalysis::ShapeSizeFunction shape_size_bytes =
      [&shape_size_bytes](const Shape& shape) -> int64_t {
    int64_t shape_size = 0;
    if (shape.IsToken()) {
      return 0;
    }
    if (shape.IsTuple()) {
      for (auto& sub_shape : shape.tuple_shapes()) {
        shape_size += shape_size_bytes(sub_shape);
      }
      return shape_size;
    }
    return ShapeUtil::ByteSizeOfElements(shape);
  };
  if (!async_tracker) {
    async_tracker = std::make_unique<AsyncTracker>(sched_config);
  }
  AliasInfo alias_info;
  std::shared_ptr<const SchedulingContext> scheduling_context =
      std::make_shared<const SchedulingContext>(
          module, std::move(latency_estimator), std::move(async_tracker),
          &alias_info, shape_size_bytes);
  auto scheduler_core =
      std::make_unique<DefaultSchedulerCore>(scheduling_context, sched_config);
  ABSL_ASSIGN_OR_RETURN(value, LatencyHidingScheduler(scheduling_context,
                                                 std::move(scheduler_core))
                              .Run(module));

  return value;
}

int64_t ShapeSizeBytes(const Shape& shape) {
  int64_t shape_size = 0;
  if (shape.IsToken()) {
    return 0;
  }
  if (shape.IsTuple()) {
    for (auto& sub_shape : shape.tuple_shapes()) {
      shape_size += ShapeSizeBytes(sub_shape);
    }
    return shape_size;
  }
  return ShapeUtil::ByteSizeOfElements(shape);
}

class LatencyHidingSchedulerTest : public HloHardwareIndependentTestBase {
 public:
  absl::StatusOr<std::unique_ptr<HloModule>> ParseHloText(
      absl::string_view hlo_string) {
    return ParseAndReturnVerifiedModule(hlo_string, GetModuleConfigForTest());
  }

 protected:
  absl::StatusOr<std::pair<std::unique_ptr<LatencyHidingScheduler>,
                           std::shared_ptr<SchedulerCore>>>
  SetupScheduler(HloModule* module,
                 SchedulerConfig sched_config = GetDefaultSchedConfig(),
                 std::unique_ptr<LatencyEstimator> latency_estimator =
                     std::make_unique<ApproximateLatencyEstimator>(),
                 std::unique_ptr<AsyncTracker> async_tracker = nullptr,
                 DefaultSchedulerCore::TargetSchedulingRule
                     target_scheduling_rule = nullptr) {
    AsyncCollectiveCreator::CollectiveCreatorConfig config{
        /*convert_all_reduce=*/HloPredicateTrue,
        /*convert_all_gather=*/HloPredicateTrue,
        /*convert_collective_broadcast=*/HloPredicateTrue,
        /*convert_collective_permute=*/HloPredicateTrue};
    ABSL_ASSIGN_OR_RETURN(bool value,
                     AsyncCollectiveCreator(std::move(config)).Run(module));
    ABSL_ASSIGN_OR_RETURN(value, LegalizeSchedulingAnnotations(
                                LegalizeSchedulingAnnotations::Config())
                                .Run(module));

    if (!async_tracker) {
      async_tracker = std::make_unique<AsyncTracker>(sched_config);
    }
    std::shared_ptr<const SchedulingContext> scheduling_context =
        std::make_shared<const SchedulingContext>(
            module, std::move(latency_estimator), std::move(async_tracker),
            &alias_info_, ShapeSizeBytes);
    auto scheduler_core = std::make_shared<DefaultSchedulerCore>(
        scheduling_context, sched_config, std::move(target_scheduling_rule));
    auto scheduler = std::make_unique<LatencyHidingScheduler>(
        scheduling_context, scheduler_core);
    return std::make_pair(std::move(scheduler), std::move(scheduler_core));
  }
  AliasInfo alias_info_;
};

class DirectionalLatencyHidingSchedulerTest
    : public LatencyHidingSchedulerTest,
      public ::testing::WithParamInterface<bool> {
 protected:
  bool IsTopDown() const { return GetParam(); }
};

INSTANTIATE_TEST_SUITE_P(DirectionalTests,
                         DirectionalLatencyHidingSchedulerTest,
                         ::testing::Bool());

TEST_F(LatencyHidingSchedulerTest,
       TargetSchedulingRuleReceivesLiveSchedulingState) {
  constexpr absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  a = f32[8] negate(p0)
  b = f32[8] negate(p1)
  ROOT result = (f32[8], f32[8]) tuple(a, b)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseHloText(hlo_string));

  const DefaultSchedulerCore::SchedulingState* expected_state = nullptr;
  int target_rule_invocations = 0;
  auto target_rule = [&](DefaultSchedulerCore::ScheduleCandidate& a,
                         DefaultSchedulerCore::ScheduleCandidate& b)
      -> std::optional<DefaultSchedulerCore::CandidateResult> {
    ++target_rule_invocations;
    EXPECT_NE(a.scheduling_state, nullptr);
    EXPECT_EQ(a.scheduling_state, b.scheduling_state);
    EXPECT_EQ(a.scheduling_state, expected_state);
    EXPECT_NE(a.scheduling_state->sched_graph, nullptr);
    EXPECT_GT(a.scheduling_state->scheduled_count, 0);
    return std::nullopt;
  };

  ASSERT_OK_AND_ASSIGN(
      auto setup,
      SetupScheduler(module.get(), GetDefaultSchedConfig(),
                     std::make_unique<ApproximateLatencyEstimator>(), nullptr,
                     std::move(target_rule)));
  std::shared_ptr<SchedulerCore> scheduler_core = std::move(setup.second);
  ASSERT_OK(scheduler_core->InitializeScheduler(module.get()));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<SchedulerCore::SchedulingState> state,
      scheduler_core->MakeSchedulingState(module->entry_computation()));
  expected_state =
      dynamic_cast<DefaultSchedulerCore::SchedulingState*>(state.get());
  ASSERT_NE(expected_state, nullptr);

  ASSERT_OK_AND_ASSIGN(
      std::vector<HloInstruction*> sequence,
      scheduler_core->ScheduleComputation(module->entry_computation(), state));
  EXPECT_FALSE(sequence.empty());
  EXPECT_GT(target_rule_invocations, 0);
}

TEST_F(LatencyHidingSchedulerTest,
       MemoryPressureTakesPriorityOverTargetSchedulingRule) {
  constexpr absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY main {
  p0 = f32[100] parameter(0)
  large = f32[100] negate(p0)
  small = f32[1] slice(p0), slice={[0:1]}
  ROOT result = (f32[100], f32[1]) tuple(large, small)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseHloText(hlo_string));

  bool target_rule_saw_large_small = false;
  auto target_rule = [&](DefaultSchedulerCore::ScheduleCandidate& a,
                         DefaultSchedulerCore::ScheduleCandidate& b)
      -> std::optional<DefaultSchedulerCore::CandidateResult> {
    const bool a_is_small = a.node->GetInstr().name() == "small";
    const bool b_is_small = b.node->GetInstr().name() == "small";
    const bool compares_large_and_small =
        (a_is_small && b.node->GetInstr().name() == "large") ||
        (b_is_small && a.node->GetInstr().name() == "large");
    if (!compares_large_and_small) {
      return std::nullopt;
    }
    target_rule_saw_large_small = true;
    return DefaultSchedulerCore::ChooseBestCandidate(a_is_small, a, b_is_small,
                                                     b, "kPreferSmallForTest");
  };

  SchedulerConfig sched_config = GetDefaultSchedConfig();
  sched_config.memory_limit = 1;
  ASSERT_OK_AND_ASSIGN(
      auto setup,
      SetupScheduler(module.get(), sched_config,
                     std::make_unique<ApproximateLatencyEstimator>(), nullptr,
                     std::move(target_rule)));
  std::shared_ptr<SchedulerCore> scheduler_core = std::move(setup.second);
  ASSERT_OK(scheduler_core->InitializeScheduler(module.get()));
  ASSERT_OK_AND_ASSIGN(
      std::shared_ptr<SchedulerCore::SchedulingState> state,
      scheduler_core->MakeSchedulingState(module->entry_computation()));
  ASSERT_OK_AND_ASSIGN(
      std::vector<HloInstruction*> sequence,
      scheduler_core->ScheduleComputation(module->entry_computation(), state));

  EXPECT_FALSE(target_rule_saw_large_small);
  EXPECT_LT(GetIndex(sequence, "small"), GetIndex(sequence, "large"));
}

TEST_F(LatencyHidingSchedulerTest, AllGatherAsyncSimple) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true


ENTRY %module {
  %constant.19 = u32[] constant(0)
  %replica_id = u32[]{:T(128)} replica-id()
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %color_operand.1 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(
    f32[]{:T(128)} %convert), dimensions={}
  %ag-start = (f32[8,256,256], f32[16,256,256]) all-gather-start(
    f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done = f32[16,256,256] all-gather-done(
    (f32[8,256,256], f32[16,256,256]) %ag-start),
    metadata={op_type="AllGather" op_name="ag0"}
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[16,256,256]{2,1,0} parameter(2)
  p3 = f32[16,256,256]{2,1,0} parameter(3)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT a2 = f32[16,256,256]{2,1,0} add(%ag-done, c0)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  EXPECT_EQ(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag0"),
            GetIndex(new_instruction_sequence, "a2") - 1);
}

TEST_F(LatencyHidingSchedulerTest, AllGatherAsyncBalance) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY %module {
  %constant.19 = u32[] constant(0)
  %replica_id = u32[]{:T(128)} replica-id()
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %color_operand.1 = f32[1,8,256,256]{3,2,1,0:T(8,128)} broadcast(
    f32[]{:T(128)} %convert), dimensions={}
  %ag-start = (f32[1,8,256,256], f32[2,8,256,256]) all-gather-start(
    f32[1,8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done = f32[2,8,256,256] all-gather-done(
    (f32[1,8,256,256], f32[2,8,256,256]) %ag-start),
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done-bc = f32[16,256,256] bitcast(f32[2,8,256,256] %ag-done),
    metadata={op_type="Bitcast" op_name="ag0"}
  %ag-start.2 = (f32[1,8,256,256], f32[2,8,256,256]) all-gather-start(
    f32[1,8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag1"}
  %ag-done.2 = f32[2,8,256,256] all-gather-done(
    (f32[1,8,256,256], f32[2,8,256,256]) %ag-start.2),
    metadata={op_type="AllGather" op_name="ag1"}
  %ag-done-bc.2 = f32[16,256,256] bitcast(f32[2,8,256,256] %ag-done.2),
    metadata={op_type="Bitcast" op_name="ag1"}
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[16,256,256]{2,1,0} parameter(2)
  p3 = f32[16,256,256]{2,1,0} parameter(3)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb,
    metadata={op_type="AllGather" op_name="c0"}
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb,
    metadata={op_type="AllGather" op_name="c1"}
  a2 = f32[16,256,256]{2,1,0} add(c1, c0)
  ROOT t = (f32[16,256,256], f32[16,256,256], f32[16,256,256]) tuple(a2, %ag-done-bc.2, %ag-done-bc)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // We expect that the scheduling would look like this:
  //   %ag-start = all-gather-start()
  //   %c0 = convolution()
  //   %ag-done = all-gather-done()
  //   %ag-start.2 = all-gather-start()
  //   %c1 = convolution()
  //   %ag-done.2 = f32[2,8,256,256]{3,2,1,0} all-gather-done()
  // This means that the all-gathers are balanced over the two convolutions
  // rather than being unbalanced (one of the two all-gathers overlaps with
  // both the convolutons and the other with nothing).
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kConvolution,
                                        new_instruction_sequence, "c0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag0"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kConvolution,
                                        new_instruction_sequence, "c0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag0"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kConvolution,
                                        new_instruction_sequence, "c1"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag1"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kConvolution,
                                        new_instruction_sequence, "c1"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag1"));
}

TEST_F(LatencyHidingSchedulerTest, AllGatherAsyncReshaped) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true


ENTRY %module {
  %constant.19 = u32[] constant(0)
  %replica_id = u32[]{:T(128)} replica-id()
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %color_operand.1 = f32[1,8,256,256]{3,2,1,0:T(8,128)} broadcast(
    f32[]{:T(128)} %convert), dimensions={}
  %ag-start = (f32[1,8,256,256], f32[2,8,256,256]) all-gather-start(
    f32[1,8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done = f32[2,8,256,256] all-gather-done(
    (f32[1,8,256,256], f32[2,8,256,256]) %ag-start),
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done-bc = f32[16,256,256] bitcast(f32[2,8,256,256] %ag-done),
    metadata={op_type="Bitcast" op_name="ag0"}
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[16,256,256]{2,1,0} parameter(2)
  p3 = f32[16,256,256]{2,1,0} parameter(3)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT a2 = f32[16,256,256]{2,1,0} add(%ag-done-bc, c0)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  EXPECT_EQ(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag0"),
            GetIndex(new_instruction_sequence, "a2") - 2);
  EXPECT_EQ(GetOpcodeIndexUsingMetaData(HloOpcode::kBitcast,
                                        new_instruction_sequence, "ag0"),
            GetIndex(new_instruction_sequence, "a2") - 1);
}

TEST_F(LatencyHidingSchedulerTest, AllGatherAsyncOverlapped) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true


ENTRY %module {
  %constant.19 = u32[] constant(1)
  %replica_id = u32[]{:T(128)} replica-id()
  %add.1 = u32[]{:T(128)} add(replica_id, constant.19)
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %convert.1 = f32[]{:T(128)} convert(u32[]{:T(128)} %add.1)
  %color_operand.1 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert), dimensions={}
  %color_operand.2 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert.1), dimensions={}
  %ag-start = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-start.2 = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.2), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag1"}
  %ag-done = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start),
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done.2 = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start.2),
    metadata={op_type="AllGather" op_name="ag1"}
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[16,256,256]{2,1,0} parameter(2)
  p3 = f32[16,256,256]{2,1,0} parameter(3)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT a2 = f32[16,256,256]{2,1,0} add(%ag-done, %ag-done.2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag1"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag0"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag1"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag1"));
}

TEST_F(LatencyHidingSchedulerTest, AllGatherAsyncOverlapped2) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true


ENTRY %module {
  %constant.19 = u32[] constant(1)
  %replica_id = u32[]{:T(128)} replica-id()
  %add.1 = u32[]{:T(128)} add(replica_id, constant.19)
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %convert.1 = f32[]{:T(128)} convert(u32[]{:T(128)} %add.1)
  %color_operand.1 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert), dimensions={}
  %color_operand.2 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert.1), dimensions={}
  %ag-start = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-start.2 = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.2), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag1"}
  %ag-done = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start),
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done.2 = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start.2),
    metadata={op_type="AllGather" op_name="ag1"}
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  c0 = f32[16,256,256]{2,1,0} convolution(ag-done, ag-done.2),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT a2 = f32[16,256,256]{2,1,0} add(%c0, %c1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag1"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag0"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag1"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag1"));
}

TEST_F(LatencyHidingSchedulerTest, AllGatherAsyncOverlapped3) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true


ENTRY %module {
  %constant.19 = u32[] constant(1)
  %replica_id = u32[]{:T(128)} replica-id()
  %add.1 = u32[]{:T(128)} add(replica_id, constant.19)
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %convert.1 = f32[]{:T(128)} convert(u32[]{:T(128)} %add.1)
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[16,256,256]{2,1,0} parameter(2)
  p3 = f32[16,256,256]{2,1,0} parameter(3)
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  %color_operand.1 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert), dimensions={}
  %color_operand.2 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert.1), dimensions={}
  %ag-start = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-start.2 = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.2), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag1"}
  %ag-done = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start),
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done.2 = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start.2),
    metadata={op_type="AllGather" op_name="ag1"}
  c0 = f32[16,256,256]{2,1,0} convolution(ag-done, ag-done.2),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT a2 = f32[16,256,256]{2,1,0} add(%ag-done, %ag-done.2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag1"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag0"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag1"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag1"));
}

TEST_P(DirectionalLatencyHidingSchedulerTest,
       DelayDoneOfForceDelayedAsyncStart) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY %module {
  p0 = f32[8,256,256]{2,1,0} parameter(0)
  p1 = f32[8,256,256]{2,1,0} parameter(1)
  %after-all.1 = token[] after-all()
  %after-all.2 = token[] after-all()
  %send.1 = (f32[8,256,256]{2,1,0}, u32[], token[]) send(p1, %after-all.1), channel_id=1,
    metadata={op_type="Send" op_name="s1"}
  %send-done.1 = token[] send-done(%send.1), channel_id=1,
    metadata={op_type="Send" op_name="s1"}
  %send.2 = (f32[8,256,256]{2,1,0}, u32[], token[]) send(p0, %after-all.2), channel_id=2,
    metadata={op_type="Send" op_name="s2"},
    frontend_attributes={scheduler_hint="force_delay_async"}
  %send-done.2 = token[] send-done(%send.2), channel_id=2,
    metadata={op_type="Send" op_name="s2"}
  ROOT root = (token[], token[]) tuple(%send-done.2, %send-done.1)
}
)";

  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
    HloSchedule& module_schedule = hlo_module->schedule();
    HloComputation* entry_computation = hlo_module->entry_computation();

    auto sched_config = GetDefaultSchedConfig();
    sched_config.schedule_send_recvs = true;

    EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
    std::vector<HloInstruction*> new_instruction_sequence =
        module_schedule.sequence(entry_computation).instructions();
    if (VLOG_IS_ON(1)) {
      for (auto* new_i : new_instruction_sequence) {
        VLOG(1) << new_i->ToString();
      }
    }

    // `send-done.1` is after `send-done.2` because
    // `kDelayDoneOfForceDelaySend`.
    EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kSend,
                                          new_instruction_sequence, "s2"),
              GetOpcodeIndexUsingMetaData(HloOpcode::kSend,
                                          new_instruction_sequence, "s1"));
    EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kSendDone,
                                          new_instruction_sequence, "s2"),
              GetOpcodeIndexUsingMetaData(HloOpcode::kSendDone,
                                          new_instruction_sequence, "s1"));
  }
}

TEST_F(LatencyHidingSchedulerTest, AllReduceAsyncBalance) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

%add {
  %p0 = f32[] parameter(0)
  %p1 = f32[] parameter(1)
  ROOT %a = f32[] add(p0, p1)
}

ENTRY %module {
  %constant.19 = u32[] constant(0)
  %replica_id = u32[]{:T(128)} replica-id()
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %color_operand.1 = f32[2,8,256,256]{3,2,1,0:T(8,128)} broadcast(
    f32[]{:T(128)} %convert), dimensions={}
  %color_operand.2 = f32[2,8,256,256]{3,2,1,0:T(8,128)} broadcast(
    f32[]{:T(128)} %convert), dimensions={}
  %ar-start = f32[2,8,256,256] all-reduce-start(
    f32[2,8,256,256] %color_operand.1), replica_groups={{0,1}}, to_apply=%add,
    metadata={op_type="AllReduce" op_name="ar0"}
  %ar-start.2 = f32[2,8,256,256] all-reduce-start(
    f32[2,8,256,256] %color_operand.2), replica_groups={{0,1}}, to_apply=%add,
    metadata={op_type="AllReduce" op_name="ar1"}
  %ar-done = f32[2,8,256,256] all-reduce-done(
    f32[2,8,256,256] %ar-start),
    metadata={op_type="AllReduce" op_name="ar0"}
  %ar-done-bc = f32[16,256,256] bitcast(f32[2,8,256,256] %ar-done),
    metadata={op_type="Bitcast" op_name="ar0"}
  %ar-done.2 = f32[2,8,256,256] all-reduce-done(
    f32[2,8,256,256] %ar-start.2),
    metadata={op_type="AllReduce" op_name="ar1"}
  %ar-done-bc.2 = f32[16,256,256] bitcast(f32[2,8,256,256] %ar-done.2),
    metadata={op_type="Bitcast" op_name="ar1"}
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[16,256,256]{2,1,0} parameter(2)
  p3 = f32[16,256,256]{2,1,0} parameter(3)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb,
    metadata={op_type="AllReduce" op_name="c0"}
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb,
    metadata={op_type="AllReduce" op_name="c1"}
  a2 = f32[16,256,256]{2,1,0} add(c1, c0)
  ROOT t = (f32[16,256,256], f32[16,256,256], f32[16,256,256]) tuple(a2, %ar-done-bc.2, %ar-done-bc)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // We expect that the scheduling would look like this:
  //   %ar-start = all-reduce-start()
  //   %c0 = convolution()
  //   %ar-done = all-reduce-done()
  //   %ar-start.2 = all-reduce-start()
  //   %c1 = convolution()
  //   %ar-done.2 = f32[2,8,256,256]{3,2,1,0} all-reduce-done()
  // This means that the all-reduces are balanced over the two convolutions
  // rather than being unbalanced (one of the two all-reduces overlaps with
  // both the convolutons and the other with nothing).
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kConvolution,
                                        new_instruction_sequence, "c0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllReduceDone,
                                        new_instruction_sequence, "ar0"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kConvolution,
                                        new_instruction_sequence, "c0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllReduceStart,
                                        new_instruction_sequence, "ar0"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kConvolution,
                                        new_instruction_sequence, "c1"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllReduceDone,
                                        new_instruction_sequence, "ar1"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kConvolution,
                                        new_instruction_sequence, "c1"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllReduceStart,
                                        new_instruction_sequence, "ar1"));
}

TEST_F(LatencyHidingSchedulerTest, WhileLoopAliasingBug) {
  // Test for the bug in b/185524709. The second collective permute should be
  // scheduled after add0 since gte0, bitcast, and the destination buffer for
  // the second collective permute alias with each other.
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

while_cond {
  param = (bf16[8]{0}, bf16[8]{0}, pred[]) parameter(0)
  ROOT gte = pred[] get-tuple-element(param), index=2
}

while_body {
  param = (bf16[8]{0}, bf16[8]{0}, pred[]) parameter(0)
  gte0 = bf16[8]{0} get-tuple-element(param), index=0
  gte1 = pred[] get-tuple-element(param), index=2
  bitcast = bf16[8]{0} bitcast(gte0)
  collective-permute.1 = bf16[8]{0} collective-permute(gte0), source_target_pairs={{0,1},{1,2},{2,3}}
  add0 = bf16[8]{0} add(collective-permute.1, bitcast)
  negate = bf16[8]{0} negate(add0)
  collective-permute.2 = bf16[8]{0} collective-permute(collective-permute.1), source_target_pairs={{1,0},{0,3},{3,2}}
  ROOT tuple = (bf16[8]{0}, bf16[8]{0}, pred[]) tuple(collective-permute.2, negate, gte1)
}

ENTRY entry {
  p0 = bf16[8]{0} parameter(0)
  p1 = bf16[8]{0} parameter(1)
  p2 = pred[] parameter(2)
  tuple = (bf16[8]{0}, bf16[8]{0}, pred[]) tuple(p0, p1, p2)
  while = (bf16[8]{0}, bf16[8]{0}, pred[]) while(tuple), condition=while_cond, body=while_body
  gte0 = bf16[8]{0} get-tuple-element(while), index=0
  gte1 = bf16[8]{0} get-tuple-element(while), index=1
  ROOT add = bf16[8]{0} add(gte0, gte1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  EXPECT_OK(RunScheduler(hlo_module.get()));
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* while_body = hlo_module->GetComputationWithName("while_body");

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(while_body).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  // Find the collective permute start that was converted from
  // collective-permute.2 and ensure it was scheduled after add0. Otherwise,
  // gte0 will be clobbered by the async collective permute.
  const HloInstruction* cp_start =
      while_body->root_instruction()->operand(0)->operand(0);
  EXPECT_EQ(cp_start->opcode(), HloOpcode::kCollectivePermuteStart);
  EXPECT_LT(GetIndex(new_instruction_sequence, "add0"),
            GetIndex(new_instruction_sequence, cp_start->name()));
}

TEST_F(LatencyHidingSchedulerTest, ForceDelayCustomCall) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY %module {
  %p0 = f32[100] parameter(0)
  %custom-call = f32[100] custom-call(%p0), custom_call_target="foo", frontend_attributes={scheduler_hint="force_delay"}
  ROOT %copy = f32[100] copy(%custom-call)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  // We expect RunScheduler to return true because of the force_delay attribute,
  // even though there are no async collectives.
  auto result = RunScheduler(hlo_module.get());
  ASSERT_OK(result);
  EXPECT_TRUE(result.value());
}

TEST_P(DirectionalLatencyHidingSchedulerTest, ForceDelayAsyncAllGather) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY %module {
  %constant.19 = u32[] constant(1)
  %replica_id = u32[]{:T(128)} replica-id()
  %add.1 = u32[]{:T(128)} add(replica_id, constant.19)
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %convert.1 = f32[]{:T(128)} convert(u32[]{:T(128)} %add.1)
  %color_operand.1 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert), dimensions={}
  %color_operand.2 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert.1), dimensions={}
  %ag-start.2 = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.2), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag1"}
  %ag-start = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
    frontend_attributes={scheduler_hint="force_delay_async"},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start),
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done.2 = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start.2),
    metadata={op_type="AllGather" op_name="ag1"}
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT a2 = f32[16,256,256]{2,1,0} add(%ag-done, %ag-done.2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  auto sched_config = GetDefaultSchedConfig();
  sched_config.top_down_scheduling = IsTopDown();

  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // The all-gather with force_delay_async (ag0) should be scheduled earlier
  // than ag1 because force_delay_async affects the scheduling priority.
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag1"));

  // Check the order stays the same for the dones.
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag1"));
}

TEST_P(DirectionalLatencyHidingSchedulerTest,
       ForceDelayAsyncAllGatherWithPriority) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY %module {
  %constant.19 = u32[] constant(1)
  %replica_id = u32[]{:T(128)} replica-id()
  %add.1 = u32[]{:T(128)} add(replica_id, constant.19)
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %convert.1 = f32[]{:T(128)} convert(u32[]{:T(128)} %add.1)
  %color_operand.1 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert), dimensions={}
  %color_operand.2 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert.1), dimensions={}
  %ag-start.2 = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.2), replica_groups={{0,1}}, dimensions={0},
    frontend_attributes={scheduler_hint="force_delay_async",scheduler_delay_priority="1"},
    metadata={op_type="AllGather" op_name="ag1"}
  %ag-start = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
    frontend_attributes={scheduler_hint="force_delay_async",scheduler_delay_priority="2"},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start),
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done.2 = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start.2),
    metadata={op_type="AllGather" op_name="ag1"}
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT a2 = f32[16,256,256]{2,1,0} add(%ag-done, %ag-done.2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();

  auto sched_config = GetDefaultSchedConfig();
  sched_config.top_down_scheduling = IsTopDown();

  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // ag0 has higher priority (2) than ag1 (1), so ag0 should be scheduled
  // earlier (i.e., its start appears before ag1's start in the sequence).
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag1"));
}

TEST_P(DirectionalLatencyHidingSchedulerTest, ForceDelayAsyncForcesEarlyDone) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY %module {
  %replica_id = u32[]{:T(128)} replica-id()
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %color_operand.1 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert), dimensions={}
  %color_operand.2 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert), dimensions={}
  %ag-start.2 = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.2), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag1"}
  %ag-start = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start),
    frontend_attributes={scheduler_hint="force_delay_async"},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done.2 = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start.2),
    metadata={op_type="AllGather" op_name="ag1"}
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT a2 = f32[16,256,256]{2,1,0} add(%ag-done, %ag-done.2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();

  auto sched_config = GetDefaultSchedConfig();
  sched_config.top_down_scheduling = IsTopDown();

  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // ag0's done has force_delay_async, which triggers SetForceEarly on the done
  // node. In the backward scheduler, force_early causes the done to be picked
  // up first in the backward pass, making it appear later in the final
  // (forward) sequence.
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag1"));
}

TEST_F(LatencyHidingSchedulerTest, ForceDelayOnAsyncOpDelaysBothStartAndDone) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY %module {
  %constant.19 = u32[] constant(1)
  %replica_id = u32[]{:T(128)} replica-id()
  %add.1 = u32[]{:T(128)} add(replica_id, constant.19)
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %convert.1 = f32[]{:T(128)} convert(u32[]{:T(128)} %add.1)
  %color_operand.1 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert), dimensions={}
  %color_operand.2 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert.1), dimensions={}
  %ag-start.2 = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.2), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag1"}
  %ag-start = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
    frontend_attributes={scheduler_hint="force_delay"},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start),
    frontend_attributes={scheduler_hint="force_delay"},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done.2 = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start.2),
    metadata={op_type="AllGather" op_name="ag1"}
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT a2 = f32[16,256,256]{2,1,0} add(%ag-done, %ag-done.2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();

  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // ag0 has force_delay on both start and done. In the backward scheduler,
  // force_delay causes each op to be picked up later, which means both start
  // and done appear earlier in the final (forward) sequence than ag1's ops.
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherStart,
                                        new_instruction_sequence, "ag1"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAllGatherDone,
                                        new_instruction_sequence, "ag1"));
}

TEST_F(LatencyHidingSchedulerTest, WhileLoopAliasingBug2) {
  // Like WhileLoopAliasingBug above, but this time the input buffer of the
  // first collective permute aliases with the output buffer of the second
  // collective permute..
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

while_cond {
  param = (bf16[8]{0}, bf16[8]{0}, pred[]) parameter(0)
  ROOT gte = pred[] get-tuple-element(param), index=2
}

while_body {
  param = (bf16[8]{0}, bf16[8]{0}, pred[]) parameter(0)
  gte0 = bf16[8]{0} get-tuple-element(param), index=0
  gte1 = bf16[8]{0} get-tuple-element(param), index=1
  gte2 = pred[] get-tuple-element(param), index=2
  negate1 = bf16[8]{0} negate(gte1)
  collective-permute.1 = bf16[8]{0} collective-permute(gte0), source_target_pairs={{0,1},{1,2},{2,3}}
  negate0 = bf16[8]{0} negate(collective-permute.1)
  collective-permute.2 = bf16[8]{0} collective-permute(negate1), source_target_pairs={{1,0},{0,3},{3,2}}
  ROOT tuple = (bf16[8]{0}, bf16[8]{0}, pred[]) tuple(collective-permute.2, negate0, gte2)
}

ENTRY entry {
  p0 = bf16[8]{0} parameter(0)
  p1 = bf16[8]{0} parameter(1)
  p2 = pred[] parameter(2)
  tuple = (bf16[8]{0}, bf16[8]{0}, pred[]) tuple(p0, p1, p2)
  while = (bf16[8]{0}, bf16[8]{0}, pred[]) while(tuple), condition=while_cond, body=while_body
  gte0 = bf16[8]{0} get-tuple-element(while), index=0
  gte1 = bf16[8]{0} get-tuple-element(while), index=1
  ROOT add = bf16[8]{0} add(gte0, gte1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  EXPECT_OK(RunScheduler(hlo_module.get()));
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* while_body = hlo_module->GetComputationWithName("while_body");

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(while_body).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  const HloInstruction* cp_start_2 =
      while_body->root_instruction()->operand(0)->operand(0);
  EXPECT_EQ(cp_start_2->opcode(), HloOpcode::kCollectivePermuteStart);
  const HloInstruction* cp_done_1 =
      while_body->root_instruction()->operand(1)->operand(0);
  EXPECT_EQ(cp_done_1->opcode(), HloOpcode::kCollectivePermuteDone);
  EXPECT_LT(GetIndex(new_instruction_sequence, cp_done_1->name()),
            GetIndex(new_instruction_sequence, cp_start_2->name()));
}

TEST_F(LatencyHidingSchedulerTest, SingleCollectivePermuteTest) {
  absl::string_view hlo_string = R"(
    HloModule single_collective_permute_test, is_scheduled=true
    ENTRY after_optimizations_test {
    %parameter.1 = bf16[8]{0} parameter(0), sharding={replicated}
    ROOT %collective-permute.1 = bf16[8]{0} collective-permute(bf16[8]{0} parameter.1), source_target_pairs={{0,1},{1,2},{2,3}}, channel_id=1
  }
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  EXPECT_EQ(new_instruction_sequence.size(), 3);
  EXPECT_EQ(new_instruction_sequence[1]->opcode(),
            HloOpcode::kCollectivePermuteStart);
  EXPECT_EQ(new_instruction_sequence[2]->opcode(),
            HloOpcode::kCollectivePermuteDone);
}

TEST_F(LatencyHidingSchedulerTest, InplaceUpdateCPTest) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

%fused_computation.1 (param_0.1: f32[4,4,128], param_1.2: u32[]) -> f32[4,4,128] {
  %param_0.1 = f32[4,4,128]{2,1,0:T(4,128)} parameter(0)
  %constant.15 = f32[]{:T(128)} constant(1)
  %broadcast.2 = f32[2,4,128]{2,1,0:T(4,128)} broadcast(f32[]{:T(128)} %constant.15), dimensions={}
  %param_1.2 = u32[] parameter(1)
  %constant.14 = u32[] constant(0)
  ROOT %dynamic-update-slice.1 = f32[4,4,128]{2,1,0:T(4,128)} dynamic-update-slice(f32[4,4,128]{2,1,0:T(4,128)} %param_0.1, f32[2,4,128]{2,1,0:T(4,128)} %broadcast.2, u32[] %param_1.2, u32[] %constant.14, u32[] %constant.14)
}

ENTRY %module_spmd () -> f32[4,4,128] {
  %constant.8 = u32[] constant(0)
  %constant.5 = u32[] constant(2)
  %tuple.1 = (u32[], u32[], u32[]) tuple(u32[] %constant.8, u32[] %constant.8, u32[] %constant.8)
  %tuple = (u32[], u32[], u32[]) tuple(u32[] %constant.5, u32[] %constant.8, u32[] %constant.8)
  %custom-call = f32[4,4,128]{2,1,0:T(4,128)} custom-call(), custom_call_target="AllocateBuffer"
  %fusion.1 = f32[4,4,128]{2,1,0:T(4,128)} fusion(f32[4,4,128]{2,1,0:T(4,128)} %custom-call, u32[] %constant.5), kind=kLoop, calls=%fused_computation.1
  %collective-permute = f32[4,4,128]{2,1,0:T(4,128)} collective-permute(f32[4,4,128]{2,1,0:T(4,128)} %fusion.1, f32[4,4,128]{2,1,0:T(4,128)} %fusion.1, (u32[], u32[], u32[]) %tuple, (u32[], u32[], u32[]) %tuple.1), channel_id=958, source_target_pairs={{0,4},{4,0},{1,5},{5,1},{2,6},{6,2},{3,7},{7,3}}, slice_sizes={{2,4,128}}, backend_config="{\"flag_configs\":[],\"barrier_config\":{\"barrier_type\":\"CUSTOM\",\"id\":\"0\"},\"scoped_memory_configs\":[]}"
  ROOT %copy.3 = f32[4,4,128]{2,1,0:T(4,128)} copy(f32[4,4,128]{2,1,0:T(4,128)} %collective-permute)
}
)";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  EXPECT_EQ(new_instruction_sequence.size(),
            original_instruction_sequence.size() + 1);
}

TEST_F(LatencyHidingSchedulerTest, InplaceUpdateCPTest2) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

%sum (x.336: f32[], y.336: f32[]) -> f32[] {
  %x.336 = f32[]{:T(128)} parameter(0)
  %y.336 = f32[]{:T(128)} parameter(1)
  ROOT %add.5252 = f32[]{:T(128)} add(f32[]{:T(128)} %x.336, f32[]{:T(128)} %y.336)
}

ENTRY %module () -> f32[33708,1024] {
  %constant.19 = u32[] constant(0)
  %replica_id = u32[]{:T(128)} replica-id()
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %color_operand.1 = f32[2128,8,128]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert), dimensions={}
  %all-gather.1 = f32[4256,8,128]{2,1,0:T(8,128)} all-gather(f32[2128,8,128]{2,1,0:T(8,128)} %color_operand.1), replica_groups={{0,6},{2,4},{3,5},{1,7}}, dimensions={0}
  %custom-call = f32[33712,8,128]{2,1,0:T(8,128)} custom-call(), custom_call_target="AllocateBuffer"
  %dynamic-update-slice = f32[33712,8,128]{2,1,0:T(8,128)} dynamic-update-slice(f32[33712,8,128]{2,1,0:T(8,128)} %custom-call, f32[4256,8,128]{2,1,0:T(8,128)} %all-gather.1, u32[] %constant.19, u32[] %constant.19, u32[] %constant.19)
  %tuple.7 = (u32[], u32[], u32[]) tuple(u32[] %constant.19, u32[] %constant.19, u32[] %constant.19)
  %constant.20 = u32[] constant(4256)
  %tuple.8 = (u32[], u32[], u32[]) tuple(u32[] %constant.20, u32[] %constant.19, u32[] %constant.19)
  %collective-permute.3 = f32[33712,8,128]{2,1,0:T(8,128)} collective-permute(f32[33712,8,128]{2,1,0:T(8,128)} %dynamic-update-slice, f32[33712,8,128]{2,1,0:T(8,128)} %dynamic-update-slice, (u32[], u32[], u32[]) %tuple.7, (u32[], u32[], u32[]) %tuple.8), source_target_pairs={{0,2},{2,3},{3,1},{1,0},{6,4},{4,5},{5,7},{7,6}}, slice_sizes={{4256,8,128}}
  %tuple.9 = (u32[], u32[], u32[]) tuple(u32[] %constant.20, u32[] %constant.19, u32[] %constant.19)
  %constant.21 = u32[] constant(8512)
  %tuple.10 = (u32[], u32[], u32[]) tuple(u32[] %constant.21, u32[] %constant.19, u32[] %constant.19)
  %collective-permute.4 = f32[33712,8,128]{2,1,0:T(8,128)} collective-permute(f32[33712,8,128]{2,1,0:T(8,128)} %collective-permute.3, f32[33712,8,128]{2,1,0:T(8,128)} %collective-permute.3, (u32[], u32[], u32[]) %tuple.9, (u32[], u32[], u32[]) %tuple.10), source_target_pairs={{0,2},{2,3},{3,1},{1,0},{6,4},{4,5},{5,7},{7,6}}, slice_sizes={{4256,8,128}}
  %tuple.11 = (u32[], u32[], u32[]) tuple(u32[] %constant.21, u32[] %constant.19, u32[] %constant.19)
  %constant.22 = u32[] constant(12768)
  %tuple.12 = (u32[], u32[], u32[]) tuple(u32[] %constant.22, u32[] %constant.19, u32[] %constant.19)
  %collective-permute.5 = f32[33712,8,128]{2,1,0:T(8,128)} collective-permute(f32[33712,8,128]{2,1,0:T(8,128)} %collective-permute.4, f32[33712,8,128]{2,1,0:T(8,128)} %collective-permute.4, (u32[], u32[], u32[]) %tuple.11, (u32[], u32[], u32[]) %tuple.12), source_target_pairs={{0,2},{2,3},{3,1},{1,0},{6,4},{4,5},{5,7},{7,6}}, slice_sizes={{4256,8,128}}
  ROOT %bitcast.16 = f32[33708,1024]{1,0:T(8,128)} bitcast(f32[33712,8,128]{2,1,0:T(8,128)} %collective-permute.5)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  EXPECT_EQ(new_instruction_sequence.size(),
            original_instruction_sequence.size() + 4);
}

TEST_F(LatencyHidingSchedulerTest, TwoCollectivePermuteTypesOverlap) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  param = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, f32[16,128,256]{2,1,0}) parameter(0)
  gte0 = f32[16,64,256]{2,1,0} get-tuple-element(param), index=0
  gte1 = f32[16,64,256]{2,1,0} get-tuple-element(param), index=1
  cp0 = f32[16,64,256]{2,1,0} collective-permute(gte0),
    source_target_pairs={{0,1},{1,0}},
    metadata={op_type="CollectivePermute" op_name="cp0"}
  cp1 = f32[16,64,256]{2,1,0} collective-permute(cp0),
    source_target_pairs={{0,1},{1,0}},
    metadata={op_type="CollectivePermute" op_name="cp1"}
  c0 = f32[16,256,256]{2,1,0} convolution(gte0, gte1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  cp2 = f32[16,64,256]{2,1,0} collective-permute(gte1),
    source_target_pairs={{0,1},{1,0}},
    metadata={op_type="CollectivePermute" op_name="cp2"}
  c1 = f32[16,256,256]{2,1,0} convolution(cp0, gte1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  cp3 = f32[16,64,256]{2,1,0} collective-permute(cp2),
    source_target_pairs={{0,1},{1,0}},
    metadata={op_type="CollectivePermute" op_name="cp3"}
  gte2 = f32[16,128,256]{2,1,0} get-tuple-element(param), index=2
  const0 = u32[] constant(0)
  const1 = u32[] constant(8)
  tuple0 = (u32[], u32[], u32[]) tuple(u32[] const0, u32[] const0, u32[] const0)
  tuple1 = (u32[], u32[], u32[]) tuple(u32[] const1, u32[] const0, u32[] const0)
  cp4 = f32[16,128,256]{2,1,0} collective-permute(gte2, gte2, tuple0, tuple1),
    source_target_pairs={{2,3},{3,2}},
    slice_sizes={{8,128,256}},
    metadata={op_type="CollectivePermute" op_name="cp4"}
  cp5 = f32[16,128,256]{2,1,0} collective-permute(cp4, cp4, tuple0, tuple1),
    source_target_pairs={{2,3},{3,2}},
    slice_sizes={{8,128,256}},
    metadata={op_type="CollectivePermute" op_name="cp5"}
  ROOT tuple = (f32[16,256,256]{2,1,0}, f32[16,64,256]{2,1,0}, f32[16,128,256]{2,1,0}) tuple(c1, cp3, cp5)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  EXPECT_EQ(new_instruction_sequence.size(),
            original_instruction_sequence.size() + 6);

  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteStart,
                                        new_instruction_sequence, "cp0"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteStart,
                                        new_instruction_sequence, "cp2"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteStart,
                                        new_instruction_sequence, "cp4"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteDone,
                                        new_instruction_sequence, "cp0"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteDone,
                                        new_instruction_sequence, "cp2"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteDone,
                                        new_instruction_sequence, "cp4"),
            GetIndex(new_instruction_sequence, "c0"));

  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteStart,
                                        new_instruction_sequence, "cp1"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteStart,
                                        new_instruction_sequence, "cp3"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteStart,
                                        new_instruction_sequence, "cp5"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteDone,
                                        new_instruction_sequence, "cp1"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteDone,
                                        new_instruction_sequence, "cp3"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteDone,
                                        new_instruction_sequence, "cp5"),
            GetIndex(new_instruction_sequence, "c1"));
}

TEST_F(LatencyHidingSchedulerTest, SerialCollectivePermutesTest) {
  absl::string_view hlo_string = R"(
    HloModule serial_collective_permute_test, is_scheduled=true
    ENTRY after_optimizations_test {
    %parameter.1 = bf16[8]{0} parameter(0)
    %collective-permute.2 = bf16[8]{0} collective-permute(bf16[8]{0} parameter.1), source_target_pairs={{0,1},{1,2},{2,3}}
    %add.3 = bf16[8]{0} add(%parameter.1, %parameter.1)
    %add.4 = bf16[8]{0} add(%add.3, parameter.1)
    %add.5 = bf16[8]{0} add(%collective-permute.2, %add.4)
    %collective-permute.6 = bf16[8]{0} collective-permute(bf16[8]{0} add.5), source_target_pairs={{1,0},{0,3},{3,2}}
  }
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  EXPECT_EQ(original_instruction_sequence.size(), 6);
  EXPECT_EQ(new_instruction_sequence.size(), 8);
  // The new instruction sequence preserves the scheduling order of
  // non-collective-permute instructions.
  EXPECT_LT(PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[0]),
            PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[2]));
  EXPECT_LT(PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[2]),
            PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[3]));
  EXPECT_LT(PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[3]),
            PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[4]));
  EXPECT_EQ(original_instruction_sequence[0]->user_count(), 3);
  EXPECT_EQ(original_instruction_sequence[0]->users()[0]->opcode(),
            HloOpcode::kCollectivePermuteStart);
  HloInstruction* collective_permute_start_1 =
      original_instruction_sequence[0]->users()[0];
  // Collective-permute-start immediately follows its operand.
  EXPECT_EQ(
      PositionInVector(new_instruction_sequence,
                       original_instruction_sequence[0]) +
          1,
      PositionInVector(new_instruction_sequence, collective_permute_start_1));
  EXPECT_EQ(collective_permute_start_1->user_count(), 1);
  EXPECT_EQ(collective_permute_start_1->users()[0]->opcode(),
            HloOpcode::kCollectivePermuteDone);
  HloInstruction* collective_permute_done_1 =
      collective_permute_start_1->users()[0];
  // Collective-permute-done immediately leads one of its users.
  EXPECT_TRUE(
      (PositionInVector(new_instruction_sequence, collective_permute_done_1) +
           1 ==
       PositionInVector(new_instruction_sequence,
                        collective_permute_done_1->users()[0])) ||
      (PositionInVector(new_instruction_sequence, collective_permute_done_1) +
           1 ==
       PositionInVector(new_instruction_sequence,
                        collective_permute_done_1->users()[1])));
  // Collective-permute-done is scheduled before its users.
  EXPECT_TRUE(
      (PositionInVector(new_instruction_sequence, collective_permute_done_1) <
       PositionInVector(new_instruction_sequence,
                        collective_permute_done_1->users()[0])));
  // The second collective-permute starts after the first one is done.
  EXPECT_EQ(new_instruction_sequence[7]->opcode(),
            HloOpcode::kCollectivePermuteDone);
  EXPECT_GT(
      PositionInVector(new_instruction_sequence,
                       new_instruction_sequence[7]->operand(0)),
      PositionInVector(new_instruction_sequence, collective_permute_done_1));
}

TEST_F(LatencyHidingSchedulerTest, BackToBackCollectivePerGmutesTest) {
  absl::string_view hlo_string = R"(
    HloModule back_to_back_collective_permute_test, is_scheduled=true
    ENTRY after_optimizations_test {
    %parameter.1 = bf16[8]{0} parameter(0)
    %collective-permute.2 = bf16[8]{0} collective-permute(bf16[8]{0} parameter.1), source_target_pairs={{0,1},{1,2},{2,3}}
    %collective-permute.6 = bf16[8]{0} collective-permute(bf16[8]{0} collective-permute.2), source_target_pairs={{1,0},{0,3},{3,2}}
  }
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  EXPECT_EQ(original_instruction_sequence.size(), 3);
  EXPECT_EQ(new_instruction_sequence.size(), 5);
  EXPECT_EQ(original_instruction_sequence[0]->user_count(), 1);
  EXPECT_EQ(original_instruction_sequence[0]->users()[0]->opcode(),
            HloOpcode::kCollectivePermuteStart);
  HloInstruction* collective_permute_start_1 =
      original_instruction_sequence[0]->users()[0];
  // Collective-permute-start immediately follows its operand.
  EXPECT_EQ(
      PositionInVector(new_instruction_sequence,
                       original_instruction_sequence[0]) +
          1,
      PositionInVector(new_instruction_sequence, collective_permute_start_1));
  EXPECT_EQ(collective_permute_start_1->user_count(), 1);
  EXPECT_EQ(collective_permute_start_1->users()[0]->opcode(),
            HloOpcode::kCollectivePermuteDone);
  HloInstruction* collective_permute_done_1 =
      collective_permute_start_1->users()[0];
  // Collective-permute-done immediately leads one of its users.
  EXPECT_TRUE(
      (PositionInVector(new_instruction_sequence, collective_permute_done_1) +
           1 ==
       PositionInVector(new_instruction_sequence,
                        collective_permute_done_1->users()[0])) ||
      (PositionInVector(new_instruction_sequence, collective_permute_done_1) +
           1 ==
       PositionInVector(new_instruction_sequence,
                        collective_permute_done_1->users()[1])));
  // Collective-permute-done is scheduled before its users.
  EXPECT_TRUE(
      (PositionInVector(new_instruction_sequence, collective_permute_done_1) <
       PositionInVector(new_instruction_sequence,
                        collective_permute_done_1->users()[0])));
  // The second collective-permute starts after the first one is done.
  EXPECT_EQ(new_instruction_sequence[4]->opcode(),
            HloOpcode::kCollectivePermuteDone);
  EXPECT_GT(
      PositionInVector(new_instruction_sequence,
                       new_instruction_sequence[4]->operand(0)),
      PositionInVector(new_instruction_sequence, collective_permute_done_1));
}

TEST_F(LatencyHidingSchedulerTest, ParallelCollectivePermutesTest) {
  absl::string_view hlo_string = R"(
    HloModule single_collective_permute_test, is_scheduled=true
    ENTRY after_optimizations_test {
    %parameter.1 = bf16[8]{0} parameter(0)
    %collective-permute.2 = bf16[8]{0} collective-permute(bf16[8]{0} parameter.1), source_target_pairs={{0,1},{1,2},{2,3}}
    %constant.3 = bf16[] constant(1)
    %broadcast.4 = bf16[8]{0} broadcast(bf16[] %constant.3), dimensions={}
    %add.5 = bf16[8]{0} add(bf16[8]{0} %collective-permute.2, bf16[8]{0} %broadcast.4)
    %collective-permute.6 = bf16[8]{0} collective-permute(bf16[8]{0} parameter.1), source_target_pairs={{1,0},{0,3},{3,2}}
    %add.6 = bf16[8]{0} add(bf16[8]{0} %collective-permute.6, bf16[8]{0} %add.5)
  }
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // The new instruction sequence preserves the scheduling order of
  // non-collective-permute instructions.
  EXPECT_LT(PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[0]),
            PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[2]));
  EXPECT_LT(PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[2]),
            PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[3]));
  EXPECT_LT(PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[3]),
            PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[4]));
  EXPECT_LT(PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[4]),
            PositionInVector(new_instruction_sequence,
                             original_instruction_sequence[6]));
  EXPECT_EQ(original_instruction_sequence[0]->user_count(), 2);
  EXPECT_EQ(original_instruction_sequence[0]->users()[0]->opcode(),
            HloOpcode::kCollectivePermuteStart);
  EXPECT_EQ(original_instruction_sequence[0]->users()[1]->opcode(),
            HloOpcode::kCollectivePermuteStart);

  int collective_permute_1_pos = PositionInVector(
      new_instruction_sequence, original_instruction_sequence[0]->users()[0]);
  int collective_permute_2_pos = PositionInVector(
      new_instruction_sequence, original_instruction_sequence[0]->users()[1]);
  // The two collective-permutes are conducted in parallel.
  EXPECT_TRUE((collective_permute_1_pos == collective_permute_2_pos + 1) ||
              (collective_permute_1_pos + 1 == collective_permute_2_pos));
}

TEST_F(LatencyHidingSchedulerTest, MaxConcurrentCollectivePermutesTest) {
  absl::string_view hlo_string = R"(
    HloModule single_collective_permute_test, is_scheduled=true
    ENTRY after_optimizations_test {
    %parameter.1 = bf16[8]{0} parameter(0)
    %parameter.2 = bf16[8]{0} parameter(1)
    %parameter.3 = bf16[8]{0} parameter(2)
    %collective-permute.4 = bf16[8]{0} collective-permute(bf16[8]{0} parameter.1), source_target_pairs={{0,1},{1,2},{2,3}}
    %collective-permute.5 = bf16[8]{0} collective-permute(bf16[8]{0} parameter.1), source_target_pairs={{1,0},{0,3},{3,2}}
    %collective-permute.6 = bf16[8]{0} collective-permute(bf16[8]{0} parameter.2), source_target_pairs={{0,1},{1,2},{2,3}}
    %collective-permute.7 = bf16[8]{0} collective-permute(bf16[8]{0} parameter.2), source_target_pairs={{1,0},{0,3},{3,2}}
    %collective-permute.8 = bf16[8]{0} collective-permute(bf16[8]{0} parameter.3), source_target_pairs={{0,1},{1,2},{2,3}}
    %collective-permute.9 = bf16[8]{0} collective-permute(bf16[8]{0} parameter.3), source_target_pairs={{1,0},{0,3},{3,2}}
    %add.10 = bf16[8]{0} add(bf16[8]{0} %collective-permute.8, bf16[8]{0} %collective-permute.9)
    %add.11 = bf16[8]{0} add(bf16[8]{0} %collective-permute.7, bf16[8]{0} %add.10)
    %add.12 = bf16[8]{0} add(bf16[8]{0} %collective-permute.6, bf16[8]{0} %add.11)
    %add.13 = bf16[8]{0} add(bf16[8]{0} %collective-permute.5, bf16[8]{0} %add.12)
    ROOT %add.14 = bf16[8]{0} add(bf16[8]{0} %collective-permute.4, bf16[8]{0} %add.13)
  }
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  EXPECT_TRUE(
      MaxConcurrentCollectivePermutesBelowThreshold(new_instruction_sequence));
}

TEST_F(LatencyHidingSchedulerTest, BalanceChainedCollectivePermutesNoOverlap) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  param = bf16[8]{0} parameter(0)
  collective-permute.1 = bf16[8]{0} collective-permute(param), source_target_pairs={{0,1},{1,2},{2,3}}
  copy.2 = bf16[8]{0} copy(collective-permute.1)
  ROOT collective-permute.2 = bf16[8]{0} collective-permute(copy.2), source_target_pairs={{1,0},{0,3},{3,2}}
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
}

TEST_F(LatencyHidingSchedulerTest, ExistingSingleCollectivePermuteAsyncTest) {
  absl::string_view hlo_string = R"(
    HloModule single_collective_permute_test, is_scheduled=true
    ENTRY after_optimizations_test {
    p0 = f32[16,64,256]{2,1,0} parameter(0)
    p1 = f32[16,64,256]{2,1,0} parameter(1)
    p2 = f32[16,256,256]{2,1,0} parameter(2)
    c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
      window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
    %collective-permute-start.1 = (f32[16,256,256]{2,1,0},
      f32[16,256,256]{2,1,0}, u32[], u32[]) collective-permute-start(
      f32[16,256,256]{2,1,0} p2), source_target_pairs={{0,1},{1,2},{2,3}},
      channel_id=1, metadata={op_type="CollectivePermute" op_name="cp0"}
    %collective-permute-done.1 = f32[16,256,256]{2,1,0} collective-permute-done(
      (f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0},
      u32[], u32[]) collective-permute-start.1),
      metadata={op_type="CollectivePermute" op_name="cp0"}
    ROOT a = f32[16,256,256]{2,1,0} add(c0, collective-permute-done.1)
  }
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteStart,
                                        new_instruction_sequence, "cp0"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_GE(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteDone,
                                        new_instruction_sequence, "cp0"),
            GetIndex(new_instruction_sequence, "c0"));
}

TEST_F(LatencyHidingSchedulerTest, BalanceChainExtended) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[16,256,256]{2,1,0} parameter(2)
  p3 = f32[16,256,256]{2,1,0} parameter(3)
  cp0 = f32[16,256,256]{2,1,0} collective-permute(p2),
    source_target_pairs={{0,1},{1,0}},
    metadata={op_type="CollectivePermute" op_name="cp0"}
  cp1 = f32[16,256,256]{2,1,0} collective-permute(p3),
    source_target_pairs={{0,1},{1,0}},
    metadata={op_type="CollectivePermute" op_name="cp1"}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  t0 = (f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0}) tuple(cp0, cp1)
  gte0 = f32[16,256,256]{2,1,0} get-tuple-element(t0), index=0
  gte1 = f32[16,256,256]{2,1,0} get-tuple-element(t0), index=1
  cp2 = f32[16,256,256]{2,1,0} collective-permute(gte0),
    source_target_pairs={{0,1},{1,0}},
    metadata={op_type="CollectivePermute" op_name="cp2"}
  a2 = f32[16,256,256]{2,1,0} add(cp2, c0)
  cp3 = f32[16,256,256]{2,1,0} collective-permute(gte1),
    source_target_pairs={{0,1},{1,0}},
    metadata={op_type="CollectivePermute" op_name="cp3"}
  ROOT tuple = (f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0}) tuple(a2, cp3)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteStart,
                                        new_instruction_sequence, "cp0"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteStart,
                                        new_instruction_sequence, "cp1"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteDone,
                                        new_instruction_sequence, "cp0"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteDone,
                                        new_instruction_sequence, "cp1"),
            GetIndex(new_instruction_sequence, "c0"));

  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteStart,
                                        new_instruction_sequence, "cp2"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteStart,
                                        new_instruction_sequence, "cp3"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteDone,
                                        new_instruction_sequence, "cp2"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kCollectivePermuteDone,
                                        new_instruction_sequence, "cp3"),
            GetIndex(new_instruction_sequence, "c1"));
}

TEST_F(LatencyHidingSchedulerTest,
       BalanceChainedCollectivePermutesLoopedEinsum) {
  std::string hlo_string = R"(
HloModule module, is_scheduled=true

%fused_computation.1793 (param_0.4944: s32[16], param_1.5648: u32[], param_2.3959: u32[], param_3.3338: u32[], param_4.2302: u32[]) -> (s32[1], s32[1], s32[1], s32[1]) {
  %param_0.4944 = s32[16]{0:T(128)} parameter(0)
  %param_1.5648 = u32[]{:T(128)} parameter(1)
  %dynamic-slice.1806 = s32[1]{0:T(128)} dynamic-slice(s32[16]{0:T(128)} %param_0.4944, u32[]{:T(128)} %param_1.5648), dynamic_slice_sizes={1}
  %param_2.3959 = u32[]{:T(128)} parameter(2)
  %dynamic-slice.1807 = s32[1]{0:T(128)} dynamic-slice(s32[16]{0:T(128)} %param_0.4944, u32[]{:T(128)} %param_2.3959), dynamic_slice_sizes={1}
  %param_3.3338 = u32[]{:T(128)} parameter(3)
  %dynamic-slice.1808 = s32[1]{0:T(128)} dynamic-slice(s32[16]{0:T(128)} %param_0.4944, u32[]{:T(128)} %param_3.3338), dynamic_slice_sizes={1}
  %param_4.2302 = u32[]{:T(128)} parameter(4)
  %dynamic-slice.1809 = s32[1]{0:T(128)} dynamic-slice(s32[16]{0:T(128)} %param_0.4944, u32[]{:T(128)} %param_4.2302), dynamic_slice_sizes={1}
  ROOT %tuple.1384 = (s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) tuple(s32[1]{0:T(128)} %dynamic-slice.1806, s32[1]{0:T(128)} %dynamic-slice.1807, s32[1]{0:T(128)} %dynamic-slice.1808, s32[1]{0:T(128)} %dynamic-slice.1809)
}

%fused_computation.109 (param_0.225: bf16[8,1024,1,20,256,1,1]) -> bf16[8,1024,1,20,256,1,1,1] {
  %param_0.225 = bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)} parameter(0)
  ROOT %bitcast.713 = bf16[8,1024,1,20,256,1,1,1]{4,1,7,3,2,0,6,5:T(8,128)(2,1)} bitcast(bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)} %param_0.225)
}

%fused_computation.110.clone (param_0.251: s32[], param_1.277: bf16[1,20,256,1,16,4,288,1], param_2.190: s32[]) -> bf16[1,20,256,2,1,4,288,1] {
  %param_1.277 = bf16[1,20,256,1,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} parameter(1)
  %constant.6014 = bf16[]{:T(256)} constant(-inf)
  %pad.370 = bf16[1,20,256,2,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} pad(bf16[1,20,256,1,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %param_1.277, bf16[]{:T(256)} %constant.6014), padding=0_0x0_0x0_0x0_1x0_0x0_0x0_0x0_0
  %constant.6004 = s32[]{:T(128)} constant(0)
  %param_0.251 = s32[]{:T(128)} parameter(0)
  %dynamic-slice.1503 = bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} dynamic-slice(bf16[1,20,256,2,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %pad.370, s32[]{:T(128)} %constant.6004, s32[]{:T(128)} %constant.6004, s32[]{:T(128)} %constant.6004, s32[]{:T(128)} %constant.6004, /*index=5*/s32[]{:T(128)} %param_0.251, s32[]{:T(128)} %constant.6004, s32[]{:T(128)} %constant.6004, s32[]{:T(128)} %constant.6004), dynamic_slice_sizes={1,20,256,2,1,4,288,1}
  %pad.369 = bf16[1,20,256,2,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} pad(bf16[1,20,256,1,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %param_1.277, bf16[]{:T(256)} %constant.6014), padding=0_0x0_0x0_0x1_0x0_0x0_0x0_0x0_0
  %param_2.190 = s32[]{:T(128)} parameter(2)
  %dynamic-slice.1502 = bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} dynamic-slice(bf16[1,20,256,2,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %pad.369, s32[]{:T(128)} %constant.6004, s32[]{:T(128)} %constant.6004, s32[]{:T(128)} %constant.6004, s32[]{:T(128)} %constant.6004, /*index=5*/s32[]{:T(128)} %param_2.190, s32[]{:T(128)} %constant.6004, s32[]{:T(128)} %constant.6004, s32[]{:T(128)} %constant.6004), dynamic_slice_sizes={1,20,256,2,1,4,288,1}
  ROOT %maximum.513 = bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} maximum(bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %dynamic-slice.1503, bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %dynamic-slice.1502)
}

%fused_computation.108 (param_0.235: bf16[8,1024,1,20,256,1,1], param_1.276: s32[], param_2.187: bf16[1,20,256,1,16,4,288,1], param_3.145: s32[]) -> bf16[2,1,4,288,8,1024,1,1] {
  %param_1.276 = s32[]{:T(128)} parameter(1)
  %param_2.187 = bf16[1,20,256,1,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} parameter(2)
  %param_3.145 = s32[]{:T(128)} parameter(3)
  %fusion.132 = bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} fusion(s32[]{:T(128)} %param_1.276, bf16[1,20,256,1,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %param_2.187, s32[]{:T(128)} %param_3.145), kind=kLoop, calls=%fused_computation.110.clone
  %param_0.235 = bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)} parameter(0)
  %fusion.129 = bf16[8,1024,1,20,256,1,1,1]{4,1,7,3,2,0,6,5:T(8,128)(2,1)} fusion(bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)} %param_0.235), kind=kLoop, calls=%fused_computation.109
  ROOT %convolution.170 = bf16[2,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} convolution(bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %fusion.132, bf16[8,1024,1,20,256,1,1,1]{4,1,7,3,2,0,6,5:T(8,128)(2,1)} %fusion.129), window={size=1x1x8x1x20x1 pad=0_0x0_0x7_7x0_0x0_0x0_0 rhs_reversal=0x0x1x0x0x0}, dim_labels=34f501b2_2o34i015->501b2f34
}

%fused_computation.117 (param_0.248: bf16[1,4,288,8,1024,1,1], param_1.273: bf16[2,1,4,288,8,1024,1,1]) -> bf16[1,4,288,8,1024,1,1] {
  %param_0.248 = bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} parameter(0)
  %param_1.273 = bf16[2,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} parameter(1)
  %slice.1252 = bf16[1,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} slice(bf16[2,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} %param_1.273), slice={[0:1], [0:1], [0:4], [0:288], [0:8], [0:1024], [0:1], [0:1]}
  %bitcast.719 = bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} bitcast(bf16[1,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} %slice.1252)
  ROOT %add.3083 = bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} add(bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} %param_0.248, bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} %bitcast.719)
}

%fused_computation.107 (param_0.223: bf16[8,1024,1,20,256,1,1]) -> bf16[8,1024,1,20,256,1,1,1] {
  %param_0.223 = bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)} parameter(0)
  ROOT %bitcast.711 = bf16[8,1024,1,20,256,1,1,1]{4,1,7,3,2,0,6,5:T(8,128)(2,1)} bitcast(bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)} %param_0.223)
}

%fused_computation.111.clone (param_0.250: s32[], param_1.275: bf16[1,20,256,1,16,4,288,1], param_2.189: s32[]) -> bf16[1,20,256,2,1,4,288,1] {
  %param_1.275 = bf16[1,20,256,1,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} parameter(1)
  %constant.6009 = bf16[]{:T(256)} constant(-inf)
  %pad.374 = bf16[1,20,256,2,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} pad(bf16[1,20,256,1,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %param_1.275, bf16[]{:T(256)} %constant.6009), padding=0_0x0_0x0_0x0_1x0_0x0_0x0_0x0_0
  %constant.5999 = s32[]{:T(128)} constant(0)
  %param_0.250 = s32[]{:T(128)} parameter(0)
  %dynamic-slice.1507 = bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} dynamic-slice(bf16[1,20,256,2,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %pad.374, s32[]{:T(128)} %constant.5999, s32[]{:T(128)} %constant.5999, s32[]{:T(128)} %constant.5999, s32[]{:T(128)} %constant.5999, /*index=5*/s32[]{:T(128)} %param_0.250, s32[]{:T(128)} %constant.5999, s32[]{:T(128)} %constant.5999, s32[]{:T(128)} %constant.5999), dynamic_slice_sizes={1,20,256,2,1,4,288,1}
  %pad.373 = bf16[1,20,256,2,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} pad(bf16[1,20,256,1,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %param_1.275, bf16[]{:T(256)} %constant.6009), padding=0_0x0_0x0_0x1_0x0_0x0_0x0_0x0_0
  %param_2.189 = s32[]{:T(128)} parameter(2)
  %dynamic-slice.1506 = bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} dynamic-slice(bf16[1,20,256,2,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %pad.373, s32[]{:T(128)} %constant.5999, s32[]{:T(128)} %constant.5999, s32[]{:T(128)} %constant.5999, s32[]{:T(128)} %constant.5999, /*index=5*/s32[]{:T(128)} %param_2.189, s32[]{:T(128)} %constant.5999, s32[]{:T(128)} %constant.5999, s32[]{:T(128)} %constant.5999), dynamic_slice_sizes={1,20,256,2,1,4,288,1}
  ROOT %maximum.514 = bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} maximum(bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %dynamic-slice.1507, bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %dynamic-slice.1506)
}

%fused_computation.106 (param_0.239: bf16[8,1024,1,20,256,1,1], param_1.274: s32[], param_2.185: bf16[1,20,256,1,16,4,288,1], param_3.144: s32[]) -> bf16[2,1,4,288,8,1024,1,1] {
  %param_1.274 = s32[]{:T(128)} parameter(1)
  %param_2.185 = bf16[1,20,256,1,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} parameter(2)
  %param_3.144 = s32[]{:T(128)} parameter(3)
  %fusion.133 = bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} fusion(s32[]{:T(128)} %param_1.274, bf16[1,20,256,1,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %param_2.185, s32[]{:T(128)} %param_3.144), kind=kLoop, calls=%fused_computation.111.clone
  %param_0.239 = bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)} parameter(0)
  %fusion.127 = bf16[8,1024,1,20,256,1,1,1]{4,1,7,3,2,0,6,5:T(8,128)(2,1)} fusion(bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)} %param_0.239), kind=kLoop, calls=%fused_computation.107
  ROOT %convolution.169 = bf16[2,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} convolution(bf16[1,20,256,2,1,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %fusion.133, bf16[8,1024,1,20,256,1,1,1]{4,1,7,3,2,0,6,5:T(8,128)(2,1)} %fusion.127), window={size=1x1x8x1x20x1 pad=0_0x0_0x7_7x0_0x0_0x0_0 rhs_reversal=0x0x1x0x0x0}, dim_labels=34f501b2_2o34i015->501b2f34
}

%fused_computation.115 (param_0.244: bf16[1,4,288,8,1024,1,1], param_1.270: bf16[2,1,4,288,8,1024,1,1]) -> bf16[1,4,288,8,1024,1,1] {
  %param_0.244 = bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} parameter(0)
  %param_1.270 = bf16[2,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} parameter(1)
  %slice.1249 = bf16[1,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} slice(bf16[2,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} %param_1.270), slice={[0:1], [0:1], [0:4], [0:288], [0:8], [0:1024], [0:1], [0:1]}
  %bitcast.716 = bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} bitcast(bf16[1,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} %slice.1249)
  ROOT %add.3082 = bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} add(bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} %param_0.244, bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} %bitcast.716)
}

%fused_computation.113 (param_0.241: bf16[1,4,288,8,1024,1,1], param_1.267: bf16[2,4,288,8,1024,1,1]) -> bf16[1,4,288,8,1024,1,1] {
  %param_0.241 = bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} parameter(0)
  %param_1.267 = bf16[2,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} parameter(1)
  %slice.1246 = bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} slice(bf16[2,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} %param_1.267), slice={[1:2], [0:4], [0:288], [0:8], [0:1024], [0:1], [0:1]}
  ROOT %add.3081 = bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} add(bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} %param_0.241, bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} %slice.1246)
}

%fused_computation.112 (param_0.240: bf16[1,4,288,8,1024,1,1], param_1.265: bf16[2,4,288,8,1024,1,1]) -> bf16[1,4,288,8,1024,1,1] {
  %param_0.240 = bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} parameter(0)
  %param_1.265 = bf16[2,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} parameter(1)
  %slice.1245 = bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} slice(bf16[2,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} %param_1.265), slice={[1:2], [0:4], [0:288], [0:8], [0:1024], [0:1], [0:1]}
  ROOT %add.3080 = bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} add(bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} %param_0.240, bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} %slice.1245)
}
)";
  hlo_string += R"(

ENTRY entry {
  %param.163 = (bf16[1,20,256,16,4,288,1]{2,5,1,4,3,6,0:T(8,128)(2,1)}, bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)}, u32[]{:T(128)}) parameter(0)
  %get-tuple-element.20289 = bf16[1,20,256,16,4,288,1]{2,5,1,4,3,6,0:T(8,128)(2,1)} get-tuple-element((bf16[1,20,256,16,4,288,1]{2,5,1,4,3,6,0:T(8,128)(2,1)}, bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)}, u32[]{:T(128)}) %param.163), index=0
  %get-tuple-element.20290 = bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)} get-tuple-element((bf16[1,20,256,16,4,288,1]{2,5,1,4,3,6,0:T(8,128)(2,1)}, bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)}, u32[]{:T(128)}) %param.163), index=1
  %get-tuple-element.20291 = bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} get-tuple-element((bf16[1,20,256,16,4,288,1]{2,5,1,4,3,6,0:T(8,128)(2,1)}, bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)}, u32[]{:T(128)}) %param.163), index=2
  %collective-permute.8 = bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} collective-permute(bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} %get-tuple-element.20291), channel_id=22, source_target_pairs={{0,15},{1,0},{2,1},{3,2},{4,3},{5,4},{6,5},{7,6},{8,7},{9,8},{10,9},{11,10},{12,11},{13,12},{14,13},{15,14}}, backend_config="{\"flag_configs\":[],\"barrier_config\":{\"barrier_type\":\"CUSTOM\",\"id\":\"0\"}}"
  %iota.36 = s32[16]{0:T(128)} iota(), iota_dimension=0
  %constant.3283 = u32[1024]{0:T(1024)} constant({...})
  %partition-id.6 = u32[]{:T(128)} partition-id()
  %dynamic-slice.254 = u32[1]{0:T(128)} dynamic-slice(u32[1024]{0:T(1024)} %constant.3283, u32[]{:T(128)} %partition-id.6), dynamic_slice_sizes={1}
  %bitcast.55 = u32[]{:T(128)} bitcast(u32[1]{0:T(128)} %dynamic-slice.254)
  %constant.5148 = u32[]{:T(128)} constant(8)
  %add.2615 = u32[]{:T(128)} add(u32[]{:T(128)} %bitcast.55, u32[]{:T(128)} %constant.5148)
  %get-tuple-element.20293 = u32[]{:T(128)} get-tuple-element((bf16[1,20,256,16,4,288,1]{2,5,1,4,3,6,0:T(8,128)(2,1)}, bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)}, u32[]{:T(128)}) %param.163), index=4
  %copy.2385 = u32[]{:T(128)} copy(u32[]{:T(128)} %get-tuple-element.20293)
  %constant.3305 = u32[]{:T(128)} constant(1)
  %add.1503 = u32[]{:T(128)} add(u32[]{:T(128)} %copy.2385, u32[]{:T(128)} %constant.3305)
  %subtract.200 = u32[]{:T(128)} subtract(u32[]{:T(128)} %add.2615, u32[]{:T(128)} %add.1503)
  %constant.4875 = u32[]{:T(128)} constant(15)
  %and.29 = u32[]{:T(128)} and(u32[]{:T(128)} %subtract.200, u32[]{:T(128)} %constant.4875)
  %add.1504 = u32[]{:T(128)} add(u32[]{:T(128)} %add.1503, u32[]{:T(128)} %bitcast.55)
  %constant.3285 = u32[]{:T(128)} constant(9)
  %add.1506 = u32[]{:T(128)} add(u32[]{:T(128)} %add.1504, u32[]{:T(128)} %constant.3285)
  %and.28 = u32[]{:T(128)} and(u32[]{:T(128)} %add.1506, u32[]{:T(128)} %constant.4875)
  %subtract.198 = u32[]{:T(128)} subtract(u32[]{:T(128)} %add.2615, u32[]{:T(128)} %copy.2385)
  %and.27 = u32[]{:T(128)} and(u32[]{:T(128)} %subtract.198, u32[]{:T(128)} %constant.4875)
  %add.1498 = u32[]{:T(128)} add(u32[]{:T(128)} %copy.2385, u32[]{:T(128)} %bitcast.55)
  %add.1500 = u32[]{:T(128)} add(u32[]{:T(128)} %add.1498, u32[]{:T(128)} %constant.3285)
  %and.26 = u32[]{:T(128)} and(u32[]{:T(128)} %add.1500, u32[]{:T(128)} %constant.4875)
  %fusion.1987 = (s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) fusion(s32[16]{0:T(128)} %iota.36, u32[]{:T(128)} %and.29, u32[]{:T(128)} %and.28, u32[]{:T(128)} %and.27, u32[]{:T(128)} %and.26), kind=kLoop, calls=%fused_computation.1793
  %get-tuple-element.19793 = s32[1]{0:T(128)} get-tuple-element((s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) %fusion.1987), index=3
  %bitcast.56 = s32[]{:T(128)} bitcast(s32[1]{0:T(128)} %get-tuple-element.19793)
  %bitcast.54 = bf16[1,20,256,1,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} bitcast(bf16[1,20,256,16,4,288,1]{2,5,1,4,3,6,0:T(8,128)(2,1)} %get-tuple-element.20289)
  %get-tuple-element.19792 = s32[1]{0:T(128)} get-tuple-element((s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) %fusion.1987), index=2
  %bitcast.57 = s32[]{:T(128)} bitcast(s32[1]{0:T(128)} %get-tuple-element.19792)
  %fusion.128 = bf16[2,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} fusion(bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)} %get-tuple-element.20290, s32[]{:T(128)} %bitcast.56, bf16[1,20,256,1,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %bitcast.54, s32[]{:T(128)} %bitcast.57), kind=kOutput, calls=%fused_computation.108
  %fusion.139 = bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} fusion(bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} %collective-permute.8, bf16[2,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} %fusion.128), kind=kLoop, calls=%fused_computation.117
  %collective-permute.10 = bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} collective-permute(bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} %fusion.139), channel_id=24, source_target_pairs={{0,15},{1,0},{2,1},{3,2},{4,3},{5,4},{6,5},{7,6},{8,7},{9,8},{10,9},{11,10},{12,11},{13,12},{14,13},{15,14}}, backend_config="{\"flag_configs\":[],\"barrier_config\":{\"barrier_type\":\"CUSTOM\",\"id\":\"0\"}}"
  %get-tuple-element.19791 = s32[1]{0:T(128)} get-tuple-element((s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) %fusion.1987), index=1
  %bitcast.60 = s32[]{:T(128)} bitcast(s32[1]{0:T(128)} %get-tuple-element.19791)
  %get-tuple-element.19790 = s32[1]{0:T(128)} get-tuple-element((s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) %fusion.1987), index=0
  %bitcast.61 = s32[]{:T(128)} bitcast(s32[1]{0:T(128)} %get-tuple-element.19790)
  %fusion.126 = bf16[2,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} fusion(bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)} %get-tuple-element.20290, s32[]{:T(128)} %bitcast.60, bf16[1,20,256,1,16,4,288,1]{2,6,3,1,0,7,5,4:T(8,128)(2,1)} %bitcast.54, s32[]{:T(128)} %bitcast.61), kind=kOutput, calls=%fused_computation.106
  %fusion.137 = bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} fusion(bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} %collective-permute.10, bf16[2,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} %fusion.126), kind=kLoop, calls=%fused_computation.115
  %get-tuple-element.20292 = bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} get-tuple-element((bf16[1,20,256,16,4,288,1]{2,5,1,4,3,6,0:T(8,128)(2,1)}, bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)}, u32[]{:T(128)}) %param.163), index=3
  %collective-permute.9 = bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} collective-permute(bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} %get-tuple-element.20292), channel_id=23, source_target_pairs={{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{7,8},{8,9},{9,10},{10,11},{11,12},{12,13},{13,14},{14,15},{15,0}}, backend_config="{\"flag_configs\":[],\"barrier_config\":{\"barrier_type\":\"CUSTOM\",\"id\":\"1\"}}"
  %bitcast.63 = bf16[2,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} bitcast(bf16[2,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} %fusion.128)
  %fusion.135 = bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} fusion(bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} %collective-permute.9, bf16[2,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} %bitcast.63), kind=kLoop, calls=%fused_computation.113
  %collective-permute.11 = bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} collective-permute(bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} %fusion.135), channel_id=25, source_target_pairs={{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{7,8},{8,9},{9,10},{10,11},{11,12},{12,13},{13,14},{14,15},{15,0}}, backend_config="{\"flag_configs\":[],\"barrier_config\":{\"barrier_type\":\"CUSTOM\",\"id\":\"1\"}}"
  %bitcast.64 = bf16[2,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} bitcast(bf16[2,1,4,288,8,1024,1,1]{5,3,0,7,6,4,2,1:T(8,128)(2,1)} %fusion.126)
  %fusion.134 = bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} fusion(bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} %collective-permute.11, bf16[2,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} %bitcast.64), kind=kLoop, calls=%fused_computation.112
  %constant.5023 = u32[]{:T(128)} constant(2)
  %add.1925 = u32[]{:T(128)} add(u32[]{:T(128)} %copy.2385, u32[]{:T(128)} %constant.5023)
  ROOT %tuple.1457 = (bf16[1,20,256,16,4,288,1]{2,5,1,4,3,6,0:T(8,128)(2,1)}, bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)}, bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)}, u32[]{:T(128)}) tuple(bf16[1,20,256,16,4,288,1]{2,5,1,4,3,6,0:T(8,128)(2,1)} %get-tuple-element.20289, bf16[8,1024,1,20,256,1,1]{4,1,3,0,6,5,2:T(8,128)(2,1)} %get-tuple-element.20290, bf16[1,4,288,8,1024,1,1]{4,2,3,1,6,5,0:T(8,128)(2,1)} %fusion.137, bf16[1,4,288,8,1024,1,1]{4,2,0,3,1,6,5:T(8,128)(2,1)} %fusion.134, u32[]{:T(128)} %add.1925)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start"),
            GetIndex(new_instruction_sequence, "fusion.128"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.2"),
            GetIndex(new_instruction_sequence, "fusion.128"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done"),
            GetIndex(new_instruction_sequence, "fusion.128"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.2"),
            GetIndex(new_instruction_sequence, "fusion.128"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.1"),
            GetIndex(new_instruction_sequence, "fusion.126"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.3"),
            GetIndex(new_instruction_sequence, "fusion.126"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.1"),
            GetIndex(new_instruction_sequence, "fusion.126"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.3"),
            GetIndex(new_instruction_sequence, "fusion.126"));
}

TEST_F(LatencyHidingSchedulerTest, MoveCentainConv) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[16,256,256]{2,1,0} parameter(2)
  p3 = f32[16,256,256]{2,1,0} parameter(3)
  cp0 = f32[16,256,256]{2,1,0} collective-permute(p2),
    source_target_pairs={{0,1},{1,0}}
  cp1 = f32[16,256,256]{2,1,0} collective-permute(p3),
    source_target_pairs={{0,1},{1,0}}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  a0 = f32[16,256,256]{2,1,0} add(cp0, c1)
  cp2 = f32[16,256,256]{2,1,0} collective-permute(a0),
    source_target_pairs={{0,1},{1,0}}
  a2 = f32[16,256,256]{2,1,0} add(cp2, c0)
  a1 = f32[16,256,256]{2,1,0} add(cp1, c1)
  cp3 = f32[16,256,256]{2,1,0} collective-permute(a1),
    source_target_pairs={{0,1},{1,0}}
  ROOT tuple = (f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0}) tuple(a2, cp3)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.1"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.1"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.2"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.3"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.2"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.3"),
            GetIndex(new_instruction_sequence, "c0"));
}

TEST_F(LatencyHidingSchedulerTest,
       BalanceChainedCollectivePermutesLoopedEinsum2) {
  std::string hlo_string = R"(
HloModule module, is_scheduled=true

%fused_computation.1851 (param_0.5170: s32[32], param_1.5848: u32[], param_2.4103: u32[], param_3.3513: u32[], param_4.2356: u32[]) -> (s32[1], s32[1], s32[1], s32[1]) {
  %param_0.5170 = s32[32]{0:T(128)} parameter(0)
  %param_1.5848 = u32[]{:T(128)} parameter(1)
  %dynamic-slice.1636 = s32[1]{0:T(128)} dynamic-slice(s32[32]{0:T(128)} %param_0.5170, u32[]{:T(128)} %param_1.5848), dynamic_slice_sizes={1}
  %param_2.4103 = u32[]{:T(128)} parameter(2)
  %dynamic-slice.1637 = s32[1]{0:T(128)} dynamic-slice(s32[32]{0:T(128)} %param_0.5170, u32[]{:T(128)} %param_2.4103), dynamic_slice_sizes={1}
  %param_3.3513 = u32[]{:T(128)} parameter(3)
  %dynamic-slice.1638 = s32[1]{0:T(128)} dynamic-slice(s32[32]{0:T(128)} %param_0.5170, u32[]{:T(128)} %param_3.3513), dynamic_slice_sizes={1}
  %param_4.2356 = u32[]{:T(128)} parameter(4)
  %dynamic-slice.1639 = s32[1]{0:T(128)} dynamic-slice(s32[32]{0:T(128)} %param_0.5170, u32[]{:T(128)} %param_4.2356), dynamic_slice_sizes={1}
  ROOT %tuple.1297 = (s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) tuple(s32[1]{0:T(128)} %dynamic-slice.1636, s32[1]{0:T(128)} %dynamic-slice.1637, s32[1]{0:T(128)} %dynamic-slice.1638, s32[1]{0:T(128)} %dynamic-slice.1639)
}

%fused_computation.117 (param_0.249: bf16[16,1024,1,10,256,1]) -> bf16[16,1024,1,10,256,1,1] {
  %param_0.249 = bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} parameter(0)
  ROOT %bitcast.672 = bf16[16,1024,1,10,256,1,1]{4,1,6,3,2,0,5:T(8,128)(2,1)} bitcast(bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} %param_0.249)
}

%fused_computation.124.clone (param_0.277: s32[], param_1.330: bf16[1,10,256,1,32,576,1], param_2.233: s32[]) -> bf16[1,10,256,2,1,576,1] {
  %param_1.330 = bf16[1,10,256,1,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} parameter(1)
  %constant.5658 = bf16[]{:T(256)} constant(-inf)
  %pad.357 = bf16[1,10,256,2,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} pad(bf16[1,10,256,1,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %param_1.330, bf16[]{:T(256)} %constant.5658), padding=0_0x0_0x0_0x0_1x0_0x0_0x0_0
  %constant.5648 = s32[]{:T(128)} constant(0)
  %param_0.277 = s32[]{:T(128)} parameter(0)
  %dynamic-slice.1327 = bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} dynamic-slice(bf16[1,10,256,2,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %pad.357, s32[]{:T(128)} %constant.5648, s32[]{:T(128)} %constant.5648, s32[]{:T(128)} %constant.5648, s32[]{:T(128)} %constant.5648, /*index=5*/s32[]{:T(128)} %param_0.277, s32[]{:T(128)} %constant.5648, s32[]{:T(128)} %constant.5648), dynamic_slice_sizes={1,10,256,2,1,576,1}
  %pad.363 = bf16[1,10,256,2,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} pad(bf16[1,10,256,1,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %param_1.330, bf16[]{:T(256)} %constant.5658), padding=0_0x0_0x0_0x1_0x0_0x0_0x0_0
  %param_2.233 = s32[]{:T(128)} parameter(2)
  %dynamic-slice.1333 = bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} dynamic-slice(bf16[1,10,256,2,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %pad.363, s32[]{:T(128)} %constant.5648, s32[]{:T(128)} %constant.5648, s32[]{:T(128)} %constant.5648, s32[]{:T(128)} %constant.5648, /*index=5*/s32[]{:T(128)} %param_2.233, s32[]{:T(128)} %constant.5648, s32[]{:T(128)} %constant.5648), dynamic_slice_sizes={1,10,256,2,1,576,1}
  ROOT %maximum.510 = bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} maximum(bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %dynamic-slice.1327, bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %dynamic-slice.1333)
}

%fused_computation.116 (param_0.264: bf16[16,1024,1,10,256,1], param_1.329: s32[], param_2.230: bf16[1,10,256,1,32,576,1], param_3.197: s32[]) -> bf16[2,1,576,16,1024,1,1] {
  %param_1.329 = s32[]{:T(128)} parameter(1)
  %param_2.230 = bf16[1,10,256,1,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} parameter(2)
  %param_3.197 = s32[]{:T(128)} parameter(3)
  %fusion.155 = bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} fusion(s32[]{:T(128)} %param_1.329, bf16[1,10,256,1,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %param_2.230, s32[]{:T(128)} %param_3.197), kind=kLoop, calls=%fused_computation.124.clone
  %param_0.264 = bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} parameter(0)
  %fusion.147 = bf16[16,1024,1,10,256,1,1]{4,1,6,3,2,0,5:T(8,128)(2,1)} fusion(bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} %param_0.264), kind=kLoop, calls=%fused_computation.117
  ROOT %convolution.168 = bf16[2,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} convolution(bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %fusion.155, bf16[16,1024,1,10,256,1,1]{4,1,6,3,2,0,5:T(8,128)(2,1)} %fusion.147), window={size=1x16x1x10x1 pad=0_0x15_15x0_0x0_0x0_0 rhs_reversal=0x1x0x0x0}, dim_labels=23f40b1_1o23i04->40b1f23
}

%fused_computation.123 (param_0.258: bf16[1,576,16,1024,1,1], param_1.306: bf16[2,1,576,16,1024,1,1]) -> bf16[1,576,16,1024,1,1] {
  %param_0.258 = bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} parameter(0)
  %param_1.306 = bf16[2,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} parameter(1)
  %slice.1132 = bf16[1,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} slice(bf16[2,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} %param_1.306), slice={[0:1], [0:1], [0:576], [0:16], [0:1024], [0:1], [0:1]}
  %bitcast.678 = bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} bitcast(bf16[1,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} %slice.1132)
  ROOT %add.3125 = bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} add(bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} %param_0.258, bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} %bitcast.678)
}

%fused_computation.115 (param_0.247: bf16[16,1024,1,10,256,1]) -> bf16[16,1024,1,10,256,1,1] {
  %param_0.247 = bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} parameter(0)
  ROOT %bitcast.670 = bf16[16,1024,1,10,256,1,1]{4,1,6,3,2,0,5:T(8,128)(2,1)} bitcast(bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} %param_0.247)
}

%fused_computation.125.clone (param_0.276: s32[], param_1.328: bf16[1,10,256,1,32,576,1], param_2.232: s32[]) -> bf16[1,10,256,2,1,576,1] {
  %param_1.328 = bf16[1,10,256,1,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} parameter(1)
  %constant.5653 = bf16[]{:T(256)} constant(-inf)
  %pad.360 = bf16[1,10,256,2,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} pad(bf16[1,10,256,1,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %param_1.328, bf16[]{:T(256)} %constant.5653), padding=0_0x0_0x0_0x0_1x0_0x0_0x0_0
  %constant.5643 = s32[]{:T(128)} constant(0)
  %param_0.276 = s32[]{:T(128)} parameter(0)
  %dynamic-slice.1330 = bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} dynamic-slice(bf16[1,10,256,2,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %pad.360, s32[]{:T(128)} %constant.5643, s32[]{:T(128)} %constant.5643, s32[]{:T(128)} %constant.5643, s32[]{:T(128)} %constant.5643, /*index=5*/s32[]{:T(128)} %param_0.276, s32[]{:T(128)} %constant.5643, s32[]{:T(128)} %constant.5643), dynamic_slice_sizes={1,10,256,2,1,576,1}
  %pad.366 = bf16[1,10,256,2,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} pad(bf16[1,10,256,1,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %param_1.328, bf16[]{:T(256)} %constant.5653), padding=0_0x0_0x0_0x1_0x0_0x0_0x0_0
  %param_2.232 = s32[]{:T(128)} parameter(2)
  %dynamic-slice.1336 = bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} dynamic-slice(bf16[1,10,256,2,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %pad.366, s32[]{:T(128)} %constant.5643, s32[]{:T(128)} %constant.5643, s32[]{:T(128)} %constant.5643, s32[]{:T(128)} %constant.5643, /*index=5*/s32[]{:T(128)} %param_2.232, s32[]{:T(128)} %constant.5643, s32[]{:T(128)} %constant.5643), dynamic_slice_sizes={1,10,256,2,1,576,1}
  ROOT %maximum.512 = bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} maximum(bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %dynamic-slice.1330, bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %dynamic-slice.1336)
}

%fused_computation.114 (param_0.269: bf16[16,1024,1,10,256,1], param_1.327: s32[], param_2.228: bf16[1,10,256,1,32,576,1], param_3.196: s32[]) -> bf16[2,1,576,16,1024,1,1] {
  %param_1.327 = s32[]{:T(128)} parameter(1)
  %param_2.228 = bf16[1,10,256,1,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} parameter(2)
  %param_3.196 = s32[]{:T(128)} parameter(3)
  %fusion.157 = bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} fusion(s32[]{:T(128)} %param_1.327, bf16[1,10,256,1,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %param_2.228, s32[]{:T(128)} %param_3.196), kind=kLoop, calls=%fused_computation.125.clone
  %param_0.269 = bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} parameter(0)
  %fusion.145 = bf16[16,1024,1,10,256,1,1]{4,1,6,3,2,0,5:T(8,128)(2,1)} fusion(bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} %param_0.269), kind=kLoop, calls=%fused_computation.115
  ROOT %convolution.167 = bf16[2,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} convolution(bf16[1,10,256,2,1,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %fusion.157, bf16[16,1024,1,10,256,1,1]{4,1,6,3,2,0,5:T(8,128)(2,1)} %fusion.145), window={size=1x16x1x10x1 pad=0_0x15_15x0_0x0_0x0_0 rhs_reversal=0x1x0x0x0}, dim_labels=23f40b1_1o23i04->40b1f23
}

%fused_computation.121 (param_0.254: bf16[1,576,16,1024,1,1], param_1.303: bf16[2,1,576,16,1024,1,1]) -> bf16[1,576,16,1024,1,1] {
  %param_0.254 = bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} parameter(0)
  %param_1.303 = bf16[2,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} parameter(1)
  %slice.1129 = bf16[1,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} slice(bf16[2,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} %param_1.303), slice={[0:1], [0:1], [0:576], [0:16], [0:1024], [0:1], [0:1]}
  %bitcast.675 = bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} bitcast(bf16[1,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} %slice.1129)
  ROOT %add.3124 = bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} add(bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} %param_0.254, bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} %bitcast.675)
}

%fused_computation.119 (param_0.251: bf16[1,576,16,1024,1,1], param_1.300: bf16[2,576,16,1024,1,1]) -> bf16[1,576,16,1024,1,1] {
  %param_0.251 = bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} parameter(0)
  %param_1.300 = bf16[2,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} parameter(1)
  %slice.1126 = bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} slice(bf16[2,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} %param_1.300), slice={[1:2], [0:576], [0:16], [0:1024], [0:1], [0:1]}
  ROOT %add.3123 = bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} add(bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} %param_0.251, bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} %slice.1126)
}

%fused_computation.118 (param_0.250: bf16[1,576,16,1024,1,1], param_1.298: bf16[2,576,16,1024,1,1]) -> bf16[1,576,16,1024,1,1] {
  %param_0.250 = bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} parameter(0)
  %param_1.298 = bf16[2,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} parameter(1)
  %slice.1125 = bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} slice(bf16[2,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} %param_1.298), slice={[1:2], [0:576], [0:16], [0:1024], [0:1], [0:1]}
  ROOT %add.3122 = bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} add(bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} %param_0.250, bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} %slice.1125)
}
)";
  hlo_string += R"(
ENTRY entry {
  %constant.4782 = u32[]{:T(128)} constant(16)
  %constant.4661 = u32[]{:T(128)} constant(2)
  %constant.4517 = u32[]{:T(128)} constant(31)
  %constant.3078 = u32[]{:T(128)} constant(1)
  %constant.3060 = u32[]{:T(128)} constant(17)
  %partition-id.6 = u32[]{:T(128)} partition-id()
  %param.139 = (bf16[1,10,256,32,576,1]{2,4,1,3,5,0:T(8,128)(2,1)}, bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) parameter(0)
  %get-tuple-element.16007 = u32[]{:T(128)} get-tuple-element((bf16[1,10,256,32,576,1]{2,4,1,3,5,0:T(8,128)(2,1)}, bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) %param.139), index=4
  %copy.1385 = u32[]{:T(128)} copy(u32[]{:T(128)} %get-tuple-element.16007)
  %add.1492 = u32[]{:T(128)} add(u32[]{:T(128)} %copy.1385, u32[]{:T(128)} %constant.3078)
  %add.1938 = u32[]{:T(128)} add(u32[]{:T(128)} %copy.1385, u32[]{:T(128)} %constant.4661)
  %get-tuple-element.16004 = bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} get-tuple-element((bf16[1,10,256,32,576,1]{2,4,1,3,5,0:T(8,128)(2,1)}, bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) %param.139), index=1
  %get-tuple-element.16003 = bf16[1,10,256,32,576,1]{2,4,1,3,5,0:T(8,128)(2,1)} get-tuple-element((bf16[1,10,256,32,576,1]{2,4,1,3,5,0:T(8,128)(2,1)}, bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) %param.139), index=0
  %bitcast.58 = bf16[1,10,256,1,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} bitcast(bf16[1,10,256,32,576,1]{2,4,1,3,5,0:T(8,128)(2,1)} %get-tuple-element.16003)
  %get-tuple-element.16005 = bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} get-tuple-element((bf16[1,10,256,32,576,1]{2,4,1,3,5,0:T(8,128)(2,1)}, bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) %param.139), index=2
  %get-tuple-element.16006 = bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} get-tuple-element((bf16[1,10,256,32,576,1]{2,4,1,3,5,0:T(8,128)(2,1)}, bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) %param.139), index=3
  %constant.3058 = u32[1024]{0:T(1024)} constant({...})
  %dynamic-slice.218 = u32[1]{0:T(128)} dynamic-slice(u32[1024]{0:T(1024)} %constant.3058, u32[]{:T(128)} %partition-id.6), dynamic_slice_sizes={1}
  %bitcast.59 = u32[]{:T(128)} bitcast(u32[1]{0:T(128)} %dynamic-slice.218)
  %add.1493 = u32[]{:T(128)} add(u32[]{:T(128)} %add.1492, u32[]{:T(128)} %bitcast.59)
  %add.1495 = u32[]{:T(128)} add(u32[]{:T(128)} %add.1493, u32[]{:T(128)} %constant.3060)
  %and.28 = u32[]{:T(128)} and(u32[]{:T(128)} %add.1495, u32[]{:T(128)} %constant.4517)
  %add.2636 = u32[]{:T(128)} add(u32[]{:T(128)} %bitcast.59, u32[]{:T(128)} %constant.4782)
  %subtract.200 = u32[]{:T(128)} subtract(u32[]{:T(128)} %add.2636, u32[]{:T(128)} %add.1492)
  %and.29 = u32[]{:T(128)} and(u32[]{:T(128)} %subtract.200, u32[]{:T(128)} %constant.4517)
  %subtract.198 = u32[]{:T(128)} subtract(u32[]{:T(128)} %add.2636, u32[]{:T(128)} %copy.1385)
  %and.27 = u32[]{:T(128)} and(u32[]{:T(128)} %subtract.198, u32[]{:T(128)} %constant.4517)
  %add.1487 = u32[]{:T(128)} add(u32[]{:T(128)} %copy.1385, u32[]{:T(128)} %bitcast.59)
  %add.1489 = u32[]{:T(128)} add(u32[]{:T(128)} %add.1487, u32[]{:T(128)} %constant.3060)
  %and.26 = u32[]{:T(128)} and(u32[]{:T(128)} %add.1489, u32[]{:T(128)} %constant.4517)
  %iota.60 = s32[32]{0:T(128)} iota(), iota_dimension=0
  %fusion.2068 = (s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) fusion(s32[32]{0:T(128)} %iota.60, u32[]{:T(128)} %and.29, u32[]{:T(128)} %and.28, u32[]{:T(128)} %and.27, u32[]{:T(128)} %and.26), kind=kLoop, calls=%fused_computation.1851
  %get-tuple-element.15499 = s32[1]{0:T(128)} get-tuple-element((s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) %fusion.2068), index=3
  %bitcast.60 = s32[]{:T(128)} bitcast(s32[1]{0:T(128)} %get-tuple-element.15499)
  %get-tuple-element.15498 = s32[1]{0:T(128)} get-tuple-element((s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) %fusion.2068), index=2
  %bitcast.61 = s32[]{:T(128)} bitcast(s32[1]{0:T(128)} %get-tuple-element.15498)
  %get-tuple-element.15497 = s32[1]{0:T(128)} get-tuple-element((s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) %fusion.2068), index=1
  %bitcast.64 = s32[]{:T(128)} bitcast(s32[1]{0:T(128)} %get-tuple-element.15497)
  %get-tuple-element.15496 = s32[1]{0:T(128)} get-tuple-element((s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) %fusion.2068), index=0
  %bitcast.65 = s32[]{:T(128)} bitcast(s32[1]{0:T(128)} %get-tuple-element.15496)
  %collective-permute.9 = bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} collective-permute(bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} %get-tuple-element.16006), channel_id=23, source_target_pairs={{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{7,8},{8,9},{9,10},{10,11},{11,12},{12,13},{13,14},{14,15},{15,16},{16,17},{17,18},{18,19},{19,20},{20,21},{21,22},{22,23},{23,24},{24,25},{25,26},{26,27},{27,28},{28,29},{29,30},{30,31},{31,0}}, backend_config="{\"flag_configs\":[],\"barrier_config\":{\"barrier_type\":\"CUSTOM\",\"id\":\"1\"}}"
  %collective-permute.8 = bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} collective-permute(bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} %get-tuple-element.16005), channel_id=22, source_target_pairs={{0,31},{1,0},{2,1},{3,2},{4,3},{5,4},{6,5},{7,6},{8,7},{9,8},{10,9},{11,10},{12,11},{13,12},{14,13},{15,14},{16,15},{17,16},{18,17},{19,18},{20,19},{21,20},{22,21},{23,22},{24,23},{25,24},{26,25},{27,26},{28,27},{29,28},{30,29},{31,30}}, backend_config="{\"flag_configs\":[],\"barrier_config\":{\"barrier_type\":\"CUSTOM\",\"id\":\"0\"}}"
  %fusion.144 = bf16[2,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} fusion(bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} %get-tuple-element.16004, s32[]{:T(128)} %bitcast.64, bf16[1,10,256,1,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %bitcast.58, s32[]{:T(128)} %bitcast.65), kind=kOutput, calls=%fused_computation.114
  %bitcast.68 = bf16[2,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} bitcast(bf16[2,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} %fusion.144)
  %fusion.146 = bf16[2,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} fusion(bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} %get-tuple-element.16004, s32[]{:T(128)} %bitcast.60, bf16[1,10,256,1,32,576,1]{2,5,3,1,0,6,4:T(8,128)(2,1)} %bitcast.58, s32[]{:T(128)} %bitcast.61), kind=kOutput, calls=%fused_computation.116
  %fusion.153 = bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} fusion(bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} %collective-permute.8, bf16[2,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} %fusion.146), kind=kLoop, calls=%fused_computation.123
  %collective-permute.10 = bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} collective-permute(bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} %fusion.153), channel_id=24, source_target_pairs={{0,31},{1,0},{2,1},{3,2},{4,3},{5,4},{6,5},{7,6},{8,7},{9,8},{10,9},{11,10},{12,11},{13,12},{14,13},{15,14},{16,15},{17,16},{18,17},{19,18},{20,19},{21,20},{22,21},{23,22},{24,23},{25,24},{26,25},{27,26},{28,27},{29,28},{30,29},{31,30}}, backend_config="{\"flag_configs\":[],\"barrier_config\":{\"barrier_type\":\"CUSTOM\",\"id\":\"0\"}}"
  %fusion.151 = bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} fusion(bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} %collective-permute.10, bf16[2,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} %fusion.144), kind=kLoop, calls=%fused_computation.121
  %bitcast.67 = bf16[2,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} bitcast(bf16[2,1,576,16,1024,1,1]{4,2,0,6,5,3,1:T(8,128)(2,1)} %fusion.146)
  %fusion.149 = bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} fusion(bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} %collective-permute.9, bf16[2,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} %bitcast.67), kind=kLoop, calls=%fused_computation.119
  %collective-permute.11 = bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} collective-permute(bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} %fusion.149), channel_id=25, source_target_pairs={{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{7,8},{8,9},{9,10},{10,11},{11,12},{12,13},{13,14},{14,15},{15,16},{16,17},{17,18},{18,19},{19,20},{20,21},{21,22},{22,23},{23,24},{24,25},{25,26},{26,27},{27,28},{28,29},{29,30},{30,31},{31,0}}, backend_config="{\"flag_configs\":[],\"barrier_config\":{\"barrier_type\":\"CUSTOM\",\"id\":\"1\"}}"
  %fusion.148 = bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} fusion(bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} %collective-permute.11, bf16[2,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} %bitcast.68), kind=kLoop, calls=%fused_computation.118
  ROOT %tuple.1373 = (bf16[1,10,256,32,576,1]{2,4,1,3,5,0:T(8,128)(2,1)}, bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)}, bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) tuple(bf16[1,10,256,32,576,1]{2,4,1,3,5,0:T(8,128)(2,1)} %get-tuple-element.16003, bf16[16,1024,1,10,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} %get-tuple-element.16004, bf16[1,576,16,1024,1,1]{3,1,2,5,4,0:T(8,128)(2,1)} %fusion.151, bf16[1,576,16,1024,1,1]{3,1,0,2,5,4:T(8,128)(2,1)} %fusion.148, u32[]{:T(128)} %add.1938)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start"),
            GetIndex(new_instruction_sequence, "fusion.146"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.1"),
            GetIndex(new_instruction_sequence, "fusion.146"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done"),
            GetIndex(new_instruction_sequence, "fusion.146"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.1"),
            GetIndex(new_instruction_sequence, "fusion.146"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.2"),
            GetIndex(new_instruction_sequence, "fusion.144"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.3"),
            GetIndex(new_instruction_sequence, "fusion.144"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.2"),
            GetIndex(new_instruction_sequence, "fusion.144"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.3"),
            GetIndex(new_instruction_sequence, "fusion.144"));
}

TEST_F(LatencyHidingSchedulerTest,
       BalanceChainedCollectivePermutesLoopedEinsum3) {
  std::string hlo_string = R"(
HloModule module, is_scheduled=true

%fused_computation.1799 (param_0.4926: s32[16], param_1.5709: u32[], param_2.3976: u32[], param_3.3386: u32[], param_4.2299: u32[]) -> (s32[1], s32[1], s32[1], s32[1]) {
  %param_0.4926 = s32[16]{0:T(128)} parameter(0)
  %param_1.5709 = u32[]{:T(128)} parameter(1)
  %dynamic-slice.1611 = s32[1]{0:T(128)} dynamic-slice(s32[16]{0:T(128)} %param_0.4926, u32[]{:T(128)} %param_1.5709), dynamic_slice_sizes={1}
  %param_2.3976 = u32[]{:T(128)} parameter(2)
  %dynamic-slice.1612 = s32[1]{0:T(128)} dynamic-slice(s32[16]{0:T(128)} %param_0.4926, u32[]{:T(128)} %param_2.3976), dynamic_slice_sizes={1}
  %param_3.3386 = u32[]{:T(128)} parameter(3)
  %dynamic-slice.1613 = s32[1]{0:T(128)} dynamic-slice(s32[16]{0:T(128)} %param_0.4926, u32[]{:T(128)} %param_3.3386), dynamic_slice_sizes={1}
  %param_4.2299 = u32[]{:T(128)} parameter(4)
  %dynamic-slice.1614 = s32[1]{0:T(128)} dynamic-slice(s32[16]{0:T(128)} %param_0.4926, u32[]{:T(128)} %param_4.2299), dynamic_slice_sizes={1}
  ROOT %tuple.1346 = (s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) tuple(s32[1]{0:T(128)} %dynamic-slice.1611, s32[1]{0:T(128)} %dynamic-slice.1612, s32[1]{0:T(128)} %dynamic-slice.1613, s32[1]{0:T(128)} %dynamic-slice.1614)
}

%fused_computation.243 (param_0.505: bf16[8,2048,2,576,1,1], param_1.586: bf16[8,2048,2,576,1,1]) -> bf16[8,2048,4,576,1,1] {
  %param_1.586 = bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} parameter(1)
  %constant.5838 = bf16[]{:T(256)} constant(-inf)
  %pad.368 = bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} pad(bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %param_1.586, bf16[]{:T(256)} %constant.5838), padding=0_0x0_0x0_2x0_0x0_0x0_0
  %param_0.505 = bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} parameter(0)
  %pad.367 = bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} pad(bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %param_0.505, bf16[]{:T(256)} %constant.5838), padding=0_0x0_0x2_0x0_0x0_0x0_0
  ROOT %maximum.528 = bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} maximum(bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %pad.368, bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %pad.367)
}

%fused_computation.244 (param_0.507: bf16[8,2048,2,576,1,1], param_1.585: bf16[8,2048,2,576,1,1]) -> bf16[8,2048,4,576,1,1] {
  %param_1.585 = bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} parameter(1)
  %constant.5832 = bf16[]{:T(256)} constant(-inf)
  %pad.370 = bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} pad(bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %param_1.585, bf16[]{:T(256)} %constant.5832), padding=0_0x0_0x0_2x0_0x0_0x0_0
  %param_0.507 = bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} parameter(0)
  %pad.369 = bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} pad(bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %param_0.507, bf16[]{:T(256)} %constant.5832), padding=0_0x0_0x2_0x0_0x0_0x0_0
  ROOT %maximum.529 = bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} maximum(bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %pad.370, bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %pad.369)
}

%fused_computation.247 (param_0.511: bf16[8,2048,2,2,576,1,1]) -> bf16[8,2048,2,2,576,1,1] {
  %param_0.511 = bf16[8,2048,2,2,576,1,1]{1,4,6,5,3,2,0:T(8,128)(2,1)} parameter(0)
  ROOT %copy.2292 = bf16[8,2048,2,2,576,1,1]{1,4,2,3,6,5,0:T(8,128)(2,1)} copy(bf16[8,2048,2,2,576,1,1]{1,4,6,5,3,2,0:T(8,128)(2,1)} %param_0.511)
}

%fused_computation.248.clone (param_0.526: s32[], param_1.589: bf16[1,32,576,1,36,256,1], param_2.400: s32[]) -> bf16[2,2,576,1,36,256,1] {
  %param_1.589 = bf16[1,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} parameter(1)
  %constant.5843 = bf16[]{:T(256)} constant(-inf)
  %pad.378 = bf16[2,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} pad(bf16[1,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %param_1.589, bf16[]{:T(256)} %constant.5843), padding=0_1x0_0x0_0x0_0x0_0x0_0x0_0
  %constant.5853 = s32[]{:T(128)} constant(0)
  %param_0.526 = s32[]{:T(128)} parameter(0)
  %dynamic-slice.1382 = bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} dynamic-slice(bf16[2,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %pad.378, s32[]{:T(128)} %constant.5853, s32[]{:T(128)} %param_0.526, s32[]{:T(128)} %constant.5853, s32[]{:T(128)} %constant.5853, /*index=5*/s32[]{:T(128)} %constant.5853, s32[]{:T(128)} %constant.5853, s32[]{:T(128)} %constant.5853), dynamic_slice_sizes={2,2,576,1,36,256,1}
  %pad.377 = bf16[2,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} pad(bf16[1,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %param_1.589, bf16[]{:T(256)} %constant.5843), padding=1_0x0_0x0_0x0_0x0_0x0_0x0_0
  %param_2.400 = s32[]{:T(128)} parameter(2)
  %dynamic-slice.1381 = bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} dynamic-slice(bf16[2,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %pad.377, s32[]{:T(128)} %constant.5853, s32[]{:T(128)} %param_2.400, s32[]{:T(128)} %constant.5853, s32[]{:T(128)} %constant.5853, /*index=5*/s32[]{:T(128)} %constant.5853, s32[]{:T(128)} %constant.5853, s32[]{:T(128)} %constant.5853), dynamic_slice_sizes={2,2,576,1,36,256,1}
  ROOT %maximum.532 = bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} maximum(bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %dynamic-slice.1382, bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %dynamic-slice.1381)
}

%fused_computation.246 (param_0.521: bf16[8,2048,2,2,576,1,1], param_1.588: s32[], param_2.399: bf16[1,32,576,1,36,256,1], param_3.247: s32[]) -> bf16[8,2048,1,36,256,1,1] {
  %param_0.521 = bf16[8,2048,2,2,576,1,1]{1,4,6,5,3,2,0:T(8,128)(2,1)} parameter(0)
  %fusion.268 = bf16[8,2048,2,2,576,1,1]{1,4,2,3,6,5,0:T(8,128)(2,1)} fusion(bf16[8,2048,2,2,576,1,1]{1,4,6,5,3,2,0:T(8,128)(2,1)} %param_0.521), kind=kLoop, calls=%fused_computation.247
  %param_1.588 = s32[]{:T(128)} parameter(1)
  %param_2.399 = bf16[1,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} parameter(2)
  %param_3.247 = s32[]{:T(128)} parameter(3)
  %fusion.271 = bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} fusion(s32[]{:T(128)} %param_1.588, bf16[1,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %param_2.399, s32[]{:T(128)} %param_3.247), kind=kLoop, calls=%fused_computation.248.clone
  ROOT %convolution.172 = bf16[8,2048,1,36,256,1,1]{4,1,6,5,3,2,0:T(8,128)(2,1)} convolution(bf16[8,2048,2,2,576,1,1]{1,4,2,3,6,5,0:T(8,128)(2,1)} %fusion.268, bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %fusion.271), window={size=1x1x36x2x2 pad=0_0x0_0x35_35x0_0x0_0 rhs_reversal=0x1x1x0x0}, dim_labels=0b43f12_43i12o0->0b12f34
}

%fused_computation.245 (param_0.508: bf16[8,2048,2,2,576,1,1]) -> bf16[8,2048,2,2,576,1,1] {
  %param_0.508 = bf16[8,2048,2,2,576,1,1]{1,4,6,5,3,2,0:T(8,128)(2,1)} parameter(0)
  ROOT %copy.2290 = bf16[8,2048,2,2,576,1,1]{1,4,2,3,6,5,0:T(8,128)(2,1)} copy(bf16[8,2048,2,2,576,1,1]{1,4,6,5,3,2,0:T(8,128)(2,1)} %param_0.508)
}

%fused_computation.249.clone (param_0.525: s32[], param_1.587: bf16[1,32,576,1,36,256,1], param_2.398: s32[]) -> bf16[2,2,576,1,36,256,1] {
  %param_1.587 = bf16[1,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} parameter(1)
  %constant.5837 = bf16[]{:T(256)} constant(-inf)
  %pad.382 = bf16[2,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} pad(bf16[1,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %param_1.587, bf16[]{:T(256)} %constant.5837), padding=0_1x0_0x0_0x0_0x0_0x0_0x0_0
  %constant.5848 = s32[]{:T(128)} constant(0)
  %param_0.525 = s32[]{:T(128)} parameter(0)
  %dynamic-slice.1386 = bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} dynamic-slice(bf16[2,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %pad.382, s32[]{:T(128)} %constant.5848, s32[]{:T(128)} %param_0.525, s32[]{:T(128)} %constant.5848, s32[]{:T(128)} %constant.5848, /*index=5*/s32[]{:T(128)} %constant.5848, s32[]{:T(128)} %constant.5848, s32[]{:T(128)} %constant.5848), dynamic_slice_sizes={2,2,576,1,36,256,1}
  %pad.381 = bf16[2,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} pad(bf16[1,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %param_1.587, bf16[]{:T(256)} %constant.5837), padding=1_0x0_0x0_0x0_0x0_0x0_0x0_0
  %param_2.398 = s32[]{:T(128)} parameter(2)
  %dynamic-slice.1385 = bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} dynamic-slice(bf16[2,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %pad.381, s32[]{:T(128)} %constant.5848, s32[]{:T(128)} %param_2.398, s32[]{:T(128)} %constant.5848, s32[]{:T(128)} %constant.5848, /*index=5*/s32[]{:T(128)} %constant.5848, s32[]{:T(128)} %constant.5848, s32[]{:T(128)} %constant.5848), dynamic_slice_sizes={2,2,576,1,36,256,1}
  ROOT %maximum.533 = bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} maximum(bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %dynamic-slice.1386, bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %dynamic-slice.1385)
}

%fused_computation.241 (param_0.503: bf16[8,2048,1,36,256,1], param_1.561: bf16[8,2048,1,36,256,1,1], param_2.397: bf16[8,2048,2,2,576,1,1], param_3.246: s32[], param_4.127: bf16[1,32,576,1,36,256,1], param_5.55: s32[]) -> bf16[8,2048,1,36,256,1] {
  %param_0.503 = bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} parameter(0)
  %param_1.561 = bf16[8,2048,1,36,256,1,1]{4,1,6,5,3,2,0:T(8,128)(2,1)} parameter(1)
  %bitcast.599 = bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} bitcast(bf16[8,2048,1,36,256,1,1]{4,1,6,5,3,2,0:T(8,128)(2,1)} %param_1.561)
  %add.3146 = bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} add(bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} %param_0.503, bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} %bitcast.599)
  %param_2.397 = bf16[8,2048,2,2,576,1,1]{1,4,6,5,3,2,0:T(8,128)(2,1)} parameter(2)
  %fusion.266 = bf16[8,2048,2,2,576,1,1]{1,4,2,3,6,5,0:T(8,128)(2,1)} fusion(bf16[8,2048,2,2,576,1,1]{1,4,6,5,3,2,0:T(8,128)(2,1)} %param_2.397), kind=kLoop, calls=%fused_computation.245
  %param_3.246 = s32[]{:T(128)} parameter(3)
  %param_4.127 = bf16[1,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} parameter(4)
  %param_5.55 = s32[]{:T(128)} parameter(5)
  %fusion.272 = bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} fusion(s32[]{:T(128)} %param_3.246, bf16[1,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %param_4.127, s32[]{:T(128)} %param_5.55), kind=kLoop, calls=%fused_computation.249.clone
  %convolution.171 = bf16[8,2048,1,36,256,1,1]{4,1,6,5,3,2,0:T(8,128)(2,1)} convolution(bf16[8,2048,2,2,576,1,1]{1,4,2,3,6,5,0:T(8,128)(2,1)} %fusion.266, bf16[2,2,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %fusion.272), window={size=1x1x36x2x2 pad=0_0x0_0x35_35x0_0x0_0 rhs_reversal=0x1x1x0x0}, dim_labels=0b43f12_43i12o0->0b12f34
  %bitcast.596 = bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} bitcast(bf16[8,2048,1,36,256,1,1]{4,1,6,5,3,2,0:T(8,128)(2,1)} %convolution.171)
  ROOT %add.3143 = bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} add(bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} %add.3146, bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} %bitcast.596)
}
)";
  hlo_string += R"(
ENTRY entry {
  %constant.4735 = u32[]{:T(128)} constant(2)
  %constant.4598 = u32[]{:T(128)} constant(15)
  %constant.3341 = u32[]{:T(128)} constant(1)
  %partition-id.16 = u32[]{:T(128)} partition-id()
  %param.149 = (bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, bf16[32,576,1,36,256,1]{4,1,0,3,5,2:T(8,128)(2,1)}, bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) parameter(0)
  %get-tuple-element.21127 = u32[]{:T(128)} get-tuple-element((bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, bf16[32,576,1,36,256,1]{4,1,0,3,5,2:T(8,128)(2,1)}, bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) %param.149), index=4
  %copy.2357 = u32[]{:T(128)} copy(u32[]{:T(128)} %get-tuple-element.21127)
  %add.1530 = u32[]{:T(128)} add(u32[]{:T(128)} %copy.2357, u32[]{:T(128)} %constant.3341)
  %add.1943 = u32[]{:T(128)} add(u32[]{:T(128)} %copy.2357, u32[]{:T(128)} %constant.4735)
  %get-tuple-element.21124 = bf16[32,576,1,36,256,1]{4,1,0,3,5,2:T(8,128)(2,1)} get-tuple-element((bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, bf16[32,576,1,36,256,1]{4,1,0,3,5,2:T(8,128)(2,1)}, bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) %param.149), index=1
  %bitcast.98 = bf16[1,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} bitcast(bf16[32,576,1,36,256,1]{4,1,0,3,5,2:T(8,128)(2,1)} %get-tuple-element.21124)
  %get-tuple-element.21123 = bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} get-tuple-element((bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, bf16[32,576,1,36,256,1]{4,1,0,3,5,2:T(8,128)(2,1)}, bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) %param.149), index=0
  %get-tuple-element.21125 = bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} get-tuple-element((bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, bf16[32,576,1,36,256,1]{4,1,0,3,5,2:T(8,128)(2,1)}, bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) %param.149), index=2
  %get-tuple-element.21126 = bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} get-tuple-element((bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, bf16[32,576,1,36,256,1]{4,1,0,3,5,2:T(8,128)(2,1)}, bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) %param.149), index=3
  %constant.3344 = s32[16]{0:T(128)} constant({...})
  %constant.3339 = u32[256]{0:T(256)} constant({...})
  %dynamic-slice.312 = u32[1]{0:T(128)} dynamic-slice(u32[256]{0:T(256)} %constant.3339, u32[]{:T(128)} %partition-id.16), dynamic_slice_sizes={1}
  %bitcast.99 = u32[]{:T(128)} bitcast(u32[1]{0:T(128)} %dynamic-slice.312)
  %add.1531 = u32[]{:T(128)} add(u32[]{:T(128)} %add.1530, u32[]{:T(128)} %bitcast.99)
  %and.40 = u32[]{:T(128)} and(u32[]{:T(128)} %add.1531, u32[]{:T(128)} %constant.4598)
  %add.2637 = u32[]{:T(128)} add(u32[]{:T(128)} %bitcast.99, u32[]{:T(128)} %constant.4598)
  %subtract.216 = u32[]{:T(128)} subtract(u32[]{:T(128)} %add.2637, u32[]{:T(128)} %add.1530)
  %and.41 = u32[]{:T(128)} and(u32[]{:T(128)} %subtract.216, u32[]{:T(128)} %constant.4598)
  %subtract.214 = u32[]{:T(128)} subtract(u32[]{:T(128)} %add.2637, u32[]{:T(128)} %copy.2357)
  %and.39 = u32[]{:T(128)} and(u32[]{:T(128)} %subtract.214, u32[]{:T(128)} %constant.4598)
  %add.1527 = u32[]{:T(128)} add(u32[]{:T(128)} %copy.2357, u32[]{:T(128)} %bitcast.99)
  %and.38 = u32[]{:T(128)} and(u32[]{:T(128)} %add.1527, u32[]{:T(128)} %constant.4598)
  %fusion.1974 = (s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) fusion(s32[16]{0:T(128)} %constant.3344, u32[]{:T(128)} %and.41, u32[]{:T(128)} %and.40, u32[]{:T(128)} %and.39, u32[]{:T(128)} %and.38), kind=kLoop, calls=%fused_computation.1799
  %get-tuple-element.20616 = s32[1]{0:T(128)} get-tuple-element((s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) %fusion.1974), index=3
  %bitcast.100 = s32[]{:T(128)} bitcast(s32[1]{0:T(128)} %get-tuple-element.20616)
  %get-tuple-element.20615 = s32[1]{0:T(128)} get-tuple-element((s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) %fusion.1974), index=2
  %bitcast.101 = s32[]{:T(128)} bitcast(s32[1]{0:T(128)} %get-tuple-element.20615)
  %get-tuple-element.20614 = s32[1]{0:T(128)} get-tuple-element((s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) %fusion.1974), index=1
  %bitcast.104 = s32[]{:T(128)} bitcast(s32[1]{0:T(128)} %get-tuple-element.20614)
  %get-tuple-element.20613 = s32[1]{0:T(128)} get-tuple-element((s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}, s32[1]{0:T(128)}) %fusion.1974), index=0
  %bitcast.105 = s32[]{:T(128)} bitcast(s32[1]{0:T(128)} %get-tuple-element.20613)
  %copy.2356 = bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} copy(bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %get-tuple-element.21126)
  %collective-permute.23 = bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} collective-permute(bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %copy.2356), channel_id=51, source_target_pairs={{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{7,8},{8,9},{9,10},{10,11},{11,12},{12,13},{13,14},{14,15},{15,0}}, backend_config="{\"flag_configs\":[],\"barrier_config\":{\"barrier_type\":\"CUSTOM\",\"id\":\"1\"},\"scoped_memory_configs\":[]}"
  %copy.2354 = bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} copy(bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %get-tuple-element.21123)
  %collective-permute.22 = bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} collective-permute(bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %copy.2354), channel_id=50, source_target_pairs={{0,15},{1,0},{2,1},{3,2},{4,3},{5,4},{6,5},{7,6},{8,7},{9,8},{10,9},{11,10},{12,11},{13,12},{14,13},{15,14}}, backend_config="{\"flag_configs\":[],\"barrier_config\":{\"barrier_type\":\"CUSTOM\",\"id\":\"0\"},\"scoped_memory_configs\":[]}"
  %fusion.264 = bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} fusion(bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %copy.2356, bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %copy.2354), kind=kLoop, calls=%fused_computation.243
  %bitcast.97 = bf16[8,2048,2,2,576,1,1]{1,4,6,5,3,2,0:T(8,128)(2,1)} bitcast(bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %fusion.264)
  %collective-permute.24 = bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} collective-permute(bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %collective-permute.22), channel_id=52, source_target_pairs={{0,15},{1,0},{2,1},{3,2},{4,3},{5,4},{6,5},{7,6},{8,7},{9,8},{10,9},{11,10},{12,11},{13,12},{14,13},{15,14}}, backend_config="{\"flag_configs\":[],\"barrier_config\":{\"barrier_type\":\"CUSTOM\",\"id\":\"0\"},\"scoped_memory_configs\":[]}"
  %fusion.265 = bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} fusion(bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %collective-permute.23, bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %collective-permute.22), kind=kLoop, calls=%fused_computation.244
  %collective-permute.25 = bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} collective-permute(bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %collective-permute.23), channel_id=53, source_target_pairs={{0,1},{1,2},{2,3},{3,4},{4,5},{5,6},{6,7},{7,8},{8,9},{9,10},{10,11},{11,12},{12,13},{13,14},{14,15},{15,0}}, backend_config="{\"flag_configs\":[],\"barrier_config\":{\"barrier_type\":\"CUSTOM\",\"id\":\"1\"},\"scoped_memory_configs\":[]}"
  %bitcast.103 = bf16[8,2048,2,2,576,1,1]{1,4,6,5,3,2,0:T(8,128)(2,1)} bitcast(bf16[8,2048,4,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %fusion.265)
  %fusion.267 = bf16[8,2048,1,36,256,1,1]{4,1,6,5,3,2,0:T(8,128)(2,1)} fusion(bf16[8,2048,2,2,576,1,1]{1,4,6,5,3,2,0:T(8,128)(2,1)} %bitcast.97, s32[]{:T(128)} %bitcast.100, bf16[1,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %bitcast.98, s32[]{:T(128)} %bitcast.101), kind=kOutput, calls=%fused_computation.246
  %fusion.262 = bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} fusion(bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} %get-tuple-element.21125, bf16[8,2048,1,36,256,1,1]{4,1,6,5,3,2,0:T(8,128)(2,1)} %fusion.267, bf16[8,2048,2,2,576,1,1]{1,4,6,5,3,2,0:T(8,128)(2,1)} %bitcast.103, s32[]{:T(128)} %bitcast.104, bf16[1,32,576,1,36,256,1]{5,2,0,1,4,3,6:T(8,128)(2,1)} %bitcast.98, /*index=5*/s32[]{:T(128)} %bitcast.105), kind=kOutput, calls=%fused_computation.241
  ROOT %tuple.1419 = (bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, bf16[32,576,1,36,256,1]{4,1,0,3,5,2:T(8,128)(2,1)}, bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)}, bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)}, u32[]{:T(128)}) tuple(bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %collective-permute.24, bf16[32,576,1,36,256,1]{4,1,0,3,5,2:T(8,128)(2,1)} %get-tuple-element.21124, bf16[8,2048,1,36,256,1]{4,1,3,0,5,2:T(8,128)(2,1)} %fusion.262, bf16[8,2048,2,576,1,1]{1,3,2,0,5,4:T(8,128)(2,1)} %collective-permute.25, u32[]{:T(128)} %add.1943)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start"),
            GetIndex(new_instruction_sequence, "fusion.267"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.1"),
            GetIndex(new_instruction_sequence, "fusion.267"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done"),
            GetIndex(new_instruction_sequence, "fusion.267"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.1"),
            GetIndex(new_instruction_sequence, "fusion.267"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.2"),
            GetIndex(new_instruction_sequence, "fusion.262"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.3"),
            GetIndex(new_instruction_sequence, "fusion.262"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.2"),
            GetIndex(new_instruction_sequence, "fusion.262"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.3"),
            GetIndex(new_instruction_sequence, "fusion.262"));
}

TEST_F(LatencyHidingSchedulerTest, MoveCentainConv2) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[16,256,256]{2,1,0} parameter(2)
  p3 = f32[16,256,64]{2,1,0} parameter(3)
  cp0 = f32[16,64,256]{2,1,0} collective-permute(p0),
    source_target_pairs={{0,1},{1,0}}
  cp1 = f32[16,64,256]{2,1,0} collective-permute(p1),
    source_target_pairs={{0,1},{1,0}}
  cp2 = f32[16,64,256]{2,1,0} collective-permute(cp0),
    source_target_pairs={{0,1},{1,0}}
  cp3 = f32[16,64,256]{2,1,0} collective-permute(cp1),
    source_target_pairs={{0,1},{1,0}}
  a0 = f32[16,64,256]{2,1,0} add(cp0, cp1)
  c0 = f32[16,64,256]{2,1,0} convolution(p2, p3),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[16,256,256]{2,1,0} convolution(a0, c0),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT tuple = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, f32[16,256,256]{2,1,0}) tuple(cp2, cp3, c1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.1"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.1"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.2"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.3"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.2"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-done.3"),
            GetIndex(new_instruction_sequence, "c1"));
}

TEST_F(LatencyHidingSchedulerTest, WhileOverlapLimit) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

while_cond {
  param = (bf16[8]{0}, bf16[8]{0}, pred[]) parameter(0)
  ROOT gte = pred[] get-tuple-element(param), index=2
}

while_body {
  param = (bf16[8]{0}, bf16[8]{0}, pred[]) parameter(0)
  gte0 = bf16[8]{0} get-tuple-element(param), index=0
  gte1 = pred[] get-tuple-element(param), index=2
  bitcast = bf16[8]{0} bitcast(gte0)
  cps.1 = (bf16[8]{0}, bf16[8]{0}, u32[], u32[]) collective-permute-start(gte0), source_target_pairs={{0,1},{1,2},{2,3}}
  cpd.1 = bf16[8]{0} collective-permute-done(cps.1)
  add0 = bf16[8]{0} add(cpd.1, bitcast)
  negate = bf16[8]{0} negate(add0)
  cps.2 = (bf16[8]{0}, bf16[8]{0}, u32[], u32[]) collective-permute-start(gte0), source_target_pairs={{1,0},{0,3},{3,2}}
  cpd.2 = bf16[8]{0} collective-permute-done(cps.2)
  ROOT tuple = (bf16[8]{0}, bf16[8]{0}, pred[]) tuple(cpd.2, negate, gte1)
}

ENTRY entry {
  p0 = bf16[8]{0} parameter(0)
  p1 = bf16[8]{0} parameter(1)
  p2 = pred[] parameter(2)
  tuple = (bf16[8]{0}, bf16[8]{0}, pred[]) tuple(p0, p1, p2)
  while = (bf16[8]{0}, bf16[8]{0}, pred[]) while(tuple), condition=while_cond, body=while_body
  cps.3 = (bf16[8]{0}, bf16[8]{0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{0,1},{1,2},{2,3}}
  cpd.3 = bf16[8]{0} collective-permute-done(cps.3)
  gte = bf16[8]{0} get-tuple-element(while), index=0
  ROOT add = bf16[8]{0} add(gte, cpd.3)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  auto sched_config = GetDefaultSchedConfig();

  // With collective-permute overlap limit of 1, (cps.3, cpd.3) cannot overlap
  // the while, due to the two collective-permutes in the while body.
  sched_config.collective_permute_overlap_limit = 1;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  EXPECT_TRUE(GetIndex(new_instruction_sequence, "cpd.3") <
                  GetIndex(new_instruction_sequence, "while") ||
              GetIndex(new_instruction_sequence, "while") <
                  GetIndex(new_instruction_sequence, "cps.3"));

  // With collective-permute overlap limit of 2, (cps.3, cpd.3) can overlap the
  // while as the two collective-permutes in the while body can be scheduled
  // sequentially.
  sched_config.collective_permute_overlap_limit = 2;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  EXPECT_TRUE(GetIndex(new_instruction_sequence, "cps.3") <
                  GetIndex(new_instruction_sequence, "while") &&
              GetIndex(new_instruction_sequence, "while") <
                  GetIndex(new_instruction_sequence, "cpd.3"));
}

TEST_F(LatencyHidingSchedulerTest, WhileNestedOverlapLimit) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

while_cond {
  param = (bf16[8]{0}, bf16[8]{0}, pred[]) parameter(0)
  ROOT gte = pred[] get-tuple-element(param), index=2
}

while_body {
  param = (bf16[8]{0}, bf16[8]{0}, pred[]) parameter(0)
  gte0 = bf16[8]{0} get-tuple-element(param), index=0
  gte1 = pred[] get-tuple-element(param), index=2
  bitcast = bf16[8]{0} bitcast(gte0)
  collective-permute.1 = bf16[8]{0} collective-permute(gte0), source_target_pairs={{0,1},{1,2},{2,3}}
  add0 = bf16[8]{0} add(collective-permute.1, bitcast)
  negate = bf16[8]{0} negate(add0)
  ROOT tuple = (bf16[8]{0}, bf16[8]{0}, pred[]) tuple(collective-permute.1, negate, gte1)
}

while_cond2 {
  param = (bf16[8]{0}, bf16[8]{0}, pred[]) parameter(0)
  ROOT gte = pred[] get-tuple-element(param), index=2
}

while_body2 {
  param = (bf16[8]{0}, bf16[8]{0}, pred[]) parameter(0)
  while.1 = (bf16[8]{0}, bf16[8]{0}, pred[]) while(param), condition=while_cond, body=while_body
  gte0 = bf16[8]{0} get-tuple-element(while.1), index=0
  gte1 = pred[] get-tuple-element(while.1), index=2
  bitcast = bf16[8]{0} bitcast(gte0)
  negate = bf16[8]{0} negate(bitcast)
  collective-permute.2 = bf16[8]{0} collective-permute(negate), source_target_pairs={{1,0},{0,3},{3,2}}
  ROOT tuple = (bf16[8]{0}, bf16[8]{0}, pred[]) tuple(collective-permute.2, negate, gte1)
}

ENTRY entry {
  p0 = bf16[8]{0} parameter(0)
  p1 = bf16[8]{0} parameter(1)
  p2 = pred[] parameter(2)
  tuple = (bf16[8]{0}, bf16[8]{0}, pred[]) tuple(p0, p1, p2)
  while = (bf16[8]{0}, bf16[8]{0}, pred[]) while(tuple), condition=while_cond2, body=while_body2
  collective-permute.3 = bf16[8]{0} collective-permute(p1), source_target_pairs={{0,1},{1,2},{2,3}}
  gte0 = bf16[8]{0} get-tuple-element(while), index=0
  gte1 = bf16[8]{0} get-tuple-element(while), index=1
  add = bf16[8]{0} add(gte0, gte1)
  ROOT add2 = bf16[8]{0} add(add, collective-permute.3)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.collective_permute_overlap_limit = 1;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Since there is at least one collective permute in the while op, overlapping
  // it with the outer collective permute is not possible for the limit of 1.
  EXPECT_GT(GetIndex(new_instruction_sequence, "collective-permute-start.2"),
            GetIndex(new_instruction_sequence, "while"));
}

TEST_F(LatencyHidingSchedulerTest, WhileOverlapUnderLimit) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

while_cond {
  param = (bf16[8]{0}, bf16[8]{0}, pred[]) parameter(0)
  ROOT gte = pred[] get-tuple-element(param), index=2
}

while_body {
  param = (bf16[8]{0}, bf16[8]{0}, pred[]) parameter(0)
  gte0 = bf16[8]{0} get-tuple-element(param), index=0
  gte1 = pred[] get-tuple-element(param), index=2
  bitcast = bf16[8]{0} bitcast(gte0)
  collective-permute.1 = bf16[8]{0} collective-permute(gte0), source_target_pairs={{0,1},{1,2},{2,3}}
  add0 = bf16[8]{0} add(collective-permute.1, bitcast)
  negate = bf16[8]{0} negate(add0)
  collective-permute.2 = bf16[8]{0} collective-permute(collective-permute.1), source_target_pairs={{1,0},{0,3},{3,2}}
  ROOT tuple = (bf16[8]{0}, bf16[8]{0}, pred[]) tuple(collective-permute.2, negate, gte1)
}

ENTRY entry {
  p0 = bf16[8]{0} parameter(0)
  p1 = bf16[8]{0} parameter(1)
  p2 = pred[] parameter(2)
  tuple = (bf16[8]{0}, bf16[8]{0}, pred[]) tuple(p0, p1, p2)
  while = (bf16[8]{0}, bf16[8]{0}, pred[]) while(tuple), condition=while_cond, body=while_body
  collective-permute.3 = bf16[8]{0} collective-permute(p1), source_target_pairs={{0,1},{1,2},{2,3}}
  gte0 = bf16[8]{0} get-tuple-element(while), index=0
  gte1 = bf16[8]{0} get-tuple-element(while), index=1
  add = bf16[8]{0} add(gte0, gte1)
  ROOT add2 = bf16[8]{0} add(add, collective-permute.3)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.collective_permute_overlap_limit = 3;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Do not overlap if the sum of collectives inside the loop + the collective
  // we are trying to overlap would go beyond the overlap limit.
  EXPECT_LT(GetIndex(new_instruction_sequence, "collective-permute-start.2"),
            GetIndex(new_instruction_sequence, "while"));
}

TEST_F(LatencyHidingSchedulerTest, WhileOverlapLimitAllGather) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

while_cond {
  param = (bf16[4]{0}, bf16[8]{0}, pred[]) parameter(0)
  ROOT gte = pred[] get-tuple-element(param), index=2
}

while_body {
  param = (bf16[4]{0}, bf16[8]{0}, pred[]) parameter(0)
  gte0 = bf16[4]{0} get-tuple-element(param), index=0
  gte1 = bf16[8]{0} get-tuple-element(param), index=1
  gte2 = pred[] get-tuple-element(param), index=2
  bitcast = bf16[8]{0} bitcast(gte0)
  all-gather.1 = bf16[8]{0} all-gather(gte0), replica_groups={{0,1},{2,3}}, dimensions={0}, channel_id=1
  add0 = bf16[8]{0} add(all-gather.1, bitcast)
  negate = bf16[8]{0} negate(add0)
  collective-permute.2 = bf16[4]{0} collective-permute(gte0), source_target_pairs={{1,0},{0,3},{3,2}}
  ROOT tuple = (bf16[4]{0}, bf16[8]{0}, pred[]) tuple(collective-permute.2, negate, gte2)
}

ENTRY entry {
  p0 = bf16[4]{0} parameter(0)
  p1 = bf16[8]{0} parameter(1)
  p2 = pred[] parameter(2)
  tuple = (bf16[4]{0}, bf16[8]{0}, pred[]) tuple(p0, p1, p2)
  while = (bf16[4]{0}, bf16[8]{0}, pred[]) while(tuple), condition=while_cond, body=while_body
  all-gather.2 = bf16[8]{0} all-gather(p0), replica_groups={{0,1},{2,3}}, dimensions={0}, channel_id=2
  gte0 = bf16[4]{0} get-tuple-element(while), index=0
  gte1 = bf16[8]{0} get-tuple-element(while), index=1
  ROOT tuple.2 = (bf16[4]{0}, bf16[8]{0}, bf16[8]{0}) tuple(gte0, gte1, all-gather.2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.collective_permute_overlap_limit = 2;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Do not overlap if the sum of collectives inside the loop + the collective
  // we are trying to overlap would go beyond the overlap limit.
  EXPECT_GT(GetIndex(new_instruction_sequence, "all-gather-start.1"),
            GetIndex(new_instruction_sequence, "while"));
}

TEST_F(LatencyHidingSchedulerTest, WhileOverlapUnderLimitAllGather) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

while_cond {
  param = (bf16[4]{0}, bf16[8]{0}, pred[]) parameter(0)
  ROOT gte = pred[] get-tuple-element(param), index=2
}

while_body {
  param = (bf16[4]{0}, bf16[8]{0}, pred[]) parameter(0)
  gte0 = bf16[4]{0} get-tuple-element(param), index=0
  gte1 = bf16[8]{0} get-tuple-element(param), index=1
  gte2 = pred[] get-tuple-element(param), index=2
  bitcast = bf16[8]{0} bitcast(gte0)
  all-gather.1 = bf16[8]{0} all-gather(gte0), replica_groups={{0,1},{2,3}}, dimensions={0}, channel_id=1
  add0 = bf16[8]{0} add(all-gather.1, bitcast)
  negate = bf16[8]{0} negate(add0)
  collective-permute.2 = bf16[4]{0} collective-permute(gte0), source_target_pairs={{1,0},{0,3},{3,2}}
  ROOT tuple = (bf16[4]{0}, bf16[8]{0}, pred[]) tuple(collective-permute.2, negate, gte2)
}

ENTRY entry {
  p0 = bf16[4]{0} parameter(0)
  p1 = bf16[8]{0} parameter(1)
  p2 = pred[] parameter(2)
  tuple = (bf16[4]{0}, bf16[8]{0}, pred[]) tuple(p0, p1, p2)
  while = (bf16[4]{0}, bf16[8]{0}, pred[]) while(tuple), condition=while_cond, body=while_body
  all-gather.2 = bf16[8]{0} all-gather(p0), replica_groups={{0,1},{2,3}}, dimensions={0}, channel_id=2
  gte0 = bf16[4]{0} get-tuple-element(while), index=0
  gte1 = bf16[8]{0} get-tuple-element(while), index=1
  ROOT tuple.2 = (bf16[4]{0}, bf16[8]{0}, bf16[8]{0}) tuple(gte0, gte1, all-gather.2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.collective_permute_overlap_limit = 2;
  sched_config.all_gather_overlap_limit = 2;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Do not overlap if the sum of collectives inside the loop + the collective
  // we are trying to overlap would go beyond the overlap limit.
  EXPECT_LT(GetIndex(new_instruction_sequence, "all-gather-start.1"),
            GetIndex(new_instruction_sequence, "while"));
}

TEST_F(LatencyHidingSchedulerTest, ConditionalOverlapLimit) {
  constexpr absl::string_view hlo_string = R"(
  HloModule test, is_scheduled=true

  region_true {
    p0 = (s8[], s8[64,128]) parameter(0)
    gte = s8[64,128] get-tuple-element(p0), index=1
    ags = (s8[64,128], s8[128,128]) all-gather-start(gte), replica_groups={{0,1}}, dimensions={0}
    ROOT agd = s8[128,128] all-gather-done(ags)
  }

  region_false {
    p0 = (s8[], s8[64,128]) parameter(0)
    gte = s8[64,128] get-tuple-element(p0), index=1
    ags.1 = (s8[64,128], s8[128,128]) all-gather-start(gte), replica_groups={{0,1}}, dimensions={0}
    ROOT agd.1 = s8[128,128] all-gather-done(ags.1)
  }

  ENTRY test {
    param = s8[64,128] parameter(0)
    ags.2 = (s8[64,128], s8[128,128]) all-gather-start(param), replica_groups={{0,1}}, dimensions={0}
    agd.2 = s8[128,128] all-gather-done(ags.2)
    constant = s8[] parameter(1)
    cond_p0 = (s8[], s8[64,128]) tuple(constant, param)
    cond_p1 = (s8[], s8[64,128]) tuple(constant, param)
    or = pred[] parameter(2)
    cond = s8[128,128] conditional(or, cond_p0, cond_p1), true_computation=region_true, false_computation=region_false
    ROOT add = s8[128,128] add(cond, agd.2)
  }
)";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;

  // With all-gather overlap limit of 1, (ags.2, agd.2) cannot overlap cond.
  sched_config.all_gather_overlap_limit = 1;
  EXPECT_TRUE(RunScheduler(hlo_module.get(), sched_config,
                           std::make_unique<TestLatencyEstimator>())
                  .ok());
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  EXPECT_TRUE(GetIndex(new_instruction_sequence, "agd.2") <
                  GetIndex(new_instruction_sequence, "cond") ||
              GetIndex(new_instruction_sequence, "cond") <
                  GetIndex(new_instruction_sequence, "ags.2"));

  // With all-gather overlap limit of 2, (ags.2, agd.2) can overlap cond.
  sched_config.all_gather_overlap_limit = 2;
  EXPECT_TRUE(RunScheduler(hlo_module.get(), sched_config,
                           std::make_unique<TestLatencyEstimator>())
                  .ok());

  new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  EXPECT_TRUE(GetIndex(new_instruction_sequence, "ags.2") <
                  GetIndex(new_instruction_sequence, "cond") &&
              GetIndex(new_instruction_sequence, "cond") <
                  GetIndex(new_instruction_sequence, "agd.2"));
}

TEST_F(LatencyHidingSchedulerTest, AllToAllAsyncBalance) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

async_computation {
  p = f32[2,8,256,256] parameter(0)
  ROOT ata = f32[2,8,256,256] all-to-all(p), dimensions={0}, replica_groups={{0,1}}
}

async_computation.2 {
  p.2 = f32[2,8,256,256] parameter(0)
  ROOT ata.1 = f32[2,8,256,256] all-to-all(p.2), dimensions={0}, replica_groups={{0,1}}
}


ENTRY %module {
  %constant.19 = u32[] constant(0)
  %replica_id = u32[]{:T(128)} replica-id()
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %color_operand.1 = f32[2,8,256,256]{3,2,1,0} broadcast(
    f32[]{:T(128)} %convert), dimensions={}
  %color_operand.2 = f32[2,8,256,256]{3,2,1,0} broadcast(
    f32[]{:T(128)} %convert), dimensions={}
  %ata-start = ((f32[2,8,256,256]), f32[2,8,256,256], u32[], u32[]) async-start(
    f32[2,8,256,256] %color_operand.1), calls=async_computation,
    metadata={op_type="AllToAll" op_name="ata0"}
  %ata-start.2 = ((f32[2,8,256,256]), f32[2,8,256,256], u32[], u32[]) async-start(
    f32[2,8,256,256] %color_operand.2), calls=async_computation.2,
    metadata={op_type="AllToAll" op_name="ata1"}
  %ata-done = f32[2,8,256,256] async-done(%ata-start), calls=async_computation,
    metadata={op_type="AllToAll" op_name="ata0"}
  %ata-done-bc = f32[16,256,256] bitcast(f32[2,8,256,256] %ata-done),
    metadata={op_type="Bitcast" op_name="ata0"}
  %ata-done.2 = f32[2,8,256,256] async-done(%ata-start.2), calls=async_computation.2,
    metadata={op_type="AllToAll" op_name="ata1"}
  %ata-done-bc.2 = f32[16,256,256] bitcast(f32[2,8,256,256] %ata-done.2),
    metadata={op_type="Bitcast" op_name="ata1"}
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[16,256,256]{2,1,0} parameter(2)
  p3 = f32[16,256,256]{2,1,0} parameter(3)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb,
    metadata={op_type="AllToAll" op_name="c0"}
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb,
    metadata={op_type="AllToAll" op_name="c1"}
  a2 = f32[16,256,256]{2,1,0} add(c1, c0)
  ROOT t = (f32[16,256,256], f32[16,256,256], f32[16,256,256]) tuple(a2, %ata-done-bc.2, %ata-done-bc)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  EXPECT_OK(RunScheduler(hlo_module.get()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  // We expect that the scheduling would look like this:
  //   %ar-start = async-start()
  //   %c0 = convolution()
  //   %ar-done = async-done()
  //   %ar-start.2 = all-reduce-start()
  //   %c1 = convolution()
  //   %ar-done.2 = f32[2,8,256,256]{3,2,1,0} async-done()
  // This means that the asyncs are balanced over the two convolutions
  // rather than being unbalanced (one of the two asyncs overlaps with
  // both the convolutons and the other with nothing).
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kConvolution,
                                        new_instruction_sequence, "c0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAsyncDone,
                                        new_instruction_sequence, "ata0"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kConvolution,
                                        new_instruction_sequence, "c0"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAsyncStart,
                                        new_instruction_sequence, "ata0"));
  EXPECT_LT(GetOpcodeIndexUsingMetaData(HloOpcode::kConvolution,
                                        new_instruction_sequence, "c1"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAsyncDone,
                                        new_instruction_sequence, "ata1"));
  EXPECT_GT(GetOpcodeIndexUsingMetaData(HloOpcode::kConvolution,
                                        new_instruction_sequence, "c1"),
            GetOpcodeIndexUsingMetaData(HloOpcode::kAsyncStart,
                                        new_instruction_sequence, "ata1"));
}

TEST_F(LatencyHidingSchedulerTest, ReleaseOneThatStallsLessFirst) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[1024,2048,2048]{2,1,0} parameter(2)
  p3 = f32[2048,2048,2048]{2,1,0} parameter(3)
  cp1s = (f32[1024,2048,2048]{2,1,0}, f32[1024,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}
  cp2s = (f32[2048,2048,2048]{2,1,0}, f32[2048,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p3), source_target_pairs={{1,0},{0,3},{3,2}}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb,
    metadata={op_type="AllToAll" op_name="c0"}
  cp1d = f32[1024,2048,2048]{2,1,0} collective-permute-done(cp1s)
  cp2d = f32[2048,2048,2048]{2,1,0} collective-permute-done(cp2s)
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[1024,2048,2048]{2,1,0}, f32[2048,2048,2048]{2,1,0}) tuple(c0, cp1d, cp2d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.collective_permute_overlap_limit = 2;
  sched_config.all_gather_overlap_limit = 2;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Make sure that between two instructions that are not ready we first emit
  // the one that causes less stall. This allows to potentially expose more
  // opportunities for the other to overlap.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "cp1s"));
}

TEST_F(LatencyHidingSchedulerTest, ReleaseStartWhenLatencyDue) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[512,2048,2048]{2,1,0} parameter(2)
  cp1s = (f32[512,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}
  cp1d = f32[512,2048,2048]{2,1,0} collective-permute-done(cp1s)
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s)
  cp3s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(cp2d), source_target_pairs={{1,0},{0,3},{3,2}}
  cp3d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp3s)
  slice = f32[16,64,256]{2,1,0} slice(f32[512,2048,2048]{2,1,0} cp1d), slice={[0:16], [0:64], [0:256]}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, slice),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[16,256,256]{2,1,0} convolution(p0, slice),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0}, f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}) tuple(c0, c1, cp2d, cp3d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  sched_config.enable_release_start_policy = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Make sure that c0 and c1 are latency-hiding cp2 and cp3 respectively,
  // instead of being scheduled only within the latency of one of cp2 or cp3.
  // Note that the cost of c0 and c1 is larger than the latencies of cp2 and cp3
  // so the best strategy is indeed to distribute them among both cp2 and cp3.
  // When aggressive_scheduling_policies = true, this is achieved thanks to the
  // "kScheduleStart" policy, in absence of which the "kAsyncDepth" prevails
  // in scheduling both c0 and c1 within the latency of cp3.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c0"),
            GetIndex(new_instruction_sequence, "cp2d"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2d"),
            GetIndex(new_instruction_sequence, "cp3s"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp3s"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c1"),
            GetIndex(new_instruction_sequence, "cp3d"));
}

// The resources used inside an async op (here by an async copy fused into the
// fusion wrapped by the async op) are accounted for as recursive resources of
// its start, update and done alike, not only of its start.
TEST_F(LatencyHidingSchedulerTest,
       RecursiveResourcesOfAsyncOpAreTheSameAtStartAndDone) {
  constexpr absl::string_view kHlo = R"(
HloModule module, is_scheduled=true

%fused_copy (p: f32[128]) -> f32[128] {
  %p = f32[128]{0} parameter(0)
  ROOT %copy = f32[128]{0} copy(%p)
}, execution_thread="parallel_thread"

%fused_computation (fp: f32[128]) -> f32[128] {
  %fp = f32[128]{0} parameter(0)
  %fused_copy_start = ((f32[128]{0}), f32[128]{0}, u32[]) async-start(%fp), calls=%fused_copy
  %fused_copy_done = f32[128]{0} async-done(%fused_copy_start)
  ROOT %negate = f32[128]{0} negate(%fused_copy_done)
}, execution_thread="parallel_thread"

%async_computation (ap: f32[128]) -> f32[128] {
  %ap = f32[128]{0} parameter(0)
  ROOT %fusion = f32[128]{0} fusion(%ap), kind=kCustom, calls=%fused_computation
}, execution_thread="parallel_thread"

ENTRY %entry (p0: f32[128]) -> f32[128] {
  %p0 = f32[128]{0} parameter(0)
  %fusion_start = ((f32[128]{0}), f32[128]{0}, u32[]) async-start(%p0), async_execution_thread="parallel_thread", calls=%async_computation
  %fusion_update = ((f32[128]{0}), f32[128]{0}, u32[]) async-update(%fusion_start)
  ROOT %fusion_done = f32[128]{0} async-done(%fusion_update)
}
)";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(kHlo));
  AsyncTracker tracker(GetDefaultSchedConfig());
  const int64_t copy = ResourceTypeToIndex(ResourceType::kCopy);
  for (absl::string_view name :
       {"fusion_start", "fusion_update", "fusion_done"}) {
    const HloInstruction* instr = FindInstruction(hlo_module.get(), name);
    EXPECT_THAT(tracker.GetResourcesFromInstruction(*instr),
                ::testing::IsEmpty())
        << name;
    EXPECT_THAT(tracker.GetNumResourcesPerInstruction(*instr),
                ::testing::ElementsAre(::testing::Pair(copy, 1)))
        << name;
  }
}

TEST_F(LatencyHidingSchedulerTest, AsyncTrackerTestForTargetDefinedResources) {
  // Extend AsyncTracker for a fake target with one target-defined resource
  class AsyncTrackerForMyTarget : public AsyncTracker {
    enum class MyTargetResourceType {
      kTargetResource0 =
          ResourceTypeToIndex(ResourceType::kTargetDefinedResourceTypeBegin),
      kTargetResourceTypeEnd,
    };

   public:
    explicit AsyncTrackerForMyTarget(const SchedulerConfig& config,
                                     int64_t target_resource0_limit = 3)
        : AsyncTracker(config),
          target_resource0_limit_(target_resource0_limit) {}

    absl::string_view GetResourceName(int64_t resource_type) const override {
      CHECK_LT(
          resource_type,
          ResourceTypeToIndex(MyTargetResourceType::kTargetResourceTypeEnd));
      if (resource_type < GetTargetDefinedResourceTypeBegin()) {
        return AsyncTracker::GetResourceName(resource_type);
      }
      switch (resource_type) {
        case static_cast<int64_t>(MyTargetResourceType::kTargetResource0):
          return "kTargetResource0";
        default:
          return "";
      }
    }

    ResourceHazardType GetResourceHazardType(
        int64_t resource_type) const override {
      CHECK_LT(
          resource_type,
          ResourceTypeToIndex(MyTargetResourceType::kTargetResourceTypeEnd));
      if (resource_type < GetTargetDefinedResourceTypeBegin()) {
        return AsyncTracker::GetResourceHazardType(resource_type);
      }
      switch (resource_type) {
        case static_cast<int64_t>(MyTargetResourceType::kTargetResource0):
          return ResourceHazardType::kShareable;
        default:
          return ResourceHazardType::kUnshareable;
      }
    }

    int64_t GetNumTargetDefinedResources() const override {
      return ResourceTypeToIndex(MyTargetResourceType::kTargetResourceTypeEnd) -
             ResourceTypeToIndex(ResourceType::kTargetDefinedResourceTypeBegin);
    }

    int64_t GetNumAvailableResources(int64_t resource_type) const override {
      CHECK_LT(
          resource_type,
          ResourceTypeToIndex(MyTargetResourceType::kTargetResourceTypeEnd));
      if (resource_type < GetTargetDefinedResourceTypeBegin()) {
        return AsyncTracker::GetNumAvailableResources(resource_type);
      }
      switch (resource_type) {
        case (static_cast<int64_t>(MyTargetResourceType::kTargetResource0)):
          return target_resource0_limit_;
        default:
          return 1;
      }
    }

   private:
    const int64_t target_resource0_limit_;
  };
  // Create an AsyncTrackerForMyTarget object with an overlap limit of 5 for
  // target-defined resource "kTargetResource0"
  const int64_t target_resource0_overlap_limit = 5;
  AsyncTrackerForMyTarget async_tracker_for_my_target(
      SchedulerConfig(), target_resource0_overlap_limit);
  // Check the number of target-defined resources
  CHECK_EQ(async_tracker_for_my_target.GetNumTargetDefinedResources(), 1);
  // Get the index of the target-defined resource
  const int64_t target_resource0_index =
      AsyncTracker::GetTargetDefinedResourceTypeBegin();
  // Check the name of the target-defined resource
  CHECK_EQ(async_tracker_for_my_target.GetResourceName(target_resource0_index),
           "kTargetResource0");
  // Check the hazard type of the target-defined resource
  CHECK_EQ(
      static_cast<int64_t>(async_tracker_for_my_target.GetResourceHazardType(
          target_resource0_index)),
      static_cast<int64_t>(ResourceHazardType::kShareable));
  // Check the number of available resources (overlap limit) for the
  // target-defined resource
  CHECK_EQ(async_tracker_for_my_target.GetNumAvailableResources(
               target_resource0_index),
           target_resource0_overlap_limit);
}

TEST_F(LatencyHidingSchedulerTest, AddDeleteOccupierForSharedResource) {
  std::vector<std::pair<HloEdge*, HloGraphNode::TimeCost>> occupiers;
  std::function<bool(std::vector<double>)> check_eq = [&occupiers](
                                                          std::vector<double>
                                                              times) {
    if (times.size() != occupiers.size()) {
      return false;
    }
    int64_t i = 0;
    for (auto it = occupiers.begin(); it != occupiers.end(); ++it) {
      if (std::abs(times[i] - it->second) > 0.0001) {
        VLOG(1)
            << "PFT in occupier list does not match the given value (at index "
            << i << "): " << it->second << " vs " << times[i];
        return false;
      }
      i++;
    }
    return true;
  };

  //============================== Additions Only ==============================
  HloEdge edge1(3, nullptr);
  HloEdge edge2(3, nullptr);
  HloEdge edge3(1, nullptr);

  DefaultSchedulerCore::AddOccupierToResource(0, edge1, occupiers);
  CHECK(check_eq({3}));
  DefaultSchedulerCore::AddOccupierToResource(1, edge2, occupiers);
  CHECK(check_eq({5, 6}));
  DefaultSchedulerCore::AddOccupierToResource(1, edge3, occupiers);
  CHECK(check_eq({4, 6, 7}));

  occupiers.clear();
  edge1.SetOriginalLatency(1);
  edge2.SetOriginalLatency(2);
  edge3.SetOriginalLatency(3);

  DefaultSchedulerCore::AddOccupierToResource(0, edge1, occupiers);
  CHECK(check_eq({1}));
  DefaultSchedulerCore::AddOccupierToResource(0, edge2, occupiers);
  CHECK(check_eq({2, 3}));
  DefaultSchedulerCore::AddOccupierToResource(0, edge3, occupiers);
  CHECK(check_eq({3, 5, 6}));

  occupiers.clear();
  DefaultSchedulerCore::AddOccupierToResource(0, edge1, occupiers);
  CHECK(check_eq({1}));
  DefaultSchedulerCore::AddOccupierToResource(0, edge3, occupiers);
  CHECK(check_eq({2, 4}));
  DefaultSchedulerCore::AddOccupierToResource(0, edge2, occupiers);
  CHECK(check_eq({3, 5, 6}));

  occupiers.clear();
  DefaultSchedulerCore::AddOccupierToResource(0, edge2, occupiers);
  CHECK(check_eq({2}));
  DefaultSchedulerCore::AddOccupierToResource(0, edge1, occupiers);
  CHECK(check_eq({2, 3}));
  DefaultSchedulerCore::AddOccupierToResource(0, edge3, occupiers);
  CHECK(check_eq({3, 5, 6}));

  occupiers.clear();
  DefaultSchedulerCore::AddOccupierToResource(0, edge2, occupiers);
  CHECK(check_eq({2}));
  DefaultSchedulerCore::AddOccupierToResource(0, edge3, occupiers);
  CHECK(check_eq({4, 5}));
  DefaultSchedulerCore::AddOccupierToResource(0, edge1, occupiers);
  CHECK(check_eq({3, 5, 6}));

  occupiers.clear();
  DefaultSchedulerCore::AddOccupierToResource(0, edge3, occupiers);
  CHECK(check_eq({3}));
  DefaultSchedulerCore::AddOccupierToResource(0, edge1, occupiers);
  CHECK(check_eq({2, 4}));
  DefaultSchedulerCore::AddOccupierToResource(0, edge2, occupiers);
  CHECK(check_eq({3, 5, 6}));

  occupiers.clear();
  DefaultSchedulerCore::AddOccupierToResource(0, edge3, occupiers);
  CHECK(check_eq({3}));
  DefaultSchedulerCore::AddOccupierToResource(0, edge2, occupiers);
  CHECK(check_eq({4, 5}));
  DefaultSchedulerCore::AddOccupierToResource(0, edge1, occupiers);
  CHECK(check_eq({3, 5, 6}));

  occupiers.clear();
  DefaultSchedulerCore::AddOccupierToResource(0, edge1, occupiers);
  CHECK(check_eq({1}));
  DefaultSchedulerCore::AddOccupierToResource(1, edge2, occupiers);
  CHECK(check_eq({1, 3}));
  DefaultSchedulerCore::AddOccupierToResource(2, edge3, occupiers);
  CHECK(check_eq({1, 4, 6}));

  HloEdge edge0(0.5, nullptr);
  DefaultSchedulerCore::AddOccupierToResource(2, edge0, occupiers);
  CHECK(check_eq({1, 3.5, 4.5, 6.5}));

  //========================== Additions & Deletions ===========================
  occupiers.clear();
  edge1.SetOriginalLatency(1);
  edge2.SetOriginalLatency(2);
  edge3.SetOriginalLatency(3);

  DefaultSchedulerCore::AddOccupierToResource(0, edge1, occupiers);
  DefaultSchedulerCore::AddOccupierToResource(0, edge2, occupiers);
  DefaultSchedulerCore::AddOccupierToResource(0, edge3, occupiers);
  CHECK(check_eq({3, 5, 6}));
  auto res =
      DefaultSchedulerCore::DeleteOccupierFromResource(0, edge0, occupiers);
  CHECK(!res);

  DefaultSchedulerCore::DeleteOccupierFromResource(0, edge1, occupiers);
  CHECK(check_eq({4, 5}));

  DefaultSchedulerCore::AddOccupierToResource(0, edge1, occupiers);
  CHECK(check_eq({3, 5, 6}));
  DefaultSchedulerCore::DeleteOccupierFromResource(0, edge2, occupiers);
  CHECK(check_eq({2, 4}));

  DefaultSchedulerCore::AddOccupierToResource(0, edge2, occupiers);
  CHECK(check_eq({3, 5, 6}));
  DefaultSchedulerCore::DeleteOccupierFromResource(0, edge3, occupiers);
  CHECK(check_eq({2, 3}));

  DefaultSchedulerCore::AddOccupierToResource(0, edge3, occupiers);
  CHECK(check_eq({3, 5, 6}));

  // Deletions at irregular current times
  DefaultSchedulerCore::DeleteOccupierFromResource(1, edge1, occupiers);
  CHECK(check_eq({4.3333333, 5.3333333}));

  occupiers.clear();
  DefaultSchedulerCore::AddOccupierToResource(0, edge1, occupiers);
  DefaultSchedulerCore::AddOccupierToResource(0, edge2, occupiers);
  DefaultSchedulerCore::AddOccupierToResource(0, edge3, occupiers);
  DefaultSchedulerCore::DeleteOccupierFromResource(4, edge1, occupiers);
  CHECK(check_eq({5, 6}));

  occupiers.clear();
  DefaultSchedulerCore::AddOccupierToResource(0, edge1, occupiers);
  DefaultSchedulerCore::AddOccupierToResource(0, edge2, occupiers);
  DefaultSchedulerCore::AddOccupierToResource(0, edge3, occupiers);
  DefaultSchedulerCore::DeleteOccupierFromResource(4, edge2, occupiers);
  CHECK(check_eq({3, 5.5}));

  occupiers.clear();
  DefaultSchedulerCore::AddOccupierToResource(0, edge1, occupiers);
  DefaultSchedulerCore::AddOccupierToResource(0, edge2, occupiers);
  DefaultSchedulerCore::AddOccupierToResource(0, edge3, occupiers);
  DefaultSchedulerCore::DeleteOccupierFromResource(4, edge3, occupiers);
  CHECK(check_eq({3, 4.5}));

  // Large latencies where 0.0001 is smaller than 0.5 ULP of OriginalLatency().
  occupiers.clear();
  HloEdge large_edge1(1e13, nullptr);
  HloEdge large_edge2(2e13, nullptr);
  HloEdge large_edge3(3e13, nullptr);
  EXPECT_TRUE(
      DefaultSchedulerCore::AddOccupierToResource(0, large_edge1, occupiers));
  EXPECT_TRUE(
      DefaultSchedulerCore::AddOccupierToResource(0, large_edge2, occupiers));
  EXPECT_TRUE(
      DefaultSchedulerCore::AddOccupierToResource(0, large_edge3, occupiers));
}

TEST_F(LatencyHidingSchedulerTest, DepthPressureReduction) {
  absl::string_view hlo_string = R"(
    HloModule serial_collective_permute_test, is_scheduled=true
    ENTRY after_optimizations_test {
    %parameter.1 = bf16[8]{0} parameter(0)
    %parameter.2 = bf16[8]{0} parameter(1)
    %parameter.3 = bf16[8]{0} parameter(2)
    %parameter.4 = bf16[8]{0} parameter(3)
    %collective-permute.2 = bf16[8]{0} collective-permute(parameter.1), source_target_pairs={{0,1},{1,2},{2,3}}
    %a = bf16[8]{0} add(collective-permute.2, parameter.2)
    %b = bf16[8]{0} add(a, parameter.3)
    %c = bf16[8]{0} add(b, parameter.4)
    %d = bf16[8]{0} add(c, parameter.4)
    %c1 = bf16[8]{0} copy(d)
    %e = bf16[8]{0} add(d, parameter.3)
    %c0 = bf16[8]{0} copy(e)
    %f = bf16[8]{0} add(e, parameter.2)
    %h = bf16[8]{0} add(c0, b)
    %g = bf16[8]{0} add(c1, c)
    %i = bf16[8]{0} add(f, a)
    ROOT %t = (bf16[8]{0}, bf16[8]{0}, bf16[8]{0}, bf16[8]{0}) tuple(f, g, h, i)
  }
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  auto sched_config = GetDefaultSchedConfig();
  sched_config.memory_limit = 0;
  sched_config.depth_based_memory_pressure_reduction = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  const HloInstruction* f = FindInstruction(hlo_module.get(), "f");
  const HloInstruction* h = FindInstruction(hlo_module.get(), "h");
  const HloInstruction* g = FindInstruction(hlo_module.get(), "g");
  EXPECT_LT(PositionInVector(new_instruction_sequence, g),
            PositionInVector(new_instruction_sequence, h));
  EXPECT_LT(PositionInVector(new_instruction_sequence, h),
            PositionInVector(new_instruction_sequence, f));
}

TEST_F(LatencyHidingSchedulerTest, RerunWithSmallerMemoryLimit) {
  absl::string_view hlo_string = R"(
    HloModule rerun_scheduler_test, is_scheduled=true
    ENTRY main {
     p0 = bf16[8]{0} parameter(0)
     c = bf16[] constant(0)
     b = bf16[43]{0} broadcast(c), dimensions={}
     s = bf16[1]{0} slice(b), slice={[0:1]}
     cp = bf16[8]{0} collective-permute(p0), source_target_pairs={{0,1},{1,2},{2,3}}
    ROOT tuple = (bf16[8]{0}, bf16[1]{0}) tuple(cp, s)
  }
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  auto sched_config = GetDefaultSchedConfig();
  sched_config.memory_limit = 110;
  sched_config.rerun = 1;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  // LatencyHidingScheduler runs an additional "rerun" iteration because the
  // peak memory usage after the first run was 136 bytes (> 110 bytes), so it
  // sets the new limit to 99 and obtains a peak memory usage of 88 bytes at
  // the end of the rerun. In the first run, collective-permute overlaps the
  // slice op, whereas in the rerun, it does not overlap anything.
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  const HloInstruction* s = FindInstruction(hlo_module.get(), "s");
  const HloInstruction* cps =
      FindInstruction(hlo_module.get(), "collective-permute-start");
  EXPECT_LT(PositionInVector(new_instruction_sequence, s),
            PositionInVector(new_instruction_sequence, cps));
}

// Records the entry computation's input schedule on each scheduling pass.
class InputScheduleRecordingAsyncTracker : public AsyncTracker {
 public:
  InputScheduleRecordingAsyncTracker(
      const SchedulerConfig& config,
      std::vector<std::vector<std::string>>* input_schedules)
      : AsyncTracker(config), input_schedules_(input_schedules) {}
  using AsyncTracker::UpdateTargetDefinedStates;

  void UpdateTargetDefinedStates(
      const HloInstruction& hlo, const HloScheduleGraph* schedule_graph,
      const LatencyEstimator* latency_estimator,
      LatencyEstimator::TimeCost current_time,
      SchedulerCore::SchedulingState* sched_state) override {
    if (!hlo.parent()->IsEntryComputation() ||
        hlo.parent()->root_instruction() != &hlo) {
      return;
    }
    std::vector<std::string>& input_schedule = input_schedules_->emplace_back();
    for (const HloInstruction* instruction :
         schedule_graph->GetOriginalInstrList()) {
      input_schedule.push_back(std::string(instruction->name()));
    }
  }

 private:
  std::vector<std::vector<std::string>>* input_schedules_;
};

TEST_F(LatencyHidingSchedulerTest, RerunShortCircuitsWhenChainedScheduleFits) {
  // `ENTRY` overlaps `entry_cp` across `while_loop` on Trial 0. The chained
  // retry preserves caller live-buffer pressure in `while_body`, fits
  // `memory_limit`, and short-circuits without running the
  // `base_input_sequences` fallback (only 2 passes run: Trial 0 + chained
  // retry).
  constexpr absl::string_view kCrossCompHlo = R"hlo(
    HloModule rerun_cross_comp_test, is_scheduled=true
    while_cond {
      p = u8[100]{0} parameter(0)
      ROOT cond = pred[] constant(false)
    }
    while_body {
      p = u8[100]{0} parameter(0)
      c = u8[] constant(0)
      body_buf = u8[100]{0} broadcast(c), dimensions={}
      body_work = u8[1]{0} slice(body_buf), slice={[0:1]}
      body_cp = u8[100]{0} collective-permute(p), source_target_pairs={{0,1}}
      body_cp_slice = u8[1]{0} slice(body_cp), slice={[0:1]}
      sum_1 = u8[1]{0} add(body_cp_slice, body_work)
      sum_scalar = u8[] reshape(sum_1)
      ROOT sum = u8[100]{0} broadcast(sum_scalar), dimensions={}
    }
    ENTRY main {
      p0 = u8[100]{0} parameter(0)
      p1 = u8[20]{0} parameter(1)
      entry_cp = u8[20]{0} collective-permute(p1), source_target_pairs={{0,1}}
      entry_cp_slice = u8[1]{0} slice(entry_cp), slice={[0:1]}
      while_loop = u8[100]{0} while(p0), condition=while_cond, body=while_body
      while_slice = u8[1]{0} slice(while_loop), slice={[0:1]}
      ROOT out = u8[1]{0} add(while_slice, entry_cp_slice)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseHloText(kCrossCompHlo));
  SchedulerConfig cfg = GetDefaultSchedConfig();
  cfg.memory_limit = 448;
  cfg.rerun = 1;
  std::vector<std::vector<std::string>> input_schedules;
  ASSERT_OK(RunScheduler(module.get(), cfg,
                         std::make_unique<ApproximateLatencyEstimator>(),
                         std::make_unique<InputScheduleRecordingAsyncTracker>(
                             cfg, &input_schedules)));
  ASSERT_EQ(input_schedules.size(), 2);
  const HloComputation* while_body =
      FindInstruction(module.get(), "while_loop")->while_body();
  const std::vector<HloInstruction*>& body_sequence =
      module->schedule().sequence(while_body).instructions();
  EXPECT_LT(PositionInVector(body_sequence,
                             FindInstruction(module.get(), "body_work")),
            PositionInVector(
                body_sequence,
                FindInstruction(module.get(), "collective-permute-start")));
}

TEST_F(LatencyHidingSchedulerTest,
       RerunFallsBackToInputScheduleWhenChainedScheduleDoesNotFit) {
  // When the chained retry still exceeds `memory_limit`, LHS falls back to
  // restarting from the pre-LHS input schedule
  // (`input_schedules[2] == input_schedules[0]`).
  constexpr absl::string_view kFallbackHlo = R"hlo(
    HloModule rerun_fallback_test, is_scheduled=true
    ENTRY main {
      p0 = bf16[8]{0} parameter(0)
      c = bf16[] constant(0)
      big = bf16[65]{0} broadcast(c), dimensions={}
      s_big = bf16[1]{0} slice(big), slice={[0:1]}
      small = bf16[20]{0} broadcast(c), dimensions={}, control-predecessors={s_big}
      s_small = bf16[1]{0} slice(small), slice={[0:1]}
      cp = bf16[8]{0} collective-permute(p0), source_target_pairs={{0,1},{1,2},{2,3}}, control-predecessors={s_big}
      ROOT tuple = (bf16[1]{0}, bf16[8]{0}, bf16[1]{0}) tuple(s_big, cp, s_small)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseHloText(kFallbackHlo));
  SchedulerConfig cfg = GetDefaultSchedConfig();
  cfg.memory_limit = 125;
  cfg.rerun = 1;
  std::vector<std::vector<std::string>> input_schedules;
  ASSERT_OK(RunScheduler(module.get(), cfg,
                         std::make_unique<ApproximateLatencyEstimator>(),
                         std::make_unique<InputScheduleRecordingAsyncTracker>(
                             cfg, &input_schedules)));
  ASSERT_EQ(input_schedules.size(), 3);
  EXPECT_NE(input_schedules[1], input_schedules[0]);
  EXPECT_EQ(input_schedules[2], input_schedules[0]);
}

TEST_F(LatencyHidingSchedulerTest,
       RerunKeepsLowestMemoryScheduleWhenNoRetryFits) {
  // When tighter `0.9x` retries increase peak memory, LHS retains Trial 0's
  // lower-peak schedule (`b_end` before `a_end`).
  constexpr absl::string_view kKeepBestHlo = R"hlo(
    HloModule rerun_keep_best_test, is_scheduled=true
    add_op {
      lhs = u8[] parameter(0)
      rhs = u8[] parameter(1)
      ROOT sum = u8[] add(lhs, rhs)
    }
    ENTRY main {
      p0 = u8[] parameter(0)
      b_big = u8[125]{0} broadcast(p0), dimensions={}
      b_mid = u8[20]{0} slice(b_big), slice={[0:20]}
      b_end = u8[1]{0} slice(b_mid), slice={[0:1]}
      huge = u8[100]{0} broadcast(p0), dimensions={}
      s_huge = u8[36]{0} slice(huge), slice={[0:36]}
      ar = u8[36]{0} all-reduce(s_huge), replica_groups={{0,1}}, to_apply=add_op
      a_end = u8[1]{0} slice(ar), slice={[0:1]}
      ab_end = u8[1]{0} add(a_end, b_end)
      s_huge_end = u8[1]{0} slice(huge), slice={[0:1]}, control-predecessors={ab_end}
      ROOT root = u8[1]{0} add(ab_end, s_huge_end)
    }
  )hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseHloText(kKeepBestHlo));
  SchedulerConfig cfg = GetDefaultSchedConfig();
  cfg.memory_limit = 140;
  cfg.rerun = 1;
  ASSERT_OK(RunScheduler(module.get(), cfg));
  const std::vector<HloInstruction*>& entry_sequence =
      module->schedule().sequence(module->entry_computation()).instructions();
  EXPECT_LT(
      PositionInVector(entry_sequence, FindInstruction(module.get(), "b_end")),
      PositionInVector(entry_sequence, FindInstruction(module.get(), "a_end")));
}

// `s_deep` ends a deep chain and needs the large `d_big`, while the shallow
// `b_hi` releases `b_big`. Scheduling bottom-up over the memory limit,
// depth-based memory pressure reduction picks `s_deep` first and keeps `b_hi`
// live across `d_big`; picking `b_hi` first has the lower peak.
constexpr absl::string_view kDeepAndShallowBranchesHlo = R"hlo(
  HloModule deep_and_shallow_branches, is_scheduled=true
  ENTRY main {
    p0 = u8[] parameter(0)
    p1 = u8[1]{0} parameter(1)
    cp = u8[1]{0} collective-permute(p1), source_target_pairs={{0,1}}
    d1 = u8[1]{0} negate(cp)
    d2 = u8[1]{0} negate(d1)
    d_scalar = u8[] reshape(d2)
    d_big = u8[200]{0} broadcast(d_scalar), dimensions={}
    s_deep = u8[1]{0} slice(d_big), slice={[0:1]}
    b_big = u8[110]{0} broadcast(p0), dimensions={}
    b_hi = u8[100]{0} slice(b_big), slice={[0:100]}
    ROOT out = (u8[100]{0}, u8[1]{0}) tuple(b_hi, s_deep)
  }
)hlo";

TEST_F(LatencyHidingSchedulerTest, RerunFallsBackWithoutDepthReduction) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_enable_enzyme_comms_opt(true);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kDeepAndShallowBranchesHlo, config));
  SchedulerConfig cfg = GetDefaultSchedConfig();
  cfg.memory_limit = 100;
  cfg.rerun = 1;
  cfg.depth_based_memory_pressure_reduction = true;
  ASSERT_OK_AND_ASSIGN((auto [scheduler, scheduler_core]),
                       SetupScheduler(module.get(), cfg));
  ASSERT_OK(scheduler->Run(module.get()));
  // The retry picks `b_hi` first bottom-up, so `s_deep` runs before `b_big`.
  const std::vector<HloInstruction*>& entry_sequence =
      module->schedule().sequence(module->entry_computation()).instructions();
  EXPECT_LT(
      PositionInVector(entry_sequence, FindInstruction(module.get(), "s_deep")),
      PositionInVector(entry_sequence, FindInstruction(module.get(), "b_big")));
  EXPECT_TRUE(scheduler_core->GetDepthBasedMemoryPressureReduction());
}

TEST_F(LatencyHidingSchedulerTest,
       RerunSkipsNoDepthFallbackWithoutEnzymeCommsOpt) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_enable_enzyme_comms_opt(false);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kDeepAndShallowBranchesHlo, config));
  SchedulerConfig cfg = GetDefaultSchedConfig();
  cfg.memory_limit = 100;
  cfg.rerun = 1;
  cfg.depth_based_memory_pressure_reduction = true;
  std::vector<std::vector<std::string>> input_schedules;
  ASSERT_OK(RunScheduler(module.get(), cfg,
                         std::make_unique<ApproximateLatencyEstimator>(),
                         std::make_unique<InputScheduleRecordingAsyncTracker>(
                             cfg, &input_schedules)));
  EXPECT_EQ(input_schedules.size(), 3);
  const std::vector<HloInstruction*>& entry_sequence =
      module->schedule().sequence(module->entry_computation()).instructions();
  EXPECT_LT(
      PositionInVector(entry_sequence, FindInstruction(module.get(), "b_big")),
      PositionInVector(entry_sequence,
                       FindInstruction(module.get(), "s_deep")));
}

TEST_F(LatencyHidingSchedulerTest, RerunSkipsNoDepthFallbackWhenRerunFits) {
  // Trial 0 peaks at 136 bytes (> 110), and the chained 0.9x rerun peaks at 88
  // bytes (<= 110), so only 2 passes run and the no-depth fallback is skipped.
  constexpr absl::string_view kFitsOnRerunHlo = R"hlo(
    HloModule rerun_fits_on_retry, is_scheduled=true
    ENTRY main {
      p0 = bf16[8]{0} parameter(0)
      c = bf16[] constant(0)
      b = bf16[43]{0} broadcast(c), dimensions={}
      s = bf16[1]{0} slice(b), slice={[0:1]}
      cp = bf16[8]{0} collective-permute(p0), source_target_pairs={{0,1},{1,2},{2,3}}
      ROOT tuple = (bf16[8]{0}, bf16[1]{0}) tuple(cp, s)
    }
  )hlo";
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_enable_enzyme_comms_opt(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kFitsOnRerunHlo, config));
  SchedulerConfig cfg = GetDefaultSchedConfig();
  cfg.memory_limit = 110;
  cfg.rerun = 1;
  cfg.depth_based_memory_pressure_reduction = true;
  std::vector<std::vector<std::string>> input_schedules;
  ASSERT_OK(RunScheduler(module.get(), cfg,
                         std::make_unique<ApproximateLatencyEstimator>(),
                         std::make_unique<InputScheduleRecordingAsyncTracker>(
                             cfg, &input_schedules)));
  EXPECT_EQ(input_schedules.size(), 2);
}

TEST_F(LatencyHidingSchedulerTest, RerunStopsNoDepthFallbackAtZeroMemoryLimit) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_enable_enzyme_comms_opt(true);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kDeepAndShallowBranchesHlo, config));
  SchedulerConfig cfg = GetDefaultSchedConfig();
  cfg.memory_limit = 0;
  cfg.rerun = 1;
  cfg.depth_based_memory_pressure_reduction = true;
  std::vector<std::vector<std::string>> input_schedules;
  ASSERT_OK(RunScheduler(module.get(), cfg,
                         std::make_unique<ApproximateLatencyEstimator>(),
                         std::make_unique<InputScheduleRecordingAsyncTracker>(
                             cfg, &input_schedules)));
  // Initial pass, chained and input depth-enabled reruns, plus one zero-limit
  // fallback pass (stops instead of repeating `limit == 0`).
  EXPECT_EQ(input_schedules.size(), 4);
}

TEST_F(LatencyHidingSchedulerTest, MultipleAsyncDoneOperationsDoNotCreateLoop) {
  absl::string_view hlo_string = R"(
HloModule multiple_async_done_scheduler_test, is_scheduled=true

called_computation {
  ROOT %param = s32[<=4096]{0:T(8)M(1024)} parameter(0)
}

ENTRY main {
  %while_body_forward_pass_input_tuple = (s32[<=4096]{0:T(8)M(1024)}, s32[<=4096]{0:T(8)M(1024)}, s32[<=4096]{0:T(8)M(1024)}) parameter(0), backend_config={"flag_configs":[],"scoped_memory_configs":[],"compute_type":"COMPUTE_TYPE_SCALAR"}

  %get-tuple-element.0 = s32[<=4096]{0:T(8)M(1024)} get-tuple-element(
      (s32[<=4096]{0:T(8)M(1024)}, s32[<=4096]{0:T(8)M(1024)}, s32[<=4096]{0:T(8)M(1024)}) %while_body_forward_pass_input_tuple),
      index=0, backend_config={"flag_configs":[],"scoped_memory_configs":[],"compute_type":"COMPUTE_TYPE_SCALAR"}

  %get-tuple-element.1 = s32[<=4096]{0:T(8)M(1024)} get-tuple-element(
      (s32[<=4096]{0:T(8)M(1024)}, s32[<=4096]{0:T(8)M(1024)}, s32[<=4096]{0:T(8)M(1024)}) %while_body_forward_pass_input_tuple),
      index=1, backend_config={"flag_configs":[],"scoped_memory_configs":[],"compute_type":"COMPUTE_TYPE_SCALAR"}

  %call-start.1 = ((s32[<=4096]{0:T(8)M(1024)}), s32[<=4096]{0:T(8)M(1024)}, u32[]{:T(8)S(8)})
    call-start(s32[<=4096]{0:T(8)M(1024)} %get-tuple-element.1),
      async_execution_thread="sparsecore", to_apply=%called_computation

  %call-done.1 = s32[<=4096]{0:T(8)M(1024)}
    call-done(((s32[<=4096]{0:T(8)M(1024)}), s32[<=4096]{0:T(8)M(1024)}, u32[]{:T(8)S(8)}) %call-start.1)

  %call-start.2 = ((s32[<=4096]{0:T(8)M(1024)}), s32[<=4096]{0:T(8)M(1024)}, u32[]{:T(8)S(8)})
    call-start(s32[<=4096]{0:T(8)M(1024)} %call-done.1),
      async_execution_thread="sparsecore", to_apply=%called_computation

  %call-done.2 = s32[<=4096]{0:T(8)M(1024)}
    call-done(((s32[<=4096]{0:T(8)M(1024)}), s32[<=4096]{0:T(8)M(1024)}, u32[]{:T(8)S(8)}) %call-start.2)

  %call-start.3 = ((s32[<=4096]{0:T(8)M(1024)}), s32[<=4096]{0:T(8)M(1024)}, u32[]{:T(8)S(8)})
    call-start(s32[<=4096]{0:T(8)M(1024)} %get-tuple-element.0),
      async_execution_thread="sparsecore", to_apply=%called_computation

  %call-done.3 = s32[<=4096]{0:T(8)M(1024)}
    call-done(((s32[<=4096]{0:T(8)M(1024)}), s32[<=4096]{0:T(8)M(1024)}, u32[]{:T(8)S(8)}) %call-start.3)

  ROOT %tuple.6 = (s32[<=4096]{0:T(8)M(1024)}, s32[<=4096]{0:T(8)M(1024)})
    tuple(s32[<=4096]{0:T(8)M(1024)} %call-done.2, s32[<=4096]{0:T(8)M(1024)} %call-done.3),
      backend_config={"flag_configs":[],"scoped_memory_configs":[],"compute_type":"COMPUTE_TYPE_SCALAR"}
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  auto sched_config = GetDefaultSchedConfig();
  // The double indirection of the buffer aliasing in the module above should
  // not create a failure of scheduling by the async done checks.
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
}

TEST_F(LatencyHidingSchedulerTest, CopyScheduling) {
  absl::string_view hlo_string = R"(
HloModule EinsumTest, is_scheduled=true
ENTRY AddR2 {
  y_host = bf16[12800,12800]{1,0:T(8,128)(2,1)} parameter(1)
  z = bf16[12800,12800]{1,0:T(8,128)(2,1)} parameter(2)
  x = bf16[12800,12800]{1,0:T(8,128)(2,1)} parameter(0)
  convolution = bf16[12800,12800]{1,0:T(8,128)(2,1)} convolution(x, z), dim_labels=bf_io->bf
  copy-start = (bf16[12800,12800]{1,0:T(8,128)(2,1)}, bf16[12800,12800]{1,0:T(8,128)(2,1)}, u32[]{:S(2)}) copy-start(y_host)
  copy-done = bf16[12800,12800]{1,0:T(8,128)(2,1)} copy-done(copy-start)
  ROOT convolution.1 = bf16[12800,12800]{1,0:T(8,128)(2,1)} convolution(convolution, copy-done), dim_labels=bf_io->bf
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  auto sched_config = GetDefaultSchedConfig();
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  const HloInstruction* conv = FindInstruction(hlo_module.get(), "convolution");
  const HloInstruction* cps = FindInstruction(hlo_module.get(), "copy-start");
  const HloInstruction* cpd = FindInstruction(hlo_module.get(), "copy-done");
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  EXPECT_LT(PositionInVector(new_instruction_sequence, cps),
            PositionInVector(new_instruction_sequence, conv));
  EXPECT_LT(PositionInVector(new_instruction_sequence, conv),
            PositionInVector(new_instruction_sequence, cpd));
  XLA_VLOG_LINES(1, hlo_module->ToString());
}

TEST_F(LatencyHidingSchedulerTest, MaxCopyScheduling) {
  absl::string_view hlo_string = R"(
HloModule EinsumTest, is_scheduled=true
ENTRY AddR2 {
  y_host = bf16[12800,12800]{1,0:T(8,128)(2,1)} parameter(1)
  q_host = bf16[12800,12800]{1,0:T(8,128)(2,1)} parameter(3)
  z = bf16[12800,12800]{1,0:T(8,128)(2,1)} parameter(2)
  x = bf16[12800,12800]{1,0:T(8,128)(2,1)} parameter(0)
  convolution = bf16[12800,12800]{1,0:T(8,128)(2,1)} convolution(x, z), dim_labels=bf_io->bf
  copy-start = (bf16[12800,12800]{1,0:T(8,128)(2,1)}, bf16[12800,12800]{1,0:T(8,128)(2,1)}, u32[]{:S(2)}) copy-start(y_host)
  copy-done = bf16[12800,12800]{1,0:T(8,128)(2,1)} copy-done(copy-start)
  copy-start2 = (bf16[12800,12800]{1,0:T(8,128)(2,1)}, bf16[12800,12800]{1,0:T(8,128)(2,1)}, u32[]{:S(2)}) copy-start(q_host)
  copy-done2 = bf16[12800,12800]{1,0:T(8,128)(2,1)} copy-done(copy-start2)
  ROOT t = (bf16[12800,12800]{1,0:T(8,128)(2,1)}, bf16[12800,12800]{1,0:T(8,128)(2,1)})  tuple(copy-done2, copy-done)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  auto sched_config = GetDefaultSchedConfig();
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  const HloInstruction* conv = FindInstruction(hlo_module.get(), "convolution");
  const HloInstruction* cps = FindInstruction(hlo_module.get(), "copy-start");
  const HloInstruction* cps2 = FindInstruction(hlo_module.get(), "copy-start2");
  const HloInstruction* cpd2 = FindInstruction(hlo_module.get(), "copy-done2");
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  EXPECT_LT(PositionInVector(new_instruction_sequence, cps2),
            PositionInVector(new_instruction_sequence, conv));
  EXPECT_LT(PositionInVector(new_instruction_sequence, conv),
            PositionInVector(new_instruction_sequence, cpd2));
  EXPECT_LT(PositionInVector(new_instruction_sequence, cps),
            PositionInVector(new_instruction_sequence, cpd2));
  XLA_VLOG_LINES(1, hlo_module->ToString());
}

// Two dependent layers each offload their result to host. Both copy-dones only
// feed the ROOT tuple, so every other heuristic ties and, without a dedicated
// tie-breaker, the original order would decide. The input deliberately lists
// layer1's copy-done before layer0's. Since layer0 (copied by copy-start.0)
// feeds copy-start.1, the scheduler should complete layer0's offload first, so
// that its buffer is released as early as possible and the offloads finish in
// dependency order.
TEST_F(LatencyHidingSchedulerTest,
       DependentLayerOffloadDonesOrderedByDependency) {
  absl::string_view hlo_string = R"(
HloModule DependentLayerOffload, is_scheduled=true
ENTRY main {
  x = f32[16,16]{1,0} parameter(0)
  w0 = f32[16,16]{1,0} parameter(1)
  w1 = f32[16,16]{1,0} parameter(2)
  layer0 = f32[16,16]{1,0} convolution(x, w0), dim_labels=bf_io->bf
  copy-start.0 = (f32[16,16]{1,0:S(5)}, f32[16,16]{1,0}, u32[]) copy-start(layer0)
  layer1 = f32[16,16]{1,0} convolution(layer0, w1), dim_labels=bf_io->bf
  copy-start.1 = (f32[16,16]{1,0:S(5)}, f32[16,16]{1,0}, u32[]) copy-start(layer1)
  copy-done.1 = f32[16,16]{1,0:S(5)} copy-done(copy-start.1)
  copy-done.0 = f32[16,16]{1,0:S(5)} copy-done(copy-start.0)
  ROOT t = (f32[16,16]{1,0:S(5)}, f32[16,16]{1,0:S(5)}) tuple(copy-done.0, copy-done.1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_OK(RunScheduler(hlo_module.get(), GetDefaultSchedConfig()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  XLA_VLOG_LINES(1, hlo_module->ToString());

  // Each offload overlaps with compute.
  EXPECT_LT(GetIndex(new_instruction_sequence, "copy-start.0"),
            GetIndex(new_instruction_sequence, "layer1"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "layer1"),
            GetIndex(new_instruction_sequence, "copy-done.0"));
  // The offload of the earlier-produced data (layer0) completes first.
  EXPECT_LT(GetIndex(new_instruction_sequence, "copy-done.0"),
            GetIndex(new_instruction_sequence, "copy-done.1"));
}

// Two independent layers each offload their result to host. There is no data
// dependency between the offloads, so the dependency tie-breaker must not
// apply and the copy-dones keep their original relative order, even though
// layer1 is deeper in the graph than layer0.
TEST_F(LatencyHidingSchedulerTest,
       IndependentLayerOffloadDonesKeepOriginalOrder) {
  absl::string_view hlo_string = R"(
HloModule IndependentLayerOffload, is_scheduled=true
ENTRY main {
  x = f32[16,16]{1,0} parameter(0)
  w0 = f32[16,16]{1,0} parameter(1)
  w1 = f32[16,16]{1,0} parameter(2)
  layer0 = f32[16,16]{1,0} convolution(x, w0), dim_labels=bf_io->bf
  copy-start.0 = (f32[16,16]{1,0:S(5)}, f32[16,16]{1,0}, u32[]) copy-start(layer0)
  pre1 = f32[16,16]{1,0} convolution(x, w1), dim_labels=bf_io->bf
  layer1 = f32[16,16]{1,0} convolution(pre1, w1), dim_labels=bf_io->bf
  copy-start.1 = (f32[16,16]{1,0:S(5)}, f32[16,16]{1,0}, u32[]) copy-start(layer1)
  copy-done.1 = f32[16,16]{1,0:S(5)} copy-done(copy-start.1)
  copy-done.0 = f32[16,16]{1,0:S(5)} copy-done(copy-start.0)
  ROOT t = (f32[16,16]{1,0:S(5)}, f32[16,16]{1,0:S(5)}) tuple(copy-done.0, copy-done.1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_OK(RunScheduler(hlo_module.get(), GetDefaultSchedConfig()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  XLA_VLOG_LINES(1, hlo_module->ToString());

  EXPECT_LT(GetIndex(new_instruction_sequence, "copy-done.1"),
            GetIndex(new_instruction_sequence, "copy-done.0"));
}

// One offload copies a parameter and the other copies a layer computed from the
// same parameter. A parameter is available from the start, so it does not
// order the transfers: the copy-dones keep their original relative order.
TEST_F(LatencyHidingSchedulerTest, ParameterOffloadDoesNotOrderDones) {
  absl::string_view hlo_string = R"(
HloModule ParameterOffload, is_scheduled=true
ENTRY main {
  x = f32[16,16]{1,0} parameter(0)
  w = f32[16,16]{1,0} parameter(1)
  copy-start.0 = (f32[16,16]{1,0:S(5)}, f32[16,16]{1,0}, u32[]) copy-start(x)
  layer1 = f32[16,16]{1,0} convolution(x, w), dim_labels=bf_io->bf
  copy-start.1 = (f32[16,16]{1,0:S(5)}, f32[16,16]{1,0}, u32[]) copy-start(layer1)
  copy-done.1 = f32[16,16]{1,0:S(5)} copy-done(copy-start.1)
  copy-done.0 = f32[16,16]{1,0:S(5)} copy-done(copy-start.0)
  ROOT t = (f32[16,16]{1,0:S(5)}, f32[16,16]{1,0:S(5)}) tuple(copy-done.0, copy-done.1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_OK(RunScheduler(hlo_module.get(), GetDefaultSchedConfig()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  XLA_VLOG_LINES(1, hlo_module->ToString());

  EXPECT_LT(GetIndex(new_instruction_sequence, "copy-done.1"),
            GetIndex(new_instruction_sequence, "copy-done.0"));
}

// Same as DependentLayerOffloadDonesOrderedByDependency, but each offload runs
// on SparseCore as an async-start/async-update/async-done chain, so each
// done's operand is an async-update rather than the async-start. The
// tie-breaker must look through the async-update to the start's data.
TEST_F(LatencyHidingSchedulerTest,
       DependentLayerAsyncUpdateDonesOrderedByDependency) {
  absl::string_view hlo_string = R"(
HloModule DependentLayerAsyncUpdate, is_scheduled=true

called_computation {
  ROOT p = f32[16,16]{1,0} parameter(0)
}

ENTRY main {
  x = f32[16,16]{1,0} parameter(0)
  w0 = f32[16,16]{1,0} parameter(1)
  w1 = f32[16,16]{1,0} parameter(2)
  layer0 = f32[16,16]{1,0} convolution(x, w0), dim_labels=bf_io->bf
  call-start.0 = ((f32[16,16]{1,0}), f32[16,16]{1,0}, u32[]) call-start(layer0), async_execution_thread="sparsecore", to_apply=called_computation
  call-update.0 = ((f32[16,16]{1,0}), f32[16,16]{1,0}, u32[]) call-update(call-start.0)
  layer1 = f32[16,16]{1,0} convolution(layer0, w1), dim_labels=bf_io->bf
  call-start.1 = ((f32[16,16]{1,0}), f32[16,16]{1,0}, u32[]) call-start(layer1), async_execution_thread="sparsecore", to_apply=called_computation
  call-update.1 = ((f32[16,16]{1,0}), f32[16,16]{1,0}, u32[]) call-update(call-start.1)
  call-done.1 = f32[16,16]{1,0} call-done(call-update.1)
  call-done.0 = f32[16,16]{1,0} call-done(call-update.0)
  ROOT t = (f32[16,16]{1,0}, f32[16,16]{1,0}) tuple(call-done.0, call-done.1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  HloComputation* entry_computation = hlo_module->entry_computation();
  EXPECT_OK(RunScheduler(hlo_module.get(), GetDefaultSchedConfig()));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();
  XLA_VLOG_LINES(1, hlo_module->ToString());

  // The offload of the earlier-produced data (layer0) completes first.
  EXPECT_LT(GetIndex(new_instruction_sequence, "call-done.0"),
            GetIndex(new_instruction_sequence, "call-done.1"));
}

TEST_F(LatencyHidingSchedulerTest, ScheduleLoopPeeledSendDoneBeforeWhile) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

while_cond {
  param = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, pred[]) parameter(0)
  ROOT gte = pred[] get-tuple-element(param), index=2
}

while_body {
  param = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, pred[]) parameter(0)
  gte0 = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} get-tuple-element(param), index=0
  gte1 = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} get-tuple-element(param), index=1
  add.0 = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} add(gte0, gte1)
  gte2 = pred[] get-tuple-element(param), index=2
  ROOT tuple = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, pred[]) tuple(add.0, gte1, gte2)
}

ENTRY %entry {
  p0 = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} parameter(0)
  p1 = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} parameter(1)
  after-all = token[] after-all()
  send = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, u32[], token[]) send(p0, after-all), channel_id=1246
  recv = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, u32[], token[]) recv(after-all), channel_id=1247
  recv-done = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, token[]) recv-done(recv), channel_id=1247
  get-tuple-element = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} get-tuple-element(recv-done), index=0
  send-done = token[] send-done(send), channel_id=1246, control-predecessors={recv-done}
  p2 = pred[] parameter(2)
  tuple = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, pred[]) tuple(get-tuple-element, p1, p2)
  while = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, pred[]) while(tuple), condition=while_cond, body=while_body
  ROOT gte0 = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} get-tuple-element(while), index=0
}
)";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.collective_permute_overlap_limit = 2;
  sched_config.all_gather_overlap_limit = 2;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  // Check that 'send-done' is scheduled before 'while'.
  EXPECT_LT(GetIndex(new_instruction_sequence, "send-done"),
            GetIndex(new_instruction_sequence, "while"));
}

// This test simulates a sample target where all-gathers contain non-extendable
// and selective resources.
TEST_F(LatencyHidingSchedulerTest, AllGatherWithSelectiveOverlap) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY %module {
  %constant.19 = u32[] constant(0)
  %replica_id = u32[]{:T(128)} replica-id()
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %color_operand.1 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(
    f32[]{:T(128)} %convert), dimensions={}
  %ag-start = (f32[8,256,256], f32[16,256,256]) all-gather-start(
    f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done = f32[16,256,256] all-gather-done(
    (f32[8,256,256], f32[16,256,256]) %ag-start),
    metadata={op_type="AllGather" op_name="ag0"}
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[16,256,256]{2,1,0} parameter(2)
  p3 = f32[16,256,256]{2,1,0} parameter(3)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c2 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT a2 = f32[16,256,256]{2,1,0} add(%ag-done, c0)
}
)";

  // Extend AsyncTracker for a fake target where all-gather contains
  // non-extendable and selective resources.
  class SelectiveOverlapAsyncTracker : public AsyncTracker {
   public:
    explicit SelectiveOverlapAsyncTracker(const SchedulerConfig& sched_config)
        : AsyncTracker(sched_config) {}

    ResourceHazardType GetResourceHazardType(
        int64_t resource_type) const override {
      if (resource_type == ResourceTypeToIndex(ResourceType::kAllGather)) {
        return ResourceHazardType::kSelective;
      }
      // The first target defined resource is defined as non-extendable.
      if (resource_type == AsyncTracker::GetTargetDefinedResourceTypeBegin()) {
        return ResourceHazardType::kNonextendable;
      }
      return AsyncTracker::GetResourceHazardType(resource_type);
    }

    ResourcesVector GetResourcesFromInstructionImpl(
        const HloInstruction& hlo) const override {
      ResourcesVector result =
          AsyncTracker::GetResourcesFromInstructionImpl(hlo);
      // There is only one target defined resource (which is non-extendable).
      if (hlo.opcode() == HloOpcode::kAllGatherStart) {
        result.push_back({AsyncTracker::GetTargetDefinedResourceTypeBegin(),
                          ResourceUsageType::kResourceRelease});
      } else if (hlo.opcode() == HloOpcode::kAllGatherDone) {
        result.push_back({AsyncTracker::GetTargetDefinedResourceTypeBegin(),
                          ResourceUsageType::kResourceOccupy});
      }
      return result;
    }
    int64_t GetNumTargetDefinedResources() const override { return 1; }
    void SetConcurrentResourceLimits(
        absl::flat_hash_map<int64_t, int64_t>& max_concurrent_resource)
        const override {
      max_concurrent_resource[ResourceTypeToIndex(ResourceType::kAllGather)] =
          1;
      max_concurrent_resource[GetTargetDefinedResourceTypeBegin()] = 1;
    }
    absl::InlinedVector<int64_t, 1> GetReleasedNonextendableResourcesFromVector(
        const ResourcesVector& resources) const override {
      absl::InlinedVector<int64_t, 1> non_extendable_resources;
      for (const ResourcePair& resource : resources) {
        if (GetResourceHazardType(resource.first) ==
            ResourceHazardType::kNonextendable) {
          non_extendable_resources.push_back({resource.first});
        }
      }
      return non_extendable_resources;
    }

    void PostProcessScheduleGraph(
        HloScheduleGraph* schedule_graph,
        const LatencyEstimator* latency_estimator) const override {
      // Mark c2 as not valuable for selective overlap.
      for (const HloInstruction* instr :
           schedule_graph->GetOriginalInstrList()) {
        if (instr->name() == "c2") {
          schedule_graph->GetNode(instr).SetValuableForSelectiveOverlap(false);
        }
      }
    }
  };
  SchedulerConfig sched_config = GetDefaultSchedConfig();
  sched_config.enable_selective_resources = true;
  std::unique_ptr<AsyncTracker> async_tracker =
      std::make_unique<SelectiveOverlapAsyncTracker>(sched_config);
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<ApproximateLatencyEstimator>(),
                         std::move(async_tracker)));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  // Without selective async tracker, we would expect all-gather to only overlap
  // with c2 as c2 has a cost of 5000 which fully covers the latency of
  // all-gather. However, as c2 is not valuable for selective overlap, we expect
  // all-gather overlap with c1 and c2 (c2 is effectively ignored from a latency
  // hiding perspective).
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  int c0_index = GetIndex(new_instruction_sequence, "c0");
  int c1_index = GetIndex(new_instruction_sequence, "c1");
  int c2_index = GetIndex(new_instruction_sequence, "c2");
  int ag_start_index = GetIndex(new_instruction_sequence, "ag-start");
  int ag_done_index = GetIndex(new_instruction_sequence, "ag-done");
  EXPECT_LT(c0_index, ag_start_index);
  EXPECT_LT(ag_start_index, c1_index);
  EXPECT_LT(c1_index, c2_index);
  EXPECT_LT(c2_index, ag_done_index);
}

TEST_F(LatencyHidingSchedulerTest, AnnotationFirstDataIndependentConv) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[512,2048,2048]{2,1,0} parameter(2)
  cp1s = (f32[512,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}
  cp1d = f32[512,2048,2048]{2,1,0} collective-permute-done(cp1s)
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s), frontend_attributes={_scheduling_group_id="0"}
  cp3s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(cp2d), source_target_pairs={{1,0},{0,3},{3,2}}
  cp3d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp3s)
  slice = f32[16,64,256]{2,1,0} slice(cp1d), slice={[0:16], [0:64], [0:256]}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, slice),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
  c1 = f32[16,256,256]{2,1,0} convolution(p0, slice),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0}, f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}) tuple(c0, c1, cp2d, cp3d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Without annotations, cp3 would overlap both c0 and c1. With annotations,
  // cp3 only overlaps with c1, and cp2 overlaps with c0.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c0"),
            GetIndex(new_instruction_sequence, "cp2d"));
}

TEST_F(LatencyHidingSchedulerTest, AnnotationSecondDataIndependentConv) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[512,2048,2048]{2,1,0} parameter(2)
  cp1s = (f32[512,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}
  cp1d = f32[512,2048,2048]{2,1,0} collective-permute-done(cp1s)
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s), frontend_attributes={_scheduling_group_id="0"}
  cp3s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(cp2d), source_target_pairs={{1,0},{0,3},{3,2}}
  cp3d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp3s)
  slice = f32[16,64,256]{2,1,0} slice(cp1d), slice={[0:16], [0:64], [0:256]}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, slice),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[16,256,256]{2,1,0} convolution(p0, slice),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0}, f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}) tuple(c0, c1, cp2d, cp3d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Without annotations, cp3 would overlap both c0 and c1. With annotations,
  // cp3 only overlaps with c0, and cp2 overlaps with c1.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c1"),
            GetIndex(new_instruction_sequence, "cp2d"));
}

TEST_F(LatencyHidingSchedulerTest, AnnotationBothDataIndependentConvs) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[512,2048,2048]{2,1,0} parameter(2)
  cp1s = (f32[512,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}
  cp1d = f32[512,2048,2048]{2,1,0} collective-permute-done(cp1s)
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s), frontend_attributes={_scheduling_group_id="0"}
  cp3s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(cp2d), source_target_pairs={{1,0},{0,3},{3,2}}
  cp3d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp3s)
  slice = f32[16,64,256]{2,1,0} slice(cp1d), slice={[0:16], [0:64], [0:256]}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, slice),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
  c1 = f32[16,256,256]{2,1,0} convolution(p0, slice),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0}, f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}) tuple(c0, c1, cp2d, cp3d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Without annotations, cp3 would overlap both c0 and c1. With annotations,
  // cp3 only overlaps with c0, and cp2 overlaps with c1.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c0"),
            GetIndex(new_instruction_sequence, "cp2d"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c1"),
            GetIndex(new_instruction_sequence, "cp2d"));
}

TEST_F(LatencyHidingSchedulerTest, AnnotationFirstDataDependentConv) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[512,2048,2048]{2,1,0} parameter(2)
  cp1s = (f32[512,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}
  cp1d = f32[512,2048,2048]{2,1,0} collective-permute-done(cp1s)
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s), frontend_attributes={_scheduling_group_id="0"}
  cp3s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(cp2d), source_target_pairs={{1,0},{0,3},{3,2}}
  cp3d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp3s)
  slice = f32[16,64,256]{2,1,0} slice(cp1d), slice={[0:16], [0:64], [0:256]}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, slice),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
  c1 = f32[1,256,256]{2,1,0} convolution(c0, c0),
    window={size=16 stride=15}, dim_labels=0fb_0io->0fb
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[1,256,256]{2,1,0}, f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}) tuple(c0, c1, cp2d, cp3d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Without annotations, cp3 would overlap both c0 and c1. With annotations,
  // cp2 overlaps both c0 and cp3 overlaps with c1.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c0"),
            GetIndex(new_instruction_sequence, "cp2d"));
}

TEST_F(LatencyHidingSchedulerTest, AnnotationSecondDataDependentConv) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[512,2048,2048]{2,1,0} parameter(2)
  cp1s = (f32[512,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}
  cp1d = f32[512,2048,2048]{2,1,0} collective-permute-done(cp1s)
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s), frontend_attributes={_scheduling_group_id="0"}
  cp3s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(cp2d), source_target_pairs={{1,0},{0,3},{3,2}}
  cp3d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp3s)
  slice = f32[16,64,256]{2,1,0} slice(cp1d), slice={[0:16], [0:64], [0:256]}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, slice),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[1,256,256]{2,1,0} convolution(c0, c0),
    window={size=16 stride=15}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[1,256,256]{2,1,0}, f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}) tuple(c0, c1, cp2d, cp3d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Without annotations, cp3 would overlap both c0 and c1. With annotations,
  // cp2 overlaps both c1 and cp3 overlaps c0.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c1"),
            GetIndex(new_instruction_sequence, "cp2d"));
}

TEST_F(LatencyHidingSchedulerTest, AnnotationBothDataDependentConvs) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[512,2048,2048]{2,1,0} parameter(2)
  cp1s = (f32[512,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}
  cp1d = f32[512,2048,2048]{2,1,0} collective-permute-done(cp1s)
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s), frontend_attributes={_scheduling_group_id="0"}
  cp3s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(cp2d), source_target_pairs={{1,0},{0,3},{3,2}}
  cp3d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp3s)
  slice = f32[16,64,256]{2,1,0} slice(cp1d), slice={[0:16], [0:64], [0:256]}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, slice),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
  c1 = f32[1,256,256]{2,1,0} convolution(c0, c0),
    window={size=16 stride=15}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[1,256,256]{2,1,0}, f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}) tuple(c0, c1, cp2d, cp3d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Without annotations, cp3 would overlap both c0 and c1. With annotations,
  // cp2 overlaps both c0 and c1.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c0"),
            GetIndex(new_instruction_sequence, "cp2d"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c1"),
            GetIndex(new_instruction_sequence, "cp2d"));
}

TEST_F(LatencyHidingSchedulerTest, AnnotationWithTwoAsyncOps) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[512,2048,2048]{2,1,0} parameter(2)
  cp1s = (f32[512,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cp1d = f32[512,2048,2048]{2,1,0} collective-permute-done(cp1s), frontend_attributes={_scheduling_group_id="0"}
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s), frontend_attributes={_scheduling_group_id="0"}
  cp3s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(cp2d), source_target_pairs={{1,0},{0,3},{3,2}}
  cp3d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp3s)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p0),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[512,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}) tuple(c0, cp1d, cp3d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Without annotations, cp3 would overlap both c0. With annotations, both cp1
  // and cp2 overlap c0.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1s"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c0"),
            GetIndex(new_instruction_sequence, "cp1d"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c0"),
            GetIndex(new_instruction_sequence, "cp2d"));
}

TEST_F(LatencyHidingSchedulerTest, DeannotateUnsupportedGroups) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[512,2048,2048]{2,1,0} parameter(2)
  cp1s = (f32[512,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cp1d = f32[512,2048,2048]{2,1,0} collective-permute-done(cp1s), frontend_attributes={_scheduling_group_id="0"}
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="1"}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s), frontend_attributes={_scheduling_group_id="1"}
  cp3s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(cp2d), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cp3d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp3s), frontend_attributes={_scheduling_group_id="0"}
  p0_x1 = f32[16,64,256]{2,1,0} copy(p0), frontend_attributes={_scheduling_group_id="1"}
  cp1d_x1 = f32[16,64,256]{2,1,0} slice(cp1d), slice={[0:16], [0:64], [0:256]}, frontend_attributes={_scheduling_group_id="1"}
  p0_x2 = f32[16,64,256]{2,1,0} add(p0_x1, cp1d_x1), frontend_attributes={_scheduling_group_id="1"}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p0_x2),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[512,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}) tuple(c0, cp1d, cp3d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  auto legalizer_config =
      std::make_unique<LegalizeSchedulingAnnotations::Config>();
  legalizer_config->deannotate_unsupported_groups = true;
  EXPECT_OK(RunScheduler(
      hlo_module.get(), sched_config, std::make_unique<TestLatencyEstimator>(),
      /*async_tracker=*/nullptr, std::move(legalizer_config)));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Check that scheduling group 0 has been de-annotated because it
  // contain gaps, but group 1 is still annotated.
  const HloInstruction* cp1s = FindInstruction(hlo_module.get(), "cp1s");
  const HloInstruction* cp2s = FindInstruction(hlo_module.get(), "cp2s");
  const HloInstruction* cp3s = FindInstruction(hlo_module.get(), "cp3s");
  EXPECT_FALSE(cp1s->has_frontend_attribute("_scheduling_group_id"));
  EXPECT_TRUE(cp2s->has_frontend_attribute("_scheduling_group_id"));
  EXPECT_FALSE(cp3s->has_frontend_attribute("_scheduling_group_id"));
}

TEST_F(LatencyHidingSchedulerTest, SchedulingAnnotationMakesAnotherGroupReady) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

fused_computation {
  param0 = f32[16,64,256]{2,1,0} parameter(0)
  param1 = f32[16,64,256]{2,1,0} parameter(1)
  ROOT c0 = f32[16,256,256]{2,1,0} convolution(param0, param1), window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
}

fused_computation.1 {
  param0.1 = f32[16,256,256]{2,1,0} parameter(0)
  param1.1 = f32[16,256,256]{2,1,0} parameter(1)
  ROOT c1 = f32[1,256,256]{2,1,0} convolution(param0.1, param1.1), window={size=16 stride=15}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="1"}
}

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  cp0s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cp0d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp0s), frontend_attributes={_scheduling_group_id="0"}
  cp1s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(cp0d), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="1"}
  cp1d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp1s), frontend_attributes={_scheduling_group_id="1"}
  f0 = f32[16,256,256]{2,1,0} fusion(p0, p0), kind=kOutput, calls=fused_computation, frontend_attributes={_scheduling_group_id="0"}
  f1 = f32[1,256,256]{2,1,0} fusion(f0, f0), kind=kOutput, calls=fused_computation.1, frontend_attributes={_scheduling_group_id="1"}
  ROOT tuple = (f32[128,2048,2048]{2,1,0}, f32[1,256,256]{2,1,0}) tuple(cp1d, f1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // cp0 and cp1 overlap f0 and f1, respectively.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp0s"),
            GetIndex(new_instruction_sequence, "f0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "f0"),
            GetIndex(new_instruction_sequence, "cp0d"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1s"),
            GetIndex(new_instruction_sequence, "f1"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "f1"),
            GetIndex(new_instruction_sequence, "cp1d"));
}

TEST_F(LatencyHidingSchedulerTest, AnnotatedRoot) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

fused_computation {
  param0 = f32[16,64,256]{2,1,0} parameter(0)
  param1 = f32[16,64,256]{2,1,0} parameter(1)
  ROOT c0 = f32[16,256,256]{2,1,0} convolution(param0, param1), window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
}

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  cp0s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cp0d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp0s), frontend_attributes={_scheduling_group_id="0"}
  ROOT f0 = f32[16,256,256]{2,1,0} fusion(p0, p0), kind=kOutput, calls=fused_computation, frontend_attributes={_scheduling_group_id="0"}
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // cp0 overlaps f0.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp0s"),
            GetIndex(new_instruction_sequence, "f0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "f0"),
            GetIndex(new_instruction_sequence, "cp0d"));
}

TEST_F(LatencyHidingSchedulerTest, AnnotatedNoOp) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

fused_computation {
  param0 = f32[128,2048]{1,0} parameter(0)
  param1 = f32[8,2048]{1,0} parameter(1)
  constant0 = s32[] constant(0)
  dynamic-update-slice = f32[128,2048]{1,0} dynamic-update-slice(param0, param1, constant0, constant0)
  ROOT tuple = (f32[128,2048]{1,0}, f32[128,2048]{1,0}) tuple(dynamic-update-slice, param0)
}

ENTRY entry {
  p0 = f32[128,2048]{1,0} parameter(0)
  p1 = f32[8,2048]{1,0} parameter(1)
  p2 = f32[128,2048]{1,0} parameter(2)
  cps = (f32[128,2048]{1,0}, f32[128,2048]{1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cpd = f32[128,2048]{1,0} collective-permute-done(cps), frontend_attributes={_scheduling_group_id="0"}
  fusion = (f32[128,2048]{1,0}, f32[128,2048]{1,0}) fusion(p0, p1), kind=kLoop, calls=fused_computation, frontend_attributes={_scheduling_group_id="0"}
  gte = f32[128,2048]{1,0} get-tuple-element(fusion), index=0, frontend_attributes={_scheduling_group_id="0"}
  ROOT add = f32[128,2048]{1,0} add(gte, cpd)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // cp overlaps fusion and gte
  EXPECT_LT(GetIndex(new_instruction_sequence, "cps"),
            GetIndex(new_instruction_sequence, "fusion"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "gte"),
            GetIndex(new_instruction_sequence, "cpd"));
}

TEST_F(LatencyHidingSchedulerTest, OutOfOrderStartAndDone) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

while_condition {
  tuple = ((f32[16,16], u32[], token[]), f32[16,16], u32[]) parameter(0)
  i = get-tuple-element(tuple), index=2
  n = u32[] constant(2)
  ROOT predicate = pred[] compare(i, n), direction=LT
}

while_body {
  tuple = ((f32[16,16], u32[], token[]), f32[16,16], u32[]) parameter(0)
  gte = get-tuple-element(tuple), index=0
  param = get-tuple-element(tuple), index=1
  i = get-tuple-element(tuple), index=2
  dot = f32[16,16] dot(param, param), lhs_contracting_dims={0}, rhs_contracting_dims={1}
  recv_done = (f32[16], token[]) recv-done(gte), frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
  after_all = token[] after-all()
  recv = (f32[16,16], u32[], token[]) recv(after_all), frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}, control-predecessors={recv_done}
  c1 = u32[] constant(1)
  add = add(i, c1)
  ROOT tuple_ = ((f32[16,16], u32[], token[]), f32[16,16], u32[]) tuple(recv, dot, add)
}

ENTRY main {
  param0 = f32[16,16] parameter(0)
  after_all0 = token[] after-all()
  recv0 = (f32[16,16], u32[], token[]) recv(after_all0), frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
  c0 = u32[] constant(0)
  tuple = ((f32[16,16], u32[], token[]), f32[16,16], u32[]) tuple(recv0, param0, c0)
  while = ((f32[16,16], u32[], token[]), f32[16,16], u32[]) while(tuple), body=while_body, condition=while_condition
  gte0 = (f32[16,16], u32[], token[]) get-tuple-element(while), index=0
  ROOT recv_done0 = (f32[16], token[]) recv-done(gte0), frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.schedule_send_recvs = true;
  sched_config.send_recv_host_overlap_limit = 2;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
}

TEST_F(LatencyHidingSchedulerTest, SchedulingAnnotationCrossesOverlapLimit) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  cp1s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
  cp1d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp1s), frontend_attributes={_scheduling_group_id="0"}
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s)
  slice = f32[16,64,256]{2,1,0} slice(cp1d), slice={[0:16], [0:64], [0:256]}
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p0),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
  c2 = f32[16,256,256]{2,1,0} convolution(p0, slice),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0}, f32[128,2048,2048]{2,1,0}) tuple(c1, c2, cp2d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.collective_permute_overlap_limit = 1;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // With the overlap limit of 1 on collective permutes, we cannot schedule the
  // scheduling group with annotation 0 right after it becomes ready, because
  // cp2's overlap would be open at that moment. cp1 can be scheduled only after
  // cp2 is closed (in the reverse order).
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1d"),
            GetIndex(new_instruction_sequence, "cp2s"));
}

TEST_F(LatencyHidingSchedulerTest, CrossComputationAnnotation) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module, is_scheduled=true

  while_cond {
    param = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) parameter(0)
    ROOT gte = pred[] get-tuple-element(param), index=2
  }

  while_body {
    param = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) parameter(0)
    gte0 = f32[16,64,256]{2,1,0} get-tuple-element(param), index=0
    gte1 = f32[16,64,256]{2,1,0} get-tuple-element(param), index=1
    gte2 = pred[] get-tuple-element(param), index=2
    cps1 = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, u32[], u32[]) collective-permute-start(gte1), source_target_pairs={{0,1},{1,2},{2,3},{3,0}}, frontend_attributes={_scheduling_group_id="1"}
    cpd1 = f32[16,64,256]{2,1,0} collective-permute-done(cps1), frontend_attributes={_scheduling_group_id="1"}
    c1 = f32[16,256,256]{2,1,0} convolution(gte0, gte0), window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="1"}
    slice = f32[16,64,256]{2,1,0} slice(c1), slice={[0:16], [0:64], [0:256]}
    add = f32[16,64,256]{2,1,0} add(gte0, slice)
    ROOT tuple = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) tuple(add, cpd1, gte2)
  }

  ENTRY entry {
    p0 = f32[256,1024]{1,0} parameter(0)
    p1 = f32[16,64,256]{2,1,0} parameter(1)
    p2 = f32[16,64,256]{2,1,0} parameter(2)
    p3 = pred[] parameter(3)
    c0 = f32[16,256,256]{2,1,0} convolution(p1, p2), window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="1"}
    ags0 = (f32[256,1024]{1,0}, f32[1024,1024]{1,0}) all-gather-start(p0), replica_groups={{0,1,2,3}}, dimensions={0}, frontend_attributes={_scheduling_group_id="1"}
    tuple = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) tuple(p1, p2, p3)
    while = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) while(tuple), condition=while_cond, body=while_body
    agd0 = f32[1024,1024]{1,0} all-gather-done(ags0), frontend_attributes={_scheduling_group_id="1"}
    gte = f32[16,64,256]{2,1,0} get-tuple-element(while), index=0
    ROOT tuple1 = (f32[16,64,256]{2,1,0}, f32[16,256,256]{2,1,0}, f32[1024,1024]{1,0}) tuple(gte, c0, agd0)
  }
)";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  EXPECT_TRUE(RunScheduler(hlo_module.get(), sched_config,
                           std::make_unique<TestLatencyEstimator>())
                  .ok());
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  EXPECT_LT(GetIndex(new_instruction_sequence, "ags0"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c0"),
            GetIndex(new_instruction_sequence, "agd0"));
  const HloInstruction* while_inst = FindInstruction(hlo_module.get(), "while");
  std::vector<HloInstruction*> loop_instruction_sequence =
      module_schedule.sequence(while_inst->while_body()).instructions();
  EXPECT_LT(GetIndex(loop_instruction_sequence, "cps1"),
            GetIndex(loop_instruction_sequence, "c1"));
  EXPECT_LT(GetIndex(loop_instruction_sequence, "c1"),
            GetIndex(loop_instruction_sequence, "cpd1"));
}

TEST_F(LatencyHidingSchedulerTest, RaggedAllToAll) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module, is_scheduled=true

  async_computation {
        input = f32[8,128,1024]{2,1,0:T(8,128)} parameter(0)
        output = f32[8,128,1024]{2,1,0:T(8,128)} parameter(1)
        input_offsets = s32[8]{0} parameter(2)
        send_sizes = s32[8]{0} parameter(3)
        output_offsets = s32[8]{0} parameter(4)
        recv_sizes = s32[8]{0} parameter(5)
        ROOT ra2a = f32[8,128,1024]{2,1,0:T(8,128)} ragged-all-to-all(input, output,input_offsets, send_sizes, output_offsets, recv_sizes), replica_groups={{0,1,2,3,4,5,6,7}}
      }

  ENTRY RA2A {
    p0 = f32[8,128,1024]{2,1,0:T(8,128)} parameter(0)
    c0 = f32[] constant(0)
    output = f32[8,128,1024]{2,1,0:T(8,128)} broadcast(c0), dimensions={}
    p1 = s32[8]{0} parameter(1)
    p2 = s32[8]{0} parameter(2)
    p3 = s32[8]{0} parameter(3)
    p4 = s32[8]{0} parameter(4)
    p5 = f32[1024, 1024]{1,0:T(8,128)} parameter(5)
    input = f32[8,128,1024]{2,1,0:T(8,128)} copy(p0)
    input_offsets = s32[8]{0} copy(p1)
    send_sizes = s32[8]{0} copy(p2)
    output_offsets = s32[8]{0} copy(p3)
    recv_sizes = s32[8]{0} copy(p4)
    ra2a-start = ((f32[8,128,1024]{2,1,0:T(8,128)}, f32[8,128,1024]{2,1,0:T(8,128)}, s32[8]{0}, s32[8]{0}, s32[8]{0}, s32[8]{0}),
                     f32[8,128,1024]{2,1,0:T(8,128)}, u32[]{:S(2)}, u32[]{:S(2)}) async-start(input, output, input_offsets, send_sizes, output_offsets, recv_sizes), calls=async_computation
    ra2a-done = f32[8,128,1024]{2,1,0:T(8,128)} async-done(ra2a-start), calls=async_computation
    d = f32[1024,1024]{1,0:T(8,128)} dot(p5, p5), lhs_contracting_dims={1}, rhs_contracting_dims={0}
    ROOT tuple = (f32[8,128,1024]{2,1,0:T(8,128)}, f32[1024,1024]{1,0:T(8,128)}) tuple(ra2a-done, d)
  })";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  EXPECT_TRUE(RunScheduler(hlo_module.get(), sched_config).ok());
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  EXPECT_LT(GetIndex(new_instruction_sequence, "ra2a-start"),
            GetIndex(new_instruction_sequence, "d"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "d"),
            GetIndex(new_instruction_sequence, "ra2a-done"));
}

// Check that the scheduler respects the resource limit when scheduling
// instructions in the same annotation group.
TEST_F(LatencyHidingSchedulerTest, ResourceLimitWithinAnnotationGroup) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module, is_scheduled=true

  while_cond {
    param = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) parameter(0)
    ROOT gte = pred[] get-tuple-element(param), index=2
  }

  while_body {
    param = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) parameter(0)
    gte0 = f32[16,64,256]{2,1,0} get-tuple-element(param), index=0
    gte1 = f32[16,64,256]{2,1,0} get-tuple-element(param), index=1
    gte2 = pred[] get-tuple-element(param), index=2
    cps1 = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, u32[], u32[]) collective-permute-start(gte1), source_target_pairs={{0,1},{1,2},{2,3},{3,0}}, frontend_attributes={_scheduling_group_id="1"}
    cpd1 = f32[16,64,256]{2,1,0} collective-permute-done(cps1), frontend_attributes={_scheduling_group_id="1"}
    c1 = f32[16,256,256]{2,1,0} convolution(gte0, gte0), window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="1"}
    slice = f32[16,64,256]{2,1,0} slice(c1), slice={[0:16], [0:64], [0:256]}
    add = f32[16,64,256]{2,1,0} add(gte0, slice)
    ROOT tuple = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) tuple(add, cpd1, gte2)
  }

  ENTRY entry {
    p0 = f32[256,1024]{1,0} parameter(0)
    p1 = f32[16,64,256]{2,1,0} parameter(1)
    p2 = f32[16,64,256]{2,1,0} parameter(2)
    p3 = pred[] parameter(3)
    c0 = f32[16,256,256]{2,1,0} convolution(p1, p2), window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="1"}
    ags0 = (f32[256,1024]{1,0}, f32[1024,1024]{1,0}) all-gather-start(p0), replica_groups={{0,1,2,3}}, dimensions={0}, frontend_attributes={_scheduling_group_id="1"}
    ags1 = (f32[256,1024]{1,0}, f32[1024,1024]{1,0}) all-gather-start(p0), replica_groups={{0,1,2,3}}, dimensions={0}, frontend_attributes={_scheduling_group_id="1"}
    tuple = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) tuple(p1, p2, p3)
    while = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) while(tuple), condition=while_cond, body=while_body
    agd1 = f32[1024,1024]{1,0} all-gather-done(ags1), frontend_attributes={_scheduling_group_id="1"}
    agd0 = f32[1024,1024]{1,0} all-gather-done(ags0), frontend_attributes={_scheduling_group_id="1"}
    gte = f32[16,64,256]{2,1,0} get-tuple-element(while), index=0
    ROOT tuple1 = (f32[16,64,256]{2,1,0}, f32[16,256,256]{2,1,0}, f32[1024,1024]{1,0}, f32[1024,1024]{1,0}) tuple(gte, c0, agd0, agd1)
  }
)";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  auto sched_config = GetDefaultSchedConfig();
  sched_config.all_gather_overlap_limit = 1;
  auto status = RunScheduler(hlo_module.get(), sched_config,
                             std::make_unique<TestLatencyEstimator>())
                    .status();
  VLOG(1) << "module after: " << hlo_module->ToString();
  EXPECT_OK(status);
  // Check that ag0 and ag1 do not overlap with each other.
  std::vector<HloInstruction*> new_instruction_sequence =
      hlo_module->schedule()
          .sequence(hlo_module->entry_computation())
          .instructions();
  auto ags0 = GetIndex(new_instruction_sequence, "ags0");
  auto ags1 = GetIndex(new_instruction_sequence, "ags1");
  auto agd0 = GetIndex(new_instruction_sequence, "agd0");
  auto agd1 = GetIndex(new_instruction_sequence, "agd1");
  EXPECT_TRUE(agd0 < ags1 || agd1 < ags0);
}

// Check that the scheduler reports an error, instead of reading past the end
// of the annotation ready queue, when the resource limit is exhausted while
// instructions of the annotation group are still waiting to be scheduled.
TEST_F(LatencyHidingSchedulerTest, AnnotationGroupExhaustsResourceLimit) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module, is_scheduled=true

  ENTRY entry {
    p0 = f32[16]{0} parameter(0)
    after-all = token[] after-all()
    send0 = (f32[16]{0}, u32[], token[]) send(p0, after-all), channel_id=1
    send1 = (f32[16]{0}, u32[], token[]) send(p0, after-all), channel_id=2
    send2 = (f32[16]{0}, u32[], token[]) send(p0, after-all), channel_id=3
    send-done0 = token[] send-done(send0), channel_id=1, frontend_attributes={_scheduling_group_id="0"}
    send-done1 = token[] send-done(send1), channel_id=2, frontend_attributes={_scheduling_group_id="0"}
    send-done2 = token[] send-done(send2), channel_id=3, frontend_attributes={_scheduling_group_id="0"}
    ROOT tuple = (token[], token[], token[]) tuple(send-done0, send-done1, send-done2)
  }
)";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  auto sched_config = GetDefaultSchedConfig();
  sched_config.schedule_send_recvs = true;
  sched_config.send_recv_overlap_limit = 2;
  EXPECT_THAT(
      RunScheduler(hlo_module.get(), sched_config),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("Couldn't find an annotated node to schedule")));
}

TEST_F(LatencyHidingSchedulerTest, AnnotatedProducerOpNotReady) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[16,16,256]{2,1,0} parameter(2)
  c0 = f32[16,256,256]{2,1,0} convolution(p2, p2),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="1"}
  a0 = f32[16,256,256]{2,1,0} add(c0, c0), frontend_attributes={_scheduling_group_id="1"}
  cp1s = (f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0}, u32[], u32[]) collective-permute-start(c0), source_target_pairs={{1,0},{0,3},{3,2}}
  cp1d = f32[16,256,256]{2,1,0} collective-permute-done(cp1s)
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="1"}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s), frontend_attributes={_scheduling_group_id="1"}
  slice = f32[16,64,256]{2,1,0} slice(cp1d), slice={[0:16], [0:64], [0:256]}
  c1 = f32[16,256,256]{2,1,0} convolution(p0, slice),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0}, f32[128,2048,2048]{2,1,0}) tuple(c0, c1, cp2d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  HloSchedule& module_schedule = hlo_module->schedule();
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "a0"),
            GetIndex(new_instruction_sequence, "cp2d"));
}

TEST_F(LatencyHidingSchedulerTest, WhileLoopImpossibleScheduleSend) {
  // For async instructions we can create impossible to schedule situations
  // where there is no way to schedule a start without going beyond the schedule
  // because of edges added by the aliasing detection logic in the scheduler.
  // Encountered this only on send/send-done so far because of tokens being
  // piped through the send.
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

while_cond {
  param = (bf16[8]{0}, bf16[8]{0}, pred[], token[], token[]) parameter(0)
  ROOT gte = pred[] get-tuple-element(param), index=2
}

while_body {
  param = (bf16[8]{0}, bf16[8]{0}, pred[], token[], token[]) parameter(0)
  gte0 = bf16[8]{0} get-tuple-element(param), index=0
  gte2 = bf16[8]{0} get-tuple-element(param), index=1
  gte1 = pred[] get-tuple-element(param), index=2
  gte3 = token[] get-tuple-element(param), index=3
  gte4 = token[] get-tuple-element(param), index=4
  bitcast = bf16[8]{0} bitcast(gte0)
  s.1 = (bf16[8]{0}, token[]) send(gte0, gte3)
  sd.1 = bf16[8]{0} send-done(s.1)
  s.2 = (bf16[8]{0}, token[]) send(gte2, gte4)
  sd.2 = bf16[8]{0} send-done(s.2)
  ROOT tuple = (bf16[8]{0}, bf16[8]{0}, pred[], token[], token[]) tuple(gte2, gte0, gte1, sd.2, sd.1)
}

ENTRY entry {
  p0 = bf16[8]{0} parameter(0)
  p1 = bf16[8]{0} parameter(1)
  p2 = pred[] parameter(2)
  after-all0 = token[] after-all()
  after-all1 = token[] after-all()
  tuple = (bf16[8]{0}, bf16[8]{0}, pred[], token[], token[]) tuple(p0, p1, p2, after-all0, after-all1)
  while = (bf16[8]{0}, bf16[8]{0}, pred[], token[], token[]) while(tuple), condition=while_cond, body=while_body
  gte0 = bf16[8]{0} get-tuple-element(while), index=0
  gte1 = bf16[8]{0} get-tuple-element(while), index=1
  ROOT add = bf16[8]{0} add(gte0, gte1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  auto sched_config = GetDefaultSchedConfig();
  sched_config.send_recv_overlap_limit = 1;
  sched_config.schedule_send_recvs = true;
  EXPECT_TRUE(hlo_module->has_entry_computation());
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* while_body = hlo_module->GetComputationWithName("while_body");

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(while_body).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
}

TEST_F(LatencyHidingSchedulerTest, WhileWithCompleteResourceList) {
  constexpr absl::string_view hlo_string = R"(
  HloModule module, is_scheduled=true

  while_cond {
    param = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) parameter(0)
    ROOT gte = pred[] get-tuple-element(param), index=2
  }

  while_body {
    param = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) parameter(0)
    gte0 = f32[16,64,256]{2,1,0} get-tuple-element(param), index=0
    gte1 = f32[16,64,256]{2,1,0} get-tuple-element(param), index=1
    gte2 = pred[] get-tuple-element(param), index=2
    cps0 = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, u32[], u32[]) collective-permute-start(gte1), source_target_pairs={{0,1},{1,2},{2,3},{3,0}}
    cpd0 = f32[16,64,256]{2,1,0} collective-permute-done(cps0)
    c = f32[16,256,256]{2,1,0} convolution(gte0, gte0), window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
    slice = f32[16,64,256]{2,1,0} slice(c), slice={[0:16], [0:64], [0:256]}
    add = f32[16,64,256]{2,1,0} add(gte0, slice)
    ROOT tuple = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) tuple(add, cpd0, gte2)
  }

  ENTRY entry {
    p0 = f32[64,1024]{1,0} parameter(0)
    p1 = f32[16,64,256]{2,1,0} parameter(1)
    p2 = f32[16,64,256]{2,1,0} parameter(2)
    p3 = pred[] parameter(3)
    cps1 = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}) collective-permute-start(p1), source_target_pairs={{0,1},{1,2},{2,3},{3,0}}
    cpd1 = f32[16,64,256]{2,1,0} collective-permute-done(cps1)
    cps2 = (f32[64,1024]{1,0}, f32[64,1024]{1,0}) collective-permute-start(p0), source_target_pairs={{0,1},{1,2},{2,3},{3,0}}
    tuple = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) tuple(cpd1, p2, p3)
    while = (f32[16,64,256]{2,1,0}, f32[16,64,256]{2,1,0}, pred[]) while(tuple), condition=while_cond, body=while_body
    cpd2 = f32[64,1024]{1,0} collective-permute-done(cps2)
    gte = f32[16,64,256]{2,1,0} get-tuple-element(while), index=0
    ROOT tuple1 = (f32[16,64,256]{2,1,0}, f32[64,1024]{1,0}) tuple(gte, cpd2)
  }
)";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  sched_config.collective_permute_overlap_limit = 1;
  EXPECT_TRUE(RunScheduler(hlo_module.get(), sched_config,
                           std::make_unique<TestLatencyEstimator>())
                  .ok());
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  // Without proper resources assigned to while, cpd2 would be prioritized (and
  // hence scheduled after while) even though while has a higher async depth.
  // With the complete resources assigned to while, it has a similar priority as
  // cpd2 in terms of the kScheduleDone rule, so we let the kAsyncDepth rule to
  // prioritize scheduling while. This prevents the needless delaying of blocker
  // while ops and hence helps reducing the live ranges of their data-dependent
  // instructions.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cpd2"),
            GetIndex(new_instruction_sequence, "while"));
}

// Check that "keep_original_sequence_order_in_group" frontend attribute takes
// effect.
TEST_F(LatencyHidingSchedulerTest, KeepOriginalSequenceOrderInAnnotationGroup) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[512,2048,2048]{2,1,0} parameter(2)
  cp1s = (f32[512,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  cp1d = f32[512,2048,2048]{2,1,0} collective-permute-done(cp1s), frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p0),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s), frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  cp3s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(cp2d), source_target_pairs={{1,0},{0,3},{3,2}}
  cp3d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp3s)
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[512,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}) tuple(c0, cp1d, cp3d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Check that the original sequence order is kept in the annotation group.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1s"),
            GetIndex(new_instruction_sequence, "cp1d"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1d"),
            GetIndex(new_instruction_sequence, "cp2s"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c0"),
            GetIndex(new_instruction_sequence, "cp2d"));
}

// Check that we precisely calculate the resource usage for the
// "keep_original_sequence_order_in_group" attribute with 2 overlapping CPs.
TEST_F(LatencyHidingSchedulerTest,
       ResourceCacluationWithKeepOriginalSequenceOrderAttributeOverlappingCPs) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[512,2048,2048]{2,1,0} parameter(2)
  cp1s = (f32[512,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p0),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  cp1d = f32[512,2048,2048]{2,1,0} collective-permute-done(cp1s), frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s), frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  ROOT tuple.2 = (f32[128,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}) tuple(cp2d, cp1d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  sched_config.collective_permute_overlap_limit = 1;
  // The annotation requires CP1 and CP2 to overlap, which requires 2
  // collective permute resources. Check that the scheduler fails with a
  // resource limit of 1.
  auto status = RunScheduler(hlo_module.get(), sched_config,
                             std::make_unique<TestLatencyEstimator>());
  EXPECT_FALSE(status.ok());
  // Check that the scheduler succeeds with a resource limit of 2.
  sched_config.collective_permute_overlap_limit = 2;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Check that the original sequence order is kept in the annotation group.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1s"),
            GetIndex(new_instruction_sequence, "cp2s"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c0"),
            GetIndex(new_instruction_sequence, "cp1d"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1d"),
            GetIndex(new_instruction_sequence, "cp2d"));
}

// Check that we precisely calculate the resource usage for the
// "keep_original_sequence_order_in_group" attribute with non-overlapping CPs.
TEST_F(
    LatencyHidingSchedulerTest,
    ResourceCacluationWithKeepOriginalSequenceOrderAttributeNonOverlappingCPs) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[512,2048,2048]{2,1,0} parameter(2)
  cp1s = (f32[512,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  cp1d = f32[512,2048,2048]{2,1,0} collective-permute-done(cp1s), frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p0),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s), frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  ROOT tuple.2 = (f32[128,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}) tuple(cp2d, cp1d)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.aggressive_scheduling_policies = true;
  sched_config.collective_permute_overlap_limit = 1;
  // Check that the scheduler succeeds with a resource limit of 1.
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Check that the original sequence order is kept in the annotation group.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1s"),
            GetIndex(new_instruction_sequence, "cp1d"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1d"),
            GetIndex(new_instruction_sequence, "cp2s"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c0"),
            GetIndex(new_instruction_sequence, "cp2d"));
}

TEST_F(LatencyHidingSchedulerTest, ValidScheduleWithRandomPreferences) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module, is_scheduled=true
    ENTRY %module {
      %constant.19 = u32[] constant(1)
      %replica_id = u32[]{:T(128)} replica-id()
      %add.1 = u32[]{:T(128)} add(replica_id, constant.19)
      %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
      %convert.1 = f32[]{:T(128)} convert(u32[]{:T(128)} %add.1)
      %color_operand.1 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert), dimensions={}
      %color_operand.2 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert.1), dimensions={}
      %ag-start = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
        metadata={op_type="AllGather" op_name="ag0"}
      %ag-start.2 = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.2), replica_groups={{0,1}}, dimensions={0},
        metadata={op_type="AllGather" op_name="ag1"}
      %ag-done = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start),
        metadata={op_type="AllGather" op_name="ag0"}
      %ag-done.2 = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start.2),
        metadata={op_type="AllGather" op_name="ag1"}
      p0 = f32[16,64,256]{2,1,0} parameter(0)
      p1 = f32[16,64,256]{2,1,0} parameter(1)
      p2 = f32[16,256,256]{2,1,0} parameter(2)
      p3 = f32[16,256,256]{2,1,0} parameter(3)
      c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
        window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
      c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
        window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
      ROOT a2 = f32[16,256,256]{2,1,0} add(%ag-done, %ag-done.2)
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  auto [scheduler, scheduler_core] = SetupScheduler(hlo_module.get()).value();

  // Save the old schedule before running the LHS.
  HloComputation* computation = hlo_module->entry_computation();
  uint64_t instruction_count = computation->instruction_count();

  std::vector<HloInstruction*> original_order =
      hlo_module->schedule().sequence(computation).instructions();

  // We need to run the scheduler once to initialize some of the global state.
  EXPECT_OK(scheduler->Run(hlo_module.get()));

  std::vector<double> random_preferences(instruction_count, 0.0);
  std::srand(static_cast<unsigned int>(std::time(nullptr)));
  for (size_t i = 0; i < instruction_count; ++i) {
    random_preferences[i] = static_cast<double>(std::rand()) / RAND_MAX;
  }

  // Restore original order.
  hlo_module->schedule().set_sequence(computation, original_order);

  ASSERT_OK_AND_ASSIGN(auto sched_state, scheduler_core->MakeSchedulingState(
                                             hlo_module->entry_computation()));
  sched_state->graph_processing_hook =
      [&random_preferences](HloScheduleGraph* graph) -> absl::Status {
    graph->SetPreferences(random_preferences);
    return absl::OkStatus();
  };
  ASSERT_OK_AND_ASSIGN(auto new_schedule, scheduler_core->ScheduleComputation(
                                              computation, sched_state));

  // Set the new schedule.
  hlo_module->schedule().set_sequence(computation, new_schedule);

  // Even with random preferences values LHS will always produce a valid
  // schedule.
  EXPECT_OK(hlo_module->schedule().Verify());
}

TEST_F(LatencyHidingSchedulerTest, MultipleAttemptsConsistentResults) {
  constexpr absl::string_view hlo_string = R"(
    HloModule module, is_scheduled=true
    ENTRY %module {
      %constant.19 = u32[] constant(1)
      %replica_id = u32[]{:T(128)} replica-id()
      %add.1 = u32[]{:T(128)} add(replica_id, constant.19)
      %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
      %convert.1 = f32[]{:T(128)} convert(u32[]{:T(128)} %add.1)
      %color_operand.1 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert), dimensions={}
      %color_operand.2 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(f32[]{:T(128)} %convert.1), dimensions={}
      %ag-start = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
        metadata={op_type="AllGather" op_name="ag0"}
      %ag-start.2 = (f32[8,256,256], f32[16,256,256]) all-gather-start(f32[8,256,256] %color_operand.2), replica_groups={{0,1}}, dimensions={0},
        metadata={op_type="AllGather" op_name="ag1"}
      %ag-done = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start),
        metadata={op_type="AllGather" op_name="ag0"}
      %ag-done.2 = f32[16,256,256] all-gather-done((f32[8,256,256], f32[16,256,256]) %ag-start.2),
        metadata={op_type="AllGather" op_name="ag1"}
      p0 = f32[16,64,256]{2,1,0} parameter(0)
      p1 = f32[16,64,256]{2,1,0} parameter(1)
      p2 = f32[16,256,256]{2,1,0} parameter(2)
      p3 = f32[16,256,256]{2,1,0} parameter(3)
      c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
        window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
      c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
        window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
      ROOT a2 = f32[16,256,256]{2,1,0} add(%ag-done, %ag-done.2)
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  auto [scheduler, scheduler_core] = SetupScheduler(hlo_module.get()).value();

  HloComputation* computation = hlo_module->entry_computation();
  uint64_t instruction_count = computation->instruction_count();

  std::vector<HloInstruction*> original_order =
      hlo_module->schedule().sequence(computation).instructions();

  // We need to run the scheduler once to initialize some of the global state.
  EXPECT_OK(scheduler->Run(hlo_module.get()));

  std::vector<double> random_preferences(instruction_count, 0.0);
  std::srand(static_cast<unsigned int>(std::time(nullptr)));
  for (size_t i = 0; i < instruction_count; ++i) {
    random_preferences[i] = static_cast<double>(std::rand()) / RAND_MAX;
  }

  // Restore original order.
  hlo_module->schedule().set_sequence(computation, original_order);

  ASSERT_OK_AND_ASSIGN(auto sched_state,
                       scheduler_core->MakeSchedulingState(computation));

  auto set_preferences =
      [&random_preferences](HloScheduleGraph* graph) -> absl::Status {
    graph->SetPreferences(random_preferences);
    return absl::OkStatus();
  };

  // First attempt
  sched_state->graph_processing_hook = set_preferences;
  ASSERT_OK_AND_ASSIGN(auto new_schedule1, scheduler_core->ScheduleComputation(
                                               computation, sched_state));

  DefaultSchedulerCore::SchedulingState* default_sched_state =
      dynamic_cast<DefaultSchedulerCore::SchedulingState*>(sched_state.get());
  DefaultSchedulerCore* default_scheduler_core =
      dynamic_cast<DefaultSchedulerCore*>(scheduler_core.get());

  auto stats1 = LatencyHidingScheduler::LatencyHidingStatistics(
      computation, new_schedule1, scheduler->scheduling_context(),
      default_scheduler_core ? default_scheduler_core->GetModulePressureState()
                             : nullptr,
      default_sched_state ? &default_sched_state->memory_pressure_tracker
                          : nullptr,
      sched_state);

  // Second attempt with the SAME preferences and SAME sched_state
  sched_state->graph_processing_hook = set_preferences;
  ASSERT_OK_AND_ASSIGN(auto new_schedule2, scheduler_core->ScheduleComputation(
                                               computation, sched_state));

  auto stats2 = LatencyHidingScheduler::LatencyHidingStatistics(
      computation, new_schedule2, scheduler->scheduling_context(),
      default_scheduler_core ? default_scheduler_core->GetModulePressureState()
                             : nullptr,
      default_sched_state ? &default_sched_state->memory_pressure_tracker
                          : nullptr,
      sched_state);

  // Verify that both attempts produced identical schedules
  EXPECT_EQ(new_schedule1, new_schedule2);
  EXPECT_EQ(stats1.memory_pressure_peak, stats2.memory_pressure_peak);
  EXPECT_EQ(stats1.GetTotalWastedCycles(), stats2.GetTotalWastedCycles());
}

// Check that "keep_original_sequence_order_in_group" frontend attribute takes
// effect.
TEST_F(LatencyHidingSchedulerTest, FlexibleSchedulingAnnotationScheduling) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[128,2048,2048]{2,1,0} parameter(1)
  p2 = f32[512,2048,2048]{2,1,0} parameter(2)
  p3 = f32[16,256,256]{2,1,0} parameter(3)
  cp1s = (f32[512,2048,2048]{2,1,0}, f32[512,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  cp1d = f32[512,2048,2048]{2,1,0} collective-permute-done(cp1s), frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  cp2s = (f32[128,2048,2048]{2,1,0}, f32[128,2048,2048]{2,1,0}, u32[], u32[]) collective-permute-start(p1), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p0),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  c1 = f32[16,256,256]{2,1,0} convolution(p3, p3),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  cp2d = f32[128,2048,2048]{2,1,0} collective-permute-done(cp2s), frontend_attributes={_scheduling_group_id="0", keep_original_sequence_order_in_group="true"}
  ROOT tuple.2 = (f32[16,256,256]{2,1,0}, f32[512,2048,2048]{2,1,0}, f32[16,256,256]{2,1,0}) tuple(c0, cp1d, c1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.flexible_scheduling_annotation_scheduling = true;
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Check that the original sequence order is kept in the annotation group.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1s"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c1"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1s"),
            GetIndex(new_instruction_sequence, "cp1d"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1d"),
            GetIndex(new_instruction_sequence, "cp2s"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp2s"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c0"),
            GetIndex(new_instruction_sequence, "cp2d"));
}

TEST_F(LatencyHidingSchedulerTest,
       FlexibleAggressiveSchedulingAnnotationScheduling) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
p0 = f32[16,512,2048]{2,1,0} parameter(0)
p1 = f32[8,128,128]{2,1,0} parameter(1)
p2 = f32[8,128,128]{2,1,0} parameter(2)
p3 = f32[16,2048,2048]{2,1,0} parameter(3)
cp0s = (f32[8,128,128]{2,1,0}, f32[8,128,128]{2,1,0}, u32[], u32[]) collective-permute-start(p2), source_target_pairs={{1,0},{0,3},{3,2}}
cp0d = f32[8,128,128]{2,1,0} collective-permute-done(cp0s)
c0 = f32[16,2048,2048]{2,1,0} convolution(p0, p0),
window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb, frontend_attributes={_scheduling_group_id="0"}
c1 = f32[16,2048,2048]{2,1,0} convolution(p3, p3),
window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
cp1s = (f32[8,128,128]{2,1,0}, f32[8,128,128]{2,1,0}, u32[], u32[]) collective-permute-start(cp0d), source_target_pairs={{1,0},{0,3},{3,2}}, frontend_attributes={_scheduling_group_id="0"}
cp1d = f32[8,128,128]{2,1,0} collective-permute-done(cp1s), frontend_attributes={_scheduling_group_id="0"}
ROOT tuple.2 = (f32[16,2048,2048]{2,1,0}, f32[8,128,128]{2,1,0}, f32[16,2048,2048]{2,1,0}) tuple(c0, cp1d, c1)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.flexible_scheduling_annotation_scheduling = true;
  sched_config.aggressive_flexible_annotation_scheduling = true;
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<TestLatencyEstimator>()));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }

  // Check that the original sequence order is kept in the annotation group.
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1s"),
            GetIndex(new_instruction_sequence, "c1"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c1"),
            GetIndex(new_instruction_sequence, "c0"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "cp1s"),
            GetIndex(new_instruction_sequence, "cp1d"));
  EXPECT_LT(GetIndex(new_instruction_sequence, "c0"),
            GetIndex(new_instruction_sequence, "cp1d"));
}

TEST_F(LatencyHidingSchedulerTest, SyncAllGatherResource) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = bf16[4]{0} parameter(0)
  all-gather.2 = bf16[8]{0} all-gather(p0), replica_groups={{0,1},{2,3}}, dimensions={0}, channel_id=2
  all-gather-start.1 = (bf16[4]{0}, bf16[8]{0}) all-gather-start(p0), replica_groups={{0,1},{2,3}}, dimensions={0}
  all-gather-done.1 = bf16[8]{0} all-gather-done(all-gather-start.1)
  ROOT tuple.2 = (bf16[8]{0}, bf16[8]{0}) tuple(all-gather-done.1, all-gather.2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.track_sync_op_resource_usage = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<ApproximateLatencyEstimator>(),
                         /*async_tracker=*/nullptr,
                         /*legalizer_config=*/nullptr,
                         /*skip_async_collective_creator=*/true));
  EXPECT_TRUE(hlo_module->has_entry_computation());
  VLOG(1) << "module after: ";
  XLA_VLOG_LINES(1, hlo_module->ToString());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  // Check that the sync AG does not overlap with the async AG due to resource
  // constraint of 1 for kAllGather
  auto sync_ag_index = GetIndex(new_instruction_sequence, "all-gather.2");
  auto async_ag_start_index =
      GetIndex(new_instruction_sequence, "all-gather-start.1");
  auto async_ag_done_index =
      GetIndex(new_instruction_sequence, "all-gather-done.1");
  EXPECT_TRUE(sync_ag_index < async_ag_start_index ||
              sync_ag_index > async_ag_done_index);
}

TEST_F(LatencyHidingSchedulerTest, SyncAllGatherResourceLimitOfTwo) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = bf16[4]{0} parameter(0)
  all-gather.2 = bf16[8]{0} all-gather(p0), replica_groups={{0,1},{2,3}}, dimensions={0}, channel_id=2
  all-gather-start.1 = (bf16[4]{0}, bf16[8]{0}) all-gather-start(p0), replica_groups={{0,1},{2,3}}, dimensions={0}
  all-gather-done.1 = bf16[8]{0} all-gather-done(all-gather-start.1)
  ROOT tuple.2 = (bf16[8]{0}, bf16[8]{0}) tuple(all-gather-done.1, all-gather.2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.track_sync_op_resource_usage = true;
  sched_config.all_gather_overlap_limit = 2;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<ApproximateLatencyEstimator>(),
                         /*async_tracker=*/nullptr,
                         /*legalizer_config=*/nullptr,
                         /*skip_async_collective_creator=*/true));
  EXPECT_TRUE(hlo_module->has_entry_computation());
  VLOG(1) << "module after: ";
  XLA_VLOG_LINES(1, hlo_module->ToString());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  // Check that the sync AG does not overlap with the async AG due to resource
  // constraint of 1 for kAllGather
  auto sync_ag_index = GetIndex(new_instruction_sequence, "all-gather.2");
  auto async_ag_start_index =
      GetIndex(new_instruction_sequence, "all-gather-start.1");
  auto async_ag_done_index =
      GetIndex(new_instruction_sequence, "all-gather-done.1");
  EXPECT_TRUE(sync_ag_index > async_ag_start_index &&
              sync_ag_index < async_ag_done_index);
}

TEST_F(LatencyHidingSchedulerTest, SyncAllGatherResourceAnnotationGroup) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = bf16[4]{0} parameter(0)
  all-gather.2 = bf16[8]{0} all-gather(p0), replica_groups={{0,1},{2,3}}, dimensions={0}, channel_id=2, frontend_attributes={_scheduling_group_id="0"}
  all-gather-start.1 = (bf16[4]{0}, bf16[8]{0}) all-gather-start(p0), replica_groups={{0,1},{2,3}}, dimensions={0}, frontend_attributes={_scheduling_group_id="0"}
  all-gather-done.1 = bf16[8]{0} all-gather-done(all-gather-start.1), frontend_attributes={_scheduling_group_id="0"}
  ROOT tuple.2 = (bf16[8]{0}, bf16[8]{0}) tuple(all-gather-done.1, all-gather.2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.track_sync_op_resource_usage = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<ApproximateLatencyEstimator>(),
                         /*async_tracker=*/nullptr,
                         /*legalizer_config=*/nullptr,
                         /*skip_async_collective_creator=*/true));
  EXPECT_TRUE(hlo_module->has_entry_computation());
  VLOG(1) << "module after: ";
  XLA_VLOG_LINES(1, hlo_module->ToString());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  // Check that the sync AG does not overlap with the async AG due to resource
  // constraint of 1 for kAllGather
  auto sync_ag_index = GetIndex(new_instruction_sequence, "all-gather.2");
  auto async_ag_start_index =
      GetIndex(new_instruction_sequence, "all-gather-start.1");
  auto async_ag_done_index =
      GetIndex(new_instruction_sequence, "all-gather-done.1");
  EXPECT_TRUE(sync_ag_index < async_ag_start_index ||
              sync_ag_index > async_ag_done_index);
}

TEST_F(LatencyHidingSchedulerTest,
       SyncAllGatherResourceLimitOfTwoAnnotationGroup) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = bf16[4]{0} parameter(0)
  all-gather.2 = bf16[8]{0} all-gather(p0), replica_groups={{0,1},{2,3}}, dimensions={0}, channel_id=2, frontend_attributes={_scheduling_group_id="0"}
  all-gather-start.1 = (bf16[4]{0}, bf16[8]{0}) all-gather-start(p0), replica_groups={{0,1},{2,3}}, dimensions={0}, frontend_attributes={_scheduling_group_id="0"}
  all-gather-done.1 = bf16[8]{0} all-gather-done(all-gather-start.1), frontend_attributes={_scheduling_group_id="0"}
  ROOT tuple.2 = (bf16[8]{0}, bf16[8]{0}) tuple(all-gather-done.1, all-gather.2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.track_sync_op_resource_usage = true;
  sched_config.all_gather_overlap_limit = 2;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                         std::make_unique<ApproximateLatencyEstimator>(),
                         /*async_tracker=*/nullptr,
                         /*legalizer_config=*/nullptr,
                         /*skip_async_collective_creator=*/true));
  EXPECT_TRUE(hlo_module->has_entry_computation());
  VLOG(1) << "module after: ";
  XLA_VLOG_LINES(1, hlo_module->ToString());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  // Check that the sync AG does not overlap with the async AG due to resource
  // constraint of 1 for kAllGather
  auto sync_ag_index = GetIndex(new_instruction_sequence, "all-gather.2");
  auto async_ag_start_index =
      GetIndex(new_instruction_sequence, "all-gather-start.1");
  auto async_ag_done_index =
      GetIndex(new_instruction_sequence, "all-gather-done.1");
  EXPECT_TRUE(sync_ag_index > async_ag_start_index &&
              sync_ag_index < async_ag_done_index);
}

TEST_F(LatencyHidingSchedulerTest, HostOffloadComputationsWithoutSchedule) {
  // Test that the scheduler handles host computations that don't have
  // schedules. This can happen with compute offload where host computations
  // execute separately on the host CPU and don't need device scheduling.
  absl::string_view hlo_string = R"(
HloModule test_module, is_scheduled=true, entry_computation_layout={(f32[61,163]{1,0})->f32[61,163]{1,0}}

%host_computation (param: f32[61,163]) -> f32[61,163] {
  %param = f32[61,163]{1,0} parameter(0)
  %c2 = f32[] constant(2)
  %broadcast = f32[61,163]{1,0} broadcast(%c2), dimensions={}
  ROOT %mul = f32[61,163]{1,0} multiply(%param, %broadcast)
}, execution_thread="host"

%host_async (param: f32[61,163]) -> f32[61,163] {
  %param = f32[61,163]{1,0} parameter(0)
  ROOT %host_execute = f32[61,163]{1,0} custom-call(%param), custom_call_target="HostExecute", called_computations={%host_computation}
}, execution_thread="host"

%device_mul (param: f32[61,163]) -> f32[61,163] {
  %param = f32[61,163]{1,0} parameter(0)
  %c3 = f32[] constant(3)
  %broadcast = f32[61,163]{1,0} broadcast(%c3), dimensions={}
  ROOT %mul = f32[61,163]{1,0} multiply(%param, %broadcast)
}

ENTRY %main (x: f32[61,163]) -> f32[61,163] {
  %x = f32[61,163]{1,0} parameter(0)
  %async_start = ((f32[61,163]{1,0}), f32[61,163]{1,0}, u32[]) async-start(%x), async_execution_thread="host", calls=%host_async
  %async_done = f32[61,163]{1,0} async-done(%async_start)
  ROOT %mul_fusion = f32[61,163]{1,0} fusion(%async_done), kind=kLoop, calls=%device_mul
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));

  // Verify the entry computation has a schedule (precondition).
  EXPECT_TRUE(hlo_module->has_schedule());
  EXPECT_TRUE(hlo_module->schedule().is_computation_scheduled(
      hlo_module->entry_computation()));

  // Remove schedules from host computations to simulate compute offload
  // scenario. When parsing HLO with is_scheduled=true, all computations get
  // schedules, but host computations execute separately and don't have device
  // schedules.
  for (HloComputation* computation : hlo_module->computations()) {
    if (computation->execution_thread() == "host" &&
        computation != hlo_module->entry_computation()) {
      if (hlo_module->schedule().is_computation_scheduled(computation)) {
        hlo_module->schedule().remove_computation(computation);
      }
      EXPECT_FALSE(
          hlo_module->schedule().is_computation_scheduled(computation));
    }
  }

  // Run the scheduler - it should not crash when encountering unscheduled host
  // computations. This tests the fix for BufferInfoTracker and
  // ModulePressureState accessing schedules for unscheduled host computations.
  EXPECT_OK(RunScheduler(hlo_module.get()));

  // Verify the module still has a valid schedule after scheduling
  // (postcondition).
  EXPECT_TRUE(hlo_module->has_schedule());
  EXPECT_TRUE(hlo_module->schedule().is_computation_scheduled(
      hlo_module->entry_computation()));
}

TEST_F(LatencyHidingSchedulerTest, AllGatherAsyncSimpleTopDownScheduling) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true


ENTRY %module {
  %constant.19 = u32[] constant(0)
  %replica_id = u32[]{:T(128)} replica-id()
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %color_operand.1 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(
    f32[]{:T(128)} %convert), dimensions={}
  %ag-start = (f32[8,256,256], f32[16,256,256]) all-gather-start(
    f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0},
    metadata={op_type="AllGather" op_name="ag0"}
  %ag-done = f32[16,256,256] all-gather-done(
    (f32[8,256,256], f32[16,256,256]) %ag-start),
    metadata={op_type="AllGather" op_name="ag0"}
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[16,256,256]{2,1,0} parameter(2)
  p3 = f32[16,256,256]{2,1,0} parameter(3)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT a2 = f32[16,256,256]{2,1,0} add(%ag-done, c0)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  auto sched_config = GetDefaultSchedConfig();
  sched_config.top_down_scheduling = true;
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  // Check that AG overlaps with c0. AG does not overlap with c1 because c0's
  // latency (5000 cycles) is enough to cover AG's latency.
  auto ag_start_index = GetIndex(new_instruction_sequence, "ag-start");
  auto c0_index = GetIndex(new_instruction_sequence, "c0");
  auto ag_done_index = GetIndex(new_instruction_sequence, "ag-done");
  EXPECT_TRUE(c0_index > ag_start_index && ag_done_index > c0_index);
}

TEST_F(LatencyHidingSchedulerTest, AllGatherAsyncHeightTopDownScheduling) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY %module {
  %constant.19 = u32[] constant(0)
  %replica_id = u32[]{:T(128)} replica-id()
  %convert = f32[]{:T(128)} convert(u32[]{:T(128)} %replica_id)
  %color_operand.1 = f32[8,256,256]{2,1,0:T(8,128)} broadcast(
    f32[]{:T(128)} %convert), dimensions={}
  %ag-start = (f32[8,256,256], f32[16,256,256]) all-gather-start(
    f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0}
  %ag-done = f32[16,256,256] all-gather-done(
    (f32[8,256,256], f32[16,256,256]) %ag-start)
  %ag-start.1 = (f32[8,256,256], f32[16,256,256]) all-gather-start(
    f32[8,256,256] %color_operand.1), replica_groups={{0,1}}, dimensions={0}
  %ag-done.1 = f32[16,256,256] all-gather-done(
    (f32[8,256,256], f32[16,256,256]) %ag-start.1)
  %ag-start.2 = (f32[16,256,256], f32[32,256,256]) all-gather-start(
    f32[16,256,256] %ag-done.1), replica_groups={{0,1}}, dimensions={0}
  %ag-done.2 = f32[32,256,256] all-gather-done(
    (f32[16,256,256], f32[32,256,256]) %ag-start.2)
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[16,256,256]{2,1,0} parameter(2)
  p3 = f32[16,256,256]{2,1,0} parameter(3)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  a2 = f32[16,256,256]{2,1,0} add(%ag-done, c0)
  ROOT tuple = (f32[16,256,256], f32[32,256,256]) tuple(a2, ag-done.2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  HloComputation* entry_computation = hlo_module->entry_computation();
  std::vector<HloInstruction*> original_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  auto sched_config = GetDefaultSchedConfig();
  sched_config.top_down_scheduling = true;
  sched_config.aggressive_scheduling_policies = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(entry_computation).instructions();

  if (VLOG_IS_ON(1)) {
    for (auto* new_i : new_instruction_sequence) {
      VLOG(1) << new_i->ToString();
    }
  }
  // Check that AG1 overlaps with c0 (because of its async height). Then AG will
  // overlap with c1.
  auto ag_start1_index = GetIndex(new_instruction_sequence, "ag-start.1");
  auto c0_index = GetIndex(new_instruction_sequence, "c0");
  auto ag_done1_index = GetIndex(new_instruction_sequence, "ag-done.1");
  EXPECT_TRUE(c0_index > ag_start1_index && ag_done1_index > c0_index);
  auto ag_start_index = GetIndex(new_instruction_sequence, "ag-start");
  auto c1_index = GetIndex(new_instruction_sequence, "c1");
  auto ag_done_index = GetIndex(new_instruction_sequence, "ag-done");
  EXPECT_TRUE(c1_index > ag_start_index && ag_done_index > c1_index);
}

TEST_F(LatencyHidingSchedulerTest, ScheduleRecvAfterWhileInTopDownScheduling) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

while_cond {
  param = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, pred[]) parameter(0)
  ROOT gte = pred[] get-tuple-element(param), index=2
}

while_body {
  param = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, pred[]) parameter(0)
  gte0 = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} get-tuple-element(param), index=0
  gte1 = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} get-tuple-element(param), index=1
  add.0 = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} add(gte0, gte1)
  gte2 = pred[] get-tuple-element(param), index=2
  ROOT tuple = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, pred[]) tuple(add.0, gte1, gte2)
}

ENTRY %entry {
  p0 = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} parameter(0)
  p1 = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} parameter(1)
  after-all = token[] after-all()
  recv = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, u32[], token[]) recv(after-all), channel_id=1247
  p2 = pred[] parameter(2)
  tuple = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, pred[]) tuple(p0, p1, p2)
  while = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, pred[]) while(tuple), condition=while_cond, body=while_body
  gte = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} get-tuple-element(while), index=0
  send = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, u32[], token[]) send(gte, after-all), channel_id=1246
  send-done = token[] send-done(send), channel_id=1246
  recv-done = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, token[]) recv-done(recv), channel_id=1247, control-predecessors={send-done, send}
  ROOT gte0 = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} get-tuple-element(while), index=0
}
)";
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  HloSchedule& module_schedule = hlo_module->schedule();
  EXPECT_TRUE(hlo_module->has_entry_computation());
  auto sched_config = GetDefaultSchedConfig();
  sched_config.top_down_scheduling = true;
  sched_config.aggressive_scheduling_policies = true;
  sched_config.schedule_send_recvs = true;
  EXPECT_OK(RunScheduler(hlo_module.get(), sched_config));
  EXPECT_TRUE(hlo_module->has_entry_computation());

  std::vector<HloInstruction*> new_instruction_sequence =
      module_schedule.sequence(hlo_module->entry_computation()).instructions();
  // Check that 'recv' is scheduled after 'while'.
  EXPECT_GT(GetIndex(new_instruction_sequence, "recv"),
            GetIndex(new_instruction_sequence, "while"));
  VLOG(1) << "New instruction sequence:";
  for (auto* instruction : new_instruction_sequence) {
    VLOG(1) << instruction->ToString();
  }
}

TEST_F(LatencyHidingSchedulerTest,
       MemoryPressureTrackingWithChainedCallsNegate) {
  absl::string_view hlo_string = R"(
HloModule memory_pressure_test_negate, is_scheduled=true

called_computation_1 {
  param = (f32[1024], f32[1024]) parameter(0)
  gte0 = f32[1024] get-tuple-element(param), index=0
  gte1 = f32[1024] get-tuple-element(param), index=1
  neg0 = f32[1024] negate(gte0)
  neg1 = f32[1024] negate(gte1)
  ROOT t = (f32[1024], f32[1024]) tuple(neg0, neg1)
}

called_computation_2 {
  param = (f32[1024], f32[1024]) parameter(0)
  gte0 = f32[1024] get-tuple-element(param), index=0
  gte1 = f32[1024] get-tuple-element(param), index=1
  neg0 = f32[1024] negate(gte0)
  neg1 = f32[1024] negate(gte1)
  ROOT t = (f32[1024], f32[1024]) tuple(neg0, neg1)
}

called_computation_3 {
  param = (f32[1024], f32[1024]) parameter(0)
  gte0 = f32[1024] get-tuple-element(param), index=0
  gte1 = f32[1024] get-tuple-element(param), index=1
  neg0 = f32[1024] negate(gte0)
  neg1 = f32[1024] negate(gte1)
  ROOT t = (f32[1024], f32[1024]) tuple(neg0, neg1)
}

ENTRY main {
  p0 = (f32[1024], f32[1024]) parameter(0)
  // Call 1
  gte_in_0 = f32[1024] get-tuple-element(p0), index=0
  gte_in_1 = f32[1024] get-tuple-element(p0), index=1
  tuple.1 = (f32[1024], f32[1024]) tuple(gte_in_0, gte_in_1)
  call.1 = (f32[1024], f32[1024]) call(tuple.1), to_apply=called_computation_1
  // Call 2
  gte_c1_0 = f32[1024] get-tuple-element(call.1), index=0
  gte_c1_1 = f32[1024] get-tuple-element(call.1), index=1
  tuple.2 = (f32[1024], f32[1024]) tuple(gte_c1_0, gte_c1_1)
  call.2 = (f32[1024], f32[1024]) call(tuple.2), to_apply=called_computation_2
  // Call 3
  gte_c2_0 = f32[1024] get-tuple-element(call.2), index=0
  gte_c2_1 = f32[1024] get-tuple-element(call.2), index=1
  tuple.3 = (f32[1024], f32[1024]) tuple(gte_c2_0, gte_c2_1)
  call.3 = (f32[1024], f32[1024]) call(tuple.3), to_apply=called_computation_3
  gte_c3_0 = f32[1024] get-tuple-element(call.3), index=0
  gte_c3_1 = f32[1024] get-tuple-element(call.3), index=1
  // Dummy async op to force scheduling
  c0 = f32[1] constant({0})
  cp = f32[1] collective-permute(c0), source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[1024], f32[1024], f32[1]) tuple(gte_c3_0, gte_c3_1, cp)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  auto sched_config = GetDefaultSchedConfig();
  sched_config.memory_limit = 40000;  // Increased limit to allow 32KB peak

  ASSERT_OK_AND_ASSIGN(auto scheduler_setup,
                       SetupScheduler(hlo_module.get(), sched_config));
  auto scheduler = std::move(scheduler_setup.first);
  auto scheduler_core = std::move(scheduler_setup.second);

  EXPECT_OK(scheduler->Run(hlo_module.get()));

  // Memory peak:
  // - Data: (f32[1024], f32[1024]) -> 8KB.
  // - Default ShapeSizeBytes double-counts: tuple pointer buffer (8KB) +
  // elements (8KB) = 16KB total per call output.
  // - At call.3, B3 (16KB) and B2 (16KB) are live simultaneously (B3 elements
  // used by root, B2 allocated by call.3).
  // - Peak = 16KB (B3) + 16KB (B2) = 32KB (32768 bytes).
  // - Dummy collective-permute (16 bytes) may overlap, resulting in max 32784
  // bytes.
  EXPECT_LE(scheduler_core->GetMemoryPeak(), 32784);
}

TEST_F(LatencyHidingSchedulerTest, MemoryPressureTrackingWithDeepChainedCalls) {
  absl::string_view hlo_string = R"(
HloModule deep_chained_calls, is_scheduled=true

comp_15 {
  p15 = f32[100]{0} parameter(0)
  ROOT neg15 = f32[100]{0} negate(p15)
}
comp_14 {
  p14 = f32[100]{0} parameter(0)
  c14_1 = f32[100]{0} call(p14), to_apply=comp_15
  c14_2 = f32[100]{0} call(p14), to_apply=comp_15
  ROOT add14 = f32[100]{0} add(c14_1, c14_2)
}
comp_13 {
  p13 = f32[100]{0} parameter(0)
  c13_1 = f32[100]{0} call(p13), to_apply=comp_14
  c13_2 = f32[100]{0} call(p13), to_apply=comp_14
  ROOT add13 = f32[100]{0} add(c13_1, c13_2)
}
comp_12 {
  p12 = f32[100]{0} parameter(0)
  c12_1 = f32[100]{0} call(p12), to_apply=comp_13
  c12_2 = f32[100]{0} call(p12), to_apply=comp_13
  ROOT add12 = f32[100]{0} add(c12_1, c12_2)
}
comp_11 {
  p11 = f32[100]{0} parameter(0)
  c11_1 = f32[100]{0} call(p11), to_apply=comp_12
  c11_2 = f32[100]{0} call(p11), to_apply=comp_12
  ROOT add11 = f32[100]{0} add(c11_1, c11_2)
}
comp_10 {
  p10 = f32[100]{0} parameter(0)
  c10_1 = f32[100]{0} call(p10), to_apply=comp_11
  c10_2 = f32[100]{0} call(p10), to_apply=comp_11
  ROOT add10 = f32[100]{0} add(c10_1, c10_2)
}
comp_9 {
  p9 = f32[100]{0} parameter(0)
  c9_1 = f32[100]{0} call(p9), to_apply=comp_10
  c9_2 = f32[100]{0} call(p9), to_apply=comp_10
  ROOT add9 = f32[100]{0} add(c9_1, c9_2)
}
comp_8 {
  p8 = f32[100]{0} parameter(0)
  c8_1 = f32[100]{0} call(p8), to_apply=comp_9
  c8_2 = f32[100]{0} call(p8), to_apply=comp_9
  ROOT add8 = f32[100]{0} add(c8_1, c8_2)
}
comp_7 {
  p7 = f32[100]{0} parameter(0)
  c7_1 = f32[100]{0} call(p7), to_apply=comp_8
  c7_2 = f32[100]{0} call(p7), to_apply=comp_8
  ROOT add7 = f32[100]{0} add(c7_1, c7_2)
}
comp_6 {
  p6 = f32[100]{0} parameter(0)
  c6_1 = f32[100]{0} call(p6), to_apply=comp_7
  c6_2 = f32[100]{0} call(p6), to_apply=comp_7
  ROOT add6 = f32[100]{0} add(c6_1, c6_2)
}
comp_5 {
  p5 = f32[100]{0} parameter(0)
  c5_1 = f32[100]{0} call(p5), to_apply=comp_6
  c5_2 = f32[100]{0} call(p5), to_apply=comp_6
  ROOT add5 = f32[100]{0} add(c5_1, c5_2)
}
comp_4 {
  p4 = f32[100]{0} parameter(0)
  c4_1 = f32[100]{0} call(p4), to_apply=comp_5
  c4_2 = f32[100]{0} call(p4), to_apply=comp_5
  ROOT add4 = f32[100]{0} add(c4_1, c4_2)
}
comp_3 {
  p3 = f32[100]{0} parameter(0)
  c3_1 = f32[100]{0} call(p3), to_apply=comp_4
  c3_2 = f32[100]{0} call(p3), to_apply=comp_4
  ROOT add3 = f32[100]{0} add(c3_1, c3_2)
}
comp_2 {
  p2 = f32[100]{0} parameter(0)
  c2_1 = f32[100]{0} call(p2), to_apply=comp_3
  c2_2 = f32[100]{0} call(p2), to_apply=comp_3
  ROOT add2 = f32[100]{0} add(c2_1, c2_2)
}
comp_1 {
  p1 = f32[100]{0} parameter(0)
  c1_1 = f32[100]{0} call(p1), to_apply=comp_2
  c1_2 = f32[100]{0} call(p1), to_apply=comp_2
  ROOT add1 = f32[100]{0} add(c1_1, c1_2)
}

ENTRY main {
  p0 = f32[100]{0} parameter(0)
  call.1 = f32[100]{0} call(p0), to_apply=comp_1
  // Dummy async op to force scheduling
  c0 = f32[1] constant({0})
  cp = f32[1] collective-permute(c0), source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[100], f32[1]) tuple(call.1, cp)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  auto sched_config = GetDefaultSchedConfig();
  sched_config.memory_limit = 100000;

  ASSERT_OK_AND_ASSIGN(auto scheduler_setup,
                       SetupScheduler(hlo_module.get(), sched_config));
  auto scheduler = std::move(scheduler_setup.first);

  // Reaching here compiles instantly due to visited-set pruning, preventing
  // O(2^15) hang.
  EXPECT_OK(scheduler->Run(hlo_module.get()));
}

TEST_F(LatencyHidingSchedulerTest,
       MemoryPressureTrackingWithFusedChainedCalls) {
  absl::string_view hlo_string = R"(
HloModule memory_pressure_test_fused, is_scheduled=true

fused_callee_1 {
  fp0 = f32[1024] parameter(0)
  fp1 = f32[1024] parameter(1)
  fneg0 = f32[1024] negate(fp0)
  fneg1 = f32[1024] negate(fp1)
  ROOT ft = (f32[1024], f32[1024]) tuple(fneg0, fneg1)
}

called_computation_1 {
  param = (f32[1024], f32[1024]) parameter(0)
  gte0 = f32[1024] get-tuple-element(param), index=0
  gte1 = f32[1024] get-tuple-element(param), index=1
  // Fusion inside callee!
  fusion = (f32[1024], f32[1024]) fusion(gte0, gte1), kind=kLoop, calls=fused_callee_1
  gte_f0 = f32[1024] get-tuple-element(fusion), index=0
  gte_f1 = f32[1024] get-tuple-element(fusion), index=1
  ROOT t = (f32[1024], f32[1024]) tuple(gte_f0, gte_f1)
}

fused_callee_2 {
  fp0 = f32[1024] parameter(0)
  fp1 = f32[1024] parameter(1)
  fneg0 = f32[1024] negate(fp0)
  fneg1 = f32[1024] negate(fp1)
  ROOT ft = (f32[1024], f32[1024]) tuple(fneg0, fneg1)
}

called_computation_2 {
  param = (f32[1024], f32[1024]) parameter(0)
  gte0 = f32[1024] get-tuple-element(param), index=0
  gte1 = f32[1024] get-tuple-element(param), index=1
  // Fusion inside callee!
  fusion = (f32[1024], f32[1024]) fusion(gte0, gte1), kind=kLoop, calls=fused_callee_2
  gte_f0 = f32[1024] get-tuple-element(fusion), index=0
  gte_f1 = f32[1024] get-tuple-element(fusion), index=1
  ROOT t = (f32[1024], f32[1024]) tuple(gte_f0, gte_f1)
}

fused_main {
  mp0 = f32[1] parameter(0)
  ROOT mneg = f32[1] negate(mp0)
}

ENTRY main {
  p0 = (f32[1024], f32[1024]) parameter(0)
  // Call 1
  gte_in_0 = f32[1024] get-tuple-element(p0), index=0
  gte_in_1 = f32[1024] get-tuple-element(p0), index=1
  tuple.1 = (f32[1024], f32[1024]) tuple(gte_in_0, gte_in_1)
  call.1 = (f32[1024], f32[1024]) call(tuple.1), to_apply=called_computation_1
  // Call 2
  gte_c1_0 = f32[1024] get-tuple-element(call.1), index=0
  gte_c1_1 = f32[1024] get-tuple-element(call.1), index=1
  tuple.2 = (f32[1024], f32[1024]) tuple(gte_c1_0, gte_c1_1)
  call.2 = (f32[1024], f32[1024]) call(tuple.2), to_apply=called_computation_2
  gte_c2_0 = f32[1024] get-tuple-element(call.2), index=0
  gte_c2_1 = f32[1024] get-tuple-element(call.2), index=1
  // Dummy async op with fusion inside main!
  c0 = f32[1] constant({0})
  fusion_main = f32[1] fusion(c0), kind=kLoop, calls=fused_main
  cp = f32[1] collective-permute(fusion_main), source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[1024], f32[1024], f32[1]) tuple(gte_c2_0, gte_c2_1, cp)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  auto sched_config = GetDefaultSchedConfig();
  sched_config.memory_limit = 40000;

  ASSERT_OK_AND_ASSIGN(auto scheduler_setup,
                       SetupScheduler(hlo_module.get(), sched_config));
  auto scheduler = std::move(scheduler_setup.first);
  auto scheduler_core = std::move(scheduler_setup.second);

  EXPECT_OK(scheduler->Run(hlo_module.get()));

  // Fusions are skipped in called computations transitively and successfully
  // scheduled!
  EXPECT_LE(scheduler_core->GetMemoryPeak(), 32784);
}

TEST_F(LatencyHidingSchedulerTest, MemoryPressureTrackingWithAsyncCollective) {
  absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT add = f32[] add(a, b)
}

async_computation {
  p = f32[1024] parameter(0)
  ROOT ar = f32[1024] all-reduce(p), to_apply=sum
}

ENTRY entry {
  p0 = f32[1024] parameter(0)
  all-reduce.start = ((f32[1024]), f32[1024], u32[]) async-start(p0), calls=async_computation
  c0 = f32[1024] negate(p0)
  c1 = f32[1024] negate(c0)
  all-reduce.done = f32[1024] async-done(all-reduce.start), calls=async_computation
  ROOT root = f32[1024] add(c1, all-reduce.done)
}
)";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));
  auto sched_config = GetDefaultSchedConfig();
  sched_config.memory_limit = 20000;

  ASSERT_OK_AND_ASSIGN(auto scheduler_setup,
                       SetupScheduler(hlo_module.get(), sched_config));
  auto scheduler = std::move(scheduler_setup.first);
  auto scheduler_core = std::move(scheduler_setup.second);

  EXPECT_OK(scheduler->Run(hlo_module.get()));
  // Peak memory at all-reduce.done for bottom-up scheduling:
  // - all-reduce.start output are composed of 4 buffers:
  //   1. all-reduce.start output tuple (size 8196) (tuple)
  //   2. all-reduce.start nested input tuple (size 4096) (excluding input
  //   buffer due to parameter passing)
  //   3. all-reduce.start collective result  (size 4096)
  //   4. all-reduce.start state (size 4)
  //   Total Async Live = 16396 bytes.
  // - 1 intermediate buffer is live at peak:
  //   c1 output, size 4096.
  // - 8 bytes of tuple pointer overhead.
  // Total Peak = 16396 + 4096 + 8 = 20496 bytes.
  //
  EXPECT_EQ(scheduler_core->GetMemoryPeak(), 20496);
}

class LatencyHidingSchedulerBenchmark : public LatencyHidingSchedulerTest {
 public:
  void TestBody() override {}
};

class BMHelper : public HloHardwareIndependentTestBase {
 public:
  void TestBody() override {}
  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> ParseForBM(
      absl::string_view hlo, const HloModuleConfig& config) {
    return ParseAndReturnVerifiedModule(hlo, config);
  }
};

static void BM_FindAndExtractBestNodeAvailable(
    ::testing::benchmark::State& state) {
  // This benchmark takes a parameter, and we make an HLO graph with
  // approximately this many independent instructions that are all
  // schedulable simultaneously.  This exercises the scheduling code
  // with a large number of candidates in the ready set, which is not
  // uncommon when compiling large Hlo programs.
  std::string hlo = R"(
    HloModule serial_collective_permute_test, is_scheduled=true
    ENTRY after_optimizations_test {
    %parameter.1 = bf16[8]{0} parameter(0)
    after-all = token[] after-all()
    send = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, u32[], token[]) send(%parameter.1, after-all), channel_id=1246
    recv = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, u32[], token[]) recv(after-all), channel_id=1247
    recv-done = (bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)}, token[]) recv-done(recv), channel_id=1247
    get-tuple-element = bf16[1,1,4096,1344]{2,3,1,0:T(8,128)(2,1)} get-tuple-element(recv-done), index=0
    send-done = token[] send-done(send), channel_id=1246, control-predecessors={recv-done}
)";
  for (int i = 0; i < state.range(0); i++) {
    absl::StrAppend(&hlo, "%add.", i + 2,
                    " = bf16[8]{0} add(%parameter.1, %parameter.1)\n");
  }
  hlo +=
      "ROOT %collective-permute.1 = bf16[8]{0} collective-permute(bf16[8]{0} "
      "parameter.1), source_target_pairs={{0,1},{1,2},{2,3}}, channel_id=1\n";
  hlo += "}\n";

  const int replica_count = 1;
  const int num_partitions = 1;

  auto debug_options = GetDebugOptionsFromFlags();
  // TODO(b/38354253): Change tests to use Parameters instead of Constants.
  debug_options.add_xla_disable_hlo_passes("constant_folding");
  debug_options.set_xla_hlo_evaluator_use_fast_path(true);
  debug_options.set_xla_cpu_emitter_verification_level(1);

  DeviceAssignment device_assignment(replica_count, num_partitions);
  device_assignment.FillIota(0);

  HloModuleConfig config;
  config.set_debug_options(debug_options);
  config.set_replica_count(replica_count);
  config.set_num_partitions(num_partitions);
  std::unique_ptr<DeviceAssignment> default_device_assignment =
      std::make_unique<DeviceAssignment>(device_assignment);
  config.set_static_device_assignment(*default_device_assignment);
  LOG_FIRST_N(INFO, 1) << "sizeof(HloGraphNode) " << sizeof(HloGraphNode)
                       << " sizeof(HloEdge) " << sizeof(HloEdge);

  BMHelper bm;
  ASSERT_OK_AND_ASSIGN(auto hlo_module, bm.ParseForBM(hlo, config));
  EXPECT_TRUE(hlo_module->has_entry_computation());
  for (auto s : state) {
    auto sched_config = GetDefaultSchedConfig();
    sched_config.flexible_scheduling_annotation_scheduling = true;
    sched_config.aggressive_scheduling_policies = true;
    EXPECT_OK(RunScheduler(hlo_module.get(), sched_config,
                           std::make_unique<TestLatencyEstimator>()));
    EXPECT_TRUE(hlo_module->has_entry_computation());
  }
}
BENCHMARK(BM_FindAndExtractBestNodeAvailable)
    ->Arg(1)
    ->Arg(100)
    ->Arg(1000)
    ->Arg(10000)
    ->Arg(40000);

TEST_F(LatencyHidingSchedulerTest, NopBypassPreferenceInteraction) {
  absl::string_view hlo_string = R"(
    HloModule TestModule, is_scheduled=true

    ENTRY entry {
      p = f32[8] parameter(0)
      ag-start = (f32[8], f32[16]) all-gather-start(p), replica_groups={{0,1}}, dimensions={0}
      ag-done = f32[16] all-gather-done(ag-start)
      negate.0 = f32[8] negate(p)
      bitcast.0 = f32[8] bitcast(p)
      add1 = f32[8] add(bitcast.0, negate.0)
      slice = f32[8] slice(ag-done), slice={[0:8]}
      ROOT r = f32[8] add(add1, slice)
    }
  )";

  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(hlo_string));

  auto graph_processing_hook = [](HloScheduleGraph* graph) {
    HloGraphNode* n_node = nullptr;
    HloGraphNode* a_node = nullptr;
    for (const HloInstruction* instr : graph->GetOriginalInstrList()) {
      if (instr->name() == "bitcast.0") {
        n_node = graph->GetNodePtr(instr);
      } else if (instr->name() == "negate.0") {
        a_node = graph->GetNodePtr(instr);
      }
    }
    EXPECT_NE(n_node, nullptr);
    EXPECT_NE(a_node, nullptr);
    n_node->SetPreference(-2.0);
    a_node->SetPreference(-1.0);
    return absl::OkStatus();
  };

  SchedulerConfig sched_config = GetDefaultSchedConfig();
  std::unique_ptr<LatencyEstimator> latency_estimator =
      std::make_unique<ApproximateLatencyEstimator>();
  auto async_tracker = std::make_unique<AsyncTracker>(sched_config);
  AliasInfo alias_info;
  HloCostAnalysis::ShapeSizeFunction shape_size_bytes = ShapeSizeBytes;

  std::shared_ptr<const SchedulingContext> scheduling_context =
      std::make_shared<const SchedulingContext>(
          hlo_module.get(), std::move(latency_estimator),
          std::move(async_tracker), &alias_info, shape_size_bytes);

  auto scheduler_core =
      std::make_unique<DefaultSchedulerCore>(scheduling_context, sched_config);
  ASSERT_OK(scheduler_core->SetGraphProcessingHook(graph_processing_hook));

  ASSERT_OK_AND_ASSIGN(
      bool changed,
      LatencyHidingScheduler(scheduling_context, std::move(scheduler_core))
          .Run(hlo_module.get()));
  EXPECT_TRUE(changed);

  EXPECT_TRUE(hlo_module->has_schedule());
  const HloInstructionSequence& sequence =
      hlo_module->schedule().sequence(hlo_module->entry_computation());

  int n_pos = GetIndex(sequence.instructions(), "bitcast.0");
  int a_pos = GetIndex(sequence.instructions(), "negate.0");

  EXPECT_LT(n_pos, a_pos)
      << "Expected bitcast.0 to be scheduled before negate.0";
}

TEST_F(LatencyHidingSchedulerTest, NoOOMWithManyComputationsAndBuffers) {
  // Verifies that the memory tracking in LatencyHidingScheduler does not
  // cause host OOM for a model with a large number of computations  and a large
  // number of global buffers.
  auto hlo_module = std::make_unique<VerifiedHloModule>(
      "memory_explosion_module", GetModuleConfigForTest(),
      /*verifier_layout_sensitive=*/false,
      /*allow_mixed_precision_in_hlo_verifier=*/true, ShapeSizeBytes);

  const Shape scalar_shape = ShapeUtil::MakeShape(F32, {});

  // Create kNumSubComputations sub-computations. Each sub-computation contains
  // a parameter and a negate.
  static constexpr int kNumSubComputations = 40000;
  std::vector<HloComputation*> sub_computations;
  sub_computations.reserve(kNumSubComputations);
  for (int i = 0; i < kNumSubComputations; ++i) {
    HloComputation::Builder sub_builder(absl::StrCat("sub_comp_", i));
    HloInstruction* sub_param = sub_builder.AddInstruction(
        HloInstruction::CreateParameter(0, scalar_shape, "sub_param"));
    HloInstruction* sub_negate =
        sub_builder.AddInstruction(HloInstruction::CreateUnary(
            scalar_shape, HloOpcode::kNegate, sub_param));
    sub_computations.push_back(
        hlo_module->AddEmbeddedComputation(sub_builder.Build(sub_negate)));
  }

  // Create entry computation.
  HloComputation::Builder entry_builder("entry");
  HloInstruction* param = entry_builder.AddInstruction(
      HloInstruction::CreateParameter(0, scalar_shape, "param"));

  // Add a dummy custom call with force_delay to trigger the scheduler.
  HloInstruction* custom_call = entry_builder.AddInstruction(
      HloInstruction::CreateCustomCall(scalar_shape, {param}, "dummy_target"));
  custom_call->set_frontend_attribute("scheduler_hint", "force_delay");

  // Create a flat chain of kNegate instructions to create kNumBuffers global
  // values/buffers.
  static constexpr int kNumBuffers = 200000;
  HloInstruction* last_negate = custom_call;
  for (int i = 0; i < kNumBuffers; ++i) {
    last_negate = entry_builder.AddInstruction(HloInstruction::CreateUnary(
        scalar_shape, HloOpcode::kNegate, last_negate));
  }

  HloInstruction* last_call = last_negate;
  for (int i = 0; i < kNumSubComputations; ++i) {
    last_call = entry_builder.AddInstruction(HloInstruction::CreateCall(
        scalar_shape, {last_call}, sub_computations[i]));
  }

  hlo_module->AddEntryComputation(entry_builder.Build(last_call));

  // Construct and set an initial valid HloSchedule on the module.
  HloSchedule schedule(hlo_module.get());
  for (HloComputation* comp : hlo_module->computations()) {
    schedule.set_sequence(comp, comp->MakeInstructionPostOrder());
  }
  ASSERT_OK(hlo_module->set_schedule(std::move(schedule)));

  // Run the scheduler.
  SchedulerConfig sched_config = GetDefaultSchedConfig();

  absl::StatusOr<std::pair<std::unique_ptr<LatencyHidingScheduler>,
                           std::shared_ptr<SchedulerCore>>>
      scheduler_setup_or = SetupScheduler(hlo_module.get(), sched_config);
  ASSERT_OK(scheduler_setup_or.status());
  std::pair<std::unique_ptr<LatencyHidingScheduler>,
            std::shared_ptr<SchedulerCore>>
      scheduler_setup = std::move(*scheduler_setup_or);
  std::unique_ptr<LatencyHidingScheduler> scheduler =
      std::move(scheduler_setup.first);

  EXPECT_OK(scheduler->Run(hlo_module.get()));
}

TEST_F(LatencyHidingSchedulerTest, FindStartAndFindDoneHelperTest) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

async_comp {
  p = f32[8] parameter(0)
  ROOT r = f32[8] negate(p)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  token0 = token[] after-all()

  async_start = ((f32[8]), f32[8], s32[]) async-start(p0), calls=async_comp
  async_done = f32[8] async-done(async_start)

  copy_start = (f32[8], f32[8], u32[]) copy-start(p1)
  copy_done = f32[8] copy-done(copy_start)

  send = (f32[8], u32[], token[]) send(p0, token0), channel_id=1
  send_done = token[] send-done(send), channel_id=1

  recv = (f32[8], u32[], token[]) recv(token0), channel_id=2
  recv_done = (f32[8], token[]) recv-done(recv), channel_id=2

  ag_start = (f32[8], f32[16]) all-gather-start(p0), replica_groups={{0,1}}, dimensions={0}
  ag_done = f32[16] all-gather-done(ag_start)

  barrier_async_start = ((f32[8]), f32[8], s32[]) async-start(p0), calls=async_comp
  barrier_tuple = tuple(barrier_async_start)
  barrier = (((f32[8]), f32[8], s32[])) opt-barrier(barrier_tuple)
  barrier_gte = ((f32[8]), f32[8], s32[]) get-tuple-element(barrier), index=0
  barrier_async_done = f32[8] async-done(barrier_gte)

  ROOT result = (f32[8], f32[8], token[], (f32[8], token[]), f32[16], f32[8]) tuple(async_done, copy_done, send_done, recv_done, ag_done, barrier_async_done)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseHloText(hlo_string));
  HloComputation* entry = module->entry_computation();

  HloInstruction* async_start = entry->GetInstructionWithName("async_start");
  HloInstruction* async_done = entry->GetInstructionWithName("async_done");
  HloInstruction* copy_start = entry->GetInstructionWithName("copy_start");
  HloInstruction* copy_done = entry->GetInstructionWithName("copy_done");
  HloInstruction* send = entry->GetInstructionWithName("send");
  HloInstruction* send_done = entry->GetInstructionWithName("send_done");
  HloInstruction* recv = entry->GetInstructionWithName("recv");
  HloInstruction* recv_done = entry->GetInstructionWithName("recv_done");
  HloInstruction* ag_start = entry->GetInstructionWithName("ag_start");
  HloInstruction* ag_done = entry->GetInstructionWithName("ag_done");
  HloInstruction* barrier_async_start =
      entry->GetInstructionWithName("barrier_async_start");
  HloInstruction* barrier_async_done =
      entry->GetInstructionWithName("barrier_async_done");
  HloInstruction* p0 = entry->GetInstructionWithName("p0");

  // Test nullptr
  EXPECT_EQ(FindStart(static_cast<const HloInstruction*>(nullptr)), nullptr);
  EXPECT_EQ(FindStart(static_cast<HloInstruction*>(nullptr)), nullptr);
  EXPECT_EQ(FindDone(static_cast<const HloInstruction*>(nullptr)), nullptr);
  EXPECT_EQ(FindDone(static_cast<HloInstruction*>(nullptr)), nullptr);

  // Test FindStart
  EXPECT_EQ(FindStart(async_done), async_start);
  EXPECT_EQ(FindStart(copy_done), copy_start);
  EXPECT_EQ(FindStart(send_done), send);
  EXPECT_EQ(FindStart(recv_done), recv);
  EXPECT_EQ(FindStart(ag_done), ag_start);
  EXPECT_EQ(FindStart(barrier_async_done), barrier_async_start);
  EXPECT_EQ(FindStart(p0), nullptr);

  // Test const overload of FindStart
  const HloInstruction* const_async_done = async_done;
  const HloInstruction* const_copy_done = copy_done;
  const HloInstruction* const_send_done = send_done;
  const HloInstruction* const_recv_done = recv_done;
  const HloInstruction* const_ag_done = ag_done;
  const HloInstruction* const_barrier_async_done = barrier_async_done;
  EXPECT_EQ(FindStart(const_async_done), async_start);
  EXPECT_EQ(FindStart(const_copy_done), copy_start);
  EXPECT_EQ(FindStart(const_send_done), send);
  EXPECT_EQ(FindStart(const_recv_done), recv);
  EXPECT_EQ(FindStart(const_ag_done), ag_start);
  EXPECT_EQ(FindStart(const_barrier_async_done), barrier_async_start);

  // Test FindDone
  EXPECT_EQ(FindDone(async_start), async_done);
  EXPECT_EQ(FindDone(copy_start), copy_done);
  EXPECT_EQ(FindDone(send), send_done);
  EXPECT_EQ(FindDone(recv), recv_done);
  EXPECT_EQ(FindDone(ag_start), ag_done);
  EXPECT_EQ(FindDone(barrier_async_start), barrier_async_done);
  EXPECT_EQ(FindDone(p0), nullptr);

  // Test const overload of FindDone
  const HloInstruction* const_async_start = async_start;
  const HloInstruction* const_copy_start = copy_start;
  const HloInstruction* const_send = send;
  const HloInstruction* const_recv = recv;
  const HloInstruction* const_ag_start = ag_start;
  const HloInstruction* const_barrier_async_start = barrier_async_start;
  EXPECT_EQ(FindDone(const_async_start), async_done);
  EXPECT_EQ(FindDone(const_copy_start), copy_done);
  EXPECT_EQ(FindDone(const_send), send_done);
  EXPECT_EQ(FindDone(const_recv), recv_done);
  EXPECT_EQ(FindDone(const_ag_start), ag_done);
  EXPECT_EQ(FindDone(const_barrier_async_start), barrier_async_done);
}

TEST_F(LatencyHidingSchedulerTest, FindStartPipelinedWhileLoopTest) {
  constexpr absl::string_view hlo_string = R"(
HloModule module

async_comp {
  p = f32[8] parameter(0)
  ROOT r = f32[8] negate(p)
}

while_cond {
  state = (s32[], ((f32[8]), f32[8], s32[])) parameter(0)
  iter = s32[] get-tuple-element(state), index=0
  limit = s32[] constant(4)
  ROOT cmp = pred[] compare(iter, limit), direction=LT
}

while_body {
  state = (s32[], ((f32[8]), f32[8], s32[])) parameter(0)
  iter = s32[] get-tuple-element(state), index=0
  c1 = s32[] constant(1)
  next_iter = s32[] add(iter, c1)
  pipelined_ctx = ((f32[8]), f32[8], s32[]) get-tuple-element(state), index=1
  done = f32[8] async-done(pipelined_ctx), calls=async_comp
  next_start = ((f32[8]), f32[8], s32[]) async-start(done), calls=async_comp
  ROOT next_state = (s32[], ((f32[8]), f32[8], s32[])) tuple(next_iter, next_start)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  c0 = s32[] constant(0)
  prologue_start = ((f32[8]), f32[8], s32[]) async-start(p0), calls=async_comp
  init_state = (s32[], ((f32[8]), f32[8], s32[])) tuple(c0, prologue_start)
  loop = (s32[], ((f32[8]), f32[8], s32[])) while(init_state), condition=while_cond, body=while_body
  epilogue_ctx = ((f32[8]), f32[8], s32[]) get-tuple-element(loop), index=1
  ROOT epilogue_done = f32[8] async-done(epilogue_ctx), calls=async_comp
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseHloText(hlo_string));
  HloComputation* while_body = module->GetComputationWithName("while_body");
  HloInstruction* done = while_body->GetInstructionWithName("done");
  HloInstruction* pipelined_ctx =
      while_body->GetInstructionWithName("pipelined_ctx");
  // `done` consumes `pipelined_ctx` inside `while_body`, whose corresponding
  // `async-start` (`prologue_start`) is in `ENTRY main`. Because
  // LatencyHidingScheduler builds per-computation HloScheduleGraphs,
  // `FindStart(done)` must return `pipelined_ctx` within `while_body` rather
  // than crossing the loop boundary into `ENTRY main`.
  EXPECT_EQ(FindStart(done), pipelined_ctx);
}

TEST_F(LatencyHidingSchedulerTest,
       ScheduleAnnotationClearsUnscheduledNonAsyncGapNodes) {
  constexpr absl::string_view hlo_string = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[4,4]{1,0} parameter(0)
  p1 = f32[4,4]{1,0} parameter(1)

  ag1_start = (f32[4,4]{1,0}, f32[8,4]{1,0}) all-gather-start(p0), dimensions={0}, replica_groups={{0,1}}, frontend_attributes={_scheduling_group_id="1"}
  ag1_done = f32[8,4]{1,0} all-gather-done(ag1_start), frontend_attributes={_scheduling_group_id="1"}

  ag0a_start = (f32[8,4]{1,0}, f32[16,4]{1,0}) all-gather-start(ag1_done), dimensions={0}, replica_groups={{0,1}}, frontend_attributes={_scheduling_group_id="0"}
  ag0a_done = f32[16,4]{1,0} all-gather-done(ag0a_start), frontend_attributes={_scheduling_group_id="0"}
  bc = f32[1,16,4]{2,1,0} bitcast(ag0a_done)
  ag0b_start = (f32[1,16,4]{2,1,0}, f32[2,16,4]{2,1,0}) all-gather-start(bc), dimensions={0}, replica_groups={{0,1}}, frontend_attributes={_scheduling_group_id="0"}
  ag0b_done = f32[2,16,4]{2,1,0} all-gather-done(ag0b_start), frontend_attributes={_scheduling_group_id="0"}
  ag0b_user = f32[2,16,4]{2,1,0} negate(ag0b_done)

  other_start = (f32[4,4]{1,0}, f32[8,4]{1,0}) all-gather-start(p1), dimensions={0}, replica_groups={{0,1}}
  other_done = f32[8,4]{1,0} all-gather-done(other_start)

  ROOT root = (f32[2,16,4]{2,1,0}, f32[8,4]{1,0}) tuple(ag0b_user, other_done)
}
)";

  // Emulates an in-order async queue (such as SparseCore offload queuing) that
  // adds `start -> inflight_start` dependencies dynamically when an async-done
  // is scheduled.
  class InOrderQueueAsyncTracker : public AsyncTracker {
   public:
    using AsyncTracker::AsyncTracker;
    using AsyncTracker::UpdateTargetDefinedStates;

    void UpdateTargetDefinedStates(
        const HloInstruction& hlo, const HloScheduleGraph* schedule_graph,
        const LatencyEstimator* latency_estimator,
        LatencyEstimator::TimeCost current_time,
        SchedulerCore::SchedulingState* sched_state) override {
      if (IsSupportedAsyncDone(hlo)) {
        HloGraphNode& start = schedule_graph->GetNode(hlo.operand(0));
        for (HloGraphNode* inflight_start : inflight_starts_) {
          HloGraphNode::UpdateOrAddDependency(&start, inflight_start,
                                              /*latency=*/1.0);
        }
        inflight_starts_.push_back(&start);
      } else if (IsSupportedAsyncStart(hlo)) {
        auto it =
            absl::c_find(inflight_starts_, &schedule_graph->GetNode(&hlo));
        if (it != inflight_starts_.end()) {
          inflight_starts_.erase(it);
        }
      }
    }

   private:
    std::vector<HloGraphNode*> inflight_starts_;
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseHloText(hlo_string));
  SchedulerConfig sched_config = GetDefaultSchedConfig();
  sched_config.all_gather_overlap_limit = INT32_MAX;
  sched_config.parallel_collective_overlap_limit = INT32_MAX;

  auto legalizer_config =
      std::make_unique<LegalizeSchedulingAnnotations::Config>();
  legalizer_config->propagate_annotation = true;

  ASSERT_OK(RunScheduler(
      hlo_module.get(), sched_config, std::make_unique<TestLatencyEstimator>(),
      std::make_unique<InOrderQueueAsyncTracker>(sched_config),
      std::move(legalizer_config), /*skip_async_collective_creator=*/true));

  // Verify LegalizeSchedulingAnnotations propagated group "0" onto `bc`.
  const HloInstruction* bc = FindInstruction(hlo_module.get(), "bc");
  ASSERT_NE(bc, nullptr);
  EXPECT_TRUE(bc->has_frontend_attribute("_scheduling_group_id"));

  const std::vector<HloInstruction*>& seq =
      hlo_module->schedule()
          .sequence(hlo_module->entry_computation())
          .instructions();
  // `other_done` is scheduled before group 0 becomes ready, so scheduling
  // `ag0b_done` adds a dynamic queue edge requiring `other_start` to be
  // scheduled between `ag0b_done` and `ag0b_start` (leaving `ag0b_start`, `bc`,
  // `ag0a_done`, and `ag0a_start` unscheduled when group 0 exits). Group 1 is
  // then scheduled normally once those nodes drain `nodes_holding_annotations`.
  EXPECT_LT(GetIndex(seq, "ag1_start"), GetIndex(seq, "ag1_done"));
  EXPECT_LT(GetIndex(seq, "ag1_done"), GetIndex(seq, "ag0a_start"));
  EXPECT_LT(GetIndex(seq, "ag0a_start"), GetIndex(seq, "ag0a_done"));
  EXPECT_LT(GetIndex(seq, "ag0a_done"), GetIndex(seq, "bc"));
  EXPECT_LT(GetIndex(seq, "bc"), GetIndex(seq, "ag0b_start"));
  EXPECT_LT(GetIndex(seq, "ag0b_start"), GetIndex(seq, "other_start"));
  EXPECT_LT(GetIndex(seq, "other_start"), GetIndex(seq, "ag0b_done"));
  EXPECT_LT(GetIndex(seq, "ag0b_done"), GetIndex(seq, "other_done"));
}

// Topology: p0 -> fused_op (fusion callee) -> call_op (non-fusion callee) ->
//           ROOT neg_op (no callees).
// Expected: GetNodePressureInfo() reports has_non_fusion_called_computations
//           as false for neg_op and fused_op, and true for call_op.
TEST_F(LatencyHidingSchedulerTest, MemoryPressureMetadataGetNodePressureInfo) {
  constexpr absl::string_view kHlo = R"(
HloModule test, is_scheduled=true

fused_comp {
  fp0 = f32[4]{0} parameter(0)
  ROOT fneg = f32[4]{0} negate(fp0)
}

sub_comp {
  sp0 = f32[4]{0} parameter(0)
  ROOT sadd = f32[4]{0} add(sp0, sp0)
}

ENTRY main {
  p0 = f32[4]{0} parameter(0)
  fused_op = f32[4]{0} fusion(p0), kind=kLoop, calls=fused_comp
  call_op = f32[4]{0} call(fused_op), to_apply=sub_comp
  ROOT neg_op = f32[4]{0} negate(call_op)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(auto alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  BufferInfoTracker buffer_tracker(
      module.get(), alias_analysis.get(),
      [](const Shape& s) { return ShapeUtil::ByteSizeOf(s); });
  absl::flat_hash_map<const HloComputation*, MemoryPressureState>
      pressure_state_cache;
  MemoryPressureMetadata metadata(alias_analysis.get(), buffer_tracker,
                                  pressure_state_cache);
  metadata.Initialize(module->entry_computation());

  const HloInstruction* neg_op = FindInstruction(module.get(), "neg_op");
  const HloInstruction* fused_op = FindInstruction(module.get(), "fused_op");
  const HloInstruction* call_op = FindInstruction(module.get(), "call_op");
  ASSERT_NE(neg_op, nullptr);
  ASSERT_NE(fused_op, nullptr);
  ASSERT_NE(call_op, nullptr);

  EXPECT_FALSE(
      metadata.GetNodePressureInfo(neg_op).has_non_fusion_called_computations);
  EXPECT_FALSE(metadata.GetNodePressureInfo(fused_op)
                   .has_non_fusion_called_computations);
  EXPECT_TRUE(
      metadata.GetNodePressureInfo(call_op).has_non_fusion_called_computations);
}

// Simple test tracker where active async operations share one temporary buffer
// (taking the max size across all currently in-flight operations) rather than
// summing additively.
class MaxSharingTempMemoryTracker : public AsyncTempMemoryTracker {
 public:
  explicit MaxSharingTempMemoryTracker(
      const std::vector<std::pair<const HloInstruction*, int64_t>>&
          start_bytes) {
    for (const auto& [instr, bytes] : start_bytes) {
      int32_t id = static_cast<int32_t>(owned_bytes_.size());
      owned_ids_.emplace(instr, id);
      owned_bytes_.push_back(bytes);
    }
    ids_ = &owned_ids_;
    bytes_by_id_ = &owned_bytes_;
  }

  std::optional<int32_t> GetTrackedOpId(
      const HloInstruction& async_start) const override {
    auto it = ids_->find(&async_start);
    if (it == ids_->end()) {
      return std::nullopt;
    }
    return it->second;
  }

  bool HasNonZeroBytes(int32_t op_id) const override {
    return (*bytes_by_id_)[op_id] > 0;
  }

  std::unique_ptr<AsyncTempMemoryTracker> Clone() const override {
    return std::unique_ptr<AsyncTempMemoryTracker>(
        new MaxSharingTempMemoryTracker(ids_, bytes_by_id_, active_counts_));
  }

  void Reset(const AsyncTempMemoryTracker* source) override {
    if (source == nullptr) {
      active_counts_.clear();
      return;
    }
    active_counts_ =
        static_cast<const MaxSharingTempMemoryTracker*>(source)->active_counts_;
  }

  void Enter(int32_t op_id) override {
    const int64_t bytes = (*bytes_by_id_)[op_id];
    if (bytes > 0) {
      ++active_counts_[bytes];
    }
  }

  void Exit(int32_t op_id) override {
    const int64_t bytes = (*bytes_by_id_)[op_id];
    auto it = active_counts_.find(bytes);
    if (it == active_counts_.end()) {
      return;
    }
    if (--it->second == 0) {
      active_counts_.erase(it);
    }
  }

  int64_t DeltaIfEnter(int32_t op_id) const override {
    const int64_t bytes = (*bytes_by_id_)[op_id];
    const int64_t current = CurrentBytes();
    return std::max(current, bytes) - current;
  }

  int64_t DeltaIfExit(int32_t op_id) const override {
    const int64_t bytes = (*bytes_by_id_)[op_id];
    const int64_t current = CurrentBytes();
    if (active_counts_.empty() || bytes != current ||
        active_counts_.rbegin()->second > 1) {
      return 0;
    }
    const int64_t next_max = active_counts_.size() > 1
                                 ? std::next(active_counts_.rbegin())->first
                                 : 0;
    return next_max - current;
  }

  int64_t CurrentBytes() const override {
    return active_counts_.empty() ? 0 : active_counts_.rbegin()->first;
  }

 private:
  MaxSharingTempMemoryTracker(
      const absl::flat_hash_map<const HloInstruction*, int32_t>* ids,
      const std::vector<int64_t>* bytes_by_id,
      absl::btree_map<int64_t, int32_t> active_counts)
      : ids_(ids),
        bytes_by_id_(bytes_by_id),
        active_counts_(std::move(active_counts)) {}

  absl::flat_hash_map<const HloInstruction*, int32_t> owned_ids_;
  std::vector<int64_t> owned_bytes_;
  const absl::flat_hash_map<const HloInstruction*, int32_t>* ids_;
  const std::vector<int64_t>* bytes_by_id_;
  absl::btree_map<int64_t, int32_t> active_counts_;
};

// Parameterized AsyncTracker test helper mapping async-start instruction names
// to temporary memory sizes via MaxSharingTempMemoryTracker.
class NamedTempMemoryAsyncTracker : public AsyncTracker {
 public:
  NamedTempMemoryAsyncTracker(
      const SchedulerConfig& config,
      absl::flat_hash_map<std::string, int64_t> bytes_by_name)
      : AsyncTracker(config), bytes_by_name_(std::move(bytes_by_name)) {}

  bool IsSupportedAsyncStart(const HloInstruction& hlo) const override {
    return hlo.opcode() == HloOpcode::kAsyncStart;
  }
  bool IsSupportedAsyncDone(const HloInstruction& hlo) const override {
    return hlo.opcode() == HloOpcode::kAsyncDone;
  }

  std::unique_ptr<AsyncTempMemoryTracker> CreateAsyncTempMemoryTracker(
      const HloModule& module, const HloAliasAnalysis& /*alias_analysis*/,
      const std::function<int64_t(const Shape&)>& /*shape_size_bytes*/)
      const override {
    std::vector<std::pair<const HloInstruction*, int64_t>> start_bytes;
    for (const HloComputation* comp : module.computations()) {
      for (const HloInstruction* instr : comp->instructions()) {
        if (instr->opcode() != HloOpcode::kAsyncStart) {
          continue;
        }
        auto it = bytes_by_name_.find(instr->name());
        if (it != bytes_by_name_.end()) {
          start_bytes.emplace_back(instr, it->second);
        }
      }
    }
    return std::make_unique<MaxSharingTempMemoryTracker>(start_bytes);
  }

 private:
  absl::flat_hash_map<std::string, int64_t> bytes_by_name_;
};

int64_t ArrayShapeSizeBytes(const Shape& s) {
  return s.IsArray() ? ShapeUtil::ByteSizeOfElements(s) : int64_t{0};
}

// Walks `ENTRY` in schedule direction, calling `on_instruction` (if set) after
// each instruction, and returns the remaining active async temp bytes at exit.
absl::StatusOr<int64_t> WalkEntryActiveTempBytes(
    const HloModule& module, const ModulePressureState& state, bool top_down,
    const std::function<void(const HloInstruction*, int64_t)>& on_instruction =
        nullptr) {
  const HloInstructionSequence& seq =
      module.schedule().sequence(module.entry_computation());
  MemoryPressureTracker walk_tracker(
      state.GetOrCreatePressureMetadata(module.entry_computation()));
  if (walk_tracker.active_async_temp_tracker() == nullptr) {
    return absl::FailedPreconditionError(
        "Expected active async temp memory tracker");
  }
  for (int idx = (top_down ? 0 : seq.size() - 1);
       top_down ? idx < seq.size() : idx >= 0; top_down ? ++idx : --idx) {
    const HloInstruction* instr = seq.instructions()[idx];
    walk_tracker.UpdateBuffers(instr);
    if (on_instruction != nullptr) {
      on_instruction(instr,
                     walk_tracker.active_async_temp_tracker()->CurrentBytes());
    }
  }
  return walk_tracker.active_async_temp_tracker()->CurrentBytes();
}

struct AsyncTempSchedulerResult {
  uint64_t final_memory_limit;
  int64_t final_memory_peak;
  int64_t num_initializations;
};

// Runs LatencyHidingScheduler with NamedTempMemoryAsyncTracker and returns the
// final memory limit, final memory peak, and scheduler initialization count
// (1 for the initial pass, >1 when a memory-limit rerun is triggered).
absl::StatusOr<AsyncTempSchedulerResult> RunAsyncTempScheduler(
    HloModule* module, const SchedulerConfig& cfg, const AliasInfo* alias_info,
    std::unique_ptr<LatencyEstimator> estimator,
    absl::flat_hash_map<std::string, int64_t> bytes_by_name) {
  class CountingSchedulerCore : public DefaultSchedulerCore {
   public:
    using DefaultSchedulerCore::DefaultSchedulerCore;
    absl::Status InitializeScheduler(const HloModule* m) override {
      ++num_initializations_;
      return DefaultSchedulerCore::InitializeScheduler(m);
    }
    int64_t num_initializations() const { return num_initializations_; }

   private:
    int64_t num_initializations_ = 0;
  };
  auto async_tracker = std::make_unique<NamedTempMemoryAsyncTracker>(
      cfg, std::move(bytes_by_name));
  auto scheduling_context = std::make_shared<SchedulingContext>(
      module, std::move(estimator), std::move(async_tracker), alias_info,
      ArrayShapeSizeBytes);
  auto core = std::make_shared<CountingSchedulerCore>(scheduling_context, cfg);
  LatencyHidingScheduler lhs(scheduling_context, core);
  ABSL_RETURN_IF_ERROR(lhs.Run(module).status());
  return AsyncTempSchedulerResult{core->GetMemoryLimit(), core->GetMemoryPeak(),
                                  core->num_initializations()};
}

// Verifies that async temporary memory tracking is flag gated and that when
// enabled, overlapping async ops combine through the target model (here max
// sharing) while suppressing default called-computation peak accounting.
TEST_F(LatencyHidingSchedulerTest, AsyncTempMemory_FlagGatedAndCustomModel) {
  constexpr absl::string_view kHlo = R"(
HloModule temp_memory_reuse, is_scheduled=true

%inner_a (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  %tmp = f32[4000] iota(), iota_dimension=0
  %s = f32[4] slice(%tmp), slice={[0:4]}
  ROOT %r = f32[4] add(%s, %x)
}

%offload_a (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  ROOT %c = f32[4] call(%x), to_apply=%inner_a
}

%offload_b (y: f32[4]) -> f32[4] {
  %y = f32[4] parameter(0)
  ROOT %r = f32[4] multiply(%y, %y)
}

ENTRY %main (x: f32[4], y: f32[4]) -> (f32[4], f32[4]) {
  %x = f32[4] parameter(0)
  %y = f32[4] parameter(1)
  %start_a = ((f32[4]), f32[4], s32[]) async-start(%x), calls=%offload_a
  %start_b = ((f32[4]), f32[4], s32[]) async-start(%y), calls=%offload_b
  %done_a = f32[4] async-done(%start_a)
  %done_b = f32[4] async-done(%start_b)
  ROOT %root = (f32[4], f32[4]) tuple(%done_a, %done_b)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseHloText(kHlo));
  ASSERT_OK_AND_ASSIGN(auto alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  const absl::flat_hash_map<std::string, int64_t> start_bytes = {
      {"start_a", 10000}, {"start_b", 4000}};

  // Flag disabled: ModulePressureState ignores the custom model and walks
  // %offload_a directly (whose 16000 byte %tmp dominates).
  SchedulerConfig disabled_cfg = GetDefaultSchedConfig();
  EXPECT_FALSE(disabled_cfg.enable_async_temp_memory_tracking);
  NamedTempMemoryAsyncTracker disabled_tracker(disabled_cfg, start_bytes);
  ModulePressureState disabled_state(
      module.get(), alias_analysis.get(), ArrayShapeSizeBytes,
      /*top_down_scheduling=*/false, &disabled_tracker);
  disabled_state.InitializePressureStates();
  EXPECT_EQ(disabled_state.GetAsyncTempMemoryPeakContribution(), 0);
  EXPECT_GE(disabled_state.GetMemoryPeak(), 16000);

  // Flag enabled: default called-computation accounting is suppressed and the
  // two overlapping async ops share max(10000, 4000) = 10000 bytes.
  SchedulerConfig enabled_cfg = GetDefaultSchedConfig();
  enabled_cfg.enable_async_temp_memory_tracking = true;
  NamedTempMemoryAsyncTracker enabled_tracker(enabled_cfg, start_bytes);
  for (bool top_down : {false, true}) {
    ModulePressureState enabled_state(module.get(), alias_analysis.get(),
                                      ArrayShapeSizeBytes, top_down,
                                      &enabled_tracker);
    enabled_state.InitializePressureStates();
    EXPECT_EQ(enabled_state.GetAsyncTempMemoryPeakContribution(), 10000);
    EXPECT_GE(enabled_state.GetMemoryPeak(), 10000);
    EXPECT_LT(enabled_state.GetMemoryPeak(), 14000);
    EXPECT_FALSE(enabled_state.ComputationIsMemoryTracked(
        module->GetComputationWithName("offload_a")));
  }
}

// Verifies that when an async op's in-flight temporary memory plus an
// independent compute op exceeds memory_limit, the scheduler serializes them in
// both bottom-up and top-down modes.
TEST_F(LatencyHidingSchedulerTest, AsyncTempMemory_SerializesOverMemoryLimit) {
  constexpr absl::string_view kHlo = R"(
HloModule temp_vs_compute, is_scheduled=true

%offload_emb (e: f32[4]) -> f32[4] {
  %e = f32[4] parameter(0)
  ROOT %r = f32[4] add(%e, %e)
}

ENTRY %main (e: f32[4], x: f32[2500], y: f32[2500]) -> (f32[4], f32[4]) {
  %e = f32[4] parameter(0)
  %x = f32[2500] parameter(1)
  %y = f32[2500] parameter(2)
  %emb_start = ((f32[4]), f32[4], s32[]) async-start(%e), calls=%offload_emb
  %tc_big = f32[2500] add(%x, %y)
  %tc_small = f32[4] slice(%tc_big), slice={[0:4]}
  %emb_done = f32[4] async-done(%emb_start)
  ROOT %root = (f32[4], f32[4]) tuple(%emb_done, %tc_small)
}
)";

  for (bool top_down : {false, true}) {
    ASSERT_OK_AND_ASSIGN(auto module, ParseHloText(kHlo));
    SchedulerConfig cfg = GetDefaultSchedConfig();
    cfg.top_down_scheduling = top_down;
    cfg.enable_async_temp_memory_tracking = true;
    cfg.memory_limit = 16000;  // Fits either 10000 alone, not 20000 combined.

    ASSERT_OK(RunScheduler(
        module.get(), cfg, std::make_unique<TestLatencyEstimator>(),
        std::make_unique<NamedTempMemoryAsyncTracker>(
            cfg,
            absl::flat_hash_map<std::string, int64_t>{{"emb_start", 10000}}),
        /*legalizer_config=*/nullptr,
        /*skip_async_collective_creator=*/true));

    const std::vector<HloInstruction*>& seq =
        module->schedule().sequence(module->entry_computation()).instructions();
    const int64_t start_idx = GetIndex(seq, "emb_start");
    const int64_t done_idx = GetIndex(seq, "emb_done");
    const int64_t big_idx = GetIndex(seq, "tc_big");
    EXPECT_TRUE(big_idx < start_idx || big_idx > done_idx)
        << "top_down=" << top_down << " start=" << start_idx
        << " big=" << big_idx << " done=" << done_idx;
  }
}

// Verifies pipelined while loop propagation when loop init and body async ops
// have distinct temporary sizes (8000 vs 12000) and cross-computation
// async-done instructions carry calls= pointing to computations with large
// internal temporaries: no double counting, clean transition across kWhile, and
// zero leaked active state after walking ENTRY in both directions.
TEST_F(LatencyHidingSchedulerTest, AsyncTempMemory_PipelinedWhilePropagation) {
  constexpr absl::string_view kHlo = R"(
HloModule pipelined_while_temp, is_scheduled=true

%inner_big (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  %tmp = f32[8000] iota(), iota_dimension=0
  %s = f32[4] slice(%tmp), slice={[0:4]}
  ROOT %r = f32[4] add(%s, %x)
}

%offload_op (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  ROOT %c = f32[4] call(%x), to_apply=%inner_big
}

%while_cond (state: (s32[], ((f32[4]), f32[4], s32[]))) -> pred[] {
  %state = (s32[], ((f32[4]), f32[4], s32[])) parameter(0)
  %iter = s32[] get-tuple-element(%state), index=0
  %limit = s32[] constant(4)
  ROOT %cmp = pred[] compare(%iter, %limit), direction=LT
}

%while_body (state: (s32[], ((f32[4]), f32[4], s32[]))) -> (s32[], ((f32[4]), f32[4], s32[])) {
  %state = (s32[], ((f32[4]), f32[4], s32[])) parameter(0)
  %iter = s32[] get-tuple-element(%state), index=0
  %ctx = ((f32[4]), f32[4], s32[]) get-tuple-element(%state), index=1
  %done_prev = f32[4] async-done(%ctx), calls=%offload_op
  %start_next = ((f32[4]), f32[4], s32[]) async-start(%done_prev), calls=%offload_op
  %one = s32[] constant(1)
  %next_iter = s32[] add(%iter, %one)
  ROOT %next = (s32[], ((f32[4]), f32[4], s32[])) tuple(%next_iter, %start_next)
}

ENTRY %main (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  %c0 = s32[] constant(0)
  %start_init = ((f32[4]), f32[4], s32[]) async-start(%x), calls=%offload_op
  %init = (s32[], ((f32[4]), f32[4], s32[])) tuple(%c0, %start_init)
  %loop = (s32[], ((f32[4]), f32[4], s32[])) while(%init), condition=%while_cond, body=%while_body
  %out_ctx = ((f32[4]), f32[4], s32[]) get-tuple-element(%loop), index=1
  ROOT %done_epilogue = f32[4] async-done(%out_ctx), calls=%offload_op
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseHloText(kHlo));
  ASSERT_OK_AND_ASSIGN(auto alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  SchedulerConfig cfg = GetDefaultSchedConfig();
  cfg.enable_async_temp_memory_tracking = true;
  NamedTempMemoryAsyncTracker tracker(
      cfg, {{"start_init", 8000}, {"start_next", 12000}});

  for (bool top_down : {false, true}) {
    ModulePressureState state(module.get(), alias_analysis.get(),
                              ArrayShapeSizeBytes, top_down, &tracker);
    state.InitializePressureStates();

    // %offload_op (with its 32000 byte %tmp) must not be walked via async-done
    // calls= either.
    EXPECT_FALSE(state.ComputationIsMemoryTracked(
        module->GetComputationWithName("offload_op")));
    const MemoryPressureState& body_state =
        state.GetPressureStateForComputation(
            module->GetComputationWithName("while_body"));
    ASSERT_NE(body_state.live_async_temp_at_bottom, nullptr);
    EXPECT_EQ(body_state.live_async_temp_at_bottom->CurrentBytes(),
              top_down ? 8000 : 12000);
    // Peak with async temp reflects start_next (12000), not start_init alone
    // (8000) and not %inner_big's 32000 byte internal %tmp via calls=.
    EXPECT_GE(state.GetAsyncTempMemoryPeakContribution(), 11900);
    EXPECT_LE(state.GetAsyncTempMemoryPeakContribution(), 12000);
    EXPECT_LT(state.GetMemoryPeak(), 13000);

    EXPECT_THAT(WalkEntryActiveTempBytes(*module, state, top_down),
                absl_testing::IsOkAndHolds(0))
        << "top_down=" << top_down;
  }
}

// Verifies that EstimateHbmUsage under enable_schedule_by_structure keeps
// caller-owned async output buffers while excluding internal temporaries of
// tracked async computations, and that RefreshMemoryPressureStates updates
// enclosing unscheduled caller peaks before checking reruns.
TEST_F(LatencyHidingSchedulerTest,
       AsyncTempMemory_HeapEstimateKeepsOutputsAndRefreshesCallerPeak) {
  constexpr absl::string_view kHlo = R"(
HloModule heap_est_async_temp, is_scheduled=true

%inner_tmp (x: f32[4000]) -> f32[4000] {
  %x = f32[4000] parameter(0)
  %tmp = f32[10000] iota(), iota_dimension=0
  %s = f32[4000] slice(%tmp), slice={[0:4000]}
  ROOT %r = f32[4000] add(%s, %x)
}

%offload (x: f32[4000]) -> f32[4000] {
  %x = f32[4000] parameter(0)
  ROOT %c = f32[4000] call(%x), to_apply=%inner_tmp
}

%callee (x: f32[4000]) -> f32[4000] {
  %x = f32[4000] parameter(0)
  %s0 = ((f32[4000]), f32[4000], s32[]) async-start(%x), calls=%offload
  ROOT %d0 = f32[4000] async-done(%s0)
}

ENTRY %main (x: f32[4000]) -> f32[4000] {
  %x = f32[4000] parameter(0)
  ROOT %call = f32[4000] call(%x), to_apply=%callee
}
)";

  auto run_and_get_initializations =
      [&](uint64_t memory_limit) -> absl::StatusOr<int64_t> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module, ParseHloText(kHlo));
    SchedulerConfig cfg = GetDefaultSchedConfig();
    cfg.enable_schedule_by_structure = true;
    cfg.enable_async_temp_memory_tracking = true;
    cfg.memory_limit = memory_limit;
    cfg.rerun = 1;
    ABSL_ASSIGN_OR_RETURN(
        AsyncTempSchedulerResult result,
        RunAsyncTempScheduler(module.get(), cfg, &alias_info_,
                              std::make_unique<TestLatencyEstimator>(),
                              {{"s0", 10000}}));
    return result.num_initializations;
  };

  // Output buffer is 16000 bytes (f32[4000]), tracked async temp is 10000
  // bytes, internal %tmp (40000 bytes) must be excluded -> total = 26000 bytes.
  // Limit 22000 must trigger rerun (proves 16000 byte output was NOT dropped).
  EXPECT_THAT(run_and_get_initializations(/*memory_limit=*/22000),
              absl_testing::IsOkAndHolds(testing::Gt(1)));
  // Limit 30000 must not trigger rerun (proves 40000 byte %tmp WAS excluded).
  EXPECT_THAT(run_and_get_initializations(/*memory_limit=*/30000),
              absl_testing::IsOkAndHolds(1));
}

// Verifies that EstimateHbmUsage does not exclude internal buffers of an
// embedded computation shared with an untracked synchronous caller.
TEST_F(LatencyHidingSchedulerTest,
       AsyncTempMemory_HeapEstimateKeepsSharedEmbeddedComp) {
  constexpr absl::string_view kHlo = R"(
HloModule heap_est_shared_embedded, is_scheduled=true

%shared_helper (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  %tmp = f32[10000] iota(), iota_dimension=0
  %s = f32[4] slice(%tmp), slice={[0:4]}
  ROOT %r = f32[4] add(%s, %x)
}

%offload (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  ROOT %c = f32[4] call(%x), to_apply=%shared_helper
}

%callee (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  %s0 = ((f32[4]), f32[4], s32[]) async-start(%x), calls=%offload
  ROOT %d0 = f32[4] async-done(%s0)
}

ENTRY %main (x: f32[4]) -> (f32[4], f32[4]) {
  %x = f32[4] parameter(0)
  %sync = f32[4] call(%x), to_apply=%shared_helper
  %async = f32[4] call(%x), to_apply=%callee
  ROOT %root = (f32[4], f32[4]) tuple(%sync, %async)
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module, ParseHloText(kHlo));
  SchedulerConfig cfg = GetDefaultSchedConfig();
  cfg.enable_schedule_by_structure = true;
  cfg.enable_async_temp_memory_tracking = true;
  // %shared_helper's 40000 byte %tmp must remain included for %sync, so total
  // estimate (~40000 + async temp contribution) exceeds 30000 and triggers a
  // rerun; if wrongly excluded, total would be ~10032 and skip the rerun.
  cfg.memory_limit = 30000;
  cfg.rerun = 1;
  ASSERT_OK_AND_ASSIGN(
      AsyncTempSchedulerResult result,
      RunAsyncTempScheduler(module.get(), cfg, &alias_info_,
                            std::make_unique<TestLatencyEstimator>(),
                            {{"s0", 10000}}));
  EXPECT_GT(result.num_initializations, 1);
}

// Verifies that nested and passthrough-wrapped tuple loop carries (including
// rebuilt async context tuples, opt-barrier, copy, and trivial gte(tuple, i))
// reconcile every tracked async handle across kWhile without leaking state.
TEST_F(LatencyHidingSchedulerTest, AsyncTempMemory_NestedAndWrappedWhileCarry) {
  constexpr absl::string_view kHlo = R"(
HloModule nested_while_carry, is_scheduled=true

%offload_op (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  ROOT %r = f32[4] add(%x, %x)
}

%while_cond (state: (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])))) -> pred[] {
  %state = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) parameter(0)
  %iter = s32[] get-tuple-element(%state), index=0
  %limit = s32[] constant(4)
  ROOT %cmp = pred[] compare(%iter, %limit), direction=LT
}

%while_body (state: (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])))) -> (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) {
  %state = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) parameter(0)
  %iter = s32[] get-tuple-element(%state), index=0
  %pair = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) get-tuple-element(%state), index=1
  %ctx_a = ((f32[4]), f32[4], s32[]) get-tuple-element(%pair), index=0
  %ctx_b = ((f32[4]), f32[4], s32[]) get-tuple-element(%pair), index=1
  %done_a = f32[4] async-done(%ctx_a), calls=%offload_op
  %done_b = f32[4] async-done(%ctx_b), calls=%offload_op
  %start_next_a = ((f32[4]), f32[4], s32[]) async-start(%done_a), calls=%offload_op
  %start_next_b = ((f32[4]), f32[4], s32[]) async-start(%done_b), calls=%offload_op
  %one = s32[] constant(1)
  %next_iter = s32[] add(%iter, %one)
  %next_pair = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) tuple(%start_next_a, %start_next_b)
  %wrapped_pair_tuple = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) tuple(%next_iter, %next_pair)
  %unwrapped_pair = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) get-tuple-element(%wrapped_pair_tuple), index=1
  ROOT %next = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) tuple(%next_iter, %unwrapped_pair)
}

ENTRY %main (x: f32[4], y: f32[4]) -> (f32[4], f32[4]) {
  %x = f32[4] parameter(0)
  %y = f32[4] parameter(1)
  %c0 = s32[] constant(0)
  %start_init_a = ((f32[4]), f32[4], s32[]) async-start(%x), calls=%offload_op
  %start_init_b = ((f32[4]), f32[4], s32[]) async-start(%y), calls=%offload_op
  %b0 = (f32[4]) get-tuple-element(%start_init_b), index=0
  %b1 = f32[4] get-tuple-element(%start_init_b), index=1
  %b2 = s32[] get-tuple-element(%start_init_b), index=2
  %rebuilt_init_b = ((f32[4]), f32[4], s32[]) tuple(%b0, %b1, %b2)
  %pair_init = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) tuple(%start_init_a, %rebuilt_init_b)
  %pair_barrier = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) opt-barrier(%pair_init)
  %pair_copy = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) copy(%pair_barrier)
  %init = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) tuple(%c0, %pair_copy)
  %loop = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) while(%init), condition=%while_cond, body=%while_body
  %out_pair = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) get-tuple-element(%loop), index=1
  %out_a = ((f32[4]), f32[4], s32[]) get-tuple-element(%out_pair), index=0
  %out_b = ((f32[4]), f32[4], s32[]) get-tuple-element(%out_pair), index=1
  %done_final_a = f32[4] async-done(%out_a), calls=%offload_op
  %done_final_b = f32[4] async-done(%out_b), calls=%offload_op
  ROOT %root = (f32[4], f32[4]) tuple(%done_final_a, %done_final_b)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseHloText(kHlo));
  ASSERT_OK_AND_ASSIGN(auto alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  SchedulerConfig cfg = GetDefaultSchedConfig();
  cfg.enable_async_temp_memory_tracking = true;
  NamedTempMemoryAsyncTracker tracker(cfg, {{"start_init_a", 7000},
                                            {"start_init_b", 5000},
                                            {"start_next_a", 11000},
                                            {"start_next_b", 9000}});

  for (bool top_down : {false, true}) {
    ModulePressureState state(module.get(), alias_analysis.get(),
                              ArrayShapeSizeBytes, top_down, &tracker);
    state.InitializePressureStates();
    EXPECT_GE(state.GetAsyncTempMemoryPeakContribution(), 10900);
    EXPECT_LE(state.GetAsyncTempMemoryPeakContribution(), 11000);
    EXPECT_THAT(WalkEntryActiveTempBytes(*module, state, top_down),
                absl_testing::IsOkAndHolds(0))
        << "top_down=" << top_down;
  }
}

// Verifies that nested tuple carries forwarded directly from one kWhile to a
// second kWhile via get-tuple-element(%loop1, 1) reconcile cleanly across both
// loops without leaking active temp memory.
TEST_F(LatencyHidingSchedulerTest, AsyncTempMemory_SequentialWhileNestedCarry) {
  constexpr absl::string_view kHlo = R"(
HloModule sequential_while_nested_carry, is_scheduled=true

%offload_op (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  ROOT %r = f32[4] add(%x, %x)
}

%while_cond_1 (state: (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])))) -> pred[] {
  %state = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) parameter(0)
  %iter = s32[] get-tuple-element(%state), index=0
  %limit = s32[] constant(4)
  ROOT %cmp = pred[] compare(%iter, %limit), direction=LT
}

%while_cond_2 (state: (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])))) -> pred[] {
  %state = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) parameter(0)
  %iter = s32[] get-tuple-element(%state), index=0
  %limit = s32[] constant(4)
  ROOT %cmp = pred[] compare(%iter, %limit), direction=LT
}

%while_body_1 (state: (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])))) -> (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) {
  %state = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) parameter(0)
  %iter = s32[] get-tuple-element(%state), index=0
  %pair = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) get-tuple-element(%state), index=1
  %ctx_a = ((f32[4]), f32[4], s32[]) get-tuple-element(%pair), index=0
  %ctx_b = ((f32[4]), f32[4], s32[]) get-tuple-element(%pair), index=1
  %done_a = f32[4] async-done(%ctx_a), calls=%offload_op
  %done_b = f32[4] async-done(%ctx_b), calls=%offload_op
  %start_1_a = ((f32[4]), f32[4], s32[]) async-start(%done_a), calls=%offload_op
  %start_1_b = ((f32[4]), f32[4], s32[]) async-start(%done_b), calls=%offload_op
  %one = s32[] constant(1)
  %next_iter = s32[] add(%iter, %one)
  %next_pair = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) tuple(%start_1_a, %start_1_b)
  ROOT %next = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) tuple(%next_iter, %next_pair)
}

%while_body_2 (state: (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])))) -> (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) {
  %state = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) parameter(0)
  %iter = s32[] get-tuple-element(%state), index=0
  %pair = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) get-tuple-element(%state), index=1
  %ctx_a = ((f32[4]), f32[4], s32[]) get-tuple-element(%pair), index=0
  %ctx_b = ((f32[4]), f32[4], s32[]) get-tuple-element(%pair), index=1
  %done_a = f32[4] async-done(%ctx_a), calls=%offload_op
  %done_b = f32[4] async-done(%ctx_b), calls=%offload_op
  %start_2_a = ((f32[4]), f32[4], s32[]) async-start(%done_a), calls=%offload_op
  %start_2_b = ((f32[4]), f32[4], s32[]) async-start(%done_b), calls=%offload_op
  %one = s32[] constant(1)
  %next_iter = s32[] add(%iter, %one)
  %next_pair = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) tuple(%start_2_a, %start_2_b)
  ROOT %next = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) tuple(%next_iter, %next_pair)
}

ENTRY %main (x: f32[4], y: f32[4]) -> (f32[4], f32[4]) {
  %x = f32[4] parameter(0)
  %y = f32[4] parameter(1)
  %c0 = s32[] constant(0)
  %start_0_a = ((f32[4]), f32[4], s32[]) async-start(%x), calls=%offload_op
  %start_0_b = ((f32[4]), f32[4], s32[]) async-start(%y), calls=%offload_op
  %pair_0 = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) tuple(%start_0_a, %start_0_b)
  %init_1 = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) tuple(%c0, %pair_0)
  %loop_1 = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) while(%init_1), condition=%while_cond_1, body=%while_body_1
  %pair_1 = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) get-tuple-element(%loop_1), index=1
  %init_2 = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) tuple(%c0, %pair_1)
  %loop_2 = (s32[], (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) while(%init_2), condition=%while_cond_2, body=%while_body_2
  %out_pair = (((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) get-tuple-element(%loop_2), index=1
  %out_a = ((f32[4]), f32[4], s32[]) get-tuple-element(%out_pair), index=0
  %out_b = ((f32[4]), f32[4], s32[]) get-tuple-element(%out_pair), index=1
  %done_final_a = f32[4] async-done(%out_a), calls=%offload_op
  %done_final_b = f32[4] async-done(%out_b), calls=%offload_op
  ROOT %root = (f32[4], f32[4]) tuple(%done_final_a, %done_final_b)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseHloText(kHlo));
  ASSERT_OK_AND_ASSIGN(auto alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  SchedulerConfig cfg = GetDefaultSchedConfig();
  cfg.enable_async_temp_memory_tracking = true;
  NamedTempMemoryAsyncTracker tracker(cfg, {{"start_0_a", 5000},
                                            {"start_0_b", 4000},
                                            {"start_1_a", 9000},
                                            {"start_1_b", 7000},
                                            {"start_2_a", 13000},
                                            {"start_2_b", 11000}});

  for (bool top_down : {false, true}) {
    ModulePressureState state(module.get(), alias_analysis.get(),
                              ArrayShapeSizeBytes, top_down, &tracker);
    state.InitializePressureStates();
    EXPECT_GE(state.GetAsyncTempMemoryPeakContribution(), 12900);
    EXPECT_LE(state.GetAsyncTempMemoryPeakContribution(), 13000);
    EXPECT_THAT(WalkEntryActiveTempBytes(*module, state, top_down),
                absl_testing::IsOkAndHolds(0))
        << "top_down=" << top_down;
  }
}

// Verifies that a depth-2 pipelined kWhile that shifts an active async handle
// between carry positions emits all Exit events before all Enter events and
// leaves zero leaked active temp memory.
TEST_F(LatencyHidingSchedulerTest,
       AsyncTempMemory_Depth2PipelinedWhileOrdersExitsBeforeEnters) {
  constexpr absl::string_view kHlo = R"(
HloModule depth2_pipelined_while, is_scheduled=true

%offload_op (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  ROOT %r = f32[4] add(%x, %x)
}

%while_cond (state: (s32[], ((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) -> pred[] {
  %state = (s32[], ((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) parameter(0)
  %iter = s32[] get-tuple-element(%state), index=0
  %limit = s32[] constant(4)
  ROOT %cmp = pred[] compare(%iter, %limit), direction=LT
}

%while_body (state: (s32[], ((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[]))) -> (s32[], ((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) {
  %state = (s32[], ((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) parameter(0)
  %iter = s32[] get-tuple-element(%state), index=0
  %ctx0 = ((f32[4]), f32[4], s32[]) get-tuple-element(%state), index=1
  %ctx1 = ((f32[4]), f32[4], s32[]) get-tuple-element(%state), index=2
  %done0 = f32[4] async-done(%ctx0), calls=%offload_op
  %s_next = ((f32[4]), f32[4], s32[]) async-start(%done0), calls=%offload_op
  %one = s32[] constant(1)
  %next_iter = s32[] add(%iter, %one)
  ROOT %next = (s32[], ((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) tuple(%next_iter, %ctx1, %s_next)
}

ENTRY %main (x: f32[4], y: f32[4]) -> (f32[4], f32[4]) {
  %x = f32[4] parameter(0)
  %y = f32[4] parameter(1)
  %c0 = s32[] constant(0)
  %start_0 = ((f32[4]), f32[4], s32[]) async-start(%x), calls=%offload_op
  %start_1 = ((f32[4]), f32[4], s32[]) async-start(%y), calls=%offload_op
  %init = (s32[], ((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) tuple(%c0, %start_0, %start_1)
  %loop = (s32[], ((f32[4]), f32[4], s32[]), ((f32[4]), f32[4], s32[])) while(%init), condition=%while_cond, body=%while_body
  %out1 = ((f32[4]), f32[4], s32[]) get-tuple-element(%loop), index=1
  %out2 = ((f32[4]), f32[4], s32[]) get-tuple-element(%loop), index=2
  %done_final_1 = f32[4] async-done(%out1), calls=%offload_op
  %done_final_2 = f32[4] async-done(%out2), calls=%offload_op
  ROOT %root = (f32[4], f32[4]) tuple(%done_final_1, %done_final_2)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseHloText(kHlo));
  ASSERT_OK_AND_ASSIGN(auto alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  SchedulerConfig cfg = GetDefaultSchedConfig();
  cfg.enable_async_temp_memory_tracking = true;
  NamedTempMemoryAsyncTracker tracker(
      cfg, {{"start_0", 5000}, {"start_1", 12000}, {"s_next", 7000}});
  const HloInstruction* loop = FindInstruction(module.get(), "loop");
  ASSERT_NE(loop, nullptr);

  for (bool top_down : {false, true}) {
    ModulePressureState state(module.get(), alias_analysis.get(),
                              ArrayShapeSizeBytes, top_down, &tracker);
    state.InitializePressureStates();
    const MemoryPressureMetadata* entry_metadata =
        state.GetOrCreatePressureMetadata(module->entry_computation());
    const absl::Span<const MemoryPressureMetadata::TempMemoryEvent> events =
        entry_metadata->GetTempMemoryEvents(loop);
    ASSERT_EQ(events.size(), 4);
    EXPECT_TRUE(std::is_partitioned(
        events.begin(), events.end(),
        [](const MemoryPressureMetadata::TempMemoryEvent& e) {
          return !e.is_enter;
        }))
        << "top_down=" << top_down;
    EXPECT_THAT(WalkEntryActiveTempBytes(*module, state, top_down),
                absl_testing::IsOkAndHolds(0))
        << "top_down=" << top_down;
  }
}

// Verifies that carrying a non-context get-tuple-element(async-start, i) into a
// kWhile does not emit a spurious Exit/Enter while the async-start stays live.
TEST_F(LatencyHidingSchedulerTest,
       AsyncTempMemory_WhileNonContextGteDoesNotSpuriouslyExit) {
  constexpr absl::string_view kHlo = R"(
HloModule while_non_context_gte, is_scheduled=true

%offload_op (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  ROOT %r = f32[4] add(%x, %x)
}

%while_cond (state: (s32[], f32[4])) -> pred[] {
  %state = (s32[], f32[4]) parameter(0)
  %iter = s32[] get-tuple-element(%state), index=0
  %limit = s32[] constant(4)
  ROOT %cmp = pred[] compare(%iter, %limit), direction=LT
}

%while_body (state: (s32[], f32[4])) -> (s32[], f32[4]) {
  %state = (s32[], f32[4]) parameter(0)
  %iter = s32[] get-tuple-element(%state), index=0
  %val = f32[4] get-tuple-element(%state), index=1
  %next_val = f32[4] add(%val, %val)
  %one = s32[] constant(1)
  %next_iter = s32[] add(%iter, %one)
  ROOT %next = (s32[], f32[4]) tuple(%next_iter, %next_val)
}

ENTRY %main (x: f32[4]) -> (f32[4], f32[4]) {
  %x = f32[4] parameter(0)
  %c0 = s32[] constant(0)
  %start = ((f32[4]), f32[4], s32[]) async-start(%x), calls=%offload_op
  %non_ctx_slice = f32[4] get-tuple-element(%start), index=1
  %init = (s32[], f32[4]) tuple(%c0, %non_ctx_slice)
  %loop = (s32[], f32[4]) while(%init), condition=%while_cond, body=%while_body
  %loop_out = f32[4] get-tuple-element(%loop), index=1
  %done = f32[4] async-done(%start), calls=%offload_op
  ROOT %root = (f32[4], f32[4]) tuple(%done, %loop_out)
}
)";

  ASSERT_OK_AND_ASSIGN(auto module, ParseHloText(kHlo));
  ASSERT_OK_AND_ASSIGN(auto alias_analysis,
                       HloAliasAnalysis::Run(module.get(), &alias_info_));
  SchedulerConfig cfg = GetDefaultSchedConfig();
  cfg.enable_async_temp_memory_tracking = true;
  NamedTempMemoryAsyncTracker tracker(cfg, {{"start", 10000}});

  for (bool top_down : {false, true}) {
    ModulePressureState state(module.get(), alias_analysis.get(),
                              ArrayShapeSizeBytes, top_down, &tracker);
    state.InitializePressureStates();

    EXPECT_THAT(WalkEntryActiveTempBytes(
                    *module, state, top_down,
                    [&](const HloInstruction* instr, int64_t active_bytes) {
                      if (instr->opcode() == HloOpcode::kWhile) {
                        EXPECT_EQ(active_bytes, 10000)
                            << "top_down=" << top_down;
                      }
                    }),
                absl_testing::IsOkAndHolds(0))
        << "top_down=" << top_down;
  }
}

// Verifies that on the default non-HeapSimulator path,
// RefreshMemoryPressureStates updates unscheduled enclosing caller peaks before
// rerun decisions and before reporting final memory peak (preventing both
// missed OOM reruns and spurious reruns).
TEST_F(LatencyHidingSchedulerTest,
       AsyncTempMemory_NonHeapSimulatorRefreshesCallerPeak) {
  class HighAsyncLatencyEstimator : public TestLatencyEstimator {
   public:
    TimeCost GetLatencyBetween(const HloGraphNode& from,
                               const HloGraphNode& target) const override {
      if (from.GetInstr().opcode() == HloOpcode::kAsyncStart &&
          target.GetInstr().opcode() == HloOpcode::kAsyncDone) {
        return 100.0;
      }
      return TestLatencyEstimator::GetLatencyBetween(from, target);
    }
  };

  auto run_non_heap =
      [&](absl::string_view hlo, int64_t async_temp_bytes,
          uint64_t memory_limit,
          int64_t rerun) -> absl::StatusOr<AsyncTempSchedulerResult> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module, ParseHloText(hlo));
    SchedulerConfig cfg = GetDefaultSchedConfig();
    cfg.enable_schedule_by_structure = false;
    cfg.enable_async_temp_memory_tracking = true;
    cfg.memory_limit = memory_limit;
    cfg.rerun = rerun;
    return RunAsyncTempScheduler(module.get(), cfg, &alias_info_,
                                 std::make_unique<HighAsyncLatencyEstimator>(),
                                 {{"s0", async_temp_bytes}});
  };

  // Case 1 (Missed OOM rerun): ENTRY keeps 10000 bytes live across
  // call(%callee). Pre-scheduling %callee is serialized: peak delta = 14000 ->
  // ENTRY peak = 24000 <= 25000. Scheduling overlaps %big (14000) with %s0
  // (2000) because 10000 + 2000 = 12000 <= 25000 / 2 -> true ENTRY peak = 26000
  // > 25000, which must trigger a rerun that tightens the limit below 25000.
  constexpr absl::string_view kMissedRerunHlo = R"(
HloModule missed_rerun_non_heap, is_scheduled=true

%offload (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  ROOT %r = f32[4] add(%x, %x)
}

%callee (x: f32[4]) -> (f32[4], f32[4]) {
  %x = f32[4] parameter(0)
  %big = f32[3500] iota(), iota_dimension=0
  %small = f32[4] slice(%big), slice={[0:4]}
  %s0 = ((f32[4]), f32[4], s32[]) async-start(%x), calls=%offload
  %d0 = f32[4] async-done(%s0)
  ROOT %r = (f32[4], f32[4]) tuple(%d0, %small)
}

ENTRY %main (x: f32[4]) -> ((f32[4], f32[4]), f32[4]) {
  %x = f32[4] parameter(0)
  %live = f32[2500] iota(), iota_dimension=0
  %call = (f32[4], f32[4]) call(%x), to_apply=%callee
  %live_small = f32[4] slice(%live), slice={[0:4]}
  ROOT %root = ((f32[4], f32[4]), f32[4]) tuple(%call, %live_small)
}
)";
  ASSERT_OK_AND_ASSIGN(AsyncTempSchedulerResult missed_result,
                       run_non_heap(kMissedRerunHlo, /*async_temp_bytes=*/2000,
                                    /*memory_limit=*/25000, /*rerun=*/1));
  EXPECT_GT(missed_result.num_initializations, 1);
  EXPECT_LT(missed_result.final_memory_limit, 25000);
  EXPECT_LE(missed_result.final_memory_peak, 25000);

  // Case 2 (Spurious rerun & rerun == 0 peak refresh): ENTRY keeps 10000 bytes
  // live across call(%callee). Pre-scheduling %callee overlaps %s0 (10000) and
  // %big (8000): stale ENTRY peak = 28000 > 25000. Scheduling serializes them
  // down to true ENTRY peak ~20000 <= 25000, so rerun=1 must NOT tighten the
  // limit, and rerun=0 must still report the refreshed peak <= 25000.
  constexpr absl::string_view kSpuriousRerunHlo = R"(
HloModule spurious_rerun_non_heap, is_scheduled=true

%offload (x: f32[4]) -> f32[4] {
  %x = f32[4] parameter(0)
  ROOT %r = f32[4] add(%x, %x)
}

%callee (x: f32[4]) -> (f32[4], f32[4]) {
  %x = f32[4] parameter(0)
  %s0 = ((f32[4]), f32[4], s32[]) async-start(%x), calls=%offload
  %big = f32[2000] iota(), iota_dimension=0
  %small = f32[4] slice(%big), slice={[0:4]}
  %d0 = f32[4] async-done(%s0)
  ROOT %r = (f32[4], f32[4]) tuple(%d0, %small)
}

ENTRY %main (x: f32[4]) -> ((f32[4], f32[4]), f32[4]) {
  %x = f32[4] parameter(0)
  %live = f32[2500] iota(), iota_dimension=0
  %call = (f32[4], f32[4]) call(%x), to_apply=%callee
  %live_small = f32[4] slice(%live), slice={[0:4]}
  ROOT %root = ((f32[4], f32[4]), f32[4]) tuple(%call, %live_small)
}
)";
  ASSERT_OK_AND_ASSIGN(
      AsyncTempSchedulerResult spurious_result,
      run_non_heap(kSpuriousRerunHlo, /*async_temp_bytes=*/10000,
                   /*memory_limit=*/25000, /*rerun=*/1));
  EXPECT_EQ(spurious_result.num_initializations, 1);
  EXPECT_EQ(spurious_result.final_memory_limit, 25000);
  EXPECT_LE(spurious_result.final_memory_peak, 25000);

  ASSERT_OK_AND_ASSIGN(
      AsyncTempSchedulerResult no_rerun_result,
      run_non_heap(kSpuriousRerunHlo, /*async_temp_bytes=*/10000,
                   /*memory_limit=*/25000, /*rerun=*/0));
  EXPECT_EQ(no_rerun_result.num_initializations, 1);
  EXPECT_EQ(no_rerun_result.final_memory_limit, 25000);
  EXPECT_LE(no_rerun_result.final_memory_peak, 25000);
}

// Verifies that DefaultSchedulerCore leaves INT64_MAX resource limits unchanged
// on unpaired releases in pipelined loops so subsequent ops occupying the same
// unlimited resource do not deadlock on signed overflow.
TEST_F(LatencyHidingSchedulerTest,
       UnpairedReleaseDoesNotOverflowUnlimitedResource) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule unpaired_release_unlimited, is_scheduled=true, replica_count=2

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
}

ar_comp {
  p = f32[8] parameter(0)
  ROOT ar = f32[8] all-reduce(p), to_apply=add_f32, replica_groups={{0,1}}
}

while_cond {
  state = (((f32[8]), f32[8], u32[])) parameter(0)
  ROOT cond = pred[] constant(false)
}

while_body {
  state = (((f32[8]), f32[8], u32[])) parameter(0)
  pending = ((f32[8]), f32[8], u32[]) get-tuple-element(state), index=0
  unpaired_done = f32[8] async-done(pending), calls=ar_comp
  next_start = ((f32[8]), f32[8], u32[]) async-start(unpaired_done), calls=ar_comp
  ROOT next_state = (((f32[8]), f32[8], u32[])) tuple(next_start)
}

ENTRY main {
  p0 = f32[8] parameter(0)
  prologue_start = ((f32[8]), f32[8], u32[]) async-start(p0), calls=ar_comp
  init_state = (((f32[8]), f32[8], u32[])) tuple(prologue_start)
  loop = (((f32[8]), f32[8], u32[])) while(init_state), condition=while_cond, body=while_body
  epilogue_pending = ((f32[8]), f32[8], u32[]) get-tuple-element(loop), index=0
  ROOT epilogue_done = f32[8] async-done(epilogue_pending), calls=ar_comp
}
)hlo";

  for (bool top_down : {false, true}) {
    ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseHloText(kHlo));
    SchedulerConfig config = GetDefaultSchedConfig();
    config.top_down_scheduling = top_down;
    config.all_reduce_overlap_limit = std::numeric_limits<int64_t>::max();
    ASSERT_OK(RunScheduler(hlo_module.get(), config,
                           std::make_unique<ApproximateLatencyEstimator>(),
                           /*async_tracker=*/nullptr,
                           /*legalizer_config=*/nullptr,
                           /*skip_async_collective_creator=*/true));
  }
}

// Verifies that occupying a kInOrder resource with an INT64_MAX limit still
// decrements available capacity below total capacity so a nested synchronous
// call using the same resource is not scheduled inside the outer async range.
TEST_F(LatencyHidingSchedulerTest,
       UnlimitedInOrderResourceBlocksNestedCallOverlap) {
  class InOrderAsyncTracker : public AsyncTracker {
   public:
    using AsyncTracker::AsyncTracker;

    int64_t GetNumTargetDefinedResources() const override { return 1; }

    int64_t GetNumAvailableResources(int64_t resource_type) const override {
      if (resource_type == GetTargetDefinedResourceTypeBegin()) {
        return std::numeric_limits<int64_t>::max();
      }
      return AsyncTracker::GetNumAvailableResources(resource_type);
    }

    ResourceHazardType GetResourceHazardType(
        int64_t resource_type) const override {
      if (resource_type == GetTargetDefinedResourceTypeBegin()) {
        return ResourceHazardType::kInOrder;
      }
      return AsyncTracker::GetResourceHazardType(resource_type);
    }

    ResourcesVector GetResourcesFromInstructionImpl(
        const HloInstruction& hlo) const override {
      ResourcesVector rv = AsyncTracker::GetResourcesFromInstructionImpl(hlo);
      const int64_t resource = GetTargetDefinedResourceTypeBegin();
      if (hlo.opcode() == HloOpcode::kAsyncStart) {
        rv.push_back({resource, config_.top_down_scheduling
                                    ? ResourceUsageType::kResourceOccupy
                                    : ResourceUsageType::kResourceRelease});
      } else if (hlo.opcode() == HloOpcode::kAsyncDone) {
        rv.push_back({resource, config_.top_down_scheduling
                                    ? ResourceUsageType::kResourceRelease
                                    : ResourceUsageType::kResourceOccupy});
      }
      return rv;
    }
  };

  constexpr absl::string_view kHlo = R"hlo(
HloModule inorder_unlimited, is_scheduled=true, replica_count=2

add_f32 {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
}

ar_comp {
  p = f32[128,128] parameter(0)
  ROOT ar = f32[128,128] all-reduce(p), to_apply=add_f32, replica_groups={{0,1}}
}

nested_comp {
  p = f32[128,128] parameter(0)
  inner_start = ((f32[128,128]), f32[128,128], u32[]) async-start(p), calls=ar_comp
  inner_done = f32[128,128] async-done(inner_start), calls=ar_comp
  ROOT d = f32[128,128] dot(inner_done, p), lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY main {
  p0 = f32[128,128] parameter(0)
  p1 = f32[128,128] parameter(1)
  outer_start = ((f32[128,128]), f32[128,128], u32[]) async-start(p0), calls=ar_comp
  nested = f32[128,128] call(p1), to_apply=nested_comp
  outer_done = f32[128,128] async-done(outer_start), calls=ar_comp
  ROOT out = (f32[128,128], f32[128,128]) tuple(outer_done, nested)
}
)hlo";

  for (bool top_down : {false, true}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                         ParseHloText(kHlo));
    SchedulerConfig config = GetDefaultSchedConfig();
    config.top_down_scheduling = top_down;
    config.all_reduce_overlap_limit = std::numeric_limits<int64_t>::max();
    ASSERT_OK(RunScheduler(hlo_module.get(), config,
                           std::make_unique<ApproximateLatencyEstimator>(),
                           std::make_unique<InOrderAsyncTracker>(config),
                           /*legalizer_config=*/nullptr,
                           /*skip_async_collective_creator=*/true));

    const absl::Span<HloInstruction* const> seq =
        hlo_module->schedule()
            .sequence(hlo_module->entry_computation())
            .instructions();
    const int start_idx = GetIndex(seq, "outer_start");
    const int nested_idx = GetIndex(seq, "nested");
    const int done_idx = GetIndex(seq, "outer_done");
    EXPECT_FALSE(start_idx < nested_idx && nested_idx < done_idx)
        << "top_down=" << top_down << " outer_start=" << start_idx
        << " nested=" << nested_idx << " outer_done=" << done_idx;
  }
}

}  // namespace
}  // namespace xla
