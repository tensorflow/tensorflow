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

#include "xla/backends/gpu/hlo/transforms/hlo_scheduling/gpu_latency_hiding_scheduler.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/sol_latency_estimator.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_domain.h"
#include "xla/backends/gpu/hlo/transforms/hlo_scheduling/gpu_hlo_schedule.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h"
#include "xla/hlo/transforms/hlo_scheduling/profile_guided_latency_estimator.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo_module_config.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/tsl/platform/errors.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Property;
using ::testing::UnorderedElementsAre;

int GetIndexByName(absl::Span<HloInstruction* const> instruction_sequence,
                   absl::string_view hlo_name) {
  return absl::c_find_if(instruction_sequence,
                         [hlo_name](HloInstruction* instruction) {
                           return instruction->name() == hlo_name;
                         }) -
         instruction_sequence.begin();
}

// TODO(b/346918304): Separate relevant tests from gpu_hlo_schedule_test.cc
// into broader GPU scheduling related tests vs. tests related to components of
// GPU LHS.

class GpuLatencyHidingSchedulerBaseTest
    : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<HloModule*> ScheduleModule(
      HloModule* module, int64_t num_parallel_resources = 1,
      DebugOptions::PGLEStrictnessLevel strictness =
          DebugOptions::PGLE_STRICTNESS_LEVEL_ERROR,
      bool enable_early_collective_start = false,
      bool enable_selective_memcpy_overlap = false) {
    stream_executor::DeviceDescription gpu_device_info =
        TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
    GpuAliasInfo alias_info(gpu_device_info);
    DebugOptions& options = module->mutable_config().mutable_debug_options();
    options.set_xla_gpu_experimental_parallel_collective_overlap_limit(
        num_parallel_resources);
    options.set_xla_gpu_experimental_collective_start_as_early_as_possible(
        enable_early_collective_start);
    options.set_xla_gpu_experimental_enable_selective_memcpy_overlap(
        enable_selective_memcpy_overlap);
    options.set_xla_gpu_pgle_accuracy_checker(strictness);

    ABSL_RETURN_IF_ERROR(ScheduleGpuModule(module, /*pointer_size=*/8,
                                      gpu_device_info, &mlir_context_,
                                      &alias_info)
                        .status());
    return module;
  }

  HloModuleConfig GetModuleConfig(
      absl::string_view fdo_profile,
      DebugOptions::PipelineParallelismOptLevel pipeline_parallelism_opt_level =
          DebugOptions::PIPELINE_PARALLELISM_OPT_LEVEL_DISABLE) {
    HloModuleConfig config;
    DebugOptions debug_options = GetDebugOptionsForTest();
    debug_options.set_xla_gpu_enable_latency_hiding_scheduler(true);
    debug_options.set_xla_gpu_experimental_pipeline_parallelism_opt_level(
        pipeline_parallelism_opt_level);
    config.set_debug_options(debug_options);
    config.set_fdo_profile(fdo_profile);
    return config;
  }

  mlir::MLIRContext mlir_context_;
};

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       GPUProfileStatisticsAggregatorDoesNotCountMissingNoops) {
  GPUProfileStatisticsAggregator aggregator;
  ProfileStatisticsAggregator::Statistics before_stats = aggregator.GetStats();

  ASSERT_EQ(before_stats.missing_instructions.size(), 0);
  ASSERT_EQ(before_stats.found_instructions_count, 0);

  absl::string_view kFdoProfile = "";
  absl::string_view kHloModule = R"(
    HloModule m

    ENTRY main {
      parameter0 = f32[] parameter(0)
      parameter1 = f32[32] parameter(1)
      const0 = f32[] constant(42)
      bitcast0 = f32[2,16] bitcast(parameter1)
      partition-id0 = u32[] partition-id()
      replica-id0 = u32[] replica-id()
      tuple0 = (f32[], f32[2,16], u32[], u32[]) tuple(parameter0, bitcast0,
          partition-id0, replica-id0)
      opt-barrier = (f32[], f32[2,16], u32[], u32[]) opt-barrier(tuple0)
      ROOT _ = get-tuple-element(opt-barrier), index=0
    }
  )";

  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    aggregator.HandleMissingInstructionCost(*instr);

    ProfileStatisticsAggregator::Statistics after_stats = aggregator.GetStats();
    EXPECT_EQ(after_stats.missing_instructions.size(), 0);
    EXPECT_EQ(after_stats.found_instructions_count, 0);
  }
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       GPUProfileStatisticsAggregatorDoesNotCountAllocateBuffer) {
  GPUProfileStatisticsAggregator aggregator;
  absl::string_view kHloModule = R"(
    HloModule m

    ENTRY main {
      empty = f32[32] custom-call(), custom_call_target="AllocateBuffer"
      ROOT work = f32[32] custom-call(empty), custom_call_target="work"
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));

  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    aggregator.HandleMissingInstructionCost(*instr);
  }
  EXPECT_THAT(aggregator.GetStats().missing_instructions,
              UnorderedElementsAre(Property(&HloInstruction::name, "work")));
}

// The GPU runtime runs the body of a loop with a known trip count without
// evaluating its condition.
TEST_F(GpuLatencyHidingSchedulerBaseTest,
       GPUProfileStatisticsAggregatorDoesNotCountUnevaluatedLoopConditions) {
  GPUProfileStatisticsAggregator aggregator;
  absl::string_view kHloModule = R"(
    HloModule m

    cond {
      p = (s32[]) parameter(0)
      i = s32[] get-tuple-element(p), index=0
      c = s32[] constant(4)
      ROOT lt = pred[] compare(i, c), direction=LT
    }

    body {
      p = (s32[]) parameter(0)
      i = s32[] get-tuple-element(p), index=0
      one = s32[] constant(1)
      add = s32[] add(i, one)
      ROOT t = (s32[]) tuple(add)
    }

    ENTRY main {
      zero = s32[] constant(0)
      init = (s32[]) tuple(zero)
      ROOT loop = (s32[]) while(init), condition=cond, body=body,
          backend_config={"known_trip_count":{"n":"4"}}
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));

  aggregator.HandleMissingInstructionCost(*FindInstruction(module.get(), "lt"));
  EXPECT_THAT(aggregator.GetStats().missing_instructions, IsEmpty());
}

// A condition shared by several loops is only unevaluated if every one of them
// has a known trip count.
TEST_F(GpuLatencyHidingSchedulerBaseTest,
       GPUProfileStatisticsAggregatorHandlesSharedLoopConditions) {
  GPUProfileStatisticsAggregator aggregator;
  absl::string_view kHloModule = R"(
    HloModule m

    cond_all_known {
      p = (s32[]) parameter(0)
      i = s32[] get-tuple-element(p), index=0
      c = s32[] constant(4)
      ROOT lt.0 = pred[] compare(i, c), direction=LT
    }

    cond_some_known {
      p = (s32[]) parameter(0)
      i = s32[] get-tuple-element(p), index=0
      c = s32[] constant(4)
      ROOT lt.1 = pred[] compare(i, c), direction=LT
    }

    body {
      p = (s32[]) parameter(0)
      i = s32[] get-tuple-element(p), index=0
      one = s32[] constant(1)
      add = s32[] add(i, one)
      ROOT t = (s32[]) tuple(add)
    }

    ENTRY main {
      zero = s32[] constant(0)
      init = (s32[]) tuple(zero)
      loop.0 = (s32[]) while(init), condition=cond_all_known, body=body,
          backend_config={"known_trip_count":{"n":"4"}}
      loop.1 = (s32[]) while(init), condition=cond_all_known, body=body,
          backend_config={"known_trip_count":{"n":"4"}}
      loop.2 = (s32[]) while(init), condition=cond_some_known, body=body,
          backend_config={"known_trip_count":{"n":"4"}}
      loop.3 = (s32[]) while(init), condition=cond_some_known, body=body
      ROOT t = ((s32[]), (s32[]), (s32[]), (s32[])) tuple(loop.0, loop.1,
          loop.2, loop.3)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));

  aggregator.HandleMissingInstructionCost(
      *FindInstruction(module.get(), "lt.0"));
  aggregator.HandleMissingInstructionCost(
      *FindInstruction(module.get(), "lt.1"));
  EXPECT_THAT(aggregator.GetStats().missing_instructions,
              UnorderedElementsAre(Property(&HloInstruction::name, "lt.1")));
}

// Without a known trip count the GPU runtime evaluates the condition on every
// iteration, so it should have been profiled. That holds whether the loop has
// no backend config or one that knows other properties of the loop.
TEST_F(GpuLatencyHidingSchedulerBaseTest,
       GPUProfileStatisticsAggregatorCountsEvaluatedLoopConditions) {
  GPUProfileStatisticsAggregator aggregator;
  absl::string_view kHloModule = R"(
    HloModule m

    cond_no_config {
      p = (s32[]) parameter(0)
      i = s32[] get-tuple-element(p), index=0
      c = s32[] constant(4)
      ROOT lt.0 = pred[] compare(i, c), direction=LT
    }

    cond_init_step {
      p = (s32[]) parameter(0)
      i = s32[] get-tuple-element(p), index=0
      c = s32[] constant(4)
      ROOT lt.1 = pred[] compare(i, c), direction=LT
    }

    body.0 {
      p = (s32[]) parameter(0)
      i = s32[] get-tuple-element(p), index=0
      one = s32[] constant(1)
      add.0 = s32[] add(i, one)
      ROOT t = (s32[]) tuple(add.0)
    }

    body.1 {
      p = (s32[]) parameter(0)
      i = s32[] get-tuple-element(p), index=0
      one = s32[] constant(1)
      add.1 = s32[] add(i, one)
      ROOT t = (s32[]) tuple(add.1)
    }

    ENTRY main {
      zero = s32[] constant(0)
      init = (s32[]) tuple(zero)
      loop_no_config = (s32[]) while(init), condition=cond_no_config,
          body=body.0
      loop_init_step = (s32[]) while(init), condition=cond_init_step,
          body=body.1,
          backend_config={"known_init_step":{"init":"0","step":"1"}}
      ROOT t = ((s32[]), (s32[])) tuple(loop_no_config, loop_init_step)
    }
  )";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));

  aggregator.HandleMissingInstructionCost(
      *FindInstruction(module.get(), "lt.0"));
  aggregator.HandleMissingInstructionCost(
      *FindInstruction(module.get(), "lt.1"));
  EXPECT_THAT(aggregator.GetStats().missing_instructions,
              UnorderedElementsAre(Property(&HloInstruction::name, "lt.0"),
                                   Property(&HloInstruction::name, "lt.1")));
}

// Copies are not fusion wrapped. We ran a fusion wrapper prior to scheduling
// which wrapped copies and some copies were prevented from copy elision by copy
// insertion pass which runs after scheduling. Potentially we might end up with
// unrecognized instructions at scheduling time.
//
// See b/373800086 for more context.
TEST_F(GpuLatencyHidingSchedulerBaseTest,
       GPUProfileStatisticsAggregatorDoesNotCountCopies) {
  GPUProfileStatisticsAggregator aggregator;
  ProfileStatisticsAggregator::Statistics before_stats = aggregator.GetStats();

  ASSERT_EQ(before_stats.missing_instructions.size(), 0);
  ASSERT_EQ(before_stats.found_instructions_count, 0);

  absl::string_view kFdoProfile = "";
  absl::string_view kHloModule = R"(
    HloModule m

    ENTRY main {
      parameter.0 = f32[] parameter(0)
      ROOT copy.0 = copy(parameter.0)
    }
  )";

  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    aggregator.HandleMissingInstructionCost(*instr);

    ProfileStatisticsAggregator::Statistics after_stats = aggregator.GetStats();
    EXPECT_EQ(after_stats.missing_instructions.size(), 0);
    EXPECT_EQ(after_stats.found_instructions_count, 0);
  }
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       GPUProfileStatisticsAggregatorCountsMissingInstruction) {
  GPUProfileStatisticsAggregator aggregator;
  ProfileStatisticsAggregator::Statistics before_stats = aggregator.GetStats();

  ASSERT_EQ(before_stats.missing_instructions.size(), 0);
  ASSERT_EQ(before_stats.found_instructions_count, 0);

  absl::string_view kFdoProfile = R"pb(
    costs { name: "dot0" cost_us: 100.0 }
  )pb";
  absl::string_view kHloModule = R"(
    HloModule m

    ENTRY main {
      parameter0 = f32[] parameter(0)
      parameter1 = f32[32] parameter(1)
      const0 = f32[] constant(42)
      add0 = f32[] add(parameter0, const0)
      bitcast0 = f32[2,16] bitcast(parameter1)
      tuple0 = (f32[], f32[2,16]) tuple(add0, bitcast0)
      ROOT _ = get-tuple-element(tuple0), index=0
    }
  )";

  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    aggregator.HandleMissingInstructionCost(*instr);
  }
  ProfileStatisticsAggregator::Statistics after_stats = aggregator.GetStats();
  EXPECT_EQ(after_stats.missing_instructions.size(), 1);
  EXPECT_EQ((*after_stats.missing_instructions.begin())->opcode(),
            HloOpcode::kAdd);
  EXPECT_EQ(after_stats.found_instructions_count, 0);
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       GPUProfileStatisticsAggregatorCountsMissingAsyncPairs) {
  GPUProfileStatisticsAggregator aggregator;
  ProfileStatisticsAggregator::Statistics before_stats = aggregator.GetStats();

  ASSERT_EQ(before_stats.missing_instructions.size(), 0);
  ASSERT_EQ(before_stats.found_instructions_count, 0);

  absl::string_view kFdoProfile = "";
  absl::string_view kHloModule = R"(
    HloModule m

    reduce {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT _ = f32[] add(x, y)
    }

    ENTRY main {
      p0 = f32[] parameter(0)
      p1 = f32[2] parameter(1)
      ar_0 = f32[] all-reduce-start(p0), to_apply=reduce
      ar_1 = f32[] all-reduce-done(ar_0)
      rs_0 = ((f32[2]), f32[1]) reduce-scatter-start(p1), to_apply=reduce,
          dimensions={0}
      rs_1 = f32[1] reduce-scatter-done(rs_0)
      ag_0 = (f32[2], f32[4]) all-gather-start(p1), replica_groups={{0,1}},
          dimensions={0}
      ag_1 = f32[4] all-gather-done(ag_0)
      ROOT _ = (f32[], f32[1], f32[4]) tuple(ar_1, rs_1, ag_1)
    }
  )";

  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    for (const HloInstruction* user : instr->users()) {
      aggregator.HandleMissingInstructionLatency(*instr, *user);
    }
  }
  ProfileStatisticsAggregator::Statistics after_stats = aggregator.GetStats();
  EXPECT_EQ(after_stats.found_instructions_count, 0);
  EXPECT_EQ(after_stats.missing_instructions.size(), 3);
  EXPECT_THAT(
      after_stats.missing_instructions,
      UnorderedElementsAre(
          Property(&HloInstruction::opcode, HloOpcode::kAllReduceStart),
          Property(&HloInstruction::opcode, HloOpcode::kAsyncStart),
          Property(&HloInstruction::opcode, HloOpcode::kAllGatherStart)));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       ScheduleGpuModuleErrorsOutOnMissingInstrucitonsForAWhileLoopBody) {
  absl::string_view kFdoProfile = R"pb(
    costs { name: "dot0" cost_us: 100.0 }
  )pb";
  absl::string_view kHloModule = R"(
    HloModule m

    loop_body {
      p = (u32[], f32[1]) parameter(0)
      t0 = u32[] get-tuple-element(p), index=0
      t1 = f32[1] get-tuple-element(p), index=1
      add0 = f32[1] add(t1, t1)
      ROOT _ = (u32[],f32[1]) tuple(t0,t1)
    }

    loop_cond {
      p1 = (u32[], f32[1]) parameter(0)
      count = u32[] get-tuple-element(p1), index=0
      ub = u32[] constant(2)
      ROOT _ = pred[] compare(count, ub), direction=LT
    }

    ENTRY main {
      p2 = f32[1] parameter(0)
      ind = u32[] constant(1)
      t = (u32[],f32[1]) tuple(ind,p2)
      w = (u32[],f32[1]) while(t), body=loop_body, condition=loop_cond
      ROOT _ = f32[1] get-tuple-element(w), index=1
    }
  )";
  auto config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_THAT(ScheduleModule(module.get()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       ScheduleGpuModuleErrorsOutOnMissingInstrucitonsForAnEntryComputation) {
  absl::string_view kFdoProfile = R"pb(
    costs { name: "dot0" cost_us: 100.0 }
  )pb";
  absl::string_view kHloModule = R"(
    HloModule m

    ENTRY main {
      p0 = f32[1] parameter(0)
      ROOT add0 = f32[1] add(p0,p0)
    }
  )";
  auto config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_THAT(ScheduleModule(module.get()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       ScheduleGpuModulePassesOnFullFDOProfile) {
  absl::string_view kFdoProfile = R"pb(
    costs { name: "add0" cost_us: 100.0 }
  )pb";
  absl::string_view kHloModule = R"(
    HloModule m

    ENTRY main {
      p0 = f32[1] parameter(0)
      ROOT add0 = f32[1] add(p0,p0)
    }
  )";
  auto config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_OK(ScheduleModule(module.get()));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       MultipleParallelResourceShouldOverlapCollectives) {
  absl::string_view kFdoProfile = R"pb(
    costs { name: "add_0" cost_us: 100000.0 }
    costs { name: "ar_0" cost_us: 10.0 }
    costs { name: "rs_0" cost_us: 10.0 }
  )pb";
  ;
  absl::string_view kHloModule = R"(
    HloModule m

    reduce {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT _ = f32[] add(x, y)
    }

    ENTRY main {
      p0 = f32[] parameter(0)
      p1 = f32[2] parameter(1)
      p2 = f32[2] parameter(2)
      ar_0 = f32[] all-reduce-start(p0), to_apply=reduce
      ar_1 = f32[] all-reduce-done(ar_0)
      rs_0 = ((f32[2]), f32[1]) reduce-scatter-start(p1), to_apply=reduce,
          dimensions={0}
      rs_1 = f32[1] reduce-scatter-done(rs_0)
      add_0 = f32[2] add(p1, p2)
      ROOT _ = (f32[], f32[1], f32[2]) tuple(ar_1, rs_1, add_0)
    }
  )";

  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/2));
  const HloSchedule& schedule = module->schedule();
  std::vector<HloInstruction*> instruction_sequence =
      schedule.sequence(module->entry_computation()).instructions();
  // Since we allow 2 collectives in-flight, we should expect this pattern:
  // ar(rs)-start -> rs(ar)-start -> add -> ar(rs)-done -> rs(ar)-done
  EXPECT_TRUE(GetIndexByName(instruction_sequence, "ar_0") <
                  GetIndexByName(instruction_sequence, "rs_1") &&
              GetIndexByName(instruction_sequence, "rs_0") <
                  GetIndexByName(instruction_sequence, "ar_1"));
  EXPECT_TRUE(GetIndexByName(instruction_sequence, "add_0") >
                  GetIndexByName(instruction_sequence, "ar_0") &&
              GetIndexByName(instruction_sequence, "add_0") >
                  GetIndexByName(instruction_sequence, "rs_0") &&
              GetIndexByName(instruction_sequence, "add_0") <
                  GetIndexByName(instruction_sequence, "ar_1") &&
              GetIndexByName(instruction_sequence, "add_0") <
                  GetIndexByName(instruction_sequence, "rs_1"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       AllToAllAndGemmOverlapWithSolCostModel) {
  // Verify SoL cost model successfully enables all-to-all overlap with compute.
  absl::string_view kHloModule = R"(
    HloModule m, replica_count=16

    async_a2a {
      param = f32[2048,2048] parameter(0)
      ROOT a2a_inner = f32[2048,2048] all-to-all(param), dimensions={0},
        replica_groups={{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}}
    }

    ENTRY main {
      lhs = f32[8192,8192] parameter(0)
      rhs = f32[8192,8192] parameter(1)
      comm = f32[2048,2048] parameter(2)
      compute = f32[8192,8192] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
      a2a = ((f32[2048,2048]), f32[2048,2048]) async-start(comm), calls=async_a2a
      a2a_done = f32[2048,2048] async-done(a2a)
      ROOT tuple = (f32[2048,2048], f32[8192,8192]) tuple(a2a_done, compute)
    }
  )";

  HloModuleConfig config = GetModuleConfig("");
  DebugOptions& debug_options = config.mutable_debug_options();
  debug_options.set_xla_gpu_enable_latency_hiding_scheduler(true);
  debug_options.set_xla_gpu_enable_analytical_sol_latency_estimator(true);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  ASSERT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/1));

  const auto& sequence =
      module->schedule().sequence(module->entry_computation()).instructions();
  int64_t a2a_idx = GetIndexByName(sequence, "a2a");
  int64_t compute_idx = GetIndexByName(sequence, "compute");
  int64_t a2a_done_idx = GetIndexByName(sequence, "a2a_done");

  // Check that overlap occurs: a2a < compute < a2a_done
  EXPECT_LT(a2a_idx, compute_idx);
  EXPECT_LT(compute_idx, a2a_done_idx);
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       CollectiveDomainsPreventDeviceOverlap) {
  absl::string_view kFdoProfile = R"pb(
    costs { name: "add_0" cost_us: 100000.0 }
    costs { name: "ar_0" cost_us: 10.0 }
    costs { name: "rs_0" cost_us: 10.0 }
  )pb";
  ;
  absl::string_view kHloModule = R"(
    HloModule m

    reduce {
      x = f32[] parameter(0)
      y = f32[] parameter(1)
      ROOT _ = f32[] add(x, y)
    }

    ENTRY main {
      p0 = f32[] parameter(0)
      p1 = f32[2] parameter(1)
      p2 = f32[2] parameter(2)
      ar_0 = f32[] all-reduce-start(p0), to_apply=reduce, replica_groups={{0,1}}
      ar_1 = f32[] all-reduce-done(ar_0)
      rs_0 = ((f32[2]), f32[1]) reduce-scatter-start(p1), to_apply=reduce,
          dimensions={0}, replica_groups={{0, 1}}
      rs_1 = f32[1] reduce-scatter-done(rs_0)
      add_0 = f32[2] add(p1, p2)
      ROOT _ = (f32[], f32[1], f32[2]) tuple(ar_1, rs_1, add_0)
    }
  )";

  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  config.set_replica_count(2);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  HloInstruction* all_reduce_start = FindInstruction(module.get(), "ar_0");
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig backend_config,
                       all_reduce_start->backend_config<GpuBackendConfig>());
  backend_config.mutable_collective_backend_config()->set_communication_domain(
      kScaleUpFabricCollectiveDomain);
  ASSERT_OK(all_reduce_start->set_backend_config(backend_config));

  EXPECT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/2));
  const HloSchedule& schedule = module->schedule();
  std::vector<HloInstruction*> instruction_sequence =
      schedule.sequence(module->entry_computation()).instructions();
  // AR and RS have two ranks in common so cannot be overlapped, expect pattern:
  // rs(ar)-start -> add -> rs(ar)-done -> ar(rs)-start -> ar(rs)-done
  EXPECT_TRUE(GetIndexByName(instruction_sequence, "ar_1") <
                  GetIndexByName(instruction_sequence, "rs_0") ||
              GetIndexByName(instruction_sequence, "rs_1") <
                  GetIndexByName(instruction_sequence, "ar_0"));
  EXPECT_TRUE((GetIndexByName(instruction_sequence, "ar_0") <
                   GetIndexByName(instruction_sequence, "add_0") &&
               GetIndexByName(instruction_sequence, "add_0") <
                   GetIndexByName(instruction_sequence, "ar_1")) ||
              (GetIndexByName(instruction_sequence, "rs_0") <
                   GetIndexByName(instruction_sequence, "add_0") &&
               GetIndexByName(instruction_sequence, "add_0") <
                   GetIndexByName(instruction_sequence, "rs_1")));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest, SchedulePipelinedSendRecvsLate) {
  absl::string_view kHloModule = R"(
  HloModule m

  while_condition {
    tuple = ((f32[16,16], u32[], token[]), (f32[16,16], u32[], token[]),
        f32[16,16], u32[]) parameter(0)
    i = get-tuple-element(tuple), index=3
    n = u32[] constant(13)
    ROOT predicate = pred[] compare(i, n), direction=LT
  }

  while_body {
    tuple = ((f32[16,16], u32[], token[]), (f32[16,16], u32[], token[]),
        f32[16,16], u32[]) parameter(0)
    send_ctx = get-tuple-element(tuple), index=0
    recv_ctx = get-tuple-element(tuple), index=1
    some_arg = get-tuple-element(tuple), index=2
    i = get-tuple-element(tuple), index=3
    some_res = f32[16,16] dot(some_arg, some_arg), lhs_contracting_dims={0},
        rhs_contracting_dims={1}
    recv_done = (f32[16], token[]) recv-done(recv_ctx),
        frontend_attributes={
        _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
    send_done = token[] send-done(send_ctx), frontend_attributes={
        _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
    after_all = token[] after-all()
    send_ctx_ = (f32[16,16], u32[], token[]) send(some_arg, after_all),
        frontend_attributes={
        _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}},
        control-predecessors={send_done}
    recv_ctx_ = (f32[16,16], u32[], token[]) recv(after_all),
        frontend_attributes={
        _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}},
        control-predecessors={recv_done}
    c1 = u32[] constant(1)
    i_ = add(i, c1)
    ROOT tuple_ = ((f32[16,16], u32[], token[]), (f32[16,16], u32[], token[]),
        f32[16,16], u32[]) tuple(send_ctx_, recv_ctx_, some_res, i_)
  }


  ENTRY main {
    some_arg = f32[16,16] parameter(0)
    after_all = token[] after-all()
    send_ctx = (f32[16,16], u32[], token[]) send(some_arg, after_all),
        frontend_attributes={
        _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
    recv_ctx = (f32[16,16], u32[], token[]) recv(after_all),
        frontend_attributes={
        _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
    c0 = u32[] constant(0)
    tuple = ((f32[16,16], u32[], token[]), (f32[16,16], u32[], token[]),
        f32[16,16], u32[])
        tuple(send_ctx, recv_ctx, some_arg, c0)
    tuple_ = ((f32[16,16], u32[], token[]), (f32[16,16], u32[], token[]),
        f32[16,16], u32[])
        while(tuple), body=while_body, condition=while_condition
    send_ctx_ = (f32[16,16], u32[], token[]) get-tuple-element(tuple_), index=0
    recv_ctx_ = (f32[16,16], u32[], token[]) get-tuple-element(tuple_), index=1
    recv_done = (f32[16], token[]) recv-done(recv_ctx_), frontend_attributes={
        _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
    send_done = token[] send-done(send_ctx_), frontend_attributes={
        _xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}}}
  }
  )";

  absl::string_view kFdoProfile = "";
  HloModuleConfig config = GetModuleConfig(
      kFdoProfile, /*pipeline_parallelism_opt_level=*/DebugOptions::
          PIPELINE_PARALLELISM_OPT_LEVEL_ENABLE);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_OK(
      ScheduleModule(module.get(), /*num_parallel_resources=*/2,
                     /*strictness=*/DebugOptions::PGLE_STRICTNESS_LEVEL_OFF));
  const HloSchedule& schedule = module->schedule();
  VLOG(3) << module->schedule().ToString();

  // Expect send/recv and send/recv-done to be scheduled late so that they
  // appear at the top of the while loop body. This is to ensure their execution
  // overlaps with the present compute.
  HloComputation* while_body = FindComputation(module.get(), "while_body");
  std::vector<HloInstruction*> while_body_instrs =
      schedule.sequence(while_body).instructions();

  // Expect: `recv_ctx` -> `recv_done` -> `recv_ctx_` -> `some_res`
  EXPECT_LT(GetIndexByName(while_body_instrs, "recv_ctx"),
            GetIndexByName(while_body_instrs, "recv_done"));
  EXPECT_LT(GetIndexByName(while_body_instrs, "recv_done"),
            GetIndexByName(while_body_instrs, "recv_ctx_"));
  EXPECT_LT(GetIndexByName(while_body_instrs, "recv_ctx_"),
            GetIndexByName(while_body_instrs, "some_res"));

  // Expect: `send_ctx` -> `send_done` -> `send_ctx_` -> `some_res`
  EXPECT_LT(GetIndexByName(while_body_instrs, "send_ctx"),
            GetIndexByName(while_body_instrs, "send_done"));
  EXPECT_LT(GetIndexByName(while_body_instrs, "send_done"),
            GetIndexByName(while_body_instrs, "send_ctx_"));
  EXPECT_LT(GetIndexByName(while_body_instrs, "send_ctx_"),
            GetIndexByName(while_body_instrs, "some_res"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       ScheduleAnnotatedCollectivesOnP2PResource) {
  absl::string_view kHloModule = R"(
    HloModule test

    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT result = f32[] add(lhs, rhs)
    }

    ENTRY main {
      param = f32[64] parameter(0)
      after_all = token[] after-all()

      // Recv on p2p resource.
      recv_start = (f32[64], u32[], token[]) recv(after_all),
          frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}},_xla_gpu_collective_stream="p2p"}
      recv_done = (f32[64], token[]) recv-done(recv_start)
      recv_data = f32[64] get-tuple-element(recv_done), index=0

      // Send on p2p resource.
      send_start = (f32[64], u32[], token[]) send(param, after_all),
          frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}},_xla_gpu_collective_stream="p2p"}
      send_done = token[] send-done(send_start)

      // Collective-permute on p2p resource.
      cp_start = (f32[64], f32[64], u32[], u32[])
          collective-permute-start(recv_data),
          source_target_pairs={{0,1},{1,2},{2,3},{3,0}}, channel_id=1,
          frontend_attributes={_xla_gpu_collective_stream="p2p"}
      cp_done = f32[64]collective-permute-done(cp_start)

      // All-reduce on uncontested collective resource.
      ar_start = f32[64] all-reduce-start(param), to_apply=add
      ar_done = f32[64] all-reduce-done(ar_start)

      ROOT tuple = (f32[64], f32[64]) tuple(cp_done, ar_done)
    }
  )";

  // Make it attractive for the AR to overlap with all that is possible.
  absl::string_view kFdoProfile = R"pb(
    costs { name: "ar_start" cost_us: 1000000.0 }
  )pb";
  HloModuleConfig config = GetModuleConfig(
      kFdoProfile, /*pipeline_parallelism_opt_level=*/DebugOptions::
          PIPELINE_PARALLELISM_OPT_LEVEL_ENABLE);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/1,
                           DebugOptions::PGLE_STRICTNESS_LEVEL_OFF));
  const HloSchedule& schedule = module->schedule();

  VLOG(3) << module->schedule().ToString();
  HloComputation* main_computation = FindComputation(module.get(), "main");
  std::vector<HloInstruction*> main_instructions =
      schedule.sequence(main_computation).instructions();

  // Expect the ar to overlap with p2p communication for recv and
  // collective-permute. Note the send is scheduled last as it is not explored
  // from the computations root. We expect this schedule:
  //   - send_start
  //   - send_done
  //   - ar_start
  //   - recv_start
  //   - recv_done
  //   - recv_data
  //   - cp_start
  //   - cp_done
  //   - ar_done
  //   - tuple
  EXPECT_LT(GetIndexByName(main_instructions, "send_start"),
            GetIndexByName(main_instructions, "send_done"));
  EXPECT_LT(GetIndexByName(main_instructions, "send_done"),
            GetIndexByName(main_instructions, "ar_start"));
  EXPECT_LT(GetIndexByName(main_instructions, "ar_start"),
            GetIndexByName(main_instructions, "recv_start"));
  EXPECT_LT(GetIndexByName(main_instructions, "recv_start"),
            GetIndexByName(main_instructions, "recv_done"));
  EXPECT_LT(GetIndexByName(main_instructions, "recv_done"),
            GetIndexByName(main_instructions, "recv_data"));
  EXPECT_LT(GetIndexByName(main_instructions, "recv_data"),
            GetIndexByName(main_instructions, "cp_start"));
  EXPECT_LT(GetIndexByName(main_instructions, "cp_start"),
            GetIndexByName(main_instructions, "cp_done"));
  EXPECT_LT(GetIndexByName(main_instructions, "cp_done"),
            GetIndexByName(main_instructions, "ar_done"));
  EXPECT_LT(GetIndexByName(main_instructions, "ar_done"),
            GetIndexByName(main_instructions, "tuple"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest, ScheduleP2PWithMultipliers) {
  absl::string_view kHloModule = R"(
    HloModule test, num_partitions=4

    ENTRY main {
      p0 = f32[64] parameter(0)
      p1 = f32[64] parameter(1)
      p2 = f32[64] parameter(2)

      // Send on p2p resource.
      after_all = token[] after-all()
      send_start = (f32[64], u32[], token[]) send(p0, after_all),
          frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}},_xla_gpu_collective_stream="p2p"}
      send_done = token[] send-done(send_start)

      // Collective-permute on p2p resource.
      cp_start = (f32[64], f32[64], u32[], u32[])
          collective-permute-start(p1),
          source_target_pairs={{0,1},{1,2},{2,3},{3,0}}, channel_id=1,
          frontend_attributes={_xla_gpu_collective_stream="p2p"},
          control-predecessors={send_done}
      cp_done = f32[64] collective-permute-done(cp_start)

      // Multiple "expensive" ops to overlap with.
      add_0 = f32[64] add(p2, p2)
      add_1 = f32[64] add(add_0, add_0)
      add_2 = f32[64] add(add_1, add_1)

      // Recv on p2p resource.
      recv_start = (f32[64], u32[], token[]) recv(after_all),
          frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}},_xla_gpu_collective_stream="p2p"},
          control-predecessors={cp_done}
      recv_done = (f32[64], token[]) recv-done(recv_start)
      recv_data = f32[64] get-tuple-element(recv_done), index=0

      ROOT tuple = (f32[64], f32[64]) tuple(cp_done, add_2)
    }
  )";

  // Set the expense for adds so that they will overlap with the send,
  // collective-permute, and recv of these same latency cost.
  absl::string_view kFdoProfile = R"pb(
    costs { name: "add_0" cost_us: 5120000.0 }
    costs { name: "add_1" cost_us: 100000.0 }
    costs { name: "add_2" cost_us: 30000.0 }
  )pb";
  HloModuleConfig config = GetModuleConfig(
      kFdoProfile, /*pipeline_parallelism_opt_level=*/DebugOptions::
          PIPELINE_PARALLELISM_OPT_LEVEL_ENABLE);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/1,
                           DebugOptions::PGLE_STRICTNESS_LEVEL_OFF));
  const HloSchedule& schedule = module->schedule();

  VLOG(3) << module->schedule().ToString();
  HloComputation* main_computation = FindComputation(module.get(), "main");
  std::vector<HloInstruction*> main_instructions =
      schedule.sequence(main_computation).instructions();

  // Expect each add op to overlap with one of the collectives: send,
  // collective-permute, and recv.
  //   - send_start
  //   - add_0
  //   - send_done
  //   - cp_start
  //   - add_1
  //   - cp_done
  //   - recv_start
  //   - add_2
  //   - recv_done
  EXPECT_LT(GetIndexByName(main_instructions, "send_start"),
            GetIndexByName(main_instructions, "add_0"));
  EXPECT_LT(GetIndexByName(main_instructions, "add_0"),
            GetIndexByName(main_instructions, "send_done"));
  EXPECT_LT(GetIndexByName(main_instructions, "send_done"),
            GetIndexByName(main_instructions, "cp_start"));
  EXPECT_LT(GetIndexByName(main_instructions, "cp_start"),
            GetIndexByName(main_instructions, "add_1"));
  EXPECT_LT(GetIndexByName(main_instructions, "add_1"),
            GetIndexByName(main_instructions, "cp_done"));
  EXPECT_LT(GetIndexByName(main_instructions, "cp_done"),
            GetIndexByName(main_instructions, "recv_start"));
  EXPECT_LT(GetIndexByName(main_instructions, "recv_start"),
            GetIndexByName(main_instructions, "add_2"));
  EXPECT_LT(GetIndexByName(main_instructions, "add_2"),
            GetIndexByName(main_instructions, "recv_done"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       ScheduleP2P32PartitionsWithMultipliers) {
  absl::string_view kHloModule = R"(
    HloModule test, num_partitions=32

    ENTRY main {
      p0 = f32[64] parameter(0)
      p1 = f32[64] parameter(1)
      p2 = f32[64] parameter(2)

      // Send on p2p resource.
      after_all = token[] after-all()
      send_start = (f32[64], u32[], token[]) send(p0, after_all),
          frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}},_xla_gpu_collective_stream="p2p"}
      send_done = token[] send-done(send_start)

      // Collective-permute on p2p resource.
      cp_start = (f32[64], f32[64], u32[], u32[])
          collective-permute-start(p1),
          source_target_pairs={{0,1},{1,2},{2,3},{3,0}}, channel_id=1,
          frontend_attributes={_xla_gpu_collective_stream="p2p"},
          control-predecessors={send_done}
      cp_done = f32[64] collective-permute-done(cp_start)

      // Multiple "expensive" ops to overlap with.
      add_0 = f32[64] add(p2, p2)
      add_1 = f32[64] add(add_0, add_0)
      add_2 = f32[64] add(add_1, add_1)

      // Recv on p2p resource.
      recv_start = (f32[64], u32[], token[]) recv(after_all),
          frontend_attributes={_xla_send_recv_source_target_pairs={{0,1},{1,2},{2,3}},_xla_gpu_collective_stream="p2p"},
          control-predecessors={cp_done}
      recv_done = (f32[64], token[]) recv-done(recv_start)
      recv_data = f32[64] get-tuple-element(recv_done), index=0

      ROOT tuple = (f32[64], f32[64]) tuple(cp_done, add_2)
    }
  )";

  // Set the expense for adds so that they will overlap with the send,
  // collective-permute, and recv of these same latency cost.
  absl::string_view kFdoProfile = R"pb(
    costs { name: "add_0" cost_us: 5120000.0 }
    costs { name: "add_1" cost_us: 160000.0 }
    costs { name: "add_2" cost_us: 30000.0 }
  )pb";
  HloModuleConfig config = GetModuleConfig(
      kFdoProfile, /*pipeline_parallelism_opt_level=*/DebugOptions::
          PIPELINE_PARALLELISM_OPT_LEVEL_ENABLE);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/1,
                           DebugOptions::PGLE_STRICTNESS_LEVEL_OFF));
  const HloSchedule& schedule = module->schedule();

  VLOG(3) << module->schedule().ToString();
  HloComputation* main_computation = FindComputation(module.get(), "main");
  std::vector<HloInstruction*> main_instructions =
      schedule.sequence(main_computation).instructions();

  // Expect each add op to overlap with one of the collectives: send,
  // collective-permute, and recv.
  //   - send_start
  //   - add_0
  //   - send_done
  //   - cp_start
  //   - add_1
  //   - cp_done
  //   - recv_start
  //   - add_2
  //   - recv_done
  EXPECT_LT(GetIndexByName(main_instructions, "send_start"),
            GetIndexByName(main_instructions, "add_0"));
  EXPECT_LT(GetIndexByName(main_instructions, "add_0"),
            GetIndexByName(main_instructions, "send_done"));
  EXPECT_LT(GetIndexByName(main_instructions, "send_done"),
            GetIndexByName(main_instructions, "cp_start"));
  EXPECT_LT(GetIndexByName(main_instructions, "cp_start"),
            GetIndexByName(main_instructions, "add_1"));
  EXPECT_LT(GetIndexByName(main_instructions, "add_1"),
            GetIndexByName(main_instructions, "cp_done"));
  EXPECT_LT(GetIndexByName(main_instructions, "cp_done"),
            GetIndexByName(main_instructions, "recv_start"));
  EXPECT_LT(GetIndexByName(main_instructions, "recv_start"),
            GetIndexByName(main_instructions, "add_2"));
  EXPECT_LT(GetIndexByName(main_instructions, "add_2"),
            GetIndexByName(main_instructions, "recv_done"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       ScheduleMultipleParallelResourcesShouldNotCrash) {
  absl::string_view kHloModule = R"(
HloModule test, num_partitions=4

region_1 (Arg_0.2: bf16[], Arg_1.1: bf16[]) -> bf16[] {
  Arg_1.1 = bf16[] parameter(1)
  Arg_0.2 = bf16[] parameter(0)
  ROOT add.0 = bf16[] add(Arg_0.2, Arg_1.1)
}

ENTRY main {
 p0 = f32[64] parameter(0)
 p1 = f32[64] parameter(1)
 p2 = f32[64] parameter(2)
 p3 = f32[64] parameter(3)

 // Allreduce
 all-reduce-start = f32[64] all-reduce-start(p0), channel_id=2, replica_groups={{0,1,2,3}}, to_apply=region_1
 all-reduce-done = f32[64] all-reduce-done(all-reduce-start)

 // Collective-permute
 cp_start = (f32[64], f32[64], u32[], u32[]) collective-permute-start(p1), source_target_pairs={{0,1},{1,2},{2,3},{3,0}}, channel_id=1
 cp_done = f32[64] collective-permute-done(cp_start)

 // Multiple "expensive" ops to overlap with.
 add_0 = f32[64] add(p2, p2)
 add_1 = f32[64] add(add_0, add_0)
 add_2 = f32[64] add(add_1, add_1)

 // All-gather
 ag_start = (f32[64], f32[256]) all-gather-start(p3), replica_groups={{0,1,2,3}}, dimensions={0}
 ag_done = f32[256] all-gather-done(ag_start)

 ROOT tuple = (f32[64], f32[64], f32[64], f32[256]) tuple(all-reduce-done, cp_done, add_2, ag_done)
}
)";

  // Set the expense for adds so that they will overlap with the send,
  // collective-permute, and recv of these same latency cost.
  absl::string_view kFdoProfile = R"pb(
    costs { name: "add_0" cost_us: 5120000.0 }
    costs { name: "add_1" cost_us: 160000.0 }
    costs { name: "add_2" cost_us: 30000.0 }
  )pb";
  HloModuleConfig config = GetModuleConfig(
      kFdoProfile, /*pipeline_parallelism_opt_level=*/DebugOptions::
          PIPELINE_PARALLELISM_OPT_LEVEL_ENABLE);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/4,
                           DebugOptions::PGLE_STRICTNESS_LEVEL_OFF));
  const HloSchedule& schedule = module->schedule();

  HloComputation* main_computation = FindComputation(module.get(), "main");
  std::vector<HloInstruction*> main_instructions =
      schedule.sequence(main_computation).instructions();

  EXPECT_LT(GetIndexByName(main_instructions, "all-reduce-start"),
            GetIndexByName(main_instructions, "cp_done"));
  EXPECT_LT(GetIndexByName(main_instructions, "all-reduce-start"),
            GetIndexByName(main_instructions, "ag_done"));

  EXPECT_LT(GetIndexByName(main_instructions, "cp_start"),
            GetIndexByName(main_instructions, "all-reduce-done"));
  EXPECT_LT(GetIndexByName(main_instructions, "cp_start"),
            GetIndexByName(main_instructions, "ag_done"));

  EXPECT_LT(GetIndexByName(main_instructions, "ag_start"),
            GetIndexByName(main_instructions, "cp_done"));
  EXPECT_LT(GetIndexByName(main_instructions, "all-reduce-start"),
            GetIndexByName(main_instructions, "all-reduce-done"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest, ScheduleDynamicSliceIfMemcpy) {
  absl::string_view kHloModule = R"(
HloModule test, num_partitions=4

%wrapped_dynamic-slice_computation (param_0.45: f32[2,2,2], param_1.42: s32[], param_2.30: s32[], param_3.21: s32[]) -> f32[1,2,2] {
  %param_0.45 = f32[2,2,2]{2,1,0:S(5)} parameter(0)
  %param_1.42 = s32[] parameter(1)
  %param_2.30 = s32[] parameter(2)
  %param_3.21 = s32[] parameter(3)
  ROOT %dynamic-slice.12.1 = f32[1,2,2]{2,1,0} dynamic-slice(%param_0.45, %param_1.42, %param_2.30, %param_3.21), dynamic_slice_sizes={1,2,2}
}

%async_computation (param_0: f32[2,2,2], param_1: s32[], param_2: s32[], param_3: s32[]) -> f32[1,2,2] {
  %param_0 = f32[2,2,2]{2,1,0:S(5)} parameter(0)
  %param_1 = s32[] parameter(1)
  %param_2 = s32[] parameter(2)
  %param_3 = s32[] parameter(3)
  ROOT %wrapped_dynamic-slice = f32[1,2,2]{2,1,0} fusion(%param_0, %param_1, %param_2, %param_3), kind=kLoop, calls=%wrapped_dynamic-slice_computation
}

ENTRY main {
 p0 = f32[1,2,2]{2,1,0} parameter(0)
 %host_buf = f32[2,2,2]{2,1,0:S(5)} custom-call(), custom_call_target="AllocateBuffer"
 %c0 = s32[] constant(0)
 %dynamic-slice-start = ((f32[2,2,2]{2,1,0:S(5)}, s32[], s32[], s32[]), f32[1,2,2]{2,1,0}, u32[]) async-start(
      %host_buf, %c0, %c0, %c0), calls=%async_computation
 %dynamic-slice-done = f32[1,2,2]{2,1,0} async-done(%dynamic-slice-start)
 %add = f32[1,2,2]{2,1,0} add(p0, p0)
 ROOT tuple = (f32[1,2,2]{2,1,0}, f32[1,2,2]{2,1,0}) tuple(%dynamic-slice-done, %add)
})";

  absl::string_view kFdoProfile = "";
  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/2));
  const HloSchedule& schedule = module->schedule();
  std::vector<HloInstruction*> instruction_sequence =
      schedule.sequence(module->entry_computation()).instructions();
  EXPECT_TRUE(GetIndexByName(instruction_sequence, "dynamic-slice-start") <
                  GetIndexByName(instruction_sequence, "add") &&
              GetIndexByName(instruction_sequence, "add") <
                  GetIndexByName(instruction_sequence, "dynamic-slice-done"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest, DynamicSliceStartDoneCheck) {
  absl::string_view kHloModule = R"(
HloModule test, num_partitions=4

%wrapped_dynamic-slice_computation (param_0.45: f32[2,2,2], param_1.42: s32[], param_2.30: s32[], param_3.21: s32[]) -> f32[1,2,2] {
  %param_0.45 = f32[2,2,2]{2,1,0:S(5)} parameter(0)
  %param_1.42 = s32[] parameter(1)
  %param_2.30 = s32[] parameter(2)
  %param_3.21 = s32[] parameter(3)
  ROOT %dynamic-slice.12.1 = f32[1,2,2]{2,1,0} dynamic-slice(%param_0.45, %param_1.42, %param_2.30, %param_3.21), dynamic_slice_sizes={1,2,2}
}

%async_computation (param_0: f32[2,2,2], param_1: s32[], param_2: s32[], param_3: s32[]) -> f32[1,2,2] {
  %param_0 = f32[2,2,2]{2,1,0:S(5)} parameter(0)
  %param_1 = s32[] parameter(1)
  %param_2 = s32[] parameter(2)
  %param_3 = s32[] parameter(3)
  ROOT %wrapped_dynamic-slice = f32[1,2,2]{2,1,0} fusion(%param_0, %param_1, %param_2, %param_3), kind=kLoop, calls=%wrapped_dynamic-slice_computation
}

ENTRY main {
 p0 = f32[1,2,2]{2,1,0} parameter(0)
 %host_buf = f32[2,2,2]{2,1,0:S(5)} custom-call(), custom_call_target="AllocateBuffer"
 %c0 = s32[] constant(0)
 %dynamic-slice-start = ((f32[2,2,2]{2,1,0:S(5)}, s32[], s32[], s32[]), f32[1,2,2]{2,1,0}, u32[]) async-start(
      %host_buf, %c0, %c0, %c0), calls=%async_computation
 %dynamic-slice-done = f32[1,2,2]{2,1,0} async-done(%dynamic-slice-start)
 %add = f32[1,2,2]{2,1,0} add(p0, p0)
 ROOT tuple = (f32[1,2,2]{2,1,0}, f32[1,2,2]{2,1,0}) tuple(%dynamic-slice-done, %add)
})";

  absl::string_view kFdoProfile = "";
  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  HloComputation* comp = module->entry_computation();
  SchedulerConfig sched_config;
  GpuAsyncTracker async_tracker(sched_config);
  HloInstruction* dynamic_slice_start =
      comp->GetInstructionWithName("dynamic-slice-start");
  HloInstruction* dynamic_slice_done =
      comp->GetInstructionWithName("dynamic-slice-done");
  EXPECT_TRUE(async_tracker.IsSupportedAsyncStart(*dynamic_slice_start));
  EXPECT_FALSE(async_tracker.IsSupportedAsyncDone(*dynamic_slice_start));
  EXPECT_TRUE(async_tracker.IsSupportedAsyncDone(*dynamic_slice_done));
  EXPECT_FALSE(async_tracker.IsSupportedAsyncStart(*dynamic_slice_done));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest, CopyStartDoneUsesComputeResource) {
  absl::string_view kHloModule = R"(
HloModule test

ENTRY main {
  p0 = f32[2,3]{1,0} parameter(0)
  copy-start = (f32[2,3]{1,0:S(5)}, f32[2,3]{1,0}, u32[]) copy-start(p0)
  ROOT copy-done = f32[2,3]{1,0:S(5)} copy-done(copy-start)
})";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));

  HloComputation* comp = module->entry_computation();
  HloInstruction* copy_start = comp->GetInstructionWithName("copy-start");
  HloInstruction* copy_done = comp->GetInstructionWithName("copy-done");

  SchedulerConfig sched_config;
  GpuAsyncTracker async_tracker(sched_config);
  EXPECT_TRUE(async_tracker.IsSupportedAsyncStart(*copy_start));
  EXPECT_TRUE(async_tracker.IsSupportedAsyncDone(*copy_done));

  int64_t compute_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamComputes);
  auto start_resources = async_tracker.GetResourcesFromInstruction(*copy_start);
  ASSERT_EQ(start_resources.size(), 1);
  EXPECT_EQ(start_resources[0].first, compute_resource);
  EXPECT_EQ(start_resources[0].second, ResourceUsageType::kResourceRelease);
  EXPECT_EQ(async_tracker.GetResourceName(compute_resource),
            "kGpuAsyncStreamComputes");

  auto done_resources = async_tracker.GetResourcesFromInstruction(*copy_done);
  ASSERT_EQ(done_resources.size(), 1);
  EXPECT_EQ(done_resources[0].first, compute_resource);
  EXPECT_EQ(done_resources[0].second, ResourceUsageType::kResourceOccupy);
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       ExplicitCollectivesGroupUsesDomainResource) {
  absl::string_view kHloModule = R"(
HloModule test, is_scheduled=true

comms {
  p0 = f32[1] parameter(0)
  ag0-start = (f32[1], f32[1]) all-gather-start(p0), dimensions={0}
  ag1-start = (f32[1], f32[1]) all-gather-start(p0), dimensions={0}
  ag0 = f32[1] all-gather-done(ag0-start)
  ag1 = f32[1] all-gather-done(ag1-start)
  ROOT result = (f32[1], f32[1]) tuple(ag0, ag1)
}

ENTRY main {
  p0 = f32[1] parameter(0)
  p1 = f32[1] parameter(1)
  group-start = ((f32[1]), (f32[1], f32[1])) async-start(p0),
    calls=comms, frontend_attributes={_collectives_group=""}
  add = f32[1] add(p1, p1)
  group-done = (f32[1], f32[1]) async-done(group-start)
  ROOT result = ((f32[1], f32[1]), f32[1]) tuple(group-done, add)
})";

  HloModuleConfig config = GetModuleConfig(/*fdo_profile=*/"");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  HloInstruction* group_start = FindInstruction(module.get(), "group-start");
  HloInstruction* group_done = FindInstruction(module.get(), "group-done");

  SchedulerConfig sched_config;
  GpuAsyncTracker async_tracker(sched_config);
  EXPECT_TRUE(async_tracker.IsSupportedAsyncStart(*group_start));
  EXPECT_FALSE(async_tracker.IsSupportedAsyncDone(*group_start));
  EXPECT_TRUE(async_tracker.IsSupportedAsyncDone(*group_done));
  EXPECT_FALSE(async_tracker.IsSupportedAsyncStart(*group_done));

  int64_t collective_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamCollectives);
  std::vector<ResourcePair> start_resources =
      SpanToVector(async_tracker.GetResourcesFromInstruction(*group_start));
  ASSERT_EQ(start_resources.size(), 1);
  EXPECT_EQ(start_resources[0].first, collective_resource);
  EXPECT_EQ(start_resources[0].second, ResourceUsageType::kResourceRelease);

  std::vector<ResourcePair> done_resources =
      SpanToVector(async_tracker.GetResourcesFromInstruction(*group_done));
  ASSERT_EQ(done_resources.size(), 1);
  EXPECT_EQ(done_resources[0].first, collective_resource);
  EXPECT_EQ(done_resources[0].second, ResourceUsageType::kResourceOccupy);

  // A scale-up domain uses an independent LHS resource.
  for (HloInstruction* instruction : {group_start, group_done}) {
    ASSERT_OK_AND_ASSIGN(GpuBackendConfig backend_config,
                         instruction->backend_config<GpuBackendConfig>());
    backend_config.mutable_collective_backend_config()
        ->set_communication_domain(kScaleUpFabricCollectiveDomain);
    ASSERT_OK(instruction->set_backend_config(backend_config));
  }

  GpuAsyncTracker scale_up_async_tracker(sched_config);
  int64_t scale_up_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamScaleUpCollectives);
  auto scale_up_start_resources =
      scale_up_async_tracker.GetResourcesFromInstruction(*group_start);
  ASSERT_EQ(scale_up_start_resources.size(), 1);
  EXPECT_EQ(scale_up_start_resources[0].first, scale_up_resource);
  EXPECT_EQ(scale_up_start_resources[0].second,
            ResourceUsageType::kResourceRelease);

  auto scale_up_done_resources =
      scale_up_async_tracker.GetResourcesFromInstruction(*group_done);
  ASSERT_EQ(scale_up_done_resources.size(), 1);
  EXPECT_EQ(scale_up_done_resources[0].first, scale_up_resource);
  EXPECT_EQ(scale_up_done_resources[0].second,
            ResourceUsageType::kResourceOccupy);
  EXPECT_EQ(scale_up_async_tracker.GetResourceName(scale_up_resource),
            "kGpuAsyncStreamScaleUpCollectives");

  EXPECT_EQ(scale_up_async_tracker.GetNumResourcesPerInstruction(
                collective_resource, *group_done),
            0);
  EXPECT_EQ(scale_up_async_tracker.GetNumResourcesPerInstruction(
                scale_up_resource, *group_start),
            0);
  EXPECT_EQ(scale_up_async_tracker.GetNumResourcesPerInstruction(
                scale_up_resource, *group_done),
            1);

  auto start_resource_counts =
      scale_up_async_tracker.GetNumResourcesPerInstruction(*group_start);
  EXPECT_TRUE(start_resource_counts.empty());
  auto done_resource_counts =
      scale_up_async_tracker.GetNumResourcesPerInstruction(*group_done);
  ASSERT_EQ(done_resource_counts.size(), 1);
  EXPECT_EQ(done_resource_counts.at(scale_up_resource), 1);
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       ScaleUpCollectiveResourceUsesConfiguredCapacity) {
  int64_t scale_up_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamScaleUpCollectives);

  SchedulerConfig config =
      MakeGPUSchedulerConfig(UINT64_MAX, /*overlap_limit=*/1,
                             /*scale_up_overlap_limit=*/3,
                             /*async_compute_limit=*/2);
  GpuAsyncTracker async_tracker(config);
  EXPECT_EQ(async_tracker.GetNumAvailableResources(scale_up_resource), 3);

  SchedulerConfig unlimited_config =
      MakeGPUSchedulerConfig(UINT64_MAX, /*overlap_limit=*/1,
                             /*scale_up_overlap_limit=*/0,
                             /*async_compute_limit=*/2);
  GpuAsyncTracker unlimited_async_tracker(unlimited_config);
  EXPECT_EQ(unlimited_async_tracker.GetNumAvailableResources(scale_up_resource),
            std::numeric_limits<int64_t>::max());
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       NestedCollectivesGroupUsesOneResource) {
  constexpr absl::string_view kHloModule = R"(
HloModule test, is_scheduled=true

comms {
  p0 = f32[1] parameter(0)
  ag0-start = (f32[1], f32[1]) all-gather-start(p0), dimensions={0}
  ag1-start = (f32[1], f32[1]) all-gather-start(p0), dimensions={0}
  ag0 = f32[1] all-gather-done(ag0-start)
  ag1 = f32[1] all-gather-done(ag1-start)
  ROOT result = (f32[1], f32[1]) tuple(ag0, ag1)
}

group {
  p0 = f32[1] parameter(0)
  group-start = ((f32[1]), (f32[1], f32[1])) async-start(p0),
    calls=comms, frontend_attributes={_collectives_group=""}
  ROOT group-done = (f32[1], f32[1]) async-done(group-start)
}

while_condition {
  state = (f32[1], f32[1]) parameter(0)
  ROOT keep-going = pred[] constant(false)
}

while_body {
  state = (f32[1], f32[1]) parameter(0)
  value = f32[1] get-tuple-element(state), index=0
  ROOT group-call = (f32[1], f32[1]) call(value), to_apply=group
}

ENTRY main {
  p0 = f32[1] parameter(0)
  p1 = f32[1] parameter(1)
  nested-call = (f32[1], f32[1]) call(p0), to_apply=group
  init = (f32[1], f32[1]) tuple(p0, p1)
  nested-while = (f32[1], f32[1]) while(init),
    condition=while_condition, body=while_body
  ROOT result = ((f32[1], f32[1]), (f32[1], f32[1])) tuple(
    nested-call, nested-while)
})";

  HloModuleConfig config = GetModuleConfig(/*fdo_profile=*/"");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  HloInstruction* nested_call = FindInstruction(module.get(), "nested-call");
  HloInstruction* nested_while = FindInstruction(module.get(), "nested-while");
  ASSERT_NE(nested_call, nullptr);
  ASSERT_NE(nested_while, nullptr);

  SchedulerConfig sched_config;
  GpuAsyncTracker async_tracker(sched_config);
  const int64_t collective_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamCollectives);
  for (const HloInstruction* instruction : {nested_call, nested_while}) {
    EXPECT_EQ(async_tracker.GetNumResourcesPerInstruction(collective_resource,
                                                          *instruction),
              1);
    auto resource_counts =
        async_tracker.GetNumResourcesPerInstruction(*instruction);
    ASSERT_EQ(resource_counts.size(), 1);
    EXPECT_EQ(resource_counts.at(collective_resource), 1);
  }
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       CollectiveStreamAnnotatedCallUsesOneResource) {
  constexpr absl::string_view kHloModule = R"(
HloModule test, is_scheduled=true

body {
  p0 = f32[1] parameter(0)
  ag-start = (f32[1], f32[1]) all-gather-start(p0), dimensions={0}
  ROOT ag-done = f32[1] all-gather-done(ag-start)
}

ENTRY main {
  p0 = f32[1] parameter(0)
  call-start = ((f32[1]), f32[1]) call-start(p0), to_apply=body,
    frontend_attributes={_xla_stream_annotation="collective"}
  ROOT call-done = f32[1] call-done(call-start),
    frontend_attributes={_xla_stream_annotation="collective"}
})";

  HloModuleConfig config = GetModuleConfig(/*fdo_profile=*/"");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  HloInstruction* call_start = FindInstruction(module.get(), "call-start");
  HloInstruction* call_done = FindInstruction(module.get(), "call-done");
  ASSERT_NE(call_start, nullptr);
  ASSERT_NE(call_done, nullptr);

  SchedulerConfig sched_config;
  GpuAsyncTracker async_tracker(sched_config);
  const int64_t collective_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamCollectives);

  EXPECT_EQ(async_tracker.GetNumResourcesPerInstruction(collective_resource,
                                                        *call_start),
            0);
  EXPECT_EQ(async_tracker.GetNumResourcesPerInstruction(collective_resource,
                                                        *call_done),
            1);

  auto start_resource_counts =
      async_tracker.GetNumResourcesPerInstruction(*call_start);
  EXPECT_TRUE(start_resource_counts.empty());

  auto done_resource_counts =
      async_tracker.GetNumResourcesPerInstruction(*call_done);
  ASSERT_EQ(done_resource_counts.size(), 1);
  EXPECT_EQ(done_resource_counts.at(collective_resource), 1);
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       ExplicitCollectivesGroupSerializesWithNativeCollective) {
  absl::string_view kFdoProfile = R"pb(
    costs { name: "add" cost_us: 100000.0 }
  )pb";

  absl::string_view kHloModule = R"(
HloModule test, replica_count=4

comms {
  p0 = f32[1] parameter(0)
  ag = f32[2] all-gather(p0), dimensions={0},
    replica_groups={{0,2},{1,3}}
  cp = f32[1] collective-permute(p0), source_target_pairs={{0,1}}
  ROOT result = (f32[2], f32[1]) tuple(ag, cp)
}

ENTRY main {
  p0 = f32[1] parameter(0)
  p1 = f32[1] parameter(1)
  group-start = ((f32[1]), (f32[2], f32[1])) async-start(p0),
    calls=comms, frontend_attributes={_collectives_group=""}
  native-start = (f32[1], f32[2]) all-gather-start(p0), dimensions={0},
    replica_groups={{0,1},{2,3}}
  add = f32[1] add(p1, p1)
  group-done = (f32[2], f32[1]) async-done(group-start)
  native-done = f32[2] all-gather-done(native-start)
  ROOT result = ((f32[2], f32[1]), f32[2], f32[1])
    tuple(group-done, native-done, add)
})";

  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_collective_multi_streaming(true);
  ASSERT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/2,
                           DebugOptions::PGLE_STRICTNESS_LEVEL_OFF));

  const HloSchedule& schedule = module->schedule();
  std::vector<HloInstruction*> instruction_sequence =
      schedule.sequence(module->entry_computation()).instructions();
  const int group_start_index =
      GetIndexByName(instruction_sequence, "group-start");
  const int group_done_index =
      GetIndexByName(instruction_sequence, "group-done");
  const int native_start_index =
      GetIndexByName(instruction_sequence, "native-start");
  const int native_done_index =
      GetIndexByName(instruction_sequence, "native-done");
  const int add_index = GetIndexByName(instruction_sequence, "add");

  // The second collective in the group and the native collective share ranks
  // 0 and 1, so they must not overlap.
  EXPECT_TRUE(group_done_index < native_start_index ||
              native_done_index < group_start_index);
  EXPECT_TRUE(
      (group_start_index < add_index && add_index < group_done_index) ||
      (native_start_index < add_index && add_index < native_done_index));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       CollectiveDomainsOverlapWithOneSharedDevice) {
  absl::string_view kFdoProfile = R"pb(
    costs { name: "add" cost_us: 100000.0 }
  )pb";

  absl::string_view kHloModule = R"(
HloModule test, replica_count=4

cp {
  p0 = f32[1] parameter(0)
  ROOT cp = f32[1] collective-permute(p0), source_target_pairs={{0,1}}
}

comms {
  p0 = f32[1] parameter(0)
  cp-start = ((f32[1]), f32[1]) async-start(p0), calls=cp
  ROOT cp-done = f32[1] async-done(cp-start)
}

ENTRY main {
  p0 = f32[1] parameter(0)
  p1 = f32[1] parameter(1)
  group-start = ((f32[1]), f32[1]) async-start(p0),
    calls=comms, frontend_attributes={_collectives_group=""}
  native-start = (f32[1], f32[2]) all-gather-start(p0), dimensions={0},
    replica_groups={{0,2},{1,3}}
  add = f32[1] add(p1, p1)
  group-done = f32[1] async-done(group-start)
  native-done = f32[2] all-gather-done(native-start)
  ROOT result = (f32[1], f32[2], f32[1])
    tuple(group-done, native-done, add)
})";

  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  config.set_replica_count(4);
  DeviceAssignment device_assignment(/*replica_count=*/4,
                                     /*computation_count=*/1);
  device_assignment(0, 0) = 10;
  device_assignment(1, 0) = 20;
  device_assignment(2, 0) = 30;
  device_assignment(3, 0) = 40;
  config.set_static_device_assignment(device_assignment);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  HloInstruction* group_start = FindInstruction(module.get(), "group-start");
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig backend_config,
                       group_start->backend_config<GpuBackendConfig>());
  backend_config.mutable_collective_backend_config()->set_communication_domain(
      kScaleUpFabricCollectiveDomain);
  ASSERT_OK(group_start->set_backend_config(backend_config));

  ASSERT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/1,
                           DebugOptions::PGLE_STRICTNESS_LEVEL_OFF));

  const HloSchedule& schedule = module->schedule();
  std::vector<HloInstruction*> instruction_sequence =
      schedule.sequence(module->entry_computation()).instructions();
  const int group_start_index =
      GetIndexByName(instruction_sequence, "group-start");
  const int group_done_index =
      GetIndexByName(instruction_sequence, "group-done");
  const int native_start_index =
      GetIndexByName(instruction_sequence, "native-start");
  const int native_done_index =
      GetIndexByName(instruction_sequence, "native-done");
  const int add_index = GetIndexByName(instruction_sequence, "add");

  // Every native subgroup shares at most one global device with the group's
  // collective-permute, so the two communication domains can overlap.
  EXPECT_TRUE((group_start_index < native_start_index &&
               native_start_index < group_done_index) ||
              (native_start_index < group_start_index &&
               group_start_index < native_done_index));
  EXPECT_TRUE(
      (group_start_index < add_index && add_index < group_done_index) ||
      (native_start_index < add_index && add_index < native_done_index));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       ExplicitCollectivesGroupWithImplicitReplicaGroupsSerializes) {
  absl::string_view kFdoProfile = R"pb(
    costs { name: "add" cost_us: 100000.0 }
  )pb";

  absl::string_view kHloModule = R"(
HloModule test, replica_count=4

comms {
  p0 = f32[1] parameter(0)
  ROOT ag = f32[4] all-gather(p0), dimensions={0}
}

ENTRY main {
  p0 = f32[1] parameter(0)
  p1 = f32[1] parameter(1)
  group-start = ((f32[1]), f32[4]) async-start(p0),
    calls=comms, frontend_attributes={_collectives_group=""}
  native-start = (f32[1], f32[2]) all-gather-start(p0), dimensions={0},
    replica_groups={{0,1},{2,3}}
  add = f32[1] add(p1, p1)
  group-done = f32[4] async-done(group-start)
  native-done = f32[2] all-gather-done(native-start)
  ROOT result = (f32[4], f32[2], f32[1])
    tuple(group-done, native-done, add)
})";

  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_collective_multi_streaming(true);
  ASSERT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/2,
                           DebugOptions::PGLE_STRICTNESS_LEVEL_OFF));

  const HloSchedule& schedule = module->schedule();
  std::vector<HloInstruction*> instruction_sequence =
      schedule.sequence(module->entry_computation()).instructions();
  const int group_start_index =
      GetIndexByName(instruction_sequence, "group-start");
  const int group_done_index =
      GetIndexByName(instruction_sequence, "group-done");
  const int native_start_index =
      GetIndexByName(instruction_sequence, "native-start");
  const int native_done_index =
      GetIndexByName(instruction_sequence, "native-done");
  const int add_index = GetIndexByName(instruction_sequence, "add");

  // Empty replica_groups means that all replicas participate. Because that
  // implicit group cannot be materialized here, serialize conservatively.
  EXPECT_TRUE(group_done_index < native_start_index ||
              native_done_index < group_start_index);
  EXPECT_TRUE(
      (group_start_index < add_index && add_index < group_done_index) ||
      (native_start_index < add_index && add_index < native_done_index));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       ScheduleDynamicSliceCopyFusionAsMemcpy) {
  absl::string_view kHloModule = R"(
HloModule test, num_partitions=4

%dsf_computation (param_0: f32[2,2,2], param_1: s32[], param_2: s32[], param_3: s32[]) -> f32[1,2,2] {
  %param_0 = f32[2,2,2]{2,1,0} parameter(0)
  %param_1 = s32[] parameter(1)
  %param_2 = s32[] parameter(2)
  %param_3 = s32[] parameter(3)
  ROOT %dynamic-slice = f32[1,2,2]{2,1,0} dynamic-slice(%param_0, %param_1, %param_2, %param_3), dynamic_slice_sizes={1,2,2},
      backend_config={"dynamic_slice_config":{
        "linear":{"byte_offset":"0","byte_stride":"0"}}}
}

%async_computation (param_0: f32[2,2,2], param_1: s32[], param_2: s32[], param_3: s32[]) -> f32[1,2,2] {
  %param_0 = f32[2,2,2]{2,1,0} parameter(0)
  %param_1 = s32[] parameter(1)
  %param_2 = s32[] parameter(2)
  %param_3 = s32[] parameter(3)
  ROOT %dynamic-slice-fusion = f32[1,2,2]{2,1,0} fusion(%param_0, %param_1, %param_2, %param_3), kind=kLoop, calls=%dsf_computation
}

ENTRY main {
 p0 = f32[1,2,2]{2,1,0} parameter(0)
 p1 = f32[2,2,2]{2,1,0} parameter(1)
 %c0 = s32[] constant(0)
 %dynamic-slice-start = ((f32[2,2,2]{2,1,0}, s32[], s32[], s32[]), f32[1,2,2]{2,1,0}, u32[]) async-start(
      %p1, %c0, %c0, %c0), calls=%async_computation
 %dynamic-slice-done = f32[1,2,2]{2,1,0} async-done(%dynamic-slice-start)
 %add = f32[1,2,2]{2,1,0} add(p0, p0)
 ROOT tuple = (f32[1,2,2]{2,1,0}, f32[1,2,2]{2,1,0}) tuple(%dynamic-slice-done, %add)
})";

  absl::string_view kFdoProfile = "";
  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  HloComputation* comp = module->entry_computation();
  HloInstruction* dynamic_slice_start =
      comp->GetInstructionWithName("dynamic-slice-start");
  HloInstruction* dynamic_slice_done =
      comp->GetInstructionWithName("dynamic-slice-done");

  SchedulerConfig sched_config;
  GpuAsyncTracker async_tracker(sched_config);
  EXPECT_TRUE(async_tracker.IsSupportedAsyncStart(*dynamic_slice_start));
  EXPECT_TRUE(async_tracker.IsSupportedAsyncDone(*dynamic_slice_done));

  int64_t memcpy_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamMemcpy);
  auto start_resources =
      async_tracker.GetResourcesFromInstruction(*dynamic_slice_start);
  ASSERT_EQ(start_resources.size(), 1);
  EXPECT_EQ(start_resources[0].first, memcpy_resource);
  EXPECT_EQ(start_resources[0].second, ResourceUsageType::kResourceRelease);
  EXPECT_EQ(async_tracker.GetResourceName(memcpy_resource),
            "kGpuAsyncStreamMemcpy");

  auto done_resources =
      async_tracker.GetResourcesFromInstruction(*dynamic_slice_done);
  ASSERT_EQ(done_resources.size(), 1);
  EXPECT_EQ(done_resources[0].first, memcpy_resource);
  EXPECT_EQ(done_resources[0].second, ResourceUsageType::kResourceOccupy);

  SchedulerConfig top_down_config;
  top_down_config.top_down_scheduling = true;
  GpuAsyncTracker top_down_tracker(top_down_config);
  auto top_down_start_resources =
      top_down_tracker.GetResourcesFromInstruction(*dynamic_slice_start);
  ASSERT_EQ(top_down_start_resources.size(), 1);
  EXPECT_EQ(top_down_start_resources[0].first, memcpy_resource);
  EXPECT_EQ(top_down_start_resources[0].second,
            ResourceUsageType::kResourceOccupy);
  auto top_down_done_resources =
      top_down_tracker.GetResourcesFromInstruction(*dynamic_slice_done);
  ASSERT_EQ(top_down_done_resources.size(), 1);
  EXPECT_EQ(top_down_done_resources[0].first, memcpy_resource);
  EXPECT_EQ(top_down_done_resources[0].second,
            ResourceUsageType::kResourceRelease);

  EXPECT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/2));
  const HloSchedule& schedule = module->schedule();
  std::vector<HloInstruction*> instruction_sequence =
      schedule.sequence(module->entry_computation()).instructions();
  EXPECT_LT(GetIndexByName(instruction_sequence, "dynamic-slice-start"),
            GetIndexByName(instruction_sequence, "add"));
  EXPECT_LT(GetIndexByName(instruction_sequence, "add"),
            GetIndexByName(instruction_sequence, "dynamic-slice-done"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       SelectiveMemcpyOverlapChangesOnlyMemcpyHazard) {
  const int64_t memcpy_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamMemcpy);
  const int64_t collective_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamCollectives);

  SchedulerConfig default_config;
  GpuAsyncTracker default_tracker(default_config);
  EXPECT_EQ(default_tracker.GetResourceHazardType(memcpy_resource),
            ResourceHazardType::kUnshareable);

  SchedulerConfig selective_config;
  selective_config.enable_selective_resources = true;
  GpuAsyncTracker selective_tracker(selective_config);
  EXPECT_EQ(selective_tracker.GetResourceHazardType(memcpy_resource),
            ResourceHazardType::kSelective);
  EXPECT_EQ(selective_tracker.GetResourceHazardType(collective_resource),
            ResourceHazardType::kUnshareable);
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       SelectiveMemcpyOverlapUsesModelBeforeOpcodeFallback) {
  constexpr absl::string_view kHloModule = R"(
HloModule test, is_scheduled=true

dot_computation {
  lhs = f32[8,8] parameter(0)
  rhs = f32[8,8] parameter(1)
  ROOT dot = f32[8,8] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

loop_computation {
  lhs = f32[8,8] parameter(0)
  rhs = f32[8,8] parameter(1)
  ROOT add = f32[8,8] add(lhs, rhs)
}

transpose_computation {
  input = f32[8,8] parameter(0)
  ROOT transpose = f32[8,8] transpose(input), dimensions={1,0}
}

ENTRY main {
  p0 = f32[8,8] parameter(0)
  p1 = f32[8,8] parameter(1)
  memory_heavy_dot = f32[8,8] fusion(p0, p1), kind=kOutput,
    calls=dot_computation
  compute_heavy_loop = f32[8,8] fusion(p0, p1), kind=kLoop,
    calls=loop_computation
  exec_only_dot = f32[8,8] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  zero_cost_transpose = f32[8,8] fusion(p0), kind=kLoop,
    calls=transpose_computation
  tie_unknown = f32[8,8] custom-call(p0),
    custom_call_target="unknown_tie"
  unknown_call = f32[8,8] custom-call(p0), custom_call_target="unknown"
  cublas = f32[8,8] custom-call(p0, p1),
    custom_call_target="__cublas$gemm"
  cudnn = f32[8,8] custom-call(p0, p1),
    custom_call_target="__cudnn$convForward"
  ROOT result = (f32[8,8], f32[8,8], f32[8,8], f32[8,8],
                 f32[8,8], f32[8,8], f32[8,8], f32[8,8])
    tuple(memory_heavy_dot, compute_heavy_loop, exec_only_dot,
          zero_cost_transpose, tie_unknown, unknown_call, cublas, cudnn)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  HloComputation* computation = module->entry_computation();

  auto set_cost = [&](absl::string_view name, double exec_time,
                      double compute_time, double memory_access_time) {
    GpuBackendConfig config;
    ReificationCost* cost = config.add_reification_cost();
    cost->set_exec_time_us(exec_time);
    cost->set_compute_time_us(compute_time);
    cost->set_memory_access_time_us(memory_access_time);
    return computation->GetInstructionWithName(name)->set_backend_config(
        config);
  };
  ASSERT_OK(set_cost("memory_heavy_dot", 10.0, 1.0, 9.0));
  ASSERT_OK(set_cost("compute_heavy_loop", 10.0, 9.0, 1.0));
  ASSERT_OK(set_cost("zero_cost_transpose", 0.0, 0.0, 0.0));
  ASSERT_OK(set_cost("tie_unknown", 10.0, 5.0, 5.0));
  GpuBackendConfig exec_only_config;
  exec_only_config.add_reification_cost()->set_exec_time_us(10.0);
  ASSERT_OK(computation->GetInstructionWithName("exec_only_dot")
                ->set_backend_config(exec_only_config));

  HloSchedule schedule(module.get());
  for (HloComputation* scheduled_computation :
       module->MakeNonfusionComputations()) {
    schedule.set_sequence(scheduled_computation,
                          scheduled_computation->MakeInstructionPostOrder());
  }
  ASSERT_OK(module->set_schedule(std::move(schedule)));

  SchedulerConfig selective_config;
  selective_config.enable_selective_resources = true;
  auto selective_tracker = std::make_shared<GpuAsyncTracker>(selective_config);
  auto latency_estimator =
      std::make_shared<GpuLatencyEstimator>(/*pointer_size=*/8);
  stream_executor::DeviceDescription gpu_device_info =
      TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  GpuAliasInfo alias_info(gpu_device_info);
  auto selective_context = std::make_shared<const SchedulingContext>(
      module.get(), latency_estimator, selective_tracker, &alias_info);
  std::vector<HloInstruction*> post_order =
      computation->MakeInstructionPostOrder();
  HloScheduleGraph selective_graph(&post_order, selective_context);
  selective_tracker->PostProcessScheduleGraph(&selective_graph,
                                              latency_estimator.get());

  auto is_valuable = [&](absl::string_view name) {
    return selective_graph.GetNode(computation->GetInstructionWithName(name))
        .GetValuableForSelectiveOverlap();
  };
  // Valid model data overrides the opcode fallback in both directions.
  EXPECT_FALSE(is_valuable("memory_heavy_dot"));
  EXPECT_TRUE(is_valuable("compute_heavy_loop"));
  EXPECT_TRUE(is_valuable("tie_unknown"));
  // Exec-only and all-zero entries are not a compute/memory breakdown.
  EXPECT_TRUE(is_valuable("exec_only_dot"));
  EXPECT_FALSE(is_valuable("zero_cost_transpose"));
  // The fallback recognizes only known compute-heavy custom calls.
  EXPECT_FALSE(is_valuable("unknown_call"));
  EXPECT_TRUE(is_valuable("cublas"));
  EXPECT_TRUE(is_valuable("cudnn"));
  EXPECT_TRUE(is_valuable("p0"));

  SchedulerConfig default_config;
  auto default_tracker = std::make_shared<GpuAsyncTracker>(default_config);
  auto default_context = std::make_shared<const SchedulingContext>(
      module.get(), latency_estimator, default_tracker, &alias_info);
  HloScheduleGraph default_graph(&post_order, default_context);
  default_tracker->PostProcessScheduleGraph(&default_graph,
                                            latency_estimator.get());
  EXPECT_TRUE(
      default_graph
          .GetNode(computation->GetInstructionWithName("memory_heavy_dot"))
          .GetValuableForSelectiveOverlap());
  EXPECT_TRUE(
      default_graph.GetNode(computation->GetInstructionWithName("unknown_call"))
          .GetValuableForSelectiveOverlap());
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       D2DTargetRuleDetectsOpenWindowInBothDirections) {
  constexpr absl::string_view kHloModule = R"(
HloModule test, is_scheduled=true

ENTRY main {
  p0 = f32[8] parameter(0)
  p1 = f32[8] parameter(1)
  valuable = f32[8] add(p0, p1)
  nonvaluable = f32[8] negate(p0)
  ROOT result = (f32[8], f32[8]) tuple(valuable, nonvaluable)
}
)";

  for (bool top_down : {false, true}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(kHloModule));
    SchedulerConfig config;
    config.enable_selective_resources = true;
    config.top_down_scheduling = top_down;
    auto async_tracker = std::make_shared<GpuAsyncTracker>(config);
    auto latency_estimator =
        std::make_shared<GpuLatencyEstimator>(/*pointer_size=*/8);
    stream_executor::DeviceDescription gpu_device_info =
        TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
    GpuAliasInfo alias_info(gpu_device_info);
    auto scheduling_context = std::make_shared<const SchedulingContext>(
        module.get(), latency_estimator, async_tracker, &alias_info);
    DefaultSchedulerCore scheduler_core(scheduling_context, config);
    ASSERT_OK(scheduler_core.InitializeScheduler(module.get()));
    ASSERT_OK_AND_ASSIGN(
        std::shared_ptr<SchedulerCore::SchedulingState> base_state,
        scheduler_core.MakeSchedulingState(module->entry_computation()));
    auto* state =
        dynamic_cast<DefaultSchedulerCore::SchedulingState*>(base_state.get());
    ASSERT_NE(state, nullptr);

    HloGraphNode& valuable_node = state->sched_graph->GetNode(
        module->entry_computation()->GetInstructionWithName("valuable"));
    HloGraphNode& nonvaluable_node = state->sched_graph->GetNode(
        module->entry_computation()->GetInstructionWithName("nonvaluable"));
    valuable_node.SetValuableForSelectiveOverlap(true);
    nonvaluable_node.SetValuableForSelectiveOverlap(false);
    DefaultSchedulerCore::ScheduleCandidate valuable_candidate;
    valuable_candidate.node = &valuable_node;
    valuable_candidate.scheduling_state = state;
    DefaultSchedulerCore::ScheduleCandidate nonvaluable_candidate;
    nonvaluable_candidate.node = &nonvaluable_node;
    nonvaluable_candidate.scheduling_state = state;

    EXPECT_FALSE(IsGpuD2DOverlapWindowOpen(*state));
    EXPECT_FALSE(
        GpuD2DOverlapSchedulingRule(valuable_candidate, nonvaluable_candidate)
            .has_value());

    const int64_t memcpy_resource =
        ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamMemcpy);
    state->max_concurrent_resource[memcpy_resource] =
        async_tracker->GetNumAvailableResources(memcpy_resource) - 1;
    EXPECT_TRUE(IsGpuD2DOverlapWindowOpen(*state));
    std::optional<DefaultSchedulerCore::CandidateResult> result =
        GpuD2DOverlapSchedulingRule(valuable_candidate, nonvaluable_candidate);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(&result->result, &valuable_candidate);
    EXPECT_STREQ(result->reason, "kPreferComputeForD2DMemcpyOverlap");
  }
}

constexpr absl::string_view kSelectiveMemcpyOverlapHloModule = R"(
HloModule test, num_partitions=4

dynamic_slice_computation {
  input = f32[2,2,2] parameter(0)
  i0 = s32[] parameter(1)
  i1 = s32[] parameter(2)
  i2 = s32[] parameter(3)
  ROOT dynamic_slice = f32[1,2,2] dynamic-slice(input, i0, i1, i2),
    dynamic_slice_sizes={1,2,2},
    backend_config={"dynamic_slice_config":{
      "linear":{"byte_offset":"0","byte_stride":"0"}}}
}

async_computation {
  input = f32[2,2,2] parameter(0)
  i0 = s32[] parameter(1)
  i1 = s32[] parameter(2)
  i2 = s32[] parameter(3)
  ROOT dynamic_slice_fusion = f32[1,2,2] fusion(input, i0, i1, i2),
    kind=kLoop, calls=dynamic_slice_computation
}

dot_computation {
  lhs = f32[64,64] parameter(0)
  rhs = f32[64,64] parameter(1)
  ROOT dot = f32[64,64] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

transpose_computation {
  input = f32[64,64] parameter(0)
  ROOT transpose = f32[64,64] transpose(input), dimensions={1,0}
}

ENTRY main {
  p0 = f32[64,64] parameter(0)
  p1 = f32[64,64] parameter(1)
  copy_input = f32[2,2,2] parameter(2)
  c0 = s32[] constant(0)
  dynamic_slice_start = ((f32[2,2,2], s32[], s32[], s32[]),
                         f32[1,2,2], u32[])
    async-start(copy_input, c0, c0, c0), calls=async_computation
  dynamic_slice_done = f32[1,2,2] async-done(dynamic_slice_start)
  dot_fusion = f32[64,64] fusion(p0, p1), kind=kOutput,
    calls=dot_computation
  transpose_fusion = f32[64,64] fusion(p0), kind=kLoop,
    calls=transpose_computation
  add = f32[64,64] add(p0, p1)
  ROOT result = (f32[1,2,2], f32[64,64], f32[64,64], f32[64,64])
    tuple(dynamic_slice_done, dot_fusion, transpose_fusion, add)
}
)";

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       SelectiveMemcpyOverlapKeepsOnlyComputeInsideBottomUpWindow) {
  HloModuleConfig config = GetModuleConfig("");
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kSelectiveMemcpyOverlapHloModule, config));
  ASSERT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/2,
                           DebugOptions::PGLE_STRICTNESS_LEVEL_OFF,
                           /*enable_early_collective_start=*/false,
                           /*enable_selective_memcpy_overlap=*/true));

  const std::vector<HloInstruction*>& sequence =
      module->schedule().sequence(module->entry_computation()).instructions();
  const int start = GetIndexByName(sequence, "dynamic_slice_start");
  const int done = GetIndexByName(sequence, "dynamic_slice_done");
  const int dot = GetIndexByName(sequence, "dot_fusion");
  const int transpose = GetIndexByName(sequence, "transpose_fusion");
  const int add = GetIndexByName(sequence, "add");

  EXPECT_LT(transpose, start);
  EXPECT_LT(add, start);
  EXPECT_LT(start, dot);
  EXPECT_LT(dot, done);
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       SelectiveMemcpyOverlapKeepsOnlyComputeInsideTopDownWindow) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kSelectiveMemcpyOverlapHloModule));
  HloSchedule initial_schedule(module.get());
  for (HloComputation* computation : module->MakeNonfusionComputations()) {
    initial_schedule.set_sequence(computation,
                                  computation->MakeInstructionPostOrder());
  }
  ASSERT_OK(module->set_schedule(std::move(initial_schedule)));

  SchedulerConfig config =
      MakeGPUSchedulerConfig(UINT64_MAX, /*overlap_limit=*/2,
                             /*scale_up_overlap_limit=*/1,
                             /*async_compute_limit=*/2);
  config.top_down_scheduling = true;
  // Exercise the early-target hook when it is above memory pressure.
  config.force_delay_over_memory_pressure = true;
  config.enable_selective_resources = true;
  config.max_hops_to_closest_selective_overlap = 1;
  auto async_tracker = std::make_shared<GpuAsyncTracker>(config);
  auto latency_estimator =
      std::make_shared<GpuLatencyEstimator>(/*pointer_size=*/8);
  stream_executor::DeviceDescription gpu_device_info =
      TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  GpuAliasInfo alias_info(gpu_device_info);
  auto scheduling_context = std::make_shared<const SchedulingContext>(
      module.get(), latency_estimator, async_tracker, &alias_info);
  auto scheduler_core = std::make_shared<DefaultSchedulerCore>(
      scheduling_context, config,
      /*target_scheduling_rule=*/nullptr,
      /*early_target_scheduling_rule=*/GpuD2DOverlapSchedulingRule);
  LatencyHidingScheduler scheduler(scheduling_context, scheduler_core);
  ASSERT_OK(scheduler.Run(module.get()).status());

  const std::vector<HloInstruction*>& sequence =
      module->schedule().sequence(module->entry_computation()).instructions();
  const int start = GetIndexByName(sequence, "dynamic_slice_start");
  const int done = GetIndexByName(sequence, "dynamic_slice_done");
  const int dot = GetIndexByName(sequence, "dot_fusion");
  const int transpose = GetIndexByName(sequence, "transpose_fusion");
  const int add = GetIndexByName(sequence, "add");

  EXPECT_LT(start, dot);
  EXPECT_LT(dot, done);
  EXPECT_LT(done, transpose);
  EXPECT_LT(done, add);
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       SelectiveMemcpyOverlapWithCompetingAsyncStart) {
  constexpr absl::string_view kHloModule = R"(
HloModule test, num_partitions=4

dynamic_slice_computation {
  input = f32[2,2,2] parameter(0)
  i0 = s32[] parameter(1)
  i1 = s32[] parameter(2)
  i2 = s32[] parameter(3)
  ROOT dynamic_slice = f32[1,2,2] dynamic-slice(input, i0, i1, i2),
    dynamic_slice_sizes={1,2,2},
    backend_config={"dynamic_slice_config":{
      "linear":{"byte_offset":"0","byte_stride":"0"}}}
}

async_computation {
  input = f32[2,2,2] parameter(0)
  i0 = s32[] parameter(1)
  i1 = s32[] parameter(2)
  i2 = s32[] parameter(3)
  ROOT dynamic_slice_fusion = f32[1,2,2] fusion(input, i0, i1, i2),
    kind=kLoop, calls=dynamic_slice_computation
}

transpose_computation {
  input = f32[64,64] parameter(0)
  ROOT transpose = f32[64,64] transpose(input), dimensions={1,0}
}

dot_computation {
  lhs = f32[64,64] parameter(0)
  rhs = f32[64,64] parameter(1)
  ROOT dot = f32[64,64] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

add_reduction {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT sum = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[64,64] parameter(0)
  p1 = f32[64,64] parameter(1)
  copy_input = f32[2,2,2] parameter(2)
  c0 = s32[] constant(0)
  dynamic_slice_start = ((f32[2,2,2], s32[], s32[], s32[]),
                         f32[1,2,2], u32[])
    async-start(copy_input, c0, c0, c0), calls=async_computation
  dynamic_slice_done = f32[1,2,2] async-done(dynamic_slice_start)
  transpose_fusion = f32[64,64] fusion(p0), kind=kLoop,
    calls=transpose_computation
  dot_fusion = f32[64,64] fusion(transpose_fusion, p1), kind=kOutput,
    calls=dot_computation
  add0 = f32[64,64] add(p0, p1)
  add1 = f32[64,64] add(add0, p1)
  all_reduce_start = f32[64,64] all-reduce-start(add1),
    to_apply=add_reduction
  all_reduce_done = f32[64,64] all-reduce-done(all_reduce_start)
  ROOT result = (f32[1,2,2], f32[64,64], f32[64,64])
    tuple(dynamic_slice_done, all_reduce_done, dot_fusion)
}
)";
  HloModuleConfig config = GetModuleConfig("");
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  ASSERT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/2,
                           DebugOptions::PGLE_STRICTNESS_LEVEL_OFF,
                           /*enable_early_collective_start=*/true,
                           /*enable_selective_memcpy_overlap=*/true));

  const std::vector<HloInstruction*>& sequence =
      module->schedule().sequence(module->entry_computation()).instructions();
  const int transpose = GetIndexByName(sequence, "transpose_fusion");
  const int memcpy_start = GetIndexByName(sequence, "dynamic_slice_start");
  const int memcpy_done = GetIndexByName(sequence, "dynamic_slice_done");
  EXPECT_LT(transpose, memcpy_start);
  EXPECT_LT(memcpy_start, memcpy_done);
}

TEST_F(GpuLatencyHidingSchedulerBaseTest, ParallelThreadsShouldBeScheduled) {
  absl::string_view kHloModule = R"(
    HloModule Test1

    custom_call_F32 {
      lhs = f32[2,2]{1,0} parameter(0)
      rhs = f32[2,2]{1,0} parameter(1)
      ROOT custom_call = f32[2,2]{1,0} custom-call(lhs, rhs), custom_call_target="random"
    }

    ENTRY Test1 {
      a = f32[2,2]{1,0} parameter(0)
      b = f32[2,2]{1,0} parameter(1)
      start = ((f32[2,2]{1,0}, f32[2,2]{1,0}), f32[2,2]{1,0}) async-start(a, b), calls=custom_call_F32, async_execution_thread="parallel"
      ROOT done = f32[2,2]{1,0} async-done(start)
    }
  )";

  absl::string_view kFdoProfile = "";
  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  // It should compile without any issues.
  EXPECT_OK(ScheduleModule(module.get()));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       MultipleParallelAsyncsExtendedOverAllComputes) {
  absl::string_view kHloModule = R"(
HloModule m

reduce {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT _ = f32[] add(x, y)
}

ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[2] parameter(1)
  p2 = f32[2] parameter(2)
  p3 = f32[2] parameter(3)
  p4 = f32[2] parameter(4)
  p5 = f32[2] parameter(5)
  p6 = f32[2] parameter(6)
  ar_0 = f32[] all-reduce-start(p0), to_apply=reduce
  ar_1 = f32[] all-reduce-done(ar_0)
  add_2 = f32[2] add(p1, p6)

  ar_2 = f32[2] all-reduce-start(add_2), to_apply=reduce
  ar_3 = f32[2] all-reduce-done(ar_2)
  add_3 = f32[2] add(p1, p3)

  rs_0 = ((f32[2]), f32[1]) reduce-scatter-start(add_3), to_apply=reduce,
  dimensions={0}
  rs_1 = f32[1] reduce-scatter-done(rs_0)
  add_0 = f32[2] add(p1, p2)
  div_0 = f32[2] divide(p3, p4)
  mul_0 = f32[2] multiply(p4, p5)
  ROOT _ = (f32[], f32[2], f32[1], f32[2], f32[2], f32[2]) tuple(ar_1, ar_3, rs_1, add_0, div_0, mul_0)
}
)";
  absl::string_view kFdoProfile = "";

  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/16,
                           DebugOptions::PGLE_STRICTNESS_LEVEL_ERROR, true));
  const HloSchedule& schedule = module->schedule();
  std::vector<HloInstruction*> instruction_sequence =
      schedule.sequence(module->entry_computation()).instructions();
  // With a lot of parallel resources and default latency estimator,
  // LHS will try to extend all asyncs as much as possible.
  // We expect all computes to be wrapped within all async start-done
  // intervals.
  EXPECT_TRUE(GetIndexByName(instruction_sequence, "add_2") >
                  GetIndexByName(instruction_sequence, "ar_0") &&
              GetIndexByName(instruction_sequence, "add_3") >
                  GetIndexByName(instruction_sequence, "ar_0") &&
              GetIndexByName(instruction_sequence, "add_2") <
                  GetIndexByName(instruction_sequence, "ar_1") &&
              GetIndexByName(instruction_sequence, "add_3") <
                  GetIndexByName(instruction_sequence, "ar_1"));

  EXPECT_TRUE(GetIndexByName(instruction_sequence, "add_0") >
                  GetIndexByName(instruction_sequence, "ar_0") &&
              GetIndexByName(instruction_sequence, "add_0") >
                  GetIndexByName(instruction_sequence, "rs_0") &&
              GetIndexByName(instruction_sequence, "add_0") <
                  GetIndexByName(instruction_sequence, "ar_1") &&
              GetIndexByName(instruction_sequence, "add_0") <
                  GetIndexByName(instruction_sequence, "rs_1"));

  EXPECT_TRUE(GetIndexByName(instruction_sequence, "div_0") >
                  GetIndexByName(instruction_sequence, "ar_0") &&
              GetIndexByName(instruction_sequence, "div_0") >
                  GetIndexByName(instruction_sequence, "rs_0") &&
              GetIndexByName(instruction_sequence, "div_0") <
                  GetIndexByName(instruction_sequence, "ar_1") &&
              GetIndexByName(instruction_sequence, "div_0") <
                  GetIndexByName(instruction_sequence, "rs_1"));
  EXPECT_TRUE(GetIndexByName(instruction_sequence, "mul_0") >
                  GetIndexByName(instruction_sequence, "ar_0") &&
              GetIndexByName(instruction_sequence, "mul_0") >
                  GetIndexByName(instruction_sequence, "rs_0") &&
              GetIndexByName(instruction_sequence, "mul_0") <
                  GetIndexByName(instruction_sequence, "ar_1") &&
              GetIndexByName(instruction_sequence, "mul_0") <
                  GetIndexByName(instruction_sequence, "rs_1"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest, DelayMoveToHostAsyncStart) {
  absl::string_view kHloModule = R"(
    HloModule delay_moveToHost_asyncStart, is_scheduled=false


    %wrapped_dynamic-update-slice_computation.6 (p0.0: bf16[8,2,4,128,128], p1.0: bf16[1,2,4,128,128], p2.0: s32[], p3.0: s32[], p4.0: s32[], p5.0: s32[], p6.0: s32[]) -> bf16[8,2,4,128,128] {
      %p0.0 = bf16[8,2,4,128,128]{4,3,2,1,0:S(5)} parameter(0)
      %p1.0 = bf16[1,2,4,128,128]{4,3,2,1,0} parameter(1)
      %p2.0 = s32[] parameter(2)
      %p3.0 = s32[] parameter(3)
      %p4.0 = s32[] parameter(4)
      %p5.0 = s32[] parameter(5)
      %p6.0 = s32[] parameter(6)
      ROOT %dynamic-update-slice.536.1 = bf16[8,2,4,128,128]{4,3,2,1,0:S(5)} dynamic-update-slice(%p0.0, %p1.0, %p2.0, %p3.0, %p4.0, /*index=5*/%p5.0, %p6.0)
    }

    %async_computation.6 (param_0.6: bf16[8,2,4,128,128], param_1.6: bf16[1,2,4,128,128], param_2.6: s32[], param_3.6: s32[], param_4.6: s32[], param_5.2: s32[], param_6: s32[]) -> bf16[8,2,4,128,128] {
      %param_0.6 = bf16[8,2,4,128,128]{4,3,2,1,0:S(5)} parameter(0)
      %param_1.6 = bf16[1,2,4,128,128]{4,3,2,1,0} parameter(1)
      %param_2.6 = s32[] parameter(2)
      %param_3.6 = s32[] parameter(3)
      %param_4.6 = s32[] parameter(4)
      %param_5.2 = s32[] parameter(5)
      %param_6 = s32[] parameter(6)
      ROOT %wrapped_dynamic-update-slice.6 = bf16[8,2,4,128,128]{4,3,2,1,0:S(5)} fusion(%param_0.6, %param_1.6, %param_2.6, %param_3.6, %param_4.6, /*index=5*/%param_5.2, %param_6), kind=kLoop, calls=%wrapped_dynamic-update-slice_computation.6
    }

    %async_computation.46 (param_0.38229: bf16[1,8,16,16,128,7168]) -> bf16[1,8,16,16,128,7168] {
      %param_0.38229 = bf16[1,8,16,16,128,7168]{5,4,3,1,0,2} parameter(0)
      ROOT %all-to-all.32.1 = bf16[1,8,16,16,128,7168]{5,4,3,1,0,2} all-to-all(%param_0.38229), channel_id=474, replica_groups=[8,16]<=[128], dimensions={2}
    }


    ENTRY main {
      p0 = bf16[8,2,4,128,128] parameter(0)
      p1 = bf16[1,2,4,128,128] parameter(1)
      p2 = s32[] parameter(2)
      p3 = s32[] parameter(3)
      p4 = s32[] parameter(4)
      p5 = s32[] parameter(5)
      p6 = s32[] parameter(6)
      p7 = bf16[1,8,16,16,128,7168] parameter(7)
      p8 = bf16[] parameter(8)

      %all-to-all-start.4 = ((bf16[1,8,16,16,128,7168]{5,4,3,1,0,2}), bf16[1,8,16,16,128,7168]{5,4,3,1,0,2}) async-start(p7), calls=%async_computation.46
      %all-to-all-done.4 = bf16[1,8,16,16,128,7168]{5,4,3,1,0,2} async-done(%all-to-all-start.4)
      %bitcast.309.7 = bf16[128,16,128,7168]{3,2,1,0} bitcast(%all-to-all-done.4)
      %broadcast_in_dim.6026.9 = bf16[128,16,128,7168]{3,2,1,0} broadcast(%p8), dimensions={}
      %mul.5173.7 = bf16[128,16,128,7168]{3,2,1,0} multiply(%bitcast.309.7, %broadcast_in_dim.6026.9)
      %dynamic-update-slice-start.18 = ((bf16[8,2,4,128,128]{4,3,2,1,0:S(5)}, bf16[1,2,4,128,128]{4,3,2,1,0}, s32[], s32[], s32[], /*index=5*/s32[], s32[]), bf16[8,2,4,128,128]{4,3,2,1,0:S(5)}, u32[]) async-start(p0, p1, p2, p3, p4, p5, p6), calls=%async_computation.6
      %dynamic-update-slice-done.18 = bf16[8,2,4,128,128]{4,3,2,1,0:S(5)} async-done(%dynamic-update-slice-start.18)
      ROOT _ = (bf16[128,16,128,7168], bf16[8,2,4,128,128]) tuple(%mul.5173.7, %dynamic-update-slice-done.18)
    }
  )";

  absl::string_view kFdoProfile = "";
  xla::HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_OK(ScheduleModule(module.get()));
  const HloSchedule& schedule = module->schedule();
  const std::vector<xla::HloInstruction*>& instruction_sequence =
      schedule.sequence(module->entry_computation()).instructions();

  EXPECT_TRUE(
      GetIndexByName(instruction_sequence, "dynamic-update-slice-start.18") <
      GetIndexByName(instruction_sequence, "all-to-all-start.4"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest, NoDelayMoveToDeviceAsyncStart) {
  absl::string_view kHloModule = R"(
    HloModule noDelay_moveToDevic_asyncStart, is_scheduled=false


    %wrapped_dynamic-update-slice_computation.6 (p0.0: bf16[8,2,4,128,128], p1.0: bf16[1,2,4,128,128], p2.0: s32[], p3.0: s32[], p4.0: s32[], p5.0: s32[], p6.0: s32[]) -> bf16[8,2,4,128,128] {
      %p0.0 = bf16[8,2,4,128,128]{4,3,2,1,0} parameter(0)
      %p1.0 = bf16[1,2,4,128,128]{4,3,2,1,0} parameter(1)
      %p2.0 = s32[] parameter(2)
      %p3.0 = s32[] parameter(3)
      %p4.0 = s32[] parameter(4)
      %p5.0 = s32[] parameter(5)
      %p6.0 = s32[] parameter(6)
      ROOT %dynamic-update-slice.536.1 = bf16[8,2,4,128,128]{4,3,2,1,0} dynamic-update-slice(%p0.0, %p1.0, %p2.0, %p3.0, %p4.0, /*index=5*/%p5.0, %p6.0)
    }

    %async_computation.6 (param_0.6: bf16[8,2,4,128,128], param_1.6: bf16[1,2,4,128,128], param_2.6: s32[], param_3.6: s32[], param_4.6: s32[], param_5.2: s32[], param_6: s32[]) -> bf16[8,2,4,128,128] {
      %param_0.6 = bf16[8,2,4,128,128]{4,3,2,1,0} parameter(0)
      %param_1.6 = bf16[1,2,4,128,128]{4,3,2,1,0} parameter(1)
      %param_2.6 = s32[] parameter(2)
      %param_3.6 = s32[] parameter(3)
      %param_4.6 = s32[] parameter(4)
      %param_5.2 = s32[] parameter(5)
      %param_6 = s32[] parameter(6)
      ROOT %wrapped_dynamic-update-slice.6 = bf16[8,2,4,128,128]{4,3,2,1,0} fusion(%param_0.6, %param_1.6, %param_2.6, %param_3.6, %param_4.6, /*index=5*/%param_5.2, %param_6), kind=kLoop, calls=%wrapped_dynamic-update-slice_computation.6
    }

    %async_computation.46 (param_0.38229: bf16[1,8,16,16,128,7168]) -> bf16[1,8,16,16,128,7168] {
      %param_0.38229 = bf16[1,8,16,16,128,7168]{5,4,3,1,0,2} parameter(0)
      ROOT %all-to-all.32.1 = bf16[1,8,16,16,128,7168]{5,4,3,1,0,2} all-to-all(%param_0.38229), channel_id=474, replica_groups=[8,16]<=[128], dimensions={2}
    }


    ENTRY main {
      p0 = bf16[8,2,4,128,128] parameter(0)
      p1 = bf16[1,2,4,128,128] parameter(1)
      p2 = s32[] parameter(2)
      p3 = s32[] parameter(3)
      p4 = s32[] parameter(4)
      p5 = s32[] parameter(5)
      p6 = s32[] parameter(6)
      p7 = bf16[1,8,16,16,128,7168] parameter(7)
      p8 = bf16[] parameter(8)

      %all-to-all-start.4 = ((bf16[1,8,16,16,128,7168]{5,4,3,1,0,2}), bf16[1,8,16,16,128,7168]{5,4,3,1,0,2}) async-start(p7), calls=%async_computation.46
      %all-to-all-done.4 = bf16[1,8,16,16,128,7168]{5,4,3,1,0,2} async-done(%all-to-all-start.4)
      %bitcast.309.7 = bf16[128,16,128,7168]{3,2,1,0} bitcast(%all-to-all-done.4)
      %broadcast_in_dim.6026.9 = bf16[128,16,128,7168]{3,2,1,0} broadcast(%p8), dimensions={}
      %mul.5173.7 = bf16[128,16,128,7168]{3,2,1,0} multiply(%bitcast.309.7, %broadcast_in_dim.6026.9)
      %dynamic-update-slice-start.18 = ((bf16[8,2,4,128,128]{4,3,2,1,0}, bf16[1,2,4,128,128]{4,3,2,1,0}, s32[], s32[], s32[], /*index=5*/s32[], s32[]), bf16[8,2,4,128,128]{4,3,2,1,0}, u32[]) async-start(p0, p1, p2, p3, p4, p5, p6), calls=%async_computation.6
      %dynamic-update-slice-done.18 = bf16[8,2,4,128,128]{4,3,2,1,0} async-done(%dynamic-update-slice-start.18)
      ROOT _ = (bf16[128,16,128,7168], bf16[8,2,4,128,128]) tuple(%mul.5173.7, %dynamic-update-slice-done.18)
    }
  )";

  absl::string_view kFdoProfile = "";
  xla::HloModuleConfig config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_OK(ScheduleModule(module.get()));
  const HloSchedule& schedule = module->schedule();
  const std::vector<xla::HloInstruction*>& instruction_sequence =
      schedule.sequence(module->entry_computation()).instructions();

  EXPECT_TRUE(
      GetIndexByName(instruction_sequence, "all-to-all-start.4") <
      GetIndexByName(instruction_sequence, "dynamic-update-slice-start.18"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       CollectiveStreamAnnotatedOpShouldBeScheduled) {
  absl::string_view kHloModule = R"(
HloModule m

reduce {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT _ = f32[] add(x, y)
}

sub (lhs: f32[2]) -> f32[2] {
  lhs = f32[2] parameter(0)
  c1 = f32[] constant(1)
  rhs = f32[2] broadcast(c1), dimensions={}
  ROOT sub = f32[2] subtract(f32[2] lhs, f32[2] rhs)
}
ENTRY main {
  p0 = f32[] parameter(0)
  p1 = f32[2] parameter(1)
  p2 = f32[2] parameter(2)
  p3 = f32[2] parameter(3)
  p6 = f32[2] parameter(4)
  ar_0 = f32[] all-reduce-start(p0), to_apply=reduce
  ar_1 = f32[] all-reduce-done(ar_0)
  add_2 = f32[2] add(p1, p6)

  call-start = ((f32[2]), f32[2]) call-start(p2), to_apply=sub, frontend_attributes={_xla_stream_annotation="collective"}
  call-done = f32[2] call-done(call-start), frontend_attributes={_xla_stream_annotation="collective"}
  add_3 = f32[2] add(p1, p3)
  ROOT _ = (f32[], f32[2], f32[2], f32[2]) tuple(ar_1, add_2, call-done, add_3)
}
)";
  absl::string_view kFdoProfile = "";

  auto config = GetModuleConfig(kFdoProfile);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_OK(ScheduleModule(module.get()));
  auto schedule = module->schedule();
  std::vector<HloInstruction*> instruction_sequence =
      schedule.sequence(module->entry_computation()).instructions();
  // Index of call-done should be larger than ar_0
  // since it's treated as native collective and cannot overlap with
  // native collectives.
  EXPECT_TRUE(GetIndexByName(instruction_sequence, "call-done") <
              GetIndexByName(instruction_sequence, "ar_0"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       CollectiveStreamAnnotatedCallOverlapsNativeCollective) {
  absl::string_view kHloModule = R"(
HloModule m

body {
  p0 = f32[2] parameter(0)
  ag-start = (f32[2], f32[2]) all-gather-start(p0), dimensions={0}
  ROOT ag-done = f32[2] all-gather-done(ag-start)
}

ENTRY main {
  p0 = f32[2] parameter(0)
  native-start = (f32[2], f32[2]) all-gather-start(p0), dimensions={0}
  call-start = ((f32[2]), f32[2]) call-start(p0), to_apply=body,
    frontend_attributes={_xla_stream_annotation="collective"}
  call-done = f32[2] call-done(call-start),
    frontend_attributes={_xla_stream_annotation="collective"}
  native-done = f32[2] all-gather-done(native-start)
  ROOT result = (f32[2], f32[2]) tuple(call-done, native-done)
}
)";

  auto config = GetModuleConfig(/*fdo_profile=*/"");
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  EXPECT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/1));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest, LargeIndependentFillsAreForcedEarly) {
  constexpr absl::string_view kHloModule = R"(
HloModule test

fill_body {
  zero = f32[] constant(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(zero), dimensions={}
}

iota_body {
  ROOT iota = s32[512,512]{1,0} iota(), iota_dimension=0
}

small_body {
  one = f32[] constant(1)
  ROOT broadcast = f32[16,16]{1,0} broadcast(one), dimensions={}
}

scale_body {
  p = f32[512,512]{1,0} parameter(0)
  two = f32[] constant(2)
  broadcast = f32[512,512]{1,0} broadcast(two), dimensions={}
  ROOT multiply = f32[512,512]{1,0} multiply(p, broadcast)
}

earliest_body {
  zero = f32[] constant(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(zero), dimensions={}
}

grouped_body {
  zero = f32[] constant(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(zero), dimensions={}
}

streamed_body {
  zero = f32[] constant(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(zero), dimensions={}
}

multi_body {
  zero = f32[] constant(0)
  broadcast = f32[384,384]{1,0} broadcast(zero), dimensions={}
  copy = f32[384,384]{1,0} copy(broadcast)
  ROOT tuple = (f32[384,384]{1,0}, f32[384,384]{1,0}) tuple(broadcast, copy)
}

small_multi_body {
  zero = f32[] constant(0)
  broadcast = f32[256,256]{1,0} broadcast(zero), dimensions={}
  copy = f32[256,256]{1,0} copy(broadcast)
  ROOT tuple = (f32[256,256]{1,0}, f32[256,256]{1,0}) tuple(broadcast, copy)
}

scalar_param_fill_body {
  s = f32[] parameter(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(s), dimensions={}
}

tuple_scalar_fill_body {
  s = f32[] parameter(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(s), dimensions={}
}

computed_scalar_fill_body {
  s = f32[] parameter(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(s), dimensions={}
}

broadcast_1d_param_body {
  v = f32[512]{0} parameter(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(v), dimensions={1}
}

low_amplification_param_body {
  m = f32[64,512]{1,0} parameter(0)
  b = f32[8,64,512]{2,1,0} broadcast(m), dimensions={1,2}
  ROOT bitcast = f32[512,512]{1,0} bitcast(b)
}

reduce_add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
}

reduced_scalar_fill_body {
  s = f32[] parameter(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(s), dimensions={}
}

collective_scalar_fill_body {
  s = f32[] parameter(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(s), dimensions={}
}

mixed_operands_body {
  p = f32[512,512]{1,0} parameter(0)
  s = f32[] parameter(1)
  b = f32[512,512]{1,0} broadcast(s), dimensions={}
  ROOT sum = f32[512,512]{1,0} add(p, b)
}

ENTRY main {
  p0 = f32[512,512]{1,0} parameter(0)
  s0 = f32[] parameter(1)
  p_tuple = (f32[], f32[512,512]{1,0}) parameter(2)
  p_1d = f32[512]{0} parameter(3)
  p_64x512 = f32[64,512]{1,0} parameter(4)
  s_tuple = f32[] get-tuple-element(p_tuple), index=0
  neg_s0 = f32[] negate(s0)
  zero = f32[] constant(0)
  reduced_p0 = f32[] reduce(p0, zero), dimensions={0,1}, to_apply=reduce_add
  ar_s0_start = f32[] all-reduce-start(s0), to_apply=reduce_add
  ar_s0_done = f32[] all-reduce-done(ar_s0_start)
  fill = f32[512,512]{1,0} fusion(), kind=kLoop, calls=fill_body
  iota_fill = s32[512,512]{1,0} fusion(), kind=kLoop, calls=iota_body
  scalar_param_fill = f32[512,512]{1,0} fusion(s0), kind=kLoop, calls=scalar_param_fill_body
  tuple_scalar_fill = f32[512,512]{1,0} fusion(s_tuple), kind=kLoop, calls=tuple_scalar_fill_body
  computed_scalar_fill = f32[512,512]{1,0} fusion(neg_s0), kind=kLoop, calls=computed_scalar_fill_body
  broadcast_1d_param_fill = f32[512,512]{1,0} fusion(p_1d), kind=kLoop, calls=broadcast_1d_param_body
  low_amplification_param_fill = f32[512,512]{1,0} fusion(p_64x512), kind=kLoop, calls=low_amplification_param_body
  reduced_scalar_fill = f32[512,512]{1,0} fusion(reduced_p0), kind=kLoop, calls=reduced_scalar_fill_body
  collective_scalar_fill = f32[512,512]{1,0} fusion(ar_s0_done), kind=kLoop, calls=collective_scalar_fill_body
  mixed_operands = f32[512,512]{1,0} fusion(p0, s0), kind=kLoop, calls=mixed_operands_body
  small_fill = f32[16,16]{1,0} fusion(), kind=kLoop, calls=small_body
  scaled = f32[512,512]{1,0} fusion(p0), kind=kLoop, calls=scale_body
  earliest_fill = f32[512,512]{1,0} fusion(), kind=kLoop, calls=earliest_body, backend_config={"force_earliest_schedule":true}
  grouped_fill = f32[512,512]{1,0} fusion(), kind=kLoop, calls=grouped_body, frontend_attributes={_scheduling_group_id="0"}
  streamed_fill = f32[512,512]{1,0} fusion(), kind=kLoop, calls=streamed_body, backend_config={"operation_queue_id":"1"}
  multi_fill = (f32[384,384]{1,0}, f32[384,384]{1,0}) fusion(), kind=kLoop, calls=multi_body
  small_multi_fill = (f32[256,256]{1,0}, f32[256,256]{1,0}) fusion(), kind=kLoop, calls=small_multi_body
  ROOT result = (f32[512,512]{1,0}, s32[512,512]{1,0}, f32[512,512]{1,0}, f32[512,512]{1,0}, f32[512,512]{1,0}, f32[512,512]{1,0}, f32[512,512]{1,0}, f32[512,512]{1,0}, f32[512,512]{1,0}, f32[512,512]{1,0}, f32[16,16]{1,0}, f32[512,512]{1,0}, f32[512,512]{1,0}, f32[512,512]{1,0}, f32[512,512]{1,0}, (f32[384,384]{1,0}, f32[384,384]{1,0}), (f32[256,256]{1,0}, f32[256,256]{1,0})) tuple(fill, iota_fill, scalar_param_fill, tuple_scalar_fill, computed_scalar_fill, broadcast_1d_param_fill, low_amplification_param_fill, reduced_scalar_fill, collective_scalar_fill, mixed_operands, small_fill, scaled, earliest_fill, grouped_fill, streamed_fill, multi_fill, small_multi_fill)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  HloComputation* computation = module->entry_computation();
  HloSchedule schedule(module.get());
  for (HloComputation* scheduled_computation :
       module->MakeNonfusionComputations()) {
    schedule.set_sequence(scheduled_computation,
                          scheduled_computation->MakeInstructionPostOrder());
  }
  ASSERT_OK(module->set_schedule(std::move(schedule)));

  SchedulerConfig config;
  auto tracker = std::make_shared<GpuAsyncTracker>(config);
  auto latency_estimator =
      std::make_shared<GpuLatencyEstimator>(/*pointer_size=*/8);
  stream_executor::DeviceDescription gpu_device_info =
      TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  GpuAliasInfo alias_info(gpu_device_info);
  auto scheduling_context = std::make_shared<const SchedulingContext>(
      module.get(), latency_estimator, tracker, &alias_info);
  std::vector<HloInstruction*> post_order =
      computation->MakeInstructionPostOrder();
  // The graph constructor runs PostProcessScheduleGraph.
  HloScheduleGraph graph(&post_order, scheduling_context);

  auto node = [&](absl::string_view name) -> const HloGraphNode& {
    return graph.GetNode(computation->GetInstructionWithName(name));
  };
  EXPECT_TRUE(node("fill").GetForceEarly());
  EXPECT_TRUE(node("iota_fill").GetForceEarly());
  EXPECT_TRUE(node("scalar_param_fill").GetForceEarly());
  EXPECT_TRUE(node("tuple_scalar_fill").GetForceEarly());
  EXPECT_TRUE(node("computed_scalar_fill").GetForceEarly());
  EXPECT_TRUE(node("broadcast_1d_param_fill").GetForceEarly());
  // Fusions with <100x amplification, scalar operands derived from large-tensor
  // reductions or collectives, small fills, and parameters are left alone.
  EXPECT_FALSE(node("low_amplification_param_fill").GetForceEarly());
  EXPECT_FALSE(node("reduced_scalar_fill").GetForceEarly());
  EXPECT_FALSE(node("collective_scalar_fill").GetForceEarly());
  EXPECT_FALSE(node("mixed_operands").GetForceEarly());
  EXPECT_FALSE(node("small_fill").GetForceEarly());
  EXPECT_FALSE(node("scaled").GetForceEarly());
  EXPECT_FALSE(node("p0").GetForceEarly());
  // Explicit placement constraints win over the fill heuristic.
  EXPECT_FALSE(node("earliest_fill").GetForceEarly());
  EXPECT_TRUE(node("earliest_fill").GetForceDelay());
  EXPECT_FALSE(node("grouped_fill").GetForceEarly());
  EXPECT_FALSE(node("streamed_fill").GetForceEarly());
  // Multi-output fills count the bytes of all outputs: two 576 KiB outputs
  // qualify, two 256 KiB outputs do not.
  EXPECT_TRUE(node("multi_fill").GetForceEarly());
  EXPECT_FALSE(node("small_multi_fill").GetForceEarly());
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       LargeFillIsScheduledNextToItsUserAfterLoop) {
  // The latency hiding scheduler only schedules computations that contain an
  // async op, so an unrelated all-reduce keeps the entry computation on its
  // path.
  constexpr absl::string_view kHloModule = R"(
HloModule test

apply_op {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

fill_body {
  zero = f32[] constant(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(zero), dimensions={}
}

condition {
  p = (s32[], f32[512,512]{1,0}) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  limit = s32[] constant(4)
  ROOT compare = pred[] compare(i, limit), direction=LT
}

body {
  p = (s32[], f32[512,512]{1,0}) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[512,512]{1,0} get-tuple-element(p), index=1
  one = s32[] constant(1)
  next = s32[] add(i, one)
  negated = f32[512,512]{1,0} negate(x)
  ROOT tuple = (s32[], f32[512,512]{1,0}) tuple(next, negated)
}

ENTRY main {
  input = f32[512,512]{1,0} parameter(0)
  other = f32[512,512]{1,0} parameter(1)
  zero = s32[] constant(0)
  initial = (s32[], f32[512,512]{1,0}) tuple(zero, input)
  fill = f32[512,512]{1,0} fusion(), kind=kLoop, calls=fill_body
  loop = (s32[], f32[512,512]{1,0}) while(initial), condition=condition, body=body
  looped = f32[512,512]{1,0} get-tuple-element(loop), index=1
  sum = f32[512,512]{1,0} add(looped, fill)
  ar-start = f32[512,512]{1,0} all-reduce-start(other), to_apply=apply_op
  ar-done = f32[512,512]{1,0} all-reduce-done(ar-start)
  ROOT result = (f32[512,512]{1,0}, f32[512,512]{1,0}) tuple(sum, ar-done)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(
                           kHloModule, GetModuleConfig(/*fdo_profile=*/"")));
  ASSERT_OK(ScheduleModule(module.get()));
  std::vector<HloInstruction*> sequence =
      module->schedule().sequence(module->entry_computation()).instructions();

  // The fill's buffer is not live across the loop. Only the no-op
  // get-tuple-element, which the scheduler emits as soon as it is ready, may
  // sit between the fill and its user.
  EXPECT_LT(GetIndexByName(sequence, "loop"), GetIndexByName(sequence, "fill"));
  EXPECT_LT(GetIndexByName(sequence, "fill"),
            GetIndexByName(sequence, "looped"));
  EXPECT_LT(GetIndexByName(sequence, "looped"),
            GetIndexByName(sequence, "sum"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       LargeScalarParameterFillIsScheduledNextToItsUserAfterLoop) {
  constexpr absl::string_view kHloModule = R"(
HloModule test

apply_op {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

scalar_fill_body {
  s = f32[] parameter(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(s), dimensions={}
}

condition {
  p = (s32[], f32[512,512]{1,0}) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  limit = s32[] constant(4)
  ROOT compare = pred[] compare(i, limit), direction=LT
}

body {
  p = (s32[], f32[512,512]{1,0}) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[512,512]{1,0} get-tuple-element(p), index=1
  one = s32[] constant(1)
  next = s32[] add(i, one)
  negated = f32[512,512]{1,0} negate(x)
  ROOT tuple = (s32[], f32[512,512]{1,0}) tuple(next, negated)
}

ENTRY main {
  input = f32[512,512]{1,0} parameter(0)
  other = f32[512,512]{1,0} parameter(1)
  scalar_val = f32[] parameter(2)
  zero = s32[] constant(0)
  initial = (s32[], f32[512,512]{1,0}) tuple(zero, input)
  scalar_fill = f32[512,512]{1,0} fusion(scalar_val), kind=kLoop, calls=scalar_fill_body
  loop = (s32[], f32[512,512]{1,0}) while(initial), condition=condition, body=body
  looped = f32[512,512]{1,0} get-tuple-element(loop), index=1
  sum = f32[512,512]{1,0} add(looped, scalar_fill)
  ar-start = f32[512,512]{1,0} all-reduce-start(other), to_apply=apply_op
  ar-done = f32[512,512]{1,0} all-reduce-done(ar-start)
  ROOT result = (f32[512,512]{1,0}, f32[512,512]{1,0}) tuple(sum, ar-done)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(
                           kHloModule, GetModuleConfig(/*fdo_profile=*/"")));
  ASSERT_OK(ScheduleModule(module.get()));
  HloComputation* computation = module->entry_computation();
  std::vector<HloInstruction*> sequence =
      module->schedule().sequence(computation).instructions();

  // Even though `scalar_fill` takes a scalar parameter operand, its 1 MiB
  // output buffer should be sunk after `loop` right before its consumer rather
  // than floating above `loop`.
  EXPECT_LT(GetIndexByName(sequence, "loop"),
            GetIndexByName(sequence, "scalar_fill"));
  EXPECT_LT(GetIndexByName(sequence, "scalar_fill"),
            GetIndexByName(sequence, "looped"));
  EXPECT_LT(GetIndexByName(sequence, "looped"),
            GetIndexByName(sequence, "sum"));

  SchedulerConfig config;
  auto tracker = std::make_shared<GpuAsyncTracker>(config);
  auto latency_estimator =
      std::make_shared<GpuLatencyEstimator>(/*pointer_size=*/8);
  stream_executor::DeviceDescription gpu_device_info =
      TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  GpuAliasInfo alias_info(gpu_device_info);
  auto scheduling_context = std::make_shared<const SchedulingContext>(
      module.get(), latency_estimator, tracker, &alias_info);
  LatencyHidingScheduler::SchedulerStatistics stats =
      LatencyHidingScheduler::LatencyHidingStatistics(computation, sequence,
                                                      scheduling_context);
  // Sinking the 1 MiB `scalar_fill` below `loop` keeps peak memory pressure at
  // 2 MiB instead of 3 MiB.
  EXPECT_EQ(stats.memory_pressure_peak, 2 * 1024 * 1024);
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       LargeComputedScalarFillIsScheduledNextToItsUserAfterLoop) {
  constexpr absl::string_view kHloModule = R"(
HloModule test

apply_op {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

scalar_fill_body {
  s = f32[] parameter(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(s), dimensions={}
}

condition {
  p = (s32[], f32[512,512]{1,0}) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  limit = s32[] constant(4)
  ROOT compare = pred[] compare(i, limit), direction=LT
}

body {
  p = (s32[], f32[512,512]{1,0}) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  x = f32[512,512]{1,0} get-tuple-element(p), index=1
  one = s32[] constant(1)
  next = s32[] add(i, one)
  negated = f32[512,512]{1,0} negate(x)
  ROOT tuple = (s32[], f32[512,512]{1,0}) tuple(next, negated)
}

ENTRY main {
  input = f32[512,512]{1,0} parameter(0)
  other = f32[512,512]{1,0} parameter(1)
  scalar_val = f32[] parameter(2)
  neg_scalar = f32[] negate(scalar_val)
  zero = s32[] constant(0)
  initial = (s32[], f32[512,512]{1,0}) tuple(zero, input)
  computed_fill = f32[512,512]{1,0} fusion(neg_scalar), kind=kLoop, calls=scalar_fill_body
  loop = (s32[], f32[512,512]{1,0}) while(initial), condition=condition, body=body
  looped = f32[512,512]{1,0} get-tuple-element(loop), index=1
  sum = f32[512,512]{1,0} add(looped, computed_fill)
  ar-start = f32[512,512]{1,0} all-reduce-start(other), to_apply=apply_op
  ar-done = f32[512,512]{1,0} all-reduce-done(ar-start)
  ROOT result = (f32[512,512]{1,0}, f32[512,512]{1,0}) tuple(sum, ar-done)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(
                           kHloModule, GetModuleConfig(/*fdo_profile=*/"")));
  ASSERT_OK(ScheduleModule(module.get()));
  HloComputation* computation = module->entry_computation();
  std::vector<HloInstruction*> sequence =
      module->schedule().sequence(computation).instructions();

  // Because `neg_scalar` is a pure scalar subgraph rooted at a parameter,
  // `computed_fill` is forced early in bottom-up scheduling and placed after
  // `loop` right before its consumer `sum`.
  EXPECT_LT(GetIndexByName(sequence, "loop"),
            GetIndexByName(sequence, "computed_fill"));
  EXPECT_LT(GetIndexByName(sequence, "computed_fill"),
            GetIndexByName(sequence, "looped"));
  EXPECT_LT(GetIndexByName(sequence, "looped"),
            GetIndexByName(sequence, "sum"));

  SchedulerConfig config;
  auto tracker = std::make_shared<GpuAsyncTracker>(config);
  auto latency_estimator =
      std::make_shared<GpuLatencyEstimator>(/*pointer_size=*/8);
  stream_executor::DeviceDescription gpu_device_info =
      TestGpuDeviceInfo::CudaOrRocmDeviceInfo();
  GpuAliasInfo alias_info(gpu_device_info);
  auto scheduling_context = std::make_shared<const SchedulingContext>(
      module.get(), latency_estimator, tracker, &alias_info);
  LatencyHidingScheduler::SchedulerStatistics stats =
      LatencyHidingScheduler::LatencyHidingStatistics(computation, sequence,
                                                      scheduling_context);
  // Sinking the 1 MiB `computed_fill` below `loop` keeps peak memory pressure
  // at 2 MiB instead of 3 MiB.
  EXPECT_EQ(stats.memory_pressure_peak, 2 * 1024 * 1024);
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       LargeFillUsedAfterCollectiveStaysOutOfOverlapWindow) {
  constexpr absl::string_view kHloModule = R"(
HloModule test

apply_op {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

fill_body {
  zero = f32[] constant(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(zero), dimensions={}
}

ENTRY main {
  p0 = f32[512,512]{1,0} parameter(0)
  p1 = f32[512,512]{1,0} parameter(1)
  ar-start = f32[512,512]{1,0} all-reduce-start(p0), to_apply=apply_op
  ar-done = f32[512,512]{1,0} all-reduce-done(ar-start)
  negated = f32[512,512]{1,0} negate(p1)
  fill = f32[512,512]{1,0} fusion(), kind=kLoop, calls=fill_body
  sum = f32[512,512]{1,0} add(ar-done, fill)
  ROOT result = (f32[512,512]{1,0}, f32[512,512]{1,0}) tuple(sum, negated)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(
                           kHloModule, GetModuleConfig(/*fdo_profile=*/"")));
  ASSERT_OK(ScheduleModule(module.get()));
  std::vector<HloInstruction*> sequence =
      module->schedule().sequence(module->entry_computation()).instructions();

  // In the bottom-up pass the fill becomes ready together with ar-done and is
  // picked first, so it lands after the collective completes rather than
  // inside the overlap window, directly before its user.
  EXPECT_LT(GetIndexByName(sequence, "ar-done"),
            GetIndexByName(sequence, "fill"));
  EXPECT_EQ(GetIndexByName(sequence, "fill") + 1,
            GetIndexByName(sequence, "sum"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       LargeFillUsedInsideOverlapWindowStaysNextToItsUser) {
  constexpr absl::string_view kHloModule = R"(
HloModule test

apply_op {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT add = f32[] add(x, y)
}

fill_body {
  zero = f32[] constant(0)
  ROOT broadcast = f32[512,512]{1,0} broadcast(zero), dimensions={}
}

ENTRY main {
  p0 = f32[512,512]{1,0} parameter(0)
  ar-start = f32[512,512]{1,0} all-reduce-start(p0), to_apply=apply_op
  ar-done = f32[512,512]{1,0} all-reduce-done(ar-start)
  fill = f32[512,512]{1,0} fusion(), kind=kLoop, calls=fill_body
  negated = f32[512,512]{1,0} negate(fill)
  ROOT result = (f32[512,512]{1,0}, f32[512,512]{1,0}) tuple(ar-done, negated)
}
)";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(
                           kHloModule, GetModuleConfig(/*fdo_profile=*/"")));
  ASSERT_OK(ScheduleModule(module.get()));
  std::vector<HloInstruction*> sequence =
      module->schedule().sequence(module->entry_computation()).instructions();

  // The scheduler overlaps `negated` with the collective. The fill follows it
  // into the window, directly before it, so the fill's cost still counts
  // toward hiding the collective's latency.
  EXPECT_LT(GetIndexByName(sequence, "ar-start"),
            GetIndexByName(sequence, "fill"));
  EXPECT_LT(GetIndexByName(sequence, "fill"),
            GetIndexByName(sequence, "ar-done"));
  EXPECT_EQ(GetIndexByName(sequence, "fill") + 1,
            GetIndexByName(sequence, "negated"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       OverlapLimitResolvesAsyncStartThroughIntermediaries) {
  // The optimization barrier forces both all-gathers to be in flight at the
  // same time. Each async-done reaches its async-start through a tuple, the
  // barrier, and a gte rather than as a direct operand. Every group of `ag0`
  // shares at most one device with every group of `ag1`, so the overlap is
  // allowed.
  constexpr absl::string_view kHloModule = R"hlo(
HloModule test, replica_count=4

ag0 {
  p = f32[1] parameter(0)
  ROOT ag = f32[2] all-gather(p), dimensions={0}, replica_groups={{0,1},{2,3}}
}

ag1 {
  p = f32[1] parameter(0)
  ROOT ag = f32[2] all-gather(p), dimensions={0}, replica_groups={{0,2},{1,3}}
}

ENTRY main {
  p0 = f32[1] parameter(0)
  p1 = f32[1] parameter(1)

  ag0-start = ((f32[1]), f32[2]) async-start(p0), calls=ag0
  ag1-start = ((f32[1]), f32[2]) async-start(p1), calls=ag1
  starts = (((f32[1]), f32[2]), ((f32[1]), f32[2])) tuple(ag0-start, ag1-start)

  barrier = (((f32[1]), f32[2]), ((f32[1]), f32[2])) opt-barrier(starts)

  ag0-future = ((f32[1]), f32[2]) get-tuple-element(barrier), index=0
  ag1-future = ((f32[1]), f32[2]) get-tuple-element(barrier), index=1

  ag0-done = f32[2] async-done(ag0-future), calls=ag0
  ag1-done = f32[2] async-done(ag1-future), calls=ag1

  ROOT result = (f32[2], f32[2]) tuple(ag0-done, ag1-done)
})hlo";

  HloModuleConfig config = GetModuleConfig(/*fdo_profile=*/"");
  config.set_replica_count(4);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_collective_multi_streaming(true);

  EXPECT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/2));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       OverlapLimitRejectsLoopCarriedAsyncDoneWithUnknownStart) {
  // A pipelined all-gather: `next-future` is started in one iteration and
  // completed by `carried-done` in the next. `while_body` is scheduled on its
  // own, so the start of `carried-done` is unknown there and its participating
  // devices cannot be checked. The optimization barriers force
  // `x-start` to be in flight when `carried-done` is scheduled, so the
  // scheduler conservatively refuses to schedule `carried-done` and fails, even
  // though the two all-gathers share at most one device.
  constexpr absl::string_view kHloModule = R"hlo(
HloModule test, replica_count=4

ag0 {
  p = f32[1] parameter(0)
  ROOT ag = f32[2] all-gather(p), dimensions={0}, replica_groups={{0,1},{2,3}}
}

ag1 {
  p = f32[1] parameter(0)
  ROOT ag = f32[2] all-gather(p), dimensions={0}, replica_groups={{0,2},{1,3}}
}

while_cond {
  state = ((f32[1]), f32[2]) parameter(0)
  ROOT continue = pred[] constant(false)
}

while_body {
  carried-future = ((f32[1]), f32[2]) parameter(0)
  c = f32[1] constant({1})

  x-start = ((f32[1]), f32[2]) async-start(c), calls=ag1

  futures = (((f32[1]), f32[2]), ((f32[1]), f32[2]))
    tuple(carried-future, x-start)
  futures-barrier = (((f32[1]), f32[2]), ((f32[1]), f32[2]))
    opt-barrier(futures)

  carried-future-gte = ((f32[1]), f32[2]) get-tuple-element(futures-barrier),
    index=0
  carried-done = f32[2] async-done(carried-future-gte), calls=ag0

  x-future = ((f32[1]), f32[2]) get-tuple-element(futures-barrier), index=1
  pending = (f32[2], ((f32[1]), f32[2])) tuple(carried-done, x-future)
  pending-barrier = (f32[2], ((f32[1]), f32[2])) opt-barrier(pending)

  x-future-gte = ((f32[1]), f32[2]) get-tuple-element(pending-barrier),
    index=1
  x-done = f32[2] async-done(x-future-gte), calls=ag1

  ROOT next-future = ((f32[1]), f32[2]) async-start(c), calls=ag0
}

ENTRY main {
  p0 = f32[1] parameter(0)
  prologue-future = ((f32[1]), f32[2]) async-start(p0), calls=ag0
  loop = ((f32[1]), f32[2]) while(prologue-future), condition=while_cond,
    body=while_body
  ROOT epilogue-done = f32[2] async-done(loop), calls=ag0
})hlo";

  HloModuleConfig config = GetModuleConfig(/*fdo_profile=*/"");
  config.set_replica_count(4);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_collective_multi_streaming(true);

  EXPECT_THAT(
      ScheduleModule(module.get(), /*num_parallel_resources=*/2),
      absl_testing::StatusIs(
          absl::StatusCode::kInternal,
          HasSubstr("carried-done: Skipped due to kExceedsOverlapLimit")));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       NopDoesNotPinIndependentOpOutsideCollective) {
  // Bottom-up scheduling pops `act_bitcast` (0-cost NOP) before `act`. With a
  // non-zero synchronous edge latency, `act` would get a positive ready
  // interval (fake stall) and lose `kLessStall` to `weight_convert`, pinning
  // `weight_convert` outside `[ag_start, ag_done]`.
  constexpr absl::string_view kHloModule = R"hlo(
HloModule test, replica_count=2

act_body {
  p = bf16[2048,512]{1,0} parameter(0)
  ROOT neg = bf16[2048,512]{1,0} negate(p)
}

convert_body {
  w = s8[2048,512]{1,0} parameter(0)
  ROOT c = bf16[2048,512]{1,0} convert(w)
}

consumer_body {
  a = bf16[2048,512]{1,0} parameter(0)
  b = bf16[2048,512]{1,0} parameter(1)
  ROOT add = bf16[2048,512]{1,0} add(a, b)
}

ENTRY main {
  p0 = bf16[2048,256]{1,0} parameter(0)
  w = s8[2048,512]{1,0} parameter(1)
  ag_start = (bf16[2048,256]{1,0}, bf16[2048,512]{1,0}) all-gather-start(p0),
      dimensions={1}, replica_groups={{0,1}}
  ag_done = bf16[2048,512]{1,0} all-gather-done(ag_start)
  act = bf16[2048,512]{1,0} fusion(ag_done), kind=kLoop, calls=act_body
  act_bitcast = bf16[2048,512]{1,0} bitcast(act)
  weight_convert = bf16[2048,512]{1,0} fusion(w), kind=kLoop, calls=convert_body
  ROOT consumer = bf16[2048,512]{1,0} fusion(act_bitcast, weight_convert),
      kind=kLoop, calls=consumer_body
})hlo";

  HloModuleConfig config = GetModuleConfig(/*fdo_profile=*/"");
  config.set_replica_count(2);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  // Verify GpuLatencyEstimator assigns 0 latency to non-async edges.
  GpuLatencyEstimator estimator(/*pointer_size=*/8);
  HloComputation* entry = module->entry_computation();
  HloGraphNode act_node(entry->GetInstructionWithName("act"), 0);
  HloGraphNode bitcast_node(entry->GetInstructionWithName("act_bitcast"), 1);
  HloGraphNode ag_start_node(entry->GetInstructionWithName("ag_start"), 2);
  HloGraphNode ag_done_node(entry->GetInstructionWithName("ag_done"), 3);
  EXPECT_EQ(estimator.GetLatencyBetween(act_node, bitcast_node), 0.0);
  EXPECT_GT(estimator.GetLatencyBetween(ag_start_node, ag_done_node), 0.0);

  ASSERT_OK(ScheduleModule(module.get()));
  const std::vector<HloInstruction*>& sequence =
      module->schedule().sequence(entry).instructions();
  EXPECT_LT(GetIndexByName(sequence, "ag_start"),
            GetIndexByName(sequence, "weight_convert"));
  EXPECT_LT(GetIndexByName(sequence, "weight_convert"),
            GetIndexByName(sequence, "ag_done"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       SubMicrosecondOpUnderSolDoesNotPinIndependentOpOutsideCollective) {
  // Under SolLatencyEstimator on H100, `tiny_fusion` is a non-NOP kLoop fusion
  // with sub-microsecond NodeCost (< 1.0 us). Without 0-latency non-async
  // edges, scheduling `tiny_fusion` bottom-up would create a fake stall on
  // `act`, causing `weight_convert` to win `kLessStall` and land outside
  // `[ag_start, ag_done]`.
  constexpr absl::string_view kHloModule = R"hlo(
HloModule test, replica_count=8

act_body {
  p = bf16[2048,4096]{1,0} parameter(0)
  ROOT neg = bf16[2048,4096]{1,0} negate(p)
}

tiny_body {
  p = bf16[2048,4096]{1,0} parameter(0)
  s = bf16[1,4]{1,0} slice(p), slice={[0:1], [0:4]}
  ROOT neg = bf16[1,4]{1,0} negate(s)
}

convert_body {
  w = s8[16384,4096]{1,0} parameter(0)
  ROOT c = bf16[16384,4096]{1,0} convert(w)
}

consumer_body {
  t = bf16[1,4]{1,0} parameter(0)
  w = bf16[16384,4096]{1,0} parameter(1)
  s = bf16[1,1]{1,0} slice(t), slice={[0:1], [0:1]}
  r = bf16[] reshape(s)
  b = bf16[16384,4096]{1,0} broadcast(r), dimensions={}
  ROOT add = bf16[16384,4096]{1,0} add(w, b)
}

ENTRY main {
  p0 = bf16[2048,512]{1,0} parameter(0)
  w = s8[16384,4096]{1,0} parameter(1)
  ag_start = (bf16[2048,512]{1,0}, bf16[2048,4096]{1,0}) all-gather-start(p0),
      dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}
  ag_done = bf16[2048,4096]{1,0} all-gather-done(ag_start)
  act = bf16[2048,4096]{1,0} fusion(ag_done), kind=kLoop, calls=act_body
  tiny_fusion = bf16[1,4]{1,0} fusion(act), kind=kLoop, calls=tiny_body
  weight_convert = bf16[16384,4096]{1,0} fusion(w), kind=kLoop,
      calls=convert_body
  ROOT consumer = bf16[16384,4096]{1,0} fusion(tiny_fusion, weight_convert),
      kind=kLoop, calls=consumer_body
})hlo";

  HloModuleConfig config = GetModuleConfig(/*fdo_profile=*/"");
  config.set_replica_count(8);
  config.mutable_debug_options()
      .set_xla_gpu_enable_analytical_sol_latency_estimator(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  stream_executor::DeviceDescription h100_device_info =
      TestGpuDeviceInfo::H100SXMDeviceInfo();
  ASSERT_TRUE(
      SolLatencyEstimator::IsSupportedForModule(*module, h100_device_info));
  HloComputation* entry = module->entry_computation();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SolLatencyEstimator> sol_estimator,
      SolLatencyEstimator::Create(
          SchedulerConfig{},
          std::make_unique<GpuLatencyEstimator>(/*pointer_size=*/8),
          h100_device_info, ShapeSizeBytesFunction(/*pointer_size=*/8), entry));
  const HloInstruction* tiny_fusion =
      entry->GetInstructionWithName("tiny_fusion");
  const LatencyEstimator::TimeCost tiny_cost =
      sol_estimator->NodeCost(tiny_fusion);
  ASSERT_GT(tiny_cost, 0.0);
  ASSERT_LT(tiny_cost, 1.0);
  EXPECT_EQ(sol_estimator->GetLatencyBetween(
                HloGraphNode(entry->GetInstructionWithName("act"),
                             /*original_position=*/0),
                HloGraphNode(tiny_fusion, /*original_position=*/1)),
            0.0);

  GpuAliasInfo alias_info(h100_device_info);
  ASSERT_OK(ScheduleGpuModule(module.get(), /*pointer_size=*/8,
                              h100_device_info, &mlir_context_, &alias_info));

  const std::vector<HloInstruction*>& sequence =
      module->schedule().sequence(entry).instructions();
  EXPECT_LT(GetIndexByName(sequence, "ag_start"),
            GetIndexByName(sequence, "weight_convert"));
  EXPECT_LT(GetIndexByName(sequence, "weight_convert"),
            GetIndexByName(sequence, "ag_done"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       ScheduleAsyncCollectiveFusionAsCollective) {
  constexpr absl::string_view kFdoProfile = R"pb(
    costs { name: "add" cost_us: 100000.0 }
  )pb";
  constexpr absl::string_view kHloModule = R"hlo(
    HloModule test, replica_count=2

    fused_ag0 {
      p0 = f32[4] parameter(0)
      ROOT ag = f32[8] all-gather(p0), dimensions={0}, replica_groups={{0,1}}
    }

    fused_ag1 {
      p0 = f32[4] parameter(0)
      ROOT ag = f32[8] all-gather(p0), dimensions={0}, replica_groups={{0,1}}
    }

    ENTRY main {
      p0 = f32[4] parameter(0)
      p1 = f32[4] parameter(1)
      start0 = ((f32[4]), f32[8]) fusion-start(p0), kind=kCustom,
        calls=fused_ag0,
        backend_config={"fusion_backend_config":{"kind":"__triton_collective"}}
      start1 = ((f32[4]), f32[8]) fusion-start(p0), kind=kCustom,
        calls=fused_ag1,
        backend_config={"fusion_backend_config":{"kind":"__triton_collective"}}
      add = f32[4] add(p1, p1)
      done0 = f32[8] fusion-done(start0)
      done1 = f32[8] fusion-done(start1)
      ROOT result = (f32[8], f32[8], f32[4]) tuple(done0, done1, add)
    }
  )hlo";

  HloModuleConfig config = GetModuleConfig(kFdoProfile);
  config.set_replica_count(2);
  DeviceAssignment device_assignment(/*replica_count=*/2,
                                     /*computation_count=*/1);
  device_assignment(0, 0) = 0;
  device_assignment(1, 0) = 1;
  config.set_static_device_assignment(device_assignment);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));

  HloInstruction* start0 = FindInstruction(module.get(), "start0");
  HloInstruction* done0 = FindInstruction(module.get(), "done0");
  SchedulerConfig sched_config;
  GpuAsyncTracker async_tracker(sched_config);
  EXPECT_TRUE(async_tracker.IsSupportedAsyncStart(*start0));
  EXPECT_TRUE(async_tracker.IsSupportedAsyncDone(*done0));
  const int64_t collective_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamCollectives);
  absl::Span<const ResourcePair> start_resources =
      async_tracker.GetResourcesFromInstruction(*start0);
  ASSERT_EQ(start_resources.size(), 1);
  EXPECT_EQ(start_resources[0].first, collective_resource);
  EXPECT_EQ(start_resources[0].second, ResourceUsageType::kResourceRelease);
  absl::Span<const ResourcePair> done_resources =
      async_tracker.GetResourcesFromInstruction(*done0);
  ASSERT_EQ(done_resources.size(), 1);
  EXPECT_EQ(done_resources[0].first, collective_resource);
  EXPECT_EQ(done_resources[0].second, ResourceUsageType::kResourceOccupy);

  // Even with num_parallel_resources=2, collective fusions have opaque device
  // groups so GpuScheduleCrossesOverlapLimit conservatively serializes them
  // while still overlapping `add` with one of the collectives.
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_collective_multi_streaming(true);
  ASSERT_OK(ScheduleModule(module.get(), /*num_parallel_resources=*/2,
                           DebugOptions::PGLE_STRICTNESS_LEVEL_OFF));

  std::vector<HloInstruction*> sequence =
      module->schedule().sequence(module->entry_computation()).instructions();
  const int start0_idx = GetIndexByName(sequence, "start0");
  const int done0_idx = GetIndexByName(sequence, "done0");
  const int start1_idx = GetIndexByName(sequence, "start1");
  const int done1_idx = GetIndexByName(sequence, "done1");
  const int add_idx = GetIndexByName(sequence, "add");
  EXPECT_TRUE(done0_idx < start1_idx || done1_idx < start0_idx);
  EXPECT_TRUE((start0_idx < add_idx && add_idx < done0_idx) ||
              (start1_idx < add_idx && add_idx < done1_idx));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       LightweightIndependentParamFusionRespectsCommandBufferThreshold) {
  // Under SolLatencyEstimator on H100:
  // - rows=1024 (~8 us) lies between kNcclKernelLaunchOverhead (5 us) and
  //   3 * kNcclKernelLaunchOverhead (15 us): pinned after `ag_done` without
  //   COLLECTIVES in command buffers, overlapped when COLLECTIVES is enabled.
  // - rows=8192 (~60 us) exceeds 15 us: overlaps even without command buffers.
  auto make_hlo = [](int rows, absl::string_view fusion_kind) {
    return absl::Substitute(R"hlo(
HloModule test, replica_count=8
convert_body {
  w = f32[$0,4096]{1,0} parameter(0)
  ROOT c = f16[$0,4096]{1,0} convert(w)
}
consumer_body {
  a = f16[$0,4096]{1,0} parameter(0)
  w = f16[$0,4096]{1,0} parameter(1)
  ROOT add = f16[$0,4096]{1,0} add(a, w)
}
ENTRY main {
  p0 = f16[$0,512]{1,0} parameter(0)
  w = f32[$0,4096]{1,0} parameter(1)
  ag_start = (f16[$0,512]{1,0}, f16[$0,4096]{1,0}) all-gather-start(p0),
      dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}
  ag_done = f16[$0,4096]{1,0} all-gather-done(ag_start)
  weight_convert = f16[$0,4096]{1,0} fusion(w), kind=$1, calls=convert_body
  ROOT consumer = f16[$0,4096]{1,0} fusion(ag_done, weight_convert),
      kind=kLoop, calls=consumer_body
})hlo",
                            rows, fusion_kind);
  };

  const stream_executor::DeviceDescription h100 =
      TestGpuDeviceInfo::H100SXMDeviceInfo();
  GpuAliasInfo alias_info(h100);
  struct CaseOptions {
    int rows;
    bool collectives_in_cmd_buf;
    absl::string_view fdo_profile = "";
    bool enable_sol = true;
    absl::string_view fusion_kind = "kLoop";
  };
  struct SchedulePositions {
    int ag_start;
    int ag_done;
    int convert;
    int consumer;
  };
  auto schedule_case =
      [&](const CaseOptions& opts) -> absl::StatusOr<SchedulePositions> {
    HloModuleConfig config = GetModuleConfig(opts.fdo_profile);
    config.set_replica_count(8);
    config.mutable_debug_options()
        .set_xla_gpu_enable_analytical_sol_latency_estimator(opts.enable_sol);
    config.mutable_debug_options().set_xla_gpu_pgle_accuracy_checker(
        DebugOptions::PGLE_STRICTNESS_LEVEL_WARN);
    config.mutable_debug_options().clear_xla_gpu_enable_command_buffer();
    if (opts.collectives_in_cmd_buf) {
      config.mutable_debug_options().add_xla_gpu_enable_command_buffer(
          DebugOptions::COLLECTIVES);
    }
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     ParseAndReturnVerifiedModule(
                         make_hlo(opts.rows, opts.fusion_kind), config));
    ABSL_RETURN_IF_ERROR(ScheduleGpuModule(module.get(), /*pointer_size=*/8, h100,
                                      &mlir_context_, &alias_info)
                        .status());
    const std::vector<HloInstruction*>& seq =
        module->schedule().sequence(module->entry_computation()).instructions();
    return SchedulePositions{
        .ag_start = GetIndexByName(seq, "ag_start"),
        .ag_done = GetIndexByName(seq, "ag_done"),
        .convert = GetIndexByName(seq, "weight_convert"),
        .consumer = GetIndexByName(seq, "consumer"),
    };
  };

  ASSERT_OK_AND_ASSIGN(
      SchedulePositions no_cmd_buf,
      schedule_case({.rows = 1024, .collectives_in_cmd_buf = false}));
  EXPECT_LT(no_cmd_buf.ag_done, no_cmd_buf.convert);
  EXPECT_LT(no_cmd_buf.convert, no_cmd_buf.consumer);

  ASSERT_OK_AND_ASSIGN(SchedulePositions kinput_no_cmd_buf,
                       schedule_case({.rows = 1024,
                                      .collectives_in_cmd_buf = false,
                                      .fusion_kind = "kInput"}));
  EXPECT_LT(kinput_no_cmd_buf.ag_done, kinput_no_cmd_buf.convert);
  EXPECT_LT(kinput_no_cmd_buf.convert, kinput_no_cmd_buf.consumer);

  ASSERT_OK_AND_ASSIGN(
      SchedulePositions with_cmd_buf,
      schedule_case({.rows = 1024, .collectives_in_cmd_buf = true}));
  EXPECT_LT(with_cmd_buf.ag_start, with_cmd_buf.convert);
  EXPECT_LT(with_cmd_buf.convert, with_cmd_buf.ag_done);

  ASSERT_OK_AND_ASSIGN(
      SchedulePositions heavy_no_cmd_buf,
      schedule_case({.rows = 8192, .collectives_in_cmd_buf = false}));
  EXPECT_LT(heavy_no_cmd_buf.ag_start, heavy_no_cmd_buf.convert);
  EXPECT_LT(heavy_no_cmd_buf.convert, heavy_no_cmd_buf.ag_done);

  // PGLE wrapping SolLatencyEstimator is microsecond-calibrated, so an
  // unprofiled lightweight fusion still respects the command-buffer threshold.
  ASSERT_OK_AND_ASSIGN(SchedulePositions pgle_sol,
                       schedule_case({.rows = 1024,
                                      .collectives_in_cmd_buf = false,
                                      .fdo_profile = R"pb(costs {
                                                            name: "ag_start"
                                                            cost_us: 100.0
                                                          })pb",
                                      .enable_sol = true}));
  EXPECT_LT(pgle_sol.ag_done, pgle_sol.convert);
  EXPECT_LT(pgle_sol.convert, pgle_sol.consumer);

  // PGLE wrapping the approximate fallback (SoL disabled) is not microsecond-
  // calibrated, so an unprofiled kInput fusion (approximate cost 1.0) stays
  // free to overlap.
  ASSERT_OK_AND_ASSIGN(SchedulePositions pgle_approx,
                       schedule_case({.rows = 1024,
                                      .collectives_in_cmd_buf = false,
                                      .fdo_profile = R"pb(costs {
                                                            name: "ag_start"
                                                            cost_us: 100.0
                                                          })pb",
                                      .enable_sol = false,
                                      .fusion_kind = "kInput"}));
  EXPECT_LT(pgle_approx.ag_start, pgle_approx.convert);
  EXPECT_LT(pgle_approx.convert, pgle_approx.ag_done);
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       LightweightIndependentParamFusionStaysAdjacentInsideOpenWindow) {
  constexpr absl::string_view kHloModule = R"hlo(
HloModule test, replica_count=8
cast_body {
  w = f32[512,4096]{1,0} parameter(0)
  ROOT c = f16[512,4096]{1,0} convert(w)
}
heavy_body {
  x = f16[8192,4096]{1,0} parameter(0)
  w = f16[512,4096]{1,0} parameter(1)
  s = f16[1,4096]{1,0} slice(w), slice={[0:1], [0:4096]}
  r = f16[4096]{0} reshape(s)
  b = f16[8192,4096]{1,0} broadcast(r), dimensions={1}
  ROOT add = f16[8192,4096]{1,0} add(x, b)
}
other_body {
  x = f16[8192,4096]{1,0} parameter(0)
  ROOT neg = f16[8192,4096]{1,0} negate(x)
}
consumer_body {
  a = f16[8192,4096]{1,0} parameter(0)
  b = f16[8192,4096]{1,0} parameter(1)
  ROOT add = f16[8192,4096]{1,0} add(a, b)
}
ENTRY main {
  p0 = f16[8192,512]{1,0} parameter(0)
  p1 = f16[8192,4096]{1,0} parameter(1)
  w = f32[512,4096]{1,0} parameter(2)
  ag_start = (f16[8192,512]{1,0}, f16[8192,4096]{1,0}) all-gather-start(p0),
      dimensions={1}, replica_groups={{0,1,2,3,4,5,6,7}}
  ag_done = f16[8192,4096]{1,0} all-gather-done(ag_start)
  other = f16[8192,4096]{1,0} fusion(p1), kind=kLoop, calls=other_body
  light_cast = f16[512,4096]{1,0} fusion(w), kind=kLoop, calls=cast_body
  heavy_op = f16[8192,4096]{1,0} fusion(other, light_cast), kind=kLoop,
      calls=heavy_body
  ROOT consumer = f16[8192,4096]{1,0} fusion(ag_done, heavy_op), kind=kLoop,
      calls=consumer_body
})hlo";

  HloModuleConfig config = GetModuleConfig(/*fdo_profile=*/"");
  config.set_replica_count(8);
  config.mutable_debug_options()
      .set_xla_gpu_enable_analytical_sol_latency_estimator(true);
  config.mutable_debug_options().clear_xla_gpu_enable_command_buffer();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule, config));
  const stream_executor::DeviceDescription h100 =
      TestGpuDeviceInfo::H100SXMDeviceInfo();
  GpuAliasInfo alias_info(h100);
  ASSERT_OK(ScheduleGpuModule(module.get(), /*pointer_size=*/8, h100,
                              &mlir_context_, &alias_info));

  const std::vector<HloInstruction*>& seq =
      module->schedule().sequence(module->entry_computation()).instructions();
  const int light_cast = GetIndexByName(seq, "light_cast");
  const int heavy_op = GetIndexByName(seq, "heavy_op");
  EXPECT_LT(GetIndexByName(seq, "ag_start"), light_cast);
  EXPECT_EQ(light_cast + 1, heavy_op);
  EXPECT_LT(heavy_op, GetIndexByName(seq, "ag_done"));
}

TEST_F(GpuLatencyHidingSchedulerBaseTest,
       LightweightIndependentFusionRuleFiltersAndGuards) {
  constexpr absl::string_view kHloModule = R"hlo(
HloModule test, replica_count=2, input_output_alias={ {0}: (1, {}) }
add_f32 { lhs = f32[] parameter(0) rhs = f32[] parameter(1) ROOT s = f32[] add(lhs, rhs) }
c0 { w = f32[4,4] parameter(0) ROOT c = f16[4,4] convert(w) }
c1 { w = f32[4,4] parameter(0) ROOT c = f16[4,4] convert(w) }
c2 { w = f32[4,4] parameter(0) ROOT c = f16[4,4] convert(w) }
c3 { w = f32[4,4] parameter(0) ROOT c = f16[4,4] convert(w) }
c4 { w = f32[4,4] parameter(0) ROOT c = f16[4,4] convert(w) }
c5 { w = f32[4,4] parameter(0) ROOT c = f16[4,4] convert(w) }
c6 { w = f32[4,4] parameter(0) ROOT c = f16[4,4] convert(w) }
c7 { w = f32[4,4] parameter(0) ROOT c = f16[4,4] convert(w) }
mixed_body {
  lhs = f32[4,4] parameter(0)
  rhs = f32[4,4] parameter(1)
  ROOT add = f32[4,4] add(lhs, rhs)
}
fill_body { c = f32[] constant(0) ROOT b = f32[4,4] broadcast(c), dimensions={} }
neg_body { x = f32[4,4] parameter(0) ROOT n = f32[4,4] negate(x) }
scaled_dot_body {
  lhs = f8e5m2[64,32] parameter(0)
  rhs = f8e5m2[64,32] parameter(1)
  ls = f8e8m0fnu[64,1] parameter(2)
  rs = f8e8m0fnu[64,1] parameter(3)
  ROOT sd = bf16[64,64] scaled-dot(lhs, rhs, ls, rs),
      lhs_contracting_dims={1}, rhs_contracting_dims={1}
}
no_coll {
  p = f32[4,4] parameter(0)
  fill = f32[4,4] fusion(), kind=kLoop, calls=fill_body
  ROOT out = (f32[4,4], f32[4,4]) tuple(p, fill)
}
cond {
  p = (f32[4,4], f32[4,4], f8e5m2[64,32], f8e8m0fnu[64,1]) parameter(0)
  ROOT done = pred[] constant(false)
}
body {
  p = (f32[4,4], f32[4,4], f8e5m2[64,32], f8e8m0fnu[64,1]) parameter(0)
  inv = f32[4,4] get-tuple-element(p), index=0
  mut = f32[4,4] get-tuple-element(p), index=1
  fw = f8e5m2[64,32] get-tuple-element(p), index=2
  fs = f8e8m0fnu[64,1] get-tuple-element(p), index=3
  ar_s = f32[4,4] all-reduce-start(mut), to_apply=add_f32
  ar_d = f32[4,4] all-reduce-done(ar_s)
  inv_conv = f16[4,4] fusion(inv), kind=kLoop, calls=c4
  mut_conv = f16[4,4] fusion(mut), kind=kLoop, calls=c5
  scaled_gemm = bf16[64,64] fusion(fw, fw, fs, fs), kind=kLoop,
      calls=scaled_dot_body
  upd = f32[4,4] fusion(ar_d), kind=kLoop, calls=neg_body
  ROOT out = (f32[4,4], f32[4,4], f8e5m2[64,32], f8e8m0fnu[64,1])
      tuple(inv, upd, fw, fs)
}
ENTRY main {
  p0 = f32[4,4] parameter(0)
  p_alias = f32[4,4] parameter(1)
  p_donor = f32[4,4] parameter(2)
  fw = f8e5m2[64,32] parameter(3)
  fs = f8e8m0fnu[64,1] parameter(4)
  p_tup = ((f32[4,4], f32[4,4]), f32[4,4]) parameter(5)
  ar_s = f32[4,4] all-reduce-start(p0), to_apply=add_f32
  ar_d = f32[4,4] all-reduce-done(ar_s)
  valid_conv = f16[4,4] fusion(p0), kind=kLoop, calls=c0
  aliased_conv = f16[4,4] fusion(p_alias), kind=kLoop, calls=c1
  donated_conv = f16[4,4] fusion(p_donor), kind=kLoop, calls=c2
  earliest_conv = f16[4,4] fusion(p0), kind=kLoop, calls=c3,
      backend_config={"force_earliest_schedule":true}
  t_outer = (f32[4,4], f32[4,4]) get-tuple-element(p_tup), index=0
  t_donated = f32[4,4] get-tuple-element(t_outer), index=1
  t_donated_bc = f32[4,4] bitcast(t_donated)
  t_ro = f32[4,4] get-tuple-element(p_tup), index=1
  t_ro_rs = f32[16] reshape(t_ro)
  t_ro_bc = f32[4,4] bitcast(t_ro_rs)
  ro_tup_conv = f16[4,4] fusion(t_ro_bc), kind=kLoop, calls=c6
  donated_tup_conv = f16[4,4] fusion(t_donated_bc), kind=kLoop, calls=c7
  mixed_add = f32[4,4] fusion(p0, ar_d), kind=kLoop, calls=mixed_body
  nc = (f32[4,4], f32[4,4]) call(ar_d), to_apply=no_coll
  init = (f32[4,4], f32[4,4], f8e5m2[64,32], f8e8m0fnu[64,1])
      tuple(p0, p_donor, fw, fs)
  loop = (f32[4,4], f32[4,4], f8e5m2[64,32], f8e8m0fnu[64,1])
      while(init), condition=cond, body=body
  ROOT out = (f32[4,4], f16[4,4], f16[4,4], f16[4,4], f16[4,4],
              f16[4,4], f16[4,4], f32[4,4],
              (f32[4,4], f32[4,4]),
              (f32[4,4], f32[4,4], f8e5m2[64,32], f8e8m0fnu[64,1]))
      tuple(p_alias, valid_conv, aliased_conv, donated_conv, earliest_conv,
            ro_tup_conv, donated_tup_conv, mixed_add, nc, loop)
})hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHloModule));
  ASSERT_OK(module->buffer_donor_config().AddBufferDonor(/*param_number=*/2,
                                                         /*param_index=*/{}));
  ASSERT_OK(module->buffer_donor_config().AddBufferDonor(
      /*param_number=*/5, /*param_index=*/{0, 1}));
  EXPECT_EQ(
      CreateGpuLightweightIndependentFusionRule(*module, absl::ZeroDuration()),
      nullptr);
  EXPECT_EQ(CreateGpuLightweightIndependentFusionRule(*module,
                                                      absl::Microseconds(-1)),
            nullptr);

  DefaultSchedulerCore::TargetSchedulingRule rule =
      CreateGpuLightweightIndependentFusionRule(*module,
                                                absl::Microseconds(15));
  ASSERT_NE(rule, nullptr);

  HloSchedule schedule(module.get());
  for (HloComputation* comp : module->MakeNonfusionComputations()) {
    schedule.set_sequence(comp, comp->MakeInstructionPostOrder());
  }
  ASSERT_OK(module->set_schedule(std::move(schedule)));

  SchedulerConfig config;
  auto tracker = std::make_shared<GpuAsyncTracker>(config);
  auto estimator = std::make_shared<GpuLatencyEstimator>(/*pointer_size=*/8);
  GpuAliasInfo alias_info(TestGpuDeviceInfo::CudaOrRocmDeviceInfo());
  auto ctx = std::make_shared<const SchedulingContext>(module.get(), estimator,
                                                       tracker, &alias_info);

  auto check_comp = [&](HloComputation* comp, absl::string_view preferred,
                        absl::Span<const absl::string_view> excluded,
                        SchedulerConfig cfg, bool expect_match) {
    std::vector<HloInstruction*> order = comp->MakeInstructionPostOrder();
    auto graph = std::make_unique<HloScheduleGraph>(&order, ctx);
    HloGraphNode& pref_node =
        graph->GetNode(comp->GetInstructionWithName(preferred));
    pref_node.SetCost(5.0);
    DefaultSchedulerCore::SchedulingState state(
        &module->schedule().sequence(comp), ctx, /*pressure_metadata=*/nullptr,
        cfg, std::move(graph));
    DefaultSchedulerCore::ScheduleCandidate pref{&pref_node, &state};
    for (absl::string_view name : excluded) {
      HloGraphNode& excl_node =
          state.sched_graph->GetNode(comp->GetInstructionWithName(name));
      excl_node.SetCost(5.0);
      DefaultSchedulerCore::ScheduleCandidate excl{&excl_node, &state};
      auto res = rule(pref, excl);
      if (expect_match) {
        if (res.has_value()) {
          EXPECT_EQ(res->result.node, &pref_node) << name;
        } else {
          ADD_FAILURE() << "Expected match for " << name;
        }
      } else {
        EXPECT_FALSE(res.has_value()) << name;
      }
    }
  };

  check_comp(module->entry_computation(), "valid_conv",
             {"aliased_conv", "donated_conv", "earliest_conv", "mixed_add"},
             config, /*expect_match=*/true);
  check_comp(module->entry_computation(), "ro_tup_conv", {"donated_tup_conv"},
             config, /*expect_match=*/true);
  HloComputation* body = module->GetComputationWithName("body");
  check_comp(body, "inv_conv", {"mut_conv", "scaled_gemm"}, config,
             /*expect_match=*/true);

  SchedulerConfig top_down;
  top_down.top_down_scheduling = true;
  check_comp(body, "inv_conv", {"mut_conv"}, top_down,
             /*expect_match=*/false);

  SchedulerConfig force_delay;
  force_delay.force_delay_over_memory_pressure = true;
  check_comp(body, "inv_conv", {"mut_conv"}, force_delay,
             /*expect_match=*/false);

  // Computations without asynchronous collectives are skipped even when another
  // computation in the same module has one.
  check_comp(module->GetComputationWithName("no_coll"), "fill", {"p"}, config,
             /*expect_match=*/false);

  // Modules with only synchronous collectives and async copies return nullptr.
  constexpr absl::string_view kNoAsyncCollectiveHlo = R"hlo(
HloModule no_async_coll, replica_count=2
add_f32 { lhs = f32[] parameter(0) rhs = f32[] parameter(1) ROOT s = f32[] add(lhs, rhs) }
c0 { w = f32[4,4] parameter(0) ROOT c = f16[4,4] convert(w) }
ENTRY main {
  p0 = f32[4,4] parameter(0)
  conv = f16[4,4] fusion(p0), kind=kLoop, calls=c0
  sync_s = f32[4,4] all-reduce-start(p0), to_apply=add_f32,
      backend_config={"collective_backend_config":{"is_sync":true}}
  sync_d = f32[4,4] all-reduce-done(sync_s)
  cs = (f32[4,4], f32[4,4], u32[]) copy-start(sync_d)
  cd = f32[4,4] copy-done(cs)
  ROOT out = (f16[4,4], f32[4,4]) tuple(conv, cd)
})hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> no_async_module,
                       ParseAndReturnVerifiedModule(kNoAsyncCollectiveHlo));
  EXPECT_EQ(CreateGpuLightweightIndependentFusionRule(*no_async_module,
                                                      absl::Microseconds(15)),
            nullptr);
}

}  // namespace
}  // namespace xla::gpu
