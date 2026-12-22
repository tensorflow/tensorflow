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

#include "xla/backends/gpu/hlo/transforms/hlo_scheduling/gpu_hlo_schedule.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/base/log_severity.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "mlir/IR/MLIRContext.h"
#include "google/protobuf/text_format.h"
#include "xla/backends/gpu/gpu_compiler.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/sol_latency_estimator.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/ir/replica_group.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/hlo_scheduling/approximate_latency_estimator.h"
#include "xla/hlo/transforms/hlo_scheduling/profile_guided_latency_estimator.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/backend.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_profiling_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/tests/restricted/hlo_test_base_legacy.h"
#include "xla/tests/test_utils.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/profiler/protobuf/profiled_instructions.pb.h"

namespace xla {
namespace gpu {

using ::testing::_;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::EndsWith;
using ::testing::Not;

class GpuHloScheduleTest : public HloTestBaseLegacy {
 protected:
  using HloVec = std::vector<HloInstruction*>;

  // Pre-canned shapes.
  Shape f32_2x2_ = ShapeUtil::MakeShape(F32, {2, 2});

  // Schedules `module` for `device_info`, by default the test's own GPU.
  absl::StatusOr<ScheduleMetadata> ScheduleGpuModule(
      HloModule* module,
      std::optional<se::DeviceDescription> device_info = std::nullopt) {
    const se::DeviceDescription& gpu_device_info =
        device_info.has_value()
            ? *device_info
            : backend().default_stream_executor()->GetDeviceDescription();
    auto* gpu_compiler = dynamic_cast<GpuCompiler*>(backend().compiler());
    std::unique_ptr<GpuAliasInfo> alias_info =
        gpu_compiler->GetAliasInfo(gpu_device_info);
    int64_t pointer_size = gpu_compiler->GetPointerSize();
    mlir::MLIRContext mlir_context;
    return xla::gpu::ScheduleGpuModule(module, pointer_size, gpu_device_info,
                                       &mlir_context, alias_info.get());
  }

  SequentialHloOrdering BuildHloOrdering(HloModule* module) {
    CHECK_OK(ScheduleGpuModule(module).status());
    return SequentialHloOrdering{module->schedule()};
  }

  struct TestConfig {
    bool enable_latency_hiding_scheduler = false;
    bool enable_pipelined_p2p = false;
    bool enable_sol_latency_estimator = false;
    bool collect_cost_model_stats = false;
    std::string fdo_profile = "";
  };

  HloModuleConfig GetModuleConfig(const TestConfig test_config) {
    HloModuleConfig config;
    DebugOptions debug_options = GetDebugOptionsForTest();
    debug_options.set_xla_gpu_enable_latency_hiding_scheduler(
        test_config.enable_latency_hiding_scheduler);
    debug_options.set_xla_gpu_enable_pipelined_p2p(
        test_config.enable_pipelined_p2p);
    debug_options.set_xla_gpu_enable_analytical_sol_latency_estimator(
        test_config.enable_sol_latency_estimator);
    debug_options.set_xla_gpu_collect_cost_model_stats(
        test_config.collect_cost_model_stats);
    config.set_debug_options(debug_options);
    config.set_fdo_profile(test_config.fdo_profile);
    return config;
  }

  std::unique_ptr<HloModule> CreateNewVerifiedModule(
      bool enable_latency_hiding_scheduler = false,
      bool enable_sol_latency_estimator = false) {
    TestConfig test_config;
    test_config.enable_latency_hiding_scheduler =
        enable_latency_hiding_scheduler;
    test_config.enable_sol_latency_estimator = enable_sol_latency_estimator;
    return std::make_unique<HloModule>("test_module",
                                       GetModuleConfig(test_config));
  }

  static std::optional<std::string> ValidFingerprint(HloModule* module) {
    // Verify that the fingerprint of HLO prior to LHS is present.
    std::optional<std::string> fingerprint = GetHloModuleFingerprint(
        *module, HloModuleFingerprintStage::kBeforeScheduling);
    // The fingerprint is 128 bits stored as a hex string (128/4 hex digits).
    if (fingerprint.has_value() && fingerprint->size() == 128 / 4) {
      return fingerprint;
    }
    return std::nullopt;
  }

  static bool HasValidFingerprint(HloModule* module) {
    return ValidFingerprint(module).has_value();
  }
};

class GpuHloScheduleParameterizedTest
    : public GpuHloScheduleTest,
      public ::testing::WithParamInterface<std::tuple<bool, bool>> {};

// A large buffer (`big`) whose last user (`wg`) is independent of the
// collective-permute chain, so the latency-hiding scheduler is free to defer
// the `wg` chain past the collective windows unless memory fencing pins it.
constexpr absl::string_view kFencingHloText = R"(
HloModule m

ENTRY entry {
  p0 = f32[1024,1024]{1,0} parameter(0)
  p1 = f32[16]{0} parameter(1)
  big = f32[1024,1024]{1,0} add(p0, p0)
  wg = f32[1024,1024]{1,0} multiply(big, big)
  wg_slice = f32[16,1]{1,0} slice(wg), slice={[0:16], [0:1]}
  wg_small = f32[16]{0} reshape(wg_slice)
  cp1s = (f32[16]{0}, f32[16]{0}) collective-permute-start(p1), source_target_pairs={{0,1},{1,0}}
  cp1d = f32[16]{0} collective-permute-done(cp1s)
  cp2s = (f32[16]{0}, f32[16]{0}) collective-permute-start(cp1d), source_target_pairs={{0,1},{1,0}}
  cp2d = f32[16]{0} collective-permute-done(cp2s)
  ROOT r = f32[16]{0} add(cp2d, wg_small)
})";

class GpuHloScheduleFencingTest : public GpuHloScheduleTest {
 protected:
  HloModuleConfig GetFencingModuleConfig(int64_t fencing_threshold_bytes) {
    TestConfig test_config;
    test_config.enable_latency_hiding_scheduler = true;
    HloModuleConfig config = GetModuleConfig(test_config);
    DebugOptions options = config.debug_options();
    options.set_xla_gpu_experimental_scheduler_memory_fencing_threshold_bytes(
        fencing_threshold_bytes);
    config.set_debug_options(options);
    config.set_replica_count(2);
    return config;
  }
};

TEST(GpuHloScheduleFencingThresholdTest, ResolvesConfiguredThreshold) {
  constexpr uint64_t kMemoryLimit = 10'000;

  EXPECT_EQ(GetSchedulerMemoryFencingThresholdBytes(
                /*configured_threshold_bytes=*/-1, kMemoryLimit),
            std::nullopt);
  EXPECT_EQ(GetSchedulerMemoryFencingThresholdBytes(
                /*configured_threshold_bytes=*/0, kMemoryLimit),
            100);
  EXPECT_EQ(GetSchedulerMemoryFencingThresholdBytes(
                /*configured_threshold_bytes=*/123, kMemoryLimit),
            123);
  EXPECT_EQ(GetSchedulerMemoryFencingThresholdBytes(
                /*configured_threshold_bytes=*/20'000, kMemoryLimit),
            kMemoryLimit);
}

TEST_F(GpuHloScheduleFencingTest, MemoryFencingAddsScheduleRespectedFences) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(
          kFencingHloText, GetFencingModuleConfig(
                               /*fencing_threshold_bytes=*/1024 * 1024)));
  ASSERT_OK(ScheduleGpuModule(module.get()).status());

  HloComputation* entry = module->entry_computation();
  const std::vector<HloInstruction*>& sequence =
      module->schedule().sequence(entry).instructions();
  auto position = [&](const HloInstruction* instruction) {
    return std::distance(
        sequence.begin(),
        std::find(sequence.begin(), sequence.end(), instruction));
  };

  const HloInstruction* wg = entry->GetInstructionWithName("wg");
  const HloInstruction* cp2s = entry->GetInstructionWithName("cp2s");
  ASSERT_NE(wg, nullptr);
  ASSERT_NE(cp2s, nullptr);
  EXPECT_THAT(wg->control_successors(), Contains(cp2s));
  EXPECT_LT(position(wg), position(cp2s));
}

TEST_F(GpuHloScheduleFencingTest, MemoryFencingDisabledOmitsFence) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kFencingHloText,
                                   GetFencingModuleConfig(
                                       /*fencing_threshold_bytes=*/-1)));
  ASSERT_OK(ScheduleGpuModule(module.get()).status());

  HloComputation* entry = module->entry_computation();
  const HloInstruction* wg = entry->GetInstructionWithName("wg");
  const HloInstruction* cp2s = entry->GetInstructionWithName("cp2s");
  ASSERT_NE(wg, nullptr);
  ASSERT_NE(cp2s, nullptr);
  EXPECT_THAT(wg->control_successors(), Not(Contains(cp2s)));
}

// Test of a single stream, where data dependencies fully determine the
// execution order.
TEST_P(GpuHloScheduleParameterizedTest, SequentialMatMul) {
  HloComputation::Builder builder("entry_computation");
  HloInstruction* x = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/0, f32_2x2_, /*name=*/"x"));
  HloInstruction* y = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/1, f32_2x2_, /*name=*/"y"));
  HloInstruction* z = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/2, f32_2x2_, /*name=*/"z"));
  HloInstruction* dot1 =
      builder.AddInstruction(CreateCanonicalDot(f32_2x2_, x, y));
  HloInstruction* dot2 =
      builder.AddInstruction(CreateCanonicalDot(f32_2x2_, dot1, z));

  bool enable_latency_hiding_scheduler, enable_sol_latency_estimator;
  std::tie(enable_latency_hiding_scheduler, enable_sol_latency_estimator) =
      GetParam();
  auto module = CreateNewVerifiedModule(enable_latency_hiding_scheduler,
                                        enable_sol_latency_estimator);
  module->AddEntryComputation(builder.Build(dot2));

  SequentialHloOrdering order = BuildHloOrdering(module.get());
  EXPECT_TRUE(order.ExecutesBefore(y, x));
  EXPECT_TRUE(order.ExecutesBefore(y, dot1));
  EXPECT_TRUE(order.ExecutesBefore(z, dot1));
  EXPECT_TRUE(order.ExecutesBefore(z, dot2));
  EXPECT_TRUE(order.ExecutesBefore(dot1, dot2));
  EXPECT_TRUE(HasValidFingerprint(module.get()));
}

// Test of a single stream, where data dependencies do not fully determine the
// execution order, but the stream assignment does.
TEST_P(GpuHloScheduleParameterizedTest, SequentialAdd) {
  HloComputation::Builder builder("entry_computation");
  HloInstruction* x = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/0, f32_2x2_, /*name=*/"x"));
  HloInstruction* y = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/1, f32_2x2_, /*name=*/"y"));
  HloInstruction* z = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/2, f32_2x2_, /*name=*/"z"));
  HloInstruction* add1 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, x, y));
  HloInstruction* add2 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, y, z));
  HloInstruction* add3 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, add1, add2));

  bool enable_latency_hiding_scheduler, enable_sol_latency_estimator;
  std::tie(enable_latency_hiding_scheduler, enable_sol_latency_estimator) =
      GetParam();
  auto module = CreateNewVerifiedModule(enable_latency_hiding_scheduler,
                                        enable_sol_latency_estimator);
  module->AddEntryComputation(builder.Build(add3));

  SequentialHloOrdering order = BuildHloOrdering(module.get());
  EXPECT_TRUE(order.ExecutesBefore(y, x));
  EXPECT_TRUE(order.ExecutesBefore(y, add1));
  EXPECT_TRUE(order.ExecutesBefore(z, add1));
  EXPECT_TRUE(order.ExecutesBefore(z, add2));
  EXPECT_TRUE(order.ExecutesBefore(add1, add2));
  EXPECT_TRUE(order.ExecutesBefore(add2, add3));
  EXPECT_TRUE(HasValidFingerprint(module.get()));
}

TEST_P(GpuHloScheduleParameterizedTest, AsyncCustomCall) {
  HloComputation::Builder builder("entry_computation");
  HloInstruction* x = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/0, f32_2x2_, /*name=*/"x"));
  HloInstruction* y = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/1, f32_2x2_, /*name=*/"y"));
  HloInstruction* z = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/2, f32_2x2_, /*name=*/"z"));
  HloInstruction* add0 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, x, y));
  HloInstruction* add1 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, add0, y));
  HloInstruction* add2 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, add1, z));
  // Create nonblocking_call(add0).
  HloInstruction* nonblocking_call =
      builder.AddInstruction(HloInstruction::CreateCustomCall(
          f32_2x2_, {add0},
          /*custom_call_target=*/"nonblocking-call-start",
          /*opaque=*/""));
  static_cast<HloCustomCallInstruction*>(nonblocking_call)
      ->set_custom_call_schedule(SCHEDULE_EARLIEST);
  // In addition, add control_dependency: add1->nonblocking_call.
  CHECK_OK(add1->AddControlDependencyTo(nonblocking_call));
  // Blocking call, which only add4 depends on.
  HloInstruction* blocking_call =
      builder.AddInstruction(HloInstruction::CreateCustomCall(
          f32_2x2_, {nonblocking_call},
          /*custom_call_target=*/"blocking-call-done",
          /*opaque=*/""));
  static_cast<HloCustomCallInstruction*>(blocking_call)
      ->set_custom_call_schedule(SCHEDULE_LATEST);
  HloInstruction* add3 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, add1, add2));
  HloInstruction* add4 = builder.AddInstruction(HloInstruction::CreateBinary(
      f32_2x2_, HloOpcode::kAdd, add3, blocking_call));

  bool enable_latency_hiding_scheduler, enable_sol_latency_estimator;
  std::tie(enable_latency_hiding_scheduler, enable_sol_latency_estimator) =
      GetParam();
  auto module = CreateNewVerifiedModule(enable_latency_hiding_scheduler,
                                        enable_sol_latency_estimator);
  module->AddEntryComputation(builder.Build(add4));

  SequentialHloOrdering order = BuildHloOrdering(module.get());
  VLOG(2) << order.ToString();

  // Order constrained by data dependency.
  EXPECT_TRUE(order.ExecutesBefore(add0, nonblocking_call));
  // Order constrained by control dependency.
  EXPECT_TRUE(order.ExecutesBefore(add1, nonblocking_call));
  // Test that nonblocking_call is scheduled before add2, so that we know
  // EARLIEST is in effect.
  EXPECT_TRUE(order.ExecutesBefore(nonblocking_call, add2));
  EXPECT_TRUE(order.ExecutesBefore(nonblocking_call, add3));
  EXPECT_TRUE(order.ExecutesBefore(nonblocking_call, add4));

  // Test that blocking_call is scheduled after add3, so that we know
  // LATEST is in effect.
  EXPECT_TRUE(order.ExecutesBefore(add3, blocking_call));
  EXPECT_TRUE(order.ExecutesBefore(blocking_call, add4));
  EXPECT_TRUE(HasValidFingerprint(module.get()));
}

TEST_P(GpuHloScheduleParameterizedTest, AsyncCollectivePermute) {
  bool enable_latency_hiding_scheduler, enable_sol_latency_estimator;
  std::tie(enable_latency_hiding_scheduler, enable_sol_latency_estimator) =
      GetParam();
  std::unique_ptr<HloModule> module = CreateNewVerifiedModule(
      enable_latency_hiding_scheduler, enable_sol_latency_estimator);

  HloComputation::Builder builder("entry_computation");
  HloInstruction* x = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/0, f32_2x2_, /*name=*/"x"));
  HloInstruction* y = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/1, f32_2x2_, /*name=*/"y"));
  HloInstruction* z = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/2, f32_2x2_, /*name=*/"z"));
  HloInstruction* add0 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, x, y));
  HloInstruction* add1 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, add0, y));
  HloInstruction* add2 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, add1, z));

  Shape u32_scalar = ShapeUtil::MakeShape(U32, {});

  Shape collective_permute_start_shape =
      ShapeUtil::MakeTupleShape({f32_2x2_, f32_2x2_});
  HloInstruction* collective_permute_start =
      builder.AddInstruction(HloInstruction::CreateCollectivePermuteStart(
          collective_permute_start_shape, add0,
          /*source_target_pairs=*/{{0, 1}}, /*channel_id=*/std::nullopt));
  // In addition, add control_dependency: add1->nonblocking_call.
  CHECK_OK(add1->AddControlDependencyTo(collective_permute_start));
  // Blocking call, which only add4 depends on.
  HloInstruction* collective_permute_done = builder.AddInstruction(
      HloInstruction::CreateUnary(f32_2x2_, HloOpcode::kCollectivePermuteDone,
                                  collective_permute_start));
  HloInstruction* add3 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, add1, add2));
  HloInstruction* add4 = builder.AddInstruction(HloInstruction::CreateBinary(
      f32_2x2_, HloOpcode::kAdd, add3, collective_permute_done));

  module->AddEntryComputation(builder.Build(add4));

  SequentialHloOrdering order = BuildHloOrdering(module.get());
  VLOG(2) << order.ToString();

  // Order constrained by data dependency.
  EXPECT_TRUE(order.ExecutesBefore(add0, collective_permute_start));
  // Order constrained by control dependency.
  EXPECT_TRUE(order.ExecutesBefore(add1, collective_permute_start));
  // Test that all_reduce_start is scheduled before add2.
  EXPECT_TRUE(order.ExecutesBefore(collective_permute_start, add2));
  EXPECT_TRUE(order.ExecutesBefore(collective_permute_start, add3));
  EXPECT_TRUE(order.ExecutesBefore(collective_permute_start, add4));

  // Test that all_reduce_done is scheduled after add3.
  EXPECT_TRUE(order.ExecutesBefore(add3, collective_permute_done));
  EXPECT_TRUE(order.ExecutesBefore(collective_permute_done, add4));
  EXPECT_TRUE(HasValidFingerprint(module.get()));
}

TEST_P(GpuHloScheduleParameterizedTest, LHSCostModel) {
  const char* hlo_text = R"(
  HloModule AsyncAR
  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[32] parameter(0)
    p1 = f32[32, 32] parameter(1)
    p2 = f32[32, 32] parameter(2)
    p3 = f32[32] parameter(3)

    dot0 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    dot1 = f32[32,32]{1,0} custom-call(dot0, p2), custom_call_target="__cublas$gemm"
    dot2 = f32[32,32]{1,0} custom-call(dot1, p2), custom_call_target="__cublas$gemm"
    dot3 = f32[32,32]{1,0} custom-call(dot2, p2), custom_call_target="__cublas$gemm"
    dot4 = f32[32,32]{1,0} custom-call(dot3, p2), custom_call_target="__cublas$gemm"
    dot5 = f32[32,32]{1,0} custom-call(dot4, p2), custom_call_target="__cublas$gemm"
    dot6 = f32[32,32]{1,0} custom-call(dot5, p2), custom_call_target="__cublas$gemm"

    ar-start = f32[32] all-reduce-start(p0), to_apply=apply_op
    ar-done = f32[32] all-reduce-done(ar-start)

    ar-start1 = f32[32] all-reduce-start(p3), to_apply=apply_op
    ar-done1 = f32[32] all-reduce-done(ar-start1)

    add0 = f32[32,32] add(dot0, dot1)
    add1 = f32[32,32] add(add0, dot2)
    add2 = f32[32,32] add(add1, dot3)
    add3 = f32[32,32] add(add2, dot4)
    add4 = f32[32,32] add(add3, dot5)
    add5 = f32[32,32] add(add4, dot6)

    ROOT t = (f32[32], f32[32], f32[32,32]) tuple(ar-done, ar-done1, add5)
  })";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.enable_sol_latency_estimator = std::get<1>(GetParam());
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(hlo_text, GetModuleConfig(test_config)));
  SequentialHloOrdering order = BuildHloOrdering(module.get());

  // With a better cost model, the latency hiding scheduler should distribute
  // the dots between both ar-start/done pairs. With a Nop cost model, they will
  // be clustered between only one of the pairs.
  HloComputation* entry = module->entry_computation();
  std::vector<int64_t> count_between_pairs;
  bool in_between = false;
  for (const HloInstruction* inst :
       order.SequentialOrder(*entry)->instructions()) {
    if (inst->opcode() == HloOpcode::kAllReduceStart) {
      ASSERT_FALSE(in_between);
      in_between = true;
      count_between_pairs.push_back(0);
    } else if (inst->opcode() == HloOpcode::kAllReduceDone) {
      ASSERT_TRUE(in_between);
      in_between = false;
    } else if (in_between && inst->opcode() == HloOpcode::kCustomCall) {
      count_between_pairs.back()++;
    }
  }

  EXPECT_EQ(count_between_pairs.size(), 2);
  EXPECT_TRUE(count_between_pairs[0] > 0 || count_between_pairs[1] > 0);
  EXPECT_TRUE(HasValidFingerprint(module.get()));
}

TEST_P(GpuHloScheduleParameterizedTest,
       LHSCostModelWithCustomCallLatencyAnnotationDiffScheduling) {
  const char* hlo_text = R"(
  HloModule AsyncAR
  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[16] parameter(0)
    p1 = f32[16, 16] parameter(1)
    p2 = f32[16, 16] parameter(2)
    p3 = f32[16] parameter(3)

    dot0 = f32[16,16]{1,0} custom-call(p1, p2), custom_call_target="__cublas$$gemm", frontend_attributes={latency_metadata="$0"}
    dot1 = f32[16,16]{1,0} custom-call(dot0, p2), custom_call_target="__cublas$$gemm", frontend_attributes={latency_metadata="$0"}
    dot2 = f32[16,16]{1,0} custom-call(dot1, p2), custom_call_target="__cublas$$gemm", frontend_attributes={latency_metadata="$0"}
    dot3 = f32[16,16]{1,0} custom-call(dot2, p2), custom_call_target="__cublas$$gemm", frontend_attributes={latency_metadata="$0"}
    dot4 = f32[16,16]{1,0} custom-call(dot3, p2), custom_call_target="__cublas$$gemm", frontend_attributes={latency_metadata="$0"}
    dot5 = f32[16,16]{1,0} custom-call(dot4, p2), custom_call_target="__cublas$$gemm", frontend_attributes={latency_metadata="$0"}
    dot6 = f32[16,16]{1,0} custom-call(dot5, p2), custom_call_target="__cublas$$gemm", frontend_attributes={latency_metadata="$0"}

    ar-start = f32[16] all-reduce-start(p0), to_apply=apply_op
    ar-done = f32[16] all-reduce-done(ar-start)

    ar-start1 = f32[16] all-reduce-start(p3), to_apply=apply_op
    ar-done1 = f32[16] all-reduce-done(ar-start1)

    add0 = f32[16,16] add(dot0, dot1)
    add1 = f32[16,16] add(add0, dot2)
    add2 = f32[16,16] add(add1, dot3)
    add3 = f32[16,16] add(add2, dot4)
    add4 = f32[16,16] add(add3, dot5)
    add5 = f32[16,16] add(add4, dot6)

    ROOT t = (f32[16], f32[16], f32[16,16]) tuple(ar-done, ar-done1, add5)
  })";

  auto get_count_between_pairs =
      [&](const std::string& hlo_latency) -> std::vector<int64_t> {
    TestConfig test_config;
    test_config.enable_latency_hiding_scheduler = true;
    test_config.enable_sol_latency_estimator = std::get<1>(GetParam());
    auto module_or = ParseAndReturnVerifiedModule(
        absl::Substitute(hlo_text, hlo_latency), GetModuleConfig(test_config));
    CHECK_OK(module_or.status());
    auto module = std::move(module_or.value());
    SequentialHloOrdering order = BuildHloOrdering(module.get());

    HloComputation* entry = module->entry_computation();
    std::vector<int64_t> count_between_pairs;
    bool in_between = false;
    for (const HloInstruction* inst :
         order.SequentialOrder(*entry)->instructions()) {
      if (inst->opcode() == HloOpcode::kAllReduceStart) {
        CHECK(!in_between);
        in_between = true;
        count_between_pairs.push_back(0);
      } else if (inst->opcode() == HloOpcode::kAllReduceDone) {
        CHECK(in_between);
        in_between = false;
      } else if (in_between && inst->opcode() == HloOpcode::kCustomCall) {
        count_between_pairs.back()++;
      }
    }
    return count_between_pairs;
  };

  std::vector<int64_t> count_between_pairs_high_latency =
      get_count_between_pairs("100000000000");
  std::vector<int64_t> count_between_pairs_low_latency =
      get_count_between_pairs("1");

  EXPECT_EQ(count_between_pairs_high_latency.size(), 2);
  EXPECT_EQ(count_between_pairs_low_latency.size(), 2);
  EXPECT_NE(count_between_pairs_high_latency, count_between_pairs_low_latency);
}

TEST_P(GpuHloScheduleParameterizedTest,
       ScheduleGpuModuleReturnsPeakMemoryBytes) {
  absl::string_view kHloText = R"(
  HloModule m

  ENTRY ar {
    p0 = f32[32,32] parameter(0)
    p1 = f32[32,32] parameter(1)

    ROOT _ = f32[32,32]{1,0} custom-call(p0, p1),
      custom_call_target="__cublas$gemm"
  })";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.enable_sol_latency_estimator = std::get<1>(GetParam());
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(kHloText, GetModuleConfig(test_config)));
  ASSERT_OK_AND_ASSIGN(auto metadata, ScheduleGpuModule(module.get()));
  EXPECT_GT(metadata.peak_memory_usage, 0);
}

TEST_P(GpuHloScheduleParameterizedTest, LHSCostModelCostlyAR) {
  const char* hlo_text = R"(
  HloModule AsyncAR
  apply_op {
    x = bf16[] parameter(0)
    y = bf16[] parameter(1)
    ROOT apply_op = bf16[] add(x, y)
  }

  ENTRY ar {
    p0 = bf16[32505856] parameter(0)
    p1 = f32[32, 32] parameter(1)
    p2 = f32[32, 32] parameter(2)

    dot0 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    dot1 = f32[32,32]{1,0} custom-call(dot0, p2), custom_call_target="__cublas$gemm"
    dot2 = f32[32,32]{1,0} custom-call(dot1, p2), custom_call_target="__cublas$gemm"
    dot3 = f32[32,32]{1,0} custom-call(dot2, p2), custom_call_target="__cublas$gemm"
    dot4 = f32[32,32]{1,0} custom-call(dot3, p2), custom_call_target="__cublas$gemm"
    dot5 = f32[32,32]{1,0} custom-call(dot4, p2), custom_call_target="__cublas$gemm"
    dot6 = f32[32,32]{1,0} custom-call(dot5, p2), custom_call_target="__cublas$gemm"

    ar-start = bf16[32505856] all-reduce-start(p0), to_apply=apply_op
    ar-done = bf16[32505856] all-reduce-done(ar-start)

    ROOT t = (bf16[32505856], f32[32,32]) tuple(ar-done, dot6)
  })";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.enable_sol_latency_estimator = std::get<1>(GetParam());
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(hlo_text, GetModuleConfig(test_config)));
  SequentialHloOrdering order = BuildHloOrdering(module.get());

  HloComputation* entry = module->entry_computation();
  std::vector<int64_t> count_between_pairs;
  bool in_between = false;
  for (const HloInstruction* inst :
       order.SequentialOrder(*entry)->instructions()) {
    if (inst->opcode() == HloOpcode::kAllReduceStart) {
      ASSERT_FALSE(in_between);
      in_between = true;
      count_between_pairs.push_back(0);
    } else if (inst->opcode() == HloOpcode::kAllReduceDone) {
      ASSERT_TRUE(in_between);
      in_between = false;
    } else if (in_between && inst->opcode() == HloOpcode::kCustomCall) {
      count_between_pairs.back()++;
    }
  }

  EXPECT_EQ(count_between_pairs.size(), 1);
  // We pack in 7 medium cost operations into the costly AR.
  // By default we pack in at most 5.
  EXPECT_EQ(count_between_pairs[0], 7);
  EXPECT_TRUE(HasValidFingerprint(module.get()));
}

TEST_P(GpuHloScheduleParameterizedTest, ProfileGuidedCostModel) {
  const char* hlo_text = R"(
  HloModule AsyncAR
  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[32] parameter(0)
    p1 = f32[32, 32] parameter(1)
    p2 = f32[32, 32] parameter(2)
    p3 = f32[32] parameter(3)

    // Independent compute
    dot0 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    dot1 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    add0 = f32[32,32] add(dot0, dot1)

    // 2 Independent collectives.
    ar-start = f32[32] all-reduce-start(p0), to_apply=apply_op
    ar-done = f32[32] all-reduce-done(ar-start)

    ar-start1 = f32[32] all-reduce-start(p3), to_apply=apply_op
    ar-done1 = f32[32] all-reduce-done(ar-start1)

    ROOT t = (f32[32], f32[32], f32[32,32]) tuple(ar-done, ar-done1, add0)
  })";

  struct SubTest {
    std::string profile;
    std::string target_start, target_done;
  };
  std::vector<SubTest> subtests;

  // Subtest 1: execute with text profile. ar-start/done having long latency,
  // whereas ar-start1/ar-done1 having short latency. So we expect all compute
  // to be scheduled between ar-start/ar-done
  const std::string ar_long_latency_proto_text = R"pb(
    costs { name: "dot0" cost_us: 100.0 }
    costs { name: "dot1" cost_us: 100.0 }
    costs { name: "add0" cost_us: 10.0 }
    costs { name: "ar-start" cost_us: 1000.0 }
    costs { name: "ar-start1" cost_us: 10.0 }
  )pb";
  subtests.push_back({ar_long_latency_proto_text, "ar-start", "ar-done"});

  // Subtest 1: execute with binary profile. ar-start1/done having long latency,
  // whereas ar-start/ar-done having short latency. So we expect all compute
  // to be scheduled between ar-start1/ar-done1
  const std::string ar1_long_latency_proto_text = R"pb(
    costs { name: "dot0" cost_us: 100.0 }
    costs { name: "dot1" cost_us: 100.0 }
    costs { name: "add0" cost_us: 10.0 }
    costs { name: "ar-start" cost_us: 10.0 }
    costs { name: "ar-start1" cost_us: 1000.0 }
  )pb";
  tensorflow::profiler::ProfiledInstructionsProto profile;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      ar1_long_latency_proto_text, &profile));
  subtests.push_back({profile.SerializeAsString(), "ar-start1", "ar-done1"});

  for (const SubTest& subtest : subtests) {
    TestConfig test_config;
    test_config.enable_latency_hiding_scheduler = true;
    test_config.fdo_profile = subtest.profile;
    ASSERT_OK_AND_ASSIGN(
        auto module,
        ParseAndReturnVerifiedModule(hlo_text, GetModuleConfig(test_config)));
    SequentialHloOrdering order = BuildHloOrdering(module.get());

    HloComputation* entry = module->entry_computation();

    // We expect all the math instructions between ar-start/ar-done
    bool between_target_collective_pair = false;
    for (const HloInstruction* inst :
         order.SequentialOrder(*entry)->instructions()) {
      if (inst->name() == subtest.target_start) {
        between_target_collective_pair = true;
      } else if (inst->name() == subtest.target_done) {
        between_target_collective_pair = false;
      } else if (inst->opcode() == HloOpcode::kDot ||
                 inst->opcode() == HloOpcode::kAdd) {
        EXPECT_TRUE(between_target_collective_pair);
      }
    }
  }
}

TEST_F(GpuHloScheduleTest, ProfileGuidedCostModelUsesCostsOfThisModuleOnly) {
  constexpr absl::string_view kHloText = R"(
  HloModule AsyncAR
  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[32] parameter(0)
    p1 = f32[32, 32] parameter(1)
    p2 = f32[32, 32] parameter(2)
    p3 = f32[32] parameter(3)

    dot0 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    dot1 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    add0 = f32[32,32] add(dot0, dot1)

    ar-start = f32[32] all-reduce-start(p0), to_apply=apply_op
    ar-done = f32[32] all-reduce-done(ar-start)

    ar-start1 = f32[32] all-reduce-start(p3), to_apply=apply_op
    ar-done1 = f32[32] all-reduce-done(ar-start1)

    ROOT t = (f32[32], f32[32], f32[32,32]) tuple(ar-done, ar-done1, add0)
  })";
  ASSERT_OK_AND_ASSIGN(auto unscheduled,
                       ParseAndReturnVerifiedModule(kHloText));
  const std::string fingerprint = TagWithFingerprint(
      unscheduled.get(), HloModuleFingerprintStage::kBeforeScheduling);
  const std::string other_fingerprint = "0123456789abcdef0123456789abcdef";
  ASSERT_NE(fingerprint, other_fingerprint);

  // The profile gives the two all-reduces of this module and of another module
  // with the same instruction names opposite costs. The compute should overlap
  // the all-reduce that is long in this module, not the one that is long in the
  // other module.
  for (const auto& [long_ar_start, long_ar_done, short_ar_start] :
       {std::tuple("ar-start", "ar-done", "ar-start1"),
        std::tuple("ar-start1", "ar-done1", "ar-start")}) {
    tensorflow::profiler::ProfiledInstructionsProto profile;
    auto add_cost = [&](absl::string_view name, double cost_us) {
      auto* cost = profile.add_costs();
      cost->set_name(name);
      cost->set_cost_us(cost_us);
    };
    add_cost("dot0", 100.0);
    add_cost("dot1", 100.0);
    add_cost("add0", 10.0);
    add_cost(FingerprintedCostName(fingerprint, long_ar_start), 1000.0);
    add_cost(FingerprintedCostName(fingerprint, short_ar_start), 10.0);
    add_cost(FingerprintedCostName(other_fingerprint, long_ar_start), 10.0);
    add_cost(FingerprintedCostName(other_fingerprint, short_ar_start), 1000.0);

    TestConfig test_config;
    test_config.enable_latency_hiding_scheduler = true;
    test_config.fdo_profile = profile.SerializeAsString();
    ASSERT_OK_AND_ASSIGN(
        auto module,
        ParseAndReturnVerifiedModule(kHloText, GetModuleConfig(test_config)));
    SequentialHloOrdering order = BuildHloOrdering(module.get());
    ASSERT_EQ(ValidFingerprint(module.get()), fingerprint);

    bool between_long_collective_pair = false;
    for (const HloInstruction* inst :
         order.SequentialOrder(*module->entry_computation())->instructions()) {
      if (inst->name() == long_ar_start) {
        between_long_collective_pair = true;
      } else if (inst->name() == long_ar_done) {
        between_long_collective_pair = false;
      } else if (inst->opcode() == HloOpcode::kAdd) {
        EXPECT_TRUE(between_long_collective_pair)
            << inst->name() << " is not inside " << long_ar_start;
      }
    }
  }
}

TEST_P(GpuHloScheduleParameterizedTest,
       ProfileGuidedCostModelFailsWithIncompleteProfile) {
  const absl::string_view kHloString = R"(
  HloModule m

  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[32] parameter(0)
    p1 = f32[32,32] parameter(1)
    p2 = f32[32,32] parameter(2)
    p3 = f32[32] parameter(3)

    dot0 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    dot1 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    add0 = f32[32,32] add(dot0, dot1)

    ar-start = f32[32] all-reduce-start(p0), to_apply=apply_op
    ar-done = f32[32] all-reduce-done(ar-start)

    ar-start1 = f32[32] all-reduce-start(p3), to_apply=apply_op
    ar-done1 = f32[32] all-reduce-done(ar-start1)

    ROOT t = (f32[32],f32[32],f32[32,32]) tuple(ar-done, ar-done1, add0)
  })";

  // Profile string, cost does not matter.
  const absl::string_view kProfile = R"pb(
    costs { name: "dot0" cost_us: 100.0 }
    costs { name: "add0" cost_us: 10.0 }
    costs { name: "ar-start" cost_us: 1000.0 }
  )pb";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.fdo_profile = kProfile;
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(kHloString, GetModuleConfig(test_config)));

  HloModuleConfig config(module->config());
  DebugOptions dboptions(config.debug_options());
  dboptions.set_xla_gpu_pgle_accuracy_checker(
      DebugOptions::PGLE_STRICTNESS_LEVEL_ERROR);
  config.set_debug_options(dboptions);
  module->set_config(config);

  // `dot1` and `ar-start1` are missing from the profile.;
  EXPECT_THAT(ScheduleGpuModule(module.get()),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_P(
    GpuHloScheduleParameterizedTest,
    ProfileGuidedCostModelDoesNotFailWithIncompleteProfileIfAccuracyCheckerIsDisabled) {  // NOLINT(whitespace/line_length)
  const absl::string_view kHloString = R"(
  HloModule m

  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[32] parameter(0)
    p1 = f32[32,32] parameter(1)
    p2 = f32[32,32] parameter(2)
    p3 = f32[32] parameter(3)

    dot0 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    dot1 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    add0 = f32[32,32] add(dot0, dot1)

    ar-start = f32[32] all-reduce-start(p0), to_apply=apply_op
    ar-done = f32[32] all-reduce-done(ar-start)

    ar-start1 = f32[32] all-reduce-start(p3), to_apply=apply_op
    ar-done1 = f32[32] all-reduce-done(ar-start1)

    ROOT t = (f32[32],f32[32],f32[32,32]) tuple(ar-done, ar-done1, add0)
  })";

  // Profile string, cost does not matter.
  const absl::string_view kProfile = R"pb(
    costs { name: "dot0" cost_us: 100.0 }
    costs { name: "add0" cost_us: 10.0 }
    costs { name: "ar-start" cost_us: 1000.0 }
  )pb";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.fdo_profile = kProfile;
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(kHloString, GetModuleConfig(test_config)));

  // `dot1` and `ar-start1` are missing from the profile but we disable the
  // pass.
  module->mutable_config().mutable_debug_options().add_xla_disable_hlo_passes(
      "pgle-accuracy-checker");
  EXPECT_OK(ScheduleGpuModule(module.get()).status());
}

TEST_P(GpuHloScheduleParameterizedTest, ProfileGuidedCostModelWithRematData) {
  const char* hlo_text = R"(
  HloModule AsyncAR
  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[32] parameter(0)
    p1 = f32[32, 32] parameter(1)
    p2 = f32[32, 32] parameter(2)
    p3 = f32[32] parameter(3)

    // Independent compute
    dot0 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    dot1 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    add0 = f32[32,32] add(dot0, dot1)

    // Independent collectives.
    ar-start = f32[32] all-reduce-start(p0), to_apply=apply_op
    ar-done = f32[32] all-reduce-done(ar-start)

    ar-start1 = f32[32] all-reduce-start(p3), to_apply=apply_op
    ar-done1 = f32[32] all-reduce-done(ar-start1)

    ROOT t = (f32[32], f32[32], f32[32,32]) tuple(ar-done, ar-done1, add0)
  })";

  // Costs of "ar-start" and "ar-start.remat100" should be averaged out and
  // used as cost for "ar-start".
  const std::string ar_long_latency_proto_text = R"pb(
    costs { name: "dot0" cost_us: 100.0 }
    costs { name: "dot1" cost_us: 100.0 }
    costs { name: "add0" cost_us: 10.0 }
    costs { name: "ar-start" cost_us: 1.0 }
    costs { name: "ar-start1" cost_us: 1.0 }
    costs { name: "ar-start.remat100" cost_us: 2000.0 }
  )pb";
  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.fdo_profile = ar_long_latency_proto_text;
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(hlo_text, GetModuleConfig(test_config)));
  SequentialHloOrdering order = BuildHloOrdering(module.get());

  HloComputation* entry = module->entry_computation();

  // We expect all the math instructions between ar-start/ar-done
  bool between_target_collective_pair = false;
  for (const HloInstruction* inst :
       order.SequentialOrder(*entry)->instructions()) {
    if (inst->name() == "ar-start") {
      between_target_collective_pair = true;
    } else if (inst->name() == "ar-done") {
      between_target_collective_pair = false;
    } else if (inst->opcode() == HloOpcode::kDot ||
               inst->opcode() == HloOpcode::kAdd) {
      EXPECT_TRUE(between_target_collective_pair);
    }
  }
}

// Checks that the Send and Recv sequence created by the CollectivePermute
// decomposer is properly scheduled:
//  recv
//  send
//  recv-done
//  computation
//  send-done
TEST_P(GpuHloScheduleParameterizedTest, LHSSendRecv) {
  const char* hlo_text = R"(
  HloModule test
  while_cond {
    param = (u32[], f32[1, 1024, 1024]) parameter(0)
    count = get-tuple-element(%param), index=0
    ub = u32[] constant(25)
    ROOT cond_result = pred[] compare(count, ub), direction=LT
  }

  while_body {
    param = (u32[], f32[1, 1024, 1024]) parameter(0)
    count = get-tuple-element(%param), index=0
    send-data = get-tuple-element(%param), index=1

    after-all = token[] after-all()
    recv = (f32[1, 1024, 1024], u32[], token[]) recv(after-all), channel_id=1,
      frontend_attributes={
      _xla_send_recv_source_target_pairs="{{0, 1}}"
    }
    send = (f32[1, 1024, 1024], u32[], token[]) send(send-data, after-all),
      channel_id=1, frontend_attributes={
      _xla_send_recv_source_target_pairs="{{0, 1}}"
    }
    recv-done = (f32[1, 1024, 1024], token[]) recv-done(recv), channel_id=1
    send-done = token[] send-done(send), channel_id=1
    recv-data = f32[1, 1024, 1024] get-tuple-element(recv-done), index=0

    c1 = u32[] constant(1)
    new_count = u32[] add(count, c1)
    replica = u32[] replica-id()
    c10 = u32[] constant(10)
    sum = u32[] add(replica, c10)
    sum2 = u32[] add(sum, count)
    conv = f32[] convert(sum2)
    p = f32[1, 1024, 1024] broadcast(conv), dimensions={}
    b = f32[1, 1024, 1024] add(p, recv-data)
    c = f32[1, 1024, 1024] multiply(b, b)
    d = f32[1, 1024, 1024] tan(c)
    s = f32[1, 1024, 1024] dot(c, d), lhs_batch_dims={0},
      lhs_contracting_dims={1}, rhs_batch_dims={0}, rhs_contracting_dims={1}

    ROOT result = (u32[], f32[1, 1024, 1024]) tuple(new_count, s)
  }

  ENTRY test_computation {
    c0 = u32[] constant(0)
    f0 = f32[] constant(0.0)
    init = f32[1, 1024, 1024] broadcast(f0), dimensions={}
    while_init = (u32[], f32[1, 1024, 1024]) tuple(c0, init)
    while_result = (u32[], f32[1, 1024, 1024]) while(while_init),
      body=while_body, condition=while_cond
    ROOT entry_result = f32[1, 1024, 1024] get-tuple-element(while_result),
      index=1
  }
  )";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.enable_pipelined_p2p = true;
  test_config.enable_sol_latency_estimator = std::get<1>(GetParam());
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(hlo_text, GetModuleConfig(test_config)));
  SequentialHloOrdering order = BuildHloOrdering(module.get());
  HloComputation* while_body = module->GetComputationWithName("while_body");
  const std::vector<HloInstruction*>& instruction_sequence =
      order.SequentialOrder(*while_body)->instructions();
  auto get_index = [&](absl::string_view hlo_name) {
    return absl::c_find_if(instruction_sequence,
                           [hlo_name](HloInstruction* instruction) {
                             return instruction->name() == hlo_name;
                           }) -
           instruction_sequence.begin();
  };

  EXPECT_LT(get_index("recv"), get_index("send"));
  EXPECT_LT(get_index("send"), get_index("recv-done"));
  EXPECT_GE(get_index("send-done") - get_index("recv-done"), 8);
  EXPECT_LT(abs(get_index("send-done") - get_index("result")), 2);
  EXPECT_TRUE(HasValidFingerprint(module.get()));
}

// Checks that the two pairs of (Recv, RecvDone) and (Send, SendDone) do not
// interleave.
TEST_P(GpuHloScheduleParameterizedTest, LHSSendRecvPairs2) {
  const char* hlo_text = R"(
  HloModule test
  while_cond {
    param = (u32[], f32[1, 1024, 1024]) parameter(0)
    count = get-tuple-element(%param), index=0
    ub = u32[] constant(25)
    ROOT cond_result = pred[] compare(count, ub), direction=LT
  }

  while_body {
    param = (u32[], f32[1, 1024, 1024]) parameter(0)
    count = get-tuple-element(%param), index=0
    send-data = get-tuple-element(%param), index=1

    after-all-0 = token[] after-all()
    recv-0 = (f32[1, 1024, 1024], u32[], token[]) recv(after-all-0), channel_id=1,
      frontend_attributes={
      _xla_send_recv_source_target_pairs="{{0, 1}}"
    }
    send-0 = (f32[1, 1024, 1024], u32[], token[]) send(send-data, after-all-0),
      channel_id=1, frontend_attributes={
      _xla_send_recv_source_target_pairs="{{0, 1}}"
    }
    recv-done-0 = (f32[1, 1024, 1024], token[]) recv-done(recv-0), channel_id=1
    send-done-0 = token[] send-done(send-0), channel_id=1
    recv-data-0 = f32[1, 1024, 1024] get-tuple-element(recv-done-0), index=0

    c1 = u32[] constant(1)
    new_count = u32[] add(count, c1)
    replica = u32[] replica-id()
    c10 = u32[] constant(10)
    sum = u32[] add(replica, c10)
    sum2 = u32[] add(sum, count)
    conv = f32[] convert(sum2)
    bc1 = f32[1, 1024, 1024] broadcast(conv), dimensions={}

    after-all-1 = token[] after-all()
    recv-1 = (f32[1, 1024, 1024], u32[], token[]) recv(after-all-1), channel_id=2,
      frontend_attributes={
      _xla_send_recv_source_target_pairs="{{1, 0}}"
    }
    send-1 = (f32[1, 1024, 1024], u32[], token[]) send(send-data, after-all-1),
      channel_id=2, frontend_attributes={
      _xla_send_recv_source_target_pairs="{{1, 0}}"
    }
    recv-done-1 = (f32[1, 1024, 1024], token[]) recv-done(recv-1), channel_id=2
    send-done-1 = token[] send-done(send-1), channel_id=2
    recv-data-1 = f32[1, 1024, 1024] get-tuple-element(recv-done-1), index=0

    add2 = f32[1, 1024, 1024] add(recv-data-0, bc1)
    add = f32[1, 1024, 1024] add(recv-data-1, add2)

    ROOT result = (u32[], f32[1, 1024, 1024]) tuple(new_count, add)
  }

  ENTRY test_computation {
    c0 = u32[] constant(0)
    f0 = f32[] constant(0.0)
    init = f32[1, 1024, 1024] broadcast(f0), dimensions={}
    while_init = (u32[], f32[1, 1024, 1024]) tuple(c0, init)
    while_result = (u32[], f32[1, 1024, 1024]) while(while_init),
      body=while_body, condition=while_cond
    ROOT entry_result = f32[1, 1024, 1024] get-tuple-element(while_result), index=1
  }
  )";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.enable_sol_latency_estimator = std::get<1>(GetParam());
  test_config.enable_pipelined_p2p = true;
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(hlo_text, GetModuleConfig(test_config)));
  SequentialHloOrdering order = BuildHloOrdering(module.get());
  HloComputation* while_body = module->GetComputationWithName("while_body");
  const std::vector<HloInstruction*>& instruction_sequence =
      order.SequentialOrder(*while_body)->instructions();
  auto get_index = [&](absl::string_view hlo_name) {
    return absl::c_find_if(instruction_sequence,
                           [hlo_name](HloInstruction* instruction) {
                             return instruction->name() == hlo_name;
                           }) -
           instruction_sequence.begin();
  };

  EXPECT_TRUE(HasValidFingerprint(module.get()));

  EXPECT_LT(get_index("recv-1"), get_index("send-1"));
  EXPECT_LT(get_index("send-1"), get_index("recv-done-1"));
  EXPECT_GT(get_index("send-done-1"), get_index("send-1"));

  EXPECT_LT(get_index("send-done-1"), get_index("recv-0"));
  EXPECT_LT(abs(get_index("send-done-0") - get_index("result")), 2);
}

// Checks that asynchronous AllReduce is scheduled to not interleave with the
// Send and Recv sequence.
TEST_P(GpuHloScheduleParameterizedTest, LHSSendRecvAllReduce) {
  const char* hlo_text = R"(
  HloModule test
  add (x: f32[], y: f32[]) -> f32[] {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT add = f32[] add(f32[] x, f32[] y)
  }

  while_cond {
    param = (u32[], f32[1, 1024, 1024]) parameter(0)
    count = get-tuple-element(%param), index=0
    ub = u32[] constant(25)
    ROOT cond_result = pred[] compare(count, ub), direction=LT
  }

  while_body {
    param = (u32[], f32[1, 1024, 1024]) parameter(0)
    count = get-tuple-element(%param), index=0
    send-data = get-tuple-element(%param), index=1

    after-all = token[] after-all()
    recv = (f32[1, 1024, 1024], u32[], token[]) recv(after-all), channel_id=1,
      frontend_attributes={
      _xla_send_recv_source_target_pairs="{{0, 1}}"
    }
    send = (f32[1, 1024, 1024], u32[], token[]) send(send-data, after-all),
      channel_id=1, frontend_attributes={
      _xla_send_recv_source_target_pairs="{{0, 1}}"
    }
    recv-done = (f32[1, 1024, 1024], token[]) recv-done(recv), channel_id=1
    send-done = token[] send-done(send), channel_id=1
    recv-data = f32[1, 1024, 1024] get-tuple-element(recv-done), index=0

    c1 = u32[] constant(1)
    new_count = u32[] add(count, c1)
    replica = u32[] replica-id()
    c10 = u32[] constant(10)
    sum = u32[] add(replica, c10)
    sum2 = u32[] add(sum, count)
    conv = f32[] convert(sum2)
    p = f32[1, 1024, 1024] broadcast(conv), dimensions={}
    b = f32[1, 1024, 1024] add(p, recv-data)
    c = f32[1, 1024, 1024] multiply(b, b)
    d = f32[1, 1024, 1024] tan(c)
    s = f32[1, 1024, 1024] dot(c, d), lhs_batch_dims={0},
      lhs_contracting_dims={1}, rhs_batch_dims={0}, rhs_contracting_dims={1}

    all-reduce-start = f32[1, 1024, 1024] all-reduce-start(f32[1, 1024, 1024] p),
      replica_groups={{0,1}}, to_apply=add,  backend_config={"collective_backend_config":{"is_sync":false}}
    all-reduce-done = f32[1, 1024, 1024] all-reduce-done(f32[1, 1024, 1024] all-reduce-start)
    new-data = f32[1, 1024, 1024] add(s, all-reduce-done)
    ROOT result = (u32[], f32[1, 1024, 1024]) tuple(new_count, new-data)
  }

  ENTRY test_computation {
    c0 = u32[] constant(0)
    f0 = f32[] constant(0.0)
    init = f32[1, 1024, 1024] broadcast(f0), dimensions={}
    while_init = (u32[], f32[1, 1024, 1024]) tuple(c0, init)
    while_result = (u32[], f32[1, 1024, 1024]) while(while_init),
      body=while_body, condition=while_cond
    ROOT entry_result = f32[1, 1024, 1024] get-tuple-element(while_result), index=1
  }
  )";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.enable_pipelined_p2p = true;
  test_config.enable_sol_latency_estimator = std::get<1>(GetParam());
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(hlo_text, GetModuleConfig(test_config)));
  SequentialHloOrdering order = BuildHloOrdering(module.get());
  HloComputation* while_body = module->GetComputationWithName("while_body");
  const std::vector<HloInstruction*>& instruction_sequence =
      order.SequentialOrder(*while_body)->instructions();
  auto get_index = [&](absl::string_view hlo_name) {
    return absl::c_find_if(instruction_sequence,
                           [hlo_name](HloInstruction* instruction) {
                             return instruction->name() == hlo_name;
                           }) -
           instruction_sequence.begin();
  };

  EXPECT_LT(get_index("recv"), get_index("send"));
  EXPECT_LT(get_index("send"), get_index("recv-done"));
  EXPECT_GE(get_index("send-done") - get_index("recv-done"), 3);
  EXPECT_TRUE(get_index("send-done") < get_index("all-reduce-start") ||
              get_index("recv") > get_index("all-reduce-start"));
  EXPECT_TRUE(HasValidFingerprint(module.get()));
}

// Checks that with the dependence added by the gpu-hlo-scheduler, the
// pipelined one Send-Recv group is scheduled correctly.
TEST_P(GpuHloScheduleParameterizedTest, LHSSendRecvPipelined1) {
  const char* hlo_text = R"(
  HloModule test

  while_cond {
    param = (u32[], (f32[1,1024,1024], token[]), token[]) parameter(0)
    count = get-tuple-element(param), index=0
    ub = u32[] constant(25)
    ROOT cond-result = pred[] compare(count, ub), direction=LT
  }

  while_body {
    param = (u32[], (f32[1,1024,1024], token[]), token[]) parameter(0)
    count = get-tuple-element(param), index=0

    recv-done.1.q = (f32[1,1024,1024], token[]) get-tuple-element(param), index=1
    recv-data = f32[1, 1024, 1024] get-tuple-element(recv-done.1.q), index=0

    c1 = u32[] constant(1)
    new-count = u32[] add(count, c1)
    replica = u32[] replica-id()
    c10 = u32[] constant(10)
    sum = u32[] add(replica, c10)
    sum2 = u32[] add(sum, count)
    conv = f32[] convert(sum2)
    p = f32[1, 1024, 1024] broadcast(conv), dimensions={}
    b = f32[1, 1024, 1024] add(p, recv-data)
    c = f32[1, 1024, 1024] multiply(b, b)
    d = f32[1, 1024, 1024] tan(c)
    s = f32[1, 1024, 1024] dot(c, d), lhs_batch_dims={0},
      lhs_contracting_dims={1}, rhs_batch_dims={0}, rhs_contracting_dims={1}
    send-data = f32[1, 1024, 1024] add(c, s)

    after-all.1 = token[] after-all()
    send.1 = (f32[1, 1024, 1024], u32[], token[]) send(send-data, after-all.1),
      channel_id=1, frontend_attributes={
        _xla_send_recv_source_target_pairs="{{0,1}, {1,2}, {2,3}, {3,4}}",
        _xla_send_recv_pipeline="0"
      }
    recv.1 = (f32[1, 1024, 1024], u32[], token[]) recv(after-all.1), channel_id=1,
      frontend_attributes={
        _xla_send_recv_source_target_pairs="{{0,1}, {1,2}, {2,3}, {3,4}}",
        _xla_send_recv_pipeline="0"
      }
    recv-done.1 = (f32[1,1024,1024], token[]) recv-done(recv.1), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }
    send-done.1 = token[] send-done(send.1), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }
    ROOT body-result = (u32[], (f32[1,1024,1024], token[]), token[])
      tuple(new-count, recv-done.1, send-done.1)
  }

  ENTRY main {
    c0 = u32[] constant(0)
    f0 = f32[] constant(0.0)
    init = f32[1, 1024, 1024] broadcast(f0), dimensions={}

    after-all.2 = token[] after-all()
    recv.2 = (f32[1, 1024, 1024], u32[], token[]) recv(after-all.2), channel_id=1,
      frontend_attributes={
        _xla_send_recv_source_target_pairs="{{0,1}, {1,2}, {2,3}, {3,4}}",
        _xla_send_recv_pipeline="0"
      }
    send.2 = (f32[1, 1024, 1024], u32[], token[]) send(init, after-all.2), channel_id=1,
      frontend_attributes={
        _xla_send_recv_source_target_pairs="{{0,1}, {1,2}, {2,3}, {3,4}}",
        _xla_send_recv_pipeline="0"
      }
    recv-done.2 = (f32[1,1024,1024], token[]) recv-done(recv.2), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }
    send-done.2 = token[] send-done(send.2), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }
    while-init =  (u32[], (f32[1,1024,1024], token[]), token[])
      tuple(c0, recv-done.2, send-done.2)
    while-result = (u32[], (f32[1,1024,1024], token[]), token[])
      while(while-init),
      body=while_body, condition=while_cond,
      backend_config={"known_trip_count":{"n":"25"}}

    recv-done.2.q = (f32[1,1024,1024], token[]) get-tuple-element(while-result), index=1

    ROOT entry-result = f32[1, 1024, 1024] get-tuple-element(recv-done.2.q), index=0
  }
  )";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.enable_pipelined_p2p = true;
  test_config.enable_sol_latency_estimator = std::get<1>(GetParam());
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(hlo_text, GetModuleConfig(test_config)));
  SequentialHloOrdering order = BuildHloOrdering(module.get());
  const std::vector<HloInstruction*>& while_body =
      order.SequentialOrder(*module->GetComputationWithName("while_body"))
          ->instructions();
  const std::vector<HloInstruction*>& main =
      order.SequentialOrder(*module->GetComputationWithName("main"))
          ->instructions();
  auto get_index =
      [](absl::string_view hlo_name,
         const std::vector<HloInstruction*>& instruction_sequence) {
        return absl::c_find_if(instruction_sequence,
                               [hlo_name](HloInstruction* instruction) {
                                 return instruction->name() == hlo_name;
                               }) -
               instruction_sequence.begin();
      };
  EXPECT_TRUE(HasValidFingerprint(module.get()));

  // The pipelined Send-Recv in the main. A pipelined Recv is scheduled right
  // after its corresponding Send due to kForceEarly.
  EXPECT_EQ(get_index("recv.2", main) + 3, get_index("send.2", main));
  EXPECT_LT(get_index("send.2", main), get_index("recv-done.2", main));
  EXPECT_LT(get_index("recv-done.2", main), get_index("send-done.2", main));
  EXPECT_LT(get_index("send-done.2", main), get_index("while-result", main));

  // The pipelined Send-Recv in the while-body. A pipelined Recv is scheduled
  // right after its corresponding Send due to kForceEarly.
  EXPECT_EQ(get_index("recv.1", while_body) + 1,
            get_index("send.1", while_body));
  EXPECT_LT(get_index("send.1", while_body),
            get_index("recv-done.1", while_body));
  EXPECT_LT(get_index("recv-done.1", while_body),
            get_index("send-done.1", while_body));
}

// Checks that with the dependence added by the gpu-hlo-scheduler, the
// pipelined two Send-Recv groups are scheduled correctly.
TEST_P(GpuHloScheduleParameterizedTest, LHSSendRecvPipelined2) {
  const char* hlo_text = R"(
  HloModule test

  while_cond {
    param = (u32[], (f32[1,1024,1024],  token[]), token[],
      (f32[1,1024,1024], token[]), token[]) parameter(0)
    count = get-tuple-element(param), index=0
    ub = u32[] constant(25)
    ROOT cond-result = pred[] compare(count, ub), direction=LT
  }

  while_body {
    param = (u32[], (f32[1,1024,1024], token[]), token[],
      (f32[1,1024,1024], token[]), token[]) parameter(0)
    count = get-tuple-element(param), index=0

    recv-done.0.q = (f32[1,1024,1024], token[]) get-tuple-element(param), index=1
    recv-data.0 = f32[1, 1024, 1024] get-tuple-element(recv-done.0.q), index=0
    recv-done.1.q = (f32[1,1024,1024], token[]) get-tuple-element(param), index=3
    recv-data.1 = f32[1, 1024, 1024] get-tuple-element(recv-done.1.q), index=0

    replica = u32[] replica-id()
    constant0 = u32[] constant(0)
    compare0 = pred[] compare(replica, constant0), direction=EQ
    compare = pred[1, 1024, 1024] broadcast(compare0), dimensions={}
    recv-data = f32[1, 1024, 1024] select(compare, recv-data.0, recv-data.1)

    c1 = u32[] constant(1)
    new-count = u32[] add(count, c1)
    c10 = u32[] constant(10)
    sum = u32[] add(replica, c10)
    sum2 = u32[] add(sum, count)
    conv = f32[] convert(sum2)
    p = f32[1, 1024, 1024] broadcast(conv), dimensions={}
    b = f32[1, 1024, 1024] add(p, recv-data)
    c = f32[1, 1024, 1024] multiply(b, b)
    d = f32[1, 1024, 1024] tan(c)
    s = f32[1, 1024, 1024] dot(c, d), lhs_batch_dims={0},
      lhs_contracting_dims={1}, rhs_batch_dims={0}, rhs_contracting_dims={1}
    send-data = f32[1, 1024, 1024] add(c, s)

    after-all.0 = token[] after-all()
    send.0 = (f32[1, 1024, 1024], u32[], token[]) send(send-data, after-all.0),
      channel_id=1, frontend_attributes={
        _xla_send_recv_source_target_pairs="{{3,0}}",
        _xla_send_recv_pipeline="0"
      }
    recv.0 = (f32[1, 1024, 1024], u32[], token[]) recv(after-all.0), channel_id=1,
      frontend_attributes={
        _xla_send_recv_source_target_pairs="{{3,0}}",
        _xla_send_recv_pipeline="0"
      }
    recv-done.0 = (f32[1,1024,1024], token[]) recv-done(recv.0), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }
    send-done.0 = token[] send-done(send.0), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }

    after-all.1 = token[] after-all()
    send.1 = (f32[1, 1024, 1024], u32[], token[]) send(send-data, after-all.1),
      channel_id=2, frontend_attributes={
       _xla_send_recv_source_target_pairs="{{0,1}, {1,2}, {2,3}}",
       _xla_send_recv_pipeline="1"
      }
    recv.1 = (f32[1, 1024, 1024], u32[], token[]) recv(after-all.1), channel_id=2,
      frontend_attributes={
        _xla_send_recv_source_target_pairs="{{0,1}, {1,2}, {2,3}}",
        _xla_send_recv_pipeline="1"
      }
    recv-done.1 = (f32[1,1024,1024], token[]) recv-done(recv.1), channel_id=2,
      frontend_attributes={
        _xla_send_recv_pipeline="1"
      }
    send-done.1 = token[] send-done(send.1), channel_id=2,
      frontend_attributes={
        _xla_send_recv_pipeline="1"
      }

    ROOT body-result = (u32[], (f32[1,1024,1024], token[]), token[],
      (f32[1,1024,1024], token[]), token[])
      tuple(new-count, recv-done.0, send-done.0, recv-done.1, send-done.1)
  }

  ENTRY main {
    c0 = u32[] constant(0)
    f0 = f32[] constant(0.0)
    init = f32[1, 1024, 1024] broadcast(f0), dimensions={}

    after-all.2 = token[] after-all()
    recv.2 = (f32[1, 1024, 1024], u32[], token[]) recv(after-all.2), channel_id=1,
      frontend_attributes={
       _xla_send_recv_source_target_pairs="{{3,0}}",
       _xla_send_recv_pipeline="0"
    }
    send.2 = (f32[1, 1024, 1024], u32[], token[]) send(init, after-all.2), channel_id=1,
      frontend_attributes={
       _xla_send_recv_source_target_pairs="{{3,0}}",
       _xla_send_recv_pipeline="0"
    }
    recv-done.2 = (f32[1,1024,1024], token[]) recv-done(recv.2), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }
    send-done.2 = token[] send-done(send.2), channel_id=1,
      frontend_attributes={
        _xla_send_recv_pipeline="0"
      }

    after-all.3 = token[] after-all()
    recv.3 = (f32[1, 1024, 1024], u32[], token[]) recv(after-all.3), channel_id=2,
      frontend_attributes={
       _xla_send_recv_source_target_pairs="{{0,1}, {1,2}, {2,3}}",
       _xla_send_recv_pipeline="1"
    }
    send.3 = (f32[1, 1024, 1024], u32[], token[]) send(init, after-all.3), channel_id=2,
      frontend_attributes={
       _xla_send_recv_source_target_pairs="{{0,1}, {1,2}, {2,3}}",
       _xla_send_recv_pipeline="1"
    }
    recv-done.3 = (f32[1,1024,1024], token[]) recv-done(recv.3), channel_id=2,
      frontend_attributes={
        _xla_send_recv_pipeline="1"
      }
    send-done.3 = token[] send-done(send.3), channel_id=2,
      frontend_attributes={
        _xla_send_recv_pipeline="1"
      }

    while-init =  (u32[], (f32[1,1024,1024], token[]), token[],
      (f32[1,1024,1024], token[]), token[]) tuple(c0, recv-done.2, send-done.2, recv-done.3, send-done.3)
    while-result = (u32[], (f32[1,1024,1024], token[]), token[],
      (f32[1,1024,1024], token[]), token[]) while(while-init),
      body=while_body, condition=while_cond,
      backend_config={"known_trip_count":{"n":"25"}}

    recv-done.2.q = (f32[1,1024,1024], token[]) get-tuple-element(while-result), index=1
    recv-data.2 = f32[1, 1024, 1024] get-tuple-element(recv-done.2.q), index=0
    recv-done.3.q = (f32[1,1024,1024], token[]) get-tuple-element(while-result), index=3
    recv-data.3 = f32[1, 1024, 1024] get-tuple-element(recv-done.3.q), index=0

    replica = u32[] replica-id()
    constant0 = u32[] constant(0)
    compare0 = pred[] compare(replica, constant0), direction=EQ
    compare = pred[1, 1024, 1024] broadcast(compare0), dimensions={}
    ROOT entry-result = f32[1, 1024, 1024] select(compare, recv-data.2, recv-data.3)
  }
  )";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.enable_pipelined_p2p = true;
  test_config.enable_sol_latency_estimator = std::get<1>(GetParam());
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(hlo_text, GetModuleConfig(test_config)));
  SequentialHloOrdering order = BuildHloOrdering(module.get());
  const std::vector<HloInstruction*>& while_body =
      order.SequentialOrder(*module->GetComputationWithName("while_body"))
          ->instructions();
  const std::vector<HloInstruction*>& main =
      order.SequentialOrder(*module->GetComputationWithName("main"))
          ->instructions();
  auto get_index =
      [](absl::string_view hlo_name,
         const std::vector<HloInstruction*>& instruction_sequence) {
        return absl::c_find_if(instruction_sequence,
                               [hlo_name](HloInstruction* instruction) {
                                 return instruction->name() == hlo_name;
                               }) -
               instruction_sequence.begin();
      };

  EXPECT_TRUE(HasValidFingerprint(module.get()));
  // The pipelined Send-Recv in the main. A pipelined Recv is scheduled right
  // after its corresponding Send due to kForceEarly.
  EXPECT_EQ(get_index("recv.2", main) + 3, get_index("send.2", main));
  EXPECT_LT(get_index("send.2", main), get_index("recv.3", main));
  EXPECT_EQ(get_index("recv.3", main) + 1, get_index("send.3", main));
  EXPECT_LT(get_index("send.3", main), get_index("recv-done.2", main));
  EXPECT_LT(get_index("recv-done.2", main), get_index("recv-done.3", main));
  EXPECT_LT(get_index("recv-done.3", main), get_index("send-done.2", main));
  EXPECT_LT(get_index("send-done.2", main), get_index("send-done.3", main));
  EXPECT_LT(get_index("send-done.3", main), get_index("while-result", main));

  // The pipelined Send-Recv in the while-body. A pipelined Recv is scheduled
  // right after its corresponding Send due to kForceEarly.
  EXPECT_EQ(get_index("recv.0", while_body) + 1,
            get_index("send.0", while_body));
  EXPECT_LT(get_index("send.0", while_body), get_index("recv.1", while_body));
  EXPECT_EQ(get_index("recv.1", while_body) + 1,
            get_index("send.1", while_body));
  EXPECT_LT(get_index("send.1", while_body),
            get_index("recv-done.0", while_body));
  EXPECT_LT(get_index("recv-done.0", while_body),
            get_index("recv-done.1", while_body));
  EXPECT_LT(get_index("recv-done.1", while_body),
            get_index("send-done.0", while_body));
  EXPECT_LT(get_index("send-done.0", while_body),
            get_index("send-done.1", while_body));
}

TEST_P(GpuHloScheduleParameterizedTest, SkipAlreadyScheduled) {
  auto module = ParseAndReturnVerifiedModule(R"(
HloModule m, is_scheduled=true

fused_computation {
  param_0 = f32[1024,1024]{1,0} parameter(0)
  ROOT exponential.1 = f32[1024,1024]{1,0} exponential(param_0)
}

fused_computation.1 {
  param_0.1 = f32[1024,1024]{1,0} parameter(0)
  ROOT negate.1 = f32[1024,1024]{1,0} negate(param_0.1)
}

ENTRY e {
  p = f32[1024,1024]{1,0} parameter(0)
  wrapped_negate = f32[1024,1024]{1,0} fusion(p), kind=kLoop, calls=fused_computation.1
  wrapped_exponential = f32[1024,1024]{1,0} fusion(p), kind=kLoop, calls=fused_computation
  ROOT t = (f32[1024,1024]{1,0}, f32[1024,1024]{1,0}) tuple(wrapped_exponential, wrapped_negate)
})")
                    .value();
  CHECK_OK(ScheduleGpuModule(module.get()).status());
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
// CHECK: ENTRY
// CHECK: wrapped_negate = f32[1024,1024]{1,0}
// CHECK: wrapped_exponential = f32[1024,1024]{1,0}
)"));
}

TEST_P(GpuHloScheduleParameterizedTest,
       ProfileGuidedCostModelWithForceEarliestSchedule) {
  const char* hlo_text = R"(
  HloModule AsyncAR
  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY main {
    p0 = f32[32] parameter(0)
    p1 = f32[32, 32] parameter(1)
    p2 = f32[32, 32] parameter(2)
    p3 = f32[32] parameter(3)

    // Independent compute
    dot0 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm", backend_config={"force_earliest_schedule":true}
    dot1 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    add0 = f32[32,32] add(dot0, dot1)

    // 2 Independent collectives.
    ar-start = f32[32] all-reduce-start(p0), to_apply=apply_op
    ar-done = f32[32] all-reduce-done(ar-start)

    ROOT t = (f32[32], f32[32,32]) tuple(ar-done, add0)
  })";

  const std::string ar_long_latency_proto_text = R"pb(
    costs { name: "dot0" cost_us: 100.0 }
    costs { name: "dot1" cost_us: 100.0 }
    costs { name: "add0" cost_us: 10.0 }
    costs { name: "ar-start" cost_us: 1000.0 }
  )pb";

  tensorflow::profiler::ProfiledInstructionsProto profile;
  ASSERT_TRUE(tsl::protobuf::TextFormat::ParseFromString(
      ar_long_latency_proto_text, &profile));
  std::string ar_long_latency_proto_binary = profile.SerializeAsString();

  // Post processing should work even with GpuAsyncTrackerBase.
  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.fdo_profile = ar_long_latency_proto_binary;
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(hlo_text, GetModuleConfig(test_config)));
  SequentialHloOrdering order = BuildHloOrdering(module.get());

  const std::vector<HloInstruction*>& main =
      order.SequentialOrder(*module->GetComputationWithName("main"))
          ->instructions();
  auto get_index =
      [](absl::string_view hlo_name,
         const std::vector<HloInstruction*>& instruction_sequence) {
        return absl::c_find_if(instruction_sequence,
                               [hlo_name](HloInstruction* instruction) {
                                 return instruction->name() == hlo_name;
                               }) -
               instruction_sequence.begin();
      };
  // Using the profile, LHS should schedule all computes between ar pair,
  // but since dot0 is marked as force delay, it should be scheduled
  // before ar-start now.
  EXPECT_LT(get_index("dot0", main), get_index("ar-start", main));
  // Also verify that dot1 is scheduled between ar start and ar done.
  EXPECT_GT(get_index("dot1", main), get_index("ar-start", main));
  EXPECT_LT(get_index("dot1", main), get_index("ar-done", main));
}

TEST_P(GpuHloScheduleParameterizedTest, AsyncAllReduce) {
  // All-reduce reduction computation.
  HloComputation::Builder reduction_builder("add");
  HloInstruction* x0 =
      reduction_builder.AddInstruction(HloInstruction::CreateParameter(
          /*parameter_number=*/0, ShapeUtil::MakeScalarShape(F32),
          /*name=*/"x"));
  HloInstruction* y0 =
      reduction_builder.AddInstruction(HloInstruction::CreateParameter(
          /*parameter_number=*/1, ShapeUtil::MakeScalarShape(F32),
          /*name=*/"y"));
  HloInstruction* add =
      reduction_builder.AddInstruction(HloInstruction::CreateBinary(
          ShapeUtil::MakeScalarShape(F32), HloOpcode::kAdd, x0, y0));

  bool use_latency_hiding_scheduler, use_unified_latency_estimator;
  std::tie(use_latency_hiding_scheduler, use_unified_latency_estimator) =
      GetParam();
  std::unique_ptr<HloModule> module = CreateNewVerifiedModule(
      use_latency_hiding_scheduler, use_unified_latency_estimator);

  HloComputation* reduction_computation =
      module->AddEmbeddedComputation(reduction_builder.Build(add));

  HloComputation::Builder builder("entry_computation");
  HloInstruction* x = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/0, f32_2x2_, /*name=*/"x"));
  HloInstruction* y = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/1, f32_2x2_, /*name=*/"y"));
  HloInstruction* z = builder.AddInstruction(HloInstruction::CreateParameter(
      /*parameter_number=*/2, f32_2x2_, /*name=*/"z"));
  HloInstruction* add0 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, x, y));
  HloInstruction* add1 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, add0, y));
  HloInstruction* add2 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, add1, z));

  Shape all_reduce_start_shape =
      ShapeUtil::MakeTupleShape({f32_2x2_, f32_2x2_});
  HloInstruction* all_reduce_start =
      builder.AddInstruction(HloInstruction::CreateAllReduceStart(
          all_reduce_start_shape, {add0}, reduction_computation,

          std::make_shared<IotaReplicaGroupList>(8, 1024),
          /*constrain_layout=*/false,
          /*channel_id=*/std::nullopt, /*use_global_device_ids=*/true));
  // In addition, add control_dependency: add1->nonblocking_call.
  CHECK_OK(add1->AddControlDependencyTo(all_reduce_start));
  // Blocking call, which only add4 depends on.
  HloInstruction* all_reduce_done =
      builder.AddInstruction(HloInstruction::CreateUnary(
          f32_2x2_, HloOpcode::kAllReduceDone, all_reduce_start));
  HloInstruction* add3 = builder.AddInstruction(
      HloInstruction::CreateBinary(f32_2x2_, HloOpcode::kAdd, add1, add2));
  HloInstruction* add4 = builder.AddInstruction(HloInstruction::CreateBinary(
      f32_2x2_, HloOpcode::kAdd, add3, all_reduce_done));

  module->AddEntryComputation(builder.Build(add4));

  SequentialHloOrdering order = BuildHloOrdering(module.get());
  VLOG(2) << order.ToString();

  // Order constrained by data dependency.
  EXPECT_TRUE(order.ExecutesBefore(add0, all_reduce_start));
  // Order constrained by control dependency.
  EXPECT_TRUE(order.ExecutesBefore(add1, all_reduce_start));
  // Test that all_reduce_start is scheduled before add2.
  EXPECT_TRUE(order.ExecutesBefore(all_reduce_start, add2));
  EXPECT_TRUE(order.ExecutesBefore(all_reduce_start, add3));
  EXPECT_TRUE(order.ExecutesBefore(all_reduce_start, add4));

  // Test that all_reduce_done is scheduled after add3.
  EXPECT_TRUE(order.ExecutesBefore(add3, all_reduce_done));
  EXPECT_TRUE(order.ExecutesBefore(all_reduce_done, add4));
  EXPECT_TRUE(HasValidFingerprint(module.get()));
}

TEST_P(GpuHloScheduleParameterizedTest, LHSResourceModel) {
  const char* hlo_text = R"(
  HloModule AsyncModule
  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[32] parameter(0)
    p1 = f32[32, 32] parameter(1)
    p2 = f32[32, 32] parameter(2)
    p3 = f32[32] parameter(3)

    dot0 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    dot1 = f32[32,32]{1,0} custom-call(dot0, p2), custom_call_target="__cublas$gemm"
    dot2 = f32[32,32]{1,0} custom-call(dot1, p2), custom_call_target="__cublas$gemm"
    dot3 = f32[32,32]{1,0} custom-call(dot2, p2), custom_call_target="__cublas$gemm"
    dot4 = f32[32,32]{1,0} custom-call(dot3, p2), custom_call_target="__cublas$gemm"
    dot5 = f32[32,32]{1,0} custom-call(dot4, p2), custom_call_target="__cublas$gemm"
    dot6 = f32[32,32]{1,0} custom-call(dot5, p2), custom_call_target="__cublas$gemm"

    ar-start = f32[32] all-reduce-start(p0), to_apply=apply_op
    ar-done = f32[32] all-reduce-done(ar-start)

    %ag-start = (f32[32], f32[64]) all-gather-start(p3), dimensions={0}
    %ag-done = f32[64] all-gather-done(%ag-start)

    add0 = f32[32,32] add(dot0, dot1)
    add1 = f32[32,32] add(add0, dot2)
    add2 = f32[32,32] add(add1, dot3)
    add3 = f32[32,32] add(add2, dot4)
    add4 = f32[32,32] add(add3, dot5)
    add5 = f32[32,32] add(add4, dot6)

    ROOT t = (f32[32], f32[64], f32[32,32]) tuple(ar-done, %ag-done, add5)
  })";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.enable_sol_latency_estimator = std::get<1>(GetParam());
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(hlo_text, GetModuleConfig(test_config)));
  SequentialHloOrdering order = BuildHloOrdering(module.get());

  uint32_t in_flight = 0;
  uint32_t max_in_flight = 0;
  for (const HloInstruction* inst :
       order.SequentialOrder(*module->entry_computation())->instructions()) {
    if (hlo_query::IsAsyncCollectiveStartOp(inst)) {
      in_flight++;
      max_in_flight = std::max(max_in_flight, in_flight);
    } else if (hlo_query::IsAsyncCollectiveDoneOp(inst)) {
      in_flight--;
    }
  }

  EXPECT_EQ(max_in_flight, 1);
  EXPECT_TRUE(HasValidFingerprint(module.get()));
}

using GpuHloSchedulePostProcessTest = HloTestBaseLegacy;

TEST_F(GpuHloSchedulePostProcessTest, PostProcessAsyncCollectives) {
  const char* hlo_text = R"(
  HloModule AsyncModule, is_scheduled=true
  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[32] parameter(0)
    p1 = f32[32] parameter(1)

    // This is async by default, so we expect the start/done to be moved.
    ar-start = f32[32] all-reduce-start(p0), to_apply=apply_op
    add0 = f32[32] add(p0, p0)
    ar-done = f32[32] all-reduce-done(ar-start)

    // This will be sync, so we expect the start/done to be moved next to each
    // other.
    ag-start = (f32[32], f32[64]) all-gather-start(p1), dimensions={0}, backend_config="{\"collective_backend_config\":{\"is_sync\":true}}"
    add1 = f32[32] add(p1, p1)
    ag-done = f32[64] all-gather-done(ag-start)

    add2 = f32[32] add(add0, add1)
    add3 = f32[32] add(add2, ar-done)
    ROOT result = (f32[32], f32[64]) tuple(add3, ag-done)
  })";

  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(hlo_text, /*replica_count=*/2));

  const HloInstructionSequence& input =
      module->schedule().sequence(module->entry_computation());
  HloInstructionSequence result = PostProcessSchedule(input);

  const std::vector<absl::string_view> expected_sequence = {
      "p0",
      "ar-start",  // ar-start is async, should be scheduled as early as
                   // possible.
      "p1", "add0", "add1",
      "ag-start",  // ag-start is sync, so its scheduled right before its done.
      "ag-done", "add2",
      "ar-done",  // ar-done is async, should be scheduled as late as possible.
      "add3", "result"};

  ASSERT_EQ(expected_sequence.size(), result.size());
  for (int i = 0; i < result.size(); ++i) {
    EXPECT_EQ(expected_sequence[i], result.instructions()[i]->name());
  }
}

TEST_F(GpuHloScheduleTest, AsyncOps) {
  const char* hlo_text = R"(
  HloModule m

  op1 {
    p0 = f32[2,2] parameter(0)
    ROOT add = f32[2,2] add(p0, p0)
  }

  op2 {
    p0 = f32[2,2] parameter(0)
    ROOT add = f32[2,2] add(p0, p0)
  }

  ENTRY main {
    p0 = f32[2,2] parameter(0)
    // The `async-start` blocks should be moved up, and the `async-done` blocks
    // should be moved down.
    acc1_start = ((f32[2,2]), f32[2,2], s32[]) fusion-start(p0),
        kind=kLoop, calls=op1
    acc1_done = f32[2,2] fusion-done(acc1_start)
    acc2_start = ((f32[2,2]), f32[2,2], s32[]) fusion-start(p0),
        kind=kLoop, calls=op2
    acc2_done = f32[2,2] fusion-done(acc2_start)
    ROOT done = f32[2,2] add(acc1_done, acc2_done)
  })";

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::VerifiedHloModule> module,
      ParseAndReturnVerifiedModule(hlo_text, HloModuleConfig{}));
  SequentialHloOrdering order = BuildHloOrdering(module.get());

  std::vector<HloOpcode> opcodes;
  for (HloInstruction* instruction :
       order.SequentialOrder(*module->entry_computation())->instructions()) {
    opcodes.push_back(instruction->opcode());
  }
  EXPECT_THAT(opcodes,
              ElementsAre(HloOpcode::kParameter, HloOpcode::kAsyncStart,
                          HloOpcode::kAsyncStart, HloOpcode::kAsyncDone,
                          HloOpcode::kAsyncDone, HloOpcode::kAdd));
}

// An async pair costs the latency between its start and done, whatever it
// wraps: here a fusion, a fusion profiled only through the custom call inside
// it (like a dynamic slice fusion), and a call, on the parallel execution
// thread as compute_on produces them (CollectiveFusion's fusions wrapping
// collective kernels are the same shape). The profile only has entries for
// the wrapped fusion, the inner custom call and the called custom call, which
// is how device activity is attributed; the accuracy checker at ERROR
// strictness would fail the schedule if any pair, or the call's parameter,
// were reported as missing.
TEST_F(GpuHloScheduleTest, ProfilesAsyncPairsWrappingFusions) {
  const absl::string_view kHloString = R"(
  HloModule m

  fused_negate {
    p = f32[32] parameter(0)
    ROOT negate = f32[32] negate(p)
  }

  async_negate {
    p0 = f32[32] parameter(0)
    ROOT negate-fusion = f32[32] fusion(p0), kind=kLoop, calls=fused_negate
  }

  slicing_fusion {
    p0 = f32[4,32] parameter(0)
    i = s32[] parameter(1)
    zero = s32[] constant(0)
    slice = f32[1,32] dynamic-slice(p0, i, zero), dynamic_slice_sizes={1,32}
    ROOT inner = f32[1,32] custom-call(slice), custom_call_target="work"
  }

  async_slicing {
    p0 = f32[4,32] parameter(0)
    i = s32[] parameter(1)
    ROOT slicing = f32[1,32] fusion(p0, i), kind=kCustom, calls=slicing_fusion
  }

  called {
    p0 = f32[32] parameter(0)
    ROOT work = f32[32] custom-call(p0), custom_call_target="work"
  }

  async_call {
    p0 = f32[32] parameter(0)
    ROOT call = f32[32] call(p0), to_apply=called
  }

  ENTRY e {
    p0 = f32[32] parameter(0)
    p1 = f32[4,32] parameter(1)
    i = s32[] parameter(2)
    negate-start = ((f32[32]), f32[32]) async-start(p0), calls=async_negate,
      async_execution_thread="parallel"
    negate-done = f32[32] async-done(negate-start)
    slice-start = ((f32[4,32], s32[]), f32[1,32]) async-start(p1, i),
      calls=async_slicing, async_execution_thread="parallel"
    slice-done = f32[1,32] async-done(slice-start)
    call-start = ((f32[32]), f32[32]) async-start(p0), calls=async_call,
      async_execution_thread="parallel"
    call-done = f32[32] async-done(call-start)
    ROOT t = (f32[32], f32[1,32], f32[32]) tuple(negate-done, slice-done, call-done)
  })";

  const absl::string_view kProfile = R"pb(
    costs { name: "negate-fusion" cost_us: 50.0 }
    costs { name: "inner" cost_us: 60.0 }
    costs { name: "work" cost_us: 70.0 }
  )pb";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.fdo_profile = kProfile;
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(kHloString, GetModuleConfig(test_config)));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_pgle_accuracy_checker(
          DebugOptions::PGLE_STRICTNESS_LEVEL_ERROR);
  ASSERT_OK(ScheduleGpuModule(module.get()).status());
}

// Work inside an async call that the profile does not cover is a missing
// profile entry, which the accuracy checker at ERROR strictness rejects, even
// though it does not visit the called computation itself. (The complementary
// case, a fully profiled call, is in ProfilesAsyncPairsWrappingFusions.)
TEST_F(GpuHloScheduleTest, ReportsUnprofiledWorkInsideAsyncCalls) {
  const absl::string_view kHloString = R"(
  HloModule m

  slicing_fusion {
    p0 = f32[4,32] parameter(0)
    i = s32[] parameter(1)
    zero = s32[] constant(0)
    slice = f32[1,32] dynamic-slice(p0, i, zero), dynamic_slice_sizes={1,32}
    ROOT inner = f32[1,32] custom-call(slice), custom_call_target="work"
  }

  async_slicing {
    p0 = f32[4,32] parameter(0)
    i = s32[] parameter(1)
    ROOT slicing = f32[1,32] fusion(p0, i), kind=kCustom, calls=slicing_fusion
  }

  called {
    p0 = f32[32] parameter(0)
    ROOT work = f32[32] custom-call(p0), custom_call_target="work"
  }

  async_call {
    p0 = f32[32] parameter(0)
    ROOT call = f32[32] call(p0), to_apply=called
  }

  ENTRY e {
    p0 = f32[32] parameter(0)
    neg = f32[32] negate(p0)
    call-start = ((f32[32]), f32[32]) async-start(neg), calls=async_call,
      async_execution_thread="parallel"
    ROOT call-done = f32[32] async-done(call-start)
  })";

  // `work` is not in the profile and is reported missing.
  const absl::string_view kProfile = R"pb(
    costs { name: "neg" cost_us: 5.0 }
  )pb";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.fdo_profile = kProfile;
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(kHloString, GetModuleConfig(test_config)));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_pgle_accuracy_checker(
          DebugOptions::PGLE_STRICTNESS_LEVEL_ERROR);
  EXPECT_THAT(ScheduleGpuModule(module.get()).status(),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     ::testing::HasSubstr("1 missing")));
}

namespace {

struct SchedulerCost {
  double us;
  std::string source;
};

// Returns the scheduler cost estimate recorded on `instr`, if any.
std::optional<SchedulerCost> SchedulerCostEstimate(
    const HloInstruction* instr) {
  const OpMetadata& metadata = instr->metadata();
  if (metadata.scheduler_cost_source().empty()) {
    return std::nullopt;
  }
  return SchedulerCost{metadata.scheduler_cost_us(),
                       metadata.scheduler_cost_source()};
}

// Returns the scheduler cost estimate recorded on the instruction `name` of
// `computation`, which must have one.
SchedulerCost SchedulerCostEstimateOf(HloComputation* computation,
                                      absl::string_view name) {
  std::optional<SchedulerCost> cost =
      SchedulerCostEstimate(computation->GetInstructionWithName(name));
  CHECK(cost.has_value()) << "No scheduler cost estimate for " << name;
  return *cost;
}

}  // namespace

TEST_F(GpuHloScheduleTest, RecordsSchedulerCostEstimatesWithProvenance) {
  const absl::string_view kHloString = R"(
  HloModule m

  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[32] parameter(0)
    p1 = f32[32,32] parameter(1)
    p2 = f32[32,32] parameter(2)
    p3 = f32[32] parameter(3)

    dot0 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    dot1 = f32[32,32]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    add0 = f32[32,32] add(dot0, dot1)

    ar-start = f32[32] all-reduce-start(p0), to_apply=apply_op
    ar-done = f32[32] all-reduce-done(ar-start)

    ar-start1 = f32[32] all-reduce-start(p3), to_apply=apply_op
    ar-done1 = f32[32] all-reduce-done(ar-start1)

    ROOT t = (f32[32],f32[32],f32[32,32]) tuple(ar-done, ar-done1, add0)
  })";

  // `dot1` and `ar-start1` are deliberately missing from the profile.
  const absl::string_view kProfile = R"pb(
    costs { name: "dot0" cost_us: 100.0 }
    costs { name: "add0" cost_us: 10.0 }
    costs { name: "ar-start" cost_us: 1000.0 }
  )pb";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.fdo_profile = kProfile;
  test_config.collect_cost_model_stats = true;
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(kHloString, GetModuleConfig(test_config)));
  ASSERT_OK(ScheduleGpuModule(module.get()).status());

  HloComputation* entry = module->entry_computation();
  auto estimate = [&](absl::string_view name) {
    return SchedulerCostEstimateOf(entry, name);
  };

  // Profiled instructions carry the profile value and the PGLE source.
  EXPECT_EQ(estimate("dot0").source, ProfileGuidedLatencyEstimator::kName);
  EXPECT_DOUBLE_EQ(estimate("dot0").us, 100.0);
  EXPECT_EQ(estimate("add0").source, ProfileGuidedLatencyEstimator::kName);
  EXPECT_DOUBLE_EQ(estimate("add0").us, 10.0);

  // For an async pair, the profiled cost is the start->done latency and is
  // recorded on both instructions.
  EXPECT_EQ(estimate("ar-start").source, ProfileGuidedLatencyEstimator::kName);
  EXPECT_DOUBLE_EQ(estimate("ar-start").us, 1000.0);
  EXPECT_EQ(estimate("ar-done").source, ProfileGuidedLatencyEstimator::kName);
  EXPECT_DOUBLE_EQ(estimate("ar-done").us, 1000.0);

  // Instructions missing from the profile are attributed to the fallback
  // estimator and get a value from it.
  EXPECT_EQ(estimate("dot1").source, ApproximateLatencyEstimator::kName);
  EXPECT_GT(estimate("dot1").us, 0.0);
  EXPECT_EQ(estimate("ar-start1").source, ApproximateLatencyEstimator::kName);
  EXPECT_EQ(estimate("ar-start1").us, estimate("ar-done1").us);

  // The scheduler accounts for the cost of every instruction, so every one
  // gets an estimate, except no-ops that cost nothing: here, the parameters.
  for (const HloInstruction* instr : entry->instructions()) {
    EXPECT_EQ(SchedulerCostEstimate(instr).has_value(),
              instr->opcode() != HloOpcode::kParameter)
        << instr->name();
  }

  // Recording must not change any fingerprint: neither the one taken before
  // LHS, which is used to look up PGLE profiles, nor the module fingerprint,
  // since metadata is not part of it.
  test_config.collect_cost_model_stats = false;
  ASSERT_OK_AND_ASSIGN(
      auto reference,
      ParseAndReturnVerifiedModule(kHloString, GetModuleConfig(test_config)));
  ASSERT_OK(ScheduleGpuModule(reference.get()).status());
  EXPECT_FALSE(
      SchedulerCostEstimate(
          reference->entry_computation()->GetInstructionWithName("dot0"))
          .has_value());
  EXPECT_EQ(ValidFingerprint(module.get()), ValidFingerprint(reference.get()));
  EXPECT_EQ(module->GetFingerprint128(), reference->GetFingerprint128());
}

TEST_F(GpuHloScheduleTest,
       RecordsSchedulerCostEstimateSourcesOfDelegatingEstimators) {
  // The SOL estimator models collective latencies itself but delegates the
  // cost of instructions it has no model for to the GPU estimator it wraps.
  const absl::string_view kHloString = R"(
  HloModule m

  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[32] parameter(0)
    p1 = f32[32,32] parameter(1)
    p2 = f32[32,32] parameter(2)
    add0 = f32[32,32] add(p1, p2)
    ar-start = f32[32] all-reduce-start(p0), to_apply=apply_op
    ar-done = f32[32] all-reduce-done(ar-start)
    ROOT t = (f32[32],f32[32,32]) tuple(ar-done, add0)
  })";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.enable_sol_latency_estimator = true;
  test_config.collect_cost_model_stats = true;
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(kHloString, GetModuleConfig(test_config)));
  // The SOL model has parameters only for some GPUs, and delegates collectives
  // to the wrapped estimator on others: schedule for one it models.
  ASSERT_OK(
      ScheduleGpuModule(module.get(), TestGpuDeviceInfo::B200SXMDeviceInfo())
          .status());

  HloComputation* entry = module->entry_computation();
  auto estimate = [&](absl::string_view name) {
    return SchedulerCostEstimateOf(entry, name);
  };
  EXPECT_EQ(estimate("ar-start").source, SolLatencyEstimator::kName);
  EXPECT_EQ(estimate("ar-done").source, SolLatencyEstimator::kName);
  // An unfused elementwise op has no SOL model.
  EXPECT_EQ(estimate("add0").source, ApproximateLatencyEstimator::kName);
}

TEST_F(GpuHloScheduleTest, RecordsSchedulerCostEstimatesForSendRecvPairs) {
  // The profiled latency of a send/recv pair is looked up like that of an
  // async pair, and is recorded on both instructions of the pair.
  const absl::string_view kHloString = R"(
  HloModule m

  ENTRY entry {
    p0 = f32[16,64,256]{2,1,0} parameter(0)
    after-all.1 = token[] after-all()
    send.7.0 = (f32[16,64,256]{2,1,0}, u32[], token[]) send(p0, after-all.1), channel_id=1, frontend_attributes={_xla_send_recv_source_target_pairs="{{0,1}}"}
    send-done.7.0 = token[] send-done(send.7.0), channel_id=1
    recv.7.0 = (f32[16,64,256]{2,1,0}, u32[], token[]) recv(after-all.1), channel_id=1, frontend_attributes={_xla_send_recv_source_target_pairs="{{0,1}}"}
    recv-done.7.0 = (f32[16,64,256]{2,1,0}, token[]) recv-done(recv.7.0), channel_id=1
    ROOT recv-data = f32[16,64,256]{2,1,0} get-tuple-element(recv-done.7.0), index=0
  })";
  const absl::string_view kProfile = R"pb(
    costs { name: "send.7.0" cost_us: 110.0 }
    costs { name: "recv.7.0" cost_us: 100.0 }
  )pb";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.fdo_profile = kProfile;
  test_config.collect_cost_model_stats = true;
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(kHloString, GetModuleConfig(test_config)));
  ASSERT_OK(ScheduleGpuModule(module.get()).status());

  HloComputation* entry = module->entry_computation();
  for (const auto& [name, us] :
       std::vector<std::pair<std::string, double>>{{"send.7.0", 110.0},
                                                   {"send-done.7.0", 110.0},
                                                   {"recv.7.0", 100.0},
                                                   {"recv-done.7.0", 100.0}}) {
    std::optional<SchedulerCost> cost =
        SchedulerCostEstimate(entry->GetInstructionWithName(name));
    ASSERT_TRUE(cost.has_value()) << name;
    EXPECT_EQ(cost->source, ProfileGuidedLatencyEstimator::kName) << name;
    EXPECT_DOUBLE_EQ(cost->us, us) << name;
  }
}

TEST_F(GpuHloScheduleTest, RecordsSchedulerCostEstimatesOfTheRightPair) {
  // send.7.0 has two send-done successors: its own and, through a control
  // dependency, that of another send. Each start and done must get the latency
  // of its own pair.
  const absl::string_view kHloString = R"(
  HloModule m

  ENTRY entry {
    p0 = f32[16,64,256]{2,1,0} parameter(0)
    after-all.1 = token[] after-all()
    send.7.0 = (f32[16,64,256]{2,1,0}, u32[], token[]) send(p0, after-all.1), channel_id=1, frontend_attributes={_xla_send_recv_source_target_pairs="{{0,1}}"}
    send-done.7.0 = token[] send-done(send.7.0), channel_id=1
    send.8.0 = (f32[16,64,256]{2,1,0}, u32[], token[]) send(p0, after-all.1), channel_id=2, frontend_attributes={_xla_send_recv_source_target_pairs="{{0,1}}"}
    send-done.8.0 = token[] send-done(send.8.0), channel_id=2, control-predecessors={send.7.0}
    ROOT t = (token[], token[]) tuple(send-done.7.0, send-done.8.0)
  })";
  const absl::string_view kProfile = R"pb(
    costs { name: "send.7.0" cost_us: 110.0 }
    costs { name: "send.8.0" cost_us: 50.0 }
  )pb";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.fdo_profile = kProfile;
  test_config.collect_cost_model_stats = true;
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(kHloString, GetModuleConfig(test_config)));
  ASSERT_OK(ScheduleGpuModule(module.get()).status());

  HloComputation* entry = module->entry_computation();
  EXPECT_DOUBLE_EQ(SchedulerCostEstimateOf(entry, "send.7.0").us, 110.0);
  EXPECT_DOUBLE_EQ(SchedulerCostEstimateOf(entry, "send-done.7.0").us, 110.0);
  EXPECT_DOUBLE_EQ(SchedulerCostEstimateOf(entry, "send.8.0").us, 50.0);
  EXPECT_DOUBLE_EQ(SchedulerCostEstimateOf(entry, "send-done.8.0").us, 50.0);
}

TEST_F(GpuHloScheduleTest,
       RecordsSchedulerCostEstimatesOfAsyncOpsStartedInAnotherComputation) {
  // Similar to FindStartPipelinedWhileLoopTest: make sure cost recording does
  // not get confused and mis-attribute costs when start/done are in different
  // computations.
  constexpr absl::string_view kHloString = R"(
  HloModule m

  while_cond {
    p = (s32[], (f32[8], f32[16]), f32[16]) parameter(0)
    i = s32[] get-tuple-element(p), index=0
    ub = s32[] constant(4)
    ROOT lt = pred[] compare(i, ub), direction=LT
  }

  while_body {
    p = (s32[], (f32[8], f32[16]), f32[16]) parameter(0)
    i = s32[] get-tuple-element(p), index=0
    ag-in-flight = (f32[8], f32[16]) get-tuple-element(p), index=1
    acc = f32[16] get-tuple-element(p), index=2
    ag-done = f32[16] all-gather-done(ag-in-flight)
    acc1 = f32[16] add(acc, ag-done)
    one = s32[] constant(1)
    i1 = s32[] add(i, one)
    x = f32[8] slice(acc1), slice={[0:8]}
    nx = f32[8] negate(x)
    ag-start = (f32[8], f32[16]) all-gather-start(nx), dimensions={0},
      replica_groups={{0,1}}
    ROOT t = (s32[], (f32[8], f32[16]), f32[16]) tuple(i1, ag-start, acc1)
  }

  ENTRY e {
    p0 = f32[8] parameter(0)
    p1 = f32[16] parameter(1)
    zero = s32[] constant(0)
    init-ag = (f32[8], f32[16]) all-gather-start(p0), dimensions={0},
      replica_groups={{0,1}}
    init = (s32[], (f32[8], f32[16]), f32[16]) tuple(zero, init-ag, p1)
    w = (s32[], (f32[8], f32[16]), f32[16]) while(init),
      condition=while_cond, body=while_body
    last = (f32[8], f32[16]) get-tuple-element(w), index=1
    final-done = f32[16] all-gather-done(last)
    final-acc = f32[16] get-tuple-element(w), index=2
    ROOT out = f32[16] add(final-done, final-acc)
  })";
  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.collect_cost_model_stats = true;
  HloModuleConfig config = GetModuleConfig(test_config);
  config.set_replica_count(2);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kHloString, config));
  ASSERT_OK(ScheduleGpuModule(module.get()).status());
  // Cost-recording should not attach costs to the get-tuple-element ops
  // just because they are the closest approximation to an async-start within
  // the same computation as the async-done.
  EXPECT_FALSE(
      SchedulerCostEstimate(module->GetComputationWithName("while_body")
                                ->GetInstructionWithName("ag-in-flight"))
          .has_value());
  EXPECT_FALSE(SchedulerCostEstimate(
                   module->entry_computation()->GetInstructionWithName("last"))
                   .has_value());
}

TEST_F(GpuHloScheduleTest,
       RecordsSchedulerCostEstimatesForSynchronousCollectives) {
  // The async tracker does not schedule a synchronous collective as an async
  // pair, but the estimators still put its latency on the start->done edge.
  // The scheduler only schedules computations with async ops: `ar1` is one.
  const absl::string_view kHloString = R"(
  HloModule m

  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[32] parameter(0)
    p1 = f32[32] parameter(1)
    ar-start = f32[32] all-reduce-start(p0), to_apply=apply_op,
      backend_config={"collective_backend_config":{"is_sync":true}}
    ar-done = f32[32] all-reduce-done(ar-start)
    ar1-start = f32[32] all-reduce-start(p1), to_apply=apply_op
    ar1-done = f32[32] all-reduce-done(ar1-start)
    ROOT t = (f32[32], f32[32]) tuple(ar-done, ar1-done)
  })";
  const absl::string_view kProfile = R"pb(
    costs { name: "ar-start" cost_us: 1000.0 }
    costs { name: "ar1-start" cost_us: 500.0 }
  )pb";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.fdo_profile = kProfile;
  test_config.collect_cost_model_stats = true;
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(kHloString, GetModuleConfig(test_config)));
  ASSERT_OK(ScheduleGpuModule(module.get()).status());

  HloComputation* entry = module->entry_computation();
  for (auto [name, us] :
       {std::pair<absl::string_view, double>{"ar-start", 1000.0},
        {"ar-done", 1000.0},
        {"ar1-start", 500.0},
        {"ar1-done", 500.0}}) {
    const SchedulerCost cost = SchedulerCostEstimateOf(entry, name);
    EXPECT_EQ(cost.source, ProfileGuidedLatencyEstimator::kName) << name;
    EXPECT_DOUBLE_EQ(cost.us, us) << name;
  }
}

TEST_F(GpuHloScheduleTest,
       RecordsSchedulerCostEstimatesForSynchronousTritonCollectiveFusions) {
  // SOL puts the cost of a synchronous Triton collective fusion, which blocks
  // compute, in the cost of its start rather than on the start->done edge.
  // The scheduler only schedules computations with async ops: `ar1` is one.
  const absl::string_view kHloString = R"(
  HloModule m, num_partitions=8

  add {
    p0 = f32[] parameter(0)
    p1 = f32[] parameter(1)
    ROOT r = f32[] add(p0, p1)
  }

  triton_collective_computation {
    param_0 = f32[32768] parameter(0)
    ROOT all-reduce = f32[32768] all-reduce(param_0),
        replica_groups={{0,1,2,3,4,5,6,7}}, to_apply=add
  }

  async_computation {
    param_0 = f32[32768] parameter(0)
    ROOT custom-fusion = f32[32768] fusion(param_0),
        kind=kCustom, calls=triton_collective_computation,
        backend_config={"fusion_backend_config":{"kind":"__triton_collective"}}
  }

  ENTRY e {
    p = f32[32768] parameter(0)
    p1 = f32[32] parameter(1)
    ar-start = ((f32[32768]), f32[32768]) async-start(p),
        calls=async_computation,
        backend_config={"collective_backend_config":{"is_sync":true}}
    ar-done = f32[32768] async-done(ar-start)
    ar1-start = f32[32] all-reduce-start(p1), to_apply=add
    ar1-done = f32[32] all-reduce-done(ar1-start)
    ROOT t = (f32[32768], f32[32]) tuple(ar-done, ar1-done)
  })";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.enable_sol_latency_estimator = true;
  test_config.collect_cost_model_stats = true;
  HloModuleConfig config = GetModuleConfig(test_config);
  config.set_num_partitions(8);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kHloString, config));
  ASSERT_OK(
      ScheduleGpuModule(module.get(), TestGpuDeviceInfo::B200SXMDeviceInfo())
          .status());

  // The start, the done and the fusion that the profiler attributes the
  // collective to all get the start's cost, not the edge's (1 cycle).
  HloComputation* entry = module->entry_computation();
  const SchedulerCost start = SchedulerCostEstimateOf(entry, "ar-start");
  EXPECT_EQ(start.source, SolLatencyEstimator::kName);
  EXPECT_GT(start.us, 1.0);
  for (const HloInstruction* instr : {entry->GetInstructionWithName("ar-done"),
                                      entry->GetInstructionWithName("ar-start")
                                          ->async_wrapped_instruction()}) {
    std::optional<SchedulerCost> cost = SchedulerCostEstimate(instr);
    ASSERT_TRUE(cost.has_value()) << instr->name();
    EXPECT_EQ(cost->source, start.source) << instr->name();
    EXPECT_EQ(cost->us, start.us) << instr->name();
  }
}

TEST_F(GpuHloScheduleTest, RecordsSchedulerCostEstimateSourcesOfAsyncCalls) {
  // PGLE costs an async call missing from the profile as the sum of the costs
  // of the instructions that it calls, from the profile or its fallback: the
  // estimate comes from PGLE and from the estimators it asked.
  const absl::string_view kHloString = R"(
  HloModule m

  called_mixed {
    p0 = f32[32] parameter(0)
    w0 = f32[32] custom-call(p0), custom_call_target="work"
    ROOT w1 = f32[32] custom-call(w0), custom_call_target="work"
  }

  async_mixed {
    p0 = f32[32] parameter(0)
    ROOT call_mixed = f32[32] call(p0), to_apply=called_mixed
  }

  called_missing {
    p0 = f32[32] parameter(0)
    ROOT w2 = f32[32] custom-call(p0), custom_call_target="work"
  }

  async_missing {
    p0 = f32[32] parameter(0)
    ROOT call_missing = f32[32] call(p0), to_apply=called_missing
  }

  called_profiled {
    p0 = f32[32] parameter(0)
    ROOT w3 = f32[32] custom-call(p0), custom_call_target="work"
  }

  async_profiled {
    p0 = f32[32] parameter(0)
    ROOT call_profiled = f32[32] call(p0), to_apply=called_profiled
  }

  ENTRY e {
    p0 = f32[32] parameter(0)
    neg = f32[32] negate(p0)
    mixed-start = ((f32[32]), f32[32]) async-start(neg), calls=async_mixed,
      async_execution_thread="parallel"
    mixed-done = f32[32] async-done(mixed-start)
    missing-start = ((f32[32]), f32[32]) async-start(mixed-done),
      calls=async_missing, async_execution_thread="parallel"
    missing-done = f32[32] async-done(missing-start)
    profiled-start = ((f32[32]), f32[32]) async-start(missing-done),
      calls=async_profiled, async_execution_thread="parallel"
    ROOT profiled-done = f32[32] async-done(profiled-start)
  })";
  // `w1` and `w2` are missing from the profile.
  const absl::string_view kProfile = R"pb(
    costs { name: "neg" cost_us: 5.0 }
    costs { name: "w0" cost_us: 7.0 }
    costs { name: "w3" cost_us: 9.0 }
  )pb";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.fdo_profile = kProfile;
  test_config.collect_cost_model_stats = true;
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(kHloString, GetModuleConfig(test_config)));
  ASSERT_OK(ScheduleGpuModule(module.get()).status());

  HloComputation* entry = module->entry_computation();
  const std::string mixed =
      absl::StrCat(ProfileGuidedLatencyEstimator::kName, "+",
                   ApproximateLatencyEstimator::kName);
  for (absl::string_view name : {"mixed-start", "mixed-done"}) {
    const SchedulerCost cost = SchedulerCostEstimateOf(entry, name);
    EXPECT_EQ(cost.source, mixed) << name;
    EXPECT_GT(cost.us, 7.0) << name;
  }
  // PGLE combined the costs, even if they all came from its fallback.
  for (absl::string_view name : {"missing-start", "missing-done"}) {
    EXPECT_EQ(SchedulerCostEstimateOf(entry, name).source, mixed) << name;
  }
  // PGLE also asked its fallback for the cost of the called computation's
  // parameter, but that cost nothing, so it contributed nothing.
  for (absl::string_view name : {"profiled-start", "profiled-done"}) {
    const SchedulerCost cost = SchedulerCostEstimateOf(entry, name);
    EXPECT_EQ(cost.source, ProfileGuidedLatencyEstimator::kName) << name;
    EXPECT_DOUBLE_EQ(cost.us, 9.0) << name;
  }
}

TEST_F(GpuHloScheduleTest, MetadataIgnoredInFingerprint) {
  absl::string_view hlo = R"(
HloModule test

FileNames
1 "$0"

FunctionNames
1 "<module>"

FileLocations
1 {file_name_id=1 function_name_id=1 line=1 end_line=2 column=0 end_column=1}

StackFrames
1 {file_location_id=1 parent_frame_id=1}

fused_computation {
  param_0 = f32[1024,1024]{1,0} parameter(0)
  ROOT exponential.1 = f32[1024,1024]{1,0} exponential(param_0), metadata={stack_frame_id=1}
}

ENTRY e {
  p = f32[1024,1024]{1,0} parameter(0)
  ROOT wrapped_exp = f32[1024,1024]{1,0} fusion(p), kind=kLoop, calls=fused_computation
})";
  ASSERT_OK_AND_ASSIGN(auto mod1, ParseAndReturnVerifiedModule(
                                      absl::Substitute(hlo, "filename1.py")));
  ASSERT_OK_AND_ASSIGN(auto mod2, ParseAndReturnVerifiedModule(
                                      absl::Substitute(hlo, "filename2.py")));
  CHECK_OK(ScheduleGpuModule(mod1.get()).status());
  CHECK_OK(ScheduleGpuModule(mod2.get()).status());
  const std::optional<std::string> fp1 = ValidFingerprint(mod1.get());
  const std::optional<std::string> fp2 = ValidFingerprint(mod2.get());
  EXPECT_TRUE(fp1.has_value());
  EXPECT_TRUE(fp2.has_value());
  EXPECT_EQ(*fp1, *fp2);
}

// This test verifies that the latency hiding scheduler overlaps host memory
// offloading (copy-start/copy-done) with computation.
TEST_P(GpuHloScheduleParameterizedTest, CopyStartDoneScheduled) {
  constexpr absl::string_view kHloCopyStartDone = R"(
    HloModule offloading
      ENTRY main {
      param.0 = f32[512,1024]{1,0} parameter(0)
      tanh.14 = f32[512,1024]{1,0} tanh(param.0)
      copy-start.1 = (f32[512,1024]{1,0:S(5)}, f32[512,1024]{1,0}, u32[]) copy-start(param.0)
      copy-done.1 = f32[512,1024]{1,0:S(5)} copy-done(copy-start.1)
      copy-start.3 = (f32[512,1024]{1,0}, f32[512,1024]{1,0:S(5)}, u32[]) copy-start(copy-done.1)
      copy-done.3 = f32[512,1024]{1,0} copy-done(copy-start.3)
      ROOT add.0 = f32[512,1024]{1,0} add(copy-done.3, tanh.14)
  })";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  test_config.enable_sol_latency_estimator = std::get<1>(GetParam());
  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(kHloCopyStartDone,
                                                GetModuleConfig(test_config)));
  CHECK_OK(ScheduleGpuModule(module.get()).status());
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
// CHECK: ENTRY
// CHECK: copy-start.3 = (f32[512,1024]{1,0}, f32[512,1024]{1,0:S(5)}, u32[]) copy-start
// CHECK: tanh.14 = f32[512,1024]{1,0} tanh
// CHECK: copy-done.3 = f32[512,1024]{1,0} copy-done
)"));
}

// This test verifies that the GPU scheduler doesn't count CPU memory usage
// in the GPU peak memory usage.
TEST_F(GpuHloScheduleTest, DiscountCPUMemoryFromGPUPeakMemoryUsage) {
  constexpr absl::string_view kPeakMemoryUsageWithCpuOffload = R"(
  HloModule offloading, input_output_alias= { {0}: (1, {}, must-alias) }

  ENTRY main {
    param.0 = f32[1024]{0:S(5)} parameter(0)
    param.1 = f32[1024]{0} parameter(1)
    copy-start.h2d = (f32[1024]{0}, f32[1024]{0:S(5)}, u32[]) copy-start(param.0)
    copy-done.h2d = f32[1024]{0} copy-done(copy-start.h2d)
    copy-start.d2h = (f32[1024]{0:S(5)}, f32[1024]{0}, u32[]) copy-start(param.1)
    copy-done.d2h = f32[1024]{0:S(5)} copy-done(copy-start.d2h)
    ROOT t = (f32[1024]{0}, f32[1024]{0:S(5)}) tuple(copy-done.h2d, copy-done.d2h)
  })";

  ASSERT_OK_AND_ASSIGN(
      auto module, ParseAndReturnVerifiedModule(kPeakMemoryUsageWithCpuOffload,
                                                GetModuleConfig({})));
  ASSERT_OK_AND_ASSIGN(auto metadata, ScheduleGpuModule(module.get()));
  // Expected size = 4096 (buffer size) + 24 (tuple size) + 4 (prefetch index)
  EXPECT_LT(metadata.peak_memory_usage, 4200);

  // Let's verify that we store one parameter on the CPU first before loading
  // another parameter from the CPU to minimize peak memory usage.
  EXPECT_TRUE(*RunFileCheck(module->ToString(), R"(
// CHECK: ENTRY
// CHECK: copy-start.d2h = (f32[1024]{0:S(5)}, f32[1024]{0}, u32[]) copy-start
// CHECK: copy-done.d2h = f32[1024]{0:S(5)} copy-done
// CHECK: copy-start.h2d = (f32[1024]{0}, f32[1024]{0:S(5)}, u32[]) copy-start
// CHECK: copy-done.h2d = f32[1024]{0} copy-done
)"));
}

TEST_F(GpuHloScheduleTest, ReturnsValidScheduleMetadata) {
  constexpr absl::string_view kHloText = R"(
    HloModule m

    ENTRY ar {
      p0 = f32[32,32] parameter(0)
      p1 = f32[32,32] parameter(1)

      ROOT _ = f32[32,32]{1,0} custom-call(p0, p1),
        custom_call_target="__cublas$gemm"
    })";
  HloModuleConfig module_config;
  constexpr uint64_t kMemoryLimitLarge = 22000;
  module_config.set_device_memory_size(kMemoryLimitLarge);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kHloText, module_config));
  ASSERT_OK_AND_ASSIGN(auto metadata, ScheduleGpuModule(module.get()));
  EXPECT_GT(metadata.scheduler_mem_limit, 0);
  EXPECT_EQ(metadata.peak_memory_usage, 12288);  // 3*32*32 * 4 bytes
}

// This test verifies that the scheduling logs an error if the size of
// input/output arguments exceeds the base limit.
TEST_F(GpuHloScheduleTest, LogAnErrorWhenArgumentSizeExceedsMemoryLimit) {
  constexpr absl::string_view kHloText = R"(
    HloModule m

    ENTRY ar {
      p0 = f32[32,32] parameter(0)
      p1 = f32[32,32] parameter(1)

      ROOT _ = f32[32,32]{1,0} custom-call(p0, p1),
        custom_call_target="__cublas$gemm"
    })";
  HloModuleConfig module_config;
  constexpr uint64_t kMemoryLimitSmall = 1;
  module_config.set_device_memory_size(kMemoryLimitSmall);
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kHloText, module_config));

  absl::ScopedMockLog mock_log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(mock_log,
              Log(absl::LogSeverity::kError, _,
                  EndsWith("This indicates an error in the calculation!")))
      .Times(1);
  mock_log.StartCapturingLogs();
  ASSERT_OK_AND_ASSIGN(auto metadata, ScheduleGpuModule(module.get()));
  EXPECT_EQ(metadata.scheduler_mem_limit, 0);
  EXPECT_EQ(metadata.peak_memory_usage, 12288);  // 3*32*32 * 4 bytes
}

TEST_F(GpuHloScheduleTest,
       ExplicitDisableLatencyHidingSchedulerOverridesSolEstimator) {
  const char* hlo_text = R"(
  HloModule AsyncAR
  apply_op {
    x = f32[] parameter(0)
    y = f32[] parameter(1)
    ROOT apply_op = f32[] add(x, y)
  }

  ENTRY ar {
    p0 = f32[16] parameter(0)
    p1 = f32[16, 16] parameter(1)
    p2 = f32[16, 16] parameter(2)

    dot0 = f32[16,16]{1,0} custom-call(p1, p2), custom_call_target="__cublas$gemm"
    ar-start = f32[16] all-reduce-start(p0), to_apply=apply_op
    ar-done = f32[16] all-reduce-done(ar-start)

    ROOT t = (f32[16], f32[16,16]) tuple(ar-done, dot0)
  })";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = false;
  test_config.enable_sol_latency_estimator = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(hlo_text, GetModuleConfig(test_config)));

  const se::DeviceDescription& gpu_device_info =
      backend().default_stream_executor()->GetDeviceDescription();
  // SolLatencyEstimator may be supported on this device, but explicit
  // flag=false must disable LHS.
  EXPECT_FALSE(IsLHSEnabled(*module, "", gpu_device_info));
}

TEST_F(GpuHloScheduleTest, SchedulingAnnotationsKeepMosaicGpuV2) {
  constexpr absl::string_view kHloText = R"(
  HloModule m

  ENTRY main {
    p0 = bf16[2,2048,4,128] parameter(0)
    p1 = bf16[2,16384,4,128] parameter(1)

    ag-start = (bf16[2,2048,4,128], bf16[2,16384,4,128]) all-gather-start(p0),
      dimensions={1},
      frontend_attributes={_scheduling_group_id="0"}
    ag-done = bf16[2,16384,4,128] all-gather-done(ag-start),
      frontend_attributes={_scheduling_group_id="0"}

    mosaic = bf16[2,16384,4,128] custom-call(p1),
      custom_call_target="mosaic_gpu_v2",
      frontend_attributes={_scheduling_group_id="0"}
    other = bf16[2,16384,4,128] custom-call(p1),
      custom_call_target="other_custom_call",
      frontend_attributes={_scheduling_group_id="0"}

    ROOT result = (bf16[2,16384,4,128], bf16[2,16384,4,128], bf16[2,16384,4,128])
      tuple(ag-done, mosaic, other)
  })";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kHloText, GetModuleConfig(test_config)));
  SequentialHloOrdering order = BuildHloOrdering(module.get());

  HloComputation* entry = module->entry_computation();
  const HloInstruction* ag_start = entry->GetInstructionWithName("ag-start");
  const HloInstruction* ag_done = entry->GetInstructionWithName("ag-done");
  const HloInstruction* mosaic = entry->GetInstructionWithName("mosaic");
  const HloInstruction* other = entry->GetInstructionWithName("other");

  EXPECT_TRUE(mosaic->has_frontend_attribute("_scheduling_group_id"));
  EXPECT_FALSE(other->has_frontend_attribute("_scheduling_group_id"));
  EXPECT_TRUE(order.ExecutesBefore(ag_start, mosaic));
  EXPECT_TRUE(order.ExecutesBefore(mosaic, ag_done));
}

TEST_F(GpuHloScheduleTest, SchedulingAnnotationsKeepRaggedDotTritonFusion) {
  constexpr absl::string_view kHloText = R"(
  HloModule m

  ragged_dot_computation {
    lhs = bf16[64,9] parameter(0)
    rhs = bf16[2,9,8] parameter(1)
    gs = s64[2] parameter(2)
    ROOT rd = bf16[64,8] ragged-dot(lhs, rhs, gs),
      lhs_contracting_dims={1}, rhs_contracting_dims={1},
      lhs_ragged_dims={0}, rhs_group_dims={0}
  }

  exp_computation {
    p = bf16[64,9] parameter(0)
    ROOT e = bf16[64,9] exponential(p)
  }

  ENTRY main {
    p0 = bf16[2,2048,4,128] parameter(0)
    lhs = bf16[64,9] parameter(1)
    rhs = bf16[2,9,8] parameter(2)
    gs = s64[2] parameter(3)

    ag-start = (bf16[2,2048,4,128], bf16[2,16384,4,128]) all-gather-start(p0),
      dimensions={1},
      frontend_attributes={_scheduling_group_id="0"}
    ag-done = bf16[2,16384,4,128] all-gather-done(ag-start),
      frontend_attributes={_scheduling_group_id="0"}

    ragged = bf16[64,8] fusion(lhs, rhs, gs), kind=kCustom,
      calls=ragged_dot_computation,
      frontend_attributes={_scheduling_group_id="0"},
      backend_config={"fusion_backend_config":{"kind":"__triton"}}
    generic = bf16[64,9] fusion(lhs), kind=kCustom, calls=exp_computation,
      frontend_attributes={_scheduling_group_id="0"},
      backend_config={"fusion_backend_config":{"kind":"__triton"}}

    ROOT result = (bf16[2,16384,4,128], bf16[64,8], bf16[64,9])
      tuple(ag-done, ragged, generic)
  })";

  TestConfig test_config;
  test_config.enable_latency_hiding_scheduler = true;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kHloText, GetModuleConfig(test_config)));
  SequentialHloOrdering order = BuildHloOrdering(module.get());

  HloComputation* entry = module->entry_computation();
  const HloInstruction* ag_start = entry->GetInstructionWithName("ag-start");
  const HloInstruction* ag_done = entry->GetInstructionWithName("ag-done");
  const HloInstruction* ragged = entry->GetInstructionWithName("ragged");
  const HloInstruction* generic = entry->GetInstructionWithName("generic");

  // A ragged-dot XTile fusion is a matmul and keeps its annotation, like a
  // Triton GEMM fusion. Other generic Triton fusions do not.
  EXPECT_TRUE(ragged->has_frontend_attribute("_scheduling_group_id"));
  EXPECT_FALSE(generic->has_frontend_attribute("_scheduling_group_id"));
  EXPECT_TRUE(order.ExecutesBefore(ag_start, ragged));
  EXPECT_TRUE(order.ExecutesBefore(ragged, ag_done));
}

INSTANTIATE_TEST_SUITE_P(GpuHloScheduleParameterizedTest,
                         GpuHloScheduleParameterizedTest,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Bool()));

namespace {

TEST(FilterWithFingerprintTest, KeepsPlatformSpecificInfo) {
  const std::string fingerprint = "0123456789abcdef0123456789abcdef";
  const std::string other_fingerprint = "fedcba9876543210fedcba9876543210";
  tensorflow::profiler::ProfiledInstructionsProto profile;
  auto add_cost = [&](absl::string_view name,
                      std::optional<absl::string_view> info) {
    auto* cost = profile.add_costs();
    cost->set_name(name);
    cost->set_cost_us(1.0);
    if (info.has_value()) {
      cost->mutable_platform_specific_info()->set_type_url("test");
      cost->mutable_platform_specific_info()->set_value(*info);
    }
  };
  add_cost(FingerprintedCostName(fingerprint, "dot0"), "dot0");
  add_cost(FingerprintedCostName(other_fingerprint, "dot0"), "other");
  add_cost("add0", std::nullopt);
  // The merged cost keeps the first info of the instruction or its clones.
  add_cost("ar-start.remat1", std::nullopt);
  add_cost("ar-start", "original");
  add_cost("ar-start.remat2", "clone");
  add_cost("ar-start1.remat1", "first clone");
  add_cost("ar-start1.remat2", "second clone");

  const tensorflow::profiler::ProfiledInstructionsProto filtered =
      FilterWithFingerprint(profile, fingerprint);
  absl::flat_hash_map<std::string, std::optional<std::string>> infos;
  for (const auto& cost : filtered.costs()) {
    infos[cost.name()] =
        cost.has_platform_specific_info()
            ? std::optional<std::string>(cost.platform_specific_info().value())
            : std::nullopt;
  }
  EXPECT_THAT(infos, ::testing::UnorderedElementsAre(
                         ::testing::Pair("dot0", "dot0"),
                         ::testing::Pair("add0", std::nullopt),
                         ::testing::Pair("ar-start", "original"),
                         ::testing::Pair("ar-start1", "first clone")));
}

}  // namespace

}  // namespace gpu
}  // namespace xla
