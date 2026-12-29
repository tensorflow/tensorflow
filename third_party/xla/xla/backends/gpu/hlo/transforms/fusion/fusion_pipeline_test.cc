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

#include "xla/backends/gpu/hlo/transforms/fusion/fusion_pipeline.h"

#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/hlo/analysis/indexing/symbolic_expr.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/collectives/collective_permute_combiner.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_module_config.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOk;

constexpr absl::string_view kMofCollectivePermuteHlo = R"hlo(
HloModule mof_cp_test

ENTRY main {
  p0 = f32[64,64]{1,0} parameter(0)
  p1 = f32[64,64]{1,0} parameter(1)
  shared = f32[64,64]{1,0} parameter(2)
  cp1 = f32[64,64]{1,0} collective-permute(p0), source_target_pairs={{0,1},{1,0}}
  sib1 = f32[64,64]{1,0} add(shared, cp1)
  sib1_out = f32[64,64]{1,0} multiply(sib1, shared)
  sib2 = f32[64,64]{1,0} multiply(shared, p1)
  sib2_out = f32[64,64]{1,0} add(sib2, p1)
  cp2 = f32[64,64]{1,0} collective-permute(sib2_out), source_target_pairs={{0,1},{1,0}}
  ROOT root = (f32[64,64]{1,0}, f32[64,64]{1,0}) tuple(sib1_out, cp2)
}
)hlo";

std::vector<const HloInstruction*> FindCollectivePermutes(
    const HloModule& module) {
  std::vector<const HloInstruction*> result;
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kCollectivePermute) {
        result.push_back(instruction);
      }
    }
  }
  return result;
}

class FusionPipelineTest : public HloHardwareIndependentTestBase {
 protected:
  FusionPipelineTest() { RegisterSymbolicExprStorage(&mlir_context_); }

  se::DeviceDescription device_info_ = TestGpuDeviceInfo::H100SXMDeviceInfo();
  GpuAliasInfo alias_info_{device_info_};
  mlir::MLIRContext mlir_context_;
};

TEST_F(FusionPipelineTest, CombinesCollectivePermutesBeforeMultiOutputFusion) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_enable_enzyme_comms_opt(true);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kMofCollectivePermuteHlo, config));

  HloPassPipeline pipeline = FusionPipeline(
      module->config().debug_options(), HloCostAnalysis::DefaultShapeSize,
      &alias_info_, /*thread_pool=*/nullptr, device_info_, &mlir_context_);
  EXPECT_THAT(pipeline.Run(module.get()), IsOk());

  // cp1 and cp2 must be combined before MultiOutputFusion can merge sib1_out
  // and sib2_out into one multi-output fusion that would serialize cp1 before
  // cp2.
  std::vector<const HloInstruction*> cps = FindCollectivePermutes(*module);
  ASSERT_EQ(cps.size(), 1);
  EXPECT_EQ(cps[0]->operand_count(), 2);
}

TEST_F(FusionPipelineTest,
       DoesNotCombineCollectivePermutesWhenEnzymeCommsOptDisabled) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_enable_enzyme_comms_opt(false);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kMofCollectivePermuteHlo, config));

  HloPassPipeline pipeline = FusionPipeline(
      module->config().debug_options(), HloCostAnalysis::DefaultShapeSize,
      &alias_info_, /*thread_pool=*/nullptr, device_info_, &mlir_context_);
  EXPECT_THAT(pipeline.Run(module.get()), IsOk());

  // Without pre-MOF combining, MultiOutputFusion merges sib1_out and sib2_out
  // on `shared`, creating a dependency from cp1 to cp2 so even a subsequent
  // CollectivePermuteCombiner run cannot combine them.
  CollectivePermuteCombiner post_combiner(
      module->config()
          .debug_options()
          .xla_gpu_collective_permute_combine_threshold_bytes(),
      module->config()
          .debug_options()
          .xla_gpu_collective_combine_threshold_count());
  EXPECT_THAT(post_combiner.Run(module.get()), IsOk());
  EXPECT_EQ(FindCollectivePermutes(*module).size(), 2);
}

TEST_F(FusionPipelineTest,
       RespectsZeroCollectivePermuteCombineThresholdWhenEnabled) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_enable_enzyme_comms_opt(true);
  config.mutable_debug_options()
      .set_xla_gpu_collective_permute_combine_threshold_bytes(0);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kMofCollectivePermuteHlo, config));

  HloPassPipeline pipeline = FusionPipeline(
      module->config().debug_options(), HloCostAnalysis::DefaultShapeSize,
      &alias_info_, /*thread_pool=*/nullptr, device_info_, &mlir_context_);
  EXPECT_THAT(pipeline.Run(module.get()), IsOk());

  EXPECT_EQ(FindCollectivePermutes(*module).size(), 2);
}

}  // namespace
}  // namespace xla::gpu
