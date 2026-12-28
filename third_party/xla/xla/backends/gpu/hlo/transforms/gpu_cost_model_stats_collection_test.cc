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

#include "xla/backends/gpu/hlo/transforms/gpu_cost_model_stats_collection.h"

#include <stdint.h>

#include <memory>
#include <optional>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::mlir::MLIRContext;
using ::testing::Contains;
using ::testing::Gt;
using ::testing::Optional;
using ::testing::Truly;

class GpuCostModelStatsCollectionTest : public HloHardwareIndependentTestBase {
 public:
  GpuCostModelStatsCollectionTest() {
    RegisterSymbolicExprStorage(&mlir_context_);
  }

 protected:
  // Must be declared before `cost_model_stats_`, which uses it on construction.
  mlir::MLIRContext mlir_context_;
  GpuCostModelStatsCollection cost_model_stats_{
      TestGpuDeviceInfo::H100SXMDeviceInfo(),
      GpuHloCostAnalysis::Options{.count_multiple_input_accesses = true},
      &mlir_context_,
      /*enable_same_shape_multi_output_fusion=*/false};
};

TEST_F(GpuCostModelStatsCollectionTest, FusionInEntryComputation) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    HloModule test_module

    log {
      p = f32[16384]{0} parameter(0)
      ROOT l = f32[16384]{0} log(p)
    }

    ENTRY main {
      %p0 = f32[16384] parameter(0)
      ROOT %res = f32[16384]{0} fusion(p0), kind=kInput, calls=log
    }
    )hlo"));

  EXPECT_THAT(cost_model_stats_.Run(module.get()), IsOkAndHolds(false));

  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(auto gpu_config,
                       root->backend_config<GpuBackendConfig>());

  EXPECT_EQ(gpu_config.reification_cost_size(), 1);
  EXPECT_GT(gpu_config.reification_cost()[0].end_to_end_cycles(), 0);
}

TEST_F(GpuCostModelStatsCollectionTest, FusionInWhileComputation) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
    HloModule test_module

    cond {
      p = f32[16384]{0} parameter(0)
      ROOT %constant.2 = pred[] constant(true)
    }

    log {
      p = f32[16384]{0} parameter(0)
      ROOT l = f32[16384]{0} log(p)
    }

    loop {
      %p0 = f32[16384] parameter(0)
      ROOT %res = f32[16384]{0} fusion(p0), kind=kInput, calls=log
    }

    ENTRY main {
      %p0 = f32[16384] parameter(0)
      ROOT %while = f32[16384] while(%p0), body=%loop, condition=%cond
    })hlo"));

  EXPECT_THAT(cost_model_stats_.Run(module.get()), IsOkAndHolds(false));

  HloInstruction* root = module->entry_computation()
                             ->root_instruction()
                             ->while_body()
                             ->root_instruction();
  ASSERT_OK_AND_ASSIGN(auto gpu_config,
                       root->backend_config<GpuBackendConfig>());

  EXPECT_EQ(gpu_config.reification_cost_size(), 1);
  EXPECT_GT(gpu_config.reification_cost()[0].end_to_end_cycles(), 0);
}

TEST_F(GpuCostModelStatsCollectionTest, IndexingCostModelAddedToGemmFusion) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"hlo(
  HloModule test_module

  gemm_fusion_dot_computation {
    p0 = f16[1024,512]{1,0} parameter(0)
    p1 = f16[512,2048]{1,0} parameter(1)
    ROOT %dot.1 = f16[1024,2048]{1,0} dot(p0, p1),
      lhs_contracting_dims={1}, rhs_contracting_dims={0},
      backend_config={"sizes":["32"]}
  }

  ENTRY main {
    p0 = f16[1024,512]{1,0} parameter(0)
    p1 = f16[512,2048]{1,0} parameter(1)
    ROOT gemm_fusion_dot = f16[1024,2048]{1,0} fusion(p0, p1), kind=kCustom,
      calls=gemm_fusion_dot_computation,
      backend_config={
        "fusion_backend_config": {
          "kind":"__triton_nested_gemm_fusion",
          "block_level_fusion_config": {
            "num_warps":"4",
            "output_tiles":[{"sizes":["64","128"]}],
            "num_ctas":1,
            "num_stages":3
          }
        }
      }
    }
    )hlo"));

  EXPECT_THAT(cost_model_stats_.Run(module.get()), IsOkAndHolds(false));

  HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(auto gpu_config,
                       root->backend_config<GpuBackendConfig>());

  EXPECT_EQ(gpu_config.reification_cost_size(), 2);
  EXPECT_THAT(gpu_config.reification_cost(),
              Contains(Truly([](const ReificationCost& cost) {
                return cost.name() == "indexing-cost-model" &&
                       cost.end_to_end_cycles() > 0;
              })));
}

TEST_F(GpuCostModelStatsCollectionTest, IndexingCostModelSupportsTilingConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule test_module
comp_legacy {
  p0 = f32[128,256] parameter(0)
  ROOT neg = f32[128,256] negate(p0)
}
comp_tiling {
  p0 = f32[128,256] parameter(0)
  ROOT neg = f32[128,256] negate(p0)
}
comp_mixed {
  p0 = f32[128,256] parameter(0)
  ROOT neg = f32[128,256] negate(p0)
}
ENTRY main {
  p0 = f32[128,256] parameter(0)
  legacy = f32[128,256] fusion(p0), kind=kCustom, calls=comp_legacy,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{
      "output_tiles":[{"sizes":["16","64"]}],"num_warps":"4","num_ctas":"1","num_stages":"1"}}}
  tiling = f32[128,256] fusion(p0), kind=kCustom, calls=comp_tiling,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{
      "tiling":{"anchors":[{"instruction":"root","output":["16","64"]}]},"num_warps":"4","num_ctas":"1","num_stages":"1"}}}
  mixed = f32[128,256] fusion(p0), kind=kCustom, calls=comp_mixed,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{
      "output_tiles":[{"sizes":["16","64"]}],"tiling":{"anchors":[{"instruction":"root","output":["16","64"]}]},"num_warps":"4","num_ctas":"1","num_stages":"1"}}}
  ROOT out = (f32[128,256], f32[128,256], f32[128,256]) tuple(legacy, tiling, mixed)
})hlo"));
  auto indexing_cycles =
      [](const GpuBackendConfig& config) -> std::optional<double> {
    for (const ReificationCost& cost : config.reification_cost()) {
      if (cost.name() == "indexing-cost-model") {
        return cost.end_to_end_cycles();
      }
    }
    return std::nullopt;
  };

  std::unique_ptr<HloModule> flag_off_module = module->Clone();
  // Use a separate pass instance because Clone() preserves unique_id() values
  // cached in fusion_analysis_cache_.
  GpuCostModelStatsCollection flag_off_cost_model_stats(
      TestGpuDeviceInfo::H100SXMDeviceInfo(),
      GpuHloCostAnalysis::Options{.count_multiple_input_accesses = true},
      &mlir_context_,
      /*enable_same_shape_multi_output_fusion=*/false);
  EXPECT_THAT(flag_off_cost_model_stats.Run(flag_off_module.get()),
              IsOkAndHolds(false));
  const HloInstruction* flag_off_out =
      flag_off_module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(
      GpuBackendConfig legacy_off_cfg,
      flag_off_out->operand(0)->backend_config<GpuBackendConfig>());
  ASSERT_OK_AND_ASSIGN(
      GpuBackendConfig tiling_off_cfg,
      flag_off_out->operand(1)->backend_config<GpuBackendConfig>());
  EXPECT_EQ(legacy_off_cfg.reification_cost_size(), 2);
  EXPECT_THAT(indexing_cycles(legacy_off_cfg), Optional(Gt(0.0)));
  EXPECT_EQ(tiling_off_cfg.reification_cost_size(), 1);
  EXPECT_EQ(indexing_cycles(tiling_off_cfg), std::nullopt);

  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  EXPECT_THAT(cost_model_stats_.Run(module.get()), IsOkAndHolds(false));

  const HloInstruction* out = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig legacy_cfg,
                       out->operand(0)->backend_config<GpuBackendConfig>());
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig tiling_cfg,
                       out->operand(1)->backend_config<GpuBackendConfig>());
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig mixed_cfg,
                       out->operand(2)->backend_config<GpuBackendConfig>());
  EXPECT_EQ(legacy_cfg.reification_cost_size(), 2);
  EXPECT_EQ(tiling_cfg.reification_cost_size(), 2);
  EXPECT_THAT(indexing_cycles(tiling_cfg), Optional(Gt(0.0)));
  EXPECT_EQ(indexing_cycles(tiling_cfg), indexing_cycles(legacy_cfg));
  EXPECT_EQ(mixed_cfg.reification_cost_size(), 1);
  EXPECT_EQ(indexing_cycles(mixed_cfg), std::nullopt);
}

}  // namespace
}  // namespace gpu
}  // namespace xla
