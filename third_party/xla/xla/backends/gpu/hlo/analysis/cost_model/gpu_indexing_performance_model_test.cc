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

#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_indexing_performance_model.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/fusion_analysis_cache.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_dot_fusion_cost_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/analysis/tiling/tiling_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "tsl/platform/path.h"

namespace xla {
namespace gpu {
namespace {

namespace dot_model = ::xla::gpu::gpu_dot_fusion_cost_model;

using ::testing::_;
using ::testing::AnyOf;
using ::testing::Contains;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;
using ::xla::xtile::BlockLevelParameters;

absl::StatusOr<TiledHloComputation> TileFusion(
    const HloFusionAdaptor& fusion, std::unique_ptr<TilingSpace> tiling_space,
    absl::Span<const int64_t> tile_sizes) {
  size_t expected_root_tiles = 0;
  for (const HloInstructionAdaptor& root : fusion.GetRoots()) {
    expected_root_tiles +=
        root.shape().IsTuple() ? root.shape().tuple_shapes().size() : 1;
  }
  if (tiling_space->tiled_roots().size() != expected_root_tiles) {
    return absl::InternalError(
        "Expected tiling_space->tiled_roots().size() to match the fusion "
        "root count.");
  }
  ABSL_RETURN_IF_ERROR(tiling_space->AssignTileSizes(tile_sizes));
  return TiledHloComputation::Tile(fusion, std::move(tiling_space));
}

class GpuIndexingPerformanceModelTest : public HloHardwareIndependentTestBase {
 public:
  GpuIndexingPerformanceModelTest() {
    RegisterSymbolicExprStorage(&mlir_context_);
  }

  mlir::MLIRContext mlir_context_;
  SymbolicExprContextPool symbolic_expr_context_pool_ =
      CreateSymbolicExprContextPool();
  // The reference times in the test cases below are measured
  // on A6000 by profiling the execution of the HLOs.
  se::DeviceDescription device_info_{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  HloFusionAnalysisCache fusion_analysis_cache_{device_info_};
  GpuPerformanceModelWithIndexingAnalysis indexing_cost_model_{
      &device_info_, &fusion_analysis_cache_, HloCostAnalysis::DefaultShapeSize,
      /*enable_same_shape_multi_output_fusion=*/false,
      &symbolic_expr_context_pool_};

  size_t WarpSize() const { return ::xla::gpu::WarpSize(device_info_); }

  // Returns `EstimateNumWarps` for `fusion_adaptor` tiled with `tile_sizes`.
  absl::StatusOr<int64_t> EstimateNumWarpsForTileSizes(
      const HloFusionAdaptor& fusion_adaptor,
      absl::Span<const int64_t> tile_sizes) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<TilingSpace> tiling_space,
                     TilingSpace::Create(fusion_adaptor, GetSymbolicExprContext(
                                                             &mlir_context_)));
    ABSL_RETURN_IF_ERROR(
        tiling_space->AssignTileSizes(GetPaddedTileSizes(tile_sizes)));
    ABSL_ASSIGN_OR_RETURN(
        TiledHloComputation tiled_hlo_computation,
        TiledHloComputation::Tile(fusion_adaptor, std::move(tiling_space)));
    return GpuPerformanceModelWithIndexingAnalysis::EstimateNumWarps(
        fusion_adaptor, tiled_hlo_computation);
  }

  absl::StatusOr<EstimateRunTimeData> EstimateRunTimeOnH100(
      const HloFusionAdaptor& fusion_adaptor,
      const BlockLevelParameters& params) {
    se::DeviceDescription h100_info = TestGpuDeviceInfo::H100SXMDeviceInfo();
    HloFusionAnalysisCache cache(h100_info);
    GpuPerformanceModelWithIndexingAnalysis h100_model(
        &h100_info, &cache, HloCostAnalysis::DefaultShapeSize,
        /*enable_same_shape_multi_output_fusion=*/false,
        &symbolic_expr_context_pool_);
    return h100_model.EstimateRunTimeForTiledFusion(fusion_adaptor, params);
  }
};

TEST_F(GpuIndexingPerformanceModelTest,
       TritonGemmWithCustomBlockLevelParameters) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

triton_dot {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  lhs = f32[1024,1024] broadcast(p0), dimensions={}
  rhs = f32[1024,1024] broadcast(p1), dimensions={}
  ROOT dot = f32[1024,1024]{1,0} dot(lhs, rhs),
    lhs_contracting_dims={1},
    rhs_contracting_dims={0},
    backend_config={sizes:[64]}
}

ENTRY e {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT _ = f32[1024,1024]{1,0} fusion(p0, p1),
    kind=kCustom,
    calls=triton_dot,
    backend_config={
      "fusion_backend_config": {
        kind: "__triton_nested_gemm_fusion",
        "block_level_fusion_config":{
          "output_tiles":[{"sizes":["64", "64"]}],
          "num_warps":"4",
          "num_stages":"3",
          "num_ctas":"1"
        }
      }
    }
}
)"));

  const HloInstruction* root = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(
      const EstimateRunTimeData result_default,
      indexing_cost_model_.EstimateRunTimeForTriton(root, nullptr));

  BlockLevelParameters custom_params;
  custom_params.num_warps = 1;
  custom_params.num_stages = 1;
  custom_params.output_tile_sizes = {{16, 16}};
  ASSERT_OK_AND_ASSIGN(
      const EstimateRunTimeData result_with_custom,
      indexing_cost_model_.EstimateRunTimeForTriton(root, &custom_params));

  EXPECT_NE(result_with_custom.exec_time, result_default.exec_time);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTritonWithoutBlockLevelConfigReturnsInvalidArgument) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

triton_fusion {
  p0 = f32[128] parameter(0)
  ROOT neg = f32[128] negate(p0)
}

ENTRY e {
  p0 = f32[128] parameter(0)
  ROOT fusion = f32[128] fusion(p0), kind=kCustom, calls=triton_fusion,
    backend_config={"fusion_backend_config": {"kind": "__triton"}}
}
)"));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(indexing_cost_model_.EstimateRunTimeForTriton(root, nullptr),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(GpuIndexingPerformanceModelTest, TritonGemmComputeBoundBf16NumStages1) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

triton_dot {
  p0 = bf16[8192,8192] parameter(0)
  p1 = bf16[8192,8192] parameter(1)
  ROOT dot = bf16[8192,8192] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}, algorithm=dot_bf16_bf16_bf16,
    backend_config={"sizes":["32"]}
}

ENTRY e {
  p0 = bf16[8192,8192] parameter(0)
  p1 = bf16[8192,8192] parameter(1)
  ROOT _ = bf16[8192,8192] fusion(p0, p1),
    kind=kCustom, calls=triton_dot,
    backend_config={"fusion_backend_config": {"kind": "__triton_nested_gemm_fusion", "block_level_fusion_config":{"output_tiles":[{"sizes":["256", "512"]}],"num_warps":"4","num_stages":"1","num_ctas":"1"}}}
}
)"));

  const HloInstruction* root = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData runtime,
      indexing_cost_model_.EstimateRunTimeForTriton(root, nullptr));

  const auto* dot_instr =
      Cast<HloDotInstruction>(root->fused_expression_root());

  ASSERT_OK_AND_ASSIGN(
      const auto expected_compute_and_flops,
      dot_model::CalculateComputeTimeWithTileAndWaveQuantization(
          dot_model::DotProblemInfo(*dot_instr),
          dot_model::DotTileSize{128, 128}, device_info_));

  // For num_stages=1, exec_time is sequentially added: compute + mem + write.
  // We expect it to be significantly larger than just compute_time.
  EXPECT_GT(runtime.exec_time, expected_compute_and_flops.compute_time * 1.2);
}

TEST_F(GpuIndexingPerformanceModelTest, TritonGemmComputeBoundBf16) {
  // TODO: b/510666436 - Tile sizes are intentionally kept large to reduce
  // L2 cache replication overhead modeled by threadblock_count, keeping
  // the operation compute bound.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

triton_dot {
  p0 = bf16[8192,8192] parameter(0)
  p1 = bf16[8192,8192] parameter(1)
  ROOT dot = bf16[8192,8192] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}, algorithm=dot_bf16_bf16_bf16,
    backend_config={"sizes":["32"]}
}

ENTRY e {
  p0 = bf16[8192,8192] parameter(0)
  p1 = bf16[8192,8192] parameter(1)
  ROOT _ = bf16[8192,8192] fusion(p0, p1),
    kind=kCustom, calls=triton_dot,
    backend_config={"fusion_backend_config": {"kind": "__triton_nested_gemm_fusion", "block_level_fusion_config":{"output_tiles":[{"sizes":["128", "128"]}],"num_warps":"4","num_stages":"3","num_ctas":"1"}}}
}
)"));

  const HloInstruction* root = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData runtime,
      indexing_cost_model_.EstimateRunTimeForTriton(root, nullptr));

  const auto* dot_instr =
      Cast<HloDotInstruction>(root->fused_expression_root());

  ASSERT_OK_AND_ASSIGN(
      const auto expected_compute_and_flops,
      dot_model::CalculateComputeTimeWithTileAndWaveQuantization(
          dot_model::DotProblemInfo(*dot_instr),
          dot_model::DotTileSize{128, 128}, device_info_));

  const absl::Duration expected_time =
      expected_compute_and_flops.compute_time + dot_model::kLoopLatencyTax;
  // For pipelined loops, execution time is bounded by the dominant cost
  // (compute in this case). We allow up to 10% overhead.
  EXPECT_GE(runtime.exec_time, expected_time);
  EXPECT_LE(runtime.exec_time, expected_time * 1.1);
}

TEST_F(GpuIndexingPerformanceModelTest, TritonGemmMemoryBoundBf16) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

triton_dot {
  p0 = bf16[4,4096] parameter(0)
  p1 = bf16[4096,4096] parameter(1)
  ROOT dot = bf16[4,4096] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}, algorithm=dot_bf16_bf16_bf16,
    backend_config={"sizes":["128"]}
}

ENTRY e {
  p0 = bf16[4,4096] parameter(0)
  p1 = bf16[4096,4096] parameter(1)
  ROOT _ = bf16[4,4096] fusion(p0, p1),
    kind=kCustom, calls=triton_dot,
    backend_config={"fusion_backend_config": {"kind": "__triton_nested_gemm_fusion", "block_level_fusion_config":{"output_tiles":[{"sizes":["4", "128"]}],"num_warps":"4","num_stages":"3","num_ctas":"1"}}}
}
)"));

  const HloInstruction* root = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData runtime,
      indexing_cost_model_.EstimateRunTimeForTriton(root, nullptr));

  const int64_t approx_total_bytes = 2 /*BF16*/ * (4096 + 4 * 2) * 4096;
  const float approx_hbm_bandwidth =
      dot_model::GetEffectiveHbmBandwidth(approx_total_bytes, device_info_);
  const absl::Duration approx_hbm_time =
      absl::Seconds(1.0f * approx_total_bytes / approx_hbm_bandwidth) +
      dot_model::kLoopLatencyTax;

  // For pipelined loops, execution time is bounded by the dominant cost (memory
  // in this case), but imperfect overlap or pipeline setup/teardown costs may
  // slightly increase it. We allow up to 10% overhead.
  EXPECT_GE(runtime.exec_time, approx_hbm_time);
  EXPECT_LE(runtime.exec_time, approx_hbm_time * 1.1);
}

TEST_F(GpuIndexingPerformanceModelTest,
       TritonGemmDifferentContractingDimsHaveSameRuntime) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
dot_1_0 {
  p0 = bf16[8192,1024] parameter(0)
  p1 = bf16[1024,4096] parameter(1)
  ROOT r = bf16[8192,4096] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_bf16_bf16_bf16, backend_config={"sizes":["32"]}
}
dot_0_1 {
  p0 = bf16[1024,8192]{0,1} parameter(0)
  p1 = bf16[4096,1024]{0,1} parameter(1)
  ROOT r = bf16[8192,4096] dot(p0, p1),
    lhs_contracting_dims={0}, rhs_contracting_dims={1},
    algorithm=dot_bf16_bf16_bf16, backend_config={"sizes":["32"]}
}
ENTRY main {
  p0 = bf16[8192,1024] parameter(0)
  p1 = bf16[1024,4096] parameter(1)
  p2 = bf16[1024,8192]{0,1} parameter(2)
  p3 = bf16[4096,1024]{0,1} parameter(3)
  f0 = bf16[8192,4096] fusion(p0, p1), kind=kCustom, calls=dot_1_0
  ROOT f1 = bf16[8192,4096] fusion(p2, p3), kind=kCustom, calls=dot_0_1
})"));
  BlockLevelParameters block_params{/*output_tile_sizes=*/{{128, 128}},
                                    /*num_warps=*/4,
                                    /*num_ctas=*/1,
                                    /*num_stages=*/1};
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData runtime_1_0,
                       indexing_cost_model_.EstimateRunTimeForTiledFusion(
                           *HloFusionAdaptor::ForComputation(
                               module->GetComputationWithName("dot_1_0")),
                           block_params));
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData runtime_0_1,
                       indexing_cost_model_.EstimateRunTimeForTiledFusion(
                           *HloFusionAdaptor::ForComputation(
                               module->GetComputationWithName("dot_0_1")),
                           block_params));
  EXPECT_FALSE(runtime_1_0.IsInfinite());
  EXPECT_GT(runtime_1_0.exec_time, absl::ZeroDuration());
  EXPECT_EQ(runtime_1_0.exec_time, runtime_0_1.exec_time);
}

TEST_F(GpuIndexingPerformanceModelTest, TritonGemm3DAnd4DIsSupported) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
dot_3d {
  p0 = bf16[16,1024,2048] parameter(0)
  p1 = bf16[16,2048,1024] parameter(1)
  ROOT r = bf16[16,1024,1024] dot(p0, p1),
    lhs_batch_dims={0}, rhs_batch_dims={0},
    lhs_contracting_dims={2}, rhs_contracting_dims={1},
    algorithm=dot_bf16_bf16_bf16, backend_config={"sizes":["32"]}
}
dot_4d {
  p0 = bf16[2,8,1024,2048] parameter(0)
  p1 = bf16[2,8,2048,1024] parameter(1)
  ROOT r = bf16[2,8,1024,1024] dot(p0, p1),
    lhs_batch_dims={0,1}, rhs_batch_dims={0,1},
    lhs_contracting_dims={3}, rhs_contracting_dims={2},
    algorithm=dot_bf16_bf16_bf16, backend_config={"sizes":["32"]}
}
ENTRY main {
  p0 = bf16[16,1024,2048] parameter(0)
  p1 = bf16[16,2048,1024] parameter(1)
  p2 = bf16[2,8,1024,2048] parameter(2)
  p3 = bf16[2,8,2048,1024] parameter(3)
  f0 = bf16[16,1024,1024] fusion(p0, p1), kind=kCustom, calls=dot_3d
  ROOT f1 = bf16[2,8,1024,1024] fusion(p2, p3), kind=kCustom, calls=dot_4d
})"));
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData runtime_3d,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *HloFusionAdaptor::ForComputation(
              module->GetComputationWithName("dot_3d")),
          BlockLevelParameters{/*output_tile_sizes=*/{{1, 128, 128}},
                               /*num_warps=*/4,
                               /*num_ctas=*/1,
                               /*num_stages=*/1}));
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData runtime_4d,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *HloFusionAdaptor::ForComputation(
              module->GetComputationWithName("dot_4d")),
          BlockLevelParameters{/*output_tile_sizes=*/{{1, 1, 128, 128}},
                               /*num_warps=*/4,
                               /*num_ctas=*/1,
                               /*num_stages=*/1}));
  EXPECT_FALSE(runtime_3d.IsInfinite());
  EXPECT_GT(runtime_3d.exec_time, absl::ZeroDuration());
  EXPECT_EQ(runtime_3d.exec_time, runtime_4d.exec_time);
}

TEST_F(GpuIndexingPerformanceModelTest, TritonGemmComputeBoundA100Bf16) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
triton_dot {
  p0 = bf16[8192,8192] parameter(0)
  p1 = bf16[8192,8192] parameter(1)
  ROOT dot = bf16[8192,8192] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    algorithm=dot_bf16_bf16_bf16, backend_config={"sizes":["32"]}
}
ENTRY e {
  p0 = bf16[8192,8192] parameter(0)
  p1 = bf16[8192,8192] parameter(1)
  ROOT _ = bf16[8192,8192] fusion(p0, p1), kind=kCustom, calls=triton_dot,
    backend_config={"fusion_backend_config": {"kind": "__triton_nested_gemm_fusion", "block_level_fusion_config":{"output_tiles":[{"sizes":["128", "128"]}],"num_warps":"4","num_stages":"3","num_ctas":"1"}}}
})"));
  se::DeviceDescription dda100 = TestGpuDeviceInfo::A100SXMDeviceInfo();
  HloFusionAnalysisCache a100_cache(dda100);
  GpuPerformanceModelWithIndexingAnalysis a100_model(
      &dda100, &a100_cache, HloCostAnalysis::DefaultShapeSize,
      /*enable_same_shape_multi_output_fusion=*/false,
      &symbolic_expr_context_pool_);

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData runtime_a100,
                       a100_model.EstimateRunTimeForTriton(root, nullptr));
  const auto* dot_instr =
      Cast<HloDotInstruction>(root->fused_expression_root());
  ASSERT_OK_AND_ASSIGN(
      dot_model::ComputeAndFlops expected_compute_and_flops_a100,
      dot_model::CalculateComputeTimeWithTileAndWaveQuantization(
          dot_model::DotProblemInfo(*dot_instr),
          dot_model::DotTileSize{128, 128}, dda100));
  absl::Duration expected_time =
      expected_compute_and_flops_a100.compute_time + dot_model::kLoopLatencyTax;
  EXPECT_EQ(runtime_a100.compute_time,
            expected_compute_and_flops_a100.compute_time);
  EXPECT_GE(runtime_a100.exec_time, expected_time);
  EXPECT_LE(runtime_a100.exec_time, expected_time * 1.25);
}

TEST_F(GpuIndexingPerformanceModelTest,
       TritonSoftmaxFusionInstructionIsSupported) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  Arg_0 = f32[] parameter(0)
  Arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(Arg_0, Arg_1)
}

triton_softmax_computation {
  param_0 = f32[512,911]{1,0} parameter(0)
  param_1 = f32[911]{0} parameter(1)
  broadcast_0 = f32[512,911]{1,0} broadcast(param_1), dimensions={1}
  multiply_0 = f32[512,911]{1,0} multiply(param_0, broadcast_0)
  constant_0 = f32[] constant(0)
  reduce_0 = f32[512]{0} reduce(multiply_0, constant_0), dimensions={1}, to_apply=add
  broadcast_4 = f32[512,911]{1,0} broadcast(reduce_0), dimensions={0}
  ROOT multiply = f32[512,911]{1,0} multiply(multiply_0, broadcast_4)
}

ENTRY main {
  param_0 = f32[512,911]{1,0} parameter(0)
  param_1 = f32[911]{0} parameter(1)
  ROOT triton_softmax = f32[512,911]{1,0} fusion(param_0, param_1), kind=kCustom, calls=triton_softmax_computation, backend_config={"fusion_backend_config": {"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","911"]}],"num_warps":"2"}}}
}
)"));
  ASSERT_OK_AND_ASSIGN(auto runtime_data,
                       indexing_cost_model_.EstimateRunTimeForTriton(
                           module->entry_computation()->root_instruction()));

  constexpr int64_t kParam0SizeBytes = 512 * 911 * 4;
  constexpr int64_t kParam1SizeBytes = 911 * 4;
  constexpr int64_t kOutputSizeBytes = 512 * 911 * 4;

  // Each block reads 1 tile of shape [1, 911] from param_0 and full param_1.
  // In total param_0 is read once and param_1 is read 512 times.
  constexpr int64_t kExpectedBytesRead =
      kParam0SizeBytes + 512 * kParam1SizeBytes;

  EXPECT_EQ(runtime_data.bytes_read, kExpectedBytesRead);
  EXPECT_EQ(runtime_data.bytes_written, kOutputSizeBytes);
  EXPECT_NEAR(absl::ToDoubleMicroseconds(runtime_data.exec_time), 5, 1);
}

// Example from b/383162692.
TEST_F(GpuIndexingPerformanceModelTest, EstimateBestTiling_CombinedFusion) {
  // TODO: b/422689305 - Enable this test once multi-output fusions are
  // supported.
  GTEST_SKIP()
      << "Experimental tiling does not support multi-output fusions yet.";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  param_0.1 = f32[] parameter(0)
  param_1.1 = f32[] parameter(1)
  ROOT add = f32[] add(param_0.1, param_1.1)
}

fused_computation {
  param_2.1 = bf16[4096] parameter(2)
  convert = f32[4096] convert(param_2.1)
  constant = f32[] constant(1)
  broadcast = f32[4096] broadcast(constant), dimensions={}
  compare = pred[4096] compare(convert, broadcast), direction=LT
  negate = f32[4096] negate(convert)
  exponential = f32[4096] exponential(negate)
  add.1 = f32[4096] add(exponential, broadcast)
  divide = f32[4096] divide(broadcast, add.1)
  multiply = f32[4096] multiply(divide, divide)
  subtract = f32[4096] subtract(broadcast, multiply)
  sqrt = f32[4096] sqrt(subtract)
  constant.1 = f32[] constant(2)
  broadcast.1 = f32[4096] broadcast(constant.1), dimensions={}
  multiply.1 = f32[4096] multiply(exponential, broadcast.1)
  constant.2 = f32[] constant(-2)
  broadcast.2 = f32[4096] broadcast(constant.2), dimensions={}
  multiply.2 = f32[4096] multiply(convert, broadcast.2)
  exponential.1 = f32[4096] exponential(multiply.2)
  add.2 = f32[4096] add(multiply.1, exponential.1)
  sqrt.1 = f32[4096] sqrt(add.2)
  multiply.3 = f32[4096] multiply(divide, sqrt.1)
  select = f32[4096] select(compare, sqrt, multiply.3)
  convert.1 = bf16[4096] convert(select)
  broadcast.3 = bf16[1,8,4096] broadcast(convert.1), dimensions={2}
  param_0.2 = bf16[1,8,4096] parameter(0)
  multiply.4 = bf16[1,8,4096] multiply(broadcast.3, param_0.2)
  convert.2 = bf16[4096] convert(divide)
  broadcast.4 = bf16[8,4096] broadcast(convert.2), dimensions={1}
  param_1.2 = bf16[8,4096] parameter(1)
  multiply.5 = bf16[8,4096] multiply(param_1.2, param_1.2)
  convert.3 = f32[8,4096] convert(multiply.5)
  constant.3 = f32[] constant(0)
  reduce = f32[8] reduce(convert.3, constant.3), dimensions={1}, to_apply=add
  constant.4 = f32[] constant(0.000244140625)
  broadcast.5 = f32[8] broadcast(constant.4), dimensions={}
  multiply.6 = f32[8] multiply(reduce, broadcast.5)
  convert.4 = bf16[8] convert(multiply.6)
  constant.5 = bf16[] constant(9.984e-07)
  broadcast.6 = bf16[8] broadcast(constant.5), dimensions={}
  add.3 = bf16[8] add(convert.4, broadcast.6)
  convert.5 = f32[8] convert(add.3)
  rsqrt = f32[8] rsqrt(convert.5)
  convert.6 = bf16[8] convert(rsqrt)
  broadcast.7 = bf16[8,4096] broadcast(convert.6), dimensions={0}
  multiply.7 = bf16[8,4096] multiply(param_1.2, broadcast.7)
  multiply.8 = bf16[8,4096] multiply(broadcast.4, multiply.7)
  bitcast = bf16[1,8,4096] bitcast(multiply.8)
  add.4 = bf16[1,8,4096] add(multiply.4, bitcast)
  multiply.9 = bf16[1,8,4096] multiply(add.4, add.4)
  convert.7 = f32[1,8,4096] convert(multiply.9)
  bitcast.1 = f32[8,4096] bitcast(convert.7)
  constant.6 = f32[] constant(0)
  reduce.1 = f32[8] reduce(bitcast.1, constant.6), dimensions={1}, to_apply=add
  bitcast.2 = f32[8,1] bitcast(reduce.1)
  constant.7 = f32[] constant(0.000244140625)
  broadcast.8 = f32[8,1] broadcast(constant.7), dimensions={}
  multiply.10 = f32[8,1] multiply(bitcast.2, broadcast.8)
  convert.8 = bf16[8,1] convert(multiply.10)
  constant.8 = bf16[] constant(9.984e-07)
  broadcast.9 = bf16[8,1] broadcast(constant.8), dimensions={}
  add.5 = bf16[8,1] add(convert.8, broadcast.9)
  convert.9 = f32[8,1] convert(add.5)
  rsqrt.1 = f32[8,1] rsqrt(convert.9)
  convert.10 = bf16[8,1] convert(rsqrt.1)
  bitcast.3 = bf16[8] bitcast(convert.10)
  broadcast.10 = bf16[1,8,4096] broadcast(bitcast.3), dimensions={1}
  multiply.11 = bf16[1,8,4096] multiply(add.4, broadcast.10)
  ROOT tuple = (bf16[1,8,4096], bf16[1,8,4096]) tuple(add.4, multiply.11)
}

ENTRY entry_computation {
  param_0.3 = bf16[1,8,4096] parameter(0)
  param_1.3 = bf16[8,4096] parameter(1)
  param_2.2 = bf16[4096] parameter(2)
  ROOT fusion = (bf16[1,8,4096], bf16[1,8,4096]) fusion(param_0.3, param_1.3, param_2.2), kind=kCustom, calls=fused_computation
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      TiledRunTimeDataOrError tiling_result,
      indexing_cost_model_.TryFindBestTilingForFusionAsync(*fusion_adaptor)
          .Await());

  ASSERT_TRUE(std::holds_alternative<TiledRunTimeData>(tiling_result));

  auto tiled_runtime_data = std::get<TiledRunTimeData>(tiling_result);

  EXPECT_EQ(tiled_runtime_data.block_level_parameters.output_tile_sizes.size(),
            2);
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.output_tile_sizes[0],
              ElementsAre(1, 1, 4096));
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.output_tile_sizes[1],
              ElementsAre(1, 1, 4096));
  // TODO(b/390559452): Currently, the number of warps is 4, but should actually
  // be 32, as it would improve the performance significantly.
  // EXPECT_EQ(tiled_runtime_data.block_level_parameters.num_warps, 32);
}

TEST_F(GpuIndexingPerformanceModelTest, EstimateBestTiling_VariadicReduceRoot) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  acc0 = f32[] parameter(0)
  acc1 = f32[] parameter(1)
  x0 = f32[] parameter(2)
  x1 = f32[] parameter(3)
  sum0 = f32[] add(acc0, x0)
  sum1 = f32[] add(acc1, x1)
  ROOT result = (f32[], f32[]) tuple(sum0, sum1)
}

fused_computation {
  p0 = f32[16,32] parameter(0)
  p1 = f32[16,32] parameter(1)
  zero = f32[] constant(0)
  ROOT reduce = (f32[16], f32[16]) reduce(p0, p1, zero, zero), dimensions={1}, to_apply=add
}

ENTRY entry_computation {
  p0 = f32[16,32] parameter(0)
  p1 = f32[16,32] parameter(1)
  ROOT fusion = (f32[16], f32[16]) fusion(p0, p1), kind=kInput, calls=fused_computation
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      TiledRunTimeDataOrError tiling_result,
      indexing_cost_model_.TryFindBestTilingForFusionAsync(*fusion_adaptor)
          .Await());

  ASSERT_TRUE(std::holds_alternative<TiledRunTimeData>(tiling_result));
  const auto& tiled_runtime_data = std::get<TiledRunTimeData>(tiling_result);
  // The outputs of the variadic reduce share one tile.
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.output_tile_sizes,
              ElementsAre(SizeIs(1)));
  EXPECT_EQ(tiled_runtime_data.runtime_data.bytes_written, 2 * 16 * 4);
}

TEST_F(GpuIndexingPerformanceModelTest, EstimateBestTiling_MultioutputFusion) {
  // TODO: b/422689305 - Enable this test once multi-output fusions are
  // supported.
  GTEST_SKIP()
      << "Experimental tiling does not support multi-output fusions yet.";

  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

region {
  param_0.1 = f32[] parameter(0)
  param_1 = f32[] parameter(1)
  ROOT add = f32[] add(param_0.1, param_1)
}

fused_computation {
  param_0.2 = f32[64] parameter(0)
  abs = f32[64] abs(param_0.2)
  bitcast = f32[4,4,4] bitcast(abs)
  constant = f32[] constant(0)
  reduce = f32[4,4] reduce(bitcast, constant), dimensions={1}, to_apply=region
  ROOT tuple = (f32[4,4], f32[64]) tuple(reduce, abs)
}

ENTRY entry_computation {
  param_0.3 = f32[64] parameter(0)
  ROOT fusion = (f32[4,4], f32[64]) fusion(param_0.3), kind=kCustom,
    calls=fused_computation
})"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      TiledRunTimeDataOrError tiling_result,
      indexing_cost_model_.TryFindBestTilingForFusionAsync(*fusion_adaptor)
          .Await());

  ASSERT_TRUE(std::holds_alternative<TiledRunTimeData>(tiling_result));

  auto tiled_runtime_data = std::get<TiledRunTimeData>(tiling_result);
  EXPECT_EQ(tiled_runtime_data.block_level_parameters.output_tile_sizes.size(),
            2);
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.output_tile_sizes[0],
              ElementsAre(1, 4));
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.output_tile_sizes[1],
              ElementsAre(16));
  EXPECT_EQ(tiled_runtime_data.block_level_parameters.num_warps, 1);
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindTopKBestTilingsForFusion_DumpsToFile) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

fused_computation {
  param_0.1 = f32[1024] parameter(0)
  ROOT negate.1 = f32[1024] negate(param_0.1)
}

ENTRY main {
  param_0.3 = f32[1024] parameter(0)
  ROOT fusion = f32[1024] fusion(param_0.3), kind=kCustom, calls=fused_computation
}
)"));
  ASSERT_OK_AND_ASSIGN(
      tsl::testing::TemporaryDirectory temp_dir,
      tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  std::string dump_file =
      tsl::io::JoinPath(temp_dir.path(), "top_k_candidates.txt");
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_dump_cost_model_top_k_candidates_to(dump_file);

  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      auto top_k_result,
      indexing_cost_model_
          .TryFindTopKBestTilingsForFusionAsync(*fusion_adaptor,
                                                /*top_k=*/3)
          .Await());
  ASSERT_TRUE((std::holds_alternative<absl::InlinedVector<TiledRunTimeData, 4>>(
      top_k_result)));

  std::string dumped_content;
  ASSERT_OK(
      tsl::ReadFileToString(tsl::Env::Default(), dump_file, &dumped_content));
  EXPECT_THAT(dumped_content, ::testing::HasSubstr("=== Cost model top-"));
  EXPECT_THAT(dumped_content, ::testing::HasSubstr("Candidate #0:"));
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateBestTiling_TritonSoftmax_IsSupported) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  Arg_0 = f32[] parameter(0)
  Arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(Arg_0, Arg_1)
}

triton_softmax_computation {
  param_0 = f32[512,911]{1,0} parameter(0)
  param_1 = f32[911]{0} parameter(1)
  broadcast_0 = f32[512,911]{1,0} broadcast(param_1), dimensions={1}
  multiply_0 = f32[512,911]{1,0} multiply(param_0, broadcast_0)
  constant_0 = f32[] constant(0)
  reduce_0 = f32[512]{0} reduce(multiply_0, constant_0), dimensions={1}, to_apply=add
  broadcast_4 = f32[512,911]{1,0} broadcast(reduce_0), dimensions={0}
  ROOT multiply = f32[512,911]{1,0} multiply(multiply_0, broadcast_4)
}

ENTRY main {
  param_0 = f32[512,911]{1,0} parameter(0)
  param_1 = f32[911]{0} parameter(1)
  ROOT triton_softmax = f32[512,911]{1,0} fusion(param_0, param_1), kind=kCustom, calls=triton_softmax_computation, backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      TiledRunTimeDataOrError tiling_result,
      indexing_cost_model_.TryFindBestTilingForFusionAsync(*fusion_adaptor)
          .Await());

  ASSERT_TRUE(std::holds_alternative<TiledRunTimeData>(tiling_result));

  auto tiled_runtime_data = std::get<TiledRunTimeData>(tiling_result);

  constexpr int64_t kParam0SizeBytes = 512 * 911 * 4;
  constexpr int64_t kParam1SizeBytes = 911 * 4;
  constexpr int64_t kOutputSizeBytes = 512 * 911 * 4;

  // Launch grid consists of 256 blocks. Each block reads 1 tile of shape [2,
  // 911] from param_0 and full param_1. In total param_0 is read once and
  // param_1 is read 256 times.
  constexpr int64_t kExpectedBytesRead =
      kParam0SizeBytes + 256 * kParam1SizeBytes;

  EXPECT_EQ(tiled_runtime_data.block_level_parameters.output_tile_sizes.size(),
            1);
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.output_tile_sizes[0],
              ElementsAre(2, 1024));
  EXPECT_EQ(tiled_runtime_data.block_level_parameters.num_warps, 4);

  EXPECT_EQ(tiled_runtime_data.runtime_data.bytes_read, kExpectedBytesRead);
  EXPECT_EQ(tiled_runtime_data.runtime_data.bytes_written, kOutputSizeBytes);
  EXPECT_NEAR(
      absl::ToDoubleMicroseconds(tiled_runtime_data.runtime_data.exec_time), 5,
      1);
}

// This test means to catch integer overflow errors when run with ASan build.
// The checks below are just sanity checks for values.
TEST_F(
    GpuIndexingPerformanceModelTest,
    EstimateRunTimeForTiledFusion_NumberOfTilesLargerThanInt32Max_IsSupported) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule softmax

max_computation {
  arg_0 = f16[] parameter(0)
  arg_1 = f16[] parameter(1)
  ROOT maximum = f16[] maximum(arg_0, arg_1)
}

softmax {
  param_0 = f16[131076,16384]{1,0} parameter(0)
  constant_neg_inf = f16[] constant(-inf)
  reduce = f16[131076]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f16[131076,16384]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f16[131076,16384]{1,0} subtract(param_0, broadcast)
}

ENTRY main {
  param_0 = f16[131076,16384]{1,0} parameter(0)
  ROOT fusion = f16[131076,16384]{1,0} fusion(param_0), kind=kCustom, calls=softmax
})"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      auto runtime_data,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *fusion_adaptor, BlockLevelParameters{/*output_tile_sizes=*/{{1, 1}},
                                                /*num_warps=*/1}));

  EXPECT_NEAR(absl::ToDoubleSeconds(runtime_data.read_time), 2932, 2);
  EXPECT_NEAR(absl::ToDoubleSeconds(runtime_data.compute_time), 14, 1);
  EXPECT_NEAR(absl::ToDoubleSeconds(runtime_data.exec_time), 2936, 2);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_Concatenate) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

concatenate_fusion {
  p0 = f32[32, 128] parameter(0)
  p1 = f32[64, 128] parameter(1)
  exp = f32[32, 128] exponential(p0)
  ROOT concatenate = f32[96, 128] concatenate(exp, p1), dimensions={0}
}

ENTRY main {
  p0 = f32[32, 128] parameter(0)
  p1 = f32[64, 128] parameter(1)
  ROOT fusion = f32[96, 128] fusion(p0, p1), kind=kCustom, calls=concatenate_fusion
})"));

  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      auto result, indexing_cost_model_.EstimateRunTimeForTiledFusion(
                       *fusion_adaptor,
                       BlockLevelParameters{/*output_tile_sizes=*/{{1, 128}},
                                            /*num_warps=*/3}));
  // The flops contribution for a single instruction is calculated as:
  // flops_per_element * padded_tile_size * num_blocks_cur_hlo
  EXPECT_EQ(result.flops,
            6 * 128 * 96                     // ==> %concatenate
                + 86 * 128 * (96 * 32 / 96)  // ==> %exp
  );
  // The bytes read contribution for a single instruction is calculated as:
  // element_type_size * tile_size * num_blocks_cur_hlo
  EXPECT_EQ(result.bytes_read,
            4 * 128 * (96 * 64 / 96)        // ==> %p1
                + 4 * 128 * (96 * 32 / 96)  // ==> %p0
  );
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_SingleReduceOverlapScalesWithOccupancy) {
  // Returns the fraction of the compute/memory overlap that the estimate does
  // not credit for a softmax over `num_rows` rows, which is one over the number
  // of resident blocks per core.
  auto lost_overlap_fraction =
      [&](int64_t num_rows,
          const BlockLevelParameters& block_level_parameters) {
        auto module = ParseAndReturnVerifiedModule(absl::Substitute(
            R"(
HloModule softmax

max_computation {
  arg_0 = f32[] parameter(0)
  arg_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(arg_0, arg_1)
}

softmax {
  param_0 = f32[$0,2048]{1,0} parameter(0)
  constant_neg_inf = f32[] constant(-inf)
  reduce = f32[$0]{0} reduce(param_0, constant_neg_inf), dimensions={1}, to_apply=max_computation
  broadcast = f32[$0,2048]{1,0} broadcast(reduce), dimensions={0}
  ROOT subtract = f32[$0,2048]{1,0} subtract(param_0, broadcast)
}

ENTRY main {
  param_0 = f32[$0,2048]{1,0} parameter(0)
  ROOT fusion = f32[$0,2048]{1,0} fusion(param_0), kind=kCustom, calls=softmax
})",
            num_rows));
        CHECK_OK(module);
        auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
            module.value()->entry_computation()->root_instruction());
        auto data = indexing_cost_model_.EstimateRunTimeForTiledFusion(
            *fusion_adaptor, block_level_parameters);
        CHECK_OK(data);
        const absl::Duration memory_time = data->read_time + data->write_time;
        const absl::Duration fully_overlapped =
            GpuPerformanceModelBase::CombineComputeAndMemoryAccessTime(
                data->compute_time, memory_time);
        return absl::FDivDuration(
            data->exec_time - fully_overlapped,
            data->compute_time + memory_time - fully_overlapped);
      };

  // The 16384 registers of the largest tile limit a core to 4 blocks.
  EXPECT_NEAR(lost_overlap_fraction(
                  65536, BlockLevelParameters{/*output_tile_sizes=*/{{8, 2048}},
                                              /*num_warps=*/8}),
              1.0 / 4, 1e-4);

  // The 64 threads of a block limit a core to 24 blocks.
  EXPECT_NEAR(lost_overlap_fraction(
                  65536, BlockLevelParameters{/*output_tile_sizes=*/{{1, 2048}},
                                              /*num_warps=*/2}),
              1.0 / 24, 1e-4);

  // A core could hold 24 blocks, but the 168 blocks of the kernel are spread
  // over 84 cores, which leaves 2 blocks per core.
  EXPECT_NEAR(lost_overlap_fraction(
                  168, BlockLevelParameters{/*output_tile_sizes=*/{{1, 2048}},
                                            /*num_warps=*/2}),
              1.0 / 2, 1e-4);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_DotWithReductionLoop) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

dot_fusion {
  p0 = f32[128, 257] parameter(0)
  p1 = f32[257, 64] parameter(1)
  exp = f32[128, 257] exponential(p0)
  ROOT dot = f32[128, 64] dot(exp, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}, backend_config={sizes:[64]}
}

ENTRY main {
  p0 = f32[128, 257] parameter(0)
  p1 = f32[257, 64] parameter(1)
  ROOT fusion = f32[128, 64] fusion(p0, p1), kind=kCustom, calls=dot_fusion
})"));

  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      auto result, indexing_cost_model_.EstimateRunTimeForTiledFusion(
                       *fusion_adaptor,
                       BlockLevelParameters{/*output_tile_sizes=*/{{32, 32}},
                                            /*num_warps=*/32}));

  constexpr int64_t kNumBlocks = 8;
  // Profiled clock cycles for F32 exponential in HloOpProfiles
  // (hlo_op_profiles_data.h).
  constexpr int64_t kExpFlopsPerElement = 86;
  constexpr int64_t kExpPaddedTileSize = 32 * 64;
  constexpr int64_t kKLoopIterations = CeilOfRatio(257, 64);

  // The flops contribution for a single instruction is calculated as:
  // flops_per_element * padded_tile_size * num_blocks_cur_hlo
  EXPECT_EQ(result.flops,
            514 * 1024 * kNumBlocks  // ==> %dot
                + kExpFlopsPerElement * kExpPaddedTileSize *
                      (kNumBlocks * kKLoopIterations)  // ==> %exp
  );
  // The bytes read contribution for a single instruction is calculated as:
  // element_type_size * tile_size * num_blocks_cur_hlo * in_bound_read_fraction
  EXPECT_EQ(result.bytes_read,
            4 * (257 * 32) * kNumBlocks        // ==> %p1
                + 4 * (257 * 32) * kNumBlocks  // ==> %p0
  );
  EXPECT_EQ(result.l2_bytes_read, result.bytes_read);
  const HloDotInstruction* dot = Cast<HloDotInstruction>(
      module->entry_computation()->root_instruction()->fused_expression_root());
  dot_model::HbmEstimates expected_hbm = dot_model::CalculateHbmTime(
      dot_model::DotProblemInfo(*dot), device_info_);
  EXPECT_NEAR(absl::ToDoubleNanoseconds(result.read_time),
              absl::ToDoubleNanoseconds(expected_hbm.read_time), 1.0);
  EXPECT_NEAR(absl::ToDoubleNanoseconds(result.write_time),
              absl::ToDoubleNanoseconds(expected_hbm.write_time), 1.0);
  // (32 * 64 + 32 * 64) * 4 bytes (f32) * 1 stage = 16384 bytes.
  EXPECT_EQ(result.shared_memory_per_block_bytes, 2 * (32 * 64 * 4));
  // 1 accumulator register per thread (32 * 32 / 1024) plus base kernel-state
  // overhead, staying below one 32-register allocation block.
  EXPECT_GT(result.registers_per_thread, 1);
  EXPECT_LT(result.registers_per_thread, 32);
  ASSERT_OK_AND_ASSIGN(
      dot_model::ComputeAndFlops dot_compute,
      dot_model::CalculateComputeTimeWithTileAndWaveQuantization(
          dot_model::DotProblemInfo(*dot),
          dot_model::DotTileSize{/*m=*/32, /*n=*/32, /*k=*/64, /*b=*/1},
          device_info_));
  EstimateRunTimeData expected_roofline_estimates = result;
  // Utilization uses wave-quantized dot FLOPs plus non-dot (%exp) FLOPs.
  expected_roofline_estimates.flops = dot_compute.flops_with_wave_quant +
                                      kExpFlopsPerElement * kExpPaddedTileSize *
                                          (kNumBlocks * kKLoopIterations);
  expected_roofline_estimates.bytes_read = expected_hbm.bytes_read;
  EXPECT_DOUBLE_EQ(
      result.compute_utilization,
      dot_model::CalculateComputeUtilization(expected_roofline_estimates,
                                             device_info_, PrimitiveType::F32));
  EXPECT_DOUBLE_EQ(result.memory_utilization,
                   dot_model::CalculateMemoryUtilization(
                       expected_roofline_estimates, device_info_));
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_ChainedDotsMergesDotEstimates) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

chained_dot_fusion {
  p0 = f32[128, 64] parameter(0)
  p1 = f32[64, 128] parameter(1)
  p2 = f32[128, 32] parameter(2)
  dot0 = f32[128, 128] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={sizes:[16]}
  ROOT dot1 = f32[128, 32] dot(dot0, p2),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={sizes:[64]}
}

ENTRY main {
  p0 = f32[128, 64] parameter(0)
  p1 = f32[64, 128] parameter(1)
  p2 = f32[128, 32] parameter(2)
  ROOT fusion = f32[128, 32] fusion(p0, p1, p2),
    kind=kCustom, calls=chained_dot_fusion
})"));

  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(
          module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData result,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *fusion_adaptor,
          BlockLevelParameters{/*output_tile_sizes=*/{{32, 16}},
                               /*num_warps=*/2}));

  // Sequential dots reuse shared memory and registers, so the fusion takes the
  // max of each across dot0 (tile [32, 64], block_k=16) and dot1 (tile [32,
  // 16], block_k=64):
  // - dot1 has the larger block_k and dominates shared memory:
  //   (32 * 64 + 16 * 64) * 4 = 12288 bytes (vs. 6144 for dot0).
  // - dot0 has the larger output tile and dominates registers: 32 accumulator
  //   registers per thread (32 * 64 / 64) plus base kernel-state overhead
  //   (vs. 8 accumulator registers for dot1), staying below 64.
  EXPECT_EQ(result.shared_memory_per_block_bytes, 12288);
  EXPECT_GT(result.registers_per_thread, 32);
  EXPECT_LT(result.registers_per_thread, 64);

  const HloDotInstruction* dot1 = Cast<HloDotInstruction>(
      module->entry_computation()->root_instruction()->fused_expression_root());
  const HloDotInstruction* dot0 = Cast<HloDotInstruction>(dot1->operand(0));
  ASSERT_OK_AND_ASSIGN(
      dot_model::ComputeAndFlops dot0_compute,
      dot_model::CalculateComputeTimeWithTileAndWaveQuantization(
          dot_model::DotProblemInfo(*dot0),
          dot_model::DotTileSize{/*m=*/32, /*n=*/64, /*k=*/16, /*b=*/1},
          device_info_));
  ASSERT_OK_AND_ASSIGN(
      dot_model::ComputeAndFlops dot1_compute,
      dot_model::CalculateComputeTimeWithTileAndWaveQuantization(
          dot_model::DotProblemInfo(*dot1),
          dot_model::DotTileSize{/*m=*/32, /*n=*/16, /*k=*/64, /*b=*/1},
          device_info_));
  EXPECT_EQ(result.compute_time,
            dot0_compute.compute_time + dot1_compute.compute_time);
  // 6 K-loop iterations in total: 64 / 16 = 4 (dot0) + 128 / 64 = 2 (dot1).
  EXPECT_EQ(result.exec_time, result.read_time + result.write_time +
                                  result.compute_time +
                                  6 * dot_model::kLoopLatencyTax);
  constexpr int64_t kParam0SizeBytes = 128 * 64 * 4;
  constexpr int64_t kParam1SizeBytes = 64 * 128 * 4;
  constexpr int64_t kParam2SizeBytes = 128 * 32 * 4;
  EstimateRunTimeData expected_roofline_estimates = result;
  expected_roofline_estimates.flops =
      dot0_compute.flops_with_wave_quant + dot1_compute.flops_with_wave_quant;
  expected_roofline_estimates.bytes_read =
      kParam0SizeBytes + kParam1SizeBytes + kParam2SizeBytes;
  EXPECT_DOUBLE_EQ(
      result.compute_utilization,
      dot_model::CalculateComputeUtilization(expected_roofline_estimates,
                                             device_info_, PrimitiveType::F32));
  EXPECT_DOUBLE_EQ(result.memory_utilization,
                   dot_model::CalculateMemoryUtilization(
                       expected_roofline_estimates, device_info_));
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_DotPipeliningAndL2) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
dot_fusion {
  p0 = bf16[512, 2048] parameter(0)
  p1 = bf16[2048, 512] parameter(1)
  ROOT dot = bf16[512, 512] dot(p0, p1), lhs_contracting_dims={1},
    rhs_contracting_dims={0}, backend_config={sizes:[64]}
}
ENTRY main {
  p0 = bf16[512, 2048] parameter(0)
  p1 = bf16[2048, 512] parameter(1)
  ROOT fusion = bf16[512, 512] fusion(p0, p1), kind=kCustom, calls=dot_fusion
})"));

  std::unique_ptr<HloFusionAdaptor> adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  auto estimate = [&](int num_stages) {
    return indexing_cost_model_.EstimateRunTimeForTiledFusion(
        *adaptor, BlockLevelParameters{/*output_tile_sizes=*/{{32, 16}},
                                       /*num_warps=*/4,
                                       /*num_ctas=*/1,
                                       /*num_stages=*/num_stages});
  };
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData stage1_result,
                       estimate(/*num_stages=*/1));
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData stage4_result,
                       estimate(/*num_stages=*/4));

  EXPECT_EQ(stage4_result.shared_memory_per_block_bytes,
            4 * stage1_result.shared_memory_per_block_bytes);
  // Pipelining reduces exec_time for the same FLOPs and HBM bytes, increasing
  // utilization.
  EXPECT_GT(stage4_result.compute_utilization,
            stage1_result.compute_utilization);
  EXPECT_GT(stage4_result.memory_utilization, stage1_result.memory_utilization);
  // Software pipelining (num_stages = 4) overlaps HBM reads with compute,
  // dropping mainloop time below L2 time.
  EXPECT_EQ(stage4_result.compute_time, stage1_result.compute_time);
  EXPECT_EQ(stage4_result.read_time, stage1_result.read_time);
  EXPECT_LT(stage4_result.exec_time, stage1_result.exec_time);
  EXPECT_EQ(stage4_result.exec_time,
            dot_model::CalculateL2Time(/*k_loop_iterations=*/32, device_info_,
                                       stage4_result.l2_bytes_read,
                                       /*is_tma_allowed=*/false));
}

TEST_F(
    GpuIndexingPerformanceModelTest,
    EstimateRunTimeForTiledFusion_DotHbmCapIsMinOfCoalescingAndTransferSize) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
dot_fusion {
  p0 = bf16[512, 2048] parameter(0)
  p1 = bf16[2048, 512] parameter(1)
  ROOT dot = bf16[512, 512] dot(p0, p1), lhs_contracting_dims={1},
    rhs_contracting_dims={0}, backend_config={sizes:[64]}
}
ENTRY main {
  p0 = bf16[512, 2048] parameter(0)
  p1 = bf16[2048, 512] parameter(1)
  ROOT fusion = bf16[512, 512] fusion(p0, p1), kind=kCustom, calls=dot_fusion
})"));

  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData result,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *HloFusionAdaptor::ForInstruction(
              module->entry_computation()->root_instruction()),
          BlockLevelParameters{/*output_tile_sizes=*/{{32, 16}},
                               /*num_warps=*/4,
                               /*num_ctas=*/1,
                               /*num_stages=*/1}));
  constexpr int64_t kNetBytesRead = 2 * (512 * 2048 + 2048 * 512);
  constexpr int64_t kBytesWritten = 2 * 512 * 512;
  float expected_hbm_bw = dot_model::GetEffectiveHbmBandwidth(
      kNetBytesRead + kBytesWritten, device_info_);
  // `p1` and output tiles read 32 contiguous bytes (coalescing 0.5), but for
  // 4.5 MiB of traffic the transfer-size fraction is lower, so `std::min` picks
  // it for every access.
  ASSERT_LT(expected_hbm_bw, 0.5 * device_info_.memory_bandwidth());
  EXPECT_NEAR(absl::ToDoubleNanoseconds(result.read_time),
              absl::ToDoubleNanoseconds(
                  absl::Seconds(1.0 * kNetBytesRead / expected_hbm_bw)),
              1.0);
  EXPECT_NEAR(absl::ToDoubleNanoseconds(result.write_time),
              absl::ToDoubleNanoseconds(
                  absl::Seconds(1.0 * kBytesWritten / expected_hbm_bw)),
              1.0);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_BatchedDotWideningPrologueL2Traffic) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m
dot_fusion {
  p0 = s8[2, 2048, 4096] parameter(0)
  cvt = bf16[2, 2048, 4096] convert(p0)
  p1 = bf16[2, 4096, 2048] parameter(1)
  ROOT dot = bf16[2, 2048, 2048] dot(cvt, p1), lhs_batch_dims={0},
    rhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_contracting_dims={1},
    backend_config={sizes:[64]}
}
ENTRY main {
  p0 = s8[2, 2048, 4096] parameter(0)
  p1 = bf16[2, 4096, 2048] parameter(1)
  ROOT fusion = bf16[2, 2048, 2048] fusion(p0, p1), kind=kCustom,
    calls=dot_fusion
})"));

  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData result,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *HloFusionAdaptor::ForInstruction(
              module->entry_computation()->root_instruction()),
          BlockLevelParameters{/*output_tile_sizes=*/{{1, 32, 16}},
                               /*num_warps=*/4,
                               /*num_ctas=*/1,
                               /*num_stages=*/3}));
  // 2 * 64 * 128 = 16384 blocks, each with batch tile 1. Per block the K loop
  // reads 32 * 4096 (p0) + 4096 * 16 (p1) elements: 2 GiB (p0: s8) + 2 GiB
  // (p1: bf16) in total. At the dot's operand types `cvt` is bf16, so the floor
  // is 4 + 2 = 6 GiB.
  // TODO(b/581269931): Expect 4 GiB L2 traffic plus in-register convert compute
  // once prologue convert cost is modeled directly.
  EXPECT_EQ(result.l2_bytes_read, int64_t{4} << 30);
  EXPECT_EQ(result.exec_time,
            dot_model::CalculateL2Time(/*k_loop_iterations=*/64, device_info_,
                                       /*l2_bytes=*/int64_t{6} << 30,
                                       /*is_tma_allowed=*/false));

  // p0 and the output are 16 MiB, p1 is 32 MiB. `p0` tiles read 64 contiguous
  // bytes (fully coalesced), so the transfer-size fraction caps them. `p1` and
  // output tiles read 32 contiguous bytes (coalescing 0.5), below that
  // fraction.
  constexpr int64_t kMiB = int64_t{1} << 20;
  double peak_bw = device_info_.memory_bandwidth();
  double transfer_fraction =
      dot_model::GetEffectiveHbmBandwidth(64 * kMiB, device_info_) / peak_bw;
  ASSERT_GT(transfer_fraction, 0.5);
  EXPECT_NEAR(absl::ToDoubleNanoseconds(result.read_time),
              absl::ToDoubleNanoseconds(
                  absl::Seconds(16 * kMiB / (transfer_fraction * peak_bw) +
                                32 * kMiB / (0.5 * peak_bw))),
              1.0);
  EXPECT_NEAR(
      absl::ToDoubleNanoseconds(result.write_time),
      absl::ToDoubleNanoseconds(absl::Seconds(16 * kMiB / (0.5 * peak_bw))),
      1.0);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_ScanWithEpilogue) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  p0 = f32[64] parameter(0)
  p1 = f32[64] parameter(1)
  add = f32[64] add(p0, p1)
  ROOT tuple = (f32[64], f32[64]) tuple(add, add)
}

scan_fusion {
  p0 = f32[64,1024] parameter(0)
  p1 = f32[64,1024] parameter(1)
  init = f32[64] parameter(2)
  scan = (f32[64,1024], f32[64]) scan(p0, init), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add
  gte = f32[64,1024] get-tuple-element(scan), index=0
  ROOT add = f32[64,1024] add(gte, p1)
}

ENTRY main {
  p0 = f32[64,1024] parameter(0)
  p1 = f32[64,1024] parameter(1)
  init = f32[64] parameter(2)
  ROOT fusion = f32[64,1024] fusion(p0, p1, init), kind=kCustom, calls=scan_fusion
})"));

  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  BlockLevelParameters block_level_parameters;
  block_level_parameters.output_tile_sizes = {{1}};
  block_level_parameters.sequential_tile_sizes = {128};
  block_level_parameters.num_warps = 4;
  ASSERT_OK_AND_ASSIGN(auto result,
                       indexing_cost_model_.EstimateRunTimeForTiledFusion(
                           *fusion_adaptor, block_level_parameters));

  // One block per row, each block loops 1024 / 128 = 8 times over the scan
  // dimension. The scan and its epilogue are executed on every iteration.
  int64_t num_blocks = 64;
  int64_t num_root_tile_executions = num_blocks * 8;

  // The flops contribution for a single instruction is calculated as:
  // flops_per_element * padded_tile_size * num_blocks_cur_hlo
  EXPECT_EQ(result.flops,
            3 * 128 * num_root_tile_executions        // ==> %scan
                + 3 * 128 * num_root_tile_executions  // ==> %add
  );
  // The bytes read contribution for a single instruction is calculated as:
  // element_type_size * tile_size * num_blocks_cur_hlo
  EXPECT_EQ(result.bytes_read,
            4 * 128 * num_root_tile_executions        // ==> %p0
                + 4 * 128 * num_root_tile_executions  // ==> %p1
                + 4 * 1 * num_root_tile_executions    // ==> %init
  );
  EXPECT_EQ(result.bytes_written, 4 * 64 * 1024);
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindBestTilingForFusionAsync_RowLocalScanGetsSingleTileOnB200) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  p0 = f16[2,3] parameter(0)
  p1 = f16[2,3] parameter(1)
  sum = f16[2,3] add(p0, p1)
  ROOT tuple = (f16[2,3], f16[2,3]) tuple(sum, sum)
}

scan_fusion {
  p0 = f16[2,3,3] parameter(0)
  c0 = f16[] constant(0)
  init = f16[2,3] broadcast(c0), dimensions={}
  scan = (f16[2,3,3], f16[2,3]) scan(p0, init), dimensions={2},
    num_carries=1, is_associative=true, to_apply=add
  ROOT gte = f16[2,3,3] get-tuple-element(scan), index=0
}

ENTRY main {
  p0 = f16[2,3,3] parameter(0)
  ROOT fusion = f16[2,3,3] fusion(p0), kind=kCustom, calls=scan_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})"));

  se::DeviceDescription b200_device_info =
      TestGpuDeviceInfo::B200SXMDeviceInfo();
  HloFusionAnalysisCache b200_analysis_cache(b200_device_info);
  GpuPerformanceModelWithIndexingAnalysis b200_cost_model(
      &b200_device_info, &b200_analysis_cache,
      HloCostAnalysis::DefaultShapeSize,
      /*enable_same_shape_multi_output_fusion=*/false,
      &symbolic_expr_context_pool_);

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(auto tiled_runtime_data_or_error,
                       b200_cost_model
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  ASSERT_TRUE(
      std::holds_alternative<TiledRunTimeData>(tiled_runtime_data_or_error));
  const TiledRunTimeData& tiled_runtime_data =
      std::get<TiledRunTimeData>(tiled_runtime_data_or_error);
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.sequential_tile_sizes,
              ElementsAre(4));
}

TEST_F(
    GpuIndexingPerformanceModelTest,
    TryFindBestTilingForFusionAsync_UntiledReduceHasEmptySequentialTileSizes) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

reduce_fusion {
  p0 = f32[64,1024] parameter(0)
  init = f32[] constant(0)
  ROOT reduce = f32[64] reduce(p0, init), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[64,1024] parameter(0)
  ROOT fusion = f32[64] fusion(p0), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})"));

  const HloInstruction* root = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(auto tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  ASSERT_TRUE(
      std::holds_alternative<TiledRunTimeData>(tiled_runtime_data_or_error));
  const TiledRunTimeData& tiled_runtime_data =
      std::get<TiledRunTimeData>(tiled_runtime_data_or_error);
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.sequential_tile_sizes,
              IsEmpty());
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindBestTilingForFusionAsync_ConcatenatePaddedFullExtent) {
  // Slice of size 100 along a concat whose first operand has size 128 emits
  // `128 % ts == 0`. Unpadded 100 does not divide 128, but padded 128 does;
  // checking constraints on padded sizes preserves the valid 128 tile.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

reduce_fusion {
  p0 = f32[16,128] parameter(0)
  p1 = f32[16,128] parameter(1)
  concat = f32[16,256] concatenate(p0, p1), dimensions={1}
  sliced = f32[16,100] slice(concat), slice={[0:16], [0:100]}
  init = f32[] constant(0)
  ROOT reduce = f32[16] reduce(sliced, init), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[16,128] parameter(0)
  p1 = f32[16,128] parameter(1)
  ROOT fusion = f32[16] fusion(p0, p1), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  ASSERT_TRUE(
      std::holds_alternative<TiledRunTimeData>(tiled_runtime_data_or_error));
  const TiledRunTimeData& tiled_runtime_data =
      std::get<TiledRunTimeData>(tiled_runtime_data_or_error);
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.sequential_tile_sizes,
              IsEmpty());
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindTopKBestTilingsForFusionAsync_ParallelConcatenateAlignment) {
  // Parallel concat dim has operand sizes 24 and 40 (gcd = 8), so every
  // returned tiling must have a dim-1 tile size dividing 8.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

concat_fusion {
  p0 = f32[16,24] parameter(0)
  p1 = f32[16,40] parameter(1)
  ROOT concat = f32[16,64] concatenate(p0, p1), dimensions={1}
}

ENTRY main {
  p0 = f32[16,24] parameter(0)
  p1 = f32[16,40] parameter(1)
  ROOT fusion = f32[16,64] fusion(p0, p1), kind=kCustom, calls=concat_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(
      TopKTiledRunTimeDataOrError top_k_or_error,
      indexing_cost_model_
          .TryFindTopKBestTilingsForFusionAsync(
              *HloFusionAdaptor::ForInstruction(root), /*top_k=*/1000)
          .Await());
  ASSERT_TRUE((std::holds_alternative<absl::InlinedVector<TiledRunTimeData, 4>>(
      top_k_or_error)));
  const auto& candidates =
      std::get<absl::InlinedVector<TiledRunTimeData, 4>>(top_k_or_error);
  auto output_tiles_are = [](auto matcher) {
    return Field(&TiledRunTimeData::block_level_parameters,
                 Field(&BlockLevelParameters::output_tile_sizes, matcher));
  };
  EXPECT_THAT(
      candidates,
      Each(output_tiles_are(ElementsAre(ElementsAre(_, AnyOf(1, 2, 4, 8))))));
  EXPECT_THAT(candidates,
              Contains(output_tiles_are(ElementsAre(ElementsAre(_, 8)))));
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindTopKBestTilingsForFusionAsync_ForbidsWhenSymbolicTilingFails) {
  // `fft` passes `TilingSpace::Create` but fails symbolic
  // `TiledHloComputation::Tile` in `PropagateTileToInput`, which must return
  // `FusionDecision::Forbid` rather than an error status.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fft_fusion {
  p0 = c64[16,32] parameter(0)
  ROOT fft = c64[16,32] fft(p0), fft_type=FFT, fft_length={32}
}

ENTRY main {
  p0 = c64[16,32] parameter(0)
  ROOT fusion = c64[16,32] fusion(p0), kind=kCustom, calls=fft_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(
      TopKTiledRunTimeDataOrError top_k_or_error,
      indexing_cost_model_
          .TryFindTopKBestTilingsForFusionAsync(
              *HloFusionAdaptor::ForInstruction(root), /*top_k=*/8)
          .Await());
  ASSERT_TRUE(std::holds_alternative<FusionDecision>(top_k_or_error));
  const FusionDecision& decision = std::get<FusionDecision>(top_k_or_error);
  EXPECT_TRUE(decision.IsForbidden());
  EXPECT_THAT(decision.Explain(), HasSubstr("fft"));
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindBestTilingForFusionAsync_ReduceAlongConcatenateIsTiled) {
  // The reduction dimension concatenates operands of sizes 24 and 40. A tile
  // of 8 elements is the largest one that never covers both.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

reduce_fusion {
  p0 = f32[64,24] parameter(0)
  p1 = f32[64,40] parameter(1)
  concat = f32[64,64] concatenate(p0, p1), dimensions={1}
  abs = f32[64,64] abs(concat)
  init = f32[] constant(0)
  ROOT reduce = f32[64] reduce(abs, init), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[64,24] parameter(0)
  p1 = f32[64,40] parameter(1)
  ROOT fusion = f32[64] fusion(p0, p1), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  ASSERT_TRUE(
      std::holds_alternative<TiledRunTimeData>(tiled_runtime_data_or_error));
  const TiledRunTimeData& tiled_runtime_data =
      std::get<TiledRunTimeData>(tiled_runtime_data_or_error);
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.sequential_tile_sizes,
              ElementsAre(8));
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindBestTilingForFusionAsync_ReduceAlongSlicedConcatenateIsTiled) {
  // Slice starts at offset 4 within operand 0 (size 24), leaving 20 elements
  // before the operand boundary. The largest power-of-two divisor of 20 is 4.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

reduce_fusion {
  p0 = f32[64,24] parameter(0)
  p1 = f32[64,40] parameter(1)
  concat = f32[64,64] concatenate(p0, p1), dimensions={1}
  sliced = f32[64,60] slice(concat), slice={[0:64], [4:64]}
  init = f32[] constant(0)
  ROOT reduce = f32[64] reduce(sliced, init), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[64,24] parameter(0)
  p1 = f32[64,40] parameter(1)
  ROOT fusion = f32[64] fusion(p0, p1), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  ASSERT_TRUE(
      std::holds_alternative<TiledRunTimeData>(tiled_runtime_data_or_error));
  const TiledRunTimeData& tiled_runtime_data =
      std::get<TiledRunTimeData>(tiled_runtime_data_or_error);
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.sequential_tile_sizes,
              ElementsAre(4));
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindBestTilingForFusionAsync_ReduceAlongPaddedConcatenateIsTiled) {
  // Low padding of 4 gives base_offset = -4 and remaining_size = 28. The
  // largest power-of-two dividing both -4 and 28 is 4.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

reduce_fusion {
  p0 = f32[64,24] parameter(0)
  p1 = f32[64,40] parameter(1)
  concat = f32[64,64] concatenate(p0, p1), dimensions={1}
  pad_val = f32[] constant(0)
  padded = f32[64,68] pad(concat, pad_val), padding=0_0x4_0
  init = f32[] constant(0)
  ROOT reduce = f32[64] reduce(padded, init), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[64,24] parameter(0)
  p1 = f32[64,40] parameter(1)
  ROOT fusion = f32[64] fusion(p0, p1), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  ASSERT_TRUE(
      std::holds_alternative<TiledRunTimeData>(tiled_runtime_data_or_error));
  const TiledRunTimeData& tiled_runtime_data =
      std::get<TiledRunTimeData>(tiled_runtime_data_or_error);
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.sequential_tile_sizes,
              ElementsAre(4));
}

TEST_F(
    GpuIndexingPerformanceModelTest,
    TryFindBestTilingForFusionAsync_ReduceAlongTransposedConcatenateIsTiled) {
  // Concatenate along dim 0 (sizes 24 and 40), then transpose to dim 1 and
  // reduce along dim 1. Largest valid power-of-two tile size is 8.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

reduce_fusion {
  p0 = f32[24,64] parameter(0)
  p1 = f32[40,64] parameter(1)
  concat = f32[64,64] concatenate(p0, p1), dimensions={0}
  transposed = f32[64,64] transpose(concat), dimensions={1,0}
  init = f32[] constant(0)
  ROOT reduce = f32[64] reduce(transposed, init), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[24,64] parameter(0)
  p1 = f32[40,64] parameter(1)
  ROOT fusion = f32[64] fusion(p0, p1), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  ASSERT_TRUE(
      std::holds_alternative<TiledRunTimeData>(tiled_runtime_data_or_error));
  const TiledRunTimeData& tiled_runtime_data =
      std::get<TiledRunTimeData>(tiled_runtime_data_or_error);
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.sequential_tile_sizes,
              ElementsAre(8));
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindBestTilingForFusionAsync_ReduceAlongReversedConcatenateFallback) {
  // TODO(b/592958831): Reverse produces a base_offset expression depending on
  // s_r, which is not yet emitted as a symbolic ConstraintExpression and falls
  // back to concrete VerifyConcatenateAlignment (so untiled reduction is
  // rejected).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

reduce_fusion {
  p0 = f32[64,24] parameter(0)
  p1 = f32[64,40] parameter(1)
  concat = f32[64,64] concatenate(p0, p1), dimensions={1}
  reversed = f32[64,64] reverse(concat), dimensions={1}
  init = f32[] constant(0)
  ROOT reduce = f32[64] reduce(reversed, init), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[64,24] parameter(0)
  p1 = f32[64,40] parameter(1)
  ROOT fusion = f32[64] fusion(p0, p1), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  EXPECT_TRUE(
      std::holds_alternative<FusionDecision>(tiled_runtime_data_or_error));
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindBestTilingForFusionAsync_Bf16SumReduceAlongConcatenateRejected) {
  // bf16 sum reductions must not be tiled into loops due to precision loss,
  // and untiled reduction crosses the concat boundary, so no valid tiling
  // exists.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = bf16[] parameter(0)
  p1 = bf16[] parameter(1)
  ROOT add = bf16[] add(p0, p1)
}

reduce_fusion {
  p0 = bf16[64,24] parameter(0)
  p1 = bf16[64,40] parameter(1)
  concat = bf16[64,64] concatenate(p0, p1), dimensions={1}
  init = bf16[] constant(0)
  ROOT reduce = bf16[64] reduce(concat, init), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = bf16[64,24] parameter(0)
  p1 = bf16[64,40] parameter(1)
  ROOT fusion = bf16[64] fusion(p0, p1), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  EXPECT_TRUE(
      std::holds_alternative<FusionDecision>(tiled_runtime_data_or_error));
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindBestTilingForFusionAsync_NestedReduceAlongConcatenateIsTiled) {
  // Inner reduce reduces dim 1 (unconstrained, size 64); outer reduce reduces
  // dim 0 across concatenate operands of sizes 24 and 40 (gcd = 8).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

reduce_fusion {
  p0 = f32[24,64] parameter(0)
  p1 = f32[40,64] parameter(1)
  concat = f32[64,64] concatenate(p0, p1), dimensions={0}
  init = f32[] constant(0)
  r1 = f32[64] reduce(concat, init), dimensions={1}, to_apply=add
  ROOT r2 = f32[] reduce(r1, init), dimensions={0}, to_apply=add
}

ENTRY main {
  p0 = f32[24,64] parameter(0)
  p1 = f32[40,64] parameter(1)
  ROOT fusion = f32[] fusion(p0, p1), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  ASSERT_TRUE(
      std::holds_alternative<TiledRunTimeData>(tiled_runtime_data_or_error));
  const TiledRunTimeData& tiled_runtime_data =
      std::get<TiledRunTimeData>(tiled_runtime_data_or_error);
  // Dimensions in TilingSpace are added in reverse post-order: r2's reduction
  // dim (constrained to 8 by concat), then r1's reduction dim (untiled 64).
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.sequential_tile_sizes,
              ElementsAre(8, 64));
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindBestTilingForFusionAsync_CollapsingReshapeOfConcatFallback) {
  // TODO(b/592958831): Collapsing reshape `[2, 64] -> [128]` propagates
  // backward as kExpandShape whose symbolic tile_size_expr depends on tile ID
  // `d_0`, so symbolic constraint emission skips it and falls back to concrete
  // validation (untiled reduction is rejected).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

reduce_fusion {
  p0 = f32[2,24] parameter(0)
  p1 = f32[2,40] parameter(1)
  concat = f32[2,64] concatenate(p0, p1), dimensions={1}
  reshaped = f32[128] reshape(concat)
  init = f32[] constant(0)
  ROOT reduce = f32[] reduce(reshaped, init), dimensions={0}, to_apply=add
}

ENTRY main {
  p0 = f32[2,24] parameter(0)
  p1 = f32[2,40] parameter(1)
  ROOT fusion = f32[] fusion(p0, p1), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  EXPECT_TRUE(
      std::holds_alternative<FusionDecision>(tiled_runtime_data_or_error));
}

TEST_F(
    GpuIndexingPerformanceModelTest,
    TryFindBestTilingForFusionAsync_MixedVariadicBf16SumAlongConcatRejected) {
  // Variadic reduction with output 0 in f32 and output 1 in bf16: the bf16
  // leaf must still forbid tiling the sum reduction into a loop.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add_pair {
  a0 = f32[] parameter(0)
  a1 = bf16[] parameter(1)
  b0 = f32[] parameter(2)
  b1 = bf16[] parameter(3)
  sum0 = f32[] add(a0, b0)
  sum1 = bf16[] add(a1, b1)
  ROOT t = (f32[], bf16[]) tuple(sum0, sum1)
}

reduce_fusion {
  p0 = f32[64,24] parameter(0)
  p1 = f32[64,40] parameter(1)
  q0 = bf16[64,24] parameter(2)
  q1 = bf16[64,40] parameter(3)
  c_f32 = f32[64,64] concatenate(p0, p1), dimensions={1}
  c_bf16 = bf16[64,64] concatenate(q0, q1), dimensions={1}
  init0 = f32[] constant(0)
  init1 = bf16[] constant(0)
  ROOT reduce = (f32[64], bf16[64]) reduce(c_f32, c_bf16, init0, init1),
    dimensions={1}, to_apply=add_pair
}

ENTRY main {
  p0 = f32[64,24] parameter(0)
  p1 = f32[64,40] parameter(1)
  q0 = bf16[64,24] parameter(2)
  q1 = bf16[64,40] parameter(3)
  ROOT fusion = (f32[64], bf16[64]) fusion(p0, p1, q0, q1), kind=kCustom,
    calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  EXPECT_TRUE(
      std::holds_alternative<FusionDecision>(tiled_runtime_data_or_error));
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindBestTilingForFusionAsync_StridedReduceAlongConcatenateIsTiled) {
  // Strided reduction along dim 0 (reduction_size = 256 > 64,
  // minor_parallel_elements = 64 >= 32) over concat(120, 136) -> gcd = 8,
  // exercising SelectReductionTileSizes's strided branch (tiled_size = 16 >=
  // largest_size = 8 -> picks 8).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

reduce_fusion {
  p0 = f32[120,64] parameter(0)
  p1 = f32[136,64] parameter(1)
  concat = f32[256,64] concatenate(p0, p1), dimensions={0}
  init = f32[] constant(0)
  ROOT reduce = f32[64] reduce(concat, init), dimensions={0}, to_apply=add
}

ENTRY main {
  p0 = f32[120,64] parameter(0)
  p1 = f32[136,64] parameter(1)
  ROOT fusion = f32[64] fusion(p0, p1), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  ASSERT_TRUE(
      std::holds_alternative<TiledRunTimeData>(tiled_runtime_data_or_error));
  const TiledRunTimeData& tiled_runtime_data =
      std::get<TiledRunTimeData>(tiled_runtime_data_or_error);
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.sequential_tile_sizes,
              ElementsAre(8));
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindBestTilingForFusionAsync_NonPow2ReduceSatisfiedByPaddedFullSize) {
  // Slice of size 48 along concat([64, 64], [64, 64]) emits `64 % ts == 0`.
  // padded_full_size = 64 satisfies `64 % 64 == 0`, so returning
  // padded_full_size directly preserves the valid untiled reduction.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

reduce_fusion {
  p0 = f32[64,64] parameter(0)
  p1 = f32[64,64] parameter(1)
  concat = f32[64,128] concatenate(p0, p1), dimensions={1}
  sliced = f32[64,48] slice(concat), slice={[0:64], [0:48]}
  init = f32[] constant(0)
  ROOT reduce = f32[64] reduce(sliced, init), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[64,64] parameter(0)
  p1 = f32[64,64] parameter(1)
  ROOT fusion = f32[64] fusion(p0, p1), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  ASSERT_TRUE(
      std::holds_alternative<TiledRunTimeData>(tiled_runtime_data_or_error));
  const TiledRunTimeData& tiled_runtime_data =
      std::get<TiledRunTimeData>(tiled_runtime_data_or_error);
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.sequential_tile_sizes,
              IsEmpty());
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindBestTilingForFusionAsync_ReduceBelowMinTileSizeFloorRejected) {
  // Concatenate operands of sizes 10 and 14 along the reduction dimension have
  // gcd = 2, so the largest power-of-two tile size satisfying the constraints
  // is 2, which is below the minimum reduction tile size floor (4).
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

reduce_fusion {
  p0 = f32[64,10] parameter(0)
  p1 = f32[64,14] parameter(1)
  concat = f32[64,24] concatenate(p0, p1), dimensions={1}
  init = f32[] constant(0)
  ROOT reduce = f32[64] reduce(concat, init), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[64,10] parameter(0)
  p1 = f32[64,14] parameter(1)
  ROOT fusion = f32[64] fusion(p0, p1), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  EXPECT_TRUE(
      std::holds_alternative<FusionDecision>(tiled_runtime_data_or_error));
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindBestTilingForFusionAsync_TinyUntiledReduceSucceeds) {
  // Unconstrained reduction with reduction_size == 2 (< min reduction tile size
  // floor) still succeeds untiled.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

reduce_fusion {
  p0 = f32[64,2] parameter(0)
  init = f32[] constant(0)
  ROOT reduce = f32[64] reduce(p0, init), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[64,2] parameter(0)
  ROOT fusion = f32[64] fusion(p0), kind=kCustom, calls=reduce_fusion,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                       indexing_cost_model_
                           .TryFindBestTilingForFusionAsync(
                               *HloFusionAdaptor::ForInstruction(root))
                           .Await());
  ASSERT_TRUE(
      std::holds_alternative<TiledRunTimeData>(tiled_runtime_data_or_error));
  const TiledRunTimeData& tiled_runtime_data =
      std::get<TiledRunTimeData>(tiled_runtime_data_or_error);
  EXPECT_THAT(tiled_runtime_data.block_level_parameters.sequential_tile_sizes,
              IsEmpty());
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_DotWithEpilogue) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY main {
  p0 = bf16[512, 2048] parameter(0)
  p1 = bf16[2048, 512] parameter(1)
  p2 = bf16[512, 512] parameter(2)
  dot = bf16[512, 512] dot(p0, p1), lhs_contracting_dims={1},
    rhs_contracting_dims={0}, backend_config={sizes:[64]}
  exp = bf16[512, 512] exponential(dot)
  ROOT add = bf16[512, 512] add(dot, p2)
})"));
  const HloInstruction* dot =
      module->entry_computation()->GetInstructionWithName("dot");
  const HloInstruction* exp =
      module->entry_computation()->GetInstructionWithName("exp");
  const HloInstruction* add = module->entry_computation()->root_instruction();
  BlockLevelParameters stage4_params{/*output_tile_sizes=*/{{64, 64}},
                                     /*num_warps=*/4,
                                     /*num_ctas=*/1,
                                     /*num_stages=*/4};
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData dot_result,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *HloFusionAdaptor::ForInstruction(dot), stage4_params));
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData compute_only_epilogue_result,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *HloFusionAdaptor::ForProducerConsumer(dot, exp), stage4_params));
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData epilogue_with_memory_read_result,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *HloFusionAdaptor::ForProducerConsumer(dot, add), stage4_params));
  EXPECT_GT(compute_only_epilogue_result.flops, dot_result.flops);
  EXPECT_EQ(compute_only_epilogue_result.bytes_read, dot_result.bytes_read);
  EXPECT_EQ(compute_only_epilogue_result.exec_time, dot_result.exec_time);
  EXPECT_EQ(epilogue_with_memory_read_result.bytes_read,
            dot_result.bytes_read + 512 * 512 * 2);
  EXPECT_EQ(epilogue_with_memory_read_result.l2_bytes_read,
            dot_result.l2_bytes_read);
  EXPECT_GT(epilogue_with_memory_read_result.read_time,
            compute_only_epilogue_result.read_time);
  EXPECT_GT(epilogue_with_memory_read_result.exec_time,
            compute_only_epilogue_result.exec_time);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_UnsupportedDotReadsOperands) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY main {
  p0 = bf16[2, 512, 512] parameter(0)
  p1 = bf16[512, 2048] parameter(1)
  ROOT d = bf16[2, 512, 2048] dot(p0, p1), lhs_contracting_dims={2},
    rhs_contracting_dims={0}, backend_config={sizes:[32]}
})"));
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData result,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *HloFusionAdaptor::ForInstruction(
              module->entry_computation()->root_instruction()),
          BlockLevelParameters{/*output_tile_sizes=*/{{1, 64, 128}},
                               /*num_warps=*/4,
                               /*num_ctas=*/1,
                               /*num_stages=*/3}));
  // Multiple non-contracting dimensions are unsupported by BuildDotEstimates,
  // so the !has_dot fallback must still charge the dot's operand reads.
  constexpr int64_t kOperandBytes = (2 * 512 * 512 + 512 * 2048) * 2;
  EXPECT_GE(result.read_time, absl::Seconds(static_cast<double>(kOperandBytes) /
                                            device_info_.memory_bandwidth()));
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_ConcatOperandMultipliesSharedMemory) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY main {
  p0_a = bf16[256, 2048] parameter(0)
  p0_b = bf16[256, 2048] parameter(1)
  p1 = bf16[2048, 512] parameter(2)
  cat = bf16[512, 2048] concatenate(p0_a, p0_b), dimensions={0}
  ROOT dot = bf16[512, 512] dot(cat, p1), lhs_contracting_dims={1},
    rhs_contracting_dims={0}, backend_config={sizes:[64]}
})"));
  const HloInstruction* cat =
      module->entry_computation()->GetInstructionWithName("cat");
  const HloInstruction* dot = module->entry_computation()->root_instruction();
  auto estimate = [&](const HloFusionAdaptor& fusion, int num_stages) {
    return indexing_cost_model_.EstimateRunTimeForTiledFusion(
        fusion, BlockLevelParameters{/*output_tile_sizes=*/{{64, 64}},
                                     /*num_warps=*/4,
                                     /*num_ctas=*/1,
                                     /*num_stages=*/num_stages});
  };
  auto dot_fusion = HloFusionAdaptor::ForInstruction(dot);
  auto concat_dot_fusion = HloFusionAdaptor::ForProducerConsumer(cat, dot);
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData plain, estimate(*dot_fusion, 3));
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData concat,
                       estimate(*concat_dot_fusion, 3));
  // Triton unswitches the K-loop into one copy per concatenate operand.
  EXPECT_EQ(concat.shared_memory_per_block_bytes,
            2 * plain.shared_memory_per_block_bytes);

  // Without pipelining there is a single set of transient tiles.
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData plain_s1, estimate(*dot_fusion, 1));
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData concat_s1,
                       estimate(*concat_dot_fusion, 1));
  EXPECT_EQ(concat_s1.shared_memory_per_block_bytes,
            plain_s1.shared_memory_per_block_bytes);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_DotSharedMemoryOverLimitIsInfinite) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY main {
  p0_a = bf16[1024, 4096] parameter(0)
  p0_b = bf16[1024, 4096] parameter(1)
  p0_c = bf16[1024, 4096] parameter(2)
  p1 = bf16[4096, 1024] parameter(3)
  cat = bf16[3072, 4096] concatenate(p0_a, p0_b, p0_c), dimensions={0}
  ROOT d = bf16[3072, 1024] dot(cat, p1), lhs_contracting_dims={1},
    rhs_contracting_dims={0}, backend_config={sizes:[64]}
})"));
  const HloInstruction* cat =
      module->entry_computation()->GetInstructionWithName("cat");
  const HloInstruction* dot = module->entry_computation()->root_instruction();
  auto estimate = [&](int num_stages) {
    return indexing_cost_model_.EstimateRunTimeForTiledFusion(
        *HloFusionAdaptor::ForProducerConsumer(cat, dot),
        BlockLevelParameters{/*output_tile_sizes=*/{{128, 128}},
                             /*num_warps=*/4,
                             /*num_ctas=*/1,
                             /*num_stages=*/num_stages});
  };
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData fits, estimate(/*num_stages=*/1));
  EXPECT_FALSE(fits.IsInfinite());

  // 3 loop copies * 3 stages * (16 KiB + 16 KiB) = 288 KiB exceeds the 99 KiB
  // per-block opt-in shared-memory limit on RTX A6000 (whereas 1 copy = 96 KiB
  // would fit).
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData over_limit,
                       estimate(/*num_stages=*/3));
  EXPECT_TRUE(over_limit.IsInfinite());
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_DotPrologueComputeInMainloop) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY main {
  p0 = f32[512, 2048] parameter(0)
  p1 = f32[2048, 512] parameter(1)
  e0 = f32[512, 2048] exponential(p0)
  ROOT d = f32[512, 512] dot(e0, p1), lhs_contracting_dims={1},
    rhs_contracting_dims={0}, backend_config={sizes:[64]}
})"));
  const HloInstruction* exp_instr =
      module->entry_computation()->GetInstructionWithName("e0");
  const HloInstruction* dot = module->entry_computation()->root_instruction();
  auto plain_fusion = HloFusionAdaptor::ForInstruction(dot);
  auto exp_fusion = HloFusionAdaptor::ForProducerConsumer(exp_instr, dot);
  auto estimate = [&](const HloFusionAdaptor& fusion,
                      const se::DeviceDescription& device_info) {
    HloFusionAnalysisCache cache(device_info);
    GpuPerformanceModelWithIndexingAnalysis model(
        &device_info, &cache, HloCostAnalysis::DefaultShapeSize,
        /*enable_same_shape_multi_output_fusion=*/false,
        &symbolic_expr_context_pool_);
    return model.EstimateRunTimeForTiledFusion(
        fusion, BlockLevelParameters{/*output_tile_sizes=*/{{64, 64}},
                                     /*num_warps=*/4,
                                     /*num_ctas=*/1,
                                     /*num_stages=*/1});
  };
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData plain,
                       estimate(*plain_fusion, device_info_));
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData exp,
                       estimate(*exp_fusion, device_info_));
  EXPECT_GT(exp.flops, plain.flops);
  EXPECT_EQ(exp.read_time, plain.read_time);
  // On mma.sync (RTX A6000) the SIMT prologue (`ComputeTime / 8`) serializes
  // with the MMA and adds directly to the mainloop time.
  absl::Duration expected_prologue_time =
      (exp.compute_time - plain.compute_time) / 8;
  EXPECT_NEAR(absl::ToDoubleNanoseconds(exp.exec_time - plain.exec_time),
              absl::ToDoubleNanoseconds(expected_prologue_time), 1.0);

  // On Hopper (wgmma), `CombineComputeAndMemoryAccessTime` overlaps 95% of the
  // SIMT prologue with the asynchronous MMA.
  se::DeviceDescription hopper_info = TestGpuDeviceInfo::RTXA6000DeviceInfo(
      se::CudaComputeCapability::Hopper());
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData hopper_plain,
                       estimate(*plain_fusion, hopper_info));
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData hopper_exp,
                       estimate(*exp_fusion, hopper_info));
  absl::Duration hopper_prologue_time =
      (hopper_exp.compute_time - hopper_plain.compute_time) / 8;
  EXPECT_NEAR(
      absl::ToDoubleNanoseconds(hopper_exp.exec_time - hopper_plain.exec_time),
      absl::ToDoubleNanoseconds(
          hopper_prologue_time *
          (1.0 - GpuPerformanceModelBase::kMemoryComputeParallelism)),
      1.0);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_DotWithDownstreamTranspose) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY main {
  p0 = bf16[1024, 512] parameter(0)
  p1 = bf16[512, 2048] parameter(1)
  d = bf16[1024, 2048] dot(p0, p1), lhs_contracting_dims={1},
    rhs_contracting_dims={0}, backend_config={sizes:[32]}
  ROOT t = bf16[2048, 1024] transpose(d), dimensions={1, 0}
})"));
  // Root `t` has shape [2048, 1024] (N, M), so root tile [16, 128] maps to
  // dot tile [128, 16] (M=128, N=16).
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* dot = root->operand(0);
  auto estimate = [&](const HloFusionAdaptor& fusion,
                      std::vector<int64_t> tile) {
    return indexing_cost_model_.EstimateRunTimeForTiledFusion(
        fusion, BlockLevelParameters{/*output_tile_sizes=*/{std::move(tile)},
                                     /*num_warps=*/4,
                                     /*num_ctas=*/1,
                                     /*num_stages=*/3});
  };
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData transposed,
      estimate(*HloFusionAdaptor::ForProducerConsumer(dot, root), {16, 128}));
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData dot_128x16,
      estimate(*HloFusionAdaptor::ForInstruction(dot), {128, 16}));
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData dot_16x128,
      estimate(*HloFusionAdaptor::ForInstruction(dot), {16, 128}));

  EXPECT_EQ(transposed.compute_time, dot_128x16.compute_time);
  EXPECT_NE(transposed.compute_time, dot_16x128.compute_time);
}

constexpr int64_t kTileM = 128;
constexpr int64_t kTileN = 64;
constexpr int64_t kTileK = 64;
constexpr int64_t kBf16Bytes = 2;

// Dot whose N = 16 * n_outer is split into [n_outer, 16] and transposed, so
// root tile [1, kTileN, kTileM] reads `p1` with stride 16 along N.
std::string StridedTransposedDotHlo(int64_t n_outer) {
  return absl::Substitute(R"(
HloModule m
strided_transposed_dot {
  p0 = bf16[4096, 2048] parameter(0)
  p1 = bf16[2048, $0] parameter(1)
  d = bf16[4096, $0] dot(p0, p1), lhs_contracting_dims={1},
    rhs_contracting_dims={0}, backend_config={sizes:[64]}
  bc = bf16[4096, $1, 16] bitcast(d)
  ROOT t = bf16[16, $1, 4096] transpose(bc), dimensions={2, 1, 0}
}
ENTRY main {
  p0 = bf16[4096, 2048] parameter(0)
  p1 = bf16[2048, $0] parameter(1)
  ROOT f = bf16[16, $1, 4096] fusion(p0, p1), kind=kCustom,
    calls=strided_transposed_dot
})",
                          16 * n_outer, n_outer);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_DotWithStridedTransposeL2SectorTraffic) {
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(StridedTransposedDotHlo(/*n_outer=*/64)));
  // Root tile [1, 64, 128] maps through `transpose` (`[128, 64, 1]`) and
  // `bitcast` to dot tile [128, 64] (stride 16 along `p1`'s 1024-elem N dim).
  BlockLevelParameters params{/*output_tile_sizes=*/{{1, kTileN, kTileM}},
                              /*num_warps=*/4,
                              /*num_ctas=*/1,
                              /*num_stages=*/4};
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData result,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *HloFusionAdaptor::ForComputation(
              module->GetComputationWithName("strided_transposed_dot")),
          params));

  constexpr int64_t kBlocks = (16 / 1) * (64 / kTileN) * (4096 / kTileM);
  constexpr int64_t kKIterations = 2048 / kTileK;

  // Contiguous `p0` reads at 1x sector traffic, while stride-16 `p1` reads at
  // 16x sector traffic (one 32B L2 sector per 2B element).
  constexpr int64_t kP0LogicalBytes =
      kBlocks * kKIterations * (kTileM * kTileK * kBf16Bytes);
  constexpr int64_t kP1LogicalBytes =
      kBlocks * kKIterations * (kTileK * kTileN * kBf16Bytes);
  EXPECT_EQ(result.bytes_read, kP0LogicalBytes + kP1LogicalBytes);
  EXPECT_EQ(result.l2_bytes_read, kP0LogicalBytes + 16 * kP1LogicalBytes);
  EXPECT_EQ(result.exec_time,
            dot_model::CalculateL2Time(kKIterations, device_info_,
                                       result.l2_bytes_read,
                                       /*is_tma_allowed=*/false));
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_DotWithReshapedEpilogueBlockInflation) {
  ASSERT_OK_AND_ASSIGN(
      auto module,
      ParseAndReturnVerifiedModule(StridedTransposedDotHlo(/*n_outer=*/50)));
  HloComputation* comp =
      module->GetComputationWithName("strided_transposed_dot");
  const HloInstruction* dot = comp->GetInstructionWithName("d");

  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData result,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *HloFusionAdaptor::ForComputation(comp),
          BlockLevelParameters{/*output_tile_sizes=*/{{1, kTileN, kTileM}},
                               /*num_warps=*/4,
                               /*num_ctas=*/1,
                               /*num_stages=*/4}));
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData uninflated_dot,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *HloFusionAdaptor::ForInstruction(dot),
          BlockLevelParameters{/*output_tile_sizes=*/{{kTileM, kTileN}},
                               /*num_warps=*/4,
                               /*num_ctas=*/1,
                               /*num_stages=*/4}));

  // The split-and-transposed root launches 512 CTAs vs 416 for the dot's own
  // grid, scaling dot compute time by 512 / 416.
  constexpr int64_t kLaunchedBlocks =
      (16 / 1) * CeilOfRatio<int64_t>(50, kTileN) * (4096 / kTileM);  // 512
  constexpr int64_t kDotGridBlocks =
      (4096 / kTileM) * CeilOfRatio<int64_t>(800, kTileN);  // 416
  EXPECT_EQ(result.compute_time,
            uninflated_dot.compute_time *
                (static_cast<double>(kLaunchedBlocks) / kDotGridBlocks));
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_PipelinedOddMinorDotOperand) {
  auto estimate = [&](int64_t block_k) -> absl::StatusOr<EstimateRunTimeData> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(absl::Substitute(R"hlo(
HloModule m
ENTRY main {
  p0 = f32[2051, 256]{1,0} parameter(0)
  p1 = f32[4096, 2051]{1,0} parameter(1)
  ROOT d = f32[256, 4096]{1,0} dot(p0, p1), lhs_contracting_dims={0},
    rhs_contracting_dims={1}, backend_config={sizes:[$0]}
})hlo",
                                                                   block_k)));
    return EstimateRunTimeOnH100(
        *HloFusionAdaptor::ForInstruction(
            module->entry_computation()->root_instruction()),
        BlockLevelParameters{/*output_tile_sizes=*/{{16, 32}},
                             /*num_warps=*/2,
                             /*num_ctas=*/1,
                             /*num_stages=*/3});
  };

  // When the contiguous tile dimension fits within the thread count, the odd
  // dimension extent forces scalar loads that cause shared-memory bank
  // conflicts.
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData block_k_128,
                       estimate(/*block_k=*/128));
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData block_k_64,
                       estimate(/*block_k=*/64));
  EXPECT_GT(block_k_64.exec_time, 5 * block_k_128.exec_time);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_PipelinedStridedDotOperand) {
  // A stride-2 slice along K cannot vectorize `cp.async`, causing shared-memory
  // bank conflicts when pipelined.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> strided_module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m
fused_dot {
  p0 = f32[2048, 256]{1,0} parameter(0)
  p1 = f32[4096, 4096]{1,0} parameter(1)
  sliced_p1 = f32[4096, 2048]{1,0} slice(p1), slice={[0:4096:1], [0:4096:2]}
  ROOT d = f32[256, 4096]{1,0} dot(p0, sliced_p1), lhs_contracting_dims={0},
    rhs_contracting_dims={1}, backend_config={sizes:[64]}
}
ENTRY main {
  p0 = f32[2048, 256]{1,0} parameter(0)
  p1 = f32[4096, 4096]{1,0} parameter(1)
  ROOT f = f32[256, 4096]{1,0} fusion(p0, p1), kind=kCustom, calls=fused_dot
})hlo"));
  auto estimate = [&](int num_stages) -> absl::StatusOr<EstimateRunTimeData> {
    return EstimateRunTimeOnH100(
        *HloFusionAdaptor::ForInstruction(
            strided_module->entry_computation()->root_instruction()),
        BlockLevelParameters{/*output_tile_sizes=*/{{16, 32}},
                             /*num_warps=*/2,
                             /*num_ctas=*/1,
                             /*num_stages=*/num_stages});
  };
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData s1_strided,
                       estimate(/*num_stages=*/1));
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData s3_strided,
                       estimate(/*num_stages=*/3));
  EXPECT_GT(s3_strided.exec_time, 1.3 * s1_strided.exec_time);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_Softmax_RegisterSpill_ReturnsInfinite) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  Arg_0 = f32[] parameter(0)
  Arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(Arg_0, Arg_1)
}

triton_softmax_computation {
  param_0 = f32[16,16000] parameter(0)
  constant_0 = f32[] constant(0)
  reduce_0 = f32[16] reduce(param_0, constant_0), dimensions={1}, to_apply=add
  broadcast = f32[16,16000] broadcast(reduce_0), dimensions={0}
  ROOT multiply = f32[16,16000] multiply(param_0, broadcast)
}

ENTRY main {
  param_0 = f32[16,16000] parameter(0)
  ROOT triton_softmax = f32[16,16000] fusion(param_0), kind=kCustom, calls=triton_softmax_computation, backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      auto res1, indexing_cost_model_.EstimateRunTimeForTiledFusion(
                     *fusion_adaptor,
                     BlockLevelParameters{/*output_tile_sizes=*/{{1, 16000}}}));
  EXPECT_NEAR(absl::ToDoubleMicroseconds(res1.exec_time), 3, 1);

  ASSERT_OK_AND_ASSIGN(
      auto res2, indexing_cost_model_.EstimateRunTimeForTiledFusion(
                     *fusion_adaptor,
                     BlockLevelParameters{/*output_tile_sizes=*/{{2, 16000}}}));
  EXPECT_TRUE(res2.IsInfinite());
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_SoftmaxF64_RegisterSpill_ReturnsInfinite) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  Arg_0 = f64[] parameter(0)
  Arg_1 = f64[] parameter(1)
  ROOT add = f64[] add(Arg_0, Arg_1)
}

triton_softmax_computation {
  param_0 = f64[16,8000] parameter(0)
  constant_0 = f64[] constant(0)
  reduce_0 = f64[16] reduce(param_0, constant_0), dimensions={1}, to_apply=add
  broadcast = f64[16,8000] broadcast(reduce_0), dimensions={0}
  ROOT multiply = f64[16,8000] multiply(param_0, broadcast)
}

ENTRY main {
  param_0 = f64[16,8000] parameter(0)
  ROOT triton_softmax = f64[16,8000] fusion(param_0), kind=kCustom, calls=triton_softmax_computation, backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  // f64 requires 2 registers per element. With a 65536 register limit and 0.4
  // fraction for boundary tiles (26214 registers), a padded tile of 1 * 8192
  // elements (16384 registers) fits, while 2 * 8192 elements (32768 registers)
  // spills.
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData res_fits,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *fusion_adaptor,
          BlockLevelParameters{/*output_tile_sizes=*/{{1, 8000}}}));
  EXPECT_FALSE(res_fits.IsInfinite());

  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData res_spills,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *fusion_adaptor,
          BlockLevelParameters{/*output_tile_sizes=*/{{2, 8000}}}));
  EXPECT_TRUE(res_spills.IsInfinite());
}

TEST_F(
    GpuIndexingPerformanceModelTest,
    EstimateRunTimeForTiledFusion_BroadcastReduce_RegisterSpill_ReturnsInfinite) {  // NOLINT(whitespace/line_length)
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  param_0 = s32[] parameter(1)
  param_1 = s32[] parameter(0)
  ROOT add = s32[] add(param_0, param_1)
}

fused_reduce {
  param_0 = pred[4096,32]{1,0} parameter(0)
  convert.0 = s32[4096,32]{1,0} convert(param_0)
  transpose = s32[32,4096]{1,0} transpose(convert.0), dimensions={1,0}
  broadcast.0 = s32[4096,32,4096]{2,1,0} broadcast(transpose), dimensions={1,2}
  iota.0 = s32[4096,4096]{1,0} iota(), iota_dimension=0
  iota.1 = s32[4096,4096]{1,0} iota(), iota_dimension=1
  compare.1 = pred[4096,4096]{1,0} compare(iota.0, iota.1), direction=GE
  convert.1 = s32[4096,4096]{1,0} convert(compare.1)
  broadcast.1 = s32[4096,32,4096]{2,1,0} broadcast(convert.1), dimensions={0,2}
  multiply = s32[4096,32,4096]{2,1,0} multiply(broadcast.0, broadcast.1)
  c0 = s32[] constant(0)
  ROOT reduce.4552.1 = s32[4096,32]{1,0} reduce(multiply, c0), dimensions={2}, to_apply=add
}

ENTRY main {
  param_0 = pred[4096,32]{1,0} parameter(0)
  ROOT input_reduce_fusion = s32[4096,32]{1,0} fusion(param_0), kind=kCustom, calls=fused_reduce
})"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      auto res1,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *fusion_adaptor, BlockLevelParameters{/*output_tile_sizes=*/{{4, 4}},
                                                /*num_warps=*/8}));
  EXPECT_NEAR(absl::ToDoubleMicroseconds(res1.exec_time), 160, 1);

  ASSERT_OK_AND_ASSIGN(
      auto res2,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *fusion_adaptor, BlockLevelParameters{/*output_tile_sizes=*/{{8, 4}},
                                                /*num_warps=*/8}));
  EXPECT_TRUE(res2.IsInfinite());

  ASSERT_OK_AND_ASSIGN(
      auto res3,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *fusion_adaptor, BlockLevelParameters{/*output_tile_sizes=*/{{4, 8}},
                                                /*num_warps=*/4}));
  EXPECT_TRUE(res3.IsInfinite());

  // With a tiled reduction dimension of size 512, output tile [16, 8] gives a
  // 3D intermediate broadcast/multiply tile of size 16 * 8 * 512 = 65536, which
  // fits within the full register limit (65536).
  BlockLevelParameters tiled_reduction_fits;
  tiled_reduction_fits.output_tile_sizes = {{16, 8}};
  tiled_reduction_fits.num_warps = 8;
  tiled_reduction_fits.sequential_tile_sizes = {512};
  ASSERT_OK_AND_ASSIGN(auto res4,
                       indexing_cost_model_.EstimateRunTimeForTiledFusion(
                           *fusion_adaptor, tiled_reduction_fits));
  EXPECT_FALSE(res4.IsInfinite());

  // Output tile [16, 16] with reduction tile 512 keeps all boundary and iota
  // tiles at <= 8192 elements (within 0.4 * 65536), but the 3D intermediate
  // broadcast/multiply tile is 16 * 16 * 512 = 131072 > 65536 and spills.
  BlockLevelParameters tiled_reduction_spills;
  tiled_reduction_spills.output_tile_sizes = {{16, 16}};
  tiled_reduction_spills.num_warps = 8;
  tiled_reduction_spills.sequential_tile_sizes = {512};
  ASSERT_OK_AND_ASSIGN(auto res5,
                       indexing_cost_model_.EstimateRunTimeForTiledFusion(
                           *fusion_adaptor, tiled_reduction_spills));
  EXPECT_TRUE(res5.IsInfinite());
}

TEST_F(
    GpuIndexingPerformanceModelTest,
    EstimateRunTimeForTiledFusion_UsesHloDimensionSizeWhenTileCoversFullDimensionForMemoryAccessTime) {  // NOLINT(whitespace/line_length)
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

triton_softmax_computation {
  param_0 = f32[65,65] parameter(0)
  param_1 = f32[65,65] parameter(1)
  ROOT add = f32[65,65] add(param_0, param_1)
}

ENTRY main {
  param_0 = f32[65,65] parameter(0)
  param_1 = f32[65,65] parameter(1)
  ROOT triton_softmax = f32[65,65] fusion(param_0, param_1), kind=kCustom, calls=triton_softmax_computation, backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      auto res, indexing_cost_model_.EstimateRunTimeForTiledFusion(
                    *fusion_adaptor,
                    BlockLevelParameters{/*output_tile_sizes=*/{{65, 65}},
                                         /*num_warps=*/2}));

  constexpr int64_t kParamSizeBytes = 65 * 65 * 4;
  constexpr int64_t kPaddedOutputTileSize = 128 * 128;
  constexpr int64_t kAddFlops = 3;

  // Memory access time is estimated for the tile without padding to the power
  // of 2, because padded values are set directly in registers.
  EXPECT_EQ(res.bytes_read, 2 * kParamSizeBytes);

  // Compute happens on all value in the tile, including padded ones.
  EXPECT_EQ(res.flops, kPaddedOutputTileSize * kAddFlops);
}

TEST_F(
    GpuIndexingPerformanceModelTest,
    EstimateRunTimeForTiledFusion_UncoalescedReadsAreScaledBasedOnWasteTransactionPercentage) {  // NOLINT(whitespace/line_length)
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

triton_softmax_computation {
  param_0 = f32[2048,512] parameter(0)
  param_1 = f32[2048,512] parameter(1)
  ROOT add = f32[2048,512] add(param_0, param_1)
}

ENTRY main {
  param_0 = f32[2048,512] parameter(0)
  param_1 = f32[2048,512] parameter(1)
  ROOT triton_softmax = f32[2048,512] fusion(param_0, param_1), kind=kCustom, calls=triton_softmax_computation, backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      auto res_coalesced,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *fusion_adaptor,
          BlockLevelParameters{/*output_tile_sizes=*/{{2, 128}},
                               /*num_warps=*/2}));

  ASSERT_OK_AND_ASSIGN(
      auto res_uncoalesced,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *fusion_adaptor,
          BlockLevelParameters{/*output_tile_sizes=*/{{128, 2}},
                               /*num_warps=*/2}));

  // The number of bytes read is the same for coalesced and uncoalesced reads.
  constexpr int64_t kParamSizeBytes = 2048 * 512 * 4;
  EXPECT_EQ(res_coalesced.bytes_read, 2 * kParamSizeBytes);
  EXPECT_EQ(res_uncoalesced.bytes_read, 2 * kParamSizeBytes);

  // But we expect to waste 7/8th of read transaction time in the
  // uncoalesced case, making the read time 8 times slower.
  EXPECT_NEAR(
      absl::FDivDuration(res_uncoalesced.read_time, res_coalesced.read_time), 8,
      0.001);
}

TEST_F(
    GpuIndexingPerformanceModelTest,
    EstimateRunTimeForTiledFusion_UncoalescedWritesAreScaledBasedOnWasteTransactionPercentage) {  // NOLINT(whitespace/line_length)
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  param_0 = s8[2048,512] parameter(0)
  param_1 = s8[2048,512] parameter(1)
  ROOT add = s8[2048,512] add(param_0, param_1)
}

ENTRY main {
  param_0 = s8[2048,512] parameter(0)
  param_1 = s8[2048,512] parameter(1)
  ROOT fusion = s8[2048,512] fusion(param_0, param_1),
    kind=kCustom, calls=add,
    backend_config={"fusion_backend_config": {"kind":"__triton"}}
})"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      auto res_coalesced,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *fusion_adaptor,
          BlockLevelParameters{/*output_tile_sizes=*/{{16, 128}}}));

  ASSERT_OK_AND_ASSIGN(
      auto res_uncoalesced,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *fusion_adaptor,
          BlockLevelParameters{/*output_tile_sizes=*/{{128, 16}}}));

  // The number of bytes read is the same for coalesced and uncoalesced reads.
  constexpr int64_t kParamSizeBytes = 2048 * 512;
  EXPECT_EQ(res_coalesced.bytes_read, 2 * kParamSizeBytes);
  EXPECT_EQ(res_uncoalesced.bytes_read, 2 * kParamSizeBytes);

  // But we expect to waste 3/4th of write transaction time in the
  // uncoalesced case, making the write time 4 times slower.
  EXPECT_NEAR(
      absl::FDivDuration(res_uncoalesced.write_time, res_coalesced.write_time),
      4, 0.001);
}

TEST_F(GpuIndexingPerformanceModelTest,
       GetLaunchDimensionsForTiledFusion_IsSupported) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

triton_softmax_computation {
  param_0 = f32[9,9,9] parameter(0)
  param_1 = f32[9,9,9] parameter(1)
  ROOT multiply = f32[9,9,9] multiply(param_0, param_1)
}

ENTRY main {
  param_0 = f32[9,9,9] parameter(0)
  param_1 = f32[9,9,9] parameter(1)
  ROOT fusion = f32[9,9,9] fusion(param_0, param_1), kind=kCustom, calls=triton_softmax_computation, backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(int64_t num_warps, EstimateNumWarpsForTileSizes(
                                              *fusion_adaptor, {9, 9, 9}));

  // Tile size is 9 * 9 * 9 = 729 that corresponds to 2 warps. But we estimate
  // the number of warps for padded tile that has size of 16 * 16 * 16 = 4096
  // and corresponds to 4 warps.
  EXPECT_EQ(num_warps, 4);
}

TEST_F(GpuIndexingPerformanceModelTest,
       NumberOfWarpsDependsOnLargestLiveTileSize) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  param_0 = f32[] parameter(0)
  param_1 = f32[] parameter(1)
  ROOT add = f32[] add(param_0, param_1)
}

fusion_computation {
  param_0 = f32[1,4096] parameter(0)
  c0 = f32[] constant(0)
  ROOT reduce = f32[1] reduce(param_0, c0), dimensions={1}, to_apply=add
}

ENTRY main {
  param_0 = f32[1,4096] parameter(0)
  ROOT fusion = f32[1] fusion(param_0), kind=kCustom,
    calls=fusion_computation,
    backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(int64_t num_warps, EstimateNumWarpsForTileSizes(
                                              *fusion_adaptor, {1, 4096}));

  // The largest tile size is 1 * 4096, for which our implementation recommends
  // using 4 warps.
  EXPECT_EQ(num_warps, 4);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateNumWarps_ScalesIntermediateTilesByByteWidth) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

or_region {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT out = pred[] or(lhs, rhs)
}

fusion_computation {
  p0 = s32[64,256] parameter(0)
  bcast = s32[64,32000,256] broadcast(p0), dimensions={0,2}
  iota = s32[64,32000,256] iota(), iota_dimension=1
  cmp = pred[64,32000,256] compare(bcast, iota), direction=EQ
  c0 = pred[] constant(false)
  ROOT reduce = pred[64,32000] reduce(cmp, c0), dimensions={2},
    to_apply=or_region
}

ENTRY main {
  p0 = s32[64,256] parameter(0)
  ROOT fusion = pred[64,32000] fusion(p0), kind=kCustom,
    calls=fusion_computation,
    backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  // For output tile [1, 64] and reduction tile 256, `bcast` is ignored, `iota`
  // materializes 64 elements along dim 1, and `cmp` has 16384 1-byte `pred`
  // elements (4096 4-byte words), yielding 4 warps instead of 8.
  ASSERT_OK_AND_ASSIGN(
      int64_t num_warps_64,
      EstimateNumWarpsForTileSizes(*fusion_adaptor, {1, 64, 256}));
  EXPECT_EQ(num_warps_64, 4);

  // For output tile [1, 16] and reduction tile 256, `cmp` has 4096 1-byte
  // `pred` elements (1024 4-byte words), yielding 2 warps instead of 4.
  ASSERT_OK_AND_ASSIGN(
      int64_t num_warps_16,
      EstimateNumWarpsForTileSizes(*fusion_adaptor, {1, 16, 256}));
  EXPECT_EQ(num_warps_16, 2);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateNumWarps_DoesNotScaleNarrowRootTiles) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

fusion_computation {
  p0 = s32[64,256] parameter(0)
  bcast = s32[64,32000,256] broadcast(p0), dimensions={0,2}
  iota = s32[64,32000,256] iota(), iota_dimension=1
  ROOT cmp = pred[64,32000,256] compare(bcast, iota), direction=EQ
}

ENTRY main {
  p0 = s32[64,256] parameter(0)
  ROOT fusion = pred[64,32000,256] fusion(p0), kind=kCustom,
    calls=fusion_computation,
    backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  // The root `cmp` tile has 16384 `pred` elements and is not scaled by byte
  // width, which yields 8 warps.
  ASSERT_OK_AND_ASSIGN(int64_t num_warps, EstimateNumWarpsForTileSizes(
                                              *fusion_adaptor, {1, 64, 256}));
  EXPECT_EQ(num_warps, 8);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateNumWarps_DoesNotScaleNarrowOperandTiles) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

or_region {
  lhs = pred[] parameter(0)
  rhs = pred[] parameter(1)
  ROOT out = pred[] or(lhs, rhs)
}

fusion_computation {
  p0 = pred[64,16384] parameter(0)
  c0 = pred[] constant(false)
  ROOT reduce = pred[64] reduce(p0, c0), dimensions={1}, to_apply=or_region
}

ENTRY main {
  p0 = pred[64,16384] parameter(0)
  ROOT fusion = pred[64] fusion(p0), kind=kCustom,
    calls=fusion_computation,
    backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  // The operand `p0` tile has 4096 `pred` elements and is not scaled by byte
  // width, which yields 4 warps.
  ASSERT_OK_AND_ASSIGN(int64_t num_warps, EstimateNumWarpsForTileSizes(
                                              *fusion_adaptor, {1, 4096}));
  EXPECT_EQ(num_warps, 4);
}

class FlopsPerElementTest : public GpuIndexingPerformanceModelTest {
 public:
  void CompareFlopsModels(absl::string_view hlo_module_string) {
    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnVerifiedModule(hlo_module_string));

    GpuHloCostAnalysis cost_analysis(
        GpuHloCostAnalysis::Options{.count_multiple_input_accesses = true},
        device_info_);

    EXPECT_OK(module->entry_computation()->Accept(&cost_analysis));
    auto instr = module->entry_computation()->root_instruction();

    int64_t flops_per_element = indexing_cost_model_.FlopsPerElement(instr);
    const Shape& output_shape = instr->shape().IsArray()
                                    ? instr->shape()
                                    : instr->shape().tuple_shapes(0);
    int64_t total_flops =
        ShapeUtil::ElementsIn(output_shape) * flops_per_element;

    EXPECT_EQ(total_flops, cost_analysis.flop_count(*instr));
  }
};

TEST_F(FlopsPerElementTest, MatchesGpuHloCostAnalysis_Reduce) {
  // Note: This comparison only succeeds when the reduction dimension size is a
  // power of two (e.g. 64), because FlopsPerElement accounts for power-of-two
  // padding while GpuHloCostAnalysis measures unpadded FLOP counts.
  CompareFlopsModels(R"(
HloModule m

add {
  param_0 = f32[] parameter(0)
  param_1 = f32[] parameter(1)
  ROOT add.0 = f32[] add(param_0, param_1)
}

ENTRY entry_computation {
  param_0.3 = f32[32,64] parameter(0)
  constant = f32[] constant(0)
  ROOT reduce = f32[32] reduce(param_0.3, constant), dimensions={1}, to_apply=add
}
)");
}

TEST_F(FlopsPerElementTest, MatchesGpuHloCostAnalysis_VariadicReduce) {
  // Note: This comparison only succeeds when the reduction dimension size is a
  // power of two (e.g. 64), because FlopsPerElement accounts for power-of-two
  // padding while GpuHloCostAnalysis measures unpadded FLOP counts.
  CompareFlopsModels(R"(
HloModule m

add_multiply {
  param_0 = f32[] parameter(0)
  param_1 = f32[] parameter(1)
  param_2 = f32[] parameter(2)
  param_3 = f32[] parameter(3)
  add = f32[] add(param_0, param_2)
  multiply = f32[] multiply(param_1, param_3)
  ROOT t = (f32[], f32[]) tuple(add, multiply)
}

ENTRY entry_computation {
  param_0 = f32[32,64] parameter(0)
  c0 = f32[] constant(0)
  ROOT reduce = (f32[32], f32[32]) reduce(param_0, param_0, c0, c0), dimensions={1}, to_apply=add_multiply
}
)");
}

TEST_F(FlopsPerElementTest, PaddedReduceDimensions) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  param_0 = f32[] parameter(0)
  param_1 = f32[] parameter(1)
  ROOT add.0 = f32[] add(param_0, param_1)
}

ENTRY entry_computation {
  param_0.3 = f32[10,15,9] parameter(0)
  constant = f32[] constant(0)
  ROOT reduce = f32[10] reduce(param_0.3, constant), dimensions={1,2}, to_apply=add
}
)"));
  auto* instr = module->entry_computation()->root_instruction();

  // Dim 1 size 15 -> PowerOf2Ceil(15) = 16.
  // Dim 2 size 9  -> PowerOf2Ceil(9)  = 16.
  // Padded reduction factor = 16 * 16 = 256.
  // Elementwise f32 add = 3 FLOPs per operation.
  // FLOPs per output element = (256 - 1) * 3 = 765.
  EXPECT_EQ(indexing_cost_model_.FlopsPerElement(instr), 765);
}

TEST_F(FlopsPerElementTest, Scan) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  param_0 = f32[] parameter(0)
  param_1 = f32[] parameter(1)
  add.0 = f32[] add(param_0, param_1)
  ROOT tuple.0 = (f32[], f32[]) tuple(add.0, add.0)
}

ENTRY entry_computation {
  param_0.3 = f32[64] parameter(0)
  constant = f32[] constant(0)
  ROOT scan = (f32[64], f32[]) scan(param_0.3, constant), dimensions={0},
    num_carries=1, is_associative=true, to_apply=add
}
)"));
  auto* instr = module->entry_computation()->root_instruction();

  // The combiner is applied once per element: an f32 add, 3 FLOPs.
  EXPECT_EQ(indexing_cost_model_.FlopsPerElement(instr), 3);
}

TEST_F(FlopsPerElementTest, GetTupleElementIsThreadSafe) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  param_0 = f32[] parameter(0)
  param_1 = f32[] parameter(1)
  add.0 = f32[] add(param_0, param_1)
  ROOT tuple.0 = (f32[], f32[]) tuple(add.0, add.0)
}

ENTRY entry_computation {
  param_0.3 = f32[64] parameter(0)
  constant = f32[] constant(0)
  scan = (f32[64], f32[]) scan(param_0.3, constant), dimensions={0},
    num_carries=1, is_associative=true, to_apply=add
  ROOT gte = f32[64] get-tuple-element(scan), index=0
}
)"));
  auto* gte = module->entry_computation()->root_instruction();

  // PriorityFusion estimates overlapping fusions concurrently.
  {
    tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test", 8);
    for (int i = 0; i < 200; ++i) {
      thread_pool.Schedule(
          [&]() { EXPECT_EQ(indexing_cost_model_.FlopsPerElement(gte), 0); });
    }
  }
}

TEST_F(FlopsPerElementTest, ReverseIsThreadSafe) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY entry_computation {
  p0 = f32[32, 64] parameter(0)
  ROOT rev = f32[32, 64] reverse(p0), dimensions={0}
}
)"));
  auto* rev = module->entry_computation()->root_instruction();

  // PriorityFusion estimates overlapping fusions concurrently.
  {
    tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test", 8);
    for (int i = 0; i < 200; ++i) {
      thread_pool.Schedule(
          [&]() { EXPECT_EQ(indexing_cost_model_.FlopsPerElement(rev), 0); });
    }
  }
}

TEST_F(FlopsPerElementTest, ReshapeIsThreadSafe) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY entry_computation {
  p0 = f32[32, 64] parameter(0)
  ROOT reshape = f32[2048] reshape(p0)
}
)"));
  auto* reshape = module->entry_computation()->root_instruction();

  // PriorityFusion estimates overlapping fusions concurrently.
  {
    tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test", 8);
    for (int i = 0; i < 200; ++i) {
      thread_pool.Schedule([&]() {
        EXPECT_EQ(indexing_cost_model_.FlopsPerElement(reshape), 0);
      });
    }
  }
}

TEST_F(FlopsPerElementTest, FallbackIsThreadSafe) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY entry_computation {
  p0 = f32[16, 32] parameter(0)
  p1 = f32[32, 16] parameter(1)
  dot.0 = f32[16, 16] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  dot.1 = f32[16, 16] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  dot.2 = f32[16, 16] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  dot.3 = f32[16, 16] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  dot.4 = f32[16, 16] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  dot.5 = f32[16, 16] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  dot.6 = f32[16, 16] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  dot.7 = f32[16, 16] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT tuple = (f32[16, 16], f32[16, 16], f32[16, 16], f32[16, 16],
                f32[16, 16], f32[16, 16], f32[16, 16], f32[16, 16])
               tuple(dot.0, dot.1, dot.2, dot.3, dot.4, dot.5, dot.6, dot.7)
}
)"));
  GpuHloCostAnalysis reference_cost_analysis(
      GpuHloCostAnalysis::Options{.count_multiple_input_accesses = true},
      device_info_);
  ASSERT_OK(module->entry_computation()->Accept(&reference_cost_analysis));

  std::vector<const HloInstruction*> dots;
  for (const HloInstruction* instr :
       module->entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kDot) {
      dots.push_back(instr);
    }
  }
  ASSERT_EQ(dots.size(), 8);
  const int64_t expected_flops_per_element =
      reference_cost_analysis.flop_count(*dots[0]) /
      ShapeUtil::ElementsIn(dots[0]->shape());
  ASSERT_GT(expected_flops_per_element, 0);

  // Exercise the GpuHloCostAnalysis fallback path concurrently across distinct
  // instructions so any shared map mutation triggers inserts and rehashes.
  {
    tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test", 8);
    for (int i = 0; i < 200; ++i) {
      thread_pool.Schedule([&, i]() {
        const HloInstruction* dot = dots[i % dots.size()];
        EXPECT_EQ(indexing_cost_model_.FlopsPerElement(dot),
                  expected_flops_per_element);
      });
    }
  }
}

TEST_F(FlopsPerElementTest, MatchesGpuHloCostAnalysis_Reverse) {
  CompareFlopsModels(R"(
HloModule m

ENTRY entry_computation {
  p0 = f32[32, 64] parameter(0)
  ROOT rev = f32[32, 64] reverse(p0), dimensions={0}
}
)");
}

TEST_F(FlopsPerElementTest, MatchesGpuHloCostAnalysis_Reshape) {
  CompareFlopsModels(R"(
HloModule m

ENTRY entry_computation {
  p0 = f32[32, 64] parameter(0)
  ROOT reshape = f32[2048] reshape(p0)
}
)");
}

TEST_F(FlopsPerElementTest, MatchesGpuHloCostAnalysis_Elementwise_Cosine) {
  CompareFlopsModels(R"(
HloModule m

ENTRY entry_computation {
  param_0 = f32[32] parameter(0)
  ROOT cosine = f32[32] cosine(param_0)
}
)");
}

TEST_F(FlopsPerElementTest, MatchesGpuHloCostAnalysis_Elementwise_Clamp) {
  CompareFlopsModels(R"(
HloModule m

ENTRY entry_computation {
  param_0 = f32[32] parameter(0)
  param_1 = f32[32] parameter(1)
  param_2 = f32[32] parameter(2)
  ROOT clamp = clamp(param_0, param_1, param_2)
}
)");
}

TEST_F(FlopsPerElementTest, MatchesGpuHloCostAnalysis_Gather) {
  CompareFlopsModels(R"(
HloModule module
entry {
  operand = f32[33, 76, 70] parameter(0)
  indices = s32[1806, 2] parameter(1)
  ROOT gather = f32[1806, 7, 8, 4] gather(operand, indices),
    offset_dims={1,2,3}, collapsed_slice_dims={}, start_index_map={0,1},
    index_vector_dim=1, slice_sizes={7,8,4}
})");
}

TEST_F(FlopsPerElementTest, MatchesGpuHloCostAnalysis_ReduceWindow) {
  CompareFlopsModels(R"(

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

ENTRY entry {
  param_0 = f32[13,12,8,15] parameter(0)
  c0 = f32[] constant(0)
  ROOT reduce-window = f32[13,3,8,15] reduce-window(param_0, c0), window={size=1x1x7x1 stride=1x4x1x1 pad=0_0x0_0x3_3x0_0}, to_apply=add
})");
}

TEST_F(FlopsPerElementTest, MatchesGpuHloCostAnalysis_Concatenate_Aligned) {
  CompareFlopsModels(R"(
HloModule m

ENTRY entry_computation {
  p0 = f32[32, 64] parameter(0)
  p1 = f32[32, 64] parameter(1)
  ROOT concat = f32[32, 128] concatenate(p0, p1), dimensions={1}
}
)");
}

TEST_F(FlopsPerElementTest, MatchesGpuHloCostAnalysis_Concatenate_Unaligned) {
  CompareFlopsModels(R"(
HloModule m

ENTRY entry_computation {
  p0 = f32[32, 31] parameter(0)
  p1 = f32[32, 33] parameter(1)
  ROOT concat = f32[32, 64] concatenate(p0, p1), dimensions={1}
}
)");
}

TEST_F(FlopsPerElementTest, Concatenate_UsesDeviceWarpSize) {
  // A boundary at 32 splits a wave64 wavefront but not a warp of 32.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY entry_computation {
  p0 = f32[32, 32] parameter(0)
  p1 = f32[32, 32] parameter(1)
  ROOT concat = f32[32, 64] concatenate(p0, p1), dimensions={1}
}
)"));
  const HloInstruction* concat =
      module->entry_computation()->root_instruction();
  EXPECT_EQ(indexing_cost_model_.FlopsPerElement(concat), 6);

  const se::DeviceDescription wave64_device_info =
      TestGpuDeviceInfo::AMDMI300DeviceInfo();
  HloFusionAnalysisCache wave64_fusion_analysis_cache(wave64_device_info);
  GpuPerformanceModelWithIndexingAnalysis wave64_indexing_cost_model(
      &wave64_device_info, &wave64_fusion_analysis_cache,
      HloCostAnalysis::DefaultShapeSize,
      /*enable_same_shape_multi_output_fusion=*/false,
      &symbolic_expr_context_pool_);
  EXPECT_EQ(wave64_indexing_cost_model.FlopsPerElement(concat), 400);

  GpuHloCostAnalysis wave64_cost_analysis(
      GpuHloCostAnalysis::Options{.count_multiple_input_accesses = true},
      wave64_device_info);
  ASSERT_OK(module->entry_computation()->Accept(&wave64_cost_analysis));
  EXPECT_EQ(wave64_cost_analysis.flop_count(*concat),
            400 * ShapeUtil::ElementsIn(concat->shape()));
}

TEST_F(GpuIndexingPerformanceModelTest, PrecomputeFlopsMapWorksCorrectly) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

fused_computation {
  p0 = f32[128,256] parameter(0)
  p1 = f32[256,64] parameter(1)
  c0 = f32[] constant(0)
  exp = f32[128,256] exponential(p0)
  dot = f32[128,64] dot(exp, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  reduce = f32[128] reduce(dot, c0), dimensions={1}, to_apply=add
  ROOT tuple = (f32[128,64], f32[128]) tuple(dot, reduce)
}

ENTRY entry {
  p0 = f32[128,256] parameter(0)
  p1 = f32[256,64] parameter(1)
  ROOT fusion = (f32[128,64], f32[128]) fusion(p0, p1), kind=kCustom,
    calls=fused_computation
}
)"));

  HloInstruction* fusion = module->entry_computation()->root_instruction();
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);

  auto flops_map = internal::PrecomputeFlopsMap(
      *fusion_adaptor, [this](const HloInstruction* instr) {
        return indexing_cost_model_.FlopsPerElement(instr);
      });

  HloComputation* fused_comp = fusion->fused_instructions_computation();
  const HloInstruction* dot = fused_comp->GetInstructionWithName("dot");
  const HloInstruction* reduce = fused_comp->GetInstructionWithName("reduce");
  const HloInstruction* exp = fused_comp->GetInstructionWithName("exp");

  EXPECT_EQ(flops_map.at(dot), indexing_cost_model_.FlopsPerElement(dot));
  EXPECT_EQ(flops_map.at(reduce), indexing_cost_model_.FlopsPerElement(reduce));
  EXPECT_EQ(flops_map.at(exp), indexing_cost_model_.FlopsPerElement(exp));
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindTopKBestTilingsForFusionAsync_ParallelMatchesSequential) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

fused_computation {
  param_0.1 = f32[1024,1024] parameter(0)
  ROOT negate.1 = f32[1024,1024] negate(param_0.1)
}

ENTRY main {
  param_0.3 = f32[1024,1024] parameter(0)
  ROOT fusion = f32[1024,1024] fusion(param_0.3), kind=kCustom, calls=fused_computation
}
)"));

  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  constexpr int top_k = 5;
  ASSERT_OK_AND_ASSIGN(
      auto seq_result,
      indexing_cost_model_
          .TryFindTopKBestTilingsForFusionAsync(*fusion_adaptor, top_k)
          .Await());

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test", 8);
  ASSERT_OK_AND_ASSIGN(auto parallel_result,
                       indexing_cost_model_
                           .TryFindTopKBestTilingsForFusionAsync(
                               *fusion_adaptor, top_k, thread_pool.AsExecutor())
                           .Await());

  ASSERT_TRUE((std::holds_alternative<absl::InlinedVector<TiledRunTimeData, 4>>(
      seq_result)));
  const auto& seq_candidates =
      std::get<absl::InlinedVector<TiledRunTimeData, 4>>(seq_result);
  ASSERT_FALSE(seq_candidates.empty());

  ASSERT_TRUE((std::holds_alternative<absl::InlinedVector<TiledRunTimeData, 4>>(
      parallel_result)));
  const auto& parallel_candidates =
      std::get<absl::InlinedVector<TiledRunTimeData, 4>>(parallel_result);

  ASSERT_EQ(parallel_candidates.size(), seq_candidates.size());
  for (int i = 0; i < seq_candidates.size(); ++i) {
    EXPECT_EQ(parallel_candidates[i].runtime_data.exec_time,
              seq_candidates[i].runtime_data.exec_time);
    EXPECT_EQ(parallel_candidates[i].block_level_parameters.output_tile_sizes,
              seq_candidates[i].block_level_parameters.output_tile_sizes);
    EXPECT_EQ(parallel_candidates[i].block_level_parameters.num_warps,
              seq_candidates[i].block_level_parameters.num_warps);
  }
}

TEST_F(GpuIndexingPerformanceModelTest,
       TilingSearchReusesBaseContextInlineAndPoolsInParallel) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

fused_computation {
  p0 = f32[256,512] parameter(0)
  t = f32[512,256] transpose(p0), dimensions={1,0}
  ROOT out = f32[512,256] exponential(t)
}

ENTRY main {
  p0 = f32[256,512] parameter(0)
  ROOT fusion = f32[512,256] fusion(p0), kind=kCustom, calls=fused_computation
}
)"));
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(
          module->entry_computation()->root_instruction());

  SymbolicExprContextPool pool = CreateSymbolicExprContextPool();
  GpuPerformanceModelWithIndexingAnalysis model(
      &device_info_, &fusion_analysis_cache_, HloCostAnalysis::DefaultShapeSize,
      /*enable_same_shape_multi_output_fusion=*/false, &pool);

  ASSERT_OK_AND_ASSIGN(
      TiledRunTimeDataOrError inline_result,
      model.TryFindBestTilingForFusionAsync(*fusion_adaptor).Await());
  ASSERT_TRUE(std::holds_alternative<TiledRunTimeData>(inline_result));
  // Inline search reuses the single base context across all candidates.
  EXPECT_EQ(pool.num_created(), 1);
  EXPECT_EQ(pool.num_available(), 1);

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test", 4);
  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError parallel_result,
                       model
                           .TryFindBestTilingForFusionAsync(
                               *fusion_adaptor, thread_pool.AsExecutor())
                           .Await());
  ASSERT_TRUE(std::holds_alternative<TiledRunTimeData>(parallel_result));
  EXPECT_GE(pool.num_created(), 2);
  EXPECT_EQ(pool.num_available(), pool.num_created());
}

TEST_F(GpuIndexingPerformanceModelTest,
       OwnedContextPoolFallbackHandlesInlineParallelAndTiledEstimation) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
HloModule m

fused_computation {
  p0 = f32[256,512] parameter(0)
  t = f32[512,256] transpose(p0), dimensions={1,0}
  ROOT out = f32[512,256] exponential(t)
}

ENTRY main {
  p0 = f32[256,512] parameter(0)
  ROOT fusion = f32[512,256] fusion(p0), kind=kCustom, calls=fused_computation
}
)"));
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(
          module->entry_computation()->root_instruction());

  GpuPerformanceModelWithIndexingAnalysis model(
      &device_info_, &fusion_analysis_cache_, HloCostAnalysis::DefaultShapeSize,
      /*enable_same_shape_multi_output_fusion=*/false);

  ASSERT_OK_AND_ASSIGN(
      TiledRunTimeDataOrError inline_result,
      model.TryFindBestTilingForFusionAsync(*fusion_adaptor).Await());
  ASSERT_TRUE(std::holds_alternative<TiledRunTimeData>(inline_result));

  tsl::thread::ThreadPool thread_pool(tsl::Env::Default(), "test", 4);
  ASSERT_OK_AND_ASSIGN(TiledRunTimeDataOrError parallel_result,
                       model
                           .TryFindBestTilingForFusionAsync(
                               *fusion_adaptor, thread_pool.AsExecutor())
                           .Await());
  ASSERT_TRUE(std::holds_alternative<TiledRunTimeData>(parallel_result));

  const auto& tiled_data = std::get<TiledRunTimeData>(inline_result);
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData runtime,
                       model.EstimateRunTimeForTiledFusion(
                           *fusion_adaptor, tiled_data.block_level_parameters));
  EXPECT_EQ(runtime.exec_time, tiled_data.runtime_data.exec_time);
}

TEST_F(FlopsPerElementTest, CopyHasZeroFlops) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

ENTRY entry_computation {
  p0 = f32[32, 64] parameter(0)
  ROOT copy = f32[32, 64] copy(p0)
}
)"));
  auto* instr = module->entry_computation()->root_instruction();
  EXPECT_EQ(indexing_cost_model_.FlopsPerElement(instr), 0);
}

struct RegisterFitTestCase {
  std::string name;
  std::string hlo;
};

class RegisterFitConsistencyTest
    : public GpuIndexingPerformanceModelTest,
      public ::testing::WithParamInterface<RegisterFitTestCase> {};

TEST_P(RegisterFitConsistencyTest, PreFilterMatchesExactFitCheck) {
  const RegisterFitTestCase& test_case = GetParam();
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(test_case.hlo));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor,
                          GetSymbolicExprContext(&mlir_context_)));

  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation symbolic,
      TiledHloComputation::Tile(*fusion_adaptor, tiling_space->Clone()));

  auto tile = [&](absl::Span<const int64_t> tile_sizes)
      -> absl::StatusOr<TiledHloComputation> {
    std::unique_ptr<TilingSpace> concrete_space = tiling_space->Clone();
    ABSL_RETURN_IF_ERROR(concrete_space->AssignTileSizes(tile_sizes));
    return TiledHloComputation::Tile(*fusion_adaptor,
                                     std::move(concrete_space));
  };
  auto passes_precheck = [&](absl::Span<const int64_t> tile_sizes) {
    return internal::DoesTilingFitInRegisters(*fusion_adaptor, symbolic,
                                              tile_sizes, device_info_);
  };
  auto passes_check = [&](absl::Span<const int64_t> tile_sizes) {
    absl::StatusOr<TiledHloComputation> concrete = tile(tile_sizes);
    CHECK_OK(concrete);
    return internal::DoesComputationFitInRegisters(*fusion_adaptor, *concrete,
                                                   device_info_);
  };

  ASSERT_OK_AND_ASSIGN(auto tilings, tiling_space->GetCandidateTilings());
  const int64_t rank = tilings.front().size();
  const llvm::SmallVector<int64_t, 4> fitting_tile_sizes(rank, 1);
  EXPECT_TRUE(passes_precheck(fitting_tile_sizes));
  EXPECT_TRUE(passes_check(fitting_tile_sizes));

  const llvm::SmallVector<int64_t, 4> too_large_tile_sizes(rank, 1024);
  EXPECT_FALSE(passes_precheck(too_large_tile_sizes));
  EXPECT_FALSE(passes_check(too_large_tile_sizes));

  for (const llvm::SmallVector<int64_t, 4>& tiling : tilings) {
    llvm::SmallVector<int64_t, 4> tile_sizes = GetPaddedTileSizes(tiling);
    if (!tile(tile_sizes).ok()) {
      // Not all tilings from `GetCandidateTilings` can be tiled.
      continue;
    }
    EXPECT_EQ(passes_check(tile_sizes), passes_precheck(tile_sizes))
        << absl::StrJoin(tile_sizes, ",");
  }
}

INSTANTIATE_TEST_SUITE_P(
    RegisterFitConsistencyTests, RegisterFitConsistencyTest,
    ::testing::Values(RegisterFitTestCase{/*name=*/"SoftmaxLike",
                                          /*hlo=*/R"(
HloModule m
add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}
fused {
  p0 = f32[64,4096] parameter(0)
  c0 = f32[] constant(0)
  reduce = f32[64] reduce(p0, c0), dimensions={1}, to_apply=add
  broadcast = f32[64,4096] broadcast(reduce), dimensions={0}
  ROOT sub = f32[64,4096] subtract(p0, broadcast)
}
ENTRY entry {
  p0 = f32[64,4096] parameter(0)
  ROOT fusion = f32[64,4096] fusion(p0), kind=kCustom, calls=fused,
    backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"},
                      RegisterFitTestCase{/*name=*/"Dot",
                                          /*hlo=*/R"(
HloModule m
triton_dot {
  p0 = bf16[1024,1024] parameter(0)
  p1 = bf16[1024,1024] parameter(1)
  ROOT dot = bf16[1024,1024] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={"sizes":["32"]}
}
ENTRY e {
  p0 = bf16[1024,1024] parameter(0)
  p1 = bf16[1024,1024] parameter(1)
  ROOT fusion = bf16[1024,1024] fusion(p0, p1),
    kind=kCustom, calls=triton_dot,
    backend_config={"fusion_backend_config": {"kind": "__triton_nested_gemm_fusion"}}
}
)"},
                      RegisterFitTestCase{/*name=*/"Concatenate",
                                          /*hlo=*/R"(
HloModule m
fused {
  p0 = f32[64,2048] parameter(0)
  p1 = f32[64,2048] parameter(1)
  c0 = f32[64,4096] concatenate(p0, p1), dimensions={1}
  ROOT neg = f32[64,4096] negate(c0)
}
ENTRY entry {
  p0 = f32[64,2048] parameter(0)
  p1 = f32[64,2048] parameter(1)
  ROOT fusion = f32[64,4096] fusion(p0, p1), kind=kCustom, calls=fused,
    backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"},
                      RegisterFitTestCase{/*name=*/"Iota",
                                          /*hlo=*/R"(
HloModule m
fused {
  p0 = s32[64,4096] parameter(0)
  iota = s32[64] iota(), iota_dimension=0
  broadcast = s32[64,4096] broadcast(iota), dimensions={0}
  ROOT add = s32[64,4096] add(p0, broadcast)
}
ENTRY entry {
  p0 = s32[64,4096] parameter(0)
  ROOT fusion = s32[64,4096] fusion(p0), kind=kCustom, calls=fused,
    backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"},
                      RegisterFitTestCase{/*name=*/"Transpose",
                                          /*hlo=*/R"(
HloModule m
fused {
  p0 = f32[4096,64] parameter(0)
  transpose = f32[64,4096] transpose(p0), dimensions={1,0}
  ROOT neg = f32[64,4096] negate(transpose)
}
ENTRY entry {
  p0 = f32[4096,64] parameter(0)
  ROOT fusion = f32[64,4096] fusion(p0), kind=kCustom, calls=fused,
    backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"},
                      RegisterFitTestCase{/*name=*/"ExpandReshape",
                                          /*hlo=*/R"(
HloModule m
add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}
fused {
  p0 = f32[4,1024,1024] parameter(0)
  reshape = f32[4096,1024] reshape(p0)
  c0 = f32[] constant(0)
  ROOT reduce = f32[4096] reduce(reshape, c0), dimensions={1}, to_apply=add
}
ENTRY entry {
  p0 = f32[4,1024,1024] parameter(0)
  ROOT fusion = f32[4096] fusion(p0), kind=kCustom, calls=fused,
    backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"},
                      RegisterFitTestCase{/*name=*/"Reshape",
                                          /*hlo=*/R"(
HloModule m
add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}
fused {
  p0 = f32[4096,1024] parameter(0)
  reshape = f32[4,1024,1024] reshape(p0)
  c0 = f32[] constant(0)
  ROOT reduce = f32[4,1024] reduce(reshape, c0), dimensions={2}, to_apply=add
}
ENTRY entry {
  p0 = f32[4096,1024] parameter(0)
  ROOT fusion = f32[4,1024] fusion(p0), kind=kCustom, calls=fused,
    backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"},
                      RegisterFitTestCase{/*name=*/"DynamicSlice",
                                          /*hlo=*/R"(
HloModule m
fused {
  p0 = f32[64,4096] parameter(0)
  offset0 = s32[] parameter(1)
  offset1 = s32[] parameter(2)
  ROOT ds = f32[32,2048] dynamic-slice(p0, offset0, offset1), dynamic_slice_sizes={32,2048}
}
ENTRY entry {
  p0 = f32[64,4096] parameter(0)
  offset0 = s32[] parameter(1)
  offset1 = s32[] parameter(2)
  ROOT fusion = f32[32,2048] fusion(p0, offset0, offset1), kind=kCustom, calls=fused,
    backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"},
                      RegisterFitTestCase{/*name=*/"ReduceScatter",
                                          /*hlo=*/R"(
HloModule m
add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}
fused {
  p0 = f32[4096,1024] parameter(0)
  p1 = f32[1024,2048] parameter(1)
  dot = f32[4096,2048] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT rs = f32[2048,2048] reduce-scatter(dot), replica_groups={{0,1}},
    dimensions={0}, to_apply=add
}
ENTRY entry {
  p0 = f32[4096,1024] parameter(0)
  p1 = f32[1024,2048] parameter(1)
  ROOT fusion = f32[2048,2048] fusion(p0, p1), kind=kCustom, calls=fused
}
)"},
                      RegisterFitTestCase{/*name=*/"BroadcastReduce",
                                          /*hlo=*/R"(
HloModule m
add {
  p0 = s32[] parameter(0)
  p1 = s32[] parameter(1)
  ROOT add = s32[] add(p0, p1)
}
fused {
  p0 = s32[32,4096] parameter(0)
  b0 = s32[4096,32,4096] broadcast(p0), dimensions={1,2}
  iota0 = s32[4096,4096] iota(), iota_dimension=0
  iota1 = s32[4096,4096] iota(), iota_dimension=1
  cmp = pred[4096,4096] compare(iota0, iota1), direction=GE
  conv = s32[4096,4096] convert(cmp)
  b1 = s32[4096,32,4096] broadcast(conv), dimensions={0,2}
  mul = s32[4096,32,4096] multiply(b0, b1)
  c0 = s32[] constant(0)
  ROOT reduce = s32[4096,32] reduce(mul, c0), dimensions={2}, to_apply=add
}
ENTRY entry {
  p0 = s32[32,4096] parameter(0)
  ROOT fusion = s32[4096,32] fusion(p0), kind=kCustom, calls=fused,
    backend_config={"fusion_backend_config": {"kind":"__triton"}}
}
)"}),
    [](const ::testing::TestParamInfo<RegisterFitTestCase>& info) {
      return info.param.name;
    });
TEST_F(GpuIndexingPerformanceModelTest,
       TryFindTopKBestTilings_PrunesReductionDimensionTilings) {
  auto get_top_k_for_hlo = [&](absl::string_view hlo) {
    auto module = ParseAndReturnVerifiedModule(hlo);
    CHECK_OK(module);
    module.value()
        ->mutable_config()
        .mutable_debug_options()
        .set_xla_gpu_experimental_enable_reduction_dimension_tiling(true);
    auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
        module.value()->entry_computation()->root_instruction());
    auto result = indexing_cost_model_
                      .TryFindTopKBestTilingsForFusionAsync(*fusion_adaptor,
                                                            /*top_k=*/1000)
                      .Await();
    CHECK_OK(result);
    return std::get<absl::InlinedVector<TiledRunTimeData, 4>>(*result);
  };
  auto get_top_k = [&](int64_t d0, int64_t d1, int64_t reduce_dim,
                       absl::string_view type = "f32",
                       absl::string_view reducer = "add") {
    return get_top_k_for_hlo(absl::Substitute(
        R"(
HloModule m
reducer {
  p0 = $4[] parameter(0)
  p1 = $4[] parameter(1)
  ROOT r = $4[] $5(p0, p1)
}
fused {
  p0 = $4[$0,$1]{1,0} parameter(0)
  c0 = $4[] constant(0)
  ROOT reduce = $4[$2]{0} reduce(p0, c0), dimensions={$3}, to_apply=reducer
}
ENTRY main {
  p0 = $4[$0,$1]{1,0} parameter(0)
  ROOT fusion = $4[$2]{0} fusion(p0), kind=kCustom, calls=fused
})",
        d0, d1, reduce_dim == 0 ? d1 : d0, reduce_dim, type, reducer));
  };
  auto seq_tiles_are = [](auto matcher) {
    return Field(&TiledRunTimeData::block_level_parameters,
                 Field(&BlockLevelParameters::sequential_tile_sizes, matcher));
  };

  // Contiguous reductions are kept untiled.
  EXPECT_THAT(get_top_k(128, 256, /*reduce_dim=*/1),
              Each(seq_tiles_are(IsEmpty())));
  EXPECT_THAT(get_top_k(128, 192, /*reduce_dim=*/1),
              Each(seq_tiles_are(IsEmpty())));
  EXPECT_THAT(get_top_k(16, 65536, /*reduce_dim=*/1),
              Each(seq_tiles_are(IsEmpty())));

  // Strided reduction with reduction_size > 64 and minor_parallel >= 32 is
  // tiled at 1/16 of the reduction size or left untiled. All the dimensions
  // that are more minor than the reduction dimension count towards
  // minor_parallel.
  auto strided = get_top_k_for_hlo(R"(
HloModule m
add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}
fused {
  p0 = f32[1024,16,16]{2,1,0} parameter(0)
  c0 = f32[] constant(0)
  ROOT reduce = f32[16,16]{1,0} reduce(p0, c0), dimensions={0}, to_apply=add
}
ENTRY main {
  p0 = f32[1024,16,16]{2,1,0} parameter(0)
  ROOT fusion = f32[16,16]{1,0} fusion(p0), kind=kCustom, calls=fused
})");
  EXPECT_THAT(strided, Contains(seq_tiles_are(ElementsAre(64))));
  EXPECT_THAT(strided, Each(seq_tiles_are(AnyOf(IsEmpty(), ElementsAre(64)))));

  // Tiled loops accumulate in the output type, so sub-32-bit float reductions
  // are only tiled for exact reducers such as `maximum`. Other reducers produce
  // wrong results: e.g. a bf16 sum stops growing once the accumulator is much
  // larger than the partial sum of one iteration.
  EXPECT_THAT(get_top_k(128, 256, /*reduce_dim=*/0, "bf16", "add"),
              Each(seq_tiles_are(IsEmpty())));
  EXPECT_THAT(get_top_k(128, 256, /*reduce_dim=*/0, "bf16", "maximum"),
              Contains(seq_tiles_are(ElementsAre(8))));

  // Strided reductions with reduction_size <= 64 or minor_parallel < 32 are
  // kept untiled.
  EXPECT_THAT(get_top_k(64, 256, /*reduce_dim=*/0),
              Each(seq_tiles_are(IsEmpty())));
  EXPECT_THAT(get_top_k(128, 16, /*reduce_dim=*/0),
              Each(seq_tiles_are(IsEmpty())));

  // Multi-dimension reductions are kept untiled.
  EXPECT_THAT(get_top_k_for_hlo(R"(
HloModule m
add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}
fused {
  p0 = f32[8,16,512]{2,1,0} parameter(0)
  c0 = f32[] constant(0)
  ROOT reduce = f32[8]{0} reduce(p0, c0), dimensions={1,2}, to_apply=add
}
ENTRY main {
  p0 = f32[8,16,512]{2,1,0} parameter(0)
  ROOT fusion = f32[8]{0} fusion(p0), kind=kCustom, calls=fused
})"),
              Each(seq_tiles_are(IsEmpty())));

  // Each strided reduction of a fusion is tiled at its own size or left
  // untiled, independently of the others. Contiguous reductions are kept
  // untiled.
  auto multiple = get_top_k_for_hlo(R"(
HloModule m
add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}
fused {
  p0 = f32[128,256]{1,0} parameter(0)
  p1 = f32[256,256]{1,0} parameter(1)
  p2 = f32[256,128]{1,0} parameter(2)
  c0 = f32[] constant(0)
  r0 = f32[256]{0} reduce(p0, c0), dimensions={0}, to_apply=add
  r1 = f32[256]{0} reduce(p1, c0), dimensions={0}, to_apply=add
  r2 = f32[256]{0} reduce(p2, c0), dimensions={1}, to_apply=add
  sum = f32[256]{0} add(r0, r1)
  ROOT root = f32[256]{0} add(sum, r2)
}
ENTRY main {
  p0 = f32[128,256]{1,0} parameter(0)
  p1 = f32[256,256]{1,0} parameter(1)
  p2 = f32[256,128]{1,0} parameter(2)
  ROOT fusion = f32[256]{0} fusion(p0, p1, p2), kind=kCustom, calls=fused
})");
  EXPECT_THAT(multiple, Contains(seq_tiles_are(ElementsAre(128, 16, 8))));
  EXPECT_THAT(multiple, Contains(seq_tiles_are(ElementsAre(128, 16, 128))));
  EXPECT_THAT(multiple, Contains(seq_tiles_are(ElementsAre(128, 256, 8))));
  EXPECT_THAT(multiple, Contains(seq_tiles_are(IsEmpty())));

  auto get_top_k_four_reductions = [&](absl::string_view p3_shape,
                                       int64_t r3_dim) {
    return get_top_k_for_hlo(absl::Substitute(
        R"(
HloModule m
add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}
fused {
  p0 = f32[128,32]{1,0} parameter(0)
  p1 = f32[128,32]{1,0} parameter(1)
  p2 = f32[128,32]{1,0} parameter(2)
  p3 = f32[$0]{1,0} parameter(3)
  c0 = f32[] constant(0)
  r0 = f32[32]{0} reduce(p0, c0), dimensions={0}, to_apply=add
  r1 = f32[32]{0} reduce(p1, c0), dimensions={0}, to_apply=add
  r2 = f32[32]{0} reduce(p2, c0), dimensions={0}, to_apply=add
  r3 = f32[32]{0} reduce(p3, c0), dimensions={$1}, to_apply=add
  sum0 = f32[32]{0} add(r0, r1)
  sum1 = f32[32]{0} add(sum0, r2)
  ROOT root = f32[32]{0} add(sum1, r3)
}
ENTRY main {
  p0 = f32[128,32]{1,0} parameter(0)
  p1 = f32[128,32]{1,0} parameter(1)
  p2 = f32[128,32]{1,0} parameter(2)
  p3 = f32[$0]{1,0} parameter(3)
  ROOT fusion = f32[32]{0} fusion(p0, p1, p2, p3), kind=kCustom, calls=fused
})",
        p3_shape, r3_dim));
  };

  // Up to 3 qualifying reductions are tiled (non-qualifying contiguous
  // reductions do not count toward the limit).
  EXPECT_THAT(get_top_k_four_reductions("32,128", /*r3_dim=*/1),
              Contains(seq_tiles_are(ElementsAre(128, 8, 8, 8))));

  // More than 3 qualifying reductions fall back to untiled.
  auto four_qualifying = get_top_k_four_reductions("128,32", /*r3_dim=*/0);
  EXPECT_THAT(four_qualifying, Not(IsEmpty()));
  EXPECT_THAT(four_qualifying, Each(seq_tiles_are(IsEmpty())));
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_ReduceWithReductionLoop) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  Arg_0 = f32[] parameter(0)
  Arg_1 = f32[] parameter(1)
  ROOT add = f32[] add(Arg_0, Arg_1)
}

fused_computation {
  param_0 = f32[128,1100] parameter(0)
  constant_0 = f32[] constant(0)
  ROOT reduce = f32[128] reduce(param_0, constant_0), dimensions={1}, to_apply=add
}

ENTRY main {
  param_0 = f32[128,1100] parameter(0)
  ROOT fusion = f32[128] fusion(param_0), kind=kCustom, calls=fused_computation
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  auto estimate = [&](int64_t reduction_tile_size) {
    BlockLevelParameters block_level_parameters;
    block_level_parameters.output_tile_sizes = {{8}};
    block_level_parameters.num_warps = 4;
    block_level_parameters.sequential_tile_sizes = {reduction_tile_size};
    return indexing_cost_model_.EstimateRunTimeForTiledFusion(
        *fusion_adaptor, block_level_parameters);
  };

  // No loop: the tile is padded to 2048 and covers the whole dimension.
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData no_loop, estimate(1100));
  // 2 iterations, the second one masks 948 elements.
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData loop_1024, estimate(1024));
  // 5 iterations, the last one masks 180 elements.
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData loop_256, estimate(256));

  // The operand is read exactly once regardless of the reduction tile size.
  constexpr int64_t kOperandBytes = 128 * 1100 * 4;
  EXPECT_EQ(no_loop.bytes_read, kOperandBytes);
  EXPECT_EQ(loop_1024.bytes_read, kOperandBytes);
  EXPECT_EQ(loop_256.bytes_read, kOperandBytes);
  EXPECT_EQ(loop_1024.read_time, no_loop.read_time);
  EXPECT_EQ(loop_256.read_time, no_loop.read_time);

  // The reduce is charged once per output element regardless of the reduction
  // tile size.
  const HloInstruction* reduce =
      module->entry_computation()->root_instruction()->fused_expression_root();
  const int64_t reduce_flops =
      128 * indexing_cost_model_.FlopsPerElement(reduce);
  EXPECT_EQ(no_loop.flops, reduce_flops);
  EXPECT_EQ(loop_1024.flops, reduce_flops);
  EXPECT_EQ(loop_256.flops, reduce_flops);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateSharedMemoryUsageAndDoesTilingFitInSharedMemory) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

fused_computation {
  p0 = f32[256,512] parameter(0)
  t = f32[512,256] transpose(p0), dimensions={1,0}
  ROOT out = f32[512,256] exponential(t)
}

ENTRY main {
  p0 = f32[256,512] parameter(0)
  ROOT fusion = f32[512,256] fusion(p0), kind=kCustom, calls=fused_computation
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor,
                          GetSymbolicExprContext(&mlir_context_)));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation symbolic_computation,
      TiledHloComputation::Tile(*fusion_adaptor, tiling_space->Clone()));

  ASSERT_OK(tiling_space->AssignTileSizes({32, 32}));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));

  // Transpose tile is 32 * 32 * 4 bytes = 4096 bytes.
  EXPECT_EQ(internal::EstimateSharedMemoryUsagePerBlock(tiled_computation,
                                                        device_info_),
            4096);

  // Set shared memory to 2 * 4096 bytes so {32, 32} is right at the 50% limit.
  se::DeviceDescription device_info = device_info_;
  device_info.set_shared_memory_per_core(2 * 4096);
  EXPECT_TRUE(internal::DoesTilingFitInSharedMemory(
      symbolic_computation, /*tile_sizes=*/{32, 32}, device_info));
  EXPECT_FALSE(internal::DoesTilingFitInSharedMemory(
      symbolic_computation, /*tile_sizes=*/{32, 64}, device_info));
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateSharedMemoryUsageAndDoesTilingFitInSharedMemory_Reduce) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT sum = f32[] add(p0, p1)
}

fused_computation {
  p0 = f32[256,512] parameter(0)
  c0 = f32[] constant(0)
  ROOT r = f32[256] reduce(p0, c0), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[256,512] parameter(0)
  ROOT fusion = f32[256] fusion(p0), kind=kCustom, calls=fused_computation
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor,
                          GetSymbolicExprContext(&mlir_context_)));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation symbolic_computation,
      TiledHloComputation::Tile(*fusion_adaptor, tiling_space->Clone()));

  ASSERT_OK(tiling_space->AssignTileSizes({16, 64}));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));

  // Largest live tile is 16 * 64 = 1024 -> 2 warps, and reduced_tile_size is
  // 64 > WarpSize (32).
  // Reduce output tile is 16 * 4 bytes * 2 warps = 128 bytes.
  EXPECT_EQ(internal::EstimateSharedMemoryUsagePerBlock(tiled_computation,
                                                        device_info_),
            128);

  // Set shared memory to 2 * 128 bytes so {16, 64} is right at the 50% limit.
  se::DeviceDescription device_info = device_info_;
  device_info.set_shared_memory_per_core(2 * 128);
  EXPECT_TRUE(internal::DoesTilingFitInSharedMemory(
      symbolic_computation, /*tile_sizes=*/{16, 64}, device_info));
  EXPECT_FALSE(internal::DoesTilingFitInSharedMemory(
      symbolic_computation, /*tile_sizes=*/{32, 64}, device_info));
  // When the reduced dimension tile size is <= WarpSize (32), reduction is
  // performed within registers and a single warp via shfl.sync (0 B SMEM).
  device_info.set_shared_memory_per_core(0);
  EXPECT_TRUE(internal::DoesTilingFitInSharedMemory(
      symbolic_computation, /*tile_sizes=*/{32, 32}, device_info));
}

constexpr absl::string_view kArgmaxWithS64IndexFusion = R"(
HloModule m

argmax {
  acc_v = f32[] parameter(0)
  acc_i = s64[] parameter(1)
  v = f32[] parameter(2)
  i = s64[] parameter(3)
  ge = pred[] compare(acc_v, v), direction=GE
  best_v = f32[] select(ge, acc_v, v)
  best_i = s64[] select(ge, acc_i, i)
  ROOT r = (f32[], s64[]) tuple(best_v, best_i)
}

fused_computation {
  p0 = f32[256,512] parameter(0)
  idx = s64[256,512] iota(), iota_dimension=1
  c0 = f32[] constant(-inf)
  c1 = s64[] constant(0)
  ROOT r = (f32[256], s64[256]) reduce(p0, idx, c0, c1), dimensions={1}, to_apply=argmax
}

ENTRY main {
  p0 = f32[256,512] parameter(0)
  ROOT fusion = (f32[256], s64[256]) fusion(p0), kind=kCustom, calls=fused_computation
}
)";

TEST_F(GpuIndexingPerformanceModelTest,
       VariadicReduceCountsAllOutputsForSharedMemory) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kArgmaxWithS64IndexFusion));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor,
                          GetSymbolicExprContext(&mlir_context_)));
  ASSERT_OK(tiling_space->AssignTileSizes({16, 64}));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));

  // The output tile holds 16 elements of each output: 16 * (4 + 8) = 192
  // bytes, not the 64 bytes of the first output alone. The reduced tile size
  // (64) is larger than a warp, and the largest live tile (16 * 64 = 1024)
  // needs 2 warps that each store their partial output tile: 2 * 192 bytes.
  EXPECT_EQ(internal::EstimateSharedMemoryUsagePerBlock(tiled_computation,
                                                        device_info_),
            384);
}

TEST_F(GpuIndexingPerformanceModelTest,
       VariadicReduceCountsAllOutputsForRegisters) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kArgmaxWithS64IndexFusion));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor,
                          GetSymbolicExprContext(&mlir_context_)));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation symbolic_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));

  // Roots, operands and iotas may use 40% of the registers: 320.
  se::DeviceDescription device_info = device_info_;
  device_info.set_registers_per_block_limit(800);
  // The parameter tile takes 4 * 32 = 128 registers, the 64-bit iota tile
  // 2 * 128 = 256, and the reduce tile 4 elements * (1 + 2) = 12.
  EXPECT_TRUE(
      internal::DoesTilingFitInRegisters(*fusion_adaptor, symbolic_computation,
                                         /*tile_sizes=*/{4, 32}, device_info));
  // The input tiles still take 128 and 256 registers. The reduce tile takes
  // 128 elements * (1 + 2) = 384 registers, which is over the limit. Twice
  // the first output (256 registers) would fit.
  EXPECT_FALSE(
      internal::DoesTilingFitInRegisters(*fusion_adaptor, symbolic_computation,
                                         /*tile_sizes=*/{128, 1}, device_info));
}

TEST_F(GpuIndexingPerformanceModelTest,
       RegistersOfEachOutputAreCountedWithItsOwnTileSize) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

fused_computation {
  p0 = f32[16,512] parameter(0)
  p1 = s64[16,256] parameter(1)
  p2 = s64[16,256] parameter(2)
  ag = (f32[32,512], s64[32,256], s64[32,256]) all-gather(p0, p1, p2), replica_groups={{0,1}}, dimensions={0}
  gte0 = f32[32,512] get-tuple-element(ag), index=0
  gte1 = s64[32,256] get-tuple-element(ag), index=1
  gte2 = s64[32,256] get-tuple-element(ag), index=2
  ROOT t = (f32[32,512], s64[32,256], s64[32,256]) tuple(gte0, gte1, gte2)
}

ENTRY main {
  p0 = f32[16,512] parameter(0)
  p1 = s64[16,256] parameter(1)
  p2 = s64[16,256] parameter(2)
  ROOT fusion = (f32[32,512], s64[32,256], s64[32,256]) fusion(p0, p1, p2), kind=kCustom, calls=fused_computation
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor,
                          GetSymbolicExprContext(&mlir_context_)));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation symbolic_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));

  // Roots and operands may use 40% of the registers (516), the all-gather all
  // of them (1290).
  se::DeviceDescription device_info = device_info_;
  device_info.set_registers_per_block_limit(1290);
  // Outputs use 512 + 2 * 256 + 2 * 8 = 1040 registers (fits). Reusing tile 0
  // (2560) or pairing an s64 output with tile 0 (>= 1296) would exceed 1290.
  EXPECT_TRUE(internal::DoesTilingFitInRegisters(
      *fusion_adaptor, symbolic_computation,
      /*tile_sizes=*/{1, 512, 1, 256, 1, 8}, device_info));
  // Each root and operand uses 512 registers (<= 516), while all three outputs
  // of the all-gather together use 512 + 512 + 512 = 1536 > 1290. Ignoring any
  // output or reusing tile 2 (1280) would wrongly fit.
  EXPECT_FALSE(internal::DoesTilingFitInRegisters(
      *fusion_adaptor, symbolic_computation,
      /*tile_sizes=*/{1, 512, 1, 256, 1, 256}, device_info));
}

TEST_F(GpuIndexingPerformanceModelTest,
       VariadicReduceWritesEachOutputAtItsOwnRate) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kArgmaxWithS64IndexFusion));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData result,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *fusion_adaptor, BlockLevelParameters{/*output_tile_sizes=*/{{4}},
                                                /*num_warps=*/1}));

  // A tile of 4 elements is 16 bytes of f32 (0.25 of a 64-byte transaction)
  // and 32 bytes of s64 (0.5 of a 64-byte transaction).
  ASSERT_EQ(device_info_.dram_to_l2_transaction_size_bytes(), 64);
  const double peak_bw = device_info_.memory_bandwidth();
  EXPECT_NEAR(
      absl::ToDoubleNanoseconds(result.write_time),
      absl::ToDoubleNanoseconds(absl::Seconds(256 * 4 / (0.25 * peak_bw)) +
                                absl::Seconds(256 * 8 / (0.5 * peak_bw))),
      1.0);
}

TEST_F(GpuIndexingPerformanceModelTest, ScanRootWriteTimeIncludesUntiledCarry) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  p0 = f32[4096] parameter(0)
  p1 = f32[4096] parameter(1)
  sum = f32[4096] add(p0, p1)
  ROOT tuple = (f32[4096], f32[4096]) tuple(sum, sum)
}

scan_fusion {
  p0 = f32[4096,16] parameter(0)
  init = f32[4096] parameter(1)
  ROOT scan = (f32[4096,16], f32[4096]) scan(p0, init), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add
}

ENTRY main {
  p0 = f32[4096,16] parameter(0)
  init = f32[4096] parameter(1)
  ROOT fusion = (f32[4096,16], f32[4096]) fusion(p0, init), kind=kCustom, calls=scan_fusion
}
)"));
  ASSERT_EQ(device_info_.dram_to_l2_transaction_size_bytes(), 64);
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  BlockLevelParameters params;
  params.output_tile_sizes = {{1}};
  params.sequential_tile_sizes = {16};
  params.num_warps = 1;
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData result,
                       indexing_cost_model_.EstimateRunTimeForTiledFusion(
                           *fusion_adaptor, params));

  // Output 0's tile is 16 f32 elements (64 bytes = full transaction). The
  // untiled carry (4096 f32 elements) must still be included in write_time.
  const int64_t total_bytes = (4096 * 16 + 4096) * 4;
  EXPECT_EQ(result.bytes_written, total_bytes);
  EXPECT_NEAR(
      absl::ToDoubleNanoseconds(result.write_time),
      absl::ToDoubleNanoseconds(absl::Seconds(static_cast<double>(total_bytes) /
                                              device_info_.memory_bandwidth())),
      1.0);

  // With sequential_tile_sizes = {4}, the scan runs 16 / 4 = 4 iterations per
  // output tile (4096 * 4 = 16384 root tile executions).
  const HloInstruction* scan =
      module->entry_computation()->root_instruction()->fused_expression_root();
  const int64_t scan_flops = indexing_cost_model_.FlopsPerElement(scan);
  ASSERT_GT(scan_flops, 0);
  params.sequential_tile_sizes = {4};
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData iter_result,
                       indexing_cost_model_.EstimateRunTimeForTiledFusion(
                           *fusion_adaptor, params));
  const int64_t num_root_executions = 4096 * 4;
  EXPECT_EQ(iter_result.flops, scan_flops * 4 * num_root_executions);
  EXPECT_EQ(iter_result.bytes_read, (4 * 4 + 4 * 1) * num_root_executions);
}

TEST_F(GpuIndexingPerformanceModelTest,
       VariadicReduceCountsAllOutputsForOccupancy) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  acc0 = f32[] parameter(0)
  acc1 = s64[] parameter(1)
  x0 = f32[] parameter(2)
  x1 = s64[] parameter(3)
  sum0 = f32[] add(acc0, x0)
  sum1 = s64[] add(acc1, x1)
  ROOT r = (f32[], s64[]) tuple(sum0, sum1)
}

fused_computation {
  p0 = f32[3145728,16] parameter(0)
  p1 = s64[3145728,16] parameter(1)
  c0 = f32[] constant(0)
  c1 = s64[] constant(0)
  ROOT r = (f32[3145728], s64[3145728]) reduce(p0, p1, c0, c1), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[3145728,16] parameter(0)
  p1 = s64[3145728,16] parameter(1)
  ROOT fusion = (f32[3145728], s64[3145728]) fusion(p0, p1), kind=kCustom, calls=fused_computation
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  BlockLevelParameters params;
  params.output_tile_sizes = {{8192}};
  params.sequential_tile_sizes = {1};
  params.num_warps = 8;
  ASSERT_OK_AND_ASSIGN(EstimateRunTimeData data,
                       indexing_cost_model_.EstimateRunTimeForTiledFusion(
                           *fusion_adaptor, params));

  const absl::Duration memory_time = data.read_time + data.write_time;
  const absl::Duration fully_overlapped =
      GpuPerformanceModelBase::CombineComputeAndMemoryAccessTime(
          data.compute_time, memory_time);
  const double lost_overlap_fraction =
      absl::FDivDuration(data.exec_time - fully_overlapped,
                         data.compute_time + memory_time - fully_overlapped);
  // Counting both outputs gives the reduce tile 8192 * (1 + 2) = 24576
  // registers (vs 16384 for p1), limiting each 65536-register core to 2
  // resident blocks instead of 4.
  EXPECT_NEAR(lost_overlap_fraction, 1.0 / 2, 1e-4);
}

TEST_F(GpuIndexingPerformanceModelTest,
       DoesTilingFitInSharedMemory_IgnoresUnfusedProducerOperands) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT sum = f32[] add(p0, p1)
}

fused_computation {
  p0 = f32[256,128] parameter(0)
  p1 = f32[256,128] parameter(1)
  ROOT out = f32[256,128] add(p0, p1)
}

ENTRY main {
  p0 = f32[256,128,64] parameter(0)
  p1 = f32[128,256] parameter(1)
  c0 = f32[] constant(0)
  unfused_reduce = f32[256,128] reduce(p0, c0), dimensions={2}, to_apply=add
  unfused_transpose = f32[256,128] transpose(p1), dimensions={1,0}
  ROOT fusion = f32[256,128] fusion(unfused_reduce, unfused_transpose),
    kind=kCustom, calls=fused_computation
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor,
                          GetSymbolicExprContext(&mlir_context_)));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation symbolic_computation,
      TiledHloComputation::Tile(*fusion_adaptor, tiling_space->Clone()));

  ASSERT_OK(tiling_space->AssignTileSizes({32, 32}));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_computation,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));

  EXPECT_EQ(internal::EstimateSharedMemoryUsagePerBlock(tiled_computation,
                                                        device_info_),
            0);
  EXPECT_TRUE(internal::DoesTilingFitInSharedMemory(
      symbolic_computation, /*tile_sizes=*/{32, 32}, device_info_));
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledFusion_AccountsForSharedMemoryUsage) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT sum = f32[] add(p0, p1)
}

fused_computation {
  p0 = f32[256,512] parameter(0)
  t = f32[512,256] transpose(p0), dimensions={1,0}
  c0 = f32[] constant(0)
  ROOT r = f32[512] reduce(t, c0), dimensions={1}, to_apply=add
}

ENTRY main {
  p0 = f32[256,512] parameter(0)
  ROOT fusion = f32[512] fusion(p0), kind=kCustom, calls=fused_computation
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  // Output tile size is {32} and reduction dimension is 256, so the transpose
  // tile is 32 * 256 * 4 bytes = 32768 bytes, which dominates the reduce
  // shared memory (32 * 4 bytes * 8 warps = 1024 bytes).
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData runtime_data,
      indexing_cost_model_.EstimateRunTimeForTiledFusion(
          *fusion_adaptor, BlockLevelParameters{/*output_tile_sizes=*/{{32}}}));
  EXPECT_EQ(runtime_data.shared_memory_per_block_bytes, 32768);
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindTopKBestTilings_FiltersTilingsExceedingSharedMemoryLimit) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m

fused_computation {
  p0 = f32[256,512] parameter(0)
  t = f32[512,256] transpose(p0), dimensions={1,0}
  ROOT out = f32[512,256] exponential(t)
}

ENTRY main {
  p0 = f32[256,512] parameter(0)
  ROOT fusion = f32[512,256] fusion(p0), kind=kCustom, calls=fused_computation
}
)"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());

  // Allow at most 4096 bytes of shared memory per block (50% of 8192 bytes).
  se::DeviceDescription constrained_device_info = device_info_;
  constrained_device_info.set_shared_memory_per_core(2 * 4096);
  HloFusionAnalysisCache analysis_cache(constrained_device_info);
  GpuPerformanceModelWithIndexingAnalysis cost_model(
      &constrained_device_info, &analysis_cache,
      HloCostAnalysis::DefaultShapeSize,
      /*enable_same_shape_multi_output_fusion=*/false,
      &symbolic_expr_context_pool_);

  ASSERT_OK_AND_ASSIGN(
      TopKTiledRunTimeDataOrError top_k_result,
      cost_model
          .TryFindTopKBestTilingsForFusionAsync(*fusion_adaptor, /*top_k=*/1000)
          .Await());
  ASSERT_TRUE((std::holds_alternative<absl::InlinedVector<TiledRunTimeData, 4>>(
      top_k_result)));
  const auto& candidates =
      std::get<absl::InlinedVector<TiledRunTimeData, 4>>(top_k_result);
  ASSERT_FALSE(candidates.empty());

  auto output_tiles_are = [](auto matcher) {
    return Field(&TiledRunTimeData::block_level_parameters,
                 Field(&BlockLevelParameters::output_tile_sizes, matcher));
  };
  // {32, 32} uses 32 * 32 * 4 = 4096 bytes and fits within the 50% limit,
  // whereas {32, 64} uses 8192 bytes and is filtered out.
  EXPECT_THAT(candidates,
              Contains(output_tiles_are(ElementsAre(ElementsAre(32, 32)))));
  EXPECT_THAT(
      candidates,
      Not(Contains(output_tiles_are(ElementsAre(ElementsAre(32, 64))))));
  for (const TiledRunTimeData& candidate : candidates) {
    EXPECT_LE(candidate.runtime_data.shared_memory_per_block_bytes, 4096);
  }
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledHloComputationNumTilesPerPidPartialLastProgram) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  p0 = f32[10,256] parameter(0)
  e0 = f32[10,256] exponential(p0)
  e1 = f32[10,256] exponential(e0)
  e2 = f32[10,256] exponential(e1)
  ROOT e3 = f32[10,256] exponential(e2)
}

ENTRY main {
  p0 = f32[10,256] parameter(0)
  ROOT fusion = f32[10,256] fusion(p0), kind=kCustom, calls=fused_computation
}
)hlo"));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  const HloInstruction* root = fusion->fused_expression_root();
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> space,
      TilingSpace::Create(*fusion_adaptor,
                          GetSymbolicExprContext(&mlir_context_)));
  ASSERT_OK_AND_ASSIGN(TiledHloComputation tiled_computation,
                       TileFusion(*fusion_adaptor, std::move(space),
                                  /*tile_sizes=*/{1, 256}));

  BlockLevelParameters params_1;
  params_1.num_warps = 1;
  params_1.num_tiles_per_pid = 1;
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData result_1,
      indexing_cost_model_.EstimateRunTimeForTiledHloComputation(
          *fusion_adaptor, tiled_computation, params_1));

  // 10 tiles with num_tiles_per_pid = 4 launches 3 programs (4 + 4 + 2 valid
  // tiles). Work counts stay at 10 tiles (not 12 or 3), while fewer active
  // blocks on an 84-core GPU increase execution time.
  BlockLevelParameters params_4;
  params_4.num_warps = 1;
  params_4.num_tiles_per_pid = 4;
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData result_4,
      indexing_cost_model_.EstimateRunTimeForTiledHloComputation(
          *fusion_adaptor, tiled_computation, params_4));

  const int64_t exp_flops = indexing_cost_model_.FlopsPerElement(root);
  ASSERT_GT(exp_flops, 0);
  const int64_t expected_flops = 4 * 10 * 256 * exp_flops;
  const int64_t expected_bytes_read = 10 * 256 * 4;
  EXPECT_EQ(result_1.flops, expected_flops);
  EXPECT_EQ(result_4.flops, expected_flops);
  EXPECT_EQ(result_1.bytes_read, expected_bytes_read);
  EXPECT_EQ(result_4.bytes_read, expected_bytes_read);
  ASSERT_GT(result_1.compute_time, result_1.read_time + result_1.write_time);
  EXPECT_GT(result_4.exec_time, result_1.exec_time);
}

TEST_F(
    GpuIndexingPerformanceModelTest,
    EstimateRunTimeForTiledHloComputationVariadicCollectiveUsesScheduleTileCount) {
  // Put the smaller root (c1, 2 tiles/peer) first so using roots().front()
  // would undercount the zipped schedule.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  p0 = f32[1,64] parameter(0)
  p1 = f32[1,32] parameter(1)
  ag = (f32[2,64], f32[2,32]) all-gather(p0, p1),
    replica_groups={{0,1}}, dimensions={0}
  gte0 = f32[2,64] get-tuple-element(ag), index=0
  gte1 = f32[2,32] get-tuple-element(ag), index=1
  c0 = f32[2,64] abs(gte0)
  c1 = f32[2,32] abs(gte1)
  ROOT tuple = (f32[2,32], f32[2,64]) tuple(c1, c0)
}

ENTRY main {
  p0 = f32[1,64] parameter(0)
  p1 = f32[1,32] parameter(1)
  ROOT fusion = (f32[2,32], f32[2,64]) fusion(p0, p1), kind=kCustom,
    calls=fused_computation
}
)hlo"));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  const HloInstruction* tuple = fusion->fused_expression_root();
  const HloInstruction* c1 = tuple->operand(0);
  const HloInstruction* c0 = tuple->operand(1);
  const HloInstruction* p0 =
      fusion->fused_instructions_computation()->parameter_instruction(0);
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> space,
      TilingSpace::Create(*fusion_adaptor,
                          GetSymbolicExprContext(&mlir_context_)));
  // 2 peers * max(4, 2) = 8 zipped tiles (<= 16 blocks so RTX A6000 DRAM
  // bandwidth scales with schedule.num_pids rather than saturating).
  ASSERT_OK_AND_ASSIGN(TiledHloComputation tiled_computation,
                       TileFusion(*fusion_adaptor, std::move(space),
                                  /*tile_sizes=*/{1, 16, 1, 16}));

  BlockLevelParameters params;
  params.num_warps = 1;
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData result,
      indexing_cost_model_.EstimateRunTimeForTiledHloComputation(
          *fusion_adaptor, tiled_computation, params));

  const int64_t expected_flops =
      8 * (16 * indexing_cost_model_.FlopsPerElement(c0) +
           16 * indexing_cost_model_.FlopsPerElement(c1));
  EXPECT_EQ(result.flops, expected_flops);
  EXPECT_EQ(result.bytes_read, 8 * (16 + 16) * 4);
  EXPECT_EQ(result.bytes_written, (2 * 64 + 2 * 32) * 4);
  const absl::Duration expected_read_time =
      GpuPerformanceModelBase::ReadTimeWithDRAMHeuristic(
          device_info_, /*num_blocks=*/8, /*n_bytes_net=*/64 * 4,
          /*n_bytes_total=*/8 * 16 * 4, p0->shape().element_type(),
          /*hbm_bandwidth_utilization_rate=*/1.0) +
      GpuPerformanceModelBase::ReadTimeWithDRAMHeuristic(
          device_info_, /*num_blocks=*/8, /*n_bytes_net=*/32 * 4,
          /*n_bytes_total=*/8 * 16 * 4, p0->shape().element_type(),
          /*hbm_bandwidth_utilization_rate=*/1.0);
  EXPECT_EQ(result.read_time, expected_read_time);
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTiledHloComputationDotUsesScheduleNumTilesForWaves) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  lhs = bf16[4096,1024] parameter(0)
  rhs = bf16[1024,4096] parameter(1)
  ROOT dot = bf16[4096,4096] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY main {
  lhs = bf16[4096,1024] parameter(0)
  rhs = bf16[1024,4096] parameter(1)
  ROOT fusion = bf16[4096,4096] fusion(lhs, rhs), kind=kCustom,
    calls=fused_computation
}
)hlo"));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> space,
      TilingSpace::Create(*fusion_adaptor,
                          GetSymbolicExprContext(&mlir_context_)));
  // 32 * 32 = 1024 dot tiles; with num_tiles_per_pid = 4, num_pids = 256 while
  // LaunchConfig.threadblock_count still uses schedule.num_tiles (1024).
  ASSERT_OK_AND_ASSIGN(TiledHloComputation tiled_computation,
                       TileFusion(*fusion_adaptor, std::move(space),
                                  /*tile_sizes=*/{128, 128, 32}));

  BlockLevelParameters params_1;
  params_1.num_warps = 4;
  params_1.num_stages = 2;
  params_1.num_tiles_per_pid = 1;
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData result_1,
      indexing_cost_model_.EstimateRunTimeForTiledHloComputation(
          *fusion_adaptor, tiled_computation, params_1));
  ASSERT_NE(result_1.exec_time, absl::InfiniteDuration());
  ASSERT_GT(result_1.compute_utilization, 0.0);

  BlockLevelParameters params_4 = params_1;
  params_4.num_tiles_per_pid = 4;
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData result_4,
      indexing_cost_model_.EstimateRunTimeForTiledHloComputation(
          *fusion_adaptor, tiled_computation, params_4));

  EXPECT_EQ(result_4.flops, result_1.flops);
  EXPECT_EQ(result_4.bytes_read, result_1.bytes_read);
  EXPECT_EQ(result_4.exec_time, result_1.exec_time);
}

TEST_F(GpuIndexingPerformanceModelTest,
       TryFindTopKBestTilingsForFusionAsyncSkipsUnschedulableCandidates) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  p0 = f32[2] parameter(0)
  p1 = f32[2] parameter(1)
  ag = (f32[4], f32[4]) all-gather(p0, p1),
    replica_groups={{0,1}}, dimensions={0}
  gte0 = f32[4] get-tuple-element(ag), index=0
  gte1 = f32[4] get-tuple-element(ag), index=1
  s0 = f32[3] slice(gte0), slice={[0:3]}
  ROOT tuple = (f32[3], f32[4]) tuple(s0, gte1)
}

ENTRY main {
  p0 = f32[2] parameter(0)
  p1 = f32[2] parameter(1)
  ROOT fusion = (f32[3], f32[4]) fusion(p0, p1), kind=kCustom,
    calls=fused_computation
}
)hlo"));
  HloInstruction* fusion = module->entry_computation()->root_instruction();
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  // Tile size 1 on s0[3] divides the per-rank size (2) so tiling succeeds, but
  // produces 3 blocks, which is not a multiple of the 2 peers, so GetSchedule
  // fails.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<TilingSpace> space,
      TilingSpace::Create(*fusion_adaptor,
                          GetSymbolicExprContext(&mlir_context_)));
  ASSERT_OK_AND_ASSIGN(TiledHloComputation unschedulable_tiled,
                       TileFusion(*fusion_adaptor, std::move(space),
                                  /*tile_sizes=*/{1, 2}));
  BlockLevelParameters params;
  params.num_warps = 1;
  ASSERT_THAT(indexing_cost_model_.EstimateRunTimeForTiledHloComputation(
                  *fusion_adaptor, unschedulable_tiled, params),
              absl_testing::StatusIs(
                  absl::StatusCode::kUnimplemented,
                  HasSubstr("not a multiple of the number of peers")));

  // Candidate search must skip the unschedulable candidates instead of failing,
  // and keep the schedulable tile size 2 on s0[3] (2 blocks = 1 per peer).
  ASSERT_OK_AND_ASSIGN(
      TopKTiledRunTimeDataOrError top_k_result,
      indexing_cost_model_
          .TryFindTopKBestTilingsForFusionAsync(*fusion_adaptor, /*top_k=*/100)
          .Await());
  ASSERT_TRUE((std::holds_alternative<absl::InlinedVector<TiledRunTimeData, 4>>(
      top_k_result)));
  const auto& candidates =
      std::get<absl::InlinedVector<TiledRunTimeData, 4>>(top_k_result);
  auto output_tiles_are = [](auto matcher) {
    return Field(&TiledRunTimeData::block_level_parameters,
                 Field(&BlockLevelParameters::output_tile_sizes, matcher));
  };
  EXPECT_THAT(
      candidates,
      UnorderedElementsAre(
          output_tiles_are(ElementsAre(ElementsAre(2), ElementsAre(1))),
          output_tiles_are(ElementsAre(ElementsAre(2), ElementsAre(2)))));
}

TEST_F(GpuIndexingPerformanceModelTest, EstimateRunTimeForTritonWithTiling) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m
comp_legacy {
  p0 = f32[128,256] parameter(0)
  ROOT neg = f32[128,256] negate(p0)
}
comp_tiling {
  p0 = f32[128,256] parameter(0)
  ROOT neg = f32[128,256] negate(p0)
}
ENTRY e {
  p0 = f32[128,256] parameter(0)
  legacy = f32[128,256] fusion(p0), kind=kCustom, calls=comp_legacy,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{
      "output_tiles":[{"sizes":["16","64"]}],"num_warps":"4","num_ctas":"1","num_stages":"1"}}}
  tiling = f32[128,256] fusion(p0), kind=kCustom, calls=comp_tiling,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{
      "tiling":{"anchors":[{"instruction":"root","output":["16","64"]}]},"num_warps":"4","num_ctas":"1","num_stages":"1"}}}
  ROOT out = (f32[128,256], f32[128,256]) tuple(legacy, tiling)
})hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .clear_xla_experimental_tiling_options();
  const HloInstruction* out = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      indexing_cost_model_.EstimateRunTimeForTriton(out->operand(1), nullptr),
      absl_testing::StatusIs(
          absl::StatusCode::kInvalidArgument,
          HasSubstr("xla_experimental_tiling_options=new_config")));

  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);

  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData legacy_runtime,
      indexing_cost_model_.EstimateRunTimeForTriton(out->operand(0), nullptr));
  ASSERT_OK_AND_ASSIGN(
      EstimateRunTimeData tiling_runtime,
      indexing_cost_model_.EstimateRunTimeForTriton(out->operand(1), nullptr));
  EXPECT_EQ(tiling_runtime.exec_time, legacy_runtime.exec_time);
  EXPECT_GT(tiling_runtime.exec_time, absl::ZeroDuration());
}

TEST_F(GpuIndexingPerformanceModelTest,
       EstimateRunTimeForTritonRejectsMixedConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m
comp_mixed {
  p0 = f32[128,256] parameter(0)
  ROOT neg = f32[128,256] negate(p0)
}
ENTRY e {
  p0 = f32[128,256] parameter(0)
  ROOT mixed = f32[128,256] fusion(p0), kind=kCustom, calls=comp_mixed,
    backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{
      "output_tiles":[{"sizes":["16","64"]}],"tiling":{"anchors":[{"instruction":"root","output":["16","64"]}]},"num_warps":"4","num_ctas":"1","num_stages":"1"}}}
})hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  const HloInstruction* mixed = module->entry_computation()->root_instruction();
  EXPECT_THAT(indexing_cost_model_.EstimateRunTimeForTriton(mixed, nullptr),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                     HasSubstr("Cannot combine tiling")));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
