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

#include "xla/backends/cpu/codegen/tiled/tiled_fusion_emitter.h"

#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/backends/cpu/codegen/fusion_compiler.h"
#include "xla/codegen/tiling/tiling_space.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/buffer_value.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/service/logical_buffer.h"

namespace xla {
namespace cpu {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;

class TiledFusionEmitterTest : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<std::unique_ptr<BufferAssignment>> RunBufferAssignment(
      const HloModule& hlo) {
    return BufferAssigner::Run(
        &hlo, std::make_unique<DependencyHloOrdering>(&hlo),
        [](const BufferValue& buffer) {
          return CpuExecutable::ShapeSizeBytes(buffer.shape());
        },
        &alias_info_, [](LogicalBuffer::Color) { return /*alignment=*/1; },
        BufferAssigner::Options{});
  }

  AliasInfo alias_info_;
};

TEST_F(TiledFusionEmitterTest, EvaluatesMultipleCandidates) {
  constexpr absl::string_view kReshapeHlo = R"(
    res_computation {
      p0 = f32[36] parameter(0)
      ROOT reshape = f32[6,6] bitcast(p0)
    }

    ENTRY main {
      p0 = f32[36] parameter(0)
      ROOT wrapped_reshape = f32[6,6] fusion(p0), kind=kLoop, calls=res_computation
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnVerifiedModule(kReshapeHlo));
  auto& debug_options = hlo_module->mutable_config().mutable_debug_options();
  debug_options.set_xla_cpu_experimental_enable_tiling_propagation(true);

  ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                       RunBufferAssignment(*hlo_module));
  auto fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());

  auto mlir_context = FusionCompiler::CreateContext();

  TiledEmissionResult result =
      EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                            "wrapped_reshape", /*num_work_groups=*/1);

  EXPECT_TRUE(result.tiling_succeeded);
  EXPECT_OK(result.kernel.status());

  // Assert that this fusion has multiple tiling candidates.
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<gpu::TilingSpace> tiling_space,
      gpu::TilingSpace::Create(*fusion_adaptor, mlir_context.get()));
  ASSERT_OK_AND_ASSIGN(auto candidates, tiling_space->GetCandidateTilings());
  EXPECT_GT(candidates.size(), 1);
}

TEST_F(TiledFusionEmitterTest, EmitsGemvDotsWithPortedTileSizes) {
  // Use f64 so vector register count (4 for 256-bit) differs from tiling
  // factor (8), verifying row-major vs col-major layout selection.
  constexpr absl::string_view kRowMajorF64Gemv = R"(
    gemv_comp {
      p0 = f64[64,32]{1,0} parameter(0)
      p1 = f64[32] parameter(1)
      ROOT dot = f64[64] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f64[64,32]{1,0} parameter(0)
      p1 = f64[32] parameter(1)
      ROOT wrapped = f64[64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kRowMajorF64Gemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemv_row", /*num_work_groups=*/1);
    EXPECT_TRUE(result.tiling_succeeded);
    ASSERT_OK(result.kernel.status());
    EXPECT_THAT(result.kernel->source().ToString(),
                HasSubstr("tensor<8x4xf64>"));
  }

  constexpr absl::string_view kColMajorF64Gemv = R"(
    gemv_comp {
      p0 = f64[64,32]{0,1} parameter(0)
      p1 = f64[32] parameter(1)
      ROOT dot = f64[64] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f64[64,32]{0,1} parameter(0)
      p1 = f64[32] parameter(1)
      ROOT wrapped = f64[64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kColMajorF64Gemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemv_col", /*num_work_groups=*/1);
    EXPECT_TRUE(result.tiling_succeeded);
    ASSERT_OK(result.kernel.status());
    EXPECT_THAT(result.kernel->source().ToString(),
                HasSubstr("tensor<4x8xf64>"));
  }

  constexpr absl::string_view kLhsVectorF64Gemv = R"(
    gemv_comp {
      p0 = f64[1,32]{1,0} parameter(0)
      p1 = f64[32,64]{1,0} parameter(1)
      ROOT dot = f64[1,64] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f64[1,32]{1,0} parameter(0)
      p1 = f64[32,64]{1,0} parameter(1)
      ROOT wrapped = f64[1,64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kLhsVectorF64Gemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemv_lhs_vec", /*num_work_groups=*/1);
    EXPECT_TRUE(result.tiling_succeeded);
    ASSERT_OK(result.kernel.status());
    EXPECT_THAT(result.kernel->source().ToString(),
                HasSubstr("tensor<8x4xf64>"));
  }

  constexpr absl::string_view kBatchedF64Gemv = R"(
    gemv_comp {
      p0 = f64[2,64,32]{2,1,0} parameter(0)
      p1 = f64[2,32]{1,0} parameter(1)
      ROOT dot = f64[2,64] dot(p0, p1),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={1}
    }
    ENTRY main {
      p0 = f64[2,64,32]{2,1,0} parameter(0)
      p1 = f64[2,32]{1,0} parameter(1)
      ROOT wrapped = f64[2,64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kBatchedF64Gemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemv_batched", /*num_work_groups=*/1);
    EXPECT_TRUE(result.tiling_succeeded);
    ASSERT_OK(result.kernel.status());
    EXPECT_THAT(result.kernel->source().ToString(),
                HasSubstr("tensor<1x8x4xf64>"));
  }

  // BF16 accumulates in F32, so K-minor GEMV tiles K by 8 (not 16) on 256-bit
  // vectors so `HoistGemvReductionPass` stays within its 8-register cap.
  constexpr absl::string_view kRowMajorBf16Gemv = R"(
    gemv_comp {
      p0 = bf16[64,32]{1,0} parameter(0)
      p1 = bf16[32] parameter(1)
      ROOT dot = bf16[64] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = bf16[64,32]{1,0} parameter(0)
      p1 = bf16[32] parameter(1)
      ROOT wrapped = bf16[64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kRowMajorBf16Gemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemv_bf16_row", /*num_work_groups=*/1);
    EXPECT_TRUE(result.tiling_succeeded);
    ASSERT_OK(result.kernel.status());
    EXPECT_THAT(result.kernel->source().ToString(),
                HasSubstr("tensor<8x8xbf16>"));
    EXPECT_THAT(result.kernel->source().ToString(),
                Not(HasSubstr("tensor<8x16xbf16>")));
  }
}

TEST_F(TiledFusionEmitterTest, EmitsGemmDotsWithPortedTileSizes) {
  // Use f64 so vector register count (4 for 256-bit) differs from M/K tiling
  // factor (8), verifying [M=8, N=4, K=8] tile selection.
  constexpr absl::string_view kF64Gemm = R"(
    gemm_comp {
      p0 = f64[64,128]{1,0} parameter(0)
      p1 = f64[128,32]{1,0} parameter(1)
      ROOT dot = f64[64,32]{1,0} dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f64[64,128]{1,0} parameter(0)
      p1 = f64[128,32]{1,0} parameter(1)
      ROOT wrapped = f64[64,32]{1,0} fusion(p0, p1), kind=kLoop, calls=gemm_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kF64Gemm));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemm_f64", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    EXPECT_THAT(kernel_def.source().ToString(), HasSubstr("tensor<8x8xf64>"));
    EXPECT_THAT(kernel_def.source().ToString(), HasSubstr("tensor<8x4xf64>"));
    FusionCompiler compiler(
        mlir_context.get(),
        FusionCompiler::Options{/*vector_width=*/256, /*verification_level=*/1,
                                /*fast_min_max=*/false});
    EXPECT_OK(compiler.Compile(std::move(kernel_def).TakeSource()));
  }

  constexpr absl::string_view kBatchedF64Gemm = R"(
    gemm_comp {
      p0 = f64[2,64,128]{2,1,0} parameter(0)
      p1 = f64[2,128,32]{2,1,0} parameter(1)
      ROOT dot = f64[2,64,32]{2,1,0} dot(p0, p1),
        lhs_batch_dims={0}, rhs_batch_dims={0},
        lhs_contracting_dims={2}, rhs_contracting_dims={1}
    }
    ENTRY main {
      p0 = f64[2,64,128]{2,1,0} parameter(0)
      p1 = f64[2,128,32]{2,1,0} parameter(1)
      ROOT wrapped = f64[2,64,32]{2,1,0} fusion(p0, p1), kind=kLoop,
        calls=gemm_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kBatchedF64Gemm));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemm_batched", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK(result.kernel.status());
    EXPECT_THAT(result.kernel->source().ToString(),
                HasSubstr("tensor<1x8x4xf64>"));
  }

  // BF16 accumulates in F32, so tile_n must be sized for 32-bit accumulators
  // (8 for 256-bit vectors rather than 16) to avoid YMM register spills.
  constexpr absl::string_view kBf16Gemm = R"(
    gemm_comp {
      p0 = bf16[64,128]{1,0} parameter(0)
      p1 = bf16[128,32]{1,0} parameter(1)
      ROOT dot = bf16[64,32]{1,0} dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = bf16[64,128]{1,0} parameter(0)
      p1 = bf16[128,32]{1,0} parameter(1)
      ROOT wrapped = bf16[64,32]{1,0} fusion(p0, p1), kind=kLoop,
        calls=gemm_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kBf16Gemm));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemm_bf16", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    EXPECT_THAT(kernel_def.source().ToString(), HasSubstr("tensor<8x8xf32>"));
    EXPECT_THAT(kernel_def.source().ToString(),
                Not(HasSubstr("tensor<8x16xf32>")));
    FusionCompiler compiler(
        mlir_context.get(),
        FusionCompiler::Options{/*vector_width=*/256, /*verification_level=*/1,
                                /*fast_min_max=*/false});
    EXPECT_OK(compiler.Compile(std::move(kernel_def).TakeSource()));
  }

  constexpr absl::string_view kS32Gemm = R"(
    gemm_comp {
      p0 = s32[64,128]{1,0} parameter(0)
      p1 = s32[128,32]{1,0} parameter(1)
      ROOT dot = s32[64,32]{1,0} dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = s32[64,128]{1,0} parameter(0)
      p1 = s32[128,32]{1,0} parameter(1)
      ROOT wrapped = s32[64,32]{1,0} fusion(p0, p1), kind=kLoop,
        calls=gemm_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kS32Gemm));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "gemm_s32", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    FusionCompiler compiler(
        mlir_context.get(),
        FusionCompiler::Options{/*vector_width=*/256, /*verification_level=*/1,
                                /*fast_min_max=*/false});
    EXPECT_OK(compiler.Compile(std::move(kernel_def).TakeSource()));
  }
}

struct VerySmallTiledGemmTestCase {
  absl::string_view name;
  absl::string_view hlo;
};

class VerySmallTiledGemmTest
    : public TiledFusionEmitterTest,
      public ::testing::WithParamInterface<VerySmallTiledGemmTestCase> {};

TEST_P(VerySmallTiledGemmTest, EmitsAndCompiles) {
  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnVerifiedModule(GetParam().hlo));
  ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                       RunBufferAssignment(*hlo_module));
  auto fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  auto mlir_context = FusionCompiler::CreateContext();
  TiledEmissionResult result =
      EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                            "small_gemm", /*num_work_groups=*/1);
  ASSERT_TRUE(result.tiling_succeeded);
  ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
  FusionCompiler compiler(
      mlir_context.get(),
      FusionCompiler::Options{/*vector_width=*/256, /*verification_level=*/1,
                              /*fast_min_max=*/false});
  EXPECT_OK(compiler.Compile(std::move(kernel_def).TakeSource()));
}

INSTANTIATE_TEST_SUITE_P(
    VerySmallGemms, VerySmallTiledGemmTest,
    ::testing::Values(
        VerySmallTiledGemmTestCase{
            "F32_4x4x4",
            R"(
              gemm_comp {
                p0 = f32[4,4]{1,0} parameter(0)
                p1 = f32[4,4]{1,0} parameter(1)
                ROOT dot = f32[4,4]{1,0} dot(p0, p1),
                  lhs_contracting_dims={1}, rhs_contracting_dims={0}
              }
              ENTRY main {
                p0 = f32[4,4]{1,0} parameter(0)
                p1 = f32[4,4]{1,0} parameter(1)
                ROOT wrapped = f32[4,4]{1,0} fusion(p0, p1), kind=kLoop,
                  calls=gemm_comp
              }
            )",
        },
        VerySmallTiledGemmTestCase{
            "F32_5x6x7",
            R"(
              gemm_comp {
                p0 = f32[5,6]{1,0} parameter(0)
                p1 = f32[6,7]{1,0} parameter(1)
                ROOT dot = f32[5,7]{1,0} dot(p0, p1),
                  lhs_contracting_dims={1}, rhs_contracting_dims={0}
              }
              ENTRY main {
                p0 = f32[5,6]{1,0} parameter(0)
                p1 = f32[6,7]{1,0} parameter(1)
                ROOT wrapped = f32[5,7]{1,0} fusion(p0, p1), kind=kLoop,
                  calls=gemm_comp
              }
            )",
        },
        VerySmallTiledGemmTestCase{
            "F32_2x7x7",
            R"(
              gemm_comp {
                p0 = f32[2,7]{1,0} parameter(0)
                p1 = f32[7,7]{1,0} parameter(1)
                ROOT dot = f32[2,7]{1,0} dot(p0, p1),
                  lhs_contracting_dims={1}, rhs_contracting_dims={0}
              }
              ENTRY main {
                p0 = f32[2,7]{1,0} parameter(0)
                p1 = f32[7,7]{1,0} parameter(1)
                ROOT wrapped = f32[2,7]{1,0} fusion(p0, p1), kind=kLoop,
                  calls=gemm_comp
              }
            )",
        }),
    [](const ::testing::TestParamInfo<VerySmallTiledGemmTestCase>& info) {
      return std::string(info.param.name);
    });

TEST_F(TiledFusionEmitterTest, ClampsWorkGroupsToParallelTileCount) {
  // 8x16 output with [8, 8] tiles has only 2 parallel tiles, so requesting 4
  // workgroups must clamp to 2 used workgroups.
  constexpr absl::string_view kTwoTileGemm = R"(
    gemm_comp {
      p0 = f32[8,128] parameter(0)
      p1 = f32[128,16] parameter(1)
      ROOT dot = f32[8,16] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f32[8,128] parameter(0)
      p1 = f32[128,16] parameter(1)
      ROOT wrapped = f32[8,16] fusion(p0, p1), kind=kLoop, calls=gemm_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kTwoTileGemm));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "two_tile_gemm", /*num_work_groups=*/4);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    EXPECT_EQ(kernel_def.spec().num_workgroups().x, 2);
  }

  // 8x40 output with [8, 8] tiles has 5 parallel tiles; requesting 4 workgroups
  // schedules 2 tiles per pid across 3 active pids.
  constexpr absl::string_view kFiveTileGemm = R"(
    gemm_comp {
      p0 = f32[8,128] parameter(0)
      p1 = f32[128,40] parameter(1)
      ROOT dot = f32[8,40] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f32[8,128] parameter(0)
      p1 = f32[128,40] parameter(1)
      ROOT wrapped = f32[8,40] fusion(p0, p1), kind=kLoop, calls=gemm_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kFiveTileGemm));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "five_tile_gemm", /*num_work_groups=*/4);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    EXPECT_EQ(kernel_def.spec().num_workgroups().x, 3);
  }
}

TEST_F(TiledFusionEmitterTest, RejectsUnsupportedGemmDotFusions) {
  static constexpr absl::string_view kUnsupportedGemms[] = {
      // Small 2D dot routed to kNaiveLlvmIr.
      R"(
        dot_comp {
          p0 = f32[3,3] parameter(0)
          p1 = f32[3,3] parameter(1)
          ROOT dot = f32[3,3] dot(p0, p1),
            lhs_contracting_dims={1}, rhs_contracting_dims={0}
        }
        ENTRY main {
          p0 = f32[3,3] parameter(0)
          p1 = f32[3,3] parameter(1)
          ROOT wrapped = f32[3,3] fusion(p0, p1), kind=kLoop, calls=dot_comp
        }
      )",
      // Element types routed to kNaiveLlvmIr rather than kTiledLlvmIrGemm.
      R"(
        dot_comp {
          p0 = s8[16,16] parameter(0)
          p1 = s8[16,16] parameter(1)
          ROOT dot = s8[16,16] dot(p0, p1),
            lhs_contracting_dims={1}, rhs_contracting_dims={0}
        }
        ENTRY main {
          p0 = s8[16,16] parameter(0)
          p1 = s8[16,16] parameter(1)
          ROOT wrapped = s8[16,16] fusion(p0, p1), kind=kLoop, calls=dot_comp
        }
      )",
      R"(
        dot_comp {
          p0 = f16[16,16] parameter(0)
          p1 = f16[16,16] parameter(1)
          ROOT dot = f16[16,16] dot(p0, p1),
            lhs_contracting_dims={1}, rhs_contracting_dims={0}
        }
        ENTRY main {
          p0 = f16[16,16] parameter(0)
          p1 = f16[16,16] parameter(1)
          ROOT wrapped = f16[16,16] fusion(p0, p1), kind=kLoop, calls=dot_comp
        }
      )",
      // Non-canonical contracting dimension routed to kNaiveLlvmIr.
      R"(
        dot_comp {
          p0 = f32[16,16] parameter(0)
          p1 = f32[16,16] parameter(1)
          ROOT dot = f32[16,16] dot(p0, p1),
            lhs_contracting_dims={0}, rhs_contracting_dims={0}
        }
        ENTRY main {
          p0 = f32[16,16] parameter(0)
          p1 = f32[16,16] parameter(1)
          ROOT wrapped = f32[16,16] fusion(p0, p1), kind=kLoop, calls=dot_comp
        }
      )",
      // Zero-element GEMM routed to kNaiveLlvmIr.
      R"(
        dot_comp {
          p0 = f32[0,16] parameter(0)
          p1 = f32[16,16] parameter(1)
          ROOT dot = f32[0,16] dot(p0, p1),
            lhs_contracting_dims={1}, rhs_contracting_dims={0}
        }
        ENTRY main {
          p0 = f32[0,16] parameter(0)
          p1 = f32[16,16] parameter(1)
          ROOT wrapped = f32[0,16] fusion(p0, p1), kind=kLoop, calls=dot_comp
        }
      )",
  };
  for (absl::string_view hlo : kUnsupportedGemms) {
    ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "unsupported_gemm", /*num_work_groups=*/1);
    EXPECT_FALSE(result.tiling_succeeded) << hlo;
  }
}

TEST_F(TiledFusionEmitterTest, RejectsPredGemvDotFusion) {
  constexpr absl::string_view kPredGemv = R"(
    gemv_comp {
      p0 = pred[64,32] parameter(0)
      p1 = pred[32] parameter(1)
      ROOT dot = pred[64] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = pred[64,32] parameter(0)
      p1 = pred[32] parameter(1)
      ROOT wrapped = pred[64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto hlo_module,
                       ParseAndReturnVerifiedModule(kPredGemv));
  ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                       RunBufferAssignment(*hlo_module));
  auto fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  auto mlir_context = FusionCompiler::CreateContext();
  TiledEmissionResult result =
      EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                            "pred_gemv", /*num_work_groups=*/1);
  EXPECT_FALSE(result.tiling_succeeded);
}

TEST_F(TiledFusionEmitterTest, CompilesUnsignedGemvDotFusions) {
  for (absl::string_view type : {"u8", "u16", "u32", "u64"}) {
    std::string hlo = absl::Substitute(
        R"hlo(
          gemv_comp {
            p0 = $0[64,32] parameter(0)
            p1 = $0[32] parameter(1)
            ROOT dot = $0[64] dot(p0, p1),
              lhs_contracting_dims={1}, rhs_contracting_dims={0}
          }
          ENTRY main {
            p0 = $0[64,32] parameter(0)
            p1 = $0[32] parameter(1)
            ROOT wrapped = $0[64] fusion(p0, p1), kind=kLoop, calls=gemv_comp
          }
        )hlo",
        type);
    ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnVerifiedModule(hlo));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "unsigned_gemv", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    FusionCompiler compiler(
        mlir_context.get(),
        FusionCompiler::Options{/*vector_width=*/256, /*verification_level=*/1,
                                /*fast_min_max=*/false});
    EXPECT_OK(compiler.Compile(std::move(kernel_def).TakeSource()));
  }
}

TEST_F(TiledFusionEmitterTest, StackAllocaModulesDisableMemcpyBuiltins) {
  // Non-K-minor GEMV triggers InterchangeReductionLoopPass (stack alloca),
  // which must suppress memcpy/memmove libcall synthesis only when MSan is
  // enabled.
  constexpr absl::string_view kColMajorGemv = R"(
    gemv_comp {
      p0 = f32[64]{0} parameter(0)
      p1 = f32[64,128]{1,0} parameter(1)
      ROOT dot = f32[128]{0} dot(p0, p1),
        lhs_contracting_dims={0}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f32[64]{0} parameter(0)
      p1 = f32[64,128]{1,0} parameter(1)
      ROOT wrapped = f32[128]{0} fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  for (bool enable_msan : {false, true}) {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kColMajorGemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "col_major_gemv", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    FusionCompiler::Options options{/*vector_width=*/256,
                                    /*verification_level=*/1,
                                    /*fast_min_max=*/false};
    options.enable_msan = enable_msan;
    FusionCompiler compiler(mlir_context.get(), std::move(options));
    ASSERT_OK_AND_ASSIGN(auto llvm_source,
                         compiler.Compile(std::move(kernel_def).TakeSource()));
    std::string ir = llvm_source.ToString();
    if (enable_msan) {
      EXPECT_THAT(ir, HasSubstr("no-builtin-memcpy"));
      EXPECT_THAT(ir, HasSubstr("no-builtin-memmove"));
    } else {
      EXPECT_THAT(ir, Not(HasSubstr("no-builtin-memcpy")));
      EXPECT_THAT(ir, Not(HasSubstr("no-builtin-memmove")));
    }
  }

  // Row-major GEMV uses no stack alloca, so memcpy builtins remain enabled even
  // under MSan.
  constexpr absl::string_view kRowMajorGemv = R"(
    gemv_comp {
      p0 = f32[64,32]{1,0} parameter(0)
      p1 = f32[32,1]{1,0} parameter(1)
      ROOT dot = f32[64,1]{1,0} dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
    ENTRY main {
      p0 = f32[64,32]{1,0} parameter(0)
      p1 = f32[32,1]{1,0} parameter(1)
      ROOT wrapped = f32[64,1]{1,0} fusion(p0, p1), kind=kLoop, calls=gemv_comp
    }
  )";
  {
    ASSERT_OK_AND_ASSIGN(auto hlo_module,
                         ParseAndReturnVerifiedModule(kRowMajorGemv));
    ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                         RunBufferAssignment(*hlo_module));
    auto fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    auto mlir_context = FusionCompiler::CreateContext();
    TiledEmissionResult result =
        EmitTiledFusionKernel(*mlir_context, *fusion, buffer_assignment.get(),
                              "row_major_gemv", /*num_work_groups=*/1);
    ASSERT_TRUE(result.tiling_succeeded);
    ASSERT_OK_AND_ASSIGN(auto kernel_def, std::move(result.kernel));
    FusionCompiler::Options options{/*vector_width=*/256,
                                    /*verification_level=*/1,
                                    /*fast_min_max=*/false};
    options.enable_msan = true;
    FusionCompiler compiler(mlir_context.get(), std::move(options));
    ASSERT_OK_AND_ASSIGN(auto llvm_source,
                         compiler.Compile(std::move(kernel_def).TakeSource()));
    EXPECT_THAT(llvm_source.ToString(), Not(HasSubstr("no-builtin-memcpy")));
  }
}

}  // namespace
}  // namespace cpu
}  // namespace xla
