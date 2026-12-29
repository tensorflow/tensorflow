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
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/cpu/codegen/device_spec.h"
#include "xla/backends/cpu/codegen/fusion_compiler.h"
#include "xla/backends/cpu/codegen/fusion_emitter.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/kernel_definition.h"
#include "xla/codegen/mlir_kernel_source.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/buffer_value.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/service/logical_buffer.h"
#include "xla/xla.pb.h"

namespace xla {
namespace cpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ContainsRegex;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::Values;
using ::testing::WithParamInterface;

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

  absl::StatusOr<MlirKernelSource> EmitFusionKernelSource(
      mlir::MLIRContext& mlir_context, absl::string_view hlo_text,
      absl::FunctionRef<void(DebugOptions&)> configure_debug_options) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> hlo_module,
                     ParseAndReturnVerifiedModule(hlo_text));
    configure_debug_options(
        hlo_module->mutable_config().mutable_debug_options());
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<BufferAssignment> buffer_assignment,
                     RunBufferAssignment(*hlo_module));
    const auto* fusion = Cast<HloFusionInstruction>(
        hlo_module->entry_computation()->root_instruction());
    ABSL_ASSIGN_OR_RETURN(
        KernelDefinition<MlirKernelSource> kernel,
        EmitFusionKernel(mlir_context, *fusion, buffer_assignment.get(),
                         /*use_unique_c_name=*/false,
                         /*enable_tiled_emitter=*/true, DeviceSpec{}));
    return std::move(kernel).TakeSource();
  }

  absl::Status EmitFusionKernelStatus(
      absl::string_view hlo_text,
      absl::FunctionRef<void(DebugOptions&)> configure_debug_options) {
    auto mlir_context = FusionCompiler::CreateContext();
    return EmitFusionKernelSource(*mlir_context, hlo_text,
                                  configure_debug_options)
        .status();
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
      std::unique_ptr<TilingSpace> tiling_space,
      TilingSpace::Create(*fusion_adaptor,
                          GetSymbolicExprContext(mlir_context.get())));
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

struct PackedArithmeticCase {
  absl::string_view shape;
  absl::string_view llvm_type;
};

class PackedArithmeticTest : public TiledFusionEmitterTest,
                             public WithParamInterface<PackedArithmeticCase> {};

TEST_P(PackedArithmeticTest, PreservesContiguousLanesThroughLowering) {
  const auto& [shape, llvm_type] = GetParam();
  std::string hlo = absl::Substitute(R"hlo(
    fused_computation {
      p = $0 parameter(0)
      ROOT square = $0 multiply(p, p)
    }

    ENTRY main {
      p = $0 parameter(0)
      ROOT f = $0 fusion(p), kind=kLoop, calls=fused_computation
    }
  )hlo",
                                     shape);
  ASSERT_OK_AND_ASSIGN(auto hlo_module, ParseAndReturnVerifiedModule(hlo));
  hlo_module->mutable_config()
      .mutable_debug_options()
      .set_xla_cpu_prefer_vector_width(256);
  ASSERT_OK_AND_ASSIGN(auto buffer_assignment,
                       RunBufferAssignment(*hlo_module));
  auto fusion = Cast<HloFusionInstruction>(
      hlo_module->entry_computation()->root_instruction());
  auto mlir_context = FusionCompiler::CreateContext();
  TiledEmissionResult result = EmitTiledFusionKernel(
      *mlir_context, *fusion, buffer_assignment.get(), "f",
      /*num_work_groups=*/1);
  ASSERT_OK(result.kernel.status());
  FusionCompiler compiler(
      mlir_context.get(),
      FusionCompiler::Options{/*vector_width=*/256, /*verification_level=*/1,
                              /*fast_min_max=*/false});
  ASSERT_OK_AND_ASSIGN(
      auto kernel, compiler.Compile(std::move(*result.kernel).TakeSource()));
  EXPECT_THAT(kernel.ToString(),
              ContainsRegex(absl::StrCat("fmul ", llvm_type)));
}

INSTANTIATE_TEST_SUITE_P(
    TileShapes, PackedArithmeticTest,
    Values(PackedArithmeticCase{"f32[1025,1]{1,0}", "<8 x float>"},
           PackedArithmeticCase{"f64[1025,1]{1,0}", "<(4|8) x double>"},
           PackedArithmeticCase{"f32[1025,1,1]{2,1,0}", "<8 x float>"},
           PackedArithmeticCase{"f32[1,1025]{1,0}", "<8 x float>"},
           PackedArithmeticCase{"f32[1,1025]{0,1}", "<8 x float>"},
           PackedArithmeticCase{"f32[1,1]{1,0}", "float"}));

TEST_F(TiledFusionEmitterTest, TilingConfigMatchesLegacyMlirAndLlvmIr) {
  struct EmittedIr {
    std::string mlir;
    std::string llvm;
  };
  auto emit_and_compile =
      [this](absl::string_view hlo_text,
             bool enable_new_config) -> absl::StatusOr<EmittedIr> {
    auto mlir_context = FusionCompiler::CreateContext();
    ABSL_ASSIGN_OR_RETURN(
        MlirKernelSource mlir_source,
        EmitFusionKernelSource(
            *mlir_context, hlo_text, [enable_new_config](DebugOptions& opts) {
              opts.clear_xla_experimental_tiling_options();
              if (enable_new_config) {
                opts.add_xla_experimental_tiling_options(
                    DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
              }
            }));
    std::string xtile_mlir = mlir_source.ToString();
    FusionCompiler compiler(
        mlir_context.get(),
        FusionCompiler::Options{/*vector_width=*/256, /*verification_level=*/1,
                                /*fast_min_max=*/false});
    ABSL_ASSIGN_OR_RETURN(auto llvm_kernel,
                     compiler.Compile(std::move(mlir_source)));
    return EmittedIr{std::move(xtile_mlir), llvm_kernel.ToString()};
  };

  constexpr absl::string_view kHloTemplate = R"hlo(
    dot_comp {
      p0 = f32[32,64] parameter(0)
      p1 = f32[64,32] parameter(1)
      ROOT dot = f32[32,32] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}$0
    }

    ENTRY main {
      p0 = f32[32,64] parameter(0)
      p1 = f32[64,32] parameter(1)
      ROOT wrapped_dot = f32[32,32] fusion(p0, p1), kind=kLoop, calls=dot_comp,
        backend_config={
          "fusion_backend_config":{
            "block_level_fusion_config":{
              $1,
              "num_ctas":"1"}}}
    }
  )hlo";

  const std::string legacy_hlo = absl::Substitute(
      kHloTemplate, "",
      R"("output_tiles":[{"sizes":["4","8"]}],"sequential_tile_sizes":["16"])");
  const std::string legacy_dot_backend_config_hlo =
      absl::Substitute(kHloTemplate, R"(, backend_config={"sizes":["16"]})",
                       R"("output_tiles":[{"sizes":["4","8"]}])");
  const std::string tiling_config_hlo = absl::Substitute(
      kHloTemplate, "",
      R"("tiling":{"anchors":[)"
      R"({"instruction":"root","output":["4","8"],"extra":["16"]}]})");

  ASSERT_OK_AND_ASSIGN(
      EmittedIr legacy,
      emit_and_compile(legacy_hlo, /*enable_new_config=*/false));
  ASSERT_OK_AND_ASSIGN(
      EmittedIr legacy_new_config,
      emit_and_compile(legacy_hlo, /*enable_new_config=*/true));
  ASSERT_OK_AND_ASSIGN(EmittedIr legacy_dot,
                       emit_and_compile(legacy_dot_backend_config_hlo,
                                        /*enable_new_config=*/false));
  ASSERT_OK_AND_ASSIGN(EmittedIr legacy_dot_new_config,
                       emit_and_compile(legacy_dot_backend_config_hlo,
                                        /*enable_new_config=*/true));
  ASSERT_OK_AND_ASSIGN(
      EmittedIr tiling,
      emit_and_compile(tiling_config_hlo, /*enable_new_config=*/true));
  EXPECT_THAT(legacy.mlir, HasSubstr("tensor<4x16xf32>"));
  EXPECT_THAT(legacy.mlir, HasSubstr("tensor<16x8xf32>"));
  EXPECT_EQ(legacy_new_config.mlir, legacy.mlir);
  EXPECT_EQ(legacy_new_config.llvm, legacy.llvm);
  EXPECT_EQ(legacy_dot.mlir, legacy.mlir);
  EXPECT_EQ(legacy_dot.llvm, legacy.llvm);
  EXPECT_EQ(legacy_dot_new_config.mlir, legacy.mlir);
  EXPECT_EQ(legacy_dot_new_config.llvm, legacy.llvm);
  EXPECT_EQ(tiling.mlir, legacy.mlir);
  EXPECT_EQ(tiling.llvm, legacy.llvm);

  constexpr absl::string_view kNonRootDotHloTemplate = R"hlo(
    dot_comp {
      p0 = f32[32,64] parameter(0)
      p1 = f32[64,32] parameter(1)
      dot = f32[32,32] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}$0
      ROOT neg = f32[32,32] negate(dot)
    }

    ENTRY main {
      p0 = f32[32,64] parameter(0)
      p1 = f32[64,32] parameter(1)
      ROOT wrapped_dot = f32[32,32] fusion(p0, p1), kind=kLoop, calls=dot_comp,
        backend_config={
          "fusion_backend_config":{
            "block_level_fusion_config":{
              $1,
              "num_ctas":"1"}}}
    }
  )hlo";

  const std::string non_root_legacy_dot_hlo = absl::Substitute(
      kNonRootDotHloTemplate, R"(, backend_config={"sizes":["16"]})",
      R"("output_tiles":[{"sizes":["4","8"]}])");
  const std::string non_root_tiling_config_hlo =
      absl::Substitute(kNonRootDotHloTemplate, "",
                       R"("tiling":{"anchors":[)"
                       R"({"instruction":"root","output":["4","8"]},)"
                       R"({"instruction":"dot","extra":["16"]}]})");

  ASSERT_OK_AND_ASSIGN(EmittedIr non_root_legacy_dot,
                       emit_and_compile(non_root_legacy_dot_hlo,
                                        /*enable_new_config=*/false));
  ASSERT_OK_AND_ASSIGN(EmittedIr non_root_legacy_dot_new_config,
                       emit_and_compile(non_root_legacy_dot_hlo,
                                        /*enable_new_config=*/true));
  ASSERT_OK_AND_ASSIGN(
      EmittedIr non_root_tiling,
      emit_and_compile(non_root_tiling_config_hlo, /*enable_new_config=*/true));
  EXPECT_THAT(non_root_legacy_dot.mlir, HasSubstr("tensor<4x16xf32>"));
  EXPECT_THAT(non_root_legacy_dot.mlir, HasSubstr("tensor<16x8xf32>"));
  EXPECT_EQ(non_root_legacy_dot_new_config.mlir, non_root_legacy_dot.mlir);
  EXPECT_EQ(non_root_legacy_dot_new_config.llvm, non_root_legacy_dot.llvm);
  EXPECT_EQ(non_root_tiling.mlir, non_root_legacy_dot.mlir);
  EXPECT_EQ(non_root_tiling.llvm, non_root_legacy_dot.llvm);
}

TEST_F(TiledFusionEmitterTest,
       EmitFusionKernelRejectsMixedProtoWithoutLoopFallback) {
  constexpr absl::string_view kMixedHlo = R"hlo(
    fusion_comp {
      p0 = f32[64] parameter(0)
      ROOT neg = f32[64] negate(p0)
    }

    ENTRY main {
      p0 = f32[64] parameter(0)
      ROOT fusion = f32[64] fusion(p0), kind=kLoop, calls=fusion_comp,
        backend_config={
          "fusion_backend_config":{
            "block_level_fusion_config":{
              "output_tiles":[{"sizes":["8"]}],
              "tiling":{"anchors":[{"instruction":"root","output":["8"]}]},
              "num_ctas":"1"}}}
    }
  )hlo";
  EXPECT_THAT(EmitFusionKernelStatus(
                  kMixedHlo,
                  [](DebugOptions& debug_options) {
                    debug_options.add_xla_experimental_tiling_options(
                        DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
                  }),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Cannot combine tiling")));
}

TEST_F(
    TiledFusionEmitterTest,
    EmitFusionKernelRejectsTilingConfigWhenNewConfigDisabledWithoutFallback) {
  constexpr absl::string_view kTilingHlo = R"hlo(
    fusion_comp {
      p0 = f32[64] parameter(0)
      ROOT neg = f32[64] negate(p0)
    }

    ENTRY main {
      p0 = f32[64] parameter(0)
      ROOT fusion = f32[64] fusion(p0), kind=kLoop, calls=fusion_comp,
        backend_config={
          "fusion_backend_config":{
            "block_level_fusion_config":{
              "tiling":{"anchors":[{"instruction":"root","output":["8"]}]},
              "num_ctas":"1"}}}
    }
  )hlo";
  EXPECT_THAT(
      EmitFusionKernelStatus(
          kTilingHlo,
          [](DebugOptions& debug_options) {
            debug_options.clear_xla_experimental_tiling_options();
          }),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("xla_experimental_tiling_options=new_config")));
}

constexpr absl::string_view kSameShapeMultiOutputHloTemplate = R"hlo(
  fusion_comp {
    p0 = f32[64] parameter(0)
    p1 = f32[64] parameter(1)
    add = f32[64] add(p0, p1)
    mul = f32[64] multiply(p0, p1)
    ROOT t = (f32[64], f32[64]) tuple(add, mul)
  }

  ENTRY main {
    p0 = f32[64] parameter(0)
    p1 = f32[64] parameter(1)
    ROOT fusion = (f32[64], f32[64]) fusion(p0, p1), kind=kLoop,
      calls=fusion_comp,
      backend_config={
        "fusion_backend_config":{
          "block_level_fusion_config":{
            $0,
            "num_ctas":"1"}}}
  }
)hlo";

TEST_F(TiledFusionEmitterTest,
       EmitFusionKernelReturnsTilingErrorForTilingConfigWithoutFallback) {
  const std::string hlo = absl::Substitute(
      kSameShapeMultiOutputHloTemplate,
      R"("tiling":{"anchors":[{"instruction":"root@0","output":["8"]}]})");
  EXPECT_THAT(
      EmitFusionKernelStatus(
          hlo,
          [](DebugOptions& debug_options) {
            debug_options.add_xla_experimental_tiling_options(
                DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
            debug_options
                .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(
                    false);
          }),
      StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("multiple roots")));
}

struct LegacyMultiOutputFallbackCase {
  absl::string_view name;
  bool enable_same_shape_mof;
  absl::string_view tiling_config;
};

class LegacyMultiOutputFallbackTest
    : public TiledFusionEmitterTest,
      public WithParamInterface<LegacyMultiOutputFallbackCase> {};

TEST_P(LegacyMultiOutputFallbackTest, FallsBackToLoopUnderNewConfig) {
  const LegacyMultiOutputFallbackCase& test_case = GetParam();
  std::unique_ptr<mlir::MLIRContext> mlir_context =
      FusionCompiler::CreateContext();
  ASSERT_OK_AND_ASSIGN(
      MlirKernelSource mlir_source,
      EmitFusionKernelSource(
          *mlir_context,
          absl::Substitute(kSameShapeMultiOutputHloTemplate,
                           test_case.tiling_config),
          [&test_case](DebugOptions& debug_options) {
            debug_options.add_xla_experimental_tiling_options(
                DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
            debug_options
                .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(
                    test_case.enable_same_shape_mof);
          }));
  const std::string mlir = mlir_source.ToString();
  EXPECT_THAT(mlir, HasSubstr("xla.loop"));
  EXPECT_THAT(mlir, Not(HasSubstr("xtile.entry_func")));
}

INSTANTIATE_TEST_SUITE_P(
    FallbackCases, LegacyMultiOutputFallbackTest,
    Values(
        LegacyMultiOutputFallbackCase{
            "SameShapeMofDisabled",
            /*enable_same_shape_mof=*/false,
            R"("output_tiles":[{"sizes":["8"]},{"sizes":["8"]}])",
        },
        LegacyMultiOutputFallbackCase{
            "MismatchedTileSizes",
            /*enable_same_shape_mof=*/true,
            R"("output_tiles":[{"sizes":["8"]},{"sizes":["16"]}])",
        }),
    [](const ::testing::TestParamInfo<LegacyMultiOutputFallbackCase>& info) {
      return std::string(info.param.name);
    });

}  // namespace
}  // namespace cpu
}  // namespace xla
