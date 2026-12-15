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

#include <memory>
#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/transforms/gemm_rewriter_test_lib.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::testing::ElementsAre;

// Returns the fp8 type the device supports, or nullopt when it supports none:
// gfx942 has the NANOO formats, gfx950 and later the OCP ones, and CUDA has
// the OCP ones from Hopper on.
std::optional<absl::string_view> SupportedFp8Type(
    const se::GpuComputeCapability& capability) {
  if (const se::CudaComputeCapability* cuda_cc =
          capability.cuda_compute_capability();
      cuda_cc != nullptr) {
    if (cuda_cc->IsAtLeastHopper()) {
      return "f8e4m3fn";
    }
    return std::nullopt;
  }
  const se::RocmComputeCapability* rocm_cc =
      capability.rocm_compute_capability();
  if (rocm_cc == nullptr) {
    return std::nullopt;
  }
  if (rocm_cc->has_nanoo_fp8_support()) {
    return "f8e4m3fnuz";
  }
  if (rocm_cc->has_ocp_fp8_support()) {
    return "f8e4m3fn";
  }
  return std::nullopt;
}

// Returns the Triton ragged-dot fusion in `module`'s entry computation, or
// nullptr when the ragged-dot took another lowering path.
const HloInstruction* FindRaggedDotTritonFusion(const HloModule& module) {
  for (const HloInstruction* instr :
       module.entry_computation()->instructions()) {
    if (IsRaggedDotTritonFusion(*instr)) {
      return instr;
    }
  }
  return nullptr;
}

// One end-to-end case: the module to compile and the tolerance its numerics
// need.  `name` becomes the gtest case suffix.
struct RaggedDotCase {
  absl::string_view name;
  absl::string_view hlo;
  ErrorSpec error_spec;
};

std::string CaseName(const ::testing::TestParamInfo<RaggedDotCase>& info) {
  return std::string(info.param.name);
}

// Debug options, device-support check and HLO/numerics check shared by every
// fixture below.
class TritonRaggedDotTestBase
    : public HloInterpreterReferenceMixin<GemmRewriteTestBase> {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = GemmRewriteTestBase::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_experimental_triton_ragged_dot(true);
    // Disable higher-priority ragged-dot backends so Triton is selected.
    debug_options.set_xla_gpu_experimental_use_ragged_dot_fusion(false);
    debug_options.set_xla_gpu_experimental_use_ragged_dot_grouped_gemm(false);
    return debug_options;
  }

  // Triton needs Ampere or later on CUDA; every ROCm GPU supports it.
  bool SupportsTriton() const {
    return IsRocm() ||
           (IsCuda() &&
            Capability().cuda_compute_capability()->IsAtLeastAmpere());
  }

  // The configuration ApplyConfig writes onto a Triton ragged-dot fusion: the
  // parallel tiles live on the fusion, the sequential ones (block_k, or
  // block_m in the contracting mode) on the ragged-dot inside it.
  struct TritonFusionConfig {
    xtile::BlockLevelFusionConfig block_level;
    xtile::Tile sequential;
  };

  // Compiles `hlo_text` and returns the configuration of the Triton ragged-dot
  // fusion it lowers to, or an error when the ragged-dot did not reach the
  // Triton XTile path.
  absl::StatusOr<TritonFusionConfig> CompileToTritonFusion(
      absl::string_view hlo_text) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> optimized,
                     GetOptimizedModule(hlo_text));
    const HloInstruction* fusion = FindRaggedDotTritonFusion(*optimized);
    TF_RET_CHECK(fusion != nullptr)
        << "ragged-dot was not lowered to a Triton fusion:\n"
        << optimized->ToString();
    ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                     fusion->backend_config<GpuBackendConfig>());
    const HloInstruction* ragged_dot = hlo_query::GetFirstInstructionWithOpcode(
        *fusion->fused_instructions_computation(), HloOpcode::kRaggedDot);
    TF_RET_CHECK(ragged_dot != nullptr)
        << "kRaggedDot not found inside Triton fusion:\n"
        << fusion->fused_instructions_computation()->ToString();
    ABSL_ASSIGN_OR_RETURN(xtile::Tile sequential,
                     ragged_dot->backend_config<xtile::Tile>());
    return TritonFusionConfig{
        gpu_config.fusion_backend_config().block_level_fusion_config(),
        sequential};
  }
};

// Autotuning off, so the configuration GemmRewriter writes is the one the
// emitter sees.
class TritonRaggedDotTest : public TritonRaggedDotTestBase {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        TritonRaggedDotTestBase::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_autotune_level(0);
    return debug_options;
  }
};

class TritonRaggedDotCaseTest
    : public TritonRaggedDotTest,
      public ::testing::WithParamInterface<RaggedDotCase> {};

TEST_P(TritonRaggedDotCaseTest, LowersToTritonAndMatchesReference) {
  if (!SupportsTriton()) {
    GTEST_SKIP() << "Triton not available on this device (pre-Ampere CUDA).";
  }

  // 1. Check the IR transformation.
  EXPECT_OK(CompileToTritonFusion(GetParam().hlo));

  // 2. Numerical check.
  EXPECT_TRUE(RunAndCompare(GetParam().hlo, GetParam().error_spec));
}

// ============================================================================
// kRaggedNonContracting: LHS [M, K], RHS [G, K, N], gs [G] → [M, N].
// Rows sum(gs[0..g-1]) .. sum(gs[0..g]) of the LHS multiply RHS[g].
//
// Several cases use a 1e-3 tolerance rather than 1e-4: on AMD gfx942 (MI300X)
// a few elements fall just past 1e-4 because of f32 rounding in the MFMA
// accumulation.
// ============================================================================

INSTANTIATE_TEST_SUITE_P(
    RaggedNonContracting, TritonRaggedDotCaseTest,
    ::testing::ValuesIn<RaggedDotCase>({
        // M_avg=32 < N=64 triggers the M/N schedule swap.  The swapped access
        // pattern changes the MFMA summation order on gfx942, costing ~0.1%
        // relative error from tf32 rounding, hence 1e-2.
        {"LargeNonContracting", R"(
          HloModule TritonRaggedDotLarge

          ENTRY main {
            lhs = f32[256,128] parameter(0)
            rhs = f32[8,128,64] parameter(1)
            gs  = s32[8] constant({24, 40, 28, 36, 32, 38, 30, 28})
            ROOT rd = f32[256,64] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-2, 1e-2}},
        {"ConstantGroupSizes", R"(
          HloModule TritonRaggedDotConstGS

          ENTRY main {
            lhs = f32[64,9] parameter(0)
            rhs = f32[2,9,8] parameter(1)
            gs  = s32[2] constant({16, 48})
            ROOT rd = f32[64,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-4, 1e-4}},
        // All groups the same size.
        {"BalancedGroups", R"(
          HloModule TritonRaggedDotBalanced

          ENTRY main {
            lhs = f32[128,32] parameter(0)
            rhs = f32[4,32,16] parameter(1)
            gs  = s32[4] constant({32, 32, 32, 32})
            ROOT rd = f32[128,16] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // Highly skewed group sizes exercise the G-loop.
        {"UnbalancedGroups", R"(
          HloModule TritonRaggedDotUnbalanced

          ENTRY main {
            lhs = f32[64,16] parameter(0)
            rhs = f32[2,16,8] parameter(1)
            gs  = s32[2] constant({4, 60})
            ROOT rd = f32[64,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // Group sizes that are not multiples of BLOCK_M=32 — exercises
        // M-boundary masking.
        {"NonMultipleBlockSize", R"(
          HloModule TritonRaggedDotNonMultiple

          ENTRY main {
            lhs = f32[96,32] parameter(0)
            rhs = f32[3,32,8] parameter(1)
            gs  = s32[3] constant({10, 30, 56})
            ROOT rd = f32[96,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        {"FourGroupsLargerK", R"(
          HloModule TritonRaggedDotFourGroups

          ENTRY main {
            lhs = f32[128,64] parameter(0)
            rhs = f32[4,64,32] parameter(1)
            gs  = s32[4] constant({8, 40, 48, 32})
            ROOT rd = f32[128,32] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // The rhs group dimension is not the leading one.
        {"NonLeadingRhsGroupDim", R"(
          HloModule TritonRaggedDotNonLeadingRhsGroupDim

          ENTRY main {
            lhs = f32[64,16] parameter(0)
            rhs = f32[16,2,8] parameter(1)
            gs  = s32[2] constant({32, 32})
            ROOT rd = f32[64,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}, rhs_group_dims={1}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // A single group covering the whole ragged dimension.
        {"SingleGroup", R"(
          HloModule TritonRaggedDotSingleGroup

          ENTRY main {
            lhs = f32[64,16] parameter(0)
            rhs = f32[1,16,8] parameter(1)
            gs  = s32[1] constant({64})
            ROOT rd = f32[64,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // An empty leading group: the first tile is fully masked out.
        {"EmptyLeadingGroup", R"(
          HloModule TritonRaggedDotEmptyLeadingGroup

          ENTRY main {
            lhs = f32[64,16] parameter(0)
            rhs = f32[3,16,8] parameter(1)
            gs  = s32[3] constant({0, 32, 32})
            ROOT rd = f32[64,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        {"EmptyTrailingGroup", R"(
          HloModule TritonRaggedDotEmptyTrailingGroup

          ENTRY main {
            lhs = f32[64,16] parameter(0)
            rhs = f32[3,16,8] parameter(1)
            gs  = s32[3] constant({32, 32, 0})
            ROOT rd = f32[64,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // sum(gs)=50 < M=64: the trailing 14 rows belong to no group, so the
        // matching output rows have to come out zeroed.
        {"PartialGroupCoverage", R"(
          HloModule TritonRaggedDotPartialCoverage

          ENTRY main {
            lhs = f32[64,16] parameter(0)
            rhs = f32[2,16,8] parameter(1)
            gs  = s32[2] constant({20, 30})
            ROOT rd = f32[64,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // GpuLayoutAssignment forces the default layout on the operands and
        // the output before GemmRewriter runs, so a non-default layout turns
        // into copies around a row-major Triton fusion rather than strided
        // accesses in the emitter.  One smoke test that this still reaches
        // Triton and stays correct.  s64 group_sizes covers the 64-bit path.
        {"NonDefaultOperandAndOutputLayouts", R"(
          HloModule TritonRaggedDotNonDefaultLayouts

          ENTRY main {
            lhs = f16[128,32]{0,1} parameter(0)
            rhs = f16[4,32,16]{1,0,2} parameter(1)
            gs  = s64[4] constant({16, 8, 72, 32})
            ROOT rd = f16[128,16]{0,1} ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-2, 1e-2}},
    }),
    CaseName);

// ============================================================================
// Batched kRaggedNonContracting: LHS [B, M, K], RHS [B, G, K, N], gs [B, G].
// Every dimension has a distinct extent and, where the partition allows it,
// every batch element has its own group_sizes row — so a lowering that reads
// only row 0, or confuses two dimensions, fails here.
// ============================================================================

INSTANTIATE_TEST_SUITE_P(
    RaggedNonContractingBatched, TritonRaggedDotCaseTest,
    ::testing::ValuesIn<RaggedDotCase>({
        // B=2, M=48, K=16, G=3, N=8.  Equal groups force identical gs rows;
        // the rows differ in BatchedUnbalancedGroups below.
        {"BatchedBalancedGroups", R"(
          HloModule TritonRaggedDotBatchedBalanced

          ENTRY main {
            lhs = f32[2,48,16] parameter(0)
            rhs = f32[2,3,16,8] parameter(1)
            gs  = s32[2,3] constant({{16, 16, 16}, {16, 16, 16}})
            ROOT rd = f32[2,48,8] ragged-dot(lhs, rhs, gs),
                lhs_batch_dims={0}, rhs_batch_dims={0},
                lhs_contracting_dims={2}, rhs_contracting_dims={2},
                lhs_ragged_dims={1}, rhs_group_dims={1}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // B=3, M=40, K=24, G=4, N=8, a different partition of M per batch
        // element.
        {"BatchedUnbalancedGroups", R"(
          HloModule TritonRaggedDotBatchedUnbalanced

          ENTRY main {
            lhs = f32[3,40,24] parameter(0)
            rhs = f32[3,4,24,8] parameter(1)
            gs  = s32[3,4] constant({{4, 10, 20, 6}, {16, 8, 6, 10}, {2, 30, 5, 3}})
            ROOT rd = f32[3,40,8] ragged-dot(lhs, rhs, gs),
                lhs_batch_dims={0}, rhs_batch_dims={0},
                lhs_contracting_dims={2}, rhs_contracting_dims={2},
                lhs_ragged_dims={1}, rhs_group_dims={1}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // Two batch dimensions: B=[2,3], M=24, K=16, G=4, N=8, with a
        // different partition of M per (b0, b1) pair.
        {"TwoBatchDims", R"(
          HloModule TritonRaggedDotTwoBatchDims

          ENTRY main {
            lhs = f32[2,3,24,16] parameter(0)
            rhs = f32[2,3,4,16,8] parameter(1)
            gs  = s32[2,3,4] constant({{{6,6,6,6},{1,2,3,18},{10,5,8,1}},
                                       {{2,20,1,1},{7,7,7,3},{0,12,4,8}}})
            ROOT rd = f32[2,3,24,8] ragged-dot(lhs, rhs, gs),
                lhs_batch_dims={0,1}, rhs_batch_dims={0,1},
                lhs_contracting_dims={3}, rhs_contracting_dims={3},
                lhs_ragged_dims={2}, rhs_group_dims={2}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
    }),
    CaseName);

// ============================================================================
// f16 and bf16 operands.  Both are narrower than f32, hence 1e-2.
// ============================================================================

INSTANTIATE_TEST_SUITE_P(Dtypes, TritonRaggedDotCaseTest,
                         ::testing::ValuesIn<RaggedDotCase>({
                             {"Fp16BalancedGroups", R"(
          HloModule TritonRaggedDotFp16Balanced

          ENTRY main {
            lhs = f16[128,32] parameter(0)
            rhs = f16[4,32,16] parameter(1)
            gs  = s32[4] constant({32, 32, 32, 32})
            ROOT rd = f16[128,16] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
                              ErrorSpec{1e-2, 1e-2}},
                             {"Fp16UnbalancedGroups", R"(
          HloModule TritonRaggedDotFp16Unbalanced

          ENTRY main {
            lhs = f16[64,16] parameter(0)
            rhs = f16[2,16,8] parameter(1)
            gs  = s32[2] constant({4, 60})
            ROOT rd = f16[64,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
                              ErrorSpec{1e-2, 1e-2}},
                             {"Bf16BalancedGroups", R"(
          HloModule TritonRaggedDotBf16Balanced

          ENTRY main {
            lhs = bf16[128,32] parameter(0)
            rhs = bf16[4,32,16] parameter(1)
            gs  = s32[4] constant({32, 32, 32, 32})
            ROOT rd = bf16[128,16] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
                              ErrorSpec{1e-2, 1e-2}},
                             {"Bf16UnbalancedGroups", R"(
          HloModule TritonRaggedDotBf16Unbalanced

          ENTRY main {
            lhs = bf16[96,32] parameter(0)
            rhs = bf16[3,32,8] parameter(1)
            gs  = s32[3] constant({10, 30, 56})
            ROOT rd = bf16[96,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
                              ErrorSpec{1e-2, 1e-2}},
                         }),
                         CaseName);

// ============================================================================
// kRaggedContracting: LHS [M_total, K], RHS [M_total, N], gs [G] → [G, K, N].
// For each group g: out[g] = LHS[rows of g]^T @ RHS[rows of g], where the
// rows of g start at sum(gs[0..g-1]).
// ============================================================================

INSTANTIATE_TEST_SUITE_P(
    RaggedContracting, TritonRaggedDotCaseTest,
    ::testing::ValuesIn<RaggedDotCase>({
        {"ContractingBalancedGroups", R"(
          HloModule TritonRaggedDotContractingBalanced

          ENTRY main {
            lhs = f32[128,32] parameter(0)
            rhs = f32[128,16] parameter(1)
            gs  = s32[4] constant({32, 32, 32, 32})
            ROOT rd = f32[4,32,16] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={0}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        {"ContractingUnbalancedGroups", R"(
          HloModule TritonRaggedDotContractingUnbalanced

          ENTRY main {
            lhs = f32[96,32] parameter(0)
            rhs = f32[96,8] parameter(1)
            gs  = s32[3] constant({10, 30, 56})
            ROOT rd = f32[3,32,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={0}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // Groups that are not multiples of BLOCK_M — M-boundary masking in
        // the accumulation loop.
        {"ContractingNonMultipleBlock", R"(
          HloModule TritonRaggedDotContractingNonMultiple

          ENTRY main {
            lhs = f32[96,32] parameter(0)
            rhs = f32[96,16] parameter(1)
            gs  = s32[3] constant({10, 30, 56})
            ROOT rd = f32[3,32,16] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={0}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // The ragged dimension is the minor logical LHS dimension: the LHS is
        // [K, M_total] with lhs_contracting_dims={1}.
        {"ContractingLhsTransposed", R"(
          HloModule TritonRaggedDotContractingTransposed

          ENTRY main {
            lhs = f32[64,96] parameter(0)
            rhs = f32[96,32] parameter(1)
            gs  = s32[3] constant({32, 32, 32})
            ROOT rd = f32[3,64,32] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={0},
                lhs_ragged_dims={1}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        {"ContractingFp16", R"(
          HloModule TritonRaggedDotContractingFp16

          ENTRY main {
            lhs = f16[64,32] parameter(0)
            rhs = f16[64,16] parameter(1)
            gs  = s32[4] constant({16, 16, 16, 16})
            ROOT rd = f16[4,32,16] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={0}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-2, 1e-2}},
        {"ContractingBf16Balanced", R"(
          HloModule TritonRaggedDotContractingBf16Balanced

          ENTRY main {
            lhs = bf16[128,32] parameter(0)
            rhs = bf16[128,16] parameter(1)
            gs  = s32[4] constant({32, 32, 32, 32})
            ROOT rd = bf16[4,32,16] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={0}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-2, 1e-2}},
        {"ContractingBf16Unbalanced", R"(
          HloModule TritonRaggedDotContractingBf16Unbalanced

          ENTRY main {
            lhs = bf16[96,32] parameter(0)
            rhs = bf16[96,8] parameter(1)
            gs  = s32[3] constant({10, 30, 56})
            ROOT rd = bf16[3,32,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={0}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-2, 1e-2}},
        // s64 group_sizes — the 64-bit index path.
        {"ContractingS64GroupSizes", R"(
          HloModule TritonRaggedDotContractingS64

          ENTRY main {
            lhs = f32[128,32] parameter(0)
            rhs = f32[128,16] parameter(1)
            gs  = s64[4] constant({32, 32, 32, 32})
            ROOT rd = f32[4,32,16] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={0}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // An empty group: the prefix sum must still land on the right M
        // offset for the groups that follow.
        {"ContractingEmptyGroup", R"(
          HloModule TritonRaggedDotContractingEmptyGroup

          ENTRY main {
            lhs = f32[64,9] parameter(0)
            rhs = f32[64,8] parameter(1)
            gs  = s32[3] constant({0, 32, 32})
            ROOT rd = f32[3,9,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={0}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // sum(gs)=35 < M_total=64: the trailing 29 rows belong to no group
        // and must not contribute to any output group.
        {"ContractingPartialGroupCoverage", R"(
          HloModule TritonRaggedDotContractingPartialCoverage

          ENTRY main {
            lhs = f32[64,9] parameter(0)
            rhs = f32[64,8] parameter(1)
            gs  = s32[3] constant({10, 20, 5})
            ROOT rd = f32[3,9,8] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={0}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
    }),
    CaseName);

// ============================================================================
// kRaggedBatch: LHS [B_total, M, K], RHS [B_total, K, N], gs [G].
// B_total = sum(gs) and gs[g] batch elements belong to group g.
//
// EmitRaggedDotBatch never loads group_sizes, so the partition itself makes
// no difference to the emitted code; only shapes and dtypes do.
// ============================================================================

INSTANTIATE_TEST_SUITE_P(
    RaggedBatch, TritonRaggedDotCaseTest,
    ::testing::ValuesIn<RaggedDotCase>({
        // B_total=8, M=16, K=32, N=8, G=2.
        {"BatchBalancedGroups", R"(
          HloModule TritonRaggedDotBatch

          ENTRY main {
            lhs = f32[8,16,32] parameter(0)
            rhs = f32[8,32,8] parameter(1)
            gs  = s32[2] constant({4, 4})
            ROOT rd = f32[8,16,8] ragged-dot(lhs, rhs, gs),
                lhs_batch_dims={0}, rhs_batch_dims={0},
                lhs_contracting_dims={2}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        {"BatchFp16", R"(
          HloModule TritonRaggedDotBatchFp16

          ENTRY main {
            lhs = f16[16,64,9] parameter(0)
            rhs = f16[16,9,8] parameter(1)
            gs  = s64[4] constant({4, 2, 6, 4})
            ROOT rd = f16[16,64,8] ragged-dot(lhs, rhs, gs),
                lhs_batch_dims={0}, rhs_batch_dims={0},
                lhs_contracting_dims={2}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-2, 1e-2}},
        {"BatchBf16", R"(
          HloModule TritonRaggedDotBatchBf16

          ENTRY main {
            lhs = bf16[8,16,32] parameter(0)
            rhs = bf16[8,32,8] parameter(1)
            gs  = s32[2] constant({4, 4})
            ROOT rd = bf16[8,16,8] ragged-dot(lhs, rhs, gs),
                lhs_batch_dims={0}, rhs_batch_dims={0},
                lhs_contracting_dims={2}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-2, 1e-2}},
        // Logical LHS [B, K, M]: the contracting dimension comes before the
        // non-contracting one.
        {"BatchLhsContractingDimFirst", R"(
          HloModule TritonRaggedDotBatchLhsContractingFirst

          ENTRY main {
            lhs = f16[8,32,16] parameter(0)
            rhs = f16[8,32,8] parameter(1)
            gs  = s32[2] constant({4, 4})
            ROOT rd = f16[8,16,8] ragged-dot(lhs, rhs, gs),
                lhs_batch_dims={0}, rhs_batch_dims={0},
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-2, 1e-2}},
        // Logical RHS [B, N, K]: the contracting dimension is the minor one.
        {"BatchRhsContractingDimLast", R"(
          HloModule TritonRaggedDotBatchRhsContractingLast

          ENTRY main {
            lhs = f16[8,16,32] parameter(0)
            rhs = f16[8,8,32] parameter(1)
            gs  = s32[2] constant({4, 4})
            ROOT rd = f16[8,16,8] ragged-dot(lhs, rhs, gs),
                lhs_batch_dims={0}, rhs_batch_dims={0},
                lhs_contracting_dims={2}, rhs_contracting_dims={2},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-2, 1e-2}},
        {"BatchTwoBatchDims", R"(
          HloModule TritonRaggedDotBatchTwoBatchDims

          ENTRY main {
            lhs = f32[2,3,16,9] parameter(0)
            rhs = f32[2,3,9,8] parameter(1)
            gs  = s32[2] constant({1, 1})
            ROOT rd = f32[2,3,16,8] ragged-dot(lhs, rhs, gs),
                lhs_batch_dims={0,1}, rhs_batch_dims={0,1},
                lhs_contracting_dims={3}, rhs_contracting_dims={2},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
    }),
    CaseName);

// ============================================================================
// fp8 operands with an f32 output: the emitter accumulates in f32 and casts
// afterwards.  The element type depends on the device, so `$0` in the module
// is substituted at run time and these cannot share RaggedDotCase.
// ============================================================================

struct RaggedDotFp8Case {
  absl::string_view name;
  absl::string_view hlo_template;
  ErrorSpec error_spec;
};

class TritonRaggedDotFp8Test
    : public TritonRaggedDotTest,
      public ::testing::WithParamInterface<RaggedDotFp8Case> {};

TEST_P(TritonRaggedDotFp8Test, LowersToTritonAndMatchesReference) {
  const std::optional<absl::string_view> fp8_type =
      SupportedFp8Type(Capability());
  if (!fp8_type.has_value()) {
    GTEST_SKIP() << "No fp8 type supported on this device.";
  }
  if (!SupportsTriton()) {
    GTEST_SKIP() << "Triton not available on this device (pre-Ampere CUDA).";
  }

  const std::string hlo_text =
      absl::Substitute(GetParam().hlo_template, *fp8_type);
  EXPECT_OK(CompileToTritonFusion(hlo_text));
  EXPECT_TRUE(RunAndCompare(hlo_text, GetParam().error_spec));
}

INSTANTIATE_TEST_SUITE_P(
    Fp8, TritonRaggedDotFp8Test,
    ::testing::ValuesIn<RaggedDotFp8Case>({
        {"NonContracting", R"(
          HloModule TritonRaggedDotFp8Balanced

          ENTRY main {
            lhs = $0[64,32] parameter(0)
            rhs = $0[4,32,16] parameter(1)
            gs  = s32[4] constant({16, 16, 16, 16})
            ROOT rd = f32[64,16] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-1, 1e-1}},
        {"Contracting", R"(
          HloModule TritonRaggedDotContractingFp8

          ENTRY main {
            lhs = $0[64,32] parameter(0)
            rhs = $0[64,16] parameter(1)
            gs  = s32[4] constant({16, 16, 16, 16})
            ROOT rd = f32[4,32,16] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={0}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-1, 1e-1}},
        {"Batch", R"(
          HloModule TritonRaggedDotBatchFp8

          ENTRY main {
            lhs = $0[8,16,32] parameter(0)
            rhs = $0[8,32,8] parameter(1)
            gs  = s32[2] constant({4, 4})
            ROOT rd = f32[8,16,8] ragged-dot(lhs, rhs, gs),
                lhs_batch_dims={0}, rhs_batch_dims={0},
                lhs_contracting_dims={2}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-1, 1e-1}},
    }),
    [](const ::testing::TestParamInfo<RaggedDotFp8Case>& info) {
      return std::string(info.param.name);
    });

// ============================================================================
// Autotuning integration tests
//
// These tests profile real candidates on the device to verify that:
//   1. TritonBackend::IsSupported() returns true for kRaggedDot fusions.
//   2. TritonBackend::GetSupportedConfigs() generates at least one candidate.
//   3. TritonBackend::ApplyConfig() correctly updates both the fusion-level
//      BlockLevelFusionConfig and the inner ragged-dot Tile proto.
//   4. The compiled fusion produces numerically correct results.
//
// GenerateDefaultRaggedDotConfigs prunes candidates against the shape, and
// with a single survivor the autotuner takes it without profiling.  Every
// case below therefore uses a shape large enough to leave more than one
// candidate standing; small shapes are covered by the level-0 tests above.
// ============================================================================

class TritonRaggedDotAutotunedTest : public TritonRaggedDotTestBase {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        TritonRaggedDotTestBase::GetDebugOptionsForTest();
    // Level 4: compile and profile the candidates, then check the winner's
    // output against the reference.
    debug_options.set_xla_gpu_autotune_level(4);
    // Fail the test on a miscompiling candidate instead of silently demoting
    // it and picking the next one.
    debug_options.set_xla_gpu_crash_on_verification_failures(true);
    return debug_options;
  }
};

class TritonRaggedDotAutotunedCaseTest
    : public TritonRaggedDotAutotunedTest,
      public ::testing::WithParamInterface<RaggedDotCase> {};

TEST_P(TritonRaggedDotAutotunedCaseTest, AppliesConfigAndMatchesReference) {
  if (!SupportsTriton()) {
    GTEST_SKIP() << "Triton not available on this device (pre-Ampere CUDA).";
  }

  // GemmRewriter leaves group_size at the proto default 0 and ApplyConfig
  // always sets it to at least 1, so it is a reliable "the autotuner ran"
  // signal.
  ASSERT_OK_AND_ASSIGN(TritonFusionConfig config,
                       CompileToTritonFusion(GetParam().hlo));
  EXPECT_GE(config.block_level.group_size(), 1);
  EXPECT_TRUE(RunAndCompare(GetParam().hlo, GetParam().error_spec));
}

INSTANTIATE_TEST_SUITE_P(
    Autotuned, TritonRaggedDotAutotunedCaseTest,
    ::testing::ValuesIn<RaggedDotCase>({
        // group_sizes index types.  The emitter accepts s8, s16, s32 and s64,
        // and the profiler fills the group_sizes buffer with balanced values
        // before timing each candidate; that fill has to use the element width
        // of the actual buffer, or it writes past the end of a narrow one.
        // s32 is covered by the two Large cases below, so these cover the
        // remaining three.  M=1016 keeps every group within the s8 range.
        {"S8GroupSizes", R"(
          HloModule TritonRaggedDotAutotunedS8GroupSizes

          ENTRY main {
            lhs = f32[1016,256] parameter(0)
            rhs = f32[8,256,128] parameter(1)
            gs  = s8[8] constant({127, 127, 127, 127, 127, 127, 127, 127})
            ROOT rd = f32[1016,128] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        {"S16GroupSizes", R"(
          HloModule TritonRaggedDotAutotunedS16GroupSizes

          ENTRY main {
            lhs = f32[1024,256] parameter(0)
            rhs = f32[8,256,128] parameter(1)
            gs  = s16[8] constant({128, 128, 128, 128, 128, 128, 128, 128})
            ROOT rd = f32[1024,128] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        {"S64GroupSizes", R"(
          HloModule TritonRaggedDotAutotunedS64GroupSizes

          ENTRY main {
            lhs = f32[1024,256] parameter(0)
            rhs = f32[8,256,128] parameter(1)
            gs  = s64[8] constant({128, 128, 128, 128, 128, 128, 128, 128})
            ROOT rd = f32[1024,128] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // The same, in the contracting mode: M_total=1016 and G=8 give
        // q_min=127, which leaves both block_m=32 and block_m=64 standing.
        {"ContractingS8GroupSizes", R"(
          HloModule TritonRaggedDotAutotunedContractingS8GroupSizes

          ENTRY main {
            lhs = f32[1016,128] parameter(0)
            rhs = f32[1016,256] parameter(1)
            gs  = s8[8] constant({127, 127, 127, 127, 127, 127, 127, 127})
            ROOT rd = f32[8,128,256] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={0}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // M=1024, K=256, N=128, G=8.  Of the 32 default configs the seven
        // with block_n=256 exceed N and are pruned; the autotuner compiles
        // and profiles the remaining 25 and picks by real GPU timing.
        {"LargeNonContracting", R"(
          HloModule TritonRaggedDotAutotunedLargeNonContracting

          ENTRY main {
            lhs = f32[1024,256] parameter(0)
            rhs = f32[8,256,128] parameter(1)
            gs  = s32[8] constant({128, 128, 128, 128, 128, 128, 128, 128})
            ROOT rd = f32[1024,128] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // Weight-gradient shapes (dW = X^T @ dY).  M=8192 over G=8 groups
        // gives min_group_size=1024, so neither the block_m*num_stages nor
        // the group_size filter prunes anything and all 32 default configs
        // are profiled.
        {"LargeContracting", R"(
          HloModule TritonRaggedDotAutotunedLargeContracting

          ENTRY main {
            lhs = f32[8192,128] parameter(0)
            rhs = f32[8192,256] parameter(1)
            gs  = s32[8] constant({1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024})
            ROOT rd = f32[8,128,256] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={0}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
    }),
    CaseName);

// ============================================================================
// The same, with the exhaustive tiling search instead of the representative
// config list.
// ============================================================================

class TritonRaggedDotExhaustiveTest : public TritonRaggedDotAutotunedCaseTest {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions opts = TritonRaggedDotAutotunedTest::GetDebugOptionsForTest();
    opts.set_xla_gpu_exhaustive_tiling_search(true);
    return opts;
  }
};

TEST_P(TritonRaggedDotExhaustiveTest, AppliesConfigAndMatchesReference) {
  if (!SupportsTriton()) {
    GTEST_SKIP() << "Triton not available on this device (pre-Ampere CUDA).";
  }

  // GemmRewriter leaves group_size at the proto default 0 and ApplyConfig
  // always sets it to at least 1, so it is a reliable "the autotuner ran"
  // signal.
  ASSERT_OK_AND_ASSIGN(TritonFusionConfig config,
                       CompileToTritonFusion(GetParam().hlo));
  EXPECT_GE(config.block_level.group_size(), 1);
  EXPECT_TRUE(RunAndCompare(GetParam().hlo, GetParam().error_spec));
}

INSTANTIATE_TEST_SUITE_P(Exhaustive, TritonRaggedDotExhaustiveTest,
                         ::testing::ValuesIn<RaggedDotCase>({
                             {"NonContractingSmall", R"(
          HloModule TritonRaggedDotExhaustiveNC

          ENTRY main {
            lhs = f32[128,32] parameter(0)
            rhs = f32[4,32,32] parameter(1)
            gs  = s32[4] constant({32, 32, 32, 32})
            ROOT rd = f32[128,32] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
                              ErrorSpec{1e-3, 1e-3}},
                             {"ContractingSmall", R"(
          HloModule TritonRaggedDotExhaustiveC

          ENTRY main {
            lhs = f32[256,32] parameter(0)
            rhs = f32[256,64] parameter(1)
            gs  = s32[4] constant({64, 64, 64, 64})
            ROOT rd = f32[4,32,64] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={0}, rhs_contracting_dims={0},
                lhs_ragged_dims={0}
          }
        )",
                              ErrorSpec{1e-3, 1e-3}},
                         }),
                         CaseName);

// ============================================================================
// Config-injection tests: verify that ApplyConfig correctly maps a chosen
// TritonGemmKey config to the fusion's BlockLevelFusionConfig and to the
// sequential Tile on the ragged-dot inside it.
//
// Strategy: inject a KNOWN, NON-DEFAULT config via
// xla_gpu_override_triton_config, so GetOverriddenConfigs() returns it
// instead of GetSupportedConfigsForRaggedDot, then read the config back off
// the compiled fusion.
//
// Every injected value differs from the GetSupportedConfigsForRaggedDot
// default (block_m=32, block_n=32, block_k=32, group_size=1), so each
// assertion below fails if the autotuner never ran or applied the wrong
// config.
// ============================================================================

class TritonRaggedDotConfigInjectionTest : public TritonRaggedDotTestBase {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        TritonRaggedDotTestBase::GetDebugOptionsForTest();
    debug_options.set_xla_gpu_override_triton_config(
        "block_m: 64 block_n: 16 block_k: 16 "
        "num_stages: 1 num_warps: 4 num_ctas: 1 group_size: 2");
    // autotune_level=0 → select_first_config=true: the override config is
    // applied deterministically without GPU profiling. Without this, autotune
    // profiling timing may vary with GPU load, causing flakiness.
    debug_options.set_xla_gpu_autotune_level(0);
    return debug_options;
  }
};

// kRaggedNonContracting: verifies end-to-end config injection.
//
// M=192 / block_m=64 → 3 M-tiles and N=48 / block_n=16 → 3 N-tiles, so
// group_size=2 really regroups tiles rather than being a no-op; it only
// reorders them for L2 locality, so the numerical result is unchanged.
TEST_F(TritonRaggedDotConfigInjectionTest, NonContractingConfigApplication) {
  if (!SupportsTriton()) {
    GTEST_SKIP() << "Triton not available.";
  }
  const absl::string_view hlo_text = R"(
          HloModule TritonRaggedDotNonContractingConfigInjection

          ENTRY main {
            lhs = f32[192,32] parameter(0)
            rhs = f32[4,32,48] parameter(1)
            gs  = s32[4] constant({48, 48, 48, 48})
            ROOT rd = f32[192,48] ragged-dot(lhs, rhs, gs),
                lhs_contracting_dims={1}, rhs_contracting_dims={1},
                lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )";
  ASSERT_OK_AND_ASSIGN(TritonFusionConfig config,
                       CompileToTritonFusion(hlo_text));
  // [64, 16] proves block_m=64, block_n=16 were applied by ApplyConfig, not
  // the default block_m=32, block_n=32.
  ASSERT_EQ(config.block_level.output_tiles_size(), 1);
  EXPECT_THAT(config.block_level.output_tiles(0).sizes(), ElementsAre(64, 16));
  // The sequential dims are [G, K]: one group per outer iteration, and
  // block_k=16 rather than the default 32.
  EXPECT_THAT(config.sequential.sizes(), ElementsAre(1, 16));
  // group_size proves the L2 tile-reordering field was written (not default 0).
  EXPECT_EQ(config.block_level.group_size(), 2);
  EXPECT_TRUE(RunAndCompare(hlo_text, ErrorSpec{1e-3, 1e-3}));
}

// ============================================================================
// Ragged-dot shapes the XTile emitter does not handle.  They are rejected by
// IsTritonSupportedRaggedDot and expanded into dense dots by RaggedDotRewriter
// instead; the requirement is that the compiler neither crashes nor returns a
// wrong answer.
//
// These assert correctness rather than the absence of a Triton fusion, so they
// stay valid once the emitter grows support for a shape.
//
// group_sizes are constants with valid partitions, so RunAndCompare is
// meaningful.
// ============================================================================

class TritonRaggedDotUnsupportedShapeTest
    : public TritonRaggedDotTest,
      public ::testing::WithParamInterface<RaggedDotCase> {};

TEST_P(TritonRaggedDotUnsupportedShapeTest, CompilesAndIsCorrect) {
  EXPECT_TRUE(RunAndCompare(GetParam().hlo, GetParam().error_spec));
}

INSTANTIATE_TEST_SUITE_P(
    UnsupportedShapes, TritonRaggedDotUnsupportedShapeTest,
    ::testing::ValuesIn<RaggedDotCase>({
        // kRaggedContracting with a batch dimension: the emitter's prefix sum
        // over the groups cannot index a batch prefix.
        {"BatchedContracting", R"(
          HloModule batched_ragged_contracting

          ENTRY main {
            lhs = f32[2,11,5] parameter(0)
            rhs = f32[2,5,7] parameter(1)
            gs = s32[3] constant({2, 2, 1})
            ROOT rd = f32[3,2,11,7] ragged-dot(lhs, rhs, gs),
              lhs_contracting_dims={2}, rhs_contracting_dims={1},
              lhs_batch_dims={0}, rhs_batch_dims={0},
              lhs_ragged_dims={2}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // The batch dimension is not the leading one.
        {"NonLeadingBatchDim", R"(
          HloModule non_leading_batch_dim

          ENTRY main {
            lhs = f32[64,2,16] parameter(0)
            rhs = f32[3,2,16,8] parameter(1)
            gs = s32[2,3] constant({{20, 20, 24}, {32, 16, 16}})
            ROOT rd = f32[2,64,8] ragged-dot(lhs, rhs, gs),
              lhs_contracting_dims={2}, rhs_contracting_dims={2},
              lhs_batch_dims={1}, rhs_batch_dims={1},
              lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // Batched kRaggedNonContracting whose group_sizes lack the per-batch
        // row the emitter indexes.
        {"BatchedWith1DGroupSizes", R"(
          HloModule batched_1d_group_sizes

          ENTRY main {
            lhs = f32[3,64,16] parameter(0)
            rhs = f32[3,2,16,8] parameter(1)
            gs = s32[2] constant({32, 32})
            ROOT rd = f32[3,64,8] ragged-dot(lhs, rhs, gs),
              lhs_contracting_dims={2}, rhs_contracting_dims={2},
              lhs_batch_dims={0}, rhs_batch_dims={0},
              lhs_ragged_dims={1}, rhs_group_dims={1}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // More than one non-contracting dimension on the rhs: the emitter
        // builds a single [M, N] output tile.
        {"MultipleRhsNonContractingDims", R"(
          HloModule multi_rhs_non_contracting_dims

          ENTRY main {
            lhs = f32[64,16] parameter(0)
            rhs = f32[2,16,4,8] parameter(1)
            gs = s32[2] constant({32, 32})
            ROOT rd = f32[64,4,8] ragged-dot(lhs, rhs, gs),
              lhs_contracting_dims={1}, rhs_contracting_dims={1},
              lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
        // The same, on the lhs.
        {"MultipleLhsNonContractingDims", R"(
          HloModule multi_lhs_non_contracting_dims

          ENTRY main {
            lhs = f32[64,4,16] parameter(0)
            rhs = f32[2,16,8] parameter(1)
            gs = s32[2] constant({32, 32})
            ROOT rd = f32[64,4,8] ragged-dot(lhs, rhs, gs),
              lhs_contracting_dims={2}, rhs_contracting_dims={1},
              lhs_ragged_dims={0}, rhs_group_dims={0}
          }
        )",
         ErrorSpec{1e-3, 1e-3}},
    }),
    CaseName);

}  // namespace
}  // namespace gpu
}  // namespace xla
