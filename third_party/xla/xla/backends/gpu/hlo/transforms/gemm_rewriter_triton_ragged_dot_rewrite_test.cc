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

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/inlined_vector.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/transforms/gemm_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/ragged_dot_backend_selector.h"
#include "xla/backends/gpu/hlo/utils/ragged_dot_utils.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

// Pass-level tests: what GemmRewriter itself produces, before the autotuner
// gets a chance to replace the configuration.  The end-to-end tests in
// gemm_rewriter_triton_ragged_dot_test.cc run the whole pipeline, so they
// cannot observe the defaults that GemmRewriter writes.

class TritonRaggedDotRewriteTest : public HloHardwareIndependentTestBase {
 protected:
  // Parses `hlo` with only the Triton ragged-dot backend enabled, so neither
  // the cuDNN nor the hipBLASLt path can claim the ragged-dot.
  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> ParseWithTritonRaggedDot(
      absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    DebugOptions& debug_options =
        module->mutable_config().mutable_debug_options();
    debug_options.set_xla_gpu_experimental_triton_ragged_dot(true);
    debug_options.set_xla_gpu_experimental_use_ragged_dot_fusion(false);
    debug_options.set_xla_gpu_experimental_use_ragged_dot_grouped_gemm(false);
    return module;
  }

  // GemmRewriter only reads the backend recorded on the ragged-dot, so run the
  // selector first, exactly as the pipeline does.
  absl::StatusOr<bool> RunGemmRewriter(HloModule* module,
                                       se::GpuComputeCapability cc) {
    ABSL_RETURN_IF_ERROR(RaggedDotBackendSelector(cc,
                                             kMinCudnnVersionForRaggedDotFusion,
                                             se::SemanticVersion{12, 8, 0})
                        .Run(module)
                        .status());
    GemmRewriter rewriter(cc, se::SemanticVersion{12, 8, 0});
    return rewriter.Run(module);
  }

  // Checks that `fusion` is a Triton XTile fusion and returns its block-level
  // config, which holds the parallel tile sizes.
  absl::StatusOr<xtile::BlockLevelFusionConfig> GetBlockLevelConfig(
      const HloInstruction& fusion) {
    TF_RET_CHECK(fusion.opcode() == HloOpcode::kFusion);
    TF_RET_CHECK(fusion.fusion_kind() == HloInstruction::FusionKind::kCustom);
    ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                     fusion.backend_config<GpuBackendConfig>());
    TF_RET_CHECK(gpu_config.fusion_backend_config().kind() ==
                 kTritonFusionKind);
    return gpu_config.fusion_backend_config().block_level_fusion_config();
  }

  // Returns the sequential tile sizes carried by the ragged-dot inside
  // `fusion`.
  absl::StatusOr<xtile::Tile> GetSequentialTile(const HloInstruction& fusion) {
    const HloInstruction* ragged_dot = hlo_query::GetFirstInstructionWithOpcode(
        *fusion.fused_instructions_computation(), HloOpcode::kRaggedDot);
    TF_RET_CHECK(ragged_dot != nullptr);
    return ragged_dot->backend_config<xtile::Tile>();
  }
};

TEST_F(TritonRaggedDotRewriteTest, NonContractingDefaultTiles) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithTritonRaggedDot(R"(
      HloModule m

      ENTRY entry {
        lhs = bf16[64,9] parameter(0)
        rhs = bf16[2,9,8] parameter(1)
        gs = s64[2] parameter(2)
        ROOT rd = bf16[64,8] ragged-dot(lhs, rhs, gs),
            lhs_contracting_dims={1}, rhs_contracting_dims={1},
            lhs_ragged_dims={0}, rhs_group_dims={0}
      }
    )"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      RunGemmRewriter(module.get(), se::CudaComputeCapability::Ampere()));
  EXPECT_TRUE(changed);

  const HloInstruction* root = module->entry_computation()->root_instruction();
  // The fusion takes the ragged-dot operands unchanged.
  EXPECT_EQ(root->operand_count(), 3);

  ASSERT_OK_AND_ASSIGN(xtile::BlockLevelFusionConfig block_config,
                       GetBlockLevelConfig(*root));
  ASSERT_EQ(block_config.output_tiles_size(), 1);
  // Parallel output dims are [M, N].
  EXPECT_THAT(block_config.output_tiles(0).sizes(), ElementsAre(32, 32));
  EXPECT_EQ(block_config.num_warps(), 4);
  EXPECT_EQ(block_config.num_ctas(), 1);
  EXPECT_EQ(block_config.num_stages(), 1);

  // Sequential dims are [G, K]: one group per outer loop iteration.
  ASSERT_OK_AND_ASSIGN(xtile::Tile tile, GetSequentialTile(*root));
  EXPECT_THAT(tile.sizes(), ElementsAre(1, 32));
}

TEST_F(TritonRaggedDotRewriteTest, ContractingDefaultTiles) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithTritonRaggedDot(R"(
      HloModule m

      ENTRY entry {
        lhs = bf16[64,9] parameter(0)
        rhs = bf16[64,8] parameter(1)
        gs = s64[2] parameter(2)
        ROOT rd = bf16[2,9,8] ragged-dot(lhs, rhs, gs),
            lhs_contracting_dims={0}, rhs_contracting_dims={0},
            lhs_ragged_dims={0}
      }
    )"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      RunGemmRewriter(module.get(), se::CudaComputeCapability::Ampere()));
  EXPECT_TRUE(changed);

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(xtile::BlockLevelFusionConfig block_config,
                       GetBlockLevelConfig(*root));
  ASSERT_EQ(block_config.output_tiles_size(), 1);
  // Parallel output dims are [G, K, N]; one group per program.
  EXPECT_THAT(block_config.output_tiles(0).sizes(), ElementsAre(1, 32, 32));

  // The ragged (M) dimension is the sequential accumulation loop.
  ASSERT_OK_AND_ASSIGN(xtile::Tile tile, GetSequentialTile(*root));
  EXPECT_THAT(tile.sizes(), ElementsAre(32));
}

TEST_F(TritonRaggedDotRewriteTest, BatchDefaultTiles) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithTritonRaggedDot(R"(
      HloModule m

      ENTRY entry {
        lhs = bf16[2,64,9] parameter(0)
        rhs = bf16[2,9,8] parameter(1)
        gs = s64[2] parameter(2)
        ROOT rd = bf16[2,64,8] ragged-dot(lhs, rhs, gs),
            lhs_batch_dims={0}, rhs_batch_dims={0},
            lhs_contracting_dims={2}, rhs_contracting_dims={1},
            lhs_ragged_dims={0}
      }
    )"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      RunGemmRewriter(module.get(), se::CudaComputeCapability::Ampere()));
  EXPECT_TRUE(changed);

  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(xtile::BlockLevelFusionConfig block_config,
                       GetBlockLevelConfig(*root));
  ASSERT_EQ(block_config.output_tiles_size(), 1);
  // Parallel output dims are [B, M, N]; one batch element per program.
  EXPECT_THAT(block_config.output_tiles(0).sizes(), ElementsAre(1, 32, 32));

  // Only the contraction is sequential.
  ASSERT_OK_AND_ASSIGN(xtile::Tile tile, GetSequentialTile(*root));
  EXPECT_THAT(tile.sizes(), ElementsAre(32));
}

TEST_F(TritonRaggedDotRewriteTest, UnsupportedElementTypeIsNotRewritten) {
  // S8 is not supported by the xtile emitter, so no backend claims the
  // ragged-dot and GemmRewriter leaves it for RaggedDotRewriter to expand.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithTritonRaggedDot(R"(
      HloModule m

      ENTRY entry {
        lhs = s8[64,9] parameter(0)
        rhs = s8[2,9,8] parameter(1)
        gs = s64[2] parameter(2)
        ROOT rd = s8[64,8] ragged-dot(lhs, rhs, gs),
            lhs_contracting_dims={1}, rhs_contracting_dims={1},
            lhs_ragged_dims={0}, rhs_group_dims={0}
      }
    )"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      RunGemmRewriter(module.get(), se::CudaComputeCapability::Ampere()));
  EXPECT_FALSE(changed);
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kRaggedDot);
}

TEST_F(TritonRaggedDotRewriteTest, PreAmpereIsNotRewritten) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithTritonRaggedDot(R"(
      HloModule m

      ENTRY entry {
        lhs = bf16[64,9] parameter(0)
        rhs = bf16[2,9,8] parameter(1)
        gs = s64[2] parameter(2)
        ROOT rd = bf16[64,8] ragged-dot(lhs, rhs, gs),
            lhs_contracting_dims={1}, rhs_contracting_dims={1},
            lhs_ragged_dims={0}, rhs_group_dims={0}
      }
    )"));
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      RunGemmRewriter(module.get(), se::CudaComputeCapability::Volta()));
  EXPECT_FALSE(changed);
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kRaggedDot);
}

TEST_F(TritonRaggedDotRewriteTest, DisabledFlagIsNotRewritten) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithTritonRaggedDot(R"(
      HloModule m

      ENTRY entry {
        lhs = bf16[64,9] parameter(0)
        rhs = bf16[2,9,8] parameter(1)
        gs = s64[2] parameter(2)
        ROOT rd = bf16[64,8] ragged-dot(lhs, rhs, gs),
            lhs_contracting_dims={1}, rhs_contracting_dims={1},
            lhs_ragged_dims={0}, rhs_group_dims={0}
      }
    )"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_triton_ragged_dot(false);
  ASSERT_OK_AND_ASSIGN(
      bool changed,
      RunGemmRewriter(module.get(), se::CudaComputeCapability::Ampere()));
  EXPECT_FALSE(changed);
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kRaggedDot);
}

// Which backend claims a ragged-dot, with all three enabled.  cuDNN outranks
// gpuBLASLt, which outranks Triton; a backend that cannot handle the shape,
// the dtype or the device drops out and the next one takes over.

class RaggedDotBackendSelectionTest : public HloHardwareIndependentTestBase {
 protected:
  // Parses `hlo` with all three ragged-dot backends enabled, so the order of
  // the result reflects priority rather than what happens to be turned on.
  // The gpuBLASLt path also needs xla_gpu_enable_cublaslt, which is on by
  // default.
  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> ParseWithAllBackends(
      absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    DebugOptions& debug_options =
        module->mutable_config().mutable_debug_options();
    debug_options.set_xla_gpu_experimental_triton_ragged_dot(true);
    debug_options.set_xla_gpu_experimental_use_ragged_dot_fusion(true);
    debug_options.set_xla_gpu_experimental_use_ragged_dot_grouped_gemm(true);
    return module;
  }

  absl::InlinedVector<RaggedDotBackend, 3> Backends(
      const HloModule& module, const se::GpuComputeCapability& cc,
      se::dnn::VersionInfo cudnn_version = kMinCudnnVersionForRaggedDotFusion) {
    return SelectRaggedDotBackends(
        *module.entry_computation()->root_instruction(), cc, cudnn_version,
        se::SemanticVersion{12, 8, 0}, module.config().debug_options());
  }

  // A bf16 ragged-non-contracting dot: claimable by cuDNN on CUDA, by
  // hipBLASLt on gfx942 and by Triton everywhere.
  static absl::string_view Bf16NonContractingHlo() {
    return R"(
      HloModule m

      ENTRY entry {
        lhs = bf16[64,9] parameter(0)
        rhs = bf16[2,9,8] parameter(1)
        gs = s64[2] parameter(2)
        ROOT rd = bf16[64,8] ragged-dot(lhs, rhs, gs),
            lhs_contracting_dims={1}, rhs_contracting_dims={1},
            lhs_ragged_dims={0}, rhs_group_dims={0}
      }
    )";
  }
};

TEST_F(RaggedDotBackendSelectionTest, CuDnnOutranksTritonOnCuda) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(Bf16NonContractingHlo()));
  // gpuBLASLt grouped matmul is hipBLASLt-only, so it never appears on CUDA.
  EXPECT_THAT(Backends(*module, se::CudaComputeCapability::Hopper()),
              ElementsAre(RAGGED_DOT_BACKEND_CUDNN, RAGGED_DOT_BACKEND_TRITON));
}

TEST_F(RaggedDotBackendSelectionTest, CuDnnTooOldFallsThroughToTriton) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(Bf16NonContractingHlo()));
  const se::dnn::VersionInfo too_old(
      kMinCudnnVersionForRaggedDotFusion.major_version(),
      kMinCudnnVersionForRaggedDotFusion.minor_version() - 1);
  EXPECT_THAT(Backends(*module, se::CudaComputeCapability::Hopper(), too_old),
              ElementsAre(RAGGED_DOT_BACKEND_TRITON));
}

TEST_F(RaggedDotBackendSelectionTest, GpuBlasLtOutranksTritonOnGfx942) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(Bf16NonContractingHlo()));
  EXPECT_THAT(
      Backends(*module,
               se::GpuComputeCapability(se::RocmComputeCapability("gfx942"))),
      ElementsAre(RAGGED_DOT_BACKEND_GPUBLASLT, RAGGED_DOT_BACKEND_TRITON));
}

TEST_F(RaggedDotBackendSelectionTest, Gfx950Bf16FallsThroughToTriton) {
  // hipBLASLt grouped matmul only handles f16 on gfx950, so bf16 falls
  // through to Triton.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(Bf16NonContractingHlo()));
  EXPECT_THAT(Backends(*module, se::GpuComputeCapability(
                                    se::RocmComputeCapability("gfx950"))),
              ElementsAre(RAGGED_DOT_BACKEND_TRITON));
}

TEST_F(RaggedDotBackendSelectionTest, NoBackendClaimsUnsupportedElementType) {
  // s8 reaches neither cuDNN (f16/bf16 only), hipBLASLt nor the XTile
  // emitter, so RaggedDotRewriter expands the ragged-dot instead.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(R"(
      HloModule m

      ENTRY entry {
        lhs = s8[64,9] parameter(0)
        rhs = s8[2,9,8] parameter(1)
        gs = s64[2] parameter(2)
        ROOT rd = s8[64,8] ragged-dot(lhs, rhs, gs),
            lhs_contracting_dims={1}, rhs_contracting_dims={1},
            lhs_ragged_dims={0}, rhs_group_dims={0}
      }
    )"));
  EXPECT_THAT(Backends(*module, se::GpuComputeCapability(
                                    se::RocmComputeCapability("gfx942"))),
              IsEmpty());
  EXPECT_THAT(Backends(*module, se::CudaComputeCapability::Hopper()),
              IsEmpty());
}

// GemmRewriter leaves a cuDNN-claimed ragged-dot alone —
// RaggedDotFusionRewriter picks it up later in the pipeline — rather than
// falling back to Triton.
TEST_F(RaggedDotBackendSelectionTest, CuDnnClaimBlocksTritonRewrite) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(Bf16NonContractingHlo()));
  ASSERT_OK(SetRaggedDotBackend(module->entry_computation()->root_instruction(),
                                RAGGED_DOT_BACKEND_CUDNN));
  GemmRewriter rewriter(se::CudaComputeCapability::Hopper(),
                        se::SemanticVersion{12, 8, 0});
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kRaggedDot);
}

// When the selector hands the ragged-dot to Triton (because cuDNN has no
// execution plan for it), GemmRewriter builds the Triton fusion.
TEST_F(RaggedDotBackendSelectionTest, TritonClaimIsRewrittenAsFusion) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(Bf16NonContractingHlo()));
  ASSERT_OK(SetRaggedDotBackend(module->entry_computation()->root_instruction(),
                                RAGGED_DOT_BACKEND_TRITON));
  GemmRewriter rewriter(se::CudaComputeCapability::Hopper(),
                        se::SemanticVersion{12, 8, 0});
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_TRUE(IsRaggedDotTritonFusion(
      *module->entry_computation()->root_instruction()));
}

// An unannotated ragged-dot is left for RaggedDotRewriter to expand.
TEST_F(RaggedDotBackendSelectionTest, UnannotatedRaggedDotIsNotRewritten) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseWithAllBackends(Bf16NonContractingHlo()));
  GemmRewriter rewriter(se::CudaComputeCapability::Hopper(),
                        se::SemanticVersion{12, 8, 0});
  ASSERT_OK_AND_ASSIGN(bool changed, rewriter.Run(module.get()));
  EXPECT_FALSE(changed);
  EXPECT_EQ(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kRaggedDot);
}

}  // namespace
}  // namespace gpu
}  // namespace xla
