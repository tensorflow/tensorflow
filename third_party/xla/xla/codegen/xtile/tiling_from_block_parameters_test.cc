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

#include "xla/codegen/xtile/tiling_from_block_parameters.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_config.pb.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/util/proto/parse_text_proto.h"
#include "xla/tsl/util/proto/proto_matchers.h"
#include "xla/xla.pb.h"

namespace xla::xtile {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Optional;
using ::tsl::proto_testing::EqualsProto;
using ::tsl::proto_testing::ParseTextProtoOrDie;

class GetTileTilingSpaceConcreteSizesTest
    : public HloHardwareIndependentTestBase {
 public:
  GetTileTilingSpaceConcreteSizesTest() {
    RegisterSymbolicExprStorage(&mlir_context_);
  }

  absl::StatusOr<llvm::SmallVector<int64_t>> ComputeConcreteTileSizesOfFusion(
      const HloInstruction* fusion) {
    TF_RET_CHECK(fusion->opcode() == HloOpcode::kFusion) << fusion->ToString();
    ABSL_ASSIGN_OR_RETURN(auto backend_config,
                     fusion->backend_config<::xla::gpu::GpuBackendConfig>());
    BlockLevelParameters block_level_parameters =
        BlockLevelParameters::FromBlockLevelFusionConfig(
            backend_config.fusion_backend_config().block_level_fusion_config());
    auto fusion_adaptor = HloFusionAdaptor::ForInstruction(fusion);
    ABSL_ASSIGN_OR_RETURN(
        auto tiling_space,
        ::xla::TilingSpace::Create(*fusion_adaptor,
                                   GetSymbolicExprContext(&mlir_context_)));
    return GetTilingSpaceConcreteSizes(
        *tiling_space, block_level_parameters,
        GetDebugOptionsForTest()
            .xla_gpu_experimental_enable_same_shape_multi_output_fusion());
  }

  absl::StatusOr<llvm::SmallVector<int64_t>> ComputeConcreteTileSizesFromConfig(
      const HloInstruction* fusion, const TilingConfig& tiling_config) {
    TF_RET_CHECK(fusion->opcode() == HloOpcode::kFusion) << fusion->ToString();
    std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
        HloFusionAdaptor::ForInstruction(fusion);
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<::xla::TilingSpace> tiling_space,
        ::xla::TilingSpace::Create(*fusion_adaptor,
                                   GetSymbolicExprContext(&mlir_context_)));
    return GetTilingSpaceConcreteSizes(
        *tiling_space, tiling_config,
        *fusion->fused_instructions_computation());
  }

  absl::StatusOr<TiledHloComputation> TileFusion(const HloInstruction* fusion) {
    TF_RET_CHECK(fusion->opcode() == HloOpcode::kFusion) << fusion->ToString();
    ABSL_ASSIGN_OR_RETURN(auto backend_config,
                     fusion->backend_config<::xla::gpu::GpuBackendConfig>());
    BlockLevelParameters block_level_parameters =
        BlockLevelParameters::FromBlockLevelFusionConfig(
            backend_config.fusion_backend_config().block_level_fusion_config());
    std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
        HloFusionAdaptor::ForInstruction(fusion);
    return TileFusionFromBlockParameters(
        *fusion_adaptor, block_level_parameters,
        GetDebugOptionsForTest()
            .xla_gpu_experimental_enable_same_shape_multi_output_fusion(),
        &mlir_context_);
  }

  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> ParseAsFusionModule(
      absl::string_view hlo) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo));
    HloComputation* entry = module->entry_computation();
    std::vector<HloInstruction*> to_fuse;
    std::vector<HloInstruction*> post_order = entry->MakeInstructionPostOrder();
    for (auto it = post_order.rbegin(); it != post_order.rend(); ++it) {
      if ((*it)->opcode() != HloOpcode::kParameter) {
        to_fuse.push_back(*it);
      }
    }
    entry->CreateFusionInstruction(to_fuse,
                                   HloInstruction::FusionKind::kCustom);
    return module;
  }

  absl::StatusOr<TilingConfig> ConvertComputation(
      const HloComputation& computation,
      const BlockLevelParameters& block_level_parameters) {
    std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
        HloFusionAdaptor::ForComputation(&computation);
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<::xla::TilingSpace> tiling_space,
        ::xla::TilingSpace::Create(*fusion_adaptor,
                                   GetSymbolicExprContext(&mlir_context_)));
    return ToTilingConfig(
        *tiling_space, computation, block_level_parameters,
        GetDebugOptionsForTest()
            .xla_gpu_experimental_enable_same_shape_multi_output_fusion());
  }

  static HloComputation& FusionBody(VerifiedHloModule& module) {
    return *module.entry_computation()
                ->root_instruction()
                ->fused_instructions_computation();
  }

  absl::StatusOr<TilingConfig> ConvertHlo(
      absl::string_view hlo,
      const BlockLevelParameters& block_level_parameters) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAsFusionModule(hlo));
    return ConvertComputation(FusionBody(*module), block_level_parameters);
  }

  mlir::MLIRContext mlir_context_;
};

TEST_F(GetTileTilingSpaceConcreteSizesTest, DotWithBackendConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[128,256] parameter(1)
  ROOT dot = f32[64,256] dot(p0, p1),
   lhs_contracting_dims={1}, rhs_contracting_dims={0},
   backend_config={sizes:[11]}
}

ENTRY entry {
  param_0 = f32[64,128] parameter(0)
  param_1 = f32[128,256] parameter(1)
  ROOT fusion = f32[64,256] fusion(param_0, param_1),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{output_tiles:[{
      sizes:[3, 8]
    }]}}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(llvm::SmallVector<int64_t> tile_sizes,
                       ComputeConcreteTileSizesOfFusion(root));
  EXPECT_THAT(tile_sizes, ElementsAre(3, 8, 11));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest, DotWithoutBackendConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[128,256] parameter(1)
  ROOT dot = f32[64,256] dot(p0, p1),
   lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY entry {
  param_0 = f32[64,128] parameter(0)
  param_1 = f32[128,256] parameter(1)
  ROOT fusion = f32[64,256] fusion(param_0, param_1),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{output_tiles:[{
      sizes:[3, 8]
    }]}}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(llvm::SmallVector<int64_t> tile_sizes,
                       ComputeConcreteTileSizesOfFusion(root));
  EXPECT_THAT(tile_sizes, ElementsAre(3, 8, 128));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest, ReductionWithTwoReductionDims) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

f {
  p0 = f32[64,128,256] parameter(0)
  c0 = f32[] constant(0)
  ROOT reduce = f32[64] reduce(p0, c0), dimensions={1,2}, to_apply=add
}

ENTRY entry {
  param_0 = f32[64,128,256] parameter(0)
  ROOT fusion = f32[64] fusion(param_0),
    kind=kInput, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{output_tiles:[{
      sizes:[16]
    }]}}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(llvm::SmallVector<int64_t> tile_sizes,
                       ComputeConcreteTileSizesOfFusion(root));
  EXPECT_THAT(tile_sizes, ElementsAre(16, 128, 256));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       VariadicReductionWithBackendConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add_pair {
  acc0 = f32[] parameter(0)
  acc1 = s32[] parameter(1)
  x0 = f32[] parameter(2)
  x1 = s32[] parameter(3)
  sum0 = f32[] add(acc0, x0)
  sum1 = s32[] add(acc1, x1)
  ROOT pair = (f32[], s32[]) tuple(sum0, sum1)
}

f {
  p0 = f32[64,128] parameter(0)
  p1 = s32[64,128] parameter(1)
  c0 = f32[] constant(0)
  c1 = s32[] constant(0)
  ROOT reduce = (f32[64], s32[64]) reduce(p0, p1, c0, c1),
    dimensions={1}, to_apply=add_pair, backend_config={sizes:[32]}
}

ENTRY entry {
  param_0 = f32[64,128] parameter(0)
  param_1 = s32[64,128] parameter(1)
  ROOT fusion = (f32[64], s32[64]) fusion(param_0, param_1),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[16]}]
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(llvm::SmallVector<int64_t> tile_sizes,
                       ComputeConcreteTileSizesOfFusion(root));
  EXPECT_THAT(tile_sizes, ElementsAre(16, 32));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       MultipleReductionsWithSequentialTileSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

f {
  p0 = f32[64,128,256,512] parameter(0)
  c0 = f32[] constant(0)
  r0 = f32[64,128] reduce(p0, c0), dimensions={2,3}, to_apply=add
  ROOT r1 = f32[64] reduce(r0, c0), dimensions={1}, to_apply=add
}

ENTRY entry {
  param_0 = f32[64,128,256,512] parameter(0)
  ROOT fusion = f32[64] fusion(param_0),
    kind=kInput, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[16]}],
      sequential_tile_sizes:[32, 64, 128]
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(llvm::SmallVector<int64_t> tile_sizes,
                       ComputeConcreteTileSizesOfFusion(root));
  // TilingSpace visits instructions in reverse post-order (use-before-def),
  // so r1's sequential dimension comes before r0's two sequential dimensions.
  EXPECT_THAT(tile_sizes, ElementsAre(16, 32, 64, 128));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       FailsWhenSequentialTileSizesDoNotMatchTilingSpace) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

f {
  p0 = f32[64,128,256] parameter(0)
  c0 = f32[] constant(0)
  ROOT reduce = f32[64] reduce(p0, c0), dimensions={1,2}, to_apply=add
}

ENTRY entry {
  param_0 = f32[64,128,256] parameter(0)
  ROOT fusion = f32[64] fusion(param_0),
    kind=kInput, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[16]}],
      sequential_tile_sizes:[32]
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(ComputeConcreteTileSizesOfFusion(root),
              StatusIs(absl::StatusCode::kInternal));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       FailsWhenBothSequentialTileSizesAndInstructionBackendConfigAreSet) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

f {
  p0 = f32[64,128] parameter(0)
  c0 = f32[] constant(0)
  ROOT reduce = f32[64] reduce(p0, c0), dimensions={1}, to_apply=add,
    backend_config={sizes:[32]}
}

ENTRY entry {
  param_0 = f32[64,128] parameter(0)
  ROOT fusion = f32[64] fusion(param_0),
    kind=kInput, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[16]}],
      sequential_tile_sizes:[32]
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(ComputeConcreteTileSizesOfFusion(root),
              StatusIs(absl::StatusCode::kInternal));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest, FailsOnMultiOutputFusions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[64,128] parameter(1)
  add = f32[64,128] add(p0, p1)
  slice = f32[64,64] slice(add), slice={[0:64], [0:64]}
  ROOT t = (f32[64,128], f32[64,64]) tuple(add, slice)
}

ENTRY entry {
  param_0 = f32[64,128] parameter(0)
  param_1 = f32[64,128] parameter(1)
  ROOT fusion = (f32[64,128], f32[64,64]) fusion(param_0, param_1),
    kind=kLoop, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{output_tiles:[
      {sizes:[8, 16]},
      {sizes:[8, 16]}
    ]}}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      ComputeConcreteTileSizesOfFusion(root),
      StatusIs(
          absl::StatusCode::kUnimplemented,
          ::testing::HasSubstr(
              "TilingSpace does not support fusions with multiple roots.")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       FailsOnSameShapeMultiOutputFusionsWhenFlagDisabled) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[64,128] parameter(1)
  add = f32[64,128] add(p0, p1)
  mul = f32[64,128] multiply(p0, p1)
  ROOT t = (f32[64,128], f32[64,128]) tuple(add, mul)
}

ENTRY entry {
  param_0 = f32[64,128] parameter(0)
  param_1 = f32[64,128] parameter(1)
  ROOT fusion = (f32[64,128], f32[64,128]) fusion(param_0, param_1),
    kind=kLoop, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{output_tiles:[
      {sizes:[8, 16]}
    ]}}}
}
)hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(false);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      ComputeConcreteTileSizesOfFusion(root),
      StatusIs(
          absl::StatusCode::kUnimplemented,
          ::testing::HasSubstr(
              "TilingSpace does not support fusions with multiple roots.")));
}

class GetTileTilingSpaceConcreteSizesWithSameShapeMultiOutputTest
    : public GetTileTilingSpaceConcreteSizesTest {
 protected:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        GetTileTilingSpaceConcreteSizesTest::GetDebugOptionsForTest();
    debug_options
        .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(true);
    return debug_options;
  }
};

TEST_F(GetTileTilingSpaceConcreteSizesWithSameShapeMultiOutputTest,
       SucceedsOnSameShapeMultiOutputFusions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[64,128] parameter(1)
  add = f32[64,128] add(p0, p1)
  mul = f32[64,128] multiply(p0, p1)
  ROOT t = (f32[64,128], f32[64,128]) tuple(add, mul)
}

ENTRY entry {
  param_0 = f32[64,128] parameter(0)
  param_1 = f32[64,128] parameter(1)
  ROOT fusion = (f32[64,128], f32[64,128]) fusion(param_0, param_1),
    kind=kLoop, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{output_tiles:[
      {sizes:[8, 16]},
      {sizes:[8, 16]}
    ]}}}
}
)hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(true);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(llvm::SmallVector<int64_t> tile_sizes,
                       ComputeConcreteTileSizesOfFusion(root));
  EXPECT_THAT(tile_sizes, ElementsAre(8, 16));
}

TEST_F(GetTileTilingSpaceConcreteSizesWithSameShapeMultiOutputTest,
       FailsWhenMultiOutputRootsHaveDifferentTileSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[64,128] parameter(1)
  add = f32[64,128] add(p0, p1)
  mul = f32[64,128] multiply(p0, p1)
  ROOT t = (f32[64,128], f32[64,128]) tuple(add, mul)
}

ENTRY entry {
  param_0 = f32[64,128] parameter(0)
  param_1 = f32[64,128] parameter(1)
  ROOT fusion = (f32[64,128], f32[64,128]) fusion(param_0, param_1),
    kind=kLoop, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{output_tiles:[
      {sizes:[8, 16]},
      {sizes:[8, 32]}
    ]}}}
}
)hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_enable_same_shape_multi_output_fusion(true);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      ComputeConcreteTileSizesOfFusion(root),
      StatusIs(absl::StatusCode::kUnimplemented,
               ::testing::HasSubstr("Same-shape multi-output fusions must have "
                                    "identical tile sizes for all outputs.")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       ScanWithSequentialTileSizesInConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add {
  p0 = f32[64] parameter(0)
  p1 = f32[64] parameter(1)
  a = f32[64] add(p0, p1)
  ROOT t = (f32[64], f32[64]) tuple(a, a)
}

f {
  p0 = f32[64,1024] parameter(0)
  init = f32[64] parameter(1)
  scan = (f32[64,1024], f32[64]) scan(p0, init), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add
  ROOT gte = f32[64,1024] get-tuple-element(scan), index=0
}

ENTRY entry {
  p0 = f32[64,1024] parameter(0)
  init = f32[64] parameter(1)
  ROOT fusion = f32[64,1024] fusion(p0, init), kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[1]}],
      sequential_tile_sizes:[128]
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(llvm::SmallVector<int64_t> tile_sizes,
                       ComputeConcreteTileSizesOfFusion(root));
  EXPECT_THAT(tile_sizes, ElementsAre(1, 128));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       ReduceWindowUsesParallelOutputTileSizesOnly) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
}

f {
  p0 = f32[8,16,32] parameter(0)
  c0 = f32[] constant(0)
  ROOT rw = f32[8,8,16] reduce-window(p0, c0),
    window={size=1x3x2 stride=1x2x2 pad=0_0x1_0x0_0}, to_apply=add
}

ENTRY entry {
  param_0 = f32[8,16,32] parameter(0)
  ROOT fusion = f32[8,8,16] fusion(param_0),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[1, 4, 16]}]
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(llvm::SmallVector<int64_t> tile_sizes,
                       ComputeConcreteTileSizesOfFusion(root));
  EXPECT_THAT(tile_sizes, ElementsAre(1, 4, 16));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest, RejectsZeroOutputTileSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[16,16] parameter(0)
  ROOT add = f32[16,16] add(p0, p0)
}

ENTRY entry {
  param_0 = f32[16,16] parameter(0)
  ROOT fusion = f32[16,16] fusion(param_0),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[0, 0]}]
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      ComputeConcreteTileSizesOfFusion(root),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Output tile size for parallel dimension 0 must be "
                         "positive, got 0.")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest, RejectsNegativeOutputTileSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[16,16] parameter(0)
  ROOT add = f32[16,16] add(p0, p0)
}

ENTRY entry {
  param_0 = f32[16,16] parameter(0)
  ROOT fusion = f32[16,16] fusion(param_0),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[-1, 16]}]
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      ComputeConcreteTileSizesOfFusion(root),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Output tile size for parallel dimension 0 must be "
                         "positive, got -1.")));

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module_dim1,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[16,16] parameter(0)
  ROOT add = f32[16,16] add(p0, p0)
}

ENTRY entry {
  param_0 = f32[16,16] parameter(0)
  ROOT fusion = f32[16,16] fusion(param_0),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[4, -8]}]
    }}}
}
)hlo"));
  EXPECT_THAT(
      ComputeConcreteTileSizesOfFusion(
          module_dim1->entry_computation()->root_instruction()),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Output tile size for parallel dimension 1 must be "
                         "positive, got -8.")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       RejectsZeroOutputTileSizeOnZeroSizedDim) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[0,16] parameter(0)
  ROOT abs = f32[0,16] abs(p0)
}

ENTRY entry {
  param_0 = f32[0,16] parameter(0)
  ROOT fusion = f32[0,16] fusion(param_0),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[0, 16]}]
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      ComputeConcreteTileSizesOfFusion(root),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Output tile size for parallel dimension 0 must be "
                         "positive, got 0.")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       RejectsNonPositiveSequentialTileSizesInConfig) {
  for (int64_t bad_size : {0, -4}) {
    SCOPED_TRACE(bad_size);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(R"hlo(
add {
  p0 = f32[64] parameter(0)
  p1 = f32[64] parameter(1)
  a = f32[64] add(p0, p1)
  ROOT t = (f32[64], f32[64]) tuple(a, a)
}

f {
  p0 = f32[64,1024] parameter(0)
  init = f32[64] parameter(1)
  scan = (f32[64,1024], f32[64]) scan(p0, init), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add
  ROOT gte = f32[64,1024] get-tuple-element(scan), index=0
}

ENTRY entry {
  p0 = f32[64,1024] parameter(0)
  init = f32[64] parameter(1)
  ROOT fusion = f32[64,1024] fusion(p0, init), kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[1]}],
      sequential_tile_sizes:[128]
    }}}
}
)hlo"));
    auto* root = module->entry_computation()->root_instruction();
    ASSERT_OK_AND_ASSIGN(auto backend_config,
                         root->backend_config<::xla::gpu::GpuBackendConfig>());
    backend_config.mutable_fusion_backend_config()
        ->mutable_block_level_fusion_config()
        ->set_sequential_tile_sizes(0, bad_size);
    ASSERT_OK(root->set_backend_config(backend_config));
    EXPECT_THAT(
        ComputeConcreteTileSizesOfFusion(root),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("Sequential tile size for dimension 0 must be "
                           "positive, got " +
                           std::to_string(bad_size) + ".")));
  }
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       RejectsNonPositiveSequentialTileSizesInBackendConfig) {
  for (int64_t bad_size : {0, -2}) {
    SCOPED_TRACE(bad_size);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[128,256] parameter(1)
  ROOT dot = f32[64,256] dot(p0, p1),
   lhs_contracting_dims={1}, rhs_contracting_dims={0},
   backend_config={sizes:[11]}
}

ENTRY entry {
  param_0 = f32[64,128] parameter(0)
  param_1 = f32[128,256] parameter(1)
  ROOT fusion = f32[64,256] fusion(param_0, param_1),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{output_tiles:[{
      sizes:[3, 8]
    }]}}}
}
)hlo"));
    auto* root = module->entry_computation()->root_instruction();
    auto* dot = root->called_computations()[0]->root_instruction();
    xla::xtile::Tile tile_config;
    tile_config.add_sizes(bad_size);
    ASSERT_OK(dot->set_backend_config(tile_config));
    EXPECT_THAT(ComputeConcreteTileSizesOfFusion(root),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Sequential tile size for instruction dot "
                                   "dimension 0 must be positive, got " +
                                   std::to_string(bad_size) + ".")));
  }
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       AllowsZeroSizedSequentialDimensionWithoutConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
}

f {
  p0 = f32[16,0] parameter(0)
  c0 = f32[] constant(0)
  ROOT r = f32[16] reduce(p0, c0), dimensions={1}, to_apply=add
}

ENTRY entry {
  p0 = f32[16,0] parameter(0)
  ROOT fusion = f32[16] fusion(p0),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[4]}]
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(ComputeConcreteTileSizesOfFusion(root),
              IsOkAndHolds(ElementsAre(4, 0)));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       LegacyOverloadRejectsBlockLevelParametersWithTilingConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  ROOT neg = f32[64,128] negate(p0)
}

ENTRY entry {
  param_0 = f32[64,128] parameter(0)
  ROOT fusion = f32[64,128] fusion(param_0),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      tiling:{anchors:[{instruction:"root", output:[4, 8]}]}
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(ComputeConcreteTileSizesOfFusion(root),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Use the TilingConfig overload")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TilingConfigDotWithAndWithoutExtra) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[128,256] parameter(1)
  ROOT dot = f32[64,256] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY entry {
  param_0 = f32[64,128] parameter(0)
  param_1 = f32[128,256] parameter(1)
  ROOT fusion = f32[64,256] fusion(param_0, param_1), kind=kCustom, calls=f
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();

  TilingConfig with_extra = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 3, 8 ]
      extra: [ 17 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(root, with_extra),
              IsOkAndHolds(ElementsAre(3, 8, 17)));

  TilingConfig without_extra = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 3, 8 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(root, without_extra),
              IsOkAndHolds(ElementsAre(3, 8, 128)));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TilingConfigRejectsSequentialInstructionBackendConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,256] parameter(0)
  p1 = f32[256,256] parameter(1)
  ROOT dot = f32[64,256] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={sizes:[32]}
}

ENTRY entry {
  param_0 = f32[64,256] parameter(0)
  param_1 = f32[256,256] parameter(1)
  ROOT fusion = f32[64,256] fusion(param_0, param_1), kind=kCustom, calls=f
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();

  TilingConfig without_extra = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 3, 8 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(root, without_extra),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has a backend config")));

  TilingConfig with_extra = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 3, 8 ]
      extra: [ 17 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(root, with_extra),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has a backend config")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TilingConfigRejectsScanInstructionBackendConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add {
  p0 = f32[64] parameter(0)
  p1 = f32[64] parameter(1)
  a = f32[64] add(p0, p1)
  ROOT t = (f32[64], f32[64]) tuple(a, a)
}

f {
  p0 = f32[64,1024] parameter(0)
  init = f32[64] parameter(1)
  scan = (f32[64,1024], f32[64]) scan(p0, init), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add,
    backend_config={sizes:[256]}
  ROOT gte = f32[64,1024] get-tuple-element(scan), index=0
}

ENTRY entry {
  p0 = f32[64,1024] parameter(0)
  init = f32[64] parameter(1)
  ROOT fusion = f32[64,1024] fusion(p0, init), kind=kCustom, calls=f
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 1, 8 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(root, config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has a backend config")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TilingConfigVariadicReductionAcceptsOutputZeroAnchor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add_pair {
  acc0 = f32[] parameter(0)
  acc1 = s32[] parameter(1)
  x0 = f32[] parameter(2)
  x1 = s32[] parameter(3)
  sum0 = f32[] add(acc0, x0)
  sum1 = s32[] add(acc1, x1)
  ROOT pair = (f32[], s32[]) tuple(sum0, sum1)
}

f {
  p0 = f32[64,128,256] parameter(0)
  p1 = s32[64,128,256] parameter(1)
  c0 = f32[] constant(0)
  c1 = s32[] constant(0)
  ROOT reduce = (f32[64], s32[64]) reduce(p0, p1, c0, c1),
    dimensions={1,2}, to_apply=add_pair
}

ENTRY entry {
  p0 = f32[64,128,256] parameter(0)
  p1 = s32[64,128,256] parameter(1)
  ROOT fusion = (f32[64], s32[64]) fusion(p0, p1), kind=kCustom, calls=f
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      output: [ 16 ]
      extra: [ 32, 48 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(root, config),
              IsOkAndHolds(ElementsAre(16, 32, 48)));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TilingConfigSoftmaxMatchesSequentialAnchorsByInstruction) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
max_fn {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT res = f32[] maximum(lhs, rhs)
}

add_fn {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT res = f32[] add(lhs, rhs)
}

f {
  p0 = f32[64,256] parameter(0)
  neg_inf = f32[] constant(-inf)
  zero = f32[] constant(0)
  r0 = f32[64] reduce(p0, neg_inf), dimensions={1}, to_apply=max_fn
  b0 = f32[64,256] broadcast(r0), dimensions={0}
  sub = f32[64,256] subtract(p0, b0)
  exp = f32[64,256] exponential(sub)
  r1 = f32[64] reduce(exp, zero), dimensions={1}, to_apply=add_fn
  b1 = f32[64,256] broadcast(r1), dimensions={0}
  ROOT div = f32[64,256] divide(exp, b1)
}

ENTRY entry {
  param_0 = f32[64,256] parameter(0)
  ROOT fusion = f32[64,256] fusion(param_0), kind=kCustom, calls=f
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();

  // TilingSpace walks in reverse post-order, so reduce.1 (r1) appears before
  // reduce.0 (r0).
  TilingConfig both_reduces = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 1, 16 ]
    }
    anchors {
      instruction: "reduce.0"
      extra: [ 32 ]
    }
    anchors {
      instruction: "reduce.1"
      extra: [ 64 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(root, both_reduces),
              IsOkAndHolds(ElementsAre(1, 16, 64, 32)));

  TilingConfig only_reduce_0 = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 1, 16 ]
    }
    anchors {
      instruction: "reduce.0"
      extra: [ 32 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(root, only_reduce_0),
              IsOkAndHolds(ElementsAre(1, 16, 256, 32)));
}

TEST_F(GetTileTilingSpaceConcreteSizesWithSameShapeMultiOutputTest,
       TilingConfigSameShapeMultiOutputAnchoredAtSecondOutput) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[64,128] parameter(1)
  add = f32[64,128] add(p0, p1)
  mul = f32[64,128] multiply(p0, p1)
  ROOT t = (f32[64,128], f32[64,128]) tuple(add, mul)
}

ENTRY entry {
  param_0 = f32[64,128] parameter(0)
  param_1 = f32[64,128] parameter(1)
  ROOT fusion = (f32[64,128], f32[64,128]) fusion(param_0, param_1),
    kind=kLoop, calls=f
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();

  TilingConfig tuple_operand = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "multiply"
      output: [ 4, 32 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(root, tuple_operand),
              IsOkAndHolds(ElementsAre(4, 32)));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TilingConfigVariadicCollectiveSortsByOutputIndex) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[2,16] parameter(0)
  p1 = s32[2,4] parameter(1)
  ag = (f32[8,16], s32[8,4]) all-gather(p0, p1),
    replica_groups={{0,1,2,3}}, dimensions={0},
    backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
  gte0 = f32[8,16] get-tuple-element(ag), index=0
  gte1 = s32[8,4] get-tuple-element(ag), index=1
  ROOT t = (f32[8,16], s32[8,4]) tuple(gte0, gte1)
}

ENTRY entry {
  p0 = f32[2,16] parameter(0)
  p1 = s32[2,4] parameter(1)
  ROOT fusion = (f32[8,16], s32[8,4]) fusion(p0, p1), kind=kCustom, calls=f
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  // List root@1 before root@0; output must be concatenated in 0, 1 order with
  // kReplica dimensions skipped.
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@1"
      output: [ 2, 4 ]
    }
    anchors {
      instruction: "root@0"
      output: [ 4, 8 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(root, config),
              IsOkAndHolds(ElementsAre(4, 8, 2, 4)));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest, TilingConfigScalarRoot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[] parameter(0)
  ROOT neg = f32[] negate(p0)
}

ENTRY entry {
  p0 = f32[] parameter(0)
  ROOT fusion = f32[] fusion(p0), kind=kLoop, calls=f
}
)hlo"));
  EXPECT_THAT(
      ComputeConcreteTileSizesFromConfig(
          module->entry_computation()->root_instruction(), TilingConfig()),
      IsOkAndHolds(IsEmpty()));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest, TilingConfigScanUsesFullRankTiles) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add {
  p0 = f32[64] parameter(0)
  p1 = f32[64] parameter(1)
  a = f32[64] add(p0, p1)
  ROOT t = (f32[64], f32[64]) tuple(a, a)
}

f {
  p0 = f32[64,1024] parameter(0)
  init = f32[64] parameter(1)
  scan = (f32[64,1024], f32[64]) scan(p0, init), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add
  ROOT gte = f32[64,1024] get-tuple-element(scan), index=0
}

ENTRY entry {
  p0 = f32[64,1024] parameter(0)
  init = f32[64] parameter(1)
  ROOT fusion = f32[64,1024] fusion(p0, init), kind=kCustom, calls=f
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 1, 8 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(root, config),
              IsOkAndHolds(ElementsAre(1, 8)));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TilingConfigRejectsNonZeroOutputOfScanRoot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
body {
  in_elem = f32[4] parameter(0)
  carry = f32[4,2] parameter(1)
  ROOT t = (f32[4], f32[4,2]) tuple(in_elem, carry)
}

f {
  p0 = f32[4,16] parameter(0)
  init = f32[4,2] parameter(1)
  ROOT scan = (f32[4,16], f32[4,2]) scan(p0, init), dimensions={1},
    num_carries=1, is_associative=false, to_apply=body
}

ENTRY entry {
  p0 = f32[4,16] parameter(0)
  init = f32[4,2] parameter(1)
  ROOT fusion = (f32[4,16], f32[4,2]) fusion(p0, init), kind=kCustom, calls=f
}
)hlo"));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "scan@1"
      output: [ 4, 2 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(
                  module->entry_computation()->root_instruction(), config),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Sizing anchor 'scan@1' is not supported")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TilingConfigRejectsNonZeroOutputOfTupleRootOperand) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
body {
  in_elem = f32[4] parameter(0)
  carry = f32[4,2] parameter(1)
  ROOT t = (f32[4], f32[4,2]) tuple(in_elem, carry)
}

f {
  p0 = f32[4,16] parameter(0)
  init = f32[4,2] parameter(1)
  scan = (f32[4,16], f32[4,2]) scan(p0, init), dimensions={1},
    num_carries=1, is_associative=false, to_apply=body
  ROOT t = ((f32[4,16], f32[4,2])) tuple(scan)
}

ENTRY entry {
  p0 = f32[4,16] parameter(0)
  init = f32[4,2] parameter(1)
  ROOT fusion = ((f32[4,16], f32[4,2])) fusion(p0, init), kind=kCustom, calls=f
}
)hlo"));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "scan@1"
      output: [ 4, 2 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(
                  module->entry_computation()->root_instruction(), config),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Sizing anchor 'scan@1' is not supported")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TilingConfigRejectsNonRootSizingAnchor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[128,256] parameter(1)
  dot = f32[64,256] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  tr = f32[256,64] transpose(dot), dimensions={1,0}
  ROOT sl = f32[128,64] slice(tr), slice={[0:128], [0:64]}
}

ENTRY entry {
  p0 = f32[64,128] parameter(0)
  p1 = f32[128,256] parameter(1)
  ROOT fusion = f32[128,64] fusion(p0, p1), kind=kCustom, calls=f
}
)hlo"));
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "dot"
      output: [ 32, 64 ]
      extra: [ 16 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(fusion, config),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("Sizing anchor 'dot' is not supported")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TilingConfigPropagatesVerificationError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  ROOT neg = f32[64,128] negate(p0)
}

ENTRY entry {
  p0 = f32[64,128] parameter(0)
  ROOT fusion = f32[64,128] fusion(p0), kind=kCustom, calls=f
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  TilingConfig invalid_config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 0, 8 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(root, invalid_config),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("must be positive")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TilingConfigRejectsDimensionCountMismatch) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f_2d {
  p0 = f32[4,16] parameter(0)
  ROOT neg = f32[4,16] negate(p0)
}

f_3d {
  p0 = f32[4,16,8] parameter(0)
  ROOT neg = f32[4,16,8] negate(p0)
}

ENTRY entry {
  p0 = f32[4,16] parameter(0)
  p1 = f32[4,16,8] parameter(1)
  a = f32[4,16] fusion(p0), kind=kCustom, calls=f_2d
  b = f32[4,16,8] fusion(p1), kind=kCustom, calls=f_3d
  ROOT t = (f32[4,16], f32[4,16,8]) tuple(a, b)
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  const HloInstruction* fusion_2d = root->operand(0);
  const HloInstruction* fusion_3d = root->operand(1);
  std::unique_ptr<HloFusionAdaptor> adaptor_3d =
      HloFusionAdaptor::ForInstruction(fusion_3d);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<::xla::TilingSpace> tiling_space_3d,
      ::xla::TilingSpace::Create(*adaptor_3d,
                                 GetSymbolicExprContext(&mlir_context_)));
  TilingConfig config_2d = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 4, 8 ]
    }
  )pb");
  EXPECT_THAT(
      GetTilingSpaceConcreteSizes(*tiling_space_3d, config_2d,
                                  *fusion_2d->fused_instructions_computation()),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("tiling space (3) does not match the number of "
                         "output tile sizes (2) from sizing anchor(s) "
                         "[root]")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TilingConfigReduceWindowSkipsWindowIndexDims) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
}

f {
  p0 = f32[8,16,32] parameter(0)
  c0 = f32[] constant(0)
  ROOT rw = f32[8,8,16] reduce-window(p0, c0),
    window={size=1x3x2 stride=1x2x2 pad=0_0x1_0x0_0}, to_apply=add
}

ENTRY entry {
  p0 = f32[8,16,32] parameter(0)
  ROOT fusion = f32[8,8,16] fusion(p0), kind=kCustom, calls=f
}
)hlo"));
  TilingConfig config = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 1, 4, 16 ]
    }
  )pb");
  EXPECT_THAT(ComputeConcreteTileSizesFromConfig(
                  module->entry_computation()->root_instruction(), config),
              IsOkAndHolds(ElementsAre(1, 4, 16)));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TileFusionFromBlockParametersPadsTileSizesAndTilesFusion) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[128,256] parameter(1)
  ROOT dot = f32[64,256] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={0},
    backend_config={sizes:[11]}
}

ENTRY entry {
  param_0 = f32[64,128] parameter(0)
  param_1 = f32[128,256] parameter(1)
  ROOT fusion = f32[64,256] fusion(param_0, param_1),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{output_tiles:[{
      sizes:[3, 8]
    }]}}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(TiledHloComputation tiled_computation, TileFusion(root));
  EXPECT_THAT(
      tiled_computation.tiling_space().dimensions(),
      ElementsAre(Field(&TilingSpace::DimensionInfo::tile_size, Optional(4)),
                  Field(&TilingSpace::DimensionInfo::tile_size, Optional(8)),
                  Field(&TilingSpace::DimensionInfo::tile_size, Optional(16))));
  EXPECT_THAT(tiled_computation.roots(), Not(IsEmpty()));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TileFusionFromBlockParametersPadsZeroSequentialDimToOne) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
}

f {
  p0 = f32[16,0] parameter(0)
  c0 = f32[] constant(0)
  ROOT r = f32[16] reduce(p0, c0), dimensions={1}, to_apply=add
}

ENTRY entry {
  p0 = f32[16,0] parameter(0)
  ROOT fusion = f32[16] fusion(p0),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[4]}]
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(TiledHloComputation tiled_computation, TileFusion(root));
  EXPECT_THAT(
      tiled_computation.tiling_space().dimensions(),
      ElementsAre(Field(&TilingSpace::DimensionInfo::tile_size, Optional(4)),
                  Field(&TilingSpace::DimensionInfo::tile_size, Optional(1))));
  EXPECT_THAT(tiled_computation.roots(), Not(IsEmpty()));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TileFusionFromBlockParametersPropagatesInvalidTileSizeError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[16,16] parameter(0)
  ROOT add = f32[16,16] add(p0, p0)
}

ENTRY entry {
  param_0 = f32[16,16] parameter(0)
  ROOT fusion = f32[16,16] fusion(param_0),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[0, 16]}]
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(
      TileFusion(root),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("Output tile size for parallel dimension 0 must be "
                         "positive, got 0.")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       ParseAndVerifyBlockLevelParametersLegacyAndTilingAndMixed) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  ROOT neg = f32[64,128] negate(p0)
}

ENTRY entry {
  p0 = f32[64,128] parameter(0)
  ROOT fusion = f32[64,128] fusion(p0), kind=kCustom, calls=f
}
)hlo"));
  const HloComputation& fusion_body = FusionBody(*module);

  BlockLevelFusionConfig legacy_proto = ParseTextProtoOrDie(R"pb(
    output_tiles { sizes: [ 4, 8 ] }
    num_warps: 4
    num_ctas: 1
    num_stages: 1
  )pb");
  ASSERT_OK_AND_ASSIGN(
      BlockLevelParameters legacy_params,
      ParseAndVerifyBlockLevelParameters(fusion_body, legacy_proto));
  EXPECT_EQ(legacy_params.tiling, std::nullopt);
  EXPECT_THAT(legacy_params.output_tile_sizes, ElementsAre(ElementsAre(4, 8)));

  BlockLevelFusionConfig tiling_proto = ParseTextProtoOrDie(R"pb(
    tiling {
      anchors {
        instruction: "root"
        output: [ 4, 8 ]
      }
      num_tiles_per_pid: 2
    }
    num_warps: 4
    num_ctas: 2
    num_stages: 3
    kpack: 2
  )pb");
  ASSERT_OK_AND_ASSIGN(
      BlockLevelParameters tiling_params,
      ParseAndVerifyBlockLevelParameters(fusion_body, tiling_proto));
  EXPECT_THAT(tiling_params.tiling,
              Optional(EqualsProto(tiling_proto.tiling())));
  EXPECT_EQ(tiling_params.num_tiles_per_pid, 2);
  EXPECT_EQ(tiling_params.num_warps, 4);
  EXPECT_EQ(tiling_params.num_ctas, 2);
  EXPECT_EQ(tiling_params.num_stages, 3);
  EXPECT_EQ(tiling_params.kpack, 2);
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       ParseAndVerifyBlockLevelParametersRejectsMixedLegacyAndTiling) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  ROOT neg = f32[64,128] negate(p0)
}

ENTRY entry {
  p0 = f32[64,128] parameter(0)
  ROOT fusion = f32[64,128] fusion(p0), kind=kCustom, calls=f
}
)hlo"));
  const HloComputation& fusion_body = FusionBody(*module);
  const BlockLevelFusionConfig base_tiling = ParseTextProtoOrDie(R"pb(
    tiling {
      anchors {
        instruction: "root"
        output: [ 4, 8 ]
      }
    }
  )pb");
  for (absl::string_view legacy_field : {
           "output_tiles { sizes: [ 4, 8 ] }",
           "sequential_tile_sizes: 8",
           "num_tiles_per_pid: 2",
           "group_size: 2",
       }) {
    SCOPED_TRACE(legacy_field);
    BlockLevelFusionConfig mixed_proto = base_tiling;
    mixed_proto.MergeFrom(
        ParseTextProtoOrDie<BlockLevelFusionConfig>(legacy_field));
    EXPECT_THAT(ParseAndVerifyBlockLevelParameters(fusion_body, mixed_proto),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("Cannot combine tiling")));
  }
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       ParseAndVerifyBlockLevelParametersPropagatesInvalidTilingError) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  ROOT neg = f32[64,128] negate(p0)
}

ENTRY entry {
  p0 = f32[64,128] parameter(0)
  ROOT fusion = f32[64,128] fusion(p0), kind=kCustom, calls=f
}
)hlo"));
  BlockLevelFusionConfig invalid_tiling = ParseTextProtoOrDie(R"pb(
    tiling {}
  )pb");
  EXPECT_THAT(
      ParseAndVerifyBlockLevelParameters(FusionBody(*module), invalid_tiling),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("exactly one")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TileFusionFromBlockParametersRequiresNewConfigFlag) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  ROOT neg = f32[64,128] negate(p0)
}

ENTRY entry {
  p0 = f32[64,128] parameter(0)
  ROOT fusion = f32[64,128] fusion(p0), kind=kCustom, calls=f
}
)hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .clear_xla_experimental_tiling_options();
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  std::unique_ptr<HloFusionAdaptor> adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  BlockLevelParameters tiling_params;
  tiling_params.tiling = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 4, 8 ]
    }
  )pb");
  EXPECT_THAT(
      TileFusionFromBlockParameters(
          *adaptor, tiling_params,
          /*enable_same_shape_multi_output_fusion=*/false, &mlir_context_),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("xla_experimental_tiling_options=new_config")));

  // Legacy path still succeeds when new_config is off.
  BlockLevelParameters legacy_params;
  legacy_params.output_tile_sizes = {{4, 8}};
  EXPECT_THAT(
      TileFusionFromBlockParameters(
          *adaptor, legacy_params,
          /*enable_same_shape_multi_output_fusion=*/false, &mlir_context_),
      IsOk());
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TileFusionFromBlockParametersTilingConfigSingleRootAndLegacy) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  ROOT neg = f32[64,128] negate(p0)
}

ENTRY entry {
  p0 = f32[64,128] parameter(0)
  ROOT fusion = f32[64,128] fusion(p0), kind=kCustom, calls=f
}
)hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  std::unique_ptr<HloFusionAdaptor> adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  BlockLevelParameters tiling_params;
  tiling_params.tiling = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 3, 8 ]
    }
  )pb");
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_new,
      TileFusionFromBlockParameters(
          *adaptor, tiling_params,
          /*enable_same_shape_multi_output_fusion=*/false, &mlir_context_));
  EXPECT_THAT(tiled_new.roots()[0]->tile().GetStaticTileSizes(),
              IsOkAndHolds(ElementsAre(4, 8)));

  // Legacy parameters are converted through ToTilingConfig when new_config is
  // enabled and produce the same tiles.
  BlockLevelParameters legacy_params;
  legacy_params.output_tile_sizes = {{3, 8}};
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_legacy,
      TileFusionFromBlockParameters(
          *adaptor, legacy_params,
          /*enable_same_shape_multi_output_fusion=*/false, &mlir_context_));
  EXPECT_THAT(tiled_legacy.roots()[0]->tile().GetStaticTileSizes(),
              IsOkAndHolds(ElementsAre(4, 8)));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TileFusionFromBlockParametersTilingConfigScalarRoot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add_fn {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
}

f {
  p0 = f32[16] parameter(0)
  c0 = f32[] constant(0)
  add = f32[16] add(p0, p0)
  ROOT r = f32[] reduce(add, c0), dimensions={0}, to_apply=add_fn
}

ENTRY entry {
  p0 = f32[16] parameter(0)
  ROOT fusion = f32[] fusion(p0), kind=kCustom, calls=f
}
)hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  std::unique_ptr<HloFusionAdaptor> adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  BlockLevelParameters empty_tiling_params;
  empty_tiling_params.tiling = TilingConfig();
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled,
      TileFusionFromBlockParameters(
          *adaptor, empty_tiling_params,
          /*enable_same_shape_multi_output_fusion=*/false, &mlir_context_));
  EXPECT_THAT(tiled.roots()[0]->tile().GetStaticTileSizes(),
              IsOkAndHolds(IsEmpty()));

  // Direct C++ caller passing an inner sizing anchor on a scalar root fails
  // verification with InvalidArgument before anchor validation.
  BlockLevelParameters invalid_params;
  invalid_params.tiling = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "add"
      output: [ 4 ]
    }
  )pb");
  EXPECT_THAT(
      TileFusionFromBlockParameters(
          *adaptor, invalid_params,
          /*enable_same_shape_multi_output_fusion=*/false, &mlir_context_),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("scalar root")));
}

TEST_F(GetTileTilingSpaceConcreteSizesWithSameShapeMultiOutputTest,
       TileFusionFromBlockParametersTilingConfigSameShapeMultiOutput) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[64,128] parameter(1)
  add = f32[64,128] add(p0, p1)
  mul = f32[64,128] multiply(p0, p1)
  ROOT t = (f32[64,128], f32[64,128]) tuple(add, mul)
}

ENTRY entry {
  p0 = f32[64,128] parameter(0)
  p1 = f32[64,128] parameter(1)
  ROOT fusion = (f32[64,128], f32[64,128]) fusion(p0, p1),
    kind=kCustom, calls=f
}
)hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  std::unique_ptr<HloFusionAdaptor> adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  BlockLevelParameters params;
  params.tiling = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@1"
      output: [ 4, 32 ]
    }
  )pb");
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled,
      TileFusionFromBlockParameters(
          *adaptor, params,
          /*enable_same_shape_multi_output_fusion=*/true, &mlir_context_));
  ASSERT_EQ(tiled.roots().size(), 2);
  EXPECT_THAT(tiled.roots()[0]->tile().GetStaticTileSizes(),
              IsOkAndHolds(ElementsAre(4, 32)));
  EXPECT_THAT(tiled.roots()[1]->tile().GetStaticTileSizes(),
              IsOkAndHolds(ElementsAre(4, 32)));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TileFusionFromBlockParametersTilingConfigVariadicCollective) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
f {
  p0 = f32[2,16] parameter(0)
  p1 = s32[2,4] parameter(1)
  ag = (f32[8,16], s32[8,4]) all-gather(p0, p1),
    replica_groups={{0,1,2,3}}, dimensions={0},
    backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
  gte0 = f32[8,16] get-tuple-element(ag), index=0
  gte1 = s32[8,4] get-tuple-element(ag), index=1
  ROOT t = (f32[8,16], s32[8,4]) tuple(gte0, gte1)
}

ENTRY entry {
  p0 = f32[2,16] parameter(0)
  p1 = s32[2,4] parameter(1)
  ROOT fusion = (f32[8,16], s32[8,4]) fusion(p0, p1), kind=kCustom, calls=f
}
)hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  std::unique_ptr<HloFusionAdaptor> adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  BlockLevelParameters params;
  params.tiling = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      output: [ 2, 8 ]
    }
    anchors {
      instruction: "root@1"
      output: [ 2, 4 ]
    }
  )pb");
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled,
      TileFusionFromBlockParameters(
          *adaptor, params,
          /*enable_same_shape_multi_output_fusion=*/false, &mlir_context_));
  ASSERT_EQ(tiled.roots().size(), 2);
  EXPECT_THAT(tiled.roots()[0]->tile().GetStaticTileSizes(),
              IsOkAndHolds(ElementsAre(2, 8)));
  EXPECT_THAT(tiled.roots()[1]->tile().GetStaticTileSizes(),
              IsOkAndHolds(ElementsAre(2, 4)));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TileFusionFromBlockParametersTilingConfigVariadicReduceRoot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add_pair {
  acc0 = f32[] parameter(0)
  acc1 = s32[] parameter(1)
  x0 = f32[] parameter(2)
  x1 = s32[] parameter(3)
  sum0 = f32[] add(acc0, x0)
  sum1 = s32[] add(acc1, x1)
  ROOT pair = (f32[], s32[]) tuple(sum0, sum1)
}

f {
  p0 = f32[64,128] parameter(0)
  p1 = s32[64,128] parameter(1)
  c0 = f32[] constant(0)
  c1 = s32[] constant(0)
  ROOT reduce = (f32[64], s32[64]) reduce(p0, p1, c0, c1),
    dimensions={1}, to_apply=add_pair
}

ENTRY entry {
  p0 = f32[64,128] parameter(0)
  p1 = s32[64,128] parameter(1)
  ROOT fusion = (f32[64], s32[64]) fusion(p0, p1), kind=kCustom, calls=f
}
)hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction();
  std::unique_ptr<HloFusionAdaptor> adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  BlockLevelParameters params;
  params.tiling = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      output: [ 16 ]
      extra: [ 32 ]
    }
  )pb");
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled,
      TileFusionFromBlockParameters(
          *adaptor, params,
          /*enable_same_shape_multi_output_fusion=*/false, &mlir_context_));
  EXPECT_THAT(tiled.roots()[0]->tile().GetStaticTileSizes(),
              IsOkAndHolds(ElementsAre(16)));
  EXPECT_THAT(
      tiled.tiling_space().dimensions(),
      ElementsAre(Field(&TilingSpace::DimensionInfo::tile_size, Optional(16)),
                  Field(&TilingSpace::DimensionInfo::tile_size, Optional(32))));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TileFusionFromBlockParametersRejectsNonSingleFusionAdaptor) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
producer_comp {
  p0 = f32[64,128] parameter(0)
  ROOT add = f32[64,128] add(p0, p0)
}

consumer_comp {
  p0 = f32[64,128] parameter(0)
  ROOT neg = f32[64,128] negate(p0)
}

ENTRY entry {
  p0 = f32[64,128] parameter(0)
  producer = f32[64,128] fusion(p0), kind=kCustom, calls=producer_comp
  ROOT consumer = f32[64,128] fusion(producer), kind=kCustom,
    calls=consumer_comp
}
)hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  const HloInstruction* consumer =
      module->entry_computation()->root_instruction();
  const HloInstruction* producer = consumer->operand(0);

  BlockLevelParameters params;
  params.tiling = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 4, 8 ]
    }
  )pb");

  std::unique_ptr<HloFusionAdaptor> producer_consumer =
      HloFusionAdaptor::ForProducerConsumer(producer, consumer);
  EXPECT_THAT(
      TileFusionFromBlockParameters(
          *producer_consumer, params,
          /*enable_same_shape_multi_output_fusion=*/false, &mlir_context_),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("single fusion computations")));

  // Legacy parameters fall back to the legacy path when fusion_body is null.
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_legacy,
      TileFusionFromBlockParameters(
          *producer_consumer, {.output_tile_sizes = {{4, 8}}},
          /*enable_same_shape_multi_output_fusion=*/false, &mlir_context_));
  EXPECT_THAT(tiled_legacy.roots()[0]->tile().GetStaticTileSizes(),
              IsOkAndHolds(ElementsAre(4, 8)));

  std::unique_ptr<HloFusionAdaptor> subgraph =
      HloFusionAdaptor::ForSubgraph({consumer->fused_expression_root()}, {});
  EXPECT_THAT(
      TileFusionFromBlockParameters(
          *subgraph, params,
          /*enable_same_shape_multi_output_fusion=*/false, &mlir_context_),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("single fusion computations")));
}

constexpr absl::string_view kAddFnHlo = R"hlo(
add_fn {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
})hlo";

constexpr absl::string_view kNegateHlo = R"hlo(
ENTRY f {
  p0 = f32[64,128] parameter(0)
  ROOT neg = f32[64,128] negate(p0)
})hlo";

std::string MakeScanBody(absl::string_view name, absl::string_view shape) {
  return absl::Substitute(R"hlo(
$0 {
  p0 = $1 parameter(0)
  p1 = $1 parameter(1)
  a = $1 add(p0, p1)
  ROOT t = ($1, $1) tuple(a, a)
})hlo",
                          name, shape);
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       ToTilingConfigSingleRootAndFlatScheduleKnobs) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAsFusionModule(kNegateHlo));
  const HloComputation& body = FusionBody(*module);
  EXPECT_THAT(ConvertComputation(body, {.output_tile_sizes = {{4, 8}}}),
              IsOkAndHolds(EqualsProto(R"pb(
                anchors {
                  instruction: "root"
                  output: [ 4, 8 ]
                }
              )pb")));
  EXPECT_THAT(ConvertComputation(body, {.output_tile_sizes = {{4, 8}},
                                        .num_tiles_per_pid = 2,
                                        .group_size = 4}),
              IsOkAndHolds(EqualsProto(R"pb(
                anchors {
                  instruction: "root"
                  output: [ 4, 8 ]
                }
                num_tiles_per_pid: 2
                group_size: 4
              )pb")));
}

std::string MakeDotHlo(absl::string_view tail, int64_t dot_tile_size = 16) {
  return absl::Substitute(
      R"hlo(
ENTRY f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[128,256] parameter(1)
  $0
})hlo",
      absl::Substitute(tail, dot_tile_size));
}

constexpr absl::string_view kDotOpTemplate =
    "dot = f32[64,256] dot(p0, p1), lhs_contracting_dims={1}, "
    "rhs_contracting_dims={0}, backend_config={sizes:[$0]}";

TEST_F(GetTileTilingSpaceConcreteSizesTest, ToTilingConfigGemmDot) {
  EXPECT_THAT(ConvertHlo(MakeDotHlo(absl::StrCat("ROOT ", kDotOpTemplate)),
                         {.output_tile_sizes = {{4, 8}}}),
              IsOkAndHolds(EqualsProto(R"pb(
                anchors {
                  instruction: "root"
                  output: [ 4, 8 ]
                  extra: [ 16 ]
                }
              )pb")));
  EXPECT_THAT(
      ConvertHlo(MakeDotHlo(absl::StrCat(
                     kDotOpTemplate, "\n  ROOT neg = f32[64,256] negate(dot)")),
                 {.output_tile_sizes = {{4, 8}}}),
      IsOkAndHolds(EqualsProto(R"pb(
        anchors {
          instruction: "root"
          output: [ 4, 8 ]
        }
        anchors { instruction: "dot" extra: 16 }
      )pb")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TileFusionGemmNewConfigAndExplicitTiling) {
  auto tile_dot = [&](bool enable_new_config,
                      const BlockLevelParameters& params)
      -> absl::StatusOr<TiledHloComputation> {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAsFusionModule(MakeDotHlo(
                         absl::StrCat("ROOT ", kDotOpTemplate), 17)));
    module->mutable_config()
        .mutable_debug_options()
        .clear_xla_experimental_tiling_options();
    if (enable_new_config) {
      module->mutable_config()
          .mutable_debug_options()
          .add_xla_experimental_tiling_options(
              DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
    }
    std::unique_ptr<HloFusionAdaptor> adaptor =
        HloFusionAdaptor::ForComputation(&FusionBody(*module));
    return TileFusionFromBlockParameters(
        *adaptor, params,
        /*enable_same_shape_multi_output_fusion=*/false, &mlir_context_);
  };

  auto expected_dims =
      ElementsAre(Field(&TilingSpace::DimensionInfo::tile_size, Optional(4)),
                  Field(&TilingSpace::DimensionInfo::tile_size, Optional(8)),
                  Field(&TilingSpace::DimensionInfo::tile_size, Optional(32)));

  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_off,
      tile_dot(/*enable_new_config=*/false, {.output_tile_sizes = {{3, 8}}}));
  EXPECT_THAT(tiled_off.tiling_space().dimensions(), expected_dims);

  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_on,
      tile_dot(/*enable_new_config=*/true, {.output_tile_sizes = {{3, 8}}}));
  EXPECT_THAT(tiled_on.tiling_space().dimensions(), expected_dims);

  EXPECT_THAT(tile_dot(/*enable_new_config=*/true,
                       {.tiling = ParseTextProtoOrDie<TilingConfig>(R"pb(
                          anchors {
                            instruction: "root"
                            output: [ 3, 8 ]
                            extra: [ 17 ]
                          }
                        )pb")}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("has a backend config")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       ToTilingConfigSoftmaxSequentialOrder) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAsFusionModule(absl::Substitute(R"hlo(
$0
max_fn {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT res = f32[] maximum(lhs, rhs)
}
ENTRY f {
  p0 = f32[64,256] parameter(0)
  neg_inf = f32[] constant(-inf)
  zero = f32[] constant(0)
  r0 = f32[64] reduce(p0, neg_inf), dimensions={1}, to_apply=max_fn
  b0 = f32[64,256] broadcast(r0), dimensions={0}
  sub = f32[64,256] subtract(p0, b0)
  exp = f32[64,256] exponential(sub)
  r1 = f32[64] reduce(exp, zero), dimensions={1}, to_apply=add_fn
  b1 = f32[64,256] broadcast(r1), dimensions={0}
  ROOT div = f32[64,256] divide(exp, b1)
})hlo",
                                                            kAddFnHlo)));
  const HloComputation& body = FusionBody(*module);
  EXPECT_THAT(ConvertComputation(body, {.output_tile_sizes = {{1, 16}}}),
              IsOkAndHolds(EqualsProto(R"pb(
                anchors {
                  instruction: "root"
                  output: [ 1, 16 ]
                }
              )pb")));
  EXPECT_THAT(ConvertComputation(body, {.output_tile_sizes = {{1, 16}},
                                        .sequential_tile_sizes = {32, 64}}),
              IsOkAndHolds(EqualsProto(R"pb(
                anchors {
                  instruction: "root"
                  output: [ 1, 16 ]
                }
                anchors { instruction: "reduce.0" extra: 64 }
                anchors { instruction: "reduce.1" extra: 32 }
              )pb")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       ToTilingConfigVariadicReductionRoot) {
  EXPECT_THAT(ConvertHlo(R"hlo(
add_pair {
  acc0 = f32[] parameter(0)
  acc1 = s32[] parameter(1)
  x0 = f32[] parameter(2)
  x1 = s32[] parameter(3)
  sum0 = f32[] add(acc0, x0)
  sum1 = s32[] add(acc1, x1)
  ROOT pair = (f32[], s32[]) tuple(sum0, sum1)
}
ENTRY f {
  p0 = f32[64,128] parameter(0)
  p1 = s32[64,128] parameter(1)
  c0 = f32[] constant(0)
  c1 = s32[] constant(0)
  ROOT r = (f32[64], s32[64]) reduce(p0, p1, c0, c1),
    dimensions={1}, to_apply=add_pair, backend_config={sizes:[32]}
})hlo",
                         {.output_tile_sizes = {{16}}}),
              IsOkAndHolds(EqualsProto(R"pb(
                anchors { instruction: "root@0" output: 16 extra: 32 }
              )pb")));
}

std::string MakeScanHlo(int64_t scan_dim,
                        absl::string_view backend_config = "") {
  return absl::Substitute(R"hlo(
$0
ENTRY f {
  p0 = f32[64,$1] parameter(0)
  init = f32[64] parameter(1)
  scan = (f32[64,$1], f32[64]) scan(p0, init), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add$2
  ROOT gte = f32[64,$1] get-tuple-element(scan), index=0
})hlo",
                          MakeScanBody("add", "f32[64]"), scan_dim,
                          backend_config);
}

TEST_F(GetTileTilingSpaceConcreteSizesTest, ToTilingConfigScanVariants) {
  EXPECT_THAT(ConvertHlo(MakeScanHlo(1024), {.output_tile_sizes = {{1}}}),
              IsOkAndHolds(EqualsProto(R"pb(
                anchors {
                  instruction: "root"
                  output: [ 1, 1024 ]
                }
              )pb")));
  const TilingConfig expected_128 = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root"
      output: [ 1, 128 ]
    }
  )pb");
  EXPECT_THAT(ConvertHlo(MakeScanHlo(1024), {.output_tile_sizes = {{1}},
                                             .sequential_tile_sizes = {128}}),
              IsOkAndHolds(EqualsProto(expected_128)));
  EXPECT_THAT(ConvertHlo(MakeScanHlo(1024, ", backend_config={sizes:[128]}"),
                         {.output_tile_sizes = {{1}}}),
              IsOkAndHolds(EqualsProto(expected_128)));
  EXPECT_THAT(ConvertHlo(MakeScanHlo(0), {.output_tile_sizes = {{1}}}),
              IsOkAndHolds(EqualsProto(R"pb(
                anchors {
                  instruction: "root"
                  output: [ 1, 1 ]
                }
              )pb")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest, ToTilingConfigMultiScan) {
  EXPECT_THAT(
      ConvertHlo(absl::Substitute(R"hlo(
$0
$1
ENTRY f {
  p0 = f32[12,20,6] parameter(0)
  p1 = f32[20,6] parameter(1)
  p2 = f32[12,6] parameter(2)
  scan_0 = (f32[12,20,6], f32[20,6]) scan(p0, p1), dimensions={0},
    num_carries=1, is_associative=true, to_apply=add_20x6
  scan_1 = (f32[12,20,6], f32[12,6]) scan(p0, p2), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add_12x6
  gte0 = f32[12,20,6] get-tuple-element(scan_0), index=0
  gte1 = f32[12,20,6] get-tuple-element(scan_1), index=0
  ROOT add = f32[12,20,6] add(gte0, gte1)
})hlo",
                                  MakeScanBody("add_12x6", "f32[12,6]"),
                                  MakeScanBody("add_20x6", "f32[20,6]")),
                 {.output_tile_sizes = {{4}}}),
      IsOkAndHolds(EqualsProto(R"pb(
        anchors {
          instruction: "root"
          output: [ 12, 20, 4 ]
        }
      )pb")));
}

TEST_F(GetTileTilingSpaceConcreteSizesWithSameShapeMultiOutputTest,
       ToTilingConfigSameShapeMultiOutput) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAsFusionModule(R"hlo(
ENTRY f {
  p0 = f32[64,128] parameter(0)
  p1 = f32[64,128] parameter(1)
  add = f32[64,128] add(p0, p1)
  mul = f32[64,128] multiply(p0, p1)
  ROOT t = (f32[64,128], f32[64,128]) tuple(add, mul)
})hlo"));
  const HloComputation& body = FusionBody(*module);
  const TilingConfig expected_root0 = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      output: [ 8, 16 ]
    }
  )pb");
  EXPECT_THAT(
      ConvertComputation(body, {.output_tile_sizes = {{8, 16}, {8, 16}}}),
      IsOkAndHolds(EqualsProto(expected_root0)));
  EXPECT_THAT(ConvertComputation(body, {.output_tile_sizes = {{8, 16}}}),
              IsOkAndHolds(EqualsProto(expected_root0)));
  EXPECT_THAT(
      ConvertComputation(body, {.output_tile_sizes = {{8, 16}, {8, 32}}}),
      StatusIs(absl::StatusCode::kUnimplemented,
               HasSubstr("identical tile sizes")));
}

TEST_F(GetTileTilingSpaceConcreteSizesWithSameShapeMultiOutputTest,
       ToTilingConfigSameShapeMultiOutputWithScan) {
  EXPECT_THAT(ConvertHlo(absl::Substitute(R"hlo(
$0
ENTRY f {
  p0 = f32[100,6] parameter(0)
  p1 = f32[6] parameter(1)
  scan = (f32[100,6], f32[6]) scan(p0, p1), dimensions={0},
    num_carries=1, is_associative=true, to_apply=add
  gte = f32[100,6] get-tuple-element(scan), index=0
  neg = f32[100,6] negate(p0)
  ROOT t = (f32[100,6], f32[100,6]) tuple(gte, neg)
})hlo",
                                          MakeScanBody("add", "f32[6]")),
                         {.output_tile_sizes = {{4}, {4}}}),
              IsOkAndHolds(EqualsProto(R"pb(
                anchors {
                  instruction: "root@0"
                  output: [ 100, 4 ]
                }
              )pb")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       ToTilingConfigVariadicCollectiveWithProducer) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAsFusionModule(absl::Substitute(R"hlo(
$0
ENTRY f {
  p0 = f32[2,16,4] parameter(0)
  c0 = f32[] constant(0)
  r = f32[2,16] reduce(p0, c0), dimensions={2}, to_apply=add_fn,
    backend_config={sizes:[2]}
  p1 = s32[2,4] parameter(1)
  ag = (f32[8,16], s32[8,4]) all-gather(r, p1),
    replica_groups={{0,1,2,3}}, dimensions={0},
    backend_config={"collective_backend_config":{"kernel_strategy":"KERNEL_STRATEGY_TRITON_TWO_SHOT"}}
  gte0 = f32[8,16] get-tuple-element(ag), index=0
  gte1 = s32[8,4] get-tuple-element(ag), index=1
  ROOT t = (f32[8,16], s32[8,4]) tuple(gte0, gte1)
})hlo",
                                                            kAddFnHlo)));
  const HloComputation& body = FusionBody(*module);
  const TilingConfig expected = ParseTextProtoOrDie(R"pb(
    anchors {
      instruction: "root@0"
      output: [ 4, 8 ]
    }
    anchors {
      instruction: "root@1"
      output: [ 2, 4 ]
    }
    anchors {
      instruction: "reduce"
      extra: [ 2 ]
    }
  )pb");
  BlockLevelParameters valid_params{.output_tile_sizes = {{4, 8}, {2, 4}}};
  EXPECT_THAT(ConvertComputation(body, valid_params),
              IsOkAndHolds(EqualsProto(expected)));
  EXPECT_THAT(ConvertComputation(body, {.output_tile_sizes = {{4, 8, 2, 4}}}),
              IsOkAndHolds(EqualsProto(expected)));
  EXPECT_THAT(ConvertComputation(body, {.output_tile_sizes = {{4}, {2, 2, 2}}}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("parallel tile sizes")));
  EXPECT_THAT(
      ConvertComputation(body, {.output_tile_sizes = {{4, 8}, {2}, {4}}}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("output_tile_sizes entries")));
  EXPECT_THAT(ToTilingConfig(::xla::TilingSpace(), body, valid_params,
                             /*enable_same_shape_multi_output_fusion=*/false),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("tracked by TilingSpace")));
  EXPECT_THAT(ToTilingConfig(::xla::TilingSpace(), body,
                             {.output_tile_sizes = {{4, 8, 2, 4}}},
                             /*enable_same_shape_multi_output_fusion=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("too few output dimensions")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       ToTilingConfigRejectsBareVariadicCollectiveRoot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
ENTRY f {
  p0 = f32[2,16] parameter(0)
  p1 = s32[2,4] parameter(1)
  ROOT ag = (f32[8,16], s32[8,4]) all-gather(p0, p1),
    replica_groups={{0,1,2,3}}, dimensions={0}
})hlo"));
  EXPECT_THAT(ToTilingConfig(::xla::TilingSpace(), *module->entry_computation(),
                             {.output_tile_sizes = {{4, 8}, {2, 4}}},
                             /*enable_same_shape_multi_output_fusion=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("get-tuple-element")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       ToTilingConfigNonArrayTupleRootOutput) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
ENTRY f {
  p0 = f32[2,16] parameter(0)
  p1 = s32[2,4] parameter(1)
  tok = token[] after-all()
  ag = (f32[8,16], s32[8,4]) all-gather(p0, p1),
    replica_groups={{0,1,2,3}}, dimensions={0}
  gte0 = f32[8,16] get-tuple-element(ag), index=0
  ROOT t = (token[], f32[8,16]) tuple(tok, gte0)
})hlo"));
  EXPECT_THAT(
      ToTilingConfig(::xla::TilingSpace(), *module->entry_computation(),
                     {.output_tile_sizes = {{4, 8}}},
                     /*enable_same_shape_multi_output_fusion=*/false),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("not an array")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest, ToTilingConfigScalarRoot) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> scalar_module,
                       ParseAsFusionModule(absl::Substitute(R"hlo(
$0
ENTRY f {
  p0 = f32[16] parameter(0)
  c0 = f32[] constant(0)
  ROOT r = f32[] reduce(p0, c0), dimensions={0}, to_apply=add_fn,
    backend_config={sizes:[8]}
})hlo",
                                                            kAddFnHlo)));
  const HloComputation& scalar_body = FusionBody(*scalar_module);
  EXPECT_THAT(ConvertComputation(scalar_body, {}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("output_tile_sizes cannot be empty")));
  EXPECT_THAT(ConvertComputation(scalar_body, {.output_tile_sizes = {{}}}),
              IsOkAndHolds(EqualsProto(R"pb(
                anchors { instruction: "root" extra: 8 }
              )pb")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       ToTilingConfigPassThroughAndErrors) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAsFusionModule(kNegateHlo));
  const HloComputation& body = FusionBody(*module);
  BlockLevelFusionConfig tiling_proto = ParseTextProtoOrDie(R"pb(
    tiling {
      anchors {
        instruction: "root"
        output: [ 4, 8 ]
      }
      num_tiles_per_pid: 2
      group_size: 4
    }
  )pb");
  BlockLevelParameters pass_through =
      BlockLevelParameters::FromBlockLevelFusionConfig(tiling_proto);
  EXPECT_THAT(ConvertComputation(body, pass_through),
              IsOkAndHolds(EqualsProto(tiling_proto.tiling())));
  EXPECT_THAT(ConvertComputation(body, {.output_tile_sizes = {{4, 8}},
                                        .tiling = tiling_proto.tiling()}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Cannot combine tiling")));
  EXPECT_THAT(ConvertComputation(body, {.sequential_tile_sizes = {16},
                                        .tiling = tiling_proto.tiling()}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Cannot combine tiling")));
  EXPECT_THAT(
      ConvertComputation(body, {.tiling = ParseTextProtoOrDie<TilingConfig>(
                                    R"pb(
                                      anchors {
                                        instruction: "root"
                                        output: [ 0, 8 ]
                                      }
                                    )pb")}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("must be positive")));

  auto convert_scatter = [&](absl::string_view root_lines) {
    return ConvertHlo(absl::Substitute(R"hlo(
$0
ENTRY f {
  operand = f32[200,64] parameter(0)
  indices = s32[16,1] parameter(1)
  updates = f32[16,1,64] parameter(2)
  $1
})hlo",
                                       kAddFnHlo, root_lines),
                      {.output_tile_sizes = {{1, 64}}});
  };
  constexpr absl::string_view kScatterOp =
      "scatter = f32[200,64] scatter(operand, indices, updates), "
      "update_window_dims={1,2}, inserted_window_dims={}, "
      "scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add_fn";
  EXPECT_THAT(convert_scatter(absl::StrCat("ROOT ", kScatterOp)),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("scatter")));
  EXPECT_THAT(convert_scatter(absl::StrCat(
                  kScatterOp, "\n  ROOT t = (f32[200,64]) tuple(scatter)")),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("scatter")));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest, ScatterWithBackendConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
}

f {
  operand = f32[200,64] parameter(0)
  indices = s32[16,1] parameter(1)
  updates = f32[16,1,64] parameter(2)
  ROOT s = f32[200,64] scatter(operand, indices, updates),
    update_window_dims={1,2}, inserted_window_dims={},
    scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add,
    backend_config={sizes:[4]}
}

ENTRY entry {
  operand = f32[200,64] parameter(0)
  indices = s32[16,1] parameter(1)
  updates = f32[16,1,64] parameter(2)
  ROOT fusion = f32[200,64] fusion(operand, indices, updates),
    kind=kCustom, calls=f,
    backend_config={fusion_backend_config:{block_level_fusion_config:{
      output_tiles:[{sizes:[1, 32]}]
    }}}
}
)hlo"));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_THAT(ComputeConcreteTileSizesOfFusion(root),
              IsOkAndHolds(ElementsAre(4, 1, 32)));
}

TEST_F(GetTileTilingSpaceConcreteSizesTest,
       TileFusionLegacyScatterFallsBackWithNewConfig) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT sum = f32[] add(lhs, rhs)
}

f {
  operand = f32[200,64] parameter(0)
  indices = s32[16,1] parameter(1)
  updates = f32[16,1,64] parameter(2)
  ROOT s = f32[200,64] scatter(operand, indices, updates),
    update_window_dims={1,2}, inserted_window_dims={},
    scatter_dims_to_operand_dims={0}, index_vector_dim=1, to_apply=add,
    backend_config={sizes:[4]}
}

ENTRY entry {
  operand = f32[200,64] parameter(0)
  indices = s32[16,1] parameter(1)
  updates = f32[16,1,64] parameter(2)
  ROOT fusion = f32[200,64] fusion(operand, indices, updates),
    kind=kCustom, calls=f
}
)hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .clear_xla_experimental_tiling_options();
  module->mutable_config()
      .mutable_debug_options()
      .add_xla_experimental_tiling_options(
          DebugOptions::EXPERIMENTAL_TILING_OPTION_NEW_CONFIG);
  std::unique_ptr<HloFusionAdaptor> adaptor =
      HloFusionAdaptor::ForComputation(&FusionBody(*module));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled,
      TileFusionFromBlockParameters(
          *adaptor, {.output_tile_sizes = {{1, 32}}},
          /*enable_same_shape_multi_output_fusion=*/false, &mlir_context_));
  EXPECT_THAT(
      tiled.tiling_space().dimensions(),
      ElementsAre(Field(&TilingSpace::DimensionInfo::tile_size, Optional(4)),
                  Field(&TilingSpace::DimensionInfo::tile_size, Optional(1)),
                  Field(&TilingSpace::DimensionInfo::tile_size, Optional(32))));
}
}  // namespace
}  // namespace xla::xtile
