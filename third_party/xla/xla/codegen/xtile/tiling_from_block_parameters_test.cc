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
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla.pb.h"

namespace xla::xtile {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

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
    ABSL_ASSIGN_OR_RETURN(auto tiling_space, ::xla::TilingSpace::Create(
                                            *fusion_adaptor, &mlir_context_));
    return GetTilingSpaceConcreteSizes(
        *tiling_space, block_level_parameters,
        GetDebugOptionsForTest()
            .xla_gpu_experimental_enable_same_shape_multi_output_fusion());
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

}  // namespace
}  // namespace xla::xtile
