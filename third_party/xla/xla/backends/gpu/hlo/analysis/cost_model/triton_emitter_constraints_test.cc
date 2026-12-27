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

#include "xla/backends/gpu/hlo/analysis/cost_model/triton_emitter_constraints.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/hlo/analysis/indexing/symbolic_map.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/tiling/scheduling.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/decision.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/tsl/platform/test.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl::Status;
using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::HasSubstr;

class VerifyTritonConstraintsTest : public HloHardwareIndependentTestBase {
 protected:
  VerifyTritonConstraintsTest() = default;

  Status CheckTiling(HloModule* module, absl::Span<const int64_t> tile_sizes,
                     int32_t num_tiles_per_pid = 1) {
    HloInstruction* root = module->entry_computation()->root_instruction();
    std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
        HloFusionAdaptor::ForInstruction(root);
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<TilingSpace> tiling_space,
                     TilingSpace::Create(*fusion_adaptor, &mlir_context_));
    return CheckTiling(*fusion_adaptor, std::move(tiling_space), tile_sizes,
                       num_tiles_per_pid);
  }

  Status CheckTiling(const HloFusionAdaptor& fusion,
                     std::unique_ptr<TilingSpace> tiling_space,
                     absl::Span<const int64_t> tile_sizes,
                     int32_t num_tiles_per_pid = 1) {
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
    ABSL_ASSIGN_OR_RETURN(
        TiledHloComputation tiled_comp,
        TiledHloComputation::Tile(fusion, std::move(tiling_space)));
    tiled_comp.Simplify();
    tiled_comp.SortInstructionsPostOrder();
    Decision decision = VerifyTritonConstraints(tiled_comp, device_description_,
                                                num_tiles_per_pid);
    if (!decision) {
      return absl::InvalidArgumentError(decision.Explain());
    }
    return absl::OkStatus();
  }

  mlir::MLIRContext mlir_context_;
  se::DeviceDescription device_description_ =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
};

TEST_F(VerifyTritonConstraintsTest, TooBigTileSizesConstraintIsEnforced) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

max_computation {
  param_0 = f32[] parameter(0)
  param_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(param_0, param_1)
}

fused_computation {
  param_0 = f32[8192,50304] parameter(0)
  constant = f32[] constant(-inf)
  reduce = f32[8192] reduce(param_0, constant), dimensions={1},
      to_apply=max_computation
  broadcast = f32[8192,50304] broadcast(reduce), dimensions={0}
  ROOT subtract = f32[8192,50304] subtract(param_0, broadcast)
}

ENTRY entry_computation {
  param_0 = f32[8192,50304] parameter(0)
  ROOT fusion = f32[8192,50304] fusion(param_0), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));

  // The biggest tile in the program has 8 * 8192 = 65536 elements.
  EXPECT_OK(CheckTiling(module.get(), {8, 128, 8192}));
  // The biggest tile in the program is 18 * 50304 = 905472 elements which is
  // smaller than the limit of 1048576, but since Triton requires all tile sizes
  // to be a power of 2, the actual tile will be 32 * 65536 = 2097152 elements.
  EXPECT_THAT(
      CheckTiling(module.get(), {18, 50304, 8192}),
      StatusIs(_,
               HasSubstr("padded tile size product that exceeds the maximum")));
  // The reduce operand tile will be 1024 * 8192 = 8388608 elements, which is
  // larger than the limit of 1048576.
  EXPECT_THAT(
      CheckTiling(module.get(), {1024, 1, 8192}),
      StatusIs(_,
               HasSubstr("padded tile size product that exceeds the maximum")));
}

TEST_F(VerifyTritonConstraintsTest, DotOperandSizeConstraintIsEnforced) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  p0 = f32[4,5376] parameter(0)
  p1 = f32[32768,5376] parameter(1)
  ROOT dot = f32[4,32768] dot(p0, p1),
    lhs_contracting_dims={1}, rhs_contracting_dims={1}
}

ENTRY entry_computation {
  param_0 = f32[4,5376] parameter(0)
  param_1 =  f32[32768,5376] parameter(1)
  ROOT fusion = f32[4,32768] fusion(param_0, param_1), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));

  EXPECT_OK(CheckTiling(module.get(), {4, 4, 4}));
  // Having any tile larger than 256 is not allowed for dots.
  EXPECT_THAT(CheckTiling(module.get(), {512, 4, 4}),
              StatusIs(_, HasSubstr("exceeds the maximum MMA dimension size")));
}

TEST_F(VerifyTritonConstraintsTest, ScaledDotOperandSizeConstraintIsEnforced) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  lhs = f8e4m3fn[128,512] parameter(0)
  rhs = f8e4m3fn[512,128] parameter(1)
  lhs_scale = f8e8m0fnu[128,16] parameter(2)
  rhs_scale = f8e8m0fnu[16,128] parameter(3)
  ROOT dot = f32[128,128] scaled-dot(lhs, rhs, lhs_scale, rhs_scale),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
}

ENTRY entry_computation {
  lhs = f8e4m3fn[128,512] parameter(0)
  rhs = f8e4m3fn[512,128] parameter(1)
  lhs_scale = f8e8m0fnu[128,16] parameter(2)
  rhs_scale = f8e8m0fnu[16,128] parameter(3)
  ROOT fusion = f32[128,128] fusion(lhs, rhs, lhs_scale, rhs_scale),
    kind=kCustom, calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));

  EXPECT_OK(CheckTiling(module.get(), {64, 64, 128}));
  // Having any tile larger than 256 is not allowed for scaled-dots.
  EXPECT_THAT(CheckTiling(module.get(), {64, 64, 512}),
              StatusIs(_, HasSubstr("exceeds the maximum MMA dimension size")));
}

TEST_F(VerifyTritonConstraintsTest, RaggedDotOperandSizeConstraintIsEnforced) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  lhs = bf16[128,512] parameter(0)
  rhs = bf16[4,512,128] parameter(1)
  gs = s32[4] parameter(2)
  ROOT rd = bf16[128,128] ragged-dot(lhs, rhs, gs),
    lhs_contracting_dims={1}, rhs_contracting_dims={1},
    lhs_ragged_dims={0}, rhs_group_dims={0}
}

ENTRY entry_computation {
  lhs = bf16[128,512] parameter(0)
  rhs = bf16[4,512,128] parameter(1)
  gs = s32[4] parameter(2)
  ROOT fusion = bf16[128,128] fusion(lhs, rhs, gs),
    kind=kCustom, calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));

  // Tile sizes are [M, N] for the output, then the sequential [G, K].
  EXPECT_OK(CheckTiling(module.get(), {64, 64, 1, 128}));
  // Having any tile larger than 256 is not allowed for ragged-dots either.
  EXPECT_THAT(CheckTiling(module.get(), {64, 64, 1, 512}),
              StatusIs(_, HasSubstr("exceeds the maximum MMA dimension size")));
}

TEST_F(VerifyTritonConstraintsTest, RaggedDotGroupSizesAreNotMmaOperands) {
  // The group_sizes operand is read from its buffer rather than as an MMA
  // operand, so a group count above the MMA dimension limit is fine.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  lhs = bf16[1024,512] parameter(0)
  rhs = bf16[512,512,128] parameter(1)
  gs = s32[512] parameter(2)
  ROOT rd = bf16[1024,128] ragged-dot(lhs, rhs, gs),
    lhs_contracting_dims={1}, rhs_contracting_dims={1},
    lhs_ragged_dims={0}, rhs_group_dims={0}
}

ENTRY entry_computation {
  lhs = bf16[1024,512] parameter(0)
  rhs = bf16[512,512,128] parameter(1)
  gs = s32[512] parameter(2)
  ROOT fusion = bf16[1024,128] fusion(lhs, rhs, gs),
    kind=kCustom, calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));

  EXPECT_OK(CheckTiling(module.get(), {64, 64, 1, 128}));
}

TEST_F(VerifyTritonConstraintsTest, TransposeSharedMemoryConstraintIsEnforced) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  param_0 = f32[1024,1024] parameter(0)
  ROOT transpose = f32[1024,1024] transpose(param_0), dimensions={1,0}
}

ENTRY entry_computation {
  param_0 = f32[1024,1024] parameter(0)
  ROOT fusion = f32[1024,1024] fusion(param_0), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));

  // The RTX A6000 test device has 99 * 1024 = 101376 bytes of opt-in shared
  // memory. A [128, 128] f32 transpose operand tile requires
  // 128 * 128 * 4 = 65536 bytes, which fits.
  EXPECT_OK(CheckTiling(module.get(), {128, 128}));

  // A [256, 128] f32 transpose operand tile requires
  // 256 * 128 * 4 = 131072 bytes, which exceeds the shared memory limit. The
  // tile is otherwise valid (32768 elements is below the tensor size limit,
  // tile sizes are powers of 2, and the number of blocks fits on the grid), so
  // it is the transpose shared memory constraint that rejects it.
  EXPECT_THAT(CheckTiling(module.get(), {256, 128}),
              StatusIs(_, HasSubstr("exceeds the device limit")));
}

TEST_F(VerifyTritonConstraintsTest, NonTransposeIsNotChargedToSharedMemory) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  param_0 = f32[1024,1024] parameter(0)
  ROOT log = f32[1024,1024] log(param_0)
}

ENTRY entry_computation {
  param_0 = f32[1024,1024] parameter(0)
  ROOT fusion = f32[1024,1024] fusion(param_0), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));

  // A [256, 128] f32 tile requires 256 * 128 * 4 = 131072 bytes, which would
  // exceed the shared memory limit if it were charged to shared memory. Because
  // there is no transpose op, the shared memory constraint does not apply and
  // the tiling is accepted.
  EXPECT_OK(CheckTiling(module.get(), {256, 128}));
}

TEST_F(VerifyTritonConstraintsTest, TooManyBlocksConstraintIsEnforced) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

max_computation {
  param_0 = f32[] parameter(0)
  param_1 = f32[] parameter(1)
  ROOT maximum = f32[] maximum(param_0, param_1)
}

fused_computation {
  param_0 = f32[65536,65536] parameter(0)
  ROOT log = f32[65536,65536] log(param_0)
}

ENTRY entry_computation {
  param_0 = f32[65536,65536] parameter(0)
  ROOT fusion = f32[65536,65536] fusion(param_0), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));

  // This tiling will require (65536 * 65536) / (128 * 128) = 262144 blocks.
  EXPECT_OK(CheckTiling(module.get(), {128, 128}));
  // This would require to run 65536 * 65536 = 4294967296 blocks that is larger
  // than the hardware limit of 2^32 - 1.
  EXPECT_THAT(CheckTiling(module.get(), {1, 1}),
              StatusIs(_, HasSubstr("exceeds the device grid")));
}

TEST_F(VerifyTritonConstraintsTest, FusionHasValidTileSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  param_0 = f32[36] parameter(0)
  abs = f32[36] abs(param_0)
  ROOT reshape = f32[6,6] reshape(abs)
}

ENTRY entry_computation {
  param_0 = f32[36] parameter(0)
  ROOT fusion = f32[6,6] fusion(param_0), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  // (1,3) is a theoretically valid tiling for this fusion, but it does not pass
  // the triton specific condition that all tile sizes are either powers of 2,
  // or equal to the dimension size.
  EXPECT_THAT(CheckTiling(module.get(), {1, 3}),
              StatusIs(_, HasSubstr("neither a power of 2 nor equal")));
  // However if we capture the last dimension fully, it should be valid.
  EXPECT_OK(CheckTiling(module.get(), {1, 6}));
  // Also powers of 2 are valid.
  EXPECT_OK(CheckTiling(module.get(), {2, 1}));
  EXPECT_OK(CheckTiling(module.get(), {1, 8}));
  EXPECT_OK(CheckTiling(module.get(), {1, 4}));
}

TEST_F(VerifyTritonConstraintsTest, VariadicReduceRootHasValidTileSizes) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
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
  p0 = f32[6,32] parameter(0)
  p1 = f32[6,32] parameter(1)
  zero = f32[] constant(0)
  ROOT reduce = (f32[6], f32[6]) reduce(p0, p1, zero, zero), dimensions={1},
    to_apply=add
}

ENTRY entry_computation {
  p0 = f32[6,32] parameter(0)
  p1 = f32[6,32] parameter(1)
  ROOT fusion = (f32[6], f32[6]) fusion(p0, p1), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));

  EXPECT_OK(CheckTiling(module.get(), {2, 32}));
  EXPECT_OK(CheckTiling(module.get(), {6, 32}));
  EXPECT_THAT(CheckTiling(module.get(), {3, 32}),
              StatusIs(_, HasSubstr("neither a power of 2 nor equal")));
}

TEST_F(VerifyTritonConstraintsTest, MultiOutputFusionHasPowerOfTwoTileSizes) {
  GTEST_SKIP() << "Arbitrary multi-output fusions are currently not supported "
                  "in TilingSpace (b/502910372).";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[] parameter(0)
  p1 = f32[] parameter(1)
  ROOT add = f32[] add(p0, p1)
}

fused_computation {
  param_0 = f32[36] parameter(0)
  abs = f32[36] abs(param_0)
  reshape = f32[3,12] reshape(abs)
  zero = f32[] constant(0)
  reduce = f32[3] reduce(reshape, zero), to_apply=add, dimensions={1}
  ROOT tuple = (f32[3], f32[36]) tuple(reduce, abs)
}

ENTRY entry_computation {
  param_0 = f32[36] parameter(0)
  ROOT fusion = (f32[3], f32[36]) fusion(param_0), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
})hlo"));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_unsupported_enable_triton_multi_output_fusion(true);
  // (1,) is a theoretically valid tiling for this multi-output fusion, but the
  // propagated tile size of (1,12) for the extra output does not pass the
  // condition that all tile sizes are powers of 2. This can result in different
  // paddings for the different roots being used, which can cause problems if
  // buffers are shared.
  EXPECT_THAT(CheckTiling(module.get(), {1, 12, 12}),
              StatusIs(_, HasSubstr("neither a power of 2 nor equal")));
}

TEST_F(VerifyTritonConstraintsTest,
       VerifyTritonConstraintsUsesScheduleNumPidsAcrossGridLimit) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  p0 = f32[64,64] parameter(0)
  ROOT neg = f32[64,64] negate(p0)
}

ENTRY entry_computation {
  p0 = f32[64,64] parameter(0)
  ROOT fusion = f32[64,64] fusion(p0), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));

  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(
          module->entry_computation()->root_instruction());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> tiling_space,
                       TilingSpace::Create(*fusion_adaptor, &mlir_context_));
  // 16 total tiles: num_pids == 16 at num_tiles_per_pid=1, 8 at 2.
  ASSERT_OK(tiling_space->AssignTileSizes({16, 16}));
  ASSERT_OK_AND_ASSIGN(
      TiledHloComputation tiled_comp,
      TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));
  tiled_comp.Simplify();
  tiled_comp.SortInstructionsPostOrder();

  device_description_.set_block_dim_limit_x(8);
  Decision single_tile_decision = VerifyTritonConstraints(
      tiled_comp, device_description_, /*num_tiles_per_pid=*/1);
  EXPECT_TRUE(single_tile_decision.IsForbidden());
  EXPECT_THAT(single_tile_decision.Explain(),
              HasSubstr("exceeds the device grid X limit"));

  Decision allowed_decision = VerifyTritonConstraints(
      tiled_comp, device_description_, /*num_tiles_per_pid=*/2);
  EXPECT_TRUE(allowed_decision.IsAllowed()) << allowed_decision.Explain();

  device_description_.set_block_dim_limit_x(7);
  Decision over_limit_decision = VerifyTritonConstraints(
      tiled_comp, device_description_, /*num_tiles_per_pid=*/2);
  EXPECT_TRUE(over_limit_decision.IsForbidden());
  EXPECT_THAT(over_limit_decision.Explain(),
              HasSubstr("exceeds the device grid X limit"));

  Decision zero_tiles_per_pid_decision = VerifyTritonConstraints(
      tiled_comp, device_description_, /*num_tiles_per_pid=*/0);
  EXPECT_TRUE(zero_tiles_per_pid_decision.IsForbidden());
  EXPECT_THAT(zero_tiles_per_pid_decision.Explain(),
              HasSubstr("num_tiles_per_pid"));

  Decision zero_pids_schedule_decision =
      VerifyTritonConstraints(tiled_comp, Schedule{}, device_description_);
  EXPECT_TRUE(zero_pids_schedule_decision.IsForbidden());
  EXPECT_THAT(zero_pids_schedule_decision.Explain(),
              HasSubstr("must be positive"));
}

TEST_F(VerifyTritonConstraintsTest,
       VerifyTritonConstraintsScanExcludesSequentialIterationsFromGridLimit) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

add {
  p0 = f32[16] parameter(0)
  p1 = f32[16] parameter(1)
  a = f32[16] add(p0, p1)
  ROOT t = (f32[16], f32[16]) tuple(a, a)
}

fused_computation {
  p0 = f32[16,64] parameter(0)
  init = f32[16] parameter(1)
  scan = (f32[16,64], f32[16]) scan(p0, init), dimensions={1},
    num_carries=1, is_associative=true, to_apply=add
  ROOT gte = f32[16,64] get-tuple-element(scan), index=0
}

ENTRY entry_computation {
  p0 = f32[16,64] parameter(0)
  init = f32[16] parameter(1)
  ROOT fusion = f32[16,64] fusion(p0, init), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));

  // Parallel dim 0 (size 16, tile 4) gives num_pids = 4; sequential scan dim 1
  // (size 64, tile 16) runs 4 loop iterations per program (4 * 4 = 16).
  device_description_.set_block_dim_limit_x(4);
  EXPECT_OK(CheckTiling(module.get(), {4, 16}));

  device_description_.set_block_dim_limit_x(3);
  EXPECT_THAT(CheckTiling(module.get(), {4, 16}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds the device grid X limit")));
}

TEST_F(VerifyTritonConstraintsTest,
       VerifyTritonConstraintsDotAnchorWithEpilogue) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  lhs = f32[64,512] parameter(0)
  rhs = f32[512,64] parameter(1)
  dot = f32[64,64] dot(lhs, rhs),
    lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT slice = f32[32,64] slice(dot), slice={[0:32], [0:64]}
}

ENTRY entry_computation {
  lhs = f32[64,512] parameter(0)
  rhs = f32[512,64] parameter(1)
  ROOT fusion = f32[32,64] fusion(lhs, rhs), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));

  HloInstruction* fusion = module->entry_computation()->root_instruction();
  const HloInstruction* slice = fusion->fused_expression_root();
  const HloInstruction* dot = slice->operand(0);
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);

  auto make_space = [&]() {
    auto space = std::make_unique<TilingSpace>(&mlir_context_);
    space->AppendDimension(dot, /*dim_position=*/0, /*dim_size=*/64,
                           TilingSpace::DimensionSemantics::kParallel);
    space->AppendDimension(dot, /*dim_position=*/1, /*dim_size=*/64,
                           TilingSpace::DimensionSemantics::kParallel);
    space->AppendDimension(dot, /*dim_position=*/2, /*dim_size=*/512,
                           TilingSpace::DimensionSemantics::kSequential);
    const int64_t num_dims = space->num_dimensions();
    space->AppendRootTile(OpTile(
        *space,
        {GetDefaultDimTile(TiledDimId(0),
                           CreateSymbolExpr(0, num_dims, &mlir_context_), 32),
         GetDefaultDimTile(TiledDimId(1),
                           CreateSymbolExpr(1, num_dims, &mlir_context_),
                           64)}));
    return space;
  };

  // dot[64,64] with [16,16] tiles needs 16 programs even though slice[32,64]
  // has only 8 tiles.
  device_description_.set_block_dim_limit_x(12);
  EXPECT_THAT(CheckTiling(*fusion_adaptor, make_space(), {16, 16, 64}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds the device grid X limit")));

  device_description_.set_block_dim_limit_x(16);
  EXPECT_OK(CheckTiling(*fusion_adaptor, make_space(), {16, 16, 64}));

  // Non-power-of-2 derived root tile [24, 16] (12 programs <= 16).
  EXPECT_THAT(CheckTiling(*fusion_adaptor, make_space(), {24, 16, 64}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("neither a power of 2 nor equal")));

  // Contracting tile 512 exceeds kMaxMMADimSize (256).
  EXPECT_THAT(CheckTiling(*fusion_adaptor, make_space(), {16, 16, 512}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds the maximum MMA dimension size")));
}

TEST_F(VerifyTritonConstraintsTest,
       VerifyTritonConstraintsHeterogeneousMultiOutputRootsOrderIndependent) {
  for (bool reverse_roots : {false, true}) {
    SCOPED_TRACE(reverse_roots ? "reversed roots" : "forward roots");
    std::string hlo = absl::Substitute(
        R"hlo(
HloModule m

add {
  lhs = f32[] parameter(0)
  rhs = f32[] parameter(1)
  ROOT add = f32[] add(lhs, rhs)
}

fused_computation {
  p0 = f32[64,32] parameter(0)
  abs = f32[64,32] abs(p0)
  zero = f32[] constant(0)
  row_sum = f32[64] reduce(abs, zero), dimensions={1}, to_apply=add
  col_sum = f32[32] reduce(abs, zero), dimensions={0}, to_apply=add
  ROOT tuple = $0 tuple($1)
}

ENTRY entry_computation {
  p0 = f32[64,32] parameter(0)
  ROOT fusion = $0 fusion(p0), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo",
        reverse_roots ? "(f32[32], f32[64])" : "(f32[64], f32[32])",
        reverse_roots ? "col_sum, row_sum" : "row_sum, col_sum");

    ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    HloInstruction* fusion = module->entry_computation()->root_instruction();
    const HloInstruction* tuple = fusion->fused_expression_root();
    const HloInstruction* row_sum =
        reverse_roots ? tuple->operand(1) : tuple->operand(0);
    const HloInstruction* col_sum =
        reverse_roots ? tuple->operand(0) : tuple->operand(1);
    const HloInstruction* abs_inst = row_sum->operand(0);
    std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
        HloFusionAdaptor::ForInstruction(fusion);

    auto make_space = [&]() {
      auto space = std::make_unique<TilingSpace>(&mlir_context_);
      space->AppendDimension(abs_inst, /*dim_position=*/0, /*dim_size=*/64,
                             TilingSpace::DimensionSemantics::kParallel);
      space->AppendDimension(abs_inst, /*dim_position=*/1, /*dim_size=*/32,
                             TilingSpace::DimensionSemantics::kParallel);
      space->AppendDimension(row_sum, /*dim_position=*/1, /*dim_size=*/32,
                             TilingSpace::DimensionSemantics::kSequential);
      space->AppendDimension(col_sum, /*dim_position=*/1, /*dim_size=*/64,
                             TilingSpace::DimensionSemantics::kSequential);
      const int64_t num_dims = space->num_dimensions();
      OpTile row_tile(*space,
                      {GetDefaultDimTile(
                          TiledDimId(0),
                          CreateSymbolExpr(0, num_dims, &mlir_context_), 64)});
      OpTile col_tile(*space,
                      {GetDefaultDimTile(
                          TiledDimId(1),
                          CreateSymbolExpr(1, num_dims, &mlir_context_), 32)});
      if (reverse_roots) {
        space->AppendRootTile(std::move(col_tile));
        space->AppendRootTile(std::move(row_tile));
      } else {
        space->AppendRootTile(std::move(row_tile));
        space->AppendRootTile(std::move(col_tile));
      }
      return space;
    };

    // abs[64,32] with [16,16] tiles needs 8 programs, while row_sum has 4 tiles
    // and col_sum has 2 tiles.
    device_description_.set_block_dim_limit_x(6);
    EXPECT_THAT(CheckTiling(*fusion_adaptor, make_space(), {16, 16, 32, 64}),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("exceeds the device grid X limit")));

    device_description_.set_block_dim_limit_x(8);
    EXPECT_OK(CheckTiling(*fusion_adaptor, make_space(), {16, 16, 32, 64}));

    // Non-power-of-2 derived tile [24] on col_sum (8 programs <= 8).
    EXPECT_THAT(CheckTiling(*fusion_adaptor, make_space(), {16, 24, 32, 64}),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("neither a power of 2 nor equal")));
  }
}

TEST_F(VerifyTritonConstraintsTest,
       VerifyTritonConstraintsVariadicCollectiveUsesZippedSchedule) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  p0 = f32[1,40] parameter(0)
  p1 = f32[1,16] parameter(1)
  ag = (f32[3,40], f32[3,16]) all-gather(p0, p1),
    replica_groups={{0,1,2}}, dimensions={0}
  gte0 = f32[3,40] get-tuple-element(ag), index=0
  gte1 = f32[3,16] get-tuple-element(ag), index=1
  ROOT tuple = (f32[3,40], f32[3,16]) tuple(gte0, gte1)
}

ENTRY entry_computation {
  p0 = f32[1,40] parameter(0)
  p1 = f32[1,16] parameter(1)
  ROOT fusion = (f32[3,40], f32[3,16]) fusion(p0, p1), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));

  // 3 peers * max(5, 2) = 15 zipped tiles; with num_tiles_per_pid = 2,
  // num_pids = CeilOfRatio(15, 2) = 8.
  device_description_.set_block_dim_limit_x(8);
  EXPECT_OK(CheckTiling(module.get(), {1, 8, 1, 8}, /*num_tiles_per_pid=*/2));

  device_description_.set_block_dim_limit_x(7);
  EXPECT_THAT(CheckTiling(module.get(), {1, 8, 1, 8}, /*num_tiles_per_pid=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("exceeds the device grid X limit")));
}

class VerifySubsetOfTritonConstraintsTest
    : public HloHardwareIndependentTestBase {
 protected:
  mlir::MLIRContext mlir_context_;
  se::DeviceDescription device_description_ =
      TestGpuDeviceInfo::RTXA6000DeviceInfo();
};

TEST_F(VerifySubsetOfTritonConstraintsTest, ValidTilingPasses) {
  auto space = std::make_unique<TilingSpace>();
  space->AppendDimension(nullptr, 0, 1024,
                         TilingSpace::DimensionSemantics::kParallel);

  Decision decision =
      VerifySubsetOfTritonConstraints({64}, *space, device_description_);
  EXPECT_TRUE(decision.IsAllowed());
}

TEST_F(VerifySubsetOfTritonConstraintsTest, RejectsExcessiveElements) {
  auto space = std::make_unique<TilingSpace>();
  space->AppendDimension(nullptr, 0, 1024,
                         TilingSpace::DimensionSemantics::kParallel);
  space->AppendDimension(nullptr, 1, 2048,
                         TilingSpace::DimensionSemantics::kParallel);

  // Cumulative product 1024 * 2048 = 2097152 exceeds 1048576 elements:
  Decision decision = VerifySubsetOfTritonConstraints({1024, 2048}, *space,
                                                      device_description_);
  EXPECT_TRUE(decision.IsForbidden());
  EXPECT_THAT(decision.Explain(),
              HasSubstr("Padded tile size product exceeds the maximum number "
                        "of elements of a Triton tensor"));
}

TEST_F(VerifySubsetOfTritonConstraintsTest, RejectsDotTileExceedingMMALimit) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY e {
      p0 = f32[16,512] parameter(0)
      p1 = f32[512,16] parameter(1)
      ROOT dot = f32[16,16] dot(p0, p1),
          lhs_contracting_dims={1}, rhs_contracting_dims={0}
    }
  )"));
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(
      module->entry_computation()->root_instruction());
  ASSERT_OK_AND_ASSIGN(auto space,
                       TilingSpace::Create(*fusion_adaptor, &mlir_context_));

  // Tile sizes [16, 16, 512] has contracting tile 512 > 256 (MMA limit).
  Decision invalid_decision = VerifySubsetOfTritonConstraints(
      {16, 16, 512}, *space, device_description_);
  EXPECT_TRUE(invalid_decision.IsForbidden());
  EXPECT_THAT(invalid_decision.Explain(),
              HasSubstr("exceeds the maximum MMA dimension size"));

  // Contracting tile 256 (<= 256) passes.
  Decision valid_decision = VerifySubsetOfTritonConstraints(
      {16, 16, 256}, *space, device_description_);
  EXPECT_TRUE(valid_decision.IsAllowed()) << valid_decision.Explain();
}

TEST_F(VerifySubsetOfTritonConstraintsTest, MultiOutputFusionEvaluatedPerRoot) {
  auto space = std::make_unique<TilingSpace>();
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
    HloModule m
    ENTRY e {
      p0 = f32[1000000] parameter(0)
      root0 = f32[1000000] exponential(p0)
      root1 = f32[1000000] negate(p0)
      ROOT tuple = (f32[1000000], f32[1000000]) tuple(root0, root1)
    }
  )"));
  const HloInstruction* root0 =
      module->entry_computation()->root_instruction()->operand(0);
  const HloInstruction* root1 =
      module->entry_computation()->root_instruction()->operand(1);

  space->AppendDimension(root0, 0, 1000000,
                         TilingSpace::DimensionSemantics::kParallel);
  space->AppendDimension(root1, 0, 1000000,
                         TilingSpace::DimensionSemantics::kParallel);

  Decision decision = VerifySubsetOfTritonConstraints(
      {1000000, 1000000}, *space, device_description_);
  EXPECT_TRUE(decision.IsAllowed()) << decision.Explain();
}

TEST_F(VerifySubsetOfTritonConstraintsTest, HandlesReplicaDimensions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    HloModule m
    add {
      lhs = f32[] parameter(0)
      rhs = f32[] parameter(1)
      ROOT add = f32[] add(lhs, rhs)
    }
    f {
      p0 = f32[32,512] parameter(0)
      p1 = f32[512,16] parameter(1)
      dot = f32[32,16] dot(p0, p1),
        lhs_contracting_dims={1}, rhs_contracting_dims={0}
      ROOT rs = f32[8,16] reduce-scatter(dot),
        replica_groups={{0,1,2,3}}, dimensions={0}, to_apply=add
    }
    ENTRY e {
      p0 = f32[32,512] parameter(0)
      p1 = f32[512,16] parameter(1)
      ROOT fusion = f32[8,16] fusion(p0, p1), kind=kCustom, calls=f
    }
  )"));
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(
          module->entry_computation()->root_instruction());
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TilingSpace> space,
                       TilingSpace::Create(*fusion_adaptor, &mlir_context_));
  ASSERT_EQ(space->num_dimensions(), 4);

  // Dimensions are [kParallel(8), kParallel(16), kReplica(4),
  // kSequential(512)]. `GetCandidateTilings` omits `kReplica` dimensions, so
  // `padded_tile_sizes` has length 3 rather than `space->num_dimensions()` (4),
  // and the contracting dimension of `dot` is indexed past `kReplica`.
  Decision valid_decision = VerifySubsetOfTritonConstraints(
      {8, 16, 128}, *space, device_description_);
  EXPECT_TRUE(valid_decision.IsAllowed()) << valid_decision.Explain();

  Decision mma_limit_decision = VerifySubsetOfTritonConstraints(
      {8, 16, 512}, *space, device_description_);
  EXPECT_TRUE(mma_limit_decision.IsForbidden());
  EXPECT_THAT(mma_limit_decision.Explain(),
              HasSubstr("exceeds the maximum MMA dimension size"));

  Decision elements_limit_decision = VerifySubsetOfTritonConstraints(
      {2048, 2048, 128}, *space, device_description_);
  EXPECT_TRUE(elements_limit_decision.IsForbidden());
  EXPECT_THAT(elements_limit_decision.Explain(),
              HasSubstr("Padded tile size product exceeds the maximum number "
                        "of elements of a Triton tensor"));
}

TEST_F(VerifySubsetOfTritonConstraintsTest,
       VerifySubsetOfTritonConstraintsNonAnchorDotOwner) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"hlo(
HloModule m

fused_computation {
  lhs = f32[32,256,512] parameter(0)
  rhs = f32[32,512,256] parameter(1)
  dot = f32[32,256,256] dot(lhs, rhs),
    lhs_batch_dims={0}, lhs_contracting_dims={2},
    rhs_batch_dims={0}, rhs_contracting_dims={1}
  ROOT slice = f32[16,256,256] slice(dot), slice={[0:16], [0:256], [0:256]}
}

ENTRY entry_computation {
  lhs = f32[32,256,512] parameter(0)
  rhs = f32[32,512,256] parameter(1)
  ROOT fusion = f32[16,256,256] fusion(lhs, rhs), kind=kCustom,
    calls=fused_computation,
    backend_config={"fusion_backend_config":{"kind":"__triton"}}
}
)hlo"));

  const HloInstruction* slice =
      module->entry_computation()->root_instruction()->fused_expression_root();
  const HloInstruction* dot = slice->operand(0);

  auto space = std::make_unique<TilingSpace>(&mlir_context_);
  space->AppendDimension(dot, /*dim_position=*/0, /*dim_size=*/32,
                         TilingSpace::DimensionSemantics::kParallel);
  space->AppendDimension(dot, /*dim_position=*/1, /*dim_size=*/256,
                         TilingSpace::DimensionSemantics::kParallel);
  space->AppendDimension(dot, /*dim_position=*/2, /*dim_size=*/256,
                         TilingSpace::DimensionSemantics::kParallel);
  space->AppendDimension(dot, /*dim_position=*/3, /*dim_size=*/512,
                         TilingSpace::DimensionSemantics::kSequential);

  Decision valid_decision = VerifySubsetOfTritonConstraints(
      {1, 64, 64, 128}, *space, device_description_);
  EXPECT_TRUE(valid_decision.IsAllowed()) << valid_decision.Explain();

  Decision mma_limit_decision = VerifySubsetOfTritonConstraints(
      {1, 64, 64, 512}, *space, device_description_);
  EXPECT_TRUE(mma_limit_decision.IsForbidden());
  EXPECT_THAT(mma_limit_decision.Explain(),
              HasSubstr("exceeds the maximum MMA dimension size"));

  Decision elements_limit_decision = VerifySubsetOfTritonConstraints(
      {32, 256, 256, 64}, *space, device_description_);
  EXPECT_TRUE(elements_limit_decision.IsForbidden());
  EXPECT_THAT(elements_limit_decision.Explain(),
              HasSubstr("Padded tile size product exceeds the maximum number "
                        "of elements of a Triton tensor"));
}

}  // namespace
}  // namespace gpu
}  // namespace xla
