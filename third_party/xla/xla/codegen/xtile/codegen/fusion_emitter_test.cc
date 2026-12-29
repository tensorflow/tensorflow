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

#include "xla/codegen/xtile/codegen/fusion_emitter.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LogicalResult.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/xtile_dialect.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/analysis/tiling/scheduling.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/hlo/utils/hlo_traversal.h"

namespace xla::xtile {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

enum class CountKind { kZero, kOne, kDynamic };
enum class LoopKind { kNone, kIf, kFor };

struct TileLoopCase {
  std::string name;
  CountKind count_kind;
  int32_t max_count;
  LoopKind loop_kind;
  bool has_apply_indexing;
  bool fail_body = false;
};

class EmitTileLoopTest : public ::testing::TestWithParam<TileLoopCase> {};

TEST_P(EmitTileLoopTest, DispatchesAndRestoresInsertionPoint) {
  const TileLoopCase& tc = GetParam();
  mlir::MLIRContext ctx;
  ctx.loadDialect<mlir::arith::ArithDialect, mlir::scf::SCFDialect,
                  xla::XlaDialect, xtile::XTileDialect>();
  RegisterSymbolicExprStorage(&ctx);
  auto mod = mlir::parseSourceString<mlir::ModuleOp>(
      "xtile.entry_func @f(%pid: index) { xtile.return }", &ctx);
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<xtile::EntryFuncOp>().begin();
  mlir::Block& entry = fn.front();
  mlir::ImplicitLocOpBuilder b(fn.getLoc(), &entry, entry.begin());
  constexpr int64_t kNumPids = 4;
  SymbolicExprContext* sym_ctx = GetSymbolicExprContext(&ctx);
  SymbolicExpr count_expr =
      tc.count_kind == CountKind::kZero  ? CreateSymbolicConstant(0, sym_ctx)
      : tc.count_kind == CountKind::kOne ? CreateSymbolicConstant(1, sym_ctx)
                                         : CreateDimExpr(0, sym_ctx) + 1;
  mlir::Value seen_tile;
  absl::Status status = EmitTileLoop(
      b, fn.getProgramId(), kNumPids, count_expr, tc.max_count,
      [&](mlir::Value tile_in_block) -> absl::Status {
        seen_tile = tile_in_block;
        b.setInsertionPointToEnd(&entry);
        return tc.fail_body ? absl::InvalidArgumentError("body failed")
                            : absl::OkStatus();
      });
  EXPECT_EQ(b.getInsertionBlock(), &entry);
  EXPECT_EQ(b.getInsertionPoint(), entry.getTerminator()->getIterator());
  if (tc.fail_body) {
    EXPECT_THAT(status, StatusIs(absl::StatusCode::kInvalidArgument,
                                 HasSubstr("body failed")));
    return;
  }
  ASSERT_OK(status);
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*mod)));
  EXPECT_EQ(!fn.getOps<mlir::scf::IfOp>().empty(),
            tc.loop_kind == LoopKind::kIf);
  auto fors = fn.getOps<mlir::scf::ForOp>();
  EXPECT_EQ(!fors.empty(), tc.loop_kind == LoopKind::kFor);
  auto indexings = fn.getOps<xla::ApplyIndexingOp>();
  EXPECT_EQ(!indexings.empty(), tc.has_apply_indexing);
  if (tc.has_apply_indexing) {
    EXPECT_EQ((*indexings.begin()).getIndexingMap().GetDimVar(0).bounds,
              (Interval{0, kNumPids - 1}));
  }
  if (tc.loop_kind == LoopKind::kFor) {
    EXPECT_EQ(seen_tile, (*fors.begin()).getInductionVar());
  } else {
    EXPECT_EQ(mlir::getConstantIntValue(seen_tile), 0);
  }
}

INSTANTIATE_TEST_SUITE_P(
    EmitTileLoopTests, EmitTileLoopTest,
    testing::ValuesIn<TileLoopCase>({
        {"NoLoop", CountKind::kOne, 1, LoopKind::kNone, false},
        {"IfConstantZero", CountKind::kZero, 1, LoopKind::kIf, false},
        {"IfDynamic", CountKind::kDynamic, 1, LoopKind::kIf, true},
        {"ForLoop", CountKind::kDynamic, 3, LoopKind::kFor, true},
        {"BodyError", CountKind::kDynamic, 3, LoopKind::kFor, true, true},
    }),
    [](const auto& info) { return info.param.name; });

constexpr absl::string_view kFourBufferEntryFunc = R"mlir(
  xtile.entry_func @f(%in0: memref<4xf32>, %in1: memref<4xf32>,
                      %out0: memref<4xf32>, %out1: memref<4xf32>,
                      %pid: index) {
    xtile.return
  }
)mlir";

mlir::OwningOpRef<mlir::ModuleOp> ParseFourBufferEntryFunc(
    mlir::MLIRContext& ctx) {
  ctx.loadDialect<xtile::XTileDialect>();
  return mlir::parseSourceString<mlir::ModuleOp>(kFourBufferEntryFunc, &ctx);
}

struct KernelBuffersGetCase {
  std::string name;
  BufferKind kind;
  int64_t index;
  int64_t expected_arg_pos;
};

class KernelBuffersGetTest
    : public ::testing::TestWithParam<KernelBuffersGetCase> {};

TEST_P(KernelBuffersGetTest, ReturnsExpectedEntryArg) {
  const KernelBuffersGetCase& tc = GetParam();
  mlir::MLIRContext ctx;
  mlir::OwningOpRef<mlir::ModuleOp> mod = ParseFourBufferEntryFunc(ctx);
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<xtile::EntryFuncOp>().begin();
  constexpr int64_t kNumInputs = 2;
  KernelBuffers buffers(fn, kNumInputs);
  EXPECT_EQ(buffers.num_outputs(), 2);
  EXPECT_EQ(buffers.Get(tc.kind, tc.index),
            fn.getInputOutputBuffers()[tc.expected_arg_pos]);
}

INSTANTIATE_TEST_SUITE_P(KernelBuffersGetTests, KernelBuffersGetTest,
                         testing::ValuesIn<KernelBuffersGetCase>({
                             {.name = "Input0",
                              .kind = BufferKind::kInput,
                              .index = 0,
                              .expected_arg_pos = 0},
                             {.name = "Input1",
                              .kind = BufferKind::kInput,
                              .index = 1,
                              .expected_arg_pos = 1},
                             {.name = "Output0",
                              .kind = BufferKind::kOutput,
                              .index = 0,
                              .expected_arg_pos = 2},
                             {.name = "Output1",
                              .kind = BufferKind::kOutput,
                              .index = 1,
                              .expected_arg_pos = 3},
                         }),
                         [](const auto& info) { return info.param.name; });

TEST(KernelBuffersDeathTest, RejectsInvalidArgsAndIndices) {
  mlir::MLIRContext ctx;
  mlir::OwningOpRef<mlir::ModuleOp> mod = ParseFourBufferEntryFunc(ctx);
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<xtile::EntryFuncOp>().begin();
  constexpr int64_t kNumInputs = 2;
  KernelBuffers buffers(fn, kNumInputs);
  EXPECT_DEATH(buffers.Get(BufferKind::kInput, kNumInputs),
               HasSubstr("index < static_cast<int64_t>(buffers.size())"));
  EXPECT_DEATH(buffers.Get(BufferKind::kOutput, 2),
               HasSubstr("index < static_cast<int64_t>(buffers.size())"));
  EXPECT_DEATH(buffers.Get(BufferKind::kInput, -1), HasSubstr("index >= 0"));
  EXPECT_DEATH(KernelBuffers(fn, 5), HasSubstr("num_inputs exceeds"));
  EXPECT_DEATH(KernelBuffers(xtile::EntryFuncOp{}, 0),
               HasSubstr("non-null entry function"));
}

class ApplyGroupSizeProgramIdRemappingTest
    : public HloHardwareIndependentTestBase {
 protected:
  struct PreparedFusion {
    std::unique_ptr<VerifiedHloModule> module;
    const HloFusionInstruction* fusion;
    std::unique_ptr<HloFusionAdaptor> fusion_adaptor;
    TiledHloComputation tiled_computation;
    Schedule schedule;
  };

  absl::StatusOr<PreparedFusion> PrepareRaggedDotFusion(
      absl::string_view hlo_text, SymbolicExprContext* symbolic_expr_context) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                     ParseAndReturnVerifiedModule(hlo_text));
    const auto* fusion = xla::Cast<HloFusionInstruction>(
        module->entry_computation()->root_instruction());
    std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
        HloFusionAdaptor::ForInstruction(fusion);
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<TilingSpace> tiling_space,
        TilingSpace::Create(*fusion_adaptor, symbolic_expr_context));
    ABSL_RETURN_IF_ERROR(tiling_space->AssignTileSizes({32, 32, 1, 32}));
    ABSL_ASSIGN_OR_RETURN(
        TiledHloComputation tiled_computation,
        TiledHloComputation::Tile(*fusion_adaptor, std::move(tiling_space)));
    tiled_computation.Simplify();
    ABSL_ASSIGN_OR_RETURN(Schedule schedule,
                     GetSchedule(tiled_computation, /*num_tiles_per_pid=*/1));
    return PreparedFusion{std::move(module), fusion, std::move(fusion_adaptor),
                          std::move(tiled_computation), std::move(schedule)};
  }
};

TEST_F(ApplyGroupSizeProgramIdRemappingTest,
       UsesExplicitGroupSizeInsteadOfBackendConfig) {
  mlir::MLIRContext ctx;
  ctx.loadDialect<mlir::arith::ArithDialect, xtile::XTileDialect>();
  RegisterSymbolicExprStorage(&ctx);
  SymbolicExprContext* symbolic_expr_context = GetSymbolicExprContext(&ctx);

  auto mod = mlir::parseSourceString<mlir::ModuleOp>(
      "xtile.entry_func @f(%pid: index) { xtile.return }", &ctx);
  ASSERT_TRUE(mod);
  auto fn = *mod->getOps<xtile::EntryFuncOp>().begin();
  mlir::Block& entry = fn.front();
  mlir::ImplicitLocOpBuilder b(fn.getLoc(), &entry, entry.begin());

  // Even when the fusion's backend_config sets group_size > 1, passing
  // group_size == 1 leaves program_id unchanged.
  constexpr absl::string_view kWithBackendConfigHlo = R"hlo(
fusion_body {
  lhs = f32[480,256] parameter(0)
  rhs = f32[4,256,96] parameter(1)
  gs = s32[4] parameter(2)
  ROOT rd = f32[480,96] ragged-dot(lhs, rhs, gs),
    lhs_contracting_dims={1}, rhs_contracting_dims={1},
    lhs_ragged_dims={0}, rhs_group_dims={0}
}
ENTRY main {
  p0 = f32[480,256] parameter(0)
  p1 = f32[4,256,96] parameter(1)
  p2 = s32[4] parameter(2)
  ROOT fusion = f32[480,96] fusion(p0, p1, p2), kind=kCustom, calls=fusion_body,
    backend_config={"fusion_backend_config":{"kind":"__triton",
      "block_level_fusion_config":{"output_tiles":[{"sizes":["32","32"]}],
      "sequential_tile_sizes":["1","32"],"num_warps":"4","num_ctas":1,
      "num_stages":1,"group_size":4}}}
}
)hlo";
  ASSERT_OK_AND_ASSIGN(
      PreparedFusion with_backend_config,
      PrepareRaggedDotFusion(kWithBackendConfigHlo, symbolic_expr_context));
  mlir::Value unchanged = ApplyGroupSizeProgramIdRemapping(
      b, *with_backend_config.fusion, with_backend_config.tiled_computation,
      with_backend_config.schedule, fn.getProgramId(), /*group_size=*/1);
  EXPECT_EQ(unchanged, fn.getProgramId());

  // Even without a backend_config on the fusion, passing group_size > 1
  // remaps program_id.
  constexpr absl::string_view kWithoutBackendConfigHlo = R"hlo(
fusion_body {
  lhs = f32[480,256] parameter(0)
  rhs = f32[4,256,96] parameter(1)
  gs = s32[4] parameter(2)
  ROOT rd = f32[480,96] ragged-dot(lhs, rhs, gs),
    lhs_contracting_dims={1}, rhs_contracting_dims={1},
    lhs_ragged_dims={0}, rhs_group_dims={0}
}
ENTRY main {
  p0 = f32[480,256] parameter(0)
  p1 = f32[4,256,96] parameter(1)
  p2 = s32[4] parameter(2)
  ROOT fusion = f32[480,96] fusion(p0, p1, p2), kind=kCustom, calls=fusion_body
}
)hlo";
  ASSERT_OK_AND_ASSIGN(
      PreparedFusion without_backend_config,
      PrepareRaggedDotFusion(kWithoutBackendConfigHlo, symbolic_expr_context));
  mlir::Value remapped = ApplyGroupSizeProgramIdRemapping(
      b, *without_backend_config.fusion,
      without_backend_config.tiled_computation, without_backend_config.schedule,
      fn.getProgramId(), /*group_size=*/2);
  EXPECT_NE(remapped, fn.getProgramId());
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*mod)));
  auto cast_op = remapped.getDefiningOp<mlir::arith::IndexCastOp>();
  ASSERT_TRUE(cast_op);
  auto range_attr = cast_op->getAttrOfType<mlir::ArrayAttr>("xla.range");
  ASSERT_TRUE(range_attr);
  EXPECT_EQ(range_attr, b.getIndexArrayAttr({0, 44}));
}

}  // namespace
}  // namespace xla::xtile
