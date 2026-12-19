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
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LogicalResult.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/xtile_dialect.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"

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
  SymbolicExpr count_expr =
      tc.count_kind == CountKind::kZero  ? CreateSymbolicConstant(0, &ctx)
      : tc.count_kind == CountKind::kOne ? CreateSymbolicConstant(1, &ctx)
                                         : CreateDimExpr(0, &ctx) + 1;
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

}  // namespace
}  // namespace xla::xtile
