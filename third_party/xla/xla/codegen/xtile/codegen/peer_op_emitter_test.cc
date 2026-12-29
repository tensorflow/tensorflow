/* Copyright 2026 The OpenXLA Authors. All Rights Reserved.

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

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/codegen/peer_ops_emitter.h"
#include "xla/codegen/xtile/ir/xtile_attrs.h"
#include "xla/codegen/xtile/ir/xtile_dialect.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::xtile {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;

enum InputValue { kAbsent, kIndex, kEpoch };

Shape Dim0OuterShape(absl::Span<const int64_t> dims) {
  return ShapeUtil::MakeShape(F32, dims);
}
Shape Dim0InnerShape(absl::Span<const int64_t> dims) {
  return ShapeUtil::MakeShapeWithDenseLayout(F32, dims, {0, 1, 2});
}
Shape PackedS4Shape(absl::Span<const int64_t> dims) {
  Shape s = ShapeUtil::MakeShape(S4, dims);
  s.mutable_layout()->set_element_size_in_bits(4);
  return s;
}

// Example: Dim0OuterTwoCopies on f32[3,5,7] checks {2, 1} -> offset 70.
//  - Builds one EntryFuncOp with index_ and epoch_ SSA values.
//  - InputValue picks nullopt/null (kAbsent), index_, or epoch_.
class PeerScratchOffsetTestBase : public ::testing::Test {
 protected:
  void SetUp() override {
    ctx_.loadDialect<mlir::arith::ArithDialect, xla::XlaDialect,
                     xtile::XTileDialect>();
    RegisterSymbolicExprStorage(&ctx_);
    mod_ = mlir::parseSourceString<mlir::ModuleOp>(
        "xtile.entry_func @f(%sig: memref<2xi64>, %r: index, %pid: index) "
        "attributes {has_rank, has_signal_buffer} { xtile.return }",
        &ctx_);
    ASSERT_TRUE(mod_);
    auto fn = *mod_->getOps<xtile::EntryFuncOp>().begin();
    b_.emplace(fn.getLoc(), &fn.front(), fn.front().begin());
    index_ = fn.getRank();
    mlir::Value c2 = mlir::arith::ConstantIndexOp::create(*b_, 2);
    epoch_ = mlir::arith::AddIOp::create(
        *b_, fn.getArgument(fn.getNumArguments() - 1), c2);
  }

  mlir::Value Get(InputValue in) const {
    return in == kIndex ? index_ : (in == kEpoch ? epoch_ : mlir::Value{});
  }

  std::vector<mlir::Value> GetAll(absl::Span<const InputValue> inputs) const {
    std::vector<mlir::Value> out;
    for (InputValue in : inputs) {
      out.push_back(Get(in));
    }
    return out;
  }

  absl::StatusOr<mlir::Value> Compute(const Shape& shape, InputValue index,
                                      InputValue epoch) {
    std::optional<mlir::Value> epoch_opt =
        epoch == kAbsent ? std::nullopt : std::optional(Get(epoch));
    return ComputePeerScratchOffset(*b_, {shape, Get(index), epoch_opt, 256});
  }

  int64_t Eval(mlir::Value offset, llvm::ArrayRef<int64_t> values) {
    SymbolicExprContext* symbolic_expr_context = GetSymbolicExprContext(&ctx_);
    llvm::SmallVector<SymbolicExpr> dims;
    for (int64_t v : values) {
      dims.push_back(CreateSymbolicConstant(v, symbolic_expr_context));
    }
    return offset.getDefiningOp<xla::ApplyIndexingOp>()
        .getIndexingMap()
        .Evaluate(dims, {})[0];
  }

 private:
  mlir::MLIRContext ctx_;
  mlir::OwningOpRef<mlir::ModuleOp> mod_;
  std::optional<mlir::ImplicitLocOpBuilder> b_;
  mlir::Value index_, epoch_;
};

struct OffsetCase {
  std::string name;
  Shape shape;
  InputValue index, epoch;
  std::vector<InputValue> operands;
  std::vector<std::pair<std::vector<int64_t>, int64_t>> points;
};

struct ErrorCase {
  std::string name;
  Shape shape;
  InputValue index, epoch;
  std::string error;
};

class PeerScratchOffsetTest : public PeerScratchOffsetTestBase,
                              public ::testing::WithParamInterface<OffsetCase> {
};
class PeerScratchOffsetErrorTest
    : public PeerScratchOffsetTestBase,
      public ::testing::WithParamInterface<ErrorCase> {};

TEST_P(PeerScratchOffsetTest, ComputesPeerScratchOffset) {
  const OffsetCase& c = GetParam();
  ASSERT_OK_AND_ASSIGN(mlir::Value offset, Compute(c.shape, c.index, c.epoch));
  if (c.operands.empty()) {
    EXPECT_FALSE(offset);
    return;
  }
  auto apply = offset.getDefiningOp<xla::ApplyIndexingOp>();
  ASSERT_TRUE(apply);
  EXPECT_THAT(llvm::to_vector(apply.getOperands()),
              ElementsAreArray(GetAll(c.operands)));
  for (const auto& [inputs, want] : c.points) {
    EXPECT_EQ(Eval(offset, inputs), want);
  }
}

TEST_P(PeerScratchOffsetErrorTest, RejectsInvalidInput) {
  const ErrorCase& c = GetParam();
  EXPECT_THAT(Compute(c.shape, c.index, c.epoch),
              StatusIs(absl::StatusCode::kInternal, HasSubstr(c.error)));
}

// 3*5*7 = 105 floats (35/block); 420B rounded to 256B = 128 floats/copy.
INSTANTIATE_TEST_SUITE_P(PeerScratchOffset, PeerScratchOffsetTest,
                         ::testing::Values(OffsetCase{"Dim0OuterTwoCopies",
                                                      Dim0OuterShape({3, 5, 7}),
                                                      kIndex,
                                                      kEpoch,
                                                      {kIndex, kEpoch},
                                                      {{{2, 1}, 70},
                                                       {{2, 2}, 198},
                                                       {{0, 3}, 0},
                                                       {{1, 2}, 163}}},
                                           OffsetCase{"Dim0InnerTwoCopies",
                                                      Dim0InnerShape({3, 5, 7}),
                                                      kAbsent,
                                                      kEpoch,
                                                      {kEpoch},
                                                      {{{2}, 128}}},
                                           OffsetCase{"Dim0OuterOneCopy",
                                                      Dim0OuterShape({3, 5, 7}),
                                                      kIndex,
                                                      kAbsent,
                                                      {kIndex},
                                                      {{{2}, 70}}},
                                           OffsetCase{"Dim0InnerOneCopyIsNull",
                                                      Dim0InnerShape({3, 5, 7}),
                                                      kAbsent,
                                                      kAbsent,
                                                      {},
                                                      {}},
                                           OffsetCase{"OneGpuOneCopyIsNull",
                                                      Dim0OuterShape({1, 5, 7}),
                                                      kIndex,
                                                      kAbsent,
                                                      {},
                                                      {}}),
                         [](const auto& info) { return info.param.name; });

INSTANTIATE_TEST_SUITE_P(
    PeerScratchOffsetErrors, PeerScratchOffsetErrorTest,
    ::testing::Values(ErrorCase{"PackedS4", PackedS4Shape({2, 8}), kIndex,
                                kAbsent, "Sub-byte"},
                      ErrorCase{"Dim0OuterNoIndex", Dim0OuterShape({3, 5, 7}),
                                kAbsent, kAbsent, "block_index"}),
    [](const auto& info) { return info.param.name; });

absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> ParseModule(
    mlir::MLIRContext& ctx, absl::string_view ir) {
  ctx.loadDialect<mlir::arith::ArithDialect, mlir::memref::MemRefDialect,
                  xla::XlaDialect, xtile::XTileDialect>();
  RegisterSymbolicExprStorage(&ctx);
  auto mod = mlir::parseSourceString<mlir::ModuleOp>(ir, &ctx);
  if (!mod) {
    return absl::InternalError("Failed to parse MLIR");
  }
  return mod;
}

enum SourceKind { kPreSame, kPreDef, kTable, kFlat };

struct EmitCase {
  std::string name;
  bool dim0_major, with_epoch;
  SourceKind source;
  int64_t slot;
  bool with_dyn;
};

void RunEmitCase(bool send, const EmitCase& c) {
  mlir::MLIRContext ctx;
  ASSERT_OK_AND_ASSIGN(
      auto mod,
      ParseModule(ctx,
                  "xtile.entry_func @f(%pre: memref<2x8xf32>, "
                  "%pre_minor: memref<2x8xf32, #xtile.layout<[0, 1]>>, "
                  "%scr0: memref<4xi64>, %scr1: memref<2xi64>, "
                  "%sig: memref<2xi64>, %r: index, %pid: index) "
                  "attributes {has_rank, has_signal_buffer, "
                  "num_scratch_buffers = 2 : i32} { xtile.return }"));
  auto fn = *mod->getOps<xtile::EntryFuncOp>().begin();
  mlir::ImplicitLocOpBuilder b(fn.getLoc(), &fn.front(), fn.front().begin());
  const Shape shape =
      c.dim0_major ? ShapeUtil::MakeShape(F32, {2, 8})
                   : ShapeUtil::MakeShapeWithDenseLayout(F32, {2, 8}, {0, 1});
  auto tile_ty = mlir::RankedTensorType::get({1, 4}, b.getF32Type());
  auto val = mlir::cast<TensorValue>(
      mlir::arith::ConstantOp::create(
          b, mlir::DenseElementsAttr::get(tile_ty, 0.0f))
          .getResult());
  mlir::Value rank = fn.getRank();
  mlir::Value pid = fn.getArgument(fn.getNumArguments() - 1);
  auto add_pid = [&](int64_t k) {
    return mlir::arith::AddIOp::create(
        b, pid, mlir::arith::ConstantIndexOp::create(b, k));
  };
  mlir::Value peer = add_pid(1), col = add_pid(2), dyn = add_pid(3),
              epoch = add_pid(4);
  mlir::Value coords[] = {peer, col};
  const int64_t strides[] = {1, 1};
  ScratchSource src =
      c.source == kPreSame  ? ScratchSource{PreloadedScratch{fn.getArgument(1)}}
      : c.source == kPreDef ? ScratchSource{PreloadedScratch{fn.getArgument(0)}}
      : c.source == kTable
          ? ScratchSource{ScratchTable{c.slot}}
          : ScratchSource{FlatScratchTable{
                c.slot, c.with_dyn ? std::optional(dyn) : std::nullopt}};
  PeerTile tile{shape,
                tile_ty,
                coords,
                strides,
                c.with_epoch ? std::optional(epoch) : std::nullopt,
                256};
  mlir::Value memref;
  mlir::ValueRange op_offsets;
  if (send) {
    ASSERT_OK(EmitPeerSend(b, fn, tile, src, val));
    auto ins = *fn.getOps<xtile::InsertTileOp>().begin();
    memref = ins.getDestination();
    op_offsets = ins.getOffsets();
  } else {
    ASSERT_OK_AND_ASSIGN(TensorValue res, EmitPeerReceive(b, fn, tile, src));
    auto ext = res.getDefiningOp<xtile::ExtractTileOp>();
    ASSERT_TRUE(ext);
    memref = ext.getSource();
    op_offsets = ext.getOffsets();
  }
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*mod)));
  mlir::Value expected_rep = send ? peer : rank;
  mlir::Value expected_blk = send ? rank : peer;
  if (c.dim0_major) {
    EXPECT_EQ(mlir::getConstantIntValue(op_offsets[0]), 0);
  } else {
    EXPECT_EQ(op_offsets[0], expected_blk);
  }
  EXPECT_EQ(op_offsets[1], col);

  const bool dyn_off = c.dim0_major || c.with_epoch;
  llvm::SmallVector<mlir::Value, 2> expected_apply_operands;
  if (c.dim0_major) {
    expected_apply_operands.push_back(expected_blk);
  }
  if (c.with_epoch) {
    expected_apply_operands.push_back(epoch);
  }
  if (c.source == kPreSame && !dyn_off) {
    EXPECT_EQ(memref, fn.getArgument(1));
    return;
  }
  if (c.source == kPreSame || c.source == kPreDef) {
    auto cast = memref.getDefiningOp<mlir::memref::ReinterpretCastOp>();
    ASSERT_TRUE(cast);
    auto cast_ty = mlir::cast<mlir::MemRefType>(cast.getType());
    EXPECT_THAT(cast_ty.getShape(), ElementsAre(c.dim0_major ? 1 : 2, 8));
    EXPECT_EQ(cast_ty.getElementType(), b.getF32Type());
    auto strided = mlir::dyn_cast<mlir::StridedLayoutAttr>(cast_ty.getLayout());
    ASSERT_TRUE(strided);
    EXPECT_THAT(strided.getStrides(),
                ElementsAreArray(c.dim0_major ? std::array<int64_t, 2>{8, 1}
                                              : std::array<int64_t, 2>{1, 2}));
    if (dyn_off) {
      EXPECT_TRUE(mlir::ShapedType::isDynamic(strided.getOffset()));
      auto cast_off =
          llvm::dyn_cast_if_present<mlir::Value>(cast.getMixedOffsets()[0]);
      ASSERT_TRUE(cast_off);
      auto apply = cast_off.getDefiningOp<xla::ApplyIndexingOp>();
      ASSERT_TRUE(apply);
      EXPECT_THAT(llvm::to_vector(apply.getOperands()),
                  ElementsAreArray(expected_apply_operands));
    } else {
      EXPECT_EQ(mlir::getConstantIntValue(cast.getMixedOffsets()[0]), 0);
    }
    return;
  }
  auto sel = memref.getDefiningOp<xtile::SelectBufferOp>();
  ASSERT_TRUE(sel);
  EXPECT_EQ(sel.getSource(),
            fn.getScratchBuffers()[c.source == kTable ? c.slot : 0]);
  auto sel_ty = mlir::cast<mlir::MemRefType>(sel.getResult().getType());
  EXPECT_THAT(sel_ty.getShape(), ElementsAre(c.dim0_major ? 1 : 2, 8));
  if (dyn_off) {
    auto apply = sel.getOffset().getDefiningOp<xla::ApplyIndexingOp>();
    ASSERT_TRUE(apply);
    EXPECT_THAT(llvm::to_vector(apply.getOperands()),
                ElementsAreArray(expected_apply_operands));
  } else {
    EXPECT_FALSE(sel.getOffset());
  }
  if (c.source == kTable) {
    EXPECT_EQ(sel.getReplicaId(), expected_rep);
    if (!c.dim0_major) {
      auto layout = mlir::dyn_cast<xtile::LayoutAttr>(sel_ty.getLayout());
      ASSERT_TRUE(layout);
      EXPECT_THAT(layout.getMinorToMajor().asArrayRef(), ElementsAre(0, 1));
    }
    return;
  }
  auto add = sel.getReplicaId().getDefiningOp<mlir::arith::AddIOp>();
  ASSERT_TRUE(add);
  EXPECT_EQ(add.getLhs(), expected_rep);
  auto mul = add.getRhs().getDefiningOp<mlir::arith::MulIOp>();
  ASSERT_TRUE(mul);
  EXPECT_EQ(mlir::getConstantIntValue(mul.getRhs()), 2);
  if (!c.with_dyn) {
    EXPECT_EQ(mlir::getConstantIntValue(mul.getLhs()), c.slot);
  } else if (c.slot == 0) {
    EXPECT_EQ(mul.getLhs(), dyn);
  } else {
    auto slot_add = mul.getLhs().getDefiningOp<mlir::arith::AddIOp>();
    ASSERT_TRUE(slot_add);
    EXPECT_EQ(mlir::getConstantIntValue(slot_add.getLhs()), c.slot);
    EXPECT_EQ(slot_add.getRhs(), dyn);
  }
}

class PeerOpSendTest : public ::testing::TestWithParam<EmitCase> {};
TEST_P(PeerOpSendTest, EmitsInsertTile) { RunEmitCase(true, GetParam()); }

class PeerOpReceiveTest : public ::testing::TestWithParam<EmitCase> {};
TEST_P(PeerOpReceiveTest, EmitsExtractTile) { RunEmitCase(false, GetParam()); }

INSTANTIATE_TEST_SUITE_P(
    PeerOpSend, PeerOpSendTest,
    ::testing::Values(
        EmitCase{"PreloadedMajorEpoch", true, true, kPreDef, 0, false},
        EmitCase{"TableMajor", true, false, kTable, 0, false},
        EmitCase{"TableMajorSlot1", true, false, kTable, 1, false},
        EmitCase{"TableMinor", false, false, kTable, 0, false},
        EmitCase{"FlatMajorSlot1", true, false, kFlat, 1, false}),
    [](const auto& info) { return info.param.name; });

INSTANTIATE_TEST_SUITE_P(
    PeerOpReceive, PeerOpReceiveTest,
    ::testing::Values(
        EmitCase{"PreloadedMinorEpoch", false, true, kPreSame, 0, false},
        EmitCase{"PreloadedMinorNoCast", false, false, kPreSame, 0, false},
        EmitCase{"PreloadedMinorStaticCast", false, false, kPreDef, 0, false},
        EmitCase{"TableMinor", false, false, kTable, 0, false},
        EmitCase{"FlatMajorSlot1Dyn", true, false, kFlat, 1, true},
        EmitCase{"FlatMinorSlot0Dyn", false, false, kFlat, 0, true}),
    [](const auto& info) { return info.param.name; });

struct VerifyErrorCase {
  std::string name;
  absl::string_view fn_ir;
  bool empty_shape;
  int8_t tile_rank, tile_dim0, offs, strides;
  std::string err;
};

class PeerOpVerifyErrorTest : public ::testing::TestWithParam<VerifyErrorCase> {
};

TEST_P(PeerOpVerifyErrorTest, RejectsInvalidRequest) {
  const VerifyErrorCase& c = GetParam();
  mlir::MLIRContext ctx;
  ASSERT_OK_AND_ASSIGN(auto mod, ParseModule(ctx, c.fn_ir));
  auto fn = *mod->getOps<xtile::EntryFuncOp>().begin();
  mlir::ImplicitLocOpBuilder b(fn.getLoc(), &fn.front(), fn.front().begin());
  mlir::Value idx = mlir::arith::ConstantIndexOp::create(b, 1);
  llvm::SmallVector<mlir::Value, 2> offs(c.offs, idx);
  llvm::SmallVector<int64_t, 2> strides(c.strides, 1);
  const Shape shape =
      c.empty_shape ? Dim0OuterShape({}) : Dim0OuterShape({2, 8});
  const int64_t t_dims[] = {c.tile_dim0, 4};
  auto tile_ty = mlir::RankedTensorType::get(
      llvm::ArrayRef(t_dims).take_front(c.tile_rank), b.getF32Type());
  PeerTile tile{shape, tile_ty, offs, strides, std::nullopt, 256};
  EXPECT_THAT(EmitPeerReceive(b, fn, tile, ScratchTable{0}),
              StatusIs(absl::StatusCode::kInternal, HasSubstr(c.err)));
}

constexpr absl::string_view k4 =
    "xtile.entry_func @f(%s: memref<4xi64>, %sig: memref<2xi64>, %r: index, "
    "%p: index) attributes {has_rank, has_signal_buffer, "
    "num_scratch_buffers = 1 : i32} { xtile.return }";
constexpr absl::string_view kNR =
    "xtile.entry_func @f(%p: index) { xtile.return }";
constexpr absl::string_view kBS =
    "xtile.entry_func @f(%s: memref<4xi64>, %sig: memref<4xi64>, %r: index, "
    "%p: index) attributes {has_rank, has_signal_buffer, "
    "num_scratch_buffers = 1 : i32} { xtile.return }";

INSTANTIATE_TEST_SUITE_P(
    PeerOpVerifyErrors, PeerOpVerifyErrorTest,
    ::testing::ValuesIn(std::vector<VerifyErrorCase>{
        {"NoRank", kNR, false, 2, 1, 2, 2, "has_rank"},
        {"BadShape", k4, true, 2, 1, 2, 2, "static array"},
        {"BadTileRank", k4, false, 1, 1, 2, 2, "buffer rank"},
        {"BadTileDim0", k4, false, 2, 2, 2, 2, "1 GPU"},
        {"BadTileOffsets", k4, false, 2, 1, 1, 2, "offsets"},
        {"BadTileStrides", k4, false, 2, 1, 2, 1, "strides"},
        {"BadSignalSize", kBS, false, 2, 1, 2, 2, "signal"},
    }),
    [](const auto& info) { return info.param.name; });
}  // namespace
}  // namespace xla::xtile
