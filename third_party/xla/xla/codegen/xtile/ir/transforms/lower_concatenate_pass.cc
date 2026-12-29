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

#include <complex>
#include <cstdint>
#include <limits>
#include <memory>  // IWYU pragma: keep
#include <numeric>
#include <optional>
#include <utility>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/IR/ArithAttributes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"  // IWYU pragma: keep
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/transforms/passes.h"  // IWYU pragma: keep
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/analysis/indexing/indexing_map.h"
#include "xla/hlo/analysis/indexing/symbolic_expr.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing/symbolic_map.h"
#include "xla/hlo/analysis/interval.h"

namespace xla::xtile {

#define GEN_PASS_DEF_LOWERCONCATENATEPASS
#include "xla/codegen/xtile/ir/transforms/passes.h.inc"

namespace {

using ::mlir::ArrayRef;
using ::mlir::ImplicitLocOpBuilder;
using ::mlir::PatternRewriter;
using ::mlir::RankedTensorType;
using ::mlir::Region;
using ::mlir::Type;
using ::mlir::Value;

bool HasNestedConcatenate(ConcatenateOp concatenate) {
  return llvm::any_of(concatenate.getBranches(), [](Region& branch) {
    return branch
        .walk([](ConcatenateOp) { return mlir::WalkResult::interrupt(); })
        .wasInterrupted();
  });
}

// Moves the operations of `branch` to the insertion point of `b` and returns
// the value that the branch yields.
Value InlineBranch(PatternRewriter& rewriter, ImplicitLocOpBuilder& b,
                   Region& branch) {
  mlir::Block& source = branch.front();
  auto yield = mlir::cast<YieldOp>(source.getTerminator());
  Value yielded = yield.getResults().front();
  rewriter.eraseOp(yield);
  rewriter.inlineBlockBefore(&source, b.getInsertionBlock(),
                             b.getInsertionPoint());
  return yielded;
}

Value CreateZeroTile(ImplicitLocOpBuilder& b, RankedTensorType result_type) {
  Type element_type = result_type.getElementType();
  return mlir::isa<mlir::ComplexType>(element_type)
             ? CreateConst(b, element_type, std::complex<double>(0.0, 0.0),
                           result_type.getShape())
             : CreateConst(b, element_type, 0, result_type.getShape());
}

int64_t NormalizeMod(int64_t value, int64_t modulus) {
  int64_t rem = value % modulus;
  return rem < 0 ? rem + modulus : rem;
}

// Returns true if any tile of `concatenate` can straddle an internal operand
// boundary. Returns false only when it is statically provable that no tile
// contains elements from two distinct operands.
bool CanTileCrossBoundary(ConcatenateOp concatenate,
                          const std::optional<Interval>& offset_range) {
  RankedTensorType result_type = concatenate.getResult().getType();
  const int64_t tile_size = result_type.getDimSize(concatenate.getDimension());
  const int64_t stride = concatenate.getStride();
  ArrayRef<int64_t> operand_sizes = concatenate.getOperandSizes();
  if (tile_size <= 1 || operand_sizes.size() <= 1) {
    return false;
  }
  if (tile_size > std::numeric_limits<int64_t>::max() / stride) {
    return true;
  }
  const int64_t tile_span = tile_size * stride;
  const int64_t last_delta = (tile_size - 1) * stride;
  const bool has_range = offset_range.has_value() && offset_range->IsFeasible();

  llvm::SmallVector<int64_t> reachable_boundaries;
  int64_t boundary = 0;
  for (int64_t operand_size : llvm::drop_end(operand_sizes)) {
    boundary += operand_size;
    // A tile at `o` straddles `boundary` iff `o in [boundary - last_delta,
    // boundary - 1]`.
    if (has_range && (offset_range->upper < boundary - last_delta ||
                      offset_range->lower >= boundary)) {
      continue;
    }
    reachable_boundaries.push_back(boundary);
  }
  if (reachable_boundaries.empty()) {
    return false;
  }

  Value offset = concatenate.getOffset();
  auto apply_indexing = offset.getDefiningOp<ApplyIndexingOp>();
  if (!apply_indexing) {
    return true;
  }
  unsigned result_index = mlir::cast<mlir::OpResult>(offset).getResultNumber();
  SymbolicMap map = apply_indexing.getIndexingMap().GetSymbolicMap();
  SymbolicExpr expr = map.GetResult(result_index);
  llvm::SmallVector<int64_t> zero_dims(map.GetNumDims(), 0);
  llvm::SmallVector<int64_t> zero_syms(map.GetNumSymbols(), 0);
  std::optional<int64_t> base_offset =
      SafeEvaluateSymbolicExpr(expr, zero_dims, zero_syms);
  if (!base_offset.has_value() ||
      *base_offset == std::numeric_limits<int64_t>::min()) {
    return true;
  }
  SymbolicExprContext* ctx = expr.GetSymbolicExprContext();
  SymbolicExpr relative =
      (expr - CreateSymbolicConstant(*base_offset, ctx)).Canonicalize();
  if (!relative.IsMultipleOf(tile_span)) {
    return true;
  }
  const int64_t base_mod = NormalizeMod(*base_offset, tile_span);
  return llvm::any_of(reachable_boundaries, [&](int64_t b) {
    return NormalizeMod(b, tile_span) != base_mod;
  });
}

// Returns `i32` if all intermediate mask values fit in `i32`, and `i64`
// otherwise.
Type GetMaskComparisonType(ImplicitLocOpBuilder& b, int64_t concat_size,
                           int64_t last_delta,
                           const std::optional<Interval>& offset_range) {
  if (!offset_range.has_value() || !offset_range->IsFeasible()) {
    return b.getI64Type();
  }
  constexpr Interval kI32Range{std::numeric_limits<int32_t>::min(),
                               std::numeric_limits<int32_t>::max()};
  Interval concat_range{0, concat_size};
  Interval scaled_iota_range{0, last_delta};
  if (kI32Range.Contains(concat_range) && kI32Range.Contains(*offset_range) &&
      kI32Range.Contains(concat_range - *offset_range) &&
      kI32Range.Contains(scaled_iota_range)) {
    return b.getI32Type();
  }
  return b.getI64Type();
}

// Replaces `concatenate` with nested `scf.if` ops, one per operand boundary,
// that evaluate the branch of the operand that contains the tile offset.
// `scf.index_switch` is not an option because Triton does not support it.
void LowerToNestedIfs(ConcatenateOp concatenate, PatternRewriter& rewriter,
                      const std::optional<Interval>& offset_range) {
  ImplicitLocOpBuilder b(concatenate.getLoc(), rewriter);
  Value offset = concatenate.getOffset();
  RankedTensorType result_type = concatenate.getResult().getType();
  ArrayRef<int64_t> operand_sizes = concatenate.getOperandSizes();
  const int64_t num_branches = operand_sizes.size();
  const int64_t concat_size =
      std::accumulate(operand_sizes.begin(), operand_sizes.end(), int64_t{0});

  // The last branch needs no guard when the offset is known to stay within the
  // concatenation.
  const bool can_exceed_upper_bound = !offset_range.has_value() ||
                                      !offset_range->IsFeasible() ||
                                      offset_range->upper >= concat_size;

  // The lowered value of `concatenate`. Every `scf.if` but the outermost one is
  // nested in the else block of the previous one and yields to it.
  Value result;
  auto yield_or_set_result = [&](Value value) {
    if (result) {
      mlir::scf::YieldOp::create(b, value);
    } else {
      result = value;
    }
  };

  int64_t limit = 0;
  for (auto [i, branch] : llvm::enumerate(concatenate.getBranches())) {
    const bool is_last = static_cast<int64_t>(i) == num_branches - 1;
    if (is_last && !can_exceed_upper_bound) {
      yield_or_set_result(InlineBranch(rewriter, b, branch));
      break;
    }
    limit += operand_sizes[i];
    Value cond =
        mlir::arith::CmpIOp::create(b, mlir::arith::CmpIPredicate::slt, offset,
                                    CreateConst(b, b.getIndexType(), limit));
    auto if_op = mlir::scf::IfOp::create(b, mlir::TypeRange(result_type), cond,
                                         /*withElseRegion=*/true);
    yield_or_set_result(if_op.getResult(0));

    b.setInsertionPointToStart(if_op.thenBlock());
    mlir::scf::YieldOp::create(b, InlineBranch(rewriter, b, branch));
    b.setInsertionPointToStart(if_op.elseBlock());
  }
  if (can_exceed_upper_bound) {
    mlir::scf::YieldOp::create(b, CreateZeroTile(b, result_type));
  }

  rewriter.replaceOp(concatenate, result);
}

// Builds a 1D lane mask selecting elements in `[start, end)` for a branch, or
// returns a null `TensorValue` when every lane is statically guaranteed to lie
// in range.
TensorValue BuildBranchMask(ImplicitLocOpBuilder& b, Value offset_int,
                            TensorValue scaled_iota, int64_t start, int64_t end,
                            int64_t last_delta,
                            const std::optional<Interval>& offset_range) {
  Type int_type = offset_int.getType();
  const int64_t tile_size = scaled_iota.getType().getDimSize(0);
  const bool has_range = offset_range.has_value() && offset_range->IsFeasible();
  auto emit_bound_cmp = [&](int64_t bound,
                            mlir::arith::CmpIPredicate predicate) {
    Value threshold = mlir::arith::SubIOp::create(
        b, CreateConst(b, int_type, bound), offset_int);
    return mlir::cast<TensorValue>(
        mlir::arith::CmpIOp::create(b, predicate, scaled_iota,
                                    Splat(b, threshold, {tile_size}))
            .getResult());
  };

  TensorValue mask_1d;
  if (!has_range || offset_range->lower < start) {
    mask_1d = emit_bound_cmp(start, mlir::arith::CmpIPredicate::sge);
  }
  if (!has_range || offset_range->upper >= end - last_delta) {
    TensorValue high_mask =
        emit_bound_cmp(end, mlir::arith::CmpIPredicate::slt);
    mask_1d = mask_1d ? mlir::cast<TensorValue>(
                            mlir::arith::AndIOp::create(b, mask_1d, high_mask)
                                .getResult())
                      : high_mask;
  }
  return mask_1d;
}

// Replaces `concatenate` with a sequence of guarded `scf.if` ops, one per
// potentially overlapping branch, and selects each branch's in-range lanes into
// the accumulated tile.
void LowerToGuardedSelects(ConcatenateOp concatenate, PatternRewriter& rewriter,
                           const std::optional<Interval>& offset_range) {
  ImplicitLocOpBuilder b(concatenate.getLoc(), rewriter);
  Value offset = concatenate.getOffset();
  RankedTensorType result_type = concatenate.getResult().getType();
  ArrayRef<int64_t> result_shape = result_type.getShape();
  const int64_t dimension = concatenate.getDimension();
  const int64_t tile_size = result_shape[dimension];
  const int64_t stride = concatenate.getStride();
  const int64_t last_delta = (tile_size - 1) * stride;
  ArrayRef<int64_t> operand_sizes = concatenate.getOperandSizes();
  const int64_t concat_size =
      std::accumulate(operand_sizes.begin(), operand_sizes.end(), int64_t{0});
  const bool has_range = offset_range.has_value() && offset_range->IsFeasible();

  // Emit index arithmetic before the loop so it dominates every branch guard.
  Type int_type =
      GetMaskComparisonType(b, concat_size, last_delta, offset_range);
  Value offset_int = Cast(b, offset, int_type);
  // LowerIotaToMakeRange only supports i32, so create an i32 iota and widen.
  TensorValue iota_i32 = mlir::cast<TensorValue>(
      mlir::stablehlo::IotaOp::create(
          b, RankedTensorType::get({tile_size}, b.getI32Type()),
          /*iota_dimension=*/0)
          .getResult());
  TensorValue scaled_iota =
      mlir::cast<TensorValue>(Cast(b, iota_i32, int_type));
  if (stride != 1) {
    scaled_iota = mlir::cast<TensorValue>(
        mlir::arith::MulIOp::create(
            b, scaled_iota, CreateConst(b, int_type, stride, {tile_size}))
            .getResult());
  }

  Value acc = CreateZeroTile(b, result_type);
  int64_t start = 0;
  for (auto [i, branch] : llvm::enumerate(concatenate.getBranches())) {
    const int64_t operand_size = operand_sizes[i];
    const int64_t end = start + operand_size;
    if (operand_size == 0) {
      continue;
    }
    const int64_t min_overlap_offset = start - last_delta;
    if (has_range && (offset_range->upper < min_overlap_offset ||
                      offset_range->lower >= end)) {
      start = end;
      continue;
    }

    Value overlap;
    if (!has_range || offset_range->lower < min_overlap_offset) {
      overlap = mlir::arith::CmpIOp::create(
          b, mlir::arith::CmpIPredicate::sge, offset,
          CreateConst(b, b.getIndexType(), min_overlap_offset));
    }
    if (!has_range || offset_range->upper >= end) {
      Value high_ok = mlir::arith::CmpIOp::create(
          b, mlir::arith::CmpIPredicate::slt, offset,
          CreateConst(b, b.getIndexType(), end));
      overlap =
          overlap ? mlir::arith::AndIOp::create(b, overlap, high_ok).getResult()
                  : high_ok;
    }

    auto emit_branch_update = [&]() -> Value {
      Value branch_val = InlineBranch(rewriter, b, branch);
      TensorValue mask_1d = BuildBranchMask(b, offset_int, scaled_iota, start,
                                            end, last_delta, offset_range);
      if (!mask_1d) {
        return branch_val;
      }
      TensorValue mask =
          result_shape.size() > 1
              ? BroadcastInDims(b, mask_1d, result_shape, {dimension})
              : mask_1d;
      return mlir::arith::SelectOp::create(b, mask, branch_val, acc)
          .getResult();
    };

    if (overlap) {
      auto if_op = mlir::scf::IfOp::create(b, mlir::TypeRange(result_type),
                                           overlap, /*withElseRegion=*/true);
      b.setInsertionPointToStart(if_op.thenBlock());
      mlir::scf::YieldOp::create(b, emit_branch_update());
      b.setInsertionPointToStart(if_op.elseBlock());
      mlir::scf::YieldOp::create(b, acc);
      b.setInsertionPointAfter(if_op);
      acc = if_op.getResult(0);
    } else {
      acc = emit_branch_update();
    }
    start = end;
  }

  rewriter.replaceOp(concatenate, acc);
}

mlir::LogicalResult LowerConcatenate(ConcatenateOp concatenate,
                                     PatternRewriter& rewriter) {
  if (HasNestedConcatenate(concatenate)) {
    return rewriter.notifyMatchFailure(concatenate,
                                       "contains a nested xtile.concatenate");
  }
  std::optional<Interval> offset_range = GetRange(concatenate.getOffset());
  if (CanTileCrossBoundary(concatenate, offset_range)) {
    LowerToGuardedSelects(concatenate, rewriter, offset_range);
  } else {
    LowerToNestedIfs(concatenate, rewriter, offset_range);
  }
  return mlir::success();
}

struct LowerConcatenatePass
    : public impl::LowerConcatenatePassBase<LowerConcatenatePass> {
  void runOnOperation() override {
    mlir::RewritePatternSet patterns(&getContext());
    patterns.add(LowerConcatenate);
    if (mlir::failed(
            mlir::applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace xla::xtile
