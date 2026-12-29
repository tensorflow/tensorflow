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
#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "absl/base/optimization.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/LogicalResult.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/emitters/transforms/passes.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"

namespace xla {
namespace emitters {

#define GEN_PASS_DEF_SIMPLIFYAFFINEPASS
#include "xla/codegen/emitters/transforms/passes.h.inc"

namespace {

using mlir::AffineExpr;
using mlir::AffineExprKind;
using mlir::AffineMap;
using mlir::ImplicitLocOpBuilder;
using mlir::LogicalResult;
using mlir::MLIRContext;
using mlir::ModuleOp;
using mlir::OpRewritePattern;
using mlir::PatternRewriter;
using mlir::SmallVector;
using mlir::Value;
using mlir::ValueRange;
using mlir::affine::AffineApplyOp;

namespace arith = mlir::arith;

AffineExpr SymbolicExprToAffineExpr(SymbolicExpr symbolic_expr, int num_dims,
                                    MLIRContext* context) {
  if (!symbolic_expr) {
    return AffineExpr();
  }
  AffineExpr lhs, rhs;
  if (symbolic_expr.GetLHS() && symbolic_expr.GetRHS()) {
    lhs = SymbolicExprToAffineExpr(symbolic_expr.GetLHS(), num_dims, context);
    rhs = SymbolicExprToAffineExpr(symbolic_expr.GetRHS(), num_dims, context);
    if (!lhs || !rhs) {
      return AffineExpr();
    }
  }

  switch (symbolic_expr.GetType()) {
    case SymbolicExprType::kConstant:
      return mlir::getAffineConstantExpr(symbolic_expr.GetValue(), context);
    case SymbolicExprType::kVariable:
      if (IsDimension(symbolic_expr, num_dims)) {
        return mlir::getAffineDimExpr(
            GetDimensionIndex(symbolic_expr, num_dims), context);
      }
      return mlir::getAffineSymbolExpr(GetSymbolIndex(symbolic_expr, num_dims),
                                       context);
    case SymbolicExprType::kAdd:
      return lhs + rhs;
    case SymbolicExprType::kMul:
      return lhs * rhs;
    case SymbolicExprType::kFloorDiv:
      return mlir::getAffineBinaryOpExpr(AffineExprKind::FloorDiv, lhs, rhs);
    case SymbolicExprType::kCeilDiv:
      return mlir::getAffineBinaryOpExpr(AffineExprKind::CeilDiv, lhs, rhs);
    case SymbolicExprType::kMod:
      return mlir::getAffineBinaryOpExpr(AffineExprKind::Mod, lhs, rhs);
    default:
      // kMax and kMin are not supported in mlir::AffineExpr.
      return AffineExpr();
  }
}

SymbolicExpr AffineExprToSymbolicExpr(AffineExpr affine_expr) {
  if (!affine_expr) {
    return SymbolicExpr();
  }
  SymbolicExprContext* context =
      GetSymbolicExprContext(affine_expr.getContext());
  switch (affine_expr.getKind()) {
    case AffineExprKind::Constant:
      return CreateSymbolicConstant(
          mlir::cast<mlir::AffineConstantExpr>(affine_expr).getValue(),
          context);
    case AffineExprKind::DimId:
      return CreateDimExpr(
          mlir::cast<mlir::AffineDimExpr>(affine_expr).getPosition(), context);
    case AffineExprKind::SymbolId:
      return CreateSymbolExpr(
          mlir::cast<mlir::AffineSymbolExpr>(affine_expr).getPosition(),
          context);
    case AffineExprKind::Add: {
      auto bin_op = mlir::cast<mlir::AffineBinaryOpExpr>(affine_expr);
      return AffineExprToSymbolicExpr(bin_op.getLHS()) +
             AffineExprToSymbolicExpr(bin_op.getRHS());
    }
    case AffineExprKind::Mul: {
      auto bin_op = mlir::cast<mlir::AffineBinaryOpExpr>(affine_expr);
      return AffineExprToSymbolicExpr(bin_op.getLHS()) *
             AffineExprToSymbolicExpr(bin_op.getRHS());
    }
    case AffineExprKind::FloorDiv: {
      auto bin_op = mlir::cast<mlir::AffineBinaryOpExpr>(affine_expr);
      return AffineExprToSymbolicExpr(bin_op.getLHS())
          .floorDiv(AffineExprToSymbolicExpr(bin_op.getRHS()));
    }
    case AffineExprKind::CeilDiv: {
      auto bin_op = mlir::cast<mlir::AffineBinaryOpExpr>(affine_expr);
      return AffineExprToSymbolicExpr(bin_op.getLHS())
          .ceilDiv(AffineExprToSymbolicExpr(bin_op.getRHS()));
    }
    case AffineExprKind::Mod: {
      auto bin_op = mlir::cast<mlir::AffineBinaryOpExpr>(affine_expr);
      return AffineExprToSymbolicExpr(bin_op.getLHS()) %
             AffineExprToSymbolicExpr(bin_op.getRHS());
    }
  }
}

SymbolicMap AffineMapToSymbolicMap(const AffineMap& affine_map) {
  if (!affine_map) {
    return SymbolicMap();
  }
  SmallVector<SymbolicExpr> results;
  results.reserve(affine_map.getNumResults());
  for (AffineExpr expr : affine_map.getResults()) {
    results.push_back(AffineExprToSymbolicExpr(expr));
  }
  return SymbolicMap::Get(GetSymbolicExprContext(affine_map.getContext()),
                          affine_map.getNumDims(), affine_map.getNumSymbols(),
                          results);
}

AffineMap SymbolicMapToAffineMap(SymbolicMap symbolic_map,
                                 MLIRContext* context) {
  if (!symbolic_map) {
    return AffineMap();
  }
  int num_dims = symbolic_map.GetNumDims();
  SmallVector<AffineExpr> results;
  results.reserve(symbolic_map.GetNumResults());
  for (SymbolicExpr expr : symbolic_map.GetResults()) {
    AffineExpr affine_expr = SymbolicExprToAffineExpr(expr, num_dims, context);
    if (!affine_expr) {
      return AffineMap();
    }
    results.push_back(affine_expr);
  }
  return AffineMap::get(num_dims, symbolic_map.GetNumSymbols(), results,
                        context);
}

int Distance(ImplicitLocOpBuilder& builder, Value a) {
  auto* block = builder.getInsertionBlock();
  auto* parent = a.getParentBlock();
  int distance = 0;
  while (block && block != parent) {
    ++distance;
    block = block->getParentOp()->getBlock();
  }
  return distance;
}

// Returns true if the top-level operation of `expr` can be lowered to an
// unsigned arith op. Operands of `expr` are not checked.
bool IsUnsignedLoweringSupported(SymbolicExpr expr,
                                 RangeEvaluator& range_evaluator) {
  if (!expr.IsBinaryOp()) {
    return true;
  }
  // Mod and div can be lowered if their LHS is >= 0 and their RHS is a
  // constant positive number.
  if (expr.GetType() == SymbolicExprType::kMod ||
      expr.GetType() == SymbolicExprType::kFloorDiv ||
      expr.GetType() == SymbolicExprType::kCeilDiv) {
    if (!range_evaluator.IsAlwaysPositiveOrZero(expr.GetLHS())) {
      return false;
    }
    auto rhs_range = range_evaluator.ComputeExpressionRange(expr.GetRHS());
    if (!rhs_range.IsPoint() || rhs_range.lower <= 0) {
      return false;
    }
  }
  // Max and min can be lowered if both operands are >= 0.
  if (expr.GetType() == SymbolicExprType::kMax ||
      expr.GetType() == SymbolicExprType::kMin) {
    if (!range_evaluator.IsAlwaysPositiveOrZero(expr.GetLHS()) ||
        !range_evaluator.IsAlwaysPositiveOrZero(expr.GetRHS())) {
      return false;
    }
  }
  return true;
}

struct ExpressionEvaluator {
  // If `range_evaluator` is null, all mod, div, min and max operations are
  // lowered to unsigned arith ops. The caller must ensure that this is correct,
  // e.g. by checking `IsLoweringSupported`. Otherwise, signed arith ops are
  // emitted for the operations whose unsigned lowering is not provably correct.
  ExpressionEvaluator(ImplicitLocOpBuilder& builder, ValueRange operands,
                      int64_t num_dims,
                      RangeEvaluator* range_evaluator = nullptr)
      : builder(builder),
        operands(operands),
        num_dims(num_dims),
        range_evaluator(range_evaluator) {
    for (int i = 0; i < operands.size(); ++i) {
      variable_distances.push_back(Distance(builder, operands[i]));
    }
  }

  int64_t GetOperandIndex(SymbolicExpr e) const {
    return IsDimension(e, num_dims) ? GetDimensionIndex(e, num_dims)
                                    : num_dims + GetSymbolIndex(e, num_dims);
  }

  // Returns the distance (in basic blocks) from the insertion point to the
  // values used in the given expression.
  int ExprDistance(SymbolicExpr e, bool is_top_level = true) {
    if (e.GetType() == SymbolicExprType::kConstant) {
      // Add top-level constants last; ignore nested constants.
      return is_top_level ? std::numeric_limits<int>::min()
                          : std::numeric_limits<int>::max();
    }
    if (e.GetType() == SymbolicExprType::kVariable) {
      return variable_distances[GetOperandIndex(e)];
    }
    if (auto it = distance_cache.find(e); it != distance_cache.end()) {
      return it->second;
    }
    int dist = std::min(ExprDistance(e.GetLHS(), /*is_top_level=*/false),
                        ExprDistance(e.GetRHS(), /*is_top_level=*/false));
    distance_cache[e] = dist;
    return dist;
  }

  // Counts direct incoming edges (plus root uses) for every binary node
  // reachable from `expr` in O(|V|). Interior `kAdd`/`kMul` nodes with
  // `use_count > 1` are materialized once rather than flattened into an
  // enclosing same-op chain.
  void RecordRoot(SymbolicExpr expr) {
    if (!expr.IsBinaryOp()) {
      return;
    }
    llvm::SmallVector<SymbolicExpr, 16> stack = {expr};
    while (!stack.empty()) {
      SymbolicExpr cur = stack.pop_back_val();
      if (++use_count[cur] == 1) {
        if (cur.GetLHS().IsBinaryOp()) {
          stack.push_back(cur.GetLHS());
        }
        if (cur.GetRHS().IsBinaryOp()) {
          stack.push_back(cur.GetRHS());
        }
      }
    }
  }

  Value EvaluateExpression(SymbolicExpr expr);
  Value EvaluateExpressionUncached(SymbolicExpr expr);

  template <typename Op>
  Value EvaluateAddMul(SymbolicExpr expr);

  ImplicitLocOpBuilder& builder;
  ValueRange operands;
  int64_t num_dims;
  RangeEvaluator* range_evaluator;
  SmallVector<int> variable_distances;
  llvm::SmallDenseMap<SymbolicExpr, int, 16> use_count;
  llvm::SmallDenseMap<SymbolicExpr, int, 16> distance_cache;
  llvm::SmallDenseMap<SymbolicExpr, Value, 16> value_cache;
};

template <typename Op>
Value ExpressionEvaluator::EvaluateAddMul(SymbolicExpr expr) {
  llvm::SmallVector<SymbolicExpr> args;
  SymbolicExprType op_type = expr.GetType();
  // Stop flattening at subexpressions that are already materialized or shared
  // across multiple parents/roots so shared prefixes are reused and DAGs lower
  // in O(|V|).
  llvm::SmallVector<SymbolicExpr, 16> stack = {expr.GetRHS(), expr.GetLHS()};
  while (!stack.empty()) {
    SymbolicExpr cur = stack.pop_back_val();
    if (cur.GetType() == op_type && !value_cache.contains(cur) &&
        use_count.lookup(cur) <= 1) {
      stack.push_back(cur.GetRHS());
      stack.push_back(cur.GetLHS());
    } else {
      args.push_back(cur);
    }
  }
  // Sort the args so that the ones that are closest to the insertion point
  // are evaluated last - this improves LICM.
  llvm::stable_sort(args, [&](SymbolicExpr a, SymbolicExpr b) {
    int dist_a = ExprDistance(a);
    int dist_b = ExprDistance(b);
    return dist_a > dist_b;
  });

  Value result = nullptr;
  for (auto arg : args) {
    Value arg_evaluated = EvaluateExpression(arg);
    if (result) {
      result = builder.create<Op>(result, arg_evaluated,
                                  arith::IntegerOverflowFlags::nsw);
    } else {
      result = arg_evaluated;
    }
  }

  return result;
}

Value ExpressionEvaluator::EvaluateExpression(SymbolicExpr expr) {
  if (auto it = value_cache.find(expr); it != value_cache.end()) {
    return it->second;
  }
  Value result = EvaluateExpressionUncached(expr);
  value_cache[expr] = result;
  return result;
}

Value ExpressionEvaluator::EvaluateExpressionUncached(SymbolicExpr expr) {
  bool use_signed = range_evaluator != nullptr &&
                    !IsUnsignedLoweringSupported(expr, *range_evaluator);
  switch (expr.GetType()) {
    case SymbolicExprType::kAdd:
      return EvaluateAddMul<arith::AddIOp>(expr);
    case SymbolicExprType::kMul:
      return EvaluateAddMul<arith::MulIOp>(expr);
    case SymbolicExprType::kMod: {
      Value lhs = EvaluateExpression(expr.GetLHS());
      Value rhs = EvaluateExpression(expr.GetRHS());
      if (!use_signed) {
        return builder.create<arith::RemUIOp>(lhs, rhs);
      }
      // SymbolicExpr uses floor semantics: lhs mod rhs has the sign of rhs.
      Value quotient = builder.create<arith::FloorDivSIOp>(lhs, rhs);
      return builder.create<arith::SubIOp>(
          lhs, builder.create<arith::MulIOp>(quotient, rhs));
    }
    case SymbolicExprType::kFloorDiv: {
      Value lhs = EvaluateExpression(expr.GetLHS());
      Value rhs = EvaluateExpression(expr.GetRHS());
      if (use_signed) {
        return builder.create<arith::FloorDivSIOp>(lhs, rhs);
      }
      return builder.create<arith::DivUIOp>(lhs, rhs);
    }
    case SymbolicExprType::kCeilDiv: {
      Value lhs = EvaluateExpression(expr.GetLHS());
      Value rhs = EvaluateExpression(expr.GetRHS());
      if (use_signed) {
        return builder.create<arith::CeilDivSIOp>(lhs, rhs);
      }
      return builder.create<arith::CeilDivUIOp>(lhs, rhs);
    }
    case SymbolicExprType::kMax: {
      Value lhs = EvaluateExpression(expr.GetLHS());
      Value rhs = EvaluateExpression(expr.GetRHS());
      if (use_signed) {
        return builder.create<arith::MaxSIOp>(lhs, rhs);
      }
      return builder.create<arith::MaxUIOp>(lhs, rhs);
    }
    case SymbolicExprType::kMin: {
      Value lhs = EvaluateExpression(expr.GetLHS());
      Value rhs = EvaluateExpression(expr.GetRHS());
      if (use_signed) {
        return builder.create<arith::MinSIOp>(lhs, rhs);
      }
      return builder.create<arith::MinUIOp>(lhs, rhs);
    }
    case SymbolicExprType::kConstant:
      return builder.create<arith::ConstantIndexOp>(expr.GetValue());
    case SymbolicExprType::kVariable:
      return operands[GetOperandIndex(expr)];
    default:
      ABSL_UNREACHABLE();
  }
}

// Returns true if all operations in `expr` can be lowered to unsigned arith
// ops.
bool IsLoweringSupported(SymbolicExpr expr, RangeEvaluator& range_evaluator,
                         llvm::SmallDenseMap<SymbolicExpr, bool, 16>& cache) {
  if (!expr.IsBinaryOp()) {
    return true;
  }
  if (auto it = cache.find(expr); it != cache.end()) {
    return it->second;
  }
  bool ok = IsUnsignedLoweringSupported(expr, range_evaluator) &&
            IsLoweringSupported(expr.GetLHS(), range_evaluator, cache) &&
            IsLoweringSupported(expr.GetRHS(), range_evaluator, cache);
  cache[expr] = ok;
  return ok;
}

bool IsLoweringSupported(SymbolicExpr expr, RangeEvaluator& range_evaluator) {
  llvm::SmallDenseMap<SymbolicExpr, bool, 16> cache;
  return IsLoweringSupported(expr, range_evaluator, cache);
}

// TODO: b/446856305 - Create a RewriteSymbolicApply pattern that takes a
// SymbolicMap. For now, we convert the AffineMap to SymbolicMap.
struct RewriteAffineApply : OpRewritePattern<mlir::affine::AffineApplyOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(mlir::affine::AffineApplyOp op,
                                PatternRewriter& rewriter) const override {
    SymbolicMap symbolic_map = AffineMapToSymbolicMap(op.getAffineMap());
    std::vector<IndexingMap::Variable> dim_ranges(symbolic_map.GetNumDims());
    std::vector<IndexingMap::Variable> symbol_ranges(
        symbolic_map.GetNumSymbols());

    for (int i = 0;
         i < symbolic_map.GetNumDims() + symbolic_map.GetNumSymbols(); ++i) {
      if (auto range = GetRange(op->getOperand(i))) {
        if (i >= dim_ranges.size()) {
          symbol_ranges[i - dim_ranges.size()] = IndexingMap::Variable{*range};
        } else {
          dim_ranges[i] = IndexingMap::Variable{*range};
        }
      } else {
        return rewriter.notifyMatchFailure(op, "failed to deduce range");
      }
    }

    IndexingMap indexing_map(symbolic_map, std::move(dim_ranges),
                             std::move(symbol_ranges),
                             /*rt_vars=*/{});
    indexing_map.Simplify();
    auto result_expr = indexing_map.GetSymbolicMap().GetResult(0);

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    RangeEvaluator range_evaluator = indexing_map.GetRangeEvaluator();
    if (!IsLoweringSupported(result_expr, range_evaluator)) {
      return rewriter.notifyMatchFailure(op,
                                         "unable to lower the affine apply");
    }
    b.setInsertionPoint(op);
    ExpressionEvaluator evaluator(b, op->getOperands(),
                                  symbolic_map.GetNumDims());
    evaluator.RecordRoot(result_expr);
    Value result = evaluator.EvaluateExpression(result_expr);
    rewriter.replaceOp(op, result);
    return mlir::success();
  }
};

struct RewriteApplyIndexingOp : OpRewritePattern<ApplyIndexingOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ApplyIndexingOp op,
                                PatternRewriter& rewriter) const override {
    auto indexing_map = op.getIndexingMap();
    indexing_map.Simplify();
    auto symbolic_map = indexing_map.GetSymbolicMap();
    auto operands = op->getOperands();

    ImplicitLocOpBuilder b(op.getLoc(), rewriter);
    RangeEvaluator range_evaluator = indexing_map.GetRangeEvaluator();

    b.setInsertionPoint(op);
    llvm::SmallDenseMap<SymbolicExpr, bool, 16> supported_cache;
    int64_t num_dims = symbolic_map.GetNumDims();
    ExpressionEvaluator unsigned_evaluator(b, operands, num_dims);
    ExpressionEvaluator signed_evaluator(b, operands, num_dims,
                                         &range_evaluator);
    enum class ResultLowering : uint8_t { kUnsigned, kAffine, kSigned };
    const unsigned num_results = symbolic_map.GetNumResults();
    SmallVector<ResultLowering, 4> lowerings;
    lowerings.reserve(num_results);
    SmallVector<AffineMap, 4> affine_fallbacks;
    for (unsigned i = 0; i < num_results; ++i) {
      SymbolicExpr result_expr = symbolic_map.GetResult(i);
      if (IsLoweringSupported(result_expr, range_evaluator, supported_cache)) {
        lowerings.push_back(ResultLowering::kUnsigned);
        unsigned_evaluator.RecordRoot(result_expr);
        continue;
      }
      if (AffineMap sub_map = SymbolicMapToAffineMap(
              symbolic_map.GetSubMap({i}), op.getContext())) {
        lowerings.push_back(ResultLowering::kAffine);
        affine_fallbacks.push_back(sub_map);
        continue;
      }
      lowerings.push_back(ResultLowering::kSigned);
      signed_evaluator.RecordRoot(result_expr);
    }

    SmallVector<Value, 4> results;
    results.reserve(num_results);
    unsigned affine_idx = 0;
    for (unsigned i = 0; i < num_results; ++i) {
      SymbolicExpr result_expr = symbolic_map.GetResult(i);
      switch (lowerings[i]) {
        case ResultLowering::kUnsigned:
          results.push_back(unsigned_evaluator.EvaluateExpression(result_expr));
          break;
        case ResultLowering::kAffine:
          // If the expression cannot be lowered to unsigned ops, we convert it
          // to affine.apply, since it supports more expression types.
          // TODO: b/446856305 - Create a SymbolicApplyOp. For now, we convert
          // the SymbolicMap back to AffineMap and fall back to AffineApplyOp.
          results.push_back(AffineApplyOp::create(
              b, affine_fallbacks[affine_idx++],
              operands.take_front(symbolic_map.GetNumDims() +
                                  symbolic_map.GetNumSymbols())));
          break;
        case ResultLowering::kSigned:
          // affine.apply does not support min and max. Lower the expression to
          // arith ops, using signed ops wherever unsigned ones are not provably
          // correct.
          results.push_back(signed_evaluator.EvaluateExpression(result_expr));
          break;
      }
    }
    rewriter.replaceOp(op, results);
    return mlir::success();
  }
};

struct SimplifyAffinePass
    : public impl::SimplifyAffinePassBase<SimplifyAffinePass> {
 public:
  void runOnOperation() override {
    MLIRContext* ctx = &getContext();
    mlir::RewritePatternSet patterns(ctx);
    patterns.add<RewriteAffineApply, RewriteApplyIndexingOp>(ctx);
    mlir::GreedyRewriteConfig config;
    // There's no point simplifying more than once.
    config.setStrictness(mlir::GreedyRewriteStrictness::ExistingOps);
    if (mlir::failed(mlir::applyPatternsGreedily(
            getOperation(), std::move(patterns), config))) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace emitters
}  // namespace xla
