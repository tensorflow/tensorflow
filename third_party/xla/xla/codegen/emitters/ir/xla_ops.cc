/* Copyright 2024 The TensorFlow Authors. All Rights Reserved.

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

#include "xla/codegen/emitters/ir/xla_ops.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"  // IWYU pragma: keep
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"  // IWYU pragma: keep
#include "mlir/IR/MLIRContext.h"  // IWYU pragma: keep
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"  // IWYU pragma: keep
#include "mlir/IR/Region.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/TypeUtilities.h"  // IWYU pragma: keep
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "xla/codegen/emitters/ir/xla_dialect.cc.inc"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/indexing_map_serialization.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/permutation_util.h"

namespace xla {
namespace {

using llvm::ArrayRef;
using mlir::AffineExpr;
using mlir::AffineMap;
using mlir::Block;
using mlir::DenseI64ArrayAttr;
using mlir::failure;
using mlir::getAffineConstantExpr;
using mlir::getAffineDimExpr;
using mlir::getAffineSymbolExpr;
using mlir::Location;
using mlir::LogicalResult;
using mlir::MLIRContext;
using mlir::OpAsmParser;
using mlir::OpAsmPrinter;
using mlir::OpBuilder;
using mlir::OperationState;
using mlir::ParseResult;
using mlir::PatternRewriter;
using mlir::RankedTensorType;
using mlir::Region;
using mlir::SmallVector;
using mlir::success;
using mlir::Type;
using mlir::TypeRange;
using mlir::Value;
using mlir::ValueRange;

namespace arith = mlir::arith;

std::optional<Interval> AttrToRange(mlir::Attribute attr) {
  if (!attr) {
    return std::nullopt;
  }
  auto values = llvm::to_vector(
      mlir::cast<mlir::ArrayAttr>(attr).getAsValueRange<mlir::IntegerAttr>());
  return {{values[0].getSExtValue(), values[1].getSExtValue()}};
}

// Returns true if a variable result of `indexing_op` can be folded to
// `operand` without losing the `xla.range` annotation of `indexing_op`.
//
// `xla.range` on an `apply_indexing` op states a range for its result that may
// be tighter than both the range of `operand` and the range computed from the
// op's indexing map, e.g. because it was derived from constraints that are
// known to hold at the op's position. Replacing the result with `operand`
// would drop that information. Therefore, if the op has `xla.range`, the result
// is only folded if the range of `operand` is known and contained in
// `xla.range`. If the range of `operand` is unknown, or is not contained in
// `xla.range` (also if they only partially overlap), the op is kept. This does
// not depend on the domain of the op's indexing map, so `xla.range` also acts
// as a "do not fold" marker.
//
// The verifier only allows `xla.range` on single-result ops, so the range
// always refers to the result that is being folded.
bool CanFoldVariableResult(ApplyIndexingOp indexing_op, Value operand) {
  std::optional<Interval> attr_range =
      AttrToRange(indexing_op->getAttr("xla.range"));
  if (!attr_range.has_value()) {
    return true;
  }
  std::optional<Interval> operand_range = GetRange(operand);
  return operand_range.has_value() && attr_range->Contains(*operand_range);
}

}  // namespace

std::optional<Interval> GetRange(mlir::Value value) {
  if (auto apply = value.getDefiningOp<ApplyIndexingOp>()) {
    Interval range =
        apply.getIndexingMap().GetRangeEvaluator().ComputeExpressionRange(
            apply.getIndexingMap().GetSymbolicMap().GetResult(
                mlir::cast<mlir::OpResult>(value).getResultNumber()));
    if (auto attr_range = AttrToRange(apply->getAttr("xla.range"))) {
      range = range.Intersect(*attr_range);
    }
    return range;
  }
  if (auto cst = value.getDefiningOp<mlir::arith::ConstantIndexOp>()) {
    return {{cst.value(), cst.value()}};
  }
  if (value.getDefiningOp()) {
    return AttrToRange(value.getDefiningOp()->getAttr("xla.range"));
  }

  auto bbarg = mlir::dyn_cast<mlir::BlockArgument>(value);
  if (!bbarg) {
    return std::nullopt;
  }

  auto parent = bbarg.getParentBlock()->getParentOp();
  if (auto func_op = mlir::dyn_cast<mlir::FunctionOpInterface>(parent)) {
    return AttrToRange(func_op.getArgAttr(bbarg.getArgNumber(), "xla.range"));
  }
  return GetIVRange(value);
}

std::optional<Interval> GetIVRange(mlir::Value iv) {
  auto bbarg = mlir::dyn_cast<mlir::BlockArgument>(iv);
  if (!bbarg) {
    return std::nullopt;
  }
  auto parent = bbarg.getParentBlock()->getParentOp();
  if (auto for_op = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
    if (bbarg != for_op.getInductionVar()) {
      return std::nullopt;
    }
    llvm::APInt lb, ub;
    if (mlir::matchPattern(for_op.getLowerBound(), mlir::m_ConstantInt(&lb)) &&
        mlir::matchPattern(for_op.getUpperBound(), mlir::m_ConstantInt(&ub))) {
      return {{lb.getSExtValue(), ub.getSExtValue() - 1}};
    }
  }
  if (auto loop_op = mlir::dyn_cast<xla::LoopOp>(parent)) {
    const auto& indexing_map = loop_op.getIndexingMap();
    if (bbarg.getArgNumber() >= loop_op.getNumInductionVars() &&
        bbarg.getArgNumber() <
            loop_op.getNumInductionVars() + indexing_map.GetNumResults()) {
      RangeEvaluator range_evaluator = indexing_map.GetRangeEvaluator();
      return range_evaluator.ComputeExpressionRange(
          indexing_map.GetSymbolicMap().GetResult(
              bbarg.getArgNumber() - loop_op.getNumInductionVars()));
    }
  }
  return std::nullopt;
}

//===----------------------------------------------------------------------===//
// PureCallOp
//===----------------------------------------------------------------------===//

LogicalResult PureCallOp::verifySymbolUses(
    mlir::SymbolTableCollection& symbolTable) {
  auto callee = getCalleeAttr();
  auto function =
      symbolTable.lookupNearestSymbolFrom<mlir::func::FuncOp>(*this, callee);
  if (!function) {
    return emitError("'f' attribute refers to an undefined function: ")
           << callee;
  }

  int func_arg_count = function.getFunctionType().getNumInputs();
  int arg_count = getOperands().size();

  if (arg_count != func_arg_count) {
    return emitError() << "argument count mismatch: 'operands' has "
                       << arg_count << " arguments, but '" << callee
                       << "' expects " << func_arg_count;
  }

  return success();
}

//===----------------------------------------------------------------------===//
// ApplyIndexingOp
//===----------------------------------------------------------------------===//

void ApplyIndexingOp::build(OpBuilder& builder, OperationState& result,
                            ValueRange dims, ValueRange symbols,
                            const IndexingMap& indexing_map,
                            std::optional<Interval> result_range) {
  SmallVector<Value, 4> operands;
  operands.reserve(dims.size() + symbols.size());
  operands.append(dims.begin(), dims.end());
  operands.append(symbols.begin(), symbols.end());
  build(builder, result, operands, indexing_map);
  if (result_range.has_value()) {
    result.addAttribute(
        "xla.range",
        builder.getIndexArrayAttr({result_range->lower, result_range->upper}));
  }
}

void ApplyIndexingOp::build(OpBuilder& builder, OperationState& result,
                            ValueRange operands,
                            const IndexingMap& indexing_map) {
  SmallVector<Type, 2> result_types(
      indexing_map.GetSymbolicMap().GetNumResults(), builder.getIndexType());
  IndexingMapAttr indexing_map_attr =
      IndexingMapAttr::get(builder.getContext(), indexing_map);
  build(builder, result, result_types, operands, indexing_map_attr);
}

void ApplyIndexingOp::build(OpBuilder& builder, OperationState& result,
                            ValueRange operands, SymbolicMap symbolic_map,
                            ArrayRef<IndexingMap::Variable> dim_vars,
                            ArrayRef<IndexingMap::Variable> range_vars) {
  IndexingMap indexing_map(symbolic_map, dim_vars, range_vars, {});
  build(builder, result, operands, indexing_map);
}

ParseResult ApplyIndexingOp::parse(OpAsmParser& parser,
                                   OperationState& result) {
  mlir::Builder& builder = parser.getBuilder();
  auto index_type = builder.getIndexType();

  IndexingMapAttr indexing_map_attr;
  if (parser.parseAttribute(indexing_map_attr, "indexing_map_attr",
                            result.attributes)) {
    return failure();
  }

  SmallVector<OpAsmParser::UnresolvedOperand, 4> operands;
  SmallVector<int64_t, 4> lower_bounds, upper_bounds;
  if (succeeded(parser.parseOptionalLParen())) {
    if (parseOperands(parser, &operands) || parser.parseRParen()) {
      return failure();
    }
  }
  if (succeeded(parser.parseOptionalLSquare())) {
    if (parseOperands(parser, &operands) || parser.parseRSquare()) {
      return failure();
    }
  }
  if (parser.resolveOperands(operands, index_type, result.operands) ||
      parser.parseOptionalAttrDict(result.attributes)) {
    return failure();
  }
  auto map = indexing_map_attr.getIndexingMap().GetSymbolicMap();
  result.addTypes(SmallVector<Type, 2>(map.GetNumResults(), index_type));
  return success();
}

void ApplyIndexingOp::print(OpAsmPrinter& p) {
  SymbolicMap symbolic_map =
      getIndexingMapAttr().getIndexingMap().GetSymbolicMap();
  p << " " << getIndexingMapAttr();

  auto operands = getOperands();
  unsigned num_dimensions = symbolic_map.GetNumDims();
  if (num_dimensions > 0) {
    p << '(';
    auto dimension_operands = operands.slice(0, num_dimensions);
    llvm::interleaveComma(dimension_operands, p);
    p << ')';
  }

  unsigned num_symbols = symbolic_map.GetNumSymbols();
  if (num_symbols > 0) {
    p << '[';
    auto symbol_operands = operands.slice(num_dimensions, num_symbols);
    llvm::interleaveComma(symbol_operands, p);
    p << ']';
  }

  p.printOptionalAttrDict((*this)->getAttrs(),
                          /*elidedAttrs=*/{"indexing_map_attr"});
}

LogicalResult ApplyIndexingOp::verify() {
  auto symbolic_map = getIndexingMapAttr().getIndexingMap().GetSymbolicMap();
  if (symbolic_map.IsEmpty()) {
    return emitOpError("IndexingMap is empty");
  }
  unsigned num_variables =
      symbolic_map.GetNumDims() + symbolic_map.GetNumSymbols();
  if (getOperands().size() != num_variables) {
    return emitOpError(absl::StrCat(
        "operand count ", getOperands().size(),
        " does not match the sum of dimensions ", symbolic_map.GetNumDims(),
        " and symbols ", symbolic_map.GetNumSymbols(), " in the symbolic map"));
  }
  // `xla.range` is a single interval, so it can only describe one result.
  if ((*this)->hasAttr("xla.range") && getNumResults() != 1) {
    return emitOpError(absl::StrCat(
        "'xla.range' is only supported on single-result ops, but the op has ",
        getNumResults(), " results"));
  }
  return success();
}

IndexingMap ApplyIndexingOp::getIndexingMap() {
  return getIndexingMapAttr().getIndexingMap();
}

namespace {
struct IndexingMapWithAdditions {
  IndexingMap indexing_map;
  SmallVector<Value> added_dim_args;
};

// Returns the new indexing map after replacing ops.
// Only supports replacing operands that are dimensions.
absl::StatusOr<IndexingMapWithAdditions> GetNewIndexingMapAfterFoldingSequence(
    IndexingMap indexing_map,
    SmallVector<std::pair<int, ApplyIndexingOp>, 2> apply_indexing_ops,
    mlir::DenseMap<Value, SymbolicExpr> operand_exprs) {
  SymbolicExprContext* ctx = indexing_map.GetSymbolicExprContext();
  int num_dims = indexing_map.GetDimensionCount();

  SmallVector<Value> added_dim_args;
  auto new_dim_vars = indexing_map.GetDimVars();

  mlir::DenseMap<SymbolicExpr, SymbolicExpr> replacements;
  SmallVector<std::pair<SymbolicExpr, Interval>> added_constraints;
  for (auto& [operand_id, producer] : apply_indexing_ops) {
    auto producer_map = producer.getIndexingMap();
    mlir::OpResult producer_result = producer->getOpResult(0);
    int producer_result_id = producer_result.getResultNumber();
    int num_producer_dims = producer_map.GetSymbolicMap().GetNumDims();
    SmallVector<SymbolicExpr> producer_dim_replacements;
    for (auto& producer_operand : producer->getOpOperands()) {
      int producer_operand_number = producer_operand.getOperandNumber();
      if (producer_operand_number >= num_producer_dims) {
        // MoveSymbolsToDims will convert symbols to dimensions later.
        return absl::Status(
            absl::StatusCode::kInvalidArgument,
            absl::StrCat("In apply_indexing_op ", operand_id,
                         " producer has operand number ",
                         producer_operand_number, " outside of dimensions [0,",
                         num_producer_dims, ")"));
      }
      auto& replacement_expr = operand_exprs[producer_operand.get()];
      if (!replacement_expr) {
        int dim_num = producer_operand_number;
        replacement_expr = CreateDimExpr(num_dims + added_dim_args.size(), ctx);
        added_dim_args.push_back(producer_operand.get());
        new_dim_vars.push_back(producer_map.GetDimVar(dim_num));
      }
      producer_dim_replacements.push_back(replacement_expr);
    }
    replacements[operand_exprs[producer_result]] =
        producer.getSymbolicMap()
            .GetResult(producer_result_id)
            .ReplaceVariables(producer_dim_replacements);
    for (const auto& [expr, range] : producer_map.GetSymbolicConstraints()) {
      added_constraints.push_back(
          {expr.ReplaceVariables(producer_dim_replacements), range});
    }
  }

  int new_num_dims = num_dims + added_dim_args.size();
  auto new_symbolic_map = indexing_map.GetSymbolicMap()
                              .SetNumDimensions(new_num_dims)
                              .Replace(replacements);
  SmallVector<std::pair<SymbolicExpr, Interval>> new_constraints;
  for (const auto& [expr, range] : indexing_map.GetSymbolicConstraints()) {
    new_constraints.push_back({expr.Replace(replacements), range});
  }
  new_constraints.append(added_constraints.begin(), added_constraints.end());
  IndexingMap new_indexing_map(new_symbolic_map, new_dim_vars,
                               indexing_map.GetRangeVars(),
                               indexing_map.GetRTVars(), new_constraints);

  return IndexingMapWithAdditions{new_indexing_map, added_dim_args};
}
}  // namespace

void ReplaceApplyIndexingOp(PatternRewriter& rewriter,
                            ApplyIndexingOp indexing_op, ValueRange operands,
                            const IndexingMap& indexing_map) {
  auto new_op = ApplyIndexingOp::create(rewriter, indexing_op.getLoc(),
                                        operands, indexing_map);
  if (auto range_attr = indexing_op->getAttr("xla.range")) {
    new_op->setAttr("xla.range", range_attr);
  }
  rewriter.replaceOp(indexing_op, new_op.getResults());
}

namespace {

// Simplifies the indexing map.
struct SimplifyIndexingMap : public mlir::OpRewritePattern<ApplyIndexingOp> {
  using OpRewritePattern<ApplyIndexingOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ApplyIndexingOp indexing_op,
                                PatternRewriter& rewriter) const override {
    IndexingMap indexing_map = indexing_op.getIndexingMap();
    if (!indexing_map.Simplify()) {
      return rewriter.notifyMatchFailure(indexing_op,
                                         "IndexingMap is already simplified");
    }
    ReplaceApplyIndexingOp(rewriter, indexing_op, indexing_op.getOperands(),
                           indexing_map);
    return success();
  }
};

// Removes unused variables.
struct RemoveUnusedVariables : public mlir::OpRewritePattern<ApplyIndexingOp> {
  using OpRewritePattern<ApplyIndexingOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ApplyIndexingOp indexing_op,
                                PatternRewriter& rewriter) const override {
    IndexingMap indexing_map = indexing_op.getIndexingMap();
    auto unused_symbols_bit_vector = indexing_map.RemoveUnusedVars();
    if (unused_symbols_bit_vector.count() == 0) {
      return rewriter.notifyMatchFailure(indexing_op,
                                         "IndexingMap stayed unchanged");
    }
    SmallVector<Value, 4> operands;
    operands.reserve(unused_symbols_bit_vector.count());
    for (int i = 0; i < unused_symbols_bit_vector.size(); ++i) {
      if (!unused_symbols_bit_vector[i]) {
        operands.push_back(indexing_op.getOperand(i));
      }
    }
    ReplaceApplyIndexingOp(rewriter, indexing_op, operands, indexing_map);
    return success();
  }
};

struct MoveSymbolsToDims : public mlir::OpRewritePattern<ApplyIndexingOp> {
  using OpRewritePattern<ApplyIndexingOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ApplyIndexingOp indexing_op,
                                PatternRewriter& rewriter) const override {
    IndexingMap indexing_map = indexing_op.getIndexingMap();
    if (indexing_map.GetSymbolCount() == 0) {
      return rewriter.notifyMatchFailure(indexing_op, "No symbols found");
    }
    ReplaceApplyIndexingOp(rewriter, indexing_op, indexing_op->getOperands(),
                           indexing_map.ConvertSymbolsToDimensions());
    return success();
  }
};

struct FoldApplyIndexingSequence
    : public mlir::OpRewritePattern<ApplyIndexingOp> {
  using OpRewritePattern<ApplyIndexingOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ApplyIndexingOp indexing_op,
                                PatternRewriter& rewriter) const override {
    auto indexing_map = indexing_op.getIndexingMap();
    int num_dims = indexing_op.getSymbolicMap().GetNumDims();
    int num_syms = indexing_op.getSymbolicMap().GetNumSymbols();
    SmallVector<std::pair<int, ApplyIndexingOp>, 2> apply_indexing_ops;
    bool all_apply_indexing_operands_have_one_use = true;
    for (auto& operand : indexing_op->getOpOperands().take_front(num_dims)) {
      if (auto producer = operand.get().getDefiningOp<ApplyIndexingOp>()) {
        apply_indexing_ops.push_back({operand.getOperandNumber(), producer});
        all_apply_indexing_operands_have_one_use &= producer->hasOneUse();
      }
    }
    if (apply_indexing_ops.empty()) {
      return rewriter.notifyMatchFailure(indexing_op,
                                         "No apply_indexing sequences found");
    }
    // If the indexing map has unused variables, we can accidentally fuse an
    // operand that is not used in the map and it can lead to an infinite loop
    // in canonicalizer.
    auto indexing_map_with_no_unused_vars = indexing_map;
    if (indexing_map_with_no_unused_vars.RemoveUnusedVars().count() > 0) {
      return rewriter.notifyMatchFailure(indexing_op,
                                         "IndexingMap has unused variables");
    }
    SymbolicExprContext* ctx = indexing_map.GetSymbolicExprContext();
    mlir::DenseMap<Value, SymbolicExpr> operand_exprs;
    for (auto& operand : indexing_op->getOpOperands().take_front(num_dims)) {
      int operand_number = operand.getOperandNumber();
      operand_exprs[operand.get()] = CreateDimExpr(operand_number, ctx);
    }

    auto replacement = GetNewIndexingMapAfterFoldingSequence(
        indexing_map, apply_indexing_ops, operand_exprs);

    if (!replacement.ok()) {
      return rewriter.notifyMatchFailure(indexing_op,
                                         replacement.status().message());
    }

    if (!all_apply_indexing_operands_have_one_use &&
        !replacement->indexing_map.Simplify()) {
      return rewriter.notifyMatchFailure(
          indexing_op, "Folded indexing map was not simplified");
    }

    int new_num_operands =
        indexing_op->getNumOperands() + replacement->added_dim_args.size();
    SmallVector<Value> new_operands;
    new_operands.reserve(new_num_operands);

    auto begin = indexing_op.getOperands().begin();
    new_operands.append(begin, begin + num_dims);
    new_operands.append(replacement->added_dim_args);
    new_operands.append(begin + num_dims, begin + num_dims + num_syms);

    ReplaceApplyIndexingOp(rewriter, indexing_op, new_operands,
                           replacement->indexing_map);

    return success();
  }
};

// Folds constants into the indexing map.
struct FoldApplyIndexingOperands
    : public mlir::OpRewritePattern<ApplyIndexingOp> {
  using OpRewritePattern<ApplyIndexingOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ApplyIndexingOp indexing_op,
                                PatternRewriter& rewriter) const override {
    IndexingMap indexing_map = indexing_op.getIndexingMap();
    SymbolicMap symbolic_map = indexing_map.GetSymbolicMap();

    SymbolicExprContext* ctx = symbolic_map.GetSymbolicExprContext();
    unsigned num_operands = indexing_op->getNumOperands();
    unsigned num_dims = symbolic_map.GetNumDims();
    unsigned num_symbols = symbolic_map.GetNumSymbols();

    SmallVector<std::optional<int64_t>> constant_values(num_operands,
                                                        std::nullopt);
    int num_constants = 0;
    for (auto& operand : indexing_op->getOpOperands()) {
      if (auto constant =
              operand.get().getDefiningOp<arith::ConstantIndexOp>()) {
        constant_values[operand.getOperandNumber()] = constant.value();
        ++num_constants;
      }
    }
    if (num_constants == 0) {
      return rewriter.notifyMatchFailure(indexing_op,
                                         "No constant operands found");
    }
    SmallVector<SymbolicExpr, 2> dim_replacements, symbol_replacements;
    dim_replacements.reserve(num_dims);
    symbol_replacements.reserve(num_symbols);

    unsigned new_num_operands = indexing_op->getNumOperands() - num_constants;
    SmallVector<Value, 4> new_operands;
    new_operands.reserve(new_num_operands);
    std::vector<IndexingMap::Variable> new_dim_vars;
    new_dim_vars.reserve(num_dims);

    unsigned new_num_dims = 0;
    for (auto [operand, constant_value] :
         llvm::zip(indexing_op->getOpOperands(), constant_values)) {
      unsigned operand_id = operand.getOperandNumber();
      if (operand_id >= num_dims) {
        return rewriter.notifyMatchFailure(
            indexing_op,
            absl::StrCat("operand ", operand_id,
                         " is outside of dimension range [0, ", num_dims, ")"));
      }
      if (constant_value.has_value()) {
        dim_replacements.push_back(
            CreateSymbolicConstant(*constant_value, ctx));
      } else {
        new_operands.push_back(operand.get());
        dim_replacements.push_back(CreateDimExpr(new_num_dims++, ctx));
        new_dim_vars.push_back(indexing_map.GetDimVar(operand_id));
      }
    }
    SmallVector<std::pair<SymbolicExpr, Interval>> new_constraints;
    new_constraints.reserve(indexing_map.GetSymbolicConstraints().size());
    for (const auto& [expr, interval] : indexing_map.GetSymbolicConstraints()) {
      new_constraints.push_back(
          {expr.ReplaceVariables(dim_replacements), interval});
    }
    IndexingMap new_indexing_map(symbolic_map.ReplaceDimsAndSymbols(
                                     dim_replacements, {}, new_num_dims, 0),
                                 std::move(new_dim_vars), /*range_vars=*/{},
                                 /*rt_vars=*/{}, new_constraints);
    ReplaceApplyIndexingOp(rewriter, indexing_op, new_operands,
                           new_indexing_map);
    return success();
  }
};

int64_t GetOperandIndex(SymbolicExpr expr, int64_t num_dims) {
  return IsDimension(expr, num_dims)
             ? GetDimensionIndex(expr, num_dims)
             : num_dims + GetSymbolIndex(expr, num_dims);
}

// Folds constant and dim/symbol expression results.
struct FoldApplyIndexingResults
    : public mlir::OpRewritePattern<ApplyIndexingOp> {
  using OpRewritePattern<ApplyIndexingOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ApplyIndexingOp indexing_op,
                                PatternRewriter& rewriter) const override {
    Location loc = indexing_op.getLoc();
    IndexingMap indexing_map = indexing_op.getIndexingMap();
    if (indexing_map.IsKnownEmpty()) {
      return rewriter.notifyMatchFailure(indexing_op,
                                         "Domain of the indexing map is empty");
    }
    SymbolicMap symbolic_map = indexing_map.GetSymbolicMap();
    unsigned num_results = symbolic_map.GetNumResults();
    SmallVector<SymbolicExpr, 4> new_exprs;
    new_exprs.reserve(num_results);
    SmallVector<Value, 4> new_values;
    new_values.reserve(num_results);
    for (mlir::OpResult opresult : indexing_op->getOpResults()) {
      if (opresult.use_empty()) {
        new_values.push_back(arith::ConstantIndexOp::create(rewriter, loc, 0));
        continue;
      }

      unsigned id = opresult.getResultNumber();
      SymbolicExpr result_expr = symbolic_map.GetResult(id);
      if (result_expr.GetType() == SymbolicExprType::kConstant) {
        new_values.push_back(arith::ConstantIndexOp::create(
            rewriter, loc, result_expr.GetValue()));
        continue;
      }
      if (result_expr.GetType() == SymbolicExprType::kVariable) {
        Value operand = indexing_op.getOperand(
            GetOperandIndex(result_expr, symbolic_map.GetNumDims()));
        if (CanFoldVariableResult(indexing_op, operand)) {
          new_values.push_back(operand);
          continue;
        }
      }
      new_exprs.push_back(result_expr);
      new_values.push_back(Value{});
    }
    if (new_exprs.size() == num_results) {
      return rewriter.notifyMatchFailure(
          indexing_op, "No constant or dim/symbol expression found");
    }
    SymbolicMap new_symbolic_map = SymbolicMap::Get(
        symbolic_map.GetSymbolicExprContext(), symbolic_map.GetNumDims(),
        symbolic_map.GetNumSymbols(), std::move(new_exprs));
    IndexingMap new_indexing_map(new_symbolic_map, indexing_map.GetDimVars(),
                                 indexing_map.GetRangeVars(),
                                 indexing_map.GetRTVars(),
                                 indexing_map.GetSymbolicConstraints());
    auto new_indexing_op = ApplyIndexingOp::create(
        rewriter, loc, indexing_op.getOperands(), new_indexing_map);
    for (int new_result_id = 0, new_indexing_op_result_id = 0;
         new_result_id < new_values.size(); ++new_result_id) {
      auto& new_value = new_values[new_result_id];
      if (new_value) continue;
      new_value = new_indexing_op.getResult(new_indexing_op_result_id++);
    }
    rewriter.replaceOp(indexing_op, new_values);
    return success();
  }
};

}  // namespace

void ApplyIndexingOp::getCanonicalizationPatterns(
    mlir::RewritePatternSet& results, MLIRContext* context) {
  results.add<FoldApplyIndexingOperands, FoldApplyIndexingResults,
              FoldApplyIndexingSequence, MoveSymbolsToDims,
              RemoveUnusedVariables, SimplifyIndexingMap>(context);
}

mlir::LogicalResult ApplyIndexingOp::fold(
    FoldAdaptor adaptor, llvm::SmallVectorImpl<mlir::OpFoldResult>& results) {
  auto map = getSymbolicMap();
  mlir::ImplicitLocOpBuilder builder(getLoc(), getContext());
  for (auto expr : map.GetResults()) {
    if (expr.GetType() == SymbolicExprType::kVariable) {
      Value operand = getOperand(GetOperandIndex(expr, map.GetNumDims()));
      if (!CanFoldVariableResult(*this, operand)) {
        results.clear();
        return failure();
      }
      results.push_back(operand);
    } else if (expr.GetType() == SymbolicExprType::kConstant) {
      results.push_back(builder.getIndexAttr(expr.GetValue()));
    } else {
      results.clear();
      return failure();
    }
  }
  return success();
}

//===----------------------------------------------------------------------===//
// AtomicStoreOp
//===----------------------------------------------------------------------===//

namespace {

bool IsSupportedAtomicElementType(Type elem_type) {
  if (elem_type.isSignlessInteger()) {
    unsigned width = elem_type.getIntOrFloatBitWidth();
    return llvm::isPowerOf2_32(width) && width <= 128;
  }
  if (mlir::isa<mlir::FloatType>(elem_type)) {
    unsigned width = elem_type.getIntOrFloatBitWidth();
    return width == 4 || width == 6 || width == 8 || width == 16 ||
           width == 32 || width == 64 || width == 128;
  }
  if (auto complex_ty = mlir::dyn_cast<mlir::ComplexType>(elem_type)) {
    return complex_ty.getElementType().isF32() ||
           complex_ty.getElementType().isF64();
  }
  return false;
}

LogicalResult VerifyMinorToMajorEncoding(
    mlir::Operation* op, RankedTensorType tensor_type,
    int64_t* physical_minor_dim = nullptr) {
  int64_t rank = tensor_type.getRank();
  if (physical_minor_dim != nullptr) {
    *physical_minor_dim = rank - 1;
  }
  mlir::Attribute encoding = tensor_type.getEncoding();
  if (!encoding) {
    return success();
  }
  auto layout = mlir::dyn_cast<mlir::DenseIntElementsAttr>(encoding);
  auto layout_type =
      layout ? mlir::dyn_cast<RankedTensorType>(layout.getType()) : nullptr;
  if (!layout_type || layout_type.getRank() != 1 ||
      !layout_type.getElementType().isSignlessInteger(64) ||
      (layout.isSplat() && rank > 1) || layout.getNumElements() != rank) {
    return op->emitOpError(
        "expected tensor layout encoding to be a 1D i64 minor to major "
        "permutation matching tensor rank");
  }
  llvm::SmallVector<int64_t> dims =
      llvm::to_vector(layout.getValues<int64_t>());
  if (!IsPermutation(dims)) {
    return op->emitOpError(
        "expected tensor layout encoding to be a permutation of [0, rank)");
  }
  if (physical_minor_dim != nullptr && !dims.empty()) {
    *physical_minor_dim = dims[0];
  }
  return success();
}

}  // namespace

void AtomicStoreOp::getAsmResultNames(
    llvm::function_ref<void(mlir::Value, mlir::StringRef)> setNameFn) {
  setNameFn(getResult(), "atomic_store");
}

LogicalResult AtomicStoreOp::verify() {
  if (Region* parent = (*this)->getParentRegion();
      parent && !mlir::mayHaveSSADominance(*parent)) {
    return emitOpError("must reside in an SSACFG region");
  }
  RankedTensorType dest_type = getDest().getType();
  if (static_cast<int64_t>(getIndices().size()) != dest_type.getRank()) {
    return emitOpError("indices count must match dest rank");
  }
  if (!mlir::ShapedType::tryGetNumElements(dest_type.getShape()).has_value()) {
    return emitOpError("dest tensor element count overflows int64");
  }
  if (!IsSupportedAtomicElementType(dest_type.getElementType())) {
    return emitOpError(
        "expected signless integer, float, or complex float element type");
  }
  return VerifyMinorToMajorEncoding(getOperation(), dest_type);
}

//===----------------------------------------------------------------------===//
// AtomicRMWOp
//===----------------------------------------------------------------------===//

void AtomicRMWOp::getAsmResultNames(
    llvm::function_ref<void(mlir::Value, mlir::StringRef)> setNameFn) {
  setNameFn(getResult(), "atomic_rmw");
}

SmallVector<Region*> AtomicRMWOp::getLoopRegions() {
  return {&getComputation()};
}

void AtomicRMWOp::build(OpBuilder& builder, OperationState& result,
                        Value tensor, ValueRange ivs) {
  build(builder, result, tensor, ivs,
        mlir::cast<mlir::RankedTensorType>(tensor.getType()).getElementType());
}

void AtomicRMWOp::build(OpBuilder& builder, OperationState& result,
                        Value tensor, ValueRange ivs, Type block_arg_type) {
  OpBuilder::InsertionGuard g(builder);
  result.addOperands(tensor);
  result.addOperands(ivs);
  result.addTypes(tensor.getType());

  Region* body = result.addRegion();
  builder.createBlock(body);
  body->addArgument(block_arg_type, tensor.getLoc());
}

LogicalResult AtomicRMWOp::verify() {
  if (Region* parent = (*this)->getParentRegion();
      parent && !mlir::mayHaveSSADominance(*parent)) {
    return emitOpError("must reside in an SSACFG region");
  }
  RankedTensorType input_type = getInput().getType();
  if (static_cast<int64_t>(getIndices().size()) != input_type.getRank()) {
    return emitOpError("indices count must match input rank");
  }
  std::optional<int64_t> num_elements =
      mlir::ShapedType::tryGetNumElements(input_type.getShape());
  if (!num_elements.has_value()) {
    return emitOpError("input tensor element count overflows int64");
  }
  Type result_elem_type = input_type.getElementType();
  if (!IsSupportedAtomicElementType(result_elem_type)) {
    return emitOpError(
        "expected signless integer, float, or complex float element type");
  }
  int64_t minor_dim = input_type.getRank() - 1;
  if (failed(
          VerifyMinorToMajorEncoding(getOperation(), input_type, &minor_dim))) {
    return failure();
  }
  Block* body = getBody();
  if (body->getNumArguments() != 1) {
    return emitOpError("expected body block to have a single argument");
  }
  if (!body->mightHaveTerminator()) {
    return emitOpError("expected non empty body terminated by xla.yield");
  }
  auto yield_op = mlir::dyn_cast<YieldOp>(body->getTerminator());
  if (!yield_op) {
    return emitOpError("expected body to be terminated by xla.yield");
  }
  Type body_arg_type = getCurrentValue().getType();
  if (yield_op.getNumOperands() != 1 ||
      yield_op.getOperand(0).getType() != body_arg_type) {
    return emitOpError(
        "mismatch in the block argument type and the yielded type");
  }
  if (auto vector_type = mlir::dyn_cast<mlir::VectorType>(body_arg_type)) {
    if (vector_type.getRank() != 1 || vector_type.isScalable()) {
      return emitOpError(
          "expected a fixed length 1D vector type for the block argument");
    }
    if (result_elem_type != vector_type.getElementType()) {
      return emitOpError(
          "mismatch in the result element type and the block argument vector "
          "element type");
    }
    if (input_type.getRank() < 1 || minor_dim < 0 ||
        minor_dim >= input_type.getRank() ||
        input_type.getDimSize(minor_dim) < vector_type.getNumElements() ||
        *num_elements < vector_type.getNumElements()) {
      return emitOpError(
          "vector block argument exceeds input tensor minor dimension");
    }
  } else if (result_elem_type != body_arg_type) {
    return emitOpError(
        "mismatch in the result element type and the block argument type");
  }
  return success();
}

mlir::OpFoldResult AtomicRMWOp::fold(FoldAdaptor adaptor) {
  if (!getComputation().hasOneBlock() || getInput() == getResult()) {
    return {};
  }
  Block* body = getBody();
  if (body->getNumArguments() != 1 || !body->mightHaveTerminator()) {
    return {};
  }
  auto yield_op = mlir::dyn_cast<YieldOp>(body->getTerminator());
  if (!yield_op || yield_op.getNumOperands() != 1) {
    return {};
  }
  if (yield_op.getOperand(0) == getCurrentValue() &&
      llvm::all_of(body->without_terminator(), [](mlir::Operation& op) {
        return mlir::wouldOpBeTriviallyDead(&op);
      })) {
    return getInput();
  }
  return {};
}

namespace {

bool CanHoistFromAtomicRMW(AtomicRMWOp atomic_op, mlir::Operation* candidate) {
  if (candidate->hasTrait<mlir::OpTrait::IsTerminator>() ||
      !mlir::isPure(candidate)) {
    return false;
  }
  mlir::WalkResult walk_result =
      candidate->walk([&](mlir::Operation* nested_op) {
        for (Value operand : nested_op->getOperands()) {
          Region* def_region = operand.getParentRegion();
          if (def_region && def_region->isAttached() &&
              candidate->isAncestor(def_region->getParentOp())) {
            continue;
          }
          if (!atomic_op.isDefinedOutsideOfLoop(operand)) {
            return mlir::WalkResult::interrupt();
          }
        }
        return mlir::WalkResult::advance();
      });
  return !walk_result.wasInterrupted();
}

// Hoists operations independent of `getCurrentValue()` out of `xla.atomic_rmw`
// and erases unused operations without side effects inside the region.
struct SimplifyAtomicRMWBody : public mlir::OpRewritePattern<AtomicRMWOp> {
  explicit SimplifyAtomicRMWBody(MLIRContext* context)
      : OpRewritePattern<AtomicRMWOp>(context, /*benefit=*/3) {}

  LogicalResult matchAndRewrite(AtomicRMWOp op,
                                PatternRewriter& rewriter) const override {
    Block* body = op.getBody();
    bool has_simplification =
        llvm::any_of(body->without_terminator(), [&](mlir::Operation& body_op) {
          return CanHoistFromAtomicRMW(op, &body_op) ||
                 (body_op.use_empty() &&
                  mlir::wouldOpBeTriviallyDead(&body_op));
        });
    if (!has_simplification) {
      return rewriter.notifyMatchFailure(
          op, "no hoistable or dead operations in atomic_rmw body");
    }

    rewriter.modifyOpInPlace(op, [&]() {
      for (mlir::Operation& candidate :
           llvm::make_early_inc_range(body->without_terminator())) {
        if (CanHoistFromAtomicRMW(op, &candidate)) {
          rewriter.moveOpBefore(&candidate, op);
        }
      }

      for (mlir::Operation* curr = body->getTerminator()->getPrevNode();
           curr != nullptr;) {
        mlir::Operation* prev = curr->getPrevNode();
        if (curr->use_empty() && mlir::wouldOpBeTriviallyDead(curr)) {
          rewriter.eraseOp(curr);
        }
        curr = prev;
      }
    });
    return success();
  }
};

// Converts an `xla.atomic_rmw` whose yielded value does not depend on
// `getCurrentValue()` into an explicit `xla.atomic_store`.
struct ConvertInvariantAtomicRMWToStore
    : public mlir::OpRewritePattern<AtomicRMWOp> {
  explicit ConvertInvariantAtomicRMWToStore(MLIRContext* context)
      : OpRewritePattern<AtomicRMWOp>(context, /*benefit=*/2) {}

  LogicalResult matchAndRewrite(AtomicRMWOp op,
                                PatternRewriter& rewriter) const override {
    Value yielded = op.getBody()->getTerminator()->getOperand(0);
    RankedTensorType input_type = op.getInput().getType();
    if (!op.isDefinedOutsideOfLoop(yielded) ||
        yielded.getType() != input_type.getElementType() ||
        !llvm::all_of(op.getBody()->without_terminator(),
                      [](mlir::Operation& body_op) {
                        return mlir::wouldOpBeTriviallyDead(&body_op);
                      })) {
      return rewriter.notifyMatchFailure(
          op,
          "body has side effects or yielded value is not an invariant scalar");
    }
    auto store = AtomicStoreOp::create(rewriter, op.getLoc(), yielded,
                                       op.getInput(), op.getIndices());
    rewriter.replaceOp(op, store.getResult());
    return success();
  }
};

}  // namespace

void AtomicRMWOp::getCanonicalizationPatterns(mlir::RewritePatternSet& results,
                                              MLIRContext* context) {
  results.add<SimplifyAtomicRMWBody, ConvertInvariantAtomicRMWToStore>(context);
}

//===----------------------------------------------------------------------===//
// PureCallOp
//===----------------------------------------------------------------------===//

void PureCallOp::getAsmResultNames(
    llvm::function_ref<void(mlir::Value, mlir::StringRef)> setNameFn) {
  for (auto result : getResults()) {
    setNameFn(result, "pure_call");
  }
}

//===----------------------------------------------------------------------===//
// LoopOp
//===----------------------------------------------------------------------===//

void LoopOp::getAsmResultNames(
    llvm::function_ref<void(mlir::Value, mlir::StringRef)> setNameFn) {
  for (auto result : getResults()) {
    setNameFn(result, "xla_loop");
  }
}

void LoopOp::getAsmBlockArgumentNames(mlir::Region& region,
                                      mlir::OpAsmSetValueNameFn setFn) {
  // i, j, k, l, m, n, n_0, n_1, ...
  char iv_name = 'i';
  for (auto iv : getInductionVars()) {
    setFn(iv, std::string{iv_name});
    if (iv_name <= 'n') {
      ++iv_name;
    }
  }
  // ra, rb, rc, rd, ..., rz, rz_0, ...
  std::string map_result_name = "ra";
  char map_result_char = 'a';
  for (auto map_result : getIndexingMapResults()) {
    setFn(map_result, map_result_name);
    if (map_result_char <= 'z') {
      ++map_result_char;
      map_result_name[1] = map_result_char;
    }
  }
  for (auto iv : getRegionIterArgs()) {
    setFn(iv, "iter");
  }
}

void LoopOp::build(OpBuilder& builder, OperationState& result,
                   IndexingMapAttr indexing_map_attr, ValueRange dims,
                   ValueRange inits, BodyBuilderFn bodyBuilder) {
  OpBuilder::InsertionGuard guard(builder);

  int64_t num_ivs = indexing_map_attr.getRangeVars().size();
  int64_t num_indexing_map_results =
      indexing_map_attr.getIndexingMap().GetNumResults();
  int64_t num_inits = inits.size();
  result.addOperands(dims);
  result.addOperands(inits);
  result.addTypes(TypeRange(inits));
  Block* body_block = builder.createBlock(result.addRegion());
  // Add induction variables and indexing map results block args.
  for (int i = 0, e = num_ivs + num_indexing_map_results; i < e; ++i) {
    body_block->addArgument(builder.getIndexType(), result.location);
  }
  // Add iteration arguments block args.
  for (auto init_type : TypeRange(inits)) {
    body_block->addArguments(init_type, result.location);
  }
  mlir::OperationName opname(LoopOp::getOperationName(), builder.getContext());
  result.addAttribute(LoopOp::getIndexingMapAttrAttrName(opname),
                      indexing_map_attr);
  result.addAttribute(
      LoopOp::getOperandSegmentSizesAttrName(opname),
      builder.getDenseI32ArrayAttr({static_cast<int32_t>(dims.size()),
                                    static_cast<int32_t>(inits.size())}));
  if (bodyBuilder) {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(body_block);
    bodyBuilder(
        builder, result.location,
        body_block->getArguments().take_front(num_ivs),
        body_block->getArguments().drop_front(num_ivs).drop_back(num_inits),
        body_block->getArguments().take_back(num_inits));
  }
}

void LoopOp::build(OpBuilder& builder, OperationState& result,
                   const IndexingMap& indexing_map, ValueRange dims,
                   ValueRange inits, BodyBuilderFn bodyBuilder) {
  build(builder, result,
        IndexingMapAttr::get(builder.getContext(), indexing_map), dims, inits,
        bodyBuilder);
}

ParseResult LoopOp::parse(OpAsmParser& parser, OperationState& result) {
  SmallVector<OpAsmParser::Argument, 4> region_args, ivs, map_results,
      iter_args;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> dim_operands;

  // Parse the dimension values.
  auto* ctx = parser.getContext();
  OpBuilder b(ctx);
  Type index_type = b.getIndexType();
  if (parser.parseOperandList(dim_operands, OpAsmParser::Delimiter::Paren) ||
      parser.resolveOperands(dim_operands, index_type, result.operands))
    return failure();
  // Parse the induction variables.
  if (parser.parseArgumentList(ivs, OpAsmParser::Delimiter::Square))
    return failure();
  for (auto iv : ivs) {
    region_args.push_back(iv);
    region_args.back().type = index_type;
  }

  // Parse the indexing map results variables.
  if (parser.parseArrow() ||
      parser.parseArgumentList(map_results, OpAsmParser::Delimiter::Paren))
    return failure();
  for (auto map_result : map_results) {
    region_args.push_back(map_result);
    region_args.back().type = index_type;
  }

  // Parse the indexing map attribute.
  IndexingMapAttr indexing_map_attr;
  if (parser.parseKeyword("in") ||
      parser.parseAttribute(indexing_map_attr, "indexing_map_attr",
                            result.attributes)) {
    return failure();
  }

  // Parse the arguments.
  SmallVector<OpAsmParser::UnresolvedOperand, 4> init_operands;
  if (parser.parseKeyword("iter_args") ||
      parser.parseAssignmentList(iter_args, init_operands) ||
      parser.parseArrowTypeList(result.types) ||
      parser.resolveOperands(init_operands, result.types, parser.getNameLoc(),
                             result.operands))
    return failure();

  for (auto [index, iter_arg] : llvm::enumerate(iter_args)) {
    region_args.push_back(iter_arg);
    region_args.back().type = result.types[index];
  }

  if (region_args.size() !=
      result.types.size() + ivs.size() + map_results.size()) {
    return parser.emitError(
        parser.getNameLoc(),
        "mismatch in number of induction variables + loop-carried values  + "
        "number of indexing map results variables and the number of results");
  }

  // Parse the body region.
  Region* body = result.addRegion();
  if (parser.parseRegion(*body, region_args)) return failure();
  LoopOp::ensureTerminator(*body, b, result.location);

  // Add the necessary attributes.
  result.addAttribute(
      LoopOp::getOperandSegmentSizeAttr(),
      b.getDenseI32ArrayAttr({static_cast<int32_t>(dim_operands.size()),
                              static_cast<int32_t>(iter_args.size())}));

  // Parse the optional attribute list
  if (parser.parseOptionalAttrDict(result.attributes)) return failure();

  return success();
}

void LoopOp::print(OpAsmPrinter& p) {
  p << " (" << getDims() << ")[" << getInductionVars() << "] -> ("
    << getIndexingMapResults() << ") in " << getIndexingMapAttr()
    << " iter_args(";
  llvm::interleaveComma(
      llvm::zip(getRegionIterArgs(), getInits()), p,
      [&](auto it) { p << std::get<0>(it) << " = " << std::get<1>(it); });
  p << ") -> (" << getInits().getTypes() << ") ";
  p.printRegion(getRegion(), /*printEntryBlockArgs=*/false,
                /*printBlockTerminators=*/true);
  p.printOptionalAttrDict((*this)->getAttrs(),
                          /*elidedAttrs=*/{
                              getIndexingMapAttrAttrName(),
                              getOperandSegmentSizesAttrName(),
                          });
}

LogicalResult LoopOp::verify() {
  if (getInits().size() != getNumResults()) {
    return emitOpError("mismatch in number of loop-carried values and results");
  }
  IndexingMap indexing_map = getIndexingMap();
  if (indexing_map.GetRangeVarsCount() != getNumInductionVars()) {
    return emitOpError() << "mismatch in number of induction variables "
                         << getNumInductionVars()
                         << " and RangeVars in the indexing map "
                         << ToString(indexing_map);
  }
  if (indexing_map.GetDimVarsCount() != getDims().size()) {
    return emitOpError() << "mismatch in number of dims operands "
                         << getDims().size()
                         << " and DimVars in the indexing map "
                         << ToString(indexing_map);
  }
  for (auto [bb_arg, result_type, init] :
       llvm::zip(getRegionIterArgs(), getResultTypes(), getInits())) {
    if (bb_arg.getType() != result_type || init.getType() != result_type) {
      return emitOpError() << "block iter arg type = " << bb_arg.getType()
                           << ", result type = " << result_type
                           << " and init operand type = " << init.getType()
                           << " should match";
    }
  }
  return success();
}

IndexingMap LoopOp::getIndexingMap() {
  return getIndexingMapAttr().getIndexingMap();
}

namespace {
// This pattern is tasked to simplify loop(apply_indexing, ...) patterns to fold
// the apply_indexing ops into the loop op where it can. The pattern assumes
// that the apply_indexing ops have already been simplified via
// MoveSymbolsToDims pattern, which basically means that the producer
// apply_indexing ops should not have any symbols.
struct SimplifyLoopOfApplyIndexing : public mlir::OpRewritePattern<LoopOp> {
  using OpRewritePattern<LoopOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(LoopOp loop_op,
                                PatternRewriter& rewriter) const override {
    auto loop_indexing_map = loop_op.getIndexingMap();
    SymbolicExprContext* ctx = loop_indexing_map.GetSymbolicExprContext();
    int num_dims = loop_indexing_map.GetDimVarsCount();

    SmallVector<std::pair<int, ApplyIndexingOp>, 2> apply_indexing_ops;
    bool all_apply_indexing_operands_have_one_use = true;

    // Only consider dims.
    for (auto& operand : loop_op->getOpOperands().take_front(num_dims)) {
      if (auto producer = operand.get().getDefiningOp<ApplyIndexingOp>()) {
        // Producer should be canonicalized via MoveSymbolsToDims pattern.
        if (producer.getIndexingMap().GetSymbolCount() > 0) {
          continue;
        }
        apply_indexing_ops.push_back({operand.getOperandNumber(), producer});
        all_apply_indexing_operands_have_one_use &= producer->hasOneUse();
      }
    }
    if (apply_indexing_ops.empty()) {
      return rewriter.notifyMatchFailure(
          loop_op,
          "No loop(apply_indexing) patterns found. Note that producer "
          "apply_indexing should have already been simplified via "
          "MoveSymbolsToDims pattern.");
    }

    mlir::DenseMap<Value, SymbolicExpr> operand_exprs;
    for (auto& operand : loop_op->getOpOperands().take_front(num_dims)) {
      int operand_number = operand.getOperandNumber();
      operand_exprs[operand.get()] = CreateDimExpr(operand_number, ctx);
    }

    auto replacement = GetNewIndexingMapAfterFoldingSequence(
        loop_indexing_map, apply_indexing_ops, operand_exprs);

    if (!replacement.ok()) {
      return rewriter.notifyMatchFailure(loop_op,
                                         replacement.status().message());
    }

    if (!all_apply_indexing_operands_have_one_use &&
        !replacement->indexing_map.Simplify()) {
      return rewriter.notifyMatchFailure(
          loop_op, "Folded indexing map of the loop op was not simplified");
    }

    int new_num_dims = num_dims + replacement->added_dim_args.size();
    SmallVector<Value> aggregate_dims;
    aggregate_dims.reserve(new_num_dims);

    auto begin = loop_op.getOperands().begin();
    aggregate_dims.append(begin, begin + num_dims);
    aggregate_dims.append(replacement->added_dim_args);

    // Remove unused dims.
    SmallVector<Value, 4> used_dims;
    used_dims.reserve(aggregate_dims.size());
    auto used_dim_bit_vector = ~replacement->indexing_map.RemoveUnusedVars();
    for (auto used_dim_idx : used_dim_bit_vector.set_bits()) {
      if (used_dim_idx < new_num_dims) {
        used_dims.push_back(aggregate_dims[used_dim_idx]);
      }
    }

    auto new_loop_op =
        LoopOp::create(rewriter, loop_op.getLoc(), replacement->indexing_map,
                       used_dims, loop_op.getInits());
    Block* original_block = &loop_op.getRegion().front();
    Block* new_block = &new_loop_op.getRegion().front();
    rewriter.mergeBlocks(original_block, new_block, new_block->getArguments());
    rewriter.replaceOp(loop_op, new_loop_op.getResults());

    return success();
  }
};

// Folds dimensions that are constants.
// Only works on dimensions assuming as MoveSymbolsToDims has converted symbols
// and runtime variables already.
struct FoldConstantDimensions : public mlir::OpRewritePattern<LoopOp> {
  using OpRewritePattern<LoopOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(LoopOp loop_op,
                                PatternRewriter& rewriter) const override {
    auto loop_indexing_map = loop_op.getIndexingMap();
    SymbolicExprContext* ctx = loop_indexing_map.GetSymbolicExprContext();
    int num_dims = loop_indexing_map.GetDimVarsCount();

    SmallVector<Value, 4> used_operands;
    used_operands.reserve(num_dims);
    std::vector<IndexingMap::Variable> used_dim_vars;
    used_dim_vars.reserve(num_dims);
    SmallVector<SymbolicExpr, 4> dim_replacements;
    dim_replacements.reserve(num_dims);

    for (auto [operand, dim_var] :
         llvm::zip(loop_op->getOpOperands().take_front(num_dims),
                   loop_indexing_map.GetDimVars())) {
      auto range = GetRange(operand.get());
      // Note that if range is constant we have to check that it is within the
      // bounds of the dimension and can be safely replaced.
      if (range && range->IsPoint() && dim_var.bounds.Contains(range->lower)) {
        dim_replacements.push_back(CreateSymbolicConstant(range->lower, ctx));
      } else {
        dim_replacements.push_back(CreateDimExpr(used_dim_vars.size(), ctx));
        used_operands.push_back(operand.get());
        used_dim_vars.push_back(dim_var);
      }
    }

    if (used_dim_vars.size() == num_dims) {
      return rewriter.notifyMatchFailure(loop_op,
                                         "No constant dimensions found");
    }

    auto new_symbolic_map =
        loop_indexing_map.GetSymbolicMap().ReplaceDimsAndSymbols(
            dim_replacements, {}, used_dim_vars.size(),
            loop_indexing_map.GetSymbolCount());

    llvm::MapVector<SymbolicExpr, Interval> new_constraints;
    for (auto [expr, interval] : loop_indexing_map.GetSymbolicConstraints()) {
      new_constraints[expr.ReplaceVariables(dim_replacements)] = interval;
    }

    IndexingMap new_indexing_map(new_symbolic_map, std::move(used_dim_vars),
                                 loop_indexing_map.GetRangeVars(),
                                 loop_indexing_map.GetRTVars(),
                                 new_constraints);
    new_indexing_map.Simplify();

    auto new_loop_op =
        LoopOp::create(rewriter, loop_op.getLoc(), new_indexing_map,
                       used_operands, loop_op.getInits());

    Block* original_block = &loop_op.getRegion().front();
    Block* new_block = &new_loop_op.getRegion().front();
    rewriter.mergeBlocks(original_block, new_block, new_block->getArguments());
    rewriter.replaceOp(loop_op, new_loop_op.getResults());

    return success();
  }
};

}  // namespace

VariableConstraints GetConstraintsForVariables(const IndexingMap& map) {
  VariableConstraints result;
  int64_t num_dims = map.GetDimensionCount();
  result.constraints_for_dims.resize(num_dims);
  result.constraints_for_symbols.resize(map.GetSymbolCount());
  for (const auto& constraint : map.GetSymbolicConstraints()) {
    constraint.first.Walk([&](SymbolicExpr leaf) {
      if (IsDimension(leaf, num_dims)) {
        result.constraints_for_dims[GetDimensionIndex(leaf, num_dims)].insert(
            constraint);
      } else if (IsSymbol(leaf, num_dims)) {
        result.constraints_for_symbols[GetSymbolIndex(leaf, num_dims)].insert(
            constraint);
      }
    });
  }
  return result;
}

// Parses a comma-separated list of operands, ex: %d1, %d2.
ParseResult parseOperands(
    OpAsmParser& parser,
    SmallVector<OpAsmParser::UnresolvedOperand, 4>* operands) {
  OpAsmParser::UnresolvedOperand operand;
  return parser.parseCommaSeparatedList(
      [&]() { return parser.parseOperand(operands->emplace_back()); });
}

std::optional<IndexingMap> parseChainOfStringsAsIndexingMap(
    mlir::AsmParser& parser) {
  mlir::StringAttr indexing_map_attr;
  std::string indexing_map_str;
  while (parser.parseOptionalAttribute(indexing_map_attr).has_value()) {
    indexing_map_str.append(indexing_map_attr.getValue());
  }
  return ParseIndexingMap(indexing_map_str,
                          GetSymbolicExprContext(parser.getContext()));
}

void LoopOp::getCanonicalizationPatterns(mlir::RewritePatternSet& results,
                                         MLIRContext* context) {
  results.add<FoldConstantDimensions, SimplifyLoopOfApplyIndexing>(context);
}

void SetBackendKind(mlir::MLIRContext* context, mlir::func::FuncOp fn,
                    xla::BackendKind backend_kind) {
  fn->setAttr(xla::BackendKindAttr::name,
              xla::BackendKindAttr::get(context, backend_kind));
}

std::optional<xla::BackendKind> GetBackendKind(mlir::func::FuncOp fn) {
  auto backend_attr =
      fn->getAttrOfType<xla::BackendKindAttr>(xla::BackendKindAttr::name);
  if (!backend_attr) {
    return std::nullopt;
  }
  return backend_attr.getValue();
}

LogicalResult CopySliceOp::verify() {
  RankedTensorType src_type = getSrc().getType();
  RankedTensorType dest_type = getDest().getType();
  if (getResult().getType() != dest_type) {
    return emitOpError("result type must match dest type");
  }
  if (src_type.getElementType() != dest_type.getElementType()) {
    return emitOpError("src and dest element types must match");
  }
  if (static_cast<int64_t>(getSrcIndices().size()) != src_type.getRank()) {
    return emitOpError("src_indices count must match src rank");
  }
  if (static_cast<int64_t>(getDestIndices().size()) != dest_type.getRank()) {
    return emitOpError("dest_indices count must match dest rank");
  }
  if (static_cast<int64_t>(getNumElements()) < 0) {
    return emitOpError("num_elements must be non-negative");
  }
  return success();
}

LogicalResult LinearExtractOp::verify() {
  if (getTensor().getType().getRank() < 1) {
    return emitOpError("tensor must have rank at least 1");
  }
  return success();
}

LogicalResult LinearInsertOp::verify() {
  if (getTensor().getType().getRank() < 1) {
    return emitOpError("tensor must have rank at least 1");
  }
  return success();
}

LogicalResult GetDynamicDimSizeOp::verify() {
  if (static_cast<int64_t>(getDim()) < 0) {
    return emitOpError("dim must be non-negative");
  }
  return success();
}

LogicalResult SetDynamicDimSizeOp::verify() {
  if (static_cast<int64_t>(getDim()) < 0) {
    return emitOpError("dim must be non-negative");
  }
  return success();
}

}  // namespace xla

#define GET_OP_CLASSES
#include "xla/codegen/emitters/ir/xla_ops.cc.inc"
