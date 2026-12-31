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

#include <algorithm>
#include <cstdint>
#include <memory>  // IWYU pragma: keep
#include <numeric>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/LogicalResult.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"  // IWYU pragma: keep
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"  // IWYU pragma: keep
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/transforms/passes.h"  // IWYU pragma: keep
#include "xla/codegen/xtile/ir/xtile_dialect.h"  // IWYU pragma: keep
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"

namespace xla::xtile {

#define GEN_PASS_DEF_LOWERBATCHPASS
#include "xla/codegen/xtile/ir/transforms/passes.h.inc"

namespace {

namespace ms = ::mlir::stablehlo;

using ::mlir::ArrayRef;
using ::mlir::ImplicitLocOpBuilder;
using ::mlir::LogicalResult;
using ::mlir::Operation;
using ::mlir::PatternRewriter;
using ::mlir::RankedTensorType;
using ::mlir::SmallVector;
using ::mlir::Type;
using ::mlir::Value;

// Represents an `index`-typed scalar that varies across batch elements
// `(k0, ..., kN)`:
//   `base + sum_d(window_steps[d] * k_d) + tensor_offset[k0, ..., kN]`.
// Either `base` or `tensor_offset` may be null (meaning 0).
struct BatchedIndex {
  Value base;
  SmallVector<int64_t> window_steps;
  TensorValue tensor_offset;
};

struct BatchShape {
  ArrayRef<int64_t> padded_sizes;
  ArrayRef<int64_t> logical_sizes;
  int64_t rank() const { return padded_sizes.size(); }
};

bool HasNonZeroWindowStep(ArrayRef<int64_t> steps) {
  return llvm::any_of(steps, [](int64_t step) { return step != 0; });
}

bool HasIndexType(Type type) {
  return mlir::getElementTypeOrSelf(type).isIndex();
}

bool IsBatchedValue(Value v) {
  return mlir::isa_and_nonnull<ShrinkShapeOp, GenerateIndexTensorOp>(
      v.getDefiningOp());
}

std::optional<BatchShape> GetBatchShape(Value v) {
  if (auto shrink = v.getDefiningOp<ShrinkShapeOp>()) {
    ArrayRef<int64_t> logical = shrink.getSizes();
    return BatchShape{
        .padded_sizes =
            shrink.getInput().getType().getShape().take_front(logical.size()),
        .logical_sizes = logical,
    };
  }
  if (auto gen = v.getDefiningOp<GenerateIndexTensorOp>()) {
    return BatchShape{
        .padded_sizes = gen.getPaddedSizes(),
        .logical_sizes = gen.getSizes(),
    };
  }
  return std::nullopt;
}

std::optional<BatchShape> GetBatchShape(mlir::ValueRange values) {
  for (Value v : values) {
    if (std::optional<BatchShape> shape = GetBatchShape(v)) {
      return shape;
    }
  }
  return std::nullopt;
}

std::optional<BatchShape> GetBatchShape(Operation* op) {
  return GetBatchShape(op->getOperands());
}

// Bridge ops carry no batch identity, so nested `xtile.batch` ops must lower
// strictly inner-to-outer before an enclosing batch expands.
bool HasNestedBatchOrBridgeOp(BatchOp batch) {
  return batch.getBody()
      .walk([](Operation* op) {
        return mlir::isa<BatchOp, ShrinkShapeOp, ExtendShapeOp,
                         GenerateIndexTensorOp>(op)
                   ? mlir::WalkResult::interrupt()
                   : mlir::WalkResult::advance();
      })
      .wasInterrupted();
}

std::optional<BatchShape> GetCapturedBatchShape(
    mlir::MutableArrayRef<mlir::Region> regions) {
  llvm::SetVector<Value> captures;
  mlir::getUsedValuesDefinedAbove(regions, captures);
  return GetBatchShape(captures.getArrayRef());
}

bool DependsOnBatchBridge(Value v, llvm::SmallDenseSet<Value>& visited) {
  if (!visited.insert(v).second) {
    return false;
  }
  Operation* def = v.getDefiningOp();
  if (!def) {
    auto arg = mlir::dyn_cast<mlir::BlockArgument>(v);
    if (!arg) {
      return false;
    }
    auto for_op =
        mlir::dyn_cast_or_null<mlir::scf::ForOp>(arg.getOwner()->getParentOp());
    if (!for_op || arg.getArgNumber() == 0 || for_op.getNumResults() == 0) {
      return false;
    }
    return DependsOnBatchBridge(for_op.getResult(0), visited);
  }
  if (mlir::isa<ExtendShapeOp>(def)) {
    return false;
  }
  if (mlir::isa<ShrinkShapeOp, GenerateIndexTensorOp>(def)) {
    return true;
  }
  if (llvm::any_of(def->getOperands(), [&](Value operand) {
        return DependsOnBatchBridge(operand, visited);
      })) {
    return true;
  }
  if (def->getNumRegions() > 0) {
    for (mlir::Region& region : def->getRegions()) {
      for (mlir::Block& block : region) {
        if (auto yield =
                mlir::dyn_cast<mlir::scf::YieldOp>(block.getTerminator())) {
          if (llvm::any_of(yield.getOperands(), [&](Value yielded) {
                return DependsOnBatchBridge(yielded, visited);
              })) {
            return true;
          }
        }
      }
    }
    llvm::SetVector<Value> captures;
    mlir::getUsedValuesDefinedAbove(def->getRegions(), captures);
    return llvm::any_of(captures, [&](Value cap) {
      return DependsOnBatchBridge(cap, visited);
    });
  }
  return false;
}

bool HasPendingBatchedInput(mlir::ValueRange values) {
  llvm::SmallDenseSet<Value> visited;
  for (Value v : values) {
    if (auto gen = v.getDefiningOp<GenerateIndexTensorOp>()) {
      if (gen.getBase() && DependsOnBatchBridge(gen.getBase(), visited)) {
        return true;
      }
      continue;
    }
    if (!v.getDefiningOp<ShrinkShapeOp>() && DependsOnBatchBridge(v, visited)) {
      return true;
    }
  }
  return false;
}

std::optional<BatchShape> GetYieldedBatchShape(
    mlir::MutableArrayRef<mlir::Region> regions) {
  for (mlir::Region& region : regions) {
    for (mlir::Block& block : region) {
      if (auto yield =
              mlir::dyn_cast<mlir::scf::YieldOp>(block.getTerminator())) {
        if (std::optional<BatchShape> shape =
                GetBatchShape(yield.getOperands())) {
          return shape;
        }
      }
    }
  }
  return std::nullopt;
}

bool HasBatchedCapture(mlir::MutableArrayRef<mlir::Region> regions) {
  llvm::SetVector<Value> captures;
  mlir::getUsedValuesDefinedAbove(regions, captures);
  return llvm::any_of(captures, IsBatchedValue);
}

TensorValue MakeIotaI32(ImplicitLocOpBuilder& b, int64_t size) {
  auto iota_type = RankedTensorType::get({size}, b.getI32Type());
  return mlir::cast<TensorValue>(
      ms::IotaOp::create(b, iota_type, 0).getResult());
}

RankedTensorType PrependBatchDims(Type type, ArrayRef<int64_t> padded_sizes) {
  if (auto tensor_type = mlir::dyn_cast<RankedTensorType>(type)) {
    SmallVector<int64_t> shape(padded_sizes.begin(), padded_sizes.end());
    llvm::append_range(shape, tensor_type.getShape());
    return RankedTensorType::get(shape, tensor_type.getElementType());
  }
  return RankedTensorType::get(padded_sizes, type);
}

bool IsZeroIndex(Value value) {
  return !value || mlir::matchPattern(value, mlir::m_Zero());
}

Value MakeIndexOrZero(ImplicitLocOpBuilder& b, Value value) {
  if (value) {
    return value;
  }
  return CreateConst(b, b.getIndexType(), 0);
}

Value AddIndexValues(ImplicitLocOpBuilder& b, Value lhs, Value rhs) {
  if (IsZeroIndex(lhs)) {
    return IsZeroIndex(rhs) ? Value() : rhs;
  }
  if (IsZeroIndex(rhs)) {
    return lhs;
  }
  return mlir::arith::AddIOp::create(b, lhs, rhs);
}

Value SubIndexValues(ImplicitLocOpBuilder& b, Value lhs, Value rhs) {
  if (IsZeroIndex(rhs)) {
    return IsZeroIndex(lhs) ? Value() : lhs;
  }
  return mlir::arith::SubIOp::create(b, MakeIndexOrZero(b, lhs), rhs);
}

Value ScaleIndexValue(ImplicitLocOpBuilder& b, Value value, int64_t scale) {
  if (scale == 0 || IsZeroIndex(value)) {
    return Value();
  }
  if (scale == 1) {
    return value;
  }
  return mlir::arith::MulIOp::create(b, value,
                                     CreateConst(b, b.getIndexType(), scale));
}

TensorValue BroadcastToBatch(ImplicitLocOpBuilder& b, Value value,
                             ArrayRef<int64_t> padded_sizes) {
  if (auto tensor_type = mlir::dyn_cast<RankedTensorType>(value.getType())) {
    RankedTensorType out_type = PrependBatchDims(tensor_type, padded_sizes);
    int64_t batch_rank = padded_sizes.size();
    SmallVector<int64_t> dims;
    dims.reserve(tensor_type.getRank());
    for (int64_t d = 0; d < tensor_type.getRank(); ++d) {
      dims.push_back(batch_rank + d);
    }
    return BroadcastInDims(b, mlir::cast<TensorValue>(value),
                           out_type.getShape(), dims);
  }
  return Splat(b, value, padded_sizes);
}

TensorValue Broadcast(ImplicitLocOpBuilder& b, TensorValue tensor,
                      RankedTensorType type) {
  int64_t rank = tensor.getType().getRank();
  if (type.getRank() == rank) {
    return tensor;
  }
  SmallVector<int64_t> dims;
  dims.reserve(rank);
  for (int64_t d = 0; d < rank; ++d) {
    dims.push_back(d);
  }
  return BroadcastInDims(b, tensor, type.getShape(), dims);
}

TensorValue AsBatchedTensor(ImplicitLocOpBuilder& b, Value v,
                            const BatchShape& shape) {
  if (auto shrink = v.getDefiningOp<ShrinkShapeOp>()) {
    return shrink.getInput();
  }
  // Emit `extend_shape` rather than broadcasting immediately so out-of-order
  // greedy rewriting cancels against `shrink_shape` if `v` lowers later.
  return mlir::cast<TensorValue>(
      ExtendShapeOp::create(
          b, PrependBatchDims(v.getType(), shape.padded_sizes), v)
          .getResult());
}

BatchedIndex ReadBatchedIndex(GenerateIndexTensorOp op) {
  ArrayRef<int64_t> steps = op.getWindowSteps();
  return BatchedIndex{
      .base = op.getBase(),
      .window_steps = SmallVector<int64_t>(steps.begin(), steps.end()),
      .tensor_offset = op.getTensorOffset(),
  };
}

BatchedIndex AsBatchedIndex(Value v, const BatchShape& shape) {
  if (auto idx_op = v.getDefiningOp<GenerateIndexTensorOp>()) {
    return ReadBatchedIndex(idx_op);
  }
  return BatchedIndex{.base = v,
                      .window_steps = SmallVector<int64_t>(shape.rank(), 0)};
}

Value MakeBatchedIndexOrBase(ImplicitLocOpBuilder& b, const BatchedIndex& idx,
                             const BatchShape& shape) {
  if (!HasNonZeroWindowStep(idx.window_steps) && !idx.tensor_offset) {
    return MakeIndexOrZero(b, idx.base);
  }
  return GenerateIndexTensorOp::create(b, idx.base, idx.tensor_offset,
                                       idx.window_steps, shape.padded_sizes,
                                       shape.logical_sizes);
}

void ReplaceWithShrinkShapes(PatternRewriter& rewriter, Operation* old_op,
                             mlir::ValueRange new_results,
                             const BatchShape& shape) {
  ImplicitLocOpBuilder b(old_op->getLoc(), rewriter);
  SmallVector<Value> shrinks;
  shrinks.reserve(new_results.size());
  for (auto [old_res, new_res] : llvm::zip(old_op->getResults(), new_results)) {
    shrinks.push_back(ShrinkShapeOp::create(b, old_res.getType(), new_res,
                                            shape.logical_sizes));
  }
  rewriter.replaceOp(old_op, shrinks);
}

// Casts a signless-integer tensor to `dst_elem` using bitwise `arith` ops so
// narrowing to `i1` truncates (matching `arith.index_cast`) rather than testing
// non-zero as `stablehlo.convert` would.
TensorValue CastIntTensor(ImplicitLocOpBuilder& b, TensorValue value,
                          Type dst_elem, bool is_unsigned = false) {
  Type src_elem = value.getType().getElementType();
  if (src_elem == dst_elem) {
    return value;
  }
  auto dst_type = RankedTensorType::get(value.getType().getShape(), dst_elem);
  if (src_elem.getIntOrFloatBitWidth() < dst_elem.getIntOrFloatBitWidth()) {
    Value extended =
        is_unsigned
            ? mlir::arith::ExtUIOp::create(b, dst_type, value).getResult()
            : mlir::arith::ExtSIOp::create(b, dst_type, value).getResult();
    return mlir::cast<TensorValue>(extended);
  }
  return mlir::cast<TensorValue>(
      mlir::arith::TruncIOp::create(b, dst_type, value).getResult());
}

TensorValue AddOffsetTensors(ImplicitLocOpBuilder& b, TensorValue lhs,
                             TensorValue rhs) {
  if (!lhs) {
    return rhs;
  }
  if (!rhs) {
    return lhs;
  }
  unsigned common_bw =
      std::max({64U, lhs.getType().getElementType().getIntOrFloatBitWidth(),
                rhs.getType().getElementType().getIntOrFloatBitWidth()});
  Type common = b.getIntegerType(common_bw);
  return mlir::cast<TensorValue>(
      mlir::arith::AddIOp::create(b, CastIntTensor(b, lhs, common),
                                  CastIntTensor(b, rhs, common))
          .getResult());
}

TensorValue ScaleOffsetTensor(ImplicitLocOpBuilder& b, TensorValue tensor,
                              int64_t scale) {
  if (!tensor || scale == 0) {
    return TensorValue();
  }
  if (scale == 1) {
    return tensor;
  }
  unsigned wide_bw =
      std::max(64U, tensor.getType().getElementType().getIntOrFloatBitWidth());
  Type wide_type = b.getIntegerType(wide_bw);
  tensor = CastIntTensor(b, tensor, wide_type);
  Value factor = CreateConst(b, wide_type, scale, tensor.getType().getShape());
  return mlir::cast<TensorValue>(
      mlir::arith::MulIOp::create(b, tensor, factor).getResult());
}

TensorValue MaterializeBatchedIndex(ImplicitLocOpBuilder& b,
                                    const BatchedIndex& idx,
                                    ArrayRef<int64_t> padded_sizes,
                                    Type target_elem_type = nullptr,
                                    bool is_unsigned_cast = false) {
  const bool has_arith =
      HasNonZeroWindowStep(idx.window_steps) || !IsZeroIndex(idx.base);
  if (idx.tensor_offset && !has_arith) {
    if (!target_elem_type) {
      return idx.tensor_offset;
    }
    TensorValue val = idx.tensor_offset;
    if (target_elem_type.getIntOrFloatBitWidth() > 64 &&
        val.getType().getElementType().getIntOrFloatBitWidth() < 64) {
      val = CastIntTensor(b, val, b.getI64Type());
    }
    bool unsigned_ext =
        is_unsigned_cast &&
        val.getType().getElementType().getIntOrFloatBitWidth() >= 64;
    return CastIntTensor(b, val, target_elem_type, unsigned_ext);
  }
  if (!idx.tensor_offset && IsZeroIndex(idx.base) && padded_sizes.size() == 1 &&
      idx.window_steps[0] == 1 &&
      (!target_elem_type || target_elem_type.getIntOrFloatBitWidth() <= 32)) {
    TensorValue iota = MakeIotaI32(b, padded_sizes[0]);
    return target_elem_type ? CastIntTensor(b, iota, target_elem_type) : iota;
  }
  unsigned arith_bw = 64;
  if (idx.tensor_offset) {
    arith_bw = std::max(
        arith_bw,
        idx.tensor_offset.getType().getElementType().getIntOrFloatBitWidth());
  }
  Type arith_type = b.getIntegerType(arith_bw);
  TensorValue result;
  if (idx.tensor_offset) {
    result = CastIntTensor(b, idx.tensor_offset, arith_type);
  }
  for (auto [d, step] : llvm::enumerate(idx.window_steps)) {
    if (step == 0) {
      continue;
    }
    TensorValue term =
        CastIntTensor(b, MakeIotaI32(b, padded_sizes[d]), arith_type);
    term = ScaleOffsetTensor(b, term, step);
    if (padded_sizes.size() > 1) {
      term = BroadcastInDims(b, term, padded_sizes, {static_cast<int64_t>(d)});
    }
    result = AddOffsetTensors(b, result, term);
  }
  if (!IsZeroIndex(idx.base)) {
    Value base_int =
        is_unsigned_cast && arith_bw > 64
            ? mlir::arith::IndexCastUIOp::create(b, arith_type, idx.base)
                  .getResult()
            : mlir::arith::IndexCastOp::create(b, arith_type, idx.base)
                  .getResult();
    result = AddOffsetTensors(b, result, Splat(b, base_int, padded_sizes));
  }
  if (!result) {
    result = CreateConst(b, arith_type, 0, padded_sizes);
  }
  return target_elem_type
             ? CastIntTensor(b, result, target_elem_type, is_unsigned_cast)
             : result;
}

bool HasUnsupportedEffects(Operation& op) {
  return op
      .walk([](Operation* nested) {
        if (mlir::isa<ExtractTileOp, GatherOp>(nested)) {
          return mlir::WalkResult::advance();
        }
        if (mlir::isa<InsertTileOp>(nested)) {
          return mlir::WalkResult::interrupt();
        }
        if (auto iface =
                mlir::dyn_cast<mlir::MemoryEffectOpInterface>(nested)) {
          SmallVector<mlir::MemoryEffects::EffectInstance> effects;
          iface.getEffects(effects);
          for (const auto& effect : effects) {
            if (mlir::isa<mlir::MemoryEffects::Write, mlir::MemoryEffects::Free,
                          mlir::MemoryEffects::Allocate>(effect.getEffect())) {
              return mlir::WalkResult::interrupt();
            }
          }
          return mlir::WalkResult::advance();
        }
        if (nested->hasTrait<mlir::OpTrait::HasRecursiveMemoryEffects>()) {
          return mlir::WalkResult::advance();
        }
        return mlir::WalkResult::interrupt();
      })
      .wasInterrupted();
}

struct LinearSplit {
  int64_t coeff = 0;
  SymbolicExpr rest;
};

std::optional<LinearSplit> ExtractLinearTerm(SymbolicExpr expr,
                                             VariableID var_id,
                                             SymbolicExpr zero) {
  if (!expr.IsFunctionOfVariable(var_id)) {
    return LinearSplit{.coeff = 0, .rest = expr};
  }
  switch (expr.GetType()) {
    case SymbolicExprType::kVariable:
      return LinearSplit{.coeff = 1, .rest = zero};
    case SymbolicExprType::kAdd: {
      std::optional<LinearSplit> lhs =
          ExtractLinearTerm(expr.GetLHS(), var_id, zero);
      std::optional<LinearSplit> rhs =
          ExtractLinearTerm(expr.GetRHS(), var_id, zero);
      if (!lhs || !rhs) {
        return std::nullopt;
      }
      return LinearSplit{.coeff = lhs->coeff + rhs->coeff,
                         .rest = lhs->rest + rhs->rest};
    }
    case SymbolicExprType::kMul: {
      SymbolicExpr lhs = expr.GetLHS();
      SymbolicExpr rhs = expr.GetRHS();
      if (std::optional<int64_t> c = lhs.TryGetConstantValue()) {
        std::optional<LinearSplit> split = ExtractLinearTerm(rhs, var_id, zero);
        if (!split) {
          return std::nullopt;
        }
        return LinearSplit{.coeff = (*c) * split->coeff,
                           .rest = (*c) * split->rest};
      }
      if (std::optional<int64_t> c = rhs.TryGetConstantValue()) {
        std::optional<LinearSplit> split = ExtractLinearTerm(lhs, var_id, zero);
        if (!split) {
          return std::nullopt;
        }
        return LinearSplit{.coeff = (*c) * split->coeff,
                           .rest = split->rest * (*c)};
      }
      return std::nullopt;
    }
    default:
      return std::nullopt;
  }
}

struct WindowAxis {
  int64_t dim = 0;
  int64_t step = 0;
};

struct IndexedLoadSpec {
  Value source;
  mlir::ValueRange offsets;
  ArrayRef<int64_t> strides;
  ArrayRef<int64_t> batch_bounds;
  ArrayRef<int64_t> index_batch_dims;
  ArrayRef<int64_t> window_dims;
  ArrayRef<int64_t> window_steps;
  ArrayRef<int64_t> gather_shape;
  Value result;
};

std::optional<SmallVector<WindowAxis>> FindWindowAxes(mlir::ValueRange offsets,
                                                      int64_t batch_rank) {
  SmallVector<std::optional<WindowAxis>> axes(batch_rank);
  for (auto [d, offset] : llvm::enumerate(offsets)) {
    if (offset.getDefiningOp<ShrinkShapeOp>()) {
      return std::nullopt;
    }
    auto idx_op = offset.getDefiningOp<GenerateIndexTensorOp>();
    if (!idx_op) {
      continue;
    }
    BatchedIndex idx = ReadBatchedIndex(idx_op);
    if (idx.tensor_offset) {
      return std::nullopt;
    }
    for (auto [k, step] : llvm::enumerate(idx.window_steps)) {
      if (step == 0) {
        continue;
      }
      if (step < 0 || axes[k].has_value()) {
        return std::nullopt;
      }
      axes[k] = WindowAxis{.dim = static_cast<int64_t>(d), .step = step};
    }
  }
  SmallVector<WindowAxis> result;
  result.reserve(batch_rank);
  for (const std::optional<WindowAxis>& axis : axes) {
    if (!axis.has_value()) {
      return std::nullopt;
    }
    result.push_back(*axis);
  }
  return result;
}

// Moves the contiguous range `[src_pos, src_pos + count)` of `tensor`'s
// dimensions to `dst_pos` in the result, returning `tensor` unchanged when
// `src_pos == dst_pos`.
TensorValue MoveDims(ImplicitLocOpBuilder& b, TensorValue tensor,
                     int64_t src_pos, int64_t count, int64_t dst_pos) {
  if (src_pos == dst_pos || count == 0) {
    return tensor;
  }
  ArrayRef<int64_t> shape = tensor.getType().getShape();
  SmallVector<int64_t> perm(shape.size());
  std::iota(perm.begin(), perm.end(), 0);
  if (src_pos < dst_pos) {
    std::rotate(perm.begin() + src_pos, perm.begin() + src_pos + count,
                perm.begin() + dst_pos + count);
  } else {
    std::rotate(perm.begin() + dst_pos, perm.begin() + src_pos,
                perm.begin() + src_pos + count);
  }
  SmallVector<int64_t> new_shape;
  new_shape.reserve(shape.size());
  for (int64_t d : perm) {
    new_shape.push_back(shape[d]);
  }
  auto new_type =
      RankedTensorType::get(new_shape, tensor.getType().getElementType());
  return mlir::cast<TensorValue>(
      ms::TransposeOp::create(b, new_type, tensor, perm).getResult());
}

Value BatchTensorGatherOffset(ImplicitLocOpBuilder& b, Value offset,
                              ArrayRef<int64_t> prev_axes, int64_t insert_pos,
                              int64_t rank_delta,
                              SmallVector<int64_t>& out_batch_dims) {
  SmallVector<int64_t> axes;
  axes.reserve(prev_axes.size() + rank_delta);
  for (int64_t axis : prev_axes) {
    axes.push_back(axis >= insert_pos ? axis + rank_delta : axis);
  }
  auto shrink = offset.getDefiningOp<ShrinkShapeOp>();
  if (!shrink) {
    llvm::append_range(out_batch_dims, axes);
    return offset;
  }
  auto pos_it = llvm::lower_bound(axes, insert_pos);
  int64_t dst_dim = pos_it - axes.begin();
  for (int64_t d = 0; d < rank_delta; ++d) {
    pos_it = axes.insert(pos_it, insert_pos + d) + 1;
  }
  llvm::append_range(out_batch_dims, axes);
  return MoveDims(b, shrink.getInput(), /*src_pos=*/0, rank_delta, dst_dim);
}

Value BatchScalarGatherOffset(ImplicitLocOpBuilder& b, Value offset,
                              const BatchShape& shape, int64_t insert_pos,
                              bool is_window,
                              SmallVector<int64_t>& out_batch_dims) {
  auto idx_op = offset.getDefiningOp<GenerateIndexTensorOp>();
  if (!idx_op) {
    return offset;
  }
  if (is_window) {
    return MakeIndexOrZero(b, ReadBatchedIndex(idx_op).base);
  }
  for (int64_t d = 0; d < shape.rank(); ++d) {
    out_batch_dims.push_back(insert_pos + d);
  }
  return MaterializeBatchedIndex(b, ReadBatchedIndex(idx_op),
                                 shape.padded_sizes);
}

LogicalResult LowerIndexedLoad(PatternRewriter& rewriter, Operation* op,
                               const IndexedLoadSpec& spec,
                               const BatchShape& shape) {
  if (HasPendingBatchedInput(spec.offsets) ||
      HasPendingBatchedInput(spec.source)) {
    return mlir::failure();
  }
  if (IsBatchedValue(spec.source)) {
    return op->emitError("batched load source inside xtile.batch: ")
           << op->getName();
  }
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  const int64_t rank_delta = shape.rank();
  std::optional<SmallVector<WindowAxis>> window_axes =
      FindWindowAxes(spec.offsets, rank_delta);
  const int64_t insert_pos =
      window_axes.has_value() ? 0
                              : static_cast<int64_t>(spec.window_dims.size());

  SmallVector<int64_t> batch_bounds(spec.batch_bounds.begin(),
                                    spec.batch_bounds.end());
  batch_bounds.insert(batch_bounds.begin() + insert_pos,
                      shape.logical_sizes.begin(), shape.logical_sizes.end());

  SmallVector<int64_t> window_dims;
  SmallVector<int64_t> window_steps;
  if (window_axes.has_value()) {
    for (const WindowAxis& axis : *window_axes) {
      window_dims.push_back(axis.dim);
      window_steps.push_back(axis.step);
    }
  }
  llvm::append_range(window_dims, spec.window_dims);
  llvm::append_range(window_steps, spec.window_steps);

  int64_t cursor = 0;
  SmallVector<Value> new_offsets;
  SmallVector<int64_t> new_index_batch_dims;
  new_offsets.reserve(spec.offsets.size());

  for (Value offset : spec.offsets) {
    if (auto tensor_type = mlir::dyn_cast<RankedTensorType>(offset.getType())) {
      int64_t rank = tensor_type.getRank();
      new_offsets.push_back(BatchTensorGatherOffset(
          b, offset, spec.index_batch_dims.slice(cursor, rank), insert_pos,
          rank_delta, new_index_batch_dims));
      cursor += rank;
    } else {
      new_offsets.push_back(BatchScalarGatherOffset(
          b, offset, shape, insert_pos, window_axes.has_value(),
          new_index_batch_dims));
    }
  }

  auto old_result_type = mlir::cast<RankedTensorType>(spec.result.getType());
  SmallVector<int64_t> gather_shape(spec.gather_shape.begin(),
                                    spec.gather_shape.end());
  gather_shape.insert(gather_shape.begin() + insert_pos,
                      shape.padded_sizes.begin(), shape.padded_sizes.end());
  auto gather_type =
      RankedTensorType::get(gather_shape, old_result_type.getElementType());
  TensorValue result = mlir::cast<TensorValue>(
      GatherOp::create(b, gather_type, spec.source, new_offsets, spec.strides,
                       batch_bounds, new_index_batch_dims, window_dims,
                       window_steps)
          .getResult());

  RankedTensorType out_type =
      PrependBatchDims(old_result_type, shape.padded_sizes);
  if (insert_pos > 0) {
    result = MoveDims(b, result, insert_pos, rank_delta, /*dst_pos=*/0);
  } else if (gather_type != out_type) {
    result = mlir::cast<TensorValue>(
        ms::ReshapeOp::create(b, out_type, result).getResult());
  }
  ReplaceWithShrinkShapes(rewriter, op, {result}, shape);
  return mlir::success();
}

// Clones every captured `ShrinkShapeOp` / `GenerateIndexTensorOp` into the
// entry block of `region` so the enclosing `scf.for` / `scf.if` no longer
// captures an outer bridge op (preventing infinite re-matching).
void CloneCapturedBatchedValues(PatternRewriter& rewriter,
                                mlir::Region& region) {
  llvm::SetVector<Value> captures;
  mlir::getUsedValuesDefinedAbove(region, captures);
  mlir::OpBuilder::InsertionGuard g(rewriter);
  rewriter.setInsertionPointToStart(&region.front());
  for (Value cap : captures) {
    if (!IsBatchedValue(cap)) {
      continue;
    }
    Value cloned = rewriter.clone(*cap.getDefiningOp())->getResult(0);
    rewriter.replaceUsesWithIf(cap, cloned, [&](mlir::OpOperand& use) {
      return region.isAncestor(use.getOwner()->getParentRegion());
    });
  }
}

void WrapScfYieldWithExtends(PatternRewriter& rewriter, mlir::Block& block,
                             const BatchShape& shape) {
  auto yield = mlir::cast<mlir::scf::YieldOp>(block.getTerminator());
  ImplicitLocOpBuilder b(yield.getLoc(), rewriter);
  b.setInsertionPoint(yield);
  SmallVector<Value> new_operands;
  new_operands.reserve(yield.getNumOperands());
  for (Value v : yield.getOperands()) {
    new_operands.push_back(ExtendShapeOp::create(
        b, PrependBatchDims(v.getType(), shape.padded_sizes), v));
  }
  rewriter.modifyOpInPlace(yield, [&]() { yield->setOperands(new_operands); });
}

void InlineAndBatchScfRegion(PatternRewriter& rewriter, mlir::Block* src,
                             mlir::Region& dst, const BatchShape& shape,
                             mlir::ValueRange arg_repls = {}) {
  mlir::Block* dst_block = &dst.front();
  rewriter.inlineBlockBefore(src, dst_block, dst_block->end(), arg_repls);
  CloneCapturedBatchedValues(rewriter, dst);
  WrapScfYieldWithExtends(rewriter, *dst_block, shape);
}

// --- Patterns ---

LogicalResult LowerBatch(BatchOp batch, PatternRewriter& rewriter) {
  if (HasNestedBatchOrBridgeOp(batch)) {
    return mlir::failure();
  }
  mlir::Block& block = batch.getBody().front();
  for (Operation& op : block.without_terminator()) {
    if (HasUnsupportedEffects(op)) {
      return op.emitError("unsupported op inside xtile.batch: ")
             << op.getName();
    }
  }
  auto yield_op = mlir::cast<YieldOp>(block.getTerminator());
  for (Value yielded : yield_op.getResults()) {
    if (HasIndexType(yielded.getType())) {
      return batch.emitError("cannot yield index-typed value from xtile.batch");
    }
  }
  ArrayRef<int64_t> logical_sizes = batch.getSizes();
  ArrayRef<int64_t> padded_sizes =
      mlir::cast<RankedTensorType>(batch.getResults().front().getType())
          .getShape()
          .take_front(logical_sizes.size());
  int64_t batch_rank = padded_sizes.size();

  ImplicitLocOpBuilder b(batch.getLoc(), rewriter);
  SmallVector<Value> arg_repls;
  arg_repls.reserve(block.getNumArguments());
  for (int64_t d = 0; d < batch_rank; ++d) {
    SmallVector<int64_t> steps(batch_rank, 0);
    steps[d] = 1;
    arg_repls.push_back(GenerateIndexTensorOp::create(
        b, Value(), Value(), steps, padded_sizes, logical_sizes));
  }
  for (auto [arg, input] : llvm::zip(
           block.getArguments().drop_front(batch_rank), batch.getInputs())) {
    arg_repls.push_back(
        ShrinkShapeOp::create(b, arg.getType(), input, logical_sizes));
  }
  b.setInsertionPoint(yield_op);
  SmallVector<Value> extends;
  extends.reserve(batch.getNumResults());
  for (auto [old_res, yielded] :
       llvm::zip(batch.getResults(), yield_op.getResults())) {
    extends.push_back(ExtendShapeOp::create(b, old_res.getType(), yielded));
  }
  rewriter.eraseOp(yield_op);
  rewriter.inlineBlockBefore(&block, batch, arg_repls);
  rewriter.replaceOp(batch, extends);
  return mlir::success();
}

LogicalResult FoldExtendShape(ExtendShapeOp op, PatternRewriter& rewriter) {
  auto shrink = op.getInput().getDefiningOp<ShrinkShapeOp>();
  if (!shrink) {
    return mlir::failure();
  }
  rewriter.replaceOp(op, shrink.getInput());
  return mlir::success();
}

LogicalResult FoldGenerateIndexTensor(GenerateIndexTensorOp op,
                                      PatternRewriter& rewriter) {
  Value base = op.getBase();
  auto inner = base ? base.getDefiningOp<GenerateIndexTensorOp>() : nullptr;
  if (!inner) {
    return mlir::failure();
  }
  BatchedIndex outer_idx = ReadBatchedIndex(op);
  BatchedIndex inner_idx = ReadBatchedIndex(inner);
  for (int64_t d = 0; d < static_cast<int64_t>(outer_idx.window_steps.size());
       ++d) {
    outer_idx.window_steps[d] += inner_idx.window_steps[d];
  }
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  outer_idx.base = inner_idx.base;
  outer_idx.tensor_offset =
      AddOffsetTensors(b, outer_idx.tensor_offset, inner_idx.tensor_offset);
  BatchShape shape{.padded_sizes = op.getPaddedSizes(),
                   .logical_sizes = op.getSizes()};
  rewriter.replaceOp(op, MakeBatchedIndexOrBase(b, outer_idx, shape));
  return mlir::success();
}

LogicalResult BroadcastInvariantExtend(ExtendShapeOp op,
                                       PatternRewriter& rewriter) {
  // Wait until no `shrink_shape` or `generate_index_tensor` remains in the
  // enclosing `xtile.batch` (or isolated parent op) so batch-varying inputs
  // finish propagating before invariant yields broadcast.
  Operation* scope = op->getParentOfType<BatchOp>();
  if (!scope) {
    scope = op->getParentWithTrait<mlir::OpTrait::IsIsolatedFromAbove>();
  }
  bool has_pending =
      scope
          ->walk([](Operation* nested) {
            return mlir::isa<ShrinkShapeOp, GenerateIndexTensorOp>(nested)
                       ? mlir::WalkResult::interrupt()
                       : mlir::WalkResult::advance();
          })
          .wasInterrupted();
  if (has_pending) {
    return mlir::failure();
  }
  auto in_rt = mlir::dyn_cast<RankedTensorType>(op.getInput().getType());
  int64_t batch_rank =
      op.getType().getRank() - (in_rt ? in_rt.getRank() : int64_t{0});
  ArrayRef<int64_t> padded_sizes =
      op.getType().getShape().take_front(batch_rank);
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  rewriter.replaceOp(op, BroadcastToBatch(b, op.getInput(), padded_sizes));
  return mlir::success();
}

template <typename CastOpT>
LogicalResult BatchIndexCast(CastOpT op, PatternRewriter& rewriter) {
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    return mlir::failure();
  }
  constexpr bool kIsUnsigned =
      std::is_same_v<CastOpT, mlir::arith::IndexCastUIOp>;
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  Value in = op.getIn();
  Type out_type = op.getType();
  if (out_type.isIndex() && in.getType().isSignlessInteger()) {
    TensorValue in_batched = AsBatchedTensor(b, in, *shape);
    if constexpr (kIsUnsigned) {
      if (in.getType().getIntOrFloatBitWidth() < 64) {
        in_batched = CastIntTensor(b, in_batched, b.getI64Type(),
                                   /*is_unsigned=*/true);
      }
    }
    BatchedIndex idx{.window_steps = SmallVector<int64_t>(shape->rank(), 0),
                     .tensor_offset = in_batched};
    rewriter.replaceOp(op, MakeBatchedIndexOrBase(b, idx, *shape));
    return mlir::success();
  }
  if (in.getType().isIndex() && out_type.isSignlessInteger()) {
    if (HasPendingBatchedInput(in)) {
      return mlir::failure();
    }
    TensorValue mat =
        MaterializeBatchedIndex(b, AsBatchedIndex(in, *shape),
                                shape->padded_sizes, out_type, kIsUnsigned);
    ReplaceWithShrinkShapes(rewriter, op, {mat}, *shape);
    return mlir::success();
  }
  return op.emitError("unsupported index_cast inside xtile.batch");
}

LogicalResult BatchIndexCmpI(mlir::arith::CmpIOp op,
                             PatternRewriter& rewriter) {
  if (!op.getLhs().getType().isIndex()) {
    return mlir::failure();
  }
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape || HasPendingBatchedInput(op->getOperands())) {
    return mlir::failure();
  }
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  Type i64 = b.getI64Type();
  TensorValue lhs = MaterializeBatchedIndex(
      b, AsBatchedIndex(op.getLhs(), *shape), shape->padded_sizes, i64);
  TensorValue rhs = MaterializeBatchedIndex(
      b, AsBatchedIndex(op.getRhs(), *shape), shape->padded_sizes, i64);
  Value cmp = mlir::arith::CmpIOp::create(b, op.getPredicate(), lhs, rhs);
  ReplaceWithShrinkShapes(rewriter, op, {cmp}, *shape);
  return mlir::success();
}

LogicalResult BatchIndexAdd(mlir::arith::AddIOp op, PatternRewriter& rewriter) {
  if (!op.getType().isIndex()) {
    return mlir::failure();
  }
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    return mlir::failure();
  }
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  BatchedIndex lhs = AsBatchedIndex(op.getLhs(), *shape);
  BatchedIndex rhs = AsBatchedIndex(op.getRhs(), *shape);
  SmallVector<int64_t> steps(shape->rank());
  for (int64_t d = 0; d < shape->rank(); ++d) {
    steps[d] = lhs.window_steps[d] + rhs.window_steps[d];
  }
  rewriter.replaceOp(
      op, MakeBatchedIndexOrBase(
              b,
              BatchedIndex{
                  AddIndexValues(b, lhs.base, rhs.base), std::move(steps),
                  AddOffsetTensors(b, lhs.tensor_offset, rhs.tensor_offset)},
              *shape));
  return mlir::success();
}

LogicalResult BatchIndexSub(mlir::arith::SubIOp op, PatternRewriter& rewriter) {
  if (!op.getType().isIndex()) {
    return mlir::failure();
  }
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    return mlir::failure();
  }
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  BatchedIndex lhs = AsBatchedIndex(op.getLhs(), *shape);
  BatchedIndex rhs = AsBatchedIndex(op.getRhs(), *shape);
  SmallVector<int64_t> steps(shape->rank());
  for (int64_t d = 0; d < shape->rank(); ++d) {
    steps[d] = lhs.window_steps[d] - rhs.window_steps[d];
  }
  rewriter.replaceOp(
      op,
      MakeBatchedIndexOrBase(
          b,
          BatchedIndex{
              SubIndexValues(b, lhs.base, rhs.base), std::move(steps),
              AddOffsetTensors(b, lhs.tensor_offset,
                               ScaleOffsetTensor(b, rhs.tensor_offset, -1))},
          *shape));
  return mlir::success();
}

LogicalResult BatchIndexMul(mlir::arith::MulIOp op, PatternRewriter& rewriter) {
  if (!op.getType().isIndex()) {
    return mlir::failure();
  }
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    return mlir::failure();
  }
  mlir::APInt scale;
  Value var_side;
  if (!IsBatchedValue(op.getRhs()) &&
      mlir::matchPattern(op.getRhs(), mlir::m_ConstantInt(&scale))) {
    var_side = op.getLhs();
  } else if (!IsBatchedValue(op.getLhs()) &&
             mlir::matchPattern(op.getLhs(), mlir::m_ConstantInt(&scale))) {
    var_side = op.getRhs();
  } else {
    return op.emitError(
        "non-constant scale on batched index inside xtile.batch");
  }
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  int64_t factor = scale.getSExtValue();
  BatchedIndex operand = AsBatchedIndex(var_side, *shape);
  SmallVector<int64_t> steps(shape->rank());
  for (int64_t d = 0; d < shape->rank(); ++d) {
    steps[d] = operand.window_steps[d] * factor;
  }
  rewriter.replaceOp(
      op, MakeBatchedIndexOrBase(
              b,
              BatchedIndex{ScaleIndexValue(b, operand.base, factor),
                           std::move(steps),
                           ScaleOffsetTensor(b, operand.tensor_offset, factor)},
              *shape));
  return mlir::success();
}

LogicalResult BatchApplyIndexing(ApplyIndexingOp op,
                                 PatternRewriter& rewriter) {
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    return mlir::failure();
  }
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  IndexingMap indexing_map = op.getIndexingMap();
  SymbolicMap sym_map = indexing_map.GetSymbolicMap();
  SymbolicExprContext* ctx = sym_map.GetSymbolicExprContext();
  if (ctx == nullptr || ctx != GetSymbolicExprContext(b.getContext())) {
    return op.emitError("apply_indexing map has null or foreign context");
  }
  const int64_t num_dims = sym_map.GetNumDims();
  const int64_t num_range_vars = indexing_map.GetRangeVarsCount();
  const int64_t num_operands = op.getNumOperands();
  auto operands = op.getOperands();
  SymbolicExpr zero = CreateSymbolicConstant(0, ctx);

  // Validate linearity before emitting any IR so returning failure never
  // mutates the module.
  for (int64_t res_idx = 0; res_idx < op.getNumResults(); ++res_idx) {
    SymbolicExpr expr = sym_map.GetResult(res_idx);
    SymbolicExpr rest = expr.Canonicalize();
    for (int64_t i = 0; i < num_operands; ++i) {
      if (!operands[i].getDefiningOp<GenerateIndexTensorOp>()) {
        continue;
      }
      VariableID var_id =
          i < num_dims ? sym_map.GetDimExpression(i).GetValue()
                       : sym_map.GetSymbolExpression(i - num_dims).GetValue();
      std::optional<LinearSplit> split = ExtractLinearTerm(rest, var_id, zero);
      if (!split.has_value()) {
        return op.emitError(
                   "non-linear batch index expression in apply_indexing: ")
               << expr.ToString();
      }
      rest = split->rest;
    }
  }

  SmallVector<Value> replacements;
  replacements.reserve(op.getNumResults());
  for (auto [res_idx, result] : llvm::enumerate(op.getResults())) {
    SymbolicExpr expr = sym_map.GetResult(res_idx);
    SymbolicExpr base_expr = expr.Canonicalize();
    BatchedIndex out_idx;
    out_idx.window_steps.assign(shape->rank(), 0);

    SmallVector<Value> new_operands;
    SmallVector<SymbolicExpr> dim_repls(num_dims, zero);
    SmallVector<SymbolicExpr> sym_repls(sym_map.GetNumSymbols(), zero);
    std::vector<IndexingMap::Variable> new_dim_vars;

    for (int64_t i = 0; i < num_operands; ++i) {
      VariableID var_id =
          i < num_dims ? sym_map.GetDimExpression(i).GetValue()
                       : sym_map.GetSymbolExpression(i - num_dims).GetValue();
      if (!base_expr.IsFunctionOfVariable(var_id)) {
        continue;
      }
      auto idx_op = operands[i].getDefiningOp<GenerateIndexTensorOp>();
      if (!idx_op) {
        SymbolicExpr new_dim = CreateDimExpr(new_dim_vars.size(), ctx);
        if (i < num_dims) {
          dim_repls[i] = new_dim;
          new_dim_vars.push_back(indexing_map.GetDimVar(i));
        } else {
          int64_t sym_idx = i - num_dims;
          sym_repls[sym_idx] = new_dim;
          new_dim_vars.push_back(
              sym_idx < num_range_vars
                  ? indexing_map.GetRangeVar(sym_idx)
                  : indexing_map.GetRTVar(sym_idx - num_range_vars));
        }
        new_operands.push_back(operands[i]);
        continue;
      }
      LinearSplit split = *ExtractLinearTerm(base_expr, var_id, zero);
      BatchedIndex in_idx = ReadBatchedIndex(idx_op);
      for (int64_t d = 0; d < shape->rank(); ++d) {
        out_idx.window_steps[d] += split.coeff * in_idx.window_steps[d];
      }
      out_idx.tensor_offset = AddOffsetTensors(
          b, out_idx.tensor_offset,
          ScaleOffsetTensor(b, in_idx.tensor_offset, split.coeff));
      out_idx.base = AddIndexValues(
          b, out_idx.base, ScaleIndexValue(b, in_idx.base, split.coeff));
      base_expr = split.rest;
    }

    base_expr = base_expr.Canonicalize();
    if (!base_expr.IsConstantValue(0)) {
      SymbolicExpr remapped =
          ReplaceDimsAndSymbols(base_expr, dim_repls, sym_repls).Canonicalize();
      Value eval_base;
      if (std::optional<int64_t> cst = remapped.TryGetConstantValue()) {
        eval_base = CreateConst(b, b.getIndexType(), *cst);
      } else if (remapped.GetType() == SymbolicExprType::kVariable) {
        eval_base = new_operands[remapped.GetValue()];
      } else {
        SymbolicMap new_sym_map =
            SymbolicMap::Get(ctx, new_dim_vars.size(),
                             /*num_symbols=*/0, {remapped});
        IndexingMap new_map(new_sym_map, std::move(new_dim_vars), {}, {});
        eval_base =
            ApplyIndexingOp::create(b, new_operands, new_map).getResult(0);
      }
      out_idx.base = AddIndexValues(b, out_idx.base, eval_base);
    }
    replacements.push_back(MakeBatchedIndexOrBase(b, out_idx, *shape));
  }
  rewriter.replaceOp(op, replacements);
  return mlir::success();
}

LogicalResult BatchExtract(ExtractTileOp op, PatternRewriter& rewriter) {
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    return mlir::failure();
  }
  return LowerIndexedLoad(rewriter, op,
                          IndexedLoadSpec{.source = op.getSource(),
                                          .offsets = op.getOffsets(),
                                          .strides = op.getStrides(),
                                          .gather_shape = op.getFullTileShape(),
                                          .result = op.getResult()},
                          *shape);
}

LogicalResult BatchGather(GatherOp op, PatternRewriter& rewriter) {
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    return mlir::failure();
  }
  return LowerIndexedLoad(
      rewriter, op,
      IndexedLoadSpec{.source = op.getSource(),
                      .offsets = op.getOffsets(),
                      .strides = op.getStrides(),
                      .batch_bounds = op.getBatchBounds(),
                      .index_batch_dims = op.getIndexBatchDims(),
                      .window_dims = op.getWindowDims(),
                      .window_steps = op.getWindowSteps(),
                      .gather_shape = op.getType().getShape(),
                      .result = op.getResult()},
      *shape);
}

LogicalResult BatchMask(MaskOp op, PatternRewriter& rewriter) {
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    return mlir::failure();
  }
  if (IsBatchedValue(op.getValue())) {
    return op.emitError("batched mask value inside xtile.batch is unsupported");
  }
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  SmallVector<int64_t> bounds(shape->padded_sizes.begin(),
                              shape->padded_sizes.end());
  llvm::append_range(bounds, op.getBounds());
  RankedTensorType out_type =
      PrependBatchDims(op.getType(), shape->padded_sizes);
  Value res =
      MaskOp::create(b, out_type, AsBatchedTensor(b, op.getSource(), *shape),
                     bounds, op.getValue());
  ReplaceWithShrinkShapes(rewriter, op, {res}, *shape);
  return mlir::success();
}

LogicalResult BatchTranspose(ms::TransposeOp op, PatternRewriter& rewriter) {
  auto shrink = op.getOperand().getDefiningOp<ShrinkShapeOp>();
  if (!shrink) {
    return mlir::failure();
  }
  BatchShape shape = *GetBatchShape(op.getOperand());
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  SmallVector<int64_t> perm;
  perm.reserve(shape.rank() + op.getPermutation().size());
  for (int64_t d = 0; d < shape.rank(); ++d) {
    perm.push_back(d);
  }
  for (int64_t d : op.getPermutation()) {
    perm.push_back(d + shape.rank());
  }
  Value res = ms::TransposeOp::create(
      b, PrependBatchDims(op.getType(), shape.padded_sizes), shrink.getInput(),
      perm);
  ReplaceWithShrinkShapes(rewriter, op, {res}, shape);
  return mlir::success();
}

LogicalResult BatchBroadcastInDim(ms::BroadcastInDimOp op,
                                  PatternRewriter& rewriter) {
  auto shrink = op.getOperand().getDefiningOp<ShrinkShapeOp>();
  if (!shrink) {
    return mlir::failure();
  }
  BatchShape shape = *GetBatchShape(op.getOperand());
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  SmallVector<int64_t> dims;
  dims.reserve(shape.rank() + op.getBroadcastDimensions().size());
  for (int64_t d = 0; d < shape.rank(); ++d) {
    dims.push_back(d);
  }
  for (int64_t d : op.getBroadcastDimensions()) {
    dims.push_back(d + shape.rank());
  }
  Value res = ms::BroadcastInDimOp::create(
      b, PrependBatchDims(op.getType(), shape.padded_sizes), shrink.getInput(),
      b.getDenseI64ArrayAttr(dims));
  ReplaceWithShrinkShapes(rewriter, op, {res}, shape);
  return mlir::success();
}

LogicalResult BatchReshape(ms::ReshapeOp op, PatternRewriter& rewriter) {
  auto shrink = op.getOperand().getDefiningOp<ShrinkShapeOp>();
  if (!shrink) {
    return mlir::failure();
  }
  BatchShape shape = *GetBatchShape(op.getOperand());
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  Value res = ms::ReshapeOp::create(
      b, PrependBatchDims(op.getType(), shape.padded_sizes), shrink.getInput());
  ReplaceWithShrinkShapes(rewriter, op, {res}, shape);
  return mlir::success();
}

LogicalResult BatchReverse(ms::ReverseOp op, PatternRewriter& rewriter) {
  auto shrink = op.getOperand().getDefiningOp<ShrinkShapeOp>();
  if (!shrink) {
    return mlir::failure();
  }
  BatchShape shape = *GetBatchShape(op.getOperand());
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  SmallVector<int64_t> dims;
  dims.reserve(op.getDimensions().size());
  for (int64_t d : op.getDimensions()) {
    dims.push_back(d + shape.rank());
  }
  Value res = ms::ReverseOp::create(
      b, PrependBatchDims(op.getType(), shape.padded_sizes), shrink.getInput(),
      b.getDenseI64ArrayAttr(dims));
  ReplaceWithShrinkShapes(rewriter, op, {res}, shape);
  return mlir::success();
}

LogicalResult BatchSliceStablehlo(ms::SliceOp op, PatternRewriter& rewriter) {
  auto shrink = op.getOperand().getDefiningOp<ShrinkShapeOp>();
  if (!shrink) {
    return mlir::failure();
  }
  BatchShape shape = *GetBatchShape(op.getOperand());
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  SmallVector<int64_t> starts(shape.rank(), 0);
  llvm::append_range(starts, op.getStartIndices());
  SmallVector<int64_t> limits(shape.padded_sizes.begin(),
                              shape.padded_sizes.end());
  llvm::append_range(limits, op.getLimitIndices());
  SmallVector<int64_t> strides(shape.rank(), 1);
  llvm::append_range(strides, op.getStrides());
  Value res =
      ms::SliceOp::create(b, shrink.getInput(), starts, limits, strides);
  ReplaceWithShrinkShapes(rewriter, op, {res}, shape);
  return mlir::success();
}

LogicalResult BatchReduce(ms::ReduceOp op, PatternRewriter& rewriter) {
  if (HasBatchedCapture(op.getBody())) {
    return op.emitError(
        "batched capture inside reduce body in xtile.batch is unsupported");
  }
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    return mlir::failure();
  }
  if (llvm::any_of(op.getInitValues(), IsBatchedValue)) {
    return op.emitError(
        "batched reduce init value inside xtile.batch is unsupported");
  }
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  SmallVector<Value> inputs;
  inputs.reserve(op.getInputs().size());
  for (Value input : op.getInputs()) {
    inputs.push_back(AsBatchedTensor(b, input, *shape));
  }
  SmallVector<int64_t> dims;
  dims.reserve(op.getDimensions().size());
  for (int64_t d : op.getDimensions()) {
    dims.push_back(d + shape->rank());
  }
  SmallVector<Type> result_types;
  result_types.reserve(op.getNumResults());
  for (Value res : op.getResults()) {
    result_types.push_back(
        PrependBatchDims(res.getType(), shape->padded_sizes));
  }
  auto new_reduce =
      ms::ReduceOp::create(b, result_types, inputs, op.getInitValues(),
                           b.getDenseI64ArrayAttr(dims));
  mlir::IRMapping mapping;
  op.getBody().cloneInto(&new_reduce.getBody(), mapping);
  ReplaceWithShrinkShapes(rewriter, op, new_reduce.getResults(), *shape);
  return mlir::success();
}

LogicalResult BatchConcatenate(ms::ConcatenateOp op,
                               PatternRewriter& rewriter) {
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    return mlir::failure();
  }
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  SmallVector<Value> inputs;
  inputs.reserve(op.getInputs().size());
  for (Value input : op.getInputs()) {
    inputs.push_back(AsBatchedTensor(b, input, *shape));
  }
  Value res = ms::ConcatenateOp::create(
      b, PrependBatchDims(op.getType(), shape->padded_sizes), inputs,
      op.getDimension() + shape->rank());
  ReplaceWithShrinkShapes(rewriter, op, {res}, *shape);
  return mlir::success();
}

LogicalResult BatchFromElements(mlir::tensor::FromElementsOp op,
                                PatternRewriter& rewriter) {
  if (op.getType().getRank() != 0 || op.getType().getElementType().isIndex()) {
    return mlir::failure();
  }
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    return mlir::failure();
  }
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  ReplaceWithShrinkShapes(
      rewriter, op, {AsBatchedTensor(b, op.getElements().front(), *shape)},
      *shape);
  return mlir::success();
}

LogicalResult BatchTensorExtract(mlir::tensor::ExtractOp op,
                                 PatternRewriter& rewriter) {
  if (!op.getIndices().empty() || op.getType().isIndex()) {
    return mlir::failure();
  }
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    return mlir::failure();
  }
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  ReplaceWithShrinkShapes(rewriter, op,
                          {AsBatchedTensor(b, op.getTensor(), *shape)}, *shape);
  return mlir::success();
}

LogicalResult BatchBitcast(mlir::tensor::BitcastOp op,
                           PatternRewriter& rewriter) {
  auto shrink = op.getSource().getDefiningOp<ShrinkShapeOp>();
  if (!shrink || op.getType().getElementType().isIndex()) {
    return mlir::failure();
  }
  BatchShape shape = *GetBatchShape(op.getSource());
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  Value res = mlir::tensor::BitcastOp::create(
      b, PrependBatchDims(op.getType(), shape.padded_sizes), shrink.getInput());
  ReplaceWithShrinkShapes(rewriter, op, {res}, shape);
  return mlir::success();
}

LogicalResult BatchFor(mlir::scf::ForOp op, PatternRewriter& rewriter) {
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    shape = GetCapturedBatchShape(op->getRegions());
  }
  if (!shape) {
    shape = GetYieldedBatchShape(op->getRegions());
  }
  if (!shape) {
    return mlir::failure();
  }
  if (op.getNumResults() == 0) {
    if (HasUnsupportedEffects(*op)) {
      return op.emitError("unsupported op inside xtile.batch: ")
             << op->getName();
    }
    rewriter.eraseOp(op);
    return mlir::success();
  }
  llvm::SetVector<Value> captures;
  mlir::getUsedValuesDefinedAbove(op->getRegions(), captures);
  if (HasPendingBatchedInput(op->getOperands()) ||
      HasPendingBatchedInput(captures.getArrayRef())) {
    return mlir::failure();
  }
  if (IsBatchedValue(op.getLowerBound()) ||
      IsBatchedValue(op.getUpperBound()) || IsBatchedValue(op.getStep())) {
    return op.emitError(
        "scf.for with batch-varying bounds inside xtile.batch is "
        "unsupported");
  }
  for (Value init : op.getInitArgs()) {
    if (HasIndexType(init.getType())) {
      return op.emitError(
          "scf.for with index-typed iter_arg inside xtile.batch is "
          "unsupported");
    }
  }
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  SmallVector<Value> batched_inits;
  batched_inits.reserve(op.getInitArgs().size());
  for (Value init : op.getInitArgs()) {
    if (auto shrink = init.getDefiningOp<ShrinkShapeOp>()) {
      batched_inits.push_back(shrink.getInput());
    } else {
      batched_inits.push_back(ExtendShapeOp::create(
          b, PrependBatchDims(init.getType(), shape->padded_sizes), init));
    }
  }
  auto new_for = mlir::scf::ForOp::create(
      b, op.getLowerBound(), op.getUpperBound(), op.getStep(), batched_inits,
      mlir::scf::ForOp::BodyBuilderFn{}, op.getUnsignedCmp());
  mlir::Block* new_body = new_for.getBody();
  SmallVector<Value> arg_repls;
  arg_repls.reserve(1 + op.getNumRegionIterArgs());
  arg_repls.push_back(new_for.getInductionVar());
  b.setInsertionPointToStart(new_body);
  for (auto [old_arg, new_arg] :
       llvm::zip(op.getRegionIterArgs(), new_for.getRegionIterArgs())) {
    arg_repls.push_back(ShrinkShapeOp::create(b, old_arg.getType(), new_arg,
                                              shape->logical_sizes));
  }
  InlineAndBatchScfRegion(rewriter, op.getBody(), new_for.getRegion(), *shape,
                          arg_repls);
  ReplaceWithShrinkShapes(rewriter, op, new_for.getResults(), *shape);
  return mlir::success();
}

LogicalResult BatchUniformIf(mlir::scf::IfOp op, const BatchShape& shape,
                             PatternRewriter& rewriter) {
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  SmallVector<Type> result_types;
  result_types.reserve(op.getNumResults());
  for (Value res : op.getResults()) {
    result_types.push_back(PrependBatchDims(res.getType(), shape.padded_sizes));
  }
  auto new_if = mlir::scf::IfOp::create(b, result_types, op.getCondition(),
                                        /*withElseRegion=*/true);
  InlineAndBatchScfRegion(rewriter, op.thenBlock(), new_if.getThenRegion(),
                          shape);
  InlineAndBatchScfRegion(rewriter, op.elseBlock(), new_if.getElseRegion(),
                          shape);
  ReplaceWithShrinkShapes(rewriter, op, new_if.getResults(), shape);
  return mlir::success();
}

LogicalResult BatchPredicatedIf(mlir::scf::IfOp op, const BatchShape& shape,
                                PatternRewriter& rewriter) {
  auto then_yield =
      mlir::cast<mlir::scf::YieldOp>(op.thenBlock()->getTerminator());
  auto else_yield =
      mlir::cast<mlir::scf::YieldOp>(op.elseBlock()->getTerminator());
  SmallVector<Value> then_vals(then_yield.getOperands().begin(),
                               then_yield.getOperands().end());
  SmallVector<Value> else_vals(else_yield.getOperands().begin(),
                               else_yield.getOperands().end());
  rewriter.eraseOp(then_yield);
  rewriter.eraseOp(else_yield);
  rewriter.inlineBlockBefore(op.thenBlock(), op);
  rewriter.inlineBlockBefore(op.elseBlock(), op);
  ImplicitLocOpBuilder b(op.getLoc(), rewriter);
  b.setInsertionPoint(op);
  TensorValue batched_cond = AsBatchedTensor(b, op.getCondition(), shape);
  SmallVector<Value> selects;
  selects.reserve(op.getNumResults());
  for (auto [then_val, else_val] : llvm::zip(then_vals, else_vals)) {
    RankedTensorType val_type =
        PrependBatchDims(then_val.getType(), shape.padded_sizes);
    Value t = ExtendShapeOp::create(b, val_type, then_val);
    Value e = ExtendShapeOp::create(b, val_type, else_val);
    TensorValue select_cond = Broadcast(b, batched_cond, val_type);
    selects.push_back(mlir::arith::SelectOp::create(b, select_cond, t, e));
  }
  ReplaceWithShrinkShapes(rewriter, op, selects, shape);
  return mlir::success();
}

LogicalResult BatchIf(mlir::scf::IfOp op, PatternRewriter& rewriter) {
  std::optional<BatchShape> shape = GetBatchShape(op.getOperation());
  if (!shape) {
    shape = GetCapturedBatchShape(op->getRegions());
  }
  if (!shape) {
    shape = GetYieldedBatchShape(op->getRegions());
  }
  if (!shape) {
    return mlir::failure();
  }
  if (op.getNumResults() == 0) {
    if (HasUnsupportedEffects(*op)) {
      return op.emitError("unsupported op inside xtile.batch: ")
             << op->getName();
    }
    rewriter.eraseOp(op);
    return mlir::success();
  }
  llvm::SetVector<Value> captures;
  mlir::getUsedValuesDefinedAbove(op->getRegions(), captures);
  if (HasPendingBatchedInput(op->getOperands()) ||
      HasPendingBatchedInput(captures.getArrayRef())) {
    return mlir::failure();
  }
  for (Value res : op.getResults()) {
    if (HasIndexType(res.getType())) {
      return op.emitError(
          "scf.if yielding index-typed value inside xtile.batch is "
          "unsupported");
    }
  }
  if (IsBatchedValue(op.getCondition())) {
    return BatchPredicatedIf(op, *shape, rewriter);
  }
  return BatchUniformIf(op, *shape, rewriter);
}

LogicalResult BatchElementwise(Operation* op, PatternRewriter& rewriter) {
  std::optional<BatchShape> shape = GetBatchShape(op->getOperands());
  if (!shape) {
    return mlir::failure();
  }
  for (Value operand : op->getOperands()) {
    if (HasIndexType(operand.getType())) {
      if (HasPendingBatchedInput(op->getOperands())) {
        return mlir::failure();
      }
      return op->emitError(
                 "unsupported index operand on elementwise op inside "
                 "xtile.batch: ")
             << op->getName();
    }
  }
  for (Value result : op->getResults()) {
    if (HasIndexType(result.getType())) {
      return op->emitError(
                 "unsupported index result on elementwise op inside "
                 "xtile.batch: ")
             << op->getName();
    }
  }
  ImplicitLocOpBuilder b(op->getLoc(), rewriter);
  SmallVector<Value> new_operands;
  new_operands.reserve(op->getNumOperands());
  for (Value operand : op->getOperands()) {
    new_operands.push_back(AsBatchedTensor(b, operand, *shape));
  }
  if (mlir::isa<mlir::arith::SelectOp, ms::SelectOp>(op) &&
      mlir::isa<RankedTensorType>(op->getOperand(1).getType())) {
    auto cond_rt =
        mlir::dyn_cast<RankedTensorType>(op->getOperand(0).getType());
    if (!cond_rt || cond_rt.getRank() == 0) {
      auto val_type = mlir::cast<RankedTensorType>(new_operands[1].getType());
      new_operands[0] =
          Broadcast(b, mlir::cast<TensorValue>(new_operands[0]), val_type);
    }
  }
  SmallVector<Type> result_types;
  result_types.reserve(op->getNumResults());
  for (Value result : op->getResults()) {
    result_types.push_back(
        PrependBatchDims(result.getType(), shape->padded_sizes));
  }
  mlir::OperationState state(op->getLoc(), op->getName(), new_operands,
                             result_types, op->getAttrs());
  Operation* new_op = rewriter.create(state);
  ReplaceWithShrinkShapes(rewriter, op, new_op->getResults(), *shape);
  return mlir::success();
}

// `stablehlo.select` carries `BroadcastingElementwise` rather than
// `mlir::OpTrait::Elementwise`, so register it alongside the trait pattern.
LogicalResult BatchSelect(ms::SelectOp op, PatternRewriter& rewriter) {
  return BatchElementwise(op, rewriter);
}

struct BatchElementwisePattern
    : public mlir::OpTraitRewritePattern<mlir::OpTrait::Elementwise> {
  using OpTraitRewritePattern::OpTraitRewritePattern;
  LogicalResult matchAndRewrite(Operation* op,
                                PatternRewriter& rewriter) const override {
    return BatchElementwise(op, rewriter);
  }
};

struct LowerBatchPass : public impl::LowerBatchPassBase<LowerBatchPass> {
  void runOnOperation() override {
    bool has_batch =
        getOperation()
            .walk([](BatchOp) { return mlir::WalkResult::interrupt(); })
            .wasInterrupted();
    if (!has_batch) {
      return;
    }
    mlir::MLIRContext* ctx = &getContext();
    mlir::RewritePatternSet patterns(ctx);
    patterns.add(FoldExtendShape, /*benefit=*/2)
        .add(FoldGenerateIndexTensor, /*benefit=*/2)
        .add(BroadcastInvariantExtend, /*benefit=*/0)
        .add(LowerBatch)
        .add(BatchIndexCast<mlir::arith::IndexCastOp>)
        .add(BatchIndexCast<mlir::arith::IndexCastUIOp>)
        .add(BatchIndexCmpI)
        .add(BatchIndexAdd)
        .add(BatchIndexSub)
        .add(BatchIndexMul)
        .add(BatchApplyIndexing)
        .add(BatchExtract)
        .add(BatchGather)
        .add(BatchMask)
        .add(BatchTranspose)
        .add(BatchBroadcastInDim)
        .add(BatchReshape)
        .add(BatchReverse)
        .add(BatchSliceStablehlo)
        .add(BatchReduce)
        .add(BatchConcatenate)
        .add(BatchFromElements)
        .add(BatchTensorExtract)
        .add(BatchBitcast)
        .add(BatchSelect, /*benefit=*/0)
        .add(BatchFor)
        .add(BatchIf);
    patterns.add<BatchElementwisePattern>(ctx, /*benefit=*/0);

    bool emitted_error = false;
    mlir::ScopedDiagnosticHandler diag_handler(ctx, [&](mlir::Diagnostic& d) {
      if (d.getSeverity() != mlir::DiagnosticSeverity::Error) {
        return mlir::failure();
      }
      return mlir::success(std::exchange(emitted_error, true));
    });

    mlir::GreedyRewriteConfig config;
    config.setUseTopDownTraversal(true);
    config.setRegionSimplificationLevel(
        mlir::GreedySimplifyRegionLevel::Disabled);
    config.enableFolding(false);
    config.enableConstantCSE(false);
    config.setMaxIterations(mlir::GreedyRewriteConfig::kNoLimit);

    if (mlir::failed(mlir::applyPatternsGreedily(
            getOperation(), std::move(patterns), config)) ||
        emitted_error) {
      signalPassFailure();
      return;
    }
    Operation* leftover = nullptr;
    getOperation().walk([&](Operation* op) {
      if (mlir::isa<ShrinkShapeOp, GenerateIndexTensorOp>(op)) {
        leftover = op->use_empty() ? op : *op->getUsers().begin();
        return mlir::WalkResult::interrupt();
      }
      if (!leftover && mlir::isa<ExtendShapeOp, BatchOp>(op)) {
        leftover = op;
      }
      return mlir::WalkResult::advance();
    });
    if (leftover) {
      leftover->emitError("unsupported op inside xtile.batch: ")
          << leftover->getName();
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace xla::xtile
