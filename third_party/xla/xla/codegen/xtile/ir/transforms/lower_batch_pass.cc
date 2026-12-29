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
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/LogicalResult.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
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

using ::mlir::ArrayRef;
using ::mlir::ImplicitLocOpBuilder;
using ::mlir::LogicalResult;
using ::mlir::Operation;
using ::mlir::RankedTensorType;
using ::mlir::SmallVector;
using ::mlir::Type;
using ::mlir::Value;

// Represents an `index`-typed scalar that varies across batch lanes
// `(k_0, ..., k_{R-1})`:
//   `base + sum_d(window_steps[d] * k_d) + tensor_offset[k_0, ..., k_{R-1}]`.
// Either `base` or `tensor_offset` may be null (meaning 0).
struct BatchedIndex {
  Value base;
  SmallVector<int64_t> window_steps;
  TensorValue tensor_offset;
};

bool HasNonZeroWindowStep(ArrayRef<int64_t> steps) {
  return llvm::any_of(steps, [](int64_t step) { return step != 0; });
}

TensorValue MakeIotaI32(ImplicitLocOpBuilder& b, int64_t size) {
  auto iota_type = RankedTensorType::get({size}, b.getI32Type());
  return mlir::cast<TensorValue>(
      mlir::stablehlo::IotaOp::create(b, iota_type, 0).getResult());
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

// Adds two optional signless-integer offset tensors, widening to at least `i64`
// when both are present so narrow index offsets do not wrap.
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

// Scales an optional signless-integer offset tensor by `scale`, widening to at
// least `i64` when `scale != 1` so narrow index offsets do not overflow.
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

// Materializes a `BatchedIndex` as a tensor of shape `padded_sizes`.
// Always emits `stablehlo.iota` as signless `i32` (required by Triton's
// `LowerIotaToMakeRange`), computes any multi-term/scaled arithmetic in at
// least `i64`, and casts to `target_elem_type` only at the end.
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
    // Narrow `tensor_offset` entries represent sign-extended `index` values
    // (`arith.index_castui` into `index` already zero-extends to `i64`).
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

// Returns true if `op` or any op nested inside its regions may write, allocate,
// free, or have unknown side effects. `ExtractTileOp` and `GatherOp` are
// allow-listed as read-only because they do not implement
// `MemoryEffectOpInterface`.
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

// Structurally splits `expr` into `coeff * var_id + rest` over `kAdd` and
// constant-factor `kMul` without substituting 0/1 (which would divide by zero
// in expressions such as `d0 floordiv s0`). Returns `std::nullopt` if `var_id`
// appears non-linearly.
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

// Lowers a single innermost `xtile.batch` region by vectorizing batch-dependent
// ops along new leading dimensions `padded_sizes_` (with logical bounds
// `logical_sizes_`) and hoisting batch-invariant ops before the op.
//
// Invariants:
//   - `batched_tensors_` maps each batch-dependent non-`index` value inside the
//     body (scalar or ranked tensor) to a ranked tensor with leading dims
//     `padded_sizes_`.
//   - `batched_indices_` maps each batch-dependent `index` scalar
//     (`HasNonZeroWindowStep(window_steps) || tensor_offset`) to its decomposed
//     `BatchedIndex`.
//   - Values absent from both maps are invariant across lanes.
class BatchLowerer {
 public:
  BatchLowerer(ImplicitLocOpBuilder& b, ArrayRef<int64_t> padded_sizes,
               ArrayRef<int64_t> logical_sizes)
      : b_(b),
        padded_sizes_(padded_sizes.begin(), padded_sizes.end()),
        logical_sizes_(logical_sizes.begin(), logical_sizes.end()) {}

  LogicalResult Run(BatchOp batch) {
    mlir::Block& block = batch.getBody().front();
    for (auto [d, arg] :
         llvm::enumerate(block.getArguments().take_front(batch_rank()))) {
      SmallVector<int64_t> steps(batch_rank(), 0);
      steps[d] = 1;
      batched_indices_[arg] = BatchedIndex{.window_steps = std::move(steps)};
    }
    for (auto [arg, input] :
         llvm::zip(block.getArguments().drop_front(batch_rank()),
                   batch.getInputs())) {
      batched_tensors_[arg] = mlir::cast<TensorValue>(input);
    }

    auto yield_op = mlir::cast<YieldOp>(block.getTerminator());
    for (Operation& op :
         llvm::make_early_inc_range(block.without_terminator())) {
      b_.setLoc(op.getLoc());
      b_.setInsertionPoint(batch);
      if (HasUnsupportedEffects(op)) {
        return op.emitError("unsupported op inside xtile.batch: ")
               << op.getName();
      }
      if (!DependsOnBatch(op)) {
        op.moveBefore(batch);
        continue;
      }
      if (mlir::failed(LowerOp(op))) {
        return mlir::failure();
      }
    }

    b_.setLoc(batch.getLoc());
    b_.setInsertionPoint(batch);
    SmallVector<Value> replacements;
    replacements.reserve(batch.getNumResults());
    for (Value yielded : yield_op.getResults()) {
      if (batched_indices_.contains(yielded) ||
          mlir::getElementTypeOrSelf(yielded.getType()).isIndex()) {
        return batch.emitError(
            "cannot yield index-typed value from xtile.batch");
      }
      replacements.push_back(GetBatchedTensor(yielded));
    }
    batch.replaceAllUsesWith(replacements);
    batch.erase();
    return mlir::success();
  }

 private:
  int64_t batch_rank() const { return padded_sizes_.size(); }

  bool IsBatched(Value value) const {
    return batched_tensors_.contains(value) || batched_indices_.contains(value);
  }

  bool DependsOnBatch(Operation& op) const {
    auto is_batched = [this](Value v) { return IsBatched(v); };
    if (llvm::any_of(op.getOperands(), is_batched)) {
      return true;
    }
    if (op.getNumRegions() == 0) {
      return false;
    }
    llvm::SetVector<Value> captures;
    mlir::getUsedValuesDefinedAbove(op.getRegions(), captures);
    return llvm::any_of(captures, is_batched);
  }

  TensorValue GetBatchedTensor(Value value) {
    if (auto it = batched_tensors_.find(value); it != batched_tensors_.end()) {
      return it->second;
    }
    return BroadcastToBatch(b_, value, padded_sizes_);
  }

  BatchedIndex GetBatchedIndex(Value value) const {
    if (auto it = batched_indices_.find(value); it != batched_indices_.end()) {
      return it->second;
    }
    return BatchedIndex{.base = value,
                        .window_steps = SmallVector<int64_t>(batch_rank(), 0)};
  }

  // Maintains the invariant that every entry in `batched_indices_` actually
  // varies across the batch. Invariant results are forwarded directly so
  // downstream ops stay unbatched.
  void RecordBatchedIndex(Value old_val, BatchedIndex idx) {
    if (!HasNonZeroWindowStep(idx.window_steps) && !idx.tensor_offset) {
      old_val.replaceAllUsesWith(MakeIndexOrZero(b_, idx.base));
      return;
    }
    batched_indices_[old_val] = std::move(idx);
  }

  LogicalResult LowerOp(Operation& op) {
    if (auto indexing = mlir::dyn_cast<ApplyIndexingOp>(&op)) {
      return LowerApplyIndexing(indexing);
    }
    if (auto cast = mlir::dyn_cast<mlir::arith::IndexCastOp>(&op)) {
      return LowerIndexCast(cast);
    }
    if (auto cast = mlir::dyn_cast<mlir::arith::IndexCastUIOp>(&op)) {
      return LowerIndexCast(cast);
    }
    if (op.getNumResults() == 1 && op.getResult(0).getType().isIndex()) {
      return LowerScalarIndexArith(op);
    }
    if (auto extract = mlir::dyn_cast<ExtractTileOp>(&op)) {
      return LowerExtract(extract);
    }
    if (auto gather = mlir::dyn_cast<GatherOp>(&op)) {
      return LowerGather(gather);
    }
    if (auto mask = mlir::dyn_cast<MaskOp>(&op)) {
      return LowerMask(mask);
    }
    if (auto transpose = mlir::dyn_cast<mlir::stablehlo::TransposeOp>(&op)) {
      return LowerTranspose(transpose);
    }
    if (auto bcast = mlir::dyn_cast<mlir::stablehlo::BroadcastInDimOp>(&op)) {
      return LowerBroadcastInDim(bcast);
    }
    if (auto reshape = mlir::dyn_cast<mlir::stablehlo::ReshapeOp>(&op)) {
      return LowerReshape(reshape);
    }
    if (auto reverse = mlir::dyn_cast<mlir::stablehlo::ReverseOp>(&op)) {
      return LowerReverse(reverse);
    }
    if (auto slice = mlir::dyn_cast<mlir::stablehlo::SliceOp>(&op)) {
      return LowerSlice(slice);
    }
    if (auto reduce = mlir::dyn_cast<mlir::stablehlo::ReduceOp>(&op)) {
      return LowerReduce(reduce);
    }
    if (auto concat = mlir::dyn_cast<mlir::stablehlo::ConcatenateOp>(&op)) {
      return LowerConcatenate(concat);
    }
    if (auto from_elems = mlir::dyn_cast<mlir::tensor::FromElementsOp>(&op)) {
      if (from_elems.getType().getRank() == 0 &&
          !from_elems.getType().getElementType().isIndex()) {
        batched_tensors_[from_elems.getResult()] =
            GetBatchedTensor(from_elems.getElements().front());
        return mlir::success();
      }
    }
    if (auto extract = mlir::dyn_cast<mlir::tensor::ExtractOp>(&op)) {
      if (extract.getIndices().empty() && !extract.getType().isIndex()) {
        batched_tensors_[extract.getResult()] =
            GetBatchedTensor(extract.getTensor());
        return mlir::success();
      }
    }
    if (auto bitcast = mlir::dyn_cast<mlir::tensor::BitcastOp>(&op)) {
      if (!bitcast.getType().getElementType().isIndex()) {
        RankedTensorType out_type =
            PrependBatchDims(bitcast.getType(), padded_sizes_);
        batched_tensors_[bitcast.getResult()] = mlir::cast<TensorValue>(
            mlir::tensor::BitcastOp::create(
                b_, out_type, GetBatchedTensor(bitcast.getSource()))
                .getResult());
        return mlir::success();
      }
    }
    // `stablehlo.select` carries `BroadcastingElementwise` rather than
    // `mlir::OpTrait::Elementwise`.
    if ((op.hasTrait<mlir::OpTrait::Elementwise>() ||
         mlir::isa<mlir::stablehlo::SelectOp>(&op)) &&
        op.getNumRegions() == 0) {
      return LowerElementwise(op);
    }
    return op.emitError("unsupported op inside xtile.batch: ") << op.getName();
  }

  template <typename CastOpT>
  LogicalResult LowerIndexCast(CastOpT op) {
    constexpr bool kIsUnsigned =
        std::is_same_v<CastOpT, mlir::arith::IndexCastUIOp>;
    Value in = op.getIn();
    Type out_type = op.getType();
    if (out_type.isIndex() && in.getType().isSignlessInteger()) {
      TensorValue in_batched = GetBatchedTensor(in);
      if constexpr (kIsUnsigned) {
        if (in.getType().getIntOrFloatBitWidth() < 64) {
          in_batched = CastIntTensor(b_, in_batched, b_.getI64Type(),
                                     /*is_unsigned=*/true);
        }
      }
      batched_indices_[op.getResult()] =
          BatchedIndex{.window_steps = SmallVector<int64_t>(batch_rank(), 0),
                       .tensor_offset = in_batched};
      return mlir::success();
    }
    if (in.getType().isIndex() && out_type.isSignlessInteger()) {
      batched_tensors_[op.getResult()] = MaterializeBatchedIndex(
          b_, GetBatchedIndex(in), padded_sizes_, out_type, kIsUnsigned);
      return mlir::success();
    }
    return op.emitError("unsupported index_cast inside xtile.batch");
  }

  LogicalResult LowerScalarIndexArith(Operation& op) {
    if (auto add = mlir::dyn_cast<mlir::arith::AddIOp>(&op)) {
      BatchedIndex lhs = GetBatchedIndex(add.getLhs());
      BatchedIndex rhs = GetBatchedIndex(add.getRhs());
      SmallVector<int64_t> steps(batch_rank());
      for (int64_t d = 0; d < batch_rank(); ++d) {
        steps[d] = lhs.window_steps[d] + rhs.window_steps[d];
      }
      RecordBatchedIndex(
          add.getResult(),
          BatchedIndex{
              AddIndexValues(b_, lhs.base, rhs.base), std::move(steps),
              AddOffsetTensors(b_, lhs.tensor_offset, rhs.tensor_offset)});
      return mlir::success();
    }
    if (auto sub = mlir::dyn_cast<mlir::arith::SubIOp>(&op)) {
      BatchedIndex lhs = GetBatchedIndex(sub.getLhs());
      BatchedIndex rhs = GetBatchedIndex(sub.getRhs());
      SmallVector<int64_t> steps(batch_rank());
      for (int64_t d = 0; d < batch_rank(); ++d) {
        steps[d] = lhs.window_steps[d] - rhs.window_steps[d];
      }
      RecordBatchedIndex(
          sub.getResult(),
          BatchedIndex{
              SubIndexValues(b_, lhs.base, rhs.base), std::move(steps),
              AddOffsetTensors(b_, lhs.tensor_offset,
                               ScaleOffsetTensor(b_, rhs.tensor_offset, -1))});
      return mlir::success();
    }
    if (auto mul = mlir::dyn_cast<mlir::arith::MulIOp>(&op)) {
      mlir::APInt scale;
      Value var_side;
      if (!IsBatched(mul.getRhs()) &&
          mlir::matchPattern(mul.getRhs(), mlir::m_ConstantInt(&scale))) {
        var_side = mul.getLhs();
      } else if (!IsBatched(mul.getLhs()) &&
                 mlir::matchPattern(mul.getLhs(),
                                    mlir::m_ConstantInt(&scale))) {
        var_side = mul.getRhs();
      } else {
        return op.emitError(
            "non-constant scale on batched index inside xtile.batch");
      }
      int64_t factor = scale.getSExtValue();
      BatchedIndex operand = GetBatchedIndex(var_side);
      SmallVector<int64_t> steps(batch_rank());
      for (int64_t d = 0; d < batch_rank(); ++d) {
        steps[d] = operand.window_steps[d] * factor;
      }
      RecordBatchedIndex(
          mul.getResult(),
          BatchedIndex{ScaleIndexValue(b_, operand.base, factor),
                       std::move(steps),
                       ScaleOffsetTensor(b_, operand.tensor_offset, factor)});
      return mlir::success();
    }
    return op.emitError("unsupported scalar index op inside xtile.batch: ")
           << op.getName();
  }

  // Splits each `xla.apply_indexing` result into a batch-invariant base
  // expression plus linear contributions from batched index operands, rejecting
  // non-linear expressions of batched inputs.
  LogicalResult LowerApplyIndexing(ApplyIndexingOp op) {
    IndexingMap indexing_map = op.getIndexingMap();
    SymbolicMap sym_map = indexing_map.GetSymbolicMap();
    SymbolicExprContext* ctx = sym_map.GetSymbolicExprContext();
    if (ctx == nullptr || ctx != GetSymbolicExprContext(b_.getContext())) {
      return op.emitError("apply_indexing map has null or foreign context");
    }
    const int64_t num_dims = sym_map.GetNumDims();
    const int64_t num_range_vars = indexing_map.GetRangeVarsCount();
    const int64_t num_operands = op.getNumOperands();
    auto operands = op.getOperands();

    SymbolicExpr zero = CreateSymbolicConstant(0, ctx);

    for (auto [res_idx, result] : llvm::enumerate(op.getResults())) {
      SymbolicExpr expr = sym_map.GetResult(res_idx);
      SymbolicExpr base_expr = expr.Canonicalize();
      BatchedIndex out_idx;
      out_idx.window_steps.assign(batch_rank(), 0);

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
        auto it = batched_indices_.find(operands[i]);
        if (it == batched_indices_.end()) {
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
        std::optional<LinearSplit> split =
            ExtractLinearTerm(base_expr, var_id, zero);
        if (!split.has_value()) {
          return op.emitError(
                     "non-linear batch index expression in apply_indexing: ")
                 << expr.ToString();
        }
        const BatchedIndex& in_idx = it->second;
        for (int64_t d = 0; d < batch_rank(); ++d) {
          out_idx.window_steps[d] += split->coeff * in_idx.window_steps[d];
        }
        out_idx.tensor_offset = AddOffsetTensors(
            b_, out_idx.tensor_offset,
            ScaleOffsetTensor(b_, in_idx.tensor_offset, split->coeff));
        out_idx.base = AddIndexValues(
            b_, out_idx.base, ScaleIndexValue(b_, in_idx.base, split->coeff));
        base_expr = split->rest;
      }

      base_expr = base_expr.Canonicalize();
      if (!base_expr.IsConstantValue(0)) {
        SymbolicExpr remapped =
            ReplaceDimsAndSymbols(base_expr, dim_repls, sym_repls)
                .Canonicalize();
        Value eval_base;
        if (std::optional<int64_t> cst = remapped.TryGetConstantValue()) {
          eval_base = CreateConst(b_, b_.getIndexType(), *cst);
        } else if (remapped.GetType() == SymbolicExprType::kVariable) {
          eval_base = new_operands[remapped.GetValue()];
        } else {
          SymbolicMap new_sym_map =
              SymbolicMap::Get(ctx, new_dim_vars.size(),
                               /*num_symbols=*/0, {remapped});
          IndexingMap new_map(new_sym_map, std::move(new_dim_vars), {}, {});
          eval_base =
              ApplyIndexingOp::create(b_, new_operands, new_map).getResult(0);
        }
        out_idx.base = AddIndexValues(b_, out_idx.base, eval_base);
      }
      RecordBatchedIndex(result, std::move(out_idx));
    }
    return mlir::success();
  }

  // Returns one `(dim, step)` per batch axis if every batch axis maps cleanly
  // to a single positive affine window offset (with no batched tensor offsets).
  std::optional<SmallVector<WindowAxis>> FindWindowAxes(
      mlir::ValueRange offsets) const {
    SmallVector<std::optional<WindowAxis>> axes(batch_rank());
    for (auto [d, offset] : llvm::enumerate(offsets)) {
      if (batched_tensors_.contains(offset)) {
        return std::nullopt;
      }
      auto it = batched_indices_.find(offset);
      if (it == batched_indices_.end()) {
        continue;
      }
      if (it->second.tensor_offset) {
        return std::nullopt;
      }
      for (auto [k, step] : llvm::enumerate(it->second.window_steps)) {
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
    result.reserve(batch_rank());
    for (const std::optional<WindowAxis>& axis : axes) {
      if (!axis.has_value()) {
        return std::nullopt;
      }
      result.push_back(*axis);
    }
    return result;
  }

  // Folds the enclosing batch axes into an `xtile.gather` (handling both
  // `xtile.extract`, which has zero existing batch axes, and `xtile.gather`).
  // Pure affine window axes are prepended at axis 0; otherwise the new batch
  // axes are inserted right after existing window axes and transposed back to
  // the front. Also transposes any batched tensor offset whose
  // `index_batch_dims` would otherwise become non-ascending.
  LogicalResult LowerIndexedLoad(Operation* op, const IndexedLoadSpec& spec) {
    if (IsBatched(spec.source)) {
      return op->emitError("batched load source inside xtile.batch: ")
             << op->getName();
    }
    const int64_t rank_delta = batch_rank();
    std::optional<SmallVector<WindowAxis>> window_axes =
        FindWindowAxes(spec.offsets);
    // `xtile.gather` requires window axes to occupy `[0, len(window_dims))`.
    const int64_t insert_pos =
        window_axes.has_value() ? 0
                                : static_cast<int64_t>(spec.window_dims.size());

    SmallVector<int64_t> batch_bounds(spec.batch_bounds.begin(),
                                      spec.batch_bounds.end());
    batch_bounds.insert(batch_bounds.begin() + insert_pos,
                        logical_sizes_.begin(), logical_sizes_.end());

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
      if (auto tensor_type =
              mlir::dyn_cast<RankedTensorType>(offset.getType())) {
        int64_t rank = tensor_type.getRank();
        SmallVector<int64_t> offset_axes;
        offset_axes.reserve(rank + rank_delta);
        for (int64_t j = 0; j < rank; ++j) {
          int64_t axis = spec.index_batch_dims[cursor++];
          offset_axes.push_back(axis >= insert_pos ? axis + rank_delta : axis);
        }
        if (auto it = batched_tensors_.find(offset);
            it != batched_tensors_.end()) {
          // Insert `[insert_pos, insert_pos + rank_delta)` at its sorted
          // position (existing `offset_axes` are verified strictly ascending
          // and disjoint from the inserted range) and transpose the leading
          // `rank_delta` dims of the batched offset there.
          auto pos_it = llvm::lower_bound(offset_axes, insert_pos);
          int64_t dst_dim = pos_it - offset_axes.begin();
          for (int64_t d = 0; d < rank_delta; ++d) {
            pos_it = offset_axes.insert(pos_it, insert_pos + d) + 1;
          }
          Value batched_offset = it->second;
          if (dst_dim > 0) {
            ArrayRef<int64_t> batched_shape = it->second.getType().getShape();
            SmallVector<int64_t> perm;
            SmallVector<int64_t> transposed_shape;
            perm.reserve(rank + rank_delta);
            transposed_shape.reserve(rank + rank_delta);
            for (int64_t j = 0; j < dst_dim; ++j) {
              perm.push_back(rank_delta + j);
              transposed_shape.push_back(batched_shape[rank_delta + j]);
            }
            for (int64_t d = 0; d < rank_delta; ++d) {
              perm.push_back(d);
              transposed_shape.push_back(batched_shape[d]);
            }
            for (int64_t j = dst_dim; j < rank; ++j) {
              perm.push_back(rank_delta + j);
              transposed_shape.push_back(batched_shape[rank_delta + j]);
            }
            auto transposed_type = RankedTensorType::get(
                transposed_shape, it->second.getType().getElementType());
            batched_offset = mlir::stablehlo::TransposeOp::create(
                b_, transposed_type, batched_offset, perm);
          }
          new_offsets.push_back(batched_offset);
        } else {
          new_offsets.push_back(offset);
        }
        llvm::append_range(new_index_batch_dims, offset_axes);
        continue;
      }
      auto it = batched_indices_.find(offset);
      if (it == batched_indices_.end()) {
        new_offsets.push_back(offset);
      } else if (window_axes.has_value()) {
        new_offsets.push_back(MakeIndexOrZero(b_, it->second.base));
      } else {
        new_offsets.push_back(
            MaterializeBatchedIndex(b_, it->second, padded_sizes_));
        for (int64_t d = 0; d < rank_delta; ++d) {
          new_index_batch_dims.push_back(insert_pos + d);
        }
      }
    }

    auto old_result_type = mlir::cast<RankedTensorType>(spec.result.getType());
    SmallVector<int64_t> gather_shape(spec.gather_shape.begin(),
                                      spec.gather_shape.end());
    gather_shape.insert(gather_shape.begin() + insert_pos,
                        padded_sizes_.begin(), padded_sizes_.end());
    auto gather_type =
        RankedTensorType::get(gather_shape, old_result_type.getElementType());
    TensorValue result = mlir::cast<TensorValue>(
        GatherOp::create(b_, gather_type, spec.source, new_offsets,
                         spec.strides, batch_bounds, new_index_batch_dims,
                         window_dims, window_steps)
            .getResult());

    RankedTensorType out_type =
        PrependBatchDims(old_result_type, padded_sizes_);
    if (insert_pos > 0) {
      SmallVector<int64_t> perm;
      perm.reserve(gather_shape.size());
      for (int64_t d = 0; d < rank_delta; ++d) {
        perm.push_back(insert_pos + d);
      }
      for (int64_t i = 0; i < insert_pos; ++i) {
        perm.push_back(i);
      }
      for (int64_t i = insert_pos + rank_delta;
           i < static_cast<int64_t>(gather_shape.size()); ++i) {
        perm.push_back(i);
      }
      result = mlir::cast<TensorValue>(
          mlir::stablehlo::TransposeOp::create(b_, out_type, result, perm)
              .getResult());
    } else if (gather_type != out_type) {
      result = mlir::cast<TensorValue>(
          mlir::stablehlo::ReshapeOp::create(b_, out_type, result).getResult());
    }
    batched_tensors_[spec.result] = result;
    return mlir::success();
  }

  LogicalResult LowerExtract(ExtractTileOp op) {
    return LowerIndexedLoad(
        op, IndexedLoadSpec{.source = op.getSource(),
                            .offsets = op.getOffsets(),
                            .strides = op.getStrides(),
                            .gather_shape = op.getFullTileShape(),
                            .result = op.getResult()});
  }

  LogicalResult LowerGather(GatherOp op) {
    return LowerIndexedLoad(
        op, IndexedLoadSpec{.source = op.getSource(),
                            .offsets = op.getOffsets(),
                            .strides = op.getStrides(),
                            .batch_bounds = op.getBatchBounds(),
                            .index_batch_dims = op.getIndexBatchDims(),
                            .window_dims = op.getWindowDims(),
                            .window_steps = op.getWindowSteps(),
                            .gather_shape = op.getType().getShape(),
                            .result = op.getResult()});
  }

  LogicalResult LowerMask(MaskOp op) {
    SmallVector<int64_t> bounds(padded_sizes_.begin(), padded_sizes_.end());
    llvm::append_range(bounds, op.getBounds());
    RankedTensorType out_type = PrependBatchDims(op.getType(), padded_sizes_);
    if (IsBatched(op.getValue())) {
      return op.emitError(
          "batched mask value inside xtile.batch is unsupported");
    }
    batched_tensors_[op.getResult()] = mlir::cast<TensorValue>(
        MaskOp::create(b_, out_type, GetBatchedTensor(op.getSource()), bounds,
                       op.getValue())
            .getResult());
    return mlir::success();
  }

  LogicalResult LowerTranspose(mlir::stablehlo::TransposeOp op) {
    SmallVector<int64_t> perm;
    perm.reserve(batch_rank() + op.getPermutation().size());
    for (int64_t d = 0; d < batch_rank(); ++d) {
      perm.push_back(d);
    }
    for (int64_t d : op.getPermutation()) {
      perm.push_back(d + batch_rank());
    }
    RankedTensorType out_type = PrependBatchDims(op.getType(), padded_sizes_);
    batched_tensors_[op.getResult()] = mlir::cast<TensorValue>(
        mlir::stablehlo::TransposeOp::create(
            b_, out_type, GetBatchedTensor(op.getOperand()), perm)
            .getResult());
    return mlir::success();
  }

  LogicalResult LowerBroadcastInDim(mlir::stablehlo::BroadcastInDimOp op) {
    SmallVector<int64_t> dims;
    dims.reserve(batch_rank() + op.getBroadcastDimensions().size());
    for (int64_t d = 0; d < batch_rank(); ++d) {
      dims.push_back(d);
    }
    for (int64_t d : op.getBroadcastDimensions()) {
      dims.push_back(d + batch_rank());
    }
    RankedTensorType out_type = PrependBatchDims(op.getType(), padded_sizes_);
    batched_tensors_[op.getResult()] = mlir::cast<TensorValue>(
        mlir::stablehlo::BroadcastInDimOp::create(
            b_, out_type, GetBatchedTensor(op.getOperand()),
            b_.getDenseI64ArrayAttr(dims))
            .getResult());
    return mlir::success();
  }

  LogicalResult LowerReshape(mlir::stablehlo::ReshapeOp op) {
    RankedTensorType out_type = PrependBatchDims(op.getType(), padded_sizes_);
    batched_tensors_[op.getResult()] = mlir::cast<TensorValue>(
        mlir::stablehlo::ReshapeOp::create(b_, out_type,
                                           GetBatchedTensor(op.getOperand()))
            .getResult());
    return mlir::success();
  }

  LogicalResult LowerReverse(mlir::stablehlo::ReverseOp op) {
    SmallVector<int64_t> dims;
    dims.reserve(op.getDimensions().size());
    for (int64_t d : op.getDimensions()) {
      dims.push_back(d + batch_rank());
    }
    RankedTensorType out_type = PrependBatchDims(op.getType(), padded_sizes_);
    batched_tensors_[op.getResult()] = mlir::cast<TensorValue>(
        mlir::stablehlo::ReverseOp::create(b_, out_type,
                                           GetBatchedTensor(op.getOperand()),
                                           b_.getDenseI64ArrayAttr(dims))
            .getResult());
    return mlir::success();
  }

  LogicalResult LowerSlice(mlir::stablehlo::SliceOp op) {
    SmallVector<int64_t> starts(batch_rank(), 0);
    llvm::append_range(starts, op.getStartIndices());
    SmallVector<int64_t> limits(padded_sizes_.begin(), padded_sizes_.end());
    llvm::append_range(limits, op.getLimitIndices());
    SmallVector<int64_t> strides(batch_rank(), 1);
    llvm::append_range(strides, op.getStrides());
    batched_tensors_[op.getResult()] = mlir::cast<TensorValue>(
        mlir::stablehlo::SliceOp::create(b_, GetBatchedTensor(op.getOperand()),
                                         starts, limits, strides)
            .getResult());
    return mlir::success();
  }

  LogicalResult LowerReduce(mlir::stablehlo::ReduceOp op) {
    llvm::SetVector<Value> captures;
    mlir::getUsedValuesDefinedAbove(op.getBody(), captures);
    for (Value capture : captures) {
      if (IsBatched(capture)) {
        return op.emitError(
            "batched capture inside reduce body in xtile.batch is unsupported");
      }
    }
    SmallVector<Value> inputs;
    inputs.reserve(op.getInputs().size());
    for (Value input : op.getInputs()) {
      inputs.push_back(GetBatchedTensor(input));
    }
    for (Value init : op.getInitValues()) {
      if (IsBatched(init)) {
        return op.emitError(
            "batched reduce init value inside xtile.batch is unsupported");
      }
    }
    SmallVector<int64_t> dims;
    dims.reserve(op.getDimensions().size());
    for (int64_t d : op.getDimensions()) {
      dims.push_back(d + batch_rank());
    }
    SmallVector<Type> result_types;
    result_types.reserve(op.getNumResults());
    for (Value res : op.getResults()) {
      result_types.push_back(PrependBatchDims(res.getType(), padded_sizes_));
    }
    auto new_reduce = mlir::stablehlo::ReduceOp::create(
        b_, result_types, inputs, op.getInitValues(),
        b_.getDenseI64ArrayAttr(dims));
    mlir::IRMapping mapping;
    op.getBody().cloneInto(&new_reduce.getBody(), mapping);
    for (auto [old_res, new_res] :
         llvm::zip(op.getResults(), new_reduce.getResults())) {
      batched_tensors_[old_res] = mlir::cast<TensorValue>(new_res);
    }
    return mlir::success();
  }

  LogicalResult LowerConcatenate(mlir::stablehlo::ConcatenateOp op) {
    SmallVector<Value> inputs;
    inputs.reserve(op.getInputs().size());
    for (Value input : op.getInputs()) {
      inputs.push_back(GetBatchedTensor(input));
    }
    RankedTensorType out_type = PrependBatchDims(op.getType(), padded_sizes_);
    batched_tensors_[op.getResult()] = mlir::cast<TensorValue>(
        mlir::stablehlo::ConcatenateOp::create(b_, out_type, inputs,
                                               op.getDimension() + batch_rank())
            .getResult());
    return mlir::success();
  }

  LogicalResult LowerElementwise(Operation& op) {
    for (Value operand : op.getOperands()) {
      if (mlir::getElementTypeOrSelf(operand.getType()).isIndex()) {
        return op.emitError(
                   "unsupported index operand on elementwise op inside "
                   "xtile.batch: ")
               << op.getName();
      }
    }
    for (Value result : op.getResults()) {
      if (mlir::getElementTypeOrSelf(result.getType()).isIndex()) {
        return op.emitError(
                   "unsupported index result on elementwise op inside "
                   "xtile.batch: ")
               << op.getName();
      }
    }
    SmallVector<Value> new_operands;
    new_operands.reserve(op.getNumOperands());
    for (Value operand : op.getOperands()) {
      new_operands.push_back(GetBatchedTensor(operand));
    }
    // `arith.select` / `stablehlo.select` allow a scalar or 0D `i1` condition
    // paired with ranked tensor values; once batched, expand `tensor<B...xi1>`
    // to match the full value shape `[B..., S...]`.
    if (mlir::isa<mlir::arith::SelectOp, mlir::stablehlo::SelectOp>(&op) &&
        mlir::isa<RankedTensorType>(op.getOperand(1).getType())) {
      auto cond_rt =
          mlir::dyn_cast<RankedTensorType>(op.getOperand(0).getType());
      if (!cond_rt || cond_rt.getRank() == 0) {
        auto val_type = mlir::cast<RankedTensorType>(new_operands[1].getType());
        SmallVector<int64_t> cond_dims;
        cond_dims.reserve(batch_rank());
        for (int64_t d = 0; d < batch_rank(); ++d) {
          cond_dims.push_back(d);
        }
        new_operands[0] =
            BroadcastInDims(b_, mlir::cast<TensorValue>(new_operands[0]),
                            val_type.getShape(), cond_dims);
      }
    }
    SmallVector<Type> result_types;
    result_types.reserve(op.getNumResults());
    for (Value result : op.getResults()) {
      result_types.push_back(PrependBatchDims(result.getType(), padded_sizes_));
    }
    mlir::OperationState state(op.getLoc(), op.getName(), new_operands,
                               result_types, op.getAttrs());
    Operation* new_op = b_.create(state);
    for (auto [old_res, new_res] :
         llvm::zip(op.getResults(), new_op->getResults())) {
      batched_tensors_[old_res] = mlir::cast<TensorValue>(new_res);
    }
    return mlir::success();
  }

  ImplicitLocOpBuilder& b_;
  SmallVector<int64_t> padded_sizes_;
  SmallVector<int64_t> logical_sizes_;
  llvm::DenseMap<Value, TensorValue> batched_tensors_;
  llvm::DenseMap<Value, BatchedIndex> batched_indices_;
};

struct LowerBatchPass : public impl::LowerBatchPassBase<LowerBatchPass> {
  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    mlir::WalkResult result =
        module.walk<mlir::WalkOrder::PostOrder>([](BatchOp batch) {
          ImplicitLocOpBuilder b(batch.getLoc(), batch);
          ArrayRef<int64_t> logical_sizes = batch.getSizes();
          ArrayRef<int64_t> padded_sizes =
              mlir::cast<RankedTensorType>(batch.getResults().front().getType())
                  .getShape()
                  .take_front(logical_sizes.size());
          BatchLowerer lowerer(b, padded_sizes, logical_sizes);
          if (mlir::failed(lowerer.Run(batch))) {
            return mlir::WalkResult::interrupt();
          }
          return mlir::WalkResult::advance();
        });
    if (result.wasInterrupted()) {
      signalPassFailure();
    }
  }
};

}  // namespace

}  // namespace xla::xtile
