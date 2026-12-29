/* Copyright 2025 The OpenXLA Authors.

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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/backends/gpu/codegen/triton/collective_emitter.h"
#include "xla/backends/gpu/codegen/triton/ir/triton_xla_ops.h"  // IWYU pragma: keep
#include "xla/backends/gpu/codegen/triton/transforms/lowering_utils.h"
#include "xla/backends/gpu/codegen/triton/transforms/passes.h"
#include "xla/codegen/xtile/codegen/dot_algorithms.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/translate/mhlo_to_hlo/attribute_exporter.h"
#include "xla/service/algorithm_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/tensor_float_32_utils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::xla {

namespace ttir = ::mlir::triton;

#define GEN_PASS_DEF_STABLEHLOLOWERTOTRITONPASS
#include "xla/backends/gpu/codegen/triton/transforms/passes.h.inc"

namespace {

class LowerIotaToMakeRange : public mlir::OpRewritePattern<stablehlo::IotaOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

 private:
  mlir::LogicalResult matchAndRewrite(
      stablehlo::IotaOp op, mlir::PatternRewriter& rewriter) const override {
    auto result_type = op.getResult().getType();

    if (result_type.getRank() != 1) {
      return rewriter.notifyMatchFailure(
          op->getLoc(), "tt.make_range is only supported for 1D outputs.");
    }

    if (!result_type.getElementType().isSignlessInteger(32)) {
      return rewriter.notifyMatchFailure(
          op->getLoc(), "tt.make_range is only supported for integer types.");
    }

    auto iota_end = result_type.getDimSize(0);

    rewriter.replaceOpWithNewOp<ttir::MakeRangeOp>(op, result_type,
                                                   /*start=*/0, iota_end);
    return mlir::success();
  }
};

class LowerBroadcastInDim
    : public mlir::OpRewritePattern<stablehlo::BroadcastInDimOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

 private:
  mlir::LogicalResult matchAndRewrite(
      stablehlo::BroadcastInDimOp op,
      mlir::PatternRewriter& rewriter) const override {
    mlir::ImplicitLocOpBuilder builder(op.getLoc(), rewriter);
    auto input_tensor = op.getOperand();
    auto input_shape = input_tensor.getType().getShape();
    auto output_shape = op.getResult().getType().getShape();
    auto broadcast_dims = op.getBroadcastDimensions();

    if (input_shape.empty()) {
      auto broadcast_dim_input = op.getOperand();

      auto extracted = mlir::tensor::ExtractOp::create(rewriter, op.getLoc(),
                                                       broadcast_dim_input);
      if (output_shape.empty()) {
        rewriter.replaceOpWithNewOp<tensor::FromElementsOp>(
            op, RankedTensorType::get({}, extracted.getType()),
            ValueRange{extracted});
        return mlir::success();
      }
      rewriter.replaceOpWithNewOp<ttir::SplatOp>(op, op.getResult().getType(),
                                                 extracted);
      return mlir::success();
    }
    int64_t axis = 0;
    int64_t input_dim_id = 0;
    for (int output_dim_id = 0; output_dim_id < output_shape.size();
         output_dim_id++) {
      if (input_dim_id < broadcast_dims.size() &&
          output_dim_id == broadcast_dims[input_dim_id]) {
        // The dim is not broadcasted. Validate matching dim sizes.
        CHECK_EQ(input_shape[input_dim_id], output_shape[output_dim_id]);
        ++input_dim_id;
        axis = output_dim_id + 1;
        continue;
      }
      input_tensor = ttir::ExpandDimsOp::create(builder, input_tensor, axis);
    }
    rewriter.replaceOpWithNewOp<ttir::BroadcastOp>(op, op.getResult().getType(),
                                                   input_tensor);

    return mlir::success();
  }
};

class LowerReduce : public mlir::OpRewritePattern<stablehlo::ReduceOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

 private:
  // Checks if a single init_value is a neutral constant for the reducer op.
  bool IsInitValueNeutral(mlir::Operation& reducer_op, Value init_val) const {
    auto const_op = init_val.getDefiningOp<stablehlo::ConstantOp>();
    if (!const_op) {
      return false;
    }
    auto dense_attr = mlir::dyn_cast<DenseElementsAttr>(const_op.getValue());
    if (!dense_attr || !dense_attr.isSplat()) {
      return false;
    }

    Type elem_type = dense_attr.getElementType();
    if (elem_type.isF32() || elem_type.isF64() || elem_type.isF16() ||
        elem_type.isBF16()) {
      double val = dense_attr.getSplatValue<FloatAttr>().getValueAsDouble();
      if (isa<arith::AddFOp, stablehlo::AddOp>(reducer_op)) {
        return val == 0.0;
      }
      if (isa<arith::MulFOp, stablehlo::MulOp>(reducer_op)) {
        return val == 1.0;
      }
      if (isa<arith::MaximumFOp, stablehlo::MaxOp>(reducer_op)) {
        return std::isinf(val) && val < 0;
      }
      if (isa<arith::MinimumFOp, stablehlo::MinOp>(reducer_op)) {
        return std::isinf(val) && val > 0;
      }
      return false;
    }

    if (elem_type.isIntOrIndex()) {
      int64_t val = dense_attr.getSplatValue<IntegerAttr>().getInt();
      unsigned bitwidth = elem_type.getIntOrFloatBitWidth();
      bool is_unsigned = elem_type.isUnsignedInteger();
      if (isa<arith::AddIOp, stablehlo::AddOp>(reducer_op)) {
        return val == 0;
      }
      if (isa<arith::MulIOp, stablehlo::MulOp>(reducer_op)) {
        return val == 1;
      }
      if (isa<arith::MaxSIOp>(reducer_op) ||
          (isa<stablehlo::MaxOp>(reducer_op) && !is_unsigned)) {
        return val == llvm::APInt::getSignedMinValue(bitwidth).getSExtValue();
      }
      if (isa<arith::MaxUIOp>(reducer_op) ||
          (isa<stablehlo::MaxOp>(reducer_op) && is_unsigned)) {
        return val == 0;
      }
      if (isa<arith::MinSIOp>(reducer_op) ||
          (isa<stablehlo::MinOp>(reducer_op) && !is_unsigned)) {
        return val == llvm::APInt::getSignedMaxValue(bitwidth).getSExtValue();
      }
      if (isa<arith::MinUIOp>(reducer_op) ||
          (isa<stablehlo::MinOp>(reducer_op) && is_unsigned)) {
        return static_cast<uint64_t>(val) ==
               llvm::APInt::getMaxValue(bitwidth).getZExtValue();
      }
      return false;
    }

    return false;
  }

  // Checks if all init_values are neutral constants for the reducer.
  bool AllInitValuesAreNeutral(stablehlo::ReduceOp op,
                               mlir::Block& old_block) const {
    auto body_ops = old_block.without_terminator();
    if (body_ops.empty() ||
        std::distance(body_ops.begin(), body_ops.end()) != 1) {
      return false;
    }
    mlir::Operation& reducer_op = *body_ops.begin();
    return llvm::all_of(op.getInitValues(), [&](Value init_val) {
      return IsInitValueNeutral(reducer_op, init_val);
    });
  }

  // Populates the region block of the ttir::ReduceOp with converted operands
  // and cloned reducer block ops from the stablehlo::ReduceOp.
  void BuildTritonReduceBlock(stablehlo::ReduceOp op, mlir::Block& old_block,
                              Region& triton_reduce_region,
                              mlir::PatternRewriter& rewriter) const {
    llvm::SmallVector<Type> arg_types;
    llvm::SmallVector<mlir::Location> arg_locs;
    for (auto old_arg_type : old_block.getArgumentTypes()) {
      arg_types.push_back(
          llvm::cast<ShapedType>(old_arg_type).getElementType());
      arg_locs.push_back(op.getLoc());
    }
    rewriter.createBlock(&triton_reduce_region, triton_reduce_region.begin(),
                         arg_types, arg_locs);

    mlir::IRMapping mapping;
    Block& triton_reduce_region_block = triton_reduce_region.front();
    rewriter.setInsertionPointToStart(&triton_reduce_region_block);
    for (auto [old_arg, new_arg] :
         llvm::zip(old_block.getArguments(),
                   triton_reduce_region_block.getArguments())) {
      auto to_tensor_op = mlir::tensor::FromElementsOp::create(
          rewriter, op.getLoc(), old_arg.getType(), new_arg);
      mapping.map(old_arg, to_tensor_op);
    }

    for (mlir::Operation& reduce_body_op : old_block.without_terminator()) {
      rewriter.clone(reduce_body_op, mapping);
    }

    SmallVector<Value> return_operands;
    for (Value operand : old_block.getTerminator()->getOperands()) {
      return_operands.push_back(mlir::tensor::ExtractOp::create(
          rewriter, op->getLoc(), mapping.lookupOrDefault(operand)));
    }
    ttir::ReduceReturnOp::create(rewriter, op.getLoc(), return_operands);
  }

  Value AdaptOperandToMultiDim(Value val, ShapedType target_shaped_type,
                               Location loc,
                               mlir::PatternRewriter& rewriter) const {
    if (!target_shaped_type || target_shaped_type.getRank() == 0) {
      return val;
    }
    Type val_type = val.getType();
    if (auto val_shaped_type = mlir::dyn_cast<ShapedType>(val_type)) {
      if (val_shaped_type == target_shaped_type) {
        return val;
      }
      if (val_shaped_type.getRank() == 0) {
        auto target_type = mlir::RankedTensorType::get(
            target_shaped_type.getShape(), val_shaped_type.getElementType());
        return mlir::stablehlo::BroadcastInDimOp::create(
            rewriter, loc, target_type, val, rewriter.getDenseI64ArrayAttr({}));
      }
    } else {
      Value tensor_0d = mlir::tensor::FromElementsOp::create(
          rewriter, loc, mlir::RankedTensorType::get({}, val_type), val);
      auto target_type =
          mlir::RankedTensorType::get(target_shaped_type.getShape(), val_type);
      return mlir::stablehlo::BroadcastInDimOp::create(
          rewriter, loc, target_type, tensor_0d,
          rewriter.getDenseI64ArrayAttr({}));
    }
    return val;
  }

  // Combines the results of the ttir::ReduceOp with the init_values
  // post-reduction by cloning the reducer block operations.
  llvm::SmallVector<Value> CombineReduceResultsWithInitValues(
      stablehlo::ReduceOp op, ttir::ReduceOp triton_reduce_op,
      mlir::Block& old_block, mlir::PatternRewriter& rewriter) const {
    rewriter.setInsertionPointAfter(triton_reduce_op);

    std::size_t num_inputs = op.getInputs().size();
    llvm::SmallVector<Value> res_tensors;
    res_tensors.reserve(num_inputs);
    llvm::SmallVector<Value> broadcasted_inits;
    broadcasted_inits.reserve(num_inputs);

    for (auto [idx, tuple] :
         llvm::enumerate(llvm::zip(triton_reduce_op.getResults(),
                                   op.getInitValues(), op.getResultTypes()))) {
      auto [triton_result, init_val, op_result_type] = tuple;
      Value res_tensor = triton_result;
      auto result_shaped_type = mlir::cast<mlir::ShapedType>(op_result_type);
      if (result_shaped_type.getRank() == 0) {
        if (!mlir::isa<mlir::ShapedType>(triton_result.getType())) {
          res_tensor = mlir::tensor::FromElementsOp::create(
              rewriter, op.getLoc(), op_result_type, triton_result);
        } else {
          res_tensor = mlir::stablehlo::ReshapeOp::create(
              rewriter, op.getLoc(), op_result_type, triton_result);
        }
      }
      res_tensors.push_back(res_tensor);

      Value broadcasted_init = init_val;
      if (auto shaped_type =
              mlir::dyn_cast<mlir::ShapedType>(res_tensor.getType())) {
        if (shaped_type.getRank() == 0) {
          broadcasted_init = mlir::stablehlo::ReshapeOp::create(
              rewriter, op.getLoc(), shaped_type, init_val);
        } else {
          broadcasted_init = mlir::stablehlo::BroadcastInDimOp::create(
              rewriter, op.getLoc(), shaped_type, init_val,
              rewriter.getDenseI64ArrayAttr({}));
        }
      }
      broadcasted_inits.push_back(broadcasted_init);
    }

    mlir::IRMapping combine_mapping;
    for (std::size_t i = 0; i < num_inputs; ++i) {
      // Argument i is the accumulator, argument num_inputs + i is the current
      // element. The tt.reduce result plays the role of the element here, the
      // init value the role of the accumulator.
      combine_mapping.map(old_block.getArgument(i), broadcasted_inits[i]);
      combine_mapping.map(old_block.getArgument(num_inputs + i),
                          res_tensors[i]);
    }

    for (mlir::Operation& body_op : old_block.without_terminator()) {
      bool is_multi_dim = false;
      ShapedType target_shaped_ty = nullptr;
      Value first_res = res_tensors[0];
      if (auto shaped_ty =
              mlir::dyn_cast<mlir::ShapedType>(first_res.getType())) {
        is_multi_dim = shaped_ty.getRank() > 0;
        target_shaped_ty = shaped_ty;
      }
      SmallVector<Type> new_result_types;
      for (Type orig_type : body_op.getResultTypes()) {
        if (is_multi_dim) {
          Type elem_type = mlir::getElementTypeOrSelf(orig_type);
          new_result_types.push_back(mlir::RankedTensorType::get(
              target_shaped_ty.getShape(), elem_type));
        } else {
          new_result_types.push_back(orig_type);
        }
      }
      OperationState state(body_op.getLoc(), body_op.getName().getStringRef());
      for (Value operand : body_op.getOperands()) {
        Value operand_val = combine_mapping.lookupOrDefault(operand);
        if (is_multi_dim && target_shaped_ty) {
          operand_val = AdaptOperandToMultiDim(operand_val, target_shaped_ty,
                                               body_op.getLoc(), rewriter);
        }
        state.addOperands(operand_val);
      }
      state.addTypes(new_result_types);
      state.addAttributes(body_op.getAttrs());
      Operation* cloned_op = rewriter.create(state);
      for (auto [orig_res, cloned_res] :
           llvm::zip(body_op.getResults(), cloned_op->getResults())) {
        combine_mapping.map(orig_res, cloned_res);
      }
    }

    llvm::SmallVector<Value> new_results;
    for (std::size_t i = 0; i < num_inputs; ++i) {
      Value combined_res = combine_mapping.lookupOrDefault(
          old_block.getTerminator()->getOperand(i));
      new_results.push_back(combined_res);
    }
    return new_results;
  }

  mlir::LogicalResult matchAndRewrite(
      stablehlo::ReduceOp op, mlir::PatternRewriter& rewriter) const override {
    auto dimensions = op.getDimensions();

    SmallVector<int64_t> sorted_dims(dimensions.begin(), dimensions.end());
    llvm::sort(sorted_dims);

    SmallVector<Value> reduce_inputs(op.getInputs().begin(),
                                     op.getInputs().end());
    int32_t reduce_axis = sorted_dims[0];

    if (sorted_dims.size() > 1) {
      auto input_shape =
          cast<RankedTensorType>(reduce_inputs[0].getType()).getShape();
      int64_t rank = input_shape.size();
      bool is_contiguous =
          (sorted_dims.back() - sorted_dims.front() + 1 == sorted_dims.size());

      SmallVector<int64_t> collapsed_shape;
      if (is_contiguous) {
        int64_t first = sorted_dims.front();
        int64_t last = sorted_dims.back();
        collapsed_shape.reserve(rank - sorted_dims.size() + 1);
        for (int64_t i = 0; i < first; ++i) {
          collapsed_shape.push_back(input_shape[i]);
        }
        int64_t reduced_size = 1;
        for (int64_t d : sorted_dims) {
          reduced_size *= input_shape[d];
        }
        collapsed_shape.push_back(reduced_size);
        for (int64_t i = last + 1; i < rank; ++i) {
          collapsed_shape.push_back(input_shape[i]);
        }
        reduce_axis = first;
        for (Value& val : reduce_inputs) {
          val = ttir::ReshapeOp::create(rewriter, op.getLoc(), collapsed_shape,
                                        val);
        }
      } else {
        SmallVector<bool> is_reduced(rank, false);
        for (int64_t d : sorted_dims) {
          is_reduced[d] = true;
        }
        SmallVector<int32_t> permutation;
        permutation.reserve(rank);
        collapsed_shape.reserve(rank - sorted_dims.size() + 1);
        for (int64_t i = 0; i < rank; ++i) {
          if (!is_reduced[i]) {
            permutation.push_back(i);
            collapsed_shape.push_back(input_shape[i]);
          }
        }
        reduce_axis = collapsed_shape.size();
        int64_t reduced_size = 1;
        for (int64_t d : sorted_dims) {
          permutation.push_back(d);
          reduced_size *= input_shape[d];
        }
        collapsed_shape.push_back(reduced_size);
        for (Value& val : reduce_inputs) {
          val = ttir::TransOp::create(rewriter, op.getLoc(), val, permutation);
          val = ttir::ReshapeOp::create(rewriter, op.getLoc(), collapsed_shape,
                                        val);
        }
      }
    }

    // In case shlo returns a 0 rank tensor triton needs to return a scalar as
    // triton doesn't support 0 rank tensors.
    SmallVector<Type> final_result_types;
    final_result_types.reserve(op.getNumResults());
    for (auto result : op.getResults()) {
      auto shaped_type = cast<mlir::ShapedType>(result.getType());
      if (shaped_type.getRank() == 0) {
        final_result_types.push_back(shaped_type.getElementType());
      } else {
        final_result_types.push_back(shaped_type);
      }
    }

    mlir::Block& old_block = op.getBody().front();
    // TODO(b/525357362): Study lowering argmax and argmin to separate
    // single-input tt.reduce ops, as Triton's own argmax does (see
    // `_argminmax_index` in python/triton/language/standard.py).
    auto triton_reduce_op = ttir::ReduceOp::create(
        rewriter, op.getLoc(), final_result_types, reduce_inputs, reduce_axis,
        ttir::InThreadReductionAttr{});

    BuildTritonReduceBlock(op, old_block, triton_reduce_op.getCombineOp(),
                           rewriter);
    rewriter.setInsertionPointAfter(triton_reduce_op);

    llvm::SmallVector<Value> new_results;
    if (AllInitValuesAreNeutral(op, old_block)) {
      for (auto [triton_result, op_result_type] :
           llvm::zip(triton_reduce_op.getResults(), op.getResultTypes())) {
        auto result_shaped_type = mlir::cast<mlir::ShapedType>(op_result_type);
        if (result_shaped_type.getRank() == 0) {
          if (!mlir::isa<mlir::ShapedType>(triton_result.getType())) {
            new_results.push_back(mlir::tensor::FromElementsOp::create(
                rewriter, op.getLoc(), op_result_type, triton_result));
          } else {
            new_results.push_back(mlir::stablehlo::ReshapeOp::create(
                rewriter, op.getLoc(), op_result_type, triton_result));
          }
        } else {
          new_results.push_back(triton_result);
        }
      }
    } else {
      new_results = CombineReduceResultsWithInitValues(op, triton_reduce_op,
                                                       old_block, rewriter);
    }

    rewriter.replaceOp(op, new_results);
    return mlir::success();
  }
};

// LowerReshape is now defined in lowering_utils.h

namespace {

LogicalResult PopulateOperandPrecision(PatternRewriter& rewriter,
                                       stablehlo::DotGeneralOp op,
                                       stablehlo::Precision& lhs_precision,
                                       stablehlo::Precision& rhs_precision) {
  auto precision_config = op.getPrecisionConfig();

  if (!precision_config.has_value()) {
    return rewriter.notifyMatchFailure(op->getLoc(),
                                       "Dot op must have precision config.");
  }

  if (precision_config.value().size() != 2) {
    return rewriter.notifyMatchFailure(
        op->getLoc(),
        "Dot op must have exactly two precisions. One for lhs and one for "
        "rhs.");
  }

  auto lhs_precision_attr =
      mlir::cast<stablehlo::PrecisionAttr>(precision_config.value()[0]);
  auto rhs_precision_attr =
      mlir::cast<stablehlo::PrecisionAttr>(precision_config.value()[1]);

  lhs_precision = lhs_precision_attr.getValue();
  rhs_precision = rhs_precision_attr.getValue();

  return mlir::success();
}

::xla::PrecisionConfig::Precision StableHloPrecisionToXlaPrecision(
    stablehlo::Precision precision) {
  switch (precision) {
    case stablehlo::Precision::DEFAULT:
      return ::xla::PrecisionConfig::DEFAULT;
    case stablehlo::Precision::HIGH:
      return ::xla::PrecisionConfig::HIGH;
    case stablehlo::Precision::HIGHEST:
      return ::xla::PrecisionConfig::HIGHEST;
    default:
      LOG(FATAL) << "Unsupported precision";
  }
}

// Triton implementations of dot algorithms.

struct TritonPrecisionSpec {
  ::xla::PrecisionConfig::Algorithm algorithm;
  // Encodes `tt.dot`'s `inputPrecision` attribute.
  ttir::InputPrecision ttir_input_precision;
  mlir::stablehlo::Precision lhs_operand_precision =
      mlir::stablehlo::Precision::DEFAULT;
  mlir::stablehlo::Precision rhs_operand_precision =
      mlir::stablehlo::Precision::DEFAULT;
};

mlir::Type ElementType(mlir::Value v) { return mlir::getElementTypeOrSelf(v); }

using AlgorithmEmitter = absl::StatusOr<Value> (*)(
    mlir::ImplicitLocOpBuilder&, const ::xla::xtile::DotOperands&,
    const TritonPrecisionSpec&);

absl::StatusOr<Value> EmitDotAlgUnset(
    mlir::ImplicitLocOpBuilder& b,
    const ::xla::xtile::DotOperands& dot_operands,
    const TritonPrecisionSpec& precision_spec) {
  // Execute matrix multiplication of input tiles and pass the accumulator.
  // TODO(manany): Should be looked into once we enable Hopper workloads.
  // maxNumImpreciseAcc flag was introduced for Hopper to accumulate in a
  // lower precision than the output type. The change was introduced here:
  // https://github.com/openai/triton/commit/31b0c521427109a8eda609b58d756c380b21599a
  Value lhs = dot_operands.lhs;
  Value rhs = dot_operands.rhs;
  Value acc = dot_operands.accumulator;

  int max_num_imprecise_acc = 0;
  if ((ElementType(lhs).isFloat(8) || ElementType(rhs).isFloat(8)) &&
      precision_spec.lhs_operand_precision !=
          mlir::stablehlo::Precision::HIGHEST &&
      precision_spec.rhs_operand_precision !=
          mlir::stablehlo::Precision::HIGHEST) {
    // For fp8 dots with default precision, disable accumulator promotion to
    // mimic cuBLAS fast accumulation; HIGHEST keeps max_num_imprecise_acc = 0.
    max_num_imprecise_acc = std::numeric_limits<int>::max();
  }

  return ttir::DotOp::create(
      b, lhs, rhs, acc,
      /*inputPrecision=*/precision_spec.ttir_input_precision,
      /*maxNumImpreciseAcc=*/max_num_imprecise_acc);
}

absl::StatusOr<Value> EmitRegularDot(
    mlir::ImplicitLocOpBuilder& b,
    const ::xla::xtile::DotOperands& dot_operands,
    const TritonPrecisionSpec& precision_spec) {
  Value lhs = dot_operands.lhs;
  Value rhs = dot_operands.rhs;

  int max_num_imprecise_acc = 0;
  if ((ElementType(lhs).isFloat(8) || ElementType(rhs).isFloat(8)) &&
      precision_spec.lhs_operand_precision !=
          mlir::stablehlo::Precision::HIGHEST &&
      precision_spec.rhs_operand_precision !=
          mlir::stablehlo::Precision::HIGHEST) {
    // For fp8 dots with default precision, disable accumulator promotion to
    // mimic cuBLAS fast accumulation; HIGHEST keeps max_num_imprecise_acc = 0.
    max_num_imprecise_acc = std::numeric_limits<int>::max();
  }

  // Cast F32 inputs to BF16 if the algorithm is BF16_BF16_F32.
  // TODO(bchetioui): abstract this.
  if (precision_spec.algorithm ==
      ::xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32) {
    if (ElementType(lhs).isF32()) {
      auto lhs_shaped = mlir::cast<ShapedType>(lhs.getType());
      lhs = arith::TruncFOp::create(b, lhs_shaped.clone(b.getBF16Type()), lhs);
    }

    if (ElementType(rhs).isF32()) {
      auto rhs_shaped = mlir::cast<ShapedType>(rhs.getType());
      rhs = arith::TruncFOp::create(b, rhs_shaped.clone(b.getBF16Type()), rhs);
    }
  }

  return ttir::DotOp::create(
      b, dot_operands.lhs, dot_operands.rhs, dot_operands.accumulator,
      /*inputPrecision=*/precision_spec.ttir_input_precision,
      /*maxNumImpreciseAcc=*/max_num_imprecise_acc);
}

// If lhs is 1.0, we will have lhs_high = 1.0 and lhs_low = 0.0.
// If rhs is +infinity, we will have:
// +infinity * 1.0 = +infinity
// +infinity * 0.0 = NaN
// We would get the wrong result if we sum these partial products. Instead, we
// must override any accumulated result if the last partial product is
// non-finite. See b/115844437.
Value ZeroNaNs(mlir::ImplicitLocOpBuilder& b, Value input) {
  Value positive_inf = ::xla::xtile::CreateConst<float>(
      b, b.getF32Type(), std::numeric_limits<float>::infinity(),
      mlir::cast<ShapedType>(input.getType()).getShape());
  Value abs_input = math::AbsFOp::create(b, input);
  Value is_finite = arith::CmpFOp::create(b, arith::CmpFPredicate::OGT,
                                          positive_inf, abs_input);
  return arith::SelectOp::create(b, is_finite, input,
                                 ::xla::xtile::ZerosLike(b, input));
}

absl::Status ExpectType(Value v, Type expected_type) {
  if (ElementType(v) != expected_type) {
    std::string expected_type_str, actual_type_str;
    {
      llvm::raw_string_ostream os_expected(expected_type_str);
      llvm::raw_string_ostream os_actual(actual_type_str);
      expected_type.print(os_expected);
      ElementType(v).print(os_actual);
    }
    return absl::FailedPreconditionError(absl::StrCat(
        "Expected type ", expected_type_str, " but got ", actual_type_str));
  }
  return absl::OkStatus();
}

std::vector<Value> SplitF32(mlir::ImplicitLocOpBuilder& b, Value input,
                            int split_count) {
  std::vector<Value> split_inputs;
  split_inputs.reserve(split_count);
  auto shaped_type = mlir::cast<ShapedType>(input.getType());
  Type bf16_type = shaped_type.clone(b.getBF16Type());
  Type f32_type = shaped_type.clone(b.getF32Type());
  for (int i = 0; i < split_count; ++i) {
    Value input_as_bf16 = arith::TruncFOp::create(b, bf16_type, input);
    if (i != split_count - 1) {
      Value input_as_f32 = arith::ExtFOp::create(b, f32_type, input_as_bf16);
      input = arith::SubFOp::create(b, input, input_as_f32);
    }
    split_inputs.push_back(input_as_bf16);
  }
  return split_inputs;
}

Value IEEEDot(mlir::ImplicitLocOpBuilder& b, Value lhs, Value rhs, Value acc) {
  return ttir::DotOp::create(b, lhs, rhs, acc,
                             /*inputPrecision=*/ttir::InputPrecision::IEEE,
                             /*maxNumImpreciseAcc=*/0);
}

// Leverages BF16 datatype for F32 matmul computation. It follows the guidance
// from https://arxiv.org/pdf/1904.06376.pdf.
absl::StatusOr<Value> EmitBF16x9Matmul(
    mlir::ImplicitLocOpBuilder& b,
    const ::xla::xtile::DotOperands& dot_operands,
    const TritonPrecisionSpec& precision_spec) {
  constexpr int kNumParts = 3;
  constexpr int kHigh = 0;
  constexpr int kMid = 1;
  constexpr int kLow = 2;

  Type f32 = b.getF32Type();
  ABSL_RETURN_IF_ERROR(ExpectType(dot_operands.lhs, f32));
  ABSL_RETURN_IF_ERROR(ExpectType(dot_operands.rhs, f32));
  ABSL_RETURN_IF_ERROR(ExpectType(dot_operands.accumulator, f32));

  std::vector<Value> lhs_parts = SplitF32(b, dot_operands.lhs, kNumParts);
  std::vector<Value> rhs_parts = SplitF32(b, dot_operands.rhs, kNumParts);

  Value result = ::xla::xtile::ZerosLike(b, dot_operands.accumulator);

  result = IEEEDot(b, lhs_parts[kLow], rhs_parts[kLow], result);
  result = IEEEDot(b, lhs_parts[kMid], rhs_parts[kLow], result);
  result = IEEEDot(b, lhs_parts[kLow], rhs_parts[kMid], result);

  result = IEEEDot(b, lhs_parts[kMid], rhs_parts[kMid], result);

  result = IEEEDot(b, lhs_parts[kLow], rhs_parts[kHigh], result);
  result = IEEEDot(b, lhs_parts[kHigh], rhs_parts[kLow], result);

  result = IEEEDot(b, lhs_parts[kMid], rhs_parts[kHigh], result);
  result = IEEEDot(b, lhs_parts[kHigh], rhs_parts[kMid], result);

  result = ZeroNaNs(b, result);
  result = IEEEDot(b, lhs_parts[kHigh], rhs_parts[kHigh], result);
  result = arith::AddFOp::create(b, dot_operands.accumulator, result);
  return result;
}

// Leverages BF16 datatype for F32 matmul computation. It follows the guidance
// from https://arxiv.org/pdf/1904.06376.pdf.
absl::StatusOr<Value> EmitBF16x6Matmul(
    mlir::ImplicitLocOpBuilder& b,
    const ::xla::xtile::DotOperands& dot_operands,
    const TritonPrecisionSpec& precision_spec) {
  constexpr int kNumParts = 3;
  constexpr int kHigh = 0;
  constexpr int kMid = 1;
  constexpr int kLow = 2;

  Type f32 = b.getF32Type();
  ABSL_RETURN_IF_ERROR(ExpectType(dot_operands.lhs, f32));
  ABSL_RETURN_IF_ERROR(ExpectType(dot_operands.rhs, f32));
  ABSL_RETURN_IF_ERROR(ExpectType(dot_operands.accumulator, f32));

  std::vector<Value> lhs_parts = SplitF32(b, dot_operands.lhs, kNumParts);
  std::vector<Value> rhs_parts = SplitF32(b, dot_operands.rhs, kNumParts);

  Value result = ::xla::xtile::ZerosLike(b, dot_operands.accumulator);

  result = IEEEDot(b, lhs_parts[kMid], rhs_parts[kMid], result);

  result = IEEEDot(b, lhs_parts[kLow], rhs_parts[kHigh], result);
  result = IEEEDot(b, lhs_parts[kHigh], rhs_parts[kLow], result);

  result = IEEEDot(b, lhs_parts[kMid], rhs_parts[kHigh], result);
  result = IEEEDot(b, lhs_parts[kHigh], rhs_parts[kMid], result);

  result = ZeroNaNs(b, result);
  result = IEEEDot(b, lhs_parts[kHigh], rhs_parts[kHigh], result);
  result = arith::AddFOp::create(b, dot_operands.accumulator, result);
  return result;
}

// Compute F32 matmul with 3 BF16 dots. It is less accurate than
// EmitBF16x6Matmul.
absl::StatusOr<Value> EmitBF16x3Matmul(
    mlir::ImplicitLocOpBuilder& b,
    const ::xla::xtile::DotOperands& dot_operands,
    const TritonPrecisionSpec& precision_spec) {
  constexpr int kNumParts = 2;
  constexpr int kHigh = 0;
  constexpr int kLow = 1;

  Type f32 = b.getF32Type();
  ABSL_RETURN_IF_ERROR(ExpectType(dot_operands.lhs, f32));
  ABSL_RETURN_IF_ERROR(ExpectType(dot_operands.rhs, f32));
  ABSL_RETURN_IF_ERROR(ExpectType(dot_operands.accumulator, f32));

  std::vector<Value> lhs_bf16 = SplitF32(b, dot_operands.lhs, kNumParts);
  std::vector<Value> rhs_bf16 = SplitF32(b, dot_operands.rhs, kNumParts);

  Value result = ::xla::xtile::ZerosLike(b, dot_operands.accumulator);
  result = IEEEDot(b, lhs_bf16[kLow], rhs_bf16[kHigh], result);
  result = IEEEDot(b, lhs_bf16[kHigh], rhs_bf16[kLow], result);
  result = ZeroNaNs(b, result);
  result = IEEEDot(b, lhs_bf16[kHigh], rhs_bf16[kHigh], result);
  result = arith::AddFOp::create(b, dot_operands.accumulator, result);
  return result;
}

// Returns an emitter for the given dot algorithm. Raises an
// `UnimplementedError` if the algorithm is not supported.
absl::StatusOr<AlgorithmEmitter> GetAlgorithmEmitter(
    const ::xla::PrecisionConfig::Algorithm algorithm) {
  switch (algorithm) {
    case ::xla::PrecisionConfig::ALG_UNSET:
      return EmitDotAlgUnset;
    case ::xla::PrecisionConfig::ALG_DOT_F16_F16_F16:
    case ::xla::PrecisionConfig::ALG_DOT_F32_F32_F32:
    case ::xla::PrecisionConfig::ALG_DOT_F64_F64_F64:
    case ::xla::PrecisionConfig::ALG_DOT_F16_F16_F32:
    case ::xla::PrecisionConfig::ALG_DOT_BF16_BF16_BF16:
    case ::xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32:
      return EmitRegularDot;
    case ::xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3:
      return EmitBF16x3Matmul;
    case ::xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6:
      return EmitBF16x6Matmul;
    case ::xla::PrecisionConfig::ALG_DOT_TF32_TF32_F32:
      // TODO(bchetioui): this should be factored out of EmitRegularDot.
      return EmitRegularDot;
    case ::xla::PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3:
      // TODO(bchetioui): this should be factored out of EmitRegularDot.
      return EmitRegularDot;
    case ::xla::PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9:
      return EmitBF16x9Matmul;
    case ::xla::PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32:
    case ::xla::PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32_FAST_ACCUM:
    default:
      break;
  }

  // Couldn't find an algorithm emitter for this algorithm. Raise an error.
  return absl::UnimplementedError(
      absl::StrCat("This algorithm is not supported yet: ",
                   ::xla::PrecisionConfig::Algorithm_Name(algorithm)));
}

bool IsTf32Allowed(const ::xla::xtile::PrecisionSpec& precision_spec) {
  if (precision_spec.algorithm == ::xla::PrecisionConfig::ALG_UNSET) {
    if (!tsl::tensor_float_32_execution_enabled()) {
      return false;
    }
    ::xla::PrecisionConfig::Precision lhs_precision =
        StableHloPrecisionToXlaPrecision(precision_spec.lhs_operand_precision);
    ::xla::PrecisionConfig::Precision rhs_precision =
        StableHloPrecisionToXlaPrecision(precision_spec.rhs_operand_precision);
    return lhs_precision <= ::xla::PrecisionConfig::HIGH &&
           rhs_precision <= ::xla::PrecisionConfig::HIGH;
  }
  return ::xla::algorithm_util::HasTf32InputType(precision_spec.algorithm);
}

ttir::InputPrecision InferFpDotPrecision(
    const ::xla::xtile::PrecisionSpec& precision_spec) {
  if (precision_spec.algorithm ==
      ::xla::PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3) {
    return ttir::InputPrecision::TF32x3;
  }

  return IsTf32Allowed(precision_spec) ? ttir::InputPrecision::TF32
                                       : ttir::InputPrecision::IEEE;
}

bool IsDotCanonical(stablehlo::DotGeneralOp op) {
  return IsDotDimensionNumbersCanonical(op.getDotDimensionNumbers()) &&
         mlir::cast<ShapedType>(op.getLhs().getType()).getRank() == 2 &&
         mlir::cast<ShapedType>(op.getRhs().getType()).getRank() == 2;
}

LogicalResult CanonicalDotGeneral(stablehlo::DotGeneralOp op,
                                  mlir::PatternRewriter& rewriter,
                                  stablehlo::DotGeneralOp& canonical_dot) {
  const Location op_loc = op->getLoc();
  if (IsDotCanonical(op)) {
    return rewriter.notifyMatchFailure(op_loc,
                                       "Dot op is already canonicalized.");
  }

  if (!IsDotHasOneContractingDimension(op.getDotDimensionNumbers())) {
    return rewriter.notifyMatchFailure(
        op_loc, "Dot op must have exactly one contracting dimension.");
  }

  mlir::ImplicitLocOpBuilder builder(op_loc, rewriter);
  const stablehlo::DotDimensionNumbersAttr& dims = op.getDotDimensionNumbers();

  Value lhs = op.getLhs();
  if (mlir::failed(CanonicalizeOperand(builder, lhs,
                                       dims.getLhsContractingDimensions()[0],
                                       DotOperandSide::kLhs))) {
    return rewriter.notifyMatchFailure(op_loc, "Failed to canonicalize LHS.");
  }

  Value rhs = op.getRhs();
  if (mlir::failed(CanonicalizeOperand(builder, rhs,
                                       dims.getRhsContractingDimensions()[0],
                                       DotOperandSide::kRhs))) {
    return rewriter.notifyMatchFailure(op_loc, "Failed to canonicalize RHS.");
  }

  RankedTensorType result_type = mlir::cast<RankedTensorType>(op.getType());
  RankedTensorType new_result_type = RankedTensorType::get(
      {mlir::cast<ShapedType>(lhs.getType()).getShape()[0],
       mlir::cast<ShapedType>(rhs.getType()).getShape()[1]},
      result_type.getElementType());

  stablehlo::DotDimensionNumbersAttr new_dims =
      stablehlo::DotDimensionNumbersAttr::get(rewriter.getContext(), {}, {},
                                              {1}, {0});

  canonical_dot = stablehlo::DotGeneralOp::create(
      builder, new_result_type, lhs, rhs, new_dims, op.getPrecisionConfigAttr(),
      op.getAlgorithmAttr());
  return mlir::success();
}

LogicalResult RewriteDotGeneralToTritonDot(mlir::PatternRewriter& rewriter,
                                           stablehlo::DotGeneralOp op,
                                           mlir::Operation* add_op,
                                           Value accumulator,
                                           bool warp_specialization_allowed) {
  const Location op_loc = op->getLoc();
  if (!IsDotCanonical(op)) {
    return rewriter.notifyMatchFailure(op_loc, "Dot must be canonicalized.");
  }

  std::optional<stablehlo::DotAlgorithmAttr> dot_algorithm = op.getAlgorithm();
  absl::StatusOr<::xla::PrecisionConfig::Algorithm> hlo_algorithm =
      dot_algorithm.has_value()
          ? ::xla::ConvertDotAlgorithm(dot_algorithm.value())
          : ::xla::PrecisionConfig::ALG_UNSET;
  if (!hlo_algorithm.ok()) {
    return rewriter.notifyMatchFailure(
        op_loc,
        "Dot op must have algorithm set to be converted to triton dot.");
  }

  absl::StatusOr<AlgorithmEmitter> algorithm_emitter =
      GetAlgorithmEmitter(*hlo_algorithm);
  if (!algorithm_emitter.ok()) {
    return rewriter.notifyMatchFailure(
        op_loc, absl::StrCat("Algorithm emitter not found with error: ",
                             algorithm_emitter.status().message()));
  }

  mlir::ImplicitLocOpBuilder builder(op_loc, rewriter);
  // Set the insertion point to the AddOp to ensure that all operands dominate
  // the new hardware instruction.
  builder.setInsertionPoint(add_op);

  ::xla::xtile::DotOperands dot_operands{op.getLhs(), op.getRhs(), accumulator};

  stablehlo::Precision lhs_precision;
  stablehlo::Precision rhs_precision;

  if (mlir::failed(PopulateOperandPrecision(rewriter, op, lhs_precision,
                                            rhs_precision))) {
    return mlir::failure();
  }

  ::xla::xtile::PrecisionSpec precision_spec{*hlo_algorithm, lhs_precision,
                                             rhs_precision};

  ttir::InputPrecision ttir_input_precision = ttir::InputPrecision::IEEE;
  if (mlir::isa<mlir::FloatType>(ElementType(op.getLhs())) &&
      mlir::isa<mlir::FloatType>(ElementType(op.getRhs())) &&
      mlir::isa<mlir::FloatType>(mlir::getElementTypeOrSelf(op.getType()))) {
    ttir_input_precision = InferFpDotPrecision(precision_spec);
  }

  TritonPrecisionSpec triton_precision_spec{
      *hlo_algorithm, ttir_input_precision, lhs_precision, rhs_precision};
  absl::StatusOr<Value> triton_dot_op =
      (*algorithm_emitter)(builder, dot_operands, triton_precision_spec);
  if (!triton_dot_op.ok()) {
    return rewriter.notifyMatchFailure(
        op_loc, absl::StrCat("Algorithm emitter failed with error: ",
                             triton_dot_op.status().message()));
  }

  if (warp_specialization_allowed) {
    if (auto for_op = op->getParentOfType<scf::ForOp>()) {
      for_op->setAttr("tt.warp_specialize", builder.getBoolAttr(true));
    }
  }

  rewriter.replaceOp(add_op, *triton_dot_op);

  return mlir::success();
}

}  // namespace

class CanonicalizeDotGeneral
    : public mlir::OpRewritePattern<stablehlo::DotGeneralOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(
      stablehlo::DotGeneralOp op,
      mlir::PatternRewriter& rewriter) const override {
    stablehlo::DotGeneralOp new_dot;
    if (mlir::failed(CanonicalDotGeneral(op, rewriter, new_dot))) {
      return mlir::failure();
    }

    mlir::Operation* add_op;
    Value acc;
    if (mlir::failed(GetFusedAddUnit(op, rewriter, add_op, acc))) {
      return mlir::failure();
    }

    return CanonicalizeFusedAddUnit(add_op, new_dot, acc, rewriter);
  }
};

class LowerDotGeneral : public mlir::OpRewritePattern<stablehlo::DotGeneralOp> {
 public:
  LowerDotGeneral(mlir::MLIRContext* context, bool warp_specialization_allowed)
      : OpRewritePattern(context),
        warp_specialization_allowed_(warp_specialization_allowed) {}

 private:
  mlir::LogicalResult matchAndRewrite(
      stablehlo::DotGeneralOp op,
      mlir::PatternRewriter& rewriter) const override {
    mlir::Operation* add_op;
    Value accumulator;
    if (mlir::failed(GetFusedAddUnit(op, rewriter, add_op, accumulator))) {
      return mlir::failure();
    }

    if (mlir::failed(RewriteDotGeneralToTritonDot(
            rewriter, op, add_op, accumulator, warp_specialization_allowed_))) {
      return mlir::failure();
    }
    return mlir::success();
  }

  bool warp_specialization_allowed_;
};

// Reverses `value` along dimension `dim` using a butterfly network
// (https://en.wikipedia.org/wiki/Butterfly_network) of XOR-reductions, similar
// to `tl.flip` in Triton's `triton/language/standard.py`.
//
// `value` must have a RankedTensorType with a signless integer element type and
// a power-of-2 dimension size >= 2 along `dim` (with 0 <= dim < rank). The
// returned value has the same type as `value`.
Value EmitReverseAlongDim(mlir::ImplicitLocOpBuilder& builder, Value value,
                          int64_t dim) {
  auto tensor_type = mlir::cast<RankedTensorType>(value.getType());
  Type int_type = tensor_type.getElementType();
  ArrayRef<int64_t> shape = tensor_type.getShape();
  unsigned steps = llvm::Log2_64(shape[dim]);

  // Split dimension `dim` of size 2^steps into `steps` dimensions of size 2.
  SmallVector<int64_t> expanded_shape;
  expanded_shape.reserve(shape.size() - 1 + steps);
  expanded_shape.append(shape.begin(), shape.begin() + dim);
  expanded_shape.append(steps, 2);
  expanded_shape.append(shape.begin() + dim + 1, shape.end());

  RankedTensorType expanded_type =
      RankedTensorType::get(expanded_shape, int_type);
  if (expanded_type != tensor_type) {
    value = ttir::ReshapeOp::create(builder, expanded_type, value);
  }

  // Swap [a, b] -> [b, a] along each binary axis via y = y ^ xor_reduce(y).
  Location loc = builder.getLoc();
  for (unsigned i = 0; i < steps; ++i) {
    int32_t axis = static_cast<int32_t>(dim + i);
    auto reduce_op = ttir::ReduceOp::create(builder, ValueRange{value}, axis);
    {
      mlir::OpBuilder::InsertionGuard guard(builder);
      mlir::Block* block = builder.createBlock(
          &reduce_op.getCombineOp(), reduce_op.getCombineOp().begin(),
          {int_type, int_type}, {loc, loc});
      Value combined = arith::XOrIOp::create(builder, block->getArgument(0),
                                             block->getArgument(1));
      ttir::ReduceReturnOp::create(builder, combined);
    }
    Value reduced = reduce_op.getResult().front();
    Value broadcasted;
    if (expanded_shape.size() == 1) {
      broadcasted = ttir::SplatOp::create(builder, expanded_type, reduced);
    } else {
      Value expanded = ttir::ExpandDimsOp::create(builder, reduced, axis);
      broadcasted = ttir::BroadcastOp::create(builder, expanded_type, expanded);
    }
    value = arith::XOrIOp::create(builder, value, broadcasted);
  }

  if (expanded_type != tensor_type) {
    value = ttir::ReshapeOp::create(builder, tensor_type, value);
  }
  return value;
}

class LowerReverse : public mlir::OpRewritePattern<stablehlo::ReverseOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

 private:
  mlir::LogicalResult matchAndRewrite(
      stablehlo::ReverseOp op, mlir::PatternRewriter& rewriter) const override {
    mlir::ImplicitLocOpBuilder builder(op.getLoc(), rewriter);
    Value operand = op.getOperand();
    RankedTensorType tensor_type = op.getType();

    Type elem_type = tensor_type.getElementType();
    if (elem_type.isUnsignedInteger()) {
      return rewriter.notifyMatchFailure(
          op, "unsigned integer types are not supported");
    }
    ArrayRef<int64_t> shape = tensor_type.getShape();
    SmallVector<int64_t> dims_to_flip;
    for (int64_t dim : op.getDimensions()) {
      if (shape[dim] == 1) {
        continue;
      }
      if (shape[dim] < 2 || !llvm::isPowerOf2_64(shape[dim])) {
        return rewriter.notifyMatchFailure(
            op, "reverse dimension size must be a power of 2");
      }
      dims_to_flip.push_back(dim);
    }
    if (dims_to_flip.empty()) {
      rewriter.replaceOp(op, operand);
      return mlir::success();
    }

    unsigned bitwidth = elem_type.getIntOrFloatBitWidth();
    if (bitwidth != 1 && bitwidth != 8 && bitwidth != 16 && bitwidth != 32 &&
        bitwidth != 64) {
      return rewriter.notifyMatchFailure(
          op, "unsupported element bitwidth for reverse");
    }

    // Use a signless integer type of width >= 8 so XOR-reductions are bit-exact
    // (preserving NaNs, -0.0, infinities) and avoid i1 shuffle issues.
    Type int_type = rewriter.getIntegerType(bitwidth == 1 ? 8 : bitwidth);
    RankedTensorType int_tensor_type = tensor_type.clone(int_type);
    Value value = operand;
    if (bitwidth == 1) {
      value = arith::ExtUIOp::create(builder, int_tensor_type, value);
    } else if (elem_type != int_type) {
      value = ttir::BitcastOp::create(builder, int_tensor_type, value);
    }

    for (int64_t dim : dims_to_flip) {
      value = EmitReverseAlongDim(builder, value, dim);
    }
    if (bitwidth == 1) {
      value = arith::TruncIOp::create(builder, tensor_type, value);
    } else if (elem_type != int_type) {
      value = ttir::BitcastOp::create(builder, tensor_type, value);
    }
    rewriter.replaceOp(op, value);
    return mlir::success();
  }
};

// Slices `value` along `dim` to `[start, start + slice_len)` with stride 1
// using repeated `tt.split` along the last dimension. Requires `shape[dim]` and
// `slice_len` to be powers of 2 with `1 <= slice_len < shape[dim]` and
// `start % slice_len == 0`.
Value EmitSliceAlongDim(mlir::ImplicitLocOpBuilder& builder, Value value,
                        int64_t dim, int64_t start, int64_t slice_len) {
  auto tensor_type = mlir::cast<RankedTensorType>(value.getType());
  Type elem_type = tensor_type.getElementType();
  ArrayRef<int64_t> orig_shape = tensor_type.getShape();
  const int64_t rank = orig_shape.size();

  SmallVector<int32_t> to_last;
  SmallVector<int32_t> from_last;
  if (dim != rank - 1) {
    to_last.reserve(rank);
    from_last.resize(rank);
    for (int64_t i = 0; i < rank; ++i) {
      if (i != dim) {
        to_last.push_back(static_cast<int32_t>(i));
      }
    }
    to_last.push_back(static_cast<int32_t>(dim));
    for (int64_t i = 0; i < rank; ++i) {
      from_last[to_last[i]] = static_cast<int32_t>(i);
    }
    value = ttir::TransOp::create(builder, value, to_last);
  }

  // `tt.split` produces ranked tensors with rank >= 1, so prepend a unit dim
  // when slicing a 1D tensor.
  if (rank == 1) {
    value = ttir::ExpandDimsOp::create(builder, value, /*axis=*/0);
  }

  auto cur_type = mlir::cast<RankedTensorType>(value.getType());
  SmallVector<int64_t> prefix(cur_type.getShape().drop_back(1));
  int64_t cur_size = cur_type.getShape().back();
  int64_t cur_start = start;

  while (cur_size > slice_len) {
    const int64_t half = cur_size / 2;
    if (half == 1) {
      auto split = ttir::SplitOp::create(builder, value);
      value = cur_start == 0 ? split.getOutLHS() : split.getOutRHS();
      cur_start = 0;
    } else if (slice_len == 1) {
      // Split into even/odd indices without transposing; select by lowest bit.
      SmallVector<int64_t> reshape_shape(prefix);
      reshape_shape.push_back(half);
      reshape_shape.push_back(2);
      value = ttir::ReshapeOp::create(
          builder, RankedTensorType::get(reshape_shape, elem_type), value);
      auto split = ttir::SplitOp::create(builder, value);
      value = (cur_start & 1) ? split.getOutRHS() : split.getOutLHS();
      cur_start >>= 1;
    } else {
      // Split into contiguous `[0, half)` and `[half, cur_size)` halves.
      SmallVector<int64_t> reshape_shape(prefix);
      reshape_shape.push_back(2);
      reshape_shape.push_back(half);
      value = ttir::ReshapeOp::create(
          builder, RankedTensorType::get(reshape_shape, elem_type), value);
      SmallVector<int32_t> swap_last;
      swap_last.reserve(reshape_shape.size());
      for (int32_t i = 0; i < static_cast<int32_t>(reshape_shape.size()); ++i) {
        swap_last.push_back(i);
      }
      std::swap(swap_last[reshape_shape.size() - 2],
                swap_last[reshape_shape.size() - 1]);
      value = ttir::TransOp::create(builder, value, swap_last);
      auto split = ttir::SplitOp::create(builder, value);
      if (cur_start >= half) {
        value = split.getOutRHS();
        cur_start -= half;
      } else {
        value = split.getOutLHS();
      }
    }
    cur_size = half;
  }

  if (slice_len == 1) {
    SmallVector<int64_t> out_shape(orig_shape.begin(), orig_shape.end());
    out_shape[dim] = 1;
    auto out_type = RankedTensorType::get(out_shape, elem_type);
    if (value.getType() != out_type) {
      value = ttir::ReshapeOp::create(builder, out_type, value);
    }
    return value;
  }

  SmallVector<int64_t> sliced_last_shape;
  sliced_last_shape.reserve(rank);
  for (int64_t i = 0; i < rank; ++i) {
    if (i != dim) {
      sliced_last_shape.push_back(orig_shape[i]);
    }
  }
  sliced_last_shape.push_back(slice_len);
  auto sliced_last_type = RankedTensorType::get(sliced_last_shape, elem_type);
  if (value.getType() != sliced_last_type) {
    value = ttir::ReshapeOp::create(builder, sliced_last_type, value);
  }

  if (!from_last.empty()) {
    value = ttir::TransOp::create(builder, value, from_last);
  }
  return value;
}

class LowerSlice : public mlir::OpRewritePattern<stablehlo::SliceOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

 private:
  mlir::LogicalResult matchAndRewrite(
      stablehlo::SliceOp op, mlir::PatternRewriter& rewriter) const override {
    Value value = op.getOperand();
    ArrayRef<int64_t> shape = op.getOperand().getType().getShape();
    ArrayRef<int64_t> starts = op.getStartIndices();
    ArrayRef<int64_t> limits = op.getLimitIndices();
    ArrayRef<int64_t> strides = op.getStrides();

    SmallVector<int64_t> dims_to_slice;
    for (int64_t d = 0; d < static_cast<int64_t>(shape.size()); ++d) {
      if (strides[d] != 1) {
        return rewriter.notifyMatchFailure(op,
                                           "strided slice is not supported");
      }
      int64_t len = limits[d] - starts[d];
      if (starts[d] == 0 && len == shape[d]) {
        continue;
      }
      if (!llvm::isPowerOf2_64(shape[d]) || !llvm::isPowerOf2_64(len) ||
          starts[d] % len != 0) {
        return rewriter.notifyMatchFailure(
            op,
            "slice requires power-of-2 dimension and aligned power-of-2 size");
      }
      dims_to_slice.push_back(d);
    }

    if (dims_to_slice.empty()) {
      rewriter.replaceOp(op, value);
      return mlir::success();
    }

    mlir::ImplicitLocOpBuilder builder(op.getLoc(), rewriter);
    for (int64_t d : dims_to_slice) {
      value = EmitSliceAlongDim(builder, value, d, starts[d],
                                limits[d] - starts[d]);
    }
    rewriter.replaceOp(op, value);
    return mlir::success();
  }
};

class LowerAllGather : public mlir::OpRewritePattern<stablehlo::AllGatherOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

 private:
  mlir::LogicalResult matchAndRewrite(
      stablehlo::AllGatherOp op,
      mlir::PatternRewriter& rewriter) const override {
    return ::xla::gpu::RewriteAllGather(op, rewriter);
  }
};

class LowerAllToAll : public mlir::OpRewritePattern<stablehlo::AllToAllOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

 private:
  mlir::LogicalResult matchAndRewrite(
      stablehlo::AllToAllOp op,
      mlir::PatternRewriter& rewriter) const override {
    return ::xla::gpu::RewriteAllToAll(op, rewriter);
  }
};

class LowerAllReduce : public mlir::OpRewritePattern<stablehlo::AllReduceOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

 private:
  mlir::LogicalResult matchAndRewrite(
      stablehlo::AllReduceOp op,
      mlir::PatternRewriter& rewriter) const override {
    return ::xla::gpu::RewriteAllReduce(op, rewriter);
  }
};

class LowerReduceScatter
    : public mlir::OpRewritePattern<::xla::xtile::ReduceScatterOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

 private:
  mlir::LogicalResult matchAndRewrite(
      ::xla::xtile::ReduceScatterOp op,
      mlir::PatternRewriter& rewriter) const override {
    return ::xla::gpu::RewriteReduceScatter(op, rewriter);
  }
};

class StableHLOLowerToTritonPass
    : public impl::StableHLOLowerToTritonPassBase<StableHLOLowerToTritonPass> {
 public:
  using StableHLOLowerToTritonPassBase::StableHLOLowerToTritonPassBase;

  void runOnOperation() override {
    mlir::MLIRContext* mlir_context = &getContext();

    // Stage 1: Lowering and Canonicalization.
    {
      mlir::RewritePatternSet patterns(mlir_context);
      patterns.add<LowerTranspose, LowerIotaToMakeRange, LowerBroadcastInDim,
                   LowerReduce, LowerReshape, LowerReverse, LowerSlice,
                   LowerAllGather, LowerAllToAll, LowerAllReduce,
                   LowerReduceScatter>(mlir_context);
      patterns.add<CanonicalizeDotGeneral>(mlir_context);
      patterns.add<LowerDotGeneral>(mlir_context, warp_specialization_allowed_);
      if (mlir::failed(mlir::applyPatternsGreedily(getOperation(),
                                                   std::move(patterns)))) {
        return signalPassFailure();
      }
    }
  }
};

}  // namespace

}  // namespace mlir::triton::xla
