/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

// This file implements logic for lowering TensorFlow dialect to XLA dialect.
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/Dialect/Shape/IR/Shape.h"  // from @llvm-project
#include "mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/IR/Attributes.h"  // from @llvm-project
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/IR/Location.h"  // from @llvm-project
#include "mlir/IR/MLIRContext.h"  // from @llvm-project
#include "mlir/IR/Matchers.h"  // from @llvm-project
#include "mlir/IR/Operation.h"  // from @llvm-project
#include "mlir/IR/PatternMatch.h"  // from @llvm-project
#include "mlir/IR/SymbolTable.h"  // from @llvm-project
#include "mlir/IR/TypeRange.h"  // from @llvm-project
#include "mlir/IR/TypeUtilities.h"  // from @llvm-project
#include "mlir/IR/Types.h"  // from @llvm-project
#include "mlir/IR/Value.h"  // from @llvm-project
#include "mlir/IR/ValueRange.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "mlir/Support/LogicalResult.h"  // from @llvm-project
#include "mlir/Transforms/DialectConversion.h"  // from @llvm-project
#include "stablehlo/dialect/ChloOps.h"  // from @stablehlo
#include "stablehlo/dialect/StablehloOps.h"  // from @stablehlo
#include "stablehlo/transforms/PassUtils.h"  // from @stablehlo  // IWYU pragma: keep, legalize_tf_patterns.td
#include "tensorflow/compiler/mlir/tensorflow/ir/tf_ops.h"
#include "tensorflow/compiler/mlir/tensorflow/utils/dynamic_shape_utils.h"
#include "tensorflow/compiler/mlir/tensorflow/utils/xla_sharding_util.h"
#include "tensorflow/compiler/mlir/tf2xla/transforms/passes.h"
#include "tensorflow/compiler/mlir/tf2xla/transforms/utils.h"
#include "xla/hlo/builder/sharding_builder.h"
#include "xla/mlir_hlo/utils/convert_op_folder.h"
#include "xla/mlir_hlo/utils/hlo_utils.h"  // IWYU pragma: keep, legalize_tf_patterns.td
#include "xla/xla_data.pb.h"
#include "tensorflow/core/util/tensor_format.h"

namespace mlir {
namespace hlo {

// Methods from utils.h
using mhlo::BuildReduceBody;
using mhlo::GetI64ElementsAttr;
using mhlo::GetScalarConstOfType;
using mhlo::GetScalarNegZeroOfType;

namespace {

constexpr char kShardingAttr[] = "mhlo.sharding";

/// Returns the feature dimension for the given format and input type.
static size_t GetFeatureDimension(tensorflow::TensorFormat format,
                                  RankedTensorType input_ty) {
  return GetTensorFeatureDimIndex(input_ty.getRank(), format);
}

DenseI64ArrayAttr GetI64ArrayAttr(ArrayRef<int64_t> values, Builder *builder) {
  return builder->getDenseI64ArrayAttr(values);
}

static DenseI64ArrayAttr ToDenseI64ArrayAttr(DenseIntElementsAttr attr,
                                             Builder *builder) {
  if (!attr) return {};
  if (attr.getElementType().isInteger(64)) {
    return GetI64ArrayAttr(llvm::to_vector(attr.getValues<int64_t>()), builder);
  }

  // Requires conversion to i64 first.
  std::vector<int64_t> values;
  values.reserve(attr.getNumElements());
  for (auto value : attr.getValues<IntegerAttr>()) {
    values.push_back(value.getValue().getSExtValue());
  }
  return GetI64ArrayAttr(values, builder);
}

static DenseI64ArrayAttr ToDenseI64ArrayAttr(ElementsAttr attr,
                                             Builder *builder) {
  return ToDenseI64ArrayAttr(
      mlir::cast<DenseIntElementsAttr>(
          hlo::convertElementsAttr(attr, builder->getIntegerType(64))),
      builder);
}

// Returns size of dimension at the specified index, if ranked tensor.
// Otherwise, returns -1.
//
// Aborts if the type is ranked but doesn't have the dimension.
int64_t GetDimSize(Type ty, int64_t index) {
  RankedTensorType ranked_ty = mlir::dyn_cast<RankedTensorType>(ty);
  if (!ranked_ty) return -1;

  return ranked_ty.getDimSize(index);
}

// Gets a 1D tensor type suitable for expressing extents of the given tensor
// value type. If the value type is ranked, the result will be statically
// shaped. Otherwise, it will have a dynamic dimension.
static RankedTensorType GetExtentsTensorTypeFor(TensorType value_type) {
  Builder b(value_type.getContext());
  int64_t dim = value_type.hasRank() ? value_type.getRank() : -1;
  return tensorflow::GetTypeFromTFTensorShape({dim}, b.getIndexType());
}

// Given a value (broadcast_to) and a feature dimension, broadcasts a 1D
// value (broadcast_from) along that feature dimension. This is a shortcut
// for the cases where a 1D tensor must be broadcast along a specific feature
// dimension, which can vary based on data layout, etc.
//
// The extent of `broadcast_from` dim0 must be equal to the extent of the
// feature_dim of `broadcast_to`.
//
// Example:
//   [1x2x3x4], [2], 1 -> [1x2x3x4]
static Value Broadcast1DToFeatureDim(Location loc, Value broadcast_to,
                                     Value broadcast_from, int64_t feature_dim,
                                     OpBuilder &builder) {
  auto broadcast_dims = GetI64ArrayAttr({feature_dim}, &builder);
  auto to_type = mlir::cast<RankedTensorType>(broadcast_to.getType());
  auto result_shape = shape::ShapeOfOp::create(builder, loc, broadcast_to);
  auto result_extents_type = GetExtentsTensorTypeFor(to_type);
  auto result_extents = shape::ToExtentTensorOp::create(
      builder, loc, result_extents_type, result_shape);
  return stablehlo::DynamicBroadcastInDimOp::create(
      builder, loc, to_type, broadcast_from, result_extents, broadcast_dims);
}

// Populates `body` with an elementwise StableHLO addition reduction block.
static void BuildStablehloAddReduceBody(Type element_type, Region* body,
                                        OpBuilder* builder) {
  OpBuilder::InsertionGuard guard(*builder);
  Block* block = builder->createBlock(body);
  Type type = RankedTensorType::get(/*shape=*/{}, element_type);
  Location loc = body->getLoc();
  block->addArguments({type, type}, SmallVector<Location, 2>(2, loc));
  Value sum = stablehlo::AddOp::create(*builder, loc, block->getArgument(0),
                                       block->getArgument(1));
  stablehlo::ReturnOp::create(*builder, loc, sum);
}

// Applies a sum reduction across `reduce_dims` using StableHLO ops.
static Value ApplyReduction(Location loc, Value input,
                            ArrayRef<int64_t> reduce_dims, OpBuilder* builder) {
  auto input_ty = mlir::cast<RankedTensorType>(input.getType());
  Type element_type = input_ty.getElementType();
  Type acc_type = (element_type.isBF16() || element_type.isF16())
                      ? Float32Type::get(builder->getContext())
                      : element_type;
  Value casted_input =
      stablehlo::ConvertOp::create(*builder, loc, input, acc_type);
  Value init = GetScalarNegZeroOfType(acc_type, loc, builder);
  auto reduce_op = stablehlo::ReduceOp::create(
      *builder, loc, ValueRange{casted_input}, ValueRange{init},
      GetI64ArrayAttr(reduce_dims, builder), SmallVector<Type>{acc_type});
  BuildStablehloAddReduceBody(acc_type, &reduce_op.getBody(), builder);
  return stablehlo::ConvertOp::create(*builder, loc, reduce_op.getResult(0),
                                      element_type);
}

//===----------------------------------------------------------------------===//
// BatchNorm op utilities.
//===----------------------------------------------------------------------===//

static IntegerAttr getFeatureDimensionAttr(Builder &b,
                                           tensorflow::TensorFormat format,
                                           Value input) {
  return b.getI64IntegerAttr(GetFeatureDimension(
      format, mlir::cast<RankedTensorType>(input.getType())));
}

//===----------------------------------------------------------------------===//
// RiscDot op utilities.
//===----------------------------------------------------------------------===//

// If the 'transpose' attribute is true returns ElementsAttr to transpose 2D
// matrix. Otherwise, returns ElementsAttr for identity transpose.
static DenseIntElementsAttr Get2DTransposePerm(BoolAttr transpose, Builder *b) {
  if (transpose.getValue()) return GetI64ElementsAttr({1, 0}, b);
  return GetI64ElementsAttr({0, 1}, b);
}

//===----------------------------------------------------------------------===//
// PartitionedCall op utilities.
//===----------------------------------------------------------------------===//

// Verify that the arguments to be passed into the function are the same types
// as the function parameter types.
static bool ArgTypesMatchCallee(mlir::Operation *op, OperandRange args,
                                SymbolRefAttr func) {
  auto module = op->getParentOfType<ModuleOp>();
  auto function =
      dyn_cast_or_null<func::FuncOp>(SymbolTable::lookupSymbolIn(module, func));
  FunctionType function_ty = function.getFunctionType();

  for (auto arg_in : llvm::zip(args, function_ty.getInputs())) {
    if (std::get<0>(arg_in).getType() != std::get<1>(arg_in)) {
      // Argument type and input type mismatch.
      return false;
    }
  }
  return true;
}

//===----------------------------------------------------------------------===//
// XlaVariadicReduceV2 op utilities.
//===----------------------------------------------------------------------===//

static void BuildBodyWithCall(PatternRewriter &rewriter, const Location &loc,
                              mlir::SymbolRefAttr func,
                              mlir::FunctionType func_ty, Region *body) {
  OpBuilder::InsertionGuard guard(rewriter);

  Block *block = rewriter.createBlock(body);
  auto inputs = func_ty.getInputs();
  block->addArguments(inputs, SmallVector<Location>(inputs.size(), loc));
  mlir::func::CallOp call_op = mlir::func::CallOp::create(
      rewriter, loc, func, func_ty.getResults(), block->getArguments());
  stablehlo::ReturnOp::create(rewriter, loc, call_op.getResults());
}

//===----------------------------------------------------------------------===//
// Op converters.
//===----------------------------------------------------------------------===//

// Converts TensorFlow MatrixDiagPartV3Op to HLO ops.
class ConvertMatrixDiagPartV3Op
    : public OpRewritePattern<TF::MatrixDiagPartV3Op> {
  using Shape = llvm::SmallVector<int64_t, 4>;

  // Parse the "k" parameter. MatrixDiagPartV3 allows to specify the diagonal(s)
  // with k. This can be either a single value (for a single diagonal) or a
  // tuple of two values (starting and ending diagonal, for a band).
  LogicalResult ExtractK(TF::MatrixDiagPartV3Op op, int64_t (*k)[2]) const {
    DenseIntElementsAttr kattr;
    if (!matchPattern(op.getK(), m_Constant(&kattr))) {
      return failure();
    }
    DenseIntElementsAttr::iterator it = kattr.begin();
    (*k)[0] = (*it).getSExtValue();
    it++;
    if (it == kattr.end()) {
      // Handle input like e.g. "k = 5", in which case we extract a single
      // diagonal.
      (*k)[1] = (*k)[0];
    } else {
      // Handle input like e.g. "k = [-1, 1]", in which case we extract a
      // band (multiple diagonals).
      (*k)[1] = (*it).getSExtValue();
    }
    return success();
  }

  // Utility method for broadcasting integer constants to a given shape.
  stablehlo::BroadcastOp BroadcastConstant(Location loc, Shape shape,
                                           int32_t constant, int int_size,
                                           PatternRewriter &rewriter) const {
    return stablehlo::BroadcastOp::create(
        rewriter, loc,
        tensorflow::GetTypeFromTFTensorShape(shape,
                                             rewriter.getIntegerType(int_size)),
        GetScalarConstOfType(rewriter.getIntegerType(int_size), loc, constant,
                             &rewriter),
        GetI64ArrayAttr(shape, &rewriter));
  }

 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::MatrixDiagPartV3Op op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ShapedType input_type = mlir::dyn_cast<ShapedType>(op.getInput().getType());

    // Align is a string specifying how superdiagonals and subdiagonals should
    // be aligned/padded for diagonals that are shorter than max_diag_len. The
    // format is "{super}_{sub}", with {super} the superdiagonal alignment and
    // {sub} the subdiagonal alignment. "LEFT" means rows will be padded to the
    // left, "RIGHT" means rows will be padded ot the right.  The default is
    // "RIGHT_LEFT".
    StringRef align = op->getAttrOfType<StringAttr>("align").getValue();
    enum Alignment { kLeft, kRight };

    // default is RIGHT_LEFT
    Alignment superdiagonal_align = kRight;
    Alignment subdiagonal_align = kLeft;

    if (align == "RIGHT_LEFT") {
      superdiagonal_align = kRight;
      subdiagonal_align = kLeft;
    } else if (align == "RIGHT_RIGHT") {
      superdiagonal_align = kRight;
      subdiagonal_align = kRight;
    } else if (align == "LEFT_RIGHT") {
      superdiagonal_align = kLeft;
      subdiagonal_align = kRight;
    } else if (align == "LEFT_LEFT") {
      superdiagonal_align = kLeft;
      subdiagonal_align = kLeft;
    } else {
      return failure();  // unsupported alignment
    }

    // MatrixDiagPart operates on a matrix of shape [I, J, ..., L, M, N], and
    // will extract the diagonal(s) out of [M, N], for all [I, J, ..., L].
    if (!input_type || !input_type.hasStaticShape()) return failure();
    int64_t num_dims = input_type.getRank();
    if (num_dims < 2) return failure();
    int64_t rows = input_type.getDimSize(num_dims - 2);  // rows
    int64_t cols = input_type.getDimSize(num_dims - 1);  // cols

    // We extract the diagonals from k[0] up to and including k[1].
    // Addressing is 0 for the main diagonal. (So k = [0, 0] would just extract
    // the main diagonal). It's negative for subdiagonals (under and to the left
    // of the main diagonal) and positive for superdiagonals (above and to the
    // right of the main diagonal).
    int64_t k[2];
    if (failed(ExtractK(op, &k))) return failure();
    int num_diags = k[1] - k[0] + 1;

    // Shifting diagonals away from the main diagonal might shorten them. This
    // is the longest diagonal we will see. We make this the last dimension of
    // the output shape.
    int64_t max_diag_len =
        std::min(rows + std::min(k[1], static_cast<int64_t>(0)),
                 cols + std::min(-k[0], static_cast<int64_t>(0)));

    // The first dimension is the index vector dimension we'll use for gather.
    // It's 1 here, but will be 2 once we glue x and y together.
    Shape indices_shape({1, num_diags, max_diag_len});

    RankedTensorType iota_type = tensorflow::GetTypeFromTFTensorShape(
        indices_shape, rewriter.getIntegerType(32));
    Value iotaM = stablehlo::IotaOp::create(rewriter, loc, iota_type,
                                            rewriter.getI64IntegerAttr(1));
    Value iotaN = stablehlo::IotaOp::create(rewriter, loc, iota_type,
                                            rewriter.getI64IntegerAttr(2));

    // Boradcasted constants, of the same shape as iotaM and iotaN.
    Value b_zero = BroadcastConstant(loc, indices_shape, 0, 32, rewriter);
    Value b_false = BroadcastConstant(loc, indices_shape, 0, 1, rewriter);
    Value b_true = BroadcastConstant(loc, indices_shape, -1, 1, rewriter);
    Value b_k1 = BroadcastConstant(loc, indices_shape, k[1], 32, rewriter);
    Value b_rows = BroadcastConstant(loc, indices_shape, rows, 32, rewriter);
    Value b_cols = BroadcastConstant(loc, indices_shape, cols, 32, rewriter);
    Value b_max_diag_len =
        BroadcastConstant(loc, indices_shape, max_diag_len, 32, rewriter);

    // d = k[1] - m
    // (A.k.a. the number of the diagonal, depending on m. Note that we
    //  subtract m here. This means we start with the superdiagonals and
    //  move downwards towards the subdiagonals. So the start indices will
    //  be decreasing.)
    Value d = stablehlo::SubtractOp::create(rewriter, loc, b_k1, iotaM);
    Value neg_d = stablehlo::NegOp::create(rewriter, loc, d);

    // diag_len_d = min(rows + min(d, 0), cols - max(d, 0))
    // (Length of a diagonal for a given d. Same as max_diag_len for m = 0.)
    Value diag_len_d = stablehlo::MinOp::create(
        rewriter, loc,
        stablehlo::AddOp::create(
            rewriter, loc, b_rows,
            stablehlo::MinOp::create(rewriter, loc, d, b_zero)),
        stablehlo::SubtractOp::create(
            rewriter, loc, b_cols,
            stablehlo::MaxOp::create(rewriter, loc, d, b_zero)));

    // offset is max_diag_len - diag_len_d if we're padding, 0 otherwise.
    Value cmp;
    if (subdiagonal_align == kRight && superdiagonal_align == kRight) {
      cmp = b_true;
    } else if (superdiagonal_align == kRight) {
      // offset = d>=0 ? max_diag_len - diag_len_d : 0
      cmp = chlo::BroadcastCompareOp::create(rewriter, loc, d, b_zero,
                                             DenseI64ArrayAttr(),
                                             chlo::ComparisonDirection::GE);
    } else if (subdiagonal_align == kRight) {
      // offset = d<=0 ? max_diag_len - diag_len_d : 0
      cmp = chlo::BroadcastCompareOp::create(rewriter, loc, d, b_zero,
                                             DenseI64ArrayAttr(),
                                             chlo::ComparisonDirection::LE);
    } else {
      // offset = 0
      cmp = b_false;
    }

    // This offset shifts the diagonals to the "left" or "right", depending
    // on alignment.
    Value offset = stablehlo::SelectOp::create(
        rewriter, loc, b_zero.getType(), cmp,
        stablehlo::SubtractOp::create(rewriter, loc, b_max_diag_len,
                                      diag_len_d),
        b_zero);

    // x = max(d, 0) - offset
    // y = max(-d, 0) - offset
    Value x = stablehlo::SubtractOp::create(
        rewriter, loc, stablehlo::MaxOp::create(rewriter, loc, d, b_zero),
        offset);
    Value y = stablehlo::SubtractOp::create(
        rewriter, loc, stablehlo::MaxOp::create(rewriter, loc, neg_d, b_zero),
        offset);

    Value n_plus_x = stablehlo::AddOp::create(rewriter, loc, iotaN, x);
    Value n_plus_y = stablehlo::AddOp::create(rewriter, loc, iotaN, y);

    // GatherOp is happy about letting us index out of bounds values, but those
    // values will be undefined. So we mask them later. Set up the boolean
    // expression that tells us which entries, in the output shape, are out of
    // bounds and thus become the padding_value.
    Value x_in_bounds = stablehlo::AndOp::create(
        rewriter, loc,
        chlo::BroadcastCompareOp::create(rewriter, loc, n_plus_x, b_zero,
                                         DenseI64ArrayAttr(),
                                         chlo::ComparisonDirection::GE),
        chlo::BroadcastCompareOp::create(rewriter, loc, n_plus_x, b_cols,
                                         DenseI64ArrayAttr(),
                                         chlo::ComparisonDirection::LT));
    Value y_in_bounds = stablehlo::AndOp::create(
        rewriter, loc,
        chlo::BroadcastCompareOp::create(rewriter, loc, n_plus_y, b_zero,
                                         DenseI64ArrayAttr(),
                                         chlo::ComparisonDirection::GE),
        chlo::BroadcastCompareOp::create(rewriter, loc, n_plus_y, b_rows,
                                         DenseI64ArrayAttr(),
                                         chlo::ComparisonDirection::LT));
    Value in_bounds = stablehlo::ReshapeOp::create(
        rewriter, loc,
        tensorflow::GetTypeFromTFTensorShape(Shape({num_diags, max_diag_len}),
                                             rewriter.getIntegerType(1)),
        stablehlo::AndOp::create(rewriter, loc, x_in_bounds, y_in_bounds));

    // Now combine x and y into the index data structure needed for gather.
    Shape concat_shape({2, num_diags, max_diag_len});
    Value start_indices = stablehlo::ConcatenateOp::create(
        rewriter, loc,
        tensorflow::GetTypeFromTFTensorShape(concat_shape,
                                             rewriter.getIntegerType(32)),
        mlir::ValueRange({n_plus_y, n_plus_x}),
        mlir::IntegerAttr::get(rewriter.getIntegerType(64), 0));

    // Shape of the final output. (Except for dimension folding in the
    // single diagonal case.)
    Shape output_shape;
    for (int i = 0; i < num_dims - 2; i++) {
      output_shape.push_back(input_type.getDimSize(i));
    }
    output_shape.push_back(num_diags);
    output_shape.push_back(max_diag_len);

    // A slice is the shape of what GatherOp copies per lookup. So the last
    // two dimensions (M, N in the matrix-diag-part docs) are where we go
    // through entry by entry.
    ArrayRef<int64_t> input_shape = input_type.getShape();
    int input_shape_size = input_shape.size();
    Shape slice_sizes(input_shape.begin(), input_shape.end());
    int slice_dimensions = slice_sizes.size();
    slice_sizes[slice_dimensions - 2] =
        std::min((int64_t)1, input_shape[input_shape_size - 2]);
    slice_sizes[slice_dimensions - 1] =
        std::min((int64_t)1, input_shape[input_shape_size - 1]);

    // Dimensions of the input we won't see in the output (M and N).
    SmallVector<int64_t, 2> collapsed_dims(
        {slice_dimensions - 2, slice_dimensions - 1});

    // Which dimensions (in the input) the two offset "columns" map to.
    SmallVector<int64_t, 2> start_index_map({num_dims - 2, num_dims - 1});

    // Gather the diagonal entries.
    auto dims_attr = stablehlo::GatherDimensionNumbersAttr::get(
        rewriter.getContext(),
        /*offsetDims=*/llvm::to_vector<4>(llvm::seq<int64_t>(0, num_dims - 2)),
        /*collapsedSliceDims=*/collapsed_dims,
        /*operandBatchingDims=*/{},
        /*startIndicesBatchingDims=*/{}, start_index_map,
        /*indexVectorDim=*/0);
    Value gather = stablehlo::GatherOp::create(
        rewriter, loc, op.getInput(), start_indices, dims_attr,
        GetI64ArrayAttr(slice_sizes, &rewriter));

    // We now need to broadcast the "in_bounds" boolean expression, as well as
    // the padding value, to do the final select.
    Shape broadcast_bounds;
    for (int i = 0; i < output_shape.size() - 2; i++) {
      broadcast_bounds.push_back(output_shape[i]);
    }
    Value b_in_bounds = stablehlo::BroadcastOp::create(
        rewriter, loc,
        tensorflow::GetTypeFromTFTensorShape(output_shape,
                                             rewriter.getIntegerType(1)),
        in_bounds, GetI64ArrayAttr(broadcast_bounds, &rewriter));
    Value b_padding = stablehlo::BroadcastOp::create(
        rewriter, loc, op.getPaddingValue(),
        GetI64ArrayAttr(output_shape, &rewriter));

    // Replace all out-of-bounds values in the result with padding_value.
    Value result = stablehlo::SelectOp::create(rewriter, loc, b_in_bounds,
                                               gather, b_padding);

    if (num_diags == 1) {
      // matrix_diag_part folds away the 1-sized band dimension if we only
      // extract a single diagonal.
      result =
          stablehlo::ReshapeOp::create(rewriter, loc, op.getType(), result);
    }

    rewriter.replaceOp(op, result);
    return success();
  }
};

// Converts TensorFlow FusedBatchNormGradV3Op to HLO BatchNormGradOp for
// training and a sequence of binary ops for inference.
class ConvertFusedBatchNormGradV3Op
    : public OpRewritePattern<TF::FusedBatchNormGradV3Op> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::FusedBatchNormGradV3Op op,
                                PatternRewriter& rewriter) const override {
    Location loc = op.getLoc();
    Value grad = op.getYBackprop();
    Value act = op.getX();
    Value scale = op.getScale();
    Value mean = op.getReserveSpace_1();
    Value var = op.getReserveSpace_2();

    // TODO(b/141785544): Update this to not require static shapes.
    // activation shape needs to be static to convert negative indices in
    // TensorFlow to absolute indices required by HLO.
    RankedTensorType act_type = mlir::dyn_cast<RankedTensorType>(act.getType());
    if (!act_type) return failure();
    Type act_ele_type = act_type.getElementType();
    // To support mixed precision, the statistics type, which maybe more
    // precise than the input types, are used for this op.
    Type kernel_type = mlir::cast<TensorType>(scale.getType()).getElementType();
    grad = stablehlo::ConvertOp::create(rewriter, loc, grad, kernel_type);
    act = stablehlo::ConvertOp::create(rewriter, loc, act, kernel_type);

    tensorflow::TensorFormat data_format;
    if (!FormatFromString(op.getDataFormat().str(), &data_format))
      return op.emitOpError("invalid data format");

    auto feature_dim_attr = getFeatureDimensionAttr(rewriter, data_format, act);
    auto feature_dim = feature_dim_attr.getValue().getSExtValue();

    // Gets the result values.
    Value x_backprop, scale_backprop, offset_backprop;
    if (op.getIsTraining()) {  // training
      // TODO(b/145536565): handle GPU logic separately.
      // Infers the output type with the converted `act`.
      Type feature_type = tensorflow::GetTypeFromTFTensorShape(
          {GetDimSize(act_type, feature_dim)}, kernel_type);

      SmallVector<Type, 3> operand_types = {act.getType(), feature_type,
                                            feature_type};
      auto training_op = stablehlo::BatchNormGradOp::create(
          rewriter, loc, operand_types, act, scale, mean, var, grad,
          op.getEpsilon(), feature_dim);

      x_backprop = training_op.getResult(0);
      scale_backprop = training_op.getResult(1);
      offset_backprop = training_op.getResult(2);
    } else {  // inference
      SmallVector<int64_t, 4> non_feature_dims;
      for (int64_t i = 0; i < act_type.getRank(); ++i) {
        if (i == feature_dim) continue;
        non_feature_dims.push_back(i);
      }
      auto scalar_broadcast_dims = rewriter.getDenseI64ArrayAttr({});

      // scratch1 = rsqrt(var + epsilon)
      RankedTensorType scalar_float =
          tensorflow::GetTypeFromTFTensorShape({}, kernel_type);
      auto epsilon = stablehlo::ConstantOp::create(
          rewriter, loc,
          DenseFPElementsAttr::get(scalar_float, {op.getEpsilon()}));
      auto add_op = chlo::BroadcastAddOp::create(
          rewriter, loc, var, epsilon.getResult(), scalar_broadcast_dims);

      Value scratch1 = stablehlo::RsqrtOp::create(rewriter, loc, add_op);

      // scratch2 = sum(y_backprop * (x - mean))
      auto sub_op = stablehlo::SubtractOp::create(
          rewriter, loc, act,
          Broadcast1DToFeatureDim(loc, act, mean, feature_dim, rewriter));
      auto weighted_grad =
          stablehlo::MulOp::create(rewriter, loc, grad, sub_op);
      Value scratch2 =
          ApplyReduction(loc, weighted_grad, non_feature_dims, &rewriter);

      // x_backprop = y_backprop * (scale * scratch1)
      auto scaled_grad =
          stablehlo::MulOp::create(rewriter, loc, op.getScale(), scratch1);
      x_backprop = stablehlo::MulOp::create(
          rewriter, loc, grad,
          Broadcast1DToFeatureDim(loc, act, scaled_grad, feature_dim,
                                  rewriter));

      // scale_backprop = scratch2 * scratch1
      scale_backprop =
          stablehlo::MulOp::create(rewriter, loc, scratch1, scratch2);

      // offset_backprop = sum(y_backprop)
      offset_backprop = ApplyReduction(loc, grad, non_feature_dims, &rewriter);
    }

    x_backprop =
        stablehlo::ConvertOp::create(rewriter, loc, x_backprop, act_ele_type);
    Value last_val[2];
    if (op.getResult(3).use_empty() && op.getResult(4).use_empty()) {
      // It doesn't matter what values we provide for the last 2 results.
      last_val[0] = last_val[1] = op.getX();
    } else {
      auto const_val = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(),
          DenseElementsAttr::get<float>(
              tensorflow::GetTypeFromTFTensorShape(
                  {0}, getElementTypeOrSelf(op.getResult(3))),
              0.0));
      auto maybe_cast = [&](Value val, Type t) -> Value {
        if (val.getType() == t) return val;
        return tensor::CastOp::create(rewriter, op.getLoc(), t, val);
      };
      last_val[0] = maybe_cast(const_val, op.getResult(3).getType());
      last_val[1] = maybe_cast(const_val, op.getResult(4).getType());
    }
    rewriter.replaceOp(
        op, {/*x_backprop=*/x_backprop,
             /*scale_backprop=*/scale_backprop,
             /*offset_backprop=*/offset_backprop, last_val[0], last_val[1]});
    return success();
  }
};

// Converts TensorFlow FusedBatchNormV3Op to either HLO BatchNormTrainingOp or
// HLO BatchNormInferenceOp, depending on the value of the 'is_training'
// parameter.
class ConvertFusedBatchNormV3Op
    : public OpRewritePattern<TF::FusedBatchNormV3Op> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::FusedBatchNormV3Op op,
                                PatternRewriter& rewriter) const override {
    tensorflow::TensorFormat data_format;
    if (!FormatFromString(op.getDataFormat().str(), &data_format))
      return op.emitOpError("invalid data format");

    auto feature_dim =
        getFeatureDimensionAttr(rewriter, data_format, op.getX());

    auto input_type_tensor = mlir::cast<TensorType>(op.getX().getType());
    auto input_element_type = input_type_tensor.getElementType();

    auto scale_type_tensor = mlir::cast<TensorType>(op.getScale().getType());
    auto scale_element_type = scale_type_tensor.getElementType();

    auto mean_type_tensor = mlir::cast<TensorType>(op.getMean().getType());
    auto mean_element_type = mean_type_tensor.getElementType();
    // In the training case, dimensions of input tensors must be static.
    if (op.getIsTraining() && (!input_type_tensor.hasStaticShape() ||
                               !scale_type_tensor.hasStaticShape() ||
                               !mean_type_tensor.hasStaticShape()))
      return failure();

    // TODO(b/69928690): Support mixed precision in the XLA batch
    // normalization operators. As a workaround, create a new x with the same
    // element type as scale (which may be more precise than the input type).
    Value bn_train_input = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), op.getX(), scale_element_type);
    TensorType bn_train_input_type_tensor =
        mlir::cast<TensorType>(bn_train_input.getType());

    if (op.getIsTraining()) {
      // Training case.
      auto operand_shape = bn_train_input_type_tensor.getShape();
      // The mean and variance are each 1 dimensional arrays the size of the
      // feature dimension, with the same element type as the operand (x).
      // This shape must be constructed manually because the mean and variance
      // inputs are empty in the training case.
      Type mean_var_type = tensorflow::GetTypeFromTFTensorShape(
          {operand_shape[feature_dim.getInt()]}, scale_element_type);
      // Op result type is a tuple of 3 values: output with same shape as input;
      // batch_mean, and batch_var.
      SmallVector<Type, 3> operand_types = {bn_train_input_type_tensor,
                                            mean_var_type, mean_var_type};
      auto bn_train_op = stablehlo::BatchNormTrainingOp::create(
          rewriter, op.getLoc(), operand_types, bn_train_input, op.getScale(),
          op.getOffset(), op.getEpsilon(), feature_dim.getInt());
      // HLO op outputs a tuple of tensors. Extract those results.
      Value y_out = bn_train_op.getResult(0);
      Value batch_mean = bn_train_op.getResult(1);
      Value reserve_space_1 = batch_mean;
      Value batch_variance = bn_train_op.getResult(2);

      // Apply Bessel's correction on the variance.
      int total_input_size = bn_train_input_type_tensor.getNumElements();
      int total_scale_size = scale_type_tensor.getNumElements();
      int sample_size =
          total_scale_size > 0 ? total_input_size / total_scale_size : 0;
      int sample_size_minus_one = std::max(1, sample_size - 1);
      double factor = static_cast<double>(sample_size) /
                      static_cast<double>(sample_size_minus_one);
      auto factor_const_op = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(),
          rewriter.getFloatAttr(scale_element_type, factor));

      Value corrected_variance = chlo::BroadcastMulOp::create(
          rewriter, op.getLoc(), batch_variance.getType(), batch_variance,
          factor_const_op, /*broadcast_dimensions=*/DenseI64ArrayAttr());

      // Convert back to input type to stay aligned with expected output type
      // for TF op.
      y_out = stablehlo::ConvertOp::create(rewriter, op.getLoc(), y_out,
                                           input_element_type);

      float exponential_avg_factor =
          op.getExponentialAvgFactor().convertToFloat();
      if (exponential_avg_factor != 1.0f) {
        auto alpha = stablehlo::ConstantOp::create(
            rewriter, op.getLoc(),
            rewriter.getFloatAttr(mean_element_type,
                                  1.0f - exponential_avg_factor));
        auto beta = stablehlo::ConstantOp::create(
            rewriter, op.getLoc(),
            rewriter.getFloatAttr(mean_element_type, exponential_avg_factor));

        // new_running_mean = alpha * old_mean + beta * batch_mean.
        auto alpha_mul_old_mean = chlo::BroadcastMulOp::create(
            rewriter, op.getLoc(), op.getMean().getType(), alpha, op.getMean(),
            /*broadcast_dimensions=*/DenseI64ArrayAttr());
        auto beta_mul_batch_mean = chlo::BroadcastMulOp::create(
            rewriter, op.getLoc(), batch_mean.getType(), beta, batch_mean,
            /*broadcast_dimensions=*/DenseI64ArrayAttr());
        batch_mean = chlo::BroadcastAddOp::create(
            rewriter, op.getLoc(), alpha_mul_old_mean, beta_mul_batch_mean,
            /*broadcast_dimensions=*/DenseI64ArrayAttr());

        // new_running_variance = alpha * old_variance + beta * batch_variance.
        auto alpha_mul_old_variance = chlo::BroadcastMulOp::create(
            rewriter, op.getLoc(), op.getVariance().getType(), alpha,
            op.getVariance(),
            /*broadcast_dimensions=*/DenseI64ArrayAttr());
        auto beta_mul_batch_variance = chlo::BroadcastMulOp::create(
            rewriter, op.getLoc(), corrected_variance.getType(), beta,
            corrected_variance,
            /*broadcast_dimensions=*/DenseI64ArrayAttr());
        corrected_variance = chlo::BroadcastAddOp::create(
            rewriter, op.getLoc(), alpha_mul_old_variance,
            beta_mul_batch_variance,
            /*broadcast_dimensions=*/DenseI64ArrayAttr());
      }

      // Create a constant tensor to forward to last reserve_space_3 output.
      auto reserve_space_3_type =
          mlir::cast<TensorType>(op.getResult(5).getType());
      int num_elements = reserve_space_3_type.hasStaticShape()
                             ? reserve_space_3_type.getNumElements()
                             : 0;
      auto const_attr_type = tensorflow::GetTypeFromTFTensorShape(
          {num_elements}, getElementTypeOrSelf(reserve_space_3_type));
      Value dummy_const = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(),
          DenseElementsAttr::get<float>(const_attr_type, 0.0));
      if (const_attr_type != reserve_space_3_type)
        dummy_const = tensor::CastOp::create(rewriter, op.getLoc(),
                                             reserve_space_3_type, dummy_const);
      rewriter.replaceOp(op, {y_out, /*batch_mean=*/batch_mean,
                              /*batch_variance=*/corrected_variance,
                              /*reserve_space_1=*/reserve_space_1,
                              /*reserve_space_2=*/batch_variance,
                              /*reserve_space_3=*/dummy_const});
    } else {  // Inference case.
      auto bn_train_op = stablehlo::BatchNormInferenceOp::create(
          rewriter, op.getLoc(),
          /*result_type=*/bn_train_input_type_tensor, bn_train_input,
          op.getScale(), op.getOffset(), op.getMean(), op.getVariance(),
          op.getEpsilon(), feature_dim.getInt());

      // Convert back to input type to stay aligned with expected output type
      // for TF op.
      auto y_out = stablehlo::ConvertOp::create(
          rewriter, op.getLoc(), bn_train_op, input_element_type);

      // The mean, variance, and reserved space outputs of the batch norm op are
      // not used for inference. It doesn't matter what values we provide for
      // the last 5 results as long as they are of the same type. Forward
      // input mean and variance to output mean, variance, reserved_space_1 and
      // reserved_space_2.
      auto reserve_space_3_type =
          mlir::cast<TensorType>(op.getResult(5).getType());
      int num_elements = reserve_space_3_type.hasStaticShape()
                             ? reserve_space_3_type.getNumElements()
                             : 0;
      auto const_attr_type = tensorflow::GetTypeFromTFTensorShape(
          {num_elements}, getElementTypeOrSelf(reserve_space_3_type));
      Value dummy_const = stablehlo::ConstantOp::create(
          rewriter, op.getLoc(),
          DenseElementsAttr::get<float>(const_attr_type, 0.0));
      if (const_attr_type != reserve_space_3_type)
        dummy_const = tensor::CastOp::create(rewriter, op.getLoc(),
                                             reserve_space_3_type, dummy_const);
      rewriter.replaceOp(op, {/*y=*/y_out,
                              /*batch_mean=*/op.getMean(),
                              /*batch_variance=*/op.getVariance(),
                              /*reserve_space_1=*/op.getMean(),
                              /*reserve_space_2=*/op.getVariance(),
                              /*reserve_space_3=*/dummy_const});
    }
    return success();
  }
};

class ConvertInfeedDequeueTupleOp
    : public OpRewritePattern<TF::InfeedDequeueTupleOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::InfeedDequeueTupleOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Type> result_types;
    result_types.reserve(op.getOutputs().size() + 1);
    for (const auto &output : op.getOutputs()) {
      Type ty = output.getType();
      if (auto tensor_ty = mlir::dyn_cast<RankedTensorType>(ty)) {
        if (!tensor_ty.hasStaticShape()) return failure();
      }
      result_types.push_back(ty);
    }

    // Infeed takes a single token operand. Generate the token using
    // create_token op to pass to the infeed op.
    auto token = stablehlo::CreateTokenOp::create(
        rewriter, op.getLoc(),
        stablehlo::TokenType::get(rewriter.getContext()));

    result_types.push_back(token.getType());

    ArrayAttr layout;  // filled in during the xla-adjust-layout pass
    auto data_and_token = stablehlo::InfeedOp::create(
        rewriter, op.getLoc(), result_types, token,
        /*infeed_config=*/rewriter.getStringAttr(""),
        /*layout=*/layout);

    result_types.pop_back();  // remove the token type.

    if (op.get_XlaSharding().has_value()) {
      // _XlaSharding attribute in TF is a serialized string of the OpSharding
      // proto, so convert to a text form here.
      ::xla::OpSharding sharding_proto;
      if (tensorflow::DecodeShardingAttribute(
              op.get_XlaSharding().value().str(), sharding_proto)
              .failed()) {
        return failure();
      }
      // Token is a control signal and not a real data, so arbitrarily assign
      // the token to device 0.
      if (sharding_proto.type() == ::xla::OpSharding::TUPLE) {
        *sharding_proto.add_tuple_shardings() =
            ::xla::sharding_builder::SingleDevice(0);
        data_and_token->setAttr(
            kShardingAttr,
            rewriter.getStringAttr(sharding_proto.SerializeAsString()));
      } else {
        data_and_token->setAttr(kShardingAttr, op.get_XlaShardingAttr());
      }
    }

    if (op->hasAttr("layouts")) {
      // Append a UnitAttr for the "token" operand of the stablehlo.infeed op
      // here to avoid compilation failure when exporting "layouts" attribute of
      // the corresponding InfeedDequeueTupleOp to a graph node.
      data_and_token->setAttr("layout", op->getAttr("layouts"));
    }
    llvm::SmallVector<Value> results;
    results.reserve(result_types.size());
    for (const auto &idx_and_type : llvm::enumerate(result_types)) {
      results.push_back(data_and_token.getResult(idx_and_type.index()));
    }
    rewriter.replaceOp(op, ValueRange(results));
    return success();
  }
};

// Converts tf.OutfeedEnqueueTuple to XLA HLO tuple, create_token and outfeed
// ops.
//
// XLA HLO outfeed op expects a token, which we generate by emitting an
// create_token op.
//
// For example the following IR:
// "tf.OutfeedEnqueueTuple"(%val_1, %val_2) : (tensor<3xi32>, tensor<4xf32>) ->
//      ()
//
// would be lowered to
//
// %token = "stablehlo.create_token"() : () -> !stablehlo.token
// %outfeed_token = "stablehlo.outfeed"(%val_1, %val_2, %token) {outfeed_config
// = ""}
// :
//      (tensor<3xi32>, tensor<4xf32>, !stablehlo.token) -> !stablehlo.token
//
class ConvertOutfeedEnqueueTupleOp
    : public OpRewritePattern<TF::OutfeedEnqueueTupleOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::OutfeedEnqueueTupleOp op,
                                PatternRewriter &rewriter) const override {
    auto token_type = stablehlo::TokenType::get(rewriter.getContext());
    auto token =
        stablehlo::CreateTokenOp::create(rewriter, op.getLoc(), token_type);

    stablehlo::OutfeedOp::create(rewriter, op.getLoc(), token_type,
                                 op.getInputs(), token,
                                 /*outfeed_config=*/rewriter.getStringAttr(""));
    rewriter.eraseOp(op);
    return success();
  }
};

class ConvertXlaShardingOp : public OpRewritePattern<TF::XlaShardingOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::XlaShardingOp op,
                                PatternRewriter &rewriter) const override {
    // TODO(b/148313088): define sharding attribute struct in MLIR intead of
    // using a string.
    if (!op.get_XlaSharding().has_value() &&
        !op.get_XlaShardingV2().has_value()) {
      return failure();
    }

    auto sharding = tensorflow::GetXlaShardingAttrFromShardingOp(op);
    if (!sharding.ok()) {
      return failure();
    }

    NamedAttribute call_target_name = rewriter.getNamedAttr(
        "call_target_name", rewriter.getStringAttr("Sharding"));

    auto custom_call = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), op.getType(), op.getInput(),
        ArrayRef<NamedAttribute>{call_target_name});
    custom_call->setAttr(kShardingAttr, *sharding);
    rewriter.replaceOp(op, custom_call.getResult(0));
    return success();
  }
};

class ConvertXlaReduceScatterOp
    : public OpRewritePattern<TF::XlaReduceScatterOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::XlaReduceScatterOp op,
                                PatternRewriter &rewriter) const override {
    DenseIntElementsAttr group_assignment;
    if (!matchPattern(op.getGroupAssignment(), m_Constant(&group_assignment)))
      return failure();
    auto replica_groups =
        mlir::cast<DenseIntElementsAttr>(hlo::convertElementsAttr(
            group_assignment, rewriter.getIntegerType(64)));
    if (replica_groups.getType().getRank() != 2) return failure();

    APInt scatter_dimension;
    if (!matchPattern(op.getScatterDimension(),
                      m_ConstantInt(&scatter_dimension)))
      return failure();

    Location loc = op.getLoc();
    Type element_type = getElementTypeOrSelf(op.getInput().getType());

    auto reduce_scatter = stablehlo::ReduceScatterOp::create(
        rewriter, loc, op.getType(), op.getInput(),
        rewriter.getIntegerAttr(rewriter.getIntegerType(64),
                                scatter_dimension.getSExtValue()),
        replica_groups, stablehlo::ChannelHandleAttr());
    StringRef reduce_op = op.getReduceOp();
    if (reduce_op == "Add") {
      BuildReduceBody<stablehlo::AddOp>(
          element_type, &reduce_scatter.getComputation(), &rewriter);
    } else if (reduce_op == "Mul") {
      BuildReduceBody<stablehlo::MulOp>(
          element_type, &reduce_scatter.getComputation(), &rewriter);
    } else if (reduce_op == "Min") {
      BuildReduceBody<stablehlo::MinOp>(
          element_type, &reduce_scatter.getComputation(), &rewriter);
    } else if (reduce_op == "Max") {
      BuildReduceBody<stablehlo::MaxOp>(
          element_type, &reduce_scatter.getComputation(), &rewriter);
    } else {
      // For mean, add replicas in the same group. Then divide the sum by the
      // number of replicas in each group below.
      assert(reduce_op == "Mean");
      BuildReduceBody<stablehlo::AddOp>(
          element_type, &reduce_scatter.getComputation(), &rewriter);
    }
    Value result = reduce_scatter.getResult();

    // For mean, divide the merge result by group size.
    if (reduce_op == "Mean") {
      int64_t replica_group_size = replica_groups.getType().getDimSize(1);
      if (replica_group_size == 0) return failure();
      auto divisor = GetScalarConstOfType(element_type, loc, replica_group_size,
                                          &rewriter);
      auto broadcast_dims = rewriter.getDenseI64ArrayAttr({});
      result = chlo::BroadcastDivOp::create(
          rewriter, loc, result, divisor.getResult(), broadcast_dims);
    }

    rewriter.replaceOp(op, {result});
    return success();
  }
};

// Converts tf.XlaReduceWindow to stablehlo.ReduceWindow
class ConvertXlaReduceWindowOp
    : public OpRewritePattern<TF::XlaReduceWindowOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::XlaReduceWindowOp op,
                                PatternRewriter &rewriter) const override {
    DenseElementsAttr window_dimensions, window_strides, base_dilations,
        window_dilations, padding;
    if (!(matchPattern(op.getWindowDimensions(),
                       m_Constant(&window_dimensions)) &&
          matchPattern(op.getWindowStrides(), m_Constant(&window_strides)) &&
          matchPattern(op.getBaseDilations(), m_Constant(&base_dilations)) &&
          matchPattern(op.getWindowDilations(),
                       m_Constant(&window_dilations)) &&
          matchPattern(op.getPadding(), m_Constant(&padding))))
      return failure();

    Location loc = op.getLoc();

    SmallVector<Type> result_types{op.getResult().getType()};
    auto reduce_window_op = stablehlo::ReduceWindowOp::create(
        rewriter, loc, result_types, op.getInput(), op.getInitValue(),
        ToDenseI64ArrayAttr(window_dimensions, &rewriter),
        ToDenseI64ArrayAttr(window_strides, &rewriter),
        ToDenseI64ArrayAttr(base_dilations, &rewriter),
        ToDenseI64ArrayAttr(window_dilations, &rewriter),
        mlir::cast<DenseIntElementsAttr>(
            hlo::convertElementsAttr(padding, rewriter.getIntegerType(64))));
    // Insert a call to the reducer in the region of the mhlo op.
    mlir::SymbolRefAttr func = op.getComputation();
    auto func_op = cast<mlir::func::FuncOp>(SymbolTable::lookupSymbolIn(
        op->getParentOfType<mlir::ModuleOp>(), func));
    auto func_ty = func_op.getFunctionType();
    BuildBodyWithCall(rewriter, loc, func, func_ty,
                      &reduce_window_op.getBody());

    rewriter.replaceOp(op, reduce_window_op.getResults());

    return success();
  }
};

// Converts ConstOp to XLA's constant operation and introduces a tensor cast if
// needed.
class ConvertConstOp : public OpRewritePattern<TF::ConstOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::ConstOp op,
                                PatternRewriter &rewriter) const override {
    // Convert only for valid HLO tensors.
    auto ty = mlir::dyn_cast<TensorType>(op.getType());
    if (!ty ||
        !mlir::isa<FloatType, IntegerType, ComplexType>(ty.getElementType()))
      return failure();

    Location loc = op.getLoc();
    Value result = stablehlo::ConstantOp::create(rewriter, loc, op.getValue());
    if (result.getType() != op.getType())
      result = tensor::CastOp::create(rewriter, loc, op.getType(), result);
    rewriter.replaceOp(op, result);
    return success();
  }
};

class ConvertXlaSelectAndScatterOp
    : public OpRewritePattern<TF::XlaSelectAndScatterOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::XlaSelectAndScatterOp op,
                                PatternRewriter &rewriter) const override {
    ElementsAttr window_dimensions, window_strides, padding;
    if (!(matchPattern(op.getWindowDimensions(),
                       m_Constant(&window_dimensions)) &&
          matchPattern(op.getWindowStrides(), m_Constant(&window_strides)) &&
          matchPattern(op.getPadding(), m_Constant(&padding))))
      return failure();

    Location loc = op.getLoc();

    SmallVector<Type> result_types{op.getResult().getType()};
    // Create the stablehlo.SelectAndScatter op.
    auto select_and_scatter_op = stablehlo::SelectAndScatterOp::create(
        rewriter, loc, result_types, op.getOperand(), op.getSource(),
        op.getInitValue(), ToDenseI64ArrayAttr(window_dimensions, &rewriter),
        ToDenseI64ArrayAttr(window_strides, &rewriter),
        mlir::cast<DenseIntElementsAttr>(
            hlo::convertElementsAttr(padding, rewriter.getIntegerType(64))));

    auto insert_call_to = [&](const mlir::SymbolRefAttr &func, Region *region) {
      auto func_op = cast<mlir::func::FuncOp>(SymbolTable::lookupSymbolIn(
          op->getParentOfType<mlir::ModuleOp>(), func));
      auto func_ty = func_op.getFunctionType();
      BuildBodyWithCall(rewriter, loc, func, func_ty, region);
    };

    // Insert a call to the select function in the select region of the mhlo op.
    insert_call_to(op.getSelect(), &select_and_scatter_op.getSelect());
    // Insert a call to the scatter function in the scatter region of the mhlo
    // op.
    insert_call_to(op.getScatter(), &select_and_scatter_op.getScatter());

    rewriter.replaceOp(op, select_and_scatter_op.getResult());

    return success();
  }
};

// Convert tf.XlaSort to stablehlo.Sort
class ConvertXlaSortOp : public OpRewritePattern<TF::XlaSortOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::XlaSortOp op,
                                PatternRewriter &rewriter) const override {
    // Create the sort op.
    Type element_type = getElementTypeOrSelf(op.getInput().getType());
    auto sort_op = stablehlo::createSortOp(
        &rewriter, op.getLoc(), {op.getInput()}, {element_type},
        /*dimension=*/-1, /*isStable=*/false,
        /*direction=*/stablehlo::ComparisonDirection::LT);
    rewriter.replaceOp(op, sort_op.getResult(0));
    return success();
  }
};

// Converts tf.XlaVariadicReduceV2 to stablehlo.Reduce
class ConvertXlaVariadicReduceV2Op
    : public OpRewritePattern<TF::XlaVariadicReduceV2Op> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::XlaVariadicReduceV2Op op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    mlir::SymbolRefAttr func = op.getReducer();
    auto func_op = cast<mlir::func::FuncOp>(SymbolTable::lookupSymbolIn(
        op->getParentOfType<mlir::ModuleOp>(), func));
    auto func_ty = func_op.getFunctionType();
    SmallVector<Type> elementTypes{llvm::map_range(
        func_ty.getResults(),
        [](Type ty) { return mlir::cast<ShapedType>(ty).getElementType(); })};

    // Create the stablehlo.reduce op.
    auto reduce_op = stablehlo::ReduceOp::create(
        rewriter, loc, op.getInputs(), op.getInitValues(),
        ToDenseI64ArrayAttr(GetI64ElementsAttr(op.getDimensionsToReduce()),
                            &rewriter),
        elementTypes);

    // Insert a call to the reducer in the region of the mhlo op.
    BuildBodyWithCall(rewriter, loc, func, func_ty, &reduce_op.getBody());

    rewriter.replaceOp(op, reduce_op.getResults());

    return success();
  }
};

// Convert tf.XlaVariadicSort to stablehlo.Sort
class ConvertXlaVariadicSortOp
    : public OpRewritePattern<TF::XlaVariadicSortOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::XlaVariadicSortOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    ElementsAttr dimension;
    matchPattern(op.getDimension(), m_Constant(&dimension));
    // Create the stablehlo.sort op.
    auto sort_op = stablehlo::SortOp::create(
        rewriter, loc, op.getInputs(),
        dimension.getValues<IntegerAttr>()[0].getInt(), op.getIsStable());
    mlir::SymbolRefAttr func = op.getComparator();
    auto func_op = cast<mlir::func::FuncOp>(SymbolTable::lookupSymbolIn(
        op->getParentOfType<mlir::ModuleOp>(), func));
    auto func_ty = func_op.getFunctionType();
    // Insert a call to the reducer in the region of the mhlo op.
    BuildBodyWithCall(rewriter, loc, func, func_ty, &sort_op.getComparator());

    rewriter.replaceOp(op, sort_op.getResults());
    return success();
  }
};

class LowerYieldOp : public OpConversionPattern<TF::YieldOp> {
 public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(
      TF::YieldOp op, TF::YieldOp::Adaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<stablehlo::ReturnOp>(op, adaptor.getOperands());
    return success();
  }
};

// Returns a new tensor type from the given type with element type updated to
// the given type.
TensorType UpdateElementTypeTo(Type ty, Type element_ty) {
  auto ranked_ty = mlir::dyn_cast<RankedTensorType>(ty);
  if (!ranked_ty) {
    return UnrankedTensorType::get(element_ty);
  }
  return RankedTensorType::get(ranked_ty.getShape(), element_ty,
                               ranked_ty.getEncoding());
}

template <typename SrcOpT, typename DstOpT>
class LowerControlFlowOp : public OpConversionPattern<SrcOpT> {
 public:
  using OpConversionPattern<SrcOpT>::OpConversionPattern;

  LogicalResult matchAndRewrite(
      SrcOpT op, typename SrcOpT::Adaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    DstOpT stablehlo_op;
    Location loc = op.getLoc();

    // To handle quant type conversions, use the converted operands' element
    // types and original source op's shapes and encoding to get converted op's
    // result types. This is only done for the While op for now.
    llvm::SmallVector<Type, 4> element_types;
    int64_t num_results = op.getNumResults();
    if constexpr (std::is_same_v<DstOpT, stablehlo::WhileOp>) {
      element_types.reserve(num_results);
      for (Value value : adaptor.getOperands()) {
        element_types.push_back(getElementTypeOrSelf(value.getType()));
      }
    }

    if constexpr (std::is_same_v<DstOpT, stablehlo::CaseOp>) {
      // Explicitly handle the Case op because it has variadic regions and takes
      // the number of regions as an input along with the operands.
      stablehlo_op =
          DstOpT::create(rewriter, loc, op.getResultTypes(),
                         adaptor.getBranchIndex(), op.getBranches().size());
    } else if constexpr (std::is_same_v<DstOpT, stablehlo::WhileOp>) {
      llvm::SmallVector<Type, 4> while_result_types;
      while_result_types.reserve(num_results);
      for (int64_t idx = 0; idx < num_results; ++idx) {
        auto ty = UpdateElementTypeTo(op.getType(idx), element_types[idx]);
        while_result_types.push_back(ty);
      }

      stablehlo_op = DstOpT::create(
          rewriter, loc, TypeRange(while_result_types), adaptor.getOperands());
    } else {
      stablehlo_op = DstOpT::create(rewriter, loc, op.getResultTypes(),
                                    adaptor.getOperands());
    }

    int64_t num_regions = op.getNumRegions();
    for (int64_t idx = 0; idx < num_regions; ++idx) {
      Region &region = stablehlo_op.getBodyRegion(idx);
      rewriter.inlineRegionBefore(op.getBodyRegion(idx), region, region.end());

      // Update region's entry blocks argument types to handle quantized element
      // types.
      if constexpr (std::is_same_v<DstOpT, stablehlo::WhileOp>) {
        TypeConverter::SignatureConversion signature(num_results);
        Block &block = region.front();
        for (const auto &[block_idx, original_ty] :
             llvm::enumerate(block.getArgumentTypes())) {
          TensorType updated_ty =
              UpdateElementTypeTo(original_ty, element_types[block_idx]);
          signature.addInputs(block_idx, {updated_ty});
        }
        rewriter.applySignatureConversion(&region.front(), signature);
      }
    }

    // Replace all uses of `op` results with the newly created op.
    rewriter.replaceOp(op, stablehlo_op);
    return success();
  }
};

// Converts TensorFlow EinsumOp to HLO EinsumOp
class ConvertEinsumOp : public OpRewritePattern<TF::EinsumOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::EinsumOp op,
                                PatternRewriter& rewriter) const override {
    // Prepend `,` to equation if unary einsum.
    std::string equation_str = op.getEquation().str();
    llvm::SmallVector<Value, 2> inputs;

    // Unary einsum prepends `,` to equation and
    // creates a scalar constant 1.0 for first operand.
    if (op.getN() == 1) {
      equation_str = "," + equation_str;
      inputs.push_back(stablehlo::ConstantOp::create(
          rewriter, op.getLoc(),
          hlo::getScalarOfType(mlir::getElementTypeOrSelf(op.getOperand(0)),
                               1)));
    }
    // Insert remaining operands into inputs, TF op verifier requires there be
    // 0 or 1 operands.
    auto operands = op.getInputs();
    inputs.insert(inputs.end(), operands.begin(), operands.end());
    assert(inputs.size() == 2);

    rewriter.replaceOpWithNewOp<stablehlo::EinsumOp>(
        op, op.getType(), inputs[0], inputs[1], equation_str);
    return success();
  }
};
// Returns a 1-d i64 elements attribute populated with numbers from start to
// end, excluding.
static DenseI64ArrayAttr GetI64ArrayAttrForSeq(int start, int end,
                                               Builder* builder) {
  int size = end - start;

  SmallVector<int64_t, 4> vals;
  vals.resize(size);
  std::iota(vals.begin(), vals.end(), start);
  return builder->getDenseI64ArrayAttr(vals);
}

// Returns axis in HLO format from TF elements attr with exactly one element or
// is an IntegerAttr, containing axis in the TensorFlow format. TensorFlow
// format supports negative indexing unlike HLO.
static IntegerAttr GetHLOAxisFromTFAxis(Attribute attr, int64_t rank,
                                        Builder* b) {
  IntegerAttr intAttr = mlir::dyn_cast_or_null<IntegerAttr>(attr);
  if (auto elementAttr = mlir::dyn_cast_or_null<ElementsAttr>(attr)) {
    SmallVector<uint64_t, 1> index(elementAttr.getShapedType().getRank(), 0);
    intAttr = elementAttr.getValues<IntegerAttr>()[index];
  }

  assert(intAttr && "Invalid attribute passed to GetHLOAxisFromTFAxis");

  int64_t axis = intAttr.getInt();
  if (axis < 0) {
    axis += rank;
  }
  return b->getI64IntegerAttr(axis);
}

// Broadcasts `input` to the shape of `broadcast_to`.
static Value BroadcastToShapeOf(Location loc, Value input, Value broadcast_to,
                                OpBuilder& builder) {
  auto result_shape = shape::ShapeOfOp::create(builder, loc, broadcast_to);
  auto to_type = mlir::cast<TensorType>(broadcast_to.getType());
  auto result_extents_type = GetExtentsTensorTypeFor(to_type);
  auto result_extents = shape::ToExtentTensorOp::create(
      builder, loc, result_extents_type, result_shape);
  int64_t rank = mlir::cast<RankedTensorType>(input.getType()).getRank();
  auto broadcast_dims = GetI64ArrayAttrForSeq(0, rank, &builder);
  return stablehlo::DynamicBroadcastInDimOp::create(
      builder, loc, to_type, input, result_extents, broadcast_dims);
}

// Return a new TensorType the same rank and dimensions as the input with an
// updated element type.
static Type ChangeTensorElementType(Builder* b, Type tensor_type,
                                    Type element_type) {
  RankedTensorType ranked_type = mlir::dyn_cast<RankedTensorType>(tensor_type);
  if (ranked_type) {
    return tensorflow::GetTypeFromTFTensorShape(ranked_type.getShape(),
                                                element_type);
  }

  return UnrankedTensorType::get(element_type);
}

class ConvertFloatToUnsignedCastOp : public OpRewritePattern<TF::CastOp> {
 public:
  explicit ConvertFloatToUnsignedCastOp(MLIRContext* context)
      : OpRewritePattern<TF::CastOp>(context, /*benefit=*/2) {}

  LogicalResult matchAndRewrite(TF::CastOp op,
                                PatternRewriter& rewriter) const override {
    if (op.getTruncate()) return failure();

    auto input_type = mlir::dyn_cast<RankedTensorType>(op.getX().getType());
    auto result_type = mlir::dyn_cast<RankedTensorType>(op.getType());
    if (!input_type || !result_type) return failure();

    Type input_element_type = input_type.getElementType();
    Type result_element_type = result_type.getElementType();
    if (!mlir::isa<FloatType>(input_element_type) ||
        !result_element_type.isUnsignedInteger()) {
      return failure();
    }

    int result_width = result_element_type.getIntOrFloatBitWidth();
    int wider_width = result_width == 64 ? 64 : result_width * 2;
    Type signed_element_type = rewriter.getIntegerType(wider_width);
    Type unsigned_element_type =
        IntegerType::get(rewriter.getContext(), wider_width,
                         IntegerType::SignednessSemantics::Unsigned);

    Type signed_type =
        ChangeTensorElementType(&rewriter, op.getType(), signed_element_type);
    Type unsigned_type =
        ChangeTensorElementType(&rewriter, op.getType(), unsigned_element_type);

    Location loc = op.getLoc();
    auto scalar_input_type =
        tensorflow::GetTypeFromTFTensorShape({}, input_element_type);
    Value zero = stablehlo::ConstantOp::create(
        rewriter, loc,
        DenseElementsAttr::get(scalar_input_type,
                               rewriter.getFloatAttr(input_element_type, 0.0)));
    Value broadcast_zero = BroadcastToShapeOf(loc, zero, op.getX(), rewriter);
    Value is_negative =
        stablehlo::CompareOp::create(rewriter, loc, op.getX(), broadcast_zero,
                                     stablehlo::ComparisonDirection::LT);
    Type predicate_type =
        ChangeTensorElementType(&rewriter, input_type, rewriter.getI1Type());
    Value is_finite =
        stablehlo::IsFiniteOp::create(rewriter, loc, predicate_type, op.getX());
    Value finite_negative =
        stablehlo::AndOp::create(rewriter, loc, is_negative, is_finite);

    Value direct =
        stablehlo::ConvertOp::create(rewriter, loc, op.getType(), op.getX());
    Value signed_value =
        stablehlo::ConvertOp::create(rewriter, loc, signed_type, op.getX());
    Value unsigned_value = stablehlo::ConvertOp::create(
        rewriter, loc, unsigned_type, signed_value);
    Value wrapped_negative = stablehlo::ConvertOp::create(
        rewriter, loc, op.getType(), unsigned_value);
    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(
        op, op.getType(), finite_negative, wrapped_negative, direct);
    return success();
  }
};

class ConvertBroadcastToOp : public OpRewritePattern<TF::BroadcastToOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::BroadcastToOp op,
                                PatternRewriter& rewriter) const override {
    auto input_type = mlir::dyn_cast<RankedTensorType>(op.getInput().getType());
    auto output_type = op.getOutput().getType();
    if (!input_type) {
      return rewriter.notifyMatchFailure(op, "requires ranked input shape");
    }
    llvm::SmallVector<int64_t, 4> broadcast_dimensions;
    if (input_type.getRank() > 0) {
      auto ranked_output_type = mlir::dyn_cast<RankedTensorType>(output_type);
      if (!ranked_output_type) {
        return rewriter.notifyMatchFailure(op, "requires ranked output shape");
      }
      auto rank_diff = ranked_output_type.getRank() - input_type.getRank();
      broadcast_dimensions = llvm::to_vector<4>(
          llvm::seq<int64_t>(rank_diff, ranked_output_type.getRank()));
    }
    rewriter.replaceOpWithNewOp<stablehlo::DynamicBroadcastInDimOp>(
        op, output_type, op.getInput(), op.getShape(),
        GetI64ArrayAttr(broadcast_dimensions, &rewriter));
    return success();
  }
};

class ConvertIdentityNOp : public OpRewritePattern<TF::IdentityNOp> {
 public:
  using OpRewritePattern<TF::IdentityNOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(TF::IdentityNOp op,
                                PatternRewriter& rewriter) const override {
    rewriter.replaceOp(op, op.getOperands());
    return success();
  }
};

class ConvertShapeOp : public OpRewritePattern<TF::ShapeOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::ShapeOp op,
                                PatternRewriter& rewriter) const override {
    Value input = op.getInput();

    auto result_ty = mlir::dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!result_ty) {
      return failure();
    }

    auto index_tensor = tensorflow::GetTypeFromTFTensorShape(
        result_ty.getShape(), rewriter.getIndexType());
    auto shape_op =
        shape::ShapeOfOp::create(rewriter, op.getLoc(), index_tensor, input);
    rewriter.replaceOpWithNewOp<arith::IndexCastOp>(op, result_ty, shape_op);
    return success();
  }
};

class ConvertDynamicExpandDimsOp : public OpRewritePattern<TF::ExpandDimsOp> {
 public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(TF::ExpandDimsOp op,
                                PatternRewriter& rewriter) const override {
    auto input = op.getInput();
    auto input_ty = mlir::cast<ShapedType>(input.getType());
    auto result_ty = mlir::cast<ShapedType>(op.getType());
    if (!result_ty.hasRank() || !input_ty.hasRank() ||
        result_ty.hasStaticShape()) {
      return failure();
    }

    DenseIntElementsAttr expand_dims_attr;
    if (!matchPattern(op.getDim(), m_Constant(&expand_dims_attr))) {
      return failure();
    }

    auto shape = shape::ShapeOfOp::create(
        rewriter, op.getLoc(),
        tensorflow::GetTypeFromTFTensorShape({input_ty.getRank()},
                                             rewriter.getIndexType()),
        input);
    auto expand_dims = llvm::to_vector<6>(expand_dims_attr.getValues<APInt>());

    llvm::SmallVector<Value, 4> dims;
    dims.resize(result_ty.getRank());

    auto inserted_dim = expand_dims[0].getSExtValue();

    if (inserted_dim < 0) {
      inserted_dim += result_ty.getRank();
      if (inserted_dim < 0) {
        return failure();
      }
    }

    dims[inserted_dim] =
        arith::ConstantIndexOp::create(rewriter, op.getLoc(), 1);

    for (int i = 0; i < dims.size() - 1; i++) {
      Value index = arith::ConstantIndexOp::create(rewriter, op.getLoc(), i);
      Value dim =
          tensor::ExtractOp::create(rewriter, op.getLoc(), shape, index);
      dims[i >= inserted_dim ? i + 1 : i] = dim;
    }

    auto from_extents =
        tensor::FromElementsOp::create(rewriter, op.getLoc(), dims);
    rewriter.replaceOpWithNewOp<stablehlo::DynamicReshapeOp>(
        op, result_ty, input, from_extents);
    return success();
  }
};

}  // end namespace

#include "tensorflow/compiler/mlir/tf2xla/transforms/generated_legalize_tf.inc"

// LINT.IfChange
void PopulateLegalizeTfPatterns(MLIRContext *context,
                                RewritePatternSet *patterns) {
  // Add the generated patterns to the list.
  populateWithGenerated(*patterns);

  // clang-format off
  patterns->add<
    ConvertBroadcastToOp,
    ConvertConstOp,
    ConvertDynamicExpandDimsOp,
    ConvertFloatToUnsignedCastOp,
    ConvertIdentityNOp,
    ConvertShapeOp,
    ConvertEinsumOp,
    ConvertFusedBatchNormGradV3Op,
    ConvertFusedBatchNormV3Op,
    ConvertInfeedDequeueTupleOp,
    ConvertOutfeedEnqueueTupleOp,
    ConvertMatrixDiagPartV3Op,
    ConvertXlaShardingOp,
    ConvertXlaReduceScatterOp,
    ConvertXlaReduceWindowOp,
    ConvertXlaSelectAndScatterOp,
    ConvertXlaSortOp,
    ConvertXlaVariadicReduceV2Op,
    ConvertXlaVariadicSortOp,
    LowerControlFlowOp<TF::CaseRegionOp, stablehlo::CaseOp>,
    LowerControlFlowOp<TF::IfRegionOp, stablehlo::IfOp>,
    LowerControlFlowOp<TF::WhileRegionOp, stablehlo::WhileOp>,
    LowerYieldOp>(context);
  // clang-format on
}
// LINT.ThenChange(:MlirAlwaysOps)

}  // namespace hlo
}  // end namespace mlir
