/* Copyright 2025 The TensorFlow Authors. All Rights Reserved.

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

// This transformation pass applies quantization on TFLite dialect.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <utility>

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/Dialect/Quant/IR/Quant.h"  // from @llvm-project  // IWYU pragma: keep
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/IR/BuiltinOps.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/IR/Diagnostics.h"  // from @llvm-project
#include "mlir/IR/DialectResourceBlobManager.h"  // from @llvm-project  // IWYU pragma: keep
#include "mlir/IR/OpDefinition.h"  // from @llvm-project
#include "mlir/IR/Operation.h"  // from @llvm-project
#include "mlir/IR/PatternMatch.h"  // from @llvm-project
#include "mlir/IR/Value.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "mlir/Support/LogicalResult.h"  // from @llvm-project
#include "mlir/Support/TypeID.h"  // from @llvm-project
#include "mlir/Transforms/DialectConversion.h"  // from @llvm-project
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"  // from @llvm-project
#include "stablehlo/dialect/StablehloOps.h"  // from @stablehlo
#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"
#include "tensorflow/compiler/mlir/lite/transforms/lower_quant_annotations_helper.h"
#include "tensorflow/compiler/mlir/lite/transforms/quantization/quant_utils.h"
#include "tensorflow/compiler/mlir/lite/transforms/tfl_passes.h"  // IWYU pragma: keep
#include "tensorflow/compiler/mlir/lite/utils/utils.h"

namespace mlir {
namespace TFL {
namespace {

#define GEN_PASS_DEF_LOWERQUANTANNOTATIONSPASS
#include "tensorflow/compiler/mlir/lite/transforms/passes.h.inc"

//===----------------------------------------------------------------------===//
// Blockwise annotation lowering
//===----------------------------------------------------------------------===//

// Returns the blob backing `attr`, or null if it has none.
AsmResourceBlob* GetResourceBlob(DenseResourceElementsAttr attr) {
  if (AsmResourceBlob* blob = attr.getRawHandle().getBlob()) return blob;
  if (auto* resource = attr.getRawHandle().getResource()) {
    return resource->getBlob();
  }
  return nullptr;
}

// Appends the elements of a resource blob to `out`, reinterpreting the raw
// bytes according to `element_type`.
//
// A resource attribute has no per-element accessor, so the element type has to
// be dispatched on explicitly. Reading an unexpected type as `float` would
// produce plausible-looking garbage, so anything unhandled fails.
template <typename T>
void AppendBlobAs(AsmResourceBlob* blob, SmallVectorImpl<double>& out) {
  for (T value : blob->getDataAs<T>())
    out.push_back(static_cast<double>(value));
}

LogicalResult ReadNumericElements(ElementsAttr attr,
                                  SmallVectorImpl<double>& out) {
  if (auto dense_fp = mlir::dyn_cast<DenseFPElementsAttr>(attr)) {
    for (const APFloat& value : dense_fp.getValues<APFloat>()) {
      out.push_back(value.convertToDouble());
    }
    return success();
  }
  if (auto dense_int = mlir::dyn_cast<DenseIntElementsAttr>(attr)) {
    for (const APInt& value : dense_int.getValues<APInt>()) {
      out.push_back(static_cast<double>(value.getSExtValue()));
    }
    return success();
  }

  auto dense_resource = mlir::dyn_cast<DenseResourceElementsAttr>(attr);
  if (dense_resource == nullptr) return failure();
  AsmResourceBlob* blob = GetResourceBlob(dense_resource);
  if (blob == nullptr) return failure();

  const Type element_type = dense_resource.getType().getElementType();
  if (mlir::isa<FloatType>(element_type)) {
    // f16, bf16, f32 and f64 (shared with the bias quantizer).
    std::optional<SmallVector<double>> values =
        ReadFloatElementsAsDoubles(attr);
    if (!values.has_value()) return failure();
    out.append(values->begin(), values->end());
  } else if (element_type.isInteger(8)) {
    AppendBlobAs<int8_t>(blob, out);
  } else if (element_type.isInteger(16)) {
    AppendBlobAs<int16_t>(blob, out);
  } else if (element_type.isInteger(32)) {
    AppendBlobAs<int32_t>(blob, out);
  } else if (element_type.isInteger(64)) {
    AppendBlobAs<int64_t>(blob, out);
  } else {
    return failure();
  }
  return success();
}

ElementsAttr GetElementsAttrFromValue(Value value) {
  if (!value) return nullptr;
  mlir::Operation* defining_op = value.getDefiningOp();
  if (defining_op == nullptr) return nullptr;
  if (auto reshape = mlir::dyn_cast<stablehlo::ReshapeOp>(defining_op)) {
    return GetElementsAttrFromValue(reshape.getOperand());
  }
  if (auto reshape = mlir::dyn_cast<TFL::ReshapeOp>(defining_op)) {
    return GetElementsAttrFromValue(reshape.getInput());
  }
  return defining_op->getAttrOfType<ElementsAttr>("value");
}

// Maps each element of a tensor of shape `shape` to its block in a grid tiled
// by `block_shape`, and from there to an index into a parameter tensor of shape
// `param_shape`. A parameter dimension of size 1 broadcasts across that axis.
class BlockIndexer {
 public:
  BlockIndexer(ArrayRef<int64_t> shape, ArrayRef<int64_t> block_shape,
               ArrayRef<int64_t> param_shape)
      : shape_(shape), block_shape_(block_shape), param_shape_(param_shape) {}

  int64_t ParamIndexOf(int64_t flat_index) const {
    int64_t param_index = 0;
    int64_t remainder = flat_index;
    // Recover the coordinates from the innermost dimension outwards, then fold
    // them into the parameter index from the outermost inwards.
    SmallVector<int64_t, 6> block_coords(shape_.size());
    for (int dim = shape_.size() - 1; dim >= 0; --dim) {
      block_coords[dim] = (remainder % shape_[dim]) / block_shape_[dim];
      remainder /= shape_[dim];
    }
    for (size_t dim = 0; dim < shape_.size(); ++dim) {
      const int64_t param_dim = param_shape_[dim];
      param_index =
          param_index * param_dim + (param_dim == 1 ? 0 : block_coords[dim]);
    }
    return param_index;
  }

 private:
  ArrayRef<int64_t> shape_;
  ArrayRef<int64_t> block_shape_;
  ArrayRef<int64_t> param_shape_;
};

// Checks that a blockwise parameter tensor of shape `param_shape` fits the
// block grid of a tensor of shape `shape` tiled by `block_shape`: one axis per
// dimension, each of extent 1 (a broadcast) or the number of blocks.
LogicalResult VerifyBlockwiseParamShape(ArrayRef<int64_t> shape,
                                        ArrayRef<int64_t> block_shape,
                                        ArrayRef<int64_t> param_shape,
                                        StringRef name, Location loc) {
  if (param_shape.size() != shape.size()) {
    return emitError(loc, "blockwise ")
           << name << " has rank " << param_shape.size()
           << " but the weight has rank " << shape.size();
  }
  for (auto [dim, dim_size] : llvm::enumerate(shape)) {
    const int64_t num_blocks = dim_size / block_shape[dim];
    if (param_shape[dim] != 1 && param_shape[dim] != num_blocks) {
      return emitError(loc, "blockwise ")
             << name << " dimension " << dim << " is " << param_shape[dim]
             << ", expected 1 or " << num_blocks << " (the number of blocks)";
    }
  }
  return success();
}

// Collapses every axis of `zero_point` along which its values do not vary to
// extent 1, and returns `zero_point` itself if there is none. For example, the
// -0.5 of a centered int2 grid becomes a single value, and a per row zero point
// materialized for every block of the row becomes one value per row. A rank 0
// zero point is expanded to `rank` axes of extent 1, as the quantized type
// requires.
//
// Producers commonly materialize zero points at the full block grid shape. A
// `block_shape` blockwise quantization (`BlockwiseQuantization.block_shape` in
// the TFLite schema) broadcasts any axis of extent 1, so the compact form
// carries the same information while keeping the exported model small.
//
// Scales are deliberately left alone: some converter passes (e.g. bias
// quantization) read the block structure off the scale shape.
ElementsAttr CompactBroadcastZeroPoint(ElementsAttr zero_point, int64_t rank) {
  auto type = mlir::dyn_cast<RankedTensorType>(zero_point.getType());
  if (type == nullptr || !type.hasStaticShape() || type.getNumElements() < 1 ||
      !mlir::isa<IntegerType, FloatType>(type.getElementType())) {
    return zero_point;
  }
  const Type element_type = type.getElementType();
  if (type.getRank() == 0) {
    auto expanded_type =
        RankedTensorType::get(SmallVector<int64_t>(rank, 1), element_type);
    if (auto dense = mlir::dyn_cast<DenseElementsAttr>(zero_point)) {
      return dense.reshape(expanded_type);
    }
    if (auto resource = mlir::dyn_cast<DenseResourceElementsAttr>(zero_point)) {
      return DenseResourceElementsAttr::get(expanded_type,
                                            resource.getRawHandle());
    }
    return zero_point;
  }
  if (llvm::all_of(type.getShape(), [](int64_t dim) { return dim == 1; })) {
    return zero_point;
  }

  // Compare the raw bytes of the elements, which is exact for every type.
  // Dense attributes store one element per whole number of bytes, except for
  // bit packed i1.
  const unsigned bit_width = element_type.getIntOrFloatBitWidth();
  ArrayRef<char> raw;
  if (auto dense = mlir::dyn_cast<DenseElementsAttr>(zero_point)) {
    if (dense.isSplat()) {
      return dense.resizeSplat(RankedTensorType::get(
          SmallVector<int64_t>(type.getRank(), 1), element_type));
    }
    if (bit_width == 1) return zero_point;
    raw = dense.getRawData();
  } else if (auto resource =
                 mlir::dyn_cast<DenseResourceElementsAttr>(zero_point)) {
    AsmResourceBlob* blob = GetResourceBlob(resource);
    if (blob == nullptr || bit_width % 8 != 0) return zero_point;
    raw = blob->getData();
  } else {
    return zero_point;
  }
  const size_t element_bytes = llvm::divideCeil(bit_width, 8);
  if (raw.size() != type.getNumElements() * element_bytes) return zero_point;

  SmallVector<int64_t> shape(type.getShape());
  SmallVector<char> data(raw.begin(), raw.end());
  bool collapsed = false;
  // `outer` counts the slices before the current axis, and `inner` is the size
  // in bytes of the slice that one index of the current axis selects.
  size_t outer = 1;
  size_t inner = data.size();
  for (int64_t& dim : shape) {
    inner /= dim;
    if (dim > 1) {
      const size_t stride = dim * inner;
      bool uniform = true;
      for (size_t o = 0; o < outer && uniform; ++o) {
        const char* first = data.data() + o * stride;
        for (int64_t k = 1; k < dim && uniform; ++k) {
          uniform = std::memcmp(first, first + k * inner, inner) == 0;
        }
      }
      if (uniform) {
        for (size_t o = 1; o < outer; ++o) {
          std::memmove(data.data() + o * inner, data.data() + o * stride,
                       inner);
        }
        data.resize(outer * inner);
        dim = 1;
        collapsed = true;
      }
    }
    outer *= dim;
  }
  if (!collapsed) return zero_point;
  return DenseElementsAttr::getFromRawBuffer(
      RankedTensorType::get(shape, element_type), data);
}

// Quantizes a constant at compile time using the blockwise parameters of
// `annotation`, mirroring `tfl.blockwise_dequantize`:
//
//   q = clamp(nearbyint(real / scale + zero_point), q_min, q_max)
//
// `nearbyint` rounds halves to even, matching `jnp.round` on the JAX side. The
// clamp bounds come from `QuantStorage`, which the runtime kernels share.
FailureOr<ElementsAttr> QuantizeBlockwise(ElementsAttr real_values,
                                          const BlockwiseAnnotation& annotation,
                                          Location loc) {
  auto real_type = mlir::dyn_cast<RankedTensorType>(real_values.getType());
  if (real_type == nullptr || !real_type.hasStaticShape()) {
    return emitError(loc, "blockwise weight must have a static shape");
  }
  const ArrayRef<int64_t> shape = real_type.getShape();
  if (annotation.block_shape.size() != shape.size()) {
    return emitError(loc, "block_shape rank does not match the weight rank");
  }
  for (auto [dim, dim_size] : llvm::enumerate(shape)) {
    const int64_t block_size = annotation.block_shape[dim];
    if (block_size <= 0 || dim_size % block_size != 0) {
      return emitError(loc, "weight dimension ")
             << dim << " (" << dim_size << ") is not a multiple of block_shape["
             << dim << "] (" << block_size << ")";
    }
  }
  // `BlockIndexer` reads one axis of each parameter per weight dimension.
  if (failed(VerifyBlockwiseParamShape(
          shape, annotation.block_shape,
          annotation.scale.getShapedType().getShape(), "scale", loc))) {
    return failure();
  }
  if (annotation.zero_point != nullptr &&
      failed(VerifyBlockwiseParamShape(
          shape, annotation.block_shape,
          annotation.zero_point.getShapedType().getShape(), "zero point",
          loc))) {
    return failure();
  }

  SmallVector<double> values;
  SmallVector<double> scales;
  if (failed(ReadNumericElements(real_values, values)) ||
      failed(ReadNumericElements(annotation.scale, scales))) {
    return emitError(loc, "unsupported element type in a blockwise weight");
  }

  SmallVector<double> zero_points;
  if (annotation.zero_point != nullptr &&
      failed(ReadNumericElements(annotation.zero_point, zero_points))) {
    return emitError(loc, "unsupported element type in a blockwise zero point");
  }

  const BlockIndexer scale_indexer(shape, annotation.block_shape,
                                   annotation.scale.getShapedType().getShape());
  const BlockIndexer zero_point_indexer(
      shape, annotation.block_shape,
      zero_points.empty() ? ArrayRef<int64_t>()
                          : annotation.zero_point.getShapedType().getShape());

  const double q_min = annotation.storage.Min(annotation.narrow_range);
  const double q_max = annotation.storage.Max(annotation.narrow_range);

  SmallVector<APInt> quantized;
  quantized.reserve(values.size());
  for (auto [index, value] : llvm::enumerate(values)) {
    const int64_t scale_index = scale_indexer.ParamIndexOf(index);
    if (scale_index >= static_cast<int64_t>(scales.size())) {
      return emitError(loc, "blockwise scale is smaller than its block grid");
    }
    const double scale = scales[scale_index];
    if (scale == 0.0) {
      return emitError(loc, "blockwise scale contains a zero");
    }

    double zero_point = 0.0;
    if (!zero_points.empty()) {
      const int64_t index_of = zero_point_indexer.ParamIndexOf(index);
      if (index_of >= static_cast<int64_t>(zero_points.size())) {
        return emitError(loc,
                         "blockwise zero point is smaller than its block grid");
      }
      zero_point = zero_points[index_of];
    }

    const double q =
        std::clamp(std::nearbyint(value / scale + zero_point), q_min, q_max);
    quantized.emplace_back(annotation.storage.num_bits,
                           static_cast<uint64_t>(static_cast<int64_t>(q)),
                           /*isSigned=*/annotation.storage.is_signed);
  }

  return cast<ElementsAttr>(DenseElementsAttr::get(
      RankedTensorType::get(shape, annotation.storage.type), quantized));
}

// Lowers a blockwise `quant.fake_quant` annotation.
//
// Weights carry a static scale and are quantized here, at compile time, into a
// constant feeding a `tfl.blockwise_dequantize`. Activations carry no scale:
// they get a `tfl.blockwise_quantize` that derives one at runtime, feeding the
// matching dequantize.
//
// Both shapes are collapsed back into a single op later, by
// `FuseA4W2DynamicRangeFullyConnected`.
template <typename OpType>
LogicalResult LowerBlockwiseFakeQuant(OpType op, PatternRewriter& rewriter) {
  BlockwiseAnnotation annotation;
  if (failed(ParseBlockwiseAnnotation(op, annotation))) {
    return op.emitError(
        "blockwise quant.fake_quant has missing or unsupported attributes");
  }

  // The input is the last operand so that dynamically shaped models, which
  // prepend shape operands, keep working.
  Value input = op.getOperand(op.getNumOperands() - 1);
  auto input_type = cast<ShapedType>(input.getType());
  auto output_type = cast<ShapedType>(op.getType(0));
  const ArrayAttr block_shape =
      rewriter.getI64ArrayAttr(annotation.block_shape);

  Value quantized;
  Value scale;
  Value zero_point;

  if (annotation.IsDynamic()) {
    SmallVector<int64_t> grid_shape;
    grid_shape.reserve(input_type.getRank());
    for (auto [dim, dim_size] : llvm::enumerate(input_type.getShape())) {
      grid_shape.push_back(dim_size / annotation.block_shape[dim]);
    }
    // A symmetric quantizer has no zero point to report; the op returns none
    // rather than a grid of zeros so that the consumer cannot mistake it for
    // a meaningful value.
    const SmallVector<int64_t> zero_point_shape(input_type.getRank(), 1);

    auto blockwise_quantize = rewriter.create<TFL::BlockwiseQuantizeOp>(
        op.getLoc(),
        /*output=*/
        RankedTensorType::get(input_type.getShape(), annotation.storage.type),
        /*scale=*/RankedTensorType::get(grid_shape, annotation.scale_type),
        /*zero_point=*/
        annotation.symmetric ? Type(rewriter.getNoneType())
                             : Type(RankedTensorType::get(
                                   zero_point_shape, annotation.storage.type)),
        input, block_shape, TypeAttr::get(annotation.scale_type),
        rewriter.getBoolAttr(annotation.symmetric),
        rewriter.getF32FloatAttr(annotation.range_dilation));

    quantized = blockwise_quantize.getOutput();
    scale = blockwise_quantize.getScale();
    zero_point = blockwise_quantize.getZeroPoint();
  } else {
    ElementsAttr real_values = GetElementsAttrFromValue(input);
    if (real_values == nullptr) {
      return op.emitError(
          "blockwise quant.fake_quant has a static scale but a non-constant "
          "input");
    }
    const int64_t rank = real_values.getShapedType().getRank();
    // A rank 0 zero point broadcasts a single value; give it the rank of the
    // grid so that `QuantizeBlockwise` can index it.
    if (annotation.zero_point != nullptr &&
        annotation.zero_point.getShapedType().getRank() == 0) {
      annotation.zero_point =
          CompactBroadcastZeroPoint(annotation.zero_point, rank);
    }
    FailureOr<ElementsAttr> quantized_values =
        QuantizeBlockwise(real_values, annotation, op.getLoc());
    if (failed(quantized_values)) return failure();

    quantized = rewriter.create<TFL::ConstOp>(op.getLoc(), *quantized_values);
    scale = rewriter.create<TFL::ConstOp>(op.getLoc(), annotation.scale);
    if (annotation.zero_point == nullptr) {
      zero_point = rewriter.create<TFL::NoValueOp>(
          op.getLoc(), rewriter.getNoneType(), rewriter.getUnitAttr());
    } else {
      // Compacted only now that `QuantizeBlockwise` validated its shape, so
      // that a malformed zero point is reported rather than reshaped.
      zero_point = rewriter.create<TFL::ConstOp>(
          op.getLoc(), CompactBroadcastZeroPoint(annotation.zero_point, rank));
    }
  }

  auto blockwise_dequantize = rewriter.create<TFL::BlockwiseDequantizeOp>(
      op.getLoc(), output_type, quantized, scale, zero_point, block_shape,
      rewriter.getBoolAttr(annotation.symmetric));
  rewriter.replaceOp(op, blockwise_dequantize.getOutput());
  return success();
}

/**
 * Replaces a quant.quantize composite op with a TFLite quantize op that outputs
 * a quantized tensor based on the composite op's attributes.
 */
class RewriteQuantizeCompositeOp
    : public OpRewritePattern<stablehlo::CompositeOp> {
  using OpRewritePattern<stablehlo::CompositeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(stablehlo::CompositeOp op,
                                PatternRewriter& rewriter) const final {
    if (op.getName() != "quant.quantize") {
      return failure();
    }

    SmallVector<double, 4> scales;
    SmallVector<int64_t, 4> zero_points;
    int num_bits;
    bool is_signed;
    bool is_narrow_range;

    if (failed(FillCompositeParams(op, scales, zero_points, num_bits, is_signed,
                                   is_narrow_range))) {
      return op.emitError(
          "quantize composite does not contain the required attributes.");
    }

    ShapedType input_shaped_type = cast<ShapedType>(op.getOperand(0).getType());
    Type input_element_type = input_shaped_type.getElementType();

    Type quantized_element_type;
    if (scales.size() == 1) {
      quantized_element_type = GetPerTensorQuantizedTensorType(
          rewriter, scales[0], zero_points[0],
          /*expressed_type=*/input_element_type, num_bits, op->getLoc(),
          is_narrow_range, is_signed);
    } else {
      int32_t quantized_dimension;
      if (auto quantized_dimension_attr = llvm::dyn_cast_or_null<IntegerAttr>(
              op.getCompositeAttributes().get("quantization_dimension"))) {
        quantized_dimension =
            quantized_dimension_attr.getValue().getSExtValue();
      } else {
        return op.emitError(
            "quantization_dimension attribute is missing from the composite.");
      }
      quantized_element_type = GetPerAxisQuantizedTensorType(
          rewriter, scales, zero_points, quantized_dimension,
          /*expressed_type=*/input_element_type, num_bits, op->getLoc(),
          is_narrow_range, is_signed);
    }

    RankedTensorType output_type = RankedTensorType::get(
        input_shaped_type.getShape(), quantized_element_type);
    TFL::QuantizeOp tfl_quantize_op =
        TFL::QuantizeOp::create(rewriter, op.getLoc(), output_type,
                                /*input=*/op.getOperand(0),
                                /*qtype=*/TypeAttr::get(output_type));

    rewriter.replaceOp(op, tfl_quantize_op.getOutput());
    return success();
  }
};

// Returns true if `op` only moves or copies the elements of its operands, so
// its result element type has to match theirs.
static bool IsElementTypePreservingOp(mlir::Operation* op) {
  return isa<stablehlo::TransposeOp, stablehlo::ReshapeOp,
             stablehlo::BroadcastInDimOp, stablehlo::SliceOp,
             stablehlo::ConcatenateOp>(op);
}

// Returns true if `op` is a chain of element type preserving ops over
// constants that should have been folded into a constant. Retyping its result
// to a quantized type would leave its integer operands mismatched.
static bool IsUnfoldedConstantTransform(mlir::Operation* op) {
  if (!IsElementTypePreservingOp(op)) return false;
  for (mlir::Value operand : op->getOperands()) {
    mlir::Operation* def_op = operand.getDefiningOp();
    if (def_op == nullptr) return false;
    if (def_op->hasTrait<OpTrait::ConstantLike>()) continue;
    if (!IsUnfoldedConstantTransform(def_op)) return false;
  }
  return true;
}

// Returns the op producing the quantized input of a quant.dequantize
// annotation if it is an unfolded transform of a constant, or null otherwise.
static mlir::Operation* GetUnfoldedDequantizeProducer(mlir::Operation* op) {
  llvm::StringRef name;
  if (auto composite_op = dyn_cast<stablehlo::CompositeOp>(op)) {
    name = composite_op.getName();
  } else if (auto custom_call_op = dyn_cast<stablehlo::CustomCallOp>(op)) {
    name = custom_call_op.getCallTargetName();
  } else {
    return nullptr;
  }
  if (name != "quant.dequantize" || op->getNumOperands() == 0) return nullptr;
  mlir::Operation* producer_op =
      op->getOperand(op->getNumOperands() - 1).getDefiningOp();
  if (producer_op && IsUnfoldedConstantTransform(producer_op)) {
    return producer_op;
  }
  return nullptr;
}

static func::FuncOp GetEnclosingFunction(mlir::Operation* op) {
  while (op) {
    // Check if the current operation is a function.
    auto func_op = mlir::dyn_cast<mlir::func::FuncOp>(op);
    if (func_op) {
      return func_op;
    }
    op = op->getParentOp();
  }
  return nullptr;  // Operation is not within a function.
}

/**
 * Replaces a quant.dequantize composite op with a TFLite dequantize op that
 * receives a quantized tensor based on the composite op's attributes.
 */
class RewriteDequantizeCompositeOp
    : public OpRewritePattern<stablehlo::CompositeOp> {
  using OpRewritePattern<stablehlo::CompositeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(stablehlo::CompositeOp composite_op,
                                PatternRewriter& rewriter) const final {
    if (composite_op.getName() != "quant.dequantize") {
      return failure();
    }
    Type output_type = composite_op.getType(0);

    SmallVector<double, 4> scales;
    SmallVector<int64_t, 4> zero_points;
    int num_bits;
    bool is_signed;
    bool is_narrow_range;

    if (failed(FillCompositeParams(composite_op, scales, zero_points, num_bits,
                                   is_signed, is_narrow_range))) {
      return failure();
    }

    auto composite_operand = composite_op.getOperand(0);

    ShapedType output_shaped_type = cast<ShapedType>(output_type);
    Type output_element_type = output_shaped_type.getElementType();

    Type quantized_element_type;
    if (scales.size() == 1) {
      quantized_element_type = GetPerTensorQuantizedTensorType(
          rewriter, scales[0], zero_points[0],
          /*expressed_type=*/output_element_type, num_bits,
          composite_op->getLoc(), is_narrow_range, is_signed);
    } else {
      int32_t quantized_dimension;
      if (auto quantized_dimension_attr = llvm::dyn_cast_or_null<IntegerAttr>(
              composite_op.getCompositeAttributes().get(
                  "quantization_dimension"))) {
        quantized_dimension =
            quantized_dimension_attr.getValue().getSExtValue();
      } else {
        return failure();
      }
      quantized_element_type = GetPerAxisQuantizedTensorType(
          rewriter, scales, zero_points, quantized_dimension,
          /*expressed_type=*/output_element_type, num_bits,
          composite_op->getLoc(), is_narrow_range, is_signed);
    }

    ShapedType input_shaped_type =
        cast<ShapedType>(composite_op.getOperand(0).getType());
    RankedTensorType qtensor_type = RankedTensorType::get(
        input_shaped_type.getShape(), quantized_element_type);

    Value tfl_quantize_input;
    if (mlir::dyn_cast<mlir::BlockArgument>(composite_operand)) {
      // Find the function enclosing this composite op.
      func::FuncOp func_op = GetEnclosingFunction(composite_op);
      if (func_op == nullptr) {
        return failure();
      }

      // Find the operand index of the input of the composite op.
      int arg_idx = -1;
      for (int i = 0; i < func_op.getNumArguments(); ++i) {
        if (func_op.getBody().front().getArgument(i) == composite_operand) {
          arg_idx = i;
          break;
        }
      }
      if (arg_idx == -1) {
        return failure();
      }

      // create a new set of operand types for the function with the type of
      // the operand that feeds the composite op changed.
      SmallVector<Type, 4> new_func_input_types;
      auto func_input_types = func_op.getFunctionType().getInputs();
      for (int i = 0; i < func_input_types.size(); ++i) {
        if (i != arg_idx) {
          new_func_input_types.push_back(func_input_types[i]);
        } else {
          new_func_input_types.push_back(qtensor_type);
        }
      }

      auto new_func_type =
          mlir::FunctionType::get(func_op.getContext(), new_func_input_types,
                                  func_op.getFunctionType().getResults());

      rewriter.startOpModification(func_op);
      // Update the function type.
      func_op.setType(new_func_type);

      // Update the block argument type.
      func_op.getBody().front().getArgument(arg_idx).setType(qtensor_type);
      rewriter.finalizeOpModification(func_op);

      tfl_quantize_input = func_op.getBody().front().getArgument(arg_idx);
    } else {
      // Get the producer of the input to dequantize
      int num_operands = composite_op.getNumOperands();
      Value operand = composite_op.getOperand(num_operands - 1);
      mlir::Operation* producer_op = operand.getDefiningOp();

      // Check if the producer is a constant (arith.constant or
      // stablehlo.constant)
      if (producer_op && producer_op->hasAttr("value")) {
        // We found a constant (Int4/Int8) with ElementsAttr (DenseElementsAttr
        // or DenseResourceElementsAttr).
        // Instead of casting or hacking the constant, we create a valid
        // TFL::QConstOp. This op natively maps "Integer Data" -> "Quantized
        // Type".

        auto value_attr = producer_op->getAttrOfType<ElementsAttr>("value");
        if (!value_attr) {
          return failure();  // Should not happen for tensor constants
        }

        // Create tfl.qconst
        // Arguments: Type (Result), TypeAttr (qtype), ElementsAttr (value)
        auto qconst_op = rewriter.create<TFL::QConstOp>(
            producer_op->getLoc(),
            qtensor_type,                 // The Result Type (!quant.uniform...)
            TypeAttr::get(qtensor_type),  // The "qtype" attribute
            value_attr                    // The reuse of the i4/i8 data
        );

        // Use the output of this new constant
        tfl_quantize_input = qconst_op.getResult();

        // Note: We leave the old constant alone.
        // If it has no other uses, the cleanup pass (DCE) will remove it
        // automatically.

      } else if (producer_op && IsUnfoldedConstantTransform(producer_op)) {
        // Reported after pattern application; see
        // `GetUnfoldedDequantizeProducer`.
        return rewriter.notifyMatchFailure(
            composite_op, "dequantize input is produced by an unfolded op");
      } else if (producer_op) {
        // Fallback for dynamic/non-constant inputs: update the producer's type
        // directly
        rewriter.startOpModification(producer_op);
        for (OpResult result : producer_op->getResults()) {
          if (result == composite_op.getOperand(num_operands - 1)) {
            result.setType(qtensor_type);
            break;
          }
        }
        rewriter.finalizeOpModification(producer_op);

        tfl_quantize_input = operand;
      } else {
        // Should not be reached if IR is valid
        return failure();
      }
    }

    TFL::DequantizeOp tfl_dequantize_op =
        TFL::DequantizeOp::create(rewriter, composite_op.getLoc(), output_type,
                                  /*input=*/tfl_quantize_input);
    rewriter.replaceOp(composite_op, tfl_dequantize_op.getOutput());

    return success();
  }
};

class RewriteFakeQuantCompositeOp
    : public OpRewritePattern<stablehlo::CompositeOp> {
  using OpRewritePattern<stablehlo::CompositeOp>::OpRewritePattern;

 public:
  LogicalResult matchAndRewrite(stablehlo::CompositeOp op,
                                PatternRewriter& rewriter) const final {
    if (op.getName() != "quant.fake_quant") {
      return failure();
    }
    if (IsBlockwiseAnnotation(op)) {
      return LowerBlockwiseFakeQuant(op, rewriter);
    }
    if (IsDrqFakeQuant(op)) {
      return failure();
    }

    SmallVector<double, 4> scales;
    SmallVector<int64_t, 4> zero_points;
    int num_bits;
    bool is_signed;
    bool is_narrow_range;

    if (failed(FillCompositeParams(op, scales, zero_points, num_bits, is_signed,
                                   is_narrow_range))) {
      return rewriter.notifyMatchFailure(op, "Failed to fill composite params");
    }

    // Using the last operand of the composite op as the input of the
    // dequantize op in case it's a dynamic shaped model.
    // TODO - b/422588785: Have proper support for dynamic shaped models.
    int num_operands = op.getNumOperands();
    ShapedType input_shaped_type =
        cast<ShapedType>(op.getOperand(num_operands - 1).getType());
    Type input_element_type = input_shaped_type.getElementType();
    Type quantized_element_type;
    if (scales.size() == 1) {
      quantized_element_type = GetPerTensorQuantizedTensorType(
          rewriter, scales[0], zero_points[0],
          /*expressed_type=*/input_element_type, num_bits, op->getLoc(),
          is_narrow_range, is_signed);
    } else {
      int32_t quantized_dimension;
      if (auto quantized_dimension_attr = llvm::dyn_cast_or_null<IntegerAttr>(
              op.getCompositeAttributes().get("quantization_dimension"))) {
        quantized_dimension =
            quantized_dimension_attr.getValue().getSExtValue();
      } else {
        return rewriter.notifyMatchFailure(
            op,
            "quantization_dimension attribute is missing from the composite.");
      }
      quantized_element_type = GetPerAxisQuantizedTensorType(
          rewriter, scales, zero_points, quantized_dimension,
          /*expressed_type=*/input_element_type, num_bits, op->getLoc(),
          is_narrow_range, is_signed);
    }
    RankedTensorType intermediate_type = RankedTensorType::get(
        input_shaped_type.getShape(), quantized_element_type);
    TFL::QuantizeOp tfl_quantize_op =
        TFL::QuantizeOp::create(rewriter, op.getLoc(), intermediate_type,
                                /*input=*/op.getOperand(num_operands - 1),
                                /*qtype=*/TypeAttr::get(intermediate_type));

    Type output_type = op.getType(0);
    TFL::DequantizeOp tfl_dequantize_op = TFL::DequantizeOp::create(
        rewriter, op.getLoc(), output_type, /*input=*/tfl_quantize_op);

    rewriter.replaceOp(op, tfl_dequantize_op.getOutput());
    return success();
  }
};

// Removes the TF identity-like ops (`tf.PreventGradient` and `tf.Identity`)
// that the TensorFlow export path may leave around the quantization
// annotations. They are matched by name so that this pass does not depend on
// the TensorFlow dialect, which is not loaded when converting StableHLO
// programs from PyTorch or JAX.
class RemoveTFIdentityLikeOp : public RewritePattern {
 public:
  RemoveTFIdentityLikeOp(StringRef op_name, MLIRContext* context)
      : RewritePattern(op_name, /*benefit=*/1, context) {}

  LogicalResult matchAndRewrite(Operation* op,
                                PatternRewriter& rewriter) const final {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1) {
      return failure();
    }
    rewriter.replaceOp(op, op->getOperand(0));
    return success();
  }
};

/**
 * When there is a quantize op at the output, the return op's operand is a
 * quantized tensor. However, the function's return type is still a simple
 * integer. This pattern makes sure the function's signature is updated so that
 * it's return type conforms the operand of its return op.
 */
class UpdateFunctionOutputType : public OpRewritePattern<func::ReturnOp> {
  using OpRewritePattern<func::ReturnOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(func::ReturnOp return_op,
                                PatternRewriter& rewriter) const final {
    func::FuncOp func_op = GetEnclosingFunction(return_op);
    if (func_op == nullptr) {
      return rewriter.notifyMatchFailure(return_op,
                                         "Failed to find enclosing function");
    }

    auto return_op_types = return_op.getOperandTypes();
    auto current_func_type = func_op.getFunctionType();

    // If the function's result types already match the return op's
    // operand types, report failure so the rewriter converges.
    if (current_func_type.getResults() == return_op_types) {
      return failure();
    }

    rewriter.startOpModification(func_op);
    auto new_func_type = mlir::FunctionType::get(
        func_op.getContext(), current_func_type.getInputs(), return_op_types);
    func_op.setFunctionType(new_func_type);
    rewriter.finalizeOpModification(func_op);

    return success();
  }
};

struct LowerQuantAnnotationsPass
    : public impl::LowerQuantAnnotationsPassBase<LowerQuantAnnotationsPass> {
 public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerQuantAnnotationsPass)

  void runOnOperation() override;
};

void LowerQuantAnnotationsPass::runOnOperation() {
  MLIRContext& ctx = getContext();
  auto module = getOperation();

  RewritePatternSet prepare_patterns(&ctx);
  prepare_patterns.add<RemoveTFIdentityLikeOp>("tf.PreventGradient", &ctx);
  prepare_patterns.add<RemoveTFIdentityLikeOp>("tf.Identity", &ctx);

  GreedyRewriteConfig greedy_config;
  greedy_config.enableFolding(true);
  if (failed(applyPatternsGreedily(module, std::move(prepare_patterns),
                                   greedy_config))) {
    module.emitError(
        "Failed to apply lower_quant_annotations prepare patterns.");
    signalPassFailure();
  }

  class RewriteQuantizeCustomCallOp
      : public OpRewritePattern<stablehlo::CustomCallOp> {
    using OpRewritePattern<stablehlo::CustomCallOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(stablehlo::CustomCallOp op,
                                  PatternRewriter& rewriter) const final {
      if (op.getCallTargetName() != "quant.quantize") {
        return failure();
      }

      SmallVector<double, 4> scales;
      SmallVector<int64_t, 4> zero_points;
      int num_bits;
      bool is_signed;
      bool is_narrow_range;

      if (failed(FillCompositeParams(op, scales, zero_points, num_bits,
                                     is_signed, is_narrow_range))) {
        return op.emitError(
            "quantize custom call does not contain the required attributes.");
      }

      ShapedType input_shaped_type =
          cast<ShapedType>(op.getOperand(0).getType());
      Type input_element_type = input_shaped_type.getElementType();

      Type quantized_element_type;
      if (scales.size() == 1) {
        quantized_element_type = GetPerTensorQuantizedTensorType(
            rewriter, scales[0], zero_points[0],
            /*expressed_type=*/input_element_type, num_bits, op->getLoc(),
            is_narrow_range, is_signed);
      } else {
        int32_t quantized_dimension;
        if (auto quantized_dimension_attr = llvm::dyn_cast_or_null<IntegerAttr>(
                op->getAttr("quantization_dimension"))) {
          quantized_dimension =
              quantized_dimension_attr.getValue().getSExtValue();
        } else {
          return op.emitError(
              "quantization_dimension attribute is missing from the custom "
              "call.");
        }
        quantized_element_type = GetPerAxisQuantizedTensorType(
            rewriter, scales, zero_points, quantized_dimension,
            /*expressed_type=*/input_element_type, num_bits, op->getLoc(),
            is_narrow_range, is_signed);
      }

      RankedTensorType output_type = RankedTensorType::get(
          input_shaped_type.getShape(), quantized_element_type);
      TFL::QuantizeOp tfl_quantize_op =
          TFL::QuantizeOp::create(rewriter, op.getLoc(), output_type,
                                  /*input=*/op.getOperand(0),
                                  /*qtype=*/TypeAttr::get(output_type));

      rewriter.replaceOp(op, tfl_quantize_op.getOutput());
      return success();
    }
  };

  class RewriteDequantizeCustomCallOp
      : public OpRewritePattern<stablehlo::CustomCallOp> {
    using OpRewritePattern<stablehlo::CustomCallOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(stablehlo::CustomCallOp custom_call_op,
                                  PatternRewriter& rewriter) const final {
      if (custom_call_op.getCallTargetName() != "quant.dequantize") {
        return failure();
      }
      Type output_type = custom_call_op.getType(0);

      SmallVector<double, 4> scales;
      SmallVector<int64_t, 4> zero_points;
      int num_bits;
      bool is_signed;
      bool is_narrow_range;

      if (failed(FillCompositeParams(custom_call_op, scales, zero_points,
                                     num_bits, is_signed, is_narrow_range))) {
        return failure();
      }

      ShapedType output_shaped_type = cast<ShapedType>(output_type);
      Type output_element_type = output_shaped_type.getElementType();

      Type quantized_element_type;
      if (scales.size() == 1) {
        quantized_element_type = GetPerTensorQuantizedTensorType(
            rewriter, scales[0], zero_points[0],
            /*expressed_type=*/output_element_type, num_bits,
            custom_call_op->getLoc(), is_narrow_range, is_signed);
      } else {
        int32_t quantized_dimension;
        if (auto quantized_dimension_attr = llvm::dyn_cast_or_null<IntegerAttr>(
                custom_call_op->getAttr("quantization_dimension"))) {
          quantized_dimension =
              quantized_dimension_attr.getValue().getSExtValue();
        } else {
          return failure();
        }
        quantized_element_type = GetPerAxisQuantizedTensorType(
            rewriter, scales, zero_points, quantized_dimension,
            /*expressed_type=*/output_element_type, num_bits,
            custom_call_op->getLoc(), is_narrow_range, is_signed);
      }

      ShapedType input_shaped_type =
          cast<ShapedType>(custom_call_op.getOperand(0).getType());
      RankedTensorType qtensor_type = RankedTensorType::get(
          input_shaped_type.getShape(), quantized_element_type);

      auto custom_call_operand = custom_call_op.getOperand(0);

      Value tfl_quantize_input;
      if (mlir::dyn_cast<mlir::BlockArgument>(custom_call_operand)) {
        // Find the function enclosing this custom call op.
        func::FuncOp func_op = GetEnclosingFunction(custom_call_op);
        if (func_op == nullptr) {
          return failure();
        }

        // Find the operand index of the input of the custom call op.
        int arg_idx = -1;
        for (int i = 0; i < func_op.getNumArguments(); ++i) {
          if (func_op.getBody().front().getArgument(i) == custom_call_operand) {
            arg_idx = i;
            break;
          }
        }
        if (arg_idx == -1) {
          return failure();
        }

        // create a new set of operand types for the function with the type of
        // the operand that feeds the custom call op changed.
        SmallVector<Type, 4> new_func_input_types;
        auto func_input_types = func_op.getFunctionType().getInputs();
        for (int i = 0; i < func_input_types.size(); ++i) {
          if (i != arg_idx) {
            new_func_input_types.push_back(func_input_types[i]);
          } else {
            new_func_input_types.push_back(qtensor_type);
          }
        }

        auto new_func_type =
            mlir::FunctionType::get(func_op.getContext(), new_func_input_types,
                                    func_op.getFunctionType().getResults());

        rewriter.startOpModification(func_op);
        // Update the function type.
        func_op.setType(new_func_type);

        // Update the block argument type.
        func_op.getBody().front().getArgument(arg_idx).setType(qtensor_type);
        rewriter.finalizeOpModification(func_op);

        tfl_quantize_input = func_op.getBody().front().getArgument(arg_idx);
      } else {
        // Get the producer of the input to dequantize
        int num_operands = custom_call_op.getNumOperands();
        Value operand = custom_call_op.getOperand(num_operands - 1);
        mlir::Operation* producer_op = operand.getDefiningOp();

        if (producer_op && producer_op->hasAttr("value")) {
          auto value_attr = producer_op->getAttrOfType<ElementsAttr>("value");
          if (!value_attr) {
            return failure();
          }

          auto qconst_op = rewriter.create<TFL::QConstOp>(
              producer_op->getLoc(), qtensor_type, TypeAttr::get(qtensor_type),
              value_attr);

          tfl_quantize_input = qconst_op.getResult();
        } else if (producer_op && IsUnfoldedConstantTransform(producer_op)) {
          // Reported after pattern application; see
          // `GetUnfoldedDequantizeProducer`.
          return rewriter.notifyMatchFailure(
              custom_call_op, "dequantize input is produced by an unfolded op");
        } else if (producer_op) {
          rewriter.startOpModification(producer_op);
          for (OpResult result : producer_op->getResults()) {
            if (result == custom_call_op.getOperand(num_operands - 1)) {
              result.setType(qtensor_type);
              break;
            }
          }
          rewriter.finalizeOpModification(producer_op);

          tfl_quantize_input = operand;
        } else {
          return failure();
        }
      }

      TFL::DequantizeOp tfl_dequantize_op = TFL::DequantizeOp::create(
          rewriter, custom_call_op.getLoc(), output_type,
          /*input=*/tfl_quantize_input);
      rewriter.replaceOp(custom_call_op, tfl_dequantize_op.getOutput());
      return success();
    }
  };

  class RewriteFakeQuantCustomCallOp
      : public OpRewritePattern<stablehlo::CustomCallOp> {
    using OpRewritePattern<stablehlo::CustomCallOp>::OpRewritePattern;

   public:
    LogicalResult matchAndRewrite(stablehlo::CustomCallOp op,
                                  PatternRewriter& rewriter) const final {
      if (op.getCallTargetName() != "quant.fake_quant") {
        return failure();
      }
      if (IsBlockwiseAnnotation(op)) {
        return LowerBlockwiseFakeQuant(op, rewriter);
      }
      if (IsDrqFakeQuant(op)) {
        return failure();
      }

      SmallVector<double, 4> scales;
      SmallVector<int64_t, 4> zero_points;
      int num_bits;
      bool is_signed;
      bool is_narrow_range;

      if (failed(FillCompositeParams(op, scales, zero_points, num_bits,
                                     is_signed, is_narrow_range))) {
        return op.emitError(
            "fake quant custom call does not contain the required attributes.");
      }

      ShapedType input_shaped_type =
          cast<ShapedType>(op.getOperand(0).getType());
      Type input_element_type = input_shaped_type.getElementType();

      Type quantized_element_type;
      if (scales.size() == 1) {
        quantized_element_type = GetPerTensorQuantizedTensorType(
            rewriter, scales[0], zero_points[0],
            /*expressed_type=*/input_element_type, num_bits, op->getLoc(),
            is_narrow_range, is_signed);
      } else {
        int32_t quantized_dimension;
        if (auto quantized_dimension_attr = llvm::dyn_cast_or_null<IntegerAttr>(
                op->getAttr("quantization_dimension"))) {
          quantized_dimension =
              quantized_dimension_attr.getValue().getSExtValue();
        } else {
          return op.emitError(
              "quantization_dimension attribute is missing from the custom "
              "call.");
        }
        quantized_element_type = GetPerAxisQuantizedTensorType(
            rewriter, scales, zero_points, quantized_dimension,
            /*expressed_type=*/input_element_type, num_bits, op->getLoc(),
            is_narrow_range, is_signed);
      }

      RankedTensorType output_type = RankedTensorType::get(
          input_shaped_type.getShape(), quantized_element_type);
      TFL::QuantizeOp tfl_quantize_op =
          TFL::QuantizeOp::create(rewriter, op.getLoc(), output_type,
                                  /*input=*/op.getOperand(0),
                                  /*qtype=*/TypeAttr::get(output_type));

      TFL::DequantizeOp tfl_dequantize_op =
          TFL::DequantizeOp::create(rewriter, op.getLoc(), input_shaped_type,
                                    tfl_quantize_op.getOutput());

      rewriter.replaceOp(op, tfl_dequantize_op.getOutput());
      return success();
    }
  };

  class RewriteBlockwiseDequantizeCustomCallOp
      : public OpRewritePattern<stablehlo::CustomCallOp> {
    using OpRewritePattern<stablehlo::CustomCallOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(stablehlo::CustomCallOp op,
                                  PatternRewriter& rewriter) const final {
      if (op.getCallTargetName() != "quant.blockwise_dequantize") {
        return failure();
      }
      if ((op.getNumOperands() != 2 && op.getNumOperands() != 3) ||
          op.getNumResults() != 1) {
        return rewriter.notifyMatchFailure(
            op, "expected 2 or 3 operands and 1 result");
      }
      SmallVector<int64_t> block_shape_vals;
      if (auto arr = op->getAttrOfType<ArrayAttr>("block_shape")) {
        block_shape_vals.reserve(arr.size());
        for (Attribute elem : arr) {
          auto int_attr = mlir::dyn_cast<IntegerAttr>(elem);
          if (!int_attr) {
            return rewriter.notifyMatchFailure(
                op, "block_shape ArrayAttr must contain only integer elements");
          }
          block_shape_vals.push_back(int_attr.getInt());
        }
      } else if (auto dense_shape =
                     op->getAttrOfType<DenseI64ArrayAttr>("block_shape")) {
        block_shape_vals.assign(dense_shape.asArrayRef().begin(),
                                dense_shape.asArrayRef().end());
      } else if (auto dense_int =
                     op->getAttrOfType<DenseIntElementsAttr>("block_shape")) {
        for (const llvm::APInt& v : dense_int.getValues<llvm::APInt>()) {
          block_shape_vals.push_back(v.getSExtValue());
        }
      } else {
        return rewriter.notifyMatchFailure(
            op, "missing or unsupported block_shape attribute");
      }
      ArrayAttr block_shape = rewriter.getI64ArrayAttr(block_shape_vals);
      auto symmetric = op->getAttrOfType<BoolAttr>("symmetric");
      Value zero_points =
          op.getNumOperands() == 3
              ? op.getOperand(2)
              : rewriter
                    .create<TFL::NoValueOp>(op.getLoc(), rewriter.getNoneType(),
                                            rewriter.getUnitAttr())
                    .getResult();
      auto bw_deq = rewriter.create<TFL::BlockwiseDequantizeOp>(
          op.getLoc(), op.getType(0), op.getOperand(0), op.getOperand(1),
          zero_points, block_shape,
          symmetric ? symmetric
                    : rewriter.getBoolAttr(op.getNumOperands() == 2));
      rewriter.replaceOp(op, bw_deq.getOutput());
      return success();
    }
  };

  RewritePatternSet patterns(&ctx);
  patterns.add<RewriteQuantizeCompositeOp, RewriteDequantizeCompositeOp,
               RewriteFakeQuantCompositeOp, RewriteQuantizeCustomCallOp,
               RewriteDequantizeCustomCallOp,
               RewriteBlockwiseDequantizeCustomCallOp,
               RewriteFakeQuantCustomCallOp>(&ctx);

  if (failed(
          applyPatternsGreedily(module, std::move(patterns), greedy_config))) {
    getOperation().emitError("Composite lowering pass failed.");
    signalPassFailure();
  }

  // A quant.dequantize whose input comes from an op that only moves elements
  // around (e.g. a transpose of an integer weight) can only be lowered once
  // that op is folded into a constant. Fail with a clear message rather than
  // leaving it for later passes, which would report an unrelated error.
  bool has_unfolded_dequantize_input = false;
  module.walk([&](mlir::Operation* op) {
    if (mlir::Operation* producer_op = GetUnfoldedDequantizeProducer(op)) {
      op->emitError()
          << "the input of quant.dequantize must be a constant, but it is "
             "produced by '"
          << producer_op->getName() << "' with operand type "
          << producer_op->getOperand(0).getType()
          << ", which was not folded into a constant";
      has_unfolded_dequantize_input = true;
    }
  });
  if (has_unfolded_dequantize_input) {
    signalPassFailure();
    return;
  }

  RewritePatternSet cleanup_patterns(&ctx);
  cleanup_patterns.add<UpdateFunctionOutputType>(&ctx);

  // TODO(b/393642164) Somehow the following is returning failure even though
  // it is updating the function signature correctly. Investigate why failure is
  // returned and then add error-handling.
  (void)applyPatternsGreedily(module, std::move(cleanup_patterns),
                              greedy_config);
}
}  // namespace
std::unique_ptr<OperationPass<ModuleOp>> CreateLowerQuantAnnotationsPass() {
  return std::make_unique<LowerQuantAnnotationsPass>();
}
}  // namespace TFL
}  // namespace mlir
