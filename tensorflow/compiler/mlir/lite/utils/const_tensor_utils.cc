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

#include "tensorflow/compiler/mlir/lite/utils/const_tensor_utils.h"

#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "Eigen/Core"  // from @eigen_archive
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"  // from @llvm-project
#include "mlir/IR/Builders.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributeInterfaces.h"  // from @llvm-project
#include "mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/IR/Diagnostics.h"  // from @llvm-project
#include "mlir/IR/TypeUtilities.h"  // from @llvm-project
#include "mlir/Support/LLVM.h"  // from @llvm-project
#include "tensorflow/compiler/mlir/lite/ir/tfl_ops.h"
#include "tensorflow/compiler/mlir/lite/schema/schema_generated.h"
#include "tensorflow/compiler/mlir/lite/utils/convert_type.h"
#include "tensorflow/compiler/mlir/lite/utils/low_bit_utils.h"
#include "tensorflow/compiler/mlir/lite/utils/shape_and_size_utils.h"
#include "tensorflow/compiler/mlir/lite/utils/string_utils.h"
#include "tensorflow/compiler/mlir/lite/utils/tf_convert_type.h"
#include "tensorflow/compiler/mlir/tensorflow/ir/tf_types.h"
#include "xla/tsl/platform/statusor.h"
#include "tensorflow/core/framework/tensor.pb.h"
#include "tensorflow/core/framework/tensor_shape.pb.h"

namespace mlir {
namespace TFL {
namespace {

using ::absl::StatusOr;
using ::mlir::Builder;
using ::mlir::quant::QuantizedType;
using ::tflite::TensorT;

// The buffers in TFLite flatbuffers have their contents stored as a vector of
// bytes that represent host endianness values.
// The read_size parameter is present to allow reading both float16 and float32
// without a case split.
template <typename T>
llvm::SmallVector<mlir::APInt> ReadAsHostEndian(llvm::ArrayRef<uint8_t> bytes) {
  llvm::SmallVector<mlir::APInt> ret;
  size_t read_size = sizeof(T);
  size_t bytes_len = bytes.size();
  assert(bytes_len % read_size == 0);

  size_t elem_count = bytes_len / read_size;
  ret.reserve(elem_count);

  const char* data_ptr = reinterpret_cast<const char*>(bytes.data());
  for (size_t i = 0; i < elem_count; i++) {
    T val = llvm::support::endian::readNext<T, llvm::endianness::native,
                                            llvm::support::unaligned>(data_ptr);
    ret.push_back(mlir::APInt(sizeof(T) * 8, val));
  }
  return ret;
}

// If the values in the buffer can be clamped to a bitwidth, truncate
// and return the new clamped integer width.
void truncateLimitedIntegerAPInt(llvm::SmallVector<mlir::APInt>& values) {
  mlir::APInt min = values[0];
  mlir::APInt max = values[0];
  for (mlir::APInt& val : values) {
    min = llvm::APIntOps::smin(val, min);
    max = llvm::APIntOps::smax(val, max);
  }

  for (int64_t bw = 8; bw < min.getBitWidth(); bw += bw) {
    mlir::APInt limitMin =
        mlir::APInt::getSignedMinValue(bw).sext(min.getBitWidth());
    mlir::APInt limitMax =
        mlir::APInt::getSignedMaxValue(bw).sext(min.getBitWidth());

    // Skips to the next bitwidth if the min and max values are out of the range
    // for the current bitwidth.
    if (min.sle(limitMin) || max.sle(limitMin) || min.sge(limitMax) ||
        max.sge(limitMax)) {
      continue;
    }

    for (mlir::APInt& val : values) {
      val = val.trunc(bw);
    }
    break;
  }
}

absl::Status ValidateTFLiteShape(llvm::ArrayRef<int32_t> shape) {
  for (size_t dim = 0; dim < shape.size(); ++dim) {
    if (shape[dim] < kTFLiteDynamicSize) {
      return absl::InvalidArgumentError(
          absl::StrCat("Tensor shape dimension must be >= ", kTFLiteDynamicSize,
                       ", got ", shape[dim], " at axis ", dim, "."));
    }
  }
  return absl::OkStatus();
}

bool IsSupportedBlockwiseParamType(tflite::TensorType type) {
  switch (type) {
    case tflite::TensorType_FLOAT16:
    case tflite::TensorType_BFLOAT16:
    case tflite::TensorType_FLOAT32:
    case tflite::TensorType_FLOAT64:
    case tflite::TensorType_FLOAT8_E4M3FN:
    case tflite::TensorType_FLOAT8_E5M2:
    case tflite::TensorType_INT2:
    case tflite::TensorType_INT4:
    case tflite::TensorType_UINT4:
    case tflite::TensorType_INT8:
    case tflite::TensorType_UINT8:
    case tflite::TensorType_INT16:
    case tflite::TensorType_UINT16:
    case tflite::TensorType_INT32:
    case tflite::TensorType_UINT32:
    case tflite::TensorType_INT64:
    case tflite::TensorType_UINT64:
      return true;
    default:
      return false;
  }
}

// Returns a non-null pointer to `tensor`'s `BlockwiseQuantizationT` details,
// which remains valid for the lifetime of `tensor`.
//
// Returns `InvalidArgumentError` if `tensor` does not have blockwise
// quantization or if its blockwise quantization details payload is null.
StatusOr<const tflite::BlockwiseQuantizationT*> GetBlockwiseQuantizationDetails(
    const TensorT& tensor) {
  if (!HasBlockwiseQuantization(tensor)) {
    return absl::InvalidArgumentError("Tensor is not blockwise quantized.");
  }
  const tflite::BlockwiseQuantizationT* blockwise =
      tensor.quantization->details.AsBlockwiseQuantization();
  if (blockwise == nullptr) {
    return absl::InvalidArgumentError(
        "Blockwise quantization details are missing.");
  }
  return blockwise;
}

// N-D block grid layout for legacy V1 last-axis blocking
// (`[1, ..., 1, block_size]`).
struct LastAxisBlockGrid {
  // Per-axis block counts: equals `tensor_shape` on leading axes and
  // `ceil(tensor_shape.back() / block_size)` on the last axis.
  llvm::SmallVector<int64_t> grid_shape;
  // Total number of blocks in the grid (product of `grid_shape` dimensions).
  uint64_t flat_num_blocks = 0;
};

// Computes the N-D block grid shape and total block count for legacy V1
// last-axis blocking (`[1, ..., 1, block_size]`).
//
// Requires `block_size > 0`. On success, `grid_shape` equals `tensor_shape` on
// all leading axes and `ceil(tensor_shape.back() / block_size)` on the last
// axis, and `flat_num_blocks` holds the product of `grid_shape` (empty with
// `flat_num_blocks == 1` when `tensor_shape` is empty).
//
// Returns `InvalidArgumentError` if any dimension in `tensor_shape` is
// non-positive (including dynamic dimensions) or if the total block count
// overflows `uint64_t`.
StatusOr<LastAxisBlockGrid> ComputeLastAxisBlockGridShape(
    llvm::ArrayRef<int64_t> tensor_shape, int64_t block_size) {
  LastAxisBlockGrid result;
  result.grid_shape.reserve(tensor_shape.size());
  uint64_t flat_num_blocks = 1;
  for (size_t dim = 0; dim < tensor_shape.size(); ++dim) {
    const int64_t tensor_dim = tensor_shape[dim];
    if (tensor_dim <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Blockwise quantization requires positive tensor dimensions when "
          "deriving block_shape, got tensor dim ",
          tensor_dim, " at axis ", dim, "."));
    }
    const uint64_t grid_dim =
        (dim + 1 == tensor_shape.size())
            ? llvm::divideCeil(static_cast<uint64_t>(tensor_dim),
                               static_cast<uint64_t>(block_size))
            : static_cast<uint64_t>(tensor_dim);
    bool overflowed = false;
    flat_num_blocks =
        llvm::SaturatingMultiply(flat_num_blocks, grid_dim, &overflowed);
    if (overflowed) {
      return absl::InvalidArgumentError(
          "Blockwise quantization block grid size overflows uint64.");
    }
    result.grid_shape.push_back(static_cast<int64_t>(grid_dim));
  }
  result.flat_num_blocks = flat_num_blocks;
  return result;
}

// Derives an N-D `block_shape` (a rank-sized vector of 1s with `block_size` on
// one blocked axis) from legacy V1 `block_size` quantization metadata.
//
// Supports two `scales_shape` layouts:
// - Flattened 1D last-axis scales (`tensor_shape.size() > 1` and
//   `scales_shape.size() == 1`): validates that `scales_shape[0]` equals the
//   last-axis block grid count and returns `[1, ..., 1, block_size]`.
// - Rank-matched N-D scales (`scales_shape.size() == tensor_shape.size()`):
//   infers the single axis whose scales dimension matches
//   `ceil(tensor_dim / block_size)`. When multiple axes could be blocked (for
//   example, unit dimensions when `block_size > 1`), prefers the innermost
//   candidate axis other than `raw_quantized_dimension` (normalized by adding
//   rank when negative).
//
// Returns `InvalidArgumentError` if `block_size <= 0`, `tensor_shape` is
// empty, any dimension in `tensor_shape` or `scales_shape` is non-positive,
// the block count overflows `uint64_t`, `scales_shape` has an incompatible
// rank or dimensions, no axis matches `block_size`, or more than one axis
// requires blocking.
StatusOr<llvm::SmallVector<int64_t>> ResolveLegacyV1BlockwiseShape(
    int64_t block_size, int32_t raw_quantized_dimension,
    llvm::ArrayRef<int64_t> tensor_shape,
    llvm::ArrayRef<int64_t> scales_shape) {
  if (block_size <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Blockwise quantization requires a non-empty block_shape or a positive "
        "block_size, got block_size = ",
        block_size, "."));
  }

  const size_t rank = tensor_shape.size();
  if (rank == 0) {
    return absl::InvalidArgumentError(
        "Blockwise quantization with block_size requires a ranked tensor with "
        "at least one dimension.");
  }

  if (rank > 1 && scales_shape.size() == 1) {
    if (scales_shape[0] <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Blockwise quantization requires positive tensor and scales "
          "dimensions when deriving block_shape, got scales dim ",
          scales_shape[0], " at axis 0."));
    }
    TF_ASSIGN_OR_RETURN(LastAxisBlockGrid grid, ComputeLastAxisBlockGridShape(
                                                    tensor_shape, block_size));
    if (static_cast<uint64_t>(scales_shape[0]) != grid.flat_num_blocks) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Blockwise quantization flattened 1D scales length (",
          scales_shape[0], ") does not match expected block count (",
          grid.flat_num_blocks, ") for block_size ", block_size, "."));
    }
    llvm::SmallVector<int64_t> block_shape(rank, 1);
    block_shape.back() = block_size;
    return block_shape;
  }

  if (scales_shape.size() != rank) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Blockwise quantization scales rank (", scales_shape.size(),
        ") must match tensor rank (", rank, ") when deriving block_shape."));
  }

  llvm::SmallVector<size_t> must_be_blocked;
  llvm::SmallVector<size_t> can_be_blocked;
  for (size_t dim = 0; dim < rank; ++dim) {
    const int64_t tensor_dim = tensor_shape[dim];
    const int64_t scales_dim = scales_shape[dim];
    if (tensor_dim <= 0 || scales_dim <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Blockwise quantization requires positive tensor and scales "
          "dimensions when deriving block_shape, got tensor dim ",
          tensor_dim, " and scales dim ", scales_dim, " at axis ", dim, "."));
    }
    const int64_t expected_blocks = llvm::divideCeil(
        static_cast<uint64_t>(tensor_dim), static_cast<uint64_t>(block_size));
    const bool matches_unblocked = (scales_dim == tensor_dim);
    const bool matches_blocked = (scales_dim == expected_blocks);
    if (!matches_unblocked && !matches_blocked) {
      return absl::InvalidArgumentError(
          absl::StrCat("Blockwise quantization scales dimension ", scales_dim,
                       " at axis ", dim, " does not match tensor dimension ",
                       tensor_dim, " or expected block count ", expected_blocks,
                       " for block_size ", block_size, "."));
    }
    if (matches_blocked) {
      can_be_blocked.push_back(dim);
      if (!matches_unblocked) {
        must_be_blocked.push_back(dim);
      }
    }
  }

  if (must_be_blocked.size() > 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Blockwise quantization with block_size ", block_size,
        " can only block one dimension, but ", must_be_blocked.size(),
        " dimensions differ from tensor shape."));
  }

  llvm::SmallVector<int64_t> block_shape(rank, 1);
  if (must_be_blocked.size() == 1) {
    block_shape[must_be_blocked[0]] = block_size;
    return block_shape;
  }

  if (can_be_blocked.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Blockwise quantization scales shape has no dimension matching "
        "block_size ",
        block_size, "."));
  }

  if (can_be_blocked.size() == 1 || block_size == 1) {
    block_shape[can_be_blocked.back()] = block_size;
    return block_shape;
  }

  // Multiple unit dimensions satisfy both unblocked and blocked constraints
  // (e.g. tensor [1, 1] with scales [1, 1]). Prefer the innermost candidate
  // axis that is not the channel `quantized_dimension` (matching TFLite V1's
  // last-dimension blocking convention when `quantized_dimension == 0`).
  int64_t quantized_dim = raw_quantized_dimension;
  if (quantized_dim < 0) {
    quantized_dim += static_cast<int64_t>(rank);
  }
  size_t blocked_dim = can_be_blocked.back();
  for (auto it = can_be_blocked.rbegin(); it != can_be_blocked.rend(); ++it) {
    if (static_cast<int64_t>(*it) != quantized_dim) {
      blocked_dim = *it;
      break;
    }
  }
  block_shape[blocked_dim] = block_size;
  return block_shape;
}

}  // namespace

bool IsQuantized(const TensorT& tensor) {
  return (tensor.quantization != nullptr) &&
         !tensor.quantization->zero_point.empty();
}

// Returns the correct type for a quantized tensor.
// We have a special case for constants since they have a higher minimum value.
StatusOr<QuantizedType> GetQuantizedType(const TensorT& tensor, Builder builder,
                                         bool is_constant,
                                         mlir::Type storage_type) {
  tflite::QuantizationParametersT& quant_params = *tensor.quantization;
  if (quant_params.details.AsCustomQuantization()) {
    return absl::UnimplementedError("Cannot handle experimental quantization");
  }

  bool is_signed = true;
  if (tensor.type == tflite::TensorType_UINT8) {
    is_signed = false;
    storage_type = mlir::IntegerType::get(builder.getContext(), 8);
  } else if (tensor.type == tflite::TensorType_UINT4) {
    is_signed = false;
    storage_type = mlir::IntegerType::get(builder.getContext(), 4);
  }

  if (!storage_type) {
    const mlir::Type raw_elem_type =
        ConvertElementTypeToTfType(tensor.type, builder);
    if (!mlir::isa<mlir::IntegerType>(raw_elem_type)) {
      return absl::InvalidArgumentError(
          "Quantized tensors must be stored as integers");
    }
    storage_type = mlir::cast<mlir::IntegerType>(raw_elem_type);
  }

  // TFlite uses narrow-range [u]int8 for constant buffers of quantized weights.
  // Since we don't know which ones are weights, we represent this optimization
  // as a change in the storage bounds for the type for all constants of this
  // type.
  const int bitwidth = storage_type.getIntOrFloatBitWidth();
  const bool is_weight_buffer = is_constant && (bitwidth == 8);

  int64_t storage_min =
      QuantizedType::getDefaultMinimumForInteger(is_signed, bitwidth) +
      static_cast<int>(is_weight_buffer);
  int64_t storage_max =
      QuantizedType::getDefaultMaximumForInteger(is_signed, bitwidth);
  uint32_t flags =
      is_signed ? mlir::quant::QuantizationFlags::FlagValue::Signed : 0;

  // Zero scales we make the minimum fp value, this is because some flatbuffers
  // contain zero scale for zero values.
  llvm::SmallVector<double> scales;
  for (float scale : quant_params.scale) {
    if (scale == 0) {
      scales.push_back(std::numeric_limits<float>::min());
      continue;
    }
    scales.push_back(scale);
  }

  // Scale size can't be zero as it is checked before.
  if (quant_params.scale.size() != 1) {
    return mlir::quant::UniformQuantizedPerAxisType::get(
        flags, storage_type, builder.getF32Type(), scales,
        quant_params.zero_point, quant_params.quantized_dimension, storage_min,
        storage_max);
  }
  return mlir::quant::UniformQuantizedType::get(
      flags, storage_type, builder.getF32Type(), scales[0],
      quant_params.zero_point.at(0), storage_min, storage_max);
}

StatusOr<QuantizedType> GetCalibratedQuantizedType(const TensorT& tensor,
                                                   Builder builder) {
  if (tensor.quantization == nullptr) {
    return absl::InvalidArgumentError("The tensor is not quantized.");
  }
  mlir::Type raw_elem_type = ConvertElementTypeToTfType(tensor.type, builder);
  float min = tensor.quantization->min[0];
  float max = tensor.quantization->max[0];
  return mlir::quant::CalibratedQuantizedType::get(raw_elem_type, min, max);
}

StatusOr<mlir::TensorType> GetTensorType(const TensorT& tensor, Builder builder,
                                         bool is_constant, bool is_intermediate,
                                         bool get_storage) {
  mlir::Type elem_type = ConvertElementTypeToTfType(tensor.type, builder);
  if (tensor.type == tflite::TensorType_VARIANT) {
    llvm::SmallVector<mlir::TensorType> tensor_types;
    if (tensor.variant_tensors.size() > 1) {
      return absl::InvalidArgumentError(
          "Have more than one nested type in `variant_tensors`.");
    }
    for (const auto& nested_tensor : tensor.variant_tensors) {
      if (nested_tensor == nullptr) {
        return absl::InvalidArgumentError(
            "Null nested tensor in `variant_tensors`.");
      }
      mlir::Type nested_elem_type =
          ConvertElementTypeToTfType(nested_tensor->type, builder);
      if (nested_tensor->has_rank) {
        if (absl::Status status = ValidateTFLiteShape(nested_tensor->shape);
            !status.ok()) {
          return status;
        }
        llvm::SmallVector<int64_t> shape(nested_tensor->shape.begin(),
                                         nested_tensor->shape.end());
        tensor_types.push_back(
            mlir::TFL::GetTypeFromTFLiteShape(shape, nested_elem_type));
      } else {
        tensor_types.push_back(UnrankedTensorType::get(nested_elem_type));
      }
    }
    elem_type = mlir::TF::VariantType::get(tensor_types, builder.getContext());
  }
  if (HasBlockwiseQuantization(tensor)) {
    if (!get_storage) {
      return absl::InvalidArgumentError(
          "Blockwise quantized tensor requires subgraph context to resolve "
          "its quantization parameters.");
    }
  } else if (IsQuantized(tensor) && !get_storage) {
    TF_ASSIGN_OR_RETURN(elem_type,
                        GetQuantizedType(tensor, builder, is_constant));
  } else if (IsQuantized(tensor) && get_storage) {
    // If the type is quantized we strip the signedness from the storage type.
    elem_type = mlir::IntegerType::get(elem_type.getContext(),
                                       elem_type.getIntOrFloatBitWidth());
  }

  // Intermediate tensors with calibration value (but not scale and zero points)
  // should return calibrated quantized type.
  if (is_intermediate && tensor.quantization != nullptr &&
      !IsQuantized(tensor) && !HasBlockwiseQuantization(tensor)) {
    TF_ASSIGN_OR_RETURN(elem_type, GetCalibratedQuantizedType(tensor, builder));
  }

  if (tensor.shape.empty() && (is_constant || tensor.has_rank)) {
    return RankedTensorType::get({}, elem_type);
  }

  if (!tensor.shape_signature.empty()) {
    if (absl::Status status = ValidateTFLiteShape(tensor.shape_signature);
        !status.ok()) {
      return status;
    }
    llvm::SmallVector<int64_t, 4> shape(tensor.shape_signature.begin(),
                                        tensor.shape_signature.end());
    return mlir::TFL::GetTypeFromTFLiteShape(shape, elem_type);
  }

  if (!tensor.shape.empty()) {
    if (absl::Status status = ValidateTFLiteShape(tensor.shape); !status.ok()) {
      return status;
    }
    llvm::SmallVector<int64_t, 4> shape(tensor.shape.begin(),
                                        tensor.shape.end());
    return mlir::TFL::GetTypeFromTFLiteShape(shape, elem_type);
  }

  return UnrankedTensorType::get(elem_type);
}

bool HasBlockwiseQuantization(const TensorT& tensor) {
  return tensor.quantization != nullptr &&
         tensor.quantization->details.type ==
             tflite::QuantizationDetails_BlockwiseQuantization;
}

StatusOr<size_t> GetCheckedTensorSizeInBytes(
    mlir::RankedTensorType tensor_type) {
  const mlir::Type elem_type = tensor_type.getElementType();
  if (!mlir::isa<mlir::FloatType, mlir::IntegerType>(elem_type)) {
    return absl::InvalidArgumentError(
        "Checked tensor size requires an integer or floating-point element "
        "type.");
  }
  if (!tensor_type.hasStaticShape()) {
    return absl::InvalidArgumentError(
        "Checked tensor size requires a statically shaped tensor.");
  }
  std::optional<int64_t> num_elements_opt =
      mlir::ShapedType::tryGetNumElements(tensor_type.getShape());
  if (!num_elements_opt.has_value()) {
    return absl::InvalidArgumentError("Tensor element count overflows int64.");
  }
  const uint64_t num_elements = static_cast<uint64_t>(*num_elements_opt);
  uint64_t expected_bytes = 0;
  if (elem_type.isInteger(1)) {
    expected_bytes = num_elements;
  } else {
    const uint64_t bit_width = elem_type.getIntOrFloatBitWidth();
    bool overflowed = false;
    const uint64_t total_bits =
        llvm::SaturatingMultiply(num_elements, bit_width, &overflowed);
    if (overflowed) {
      return absl::InvalidArgumentError("Tensor bit size overflows uint64.");
    }
    expected_bytes = llvm::divideCeil(total_bits, uint64_t{CHAR_BIT});
  }
  if (expected_bytes > std::numeric_limits<size_t>::max()) {
    return absl::InvalidArgumentError("Tensor byte size overflows size_t.");
  }
  return static_cast<size_t>(expected_bytes);
}

StatusOr<llvm::SmallVector<int64_t>> ResolveBlockwiseShape(
    const TensorT& tensor, llvm::ArrayRef<int64_t> tensor_shape,
    llvm::ArrayRef<int64_t> scales_shape) {
  TF_ASSIGN_OR_RETURN(const tflite::BlockwiseQuantizationT* blockwise,
                      GetBlockwiseQuantizationDetails(tensor));

  if (!blockwise->block_shape.empty()) {
    if (blockwise->block_shape.size() != tensor_shape.size()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Blockwise quantization block_shape rank (",
          blockwise->block_shape.size(), ") must match tensor rank (",
          tensor_shape.size(), ")."));
    }
    if (blockwise->block_shape.size() != scales_shape.size()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Blockwise quantization block_shape rank (",
          blockwise->block_shape.size(), ") must match scales rank (",
          scales_shape.size(), ")."));
    }
    llvm::SmallVector<int64_t> block_shape;
    block_shape.reserve(blockwise->block_shape.size());
    for (size_t dim = 0; dim < blockwise->block_shape.size(); ++dim) {
      const int64_t tensor_dim = tensor_shape[dim];
      if (tensor_dim < 0 && !mlir::ShapedType::isDynamic(tensor_dim)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Blockwise quantization tensor dimension must be non-negative or "
            "ShapedType::kDynamic, got ",
            tensor_dim, " at axis ", dim, "."));
      }
      const int64_t block_dim = blockwise->block_shape[dim];
      if (block_dim <= 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Blockwise quantization block_shape must be positive, got ",
            block_dim, " at axis ", dim, "."));
      }
      block_shape.push_back(block_dim);
    }
    return block_shape;
  }

  return ResolveLegacyV1BlockwiseShape(blockwise->block_size,
                                       tensor.quantization->quantized_dimension,
                                       tensor_shape, scales_shape);
}

StatusOr<mlir::Type> GetBlockwiseQuantizedType(
    const TensorT& tensor, llvm::ArrayRef<int64_t> tensor_shape,
    Builder builder, mlir::Type storage_type,
    const std::vector<std::unique_ptr<TensorT>>& subgraph_tensors,
    TensorBufferResolver get_tensor_buffer) {
  TF_ASSIGN_OR_RETURN(const tflite::BlockwiseQuantizationT* blockwise,
                      GetBlockwiseQuantizationDetails(tensor));

  // Reads the constant tensor at `index` holding quantization parameters.
  auto read_params = [&](int32_t index,
                         absl::string_view name) -> StatusOr<ElementsAttr> {
    if (index < 0 || static_cast<size_t>(index) >= subgraph_tensors.size() ||
        subgraph_tensors[index] == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Blockwise quantization refers to an invalid ", name,
                       " tensor index ", index, "."));
    }
    const TensorT& params_tensor = *subgraph_tensors[index];
    if (params_tensor.sparsity != nullptr) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Blockwise quantization ", name, " tensor cannot be sparse."));
    }
    if (params_tensor.is_variable) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Blockwise quantization ", name, " tensor cannot be a variable."));
    }
    if (const auto* quant = params_tensor.quantization.get();
        quant != nullptr &&
        (!quant->scale.empty() || !quant->zero_point.empty() ||
         quant->details.type != tflite::QuantizationDetails_NONE)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Blockwise quantization ", name, " tensor cannot be quantized."));
    }
    // Allowlist numeric non-bool FlatBuffer element types handled by
    // ConvertElementType before calling GetTensorType so TF-dialect types
    // (without TensorFlowDialect loaded), booleans, complex types, and
    // out-of-range enum bytes all fail with InvalidArgumentError.
    if (!IsSupportedBlockwiseParamType(params_tensor.type)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Blockwise quantization ", name, " have an unsupported type."));
    }
    TF_ASSIGN_OR_RETURN(mlir::TensorType type,
                        GetTensorType(params_tensor, builder,
                                      /*is_constant=*/true));
    auto ranked_type = mlir::dyn_cast<RankedTensorType>(type);
    if (!ranked_type || !ranked_type.hasStaticShape()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Blockwise quantization ", name, " must be statically shaped."));
    }
    TF_ASSIGN_OR_RETURN(llvm::ArrayRef<uint8_t> data, get_tensor_buffer(index));
    TF_ASSIGN_OR_RETURN(size_t expected_bytes,
                        GetCheckedTensorSizeInBytes(ranked_type));
    if (data.size() != expected_bytes) {
      return absl::InvalidArgumentError(
          absl::StrCat("Blockwise quantization ", name, " buffer size (",
                       data.size(), " bytes) does not match expected size (",
                       expected_bytes, " bytes)."));
    }
    if (mlir::isa<mlir::FloatType>(ranked_type.getElementType())) {
      return ConvertFloatBuffer(ranked_type, data);
    }
    return ConvertIntBuffer(ranked_type, data);
  };

  TF_ASSIGN_OR_RETURN(ElementsAttr scales,
                      read_params(blockwise->scales, "scales"));
  ElementsAttr zero_points;
  if (blockwise->zero_points < -1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Blockwise quantization refers to an invalid zero points tensor index ",
        blockwise->zero_points, "."));
  }
  // -1 means that the zero point is 0 everywhere.
  if (blockwise->zero_points >= 0) {
    TF_ASSIGN_OR_RETURN(zero_points,
                        read_params(blockwise->zero_points, "zero points"));
  }

  const llvm::ArrayRef<int64_t> scales_shape =
      scales.getShapedType().getShape();
  TF_ASSIGN_OR_RETURN(
      llvm::SmallVector<int64_t> block_shape,
      ResolveBlockwiseShape(tensor, tensor_shape, scales_shape));
  if (blockwise->block_shape.empty() && tensor_shape.size() > 1 &&
      scales_shape.size() == 1) {
    TF_ASSIGN_OR_RETURN(
        LastAxisBlockGrid grid,
        ComputeLastAxisBlockGridShape(tensor_shape, blockwise->block_size));
    auto scales_type = mlir::cast<RankedTensorType>(scales.getType());
    scales = mlir::cast<DenseElementsAttr>(scales).reshape(
        scales_type.clone(grid.grid_shape));
    if (zero_points) {
      auto zp_type = mlir::cast<RankedTensorType>(zero_points.getType());
      const llvm::ArrayRef<int64_t> zp_shape = zp_type.getShape();
      if (zp_shape.size() == 1) {
        const uint64_t zp_len = static_cast<uint64_t>(zp_shape[0]);
        if (zp_len == grid.flat_num_blocks) {
          zero_points = mlir::cast<DenseElementsAttr>(zero_points)
                            .reshape(zp_type.clone(grid.grid_shape));
        } else if (zp_len == 1) {
          llvm::SmallVector<int64_t> unit_shape(tensor_shape.size(), 1);
          zero_points = mlir::cast<DenseElementsAttr>(zero_points)
                            .reshape(zp_type.clone(unit_shape));
        }
      }
    }
  }
  auto emit_error = [&] { return mlir::emitError(builder.getUnknownLoc()); };
  auto type = BlockwiseQuantType::getChecked(emit_error, builder.getContext(),
                                             storage_type, builder.getF32Type(),
                                             block_shape, scales, zero_points);
  if (!type) {
    return absl::InvalidArgumentError(
        "Invalid blockwise quantization parameters.");
  }
  if (mlir::failed(type.verifyForShape(emit_error, tensor_shape))) {
    return absl::InvalidArgumentError(
        "Blockwise quantization parameters do not match the tensor shape.");
  }
  return type;
}

mlir::ElementsAttr GetSplat(RankedTensorType type, int unique_index,
                            Builder builder) {
  mlir::Type element_ty = getElementTypeOrSelf(type);

  if (element_ty.isSignlessInteger())
    return DenseElementsAttr::get(
        type, builder.getIntegerAttr(element_ty, unique_index));

  if (mlir::isa<mlir::FloatType>(element_ty))
    return DenseElementsAttr::get(
        type, builder.getFloatAttr(element_ty, unique_index));

  if (auto qtype = mlir::dyn_cast<QuantizedType>(element_ty)) {
    mlir::RankedTensorType new_type = mlir::TFL::GetTypeFromTFLiteShape(
        type.getShape(), qtype.getStorageType());
    return DenseElementsAttr::get(
        new_type, builder.getIntegerAttr(qtype.getStorageType(), unique_index));
  }
  llvm_unreachable("unhandled element type");
}

StatusOr<mlir::ElementsAttr> ConvertIntBuffer(
    mlir::RankedTensorType shaped_type, const std::vector<uint8_t>& buffer,
    bool truncate) {
  mlir::Type elem_type = shaped_type.getElementType();
  unsigned bit_width;
  bool is_signed;
  if (auto itype = mlir::dyn_cast<mlir::IntegerType>(elem_type)) {
    bit_width = itype.getWidth();
    is_signed = !itype.isUnsigned();
  } else if (auto qtype =
                 mlir::dyn_cast<mlir::quant::QuantizedType>(elem_type)) {
    bit_width = qtype.getStorageTypeIntegralWidth();
    is_signed = qtype.isSigned();
    shaped_type = mlir::TFL::GetTypeFromTFLiteShape(shaped_type.getShape(),
                                                    qtype.getStorageType());
  } else {
    return absl::InvalidArgumentError("unsupported integer constant type");
  }

  llvm::SmallVector<mlir::APInt> values;
  switch (bit_width) {
    case 1: {
      // vector<bool> doesn't convert to an ArrayRef
      llvm::SmallVector<bool, 8> boolValues;
      boolValues.reserve(buffer.size());
      for (auto b : buffer) {
        boolValues.emplace_back(b != 0);
      }
      return mlir::ElementsAttr(
          DenseElementsAttr::get(shaped_type, ArrayRef<bool>(boolValues)));
    }
    case 2: {
      auto i2Values = tflite::UnpackDenseLowBitIntoInt8(
          buffer, shaped_type.getNumElements(), /*bit_width=*/2);
      // Use `getFromRawBuffer()` instead of `get()` to bypass a templated size
      // check which doesn't work with int2 because int2_t doesn't exist.
      return mlir::ElementsAttr(DenseElementsAttr::getFromRawBuffer(
          shaped_type, ArrayRef<char>(i2Values)));
    }
    case 4: {
      if (is_signed) {
        auto i4Values = tflite::UnpackDenseLowBitIntoInt8(
            buffer, shaped_type.getNumElements(), /*bit_width=*/4);
        // Use `getFromRawBuffer()` instead of `get()` to bypass a templated
        // size check which doesn't work with int4 because int4_t doesn't
        // exist.
        return mlir::ElementsAttr(DenseElementsAttr::getFromRawBuffer(
            shaped_type, ArrayRef<char>(i4Values)));
      } else {
        auto ui4Values = tflite::UnpackDenseLowBitIntoUint8(
            buffer, shaped_type.getNumElements(), /*bit_width=*/4);
        return mlir::ElementsAttr(DenseElementsAttr::getFromRawBuffer(
            shaped_type, ArrayRef<char>(ui4Values)));
      }
    }
    case 8: {
      return mlir::ElementsAttr(
          DenseElementsAttr::get(shaped_type, ArrayRef<uint8_t>(buffer)));
    }
    case 16: {
      values = ReadAsHostEndian<uint16_t>(buffer);
      break;
    }
    case 32: {
      values = ReadAsHostEndian<uint32_t>(buffer);
      break;
    }
    case 64: {
      values = ReadAsHostEndian<uint64_t>(buffer);
      break;
    }
    default:
      return absl::UnimplementedError(
          absl::StrCat("Cannot handle bit width ", bit_width));
  }

  if (truncate) {
    truncateLimitedIntegerAPInt(values);
    auto sign = mlir::cast<mlir::IntegerType>(shaped_type.getElementType())
                    .getSignedness();
    auto ety = mlir::IntegerType::get(shaped_type.getContext(),
                                      values[0].getBitWidth(), sign);
    shaped_type =
        mlir::TFL::GetTypeFromTFLiteShape(shaped_type.getShape(), ety);
  }

  return mlir::ElementsAttr(DenseElementsAttr::get(shaped_type, values));
}

StatusOr<mlir::ElementsAttr> ConvertFloatBuffer(
    mlir::RankedTensorType shaped_type, const std::vector<uint8_t>& buffer) {
  size_t bytes_len = buffer.size();
  mlir::Type elem_type = shaped_type.getElementType();

  // The bytes of floats are stored little-endian.
  switch (elem_type.getIntOrFloatBitWidth()) {
    case 8: {
      assert(bytes_len == shaped_type.getNumElements());
      assert(mlir::isa<mlir::Float8E4M3FNType>(elem_type) ||
             mlir::isa<mlir::Float8E5M2Type>(elem_type));
      return mlir::ElementsAttr(DenseElementsAttr::getFromRawBuffer(
          shaped_type,
          llvm::ArrayRef<char>(reinterpret_cast<const char*>(buffer.data()),
                               bytes_len)));
    }
    case 16: {
      assert(bytes_len % 2 == 0);
      // Supports both BF16 and F16.
      assert(elem_type.isF16() || elem_type.isBF16());
      size_t elem_count = bytes_len / 2;

      if (elem_type.isF16()) {
        std::vector<Eigen::half> values;
        values.reserve(elem_count);

        const char* data = reinterpret_cast<const char*>(buffer.data());

        for (size_t i = 0; i < elem_count; i++) {
          uint16_t bit_repr = llvm::support::endian::readNext<
              uint16_t, llvm::endianness::native, llvm::support::unaligned>(
              data);
          values.push_back(Eigen::numext::bit_cast<Eigen::half>(bit_repr));
        }

        return mlir::ElementsAttr(
            DenseElementsAttr::get(shaped_type, ArrayRef<Eigen::half>(values)));
      } else {
        std::vector<Eigen::bfloat16> values;
        values.reserve(elem_count);

        const char* data = reinterpret_cast<const char*>(buffer.data());

        for (size_t i = 0; i < elem_count; i++) {
          uint16_t bit_repr = llvm::support::endian::readNext<
              uint16_t, llvm::endianness::native, llvm::support::unaligned>(
              data);
          values.push_back(Eigen::numext::bit_cast<Eigen::bfloat16>(bit_repr));
        }

        return mlir::ElementsAttr(DenseElementsAttr::get(
            shaped_type, ArrayRef<Eigen::bfloat16>(values)));
      }
    }
    case 32: {
      assert(bytes_len % 4 == 0);
      size_t elem_count = bytes_len / 4;
      std::vector<float> values;
      values.reserve(elem_count);

      const char* data = reinterpret_cast<const char*>(buffer.data());

      for (size_t i = 0; i < elem_count; i++) {
        uint32_t bit_repr =
            llvm::support::endian::readNext<uint32_t, llvm::endianness::native,
                                            llvm::support::unaligned>(data);
        values.push_back(absl::bit_cast<float>(bit_repr));
      }
      return mlir::ElementsAttr(
          DenseElementsAttr::get(shaped_type, ArrayRef<float>(values)));
    }
    case 64: {
      assert(bytes_len % 8 == 0);
      size_t elem_count = bytes_len / 8;
      std::vector<double> values;
      values.reserve(elem_count);

      const char* data = reinterpret_cast<const char*>(buffer.data());

      for (size_t i = 0; i < elem_count; i++) {
        uint64_t bit_repr =
            llvm::support::endian::readNext<uint64_t, llvm::endianness::native,
                                            llvm::support::unaligned>(data);
        values.push_back(absl::bit_cast<double>(bit_repr));
      }
      return mlir::ElementsAttr(
          DenseElementsAttr::get(shaped_type, ArrayRef<double>(values)));
    }
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "unsupported bit width ", elem_type.getIntOrFloatBitWidth()));
}

tensorflow::TensorProto ConvertTfliteConstTensor(
    const TensorT& tensor, const std::vector<uint8_t>& buffer) {
  tensorflow::TensorProto ret;
  ret.set_dtype(TflTypeToTfType(tensor.type));

  tensorflow::TensorShapeProto* shape = ret.mutable_tensor_shape();
  shape->set_unknown_rank(false);
  for (auto dim : tensor.shape) {
    shape->add_dim()->set_size(int64_t{dim});
  }
  // TensorFlow Lite uses tflite::DynamicBufer to encode vector of strings.
  if (tensor.type == tflite::TensorType_STRING) {
    for (int i = 0; i < mlir::TFL::GetStringCount(buffer.data()); ++i) {
      mlir::TFL::StringRef str = mlir::TFL::GetString(buffer.data(), i);
      ret.add_string_val(str.str, str.len);
    }
    return ret;
  }
  std::string content;
  content.assign(reinterpret_cast<const char*>(buffer.data()), buffer.size());
  ret.set_tensor_content(content);
  return ret;
}

int64_t GetSizeInBits(mlir::ShapedType shaped_type) {
  if (!shaped_type.hasStaticShape()) return 0;
  return GetSizeInBits(shaped_type.getElementType()) *
         shaped_type.getNumElements();
}

int64_t GetSizeInBits(mlir::quant::QuantizedType quant_type) {
  const int64_t bits = quant_type.getStorageTypeIntegralWidth();
  assert(IsPowerOfTwo(bits));
  return bits;
}

int64_t GetSizeInBits(mlir::Type type) {
  if (type.isIntOrFloat()) {
    const int64_t bits = type.getIntOrFloatBitWidth();
    assert(IsPowerOfTwo(bits));
    return bits;
  }
  if (auto complex_type = mlir::dyn_cast<mlir::ComplexType>(type)) {
    return GetSizeInBits(complex_type.getElementType()) * 2;
  }
  if (auto quant_type = mlir::dyn_cast<mlir::quant::QuantizedType>(type)) {
    return GetSizeInBits(quant_type);
  }
  if (auto blockwise_type = mlir::dyn_cast<BlockwiseQuantType>(type)) {
    return GetSizeInBits(blockwise_type.getStorageType());
  }
  if (auto shaped_type = mlir::dyn_cast<mlir::ShapedType>(type)) {
    return GetSizeInBits(shaped_type);
  }

  return 0;
}

int64_t GetSizeInBytes(mlir::Type type) {
  return (GetSizeInBits(type) + CHAR_BIT - 1) / CHAR_BIT;
}

}  // namespace TFL
}  // namespace mlir
