/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/kernels/internal/optimized/integer_ops/fully_connected.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "Eigen/Core"  // from @eigen_archive
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ruy/profiler/instrumentation.h"  // from @ruy
#include "tensorflow/lite/core/c/builtin_op_data.h"
#include "tensorflow/lite/core/c/c_api_types.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/kernels/cpu_backend_context.h"
#include "tensorflow/lite/kernels/cpu_backend_threadpool.h"
#include "tensorflow/lite/kernels/dequantize.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/optimized/fully_connected_4bit.h"
#include "tensorflow/lite/kernels/internal/optimized/optimized_ops.h"
#include "tensorflow/lite/kernels/internal/optimized/sparse_ops/fully_connected.h"
#include "tensorflow/lite/kernels/internal/portable_tensor_utils.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/fully_connected.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"
#include "tensorflow/lite/kernels/internal/reference/portable_tensor_utils_impl.h"
#include "tensorflow/lite/kernels/internal/reference/reference_ops.h"
#include "tensorflow/lite/kernels/internal/reference/sparse_ops/fully_connected.h"
#include "tensorflow/lite/kernels/internal/runtime_shape.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/tensor_utils.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/logger.h"
#include "tensorflow/lite/minimal_logging.h"
#include "tensorflow/lite/util.h"
#ifdef TFLITE_HAVE_CPUINFO
#include "include/cpuinfo.h"
#endif

#if defined(__APPLE__) || defined(__linux__) || defined(__Fuchsia__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace tflite {
namespace ops {
namespace builtin {
namespace fully_connected {

namespace {
TfLiteStatus CheckedFlatSizeSkipDim(TfLiteContext* context,
                                    const RuntimeShape& shape, int skip_dim,
                                    CheckedInt<int>& flat_size) {
  const int dims_count = shape.DimensionsCount();
  TF_LITE_ENSURE(context, skip_dim >= 0 && skip_dim < dims_count);
  flat_size = 1;
  for (int i = 0; i < dims_count; ++i) {
    if (i == skip_dim) {
      continue;
    }
    const int32_t dim = shape.Dims(i);
    TF_LITE_ENSURE_MSG(context, dim >= 0,
                       "FullyConnected encountered a negative dimension.");
    flat_size *= dim;
  }
  TF_LITE_ENSURE_MSG(context, !flat_size.Overflow(),
                     "FullyConnected shape product overflowed.");
  return kTfLiteOk;
}

struct CheckedFullyConnectedIndexing {
  int batches;
  size_t output_depth;
  size_t accum_depth;
};

TfLiteStatus GetCheckedFullyConnectedIndexing(
    TfLiteContext* context, const RuntimeShape& filter_shape,
    const RuntimeShape& output_shape, CheckedFullyConnectedIndexing* indexing) {
  const int output_dim_count = output_shape.DimensionsCount();
  const int filter_dim_count = filter_shape.DimensionsCount();
  TF_LITE_ENSURE(context, output_dim_count >= 1);
  TF_LITE_ENSURE(context, filter_dim_count >= 2);

  CheckedInt<int> batches = 0;
  TF_LITE_ENSURE_OK(context,
                    CheckedFlatSizeSkipDim(context, output_shape,
                                           output_dim_count - 1, batches));
  const CheckedInt<size_t> output_depth =
      output_shape.Dims(output_dim_count - 1);
  const CheckedInt<size_t> accum_depth =
      filter_shape.Dims(filter_dim_count - 1);
  TF_LITE_ENSURE_MSG(context, output_depth >= 0 && accum_depth >= 0,
                     "FullyConnected encountered a negative dimension.");
  TF_LITE_ENSURE_MSG(
      context, batches <= static_cast<size_t>(std::numeric_limits<int>::max()),
      "FullyConnected batch count overflowed.");

  CheckedInt<size_t> flat_size = batches * accum_depth;
  TF_LITE_ENSURE_MSG(context, !flat_size.Overflow(),
                     "FullyConnected input indexing overflowed.");
  flat_size = output_depth * accum_depth;
  TF_LITE_ENSURE_MSG(context, !flat_size.Overflow(),
                     "FullyConnected filter indexing overflowed.");
  flat_size = batches * output_depth;
  TF_LITE_ENSURE_MSG(context, !flat_size.Overflow(),
                     "FullyConnected output indexing overflowed.");

  indexing->batches = batches.Value();
  indexing->output_depth = output_depth.Value();
  indexing->accum_depth = accum_depth.Value();
  return kTfLiteOk;
}

constexpr int kDimMetadataSizeRandomSparse = 2;
constexpr int kDimMetadataSizeBlockSparse = 3;

bool SupportedSparsityFormat(const TfLiteSparsity& sparsity) {
  if (sparsity.dim_metadata == nullptr || sparsity.traversal_order == nullptr ||
      sparsity.dim_metadata_size < kDimMetadataSizeRandomSparse ||
      sparsity.dim_metadata_size != sparsity.traversal_order->size) {
    return false;
  }
  if (sparsity.dim_metadata[0].format == kTfLiteDimDense &&
      sparsity.dim_metadata[1].format == kTfLiteDimSparseCSR) {
    const TfLiteIntArray* segments = sparsity.dim_metadata[1].array_segments;
    const TfLiteIntArray* indices = sparsity.dim_metadata[1].array_indices;
    if (segments == nullptr || segments->size < 1 || indices == nullptr) {
      return false;
    }
    // The segments give each of the `dim_metadata[0].dense_size` rows its
    // range in the indices array, so they must start at 0, end at the number
    // of indices and never decrease.
    if (segments->size - 1 != sparsity.dim_metadata[0].dense_size ||
        segments->data[0] != 0 ||
        segments->data[segments->size - 1] != indices->size) {
      return false;
    }
    for (int i = 0; i + 1 < segments->size; ++i) {
      if (segments->data[i] > segments->data[i + 1]) {
        return false;
      }
    }
    return true;
  }

  return false;
}

TfLiteStatus CreateLedgerTensor(const TfLiteSparsity* sparsity,
                                TfLiteContext* context, TfLiteTensor* ledger) {
  TF_LITE_ENSURE(context, sparsity != nullptr);
  TF_LITE_ENSURE(context, SupportedSparsityFormat(*sparsity));
  ledger->name = "FC_ledger";
  ledger->type = kTfLiteUInt8;
  ledger->allocation_type = kTfLiteArenaRwPersistent;
  TfLiteIntArray* ledger_size = TfLiteIntArrayCreate(1);
  ledger_size->data[0] = sparsity->dim_metadata[1].array_indices->size +
                         sparsity->dim_metadata[1].array_segments->size - 1;
  return context->ResizeTensor(context, ledger, ledger_size);
}

TfLiteStatus PopulateLedgerData(const TfLiteSparsity* sparsity,
                                TfLiteContext* context, uint8_t* ledger_data) {
  TF_LITE_ENSURE(context, sparsity != nullptr);
  const auto* array_segments = sparsity->dim_metadata[1].array_segments;
  const auto* array_indices = sparsity->dim_metadata[1].array_indices;
  int output_data_ptr = 0;

  for (int i = 0; i < array_segments->size - 1; i++) {
    int row_start = array_segments->data[i];
    int row_end = array_segments->data[i + 1];
    if (row_end - row_start > UINT8_MAX) {
      return kTfLiteError;
    }
    // Copy num of non-zero blocks in row i.
    ledger_data[output_data_ptr] = static_cast<uint8_t>(row_end - row_start);
    output_data_ptr++;

    for (int j = row_start; j < row_end; j++) {
      if (array_indices->data[j] < 0 || array_indices->data[j] > UINT8_MAX) {
        return kTfLiteError;
      }
      // Copy indices of non-zero blocks in row i.
      ledger_data[output_data_ptr] =
          static_cast<uint8_t>(array_indices->data[j]);
      output_data_ptr++;
    }
  }
  return kTfLiteOk;
}

TfLiteStatus VerifyPerChannelQuantization(TfLiteContext* context,
                                          const TfLiteTensor* tensor) {
  TF_LITE_ENSURE_EQ(context, tensor->quantization.type,
                    kTfLiteAffineQuantization);
  const auto* affine_quantization =
      reinterpret_cast<TfLiteAffineQuantization*>(tensor->quantization.params);
  TF_LITE_ENSURE(context, affine_quantization);
  TF_LITE_ENSURE(context, affine_quantization->scale);
  return affine_quantization->scale->size > 1 ? kTfLiteOk : kTfLiteError;
}

TfLiteStatus VerifyQuantizationZeroPoint(const TfLiteTensor* tensor,
                                         int expected_value) {
  if (tensor->quantization.type == kTfLiteAffineQuantization) {
    const auto* params = reinterpret_cast<TfLiteAffineQuantization*>(
        tensor->quantization.params);
    if (params && params->zero_point &&
        std::any_of(params->zero_point->data,
                    params->zero_point->data + params->zero_point->size,
                    [expected_value](int v) { return v != expected_value; })) {
      return kTfLiteError;
    }
  }
  return kTfLiteOk;
}

// Fails unless the zero points of a blockwise quantized filter are absent or
// all 0. `EvalBlockwise4Bit` doesn't apply them.
TfLiteStatus CheckBlockwiseZeroPointsAreZero(TfLiteContext* context,
                                             const TfLiteTensor* filter) {
  const auto* params = reinterpret_cast<const TfLiteBlockwiseQuantization*>(
      filter->quantization.params);
  TF_LITE_ENSURE(context, params != nullptr);
  if (params->zero_point == kTfLiteOptionalTensor) {
    return kTfLiteOk;
  }
  TF_LITE_ENSURE(context, params->zero_point >= 0 &&
                              static_cast<size_t>(params->zero_point) <
                                  context->tensors_size);
  const TfLiteTensor& zero_points = context->tensors[params->zero_point];
  const char* zero_point_bytes = zero_points.data.raw_const;
  TF_LITE_ENSURE_MSG(
      context,
      IsConstantTensor(&zero_points) && zero_point_bytes != nullptr &&
          std::all_of(zero_point_bytes, zero_point_bytes + zero_points.bytes,
                      [](char byte) { return byte == 0; }),
      "FullyConnected does not support non-zero zero points for blockwise "
      "quantized filters.");
  return kTfLiteOk;
}

// Fails unless the block size of the blockwise quantized `filter` divides its
// input size and it has one fp16 scale per block, which `EvalBlockwise4Bit`
// relies on.
TfLiteStatus CheckBlockwiseBlocks(TfLiteContext* context,
                                  const TfLiteTensor* filter) {
  const auto* params = reinterpret_cast<const TfLiteBlockwiseQuantization*>(
      filter->quantization.params);
  TF_LITE_ENSURE(context, params != nullptr);
  const CheckedInt<int64_t> output_channels = SizeOfDimension(filter, 0);
  const CheckedInt<int64_t> input_channels = SizeOfDimension(filter, 1);
  TF_LITE_ENSURE_MSG(
      context,
      params->blocksize > 0 && input_channels.Value() % params->blocksize == 0,
      "FullyConnected requires the block size of blockwise quantized filters "
      "to divide their input size.");
  TF_LITE_ENSURE(
      context, params->scale >= 0 &&
                   static_cast<size_t>(params->scale) < context->tensors_size);
  const TfLiteTensor& scales = context->tensors[params->scale];
  TF_LITE_ENSURE_TYPES_EQ(context, scales.type, kTfLiteFloat16);
  const CheckedInt<int64_t> expected_elements =
      output_channels * (input_channels / params->blocksize);
  TF_LITE_ENSURE_EQ(context, expected_elements.Overflow(), false);
  TF_LITE_ENSURE(context, scales.dims != nullptr);
  TF_LITE_ENSURE_EQ(context, NumElements(scales.dims), expected_elements);
  return kTfLiteOk;
}

}  // namespace

TfLiteStatus ValidateInt16FilterInt16Indexing(
    TfLiteContext* context, const RuntimeShape& filter_shape,
    const RuntimeShape& output_shape) {
  CheckedFullyConnectedIndexing indexing;
  return GetCheckedFullyConnectedIndexing(context, filter_shape, output_shape,
                                          &indexing);
}

// This file has four implementations of FullyConnected
enum KernelType {
  kReference,
  kGenericOptimized,
};

struct OpData {
  // The scaling factor from input to output (aka the 'real multiplier') can
  // be represented as a fixed point multiplier plus a left shift.
  int32_t output_multiplier;
  int output_shift;
  // Per channel output multiplier and shift.
  std::vector<int32_t> per_channel_output_multiplier;
  std::vector<int> per_channel_output_shift;
  // The range of the fused activation layer. For example for kNone and
  // uint8_t these would be 0 and 255.
  int32_t output_activation_min;
  int32_t output_activation_max;
  // The index of the temporary tensor where the quantized inputs are cached.
  int scratch_tensor_index;
  bool compute_row_sums = false;
  // Cached filter row sums for constant dense hybrid filters, stored in OpData
  // so they survive memory-planner resets across Prepare calls.
  std::vector<int32_t> cached_row_sums;
  const void* cached_row_sums_filter_ptr = nullptr;
  int cached_row_sums_accum_depth = 0;
  TfLiteType cached_row_sums_filter_type = kTfLiteNoType;
  bool cached_row_sums_valid = false;
  // Only used for sparse hybrid fully connected kernels.
  bool ledger_initialized;
  // Used for 4bit hybrid
  std::unique_ptr<optimized_4bit::OpData4Bit> op_data_4bit = nullptr;
  TfLiteType quantized_bias_type = kTfLiteNoType;
};

constexpr int kInputTensor = 0;
constexpr int kWeightsTensor = 1;
constexpr int kBiasTensor = 2;
constexpr int kOutputTensor = 0;
constexpr int kShuffledInputWorkspaceTensor = 1;

// Begin temporary tensor ids created at init and initialized during prepare.
constexpr int kQuantizedInputTensor = 0;
constexpr int kScalingFactorsTensor = 1;
constexpr int kAccumulatorTensor = 2;
constexpr int kInputOffsetsTensor = 3;

inline TfLiteStatus CheckTypes(TfLiteContext* context,
                               const TfLiteTensor* input,
                               const TfLiteTensor* filter,
                               const TfLiteTensor* bias, TfLiteTensor* output,
                               TfLiteFullyConnectedParams* params) {
  const bool is_quantized =
      ((filter->type == kTfLiteUInt8) || (filter->type == kTfLiteInt8) ||
       (filter->type == kTfLiteInt4) || (filter->type == kTfLiteInt2) ||
       (filter->type == kTfLiteInt16));
  const bool is_hybrid =
      (input->type == kTfLiteFloat32) &&
      ((filter->type == kTfLiteUInt8) || (filter->type == kTfLiteInt8) ||
       (filter->type == kTfLiteInt4) || (filter->type == kTfLiteInt2));
  const bool is_shuffled =
      is_quantized && (params->weights_format ==
                       kTfLiteFullyConnectedWeightsFormatShuffled4x16Int8);
  const bool is_int8_to_float =
      (input->type == kTfLiteInt8) &&
      ((filter->type == kTfLiteInt8) || (filter->type == kTfLiteInt4) ||
       (filter->type == kTfLiteInt2)) &&
      ((output->type == kTfLiteFloat32) || (output->type == kTfLiteFloat16));

  // optional bias tensor.
  const bool is_optional_bias_float = !bias || (bias->type == kTfLiteFloat32);
  const bool is_optional_bias_int32 = !bias || (bias->type == kTfLiteInt32);
  // Only the kernels for int16 input and output read an int64 bias.
  const bool is_optional_bias_int32_or_int64 =
      is_optional_bias_int32 || (bias->type == kTfLiteInt64);

  if (is_quantized) {
    if (is_shuffled) {
      TF_LITE_ENSURE_TYPES_EQ(context, input->type, kTfLiteUInt8);
      TF_LITE_ENSURE_TYPES_EQ(context, filter->type, kTfLiteUInt8);
      TF_LITE_ENSURE_TYPES_EQ(context, output->type, kTfLiteInt16);
      TF_LITE_ENSURE_EQ(context, is_optional_bias_int32, true);
    } else if (is_hybrid) {
      TF_LITE_ENSURE_TYPES_EQ(context, input->type, kTfLiteFloat32);
      TF_LITE_ENSURE_TYPES_EQ(context, output->type, kTfLiteFloat32);
      TF_LITE_ENSURE_EQ(context, is_optional_bias_float, true);
    } else if (is_int8_to_float) {
      TF_LITE_ENSURE(context, !bias || bias->type == output->type ||
                                  bias->type == kTfLiteFloat32);
    } else if (filter->type == kTfLiteInt16) {
      TF_LITE_ENSURE_TYPES_EQ(context, input->type, kTfLiteInt16);
      TF_LITE_ENSURE_TYPES_EQ(context, output->type, kTfLiteInt16);
      TF_LITE_ENSURE_EQ(context, is_optional_bias_int32_or_int64, true);
    } else {
      // `EvalQuantized` picks a kernel by the output type, and each kernel
      // reads the input, the filter and the bias as the types required here.
      const bool is_uint8_filter = filter->type == kTfLiteUInt8;
      switch (output->type) {
        case kTfLiteUInt8:
          TF_LITE_ENSURE_TYPES_EQ(context, input->type, kTfLiteUInt8);
          TF_LITE_ENSURE_TYPES_EQ(context, filter->type, kTfLiteUInt8);
          TF_LITE_ENSURE_EQ(context, is_optional_bias_int32, true);
          break;
        case kTfLiteInt8:
          TF_LITE_ENSURE_TYPES_EQ(context, input->type, kTfLiteInt8);
          TF_LITE_ENSURE_MSG(context, !is_uint8_filter,
                             "FullyConnected with int8 input and output "
                             "requires an int8, int4 or int2 filter.");
          TF_LITE_ENSURE_EQ(context, is_optional_bias_int32, true);
          break;
        case kTfLiteInt16:
          if (input->type == kTfLiteInt16) {
            TF_LITE_ENSURE_MSG(context, !is_uint8_filter,
                               "FullyConnected with int16 input and output "
                               "requires an int16, int8, int4 or int2 filter.");
            TF_LITE_ENSURE_EQ(context, is_optional_bias_int32_or_int64, true);
          } else {
            // The uint8 kernel with an int16 output.
            TF_LITE_ENSURE_TYPES_EQ(context, input->type, kTfLiteUInt8);
            TF_LITE_ENSURE_TYPES_EQ(context, filter->type, kTfLiteUInt8);
            TF_LITE_ENSURE_EQ(context, is_optional_bias_int32, true);
          }
          break;
        default:
          TF_LITE_KERNEL_LOG(context,
                             "FullyConnected with these input and filter "
                             "types requires a uint8, int8 or int16 output.");
          return kTfLiteError;
      }
    }
  } else {
    // Only float32 is supported currently
    TF_LITE_ENSURE_TYPES_EQ(context, input->type, kTfLiteFloat32);
    TF_LITE_ENSURE_TYPES_EQ(context, output->type, kTfLiteFloat32);
    TF_LITE_ENSURE_TYPES_EQ(context, filter->type, kTfLiteFloat32);
    TF_LITE_ENSURE_EQ(context, is_optional_bias_float, true);
  }

  return kTfLiteOk;
}

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
#ifdef TFLITE_HAVE_CPUINFO
  // We ensure that cpuinfo is initialized to correctly detect the optimized
  // paths we can take. Note the we do not call `cpuinfo_deinitialize` in
  // `Free`: that operation is currently a no-op AND we want to avoid
  // deinitializing cpuinfo for other parts of the program that could need it
  // after we free the op if it ever does perform something.
  if (!cpuinfo_initialize()) {
    TFLITE_LOG(tflite::TFLITE_LOG_WARNING,
               "Could not initialize cpuinfo, some optimization opportunities "
               "may be missed.");
  }
#endif
  // This is a builtin op, so we don't use the contents in 'buffer', if any.
  // Instead, we allocate a new object to carry information from Prepare() to
  // Eval().
  auto* op_data = new OpData();
  op_data->scratch_tensor_index = -1;
  return op_data;
}

void Free(TfLiteContext* context, void* buffer) {
  delete reinterpret_cast<OpData*>(buffer);
}

TfLiteStatus UpdateOutputSize(TfLiteContext* context,
                              TfLiteFullyConnectedParams* params,
                              const TfLiteTensor* input, TfLiteTensor* output,
                              int batch_size, int num_units, int cols) {
  TfLiteIntArray* output_size_array = nullptr;
  if (params->keep_num_dims) {
    TF_LITE_ENSURE(context, NumDimensions(input) >= 1);
    TF_LITE_ENSURE_EQ(context, input->dims->data[input->dims->size - 1], cols);
    output_size_array = TfLiteIntArrayCopy(input->dims);
    output_size_array->data[output_size_array->size - 1] = num_units;
  } else {
    // Otherwise, the output is (potentially flattened to) a 2-D matrix.
    output_size_array = TfLiteIntArrayCreate(2);
    output_size_array->data[0] = batch_size;
    output_size_array->data[1] = num_units;
  }
  return context->ResizeTensor(context, output, output_size_array);
}

TfLiteStatus PrepareImpl4Bit(TfLiteContext* context, TfLiteNode* node,
                             int lhs_width, int rhs_width, int depth,
                             int batch_size, int cols, int output_depth) {
  const int units = output_depth;
  const CheckedInt<int> rounded_cols =
      CheckedInt<int>(cols) + (optimized_4bit::FilterDepth - 1);
  const CheckedInt<int> rounded_batch =
      CheckedInt<int>(batch_size) + (rhs_width - 1);
  const CheckedInt<int> rounded_units =
      CheckedInt<int>(units) + (lhs_width - 1);
  TF_LITE_ENSURE(context, !rounded_cols.Overflow() &&
                              !rounded_batch.Overflow() &&
                              !rounded_units.Overflow());
  const int lhs_layout_cols = rounded_cols.Value() & ~(depth - 1);
  const int rhs_layout_rows = rounded_batch.Value() & ~(rhs_width - 1);
  const int rhs_layout_cols = lhs_layout_cols;
  const int dst_layout_rows = rhs_layout_rows;
  const int dst_layout_cols = rounded_units.Value() & ~(lhs_width - 1);
  const CheckedInt<int> checked_weight_size =
      (CheckedInt<int>(dst_layout_cols) * lhs_layout_cols) / 2;
  const CheckedInt<int> checked_required_size =
      checked_weight_size + optimized_4bit::kDefaultAlignmentPadding;
  TF_LITE_ENSURE(context, !checked_required_size.Overflow());

  OpData* data = reinterpret_cast<OpData*>(node->user_data);
  TfLiteIntArrayFree(node->temporaries);
  node->temporaries = TfLiteIntArrayCreate(5);
  for (int i = 0; i < 5; i++) {
    node->temporaries->data[i] = data->scratch_tensor_index + i;
  }

  TfLiteTensor* input_quantized;
  TF_LITE_ENSURE_OK(
      context,
      GetTemporarySafe(context, node, kQuantizedInputTensor, &input_quantized));
  input_quantized->type = kTfLiteInt8;
  input_quantized->allocation_type = kTfLiteArenaRw;
  const int input_quantized_dims[2] = {rhs_layout_rows, rhs_layout_cols};
  if (!TfLiteIntArrayEqualsArray(input_quantized->dims, 2,
                                 input_quantized_dims)) {
    TfLiteIntArray* input_quantized_size = TfLiteIntArrayCreate(2);
    input_quantized_size->data[0] = input_quantized_dims[0];
    input_quantized_size->data[1] = input_quantized_dims[1];
    TF_LITE_ENSURE_OK(context, context->ResizeTensor(context, input_quantized,
                                                     input_quantized_size));
  }
  TfLiteTensor* scaling_factors;
  TF_LITE_ENSURE_OK(
      context,
      GetTemporarySafe(context, node, kScalingFactorsTensor, &scaling_factors));
  scaling_factors->type = kTfLiteFloat32;
  scaling_factors->allocation_type = kTfLiteArenaRw;
  const int scaling_factors_dims[1] = {rhs_layout_rows};
  if (!TfLiteIntArrayEqualsArray(scaling_factors->dims, 1,
                                 scaling_factors_dims)) {
    TfLiteIntArray* scaling_factors_size = TfLiteIntArrayCreate(1);
    scaling_factors_size->data[0] = scaling_factors_dims[0];
    TF_LITE_ENSURE_OK(context, context->ResizeTensor(context, scaling_factors,
                                                     scaling_factors_size));
  }

  TfLiteTensor* accum_scratch;
  TF_LITE_ENSURE_OK(context, GetTemporarySafe(context, node, kAccumulatorTensor,
                                              &accum_scratch));
  accum_scratch->type = kTfLiteInt32;
  accum_scratch->allocation_type = kTfLiteArenaRw;
  const int accum_scratch_dims[2] = {dst_layout_rows, dst_layout_cols};
  if (!TfLiteIntArrayEqualsArray(accum_scratch->dims, 2, accum_scratch_dims)) {
    TfLiteIntArray* accum_size = TfLiteIntArrayCreate(2);
    accum_size->data[0] = accum_scratch_dims[0];
    accum_size->data[1] = accum_scratch_dims[1];
    TF_LITE_ENSURE_OK(
        context, context->ResizeTensor(context, accum_scratch, accum_size));
  }

  TfLiteTensor* input_offsets;
  TF_LITE_ENSURE_OK(
      context,
      GetTemporarySafe(context, node, kInputOffsetsTensor, &input_offsets));
  input_offsets->type = kTfLiteInt32;
  input_offsets->allocation_type = kTfLiteArenaRw;
  const int input_offsets_dims[1] = {rhs_layout_rows};
  if (!TfLiteIntArrayEqualsArray(input_offsets->dims, 1, input_offsets_dims)) {
    TfLiteIntArray* input_offsets_size = TfLiteIntArrayCreate(1);
    input_offsets_size->data[0] = input_offsets_dims[0];
    TF_LITE_ENSURE_OK(context, context->ResizeTensor(context, input_offsets,
                                                     input_offsets_size));
  }

  const TfLiteTensor* input;
  TF_LITE_ENSURE_OK(context, GetInputSafe(context, node, kInputTensor, &input));
  TfLiteTensor* output;
  TF_LITE_ENSURE_OK(context,
                    GetOutputSafe(context, node, kOutputTensor, &output));
  auto* params =
      reinterpret_cast<TfLiteFullyConnectedParams*>(node->builtin_data);
  return UpdateOutputSize(context, params, input, output, batch_size, units,
                          cols);
}

TfLiteStatus PrepareImpl(TfLiteContext* context, TfLiteNode* node,
                         KernelType kernel_type) {
  auto* params =
      reinterpret_cast<TfLiteFullyConnectedParams*>(node->builtin_data);
  OpData* data = reinterpret_cast<OpData*>(node->user_data);
  // Check we have all the inputs and outputs we need.
  TF_LITE_ENSURE(context, node->inputs->size == 2 || node->inputs->size == 3);
  // Shuffled formats need a workspace to store the shuffled input activations.
  const int expected_outputs_count =
      params->weights_format == kTfLiteFullyConnectedWeightsFormatDefault ? 1
                                                                          : 2;
  TF_LITE_ENSURE_EQ(context, node->outputs->size, expected_outputs_count);

  const TfLiteTensor* input;
  TF_LITE_ENSURE_OK(context, GetInputSafe(context, node, kInputTensor, &input));
  const TfLiteTensor* filter;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kWeightsTensor, &filter));
  const TfLiteTensor* bias =
      (node->inputs->size == 3)
          ? GetOptionalInputTensor(context, node, kBiasTensor)
          : nullptr;
  TfLiteTensor* output;
  TF_LITE_ENSURE_OK(context,
                    GetOutputSafe(context, node, kOutputTensor, &output));

  // Check proper datatype match among all Input Tensors
  TF_LITE_ENSURE_STATUS(
      CheckTypes(context, input, filter, bias, output, params));

  // Check all the parameters of tensor match within themselves and match the
  // input configuration.
  int input_size = 1;
  for (int i = 0; i < input->dims->size; i++) {
    input_size *= input->dims->data[i];
  }

  TF_LITE_ENSURE_EQ(context, NumDimensions(filter), 2);
  if (params->keep_num_dims) {
    TF_LITE_ENSURE(context, NumDimensions(input) >= 1);
  }

  // When the second dimension size of the filter tensor is 0, we need to
  // generate the output shape early to avoid dividing by 0.
  if (filter->dims->data[1] == 0) {
    TfLiteIntArray* output_size_array;
    if (params->keep_num_dims) {
      output_size_array = TfLiteIntArrayCopy(input->dims);
      output_size_array->data[output_size_array->size - 1] =
          filter->dims->data[0];
    } else {
      output_size_array = TfLiteIntArrayCreate(2);
      // If `keep_num_dims` is false, we need to flatten the output tensor to
      // have rank 2.
      int batch_size = 1;
      for (int i = 0; i < input->dims->size - 1; ++i)
        batch_size *= input->dims->data[i];
      output_size_array->data[0] = batch_size;
      output_size_array->data[1] = filter->dims->data[0];
    }
    TF_LITE_ENSURE_OK(
        context, context->ResizeTensor(context, output, output_size_array));
    return kTfLiteOk;
  }

  const int batch_size = input_size / filter->dims->data[1];
  const int num_units = filter->dims->data[0];

  if (bias) {
    TF_LITE_ENSURE_EQ(context, NumElements(bias), SizeOfDimension(filter, 0));
  }

  // Note that quantized inference requires that all tensors have their
  // parameters set. This is usually done during quantized training.
  if (input->type == kTfLiteUInt8 || input->type == kTfLiteInt8 ||
      input->type == kTfLiteInt16) {
    const bool is_float_output =
        output->type == kTfLiteFloat32 || output->type == kTfLiteFloat16;
    if (is_float_output) {
      TF_LITE_ENSURE_MSG(
          context, filter->sparsity == nullptr,
          "FullyConnected with int8 input and float output does not support "
          "sparse filters.");
    }
    // Populate per-channel quantization parameters, if per-channel
    // quantization.
    TF_LITE_ENSURE_EQ(context, input->quantization.type,
                      kTfLiteAffineQuantization);
    if (is_float_output) {
      const auto* input_affine =
          reinterpret_cast<const TfLiteAffineQuantization*>(
              input->quantization.params);
      TF_LITE_ENSURE(context, input_affine != nullptr &&
                                  input_affine->scale != nullptr &&
                                  input_affine->scale->size == 1 &&
                                  input->params.scale > 0.0f &&
                                  std::isfinite(input->params.scale));
      if (input_affine->zero_point != nullptr) {
        TF_LITE_ENSURE(context, input_affine->zero_point->size <= 1);
      }
    }
    TF_LITE_ENSURE_EQ(context, filter->quantization.type,
                      kTfLiteAffineQuantization);
    const auto* affine_quantization =
        reinterpret_cast<TfLiteAffineQuantization*>(
            filter->quantization.params);
    TF_LITE_ENSURE(context, affine_quantization);
    TF_LITE_ENSURE(context, affine_quantization->scale);
    const int per_channel_quantization_size = affine_quantization->scale->size;
    const bool is_per_channel = per_channel_quantization_size > 1;
    if (is_per_channel) {
      // Currently only Int8/Int16 activations are supported for per-channel
      // quantization, with signed quantized weights.
      TF_LITE_ENSURE(context,
                     input->type == kTfLiteInt8 || input->type == kTfLiteInt16);
      TF_LITE_ENSURE(
          context,
          (filter->type == kTfLiteInt8 || filter->type == kTfLiteInt4 ||
           filter->type == kTfLiteInt2 || filter->type == kTfLiteInt16));
      TF_LITE_ENSURE_EQ(context, affine_quantization->scale->size,
                        per_channel_quantization_size);
      // In Fully Connected layers, per-channel quantization is applied along
      // the output channel dimension. so the quantized_dimension must be 0.
      TF_LITE_ENSURE_EQ(context, affine_quantization->quantized_dimension, 0);
      TF_LITE_ENSURE_EQ(
          context, per_channel_quantization_size,
          filter->dims->data[affine_quantization->quantized_dimension]);
      if (is_float_output) {
        for (int i = 0; i < per_channel_quantization_size; ++i) {
          const float scale = affine_quantization->scale->data[i];
          TF_LITE_ENSURE(context, scale > 0.0f && std::isfinite(scale));
        }
        TF_LITE_ENSURE_MSG(context,
                           kTfLiteOk == VerifyQuantizationZeroPoint(
                                            filter, /*expected_value=*/0),
                           "Unsupported filter quantization zero-point value.");
      } else {
        // Populate multiplier and shift using affine quantization.
        const float input_scale = input->params.scale;
        const float output_scale = output->params.scale;
        const float* filter_scales = affine_quantization->scale->data;
        data->per_channel_output_multiplier.resize(
            per_channel_quantization_size);
        data->per_channel_output_shift.resize(per_channel_quantization_size);
        int32_t* per_channel_multiplier =
            data->per_channel_output_multiplier.data();
        int32_t* per_channel_shift = data->per_channel_output_shift.data();
        for (int i = 0; i < per_channel_quantization_size; ++i) {
          const float scale = filter_scales[i];
          const double filter_scale = static_cast<double>(scale);
          const double effective_output_scale =
              static_cast<double>(input_scale) * filter_scale /
              static_cast<double>(output_scale);
          int32_t significand;
          int channel_shift;
          QuantizeMultiplier(effective_output_scale, &significand,
                             &channel_shift);
          per_channel_multiplier[i] = significand;
          per_channel_shift[i] = channel_shift;
        }
      }
    } else if (is_float_output) {
      TF_LITE_ENSURE_EQ(context, per_channel_quantization_size, 1);
      const float filter_scale = affine_quantization->scale->data[0];
      TF_LITE_ENSURE(context,
                     filter_scale > 0.0f && std::isfinite(filter_scale));
      if (affine_quantization->zero_point != nullptr) {
        TF_LITE_ENSURE(context, affine_quantization->zero_point->size <= 1);
      }
    } else {
      // Populate scalar quantization parameters otherwise.
      double real_multiplier = 0.0;
      TF_LITE_ENSURE_STATUS(GetQuantizedConvolutionMultipler(
          context, input, filter, bias, output, &real_multiplier));
      int exponent;
      QuantizeMultiplier(real_multiplier, &data->output_multiplier, &exponent);
      data->output_shift = exponent;
    }

    if (is_float_output) {
      TF_LITE_ENSURE_MSG(
          context,
          params->activation == kTfLiteActNone ||
              params->activation == kTfLiteActRelu ||
              params->activation == kTfLiteActReluN1To1 ||
              params->activation == kTfLiteActRelu6,
          "FullyConnected with int8 input and float output only supports "
          "NONE, RELU, RELU_N1_TO_1 and RELU6 activations.");
    } else {
      TF_LITE_ENSURE_STATUS(CalculateActivationRangeQuantized(
          context, params->activation, output, &data->output_activation_min,
          &data->output_activation_max));
    }
  }
  if (input->type == kTfLiteInt16 && output->type == kTfLiteInt16) {
    TF_LITE_ENSURE_EQ(context, input->params.zero_point, 0);
    TF_LITE_ENSURE_EQ(context, output->params.zero_point, 0);

    // Eval picks the int32 or int64 bias path from data->quantized_bias_type.
    // The option sets it when present (FLOAT32, the schema default, means
    // unset) and must then match the bias tensor; otherwise the bias tensor's
    // own type decides, as it did before the option existed.
    if (params->quantized_bias_type != kTfLiteFloat32) {
      TF_LITE_ENSURE(context, params->quantized_bias_type == kTfLiteInt32 ||
                                  params->quantized_bias_type == kTfLiteInt64);
      TF_LITE_ENSURE(context, (bias == nullptr) ||
                                  bias->type == params->quantized_bias_type);
      data->quantized_bias_type = params->quantized_bias_type;
    } else if (bias != nullptr) {
      data->quantized_bias_type = bias->type;
    }
  }

  // If we have to perform on-the-fly quantization (with quantized weights and
  // float inputs) first we need to quantize the inputs. Allocate a temporary
  // buffer to store the intermediate quantized values.
  // Additionally, we allocate a temporary buffer to store the accumulated
  // quantized values prior to multiplication by the scaling factor.
  const bool is_hybrid =
      (input->type == kTfLiteFloat32 &&
       (filter->type == kTfLiteUInt8 || filter->type == kTfLiteInt8 ||
        filter->type == kTfLiteInt4 || filter->type == kTfLiteInt2));
  const bool is_sparse = filter->sparsity != nullptr;
  // The optimized 4-bit kernels, `EvalHybridDense4Bit` and `EvalBlockwise4Bit`,
  // run constant int4 filters with float input.
  const bool use_optimized_4bit =
      is_hybrid && filter->type == kTfLiteInt4 &&
      kernel_type == kGenericOptimized && IsConstantTensor(filter) &&
      batch_size && ((input_size / batch_size) % 2 == 0) &&
      num_units >= optimized_4bit::FilterWidth &&
      (input_size / batch_size) >= optimized_4bit::FilterDepth;
  // Only `EvalBlockwise4Bit` implements blockwise quantization. The other paths
  // read the legacy per-tensor scale, which is 0 for blockwise quantization,
  // and would silently compute zeros. No path implements other non-affine
  // quantization schemes.
  const TfLiteQuantizationType filter_quantization = filter->quantization.type;
  if (filter_quantization == kTfLiteBlockwiseQuantization) {
    TF_LITE_ENSURE_MSG(context, filter->type == kTfLiteInt4,
                       "FullyConnected only supports blockwise quantization "
                       "for int4 filters.");
    TF_LITE_ENSURE_MSG(
        context, use_optimized_4bit,
        "FullyConnected only supports blockwise quantized int4 filters that "
        "are constant, with float input, in the optimized kernel, with at "
        "least 4 output channels and an even input size of at least 32.");
    TF_LITE_ENSURE_OK(context, CheckBlockwiseBlocks(context, filter));
  } else if (filter_quantization != kTfLiteNoQuantization &&
             filter_quantization != kTfLiteAffineQuantization) {
    TF_LITE_KERNEL_LOG(
        context,
        "FullyConnected does not support %s quantization of its filter.",
        GetName(filter_quantization));
    return kTfLiteError;
  }
  if (is_hybrid) {
    if (filter->quantization.type == kTfLiteAffineQuantization) {
      const auto* affine_quantization =
          reinterpret_cast<TfLiteAffineQuantization*>(
              filter->quantization.params);
      if (affine_quantization && affine_quantization->scale &&
          affine_quantization->scale->size > 1) {
        TF_LITE_ENSURE_EQ(context, affine_quantization->quantized_dimension, 0);
        TF_LITE_ENSURE_EQ(context, affine_quantization->scale->size, num_units);
      }
    }
    // Use optimized implementation for 4bit
    if (use_optimized_4bit) {
      const int cols = input_size / batch_size;
      if (!data->op_data_4bit) {
        data->op_data_4bit = std::make_unique<optimized_4bit::OpData4Bit>();
      }
      data->op_data_4bit->batch_size = batch_size;
      for (int packed_rows = optimized_4bit::GetMaxSupportedRows();
           packed_rows > 0; packed_rows /= 2) {
        if (batch_size >= packed_rows) {
          data->op_data_4bit->rows_right = packed_rows;
          break;
        }
      }
      data->cached_row_sums_valid = false;
      data->cached_row_sums.clear();
      return PrepareImpl4Bit(context, node, optimized_4bit::FilterWidth,
                             data->op_data_4bit->rows_right,
                             optimized_4bit::FilterDepth, batch_size, cols,
                             num_units);
    }
    data->op_data_4bit.reset();
    const int expected_temporaries = is_sparse ? 6 : 5;
    if (node->temporaries == nullptr ||
        node->temporaries->size != expected_temporaries ||
        node->temporaries->data[0] != data->scratch_tensor_index) {
      TfLiteIntArrayFree(node->temporaries);
      node->temporaries = TfLiteIntArrayCreate(expected_temporaries);
      for (int i = 0; i < expected_temporaries; ++i) {
        node->temporaries->data[i] = data->scratch_tensor_index + i;
      }
    }
    data->compute_row_sums = true;

    TfLiteTensor* input_quantized;
    TF_LITE_ENSURE_OK(context, GetTemporarySafe(context, node, /*index=*/0,
                                                &input_quantized));
    input_quantized->type = kTfLiteInt8;
    input_quantized->allocation_type = kTfLiteArenaRw;

    if (input_quantized->bytes == 0 ||
        !TfLiteIntArrayEqual(input_quantized->dims, input->dims)) {
      TfLiteIntArray* input_quantized_size = TfLiteIntArrayCopy(input->dims);
      TF_LITE_ENSURE_OK(context, context->ResizeTensor(context, input_quantized,
                                                       input_quantized_size));
    }

    node->temporaries->data[1] = data->scratch_tensor_index + 1;
    TfLiteTensor* scaling_factors;
    TF_LITE_ENSURE_OK(context, GetTemporarySafe(context, node, /*index=*/1,
                                                &scaling_factors));
    scaling_factors->type = kTfLiteFloat32;
    scaling_factors->allocation_type = kTfLiteArenaRw;

    int scaling_dims[1] = {batch_size};
    if (!TfLiteIntArrayEqualsArray(scaling_factors->dims, 1, scaling_dims)) {
      TfLiteIntArray* scaling_factors_size = TfLiteIntArrayCreate(1);
      scaling_factors_size->data[0] = batch_size;
      TF_LITE_ENSURE_OK(context, context->ResizeTensor(context, scaling_factors,
                                                       scaling_factors_size));
    }

    node->temporaries->data[2] = data->scratch_tensor_index + 2;
    TfLiteTensor* accum_scratch;
    TF_LITE_ENSURE_OK(
        context, GetTemporarySafe(context, node, /*index=*/2, &accum_scratch));
    accum_scratch->type = kTfLiteInt32;
    accum_scratch->allocation_type = kTfLiteArenaRw;
    int accum_scratch_dims[2] = {num_units, batch_size};
    if (!TfLiteIntArrayEqualsArray(accum_scratch->dims, 2,
                                   accum_scratch_dims)) {
      TfLiteIntArray* accum_size = TfLiteIntArrayCreate(2);
      accum_size->data[0] = num_units;
      accum_size->data[1] = batch_size;
      TF_LITE_ENSURE_OK(
          context, context->ResizeTensor(context, accum_scratch, accum_size));
    }

    node->temporaries->data[3] = data->scratch_tensor_index + 3;
    TfLiteTensor* input_offsets;
    TF_LITE_ENSURE_OK(
        context, GetTemporarySafe(context, node, /*index=*/3, &input_offsets));
    input_offsets->type = kTfLiteInt32;
    input_offsets->allocation_type = kTfLiteArenaRw;
    if (!TfLiteIntArrayEqualsArray(input_offsets->dims, 1, scaling_dims)) {
      TfLiteIntArray* input_offsets_size = TfLiteIntArrayCreate(1);
      input_offsets_size->data[0] = batch_size;
      TF_LITE_ENSURE_OK(context, context->ResizeTensor(context, input_offsets,
                                                       input_offsets_size));
    }
    node->temporaries->data[4] = data->scratch_tensor_index + 4;
    TfLiteTensor* row_sums;
    TF_LITE_ENSURE_OK(context,
                      GetTemporarySafe(context, node, /*index=*/4, &row_sums));
    row_sums->type = kTfLiteInt32;
    row_sums->allocation_type = kTfLiteArenaRwPersistent;
    const bool cache_row_sums_in_op_data =
        !is_sparse && IsConstantTensor(filter);
    int row_sums_dims[1] = {cache_row_sums_in_op_data ? 0 : num_units};
    if (!TfLiteIntArrayEqualsArray(row_sums->dims, 1, row_sums_dims)) {
      TfLiteIntArray* row_sums_size = TfLiteIntArrayCreate(1);
      row_sums_size->data[0] = row_sums_dims[0];
      TF_LITE_ENSURE_OK(
          context, context->ResizeTensor(context, row_sums, row_sums_size));
    }
    if (!cache_row_sums_in_op_data) {
      data->cached_row_sums_valid = false;
      data->cached_row_sums.clear();
    }

    if (is_sparse) {
      data->ledger_initialized = false;
      node->temporaries->data[5] = data->scratch_tensor_index + 5;
      TfLiteTensor* filter_ledger =
          &context->tensors[node->temporaries->data[5]];
      auto status =
          CreateLedgerTensor(filter->sparsity, context, filter_ledger);
      if (status != kTfLiteOk) return status;
      // The sparse kernel reads one ledger row for each unit.
      TF_LITE_ENSURE_EQ(context, filter->sparsity->dim_metadata[0].dense_size,
                        num_units);
    }
  }

  // Resize output.
  return UpdateOutputSize(context, params, input, output, batch_size, num_units,
                          filter->dims->data[1]);
}

// Block size of the activation quantization in the a4w2 DRQ contracts. The
// contracts fix it rather than carrying it in the flatbuffer, so a filter whose
// contracting dimension is not a multiple of it does not describe a valid a4w2
// op.
constexpr int kA4W2BlockSize = 32;
// Inclusive bounds of the 4 bit activation storage.
constexpr float kA4W2ActQMin = -8.0f;
constexpr float kA4W2ActQMax = 7.0f;

// The a4w2 DRQ contracts this kernel implements, as named by the opaque
// `FullyConnectedOptions.quant_spec` payload. They share everything except
// where the 2 bit weight grid sits: a weight code `q` dequantizes to
// `(q + weight_offset) * per_channel_scale`.
//
// The offset is defined by the contract alone. The tensor-level zero point
// cannot carry it (a per-channel zero point is an integer, so it cannot hold
// the -0.5 of the centered grid), and `Prepare` requires the stored zero point
// to be 0 for every contract.
struct A4W2Contract {
  const char* name;
  float weight_offset;
};
constexpr A4W2Contract kA4W2Contracts[] = {
    // Centered int2: the grid sits between the integers, i.e. zero point -0.5,
    // giving `scale * {-1.5, -0.5, 0.5, 1.5}`.
    {"cint2_fp32_int4_e8m0_drq", 0.5f},
    // Plain int2: zero point 0, giving `scale * {-2, -1, 0, 1}`.
    {"int2_fp32_int4_e8m0_drq", 0.0f},
};

// The quantization contract named by `FullyConnectedOptions.quant_spec`.
struct QuantSpec {
  // The matching entry of `kA4W2Contracts`, or nullptr when the op carries no
  // `quant_spec` and uses standard FullyConnected quantization.
  const A4W2Contract* a4w2 = nullptr;
  float act_dilation = 0.0f;
};

// Parses `params->quant_spec`.
//
// schema.fbs requires that a runtime which does not understand the contract
// named in the payload *reject* the op rather than fall back to standard
// quantization semantics, because the standard semantics would produce
// plausible but wrong numbers. So an unrecognized or malformed spec is an
// error here, not a signal to ignore the field.
TfLiteStatus ParseQuantSpec(TfLiteContext* context,
                            const TfLiteFullyConnectedParams* params,
                            QuantSpec* quant_spec) {
  *quant_spec = QuantSpec();
  if (params->quant_spec == nullptr || params->quant_spec_size <= 0) {
    return kTfLiteOk;
  }

  const uint8_t* buffer = reinterpret_cast<const uint8_t*>(params->quant_spec);
  const size_t buffer_size = static_cast<size_t>(params->quant_spec_size);
  // The payload comes straight out of the model file, so it is untrusted.
  TF_LITE_ENSURE_MSG(context,
                     flexbuffers::VerifyBuffer(buffer, buffer_size,
                                               /*reuse_tracker=*/nullptr),
                     "FullyConnected quant_spec is not a valid flexbuffer.");

  const flexbuffers::Map map =
      flexbuffers::GetRoot(buffer, buffer_size).AsMap();
  const flexbuffers::String spec = map["spec"].AsString();
  const A4W2Contract* contract = nullptr;
  if (spec.c_str() != nullptr) {
    for (const A4W2Contract& candidate : kA4W2Contracts) {
      if (std::strcmp(spec.c_str(), candidate.name) == 0) {
        contract = &candidate;
        break;
      }
    }
  }
  if (contract == nullptr) {
    TF_LITE_KERNEL_LOG(
        context,
        "FullyConnected names quantization spec '%s', which this runtime does "
        "not implement. Refusing to fall back to standard quantization "
        "semantics.",
        spec.c_str() != nullptr ? spec.c_str() : "<not a string>");
    return kTfLiteError;
  }

  // `act_dilation` widens the denominator of the activation scale, so a
  // missing key, a NaN, or a value that drives `kA4W2ActQMax + act_dilation`
  // to zero or below would yield an infinite or NaN scale rather than an
  // error.
  const flexbuffers::Reference dilation = map["act_dilation"];
  if (!dilation.IsNumeric()) {
    TF_LITE_KERNEL_LOG(context, "%s requires a numeric 'act_dilation' entry.",
                       contract->name);
    return kTfLiteError;
  }
  const float dilation_value = dilation.AsFloat();
  if (!std::isfinite(dilation_value) || dilation_value < 0.0f) {
    TF_LITE_KERNEL_LOG(context,
                       "%s requires a finite, non-negative 'act_dilation'.",
                       contract->name);
    return kTfLiteError;
  }
  quant_spec->a4w2 = contract;
  quant_spec->act_dilation = dilation_value;
  return kTfLiteOk;
}

// FULLY_CONNECTED with a filter carrying N-D blockwise quantization
// (`kTfLiteBlockwiseQuantizationV2`).
//
// The [num_units, accum_depth] filter dequantizes block by block. With block
// shape `(bn, bk)`, element `(n, k)` belongs to block `(n / bn, k / bk)` and
// dequantizes as
//
//   filter[n, k] = scale[block] * (q[n, k] - zero_point[block])
//
// where scale / zero point extents of 1 broadcast, a missing zero point means
// 0, and the zero point may be fractional (e.g. -0.5 for a centered int2
// grid). The kernel consumes the quantized filter directly; it never
// materializes the dequantized filter. Two input / output contracts are
// supported:
//
// * Static range (SRQ): the input is int8 with per-tensor affine quantization.
//   The output is either int8 (per-tensor affine; optional int32 bias carries
//   its own affine scale, per-tensor or per output channel, zero point 0) or
//   float32 / float16 (optional float bias of the output type or float32).
// * Dynamic range (DRQ, hybrid): the input and output are float32, or both
//   float16. Each input row (one batch entry of `accum_depth` values) is
//   quantized to int8 on the fly with its own scale, like the other hybrid
//   kernels: symmetrically with scale `max(|x|) / 127` by default, or
//   asymmetrically over [-128, 127] with its own zero point when
//   `asymmetric_quantize_inputs` is set. The optional bias has the input type,
//   or is float32. Float16 values are widened to float32 for the computation,
//   and each output is computed in float32 and then converted to float16. With
//   `asymmetric_quantize_inputs`, rows containing NaN or infinity give
//   unspecified results, as in the other hybrid kernels.

namespace {

// Returns true if `tensor` has affine quantization with a single finite,
// positive scale and a zero point in the int8 range.
bool HasPerTensorInt8AffineQuantization(const TfLiteTensor* tensor) {
  if (tensor->quantization.type != kTfLiteAffineQuantization) return false;
  const auto* affine =
      static_cast<const TfLiteAffineQuantization*>(tensor->quantization.params);
  return affine != nullptr && affine->scale != nullptr &&
         affine->scale->size == 1 && tensor->params.scale > 0.0f &&
         std::isfinite(tensor->params.scale) &&
         tensor->params.zero_point >= std::numeric_limits<int8_t>::min() &&
         tensor->params.zero_point <= std::numeric_limits<int8_t>::max();
}

// Checks the bias of a FULLY_CONNECTED with a blockwise quantized filter: an
// int32 tensor of `num_units` elements, quantized per tensor or per output
// channel with finite, positive scales and zero points of 0.
TfLiteStatus ValidateBlockwiseFilterBias(TfLiteContext* context,
                                         const TfLiteTensor* bias,
                                         int num_units) {
  TF_LITE_ENSURE_TYPES_EQ(context, bias->type, kTfLiteInt32);
  TF_LITE_ENSURE_EQ(context, NumElements(bias), num_units);
  TF_LITE_ENSURE_EQ(context, bias->quantization.type,
                    kTfLiteAffineQuantization);
  const auto* affine =
      static_cast<const TfLiteAffineQuantization*>(bias->quantization.params);
  TF_LITE_ENSURE(context, affine != nullptr && affine->scale != nullptr);
  const int num_scales = affine->scale->size;
  TF_LITE_ENSURE(context, num_scales == 1 || num_scales == num_units);
  if (num_scales > 1) {
    TF_LITE_ENSURE_EQ(context, affine->quantized_dimension, 0);
  }
  for (int i = 0; i < num_scales; ++i) {
    const float scale = affine->scale->data[i];
    TF_LITE_ENSURE(context, scale > 0.0f && std::isfinite(scale));
  }
  TF_LITE_ENSURE_MSG(context, kTfLiteOk == VerifyQuantizationZeroPoint(bias, 0),
                     "FullyConnected with a blockwise filter requires a bias "
                     "zero point of 0.");
  return kTfLiteOk;
}

// Returns true if `type` is an input / output type of the dynamic range
// blockwise filter path.
bool IsDynamicRangeBlockwiseFilterType(TfLiteType type) {
  return type == kTfLiteFloat32 || type == kTfLiteFloat16;
}

// Checks the bias of a float-output FULLY_CONNECTED with a blockwise
// quantized filter: a tensor of `num_units` elements of the output type, or of
// float32 (e.g. after float16 casts around a float32 op are folded into it).
TfLiteStatus ValidateBlockwiseFilterFloatBias(TfLiteContext* context,
                                              const TfLiteTensor* bias,
                                              TfLiteType output_type,
                                              int num_units) {
  TF_LITE_ENSURE_MSG(
      context, bias->type == output_type || bias->type == kTfLiteFloat32,
      "FullyConnected with a blockwise filter and float output requires a bias "
      "of the output type or FLOAT32.");
  TF_LITE_ENSURE_EQ(context, NumElements(bias), num_units);
  return kTfLiteOk;
}

// Returns element `i` of a float32 or float16 tensor as a float.
float ReadFloatOrHalf(const TfLiteTensor* tensor, int64_t i) {
  if (tensor->type == kTfLiteFloat16) {
    return static_cast<float>(Eigen::numext::bit_cast<Eigen::half>(
        GetTensorData<TfLiteFloat16>(tensor)[i].data));
  }
  return GetTensorData<float>(tensor)[i];
}

// Returns true if `activation` is one of the fused activations the blockwise
// filter paths implement.
bool IsSupportedBlockwiseFilterActivation(TfLiteFusedActivation activation) {
  return activation == kTfLiteActNone || activation == kTfLiteActRelu ||
         activation == kTfLiteActReluN1To1 || activation == kTfLiteActRelu6;
}

TfLiteStatus PrepareBlockwiseFilter(
    TfLiteContext* context, TfLiteNode* node,
    const TfLiteBlockwiseQuantizationV2* filter_blockwise) {
  auto* params =
      reinterpret_cast<TfLiteFullyConnectedParams*>(node->builtin_data);
  OpData* data = reinterpret_cast<OpData*>(node->user_data);
  TF_LITE_ENSURE(context, node->inputs->size == 2 || node->inputs->size == 3);
  TF_LITE_ENSURE_EQ(context, node->outputs->size, 1);
  TF_LITE_ENSURE_EQ(context, params->weights_format,
                    kTfLiteFullyConnectedWeightsFormatDefault);
  // `CalculateActivationRangeQuantized` gives other activations the full
  // range, which would silently drop them.
  TF_LITE_ENSURE_MSG(context,
                     IsSupportedBlockwiseFilterActivation(params->activation),
                     "FullyConnected with a blockwise filter only supports "
                     "NONE, RELU, RELU_N1_TO_1 and RELU6 activations.");

  const TfLiteTensor* input;
  TF_LITE_ENSURE_OK(context, GetInputSafe(context, node, kInputTensor, &input));
  const TfLiteTensor* filter;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kWeightsTensor, &filter));
  const TfLiteTensor* bias =
      (node->inputs->size == 3)
          ? GetOptionalInputTensor(context, node, kBiasTensor)
          : nullptr;
  TfLiteTensor* output;
  TF_LITE_ENSURE_OK(context,
                    GetOutputSafe(context, node, kOutputTensor, &output));

  // An int8 input selects the static range contract (int8, float32 or float16
  // output) and a float32 or float16 input selects the dynamic range contract
  // (output type matching the input type).
  const bool is_dynamic_range = IsDynamicRangeBlockwiseFilterType(input->type);
  const bool is_float_output = IsDynamicRangeBlockwiseFilterType(output->type);
  TF_LITE_ENSURE_MSG(context, is_dynamic_range || input->type == kTfLiteInt8,
                     "FullyConnected with a blockwise filter requires an INT8 "
                     "(static range) or FLOAT32 / FLOAT16 (dynamic range) "
                     "input.");
  if (is_dynamic_range) {
    TF_LITE_ENSURE_TYPES_EQ(context, output->type, input->type);
  } else {
    TF_LITE_ENSURE_MSG(
        context, output->type == kTfLiteInt8 || is_float_output,
        "FullyConnected with a blockwise filter and INT8 input requires an "
        "INT8, FLOAT32 or FLOAT16 output.");
  }
  TF_LITE_ENSURE_MSG(
      context,
      filter->type == kTfLiteInt2 || filter->type == kTfLiteInt4 ||
          filter->type == kTfLiteUInt4 || filter->type == kTfLiteInt8 ||
          filter->type == kTfLiteUInt8 || filter->type == kTfLiteInt16,
      "FullyConnected with a blockwise filter requires an INT2, INT4, UINT4, "
      "INT8, UINT8 or INT16 filter.");
  if (!is_dynamic_range) {
    TF_LITE_ENSURE_MSG(
        context, HasPerTensorInt8AffineQuantization(input),
        "FullyConnected with a blockwise filter requires a per-tensor "
        "quantized input with a finite, positive scale and an int8 zero "
        "point.");
    if (!is_float_output) {
      TF_LITE_ENSURE_MSG(
          context, HasPerTensorInt8AffineQuantization(output),
          "FullyConnected with a blockwise filter requires a per-tensor "
          "quantized output with a finite, positive scale and an int8 zero "
          "point.");
    }
  }
  TF_LITE_ENSURE_MSG(
      context, filter->sparsity == nullptr,
      "FullyConnected with a blockwise filter does not support sparsity.");
  TF_LITE_ENSURE_EQ(context, NumDimensions(filter), 2);
  TF_LITE_ENSURE_OK(context, dequantize::ValidateBlockwiseQuantizationV2(
                                 context, filter, filter_blockwise));

  // The block parameters are read on every invocation, so they must not live
  // in the arena where a later op could overwrite them. Their data may not be
  // available yet for persistent tensors, so unlike
  // `ValidateBlockwiseQuantizationV2Buffers` (run in Eval) this does not check
  // it. The indices were bounds-checked by `ValidateBlockwiseQuantizationV2`.
  auto validate_params_tensor = [&](int index) -> TfLiteStatus {
    const TfLiteTensor* tensor = &context->tensors[index];
    TF_LITE_ENSURE_MSG(context, IsConstantOrPersistentTensor(tensor),
                       "FullyConnected blockwise filter scales and zero "
                       "points must be constant.");
    size_t required_bytes = 0;
    TF_LITE_ENSURE_OK(
        context, BytesRequired(tensor->type, tensor->dims->data,
                               tensor->dims->size, &required_bytes, context));
    TF_LITE_ENSURE(context, tensor->bytes >= required_bytes);
    return kTfLiteOk;
  };
  TF_LITE_ENSURE_OK(context, validate_params_tensor(filter_blockwise->scale));
  if (filter_blockwise->zero_point != kTfLiteOptionalTensor) {
    TF_LITE_ENSURE_OK(context,
                      validate_params_tensor(filter_blockwise->zero_point));
  }

  const int num_units = SizeOfDimension(filter, 0);
  const int accum_depth = SizeOfDimension(filter, 1);
  if (bias != nullptr) {
    TF_LITE_ENSURE_OK(
        context, is_float_output
                     ? ValidateBlockwiseFilterFloatBias(context, bias,
                                                        output->type, num_units)
                     : ValidateBlockwiseFilterBias(context, bias, num_units));
  }

  if (!is_float_output) {
    TF_LITE_ENSURE_STATUS(CalculateActivationRangeQuantized(
        context, params->activation, output, &data->output_activation_min,
        &data->output_activation_max));
    TF_LITE_ENSURE(context,
                   data->output_activation_min <= data->output_activation_max);
  }

  TF_LITE_ENSURE(context, NumDimensions(input) >= 1);
  int batch_size = 1;
  if (accum_depth == 0) {
    // Every row of the input is empty, so the rows are counted from the
    // leading dimensions rather than by dividing by the row size.
    int64_t rows = 1;
    for (int i = 0; i < NumDimensions(input) - 1; ++i) {
      rows *= SizeOfDimension(input, i);
      TF_LITE_ENSURE(context, rows <= std::numeric_limits<int>::max());
    }
    batch_size = static_cast<int>(rows);
  } else {
    const int64_t input_size = NumElements(input);
    TF_LITE_ENSURE_MSG(context, input_size % accum_depth == 0,
                       "FullyConnected input size is not a multiple of the "
                       "filter's input size.");
    TF_LITE_ENSURE(context,
                   input_size / accum_depth <= std::numeric_limits<int>::max());
    batch_size = static_cast<int>(input_size / accum_depth);
  }
  return UpdateOutputSize(context, params, input, output, batch_size, num_units,
                          accum_depth);
}

// A non-owning reference to a callable `void(int b, int n, double acc)` that
// receives the accumulator of output element (b, n). The callable has to
// outlive the reference.
class BlockwiseStoreRef {
 public:
  template <typename F>
  BlockwiseStoreRef(const F& store)  // NOLINT(google-explicit-constructor)
      : store_(&store), call_([](const void* store, int b, int n, double acc) {
          (*static_cast<const F*>(store))(b, n, acc);
        }) {}

  void operator()(int b, int n, double acc) const { call_(store_, b, n, acc); }

 private:
  const void* store_;
  void (*call_)(const void* store, int b, int n, double acc);
};

// Accumulates the blockwise FULLY_CONNECTED for one weight storage type and
// calls `store(b, n, acc)` with the accumulator of each output element, in
// units of the input scale. Input row `b` has zero point
// `row_zero_points[b]`, or `input_zero_point` if `row_zero_points` is null.
// The accumulation of each block is exact; it is scaled and summed in double.
//
// `store` is passed as a BlockwiseStoreRef rather than as a template parameter
// so that this is instantiated once per weight type, not once per weight type
// and caller.
template <typename WeightT>
void AccumulateBlockwiseFilter(
    const int8_t* input_data, int32_t input_zero_point,
    const int32_t* row_zero_points, const WeightT* weights, int batches,
    int num_units, int accum_depth, int unit_block_size, int depth_block_size,
    const std::vector<float>& scales, const std::vector<int64_t>& scale_strides,
    const std::vector<float>& zero_points,
    const std::vector<int64_t>& zero_point_strides, BlockwiseStoreRef store) {
  const int num_depth_blocks =
      (accum_depth == 0) ? 0 : (1 + (accum_depth - 1) / depth_block_size);
  std::vector<int32_t> centered_input(accum_depth);
  std::vector<int64_t> input_block_sums(num_depth_blocks);
  for (int b = 0; b < batches; ++b) {
    const int8_t* input_row =
        input_data + static_cast<int64_t>(b) * accum_depth;
    const int32_t row_zero_point =
        row_zero_points != nullptr ? row_zero_points[b] : input_zero_point;
    for (int kb = 0; kb < num_depth_blocks; ++kb) {
      const int k_start = kb * depth_block_size;
      const int k_end =
          k_start + std::min(depth_block_size, accum_depth - k_start);
      int64_t sum = 0;
      for (int k = k_start; k < k_end; ++k) {
        centered_input[k] = static_cast<int32_t>(input_row[k]) - row_zero_point;
        sum += centered_input[k];
      }
      input_block_sums[kb] = sum;
    }

    for (int n = 0; n < num_units; ++n) {
      const WeightT* weight_row =
          weights + static_cast<int64_t>(n) * accum_depth;
      const int unit_block = n / unit_block_size;
      const int64_t scale_base = unit_block * scale_strides[0];
      const int64_t zero_point_base = unit_block * zero_point_strides[0];
      double acc = 0.0;
      for (int kb = 0; kb < num_depth_blocks; ++kb) {
        const int k_start = kb * depth_block_size;
        const int k_end =
            k_start + std::min(depth_block_size, accum_depth - k_start);
        int64_t dot = 0;
        for (int k = k_start; k < k_end; ++k) {
          dot += static_cast<int64_t>(centered_input[k]) *
                 static_cast<int64_t>(weight_row[k]);
        }
        const double scale = scales[scale_base + kb * scale_strides[1]];
        const double zero_point =
            zero_points[zero_point_base + kb * zero_point_strides[1]];
        acc += scale * (static_cast<double>(dot) -
                        zero_point * static_cast<double>(input_block_sums[kb]));
      }
      store(b, n, acc);
    }
  }
}

// Quantizes each of the `batches` rows of `accum_depth` floats in `input` to
// int8 symmetrically with its own scale: `scale = max(|x|) / 127` and
// `q = clamp(round(x / scale), -127, 127)`, computed as `round(x * (127 /
// max(|x|)))` like `tensor_utils::PortableSymmetricQuantizeFloats`. An all-zero
// row gets scale 1. A NaN quantizes to 0.
void QuantizeRowsSymmetric(const float* input, int batches, int accum_depth,
                           int8_t* quantized, float* row_scales) {
  constexpr float kQMax = 127.0f;
  for (int b = 0; b < batches; ++b) {
    const float* row = input + static_cast<int64_t>(b) * accum_depth;
    int8_t* quantized_row = quantized + static_cast<int64_t>(b) * accum_depth;
    float max_abs = 0.0f;
    for (int k = 0; k < accum_depth; ++k) {
      max_abs = std::max(max_abs, std::abs(row[k]));
    }
    if (max_abs == 0.0f) {
      std::fill_n(quantized_row, accum_depth, 0);
      row_scales[b] = 1.0f;
      continue;
    }
    row_scales[b] = max_abs / kQMax;
    const float inverse_scale = kQMax / max_abs;
    for (int k = 0; k < accum_depth; ++k) {
      const float rounded = std::round(row[k] * inverse_scale);
      quantized_row[k] =
          std::isnan(rounded)
              ? 0
              : static_cast<int8_t>(std::clamp(rounded, -kQMax, kQMax));
    }
  }
}

// TODO(b/579571054): Cache the unpacked filter, block parameters and bias
// for constant filters and add an optimized path; this re-unpacks the filter
// on every invocation.
TfLiteStatus EvalBlockwiseFilter(
    TfLiteContext* context, const TfLiteFullyConnectedParams* params,
    const OpData* data, const TfLiteTensor* input, const TfLiteTensor* filter,
    const TfLiteBlockwiseQuantizationV2* filter_blockwise,
    const TfLiteTensor* bias, TfLiteTensor* output) {
  TF_LITE_ENSURE_OK(context, dequantize::ValidateBlockwiseQuantizationV2(
                                 context, filter, filter_blockwise));
  TF_LITE_ENSURE_OK(context, dequantize::ValidateBlockwiseQuantizationV2Buffers(
                                 context, filter, filter_blockwise));
  TF_LITE_ENSURE_EQ(context, NumDimensions(filter), 2);
  const bool is_dynamic_range = IsDynamicRangeBlockwiseFilterType(input->type);
  const bool is_float_output = IsDynamicRangeBlockwiseFilterType(output->type);
  TF_LITE_ENSURE(context, is_dynamic_range || input->type == kTfLiteInt8);
  if (is_dynamic_range) {
    TF_LITE_ENSURE_TYPES_EQ(context, output->type, input->type);
  } else {
    TF_LITE_ENSURE(context, output->type == kTfLiteInt8 || is_float_output);
  }
  const int num_units = SizeOfDimension(filter, 0);
  const int accum_depth = SizeOfDimension(filter, 1);
  TF_LITE_ENSURE(context, num_units > 0);
  const int64_t output_size = NumElements(output);
  TF_LITE_ENSURE_EQ(context, output_size % num_units, 0);
  const int batches = static_cast<int>(output_size / num_units);
  TF_LITE_ENSURE(context, NumElements(input) ==
                              static_cast<int64_t>(batches) * accum_depth);
  if (output_size == 0) {
    return kTfLiteOk;
  }
  TF_LITE_ENSURE(context, output->data.raw != nullptr);
  if (accum_depth > 0) {
    TF_LITE_ENSURE(context, input->data.raw != nullptr);
  }

  const TfLiteTensor* scale_tensor = &context->tensors[filter_blockwise->scale];
  const TfLiteTensor* zero_point_tensor = nullptr;
  if (filter_blockwise->zero_point != kTfLiteOptionalTensor) {
    zero_point_tensor = &context->tensors[filter_blockwise->zero_point];
  }
  const std::vector<float> scales =
      dequantize::ReadBlockwiseParamsAsFloat(scale_tensor);
  std::vector<float> zero_points = {0.0f};
  if (zero_point_tensor != nullptr) {
    zero_points = dequantize::ReadBlockwiseParamsAsFloat(zero_point_tensor);
  }
  const std::vector<int64_t> scale_strides =
      dequantize::GetBlockwiseParamsStrides(scale_tensor, /*rank=*/2);
  const std::vector<int64_t> zero_point_strides =
      dequantize::GetBlockwiseParamsStrides(zero_point_tensor, /*rank=*/2);

  dequantize::BlockwiseQuantizedValues filter_values;
  TF_LITE_ENSURE_OK(context, dequantize::GetBlockwiseQuantizedValues(
                                 context, filter, &filter_values));
  const int unit_block_size = filter_blockwise->block_shape->data[0];
  const int depth_block_size = filter_blockwise->block_shape->data[1];
  // Dispatches on the type rather than on which pointer is set: an empty
  // filter has null data.
  auto accumulate = [&](const int8_t* input_data, int32_t input_zero_point,
                        const int32_t* row_zero_points,
                        BlockwiseStoreRef store) {
    auto run = [&](const auto* weights) {
      AccumulateBlockwiseFilter(
          input_data, input_zero_point, row_zero_points, weights, batches,
          num_units, accum_depth, unit_block_size, depth_block_size, scales,
          scale_strides, zero_points, zero_point_strides, store);
    };
    switch (filter->type) {
      case kTfLiteUInt8:
        run(filter_values.uint8_data);
        break;
      case kTfLiteInt16:
        run(filter_values.int16_data);
        break;
      default:
        run(filter_values.int8_data);
        break;
    }
  };

  if (is_dynamic_range) {
    std::vector<float> bias_values;
    if (bias != nullptr) {
      TF_LITE_ENSURE_OK(context, ValidateBlockwiseFilterFloatBias(
                                     context, bias, input->type, num_units));
      TF_LITE_ENSURE(context, bias->data.raw != nullptr);
      bias_values.resize(num_units);
      for (int n = 0; n < num_units; ++n) {
        bias_values[n] = ReadFloatOrHalf(bias, n);
      }
    }
    float activation_min = 0.0f;
    float activation_max = 0.0f;
    CalculateActivationRange(params->activation, &activation_min,
                             &activation_max);

    std::vector<int8_t> quantized_input(static_cast<int64_t>(batches) *
                                        accum_depth);
    std::vector<float> row_scales(batches);
    const int64_t input_size = static_cast<int64_t>(batches) * accum_depth;
    // Float16 inputs are widened to float32 before quantization.
    std::vector<float> widened_input;
    const float* input_data = nullptr;
    if (input->type == kTfLiteFloat16) {
      widened_input.resize(input_size);
      for (int64_t i = 0; i < input_size; ++i) {
        widened_input[i] = ReadFloatOrHalf(input, i);
      }
      input_data = widened_input.data();
    } else {
      input_data = GetTensorData<float>(input);
    }
    std::vector<int32_t> row_zero_points;
    if (params->asymmetric_quantize_inputs) {
      row_zero_points.resize(batches);
      for (int b = 0; b < batches; ++b) {
        const int64_t offset = static_cast<int64_t>(b) * accum_depth;
        if (accum_depth == 0) {
          // `PortableAsymmetricQuantizeFloats` reads the first element of the
          // row.
          row_scales[b] = 1.0f;
          row_zero_points[b] = 0;
          continue;
        }
        // The portable implementation rather than the dispatched one, whose
        // optimized variants round differently, so that this reference path
        // gives the same results on every platform (like
        // `QuantizeRowsSymmetric`).
        tensor_utils::PortableAsymmetricQuantizeFloats(
            input_data + offset, accum_depth, quantized_input.data() + offset,
            &row_scales[b], &row_zero_points[b]);
      }
    } else {
      QuantizeRowsSymmetric(input_data, batches, accum_depth,
                            quantized_input.data(), row_scales.data());
    }
    const bool is_half_output = output->type == kTfLiteFloat16;
    accumulate(quantized_input.data(), /*input_zero_point=*/0,
               row_zero_points.empty() ? nullptr : row_zero_points.data(),
               [&](int b, int n, double acc) {
                 double value = acc * static_cast<double>(row_scales[b]);
                 if (!bias_values.empty()) {
                   value += static_cast<double>(bias_values[n]);
                 }
                 const float result = ActivationFunctionWithMinMax(
                     static_cast<float>(value), activation_min, activation_max);
                 const int64_t index = static_cast<int64_t>(b) * num_units + n;
                 if (is_half_output) {
                   GetTensorData<TfLiteFloat16>(output)[index].data =
                       Eigen::numext::bit_cast<uint16_t>(Eigen::half(result));
                 } else {
                   GetTensorData<float>(output)[index] = result;
                 }
               });
    return kTfLiteOk;
  }

  if (is_float_output) {
    std::vector<float> bias_values;
    if (bias != nullptr) {
      TF_LITE_ENSURE_OK(context, ValidateBlockwiseFilterFloatBias(
                                     context, bias, output->type, num_units));
      TF_LITE_ENSURE(context, bias->data.raw != nullptr);
      bias_values.resize(num_units);
      for (int n = 0; n < num_units; ++n) {
        bias_values[n] = ReadFloatOrHalf(bias, n);
      }
    }
    float activation_min = 0.0f;
    float activation_max = 0.0f;
    CalculateActivationRange(params->activation, &activation_min,
                             &activation_max);
    const double input_scale = static_cast<double>(input->params.scale);
    const bool is_half_output = output->type == kTfLiteFloat16;
    accumulate(GetTensorData<int8_t>(input), input->params.zero_point,
               /*row_zero_points=*/nullptr, [&](int b, int n, double acc) {
                 double value = acc * input_scale;
                 if (!bias_values.empty()) {
                   value += static_cast<double>(bias_values[n]);
                 }
                 const float result = ActivationFunctionWithMinMax(
                     static_cast<float>(value), activation_min, activation_max);
                 const int64_t index = static_cast<int64_t>(b) * num_units + n;
                 if (is_half_output) {
                   GetTensorData<TfLiteFloat16>(output)[index].data =
                       Eigen::numext::bit_cast<uint16_t>(Eigen::half(result));
                 } else {
                   GetTensorData<float>(output)[index] = result;
                 }
               });
    return kTfLiteOk;
  }

  const double output_scale = static_cast<double>(output->params.scale);
  std::vector<double> bias_over_output;
  if (bias != nullptr) {
    TF_LITE_ENSURE_OK(context,
                      ValidateBlockwiseFilterBias(context, bias, num_units));
    const int32_t* bias_data = GetTensorData<int32_t>(bias);
    TF_LITE_ENSURE(context, bias_data != nullptr);
    const auto* bias_affine =
        static_cast<const TfLiteAffineQuantization*>(bias->quantization.params);
    bias_over_output.resize(num_units);
    for (int n = 0; n < num_units; ++n) {
      const float bias_scale =
          bias_affine->scale->data[bias_affine->scale->size == 1 ? 0 : n];
      bias_over_output[n] = static_cast<double>(bias_data[n]) *
                            static_cast<double>(bias_scale) / output_scale;
    }
  }

  const double input_to_output_scale =
      static_cast<double>(input->params.scale) / output_scale;
  const double output_zero_point =
      static_cast<double>(output->params.zero_point);
  const double output_activation_min =
      static_cast<double>(data->output_activation_min);
  const double output_activation_max =
      static_cast<double>(data->output_activation_max);
  int8_t* output_data = GetTensorData<int8_t>(output);
  accumulate(GetTensorData<int8_t>(input), input->params.zero_point,
             /*row_zero_points=*/nullptr, [&](int b, int n, double acc) {
               double real_over_output = acc * input_to_output_scale;
               if (!bias_over_output.empty()) {
                 real_over_output += bias_over_output[n];
               }
               const double rounded =
                   std::round(real_over_output) + output_zero_point;
               int8_t* out = output_data + static_cast<int64_t>(b) * num_units;
               if (std::isnan(rounded)) {
                 out[n] = 0;
               } else {
                 out[n] = static_cast<int8_t>(static_cast<int32_t>(std::clamp(
                     rounded, output_activation_min, output_activation_max)));
               }
             });
  return kTfLiteOk;
}

}  // namespace

template <KernelType kernel_type>
TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  OpData* data = reinterpret_cast<OpData*>(node->user_data);
  if (data->scratch_tensor_index == -1) {
    context->AddTensors(context, /*tensors_to_add=*/6,
                        &data->scratch_tensor_index);
  }
  // Check for supported activation types.
  auto* params =
      reinterpret_cast<TfLiteFullyConnectedParams*>(node->builtin_data);
  const TfLiteTensor* filter;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kWeightsTensor, &filter));
  const TfLiteTensor* input;
  TF_LITE_ENSURE_OK(context, GetInputSafe(context, node, kInputTensor, &input));
  const bool is_quantized =
      ((filter->type == kTfLiteUInt8) || (filter->type == kTfLiteInt8) ||
       (filter->type == kTfLiteInt4) || (filter->type == kTfLiteInt2));
  const bool is_hybrid = is_quantized && (input->type == kTfLiteFloat32);

  // Validate the quantization contract here rather than in the eval paths:
  // only `EvalHybridDense` knows how to honor one, so a `quant_spec` on any
  // other path would otherwise be silently ignored.
  QuantSpec quant_spec;
  TF_LITE_ENSURE_OK(context, ParseQuantSpec(context, params, &quant_spec));
  if (const TfLiteBlockwiseQuantizationV2* filter_blockwise =
          dequantize::GetBlockwiseQuantizationV2(filter);
      filter_blockwise != nullptr) {
    TF_LITE_ENSURE_MSG(context, quant_spec.a4w2 == nullptr,
                       "An a4w2 DRQ quant_spec does not support blockwise "
                       "quantized filters.");
    return PrepareBlockwiseFilter(context, node, filter_blockwise);
  }
  if (quant_spec.a4w2 != nullptr) {
    TF_LITE_ENSURE_MSG(context, is_hybrid,
                       "An a4w2 DRQ quant_spec requires float input with a "
                       "quantized filter.");
    // `EvalHybrid` routes a sparse filter to `EvalHybridSparse`, which never
    // reaches `EvalHybridDense` and would therefore run standard sparse hybrid
    // math while ignoring the spec.
    TF_LITE_ENSURE_MSG(
        context, filter->sparsity == nullptr,
        "An a4w2 DRQ quant_spec does not support sparse filters.");
    // `is_hybrid` also admits uint8, int8 and int4 filters. `EvalA4W2DRQ`
    // rejects those too, but only once the graph is already being invoked.
    TF_LITE_ENSURE_MSG(context, filter->type == kTfLiteInt2,
                       "An a4w2 DRQ quant_spec requires a 2 bit filter.");
    TF_LITE_ENSURE_MSG(context, filter->dims->size == 2,
                       "An a4w2 DRQ quant_spec requires a rank 2 filter.");
    TF_LITE_ENSURE_MSG(context, filter->dims->data[1] % kA4W2BlockSize == 0,
                       "An a4w2 DRQ quant_spec requires the filter's input "
                       "size to be a multiple of the 32 element activation "
                       "block size.");
    // The weight offset comes from the contract, not from the stored zero
    // point, which the int2 check below therefore requires to be 0: anything
    // else means the producer and the contract disagree about the grid.
  }

  // Pie and hybrid path supports all kinds of fused activations, otherwise only
  // clipping activations are supported.
  if (!is_hybrid) {
    TF_LITE_ENSURE(context, params->activation == kTfLiteActNone ||
                                params->activation == kTfLiteActRelu ||
                                params->activation == kTfLiteActReluN1To1 ||
                                params->activation == kTfLiteActRelu6);
  }
  // The hybrid kernels (float input) and the int4 and int2 kernels don't apply
  // filter zero points.
  if (is_hybrid || filter->type == kTfLiteInt4 || filter->type == kTfLiteInt2) {
    TF_LITE_ENSURE_MSG(
        context,
        kTfLiteOk == VerifyQuantizationZeroPoint(filter, /*expected_value=*/0),
        "Unsupported filter quantization zero-point value.");
  }
  if (filter->quantization.type == kTfLiteBlockwiseQuantization) {
    TF_LITE_ENSURE_OK(context,
                      CheckBlockwiseZeroPointsAreZero(context, filter));
  }
  return PrepareImpl(context, node, kernel_type);
}

TfLiteStatus EvalA4W2DRQ(TfLiteContext* context,
                         TfLiteFullyConnectedParams* params,
                         const TfLiteTensor* input, const TfLiteTensor* filter,
                         const TfLiteTensor* bias, TfLiteTensor* output,
                         const QuantSpec& quant_spec) {
  TF_LITE_ENSURE(context, quant_spec.a4w2 != nullptr);
  const float act_dilation = quant_spec.act_dilation;
  const float weight_offset = quant_spec.a4w2->weight_offset;
  // This kernel is selected by an opaque `quant_spec` string rather than by the
  // tensor types, so nothing upstream has checked that the operands match what
  // the spec describes. Everything the loops below rely on is verified here;
  // in particular the 2 bit unpack would read four times past the end of the
  // filter buffer if the filter were int8.
  TF_LITE_ENSURE_TYPES_EQ(context, input->type, kTfLiteFloat32);
  TF_LITE_ENSURE_TYPES_EQ(context, output->type, kTfLiteFloat32);
  TF_LITE_ENSURE_TYPES_EQ(context, filter->type, kTfLiteInt2);
  if (bias != nullptr) {
    TF_LITE_ENSURE_TYPES_EQ(context, bias->type, kTfLiteFloat32);
  }
  TF_LITE_ENSURE_EQ(context, filter->dims->size, 2);

  const int input_size = filter->dims->data[1];
  const int num_units = filter->dims->data[0];
  TF_LITE_ENSURE(context, input_size > 0);
  TF_LITE_ENSURE(context, num_units > 0);
  TF_LITE_ENSURE_MSG(context, input_size % kA4W2BlockSize == 0,
                     "An a4w2 DRQ quant_spec requires the filter's input "
                     "size to be a multiple of the 32 element activation "
                     "block size.");

  const int total_input_size = input->bytes / sizeof(float);
  TF_LITE_ENSURE_MSG(context, total_input_size % input_size == 0,
                     "An a4w2 DRQ quant_spec requires the input size to be a "
                     "whole number of rows.");
  const int batch_size = total_input_size / input_size;
  if (bias != nullptr) {
    TF_LITE_ENSURE_EQ(context, NumElements(bias), num_units);
  }
  TF_LITE_ENSURE_EQ(context, NumElements(output), batch_size * num_units);

  if (bias) {
    tensor_utils::VectorBatchVectorAssign(GetTensorData<float>(bias), num_units,
                                          batch_size,
                                          GetTensorData<float>(output));
  } else {
    std::fill_n(GetTensorData<float>(output), batch_size * num_units, 0.0f);
  }

  const size_t num_filter_elements =
      static_cast<size_t>(num_units) * input_size;
  auto unpacked_filter = std::make_unique<int8_t[]>(num_filter_elements);
  tflite::tensor_utils::UnpackPackedIntToInt8(
      GetTensorData<int8_t>(filter), num_filter_elements,
      /*bit_width=*/2, unpacked_filter.get());

  // The contract is per-channel on the output dimension. Checked directly
  // rather than through `VerifyPerChannelQuantization`, which logs an error of
  // its own when the tensor is not affine quantized and which rejects a
  // one-element scale array, i.e. a legitimate single output channel filter.
  TF_LITE_ENSURE_EQ(context, filter->quantization.type,
                    kTfLiteAffineQuantization);
  const auto* affine_quantization =
      reinterpret_cast<TfLiteAffineQuantization*>(filter->quantization.params);
  TF_LITE_ENSURE(context, affine_quantization != nullptr);
  TF_LITE_ENSURE(context, affine_quantization->scale != nullptr);
  TF_LITE_ENSURE_MSG(
      context, affine_quantization->scale->size == num_units,
      "An a4w2 DRQ quant_spec requires one weight scale per output channel.");
  const float* per_channel_scale_ptr = affine_quantization->scale->data;

  const float* input_ptr = GetTensorData<float>(input);
  float* output_ptr = GetTensorData<float>(output);

  const int num_blocks = input_size / kA4W2BlockSize;

  std::vector<int8_t> q_act(input_size);
  std::vector<float> act_scales(num_blocks);

  for (int b = 0; b < batch_size; ++b) {
    const float* in_row = input_ptr + b * input_size;
    float* out_row = output_ptr + b * num_units;

    for (int blk = 0; blk < num_blocks; ++blk) {
      const float* block_ptr = in_row + blk * kA4W2BlockSize;
      float max_abs = 0.0f;
      for (int k = 0; k < kA4W2BlockSize; ++k) {
        max_abs = std::max(max_abs, std::abs(block_ptr[k]));
      }
      float raw_scale = max_abs / (kA4W2ActQMax + act_dilation);
      if (raw_scale <= 0.0f) raw_scale = 1.0f;
      float scale = std::exp2(std::ceil(std::log2(raw_scale)));
      act_scales[blk] = scale;

      for (int k = 0; k < kA4W2BlockSize; ++k) {
        float q = std::nearbyint(block_ptr[k] / scale);
        q = std::clamp(q, kA4W2ActQMin, kA4W2ActQMax);
        q_act[blk * kA4W2BlockSize + k] = static_cast<int8_t>(q);
      }
    }

    for (int out_c = 0; out_c < num_units; ++out_c) {
      const int8_t* w_row = unpacked_filter.get() + out_c * input_size;
      const float s_w = per_channel_scale_ptr[out_c];

      double acc = 0.0;
      for (int blk = 0; blk < num_blocks; ++blk) {
        const int8_t* a_blk = q_act.data() + blk * kA4W2BlockSize;
        const int8_t* w_blk = w_row + blk * kA4W2BlockSize;
        const float s_a = act_scales[blk];

        float blk_sum = 0.0f;
        for (int k = 0; k < kA4W2BlockSize; ++k) {
          blk_sum += static_cast<float>(a_blk[k]) *
                     (static_cast<float>(w_blk[k]) + weight_offset);
        }
        acc += static_cast<double>(s_a) * static_cast<double>(s_w) *
               static_cast<double>(blk_sum);
      }
      out_row[out_c] += static_cast<float>(acc);
    }
  }

  tensor_utils::ApplyActivationToVector(output_ptr, batch_size * num_units,
                                        params->activation, output_ptr);

  return kTfLiteOk;
}

TfLiteStatus EvalHybridDense(
    TfLiteContext* context, TfLiteNode* node,
    TfLiteFullyConnectedParams* params, OpData* data, const TfLiteTensor* input,
    const TfLiteTensor* filter, const TfLiteTensor* bias,
    TfLiteTensor* input_quantized, TfLiteTensor* scaling_factors,
    TfLiteTensor* accum_scratch, TfLiteTensor* row_sums,
    TfLiteTensor* input_offsets, TfLiteTensor* output) {
  QuantSpec quant_spec;
  TF_LITE_ENSURE_OK(context, ParseQuantSpec(context, params, &quant_spec));
  if (quant_spec.a4w2 != nullptr) {
    return EvalA4W2DRQ(context, params, input, filter, bias, output,
                       quant_spec);
  }

  int total_input_size = 1;
  for (int i = 0; i < input->dims->size; i++) {
    total_input_size *= input->dims->data[i];
  }

  const int input_size = filter->dims->data[1];
  const int batch_size = total_input_size / filter->dims->data[1];
  const int num_units = filter->dims->data[0];

  // Output = bias if bias tensor exists.
  if (bias) {
    tensor_utils::VectorBatchVectorAssign(GetTensorData<float>(bias), num_units,
                                          batch_size,
                                          GetTensorData<float>(output));
  } else {
    std::fill_n(GetTensorData<float>(output), batch_size * num_units, 0.0f);
  }

  // Save matrix multiplication computation for all zero input.
  if (tensor_utils::IsZeroVector(GetTensorData<float>(input),
                                 total_input_size)) {
    tensor_utils::ApplyActivationToVector(
        GetTensorData<float>(output), batch_size * num_units,
        params->activation, GetTensorData<float>(output));
    return kTfLiteOk;
  }

  // Quantize input from float to uint8 + quantization params (scaling factor).
  float* scaling_factors_ptr = GetTensorData<float>(scaling_factors);
  int32_t* input_offset_ptr = GetTensorData<int32_t>(input_offsets);
  int8_t* quant_data = GetTensorData<int8_t>(input_quantized);
  const int8_t* filter_data = nullptr;
  std::unique_ptr<int8_t[]> unpacked_filter_data = nullptr;
  // Unoptimized 4-bit implementation. Ideally use EvalHybridDenseInt4 instead.
  if (filter->type == kTfLiteInt4) {
    const size_t bytes_unpacked = filter->bytes * 2;
    unpacked_filter_data = std::make_unique<int8_t[]>(bytes_unpacked);
    tflite::tensor_utils::UnpackPackedIntToInt8(
        GetTensorData<int8_t>(filter), GetTensorShape(filter).FlatSize(),
        /*bit_width=*/4, unpacked_filter_data.get());
    filter_data = unpacked_filter_data.get();
  } else if (filter->type == kTfLiteInt2) {
    const size_t bytes_unpacked = filter->bytes * 4;
    unpacked_filter_data = std::make_unique<int8_t[]>(bytes_unpacked);
    tflite::tensor_utils::UnpackPackedIntToInt8(
        GetTensorData<int8_t>(filter), GetTensorShape(filter).FlatSize(),
        /*bit_width=*/2, unpacked_filter_data.get());
    filter_data = unpacked_filter_data.get();
  } else {
    filter_data = GetTensorData<int8_t>(filter);
  }
  const float* input_ptr = GetTensorData<float>(input);
  tensor_utils::BatchQuantizeFloats(
      input_ptr, batch_size, input_size, quant_data, scaling_factors_ptr,
      input_offset_ptr, params->asymmetric_quantize_inputs);

  float* per_channel_scale_ptr = nullptr;
  if (VerifyPerChannelQuantization(context, filter) == kTfLiteOk) {
    //  Per channel quantization.
    const auto* affine_quantization =
        reinterpret_cast<TfLiteAffineQuantization*>(
            filter->quantization.params);
    TF_LITE_ENSURE_EQ(context, affine_quantization->quantized_dimension, 0);
    TF_LITE_ENSURE_EQ(
        context, affine_quantization->scale->size,
        filter->dims->data[affine_quantization->quantized_dimension]);
    per_channel_scale_ptr = affine_quantization->scale->data;
  } else {
    // Per tensor quantization.
    for (int b = 0; b < batch_size; ++b) {
      // Incorporate scaling of the filter
      scaling_factors_ptr[b] *= filter->params.scale;
    }
  }

  // Compute output += weight * quantized_input
  const bool use_cached_row_sums =
      IsConstantTensor(filter) && filter->data.raw != nullptr;
  int32_t* row_sums_ptr = nullptr;
  bool compute_row_sums = data->compute_row_sums;
  if (use_cached_row_sums) {
    const bool cache_hit =
        data->cached_row_sums_valid &&
        data->cached_row_sums_filter_ptr == filter->data.raw &&
        data->cached_row_sums.size() == static_cast<size_t>(num_units) &&
        data->cached_row_sums_accum_depth == input_size &&
        data->cached_row_sums_filter_type == filter->type;
    if (cache_hit) {
      compute_row_sums = false;
    } else {
      data->cached_row_sums.resize(num_units);
      data->cached_row_sums_valid = false;
      compute_row_sums = true;
    }
    row_sums_ptr = data->cached_row_sums.data();
  } else {
    row_sums_ptr = GetTensorData<int32_t>(row_sums);
  }
  int32_t* scratch = GetTensorData<int32_t>(accum_scratch);
  tensor_utils::MatrixBatchVectorMultiplyAccumulate(
      filter_data, num_units, input_size, quant_data, scaling_factors_ptr,
      batch_size, GetTensorData<float>(output), per_channel_scale_ptr,
      input_offset_ptr, scratch, row_sums_ptr, &compute_row_sums,
      CpuBackendContext::GetFromContext(context));
  if (use_cached_row_sums && !compute_row_sums &&
      !data->cached_row_sums_valid) {
    data->cached_row_sums_filter_ptr = filter->data.raw;
    data->cached_row_sums_accum_depth = input_size;
    data->cached_row_sums_filter_type = filter->type;
    data->cached_row_sums_valid = true;
  }
  data->compute_row_sums = compute_row_sums;

  // Apply activation function to floats.
  tensor_utils::ApplyActivationToVector(
      GetTensorData<float>(output), batch_size * num_units, params->activation,
      GetTensorData<float>(output));
  return kTfLiteOk;
}

void EvalSparseHybridImpl(TfLiteContext* context, TfLiteNode* node,
                          TfLiteFullyConnectedParams* params, OpData* data,
                          const TfLiteTensor* input, const TfLiteTensor* filter,
                          const TfLiteTensor* bias, int thread_start,
                          int thread_end, TfLiteTensor* input_quantized,
                          TfLiteTensor* scaling_factors,
                          TfLiteTensor* accum_scratch, TfLiteTensor* row_sums,
                          TfLiteTensor* input_offsets, TfLiteTensor* output) {
  ruy::profiler::ScopeLabel label("FullyConnected");
  ruy::profiler::ScopeLabel inner_label("Sparse Hybrid Kernel");
  const auto& input_shape = GetTensorShape(input);
  const auto& output_shape = GetTensorShape(output);
  const auto& filter_shape = GetTensorShape(filter);
  const int input_dims_count = input_shape.DimensionsCount();
  const int output_dims_count = output_shape.DimensionsCount();
  const int filter_dims_count = filter_shape.DimensionsCount();
  const int batch_size = thread_end - thread_start;
  const int input_depth = MatchingDim(filter_shape, filter_dims_count - 1,
                                      input_shape, input_dims_count - 1);
  const int output_depth = MatchingDim(filter_shape, filter_dims_count - 2,
                                       output_shape, output_dims_count - 1);
  const int per_thread_input_size = batch_size * input_depth;

  const float* per_thread_input =
      GetTensorData<float>(input) + thread_start * input_depth;
  float* per_thread_output =
      GetTensorData<float>(output) + thread_start * output_depth;

  // Output = bias if bias tensor exists.
  if (bias) {
    tensor_utils::VectorBatchVectorAssign(GetTensorData<float>(bias),
                                          output_depth, batch_size,
                                          per_thread_output);
  } else {
    std::fill_n(per_thread_output, batch_size * output_depth, 0.0f);
  }

  // Save matrix multiplication computation for all zero input.
  if (tensor_utils::IsZeroVector(per_thread_input, per_thread_input_size)) {
    tensor_utils::ApplyActivationToVector(
        per_thread_output, batch_size * output_depth, params->activation,
        per_thread_output);
    return;
  }

  // Quantize input from float to uint8 + quantization params (scaling factor).
  float* scaling_factors_ptr =
      GetTensorData<float>(scaling_factors) + thread_start;
  int32_t* input_offset_ptr = nullptr;
  int32_t* row_sums_ptr = nullptr;
  if (params->asymmetric_quantize_inputs) {
    input_offset_ptr = GetTensorData<int32_t>(input_offsets) + thread_start;
    row_sums_ptr = GetTensorData<int32_t>(row_sums);
  }
  int8_t* quant_data =
      GetTensorData<int8_t>(input_quantized) + thread_start * input_depth;
  tensor_utils::BatchQuantizeFloats(per_thread_input, batch_size, input_depth,
                                    quant_data, scaling_factors_ptr,
                                    input_offset_ptr,
                                    params->asymmetric_quantize_inputs);
  float* per_channel_scale_ptr = nullptr;
  if (VerifyPerChannelQuantization(context, filter) == kTfLiteOk) {
    //  Per channel quantization.
    const auto* affine_quantization =
        reinterpret_cast<TfLiteAffineQuantization*>(
            filter->quantization.params);
    per_channel_scale_ptr = affine_quantization->scale->data;
  } else {
    // Per tensor quantization.
    for (int b = 0; b < batch_size; ++b) {
      // Incorporate scaling of the filter.
      scaling_factors_ptr[b] *= filter->params.scale;
    }
  }

  if (params->asymmetric_quantize_inputs) {
    float* per_thread_output_ptr = per_thread_output;
    for (int b = 0; b < batch_size; ++b) {
      const float scaled_zp = scaling_factors_ptr[b] * input_offset_ptr[b];
      for (int row = 0; row < output_depth; ++row) {
        float scale = scaled_zp;
        if (per_channel_scale_ptr) {
          scale *= per_channel_scale_ptr[row];
        }
        *per_thread_output_ptr++ -= scale * row_sums_ptr[row];
      }
    }
  }

  // Compute output += weight * quantized_input
  TfLiteTensor* filter_ledger = &context->tensors[node->temporaries->data[5]];
  tensor_utils::SparseMatrixBatchVectorMultiplyAccumulate(
      GetTensorData<int8_t>(filter), GetTensorData<uint8_t>(filter_ledger),
      output_depth, input_depth, quant_data, scaling_factors_ptr, batch_size,
      per_thread_output, per_channel_scale_ptr);

  // Apply activation function to floats.
  tensor_utils::ApplyActivationToVector(per_thread_output,
                                        batch_size * output_depth,
                                        params->activation, per_thread_output);
}

struct SparseHybridFullyConnectedTask : cpu_backend_threadpool::Task {
  SparseHybridFullyConnectedTask(
      TfLiteContext* context, TfLiteNode* node,
      TfLiteFullyConnectedParams* params, OpData* data,
      const TfLiteTensor* input, const TfLiteTensor* filter,
      const TfLiteTensor* bias, const int thread_start, const int thread_end,
      TfLiteTensor* input_quantized, TfLiteTensor* scaling_factors,
      TfLiteTensor* accum_scratch, TfLiteTensor* row_sums,
      TfLiteTensor* input_offsets, TfLiteTensor* output)
      : context(context),
        node(node),
        params(params),
        data(data),
        input(input),
        filter(filter),
        bias(bias),
        thread_start(thread_start),
        thread_end(thread_end),
        input_quantized(input_quantized),
        scaling_factors(scaling_factors),
        accum_scratch(accum_scratch),
        row_sums(row_sums),
        input_offsets(input_offsets),
        output(output) {}

  void Run() override {
    EvalSparseHybridImpl(context, node, params, data, input, filter, bias,
                         thread_start, thread_end, input_quantized,
                         scaling_factors, accum_scratch, row_sums,
                         input_offsets, output);
  }

 private:
  TfLiteContext* context;
  TfLiteNode* node;
  TfLiteFullyConnectedParams* params;
  OpData* data;
  const TfLiteTensor* input;
  const TfLiteTensor* filter;
  const TfLiteTensor* bias;
  const int thread_start;
  const int thread_end;
  TfLiteTensor* input_quantized;
  TfLiteTensor* scaling_factors;
  TfLiteTensor* accum_scratch;
  TfLiteTensor* row_sums;
  TfLiteTensor* input_offsets;
  TfLiteTensor* output;
};

inline int8_t SignExtendInt4(int8_t value) { return (value ^ 0x8) - 8; }

TfLiteStatus EvalBlockwise4Bit(
    TfLiteContext* context, TfLiteNode* node,
    TfLiteFullyConnectedParams* params, OpData* data, const TfLiteTensor* input,
    const TfLiteTensor* filter, const TfLiteTensor* bias,
    TfLiteTensor* input_quantized, TfLiteTensor* scaling_factors,
    TfLiteTensor* accum_scratch, TfLiteTensor* input_offsets,
    TfLiteTensor* output) {
  const auto quantization_params =
      static_cast<const TfLiteBlockwiseQuantization*>(
          filter->quantization.params);

  const size_t blocksize = quantization_params->blocksize;
  const size_t input_channels = filter->dims->data[1];
  const size_t output_channels = filter->dims->data[0];
  const size_t batch_size = NumElements(input) / input_channels;
  const size_t num_blocks = input_channels / blocksize;
  const TfLiteTensor& scale = context->tensors[quantization_params->scale];
  int num_scales = NumElements(&scale);
  std::vector<float> dequantized_scale(num_scales, 0);
  const Eigen::half* half_data = reinterpret_cast<const Eigen::half*>(
      GetTensorData<TfLiteFloat16>(&scale));
  reference_ops::Dequantize(GetTensorShape(&scale), half_data,
                            GetTensorShape(&scale), dequantized_scale.data());
  float* output_ptr = GetTensorData<float>(output);
  memset(output_ptr, 0, NumElements(output) * sizeof(float));
  std::vector<int8_t> quant_data(NumElements(input));
  std::vector<float> input_scales(batch_size);
  std::vector<int32_t> input_zero_points(batch_size);

  const float* input_ptr = GetTensorData<float>(input);
  tensor_utils::BatchQuantizeFloats(input_ptr, batch_size, input_channels,
                                    quant_data.data(), input_scales.data(),
                                    input_zero_points.data(),
                                    /*do_asymmetric=*/true);

  const float* bias_data = nullptr;
  if (bias) {
    bias_data = GetTensorData<float>(bias);
  }
  const size_t k2 = (input_channels + 1) & 0xFFFFFFFFFFFFFFFE;
  const uint8_t* kernel = GetTensorData<uint8_t>(filter);
  for (size_t mi = 0; mi < batch_size; mi++) {
    for (size_t ni = 0; ni < output_channels; ni++) {
      float kfsum = 0.0;
      for (size_t bi = 0; bi < num_blocks; bi++) {
        int32_t ksum = 0;
        int32_t c_ref_acc = 0;
        for (size_t ki = 0; ki < blocksize; ki++) {
          const size_t k_index = bi * blocksize + ki;
          const size_t nb_index = (ni * k2 + k_index) / 2;
          const int8_t k_value = int8_t(
              (k_index % 2 == 0) ? (kernel[nb_index] & static_cast<int8_t>(0xF))
                                 : (kernel[nb_index] >> 4));
          const int32_t kernel_value = SignExtendInt4(k_value);
          ksum += kernel_value;
          c_ref_acc +=
              static_cast<int32_t>(quant_data[mi * input_channels + k_index]) *
              static_cast<float>(kernel_value);
        }
        size_t scale_index = ni * num_blocks + bi;
        float scale = dequantized_scale[scale_index];
        output_ptr[mi * output_channels + ni] += c_ref_acc * scale;
        kfsum += scale * ksum;
      }
      output_ptr[mi * output_channels + ni] -= (input_zero_points[mi] * kfsum);
      output_ptr[mi * output_channels + ni] *= input_scales[mi];
      if (bias_data != nullptr) {
        output_ptr[mi * output_channels + ni] += bias_data[ni];
      }
    }
  }
  tensor_utils::ApplyActivationToVector(output_ptr, NumElements(output),
                                        params->activation, output_ptr);
  return kTfLiteOk;
}

TfLiteStatus EvalHybridDense4Bit(
    TfLiteContext* context, TfLiteNode* node,
    TfLiteFullyConnectedParams* params, OpData* data, const TfLiteTensor* input,
    const TfLiteTensor* filter, const TfLiteTensor* bias,
    TfLiteTensor* input_quantized, TfLiteTensor* scaling_factors,
    TfLiteTensor* accum_scratch, TfLiteTensor* input_offsets,
    TfLiteTensor* output) {
  float* scaling_factors_ptr = GetTensorData<float>(scaling_factors);
  int8_t* quant_data = GetTensorData<int8_t>(input_quantized);
  int32_t* input_offset_ptr = GetTensorData<int32_t>(input_offsets);
  const int batch_size = data->op_data_4bit->batch_size;
  const int output_depth = filter->dims->data[0];
  const int cols = filter->dims->data[1];
  const int rhs_width = data->op_data_4bit->rows_right;
  const int depth = optimized_4bit::FilterDepth;
  const int lhs_width = optimized_4bit::FilterWidth;
  const CheckedInt<int> rounded_rows =
      CheckedInt<int>(output_depth) + (lhs_width - 1);
  const CheckedInt<int> rounded_cols = CheckedInt<int>(cols) + (depth - 1);
  const CheckedInt<int> rounded_batch =
      CheckedInt<int>(batch_size) + (rhs_width - 1);
  TF_LITE_ENSURE(context, !rounded_rows.Overflow() &&
                              !rounded_cols.Overflow() &&
                              !rounded_batch.Overflow());
  const int lhs_layout_rows = rounded_rows.Value() & ~(lhs_width - 1);
  const int lhs_layout_cols = rounded_cols.Value() & ~(depth - 1);
  const int rhs_layout_rows = rounded_batch.Value() & ~(rhs_width - 1);
  const int rhs_layout_cols = lhs_layout_cols;
  const int dst_layout_rows = rhs_layout_rows;
  const int dst_layout_cols = lhs_layout_rows;
  if (data->op_data_4bit->needs_prepack) {
    const CheckedInt<int> checked_weight_size =
        (CheckedInt<int>(lhs_layout_rows) * lhs_layout_cols) / 2;
    const CheckedInt<int> checked_required_size =
        checked_weight_size + optimized_4bit::kDefaultAlignmentPadding;
    TF_LITE_ENSURE(context, !checked_required_size.Overflow());
    const int required_size = checked_required_size.Value();
    data->op_data_4bit->AllocatePackedRegion(required_size);
    const int8_t* weight_ptr = GetTensorData<int8_t>(filter);
    optimized_4bit::api::Prepack(data->op_data_4bit->prepacked_cache,
                                 weight_ptr, lhs_layout_rows, lhs_layout_cols,
                                 output_depth, cols, lhs_width, depth);
    data->op_data_4bit->needs_prepack = false;
#ifdef MADV_PAGEOUT
    // After prepacking, we will never use the weights from the model file. Mark
    // them with MADV_PAGEOUT so the kernel can reclaim the pages, decreasing
    // the resident memory size.
    //
    // This is Linux specific. There is no effect on other platforms (e.g. on
    // Windows, but possibly other POSIX platforms!). It requires a minimum
    // Kernel version of 5.4 - on older kernels the call will return with an
    // error, but we ignore it. The kernel might also ignore this hint.
    //
    // Note, due to rounding the pointer up (which is necessary due to madvise
    // requiring an address that aligns with the page size), the first partial
    // page will not be reclaimed. Madvise also rounds the end of the hinted
    // range down, so the last partial page is also unaffected. Because of this
    // behavior, on average one memory page (usually 4 kiB) per buffer holding 4
    // bit data will not be paged out.
    const int weight_size = checked_weight_size.Value();
    static const uintptr_t pagesize = sysconf(_SC_PAGESIZE);
    int8_t* up_aligned_ptr = reinterpret_cast<int8_t*>(
        ((reinterpret_cast<uintptr_t>(weight_ptr) + pagesize - 1) / pagesize) *
        pagesize);
    const auto rounding_size = up_aligned_ptr - weight_ptr;
    madvise(up_aligned_ptr, weight_size - rounding_size, MADV_PAGEOUT);
#endif
  }

  std::vector<float> filter_scales(lhs_layout_rows, filter->params.scale);
  auto* filter_params =
      reinterpret_cast<TfLiteAffineQuantization*>(filter->quantization.params);
  if (filter_params && filter_params->scale && filter_params->scale->size > 0) {
    if (filter_params->scale->size == 1) {
      std::fill(filter_scales.begin(), filter_scales.end(),
                filter_params->scale->data[0]);
    } else {
      TF_LITE_ENSURE_EQ(context, filter_params->quantized_dimension, 0);
      TF_LITE_ENSURE_EQ(context, filter_params->scale->size, output_depth);
      for (int i = 0; i < filter_params->scale->size; i++) {
        filter_scales[i] = filter_params->scale->data[i];
      }
    }
  }
  optimized_4bit::api::BatchQuantizeFloats4Bit(
      GetTensorData<float>(input), batch_size, cols, quant_data,
      scaling_factors_ptr, rhs_width, depth, input_offset_ptr);
  const float* bias_ptr =
      bias != nullptr ? GetTensorData<float>(bias) : nullptr;
  optimized_4bit::api::AssignBiasAndComputeOffsets(
      input_offset_ptr, scaling_factors_ptr, filter_scales.data(), bias_ptr,
      GetTensorData<float>(output), output_depth, batch_size);
  const uint8_t* lhs = data->op_data_4bit->prepacked_cache;
  int32_t* dst = GetTensorData<int32_t>(accum_scratch);
  optimized_4bit::api::RunAndUnpack(
      data->op_data_4bit->rows_right, lhs, quant_data, dst, output_depth,
      batch_size, lhs_layout_rows, lhs_layout_cols, rhs_layout_rows,
      rhs_layout_cols, dst_layout_rows, dst_layout_cols,
      GetTensorData<float>(output), scaling_factors_ptr, filter_scales.data());
  tensor_utils::ApplyActivationToVector(
      GetTensorData<float>(output), batch_size * output_depth,
      params->activation, GetTensorData<float>(output));
  return kTfLiteOk;
}

TfLiteStatus EvalHybrid(TfLiteContext* context, TfLiteNode* node,
                        TfLiteFullyConnectedParams* params, OpData* data,
                        const TfLiteTensor* input, const TfLiteTensor* filter,
                        const TfLiteTensor* bias, TfLiteTensor* input_quantized,
                        TfLiteTensor* scaling_factors,
                        TfLiteTensor* accum_scratch, TfLiteTensor* row_sums,
                        TfLiteTensor* input_offsets, TfLiteTensor* output) {
  const auto& output_shape = GetTensorShape(output);
  CpuBackendContext* cpu_backend_context =
      CpuBackendContext::GetFromContext(context);
  const bool is_dense = filter->sparsity == nullptr;
  if (is_dense) {
    return EvalHybridDense(context, node, params, data, input, filter, bias,
                           input_quantized, scaling_factors, accum_scratch,
                           row_sums, input_offsets, output);
  }

  TfLiteTensor* filter_ledger = &context->tensors[node->temporaries->data[5]];
  if (!data->ledger_initialized) {
    TF_LITE_ENSURE_OK(
        context, PopulateLedgerData(filter->sparsity, context,
                                    GetTensorData<uint8_t>(filter_ledger)));
    data->ledger_initialized = true;
  }

  // The multi-threaded kernel slices the workload along the batch dimension. If
  // there's not enough batches of data, the number of threads used is equal to
  // the batch size.
  // TODO(b/173442777): If needed, we can improve this later with slicing along
  // the row dimension of the weight.
  const int max_threads = cpu_backend_context->max_num_threads();
  const int batches =
      FlatSizeSkipDim(output_shape, output_shape.DimensionsCount() - 1);
  const int thread_count = std::max(1, std::min(batches, max_threads));
  if (params->asymmetric_quantize_inputs && data->compute_row_sums) {
    // Precompute row sums.
    static const int kBlockSize = 16;
    const uint8_t* ledger_ptr = GetTensorData<uint8_t>(filter_ledger);
    const int8_t* row_ptr = GetTensorData<int8_t>(filter);
    const int output_depth = filter->dims->data[0];
    int32_t* row_sums_ptr = GetTensorData<int32_t>(row_sums);
    for (int row = 0; row < output_depth; ++row) {
      int32_t row_sum = 0;
      int num_nonzero_blocks = *ledger_ptr++;
      for (int i = 0; i < num_nonzero_blocks; ++i, ++ledger_ptr) {
        for (int c = 0; c < kBlockSize; c++) {
          row_sum += (*row_ptr++);
        }
      }
      row_sums_ptr[row] = row_sum;
    }
    data->compute_row_sums = false;
  }
  std::vector<SparseHybridFullyConnectedTask> tasks;
  tasks.reserve(thread_count);
  int thread_start = 0;
  for (int i = 0; i < thread_count; ++i) {
    // This makes sure the workload is relatively balanced when batches is not
    // a multiple of thread_count. The first mod(batches, thread_count) tasks
    // need to process one more batch than the rest.
    int thread_end = thread_start + batches / thread_count;
    if (i < batches % thread_count) thread_end++;

    tasks.emplace_back(context, node, params, data, input, filter, bias,
                       thread_start, thread_end, input_quantized,
                       scaling_factors, accum_scratch, row_sums, input_offsets,
                       output);
    thread_start = thread_end;
  }
  cpu_backend_threadpool::Execute(tasks.size(), tasks.data(),
                                  cpu_backend_context);
  return kTfLiteOk;
}

namespace {
template <KernelType kernel_type>
void FullyConnectedInt8(const OpData* data, const TfLiteTensor* input,
                        const TfLiteTensor* filter, const int8_t* filter_data,
                        const TfLiteTensor* bias, TfLiteTensor* output,
                        CpuBackendContext* cpu_backend_context) {
  FullyConnectedParams op_params;
  op_params.input_offset = -input->params.zero_point;
  op_params.weights_offset = -filter->params.zero_point;
  op_params.output_offset = output->params.zero_point;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;
  op_params.lhs_cacheable = IsConstantTensor(filter);
  op_params.rhs_cacheable = IsConstantTensor(input);

  if (kernel_type == kReference) {
    reference_integer_ops::FullyConnected(
        op_params, GetTensorShape(input), GetTensorData<int8_t>(input),
        GetTensorShape(filter), filter_data, GetTensorShape(bias),
        GetTensorData<int32_t>(bias), GetTensorShape(output),
        input->params.scale, output->params.scale, filter->params.scale,
        GetTensorData<int8_t>(output));
  } else {
    optimized_integer_ops::FullyConnected(
        op_params, GetTensorShape(input), GetTensorData<int8_t>(input),
        GetTensorShape(filter), filter_data, GetTensorShape(bias),
        GetTensorData<int32_t>(bias), GetTensorShape(output),
        GetTensorData<int8_t>(output), cpu_backend_context);
  }
}

template <KernelType kernel_type>
void FullyConnectedInt16(const OpData* data, const TfLiteTensor* input,
                         const TfLiteTensor* filter, const int8_t* filter_data,
                         const TfLiteTensor* bias, TfLiteTensor* output) {
  FullyConnectedParams op_params;
  op_params.input_offset = -input->params.zero_point;
  op_params.weights_offset = -filter->params.zero_point;
  op_params.output_offset = output->params.zero_point;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;

  if (data->quantized_bias_type == kTfLiteInt32) {
    reference_integer_ops::FullyConnected(
        op_params, GetTensorShape(input), GetTensorData<int16_t>(input),
        GetTensorShape(filter), filter_data, GetTensorShape(bias),
        GetTensorData<int32_t>(bias), GetTensorShape(output),
        input->params.scale, output->params.scale, filter->params.scale,
        GetTensorData<int16_t>(output));
  } else {
    reference_integer_ops::FullyConnected(
        op_params, GetTensorShape(input), GetTensorData<int16_t>(input),
        GetTensorShape(filter), filter_data, GetTensorShape(bias),
        GetTensorData<int64_t>(bias), GetTensorShape(output),
        input->params.scale, output->params.scale, filter->params.scale,
        GetTensorData<int16_t>(output));
  }
}

template <typename BiasType>
TfLiteStatus FullyConnectedInt16FilterInt16Impl(
    TfLiteContext* context, const FullyConnectedParams& op_params,
    const int16_t* input_data, const RuntimeShape& filter_shape,
    const int16_t* filter_data, const BiasType* bias_data,
    const RuntimeShape& output_shape, int16_t* output_data) {
  const int32_t input_offset = op_params.input_offset;
  const int32_t filter_offset = op_params.weights_offset;
  const int32_t output_offset = op_params.output_offset;
  const int32_t output_activation_min = op_params.quantized_activation_min;
  const int32_t output_activation_max = op_params.quantized_activation_max;
  CheckedFullyConnectedIndexing indexing;
  TF_LITE_ENSURE_OK(context,
                    GetCheckedFullyConnectedIndexing(context, filter_shape,
                                                     output_shape, &indexing));
  const size_t output_depth = indexing.output_depth;
  const size_t accum_depth = indexing.accum_depth;

  for (int b = 0; b < indexing.batches; ++b) {
    const size_t input_row_offset = static_cast<size_t>(b) * accum_depth;
    const size_t output_row_offset = static_cast<size_t>(b) * output_depth;
    for (int out_c = 0; out_c < indexing.output_depth; ++out_c) {
      const size_t filter_row_offset = static_cast<size_t>(out_c) * accum_depth;
      int64_t acc = 0;
      for (size_t depth_index = 0; depth_index < accum_depth; ++depth_index) {
        const int64_t input_val = input_data[input_row_offset + depth_index];
        const int64_t filter_val = filter_data[filter_row_offset + depth_index];
        acc += (filter_val + filter_offset) * (input_val + input_offset);
      }
      if (bias_data) {
        acc += bias_data[out_c];
      }
      int32_t acc_scaled = MultiplyByQuantizedMultiplier(
          acc, op_params.output_multiplier, op_params.output_shift);
      acc_scaled += output_offset;
      acc_scaled = std::max(acc_scaled, output_activation_min);
      acc_scaled = std::min(acc_scaled, output_activation_max);
      output_data[output_row_offset + static_cast<size_t>(out_c)] =
          static_cast<int16_t>(acc_scaled);
    }
  }
  return kTfLiteOk;
}

template <typename BiasType>
TfLiteStatus FullyConnectedInt16FilterInt16(TfLiteContext* context,
                                            const OpData* data,
                                            const TfLiteTensor* input,
                                            const TfLiteTensor* filter,
                                            const TfLiteTensor* bias,
                                            TfLiteTensor* output) {
  FullyConnectedParams op_params;
  op_params.input_offset = -input->params.zero_point;
  op_params.weights_offset = -filter->params.zero_point;
  op_params.output_offset = output->params.zero_point;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;

  return FullyConnectedInt16FilterInt16Impl(
      context, op_params, GetTensorData<int16_t>(input), GetTensorShape(filter),
      GetTensorData<int16_t>(filter),
      bias ? GetTensorData<BiasType>(bias) : nullptr, GetTensorShape(output),
      GetTensorData<int16_t>(output));
}

template <KernelType kernel_type>
void FullyConnectedPerChannelInt8(const OpData* data, const TfLiteTensor* input,
                                  const TfLiteTensor* filter,
                                  const int8_t* filter_data,
                                  const TfLiteTensor* bias,
                                  TfLiteTensor* output,
                                  CpuBackendContext* cpu_backend_context) {
  // FullyConnectedPerChannel ops spec is that weights are symmetric.
  // op_params.weights_offset is not set (filter.params.zero_point is not used),
  // since it will be always assumed to be 0.
  FullyConnectedParams op_params;
  op_params.input_offset = -input->params.zero_point;
  op_params.output_offset = output->params.zero_point;
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;
  op_params.lhs_cacheable = IsConstantTensor(filter);
  op_params.rhs_cacheable = IsConstantTensor(input);

  if (kernel_type == kReference) {
    const auto* affine_quantization =
        reinterpret_cast<TfLiteAffineQuantization*>(
            filter->quantization.params);
    const float* filter_scales = affine_quantization->scale->data;
    reference_integer_ops::FullyConnectedPerChannel(
        op_params, GetTensorShape(input), GetTensorData<int8_t>(input),
        GetTensorShape(filter), filter_data, GetTensorShape(bias),
        GetTensorData<int32_t>(bias), GetTensorShape(output),
        input->params.scale, output->params.scale, filter_scales,
        GetTensorData<int8_t>(output));
  } else {
    optimized_integer_ops::FullyConnectedPerChannel(
        op_params, data->per_channel_output_multiplier.data(),
        data->per_channel_output_shift.data(), GetTensorShape(input),
        GetTensorData<int8_t>(input), GetTensorShape(filter), filter_data,
        GetTensorShape(bias), GetTensorData<int32_t>(bias),
        GetTensorShape(output), GetTensorData<int8_t>(output),
        cpu_backend_context);
  }
}

template <typename BiasType>
TfLiteStatus FullyConnectedPerChannelInt16FilterInt16Impl(
    TfLiteContext* context, const FullyConnectedParams& op_params,
    const int32_t* output_multiplier, const int* output_shift,
    const int16_t* input_data, const RuntimeShape& filter_shape,
    const int16_t* filter_data, const BiasType* bias_data,
    const RuntimeShape& output_shape, int16_t* output_data) {
  const int32_t input_offset = op_params.input_offset;
  const int32_t output_offset = op_params.output_offset;
  const int32_t output_activation_min = op_params.quantized_activation_min;
  const int32_t output_activation_max = op_params.quantized_activation_max;
  CheckedFullyConnectedIndexing indexing;
  TF_LITE_ENSURE_OK(context,
                    GetCheckedFullyConnectedIndexing(context, filter_shape,
                                                     output_shape, &indexing));
  const size_t output_depth = indexing.output_depth;
  const size_t accum_depth = indexing.accum_depth;

  for (int b = 0; b < indexing.batches; ++b) {
    const size_t input_row_offset = static_cast<size_t>(b) * accum_depth;
    const size_t output_row_offset = static_cast<size_t>(b) * output_depth;
    for (int out_c = 0; out_c < indexing.output_depth; ++out_c) {
      const size_t filter_row_offset = static_cast<size_t>(out_c) * accum_depth;
      int64_t acc = 0;
      for (size_t depth_index = 0; depth_index < accum_depth; ++depth_index) {
        const int64_t input_val = input_data[input_row_offset + depth_index];
        const int64_t filter_val = filter_data[filter_row_offset + depth_index];
        acc += filter_val * (input_val + input_offset);
      }
      if (bias_data) {
        acc += bias_data[out_c];
      }
      int32_t acc_scaled = MultiplyByQuantizedMultiplier(
          acc, output_multiplier[out_c], output_shift[out_c]);
      acc_scaled += output_offset;
      acc_scaled = std::max(acc_scaled, output_activation_min);
      acc_scaled = std::min(acc_scaled, output_activation_max);
      output_data[output_row_offset + static_cast<size_t>(out_c)] =
          static_cast<int16_t>(acc_scaled);
    }
  }
  return kTfLiteOk;
}

template <typename BiasType>
TfLiteStatus FullyConnectedPerChannelInt16FilterInt16(
    TfLiteContext* context, const OpData* data, const TfLiteTensor* input,
    const TfLiteTensor* filter, const TfLiteTensor* bias,
    TfLiteTensor* output) {
  FullyConnectedParams op_params;
  op_params.input_offset = -input->params.zero_point;
  op_params.output_offset = output->params.zero_point;
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;

  return FullyConnectedPerChannelInt16FilterInt16Impl(
      context, op_params, data->per_channel_output_multiplier.data(),
      data->per_channel_output_shift.data(), GetTensorData<int16_t>(input),
      GetTensorShape(filter), GetTensorData<int16_t>(filter),
      bias ? GetTensorData<BiasType>(bias) : nullptr, GetTensorShape(output),
      GetTensorData<int16_t>(output));
}

template <KernelType kernel_type>
void FullyConnectedPerChannelInt16(
    const OpData* data, const TfLiteTensor* input, const TfLiteTensor* filter,
    const int8_t* filter_data, const TfLiteTensor* bias, TfLiteTensor* output) {
  // FullyConnectedPerChannel ops spec is that weights are symmetric.
  // op_params.weights_offset is not set (filter.params.zero_point is not used),
  // since it will be always assumed to be 0.
  FullyConnectedParams op_params;
  op_params.input_offset = -input->params.zero_point;
  op_params.output_offset = output->params.zero_point;
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;
  const auto* affine_quantization =
      reinterpret_cast<TfLiteAffineQuantization*>(filter->quantization.params);
  const float* filter_scales = affine_quantization->scale->data;

  if (data->quantized_bias_type == kTfLiteInt32) {
    reference_integer_ops::FullyConnectedPerChannel(
        op_params, GetTensorShape(input), GetTensorData<int16_t>(input),
        GetTensorShape(filter), filter_data, GetTensorShape(bias),
        GetTensorData<int32_t>(bias), GetTensorShape(output),
        input->params.scale, output->params.scale, filter_scales,
        GetTensorData<int16_t>(output));
  } else {
    reference_integer_ops::FullyConnectedPerChannel(
        op_params, GetTensorShape(input), GetTensorData<int16_t>(input),
        GetTensorShape(filter), filter_data, GetTensorShape(bias),
        GetTensorData<int64_t>(bias), GetTensorShape(output),
        input->params.scale, output->params.scale, filter_scales,
        GetTensorData<int16_t>(output));
  }
}

}  // namespace

// Verifies that sparsity values are valid given input/weight/output.
bool VerifySparsity(const RuntimeShape& weights_shape,
                    const RuntimeShape& input_shape,
                    const RuntimeShape& output_shape,
                    const TfLiteSparsity* sparsity) {
  if (sparsity == nullptr || !SupportedSparsityFormat(*sparsity)) {
    return false;
  }
  const int weights_dims_count = weights_shape.DimensionsCount();
  const int output_dims_count = output_shape.DimensionsCount();
  const int w0_size = sparsity->dim_metadata[0].dense_size;
  const int accum_depth = weights_shape.Dims(weights_dims_count - 1);
  const int output_elements = output_shape.FlatSize();
  const int input_elements = input_shape.FlatSize();
  const int batches = FlatSizeSkipDim(output_shape, output_dims_count - 1);
  const int output_depth = MatchingDim(weights_shape, weights_dims_count - 2,
                                       output_shape, output_dims_count - 1);
  const int max_batch_index = batches - 1;
  const int max_output = max_batch_index * output_depth + w0_size;
  const int max_batch_depth = accum_depth * max_batch_index;

  // Verify output size is enough.
  if (output_elements < max_output) return false;

  // In the block sparse formats an index names a block of
  // `dim_metadata[2].dense_size` consecutive input elements.
  const int block_size =
      sparsity->dim_metadata_size == kDimMetadataSizeBlockSparse
          ? sparsity->dim_metadata[2].dense_size
          : 1;
  if (block_size < 1) return false;

  // Verify index from sparse in input is valid.
  for (int i = 0; i < sparsity->dim_metadata[1].array_indices->size; ++i) {
    const int64_t index = sparsity->dim_metadata[1].array_indices->data[i];
    if (index < 0 ||
        input_elements < max_batch_depth + (index + 1) * block_size) {
      return false;
    }
  }
  return true;
}

template <KernelType kernel_type>
TfLiteStatus EvalQuantized(TfLiteContext* context, TfLiteNode* node,
                           TfLiteFullyConnectedParams* params, OpData* data,
                           const TfLiteTensor* input,
                           const TfLiteTensor* filter, const TfLiteTensor* bias,
                           TfLiteTensor* output) {
  const bool is_per_channel = data->per_channel_output_multiplier.size() > 1;
  int32_t input_offset = -input->params.zero_point;
  int32_t filter_offset = -filter->params.zero_point;
  int32_t output_offset = output->params.zero_point;
  // Only the Pie path supports quantized models and float inputs/outputs.
  if (input->type == kTfLiteFloat32) {
    TfLiteTensor* input_quantized;
    TF_LITE_ENSURE_OK(context, GetTemporarySafe(context, node, /*index=*/0,
                                                &input_quantized));
    TfLiteTensor* scaling_factors;
    TF_LITE_ENSURE_OK(context, GetTemporarySafe(context, node, /*index=*/1,
                                                &scaling_factors));
    TfLiteTensor* accum_scratch;
    TF_LITE_ENSURE_OK(
        context, GetTemporarySafe(context, node, /*index=*/2, &accum_scratch));
    TfLiteTensor* input_offsets;
    TF_LITE_ENSURE_OK(
        context, GetTemporarySafe(context, node, /*index=*/3, &input_offsets));
    if (data->op_data_4bit) {
      switch (filter->quantization.type) {
        case kTfLiteAffineQuantization:
          return EvalHybridDense4Bit(context, node, params, data, input, filter,
                                     bias, input_quantized, scaling_factors,
                                     accum_scratch, input_offsets, output);
        case kTfLiteBlockwiseQuantization:
          return EvalBlockwise4Bit(context, node, params, data, input, filter,
                                   bias, input_quantized, scaling_factors,
                                   accum_scratch, input_offsets, output);
        default:
          return kTfLiteError;
      }
    }
    TfLiteTensor* row_sums;
    TF_LITE_ENSURE_OK(context,
                      GetTemporarySafe(context, node, /*index=*/4, &row_sums));
    return EvalHybrid(context, node, params, data, input, filter, bias,
                      input_quantized, scaling_factors, accum_scratch, row_sums,
                      input_offsets, output);
  } else {
    FullyConnectedParams op_params;
    op_params.input_offset = input_offset;
    op_params.weights_offset = filter_offset;
    op_params.output_offset = output_offset;
    op_params.output_multiplier = data->output_multiplier;
    op_params.output_shift = data->output_shift;
    op_params.quantized_activation_min = data->output_activation_min;
    op_params.quantized_activation_max = data->output_activation_max;
    op_params.lhs_cacheable = IsConstantTensor(filter);
    op_params.rhs_cacheable = IsConstantTensor(input);
    switch (output->type) {
      case kTfLiteUInt8:
        if (kernel_type == kReference) {
          TF_LITE_ENSURE(context, filter->type != kTfLiteInt4);
          TF_LITE_ENSURE(context, filter->type != kTfLiteInt2);
          reference_ops::FullyConnected(
              op_params, GetTensorShape(input), GetTensorData<uint8_t>(input),
              GetTensorShape(filter), GetTensorData<uint8_t>(filter),
              GetTensorShape(bias), GetTensorData<int32_t>(bias),
              GetTensorShape(output), input->params.scale, output->params.scale,
              filter->params.scale, GetTensorData<uint8_t>(output));
        } else {
          optimized_ops::FullyConnected(
              op_params, GetTensorShape(input), GetTensorData<uint8_t>(input),
              GetTensorShape(filter), GetTensorData<uint8_t>(filter),
              GetTensorShape(bias), GetTensorData<int32_t>(bias),
              GetTensorShape(output), GetTensorData<uint8_t>(output),
              CpuBackendContext::GetFromContext(context));
        }
        break;
      case kTfLiteInt8:
        if (filter->sparsity != nullptr) {
          const TfLiteSparsity& sparsity = *filter->sparsity;
          const auto input_shape = GetTensorShape(input);
          const auto filter_shape = GetTensorShape(filter);
          const auto output_shape = GetTensorShape(output);
          const auto bias_shape = GetTensorShape(bias);
          if (filter_offset != 0) {
            TF_LITE_KERNEL_LOG(context,
                               "Quantized and sparse fully-connected format "
                               "supports symmetric weight quantization only.");
            return kTfLiteError;
          }
          if (!SupportedSparsityFormat(sparsity) ||
              !VerifySparsity(filter_shape, input_shape, output_shape,
                              &sparsity)) {
            TF_LITE_KERNEL_LOG(
                context,
                "Invalid quantized and sparse fully-connected format.");
            return kTfLiteError;
          }
          // Int4/Int2 support for sparse filter tensor is currently not
          // supported
          TF_LITE_ENSURE(context, filter->type != kTfLiteInt4);
          TF_LITE_ENSURE(context, filter->type != kTfLiteInt2);
          if (sparsity.dim_metadata_size == kDimMetadataSizeBlockSparse &&
              sparsity.dim_metadata[2].dense_size == 16) {
            // Block sparse with block size of 1x16.
            optimized_ops::FullyConnectedSparseWeight1x16(
                sparsity, op_params, input_shape, GetTensorData<int8_t>(input),
                filter_shape, GetTensorData<int8_t>(filter),
                data->per_channel_output_multiplier.data(),
                data->per_channel_output_shift.data(), bias_shape,
                GetTensorData<int32_t>(bias), output_shape,
                GetTensorData<int8_t>(output),
                CpuBackendContext::GetFromContext(context));
          } else {
            TF_LITE_KERNEL_LOG(
                context, "Unsupported sparse fully-connected weight format.");
            return kTfLiteError;
          }
        } else {
          const int8_t* filter_data;
          std::unique_ptr<int8_t[]> unpacked_filter_data = nullptr;
          if (filter->type == kTfLiteInt4) {
            const size_t bytes_unpacked = filter->bytes * 2;
            unpacked_filter_data = std::make_unique<int8_t[]>(bytes_unpacked);
            tflite::tensor_utils::UnpackPackedIntToInt8(
                GetTensorData<int8_t>(filter),
                GetTensorShape(filter).FlatSize(), /*bit_width=*/4,
                unpacked_filter_data.get());
            filter_data = unpacked_filter_data.get();
          } else if (filter->type == kTfLiteInt2) {
            const size_t bytes_unpacked = filter->bytes * 4;
            unpacked_filter_data = std::make_unique<int8_t[]>(bytes_unpacked);
            tflite::tensor_utils::UnpackPackedIntToInt8(
                GetTensorData<int8_t>(filter),
                GetTensorShape(filter).FlatSize(), /*bit_width=*/2,
                unpacked_filter_data.get());
            filter_data = unpacked_filter_data.get();
          } else {
            filter_data = GetTensorData<int8_t>(filter);
          }
          is_per_channel ? FullyConnectedPerChannelInt8<kernel_type>(
                               data, input, filter, filter_data, bias, output,
                               CpuBackendContext::GetFromContext(context))
                         : FullyConnectedInt8<kernel_type>(
                               data, input, filter, filter_data, bias, output,
                               CpuBackendContext::GetFromContext(context));
        }
        break;
      case kTfLiteInt16:
        if (input->type == kTfLiteInt16) {
          if (filter->type == kTfLiteInt16) {
            if (filter->sparsity != nullptr) {
              TF_LITE_KERNEL_LOG(
                  context,
                  "Sparse int16 fully-connected weights are not supported.");
              return kTfLiteError;
            }
            const bool use_int64_bias =
                data->quantized_bias_type == kTfLiteInt64;
            if (use_int64_bias) {
              TF_LITE_ENSURE_OK(
                  context,
                  is_per_channel
                      ? FullyConnectedPerChannelInt16FilterInt16<int64_t>(
                            context, data, input, filter, bias, output)
                      : FullyConnectedInt16FilterInt16<int64_t>(
                            context, data, input, filter, bias, output));
            } else {
              TF_LITE_ENSURE_OK(
                  context,
                  is_per_channel
                      ? FullyConnectedPerChannelInt16FilterInt16<int32_t>(
                            context, data, input, filter, bias, output)
                      : FullyConnectedInt16FilterInt16<int32_t>(
                            context, data, input, filter, bias, output));
            }
          } else {
            // To avoid 32bit accum overflow, it enables RUY only
            // when zero_point is 0.
            bool has_non_zero_point = input->params.zero_point ||
                                      filter->params.zero_point ||
                                      output->params.zero_point;

            const int8_t* filter_data;
            std::unique_ptr<int8_t[]> unpacked_filter_data = nullptr;
            if (filter->type == kTfLiteInt4) {
              const size_t bytes_unpacked = filter->bytes * 2;
              unpacked_filter_data = std::make_unique<int8_t[]>(bytes_unpacked);
              tflite::tensor_utils::UnpackPackedIntToInt8(
                  GetTensorData<int8_t>(filter),
                  GetTensorShape(filter).FlatSize(), /*bit_width=*/4,
                  unpacked_filter_data.get());
              filter_data = unpacked_filter_data.get();
            } else if (filter->type == kTfLiteInt2) {
              const size_t bytes_unpacked = filter->bytes * 4;
              unpacked_filter_data = std::make_unique<int8_t[]>(bytes_unpacked);
              tflite::tensor_utils::UnpackPackedIntToInt8(
                  GetTensorData<int8_t>(filter),
                  GetTensorShape(filter).FlatSize(), /*bit_width=*/2,
                  unpacked_filter_data.get());
              filter_data = unpacked_filter_data.get();
            } else {
              filter_data = GetTensorData<int8_t>(filter);
            }

            if (kernel_type == kReference || has_non_zero_point ||
                (bias && bias->type == kTfLiteInt64) ||
                data->quantized_bias_type == kTfLiteInt64) {
              is_per_channel
                  ? FullyConnectedPerChannelInt16<kernel_type>(
                        data, input, filter, filter_data, bias, output)
                  : FullyConnectedInt16<kernel_type>(data, input, filter,
                                                     filter_data, bias, output);
            } else {
              is_per_channel
                  ? optimized_integer_ops::FullyConnectedPerChannel(
                        op_params, data->per_channel_output_multiplier.data(),
                        data->per_channel_output_shift.data(),
                        GetTensorShape(input), GetTensorData<int16_t>(input),
                        GetTensorShape(filter), filter_data,
                        GetTensorShape(bias), GetTensorData<int32_t>(bias),
                        GetTensorShape(output), GetTensorData<int16_t>(output),
                        CpuBackendContext::GetFromContext(context))
                  : optimized_integer_ops::FullyConnected(
                        op_params, GetTensorShape(input),
                        GetTensorData<int16_t>(input), GetTensorShape(filter),
                        filter_data, GetTensorShape(bias),
                        GetTensorData<int32_t>(bias), GetTensorShape(output),
                        GetTensorData<int16_t>(output),
                        CpuBackendContext::GetFromContext(context));
            }
          }
        } else if (kernel_type == kReference) {
          reference_ops::FullyConnected(
              op_params, GetTensorShape(input), GetTensorData<uint8_t>(input),
              GetTensorShape(filter), GetTensorData<uint8_t>(filter),
              GetTensorShape(bias), GetTensorData<int32_t>(bias),
              GetTensorShape(output), input->params.scale, output->params.scale,
              filter->params.scale, GetTensorData<int16_t>(output));
        } else {
          optimized_ops::FullyConnected(
              op_params, GetTensorShape(input), GetTensorData<uint8_t>(input),
              GetTensorShape(filter), GetTensorData<uint8_t>(filter),
              GetTensorShape(bias), GetTensorData<int32_t>(bias),
              GetTensorShape(output), GetTensorData<int16_t>(output),
              CpuBackendContext::GetFromContext(context));
        }
        break;
      case kTfLiteFloat32:
      case kTfLiteFloat16: {
        TF_LITE_ENSURE_TYPES_EQ(context, input->type, kTfLiteInt8);
        TF_LITE_ENSURE(context, filter->sparsity == nullptr);
        const int8_t* filter_data;
        std::unique_ptr<int8_t[]> unpacked_filter_data = nullptr;
        if (filter->type == kTfLiteInt4) {
          const size_t bytes_unpacked = filter->bytes * 2;
          unpacked_filter_data = std::make_unique<int8_t[]>(bytes_unpacked);
          tflite::tensor_utils::UnpackPackedIntToInt8(
              GetTensorData<int8_t>(filter), GetTensorShape(filter).FlatSize(),
              /*bit_width=*/4, unpacked_filter_data.get());
          filter_data = unpacked_filter_data.get();
        } else if (filter->type == kTfLiteInt2) {
          const size_t bytes_unpacked = filter->bytes * 4;
          unpacked_filter_data = std::make_unique<int8_t[]>(bytes_unpacked);
          tflite::tensor_utils::UnpackPackedIntToInt8(
              GetTensorData<int8_t>(filter), GetTensorShape(filter).FlatSize(),
              /*bit_width=*/2, unpacked_filter_data.get());
          filter_data = unpacked_filter_data.get();
        } else {
          filter_data = GetTensorData<int8_t>(filter);
        }
        const auto* affine_quantization =
            reinterpret_cast<const TfLiteAffineQuantization*>(
                filter->quantization.params);
        const bool filter_is_per_channel = affine_quantization->scale->size > 1;
        const float* filter_scales = affine_quantization->scale->data;
        const int32_t filter_zero_point =
            filter_is_per_channel ? 0 : filter->params.zero_point;
        const int32_t input_zero_point = input->params.zero_point;
        const double input_scale = static_cast<double>(input->params.scale);
        const RuntimeShape filter_shape = GetTensorShape(filter);
        const RuntimeShape output_shape = GetTensorShape(output);
        const int output_depth = filter_shape.Dims(0);
        const int accum_depth = filter_shape.Dims(1);
        const int batches =
            FlatSizeSkipDim(output_shape, output_shape.DimensionsCount() - 1);
        const int8_t* input_data = GetTensorData<int8_t>(input);
        float activation_min = 0.0f;
        float activation_max = 0.0f;
        CalculateActivationRange(params->activation, &activation_min,
                                 &activation_max);
        const bool is_half_output = output->type == kTfLiteFloat16;
        for (int b = 0; b < batches; ++b) {
          const int8_t* input_row =
              input_data + static_cast<int64_t>(b) * accum_depth;
          for (int out_c = 0; out_c < output_depth; ++out_c) {
            const int8_t* filter_row =
                filter_data + static_cast<int64_t>(out_c) * accum_depth;
            int64_t acc = 0;
            for (int d = 0; d < accum_depth; ++d) {
              const int32_t input_val =
                  static_cast<int32_t>(input_row[d]) - input_zero_point;
              const int32_t filter_val =
                  static_cast<int32_t>(filter_row[d]) - filter_zero_point;
              acc += static_cast<int64_t>(input_val) * filter_val;
            }
            const double filter_scale =
                static_cast<double>(filter_is_per_channel ? filter_scales[out_c]
                                                          : filter_scales[0]);
            double value =
                static_cast<double>(acc) * input_scale * filter_scale;
            if (bias != nullptr) {
              value += static_cast<double>(ReadFloatOrHalf(bias, out_c));
            }
            const float result = ActivationFunctionWithMinMax(
                static_cast<float>(value), activation_min, activation_max);
            const int64_t out_idx =
                static_cast<int64_t>(b) * output_depth + out_c;
            if (is_half_output) {
              GetTensorData<TfLiteFloat16>(output)[out_idx].data =
                  Eigen::numext::bit_cast<uint16_t>(Eigen::half(result));
            } else {
              GetTensorData<float>(output)[out_idx] = result;
            }
          }
        }
        break;
      }
      default:
        TF_LITE_KERNEL_LOG(context,
                           "Quantized FullyConnected expects output data "
                           "type uint8, int8, int16, float32 or float16");
        return kTfLiteError;
    }
  }

  return kTfLiteOk;
}

template <KernelType kernel_type>
TfLiteStatus EvalShuffledQuantized(TfLiteContext* context, TfLiteNode* node,
                                   TfLiteFullyConnectedParams* params,
                                   OpData* data, const TfLiteTensor* input,
                                   const TfLiteTensor* filter,
                                   const TfLiteTensor* bias,
                                   TfLiteTensor* output,
                                   TfLiteTensor* shuffled_input_workspace) {
  // TODO(b/110697972) decide more consistently if / how / where we want
  // to perform this kind of runtime data type checks.
  if (shuffled_input_workspace->type != kTfLiteUInt8) {
    TF_LITE_KERNEL_LOG(context, "Unexpected data type");
    return kTfLiteError;
  }

#define TF_LITE_SHUFFLED_FULLY_CONNECTED(type)                           \
  {                                                                      \
    type::ShuffledFullyConnected(                                        \
        op_params, GetTensorShape(input), GetTensorData<uint8_t>(input), \
        GetTensorShape(filter), GetTensorData<uint8_t>(filter),          \
        GetTensorShape(bias), GetTensorData<int32_t>(bias),              \
        GetTensorShape(output), GetTensorData<int16_t>(output),          \
        GetTensorData<uint8_t>(shuffled_input_workspace),                \
        CpuBackendContext::GetFromContext(context));                     \
  }
  FullyConnectedParams op_params;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;
  op_params.lhs_cacheable = IsConstantTensor(filter);
  op_params.rhs_cacheable = IsConstantTensor(input);
  if (kernel_type == kReference) {
    reference_ops::ShuffledFullyConnected(
        op_params, GetTensorShape(input), GetTensorData<uint8_t>(input),
        GetTensorShape(filter), GetTensorData<uint8_t>(filter),
        GetTensorShape(bias), GetTensorData<int32_t>(bias),
        GetTensorShape(output), GetTensorData<int16_t>(output),
        GetTensorData<uint8_t>(shuffled_input_workspace));
  } else {
    optimized_ops::ShuffledFullyConnected(
        op_params, GetTensorShape(input), GetTensorData<uint8_t>(input),
        GetTensorShape(filter), GetTensorData<uint8_t>(filter),
        GetTensorShape(bias), GetTensorData<int32_t>(bias),
        GetTensorShape(output), GetTensorData<int16_t>(output),
        GetTensorData<uint8_t>(shuffled_input_workspace),
        CpuBackendContext::GetFromContext(context));
  }
#undef TF_LITE_SHUFFLED_FULLY_CONNECTED

  return kTfLiteOk;
}

template <KernelType kernel_type>
TfLiteStatus EvalFloat(TfLiteContext* context, TfLiteNode* node,
                       TfLiteFullyConnectedParams* params, OpData* data,
                       const TfLiteTensor* input, const TfLiteTensor* filter,
                       const TfLiteTensor* bias, TfLiteTensor* output) {
  float output_activation_min, output_activation_max;
  CalculateActivationRange(params->activation, &output_activation_min,
                           &output_activation_max);
  if (kernel_type == kReference) {
    FullyConnectedParams op_params;
    op_params.float_activation_min = output_activation_min;
    op_params.float_activation_max = output_activation_max;
    if (filter->sparsity != nullptr) {
      const auto& sparsity = *filter->sparsity;
      TF_LITE_ENSURE_OK(context,
                        reference_ops::FullyConnectedSparseWeight(
                            sparsity, op_params, GetTensorShape(input),
                            GetTensorData<float>(input), GetTensorShape(filter),
                            GetTensorData<float>(filter), GetTensorShape(bias),
                            GetTensorData<float>(bias), GetTensorShape(output),
                            GetTensorData<float>(output)));
    } else {
      reference_ops::FullyConnected(
          op_params, GetTensorShape(input), GetTensorData<float>(input),
          GetTensorShape(filter), GetTensorData<float>(filter),
          GetTensorShape(bias), GetTensorData<float>(bias),
          GetTensorShape(output), GetTensorData<float>(output));
    }
  } else {
    FullyConnectedParams op_params;
    op_params.float_activation_min = output_activation_min;
    op_params.float_activation_max = output_activation_max;
    if (filter->sparsity != nullptr) {
      const auto& sparsity = *filter->sparsity;
      if (!SupportedSparsityFormat(sparsity)) {
        TF_LITE_KERNEL_LOG(context,
                           "Unsupported sparse fully-connected weight format.");
        return kTfLiteError;
      }
      const auto& input_shape = GetTensorShape(input);
      const auto& filter_shape = GetTensorShape(filter);
      const auto& output_shape = GetTensorShape(output);
      const auto& bias_shape = GetTensorShape(bias);
      if (!VerifySparsity(filter_shape, input_shape, output_shape, &sparsity)) {
        TF_LITE_KERNEL_LOG(context, "Invalid sparse fully-connected format.");
        return kTfLiteError;
      }

      if (sparsity.dim_metadata_size == kDimMetadataSizeRandomSparse) {
        // Random sparse.
        optimized_ops::FullyConnectedSparseWeight(
            sparsity, op_params,                         // Disable formatting
            input_shape, GetTensorData<float>(input),    // Disable formatting
            filter_shape, GetTensorData<float>(filter),  // Disable formatting
            bias_shape, GetTensorData<float>(bias),      // Disable formatting
            output_shape, GetTensorData<float>(output));
      } else if (sparsity.dim_metadata_size == kDimMetadataSizeBlockSparse &&
                 sparsity.dim_metadata[2].dense_size == 4) {
        // Block sparse with block size of 1x4.
        optimized_ops::FullyConnectedSparseWeight1x4(
            sparsity, op_params,                         // Disable formatting
            input_shape, GetTensorData<float>(input),    // Disable formatting
            filter_shape, GetTensorData<float>(filter),  // Disable formatting
            bias_shape, GetTensorData<float>(bias),      // Disable formatting
            output_shape, GetTensorData<float>(output),
            CpuBackendContext::GetFromContext(context));
      } else {
        TF_LITE_KERNEL_LOG(context,
                           "Unsupported sparse fully-connected weight format.");
        return kTfLiteError;
      }

    } else {
      op_params.lhs_cacheable = IsConstantTensor(filter);
      op_params.rhs_cacheable = IsConstantTensor(input);
      optimized_ops::FullyConnected(
          op_params, GetTensorShape(input), GetTensorData<float>(input),
          GetTensorShape(filter), GetTensorData<float>(filter),
          GetTensorShape(bias), GetTensorData<float>(bias),
          GetTensorShape(output), GetTensorData<float>(output),
          CpuBackendContext::GetFromContext(context));
    }
  }

  return kTfLiteOk;
}

template <KernelType kernel_type>
TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  auto* params =
      reinterpret_cast<TfLiteFullyConnectedParams*>(node->builtin_data);
  OpData* data = reinterpret_cast<OpData*>(node->user_data);

  const TfLiteTensor* input;
  TF_LITE_ENSURE_OK(context, GetInputSafe(context, node, kInputTensor, &input));
  const TfLiteTensor* filter;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kWeightsTensor, &filter));
  const TfLiteTensor* bias =
      (node->inputs->size == 3)
          ? GetOptionalInputTensor(context, node, kBiasTensor)
          : nullptr;
  TfLiteTensor* output;
  TF_LITE_ENSURE_OK(context,
                    GetOutputSafe(context, node, kOutputTensor, &output));
  // Do nothing if expected output is empty.
  if (NumElements(output) == 0) {
    return kTfLiteOk;
  }

  // Blockwise quantized filters only have a reference implementation, which
  // both kernel types use.
  if (const TfLiteBlockwiseQuantizationV2* filter_blockwise =
          dequantize::GetBlockwiseQuantizationV2(filter);
      filter_blockwise != nullptr) {
    return EvalBlockwiseFilter(context, params, data, input, filter,
                               filter_blockwise, bias, output);
  }

  if (filter->dims->data[1] == 0) {
    memset(output->data.data, 0, output->bytes);
    return kTfLiteOk;
  }

  switch (filter->type) {
    case kTfLiteFloat32:
      return EvalFloat<kernel_type>(context, node, params, data, input, filter,
                                    bias, output);
    case kTfLiteUInt8:
      if (params->weights_format ==
          kTfLiteFullyConnectedWeightsFormatShuffled4x16Int8) {
        TfLiteTensor* shuffled_input_workspace;
        TF_LITE_ENSURE_OK(
            context, GetOutputSafe(context, node, kShuffledInputWorkspaceTensor,
                                   &shuffled_input_workspace));
        return EvalShuffledQuantized<kernel_type>(context, node, params, data,
                                                  input, filter, bias, output,
                                                  shuffled_input_workspace);
      } else if (params->weights_format ==
                 kTfLiteFullyConnectedWeightsFormatDefault) {
        return EvalQuantized<kernel_type>(context, node, params, data, input,
                                          filter, bias, output);
      } else {
        TF_LITE_KERNEL_LOG(context, "Unhandled fully-connected weights format");
        return kTfLiteError;
      }
    case kTfLiteInt8:
    case kTfLiteInt4:
    case kTfLiteInt2:
    case kTfLiteInt16:
      if (params->weights_format == kTfLiteFullyConnectedWeightsFormatDefault) {
        return EvalQuantized<kernel_type>(context, node, params, data, input,
                                          filter, bias, output);
      } else {
        TF_LITE_KERNEL_LOG(context, "Unhandled fully-connected weights format");
        return kTfLiteError;
      }
    default:
      TF_LITE_KERNEL_LOG(context,
                         "Filter data type %s currently not supported.",
                         GetName(filter->type));
      return kTfLiteError;
  }
  return kTfLiteOk;
}

}  // namespace fully_connected

TfLiteRegistration* Register_FULLY_CONNECTED_REF() {
  static TfLiteRegistration r = {
      fully_connected::Init, fully_connected::Free,
      fully_connected::Prepare<fully_connected::kReference>,
      fully_connected::Eval<fully_connected::kReference>};
  return &r;
}

TfLiteRegistration* Register_FULLY_CONNECTED_GENERIC_OPT() {
  static TfLiteRegistration r = {
      fully_connected::Init, fully_connected::Free,
      fully_connected::Prepare<fully_connected::kGenericOptimized>,
      fully_connected::Eval<fully_connected::kGenericOptimized>};
  return &r;
}

TfLiteRegistration* Register_FULLY_CONNECTED() {
  return Register_FULLY_CONNECTED_GENERIC_OPT();
}

}  // namespace builtin
}  // namespace ops
}  // namespace tflite
