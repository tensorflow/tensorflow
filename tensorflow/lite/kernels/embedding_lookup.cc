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

// Ops that looks up items from matrix.
//
// Input:
//     Tensor[0]: Row number to lookup, dim.size == 1, int32
//     Tensor[1]: 2-dimensional matrix of multi-dimensional items
//                dim.size >= 2, any data type.
//                first dimension is row, second dimension is column.
//
// Output:
//   Output.dim[0] == Tensor[0].dim[0], num of lookups
//   Output.dim[1] == Tensor[1].dim[1],  num of items per row
//   Each item in output is a raw bytes copy of the corresponding item in input,
//   or a dequantized value in the case of a uint8 input.
//   When indices are out of bound, the ops will not succeed.
//

#include <algorithm>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "tensorflow/lite/c/c_api_types.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/kernels/dequantize.h"
#include "tensorflow/lite/kernels/internal/kernel_utils.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/types/half.h"
#include "tensorflow/lite/util.h"

namespace tflite {
namespace ops {
namespace builtin {
namespace embedding_lookup {

namespace {

TfLiteStatus ValidateLookupIndex(TfLiteContext* context, int32_t idx,
                                 int row_size) {
  if (idx >= row_size || idx < 0) {
    TF_LITE_KERNEL_LOG(context,
                       "Embedding Lookup: index out of bounds. "
                       "Got %" PRId32 ", and bounds are [0, %d]",
                       idx, row_size - 1);
    return kTfLiteError;
  }
  return kTfLiteOk;
}

#if defined(__APPLE__) || defined(__linux__)
struct PageRequests {
  const char* data = nullptr;
  size_t bytes = 0;
  std::unique_ptr<uint8_t[]> requested;

  bool WasRequested(size_t page) const {
    return requested[page / 8] & (1u << (page % 8));
  }

  void MarkRequested(size_t page) { requested[page / 8] |= 1u << (page % 8); }
};

struct OpData {
  PageRequests values;
  PageRequests scales;
};

void* Init(TfLiteContext*, const char*, size_t) {
  return new (std::nothrow) OpData;
}

void Free(TfLiteContext*, void* buffer) { delete static_cast<OpData*>(buffer); }

// Request mapped rows ahead of the first read so the OS can read them together.
// Small tables are left alone because the system calls would cost more than
// they save.
void RequestRows(const TfLiteTensor& table, size_t row_bytes,
                 const int32_t* lookup, int count, int row_count,
                 PageRequests& requests) {
  if (requests.data != table.data.raw_const || requests.bytes != table.bytes) {
    requests.data = table.data.raw_const;
    requests.bytes = table.bytes;
    requests.requested.reset();
  }
  constexpr size_t kMinBytes = size_t{64} << 20;
  if (table.allocation_type != kTfLiteMmapRo || table.bytes < kMinBytes ||
      row_bytes == 0 || count < 2 || table.data.raw_const == nullptr ||
      row_bytes > table.bytes) {
    return;
  }
  static const int page_shift = [] {
    const int64_t page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0 || (page_size & (page_size - 1)) != 0) return -1;
    return __builtin_ctzll(static_cast<uint64_t>(page_size));
  }();
  if (page_shift < 0) return;
  const uintptr_t page_size = uintptr_t{1} << page_shift;
  const uintptr_t base = reinterpret_cast<uintptr_t>(table.data.raw_const);
  if (table.bytes - 1 > UINTPTR_MAX - base) return;
  const uintptr_t page_base = base & ~(page_size - 1);
  const size_t base_offset = base - page_base;
  if (!requests.requested) {
    const size_t last_page = (base_offset + (table.bytes - 1)) >> page_shift;
    requests.requested.reset(new (std::nothrow) uint8_t[last_page / 8 + 1]());
    if (!requests.requested) return;
  }
  const size_t last_row = (table.bytes - row_bytes) / row_bytes;
  for (int i = 0; i < count; ++i) {
    const int32_t idx = lookup[i];
    if (idx < 0 || idx >= row_count || static_cast<size_t>(idx) > last_row) {
      continue;
    }
    const size_t begin = base_offset + static_cast<size_t>(idx) * row_bytes;
    const size_t last = (begin + (row_bytes - 1)) >> page_shift;
    size_t first = begin >> page_shift;
    while (first <= last) {
      if (requests.WasRequested(first)) {
        ++first;
        continue;
      }
      size_t end = first + 1;
      while (end <= last && !requests.WasRequested(end)) ++end;
      // Request consecutive new pages together. Record the attempt even if the
      // OS declines, since the rows can still be read on demand.
      madvise(reinterpret_cast<void*>(page_base + (first << page_shift)),
              (end - first) << page_shift, MADV_WILLNEED);
      for (; first < end; ++first) requests.MarkRequested(first);
    }
  }
}
#endif

}  // namespace

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  const TfLiteTensor* lookup;
  TF_LITE_ENSURE_OK(context, GetInputSafe(context, node, 0, &lookup));
  TF_LITE_ENSURE_EQ(context, NumDimensions(lookup), 1);
  TF_LITE_ENSURE_EQ(context, lookup->type, kTfLiteInt32);

  const TfLiteTensor* value;
  TF_LITE_ENSURE_OK(context, GetInputSafe(context, node, 1, &value));
  TF_LITE_ENSURE(context, NumDimensions(value) >= 2);

  if (const TfLiteBlockwiseQuantizationV2* params =
          dequantize::GetBlockwiseQuantizationV2(value)) {
    // N-D blockwise quantized tables are dequantized row by row into float
    // outputs (see EvalBlockwiseV2).
    TF_LITE_ENSURE_OK(context, dequantize::ValidateBlockwiseQuantizationV2(
                                   context, value, params));
    TF_LITE_ENSURE(
        context,
        value->type == kTfLiteInt2 || value->type == kTfLiteInt4 ||
            value->type == kTfLiteUInt4 || value->type == kTfLiteInt8 ||
            value->type == kTfLiteUInt8 || value->type == kTfLiteInt16);
    TfLiteTensor* output;
    TF_LITE_ENSURE_OK(context, GetOutputSafe(context, node, 0, &output));
    TF_LITE_ENSURE(context, output->type == kTfLiteFloat32 ||
                                output->type == kTfLiteFloat16);
  } else if (value->quantization.type == kTfLiteAffineQuantization) {
    const auto qparams = static_cast<const TfLiteAffineQuantization*>(
        value->quantization.params);
    TF_LITE_ENSURE(context, qparams->scale != nullptr);
    TF_LITE_ENSURE(context, qparams->zero_point != nullptr);
    TfLiteTensor* output;
    TF_LITE_ENSURE_OK(context, GetOutputSafe(context, node, 0, &output));
    if ((value->type == kTfLiteUInt8 || value->type == kTfLiteInt8 ||
         value->type == kTfLiteInt4 || value->type == kTfLiteInt2) &&
        (output->type == kTfLiteFloat32)) {
      // EvalHybrid supports only symmetric quantization for now.
      TF_LITE_ENSURE(context, qparams->zero_point->data[0] == 0);
    }
    if (qparams->scale->size > 1) {
      // Per-axis quantization is supported by EvalHybrid only.
      TF_LITE_ENSURE(context, value->type == kTfLiteUInt8 ||
                                  value->type == kTfLiteInt8 ||
                                  value->type == kTfLiteInt4 ||
                                  value->type == kTfLiteInt2);
      TF_LITE_ENSURE(context, output->type == kTfLiteFloat32 ||
                                  output->type == kTfLiteFloat16);
      // Per-axis quantization must have quantized_dimension == 0 and correct
      // sizes for scale and zero_point.
      TF_LITE_ENSURE(context, qparams->quantized_dimension == 0);
      const int row_size = SizeOfDimension(value, 0);
      TF_LITE_ENSURE(context, qparams->scale->size == row_size);
      TF_LITE_ENSURE(context, qparams->zero_point->size == row_size ||
                                  qparams->zero_point->size == 1);
    }
  }

  TfLiteTensor* output;
  TF_LITE_ENSURE_OK(context, GetOutputSafe(context, node, 0, &output));
  return kernel_utils::ResizeLookupOutputTensor(context, *lookup, *value,
                                                output);
}

TfLiteStatus EvalSimple(TfLiteContext* context, TfLiteNode* node,
                        const TfLiteTensor* lookup, const TfLiteTensor* value,
                        TfLiteTensor* output) {
  const int lookup_size = SizeOfDimension(lookup, 0);
  if (lookup_size == 0) {
    // Propagate empty output tensor if lookup has zero elements.
    return kTfLiteOk;
  }
  const int row_size = SizeOfDimension(value, 0);
  TF_LITE_ENSURE(context, row_size > 0);
  const size_t row_bytes = value->bytes / row_size;

  char* output_raw = GetTensorData<char>(output);
  const char* value_raw = GetTensorData<char>(value);
  const int32_t* lookup_data = GetTensorData<int32_t>(lookup);
  for (int i = 0; i < lookup_size; i++) {
    const int32_t idx = lookup_data[i];
    TF_LITE_ENSURE_OK(context, ValidateLookupIndex(context, idx, row_size));
    if (row_bytes > 0) {
      std::memcpy(output_raw + static_cast<size_t>(i) * row_bytes,
                  value_raw + static_cast<size_t>(idx) * row_bytes, row_bytes);
    }
  }
  return kTfLiteOk;
}

template <typename T>
void Unpack4Bit(float scaling_factor, size_t col_size, const int8_t* value_ptr,
                T* output_ptr) {
  float scaling_factor0 = scaling_factor / 16;
  size_t j = 0;
  size_t i4_idx = 0;
  for (; j + 1 < col_size; j += 2, ++i4_idx) {
    uint8_t i4_val = static_cast<uint8_t>(value_ptr[i4_idx]);
    int8_t i8_val0 = static_cast<int8_t>(i4_val << 4);
    int8_t i8_val1 = static_cast<int8_t>(i4_val & 0xF0);

    output_ptr[j] = i8_val0 * scaling_factor0;
    output_ptr[j + 1] = i8_val1 * scaling_factor0;
  }
  if (col_size & 1) {
    uint8_t i4_val = static_cast<uint8_t>(value_ptr[i4_idx]);
    int8_t i8_val0 = static_cast<int8_t>(i4_val << 4);
    output_ptr[j] = i8_val0 * scaling_factor0;
  }
}

template <typename T>
void Unpack2Bit(float scaling_factor, size_t col_size, const int8_t* value_ptr,
                T* output_ptr) {
  float scaling_factor0 = scaling_factor / 64;  // 2**6
  size_t j = 0;
  size_t i2_idx = 0;
  for (; j + 3 < col_size; j += 4, ++i2_idx) {
    uint8_t i2_val = static_cast<uint8_t>(value_ptr[i2_idx]);
    int8_t i8_val0 = static_cast<int8_t>(i2_val << 6);
    int8_t i8_val1 = static_cast<int8_t>((i2_val << 4) & 0xC0);
    int8_t i8_val2 = static_cast<int8_t>((i2_val << 2) & 0xC0);
    int8_t i8_val3 = static_cast<int8_t>(i2_val & 0xC0);

    output_ptr[j] = i8_val0 * scaling_factor0;
    output_ptr[j + 1] = i8_val1 * scaling_factor0;
    output_ptr[j + 2] = i8_val2 * scaling_factor0;
    output_ptr[j + 3] = i8_val3 * scaling_factor0;
  }
  size_t rem = col_size - j;
  if (rem) {
    uint8_t i2_val = static_cast<uint8_t>(value_ptr[i2_idx]);
    int8_t i8_val0 = static_cast<int8_t>(i2_val << 6);
    output_ptr[j] = i8_val0 * scaling_factor0;
    if (rem & 2) {
      int8_t i8_val1 = static_cast<int8_t>((i2_val << 4) & 0xC0);
      output_ptr[j + 1] = i8_val1 * scaling_factor0;
      if (rem & 1) {
        int8_t i8_val2 = static_cast<int8_t>((i2_val << 2) & 0xC0);
        output_ptr[j + 2] = i8_val2 * scaling_factor0;
      }
    }
  }
}

template <typename T>
void UnpackSubByteElements(TfLiteType type, float scaling_factor,
                           size_t num_elements, size_t elem_offset,
                           const int8_t* value_ptr, T* output_ptr) {
  if (type == kTfLiteInt2) {
    Unpack2Bit(scaling_factor, num_elements, &value_ptr[elem_offset >> 2],
               output_ptr);
  } else {
    Unpack4Bit(scaling_factor, num_elements, &value_ptr[elem_offset >> 1],
               output_ptr);
  }
}

TfLiteStatus EvalBlockwise(TfLiteContext* context, TfLiteNode* node,
                           const TfLiteTensor* lookup,
                           const TfLiteTensor* value, TfLiteTensor* output) {
  if (value->type != kTfLiteInt4 && value->type != kTfLiteInt2) {
    TF_LITE_KERNEL_LOG(context,
                       "Embedding Lookup: Blockwise embedding lookup only "
                       "supports Int4 and Int2 data");
    return kTfLiteError;
  }
  if (output->type != kTfLiteFloat32 && output->type != kTfLiteFloat16) {
    TF_LITE_KERNEL_LOG(context,
                       "Embedding Lookup: Blockwise embedding lookup only "
                       "supports Float32 and Float16 outputs");
    return kTfLiteError;
  }
  if (value->dims->size != 2) {
    TF_LITE_KERNEL_LOG(
        context,
        "Embedding Lookup: Blockwise embedding lookup only supports 2D data");
    return kTfLiteError;
  }
  const int row_size = SizeOfDimension(value, 0);
  size_t col_size = 0;
  TF_LITE_ENSURE_OK(context,
                    kernel_utils::CheckedDimensionProduct(
                        context, *value, 1, NumDimensions(value), col_size));

  const auto quantization_params =
      reinterpret_cast<const TfLiteBlockwiseQuantization*>(
          value->quantization.params);
  const TfLiteTensor& scale = context->tensors[quantization_params->scale];
  const int blocksize = quantization_params->blocksize;
  const int dimension_size = SizeOfDimension(lookup, 0);

  float* output_fp32_ptr = GetTensorData<float>(output);
  half* output_fp16_ptr = GetTensorData<half>(output);
  const int8_t* value_ptr = GetTensorData<int8_t>(value);
  const int32_t* lookup_data = GetTensorData<int32_t>(lookup);

  if (col_size % blocksize != 0) {
    TF_LITE_KERNEL_LOG(context,
                       "Embedding Lookup: lookup dimension %zu must be "
                       "divisible by blocksize %d",
                       col_size, blocksize);
    return kTfLiteError;
  }
  const size_t num_blocks = col_size / blocksize;
#if defined(__APPLE__) || defined(__linux__)
  // Direct callers may invoke without Init. The reads still work without hints.
  if (auto* data = static_cast<OpData*>(node->user_data)) {
    // A row starts on a byte only when its width is a whole number of bytes.
    const size_t per_byte = value->type == kTfLiteInt2 ? 4 : 2;
    const size_t row_bytes = col_size % per_byte == 0 ? col_size / per_byte : 0;
    RequestRows(*value, row_bytes, lookup_data, dimension_size, row_size,
                data->values);
    RequestRows(scale, num_blocks * sizeof(half), lookup_data, dimension_size,
                row_size, data->scales);
  }
#endif
  for (int i = 0; i < dimension_size; i++) {
    const int32_t idx = lookup_data[i];
    TF_LITE_ENSURE_OK(context, ValidateLookupIndex(context, idx, row_size));
    CheckedInt<size_t> output_row_offset = CheckedInt<size_t>(i) * col_size;
    CheckedInt<size_t> scale_offset = CheckedInt<size_t>(idx) * num_blocks;
    CheckedInt<size_t> value_offset = CheckedInt<size_t>(idx) * col_size;
    if (output_row_offset.Overflow() || scale_offset.Overflow() ||
        value_offset.Overflow()) {
      TF_LITE_KERNEL_LOG(context, "Embedding Lookup: offset overflow.");
      return kTfLiteError;
    }
    for (size_t j = 0; j < num_blocks; ++j) {
      float scaling_factor =
          GetTensorData<half>(&scale)[scale_offset.Value() + j];
      CheckedInt<size_t> val_off =
          value_offset + CheckedInt<size_t>(j) * blocksize;
      CheckedInt<size_t> out_off =
          output_row_offset + CheckedInt<size_t>(j) * blocksize;
      if (val_off.Overflow() || out_off.Overflow()) {
        TF_LITE_KERNEL_LOG(context, "Embedding Lookup: offset overflow.");
        return kTfLiteError;
      }
      if (output->type == kTfLiteFloat32) {
        UnpackSubByteElements(value->type, scaling_factor, blocksize,
                              val_off.Value(), value_ptr,
                              &output_fp32_ptr[out_off.Value()]);
      } else {
        UnpackSubByteElements(value->type, scaling_factor, blocksize,
                              val_off.Value(), value_ptr,
                              &output_fp16_ptr[out_off.Value()]);
      }
    }
  }
  return kTfLiteOk;
}

// One line of a looked up row of a table quantized with N-D blockwise
// quantization (`kTfLiteBlockwiseQuantizationV2`): the elements along the last
// dimension, and the block parameters of the first block of the line.
struct BlockwiseLine {
  const uint8_t* value_data;
  // Index of the first element of the line in `value_data`.
  int64_t value_line_offset;
  int64_t line_size;
  int64_t line_block_size;
  const TfLiteTensor* scale_tensor;
  int64_t scale_index;
  int64_t scale_stride;
  // Null if there is no zero point tensor, which means a zero point of 0.
  const TfLiteTensor* zero_point_tensor;
  int64_t zero_point_index;
  int64_t zero_point_stride;
};

// Dequantizes `line` into `output_line`, which points to `line.line_size`
// elements of type T. The block parameters are read once per block.
//
// This is the only part of the blockwise lookup that depends on the element
// type of the table (kType) and of the output (T).
template <TfLiteType kType, typename T>
void DequantizeBlockwiseLine(const BlockwiseLine& line, void* output_line) {
  const uint8_t* const value_data = line.value_data;
  const int64_t value_line_offset = line.value_line_offset;
  const int64_t line_size = line.line_size;
  const int64_t line_block_size = line.line_block_size;
  const TfLiteTensor* const scale_tensor = line.scale_tensor;
  const TfLiteTensor* const zero_point_tensor = line.zero_point_tensor;
  const int64_t scale_stride = line.scale_stride;
  const int64_t zero_point_stride = line.zero_point_stride;
  int64_t scale_index = line.scale_index;
  int64_t zero_point_index = line.zero_point_index;
  T* const output = static_cast<T*>(output_line);
  for (int64_t start = 0; start < line_size; start += line_block_size) {
    const float scale =
        dequantize::GetBlockwiseParamAsFloat(scale_tensor, scale_index);
    const float zero_point = zero_point_tensor == nullptr
                                 ? 0.0f
                                 : dequantize::GetBlockwiseParamAsFloat(
                                       zero_point_tensor, zero_point_index);
    const int64_t end = std::min(line_size, start + line_block_size);
    for (int64_t k = start; k < end; ++k) {
      const float q =
          static_cast<float>(dequantize::GetBlockwiseQuantizedValue<kType>(
              value_data, value_line_offset + k));
      output[k] = static_cast<T>(scale * (q - zero_point));
    }
    scale_index += scale_stride;
    zero_point_index += zero_point_stride;
  }
}

using DequantizeBlockwiseLineFn = void (*)(const BlockwiseLine& line,
                                           void* output_line);

// Looks up rows of a table quantized with N-D blockwise quantization
// (`kTfLiteBlockwiseQuantizationV2`) and dequantizes them:
//
//   output[i, ...] = scale[b] * (value[lookup[i], ...] - zero_point[b]),
//   b = floor([lookup[i], ...] / block_shape)
//
// where a scale or zero point tensor of extent 1 along a dimension broadcasts
// along it, and a missing zero point tensor means a zero point of 0. Only the
// looked up rows are read, so the table is never unpacked as a whole. Each row
// is walked as lines along the last dimension, and the block parameters are
// read once per block of a line.
//
// Everything here is independent of the element types of the table and of the
// output, so there is a single copy of it. `dequantize_line` does the part that
// depends on them and is called once per line; `output_element_size` is the
// size of an output element in bytes.
TfLiteStatus EvalBlockwiseV2Impl(TfLiteContext* context,
                                 const TfLiteTensor* lookup,
                                 const TfLiteTensor* value,
                                 const TfLiteBlockwiseQuantizationV2* params,
                                 void* output_data, size_t output_element_size,
                                 DequantizeBlockwiseLineFn dequantize_line) {
  const int lookup_size = SizeOfDimension(lookup, 0);
  if (lookup_size == 0) {
    return kTfLiteOk;
  }
  TF_LITE_ENSURE_OK(context, dequantize::ValidateBlockwiseQuantizationV2Buffers(
                                 context, value, params));
  TF_LITE_ENSURE(context, output_data != nullptr);

  const int rank = NumDimensions(value);
  const int row_size = SizeOfDimension(value, 0);
  size_t col_size = 0;
  TF_LITE_ENSURE_OK(context, kernel_utils::CheckedDimensionProduct(
                                 context, *value, 1, rank, col_size));

  const TfLiteTensor* scale_tensor = &context->tensors[params->scale];
  const TfLiteTensor* zero_point_tensor =
      params->zero_point == kTfLiteOptionalTensor
          ? nullptr
          : &context->tensors[params->zero_point];
  const std::vector<int64_t> scale_strides =
      dequantize::GetBlockwiseParamsStrides(scale_tensor, rank);
  const std::vector<int64_t> zero_point_strides =
      dequantize::GetBlockwiseParamsStrides(zero_point_tensor, rank);
  const int row_block_size = params->block_shape->data[0];
  // `rank` >= 2, so the last dimension is not the row dimension.
  const int last_dim = rank - 1;
  const int64_t line_size = SizeOfDimension(value, last_dim);
  const int64_t line_block_size = params->block_shape->data[last_dim];
  const size_t num_lines = line_size == 0 ? 0 : col_size / line_size;

  const uint8_t* value_data = GetTensorData<uint8_t>(value);
  const int32_t* lookup_data = GetTensorData<int32_t>(lookup);
  // Coordinates of the current line within a row, along dimensions 1 to
  // rank - 2.
  std::vector<int> line_coords(rank, 0);
  for (int i = 0; i < lookup_size; ++i) {
    const int32_t idx = lookup_data[i];
    TF_LITE_ENSURE_OK(context, ValidateLookupIndex(context, idx, row_size));
    CheckedInt<size_t> value_offset = CheckedInt<size_t>(idx) * col_size;
    CheckedInt<size_t> output_offset = CheckedInt<size_t>(i) * col_size;
    if (value_offset.Overflow() || output_offset.Overflow()) {
      TF_LITE_KERNEL_LOG(context, "Embedding Lookup: offset overflow.");
      return kTfLiteError;
    }
    const int64_t row_block = idx / row_block_size;
    std::fill(line_coords.begin(), line_coords.end(), 0);
    for (size_t line = 0; line < num_lines; ++line) {
      int64_t scale_index = row_block * scale_strides[0];
      int64_t zero_point_index = row_block * zero_point_strides[0];
      for (int d = 1; d < last_dim; ++d) {
        const int64_t block_coord =
            line_coords[d] / params->block_shape->data[d];
        scale_index += block_coord * scale_strides[d];
        zero_point_index += block_coord * zero_point_strides[d];
      }
      const int64_t line_offset = static_cast<int64_t>(line) * line_size;
      BlockwiseLine blockwise_line;
      blockwise_line.value_data = value_data;
      blockwise_line.value_line_offset = value_offset.Value() + line_offset;
      blockwise_line.line_size = line_size;
      blockwise_line.line_block_size = line_block_size;
      blockwise_line.scale_tensor = scale_tensor;
      blockwise_line.scale_index = scale_index;
      blockwise_line.scale_stride = scale_strides[last_dim];
      blockwise_line.zero_point_tensor = zero_point_tensor;
      blockwise_line.zero_point_index = zero_point_index;
      blockwise_line.zero_point_stride = zero_point_strides[last_dim];
      dequantize_line(
          blockwise_line,
          static_cast<char*>(output_data) +
              (output_offset.Value() + line_offset) * output_element_size);
      // Move to the next line in row-major order.
      for (int d = last_dim - 1; d >= 1; --d) {
        if (++line_coords[d] < SizeOfDimension(value, d)) break;
        line_coords[d] = 0;
      }
    }
  }
  return kTfLiteOk;
}

template <typename T>
TfLiteStatus EvalBlockwiseV2(TfLiteContext* context, const TfLiteTensor* lookup,
                             const TfLiteTensor* value,
                             const TfLiteBlockwiseQuantizationV2* params,
                             T* output_data) {
  DequantizeBlockwiseLineFn dequantize_line = nullptr;
  switch (value->type) {
    case kTfLiteInt2:
      dequantize_line = &DequantizeBlockwiseLine<kTfLiteInt2, T>;
      break;
    case kTfLiteInt4:
      dequantize_line = &DequantizeBlockwiseLine<kTfLiteInt4, T>;
      break;
    case kTfLiteUInt4:
      dequantize_line = &DequantizeBlockwiseLine<kTfLiteUInt4, T>;
      break;
    case kTfLiteInt8:
      dequantize_line = &DequantizeBlockwiseLine<kTfLiteInt8, T>;
      break;
    case kTfLiteUInt8:
      dequantize_line = &DequantizeBlockwiseLine<kTfLiteUInt8, T>;
      break;
    case kTfLiteInt16:
      dequantize_line = &DequantizeBlockwiseLine<kTfLiteInt16, T>;
      break;
    default:
      TF_LITE_KERNEL_LOG(context,
                         "Embedding Lookup: type %s is not supported for "
                         "blockwise quantized tables.",
                         TfLiteTypeGetName(value->type));
      return kTfLiteError;
  }
  return EvalBlockwiseV2Impl(context, lookup, value, params, output_data,
                             sizeof(T), dequantize_line);
}

TfLiteStatus EvalHybrid(TfLiteContext* context, TfLiteNode* node,
                        const TfLiteTensor* lookup, const TfLiteTensor* value,
                        TfLiteTensor* output) {
  const int row_size = SizeOfDimension(value, 0);
  size_t col_size = 0;
  TF_LITE_ENSURE_OK(context,
                    kernel_utils::CheckedDimensionProduct(
                        context, *value, 1, NumDimensions(value), col_size));

  auto copy_row = [&](float scaling_factor, auto output_ptr, auto value_ptr,
                      int idx, size_t out_off) -> TfLiteStatus {
    CheckedInt<size_t> offset = CheckedInt<size_t>(col_size) * idx;
    if (offset.Overflow()) {
      TF_LITE_KERNEL_LOG(context, "Embedding Lookup: offset overflow.");
      return kTfLiteError;
    }
    if (value->type == kTfLiteInt4 || value->type == kTfLiteInt2) {
      UnpackSubByteElements(value->type, scaling_factor, col_size,
                            offset.Value(), value_ptr, &output_ptr[out_off]);
    } else {
      for (size_t j = 0; j < col_size; j++) {
        CheckedInt<size_t> output_idx = CheckedInt<size_t>(j) + out_off;
        CheckedInt<size_t> value_idx = offset + CheckedInt<size_t>(j);
        if (output_idx.Overflow() || value_idx.Overflow()) {
          TF_LITE_KERNEL_LOG(context, "Embedding Lookup: index overflow.");
          return kTfLiteError;
        }
        output_ptr[output_idx.Value()] =
            value_ptr[value_idx.Value()] * scaling_factor;
      }
    }
    return kTfLiteOk;
  };

  float* output_fp32_ptr =
      output->type == kTfLiteFloat32 ? GetTensorData<float>(output) : nullptr;
  half* output_fp16_ptr =
      output->type == kTfLiteFloat16 ? GetTensorData<half>(output) : nullptr;
  const int8_t* value_ptr = GetTensorData<int8_t>(value);
  const int32_t* lookup_data = GetTensorData<int32_t>(lookup);

  for (int i = 0; i < SizeOfDimension(lookup, 0); i++) {
    const int32_t idx = lookup_data[i];
    TF_LITE_ENSURE_OK(context, ValidateLookupIndex(context, idx, row_size));
    CheckedInt<size_t> out_off = CheckedInt<size_t>(i) * col_size;
    if (out_off.Overflow()) {
      TF_LITE_KERNEL_LOG(context, "Embedding Lookup: offset overflow.");
      return kTfLiteError;
    }
    // Dequantize embedding values.
    // TODO(alanchiao): refactor scalar multiply into separate function
    // for ease of adding a neon equivalent if ever necessary.
    float scaling_factor = value->params.scale;
    if (value->quantization.type == kTfLiteAffineQuantization) {
      const auto qparams = static_cast<const TfLiteAffineQuantization*>(
          value->quantization.params);
      if (qparams->scale->size > 1) {
        // get this row's scale for per-axis quantization
        scaling_factor = qparams->scale->data[idx];
      }
    }

    if (output_fp32_ptr) {
      TF_LITE_ENSURE_OK(context, copy_row(scaling_factor, output_fp32_ptr,
                                          value_ptr, idx, out_off.Value()));
    } else {
      TF_LITE_ENSURE_OK(context, copy_row(scaling_factor, output_fp16_ptr,
                                          value_ptr, idx, out_off.Value()));
    }
  }

  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteTensor* lookup;
  TF_LITE_ENSURE_OK(context, GetInputSafe(context, node, 0, &lookup));
  const TfLiteTensor* value;
  TF_LITE_ENSURE_OK(context, GetInputSafe(context, node, 1, &value));
  TfLiteTensor* output;
  TF_LITE_ENSURE_OK(context, GetOutputSafe(context, node, 0, &output));
  if (const TfLiteBlockwiseQuantizationV2* params =
          dequantize::GetBlockwiseQuantizationV2(value)) {
    if (output->type == kTfLiteFloat16) {
      return EvalBlockwiseV2(context, lookup, value, params,
                             GetTensorData<half>(output));
    }
    return EvalBlockwiseV2(context, lookup, value, params,
                           GetTensorData<float>(output));
  } else if (value->quantization.type == kTfLiteBlockwiseQuantization) {
    return EvalBlockwise(context, node, lookup, value, output);
  } else if (value->type != output->type && (output->type == kTfLiteFloat32 ||
                                             output->type == kTfLiteFloat16)) {
    return EvalHybrid(context, node, lookup, value, output);
  } else {
    return EvalSimple(context, node, lookup, value, output);
  }
}

}  // namespace embedding_lookup

TfLiteRegistration* Register_EMBEDDING_LOOKUP() {
#if defined(__APPLE__) || defined(__linux__)
  static TfLiteRegistration r = {embedding_lookup::Init, embedding_lookup::Free,
                                 embedding_lookup::Prepare,
                                 embedding_lookup::Eval};
#else
  static TfLiteRegistration r = {nullptr, nullptr, embedding_lookup::Prepare,
                                 embedding_lookup::Eval};
#endif
  return &r;
}

}  // namespace builtin
}  // namespace ops
}  // namespace tflite
