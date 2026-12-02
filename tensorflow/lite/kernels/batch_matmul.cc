/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"

#include <stddef.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <utility>
#include <vector>

#include "Eigen/Core"  // from @eigen_archive
#include "tensorflow/lite/core/c/builtin_op_data.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/kernels/dequantize.h"
#include "tensorflow/lite/kernels/internal/compatibility.h"
#include "tensorflow/lite/kernels/internal/optimized/optimized_ops.h"
#include "tensorflow/lite/kernels/internal/portable_tensor_utils.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/runtime_shape.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/util.h"

namespace tflite {
namespace ops {
namespace builtin {
namespace batch_matmul {

static const int kInputLHSTensor = 0;
static const int kInputRHSTensor = 1;
static const int kOutputTensor = 0;

static const int kNumTempTensorsForAdjoints = 2;
static const int kNumTempTensorsForHybrid = 5;

struct OpData {
  // The scaling factor from input to output (aka the 'real multiplier') can
  // be represented as a fixed point multiplier plus a left shift.
  int32_t output_multiplier;
  int output_shift;
  // The range of the fused activation layer. For example for kNone and
  // uint8_t these would be 0 and 255.
  int32_t output_activation_min;
  int32_t output_activation_max;
  // The index of the temporary tensors where we store transposed LHS/RHS.
  int scratch_tensor_index;
  bool rhs_transposed;
  bool compute_row_sums = false;
};

struct OpContext {
  OpContext(TfLiteContext* context, TfLiteNode* node) {
    params = reinterpret_cast<TfLiteBatchMatMulParams*>(node->builtin_data);
    lhs = GetInput(context, node, kInputLHSTensor);
    rhs = GetInput(context, node, kInputRHSTensor);
    output = GetOutput(context, node, 0);
  }
  TfLiteBatchMatMulParams* params;
  const TfLiteTensor* lhs;
  const TfLiteTensor* rhs;
  TfLiteTensor* output;
};

void* Init(TfLiteContext* context, const char* buffer, size_t length) {
  auto* op_data = new OpData();
  // If the RHS is constant, we only transpose once.
  op_data->rhs_transposed = false;
  // Creates the temp tensors to store the transposed LHS and/or RHS, and
  // extra buffers for the quantized case.
  op_data->scratch_tensor_index = -1;
  return op_data;
}

void Free(TfLiteContext* context, void* buffer) {
  delete static_cast<OpData*>(buffer);
}

TfLiteStatus ResizeOutputTensor(TfLiteContext* context,
                                const RuntimeShape& extended_lhs_shape,
                                const RuntimeShape& extended_rhs_shape,
                                bool adj_x, bool adj_y, int output_rank,
                                TfLiteTensor* output) {
  TfLiteIntArray* output_shape = TfLiteIntArrayCreate(output_rank);
  // Fill in any broadcast dimensions.
  for (int i = 0; i < output_rank - 2; ++i) {
    const int lhs_dim = extended_lhs_shape.Dims(i);
    const int rhs_dim = extended_rhs_shape.Dims(i);
    int broadcast_dim = lhs_dim;
    if ((lhs_dim != rhs_dim) && (lhs_dim == 1)) {
      broadcast_dim = rhs_dim;
    }
    output_shape->data[i] = broadcast_dim;
  }
  // Fill in the matmul dimensions.
  int lhs_rows_index = adj_x ? output_rank - 1 : output_rank - 2;
  int rhs_cols_index = adj_y ? output_rank - 2 : output_rank - 1;

  output_shape->data[output_rank - 2] = extended_lhs_shape.Dims(lhs_rows_index);
  output_shape->data[output_rank - 1] = extended_rhs_shape.Dims(rhs_cols_index);
  TfLiteStatus stat = context->ResizeTensor(context, output, output_shape);
  return stat;
}

// Initializes temp tensors to store transposed operands.
TfLiteStatus InitializeTemporaries(TfLiteContext* context, TfLiteNode* node,
                                   OpContext* op_context) {
  // Create temporary tensors to hold transposed LHS/RHS.
  OpData* op_data = reinterpret_cast<OpData*>(node->user_data);
  const TfLiteTensor* lhs = op_context->lhs;
  const TfLiteTensor* rhs = op_context->rhs;
  TfLiteIntArrayFree(node->temporaries);
  // For "hybrid" quantization, we impose the constraint that the LHS
  // is float (typically an activation from a prior layer) and the RHS
  // is quantized int8.
  bool is_hybrid =
      (op_context->lhs->type == kTfLiteFloat32 && rhs->type == kTfLiteInt8);
  if (is_hybrid) {
    node->temporaries = TfLiteIntArrayCreate(kNumTempTensorsForAdjoints +
                                             kNumTempTensorsForHybrid);
  } else {
    node->temporaries = TfLiteIntArrayCreate(kNumTempTensorsForAdjoints);
  }

  const int lhs_rank = NumDimensions(lhs);
  const int rhs_rank = NumDimensions(rhs);
  const int batch_size = op_context->params->adj_x
                             ? lhs->dims->data[lhs_rank - 1]
                             : lhs->dims->data[lhs_rank - 2];
  const int num_units = op_context->params->adj_y
                            ? rhs->dims->data[rhs_rank - 2]
                            : rhs->dims->data[rhs_rank - 1];

  // Temp tensor for Transposed LHS;
  {
    node->temporaries->data[0] = op_data->scratch_tensor_index;
    TfLiteTensor* scratch_buffer;
    TF_LITE_ENSURE_OK(
        context, GetTemporarySafe(context, node, /*index=*/0, &scratch_buffer));
    TfLiteIntArray* scratch_buffer_size = TfLiteIntArrayCreate(lhs_rank);
    for (int i = 0; i < lhs_rank - 2; ++i) {
      scratch_buffer_size->data[i] = lhs->dims->data[i];
    }
    // Swap last two dimensions.
    scratch_buffer_size->data[lhs_rank - 2] = lhs->dims->data[lhs_rank - 1];
    scratch_buffer_size->data[lhs_rank - 1] = lhs->dims->data[lhs_rank - 2];

    scratch_buffer->type = op_context->lhs->type;
    scratch_buffer->allocation_type = kTfLiteArenaRw;
    TF_LITE_ENSURE_OK(context, context->ResizeTensor(context, scratch_buffer,
                                                     scratch_buffer_size));
  }

  // We need a temp buffer for the RHS if we need to transpose the RHS. We
  // transpose by default, so that the two inputs (LHS and RHS) are in a proper
  // layout for our fast matrix multiplication routines. If the transpose flag
  // is set by the caller, the data is already in the desired layout.
  {
    node->temporaries->data[1] = op_data->scratch_tensor_index + 1;
    TfLiteTensor* scratch_buffer;
    TF_LITE_ENSURE_OK(
        context, GetTemporarySafe(context, node, /*index=*/1, &scratch_buffer));
    scratch_buffer->name = "BatchMatMul_scratch_buffer";
    const TfLiteTensor* rhs = op_context->rhs;
    int rhs_rank = NumDimensions(rhs);
    TfLiteIntArray* scratch_buffer_size = TfLiteIntArrayCreate(rhs_rank);
    for (int i = 0; i < rhs_rank - 2; ++i) {
      scratch_buffer_size->data[i] = rhs->dims->data[i];
    }
    // Swap last two dimensions.
    scratch_buffer_size->data[rhs_rank - 2] = rhs->dims->data[rhs_rank - 1];
    scratch_buffer_size->data[rhs_rank - 1] = rhs->dims->data[rhs_rank - 2];

    if (IsConstantTensor(op_context->rhs)) {
      scratch_buffer->allocation_type = kTfLiteArenaRwPersistent;
    } else {
      scratch_buffer->allocation_type = kTfLiteArenaRw;
    }
    scratch_buffer->type = op_context->rhs->type;
    TF_LITE_ENSURE_OK(context, context->ResizeTensor(context, scratch_buffer,
                                                     scratch_buffer_size));
  }

  // If we have to perform on-the-fly quantization (with quantized weights and
  // float inputs) first we need to quantize the inputs. Allocate temporary
  // buffer to store the intermediate quantized values, the batch scaling
  // factors, the input offsets, and the sums of the rows for each weights
  // matrix.
  // RHS = weights, LHS = inputs
  if (is_hybrid) {
    // Calculate the total number of LHS batches.
    int num_batches = 1;
    for (int i = 0; i < lhs_rank - 2; ++i) {
      num_batches *= lhs->dims->data[i];
    }
    int num_weights_matrices = 1;
    for (int i = 0; i < rhs_rank - 2; ++i) {
      num_weights_matrices *= rhs->dims->data[i];
    }
    op_data->compute_row_sums = true;
    node->temporaries->data[2] = op_data->scratch_tensor_index + 2;
    TfLiteTensor* input_quantized;
    TF_LITE_ENSURE_OK(context, GetTemporarySafe(context, node, /*index=*/2,
                                                &input_quantized));
    input_quantized->type = op_context->rhs->type;
    input_quantized->allocation_type = kTfLiteArenaRw;

    TfLiteIntArray* input_quantized_size =
        TfLiteIntArrayCopy(op_context->lhs->dims);
    TF_LITE_ENSURE_OK(context, context->ResizeTensor(context, input_quantized,
                                                     input_quantized_size));

    node->temporaries->data[3] = op_data->scratch_tensor_index + 3;
    TfLiteTensor* scaling_factors;
    TF_LITE_ENSURE_OK(context, GetTemporarySafe(context, node, /*index=*/3,
                                                &scaling_factors));
    scaling_factors->type = kTfLiteFloat32;
    scaling_factors->allocation_type = kTfLiteArenaRw;
    // Total size of scaling factors is batch size * number of total batches
    int scaling_dims[1] = {num_batches * batch_size};
    if (!TfLiteIntArrayEqualsArray(scaling_factors->dims, 1, scaling_dims)) {
      TfLiteIntArray* scaling_factors_size = TfLiteIntArrayCreate(1);
      scaling_factors_size->data[0] = scaling_dims[0];
      TF_LITE_ENSURE_OK(context, context->ResizeTensor(context, scaling_factors,
                                                       scaling_factors_size));
    }

    node->temporaries->data[4] = op_data->scratch_tensor_index + 4;
    TfLiteTensor* accum_scratch;
    TF_LITE_ENSURE_OK(
        context, GetTemporarySafe(context, node, /*index=*/4, &accum_scratch));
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

    node->temporaries->data[5] = op_data->scratch_tensor_index + 5;
    TfLiteTensor* input_offsets;
    TF_LITE_ENSURE_OK(
        context, GetTemporarySafe(context, node, /*index=*/5, &input_offsets));
    input_offsets->type = kTfLiteInt32;
    input_offsets->allocation_type = kTfLiteArenaRw;
    if (!TfLiteIntArrayEqualsArray(input_offsets->dims, 1, scaling_dims)) {
      TfLiteIntArray* input_offsets_size = TfLiteIntArrayCreate(1);
      input_offsets_size->data[0] = num_batches * batch_size;
      TF_LITE_ENSURE_OK(context, context->ResizeTensor(context, input_offsets,
                                                       input_offsets_size));
    }
    node->temporaries->data[6] = op_data->scratch_tensor_index + 6;
    TfLiteTensor* row_sums;
    TF_LITE_ENSURE_OK(context,
                      GetTemporarySafe(context, node, /*index=*/6, &row_sums));
    row_sums->type = kTfLiteInt32;
    row_sums->allocation_type = kTfLiteArenaRwPersistent;
    int row_sums_dims[1] = {num_weights_matrices * num_units};
    if (!TfLiteIntArrayEqualsArray(row_sums->dims, 1, row_sums_dims)) {
      TfLiteIntArray* row_sums_size = TfLiteIntArrayCreate(1);
      row_sums_size->data[0] = row_sums_dims[0];
      TF_LITE_ENSURE_OK(
          context, context->ResizeTensor(context, row_sums, row_sums_size));
    }
  }

  return kTfLiteOk;
}

bool HasNonZeroZeroPoint(const TfLiteTensor* tensor) {
  if (tensor->params.zero_point != 0) {
    return true;
  }
  if (tensor->quantization.type == kTfLiteAffineQuantization) {
    const auto* affine_quantization =
        reinterpret_cast<const TfLiteAffineQuantization*>(
            tensor->quantization.params);
    if (affine_quantization != nullptr &&
        affine_quantization->zero_point != nullptr) {
      const TfLiteIntArray* zero_points = affine_quantization->zero_point;
      return std::any_of(zero_points->data,
                         zero_points->data + zero_points->size,
                         [](int zero_point) { return zero_point != 0; });
    }
  }
  return false;
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  OpData* op_data = reinterpret_cast<OpData*>(node->user_data);
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  OpContext op_context(context, node);

  bool adj_x = op_context.params->adj_x;
  bool adj_y = op_context.params->adj_y;

  const TfLiteTensor* lhs_data;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kInputLHSTensor, &lhs_data));
  const TfLiteTensor* rhs_data;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kInputRHSTensor, &rhs_data));
  TfLiteTensor* output;
  TF_LITE_ENSURE_OK(context,
                    GetOutputSafe(context, node, kOutputTensor, &output));

  // Support dimensions between 2 and 5, inclusive.
  TF_LITE_ENSURE(context, NumDimensions(lhs_data) >= 2);
  TF_LITE_ENSURE(context, NumDimensions(lhs_data) <= 5);
  TF_LITE_ENSURE(context, NumDimensions(rhs_data) >= 2);
  TF_LITE_ENSURE(context, NumDimensions(rhs_data) <= 5);

  const TfLiteBlockwiseQuantizationV2* rhs_blockwise =
      dequantize::GetBlockwiseQuantizationV2(rhs_data);
  if (rhs_blockwise != nullptr) {
    TF_LITE_ENSURE_EQ(context, lhs_data->type, kTfLiteInt8);
    TF_LITE_ENSURE(context, output->type == kTfLiteInt8 ||
                                output->type == kTfLiteFloat32 ||
                                output->type == kTfLiteFloat16);
    TF_LITE_ENSURE(
        context,
        rhs_data->type == kTfLiteInt2 || rhs_data->type == kTfLiteInt4 ||
            rhs_data->type == kTfLiteUInt4 || rhs_data->type == kTfLiteInt8 ||
            rhs_data->type == kTfLiteUInt8 || rhs_data->type == kTfLiteInt16);
    TF_LITE_ENSURE(context, lhs_data->params.scale > 0.0f &&
                                std::isfinite(lhs_data->params.scale));
    if (output->type == kTfLiteInt8) {
      TF_LITE_ENSURE(context, output->params.scale > 0.0f &&
                                  std::isfinite(output->params.scale));
    }
    TF_LITE_ENSURE_OK(context, dequantize::ValidateBlockwiseQuantizationV2(
                                   context, rhs_data, rhs_blockwise));
    op_data->output_activation_min = std::numeric_limits<int8_t>::min();
    op_data->output_activation_max = std::numeric_limits<int8_t>::max();
  } else {
    TF_LITE_ENSURE(context, lhs_data->type == kTfLiteFloat32 ||
                                lhs_data->type == kTfLiteInt8 ||
                                lhs_data->type == kTfLiteInt16);
    TF_LITE_ENSURE(context, rhs_data->type == kTfLiteFloat32 ||
                                rhs_data->type == kTfLiteInt8 ||
                                rhs_data->type == kTfLiteInt16);
    // Either we have a hybrid quantization with a float32 and an int8 input,
    // an int16 x int8 input pair, or both inputs of the same type.
    TF_LITE_ENSURE(
        context,
        (lhs_data->type == kTfLiteFloat32 && rhs_data->type == kTfLiteInt8) ||
            lhs_data->type == rhs_data->type ||
            (lhs_data->type == kTfLiteInt16 && rhs_data->type == kTfLiteInt8));

    bool valid_output_type = false;
    if (lhs_data->type == kTfLiteFloat32) {
      valid_output_type = output->type == kTfLiteFloat32;
    } else if (lhs_data->type == kTfLiteInt8) {
      valid_output_type =
          output->type == kTfLiteInt8 || output->type == kTfLiteInt32 ||
          output->type == kTfLiteFloat32 || output->type == kTfLiteFloat16;
    } else if (lhs_data->type == kTfLiteInt16) {
      valid_output_type = output->type == kTfLiteInt16;
    }
    if (!valid_output_type) {
      TF_LITE_KERNEL_LOG(
          context,
          "BATCH_MATMUL does not support output type %s for input types %s and "
          "%s.",
          GetName(output->type), GetName(lhs_data->type),
          GetName(rhs_data->type));
      return kTfLiteError;
    }

    for (const TfLiteTensor* tensor : {lhs_data, rhs_data}) {
      if (tensor->quantization.type != kTfLiteNoQuantization &&
          tensor->quantization.type != kTfLiteAffineQuantization) {
        TF_LITE_KERNEL_LOG(
            context,
            "BATCH_MATMUL does not support %s quantization of its inputs.",
            GetName(tensor->quantization.type));
        return kTfLiteError;
      }
    }
    // The hybrid kernel (float left-hand side, int8 right-hand side) doesn't
    // implement zero points for the right-hand side, so it would silently
    // ignore them.
    if (lhs_data->type == kTfLiteFloat32 && rhs_data->type == kTfLiteInt8) {
      if (HasNonZeroZeroPoint(rhs_data)) {
        TF_LITE_KERNEL_LOG(context,
                           "Hybrid BATCH_MATMUL does not support non-zero zero "
                           "points for its int8 right-hand side.");
        return kTfLiteError;
      }
    }
    // The int8 x int8 -> int32 kernel writes raw int32 accumulators without
    // zero-point offsets, so reject non-zero zero points.
    if (lhs_data->type == kTfLiteInt8 && rhs_data->type == kTfLiteInt8 &&
        output->type == kTfLiteInt32) {
      if (HasNonZeroZeroPoint(lhs_data) || HasNonZeroZeroPoint(rhs_data) ||
          HasNonZeroZeroPoint(output)) {
        TF_LITE_KERNEL_LOG(
            context,
            "BATCH_MATMUL with int8 inputs and int32 output does not support "
            "non-zero zero points.");
        return kTfLiteError;
      }
    }
    if (lhs_data->type == kTfLiteInt16) {
      TF_LITE_ENSURE_EQ(context, lhs_data->params.zero_point, 0);
      TF_LITE_ENSURE_EQ(context, rhs_data->params.zero_point, 0);
      TF_LITE_ENSURE_EQ(context, output->params.zero_point, 0);
    }

    if (op_data->scratch_tensor_index == -1) {
      context->AddTensors(context,
                          kNumTempTensorsForAdjoints + kNumTempTensorsForHybrid,
                          &op_data->scratch_tensor_index);
    }
    // Note that quantized inference requires that all tensors have their
    // parameters set. This is usually done during quantized training.
    const bool is_int8_to_float =
        lhs_data->type == kTfLiteInt8 && rhs_data->type == kTfLiteInt8 &&
        (output->type == kTfLiteFloat32 || output->type == kTfLiteFloat16);
    if (is_int8_to_float) {
      for (const TfLiteTensor* tensor : {lhs_data, rhs_data}) {
        TF_LITE_ENSURE(context, tensor->params.scale > 0.0f &&
                                    std::isfinite(tensor->params.scale));
        if (tensor->quantization.type == kTfLiteAffineQuantization) {
          const auto* affine =
              reinterpret_cast<const TfLiteAffineQuantization*>(
                  tensor->quantization.params);
          TF_LITE_ENSURE(context,
                         affine != nullptr && affine->scale != nullptr);
          TF_LITE_ENSURE_EQ(context, affine->scale->size, 1);
          if (affine->zero_point != nullptr) {
            TF_LITE_ENSURE(context, affine->zero_point->size <= 1);
          }
        }
      }
    } else if ((lhs_data->type == kTfLiteInt8 ||
                lhs_data->type == kTfLiteInt16) &&
               output->type != kTfLiteInt32) {
      double real_multiplier = 0.0;
      TF_LITE_ENSURE_STATUS(GetQuantizedConvolutionMultipler(
          context, lhs_data, rhs_data, output, &real_multiplier));
      int exponent;
      QuantizeMultiplier(real_multiplier, &op_data->output_multiplier,
                         &exponent);
      op_data->output_shift = exponent;
      // BatchMatMul has no fused activation functions. Therefore, set
      // output activation min and max to min and max of int8_t or int16_t
      // type.
      if (output->type == kTfLiteInt8) {
        op_data->output_activation_min = std::numeric_limits<int8_t>::min();
        op_data->output_activation_max = std::numeric_limits<int8_t>::max();
      } else {
        op_data->output_activation_min = std::numeric_limits<int16_t>::min();
        op_data->output_activation_max = std::numeric_limits<int16_t>::max();
      }
    }

    TF_LITE_ENSURE_OK(context,
                      InitializeTemporaries(context, node, &op_context));
  }

  const int lhs_rank = NumDimensions(lhs_data);
  const int rhs_rank = NumDimensions(rhs_data);
  const int output_rank = std::max(lhs_rank, rhs_rank);
  const RuntimeShape extended_lhs_shape =
      RuntimeShape::ExtendedShape(output_rank, GetTensorShape(lhs_data));
  const RuntimeShape extended_rhs_shape =
      RuntimeShape::ExtendedShape(output_rank, GetTensorShape(rhs_data));

  // Ensure any batch dimensions obey broadcasting rules.
  for (int i = 0; i < output_rank - 2; ++i) {
    const int lhs_dim = extended_lhs_shape.Dims(i);
    const int rhs_dim = extended_rhs_shape.Dims(i);
    if (lhs_dim != rhs_dim) {
      if (lhs_dim != 1) {
        TF_LITE_ENSURE_EQ(context, rhs_dim, 1);
      }
    }
  }
  // Ensure other dimensions work for matrix multiplication.
  int accum_dim_lhs = adj_x ? extended_lhs_shape.Dims(output_rank - 2)
                            : extended_lhs_shape.Dims(output_rank - 1);
  int accum_dim_rhs = adj_y ? extended_rhs_shape.Dims(output_rank - 1)
                            : extended_rhs_shape.Dims(output_rank - 2);

  TF_LITE_ENSURE_EQ(context, accum_dim_lhs, accum_dim_rhs);
  TfLiteStatus status =
      ResizeOutputTensor(context, extended_lhs_shape, extended_rhs_shape, adj_x,
                         adj_y, output_rank, output);
  return status;
}

template <typename scalar>
void TransposeRowsColumnsImpl(const TfLiteTensor* tensor_in,
                              const scalar* input, TfLiteTensor* tensor_out,
                              scalar* output) {
  RuntimeShape transposed_shape(GetTensorShape(tensor_in));
  RuntimeShape shape(GetTensorShape(tensor_in));
  TransposeParams params;
  int rank = NumDimensions(tensor_in);
  params.perm_count = rank;
  for (int i = 0; i < rank - 2; ++i) {
    params.perm[i] = i;
  }
  // Transpose the last two dimensions.
  params.perm[rank - 2] = rank - 1;
  params.perm[rank - 1] = rank - 2;
  transposed_shape.SetDim(rank - 1, shape.Dims(rank - 2));
  transposed_shape.SetDim(rank - 2, shape.Dims(rank - 1));
  optimized_ops::Transpose(params, shape, input, transposed_shape, output);
}

TfLiteStatus TransposeRowsColumns(TfLiteContext* context,
                                  const TfLiteTensor* tensor_in,
                                  TfLiteTensor* tensor_out) {
  if (tensor_in->type == kTfLiteFloat32) {
    TransposeRowsColumnsImpl<float>(tensor_in, GetTensorData<float>(tensor_in),
                                    tensor_out,
                                    GetTensorData<float>(tensor_out));
    return kTfLiteOk;
  } else if (tensor_in->type == kTfLiteInt8) {
    TransposeRowsColumnsImpl<int8_t>(
        tensor_in, GetTensorData<int8_t>(tensor_in), tensor_out,
        GetTensorData<int8_t>(tensor_out));
    return kTfLiteOk;
  } else if (tensor_in->type == kTfLiteInt16) {
    TransposeRowsColumnsImpl<int16_t>(
        tensor_in, GetTensorData<int16_t>(tensor_in), tensor_out,
        GetTensorData<int16_t>(tensor_out));
    return kTfLiteOk;
  } else {
    TF_LITE_KERNEL_LOG(
        context, "Can only transpose tensors with float, int8 or int16 type.");
    return kTfLiteError;
  }
}

RuntimeShape SwapRowColumnDims(const RuntimeShape& shape) {
  RuntimeShape swapped_shape(shape);
  const int32_t dims = shape.DimensionsCount();
  swapped_shape.SetDim(dims - 2, shape.Dims(dims - 1));
  swapped_shape.SetDim(dims - 1, shape.Dims(dims - 2));
  return swapped_shape;
}

enum class QuantizationGranularity { kPerTensor, kPerChannel };

// Gets the quantization `granularity` of an affine quantized `tensor`.
//
// Fails if `tensor`'s quantization isn't affine.
TfLiteStatus GetQuantizationGranularity(TfLiteContext* context,
                                        const TfLiteTensor* tensor,
                                        QuantizationGranularity& granularity) {
  TF_LITE_ENSURE_EQ(context, tensor->quantization.type,
                    kTfLiteAffineQuantization);
  const auto* affine_quantization =
      reinterpret_cast<TfLiteAffineQuantization*>(tensor->quantization.params);
  TF_LITE_ENSURE(context, affine_quantization);
  TF_LITE_ENSURE(context, affine_quantization->scale);
  granularity = affine_quantization->scale->size > 1
                    ? QuantizationGranularity::kPerChannel
                    : QuantizationGranularity::kPerTensor;
  return kTfLiteOk;
}

TfLiteStatus EvalHybrid(TfLiteContext* context, TfLiteNode* node, OpData* data,
                        const RuntimeShape& input_shape,
                        const TfLiteTensor* input,
                        const RuntimeShape& filter_shape,
                        const TfLiteTensor* filter,
                        TfLiteTensor* input_quantized,
                        TfLiteTensor* scaling_factors,
                        TfLiteTensor* accum_scratch, TfLiteTensor* row_sums,
                        TfLiteTensor* input_offsets, TfLiteTensor* output) {
  const auto* params =
      reinterpret_cast<TfLiteBatchMatMulParams*>(node->builtin_data);
  const int32_t num_input_dims = input_shape.DimensionsCount();

  // Input row/cols have been swapped at this point, so dims are
  // {input_size, num_batches}
  const int input_size = input_shape.Dims(num_input_dims - 2);
  const int batch_size = input_shape.Dims(num_input_dims - 1);

  int num_batches_to_quantize = batch_size;
  for (int i = 0; i < input_shape.DimensionsCount() - 2; ++i) {
    num_batches_to_quantize *= input_shape.Dims(i);
  }
  // Quantize input from float to uint8 + quantization params (scaling factor).
  const int scaling_factor_size = GetTensorShape(scaling_factors).FlatSize();
  TF_LITE_ENSURE(context, scaling_factor_size >= num_batches_to_quantize);
  float* scaling_factors_ptr = GetTensorData<float>(scaling_factors);
  int32_t* input_offset_ptr = nullptr;
  int32_t* row_sums_ptr = nullptr;
  input_offset_ptr = GetTensorData<int32_t>(input_offsets);
  row_sums_ptr = GetTensorData<int32_t>(row_sums);
  if (!params->asymmetric_quantize_inputs) {
    memset(input_offset_ptr, 0, input_offsets->bytes);
  }
  int8_t* quant_data = GetTensorData<int8_t>(input_quantized);
  const int8_t* filter_data = GetTensorData<int8_t>(filter);
  const float* input_ptr = GetTensorData<float>(input);
  // Quantize each batch independently.
  tensor_utils::BatchQuantizeFloats(input_ptr, num_batches_to_quantize,
                                    input_size, quant_data, scaling_factors_ptr,
                                    input_offset_ptr,
                                    params->asymmetric_quantize_inputs);
  float* per_channel_scale_ptr = nullptr;
  QuantizationGranularity granularity = QuantizationGranularity::kPerTensor;
  TF_LITE_ENSURE_OK(context,
                    GetQuantizationGranularity(context, filter, granularity));
  switch (granularity) {
    case QuantizationGranularity::kPerChannel: {
      const auto* affine_quantization =
          reinterpret_cast<TfLiteAffineQuantization*>(
              filter->quantization.params);
      TF_LITE_ENSURE_EQ(context, affine_quantization->quantized_dimension,
                        filter->dims->size - 2);
      TF_LITE_ENSURE_EQ(
          context, affine_quantization->scale->size,
          filter->dims->data[affine_quantization->quantized_dimension]);
      per_channel_scale_ptr = affine_quantization->scale->data;
      break;
    }
    case QuantizationGranularity::kPerTensor: {
      // Per tensor quantization.
      for (int b = 0; b < num_batches_to_quantize; ++b) {
        // Incorporate scaling of the filter
        scaling_factors_ptr[b] *= filter->params.scale;
      }
      break;
    }
  }

  RuntimeShape output_shape = GetTensorShape(output);
  int output_size = 1;
  for (int i = 0; i < output_shape.DimensionsCount(); ++i) {
    output_size *= output_shape.Dims(i);
  }
  std::fill_n(GetTensorData<float>(output), output_size, 0.0f);
  reference_ops::BatchMatMul(filter_shape, filter_data, input_shape, quant_data,
                             scaling_factors_ptr, input_offset_ptr,
                             row_sums_ptr, GetTensorShape(output),
                             GetTensorData<float>(output),
                             &(data->compute_row_sums), per_channel_scale_ptr);

  return kTfLiteOk;
}

TfLiteStatus EvalInt8Int8(TfLiteContext* context, const OpData* data,
                          const RuntimeShape& lhs_shape,
                          const TfLiteTensor* lhs,
                          const RuntimeShape& rhs_shape,
                          const TfLiteTensor* rhs,
                          const RuntimeShape& output_shape,
                          TfLiteTensor* output) {
  // Reuse params struct from FullyConnected Op.
  FullyConnectedParams op_params;
  int32_t input_offset = -lhs->params.zero_point;
  int32_t filter_offset = -rhs->params.zero_point;
  int32_t output_offset = output->params.zero_point;
  op_params.input_offset = input_offset;
  op_params.weights_offset = filter_offset;
  op_params.output_offset = output_offset;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;
  op_params.lhs_cacheable = IsConstantTensor(lhs);
  op_params.rhs_cacheable = IsConstantTensor(rhs);

  reference_ops::BatchMatMul<int8_t, int32_t>(
      op_params, rhs_shape, GetTensorData<int8_t>(rhs), lhs_shape,
      GetTensorData<int8_t>(lhs), GetTensorShape(output),
      GetTensorData<int8_t>(output));

  return kTfLiteOk;
}

TfLiteStatus EvalInt8Int32(TfLiteContext* context, const OpData* data,
                           const RuntimeShape& lhs_shape,
                           const TfLiteTensor* lhs,
                           const RuntimeShape& rhs_shape,
                           const TfLiteTensor* rhs,
                           const RuntimeShape& output_shape,
                           TfLiteTensor* output) {
  // Set BatchMatMul lhs param to rhs(filter) and rhs param to lhs(input). For
  // the reason, see comment of Eval() function.
  reference_ops::BatchMatMul<int8, int8, int32>(
      rhs_shape, GetTensorData<int8>(rhs), lhs_shape, GetTensorData<int8>(lhs),
      GetTensorShape(output), GetTensorData<int32>(output));
  return kTfLiteOk;
}

TfLiteStatus EvalInt8Float(TfLiteContext* context, const OpData* data,
                           const RuntimeShape& lhs_shape,
                           const TfLiteTensor* lhs,
                           const RuntimeShape& rhs_shape,
                           const TfLiteTensor* rhs,
                           const RuntimeShape& output_shape,
                           TfLiteTensor* output) {
  const int32_t input_offset = -lhs->params.zero_point;
  const int32_t filter_offset = -rhs->params.zero_point;
  const double combined_scale = static_cast<double>(lhs->params.scale) *
                                static_cast<double>(rhs->params.scale);
  if (output->type == kTfLiteFloat16) {
    TfLiteFloat16* output_data = GetTensorData<TfLiteFloat16>(output);
    reference_ops::BatchMatMulInt8ToFloat(
        rhs_shape, GetTensorData<int8_t>(rhs), filter_offset, lhs_shape,
        GetTensorData<int8_t>(lhs), input_offset, combined_scale, output_shape,
        [output_data](size_t idx, float val) {
          output_data[idx].data =
              Eigen::numext::bit_cast<uint16_t>(Eigen::half(val));
        });
  } else {
    float* output_data = GetTensorData<float>(output);
    reference_ops::BatchMatMulInt8ToFloat(
        rhs_shape, GetTensorData<int8_t>(rhs), filter_offset, lhs_shape,
        GetTensorData<int8_t>(lhs), input_offset, combined_scale, output_shape,
        [output_data](size_t idx, float val) { output_data[idx] = val; });
  }
  return kTfLiteOk;
}

TfLiteStatus EvalInt16(TfLiteContext* context, const OpData* data,
                       const RuntimeShape& lhs_shape, const TfLiteTensor* lhs,
                       const RuntimeShape& rhs_shape, const TfLiteTensor* rhs,
                       const RuntimeShape& output_shape, TfLiteTensor* output) {
  // Reuse params struct from FullyConnected Op.
  FullyConnectedParams op_params;
  int32_t input_offset = -lhs->params.zero_point;
  int32_t filter_offset = -rhs->params.zero_point;
  int32_t output_offset = output->params.zero_point;
  op_params.input_offset = input_offset;
  op_params.weights_offset = filter_offset;
  op_params.output_offset = output_offset;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;

  reference_ops::BatchMatMul<int16_t, int64_t>(
      op_params, rhs_shape, GetTensorData<int16_t>(rhs), lhs_shape,
      GetTensorData<int16_t>(lhs), GetTensorShape(output),
      GetTensorData<int16_t>(output));
  return kTfLiteOk;
}

TfLiteStatus EvalInt16Int8(TfLiteContext* context, const OpData* data,
                           const RuntimeShape& lhs_shape,
                           const TfLiteTensor* lhs,
                           const RuntimeShape& rhs_shape,
                           const TfLiteTensor* rhs,
                           const RuntimeShape& output_shape,
                           TfLiteTensor* output) {
  // Reuse params struct from FullyConnected Op.
  FullyConnectedParams op_params;
  op_params.input_offset = -lhs->params.zero_point;
  op_params.weights_offset = -rhs->params.zero_point;
  op_params.output_offset = output->params.zero_point;
  op_params.output_multiplier = data->output_multiplier;
  op_params.output_shift = data->output_shift;
  op_params.quantized_activation_min = data->output_activation_min;
  op_params.quantized_activation_max = data->output_activation_max;

  reference_ops::BatchMatMul<int8_t, int64_t, int16_t, int16_t>(
      op_params, rhs_shape, GetTensorData<int8_t>(rhs), lhs_shape,
      GetTensorData<int16_t>(lhs), GetTensorShape(output),
      GetTensorData<int16_t>(output));

  return kTfLiteOk;
}

TfLiteStatus EvalQuantized(TfLiteContext* context, TfLiteNode* node,
                           OpData* data, const RuntimeShape& lhs_shape,
                           const TfLiteTensor* lhs,
                           const RuntimeShape& rhs_shape,
                           const TfLiteTensor* rhs, TfLiteTensor* output) {
  if (lhs->type == kTfLiteFloat32 && rhs->type == kTfLiteInt8) {
    TF_LITE_ENSURE_EQ(context, output->type, kTfLiteFloat32);
    TfLiteTensor* input_quantized;
    TF_LITE_ENSURE_OK(context, GetTemporarySafe(context, node, /*index=*/2,
                                                &input_quantized));
    TfLiteTensor* scaling_factors;
    TF_LITE_ENSURE_OK(context, GetTemporarySafe(context, node, /*index=*/3,
                                                &scaling_factors));
    TfLiteTensor* accum_scratch;
    TF_LITE_ENSURE_OK(
        context, GetTemporarySafe(context, node, /*index=*/4, &accum_scratch));
    TfLiteTensor* input_offsets;
    TF_LITE_ENSURE_OK(
        context, GetTemporarySafe(context, node, /*index=*/5, &input_offsets));
    TfLiteTensor* row_sums;
    TF_LITE_ENSURE_OK(context,
                      GetTemporarySafe(context, node, /*index=*/6, &row_sums));
    return EvalHybrid(context, node, data, lhs_shape, lhs, rhs_shape, rhs,
                      input_quantized, scaling_factors, accum_scratch, row_sums,
                      input_offsets, output);
  } else if (lhs->type == kTfLiteInt8 && rhs->type == kTfLiteInt8) {
    if (output->type == kTfLiteInt8) {
      return EvalInt8Int8(context, data, lhs_shape, lhs, rhs_shape, rhs,
                          GetTensorShape(output), output);
    } else if (output->type == kTfLiteFloat32 ||
               output->type == kTfLiteFloat16) {
      return EvalInt8Float(context, data, lhs_shape, lhs, rhs_shape, rhs,
                           GetTensorShape(output), output);
    } else if (output->type == kTfLiteInt32) {
      return EvalInt8Int32(context, data, lhs_shape, lhs, rhs_shape, rhs,
                           GetTensorShape(output), output);
    } else {
      TF_LITE_KERNEL_LOG(
          context,
          "BATCH_MATMUL with int8 inputs does not support output type %s.\n",
          GetName(output->type));
      return kTfLiteError;
    }
  } else if (lhs->type == kTfLiteInt16 && rhs->type == kTfLiteInt16) {
    TF_LITE_ENSURE_EQ(context, output->type, kTfLiteInt16);
    return EvalInt16(context, data, lhs_shape, lhs, rhs_shape, rhs,
                     GetTensorShape(output), output);
  } else if (lhs->type == kTfLiteInt16 && rhs->type == kTfLiteInt8) {
    TF_LITE_ENSURE_EQ(context, output->type, kTfLiteInt16);
    return EvalInt16Int8(context, data, lhs_shape, lhs, rhs_shape, rhs,
                         GetTensorShape(output), output);
  } else {
    TF_LITE_KERNEL_LOG(
        context,
        "Currently only hybrid, int8 and int16 quantization are supported.\n");
    return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus EvalInt8BlockwiseRhs(
    TfLiteContext* context, const OpData* data, const TfLiteTensor* lhs,
    const TfLiteTensor* rhs, const TfLiteBlockwiseQuantizationV2* rhs_blockwise,
    bool adj_x, bool adj_y, TfLiteTensor* output) {
  TF_LITE_ENSURE_OK(context, dequantize::ValidateBlockwiseQuantizationV2(
                                 context, rhs, rhs_blockwise));

  const RuntimeShape output_shape = GetTensorShape(output);
  if (output_shape.FlatSize() == 0) {
    return kTfLiteOk;
  }
  TF_LITE_ENSURE(context, output->data.raw != nullptr);

  const RuntimeShape orig_lhs_shape = GetTensorShape(lhs);
  const RuntimeShape orig_rhs_shape = GetTensorShape(rhs);
  const int lhs_rank = orig_lhs_shape.DimensionsCount();
  const int rhs_rank = orig_rhs_shape.DimensionsCount();
  const int output_rank = output_shape.DimensionsCount();

  const int M = output_shape.Dims(output_rank - 2);
  const int N = output_shape.Dims(output_rank - 1);
  const int K = adj_x ? orig_lhs_shape.Dims(lhs_rank - 2)
                      : orig_lhs_shape.Dims(lhs_rank - 1);
  if (K == 0) {
    if (output->type == kTfLiteInt8) {
      const int32_t clamped_zero =
          std::clamp(output->params.zero_point, data->output_activation_min,
                     data->output_activation_max);
      std::fill_n(GetTensorData<int8_t>(output), output_shape.FlatSize(),
                  static_cast<int8_t>(clamped_zero));
    } else if (output->type == kTfLiteFloat16) {
      std::fill_n(GetTensorData<TfLiteFloat16>(output), output_shape.FlatSize(),
                  TfLiteFloat16{0});
    } else {
      std::fill_n(GetTensorData<float>(output), output_shape.FlatSize(), 0.0f);
    }
    return kTfLiteOk;
  }
  TF_LITE_ENSURE(context, GetTensorData<int8_t>(lhs) != nullptr);

  TF_LITE_ENSURE_OK(context, dequantize::ValidateBlockwiseQuantizationV2Buffers(
                                 context, rhs, rhs_blockwise));
  const TfLiteTensor* scale_tensor = &context->tensors[rhs_blockwise->scale];
  const TfLiteTensor* zp_tensor = nullptr;
  if (rhs_blockwise->zero_point != kTfLiteOptionalTensor) {
    zp_tensor = &context->tensors[rhs_blockwise->zero_point];
  }

  dequantize::BlockwiseQuantizedValues rhs_values;
  TF_LITE_ENSURE_OK(context, dequantize::GetBlockwiseQuantizedValues(
                                 context, rhs, &rhs_values));
  const int8_t* rhs_int8_data = rhs_values.int8_data;
  const uint8_t* rhs_uint8_data = rhs_values.uint8_data;
  const int16_t* rhs_int16_data = rhs_values.int16_data;

  const std::vector<float> scales =
      dequantize::ReadBlockwiseParamsAsFloat(scale_tensor);
  std::vector<float> zero_points = {0.0f};
  if (zp_tensor != nullptr) {
    zero_points = dequantize::ReadBlockwiseParamsAsFloat(zp_tensor);
  }

  auto make_strides = [](const RuntimeShape& shape) {
    const int rank = shape.DimensionsCount();
    std::vector<int64_t> strides(rank, 1);
    for (int d = rank - 2; d >= 0; --d) {
      strides[d] = strides[d + 1] * shape.Dims(d + 1);
    }
    return strides;
  };

  const std::vector<int64_t> lhs_strides = make_strides(orig_lhs_shape);
  const std::vector<int64_t> rhs_strides = make_strides(orig_rhs_shape);
  const std::vector<int64_t> scale_strides =
      dequantize::GetBlockwiseParamsStrides(scale_tensor, rhs_rank);
  const std::vector<int64_t> zp_strides =
      dequantize::GetBlockwiseParamsStrides(zp_tensor, rhs_rank);

  const int64_t m_stride_lhs =
      adj_x ? lhs_strides[lhs_rank - 1] : lhs_strides[lhs_rank - 2];
  const int64_t k_stride_lhs =
      adj_x ? lhs_strides[lhs_rank - 2] : lhs_strides[lhs_rank - 1];

  const int k_axis_rhs = adj_y ? (rhs_rank - 1) : (rhs_rank - 2);
  const int n_axis_rhs = adj_y ? (rhs_rank - 2) : (rhs_rank - 1);
  const int64_t k_stride_rhs = rhs_strides[k_axis_rhs];
  const int64_t n_stride_rhs = rhs_strides[n_axis_rhs];
  const int k_block_size = rhs_blockwise->block_shape->data[k_axis_rhs];
  const int n_block_size = rhs_blockwise->block_shape->data[n_axis_rhs];
  const int num_k_blocks = 1 + (K - 1) / k_block_size;

  const int batch_rank = output_rank - 2;
  const int lhs_lead = output_rank - lhs_rank;
  const int rhs_lead = output_rank - rhs_rank;
  int64_t num_batches = 1;
  for (int b = 0; b < batch_rank; ++b) {
    num_batches *= output_shape.Dims(b);
  }

  const int8_t* lhs_data = GetTensorData<int8_t>(lhs);
  const bool is_int8_output = output->type == kTfLiteInt8;
  const bool is_float16_output = output->type == kTfLiteFloat16;
  const bool is_float32_output = output->type == kTfLiteFloat32;
  TF_LITE_ENSURE(context,
                 is_int8_output || is_float16_output || is_float32_output);
  int8_t* output_int8 =
      is_int8_output ? GetTensorData<int8_t>(output) : nullptr;
  float* output_float =
      is_float32_output ? GetTensorData<float>(output) : nullptr;
  TfLiteFloat16* output_float16 =
      is_float16_output ? GetTensorData<TfLiteFloat16>(output) : nullptr;
  const int32_t lhs_zp = lhs->params.zero_point;
  const double lhs_scale = static_cast<double>(lhs->params.scale);
  const int32_t output_zp = is_int8_output ? output->params.zero_point : 0;
  const double lhs_to_out_scale =
      is_int8_output ? (lhs_scale / static_cast<double>(output->params.scale))
                     : 0.0;

  std::vector<int32_t> x_row(K);
  std::vector<int64_t> lhs_block_sums(num_k_blocks);

  for (int64_t batch_idx = 0; batch_idx < num_batches; ++batch_idx) {
    int64_t rem = batch_idx;
    int64_t lhs_batch_offset = 0;
    int64_t rhs_batch_offset = 0;
    int64_t scale_batch_offset = 0;
    int64_t zp_batch_offset = 0;
    for (int b = batch_rank - 1; b >= 0; --b) {
      const int out_dim = output_shape.Dims(b);
      const int coord = static_cast<int>(rem % out_dim);
      rem /= out_dim;
      if (b >= lhs_lead) {
        const int lhs_axis = b - lhs_lead;
        const int lhs_coord = (orig_lhs_shape.Dims(lhs_axis) == 1) ? 0 : coord;
        lhs_batch_offset += lhs_coord * lhs_strides[lhs_axis];
      }
      if (b >= rhs_lead) {
        const int rhs_axis = b - rhs_lead;
        const int rhs_coord = (orig_rhs_shape.Dims(rhs_axis) == 1) ? 0 : coord;
        rhs_batch_offset += rhs_coord * rhs_strides[rhs_axis];
        const int rhs_block_coord =
            rhs_coord / rhs_blockwise->block_shape->data[rhs_axis];
        scale_batch_offset += rhs_block_coord * scale_strides[rhs_axis];
        zp_batch_offset += rhs_block_coord * zp_strides[rhs_axis];
      }
    }

    const int8_t* lhs_batch_ptr = lhs_data + lhs_batch_offset;
    const int64_t out_batch_offset = batch_idx * (static_cast<int64_t>(M) * N);

    for (int m = 0; m < M; ++m) {
      const int8_t* lhs_row_ptr = lhs_batch_ptr + m * m_stride_lhs;
      for (int kb = 0; kb < num_k_blocks; ++kb) {
        const int k_start = kb * k_block_size;
        const int k_end = k_start + std::min(k_block_size, K - k_start);
        int64_t sum_x = 0;
        for (int k = k_start; k < k_end; ++k) {
          const int32_t x_centered =
              static_cast<int32_t>(lhs_row_ptr[k * k_stride_lhs]) - lhs_zp;
          x_row[k] = x_centered;
          sum_x += x_centered;
        }
        lhs_block_sums[kb] = sum_x;
      }

      const int64_t out_row_offset =
          out_batch_offset + static_cast<int64_t>(m) * N;
      for (int n = 0; n < N; ++n) {
        const int64_t rhs_col_offset = rhs_batch_offset + n * n_stride_rhs;
        const int n_block = n / n_block_size;
        const int64_t scale_base =
            scale_batch_offset + n_block * scale_strides[n_axis_rhs];
        const int64_t zp_base =
            zp_batch_offset + n_block * zp_strides[n_axis_rhs];

        double acc_unscaled = 0.0;
        for (int kb = 0; kb < num_k_blocks; ++kb) {
          const int k_start = kb * k_block_size;
          const int k_end = k_start + std::min(k_block_size, K - k_start);
          int64_t dot_xw = 0;
          if (rhs_int8_data != nullptr) {
            const int8_t* rhs_col_ptr = rhs_int8_data + rhs_col_offset;
            for (int k = k_start; k < k_end; ++k) {
              dot_xw += static_cast<int64_t>(x_row[k]) *
                        static_cast<int64_t>(rhs_col_ptr[k * k_stride_rhs]);
            }
          } else if (rhs_uint8_data != nullptr) {
            const uint8_t* rhs_col_ptr = rhs_uint8_data + rhs_col_offset;
            for (int k = k_start; k < k_end; ++k) {
              dot_xw += static_cast<int64_t>(x_row[k]) *
                        static_cast<int64_t>(rhs_col_ptr[k * k_stride_rhs]);
            }
          } else {
            const int16_t* rhs_col_ptr = rhs_int16_data + rhs_col_offset;
            for (int k = k_start; k < k_end; ++k) {
              dot_xw += static_cast<int64_t>(x_row[k]) *
                        static_cast<int64_t>(rhs_col_ptr[k * k_stride_rhs]);
            }
          }
          const float scale_w =
              scales[scale_base + kb * scale_strides[k_axis_rhs]];
          const float zp_w = zero_points[zp_base + kb * zp_strides[k_axis_rhs]];
          acc_unscaled += static_cast<double>(scale_w) *
                          (static_cast<double>(dot_xw) -
                           static_cast<double>(zp_w) *
                               static_cast<double>(lhs_block_sums[kb]));
        }

        const int64_t out_index = out_row_offset + n;
        if (output_int8 != nullptr) {
          const double rounded = std::round(acc_unscaled * lhs_to_out_scale) +
                                 static_cast<double>(output_zp);
          if (std::isnan(rounded)) {
            output_int8[out_index] = 0;
          } else {
            const double clamped = std::clamp(
                rounded, static_cast<double>(data->output_activation_min),
                static_cast<double>(data->output_activation_max));
            output_int8[out_index] =
                static_cast<int8_t>(static_cast<int32_t>(clamped));
          }
        } else {
          const float value = static_cast<float>(acc_unscaled * lhs_scale);
          if (output_float16 != nullptr) {
            output_float16[out_index].data =
                Eigen::numext::bit_cast<uint16_t>(Eigen::half(value));
          } else if (output_float != nullptr) {
            output_float[out_index] = value;
          }
        }
      }
    }
  }
  return kTfLiteOk;
}

TfLiteTensor* GetTempRhs(TfLiteContext* context, TfLiteNode* node,
                         const TfLiteTensor* rhs) {
  TfLiteTensor* transposed_rhs = GetTemporary(context, node, 1);
  if (transposed_rhs == nullptr) {
    return nullptr;
  }

  TfLiteIntArrayFree(transposed_rhs->dims);
  transposed_rhs->dims = TfLiteIntArrayCopy(rhs->dims);
  std::swap(transposed_rhs->dims->data[transposed_rhs->dims->size - 1],
            transposed_rhs->dims->data[transposed_rhs->dims->size - 2]);
  if (rhs->type == kTfLiteInt8 || rhs->type == kTfLiteInt16) {
    // Get the quantization params from the RHS tensor.
    transposed_rhs->params.scale = rhs->params.scale;
    transposed_rhs->params.zero_point = rhs->params.zero_point;
    if (rhs->quantization.type == kTfLiteAffineQuantization) {
      transposed_rhs->quantization.type = rhs->quantization.type;
      if (transposed_rhs->quantization.params) {
        auto* transposed_rhs_affine_quantization =
            reinterpret_cast<TfLiteAffineQuantization*>(
                transposed_rhs->quantization.params);
        TfLiteIntArrayFree(transposed_rhs_affine_quantization->zero_point);
        TfLiteFloatArrayFree(transposed_rhs_affine_quantization->scale);
        free(transposed_rhs->quantization.params);
      }
      transposed_rhs->quantization.params =
          malloc(sizeof(TfLiteAffineQuantization));
      const auto* rhs_affine_quantization =
          reinterpret_cast<TfLiteAffineQuantization*>(rhs->quantization.params);
      auto* transposed_rhs_affine_quantization =
          reinterpret_cast<TfLiteAffineQuantization*>(
              transposed_rhs->quantization.params);
      int quantized_dimension = rhs_affine_quantization->quantized_dimension;
      if (quantized_dimension == rhs->dims->size - 1) {
        quantized_dimension = rhs->dims->size - 2;
      } else if (quantized_dimension == rhs->dims->size - 2) {
        quantized_dimension = rhs->dims->size - 1;
      }
      transposed_rhs_affine_quantization->quantized_dimension =
          quantized_dimension;
      transposed_rhs_affine_quantization->zero_point =
          TfLiteIntArrayCopy(rhs_affine_quantization->zero_point);
      transposed_rhs_affine_quantization->scale =
          TfLiteFloatArrayCopy(rhs_affine_quantization->scale);
    }
  }
  return transposed_rhs;
}

TfLiteTensor* GetTempLhs(TfLiteContext* context, TfLiteNode* node,
                         const TfLiteTensor* lhs) {
  TfLiteTensor* transposed_lhs = GetTemporary(context, node, 0);
  if (transposed_lhs == nullptr) {
    return nullptr;
  }

  if (lhs->type == kTfLiteInt8 || lhs->type == kTfLiteInt16) {
    // Get the quantization params from the LHS tensor.
    transposed_lhs->params.scale = lhs->params.scale;
    transposed_lhs->params.zero_point = lhs->params.zero_point;
  }
  return transposed_lhs;
}

// Perform a batch matrix multiply on
// LHS <..., A, B>  X  RHS<..., B, C>
// where the leading dimensions of LHS and RHS obey broadcasting rules
// (this Op will apply broadcasting rules).
// We assume that LHS and RHS are both row oriented (adjacent values in memory
// are in the same row) and will output in the same memory layout. However,
// our fast GEMM libraries assume RCC layout (LHS row oriented,
// RHS column oriented, output column oriented). Therefore, we perform
// RHS <..., C, B> X LHS <..., B, A>
// where output is a C X A column-oriented, which is equivalent to
// A X C row-oriented.
TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  OpContext op_context(context, node);
  OpData* op_data = reinterpret_cast<OpData*>(node->user_data);
  const TfLiteTensor* lhs;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kInputLHSTensor, &lhs));
  const TfLiteTensor* rhs;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kInputRHSTensor, &rhs));
  TfLiteTensor* output;
  TF_LITE_ENSURE_OK(context,
                    GetOutputSafe(context, node, kOutputTensor, &output));
  RuntimeShape orig_lhs_shape = GetTensorShape(lhs);
  RuntimeShape orig_rhs_shape = GetTensorShape(rhs);

  bool adj_y = op_context.params->adj_y;
  bool adj_x = op_context.params->adj_x;

  if (const TfLiteBlockwiseQuantizationV2* rhs_blockwise =
          dequantize::GetBlockwiseQuantizationV2(rhs);
      rhs_blockwise != nullptr) {
    return EvalInt8BlockwiseRhs(context, op_data, lhs, rhs, rhs_blockwise,
                                adj_x, adj_y, output);
  }

  int32_t rhs_dims_count = orig_rhs_shape.DimensionsCount();
  int32_t lhs_dims_count = orig_lhs_shape.DimensionsCount();
  // Compress ops where rhs shape is [..., 1, X, Y] and lhs shape is
  // [..., Q, R, S] which is equivalent to rhs: [..., X, Y] and
  // lhs: [..., Q * R, S].
  // This compression is only valid when adj_x is false. If we squash the
  // batch dimension 'Q' into the row dimension 'R' and then transpose the
  // resulting [..., Q * R, S] matrix, we will incorrectly scramble the data
  // across batches.
  if (!adj_x && rhs_dims_count > 2 && lhs_dims_count > 2) {
    int rhs_one = orig_rhs_shape.DimsData()[rhs_dims_count - 3];
    if (rhs_one == 1) {
      int32_t* lhs_dims = orig_lhs_shape.DimsData();
      int32_t* rhs_dims = orig_rhs_shape.DimsData();
      RuntimeShape tmp_l(lhs_dims_count - 1, lhs_dims);
      tmp_l.SetDim(lhs_dims_count - 3,
                   lhs_dims[lhs_dims_count - 3] * lhs_dims[lhs_dims_count - 2]);
      tmp_l.SetDim(lhs_dims_count - 2, lhs_dims[lhs_dims_count - 1]);
      orig_lhs_shape.ReplaceWith(tmp_l.DimensionsCount(), tmp_l.DimsData());
      RuntimeShape tmp_r(rhs_dims_count - 1, orig_rhs_shape.DimsData());
      tmp_r.SetDim(rhs_dims_count - 3, rhs_dims[rhs_dims_count - 2]);
      tmp_r.SetDim(rhs_dims_count - 2, rhs_dims[rhs_dims_count - 1]);
      orig_rhs_shape.ReplaceWith(tmp_r.DimensionsCount(), tmp_r.DimsData());
    }
  }
  rhs_dims_count = orig_rhs_shape.DimensionsCount();
  lhs_dims_count = orig_lhs_shape.DimensionsCount();
  const TfLiteTensor* lhs_tensor = adj_x ? GetTempLhs(context, node, lhs) : lhs;
  const TfLiteTensor* rhs_tensor = adj_y ? rhs : GetTempRhs(context, node, rhs);
  if (!adj_y) {
    // TODO(b/154760341) Constant tensors should already be transposed, but
    // we transpose once if necessary for now.
    if (!(IsConstantTensor(rhs) && op_data->rhs_transposed)) {
      TransposeRowsColumns(context, rhs, GetTemporary(context, node, 1));
      op_data->rhs_transposed = true;
    }
  }
  if (adj_x) {
    TransposeRowsColumns(context, lhs, GetTemporary(context, node, 0));
  }
  RuntimeShape rhs_shape =
      adj_y ? orig_rhs_shape : SwapRowColumnDims(orig_rhs_shape);
  RuntimeShape lhs_shape =
      adj_x ? orig_lhs_shape : SwapRowColumnDims(orig_lhs_shape);

  switch (rhs->type) {
    case kTfLiteFloat32:
      TF_LITE_ENSURE_EQ(context, lhs_tensor->type, kTfLiteFloat32);
      TF_LITE_ENSURE_EQ(context, output->type, kTfLiteFloat32);
      // Note we pass RHS args first, LHS args second. See note above.
      reference_ops::BatchMatMul(rhs_shape, GetTensorData<float>(rhs_tensor),
                                 lhs_shape, GetTensorData<float>(lhs_tensor),
                                 GetTensorShape(output),
                                 GetTensorData<float>(output));
      break;
    case kTfLiteInt8:
    case kTfLiteInt16:
      return EvalQuantized(context, node, op_data, lhs_shape, lhs_tensor,
                           rhs_shape, rhs_tensor, output);
    default:
      TF_LITE_KERNEL_LOG(context,
                         "Currently BatchMatMul doesn't support type: %s",
                         GetName(lhs->type));
      return kTfLiteError;
  }
  return kTfLiteOk;
}

}  // namespace batch_matmul

TfLiteRegistration* Register_BATCH_MATMUL_REF() {
  static TfLiteRegistration r = {batch_matmul::Init, batch_matmul::Free,
                                 batch_matmul::Prepare, batch_matmul::Eval};
  return &r;
}

TfLiteRegistration* Register_BATCH_MATMUL() {
  return Register_BATCH_MATMUL_REF();
}

}  // namespace builtin
}  // namespace ops
}  // namespace tflite
