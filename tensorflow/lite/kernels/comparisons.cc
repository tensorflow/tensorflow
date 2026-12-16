/* Copyright 2018 The TensorFlow Authors. All Rights Reserved.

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
#include "tensorflow/lite/kernels/internal/reference/comparisons.h"

#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include "Eigen/Core"  // from @eigen_archive
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/kernels/internal/compatibility.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/string_comparisons.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/string_util.h"

namespace tflite {
namespace ops {
namespace builtin {
namespace comparisons {
namespace {

constexpr int kInputTensor1 = 0;
constexpr int kInputTensor2 = 1;
constexpr int kOutputTensor = 0;

TfLiteStatus ComparisonPrepareCommon(TfLiteContext* context, TfLiteNode* node,
                                     bool is_string_allowed) {
  TF_LITE_ENSURE_EQ(context, NumInputs(node), 2);
  TF_LITE_ENSURE_EQ(context, NumOutputs(node), 1);

  const TfLiteTensor* input1;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kInputTensor1, &input1));
  const TfLiteTensor* input2;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kInputTensor2, &input2));
  TfLiteTensor* output;
  TF_LITE_ENSURE_OK(context,
                    GetOutputSafe(context, node, kOutputTensor, &output));

  // Don't support string.
  if (!is_string_allowed) {
    TF_LITE_ENSURE(context, input1->type != kTfLiteString);
  }
  // Currently only support tensors have the same type.
  TF_LITE_ENSURE_TYPES_EQ(context, input1->type, input2->type);
  if (input1->type == kTfLiteInt16) {
    TF_LITE_ENSURE_EQ(context,
                      input1->quantization.type == kTfLiteNoQuantization,
                      input2->quantization.type == kTfLiteNoQuantization);
  }
  const bool is_quantized =
      input1->type == kTfLiteUInt8 || input1->type == kTfLiteInt8 ||
      (input1->type == kTfLiteInt16 &&
       input1->quantization.type != kTfLiteNoQuantization);
  if (is_quantized) {
    TF_LITE_ENSURE(context, input1->params.scale > 0.0f &&
                                std::isfinite(input1->params.scale));
    TF_LITE_ENSURE(context, input2->params.scale > 0.0f &&
                                std::isfinite(input2->params.scale));
    int32_t integer_type_min = 0;
    int32_t integer_type_max = 0;
    if (input1->type == kTfLiteUInt8) {
      integer_type_min = std::numeric_limits<uint8_t>::min();
      integer_type_max = std::numeric_limits<uint8_t>::max();
    } else if (input1->type == kTfLiteInt8) {
      integer_type_min = std::numeric_limits<int8_t>::min();
      integer_type_max = std::numeric_limits<int8_t>::max();
    } else {
      integer_type_min = std::numeric_limits<int16_t>::min();
      integer_type_max = std::numeric_limits<int16_t>::max();
    }
    TF_LITE_ENSURE(context, input1->params.zero_point >= integer_type_min &&
                                input1->params.zero_point <= integer_type_max);
    TF_LITE_ENSURE(context, input2->params.zero_point >= integer_type_min &&
                                input2->params.zero_point <= integer_type_max);
  }
  output->type = kTfLiteBool;

  bool requires_broadcast = !HaveSameShapes(input1, input2);

  TfLiteIntArray* output_size = nullptr;
  if (requires_broadcast) {
    TF_LITE_ENSURE_OK(context, CalculateShapeForBroadcast(
                                   context, input1, input2, &output_size));
  } else {
    output_size = TfLiteIntArrayCopy(input1->dims);
  }

  return context->ResizeTensor(context, output, output_size);
}

TfLiteStatus ComparisonPrepare(TfLiteContext* context, TfLiteNode* node) {
  return ComparisonPrepareCommon(context, node, false);
}

TfLiteStatus ComparisonPrepareStringAllowed(TfLiteContext* context,
                                            TfLiteNode* node) {
  return ComparisonPrepareCommon(context, node, true);
}

template <typename input_dtype, typename OpName>
void ComparisonQuantized(const TfLiteTensor* input1, const TfLiteTensor* input2,
                         TfLiteTensor* output, bool requires_broadcast) {
  if (input1->type == kTfLiteUInt8 || input1->type == kTfLiteInt8 ||
      input1->type == kTfLiteInt16) {
    auto input1_offset = -input1->params.zero_point;
    auto input2_offset = -input2->params.zero_point;
    // Rescale relative to the larger input scale so that both multipliers stay
    // strictly below 1 (required by
    // MultiplyByQuantizedMultiplierSmallerThanOneExp) and adjacent quantized
    // values stay distinct regardless of the absolute scale. The offset input
    // fits in 9 signed bits for 8-bit types (17 for int16), so shifting by 20
    // (14 for int16) cannot overflow int32.
    const int left_shift = (input1->type == kTfLiteInt16) ? 14 : 20;
    double input1_scale = input1->params.scale;
    double input2_scale = input2->params.scale;
    const double twice_max_input_scale =
        2 * std::max(input1_scale, input2_scale);
    if (twice_max_input_scale > 0) {
      input1_scale /= twice_max_input_scale;
      input2_scale /= twice_max_input_scale;
    }

    int32 input1_multiplier;
    int32 input2_multiplier;
    int input1_shift;
    int input2_shift;
    QuantizeMultiplierSmallerThanOneExp(input1_scale, &input1_multiplier,
                                        &input1_shift);
    QuantizeMultiplierSmallerThanOneExp(input2_scale, &input2_multiplier,
                                        &input2_shift);

    ComparisonParams op_params;
    op_params.left_shift = left_shift;
    op_params.input1_offset = input1_offset;
    op_params.input1_multiplier = input1_multiplier;
    op_params.input1_shift = input1_shift;
    op_params.input2_offset = input2_offset;
    op_params.input2_multiplier = input2_multiplier;
    op_params.input2_shift = input2_shift;
    if (requires_broadcast) {
      reference_ops::BroadcastComparison4DSlowWithScaling<input_dtype, OpName>(
          op_params, GetTensorShape(input1), GetTensorData<input_dtype>(input1),
          GetTensorShape(input2), GetTensorData<input_dtype>(input2),
          GetTensorShape(output), GetTensorData<bool>(output));
    } else {
      reference_ops::ComparisonWithScaling<input_dtype, OpName>(
          op_params, GetTensorShape(input1), GetTensorData<input_dtype>(input1),
          GetTensorShape(input2), GetTensorData<input_dtype>(input2),
          GetTensorShape(output), GetTensorData<bool>(output));
    }
  }
}

template <typename T, typename OpName>
void Comparison(const TfLiteTensor* input1, const TfLiteTensor* input2,
                TfLiteTensor* output, bool requires_broadcast) {
  ComparisonParams op_params;
  requires_broadcast
      ? reference_ops::BroadcastComparison4DSlowImpl<T, OpName>(
            op_params, GetTensorShape(input1), GetTensorData<T>(input1),
            GetTensorShape(input2), GetTensorData<T>(input2),
            GetTensorShape(output), GetTensorData<bool>(output))
      : reference_ops::ComparisonImpl<T, OpName>(
            op_params, GetTensorShape(input1), GetTensorData<T>(input1),
            GetTensorShape(input2), GetTensorData<T>(input2),
            GetTensorShape(output), GetTensorData<bool>(output));
}

void ComparisonString(bool (*opname)(const StringRef&, const StringRef&),
                      const TfLiteTensor* input1, const TfLiteTensor* input2,
                      TfLiteTensor* output, bool requires_broadcast) {
  bool* output_data = GetTensorData<bool>(output);
  if (requires_broadcast) {
    reference_ops::BroadcastComparison4DSlowStringImpl(
        opname, GetTensorShape(input1), input1, GetTensorShape(input2), input2,
        GetTensorShape(output), output_data);
  } else {
    reference_ops::ComparisonStringImpl(opname, GetTensorShape(input1), input1,
                                        GetTensorShape(input2), input2,
                                        GetTensorShape(output), output_data);
  }
}

TfLiteStatus EqualEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteTensor* input1;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kInputTensor1, &input1));
  const TfLiteTensor* input2;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kInputTensor2, &input2));
  TfLiteTensor* output;
  TF_LITE_ENSURE_OK(context,
                    GetOutputSafe(context, node, kOutputTensor, &output));
  bool requires_broadcast = !HaveSameShapes(input1, input2);
  switch (input1->type) {
    case kTfLiteBool:
      Comparison<bool, reference_ops::EqualFn<bool>>(input1, input2, output,
                                                     requires_broadcast);
      break;
    case kTfLiteFloat32:
      Comparison<float, reference_ops::EqualFn<float>>(input1, input2, output,
                                                       requires_broadcast);
      break;
    case kTfLiteFloat16:
      Comparison<Eigen::half, reference_ops::EqualFn<Eigen::half>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteInt16:
      if (input1->quantization.type == kTfLiteNoQuantization) {
        Comparison<int16_t, reference_ops::EqualFn<int16_t>>(
            input1, input2, output, requires_broadcast);
      } else {
        ComparisonQuantized<int16_t, reference_ops::EqualFn<int32_t>>(
            input1, input2, output, requires_broadcast);
      }
      break;
    case kTfLiteInt32:
      Comparison<int32_t, reference_ops::EqualFn<int32_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteInt64:
      Comparison<int64_t, reference_ops::EqualFn<int64_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteUInt8:
      ComparisonQuantized<uint8_t, reference_ops::EqualFn<int32_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteInt8:
      ComparisonQuantized<int8_t, reference_ops::EqualFn<int32_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteString:
      ComparisonString(reference_ops::StringRefEqualFn, input1, input2, output,
                       requires_broadcast);
      break;
    default:
      TF_LITE_KERNEL_LOG(context,
                         "Does not support type %d, requires "
                         "bool|float|int|uint8|int16|string",
                         input1->type);
      return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus NotEqualEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteTensor* input1;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kInputTensor1, &input1));
  const TfLiteTensor* input2;
  TF_LITE_ENSURE_OK(context,
                    GetInputSafe(context, node, kInputTensor2, &input2));
  TfLiteTensor* output;
  TF_LITE_ENSURE_OK(context,
                    GetOutputSafe(context, node, kOutputTensor, &output));
  bool requires_broadcast = !HaveSameShapes(input1, input2);
  switch (input1->type) {
    case kTfLiteBool:
      Comparison<bool, reference_ops::NotEqualFn<bool>>(input1, input2, output,
                                                        requires_broadcast);
      break;
    case kTfLiteFloat32:
      Comparison<float, reference_ops::NotEqualFn<float>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteFloat16:
      Comparison<Eigen::half, reference_ops::NotEqualFn<Eigen::half>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteInt32:
      Comparison<int32_t, reference_ops::NotEqualFn<int32_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteInt64:
      Comparison<int64_t, reference_ops::NotEqualFn<int64_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteUInt8:
      ComparisonQuantized<uint8_t, reference_ops::NotEqualFn<int32_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteInt8:
      ComparisonQuantized<int8_t, reference_ops::NotEqualFn<int32_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteInt16:
      if (input1->quantization.type == kTfLiteNoQuantization) {
        Comparison<int16_t, reference_ops::NotEqualFn<int16_t>>(
            input1, input2, output, requires_broadcast);
      } else {
        ComparisonQuantized<int16_t, reference_ops::NotEqualFn<int32_t>>(
            input1, input2, output, requires_broadcast);
      }
      break;
    case kTfLiteString:
      ComparisonString(reference_ops::StringRefNotEqualFn, input1, input2,
                       output, requires_broadcast);
      break;
    default:
      TF_LITE_KERNEL_LOG(context,
                         "Does not support type %d, requires "
                         "bool|float|int|uint8|qint16|string",
                         input1->type);
      return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus LessEval(TfLiteContext* context, TfLiteNode* node, int lhs,
                      int rhs) {
  const TfLiteTensor* input1;
  TF_LITE_ENSURE_OK(context, GetInputSafe(context, node, lhs, &input1));
  const TfLiteTensor* input2;
  TF_LITE_ENSURE_OK(context, GetInputSafe(context, node, rhs, &input2));
  TfLiteTensor* output;
  TF_LITE_ENSURE_OK(context,
                    GetOutputSafe(context, node, kOutputTensor, &output));
  bool requires_broadcast = !HaveSameShapes(input1, input2);
  switch (input1->type) {
    case kTfLiteFloat32:
      Comparison<float, reference_ops::LessFn<float>>(input1, input2, output,
                                                      requires_broadcast);
      break;
    case kTfLiteFloat16:
      Comparison<Eigen::half, reference_ops::LessFn<Eigen::half>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteBFloat16:
      Comparison<Eigen::bfloat16, reference_ops::LessFn<Eigen::bfloat16>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteInt16:
      if (input1->quantization.type == kTfLiteNoQuantization) {
        Comparison<int16_t, reference_ops::LessFn<int16_t>>(
            input1, input2, output, requires_broadcast);
      } else {
        ComparisonQuantized<int16_t, reference_ops::LessFn<int32_t>>(
            input1, input2, output, requires_broadcast);
      }
      break;
    case kTfLiteInt32:
      Comparison<int32_t, reference_ops::LessFn<int32_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteInt64:
      Comparison<int64_t, reference_ops::LessFn<int64_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteUInt8:
      ComparisonQuantized<uint8_t, reference_ops::LessFn<int32_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteInt8:
      ComparisonQuantized<int8_t, reference_ops::LessFn<int32_t>>(
          input1, input2, output, requires_broadcast);
      break;
    default:
      TF_LITE_KERNEL_LOG(context,
                         "Does not support type %d, requires float|int|uint8",
                         input1->type);
      return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus LessEqualEval(TfLiteContext* context, TfLiteNode* node, int lhs,
                           int rhs) {
  const TfLiteTensor* input1;
  TF_LITE_ENSURE_OK(context, GetInputSafe(context, node, lhs, &input1));
  const TfLiteTensor* input2;
  TF_LITE_ENSURE_OK(context, GetInputSafe(context, node, rhs, &input2));
  TfLiteTensor* output;
  TF_LITE_ENSURE_OK(context,
                    GetOutputSafe(context, node, kOutputTensor, &output));
  bool requires_broadcast = !HaveSameShapes(input1, input2);
  switch (input1->type) {
    case kTfLiteFloat32:
      Comparison<float, reference_ops::LessEqualFn<float>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteFloat16:
      Comparison<Eigen::half, reference_ops::LessEqualFn<Eigen::half>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteInt16:
      if (input1->quantization.type == kTfLiteNoQuantization) {
        Comparison<int16_t, reference_ops::LessEqualFn<int16_t>>(
            input1, input2, output, requires_broadcast);
      } else {
        ComparisonQuantized<int16_t, reference_ops::LessEqualFn<int32_t>>(
            input1, input2, output, requires_broadcast);
      }
      break;
    case kTfLiteInt32:
      Comparison<int32_t, reference_ops::LessEqualFn<int32_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteInt64:
      Comparison<int64_t, reference_ops::LessEqualFn<int64_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteUInt8:
      ComparisonQuantized<uint8_t, reference_ops::LessEqualFn<int32_t>>(
          input1, input2, output, requires_broadcast);
      break;
    case kTfLiteInt8:
      ComparisonQuantized<int8_t, reference_ops::LessEqualFn<int32_t>>(
          input1, input2, output, requires_broadcast);
      break;
    default:
      TF_LITE_KERNEL_LOG(context,
                         "Does not support type %d, requires float|int|uint8",
                         input1->type);
      return kTfLiteError;
  }
  return kTfLiteOk;
}

TfLiteStatus LessEval(TfLiteContext* context, TfLiteNode* node) {
  return LessEval(context, node, kInputTensor1, kInputTensor2);
}
TfLiteStatus LessEqualEval(TfLiteContext* context, TfLiteNode* node) {
  return LessEqualEval(context, node, kInputTensor1, kInputTensor2);
}

TfLiteStatus GreaterEval(TfLiteContext* context, TfLiteNode* node) {
  return LessEval(context, node, kInputTensor2, kInputTensor1);
}
TfLiteStatus GreaterEqualEval(TfLiteContext* context, TfLiteNode* node) {
  return LessEqualEval(context, node, kInputTensor2, kInputTensor1);
}

}  // namespace
}  // namespace comparisons

TfLiteRegistration* Register_EQUAL() {
  static TfLiteRegistration r = {nullptr, nullptr,
                                 comparisons::ComparisonPrepareStringAllowed,
                                 comparisons::EqualEval};
  return &r;
}

TfLiteRegistration* Register_NOT_EQUAL() {
  static TfLiteRegistration r = {nullptr, nullptr,
                                 comparisons::ComparisonPrepareStringAllowed,
                                 comparisons::NotEqualEval};
  return &r;
}

TfLiteRegistration* Register_GREATER() {
  static TfLiteRegistration r = {nullptr, nullptr,
                                 comparisons::ComparisonPrepare,
                                 comparisons::GreaterEval};
  return &r;
}

TfLiteRegistration* Register_GREATER_EQUAL() {
  static TfLiteRegistration r = {nullptr, nullptr,
                                 comparisons::ComparisonPrepare,
                                 comparisons::GreaterEqualEval};
  return &r;
}

TfLiteRegistration* Register_LESS() {
  static TfLiteRegistration r = {
      nullptr, nullptr, comparisons::ComparisonPrepare, comparisons::LessEval};
  return &r;
}

TfLiteRegistration* Register_LESS_EQUAL() {
  static TfLiteRegistration r = {nullptr, nullptr,
                                 comparisons::ComparisonPrepare,
                                 comparisons::LessEqualEval};
  return &r;
}

}  // namespace builtin
}  // namespace ops
}  // namespace tflite
