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
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_DIV_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_DIV_H_

#include <algorithm>
#include <limits>
#include <type_traits>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/reference/broadcast_loop.h"

namespace tflite {

namespace reference_ops {

template <typename T>
inline void DivCheckArithmeticParams(const ArithmeticParams& params) {
  TFLITE_DCHECK_LE(params.quantized_activation_min,
                   params.quantized_activation_max);
  // Input offset is negative input zero point. Activation tensors are
  // asymmetric quantized so they span the full int8 range.
  constexpr int32_t max_value =
      (static_cast<int32_t>(std::numeric_limits<T>::max()) + 1);
  TFLITE_DCHECK_GE(params.input1_offset, -max_value);
  TFLITE_DCHECK_LE(params.input1_offset, max_value);
  TFLITE_DCHECK_GE(params.input2_offset, -max_value);
  TFLITE_DCHECK_LE(params.input2_offset, max_value);
  TFLITE_DCHECK_GE(params.output_offset, -max_value);
  TFLITE_DCHECK_LE(params.output_offset, max_value);
}

// Computes one element of quantized division
// `(a + input1_offset) / (b + input2_offset)`, rescaled by
// `params.output_multiplier` and `params.output_shift`, then offset and clamped
// to the activation range. Precondition: `params.input2_offset + b != 0`.
// Negative divisors invert the signs of both operands so `GetReciprocal`
// receives a positive value. `headroom` is capped at 30 to stay within
// `MultiplyByQuantizedMultiplierGreaterThanOne`'s shift bounds;
// `total_shift >= 0` saturates to the activation bounds, and
// `total_shift < -31` rounds to zero.
template <typename T>
inline T QuantizedDivElement(const ArithmeticParams& params, T a, T b) {
  int32_t input1_val = params.input1_offset + a;
  int32_t input2_val = params.input2_offset + b;
  TFLITE_DCHECK_NE(input2_val, 0);
  int32_t unclamped_result = params.output_offset;
  if (input1_val != 0 && params.output_multiplier != 0) {
    if (input2_val < 0) {
      input1_val = -input1_val;
      input2_val = -input2_val;
    }
    int recip_shift;
    const int32_t input2_inv = GetReciprocal(input2_val, 31, &recip_shift);
    const int headroom = std::min(CountLeadingSignBits(input1_val), 30);
    const int total_shift = params.output_shift - recip_shift - headroom;
    if (total_shift >= 0) {
      return static_cast<T>(input1_val > 0 ? params.quantized_activation_max
                                           : params.quantized_activation_min);
    }
    if (total_shift >= -31) {
      const int32_t unscaled_quotient =
          MultiplyByQuantizedMultiplierGreaterThanOne(input1_val, input2_inv,
                                                      headroom);
      unclamped_result += MultiplyByQuantizedMultiplierSmallerThanOneExp(
          unscaled_quotient, params.output_multiplier, total_shift);
    }
  }
  return static_cast<T>(
      std::min(params.quantized_activation_max,
               std::max(params.quantized_activation_min, unclamped_result)));
}

// Element-wise div that can often be used for inner loop of broadcast Div as
// well as the non-broadcast Div.
template <typename T>
inline void DivElementwise(int size, const ArithmeticParams& params,
                           const T* input1_data, const T* input2_data,
                           T* output_data) {
  DivCheckArithmeticParams<T>(params);

  for (int i = 0; i < size; ++i) {
    output_data[i] =
        QuantizedDivElement<T>(params, input1_data[i], input2_data[i]);
  }
}

inline void Div(const ArithmeticParams& params,
                const RuntimeShape& input1_shape, const uint8_t* input1_data,
                const RuntimeShape& input2_shape, const uint8_t* input2_data,
                const RuntimeShape& output_shape, uint8_t* output_data) {
  TFLITE_DCHECK_LE(params.quantized_activation_min,
                   params.quantized_activation_max);
  const int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);

  DivElementwise(flat_size, params, input1_data, input2_data, output_data);
}

inline void Div(const ArithmeticParams& params,
                const RuntimeShape& input1_shape, const int8_t* input1_data,
                const RuntimeShape& input2_shape, const int8_t* input2_data,
                const RuntimeShape& output_shape, int8_t* output_data) {
  TFLITE_DCHECK_LE(params.quantized_activation_min,
                   params.quantized_activation_max);
  const int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);

  DivElementwise(flat_size, params, input1_data, input2_data, output_data);
}

inline void Div(const ArithmeticParams& params,
                const RuntimeShape& input1_shape, const int16_t* input1_data,
                const RuntimeShape& input2_shape, const int16_t* input2_data,
                const RuntimeShape& output_shape, int16_t* output_data) {
  TFLITE_DCHECK_LE(params.quantized_activation_min,
                   params.quantized_activation_max);
  const int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);

  DivElementwise(flat_size, params, input1_data, input2_data, output_data);
}

template <typename T, int N = 5>
inline void BroadcastDivSlowQuantized(
    const ArithmeticParams& params, const RuntimeShape& unextended_input1_shape,
    const T* input1_data, const RuntimeShape& unextended_input2_shape,
    const T* input2_data, const RuntimeShape& unextended_output_shape,
    T* output_data) {
  DivCheckArithmeticParams<T>(params);

  auto op = [&params](T a, T b) {
    return QuantizedDivElement<T>(params, a, b);
  };

  BroadcastBinaryOpSimple(unextended_input1_shape, input1_data,
                          unextended_input2_shape, input2_data,
                          unextended_output_shape, output_data, op);
}

template <int N = 5>
inline void BroadcastDivSlow(const ArithmeticParams& params,
                             const RuntimeShape& unextended_input1_shape,
                             const uint8_t* input1_data,
                             const RuntimeShape& unextended_input2_shape,
                             const uint8_t* input2_data,
                             const RuntimeShape& unextended_output_shape,
                             uint8_t* output_data) {
  BroadcastDivSlowQuantized<uint8_t, N>(
      params, unextended_input1_shape, input1_data, unextended_input2_shape,
      input2_data, unextended_output_shape, output_data);
}

template <int N = 5>
inline void BroadcastDivSlow(const ArithmeticParams& params,
                             const RuntimeShape& unextended_input1_shape,
                             const int8_t* input1_data,
                             const RuntimeShape& unextended_input2_shape,
                             const int8_t* input2_data,
                             const RuntimeShape& unextended_output_shape,
                             int8_t* output_data) {
  BroadcastDivSlowQuantized<int8_t, N>(
      params, unextended_input1_shape, input1_data, unextended_input2_shape,
      input2_data, unextended_output_shape, output_data);
}

template <int N = 5>
inline void BroadcastDivSlow(const ArithmeticParams& params,
                             const RuntimeShape& unextended_input1_shape,
                             const int16_t* input1_data,
                             const RuntimeShape& unextended_input2_shape,
                             const int16_t* input2_data,
                             const RuntimeShape& unextended_output_shape,
                             int16_t* output_data) {
  BroadcastDivSlowQuantized<int16_t, N>(
      params, unextended_input1_shape, input1_data, unextended_input2_shape,
      input2_data, unextended_output_shape, output_data);
}

template <typename T, int N = 5>
void BroadcastDivSlow(const ArithmeticParams& params,
                      const RuntimeShape& unextended_input1_shape,
                      const T* input1_data,
                      const RuntimeShape& unextended_input2_shape,
                      const T* input2_data,
                      const RuntimeShape& unextended_output_shape,
                      T* output_data) {
  T output_activation_min;
  T output_activation_max;
  GetActivationParams(params, &output_activation_min, &output_activation_max);

  auto op = [output_activation_min, output_activation_max](T a, T b) {
    T div_result;
    // Guard against signed integer overflow: INT_MIN / -1 is undefined
    // behavior in C++. Saturate to T::max() instead.
    if (std::is_integral<T>::value && std::is_signed<T>::value &&
        b == static_cast<T>(-1) && a == std::numeric_limits<T>::min()) {
      div_result = std::numeric_limits<T>::max();
    } else {
      div_result = a / b;
    }
    return ActivationFunctionWithMinMax(div_result, output_activation_min,
                                        output_activation_max);
  };
  BroadcastBinaryOpSimple(unextended_input1_shape, input1_data,
                          unextended_input2_shape, input2_data,
                          unextended_output_shape, output_data, op);
}

template <typename T>
inline void Div(const ArithmeticParams& params,
                const RuntimeShape& input1_shape, const T* input1_data,
                const RuntimeShape& input2_shape, const T* input2_data,
                const RuntimeShape& output_shape, T* output_data) {
  T output_activation_min;
  T output_activation_max;
  GetActivationParams(params, &output_activation_min, &output_activation_max);

  const int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);
  for (int i = 0; i < flat_size; ++i) {
    T div_result;
    // Guard against signed integer overflow: INT_MIN / -1 is undefined
    // behavior in C++. Saturate to T::max() instead.
    if (std::is_integral<T>::value && std::is_signed<T>::value &&
        input2_data[i] == static_cast<T>(-1) &&
        input1_data[i] == std::numeric_limits<T>::min()) {
      div_result = std::numeric_limits<T>::max();
    } else {
      div_result = input1_data[i] / input2_data[i];
    }
    output_data[i] = ActivationFunctionWithMinMax(
        div_result, output_activation_min, output_activation_max);
  }
}

}  // namespace reference_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_DIV_H_
