/* Copyright 2015 The TensorFlow Authors. All Rights Reserved.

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

// See docs in ../ops/image_ops.cc
#define EIGEN_USE_THREADS

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#include "Eigen/Core"  // from @eigen_archive
#include "unsupported/Eigen/CXX11/Tensor"  // from @eigen_archive
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_types.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/lib/core/status.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/util/image_resizer_state.h"

namespace tensorflow {

typedef Eigen::ThreadPoolDevice CPUDevice;

namespace {

static const int64_t kTableSize = (1 << 10);

const float* InitCoeffsTable(const double a) {
  // Allocate and initialize coefficients table using Bicubic
  // convolution algorithm.
  // https://en.wikipedia.org/wiki/Bicubic_interpolation
  float* coeffs_table = new float[(kTableSize + 1) * 2];
  for (int i = 0; i <= kTableSize; ++i) {
    float x = i * 1.0 / kTableSize;
    coeffs_table[i * 2] = ((a + 2) * x - (a + 3)) * x * x + 1;
    x += 1.0;
    coeffs_table[i * 2 + 1] = ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
  }

  return coeffs_table;
}

const float* GetCoeffsTable(const bool use_keys_cubic) {
  // Static so that we initialize it on first use
  if (use_keys_cubic) {
    // http://ieeexplore.ieee.org/document/1163711/
    // R. G. Keys. Cubic convolution interpolation for digital image
    // processing. IEEE Transactions on Acoustics, Speech, and Signal
    // Processing, 29(6):1153–1160, 1981.
    static const float* coeffs_table = InitCoeffsTable(-0.5f);
    return coeffs_table;
  } else {
    static const float* coeffs_table = InitCoeffsTable(-0.75f);
    return coeffs_table;
  }
}

inline int64_t Bound(int64_t val, int64_t limit) {
  return std::min(limit - 1, std::max(int64_t{0}, val));
}

struct WeightsAndIndices {
  float weight_0;
  float weight_1;
  float weight_2;
  float weight_3;
  int64_t index_0;
  int64_t index_1;
  int64_t index_2;
  int64_t index_3;
};

template <typename Scaler, bool use_keys_cubic>
inline void GetWeightsAndIndices(const float scale, const int64_t out_loc,
                                 const int64_t limit, WeightsAndIndices* out) {
  const Scaler scaler;
  const float in_loc_f = scaler(out_loc, scale);
  const int64_t in_loc = std::floor(in_loc_f);
  const float delta = in_loc_f - in_loc;
  const int64_t offset = lrintf(delta * kTableSize);
  const float* coeffs_table = GetCoeffsTable(use_keys_cubic);
  if (use_keys_cubic) {
    // The legacy code placed more weight on the edge pixels, since bounding
    // the set of inputs to sample could cause an edge pixel to be repeated.
    // Here we change the behavior at borders to match that used by the
    // scale_and_translate_op, where sampling locations outside the image have
    // their weight set to 0, and the weights are renormalized so that their sum
    // is 1.0.
    out->index_0 = Bound(in_loc - 1, limit);
    out->weight_0 =
        (out->index_0 == in_loc - 1 ? coeffs_table[offset * 2 + 1] : 0.0f);
    out->index_1 = Bound(in_loc, limit);
    out->weight_1 = (out->index_1 == in_loc ? coeffs_table[offset * 2] : 0.0f);
    out->index_2 = Bound(in_loc + 1, limit);
    out->weight_2 =
        (out->index_2 == in_loc + 1 ? coeffs_table[(kTableSize - offset) * 2]
                                    : 0.0f);
    out->index_3 = Bound(in_loc + 2, limit);
    out->weight_3 = (out->index_3 == in_loc + 2
                         ? coeffs_table[(kTableSize - offset) * 2 + 1]
                         : 0.0f);

    const float weight_sum =
        out->weight_0 + out->weight_1 + out->weight_2 + out->weight_3;
    if (std::abs(weight_sum) >= 1000.0f * std::numeric_limits<float>::min()) {
      const float one_over_weight_sum = 1.0f / weight_sum;
      out->weight_0 *= one_over_weight_sum;
      out->weight_1 *= one_over_weight_sum;
      out->weight_2 *= one_over_weight_sum;
      out->weight_3 *= one_over_weight_sum;
    }
  } else {
    out->weight_0 = coeffs_table[offset * 2 + 1];
    out->weight_1 = coeffs_table[offset * 2];
    out->weight_2 = coeffs_table[(kTableSize - offset) * 2];
    out->weight_3 = coeffs_table[(kTableSize - offset) * 2 + 1];
    out->index_0 = Bound(in_loc - 1, limit);
    out->index_1 = Bound(in_loc, limit);
    out->index_2 = Bound(in_loc + 1, limit);
    out->index_3 = Bound(in_loc + 2, limit);
  }
}

std::vector<WeightsAndIndices> ComputeWeightsAndIndices(
    float scale, int64_t out_size, int64_t in_size, bool half_pixel_centers) {
  std::vector<WeightsAndIndices> wais(out_size);
  if (half_pixel_centers) {
    for (int64_t i = 0; i < out_size; ++i) {
      GetWeightsAndIndices<HalfPixelScaler, true>(scale, i, in_size, &wais[i]);
    }
  } else {
    for (int64_t i = 0; i < out_size; ++i) {
      GetWeightsAndIndices<LegacyScaler, false>(scale, i, in_size, &wais[i]);
    }
  }
  return wais;
}

// 4x4 bicubic interpolation is separable: for each output row, blend its 4
// source rows vertically into one temporary row (v_buf), then combine 4
// horizontal samples from v_buf for each output pixel.
template <typename T>
inline void InterpolateRowVertical(const T* y_ptr_0, const T* y_ptr_1,
                                   const T* y_ptr_2, const T* y_ptr_3,
                                   const WeightsAndIndices& y_wai,
                                   int64_t in_row_width, float* v_buf) {
  using ConstArr = Eigen::Map<const Eigen::Array<T, Eigen::Dynamic, 1>>;
  Eigen::Map<Eigen::ArrayXf>(v_buf, in_row_width) =
      ConstArr(y_ptr_0, in_row_width).template cast<float>() * y_wai.weight_0 +
      ConstArr(y_ptr_1, in_row_width).template cast<float>() * y_wai.weight_1 +
      ConstArr(y_ptr_2, in_row_width).template cast<float>() * y_wai.weight_2 +
      ConstArr(y_ptr_3, in_row_width).template cast<float>() * y_wai.weight_3;
}

template <typename ArrayType>
inline void Blend4Pixels(const float* v_buf, const WeightsAndIndices& x_wai,
                         float* dst) {
  Eigen::Map<ArrayType> out(dst);
  out = Eigen::Map<const ArrayType>(v_buf + x_wai.index_0) * x_wai.weight_0 +
        Eigen::Map<const ArrayType>(v_buf + x_wai.index_1) * x_wai.weight_1 +
        Eigen::Map<const ArrayType>(v_buf + x_wai.index_2) * x_wai.weight_2 +
        Eigen::Map<const ArrayType>(v_buf + x_wai.index_3) * x_wai.weight_3;
}

inline void InterpolateRowHorizontal(const float* v_buf,
                                     const WeightsAndIndices* x_wais,
                                     int64_t out_width, int64_t num_channels,
                                     float* out_ptr) {
  if (num_channels == 3) {
    // Use 4-wide SIMD loads/stores for 3-channel pixels: v_buf has +1 trailing
    // float, and pixel x's 4th written float is overwritten by pixel x + 1
    // (the last pixel uses Array3f so it cannot write past out_ptr).
    for (int64_t x = 0; x < out_width - 1; ++x) {
      Blend4Pixels<Eigen::Array4f>(v_buf, x_wais[x], out_ptr + x * 3);
    }
    if (out_width > 0) {
      Blend4Pixels<Eigen::Array3f>(v_buf, x_wais[out_width - 1],
                                   out_ptr + (out_width - 1) * 3);
    }
  } else if (num_channels == 4) {
    for (int64_t x = 0; x < out_width; ++x) {
      Blend4Pixels<Eigen::Array4f>(v_buf, x_wais[x], out_ptr + x * 4);
    }
  } else if (num_channels == 1) {
    for (int64_t x = 0; x < out_width; ++x) {
      const WeightsAndIndices& x_wai = x_wais[x];
      out_ptr[x] = v_buf[x_wai.index_0] * x_wai.weight_0 +
                   v_buf[x_wai.index_1] * x_wai.weight_1 +
                   v_buf[x_wai.index_2] * x_wai.weight_2 +
                   v_buf[x_wai.index_3] * x_wai.weight_3;
    }
  } else {
    for (int64_t x = 0; x < out_width; ++x) {
      const WeightsAndIndices& x_wai = x_wais[x];
      Eigen::Map<Eigen::ArrayXf>(out_ptr + x * num_channels, num_channels) =
          Eigen::Map<const Eigen::ArrayXf>(v_buf + x_wai.index_0,
                                           num_channels) *
              x_wai.weight_0 +
          Eigen::Map<const Eigen::ArrayXf>(v_buf + x_wai.index_1,
                                           num_channels) *
              x_wai.weight_1 +
          Eigen::Map<const Eigen::ArrayXf>(v_buf + x_wai.index_2,
                                           num_channels) *
              x_wai.weight_2 +
          Eigen::Map<const Eigen::ArrayXf>(v_buf + x_wai.index_3,
                                           num_channels) *
              x_wai.weight_3;
    }
  }
}

// For >4x horizontal downsampling (in_width > 4 * out_width), most input
// columns are never sampled, so blending the entire row vertically wastes
// memory bandwidth and compute; evaluate only the 4 sampled columns per output
// pixel directly.
template <typename T>
inline void InterpolateRowDirect(const T* y_ptr_0, const T* y_ptr_1,
                                 const T* y_ptr_2, const T* y_ptr_3,
                                 const WeightsAndIndices& y_wai,
                                 const WeightsAndIndices* x_wais,
                                 int64_t out_width, int64_t num_channels,
                                 float* out_ptr) {
  auto eval_y = [&](int64_t offset) -> float {
    return static_cast<float>(y_ptr_0[offset]) * y_wai.weight_0 +
           static_cast<float>(y_ptr_1[offset]) * y_wai.weight_1 +
           static_cast<float>(y_ptr_2[offset]) * y_wai.weight_2 +
           static_cast<float>(y_ptr_3[offset]) * y_wai.weight_3;
  };
  for (int64_t x = 0; x < out_width; ++x) {
    const WeightsAndIndices& x_wai = x_wais[x];
    for (int64_t c = 0; c < num_channels; ++c) {
      out_ptr[x * num_channels + c] =
          eval_y(x_wai.index_0 + c) * x_wai.weight_0 +
          eval_y(x_wai.index_1 + c) * x_wai.weight_1 +
          eval_y(x_wai.index_2 + c) * x_wai.weight_2 +
          eval_y(x_wai.index_3 + c) * x_wai.weight_3;
    }
  }
}

template <typename T>
inline void ResizeBicubic(const CPUDevice& d,
                          const typename TTypes<T, 4>::ConstTensor& input_data,
                          const ImageResizerState& resizer_state,
                          const bool half_pixel_centers,
                          typename TTypes<float, 4>::Tensor output_data) {
  const int64_t num_channels = resizer_state.channels;
  const int64_t in_width = resizer_state.in_width;
  const int64_t in_height = resizer_state.in_height;
  const int64_t out_width = resizer_state.out_width;
  const int64_t out_height = resizer_state.out_height;
  const int64_t in_row_width = in_width * num_channels;
  const int64_t out_row_width = out_width * num_channels;
  const int64_t in_batch_width = in_height * in_row_width;
  const int64_t total_rows = resizer_state.batch_size * out_height;

  std::vector<WeightsAndIndices> x_wais = ComputeWeightsAndIndices(
      resizer_state.width_scale, out_width, in_width, half_pixel_centers);
  for (int64_t x = 0; x < out_width; ++x) {
    x_wais[x].index_0 *= num_channels;
    x_wais[x].index_1 *= num_channels;
    x_wais[x].index_2 *= num_channels;
    x_wais[x].index_3 *= num_channels;
  }
  const std::vector<WeightsAndIndices> y_wais = ComputeWeightsAndIndices(
      resizer_state.height_scale, out_height, in_height, half_pixel_centers);

  const T* const input_base = input_data.data();
  float* const output_base = output_data.data();
  // Blending full rows vertically touches in_width columns once, while direct
  // 4-column evaluation touches at most 4 * out_width columns. Use the
  // separable pass when it does less work; fall back to direct evaluation on
  // >4x shrink.
  const bool use_separable_row = (in_width <= 4 * out_width);

  // Estimate per-row memory and compute cost from the active input columns
  // (at most 4 * out_width on the direct fallback) so parallelFor chooses an
  // appropriate thread count.
  const double active_in_cols = std::min(in_width, 4 * out_width);
  const double bytes_read = 4.0 * active_in_cols * num_channels * sizeof(T);
  const double bytes_written = out_row_width * sizeof(float);
  const double compute_cycles =
      (active_in_cols + out_width) * num_channels * 8.0;
  const Eigen::TensorOpCost row_cost(bytes_read, bytes_written, compute_cycles);

  auto parallel_resize = [&](Eigen::Index start_row, Eigen::Index end_row) {
    // Allocate +1 trailing float so 3-channel pixels can safely use 4-wide
    // SIMD loads in InterpolateRowHorizontal without reading past the buffer.
    std::vector<float> v_buf(use_separable_row ? in_row_width + 1 : 0, 0.0f);
    for (int64_t row = start_row; row < end_row; ++row) {
      const int64_t b = row / out_height;
      const int64_t y = row % out_height;
      const WeightsAndIndices& y_wai = y_wais[y];
      const T* input_b_ptr = input_base + b * in_batch_width;
      const T* y_ptr_0 = input_b_ptr + y_wai.index_0 * in_row_width;
      const T* y_ptr_1 = input_b_ptr + y_wai.index_1 * in_row_width;
      const T* y_ptr_2 = input_b_ptr + y_wai.index_2 * in_row_width;
      const T* y_ptr_3 = input_b_ptr + y_wai.index_3 * in_row_width;
      float* output_y_ptr = output_base + row * out_row_width;

      if (use_separable_row) {
        InterpolateRowVertical<T>(y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, y_wai,
                                  in_row_width, v_buf.data());
        InterpolateRowHorizontal(v_buf.data(), x_wais.data(), out_width,
                                 num_channels, output_y_ptr);
      } else {
        InterpolateRowDirect<T>(y_ptr_0, y_ptr_1, y_ptr_2, y_ptr_3, y_wai,
                                x_wais.data(), out_width, num_channels,
                                output_y_ptr);
      }
    }
  };
  d.parallelFor(total_rows, row_cost, parallel_resize);
}

template <typename T>
inline void ResizeBicubicGrad(typename TTypes<float, 4>::ConstTensor input_grad,
                              const ImageResizerGradientState& resizer_state,
                              const bool half_pixel_centers,
                              typename TTypes<T, 4>::Tensor output_grad) {
  // This function computes gradients for the ResizeBicubic op by iterating over
  // the input_grad Tensor and using WeightsAndIndices to appropriately update
  // the output gradient.
  const float height_scale = resizer_state.height_scale;
  const int64_t original_height = resizer_state.original_height;
  const int channels = resizer_state.channels;
  const int64_t resized_width = resizer_state.resized_width;
  const int64_t resized_height = resizer_state.resized_height;

  output_grad.setZero();

  const std::vector<WeightsAndIndices> x_wais = ComputeWeightsAndIndices(
      resizer_state.width_scale, resizer_state.resized_width,
      resizer_state.original_width, half_pixel_centers);
  for (int64_t b = 0; b < resizer_state.batch_size; ++b) {
    for (int64_t y = 0; y < resized_height; ++y) {
      WeightsAndIndices y_wai;
      if (half_pixel_centers) {
        GetWeightsAndIndices<HalfPixelScaler, true>(height_scale, y,
                                                    original_height, &y_wai);
      } else {
        GetWeightsAndIndices<LegacyScaler, false>(height_scale, y,
                                                  original_height, &y_wai);
      }
      for (int64_t x = 0; x < resized_width; ++x) {
        const WeightsAndIndices& x_wai = x_wais[x];
        for (int64_t c = 0; c < channels; ++c) {
          T curr_input_grad = input_grad(b, y, x, c);
          // row 0 of 0, 1, 2, 3
          output_grad(b, y_wai.index_0, x_wai.index_0, c) +=
              T(curr_input_grad * y_wai.weight_0 * x_wai.weight_0);
          output_grad(b, y_wai.index_0, x_wai.index_1, c) +=
              T(curr_input_grad * y_wai.weight_0 * x_wai.weight_1);
          output_grad(b, y_wai.index_0, x_wai.index_2, c) +=
              T(curr_input_grad * y_wai.weight_0 * x_wai.weight_2);
          output_grad(b, y_wai.index_0, x_wai.index_3, c) +=
              T(curr_input_grad * y_wai.weight_0 * x_wai.weight_3);
          // row 1 of 0, 1, 2, 3
          output_grad(b, y_wai.index_1, x_wai.index_0, c) +=
              T(curr_input_grad * y_wai.weight_1 * x_wai.weight_0);
          output_grad(b, y_wai.index_1, x_wai.index_1, c) +=
              T(curr_input_grad * y_wai.weight_1 * x_wai.weight_1);
          output_grad(b, y_wai.index_1, x_wai.index_2, c) +=
              T(curr_input_grad * y_wai.weight_1 * x_wai.weight_2);
          output_grad(b, y_wai.index_1, x_wai.index_3, c) +=
              T(curr_input_grad * y_wai.weight_1 * x_wai.weight_3);
          // row 2 of 0, 1, 2, 3
          output_grad(b, y_wai.index_2, x_wai.index_0, c) +=
              T(curr_input_grad * y_wai.weight_2 * x_wai.weight_0);
          output_grad(b, y_wai.index_2, x_wai.index_1, c) +=
              T(curr_input_grad * y_wai.weight_2 * x_wai.weight_1);
          output_grad(b, y_wai.index_2, x_wai.index_2, c) +=
              T(curr_input_grad * y_wai.weight_2 * x_wai.weight_2);
          output_grad(b, y_wai.index_2, x_wai.index_3, c) +=
              T(curr_input_grad * y_wai.weight_2 * x_wai.weight_3);
          // row 3 of 0, 1, 2, 3
          output_grad(b, y_wai.index_3, x_wai.index_0, c) +=
              T(curr_input_grad * y_wai.weight_3 * x_wai.weight_0);
          output_grad(b, y_wai.index_3, x_wai.index_1, c) +=
              T(curr_input_grad * y_wai.weight_3 * x_wai.weight_1);
          output_grad(b, y_wai.index_3, x_wai.index_2, c) +=
              T(curr_input_grad * y_wai.weight_3 * x_wai.weight_2);
          output_grad(b, y_wai.index_3, x_wai.index_3, c) +=
              T(curr_input_grad * y_wai.weight_3 * x_wai.weight_3);
        }
      }
    }
  }
}

}  // namespace

template <typename Device, typename T>
class ResizeBicubicOp : public OpKernel {
 public:
  explicit ResizeBicubicOp(OpKernelConstruction* context) : OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("align_corners", &align_corners_));
    OP_REQUIRES_OK(
        context, context->GetAttr("half_pixel_centers", &half_pixel_centers_));
  }

  void Compute(OpKernelContext* context) override {
    ImageResizerState st(align_corners_, half_pixel_centers_);
    st.ValidateAndCreateOutput(context);

    if (!context->status().ok()) return;
    if (st.output->NumElements() == 0) return;

    typename TTypes<T, 4>::ConstTensor input_data(
        context->input(0).tensor<T, 4>());
    TTypes<float, 4>::Tensor output_data = st.output->tensor<float, 4>();

    ResizeBicubic<T>(context->eigen_device<Device>(), input_data, st,
                     half_pixel_centers_, output_data);
  }

 private:
  bool align_corners_;
  bool half_pixel_centers_;
};

template <typename Device, typename T>
class ResizeBicubicOpGrad : public OpKernel {
 public:
  explicit ResizeBicubicOpGrad(OpKernelConstruction* context)
      : OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("align_corners", &align_corners_));
    OP_REQUIRES_OK(
        context, context->GetAttr("half_pixel_centers", &half_pixel_centers_));
  }

  void Compute(OpKernelContext* context) override {
    // Validate input.
    ImageResizerGradientState st(align_corners_, half_pixel_centers_);
    st.ValidateAndCreateOutput(context);

    if (!context->status().ok()) return;

    // First argument is gradient with respect to resized image.
    TTypes<float, 4>::ConstTensor input_grad =
        context->input(0).tensor<float, 4>();

    typename TTypes<T, 4>::Tensor output_grad(st.output->tensor<T, 4>());

    ResizeBicubicGrad<T>(input_grad, st, half_pixel_centers_, output_grad);
  }

 private:
  bool align_corners_;
  bool half_pixel_centers_;
};

#define REGISTER_KERNEL(T)                            \
  REGISTER_KERNEL_BUILDER(Name("ResizeBicubic")       \
                              .Device(DEVICE_CPU)     \
                              .TypeConstraint<T>("T") \
                              .HostMemory("size"),    \
                          ResizeBicubicOp<CPUDevice, T>);

TF_CALL_REAL_NUMBER_TYPES(REGISTER_KERNEL);

#undef REGISTER_KERNEL

#define REGISTER_GRAD_KERNEL(T)                                            \
  REGISTER_KERNEL_BUILDER(                                                 \
      Name("ResizeBicubicGrad").Device(DEVICE_CPU).TypeConstraint<T>("T"), \
      ResizeBicubicOpGrad<CPUDevice, T>);

TF_CALL_float(REGISTER_GRAD_KERNEL);
TF_CALL_double(REGISTER_GRAD_KERNEL);

#undef REGISTER_GRAD_KERNEL

}  // namespace tensorflow
