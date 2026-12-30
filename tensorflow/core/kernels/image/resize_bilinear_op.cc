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

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM
#define EIGEN_USE_GPU
#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

#include "tensorflow/core/kernels/image/resize_bilinear_op.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include "unsupported/Eigen/CXX11/Tensor"  // from @eigen_archive
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/kernels/cast_op.h"
#include "tensorflow/core/lib/core/status.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/util/image_resizer_state.h"

namespace tensorflow {

typedef Eigen::ThreadPoolDevice CPUDevice;
typedef Eigen::GpuDevice GPUDevice;

template <typename Device, typename T>
class ResizeBilinearOp : public OpKernel {
 public:
  explicit ResizeBilinearOp(OpKernelConstruction* context) : OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("align_corners", &align_corners_));
    OP_REQUIRES_OK(
        context, context->GetAttr("half_pixel_centers", &half_pixel_centers_));
  }

  void Compute(OpKernelContext* context) override {
    ImageResizerState st(align_corners_, half_pixel_centers_);
    st.ValidateAndCreateOutput(context);

    if (!context->status().ok()) return;

    // Return if the output is empty.
    if (st.output->NumElements() == 0) return;

    typename TTypes<T, 4>::ConstTensor image_data(
        context->input(0).tensor<T, 4>());
    TTypes<float, 4>::Tensor output_data = st.output->tensor<float, 4>();

    functor::ResizeBilinear<Device, T>()(
        context->eigen_device<Device>(), image_data, st.height_scale,
        st.width_scale, half_pixel_centers_, output_data);
  }

 private:
  bool align_corners_;
  bool half_pixel_centers_;
};

namespace {
// Compute the interpolation indices only once.
struct CachedInterpolation {
  int64_t lower;  // Lower source index used in the interpolation
  int64_t upper;  // Upper source index used in the interpolation
  // 1-D linear interpolation scale (see:
  // https://en.wikipedia.org/wiki/Bilinear_interpolation)
  float lerp;
};

template <typename Scaler>
inline void compute_interpolation_weights(const Scaler scaler,
                                          const int64_t out_size,
                                          const int64_t in_size,
                                          const float scale,
                                          CachedInterpolation* interpolation) {
  interpolation[out_size].lower = 0;
  interpolation[out_size].upper = 0;
  for (int64_t i = out_size - 1; i >= 0; --i) {
    const float in = scaler(i, scale);
    const float in_f = std::floor(in);
    interpolation[i].lower =
        std::max(static_cast<int64_t>(in_f), static_cast<int64_t>(0));
    interpolation[i].upper =
        std::min(static_cast<int64_t>(std::ceil(in)), in_size - 1);
    interpolation[i].lerp = in - in_f;
  }
}

template <typename V, typename S>
inline V Lerp(const V a, const V b, const S t) {
  return a + (b - a) * t;
}

template <typename T>
inline void ResizeLineScalar(const T* const lower_row, const T* const upper_row,
                             const CachedInterpolation* const xs,
                             const float y_lerp, const int64_t out_width,
                             const int channels,
                             float* const __restrict out_y) {
  for (int64_t x = 0; x < out_width; ++x) {
    const int64_t xs_lower = xs[x].lower;
    const int64_t xs_upper = xs[x].upper;
    const float xs_lerp = xs[x].lerp;
    for (int c = 0; c < channels; ++c) {
      const float top =
          Lerp(static_cast<float>(lower_row[xs_lower + c]),
               static_cast<float>(lower_row[xs_upper + c]), xs_lerp);
      const float bot =
          Lerp(static_cast<float>(upper_row[xs_lower + c]),
               static_cast<float>(upper_row[xs_upper + c]), xs_lerp);
      out_y[x * channels + c] = Lerp(top, bot, y_lerp);
    }
  }
}

#if defined(__has_builtin)
#if __has_builtin(__builtin_convertvector)
#define TF_RESIZE_BILINEAR_HAS_VEC4 1
#endif
#endif

#ifdef TF_RESIZE_BILINEAR_HAS_VEC4
using Float4 = float __attribute__((vector_size(16)));
using Int32x4 = int32_t __attribute__((vector_size(16)));
using Uint8x4 = uint8_t __attribute__((vector_size(4)));

// Returns the largest prefix [0, safe_out_width) where 4-element loads from
// `row + xs[x].upper` and 4-float stores to `out_y + x * 3` stay in bounds.
// Relies on `xs[].upper` being monotonic non-decreasing.
inline int64_t ComputeSafeOutWidth(const CachedInterpolation* xs,
                                   const int64_t in_row_size,
                                   const int64_t out_width) {
  int64_t safe_out_width = std::max<int64_t>(out_width - 1, 0);
  while (safe_out_width > 0 && xs[safe_out_width - 1].upper > in_row_size - 4) {
    --safe_out_width;
  }
  return safe_out_width;
}

template <typename T>
inline Float4 HorizLerp4(const T* const row, const CachedInterpolation& xi) {
  if constexpr (std::is_same_v<T, uint8_t>) {
    Uint8x4 v_lo, v_hi;
    std::memcpy(&v_lo, row + xi.lower, sizeof(v_lo));
    std::memcpy(&v_hi, row + xi.upper, sizeof(v_hi));
    const Int32x4 lo = __builtin_convertvector(v_lo, Int32x4);
    const Int32x4 hi = __builtin_convertvector(v_hi, Int32x4);
    return __builtin_convertvector(lo, Float4) +
           __builtin_convertvector(hi - lo, Float4) * xi.lerp;
  } else {
    Float4 lo, hi;
    std::memcpy(&lo, row + xi.lower, sizeof(lo));
    std::memcpy(&hi, row + xi.upper, sizeof(hi));
    return Lerp(lo, hi, xi.lerp);
  }
}

template <typename T>
inline Float4 HorizLerp4x1(const T* const row,
                           const CachedInterpolation* const xs) {
  const Float4 xl = {xs[0].lerp, xs[1].lerp, xs[2].lerp, xs[3].lerp};
  if constexpr (std::is_same_v<T, uint8_t>) {
    const Int32x4 lo = {row[xs[0].lower], row[xs[1].lower], row[xs[2].lower],
                        row[xs[3].lower]};
    const Int32x4 hi = {row[xs[0].upper], row[xs[1].upper], row[xs[2].upper],
                        row[xs[3].upper]};
    return __builtin_convertvector(lo, Float4) +
           __builtin_convertvector(hi - lo, Float4) * xl;
  } else {
    const Float4 lo = {row[xs[0].lower], row[xs[1].lower], row[xs[2].lower],
                       row[xs[3].lower]};
    const Float4 hi = {row[xs[0].upper], row[xs[1].upper], row[xs[2].upper],
                       row[xs[3].upper]};
    return Lerp(lo, hi, xl);
  }
}

template <typename T, int kChannels>
void ResizeLineVec(const T* const lower_row, const T* const upper_row,
                   const CachedInterpolation* const xs, const float y_lerp,
                   const int64_t vec_end, const int64_t out_width,
                   float* const __restrict out_y) {
  static_assert(kChannels == 1 || kChannels == 3 || kChannels == 4);
  int64_t x = 0;
  if constexpr (kChannels == 3 || kChannels == 4) {
    auto eval_pixel = [&](int64_t px) {
      return Lerp(HorizLerp4(lower_row, xs[px]), HorizLerp4(upper_row, xs[px]),
                  y_lerp);
    };
    // Process 2 pixels per iteration as independent Float4 lanes for ILP.
    for (; x + 1 < vec_end; x += 2) {
      const Float4 r0 = eval_pixel(x);
      const Float4 r1 = eval_pixel(x + 1);
      std::memcpy(out_y + x * kChannels, &r0, sizeof(r0));
      std::memcpy(out_y + (x + 1) * kChannels, &r1, sizeof(r1));
    }
    if (x < vec_end) {
      const Float4 r = eval_pixel(x);
      std::memcpy(out_y + x * kChannels, &r, sizeof(r));
      ++x;
    }
  } else {
    for (; x + 3 < vec_end; x += 4) {
      const Float4 r = Lerp(HorizLerp4x1(lower_row, xs + x),
                            HorizLerp4x1(upper_row, xs + x), y_lerp);
      std::memcpy(out_y + x, &r, sizeof(r));
    }
  }
  ResizeLineScalar(lower_row, upper_row, xs + x, y_lerp, out_width - x,
                   kChannels, out_y + x * kChannels);
}

template <typename T, int kChannels>
void ResizeImageVec(const T* input_b_ptr, const int batch_size,
                    const int64_t in_row_size,
                    const int64_t in_batch_num_values, const int64_t out_height,
                    const int64_t out_width, const int64_t out_row_size,
                    const CachedInterpolation* xs,
                    const CachedInterpolation* ys, float* output_y_ptr) {
  const int64_t vec_end = (kChannels == 3)
                              ? ComputeSafeOutWidth(xs, in_row_size, out_width)
                              : out_width;
  for (int b = 0; b < batch_size; ++b) {
    for (int64_t y = 0; y < out_height; ++y) {
      ResizeLineVec<T, kChannels>(input_b_ptr + ys[y].lower * in_row_size,
                                  input_b_ptr + ys[y].upper * in_row_size, xs,
                                  ys[y].lerp, vec_end, out_width, output_y_ptr);
      output_y_ptr += out_row_size;
    }
    input_b_ptr += in_batch_num_values;
  }
}
#endif  // TF_RESIZE_BILINEAR_HAS_VEC4

template <typename T>
void resize_image(typename TTypes<T, 4>::ConstTensor images,
                  const int batch_size, const int64_t in_height,
                  const int64_t in_width, const int64_t out_height,
                  const int64_t out_width, const int channels,
                  const std::vector<CachedInterpolation>& xs_vec,
                  const std::vector<CachedInterpolation>& ys_vec,
                  typename TTypes<float, 4>::Tensor output) {
  const int64_t in_row_size = in_width * channels;
  const int64_t in_batch_num_values = in_height * in_row_size;
  const int64_t out_row_size = out_width * channels;
  const T* input_b_ptr = images.data();
  const CachedInterpolation* xs = xs_vec.data();
  const CachedInterpolation* ys = ys_vec.data();
  float* output_y_ptr = output.data();

#ifdef TF_RESIZE_BILINEAR_HAS_VEC4
  if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, float>) {
    switch (channels) {
      case 1:
        ResizeImageVec<T, 1>(input_b_ptr, batch_size, in_row_size,
                             in_batch_num_values, out_height, out_width,
                             out_row_size, xs, ys, output_y_ptr);
        return;
      case 3:
        ResizeImageVec<T, 3>(input_b_ptr, batch_size, in_row_size,
                             in_batch_num_values, out_height, out_width,
                             out_row_size, xs, ys, output_y_ptr);
        return;
      case 4:
        ResizeImageVec<T, 4>(input_b_ptr, batch_size, in_row_size,
                             in_batch_num_values, out_height, out_width,
                             out_row_size, xs, ys, output_y_ptr);
        return;
      default:
        break;
    }
  }
#endif

  for (int b = 0; b < batch_size; ++b) {
    for (int64_t y = 0; y < out_height; ++y) {
      ResizeLineScalar(input_b_ptr + ys[y].lower * in_row_size,
                       input_b_ptr + ys[y].upper * in_row_size, xs, ys[y].lerp,
                       out_width, channels, output_y_ptr);
      output_y_ptr += out_row_size;
    }
    input_b_ptr += in_batch_num_values;
  }
}

#undef TF_RESIZE_BILINEAR_HAS_VEC4

// Casts from float16 to T.
template <typename Device, typename T>
struct CastFloatTo {
  void operator()(const Device& d, typename TTypes<float>::ConstFlat input,
                  typename TTypes<T>::Flat output) {
    output.device(d) = input.template cast<T>();
  }
};

template <typename T>
struct CastFloatTo<GPUDevice, T> {
  void operator()(const GPUDevice& d, typename TTypes<float>::ConstFlat input,
                  typename TTypes<T>::Flat output) {
    // Use existing cast functor instead of directly casting Eigen tensor, as
    // otherwise we need to instantiate the cast function in a .cu.cc file
    functor::CastFunctor<GPUDevice, T, float> cast;
    cast(d, output, input);
  }
};

}  // namespace

// Partial specialization of ResizeBilinear functor for a CPUDevice.
namespace functor {
template <typename T>
struct ResizeBilinear<CPUDevice, T> {
  void operator()(const CPUDevice& d, typename TTypes<T, 4>::ConstTensor images,
                  const float height_scale, const float width_scale,
                  bool half_pixel_centers,
                  typename TTypes<float, 4>::Tensor output) {
    const int batch_size = images.dimension(0);
    const int64_t in_height = images.dimension(1);
    const int64_t in_width = images.dimension(2);
    const int channels = images.dimension(3);

    const int64_t out_height = output.dimension(1);
    const int64_t out_width = output.dimension(2);

    // Handle no-op resizes efficiently.
    if (out_height == in_height && out_width == in_width) {
      output = images.template cast<float>();
      return;
    }

    std::vector<CachedInterpolation> ys(out_height + 1);
    std::vector<CachedInterpolation> xs(out_width + 1);

    // Compute the cached interpolation weights on the x and y dimensions.
    if (half_pixel_centers) {
      compute_interpolation_weights(HalfPixelScaler(), out_height, in_height,
                                    height_scale, ys.data());
      compute_interpolation_weights(HalfPixelScaler(), out_width, in_width,
                                    width_scale, xs.data());

    } else {
      compute_interpolation_weights(LegacyScaler(), out_height, in_height,
                                    height_scale, ys.data());
      compute_interpolation_weights(LegacyScaler(), out_width, in_width,
                                    width_scale, xs.data());
    }
    // Scale x interpolation weights to avoid a multiplication during iteration.
    for (int i = 0; i < xs.size(); ++i) {
      xs[i].lower *= channels;
      xs[i].upper *= channels;
    }

    resize_image<T>(images, batch_size, in_height, in_width, out_height,
                    out_width, channels, xs, ys, output);
  }
};
}  // namespace functor

template <typename Device, typename T>
class ResizeBilinearOpGrad : public OpKernel {
 public:
  explicit ResizeBilinearOpGrad(OpKernelConstruction* context)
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

    if (!std::is_same_v<T, Eigen::half> &&
        !std::is_same_v<T, Eigen::bfloat16>) {
      typename TTypes<T, 4>::Tensor output_grad(st.output->tensor<T, 4>());
      functor::ResizeBilinearGrad<Device, T>()(
          context->eigen_device<Device>(), input_grad, st.height_scale,
          st.width_scale, half_pixel_centers_, output_grad);
    } else {
      // Accumulate output to float instead of half/bfloat16 tensor, since float
      // accumulation is more numerically stable and GPU half implementation is
      // slow.
      // TODO(b/165759037): Create optimized and numerically stable half and
      // bfloat16 implementation
      Tensor output_grad;
      OP_REQUIRES_OK(context, context->allocate_temp(
                                  DT_FLOAT, st.output->shape(), &output_grad));
      functor::ResizeBilinearGrad<Device, float>()(
          context->eigen_device<Device>(), input_grad, st.height_scale,
          st.width_scale, half_pixel_centers_, output_grad.tensor<float, 4>());
      const Tensor& output_grad_const = output_grad;
      CastFloatTo<Device, T>{}(context->template eigen_device<Device>(),
                               output_grad_const.template flat<float>(),
                               st.output->template flat<T>());
    }
  }

 private:
  bool align_corners_;
  bool half_pixel_centers_;
};

// Partial specialization of ResizeBilinearGrad functor for a CPUDevice.
namespace functor {

template <typename T>
struct ResizeBilinearGrad<CPUDevice, T> {
  template <typename Scaler>
  void ResizeGradCore(const Scaler& scaler,
                      typename TTypes<float, 4>::ConstTensor input_grad,
                      const float height_scale, const float width_scale,
                      typename TTypes<T, 4>::Tensor output_grad) {
    const Eigen::Index batch = output_grad.dimension(0);
    const Eigen::Index original_height = output_grad.dimension(1);
    const Eigen::Index original_width = output_grad.dimension(2);
    const Eigen::Index channels = output_grad.dimension(3);

    const Eigen::Index resized_height = input_grad.dimension(1);
    const Eigen::Index resized_width = input_grad.dimension(2);

    output_grad.setZero();

    // Each resized output pixel was computed as a weighted average of four
    // input pixels. Here we find the four input pixel locations that
    // contributed to each output pixel and propagate the gradient at the output
    // pixel location to each of those four input pixel locations in the same
    // proportions that they originally contributed to the output pixel.
    // Here is the forward-propagation pseudo-code, for reference:
    // resized(b, y, x, c) = top_left     * (1 - y) * (1 - x)
    //                     + top_right    * (1 - y) *      x
    //                     + bottom_left  *      y  * (1 - x)
    //                     + bottom_right *      y  *      x
    for (Eigen::Index b = 0; b < batch; ++b) {
      for (Eigen::Index y = 0; y < resized_height; ++y) {
        const float in_y = scaler(y, height_scale);
        const Eigen::Index top_y_index =
            std::max(static_cast<Eigen::Index>(floorf(in_y)),
                     static_cast<Eigen::Index>(0));
        const Eigen::Index bottom_y_index = std::min(
            static_cast<Eigen::Index>(ceilf(in_y)), original_height - 1);
        const float y_lerp = in_y - floorf(in_y);
        const float inverse_y_lerp = (1.0f - y_lerp);
        for (Eigen::Index x = 0; x < resized_width; ++x) {
          const float in_x = scaler(x, width_scale);
          const Eigen::Index left_x_index =
              std::max(static_cast<Eigen::Index>(floorf(in_x)),
                       static_cast<Eigen::Index>(0));
          const Eigen::Index right_x_index = std::min(
              static_cast<Eigen::Index>(ceilf(in_x)), original_width - 1);
          const float x_lerp = in_x - floorf(in_x);
          const float inverse_x_lerp = (1.0f - x_lerp);
          // TODO(b/158287314): Look into vectorizing this.
          for (Eigen::Index c = 0; c < channels; ++c) {
            output_grad(b, top_y_index, left_x_index, c) +=
                T(input_grad(b, y, x, c) * inverse_y_lerp * inverse_x_lerp);
            output_grad(b, top_y_index, right_x_index, c) +=
                T(input_grad(b, y, x, c) * inverse_y_lerp * x_lerp);
            output_grad(b, bottom_y_index, left_x_index, c) +=
                T(input_grad(b, y, x, c) * y_lerp * inverse_x_lerp);
            output_grad(b, bottom_y_index, right_x_index, c) +=
                T(input_grad(b, y, x, c) * y_lerp * x_lerp);
          }
        }
      }
    }
  }
  void operator()(const CPUDevice& d,
                  typename TTypes<float, 4>::ConstTensor input_grad,
                  const float height_scale, const float width_scale,
                  const bool half_pixel_centers,
                  typename TTypes<T, 4>::Tensor output_grad) {
    if (half_pixel_centers) {
      return ResizeGradCore(HalfPixelScaler(), input_grad, height_scale,
                            width_scale, output_grad);
    } else {
      return ResizeGradCore(LegacyScaler(), input_grad, height_scale,
                            width_scale, output_grad);
    }
  }
};

}  // namespace functor

#define REGISTER_KERNEL(T)                            \
  REGISTER_KERNEL_BUILDER(Name("ResizeBilinear")      \
                              .Device(DEVICE_CPU)     \
                              .TypeConstraint<T>("T") \
                              .HostMemory("size"),    \
                          ResizeBilinearOp<CPUDevice, T>);

TF_CALL_REAL_NUMBER_TYPES(REGISTER_KERNEL);

#undef REGISTER_KERNEL

#define REGISTER_GRAD_KERNEL(T)                                             \
  REGISTER_KERNEL_BUILDER(                                                  \
      Name("ResizeBilinearGrad").Device(DEVICE_CPU).TypeConstraint<T>("T"), \
      ResizeBilinearOpGrad<CPUDevice, T>);

TF_CALL_half(REGISTER_GRAD_KERNEL);
TF_CALL_float(REGISTER_GRAD_KERNEL);
TF_CALL_double(REGISTER_GRAD_KERNEL);
TF_CALL_bfloat16(REGISTER_GRAD_KERNEL);

#undef REGISTER_GRAD_KERNEL

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM

#define REGISTER_KERNEL(T)                            \
  REGISTER_KERNEL_BUILDER(Name("ResizeBilinear")      \
                              .Device(DEVICE_GPU)     \
                              .TypeConstraint<T>("T") \
                              .HostMemory("size"),    \
                          ResizeBilinearOp<GPUDevice, T>);

TF_CALL_GPU_NUMBER_TYPES(REGISTER_KERNEL);

#undef REGISTER_KERNEL

#define REGISTER_GRAD_KERNEL(T)                                             \
  REGISTER_KERNEL_BUILDER(                                                  \
      Name("ResizeBilinearGrad").Device(DEVICE_GPU).TypeConstraint<T>("T"), \
      ResizeBilinearOpGrad<GPUDevice, T>);

TF_CALL_GPU_NUMBER_TYPES(REGISTER_GRAD_KERNEL);

#undef REGISTER_GRAD_KERNEL

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

}  // namespace tensorflow
