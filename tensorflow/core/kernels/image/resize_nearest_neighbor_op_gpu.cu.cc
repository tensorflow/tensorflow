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

#include <cmath>
#include <cstdint>
#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM

#define EIGEN_USE_GPU

#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/tensor_types.h"
#include "tensorflow/core/kernels/image/resize_nearest_neighbor_op.h"
#include "tensorflow/core/platform/types.h"
#include "tensorflow/core/util/gpu_kernel_helper.h"

namespace tensorflow {

typedef Eigen::GpuDevice GPUDevice;

namespace {

template <typename T, typename Index>
__global__ void ResizeNearestNeighborNHWC(
    const Index nthreads, const T* __restrict__ bottom_data,
    const int in_height, const int in_width, const Index channels,
    const int out_height, const int out_width, const float height_scale,
    const float width_scale, T* __restrict__ top_data) {
  for (Index index : GpuGridRangeX<Index>(nthreads)) {
    Index n = index;
    const Index c = n % channels;
    n /= channels;
    const int out_x = static_cast<int>(n % out_width);
    n /= out_width;
    const int out_y = static_cast<int>(n % out_height);
    n /= out_height;

    const T* bottom_data_n = bottom_data + n * channels * in_height * in_width;
    const int in_y =
        max(min(static_cast<int>(
                    floorf((static_cast<float>(out_y) + 0.5f) * height_scale)),
                in_height - 1),
            0);
    const int in_x =
        max(min(static_cast<int>(
                    floorf((static_cast<float>(out_x) + 0.5f) * width_scale)),
                in_width - 1),
            0);
    const Index idx =
        (static_cast<Index>(in_y) * in_width + in_x) * channels + c;
    top_data[index] = ldg(bottom_data_n + idx);
  }
}

template <typename T, bool align_corners, typename Index>
__global__ void LegacyResizeNearestNeighborNHWC(
    const Index nthreads, const T* __restrict__ bottom_data,
    const int in_height, const int in_width, const Index channels,
    const int out_height, const int out_width, const float height_scale,
    const float width_scale, T* __restrict__ top_data) {
  for (Index index : GpuGridRangeX<Index>(nthreads)) {
    Index n = index;
    const Index c = n % channels;
    n /= channels;
    const int out_x = static_cast<int>(n % out_width);
    n /= out_width;
    const int out_y = static_cast<int>(n % out_height);
    n /= out_height;

    const T* bottom_data_n = bottom_data + n * channels * in_height * in_width;
    const int in_y =
        min((align_corners) ? static_cast<int>(roundf(out_y * height_scale))
                            : static_cast<int>(floorf(out_y * height_scale)),
            in_height - 1);
    const int in_x =
        min((align_corners) ? static_cast<int>(roundf(out_x * width_scale))
                            : static_cast<int>(floorf(out_x * width_scale)),
            in_width - 1);
    const Index idx =
        (static_cast<Index>(in_y) * in_width + in_x) * channels + c;
    top_data[index] = ldg(bottom_data_n + idx);
  }
}

template <typename T, typename Index>
__global__ void ResizeNearestNeighborBackwardNHWC(
    const Index nthreads, const T* __restrict__ top_diff, const Index in_height,
    const Index in_width, const Index channels, const int out_height,
    const int out_width, const float height_scale, const float width_scale,
    T* __restrict__ bottom_diff) {
  for (Index index : GpuGridRangeX<Index>(nthreads)) {
    Index n = index;
    const Index c = n % channels;
    n /= channels;
    const Index in_x = n % in_width;
    n /= in_width;
    const Index in_y = n % in_height;
    n /= in_height;

    T* bottom_diff_n = bottom_diff + n * channels * out_height * out_width;
    const int out_y =
        max(min(static_cast<int>(
                    floorf((static_cast<float>(in_y) + 0.5f) * height_scale)),
                out_height - 1),
            0);
    const int out_x =
        max(min(static_cast<int>(
                    floorf((static_cast<float>(in_x) + 0.5f) * width_scale)),
                out_width - 1),
            0);
    const Index idx =
        (static_cast<Index>(out_y) * out_width + out_x) * channels + c;
    GpuAtomicAdd(bottom_diff_n + idx, ldg(top_diff + index));
  }
}

template <typename T, bool align_corners, typename Index>
__global__ void LegacyResizeNearestNeighborBackwardNHWC(
    const Index nthreads, const T* __restrict__ top_diff, const Index in_height,
    const Index in_width, const Index channels, const int out_height,
    const int out_width, const float height_scale, const float width_scale,
    T* __restrict__ bottom_diff) {
  for (Index index : GpuGridRangeX<Index>(nthreads)) {
    Index n = index;
    const Index c = n % channels;
    n /= channels;
    const Index in_x = n % in_width;
    n /= in_width;
    const Index in_y = n % in_height;
    n /= in_height;

    T* bottom_diff_n = bottom_diff + n * channels * out_height * out_width;
    const int out_y =
        min((align_corners) ? static_cast<int>(roundf(in_y * height_scale))
                            : static_cast<int>(floorf(in_y * height_scale)),
            out_height - 1);
    const int out_x =
        min((align_corners) ? static_cast<int>(roundf(in_x * width_scale))
                            : static_cast<int>(floorf(in_x * width_scale)),
            out_width - 1);
    const Index idx =
        (static_cast<Index>(out_y) * out_width + out_x) * channels + c;
    GpuAtomicAdd(bottom_diff_n + idx, ldg(top_diff + index));
  }
}

template <typename T, bool half_pixel_centers, bool align_corners,
          typename Index>
bool LaunchResizeNearestNeighbor(const GPUDevice& d,
                                 const GpuLaunchConfig64& config,
                                 const T* input_data, int in_height,
                                 int in_width, Index channels, int out_height,
                                 int out_width, float height_scale,
                                 float width_scale, T* output_data) {
  void (*kernel)(const Index, const T* __restrict__, const int, const int,
                 const Index, const int, const int, const float, const float,
                 T* __restrict__) =
      half_pixel_centers
          ? ResizeNearestNeighborNHWC<T, Index>
          : LegacyResizeNearestNeighborNHWC<T, align_corners, Index>;
  return GpuLaunchKernel(kernel, config.block_count, config.thread_per_block, 0,
                         d.stream(),
                         static_cast<Index>(config.virtual_thread_count),
                         input_data, in_height, in_width, channels, out_height,
                         out_width, height_scale, width_scale, output_data)
      .ok();
}

template <typename T, bool half_pixel_centers, bool align_corners,
          typename Index>
bool LaunchResizeNearestNeighborGrad(
    const GPUDevice& d, const GpuLaunchConfig64& config, const T* input_data,
    Index in_height, Index in_width, Index channels, int out_height,
    int out_width, float height_scale, float width_scale, T* output_data) {
  void (*kernel)(const Index, const T* __restrict__, const Index, const Index,
                 const Index, const int, const int, const float, const float,
                 T* __restrict__) =
      half_pixel_centers
          ? ResizeNearestNeighborBackwardNHWC<T, Index>
          : LegacyResizeNearestNeighborBackwardNHWC<T, align_corners, Index>;
  return GpuLaunchKernel(kernel, config.block_count, config.thread_per_block, 0,
                         d.stream(),
                         static_cast<Index>(config.virtual_thread_count),
                         input_data, in_height, in_width, channels, out_height,
                         out_width, height_scale, width_scale, output_data)
      .ok();
}

}  // namespace

namespace functor {

// Partial specialization of ResizeNearestNeighbor functor for a GPUDevice.
template <typename T, bool half_pixel_centers, bool align_corners>
struct ResizeNearestNeighbor<GPUDevice, T, half_pixel_centers, align_corners> {
  bool operator()(const GPUDevice& d, typename TTypes<T, 4>::ConstTensor input,
                  const float height_scale, const float width_scale,
                  typename TTypes<T, 4>::Tensor output) {
    const int64_t output_size = output.size();
    if (output_size == 0) return true;

    const int64_t input_size = input.size();
    const int in_height = input.dimension(1);
    const int in_width = input.dimension(2);
    const int64_t channels = input.dimension(3);
    const int out_height = output.dimension(1);
    const int out_width = output.dimension(2);

    auto config = GetGpuLaunchConfig64(output_size, d);
    if (!config.ok()) return false;
    const bool launched =
        (input_size <= kint32max && output_size <= kint32max)
            ? LaunchResizeNearestNeighbor<T, half_pixel_centers, align_corners,
                                          int>(
                  d, *config, input.data(), in_height, in_width,
                  static_cast<int>(channels), out_height, out_width,
                  height_scale, width_scale, output.data())
            : LaunchResizeNearestNeighbor<T, half_pixel_centers, align_corners,
                                          int64_t>(
                  d, *config, input.data(), in_height, in_width, channels,
                  out_height, out_width, height_scale, width_scale,
                  output.data());
    return launched && d.ok();
  }
};

#define DECLARE_GPU_SPEC(T)                                          \
  template struct ResizeNearestNeighbor<GPUDevice, T, false, false>; \
  template struct ResizeNearestNeighbor<GPUDevice, T, false, true>;  \
  template struct ResizeNearestNeighbor<GPUDevice, T, true, false>;  \
  template struct ResizeNearestNeighbor<GPUDevice, T, true, true>;

TF_CALL_GPU_NUMBER_TYPES(DECLARE_GPU_SPEC);

#undef DECLARE_GPU_SPEC

// Partial specialization of ResizeNearestNeighborGrad functor for a GPUDevice.
template <typename T, bool half_pixel_centers, bool align_corners>
struct ResizeNearestNeighborGrad<GPUDevice, T, half_pixel_centers,
                                 align_corners> {
  bool operator()(const GPUDevice& d, typename TTypes<T, 4>::ConstTensor input,
                  const float height_scale, const float width_scale,
                  typename TTypes<T, 4>::Tensor output) {
    const int64_t output_size = output.size();
    if (output_size == 0) return true;

    auto output_config = GetGpuLaunchConfig64(output_size, d);
    if (!output_config.ok()) return false;
    if (!GpuLaunchKernel(SetZero<T>, output_config->block_count,
                         output_config->thread_per_block, 0, d.stream(),
                         output_size, output.data())
             .ok()) {
      return false;
    }
    if (!d.ok()) return false;

    const int64_t input_size = input.size();
    if (input_size == 0) return true;

    const int64_t in_height = input.dimension(1);
    const int64_t in_width = input.dimension(2);
    const int64_t channels = input.dimension(3);
    const int out_height = output.dimension(1);
    const int out_width = output.dimension(2);

    auto input_config = GetGpuLaunchConfig64(input_size, d);
    if (!input_config.ok()) return false;
    const bool launched =
        (input_size <= kint32max && output_size <= kint32max)
            ? LaunchResizeNearestNeighborGrad<T, half_pixel_centers,
                                              align_corners, int>(
                  d, *input_config, input.data(), static_cast<int>(in_height),
                  static_cast<int>(in_width), static_cast<int>(channels),
                  out_height, out_width, height_scale, width_scale,
                  output.data())
            : LaunchResizeNearestNeighborGrad<T, half_pixel_centers,
                                              align_corners, int64_t>(
                  d, *input_config, input.data(), in_height, in_width, channels,
                  out_height, out_width, height_scale, width_scale,
                  output.data());
    return launched && d.ok();
  }
};

#define DECLARE_GPU_SPEC(T)                                              \
  template struct ResizeNearestNeighborGrad<GPUDevice, T, false, false>; \
  template struct ResizeNearestNeighborGrad<GPUDevice, T, false, true>;  \
  template struct ResizeNearestNeighborGrad<GPUDevice, T, true, false>;  \
  template struct ResizeNearestNeighborGrad<GPUDevice, T, true, true>;

TF_CALL_GPU_NUMBER_TYPES(DECLARE_GPU_SPEC);

#undef DECLARE_GPU_SPEC

}  // namespace functor

}  // namespace tensorflow

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM
