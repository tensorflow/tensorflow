/* Copyright 2016 The TensorFlow Authors. All Rights Reserved.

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

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM

#define EIGEN_USE_GPU

#include "tensorflow/core/kernels/pooling_ops_3d_gpu.h"

#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/util/gpu_kernel_helper.h"
#include "tensorflow/core/util/tensor_format.h"

namespace tensorflow {

namespace {

template <typename dtype>
__global__ void MaxPoolGradBackwardNoMaskNCDHW(
    const int64_t nthreads, const dtype* __restrict__ bottom_data,
    const dtype* __restrict__ output_data, const int pooled_plane,
    const int pooled_height, const int pooled_width, const int channels,
    const int plane, const int height, const int width, const int kernel_p,
    const int kernel_h, const int kernel_w, const int stride_p,
    const int stride_h, const int stride_w, const int pad_p, const int pad_t,
    const int pad_l, const dtype* __restrict__ top_diff,
    dtype* __restrict__ bottom_diff) {
  GPU_1D_KERNEL_LOOP(index, nthreads, int64_t) {
    // First find out the index to the maximum, since we have no mask.
    const int pw = static_cast<int>(index % pooled_width);
    const int ph = static_cast<int>((index / pooled_width) % pooled_height);
    const int pp =
        static_cast<int>((index / pooled_width / pooled_height) % pooled_plane);
    const int c = static_cast<int>(
        (index / pooled_width / pooled_height / pooled_plane) % channels);
    const int n = static_cast<int>(
        index / pooled_width / pooled_height / pooled_plane / channels);
    int pstart = pp * stride_p - pad_p;
    int hstart = ph * stride_h - pad_t;
    int wstart = pw * stride_w - pad_l;
    const int pend = min(pstart + kernel_p, plane);
    const int hend = min(hstart + kernel_h, height);
    const int wend = min(wstart + kernel_w, width);
    pstart = max(pstart, 0);
    hstart = max(hstart, 0);
    wstart = max(wstart, 0);
    bool should_stop = false;
    int64_t maxidx = -1;
    const dtype* bottom_data_n =
        bottom_data + static_cast<int64_t>(n) * channels * plane * height * width;
    // Propagate only first value from top_diff corresponding to the maximum.
    for (int p = pstart; p < pend && !should_stop; ++p) {
      for (int h = hstart; h < hend && !should_stop; ++h) {
        for (int w = wstart; w < wend && !should_stop; ++w) {
          int64_t idx = static_cast<int64_t>(c) * plane * height * width +
                        (static_cast<int64_t>(p) * height + h) * width + w;
          if (output_data[index] == bottom_data_n[idx]) {
            maxidx = idx;
            should_stop = true;
          }
        }
      }
    }
    // Set the bottom diff (atomic is not necessary). The index could still be
    // uninitialized, if all the bottom_data are NaN.
    if (maxidx != -1) {
      bottom_diff[index] =
          top_diff[static_cast<int64_t>(n) * channels * plane * height * width +
                   maxidx];
    }
  }
}

template <typename dtype>
__global__ void MaxPoolGradBackwardNoMaskNDHWC(
    const int64_t nthreads, const dtype* __restrict__ bottom_data,
    const dtype* __restrict__ output_data, const int pooled_plane,
    const int pooled_height, const int pooled_width, const int channels,
    const int plane, const int height, const int width, const int kernel_p,
    const int kernel_h, const int kernel_w, const int stride_p,
    const int stride_h, const int stride_w, const int pad_p, const int pad_t,
    const int pad_l, const dtype* __restrict__ top_diff,
    dtype* __restrict__ bottom_diff) {
  GPU_1D_KERNEL_LOOP(index, nthreads, int64_t) {
    // First find out the index to the maximum, since we have no mask.
    int64_t n = index;
    const int c = static_cast<int>(n % channels);
    n /= channels;
    int wstart = static_cast<int>(n % pooled_width) * stride_w - pad_l;
    int wend = min(wstart + kernel_w, width);
    wstart = max(wstart, 0);
    n /= pooled_width;
    int hstart = static_cast<int>(n % pooled_height) * stride_h - pad_t;
    int hend = min(hstart + kernel_h, height);
    hstart = max(hstart, 0);
    n /= pooled_height;
    int pstart = static_cast<int>(n % pooled_plane) * stride_p - pad_p;
    int pend = min(pstart + kernel_p, plane);
    pstart = max(pstart, 0);
    n /= pooled_plane;
    bool should_stop = false;
    int64_t maxidx = -1;
    const dtype* bottom_data_n =
        bottom_data + n * plane * height * width * channels;
    // Propagate only first value from top_diff corresponding to the maximum.
    for (int p = pstart; p < pend && !should_stop; ++p) {
      for (int h = hstart; h < hend && !should_stop; ++h) {
        for (int w = wstart; w < wend && !should_stop; ++w) {
          int64_t idx =
              (static_cast<int64_t>(p) * height + h) * width * channels +
              static_cast<int64_t>(w) * channels + c;
          if (output_data[index] == bottom_data_n[idx]) {
            maxidx = idx;
            should_stop = true;
          }
        }
      }
    }
    // Set the bottom diff (atomic is not necessary). The index could still be
    // uninitialized, if all the bottom_data are NaN.
    if (maxidx != -1) {
      bottom_diff[index] =
          top_diff[n * plane * height * width * channels + maxidx];
    }
  }
}

}  // namespace

namespace functor {

template <typename T>
bool MaxPool3dGradBackward<T>::operator()(
    TensorFormat data_format, const T* bottom_data, const T* output_data,
    const int batch, const int pooled_plane, const int pooled_height,
    const int pooled_width, const int channels, const int plane,
    const int height, const int width, const int kernel_p, const int kernel_h,
    const int kernel_w, const int stride_p, const int stride_h,
    const int stride_w, const int pad_p, const int pad_t, const int pad_l,
    const T* top_diff, T* bottom_diff, const Eigen::GpuDevice& d) {
  const int64_t num_kernels = static_cast<int64_t>(batch) * channels *
                               pooled_plane * pooled_height * pooled_width;
  absl::StatusOr<GpuLaunchConfig64> config =
      GetGpuLaunchConfig64(num_kernels, d);
  TF_CHECK_OK(config.status());
  if (data_format == FORMAT_NHWC) {
    TF_CHECK_OK(GpuLaunchKernel(
        MaxPoolGradBackwardNoMaskNDHWC<T>, config->block_count,
        config->thread_per_block, 0, d.stream(), config->virtual_thread_count,
        bottom_data, output_data, pooled_plane, pooled_height, pooled_width,
        channels, plane, height, width, kernel_p, kernel_h, kernel_w, stride_p,
        stride_h, stride_w, pad_p, pad_t, pad_l, top_diff, bottom_diff));
  } else {
    TF_CHECK_OK(GpuLaunchKernel(
        MaxPoolGradBackwardNoMaskNCDHW<T>, config->block_count,
        config->thread_per_block, 0, d.stream(), config->virtual_thread_count,
        bottom_data, output_data, pooled_plane, pooled_height, pooled_width,
        channels, plane, height, width, kernel_p, kernel_h, kernel_w, stride_p,
        stride_h, stride_w, pad_p, pad_t, pad_l, top_diff, bottom_diff));
  }
  return d.ok();
}

}  // namespace functor

#define DEFINE_GPU_SPECS(T) template struct functor::MaxPool3dGradBackward<T>;
TF_CALL_GPU_NUMBER_TYPES(DEFINE_GPU_SPECS);
#undef DEFINE_GPU_SPECS

}  // namespace tensorflow

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM
