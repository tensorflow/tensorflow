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

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM

#define EIGEN_USE_GPU

#include <cstdint>

#include "absl/status/status.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/kernels/linalg/matrix_diag_op.h"
#include "tensorflow/core/platform/statusor.h"
#include "tensorflow/core/util/gpu_kernel_helper.h"

namespace tensorflow {
namespace functor {

typedef Eigen::GpuDevice GPUDevice;

__device__ inline int64_t ComputeContentOffset(
    const int64_t diag_index, const int64_t max_diag_len,
    const int64_t num_rows, const int64_t num_cols,
    const bool left_align_superdiagonal, const bool left_align_subdiagonal) {
  const bool left_align = (diag_index >= 0 && left_align_superdiagonal) ||
                          (diag_index <= 0 && left_align_subdiagonal);
  if (left_align) return 0;
  const int64_t y_offset = diag_index < 0 ? diag_index : 0;
  const int64_t x_offset = diag_index > 0 ? diag_index : 0;
  const int64_t diag_len = (num_rows + y_offset) < (num_cols - x_offset)
                               ? (num_rows + y_offset)
                               : (num_cols - x_offset);
  return max_diag_len - diag_len;
}

template <typename T>
__global__ void MatrixDiagKernel(
    const int64_t num_threads, const int64_t num_rows, const int64_t num_cols,
    const int64_t num_diags, const int64_t max_diag_len,
    const int64_t lower_diag_index, const int64_t upper_diag_index,
    const T padding_value, const bool left_align_superdiagonal,
    const bool left_align_subdiagonal, const T* diag_ptr, T* output_ptr) {
  for (int64_t index : GpuGridRangeX<int64_t>(num_threads)) {
    const int64_t batch_and_row_index = index / num_cols;
    const int64_t col = index - batch_and_row_index * num_cols;
    const int64_t batch = batch_and_row_index / num_rows;
    const int64_t row = batch_and_row_index - batch * num_rows;
    const int64_t diag_index = col - row;
    if (lower_diag_index <= diag_index && diag_index <= upper_diag_index) {
      const int64_t diag_index_in_input = upper_diag_index - diag_index;
      const int64_t content_offset = ComputeContentOffset(
          diag_index, max_diag_len, num_rows, num_cols,
          left_align_superdiagonal, left_align_subdiagonal);
      const int64_t index_in_the_diagonal =
          col - (diag_index > 0 ? diag_index : 0) + content_offset;
      const int64_t diag_offset =
          (batch * num_diags + diag_index_in_input) * max_diag_len +
          index_in_the_diagonal;
      output_ptr[index] = diag_ptr[diag_offset];
    } else {
      output_ptr[index] = padding_value;
    }
  }
}

template <typename T>
struct MatrixDiag<GPUDevice, T> {
  static void Compute(OpKernelContext* context, const GPUDevice& device,
                      typename TTypes<T>::ConstTensor& diag,
                      typename TTypes<T, 3>::Tensor& output,
                      const Eigen::Index lower_diag_index,
                      const Eigen::Index upper_diag_index,
                      const Eigen::Index max_diag_len, const T padding_value,
                      const bool left_align_superdiagonal,
                      const bool left_align_subdiagonal) {
    const int64_t batch_size = output.dimension(0);
    const int64_t num_rows = output.dimension(1);
    const int64_t num_cols = output.dimension(2);
    const int64_t lower_diag = lower_diag_index;
    const int64_t upper_diag = upper_diag_index;
    const int64_t max_len = max_diag_len;
    const int64_t num_diags = upper_diag - lower_diag + 1;
    if (batch_size == 0 || num_rows == 0 || num_cols == 0) {
      return;
    }
    const int64_t total_elements = batch_size * num_rows * num_cols;
    OP_REQUIRES_VALUE(GpuLaunchConfig64 config, context,
                      GetGpuLaunchConfig64(total_elements, device));
    OP_REQUIRES_OK(
        context,
        GpuLaunchKernel(MatrixDiagKernel<T>, config.block_count,
                        config.thread_per_block, 0, device.stream(),
                        config.virtual_thread_count, num_rows, num_cols,
                        num_diags, max_len, lower_diag, upper_diag,
                        padding_value, left_align_superdiagonal,
                        left_align_subdiagonal, diag.data(), output.data()));
  }
};

template <typename T>
__global__ void MatrixDiagPartKernel(
    const int64_t num_threads, const int64_t num_rows, const int64_t num_cols,
    const int64_t num_diags, const int64_t max_diag_len,
    const int64_t lower_diag_index, const int64_t upper_diag_index,
    const T padding_value, const bool left_align_superdiagonal,
    const bool left_align_subdiagonal, const T* input_ptr, T* output_ptr) {
  for (int64_t index : GpuGridRangeX<int64_t>(num_threads)) {
    const int64_t batch_and_mapped_diag_index = index / max_diag_len;
    const int64_t index_in_the_diagonal =
        index - batch_and_mapped_diag_index * max_diag_len;
    const int64_t batch = batch_and_mapped_diag_index / num_diags;
    const int64_t mapped_diag_index =
        batch_and_mapped_diag_index - batch * num_diags;
    const int64_t diag_index = upper_diag_index - mapped_diag_index;
    const int64_t content_offset =
        ComputeContentOffset(diag_index, max_diag_len, num_rows, num_cols,
                             left_align_superdiagonal, left_align_subdiagonal);
    const int64_t y_offset = diag_index < 0 ? -diag_index : 0;
    const int64_t x_offset = diag_index > 0 ? diag_index : 0;
    const int64_t y_index = index_in_the_diagonal + y_offset - content_offset;
    const int64_t x_index = index_in_the_diagonal + x_offset - content_offset;
    if (0 <= y_index && y_index < num_rows && 0 <= x_index &&
        x_index < num_cols) {
      const int64_t input_offset =
          (batch * num_rows + y_index) * num_cols + x_index;
      output_ptr[index] = input_ptr[input_offset];
    } else {
      output_ptr[index] = padding_value;
    }
  }
}

template <typename T>
struct MatrixDiagPart<GPUDevice, T> {
  static void Compute(OpKernelContext* context, const GPUDevice& device,
                      typename TTypes<T, 3>::ConstTensor& input,
                      typename TTypes<T>::Tensor& output,
                      const Eigen::Index lower_diag_index,
                      const Eigen::Index upper_diag_index,
                      const Eigen::Index max_diag_len, const T padding_value,
                      const bool left_align_superdiagonal,
                      const bool left_align_subdiagonal) {
    const int64_t batch_size = input.dimension(0);
    const int64_t num_rows = input.dimension(1);
    const int64_t num_cols = input.dimension(2);
    const int64_t lower_diag = lower_diag_index;
    const int64_t upper_diag = upper_diag_index;
    const int64_t max_len = max_diag_len;
    const int64_t num_diags = upper_diag - lower_diag + 1;
    if (batch_size == 0 || max_len == 0 || num_rows == 0 || num_cols == 0) {
      return;
    }
    const int64_t total_output_elements = batch_size * num_diags * max_len;
    OP_REQUIRES_VALUE(GpuLaunchConfig64 config, context,
                      GetGpuLaunchConfig64(total_output_elements, device));
    OP_REQUIRES_OK(
        context,
        GpuLaunchKernel(MatrixDiagPartKernel<T>, config.block_count,
                        config.thread_per_block, 0, device.stream(),
                        config.virtual_thread_count, num_rows, num_cols,
                        num_diags, max_len, lower_diag, upper_diag,
                        padding_value, left_align_superdiagonal,
                        left_align_subdiagonal, input.data(), output.data()));
  }
};

#define DEFINE_GPU_SPEC(T)                  \
  template struct MatrixDiag<GPUDevice, T>; \
  template struct MatrixDiagPart<GPUDevice, T>;

TF_CALL_GPU_ALL_TYPES(DEFINE_GPU_SPEC);

}  // namespace functor
}  // namespace tensorflow

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM
