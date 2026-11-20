/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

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
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "tensorflow/core/framework/allocator.h"
#include "tensorflow/core/framework/bounds_check.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/kernels/reshape_util.h"
#include "tensorflow/core/platform/stream_executor.h"
#include "tensorflow/core/util/gpu_kernel_helper.h"

namespace tensorflow {

using GPUDevice = Eigen::GpuDevice;

namespace {

template <typename Tindex>
__global__ void ReshapeSparseTensorKernel(
    const Tindex nnz, const Tindex input_rank, const Tindex output_rank,
    const Tindex* __restrict__ input_shape,
    const Tindex* __restrict__ output_shape,
    const Tindex* __restrict__ input_indices,
    Tindex* __restrict__ output_indices,
    Tindex* __restrict__ first_invalid_row) {
  for (Tindex sparse_index : GpuGridRangeX<Tindex>(nnz)) {
    const Tindex* input_index = &input_indices[sparse_index * input_rank];
    Tindex* output_index = &output_indices[sparse_index * output_rank];
    int64_t dense_index = 0;  // int64 to avoid overflow if Tindex is int32
    bool valid = true;
    // Flatten input index from slowest- to fastest-changing dimension.
    for (int i = 0; i < input_rank; ++i) {
      const Tindex index = input_index[i];
      if (!FastBoundsCheck(index, input_shape[i])) {
        valid = false;
        break;
      }
      dense_index = dense_index * input_shape[i] + index;
    }
    if (!valid) {
      // Report the invalid row instead of computing an overflowing dense index.
      // Later iterations of this thread have strictly larger sparse_index.
      GpuAtomicMin(first_invalid_row, sparse_index);
      return;
    }
    // Compute output index from fastest- to slowest-changing dimension.
    for (int i = output_rank - 1; i >= 0; --i) {
      Tindex output_size = output_shape[i];
      output_index[i] = dense_index % output_size;
      dense_index /= output_size;
    }
  }
}

}  // namespace

namespace functor {

absl::Status ReshapeSparseTensorFunctor<GPUDevice>::operator()(
    OpKernelContext* context, const TensorShape& input_shape,
    const TensorShape& output_shape,
    typename TTypes<int64_t>::ConstMatrix input_indices,
    typename TTypes<int64_t>::Matrix output_indices,
    typename TTypes<int64_t>::Scalar first_invalid_row, Tensor* shapes_host,
    Tensor* shapes_dev) const {
  const int64_t input_rank = input_shape.dims();
  const int64_t output_rank = output_shape.dims();
  const int64_t nnz = input_indices.dimension(0);
  const GPUDevice& device = context->template eigen_device<GPUDevice>();
  // Do everything that can fail before queueing any work on the stream.
  TF_ASSIGN_OR_RETURN(GpuLaunchConfig64 config,
                      GetGpuLaunchConfig64(nnz, device));

  // We copy input_shape and output_shape to the GPU and then launch a kernel
  // to compute output_indices. The copy is asynchronous, so the shapes are
  // staged in pinned host memory; the caller keeps both buffers alive until the
  // kernel has completed.
  const int64_t num_dims = input_rank + output_rank;
  AllocatorAttributes host_alloc_attr;
  host_alloc_attr.set_on_host(true);
  host_alloc_attr.set_gpu_compatible(true);
  TF_RETURN_IF_ERROR(context->allocate_temp(DT_INT64, TensorShape({num_dims}),
                                            shapes_host, host_alloc_attr));
  TF_RETURN_IF_ERROR(
      context->allocate_temp(DT_INT64, TensorShape({num_dims}), shapes_dev));
  auto shapes_host_vec = shapes_host->flat<int64_t>();
  for (int i = 0; i < input_rank; ++i) {
    shapes_host_vec(i) = input_shape.dim_size(i);
  }
  for (int i = 0; i < output_rank; ++i) {
    shapes_host_vec(input_rank + i) = output_shape.dim_size(i);
  }
  int64_t* input_shape_gpu = shapes_dev->flat<int64_t>().data();
  int64_t* output_shape_gpu = input_shape_gpu + input_rank;

  // The caller has checked that the stream is available.
  se::Stream* stream = context->op_device_context()->stream();
  stream_executor::DeviceAddressBase shapes_dev_mem(input_shape_gpu,
                                                    num_dims * sizeof(int64_t));
  TF_RETURN_IF_ERROR(stream->Memcpy(&shapes_dev_mem, shapes_host_vec.data(),
                                    num_dims * sizeof(int64_t)));
  // All rows are valid until the kernel finds an invalid one.
  TF_RETURN_IF_ERROR(GpuLaunchKernel(SetToValue<int64_t>, 1, 1, 0,
                                     device.stream(), /*count=*/1,
                                     first_invalid_row.data(), nnz));
  return GpuLaunchKernel(ReshapeSparseTensorKernel<int64_t>, config.block_count,
                         config.thread_per_block, 0, device.stream(), nnz,
                         /*input_rank=*/input_rank,
                         /*output_rank=*/output_rank,
                         /*input_shape=*/input_shape_gpu,
                         /*output_shape=*/output_shape_gpu,
                         /*input_indices=*/input_indices.data(),
                         /*output_indices=*/output_indices.data(),
                         /*first_invalid_row=*/first_invalid_row.data());
}

}  // namespace functor

}  // namespace tensorflow

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM
