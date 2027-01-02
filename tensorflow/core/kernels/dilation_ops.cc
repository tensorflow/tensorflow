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

// See docs in ../ops/nn_ops.cc.

#define EIGEN_USE_THREADS

#include "tensorflow/core/kernels/dilation_ops.h"

#include <cfloat>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "unsupported/Eigen/CXX11/Tensor"  // from @eigen_archive
#include "tensorflow/core/common_runtime/device.h"
#include "tensorflow/core/framework/kernel_shape_util.h"
#include "tensorflow/core/framework/numeric_op.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_slice.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/lib/gtl/array_slice.h"
#include "tensorflow/core/util/determinism.h"
#include "tensorflow/core/util/padding.h"

namespace tensorflow {

typedef Eigen::ThreadPoolDevice CPUDevice;
typedef Eigen::GpuDevice GPUDevice;

void ParseAttributes(OpKernelConstruction* context,
                     std::vector<int32_t>* strides, std::vector<int32_t>* rates,
                     Padding* padding) {
  OP_REQUIRES_OK(context, context->GetAttr("strides", strides));
  OP_REQUIRES(context, strides->size() == 4,
              absl::InvalidArgumentError("Sliding window stride field must "
                                         "specify 4 dimensions"));
  OP_REQUIRES(context, (*strides)[0] == 1 && (*strides)[3] == 1,
              absl::UnimplementedError(
                  "Stride is only supported across spatial dimensions."));
  OP_REQUIRES(context, (*strides)[1] >= 1 && (*strides)[2] >= 1,
              absl::InvalidArgumentError(
                  "Strides in the spatial dimensions must be >= 1."));

  OP_REQUIRES_OK(context, context->GetAttr("rates", rates));
  OP_REQUIRES(context, rates->size() == 4,
              absl::InvalidArgumentError("Input stride (atrous rate) field "
                                         "must specify 4 dimensions"));
  OP_REQUIRES(context, (*rates)[0] == 1 && (*rates)[3] == 1,
              absl::UnimplementedError(
                  "Rate is only supported across spatial dimensions."));
  OP_REQUIRES(context, (*rates)[1] >= 1 && (*rates)[2] >= 1,
              absl::InvalidArgumentError(
                  "Rates in the spatial dimensions must be >= 1."));

  OP_REQUIRES_OK(context, context->GetAttr("padding", padding));
}

void ParseSizes(OpKernelContext* context, const std::vector<int32_t>& strides,
                const std::vector<int32_t>& rates, const Padding& padding,
                int* stride_rows, int* stride_cols, int* rate_rows,
                int* rate_cols, int64_t* pad_top, int64_t* pad_left,
                int64_t* out_rows, int64_t* out_cols) {
  // Input tensor is of the following dimensions:
  // [ batch, input_rows, input_cols, depth ]
  const Tensor& input = context->input(0);
  OP_REQUIRES(context, input.dims() == 4,
              absl::InvalidArgumentError(absl::StrCat(
                  "input must be 4-dimensional", input.shape().DebugString())));
  const int64_t input_rows = input.dim_size(1);
  const int64_t input_cols = input.dim_size(2);
  const int64_t depth = input.dim_size(3);

  // For now we take the stride and rate from the second and third dimensions
  // only (we do not support striding on the batch or depth dimension).
  *stride_rows = strides[1];
  *stride_cols = strides[2];
  *rate_rows = rates[1];
  *rate_cols = rates[2];

  // Input filter is of the following dimensions:
  // [ filter_rows, filter_cols, depth ]
  const Tensor& filter = context->input(1);
  OP_REQUIRES(
      context, filter.dims() == 3,
      absl::InvalidArgumentError(absl::StrCat("filter must be 3-dimensional: ",
                                              filter.shape().DebugString())));
  const int filter_rows = filter.dim_size(0);
  const int filter_cols = filter.dim_size(1);
  OP_REQUIRES(context, depth == filter.dim_size(2),
              absl::InvalidArgumentError(absl::StrCat(
                  "input and filter must have the same depth: ", depth, " vs ",
                  filter.dim_size(2))));

  // Effective filter size, after introducing rate - 1 zeros between each
  // non-zero filter element.
  const int64_t filter_rows_eff =
      static_cast<int64_t>(filter_rows) +
      static_cast<int64_t>(filter_rows - 1) * (*rate_rows - 1);
  const int64_t filter_cols_eff =
      static_cast<int64_t>(filter_cols) +
      static_cast<int64_t>(filter_cols - 1) * (*rate_cols - 1);

  OP_REQUIRES_OK(context, GetWindowedOutputSize(
                              input_rows, filter_rows_eff, /*dilation_rate=*/1,
                              *stride_rows, padding, out_rows, pad_top));
  OP_REQUIRES_OK(context, GetWindowedOutputSize(
                              input_cols, filter_cols_eff, /*dilation_rate=*/1,
                              *stride_cols, padding, out_cols, pad_left));
}

template <typename Device, typename T>
class DilationOp : public OpKernel {
 public:
  explicit DilationOp(OpKernelConstruction* context) : OpKernel(context) {
    ParseAttributes(context, &strides_, &rates_, &padding_);
  }

  void Compute(OpKernelContext* context) override {
    const Tensor& input = context->input(0);
    const Tensor& filter = context->input(1);

    // Determine relevant sizes from input and filters.
    int stride_rows = 0, stride_cols = 0;
    int rate_rows = 0, rate_cols = 0;
    int64_t pad_top = 0, pad_left = 0;
    int64_t out_rows = 0, out_cols = 0;
    ParseSizes(context, strides_, rates_, padding_, &stride_rows, &stride_cols,
               &rate_rows, &rate_cols, &pad_top, &pad_left, &out_rows,
               &out_cols);
    if (!context->status().ok()) return;

    // Output tensor is of the following dimensions:
    // [ batch, out_rows, out_cols, depth ]
    const int64_t batch = input.dim_size(0);
    const int64_t depth = input.dim_size(3);
    TensorShape out_shape;
    OP_REQUIRES_OK(context,
                   TensorShape::BuildTensorShape(
                       {batch, out_rows, out_cols, depth}, &out_shape));

    Tensor* output = nullptr;
    OP_REQUIRES_OK(context, context->allocate_output(0, out_shape, &output));

    // If there is nothing to compute, return.
    if (out_shape.num_elements() == 0) {
      return;
    }

    functor::Dilation<Device, T>()(
        context->eigen_device<Device>(), input.tensor<T, 4>(),
        filter.tensor<T, 3>(), stride_rows, stride_cols, rate_rows, rate_cols,
        pad_top, pad_left, output->tensor<T, 4>());
  }

  std::vector<int32_t> strides_;
  std::vector<int32_t> rates_;
  Padding padding_;
};

// Partial specialization of Dilation functor for a CPUDevice.
namespace functor {
template <typename T>
struct Dilation<CPUDevice, T> {
  void operator()(const CPUDevice& d, typename TTypes<T, 4>::ConstTensor input,
                  typename TTypes<T, 3>::ConstTensor filter, int stride_rows,
                  int stride_cols, int rate_rows, int rate_cols, int pad_top,
                  int pad_left, typename TTypes<T, 4>::Tensor output) {
    const int64_t batch = input.dimension(0);
    const int64_t input_rows = input.dimension(1);
    const int64_t input_cols = input.dimension(2);
    const int64_t depth = input.dimension(3);

    const int64_t filter_rows = filter.dimension(0);
    const int64_t filter_cols = filter.dimension(1);

    const int64_t output_rows = output.dimension(1);
    const int64_t output_cols = output.dimension(2);

    // This is a reference implementation, likely to be slow.
    // TODO(gpapan): Write multi-threaded implementation.
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t h_out = 0; h_out < output_rows; ++h_out) {
        int64_t h_beg = h_out * stride_rows - pad_top;
        for (int64_t w_out = 0; w_out < output_cols; ++w_out) {
          int64_t w_beg = w_out * stride_cols - pad_left;
          for (int64_t d = 0; d < depth; ++d) {
            T cur_val = Eigen::NumTraits<T>::lowest();
            for (int64_t h = 0; h < filter_rows; ++h) {
              const int64_t h_in = h_beg + h * rate_rows;
              if (h_in >= 0 && h_in < input_rows) {
                for (int64_t w = 0; w < filter_cols; ++w) {
                  const int64_t w_in = w_beg + w * rate_cols;
                  if (w_in >= 0 && w_in < input_cols) {
                    const T val = input(b, h_in, w_in, d) + filter(h, w, d);
                    if (val > cur_val) {
                      cur_val = val;
                    }
                  }
                }
              }
            }
            output(b, h_out, w_out, d) = cur_val;
          }
        }
      }
    }
  }
};
}  // namespace functor

template <typename Device, typename T>
class DilationBackpropInputOp : public OpKernel {
 public:
  explicit DilationBackpropInputOp(OpKernelConstruction* context)
      : OpKernel(context) {
    ParseAttributes(context, &strides_, &rates_, &padding_);
  }

  void Compute(OpKernelContext* context) override {
    const Tensor& input = context->input(0);
    const Tensor& filter = context->input(1);
    const Tensor& out_backprop = context->input(2);

    if (std::is_same<Device, GPUDevice>::value) {
      OP_REQUIRES(context, !tensorflow::OpDeterminismRequired(),
                  absl::UnimplementedError("Determinism is not yet supported "
                                           "for Dilation2DBackpropInput."));
    }
    // Determine relevant sizes from input and filters.
    int stride_rows = 0, stride_cols = 0;
    int rate_rows = 0, rate_cols = 0;
    int64_t pad_top = 0, pad_left = 0;
    int64_t out_rows = 0, out_cols = 0;
    ParseSizes(context, strides_, rates_, padding_, &stride_rows, &stride_cols,
               &rate_rows, &rate_cols, &pad_top, &pad_left, &out_rows,
               &out_cols);
    if (!context->status().ok()) return;

    OP_REQUIRES(context, out_backprop.dims() == 4,
                absl::InvalidArgumentError(
                    absl::StrCat("out_backprop must be 4-dimensional",
                                 out_backprop.shape().DebugString())));

    // Verify that the incoming gradient tensor has the expected size
    // [ batch, out_rows, out_cols, depth ]
    const int64_t batch = input.dim_size(0);
    const int64_t depth = input.dim_size(3);
    OP_REQUIRES(
        context,
        batch == out_backprop.dim_size(0) &&
            out_rows == out_backprop.dim_size(1) &&
            out_cols == out_backprop.dim_size(2) &&
            depth == out_backprop.dim_size(3),
        absl::InvalidArgumentError("out_backprop has incompatible size."));

    // The computed in_backprop has the same dimensions as the input:
    // [ batch, input_rows, input_cols, depth ]
    Tensor* in_backprop = nullptr;
    OP_REQUIRES_OK(context,
                   context->allocate_output(0, input.shape(), &in_backprop));

    // If there is nothing to compute, return.
    if (input.shape().num_elements() == 0) {
      return;
    }

    functor::DilationBackpropInput<Device, T>()(
        context->eigen_device<Device>(), input.tensor<T, 4>(),
        filter.tensor<T, 3>(), out_backprop.tensor<T, 4>(), stride_rows,
        stride_cols, rate_rows, rate_cols, pad_top, pad_left,
        in_backprop->tensor<T, 4>());
  }

  std::vector<int32_t> strides_;
  std::vector<int32_t> rates_;
  Padding padding_;
};

// Partial specialization of DilationBackpropInput functor for a CPUDevice.
namespace functor {
template <typename T>
struct DilationBackpropInput<CPUDevice, T> {
  void operator()(const CPUDevice& d, typename TTypes<T, 4>::ConstTensor input,
                  typename TTypes<T, 3>::ConstTensor filter,
                  typename TTypes<T, 4>::ConstTensor out_backprop,
                  int stride_rows, int stride_cols, int rate_rows,
                  int rate_cols, int pad_top, int pad_left,
                  typename TTypes<T, 4>::Tensor in_backprop) {
    const int64_t batch = input.dimension(0);
    const int64_t input_rows = input.dimension(1);
    const int64_t input_cols = input.dimension(2);
    const int64_t depth = input.dimension(3);

    const int64_t filter_rows = filter.dimension(0);
    const int64_t filter_cols = filter.dimension(1);

    const int64_t output_rows = out_backprop.dimension(1);
    const int64_t output_cols = out_backprop.dimension(2);

    // Initialize gradient with all zeros.
    in_backprop.setZero();

    // This is a reference implementation, likely to be slow.
    // TODO(gpapan): Write multi-threaded implementation.
    // In the case of multiple argmax branches, we only back-propagate along the
    // last branch, i.e., the one with largest value of `h * filter_cols + w`,
    // similarly to the max-pooling backward routines.
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t h_out = 0; h_out < output_rows; ++h_out) {
        int64_t h_beg = h_out * stride_rows - pad_top;
        for (int64_t w_out = 0; w_out < output_cols; ++w_out) {
          int64_t w_beg = w_out * stride_cols - pad_left;
          for (int64_t d = 0; d < depth; ++d) {
            T cur_val = Eigen::NumTraits<T>::lowest();
            int64_t h_in_max = (h_beg < 0) ? 0 : h_beg;
            int64_t w_in_max = (w_beg < 0) ? 0 : w_beg;
            for (int64_t h = 0; h < filter_rows; ++h) {
              const int64_t h_in = h_beg + h * rate_rows;
              if (h_in >= 0 && h_in < input_rows) {
                for (int64_t w = 0; w < filter_cols; ++w) {
                  const int64_t w_in = w_beg + w * rate_cols;
                  if (w_in >= 0 && w_in < input_cols) {
                    const T val = input(b, h_in, w_in, d) + filter(h, w, d);
                    if (val > cur_val) {
                      cur_val = val;
                      h_in_max = h_in;
                      w_in_max = w_in;
                    }
                  }
                }
              }
            }
            if (h_in_max < input_rows && w_in_max < input_cols) {
              in_backprop(b, h_in_max, w_in_max, d) +=
                  out_backprop(b, h_out, w_out, d);
            }
          }
        }
      }
    }
  }
};
}  // namespace functor

template <typename Device, typename T>
class DilationBackpropFilterOp : public OpKernel {
 public:
  explicit DilationBackpropFilterOp(OpKernelConstruction* context)
      : OpKernel(context) {
    ParseAttributes(context, &strides_, &rates_, &padding_);
  }

  void Compute(OpKernelContext* context) override {
    if (std::is_same<Device, GPUDevice>::value) {
      OP_REQUIRES(context, !tensorflow::OpDeterminismRequired(),
                  absl::UnimplementedError("Determinism is not yet supported "
                                           "for Dilation2DBackpropFilter."));
    }
    const Tensor& input = context->input(0);
    const Tensor& filter = context->input(1);
    const Tensor& out_backprop = context->input(2);

    // Determine relevant sizes from input and filters.
    int stride_rows = 0, stride_cols = 0;
    int rate_rows = 0, rate_cols = 0;
    int64_t pad_top = 0, pad_left = 0;
    int64_t out_rows = 0, out_cols = 0;
    ParseSizes(context, strides_, rates_, padding_, &stride_rows, &stride_cols,
               &rate_rows, &rate_cols, &pad_top, &pad_left, &out_rows,
               &out_cols);
    if (!context->status().ok()) return;

    OP_REQUIRES(context, out_backprop.dims() == 4,
                absl::InvalidArgumentError(
                    absl::StrCat("out_backprop must be 4-dimensional",
                                 out_backprop.shape().DebugString())));

    // Verify that the incoming gradient tensor has the expected size
    // [ batch, out_rows, out_cols, depth ]
    const int64_t batch = input.dim_size(0);
    const int64_t depth = input.dim_size(3);
    OP_REQUIRES(
        context,
        batch == out_backprop.dim_size(0) &&
            out_rows == out_backprop.dim_size(1) &&
            out_cols == out_backprop.dim_size(2) &&
            depth == out_backprop.dim_size(3),
        absl::InvalidArgumentError("out_backprop has incompatible size."));

    // The computed filter_backprop has the same dimensions as the filter:
    // [ batch, input_rows, input_cols, depth ]
    Tensor* filter_backprop = nullptr;
    OP_REQUIRES_OK(
        context, context->allocate_output(0, filter.shape(), &filter_backprop));

    // If there is nothing to compute, return.
    if (filter.shape().num_elements() == 0) {
      return;
    }

    functor::DilationBackpropFilter<Device, T>()(
        context->eigen_device<Device>(), input.tensor<T, 4>(),
        filter.tensor<T, 3>(), out_backprop.tensor<T, 4>(), stride_rows,
        stride_cols, rate_rows, rate_cols, pad_top, pad_left,
        filter_backprop->tensor<T, 3>());
  }

  std::vector<int32_t> strides_;
  std::vector<int32_t> rates_;
  Padding padding_;
};

// Partial specialization of DilationBackpropFilter functor for a CPUDevice.
namespace functor {
template <typename T>
struct DilationBackpropFilter<CPUDevice, T> {
  void operator()(const CPUDevice& d, typename TTypes<T, 4>::ConstTensor input,
                  typename TTypes<T, 3>::ConstTensor filter,
                  typename TTypes<T, 4>::ConstTensor out_backprop,
                  int stride_rows, int stride_cols, int rate_rows,
                  int rate_cols, int pad_top, int pad_left,
                  typename TTypes<T, 3>::Tensor filter_backprop) {
    const int64_t batch = input.dimension(0);
    const int64_t input_rows = input.dimension(1);
    const int64_t input_cols = input.dimension(2);
    const int64_t depth = input.dimension(3);

    const int64_t filter_rows = filter.dimension(0);
    const int64_t filter_cols = filter.dimension(1);

    const int64_t output_rows = out_backprop.dimension(1);
    const int64_t output_cols = out_backprop.dimension(2);

    // Initialize gradient with all zeros.
    filter_backprop.setZero();

    // This is a reference implementation, likely to be slow.
    // TODO(gpapan): Write multi-threaded implementation.
    // In the case of multiple argmax branches, we only back-propagate along the
    // last branch, i.e., the one with largest value of `h * filter_cols + w`,
    // similarly to the max-pooling backward routines.
    for (int64_t b = 0; b < batch; ++b) {
      for (int64_t h_out = 0; h_out < output_rows; ++h_out) {
        int64_t h_beg = h_out * stride_rows - pad_top;
        for (int64_t w_out = 0; w_out < output_cols; ++w_out) {
          int64_t w_beg = w_out * stride_cols - pad_left;
          for (int64_t d = 0; d < depth; ++d) {
            T cur_val = Eigen::NumTraits<T>::lowest();
            int64_t h_max = 0;
            int64_t w_max = 0;
            for (int64_t h = 0; h < filter_rows; ++h) {
              const int64_t h_in = h_beg + h * rate_rows;
              if (h_in >= 0 && h_in < input_rows) {
                for (int64_t w = 0; w < filter_cols; ++w) {
                  const int64_t w_in = w_beg + w * rate_cols;
                  if (w_in >= 0 && w_in < input_cols) {
                    const T val = input(b, h_in, w_in, d) + filter(h, w, d);
                    if (val > cur_val) {
                      cur_val = val;
                      h_max = h;
                      w_max = w;
                    }
                  }
                }
              }
            }
            if (h_max < filter_rows && w_max < filter_cols) {
              filter_backprop(h_max, w_max, d) +=
                  out_backprop(b, h_out, w_out, d);
            }
          }
        }
      }
    }
  }
};
}  // namespace functor

#define REGISTER(T)                                                 \
  REGISTER_KERNEL_BUILDER(                                          \
      Name("Dilation2D").Device(DEVICE_CPU).TypeConstraint<T>("T"), \
      DilationOp<CPUDevice, T>);                                    \
                                                                    \
  REGISTER_KERNEL_BUILDER(Name("Dilation2DBackpropInput")           \
                              .Device(DEVICE_CPU)                   \
                              .TypeConstraint<T>("T"),              \
                          DilationBackpropInputOp<CPUDevice, T>);   \
                                                                    \
  REGISTER_KERNEL_BUILDER(Name("Dilation2DBackpropFilter")          \
                              .Device(DEVICE_CPU)                   \
                              .TypeConstraint<T>("T"),              \
                          DilationBackpropFilterOp<CPUDevice, T>);

TF_CALL_REAL_NUMBER_TYPES(REGISTER);

#undef REGISTER

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM

#define REGISTER(T)                                                 \
  REGISTER_KERNEL_BUILDER(                                          \
      Name("Dilation2D").Device(DEVICE_GPU).TypeConstraint<T>("T"), \
      DilationOp<GPUDevice, T>);                                    \
                                                                    \
  REGISTER_KERNEL_BUILDER(Name("Dilation2DBackpropInput")           \
                              .Device(DEVICE_GPU)                   \
                              .TypeConstraint<T>("T"),              \
                          DilationBackpropInputOp<GPUDevice, T>);   \
                                                                    \
  REGISTER_KERNEL_BUILDER(Name("Dilation2DBackpropFilter")          \
                              .Device(DEVICE_GPU)                   \
                              .TypeConstraint<T>("T"),              \
                          DilationBackpropFilterOp<GPUDevice, T>);

TF_CALL_GPU_NUMBER_TYPES(REGISTER);

#undef REGISTER

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

}  // namespace tensorflow
