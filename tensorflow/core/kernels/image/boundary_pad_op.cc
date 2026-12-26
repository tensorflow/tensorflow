/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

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

// See docs in ../ops/array_ops.cc.

#define EIGEN_USE_THREADS

#include <cstdint>
#include <string>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "unsupported/Eigen/CXX11/Tensor"  // from @eigen_archive
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_types.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/kernels/image/boundary_pad_op.h"
#include "tensorflow/core/platform/types.h"

namespace tensorflow {

namespace {

absl::Status ParseBoundaryPadMode(OpKernelConstruction* context,
                                  BoundaryPadMode* mode) {
  std::string mode_str;
  TF_RETURN_IF_ERROR(context->GetAttr("mode", &mode_str));
  if (mode_str == "CIRCULAR") {
    *mode = BoundaryPadMode::kCircular;
  } else if (mode_str == "EDGE") {
    *mode = BoundaryPadMode::kEdge;
  } else {
    return absl::InvalidArgumentError(
        absl::StrCat("mode must be either CIRCULAR or EDGE, got ", mode_str));
  }
  return absl::OkStatus();
}

// Checks the padding amounts for one dimension of size `size` (the size of
// the unpadded tensor).
absl::Status ValidatePadding(BoundaryPadMode mode, int64_t before,
                             int64_t after, int64_t size) {
  if (before < 0 || after < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "paddings must be non-negative: ", before, ", ", after));
  }
  if (mode == BoundaryPadMode::kCircular) {
    if (before > size || after > size) {
      return absl::InvalidArgumentError(absl::StrCat(
          "paddings must be no greater than the dimension size in CIRCULAR "
          "mode: ",
          before, ", ", after, " greater than ", size));
    }
  } else if (size == 0 && (before > 0 || after > 0)) {
    return absl::InvalidArgumentError(
        "cannot pad an empty dimension in EDGE mode");
  }
  return absl::OkStatus();
}

}  // namespace

template <typename Device, typename T, typename Tpaddings>
class BoundaryPadOp : public OpKernel {
 public:
  explicit BoundaryPadOp(OpKernelConstruction* context) : OpKernel(context) {
    OP_REQUIRES_OK(context, ParseBoundaryPadMode(context, &mode_));
  }

  void Compute(OpKernelContext* context) override {
    const Tensor& in0 = context->input(0);
    const Tensor& in1 = context->input(1);
    const int dims = in0.dims();
    constexpr int kMinDims = 0;
    constexpr int kMaxDims = 5;
    OP_REQUIRES(
        context, kMinDims <= dims && dims <= kMaxDims,
        absl::UnimplementedError(absl::StrCat("inputs rank not in [", kMinDims,
                                              ",", kMaxDims, "]: ", dims)));
    OP_REQUIRES(context,
                TensorShapeUtils::IsMatrix(in1.shape()) && in1.dim_size(1) == 2,
                absl::InvalidArgumentError(
                    absl::StrCat("paddings must be a matrix with 2 columns: ",
                                 in1.shape().DebugString())));
    OP_REQUIRES(
        context, dims == in1.dim_size(0),
        absl::InvalidArgumentError(absl::StrCat(
            "The first dimension of paddings must be the rank of inputs",
            in1.shape().DebugString(), ", ", in0.shape().DebugString())));

    // Compute the shape of the output tensor, and allocate it.
    TensorShape output_shape;
    typename TTypes<Tpaddings>::ConstMatrix paddings = in1.matrix<Tpaddings>();
    for (int d = 0; d < dims; ++d) {
      const int64_t before = paddings(d, 0);  // Pad before existing elements.
      const int64_t after = paddings(d, 1);   // Pad after existing elements.
      OP_REQUIRES_OK(context,
                     ValidatePadding(mode_, before, after, in0.dim_size(d)));
      OP_REQUIRES_OK(context, output_shape.AddDimWithStatus(
                                  before + in0.dim_size(d) + after));
    }

    if (output_shape.num_elements() == in0.NumElements()) {
      // When num_elements == 0, shape may have changed.
      Tensor out;
      CHECK(out.CopyFrom(in0, output_shape));
      context->set_output(0, out);
      return;
    }

    Tensor* output = nullptr;
    OP_REQUIRES_OK(context, context->allocate_output(0, output_shape, &output));

#define BOUNDARY_PAD_CASE(i)                                     \
  case i: {                                                      \
    functor::BoundaryPad<Device, T, Tpaddings, i>()(             \
        context->eigen_device<Device>(), output->tensor<T, i>(), \
        in0.tensor<T, i>(), paddings, mode_);                    \
    break;                                                       \
  }

    // Invoke the dims-specific implementation.
    switch (dims) {
      BOUNDARY_PAD_CASE(1)
      BOUNDARY_PAD_CASE(2)
      BOUNDARY_PAD_CASE(3)
      BOUNDARY_PAD_CASE(4)
      BOUNDARY_PAD_CASE(5)
      default:
        OP_REQUIRES(context, false,
                    absl::InvalidArgumentError(absl::StrCat(
                        "Unsupported rank: ", in0.shape().DebugString())));
    }
#undef BOUNDARY_PAD_CASE
  }

 private:
  BoundaryPadMode mode_;
};

using CpuDevice = Eigen::ThreadPoolDevice;
using GpuDevice = Eigen::GpuDevice;

namespace functor {
// Forward declarations of the functor specializations defined in the sharded
// files.
#define DECLARE_CPU_SPEC(T, Tpaddings, i)                                 \
  template <>                                                             \
  void BoundaryPad<CpuDevice, T, Tpaddings, i>::operator()(               \
      const CpuDevice&, typename TTypes<T, i>::Tensor,                    \
      typename TTypes<T, i>::ConstTensor, TTypes<Tpaddings>::ConstMatrix, \
      BoundaryPadMode);                                                   \
  extern template struct BoundaryPad<CpuDevice, T, Tpaddings, i>;

#define DECLARE_CPU_SPECS(T)       \
  DECLARE_CPU_SPEC(T, int32, 1);   \
  DECLARE_CPU_SPEC(T, int32, 2);   \
  DECLARE_CPU_SPEC(T, int32, 3);   \
  DECLARE_CPU_SPEC(T, int32, 4);   \
  DECLARE_CPU_SPEC(T, int32, 5);   \
  DECLARE_CPU_SPEC(T, int64_t, 1); \
  DECLARE_CPU_SPEC(T, int64_t, 2); \
  DECLARE_CPU_SPEC(T, int64_t, 3); \
  DECLARE_CPU_SPEC(T, int64_t, 4); \
  DECLARE_CPU_SPEC(T, int64_t, 5);

TF_CALL_POD_TYPES(DECLARE_CPU_SPECS);
TF_CALL_QUANTIZED_TYPES(DECLARE_CPU_SPECS);
TF_CALL_tstring(DECLARE_CPU_SPECS);

#undef DECLARE_CPU_SPEC
#undef DECLARE_CPU_SPECS
}  // namespace functor

#define REGISTER_KERNEL(type)                                       \
  REGISTER_KERNEL_BUILDER(Name("BoundaryPad")                       \
                              .Device(DEVICE_CPU)                   \
                              .TypeConstraint<type>("T")            \
                              .TypeConstraint<int32>("Tpaddings")   \
                              .HostMemory("paddings"),              \
                          BoundaryPadOp<CpuDevice, type, int32>);   \
  REGISTER_KERNEL_BUILDER(Name("BoundaryPad")                       \
                              .Device(DEVICE_CPU)                   \
                              .TypeConstraint<type>("T")            \
                              .TypeConstraint<int64_t>("Tpaddings") \
                              .HostMemory("paddings"),              \
                          BoundaryPadOp<CpuDevice, type, int64>);

// Note that we do register for bool type, but not in the gradient op.
TF_CALL_POD_TYPES(REGISTER_KERNEL);
TF_CALL_QUANTIZED_TYPES(REGISTER_KERNEL);
TF_CALL_tstring(REGISTER_KERNEL);
#undef REGISTER_KERNEL

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM
namespace functor {
// Forward declarations of the functor specializations for GPU.
#define DECLARE_GPU_SPEC(T, Tpaddings, i)                                 \
  template <>                                                             \
  void BoundaryPad<GpuDevice, T, Tpaddings, i>::operator()(               \
      const GpuDevice&, typename TTypes<T, i>::Tensor,                    \
      typename TTypes<T, i>::ConstTensor, TTypes<Tpaddings>::ConstMatrix, \
      BoundaryPadMode);                                                   \
  extern template struct BoundaryPad<GpuDevice, T, Tpaddings, i>;

#define DECLARE_GPU_SPECS(T)       \
  DECLARE_GPU_SPEC(T, int32, 1);   \
  DECLARE_GPU_SPEC(T, int32, 2);   \
  DECLARE_GPU_SPEC(T, int32, 3);   \
  DECLARE_GPU_SPEC(T, int32, 4);   \
  DECLARE_GPU_SPEC(T, int32, 5);   \
  DECLARE_GPU_SPEC(T, int64_t, 1); \
  DECLARE_GPU_SPEC(T, int64_t, 2); \
  DECLARE_GPU_SPEC(T, int64_t, 3); \
  DECLARE_GPU_SPEC(T, int64_t, 4); \
  DECLARE_GPU_SPEC(T, int64_t, 5);

TF_CALL_GPU_NUMBER_TYPES(DECLARE_GPU_SPECS);
#undef DECLARE_GPU_SPECS
#undef DECLARE_GPU_SPEC
}  // namespace functor

// Registration of the GPU implementations.
#define REGISTER_GPU_KERNEL(T)                                      \
  REGISTER_KERNEL_BUILDER(Name("BoundaryPad")                       \
                              .Device(DEVICE_GPU)                   \
                              .TypeConstraint<T>("T")               \
                              .TypeConstraint<int32>("Tpaddings")   \
                              .HostMemory("paddings"),              \
                          BoundaryPadOp<GpuDevice, T, int32>);      \
  REGISTER_KERNEL_BUILDER(Name("BoundaryPad")                       \
                              .Device(DEVICE_GPU)                   \
                              .TypeConstraint<T>("T")               \
                              .TypeConstraint<int64_t>("Tpaddings") \
                              .HostMemory("paddings"),              \
                          BoundaryPadOp<GpuDevice, T, int64>);

TF_CALL_GPU_NUMBER_TYPES(REGISTER_GPU_KERNEL);
#undef REGISTER_GPU_KERNEL
#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

// Gradient op.
template <typename Device, typename T, typename Tpaddings>
class BoundaryPadGradOp : public OpKernel {
 public:
  explicit BoundaryPadGradOp(OpKernelConstruction* context)
      : OpKernel(context) {
    OP_REQUIRES_OK(context, ParseBoundaryPadMode(context, &mode_));
  }

  void Compute(OpKernelContext* context) override {
    const Tensor& in0 = context->input(0);
    const Tensor& in1 = context->input(1);
    const int dims = in0.dims();
    constexpr int kMinDims = 0;
    constexpr int kMaxDims = 5;
    OP_REQUIRES(
        context, kMinDims <= dims && dims <= kMaxDims,
        absl::UnimplementedError(absl::StrCat("inputs rank not in [", kMinDims,
                                              ",", kMaxDims, "]: ", dims)));
    OP_REQUIRES(context,
                TensorShapeUtils::IsMatrix(in1.shape()) && in1.dim_size(1) == 2,
                absl::InvalidArgumentError(
                    absl::StrCat("paddings must be a matrix with 2 columns: ",
                                 in1.shape().DebugString())));
    OP_REQUIRES(
        context, dims == in1.dim_size(0),
        absl::InvalidArgumentError(absl::StrCat(
            "The first dimension of paddings must be the rank of inputs",
            in1.shape().DebugString(), " ", in0.shape().DebugString())));

    // Compute the shape of the output tensor, and allocate it.
    TensorShape output_shape;
    typename TTypes<Tpaddings>::ConstMatrix paddings = in1.matrix<Tpaddings>();
    for (int d = 0; d < dims; ++d) {
      const int64_t before = paddings(d, 0);  // Pad before existing elements.
      const int64_t after = paddings(d, 1);   // Pad after existing elements.
      OP_REQUIRES(context, before >= 0 && after >= 0,
                  absl::InvalidArgumentError(absl::StrCat(
                      "Paddings must be non-negative: ", before, ", ", after)));

      const int64_t in_size = in0.dim_size(d);
      OP_REQUIRES(context, before <= in_size - after,
                  absl::InvalidArgumentError(absl::StrCat(
                      "Total paddings must be no greater than the input "
                      "dimension size: ",
                      before, " + ", after, " greater than ", in_size)));

      const int64_t out_size = in_size - before - after;
      OP_REQUIRES_OK(context, ValidatePadding(mode_, before, after, out_size));
      OP_REQUIRES_OK(context, output_shape.AddDimWithStatus(out_size));
    }

    if (output_shape == in0.shape()) {
      context->set_output(0, in0);
      return;
    }

    Tensor scratch;
    OP_REQUIRES_OK(context, context->allocate_temp(DataTypeToEnum<T>::value,
                                                   in0.shape(), &scratch));

    Tensor* output = nullptr;
    OP_REQUIRES_OK(context, context->allocate_output(0, output_shape, &output));

    if (output_shape.num_elements() == 0) {
      return;
    }

#define BOUNDARY_PAD_GRAD_CASE(k)                                     \
  case k: {                                                           \
    functor::BoundaryPadGrad<Device, T, Tpaddings, k>()(              \
        context->eigen_device<Device>(), output->tensor<T, k>(),      \
        in0.tensor<T, k>(), paddings, mode_, scratch.tensor<T, k>()); \
    break;                                                            \
  }

    // Invoke the dims-specific implementation.
    switch (dims) {
      BOUNDARY_PAD_GRAD_CASE(1);
      BOUNDARY_PAD_GRAD_CASE(2);
      BOUNDARY_PAD_GRAD_CASE(3);
      BOUNDARY_PAD_GRAD_CASE(4);
      BOUNDARY_PAD_GRAD_CASE(5);
      default:
        OP_REQUIRES(context, false,
                    absl::InvalidArgumentError(absl::StrCat(
                        "Unsupported rank: ", in0.shape().DebugString())));
    }
#undef BOUNDARY_PAD_GRAD_CASE
  }

 private:
  BoundaryPadMode mode_;
};

namespace functor {
// Forward declarations of the functor specializations defined in the sharded
// files.
#define DECLARE_CPU_SPEC(T, Tpaddings, k)                                 \
  template <>                                                             \
  void BoundaryPadGrad<CpuDevice, T, Tpaddings, k>::operator()(           \
      const CpuDevice&, typename TTypes<T, k>::Tensor,                    \
      typename TTypes<T, k>::ConstTensor, TTypes<Tpaddings>::ConstMatrix, \
      BoundaryPadMode, typename TTypes<T, k>::Tensor);                    \
  extern template struct BoundaryPadGrad<CpuDevice, T, Tpaddings, k>;

#define DECLARE_CPU_SPECS(T)       \
  DECLARE_CPU_SPEC(T, int32, 1);   \
  DECLARE_CPU_SPEC(T, int32, 2);   \
  DECLARE_CPU_SPEC(T, int32, 3);   \
  DECLARE_CPU_SPEC(T, int32, 4);   \
  DECLARE_CPU_SPEC(T, int32, 5);   \
  DECLARE_CPU_SPEC(T, int64_t, 1); \
  DECLARE_CPU_SPEC(T, int64_t, 2); \
  DECLARE_CPU_SPEC(T, int64_t, 3); \
  DECLARE_CPU_SPEC(T, int64_t, 4); \
  DECLARE_CPU_SPEC(T, int64_t, 5);

TF_CALL_NUMBER_TYPES(DECLARE_CPU_SPECS);
#undef DECLARE_CPU_SPECS
#undef DECLARE_CPU_SPEC
}  // namespace functor

#define REGISTER_KERNEL(type)                                         \
  REGISTER_KERNEL_BUILDER(Name("BoundaryPadGrad")                     \
                              .Device(DEVICE_CPU)                     \
                              .TypeConstraint<type>("T")              \
                              .TypeConstraint<int32>("Tpaddings")     \
                              .HostMemory("paddings"),                \
                          BoundaryPadGradOp<CpuDevice, type, int32>); \
  REGISTER_KERNEL_BUILDER(Name("BoundaryPadGrad")                     \
                              .Device(DEVICE_CPU)                     \
                              .TypeConstraint<type>("T")              \
                              .TypeConstraint<int64_t>("Tpaddings")   \
                              .HostMemory("paddings"),                \
                          BoundaryPadGradOp<CpuDevice, type, int64>);

TF_CALL_NUMBER_TYPES(REGISTER_KERNEL);
#undef REGISTER_KERNEL

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM
namespace functor {
// Forward declarations of the functor specializations for GPU.
#define DECLARE_GPU_SPEC(T, Tpaddings, k)                                 \
  template <>                                                             \
  void BoundaryPadGrad<GpuDevice, T, Tpaddings, k>::operator()(           \
      const GpuDevice&, typename TTypes<T, k>::Tensor,                    \
      typename TTypes<T, k>::ConstTensor, TTypes<Tpaddings>::ConstMatrix, \
      BoundaryPadMode, typename TTypes<T, k>::Tensor);                    \
  extern template struct BoundaryPadGrad<GpuDevice, T, Tpaddings, k>;

#define DECLARE_GPU_SPECS(T)       \
  DECLARE_GPU_SPEC(T, int32, 1);   \
  DECLARE_GPU_SPEC(T, int32, 2);   \
  DECLARE_GPU_SPEC(T, int32, 3);   \
  DECLARE_GPU_SPEC(T, int32, 4);   \
  DECLARE_GPU_SPEC(T, int32, 5);   \
  DECLARE_GPU_SPEC(T, int64_t, 1); \
  DECLARE_GPU_SPEC(T, int64_t, 2); \
  DECLARE_GPU_SPEC(T, int64_t, 3); \
  DECLARE_GPU_SPEC(T, int64_t, 4); \
  DECLARE_GPU_SPEC(T, int64_t, 5);

TF_CALL_GPU_NUMBER_TYPES(DECLARE_GPU_SPECS);
#undef DECLARE_GPU_SPECS
#undef DECLARE_GPU_SPEC
}  // namespace functor

// Registration of the GPU implementations.
#define REGISTER_GPU_KERNEL(T)                                      \
  REGISTER_KERNEL_BUILDER(Name("BoundaryPadGrad")                   \
                              .Device(DEVICE_GPU)                   \
                              .TypeConstraint<T>("T")               \
                              .TypeConstraint<int32>("Tpaddings")   \
                              .HostMemory("paddings"),              \
                          BoundaryPadGradOp<GpuDevice, T, int32>);  \
  REGISTER_KERNEL_BUILDER(Name("BoundaryPadGrad")                   \
                              .Device(DEVICE_GPU)                   \
                              .TypeConstraint<T>("T")               \
                              .TypeConstraint<int64_t>("Tpaddings") \
                              .HostMemory("paddings"),              \
                          BoundaryPadGradOp<GpuDevice, T, int64>);

TF_CALL_GPU_NUMBER_TYPES(REGISTER_GPU_KERNEL);
#undef REGISTER_GPU_KERNEL
#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

}  // namespace tensorflow
