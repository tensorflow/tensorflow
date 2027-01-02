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

// See docs in ../ops/array_ops.cc.

#define EIGEN_USE_THREADS

#include "tensorflow/core/kernels/spacetodepth_op.h"

#include <limits>
#include <memory>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "unsupported/Eigen/CXX11/Tensor"  // from @eigen_archive
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_types.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/platform/types.h"
#include "tensorflow/core/util/tensor_format.h"

namespace tensorflow {

namespace {
template <typename T>
struct RawType {
  using type = T;
};

template <>
struct RawType<qint8> {
  // spacetodepth_op_gpu.cu.cc does not instantiate SpaceToDepthOpFunctor for
  // int8, so we map qint8 to uint8. Instantiating int8 could slow down
  // compilation and the code generated is almost the same as for uint8.
  using type = uint8_t;
};
}  // namespace

typedef Eigen::ThreadPoolDevice CPUDevice;
typedef Eigen::GpuDevice GPUDevice;

template <typename Device, typename T>
class SpaceToDepthOp : public OpKernel {
 public:
  explicit SpaceToDepthOp(OpKernelConstruction* context) : OpKernel(context) {
    std::string data_format_str;
    OP_REQUIRES_OK(context, context->GetAttr("data_format", &data_format_str));
    OP_REQUIRES(context, FormatFromString(data_format_str, &data_format_),
                absl::InvalidArgumentError("Invalid data format"));

    OP_REQUIRES_OK(context, context->GetAttr("block_size", &block_size_));
    // There is no upper bound on block_size_ here. Compute() checks that the
    // output depth fits in int.
    OP_REQUIRES(context, block_size_ > 1,
                absl::InvalidArgumentError(absl::StrCat(
                    "Block size should be > 1, but was: ", block_size_)));

    if (std::is_same<Device, CPUDevice>::value) {
      OP_REQUIRES(context, data_format_ == FORMAT_NHWC,
                  absl::InvalidArgumentError(absl::StrCat(
                      "Only NHWC data_format supported on CPU. Got ",
                      data_format_str)));
    }
  }

  void Compute(OpKernelContext* context) override {
    const Tensor& input = context->input(0);
    const int dims = input.dims();

    const bool is_int8x4 = (data_format_ == FORMAT_NCHW_VECT_C);
    const int vect = is_int8x4 ? 4 : 1;
    if (is_int8x4) {
      OP_REQUIRES(context, dims == 5,
                  absl::InvalidArgumentError(absl::StrCat(
                      "Input rank should be 5 instead of ", dims)));
    } else {
      OP_REQUIRES(context, dims == 4,
                  absl::InvalidArgumentError(absl::StrCat(
                      "Input rank should be 4 instead of ", dims)));
    }

    constexpr int kNumSpatialDims = 2;
    const int64_t batch_size64 =
        input.dim_size(GetTensorDimIndex<kNumSpatialDims>(data_format_, 'N'));
    const int64_t height64 =
        input.dim_size(GetTensorDimIndex<kNumSpatialDims>(data_format_, 'H'));
    const int64_t width64 =
        input.dim_size(GetTensorDimIndex<kNumSpatialDims>(data_format_, 'W'));
    const int64_t channels64 =
        input.dim_size(GetTensorDimIndex<kNumSpatialDims>(data_format_, 'C'));

    // The functors compute their indices in int, so every input dimension must
    // fit in int. The check runs on the int64 sizes, before they are narrowed.
    constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
    OP_REQUIRES(context,
                batch_size64 <= kMaxInt && height64 <= kMaxInt &&
                    width64 <= kMaxInt && channels64 <= kMaxInt,
                absl::InvalidArgumentError(absl::StrCat(
                    "Input dimensions should be <= ", kMaxInt,
                    " but got shape ", input.shape().DebugString())));
    const int batch_size = static_cast<int>(batch_size64);
    const int height = static_cast<int>(height64);
    const int width = static_cast<int>(width64);

    // channels64 is at most INT_MAX here, so channels64 * vect fits in int64.
    const int64_t input_depth64 = channels64 * vect;
    OP_REQUIRES(context, input_depth64 <= kMaxInt,
                absl::InvalidArgumentError(
                    absl::StrCat("Input depth should be <= ", kMaxInt,
                                 " but was: ", input_depth64)));

    // Both width and height must be divisible by block_size.
    OP_REQUIRES(context,
                (width % block_size_) == 0 && (height % block_size_) == 0,
                absl::InvalidArgumentError(absl::StrCat(
                    "Image width ", width, " and height ", height,
                    " should be divisible by block_size: ", block_size_)));

    // The 'spatial' block of size block_size_ X block_size_ will be moved
    // to depth, so the output depth is input_depth64 * block_size_^2. The
    // block area is computed in int64 as block_sq. The check is written as a
    // division so that it cannot overflow, and the product is formed only
    // after the check passes. The output depth is checked against INT_MAX
    // before it is narrowed to int, because the functors compute their indices
    // in int.
    const int64_t block_sq = static_cast<int64_t>(block_size_) * block_size_;
    OP_REQUIRES(context,
                input_depth64 == 0 || block_sq <= kMaxInt / input_depth64,
                absl::InvalidArgumentError(absl::StrCat(
                    "Output depth should be <= ", kMaxInt, " for input depth ",
                    input_depth64, " and block_size ", block_size_)));
    const int64_t output_depth64 = input_depth64 * block_sq;
    const int output_depth = static_cast<int>(output_depth64);
    const int output_width = width / block_size_;
    const int output_height = height / block_size_;

    // Allocate output tensor.
    Tensor* outputs_tensor = nullptr;
    TensorShape outputs_tensor_shape;
    OP_REQUIRES_OK(context,
                   ShapeFromFormatWithStatus(
                       data_format_, batch_size, output_height, output_width,
                       output_depth, &outputs_tensor_shape));
    OP_REQUIRES_OK(context, context->allocate_output(0, outputs_tensor_shape,
                                                     &outputs_tensor));

    if (std::is_same<Device, GPUDevice>::value) {
      using RT = typename RawType<T>::type;
      if (data_format_ == FORMAT_NCHW_VECT_C) {
        // NCHW_VECT_C with 4 x qint8 can be treated as NCHW int32.
        auto Tinput_v = input.template reinterpret_last_dimension<int32_t, 4>();
        auto Toutput_v =
            outputs_tensor->reinterpret_last_dimension<int32_t, 4>();
        functor::SpaceToDepthOpFunctor<Device, int32_t, FORMAT_NCHW> functor;
        OP_REQUIRES_OK(context, functor(context->eigen_device<Device>(),
                                        Tinput_v, block_size_, Toutput_v));
      } else if (data_format_ == FORMAT_NCHW) {
        CHECK((std::is_same<T, RT>::value));
        functor::SpaceToDepthOpFunctor<Device, RT, FORMAT_NCHW> functor;
        OP_REQUIRES_OK(context, functor(context->eigen_device<Device>(),
                                        input.tensor<RT, 4>(), block_size_,
                                        outputs_tensor->tensor<RT, 4>()));
      } else {
        CHECK((std::is_same<T, RT>::value));
        functor::SpaceToDepthOpFunctor<Device, RT, FORMAT_NHWC> functor;
        OP_REQUIRES_OK(context, functor(context->eigen_device<Device>(),
                                        input.tensor<RT, 4>(), block_size_,
                                        outputs_tensor->tensor<RT, 4>()));
      }
    } else {
      // NOTE: Assumes data_format_ == FORMAT_NHWC here, since we have rejected
      // (CPU && data_format_ != FORMAT_NHWC) in the constructor.
      functor::SpaceToDepthOpFunctor<Device, T, FORMAT_NHWC> functor;
      OP_REQUIRES_OK(context, functor(context->eigen_device<Device>(),
                                      input.tensor<T, 4>(), block_size_,
                                      outputs_tensor->tensor<T, 4>()));
    }
  };

 private:
  int block_size_;
  TensorFormat data_format_;
};

// Partial specialization of SpaceToDepthOpFunctor for a CPUDevice.
namespace functor {
template <typename T>
struct SpaceToDepthOpFunctor<CPUDevice, T, FORMAT_NHWC> {
  absl::Status operator()(const CPUDevice& d,
                          typename TTypes<T, 4>::ConstTensor input,
                          int block_size,
                          typename TTypes<T, 4>::Tensor output) {
    const int batch_size = output.dimension(0);
    const int input_height = input.dimension(1);
    const int input_width = input.dimension(2);
    const int input_depth = input.dimension(3);

    // A zero-channel input has no elements, so there is nothing to copy. This
    // return comes before the offset arithmetic below, so that arithmetic is
    // not evaluated for such inputs.
    if (input_depth == 0) {
      return absl::OkStatus();
    }

    for (int b = 0; b < batch_size; ++b) {
      for (int h = 0; h < input_height; ++h) {
        const int out_h = h / block_size;
        const int offset_h = (h % block_size);
        for (int w = 0; w < input_width; ++w) {
          const int out_w = w / block_size;
          const int offset_w = (w % block_size);
          const int offset_d = (offset_h * block_size + offset_w) * input_depth;
          for (int d = 0; d < input_depth; ++d) {
            const int out_d = d + offset_d;
            output(b, out_h, out_w, out_d) = input(b, h, w, d);
          }
        }
      }
    }
    return absl::OkStatus();
  }
};
}  // namespace functor

#define REGISTER(type)                                                \
  REGISTER_KERNEL_BUILDER(Name("SpaceToDepth")                        \
                              .Device(DEVICE_CPU)                     \
                              .TypeConstraint<type>("T")              \
                              .AttrConstraint("data_format", "NHWC"), \
                          SpaceToDepthOp<CPUDevice, type>);

TF_CALL_ALL_TYPES(REGISTER);
TF_CALL_qint8(REGISTER);
#undef REGISTER

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM
REGISTER_KERNEL_BUILDER(
    Name("SpaceToDepth").Device(DEVICE_GPU).TypeConstraint<float>("T"),
    SpaceToDepthOp<GPUDevice, float>);
REGISTER_KERNEL_BUILDER(
    Name("SpaceToDepth").Device(DEVICE_GPU).TypeConstraint<Eigen::half>("T"),
    SpaceToDepthOp<GPUDevice, Eigen::half>);
REGISTER_KERNEL_BUILDER(Name("SpaceToDepth")
                            .Device(DEVICE_GPU)
                            .TypeConstraint<Eigen::bfloat16>("T"),
                        SpaceToDepthOp<GPUDevice, Eigen::bfloat16>);
REGISTER_KERNEL_BUILDER(
    Name("SpaceToDepth").Device(DEVICE_GPU).TypeConstraint<qint8>("T"),
    SpaceToDepthOp<GPUDevice, qint8>);
REGISTER_KERNEL_BUILDER(
    Name("SpaceToDepth").Device(DEVICE_GPU).TypeConstraint<uint8_t>("T"),
    SpaceToDepthOp<GPUDevice, uint8_t>);
#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

}  // end namespace tensorflow
