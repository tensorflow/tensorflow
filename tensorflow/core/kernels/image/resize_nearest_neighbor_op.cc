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

#include "tensorflow/core/kernels/image/resize_nearest_neighbor_op.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <type_traits>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "unsupported/Eigen/CXX11/Tensor"  // from @eigen_archive
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_types.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/kernels/fill_functor.h"
#include "tensorflow/core/util/determinism.h"
#include "tensorflow/core/util/image_resizer_state.h"

namespace tensorflow {

typedef Eigen::ThreadPoolDevice CPUDevice;
typedef Eigen::GpuDevice GPUDevice;

template <typename Device, typename T>
class ResizeNearestNeighborOp : public OpKernel {
 public:
  explicit ResizeNearestNeighborOp(OpKernelConstruction* context)
      : OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("align_corners", &align_corners_));
    OP_REQUIRES_OK(
        context, context->GetAttr("half_pixel_centers", &half_pixel_centers_));
  }

  void Compute(OpKernelContext* context) override {
    ImageResizerState st(align_corners_, half_pixel_centers_,
                         /*allow_empty=*/true);
    st.ValidateAndCreateOutput(context);

    if (!context->status().ok()) return;

    OP_REQUIRES(
        context, st.in_height < (1 << 24) && st.in_width < (1 << 24),
        absl::InvalidArgumentError("nearest neighbor requires max height "
                                   "& width of 2^24"));

    // Return if the output is empty.
    if (st.output->NumElements() == 0) return;

    typename TTypes<T, 4>::ConstTensor input_data(
        context->input(0).tensor<T, 4>());
    typename TTypes<T, 4>::Tensor output_data(st.output->tensor<T, 4>());

    bool status;
    if (half_pixel_centers_) {
      if (align_corners_) {
        status = functor::ResizeNearestNeighbor<Device, T,
                                                /*half_pixe_centers=*/true,
                                                /*align_corners=*/true>()(
            context->eigen_device<Device>(), input_data, st.height_scale,
            st.width_scale, output_data);
      } else {
        status = functor::ResizeNearestNeighbor<Device, T,
                                                /*half_pixe_centers=*/true,
                                                /*align_corners=*/false>()(
            context->eigen_device<Device>(), input_data, st.height_scale,
            st.width_scale, output_data);
      }
    } else {
      if (align_corners_) {
        status = functor::ResizeNearestNeighbor<Device, T,
                                                /*half_pixe_centers=*/false,
                                                /*align_corners=*/true>()(
            context->eigen_device<Device>(), input_data, st.height_scale,
            st.width_scale, output_data);
      } else {
        status = functor::ResizeNearestNeighbor<Device, T,
                                                /*half_pixe_centers=*/false,
                                                /*align_corners=*/false>()(
            context->eigen_device<Device>(), input_data, st.height_scale,
            st.width_scale, output_data);
      }
    }
    if (!status) {
      context->SetStatus(
          absl::InternalError("Failed launching ResizeNearestNeighbor"));
    }
  }

 private:
  bool align_corners_;
  bool half_pixel_centers_;
};

// Helper struct to convert a bool to the correct scaler type.
template <bool half_pixel_centers>
struct BoolToScaler {};

struct HalfPixelScalerForNN {
  float operator()(const int x, const float scale) const {
    // All of the nearest neighbor code below immediately follows a call to this
    // function with a std::floor(), so instead of subtracting the 0.5 as we
    // do in HalfPixelScale, we leave it as is, as the std::floor does the
    // correct thing.
    return (static_cast<float>(x) + 0.5f) * scale;
  }
};

template <>
struct BoolToScaler<true> {
  typedef HalfPixelScalerForNN Scaler;
};

template <>
struct BoolToScaler<false> {
  typedef LegacyScaler Scaler;
};

// Partial specialization of ResizeNearestNeighbor functor for a CPUDevice.
namespace functor {
namespace {

inline Eigen::Index ComputeNearestIndex(Eigen::Index i, float scale,
                                        Eigen::Index in_size,
                                        bool half_pixel_centers,
                                        bool align_corners) {
  const float scaled = half_pixel_centers
                           ? (static_cast<float>(i) + 0.5f) * scale
                           : static_cast<float>(i) * scale;
  Eigen::Index idx =
      std::min(align_corners ? static_cast<Eigen::Index>(std::roundf(scaled))
                             : static_cast<Eigen::Index>(std::floorf(scaled)),
               in_size - 1);
  if (half_pixel_centers) {
    idx = std::max(Eigen::Index{0}, idx);
  }
  return idx;
}

// Precomputes horizontal source byte offsets when reused across multiple rows.
// Output width can reach INT32_MAX, so small widths stay on the stack, medium
// widths use TensorFlow's temp allocator, and extreme widths or single-row
// outputs skip allocation and compute indices inline.
class HorizontalOffsetsBuffer {
 public:
  static constexpr Eigen::Index kStackCap = 1024;
  static constexpr Eigen::Index kMaxAllocWidth = 65536;

  HorizontalOffsetsBuffer(const CPUDevice& d, Eigen::Index total_rows,
                          Eigen::Index out_width, Eigen::Index in_width,
                          float width_scale, Eigen::Index pixel_bytes,
                          bool half_pixel_centers, bool align_corners)
      : device_(d) {
    if (total_rows <= 1 || out_width > kMaxAllocWidth) {
      return;
    }
    if (out_width <= kStackCap) {
      data_ = stack_buf_;
    } else {
      heap_buf_ = static_cast<Eigen::Index*>(device_.allocate_temp(
          static_cast<size_t>(out_width) * sizeof(Eigen::Index)));
      if (heap_buf_ == nullptr) return;
      data_ = heap_buf_;
    }
    for (Eigen::Index x = 0; x < out_width; ++x) {
      data_[x] = ComputeNearestIndex(x, width_scale, in_width,
                                     half_pixel_centers, align_corners) *
                 pixel_bytes;
    }
  }

  ~HorizontalOffsetsBuffer() {
    if (heap_buf_ != nullptr) {
      device_.deallocate_temp(heap_buf_);
    }
  }

  HorizontalOffsetsBuffer(const HorizontalOffsetsBuffer&) = delete;
  HorizontalOffsetsBuffer& operator=(const HorizontalOffsetsBuffer&) = delete;

  const Eigen::Index* data() const { return data_; }

 private:
  const CPUDevice& device_;
  Eigen::Index stack_buf_[kStackCap];
  Eigen::Index* heap_buf_ = nullptr;
  Eigen::Index* data_ = nullptr;
};

// Read-only parameters packed into a small stack struct so the parallelFor
// lambda captures only a single pointer (fitting in std::function's small
// buffer) and can hoist fields into locals free of aliasing.
struct ResizeRowParams {
  const char* input_base;
  char* output_base;
  const Eigen::Index* x_offsets;
  Eigen::Index in_height;
  Eigen::Index in_width;
  Eigen::Index out_height;
  Eigen::Index out_width;
  Eigen::Index in_row_bytes;
  Eigen::Index in_batch_bytes;
  Eigen::Index out_row_bytes;
  Eigen::Index pixel_bytes;
  float height_scale;
  float width_scale;
  bool half_pixel_centers;
  bool align_corners;
};

template <size_t kElemBytes, Eigen::Index kFixedC>
void ResizeNearestNeighborRows(const ResizeRowParams& p, Eigen::Index start_row,
                               Eigen::Index end_row) {
  const char* const input_base = p.input_base;
  char* const output_base = p.output_base;
  const Eigen::Index* const x_offsets = p.x_offsets;
  const Eigen::Index in_height = p.in_height;
  const Eigen::Index in_width = p.in_width;
  const Eigen::Index out_height = p.out_height;
  const Eigen::Index out_width = p.out_width;
  const Eigen::Index in_row_bytes = p.in_row_bytes;
  const Eigen::Index in_batch_bytes = p.in_batch_bytes;
  const Eigen::Index out_row_bytes = p.out_row_bytes;
  const Eigen::Index copy_bytes =
      (kFixedC > 0) ? (kFixedC * static_cast<Eigen::Index>(kElemBytes))
                    : p.pixel_bytes;
  const float height_scale = p.height_scale;
  const float width_scale = p.width_scale;
  const bool half_pixel_centers = p.half_pixel_centers;
  const bool align_corners = p.align_corners;

  Eigen::Index b = start_row / out_height;
  Eigen::Index y = start_row % out_height;
  for (Eigen::Index row = start_row; row < end_row; ++row) {
    const Eigen::Index in_y = ComputeNearestIndex(
        y, height_scale, in_height, half_pixel_centers, align_corners);
    const char* const in_row =
        input_base + b * in_batch_bytes + in_y * in_row_bytes;
    char* const out_row = output_base + row * out_row_bytes;
    if (x_offsets != nullptr) {
      for (Eigen::Index x = 0; x < out_width; ++x) {
        std::memcpy(out_row + x * copy_bytes, in_row + x_offsets[x],
                    static_cast<size_t>(copy_bytes));
      }
    } else {
      for (Eigen::Index x = 0; x < out_width; ++x) {
        const Eigen::Index in_x = ComputeNearestIndex(
            x, width_scale, in_width, half_pixel_centers, align_corners);
        std::memcpy(out_row + x * copy_bytes, in_row + in_x * copy_bytes,
                    static_cast<size_t>(copy_bytes));
      }
    }
    if (++y == out_height) {
      y = 0;
      ++b;
    }
  }
}

// Nearest-neighbor only copies raw pixels, so hoisting the resize out of the
// (T, half_pixel_centers, align_corners) functor and dispatching by element
// byte size (1, 2, 4, 8) cuts 192 template instantiations down to 16 and keeps
// mobile binary size small.
template <size_t kElemBytes>
void ResizeNearestNeighborCpu(const CPUDevice& d, const char* input_base,
                              Eigen::Index batch_size, Eigen::Index in_height,
                              Eigen::Index in_width, Eigen::Index channels,
                              float height_scale, float width_scale,
                              Eigen::Index out_height, Eigen::Index out_width,
                              bool half_pixel_centers, bool align_corners,
                              char* output_base) {
  const Eigen::Index pixel_bytes =
      channels * static_cast<Eigen::Index>(kElemBytes);
  const Eigen::Index in_row_bytes = in_width * pixel_bytes;
  const Eigen::Index in_batch_bytes = in_height * in_row_bytes;
  const Eigen::Index out_row_bytes = out_width * pixel_bytes;
  const Eigen::Index total_rows = batch_size * out_height;

  HorizontalOffsetsBuffer x_offsets_buf(d, total_rows, out_width, in_width,
                                        width_scale, pixel_bytes,
                                        half_pixel_centers, align_corners);

  const ResizeRowParams params{
      input_base,    output_base,        x_offsets_buf.data(),
      in_height,     in_width,           out_height,
      out_width,     in_row_bytes,       in_batch_bytes,
      out_row_bytes, pixel_bytes,        height_scale,
      width_scale,   half_pixel_centers, align_corners};

  // When downscaling, output pixels sample strided positions in the input row
  // and can touch a separate 64-byte cache line per pixel. Estimate input read
  // bytes from the strided cache-line footprint (capped at the full input row)
  // so parallelFor splits large downscales across threads.
  const double est_in_row_bytes =
      std::min(static_cast<double>(in_row_bytes),
               static_cast<double>(out_width) *
                   std::max(64.0, static_cast<double>(pixel_bytes)));
  const Eigen::TensorOpCost row_cost(est_in_row_bytes,
                                     static_cast<double>(out_row_bytes),
                                     static_cast<double>(out_width));

  // parallelFor otherwise fans out across all host threads even after memory
  // bandwidth saturates; cap at 12 shards to avoid burning CPU on many-core
  // hosts.
  constexpr Eigen::Index kMaxShards = 12;
  const Eigen::Index min_block_size =
      (total_rows + kMaxShards - 1) / kMaxShards;
  auto block_align = [min_block_size](Eigen::Index block_size) {
    return std::max(block_size, min_block_size);
  };

  // Specializing common channel counts (1, 3, 4) lets the compiler turn
  // std::memcpy into a single fixed-size load/store per pixel.
  auto parallel_resize = [&](auto ch_tag) {
    constexpr Eigen::Index kFixedC = decltype(ch_tag)::value;
    auto resize_rows = [&params](Eigen::Index start_row, Eigen::Index end_row) {
      ResizeNearestNeighborRows<kElemBytes, kFixedC>(params, start_row,
                                                     end_row);
    };
    d.parallelFor(total_rows, row_cost, block_align, resize_rows);
  };

  switch (channels) {
    case 1:
      parallel_resize(std::integral_constant<Eigen::Index, 1>{});
      break;
    case 3:
      parallel_resize(std::integral_constant<Eigen::Index, 3>{});
      break;
    case 4:
      parallel_resize(std::integral_constant<Eigen::Index, 4>{});
      break;
    default:
      parallel_resize(std::integral_constant<Eigen::Index, -1>{});
      break;
  }
}

}  // namespace

template <typename T, bool half_pixel_centers, bool align_corners>
struct ResizeNearestNeighbor<CPUDevice, T, half_pixel_centers, align_corners> {
  bool operator()(const CPUDevice& d, typename TTypes<T, 4>::ConstTensor input,
                  const float height_scale, const float width_scale,
                  typename TTypes<T, 4>::Tensor output) {
    static_assert(std::is_trivially_copyable_v<T>);
    static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 ||
                  sizeof(T) == 8);
    ResizeNearestNeighborCpu<sizeof(T)>(
        d, reinterpret_cast<const char*>(input.data()), input.dimension(0),
        input.dimension(1), input.dimension(2), input.dimension(3),
        height_scale, width_scale, output.dimension(1), output.dimension(2),
        half_pixel_centers, align_corners,
        reinterpret_cast<char*>(output.data()));
    return true;
  }
};
}  // namespace functor

template <typename Device, typename T>
class ResizeNearestNeighborOpGrad : public OpKernel {
 public:
  explicit ResizeNearestNeighborOpGrad(OpKernelConstruction* context)
      : OpKernel(context) {
    OP_REQUIRES_OK(context, context->GetAttr("align_corners", &align_corners_));
    OP_REQUIRES_OK(
        context, context->GetAttr("half_pixel_centers", &half_pixel_centers_));
  }

  void Compute(OpKernelContext* context) override {
    // Grab and validate the input:
    const Tensor& input = context->input(0);
    OP_REQUIRES(
        context, input.dims() == 4,
        absl::InvalidArgumentError(absl::StrCat("input must be 4-dimensional",
                                                input.shape().DebugString())));

    // Grab and validate the output shape:
    const Tensor& shape_t = context->input(1);
    OP_REQUIRES(
        context, shape_t.dims() == 1,
        absl::InvalidArgumentError(absl::StrCat(
            "shape_t must be 1-dimensional", shape_t.shape().DebugString())));
    OP_REQUIRES(
        context, shape_t.NumElements() == 2,
        absl::InvalidArgumentError(absl::StrCat(
            "shape_t must have two elements", shape_t.shape().DebugString())));

    auto sizes = shape_t.vec<int32_t>();
    OP_REQUIRES(
        context, sizes(0) >= 0 && sizes(1) >= 0,
        absl::InvalidArgumentError("shape_t's elements must be non-negative"));
    // An empty original image cannot have a non-empty forward resize.
    OP_REQUIRES(context,
                input.NumElements() == 0 || (sizes(0) > 0 && sizes(1) > 0),
                absl::InvalidArgumentError(
                    "shape_t's elements must be positive for non-empty grads"));

    if (std::is_same_v<Device, GPUDevice>) {
      OP_REQUIRES(
          context, !OpDeterminismRequired(),
          absl::UnimplementedError(
              "A deterministic GPU implementation of ResizeNearestNeighborGrad"
              " is not currently available."));
    }

    const int64_t batch_size = input.dim_size(0);
    const int64_t in_height = input.dim_size(1);
    const int64_t in_width = input.dim_size(2);
    const int64_t channels = input.dim_size(3);

    const int64_t out_height = sizes(0);
    const int64_t out_width = sizes(1);

    Tensor* output = nullptr;
    TensorShape shape;
    OP_REQUIRES_OK(context,
                   TensorShape::BuildTensorShape(
                       {batch_size, out_height, out_width, channels}, &shape));
    OP_REQUIRES_OK(context, context->allocate_output(0, shape, &output));

    // Return if the output is empty.
    if (output->NumElements() == 0) return;

    if (input.NumElements() == 0) {
      functor::SetZeroFunctor<Device, T>()(context->eigen_device<Device>(),
                                           output->flat<T>());
      return;
    }
    typename TTypes<T, 4>::ConstTensor input_data(input.tensor<T, 4>());
    typename TTypes<T, 4>::Tensor output_data(output->tensor<T, 4>());

    const float height_scale =
        CalculateResizeScale(out_height, in_height, align_corners_);
    const float width_scale =
        CalculateResizeScale(out_width, in_width, align_corners_);

    bool status;
    if (half_pixel_centers_) {
      if (align_corners_) {
        status = functor::ResizeNearestNeighborGrad<Device, T,
                                                    /*half_pixel_centers=*/true,
                                                    /*align_corners=*/true>()(
            context->eigen_device<Device>(), input_data, height_scale,
            width_scale, output_data);
      } else {
        status = functor::ResizeNearestNeighborGrad<Device, T,
                                                    /*half_pixel_centers=*/true,
                                                    /*align_corners=*/false>()(
            context->eigen_device<Device>(), input_data, height_scale,
            width_scale, output_data);
      }
    } else {
      if (align_corners_) {
        status =
            functor::ResizeNearestNeighborGrad<Device, T,
                                               /*half_pixel_centers=*/false,
                                               /*align_corners=*/true>()(
                context->eigen_device<Device>(), input_data, height_scale,
                width_scale, output_data);
      } else {
        status =
            functor::ResizeNearestNeighborGrad<Device, T,
                                               /*half_pixel_centers=*/false,
                                               /*align_corners=*/false>()(
                context->eigen_device<Device>(), input_data, height_scale,
                width_scale, output_data);
      }
    }
    if (!status) {
      context->SetStatus(
          absl::InternalError("Failed launching ResizeNearestNeighborGrad"));
    }
  }

 private:
  bool align_corners_;
  bool half_pixel_centers_;
};

// Partial specialization of ResizeNearestNeighborGrad functor for a CPUDevice.
namespace functor {
template <typename T, bool half_pixel_centers, bool align_corners>
struct ResizeNearestNeighborGrad<CPUDevice, T, half_pixel_centers,
                                 align_corners> {
  bool operator()(const CPUDevice& d, typename TTypes<T, 4>::ConstTensor input,
                  const float height_scale, const float width_scale,
                  typename TTypes<T, 4>::Tensor output) {
    typename BoolToScaler<half_pixel_centers>::Scaler scaler;
    const Eigen::Index batch_size = input.dimension(0);
    const Eigen::Index in_height = input.dimension(1);
    const Eigen::Index in_width = input.dimension(2);
    const Eigen::Index channels = input.dimension(3);

    const Eigen::Index out_height = output.dimension(1);
    const Eigen::Index out_width = output.dimension(2);

    output.setZero();

    for (Eigen::Index y = 0; y < in_height; ++y) {
      const Eigen::Index out_y = std::min(
          (align_corners)
              ? static_cast<Eigen::Index>(roundf(scaler(y, height_scale)))
              : static_cast<Eigen::Index>(floorf(scaler(y, height_scale))),
          out_height - 1);
      for (Eigen::Index x = 0; x < in_width; ++x) {
        const Eigen::Index out_x = std::min(
            (align_corners)
                ? static_cast<Eigen::Index>(roundf(scaler(x, width_scale)))
                : static_cast<Eigen::Index>(floorf(scaler(x, width_scale))),
            out_width - 1);
        for (Eigen::Index b = 0; b < batch_size; ++b) {
          for (Eigen::Index c = 0; c < channels; ++c) {
            output(b, out_y, out_x, c) += input(b, y, x, c);
          }
        }
      }
    }
    return true;
  }
};
}  // namespace functor

#define REGISTER_KERNEL(T)                                        \
  REGISTER_KERNEL_BUILDER(Name("ResizeNearestNeighbor")           \
                              .Device(DEVICE_CPU)                 \
                              .TypeConstraint<T>("T")             \
                              .HostMemory("size"),                \
                          ResizeNearestNeighborOp<CPUDevice, T>); \
  REGISTER_KERNEL_BUILDER(Name("ResizeNearestNeighborGrad")       \
                              .Device(DEVICE_CPU)                 \
                              .TypeConstraint<T>("T")             \
                              .HostMemory("size"),                \
                          ResizeNearestNeighborOpGrad<CPUDevice, T>);

TF_CALL_REAL_NUMBER_TYPES(REGISTER_KERNEL);

#undef REGISTER_KERNEL

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM

#define REGISTER_KERNEL(T)                                        \
  REGISTER_KERNEL_BUILDER(Name("ResizeNearestNeighbor")           \
                              .Device(DEVICE_GPU)                 \
                              .TypeConstraint<T>("T")             \
                              .HostMemory("size"),                \
                          ResizeNearestNeighborOp<GPUDevice, T>); \
  REGISTER_KERNEL_BUILDER(Name("ResizeNearestNeighborGrad")       \
                              .Device(DEVICE_GPU)                 \
                              .TypeConstraint<T>("T")             \
                              .HostMemory("size"),                \
                          ResizeNearestNeighborOpGrad<GPUDevice, T>);

TF_CALL_GPU_NUMBER_TYPES(REGISTER_KERNEL);

#undef REGISTER_KERNEL

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

}  // namespace tensorflow
