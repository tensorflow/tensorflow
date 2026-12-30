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

#include "tensorflow/core/kernels/pooling_ops_common.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "Eigen/Core"  // from @eigen_archive
#include "tensorflow/core/common_runtime/device.h"
#include "tensorflow/core/framework/bounds_check.h"
#include "tensorflow/core/framework/device_base.h"
#include "tensorflow/core/framework/kernel_shape_util.h"
#include "tensorflow/core/framework/numeric_types.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/tensor.h"

#if GOOGLE_CUDA
#include "third_party/gpus/cudnn/cudnn.h"
#endif  // GOOGLE_CUDA
#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM
#include "tensorflow/core/kernels/cast_op.h"
#include "tensorflow/core/kernels/conv_2d.h"
#include "tensorflow/core/kernels/fill_functor.h"
#include "tensorflow/core/kernels/gpu_utils.h"
#include "tensorflow/core/kernels/numeric_options_utils.h"
#if TENSORFLOW_USE_ROCM
#include "tensorflow/core/kernels/conv_ops_gpu.h"
#endif
#include "tensorflow/core/kernels/pooling_ops_common_gpu.h"
#include "tensorflow/core/platform/stream_executor.h"
#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

namespace tensorflow {

namespace {

template <typename T>
struct RawType {
  using type = T;
};

template <>
struct RawType<qint8> {
  using type = int8_t;
};

template <>
struct RawType<quint8> {
  using type = uint8_t;
};

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM

template <typename T>
struct PadInputWithNegativeInf {
  absl::Status operator()(const GPUDevice& d,
                          typename TTypes<T, 4, int>::ConstTensor in,
                          int input_pad_top, int input_pad_bottom,
                          int input_pad_left, int input_pad_right,
                          typename TTypes<T, 4, int>::Tensor out,
                          TensorFormat format) {
    T padding_value = -std::numeric_limits<T>::infinity();
    functor::PadInput<GPUDevice, T, int, 4>()(
        d, in, {{input_pad_top, input_pad_left}},
        {{input_pad_bottom, input_pad_right}}, out, format, padding_value);
    return absl::OkStatus();
  }
};

template <>
struct PadInputWithNegativeInf<qint8> {
  absl::Status operator()(const GPUDevice& d,
                          typename TTypes<qint8, 4, int>::ConstTensor in,
                          int input_pad_top, int input_pad_bottom,
                          int input_pad_left, int input_pad_right,
                          typename TTypes<qint8, 4, int>::Tensor out,
                          TensorFormat format) {
    return absl::InvalidArgumentError(
        "Explicit padding not yet supported with qint8");
  }
};

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

}  // namespace

absl::Status CheckPaddingSize(int64_t window_rows, int64_t window_cols,
                              int64_t pad_top, int64_t pad_bottom,
                              int64_t pad_left, int64_t pad_right) {
  if (!FastBoundsCheck(pad_top, window_rows)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Top padding ", pad_top,
                     " needs to be smaller than the "
                     "window size ",
                     window_rows));
  }
  if (!FastBoundsCheck(pad_bottom, window_rows)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Bottom padding ", pad_bottom,
                     " needs to be smaller than the "
                     "window size ",
                     window_rows));
  }
  if (!FastBoundsCheck(pad_left, window_cols)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Left padding ", pad_left,
                     " needs to be smaller than the "
                     "window size ",
                     window_cols));
  }
  if (!FastBoundsCheck(pad_right, window_cols)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Right padding ", pad_right,
                     " needs to be smaller than the "
                     "window size ",
                     window_cols));
  }
  return absl::OkStatus();
}

PoolParameters::PoolParameters(OpKernelContext* context,
                               const std::vector<int32_t>& ksize,
                               const std::vector<int32_t>& stride,
                               Padding padding,
                               std::vector<int64_t> explicit_paddings,
                               TensorFormat data_format,
                               const TensorShape& tensor_in_shape) {
  // For maxpooling, tensor_in should have 2 spatial dimensions.
  // Note: the total number of dimensions could be 4 for NHWC, NCHW,
  // or 5 for NCHW_VECT_C.
  OP_REQUIRES(context,
              GetTensorSpatialDims(tensor_in_shape.dims(), data_format) == 2,
              absl::InvalidArgumentError(absl::StrCat(
                  "tensor_in_shape must have 2 spatial dimensions. ",
                  tensor_in_shape.dims(), " ", data_format)));

  this->data_format = data_format;
  depth = GetTensorDim(tensor_in_shape, data_format, 'C') *
          (data_format == FORMAT_NCHW_VECT_C ? 4 : 1);
  tensor_in_cols = GetTensorDim(tensor_in_shape, data_format, 'W');
  tensor_in_rows = GetTensorDim(tensor_in_shape, data_format, 'H');
  tensor_in_batch = GetTensorDim(tensor_in_shape, data_format, 'N');
  window_rows = GetTensorDim(ksize, data_format, 'H');
  window_cols = GetTensorDim(ksize, data_format, 'W');
  depth_window = GetTensorDim(ksize, data_format, 'C');
  row_stride = GetTensorDim(stride, data_format, 'H');
  col_stride = GetTensorDim(stride, data_format, 'W');
  depth_stride = GetTensorDim(stride, data_format, 'C');

  // We only support 2D pooling across width/height and depthwise
  // pooling, not a combination.
  OP_REQUIRES(context,
              (depth_window == 1 || (window_rows == 1 && window_cols == 1)),
              absl::UnimplementedError(
                  "MaxPooling supports exactly one of pooling across depth "
                  "or pooling across width/height."));
  if (padding == Padding::EXPLICIT) {
    OP_REQUIRES_OK(context, CheckValidPadding(padding, explicit_paddings,
                                              /*num_dims=*/4, data_format));
    GetExplicitPaddingForDim(explicit_paddings, data_format, 'H', &pad_top,
                             &pad_bottom);
    GetExplicitPaddingForDim(explicit_paddings, data_format, 'W', &pad_left,
                             &pad_right);
    OP_REQUIRES_OK(context, CheckPaddingSize(window_rows, window_cols, pad_top,
                                             pad_bottom, pad_left, pad_right));
  }

  if (depth_window == 1) {
    OP_REQUIRES_OK(
        context, GetWindowedOutputSizeVerbose(
                     tensor_in_rows, window_rows, /*dilation_rate=*/1,
                     row_stride, padding, &out_height, &pad_top, &pad_bottom));
    OP_REQUIRES_OK(context,
                   GetWindowedOutputSizeVerbose(
                       tensor_in_cols, window_cols, /*dilation_rate=*/1,
                       col_stride, padding, &out_width, &pad_left, &pad_right));
    pad_depth = 0;
    out_depth = depth;
  } else {
    OP_REQUIRES(context, depth_window > 0,
                absl::InvalidArgumentError("depth_window must not be 0"));
    // Our current version of depthwise max pooling does not support
    // any padding, and expects the depth_window to equal the
    // depth_stride (no overlapping).
    OP_REQUIRES(
        context, depth % depth_window == 0,
        absl::UnimplementedError("Depthwise max pooling requires the depth "
                                 "window to evenly divide the input depth"));
    OP_REQUIRES(
        context, depth_stride == depth_window,
        absl::UnimplementedError("Depthwise max pooling requires the depth "
                                 "window to equal the depth stride"));

    // The current version of depthwise max is only implemented on CPU.
    OP_REQUIRES(context,
                (DeviceType(static_cast<Device*>(context->device())
                                ->attributes()
                                .device_type()) == DeviceType(DEVICE_CPU)),
                absl::UnimplementedError("Depthwise max pooling is currently "
                                         "only implemented for CPU devices."));

    OP_REQUIRES_OK(
        context, GetWindowedOutputSizeVerbose(
                     tensor_in_rows, window_rows, /*dilation_rate=*/1,
                     row_stride, padding, &out_height, &pad_top, &pad_bottom));
    OP_REQUIRES_OK(context,
                   GetWindowedOutputSizeVerbose(
                       tensor_in_cols, window_cols, /*dilation_rate=*/1,
                       col_stride, padding, &out_width, &pad_left, &pad_right));
    pad_depth = 0;
    out_depth = depth / depth_window;
  }
}

absl::Status PoolParameters::forward_output_shape(TensorShape* shape) {
  if (depth_window == 1) {
    // Spatial pooling
    return ShapeFromFormatWithStatus(data_format, tensor_in_batch, out_height,
                                     out_width, depth, shape);
  } else {
    // Depthwise pooling
    *shape = TensorShape(
        {tensor_in_batch, tensor_in_rows, tensor_in_cols, out_depth});
  }
  return absl::OkStatus();
}

namespace pooling_internal {
namespace {

// Eigen's x86 pmax calls _mm*_max_ps(b, a), which matches std::max's NaN
// handling. Use PropagateNumbers on other targets (lowering to
// single-instruction vmaxnmq on ARMv8) so SIMD tiles and scalar tails agree
// on NaN.
#if defined(EIGEN_VECTORIZE_SSE)
constexpr int kMaxNaNPropagation = Eigen::PropagateFast;
#else
constexpr int kMaxNaNPropagation = Eigen::PropagateNumbers;
#endif

// Reduces `num_slices` contiguous rows of length `len` into `dst` initialized
// to `init`, using 16-wide Eigen::Array tiles and a scalar tail.
template <typename T, typename GetSlice>
void MaxReduceRows(T* __restrict dst, int64_t len, int64_t num_slices, T init,
                   GetSlice get_slice) {
  constexpr int64_t kTile = 16;
  using TileArray = Eigen::Array<T, kTile, 1>;
  const TileArray init_vec = TileArray::Constant(init);
  int64_t i = 0;
  for (; i + kTile <= len; i += kTile) {
    TileArray acc = init_vec;
    for (int64_t k = 0; k < num_slices; ++k) {
      acc = acc.template cwiseMax<kMaxNaNPropagation>(
          Eigen::Map<const TileArray>(get_slice(k) + i));
    }
    Eigen::Map<TileArray>(dst + i) = acc;
  }
  for (; i < len; ++i) {
    T m = init;
    for (int64_t k = 0; k < num_slices; ++k) {
      m = std::max(m, get_slice(k)[i]);
    }
    dst[i] = m;
  }
}

template <typename T>
void ComputeHorizontalMaxRow(const T* __restrict in_row, T* __restrict out_row,
                             int64_t in_cols, int64_t out_width,
                             int64_t window_cols, int64_t col_stride,
                             int64_t pad_left, int64_t pw_full_start,
                             int64_t pw_full_end, T lowest) {
  auto compute_border = [&](int64_t pw_begin, int64_t pw_end) {
    for (int64_t pw = pw_begin; pw < pw_end; ++pw) {
      const int64_t w_begin = pw * col_stride - pad_left;
      const int64_t w_start = std::max<int64_t>(w_begin, 0);
      const int64_t w_end = std::min<int64_t>(w_begin + window_cols, in_cols);
      T m = lowest;
      for (int64_t w = w_start; w < w_end; ++w) {
        m = std::max(m, in_row[w]);
      }
      out_row[pw] = m;
    }
  };

  compute_border(0, pw_full_start);
  const int64_t full_len = pw_full_end - pw_full_start;
  if (full_len > 0) {
    const T* base = in_row + (pw_full_start * col_stride - pad_left);
    T* dst = out_row + pw_full_start;
    if (col_stride == 1) {
      MaxReduceRows(dst, full_len, window_cols, lowest,
                    [base](int64_t k) { return base + k; });
    } else {
      const T* src = base;
      for (int64_t i = 0; i < full_len; ++i, src += col_stride) {
        T m = lowest;
        for (int64_t k = 0; k < window_cols; ++k) {
          m = std::max(m, src[k]);
        }
        dst[i] = m;
      }
    }
  }
  compute_border(pw_full_end, out_width);
}

template <typename T>
void SpatialMaxPoolDepth1CpuImpl(OpKernelContext* context, const T* in_data,
                                 T* out_data, int64_t out_elements,
                                 const PoolParameters& params) {
  const int64_t in_rows = params.tensor_in_rows;
  const int64_t in_cols = params.tensor_in_cols;
  const int64_t out_height = params.out_height;
  const int64_t out_width = params.out_width;
  const T lowest = Eigen::NumTraits<T>::lowest();

  if (in_rows == 0 || in_cols == 0) {
    std::fill_n(out_data, out_elements, lowest);
    return;
  }

  const int64_t pad_top = params.pad_top;
  const int64_t pad_left = params.pad_left;
  const int64_t window_rows = params.window_rows;
  const int64_t window_cols = params.window_cols;
  const int64_t row_stride = params.row_stride;
  const int64_t col_stride = params.col_stride;

  const int64_t pw_full_start =
      std::min<int64_t>(out_width, (pad_left + col_stride - 1) / col_stride);
  const int64_t max_full_w = in_cols - window_cols + pad_left;
  const int64_t pw_full_end =
      (in_cols < window_cols || max_full_w < 0)
          ? pw_full_start
          : std::min<int64_t>(
                out_width,
                std::max<int64_t>(pw_full_start, max_full_w / col_stride + 1));

  const int64_t in_image_size = in_rows * in_cols;
  const int64_t out_image_size = out_height * out_width;
  const int64_t buf_rows = std::min<int64_t>(window_rows, in_rows);

  auto shard = [=](int64_t start, int64_t limit) {
    // At most buf_rows input rows are live in any window, so indexing modulo
    // buf_rows never collides.
    std::vector<T> ring_buf(buf_rows * out_width);

    for (int64_t b = start; b < limit; ++b) {
      const T* in_batch = in_data + b * in_image_size;
      T* out_batch = out_data + b * out_image_size;
      int64_t computed_h = 0;

      for (int64_t ph = 0; ph < out_height; ++ph) {
        T* out_row = out_batch + ph * out_width;
        const int64_t h_begin = ph * row_stride - pad_top;
        const int64_t h_start = std::max<int64_t>(h_begin, 0);
        const int64_t h_end = std::min<int64_t>(h_begin + window_rows, in_rows);
        if (h_start >= h_end) {
          std::fill_n(out_row, out_width, lowest);
          continue;
        }
        for (computed_h = std::max(computed_h, h_start); computed_h < h_end;
             ++computed_h) {
          ComputeHorizontalMaxRow(
              in_batch + computed_h * in_cols,
              ring_buf.data() + (computed_h % buf_rows) * out_width, in_cols,
              out_width, window_cols, col_stride, pad_left, pw_full_start,
              pw_full_end, lowest);
        }
        const int64_t r0 = h_start % buf_rows;
        MaxReduceRows(
            out_row, out_width, h_end - h_start, lowest,
            [buf = ring_buf.data(), r0, buf_rows, out_width](int64_t k) {
              int64_t r = r0 + k;
              if (r >= buf_rows) r -= buf_rows;
              return buf + r * out_width;
            });
      }
    }
  };

  const DeviceBase::CpuWorkerThreads& worker_threads =
      *(context->device()->tensorflow_cpu_worker_threads());
  Shard(worker_threads.num_threads, worker_threads.workers,
        params.tensor_in_batch, in_image_size, shard);
}

// Tracks [start, end): output indices whose pooling window covers input index
// i; next_start/next_end are the next i where start/end increment.
struct OutputRange {
  int64_t start;
  int64_t end;
  int64_t next_start;
  int64_t next_end;
  int64_t stride;
  int64_t out_size;

  OutputRange(int64_t pad, int64_t window, int64_t stride_in,
              int64_t out_size_in)
      : stride(stride_in), out_size(out_size_in) {
    start = pad < window ? 0 : (pad - window) / stride + 1;
    const int64_t next_end_idx = pad / stride + 1;
    end = std::min<int64_t>(next_end_idx, out_size);
    next_start = start * stride + window - pad;
    next_end = next_end_idx * stride - pad;
  }

  void Advance(int64_t next_i) {
    if (next_i == next_start) {
      ++start;
      next_start += stride;
    }
    if (next_i == next_end) {
      if (end < out_size) ++end;
      next_end += stride;
    }
  }
};

// Updates dst[0..depth) with elementwise max(dst, src) via 16/4-wide tiles.
template <typename T>
void MaxAssign(T* __restrict dst, const T* __restrict src, int64_t depth) {
  constexpr int64_t kTile16 = 16;
  constexpr int64_t kTile4 = 4;
  using Array16 = Eigen::Array<T, kTile16, 1>;
  using Array4 = Eigen::Array<T, kTile4, 1>;
  int64_t c = 0;
  for (; c + kTile16 <= depth; c += kTile16) {
    Eigen::Map<Array16> d(dst + c);
    d = d.template cwiseMax<kMaxNaNPropagation>(
        Eigen::Map<const Array16>(src + c));
  }
  for (; c + kTile4 <= depth; c += kTile4) {
    Eigen::Map<Array4> d(dst + c);
    d = d.template cwiseMax<kMaxNaNPropagation>(
        Eigen::Map<const Array4>(src + c));
  }
  for (; c < depth; ++c) {
    dst[c] = std::max(dst[c], src[c]);
  }
}

// Multi-channel CPU max pool scattering each input pixel across its output
// window range without per-pixel divisions.
template <typename T>
void SpatialMaxPoolDepthNCpuImpl(OpKernelContext* context, const T* in_data,
                                 T* out_data, const PoolParameters& params) {
  const int64_t in_rows = params.tensor_in_rows;
  const int64_t in_cols = params.tensor_in_cols;
  const int64_t out_height = params.out_height;
  const int64_t out_width = params.out_width;
  const int64_t depth = params.depth;
  const T lowest = Eigen::NumTraits<T>::lowest();
  const int64_t in_row_stride = in_cols * depth;
  const int64_t in_image_size = in_rows * in_row_stride;
  const int64_t out_image_size = out_height * out_width * depth;

  const OutputRange h_range_init(params.pad_top, params.window_rows,
                                 params.row_stride, out_height);
  const OutputRange w_range_init(params.pad_left, params.window_cols,
                                 params.col_stride, out_width);

  auto shard = [=](int64_t start, int64_t limit) {
    for (int64_t b = start; b < limit; ++b) {
      const T* in_batch = in_data + b * in_image_size;
      T* out_batch = out_data + b * out_image_size;
      std::fill_n(out_batch, out_image_size, lowest);

      OutputRange h_range = h_range_init;
      for (int64_t h = 0; h < in_rows; ++h, h_range.Advance(h)) {
        if (h_range.start >= h_range.end) continue;
        OutputRange w_range = w_range_init;
        const T* in_pixel = in_batch + h * in_row_stride;
        for (int64_t w = 0; w < in_cols;
             ++w, w_range.Advance(w), in_pixel += depth) {
          if (w_range.start >= w_range.end) continue;
          for (int64_t ph = h_range.start; ph < h_range.end; ++ph) {
            T* out_pixel = out_batch + (ph * out_width + w_range.start) * depth;
            for (int64_t pw = w_range.start; pw < w_range.end;
                 ++pw, out_pixel += depth) {
              MaxAssign(out_pixel, in_pixel, depth);
            }
          }
        }
      }
    }
  };

  const DeviceBase::CpuWorkerThreads& worker_threads =
      *(context->device()->tensorflow_cpu_worker_threads());
  // TODO(andydavis) Consider sharding across batch x rows x cols.
  // TODO(andydavis) Consider a higher resolution shard cost model.
  Shard(worker_threads.num_threads, worker_threads.workers,
        params.tensor_in_batch, in_image_size, shard);
}

}  // namespace

template <typename T>
void SpatialMaxPoolCpu(OpKernelContext* context, const Tensor& tensor_in,
                       Tensor* output, const PoolParameters& params) {
  using RawT = typename RawType<T>::type;
  static_assert(sizeof(T) == sizeof(RawT), "RawType size mismatch");
  const RawT* in_data =
      reinterpret_cast<const RawT*>(tensor_in.flat<T>().data());
  RawT* out_data = reinterpret_cast<RawT*>(output->flat<T>().data());
  if (params.depth == 1) {
    SpatialMaxPoolDepth1CpuImpl<RawT>(context, in_data, out_data,
                                      output->NumElements(), params);
  } else {
    SpatialMaxPoolDepthNCpuImpl<RawT>(context, in_data, out_data, params);
  }
}

#define INSTANTIATE_SPATIAL_MAX_POOL_CPU(T)                                   \
  template void SpatialMaxPoolCpu<T>(OpKernelContext * context,               \
                                     const Tensor& tensor_in, Tensor* output, \
                                     const PoolParameters& params);
TF_CALL_REAL_NUMBER_TYPES(INSTANTIATE_SPATIAL_MAX_POOL_CPU);
INSTANTIATE_SPATIAL_MAX_POOL_CPU(quint8);
INSTANTIATE_SPATIAL_MAX_POOL_CPU(qint8);
#undef INSTANTIATE_SPATIAL_MAX_POOL_CPU

}  // namespace pooling_internal

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM

template <typename T>
void DnnPoolingImpl(OpKernelContext* context, se::dnn::PoolingMode pooling_mode,
                    const std::vector<int32_t>& size,
                    const std::vector<int32_t>& stride, Padding padding,
                    std::vector<int64_t> explicit_paddings,
                    TensorFormat data_format, const Tensor& tensor_in,
                    const TensorShape& tensor_out_shape, bool propagate_nans,
                    Tensor* tensor_out) {
  if (tensor_in.shape().num_elements() == 0) {
    return;
  }

  PoolParameters params{
      context,           size,        stride,           padding,
      explicit_paddings, data_format, tensor_in.shape()};

  if (!context->status().ok()) {
    return;
  }

  if (params.out_height == 0 || params.out_width == 0) {
    return;
  }

  int batch_size = params.tensor_in_batch;
  int depth = params.depth;
  int tensor_in_cols = params.tensor_in_cols;
  int tensor_in_rows = params.tensor_in_rows;

#if CUDNN_VERSION < 7300
  /// Earlier versions do not support NHWC format, so we need to convert it
  /// to NCHW before calling cudnn. We need to get rid of this once it is done
  Tensor transformed_input;
  if (data_format == FORMAT_NHWC) {
    TensorShape transformed_input_shape;
    OP_REQUIRES_OK(context, ShapeFromFormatWithStatus(
                                FORMAT_NCHW, tensor_in.shape(), data_format,
                                &transformed_input_shape));
    OP_REQUIRES_OK(context, context->allocate_temp(DataTypeToEnum<T>::value,
                                                   transformed_input_shape,
                                                   &transformed_input));
    functor::NHWCToNCHW<GPUDevice, T, 4>()(context->eigen_device<GPUDevice>(),
                                           tensor_in.tensor<T, 4>(),
                                           transformed_input.tensor<T, 4>());
  } else {
    transformed_input = tensor_in;
  }
  Tensor transformed_output;
  if (data_format == FORMAT_NHWC) {
    TensorShape transformed_output_shape;
    OP_REQUIRES_OK(context, ShapeFromFormatWithStatus(
                                FORMAT_NCHW, tensor_out_shape, data_format,
                                &transformed_output_shape));
    OP_REQUIRES_OK(context, context->allocate_temp(DataTypeToEnum<T>::value,
                                                   transformed_output_shape,
                                                   &transformed_output));
  } else {
    transformed_output = *tensor_out;
  }
  se::dnn::DataLayout data_layout = se::dnn::DataLayout::kBatchDepthYX;
#else
  Tensor transformed_input = tensor_in;
  auto& transformed_output = *tensor_out;
  se::dnn::DataLayout data_layout;
  switch (data_format) {
    case FORMAT_NHWC:
      data_layout = se::dnn::DataLayout::kBatchYXDepth;
      break;
    case FORMAT_NCHW:
      data_layout = se::dnn::DataLayout::kBatchDepthYX;
      break;
    case FORMAT_NCHW_VECT_C:
      // NCHW_VECT_C is not supported by cudnnPoolingForward(), but can be
      // emulated via NHWC.
      data_layout = se::dnn::DataLayout::kBatchYXDepth;
      batch_size *= depth / 4;
      depth = 4;
      break;
    default:
      OP_REQUIRES(context, false,
                  absl::InvalidArgumentError(absl::StrCat(
                      "Unsupported format: ", ToString(data_format))));
  }
#endif

  int64_t vertical_padding = params.pad_top;
  int64_t horizontal_padding = params.pad_left;

  if (padding == EXPLICIT && (params.pad_top != params.pad_bottom ||
                              params.pad_left != params.pad_right)) {
    // cuDNN only supports padding the same amount on the left and right sides,
    // and on the top and bottom sides. So we manually create a new padded
    // input tensor such that we can pass it to cuDNN.
    const int64_t common_padding_rows =
        std::min(params.pad_top, params.pad_bottom);
    const int64_t common_padding_cols =
        std::min(params.pad_left, params.pad_right);

    Tensor padded_input;
    const int64_t padding_rows_diff =
        std::abs(params.pad_top - params.pad_bottom);
    const int64_t padding_cols_diff =
        std::abs(params.pad_left - params.pad_right);

    const int64_t new_in_rows = tensor_in_rows + padding_rows_diff;
    const int64_t new_in_cols = tensor_in_cols + padding_cols_diff;

    TensorShape padded_input_shape;
    OP_REQUIRES_OK(context, ShapeFromFormatWithStatus(
                                data_format, batch_size, new_in_rows,
                                new_in_cols, depth, &padded_input_shape));
    OP_REQUIRES_OK(context,
                   context->allocate_temp(DataTypeToEnum<T>::value,
                                          padded_input_shape, &padded_input));
    const int64_t input_pad_top = params.pad_top - common_padding_rows;
    const int64_t input_pad_bottom = params.pad_bottom - common_padding_rows;
    const int64_t input_pad_left = params.pad_left - common_padding_cols;
    const int64_t input_pad_right = params.pad_right - common_padding_cols;

    bool in_bounds =
        FastBoundsCheck(input_pad_top, std::numeric_limits<int>::max()) &&
        FastBoundsCheck(input_pad_bottom, std::numeric_limits<int>::max()) &&
        FastBoundsCheck(input_pad_left, std::numeric_limits<int>::max()) &&
        FastBoundsCheck(input_pad_right, std::numeric_limits<int>::max());
    if (!in_bounds) {
      context->SetStatus(absl::InvalidArgumentError("Padding is too large."));
      return;
    }

    // We need to call the const version of transformed_input.tensor()
    const Tensor& const_transformed_input = transformed_input;
    OP_REQUIRES_OK(
        context,
        PadInputWithNegativeInf<T>()(
            context->eigen_device<GPUDevice>(),
            To32Bit(const_transformed_input.tensor<T, 4>()),
            static_cast<int>(input_pad_top), static_cast<int>(input_pad_bottom),
            static_cast<int>(input_pad_left), static_cast<int>(input_pad_right),
            To32Bit(padded_input.tensor<T, 4>()), data_format));
    transformed_input = padded_input;
    vertical_padding = common_padding_rows;
    horizontal_padding = common_padding_cols;
    tensor_in_rows = new_in_rows;
    tensor_in_cols = new_in_cols;
  }

  se::dnn::PoolingDescriptor pooling_desc;
  pooling_desc.set_pooling_mode(pooling_mode)
      .set_window_height(params.window_rows)
      .set_window_width(params.window_cols)
      .set_vertical_stride(params.row_stride)
      .set_horizontal_stride(params.col_stride)
      .set_vertical_padding(vertical_padding)
      .set_horizontal_padding(horizontal_padding)
      .set_propagate_nans(propagate_nans);

  se::dnn::BatchDescriptor input_desc;
  input_desc.set_count(batch_size)
      .set_height(tensor_in_rows)
      .set_width(tensor_in_cols)
      .set_feature_map_count(depth)
      .set_layout(data_layout);

  se::dnn::BatchDescriptor output_desc;
  output_desc.set_count(batch_size)
      .set_height(params.out_height)
      .set_width(params.out_width)
      .set_feature_map_count(depth)
      .set_layout(data_layout);

  auto input_data =
      AsDeviceMemory(reinterpret_cast<const typename RawType<T>::type*>(
                         transformed_input.template flat<T>().data()),
                     transformed_input.template flat<T>().size());

  auto output_data =
      AsDeviceMemory(reinterpret_cast<const typename RawType<T>::type*>(
                         transformed_output.template flat<T>().data()),
                     transformed_output.template flat<T>().size());

  auto* stream = context->op_device_context()->stream();
  OP_REQUIRES(context, stream, absl::InternalError("No GPU stream available."));
  auto* dnn = stream->parent()->AsDnn();
  OP_REQUIRES(context, dnn != nullptr,
              absl::InternalError("No DNN support for stream."));

#if TENSORFLOW_USE_ROCM
  static int64 PoolingScratchSize = GetDnnWorkspaceLimit(
      // default value is in bytes despite the name of the environment variable
      "TF_CUDNN_WORKSPACE_LIMIT_IN_MB", 1LL << 32  // 4GB
  );

  DnnScratchAllocator scratch_allocator(PoolingScratchSize, context);
  OP_REQUIRES_OK(context, dnn->PoolForward(stream, pooling_desc,
                                           GetNumericOptionsForCuDnn(),
                                           input_desc, input_data, output_desc,
                                           &output_data, &scratch_allocator));
#else
  OP_REQUIRES_OK(
      context,
      dnn->PoolForward(stream, pooling_desc, GetNumericOptionsForCuDnn(),
                       input_desc, input_data, output_desc, &output_data));
#endif

#if CUDNN_VERSION < 7300
  if (data_format == FORMAT_NHWC) {
    /// Transform the output data from NCHW back to NHWC
    auto toConstTensor = [](const Tensor& x) -> const Tensor { return x; };
    using RT = typename RawType<T>::type;
    functor::NCHWToNHWC<GPUDevice, RT, 4>()(
        context->eigen_device<GPUDevice>(),
        toConstTensor(transformed_output).template tensor<RT, 4>(),
        tensor_out->tensor<RT, 4>());
  }
#endif
}

template <typename T>
void DnnPoolingOp<T>::Compute(
    OpKernelContext* context, se::dnn::PoolingMode pooling_mode,
    const std::vector<int32_t>& size, const std::vector<int32_t>& stride,
    Padding padding, std::vector<int64_t> explicit_paddings,
    TensorFormat data_format, const Tensor& tensor_in,
    const TensorShape& tensor_out_shape, bool propagate_nans) {
  Tensor* tensor_out = nullptr;
  OP_REQUIRES_OK(context,
                 context->allocate_output(0, tensor_out_shape, &tensor_out));
  DnnPoolingImpl<T>(context, pooling_mode, size, stride, padding,
                    explicit_paddings, data_format, tensor_in, tensor_out_shape,
                    propagate_nans, tensor_out);
}

template <>
void DnnPoolingOp<Eigen::bfloat16>::Compute(
    OpKernelContext* context, se::dnn::PoolingMode pooling_mode,
    const std::vector<int32_t>& size, const std::vector<int32_t>& stride,
    Padding padding, std::vector<int64_t> explicit_paddings,
    TensorFormat data_format, const Tensor& tensor_in,
    const TensorShape& tensor_out_shape, bool propagate_nans) {
  Tensor* tensor_out = nullptr;
  OP_REQUIRES_OK(context,
                 context->allocate_output(0, tensor_out_shape, &tensor_out));

  auto* stream = context->op_device_context()->stream();
  const bool cast_to_float = !IsBF16SupportedInOps(stream);
  if (cast_to_float) {
    Tensor casted_tensor_in;
    Tensor casted_tensor_out;
    const GPUDevice& device = context->eigen_device<GPUDevice>();
    functor::CastFunctor<GPUDevice, float, Eigen::bfloat16> cast;
    OP_REQUIRES_OK(context, context->allocate_temp(DT_FLOAT, tensor_in.shape(),
                                                   &casted_tensor_in));
    cast(device, casted_tensor_in.template flat<float>(),
         tensor_in.template flat<Eigen::bfloat16>());
    OP_REQUIRES_OK(context,
                   context->allocate_temp(DT_FLOAT, tensor_out->shape(),
                                          &casted_tensor_out));

    DnnPoolingImpl<float>(context, pooling_mode, size, stride, padding,
                          explicit_paddings, data_format, casted_tensor_in,
                          tensor_out_shape, propagate_nans, &casted_tensor_out);

    functor::CastFunctor<GPUDevice, Eigen::bfloat16, float> cast_back;
    const Tensor& casted_tensor_out_const = casted_tensor_out;
    cast_back(device, tensor_out->template flat<Eigen::bfloat16>(),
              casted_tensor_out_const.template flat<float>());
    return;
  }
  DnnPoolingImpl<Eigen::bfloat16>(context, pooling_mode, size, stride, padding,
                                  explicit_paddings, data_format, tensor_in,
                                  tensor_out_shape, propagate_nans, tensor_out);
}

// Forward declarations of the functor specializations for GPU.
namespace functor {
#define DECLARE_GPU_SPEC(T)                                             \
  template <>                                                           \
  void PadInput<GPUDevice, T, int, 4>::operator()(                      \
      const GPUDevice& d, typename TTypes<T, 4, int>::ConstTensor in,   \
      const std::array<int, 2>& padding_left,                           \
      const std::array<int, 2>& padding_right,                          \
      typename TTypes<T, 4, int>::Tensor out, TensorFormat data_format, \
      const T& padding_value);                                          \
  extern template struct PadInput<GPUDevice, T, int, 4>;

DECLARE_GPU_SPEC(float);
DECLARE_GPU_SPEC(Eigen::half);
DECLARE_GPU_SPEC(Eigen::bfloat16);
DECLARE_GPU_SPEC(double);
DECLARE_GPU_SPEC(int32_t);
}  // namespace functor

template <typename T>
void DnnPoolingGradImpl(OpKernelContext* context,
                        se::dnn::PoolingMode pooling_mode,
                        const std::vector<int32_t>& size,
                        const std::vector<int32_t>& stride, Padding padding,
                        std::vector<int64_t> explicit_paddings,
                        TensorFormat data_format, const Tensor* tensor_in,
                        const Tensor* tensor_out, const Tensor& out_backprop,
                        const TensorShape& tensor_in_shape, bool propagate_nans,
                        Tensor* input_backprop) {
  CHECK((pooling_mode != se::dnn::PoolingMode::kMaximum) ||
        (tensor_in && tensor_out))
      << "For MaxPoolGrad, both tensor_in and tensor_out needs to be "
         "specified";

  if (tensor_in_shape.num_elements() == 0) {
    return;
  }

  PoolParameters params{context,           size,        stride,         padding,
                        explicit_paddings, data_format, tensor_in_shape};

  if (!context->status().ok()) {
    return;
  }

  if (params.out_height == 0 || params.out_width == 0) {
    functor::SetZeroFunctor<GPUDevice, T>()(context->eigen_device<GPUDevice>(),
                                            input_backprop->flat<T>());
    return;
  }

  if (tensor_out) {
    TensorShape params_forward_output_shape;
    OP_REQUIRES_OK(context,
                   params.forward_output_shape(&params_forward_output_shape));
    OP_REQUIRES(context, tensor_out->shape() == params_forward_output_shape,
                errors::InvalidArgument("Expected orig_output shape to be ",
                                        params_forward_output_shape,
                                        ", but got ", tensor_out->shape()));
  }
  TensorShape params_forward_output_shape;
  OP_REQUIRES_OK(context,
                 params.forward_output_shape(&params_forward_output_shape));
  OP_REQUIRES(context, out_backprop.shape() == params_forward_output_shape,
              errors::InvalidArgument("Expected grad shape to be ",
                                      params_forward_output_shape, ", but got ",
                                      out_backprop.shape()));

  TensorFormat transformed_input_data_format = data_format;

#if CUDNN_VERSION < 7300
  /// For now, cudnn does not support NHWC format, so we need to convert it
  /// to NCHW before calling cudnn. We need to get rid of this once it is done
  Tensor transformed_input;
  TensorShape transformed_input_shape;
  if (data_format == FORMAT_NHWC || !tensor_in) {
    OP_REQUIRES_OK(context, ShapeFromFormatWithStatus(
                                FORMAT_NCHW, tensor_in_shape, data_format,
                                &transformed_input_shape));
    OP_REQUIRES_OK(context, context->allocate_temp(DataTypeToEnum<T>::value,
                                                   transformed_input_shape,
                                                   &transformed_input));
  } else {
    transformed_input = *tensor_in;
  }
  Tensor transformed_output;
  TensorShape transformed_output_shape;
  if (data_format == FORMAT_NHWC || !tensor_out) {
    OP_REQUIRES_OK(context, ShapeFromFormatWithStatus(
                                FORMAT_NCHW, out_backprop.shape(), data_format,
                                &transformed_output_shape));
    OP_REQUIRES_OK(context, context->allocate_temp(DataTypeToEnum<T>::value,
                                                   transformed_output_shape,
                                                   &transformed_output));
  } else {
    transformed_output = *tensor_out;
  }
  Tensor transformed_input_backprop;
  if (data_format == FORMAT_NHWC) {
    OP_REQUIRES_OK(context,
                   context->allocate_temp(DataTypeToEnum<T>::value,
                                          transformed_input_shape,
                                          &transformed_input_backprop));
  } else {
    transformed_input_backprop = *input_backprop;
  }
  Tensor transformed_output_backprop;
  if (data_format == FORMAT_NHWC) {
    OP_REQUIRES_OK(context,
                   context->allocate_temp(DataTypeToEnum<T>::value,
                                          transformed_output_shape,
                                          &transformed_output_backprop));
  } else {
    transformed_output_backprop = out_backprop;
  }

  if (data_format == FORMAT_NHWC) {
    /// Convert the data from NHWC to NCHW if necessary.
    if (tensor_in) {
      // For AvgPoolGrad, the original input tensor is not necessary. However,
      // cudnn still requires them to run, although they do not affect the
      // results.
      functor::NHWCToNCHW<GPUDevice, T, 4>()(context->eigen_device<GPUDevice>(),
                                             tensor_in->tensor<T, 4>(),
                                             transformed_input.tensor<T, 4>());
      transformed_input_data_format = FORMAT_NCHW;
    }
    if (tensor_out) {
      // For AvgPoolGrad, the original output tensor is not necessary. However,
      // cudnn still requires them to run, although they do not affect the
      // results.
      functor::NHWCToNCHW<GPUDevice, T, 4>()(context->eigen_device<GPUDevice>(),
                                             tensor_out->tensor<T, 4>(),
                                             transformed_output.tensor<T, 4>());
    }
    functor::NHWCToNCHW<GPUDevice, T, 4>()(
        context->eigen_device<GPUDevice>(), out_backprop.tensor<T, 4>(),
        transformed_output_backprop.tensor<T, 4>());
  }
  se::dnn::DataLayout data_layout = se::dnn::DataLayout::kBatchDepthYX;
#else
  Tensor transformed_input;
  if (!tensor_in) {
    OP_REQUIRES_OK(context,
                   context->allocate_temp(DataTypeToEnum<T>::value,
                                          tensor_in_shape, &transformed_input));
  } else {
    transformed_input = *tensor_in;
  }
  Tensor transformed_output;
  if (!tensor_out) {
    OP_REQUIRES_OK(context, context->allocate_temp(DataTypeToEnum<T>::value,
                                                   out_backprop.shape(),
                                                   &transformed_output));
  } else {
    transformed_output = *tensor_out;
  }
  Tensor transformed_input_backprop = *input_backprop;
  Tensor transformed_output_backprop = out_backprop;
  se::dnn::DataLayout data_layout;
  switch (data_format) {
    case FORMAT_NHWC:
      data_layout = se::dnn::DataLayout::kBatchYXDepth;
      break;
    case FORMAT_NCHW:
      data_layout = se::dnn::DataLayout::kBatchDepthYX;
      break;
    default:
      OP_REQUIRES(context, false,
                  absl::InvalidArgumentError(absl::StrCat(
                      "Unsupported format: ", ToString(data_format))));
  }
#endif  // CUDNN_VERSION < 7300

  int64_t vertical_padding = params.pad_top;
  int64_t horizontal_padding = params.pad_left;

  int batch_size = params.tensor_in_batch;
  int depth = params.depth;
  int tensor_in_cols = params.tensor_in_cols;
  int tensor_in_rows = params.tensor_in_rows;

  int64_t input_pad_top = 0;
  int64_t input_pad_bottom = 0;
  int64_t input_pad_left = 0;
  int64_t input_pad_right = 0;

  Tensor transformed_and_padded_input_backprop;

  if (padding == EXPLICIT && (params.pad_top != params.pad_bottom ||
                              params.pad_left != params.pad_right)) {
    // Pad the input in the same way we did during the forward pass, so that
    // cuDNN or MIOpen receives the same input during the backward pass function
    // as it did during the forward pass function.
    const int64_t common_padding_rows =
        std::min(params.pad_top, params.pad_bottom);
    const int64_t common_padding_cols =
        std::min(params.pad_left, params.pad_right);

    Tensor padded_input;
    const int64_t padding_rows_diff =
        std::abs(params.pad_top - params.pad_bottom);
    const int64_t padding_cols_diff =
        std::abs(params.pad_left - params.pad_right);

    const int64_t new_in_rows = tensor_in_rows + padding_rows_diff;
    const int64_t new_in_cols = tensor_in_cols + padding_cols_diff;

    VLOG(2) << "Create new tensor: "
            << " original rows=" << tensor_in_rows
            << " original cols=" << tensor_in_cols
            << " padding_rows=" << new_in_rows
            << " padding_cols=" << new_in_cols << " depth= " << depth
            << " batch_size=" << batch_size << " kernel_rows"
            << params.window_rows << " kernel_col" << params.window_cols
            << " stride_rows" << params.row_stride;

    TensorShape padded_input_shape;
    OP_REQUIRES_OK(
        context, ShapeFromFormatWithStatus(transformed_input_data_format,
                                           batch_size, new_in_rows, new_in_cols,
                                           depth, &padded_input_shape));
    OP_REQUIRES_OK(context,
                   context->allocate_temp(DataTypeToEnum<T>::value,
                                          padded_input_shape, &padded_input));

    TensorShape transformed_and_padded_input_backprop_shape;
    OP_REQUIRES_OK(context, ShapeFromFormatWithStatus(
                                transformed_input_data_format, batch_size,
                                new_in_rows, new_in_cols, depth,
                                &transformed_and_padded_input_backprop_shape));
    OP_REQUIRES_OK(context, context->allocate_temp(
                                DataTypeToEnum<T>::value,
                                transformed_and_padded_input_backprop_shape,
                                &transformed_and_padded_input_backprop));

    input_pad_top = params.pad_top - common_padding_rows;
    input_pad_bottom = params.pad_bottom - common_padding_rows;
    input_pad_left = params.pad_left - common_padding_cols;
    input_pad_right = params.pad_right - common_padding_cols;

    bool in_bounds =
        FastBoundsCheck(input_pad_top, std::numeric_limits<int>::max()) &&
        FastBoundsCheck(input_pad_bottom, std::numeric_limits<int>::max()) &&
        FastBoundsCheck(input_pad_left, std::numeric_limits<int>::max()) &&
        FastBoundsCheck(input_pad_right, std::numeric_limits<int>::max());
    if (!in_bounds) {
      context->SetStatus(absl::InvalidArgumentError("Padding is too large."));
      return;
    }

    // PadInputWithNegativeInf functor requires input to be a const.
    const Tensor& const_transformed_input = transformed_input;
    OP_REQUIRES_OK(
        context,
        PadInputWithNegativeInf<T>()(
            context->eigen_device<GPUDevice>(),
            To32Bit(const_transformed_input.tensor<T, 4>()),
            static_cast<int>(input_pad_top), static_cast<int>(input_pad_bottom),
            static_cast<int>(input_pad_left), static_cast<int>(input_pad_right),
            To32Bit(padded_input.tensor<T, 4>()),
            transformed_input_data_format));

    transformed_input = padded_input;

    vertical_padding = common_padding_rows;
    horizontal_padding = common_padding_cols;
    VLOG(2) << "vertical padding set to: " << vertical_padding
            << " horizontal padding set to: " << horizontal_padding;
    tensor_in_rows = new_in_rows;
    tensor_in_cols = new_in_cols;
  } else {
    transformed_and_padded_input_backprop = transformed_input_backprop;
  }

  /// Get ready to call cudnn
  se::dnn::PoolingDescriptor pooling_desc;
  pooling_desc.set_pooling_mode(pooling_mode)
      .set_window_height(params.window_rows)
      .set_window_width(params.window_cols)
      .set_vertical_stride(params.row_stride)
      .set_horizontal_stride(params.col_stride)
      .set_vertical_padding(vertical_padding)
      .set_horizontal_padding(horizontal_padding)
      .set_propagate_nans(propagate_nans);

  se::dnn::BatchDescriptor orig_output_desc;
  orig_output_desc.set_count(params.tensor_in_batch)
      .set_height(params.out_height)
      .set_width(params.out_width)
      .set_feature_map_count(params.depth)
      .set_layout(data_layout);

  se::dnn::BatchDescriptor orig_input_desc;
  orig_input_desc.set_count(params.tensor_in_batch)
      .set_height(tensor_in_rows)
      .set_width(tensor_in_cols)
      .set_feature_map_count(params.depth)
      .set_layout(data_layout);

  auto orig_output_data =
      AsDeviceMemory(transformed_output.template flat<T>().data(),
                     transformed_output.template flat<T>().size());
  auto orig_input_data =
      AsDeviceMemory(transformed_input.template flat<T>().data(),
                     transformed_input.template flat<T>().size());
  auto output_backprop_data =
      AsDeviceMemory(transformed_output_backprop.template flat<T>().data(),
                     transformed_output_backprop.template flat<T>().size());
  auto input_backprop_data = AsDeviceMemory(
      transformed_and_padded_input_backprop.template flat<T>().data(),
      transformed_and_padded_input_backprop.template flat<T>().size());

  auto* stream = context->op_device_context()->stream();
  OP_REQUIRES(context, stream, absl::InternalError("No GPU stream available."));
  auto* dnn = stream->parent()->AsDnn();
  OP_REQUIRES(context, dnn != nullptr,
              absl::InternalError("No DNN support for stream."));

#if TENSORFLOW_USE_ROCM
  static int64 PoolingScratchSize = GetDnnWorkspaceLimit(
      // default value is in bytes despite the name of the environment variable
      "TF_CUDNN_WORKSPACE_LIMIT_IN_MB", 1LL << 32  // 4GB
  );

  DnnScratchAllocator scratch_allocator(PoolingScratchSize, context);
  OP_REQUIRES_OK(
      context,
      dnn->PoolBackward(stream, pooling_desc, GetNumericOptionsForCuDnn(),
                        orig_input_desc, orig_input_data, orig_output_desc,
                        orig_output_data, output_backprop_data,
                        &input_backprop_data, &scratch_allocator));
#else
  OP_REQUIRES_OK(context, dnn->PoolBackward(
                              stream, pooling_desc, GetNumericOptionsForCuDnn(),
                              orig_input_desc, orig_input_data,
                              orig_output_desc, orig_output_data,
                              output_backprop_data, &input_backprop_data));
#endif

  if (padding == EXPLICIT && (params.pad_top != params.pad_bottom ||
                              params.pad_left != params.pad_right)) {
    // Remove the padding that was added to the input shape above.
    functor::PadInput<GPUDevice, T, int, 4>()(
        context->eigen_device<GPUDevice>(),
        To32Bit(const_cast<const Tensor&>(transformed_and_padded_input_backprop)
                    .tensor<T, 4>()),
        {{static_cast<int>(-input_pad_top), static_cast<int>(-input_pad_left)}},
        {{static_cast<int>(-input_pad_bottom),
          static_cast<int>(-input_pad_right)}},
        To32Bit(transformed_input_backprop.template tensor<T, 4>()),
        transformed_input_data_format, T{});
  }

#if CUDNN_VERSION < 7300
  if (data_format == FORMAT_NHWC) {
    /// Transform the output data from NCHW back to NHWC.
    auto toConstTensor = [](const Tensor& x) -> const Tensor { return x; };
    functor::NCHWToNHWC<GPUDevice, T, 4>()(
        context->eigen_device<GPUDevice>(),
        toConstTensor(transformed_input_backprop).template tensor<T, 4>(),
        input_backprop->tensor<T, 4>());
  }
#endif  // CUDNN_VERSION < 7300
}

template <typename T>
void DnnPoolingGradOp<T>::Compute(
    OpKernelContext* context, se::dnn::PoolingMode pooling_mode,
    const std::vector<int32_t>& size, const std::vector<int32_t>& stride,
    Padding padding, std::vector<int64_t> explicit_paddings,
    TensorFormat data_format, const Tensor* tensor_in, const Tensor* tensor_out,
    const Tensor& out_backprop, const TensorShape& tensor_in_shape,
    bool propagate_nans) {
  Tensor* input_backprop = nullptr;
  OP_REQUIRES_OK(context,
                 context->allocate_output(0, tensor_in_shape, &input_backprop));
  DnnPoolingGradImpl<T>(context, pooling_mode, size, stride, padding,
                        explicit_paddings, data_format, tensor_in, tensor_out,
                        out_backprop, tensor_in_shape, propagate_nans,
                        input_backprop);
}

template <>
void DnnPoolingGradOp<Eigen::bfloat16>::Compute(
    OpKernelContext* context, se::dnn::PoolingMode pooling_mode,
    const std::vector<int32_t>& size, const std::vector<int32_t>& stride,
    Padding padding, std::vector<int64_t> explicit_paddings,
    TensorFormat data_format, const Tensor* tensor_in, const Tensor* tensor_out,
    const Tensor& out_backprop, const TensorShape& tensor_in_shape,
    bool propagate_nans) {
  Tensor* input_backprop = nullptr;
  OP_REQUIRES_OK(context,
                 context->allocate_output(0, tensor_in_shape, &input_backprop));
  auto* stream = context->op_device_context()->stream();
  const bool cast_to_float = !IsBF16SupportedInOps(stream);
  if (cast_to_float) {
    Tensor casted_tensor_in;
    Tensor casted_tensor_out;
    Tensor casted_out_backprop;
    Tensor casted_input_backprop;

    const GPUDevice& device = context->eigen_device<GPUDevice>();
    functor::CastFunctor<GPUDevice, float, Eigen::bfloat16> cast;
    if (tensor_in != nullptr) {
      OP_REQUIRES_OK(context,
                     context->allocate_temp(DT_FLOAT, tensor_in->shape(),
                                            &casted_tensor_in));
      cast(device, casted_tensor_in.template flat<float>(),
           tensor_in->template flat<Eigen::bfloat16>());
    }
    if (tensor_out != nullptr) {
      OP_REQUIRES_OK(context,
                     context->allocate_temp(DT_FLOAT, tensor_out->shape(),
                                            &casted_tensor_out));
      cast(device, casted_tensor_out.template flat<float>(),
           tensor_out->template flat<Eigen::bfloat16>());
    }
    OP_REQUIRES_OK(context,
                   context->allocate_temp(DT_FLOAT, out_backprop.shape(),
                                          &casted_out_backprop));
    cast(device, casted_out_backprop.template flat<float>(),
         out_backprop.template flat<Eigen::bfloat16>());

    OP_REQUIRES_OK(context,
                   context->allocate_temp(DT_FLOAT, input_backprop->shape(),
                                          &casted_input_backprop));

    DnnPoolingGradImpl<float>(
        context, pooling_mode, size, stride, padding, explicit_paddings,
        data_format, tensor_in != nullptr ? &casted_tensor_in : nullptr,
        tensor_out != nullptr ? &casted_tensor_out : nullptr,
        casted_out_backprop, tensor_in_shape, propagate_nans,
        &casted_input_backprop);

    functor::CastFunctor<GPUDevice, Eigen::bfloat16, float> cast_back;
    const Tensor& casted_input_backprop_const = casted_input_backprop;
    cast_back(device, input_backprop->template flat<Eigen::bfloat16>(),
              casted_input_backprop_const.template flat<float>());
    return;
  }
  DnnPoolingGradImpl<Eigen::bfloat16>(
      context, pooling_mode, size, stride, padding, explicit_paddings,
      data_format, tensor_in, tensor_out, out_backprop, tensor_in_shape,
      propagate_nans, input_backprop);
}

#define DEFINE_DNN_OPS(T)         \
  template class DnnPoolingOp<T>; \
  template class DnnPoolingGradOp<T>;
TF_CALL_GPU_NUMBER_TYPES(DEFINE_DNN_OPS)

#if CUDNN_VERSION >= 7300
template class DnnPoolingOp<qint8>;
#endif

#undef DEFINE_DNN_OPS

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

}  // namespace tensorflow
