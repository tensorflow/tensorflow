/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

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

// See docs in ../ops/math_ops.cc.

#define EIGEN_USE_THREADS

#include "tensorflow/core/kernels/bincount_op.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <new>
#include <type_traits>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/kernels/fill_functor.h"
#include "tensorflow/core/kernels/sparse_utils.h"
#include "tensorflow/core/lib/core/threadpool.h"
#include "tensorflow/core/platform/types.h"
#include "tensorflow/core/util/determinism.h"

namespace tensorflow {

using thread::ThreadPool;

typedef Eigen::ThreadPoolDevice CPUDevice;
typedef Eigen::GpuDevice GPUDevice;

constexpr int64_t kMaxGpuHistogramBins =
    std::numeric_limits<int32_t>::max() - 1024;

// Matches Eigen::TensorCostModel::kStartupCycles / Adaptive(8) cost so we
// stay single-threaded when Eigen would not parallelize anyway.
constexpr int64_t kMinParallelBincountElements = 12500;
// Matches Eigen::TensorCostModel::kPerThreadCycles / Adaptive(8) cost so each
// Fixed(1) shard performs enough work to amortize scheduling and merge cost.
constexpr int64_t kMinBincountElementsPerShard =
    kMinParallelBincountElements / 2;

namespace functor {

template <typename Tidx, typename T>
struct BincountFunctor<CPUDevice, Tidx, T, true> {
  static absl::Status Compute(OpKernelContext* context,
                              const typename TTypes<Tidx, 1>::ConstTensor& arr,
                              const typename TTypes<T, 1>::ConstTensor& weights,
                              typename TTypes<T, 1>::Tensor& output,
                              const Tidx num_bins) {
    Tensor all_nonneg_t;
    TF_RETURN_IF_ERROR(context->allocate_temp(
        DT_BOOL, TensorShape({}), &all_nonneg_t, AllocatorAttributes()));
    all_nonneg_t.scalar<bool>().device(context->eigen_cpu_device()) =
        (arr >= Tidx(0)).all();
    if (!all_nonneg_t.scalar<bool>()()) {
      return absl::InvalidArgumentError("Input arr must be non-negative!");
    }

    if (num_bins == 0) {
      return absl::OkStatus();
    }

    ThreadPool* thread_pool =
        context->device()->tensorflow_cpu_worker_threads()->workers;
    const Tidx* arr_data = arr.data();
    const int64_t arr_size = arr.size();
    T* output_data = output.data();

    // ThreadPoolInterface implementations like UnboundedThreadPool may report
    // NumThreads() == -1, and small/sparse inputs do not benefit from extra
    // parallel buffers.
    if (thread_pool->NumThreads() <= 1 ||
        arr_size < kMinParallelBincountElements ||
        arr_size <= static_cast<int64_t>(num_bins)) {
      output.setZero();
      for (int64_t i = 0; i < arr_size; ++i) {
        const Tidx value = arr_data[i];
        if (value < num_bins) {
          output_data[value] = T(1);
        }
      }
      return absl::OkStatus();
    }

    static_assert(
        sizeof(std::atomic<uint8_t>) == sizeof(uint8_t) &&
            alignof(std::atomic<uint8_t>) == alignof(uint8_t) &&
            std::is_trivially_destructible_v<std::atomic<uint8_t>>,
        "std::atomic<uint8_t> must be layout-compatible with uint8_t");
    Tensor seen_t;
    TF_RETURN_IF_ERROR(context->allocate_temp(
        DT_UINT8, TensorShape({static_cast<int64_t>(num_bins)}), &seen_t));
    uint8_t* seen_raw = seen_t.flat<uint8_t>().data();
    for (Tidx b = 0; b < num_bins; ++b) {
      new (seen_raw + b) std::atomic<uint8_t>(0);
    }
    auto seen_at = [seen_raw](Tidx idx) -> std::atomic<uint8_t>& {
      return *std::launder(
          reinterpret_cast<std::atomic<uint8_t>*>(seen_raw + idx));
    };
    thread_pool->ParallelFor(
        arr_size, thread::ThreadPool::SchedulingParams::Adaptive(8),
        [&](int64_t start_ind, int64_t limit_ind) {
          for (int64_t i = start_ind; i < limit_ind; ++i) {
            const Tidx value = arr_data[i];
            if (value < num_bins) {
              auto& slot = seen_at(value);
              if (slot.load(std::memory_order_relaxed) == 0) {
                slot.store(1, std::memory_order_relaxed);
              }
            }
          }
        });
    for (Tidx b = 0; b < num_bins; ++b) {
      output_data[b] = seen_at(b).load(std::memory_order_relaxed) ? T(1) : T(0);
    }
    return absl::OkStatus();
  }
};

template <typename Tidx, typename T>
struct BincountFunctor<CPUDevice, Tidx, T, false> {
  static absl::Status Compute(OpKernelContext* context,
                              const typename TTypes<Tidx, 1>::ConstTensor& arr,
                              const typename TTypes<T, 1>::ConstTensor& weights,
                              typename TTypes<T, 1>::Tensor& output,
                              const Tidx num_bins) {
    Tensor all_nonneg_t;
    TF_RETURN_IF_ERROR(context->allocate_temp(
        DT_BOOL, TensorShape({}), &all_nonneg_t, AllocatorAttributes()));
    all_nonneg_t.scalar<bool>().device(context->eigen_cpu_device()) =
        (arr >= Tidx(0)).all();
    if (!all_nonneg_t.scalar<bool>()()) {
      return absl::InvalidArgumentError("Input arr must be non-negative!");
    }

    ThreadPool* thread_pool =
        context->device()->tensorflow_cpu_worker_threads()->workers;
    const Tidx* arr_data = arr.data();
    const int64_t arr_size = arr.size();
    const T* weight_data = weights.data();
    if (weights.size() && weights.size() != arr_size) {
      return absl::InvalidArgumentError(
          "Input indices and weights must have the same size.");
    }
    if (num_bins == 0) {
      return absl::OkStatus();
    }

    const int64_t num_threads = thread_pool->NumThreads();
    const int64_t num_bins_i64 = static_cast<int64_t>(num_bins);
    // Do not rely on CurrentThreadId() (some pools return -1 for all workers),
    // treat NumThreads() <= 1 (including -1) as single-threaded, and cap shard
    // count by per-shard work and arr_size / num_bins to avoid excess scratch
    // memory and merge overhead on small or sparse inputs.
    const int64_t num_shards =
        (num_threads <= 1)
            ? 1
            : std::min({num_threads, arr_size / kMinBincountElementsPerShard,
                        arr_size / num_bins_i64});
    if (num_shards <= 1) {
      output.setZero();
      T* output_data = output.data();
      if (weights.size()) {
        for (int64_t i = 0; i < arr_size; ++i) {
          const Tidx value = arr_data[i];
          if (value < num_bins) {
            output_data[value] += weight_data[i];
          }
        }
      } else {
        for (int64_t i = 0; i < arr_size; ++i) {
          const Tidx value = arr_data[i];
          if (value < num_bins) {
            // Complex numbers don't support "++".
            output_data[value] += T(1);
          }
        }
      }
      return absl::OkStatus();
    }

    TensorShape partial_bins_shape;
    TF_RETURN_IF_ERROR(TensorShape::BuildTensorShape({num_shards, num_bins_i64},
                                                     &partial_bins_shape));
    Tensor partial_bins_t;
    TF_RETURN_IF_ERROR(context->allocate_temp(
        DataTypeToEnum<T>::value, partial_bins_shape, &partial_bins_t));
    T* partial_bins_data = partial_bins_t.flat<T>().data();

    const bool has_weights = weights.size() > 0;
    const int64_t base_chunk = arr_size / num_shards;
    const int64_t remainder = arr_size % num_shards;

    thread_pool->ParallelFor(
        num_shards, thread::ThreadPool::SchedulingParams::Fixed(1),
        [&](int64_t start_shard, int64_t limit_shard) {
          for (int64_t shard = start_shard; shard < limit_shard; ++shard) {
            T* local_data = partial_bins_data + shard * num_bins_i64;
            std::fill_n(local_data, num_bins_i64, T(0));
            const int64_t start_ind =
                shard * base_chunk + std::min(shard, remainder);
            const int64_t limit_ind =
                start_ind + base_chunk + (shard < remainder ? 1 : 0);
            if (has_weights) {
              for (int64_t i = start_ind; i < limit_ind; ++i) {
                const Tidx value = arr_data[i];
                if (value < num_bins) {
                  local_data[value] += weight_data[i];
                }
              }
            } else {
              for (int64_t i = start_ind; i < limit_ind; ++i) {
                const Tidx value = arr_data[i];
                if (value < num_bins) {
                  // Complex numbers don't support "++".
                  local_data[value] += T(1);
                }
              }
            }
          }
        });

    // Reduce partial bins across bins in parallel, preserving shard summation
    // order for deterministic floating-point results.
    T* output_data = output.data();
    thread_pool->ParallelFor(
        num_bins_i64,
        thread::ThreadPool::SchedulingParams::Adaptive(num_shards * 4),
        [&](int64_t start_bin, int64_t limit_bin) {
          const T* first_row = partial_bins_data;
          for (int64_t b = start_bin; b < limit_bin; ++b) {
            output_data[b] = first_row[b];
          }
          for (int64_t shard = 1; shard < num_shards; ++shard) {
            const T* row = partial_bins_data + shard * num_bins_i64;
            for (int64_t b = start_bin; b < limit_bin; ++b) {
              output_data[b] += row[b];
            }
          }
        });
    return absl::OkStatus();
  }
};

template <typename Tidx, typename T, bool binary_output>
struct BincountReduceFunctor<CPUDevice, Tidx, T, binary_output> {
  static absl::Status Compute(OpKernelContext* context,
                              const typename TTypes<Tidx, 2>::ConstTensor& in,
                              const typename TTypes<T, 2>::ConstTensor& weights,
                              typename TTypes<T, 2>::Tensor& out,
                              const Tidx num_bins) {
    std::atomic<Tidx> err_neg_val{0};
    const int64_t num_rows = out.dimension(0);
    const int64_t num_cols = in.dimension(1);
    ThreadPool* thread_pool =
        context->device()->tensorflow_cpu_worker_threads()->workers;
    thread_pool->ParallelFor(
        num_rows, thread::ThreadPool::SchedulingParams::Adaptive(8),
        [&](int64_t start_row, int64_t end_row) {
          for (int64_t i = start_row; i < end_row; ++i) {
            for (int64_t j = 0; j < num_cols; ++j) {
              Tidx value = in(i, j);
              if (value < 0) {
                err_neg_val.store(value, std::memory_order_relaxed);
              } else if (value < num_bins) {
                if (binary_output) {
                  out(i, value) = T(1);
                } else {
                  if (weights.size()) {
                    out(i, value) += weights(i, j);
                  } else {
                    out(i, value) += T(1);
                  }
                }
              }
            }
          }
        });

    const Tidx neg_val = err_neg_val.load(std::memory_order_relaxed);
    if (neg_val < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Input 'in' must be non-negative! Negative input value found: ",
          neg_val));
    }

    return absl::OkStatus();
  }
};

}  // namespace functor

template <typename Device, typename T>
class BincountOp : public OpKernel {
 public:
  explicit BincountOp(OpKernelConstruction* ctx) : OpKernel(ctx) {}

  void Compute(OpKernelContext* ctx) override {
    const Tensor& arr_t = ctx->input(0);
    const Tensor& size_tensor = ctx->input(1);
    OP_REQUIRES(ctx, size_tensor.dims() == 0,
                absl::InvalidArgumentError(absl::StrCat(
                    "Shape must be rank 0 but is rank ", size_tensor.dims())));
    int32_t size = size_tensor.scalar<int32_t>()();
    OP_REQUIRES(ctx, size >= 0,
                absl::InvalidArgumentError(
                    absl::StrCat("size (", size, ") must be non-negative")));
    if (std::is_same_v<Device, GPUDevice>) {
      OP_REQUIRES(ctx, size <= kMaxGpuHistogramBins,
                  absl::InvalidArgumentError(
                      absl::StrCat("size (", size, ") must be at most ",
                                   kMaxGpuHistogramBins, " on GPU")));
      OP_REQUIRES(ctx,
                  arr_t.NumElements() <= std::numeric_limits<int32_t>::max(),
                  absl::InvalidArgumentError(absl::StrCat(
                      "Bincount on GPU supports at most ",
                      std::numeric_limits<int32_t>::max(),
                      " input values, got ", arr_t.NumElements())));
    }

    const Tensor& weights_t = ctx->input(2);
    const auto arr = arr_t.flat<int32_t>();
    const auto weights = weights_t.flat<T>();
    Tensor* output_t;
    OP_REQUIRES_OK(ctx,
                   ctx->allocate_output(0, TensorShape({size}), &output_t));
    auto output = output_t->flat<T>();
    OP_REQUIRES_OK(ctx,
                   functor::BincountFunctor<Device, int32_t, T, false>::Compute(
                       ctx, arr, weights, output, size));
  }
};

#define REGISTER_KERNELS(type)                                       \
  REGISTER_KERNEL_BUILDER(                                           \
      Name("Bincount").Device(DEVICE_CPU).TypeConstraint<type>("T"), \
      BincountOp<CPUDevice, type>)

TF_CALL_NUMBER_TYPES(REGISTER_KERNELS);
#undef REGISTER_KERNELS

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM

#define REGISTER_KERNELS(type)                            \
  REGISTER_KERNEL_BUILDER(Name("Bincount")                \
                              .Device(DEVICE_GPU)         \
                              .HostMemory("size")         \
                              .TypeConstraint<type>("T"), \
                          BincountOp<GPUDevice, type>)

TF_CALL_int32(REGISTER_KERNELS);
TF_CALL_float(REGISTER_KERNELS);
#undef REGISTER_KERNELS

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

template <typename Device, typename Tidx, typename T>
class DenseBincountOp : public OpKernel {
 public:
  explicit DenseBincountOp(OpKernelConstruction* ctx) : OpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("binary_output", &binary_output_));
    if (std::is_same<Device, GPUDevice>::value) {
      OP_REQUIRES(
          ctx, !OpDeterminismRequired(),
          absl::UnimplementedError(
              "Determinism is not yet supported in GPU implementation of "
              "DenseBincount."));
    }
  }

  void Compute(OpKernelContext* ctx) override {
    const Tensor& data = ctx->input(0);
    OP_REQUIRES(ctx, data.dims() <= 2,
                absl::InvalidArgumentError(absl::StrCat(
                    "Shape must be at most rank 2 but is rank ", data.dims())));

    const Tensor& size_t = ctx->input(1);
    const Tensor& weights = ctx->input(2);

    OP_REQUIRES(ctx, size_t.dims() == 0,
                absl::InvalidArgumentError(absl::StrCat(
                    "Shape must be rank 0 but is rank ", size_t.dims())));
    OP_REQUIRES(ctx,
                weights.shape() == data.shape() || weights.NumElements() == 0,
                absl::InvalidArgumentError(absl::StrCat(
                    "`weights` must be the same shape as `arr` or a length-0 "
                    "`Tensor`, in which case it acts as all weights equal to "
                    "1. Received ",
                    weights.shape().DebugString())));

    Tidx size = size_t.scalar<Tidx>()();
    OP_REQUIRES(ctx, size >= 0,
                absl::InvalidArgumentError(
                    absl::StrCat("size (", size, ") must be non-negative")));

    if (std::is_same_v<Device, GPUDevice>) {
      OP_REQUIRES(ctx,
                  data.NumElements() <= std::numeric_limits<int32_t>::max(),
                  absl::InvalidArgumentError(
                      absl::StrCat("Bincount on GPU supports at most ",
                                   std::numeric_limits<int32_t>::max(),
                                   " input values, got ", data.NumElements())));
    }
    Tensor* out_t;
    functor::SetZeroFunctor<Device, T> fill;
    if (data.dims() <= 1) {
      if (std::is_same_v<Device, GPUDevice> && !binary_output_) {
        OP_REQUIRES(ctx, size <= kMaxGpuHistogramBins,
                    absl::InvalidArgumentError(
                        absl::StrCat("size (", size, ") must be at most ",
                                     kMaxGpuHistogramBins, " on GPU")));
      }
      OP_REQUIRES_OK(ctx, ctx->allocate_output(0, TensorShape({size}), &out_t));
      auto out = out_t->flat<T>();
      fill(ctx->eigen_device<Device>(), out);
      if (binary_output_) {
        OP_REQUIRES_OK(
            ctx, functor::BincountFunctor<Device, Tidx, T, true>::Compute(
                     ctx, data.flat<Tidx>(), weights.flat<T>(), out, size));
      } else {
        OP_REQUIRES_OK(
            ctx, functor::BincountFunctor<Device, Tidx, T, false>::Compute(
                     ctx, data.flat<Tidx>(), weights.flat<T>(), out, size));
      }
    } else if (data.dims() == 2) {
      const int64_t num_rows = data.dim_size(0);
      auto weight_matrix =
          (weights.NumElements() == 0)
              ? weights.shaped<T, 2>(absl::InlinedVector<int64_t, 2UL>(2, 0))
              : weights.matrix<T>();
      TensorShape output_shape;
      OP_REQUIRES_OK(
          ctx, TensorShape::BuildTensorShape(
                   {num_rows, static_cast<int64_t>(size)}, &output_shape));
      OP_REQUIRES_OK(ctx, ctx->allocate_output(0, output_shape, &out_t));
      auto out = out_t->matrix<T>();
      fill(ctx->eigen_device<Device>(), out_t->flat<T>());
      if (binary_output_) {
        OP_REQUIRES_OK(
            ctx, functor::BincountReduceFunctor<Device, Tidx, T, true>::Compute(
                     ctx, data.matrix<Tidx>(), weight_matrix, out, size));
      } else {
        OP_REQUIRES_OK(
            ctx,
            functor::BincountReduceFunctor<Device, Tidx, T, false>::Compute(
                ctx, data.matrix<Tidx>(), weight_matrix, out, size));
      }
    }
  }

 private:
  bool binary_output_;
};

#define REGISTER_KERNELS(Tidx, T)                            \
  REGISTER_KERNEL_BUILDER(Name("DenseBincount")              \
                              .Device(DEVICE_CPU)            \
                              .TypeConstraint<T>("T")        \
                              .TypeConstraint<Tidx>("Tidx"), \
                          DenseBincountOp<CPUDevice, Tidx, T>);
#define REGISTER_CPU_KERNELS(T) \
  REGISTER_KERNELS(int32, T);   \
  REGISTER_KERNELS(int64_t, T);

TF_CALL_NUMBER_TYPES(REGISTER_CPU_KERNELS);
#undef REGISTER_CPU_KERNELS
#undef REGISTER_KERNELS

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM

#define REGISTER_KERNELS(Tidx, T)                            \
  REGISTER_KERNEL_BUILDER(Name("DenseBincount")              \
                              .Device(DEVICE_GPU)            \
                              .HostMemory("size")            \
                              .TypeConstraint<T>("T")        \
                              .TypeConstraint<Tidx>("Tidx"), \
                          DenseBincountOp<GPUDevice, Tidx, T>);
#define REGISTER_GPU_KERNELS(T) \
  REGISTER_KERNELS(int32, T);   \
  REGISTER_KERNELS(int64_t, T);

TF_CALL_int32(REGISTER_GPU_KERNELS);
TF_CALL_float(REGISTER_GPU_KERNELS);
#undef REGISTER_GPU_KERNELS
#undef REGISTER_KERNELS

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

template <typename Device, typename Tidx, typename T>
class SparseBincountOp : public OpKernel {
 public:
  explicit SparseBincountOp(OpKernelConstruction* ctx) : OpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("binary_output", &binary_output_));
  }

  void Compute(OpKernelContext* ctx) override {
    const Tensor& indices = ctx->input(0);
    const Tensor& values = ctx->input(1);
    const auto values_flat = values.flat<Tidx>();
    const Tensor& dense_shape = ctx->input(2);
    const Tensor& size_t = ctx->input(3);
    const auto weights = ctx->input(4).flat<T>();
    const int64_t weights_size = weights.size();

    OP_REQUIRES(ctx, size_t.dims() == 0,
                absl::InvalidArgumentError(absl::StrCat(
                    "Shape must be rank 0 but is rank ", size_t.dims())));
    Tidx size = size_t.scalar<Tidx>()();
    OP_REQUIRES(ctx, size >= 0,
                absl::InvalidArgumentError(
                    absl::StrCat("size (", size, ") must be non-negative")));
    OP_REQUIRES_OK(ctx, sparse_utils::ValidateSparseTensor<int64_t>(
                            indices, values, dense_shape,
                            sparse_utils::IndexValidation::kUnordered));

    // The 2-D path below reads `weights(i)` with the value index `i`, so a
    // `weights` shorter than `values` would read past its buffer. The 1-D
    // path and DenseBincount already enforce this; mirror it here.
    OP_REQUIRES(
        ctx, weights_size == 0 || weights_size == values.NumElements(),
        absl::InvalidArgumentError(absl::StrCat(
            "`weights` must be the same length as `values` or a length-0 "
            "`Tensor`, in which case it acts as all weights equal to 1. Got a "
            "length-",
            weights_size, " `weights` for ", values.NumElements(),
            " values.")));

    OP_REQUIRES(ctx, dense_shape.NumElements() > 0,
                absl::InvalidArgumentError(absl::StrCat(
                    "dense_shape must have at least 1 dimension, got ",
                    dense_shape.NumElements())));

    bool is_1d = dense_shape.NumElements() == 1;

    Tensor* out_t;
    functor::SetZeroFunctor<Device, T> fill;
    if (is_1d) {
      OP_REQUIRES_OK(ctx, ctx->allocate_output(0, TensorShape({size}), &out_t));
      auto out = out_t->flat<T>();
      fill(ctx->eigen_device<Device>(), out);
      if (binary_output_) {
        OP_REQUIRES_OK(ctx,
                       functor::BincountFunctor<Device, Tidx, T, true>::Compute(
                           ctx, values_flat, weights, out, size));
      } else {
        OP_REQUIRES_OK(
            ctx, functor::BincountFunctor<Device, Tidx, T, false>::Compute(
                     ctx, values_flat, weights, out, size));
      }
    } else {
      const auto shape = dense_shape.flat<int64_t>();
      const int64_t num_rows = shape(0);
      OP_REQUIRES_OK(
          ctx, ctx->allocate_output(0, TensorShape({num_rows, size}), &out_t));
      const auto out = out_t->matrix<T>();
      fill(ctx->eigen_device<Device>(), out_t->flat<T>());
      const auto indices_mat = indices.matrix<int64_t>();
      for (int64_t i = 0; i < indices_mat.dimension(0); ++i) {
        const int64_t batch = indices_mat(i, 0);
        const Tidx bin = values_flat(i);
        OP_REQUIRES(
            ctx, batch < out.dimension(0),
            errors::InvalidArgument("Index out of bound. `batch` (", batch,
                                    ") must be less than the dimension size (",
                                    out.dimension(0), ")."));
        if (0 <= bin && bin < size) {
          if (binary_output_) {
            out(batch, bin) = T(1);
          } else {
            if (weights_size) {
              out(batch, bin) += weights(i);
            } else {
              out(batch, bin) += T(1);
            }
          }
        }
      }
    }
  }

 private:
  bool binary_output_;
};

#define REGISTER_KERNELS(Tidx, T)                            \
  REGISTER_KERNEL_BUILDER(Name("SparseBincount")             \
                              .Device(DEVICE_CPU)            \
                              .TypeConstraint<T>("T")        \
                              .TypeConstraint<Tidx>("Tidx"), \
                          SparseBincountOp<CPUDevice, Tidx, T>);
#define REGISTER_CPU_KERNELS(T) \
  REGISTER_KERNELS(int32, T);   \
  REGISTER_KERNELS(int64_t, T);

TF_CALL_NUMBER_TYPES(REGISTER_CPU_KERNELS);
#undef REGISTER_CPU_KERNELS
#undef REGISTER_KERNELS

template <typename Device, typename Tidx, typename T>
class RaggedBincountOp : public OpKernel {
 public:
  explicit RaggedBincountOp(OpKernelConstruction* ctx) : OpKernel(ctx) {
    OP_REQUIRES_OK(ctx, ctx->GetAttr("binary_output", &binary_output_));
  }

  void Compute(OpKernelContext* ctx) override {
    const auto splits = ctx->input(0).flat<int64_t>();
    const auto values = ctx->input(1).flat<Tidx>();
    const Tensor& size_t = ctx->input(2);
    const auto weights = ctx->input(3).flat<T>();
    const int64_t weights_size = weights.size();

    OP_REQUIRES(ctx, size_t.dims() == 0,
                absl::InvalidArgumentError(absl::StrCat(
                    "Shape must be rank 0 but is rank ", size_t.dims())));
    Tidx size = size_t.scalar<Tidx>()();
    OP_REQUIRES(ctx, size >= 0,
                absl::InvalidArgumentError(
                    absl::StrCat("size (", size, ") must be non-negative")));

    int64_t num_values = values.size();
    int64_t batch_idx = 0;

    OP_REQUIRES(ctx, splits.size() > 0,
                absl::InvalidArgumentError("Splits must be non-empty"));

    int64_t num_rows = splits.size() - 1;

    OP_REQUIRES(ctx, splits(0) == 0,
                absl::InvalidArgumentError(absl::StrCat(
                    "Splits must start with 0, not with ", splits(0))));

    OP_REQUIRES(ctx, splits(num_rows) == num_values,
                absl::InvalidArgumentError(absl::StrCat(
                    "Splits must end with the number of values, got ",
                    splits(num_rows), " instead of ", num_values)));

    // The loop below reads `weights(idx)` with the value index `idx`, so a
    // `weights` shorter than `values` would read past its buffer. The 1-D
    // path and DenseBincount already enforce this; mirror it here.
    OP_REQUIRES(
        ctx, weights_size == 0 || weights_size == num_values,
        absl::InvalidArgumentError(absl::StrCat(
            "`weights` must be the same length as `values` or a length-0 "
            "`Tensor`, in which case it acts as all weights equal to 1. Got a "
            "length-",
            weights_size, " `weights` for ", num_values, " values.")));

    Tensor* out_t;
    OP_REQUIRES_OK(
        ctx, ctx->allocate_output(0, TensorShape({num_rows, size}), &out_t));
    functor::SetZeroFunctor<Device, T> fill;
    fill(ctx->eigen_device<Device>(), out_t->flat<T>());
    const auto out = out_t->matrix<T>();

    for (int64_t idx = 0; idx < num_values; ++idx) {
      while (idx >= splits(batch_idx)) {
        batch_idx++;
      }
      Tidx bin = values(idx);
      OP_REQUIRES(ctx, bin >= 0,
                  absl::InvalidArgumentError("Input must be non-negative"));
      if (bin < size) {
        if (binary_output_) {
          out(batch_idx - 1, bin) = T(1);
        } else {
          T value = (weights_size > 0) ? weights(idx) : T(1);
          out(batch_idx - 1, bin) += value;
        }
      }
    }
  }

 private:
  bool binary_output_;
};

#define REGISTER_KERNELS(Tidx, T)                            \
  REGISTER_KERNEL_BUILDER(Name("RaggedBincount")             \
                              .Device(DEVICE_CPU)            \
                              .TypeConstraint<T>("T")        \
                              .TypeConstraint<Tidx>("Tidx"), \
                          RaggedBincountOp<CPUDevice, Tidx, T>);
#define REGISTER_CPU_KERNELS(T) \
  REGISTER_KERNELS(int32, T);   \
  REGISTER_KERNELS(int64_t, T);

TF_CALL_NUMBER_TYPES(REGISTER_CPU_KERNELS);
#undef REGISTER_CPU_KERNELS
#undef REGISTER_KERNELS

}  // end namespace tensorflow
