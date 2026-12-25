/* Copyright 2018 The TensorFlow Authors. All Rights Reserved.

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

#define EIGEN_USE_THREADS

#include "tensorflow/core/kernels/searchsorted_op.h"

#include <algorithm>
#include <cstdint>
#include <functional>

#include "tensorflow/core/framework/bounds_check.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/kernels/fill_functor.h"
#include "tensorflow/core/lib/core/bits.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/platform/threadpool.h"
#include "tensorflow/core/platform/types.h"

namespace tensorflow {
typedef Eigen::ThreadPoolDevice CPUDevice;
typedef Eigen::GpuDevice GPUDevice;

namespace functor {

// Comparator that establishes a strict total order consistent with NaN being
// the largest value.  Without it, IEEE 754 NaN comparisons are all false and
// lower_bound/upper_bound misplace NaN at position 0 instead of the end.
template <typename T>
struct NanAwareCompare {
  bool operator()(const T& a, const T& b) const {
    if (a < b) return true;
    if constexpr (!Eigen::NumTraits<T>::IsInteger) {
      return !Eigen::numext::isnan(a) && Eigen::numext::isnan(b);
    }
    return false;
  }
};

namespace {

template <bool IsUpper, typename T, typename OutType>
inline OutType SearchOne(const T* base, int64_t n, const T& value) {
  const T* it =
      IsUpper ? std::upper_bound(base, base + n, value, NanAwareCompare<T>())
              : std::lower_bound(base, base + n, value, NanAwareCompare<T>());
  return static_cast<OutType>(it - base);
}

// Runs 4 branchless binary searches in lockstep over sorted rows of length n
// (n >= 1) to hide load and cache latency. If SameRow is true, all 4 queries
// search base[0..n); otherwise query k searches (base + k * n)[0..n).
//
// NaNs sort last: for non-NaN queries, plain < / <= already return false
// against trailing NaNs (matching NanAwareCompare). Fall back to SearchOne if
// any query is NaN.
template <bool IsUpper, bool SameRow, typename T, typename OutType>
inline void SearchFour(const T* base, int64_t n, const T* values,
                       OutType* output) {
  const T v[4] = {values[0], values[1], values[2], values[3]};
  auto row_for = [&](int k) { return SameRow ? base : base + k * n; };
  if constexpr (!Eigen::NumTraits<T>::IsInteger) {
    bool any_nan = false;
    for (int k = 0; k < 4; ++k) any_nan |= Eigen::numext::isnan(v[k]);
    if (any_nan) {
      for (int k = 0; k < 4; ++k) {
        output[k] = SearchOne<IsUpper, T, OutType>(row_for(k), n, v[k]);
      }
      return;
    }
  }
  auto cmp = [](T x, T val) { return IsUpper ? x <= val : x < val; };
  const T* it[4] = {row_for(0), row_for(1), row_for(2), row_for(3)};
  for (int64_t len = n; len > 1;) {
    const int64_t half = len >> 1;
    for (int k = 0; k < 4; ++k) {
      const T* mid = it[k] + half;
      // Prevent Clang from turning the cmov back into a branch on x86.
#if defined(__clang__)
      it[k] = __builtin_unpredictable(cmp(*mid, v[k])) ? mid : it[k];
#else
      it[k] = cmp(*mid, v[k]) ? mid : it[k];
#endif
    }
    len -= half;
  }
  for (int k = 0; k < 4; ++k) {
    output[k] = static_cast<OutType>((it[k] - row_for(k)) + cmp(*it[k], v[k]));
  }
}

template <bool IsUpper, typename T, typename OutType>
void SearchSortedCompute(OpKernelContext* context, const T* sorted_inputs,
                         const T* values, int64_t batch_size,
                         int64_t num_inputs, int64_t num_values,
                         OutType* output) {
  const int64_t total_values = batch_size * num_values;
  if (total_values == 0) return;
  // OpKernel returns early on empty sorted_inputs, so num_inputs >= 1 here.
  auto work_fn = [=](int64_t first, int64_t last) {
    if (num_values == 1) {
      const T* row = sorted_inputs + first * num_inputs;
      int64_t pos = first;
      for (; last - pos >= 4; pos += 4, row += 4 * num_inputs) {
        SearchFour<IsUpper, /*SameRow=*/false>(row, num_inputs, values + pos,
                                               output + pos);
      }
      for (; pos < last; ++pos, row += num_inputs) {
        output[pos] =
            SearchOne<IsUpper, T, OutType>(row, num_inputs, values[pos]);
      }
      return;
    }
    const T* row = sorted_inputs + (first / num_values) * num_inputs;
    int64_t col = first % num_values;
    for (int64_t pos = first; pos < last; row += num_inputs, col = 0) {
      const int64_t end = std::min(last, pos + num_values - col);
      for (; end - pos >= 4; pos += 4) {
        SearchFour<IsUpper, /*SameRow=*/true>(row, num_inputs, values + pos,
                                              output + pos);
      }
      for (; pos < end; ++pos) {
        output[pos] =
            SearchOne<IsUpper, T, OutType>(row, num_inputs, values[pos]);
      }
    }
  };
  const auto& threads = *(context->device()->tensorflow_cpu_worker_threads());
  // Approximate ~2 cycles per binary-search step; skip the out-of-line
  // ThreadPool::ParallelFor / std::function call below Eigen's kStartupCycles
  // (100000), where Eigen would run inline anyway.
  constexpr int64_t kMinParallelCost = 100000;
  const int64_t cost_per_value =
      2 * (Log2Ceiling64(static_cast<uint64_t>(num_inputs)) + 1);
  if (threads.num_threads <= 1 ||
      total_values < kMinParallelCost / cost_per_value) {
    work_fn(0, total_values);
  } else {
    threads.workers->ParallelFor(total_values, cost_per_value,
                                 std::ref(work_fn));
  }
}

}  // namespace

template <typename T, typename OutType>
struct UpperBoundFunctor<CPUDevice, T, OutType> {
  static absl::Status Compute(
      OpKernelContext* context,
      const typename TTypes<T, 1>::ConstTensor& sorted_inputs,
      const typename TTypes<T, 1>::ConstTensor& values, int64_t batch_size,
      int64_t num_inputs, int64_t num_values,
      typename TTypes<OutType, 1>::Tensor* output) {
    SearchSortedCompute</*IsUpper=*/true>(context, sorted_inputs.data(),
                                          values.data(), batch_size, num_inputs,
                                          num_values, output->data());
    return absl::OkStatus();
  }
};

template <typename T, typename OutType>
struct LowerBoundFunctor<CPUDevice, T, OutType> {
  static absl::Status Compute(
      OpKernelContext* context,
      const typename TTypes<T, 1>::ConstTensor& sorted_inputs,
      const typename TTypes<T, 1>::ConstTensor& values, int64_t batch_size,
      int64_t num_inputs, int64_t num_values,
      typename TTypes<OutType, 1>::Tensor* output) {
    SearchSortedCompute</*IsUpper=*/false>(
        context, sorted_inputs.data(), values.data(), batch_size, num_inputs,
        num_values, output->data());
    return absl::OkStatus();
  }
};
}  // namespace functor

template <typename Device, typename T, typename OutType>
class UpperBoundOp : public OpKernel {
 public:
  explicit UpperBoundOp(OpKernelConstruction* ctx) : OpKernel(ctx) {}

  void Compute(OpKernelContext* ctx) override {
    const Tensor& sorted_inputs_t = ctx->input(0);
    const Tensor& values_t = ctx->input(1);

    // Inputs must be a matrix
    // This replicates the shape requirements for the op in array_ops.cc
    OP_REQUIRES(
        ctx, sorted_inputs_t.shape().dims() == 2,
        absl::InvalidArgumentError(absl::StrCat(
            "Shape must be rank 2 but is rank ", sorted_inputs_t.shape().dims(),
            " for "
            "`sorted_inputs` argument")));
    // Values must be a matrix
    // This replicates the shape requirements for the op in array_ops.cc
    OP_REQUIRES(ctx, values_t.shape().dims() == 2,
                absl::InvalidArgumentError(absl::StrCat(
                    "Shape must be rank 2 but is rank ",
                    values_t.shape().dims(), " for `values` argument")));
    // must have same batch dim_size for both
    OP_REQUIRES(ctx, sorted_inputs_t.dim_size(0) == values_t.dim_size(0),
                absl::Status(absl::StatusCode::kInvalidArgument,
                             "Leading dim_size of both tensors must match."));

    // this is required because we do indexing in int32 on the GPU
    OP_REQUIRES(ctx, values_t.NumElements() < std::numeric_limits<int>::max(),
                absl::Status(absl::StatusCode::kInvalidArgument,
                             "values tensor size must less than INT_MAX"));

    Tensor* output_t;
    OP_REQUIRES_OK(ctx, ctx->allocate_output(0, values_t.shape(), &output_t));

    if (output_t->dtype() == DT_INT32) {
      OP_REQUIRES(ctx,
                  FastBoundsCheck(sorted_inputs_t.dim_size(1),
                                  std::numeric_limits<int>::max()),
                  absl::InvalidArgumentError(
                      absl::StrCat("trailing dim_size must less than "
                                   "INT_MAX for int32 output type, was ",
                                   sorted_inputs_t.dim_size(1))));
    }

    auto output = output_t->template flat<OutType>();
    const auto sorted_inputs = sorted_inputs_t.template flat<T>();
    const auto values = values_t.template flat<T>();

    // For empty inputs, all values will be placed at the zeroth position.
    if (sorted_inputs.size() == 0) {
      functor::SetZeroFunctor<Device, OutType> set_zero;
      set_zero(ctx->eigen_device<Device>(), output);
      return;
    }

    OP_REQUIRES_OK(
        ctx, functor::UpperBoundFunctor<Device, T, OutType>::Compute(
                 ctx, sorted_inputs, values, sorted_inputs_t.dim_size(0),
                 sorted_inputs_t.dim_size(1), values_t.dim_size(1), &output));
  }
};

template <typename Device, typename T, typename OutType>
class LowerBoundOp : public OpKernel {
 public:
  explicit LowerBoundOp(OpKernelConstruction* ctx) : OpKernel(ctx) {}

  void Compute(OpKernelContext* ctx) override {
    const Tensor& sorted_inputs_t = ctx->input(0);
    const Tensor& values_t = ctx->input(1);

    // Inputs must be a matrix
    // This replicates the shape requirements for the op in array_ops.cc
    OP_REQUIRES(
        ctx, sorted_inputs_t.shape().dims() == 2,
        absl::InvalidArgumentError(absl::StrCat(
            "Shape must be rank 2 but is rank ", sorted_inputs_t.shape().dims(),
            " for "
            "`sorted_inputs` argument")));
    // Values must be a matrix
    // This replicates the shape requirements for the op in array_ops.cc
    OP_REQUIRES(ctx, values_t.shape().dims() == 2,
                absl::InvalidArgumentError(absl::StrCat(
                    "Shape must be rank 2 but is rank ",
                    values_t.shape().dims(), " for `values` argument")));
    // must have same batch dim_size for both
    OP_REQUIRES(ctx, sorted_inputs_t.dim_size(0) == values_t.dim_size(0),
                absl::Status(absl::StatusCode::kInvalidArgument,
                             "Leading dim_size of both tensors must match."));

    // this is required because we do indexing in int32 on the GPU
    OP_REQUIRES(ctx, values_t.NumElements() < std::numeric_limits<int>::max(),
                absl::Status(absl::StatusCode::kInvalidArgument,
                             "values tensor size must less than INT_MAX"));

    Tensor* output_t;
    OP_REQUIRES_OK(ctx, ctx->allocate_output(0, values_t.shape(), &output_t));

    if (output_t->dtype() == DT_INT32) {
      OP_REQUIRES(ctx,
                  FastBoundsCheck(sorted_inputs_t.dim_size(1),
                                  std::numeric_limits<int>::max()),
                  absl::InvalidArgumentError(
                      absl::StrCat("trailing dim_size must less than "
                                   "INT_MAX for int32 output type, was ",
                                   sorted_inputs_t.dim_size(1))));
    }

    auto output = output_t->template flat<OutType>();
    const auto sorted_inputs = sorted_inputs_t.template flat<T>();
    const auto values = values_t.template flat<T>();

    // For empty inputs, all values will be placed at the zeroth position.
    if (sorted_inputs.size() == 0) {
      functor::SetZeroFunctor<Device, OutType> set_zero;
      set_zero(ctx->eigen_device<Device>(), output);
      return;
    }

    OP_REQUIRES_OK(
        ctx, functor::LowerBoundFunctor<Device, T, OutType>::Compute(
                 ctx, sorted_inputs, values, sorted_inputs_t.dim_size(0),
                 sorted_inputs_t.dim_size(1), values_t.dim_size(1), &output));
  }
};

#define REGISTER_KERNELS(type)                                    \
  REGISTER_KERNEL_BUILDER(Name("UpperBound")                      \
                              .Device(DEVICE_CPU)                 \
                              .TypeConstraint<type>("T")          \
                              .TypeConstraint<int32>("out_type"), \
                          UpperBoundOp<CPUDevice, type, int32>);

TF_CALL_REAL_NUMBER_TYPES(REGISTER_KERNELS);
#undef REGISTER_KERNELS

#define REGISTER_KERNELS(type)                                      \
  REGISTER_KERNEL_BUILDER(Name("UpperBound")                        \
                              .Device(DEVICE_CPU)                   \
                              .TypeConstraint<type>("T")            \
                              .TypeConstraint<int64_t>("out_type"), \
                          UpperBoundOp<CPUDevice, type, int64>);

TF_CALL_REAL_NUMBER_TYPES(REGISTER_KERNELS);
#undef REGISTER_KERNELS

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM

#define REGISTER_KERNELS(type)                                    \
  REGISTER_KERNEL_BUILDER(Name("UpperBound")                      \
                              .Device(DEVICE_GPU)                 \
                              .TypeConstraint<type>("T")          \
                              .TypeConstraint<int32>("out_type"), \
                          UpperBoundOp<GPUDevice, type, int32>);

TF_CALL_REAL_NUMBER_TYPES(REGISTER_KERNELS);
#undef REGISTER_KERNELS

#define REGISTER_KERNELS(type)                                      \
  REGISTER_KERNEL_BUILDER(Name("UpperBound")                        \
                              .Device(DEVICE_GPU)                   \
                              .TypeConstraint<type>("T")            \
                              .TypeConstraint<int64_t>("out_type"), \
                          UpperBoundOp<GPUDevice, type, int64>);

TF_CALL_REAL_NUMBER_TYPES(REGISTER_KERNELS);
#undef REGISTER_KERNELS

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM

#define REGISTER_KERNELS(type)                                    \
  REGISTER_KERNEL_BUILDER(Name("LowerBound")                      \
                              .Device(DEVICE_CPU)                 \
                              .TypeConstraint<type>("T")          \
                              .TypeConstraint<int32>("out_type"), \
                          LowerBoundOp<CPUDevice, type, int32>);

TF_CALL_REAL_NUMBER_TYPES(REGISTER_KERNELS);
#undef REGISTER_KERNELS

#define REGISTER_KERNELS(type)                                      \
  REGISTER_KERNEL_BUILDER(Name("LowerBound")                        \
                              .Device(DEVICE_CPU)                   \
                              .TypeConstraint<type>("T")            \
                              .TypeConstraint<int64_t>("out_type"), \
                          LowerBoundOp<CPUDevice, type, int64>);

TF_CALL_REAL_NUMBER_TYPES(REGISTER_KERNELS);
#undef REGISTER_KERNELS

#if GOOGLE_CUDA || TENSORFLOW_USE_ROCM

#define REGISTER_KERNELS(type)                                    \
  REGISTER_KERNEL_BUILDER(Name("LowerBound")                      \
                              .Device(DEVICE_GPU)                 \
                              .TypeConstraint<type>("T")          \
                              .TypeConstraint<int32>("out_type"), \
                          LowerBoundOp<GPUDevice, type, int32>);

TF_CALL_REAL_NUMBER_TYPES(REGISTER_KERNELS);
#undef REGISTER_KERNELS

#define REGISTER_KERNELS(type)                                      \
  REGISTER_KERNEL_BUILDER(Name("LowerBound")                        \
                              .Device(DEVICE_GPU)                   \
                              .TypeConstraint<type>("T")            \
                              .TypeConstraint<int64_t>("out_type"), \
                          LowerBoundOp<GPUDevice, type, int64>);

TF_CALL_REAL_NUMBER_TYPES(REGISTER_KERNELS);
#undef REGISTER_KERNELS

#endif  // GOOGLE_CUDA || TENSORFLOW_USE_ROCM
}  // namespace tensorflow
