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

#define EIGEN_USE_THREADS

#include <complex>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/types/span.h"
#include "benchmark/benchmark.h"  // from @com_google_benchmark
#include "unsupported/Eigen/CXX11/Tensor"  // from @eigen_archive
#include "tensorflow/core/framework/numeric_types.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/kernels/transpose_functor.h"
#include "tensorflow/core/lib/core/threadpool.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/platform/tstring.h"

namespace tensorflow {
namespace {

using CPUDevice = Eigen::ThreadPoolDevice;

struct TestDevice {
  explicit TestDevice(int num_threads)
      : pool(Env::Default(), "transpose_test", num_threads),
        device(pool.AsEigenThreadPool(), num_threads) {}
  thread::ThreadPool pool;
  CPUDevice device;
};

TensorShape PermutedShape(const TensorShape& in_shape,
                          absl::Span<const int32_t> perm) {
  TensorShape out_shape;
  for (int32_t p : perm) {
    out_shape.AddDim(in_shape.dim_size(p));
  }
  return out_shape;
}

template <typename T>
void FillSequential(Tensor* t) {
  auto flat = t->flat<T>();
  for (int64_t i = 0; i < flat.size(); ++i) {
    flat(i) = static_cast<T>(i % 251);
  }
}

template <>
void FillSequential<complex64>(Tensor* t) {
  auto flat = t->flat<complex64>();
  for (int64_t i = 0; i < flat.size(); ++i) {
    flat(i) = complex64(static_cast<float>(i % 251),
                        static_cast<float>((i * 3) % 251));
  }
}

template <>
void FillSequential<complex128>(Tensor* t) {
  auto flat = t->flat<complex128>();
  for (int64_t i = 0; i < flat.size(); ++i) {
    flat(i) = complex128(static_cast<double>(i % 251),
                         static_cast<double>((i * 3) % 251));
  }
}

template <>
void FillSequential<tstring>(Tensor* t) {
  auto flat = t->flat<tstring>();
  for (int64_t i = 0; i < flat.size(); ++i) {
    flat(i) = "s" + std::to_string(i);
  }
}

template <typename T>
T MaybeConj(const T& v, bool conjugate) {
  return v;
}

template <>
complex64 MaybeConj<complex64>(const complex64& v, bool conjugate) {
  return conjugate ? std::conj(v) : v;
}

template <>
complex128 MaybeConj<complex128>(const complex128& v, bool conjugate) {
  return conjugate ? std::conj(v) : v;
}

template <typename T>
void VerifyTranspose(const CPUDevice& device, const TensorShape& in_shape,
                     absl::Span<const int32_t> perm, bool conjugate = false) {
  Tensor in(DataTypeToEnum<T>::v(), in_shape);
  FillSequential<T>(&in);
  Tensor out(DataTypeToEnum<T>::v(), PermutedShape(in_shape, perm));

  absl::Status status = conjugate ? DoConjugateTranspose(device, in, perm, &out)
                                  : DoTranspose(device, in, perm, &out);
  ASSERT_TRUE(status.ok()) << status;

  const int ndims = in.dims();
  std::vector<int64_t> in_strides(ndims, 1);
  std::vector<int64_t> out_strides(ndims, 1);
  for (int i = ndims - 2; i >= 0; --i) {
    in_strides[i] = in_strides[i + 1] * in_shape.dim_size(i + 1);
    out_strides[i] = out_strides[i + 1] * out.shape().dim_size(i + 1);
  }

  auto in_flat = in.flat<T>();
  auto out_flat = out.flat<T>();
  for (int64_t o_idx = 0; o_idx < out_flat.size(); ++o_idx) {
    int64_t i_idx = 0;
    int64_t rem = o_idx;
    for (int i = 0; i < ndims; ++i) {
      int64_t coord = rem / out_strides[i];
      rem -= coord * out_strides[i];
      i_idx += coord * in_strides[perm[i]];
    }
    ASSERT_EQ(out_flat(o_idx), MaybeConj(in_flat(i_idx), conjugate))
        << "Mismatch at o_idx=" << o_idx;
  }
}

TEST(TransposeFunctorCpuTest, AllDtypesAndRanks) {
  for (int num_threads : {1, 4}) {
    TestDevice dev(num_threads);
    VerifyTranspose<uint8_t>(dev.device, {4, 17, 19, 3}, {0, 3, 1, 2});
    VerifyTranspose<uint8_t>(dev.device, {4, 3, 17, 19}, {0, 2, 3, 1});
    VerifyTranspose<uint16_t>(dev.device, {2, 31, 29, 16}, {0, 3, 1, 2});
    VerifyTranspose<uint16_t>(dev.device, {2, 16, 31, 29}, {0, 2, 3, 1});
    VerifyTranspose<float>(dev.device, {8, 33, 17}, {0, 2, 1});
    VerifyTranspose<float>(dev.device, {64, 65}, {1, 0});
    VerifyTranspose<int64_t>(dev.device, {2, 3, 4, 5, 6}, {4, 1, 3, 0, 2});
    VerifyTranspose<complex64>(dev.device, {3, 5, 7}, {2, 0, 1}, false);
    VerifyTranspose<complex64>(dev.device, {3, 5, 7}, {2, 0, 1}, true);
    VerifyTranspose<complex64>(dev.device, {5}, {0}, true);
    VerifyTranspose<complex128>(dev.device, {3, 5, 7}, {2, 0, 1}, false);
    VerifyTranspose<complex128>(dev.device, {3, 5, 7}, {2, 0, 1}, true);
    VerifyTranspose<tstring>(dev.device, {3, 4, 5}, {2, 0, 1});
    // Regression tests for GitHub issue #125665.
    VerifyTranspose<tstring>(dev.device, {}, {}, true);
    VerifyTranspose<tstring>(dev.device, {2}, {0}, true);
    VerifyTranspose<tstring>(dev.device, {0}, {0}, true);
    VerifyTranspose<complex128>(dev.device, {}, {}, true);
    // Rank > 8 (previously fell back to TransposeSimple).
    VerifyTranspose<uint16_t>(dev.device, {2, 2, 2, 2, 2, 2, 2, 2, 2},
                              {8, 7, 6, 5, 4, 3, 2, 1, 0});
    // Empty tensor and singleton dims.
    VerifyTranspose<uint16_t>(dev.device, {4, 0, 8, 3}, {0, 3, 1, 2});
    VerifyTranspose<uint16_t>(dev.device, {1, 7, 1, 5}, {3, 1, 0, 2});
    VerifyTranspose<float>(dev.device, {4, 5, 6}, {0, 1, 2});
  }
}

TEST(TransposeFunctorCpuTest, LargeMultiThreaded) {
  TestDevice dev(8);
  VerifyTranspose<uint16_t>(dev.device, {4, 128, 128, 32}, {0, 3, 1, 2});
  VerifyTranspose<uint8_t>(dev.device, {4, 3, 512, 512}, {0, 2, 3, 1});
  VerifyTranspose<float>(dev.device, {4, 64, 64, 64}, {0, 3, 1, 2});
  // Below 2 MiB threshold: stays single-threaded on an 8-thread device.
  VerifyTranspose<uint8_t>(dev.device, {4, 128, 128, 3}, {0, 3, 1, 2});
}

TEST(TransposeFunctorCpuTest, ConcurrentCalls) {
  TestDevice dev(4);
  std::vector<std::unique_ptr<Thread>> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back(
        Env::Default()->StartThread({}, "transpose_concurrent", [&dev, t]() {
          for (int iter = 0; iter < 10; ++iter) {
            VerifyTranspose<uint16_t>(dev.device, {2, 16 + t, 17, 8},
                                      {0, 3, 1, 2});
            VerifyTranspose<uint8_t>(dev.device, {2, 16, 17 + t, 3},
                                     {0, 3, 1, 2});
          }
        }));
  }
  threads.clear();
}

template <typename T>
void RunTransposeBenchmark(::benchmark::State& state,
                           const TensorShape& in_shape,
                           const std::vector<int32_t>& perm, int num_threads) {
  TestDevice dev(num_threads);
  Tensor in(DataTypeToEnum<T>::v(), in_shape);
  FillSequential<T>(&in);
  Tensor out(DataTypeToEnum<T>::v(), PermutedShape(in_shape, perm));

  // Warm up plan cache.
  CHECK_OK(DoTranspose(dev.device, in, perm, &out));

  for (auto _ : state) {
    CHECK_OK(DoTranspose(dev.device, in, perm, &out));
    ::benchmark::DoNotOptimize(out.data());
  }
  state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) *
                          in.TotalBytes() * 2);
}

void BM_Waymo4D_U16_NHWC2NCHW_1T(::benchmark::State& state) {
  RunTransposeBenchmark<uint16_t>(state, {4, 256, 256, 32}, {0, 3, 1, 2}, 1);
}
BENCHMARK(BM_Waymo4D_U16_NHWC2NCHW_1T)->UseRealTime();

void BM_Waymo4D_U16_NHWC2NCHW_8T(::benchmark::State& state) {
  RunTransposeBenchmark<uint16_t>(state, {4, 256, 256, 32}, {0, 3, 1, 2}, 8);
}
BENCHMARK(BM_Waymo4D_U16_NHWC2NCHW_8T)->UseRealTime();

void BM_Waymo4D_U16_NCHW2NHWC_1T(::benchmark::State& state) {
  RunTransposeBenchmark<uint16_t>(state, {4, 32, 256, 256}, {0, 2, 3, 1}, 1);
}
BENCHMARK(BM_Waymo4D_U16_NCHW2NHWC_1T)->UseRealTime();

void BM_Waymo4D_U16_NCHW2NHWC_8T(::benchmark::State& state) {
  RunTransposeBenchmark<uint16_t>(state, {4, 32, 256, 256}, {0, 2, 3, 1}, 8);
}
BENCHMARK(BM_Waymo4D_U16_NCHW2NHWC_8T)->UseRealTime();

void BM_Waymo4D_U8_RGB_NHWC2NCHW_1T(::benchmark::State& state) {
  RunTransposeBenchmark<uint8_t>(state, {8, 256, 256, 3}, {0, 3, 1, 2}, 1);
}
BENCHMARK(BM_Waymo4D_U8_RGB_NHWC2NCHW_1T)->UseRealTime();

void BM_Waymo4D_U8_RGB_NHWC2NCHW_8T(::benchmark::State& state) {
  RunTransposeBenchmark<uint8_t>(state, {8, 256, 256, 3}, {0, 3, 1, 2}, 8);
}
BENCHMARK(BM_Waymo4D_U8_RGB_NHWC2NCHW_8T)->UseRealTime();

void BM_Waymo4D_U8_RGB_NCHW2NHWC_1T(::benchmark::State& state) {
  RunTransposeBenchmark<uint8_t>(state, {8, 3, 256, 256}, {0, 2, 3, 1}, 1);
}
BENCHMARK(BM_Waymo4D_U8_RGB_NCHW2NHWC_1T)->UseRealTime();

void BM_Waymo4D_U8_RGB_NCHW2NHWC_8T(::benchmark::State& state) {
  RunTransposeBenchmark<uint8_t>(state, {8, 3, 256, 256}, {0, 2, 3, 1}, 8);
}
BENCHMARK(BM_Waymo4D_U8_RGB_NCHW2NHWC_8T)->UseRealTime();

void BM_YouTube3D_F32_021_1T(::benchmark::State& state) {
  RunTransposeBenchmark<float>(state, {256, 128, 64}, {0, 2, 1}, 1);
}
BENCHMARK(BM_YouTube3D_F32_021_1T)->UseRealTime();

void BM_YouTube3D_F32_021_8T(::benchmark::State& state) {
  RunTransposeBenchmark<float>(state, {256, 128, 64}, {0, 2, 1}, 8);
}
BENCHMARK(BM_YouTube3D_F32_021_8T)->UseRealTime();

void BM_Matrix2D_U16_2048_1T(::benchmark::State& state) {
  RunTransposeBenchmark<uint16_t>(state, {2048, 2048}, {1, 0}, 1);
}
BENCHMARK(BM_Matrix2D_U16_2048_1T)->UseRealTime();

void BM_Matrix2D_U16_2048_8T(::benchmark::State& state) {
  RunTransposeBenchmark<uint16_t>(state, {2048, 2048}, {1, 0}, 8);
}
BENCHMARK(BM_Matrix2D_U16_2048_8T)->UseRealTime();

void BM_Small4D_U16_1T(::benchmark::State& state) {
  RunTransposeBenchmark<uint16_t>(state, {1, 16, 16, 4}, {0, 3, 1, 2}, 1);
}
BENCHMARK(BM_Small4D_U16_1T)->UseRealTime();

}  // namespace
}  // namespace tensorflow
