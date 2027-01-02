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

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

#include "Eigen/Core"  // from @eigen_archive
#include "xla/tsl/lib/core/status_test_util.h"
#include "tensorflow/core/framework/device_base.h"
#include "tensorflow/core/framework/fake_input.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/platform/threadpool.h"

namespace tensorflow {
namespace {

// Copy of the kernel's NaN-last comparator; used with std::lower_bound and
// std::upper_bound as the reference oracle.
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

enum class Spread { kWide, kDuplicates };
enum class Order { kUnsorted, kSorted };
enum class Bound { kLower, kUpper };

template <typename T>
std::vector<T> MakeRandom(int64_t rows, int64_t cols, Spread spread,
                          Order order, std::mt19937& rng) {
  const bool duplicates = spread == Spread::kDuplicates;
  std::vector<T> buf(rows * cols);
  for (int64_t r = 0; r < rows; ++r) {
    T* row = buf.data() + r * cols;
    for (int64_t c = 0; c < cols; ++c) {
      if constexpr (!Eigen::NumTraits<T>::IsInteger) {
        row[c] = static_cast<T>(
            duplicates
                ? std::uniform_int_distribution<int>(-4, 4)(rng)
                : std::uniform_real_distribution<double>(-1000.0, 1000.0)(rng));
      } else if constexpr (std::is_signed_v<T>) {
        row[c] = static_cast<T>(std::uniform_int_distribution<int64_t>(
            duplicates ? -4 : std::numeric_limits<T>::min(),
            duplicates ? 4 : std::numeric_limits<T>::max())(rng));
      } else {
        row[c] = static_cast<T>(std::uniform_int_distribution<uint64_t>(
            0, duplicates ? 8 : std::numeric_limits<T>::max())(rng));
      }
    }
    if (order == Order::kSorted) {
      std::sort(row, row + cols, NanAwareCompare<T>());
    }
  }
  return buf;
}

class SearchSortedOpTest : public OpsTestBase {
 protected:
  template <typename OutType, typename T>
  void ExpectSearch(Bound bound, int64_t batch_size, int64_t num_inputs,
                    int64_t num_values, const std::vector<T>& sorted_inputs,
                    const std::vector<T>& values,
                    const std::vector<OutType>& expected) {
    context_.reset();
    params_.reset();
    inputs_.clear();
    for (Tensor* t : tensors_) delete t;
    tensors_.clear();

    const DataType dt = DataTypeToEnum<T>::v();
    TF_ASSERT_OK(NodeDefBuilder("searchsorted", bound == Bound::kUpper
                                                    ? "UpperBound"
                                                    : "LowerBound")
                     .Input(FakeInput(dt))
                     .Input(FakeInput(dt))
                     .Attr("T", dt)
                     .Attr("out_type", DataTypeToEnum<OutType>::v())
                     .Finalize(node_def()));
    TF_ASSERT_OK(InitOp());
    AddInputFromArray<T>(TensorShape({batch_size, num_inputs}), sorted_inputs);
    AddInputFromArray<T>(TensorShape({batch_size, num_values}), values);
    TF_ASSERT_OK(RunOpKernel());
    ASSERT_NE(GetOutput(0), nullptr);
    test::ExpectEqual(
        test::AsTensor<OutType>(expected, {batch_size, num_values}),
        *GetOutput(0));
  }

  template <typename T, typename OutType>
  void VerifyAgainstStd(int64_t batch_size, int64_t num_inputs,
                        int64_t num_values, const std::vector<T>& sorted_inputs,
                        const std::vector<T>& values) {
    std::vector<OutType> expected(batch_size * num_values);
    for (Bound bound : {Bound::kLower, Bound::kUpper}) {
      for (int64_t b = 0; b < batch_size; ++b) {
        const T* row = sorted_inputs.data() + b * num_inputs;
        for (int64_t j = 0; j < num_values; ++j) {
          const T& val = values[b * num_values + j];
          const T* it = bound == Bound::kUpper
                            ? std::upper_bound(row, row + num_inputs, val,
                                               NanAwareCompare<T>())
                            : std::lower_bound(row, row + num_inputs, val,
                                               NanAwareCompare<T>());
          expected[b * num_values + j] = static_cast<OutType>(it - row);
        }
      }
      ExpectSearch<OutType>(bound, batch_size, num_inputs, num_values,
                            sorted_inputs, values, expected);
    }
  }

  template <typename T, typename OutType>
  void VerifyRandomShapes(std::mt19937& rng) {
    struct Case {
      int64_t batch, num_inputs, num_values;
      Spread spread;
    };
    const Case kCases[] = {
        {1, 1, 1, Spread::kWide},         {5, 1, 1, Spread::kWide},
        {1, 1, 4, Spread::kWide},         {5, 2, 1, Spread::kDuplicates},
        {7, 16, 1, Spread::kWide},        {2, 15, 2, Spread::kDuplicates},
        {2, 16, 3, Spread::kWide},        {2, 15, 4, Spread::kDuplicates},
        {3, 16, 5, Spread::kWide},        {3, 15, 7, Spread::kDuplicates},
        {2, 31, 64, Spread::kDuplicates},
    };
    for (const auto& c : kCases) {
      VerifyAgainstStd<T, OutType>(
          c.batch, c.num_inputs, c.num_values,
          MakeRandom<T>(c.batch, c.num_inputs, c.spread, Order::kSorted, rng),
          MakeRandom<T>(c.batch, c.num_values, c.spread, Order::kUnsorted,
                        rng));
    }
  }

  template <typename T>
  void VerifyFloatNanAndSpecials() {
    const T nan = std::numeric_limits<T>::quiet_NaN();
    const T inf = std::numeric_limits<T>::infinity();
    const std::vector<T> specials = {-inf,    T(-1.0f), T(-0.0f), T(0.0f),
                                     T(1.0f), inf,      nan,      -nan};
    const std::vector<T> all_nan = {nan, -nan, nan, -nan};
    // NaN-free 4-query block so +inf exercises SearchFour's fast path against
    // trailing-NaN and all-NaN rows.
    const std::vector<T> nan_free = {-inf, T(-0.0f), T(0.0f), inf};
    for (const auto* s : {&specials, &all_nan}) {
      for (const auto* q : {&nan_free, &specials}) {
        VerifyAgainstStd<T, int32_t>(1, s->size(), q->size(), *s, *q);
      }
    }

    const std::vector<T> row = {T(1.0f), T(2.0f), T(3.0f), T(4.0f), nan};
    std::vector<T> five_rows;
    for (int b = 0; b < 5; ++b) {
      five_rows.insert(five_rows.end(), row.begin(), row.end());
    }

    // NaN in each of the 4 interleaved lanes and the 5th tail element,
    // both within one row and across 5 single-query rows.
    for (int lane = 0; lane < 5; ++lane) {
      std::vector<T> q = {T(1.0f), T(2.0f), T(3.0f), T(4.0f), T(2.0f)};
      q[lane] = nan;
      VerifyAgainstStd<T, int32_t>(1, 5, 5, row, q);
      VerifyAgainstStd<T, int32_t>(5, 5, 1, five_rows, q);
    }
  }
};

TEST_F(SearchSortedOpTest, ExactBoundsAndDuplicates) {
  const std::vector<int32_t> sorted = {-5, 0, 0, 0, 10};
  const std::vector<int32_t> queries = {-6, -5, -1, 0, 1, 10, 11};
  ExpectSearch<int32_t>(Bound::kLower, 1, 5, 7, sorted, queries,
                        {0, 0, 1, 1, 4, 4, 5});
  ExpectSearch<int32_t>(Bound::kUpper, 1, 5, 7, sorted, queries,
                        {0, 1, 1, 4, 4, 5, 5});

  // num_values = 1 across 5 rows exercises 4-wide interleaved cross-row search
  // plus the scalar tail.
  const std::vector<int32_t> rows = {1, 3, 5, 1, 3, 5, 1, 3,
                                     5, 1, 3, 5, 1, 3, 5};
  const std::vector<int32_t> q = {0, 1, 3, 5, 6};
  ExpectSearch<int32_t>(Bound::kLower, 5, 3, 1, rows, q, {0, 0, 1, 2, 3});
  ExpectSearch<int32_t>(Bound::kUpper, 5, 3, 1, rows, q, {0, 1, 2, 3, 3});

  // uint64_t values > INT64_MAX exercise unsigned comparisons in SearchFour.
  constexpr uint64_t kHi = uint64_t{std::numeric_limits<int64_t>::max()} + 1;
  const std::vector<uint64_t> u_sorted = {0, kHi - 1, kHi, kHi,
                                          std::numeric_limits<uint64_t>::max()};
  const std::vector<uint64_t> u_queries = {
      0, kHi - 1, kHi, std::numeric_limits<uint64_t>::max()};
  ExpectSearch<int64_t>(Bound::kLower, 1, 5, 4, u_sorted, u_queries,
                        {0, 1, 2, 4});
  ExpectSearch<int64_t>(Bound::kUpper, 1, 5, 4, u_sorted, u_queries,
                        {1, 2, 4, 5});

  // Empty values (num_values = 0) and empty sorted_inputs (num_inputs = 0).
  ExpectSearch<int32_t, int32_t>(Bound::kLower, 1, 5, 0, sorted, {}, {});
  ExpectSearch<int32_t, int32_t>(Bound::kUpper, 1, 0, 5, {}, {0, 1, 2, 3, 4},
                                 {0, 0, 0, 0, 0});
}

TEST_F(SearchSortedOpTest, MatchesStdAcrossTypesAndShapes) {
  std::mt19937 rng(12345);
  VerifyRandomShapes<float, int32_t>(rng);
  VerifyRandomShapes<float, int64_t>(rng);
  VerifyRandomShapes<double, int32_t>(rng);
  VerifyRandomShapes<double, int64_t>(rng);
  VerifyRandomShapes<int32_t, int32_t>(rng);
  VerifyRandomShapes<int64_t, int64_t>(rng);
  VerifyRandomShapes<uint64_t, int32_t>(rng);
  VerifyRandomShapes<Eigen::bfloat16, int32_t>(rng);
  VerifyRandomShapes<Eigen::half, int32_t>(rng);
  VerifyRandomShapes<uint8_t, int32_t>(rng);
  VerifyRandomShapes<int8_t, int32_t>(rng);
}

TEST_F(SearchSortedOpTest, FloatingPointNanAndSpecialValues) {
  VerifyFloatNanAndSpecials<float>();
  VerifyFloatNanAndSpecials<double>();
  VerifyFloatNanAndSpecials<Eigen::bfloat16>();
  VerifyFloatNanAndSpecials<Eigen::half>();
}

TEST_F(SearchSortedOpTest, MultiThreadedParallelFor) {
  thread::ThreadPool pool(Env::Default(), "searchsorted_test_pool", 8);
  DeviceBase::CpuWorkerThreads wt;
  wt.num_threads = 8;
  wt.workers = &pool;
  auto* prev_wt = const_cast<DeviceBase::CpuWorkerThreads*>(
      device_->tensorflow_cpu_worker_threads());
  struct RestoreWorkerThreads {
    DeviceBase* device;
    DeviceBase::CpuWorkerThreads* prev;
    ~RestoreWorkerThreads() { device->set_tensorflow_cpu_worker_threads(prev); }
  } restore{device_, prev_wt};
  device_->set_tensorflow_cpu_worker_threads(&wt);
  ASSERT_GT(device_->tensorflow_cpu_worker_threads()->num_threads, 1);

  std::mt19937 rng(4242);
  struct Shape {
    int64_t batch, num_inputs, num_values;
  };
  const Shape kShapes[] = {
      {1, 1000, 20000}, {4096, 100, 5}, {10000, 200, 1}, {128, 200, 100}};
  for (const auto& s : kShapes) {
    auto sorted = MakeRandom<float>(s.batch, s.num_inputs, Spread::kWide,
                                    Order::kSorted, rng);
    auto values = MakeRandom<float>(s.batch, s.num_values, Spread::kWide,
                                    Order::kUnsorted, rng);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (int64_t b = 0; b < s.batch; b += 13) {
      sorted[(b + 1) * s.num_inputs - 1] = qnan;
    }
    for (int64_t k = 0; k < s.batch * s.num_values; k += 53) {
      values[k] = qnan;
    }
    VerifyAgainstStd<float, int32_t>(s.batch, s.num_inputs, s.num_values,
                                     sorted, values);
  }
}

}  // namespace
}  // namespace tensorflow
