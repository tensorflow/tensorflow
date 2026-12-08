/* Copyright 2026 The OpenXLA Authors.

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

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/status/status_matchers.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/sycl/sycl_platform_id.h"

namespace stream_executor::sycl {
namespace {

using ::testing::ElementsAreArray;

class SyclBlasTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(Platform * platform,
                         PlatformManager::PlatformWithId(kSyclPlatformId));
    ASSERT_OK_AND_ASSIGN(executor_, platform->ExecutorForDevice(0));
    ASSERT_OK_AND_ASSIGN(stream_, executor_->CreateStream());
    blas_ = executor_->AsBlas();
    ASSERT_NE(blas_, nullptr);
  }

  // Scales a vector of 4 elements with stride incx and checks that only the
  // strided elements change.
  template <typename ScalarT, typename T>
  void TestScal(ScalarT alpha, T base, int incx) {
    constexpr uint64_t kElemCount = 4;
    std::vector<T> host(1 + (kElemCount - 1) * incx);
    for (size_t i = 0; i < host.size(); ++i) {
      host[i] = base * static_cast<T>(i + 1);
    }
    std::vector<T> expected = host;
    for (size_t i = 0; i < host.size(); i += incx) {
      expected[i] = alpha * host[i];
    }

    const uint64_t size_bytes = host.size() * sizeof(T);
    DeviceAddress<T> device = executor_->AllocateArray<T>(host.size());
    ASSERT_FALSE(device.is_null());
    absl::Cleanup cleanup = [&] { executor_->Deallocate(&device); };
    ASSERT_THAT(stream_->Memcpy(&device, host.data(), size_bytes),
                absl_testing::IsOk());

    EXPECT_TRUE(
        blas_->DoBlasScal(stream_.get(), kElemCount, alpha, &device, incx));

    ASSERT_THAT(stream_->Memcpy(host.data(), device, size_bytes),
                absl_testing::IsOk());
    ASSERT_THAT(stream_->BlockHostUntilDone(), absl_testing::IsOk());
    EXPECT_THAT(host, ElementsAreArray(expected));
  }

  template <typename T>
  void TestTrsm(T alpha, const std::vector<T>& a_host,
                const std::vector<T>& b_host, const std::vector<T>& expected,
                uint64_t m, uint64_t n) {
    DeviceAddress<T> a_dev = executor_->AllocateArray<T>(a_host.size());
    DeviceAddress<T> b_dev = executor_->AllocateArray<T>(b_host.size());
    ASSERT_FALSE(a_dev.is_null());
    ASSERT_FALSE(b_dev.is_null());
    absl::Cleanup cleanup = [&] {
      executor_->Deallocate(&a_dev);
      executor_->Deallocate(&b_dev);
    };
    ASSERT_THAT(
        stream_->Memcpy(&a_dev, a_host.data(), a_host.size() * sizeof(T)),
        absl_testing::IsOk());
    ASSERT_THAT(
        stream_->Memcpy(&b_dev, b_host.data(), b_host.size() * sizeof(T)),
        absl_testing::IsOk());

    EXPECT_TRUE(blas_->DoBlasTrsm(
        stream_.get(), blas::Side::kLeft, blas::UpperLower::kLower,
        blas::Transpose::kNoTranspose, blas::Diagonal::kNonUnit, m, n, alpha,
        a_dev, /*lda=*/m, &b_dev, /*ldb=*/m));

    std::vector<T> actual(b_host.size());
    ASSERT_THAT(
        stream_->Memcpy(actual.data(), b_dev, actual.size() * sizeof(T)),
        absl_testing::IsOk());
    ASSERT_THAT(stream_->BlockHostUntilDone(), absl_testing::IsOk());
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_LE(std::abs(actual[i] - expected[i]), 1e-5);
    }
  }

  template <typename T>
  void TestTrsmBatched(T alpha, const std::vector<T>& a0_host,
                       const std::vector<T>& b0_host,
                       const std::vector<T>& expected0,
                       const std::vector<T>& a1_host,
                       const std::vector<T>& b1_host,
                       const std::vector<T>& expected1, uint64_t m,
                       uint64_t n) {
    constexpr int kBatchCount = 2;
    DeviceAddress<T> a0 = executor_->AllocateArray<T>(a0_host.size());
    DeviceAddress<T> a1 = executor_->AllocateArray<T>(a1_host.size());
    DeviceAddress<T> b0 = executor_->AllocateArray<T>(b0_host.size());
    DeviceAddress<T> b1 = executor_->AllocateArray<T>(b1_host.size());
    DeviceAddress<T*> a_ptrs = executor_->AllocateArray<T*>(kBatchCount);
    DeviceAddress<T*> b_ptrs = executor_->AllocateArray<T*>(kBatchCount);
    ASSERT_FALSE(a0.is_null());
    ASSERT_FALSE(a1.is_null());
    ASSERT_FALSE(b0.is_null());
    ASSERT_FALSE(b1.is_null());
    ASSERT_FALSE(a_ptrs.is_null());
    ASSERT_FALSE(b_ptrs.is_null());
    absl::Cleanup cleanup = [&] {
      executor_->Deallocate(&a0);
      executor_->Deallocate(&a1);
      executor_->Deallocate(&b0);
      executor_->Deallocate(&b1);
      executor_->Deallocate(&a_ptrs);
      executor_->Deallocate(&b_ptrs);
    };

    ASSERT_THAT(
        stream_->Memcpy(&a0, a0_host.data(), a0_host.size() * sizeof(T)),
        absl_testing::IsOk());
    ASSERT_THAT(
        stream_->Memcpy(&a1, a1_host.data(), a1_host.size() * sizeof(T)),
        absl_testing::IsOk());
    ASSERT_THAT(
        stream_->Memcpy(&b0, b0_host.data(), b0_host.size() * sizeof(T)),
        absl_testing::IsOk());
    ASSERT_THAT(
        stream_->Memcpy(&b1, b1_host.data(), b1_host.size() * sizeof(T)),
        absl_testing::IsOk());

    std::vector<T*> a_ptr_host = {static_cast<T*>(a0.opaque()),
                                  static_cast<T*>(a1.opaque())};
    std::vector<T*> b_ptr_host = {static_cast<T*>(b0.opaque()),
                                  static_cast<T*>(b1.opaque())};
    ASSERT_THAT(
        stream_->Memcpy(&a_ptrs, a_ptr_host.data(), sizeof(T*) * kBatchCount),
        absl_testing::IsOk());
    ASSERT_THAT(
        stream_->Memcpy(&b_ptrs, b_ptr_host.data(), sizeof(T*) * kBatchCount),
        absl_testing::IsOk());

    EXPECT_TRUE(blas_->DoBlasTrsmBatched(
        stream_.get(), blas::Side::kLeft, blas::UpperLower::kLower,
        blas::Transpose::kNoTranspose, blas::Diagonal::kNonUnit, m, n, alpha,
        a_ptrs, /*lda=*/m, &b_ptrs, /*ldb=*/m, kBatchCount));

    std::vector<T> actual0(b0_host.size());
    std::vector<T> actual1(b1_host.size());
    ASSERT_THAT(stream_->Memcpy(actual0.data(), b0, actual0.size() * sizeof(T)),
                absl_testing::IsOk());
    ASSERT_THAT(stream_->Memcpy(actual1.data(), b1, actual1.size() * sizeof(T)),
                absl_testing::IsOk());
    ASSERT_THAT(stream_->BlockHostUntilDone(), absl_testing::IsOk());
    for (size_t i = 0; i < expected0.size(); ++i) {
      EXPECT_LE(std::abs(actual0[i] - expected0[i]), 1e-5);
      EXPECT_LE(std::abs(actual1[i] - expected1[i]), 1e-5);
    }
  }

  StreamExecutor* executor_ = nullptr;
  std::unique_ptr<Stream> stream_;
  blas::BlasSupport* blas_ = nullptr;
};

TEST_F(SyclBlasTest, DoBlasScalFloat) {
  TestScal<float, float>(0.5f, 1.0f, /*incx=*/1);
  TestScal<float, float>(0.5f, 1.0f, /*incx=*/2);
}

TEST_F(SyclBlasTest, DoBlasScalDouble) {
  TestScal<double, double>(0.5, 1.0, /*incx=*/1);
  TestScal<double, double>(0.5, 1.0, /*incx=*/2);
}

TEST_F(SyclBlasTest, DoBlasScalComplexFloatByFloat) {
  using C = std::complex<float>;
  TestScal<float, C>(0.5f, C(1.0f, -2.0f), /*incx=*/1);
  TestScal<float, C>(0.5f, C(1.0f, -2.0f), /*incx=*/2);
}

TEST_F(SyclBlasTest, DoBlasScalComplexDoubleByDouble) {
  using C = std::complex<double>;
  TestScal<double, C>(0.5, C(1.0, -2.0), /*incx=*/1);
  TestScal<double, C>(0.5, C(1.0, -2.0), /*incx=*/2);
}

TEST_F(SyclBlasTest, DoBlasScalComplexFloat) {
  using C = std::complex<float>;
  TestScal<C, C>(C(0.5f, 2.0f), C(1.0f, -2.0f), /*incx=*/1);
  TestScal<C, C>(C(0.5f, 2.0f), C(1.0f, -2.0f), /*incx=*/2);
}

TEST_F(SyclBlasTest, DoBlasScalComplexDouble) {
  using C = std::complex<double>;
  TestScal<C, C>(C(0.5, 2.0), C(1.0, -2.0), /*incx=*/1);
  TestScal<C, C>(C(0.5, 2.0), C(1.0, -2.0), /*incx=*/2);
}

TEST_F(SyclBlasTest, DoBlasTrsmFloat) {
  TestTrsm<float>(1.0f, {2.0f, 1.0f, 0.0f, 2.0f}, {2.0f, 7.0f, 4.0f, 10.0f},
                  {1.0f, 3.0f, 2.0f, 4.0f}, /*m=*/2, /*n=*/2);
}

TEST_F(SyclBlasTest, DoBlasTrsmDouble) {
  TestTrsm<double>(1.0, {2.0, 1.0, 0.0, 2.0}, {2.0, 7.0, 4.0, 10.0},
                   {1.0, 3.0, 2.0, 4.0}, /*m=*/2, /*n=*/2);
}

TEST_F(SyclBlasTest, DoBlasTrsmComplexFloat) {
  using C = std::complex<float>;
  TestTrsm<C>(C(1.0f, 0.0f),
              {C(2.0f, 0.0f), C(1.0f, 1.0f), C(0.0f, 0.0f), C(2.0f, 0.0f)},
              {C(2.0f, 2.0f), C(6.0f, 2.0f), C(4.0f, -2.0f), C(3.0f, 5.0f)},
              {C(1.0f, 1.0f), C(3.0f, 0.0f), C(2.0f, -1.0f), C(0.0f, 2.0f)},
              /*m=*/2, /*n=*/2);
}

TEST_F(SyclBlasTest, DoBlasTrsmComplexDouble) {
  using C = std::complex<double>;
  TestTrsm<C>(C(1.0, 0.0), {C(2.0, 0.0), C(1.0, 1.0), C(0.0, 0.0), C(2.0, 0.0)},
              {C(2.0, 2.0), C(6.0, 2.0), C(4.0, -2.0), C(3.0, 5.0)},
              {C(1.0, 1.0), C(3.0, 0.0), C(2.0, -1.0), C(0.0, 2.0)},
              /*m=*/2, /*n=*/2);
}

TEST_F(SyclBlasTest, DoBlasTrsmBatchedFloat) {
  TestTrsmBatched<float>(1.0f, {2.0f, 1.0f, 0.0f, 2.0f},
                         {2.0f, 7.0f, 4.0f, 10.0f}, {1.0f, 3.0f, 2.0f, 4.0f},
                         {4.0f, 2.0f, 0.0f, 2.0f}, {4.0f, 6.0f, 12.0f, 8.0f},
                         {1.0f, 2.0f, 3.0f, 1.0f}, /*m=*/2, /*n=*/2);
}

TEST_F(SyclBlasTest, DoBlasTrsmBatchedDouble) {
  TestTrsmBatched<double>(1.0, {2.0, 1.0, 0.0, 2.0}, {2.0, 7.0, 4.0, 10.0},
                          {1.0, 3.0, 2.0, 4.0}, {4.0, 2.0, 0.0, 2.0},
                          {4.0, 6.0, 12.0, 8.0}, {1.0, 2.0, 3.0, 1.0},
                          /*m=*/2, /*n=*/2);
}

TEST_F(SyclBlasTest, DoBlasTrsmBatchedComplexFloat) {
  using C = std::complex<float>;
  TestTrsmBatched<C>(
      C(1.0f, 0.0f),
      {C(2.0f, 0.0f), C(1.0f, 1.0f), C(0.0f, 0.0f), C(2.0f, 0.0f)},
      {C(2.0f, 2.0f), C(6.0f, 2.0f), C(4.0f, -2.0f), C(3.0f, 5.0f)},
      {C(1.0f, 1.0f), C(3.0f, 0.0f), C(2.0f, -1.0f), C(0.0f, 2.0f)},
      {C(4.0f, 0.0f), C(2.0f, 0.0f), C(0.0f, 0.0f), C(2.0f, 0.0f)},
      {C(4.0f, 0.0f), C(6.0f, 0.0f), C(12.0f, 0.0f), C(8.0f, 0.0f)},
      {C(1.0f, 0.0f), C(2.0f, 0.0f), C(3.0f, 0.0f), C(1.0f, 0.0f)},
      /*m=*/2, /*n=*/2);
}

TEST_F(SyclBlasTest, DoBlasTrsmBatchedComplexDouble) {
  using C = std::complex<double>;
  TestTrsmBatched<C>(C(1.0, 0.0),
                     {C(2.0, 0.0), C(1.0, 1.0), C(0.0, 0.0), C(2.0, 0.0)},
                     {C(2.0, 2.0), C(6.0, 2.0), C(4.0, -2.0), C(3.0, 5.0)},
                     {C(1.0, 1.0), C(3.0, 0.0), C(2.0, -1.0), C(0.0, 2.0)},
                     {C(4.0, 0.0), C(2.0, 0.0), C(0.0, 0.0), C(2.0, 0.0)},
                     {C(4.0, 0.0), C(6.0, 0.0), C(12.0, 0.0), C(8.0, 0.0)},
                     {C(1.0, 0.0), C(2.0, 0.0), C(3.0, 0.0), C(1.0, 0.0)},
                     /*m=*/2, /*n=*/2);
}

TEST_F(SyclBlasTest, DoBlasTrsmFailurePathsReturnFalse) {
  DeviceAddress<float> a = executor_->AllocateArray<float>(4);
  DeviceAddress<float> b = executor_->AllocateArray<float>(4);
  absl::Cleanup cleanup = [&] {
    executor_->Deallocate(&a);
    executor_->Deallocate(&b);
  };

  EXPECT_FALSE(blas_->DoBlasTrsm(
      /*stream=*/nullptr, blas::Side::kLeft, blas::UpperLower::kLower,
      blas::Transpose::kNoTranspose, blas::Diagonal::kNonUnit, /*m=*/2, /*n=*/2,
      /*alpha=*/1.0f, a, /*lda=*/2, &b, /*ldb=*/2));
  EXPECT_FALSE(blas_->DoBlasTrsm(
      stream_.get(), blas::Side::kLeft, blas::UpperLower::kLower,
      blas::Transpose::kNoTranspose, blas::Diagonal::kNonUnit, /*m=*/2, /*n=*/2,
      /*alpha=*/1.0f, a, /*lda=*/2, /*b=*/nullptr, /*ldb=*/2));
  EXPECT_FALSE(blas_->DoBlasTrsm(
      stream_.get(), blas::Side::kLeft, blas::UpperLower::kLower,
      blas::Transpose::kNoTranspose, blas::Diagonal::kNonUnit,
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1, /*n=*/2,
      /*alpha=*/1.0f, a, /*lda=*/2, &b, /*ldb=*/2));
  // Invalid leading dimension: for kLeft with m = 2, lda < m throws in oneMKL.
  EXPECT_FALSE(blas_->DoBlasTrsm(
      stream_.get(), blas::Side::kLeft, blas::UpperLower::kLower,
      blas::Transpose::kNoTranspose, blas::Diagonal::kNonUnit, /*m=*/2, /*n=*/2,
      /*alpha=*/1.0f, a, /*lda=*/1, &b, /*ldb=*/2));
}

TEST_F(SyclBlasTest, DoBlasTrsmBatchedFailurePathsReturnFalse) {
  constexpr int kBatchCount = 2;
  DeviceAddress<float*> a_ptrs = executor_->AllocateArray<float*>(kBatchCount);
  DeviceAddress<float*> b_ptrs = executor_->AllocateArray<float*>(kBatchCount);
  absl::Cleanup cleanup = [&] {
    executor_->Deallocate(&a_ptrs);
    executor_->Deallocate(&b_ptrs);
  };

  EXPECT_FALSE(blas_->DoBlasTrsmBatched(
      /*stream=*/nullptr, blas::Side::kLeft, blas::UpperLower::kLower,
      blas::Transpose::kNoTranspose, blas::Diagonal::kNonUnit, /*m=*/2, /*n=*/2,
      /*alpha=*/1.0f, a_ptrs, /*lda=*/2, &b_ptrs, /*ldb=*/2, kBatchCount));
  EXPECT_FALSE(blas_->DoBlasTrsmBatched(
      stream_.get(), blas::Side::kLeft, blas::UpperLower::kLower,
      blas::Transpose::kNoTranspose, blas::Diagonal::kNonUnit, /*m=*/2, /*n=*/2,
      /*alpha=*/1.0f, a_ptrs, /*lda=*/2, /*bs=*/nullptr, /*ldb=*/2,
      kBatchCount));
  EXPECT_FALSE(blas_->DoBlasTrsmBatched(
      stream_.get(), blas::Side::kLeft, blas::UpperLower::kLower,
      blas::Transpose::kNoTranspose, blas::Diagonal::kNonUnit,
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1, /*n=*/2,
      /*alpha=*/1.0f, a_ptrs, /*lda=*/2, &b_ptrs, /*ldb=*/2, kBatchCount));
  // Invalid leading dimension: for kLeft with m = 2, lda < m throws in oneMKL.
  EXPECT_FALSE(blas_->DoBlasTrsmBatched(
      stream_.get(), blas::Side::kLeft, blas::UpperLower::kLower,
      blas::Transpose::kNoTranspose, blas::Diagonal::kNonUnit, /*m=*/2, /*n=*/2,
      /*alpha=*/1.0f, a_ptrs, /*lda=*/1, &b_ptrs, /*ldb=*/2, kBatchCount));
}

}  // namespace
}  // namespace stream_executor::sycl
