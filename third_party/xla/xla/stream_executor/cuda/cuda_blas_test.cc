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

#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/casts.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/check.h"
#include "absl/status/status_matchers.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace stream_executor::cuda {
namespace {

using ::absl_testing::IsOk;
using ::testing::ElementsAre;

class CudaBlasTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(Platform * platform,
                         PlatformManager::PlatformWithName("CUDA"));
    ASSERT_OK_AND_ASSIGN(executor_, platform->ExecutorForDevice(0));
    ASSERT_OK_AND_ASSIGN(stream_, executor_->CreateStream());
    blas_ = executor_->AsBlas();
    ASSERT_NE(blas_, nullptr);
  }

  void TearDown() override {
    for (DeviceAddressBase& allocation : allocations_) {
      executor_->Deallocate(&allocation);
    }
  }

  template <typename T>
  DeviceAddress<T> ToDevice(const std::vector<T>& host) {
    DeviceAddress<T> device = executor_->AllocateArray<T>(host.size());
    CHECK(!device.is_null());
    allocations_.push_back(device);
    CHECK_OK(stream_->Memcpy(&device, host.data(), host.size() * sizeof(T)));
    CHECK_OK(stream_->BlockHostUntilDone());
    return device;
  }

  template <typename T>
  std::vector<T> ToHost(const DeviceAddress<T>& device) {
    std::vector<T> host(device.ElementCount());
    CHECK_OK(stream_->Memcpy(host.data(), device, host.size() * sizeof(T)));
    CHECK_OK(stream_->BlockHostUntilDone());
    return host;
  }

  std::vector<DeviceAddressBase> allocations_;
  StreamExecutor* executor_ = nullptr;
  std::unique_ptr<Stream> stream_;
  blas::BlasSupport* blas_ = nullptr;
};

TEST_F(CudaBlasTest, DoBlasScalFloat) {
  DeviceAddress<float> x = ToDevice<float>({1.0f, 2.0f, 3.0f, 4.0f});

  EXPECT_TRUE(blas_->DoBlasScal(stream_.get(), /*elem_count=*/4,
                                /*alpha=*/0.5f, &x, /*incx=*/1));

  EXPECT_THAT(ToHost(x), ElementsAre(0.5f, 1.0f, 1.5f, 2.0f));
}

TEST_F(CudaBlasTest, DoBlasScalFloatStrided) {
  DeviceAddress<float> x =
      ToDevice<float>({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f});

  EXPECT_TRUE(blas_->DoBlasScal(stream_.get(), /*elem_count=*/4,
                                /*alpha=*/0.5f, &x, /*incx=*/2));

  EXPECT_THAT(ToHost(x), ElementsAre(0.5f, 2.0f, 1.5f, 4.0f, 2.5f, 6.0f, 3.5f));
}

TEST_F(CudaBlasTest, DoBlasScalDouble) {
  DeviceAddress<double> x = ToDevice<double>({1.0, 2.0, 3.0, 4.0});

  EXPECT_TRUE(blas_->DoBlasScal(stream_.get(), /*elem_count=*/4,
                                /*alpha=*/0.5, &x, /*incx=*/1));

  EXPECT_THAT(ToHost(x), ElementsAre(0.5, 1.0, 1.5, 2.0));
}

TEST_F(CudaBlasTest, DoBlasScalDoubleStrided) {
  DeviceAddress<double> x =
      ToDevice<double>({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0});

  EXPECT_TRUE(blas_->DoBlasScal(stream_.get(), /*elem_count=*/4,
                                /*alpha=*/0.5, &x, /*incx=*/2));

  EXPECT_THAT(ToHost(x), ElementsAre(0.5, 2.0, 1.5, 4.0, 2.5, 6.0, 3.5));
}

TEST_F(CudaBlasTest, DoBlasScalComplexFloatByFloat) {
  using C = std::complex<float>;
  DeviceAddress<C> x = ToDevice<C>(
      {C(1.0f, -2.0f), C(2.0f, -4.0f), C(3.0f, -6.0f), C(4.0f, -8.0f)});

  EXPECT_TRUE(blas_->DoBlasScal(stream_.get(), /*elem_count=*/4,
                                /*alpha=*/0.5f, &x, /*incx=*/1));

  EXPECT_THAT(ToHost(x), ElementsAre(C(0.5f, -1.0f), C(1.0f, -2.0f),
                                     C(1.5f, -3.0f), C(2.0f, -4.0f)));
}

TEST_F(CudaBlasTest, DoBlasScalComplexFloatByFloatStrided) {
  using C = std::complex<float>;
  DeviceAddress<C> x = ToDevice<C>(
      {C(1.0f, -2.0f), C(2.0f, -4.0f), C(3.0f, -6.0f), C(4.0f, -8.0f),
       C(5.0f, -10.0f), C(6.0f, -12.0f), C(7.0f, -14.0f)});

  EXPECT_TRUE(blas_->DoBlasScal(stream_.get(), /*elem_count=*/4,
                                /*alpha=*/0.5f, &x, /*incx=*/2));

  EXPECT_THAT(ToHost(x),
              ElementsAre(C(0.5f, -1.0f), C(2.0f, -4.0f), C(1.5f, -3.0f),
                          C(4.0f, -8.0f), C(2.5f, -5.0f), C(6.0f, -12.0f),
                          C(3.5f, -7.0f)));
}

TEST_F(CudaBlasTest, DoBlasScalComplexDoubleByDouble) {
  using C = std::complex<double>;
  DeviceAddress<C> x =
      ToDevice<C>({C(1.0, -2.0), C(2.0, -4.0), C(3.0, -6.0), C(4.0, -8.0)});

  EXPECT_TRUE(blas_->DoBlasScal(stream_.get(), /*elem_count=*/4,
                                /*alpha=*/0.5, &x, /*incx=*/1));

  EXPECT_THAT(ToHost(x), ElementsAre(C(0.5, -1.0), C(1.0, -2.0), C(1.5, -3.0),
                                     C(2.0, -4.0)));
}

TEST_F(CudaBlasTest, DoBlasScalComplexDoubleByDoubleStrided) {
  using C = std::complex<double>;
  DeviceAddress<C> x =
      ToDevice<C>({C(1.0, -2.0), C(2.0, -4.0), C(3.0, -6.0), C(4.0, -8.0),
                   C(5.0, -10.0), C(6.0, -12.0), C(7.0, -14.0)});

  EXPECT_TRUE(blas_->DoBlasScal(stream_.get(), /*elem_count=*/4,
                                /*alpha=*/0.5, &x, /*incx=*/2));

  EXPECT_THAT(ToHost(x), ElementsAre(C(0.5, -1.0), C(2.0, -4.0), C(1.5, -3.0),
                                     C(4.0, -8.0), C(2.5, -5.0), C(6.0, -12.0),
                                     C(3.5, -7.0)));
}

TEST_F(CudaBlasTest, DoBlasScalComplexFloat) {
  using C = std::complex<float>;
  DeviceAddress<C> x = ToDevice<C>(
      {C(1.0f, -2.0f), C(2.0f, -4.0f), C(3.0f, -6.0f), C(4.0f, -8.0f)});

  EXPECT_TRUE(blas_->DoBlasScal(stream_.get(), /*elem_count=*/4,
                                /*alpha=*/C(0.5f, 2.0f), &x, /*incx=*/1));

  EXPECT_THAT(ToHost(x), ElementsAre(C(4.5f, 1.0f), C(9.0f, 2.0f),
                                     C(13.5f, 3.0f), C(18.0f, 4.0f)));
}

TEST_F(CudaBlasTest, DoBlasScalComplexFloatStrided) {
  using C = std::complex<float>;
  DeviceAddress<C> x = ToDevice<C>(
      {C(1.0f, -2.0f), C(2.0f, -4.0f), C(3.0f, -6.0f), C(4.0f, -8.0f),
       C(5.0f, -10.0f), C(6.0f, -12.0f), C(7.0f, -14.0f)});

  EXPECT_TRUE(blas_->DoBlasScal(stream_.get(), /*elem_count=*/4,
                                /*alpha=*/C(0.5f, 2.0f), &x, /*incx=*/2));

  EXPECT_THAT(
      ToHost(x),
      ElementsAre(C(4.5f, 1.0f), C(2.0f, -4.0f), C(13.5f, 3.0f), C(4.0f, -8.0f),
                  C(22.5f, 5.0f), C(6.0f, -12.0f), C(31.5f, 7.0f)));
}

TEST_F(CudaBlasTest, DoBlasScalComplexDouble) {
  using C = std::complex<double>;
  DeviceAddress<C> x =
      ToDevice<C>({C(1.0, -2.0), C(2.0, -4.0), C(3.0, -6.0), C(4.0, -8.0)});

  EXPECT_TRUE(blas_->DoBlasScal(stream_.get(), /*elem_count=*/4,
                                /*alpha=*/C(0.5, 2.0), &x, /*incx=*/1));

  EXPECT_THAT(ToHost(x), ElementsAre(C(4.5, 1.0), C(9.0, 2.0), C(13.5, 3.0),
                                     C(18.0, 4.0)));
}

TEST_F(CudaBlasTest, DoBlasScalComplexDoubleStrided) {
  using C = std::complex<double>;
  DeviceAddress<C> x =
      ToDevice<C>({C(1.0, -2.0), C(2.0, -4.0), C(3.0, -6.0), C(4.0, -8.0),
                   C(5.0, -10.0), C(6.0, -12.0), C(7.0, -14.0)});

  EXPECT_TRUE(blas_->DoBlasScal(stream_.get(), /*elem_count=*/4,
                                /*alpha=*/C(0.5, 2.0), &x, /*incx=*/2));

  EXPECT_THAT(ToHost(x),
              ElementsAre(C(4.5, 1.0), C(2.0, -4.0), C(13.5, 3.0), C(4.0, -8.0),
                          C(22.5, 5.0), C(6.0, -12.0), C(31.5, 7.0)));
}

TEST_F(CudaBlasTest, DoBlasScalLargeBuffer) {
  constexpr uint64_t kMaxInt = std::numeric_limits<int>::max();
  constexpr uint64_t kElemCount = kMaxInt + 2;
  constexpr uint64_t kSizeBytes = kElemCount * sizeof(float);
  constexpr uint64_t kRequiredFreeBytes = kSizeBytes + (uint64_t{1} << 30);

  int64_t free_bytes = 0;
  int64_t total_bytes = 0;
  if (!executor_->DeviceMemoryUsage(&free_bytes, &total_bytes) ||
      free_bytes < static_cast<int64_t>(kRequiredFreeBytes)) {
    GTEST_SKIP() << "Insufficient free device memory for >2^31 float test ("
                 << free_bytes << " bytes free, need " << kRequiredFreeBytes
                 << " bytes).";
  }

  DeviceAddress<float> device = executor_->AllocateArray<float>(kElemCount);
  if (device.is_null()) {
    GTEST_SKIP() << "Failed to allocate " << kSizeBytes << " bytes on device.";
  }
  absl::Cleanup cleanup = [&] { executor_->Deallocate(&device); };

  ASSERT_THAT(
      stream_->Memset32(&device, absl::bit_cast<uint32_t>(2.0f), kSizeBytes),
      IsOk());

  EXPECT_TRUE(blas_->DoBlasScal(stream_.get(), kElemCount, 0.5f, &device,
                                /*incx=*/1));

  const uint64_t indices[] = {0, kMaxInt - 1, kMaxInt, kElemCount - 1};
  for (uint64_t idx : indices) {
    float val = 0.0f;
    ASSERT_THAT(stream_->Memcpy(&val, device.GetSlice(idx, 1), sizeof(float)),
                IsOk());
    ASSERT_THAT(stream_->BlockHostUntilDone(), IsOk());
    EXPECT_FLOAT_EQ(val, 1.0f) << "at index " << idx;
  }
}

}  // namespace
}  // namespace stream_executor::cuda
