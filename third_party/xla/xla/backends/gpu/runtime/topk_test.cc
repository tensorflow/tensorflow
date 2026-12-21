/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/gpu/runtime/topk.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"
#include "absl/random/random.h"
#include "absl/strings/ascii.h"
#include "absl/strings/substitute.h"
#include "xla/service/platform_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/gpu/kernel_serialization_check.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/test.h"
#include "xla/types.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu::kernel::topk {

using ::testing::Combine;
using ::testing::Values;

template <typename T>
std::vector<T> RandomVecRange(int num_elements, T start, T end) {
  std::vector<T> local;
  local.reserve(num_elements);
  thread_local absl::BitGen gen;
  for (int i = 0; i < num_elements; ++i) {
    local.push_back(absl::Uniform<T>(gen, start, end));
  }
  return local;
}

template <typename T>
std::vector<T> RandomVec(int num_elements) {
  return RandomVecRange(num_elements, static_cast<T>(0),
                        static_cast<T>(num_elements));
}

template <typename T>
std::vector<T> RandomVecNegative(int num_elements) {
  return RandomVecRange(num_elements, -static_cast<T>(num_elements),
                        static_cast<T>(0));
}

PrimitiveType Get(float) { return PrimitiveType::F32; }

PrimitiveType Get(bfloat16) { return PrimitiveType::BF16; }

// Params:
//  - n_kb: number of elements in kilobytes.
//  - k: number of elements to return.
//  - batch_size
//  - offset
using TopKKernelTest =
    ::testing::TestWithParam<std::tuple<int, int, int, int, Order>>;

// In this test we only check that the TopK logic works with float. For the full
// dtype coverage suite, please add them to topk_test.cc, where we can use XLA
// utilities to simplify the test logic.
TEST_P(TopKKernelTest, TopKFloat) {
  using T = float;

  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  // TODO(intel-tf): Remove this check once specialization for SYCL/oneAPI
  // backend is added.
  if (name == "SYCL") {
    GTEST_SKIP() << "No specialization exists for SYCL/oneAPI backend.";
  }
  se::Platform* platform = se::PlatformManager::PlatformWithName(name).value();
  se::StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  auto stream = executor->CreateStream().value();

  const auto [n_kb, k, batch_size, offset, order] = GetParam();
  const size_t n = n_kb * 1024 + offset;

  se::DeviceAddress<T> input_buffer =
      executor->AllocateArray<T>(n * batch_size, 0);
  se::DeviceAddress<T> output_values =
      executor->AllocateArray<T>(k * batch_size, 0);
  se::DeviceAddress<uint32_t> output_indices =
      executor->AllocateArray<uint32_t>(k * batch_size, 0);

  auto source = RandomVec<T>(n * batch_size);
  ASSERT_OK(
      stream->Memcpy(&input_buffer, source.data(), n * batch_size * sizeof(T)));
  ASSERT_OK(stream->MemZero(&output_values, k * batch_size * sizeof(T)));
  ASSERT_OK(
      stream->MemZero(&output_indices, k * batch_size * sizeof(uint32_t)));

  ASSERT_OK_AND_ASSIGN(auto desc, platform->DescriptionForDevice(0));
  ASSERT_OK_AND_ASSIGN(
      auto custom_kernel,
      GetTopKKernel("topk", PrimitiveType::F32, n, k, batch_size,
                    platform->Name(), desc->threads_per_warp(), order));

  ASSERT_OK_AND_ASSIGN(auto kernel,
                       executor->LoadKernel(custom_kernel.kernel_spec()));

  // Launch topk kernel with device memory arguments.
  stream_executor::KernelArgsDeviceAddressArray arr(
      std::vector<se::DeviceAddressBase>(
          {input_buffer, output_values, output_indices}),
      custom_kernel.shared_memory_bytes());
  ASSERT_OK(kernel->Launch(custom_kernel.thread_dims(),
                           custom_kernel.block_dims(), stream.get(), arr));

  std::vector<T> got(k);
  ASSERT_TRUE(stream->BlockHostUntilDone().ok());
  for (int i = 0; i < batch_size; i++) {
    ASSERT_OK(stream->Memcpy(got.data(), output_values.GetSlice(k * i, k),
                             k * sizeof(T)));
    std::vector<T> slice(source.data() + n * i, source.data() + n * (i + 1));
    std::sort(slice.begin(), slice.end(), std::greater<T>());
    slice.resize(k);
    EXPECT_THAT(got, ::testing::ElementsAreArray(slice))
        << " k=" << k << ", batch_size=" << batch_size << " i=" << i;
  }
  executor->Deallocate(&input_buffer);
  executor->Deallocate(&output_values);
  executor->Deallocate(&output_indices);
}

TEST_P(TopKKernelTest, TopKPackedNegative) {
  using T = float;

  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  // TODO(intel-tf): Remove this check once specialization for SYCL/oneAPI
  // backend is added.
  if (name == "SYCL") {
    GTEST_SKIP() << "No specialization exists for SYCL/oneAPI backend.";
  }
  se::Platform* platform = se::PlatformManager::PlatformWithName(name).value();
  se::StreamExecutor* executor = platform->ExecutorForDevice(0).value();

  auto stream = executor->CreateStream().value();

  const auto [n_kb, k, batch_size, offset, order] = GetParam();
  const size_t n = n_kb * 1024 + offset;

  se::DeviceAddress<T> input_buffer =
      executor->AllocateArray<T>(n * batch_size, 0);
  se::DeviceAddress<T> output_values =
      executor->AllocateArray<T>(k * batch_size, 0);
  se::DeviceAddress<uint32_t> output_indices =
      executor->AllocateArray<uint32_t>(k * batch_size, 0);

  auto source = RandomVecNegative<T>(n * batch_size);
  ASSERT_OK(
      stream->Memcpy(&input_buffer, source.data(), n * batch_size * sizeof(T)));
  ASSERT_OK(stream->MemZero(&output_values, k * batch_size * sizeof(T)));
  ASSERT_OK(
      stream->MemZero(&output_indices, k * batch_size * sizeof(uint32_t)));

  ASSERT_OK_AND_ASSIGN(auto desc, platform->DescriptionForDevice(0));
  ASSERT_OK_AND_ASSIGN(
      auto custom_kernel,
      GetTopKKernel("topk", PrimitiveType::F32, n, k, batch_size,
                    platform->Name(), desc->threads_per_warp(), order));

  ASSERT_OK_AND_ASSIGN(auto kernel,
                       executor->LoadKernel(custom_kernel.kernel_spec()));

  // Launch topk kernel with device memory arguments.
  stream_executor::KernelArgsDeviceAddressArray arr(
      std::vector<se::DeviceAddressBase>(
          {input_buffer, output_values, output_indices}),
      custom_kernel.shared_memory_bytes());
  ASSERT_OK(kernel->Launch(custom_kernel.thread_dims(),
                           custom_kernel.block_dims(), stream.get(), arr));

  std::vector<T> got(k);
  ASSERT_TRUE(stream->BlockHostUntilDone().ok());
  for (int i = 0; i < batch_size; i++) {
    ASSERT_OK(stream->Memcpy(got.data(), output_values.GetSlice(k * i, k),
                             k * sizeof(T)));
    std::vector<T> slice(source.data() + n * i, source.data() + n * (i + 1));
    std::sort(slice.begin(), slice.end(), std::greater<T>());
    slice.resize(k);
    EXPECT_THAT(got, ::testing::ElementsAreArray(slice))
        << " k=" << k << ", batch_size=" << batch_size << " i=" << i;
  }
  executor->Deallocate(&input_buffer);
  executor->Deallocate(&output_values);
  executor->Deallocate(&output_indices);
}

TEST_P(TopKKernelTest, EnsureSerializable) {
  auto name =
      absl::AsciiStrToUpper(PlatformUtil::CanonicalPlatformName("gpu").value());
  // TODO(intel-tf): Remove this check once specialization for SYCL/oneAPI
  // backend is added.
  if (name == "SYCL") {
    GTEST_SKIP() << "No specialization exists for SYCL/oneAPI backend.";
  }
  se::Platform* platform = se::PlatformManager::PlatformWithName(name).value();

  const auto [n_kb, k, batch_size, offset, order] = GetParam();
  const size_t n = n_kb * 1024 + offset;

  ASSERT_OK_AND_ASSIGN(auto desc, platform->DescriptionForDevice(0));
  auto custom_kernel =
      GetTopKKernel("topk", PrimitiveType::F32, n, k, batch_size,
                    platform->Name(), desc->threads_per_warp(), order);

  stream_executor::gpu::VerifyKernelIsSerializable(custom_kernel->kernel_spec(),
                                                   platform->id());
}

INSTANTIATE_TEST_SUITE_P(TopKTests, TopKKernelTest,
                         Combine(
                             /*n_kb=*/Values(1, 8, 12, 64, 128),
                             /*k=*/Values(1, 2, 8, 16, 7, 12),
                             /*batch_size=*/Values(1, 16, 64, 128),
                             /*offset=*/Values(0, 7, 4),
                             /*order=*/Values(Order::kTotal, Order::kPartial)),
                         [](const auto& info) {
                           return absl::Substitute(
                               "n$0KiB_k$1_batch_size$2_offset$3_order$4",
                               std::get<0>(info.param), std::get<1>(info.param),
                               std::get<2>(info.param), std::get<3>(info.param),
                               std::get<4>(info.param) == Order::kTotal
                                   ? "Total"
                                   : "Partial");
                         });

// Regression test for 32-bit batch-offset overflow (`n * bidx` wrapping mod
// 2^32) and multi-warp `MergeTopKs` synchronization across both TOTAL and
// PARTIAL order kernels.
using TopKKernelLargeOffsetTest = ::testing::TestWithParam<Order>;

TEST_P(TopKKernelLargeOffsetTest, LargeBatchOffsetDoesNotOverflowUint32) {
  using ::testing::ElementsAre;
  const Order order = GetParam();

  ASSERT_OK_AND_ASSIGN(std::string canonical_name,
                       PlatformUtil::CanonicalPlatformName("gpu"));
  std::string name = absl::AsciiStrToUpper(canonical_name);
  if (name == "SYCL") {
    GTEST_SKIP() << "No specialization exists for SYCL/oneAPI backend.";
  }
  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       se::PlatformManager::PlatformWithName(name));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  // 65536 * 65536 == 2^32, so with 32-bit `n * bidx` arithmetic row 65536
  // wraps to offset 0 and reads row 0's elements instead of row 65536.
  constexpr size_t kN = 65536;
  constexpr size_t kK = 4;
  constexpr size_t kBatchSize = 65537;
  constexpr size_t kLastRow = kBatchSize - 1;
  constexpr uint64_t kTotalInputElements = uint64_t{kBatchSize} * kN;
  constexpr uint64_t kTotalOutputElements = uint64_t{kBatchSize} * kK;
  constexpr uint64_t kInputBytes = kTotalInputElements * sizeof(bfloat16);
  constexpr uint64_t kOutputValuesBytes =
      kTotalOutputElements * sizeof(bfloat16);
  constexpr uint64_t kOutputIndicesBytes =
      kTotalOutputElements * sizeof(uint32_t);
  constexpr uint64_t kRequiredBytes = kInputBytes + kOutputValuesBytes +
                                      kOutputIndicesBytes +
                                      (uint64_t{512} << 20);

  const int64_t memory_limit_bytes = executor->GetMemoryLimitBytes();
  if (memory_limit_bytes > 0 &&
      memory_limit_bytes < static_cast<int64_t>(kRequiredBytes)) {
    GTEST_SKIP() << "StreamExecutor memory limit is insufficient for "
                    ">2^32-element test (limit="
                 << memory_limit_bytes << ", required=" << kRequiredBytes
                 << ").";
  }

  // Load the kernel before checking free VRAM and allocating the ~8 GiB input
  // buffer so module-loading memory overhead is already accounted for.
  ASSERT_OK_AND_ASSIGN(auto desc, platform->DescriptionForDevice(0));
  ASSERT_OK_AND_ASSIGN(
      auto custom_kernel,
      GetTopKKernel("topk", PrimitiveType::BF16, kN, kK, kBatchSize,
                    platform->Name(), desc->threads_per_warp(), order));
  ASSERT_OK_AND_ASSIGN(
      auto kernel, executor->LoadKernel(custom_kernel.kernel_loader_spec()));

  int64_t free_bytes = 0;
  int64_t total_bytes = 0;
  if (!executor->DeviceMemoryUsage(&free_bytes, &total_bytes) ||
      free_bytes < static_cast<int64_t>(kRequiredBytes)) {
    GTEST_SKIP() << "Insufficient GPU memory for >2^32-element test (free="
                 << free_bytes << ", required=" << kRequiredBytes << ").";
  }

  // Declare host buffers before `cleanup` so `cleanup` synchronizes the stream
  // before any async H2D/D2H host buffer is destroyed on an early return.
  constexpr size_t kPrefixLen = 1024;
  std::vector<bfloat16> row0_prefix(kPrefixLen, bfloat16(0.0f));
  row0_prefix[0] = bfloat16(1.0f);
  row0_prefix[32] = bfloat16(2.0f);
  row0_prefix[64] = bfloat16(3.0f);
  row0_prefix[96] = bfloat16(4.0f);

  std::vector<bfloat16> last_row_prefix(kPrefixLen, bfloat16(0.0f));
  last_row_prefix[128] = bfloat16(10.0f);
  last_row_prefix[256] = bfloat16(20.0f);
  last_row_prefix[512] = bfloat16(30.0f);
  last_row_prefix[992] = bfloat16(40.0f);

  std::vector<bfloat16> row0_vals(kK);
  std::vector<uint32_t> row0_idxs(kK);
  std::vector<bfloat16> last_row_vals(kK);
  std::vector<uint32_t> last_row_idxs(kK);

  se::DeviceAddress<bfloat16> input_buffer =
      executor->AllocateArray<bfloat16>(kTotalInputElements, 0);
  se::DeviceAddress<bfloat16> output_values =
      executor->AllocateArray<bfloat16>(kTotalOutputElements, 0);
  se::DeviceAddress<uint32_t> output_indices =
      executor->AllocateArray<uint32_t>(kTotalOutputElements, 0);
  absl::Cleanup cleanup = [&] {
    (void)stream->BlockHostUntilDone();
    if (!input_buffer.is_null()) {
      executor->Deallocate(&input_buffer);
    }
    if (!output_values.is_null()) {
      executor->Deallocate(&output_values);
    }
    if (!output_indices.is_null()) {
      executor->Deallocate(&output_indices);
    }
  };
  ASSERT_FALSE(input_buffer.is_null());
  ASSERT_FALSE(output_values.is_null());
  ASSERT_FALSE(output_indices.is_null());

  // Zero the ~8 GiB device buffer without allocating a matching host buffer,
  // then place distinct positive sentinels across different warps in row 0
  // and row 65536.
  ASSERT_OK(stream->MemZero(&input_buffer, kInputBytes));

  se::DeviceAddress<bfloat16> row0_slice = input_buffer.GetSlice(0, kPrefixLen);
  se::DeviceAddress<bfloat16> last_row_slice =
      input_buffer.GetSlice(uint64_t{kLastRow} * kN, kPrefixLen);
  ASSERT_OK(stream->Memcpy(&row0_slice, row0_prefix.data(),
                           kPrefixLen * sizeof(bfloat16)));
  ASSERT_OK(stream->Memcpy(&last_row_slice, last_row_prefix.data(),
                           kPrefixLen * sizeof(bfloat16)));

  ASSERT_OK(stream->MemZero(&output_values, kOutputValuesBytes));
  ASSERT_OK(stream->MemZero(&output_indices, kOutputIndicesBytes));

  stream_executor::KernelArgsDeviceAddressArray arr(
      std::vector<se::DeviceAddressBase>(
          {input_buffer, output_values, output_indices}),
      custom_kernel.shared_memory_bytes());
  ASSERT_OK(kernel->Launch(custom_kernel.thread_dims(),
                           custom_kernel.block_dims(), stream.get(), arr));

  ASSERT_OK(stream->Memcpy(row0_vals.data(), output_values.GetSlice(0, kK),
                           kK * sizeof(bfloat16)));
  ASSERT_OK(stream->Memcpy(row0_idxs.data(), output_indices.GetSlice(0, kK),
                           kK * sizeof(uint32_t)));
  ASSERT_OK(stream->Memcpy(last_row_vals.data(),
                           output_values.GetSlice(uint64_t{kLastRow} * kK, kK),
                           kK * sizeof(bfloat16)));
  ASSERT_OK(stream->Memcpy(last_row_idxs.data(),
                           output_indices.GetSlice(uint64_t{kLastRow} * kK, kK),
                           kK * sizeof(uint32_t)));
  ASSERT_OK(stream->BlockHostUntilDone());

  EXPECT_THAT(row0_vals, ElementsAre(bfloat16(4.0f), bfloat16(3.0f),
                                     bfloat16(2.0f), bfloat16(1.0f)));
  EXPECT_THAT(row0_idxs, ElementsAre(96u, 64u, 32u, 0u));
  EXPECT_THAT(last_row_vals, ElementsAre(bfloat16(40.0f), bfloat16(30.0f),
                                         bfloat16(20.0f), bfloat16(10.0f)));
  EXPECT_THAT(last_row_idxs, ElementsAre(992u, 512u, 256u, 128u));
}

INSTANTIATE_TEST_SUITE_P(TopKLargeOffsetTests, TopKKernelLargeOffsetTest,
                         Values(Order::kTotal, Order::kPartial),
                         [](const auto& info) {
                           return info.param == Order::kTotal ? "Total"
                                                              : "Partial";
                         });

namespace {

uint16_t Bf16ToBits(bfloat16 x) {
  uint16_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  return bits;
}

bfloat16 BitsToBf16(uint16_t bits) {
  bfloat16 x;
  std::memcpy(&x, &bits, sizeof(x));
  return x;
}

}  // namespace

// Verifies BF16 with `n < 65535` (dispatched with `uint16_t` indices), `k < K`,
// `output_indices` tie-breaking (`~idx`), and special floats (`NaN`, `±0.0`,
// `±Inf`) across both `Order::kTotal` (32-bit packed `Descending`) and
// `Order::kPartial` (4-byte `absl::bit_cast<uint32_t>` shuffle).
using TopKKernelBf16Uint16Test = ::testing::TestWithParam<Order>;

TEST_P(TopKKernelBf16Uint16Test, SpecialValuesAndTies) {
  using ::testing::ElementsAreArray;
  const Order order = GetParam();

  ASSERT_OK_AND_ASSIGN(std::string canonical_name,
                       PlatformUtil::CanonicalPlatformName("gpu"));
  std::string name = absl::AsciiStrToUpper(canonical_name);
  if (name == "SYCL") {
    GTEST_SKIP() << "No specialization exists for SYCL/oneAPI backend.";
  }
  ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                       se::PlatformManager::PlatformWithName(name));
  ASSERT_OK_AND_ASSIGN(se::StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(auto stream, executor->CreateStream());

  // `kN < 65535` selects `uint16_t` indices; `kK = 12 < K = 16` exercises
  // `MergeTopKs` output bounds.
  constexpr size_t kN = 4099;
  constexpr size_t kK = 12;
  constexpr size_t kBatchSize = 2;

  const bfloat16 kPosInf = bfloat16(std::numeric_limits<float>::infinity());
  const bfloat16 kNegInf = bfloat16(-std::numeric_limits<float>::infinity());
  const bfloat16 kPosZero = BitsToBf16(0x0000u);
  const bfloat16 kNegZero = BitsToBf16(0x8000u);
  const bfloat16 kPosNan = BitsToBf16(0x7fc0u);
  const bfloat16 kNegNan = BitsToBf16(0xffc0u);

  std::vector<bfloat16> source(kBatchSize * kN, kNegInf);

  // Batch 0: ties across distinct warps and tail + `±Inf` + `±0.0`.
  // `-0.0` is placed at smaller indices than `+0.0` so total order (`+0.0 >
  // -0.0`) and partial order (`+0.0 == -0.0`, smaller index wins) diverge.
  source[100] = kPosInf;
  source[2048] = kPosInf;
  source[17] = bfloat16(5.0f);
  source[1025] = bfloat16(5.0f);
  source[4097] = bfloat16(5.0f);
  source[3000] = bfloat16(1.0f);
  source[50] = kNegZero;
  source[200] = kPosZero;
  source[350] = kNegZero;
  source[500] = kPosZero;
  source[777] = bfloat16(-2.0f);
  // Remaining slots (starting at index 0) hold `-Inf`.

  // Batch 1: for `Order::kTotal`, verify full IEEE total order including
  // `+qNaN > +Inf > ... > +0.0 > -0.0 > ... > -Inf > -qNaN` with ties; for
  // `Order::kPartial`, verify finite/`±Inf`/`±0.0` ties with distinct indices.
  bfloat16* row1 = source.data() + kN;
  if (order == Order::kTotal) {
    std::fill(row1, row1 + kN, kNegNan);
    row1[4098] = kPosNan;
    row1[33] = kPosNan;
    row1[512] = kPosInf;
    row1[1024] = bfloat16(3.0f);
    row1[64] = bfloat16(3.0f);
    row1[2000] = kPosZero;
    row1[10] = kNegZero;
    row1[888] = bfloat16(-3.0f);
    row1[99] = bfloat16(-3.0f);
    row1[1500] = kNegInf;
    row1[300] = kNegInf;
    // Remaining slots (starting at index 0) hold `-qNaN`.
  } else {
    row1[4098] = kPosInf;
    row1[33] = kPosInf;
    row1[1024] = bfloat16(3.0f);
    row1[64] = bfloat16(3.0f);
    row1[512] = bfloat16(3.0f);
    row1[10] = kNegZero;
    row1[2000] = kPosZero;
    row1[99] = bfloat16(-1.0f);
    row1[888] = bfloat16(-1.0f);
    row1[1500] = bfloat16(-4.0f);
    row1[300] = bfloat16(-8.0f);
    // Remaining slots (starting at index 0) hold `-Inf`.
  }

  std::vector<bfloat16> got_vals(kBatchSize * kK);
  std::vector<uint32_t> got_idxs(kBatchSize * kK);

  se::DeviceAddress<bfloat16> input_buffer =
      executor->AllocateArray<bfloat16>(kBatchSize * kN, 0);
  se::DeviceAddress<bfloat16> output_values =
      executor->AllocateArray<bfloat16>(kBatchSize * kK, 0);
  se::DeviceAddress<uint32_t> output_indices =
      executor->AllocateArray<uint32_t>(kBatchSize * kK, 0);
  absl::Cleanup cleanup = [&] {
    (void)stream->BlockHostUntilDone();
    if (!input_buffer.is_null()) {
      executor->Deallocate(&input_buffer);
    }
    if (!output_values.is_null()) {
      executor->Deallocate(&output_values);
    }
    if (!output_indices.is_null()) {
      executor->Deallocate(&output_indices);
    }
  };
  ASSERT_FALSE(input_buffer.is_null());
  ASSERT_FALSE(output_values.is_null());
  ASSERT_FALSE(output_indices.is_null());

  ASSERT_OK(stream->Memcpy(&input_buffer, source.data(),
                           source.size() * sizeof(bfloat16)));
  ASSERT_OK(
      stream->MemZero(&output_values, kBatchSize * kK * sizeof(bfloat16)));
  ASSERT_OK(
      stream->MemZero(&output_indices, kBatchSize * kK * sizeof(uint32_t)));

  ASSERT_OK_AND_ASSIGN(auto desc, platform->DescriptionForDevice(0));
  ASSERT_OK_AND_ASSIGN(
      auto custom_kernel,
      GetTopKKernel("topk", PrimitiveType::BF16, kN, kK, kBatchSize,
                    platform->Name(), desc->threads_per_warp(), order));
  ASSERT_OK_AND_ASSIGN(
      auto kernel, executor->LoadKernel(custom_kernel.kernel_loader_spec()));

  stream_executor::KernelArgsDeviceAddressArray arr(
      std::vector<se::DeviceAddressBase>(
          {input_buffer, output_values, output_indices}),
      custom_kernel.shared_memory_bytes());
  ASSERT_OK(kernel->Launch(custom_kernel.thread_dims(),
                           custom_kernel.block_dims(), stream.get(), arr));

  ASSERT_OK(stream->Memcpy(got_vals.data(), output_values,
                           got_vals.size() * sizeof(bfloat16)));
  ASSERT_OK(stream->Memcpy(got_idxs.data(), output_indices,
                           got_idxs.size() * sizeof(uint32_t)));
  ASSERT_OK(stream->BlockHostUntilDone());

  auto to_bits = [](const std::vector<bfloat16>& vals, size_t offset) {
    std::vector<uint16_t> bits(kK);
    for (size_t i = 0; i < kK; ++i) {
      bits[i] = Bf16ToBits(vals[offset + i]);
    }
    return bits;
  };

  std::vector<uint16_t> exp0_bits;
  std::vector<uint32_t> exp0_idxs;
  if (order == Order::kTotal) {
    exp0_bits = {Bf16ToBits(kPosInf),         Bf16ToBits(kPosInf),
                 Bf16ToBits(bfloat16(5.0f)),  Bf16ToBits(bfloat16(5.0f)),
                 Bf16ToBits(bfloat16(5.0f)),  Bf16ToBits(bfloat16(1.0f)),
                 Bf16ToBits(kPosZero),        Bf16ToBits(kPosZero),
                 Bf16ToBits(kNegZero),        Bf16ToBits(kNegZero),
                 Bf16ToBits(bfloat16(-2.0f)), Bf16ToBits(kNegInf)};
    exp0_idxs = {100u, 2048u, 17u, 1025u, 4097u, 3000u,
                 200u, 500u,  50u, 350u,  777u,  0u};
  } else {
    exp0_bits = {Bf16ToBits(kPosInf),         Bf16ToBits(kPosInf),
                 Bf16ToBits(bfloat16(5.0f)),  Bf16ToBits(bfloat16(5.0f)),
                 Bf16ToBits(bfloat16(5.0f)),  Bf16ToBits(bfloat16(1.0f)),
                 Bf16ToBits(kNegZero),        Bf16ToBits(kPosZero),
                 Bf16ToBits(kNegZero),        Bf16ToBits(kPosZero),
                 Bf16ToBits(bfloat16(-2.0f)), Bf16ToBits(kNegInf)};
    exp0_idxs = {100u, 2048u, 17u,  1025u, 4097u, 3000u,
                 50u,  200u,  350u, 500u,  777u,  0u};
  }
  EXPECT_THAT(to_bits(got_vals, 0), ElementsAreArray(exp0_bits));
  EXPECT_THAT(std::vector<uint32_t>(got_idxs.begin(), got_idxs.begin() + kK),
              ElementsAreArray(exp0_idxs));

  std::vector<uint16_t> exp1_bits;
  std::vector<uint32_t> exp1_idxs;
  if (order == Order::kTotal) {
    exp1_bits = {Bf16ToBits(kPosNan),         Bf16ToBits(kPosNan),
                 Bf16ToBits(kPosInf),         Bf16ToBits(bfloat16(3.0f)),
                 Bf16ToBits(bfloat16(3.0f)),  Bf16ToBits(kPosZero),
                 Bf16ToBits(kNegZero),        Bf16ToBits(bfloat16(-3.0f)),
                 Bf16ToBits(bfloat16(-3.0f)), Bf16ToBits(kNegInf),
                 Bf16ToBits(kNegInf),         Bf16ToBits(kNegNan)};
    exp1_idxs = {33u, 4098u, 512u, 64u,  1024u, 2000u,
                 10u, 99u,   888u, 300u, 1500u, 0u};
  } else {
    exp1_bits = {Bf16ToBits(kPosInf),         Bf16ToBits(kPosInf),
                 Bf16ToBits(bfloat16(3.0f)),  Bf16ToBits(bfloat16(3.0f)),
                 Bf16ToBits(bfloat16(3.0f)),  Bf16ToBits(kNegZero),
                 Bf16ToBits(kPosZero),        Bf16ToBits(bfloat16(-1.0f)),
                 Bf16ToBits(bfloat16(-1.0f)), Bf16ToBits(bfloat16(-4.0f)),
                 Bf16ToBits(bfloat16(-8.0f)), Bf16ToBits(kNegInf)};
    exp1_idxs = {33u,   4098u, 64u,  512u,  1024u, 10u,
                 2000u, 99u,   888u, 1500u, 300u,  0u};
  }
  EXPECT_THAT(to_bits(got_vals, kK), ElementsAreArray(exp1_bits));
  EXPECT_THAT(std::vector<uint32_t>(got_idxs.begin() + kK, got_idxs.end()),
              ElementsAreArray(exp1_idxs));
}

INSTANTIATE_TEST_SUITE_P(TopKBf16Uint16Tests, TopKKernelBf16Uint16Test,
                         Values(Order::kTotal, Order::kPartial),
                         [](const auto& info) {
                           return info.param == Order::kTotal ? "Total"
                                                              : "Partial";
                         });

}  // namespace xla::gpu::kernel::topk
