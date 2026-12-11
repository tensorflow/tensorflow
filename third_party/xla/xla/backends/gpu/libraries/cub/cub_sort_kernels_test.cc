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

#include "xla/backends/gpu/libraries/cub/cub_sort_kernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ios>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/libraries/cub/cub_sort_planner.h"
#include "xla/backends/gpu/libraries/cub/cub_sort_policy.h"
#include "xla/backends/gpu/libraries/cub/cub_sort_types.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/cuda/cuda_elf_utils.h"
#include "xla/stream_executor/cuda/cuda_fatbin.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/stream_executor/typed_kernel_factory.h"
#include "xla/tsl/util/maybe_owning_span.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

namespace se = ::stream_executor;
using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;

// Reference comparison matching CUB's radix sort ordering:
// - Integers: numeric `<` / `>`.
// - Floats: total-order-like except -0.0 and +0.0 compare equal (preserving
//   input order stably via std::stable_sort).
template <typename Key>
bool KeyLessThan(Key a, Key b, bool descending) {
  if constexpr (std::is_integral_v<Key>) {
    return descending ? (a > b) : (a < b);
  } else {
    auto to_ordered = [](Key v) -> uint64_t {
      using U = UnsignedIntegerTypeForSizeType<sizeof(Key)>;
      constexpr U kSignBit = static_cast<U>(U{1} << (sizeof(Key) * 8 - 1));
      U bits = absl::bit_cast<U>(v);
      if ((bits & static_cast<U>(~kSignBit)) == 0) {
        bits = 0;  // Equate -0.0 and +0.0.
      }
      const U mask = (bits & kSignBit) ? static_cast<U>(~U{0}) : kSignBit;
      return static_cast<uint64_t>(static_cast<U>(bits ^ mask));
    };
    uint64_t oa = to_ordered(a);
    uint64_t ob = to_ordered(b);
    return descending ? (oa > ob) : (oa < ob);
  }
}

template <typename Key>
std::vector<Key> GenerateKeys(int64_t count, uint32_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<Key> keys(count);
  if constexpr (std::is_integral_v<Key>) {
    std::uniform_int_distribution<uint64_t> dist(0, 1000000);
    for (int64_t i = 0; i < count; ++i) {
      // Mix wide range and duplicates to exercise tie-breaking and stability.
      uint64_t raw = (i % 7 == 0) ? (dist(rng) % 16) : rng();
      keys[i] = static_cast<Key>(raw);
    }
  } else {
    std::uniform_real_distribution<double> dist(-1000.0, 1000.0);
    for (int64_t i = 0; i < count; ++i) {
      double val = (i % 11 == 0) ? static_cast<double>((i % 5) - 2) : dist(rng);
      if (i % 37 == 0) {
        val = -0.0;
      } else if (i % 41 == 0) {
        val = 0.0;
      }
      keys[i] = static_cast<Key>(val);
    }
  }
  return keys;
}

template <typename Key>
void ExpectKeysBitEqual(const std::vector<Key>& actual,
                        const std::vector<Key>& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  using U = UnsignedIntegerTypeForSizeType<sizeof(Key)>;
  for (size_t i = 0; i < actual.size(); ++i) {
    const uint64_t a = static_cast<uint64_t>(absl::bit_cast<U>(actual[i]));
    const uint64_t e = static_cast<uint64_t>(absl::bit_cast<U>(expected[i]));
    if (a != e) {
      ADD_FAILURE() << "Mismatch at index " << i << ": actual=0x" << std::hex
                    << a << " expected=0x" << e << std::dec;
      return;
    }
  }
}

class CubSortKernelsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                         se::PlatformManager::PlatformWithName("CUDA"));
    ASSERT_OK_AND_ASSIGN(executor_, platform->ExecutorForDevice(0));
    ASSERT_OK_AND_ASSIGN(stream_, executor_->CreateStream());
    allocator_ =
        std::make_unique<se::StreamExecutorAddressAllocator>(executor_);
    cc_ = executor_->GetDeviceDescription().cuda_compute_capability();
    sm_version_ = CanonicalCubSortPolicySmVersion(cc_.major);
  }

  absl::StatusOr<se::ScopedDeviceAddress<uint8_t>> Allocate(int64_t bytes) {
    return allocator_->Allocate(executor_->device_ordinal(), bytes);
  }

  template <typename Key>
  void RunSingleTileKeysWithInput(PrimitiveType key_type,
                                  const std::vector<Key>& h_in,
                                  int32_t segment_size, int64_t batch_size,
                                  bool descending, bool split_chunks = false) {
    ASSERT_OK_AND_ASSIGN(se::KernelLoaderSpec spec,
                         GetCubSortSingleTileKernelSpec(key_type, std::nullopt,
                                                        descending, cc_));
    using KernelFactory =
        se::TypedKernelFactory<se::DeviceAddressBase, se::DeviceAddressBase,
                               int32_t>;
    ASSERT_OK_AND_ASSIGN(auto kernel, KernelFactory::Create(executor_, spec));

    const CubRadixSortPolicySpec policy = GetCubRadixSortPolicySpec(
        sm_version_, sizeof(Key), /*value_byte_size=*/0,
        std::is_same_v<Key, float>);
    ASSERT_LE(segment_size, policy.single_tile.tile_items());

    const int64_t total_items = batch_size * segment_size;
    ASSERT_EQ(h_in.size(), total_items);
    std::vector<Key> h_expected = h_in;
    for (int64_t b = 0; b < batch_size; ++b) {
      auto begin = h_expected.begin() + b * segment_size;
      std::stable_sort(begin, begin + segment_size, [descending](Key a, Key b) {
        return KeyLessThan(a, b, descending);
      });
    }

    const int64_t byte_size = total_items * sizeof(Key);
    const int64_t alloc_bytes = std::max<int64_t>(byte_size, sizeof(Key));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> d_in,
                         Allocate(alloc_bytes));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> d_out,
                         Allocate(alloc_bytes));
    if (byte_size > 0) {
      ASSERT_OK(stream_->Memcpy(d_in.ptr(), h_in.data(), byte_size));
    }
    ASSERT_OK(stream_->MemZero(d_out.ptr(), alloc_bytes));

    // Pass explicit 0 dynamic shared memory: CUB kernels use static __shared__
    // storage only, and TypedKernel::Launch without an explicit shmem_bytes
    // argument forwards static shared memory metadata as dynamic shared memory
    // (doubling shared memory usage and exceeding T4's 64 KiB opt-in limit).
    if (split_chunks && batch_size >= 2) {
      const int64_t first = batch_size / 2;
      const int64_t first_bytes = first * segment_size * sizeof(Key);
      se::DeviceAddressBase d_in_second(
          static_cast<char*>(d_in->opaque()) + first_bytes,
          byte_size - first_bytes);
      se::DeviceAddressBase d_out_second(
          static_cast<char*>(d_out->opaque()) + first_bytes,
          byte_size - first_bytes);
      ASSERT_OK(kernel.Launch(se::ThreadDim(policy.single_tile.block_threads),
                              se::BlockDim(first), /*shmem_bytes=*/0,
                              stream_.get(), *d_in, *d_out, segment_size));
      ASSERT_OK(kernel.Launch(se::ThreadDim(policy.single_tile.block_threads),
                              se::BlockDim(batch_size - first),
                              /*shmem_bytes=*/0, stream_.get(), d_in_second,
                              d_out_second, segment_size));
    } else {
      ASSERT_OK(kernel.Launch(se::ThreadDim(policy.single_tile.block_threads),
                              se::BlockDim(batch_size), /*shmem_bytes=*/0,
                              stream_.get(), *d_in, *d_out, segment_size));
    }

    std::vector<Key> h_out(total_items);
    if (byte_size > 0) {
      ASSERT_OK(stream_->Memcpy(h_out.data(), *d_out, byte_size));
    }
    ASSERT_OK(stream_->BlockHostUntilDone());

    ExpectKeysBitEqual(h_out, h_expected);
  }

  template <typename Key>
  void RunSingleTileKeys(PrimitiveType key_type, int32_t segment_size,
                         int64_t batch_size, bool descending,
                         bool split_chunks = false) {
    RunSingleTileKeysWithInput<Key>(
        key_type, GenerateKeys<Key>(batch_size * segment_size, 12345),
        segment_size, batch_size, descending, split_chunks);
  }

  template <typename Key, typename Value>
  void RunSingleTilePairs(PrimitiveType key_type, PrimitiveType val_type,
                          const std::vector<Key>& h_keys_in,
                          int32_t segment_size, int64_t batch_size,
                          bool descending) {
    ASSERT_OK_AND_ASSIGN(
        se::KernelLoaderSpec spec,
        GetCubSortSingleTileKernelSpec(key_type, val_type, descending, cc_));
    using KernelFactory =
        se::TypedKernelFactory<se::DeviceAddressBase, se::DeviceAddressBase,
                               se::DeviceAddressBase, se::DeviceAddressBase,
                               int32_t>;
    ASSERT_OK_AND_ASSIGN(auto kernel, KernelFactory::Create(executor_, spec));

    const CubRadixSortPolicySpec policy = GetCubRadixSortPolicySpec(
        sm_version_, sizeof(Key), sizeof(Value), std::is_same_v<Key, float>);
    ASSERT_LE(segment_size, policy.single_tile.tile_items());

    const int64_t total_items = batch_size * segment_size;
    ASSERT_EQ(h_keys_in.size(), total_items);
    std::vector<Value> h_vals_in(total_items);
    for (int64_t i = 0; i < total_items; ++i) {
      h_vals_in[i] = static_cast<Value>(i);
    }

    std::vector<std::pair<Key, Value>> pairs(total_items);
    for (int64_t i = 0; i < total_items; ++i) {
      pairs[i] = {h_keys_in[i], h_vals_in[i]};
    }
    for (int64_t b = 0; b < batch_size; ++b) {
      auto begin = pairs.begin() + b * segment_size;
      std::stable_sort(begin, begin + segment_size,
                       [descending](const auto& a, const auto& b) {
                         return KeyLessThan(a.first, b.first, descending);
                       });
    }
    std::vector<Key> expected_keys(total_items);
    std::vector<Value> expected_vals(total_items);
    for (int64_t i = 0; i < total_items; ++i) {
      expected_keys[i] = pairs[i].first;
      expected_vals[i] = pairs[i].second;
    }

    const int64_t key_bytes = total_items * sizeof(Key);
    const int64_t val_bytes = total_items * sizeof(Value);
    const int64_t key_alloc = std::max<int64_t>(key_bytes, sizeof(Key));
    const int64_t val_alloc = std::max<int64_t>(val_bytes, sizeof(Value));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> d_keys_in,
                         Allocate(key_alloc));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> d_keys_out,
                         Allocate(key_alloc));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> d_vals_in,
                         Allocate(val_alloc));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> d_vals_out,
                         Allocate(val_alloc));
    if (key_bytes > 0) {
      ASSERT_OK(stream_->Memcpy(d_keys_in.ptr(), h_keys_in.data(), key_bytes));
      ASSERT_OK(stream_->Memcpy(d_vals_in.ptr(), h_vals_in.data(), val_bytes));
    }

    ASSERT_OK(kernel.Launch(se::ThreadDim(policy.single_tile.block_threads),
                            se::BlockDim(batch_size), /*shmem_bytes=*/0,
                            stream_.get(), *d_keys_in, *d_keys_out, *d_vals_in,
                            *d_vals_out, segment_size));

    std::vector<Key> h_keys_out(total_items);
    std::vector<Value> h_vals_out(total_items);
    if (key_bytes > 0) {
      ASSERT_OK(stream_->Memcpy(h_keys_out.data(), *d_keys_out, key_bytes));
      ASSERT_OK(stream_->Memcpy(h_vals_out.data(), *d_vals_out, val_bytes));
    }
    ASSERT_OK(stream_->BlockHostUntilDone());

    ExpectKeysBitEqual(h_keys_out, expected_keys);
    EXPECT_EQ(h_vals_out, expected_vals);
  }

  template <typename Key, typename Value = void>
  void RunOnesweep(
      PrimitiveType key_type, std::optional<PrimitiveType> val_type,
      const std::vector<Key>& keys_in, bool descending,
      std::optional<int32_t> portion_size_override = std::nullopt) {
    constexpr bool kHasValues = !std::is_void_v<Value>;
    using SafeValue = std::conditional_t<kHasValues, Value, uint8_t>;
    ASSERT_EQ(val_type.has_value(), kHasValues);

    const int64_t num_items = keys_in.size();
    ASSERT_OK_AND_ASSIGN(
        CubSortExecutionPlan plan,
        PlanCubSortExecution(cc_, key_type, val_type, num_items,
                             /*batch_size=*/1,
                             CubSortPlanOptions{portion_size_override}));
    const auto* onesweep_plan =
        std::get_if<CubSortOnesweepPlan>(&plan.mode_plan);
    ASSERT_NE(onesweep_plan, nullptr);

    ASSERT_OK_AND_ASSIGN(
        CubSortOnesweepKernelSpecs specs,
        GetCubSortOnesweepKernelSpecs(key_type, val_type, descending, cc_));
    const std::optional<se::CudaCubinInMemory> cubin =
        specs.histogram.cuda_cubin_in_memory();
    ASSERT_TRUE(cubin.has_value());
    if (se::cuda::IsCudaElf(cubin->cubin_bytes)) {
      ASSERT_TRUE(specs.histogram_attrs.has_value());
      EXPECT_GT(specs.histogram_attrs->num_regs, 0);
      EXPECT_GT(specs.histogram_attrs->static_shared_size_bytes, 0);
    }

    using HistogramFactory =
        se::TypedKernelFactory<se::DeviceAddressBase, se::DeviceAddressBase,
                               CubGlobalOffset, int32_t, int32_t>;
    using ExclusiveSumFactory =
        se::TypedKernelFactory<se::DeviceAddressBase, se::DeviceAddressBase,
                               se::DeviceAddressBase, int32_t>;
    using OnesweepKeysFactory =
        se::TypedKernelFactory<se::DeviceAddressBase, se::DeviceAddressBase,
                               se::DeviceAddressBase, se::DeviceAddressBase,
                               se::DeviceAddressBase, se::DeviceAddressBase,
                               int64_t, int32_t, int32_t, int32_t>;
    using OnesweepPairsFactory =
        se::TypedKernelFactory<se::DeviceAddressBase, se::DeviceAddressBase,
                               se::DeviceAddressBase, se::DeviceAddressBase,
                               se::DeviceAddressBase, se::DeviceAddressBase,
                               se::DeviceAddressBase, se::DeviceAddressBase,
                               int64_t, int32_t, int32_t, int32_t>;
    using OnesweepFactory = std::conditional_t<kHasValues, OnesweepPairsFactory,
                                               OnesweepKeysFactory>;

    ASSERT_OK_AND_ASSIGN(auto histogram_kernel,
                         HistogramFactory::Create(executor_, specs.histogram));
    ASSERT_OK_AND_ASSIGN(
        auto exclusive_sum_kernel,
        ExclusiveSumFactory::Create(executor_, specs.exclusive_sum));
    ASSERT_OK_AND_ASSIGN(auto onesweep_kernel,
                         OnesweepFactory::Create(executor_, specs.onesweep));

    const int64_t key_bytes = num_items * sizeof(Key);
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> keys_in_buffer,
                         Allocate(key_bytes));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> keys_out_buffer,
                         Allocate(key_bytes));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> scratch_buffer,
                         Allocate(plan.scratch_bytes));
    ASSERT_OK(stream_->Memcpy(keys_in_buffer.ptr(), keys_in.data(), key_bytes));

    std::vector<SafeValue> values_in;
    std::optional<se::ScopedDeviceAddress<uint8_t>> values_in_buffer;
    std::optional<se::ScopedDeviceAddress<uint8_t>> values_out_buffer;
    if constexpr (kHasValues) {
      values_in.resize(num_items);
      for (int64_t i = 0; i < num_items; ++i) {
        values_in[i] = static_cast<SafeValue>(i);
      }
      const int64_t val_bytes = num_items * sizeof(SafeValue);
      ASSERT_OK_AND_ASSIGN(values_in_buffer, Allocate(val_bytes));
      ASSERT_OK_AND_ASSIGN(values_out_buffer, Allocate(val_bytes));
      ASSERT_OK(stream_->Memcpy(values_in_buffer->ptr(), values_in.data(),
                                val_bytes));
    }

    auto slice = [&](CubSortScratchRange r) {
      return r.size == 0
                 ? se::DeviceAddressBase(nullptr, 0)
                 : se::DeviceAddressBase(
                       static_cast<char*>(scratch_buffer->opaque()) + r.offset,
                       r.size);
    };
    auto resolve = [&](CubSortBufferRole role, se::DeviceAddressBase in,
                       se::DeviceAddressBase out, CubSortScratchRange tmp) {
      switch (role) {
        case CubSortBufferRole::kIn:
          return in;
        case CubSortBufferRole::kOut:
          return out;
        case CubSortBufferRole::kTmp:
          return slice(tmp);
      }
    };

    se::DeviceAddressBase bins_raw = slice(onesweep_plan->bins_raw);
    se::DeviceAddressBase bins_portion0 = slice(onesweep_plan->bins_portion0);
    se::DeviceAddressBase ctrs_all = slice(onesweep_plan->ctrs_all);
    ASSERT_OK(stream_->MemZero(&bins_raw, onesweep_plan->bins_raw.size));
    // Poison ctrs_all with non-zero bytes to verify ExclusiveSum zeroes all
    // counter slots.
    ASSERT_OK(stream_->Memset32(&ctrs_all, 0x5a5a5a5au,
                                onesweep_plan->ctrs_all.size));

    const int64_t histogram_grid =
        std::min<int64_t>(executor_->GetDeviceDescription().core_count() * 2,
                          (num_items + plan.policy.histogram.tile_items() - 1) /
                              plan.policy.histogram.tile_items());
    ASSERT_OK(histogram_kernel.Launch(
        se::ThreadDim(plan.policy.histogram.block_threads),
        se::BlockDim(histogram_grid), /*shmem_bytes=*/0, stream_.get(),
        bins_raw, *keys_in_buffer, static_cast<CubGlobalOffset>(num_items),
        int32_t{0}, static_cast<int32_t>(sizeof(Key) * 8)));
    ASSERT_OK(exclusive_sum_kernel.Launch(
        se::ThreadDim(plan.policy.exclusive_sum.block_threads),
        se::BlockDim(onesweep_plan->num_passes), /*shmem_bytes=*/0,
        stream_.get(), bins_raw, bins_portion0, ctrs_all,
        static_cast<int32_t>(onesweep_plan->num_portions)));

    for (const CubSortOnesweepPassLaunch& step : onesweep_plan->launches) {
      se::DeviceAddressBase lookback = slice(step.lookback);
      ASSERT_OK(stream_->MemZero(&lookback, step.lookback.size));
      se::DeviceAddressBase bins_out = step.bins_out.has_value()
                                           ? slice(*step.bins_out)
                                           : se::DeviceAddressBase(nullptr, 0);
      se::DeviceAddressBase keys_src =
          resolve(step.src_role, *keys_in_buffer, *keys_out_buffer,
                  onesweep_plan->keys_tmp);
      se::DeviceAddressBase keys_dst =
          resolve(step.dst_role, *keys_in_buffer, *keys_out_buffer,
                  onesweep_plan->keys_tmp);
      if constexpr (kHasValues) {
        se::DeviceAddressBase vals_src =
            resolve(step.src_role, **values_in_buffer, **values_out_buffer,
                    onesweep_plan->vals_tmp);
        se::DeviceAddressBase vals_dst =
            resolve(step.dst_role, **values_in_buffer, **values_out_buffer,
                    onesweep_plan->vals_tmp);
        ASSERT_OK(onesweep_kernel.Launch(
            se::ThreadDim(plan.policy.onesweep.block_threads),
            se::BlockDim(step.grid_x), /*shmem_bytes=*/0, stream_.get(),
            lookback, slice(step.ctr), bins_out, slice(step.bins_in), keys_dst,
            keys_src, vals_dst, vals_src, step.portion_item_offset,
            step.portion_num_items, step.current_bit, step.num_bits));
      } else {
        ASSERT_OK(onesweep_kernel.Launch(
            se::ThreadDim(plan.policy.onesweep.block_threads),
            se::BlockDim(step.grid_x), /*shmem_bytes=*/0, stream_.get(),
            lookback, slice(step.ctr), bins_out, slice(step.bins_in), keys_dst,
            keys_src, step.portion_item_offset, step.portion_num_items,
            step.current_bit, step.num_bits));
      }
    }

    std::vector<Key> keys_out(num_items);
    ASSERT_OK(stream_->Memcpy(keys_out.data(), *keys_out_buffer, key_bytes));
    if constexpr (kHasValues) {
      std::vector<SafeValue> values_out(num_items);
      ASSERT_OK(stream_->Memcpy(values_out.data(), **values_out_buffer,
                                num_items * sizeof(SafeValue)));
      ASSERT_OK(stream_->BlockHostUntilDone());

      std::vector<std::pair<Key, SafeValue>> pairs(num_items);
      for (int64_t i = 0; i < num_items; ++i) {
        pairs[i] = {keys_in[i], values_in[i]};
      }
      absl::c_stable_sort(pairs, [descending](const auto& a, const auto& b) {
        return KeyLessThan(a.first, b.first, descending);
      });
      std::vector<Key> expected_keys(num_items);
      std::vector<SafeValue> expected_values(num_items);
      for (int64_t i = 0; i < num_items; ++i) {
        expected_keys[i] = pairs[i].first;
        expected_values[i] = pairs[i].second;
      }
      ExpectKeysBitEqual(keys_out, expected_keys);
      EXPECT_EQ(values_out, expected_values);
    } else {
      ASSERT_OK(stream_->BlockHostUntilDone());

      std::vector<Key> expected = keys_in;
      absl::c_stable_sort(expected, [descending](Key a, Key b) {
        return KeyLessThan(a, b, descending);
      });
      ExpectKeysBitEqual(keys_out, expected);
    }
  }

  template <typename Key>
  void RunSegmentedMultiPassKeys(PrimitiveType key_type,
                                 const std::vector<Key>& keys_in,
                                 int32_t segment_size, int64_t batch_size,
                                 bool descending) {
    ASSERT_OK_AND_ASSIGN(CubSortSegmentedKernelSpecs specs,
                         GetCubSortSegmentedKernelSpecs(key_type, std::nullopt,
                                                        descending, cc_));

    using SegmentedSortFactory =
        se::TypedKernelFactory<se::DeviceAddressBase, se::DeviceAddressBase,
                               int32_t, int32_t, int32_t>;
    ASSERT_OK_AND_ASSIGN(auto primary_kernel, SegmentedSortFactory::Create(
                                                  executor_, specs.primary));
    ASSERT_OK_AND_ASSIGN(auto alt_kernel,
                         SegmentedSortFactory::Create(executor_, specs.alt));

    const CubRadixSortPolicySpec policy = GetCubRadixSortPolicySpec(
        sm_version_, sizeof(Key), /*value_byte_size=*/0,
        std::is_same_v<Key, float>);
    const int total_bits = static_cast<int>(sizeof(Key) * 8);
    const int primary_bits = policy.segmented.radix_bits;
    const int alt_bits = policy.alt_segmented.radix_bits;
    const int num_passes = (total_bits + primary_bits - 1) / primary_bits;
    const int max_alt_passes = num_passes * primary_bits - total_bits;
    const int alt_end_bit = std::min(total_bits, max_alt_passes * alt_bits);

    const int64_t total_items = batch_size * segment_size;
    ASSERT_EQ(keys_in.size(), total_items);
    const int64_t key_bytes = total_items * sizeof(Key);
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> keys_in_buffer,
                         Allocate(key_bytes));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> keys_out_buffer,
                         Allocate(key_bytes));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> keys_tmp_buffer,
                         Allocate(key_bytes));
    ASSERT_OK(stream_->Memcpy(keys_in_buffer.ptr(), keys_in.data(), key_bytes));
    ASSERT_OK(stream_->MemZero(keys_out_buffer.ptr(), key_bytes));
    ASSERT_OK(stream_->MemZero(keys_tmp_buffer.ptr(), key_bytes));

    int current_bit = 0;
    for (int pass = 0; pass < num_passes; ++pass) {
      const bool use_alt = current_bit < alt_end_bit;
      const int radix_bits = use_alt ? alt_bits : primary_bits;
      const int pass_bits = std::min(radix_bits, total_bits - current_bit);
      const int block_threads = use_alt ? policy.alt_segmented.block_threads
                                        : policy.segmented.block_threads;
      auto& kernel = use_alt ? alt_kernel : primary_kernel;

      const int remaining_passes = num_passes - 1 - pass;
      se::DeviceAddressBase keys_dst =
          (remaining_passes % 2 == 0) ? *keys_out_buffer : *keys_tmp_buffer;
      se::DeviceAddressBase keys_src =
          (pass == 0) ? *keys_in_buffer
                      : ((remaining_passes % 2 == 0) ? *keys_tmp_buffer
                                                     : *keys_out_buffer);

      const int64_t first_chunk = std::max<int64_t>(1, batch_size / 2);
      ASSERT_OK(kernel.Launch(se::ThreadDim(block_threads),
                              se::BlockDim(first_chunk), /*shmem_bytes=*/0,
                              stream_.get(), keys_src, keys_dst, segment_size,
                              current_bit, pass_bits));
      if (batch_size > first_chunk) {
        const int64_t key_offset = first_chunk * segment_size * sizeof(Key);
        se::DeviceAddressBase keys_src_second(
            static_cast<char*>(keys_src.opaque()) + key_offset,
            key_bytes - key_offset);
        se::DeviceAddressBase keys_dst_second(
            static_cast<char*>(keys_dst.opaque()) + key_offset,
            key_bytes - key_offset);
        ASSERT_OK(kernel.Launch(se::ThreadDim(block_threads),
                                se::BlockDim(batch_size - first_chunk),
                                /*shmem_bytes=*/0, stream_.get(),
                                keys_src_second, keys_dst_second, segment_size,
                                current_bit, pass_bits));
      }
      current_bit += pass_bits;
    }

    std::vector<Key> keys_out(total_items);
    std::vector<Key> keys_in_after(total_items);
    ASSERT_OK(stream_->Memcpy(keys_out.data(), *keys_out_buffer, key_bytes));
    ASSERT_OK(
        stream_->Memcpy(keys_in_after.data(), *keys_in_buffer, key_bytes));
    ASSERT_OK(stream_->BlockHostUntilDone());

    // Verify input buffer was not mutated.
    ExpectKeysBitEqual(keys_in_after, keys_in);

    std::vector<Key> expected_keys = keys_in;
    for (int64_t b = 0; b < batch_size; ++b) {
      auto begin = expected_keys.begin() + b * segment_size;
      std::stable_sort(begin, begin + segment_size, [descending](Key a, Key b) {
        return KeyLessThan(a, b, descending);
      });
    }
    ExpectKeysBitEqual(keys_out, expected_keys);
  }

  template <typename Key, typename Value>
  void RunSegmentedMultiPassPairs(PrimitiveType key_type,
                                  PrimitiveType val_type,
                                  const std::vector<Key>& keys_in,
                                  int32_t segment_size, int64_t batch_size,
                                  bool descending) {
    ASSERT_OK_AND_ASSIGN(
        CubSortSegmentedKernelSpecs specs,
        GetCubSortSegmentedKernelSpecs(key_type, val_type, descending, cc_));

    using SegmentedSortFactory =
        se::TypedKernelFactory<se::DeviceAddressBase, se::DeviceAddressBase,
                               se::DeviceAddressBase, se::DeviceAddressBase,
                               int32_t, int32_t, int32_t>;
    ASSERT_OK_AND_ASSIGN(auto primary_kernel, SegmentedSortFactory::Create(
                                                  executor_, specs.primary));
    ASSERT_OK_AND_ASSIGN(auto alt_kernel,
                         SegmentedSortFactory::Create(executor_, specs.alt));

    const CubRadixSortPolicySpec policy = GetCubRadixSortPolicySpec(
        sm_version_, sizeof(Key), sizeof(Value), std::is_same_v<Key, float>);
    const int total_bits = static_cast<int>(sizeof(Key) * 8);
    const int primary_bits = policy.segmented.radix_bits;
    const int alt_bits = policy.alt_segmented.radix_bits;
    const int num_passes = (total_bits + primary_bits - 1) / primary_bits;
    const int max_alt_passes = num_passes * primary_bits - total_bits;
    const int alt_end_bit = std::min(total_bits, max_alt_passes * alt_bits);

    const int64_t total_items = batch_size * segment_size;
    ASSERT_EQ(keys_in.size(), total_items);
    std::vector<Value> values_in(total_items);
    for (int64_t i = 0; i < total_items; ++i) {
      values_in[i] = static_cast<Value>(i);
    }

    const int64_t key_bytes = total_items * sizeof(Key);
    const int64_t val_bytes = total_items * sizeof(Value);
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> keys_in_buffer,
                         Allocate(key_bytes));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> keys_out_buffer,
                         Allocate(key_bytes));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> keys_tmp_buffer,
                         Allocate(key_bytes));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> values_in_buffer,
                         Allocate(val_bytes));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> values_out_buffer,
                         Allocate(val_bytes));
    ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> values_tmp_buffer,
                         Allocate(val_bytes));
    ASSERT_OK(stream_->Memcpy(keys_in_buffer.ptr(), keys_in.data(), key_bytes));
    ASSERT_OK(
        stream_->Memcpy(values_in_buffer.ptr(), values_in.data(), val_bytes));
    ASSERT_OK(stream_->MemZero(keys_out_buffer.ptr(), key_bytes));
    ASSERT_OK(stream_->MemZero(values_out_buffer.ptr(), val_bytes));

    int current_bit = 0;
    for (int pass = 0; pass < num_passes; ++pass) {
      const bool use_alt = current_bit < alt_end_bit;
      const int radix_bits = use_alt ? alt_bits : primary_bits;
      const int pass_bits = std::min(radix_bits, total_bits - current_bit);
      const int block_threads = use_alt ? policy.alt_segmented.block_threads
                                        : policy.segmented.block_threads;
      auto& kernel = use_alt ? alt_kernel : primary_kernel;

      const int remaining_passes = num_passes - 1 - pass;
      se::DeviceAddressBase keys_dst =
          (remaining_passes % 2 == 0) ? *keys_out_buffer : *keys_tmp_buffer;
      se::DeviceAddressBase keys_src =
          (pass == 0) ? *keys_in_buffer
                      : ((remaining_passes % 2 == 0) ? *keys_tmp_buffer
                                                     : *keys_out_buffer);
      se::DeviceAddressBase values_dst =
          (remaining_passes % 2 == 0) ? *values_out_buffer : *values_tmp_buffer;
      se::DeviceAddressBase values_src =
          (pass == 0) ? *values_in_buffer
                      : ((remaining_passes % 2 == 0) ? *values_tmp_buffer
                                                     : *values_out_buffer);

      // Exercise chunked grid launching with host-offset slices.
      const int64_t first_chunk = std::max<int64_t>(1, batch_size / 2);
      ASSERT_OK(kernel.Launch(
          se::ThreadDim(block_threads), se::BlockDim(first_chunk),
          /*shmem_bytes=*/0, stream_.get(), keys_src, keys_dst, values_src,
          values_dst, segment_size, current_bit, pass_bits));
      if (batch_size > first_chunk) {
        const int64_t key_offset = first_chunk * segment_size * sizeof(Key);
        const int64_t val_offset = first_chunk * segment_size * sizeof(Value);
        se::DeviceAddressBase keys_src_second(
            static_cast<char*>(keys_src.opaque()) + key_offset,
            key_bytes - key_offset);
        se::DeviceAddressBase keys_dst_second(
            static_cast<char*>(keys_dst.opaque()) + key_offset,
            key_bytes - key_offset);
        se::DeviceAddressBase values_src_second(
            static_cast<char*>(values_src.opaque()) + val_offset,
            val_bytes - val_offset);
        se::DeviceAddressBase values_dst_second(
            static_cast<char*>(values_dst.opaque()) + val_offset,
            val_bytes - val_offset);
        ASSERT_OK(kernel.Launch(
            se::ThreadDim(block_threads),
            se::BlockDim(batch_size - first_chunk), /*shmem_bytes=*/0,
            stream_.get(), keys_src_second, keys_dst_second, values_src_second,
            values_dst_second, segment_size, current_bit, pass_bits));
      }
      current_bit += pass_bits;
    }

    std::vector<Key> keys_out(total_items);
    std::vector<Value> values_out(total_items);
    std::vector<Key> keys_in_after(total_items);
    std::vector<Value> values_in_after(total_items);
    ASSERT_OK(stream_->Memcpy(keys_out.data(), *keys_out_buffer, key_bytes));
    ASSERT_OK(
        stream_->Memcpy(values_out.data(), *values_out_buffer, val_bytes));
    ASSERT_OK(
        stream_->Memcpy(keys_in_after.data(), *keys_in_buffer, key_bytes));
    ASSERT_OK(
        stream_->Memcpy(values_in_after.data(), *values_in_buffer, val_bytes));
    ASSERT_OK(stream_->BlockHostUntilDone());

    // Verify input buffers were not mutated across odd or even pass counts.
    ExpectKeysBitEqual(keys_in_after, keys_in);
    EXPECT_EQ(values_in_after, values_in);

    std::vector<std::pair<Key, Value>> pairs(total_items);
    for (int64_t i = 0; i < total_items; ++i) {
      pairs[i] = {keys_in[i], values_in[i]};
    }
    for (int64_t b = 0; b < batch_size; ++b) {
      auto begin = pairs.begin() + b * segment_size;
      std::stable_sort(begin, begin + segment_size,
                       [descending](const auto& a, const auto& b) {
                         return KeyLessThan(a.first, b.first, descending);
                       });
    }
    std::vector<Key> expected_keys(total_items);
    std::vector<Value> expected_values(total_items);
    for (int64_t i = 0; i < total_items; ++i) {
      expected_keys[i] = pairs[i].first;
      expected_values[i] = pairs[i].second;
    }
    ExpectKeysBitEqual(keys_out, expected_keys);
    EXPECT_EQ(values_out, expected_values);
  }

  se::StreamExecutor* executor_ = nullptr;
  std::unique_ptr<se::Stream> stream_;
  std::unique_ptr<se::StreamExecutorAddressAllocator> allocator_;
  se::CudaComputeCapability cc_;
  int sm_version_ = 800;
};

TEST_F(CubSortKernelsTest, SingleTileKeysAllTypes) {
  for (bool descending : {false, true}) {
    RunSingleTileKeys<bfloat16>(BF16, 257, 1, descending);
    RunSingleTileKeys<half>(F16, 257, 1, descending);
    RunSingleTileKeys<float>(F32, 1024, 4, descending, /*split_chunks=*/true);
    RunSingleTileKeys<double>(F64, 513, 2, descending);
    RunSingleTileKeys<int8_t>(S8, 300, 1, descending);
    RunSingleTileKeys<int16_t>(S16, 300, 1, descending);
    RunSingleTileKeys<int32_t>(S32, 4864, 1, descending);
    RunSingleTileKeys<int64_t>(S64, 2304, 1, descending);
    RunSingleTileKeys<uint8_t>(U8, 300, 3, descending);
    RunSingleTileKeys<uint16_t>(U16, 300, 3, descending);
    RunSingleTileKeys<uint32_t>(U32, 512, 2, descending);
    RunSingleTileKeys<uint64_t>(U64, 256, 2, descending);
  }
}

TEST_F(CubSortKernelsTest, SingleTilePairsAllTypes) {
  for (bool descending : {false, true}) {
    RunSingleTilePairs<uint8_t, uint16_t>(
        U8, U16, GenerateKeys<uint8_t>(300, 1), 300, 1, descending);
    RunSingleTilePairs<uint8_t, uint32_t>(
        U8, U32, GenerateKeys<uint8_t>(600, 2), 300, 2, descending);
    RunSingleTilePairs<uint8_t, uint64_t>(
        U8, U64, GenerateKeys<uint8_t>(300, 3), 300, 1, descending);

    RunSingleTilePairs<uint16_t, uint16_t>(
        U16, U16, GenerateKeys<uint16_t>(300, 4), 300, 1, descending);
    RunSingleTilePairs<uint16_t, uint32_t>(
        U16, U32, GenerateKeys<uint16_t>(600, 5), 300, 2, descending);
    RunSingleTilePairs<uint16_t, uint64_t>(
        U16, U64, GenerateKeys<uint16_t>(300, 6), 300, 1, descending);

    RunSingleTilePairs<int32_t, uint16_t>(
        S32, U16, GenerateKeys<int32_t>(300, 7), 300, 1, descending);
    RunSingleTilePairs<int32_t, uint32_t>(
        S32, U32, GenerateKeys<int32_t>(1024, 8), 512, 2, descending);
    RunSingleTilePairs<int32_t, uint64_t>(
        S32, U64, GenerateKeys<int32_t>(300, 9), 300, 1, descending);

    RunSingleTilePairs<uint32_t, uint16_t>(
        U32, U16, GenerateKeys<uint32_t>(300, 10), 300, 1, descending);
    RunSingleTilePairs<uint32_t, uint32_t>(
        U32, U32, GenerateKeys<uint32_t>(300, 11), 300, 1, descending);
    RunSingleTilePairs<uint32_t, uint64_t>(
        U32, U64, GenerateKeys<uint32_t>(300, 12), 300, 1, descending);

    RunSingleTilePairs<uint64_t, uint16_t>(
        U64, U16, GenerateKeys<uint64_t>(300, 13), 300, 1, descending);
    RunSingleTilePairs<uint64_t, uint32_t>(
        U64, U32, GenerateKeys<uint64_t>(300, 14), 300, 1, descending);
    RunSingleTilePairs<uint64_t, uint64_t>(
        U64, U64, GenerateKeys<uint64_t>(300, 15), 300, 1, descending);

    RunSingleTilePairs<float, uint16_t>(F32, U16, GenerateKeys<float>(300, 16),
                                        300, 1, descending);
    RunSingleTilePairs<float, uint32_t>(F32, U32, GenerateKeys<float>(1024, 17),
                                        512, 2, descending);
    RunSingleTilePairs<float, uint64_t>(F32, U64, GenerateKeys<float>(300, 18),
                                        300, 1, descending);
  }
}

TEST_F(CubSortKernelsTest, OnesweepKeysAndPairsBoundarySizes) {
  const CubRadixSortPolicySpec f32_policy =
      GetCubRadixSortPolicySpec(sm_version_, 4, 0, /*is_float32_key=*/true);
  const int32_t tile = f32_policy.onesweep.tile_items();
  for (int32_t n : {f32_policy.single_tile.tile_items() + 1, tile - 1, tile,
                    tile + 1, 2 * tile + 17}) {
    RunOnesweep<float>(F32, std::nullopt, GenerateKeys<float>(n, n),
                       /*descending=*/false);
    RunOnesweep<float>(F32, std::nullopt, GenerateKeys<float>(n, n + 1),
                       /*descending=*/true);
  }

  // Exercise all 12 keys-only and all 18 key-value pair Onesweep shards.
  for (bool descending : {false, true}) {
    RunOnesweep<uint8_t>(U8, std::nullopt, GenerateKeys<uint8_t>(10000, 101),
                         descending);
    RunOnesweep<int8_t>(S8, std::nullopt, GenerateKeys<int8_t>(10000, 102),
                        descending);
    RunOnesweep<bfloat16>(BF16, std::nullopt,
                          GenerateKeys<bfloat16>(10000, 103), descending);
    RunOnesweep<half>(F16, std::nullopt, GenerateKeys<half>(10000, 104),
                      descending);
    RunOnesweep<int16_t>(S16, std::nullopt, GenerateKeys<int16_t>(10000, 107),
                         descending);
    RunOnesweep<uint16_t>(U16, std::nullopt, GenerateKeys<uint16_t>(10000, 108),
                          descending);
    RunOnesweep<int32_t>(S32, std::nullopt, GenerateKeys<int32_t>(16384, 105),
                         descending);
    RunOnesweep<uint32_t>(U32, std::nullopt, GenerateKeys<uint32_t>(16384, 109),
                          descending);
    RunOnesweep<int64_t>(S64, std::nullopt, GenerateKeys<int64_t>(10000, 110),
                         descending);
    RunOnesweep<uint64_t>(U64, std::nullopt, GenerateKeys<uint64_t>(10000, 111),
                          descending);
    RunOnesweep<double>(F64, std::nullopt, GenerateKeys<double>(10000, 106),
                        descending);

    RunOnesweep<uint8_t, uint16_t>(U8, U16, GenerateKeys<uint8_t>(10000, 200),
                                   descending);
    RunOnesweep<uint8_t, uint32_t>(U8, U32, GenerateKeys<uint8_t>(10000, 201),
                                   descending);
    RunOnesweep<uint8_t, uint64_t>(U8, U64, GenerateKeys<uint8_t>(10000, 206),
                                   descending);

    RunOnesweep<uint16_t, uint16_t>(
        U16, U16, GenerateKeys<uint16_t>(10000, 207), descending);
    RunOnesweep<uint16_t, uint32_t>(
        U16, U32, GenerateKeys<uint16_t>(10000, 208), descending);
    RunOnesweep<uint16_t, uint64_t>(
        U16, U64, GenerateKeys<uint16_t>(10000, 202), descending);

    RunOnesweep<int32_t, uint16_t>(S32, U16, GenerateKeys<int32_t>(10000, 209),
                                   descending);
    RunOnesweep<int32_t, uint32_t>(S32, U32, GenerateKeys<int32_t>(16384, 203),
                                   descending);
    RunOnesweep<int32_t, uint64_t>(S32, U64, GenerateKeys<int32_t>(10000, 210),
                                   descending);

    RunOnesweep<uint32_t, uint16_t>(
        U32, U16, GenerateKeys<uint32_t>(10000, 211), descending);
    RunOnesweep<uint32_t, uint32_t>(
        U32, U32, GenerateKeys<uint32_t>(10000, 212), descending);
    RunOnesweep<uint32_t, uint64_t>(
        U32, U64, GenerateKeys<uint32_t>(10000, 213), descending);

    RunOnesweep<uint64_t, uint16_t>(
        U64, U16, GenerateKeys<uint64_t>(10000, 214), descending);
    RunOnesweep<uint64_t, uint32_t>(
        U64, U32, GenerateKeys<uint64_t>(10000, 215), descending);
    RunOnesweep<uint64_t, uint64_t>(
        U64, U64, GenerateKeys<uint64_t>(10000, 205), descending);

    RunOnesweep<float, uint16_t>(F32, U16, GenerateKeys<float>(10000, 216),
                                 descending);
    RunOnesweep<float, uint32_t>(F32, U32, GenerateKeys<float>(16384, 204),
                                 descending);
    RunOnesweep<float, uint64_t>(F32, U64, GenerateKeys<float>(10000, 217),
                                 descending);
  }
}

TEST_F(CubSortKernelsTest, OnesweepMultiPortionChaining) {
  // CUB's Onesweep requires every non-final portion size to be an exact
  // multiple of that configuration's Onesweep tile size (only the final
  // portion, where d_bins_out == nullptr, may contain a partial tail tile).
  const CubRadixSortPolicySpec s32_keys_policy =
      GetCubRadixSortPolicySpec(sm_version_, 4, 0, /*is_float32_key=*/false);
  const int32_t s32_portion = 2 * s32_keys_policy.onesweep.tile_items();
  const int32_t s32_num_items = 2 * s32_portion + 137;

  const CubRadixSortPolicySpec f32_pair_policy =
      GetCubRadixSortPolicySpec(sm_version_, 4, 4, /*is_float32_key=*/true);
  const int32_t f32_portion = 2 * f32_pair_policy.onesweep.tile_items();
  const int32_t f32_num_items = 2 * f32_portion + 137;

  for (bool descending : {false, true}) {
    RunOnesweep<int32_t>(S32, std::nullopt,
                         GenerateKeys<int32_t>(s32_num_items, 301), descending,
                         /*portion_size_override=*/s32_portion);
    RunOnesweep<float, uint32_t>(
        F32, U32, GenerateKeys<float>(f32_num_items, 302), descending,
        /*portion_size_override=*/f32_portion);
    // All-equal keys exercise AgentRadixSortOnesweep::ShortCircuitCopy +
    // UpdateBinsGlobal across portions.
    RunOnesweep<int32_t>(S32, std::nullopt,
                         std::vector<int32_t>(s32_num_items, 42), descending,
                         /*portion_size_override=*/s32_portion);
    RunOnesweep<float, uint32_t>(
        F32, U32, std::vector<float>(f32_num_items, -3.5f), descending,
        /*portion_size_override=*/f32_portion);
  }
}

TEST_F(CubSortKernelsTest, ExclusiveSumMultiIterationAnd64BitBins) {
  ASSERT_OK_AND_ASSIGN(CubSortOnesweepKernelSpecs specs,
                       GetCubSortOnesweepKernelSpecs(
                           U64, std::nullopt, /*descending=*/false, cc_));
  using ExclusiveSumFactory =
      se::TypedKernelFactory<se::DeviceAddressBase, se::DeviceAddressBase,
                             se::DeviceAddressBase, int32_t>;
  ASSERT_OK_AND_ASSIGN(
      auto exclusive_sum_kernel,
      ExclusiveSumFactory::Create(executor_, specs.exclusive_sum));

  constexpr int kNumPasses = 8;
  constexpr int32_t kNumPortions = 300;  // > 256 exercises loop stride.
  constexpr int64_t kTotalBins = kNumPasses * kCubSortOnesweepRadixDigits;
  constexpr int64_t kBinsBytes = kTotalBins * sizeof(CubGlobalOffset);
  constexpr int64_t kCountersBytes = static_cast<int64_t>(kNumPasses) *
                                     kNumPortions *
                                     kCubSortScratchAlignmentBytes;

  std::vector<CubGlobalOffset> bins_in(kTotalBins);
  std::vector<CubGlobalOffset> expected_bins_out(kTotalBins);
  for (int pass = 0; pass < kNumPasses; ++pass) {
    CubGlobalOffset running = 0;
    for (int bin = 0; bin < kCubSortOnesweepRadixDigits; ++bin) {
      const int idx = pass * kCubSortOnesweepRadixDigits + bin;
      // Values exceed UINT32_MAX to verify 64-bit BlockScan accumulation.
      bins_in[idx] = (CubGlobalOffset{1} << 32) +
                     static_cast<CubGlobalOffset>(pass * 1000 + bin);
      expected_bins_out[idx] = running;
      running += bins_in[idx];
    }
  }

  ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> bins_in_buffer,
                       Allocate(kBinsBytes));
  ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> bins_out_buffer,
                       Allocate(kBinsBytes));
  ASSERT_OK_AND_ASSIGN(se::ScopedDeviceAddress<uint8_t> counters_out_buffer,
                       Allocate(kCountersBytes));
  ASSERT_OK(stream_->Memcpy(bins_in_buffer.ptr(), bins_in.data(), kBinsBytes));
  ASSERT_OK(stream_->MemZero(bins_out_buffer.ptr(), kBinsBytes));
  ASSERT_OK(stream_->Memset32(counters_out_buffer.ptr(), 0x5a5a5a5au,
                              kCountersBytes));

  ASSERT_OK(exclusive_sum_kernel.Launch(
      se::ThreadDim(kCubSortExclusiveSumBlockThreads), se::BlockDim(kNumPasses),
      /*shmem_bytes=*/0, stream_.get(), *bins_in_buffer, *bins_out_buffer,
      *counters_out_buffer, kNumPortions));

  std::vector<CubGlobalOffset> bins_out(kTotalBins);
  std::vector<int32_t> counters_out(kCountersBytes / sizeof(int32_t));
  ASSERT_OK(stream_->Memcpy(bins_out.data(), *bins_out_buffer, kBinsBytes));
  ASSERT_OK(stream_->Memcpy(counters_out.data(), *counters_out_buffer,
                            kCountersBytes));
  ASSERT_OK(stream_->BlockHostUntilDone());

  EXPECT_EQ(bins_out, expected_bins_out);
  constexpr int64_t kCounterStrideInt32 =
      kCubSortScratchAlignmentBytes / static_cast<int64_t>(sizeof(int32_t));
  for (int32_t p = 0; p < kNumPortions; ++p) {
    for (int pass = 0; pass < kNumPasses; ++pass) {
      const int64_t slot = static_cast<int64_t>(p) * kNumPasses + pass;
      ASSERT_EQ(counters_out[slot * kCounterStrideInt32], 0)
          << "portion=" << p << " pass=" << pass;
    }
  }
}

TEST_F(CubSortKernelsTest, FloatEdgeCasesAndNegativeZeroStability) {
  const float neg_nan = -std::numeric_limits<float>::quiet_NaN();
  const float pos_nan = std::numeric_limits<float>::quiet_NaN();
  const float max_oob_f32 = absl::bit_cast<float>(uint32_t{0x7FFFFFFFu});
  const float min_oob_f32 = absl::bit_cast<float>(uint32_t{0xFFFFFFFFu});
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float pos_inf = std::numeric_limits<float>::infinity();

  // Include exact MakeDefaultOobKey sentinels (0x7FFFFFFF / 0xFFFFFFFF) in a
  // partial tile to verify valid sentinel keys stay ahead of OOB lanes.
  std::vector<float> base = {
      pos_nan,     max_oob_f32, 3.0f,    -0.0f,   +0.0f, neg_inf, -1.5f, +0.0f,
      min_oob_f32, -0.0f,       pos_inf, neg_nan, -0.0f, 0.0f,    3.0f,  -1.5f};

  // SingleTile stability with -0.0 / +0.0 / NaNs / Infs / OOB sentinels.
  for (bool descending : {false, true}) {
    RunSingleTilePairs<float, uint32_t>(F32, U32, base, base.size(), 1,
                                        descending);
  }

  // Integer OOB sentinel ties in partial tiles.
  const std::vector<int32_t> s32_sentinels = {
      std::numeric_limits<int32_t>::max(),
      std::numeric_limits<int32_t>::min(),
      0,
      -1,
      1,
      std::numeric_limits<int32_t>::max(),
      std::numeric_limits<int32_t>::min()};
  const std::vector<uint32_t> u32_sentinels = {
      std::numeric_limits<uint32_t>::max(), 0, 42,
      std::numeric_limits<uint32_t>::max(), 0};
  for (bool descending : {false, true}) {
    RunSingleTilePairs<int32_t, uint32_t>(S32, U32, s32_sentinels,
                                          s32_sentinels.size(), 1, descending);
    RunSingleTilePairs<uint32_t, uint32_t>(U32, U32, u32_sentinels,
                                           u32_sentinels.size(), 1, descending);
  }

  // BF16, F16, and F64 edge cases (NaN sentinels, Inf, subnormals, +/-0.0).
  const std::vector<bfloat16> bf16_edge = {
      absl::bit_cast<bfloat16>(uint16_t{0x7FFFu}),
      absl::bit_cast<bfloat16>(uint16_t{0xFFFFu}),
      absl::bit_cast<bfloat16>(uint16_t{0x7F80u}),
      absl::bit_cast<bfloat16>(uint16_t{0xFF80u}),
      absl::bit_cast<bfloat16>(uint16_t{0x0001u}),
      absl::bit_cast<bfloat16>(uint16_t{0x8001u}),
      absl::bit_cast<bfloat16>(uint16_t{0x8000u}),
      absl::bit_cast<bfloat16>(uint16_t{0x0000u}),
      bfloat16(1.5f),
      bfloat16(-2.5f),
  };
  const std::vector<half> f16_edge = {
      absl::bit_cast<half>(uint16_t{0x7FFFu}),
      absl::bit_cast<half>(uint16_t{0xFFFFu}),
      absl::bit_cast<half>(uint16_t{0x7C00u}),
      absl::bit_cast<half>(uint16_t{0xFC00u}),
      absl::bit_cast<half>(uint16_t{0x0001u}),
      absl::bit_cast<half>(uint16_t{0x8001u}),
      absl::bit_cast<half>(uint16_t{0x8000u}),
      absl::bit_cast<half>(uint16_t{0x0000u}),
      half(1.5f),
      half(-2.5f),
  };
  const std::vector<double> f64_edge = {
      absl::bit_cast<double>(uint64_t{0x7FFFFFFFFFFFFFFFULL}),
      absl::bit_cast<double>(uint64_t{0xFFFFFFFFFFFFFFFFULL}),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::denorm_min(),
      -std::numeric_limits<double>::denorm_min(),
      -0.0,
      +0.0,
      3.25,
      -7.5,
  };
  for (bool descending : {false, true}) {
    RunSingleTileKeysWithInput<bfloat16>(BF16, bf16_edge, bf16_edge.size(), 1,
                                         descending);
    RunSingleTileKeysWithInput<half>(F16, f16_edge, f16_edge.size(), 1,
                                     descending);
    RunSingleTileKeysWithInput<double>(F64, f64_edge, f64_edge.size(), 1,
                                       descending);
  }

  // Onesweep stability (repeat pattern past SingleTile threshold).
  std::vector<float> large;
  large.reserve(8192);
  while (large.size() < 8192) {
    for (float v : base) {
      if (large.size() < 8192) {
        large.push_back(v);
      }
    }
  }
  for (bool descending : {false, true}) {
    RunOnesweep<float, uint32_t>(F32, U32, large, descending);
  }

  // SegmentedMultiPass stability (2 segments of 8000 floats each, exceeding
  // SegmentedPolicy::tile_items() = 7488 so primary passes span multiple
  // tiles).
  std::vector<float> segmented;
  segmented.reserve(16000);
  while (segmented.size() < 16000) {
    for (float v : base) {
      if (segmented.size() < 16000) {
        segmented.push_back(v);
      }
    }
  }
  for (bool descending : {false, true}) {
    RunSegmentedMultiPassPairs<float, uint32_t>(F32, U32, segmented, 8000, 2,
                                                descending);
  }
}

TEST_F(CubSortKernelsTest, SegmentedMultiPassKeysAllTypes) {
  for (bool descending : {false, true}) {
    RunSegmentedMultiPassKeys<bfloat16>(
        BF16, GenerateKeys<bfloat16>(3 * 8000, 411), 8000, 3, descending);
    RunSegmentedMultiPassKeys<half>(F16, GenerateKeys<half>(3 * 8000, 412),
                                    8000, 3, descending);
    RunSegmentedMultiPassKeys<float>(F32, GenerateKeys<float>(3 * 8000, 413),
                                     8000, 3, descending);
    RunSegmentedMultiPassKeys<double>(F64, GenerateKeys<double>(3 * 4000, 414),
                                      4000, 3, descending);
    RunSegmentedMultiPassKeys<int8_t>(S8, GenerateKeys<int8_t>(3 * 5200, 415),
                                      5200, 3, descending);
    RunSegmentedMultiPassKeys<int16_t>(
        S16, GenerateKeys<int16_t>(3 * 8000, 416), 8000, 3, descending);
    RunSegmentedMultiPassKeys<int32_t>(
        S32, GenerateKeys<int32_t>(3 * 8000, 417), 8000, 3, descending);
    RunSegmentedMultiPassKeys<int64_t>(
        S64, GenerateKeys<int64_t>(3 * 4000, 418), 4000, 3, descending);
    RunSegmentedMultiPassKeys<uint8_t>(U8, GenerateKeys<uint8_t>(3 * 5200, 419),
                                       5200, 3, descending);
    RunSegmentedMultiPassKeys<uint16_t>(
        U16, GenerateKeys<uint16_t>(3 * 8000, 420), 8000, 3, descending);
    RunSegmentedMultiPassKeys<uint32_t>(
        U32, GenerateKeys<uint32_t>(3 * 8000, 421), 8000, 3, descending);
    RunSegmentedMultiPassKeys<uint64_t>(
        U64, GenerateKeys<uint64_t>(3 * 4000, 422), 4000, 3, descending);
  }
}

TEST_F(CubSortKernelsTest, SegmentedMultiPassPairsAndTileBoundaries) {
  const CubRadixSortPolicySpec f32_u32_policy =
      GetCubRadixSortPolicySpec(sm_version_, 4, 4, /*is_float32_key=*/true);
  const int32_t tile_4b = f32_u32_policy.segmented.tile_items();
  const int32_t alt_tile_4b = f32_u32_policy.alt_segmented.tile_items();
  const CubRadixSortPolicySpec f32_u64_policy =
      GetCubRadixSortPolicySpec(sm_version_, 4, 8, /*is_float32_key=*/true);
  const int32_t tile_8b = f32_u64_policy.segmented.tile_items();
  const int32_t alt_tile_8b = f32_u64_policy.alt_segmented.tile_items();

  // Exercise exact full-tile and multi-tile boundaries (ProcessFullTile +
  // bin_offset carry-over) for both primary and alt policies across 4B and 8B
  // dominant types.
  for (int32_t seg :
       {tile_4b - 1, tile_4b, tile_4b + 1, 2 * tile_4b + 17, alt_tile_4b - 1,
        alt_tile_4b, alt_tile_4b + 1, 2 * alt_tile_4b + 17}) {
    RunSegmentedMultiPassKeys<int32_t>(
        S32, GenerateKeys<int32_t>(2 * seg, 430 + seg), seg, 2,
        /*descending=*/false);
    RunSegmentedMultiPassPairs<float, uint32_t>(
        F32, U32, GenerateKeys<float>(2 * seg, 440 + seg), seg, 2,
        /*descending=*/true);
  }
  for (int32_t seg :
       {tile_8b - 1, tile_8b, tile_8b + 1, 2 * tile_8b + 17, alt_tile_8b - 1,
        alt_tile_8b, alt_tile_8b + 1, 2 * alt_tile_8b + 17}) {
    RunSegmentedMultiPassPairs<float, uint64_t>(
        F32, U64, GenerateKeys<float>(2 * seg, 450 + seg), seg, 2,
        /*descending=*/false);
  }

  // Exercise AgentRadixSortUpsweep's UNROLLED_ELEMENTS counter-flush loop
  // (6 * 7488 = 44,928 on SM60..SM100), AgentRadixSortDownsweep::Copy
  // short-circuit path (all-equal keys), and all 18 key-value pair shards.
  for (bool descending : {false, true}) {
    RunSegmentedMultiPassPairs<float, uint32_t>(
        F32, U32, GenerateKeys<float>(2 * 50000, 460), 50000, 2, descending);
    RunSegmentedMultiPassKeys<int32_t>(S32, std::vector<int32_t>(2 * 8000, 77),
                                       8000, 2, descending);
    RunSegmentedMultiPassPairs<float, uint32_t>(
        F32, U32, std::vector<float>(2 * 8000, 1.25f), 8000, 2, descending);

    RunSegmentedMultiPassPairs<uint8_t, uint16_t>(
        U8, U16, GenerateKeys<uint8_t>(4 * 5200, 400), 5200, 4, descending);
    RunSegmentedMultiPassPairs<uint8_t, uint32_t>(
        U8, U32, GenerateKeys<uint8_t>(5 * 8000, 401), 8000, 5, descending);
    RunSegmentedMultiPassPairs<uint8_t, uint64_t>(
        U8, U64, GenerateKeys<uint8_t>(3 * 4000, 407), 4000, 3, descending);

    RunSegmentedMultiPassPairs<uint16_t, uint16_t>(
        U16, U16, GenerateKeys<uint16_t>(4 * 8000, 402), 8000, 4, descending);
    RunSegmentedMultiPassPairs<uint16_t, uint32_t>(
        U16, U32, GenerateKeys<uint16_t>(3 * 8000, 408), 8000, 3, descending);
    RunSegmentedMultiPassPairs<uint16_t, uint64_t>(
        U16, U64, GenerateKeys<uint16_t>(3 * 4000, 409), 4000, 3, descending);

    RunSegmentedMultiPassPairs<int32_t, uint16_t>(
        S32, U16, GenerateKeys<int32_t>(3 * 8000, 410), 8000, 3, descending);
    RunSegmentedMultiPassPairs<int32_t, uint32_t>(
        S32, U32, GenerateKeys<int32_t>(3 * 8000, 403), 8000, 3, descending);
    RunSegmentedMultiPassPairs<int32_t, uint64_t>(
        S32, U64, GenerateKeys<int32_t>(3 * 4000, 423), 4000, 3, descending);

    RunSegmentedMultiPassPairs<uint32_t, uint16_t>(
        U32, U16, GenerateKeys<uint32_t>(3 * 8000, 424), 8000, 3, descending);
    RunSegmentedMultiPassPairs<uint32_t, uint32_t>(
        U32, U32, GenerateKeys<uint32_t>(3 * 8000, 406), 8000, 3, descending);
    RunSegmentedMultiPassPairs<uint32_t, uint64_t>(
        U32, U64, GenerateKeys<uint32_t>(3 * 4000, 425), 4000, 3, descending);

    RunSegmentedMultiPassPairs<uint64_t, uint16_t>(
        U64, U16, GenerateKeys<uint64_t>(3 * 4000, 426), 4000, 3, descending);
    RunSegmentedMultiPassPairs<uint64_t, uint32_t>(
        U64, U32, GenerateKeys<uint64_t>(3 * 4000, 405), 4000, 3, descending);
    RunSegmentedMultiPassPairs<uint64_t, uint64_t>(
        U64, U64, GenerateKeys<uint64_t>(3 * 4000, 427), 4000, 3, descending);

    RunSegmentedMultiPassPairs<float, uint16_t>(
        F32, U16, GenerateKeys<float>(3 * 8000, 428), 8000, 3, descending);
    RunSegmentedMultiPassPairs<float, uint32_t>(
        F32, U32, GenerateKeys<float>(3 * 8000, 429), 8000, 3, descending);
    RunSegmentedMultiPassPairs<float, uint64_t>(
        F32, U64, GenerateKeys<float>(3 * 4000, 404), 4000, 3, descending);
  }
}

TEST_F(CubSortKernelsTest, SingleTileBoundarySizesAndValueDispatch) {
  // Boundary segment sizes: 0 (no OOB access), 1, and full asymmetric 8B-value
  // tile (U8 keys + U64 values -> DominantType is 8 bytes -> tile_items 2304).
  for (bool descending : {false, true}) {
    RunSingleTileKeys<uint32_t>(U32, /*segment_size=*/0, /*batch_size=*/2,
                                descending);
    RunSingleTileKeys<uint32_t>(U32, /*segment_size=*/1, /*batch_size=*/3,
                                descending);
    RunSingleTilePairs<uint32_t, uint32_t>(U32, U32, {}, /*segment_size=*/0,
                                           /*batch_size=*/2, descending);
    RunSingleTilePairs<uint32_t, uint32_t>(U32, U32, {7, 3}, /*segment_size=*/1,
                                           /*batch_size=*/2, descending);
    RunSingleTilePairs<uint8_t, uint64_t>(
        U8, U64, GenerateKeys<uint8_t>(2304, 77), /*segment_size=*/2304,
        /*batch_size=*/1, descending);
  }

  // Non-unsigned value types exercising 16/32/64-bit value-width dispatch.
  RunSingleTilePairs<float, float>(F32, F32, GenerateKeys<float>(128, 19), 128,
                                   1, /*descending=*/false);
  RunSingleTilePairs<uint32_t, bfloat16>(
      U32, BF16, GenerateKeys<uint32_t>(128, 20), 128, 1, /*descending=*/true);
  RunSingleTilePairs<uint32_t, int64_t>(
      U32, S64, GenerateKeys<uint32_t>(128, 21), 128, 1, /*descending=*/false);
}

TEST_F(CubSortKernelsTest, SingleArchCubinExtractionAndUnsupportedArchError) {
  ASSERT_OK_AND_ASSIGN(se::KernelLoaderSpec spec,
                       GetCubSortSingleTileKernelSpec(
                           F32, std::nullopt, /*descending=*/false, cc_));
  ASSERT_TRUE(spec.cuda_cubin_in_memory().has_value());
  // Uncompressed builds extract a single-arch CUBIN ELF for natively
  // compiled archs (SM <= 10.x). Compressed-CUBIN or PTX-JIT builds fall back
  // to the full fatbinary (until registry caching lands in the next change),
  // so FindCubinForArch must either return an owned decompressed CUBIN or
  // kNotFound, and the fatbinary must pass policy-tier validation for `cc_`.
  const absl::Span<const uint8_t> bytes =
      spec.cuda_cubin_in_memory()->cubin_bytes;
  if (cc_.major <= 10 && !se::cuda::IsCudaElf(bytes)) {
    ASSERT_TRUE(se::cuda::IsFatbin(bytes));
    absl::StatusOr<tsl::MaybeOwningSpan<uint8_t>> extracted =
        se::cuda::FindCubinForArch(bytes, cc_);
    if (extracted.ok()) {
      EXPECT_TRUE(extracted->is_owned());
    } else {
      EXPECT_THAT(extracted.status(), StatusIs(absl::StatusCode::kNotFound));
    }
    EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(bytes, cc_), IsOk());
  }

  // Unsupported old archs with neither CUBIN nor compatible PTX must fail
  // rather than silently returning an un-runnable fatbinary. Test both below
  // the SM 5.0 floor (3.0) and above it (5.0, which enters PTX validation).
  EXPECT_THAT(
      GetCubSortSingleTileKernelSpec(F32, std::nullopt, /*descending=*/false,
                                     se::CudaComputeCapability(3, 0)),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(
      GetCubSortSingleTileKernelSpec(F32, std::nullopt, /*descending=*/false,
                                     se::CudaComputeCapability(5, 0)),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(
      GetCubSortOnesweepKernelSpecs(F32, std::nullopt, /*descending=*/false,
                                    se::CudaComputeCapability(3, 0)),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(
      GetCubSortSegmentedKernelSpecs(F32, std::nullopt, /*descending=*/false,
                                     se::CudaComputeCapability(3, 0)),
      StatusIs(absl::StatusCode::kFailedPrecondition));
}

std::vector<uint8_t> MakeTestFatbin(
    absl::Span<const se::CudaComputeCapability> compressed_cubin_archs,
    absl::Span<const se::CudaComputeCapability> ptx_archs) {
  static constexpr uint8_t kDummyPayload[8] = {'.', 'v', 'e', 'r',
                                               's', 'i', 'o', 'n'};
  std::vector<uint8_t> entries;
  auto append_entry = [&](uint16_t kind, const se::CudaComputeCapability& cc,
                          bool compressed) {
    se::cuda::FatEntryHeader entry{};
    entry.kind = kind;
    entry.unknown = 0x0101;
    entry.header_size = sizeof(se::cuda::FatEntryHeader);
    entry.size = sizeof(kDummyPayload);
    entry.compressed_size = compressed ? sizeof(kDummyPayload) : 0;
    entry.arch = static_cast<uint32_t>(cc.major * 10 + cc.minor);
    entry.flags = se::cuda::kFatbinFlag64Bit |
                  (compressed ? se::cuda::kFatbinFlagCompressedLz4 : 0);
    if (cc.feature_extension ==
        se::CudaComputeCapability::FeatureExtension::kAcceleratedFeatures) {
      entry.flags |= se::cuda::kFatbinFlagAccelerated;
    } else if (cc.feature_extension ==
               se::CudaComputeCapability::FeatureExtension::
                   kFamilyCompatibleFeatures) {
      entry.flags |= se::cuda::kFatbinFlagFamilyCompatible;
    }
    const auto* entry_bytes = reinterpret_cast<const uint8_t*>(&entry);
    entries.insert(entries.end(), entry_bytes, entry_bytes + sizeof(entry));
    entries.insert(entries.end(), kDummyPayload,
                   kDummyPayload + sizeof(kDummyPayload));
  };
  for (const se::CudaComputeCapability& cc : compressed_cubin_archs) {
    append_entry(se::cuda::kFatbinKindElf, cc, /*compressed=*/true);
  }
  for (const se::CudaComputeCapability& cc : ptx_archs) {
    append_entry(se::cuda::kFatbinKindPtx, cc, /*compressed=*/false);
  }

  se::cuda::FatHeader header{};
  header.magic = se::cuda::kFatbinMagicCompressed;
  header.version = 1;
  header.header_size = sizeof(se::cuda::FatHeader);
  header.fat_size = entries.size();

  std::vector<uint8_t> fatbin(sizeof(header) + entries.size());
  std::memcpy(fatbin.data(), &header, sizeof(header));
  if (!entries.empty()) {
    std::memcpy(fatbin.data() + sizeof(header), entries.data(), entries.size());
  }
  return fatbin;
}

std::vector<uint8_t> MakeTestPtxFatbin(
    absl::Span<const se::CudaComputeCapability> ptx_archs) {
  return MakeTestFatbin(/*compressed_cubin_archs=*/{}, ptx_archs);
}

TEST(ValidateFatbinFallbackPolicyTierTest,
     CoversValidationAndCandidateSelection) {
  using FeatureExtension = se::CudaComputeCapability::FeatureExtension;

  // Non-fatbinary payload fails before candidate selection.
  const std::vector<uint8_t> not_a_fatbin = {0x7f, 'E', 'L', 'F', 0, 0, 0, 0};
  EXPECT_THAT(
      internal::ValidateFatbinFallbackPolicyTier(
          not_a_fatbin, se::CudaComputeCapability(9, 0)),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               ::testing::HasSubstr("not a valid CUDA fatbinary container")));

  // Concatenated (--concat) fatbinaries propagate UnimplementedError instead
  // of being misreported as invalid containers.
  std::vector<uint8_t> concat_fatbin;
  {
    se::cuda::FatEntryHeader entry{};
    entry.kind = se::cuda::kFatbinKindConcat;
    entry.unknown = 0x0101;
    entry.header_size = sizeof(se::cuda::FatEntryHeader);
    entry.size = 8;
    entry.compressed_size = 8;
    entry.flags =
        se::cuda::kFatbinFlag64Bit | se::cuda::kFatbinFlagCompressedZstd;
    entry.decompressed_size = 16;

    se::cuda::FatHeader header{};
    header.magic = se::cuda::kFatbinMagicCompressed;
    header.version = 1;
    header.header_size = sizeof(se::cuda::FatHeader);
    header.fat_size = sizeof(entry) + 8;

    concat_fatbin.resize(sizeof(header) + sizeof(entry) + 8, 0);
    std::memcpy(concat_fatbin.data(), &header, sizeof(header));
    std::memcpy(concat_fatbin.data() + sizeof(header), &entry, sizeof(entry));
  }
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  concat_fatbin, se::CudaComputeCapability(9, 0)),
              StatusIs(absl::StatusCode::kUnimplemented,
                       ::testing::HasSubstr("--concat")));

  // Empty fatbinary (no CUBIN or PTX entries) fails.
  const std::vector<uint8_t> empty_fatbin = MakeTestPtxFatbin({});
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  empty_fatbin, se::CudaComputeCapability(9, 0)),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // SM < 5.0 is rejected even if a fatbinary is well-formed.
  const std::vector<uint8_t> sm80_sm90_fatbin = MakeTestPtxFatbin(
      {se::CudaComputeCapability(8, 0), se::CudaComputeCapability(9, 0)});
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  sm80_sm90_fatbin, se::CudaComputeCapability(3, 0)),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Target older than all embedded PTX archs has no compatible candidate.
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  sm80_sm90_fatbin, se::CudaComputeCapability(7, 5)),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Highest compatible (major, minor) PTX is selected and matched against the
  // target's canonical policy tier:
  // - sm_86 selects compute_80 (tier 800 == 800) -> OK.
  // - sm_90 selects compute_90 (tier 900 == 900) -> OK.
  // - sm_100 selects compute_90 (tier 900 != 1000) -> FailedPrecondition.
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  sm80_sm90_fatbin, se::CudaComputeCapability(8, 6)),
              IsOk());
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  sm80_sm90_fatbin, se::CudaComputeCapability(9, 0)),
              IsOk());
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  sm80_sm90_fatbin, se::CudaComputeCapability(10, 0)),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Feature-extension compatibility (`SupportsAllFeaturesOf`):
  // - compute_100a PTX is compatible with sm_100a, NOT sm_103a.
  // - compute_100f PTX is compatible with sm_103a (same family), NOT sm_120.
  const std::vector<uint8_t> sm100a_fatbin =
      MakeTestPtxFatbin({se::CudaComputeCapability(
          10, 0, FeatureExtension::kAcceleratedFeatures)});
  EXPECT_THAT(
      internal::ValidateFatbinFallbackPolicyTier(
          sm100a_fatbin, se::CudaComputeCapability(
                             10, 0, FeatureExtension::kAcceleratedFeatures)),
      IsOk());
  EXPECT_THAT(
      internal::ValidateFatbinFallbackPolicyTier(
          sm100a_fatbin, se::CudaComputeCapability(
                             10, 3, FeatureExtension::kAcceleratedFeatures)),
      StatusIs(absl::StatusCode::kFailedPrecondition));

  const std::vector<uint8_t> sm100f_fatbin =
      MakeTestPtxFatbin({se::CudaComputeCapability(
          10, 0, FeatureExtension::kFamilyCompatibleFeatures)});
  EXPECT_THAT(
      internal::ValidateFatbinFallbackPolicyTier(
          sm100f_fatbin, se::CudaComputeCapability(
                             10, 3, FeatureExtension::kAcceleratedFeatures)),
      IsOk());
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  sm100f_fatbin, se::CudaComputeCapability(12, 0)),
              StatusIs(absl::StatusCode::kFailedPrecondition));

  // Generic compute_100 PTX matches future SM 12.0 because both map to the top
  // canonical policy tier (SM 1000).
  const std::vector<uint8_t> sm100_fatbin =
      MakeTestPtxFatbin({se::CudaComputeCapability(10, 0)});
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  sm100_fatbin, se::CudaComputeCapability(12, 0)),
              IsOk());

  // Compressed CUBIN entries (e.g. CUDA < 12.8 clang builds where
  // --compress-all overrides --compress=false) are accepted whenever a
  // compatible CUBIN exists, even when embedded PTX targets a newer arch.
  const std::vector<uint8_t> compressed_sm60_sm70_sm80_ptx90_fatbin =
      MakeTestFatbin(
          {se::CudaComputeCapability(6, 0), se::CudaComputeCapability(7, 0),
           se::CudaComputeCapability(8, 0)},
          {se::CudaComputeCapability(9, 0)});
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  compressed_sm60_sm70_sm80_ptx90_fatbin,
                  se::CudaComputeCapability(7, 5)),
              IsOk());
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  compressed_sm60_sm70_sm80_ptx90_fatbin,
                  se::CudaComputeCapability(8, 9)),
              IsOk());
  // No compatible CUBIN (major 5 missing) and PTX is compute_90 -> fails.
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  compressed_sm60_sm70_sm80_ptx90_fatbin,
                  se::CudaComputeCapability(5, 2)),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  // SM < 5.0 floor still rejects even if a compressed SM 3.0 CUBIN is present.
  const std::vector<uint8_t> compressed_sm30_fatbin =
      MakeTestFatbin({se::CudaComputeCapability(3, 0)}, {});
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  compressed_sm30_fatbin, se::CudaComputeCapability(3, 5)),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  // Higher-minor compressed CUBIN (sm_75) cannot run on lower-minor GPU
  // (sm_70), whereas family-compatible sm_100f can run on sm_103a.
  const std::vector<uint8_t> compressed_minor_and_ext_fatbin = MakeTestFatbin(
      {se::CudaComputeCapability(7, 5),
       se::CudaComputeCapability(10, 0, FeatureExtension::kAcceleratedFeatures),
       se::CudaComputeCapability(10, 0,
                                 FeatureExtension::kFamilyCompatibleFeatures)},
      {});
  EXPECT_THAT(
      internal::ValidateFatbinFallbackPolicyTier(
          compressed_minor_and_ext_fatbin, se::CudaComputeCapability(7, 0)),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               ::testing::HasSubstr("embedded CUBIN archs: [sm_75")));
  // Accelerated sm_100a alone cannot run on sm_103a.
  EXPECT_THAT(
      internal::ValidateFatbinFallbackPolicyTier(
          MakeTestFatbin({se::CudaComputeCapability(
                             10, 0, FeatureExtension::kAcceleratedFeatures)},
                         {}),
          se::CudaComputeCapability(10, 3,
                                    FeatureExtension::kAcceleratedFeatures)),
      StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(internal::ValidateFatbinFallbackPolicyTier(
                  compressed_minor_and_ext_fatbin,
                  se::CudaComputeCapability(
                      10, 3, FeatureExtension::kAcceleratedFeatures)),
              IsOk());
  // Even when a compatible compressed CUBIN (sm_70) is present, an older-tier
  // JIT-compatible PTX entry (compute_60) is rejected so AOT-compiled
  // executables cannot silently JIT a mismatched policy tier if
  // CUDA_FORCE_PTX_JIT=1 is set at runtime.
  const std::vector<uint8_t> compressed_sm70_ptx60_fatbin = MakeTestFatbin(
      {se::CudaComputeCapability(7, 0)}, {se::CudaComputeCapability(6, 0)});
  EXPECT_THAT(
      internal::ValidateFatbinFallbackPolicyTier(
          compressed_sm70_ptx60_fatbin, se::CudaComputeCapability(7, 5)),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               ::testing::HasSubstr("JIT-compatible PTX (compute_60")));
  // When both older-tier and matching-tier PTX are embedded alongside a
  // compatible compressed CUBIN, the highest JIT-compatible PTX (compute_70)
  // matches host policy tier SM700 and succeeds.
  const std::vector<uint8_t> compressed_sm70_ptx60_ptx70_fatbin =
      MakeTestFatbin(
          {se::CudaComputeCapability(7, 0)},
          {se::CudaComputeCapability(6, 0), se::CudaComputeCapability(7, 0)});
  EXPECT_THAT(
      internal::ValidateFatbinFallbackPolicyTier(
          compressed_sm70_ptx60_ptx70_fatbin, se::CudaComputeCapability(7, 5)),
      IsOk());
}

TEST_F(CubSortKernelsTest, KernelSpecSupportMatchesCubSortTypesAcrossAllTypes) {
  auto verify_types = [&](PrimitiveType key_type,
                          std::optional<PrimitiveType> val_type) {
    const bool supported = IsCubSortSupported(key_type, val_type);
    for (bool descending : {false, true}) {
      auto check_support = [&](const auto& result, absl::string_view kind) {
        if (supported) {
          EXPECT_THAT(result, IsOk())
              << kind << ": " << PrimitiveType_Name(key_type) << ", "
              << (val_type ? PrimitiveType_Name(*val_type) : "keys-only")
              << ", descending=" << descending;
        } else {
          EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument))
              << kind << ": " << PrimitiveType_Name(key_type) << ", "
              << (val_type ? PrimitiveType_Name(*val_type) : "keys-only")
              << ", descending=" << descending;
        }
      };
      check_support(
          GetCubSortSingleTileKernelSpec(key_type, val_type, descending, cc_),
          "single_tile");
      check_support(
          GetCubSortOnesweepKernelSpecs(key_type, val_type, descending, cc_),
          "onesweep");
      check_support(
          GetCubSortSegmentedKernelSpecs(key_type, val_type, descending, cc_),
          "segmented");
    }
  };

  for (int k = PrimitiveType_MIN; k <= PrimitiveType_MAX; ++k) {
    if (!PrimitiveType_IsValid(k)) {
      continue;
    }
    const auto key_type = static_cast<PrimitiveType>(k);
    verify_types(key_type, std::nullopt);
    for (int v = PrimitiveType_MIN; v <= PrimitiveType_MAX; ++v) {
      if (!PrimitiveType_IsValid(v)) {
        continue;
      }
      verify_types(key_type, static_cast<PrimitiveType>(v));
    }
  }
}

}  // namespace
}  // namespace xla::gpu
