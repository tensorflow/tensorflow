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

#include "xla/tsl/framework/bfc_allocator.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/base/log_severity.h"
#include "absl/base/no_destructor.h"
#include "absl/log/globals.h"
#include "absl/log/scoped_mock_log.h"
#include "absl/synchronization/blocking_counter.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/framework/scoped_allocation_trace.h"
#include "xla/tsl/framework/shared_counter.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/test.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/tsl/platform/threadpool.h"

namespace tsl {
namespace {

using ::testing::_;
using ::testing::AllOf;
using ::testing::AtLeast;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

static constexpr size_t kAlignment = Allocator::kAllocatorAlignment;

static const absl::NoDestructor<AllocationAttributes> kUpper(
    /*retry_on_failure=*/false, /*allocation_will_be_logged=*/false,
    /*freed_by_func=*/nullptr, AllocationEnd::kUpper);

static const absl::NoDestructor<AllocationAttributes> kLower(
    /*retry_on_failure=*/false, /*allocation_will_be_logged=*/false,
    /*freed_by_func=*/nullptr, AllocationEnd::kLower);

// The shared GPU pool serves collective memory below default memory, while
// keeping each memory space's splitting policy and preferring equal-size holes
// nearest its outer arena boundary.
BFCAllocator::Options SharedGpuPoolOptions() {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  opts.lower_end_policy = {BFCAllocator::HoleOrder::kAscendingAddress,
                           BFCAllocator::SplitPolicy::kExact,
                           BFCAllocator::SplitPolicy::kExact};
  opts.upper_end_policy = {BFCAllocator::HoleOrder::kDescendingAddress,
                           BFCAllocator::SplitPolicy::kRetainPadding,
                           BFCAllocator::SplitPolicy::kRetainPadding};
  return opts;
}

// SubAllocator that hands out fake (non-dereferenceable) addresses without
// allocating any real memory. It bump-allocates from a large, fixed virtual
// base so addresses are unique, well-aligned, and consistent. This lets tests
// exercise huge pools and verify the exact addresses BFC returns without
// touching device memory.
class FakeSubAllocator : public SubAllocator {
 public:
  // kBase is a high, page-aligned constant so returned addresses look like
  // plausible device pointers and never collide with real ones.
  static constexpr uintptr_t kBase = uintptr_t{1} << 40;

  explicit FakeSubAllocator(
      std::optional<size_t> hardcoded_alignment = std::nullopt)
      : SubAllocator({}, {}), hardcoded_alignment_(hardcoded_alignment) {}

  void* Alloc(size_t alignment, size_t num_bytes,
              size_t* bytes_received) override {
    const size_t effective_alignment = hardcoded_alignment_.value_or(alignment);
    uintptr_t aligned =
        (next_ + (effective_alignment - 1)) & ~(effective_alignment - 1);
    next_ = aligned + num_bytes;
    *bytes_received = num_bytes;
    return absl::bit_cast<void*>(aligned);
  }

  void Free(void* ptr, size_t num_bytes) override {}

  bool SupportsCoalescing() const override { return false; }

 private:
  std::optional<size_t> hardcoded_alignment_;
  uintptr_t next_ = kBase;
};

// Exercise both adjacent, coalescible regions and separate regions below the
// initial shared allocation. No real memory is allocated.
class SpatialGrowthSubAllocator : public FakeSubAllocator {
 public:
  // A reserved arena maps each extension right after the previous one, no
  // matter which alignment the request asked for; mimic that when adjacent.
  explicit SpatialGrowthSubAllocator(bool adjacent = false)
      : FakeSubAllocator(
            adjacent ? std::optional<size_t>(BFCAllocator::kMinAllocationSize)
                     : std::nullopt),
        supports_coalescing(adjacent),
        adjacent_(adjacent) {}

  void* Alloc(size_t alignment, size_t num_bytes,
              size_t* bytes_received) override {
    requests.push_back(num_bytes);
    *bytes_received = 0;
    // Like a VMM-backed suballocator, pad the request to the granularity
    // before checking it against the physical limit.
    const size_t padded =
        (num_bytes + granularity - 1) / granularity * granularity;
    if (padded > max_allocation_bytes) {
      return nullptr;
    }
    if (next_address.has_value()) {
      const uintptr_t address = *next_address;
      *next_address += padded;
      *bytes_received = padded;
      return absl::bit_cast<void*>(address);
    }
    if (adjacent_) {
      return FakeSubAllocator::Alloc(alignment, padded, bytes_received);
    }
    *bytes_received = padded;
    return absl::bit_cast<void*>(kBase - (regions_++ << 30));
  }
  bool SupportsCoalescing() const override { return supports_coalescing; }
  size_t GetAllocationGranularity() const override { return granularity; }
  void Free(void* ptr, size_t num_bytes) override {
    frees.emplace_back(ptr, num_bytes);
  }

  bool supports_coalescing;
  size_t granularity = 1;
  size_t max_allocation_bytes = std::numeric_limits<size_t>::max();
  // Override placement to exercise different region tails and alignments.
  std::optional<uintptr_t> next_address;
  std::vector<size_t> requests;
  std::vector<std::pair<void*, size_t>> frees;

 private:
  bool adjacent_;
  uintptr_t regions_ = 0;
};

// SubAllocator that always fails. A fuse guards against the pre-fix behavior
// of BFCAllocator::Extend retrying the same size forever: after kFuse calls
// it reports a test failure and starts succeeding, so a stalled loop
// terminates and the test fails immediately instead of hanging.
class AlwaysFailingSubAllocator : public SubAllocator {
 public:
  static constexpr int kFuse = 1000;

  AlwaysFailingSubAllocator() : SubAllocator({}, {}) {}

  void* Alloc(size_t alignment, size_t num_bytes,
              size_t* bytes_received) override {
    if (++calls_ > kFuse) {
      ADD_FAILURE() << "Extend retried " << kFuse
                    << " times; the backpedal loop is making no progress";
      uintptr_t aligned = (next_ + (alignment - 1)) & ~(alignment - 1);
      next_ = aligned + num_bytes;
      *bytes_received = num_bytes;
      return absl::bit_cast<void*>(aligned);
    }
    return nullptr;
  }

  void Free(void* ptr, size_t num_bytes) override {}

  bool SupportsCoalescing() const override { return false; }

  int calls() const { return calls_; }

 private:
  int calls_ = 0;
  uintptr_t next_ = FakeSubAllocator::kBase;
};

// Helper to check pointer alignment.
bool IsAligned(const void* ptr, size_t alignment) {
  return (absl::bit_cast<uintptr_t>(ptr) & (alignment - 1)) == 0;
}

// SubAllocator that caps each returned region to `cap_bytes` using synthetic
// non-overlapping addresses (no real memory is allocated).
class CappedRegionSubAllocator : public SubAllocator {
 public:
  explicit CappedRegionSubAllocator(size_t cap_bytes)
      : SubAllocator({}, {}), cap_bytes_(cap_bytes) {}

  void* Alloc(size_t alignment, size_t num_bytes,
              size_t* bytes_received) override {
    requests_.push_back(num_bytes);
    const size_t granted = std::min(num_bytes, cap_bytes_);
    const uintptr_t aligned = (next_ + (alignment - 1)) & ~(alignment - 1);
    next_ = aligned + granted + alignment;
    *bytes_received = granted;
    return absl::bit_cast<void*>(aligned);
  }

  void Free(void* ptr, size_t num_bytes) override {}
  bool SupportsCoalescing() const override { return false; }
  size_t GetAllocationGranularity() const override { return cap_bytes_; }
  const std::vector<size_t>& requests() const { return requests_; }

 private:
  size_t cap_bytes_;
  uintptr_t next_ = FakeSubAllocator::kBase;
  std::vector<size_t> requests_;
};

TEST(BFCAllocatorTest, ExtendDoesNotDoubleRegionSizeWhenCappedBySubAllocator) {
  constexpr size_t kCapBytes = size_t{2} << 20;  // 2 MiB
  constexpr int kNumRegions = 64;  // Exceeds 64 - 21 = 43 doublings.
  auto sub = std::make_unique<CappedRegionSubAllocator>(kCapBytes);
  const CappedRegionSubAllocator* source = sub.get();
  BFCAllocator::Options opts;
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  BFCAllocator alloc(std::move(sub),
                     /*total_memory=*/kCapBytes * kNumRegions, /*name=*/"test",
                     opts);

  std::vector<void*> ptrs;
  ptrs.reserve(kNumRegions);
  for (int i = 0; i < kNumRegions; ++i) {
    void* ptr = alloc.AllocateRaw(BFCAllocator::kMinAllocationSize, kCapBytes);
    ASSERT_NE(ptr, nullptr) << "Failed on region " << i;
    ptrs.push_back(ptr);
  }
  // Region 0 gets 2 MiB (== target) and doubles the target to 4 MiB. Region 1
  // requests 4 MiB but only receives 2 MiB, so the target must stop growing.
  ASSERT_EQ(source->requests().size(), kNumRegions);
  EXPECT_EQ(source->requests().front(), kCapBytes);
  for (int i = 1; i < kNumRegions - 1; ++i) {
    EXPECT_EQ(source->requests()[i], 2 * kCapBytes);
  }
  EXPECT_EQ(source->requests().back(), kCapBytes);

  for (void* ptr : ptrs) {
    alloc.DeallocateRaw(ptr);
  }
}

TEST(BFCAllocatorTest,
     ExtendDoesNotDoubleRegionSizeWhenClampedAtAvailableBytes) {
  constexpr size_t kMiB = size_t{1} << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  const SpatialGrowthSubAllocator* source = sub.get();
  BFCAllocator::Options opts;
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  opts.garbage_collection = true;
  BFCAllocator alloc(std::move(sub), /*total_memory=*/10 * kMiB,
                     /*name=*/"test", opts);

  void* first = alloc.AllocateRaw(kAlignment, 2 * kMiB);   // target 2 -> 4 MiB
  void* second = alloc.AllocateRaw(kAlignment, 4 * kMiB);  // target 4 -> 8 MiB
  // Only 4 MiB remain (< target 8 MiB), so the request is clamped to 4 MiB and
  // the next region target must remain 8 MiB rather than doubling.
  void* third = alloc.AllocateRaw(kAlignment, 4 * kMiB);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(third, nullptr);

  alloc.DeallocateRaw(first);
  alloc.DeallocateRaw(second);
  alloc.DeallocateRaw(third);

  // Trigger garbage collection of the 3 separate regions and extend again with
  // 10 MiB available: the request must use the preserved 8 MiB target.
  void* fourth = alloc.AllocateRaw(kAlignment, 5 * kMiB);
  ASSERT_NE(fourth, nullptr);
  EXPECT_EQ(source->requests,
            (std::vector<size_t>{2 * kMiB, 4 * kMiB, 4 * kMiB, 8 * kMiB}));
  alloc.DeallocateRaw(fourth);
}

TEST(BFCAllocatorTest, ExtendDoesNotDoubleRegionSizeAfterBackpedal) {
  constexpr size_t kMiB = size_t{1} << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  SpatialGrowthSubAllocator* source = sub.get();
  source->granularity = 2 * kMiB;
  BFCAllocator::Options opts;
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  BFCAllocator alloc(std::move(sub), /*total_memory=*/32 * kMiB,
                     /*name=*/"test", opts);

  void* first = alloc.AllocateRaw(kAlignment, 6 * kMiB);
  ASSERT_NE(first, nullptr);

  // Backpedal succeeds at 4 MiB (< target 8 MiB), so target stays 8 MiB.
  source->max_allocation_bytes = 4 * kMiB;
  void* second = alloc.AllocateRaw(kAlignment, 4 * kMiB);
  ASSERT_NE(second, nullptr);

  // Once physical capacity recovers, the next extension should ask for 8 MiB
  // rather than doubling to 16 MiB after the backpedaled allocation.
  source->max_allocation_bytes = 32 * kMiB;
  void* third = alloc.AllocateRaw(kAlignment, 4 * kMiB);
  ASSERT_NE(third, nullptr);
  EXPECT_EQ(source->requests, (std::vector<size_t>{8 * kMiB, 8 * kMiB, 6 * kMiB,
                                                   4 * kMiB, 8 * kMiB}));

  alloc.DeallocateRaw(third);
  alloc.DeallocateRaw(second);
  alloc.DeallocateRaw(first);
}

TEST(BFCAllocatorTest, ExtendCapsRegionGrowthAtMaxRegionBytes) {
  constexpr size_t kMiB = size_t{1} << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  const SpatialGrowthSubAllocator* source = sub.get();
  BFCAllocator::Options opts;
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  opts.max_region_bytes = 6 * kMiB;
  BFCAllocator alloc(std::move(sub), /*total_memory=*/32 * kMiB,
                     /*name=*/"test", opts);

  void* first = alloc.AllocateRaw(kAlignment, 2 * kMiB);
  void* second = alloc.AllocateRaw(kAlignment, 4 * kMiB);
  void* third = alloc.AllocateRaw(kAlignment, 6 * kMiB);
  void* fourth = alloc.AllocateRaw(kAlignment, 1 * kMiB);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(third, nullptr);
  ASSERT_NE(fourth, nullptr);
  EXPECT_THAT(source->requests,
              ElementsAre(2 * kMiB, 4 * kMiB, 6 * kMiB, 6 * kMiB));

  alloc.DeallocateRaw(fourth);
  alloc.DeallocateRaw(third);
  alloc.DeallocateRaw(second);
  alloc.DeallocateRaw(first);
}

TEST(BFCAllocatorTest,
     ExtendCapsInitialRegionBelowDefaultWhenMaxRegionBytesIsSmaller) {
  constexpr size_t kKiB = size_t{1} << 10;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  const SpatialGrowthSubAllocator* source = sub.get();
  BFCAllocator::Options opts;
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  opts.max_region_bytes = 512 * kKiB;
  BFCAllocator alloc(std::move(sub), /*total_memory=*/8 * 1024 * kKiB,
                     /*name=*/"test", opts);

  void* first = alloc.AllocateRaw(kAlignment, 512 * kKiB);
  void* second = alloc.AllocateRaw(kAlignment, 512 * kKiB);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  EXPECT_THAT(source->requests, ElementsAre(512 * kKiB, 512 * kKiB));

  alloc.DeallocateRaw(second);
  alloc.DeallocateRaw(first);
}

TEST(BFCAllocatorTest, ExtendRoundsUnalignedMaxRegionBytesDownToGranularity) {
  constexpr size_t kMiB = size_t{1} << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  SpatialGrowthSubAllocator* source = sub.get();
  source->granularity = 2 * kMiB;
  BFCAllocator::Options opts;
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  opts.max_region_bytes = 5 * kMiB;
  BFCAllocator alloc(std::move(sub), /*total_memory=*/32 * kMiB,
                     /*name=*/"test", opts);

  void* first = alloc.AllocateRaw(kAlignment, 2 * kMiB);
  void* second = alloc.AllocateRaw(kAlignment, 4 * kMiB);
  void* third = alloc.AllocateRaw(kAlignment, 1 * kMiB);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  ASSERT_NE(third, nullptr);
  EXPECT_THAT(source->requests, ElementsAre(2 * kMiB, 4 * kMiB, 4 * kMiB));

  alloc.DeallocateRaw(third);
  alloc.DeallocateRaw(second);
  alloc.DeallocateRaw(first);
}

TEST(BFCAllocatorTest,
     ExtendRoundsUnalignedInitialMaxRegionBytesDownToMinAllocationSize) {
  constexpr size_t kMin = BFCAllocator::kMinAllocationSize;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  const SpatialGrowthSubAllocator* source = sub.get();
  BFCAllocator::Options opts;
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  opts.max_region_bytes = 3 * kMin + 1;
  BFCAllocator alloc(std::move(sub), /*total_memory=*/16 * kMin,
                     /*name=*/"test", opts);

  void* ptr = alloc.AllocateRaw(kAlignment, kMin);
  ASSERT_NE(ptr, nullptr);
  EXPECT_THAT(source->requests, ElementsAre(3 * kMin));

  alloc.DeallocateRaw(ptr);
}

TEST(BFCAllocatorTest, ExtendFloorsSubGranuleMaxRegionBytesAtOneGranule) {
  constexpr size_t kMin = BFCAllocator::kMinAllocationSize;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  const SpatialGrowthSubAllocator* source = sub.get();
  BFCAllocator::Options opts;
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  opts.max_region_bytes = kMin - 1;
  BFCAllocator alloc(std::move(sub), /*total_memory=*/8 * kMin,
                     /*name=*/"test", opts);

  void* first = alloc.AllocateRaw(kAlignment, 1);
  void* second = alloc.AllocateRaw(kAlignment, 1);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  EXPECT_THAT(source->requests, ElementsAre(kMin, kMin));

  alloc.DeallocateRaw(second);
  alloc.DeallocateRaw(first);
}

TEST(BFCAllocatorTest,
     ExtendSatisfiesOversizedAllocationWithoutRaisingTargetPastCap) {
  constexpr size_t kMiB = size_t{1} << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  SpatialGrowthSubAllocator* source = sub.get();
  source->granularity = 2 * kMiB;
  BFCAllocator::Options opts;
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  opts.max_region_bytes = 6 * kMiB;
  BFCAllocator alloc(std::move(sub), /*total_memory=*/32 * kMiB,
                     /*name=*/"test", opts);

  void* large = alloc.AllocateRaw(kAlignment, 9 * kMiB);
  void* next = alloc.AllocateRaw(kAlignment, 2 * kMiB);
  ASSERT_NE(large, nullptr);
  ASSERT_NE(next, nullptr);
  EXPECT_THAT(source->requests, ElementsAre(10 * kMiB, 6 * kMiB));

  alloc.DeallocateRaw(next);
  alloc.DeallocateRaw(large);
}

TEST(BFCAllocatorTest,
     SpatialNonAdjacentOversizedRequestSucceedsWithMaxRegionBytes) {
  constexpr size_t kMiB = size_t{1} << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>(/*adjacent=*/false);
  SpatialGrowthSubAllocator* source = sub.get();
  source->supports_coalescing = true;
  source->granularity = 2 * kMiB;
  BFCAllocator::Options opts = SharedGpuPoolOptions();
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  opts.initial_region_bytes = 8 * kMiB;
  opts.max_region_bytes = 4 * kMiB;
  BFCAllocator alloc(std::move(sub), /*total_memory=*/32 * kMiB,
                     /*name=*/"test", opts);

  // Leave a 6 MiB free tail in the initial region so floor_bytes for an 8 MiB
  // upper request is only 2 MiB, while the suballocator returns a separate
  // region that must hold the full 8 MiB.
  void* lower = alloc.AllocateRaw(kAlignment, 2 * kMiB, *kLower);
  void* upper = alloc.AllocateRaw(kAlignment, 8 * kMiB, *kUpper);
  void* lower_fill = alloc.AllocateRaw(kAlignment, 6 * kMiB, *kLower);
  void* next = alloc.AllocateRaw(kAlignment, 2 * kMiB, *kUpper);
  ASSERT_NE(lower, nullptr);
  ASSERT_NE(upper, nullptr);
  ASSERT_NE(lower_fill, nullptr);
  ASSERT_NE(next, nullptr);
  EXPECT_THAT(source->requests, ElementsAre(8 * kMiB, 8 * kMiB, 4 * kMiB));

  alloc.DeallocateRaw(next);
  alloc.DeallocateRaw(lower_fill);
  alloc.DeallocateRaw(upper);
  alloc.DeallocateRaw(lower);
}

TEST(BFCAllocatorTest,
     SpatialGrowthPreservesInitialRegionAndCapsSubsequentGrowth) {
  constexpr size_t kMiB = size_t{1} << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  const SpatialGrowthSubAllocator* source = sub.get();
  BFCAllocator::Options opts = SharedGpuPoolOptions();
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  opts.initial_region_bytes = 8 * kMiB;
  opts.max_region_bytes = 1 * kMiB;
  BFCAllocator alloc(std::move(sub), /*total_memory=*/16 * kMiB,
                     /*name=*/"test", opts);

  void* initial = alloc.AllocateRaw(kAlignment, 8 * kMiB, *kUpper);
  void* first = alloc.AllocateRaw(kAlignment, 1 * kMiB, *kUpper);
  void* second = alloc.AllocateRaw(kAlignment, 1 * kMiB, *kUpper);
  ASSERT_NE(initial, nullptr);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  EXPECT_THAT(source->requests, ElementsAre(8 * kMiB, 1 * kMiB, 1 * kMiB));

  alloc.DeallocateRaw(second);
  alloc.DeallocateRaw(first);
  alloc.DeallocateRaw(initial);
}

TEST(BFCAllocatorTest, SpatialGrowthRoundsUnalignedMaxRegionBytesDown) {
  constexpr size_t kMin = BFCAllocator::kMinAllocationSize;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  const SpatialGrowthSubAllocator* source = sub.get();
  BFCAllocator::Options opts = SharedGpuPoolOptions();
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  opts.initial_region_bytes = 4 * kMin;
  opts.max_region_bytes = 3 * kMin + 1;
  BFCAllocator alloc(std::move(sub), /*total_memory=*/16 * kMin,
                     /*name=*/"test", opts);

  void* initial = alloc.AllocateRaw(kAlignment, 4 * kMin, *kUpper);
  void* next = alloc.AllocateRaw(kAlignment, kMin, *kUpper);
  ASSERT_NE(initial, nullptr);
  ASSERT_NE(next, nullptr);
  EXPECT_THAT(source->requests, ElementsAre(4 * kMin, 3 * kMin));

  alloc.DeallocateRaw(next);
  alloc.DeallocateRaw(initial);
}

TEST(BFCAllocatorTest, MaxRegionBytesIgnoredWhenAllowGrowthIsFalse) {
  constexpr size_t kMiB = size_t{1} << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  const SpatialGrowthSubAllocator* source = sub.get();
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.allow_retry_on_failure = false;
  opts.max_region_bytes = 2 * kMiB;
  BFCAllocator alloc(std::move(sub), /*total_memory=*/8 * kMiB,
                     /*name=*/"test", opts);

  void* ptr = alloc.AllocateRaw(kAlignment, 1 * kMiB);
  ASSERT_NE(ptr, nullptr);
  EXPECT_THAT(source->requests, ElementsAre(8 * kMiB));

  alloc.DeallocateRaw(ptr);
}

TEST(BFCAllocatorTest, ExtendGrowthLoopDoesNotOverflowAtMaxMemoryLimit) {
  BFCAllocator::Options opts;
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  BFCAllocator alloc(std::make_unique<AlwaysFailingSubAllocator>(),
                     /*total_memory=*/std::numeric_limits<size_t>::max(),
                     /*name=*/"test", opts);

  // Exceeds half of `size_t` max so repeated doubling of
  // `curr_region_allocation_bytes_` must saturate at `memory_limit_` instead
  // of wrapping to 0 in an infinite loop.
  const size_t large_request =
      (size_t{1} << (std::numeric_limits<size_t>::digits - 1)) +
      BFCAllocator::kMinAllocationSize;
  EXPECT_EQ(alloc.AllocateRaw(BFCAllocator::kMinAllocationSize, large_request),
            nullptr);
}

TEST(BFCAllocatorTest, ExtendReturnsFalseWhenPoolBytesExceedsMemoryLimit) {
  class OversizedSubAllocator : public SubAllocator {
   public:
    explicit OversizedSubAllocator(size_t grant_bytes)
        : SubAllocator({}, {}), grant_bytes_(grant_bytes) {}

    void* Alloc(size_t alignment, size_t num_bytes,
                size_t* bytes_received) override {
      ++calls_;
      const uintptr_t aligned = (next_ + (alignment - 1)) & ~(alignment - 1);
      next_ = aligned + grant_bytes_ + alignment;
      *bytes_received = grant_bytes_;
      return absl::bit_cast<void*>(aligned);
    }

    void Free(void* ptr, size_t num_bytes) override {}
    bool SupportsCoalescing() const override { return false; }
    int calls() const { return calls_; }

   private:
    size_t grant_bytes_;
    int calls_ = 0;
    uintptr_t next_ = FakeSubAllocator::kBase;
  };

  constexpr size_t kMiB = size_t{1} << 20;
  auto sub = std::make_unique<OversizedSubAllocator>(2 * kMiB);
  const OversizedSubAllocator* source = sub.get();
  BFCAllocator::Options opts;
  opts.allow_growth = true;
  opts.allow_retry_on_failure = false;
  BFCAllocator alloc(std::move(sub), /*total_memory=*/kMiB, /*name=*/"test",
                     opts);

  // Non-spatial mode accepts an oversized region, pushing pool_bytes past
  // memory_limit_. A subsequent extension must fail cleanly instead of
  // underflowing available_bytes and spinning in the growth_target loop.
  void* first = alloc.AllocateRaw(BFCAllocator::kMinAllocationSize, kMiB);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(alloc.AllocateRaw(BFCAllocator::kMinAllocationSize, 2 * kMiB),
            nullptr);
  EXPECT_EQ(source->calls(), 1);
  alloc.DeallocateRaw(first);
}

TEST(BFCAllocatorTest,
     ExtendGrowthLoopTerminatesWhenInitialRegionRoundsToZero) {
  auto sub = std::make_unique<AlwaysFailingSubAllocator>();
  const AlwaysFailingSubAllocator* source = sub.get();
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.allow_retry_on_failure = false;
  // With allow_growth disabled, RoundedBytes(SIZE_MAX) wraps to 0.
  BFCAllocator alloc(std::move(sub),
                     /*total_memory=*/std::numeric_limits<size_t>::max(),
                     /*name=*/"test", opts);

  EXPECT_EQ(alloc.AllocateRaw(BFCAllocator::kMinAllocationSize,
                              BFCAllocator::kMinAllocationSize),
            nullptr);
  EXPECT_EQ(source->calls(), 1);
}

TEST(BFCAllocatorTest, AllocateAndFree) {
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/1 << 20, /*name=*/"test",
                     BFCAllocator::Options{});

  void* ptr = alloc.AllocateRaw(64, 512);
  ASSERT_NE(ptr, nullptr);
  alloc.DeallocateRaw(ptr);
}

TEST(BFCAllocatorTest, DefaultAlignment) {
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/1 << 20, /*name=*/"test",
                     BFCAllocator::Options{});

  // BFC always returns pointers aligned to at least kAllocatorAlignment (64).
  void* ptr = alloc.AllocateRaw(kAlignment, 1);
  ASSERT_NE(ptr, nullptr);
  EXPECT_TRUE(IsAligned(ptr, kAlignment));
  alloc.DeallocateRaw(ptr);
}

TEST(BFCAllocatorTest, RejectsAllocationWhoseRoundedSizeWouldOverflow) {
  BFCAllocator::Options opts;
  opts.allow_retry_on_failure = false;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/1 << 20, /*name=*/"test", opts);

  EXPECT_EQ(
      alloc.AllocateRaw(kAlignment, std::numeric_limits<size_t>::max() - 1),
      nullptr);
}

TEST(BFCAllocatorTest, OomLogsAllocationAnnotations) {
  // Other OOM tests can exhaust AllocateRaw's process-wide diagnostic budget.
  const int previous_vlog_level = absl::SetVLogLevel("bfc_allocator", 2);
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.allow_retry_on_failure = false;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/1024, /*name=*/"annotated", opts);

  void* ptr = nullptr;
  {
    ScopedAllocationTrace exec_scope("xla.execute",
                                     {{"executable", "module"}, {"device", 7}});
    ScopedAllocationTrace buffer_scope(
        "xla.buffer", {{"kind", "live_out"}, {"allocation_index", 3}});
    ptr = alloc.AllocateRaw(kAlignment, 512);
  }
  ASSERT_NE(ptr, nullptr);

  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      log,
      Log(absl::LogSeverity::kInfo, _,
          AllOf(HasSubstr("InUse at"), HasSubstr("allocation_annotation"),
                HasSubstr("xla.execute{executable=module, device=7}"),
                HasSubstr("xla.buffer{kind=live_out, allocation_index=3}"))))
      .Times(AtLeast(1));
  log.StartCapturingLogs();

  EXPECT_EQ(alloc.AllocateRaw(kAlignment, 2048), nullptr);

  log.StopCapturingLogs();
  absl::SetVLogLevel("bfc_allocator", previous_vlog_level);
  alloc.DeallocateRaw(ptr);
}

// Regression test for the backpedal loop in BFCAllocator::Extend. The loop
// shrinks the attempt by kBackpedalFactor (0.9) and rounds it to the
// suballocator granularity (at least kMinAllocationSize). An earlier version
// rounded up with RoundedBytes, so for attempts below 10 * kMinAllocationSize
// the rounding undid the shrink and a persistently failing sub-allocator spun
// the loop forever on the same size. The fuse in the sub-allocator converts
// such a stall into an immediate test failure instead of a hang.
TEST(BFCAllocatorTest, ExtendTerminatesWhenSubAllocatorAlwaysFails) {
  // A pool of 8 * kMinAllocationSize (2048 bytes) keeps every attempt in the
  // zone where a 10% shrink is less than one granule, so the loop must force
  // strict progress on its own.
  constexpr size_t kPool = 8 * BFCAllocator::kMinAllocationSize;
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.allow_retry_on_failure = false;
  auto sub_owner = std::make_unique<AlwaysFailingSubAllocator>();
  AlwaysFailingSubAllocator* sub = sub_owner.get();
  BFCAllocator alloc(std::move(sub_owner), kPool, /*name=*/"backpedal", opts);

  EXPECT_EQ(alloc.AllocateRaw(kAlignment, 100), nullptr);
  EXPECT_LE(sub->calls(), AlwaysFailingSubAllocator::kFuse);
}

// Parameterized test that verifies alignment is respected for various
// power-of-two alignments from 32 bytes to 4096 bytes.
class BFCAllocatorAlignmentTest : public ::testing::TestWithParam<size_t> {};

TEST_P(BFCAllocatorAlignmentTest, RespectsRequestedAlignment) {
  const size_t alignment = GetParam();
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/1 << 20, /*name=*/"test",
                     BFCAllocator::Options{});

  // Allocate a small block first to push the arena cursor off any "lucky"
  // alignment, then allocate with the requested alignment.
  void* filler = alloc.AllocateRaw(kAlignment, 256);
  ASSERT_NE(filler, nullptr);

  constexpr int kTrials = 8;
  void* ptrs[kTrials];

  for (int i = 0; i < kTrials; ++i) {
    ptrs[i] = alloc.AllocateRaw(alignment, 256);
    ASSERT_NE(ptrs[i], nullptr);
    EXPECT_TRUE(IsAligned(ptrs[i], alignment))
        << "Allocation " << i << " at " << ptrs[i] << " not aligned to "
        << alignment;
  }

  for (int i = 0; i < kTrials; ++i) {
    alloc.DeallocateRaw(ptrs[i]);
  }
  alloc.DeallocateRaw(filler);
}

INSTANTIATE_TEST_SUITE_P(Alignments, BFCAllocatorAlignmentTest,
                         ::testing::Values(32, 64, 128, 256, 512, 1024, 2048,
                                           4096));

// Stress test: allocate and free chunks of varying sizes and alignments in
// randomized order across multiple iterations. This exercises chunk splitting,
// alignment padding, coalescing on free, and reuse of freed chunks.
TEST(BFCAllocatorTest, StressAllocFree) {
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/16 << 20, /*name=*/"stress",
                     BFCAllocator::Options{});

  constexpr std::array<size_t, 5> kAlignments = {64, 256, 512, 1024, 4096};
  constexpr std::array<size_t, 7> kSizes = {1, 128, 256, 700, 1024, 4096, 8192};
  constexpr int kNumAllocs = kAlignments.size() * kSizes.size();
  constexpr int kIterations = 20;

  struct AllocSpec {
    size_t alignment;
    size_t size;
  };

  // Build 10 copies of each (alignment, size) pair = 350 allocations.
  constexpr int kCopies = 10;
  std::vector<AllocSpec> specs;
  specs.reserve(kNumAllocs * kCopies);
  for (int c = 0; c < kCopies; ++c) {
    for (size_t align : kAlignments) {
      for (size_t size : kSizes) {
        specs.push_back({align, size});
      }
    }
  }

  std::mt19937 rng(42);

  for (int iter = 0; iter < kIterations; ++iter) {
    // Shuffle allocation order each iteration.
    std::shuffle(specs.begin(), specs.end(), rng);

    std::vector<void*> ptrs;
    ptrs.reserve(specs.size());

    // Allocate all.
    for (const auto& spec : specs) {
      void* ptr = alloc.AllocateRaw(spec.alignment, spec.size);
      ASSERT_NE(ptr, nullptr)
          << "Failed at iter=" << iter << " size=" << spec.size
          << " alignment=" << spec.alignment;
      EXPECT_TRUE(IsAligned(ptr, spec.alignment))
          << "iter=" << iter << " ptr=" << ptr
          << " alignment=" << spec.alignment;
      ptrs.push_back(ptr);
    }

    // Shuffle deallocation order so free/coalesce paths vary.
    std::shuffle(ptrs.begin(), ptrs.end(), rng);

    for (void* ptr : ptrs) {
      alloc.DeallocateRaw(ptr);
    }
  }
}

// Verify that BFC respects requested alignment even when the sub-allocator
// ignores it and returns addresses aligned above the required minimum.
TEST(BFCAllocatorTest, AlignmentWithHardcodedSubAllocatorAlignment) {
  constexpr size_t kHardcodedAlignment = 256;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(kHardcodedAlignment),
                     /*total_memory=*/1 << 20,
                     /*name=*/"hardcoded_alignment", BFCAllocator::Options{});

  // Push the cursor off any lucky alignment.
  void* filler = alloc.AllocateRaw(kAlignment, 256);
  ASSERT_NE(filler, nullptr);

  constexpr std::array<size_t, 4> kAlignments = {kHardcodedAlignment, 512, 1024,
                                                 4096};
  constexpr int kTrials = 8;

  for (size_t alignment : kAlignments) {
    for (int i = 0; i < kTrials; ++i) {
      void* ptr = alloc.AllocateRaw(alignment, 256);
      ASSERT_NE(ptr, nullptr);
      EXPECT_TRUE(IsAligned(ptr, alignment))
          << "ptr=" << ptr << " alignment=" << alignment;
      alloc.DeallocateRaw(ptr);
    }
  }

  alloc.DeallocateRaw(filler);
}

//===----------------------------------------------------------------------===//
// Spatial partitioning tests.
//===----------------------------------------------------------------------===//

TEST(BFCAllocatorTest, SpatialAllocatesFromEnds) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/4096, /*name=*/"spatial", opts);

  void* lower = alloc.AllocateRaw(kAlignment, 256);
  ASSERT_NE(lower, nullptr);

  void* upper = alloc.AllocateRaw(kAlignment, 256, *kUpper);
  ASSERT_NE(upper, nullptr);

  EXPECT_EQ(absl::bit_cast<uintptr_t>(upper) - absl::bit_cast<uintptr_t>(lower),
            4096 - 256);

  alloc.DeallocateRaw(upper);
  alloc.DeallocateRaw(lower);
}

// Lower activity does not perturb upper offsets.
TEST(BFCAllocatorTest, SpatialKeepsUpperOffset) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;

  BFCAllocator alloc_a(std::make_unique<FakeSubAllocator>(),
                       /*total_memory=*/4096, /*name=*/"spatial_a", opts);
  BFCAllocator alloc_b(std::make_unique<FakeSubAllocator>(),
                       /*total_memory=*/4096, /*name=*/"spatial_b", opts);

  void* lower_a = alloc_a.AllocateRaw(kAlignment, 256);
  void* upper_a = alloc_a.AllocateRaw(kAlignment, 512, *kUpper);
  void* lower_b = alloc_b.AllocateRaw(kAlignment, 256);
  void* extra_lower_b = alloc_b.AllocateRaw(kAlignment, 1024);
  void* upper_b = alloc_b.AllocateRaw(kAlignment, 512, *kUpper);

  ASSERT_NE(lower_a, nullptr);
  ASSERT_NE(upper_a, nullptr);
  ASSERT_NE(lower_b, nullptr);
  ASSERT_NE(extra_lower_b, nullptr);
  ASSERT_NE(upper_b, nullptr);

  const uintptr_t upper_offset_a =
      absl::bit_cast<uintptr_t>(upper_a) - absl::bit_cast<uintptr_t>(lower_a);
  const uintptr_t upper_offset_b =
      absl::bit_cast<uintptr_t>(upper_b) - absl::bit_cast<uintptr_t>(lower_b);
  EXPECT_EQ(upper_offset_a, upper_offset_b);

  alloc_a.DeallocateRaw(upper_a);
  alloc_a.DeallocateRaw(lower_a);
  alloc_b.DeallocateRaw(upper_b);
  alloc_b.DeallocateRaw(extra_lower_b);
  alloc_b.DeallocateRaw(lower_b);
}

// Upper must not reuse a non-boundary lower hole.
TEST(BFCAllocatorTest, SpatialSkipsLowerHole) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/1024, /*name=*/"spatial", opts);

  // Fill the whole region: two lower chunks then one upper chunk, leaving no
  // central gap.
  void* lower_a = alloc.AllocateRaw(kAlignment, 256);
  ASSERT_NE(lower_a, nullptr);
  void* lower_b = alloc.AllocateRaw(kAlignment, 256);
  ASSERT_NE(lower_b, nullptr);
  void* upper = alloc.AllocateRaw(kAlignment, 512, *kUpper);
  ASSERT_NE(upper, nullptr);

  // lower_a is trapped below live lower_b.
  alloc.DeallocateRaw(lower_a);

  // Upper must not reuse the trapped lower hole.
  void* trapped = alloc.AllocateRaw(kAlignment, 256, *kUpper);
  EXPECT_EQ(trapped, nullptr);

  alloc.DeallocateRaw(upper);
  alloc.DeallocateRaw(lower_b);
}

// Boundary frees rejoin the central gap.
TEST(BFCAllocatorTest, SpatialLowerReclaimsGap) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/2048, /*name=*/"spatial", opts);

  void* upper = alloc.AllocateRaw(kAlignment, 1024, *kUpper);
  ASSERT_NE(upper, nullptr);
  alloc.DeallocateRaw(upper);

  void* lower = alloc.AllocateRaw(kAlignment, 2048);
  ASSERT_NE(lower, nullptr);
  alloc.DeallocateRaw(lower);
}

// The dynamic boundary moves with frees, but ownership is still enforced.
TEST(BFCAllocatorTest, SpatialReclaimsGap) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/4096, /*name=*/"spatial", opts);

  void* lower0 = alloc.AllocateRaw(kAlignment, 1024);
  ASSERT_NE(lower0, nullptr);

  void* upper0 = alloc.AllocateRaw(kAlignment, 512, *kUpper);
  ASSERT_NE(upper0, nullptr);
  alloc.DeallocateRaw(upper0);

  // Adjacent upper free space rejoins the central gap.
  void* lower1 = alloc.AllocateRaw(kAlignment, 512);
  ASSERT_NE(lower1, nullptr);
  void* upper1 = alloc.AllocateRaw(kAlignment, 512, *kUpper);
  ASSERT_NE(upper1, nullptr);
  EXPECT_EQ(upper1, upper0);
  alloc.DeallocateRaw(upper1);

  // Lower claims the remaining central gap.
  void* lower2 = alloc.AllocateRaw(kAlignment, 2560);
  ASSERT_NE(lower2, nullptr);
  EXPECT_LE(absl::bit_cast<uintptr_t>(lower2),
            absl::bit_cast<uintptr_t>(upper1));
  EXPECT_EQ(absl::bit_cast<uintptr_t>(lower2) + 2560,
            absl::bit_cast<uintptr_t>(upper1) + 512);

  // Upper must not cross back into lower-owned space.
  void* upper2 = alloc.AllocateRaw(kAlignment, 256, *kUpper);
  EXPECT_EQ(upper2, nullptr);

  alloc.DeallocateRaw(lower2);
  alloc.DeallocateRaw(lower1);
  alloc.DeallocateRaw(lower0);
}

TEST(BFCAllocatorTest, SpatialUpperAlignmentSuffix) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/4096, /*name=*/"spatial", opts);
  const uintptr_t base = FakeSubAllocator::kBase;

  void* upper = alloc.AllocateRaw(1024, 256, *kUpper);
  ASSERT_NE(upper, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(upper), base + 3072);

  // The alignment suffix above `upper` is upper-owned.
  void* lower = alloc.AllocateRaw(kAlignment, 3072);
  ASSERT_NE(lower, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(lower), base);

  void* crossed = alloc.AllocateRaw(kAlignment, 768, *kLower);
  EXPECT_EQ(crossed, nullptr);

  alloc.DeallocateRaw(lower);
  alloc.DeallocateRaw(upper);
}

TEST(BFCAllocatorTest, SpatialLowerAlignmentPrefix) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/4096, /*name=*/"spatial", opts);
  const uintptr_t base = FakeSubAllocator::kBase;

  void* lower0 = alloc.AllocateRaw(kAlignment, 256);
  ASSERT_NE(lower0, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(lower0), base);

  void* lower1 = alloc.AllocateRaw(1024, 256);
  ASSERT_NE(lower1, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(lower1), base + 1024);

  void* upper = alloc.AllocateRaw(kAlignment, 2816, *kUpper);
  ASSERT_NE(upper, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(upper), base + 1280);

  // The alignment prefix below lower1 is lower-owned.
  void* crossed = alloc.AllocateRaw(kAlignment, 768, *kUpper);
  EXPECT_EQ(crossed, nullptr);

  alloc.DeallocateRaw(upper);
  alloc.DeallocateRaw(lower1);
  alloc.DeallocateRaw(lower0);
}

// A fully freed lower range reforms the central gap for upper allocations.
TEST(BFCAllocatorTest, SpatialUpperReclaimsAfterLowerFill) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  constexpr size_t kPool = size_t{1} << 30;  // 1 GiB.
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/kPool, /*name=*/"repro", opts);
  const uintptr_t base = FakeSubAllocator::kBase;

  // Lower fills the entire pool, then frees it.
  constexpr size_t kChunk = size_t{32} << 20;  // 32 MiB.
  constexpr int kNumChunks = kPool / kChunk;   // 32 chunks exactly fill 1 GiB.
  std::vector<void*> lower_ptrs;
  lower_ptrs.reserve(kNumChunks);
  for (int i = 0; i < kNumChunks; ++i) {
    void* p = alloc.AllocateRaw(kAlignment, kChunk);
    ASSERT_NE(p, nullptr) << "lower fill failed at chunk " << i;
    lower_ptrs.push_back(p);
  }

  // Boundary coalescing should reform one whole-pool gap.
  for (void* p : lower_ptrs) {
    alloc.DeallocateRaw(p);
  }

  // Upper should now allocate from the top of the reformed gap.
  constexpr size_t kUpperBytes = 18 << 20;
  void* upper = alloc.AllocateRaw(kAlignment, kUpperBytes, *kUpper);
  ASSERT_NE(upper, nullptr) << "upper should reclaim the freed pool";
  EXPECT_EQ(absl::bit_cast<uintptr_t>(upper) + kUpperBytes, base + kPool)
      << "upper allocation should be anchored at the top of the pool";
  alloc.DeallocateRaw(upper);
}

TEST(BFCAllocatorTest, SpatialReusesOwnHoles) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/4096, /*name=*/"spatial", opts);
  const uintptr_t base = FakeSubAllocator::kBase;

  void* lower0 = alloc.AllocateRaw(kAlignment, 256);
  void* lower_hole = alloc.AllocateRaw(kAlignment, 256);
  void* lower_guard = alloc.AllocateRaw(kAlignment, 256);
  ASSERT_NE(lower0, nullptr);
  ASSERT_NE(lower_hole, nullptr);
  ASSERT_NE(lower_guard, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(lower_hole), base + 256);

  void* upper0 = alloc.AllocateRaw(kAlignment, 256, *kUpper);
  void* upper_hole = alloc.AllocateRaw(kAlignment, 256, *kUpper);
  void* upper_guard = alloc.AllocateRaw(kAlignment, 256, *kUpper);
  ASSERT_NE(upper0, nullptr);
  ASSERT_NE(upper_hole, nullptr);
  ASSERT_NE(upper_guard, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(upper_hole), base + 3584);

  alloc.DeallocateRaw(lower_hole);
  alloc.DeallocateRaw(upper_hole);

  // Own binned holes are reused before the central gap.
  void* lower_reuse = alloc.AllocateRaw(kAlignment, 256);
  ASSERT_NE(lower_reuse, nullptr);
  EXPECT_EQ(lower_reuse, lower_hole);

  void* upper_reuse = alloc.AllocateRaw(kAlignment, 256, *kUpper);
  ASSERT_NE(upper_reuse, nullptr);
  EXPECT_EQ(upper_reuse, upper_hole);

  alloc.DeallocateRaw(upper_reuse);
  alloc.DeallocateRaw(upper_guard);
  alloc.DeallocateRaw(upper0);
  alloc.DeallocateRaw(lower_reuse);
  alloc.DeallocateRaw(lower_guard);
  alloc.DeallocateRaw(lower0);
}

// Identical upper allocation sequences should produce identical offsets.
TEST(BFCAllocatorTest, SpatialUpperOffsetsStable) {
  constexpr size_t kPool = size_t{512} << 20;
  constexpr size_t kUpperAlignment = 512;
  // Fixed upper sizes, identical across simulated ranks.
  const std::array<size_t, 8> kUpperSizes = {4 << 20,  16 << 20, 1 << 20,
                                             18 << 20, 2 << 20,  8 << 20,
                                             4 << 20,  32 << 20};

  // Run the fixed upper sequence with randomized lower churn.
  auto run = [&](uint32_t lower_seed) -> std::vector<uintptr_t> {
    BFCAllocator::Options opts;
    opts.allow_growth = false;
    opts.enable_spatial_partitioning = true;
    BFCAllocator alloc(std::make_unique<FakeSubAllocator>(), kPool, "sym",
                       opts);
    const uintptr_t base = FakeSubAllocator::kBase;

    std::mt19937 rng(lower_seed);
    std::vector<std::pair<void*, size_t>> live_lower;  // (ptr, bytes)
    size_t live_lower_bytes = 0;
    // Keep utilization away from true exhaustion.
    constexpr size_t kLowerCap = kPool / 2;
    const std::array<size_t, 5> kLowerSizes = {256, 1 << 20, 8 << 20, 32 << 20,
                                               64 << 20};
    auto churn_lower = [&] {
      // A random burst of lower allocations and frees, leaving some live.
      const int ops = std::uniform_int_distribution<int>(0, 6)(rng);
      for (int i = 0; i < ops; ++i) {
        if (!live_lower.empty() &&
            std::uniform_int_distribution<int>(0, 2)(rng) == 0) {
          size_t idx = std::uniform_int_distribution<size_t>(
              0, live_lower.size() - 1)(rng);
          alloc.DeallocateRaw(live_lower[idx].first);
          live_lower_bytes -= live_lower[idx].second;
          live_lower.erase(live_lower.begin() + idx);
        } else {
          size_t bytes = kLowerSizes[std::uniform_int_distribution<size_t>(
              0, kLowerSizes.size() - 1)(rng)];
          if (live_lower_bytes + bytes > kLowerCap) {
            continue;
          }
          void* p = alloc.AllocateRaw(kUpperAlignment, bytes);
          if (p) {
            live_lower.push_back({p, bytes});
            live_lower_bytes += bytes;
          }
        }
      }
    };

    std::vector<uintptr_t> offsets;
    std::vector<void*> live_upper;
    for (size_t bytes : kUpperSizes) {
      churn_lower();
      void* p = alloc.AllocateRaw(kUpperAlignment, bytes, *kUpper);
      EXPECT_NE(p, nullptr)
          << "upper alloc failed under lower churn (seed " << lower_seed << ")";
      offsets.push_back(p ? absl::bit_cast<uintptr_t>(p) - base
                          : std::numeric_limits<uintptr_t>::max());
      if (p) {
        live_upper.push_back(p);
      }
      // Occasionally free an earlier upper temp, mimicking short-lived
      // buffers.
      if (live_upper.size() > 2) {
        alloc.DeallocateRaw(live_upper.front());
        live_upper.erase(live_upper.begin());
      }
    }
    return offsets;
  };

  const std::vector<uintptr_t> rank0 = run(/*lower_seed=*/1);
  for (uint32_t seed = 2; seed <= 32; ++seed) {
    EXPECT_EQ(run(seed), rank0)
        << "upper offsets diverged for lower_seed=" << seed;
  }
}

// Upper activity does not perturb lower offsets. This mirrors
// SpatialKeepsUpperOffset for the end that anchors symmetric memory.
TEST(BFCAllocatorTest, SpatialKeepsLowerOffset) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;

  BFCAllocator alloc_a(std::make_unique<FakeSubAllocator>(),
                       /*total_memory=*/4096, /*name=*/"spatial_a", opts);
  BFCAllocator alloc_b(std::make_unique<FakeSubAllocator>(),
                       /*total_memory=*/4096, /*name=*/"spatial_b", opts);
  const uintptr_t base = FakeSubAllocator::kBase;

  // Pool A sees light upper activity.
  void* upper_a = alloc_a.AllocateRaw(kAlignment, 256, *kUpper);
  void* lower0_a = alloc_a.AllocateRaw(kAlignment, 512, *kLower);
  void* lower1_a = alloc_a.AllocateRaw(kAlignment, 256, *kLower);

  // Pool B sees heavier, interleaved upper activity including a free that
  // rejoins the central gap between the two lower allocations.
  void* upper_b = alloc_b.AllocateRaw(kAlignment, 256, *kUpper);
  void* extra_upper_b = alloc_b.AllocateRaw(kAlignment, 1024, *kUpper);
  void* lower0_b = alloc_b.AllocateRaw(kAlignment, 512, *kLower);
  alloc_b.DeallocateRaw(extra_upper_b);
  void* more_upper_b = alloc_b.AllocateRaw(kAlignment, 768, *kUpper);
  void* lower1_b = alloc_b.AllocateRaw(kAlignment, 256, *kLower);

  ASSERT_NE(upper_a, nullptr);
  ASSERT_NE(lower0_a, nullptr);
  ASSERT_NE(lower1_a, nullptr);
  ASSERT_NE(upper_b, nullptr);
  ASSERT_NE(extra_upper_b, nullptr);
  ASSERT_NE(lower0_b, nullptr);
  ASSERT_NE(more_upper_b, nullptr);
  ASSERT_NE(lower1_b, nullptr);

  // Lower offsets from the base are identical in both pools.
  EXPECT_EQ(absl::bit_cast<uintptr_t>(lower0_a), base);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(lower0_b), base);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(lower1_a), base + 512);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(lower1_b), base + 512);

  alloc_a.DeallocateRaw(lower1_a);
  alloc_a.DeallocateRaw(lower0_a);
  alloc_a.DeallocateRaw(upper_a);
  alloc_b.DeallocateRaw(lower1_b);
  alloc_b.DeallocateRaw(more_upper_b);
  alloc_b.DeallocateRaw(lower0_b);
  alloc_b.DeallocateRaw(upper_b);
}

// Lower must not reuse a non-boundary upper hole.
TEST(BFCAllocatorTest, SpatialSkipsUpperHole) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/1024, /*name=*/"spatial", opts);

  // Fill the whole region: two upper chunks then one lower chunk, leaving no
  // central gap.
  void* upper_a = alloc.AllocateRaw(kAlignment, 256, *kUpper);
  ASSERT_NE(upper_a, nullptr);
  void* upper_b = alloc.AllocateRaw(kAlignment, 256, *kUpper);
  ASSERT_NE(upper_b, nullptr);
  void* lower = alloc.AllocateRaw(kAlignment, 512, *kLower);
  ASSERT_NE(lower, nullptr);

  // upper_a is trapped above live upper_b.
  alloc.DeallocateRaw(upper_a);

  // Lower must not reuse the trapped upper hole.
  void* trapped = alloc.AllocateRaw(kAlignment, 256, *kLower);
  EXPECT_EQ(trapped, nullptr);

  alloc.DeallocateRaw(lower);
  alloc.DeallocateRaw(upper_b);
}

// A fully freed upper range reforms the central gap for lower allocations.
TEST(BFCAllocatorTest, SpatialLowerReclaimsAfterUpperFill) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  constexpr size_t kPool = size_t{1} << 30;  // 1 GiB.
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/kPool, /*name=*/"repro", opts);
  const uintptr_t base = FakeSubAllocator::kBase;

  // Upper fills the entire pool, then frees it.
  constexpr size_t kChunk = size_t{32} << 20;  // 32 MiB.
  constexpr int kNumChunks = kPool / kChunk;   // 32 chunks exactly fill 1 GiB.
  std::vector<void*> upper_ptrs;
  upper_ptrs.reserve(kNumChunks);
  for (int i = 0; i < kNumChunks; ++i) {
    void* p = alloc.AllocateRaw(kAlignment, kChunk, *kUpper);
    ASSERT_NE(p, nullptr) << "upper fill failed at chunk " << i;
    upper_ptrs.push_back(p);
  }

  // Boundary coalescing should reform one whole-pool gap.
  for (void* p : upper_ptrs) {
    alloc.DeallocateRaw(p);
  }

  // Lower should now allocate from the base of the reformed gap.
  constexpr size_t kLowerBytes = 18 << 20;
  void* lower = alloc.AllocateRaw(kAlignment, kLowerBytes, *kLower);
  ASSERT_NE(lower, nullptr) << "lower should reclaim the freed pool";
  EXPECT_EQ(absl::bit_cast<uintptr_t>(lower), base)
      << "lower allocation should be anchored at the base of the pool";
  alloc.DeallocateRaw(lower);
}

// Identical lower allocation sequences should produce identical offsets from
// the pool base. Lower requests use the coarse alignment of collective memory
// while randomized upper churn uses the fine alignment of default memory.
TEST(BFCAllocatorTest, SpatialLowerOffsetsStable) {
  constexpr size_t kPool = size_t{512} << 20;
  constexpr size_t kLowerAlignment = size_t{2} << 20;
  // Fixed lower sizes, identical across simulated ranks.
  const std::array<size_t, 8> kLowerSizes = {4 << 20,  16 << 20, 1 << 20,
                                             18 << 20, 2 << 20,  8 << 20,
                                             4 << 20,  32 << 20};

  // Run the fixed lower sequence with randomized upper churn.
  auto run = [&](uint32_t upper_seed) -> std::vector<uintptr_t> {
    BFCAllocator::Options opts = SharedGpuPoolOptions();
    BFCAllocator alloc(std::make_unique<FakeSubAllocator>(), kPool, "sym",
                       opts);
    const uintptr_t base = FakeSubAllocator::kBase;

    std::mt19937 rng(upper_seed);
    std::vector<std::pair<void*, size_t>> live_upper;  // (ptr, bytes)
    size_t live_upper_bytes = 0;
    // Keep utilization away from true exhaustion.
    constexpr size_t kUpperCap = kPool / 2;
    const std::array<size_t, 5> kUpperSizes = {256, 1 << 20, 8 << 20, 32 << 20,
                                               64 << 20};
    auto churn_upper = [&] {
      // A random burst of upper allocations and frees, leaving some live.
      const int ops = std::uniform_int_distribution<int>(0, 6)(rng);
      for (int i = 0; i < ops; ++i) {
        if (!live_upper.empty() &&
            std::uniform_int_distribution<int>(0, 2)(rng) == 0) {
          size_t idx = std::uniform_int_distribution<size_t>(
              0, live_upper.size() - 1)(rng);
          alloc.DeallocateRaw(live_upper[idx].first);
          live_upper_bytes -= live_upper[idx].second;
          live_upper.erase(live_upper.begin() + idx);
        } else {
          size_t bytes = kUpperSizes[std::uniform_int_distribution<size_t>(
              0, kUpperSizes.size() - 1)(rng)];
          if (live_upper_bytes + bytes > kUpperCap) {
            continue;
          }
          void* p = alloc.AllocateRaw(kAlignment, bytes, *kUpper);
          if (p) {
            live_upper.push_back({p, bytes});
            live_upper_bytes += bytes;
          }
        }
      }
    };

    std::vector<uintptr_t> offsets;
    std::vector<void*> live_lower;
    for (size_t bytes : kLowerSizes) {
      churn_upper();
      void* p = alloc.AllocateRaw(kLowerAlignment, bytes, *kLower);
      EXPECT_NE(p, nullptr)
          << "lower alloc failed under upper churn (seed " << upper_seed << ")";
      offsets.push_back(p ? absl::bit_cast<uintptr_t>(p) - base
                          : std::numeric_limits<uintptr_t>::max());
      if (p) {
        live_lower.push_back(p);
      }
      // Occasionally free an earlier lower temp, mimicking short-lived S(1).
      if (live_lower.size() > 2) {
        alloc.DeallocateRaw(live_lower.front());
        live_lower.erase(live_lower.begin());
      }
    }
    return offsets;
  };

  const std::vector<uintptr_t> rank0 = run(/*upper_seed=*/1);
  ASSERT_EQ(rank0.size(), kLowerSizes.size());
  // The first lower allocation is anchored at the pool base, and every lower
  // offset honors the coarse alignment.
  EXPECT_EQ(rank0.front(), 0);
  for (uintptr_t offset : rank0) {
    EXPECT_EQ(offset % kLowerAlignment, 0);
  }
  for (uint32_t seed = 2; seed <= 32; ++seed) {
    EXPECT_EQ(run(seed), rank0)
        << "lower offsets diverged for upper_seed=" << seed;
  }
}

// The default policies return the rounded request size from the gap at both
// ends, even when the non-partitioned BFC heuristic would keep the remainder as
// padding, so the gap stays available to the other end and neither end's chunk
// sizes depend on the other's activity.
TEST(BFCAllocatorTest, SpatialGapCarveSplitsExactlyAtBothEnds) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  const uintptr_t base = FakeSubAllocator::kBase;

  {
    // Upper takes half the pool. The 1024-byte gap is less than twice the
    // 768-byte lower request and the 256-byte remainder is far below the
    // 128 MiB padding cap, so the non-partitioned heuristic alone would not
    // split.
    BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                       /*total_memory=*/2048, /*name=*/"lower_carve", opts);
    void* upper = alloc.AllocateRaw(kAlignment, 1024, *kUpper);
    ASSERT_NE(upper, nullptr);
    void* lower = alloc.AllocateRaw(kAlignment, 768, *kLower);
    ASSERT_NE(lower, nullptr);
    EXPECT_EQ(absl::bit_cast<uintptr_t>(lower), base);

    // The remainder is still central gap, so the upper end can take it.
    void* remainder = alloc.AllocateRaw(kAlignment, 256, *kUpper);
    ASSERT_NE(remainder, nullptr);
    EXPECT_EQ(absl::bit_cast<uintptr_t>(remainder), base + 768);

    alloc.DeallocateRaw(remainder);
    alloc.DeallocateRaw(lower);
    alloc.DeallocateRaw(upper);
  }
  {
    // Mirror: lower takes half the pool and upper carves 768 bytes from the
    // 1024-byte gap.
    BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                       /*total_memory=*/2048, /*name=*/"upper_carve", opts);
    void* lower = alloc.AllocateRaw(kAlignment, 1024, *kLower);
    ASSERT_NE(lower, nullptr);
    void* upper = alloc.AllocateRaw(kAlignment, 768, *kUpper);
    ASSERT_NE(upper, nullptr);
    EXPECT_EQ(absl::bit_cast<uintptr_t>(upper), base + 1280);

    void* remainder = alloc.AllocateRaw(kAlignment, 256, *kLower);
    ASSERT_NE(remainder, nullptr);
    EXPECT_EQ(absl::bit_cast<uintptr_t>(remainder), base + 1024);

    alloc.DeallocateRaw(remainder);
    alloc.DeallocateRaw(upper);
    alloc.DeallocateRaw(lower);
  }
}

// Reusing a same-tag hole follows the non-partitioned BFC split heuristic at
// both ends: a hole smaller than twice the rounded request size is taken whole
// if its unused space is below the padding limit.
TEST(BFCAllocatorTest, SpatialHoleReuseKeepsSlackAtBothEnds) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/4096, /*name=*/"spatial", opts);
  const uintptr_t base = FakeSubAllocator::kBase;

  // Lower: a 1024-byte hole trapped below a live guard.
  void* lower_hole = alloc.AllocateRaw(kAlignment, 1024, *kLower);
  void* lower_guard = alloc.AllocateRaw(kAlignment, 256, *kLower);
  ASSERT_NE(lower_hole, nullptr);
  ASSERT_NE(lower_guard, nullptr);
  alloc.DeallocateRaw(lower_hole);

  // Upper: a 1024-byte hole trapped above a live guard.
  void* upper_hole = alloc.AllocateRaw(kAlignment, 1024, *kUpper);
  void* upper_guard = alloc.AllocateRaw(kAlignment, 256, *kUpper);
  ASSERT_NE(upper_hole, nullptr);
  ASSERT_NE(upper_guard, nullptr);
  alloc.DeallocateRaw(upper_hole);

  // 768-byte requests take the 1024-byte holes whole ...
  void* lower_reuse = alloc.AllocateRaw(kAlignment, 768, *kLower);
  ASSERT_NE(lower_reuse, nullptr);
  EXPECT_EQ(lower_reuse, lower_hole);
  void* upper_reuse = alloc.AllocateRaw(kAlignment, 768, *kUpper);
  ASSERT_NE(upper_reuse, nullptr);
  EXPECT_EQ(upper_reuse, upper_hole);

  // ... so no 256-byte holes are left behind and the next requests are carved
  // from the central gap on both sides of the guards.
  void* lower_next = alloc.AllocateRaw(kAlignment, 256, *kLower);
  ASSERT_NE(lower_next, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(lower_next), base + 1280);
  void* upper_next = alloc.AllocateRaw(kAlignment, 256, *kUpper);
  ASSERT_NE(upper_next, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(upper_next), base + 4096 - 1280 - 256);

  alloc.DeallocateRaw(upper_next);
  alloc.DeallocateRaw(lower_next);
  alloc.DeallocateRaw(upper_reuse);
  alloc.DeallocateRaw(lower_reuse);
  alloc.DeallocateRaw(upper_guard);
  alloc.DeallocateRaw(lower_guard);
}

TEST(BFCAllocatorTest, SpatialHoleOrderPreservesCoalescing) {
  constexpr size_t kMiB = size_t{1} << 20;
  for (const AllocationAttributes* attrs : {&*kLower, &*kUpper}) {
    SCOPED_TRACE(static_cast<int>(attrs->allocation_end));
    const bool collective = attrs->allocation_end == AllocationEnd::kLower;
    const size_t block_size = collective ? 2 * kMiB : kMiB;
    const size_t alignment = collective ? 2 * kMiB : kAlignment;
    BFCAllocator alloc(std::make_unique<FakeSubAllocator>(), 4 * block_size,
                       "coalescing", SharedGpuPoolOptions());
    auto allocate = [&](size_t bytes) {
      return alloc.AllocateRaw(alignment, bytes, *attrs);
    };
    void* a = allocate(block_size);
    void* b = allocate(block_size);
    void* c = allocate(block_size);
    void* d = allocate(block_size);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(c, nullptr);
    ASSERT_NE(d, nullptr);

    alloc.DeallocateRaw(a);
    alloc.DeallocateRaw(c);
    void* e = allocate(block_size);
    ASSERT_NE(e, nullptr);
    // Prefer A, nearest this space's outer arena boundary, so freeing D lets
    // C and D coalesce. Reusing C instead would leave A and D separated.
    EXPECT_EQ(e, a);
    alloc.DeallocateRaw(d);
    void* f = allocate(2 * block_size);
    ASSERT_NE(f, nullptr);
    EXPECT_EQ(f, collective ? c : d);

    alloc.DeallocateRaw(f);
    alloc.DeallocateRaw(e);
    alloc.DeallocateRaw(b);
  }
}

TEST(BFCAllocatorTest, SpatialCollectiveHoleRemainderRemainsUsable) {
  constexpr size_t kMiB = size_t{1} << 20;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(), 16 * kMiB,
                     "collective", SharedGpuPoolOptions());
  auto collective = [&](size_t bytes) {
    return alloc.AllocateRaw(2 * kMiB, bytes, *kLower);
  };
  void* a = collective(8 * kMiB);
  void* b = collective(2 * kMiB);
  void* c = alloc.AllocateRaw(kAlignment, 6 * kMiB, *kUpper);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  ASSERT_NE(c, nullptr);

  // B keeps A's free chunk collective-owned instead of returning it to the
  // central gap. A 6 MiB request must leave its aligned 2 MiB remainder free.
  alloc.DeallocateRaw(a);
  void* d = collective(6 * kMiB);
  ASSERT_NE(d, nullptr);
  EXPECT_EQ(d, a);
  EXPECT_EQ(alloc.AllocatedSize(d), 6 * kMiB);
  void* e = collective(2 * kMiB);
  ASSERT_NE(e, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(e), FakeSubAllocator::kBase + 6 * kMiB);

  alloc.DeallocateRaw(e);
  alloc.DeallocateRaw(d);
  alloc.DeallocateRaw(b);
  alloc.DeallocateRaw(c);
}

TEST(BFCAllocatorTest, SpatialHoleOrderKeepsBestFit) {
  for (const AllocationAttributes* attrs : {&*kLower, &*kUpper}) {
    SCOPED_TRACE(static_cast<int>(attrs->allocation_end));
    BFCAllocator alloc(std::make_unique<FakeSubAllocator>(), 8192, "best_fit",
                       SharedGpuPoolOptions());
    auto allocate = [&](size_t bytes) {
      return alloc.AllocateRaw(kAlignment, bytes, *attrs);
    };
    void* large = allocate(1792);
    void* guard0 = allocate(256);
    void* small0 = allocate(1280);
    void* guard1 = allocate(256);
    void* small1 = allocate(1280);
    void* guard2 = allocate(256);
    ASSERT_NE(large, nullptr);
    ASSERT_NE(guard0, nullptr);
    ASSERT_NE(small0, nullptr);
    ASSERT_NE(guard1, nullptr);
    ASSERT_NE(small1, nullptr);
    ASSERT_NE(guard2, nullptr);
    alloc.DeallocateRaw(large);
    alloc.DeallocateRaw(small0);
    alloc.DeallocateRaw(small1);

    // All holes share a bin. Size must win before the address tie-break, which
    // prefers lower addresses for collective memory and higher for default
    // memory. In both cases small0 is the equal-size hole nearest the outer
    // arena boundary; large is even closer but must lose on size.
    void* reused = allocate(1280);
    ASSERT_NE(reused, nullptr);
    EXPECT_EQ(reused, small0);
    EXPECT_EQ(alloc.AllocatedSize(reused), 1280);
    alloc.DeallocateRaw(reused);
    alloc.DeallocateRaw(guard0);
    alloc.DeallocateRaw(guard1);
    alloc.DeallocateRaw(guard2);
  }
}

TEST(BFCAllocatorTest, SpatialDefaultGapKeepsSlack) {
  constexpr size_t kMiB = size_t{1} << 20;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(), 12 * kMiB, "gap",
                     SharedGpuPoolOptions());
  void* a = alloc.AllocateRaw(2 * kMiB, 2 * kMiB, *kLower);
  void* b = alloc.AllocateRaw(kAlignment, 2 * kMiB, *kUpper);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  // Default memory keeps its BFC heuristic for gap carves: a 6 MiB request
  // consumes the 8 MiB gap, retaining the small remainder as padding.
  void* c = alloc.AllocateRaw(kAlignment, 6 * kMiB, *kUpper);
  ASSERT_NE(c, nullptr);
  EXPECT_EQ(alloc.AllocatedSize(c), 8 * kMiB);
  EXPECT_EQ(alloc.AllocateRaw(2 * kMiB, 2 * kMiB, *kLower), nullptr);

  // The padding becomes shared capacity again only when C is freed. The
  // collective allocation still splits exactly from the restored 8 MiB gap.
  alloc.DeallocateRaw(c);
  void* d = alloc.AllocateRaw(2 * kMiB, 6 * kMiB, *kLower);
  ASSERT_NE(d, nullptr);
  EXPECT_EQ(alloc.AllocatedSize(d), 6 * kMiB);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(d), FakeSubAllocator::kBase + 2 * kMiB);
  void* e = alloc.AllocateRaw(2 * kMiB, 2 * kMiB, *kLower);
  ASSERT_NE(e, nullptr);

  alloc.DeallocateRaw(e);
  alloc.DeallocateRaw(d);
  alloc.DeallocateRaw(b);
  alloc.DeallocateRaw(a);
}

TEST(BFCAllocatorTest, SpatialExactHolePolicyAtBothEnds) {
  for (const AllocationAttributes* attrs : {&*kLower, &*kUpper}) {
    SCOPED_TRACE(static_cast<int>(attrs->allocation_end));
    BFCAllocator::Options opts = SharedGpuPoolOptions();
    opts.upper_end_policy.hole_split_policy = BFCAllocator::SplitPolicy::kExact;
    BFCAllocator alloc(std::make_unique<FakeSubAllocator>(), 2048, "exact",
                       opts);
    void* hole = alloc.AllocateRaw(kAlignment, 1024, *attrs);
    void* guard = alloc.AllocateRaw(kAlignment, 256, *attrs);
    ASSERT_NE(hole, nullptr);
    ASSERT_NE(guard, nullptr);
    alloc.DeallocateRaw(hole);
    void* reused = alloc.AllocateRaw(kAlignment, 768, *attrs);
    ASSERT_NE(reused, nullptr);
    EXPECT_EQ(alloc.AllocatedSize(reused), 768);
    void* remainder = alloc.AllocateRaw(kAlignment, 256, *attrs);
    ASSERT_NE(remainder, nullptr);
    EXPECT_EQ(absl::bit_cast<uintptr_t>(remainder),
              absl::bit_cast<uintptr_t>(hole) +
                  (attrs->allocation_end == AllocationEnd::kLower ? 768 : 0));
    alloc.DeallocateRaw(remainder);
    alloc.DeallocateRaw(reused);
    alloc.DeallocateRaw(guard);
  }
}

TEST(BFCAllocatorTest, SpatialUpperAlignmentKeepsSlack) {
  struct TestCase {
    size_t pool_size;
    size_t filler_size;
    size_t free_size;
    size_t request_size;
    size_t expected_offset;
    size_t expected_size;
  };
  for (const TestCase& test : {
           // The free chunk starts 256 bytes past a 512-byte boundary. Split
           // the mandatory prefix, then retain the 256-byte suffix as padding.
           TestCase{4096, 512, 1280, 768, 2560, 1024},
           // A large free chunk must split. Its high-end carve still keeps the
           // trailing 256 bytes instead of creating an alignment suffix hole.
           TestCase{8192, 256, 3072, 512, 7168, 768},
       }) {
    SCOPED_TRACE(test.free_size);
    for (bool from_gap : {false, true}) {
      SCOPED_TRACE(from_gap);
      BFCAllocator alloc(std::make_unique<FakeSubAllocator>(), test.pool_size,
                         "aligned_upper", SharedGpuPoolOptions());
      void* filler = alloc.AllocateRaw(kAlignment, test.filler_size, *kUpper);
      ASSERT_NE(filler, nullptr);
      void* guard;
      if (from_gap) {
        // Leave a central gap with the same address and size as the owned hole
        // below. Lower allocations split exactly under the shared GPU policy.
        guard = alloc.AllocateRaw(
            kAlignment, test.pool_size - test.filler_size - test.free_size,
            *kLower);
      } else {
        void* hole = alloc.AllocateRaw(kAlignment, test.free_size, *kUpper);
        ASSERT_NE(hole, nullptr);
        EXPECT_EQ(alloc.AllocatedSize(hole), test.free_size);
        guard = alloc.AllocateRaw(kAlignment, 256, *kUpper);
        ASSERT_NE(guard, nullptr);
        alloc.DeallocateRaw(hole);
      }
      ASSERT_NE(guard, nullptr);

      void* reused = alloc.AllocateRaw(512, test.request_size, *kUpper);
      ASSERT_NE(reused, nullptr);
      EXPECT_EQ(absl::bit_cast<uintptr_t>(reused),
                FakeSubAllocator::kBase + test.expected_offset);
      EXPECT_EQ(alloc.AllocatedSize(reused), test.expected_size);
      alloc.DeallocateRaw(reused);
      alloc.DeallocateRaw(guard);
      alloc.DeallocateRaw(filler);
    }
  }
}

TEST(BFCAllocatorDeathTest, RejectsIncompatibleAllocationGranularity) {
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  sub->granularity = BFCAllocator::kMinAllocationSize + 1;
  EXPECT_DEATH(BFCAllocator(std::move(sub), 1 << 20, "granularity",
                            BFCAllocator::Options{}),
               "allocation_granularity_ % kMinAllocationSize");
}

TEST(BFCAllocatorDeathTest, SpatialRejectsUnalignedInitialRegion) {
  constexpr size_t kMiB = 1 << 20;
  for (const size_t initial_bytes : {kMiB, 3 * kMiB}) {
    SCOPED_TRACE(initial_bytes);
    auto sub = std::make_unique<SpatialGrowthSubAllocator>();
    sub->granularity = 2 * kMiB;
    auto opts = SharedGpuPoolOptions();
    opts.allow_growth = true;
    opts.initial_region_bytes = initial_bytes;
    EXPECT_DEATH(BFCAllocator(std::move(sub), 8 * kMiB, "initial", opts),
                 "initial_region_bytes must be a multiple of the granularity");
  }
}

TEST(BFCAllocatorTest, SpatialGrowsOnlyAfterUpperGapAllocationFails) {
  constexpr size_t kMiB = 1 << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  auto* source = sub.get();
  auto opts = SharedGpuPoolOptions();
  opts.allow_growth = true;
  opts.initial_region_bytes = 8 * kMiB;
  BFCAllocator alloc(std::move(sub), 16 * kMiB, "growth", opts);

  void* lower = alloc.AllocateRaw(kAlignment, 2 * kMiB, *kLower);
  void* upper = alloc.AllocateRaw(kAlignment, 2 * kMiB, *kUpper);
  ASSERT_NE(lower, nullptr);
  ASSERT_NE(upper, nullptr);
  EXPECT_EQ(source->requests, std::vector<size_t>{8 * kMiB});

  // The remaining 4 MiB gap cannot fit this request. Existing allocations stay
  // put while the usual Extend path obtains a separate upper-owned region.
  void* extension = alloc.AllocateRaw(kAlignment, 6 * kMiB, *kUpper);
  ASSERT_NE(extension, nullptr);
  EXPECT_LT(absl::bit_cast<uintptr_t>(extension), FakeSubAllocator::kBase);
  EXPECT_EQ(source->requests, (std::vector<size_t>{8 * kMiB, 8 * kMiB}));
  void* gap = alloc.AllocateRaw(kAlignment, 4 * kMiB, *kLower);
  ASSERT_NE(gap, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(gap), FakeSubAllocator::kBase + 2 * kMiB);
  EXPECT_EQ(alloc.AllocateRaw(kAlignment, kMiB, *kUpper), nullptr);
  EXPECT_EQ(source->requests.size(), 2);

  alloc.DeallocateRaw(extension);
  EXPECT_EQ(alloc.AllocateRaw(kAlignment, kMiB, *kLower), nullptr);
  void* reused = alloc.AllocateRaw(kAlignment, 6 * kMiB, *kUpper);
  EXPECT_EQ(reused, extension);
  EXPECT_EQ(source->requests.size(), 2);
  alloc.DeallocateRaw(reused);
  alloc.DeallocateRaw(gap);
  alloc.DeallocateRaw(upper);
  alloc.DeallocateRaw(lower);
}

TEST(BFCAllocatorTest, SpatialGrowthKeepsLowerCapacityFixed) {
  constexpr size_t kMiB = 1 << 20;
  for (bool adjacent : {false, true}) {
    for (bool coalescing : {false, true}) {
      for (bool timestamped : {false, true}) {
        SCOPED_TRACE(adjacent);
        SCOPED_TRACE(timestamped);
        SCOPED_TRACE(coalescing);
        SharedCounter counter;
        auto sub = std::make_unique<SpatialGrowthSubAllocator>(adjacent);
        auto* source = sub.get();
        source->supports_coalescing = coalescing;
        auto opts = SharedGpuPoolOptions();
        opts.allow_growth = true;
        opts.initial_region_bytes = 8 * kMiB;
        BFCAllocator alloc(std::move(sub), 16 * kMiB, "regions", opts);
        if (timestamped) {
          alloc.SetTimingCounter(&counter);
        }
        void* initial = alloc.AllocateRaw(kAlignment, 8 * kMiB, *kUpper);
        void* extension = alloc.AllocateRaw(kAlignment, 4 * kMiB, *kUpper);
        ASSERT_NE(initial, nullptr);
        ASSERT_NE(extension, nullptr);
        alloc.DeallocateRaw(initial);
        alloc.DeallocateRaw(extension);
        if (timestamped) {
          alloc.SetSafeFrontier(counter.next());
        }

        // Lower allocations remain capped by the initial shared capacity even
        // when contiguous backing coalesces across its original end.
        EXPECT_EQ(alloc.AllocateRaw(kAlignment, 12 * kMiB, *kLower), nullptr);
        void* collective = alloc.AllocateRaw(kAlignment, 8 * kMiB, *kLower);
        ASSERT_NE(collective, nullptr);
        EXPECT_EQ(collective, initial);
        void* ordinary = alloc.AllocateRaw(kAlignment, 4 * kMiB, *kUpper);
        EXPECT_EQ(ordinary, extension);
        EXPECT_EQ(source->requests.size(), 2);
        alloc.DeallocateRaw(ordinary);
        alloc.DeallocateRaw(collective);
      }
    }
  }
}

TEST(BFCAllocatorTest, SpatialFirstUpperRequestCanExceedInitialRegion) {
  constexpr size_t kMiB = 1 << 20;
  for (bool coalescing : {false, true}) {
    SCOPED_TRACE(coalescing);
    auto sub = std::make_unique<SpatialGrowthSubAllocator>();
    auto* source = sub.get();
    source->supports_coalescing = coalescing;
    auto opts = SharedGpuPoolOptions();
    opts.allow_growth = true;
    opts.initial_region_bytes = 4 * kMiB;
    BFCAllocator alloc(std::move(sub), 12 * kMiB, "large_first", opts);
    void* upper = alloc.AllocateRaw(kAlignment, 8 * kMiB, *kUpper);
    ASSERT_NE(upper, nullptr);
    EXPECT_EQ(source->requests, (std::vector<size_t>{4 * kMiB, 8 * kMiB}));
    void* lower = alloc.AllocateRaw(kAlignment, 4 * kMiB, *kLower);
    ASSERT_NE(lower, nullptr);
    EXPECT_EQ(absl::bit_cast<uintptr_t>(lower), FakeSubAllocator::kBase);
    alloc.DeallocateRaw(lower);
    alloc.DeallocateRaw(upper);
  }
}

TEST(BFCAllocatorTest, SpatialInitialRegionBackpedalsWhenMemoryIsShort) {
  constexpr size_t kMiB = 1 << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  auto* source = sub.get();
  // Another process holds most of the device: only 4 MiB can be obtained.
  source->max_allocation_bytes = 4 * kMiB;
  auto opts = SharedGpuPoolOptions();
  opts.allow_growth = true;
  opts.initial_region_bytes = 8 * kMiB;
  BFCAllocator alloc(std::move(sub), 16 * kMiB, "initial_backpedal", opts);
  // Like a fixed pool, the initial region shrinks until it fits.
  void* lower = alloc.AllocateRaw(kAlignment, kMiB, *kLower);
  ASSERT_NE(lower, nullptr);
  ASSERT_GT(source->requests.size(), 1);
  EXPECT_EQ(source->requests.front(), 8 * kMiB);
  EXPECT_LE(source->requests.back(), 4 * kMiB);
  const int64_t initial_pool = alloc.GetStats()->pool_bytes.value();
  EXPECT_EQ(initial_pool, source->requests.back());
  // The lower end is confined to what was actually obtained, not to the
  // configured 8 MiB, and never triggers growth.
  const size_t requests_after_initial = source->requests.size();
  EXPECT_EQ(alloc.AllocateRaw(kAlignment, 4 * kMiB, *kLower), nullptr);
  EXPECT_EQ(source->requests.size(), requests_after_initial);
  // Upper requests still grow once memory becomes available again.
  source->max_allocation_bytes = 8 * kMiB;
  void* upper = alloc.AllocateRaw(kAlignment, 6 * kMiB, *kUpper);
  ASSERT_NE(upper, nullptr);
  EXPECT_GT(alloc.GetStats()->pool_bytes.value(), initial_pool);
  alloc.DeallocateRaw(upper);
  alloc.DeallocateRaw(lower);
}

TEST(BFCAllocatorTest, SpatialExtensionsUseNormalGrowthSizing) {
  constexpr size_t kMiB = 1 << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  auto* source = sub.get();
  auto opts = SharedGpuPoolOptions();
  opts.allow_growth = true;
  opts.initial_region_bytes = 8 * kMiB;
  BFCAllocator alloc(std::move(sub), 16 * kMiB, "sizing", opts);
  void* lower = alloc.AllocateRaw(kAlignment, 8 * kMiB, *kLower);
  ASSERT_NE(lower, nullptr);
  void* a = alloc.AllocateRaw(kAlignment, kMiB, *kUpper);
  void* b = alloc.AllocateRaw(kAlignment, kMiB, *kUpper);
  void* c = alloc.AllocateRaw(kAlignment, kMiB, *kUpper);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  ASSERT_NE(c, nullptr);
  EXPECT_EQ(source->requests,
            (std::vector<size_t>{8 * kMiB, 2 * kMiB, 4 * kMiB}));
  alloc.DeallocateRaw(a);
  alloc.DeallocateRaw(b);
  alloc.DeallocateRaw(c);
  alloc.DeallocateRaw(lower);
}

TEST(BFCAllocatorTest,
     SpatialExtensionBackpedalAndFailurePreserveInitialRegion) {
  constexpr size_t kMiB = 1 << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  auto* source = sub.get();
  auto opts = SharedGpuPoolOptions();
  opts.allow_growth = true;
  opts.initial_region_bytes = 8 * kMiB;
  BFCAllocator alloc(std::move(sub), 32 * kMiB, "backpedal", opts);
  void* lower = alloc.AllocateRaw(kAlignment, 8 * kMiB, *kLower);
  ASSERT_NE(lower, nullptr);
  source->max_allocation_bytes = 7 * kMiB;
  void* upper = alloc.AllocateRaw(kAlignment, 6 * kMiB, *kUpper);
  ASSERT_NE(upper, nullptr);
  ASSERT_GT(source->requests.size(), 2);
  EXPECT_EQ(source->requests[1], 8 * kMiB);
  EXPECT_LE(source->requests.back(), 7 * kMiB);
  const int64_t pool_bytes = alloc.GetStats()->pool_bytes.value();
  source->max_allocation_bytes = 0;
  EXPECT_EQ(alloc.AllocateRaw(kAlignment, 8 * kMiB, *kUpper), nullptr);
  EXPECT_EQ(alloc.GetStats()->pool_bytes.value(), pool_bytes);
  alloc.DeallocateRaw(lower);
  void* reused = alloc.AllocateRaw(kAlignment, 8 * kMiB, *kLower);
  EXPECT_EQ(reused, lower);
  alloc.DeallocateRaw(reused);
  alloc.DeallocateRaw(upper);
}

TEST(BFCAllocatorTest, SpatialContiguousFirstRequestUsesInitialCapacity) {
  constexpr size_t kMiB = 1 << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>(true);
  auto* source = sub.get();
  auto opts = SharedGpuPoolOptions();
  opts.allow_growth = true;
  opts.initial_region_bytes = 4 * kMiB;
  BFCAllocator alloc(std::move(sub), 8 * kMiB, "contiguous_first", opts);
  // Neither the initial region nor the remaining cap fits alone.
  void* upper = alloc.AllocateRaw(kAlignment, 8 * kMiB, *kUpper);
  ASSERT_NE(upper, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(upper), FakeSubAllocator::kBase);
  EXPECT_EQ(source->requests, (std::vector<size_t>{4 * kMiB, 4 * kMiB}));
  alloc.DeallocateRaw(upper);
  EXPECT_EQ(alloc.AllocateRaw(kAlignment, 5 * kMiB, *kLower), nullptr);
  void* lower = alloc.AllocateRaw(kAlignment, 4 * kMiB, *kLower);
  ASSERT_EQ(lower, upper);
  void* remaining = alloc.AllocateRaw(kAlignment, 4 * kMiB, *kUpper);
  ASSERT_NE(remaining, nullptr);
  EXPECT_EQ(source->requests.size(), 2);
  alloc.DeallocateRaw(lower);
  alloc.DeallocateRaw(remaining);
}

TEST(BFCAllocatorTest,
     SpatialContiguousCoalescingKeepsLowerPaddingWithinLimit) {
  constexpr size_t kMiB = 1 << 20;
  for (bool timestamped : {false, true}) {
    for (bool exact : {false, true}) {
      SCOPED_TRACE(timestamped);
      SCOPED_TRACE(exact);
      SharedCounter counter;
      auto sub = std::make_unique<SpatialGrowthSubAllocator>(true);
      auto* source = sub.get();
      auto opts = SharedGpuPoolOptions();
      opts.allow_growth = true;
      opts.initial_region_bytes = 8 * kMiB;
      opts.lower_end_policy.gap_split_policy =
          exact ? BFCAllocator::SplitPolicy::kExact
                : BFCAllocator::SplitPolicy::kRetainPadding;
      BFCAllocator alloc(std::move(sub), 12 * kMiB, "coalesced", opts);
      if (timestamped) {
        alloc.SetTimingCounter(&counter);
      }
      void* high = alloc.AllocateRaw(kAlignment, 4 * kMiB, *kUpper);
      void* low = alloc.AllocateRaw(kAlignment, 4 * kMiB, *kUpper);
      void* extension = alloc.AllocateRaw(kAlignment, 4 * kMiB, *kUpper);
      ASSERT_NE(high, nullptr);
      ASSERT_NE(low, nullptr);
      ASSERT_NE(extension, nullptr);
      alloc.DeallocateRaw(high);
      alloc.DeallocateRaw(extension);
      if (timestamped) {
        alloc.SetSafeFrontier(counter.next());
      }
      // Reuse a single chunk spanning the old end, without another allocation.
      void* spanning = alloc.AllocateRaw(kAlignment, 8 * kMiB, *kUpper);
      ASSERT_EQ(spanning, high);
      EXPECT_EQ(source->requests.size(), 2);
      alloc.DeallocateRaw(spanning);
      alloc.DeallocateRaw(low);
      if (timestamped) {
        alloc.SetSafeFrontier(counter.next());
      }
      EXPECT_EQ(alloc.AllocateRaw(kAlignment, 9 * kMiB, *kLower), nullptr);
      void* collective = alloc.AllocateRaw(kAlignment, 6 * kMiB, *kLower);
      ASSERT_EQ(collective, low);
      EXPECT_EQ(alloc.AllocatedSize(collective), (exact ? 6 : 8) * kMiB);
      if (exact) {
        // Four-MiB alignment would place this at the fixed limit, despite
        // there being mapped free memory above it.
        EXPECT_EQ(alloc.AllocateRaw(4 * kMiB, 2 * kMiB, *kLower), nullptr);
      }
      void* ordinary = alloc.AllocateRaw(kAlignment, 4 * kMiB, *kUpper);
      ASSERT_NE(ordinary, nullptr);
      EXPECT_EQ(source->requests.size(), 2);
      alloc.DeallocateRaw(ordinary);
      alloc.DeallocateRaw(collective);
    }
  }
}

TEST(BFCAllocatorTest, SpatialContiguousFailedGrowthPreservesFreeTail) {
  constexpr size_t kMiB = 1 << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>(true);
  auto* source = sub.get();
  auto opts = SharedGpuPoolOptions();
  opts.allow_growth = true;
  opts.initial_region_bytes = 8 * kMiB;
  BFCAllocator alloc(std::move(sub), 12 * kMiB, "failed_contiguous", opts);
  void* collective = alloc.AllocateRaw(kAlignment, 4 * kMiB, *kLower);
  ASSERT_NE(collective, nullptr);
  source->max_allocation_bytes = 0;
  EXPECT_EQ(alloc.AllocateRaw(kAlignment, 8 * kMiB, *kUpper), nullptr);
  EXPECT_EQ(alloc.GetStats()->pool_bytes.value(), 8 * kMiB);
  source->max_allocation_bytes = 4 * kMiB;
  void* spanning = alloc.AllocateRaw(kAlignment, 8 * kMiB, *kUpper);
  ASSERT_NE(spanning, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(spanning),
            FakeSubAllocator::kBase + 4 * kMiB);
  EXPECT_EQ(alloc.GetStats()->pool_bytes.value(), 12 * kMiB);
  EXPECT_EQ(alloc.AllocateRaw(kAlignment, kMiB, *kLower), nullptr);
  alloc.DeallocateRaw(spanning);
  alloc.DeallocateRaw(collective);
}

TEST(BFCAllocatorTest, BackpedalHonoursSubAllocatorGranularity) {
  constexpr size_t kMiB = 1 << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  auto* source = sub.get();
  source->granularity = 2 * kMiB;
  BFCAllocator::Options opts;
  opts.allow_retry_on_failure = false;
  BFCAllocator alloc(std::move(sub), 32 * kMiB, "granularity", opts);
  void* first = alloc.AllocateRaw(kAlignment, 6 * kMiB, *kLower);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(source->requests, std::vector<size_t>{8 * kMiB});

  // Only two granules of physical memory remain. Backpedaling must step in
  // whole granules; a 256-byte step would be padded back up to 6 MiB and fail
  // repeatedly, then drop below the request without ever trying 4 MiB.
  source->max_allocation_bytes = 4 * kMiB;
  void* second = alloc.AllocateRaw(kAlignment, 4 * kMiB, *kLower);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(source->requests,
            (std::vector<size_t>{8 * kMiB, 8 * kMiB, 6 * kMiB, 4 * kMiB}));
  alloc.DeallocateRaw(second);
  alloc.DeallocateRaw(first);
}

TEST(BFCAllocatorTest,
     SpatialContiguousGrowthCompletesFreeTailAtPhysicalLimit) {
  constexpr size_t kMiB = 1 << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>(true);
  auto* source = sub.get();
  source->granularity = 2 * kMiB;
  auto opts = SharedGpuPoolOptions();
  opts.allow_growth = true;
  opts.initial_region_bytes = 8 * kMiB;
  BFCAllocator alloc(std::move(sub), 32 * kMiB, "physical_limit", opts);
  void* lower = alloc.AllocateRaw(kAlignment, 2 * kMiB, *kLower);
  ASSERT_NE(lower, nullptr);
  // 24 MiB of reserved capacity remain but only one granule is physically
  // available. The 6 MiB free tail needs just 2 MiB more to fit the request,
  // so backpedaling must continue down to that floor instead of giving up at
  // the full request size.
  source->max_allocation_bytes = 2 * kMiB;
  void* upper = alloc.AllocateRaw(kAlignment, 8 * kMiB, *kUpper);
  ASSERT_NE(upper, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(upper),
            FakeSubAllocator::kBase + 2 * kMiB);
  EXPECT_EQ(source->requests, (std::vector<size_t>{8 * kMiB, 8 * kMiB, 6 * kMiB,
                                                   4 * kMiB, 2 * kMiB}));
  EXPECT_EQ(alloc.GetStats()->pool_bytes.value(), 10 * kMiB);
  EXPECT_EQ(alloc.AllocateRaw(kAlignment, kMiB, *kLower), nullptr);
  alloc.DeallocateRaw(upper);
  alloc.DeallocateRaw(lower);
}

TEST(BFCAllocatorTest, SpatialNonAdjacentShortExtensionIsReturned) {
  constexpr size_t kMiB = 1 << 20;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>(false);
  auto* source = sub.get();
  source->supports_coalescing = true;
  source->granularity = 2 * kMiB;
  auto opts = SharedGpuPoolOptions();
  opts.allow_growth = true;
  opts.initial_region_bytes = 8 * kMiB;
  BFCAllocator alloc(std::move(sub), 32 * kMiB, "non_adjacent", opts);
  void* lower = alloc.AllocateRaw(kAlignment, 2 * kMiB, *kLower);
  ASSERT_NE(lower, nullptr);
  // The suballocator claims coalescing support but returns a separate region.
  // An extension sized only to complete the free tail cannot serve the
  // request on its own, so it must be handed back rather than kept.
  source->max_allocation_bytes = 2 * kMiB;
  EXPECT_EQ(alloc.AllocateRaw(kAlignment, 8 * kMiB, *kUpper), nullptr);
  EXPECT_EQ(source->requests, (std::vector<size_t>{8 * kMiB, 8 * kMiB, 6 * kMiB,
                                                   4 * kMiB, 2 * kMiB}));
  EXPECT_EQ(alloc.GetStats()->pool_bytes.value(), 8 * kMiB);
  // With enough physical memory the request is served from a separate region.
  source->max_allocation_bytes = 8 * kMiB;
  void* upper = alloc.AllocateRaw(kAlignment, 8 * kMiB, *kUpper);
  ASSERT_NE(upper, nullptr);
  EXPECT_LT(absl::bit_cast<uintptr_t>(upper), FakeSubAllocator::kBase);
  EXPECT_EQ(source->requests.size(), 6);
  EXPECT_EQ(source->requests.back(), 8 * kMiB);
  EXPECT_EQ(alloc.GetStats()->pool_bytes.value(), 16 * kMiB);
  alloc.DeallocateRaw(upper);
  alloc.DeallocateRaw(lower);
}

TEST(BFCAllocatorTest, SpatialExtensionChecksActualRegionTail) {
  constexpr size_t kMiB = 1 << 20;
  constexpr uintptr_t kSecondRegion = FakeSubAllocator::kBase - 64 * kMiB;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  auto* source = sub.get();
  source->supports_coalescing = true;
  source->granularity = 2 * kMiB;
  auto opts = SharedGpuPoolOptions();
  opts.allow_growth = true;
  opts.initial_region_bytes = 8 * kMiB;
  BFCAllocator alloc(std::move(sub), 32 * kMiB, "actual_tail", opts);
  void* lower = alloc.AllocateRaw(kAlignment, 6 * kMiB, *kLower);
  ASSERT_NE(lower, nullptr);

  // The first region has a 2 MiB free tail. Add a separate 6 MiB region
  // whose occupied tail ends 2 MiB short of a 4 MiB alignment boundary.
  source->next_address = kSecondRegion;
  source->max_allocation_bytes = 6 * kMiB;
  void* upper = alloc.AllocateRaw(kAlignment, 6 * kMiB, *kUpper);
  ASSERT_EQ(absl::bit_cast<uintptr_t>(upper), kSecondRegion);
  ASSERT_EQ(alloc.GetStats()->pool_bytes.value(), 14 * kMiB);

  // A 4 MiB extension would suffice beside the first region, but the actual
  // second region needs 6 MiB including alignment padding. Even though the
  // returned extension equals the request size, it must be handed back.
  source->max_allocation_bytes = 4 * kMiB;
  EXPECT_EQ(alloc.AllocateRaw(4 * kMiB, 4 * kMiB, *kUpper), nullptr);
  EXPECT_EQ(source->requests,
            (std::vector<size_t>{8 * kMiB, 8 * kMiB, 6 * kMiB, 8 * kMiB,
                                 6 * kMiB, 4 * kMiB}));
  ASSERT_EQ(source->frees.size(), 1);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(source->frees[0].first),
            kSecondRegion + 6 * kMiB);
  EXPECT_EQ(source->frees[0].second, 4 * kMiB);
  EXPECT_EQ(alloc.GetStats()->pool_bytes.value(), 14 * kMiB);

  // Reuse the rejected address with enough backing for the aligned request.
  source->next_address = kSecondRegion + 6 * kMiB;
  source->max_allocation_bytes = 6 * kMiB;
  void* aligned = alloc.AllocateRaw(4 * kMiB, 4 * kMiB, *kUpper);
  ASSERT_NE(aligned, nullptr);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(aligned), kSecondRegion + 8 * kMiB);
  EXPECT_EQ(alloc.GetStats()->pool_bytes.value(), 20 * kMiB);
  alloc.DeallocateRaw(aligned);
  alloc.DeallocateRaw(upper);
  alloc.DeallocateRaw(lower);
}

TEST(BFCAllocatorTest, SpatialSeparateExtensionChecksAlignmentPadding) {
  constexpr size_t kMiB = 1 << 20;
  constexpr uintptr_t kSeparateRegion = FakeSubAllocator::kBase - 62 * kMiB;
  auto sub = std::make_unique<SpatialGrowthSubAllocator>();
  auto* source = sub.get();
  source->supports_coalescing = true;
  source->granularity = 2 * kMiB;
  auto opts = SharedGpuPoolOptions();
  opts.allow_growth = true;
  opts.initial_region_bytes = 8 * kMiB;
  BFCAllocator alloc(std::move(sub), 32 * kMiB, "separate_padding", opts);
  void* lower = alloc.AllocateRaw(kAlignment, 6 * kMiB, *kLower);
  ASSERT_NE(lower, nullptr);

  // The new region is large enough for the request, but not its 2 MiB
  // alignment prefix. It cannot use the initial region's free tail.
  source->next_address = kSeparateRegion;
  source->max_allocation_bytes = 4 * kMiB;
  EXPECT_EQ(alloc.AllocateRaw(4 * kMiB, 4 * kMiB, *kUpper), nullptr);
  ASSERT_EQ(source->frees.size(), 1);
  EXPECT_EQ(absl::bit_cast<uintptr_t>(source->frees[0].first), kSeparateRegion);
  EXPECT_EQ(source->frees[0].second, 4 * kMiB);
  EXPECT_EQ(alloc.GetStats()->pool_bytes.value(), 8 * kMiB);

  // The same size is sufficient when the separate region is aligned.
  source->next_address = kSeparateRegion + 2 * kMiB;
  void* upper = alloc.AllocateRaw(4 * kMiB, 4 * kMiB, *kUpper);
  ASSERT_NE(upper, nullptr);
  EXPECT_TRUE(IsAligned(upper, 4 * kMiB));
  EXPECT_EQ(alloc.GetStats()->pool_bytes.value(), 12 * kMiB);
  alloc.DeallocateRaw(upper);
  alloc.DeallocateRaw(lower);
}

TEST(BFCAllocatorTest, SpatialGrowthOomLogsLowerUsableGap) {
  constexpr size_t kMiB = 1 << 20;
  for (const size_t lower_bytes : {4 * kMiB, 8 * kMiB}) {
    SCOPED_TRACE(lower_bytes);
    auto opts = SharedGpuPoolOptions();
    opts.allow_growth = true;
    opts.initial_region_bytes = 8 * kMiB;
    BFCAllocator alloc(std::make_unique<SpatialGrowthSubAllocator>(true),
                       64 * kMiB, "lower_gap", opts);
    void* lower = alloc.AllocateRaw(kAlignment, lower_bytes, *kLower);
    void* upper = alloc.AllocateRaw(kAlignment, 56 * kMiB, *kUpper);
    ASSERT_NE(lower, nullptr);
    ASSERT_NE(upper, nullptr);
    alloc.DeallocateRaw(upper);

    // The coalesced gap is 60 or 56 MiB, but the lower end can only use
    // its initial-region prefix: 4 MiB or zero, respectively.
    const int previous_vlog_level = absl::SetVLogLevel("bfc_allocator", 2);
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(
        log,
        Log(absl::LogSeverity::kInfo, _,
            AllOf(
                HasSubstr("Allocator memory summary:"),
                HasSubstr(lower_bytes == 4 * kMiB
                              ? "largest free chunk usable by lower end 4.00MiB"
                              : "largest free chunk usable by lower end 0B"))))
        .Times(1);
    log.StartCapturingLogs();
    EXPECT_EQ(alloc.AllocateRaw(kAlignment, 8 * kMiB, *kLower), nullptr);
    log.StopCapturingLogs();
    absl::SetVLogLevel("bfc_allocator", previous_vlog_level);
    alloc.DeallocateRaw(lower);
  }
}

TEST(BFCAllocatorTest, SpatialContiguousGrowthAccountsForTailAlignmentPadding) {
  constexpr size_t kMiB = 1 << 20;
  for (const size_t total : {12 * kMiB, 11 * kMiB}) {
    SCOPED_TRACE(total);
    auto sub = std::make_unique<SpatialGrowthSubAllocator>(true);
    auto* source = sub.get();
    auto opts = SharedGpuPoolOptions();
    opts.allow_growth = true;
    opts.initial_region_bytes = 6 * kMiB;
    BFCAllocator alloc(std::move(sub), total, "tail_padding", opts);
    void* lower = alloc.AllocateRaw(kAlignment, 5 * kMiB, *kLower);
    ASSERT_NE(lower, nullptr);
    // The 1 MiB free tail starts 5 MiB into the region. A 4 MiB-aligned
    // 4 MiB request can only start at kBase + 8 MiB, so the merged chunk must
    // reach kBase + 12 MiB: a 6 MiB extension, not 4 MiB.
    void* upper = alloc.AllocateRaw(4 * kMiB, 4 * kMiB, *kUpper);
    if (total == 12 * kMiB) {
      ASSERT_NE(upper, nullptr);
      EXPECT_EQ(absl::bit_cast<uintptr_t>(upper),
                FakeSubAllocator::kBase + 8 * kMiB);
      EXPECT_EQ(source->requests, (std::vector<size_t>{6 * kMiB, 6 * kMiB}));
      EXPECT_EQ(alloc.GetStats()->pool_bytes.value(), 12 * kMiB);
      alloc.DeallocateRaw(upper);
    } else {
      // Capacity is one MiB short of what the aligned request needs. No
      // extension that cannot serve the request should be mapped.
      EXPECT_EQ(upper, nullptr);
      EXPECT_EQ(source->requests, std::vector<size_t>{6 * kMiB});
      EXPECT_EQ(alloc.GetStats()->pool_bytes.value(), 6 * kMiB);
    }
    alloc.DeallocateRaw(lower);
  }
}

TEST(BFCAllocatorTest, SpatialUnderContention) {
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/64 << 20, /*name=*/"contention", opts);

  constexpr int kNumThreads = 8;
  constexpr int kItersPerThread = 1000;
  constexpr size_t kBytes = 1024;

  std::atomic<int> failures{0};
  tsl::thread::ThreadPool threads(tsl::Env::Default(), "spatial_contention",
                                  kNumThreads);
  absl::BlockingCounter counter(kNumThreads);
  for (int t = 0; t < kNumThreads; ++t) {
    threads.Schedule([&] {
      for (int i = 0; i < kItersPerThread; ++i) {
        void* lower = alloc.AllocateRaw(kAlignment, kBytes, *kLower);
        void* upper = alloc.AllocateRaw(kAlignment, kBytes, *kUpper);
        if (!lower || !upper || !IsAligned(lower, kAlignment) ||
            !IsAligned(upper, kAlignment)) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
        alloc.DeallocateRaw(lower);
        alloc.DeallocateRaw(upper);
      }
      counter.DecrementCount();
    });
  }
  counter.Wait();
  EXPECT_EQ(failures.load(std::memory_order_relaxed), 0);
}

TEST(BFCAllocatorTest, GetAndClearMemoryStats) {
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/256 << 20, /*name=*/"test_stats",
                     BFCAllocator::Options{});

  std::optional<AllocatorStats> initial_stats = alloc.GetStats();
  ASSERT_TRUE(initial_stats.has_value());
  ASSERT_EQ(initial_stats->bytes_in_use, 0);
  ASSERT_EQ(initial_stats->peak_bytes_in_use, 0);
  ASSERT_EQ(initial_stats->peak_allocated_bytes, 0);

  const size_t kAllocSize1 = 1024;
  void* ptr1 = alloc.AllocateRaw(kAlignment, kAllocSize1);
  ASSERT_NE(ptr1, nullptr);

  std::optional<AllocatorStats> stats_after_alloc1 = alloc.GetStats();
  ASSERT_TRUE(stats_after_alloc1.has_value());
  ASSERT_EQ(stats_after_alloc1->bytes_in_use, 1024);
  ASSERT_EQ(stats_after_alloc1->peak_bytes_in_use, 1024);
  ASSERT_EQ(stats_after_alloc1->peak_allocated_bytes, 1024);

  const size_t kAllocSize2 = 2048;
  void* ptr2 = alloc.AllocateRaw(kAlignment, kAllocSize2);
  ASSERT_NE(ptr2, nullptr);

  std::optional<AllocatorStats> stats_after_alloc2 = alloc.GetStats();
  ASSERT_TRUE(stats_after_alloc2.has_value());
  ASSERT_EQ(stats_after_alloc2->bytes_in_use, 3072);
  ASSERT_EQ(stats_after_alloc2->peak_bytes_in_use, 3072);
  ASSERT_EQ(stats_after_alloc2->peak_allocated_bytes, 3072);

  alloc.DeallocateRaw(ptr2);

  std::optional<AllocatorStats> stats_after_free = alloc.GetStats();
  ASSERT_TRUE(stats_after_free.has_value());
  ASSERT_EQ(stats_after_free->bytes_in_use, 1024);
  ASSERT_EQ(stats_after_free->peak_bytes_in_use, 3072);
  ASSERT_EQ(stats_after_free->peak_allocated_bytes, 3072);

  ASSERT_TRUE(alloc.ClearStats());
  std::optional<AllocatorStats> stats_after_clear = alloc.GetStats();
  ASSERT_TRUE(stats_after_clear.has_value());
  EXPECT_EQ(stats_after_clear->bytes_in_use, 1024);
  EXPECT_EQ(stats_after_clear->peak_bytes_in_use, 1024);
  EXPECT_EQ(stats_after_clear->peak_allocated_bytes, 1024);

  alloc.DeallocateRaw(ptr1);
}

//===----------------------------------------------------------------------===//
// Performance benchmarks.
//===----------------------------------------------------------------------===//

static constexpr size_t kBenchAllocSize = 1024;

static void BM_AllocAndFree(benchmark::State& state) {
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/256 << 20, /*name=*/"bench",
                     BFCAllocator::Options{});

  for (auto _ : state) {
    void* ptr = alloc.AllocateRaw(kAlignment, kBenchAllocSize);
    alloc.DeallocateRaw(ptr);
  }
  state.SetItemsProcessed(state.iterations());
}

BENCHMARK(BM_AllocAndFree);

static void BM_AllocBatchThenFree(benchmark::State& state) {
  int batch = state.range(0);
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/256 << 20, /*name=*/"bench",
                     BFCAllocator::Options{});

  std::vector<void*> ptrs(batch);
  for (auto _ : state) {
    for (int i = 0; i < batch; ++i) {
      ptrs[i] = alloc.AllocateRaw(kAlignment, kBenchAllocSize);
    }
    for (int i = 0; i < batch; ++i) {
      alloc.DeallocateRaw(ptrs[i]);
    }
  }
  state.SetItemsProcessed(state.iterations() * batch);
}

BENCHMARK(BM_AllocBatchThenFree)->Arg(100)->Arg(1000);

//===----------------------------------------------------------------------===//
// Spatial allocation benchmarks.
//===----------------------------------------------------------------------===//

static void BM_SpatialAllocBatchThenFree(benchmark::State& state) {
  const int batch = state.range(0);
  BFCAllocator::Options opts;
  opts.allow_growth = false;
  opts.enable_spatial_partitioning = true;
  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/256 << 20, /*name=*/"bench", opts);

  std::vector<void*> lower_ptrs(batch);
  std::vector<void*> upper_ptrs(batch);
  for (auto _ : state) {
    for (int i = 0; i < batch; ++i) {
      lower_ptrs[i] = alloc.AllocateRaw(kAlignment, kBenchAllocSize);
      tsl::testing::DoNotOptimize(lower_ptrs[i]);
    }
    for (int i = 0; i < batch; ++i) {
      upper_ptrs[i] = alloc.AllocateRaw(kAlignment, kBenchAllocSize, *kUpper);
      tsl::testing::DoNotOptimize(upper_ptrs[i]);
    }
    for (int i = 0; i < batch; ++i) {
      alloc.DeallocateRaw(lower_ptrs[i]);
      alloc.DeallocateRaw(upper_ptrs[i]);
    }
  }
  state.SetItemsProcessed(state.iterations() * batch * 2);
}

BENCHMARK(BM_SpatialAllocBatchThenFree)->Arg(100)->Arg(1000);

//===----------------------------------------------------------------------===//
// Contention benchmarks.
//===----------------------------------------------------------------------===//

static void BM_AllocAndFreeUnderContention(benchmark::State& state) {
  size_t num_threads = state.range(0);
  static constexpr int kItersPerThread = 10000;

  BFCAllocator alloc(std::make_unique<FakeSubAllocator>(),
                     /*total_memory=*/256 << 20, /*name=*/"bench",
                     BFCAllocator::Options{});
  tsl::thread::ThreadPool threads(tsl::Env::Default(), "bench", num_threads);

  for (auto _ : state) {
    absl::BlockingCounter counter(num_threads);
    for (int t = 0; t < num_threads; ++t) {
      threads.Schedule([&] {
        for (int i = 0; i < kItersPerThread; ++i) {
          void* ptr = alloc.AllocateRaw(kAlignment, kBenchAllocSize);
          alloc.DeallocateRaw(ptr);
        }
        counter.DecrementCount();
      });
    }
    counter.Wait();
  }
  state.SetItemsProcessed(state.iterations() * num_threads * kItersPerThread);
}

BENCHMARK(BM_AllocAndFreeUnderContention)
    ->MeasureProcessCPUTime()
    ->Arg(2)
    ->Arg(4)
    ->Arg(8)
    ->Arg(16);

}  // namespace
}  // namespace tsl
