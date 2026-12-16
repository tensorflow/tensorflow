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

#include "xla/tsl/framework/bfc_allocator.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/base/optimization.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_set.h"
#include "absl/numeric/bits.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/framework/allocator_retry.h"
#include "xla/tsl/framework/scoped_allocation_trace.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/profiler/utils/trace_filter_utils.h"
#include "xla/tsl/protobuf/bfc_memory_map.pb.h"
#include "tsl/platform/numbers.h"
#include "tsl/platform/stacktrace.h"
#include "tsl/profiler/lib/scoped_memory_debug_annotation.h"
#include "tsl/profiler/lib/traceme.h"

namespace tsl {

const uint64_t kDefaultMemoryFilterMask = tsl::profiler::TraceMeFiltersToMask(
    {tsl::profiler::TraceMeFilter::kTraceMemory});

constexpr BFCAllocator::ChunkHandle BFCAllocator::kInvalidChunkHandle;

static std::string AllocationAnnotationFrameDebugString(
    const ScopedAllocationTrace::Frame& frame) {
  if (frame.args.empty()) {
    return frame.name;
  }
  return absl::StrCat(frame.name, "{",
                      absl::StrJoin(frame.args, ", ", absl::PairFormatter("=")),
                      "}");
}

static std::string AllocationAnnotationSnapshotDebugString(
    const ScopedAllocationTrace::Snapshot& snapshot) {
  return absl::StrJoin(
      snapshot.frames, " / ",
      [](std::string* out, const ScopedAllocationTrace::Frame& frame) {
        absl::StrAppend(out, AllocationAnnotationFrameDebugString(frame));
      });
}

BFCAllocator::BFCAllocator(std::unique_ptr<SubAllocator> sub_allocator,
                           size_t total_memory, const std::string& name,
                           const Options& opts)
    : opts_(opts),
      free_chunk_tag_(opts.enable_spatial_partitioning ? ChunkTag::kCentralGap
                                                       : ChunkTag::kLower),
      coalesce_regions_(sub_allocator->SupportsCoalescing()),
      allocation_granularity_(std::max(
          sub_allocator->GetAllocationGranularity(), kMinAllocationSize)),
      max_region_bytes_(opts.allow_growth && opts.max_region_bytes > 0
                            ? std::min(opts.max_region_bytes, total_memory)
                            : total_memory),
      sub_allocator_(std::move(sub_allocator)),
      name_(name),
      unused_chunk_handle_head_(kInvalidChunkHandle),
      next_allocation_id_(1) {
  CHECK_EQ(allocation_granularity_ % kMinAllocationSize, 0);
  if (opts.enable_spatial_partitioning && opts.allow_growth) {
    CHECK(!opts.garbage_collection) << "The shared region must remain stable";
    CHECK_GT(opts.initial_region_bytes, 0);
    CHECK_LE(opts.initial_region_bytes, total_memory);
    CHECK_EQ(opts.initial_region_bytes % allocation_granularity_, 0)
        << "initial_region_bytes must be a multiple of the granularity";
    curr_region_allocation_bytes_ = opts.initial_region_bytes;
  } else if (opts.allow_growth) {
    // 2MiB smallest initial allocation, unless total memory available or
    // max_region_bytes is less.
    curr_region_allocation_bytes_ =
        std::min(max_region_bytes_, size_t{2 << 20});
  } else {
    curr_region_allocation_bytes_ = RoundedBytes(total_memory);
  }

  // Initially, we have not allocated any memory from the sub-allocator; our
  // pool of memory is empty.
  stats_.pool_bytes = 0;
  stats_.peak_pool_bytes = 0;

  // Allocate the requested amount of memory.
  memory_limit_ = total_memory;
  stats_.bytes_limit = static_cast<int64_t>(total_memory);

  // Cap on how much a chunk may exceed the requested size before we split it.
  // If the user did not set a fraction, default to 128 MiB.
  max_internal_fragmentation_bytes_ =
      (opts.fragmentation_fraction > 0.0)
          ? opts.fragmentation_fraction * memory_limit_
          : 128 << 20;

  // Create a bunch of bins of various good sizes.

  // We create bins to fit all possible ranges that cover the
  // memory_limit_ starting from allocations up to 256 bytes to
  // allocations up to (and including) the memory limit.
  VLOG(1) << "Creating new BFCAllocator named: " << name;
  for (BinNum b = 0; b < kNumBins; b++) {
    size_t bin_size = BinNumToSize(b);
    VLOG(1) << "Creating bin of max chunk size "
            << strings::HumanReadableNumBytes(bin_size);
    new (BinFromIndex(b)) Bin(this, bin_size);
    CHECK_EQ(BinForSize(bin_size), BinFromIndex(b));
    CHECK_EQ(BinForSize(bin_size + 255), BinFromIndex(b));
    CHECK_EQ(BinForSize(bin_size * 2 - 1), BinFromIndex(b));
    if (b + 1 < kNumBins) {
      CHECK_NE(BinForSize(bin_size * 2), BinFromIndex(b));
    }
  }
}

BFCAllocator::~BFCAllocator() {
  // Lock the mutex to make sure that all memory effects are safely published
  // and available to a thread running the destructor (i.e., deallocations
  // happened on a different thread right before the destructor).
  absl::MutexLock l(mutex_);

  // Return memory back.
  VLOG(2) << "Number of regions allocated: "
          << region_manager_.regions().size();
  for (const auto& region : region_manager_.regions()) {
    sub_allocator_->Free(region.ptr(), region.memory_size());
  }

  for (BinNum b = 0; b < kNumBins; b++) {
    BinFromIndex(b)->~Bin();
  }
}

BFCAllocator::Chunk* BFCAllocator::ChunkFromHandle(ChunkHandle h) {
  DCHECK_GE(h, 0);
  DCHECK_LT(h, static_cast<int>(chunks_.size()));
  return &(chunks_[h]);
}

const BFCAllocator::Chunk* BFCAllocator::ChunkFromHandle(ChunkHandle h) const {
  DCHECK_GE(h, 0);
  DCHECK_LT(h, static_cast<int>(chunks_.size()));
  return &(chunks_[h]);
}

BFCAllocator::ChunkHandle BFCAllocator::RegionTail(
    const AllocationRegion& region) const {
  const ChunkHandle tail = region.tail();
  DCHECK_NE(tail, kInvalidChunkHandle);
  const Chunk* c = ChunkFromHandle(tail);
  DCHECK_EQ(c->next, kInvalidChunkHandle);
  DCHECK_EQ(
      static_cast<const void*>(static_cast<const char*>(c->ptr) + c->size),
      region.end_ptr());
  return tail;
}

size_t BFCAllocator::TailExtensionBytes(const AllocationRegion& region,
                                        size_t alignment,
                                        size_t rounded_bytes) const {
  const Chunk* c = ChunkFromHandle(RegionTail(region));
  // Memory mapped right after the region starts a chunk at end_ptr, unless the
  // tail is free and can be merged into it: TryToCoalesce (ignore_freed_at =
  // false) skips in-use and timestamped tails, and lower-end chunks never
  // extend past the initial region.
  uintptr_t chunk_start = reinterpret_cast<uintptr_t>(region.end_ptr());
  size_t existing = 0;
  if (!c->in_use() && c->freed_at_count == 0 && c->tag != ChunkTag::kLower) {
    chunk_start = absl::bit_cast<uintptr_t>(c->ptr);
    existing = c->size;
  }
  // An upper-end allocation fits once the chunk covers the alignment padding
  // of its start plus the request. This can exceed rounded_bytes: an adjacent
  // extension cannot be placed at an aligned address of its own.
  const size_t padding = LowEndAlignmentPadding(chunk_start, alignment);
  if (rounded_bytes > std::numeric_limits<size_t>::max() - padding) {
    return std::numeric_limits<size_t>::max();
  }
  const size_t needed = padding + rounded_bytes;
  return needed - std::min(needed, existing);
}

bool BFCAllocator::Extend(size_t alignment, size_t rounded_bytes,
                          AllocationEnd allocation_end) {
  const bool first_region = region_manager_.regions().empty();
  if (opts_.enable_spatial_partitioning && !first_region &&
      (!opts_.allow_growth || allocation_end == AllocationEnd::kLower)) {
    return false;
  }
  const bool initial_spatial_region =
      opts_.enable_spatial_partitioning && opts_.allow_growth && first_region;
  if (initial_spatial_region) {
    rounded_bytes = opts_.initial_region_bytes;
  }
  if (*stats_.pool_bytes < 0 || static_cast<uint64_t>(*stats_.pool_bytes) >=
                                    static_cast<uint64_t>(memory_limit_)) {
    return false;
  }
  size_t available_bytes =
      memory_limit_ - static_cast<size_t>(*stats_.pool_bytes);
  // Rounds available_bytes down to the nearest multiple of kMinAllocationSize.
  available_bytes = (available_bytes / kMinAllocationSize) * kMinAllocationSize;

  // Size requests in whole granules, validated at construction after the
  // suballocator has completed any reservation.
  const size_t granularity = allocation_granularity_;

  // The smallest allocation that can still serve this request. A contiguous
  // spatial extension lands right after an existing region, so it may be
  // smaller than rounded_bytes when it completes a free tail, or larger when
  // the request's alignment leaves padding at the merged chunk's start.
  // Physical memory can run out long before the reserved capacity does, so
  // this floor applies to every extension rather than only at the cap. The
  // initial shared region may shrink all the way down to one granule, like a
  // fixed pool that backpedals when memory is short.
  size_t min_bytes = rounded_bytes;
  const bool may_complete_tail =
      opts_.enable_spatial_partitioning && coalesce_regions_ && !first_region;
  if (may_complete_tail) {
    min_bytes = std::numeric_limits<size_t>::max();
    for (const AllocationRegion& region : region_manager_.regions()) {
      min_bytes = std::min(
          min_bytes, TailExtensionBytes(region, alignment, rounded_bytes));
    }
    if (min_bytes == 0) {
      // A tail that already fits would have been found by FindChunkPtr.
      return false;
    }
  } else if (initial_spatial_region) {
    min_bytes = granularity;
  }
  if (min_bytes > std::numeric_limits<size_t>::max() - (granularity - 1)) {
    return false;
  }
  const size_t floor_bytes =
      (min_bytes + granularity - 1) / granularity * granularity;

  // Do we have enough space to handle the client's request?
  // If not, fail immediately.
  if (floor_bytes > available_bytes) {
    return false;
  }

  // If curr_region_allocation_bytes_ is not enough to satisfy the
  // allocation, keep multiplying by a power of two until that is
  // sufficient. Aim for the full request but never past the remaining
  // capacity or max_region_bytes_, so repeated over-cap requests cannot
  // inflate the region size past the cap. Requests larger than
  // max_region_bytes_ are still satisfied below without raising future growth
  // targets past max_region_bytes_.
  const size_t growth_target =
      std::min(std::min(std::max(rounded_bytes, min_bytes), available_bytes),
               max_region_bytes_);
  bool increased_allocation = false;
  while (growth_target > curr_region_allocation_bytes_) {
    if (curr_region_allocation_bytes_ == 0) {
      curr_region_allocation_bytes_ = growth_target;
    } else if (curr_region_allocation_bytes_ <= max_region_bytes_ / 2) {
      curr_region_allocation_bytes_ *= 2;
    } else {
      curr_region_allocation_bytes_ = max_region_bytes_;
    }
    increased_allocation = true;
  }

  // Try allocating. Aim for at least the full request rounded up to
  // granularity even when it exceeds max_region_bytes_ and may_complete_tail
  // yields a smaller floor_bytes, because SupportsCoalescing does not promise
  // adjacency; the backpedal loop can still shrink down to floor_bytes.
  const size_t request_bytes =
      rounded_bytes <= std::numeric_limits<size_t>::max() - (granularity - 1)
          ? (rounded_bytes + granularity - 1) / granularity * granularity
          : std::numeric_limits<size_t>::max();
  size_t bytes = std::min(
      std::max(curr_region_allocation_bytes_, request_bytes), available_bytes);
  bytes = std::max(bytes - bytes % granularity, floor_bytes);
  size_t bytes_received;
  void* mem_addr = sub_allocator_->Alloc(alignment, bytes, &bytes_received);
  if (mem_addr == nullptr) {
    static constexpr float kBackpedalFactor = 0.9;

    // Try allocating less memory, stepping down in whole granules so that a
    // retry is never padded back up to a size that already failed.
    while (mem_addr == nullptr) {
      size_t backpedal_bytes = static_cast<size_t>(bytes * kBackpedalFactor);
      backpedal_bytes -= backpedal_bytes % granularity;
      // Force strict progress so a persistently failing sub-allocator cannot
      // make this loop spin forever. bytes >= floor_bytes >= granularity here.
      if (backpedal_bytes >= bytes) {
        backpedal_bytes = bytes - granularity;
      }
      if (backpedal_bytes < floor_bytes) {
        return false;
      }
      bytes = backpedal_bytes;
      mem_addr = sub_allocator_->Alloc(alignment, bytes, &bytes_received);
    }
  }

  if (opts_.enable_spatial_partitioning && bytes_received > available_bytes) {
    sub_allocator_->Free(mem_addr, bytes_received);
    return false;
  }
  if (may_complete_tail) {
    // The minimum above may describe a different region. Check the actual
    // address, including alignment padding even when we got the full request.
    // SupportsCoalescing does not promise adjacency.
    const AllocationRegion* extended = region_manager_.RegionEndingAt(mem_addr);
    const size_t padding =
        LowEndAlignmentPadding(absl::bit_cast<uintptr_t>(mem_addr), alignment);
    const bool fits = extended != nullptr
                          ? TailExtensionBytes(*extended, alignment,
                                               rounded_bytes) <= bytes_received
                          : padding <= bytes_received &&
                                rounded_bytes <= bytes_received - padding;
    if (!fits) {
      sub_allocator_->Free(mem_addr, bytes_received);
      return false;
    }
  }
  if (initial_spatial_region) {
    spatial_region_start_ = absl::bit_cast<uintptr_t>(mem_addr);
    // The lower end is confined to what was actually obtained. Ranks that end
    // up with different initial sizes keep identical collective offsets from
    // the base, but their collective capacity differs.
    spatial_region_bytes_ = bytes_received;
    if (bytes_received < opts_.initial_region_bytes) {
      LOG(WARNING) << Name() << ": initial shared region is "
                   << strings::HumanReadableNumBytes(bytes_received)
                   << " instead of the configured "
                   << strings::HumanReadableNumBytes(opts_.initial_region_bytes)
                   << "; collective (lower-end) capacity is limited to it.";
    }
    // After preallocation, use BFC's normal growth sizing (starting at 2 MiB,
    // capped by max_region_bytes_).
    curr_region_allocation_bytes_ =
        std::min(max_region_bytes_, size_t{2 << 20});
  } else if (!increased_allocation &&
             bytes_received >= curr_region_allocation_bytes_) {
    // Only double the next region target when the full target was obtained
    // (not clamped by `available_bytes`, backpedaled, or capped by the
    // suballocator), saturating at `max_region_bytes_` to prevent `size_t`
    // overflow and honor `Options::max_region_bytes`.
    curr_region_allocation_bytes_ =
        curr_region_allocation_bytes_ <= max_region_bytes_ / 2
            ? curr_region_allocation_bytes_ * 2
            : max_region_bytes_;
  }

  CHECK_EQ(absl::bit_cast<uintptr_t>(mem_addr) & (kMinAllocationSize - 1), 0)
      << "SubAllocator must return memory aligned to at least "
      << kMinAllocationSize << " bytes, got " << mem_addr;

  VLOG(1) << "Extending allocation by "
          << strings::HumanReadableNumBytes(bytes_received) << " bytes for "
          << Name() << ".";

  *stats_.pool_bytes += bytes_received;
  *stats_.peak_pool_bytes =
      std::max(*stats_.pool_bytes, *stats_.peak_pool_bytes);
  VLOG(1) << "Total allocated bytes: "
          << strings::HumanReadableNumBytes(*stats_.pool_bytes);

  VLOG(1) << "Allocated memory at " << mem_addr << " to "
          << static_cast<void*>(static_cast<char*>(mem_addr) + bytes_received);

  AllocationRegion* maybe_extended_region = nullptr;
  if (coalesce_regions_) {
    maybe_extended_region =
        region_manager_.AddOrExtendAllocationRegion(mem_addr, bytes_received);
  } else {
    region_manager_.AddAllocationRegion(mem_addr, bytes_received);
  }

  // Create one large chunk for the whole memory space that will
  // be chunked later.
  ChunkHandle h = AllocateChunk();
  BFCAllocator::Chunk* c = ChunkFromHandle(h);
  c->ptr = mem_addr;
  c->size = bytes_received;
  c->allocation_id = -1;
  c->prev = kInvalidChunkHandle;
  c->next = kInvalidChunkHandle;
  c->freed_at_count = 0;
  c->tag = opts_.enable_spatial_partitioning && !first_region ? ChunkTag::kUpper
                                                              : free_chunk_tag_;
  c->allocation_annotation.reset();

  region_manager_.set_handle(c->ptr, h);

  // If the region was extended, link the new chunk after its previous tail.
  // The region's end_ptr has already moved, so check against mem_addr.
  if (maybe_extended_region != nullptr) {
    ChunkHandle prev = maybe_extended_region->tail();
    BFCAllocator::Chunk* prev_chunk = ChunkFromHandle(prev);
    DCHECK_EQ(prev_chunk->next, kInvalidChunkHandle);
    DCHECK_EQ(static_cast<void*>(static_cast<char*>(prev_chunk->ptr) +
                                 prev_chunk->size),
              mem_addr);
    c->prev = prev;
    prev_chunk->next = h;
  }
  // Whether appended or in a new region, the new chunk is now the last one.
  region_manager_.set_tail(c->ptr, h);

  // Maybe merge adjacent chunks and insert the chunk into the right free
  // structure. Contiguous spatial extensions can merge with the central gap;
  // lower-end allocations still obey the initial region limit.
  InsertFreeChunk(TryToCoalesce(h, /*ignore_freed_at=*/false));

  return true;
}

BFCAllocator::ChunkHandle BFCAllocator::AllocateChunk() {
  if (unused_chunk_handle_head_ != kInvalidChunkHandle) {
    ChunkHandle h = unused_chunk_handle_head_;
    Chunk* c = ChunkFromHandle(h);
    unused_chunk_handle_head_ = c->next;
    return h;
  }
  ChunkHandle h = chunks_.size();
  chunks_.resize(h + 1);
  return h;
}

void BFCAllocator::DeallocateChunk(ChunkHandle h) {
  Chunk* c = ChunkFromHandle(h);
  c->allocation_id = -1;
  c->bin_num = kInvalidBinNum;
  c->allocation_annotation.reset();
  c->next = unused_chunk_handle_head_;
  unused_chunk_handle_head_ = h;
}

void* BFCAllocator::AllocateRawInternalWithRetry(
    size_t alignment, size_t num_bytes,
    const AllocationAttributes& allocation_attr) {
  // Fast path: Try once to allocate without getting the retry_helper_ involved
  uint64_t freed_by_count = 0;
  if (allocation_attr.freed_by_func != nullptr) {
    freed_by_count = (*allocation_attr.freed_by_func)();
  }

  void* r = AllocateRawInternal(alignment, num_bytes, false, freed_by_count,
                                allocation_attr.allocation_end);
  if (ABSL_PREDICT_TRUE(r != nullptr)) {
    return r;
  }

  static const int64_t kMaxMillisToWait = 10000;  // 10 seconds
  r = retry_helper_.AllocateRaw(
      [this, &allocation_attr](size_t a, size_t nb, bool v) {
        uint64_t freed_by_count = 0;
        if (allocation_attr.freed_by_func != nullptr) {
          freed_by_count = (*allocation_attr.freed_by_func)();
        }
        return AllocateRawInternal(a, nb, v, freed_by_count,
                                   allocation_attr.allocation_end);
      },
      kMaxMillisToWait, alignment, num_bytes);
  return r;
}

void* BFCAllocator::AllocateRaw(size_t alignment, size_t num_bytes,
                                const AllocationAttributes& allocation_attr) {
  VLOG(3) << "AllocateRaw " << Name() << " " << num_bytes
          << " alignment=" << alignment;
  // Only spatially partitioned allocators serve upper-end requests; everything
  // else must leave allocation_end at its kLower default. This lets the
  // allocation path skip partitioning branches: with allocation_end always
  // kLower, requests only ever land in AllocateChunkFromLowEnd.
  DCHECK(opts_.enable_spatial_partitioning ||
         allocation_attr.allocation_end == AllocationEnd::kLower);
  void* result = [&] {
    if (!opts_.allow_retry_on_failure || !allocation_attr.retry_on_failure) {
      // If we have globally disabled retry-on-failure and fail to allocate an
      // "important" alloc, we want to print a log, because the program may be
      // about to fail due to OOM.
      //
      // Bit of a hack: We deem "important" allocs as those which are retryable.
      // In TF, *non*-retryable allocations are usually those which we can
      // tolerate failing.  For example, we allocate convolution scratch memory
      // as non-retryable; if it fails, we'll just use a fallback algorithm that
      // uses no scratch.
      static std::atomic<int32_t> log_counter{0};
      constexpr int kMaxFailureLogs = 10;
      bool dump_log_on_failure =
          (/*retry is globally disabled*/ !opts_.allow_retry_on_failure &&
           /*alloc is "important"*/ allocation_attr.retry_on_failure &&
           log_counter.load(std::memory_order_relaxed) < kMaxFailureLogs) ||
          VLOG_IS_ON(2);

      uint64_t freed_by_count = 0;
      if (allocation_attr.freed_by_func != nullptr) {
        freed_by_count = (*allocation_attr.freed_by_func)();
      }
      void* res =
          AllocateRawInternal(alignment, num_bytes, dump_log_on_failure,
                              freed_by_count, allocation_attr.allocation_end);
      if (res == nullptr) {
        int32_t counter_value = log_counter.load(std::memory_order_relaxed);
        if (counter_value < kMaxFailureLogs) {
          log_counter.store(counter_value + 1, std::memory_order_relaxed);
          LOG(WARNING)
              << "Allocator (" << Name() << ") ran out of memory trying "
              << "to allocate " << strings::HumanReadableNumBytes(num_bytes)
              << " from the " << allocation_attr.allocation_end << " end"
              << " with freed_by_count=" << freed_by_count << "."
              << (!allocation_attr.retry_on_failure
                      ? " The caller indicates that this is not a failure, but"
                        " this may mean that there could be performance gains "
                        "if more memory were available."
                      : "");
        }
      }
      return res;
    }
    return AllocateRawInternalWithRetry(alignment, num_bytes, allocation_attr);
  }();
  VLOG(3) << "AllocateRaw " << Name() << "  " << num_bytes << " " << result;
  VLOG(4) << "[mem-debug] AllocateRaw," << Name() << "," << num_bytes << ","
          << result << "," << tsl::CurrentStackTrace();
  return result;
}

size_t BFCAllocator::RoundedBytes(size_t bytes) {
  size_t rounded_bytes =
      (kMinAllocationSize *
       ((bytes + kMinAllocationSize - 1) / kMinAllocationSize));
  DCHECK_EQ(size_t{0}, rounded_bytes % kMinAllocationSize);
  return rounded_bytes;
}

uintptr_t BFCAllocator::AlignUp(uintptr_t ptr, size_t alignment) {
  CHECK(absl::has_single_bit(alignment))
      << "alignment must be a power of 2, got " << alignment;
  const uintptr_t mask = static_cast<uintptr_t>(alignment) - 1;
  return (ptr + mask) & ~mask;
}

uintptr_t BFCAllocator::AlignDown(uintptr_t ptr, size_t alignment) {
  CHECK(absl::has_single_bit(alignment))
      << "alignment must be a power of 2, got " << alignment;
  const uintptr_t mask = static_cast<uintptr_t>(alignment) - 1;
  return ptr & ~mask;
}

size_t BFCAllocator::LowEndAlignmentPadding(uintptr_t chunk_start,
                                            size_t alignment) {
  return RoundedBytes(AlignUp(chunk_start, alignment) - chunk_start);
}

uintptr_t BFCAllocator::HighEndAlignedStart(uintptr_t chunk_start,
                                            size_t chunk_size,
                                            size_t rounded_bytes,
                                            size_t alignment) {
  if (ABSL_PREDICT_FALSE(chunk_size < rounded_bytes)) {
    return 0;
  }
  return AlignDown(chunk_start + chunk_size - rounded_bytes, alignment);
}

bool BFCAllocator::DeallocateFreeRegions(size_t rounded_bytes)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_) {
  // Do nothing if garbage collection is off.
  if (!opts_.garbage_collection) {
    return false;
  }

  // Searching for free regions.
  absl::flat_hash_set<void*> free_region_ptrs;
  size_t total_free_bytes = 0;
  for (const AllocationRegion& region : region_manager_.regions()) {
    ChunkHandle h = region_manager_.get_handle(region.ptr());
    bool any_use = false;
    while (h != kInvalidChunkHandle) {
      const Chunk* c = ChunkFromHandle(h);
      if (c->in_use()) {
        any_use = true;
        break;
      }
      h = c->next;
    }

    if (!any_use) {
      VLOG(2) << "Found free region with ptr = " << region.ptr();
      free_region_ptrs.insert(region.ptr());
      total_free_bytes += region.memory_size();
    }
  }

  if (total_free_bytes == 0) {
    return false;
  }

  // Rough estimation to check whether deallocation can help.
  size_t available_bytes =
      memory_limit_ - *stats_.pool_bytes + total_free_bytes;
  if (rounded_bytes > available_bytes) {
    return false;
  }

  LOG(WARNING) << "Garbage collection: deallocate free memory regions"
               << " (i.e., allocations) so that we can re-allocate a larger"
               << " region to avoid OOM due to memory fragmentation. If you"
               << " see this message frequently, you are running near the"
               << " threshold of the available device memory and re-allocation"
               << " may incur great performance overhead. You may try smaller"
               << " batch sizes to observe the performance impact."
               << " Set TF_ENABLE_GPU_GARBAGE_COLLECTION=false if you'd like to"
               << " disable this feature.";

  // Deallocate free regions.
  DeallocateRegions(free_region_ptrs);

  return true;
}

void BFCAllocator::DeallocateRegions(
    const absl::flat_hash_set<void*>& region_ptrs)
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_) {
  // Explicitly remove the const qualifier as some compilers disallow passing
  // const_iterator to std::vector::erase(), which is used in
  // RemoveAllocationRegion().
  auto regions =
      const_cast<std::vector<AllocationRegion>*>(&region_manager_.regions());
  auto it = regions->begin();
  while (it != regions->end()) {
    if (!region_ptrs.contains(it->ptr())) {
      ++it;
      continue;
    }

    VLOG(2) << "Deallocate region with ptr = " << it->ptr();
    // Remove all chunk registrations from free structures.
    ChunkHandle h = region_manager_.get_handle(it->ptr());
    while (h != kInvalidChunkHandle) {
      const Chunk* c = ChunkFromHandle(h);
      if (!c->in_use()) {
        RemoveFreeChunk(h);
      }
      auto h_to_delete = h;
      h = c->next;
      DeleteChunk(h_to_delete);
    }

    // Deallocate the memory.
    sub_allocator_->Free(it->ptr(), it->memory_size());
    *stats_.pool_bytes -= it->memory_size();
    it = region_manager_.RemoveAllocationRegion(it);
  }
}

void* BFCAllocator::AllocateRawInternal(size_t alignment, size_t num_bytes,
                                        bool dump_log_on_failure,
                                        uint64_t freed_before,
                                        AllocationEnd allocation_end) {
  if (ABSL_PREDICT_FALSE(num_bytes == 0)) {
    VLOG(2) << "tried to allocate 0 bytes";
    return nullptr;
  }
  if (ABSL_PREDICT_FALSE(num_bytes > std::numeric_limits<size_t>::max() -
                                         (kMinAllocationSize - 1))) {
    VLOG(2) << "allocation size cannot be safely rounded: " << num_bytes;
    return nullptr;
  }
  // First, always allocate memory of at least kMinAllocationSize
  // bytes, and always allocate multiples of kMinAllocationSize bytes
  // so all memory addresses are nicely byte aligned.
  size_t rounded_bytes = RoundedBytes(num_bytes);

  // Alignment must be a power of two and at least kMinAllocationSize so that
  // splitting for alignment always produces kMinAllocationSize-aligned chunks.
  DCHECK(absl::has_single_bit(alignment)) << "alignment must be a power of 2";
  alignment = std::max(alignment, kMinAllocationSize);

  // The BFC allocator tries to find the best fit first.
  BinNum bin_num = BinNumForSize(rounded_bytes);

  absl::MutexLock l(mutex_);
  // Keep the initial shared region's size fixed even if the first request is
  // larger. An upper request can subsequently use Extend's ordinary fallback.
  if (opts_.enable_spatial_partitioning && opts_.allow_growth &&
      region_manager_.regions().empty() &&
      !Extend(alignment, opts_.initial_region_bytes, allocation_end)) {
    return nullptr;
  }
  if (ABSL_PREDICT_FALSE(!timestamped_chunks_.empty())) {
    // Merge timestamped chunks whose counts have become safe for general use.
    MergeTimestampedChunks(0);
  }
  void* ptr = FindChunkPtr(bin_num, rounded_bytes, num_bytes, alignment,
                           freed_before, allocation_end);
  if (ABSL_PREDICT_TRUE(ptr != nullptr)) {
    AddTraceMe("MemoryAllocation", ptr);
    return ptr;
  }

  // Try to extend
  if (Extend(alignment, rounded_bytes, allocation_end)) {
    ptr = FindChunkPtr(bin_num, rounded_bytes, num_bytes, alignment,
                       freed_before, allocation_end);
    if (ptr != nullptr) {
      AddTraceMe("MemoryAllocation", ptr);
      return ptr;
    }
  }

  if ((freed_before == 0) && (!timestamped_chunks_.empty())) {
    // We're unable to satisfy an allocation request without a specific
    // timestamp requirement.  Rather than fail, try merging any held-out
    // timestamped chunks more aggressively until a free chunk of the necessary
    // size is formed.
    if (MergeTimestampedChunks(rounded_bytes)) {
      ptr = FindChunkPtr(bin_num, rounded_bytes, num_bytes, alignment,
                         freed_before, allocation_end);
      if (ptr != nullptr) {
        AddTraceMe("MemoryAllocation", ptr);
        return ptr;
      }
    }
  }

  // Reaching this point means that no chunks can satisfy the request. Also,
  // the unallocated bytes cannot satisfy the request. Before giving up, let's
  // try deallocating free regions so that suballocator can combine them with
  // the unallocated bytes and form a larger region.
  if (DeallocateFreeRegions(rounded_bytes) &&
      Extend(alignment, rounded_bytes, allocation_end)) {
    ptr = FindChunkPtr(bin_num, rounded_bytes, num_bytes, alignment,
                       freed_before, allocation_end);
    if (ptr != nullptr) {
      AddTraceMe("MemoryAllocation", ptr);
      return ptr;
    }
  }

  // We searched all bins for an existing free chunk to use and
  // couldn't find one.  This means we must have run out of memory,
  // Dump the memory log for analysis.
  MaybeWriteMemoryMap();
  if (dump_log_on_failure) {
    LOG(WARNING)
        << "Allocator (" << Name() << ") ran out of memory trying "
        << "to allocate " << strings::HumanReadableNumBytes(num_bytes)
        << " (rounded to " << rounded_bytes << ")"
        << " from the " << allocation_end << " end requested by op "
        << tsl::profiler::ScopedMemoryDebugAnnotation::CurrentAnnotation()
               .pending_op_name
        << "\nIf this is caused by memory fragmentation, the environment "
        << "variable 'TF_GPU_ALLOCATOR=cuda_malloc_async' may improve "
        << "the situation.\nCurrent allocation summary follows.";
    DumpMemoryLog(rounded_bytes, allocation_end);
    LOG(WARNING) << RenderOccupancy();
  }
  return nullptr;
}

size_t BFCAllocator::LargestBinnedFreeChunk() {
  for (int i = kNumBins - 1; i >= 0; i--) {
    if (!BinFromIndex(i)->free_chunks.empty()) {
      return ChunkFromHandle(*BinFromIndex(i)->free_chunks.rbegin())->size;
    }
  }
  return 0;
}

size_t BFCAllocator::LargestBinnedFreeChunk(AllocationEnd allocation_end) {
  ChunkTag tag = ChunkTagOf(allocation_end);
  for (int i = kNumBins - 1; i >= 0; i--) {
    Bin* b = BinFromIndex(i);
    for (auto it = b->free_chunks.rbegin(); it != b->free_chunks.rend(); ++it) {
      const Chunk* chunk = ChunkFromHandle(*it);
      if (chunk->tag == tag) {
        return chunk->size;
      }
    }
  }
  return 0;
}

size_t BFCAllocator::LargestFreeChunk() {
  size_t largest = LargestBinnedFreeChunk();
  if (central_gap_ != kInvalidChunkHandle) {
    largest = std::max(largest, ChunkFromHandle(central_gap_)->size);
  }
  return largest;
}

double BFCAllocator::GetFragmentation() {
  int64_t bytes_available = *stats_.pool_bytes - stats_.bytes_in_use;
  DCHECK_GE(bytes_available, 0);
  size_t largest_free_chunk = LargestFreeChunk();
  return static_cast<double>(bytes_available -
                             static_cast<int64_t>(largest_free_chunk)) /
         bytes_available;
}

void BFCAllocator::AddTraceMe(absl::string_view traceme_name, const void* ptr) {
  BFCAllocator::Chunk* chunk = ChunkFromHandle(region_manager_.get_handle(ptr));
  AddTraceMe(traceme_name, chunk->ptr, chunk->requested_size, chunk->size);
}

void BFCAllocator::AddTraceMe(absl::string_view traceme_name,
                              const void* chunk_ptr, int64_t req_bytes,
                              int64_t alloc_bytes) {
  tsl::profiler::TraceMe::InstantActivity(
      [this, traceme_name, chunk_ptr, req_bytes,
       alloc_bytes]() ABSL_NO_THREAD_SAFETY_ANALYSIS {
        int64_t bytes_available =
            memory_limit_ - stats_.bytes_reserved - stats_.bytes_in_use;
        const auto& annotation =
            tsl::profiler::ScopedMemoryDebugAnnotation::CurrentAnnotation();
        return tsl::profiler::TraceMeEncode(
            traceme_name, {{"allocator_name", name_},
                           {"bytes_reserved", stats_.bytes_reserved},
                           {"bytes_allocated", stats_.bytes_in_use},
                           {"bytes_available", bytes_available},
                           {"fragmentation", GetFragmentation()},
                           {"peak_bytes_in_use", stats_.peak_bytes_in_use},
                           {"requested_bytes", req_bytes},
                           {"allocation_bytes", alloc_bytes},
                           {"addr", absl::bit_cast<uintptr_t>(chunk_ptr)},
                           {"tf_op", annotation.pending_op_name},
                           {"id", annotation.pending_step_id},
                           {"region_type", annotation.pending_region_type},
                           {"data_type", annotation.pending_data_type},
                           {"shape", annotation.pending_shape_func != nullptr
                                         ? annotation.pending_shape_func(0)
                                         : std::string()}});
      },
      /*level=*/tsl::profiler::TraceMeLevel::kInfo,
      /*filter_mask=*/kDefaultMemoryFilterMask);
}

void* BFCAllocator::FindChunkPtr(BinNum bin_num, size_t rounded_bytes,
                                 size_t num_bytes, size_t alignment,
                                 uint64_t freed_before,
                                 AllocationEnd allocation_end) {
  // Spatial partitioning keeps three contiguous spans by address:
  //
  //   [ kLower (grows up) ][ kCentralGap ][ kUpper (grows down) ]
  //
  // A request first reuses a free hole with its own tag from the size bins.
  // Only if no same-tag hole fits does it carve from the one central gap.
  // With exact gap splitting, an end's placements are independent of the other
  // end's activity unless the gap cannot satisfy a request. Heuristic gap
  // splitting can make chunk sizes depend on the other end through the gap
  // size.
  if (void* ptr = FindTaggedChunkPtr(bin_num, rounded_bytes, num_bytes,
                                     alignment, freed_before, allocation_end)) {
    return ptr;
  }
  return FindChunkPtrInCentralGap(rounded_bytes, num_bytes, alignment,
                                  freed_before, allocation_end);
}

void* BFCAllocator::FindTaggedChunkPtr(BinNum bin_num, size_t rounded_bytes,
                                       size_t num_bytes, size_t alignment,
                                       uint64_t freed_before,
                                       AllocationEnd allocation_end) {
  const ChunkTag requested_tag = ChunkTagOf(allocation_end);
  for (BinNum bn = bin_num; bn < kNumBins; bn++) {
    Bin* b = BinFromIndex(bn);
    for (ChunkHandle h : b->free_chunks) {
      Chunk* chunk = ChunkFromHandle(h);
      DCHECK(!chunk->in_use());
      if (ABSL_PREDICT_FALSE(chunk->tag != requested_tag)) {
        continue;
      }
      if (ABSL_PREDICT_FALSE(freed_before > 0) &&
          freed_before < chunk->freed_at_count) {
        continue;
      }
      const uintptr_t chunk_start = absl::bit_cast<uintptr_t>(chunk->ptr);
      if (ABSL_PREDICT_FALSE(allocation_end == AllocationEnd::kUpper)) {
        const uintptr_t aligned_start = HighEndAlignedStart(
            chunk_start, chunk->size, rounded_bytes, alignment);
        if (ABSL_PREDICT_FALSE(aligned_start < chunk_start)) {
          continue;
        }
      } else {
        const size_t align_padding =
            LowEndAlignmentPadding(chunk_start, alignment);
        if (ABSL_PREDICT_FALSE(chunk->size < rounded_bytes + align_padding)) {
          continue;
        }
      }
      RemoveFreeChunkFromBin(h);
      return allocation_end == AllocationEnd::kUpper
                 ? AllocateChunkFromHighEnd(h, rounded_bytes, num_bytes,
                                            alignment)
                 : AllocateChunkFromLowEnd(h, rounded_bytes, num_bytes,
                                           alignment);
    }
  }

  return nullptr;
}

void* BFCAllocator::FindChunkPtrInCentralGap(size_t rounded_bytes,
                                             size_t num_bytes, size_t alignment,
                                             uint64_t freed_before,
                                             AllocationEnd allocation_end) {
  if (ABSL_PREDICT_FALSE(central_gap_ == kInvalidChunkHandle)) {
    return nullptr;
  }

  ChunkHandle h = central_gap_;
  Chunk* chunk = ChunkFromHandle(h);
  DCHECK(!chunk->in_use());
  DCHECK_EQ(chunk->tag, ChunkTag::kCentralGap);
  if (ABSL_PREDICT_FALSE(freed_before > 0) &&
      freed_before < chunk->freed_at_count) {
    return nullptr;
  }

  const uintptr_t chunk_start = absl::bit_cast<uintptr_t>(chunk->ptr);
  if (ABSL_PREDICT_FALSE(allocation_end == AllocationEnd::kUpper)) {
    const uintptr_t aligned_start =
        HighEndAlignedStart(chunk_start, chunk->size, rounded_bytes, alignment);
    if (ABSL_PREDICT_FALSE(aligned_start < chunk_start)) {
      return nullptr;
    }
  } else {
    const size_t align_padding = LowEndAlignmentPadding(chunk_start, alignment);
    size_t available = chunk->size;
    if (opts_.allow_growth) {
      // Coalescing may grow the gap into the extension. Only its prefix within
      // the initial shared region is available to the lower end.
      const uintptr_t offset = chunk_start - spatial_region_start_;
      if (offset >= spatial_region_bytes_) {
        return nullptr;
      }
      available = std::min(available, spatial_region_bytes_ - offset);
    }
    if (ABSL_PREDICT_FALSE(align_padding > available ||
                           rounded_bytes > available - align_padding)) {
      return nullptr;
    }
  }

  RemoveFreeChunk(h);
  return allocation_end == AllocationEnd::kUpper
             ? AllocateChunkFromHighEnd(h, rounded_bytes, num_bytes, alignment)
             : AllocateChunkFromLowEnd(h, rounded_bytes, num_bytes, alignment);
}

bool BFCAllocator::ShouldSplitChunk(size_t chunk_size, size_t rounded_bytes,
                                    size_t alignment_padding) const {
  DCHECK_LE(alignment_padding, chunk_size);
  const size_t aligned_size = chunk_size - alignment_padding;
  // After excluding the unavoidable alignment prefix, split if the remainder
  // is at least as large as the request (so another similar request could use
  // it), or retaining it as padding would reach the internal-fragmentation
  // threshold. Otherwise, kRetainPadding keeps the aligned portion together
  // until the allocation is freed; see SplitPolicy for the lifetime tradeoff.
  return aligned_size >= rounded_bytes * 2 ||
         static_cast<int64_t>(aligned_size) -
                 static_cast<int64_t>(rounded_bytes) >=
             max_internal_fragmentation_bytes_;
}

void* BFCAllocator::AllocateChunkFromLowEnd(ChunkHandle h, size_t rounded_bytes,
                                            size_t num_bytes,
                                            size_t alignment) {
  Chunk* chunk = ChunkFromHandle(h);

  // If alignment requires it, split off the unaligned prefix as a separate free
  // chunk. For a central-gap carve, that prefix falls below the new lower
  // allocation and therefore becomes a lower-owned interior hole.
  uintptr_t ptr_int = absl::bit_cast<uintptr_t>(chunk->ptr);
  const size_t align_padding = LowEndAlignmentPadding(ptr_int, alignment);
  if (ABSL_PREDICT_FALSE(align_padding > 0)) {
    SplitChunk(h, align_padding);
    chunk = ChunkFromHandle(h);
    ChunkHandle aligned_h = chunk->next;
    RemoveFreeChunk(aligned_h);
    chunk->tag = ChunkTag::kLower;
    InsertFreeChunk(h);
    h = aligned_h;
    chunk = ChunkFromHandle(h);
  }

  // Select the splitting policy for the source: an owned hole or the central
  // gap. Any free trailing remainder keeps the source chunk's tag;
  // kRetainPadding may instead keep that remainder as allocation padding.
  const AllocationPolicy& policy = opts_.lower_end_policy;
  const bool split_exactly =
      (chunk->tag == ChunkTag::kCentralGap
           ? policy.gap_split_policy
           : policy.hole_split_policy) == SplitPolicy::kExact;
  size_t available = chunk->size;
  if (opts_.enable_spatial_partitioning && opts_.allow_growth) {
    const uintptr_t offset =
        absl::bit_cast<uintptr_t>(chunk->ptr) - spatial_region_start_;
    DCHECK_LT(offset, spatial_region_bytes_);
    available = std::min(available, spatial_region_bytes_ - offset);
  }
  // Apply the lower policy to its eligible capacity only. Even heuristic
  // padding must stop at the fixed lower-end limit; the suffix remains free
  // for upper allocations, which may span physical mapping boundaries.
  const size_t allocation_size =
      split_exactly || ShouldSplitChunk(available, rounded_bytes)
          ? rounded_bytes
          : available;
  if (chunk->size > allocation_size) {
    SplitChunk(h, allocation_size);
    chunk = ChunkFromHandle(h);  // Update chunk pointer in case it moved.
  }

  // The in-use chunk gets the lower tag.
  chunk->tag = ChunkTag::kLower;
  FinishChunkAllocation(chunk, num_bytes);
  return chunk->ptr;
}

void* BFCAllocator::AllocateChunkFromHighEnd(ChunkHandle h,
                                             size_t rounded_bytes,
                                             size_t num_bytes,
                                             size_t alignment) {
  Chunk* chunk = ChunkFromHandle(h);
  uintptr_t chunk_start = absl::bit_cast<uintptr_t>(chunk->ptr);

  const AllocationPolicy& policy = opts_.upper_end_policy;
  const bool split_exactly =
      (chunk->tag == ChunkTag::kCentralGap
           ? policy.gap_split_policy
           : policy.hole_split_policy) == SplitPolicy::kExact;
  uintptr_t aligned_start =
      HighEndAlignedStart(chunk_start, chunk->size, rounded_bytes, alignment);
  CHECK_GE(aligned_start, chunk_start);  // Crash OK

  // For heuristic splitting, first check whether the aligned portion can be
  // taken whole. Exclude any unavoidable alignment prefix from the decision,
  // just as the lower-end path does. Otherwise carve from the high end.
  if (!split_exactly) {
    const size_t align_padding = LowEndAlignmentPadding(chunk_start, alignment);
    if (!ShouldSplitChunk(chunk->size, rounded_bytes, align_padding)) {
      aligned_start = chunk_start + align_padding;
    }
  }
  const size_t prefix_size = aligned_start - chunk_start;

  // Split off everything below the aligned start as a free prefix, so the
  // allocation lands at the high end of the chunk and grows downward. For a
  // central-gap carve, this prefix remains the central gap.
  if (ABSL_PREDICT_TRUE(prefix_size > 0)) {
    SplitChunk(h, prefix_size);
    ChunkHandle aligned_h = ChunkFromHandle(h)->next;
    RemoveFreeChunk(aligned_h);
    InsertFreeChunk(h);
    h = aligned_h;
    chunk = ChunkFromHandle(h);
  }

  // kExact leaves every suffix free; kRetainPadding may keep a small alignment
  // suffix as allocation padding. A free suffix is above the upper allocation,
  // even when carving the central gap, so it must be upper-owned. Set the tag
  // before splitting so the suffix inherits kUpper instead of kCentralGap.
  chunk->tag = ChunkTag::kUpper;
  if (split_exactly ? chunk->size > rounded_bytes
                    : ShouldSplitChunk(chunk->size, rounded_bytes)) {
    SplitChunk(h, rounded_bytes);
    chunk = ChunkFromHandle(h);
  }

  FinishChunkAllocation(chunk, num_bytes);
  return chunk->ptr;
}

void BFCAllocator::FinishChunkAllocation(Chunk* chunk, size_t num_bytes) {
  // The requested size of the returned chunk is what the user has allocated.
  chunk->requested_size = num_bytes;
  // Assign a unique id and increment the id counter, marking the chunk as being
  // in use.
  chunk->allocation_id = next_allocation_id_++;
  ScopedAllocationTrace::Snapshot allocation_annotation =
      ScopedAllocationTrace::Current();
  if (allocation_annotation.frames.empty()) {
    chunk->allocation_annotation.reset();
  } else {
    chunk->allocation_annotation = std::move(allocation_annotation);
  }

  // Update stats.
  ++stats_.num_allocs;
  stats_.bytes_in_use += chunk->size;
  if (stats_.bytes_in_use > stats_.peak_bytes_in_use) {
    VLOG(2) << "New Peak memory usage of " << stats_.bytes_in_use
            << " bytes for " << Name();
  }
  stats_.peak_bytes_in_use =
      std::max(stats_.peak_bytes_in_use, stats_.bytes_in_use);
  stats_.peak_allocated_bytes = std::max(
      stats_.peak_allocated_bytes, stats_.bytes_in_use + stats_.bytes_reserved);
  stats_.largest_alloc_size =
      std::max<std::size_t>(stats_.largest_alloc_size, chunk->size);

#ifdef TENSORFLOW_MEM_DEBUG
  if (ShouldRecordOpName()) {
    const auto& annotation =
        profiler::ScopedMemoryDebugAnnotation::CurrentAnnotation();
    if (!annotation.pending_op_name.empty()) {
      chunk->op_name = annotation.pending_op_name;
    } else {
      LOG(INFO) << "missing pending_op_name for " << Name() << "\n"
                << CurrentStackTrace();
      chunk->op_name = nullptr;
    }
    chunk->action_count = ++action_counter_;
    chunk->step_id = annotation.pending_step_id;
    int slot = chunk->action_count % MEM_DEBUG_SIZE_HISTORY_SIZE;
    size_history_[slot] = stats_.bytes_in_use;
  }
#endif

  VLOG(4) << "Returning: " << chunk->ptr;
  if (VLOG_IS_ON(4)) {
    LOG(INFO) << "A: " << RenderOccupancy();
  }
}

void BFCAllocator::SplitChunk(BFCAllocator::ChunkHandle h, size_t num_bytes) {
  // Allocate the new chunk before we do any ChunkFromHandle
  ChunkHandle h_new_chunk = AllocateChunk();

  Chunk* c = ChunkFromHandle(h);
  CHECK(!c->in_use() && (c->bin_num == kInvalidBinNum));

  // Create a new chunk starting num_bytes after c
  BFCAllocator::Chunk* new_chunk = ChunkFromHandle(h_new_chunk);
  new_chunk->ptr = static_cast<void*>(static_cast<char*>(c->ptr) + num_bytes);
  region_manager_.set_handle(new_chunk->ptr, h_new_chunk);

  // Set the new sizes of the chunks.
  new_chunk->size = c->size - num_bytes;
  c->size = num_bytes;

  // The new chunk is not in use.
  new_chunk->allocation_id = -1;

  // It inherits the freed time.
  new_chunk->freed_at_count = c->freed_at_count;

  // It inherits the tag; callers update the in-use piece after splitting.
  new_chunk->tag = c->tag;

  new_chunk->allocation_annotation.reset();

  // Maintain the pointers.
  // c <-> c_neighbor becomes
  // c <-> new_chunk <-> c_neighbor
  BFCAllocator::ChunkHandle h_neighbor = c->next;
  new_chunk->prev = h;
  new_chunk->next = h_neighbor;
  c->next = h_new_chunk;
  if (h_neighbor != kInvalidChunkHandle) {
    Chunk* c_neighbor = ChunkFromHandle(h_neighbor);
    c_neighbor->prev = h_new_chunk;
  } else {
    region_manager_.set_tail(new_chunk->ptr, h_new_chunk);
  }

  // Add the newly free chunk to the appropriate free structure.
  InsertFreeChunk(h_new_chunk);
}

void BFCAllocator::DeallocateRaw(void* ptr) {
  VLOG(3) << "DeallocateRaw " << Name() << " "
          << (ptr ? RequestedSize(ptr) : 0);
  VLOG(4) << "[mem-debug] DeallocateRaw," << Name() << ","
          << (ptr ? RequestedSize(ptr) : 0) << "," << ptr << ","
          << tsl::CurrentStackTrace();
  DeallocateRawInternal(ptr);
  retry_helper_.NotifyDealloc();
}

void BFCAllocator::DeallocateRawInternal(void* ptr) {
  if (ptr == nullptr) {
    VLOG(2) << "tried to deallocate nullptr";
    return;
  }
  absl::MutexLock l(mutex_);

  // Find the chunk from the ptr.
  BFCAllocator::ChunkHandle h = region_manager_.get_handle(ptr);
  CHECK(h != kInvalidChunkHandle);
  // Record chunk information before it's freed.
  Chunk* chunk = ChunkFromHandle(h);
  void* chunk_ptr = chunk->ptr;
  int64_t req_bytes = chunk->requested_size;
  int64_t alloc_bytes = chunk->size;

  MarkFree(h);

  // Consider coalescing it.
  if (ABSL_PREDICT_FALSE(timing_counter_ != nullptr)) {
    InsertFreeChunk(h);
    timestamped_chunks_.push_back(h);
  } else {
    InsertFreeChunk(TryToCoalesce(h, false));
  }

  // TraceMe needs to be added after MarkFree and InsertFreeChunk for
  // correct aggregation stats (bytes_in_use, fragmentation).
  AddTraceMe("MemoryDeallocation", chunk_ptr, req_bytes, alloc_bytes);

  if (VLOG_IS_ON(4)) {
    LOG(INFO) << "F: " << RenderOccupancy();
  }
}

BFCAllocator::ChunkTag BFCAllocator::MergedChunkTag(ChunkTag a,
                                                    ChunkTag b) const {
  // Two free holes with the same tag keep that tag (an interior hole still
  // belongs to its end). Any other combination -- a hole merging with the
  // central gap, or lower-end and upper-end holes meeting after the gap is
  // exhausted -- yields a kCentralGap span reusable by either end, subject to
  // its allocation address limit.
  return a == b ? a : ChunkTag::kCentralGap;
}

// Merges h1 and h2 when Chunk(h1)->next is h2 and Chunk(h2)->prev is c1.
// We merge Chunk(h2) into Chunk(h1).
void BFCAllocator::MergeChunks(BFCAllocator::ChunkHandle h1,
                               BFCAllocator::ChunkHandle h2) {
  Chunk* c1 = ChunkFromHandle(h1);
  Chunk* c2 = ChunkFromHandle(h2);
  // We can only merge chunks that are not in use.
  CHECK(!c1->in_use() && !c2->in_use());

  // c1's prev doesn't change, still points to the same ptr, and is
  // still not in use.

  // Fix up neighbor pointers
  //
  // c1 <-> c2 <-> c3 should become
  // c1 <-> c3

  BFCAllocator::ChunkHandle h3 = c2->next;
  c1->next = h3;
  CHECK(c2->prev == h1);
  if (h3 != kInvalidChunkHandle) {
    BFCAllocator::Chunk* c3 = ChunkFromHandle(h3);
    c3->prev = h1;
  } else {
    region_manager_.set_tail(c1->ptr, h1);
  }

  // Set the new size
  c1->size += c2->size;

  // Combine tags: merging with the central gap grows the gap.
  c1->tag = MergedChunkTag(c1->tag, c2->tag);

  // Pick latest free time.
  c1->freed_at_count = std::max(c1->freed_at_count, c2->freed_at_count);

  DeleteChunk(h2);
}

void BFCAllocator::DeleteChunk(ChunkHandle h) {
  // Delete h and cleanup all state
  Chunk* c = ChunkFromHandle(h);
  //  VLOG(4) << "Removing: " << c->ptr;
  region_manager_.erase(c->ptr);
  DeallocateChunk(h);
}

void BFCAllocator::InsertFreeChunk(BFCAllocator::ChunkHandle h) {
  Chunk* c = ChunkFromHandle(h);
  CHECK(!c->in_use() && (c->bin_num == kInvalidBinNum));  // Crash OK
  if (c->tag == ChunkTag::kCentralGap) {
    CHECK_EQ(central_gap_, kInvalidChunkHandle)  // Crash OK
        << "spatial partitioning expects one central gap";
    central_gap_ = h;
    return;
  }
  CHECK_NE(c->tag, ChunkTag::kCentralGap);  // Crash OK
  BinNum bin_num = BinNumForSize(c->size);
  Bin* new_bin = BinFromIndex(bin_num);
  c->bin_num = bin_num;
  new_bin->free_chunks.insert(h);
}

void BFCAllocator::RemoveFreeChunk(BFCAllocator::ChunkHandle h) {
  Chunk* c = ChunkFromHandle(h);
  CHECK(!c->in_use());  // Crash OK
  if (c->tag == ChunkTag::kCentralGap && c->bin_num == kInvalidBinNum) {
    CHECK_EQ(central_gap_, h);  // Crash OK
    central_gap_ = kInvalidChunkHandle;
    return;
  }
  RemoveFreeChunkFromBin(h);
}

void BFCAllocator::ReturnBoundaryChunkToGap(BFCAllocator::ChunkHandle h) {
  if (ABSL_PREDICT_TRUE(free_chunk_tag_ != ChunkTag::kCentralGap)) {
    return;
  }
  Chunk* c = ChunkFromHandle(h);
  CHECK(!c->in_use());  // Crash OK
  // Only the region containing the original shared allocation can have a
  // central gap. That region may extend past the fixed lower-end limit, but
  // separate regions stay upper-owned even if they support coalescing.
  if (opts_.allow_growth) {
    const uintptr_t region_start =
        reinterpret_cast<uintptr_t>(region_manager_.RegionStart(c->ptr));
    if (region_start != spatial_region_start_) {
      return;
    }
  }
  if (ABSL_PREDICT_TRUE(c->tag == ChunkTag::kLower)) {
    ChunkHandle n = c->next;
    if (n == kInvalidChunkHandle ||
        ChunkFromHandle(n)->tag != ChunkTag::kLower) {
      c->tag = ChunkTag::kCentralGap;
    }
  } else if (ABSL_PREDICT_FALSE(c->tag == ChunkTag::kUpper)) {
    ChunkHandle p = c->prev;
    if (p == kInvalidChunkHandle ||
        ChunkFromHandle(p)->tag != ChunkTag::kUpper) {
      c->tag = ChunkTag::kCentralGap;
    }
  }
}

void BFCAllocator::RemoveFreeChunkIterFromBin(
    BFCAllocator::Bin::FreeChunkSet* free_chunks,
    const BFCAllocator::Bin::FreeChunkSet::iterator& citer) {
  ChunkHandle h = *citer;
  Chunk* c = ChunkFromHandle(h);
  CHECK(!c->in_use() && (c->bin_num != kInvalidBinNum));
  free_chunks->erase(citer);
  c->bin_num = kInvalidBinNum;
}

void BFCAllocator::RemoveFreeChunkFromBin(BFCAllocator::ChunkHandle h) {
  Chunk* c = ChunkFromHandle(h);
  CHECK(!c->in_use() && (c->bin_num != kInvalidBinNum));
  CHECK_GT(BinFromIndex(c->bin_num)->free_chunks.erase(h), 0)
      << "Could not find chunk in bin";
  c->bin_num = kInvalidBinNum;
}

void BFCAllocator::MarkFree(BFCAllocator::ChunkHandle h) {
  Chunk* c = ChunkFromHandle(h);
  CHECK(c->in_use() && (c->bin_num == kInvalidBinNum));

  // Mark the chunk as no longer in use.
  c->allocation_id = -1;
  c->allocation_annotation.reset();

  // Optionally record the free time. Timestamped chunks are kept in their
  // original lower/upper tag until they become safe to merge; otherwise a
  // pending boundary free could create a second central gap.
  if (ABSL_PREDICT_FALSE(timing_counter_ != nullptr)) {
    c->freed_at_count = timing_counter_->next();
  } else {
    c->freed_at_count = 0;
  }
  if (ABSL_PREDICT_TRUE(c->freed_at_count == 0)) {
    ReturnBoundaryChunkToGap(h);
  }

  // Updates the stats.
  stats_.bytes_in_use -= c->size;

#ifdef TENSORFLOW_MEM_DEBUG
  if (ShouldRecordOpName()) {
    c->action_count = ++action_counter_;
    int slot = c->action_count % MEM_DEBUG_SIZE_HISTORY_SIZE;
    size_history_[slot] = stats_.bytes_in_use;
  }
#endif
}

BFCAllocator::ChunkHandle BFCAllocator::TryToCoalesce(ChunkHandle h,
                                                      bool ignore_freed_at) {
  Chunk* c = ChunkFromHandle(h);
  if ((!ignore_freed_at) && c->freed_at_count > 0) {
    return h;
  }
  ChunkHandle coalesced_chunk = h;

  // If the next chunk is free, merge it into c and delete it.
  if (c->next != kInvalidChunkHandle && !ChunkFromHandle(c->next)->in_use()) {
    Chunk* n = ChunkFromHandle(c->next);
    if ((n->freed_at_count == 0) || ignore_freed_at) {
      VLOG(4) << "Merging c->next " << n->ptr << " with c " << c->ptr;
      RemoveFreeChunk(c->next);
      MergeChunks(h, c->next);
    }
  }

  // If the previous chunk is free, merge c into it and delete c.
  if (c->prev != kInvalidChunkHandle && !ChunkFromHandle(c->prev)->in_use()) {
    Chunk* n = ChunkFromHandle(c->prev);
    if ((n->freed_at_count == 0) || ignore_freed_at) {
      VLOG(4) << "Merging c " << c->ptr << " into c->prev " << n->ptr;
      coalesced_chunk = c->prev;
      RemoveFreeChunk(c->prev);
      MergeChunks(c->prev, h);
    }
  }

  return coalesced_chunk;
}

void BFCAllocator::SetSafeFrontier(uint64_t count) {
  uint64_t current = safe_frontier_.load(std::memory_order_relaxed);
  while (count > current) {
    if (safe_frontier_.compare_exchange_strong(current, count)) {
      retry_helper_.NotifyDealloc();
      return;
    }
    current = safe_frontier_.load(std::memory_order_relaxed);
  }
}

bool BFCAllocator::MergeTimestampedChunks(size_t required_bytes) {
  VLOG(1) << "MergeTimestampedChunks queue_len=" << timestamped_chunks_.size()
          << " required_bytes=" << required_bytes;
  bool satisfied = (required_bytes == 0);
  std::vector<void*> to_merge;
  std::deque<ChunkHandle> new_ts_queue;
  while (!timestamped_chunks_.empty()) {
    ChunkHandle h = timestamped_chunks_.front();
    timestamped_chunks_.pop_front();
    DCHECK_NE(h, kInvalidChunkHandle);
    Chunk* c = ChunkFromHandle(h);
    // It's possible this chunk has already been merged so refetch and retest
    // the handle.
    h = region_manager_.get_handle(c->ptr);
    if (h == kInvalidChunkHandle) {
      continue;
    }
    if (c->in_use() || (c->bin_num == kInvalidBinNum)) {
      // This chunk has already been reallocated.
      continue;
    }
    if (c->freed_at_count == 0) {
      to_merge.push_back(c->ptr);
      continue;
    }
    // Chunk should be free and assigned to a bin.
    DCHECK_NE(c->bin_num, kInvalidBinNum);
    if (c->freed_at_count < safe_frontier_) {
      c->freed_at_count = 0;
      to_merge.push_back(c->ptr);
    } else if (required_bytes > 0) {
      to_merge.push_back(c->ptr);
    } else {
      new_ts_queue.push_back(h);
    }
  }
  DCHECK(timestamped_chunks_.empty());
  std::swap(timestamped_chunks_, new_ts_queue);

  // At this point all candidate chunks have been moved from timestamped_chunks_
  // to to_merge.  If this is a standard merge (required_bytes == 0) then
  // merge them all, otherwise merge just until a Chunk of the required size
  // is produced.
  for (int ci = 0, end = to_merge.size(); ci < end; ++ci) {
    void* ptr = to_merge[ci];
    // It's possible that the Chunk associated with this memory location got
    // merged and deallocated in a prior iteration so refetch the handle and
    // retest.
    ChunkHandle h = region_manager_.get_handle(ptr);
    if (h == kInvalidChunkHandle) {
      continue;
    }
    if (required_bytes == 0 || !satisfied) {
      Chunk* c = ChunkFromHandle(h);
      DCHECK_NE(c->bin_num, kInvalidBinNum);
      DCHECK(!c->in_use());
      RemoveFreeChunk(h);
      if (c->freed_at_count == 0 || required_bytes > 0) {
        ReturnBoundaryChunkToGap(h);
      }
      ChunkHandle new_h = TryToCoalesce(h, (required_bytes > 0));
      InsertFreeChunk(new_h);
      if (required_bytes > 0) {
        c = ChunkFromHandle(new_h);
        if (new_h != h && c->freed_at_count > 0) {
          timestamped_chunks_.push_back(new_h);
        }
        if (c->size >= required_bytes) {
          satisfied = true;
        }
      }
    } else {
      // We were force merging Chunks with unsafe timestamps, but managed
      // to create a satisfying Chunk so just requeue the rest.
      timestamped_chunks_.push_back(h);
    }
  }
  return satisfied;
}

bool BFCAllocator::TracksAllocationSizes() const { return true; }

size_t BFCAllocator::RequestedSize(const void* ptr) const {
  CHECK(ptr);
  absl::MutexLock l(mutex_);
  BFCAllocator::ChunkHandle h = region_manager_.get_handle(ptr);
  CHECK(h != kInvalidChunkHandle)
      << "Asked for requested size of pointer we never allocated: " << ptr;
  const BFCAllocator::Chunk* c = ChunkFromHandle(h);
  return c->requested_size;
}

size_t BFCAllocator::AllocatedSize(const void* ptr) const {
  absl::MutexLock l(mutex_);
  BFCAllocator::ChunkHandle h = region_manager_.get_handle(ptr);
  CHECK(h != kInvalidChunkHandle)
      << "Asked for allocated size of pointer we never allocated: " << ptr;
  const BFCAllocator::Chunk* c = ChunkFromHandle(h);
  return c->size;
}

int64_t BFCAllocator::AllocationId(const void* ptr) const {
  absl::MutexLock l(mutex_);
  BFCAllocator::ChunkHandle h = region_manager_.get_handle(ptr);
  CHECK(h != kInvalidChunkHandle)
      << "Asked for allocation id of pointer we never allocated: " << ptr;
  const BFCAllocator::Chunk* c = ChunkFromHandle(h);
  return c->allocation_id;
}

namespace {

void RenderRegion(char* rendered, const size_t resolution,
                  const size_t total_render_size, const size_t offset,
                  const void* base_ptr, const void* ptr, const size_t size,
                  const char c) {
  const char* base_ptr_c = static_cast<const char*>(base_ptr);
  const char* ptr_c = static_cast<const char*>(ptr);

  size_t start_location =
      ((ptr_c - base_ptr_c + offset) * resolution) / total_render_size;
  CHECK_GE(start_location, 0);
  CHECK_LT(start_location, resolution);
  size_t end_location =
      ((ptr_c + size - 1 - base_ptr_c + offset) * resolution) /
      total_render_size;
  CHECK_GE(end_location, 0);
  CHECK_LT(end_location, resolution);

  for (size_t i = start_location; i <= end_location; ++i) {
    rendered[i] = c;
  }
}

}  // namespace

std::string BFCAllocator::RenderOccupancy() {
  // Make a buffer for the ASCII-art representation.
  const size_t resolution = 100;

  // Compute the total region size to render over
  size_t total_region_size = 0;
  for (const auto& region : region_manager_.regions()) {
    total_region_size += region.memory_size();
  }

  if (total_region_size == 0) {
    return "<allocator contains no memory>";
  }

  // Start out with everything empty
  std::string rendered(resolution, '_');

  size_t region_offset = 0;
  for (const auto& region : region_manager_.regions()) {
    ChunkHandle h = region_manager_.get_handle(region.ptr());
    // Then render each chunk left to right.
    while (h != kInvalidChunkHandle) {
      Chunk* c = ChunkFromHandle(h);
      if (c->in_use()) {
        // Render the wasted space
        size_t wasted = c->size - c->requested_size;
        if (wasted > 0) {
          RenderRegion(rendered.data(), resolution, total_region_size,
                       region_offset + c->requested_size, region.ptr(), c->ptr,
                       wasted, 'x');
        }
        // Then the occupied space
        RenderRegion(rendered.data(), resolution, total_region_size,
                     region_offset, region.ptr(), c->ptr, c->requested_size,
                     '*');
      }
      h = c->next;
    }
    region_offset += region.memory_size();
  }

  return rendered;
}

void BFCAllocator::DumpMemoryLog(size_t num_bytes,
                                 AllocationEnd allocation_end) {
  const std::array<BinDebugInfo, kNumBins> bin_infos = get_bin_debug_info();
  LOG(INFO) << "BFCAllocator dump for " << Name();
  for (BinNum bin_num = 0; bin_num < kNumBins; bin_num++) {
    Bin* b = BinFromIndex(bin_num);
    const BinDebugInfo& bin_info = bin_infos[bin_num];
    CHECK_EQ(b->free_chunks.size(),
             bin_info.total_chunks_in_bin - bin_info.total_chunks_in_use);

    LOG(INFO) << "Bin (" << b->bin_size
              << "): \tTotal Chunks: " << bin_info.total_chunks_in_bin
              << ", Chunks in use: " << bin_info.total_chunks_in_use << ". "
              << strings::HumanReadableNumBytes(bin_info.total_bytes_in_bin)
              << " allocated for chunks. "
              << strings::HumanReadableNumBytes(bin_info.total_bytes_in_use)
              << " in use in bin. "
              << strings::HumanReadableNumBytes(
                     bin_info.total_requested_bytes_in_use)
              << " client-requested in use in bin.";
  }

  // Find the bin that we would have liked to allocate in, so we
  // can get some further analysis about fragmentation.
  Bin* b = BinForSize(num_bytes);

  LOG(INFO) << "Bin for " << strings::HumanReadableNumBytes(num_bytes)
            << " was " << strings::HumanReadableNumBytes(b->bin_size)
            << ", Chunk State: ";

  for (ChunkHandle h : b->free_chunks) {
    Chunk* c = ChunkFromHandle(h);
    LOG(INFO) << c->DebugString(this, true);
  }

  // Next show the chunks that are in use, and also summarize their
  // number by size.
  std::map<size_t, int> in_use_by_size;
  for (const auto& region : region_manager_.regions()) {
    LOG(INFO) << "Next region of size " << region.memory_size();
    ChunkHandle h = region_manager_.get_handle(region.ptr());
    while (h != kInvalidChunkHandle) {
      const Chunk* c = ChunkFromHandle(h);
      if (c->in_use()) {
        in_use_by_size[c->size]++;
      }
      std::string buf = absl::StrCat(
          (c->in_use() ? "InUse" : "Free "), " at ",
          absl::Hex(absl::bit_cast<uintptr_t>(c->ptr)), " of size ", c->size);
      absl::StrAppend(&buf, " tag ", c->tag);
#ifdef TENSORFLOW_MEM_DEBUG
      if (ShouldRecordOpName()) {
        absl::StrAppend(&buf, " by op ", c->op_name, " action_count ",
                        c->action_count, " step ", c->step_id);
      }
#endif
      if (c->in_use() && c->allocation_annotation.has_value()) {
        absl::StrAppend(
            &buf, " allocation_annotation ",
            AllocationAnnotationSnapshotDebugString(*c->allocation_annotation));
      }
      absl::StrAppend(&buf, " next ", c->next);
      if (timing_counter_) {
        absl::StrAppend(&buf, " freed_at_count ", c->freed_at_count);
      }
      LOG(INFO) << buf;
      h = c->next;
    }
  }

  LOG(INFO) << "     Summary of in-use Chunks by size: ";
  size_t total_bytes = 0;
  for (auto& it : in_use_by_size) {
    LOG(INFO) << it.second << " Chunks of size " << it.first << " totalling "
              << strings::HumanReadableNumBytes(it.first * it.second);
    total_bytes += (it.first * it.second);
  }
  size_t memory_limit = memory_limit_;
  size_t pool_bytes = static_cast<size_t>(*stats_.pool_bytes);
  size_t unallocated_bytes = memory_limit - pool_bytes;
  size_t free_pool_bytes =
      pool_bytes - static_cast<size_t>(stats_.bytes_in_use);
  size_t largest_binned_free_chunk = LargestBinnedFreeChunk();
  size_t largest_compatible_binned_free_chunk =
      LargestBinnedFreeChunk(allocation_end);
  size_t central_gap_bytes = central_gap_ == kInvalidChunkHandle
                                 ? 0
                                 : ChunkFromHandle(central_gap_)->size;
  size_t largest_free_chunk =
      std::max(largest_binned_free_chunk, central_gap_bytes);
  size_t compatible_central_gap_bytes = central_gap_bytes;
  if (central_gap_ != kInvalidChunkHandle && opts_.allow_growth &&
      allocation_end == AllocationEnd::kLower) {
    const uintptr_t offset =
        absl::bit_cast<uintptr_t>(ChunkFromHandle(central_gap_)->ptr) -
        spatial_region_start_;
    compatible_central_gap_bytes =
        offset >= spatial_region_bytes_
            ? 0
            : std::min(central_gap_bytes, spatial_region_bytes_ - offset);
  }
  size_t largest_compatible_free_chunk = std::max(
      largest_compatible_binned_free_chunk, compatible_central_gap_bytes);

  LOG(INFO) << "Sum Total of in-use chunks: "
            << strings::HumanReadableNumBytes(total_bytes);
  LOG(INFO) << "Allocator memory summary: rounded request "
            << strings::HumanReadableNumBytes(num_bytes)
            << ", total free in pool "
            << strings::HumanReadableNumBytes(free_pool_bytes)
            << ", largest free chunk usable by " << allocation_end << " end "
            << strings::HumanReadableNumBytes(largest_compatible_free_chunk)
            << ", unallocated bytes "
            << strings::HumanReadableNumBytes(unallocated_bytes)
            << ", pool size " << strings::HumanReadableNumBytes(pool_bytes)
            << ", pool limit " << strings::HumanReadableNumBytes(memory_limit);
  if (central_gap_ != kInvalidChunkHandle) {
    LOG(INFO) << "Spatial partitioning summary for " << allocation_end
              << " end: central gap "
              << strings::HumanReadableNumBytes(central_gap_bytes)
              << ", largest same-end binned free chunk "
              << strings::HumanReadableNumBytes(
                     largest_compatible_binned_free_chunk)
              << ", largest binned free chunk from any end "
              << strings::HumanReadableNumBytes(largest_binned_free_chunk)
              << ". The central gap is shared by lower/upper allocations "
                 "and is not inserted into a bin.";
  }
  LOG(INFO) << "Allocator region growth hint: next region allocation target "
            << strings::HumanReadableNumBytes(curr_region_allocation_bytes_)
            << (opts_.allow_growth
                    ? " (growth enabled)."
                    : " (growth disabled; fixed-size pool; not an attempted "
                      "allocation).");

  AllocatorStats stats = stats_;
  stats.largest_free_block_bytes = static_cast<int64_t>(largest_free_chunk);
  LOG(INFO) << "Stats: \n" << stats.DebugString();
}

void BFCAllocator::MaybeWriteMemoryMap() {
  const char* gpu_memory_map_file = std::getenv("TF_BFC_MEMORY_DUMP");
  if (gpu_memory_map_file != nullptr) {
    std::unique_ptr<WritableFile> dump_file;
    std::string file_name = absl::StrCat(gpu_memory_map_file, "_", Name(), ".",
                                         Env::Default()->NowMicros());
    absl::Status status =
        Env::Default()->NewWritableFile(file_name, &dump_file);
    if (!status.ok()) {
      LOG(ERROR) << "Failed to open file " << file_name;
      return;
    }
    MemoryDump md = RecordMemoryMapInternal();
    status = dump_file->Append(md.SerializeAsString());
    if (!status.ok()) {
      LOG(ERROR) << "Error on writing to file " << gpu_memory_map_file << ": "
                 << status;
    }
  }
}

MemoryDump BFCAllocator::RecordMemoryMap() {
  absl::MutexLock l(mutex_);
  return RecordMemoryMapInternal();
}

MemoryDump BFCAllocator::RecordMemoryMapInternal() {
  MemoryDump md;
  md.set_allocator_name(Name());

  // Record the general stats
  tensorflow::MemAllocatorStats* mas = md.mutable_stats();
  mas->set_num_allocs(stats_.num_allocs);
  mas->set_bytes_in_use(stats_.bytes_in_use);
  mas->set_peak_bytes_in_use(stats_.peak_bytes_in_use);
  mas->set_largest_alloc_size(stats_.largest_alloc_size);

  // Record summary data for every bin.
  const std::array<BinDebugInfo, kNumBins> bin_infos = get_bin_debug_info();
  for (BinNum bin_num = 0; bin_num < kNumBins; bin_num++) {
    Bin* b = BinFromIndex(bin_num);
    const BinDebugInfo& bin_info = bin_infos[bin_num];
    DCHECK_EQ(b->free_chunks.size(),
              bin_info.total_chunks_in_bin - bin_info.total_chunks_in_use);
    tensorflow::BinSummary* bs = md.add_bin_summary();
    bs->set_bin(bin_num);
    bs->set_total_bytes_in_use(bin_info.total_bytes_in_use);
    bs->set_total_bytes_in_bin(bin_info.total_bytes_in_bin);
    bs->set_total_chunks_in_use(bin_info.total_chunks_in_use);
    bs->set_total_chunks_in_bin(bin_info.total_chunks_in_bin);
  }

  // Record state of every defined Chunk.
  for (const auto& region : region_manager_.regions()) {
    ChunkHandle h = region_manager_.get_handle(region.ptr());
    while (h != kInvalidChunkHandle) {
      const Chunk* c = ChunkFromHandle(h);
      tensorflow::MemChunk* mc = md.add_chunk();
      mc->set_in_use(c->in_use());
      mc->set_address(absl::bit_cast<uintptr_t>(c->ptr));
      mc->set_size(c->size);
      mc->set_requested_size(c->requested_size);
      mc->set_bin(c->bin_num);
#ifdef TENSORFLOW_MEM_DEBUG
      mc->set_op_name(c->op_name ? string(c->op_name) : "UNKNOWN");
      mc->set_step_id(c->step_id);
      mc->set_action_count(c->action_count);
#endif
      if (timing_counter_) {
        mc->set_freed_at_count(c->in_use() ? 0 : c->freed_at_count);
      }
      h = c->next;
    }
  }

  mas->set_fragmentation_metric(GetFragmentation());

#ifdef TENSORFLOW_MEM_DEBUG
  // Record the recent size history
  int history_len = static_cast<int>(std::min(
      action_counter_, static_cast<int64_t>(MEM_DEBUG_SIZE_HISTORY_SIZE)));
  for (int i = action_counter_ - history_len; i < action_counter_; ++i) {
    tensorflow::SnapShot* ss = md.add_snap_shot();
    ss->set_action_count(i);
    int slot = i % MEM_DEBUG_SIZE_HISTORY_SIZE;
    ss->set_size(size_history_[slot]);
  }
#endif

  return md;
}

std::optional<AllocatorStats> BFCAllocator::GetStats() {
  absl::MutexLock l(mutex_);
  AllocatorStats stats = stats_;
  stats.largest_free_block_bytes = static_cast<int64_t>(LargestFreeChunk());
  return stats;
}

bool BFCAllocator::ClearStats() {
  absl::MutexLock l(mutex_);
  stats_.num_allocs = 0;
  stats_.peak_bytes_in_use = stats_.bytes_in_use;
  stats_.peak_allocated_bytes = stats_.bytes_in_use + stats_.bytes_reserved;
  stats_.largest_alloc_size = 0;
  return true;
}

std::array<BFCAllocator::BinDebugInfo, BFCAllocator::kNumBins>
BFCAllocator::get_bin_debug_info() {
  std::array<BinDebugInfo, kNumBins> bin_infos;
  for (const auto& region : region_manager_.regions()) {
    ChunkHandle h = region_manager_.get_handle(region.ptr());
    ChunkHandle last = kInvalidChunkHandle;
    while (h != kInvalidChunkHandle) {
      last = h;
      const Chunk* c = ChunkFromHandle(h);
      if (!c->in_use() && c->tag == ChunkTag::kCentralGap &&
          c->bin_num == kInvalidBinNum) {
        CHECK_EQ(central_gap_, h);  // Crash OK
        h = c->next;
        continue;
      }
      BinNum bin_num = BinNumForSize(c->size);
      BinDebugInfo& bin_info = bin_infos[bin_num];
      bin_info.total_bytes_in_bin += c->size;
      bin_info.total_chunks_in_bin++;
      if (c->in_use()) {
        bin_info.total_bytes_in_use += c->size;
        bin_info.total_requested_bytes_in_use += c->requested_size;
        bin_info.total_chunks_in_use++;
      } else {
        Bin* bin = BinFromIndex(bin_num);
        CHECK_EQ(bin->free_chunks.count(h), 1);
        CHECK_EQ(c->bin_num, bin_num);
      }
      h = c->next;
    }
    DCHECK_EQ(last, region.tail());
  }
  return bin_infos;
}

AllocatorMemoryType BFCAllocator::GetMemoryType() const {
  return sub_allocator_->GetMemoryType();
}

}  // namespace tsl
