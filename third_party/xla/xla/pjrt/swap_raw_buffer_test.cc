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

#include "xla/pjrt/swap_raw_buffer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <numeric>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/future.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_client_options.h"
#include "xla/pjrt/plugin/xla_cpu/xla_cpu_pjrt_client.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/strided_gather.h"
#include "xla/runtime/device_id.h"
#include "xla/tsl/concurrency/async_value.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/framework/bfc_allocator.h"
#include "tsl/platform/mem.h"

namespace xla {
namespace {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::IsEmpty;
using ::testing::NotNull;

constexpr size_t kMiB = 1024 * 1024;
constexpr size_t kSwapChunkSizeBytes = 8 * kMiB;
constexpr size_t kSwapMidChunkSizeBytes = 4 * kMiB;
constexpr size_t kSwapMinChunkSizeBytes = 2 * kMiB;

auto ChunkWithSize(size_t size) {
  return AllOf(Field("data", &SwapChunkStorage::Chunk::data, NotNull()),
               Field("size", &SwapChunkStorage::Chunk::size, size));
}

class AlignedCpuSubAllocator : public tsl::SubAllocator {
 public:
  AlignedCpuSubAllocator()
      : tsl::SubAllocator(/*alloc_visitors=*/{}, /*free_visitors=*/{}) {}

  void* Alloc(size_t alignment, size_t num_bytes,
              size_t* bytes_received) override {
    *bytes_received = num_bytes;
    return tsl::port::AlignedMalloc(num_bytes,
                                    static_cast<std::align_val_t>(alignment));
  }

  void Free(void* ptr, size_t /*num_bytes*/) override {
    tsl::port::AlignedFree(ptr);
  }

  bool SupportsCoalescing() const override { return false; }
};

struct BoundedHostAllocator {
  // Non-owning pointer into `host_allocator` for inspecting BFC stats.
  tsl::BFCAllocator* bfc;
  // Real `BasicHostMemoryAllocator` owning `bfc`.
  std::unique_ptr<BasicHostMemoryAllocator> host_allocator;
};

absl::StatusOr<BoundedHostAllocator> MakeBoundedHostAllocator(
    size_t total_memory_bytes) {
  auto sub_allocator = std::make_unique<AlignedCpuSubAllocator>();
  tsl::BFCAllocator::Options opts = {
      .allow_growth = false,
      .allow_retry_on_failure = false,
      .garbage_collection = false,
      .fragmentation_fraction = 0,
      .enable_spatial_partitioning = false,
  };
  auto bfc = std::make_unique<tsl::BFCAllocator>(
      std::move(sub_allocator), total_memory_bytes, "swap_test_bfc", opts);
  tsl::BFCAllocator* bfc_ptr = bfc.get();
  return BoundedHostAllocator{
      .bfc = bfc_ptr,
      .host_allocator =
          std::make_unique<BasicHostMemoryAllocator>(std::move(bfc)),
  };
}

TEST(SwapRawBufferTest, SwapDeviceEventPromiseForwardsSwapEvents) {
  auto [ready_promise, ready_event] = CreateSwapLinkedEventPromise();
  EXPECT_FALSE(ready_event.async_value()->IsAvailable());
  ready_promise.SetReady();
  EXPECT_TRUE(ready_event.async_value()->IsConcrete());
  EXPECT_TRUE(static_cast<bool>(ready_event.down_cast<SwapEvent>()));

  auto [err_promise, err_event] = CreateSwapLinkedEventPromise();
  err_promise.SetError(absl::InternalError("swap promise error"));
  ASSERT_TRUE(err_event.async_value()->IsError());
  EXPECT_THAT(err_event.async_value()->GetError(),
              StatusIs(absl::StatusCode::kInternal));

  auto [ok_future_promise, ok_future] = MakePromise();
  PjRtDeviceEventRef forwarded_src = ToSwapEvent(std::move(ok_future));
  auto [fwd_promise, fwd_event] = CreateSwapLinkedEventPromise();
  fwd_promise.Set(std::move(forwarded_src));
  EXPECT_FALSE(fwd_event.async_value()->IsAvailable());
  ok_future_promise.Set();
  tsl::BlockUntilReady(fwd_event.async_value());
  EXPECT_TRUE(fwd_event.async_value()->IsConcrete());

  auto [fail_future_promise, fail_future] = MakePromise();
  PjRtDeviceEventRef failed_event = ToSwapEvent(std::move(fail_future));
  fail_future_promise.Set(absl::UnavailableError("future failed"));
  tsl::BlockUntilReady(failed_event.async_value());
  ASSERT_TRUE(failed_event.async_value()->IsError());
  EXPECT_THAT(failed_event.async_value()->GetError(),
              StatusIs(absl::StatusCode::kUnavailable));
}

TEST(SwapRawBufferTest, RejectsInvalidAllocationInputs) {
  EXPECT_THAT(SwapChunkStorage::Allocate(/*total_bytes=*/1024,
                                         /*allocator=*/nullptr, /*numa_node=*/0,
                                         LocalDeviceId(0)),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(
      SwapRawBuffer::Allocate(/*memory_space=*/nullptr,
                              /*on_device_bytes_count=*/1024,
                              /*allocator=*/nullptr, /*numa_node=*/0,
                              LocalDeviceId(0), /*async_work_runner=*/nullptr),
      StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(SwapRawBufferTest,
     ChunkStorageAllocates8MiBChunksWithPowerOfTwoTailAndExactRemainder) {
  ASSERT_OK_AND_ASSIGN(BoundedHostAllocator alloc,
                       MakeBoundedHostAllocator(64 * kMiB));

  ASSERT_OK_AND_ASSIGN(
      SwapChunkStorage empty,
      SwapChunkStorage::Allocate(/*total_bytes=*/0, alloc.host_allocator.get(),
                                 /*numa_node=*/0, LocalDeviceId(0)));
  EXPECT_EQ(empty.total_bytes(), 0);
  EXPECT_THAT(empty.chunks(), IsEmpty());
  EXPECT_EQ(alloc.bfc->GetStats()->bytes_in_use, 0);

  const size_t exact_multiple = 2 * kSwapChunkSizeBytes;
  {
    ASSERT_OK_AND_ASSIGN(
        SwapChunkStorage exact,
        SwapChunkStorage::Allocate(exact_multiple, alloc.host_allocator.get(),
                                   /*numa_node=*/0, LocalDeviceId(0)));
    EXPECT_EQ(exact.total_bytes(), exact_multiple);
    EXPECT_THAT(exact.chunks(),
                ElementsAre(ChunkWithSize(kSwapChunkSizeBytes),
                            ChunkWithSize(kSwapChunkSizeBytes)));
    EXPECT_GT(alloc.bfc->GetStats()->bytes_in_use, 0);
  }
  EXPECT_EQ(alloc.bfc->GetStats()->bytes_in_use, 0);

  const size_t remainder_bytes = 12345;
  const size_t small_remainder = 2 * kSwapChunkSizeBytes + remainder_bytes;
  {
    ASSERT_OK_AND_ASSIGN(
        SwapChunkStorage chunked,
        SwapChunkStorage::Allocate(small_remainder, alloc.host_allocator.get(),
                                   /*numa_node=*/0, LocalDeviceId(0)));
    EXPECT_EQ(chunked.total_bytes(), small_remainder);
    EXPECT_THAT(chunked.chunks(),
                ElementsAre(ChunkWithSize(kSwapChunkSizeBytes),
                            ChunkWithSize(kSwapChunkSizeBytes),
                            ChunkWithSize(remainder_bytes)));
  }
  EXPECT_EQ(alloc.bfc->GetStats()->bytes_in_use, 0);

  // Tail >= 2 MiB is subdivided into decreasing powers of two (4 MiB, 2 MiB)
  // followed by any remaining bytes < 2 MiB.
  const size_t full_tail = kSwapChunkSizeBytes + kSwapMidChunkSizeBytes +
                           kSwapMinChunkSizeBytes + remainder_bytes;
  {
    ASSERT_OK_AND_ASSIGN(
        SwapChunkStorage chunked,
        SwapChunkStorage::Allocate(full_tail, alloc.host_allocator.get(),
                                   /*numa_node=*/0, LocalDeviceId(0)));
    EXPECT_EQ(chunked.total_bytes(), full_tail);
    EXPECT_THAT(chunked.chunks(),
                ElementsAre(ChunkWithSize(kSwapChunkSizeBytes),
                            ChunkWithSize(kSwapMidChunkSizeBytes),
                            ChunkWithSize(kSwapMinChunkSizeBytes),
                            ChunkWithSize(remainder_bytes)));
  }
  EXPECT_EQ(alloc.bfc->GetStats()->bytes_in_use, 0);

  // Exact power-of-two tail without a trailing < 2 MiB remainder, and partial
  // tails selecting only 4 MiB or only 2 MiB.
  const size_t exact_tail =
      kSwapChunkSizeBytes + kSwapMidChunkSizeBytes + kSwapMinChunkSizeBytes;
  {
    ASSERT_OK_AND_ASSIGN(
        SwapChunkStorage chunked,
        SwapChunkStorage::Allocate(exact_tail, alloc.host_allocator.get(),
                                   /*numa_node=*/0, LocalDeviceId(0)));
    EXPECT_EQ(chunked.total_bytes(), exact_tail);
    EXPECT_THAT(chunked.chunks(),
                ElementsAre(ChunkWithSize(kSwapChunkSizeBytes),
                            ChunkWithSize(kSwapMidChunkSizeBytes),
                            ChunkWithSize(kSwapMinChunkSizeBytes)));
  }
  EXPECT_EQ(alloc.bfc->GetStats()->bytes_in_use, 0);

  const size_t mid_and_sub_min =
      kSwapChunkSizeBytes + kSwapMidChunkSizeBytes + kMiB;
  {
    ASSERT_OK_AND_ASSIGN(
        SwapChunkStorage chunked,
        SwapChunkStorage::Allocate(mid_and_sub_min, alloc.host_allocator.get(),
                                   /*numa_node=*/0, LocalDeviceId(0)));
    EXPECT_EQ(chunked.total_bytes(), mid_and_sub_min);
    EXPECT_THAT(chunked.chunks(),
                ElementsAre(ChunkWithSize(kSwapChunkSizeBytes),
                            ChunkWithSize(kSwapMidChunkSizeBytes),
                            ChunkWithSize(kMiB)));
  }
  EXPECT_EQ(alloc.bfc->GetStats()->bytes_in_use, 0);

  const size_t min_only_tail =
      kSwapChunkSizeBytes + kSwapMinChunkSizeBytes + remainder_bytes;
  {
    ASSERT_OK_AND_ASSIGN(
        SwapChunkStorage chunked,
        SwapChunkStorage::Allocate(min_only_tail, alloc.host_allocator.get(),
                                   /*numa_node=*/0, LocalDeviceId(0)));
    EXPECT_EQ(chunked.total_bytes(), min_only_tail);
    EXPECT_THAT(chunked.chunks(),
                ElementsAre(ChunkWithSize(kSwapChunkSizeBytes),
                            ChunkWithSize(kSwapMinChunkSizeBytes),
                            ChunkWithSize(remainder_bytes)));
  }
  EXPECT_EQ(alloc.bfc->GetStats()->bytes_in_use, 0);

  // Buffers smaller than 8 MiB are still subdivided down to 2 MiB, while sizes
  // below 2 MiB stay as a single exact-size chunk.
  const size_t sub_max = kSwapMidChunkSizeBytes + kSwapMinChunkSizeBytes + kMiB;
  {
    ASSERT_OK_AND_ASSIGN(
        SwapChunkStorage chunked,
        SwapChunkStorage::Allocate(sub_max, alloc.host_allocator.get(),
                                   /*numa_node=*/0, LocalDeviceId(0)));
    EXPECT_EQ(chunked.total_bytes(), sub_max);
    EXPECT_THAT(chunked.chunks(),
                ElementsAre(ChunkWithSize(kSwapMidChunkSizeBytes),
                            ChunkWithSize(kSwapMinChunkSizeBytes),
                            ChunkWithSize(kMiB)));
  }
  EXPECT_EQ(alloc.bfc->GetStats()->bytes_in_use, 0);
}

TEST(SwapRawBufferTest,
     ChunkStorageOomReleasesEarlierChunksAndReturnsResourceExhausted) {
  ASSERT_OK_AND_ASSIGN(BoundedHostAllocator alloc,
                       MakeBoundedHostAllocator(kSwapChunkSizeBytes +
                                                kSwapMidChunkSizeBytes + 2048));
  EXPECT_THAT(
      SwapChunkStorage::Allocate(
          kSwapChunkSizeBytes + kSwapMidChunkSizeBytes + kSwapMinChunkSizeBytes,
          alloc.host_allocator.get(), /*numa_node=*/0, LocalDeviceId(0)),
      StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_EQ(alloc.bfc->GetStats()->bytes_in_use, 0);

  EXPECT_THAT(
      SwapChunkStorage::Allocate(
          kSwapChunkSizeBytes + kSwapMidChunkSizeBytes + 4096,
          alloc.host_allocator.get(), /*numa_node=*/0, LocalDeviceId(0)),
      StatusIs(absl::StatusCode::kResourceExhausted));
  EXPECT_EQ(alloc.bfc->GetStats()->bytes_in_use, 0);
}

TEST(SwapRawBufferTest, CopyRawAndSliceSpanMultipleChunks) {
  ASSERT_OK_AND_ASSIGN(BoundedHostAllocator alloc,
                       MakeBoundedHostAllocator(64 * kMiB));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> pjrt_client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(pjrt_client.get());
  SwapMemorySpace swap_space(/*id=*/100,
                             common_client->addressable_devices()[0]);

  const size_t total_bytes = kSwapChunkSizeBytes + kSwapMidChunkSizeBytes +
                             kSwapMinChunkSizeBytes + 777;
  ASSERT_OK_AND_ASSIGN(
      tsl::RCReference<SwapRawBuffer> buffer,
      SwapRawBuffer::Allocate(swap_space.ToCApiPtr(), total_bytes,
                              alloc.host_allocator.get(), /*numa_node=*/0,
                              LocalDeviceId(0),
                              common_client->async_work_runner()));
  EXPECT_EQ(buffer->GetHostPointer(), nullptr);
  EXPECT_EQ(buffer->OpaqueDeviceMemoryDataPointer(), nullptr);
  EXPECT_THAT(
      buffer->storage().chunks(),
      ElementsAre(ChunkWithSize(kSwapChunkSizeBytes),
                  ChunkWithSize(kSwapMidChunkSizeBytes),
                  ChunkWithSize(kSwapMinChunkSizeBytes), ChunkWithSize(777)));

  std::vector<uint8_t> expected(total_bytes);
  std::iota(expected.begin(), expected.end(), uint8_t{0});
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef h2d_event,
      buffer->CopyRawHostToDeviceAndReturnEvent(
          expected.data(), /*offset=*/0, total_bytes, /*dependencies=*/{}));
  tsl::BlockUntilReady(h2d_event.async_value());
  EXPECT_FALSE(h2d_event.async_value()->IsError());

  EXPECT_THAT(buffer->Slice(-1, 16),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(buffer->Slice(0, total_bytes + 1),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // Patch across the 8 MiB -> 4 MiB boundary and the 2 MiB -> remainder
  // boundary (exercising lookups starting inside subdivided tail chunks).
  const int64_t slice_size = 256;
  const int64_t first_slice_offset = kSwapChunkSizeBytes - 64;
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef first_slice,
                       buffer->Slice(first_slice_offset, slice_size));
  EXPECT_EQ(first_slice->OpaqueDeviceMemoryDataPointer(), nullptr);
  std::vector<uint8_t> first_patch(slice_size, 211);
  ASSERT_OK_AND_ASSIGN(PjRtDeviceEventRef first_patch_event,
                       first_slice->CopyRawHostToDeviceAndReturnEvent(
                           first_patch.data(), /*offset=*/0, slice_size));
  tsl::BlockUntilReady(first_patch_event.async_value());
  absl::c_copy(first_patch, expected.begin() + first_slice_offset);

  const int64_t tail_slice_offset = kSwapChunkSizeBytes +
                                    kSwapMidChunkSizeBytes +
                                    kSwapMinChunkSizeBytes - 64;
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef tail_slice,
                       buffer->Slice(tail_slice_offset, slice_size));
  std::vector<uint8_t> tail_patch(slice_size, 173);
  ASSERT_OK_AND_ASSIGN(PjRtDeviceEventRef tail_patch_event,
                       tail_slice->CopyRawHostToDeviceAndReturnEvent(
                           tail_patch.data(), /*offset=*/0, slice_size));
  tsl::BlockUntilReady(tail_patch_event.async_value());
  absl::c_copy(tail_patch, expected.begin() + tail_slice_offset);

  // Read starting directly inside the trailing < 2 MiB remainder chunk.
  const int64_t remainder_read_offset = total_bytes - 100;
  std::vector<uint8_t> remainder_actual(100, 0);
  ASSERT_OK_AND_ASSIGN(PjRtDeviceEventRef remainder_read_event,
                       buffer->CopyRawDeviceToHostAndReturnEvent(
                           remainder_actual.data(), remainder_read_offset,
                           remainder_actual.size(), /*dependencies=*/{}));
  tsl::BlockUntilReady(remainder_read_event.async_value());
  EXPECT_EQ(absl::MakeConstSpan(remainder_actual),
            absl::MakeConstSpan(expected).subspan(remainder_read_offset));

  std::vector<uint8_t> actual(total_bytes, 0);
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef d2h_event,
      buffer->CopyRawDeviceToHostAndReturnEvent(
          actual.data(), /*offset=*/0, total_bytes, /*dependencies=*/{}));
  tsl::BlockUntilReady(d2h_event.async_value());
  EXPECT_EQ(actual, expected);
}

TEST(SwapRawBufferTest, ScheduleCopyToCopiesBetweenSwapBuffers) {
  ASSERT_OK_AND_ASSIGN(BoundedHostAllocator alloc,
                       MakeBoundedHostAllocator(64 * 1024 * 1024));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> pjrt_client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(pjrt_client.get());
  SwapMemorySpace swap_space(/*id=*/100,
                             common_client->addressable_devices()[0]);

  const size_t total_bytes = kSwapChunkSizeBytes + 1024;
  ASSERT_OK_AND_ASSIGN(
      tsl::RCReference<SwapRawBuffer> src,
      SwapRawBuffer::Allocate(swap_space.ToCApiPtr(), total_bytes,
                              alloc.host_allocator.get(), /*numa_node=*/0,
                              LocalDeviceId(0),
                              common_client->async_work_runner()));
  ASSERT_OK_AND_ASSIGN(
      tsl::RCReference<SwapRawBuffer> dst,
      SwapRawBuffer::Allocate(swap_space.ToCApiPtr(), total_bytes,
                              alloc.host_allocator.get(), /*numa_node=*/0,
                              LocalDeviceId(0),
                              common_client->async_work_runner()));

  std::vector<uint8_t> expected(total_bytes);
  std::iota(expected.begin(), expected.end(), uint8_t{3});
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef h2d_event,
      src->CopyRawHostToDeviceAndReturnEvent(expected.data(), /*offset=*/0,
                                             total_bytes, /*dependencies=*/{}));

  ASSERT_OK_AND_ASSIGN(auto copy_def, common_client->CreateLinkedEventPromise(
                                          &swap_space, "def"));
  ASSERT_OK_AND_ASSIGN(auto copy_use, common_client->CreateLinkedEventPromise(
                                          &swap_space, "use"));
  src->ScheduleCopyTo({std::move(h2d_event)}, dst, std::move(copy_def.first),
                      std::move(copy_use.first), /*allocation_event=*/{});
  tsl::BlockUntilReady(copy_def.second.async_value());
  tsl::BlockUntilReady(copy_use.second.async_value());
  EXPECT_FALSE(copy_def.second.async_value()->IsError());

  std::vector<uint8_t> actual(total_bytes, 0);
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef d2h_event,
      dst->CopyRawDeviceToHostAndReturnEvent(actual.data(), /*offset=*/0,
                                             total_bytes, /*dependencies=*/{}));
  tsl::BlockUntilReady(d2h_event.async_value());
  EXPECT_EQ(actual, expected);
}

TEST(SwapRawBufferTest, ScheduleCopyFromCopiesBetweenSwapBuffers) {
  ASSERT_OK_AND_ASSIGN(BoundedHostAllocator alloc,
                       MakeBoundedHostAllocator(16 * 1024 * 1024));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> pjrt_client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(pjrt_client.get());
  SwapMemorySpace swap_space(/*id=*/100,
                             common_client->addressable_devices()[0]);

  const size_t total_bytes = 4096;
  ASSERT_OK_AND_ASSIGN(
      tsl::RCReference<SwapRawBuffer> src,
      SwapRawBuffer::Allocate(swap_space.ToCApiPtr(), total_bytes,
                              alloc.host_allocator.get(), /*numa_node=*/0,
                              LocalDeviceId(0),
                              common_client->async_work_runner()));
  ASSERT_OK_AND_ASSIGN(
      tsl::RCReference<SwapRawBuffer> dst,
      SwapRawBuffer::Allocate(swap_space.ToCApiPtr(), total_bytes,
                              alloc.host_allocator.get(), /*numa_node=*/0,
                              LocalDeviceId(0),
                              common_client->async_work_runner()));
  std::vector<uint8_t> expected(total_bytes, 57);
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef h2d_event,
      src->CopyRawHostToDeviceAndReturnEvent(expected.data(), /*offset=*/0,
                                             total_bytes, /*dependencies=*/{}));

  using EventPromisePair =
      std::pair<PjRtDeviceEventPromiseRef, PjRtDeviceEventRef>;
  ASSERT_OK_AND_ASSIGN(
      EventPromisePair copy_def,
      common_client->CreateLinkedEventPromise(&swap_space, "def"));
  ASSERT_OK_AND_ASSIGN(
      EventPromisePair copy_use,
      common_client->CreateLinkedEventPromise(&swap_space, "use"));
  dst->ScheduleCopyFrom({std::move(h2d_event)}, src, std::move(copy_def.first),
                        std::move(copy_use.first), /*allocation_event=*/{});
  tsl::BlockUntilReady(copy_def.second.async_value());
  tsl::BlockUntilReady(copy_use.second.async_value());
  EXPECT_FALSE(copy_def.second.async_value()->IsError());

  std::vector<uint8_t> actual(total_bytes, 0);
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef d2h_event,
      dst->CopyRawDeviceToHostAndReturnEvent(actual.data(), /*offset=*/0,
                                             total_bytes, /*dependencies=*/{}));
  tsl::BlockUntilReady(d2h_event.async_value());
  EXPECT_EQ(actual, expected);
}

TEST(SwapRawBufferTest, ScheduleCopyRejectsSizeMismatch) {
  ASSERT_OK_AND_ASSIGN(BoundedHostAllocator alloc,
                       MakeBoundedHostAllocator(16 * 1024 * 1024));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> pjrt_client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(pjrt_client.get());
  SwapMemorySpace swap_space(/*id=*/100,
                             common_client->addressable_devices()[0]);

  ASSERT_OK_AND_ASSIGN(
      tsl::RCReference<SwapRawBuffer> small_buf,
      SwapRawBuffer::Allocate(
          swap_space.ToCApiPtr(), /*on_device_bytes_count=*/64,
          alloc.host_allocator.get(), /*numa_node=*/0, LocalDeviceId(0),
          common_client->async_work_runner()));
  ASSERT_OK_AND_ASSIGN(
      tsl::RCReference<SwapRawBuffer> large_buf,
      SwapRawBuffer::Allocate(swap_space.ToCApiPtr(),
                              /*on_device_bytes_count=*/128,
                              alloc.host_allocator.get(), /*numa_node=*/0,
                              LocalDeviceId(0),
                              common_client->async_work_runner()));

  auto [to_def_promise, to_def_event] = CreateSwapLinkedEventPromise();
  auto [to_use_promise, to_use_event] = CreateSwapLinkedEventPromise();
  absl::Status to_alloc_status = absl::OkStatus();
  small_buf->ScheduleCopyTo(
      /*transfer_dependency_events=*/{}, large_buf, std::move(to_def_promise),
      std::move(to_use_promise),
      [&](absl::Status status) { to_alloc_status = std::move(status); });
  tsl::BlockUntilReady(to_def_event.async_value());
  tsl::BlockUntilReady(to_use_event.async_value());
  EXPECT_THAT(to_alloc_status, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(to_def_event.async_value()->GetError(),
              StatusIs(absl::StatusCode::kInvalidArgument));

  auto [from_def_promise, from_def_event] = CreateSwapLinkedEventPromise();
  auto [from_use_promise, from_use_event] = CreateSwapLinkedEventPromise();
  absl::Status from_alloc_status = absl::OkStatus();
  small_buf->ScheduleCopyFrom(
      /*transfer_dependency_events=*/{}, large_buf, std::move(from_def_promise),
      std::move(from_use_promise),
      [&](absl::Status status) { from_alloc_status = std::move(status); });
  tsl::BlockUntilReady(from_def_event.async_value());
  tsl::BlockUntilReady(from_use_event.async_value());
  EXPECT_THAT(from_alloc_status, StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(from_def_event.async_value()->GetError(),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(SwapRawBufferTest, ScheduleCopyFromCopiesIntoSwapAndPropagatesError) {
  ASSERT_OK_AND_ASSIGN(BoundedHostAllocator alloc,
                       MakeBoundedHostAllocator(16 * 1024 * 1024));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> pjrt_client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(pjrt_client.get());
  PjRtDevice* device = common_client->addressable_devices()[0];
  ASSERT_OK_AND_ASSIGN(PjRtMemorySpace * host_space,
                       device->default_memory_space());
  SwapMemorySpace swap_space(/*id=*/100, device);

  const size_t total_bytes = 4096;
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef src,
                       common_client->AllocateRawBuffer(host_space, total_bytes,
                                                        /*retry_on_oom=*/false,
                                                        /*allocate_after=*/{}));
  std::vector<uint8_t> expected(total_bytes, 91);
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef h2d_event,
      src->CopyRawHostToDeviceAndReturnEvent(expected.data(), /*offset=*/0,
                                             total_bytes, /*dependencies=*/{}));

  ASSERT_OK_AND_ASSIGN(
      tsl::RCReference<SwapRawBuffer> dst,
      SwapRawBuffer::Allocate(swap_space.ToCApiPtr(), total_bytes,
                              alloc.host_allocator.get(), /*numa_node=*/0,
                              LocalDeviceId(0),
                              common_client->async_work_runner()));
  ASSERT_OK_AND_ASSIGN(auto copy_def, common_client->CreateLinkedEventPromise(
                                          &swap_space, "def"));
  ASSERT_OK_AND_ASSIGN(auto copy_use, common_client->CreateLinkedEventPromise(
                                          host_space, "use"));
  src->ScheduleCopyTo({std::move(h2d_event)}, dst, std::move(copy_def.first),
                      std::move(copy_use.first), /*allocation_event=*/{});
  tsl::BlockUntilReady(copy_def.second.async_value());
  tsl::BlockUntilReady(copy_use.second.async_value());
  EXPECT_FALSE(copy_def.second.async_value()->IsError());

  std::vector<uint8_t> actual(total_bytes, 0);
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef d2h_event,
      dst->CopyRawDeviceToHostAndReturnEvent(actual.data(), /*offset=*/0,
                                             total_bytes, /*dependencies=*/{}));
  tsl::BlockUntilReady(d2h_event.async_value());
  EXPECT_EQ(actual, expected);

  ASSERT_OK_AND_ASSIGN(
      auto err_dep, common_client->CreateLinkedEventPromise(host_space, "err"));
  ASSERT_OK_AND_ASSIGN(auto err_def, common_client->CreateLinkedEventPromise(
                                         &swap_space, "err_def"));
  ASSERT_OK_AND_ASSIGN(auto err_use, common_client->CreateLinkedEventPromise(
                                         host_space, "err_use"));
  err_dep.first.SetError(absl::AbortedError("source failed"));
  src->ScheduleCopyTo({std::move(err_dep.second)}, dst,
                      std::move(err_def.first), std::move(err_use.first),
                      /*allocation_event=*/{});
  tsl::BlockUntilReady(err_def.second.async_value());
  tsl::BlockUntilReady(err_use.second.async_value());
  EXPECT_THAT(err_def.second.async_value()->GetError(),
              StatusIs(absl::StatusCode::kAborted));
}

TEST(SwapRawBufferTest, ScheduleCopySliceToAndUpdateSliceSpanChunkBoundaries) {
  ASSERT_OK_AND_ASSIGN(BoundedHostAllocator alloc,
                       MakeBoundedHostAllocator(64 * 1024 * 1024));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<PjRtClient> pjrt_client,
                       GetXlaPjrtCpuClient(CpuClientOptions{}));
  auto* common_client = absl::down_cast<CommonPjRtClient*>(pjrt_client.get());
  SwapMemorySpace swap_space(/*id=*/100,
                             common_client->addressable_devices()[0]);

  const int64_t total_bytes = 2 * kSwapChunkSizeBytes + 512;
  ASSERT_OK_AND_ASSIGN(
      tsl::RCReference<SwapRawBuffer> src,
      SwapRawBuffer::Allocate(swap_space.ToCApiPtr(), total_bytes,
                              alloc.host_allocator.get(), /*numa_node=*/0,
                              LocalDeviceId(0),
                              common_client->async_work_runner()));
  std::vector<uint8_t> src_bytes(total_bytes);
  for (int64_t i = 0; i < total_bytes; ++i) {
    src_bytes[i] = static_cast<uint8_t>(
        (i * 131 + (i >> 8) * 17 + (i >> 16) * 53 + 1) & 0xff);
  }
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef init_event,
      src->CopyRawHostToDeviceAndReturnEvent(src_bytes.data(), /*offset=*/0,
                                             total_bytes, /*dependencies=*/{}));

  // Gather two 128-byte chunks positioned across the 8 MiB chunk boundaries.
  const int64_t chunk_bytes = 128;
  const int64_t first_offset = kSwapChunkSizeBytes - 64;
  const int64_t stride = kSwapChunkSizeBytes;
  StridedGather gather(StridedGather::Spec{
      .element_size = chunk_bytes,
      .counts = {2},
      .src_byte_offset = first_offset,
      .src_byte_size = total_bytes,
      .src_byte_strides = {stride},
  });

  // Place the compact slice buffer at a non-zero `slice_offset()` that also
  // spans the 8 MiB chunk boundary.
  const int64_t slice_total_bytes = 2 * chunk_bytes;
  ASSERT_OK_AND_ASSIGN(
      tsl::RCReference<SwapRawBuffer> slice_backing,
      SwapRawBuffer::Allocate(swap_space.ToCApiPtr(), kSwapChunkSizeBytes + 512,
                              alloc.host_allocator.get(), /*numa_node=*/0,
                              LocalDeviceId(0),
                              common_client->async_work_runner()));
  ASSERT_OK_AND_ASSIGN(PjRtRawBufferRef slice_buf,
                       slice_backing->Slice(kSwapChunkSizeBytes - chunk_bytes,
                                            slice_total_bytes));
  ASSERT_OK_AND_ASSIGN(
      auto copy_def, common_client->CreateLinkedEventPromise(&swap_space, "d"));
  ASSERT_OK_AND_ASSIGN(
      auto copy_use, common_client->CreateLinkedEventPromise(&swap_space, "u"));
  src->ScheduleCopySliceTo({std::move(init_event)}, gather, slice_buf,
                           std::move(copy_def.first), std::move(copy_use.first),
                           /*allocation_event=*/{});
  tsl::BlockUntilReady(copy_def.second.async_value());
  tsl::BlockUntilReady(copy_use.second.async_value());
  EXPECT_FALSE(copy_def.second.async_value()->IsError());

  std::vector<uint8_t> gathered(slice_total_bytes, 0);
  ASSERT_OK_AND_ASSIGN(PjRtDeviceEventRef read_slice_ev,
                       slice_buf->CopyRawDeviceToHostAndReturnEvent(
                           gathered.data(), /*offset=*/0, slice_total_bytes,
                           /*dependencies=*/{}));
  tsl::BlockUntilReady(read_slice_ev.async_value());
  std::vector<uint8_t> expected_gathered(slice_total_bytes);
  std::copy_n(src_bytes.begin() + first_offset, chunk_bytes,
              expected_gathered.begin());
  std::copy_n(src_bytes.begin() + first_offset + stride, chunk_bytes,
              expected_gathered.begin() + chunk_bytes);
  EXPECT_EQ(gathered, expected_gathered);

  // Scatter updated bytes back across both 8 MiB chunk boundaries.
  std::vector<uint8_t> patch(slice_total_bytes);
  for (int64_t i = 0; i < slice_total_bytes; ++i) {
    patch[i] = static_cast<uint8_t>((i * 97 + (i >> 8) * 29 + 7) & 0xff);
  }
  ASSERT_OK_AND_ASSIGN(
      PjRtDeviceEventRef patch_ev,
      slice_buf->CopyRawHostToDeviceAndReturnEvent(
          patch.data(), /*offset=*/0, slice_total_bytes, /*dependencies=*/{}));
  ASSERT_OK_AND_ASSIGN(
      auto upd_def, common_client->CreateLinkedEventPromise(&swap_space, "ud"));
  ASSERT_OK_AND_ASSIGN(
      auto upd_use, common_client->CreateLinkedEventPromise(&swap_space, "uu"));
  src->ScheduleUpdateSlice({std::move(patch_ev)}, gather, slice_buf,
                           std::move(upd_def.first), std::move(upd_use.first));
  tsl::BlockUntilReady(upd_def.second.async_value());
  tsl::BlockUntilReady(upd_use.second.async_value());
  EXPECT_FALSE(upd_def.second.async_value()->IsError());

  std::vector<uint8_t> updated_src(total_bytes, 0);
  ASSERT_OK_AND_ASSIGN(PjRtDeviceEventRef read_src_ev,
                       src->CopyRawDeviceToHostAndReturnEvent(
                           updated_src.data(), /*offset=*/0, total_bytes,
                           /*dependencies=*/{}));
  tsl::BlockUntilReady(read_src_ev.async_value());
  std::vector<uint8_t> expected_updated = src_bytes;
  std::copy_n(patch.begin(), chunk_bytes,
              expected_updated.begin() + first_offset);
  std::copy_n(patch.begin() + chunk_bytes, chunk_bytes,
              expected_updated.begin() + first_offset + stride);
  EXPECT_EQ(updated_src, expected_updated);
}

}  // namespace
}  // namespace xla
