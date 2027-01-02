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

#ifndef XLA_PJRT_SWAP_RAW_BUFFER_H_
#define XLA_PJRT_SWAP_RAW_BUFFER_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/common_pjrt_client.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/raw_pjrt_client.h"
#include "xla/runtime/device_id.h"
#include "xla/tsl/concurrency/async_value.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"

namespace xla {

// Owns the sequence of power-of-two chunks (8 MiB full chunks followed by
// decreasing power-of-two tail chunks down to 2 MiB, plus an exact-size final
// remainder chunk < 2 MiB, if any) allocated from a `HostMemoryAllocator`.
class SwapChunkStorage {
 public:
  // Maximum and minimum power-of-two chunk sizes. Every chunk except the
  // optional final remainder (< `kMinChunkSizeBytes`) is at least
  // `kMinChunkSizeBytes` bytes, and at most one chunk exists for each power of
  // two strictly below `kMaxChunkSizeBytes` down to `kMinChunkSizeBytes`.
  static constexpr size_t kMaxChunkSizeBytes = 8 * 1024 * 1024;
  static constexpr size_t kMinChunkSizeBytes = 2 * 1024 * 1024;
  static_assert(kMinChunkSizeBytes > 0 &&
                (kMinChunkSizeBytes & (kMinChunkSizeBytes - 1)) == 0);
  static_assert(kMaxChunkSizeBytes > 0 &&
                (kMaxChunkSizeBytes & (kMaxChunkSizeBytes - 1)) == 0);
  static_assert(kMinChunkSizeBytes <= kMaxChunkSizeBytes);

  struct Chunk {
    // Pinned host allocation for this chunk.
    HostMemoryAllocator::OwnedPtr data;
    // Exact byte size of this chunk.
    size_t size;
  };

  static absl::StatusOr<SwapChunkStorage> Allocate(
      size_t total_bytes, HostMemoryAllocator* allocator, int numa_node,
      std::optional<LocalDeviceId> local_device_id);

  SwapChunkStorage(size_t total_bytes, std::vector<Chunk> chunks);
  SwapChunkStorage(SwapChunkStorage&&) = default;
  SwapChunkStorage& operator=(SwapChunkStorage&&) = default;

  size_t total_bytes() const { return total_bytes_; }
  absl::Span<const Chunk> chunks() const { return chunks_; }

 private:
  // Total logical byte capacity across all chunks.
  size_t total_bytes_;
  // Ordered list of allocated chunks.
  std::vector<Chunk> chunks_;
};

// Chunked raw buffer implementation for `SwapMemorySpace`, shared across CPU,
// GPU, and TPU `CommonPjRtClient` backends.
class SwapRawBuffer : public CommonPjRtRawBufferImpl {
 public:
  static absl::StatusOr<PjRtRawBufferRef> Allocate(
      PjRtRawClient* raw_client, PJRT_Memory* memory_space,
      size_t on_device_bytes_count);

  static absl::StatusOr<tsl::RCReference<SwapRawBuffer>> Allocate(
      PJRT_Memory* memory_space, size_t on_device_bytes_count,
      HostMemoryAllocator* allocator, int numa_node,
      std::optional<LocalDeviceId> local_device_id,
      AsyncWorkRunner* async_work_runner);

  SwapRawBuffer(PJRT_Memory* memory_space,
                tsl::AsyncValueRef<SwapChunkStorage> storage,
                int64_t slice_offset, size_t byte_size,
                AsyncWorkRunner* async_work_runner);

  PJRT_Memory* c_memory_space() const override { return memory_space_; }

  void* GetHostPointer() const override { return nullptr; }

  void* OpaqueDeviceMemoryDataPointer() const override { return nullptr; }

  size_t GetOnDeviceSizeInBytes() const override { return byte_size_; }

  const SwapChunkStorage& storage() const { return *storage_; }
  int64_t slice_offset() const { return slice_offset_; }

  absl::Status ValidateSlice(int64_t offset, int64_t slice_size) const;

  // Returns a direct host span covering `[offset, offset + size)` if that range
  // is valid and lies completely within a single underlying chunk, or
  // `std::nullopt` if out of bounds or straddling a chunk boundary. The
  // returned span points into `storage_` and remains valid only while `*this`
  // is alive.
  std::optional<absl::Span<uint8_t>> GetContiguousSpan(
      int64_t offset, int64_t size) ABSL_ATTRIBUTE_LIFETIME_BOUND;

  // Synchronously copies `size` bytes from `src` into `[offset, offset + size)`
  // across the underlying chunks.
  absl::Status CopyFromHostSync(const void* src, int64_t offset, int64_t size);

  // Synchronously zeroes `[offset, offset + size)` across the underlying
  // chunks.
  absl::Status ZeroSync(int64_t offset, int64_t size);

  // Synchronously copies `size` bytes from `[offset, offset + size)` across the
  // underlying chunks into `dst`.
  absl::Status CopyToHostSync(void* dst, int64_t offset, int64_t size) const;

  // Synchronously copies `size` bytes from `[src_offset, src_offset + size)` of
  // this buffer into `[dst_offset, dst_offset + size)` of `dst`.
  absl::Status CopyToSwapSync(SwapRawBuffer& dst, int64_t src_offset,
                              int64_t dst_offset, int64_t size) const;

  // Invokes `fn(chunk, rel_offset)` for each contiguous underlying chunk
  // sub-range covering `[offset, offset + size)`. Returns an error if the range
  // is out of bounds.
  absl::Status ForEachChunk(
      int64_t offset, int64_t size,
      absl::FunctionRef<void(absl::Span<uint8_t>, int64_t)> fn);

  absl::StatusOr<PjRtRawBufferRef> Slice(int64_t offset, int64_t size) override;

  absl::StatusOr<PjRtDeviceEventRef> CopyRawHostToDeviceAndReturnEvent(
      const void* src, int64_t offset, int64_t transfer_size,
      PjRtDeviceEventRefVector dependencies) override;

  absl::StatusOr<PjRtDeviceEventRef> CopyRawDeviceToHostAndReturnEvent(
      void* dst, int64_t offset, int64_t transfer_size,
      PjRtDeviceEventRefVector dependencies) override;

  absl::StatusOr<PjRtDeviceEventRef> MakeAllocationReadyEvent() override;

  PjRtDeviceEventPtr GetRawBufferAsyncValue() override {
    return PjRtDeviceEventPtr::FromAsyncValue(storage_.GetAsyncValue());
  }

  void CopyTo(
      PjRtRawBufferRef dst_raw_buffer,
      PjRtDeviceEventPromiseRef definition_event_promise,
      PjRtDeviceEventPromiseRef src_usage_event_promise,
      absl::AnyInvocable<void(absl::Status) &&> allocation_event) override;

  void ScheduleCopyTo(
      PjRtDeviceEventRefVector transfer_dependency_events,
      PjRtDeviceEventRefVector control_deps, PjRtRawBufferRef dst_raw_buffer,
      PjRtDeviceEventPromiseRef definition_event_promise,
      PjRtDeviceEventPromiseRef src_usage_event_promise,
      absl::AnyInvocable<void(absl::Status) &&> allocation_event) override;

  // Schedules a direct chunked copy from `src_raw_buffer` into `this` swap
  // buffer without allocating a contiguous host bounce buffer. Errors in
  // `transfer_dependency_events` fail the copy; errors in `control_deps` are
  // ignored.
  void ScheduleCopyFrom(
      PjRtDeviceEventRefVector transfer_dependency_events,
      PjRtDeviceEventRefVector control_deps, PjRtRawBufferRef src_raw_buffer,
      PjRtDeviceEventPromiseRef definition_event_promise,
      PjRtDeviceEventPromiseRef src_usage_event_promise,
      absl::AnyInvocable<void(absl::Status) &&> allocation_event);

 private:
  // Memory space that owns this raw buffer.
  PJRT_Memory* memory_space_;
  // Concrete reference-counted chunked host allocation storage.
  tsl::AsyncValueRef<SwapChunkStorage> storage_;
  // Byte offset into `*storage_` for `Slice()` views.
  int64_t slice_offset_;
  // Logical byte size of this raw buffer (or slice).
  size_t byte_size_;
  // Executor used to run asynchronous host copy tasks.
  AsyncWorkRunner* async_work_runner_;
};

}  // namespace xla

#endif  // XLA_PJRT_SWAP_RAW_BUFFER_H_
