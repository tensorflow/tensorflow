/* Copyright 2019 The OpenXLA Authors.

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

#ifndef XLA_PJRT_SE_TRACKED_DEVICE_BUFFER_H_
#define XLA_PJRT_SE_TRACKED_DEVICE_BUFFER_H_

#include <cstddef>
#include <optional>
#include <utility>

#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/se/buffer_sequencing_event.h"
#include "xla/pjrt/se/local_device_state.h"
#include "xla/service/shaped_buffer.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/tsl/concurrency/async_value_ref.h"

namespace xla {

class RawSEDeviceMemory {
 public:
  explicit RawSEDeviceMemory(se::DeviceAddressBase value) : value_(value) {}

  virtual ~RawSEDeviceMemory() = default;

  const se::DeviceAddressBase& mem() const { return value_; }

  void* opaque() const { return value_.opaque(); }

  // TODO(parkers): Donate this ref-counted object instead of the underlying
  // buffer.
  virtual void UnsafeReleaseMemory() = 0;

  // Builds a ShapedBuffer which points to mem() of shape on_device_shape.
  ShapedBuffer AsShapedBuffer(PjRtDevice* device,
                              const Shape& on_device_shape) const;

  static tsl::AsyncValueRef<RawSEDeviceMemory> Create(
      se::DeviceAddressBase value, LocalDeviceState* local_device,
      se::DeviceAddressAllocator* allocator);
  static tsl::AsyncValueRef<RawSEDeviceMemory> CreateDelayedMemory();
  // Returns the compute-stream sync point to pass to `ConstructDelayed` for
  // `local_device`, or `std::nullopt` if `local_device` does not use
  // `kComputeSynchronized` allocation.
  static std::optional<size_t> GetNextComputeStreamSyncPoint(
      LocalDeviceState* local_device) {
    if (local_device->allocation_model() ==
        LocalDeviceState::kComputeSynchronized) {
      return local_device->GetNextComputeStreamSyncPoint();
    }
    return std::nullopt;
  }

  static void ConstructDelayed(const tsl::AsyncValueRef<RawSEDeviceMemory>& buf,
                               se::DeviceAddressBase value,
                               LocalDeviceState* local_device,
                               se::DeviceAddressAllocator* allocator);
  // Constructs `buf` with a pre-captured `sync_point` (e.g., from
  // `GetNextComputeStreamSyncPoint`). Ignored when `local_device` does not use
  // `kComputeSynchronized` allocation.
  static void ConstructDelayed(const tsl::AsyncValueRef<RawSEDeviceMemory>& buf,
                               se::DeviceAddressBase value,
                               LocalDeviceState* local_device,
                               se::DeviceAddressAllocator* allocator,
                               std::optional<size_t> sync_point);
  static tsl::AsyncValueRef<RawSEDeviceMemory> CreateForeign(
      se::DeviceAddressBase value,
      absl::AnyInvocable<void() &&> on_delete_callback);

  static tsl::AsyncValueRef<RawSEDeviceMemory> CreateSlice(
      tsl::AsyncValueRef<RawSEDeviceMemory> base, size_t offset, size_t size);
  // Returns a definition event (or nullptr if the definition is known to be in
  // the past).
  virtual absl::StatusOr<BufferSequencingEventRef> GetDefinitionEvent(
      AsyncWorkRunner* async_work_runner, bool nullptr_if_past) const {
    return BufferSequencingEventRef();
  }

  // Records the definition event now if it has not been recorded yet.
  virtual absl::Status MaterializeDefinitionEvent(
      AsyncWorkRunner* async_work_runner) const {
    return absl::OkStatus();
  }

 private:
  se::DeviceAddressBase value_;
};

class ForeignRawSEDeviceMemory : public RawSEDeviceMemory {
 public:
  ForeignRawSEDeviceMemory(se::DeviceAddressBase value,
                           absl::AnyInvocable<void() &&> on_delete_callback)
      : RawSEDeviceMemory(value),
        on_delete_callback_(std::move(on_delete_callback)) {}

  ~ForeignRawSEDeviceMemory() override {
    if (on_delete_callback_) {
      std::move(on_delete_callback_)();
    }
  }

  void UnsafeReleaseMemory() override {
    LOG(FATAL) << "ForeignRawSEDeviceMemory cannot be donated.";
  }

 private:
  absl::AnyInvocable<void() &&> on_delete_callback_;
};

}  // namespace xla

#endif  // XLA_PJRT_SE_TRACKED_DEVICE_BUFFER_H_
