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

#include "xla/stream_executor/integrations/tf_allocator_adapter.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "xla/layout.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/platform/logging.h"
#include "tsl/platform/numbers.h"

namespace stream_executor {

StreamExecutorMemoryAllocator::StreamExecutorMemoryAllocator(
    StreamExecutor* executor, int64_t memory_space,
    std::vector<tsl::SubAllocator::Visitor> free_visitors)
    : executor_(executor),
      memory_space_(memory_space),
      free_visitors_(std::move(free_visitors)) {}

std::string StreamExecutorMemoryAllocator::Name() {
  return absl::StrCat("SE_", executor_->device_ordinal(), "_space_",
                      memory_space_);
}

void* StreamExecutorMemoryAllocator::AllocateRaw(size_t alignment,
                                                 size_t num_bytes) {
  auto result = executor_->AllocateArray<char>(num_bytes, memory_space_);
  return result.opaque();
}

void StreamExecutorMemoryAllocator::DeallocateRaw(void* ptr) {
  if (ptr != nullptr) {
    if (!free_visitors_.empty()) {
      if (!executor_->SynchronizeAllActivity()) {
        LOG(WARNING) << "Failed to synchronize device "
                     << executor_->device_ordinal()
                     << " before running free visitors for " << ptr;
      }
      for (const tsl::SubAllocator::Visitor& visitor : free_visitors_) {
        visitor(ptr, executor_->device_ordinal(), /*num_bytes=*/0);
      }
    }
    DeviceAddressBase dev_mem(ptr);
    executor_->Deallocate(&dev_mem);
  }
}

TfAllocatorAdapter::TfAllocatorAdapter(tsl::Allocator* wrapped, Stream* stream,
                                       size_t min_alignment,
                                       tsl::AllocationEnd allocation_end,
                                       std::optional<int> device_ordinal)
    : DeviceAddressAllocator(CHECK_NOTNULL(stream)->parent()->GetPlatform()),
      wrapped_(wrapped),
      stream_(stream),
      min_alignment_(min_alignment),
      allocation_end_(allocation_end),
      device_ordinal_(
          device_ordinal.value_or(stream->parent()->device_ordinal())) {}

TfAllocatorAdapter::TfAllocatorAdapter(tsl::Allocator* wrapped,
                                       const Platform* platform,
                                       size_t min_alignment,
                                       tsl::AllocationEnd allocation_end,
                                       std::optional<int> device_ordinal)
    : DeviceAddressAllocator(platform),
      wrapped_(wrapped),
      stream_(nullptr),
      min_alignment_(min_alignment),
      allocation_end_(allocation_end),
      device_ordinal_(device_ordinal) {}

TfAllocatorAdapter::~TfAllocatorAdapter() = default;

absl::StatusOr<ScopedDeviceAddress<uint8_t>> TfAllocatorAdapter::Allocate(
    int device_ordinal, uint64_t size, bool retry_on_failure,
    int64_t memory_space) {
  tsl::AllocationAttributes attrs;
  attrs.retry_on_failure = retry_on_failure;
  attrs.allocation_end = allocation_end_;
  void* data = nullptr;
  if (size != 0) {
    data = wrapped_->AllocateRaw(min_alignment_, size, attrs);
    if (data == nullptr) {
      return MemoryAllocationError(
          device_ordinal, size, wrapped_->Name(),
          memory_space == xla::Layout::kHostMemorySpace);
    }
  }
  return ScopedDeviceAddress<uint8_t>(DeviceAddressBase(data, size),
                                      device_ordinal, this);
}

absl::Status TfAllocatorAdapter::Deallocate(int device_ordinal,
                                            DeviceAddressBase mem) {
  wrapped_->DeallocateRaw(mem.opaque());
  return absl::OkStatus();
}

absl::StatusOr<Stream*> TfAllocatorAdapter::GetStream(int device_ordinal) {
  CHECK(stream_ != nullptr) << "GetStream requires a non-null stream";
  int expected_ordinal =
      device_ordinal_.value_or(stream_->parent()->device_ordinal());
  CHECK_EQ(expected_ordinal, device_ordinal);
  return stream_;
}

absl::StatusOr<tsl::Allocator*> TfAllocatorAdapter::GetAllocator(
    int device_ordinal) {
  int expected_ordinal = device_ordinal_.value_or(
      stream_ ? stream_->parent()->device_ordinal() : device_ordinal);
  if (expected_ordinal != device_ordinal) {
    return absl::InternalError(
        absl::StrCat("expected device_ordinal ", expected_ordinal,
                     " not equal to device_ordinal ", device_ordinal));
  }
  return wrapped_;
}

//===----------------------------------------------------------------------===//
// MultiDeviceAdapter
//===----------------------------------------------------------------------===//

static int GetDeviceOrdinal(const MultiDeviceAdapter::AllocatorInfo& info) {
  return info.device_ordinal.has_value()
             ? *info.device_ordinal
             : CHECK_NOTNULL(info.stream)->parent()->device_ordinal();
}

MultiDeviceAdapter::MultiDeviceAdapter(const Platform* platform,
                                       std::vector<AllocatorInfo> allocators)
    : DeviceAddressAllocator(platform) {
  // Sort allocators by device ordinal and memory space to get user-friendly
  // logging below. It doesn't change the runtime behavior.
  absl::c_sort(allocators, [](const AllocatorInfo& a, const AllocatorInfo& b) {
    return std::make_pair(a.memory_space, GetDeviceOrdinal(a)) <
           std::make_pair(b.memory_space, GetDeviceOrdinal(b));
  });

  for (AllocatorInfo& info : allocators) {
    std::vector<std::shared_ptr<TfAllocatorAdapter>>& per_device_allocators =
        memory_space_to_per_device_allocators_[info.memory_space];
    int device_ordinal = GetDeviceOrdinal(info);
    if (per_device_allocators.size() <= device_ordinal) {
      per_device_allocators.resize(device_ordinal + 1);
    }
    CHECK(!per_device_allocators[device_ordinal]);
    if (info.stream != nullptr) {
      per_device_allocators[device_ordinal] =
          std::make_shared<TfAllocatorAdapter>(
              info.allocator.get(), info.stream, info.min_alignment,
              info.allocation_end, device_ordinal);
    } else {
      per_device_allocators[device_ordinal] =
          std::make_shared<TfAllocatorAdapter>(
              info.allocator.get(), info.platform, info.min_alignment,
              info.allocation_end, device_ordinal);
    }
    VLOG(3) << absl::StrFormat(
        "MultiDeviceAdapter: device_ordinal=%d memory_space=%d "
        "min_alignment=%d",
        device_ordinal, info.memory_space, info.min_alignment);
    allocators_.push_back(std::move(info.allocator));
  }
}

absl::StatusOr<ScopedDeviceAddress<uint8_t>> MultiDeviceAdapter::Allocate(
    int device_ordinal, uint64_t size, bool retry_on_failure,
    int64_t memory_space) {
  auto it = memory_space_to_per_device_allocators_.find(memory_space);
  if (it == memory_space_to_per_device_allocators_.end() ||
      device_ordinal < 0 || device_ordinal >= it->second.size() ||
      !it->second[device_ordinal]) {
    return absl::InternalError(absl::StrCat(
        "No allocator found in MultiDeviceAdapter for device ordinal ",
        device_ordinal, " and memory space ", memory_space));
  }

  ABSL_ASSIGN_OR_RETURN(auto result,
                   it->second[device_ordinal]->Allocate(
                       device_ordinal, size, retry_on_failure, memory_space));

  absl::MutexLock lock(mu_);
  buffer_memory_spaces_[{device_ordinal, result->opaque()}] = memory_space;
  return result;
}

absl::StatusOr<std::shared_ptr<TfAllocatorAdapter>>
MultiDeviceAdapter::GetDefaultAllocator(int device_ordinal) {
  auto it = memory_space_to_per_device_allocators_.find(0);
  if (it == memory_space_to_per_device_allocators_.end() ||
      device_ordinal < 0 || device_ordinal >= it->second.size() ||
      !it->second[device_ordinal]) {
    return absl::InternalError(absl::StrCat(
        "No default allocator found for device ordinal ", device_ordinal));
  }
  return it->second[device_ordinal];
}

absl::Status MultiDeviceAdapter::Deallocate(int device_ordinal,
                                            DeviceAddressBase mem) {
  if (mem.opaque() == nullptr) {
    return absl::OkStatus();
  }
  int64_t memory_space;
  {
    absl::MutexLock lock(mu_);
    auto it = buffer_memory_spaces_.find({device_ordinal, mem.opaque()});
    if (it == buffer_memory_spaces_.end()) {
      // There might be situation when device memory was allocated somewhere
      // outside of the current allocator. For backward compatibility in
      // this case we are falling back to the first allocator to deallocate
      // the memory.
      // See b/325527293 for more details.
      ABSL_ASSIGN_OR_RETURN(auto allocator, GetDefaultAllocator(device_ordinal));
      return allocator->Deallocate(device_ordinal, mem);
    }
    memory_space = it->second;
    buffer_memory_spaces_.erase(it);
  }

  auto it = memory_space_to_per_device_allocators_.find(memory_space);
  CHECK(it != memory_space_to_per_device_allocators_.end());
  CHECK_GE(device_ordinal, 0);
  CHECK_LT(device_ordinal, it->second.size());
  if (it->second[device_ordinal] == nullptr) {
    return absl::InternalError(absl::StrFormat(
        "No allocator found for device ordinal %d and memory space %d",
        device_ordinal, memory_space));
  }
  return it->second[device_ordinal]->Deallocate(device_ordinal, mem);
}

absl::StatusOr<Stream*> MultiDeviceAdapter::GetStream(int device_ordinal) {
  ABSL_ASSIGN_OR_RETURN(auto allocator, GetDefaultAllocator(device_ordinal));
  return allocator->GetStream(device_ordinal);
}

absl::StatusOr<tsl::Allocator*> MultiDeviceAdapter::GetAllocator(
    int device_ordinal) {
  ABSL_ASSIGN_OR_RETURN(auto allocator, GetDefaultAllocator(device_ordinal));
  return allocator->GetAllocator(device_ordinal);
}

bool MultiDeviceAdapter::HasAllocator(int device_ordinal,
                                      int64_t memory_space) const {
  auto it = memory_space_to_per_device_allocators_.find(memory_space);
  return it != memory_space_to_per_device_allocators_.end() &&
         device_ordinal >= 0 && device_ordinal < it->second.size() &&
         it->second[device_ordinal] != nullptr;
}

//===----------------------------------------------------------------------===//
// Error helpers
//===----------------------------------------------------------------------===//

static constexpr absl::string_view kMemoryAllocationErrorPayloadKey =
    "tf-allocator-allocation-error";

absl::Status MemoryAllocationError(int64_t device_ordinal, uint64_t size,
                                   absl::string_view allocator_name,
                                   bool is_host_mem) {
  constexpr absl::string_view kHostMemoryExplanation =
      " Please set the environment variable "
      "XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB to allocate larger "
      "host memory than the default 64 GB.";

  absl::Status status = absl::ResourceExhaustedError(absl::StrCat(
      "Out of ", (is_host_mem ? "host " : ""),
      "memory while trying to allocate ",
      tsl::strings::HumanReadableNumBytes(size), " with allocator ",
      allocator_name, " on device ", device_ordinal, ".",
      (is_host_mem ? kHostMemoryExplanation : "")));
  status.SetPayload(kMemoryAllocationErrorPayloadKey, absl::Cord());
  return status;
}

bool IsMemoryAllocationError(absl::Status status) {
  return status.GetPayload(kMemoryAllocationErrorPayloadKey).has_value();
}

}  // namespace stream_executor
