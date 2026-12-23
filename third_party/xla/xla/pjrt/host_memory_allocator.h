/* Copyright 2025 The OpenXLA Authors.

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

#ifndef XLA_PJRT_HOST_MEMORY_ALLOCATOR_H_
#define XLA_PJRT_HOST_MEMORY_ALLOCATOR_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>

#include "absl/base/nullability.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/runtime/device_id.h"
#include "xla/tsl/framework/allocator.h"
#include "tsl/platform/numa.h"

namespace xla {

// An interface for host memory allocation.
class HostMemoryAllocator {
 public:
  struct Options {
    // Minimum alignment of the allocated memory.
    size_t alignment = tsl::Allocator::kAllocatorAlignment;

    // Functions for mapping and unmapping the allocated memory. May be unset
    // when the platform does not require DMA mapping.
    absl::AnyInvocable<absl::Status(std::optional<LocalDeviceId>, void*,
                                    size_t)>
        map_fn;
    absl::AnyInvocable<absl::Status(std::optional<LocalDeviceId>, void*)>
        unmap_fn;
  };

  struct AllocateOptions {
    // The NUMA node hint for memory allocation. If set to
    // `tsl::port::kNUMANoAffinity`, the behavior is implementation defined.
    int numa_node = tsl::port::kNUMANoAffinity;

    // ID of the local device by which the memory will be used.
    std::optional<LocalDeviceId> local_device_id;
  };

  using Factory =
      std::function<absl::StatusOr<std::unique_ptr<HostMemoryAllocator>>(
          Options options)>;

  struct Deleter {
    void operator()(void* ptr) { deleter(ptr, arg); }
    void (*deleter)(void* ptr, void* arg);
    void* arg;
  };
  using OwnedPtr = std::unique_ptr<uint8_t[], Deleter>;

  virtual ~HostMemoryAllocator() = default;

  // Allocates `size` bytes of memory. Returns `nullptr` if `size == 0` or if
  // the allocation fails. If non-null, the returned pointer is guaranteed to be
  // aligned to `Options::alignment`.
  virtual absl_nullable OwnedPtr Allocate(size_t size,
                                          const AllocateOptions& options) = 0;

  absl_nullable OwnedPtr Allocate(size_t size) { return Allocate(size, {}); }
};

// `HostMemoryAllocator` implementation that uses a `tsl::Allocator` to back
// allocations.
class BasicHostMemoryAllocator : public HostMemoryAllocator {
 public:
  explicit BasicHostMemoryAllocator(
      std::unique_ptr<tsl::Allocator> allocator,
      size_t alignment = tsl::Allocator::kAllocatorAlignment);

  absl_nullable OwnedPtr Allocate(size_t size,
                                  const AllocateOptions& options) override;

 private:
  const std::unique_ptr<tsl::Allocator> allocator_;
  const size_t alignment_;
};

}  // namespace xla

#endif  // XLA_PJRT_HOST_MEMORY_ALLOCATOR_H_
