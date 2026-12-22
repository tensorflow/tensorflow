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

#ifndef TENSORFLOW_TSL_PLATFORM_MEM_H_
#define TENSORFLOW_TSL_PLATFORM_MEM_H_

#include <cstddef>
#include <cstdint>
#include <new>

// TODO(cwhipkey): remove this when callers use annotations directly.
#include "absl/base/macros.h"
#include "xla/tsl/platform/dynamic_annotations.h"
#include "xla/tsl/platform/types.h"
#include "tsl/platform/platform.h"

namespace tsl {
namespace port {

// Aligned allocation/deallocation. `minimum_alignment` must be a power of 2
// and a multiple of sizeof(void*).
void* AlignedMalloc(size_t size, std::align_val_t minimum_alignment);
ABSL_DEPRECATE_AND_INLINE()
inline void* AlignedMalloc(size_t size, int minimum_alignment) {
  return AlignedMalloc(size, static_cast<std::align_val_t>(minimum_alignment));
}
void AlignedFree(void* aligned_memory);
void AlignedSizedFree(void* aligned_memory, size_t size,
                      std::align_val_t minimum_alignment);
ABSL_DEPRECATE_AND_INLINE()
inline void AlignedSizedFree(void* aligned_memory, size_t alignment,
                             size_t size) {
  AlignedSizedFree(aligned_memory, size,
                   static_cast<std::align_val_t>(alignment));
}

// Aligned allocation and deallocation using C++ aligned operator new/delete.
// `minimum_alignment` must be a power of 2 and a multiple of sizeof(void*).
// `AlignedDelete` requires `size` and `minimum_alignment` to match the values
// passed to `AlignedNew`.
inline void* AlignedNew(size_t size, std::align_val_t minimum_alignment) {
#if defined(__STDCPP_DEFAULT_NEW_ALIGNMENT__)
  if (static_cast<size_t>(minimum_alignment) <=
      __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
    return ::operator new(size, std::nothrow);
  }
#else
  if (static_cast<size_t>(minimum_alignment) <= 16) {
    return ::operator new(size, std::nothrow);
  }
#endif
  return ::operator new(size, minimum_alignment, std::nothrow);
}
void AlignedDelete(void* aligned_memory, size_t size,
                   std::align_val_t minimum_alignment);

// An allocator that allocates memory with the given minimum alignment.
template <class T, std::align_val_t minimum_alignment>
struct AlignedAllocator {
  using value_type = T;

  value_type* allocate(size_t n) {
    return static_cast<value_type*>(
        AlignedMalloc(n * sizeof(value_type), minimum_alignment));
  }

  void deallocate(value_type* p, size_t n) {
    return AlignedSizedFree(p, n, minimum_alignment);
  }
};

void* Malloc(size_t size);
void* Realloc(void* ptr, size_t size);
void Free(void* ptr);

// Tries to release num_bytes of free memory back to the operating
// system for reuse.  Use this routine with caution -- to get this
// memory back may require faulting pages back in by the OS, and
// that may be slow.
//
// Currently, if a malloc implementation does not support this
// routine, this routine is a no-op.
void MallocExtension_ReleaseToSystem(std::size_t num_bytes);

// Returns the actual number N of bytes reserved by the malloc for the
// pointer p.  This number may be equal to or greater than the number
// of bytes requested when p was allocated.
//
// This routine is just useful for statistics collection.  The
// client must *not* read or write from the extra bytes that are
// indicated by this call.
//
// Example, suppose the client gets memory by calling
//    p = malloc(10)
// and GetAllocatedSize(p) may return 16.  The client must only use the
// first 10 bytes p[0..9], and not attempt to read or write p[10..15].
//
// Currently, if a malloc implementation does not support this
// routine, this routine returns 0.
std::size_t MallocExtension_GetAllocatedSize(const void* p);

struct MemoryInfo {
  int64_t total = 0;
  int64_t free = 0;
};

struct MemoryBandwidthInfo {
  int64_t bw_used = 0;  // memory bandwidth used across all CPU (in MBs/second)
};

// Retrieves the host memory information. If any of the fields in the returned
// MemoryInfo structure is INT64_MAX, it means such information is not
// available.
MemoryInfo GetMemoryInfo();

// Retrieves the host memory bandwidth information. If any field in the returned
// structure is INT64_MAX, it means such information is not available.
MemoryBandwidthInfo GetMemoryBandwidthInfo();

// Returns the amount of RAM available in bytes, or INT64_MAX if unknown.
static inline int64_t AvailableRam() { return GetMemoryInfo().free; }

}  // namespace port
}  // namespace tsl

#endif  // TENSORFLOW_TSL_PLATFORM_MEM_H_
