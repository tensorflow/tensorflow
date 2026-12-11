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

#ifndef XLA_STREAM_EXECUTOR_CUDA_CUDART_KERNEL_REGISTRY_INTERNAL_H_
#define XLA_STREAM_EXECUTOR_CUDA_CUDART_KERNEL_REGISTRY_INTERNAL_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/node_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"

namespace stream_executor::cuda::internal {

// Captured fatbin blob together with the mangled kernel name.
struct FatbinAndName {
  absl::Span<const uint8_t> fatbin;
  absl::string_view name;
};

// Resolved single-architecture CUBIN and mangled kernel symbol name.
struct ResolvedKernel {
  absl::Span<const uint8_t> cubin;
  absl::string_view name;
};

// Thread-safe registry mapping CUDA runtime host function pointers to their
// registered fatbinaries and caching decompressed single-architecture CUBINs.
class KernelRegistry {
 public:
  KernelRegistry() = default;
  KernelRegistry(const KernelRegistry&) = delete;
  KernelRegistry& operator=(const KernelRegistry&) = delete;

  void RegisterFatBinary(void** handle, const void* fat_cubin);
  void RegisterCudaRuntimeKernel(void** handle, const void* host_fun,
                                 absl::string_view name);
  absl::StatusOr<FatbinAndName> FindFatbinAndName(const void* host_fun) const;
  absl::StatusOr<ResolvedKernel> FindCudaRuntimeKernel(
      const void* host_fun, const CudaComputeCapability& compute_capability);

 private:
  struct RegisteredKernel {
    void** fatbin_handle;
    std::string name;
  };
  struct CubinCacheKey {
    const uint8_t* fatbin_data;
    size_t fatbin_size;
    CudaComputeCapability compute_capability;

    bool operator==(const CubinCacheKey&) const = default;
    template <typename H>
    friend H AbslHashValue(H state, const CubinCacheKey& key) {
      return H::combine(std::move(state), key.fatbin_data, key.fatbin_size,
                        key.compute_capability);
    }
  };

  mutable absl::Mutex mutex_;
  absl::flat_hash_map<void**, absl::Span<const uint8_t>> fatbin_map_
      ABSL_GUARDED_BY(mutex_);
  // Uses node_hash_map so RegisteredKernel::name keeps pointer stability across
  // rehashes (including small-string-optimized names) for string_view callers.
  absl::node_hash_map<const void*, RegisteredKernel> kernel_map_
      ABSL_GUARDED_BY(mutex_);
  // Owns decompressed CUBINs extracted from compressed fatbinaries so returned
  // spans remain valid for the lifetime of the registry. std::vector's heap
  // buffer address is stable across flat_hash_map rehashes as long as cached
  // vectors are never mutated or erased.
  absl::flat_hash_map<CubinCacheKey, std::vector<uint8_t>>
      decompressed_cubin_cache_ ABSL_GUARDED_BY(mutex_);
};

}  // namespace stream_executor::cuda::internal

#endif  // XLA_STREAM_EXECUTOR_CUDA_CUDART_KERNEL_REGISTRY_INTERNAL_H_
