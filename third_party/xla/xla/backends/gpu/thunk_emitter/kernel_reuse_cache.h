/*Copyright 2023 The OpenXLA Authors.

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
#ifndef XLA_BACKENDS_GPU_THUNK_EMITTER_KERNEL_REUSE_CACHE_H_
#define XLA_BACKENDS_GPU_THUNK_EMITTER_KERNEL_REUSE_CACHE_H_

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.pb.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/tma_metadata.h"

namespace xla::gpu {

// Cache for compiled kernels, keyed by fingerprint.
// This cache supports asynchronous generation of entries through `tsl::Future`.
// Thread safe.
class KernelReuseCache {
 public:
  struct Kernel {
    GpuKernelSpec spec;
    // Reference counted so that consumers can share the binary instead of
    // copying it. Default-initialized to an empty vector so `binary` is
    // non-null even for default-constructed entries.
    std::shared_ptr<const std::vector<uint8_t>> binary =
        std::make_shared<const std::vector<uint8_t>>();
  };
  struct Entry {
    std::string kernel_name;
    LaunchDimensions launch_dimensions;
    int64_t shmem_bytes = 0;
    // Reference counted so that consumers can share the binary instead of
    // copying it. Default-initialized to an empty vector so `binary` is
    // non-null even for default-constructed entries.
    std::shared_ptr<const std::vector<uint8_t>> binary =
        std::make_shared<const std::vector<uint8_t>>();
    stream_executor::gpu::TmaMetadata tma_metadata;
    bool use_pdl = false;
  };

  absl::Status Load(const CompilationCacheProto& proto);
  // Exporting skips kernels that were loaded but not used during emission.
  // See comment for hits_ below.
  CompilationCacheProto Export() const;

  bool IsEmpty() const {
    absl::MutexLock lock(m_);
    return cache_.empty();
  }

  void Clear() {
    absl::MutexLock lock(m_);
    cache_.clear();
    hits_.clear();
  }

  // Retrieves the cache entry for the given computation, or generates it
  // asynchronously using the given generator function and stores it in the
  // cache.
  std::pair<tsl::Future<Kernel>, bool /*was_cached*/> GetWithStatus(
      const HloComputation* fused_computation,
      const emitters::KernelArguments& kernel_arguments,
      absl::string_view discriminator,
      absl::FunctionRef<tsl::Future<Entry>()> generator);

  // Retrieves the cache entry for the given fingerprint, or generates it
  // asynchronously using the given generator function and stores it in the
  // cache.
  //
  // A non-OK status is returned if the entry is not found and the generator
  // failed.
  std::pair<tsl::Future<Kernel>, bool /*was_cached*/> GetWithStatus(
      std::string fingerprint,
      const emitters::KernelArguments& kernel_arguments,
      absl::FunctionRef<tsl::Future<Entry>()> generator);

 private:
  mutable absl::Mutex m_;
  absl::flat_hash_map<std::string /*fingerprint*/, tsl::Future<Entry>> cache_
      ABSL_GUARDED_BY(m_);

  // Track which fingerprints are in use. Unused ones can appear from loading a
  // partially compatible cache file. These should not be exported to avoid
  // linking the corresponding kernels later.
  absl::flat_hash_set<std::string> hits_ ABSL_GUARDED_BY(m_);
};

class KernelCacheView;

// Bounded in-memory cache that shares compiled GPU kernels across HloModules.
//
// Example: four modules with the same negate fusion on H100.
//
//   Module A (H100, opt_level=2)               -> builds kernel, stores it
//   Module B (H100, opt_level=2)               -> reuses Module A's binary
//   Module C (H100, opt_level=0)               -> different key, builds new
//   Module D (H100, --xla_dump_to=/tmp/dumps)  -> skips cache (MakeView empty)
//
// Not serializable or shareable across processes. Thread-safe. Reused kernels
// keep the name from the first module that built them. Once adding a new entry
// would pass max_entries (must be > 0), all stored entries are cleared.
class SharedKernelCache {
 public:
  explicit SharedKernelCache(int64_t max_entries);

  SharedKernelCache(const SharedKernelCache&) = delete;
  SharedKernelCache& operator=(const SharedKernelCache&) = delete;

  // Returns a view of this cache for one HloModule and GPU, or std::nullopt
  // when sharing across modules is unsafe.
  //
  // Example: two H100s in different PCI slots on the same host share a key;
  // a GPU with a different core count or a module with different debug options
  // gets its own key.
  //
  // Returns std::nullopt when module enables any of:
  //  - On-disk kernel cache (xla_gpu_kernel_cache_file)
  //  - PTX or LLVM IR overrides (xla_gpu_ptx_file, xla_gpu_llvm_ir_file)
  //  - Module or LLVM IR dumps (xla_dump_to, xla_gpu_dump_llvmir)
  //
  // Compiler hooks (IR/PTX callbacks) are not checked here; skip the cache
  // when any hook is installed.
  std::optional<KernelCacheView> MakeView(
      const HloModule& module,
      const stream_executor::DeviceDescription& device_description);

 private:
  friend class KernelCacheView;
  using KeyPrefix = std::array<uint8_t, 32>;
  using EntryMap = absl::flat_hash_map<std::pair<KeyPrefix, std::string>,
                                       tsl::Future<KernelReuseCache::Entry>>;

  // Looks up a kernel by key, or runs generator to build it on a miss.
  //
  // Example: two threads ask for the same uncached kernel at once.
  //
  //   Thread 1  -> runs generator (no lock held), was_cached = false
  //   Thread 2  -> waits on Thread 1's future, was_cached = true
  //
  // If building fails, both threads get the error and the next caller retries.
  std::pair<tsl::Future<KernelReuseCache::Kernel>, bool /*was_cached*/>
  GetWithStatus(
      const KeyPrefix& key_prefix, std::string fingerprint,
      const emitters::KernelArguments& kernel_arguments,
      absl::FunctionRef<tsl::Future<KernelReuseCache::Entry>()> generator)
      ABSL_LOCKS_EXCLUDED(m_);

  const int64_t max_entries_;
  absl::Mutex m_;
  EntryMap entries_ ABSL_GUARDED_BY(m_);
};

// Non-owning view over either a single-module KernelReuseCache or a
// SharedKernelCache.
//
// Example:
//
//   KernelCacheView(&local)          -> reuse kernels within one module
//   shared.MakeView(module, device)  -> reuse kernels across modules
//
// Exposes only GetWithStatus so emitters cannot call disk Load/Export on a
// shared cache. The underlying cache must outlive this view.
class KernelCacheView {
 public:
  explicit KernelCacheView(KernelReuseCache* absl_nonnull cache);

  // Retrieves the cache entry for the given computation, or generates it
  // asynchronously using the given generator function and stores it in the
  // cache.
  std::pair<tsl::Future<KernelReuseCache::Kernel>, bool /*was_cached*/>
  GetWithStatus(
      const HloComputation* fused_computation,
      const emitters::KernelArguments& kernel_arguments,
      absl::string_view discriminator,
      absl::FunctionRef<tsl::Future<KernelReuseCache::Entry>()> generator);

  // Retrieves the cache entry for the given fingerprint, or generates it
  // asynchronously using the given generator function and stores it in the
  // cache.
  std::pair<tsl::Future<KernelReuseCache::Kernel>, bool /*was_cached*/>
  GetWithStatus(
      std::string fingerprint,
      const emitters::KernelArguments& kernel_arguments,
      absl::FunctionRef<tsl::Future<KernelReuseCache::Entry>()> generator);

 private:
  friend class SharedKernelCache;

  KernelCacheView(SharedKernelCache* absl_nonnull cache,
                  SharedKernelCache::KeyPrefix key_prefix);

  struct SharedTarget {
    SharedKernelCache* absl_nonnull cache;
    SharedKernelCache::KeyPrefix key_prefix;
  };

  std::variant<KernelReuseCache*, SharedTarget> target_;
};

// Add kernels to the cache file. Binaries are taken from binaries_to_cache,
// all other kernel properties are taken from current_cache.
// do_append makes an existing file be loaded first.
absl::Status UpdateDiskKernelCache(absl::string_view path, bool do_append,
                                   const CompilationCacheProto& current_cache);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_THUNK_EMITTER_KERNEL_REUSE_CACHE_H_
