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

#ifndef XLA_BACKENDS_CORE_AUTOTUNER_DIRECTORY_STORE_H_
#define XLA_BACKENDS_CORE_AUTOTUNER_DIRECTORY_STORE_H_

#include <compare>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/container/btree_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "xla/autotune_cache.pb.h"
#include "xla/backends/core/autotuner/autotune_cache_store.h"
#include "xla/backends/core/autotuner/autotuner_cache_interface.h"

namespace xla {

// DirectoryStore implements AutotuneCacheStore by batching autotune entries
// for a `(device, explicit_version)` scope into a binary `AutotuneCache`
// protobuf file inside a structured directory layout:
//   <directory_path>/<device>/[<explicit_version>/]autotuner_cache.pb
//
// Reads lazily load the scope's `autotuner_cache.pb` once per store instance.
// Writes are buffered in memory (and immediately visible to subsequent reads on
// the same instance) and flushed on `Flush()` or destruction via
// read-merge-write and atomic rename. If no writes occurred for a scope, no
// disk write is performed.
//
// Reads and writes are best-effort and only log warnings on I/O errors, so
// permission or disk quota issues never fail compilation. Thread-safe.
class DirectoryStore : public AutotuneCacheStore {
 public:
  DirectoryStore(std::string directory_path, CacheMode mode);
  ~DirectoryStore() override;

  absl::StatusOr<std::vector<autotuner::AutotuneEntry>> Read(
      const autotuner::AutotuneTargetKey& target_key) override;

  absl::Status Write(const autotuner::AutotuneEntry& entry) override;

  absl::StatusOr<std::vector<autotuner::AutotuneEntry>> ReadAll() override;

  // Flushes any buffered writes to disk via read-merge-write and atomic rename.
  // Called automatically by the destructor. Best-effort: logs warnings on I/O
  // errors without failing.
  void Flush();

  CacheMode GetMode() const override { return mode_; }

 private:
  struct CacheFileKey {
    std::string device;
    std::string explicit_version;

    std::strong_ordering operator<=>(const CacheFileKey& other) const = default;
  };

  struct CacheFile {
    bool loaded_from_disk = false;
    // Entries loaded from disk and/or written on this instance, keyed by
    // hlo_fingerprint.
    absl::btree_map<std::string, std::vector<autotuner::AutotuneEntry>> entries;
    // Entries written on this instance since the last flush. Kept apart from
    // `entries` so that a flush does not write back entries that were only
    // read, which another process may have updated on disk since.
    absl::btree_map<std::string, std::vector<autotuner::AutotuneEntry>>
        pending_writes;
  };

  std::string GetCacheDir(const CacheFileKey& key) const;
  std::string GetFilePath(const CacheFileKey& key) const;

  absl::Status FlushFile(const CacheFileKey& key, const std::string& cache_path,
                         CacheFile& file, autotuner::AutotuneCache& cache_proto)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  const std::string directory_path_;
  const CacheMode mode_;

  absl::Mutex mu_;
  absl::btree_map<CacheFileKey, CacheFile> files_ ABSL_GUARDED_BY(mu_);
};

}  // namespace xla

#endif  // XLA_BACKENDS_CORE_AUTOTUNER_DIRECTORY_STORE_H_
