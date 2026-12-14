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

#include "xla/backends/core/autotuner/directory_store.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "xla/autotune_cache.pb.h"
#include "xla/backends/core/autotuner/autotuner_cache_interface.h"
#include "xla/tsl/lib/io/buffered_inputstream.h"
#include "xla/tsl/lib/io/random_inputstream.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "tsl/platform/path.h"

namespace xla {

namespace {

constexpr absl::string_view kCacheFileName = "autotuner_cache.pb";

using EntriesByFingerprint =
    absl::btree_map<std::string, std::vector<autotuner::AutotuneEntry>>;

bool IsSameCacheSlot(const autotuner::AutotuneKey& a,
                     const autotuner::AutotuneKey& b) {
  return a.target().device() == b.target().device() &&
         a.target().explicit_version() == b.target().explicit_version() &&
         a.target().hlo_fingerprint() == b.target().hlo_fingerprint() &&
         a.environment().codegen_version() ==
             b.environment().codegen_version() &&
         a.environment().codegen_options_fingerprint() ==
             b.environment().codegen_options_fingerprint();
}

void UpsertEntry(EntriesByFingerprint& entries_by_fingerprint,
                 const autotuner::AutotuneEntry& entry) {
  std::vector<autotuner::AutotuneEntry>& bucket =
      entries_by_fingerprint[entry.key().target().hlo_fingerprint()];
  for (autotuner::AutotuneEntry& existing : bucket) {
    if (IsSameCacheSlot(existing.key(), entry.key())) {
      *existing.mutable_value() = entry.value();
      return;
    }
  }
  bucket.push_back(entry);
}

// Loads `cache_path` into `entries` for `(device, explicit_version)`. Treats
// kNotFound as empty and returns DataLossError on parse failure.
absl::Status LoadCacheFile(tsl::Env* env, const std::string& cache_path,
                           absl::string_view device,
                           absl::string_view explicit_version,
                           EntriesByFingerprint& entries,
                           autotuner::AutotuneCache& disk_cache) {
  // Stream from a single RandomAccessFile handle instead of calling
  // tsl::ReadFileToString (which stats then opens), avoiding truncated reads if
  // another process atomically replaces the file with a larger one in between.
  std::unique_ptr<tsl::RandomAccessFile> file;
  absl::Status open_status = env->NewRandomAccessFile(cache_path, &file);
  if (absl::IsNotFound(open_status)) {
    return absl::OkStatus();
  }
  ABSL_RETURN_IF_ERROR(open_status);

  tsl::io::RandomAccessInputStream raw_stream(file.get());
  tsl::io::BufferedInputStream stream(&raw_stream, /*buffer_bytes=*/1 << 20);
  std::string content;
  ABSL_RETURN_IF_ERROR(stream.ReadAll(&content));

  disk_cache.Clear();
  if (!disk_cache.ParseFromString(content)) {
    return absl::DataLossError("Failed to parse autotune cache file.");
  }

  int ignored_entries = 0;
  for (const autotuner::AutotuneEntry& entry : disk_cache.entries()) {
    const autotuner::AutotuneTargetKey& target = entry.key().target();
    if (target.device() != device ||
        target.explicit_version() != explicit_version) {
      ++ignored_entries;
      continue;
    }
    UpsertEntry(entries, entry);
  }
  if (ignored_entries > 0) {
    LOG(WARNING) << "Ignored " << ignored_entries
                 << " autotune cache entries for another device or explicit "
                    "version in "
                 << cache_path;
  }
  return absl::OkStatus();
}

bool SerializeCache(absl::string_view device,
                    absl::string_view explicit_version,
                    const EntriesByFingerprint& entries_by_fingerprint,
                    std::string* out, autotuner::AutotuneCache& cache) {
  cache.Clear();
  cache.set_device_scope(device);
  cache.set_explicit_version_scope(explicit_version);
  for (const auto& [fingerprint, bucket] : entries_by_fingerprint) {
    for (const autotuner::AutotuneEntry& entry : bucket) {
      *cache.add_entries() = entry;
    }
  }
  return cache.SerializeToString(out);
}

absl::Mutex& GetPathFlushMutex(absl::string_view cache_path) {
  struct PathMutexRegistry {
    absl::Mutex mu;
    // Store mutexes behind unique_ptr so references stay valid across rehashes.
    absl::flat_hash_map<std::string, std::unique_ptr<absl::Mutex>> mutexes
        ABSL_GUARDED_BY(mu);
  };
  static absl::NoDestructor<PathMutexRegistry> registry;
  std::string key = tsl::io::CleanPath(cache_path);
  absl::MutexLock lock(registry->mu);
  std::unique_ptr<absl::Mutex>& file_mu = registry->mutexes[std::move(key)];
  if (file_mu == nullptr) {
    file_mu = std::make_unique<absl::Mutex>();
  }
  return *file_mu;
}

}  // namespace

DirectoryStore::DirectoryStore(std::string directory_path, CacheMode mode)
    : directory_path_(std::move(directory_path)), mode_(mode) {}

DirectoryStore::~DirectoryStore() { Flush(); }

std::string DirectoryStore::GetCacheDir(const CacheFileKey& key) const {
  if (key.explicit_version.empty()) {
    return tsl::io::JoinPath(directory_path_, key.device);
  }
  return tsl::io::JoinPath(directory_path_, key.device, key.explicit_version);
}

std::string DirectoryStore::GetFilePath(const CacheFileKey& key) const {
  return tsl::io::JoinPath(GetCacheDir(key), kCacheFileName);
}

absl::StatusOr<std::vector<autotuner::AutotuneEntry>> DirectoryStore::Read(
    const autotuner::AutotuneTargetKey& target_key) {
  absl::MutexLock lock(mu_);
  CacheFileKey key{target_key.device(), target_key.explicit_version()};
  CacheFile& file = files_[key];

  if (!file.loaded_from_disk) {
    tsl::Env* env = tsl::Env::Default();
    std::string cache_path = GetFilePath(key);
    EntriesByFingerprint entries;
    autotuner::AutotuneCache disk_cache;

    if (absl::Status status =
            LoadCacheFile(env, cache_path, key.device, key.explicit_version,
                          entries, disk_cache);
        !status.ok()) {
      LOG(WARNING) << "Failed to read autotune cache file: " << cache_path
                   << ": " << status;
    }

    // Preserve any writes buffered on this instance before the first read.
    for (const auto& [fingerprint, bucket] : file.entries) {
      for (const autotuner::AutotuneEntry& entry : bucket) {
        UpsertEntry(entries, entry);
      }
    }
    file.entries = std::move(entries);
    file.loaded_from_disk = true;
  }

  EntriesByFingerprint::const_iterator it =
      file.entries.find(target_key.hlo_fingerprint());
  if (it == file.entries.end()) {
    return std::vector<autotuner::AutotuneEntry>{};
  }
  return it->second;
}

absl::Status DirectoryStore::Write(const autotuner::AutotuneEntry& entry) {
  if (mode_ == CacheMode::kReadOnly) {
    return absl::OkStatus();
  }

  absl::MutexLock lock(mu_);
  CacheFileKey key{entry.key().target().device(),
                   entry.key().target().explicit_version()};
  CacheFile& file = files_[key];
  UpsertEntry(file.entries, entry);
  UpsertEntry(file.pending_writes, entry);
  return absl::OkStatus();
}

void DirectoryStore::Flush() {
  if (mode_ == CacheMode::kReadOnly) {
    return;
  }
  absl::MutexLock lock(mu_);
  autotuner::AutotuneCache cache_proto;
  for (auto& [key, file] : files_) {
    if (file.pending_writes.empty()) {
      continue;
    }
    std::string cache_path = GetFilePath(key);
    if (absl::Status status = FlushFile(key, cache_path, file, cache_proto);
        !status.ok()) {
      LOG(WARNING) << "Failed to flush autotune cache to " << cache_path << ": "
                   << status;
    } else {
      file.pending_writes.clear();
    }
  }
}

absl::Status DirectoryStore::FlushFile(const CacheFileKey& key,
                                       const std::string& cache_path,
                                       CacheFile& file,
                                       autotuner::AutotuneCache& cache_proto) {
  absl::MutexLock path_lock(GetPathFlushMutex(cache_path));
  tsl::Env* env = tsl::Env::Default();
  std::string cache_dir = GetCacheDir(key);

  ABSL_RETURN_IF_ERROR(env->RecursivelyCreateDir(cache_dir));

  // Re-read the cache file right before writing to minimize the
  // concurrent-writer race window and ensure kWriteOnly merges with existing
  // entries. Abort on non-kNotFound read errors so transient I/O failures
  // cannot clobber the shared cache file.
  EntriesByFingerprint merged_entries;
  absl::Status load_status =
      LoadCacheFile(env, cache_path, key.device, key.explicit_version,
                    merged_entries, cache_proto);
  if (absl::IsDataLoss(load_status)) {
    // Retry once before treating the file as corrupt so a transient partial
    // read cannot wipe existing entries while genuinely corrupt files still
    // recover.
    merged_entries.clear();
    load_status =
        LoadCacheFile(env, cache_path, key.device, key.explicit_version,
                      merged_entries, cache_proto);
  }
  if (absl::IsDataLoss(load_status)) {
    LOG(WARNING) << "Failed to parse autotune cache file: " << cache_path
                 << "; overwriting with pending writes: " << load_status;
    merged_entries.clear();
  } else {
    ABSL_RETURN_IF_ERROR(load_status);
  }

  for (const auto& [fingerprint, bucket] : file.pending_writes) {
    for (const autotuner::AutotuneEntry& entry : bucket) {
      UpsertEntry(merged_entries, entry);
    }
  }

  std::string content;
  if (!SerializeCache(key.device, key.explicit_version, merged_entries,
                      &content, cache_proto)) {
    return absl::InternalError("Failed to serialize autotune cache.");
  }

  std::string tmp_path = tsl::io::JoinPath(cache_dir, ".tmp_cache_");
  if (!env->CreateUniqueFileName(&tmp_path, ".tmp")) {
    return absl::InternalError("Failed to create unique temp filename.");
  }
  absl::Cleanup remove_tmp = [&] { env->DeleteFile(tmp_path).IgnoreError(); };
  ABSL_RETURN_IF_ERROR(tsl::WriteStringToFile(env, tmp_path, content));
  ABSL_RETURN_IF_ERROR(env->RenameFile(tmp_path, cache_path));
  std::move(remove_tmp).Cancel();

  if (file.loaded_from_disk) {
    file.entries = std::move(merged_entries);
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<autotuner::AutotuneEntry>>
DirectoryStore::ReadAll() {
  return absl::UnimplementedError("Not implemented.");
}

}  // namespace xla
