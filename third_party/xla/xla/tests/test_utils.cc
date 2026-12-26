/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/tests/test_utils.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/random/random.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "third_party/gloop/util/gtl/c_memcpy.h"
#include "xla/hlo/analysis/hlo_dataflow_analysis.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/primitive_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_value.h"
#include "xla/service/hlo_verifier.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/constraint_propagator.h"
#include "xla/tests/constraint_state.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/fingerprint.h"
#include "tsl/platform/path.h"

namespace xla {

namespace {

// Reduce, ReduceWindow, and SelectAndScatter ops may need a non-random
// initialization value.
bool NeedsInitValue(const HloUse& use) {
  const HloInstruction* const instruction = use.instruction;
  const HloOpcode opcode = instruction->opcode();
  const int64_t op_num = use.operand_number;
  return ((opcode == HloOpcode::kReduceWindow && op_num == 1) ||
          (opcode == HloOpcode::kSelectAndScatter && op_num == 2) ||
          (opcode == HloOpcode::kReduce &&
           op_num >= instruction->operand_count() / 2));
}

bool IsDataFormattingOp(const HloInstruction* instruction,
                        bool treat_gte_as_data_formatting) {
  switch (instruction->opcode()) {
    case HloOpcode::kConvert:
    case HloOpcode::kReducePrecision:
    case HloOpcode::kCopy:
    case HloOpcode::kReshape:
    case HloOpcode::kTranspose:
    case HloOpcode::kSlice:
    case HloOpcode::kBitcast:
      return true;
    case HloOpcode::kCustomCall:
      return instruction->custom_call_target() == "AssumeGatherIndicesInBound";
    case HloOpcode::kGetTupleElement:
      return treat_gte_as_data_formatting;
    default:
      return false;
  }
}

void FindConstrainedUsesHelper(
    const HloDataflowAnalysis& dataflow, const HloInstruction& instruction,
    bool treat_gte_as_data_formatting,
    absl::flat_hash_set<const HloInstruction*>& visited,
    std::vector<HloUse>& constrained_uses) {
  auto [it, inserted] = visited.insert(&instruction);
  if (!inserted) {
    return;
  }

  for (const auto& pair : dataflow.GetInstructionValueSet(&instruction)) {
    for (const HloValue* value : pair.second.values()) {
      for (const HloUse& use : value->GetUses()) {
        HloInstruction* const user = use.instruction;
        const HloOpcode opcode = user->opcode();
        const int64_t op_num = use.operand_number;

        if ((opcode == HloOpcode::kDynamicSlice && op_num >= 1) ||
            (opcode == HloOpcode::kDynamicUpdateSlice && op_num >= 2)) {
          constrained_uses.push_back(use);
        } else if ((opcode == HloOpcode::kGather ||
                    opcode == HloOpcode::kScatter) &&
                   op_num == 1) {
          constrained_uses.push_back(use);
        } else if (opcode == HloOpcode::kFusion) {
          // Fusions can have unused operands with no corresponding parameter.
          if (op_num < user->fused_parameters().size()) {
            const HloInstruction* const to_analyze =
                user->fused_parameter(op_num);
            FindConstrainedUsesHelper(dataflow, *to_analyze,
                                      treat_gte_as_data_formatting, visited,
                                      constrained_uses);
          }
        } else if (NeedsInitValue(use)) {
          constrained_uses.push_back(use);
        } else if (IsDataFormattingOp(user, treat_gte_as_data_formatting)) {
          FindConstrainedUsesHelper(dataflow, *user,
                                    treat_gte_as_data_formatting, visited,
                                    constrained_uses);
        } else if (opcode == HloOpcode::kSort &&
                   (user->operand_count() >= 2 ||
                    Cast<const HloSortInstruction>(user)->is_stable()) &&
                   op_num == 0) {
          // Operand 0 of sort is the array of keys used for key/value
          // (two-operand) kSort instructions. Since sort stability is not
          // guaranteed, constrain keys of key-value sort not to have
          // duplicates, since otherwise the value order may legitimately
          // differ.
          constrained_uses.push_back(use);
        }
      }
    }
  }
}

// Use dataflow analysis on each parameter to see if there are uses that would
// be problematic when generating input data.  Returns the list of
// instructions that correspond to their uses.
//
// Should be paired with the ResolveParameterConstraints() function below.
std::vector<HloUse> FindConstrainedUses(const HloDataflowAnalysis& dataflow,
                                        const HloInstruction& param,
                                        bool treat_gte_as_data_formatting) {
  std::vector<HloUse> constrained_uses;
  absl::flat_hash_set<const HloInstruction*> visited;
  FindConstrainedUsesHelper(dataflow, param, treat_gte_as_data_formatting,
                            visited, constrained_uses);
  return constrained_uses;
}

// Process-wide in-memory and optional on-disk cache for generated fake argument
// literals keyed by canonical shape, layout, constraint profile, base seed, and
// variant index.
//
// In-memory entries are capped at 8 GiB by default with LRU eviction so
// long-lived benchmark runners reuse tensors across sequential module runs
// without unbounded memory growth. When `XLA_ARGUMENT_CACHE_DIR` is set,
// entries up to 4 GiB also persist as `.xlatensor` files with a 4096-byte
// page-aligned header before raw host buffer bytes, capped at 8 GiB of tracked
// disk usage by default. This layout supports parallel striped `pread` without
// 2 GiB protobuf limits.
class FakeArgumentCache {
 public:
  static FakeArgumentCache& Instance() {
    static absl::NoDestructor<FakeArgumentCache> instance;
    return *instance;
  }

  // Looks up a cached literal by `key`. Checks the in-memory LRU cache first,
  // then falls back to `XLA_ARGUMENT_CACHE_DIR` if configured. Promotes hits to
  // the front of the LRU list and populates the in-memory cache on disk hits.
  std::shared_ptr<const Literal> Lookup(absl::string_view key,
                                        const Shape& normalized_shape)
      ABSL_LOCKS_EXCLUDED(mu_) {
    {
      absl::MutexLock lock(mu_);
      auto it = entries_.find(key);
      if (it != entries_.end()) {
        lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
        auto disk_it = disk_entries_.find(key);
        if (disk_it != disk_entries_.end()) {
          disk_lru_list_.splice(disk_lru_list_.begin(), disk_lru_list_,
                                disk_it->second);
        }
        return it->second->literal;
      }
    }

    std::string cache_dir = GetCacheDir();
    if (!cache_dir.empty()) {
      const std::string file_path =
          GetFilePath(cache_dir, key, normalized_shape);
      if (absl::StatusOr<Literal> loaded =
              TryLoadFromDisk(file_path, normalized_shape);
          loaded.ok()) {
        auto shared_lit = std::make_shared<const Literal>(*std::move(loaded));
        InsertInMemory(key, shared_lit);
        RecordDiskEntryAndEvict(key, file_path, shared_lit->size_bytes());
        return shared_lit;
      }
    }
    return nullptr;
  }

  // Inserts a newly generated literal into the in-memory LRU cache and, when
  // `XLA_ARGUMENT_CACHE_DIR` is set, persists it as a `.xlatensor` file.
  void Insert(absl::string_view key, std::shared_ptr<const Literal> literal)
      ABSL_LOCKS_EXCLUDED(mu_) {
    InsertInMemory(key, literal);
    std::string cache_dir = GetCacheDir();
    if (!cache_dir.empty()) {
      TrySaveToDisk(cache_dir, key, *literal);
    }
  }

  // Clears all in-memory entries and tracked disk LRU state, and resets
  // capacity limits to their defaults.
  void Clear() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    entries_.clear();
    lru_list_.clear();
    total_bytes_ = 0;
    max_in_memory_bytes_ = kDefaultMaxInMemoryCacheBytes;
    disk_entries_.clear();
    disk_lru_list_.clear();
    total_disk_bytes_ = 0;
    max_disk_bytes_ = kDefaultMaxDiskCacheBytes;
  }

  // Overrides the in-memory and on-disk byte capacity limits for unit testing.
  void SetLimitsForTest(int64_t max_in_memory_bytes, int64_t max_disk_bytes)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    max_in_memory_bytes_ = max_in_memory_bytes;
    max_disk_bytes_ = max_disk_bytes;
  }

 private:
  struct MemoryCacheEntry {
    std::string key;
    std::shared_ptr<const Literal> literal;
  };

  struct DiskCacheEntry {
    std::string key;
    std::string file_path;
    int64_t bytes = 0;
  };

  // Binary layout of a `.xlatensor` cache file:
  //   [0..8)    : magic bytes "XLATNSR1"
  //   [8..16)   : host-endian uint64_t format version (kFormatVersion)
  //   [16..24)  : host-endian uint64_t payload size in bytes
  //   [24..4096): zero padding to 4096-byte page boundary
  //   [4096..)  : raw host Literal buffer bytes
  static constexpr absl::string_view kFileMagic = "XLATNSR1";
  static constexpr uint64_t kFormatVersion = 1;
  static constexpr size_t kHeaderVersionOffset = 8;
  static constexpr size_t kHeaderPayloadBytesOffset = 16;
  static constexpr size_t kHeaderUsedBytes = 24;
  static constexpr int64_t kPayloadOffset = 4096;
  static constexpr int64_t kIoChunkBytes = 16LL << 20;                 // 16 MiB
  static constexpr int64_t kDefaultMaxInMemoryCacheBytes = 8LL << 30;  // 8 GiB
  static constexpr int64_t kDefaultMaxDiskCacheBytes = 8LL << 30;      // 8 GiB
  static constexpr int64_t kMaxSingleEntryBytes = 4LL << 30;           // 4 GiB

  static_assert(kFileMagic.size() == kHeaderVersionOffset);
  static_assert(kHeaderUsedBytes <= kPayloadOffset);

  static std::string GetCacheDir() {
    const char* env_dir = std::getenv("XLA_ARGUMENT_CACHE_DIR");
    return env_dir != nullptr ? std::string(env_dir) : std::string();
  }

  // Computes the deterministic sharded path for a cached tensor:
  // `<cache_dir>/v1/<type>_<dims>/<2-char-shard>/<32-char-fp128>.xlatensor`.
  static std::string GetFilePath(absl::string_view cache_dir,
                                 absl::string_view key, const Shape& shape) {
    tsl::Fprint128 fp = tsl::Fingerprint128(key);
    std::string fp_hex = absl::StrFormat("%016x%016x", fp.high64, fp.low64);
    std::string shape_dir = absl::StrCat(
        primitive_util::LowercasePrimitiveTypeName(shape.element_type()), "_",
        absl::StrJoin(shape.dimensions(), "x"));
    return tsl::io::JoinPath(cache_dir, "v1", shape_dir, fp_hex.substr(0, 2),
                             absl::StrCat(fp_hex, ".xlatensor"));
  }

  // Loads a `.xlatensor` file from `file_path`, validating its magic header,
  // version, and exact byte size. Uses parallel 16 MiB striped `pread`s for
  // payloads of at least 32 MiB. Deletes corrupted or truncated files
  // automatically.
  static absl::StatusOr<Literal> TryLoadFromDisk(
      const std::string& file_path, const Shape& normalized_shape) {
    tsl::Env* env = tsl::Env::Default();
    std::unique_ptr<tsl::RandomAccessFile> file;
    ABSL_RETURN_IF_ERROR(env->NewRandomAccessFile(file_path, &file));

    absl::StatusOr<Literal> result = [&]() -> absl::StatusOr<Literal> {
      char header_buf[kHeaderUsedBytes];
      absl::string_view header_piece;
      ABSL_RETURN_IF_ERROR(file->Read(
          0, header_piece, absl::MakeSpan(header_buf, sizeof(header_buf))));
      if (header_piece.size() != sizeof(header_buf) ||
          header_piece.substr(0, kFileMagic.size()) != kFileMagic) {
        return InvalidArgument("Invalid xlatensor header in %s", file_path);
      }
      uint64_t version = 0;
      uint64_t payload_bytes = 0;
      std::memcpy(&version, header_piece.data() + kHeaderVersionOffset,
                  sizeof(uint64_t));
      std::memcpy(&payload_bytes,
                  header_piece.data() + kHeaderPayloadBytesOffset,
                  sizeof(uint64_t));

      ABSL_ASSIGN_OR_RETURN(Literal literal, Literal::Make(normalized_shape));
      const int64_t expected_bytes = literal.size_bytes();
      if (expected_bytes < 0 || version != kFormatVersion ||
          payload_bytes != static_cast<uint64_t>(expected_bytes)) {
        return InvalidArgument("Mismatched xlatensor size in %s", file_path);
      }

      char* dst = static_cast<char*>(literal.untyped_data());
      auto read_chunk = [&](int64_t offset, int64_t len) -> absl::Status {
        absl::string_view chunk_piece;
        ABSL_RETURN_IF_ERROR(file->Read(
            static_cast<uint64_t>(kPayloadOffset + offset), chunk_piece,
            absl::MakeSpan(dst + offset, static_cast<size_t>(len))));
        if (chunk_piece.size() != static_cast<size_t>(len)) {
          return InvalidArgument("Short read from %s", file_path);
        }
        if (chunk_piece.data() != dst + offset) {
          std::memcpy(dst + offset, chunk_piece.data(),
                      static_cast<size_t>(len));
        }
        return absl::OkStatus();
      };

      if (expected_bytes >= kIoChunkBytes * 2) {
        const int64_t num_chunks =
            CeilOfRatio<int64_t>(expected_bytes, kIoChunkBytes);
        Shape work_shape = ShapeUtil::MakeShape(U8, {num_chunks});
        ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachIndexParallelWithStatus(
            work_shape,
            [&](absl::Span<const int64_t> idx,
                int /*thread_id*/) -> absl::StatusOr<bool> {
              const int64_t offset = idx[0] * kIoChunkBytes;
              const int64_t len =
                  std::min<int64_t>(kIoChunkBytes, expected_bytes - offset);
              ABSL_RETURN_IF_ERROR(read_chunk(offset, len));
              return true;
            }));
      } else if (expected_bytes > 0) {
        ABSL_RETURN_IF_ERROR(read_chunk(/*offset=*/0, expected_bytes));
      }
      return literal;
    }();
    if (!result.ok()) {
      file.reset();
      env->DeleteFile(file_path).IgnoreError();
    }
    return result;
  }

  // Atomically writes `literal` to a temporary file and renames it into place
  // so concurrent readers never observe partial writes.
  void TrySaveToDisk(absl::string_view cache_dir, absl::string_view key,
                     const Literal& literal) ABSL_LOCKS_EXCLUDED(mu_) {
    const int64_t bytes = literal.size_bytes();
    int64_t max_disk_bytes = 0;
    {
      absl::MutexLock lock(mu_);
      max_disk_bytes = max_disk_bytes_;
    }
    if (bytes <= 0 || bytes > kMaxSingleEntryBytes || bytes > max_disk_bytes) {
      return;
    }
    std::string file_path = GetFilePath(cache_dir, key, literal.shape());
    tsl::Env* env = tsl::Env::Default();
    if (env->FileExists(file_path).ok()) {
      RecordDiskEntryAndEvict(key, file_path, bytes);
      return;
    }
    std::string dir_path(tsl::io::Dirname(file_path));
    if (!env->RecursivelyCreateDir(dir_path).ok()) {
      return;
    }

    static std::atomic<uint64_t> next_tmp_seq{1};
    absl::BitGen bitgen;
    const uint64_t nonce = absl::Uniform<uint64_t>(bitgen);
    const uint64_t seq = next_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    std::string tmp_path = absl::StrFormat("%s.tmp.%016x.%u.%u", file_path,
                                           nonce, env->NowMicros(), seq);
    std::unique_ptr<tsl::WritableFile> out;
    if (!env->NewWritableFile(tmp_path, &out).ok()) {
      return;
    }

    std::string header(static_cast<size_t>(kPayloadOffset), '\0');
    gtl::c_memcpy(header, kFileMagic);
    const uint64_t version = kFormatVersion;
    const uint64_t payload_bytes = static_cast<uint64_t>(bytes);
    std::memcpy(header.data() + kHeaderVersionOffset, &version,
                sizeof(uint64_t));
    std::memcpy(header.data() + kHeaderPayloadBytesOffset, &payload_bytes,
                sizeof(uint64_t));
    absl::Status status = out->Append(header);
    const char* src = static_cast<const char*>(literal.untyped_data());
    for (int64_t offset = 0; status.ok() && offset < bytes;
         offset += kIoChunkBytes) {
      const int64_t chunk_len =
          std::min<int64_t>(kIoChunkBytes, bytes - offset);
      status = out->Append(
          absl::string_view(src + offset, static_cast<size_t>(chunk_len)));
    }
    if (status.ok()) {
      status = out->Close();
    } else {
      out->Close().IgnoreError();
    }
    if (!status.ok()) {
      env->DeleteFile(tmp_path).IgnoreError();
      return;
    }
    if (!env->RenameFile(tmp_path, file_path).ok()) {
      env->DeleteFile(tmp_path).IgnoreError();
      return;
    }
    RecordDiskEntryAndEvict(key, file_path, bytes);
  }

  // Tracks a `.xlatensor` file in the on-disk LRU list and deletes the oldest
  // tracked files outside the mutex lock when total usage exceeds
  // `max_disk_bytes_`.
  void RecordDiskEntryAndEvict(absl::string_view key,
                               const std::string& file_path, int64_t bytes)
      ABSL_LOCKS_EXCLUDED(mu_) {
    std::vector<std::string> files_to_delete;
    {
      absl::MutexLock lock(mu_);
      if (bytes <= 0 || bytes > max_disk_bytes_) {
        return;
      }
      auto it = disk_entries_.find(key);
      if (it != disk_entries_.end()) {
        disk_lru_list_.splice(disk_lru_list_.begin(), disk_lru_list_,
                              it->second);
        return;
      }
      while (total_disk_bytes_ + bytes > max_disk_bytes_ &&
             !disk_lru_list_.empty()) {
        const DiskCacheEntry& victim = disk_lru_list_.back();
        files_to_delete.push_back(victim.file_path);
        total_disk_bytes_ -= victim.bytes;
        disk_entries_.erase(victim.key);
        disk_lru_list_.pop_back();
      }
      disk_lru_list_.push_front(
          DiskCacheEntry{std::string(key), file_path, bytes});
      disk_entries_.emplace(disk_lru_list_.front().key, disk_lru_list_.begin());
      total_disk_bytes_ += bytes;
    }
    tsl::Env* env = tsl::Env::Default();
    for (const std::string& victim_path : files_to_delete) {
      env->DeleteFile(victim_path).IgnoreError();
    }
  }

  // Inserts `literal` into the in-memory LRU cache, evicting least-recently
  // used entries until the new entry fits within `max_in_memory_bytes_`.
  void InsertInMemory(absl::string_view key,
                      std::shared_ptr<const Literal> literal)
      ABSL_LOCKS_EXCLUDED(mu_) {
    const int64_t bytes = literal->size_bytes();
    if (bytes <= 0 || bytes > kMaxSingleEntryBytes) {
      return;
    }
    absl::MutexLock lock(mu_);
    if (bytes > max_in_memory_bytes_) {
      return;
    }
    auto existing = entries_.find(key);
    if (existing != entries_.end()) {
      lru_list_.splice(lru_list_.begin(), lru_list_, existing->second);
      return;
    }
    while (total_bytes_ + bytes > max_in_memory_bytes_ && !lru_list_.empty()) {
      const MemoryCacheEntry& victim = lru_list_.back();
      total_bytes_ -= victim.literal->size_bytes();
      entries_.erase(victim.key);
      lru_list_.pop_back();
    }
    lru_list_.push_front(
        MemoryCacheEntry{std::string(key), std::move(literal)});
    entries_.emplace(lru_list_.front().key, lru_list_.begin());
    total_bytes_ += bytes;
  }

  absl::Mutex mu_;
  std::list<MemoryCacheEntry> lru_list_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<std::string, std::list<MemoryCacheEntry>::iterator>
      entries_ ABSL_GUARDED_BY(mu_);
  int64_t total_bytes_ ABSL_GUARDED_BY(mu_) = 0;
  int64_t max_in_memory_bytes_ ABSL_GUARDED_BY(mu_) =
      kDefaultMaxInMemoryCacheBytes;

  std::list<DiskCacheEntry> disk_lru_list_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<std::string, std::list<DiskCacheEntry>::iterator>
      disk_entries_ ABSL_GUARDED_BY(mu_);
  int64_t total_disk_bytes_ ABSL_GUARDED_BY(mu_) = 0;
  int64_t max_disk_bytes_ ABSL_GUARDED_BY(mu_) = kDefaultMaxDiskCacheBytes;
};

// Per-invocation state for `MakeFakeArguments` /
// `MakeDataflowConstrainedArguments` when argument caching is enabled. Tracks
// how many times each canonical `(shape, constraint)` key has been requested in
// the current module so repeated parameters cycle through `0 ..
// max_variants_per_shape - 1`.
struct FakeArgumentCacheContext {
  static constexpr int64_t kMinCacheableBytesFloor = 64 * 1024;  // 64 KiB
  uint32_t base_seed_token = 0;
  int max_variants_per_shape = 2;
  int64_t min_cached_argument_bytes = kMinCacheableBytesFloor;
  absl::flat_hash_map<std::string, int> occurrence_counts;
};

// Initializes a `FakeArgumentCacheContext` from `options` and `engine` without
// mutating `engine` (a copy is used to sample `base_seed_token`).
std::optional<FakeArgumentCacheContext> MaybeCreateCacheContext(
    const FakeArgumentsOptions& options, const std::minstd_rand0* engine) {
  if (!options.cache_arguments || engine == nullptr ||
      options.max_cached_variants_per_shape <= 0) {
    return std::nullopt;
  }
  FakeArgumentCacheContext cache_ctx;
  std::minstd_rand0 copy = *engine;
  cache_ctx.base_seed_token = static_cast<uint32_t>(copy());
  cache_ctx.max_variants_per_shape = options.max_cached_variants_per_shape;
  cache_ctx.min_cached_argument_bytes =
      std::max<int64_t>(FakeArgumentCacheContext::kMinCacheableBytesFloor,
                        options.min_cached_argument_bytes);
  return cache_ctx;
}

// Clones an array literal, parallelizing the `memcpy` across worker threads for
// buffers of at least 32 MiB.
absl::StatusOr<Literal> CloneArrayLiteralParallel(const Literal& src) {
  ABSL_ASSIGN_OR_RETURN(Literal dst, Literal::Make(src.shape()));
  const int64_t total_bytes = dst.size_bytes();
  CHECK_EQ(src.size_bytes(), total_bytes);
  if (total_bytes <= 0) {
    return dst;
  }
  const char* src_ptr = static_cast<const char*>(src.untyped_data());
  char* dst_ptr = static_cast<char*>(dst.untyped_data());
  constexpr int64_t kParallelCopyChunkBytes = 16LL << 20;  // 16 MiB
  if (total_bytes >= kParallelCopyChunkBytes * 2 &&
      ShapeUtil::GetForEachIndexParallelThreadCount() > 1) {
    const int64_t num_chunks =
        CeilOfRatio<int64_t>(total_bytes, kParallelCopyChunkBytes);
    Shape work_shape = ShapeUtil::MakeShape(U8, {num_chunks});
    ShapeUtil::ForEachIndexParallel(
        work_shape,
        [&](absl::Span<const int64_t> idx,
            int /*thread_id*/) -> absl::StatusOr<bool> {
          const int64_t offset = idx[0] * kParallelCopyChunkBytes;
          const int64_t len =
              std::min<int64_t>(kParallelCopyChunkBytes, total_bytes - offset);
          std::memcpy(dst_ptr + offset, src_ptr + offset,
                      static_cast<size_t>(len));
          return true;
        });
  } else {
    std::memcpy(dst_ptr, src_ptr, static_cast<size_t>(total_bytes));
  }
  return dst;
}

// Strips device-specific tiling, tail padding, element-size-in-bits (`E(n)`),
// memory-space tags, and split configs from `shape` so host `Literal` buffers
// are allocated and cached in a canonical untiled host layout.
Shape NormalizeShapeForArgumentCache(const Shape& shape) {
  Shape normalized_shape = ShapeUtil::DeviceShapeToHostShape(shape);
  if (!normalized_shape.has_layout()) {
    LayoutUtil::SetToDefaultLayout(&normalized_shape);
  }
  normalized_shape.mutable_layout()->clear_split_configs();
  return normalized_shape;
}

// Restores a non-default layout memory space (such as
// `Layout::kHostMemorySpace` for pinned host parameters) from `original_shape`
// onto a cached host literal.
void RestoreOriginalMemorySpace(const Shape& original_shape, Literal* literal) {
  const int64_t memory_space = LayoutUtil::MemorySpace(original_shape);
  if (memory_space != Layout::kDefaultMemorySpace) {
    literal->mutable_shape_do_not_use()->mutable_layout()->set_memory_space(
        memory_space);
  }
}

struct FakeLiteralGenerationOptions {
  std::optional<std::pair<int64_t, int64_t>> limit;
  bool is_sorted = false;
  bool no_duplicates = false;
  bool use_large_range = false;
  std::optional<int64_t> max_bits_of_precision;
  std::optional<int64_t> index_alignment;
  std::optional<uint64_t> index_known_zeroes;
  std::optional<ConstraintInterval> interval;
};

// Formats the canonical base cache key encoding the normalized shape, layout,
// dataflow/value constraints, and base RNG seed token.
std::string BuildFakeArgumentCacheKey(
    const Shape& normalized_shape,
    const FakeLiteralGenerationOptions& gen_options, uint32_t base_seed_token) {
  std::string interval_key = "none";
  if (gen_options.interval.has_value() &&
      !gen_options.interval->IsUnconstrained()) {
    interval_key = absl::StrFormat(
        "%016x:%016x:%d", absl::bit_cast<uint64_t>(gen_options.interval->min),
        absl::bit_cast<uint64_t>(gen_options.interval->max),
        gen_options.interval->exclude_zero ? 1 : 0);
  }
  return absl::StrFormat(
      "v1|s=%s|sorted=%d|nd=%d|lr=%d|mb=%s|lim=%s|al=%s|kz=%s|iv=%s|seed=%u",
      ShapeUtil::HumanStringWithLayout(normalized_shape), gen_options.is_sorted,
      gen_options.no_duplicates, gen_options.use_large_range,
      gen_options.max_bits_of_precision.has_value()
          ? absl::StrCat(*gen_options.max_bits_of_precision)
          : "none",
      gen_options.limit.has_value()
          ? absl::StrCat(gen_options.limit->first, ":",
                         gen_options.limit->second)
          : "none",
      gen_options.index_alignment.has_value()
          ? absl::StrCat(*gen_options.index_alignment)
          : "none",
      gen_options.index_known_zeroes.has_value()
          ? absl::StrFormat("%x", *gen_options.index_known_zeroes)
          : "none",
      interval_key, base_seed_token);
}

// Returns true if `type` and its structural constraints represent bulk
// floating-point or narrow (<= 8-bit) quantized weight/activation data safe to
// reuse across identically shaped parameters. Predicates, >= 16-bit integer
// tensors (commonly used for gather/scatter/ragged/MoE routing indices, CSR
// offsets, and step counters), precision-capped values, and
// bounded/sorted/unique index arrays are excluded so per-parameter control-flow
// and data-dependent memory access patterns are not altered by caching.
bool IsCacheableFakeArgumentType(
    PrimitiveType type, const FakeLiteralGenerationOptions& gen_options) {
  if (gen_options.is_sorted || gen_options.no_duplicates ||
      gen_options.limit.has_value() ||
      gen_options.max_bits_of_precision.has_value()) {
    return false;
  }
  return primitive_util::IsFloatingPointType(type) ||
         (primitive_util::IsIntegralType(type) &&
          primitive_util::BitWidth(type) <= 8);
}

// Advances a `std::minstd_rand0` engine by `steps` transitions in O(log(steps))
// time using binary modular exponentiation, matching `AdvanceMinstdRand0` in
// `literal_util.cc`.
std::minstd_rand0 AdvanceMinstdRand0(std::minstd_rand0 engine, uint64_t steps) {
  if (steps == 0) {
    return engine;
  }
  constexpr uint64_t kModulus = std::minstd_rand0::modulus;
  constexpr uint64_t kMultiplier = std::minstd_rand0::multiplier;
  uint64_t state = engine();
  uint64_t remaining = steps - 1;
  uint64_t base = kMultiplier;
  uint64_t factor = 1;
  while (remaining > 0) {
    if ((remaining & 1) != 0) {
      factor = (factor * base) % kModulus;
    }
    base = (base * base) % kModulus;
    remaining >>= 1;
  }
  state = (state * factor) % kModulus;
  return std::minstd_rand0(static_cast<std::minstd_rand0::result_type>(state));
}

// Computes the exact number of `std::minstd_rand0` transitions that
// `MakeFakeLiteral` consumes for a cacheable static array `normalized_shape`
// with at least `kMinCacheableElements` (16,384) elements. Advancing `*engine`
// by this step count on both cache hits and misses keeps `*engine` bit-for-bit
// aligned with `cache_arguments = false` for all subsequent uncached
// parameters.
uint64_t ComputeCachedFakeLiteralEngineSteps(
    const Shape& normalized_shape, bool use_large_range,
    std::optional<ConstraintInterval> interval) {
  const uint64_t num_elements =
      static_cast<uint64_t>(ShapeUtil::ElementsIn(normalized_shape));
  if (num_elements == 0) {
    return 0;
  }
  const PrimitiveType type = normalized_shape.element_type();
  if (primitive_util::IsFloatingPointType(type)) {
    const uint64_t steps_per_element = primitive_util::FloatingPointTypeSwitch(
        [&](auto primitive_type_constant) -> uint64_t {
          using FloatT = primitive_util::NativeTypeOf<primitive_type_constant>;
          using GeneratorT =
              std::conditional_t<sizeof(FloatT) < sizeof(float), float, FloatT>;
          constexpr int bit_width =
              primitive_util::BitWidth(primitive_type_constant);
          if constexpr (bit_width <= 4) {
            return 1;
          } else {
            if (use_large_range) {
              return sizeof(FloatT) >= sizeof(double) ? 3 : 2;
            }
            GeneratorT min = std::max<GeneratorT>(
                static_cast<GeneratorT>(-0.1),
                static_cast<GeneratorT>(std::numeric_limits<FloatT>::lowest()));
            GeneratorT max = std::min<GeneratorT>(
                static_cast<GeneratorT>(0.2),
                static_cast<GeneratorT>(std::numeric_limits<FloatT>::max()));
            if (interval.has_value() && !interval->IsUnconstrained()) {
              min = interval->min == ConstraintInterval::kMin
                        ? min
                        : static_cast<GeneratorT>(interval->min);
              max = interval->max == ConstraintInterval::kMax
                        ? max
                        : static_cast<GeneratorT>(interval->max);
              if (interval->max == ConstraintInterval::kMax && min > max) {
                max = min + static_cast<GeneratorT>(0.3);
              } else if (interval->min == ConstraintInterval::kMin &&
                         max < min) {
                min = max - static_cast<GeneratorT>(0.3);
              }
            }
            if (min == max) {
              return 0;
            }
            return sizeof(FloatT) >= sizeof(double) ? 2 : 1;
          }
        },
        type);
    return num_elements * steps_per_element;
  }
  // Cacheable integral types are <= 8 bits (`span_minus_1 <= 255 < 2^20`),
  // which consume exactly 1 RNG transition per element.
  return num_elements;
}

absl::StatusOr<Literal> MakeUncachedFakeLiteral(
    const Shape& shape, std::minstd_rand0* engine,
    const FakeLiteralGenerationOptions& gen_options) {
  return MakeFakeLiteral(
      shape, engine, gen_options.limit, gen_options.is_sorted,
      gen_options.no_duplicates, gen_options.use_large_range,
      gen_options.max_bits_of_precision, gen_options.index_alignment,
      gen_options.index_known_zeroes, /*float_generator=*/nullptr,
      gen_options.interval);
}

// Looks up or generates a cached normalized static array literal for `shape`
// when `cache_ctx` is non-null and `shape` is cache-eligible. On both cache
// hits and misses, `*engine` advances by the exact jump-ahead transition count
// `MakeFakeLiteral` would consume so subsequent uncached parameters receive
// identical RNG values as `cache_arguments = false`. Returns `nullptr` (without
// advancing `*engine`) when `shape` is not cacheable.
absl::StatusOr<std::shared_ptr<const Literal>> TryGetOrInsertCachedArrayLiteral(
    const Shape& shape, std::minstd_rand0* engine,
    const FakeLiteralGenerationOptions& gen_options,
    FakeArgumentCacheContext* cache_ctx) {
  // Match `kMinElementsPerPartition` in `literal_util.cc` so every cached array
  // uses the fixed-step parallel RNG schedule and has a deterministic jump
  // distance.
  constexpr int64_t kMinCacheableElements = 16384;
  if (engine == nullptr || cache_ctx == nullptr ||
      cache_ctx->max_variants_per_shape <= 0 ||
      !shape.IsArrayExcludingBuffer() || !shape.is_static() ||
      !IsCacheableFakeArgumentType(shape.element_type(), gen_options)) {
    return std::shared_ptr<const Literal>(nullptr);
  }

  Shape normalized_shape = NormalizeShapeForArgumentCache(shape);
  if (ShapeUtil::ByteSizeOf(normalized_shape) <
          cache_ctx->min_cached_argument_bytes ||
      ShapeUtil::ElementsIn(normalized_shape) < kMinCacheableElements) {
    return std::shared_ptr<const Literal>(nullptr);
  }

  const uint64_t engine_steps = ComputeCachedFakeLiteralEngineSteps(
      normalized_shape, gen_options.use_large_range, gen_options.interval);
  const std::string base_key = BuildFakeArgumentCacheKey(
      normalized_shape, gen_options, cache_ctx->base_seed_token);
  const int variant_idx = (cache_ctx->occurrence_counts[base_key]++) %
                          cache_ctx->max_variants_per_shape;
  const std::string full_key = absl::StrCat(base_key, "|v=", variant_idx);

  if (std::shared_ptr<const Literal> cached =
          FakeArgumentCache::Instance().Lookup(full_key, normalized_shape)) {
    *engine = AdvanceMinstdRand0(*engine, engine_steps);
    return cached;
  }

  // Derive a deterministic per-key leaf RNG engine from the 64-bit fingerprint
  // of `full_key` so generated contents depend only on the canonical key, then
  // jump `*engine` ahead by `engine_steps` so subsequent uncached parameters
  // observe the exact same RNG state as `cache_arguments = false`.
  const uint64_t key_fp = tsl::Fingerprint64(full_key);
  const auto leaf_seed = static_cast<std::minstd_rand0::result_type>(
      (key_fp % (std::minstd_rand0::modulus - 1)) + 1);
  std::minstd_rand0 leaf_engine(leaf_seed);
  ABSL_ASSIGN_OR_RETURN(
      Literal generated,
      MakeUncachedFakeLiteral(normalized_shape, &leaf_engine, gen_options));
  auto shared_lit = std::make_shared<const Literal>(std::move(generated));
  FakeArgumentCache::Instance().Insert(full_key, shared_lit);
  *engine = AdvanceMinstdRand0(*engine, engine_steps);
  return shared_lit;
}

// Generates or retrieves an owned fake literal for `shape`, decomposing tuples
// recursively and cloning cached array literals when `cache_ctx` is non-null.
absl::StatusOr<Literal> MakeCachedFakeLiteral(
    const Shape& shape, std::minstd_rand0* engine,
    const FakeLiteralGenerationOptions& gen_options,
    FakeArgumentCacheContext* cache_ctx) {
  if (shape.IsTuple()) {
    std::vector<Literal> elements;
    const std::vector<Shape>& shape_tuple_shapes = shape.tuple_shapes();
    elements.reserve(shape_tuple_shapes.size());
    for (const Shape& element_shape : shape_tuple_shapes) {
      ABSL_ASSIGN_OR_RETURN(
          Literal element,
          MakeCachedFakeLiteral(element_shape, engine, gen_options, cache_ctx));
      elements.push_back(std::move(element));
    }
    return LiteralUtil::MakeTupleOwned(std::move(elements));
  }

  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<const Literal> cached,
      TryGetOrInsertCachedArrayLiteral(shape, engine, gen_options, cache_ctx));
  if (cached != nullptr) {
    ABSL_ASSIGN_OR_RETURN(Literal cloned, CloneArrayLiteralParallel(*cached));
    RestoreOriginalMemorySpace(shape, &cloned);
    return cloned;
  }

  return MakeUncachedFakeLiteral(shape, engine, gen_options);
}

struct ParameterConstraints {
  // Options for generating the parameter's literal, derived from its
  // constrained uses and the caller's `FakeArgumentsOptions`.
  FakeLiteralGenerationOptions gen_options;
  // Identity element of the reduction that uses the parameter as its init
  // value, or `kUnknown` if there is no such reduction.
  IdentityElementType identity_type = IdentityElementType::kUnknown;
};

absl::StatusOr<ParameterConstraints> ResolveParameterConstraints(
    const HloDataflowAnalysis& dataflow, const HloInstruction& param,
    const FakeArgumentsOptions& options) {
  const std::vector<HloUse> constrained_uses = FindConstrainedUses(
      dataflow, param, options.treat_gte_as_data_formatting);
  int64_t index_bound = INT64_MAX;
  // Used for operations like DUS / DS which need to be aligned when they
  // appear in a fusion.
  std::optional<int64_t> index_alignment = std::nullopt;
  bool no_duplicates = false;
  bool needs_constant = false;
  bool needs_sorted_indices = false;
  std::optional<uint64_t> index_known_zeroes = std::nullopt;
  IdentityElementType identity_type = IdentityElementType::kUnknown;
  for (const HloUse& hlo_use : constrained_uses) {
    HloInstruction* use = hlo_use.instruction;
    switch (use->opcode()) {
      case HloOpcode::kDynamicSlice:
      case HloOpcode::kDynamicUpdateSlice: {
        const Shape& indexed_shape = use->operand(0)->shape();
        const Shape& slice_shape = use->opcode() == HloOpcode::kDynamicSlice
                                       ? use->shape()
                                       : use->operand(1)->shape();
        const int64_t first_index =
            Cast<HloDynamicIndexInstruction>(use)->first_index_operand_number();
        const int64_t sliced_dim = hlo_use.operand_number - first_index;
        if (hlo_use.operand_number >= first_index) {
          index_bound =
              std::min(index_bound,
                       ShapeUtil::GetDimension(indexed_shape, sliced_dim) -
                           ShapeUtil::GetDimension(slice_shape, sliced_dim));
          const int64_t physical_sliced_dim = PositionInContainer(
              use->shape().layout().minor_to_major(), sliced_dim);
          switch (physical_sliced_dim) {
            // Lanes
            case 0:
              index_alignment = std::max(index_alignment.value_or(1),
                                         static_cast<int64_t>(128));
              break;
            // Sublanes
            case 1:
              index_alignment = std::max(index_alignment.value_or(1),
                                         static_cast<int64_t>(8));
              break;
            default:
              break;
          }
          if (options.get_index_known_zeroes != nullptr) {
            if (std::optional<uint64_t> current_known_zeroes =
                    options.get_index_known_zeroes(use, sliced_dim)) {
              if (index_known_zeroes.has_value()) {
                // If we have multiple uses with different masks, we take the
                // union of known zeroes.
                index_known_zeroes =
                    *index_known_zeroes | *current_known_zeroes;
              } else {
                index_known_zeroes = current_known_zeroes;
              }
            }
          }
        }
        break;
      }
      case HloOpcode::kGather:
      case HloOpcode::kScatter: {
        const Shape& operand_shape = use->operand(0)->shape();
        auto index_map = use->opcode() == HloOpcode::kGather
                             ? use->gather_dimension_numbers().start_index_map()
                             : use->scatter_dimension_numbers()
                                   .scatter_dims_to_operand_dims();
        for (const auto dim_in_operand : index_map) {
          index_bound = std::min(index_bound,
                                 operand_shape.dimensions(dim_in_operand) - 1);
        }
        if (use->opcode() == HloOpcode::kScatter) {
          needs_sorted_indices |=
              Cast<const HloScatterInstruction>(use)->indices_are_sorted();
        } else {
          needs_sorted_indices |=
              Cast<const HloGatherInstruction>(use)->indices_are_sorted();
        }
        break;
      }
      case HloOpcode::kReduce:
      case HloOpcode::kReduceWindow:
        needs_constant = true;
        identity_type = GetReductionIdentityElementType(*use->to_apply());
        break;

      case HloOpcode::kSelectAndScatter:
        needs_constant = true;
        identity_type = GetReductionIdentityElementType(*use->scatter());
        break;

      case HloOpcode::kSort:
        if (ShapeUtil::ElementIsIntegral(use->operand(0)->shape())) {
          // Turn on no_duplicates for integer keys. It's basically shuffled
          // iota from [0, N) for unsigned, or [-N/2, N/2) for signed.
          no_duplicates = true;
        }
        break;

      default:
        return Unimplemented(
            "Constrained operand generation not implemented for %s.",
            use->ToString());
    }
  }
  if (!options.generate_aligned_ds_indices) {
    index_alignment = std::nullopt;
  }
  int constraint_count = 0;
  constraint_count += no_duplicates ? 1 : 0;
  constraint_count += (index_bound != INT64_MAX) ? 1 : 0;
  constraint_count += needs_constant ? 1 : 0;
  if (constraint_count > 1) {
    return Unimplemented("Conflicting operand generation constraints.");
  }

  ParameterConstraints constraints;
  FakeLiteralGenerationOptions& gen_options = constraints.gen_options;
  if (index_bound != INT64_MAX) {
    gen_options.limit = std::pair<int64_t, int64_t>(0, index_bound);
    gen_options.index_alignment = index_alignment;
    gen_options.index_known_zeroes = index_known_zeroes;
  }
  gen_options.is_sorted = needs_sorted_indices;
  gen_options.no_duplicates = no_duplicates;
  gen_options.use_large_range = options.use_large_range;
  gen_options.max_bits_of_precision = options.max_bits_of_precision;
  constraints.identity_type = identity_type;
  return constraints;
}

bool ShouldGenerateScalarIdentityConstant(
    const ParameterConstraints& constraints, const Shape& shape) {
  return constraints.identity_type != IdentityElementType::kUnknown &&
         shape.IsArrayExcludingBuffer() && ShapeUtil::IsScalar(shape);
}

Literal MakeScalarIdentityConstant(IdentityElementType identity_type,
                                   PrimitiveType type) {
  switch (identity_type) {
    case IdentityElementType::kZero:
      return LiteralUtil::Zero(type);
    case IdentityElementType::kOne:
      return LiteralUtil::One(type);
    case IdentityElementType::kMinimum:
      return LiteralUtil::MinValue(type);
    case IdentityElementType::kMaximum:
      return LiteralUtil::MaxValue(type);
    case IdentityElementType::kUnknown:
      break;
  }
  LOG(FATAL) << "Unknown identity element type.";
}

absl::StatusOr<Literal> MakeLiteralForConstraints(
    const ParameterConstraints& constraints, const Shape& shape,
    std::minstd_rand0* engine, FakeArgumentCacheContext* cache_ctx) {
  if (ShouldGenerateScalarIdentityConstant(constraints, shape)) {
    return MakeScalarIdentityConstant(constraints.identity_type,
                                      shape.element_type());
  }
  return MakeCachedFakeLiteral(shape, engine, constraints.gen_options,
                               cache_ctx);
}

// Shared-literal counterpart of `MakeCachedFakeLiteral`: returns cached array
// literals in the default memory space without copying.
absl::StatusOr<std::shared_ptr<const Literal>> MakeSharedCachedFakeLiteral(
    const Shape& shape, std::minstd_rand0* engine,
    const FakeLiteralGenerationOptions& gen_options,
    FakeArgumentCacheContext* cache_ctx) {
  Literal literal;
  if (shape.IsTuple()) {
    ABSL_ASSIGN_OR_RETURN(
        literal, MakeCachedFakeLiteral(shape, engine, gen_options, cache_ctx));
    return std::make_shared<const Literal>(std::move(literal));
  }
  ABSL_ASSIGN_OR_RETURN(
      std::shared_ptr<const Literal> cached,
      TryGetOrInsertCachedArrayLiteral(shape, engine, gen_options, cache_ctx));
  if (cached == nullptr) {
    ABSL_ASSIGN_OR_RETURN(literal,
                     MakeUncachedFakeLiteral(shape, engine, gen_options));
  } else if (LayoutUtil::MemorySpace(shape) == Layout::kDefaultMemorySpace) {
    return cached;
  } else {
    ABSL_ASSIGN_OR_RETURN(literal, CloneArrayLiteralParallel(*cached));
    RestoreOriginalMemorySpace(shape, &literal);
  }
  return std::make_shared<const Literal>(std::move(literal));
}

absl::StatusOr<std::shared_ptr<const Literal>> MakeSharedLiteralForConstraints(
    const ParameterConstraints& constraints, const Shape& shape,
    std::minstd_rand0* engine, FakeArgumentCacheContext* cache_ctx) {
  if (ShouldGenerateScalarIdentityConstant(constraints, shape)) {
    return std::make_shared<const Literal>(MakeScalarIdentityConstant(
        constraints.identity_type, shape.element_type()));
  }
  return MakeSharedCachedFakeLiteral(shape, engine, constraints.gen_options,
                                     cache_ctx);
}

const Shape& GetEntryParameterShape(
    const HloModule* module, const HloInstruction::InstructionVector& params,
    int i) {
  const HloModuleConfig& module_config = module->config();
  if (module_config.has_entry_computation_layout() &&
      module_config.entry_computation_layout()
          .parameter_layout(i)
          .shape()
          .is_static()) {
    return module_config.entry_computation_layout().parameter_layout(i).shape();
  }
  return params[i]->shape();
}

absl::Status ValidateSingleTupleEntryParameter(const HloModule* module) {
  const HloInstruction::InstructionVector& params =
      module->entry_computation()->parameter_instructions();
  if (params.size() != 1 ||
      !GetEntryParameterShape(module, params, 0).IsTuple()) {
    return InvalidArgument(
        "Flattening requires a single tuple entry parameter.");
  }
  return absl::OkStatus();
}

struct PreparedFakeArgumentsState {
  std::unique_ptr<std::minstd_rand0> owned_engine;
  std::minstd_rand0* engine = nullptr;
  std::optional<FakeArgumentCacheContext> cache_ctx;
};

absl::Status ValidateUnsupportedParameterRanges(
    const FakeArgumentsOptions& options, absl::string_view caller_name) {
  if (!options.parameter_ranges.empty()) {
    return Unimplemented("parameter_ranges is not currently supported in %s.",
                         caller_name);
  }
  return absl::OkStatus();
}

absl::StatusOr<PreparedFakeArgumentsState> PrepareFakeArgumentsState(
    const FakeArgumentsOptions& options, absl::string_view caller_name) {
  ABSL_RETURN_IF_ERROR(ValidateUnsupportedParameterRanges(options, caller_name));

  PreparedFakeArgumentsState state;
  state.engine = options.engine;
  if (!options.pseudo_random) {
    state.engine = nullptr;
  } else if (state.engine == nullptr) {
    state.owned_engine = std::make_unique<std::minstd_rand0>();
    state.engine = state.owned_engine.get();
  }

  state.cache_ctx = MaybeCreateCacheContext(options, state.engine);
  return state;
}

}  // namespace

void ClearFakeArgumentCacheForTest() { FakeArgumentCache::Instance().Clear(); }

void SetFakeArgumentCacheLimitsForTest(int64_t max_in_memory_bytes,
                                       int64_t max_disk_bytes) {
  FakeArgumentCache::Instance().SetLimitsForTest(max_in_memory_bytes,
                                                 max_disk_bytes);
}

FakeArgumentsGenerator::FakeArgumentsGenerator(
    const HloModule* module,
    std::unique_ptr<HloDataflowAnalysis> dataflow_analysis)
    : module_(module), dataflow_analysis_(std::move(dataflow_analysis)) {}

absl::StatusOr<FakeArgumentsGenerator> FakeArgumentsGenerator::Create(
    const HloModule& module) {
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloDataflowAnalysis> dataflow_analysis,
                   HloDataflowAnalysis::Run(module));
  return FakeArgumentsGenerator(&module, std::move(dataflow_analysis));
}

absl::StatusOr<std::vector<Literal>> FakeArgumentsGenerator::MakeArguments(
    const FakeArgumentsOptions& options) {
  ABSL_ASSIGN_OR_RETURN(PreparedFakeArgumentsState state,
                   PrepareFakeArgumentsState(options, "MakeFakeArguments"));
  CHECK(dataflow_analysis_ != nullptr);
  FakeArgumentCacheContext* cache_ctx_ptr =
      state.cache_ctx.has_value() ? &*state.cache_ctx : nullptr;

  const HloInstruction::InstructionVector& params =
      module_->entry_computation()->parameter_instructions();
  std::vector<Literal> arguments(params.size());
  for (int i = 0; i < params.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(
        ParameterConstraints constraints,
        ResolveParameterConstraints(*dataflow_analysis_, *params[i], options));
    ABSL_ASSIGN_OR_RETURN(
        arguments[i],
        MakeLiteralForConstraints(constraints,
                                  GetEntryParameterShape(module_, params, i),
                                  state.engine, cache_ctx_ptr));
  }
  return arguments;
}

absl::StatusOr<std::vector<std::shared_ptr<const Literal>>>
FakeArgumentsGenerator::MakeSharedArguments(
    const FakeArgumentsOptions& options) {
  ABSL_ASSIGN_OR_RETURN(PreparedFakeArgumentsState state,
                   PrepareFakeArgumentsState(options, "MakeSharedArguments"));
  CHECK(dataflow_analysis_ != nullptr);
  FakeArgumentCacheContext* cache_ctx_ptr =
      state.cache_ctx.has_value() ? &*state.cache_ctx : nullptr;

  const HloInstruction::InstructionVector& params =
      module_->entry_computation()->parameter_instructions();
  std::vector<std::shared_ptr<const Literal>> arguments;
  arguments.reserve(params.size());
  for (int i = 0; i < params.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(
        ParameterConstraints constraints,
        ResolveParameterConstraints(*dataflow_analysis_, *params[i], options));
    ABSL_ASSIGN_OR_RETURN(
        std::shared_ptr<const Literal> argument,
        MakeSharedLiteralForConstraints(
            constraints, GetEntryParameterShape(module_, params, i),
            state.engine, cache_ctx_ptr));
    arguments.push_back(std::move(argument));
  }
  return arguments;
}

absl::StatusOr<std::vector<std::shared_ptr<const Literal>>>
FakeArgumentsGenerator::MakeFlattenedSharedArguments(
    const FakeArgumentsOptions& options) {
  ABSL_ASSIGN_OR_RETURN(
      PreparedFakeArgumentsState state,
      PrepareFakeArgumentsState(options, "MakeFlattenedSharedArguments"));
  ABSL_RETURN_IF_ERROR(ValidateSingleTupleEntryParameter(module_));
  CHECK(dataflow_analysis_ != nullptr);
  FakeArgumentCacheContext* cache_ctx_ptr =
      state.cache_ctx.has_value() ? &*state.cache_ctx : nullptr;

  const HloInstruction::InstructionVector& params =
      module_->entry_computation()->parameter_instructions();
  const Shape& tuple_shape = GetEntryParameterShape(module_, params, 0);
  ABSL_ASSIGN_OR_RETURN(
      ParameterConstraints constraints,
      ResolveParameterConstraints(*dataflow_analysis_, *params[0], options));
  // Match `MakeArguments` on the tuple parameter: every leaf uses the tuple's
  // generation options, and no leaf is replaced by a reduction identity
  // constant.
  std::vector<std::shared_ptr<const Literal>> arguments;
  arguments.reserve(tuple_shape.tuple_shapes().size());
  for (const Shape& element_shape : tuple_shape.tuple_shapes()) {
    ABSL_ASSIGN_OR_RETURN(
        std::shared_ptr<const Literal> element,
        MakeSharedCachedFakeLiteral(element_shape, state.engine,
                                    constraints.gen_options, cache_ctx_ptr));
    arguments.push_back(std::move(element));
  }
  return arguments;
}

absl::StatusOr<std::vector<Literal>> MakeFakeArguments(
    const HloModule* module, const FakeArgumentsOptions& options) {
  ABSL_RETURN_IF_ERROR(
      ValidateUnsupportedParameterRanges(options, "MakeFakeArguments"));
  ABSL_ASSIGN_OR_RETURN(FakeArgumentsGenerator generator,
                   FakeArgumentsGenerator::Create(*module));
  return generator.MakeArguments(options);
}

// Validates options for dataflow-constrained fake argument generation.
absl::Status ValidateDataflowConstrainedOptions(
    const FakeArgumentsOptions& options, int64_t total_flat_indices) {
  if (options.max_bits_of_precision.has_value()) {
    return Unimplemented(
        "max_bits_of_precision is not supported in "
        "MakeDataflowConstrainedArguments.");
  }

  // NOLINTNEXTLINE
  for (const auto& [flat_idx, range] : options.parameter_ranges) {
    if (flat_idx < 0 || flat_idx >= total_flat_indices) {
      return InvalidArgument(
          "parameter_ranges index %d is out of bounds; module has %d "
          "flattened parameter indices.",
          flat_idx, total_flat_indices);
    }
    if (std::isnan(range.first) || std::isnan(range.second) ||
        range.first > range.second) {
      return InvalidArgument(
          "Invalid range [%f, %f] specified for flattened parameter index %d.",
          range.first, range.second, flat_idx);
    }
  }
  return absl::OkStatus();
}

// Applies optional user-specified parameter range by intersecting it with the
// graph-derived constraint interval. Returns an InvalidArgument error if the
// intersection is empty.
absl::StatusOr<ConstraintInterval> ApplyUserParameterRange(
    const ConstraintInterval& graph_interval,
    const absl::flat_hash_map<int64_t, std::pair<double, double>>&
        parameter_ranges,
    int64_t flat_idx, absl::string_view target_name) {
  auto range_it = parameter_ranges.find(flat_idx);
  if (range_it == parameter_ranges.end()) {
    return graph_interval;
  }

  ConstraintInterval user_interval{range_it->second.first,
                                   range_it->second.second,
                                   /*exclude_zero=*/false};
  ConstraintInterval candidate = graph_interval.Intersect(user_interval);
  if (candidate.IsEmpty()) {
    return InvalidArgument(
        "User-provided range [%f, %f] for parameter %s (flat index %d) "
        "conflicts with required graph constraint [%f, %f]%s.",
        user_interval.min, user_interval.max, target_name, flat_idx,
        graph_interval.min, graph_interval.max,
        graph_interval.exclude_zero ? " (excl 0)" : "");
  }
  return candidate;
}

// Converts a continuous ConstraintInterval into an exact discrete [min, max]
// range for integral types, checking for boundary conditions and preventing
// double-to-int64 overflow undefined behavior.
absl::StatusOr<std::pair<int64_t, int64_t>> DiscretizeIntegerInterval(
    const ConstraintInterval& interval, absl::string_view target_name,
    int64_t flat_idx) {
  // Use exact hexadecimal floating-point literals 0x1.0p63 (2^63) and
  // -0x1.0p63 (-2^63) for boundary comparisons. INT64_MAX (2^63 - 1)
  // cannot be exactly represented in a 53-bit mantissa double and rounds
  // up to 2^63 when cast. Because powers of 2 are exact in IEEE 754,
  // checking interval.min < kMaxInt64AsDouble and
  // interval.max >= kMinInt64AsDouble guarantees that any double strictly less
  // than 0x1.0p63 is at most 2^63 - 2048 < INT64_MAX, safely fitting in
  // int64_t without overflow UB.
  constexpr double kMaxInt64AsDouble = 0x1.0p63;   // 2^63
  constexpr double kMinInt64AsDouble = -0x1.0p63;  // -2^63

  if (std::isnan(interval.min) || std::isnan(interval.max) ||
      interval.min >= kMaxInt64AsDouble || interval.max < kMinInt64AsDouble) {
    return InvalidArgument(
        "Unsatisfiable integer constraint interval [%f, %f]%s for "
        "parameter %s (flat index %d): outside representable range of int64_t.",
        interval.min, interval.max, interval.exclude_zero ? " (excl 0)" : "",
        target_name, flat_idx);
  }

  int64_t min_val = interval.min <= kMinInt64AsDouble
                        ? std::numeric_limits<int64_t>::min()
                        : static_cast<int64_t>(std::ceil(interval.min));
  int64_t max_val = interval.max >= kMaxInt64AsDouble
                        ? std::numeric_limits<int64_t>::max()
                        : static_cast<int64_t>(std::floor(interval.max));

  if (interval.exclude_zero && min_val == 0) {
    min_val = 1;
  }
  if (interval.exclude_zero && max_val == 0) {
    max_val = -1;
  }

  if (min_val > max_val) {
    return InvalidArgument(
        "Unsatisfiable integer constraint interval [%f, %f]%s for "
        "parameter %s (flat index %d): collapsed to empty discrete range [%d, "
        "%d].",
        interval.min, interval.max, interval.exclude_zero ? " (excl 0)" : "",
        target_name, flat_idx, min_val, max_val);
  }

  return std::make_pair(min_val, max_val);
}

// Generates a single fake literal for a given shape, constraint state, and flat
// parameter index.
absl::StatusOr<Literal> MakeDataflowConstrainedLiteral(
    const Shape& shape, const ConstraintState& state,
    absl::string_view target_name, int64_t flat_idx,
    const FakeArgumentsOptions& options, std::minstd_rand0* engine,
    FakeArgumentCacheContext* cache_ctx) {
  ABSL_ASSIGN_OR_RETURN(
      ConstraintInterval interval,
      ApplyUserParameterRange(state.GetConstraintInterval(),
                              options.parameter_ranges, flat_idx, target_name));

  StructuralConstraints structure = state.GetStructuralConstraints();
  if (!options.generate_aligned_ds_indices) {
    structure.alignment = std::nullopt;
  }

  std::optional<std::pair<int64_t, int64_t>> limit = std::nullopt;
  if (ShapeUtil::ElementIsIntegral(shape) && !interval.IsUnconstrained() &&
      !interval.IsEmpty()) {
    ABSL_ASSIGN_OR_RETURN(
        limit, DiscretizeIntegerInterval(interval, target_name, flat_idx));
  }

  FakeLiteralGenerationOptions gen_options;
  gen_options.limit = limit;
  gen_options.is_sorted = structure.needs_sorted_indices;
  gen_options.no_duplicates = structure.no_duplicates;
  gen_options.use_large_range = options.use_large_range;
  gen_options.index_alignment = structure.alignment;
  gen_options.index_known_zeroes = structure.known_zeroes_mask;
  gen_options.interval = interval;
  return MakeCachedFakeLiteral(shape, engine, gen_options, cache_ctx);
}

// Generates a literal for a parameter instruction (either array or tuple).
// For tuple parameters, searches for get-tuple-element users to extract
// per-element propagated constraints and generates an owned tuple literal.
absl::StatusOr<Literal> GenerateParameterLiteral(
    const HloInstruction* param, const Shape& param_shape,
    const absl::flat_hash_map<const HloInstruction*, ConstraintState>&
        constraint_states,
    const FakeArgumentsOptions& options, std::minstd_rand0* engine,
    int64_t& current_flat_idx, FakeArgumentCacheContext* cache_ctx) {
  if (param_shape.IsTuple()) {
    std::vector<Literal> elements;
    elements.reserve(param_shape.tuple_shapes().size());
    for (int64_t j = 0; j < param_shape.tuple_shapes().size(); ++j) {
      ConstraintState elem_state;
      for (const HloInstruction* user : param->users()) {
        if (user->opcode() == HloOpcode::kGetTupleElement &&
            user->tuple_index() == j) {
          auto it = constraint_states.find(user);
          if (it != constraint_states.end()) {
            elem_state.Merge(it->second);
          }
        }
      }
      int64_t flat_idx = current_flat_idx++;
      ABSL_ASSIGN_OR_RETURN(Literal elem_lit,
                       MakeDataflowConstrainedLiteral(
                           param_shape.tuple_shapes(j), elem_state,
                           absl::StrFormat("%s (element %d)", param->name(), j),
                           flat_idx, options, engine, cache_ctx));
      elements.push_back(std::move(elem_lit));
    }
    return LiteralUtil::MakeTupleOwned(std::move(elements));
  }

  int64_t flat_idx = current_flat_idx++;
  auto it = constraint_states.find(param);
  const ConstraintState& state =
      (it != constraint_states.end()) ? it->second : ConstraintState();
  return MakeDataflowConstrainedLiteral(param_shape, state, param->name(),
                                        flat_idx, options, engine, cache_ctx);
}

absl::StatusOr<std::vector<Literal>> MakeDataflowConstrainedArguments(
    const HloModule* module, const FakeArgumentsOptions& options) {
  std::unique_ptr<std::minstd_rand0> default_engine;
  std::minstd_rand0* engine = options.engine;
  if (!options.pseudo_random) {
    engine = nullptr;
  } else if (engine == nullptr) {
    default_engine = std::make_unique<std::minstd_rand0>();
    engine = default_engine.get();
  }

  std::optional<FakeArgumentCacheContext> cache_ctx =
      MaybeCreateCacheContext(options, engine);
  FakeArgumentCacheContext* cache_ctx_ptr =
      cache_ctx.has_value() ? &*cache_ctx : nullptr;

  const auto params = module->entry_computation()->parameter_instructions();
  // Count total top-level elements across all parameters.
  int64_t total_flat_indices = 0;
  for (int i = 0; i < params.size(); ++i) {
    const Shape& param_shape = GetEntryParameterShape(module, params, i);
    if (param_shape.IsTuple()) {
      total_flat_indices += param_shape.tuple_shapes().size();
    } else {
      total_flat_indices += 1;
    }
  }

  ABSL_RETURN_IF_ERROR(
      ValidateDataflowConstrainedOptions(options, total_flat_indices));

  ABSL_ASSIGN_OR_RETURN(
      auto constraint_states,
      ConstraintPropagator::Run(*module, options.get_index_known_zeroes));

  int64_t current_flat_idx = 0;
  std::vector<Literal> arguments(params.size());
  for (int i = 0; i < params.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(arguments[i],
                     GenerateParameterLiteral(
                         params[i], GetEntryParameterShape(module, params, i),
                         constraint_states, options, engine, current_flat_idx,
                         cache_ctx_ptr));
  }
  return std::move(arguments);
}

absl::Status VerifyHloModule(HloModule* const module, bool layout_sensitive,
                             bool allow_mixed_precision) {
  return HloVerifier(/*layout_sensitive=*/layout_sensitive,
                     /*allow_mixed_precision=*/allow_mixed_precision)
      .Run(module)
      .status();
}

std::unique_ptr<HloDotInstruction> CreateCanonicalDot(const Shape& shape,
                                                      HloInstruction* lhs,
                                                      HloInstruction* rhs) {
  CHECK_LE(lhs->shape().dimensions().size(), 2);
  CHECK_LE(rhs->shape().dimensions().size(), 2);
  PrecisionConfig precision_config;
  precision_config.mutable_operand_precision()->Resize(
      2, PrecisionConfig::DEFAULT);
  DotDimensionNumbers dot_dimension_numbers;
  dot_dimension_numbers.add_lhs_contracting_dimensions(
      lhs->shape().dimensions().size() > 1 ? 1 : 0);
  dot_dimension_numbers.add_rhs_contracting_dimensions(0);
  return std::make_unique<HloDotInstruction>(
      shape, lhs, rhs, dot_dimension_numbers, precision_config);
}

}  // namespace xla
