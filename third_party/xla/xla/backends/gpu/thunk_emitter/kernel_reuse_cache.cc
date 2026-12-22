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
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/random/random.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/core/launch_dimensions.pb.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.pb.h"
#include "xla/codegen/emitters/computation_fingerprint.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/dump.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/lib/strings/proto_serialization.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/platform/sha256.h"
#include "xla/tsl/util/sorted_range.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

// Collisions are expected. Perfoming atomic file write.
absl::Status SetFileContent(absl::string_view path, absl::string_view content) {
  tsl::Env* env = tsl::Env::Default();
  absl::InsecureBitGen gen;
  std::string tmppath =
      absl::StrCat(path, ".tmp.",
                   absl::uniform_int_distribution<int>(
                       0, std::numeric_limits<int>::max())(gen));
  if (!env->CreateUniqueFileName(&tmppath, "")) {
    return absl::InternalError(
        absl::StrCat("Unable to create tempfile name for :", path));
  }
  bool has_atomic_move;
  ABSL_RETURN_IF_ERROR(env->HasAtomicMove(tmppath, &has_atomic_move));
  if (!has_atomic_move) {
    return absl::InternalError(
        absl::StrCat("Atomic move is not supported for :", path));
  }

  std::unique_ptr<tsl::WritableFile> file;
  ABSL_RETURN_IF_ERROR(env->NewWritableFile(tmppath, &file));
  ABSL_RETURN_IF_ERROR(file->Append(content));
  ABSL_RETURN_IF_ERROR(file->Close());

  return env->RenameFile(tmppath, std::string(path));
}

std::string ComputeFingerprint(
    const HloComputation* fused_computation,
    const emitters::KernelArguments& kernel_arguments,
    absl::string_view discriminator) {
  std::string fingerprint = emitters::GetComputationFingerprint(
      fused_computation, kernel_arguments.args(), discriminator);
  VLOG(4) << "Fingerprint: ";
  XLA_VLOG_LINES(4, fingerprint);
  return fingerprint;
}

tsl::Future<KernelReuseCache::Kernel> ToKernelFuture(
    tsl::Future<KernelReuseCache::Entry> entry_future,
    emitters::KernelArguments kernel_arguments) {
  return std::move(entry_future)
      .Map([kernel_arguments = std::move(kernel_arguments)](
               const KernelReuseCache::Entry& entry) mutable {
        return KernelReuseCache::Kernel{
            GpuKernelSpec{
                entry.kernel_name,
                entry.launch_dimensions,
                std::move(kernel_arguments),
                entry.shmem_bytes,
                entry.use_pdl,
                entry.tma_metadata,
            },
            entry.binary,
        };
      });
}
}  // namespace

constexpr int kCacheCompatibilityVersion = 4;

absl::Status KernelReuseCache::Load(const CompilationCacheProto& proto) {
  if (proto.compatibility_version() != kCacheCompatibilityVersion) {
    LOG(WARNING) << "Provided CompilationCacheProto contains no longer "
                    "compatible data and needs to be regenerated.";
    return absl::OkStatus();
  }
  absl::MutexLock lock(m_);
  for (const auto& [name, entry] : tsl::KeySortedRange(proto.entries())) {
    ABSL_ASSIGN_OR_RETURN(LaunchDimensions launch_dimensions,
                     LaunchDimensions::FromProto(entry.launch_dimensions()));
    std::shared_ptr<const std::vector<uint8_t>> binary =
        std::make_shared<const std::vector<uint8_t>>(
            entry.binary().data(),
            entry.binary().data() + entry.binary().size());
    TF_RET_CHECK(cache_
                     .insert({entry.fingerprint(),
                              Entry{name, launch_dimensions,
                                    entry.shmem_bytes(), std::move(binary)}})
                     .second);
  }

  return absl::OkStatus();
}

CompilationCacheProto KernelReuseCache::Export() const {
  absl::MutexLock lock(m_);
  CompilationCacheProto proto;
  proto.set_compatibility_version(kCacheCompatibilityVersion);
  for (const auto& [fingerprint, future] : tsl::KeySortedRange(cache_)) {
    const absl::StatusOr<Entry>& cache_entry = future.Await();
    if (!cache_entry.ok()) {
      // If a generator failed, the Future will hold an error.
      // We skip exporting these failed entries. Consumers of GetWithStatus
      // are responsible for handling potential errors from the Future.
      continue;
    }
    if (!hits_.contains(fingerprint)) {
      VLOG(5) << "Not exporting unused " << cache_entry->kernel_name;
      continue;
    }
    auto [it, inserted] = proto.mutable_entries()->emplace(
        cache_entry->kernel_name, CompilationCacheEntryProto{});
    CHECK(inserted) << cache_entry->kernel_name;
    CompilationCacheEntryProto& proto_entry = it->second;
    proto_entry.set_fingerprint(fingerprint);
    *proto_entry.mutable_launch_dimensions() =
        cache_entry->launch_dimensions.ToProto();
    proto_entry.set_shmem_bytes(cache_entry->shmem_bytes);
    if (cache_entry->binary != nullptr) {
      proto_entry.set_binary(absl::string_view(
          reinterpret_cast<const char*>(cache_entry->binary->data()),
          cache_entry->binary->size()));
    }
  }
  return proto;
}

absl::Status UpdateDiskKernelCache(absl::string_view path, const bool do_append,
                                   const CompilationCacheProto& current_cache) {
  CompilationCacheProto disk_cache;
  if (do_append) {
    ABSL_RETURN_IF_ERROR(tsl::ReadBinaryProto(tsl::Env::Default(), std::string(path),
                                         &disk_cache));
    if (disk_cache.compatibility_version() != kCacheCompatibilityVersion) {
      LOG(WARNING) << "Provided CompilationCacheProto contains no longer "
                      "compatible data and needs to be regenerated.";
      disk_cache.Clear();
    }
  }

  absl::flat_hash_set<std::string> kernel_fingerprints;
  for (const auto& [_, entry] : tsl::KeySortedRange(disk_cache.entries())) {
    kernel_fingerprints.insert(entry.fingerprint());
  }

  int stored_kernel_count = 0;
  for (const auto& [name, entry] :
       tsl::KeySortedRange(current_cache.entries())) {
    if (kernel_fingerprints.contains(entry.fingerprint())) {
      continue;
    }
    (*disk_cache.mutable_entries())[name] = entry;
    stored_kernel_count++;
  }

  disk_cache.set_compatibility_version(kCacheCompatibilityVersion);
  if (stored_kernel_count) {
    ABSL_RETURN_IF_ERROR(gpu::SetFileContent(path, disk_cache.SerializeAsString()));
    VLOG(2) << "Stored " << stored_kernel_count
            << " kernels in the cache file.";
  }
  return absl::OkStatus();
}

std::pair<tsl::Future<KernelReuseCache::Kernel>, bool>
KernelReuseCache::GetWithStatus(
    const HloComputation* fused_computation,
    const emitters::KernelArguments& kernel_arguments,
    absl::string_view discriminator,
    absl::FunctionRef<tsl::Future<KernelReuseCache::Entry>()> generator) {
  return GetWithStatus(
      ComputeFingerprint(fused_computation, kernel_arguments, discriminator),
      kernel_arguments, generator);
}

std::pair<tsl::Future<KernelReuseCache::Kernel>, bool>
KernelReuseCache::GetWithStatus(
    std::string fingerprint, const emitters::KernelArguments& kernel_arguments,
    absl::FunctionRef<tsl::Future<KernelReuseCache::Entry>()> generator) {
  absl::MutexLock lock(m_);
  hits_.insert(fingerprint);

  // Probe cache before invoking generator() to avoid unnecessary work if entry
  // already exists.
  auto it = cache_.find(fingerprint);
  bool cached = true;
  if (it == cache_.end()) {
    cached = false;
    it = cache_.insert({std::move(fingerprint), generator()}).first;
  }

  return {ToKernelFuture(it->second, kernel_arguments), cached};
}

SharedKernelCache::SharedKernelCache(int64_t max_entries)
    : max_entries_(max_entries) {
  CHECK_GT(max_entries_, 0);
}

namespace {

bool CanUseSharedKernelCache(const HloModule& module) {
  const DebugOptions& debug_options = module.config().debug_options();
  // Disk cache requires per-module Load()/Export(), which SharedKernelCache
  // does not support.
  if (!debug_options.xla_gpu_kernel_cache_file().empty()) {
    return false;
  }
  // PTX/LLVM file overrides match on module->name() and read mutable files from
  // disk, so reusing kernels across modules would skip or leak overrides.
  if (!debug_options.xla_gpu_ptx_file().empty() ||
      !debug_options.xla_gpu_llvm_ir_file().empty()) {
    return false;
  }
  // Shared cache hits skip MLIR/LLVM/PTX compilation and would omit those
  // kernels from per-module dumps. `xla_gpu_dump_llvmir` is checked separately
  // because it can dump to TEST_UNDECLARED_OUTPUTS_DIR without --xla_dump_to.
  return !DumpingEnabledForHloModule(module) &&
         !debug_options.xla_gpu_dump_llvmir();
}

}  // namespace

std::optional<KernelCacheView> SharedKernelCache::MakeView(
    const HloModule& module,
    const stream_executor::DeviceDescription& device_description) {
  if (!CanUseSharedKernelCache(module)) {
    return std::nullopt;
  }
  stream_executor::GpuDeviceInfoProto device_proto =
      device_description.ToProto();
  // Clear per-host topology/slot fields so identical GPUs in different PCI/NUMA
  // slots share compiled kernels.
  device_proto.clear_pci_bus_id();
  device_proto.clear_numa_node();
  device_proto.clear_device_interconnect_info();

  std::string device_bytes;
  std::string options_bytes;
  if (!tsl::SerializeToStringDeterministic(device_proto, &device_bytes) ||
      !tsl::SerializeToStringDeterministic(module.config().debug_options(),
                                           &options_bytes)) {
    LOG(WARNING) << "Disabling shared kernel cache: failed to serialize "
                    "compilation key deterministically.";
    return std::nullopt;
  }
  // Length-prefix `device_bytes` so ("ab", "c") differs from ("a", "bc").
  return KernelCacheView(
      this, tsl::SHA256::Hash(absl::StrCat(device_bytes.size(), ":",
                                           device_bytes, options_bytes)));
}

std::pair<tsl::Future<KernelReuseCache::Kernel>, bool>
SharedKernelCache::GetWithStatus(
    const KeyPrefix& key_prefix, std::string fingerprint,
    const emitters::KernelArguments& kernel_arguments,
    absl::FunctionRef<tsl::Future<KernelReuseCache::Entry>()> generator) {
  std::pair<KeyPrefix, std::string> key{key_prefix, std::move(fingerprint)};
  tsl::Future<KernelReuseCache::Entry> hit;
  tsl::Promise<KernelReuseCache::Entry> promise;
  tsl::Future<KernelReuseCache::Entry> future;
  {
    // Declare `evicted` before `lock` so old entries are destroyed after `m_`
    // is released and before `generator()` runs.
    EntryMap evicted;
    absl::MutexLock lock(m_);
    auto it = entries_.find(key);
    if (it != entries_.end() &&
        (!it->second.IsKnownReady() || it->second.Await().ok())) {
      hit = it->second;
    } else {
      if (it == entries_.end() &&
          static_cast<int64_t>(entries_.size()) >= max_entries_) {
        evicted.swap(entries_);
      }
      std::tie(promise, future) = tsl::MakePromise<KernelReuseCache::Entry>();
      entries_.insert_or_assign(std::move(key), future);
    }
  }
  if (hit.IsValid()) {
    return {ToKernelFuture(std::move(hit), kernel_arguments), true};
  }

  generator().OnReady(
      [promise = std::move(promise)](
          const absl::StatusOr<KernelReuseCache::Entry>& entry) mutable {
        promise.Set(entry);
      });
  return {ToKernelFuture(std::move(future), kernel_arguments), false};
}

KernelCacheView::KernelCacheView(KernelReuseCache* absl_nonnull cache)
    : target_(cache) {
  CHECK(cache != nullptr);
}

KernelCacheView::KernelCacheView(SharedKernelCache* absl_nonnull cache,
                                 SharedKernelCache::KeyPrefix key_prefix)
    : target_(SharedTarget{cache, key_prefix}) {
  CHECK(cache != nullptr);
}

std::pair<tsl::Future<KernelReuseCache::Kernel>, bool>
KernelCacheView::GetWithStatus(
    const HloComputation* fused_computation,
    const emitters::KernelArguments& kernel_arguments,
    absl::string_view discriminator,
    absl::FunctionRef<tsl::Future<KernelReuseCache::Entry>()> generator) {
  return GetWithStatus(
      ComputeFingerprint(fused_computation, kernel_arguments, discriminator),
      kernel_arguments, generator);
}

std::pair<tsl::Future<KernelReuseCache::Kernel>, bool>
KernelCacheView::GetWithStatus(
    std::string fingerprint, const emitters::KernelArguments& kernel_arguments,
    absl::FunctionRef<tsl::Future<KernelReuseCache::Entry>()> generator) {
  if (auto* local_cache = std::get_if<KernelReuseCache*>(&target_)) {
    return (*local_cache)
        ->GetWithStatus(std::move(fingerprint), kernel_arguments, generator);
  }
  const auto& shared = std::get<SharedTarget>(target_);
  return shared.cache->GetWithStatus(shared.key_prefix, std::move(fingerprint),
                                     kernel_arguments, generator);
}

}  // namespace xla::gpu
