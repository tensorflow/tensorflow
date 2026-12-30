/* Copyright 2025 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http:www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/blocking_counter.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/core/autotuner/gpu_profiler.h"
#include "xla/backends/gpu/gpu_compiler.h"
#include "xla/backends/gpu/hlo/transforms/config_assigner_pass.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/core/autotuner/autotuner.h"
#include "xla/core/autotuner/autotuner_cache_interface.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/core/autotuner/codegen_orchestrator.h"
#include "xla/core/autotuner/directory_store.h"
#include "xla/core/autotuner/hlo_extractor.h"
#include "xla/core/autotuner/in_memory_store.h"
#include "xla/core/autotuner/profiler.h"
#include "xla/core/autotuner/tiered_cache.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/compiler.h"
#include "xla/service/platform_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/integrations/device_mem_allocator.h"
#include "xla/stream_executor/integrations/tf_allocator_adapter.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/tools/hlo_module_loader.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/framework/bfc_allocator.h"
#include "xla/tsl/framework/device_id.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/util/command_line_flags.h"
#include "xla/xla.pb.h"
#include "tsl/platform/cpu_info.h"
#include "tsl/platform/init_main.h"

namespace {

const char* const kUsage = R"(
This tool autotunes a list of HLO modules and prints the results to stdout.

Usage:

  bazel run autotuner_main -- --hlo_files=path/to/*.hlo,path/to/hlo_module2.hlo \
    [--cache_dir=path/to/cache]
)";
}  // namespace

namespace xla {
namespace gpu {
namespace {

// An AutotunerCache that prints the cached configs to stdout. Used for
// debugging and testing.
class PrintingAutotunerCache : public AutotunerCacheInterface {
 public:
  std::optional<Config> Lookup(const HloInstruction* instr) override {
    return std::nullopt;
  }

  absl::Status Insert(const HloInstruction* instr,
                      const Config& best_config) override {
    std::cout << "PrintingAutotunerCache:\n"
              << "  Instruction: " << instr->ToString() << "\n"
              << "  Backend:     "
              << autotuner::Backend_Name(best_config.codegen_backend) << "\n"
              << "  Config:      "
              << best_config.backend_config.ShortDebugString() << std::endl;
    return absl::OkStatus();
  }

  CacheStats GetCacheStats() const override { return {}; }

  absl::StatusOr<std::string> Serialize(
      absl::Span<const HloInstruction* const> instructions_to_serialize)
      override {
    return "";
  }

  absl::Status Deserialize(absl::string_view serialized_cache) override {
    return absl::OkStatus();
  }
};

absl::StatusOr<std::vector<std::string>> GetHloFiles(
    absl::string_view hlo_files_str) {
  std::vector<std::string> hlo_files_patterns =
      absl::StrSplit(hlo_files_str, ',', absl::SkipEmpty());
  std::vector<std::string> hlo_files;
  for (const auto& pattern : hlo_files_patterns) {
    std::vector<std::string> matched_files;
    ABSL_RETURN_IF_ERROR(
        tsl::Env::Default()->GetMatchingPaths(pattern, &matched_files))
        << "Failed to match pattern: " << pattern;
    if (matched_files.empty()) {
      LOG(WARNING) << "No files matched pattern: " << pattern;
    }
    hlo_files.insert(hlo_files.end(), matched_files.begin(),
                     matched_files.end());
  }
  return hlo_files;
}

struct AutotunerEnvironment {
  // For codegen backends.
  std::unique_ptr<GpuCompiler> compiler;
  std::unique_ptr<mlir::MLIRContext> mlir_context;
  std::unique_ptr<MlirContextPool> mlir_context_pool;
  std::unique_ptr<SymbolicExprContextPool> symbolic_expr_context_pool;
  std::unique_ptr<AliasInfo> alias_info;
  std::unique_ptr<Compiler::GpuTargetConfig> target_config;
  // For profiling.
  std::vector<std::unique_ptr<se::Stream>> streams;
  std::unique_ptr<se::DeviceAddressAllocator> allocator;
  // For cache
  AutotuneCacheContext cache_ctx;
  // For parallel codegen and autotuning.
  std::unique_ptr<tsl::thread::ThreadPool> thread_pool;
  // The autotuner.
  std::unique_ptr<Autotuner> autotuner;
};

absl::StatusOr<std::unique_ptr<se::DeviceAddressAllocator>>
CreateMultiDeviceAllocator(se::Platform* platform,
                           se::StreamExecutor* stream_executor_0,
                           std::vector<std::unique_ptr<se::Stream>>& streams) {
  int device_count = platform->VisibleDeviceCount();
  std::vector<se::MultiDeviceAdapter::AllocatorInfo> allocator_infos;
  allocator_infos.reserve(device_count);

  for (int i = 0; i < device_count; ++i) {
    ABSL_ASSIGN_OR_RETURN(se::StreamExecutor * stream_executor,
                     platform->ExecutorForDevice(i));
    TF_RET_CHECK(stream_executor->GetDeviceDescription().name() ==
                 stream_executor_0->GetDeviceDescription().name())
        << "Devices are not the same: device 0 is "
        << stream_executor_0->GetDeviceDescription().name() << ", device " << i
        << " is " << stream_executor->GetDeviceDescription().name();

    int64_t free_memory;
    int64_t total_memory;
    TF_RET_CHECK(
        stream_executor->DeviceMemoryUsage(&free_memory, &total_memory));

    auto sub_allocator = std::make_unique<se::DeviceMemAllocator>(
        stream_executor, tsl::PlatformDeviceId(i));
    tsl::BFCAllocator::Options opts;
    opts.allow_growth = true;
    auto bfc_allocator = std::make_shared<tsl::BFCAllocator>(
        std::move(sub_allocator), total_memory,
        absl::StrCat("gpu_profiler_", i, "_bfc"), opts);

    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<se::Stream> stream,
                     stream_executor->CreateStream());
    se::Stream* stream_ptr = stream.get();
    streams.push_back(std::move(stream));

    allocator_infos.push_back(
        {std::move(bfc_allocator), stream_ptr, /*memory_space=*/0, i});
  }

  return std::make_unique<se::MultiDeviceAdapter>(platform,
                                                  std::move(allocator_infos));
}

absl::StatusOr<AutotunerEnvironment> CreateAutotunerEnvironment(
    const DebugOptions& debug_options) {
  CodegenOrchestrator::Options orchestrator_options =
      GetCodegenOrchestratorOptions(debug_options);
  ABSL_ASSIGN_OR_RETURN(std::string platform_name,
                   PlatformUtil::CanonicalPlatformName("gpu"));

  ABSL_ASSIGN_OR_RETURN(se::Platform * platform,
                   se::PlatformManager::PlatformWithName(
                       absl::AsciiStrToUpper(platform_name)));
  if (platform->VisibleDeviceCount() == 0) {
    return absl::InternalError("No devices found");
  }

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<Compiler> compiler_base,
                   xla::Compiler::GetForPlatform(platform->id()));
  auto compiler = std::unique_ptr<GpuCompiler>(
      absl::down_cast<GpuCompiler*>(compiler_base.release()));
  ABSL_ASSIGN_OR_RETURN(se::StreamExecutor * stream_executor_0,
                   platform->ExecutorForDevice(0));
  auto alias_info =
      compiler->GetAliasInfo(stream_executor_0->GetDeviceDescription());
  auto target_config =
      std::make_unique<Compiler::GpuTargetConfig>(stream_executor_0);

  auto mlir_context = std::make_unique<mlir::MLIRContext>();
  xla::RegisterSymbolicExprStorage(mlir_context.get());
  auto mlir_context_pool = std::make_unique<MlirContextPool>(CreateMlirContext);
  std::unique_ptr<SymbolicExprContextPool> symbolic_expr_context_pool(
      new SymbolicExprContextPool(CreateSymbolicExprContextPool()));

  auto thread_pool = std::make_unique<tsl::thread::ThreadPool>(
      tsl::Env::Default(), "autotuner", tsl::port::MaxParallelism());

  int device_count = platform->VisibleDeviceCount();
  std::vector<std::unique_ptr<se::Stream>> streams;
  streams.reserve(device_count);

  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<se::DeviceAddressAllocator> allocator,
      CreateMultiDeviceAllocator(platform, stream_executor_0, streams));

  std::vector<std::unique_ptr<Profiler>> autotuner_profilers;
  autotuner_profilers.reserve(device_count);

  for (int i = 0; i < device_count; ++i) {
    ABSL_ASSIGN_OR_RETURN(se::StreamExecutor * stream_executor,
                     platform->ExecutorForDevice(i));
    std::unique_ptr<Profiler> profiler = GpuProfiler::Create(
        stream_executor, GetProfileOptions(debug_options), allocator.get());
    TF_RET_CHECK(profiler != nullptr)
        << "Failed to create profiler for device " << i;

    autotuner_profilers.push_back(std::move(profiler));
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::unique_ptr<CodegenBackend>> autotuner_backends,
      ConfigAssignerPass::CreateBackends(
          GetEnabledBackendTypes(
              debug_options,
              target_config->device_description.gpu_compute_capability()),
          stream_executor_0, allocator.get(), target_config.get(),
          alias_info.get(), debug_options, mlir_context.get(),
          compiler->ShapeSizeBytesFunction(), compiler.get(), platform->id(),
          thread_pool.get(), mlir_context_pool.get(),
          symbolic_expr_context_pool.get()));

  AutotuneCacheContext ctx = AutotuneCacheContext::Create(
      target_config->device_description, autotuner_backends);

  ABSL_ASSIGN_OR_RETURN(auto autotuner_orchestrator,
                   CodegenOrchestrator::Create(std::move(autotuner_backends),
                                               orchestrator_options));

  Autotuner::Options autotuner_options = GetAutotunerOptions(debug_options);
  autotuner_options.cache_context = ctx;
  ABSL_ASSIGN_OR_RETURN(auto autotuner,
                   Autotuner::Create(std::move(autotuner_orchestrator),
                                     std::move(autotuner_profilers),
                                     autotuner_options, thread_pool.get()));

  return AutotunerEnvironment{std::move(compiler),
                              std::move(mlir_context),
                              std::move(mlir_context_pool),
                              std::move(symbolic_expr_context_pool),
                              std::move(alias_info),
                              std::move(target_config),
                              std::move(streams),
                              std::move(allocator),
                              std::move(ctx),
                              std::move(thread_pool),
                              std::move(autotuner)};
}

absl::Status InsertTuningResultsToCache(
    absl::Span<const Autotuner::TuningResult> results,
    AutotunerCacheInterface* autotuner_cache,
    tsl::thread::ThreadPool* thread_pool) {
  if (results.empty()) {
    return absl::OkStatus();
  }

  tsl::Executor* executor = thread_pool != nullptr
                                ? thread_pool->AsExecutor()
                                : &tsl::InlineExecutor::Instance();

  absl::BlockingCounter counter(results.size());
  absl::Mutex status_mu;
  absl::Status insert_status = absl::OkStatus();

  for (const auto& result : results) {
    AutotunerCacheInterface::Config cached_config;
    cached_config.codegen_backend = result.config.codegen_backend->backend();
    cached_config.backend_config = *result.config.backend_config;
    const HloInstruction* instr = result.instruction;

    executor->Execute([instr, cached_config, autotuner_cache, &counter,
                       &status_mu, &insert_status]() {
      absl::Status s = autotuner_cache->Insert(instr, cached_config);
      if (!s.ok()) {
        absl::MutexLock lock(status_mu);
        insert_status.Update(s);
      }
      counter.DecrementCount();
    });
  }
  counter.Wait();
  return insert_status;
}

}  // namespace

absl::Status RunAutotuning(const std::vector<std::string>& hlo_files,
                           const DebugOptions& debug_options,
                           absl::string_view cache_dir) {
  ABSL_ASSIGN_OR_RETURN(AutotunerEnvironment env,
                   CreateAutotunerEnvironment(debug_options));

  std::unique_ptr<AutotunerCacheInterface> autotuner_cache;
  DirectoryStore* directory_store = nullptr;
  if (!cache_dir.empty()) {
    auto primary = std::make_unique<InMemoryStore>();
    auto secondary = std::make_unique<DirectoryStore>(std::string(cache_dir),
                                                      CacheMode::kReadWrite);
    directory_store = secondary.get();
    KeyMatchingMode matching_mode =
        debug_options.xla_autotune_cache_require_strict_codegen_match()
            ? KeyMatchingMode::kStrict
            : KeyMatchingMode::kLoose;
    autotuner_cache = std::make_unique<TieredCache>(
        env.cache_ctx, matching_mode, std::move(primary), std::move(secondary));
  } else {
    autotuner_cache = std::make_unique<PrintingAutotunerCache>();
  }

  InstructionFilterFn should_assign_config_to_instr =
      GetShouldAssignConfigToInstructionFn(
          debug_options,
          GetEnabledBackendTypes(
              debug_options,
              env.target_config->device_description.gpu_compute_capability()));

  auto should_autotune = [&autotuner_cache, &should_assign_config_to_instr](
                             const xla::HloInstruction& instr) {
    if (!should_assign_config_to_instr(instr)) {
      return false;
    }
    return !autotuner_cache->Lookup(&instr).has_value();
  };
  absl::Status combined_status = absl::OkStatus();

  for (const auto& hlo_file : hlo_files) {
    LOG(INFO) << "Autotuning " << hlo_file;
    absl::Time start_time = absl::Now();
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                     LoadModuleFromFile(hlo_file));
    absl::Duration module_load_time = absl::Now() - start_time;
    absl::Time autotune_start_time = absl::Now();
    absl::StatusOr<std::vector<Autotuner::TuningResult>> results =
        env.autotuner->TuneConfigs(*module, should_autotune);
    if (!results.ok()) {
      LOG(ERROR) << "Failed to autotune " << module->name() << ": "
                 << results.status();
      combined_status.Update(results.status());
      continue;
    }
    absl::Duration autotune_duration = absl::Now() - autotune_start_time;

    combined_status.Update(InsertTuningResultsToCache(
        *results, autotuner_cache.get(),
        cache_dir.empty() ? nullptr : env.thread_pool.get()));
    if (directory_store != nullptr) {
      directory_store->Flush();
    }

    env.compiler->ClearMlirContextPool();
    absl::Duration total_duration = absl::Now() - start_time;
    absl::Duration cache_update_duration =
        total_duration - autotune_duration - module_load_time;
    LOG(INFO) << "Autotuning " << module->name() << " took "
              << autotune_duration << " (module load: " << module_load_time
              << ", cache update: " << cache_update_duration
              << ", total: " << total_duration << ")";
  }
  return combined_status;
}

}  // namespace gpu
}  // namespace xla

int main(int argc, char* argv[]) {
  std::string hlo_files_str;
  std::string cache_dir;
  std::vector<tsl::Flag> flag_list = {
      tsl::Flag("hlo_files", &hlo_files_str,
                "Comma-separated list of paths to the HLO files to autotune."),
      tsl::Flag("cache_dir", &cache_dir,
                "Directory path for the autotuner directory cache."),
  };

  const std::string usage_string =
      absl::StrCat(kUsage, "\n\n", tsl::Flags::Usage(argv[0], flag_list));
  bool parse_ok = tsl::Flags::Parse(&argc, argv, flag_list);
  if (!parse_ok) {
    LOG(QFATAL) << usage_string;
  }
  tsl::port::InitMain(usage_string.c_str(), &argc, &argv);

  absl::StatusOr<std::vector<std::string>> hlo_files_or =
      xla::gpu::GetHloFiles(hlo_files_str);
  if (!hlo_files_or.ok()) {
    LOG(QFATAL) << "Failed to get HLO files: " << hlo_files_or.status();
  }
  std::vector<std::string> hlo_files = *hlo_files_or;

  if (hlo_files.empty()) {
    LOG(QFATAL) << "No HLO files matched the specified patterns:"
                << hlo_files_str << ">";
  }

  xla::DebugOptions debug_options = xla::GetDebugOptionsFromFlags();
  absl::Status status =
      xla::gpu::RunAutotuning(hlo_files, debug_options, cache_dir);
  if (!status.ok()) {
    std::cerr << "Failed to autotune: " << status.ToString() << std::endl;
    return 1;
  }

  return 0;
}
