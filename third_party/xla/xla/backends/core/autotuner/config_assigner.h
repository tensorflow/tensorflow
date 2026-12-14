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

#ifndef XLA_BACKENDS_CORE_AUTOTUNER_CONFIG_ASSIGNER_H_
#define XLA_BACKENDS_CORE_AUTOTUNER_CONFIG_ASSIGNER_H_

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/backends/core/autotuner/autotuner.h"
#include "xla/backends/core/autotuner/autotuner_cache_interface.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/core/autotuner/codegen_orchestrator.h"
#include "xla/backends/core/autotuner/hlo_extractor.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/threadpool.h"

namespace xla {

// ConfigAssigner is responsible for assigning a config to requested HLO
// instructions. The configs could be cached, default, first-supported, or
// tuned.
class ConfigAssigner {
 public:
  // TODO(b/519057668): Consolidate cache fallback options for better
  // readability.
  struct Options {
    // If false, the config-assigner will not perform autotuning and only rely
    // on cache or fallback options. This can lead to suboptimal performance.
    // Fallback options include first supported config, default config or best
    // config estimated by by cost-model if enabled.
    bool allow_autotuning = true;
    // Backends whose configs can be picked by their estimated runtime, without
    // autotuning. If empty, no config is picked by its estimate.
    std::vector<autotuner::Backend> backends_to_prefer_estimated_configs;
    bool expect_all_instructions_in_cache = false;
    // If true, the config-assigner will dump HLO modules before and after
    // applying the best config.
    bool dump_hlos = false;
    // TODO(b/545120488): Remove when xla_gpu_use_new_autotune_cache_format flag
    // is removed.
    bool use_new_cache_format = false;
    // When autotuning is disabled, if true, compiles all supported configs in
    // parallel before returning the first successful one.
    bool compile_all_supported_configs = false;
    // Single serialized config to override config of all instructions,
    // bypassing cache and autotuning.
    std::string force_config = "";
    // When a config is picked without online autotuning, returns the backend
    // whose supported configs are tried first; the configs of the other
    // backends follow in registration order. Not consulted when online
    // autotuning picks the config.
    std::function<std::optional<autotuner::Backend>(const HloInstruction&)>
        default_backend_fn;

    std::string ToString() const;
  };

  using Config = CodegenOrchestrator::Config;

  // If `optimal_config_cache` is null, the config-assigner neither reads from
  // nor writes to any autotune cache.
  static absl::StatusOr<std::unique_ptr<ConfigAssigner>> Create(
      Options options,
      absl_nullable std::unique_ptr<AutotunerCacheInterface>
          optimal_config_cache,
      absl_nonnull std::unique_ptr<CodegenOrchestrator> orchestrator,
      absl_nullable std::unique_ptr<Autotuner> autotuner,
      tsl::thread::ThreadPool* thread_pool = nullptr);

  // Online module-level entry point.
  absl::Status AssignConfigs(HloModule* module,
                             const InstructionFilterFn& should_assign_config);

  // Online sharded module-level entry point.
  absl::Status AssignConfigs(HloModule* module,
                             const InstructionFilterFn& should_assign_config,
                             MultiProcessKeyValueStore& sharding_kv_store);

  // Single instruction entry point.
  absl::Status AssignConfig(HloInstruction* instr);

  AutotunerCacheInterface::CacheStats GetCacheStats() const;

 private:
  ConfigAssigner(Options options,
                 absl_nullable std::unique_ptr<AutotunerCacheInterface> cache,
                 absl_nonnull std::unique_ptr<CodegenOrchestrator> orchestrator,
                 absl_nullable std::unique_ptr<Autotuner> autotuner,
                 tsl::thread::ThreadPool* thread_pool,
                 std::optional<Config> forced_config = std::nullopt)
      : options_(options),
        optimal_config_cache_(std::move(cache)),
        orchestrator_(std::move(orchestrator)),
        autotuner_(std::move(autotuner)),
        thread_pool_(thread_pool),
        forced_config_(std::move(forced_config)) {}

  using InstructionGroup = std::vector<HloInstruction*>;

  // Gets the best config for each given instruction and errors out if any of
  // them fails. The config could be one of the following depending on the
  // options:
  // 1. Check the forced config or the cache.
  // 2. Check the first compilable estimated config (if cost model is enabled).
  // 3. Check the first compilable config or the default config (if
  //    autotuning is disabled), or tune the instruction.
  // Tuned config is updated in the cache if it is provided.
  absl::StatusOr<std::vector<Config>> GetConfigsForAll(
      const std::vector<InstructionGroup>& instruction_groups);

  // Returns a forced or cached config for the given HLO instruction, or
  // std::nullopt on a cache miss.
  // Cache miss with expect_all_instructions_in_cache makes the method return a
  // NotFound error.
  absl::StatusOr<std::optional<Config>> GetForcedOrCachedConfig(
      const HloInstruction* instr);

  // Attempts to compile estimated configs in sorted order with fastest first.
  // Returns std::nullopt if backends_to_prefer_estimated_configs is empty or no
  // estimated config compiles.
  // Estimated configs compile on the thread pool.
  // If autotuning is enabled, a compilable estimated config is inserted into
  // the cache.
  tsl::Future<std::optional<Config>> GetConfigUsingEstimations(
      const HloInstruction* instr);

  // Tunes the given HLO instruction and inserts the winning config into the
  // cache. Falls back to the first compilable or default config when
  // autotuning is disabled.
  tsl::Future<Config> GetTunedOrFallbackConfig(const HloInstruction* instr);

  // Gets the first compilable config under the supported configurations for the
  // given HLO instruction.
  absl::StatusOr<Config> GetFirstCompilableConfig(
      const HloInstruction* instr, std::vector<Config> supported_configs);

  // Returns the supported configs that have an estimated runtime, sorted with
  // the fastest first.
  absl::StatusOr<std::vector<Config>> GetEstimatedConfigs(
      const HloInstruction* instr);

  // Gets the first compilable supported config or default config for the given
  // HLO instruction when autotuning is disabled.
  absl::StatusOr<Config> GetFirstCompilableConfigOrDefault(
      const HloInstruction* instr);

  // Returns the cached config for the given HLO instruction, if any.
  // Otherwise (including when there is no cache), returns std::nullopt.
  std::optional<Config> LookUp(const HloInstruction* instr) const;
  // Inserts the given config into the cache for the given HLO instruction.
  // No-op if there is no cache.
  absl::Status Insert(const HloInstruction* instr, const Config& config);

  // Dumps HLO before and after applying the config.
  absl::Status DumpHlo(const HloInstruction& instr, const Config& config);

  Options options_;
  // Null if the config-assigner must not use any autotune cache.
  absl_nullable std::unique_ptr<AutotunerCacheInterface> optimal_config_cache_;
  absl_nonnull std::unique_ptr<CodegenOrchestrator> orchestrator_;
  absl_nullable std::unique_ptr<Autotuner> autotuner_;
  tsl::thread::ThreadPool* thread_pool_ = nullptr;
  int dump_counter_ = 0;
  std::optional<Config> forced_config_;
};

}  // namespace xla

#endif  // XLA_BACKENDS_CORE_AUTOTUNER_CONFIG_ASSIGNER_H_
