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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_CONFIG_ASSIGNER_PASS_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_CONFIG_ASSIGNER_PASS_H_

#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_indexing_performance_model.h"
#include "xla/core/autotuner/autotuner.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/core/autotuner/codegen_orchestrator.h"
#include "xla/core/autotuner/config_assigner.h"
#include "xla/core/autotuner/hlo_extractor.h"
#include "xla/core/autotuner/profiler.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/service/compiler.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/platform_id.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla.pb.h"

namespace xla {
class AliasInfo;
namespace gpu {

class GpuCompiler;

ConfigAssigner::Options GetConfigAssignerOptions(
    const DebugOptions& debug_options, bool is_deviceless = false);

CodegenOrchestrator::Options GetCodegenOrchestratorOptions(
    const DebugOptions& debug_options);

// Deduce autotuner settings from DebugOptions, if the device doesn't support
// buffer checking, explicitly set is_buffer_check_supported to false.
Autotuner::Options GetAutotunerOptions(const DebugOptions& debug_options,
                                       bool is_buffer_check_supported = true);

// Deduce profile options from DebugOptions, if the device doesn't support
// buffer checking, explicitly set is_buffer_check_supported to false.
ProfileOptions GetProfileOptions(const DebugOptions& debug_options,
                                 bool is_buffer_check_supported = true);

// Returns the backends that the flags enable and that the device supports.
std::vector<autotuner::Backend> GetEnabledBackendTypes(
    const DebugOptions& debug_options,
    const se::GpuComputeCapability& gpu_version);

// Returns which instructions to assign configs to, given the backends that can
// assign them.
InstructionFilterFn GetShouldAssignConfigToInstructionFn(
    const DebugOptions& debug_options,
    absl::Span<const autotuner::Backend> enabled_backends);

// HloModulePass that assigns backend configurations.
class ConfigAssignerPass : public HloModulePass {
 public:
  using GetBackendsFn = std::function<
      absl::StatusOr<std::vector<std::unique_ptr<CodegenBackend>>>(
          SymbolicExprContextPool* absl_nonnull)>;

  // Creates the backends of `backend_types` that the platform provides.
  static absl::StatusOr<std::vector<std::unique_ptr<CodegenBackend>>>
  CreateBackends(
      absl::Span<const autotuner::Backend> backend_types,
      se::StreamExecutor* stream_exec,
      se::DeviceAddressAllocator* device_allocator,
      const Compiler::GpuTargetConfig* target_config,
      const AliasInfo* alias_info, const DebugOptions& debug_options,
      mlir::MLIRContext* mlir_context,
      HloCostAnalysis::ShapeSizeFunction shape_size_fn, Compiler* compiler,
      se::PlatformId platform_id, tsl::thread::ThreadPool* thread_pool,
      MlirContextPool* absl_nonnull mlir_context_pool,
      SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool);

  // Note: the target_config must outlive the pass.
  static absl::StatusOr<std::unique_ptr<ConfigAssignerPass>> Create(
      GetBackendsFn get_backends_fn, const DebugOptions& debug_options,
      se::StreamExecutor* stream_executor, tsl::thread::ThreadPool* thread_pool,
      const Compiler::GpuTargetConfig* target_config,
      const AliasInfo* alias_info, mlir::MLIRContext* mlir_context,
      HloCostAnalysis::ShapeSizeFunction shape_size_fn,
      se::DeviceAddressAllocator* allocator = nullptr,
      MultiProcessKeyValueStore key_value_store = MultiProcessKeyValueStore());

  absl::string_view name() const override {
    // If the user targets "autotuner" in disabling/enabling/dumping,
    // dynamically pretend our name is "autotuner".
    if (absl::c_linear_search(debug_options_.xla_disable_hlo_passes(),
                              "autotuner") ||
        absl::c_linear_search(debug_options_.xla_enable_hlo_passes_only(),
                              "autotuner") ||
        absl::StrContains(debug_options_.xla_dump_hlo_pass_re(), "autotuner") ||
        absl::StrContains(debug_options_.xla_run_hlo_passes_starting_from(),
                          "autotuner")) {
      LOG_FIRST_N(WARNING, 4)
          << "The autotuner pass has been renamed to config-assigner. "
             "Please update your flags to use config-assigner.";
      return "autotuner";
    }
    return "config-assigner";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  explicit ConfigAssignerPass(
      const DebugOptions& debug_options,
      std::unique_ptr<SymbolicExprContextPool> symbolic_expr_context_pool,
      std::unique_ptr<ConfigAssigner> config_assigner,
      InstructionFilterFn should_assign_config_to,
      MultiProcessKeyValueStore key_value_store, bool enable_sharding)
      : debug_options_(debug_options),
        symbolic_expr_context_pool_(std::move(symbolic_expr_context_pool)),
        config_assigner_(std::move(config_assigner)),
        should_assign_config_to_(std::move(should_assign_config_to)),
        key_value_store_(std::move(key_value_store)),
        enable_sharding_(enable_sharding) {}

  DebugOptions debug_options_;
  // Must outlive `config_assigner_`, whose backends borrow contexts from it.
  std::unique_ptr<SymbolicExprContextPool> symbolic_expr_context_pool_;
  std::unique_ptr<ConfigAssigner> config_assigner_;
  InstructionFilterFn should_assign_config_to_;
  MultiProcessKeyValueStore key_value_store_;
  bool enable_sharding_ = false;
};


}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_CONFIG_ASSIGNER_PASS_H_
