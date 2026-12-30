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

#ifndef XLA_BACKENDS_GPU_GPU_COMPILER_H_
#define XLA_BACKENDS_GPU_GPU_COMPILER_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/optional_ref.h"
#include "llvm/IR/Module.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/autotune_results.pb.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"
#include "xla/backends/gpu/thunk_emitter/thunk_emitter.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/transforms/simplifiers/algebraic_simplifier.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/service/compilation_stats.h"
#include "xla/service/compiled_module.h"
#include "xla/service/compiler.h"
#include "xla/service/decision.h"
#include "xla/service/executable.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/llvm_compiler.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/kernel_stats.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

// The GPU compiler generates efficient GPU executables.
class GpuCompiler : public LLVMCompiler {
 public:
  using AsmModuleHook = absl::AnyInvocable<void(absl::string_view)>;

  GpuCompiler(se::Platform::Id platform_id, const char* target_triple,
              const char* data_layout);

  using LLVMCompiler::Compile;

  // An attached device is passed in via stream_exec. We get GPU configuration
  // from the attached device OR from the `options` struct (in which case the
  // attached device is ignored during the compilation).
  // If you call this directly, follow it with RunBackend rather than Compile.
  absl::StatusOr<std::unique_ptr<HloModule>> RunHloPasses(
      std::unique_ptr<HloModule> module, se::StreamExecutor* stream_exec,
      const CompileOptions& options) override;

  absl::StatusOr<std::unique_ptr<Executable>> RunBackend(
      std::unique_ptr<HloModule> module, se::StreamExecutor* stream_exec,
      const CompileOptions& options) override;

  absl::StatusOr<std::vector<std::unique_ptr<CompiledModule>>>
  CompileAheadOfTime(std::unique_ptr<HloModule> hlo_module,
                     AotCompilationOptions const& options) override;

  se::Platform::Id PlatformId() const override { return platform_id_; }

  HloCostAnalysis::ShapeSizeFunction ShapeSizeBytesFunction() const override;

  // Returns a (deserialized) AotCompilationResult from a serialized
  // AotCompilationResult.
  absl::StatusOr<std::unique_ptr<CompiledModule>> LoadAotCompilationResult(
      const std::string& serialized_aot_result) override;

  absl::StatusOr<std::unique_ptr<CompiledModule>> Export(
      Executable* executable) override;

  absl::Status RunPostSchedulingPipelines(HloModule* module,
                                          int64_t scheduler_mem_limit,
                                          const GpuTopology& gpu_topology,
                                          const GpuAliasInfo* alias_info);

  std::string target_triple() const { return target_triple_; }
  std::string data_layout() const { return data_layout_; }

  const char* GetDataLayout() const { return data_layout_; }

  const char* GetTargetTriple() const { return target_triple_; }

  int64_t GetPointerSize() const { return pointer_size_; }

  virtual std::unique_ptr<GpuAliasInfo> GetAliasInfo(
      const se::DeviceDescription& device_description) const {
    return std::make_unique<GpuAliasInfo>(device_description);
  }

  virtual absl::StatusOr<bool> CanUseLinkModules(
      const HloModuleConfig& config,
      const stream_executor::DeviceDescription& device_description,
      se::StreamExecutor* absl_nullable stream_exec) {
    return false;
  }

  // Whether a ragged dot that RaggedDotBackendSelector would leave for the
  // cuDNN fusion can actually be lowered by cuDNN on the target. `stream_exec`
  // is null for deviceless (AOT) compilation. Backends without a cuDNN probe
  // cannot verify cuDNN support and therefore reject every ragged dot.
  virtual Decision IsRaggedDotSupportedByCuDnn(
      const HloInstruction* instr, const GpuTargetConfig& gpu_target_config,
      se::StreamExecutor* absl_nullable stream_exec) const {
    return Decision::Forbid("backend has no cuDNN ragged dot probe");
  }

  // Returns the LLVM command line options that we use for compilation.
  // THey need to be set globally whenever we call into LLVM.
  virtual std::vector<std::string> GetLLVMCommandLineOptions(
      const DebugOptions& debug_options) const = 0;

  // Sets a callback that is invoked with all compiled ptx.
  // Can be used for logging or statistics collection.
  void SetAsmHook(AsmModuleHook hook) {
    absl::MutexLock lock(user_asm_hook_m_);
    user_asm_hook_ = std::move(hook);
  }
  void RemoveAsmHook() {
    absl::MutexLock lock(user_asm_hook_m_);
    user_asm_hook_ = nullptr;
  }

  // Clears the MLIR context pool.
  void ClearMlirContextPool();

 protected:
  struct BackendCompileResult {
    std::string asm_text;
    std::vector<uint8_t> binary;
    ModuleStats module_stats;
  };

  static std::unique_ptr<HloPassPipeline> GetCustomKernelRewriterPipeline(
      const stream_executor::DeviceDescription& device_description);

  // During compilation with device, stream_exec != null and autotune_results
  // == null. During deviceless AOT compilation, stream_exec == null and
  // autotune_results != null.
  // thread_pool is used to speed up compilation during autotuning.
  virtual absl::Status OptimizeHloPostLayoutAssignment(
      HloModule* hlo_module, se::StreamExecutor* stream_exec,
      const CompileOptions& options, const GpuTopology& gpu_topology,
      const GpuAliasInfo* alias_info, tsl::thread::ThreadPool* thread_pool,
      CompilationStats* compilation_stats, mlir::MLIRContext* mlir_context);

  virtual absl::Status AddConfigAssignerPass(
      HloPassPipeline* pipeline, HloModule* hlo_module,
      const se::GpuComputeCapability& gpu_version,
      const CompileOptions& options, tsl::thread::ThreadPool* thread_pool,
      stream_executor::StreamExecutor* stream_executor,
      const GpuTargetConfig* target_config, const AliasInfo* alias_info,
      mlir::MLIRContext* mlir_context,
      HloCostAnalysis::ShapeSizeFunction shape_size_fn,
      const MultiProcessKeyValueStore& key_value_store);

  // Runs cuDNN fusion and custom call compiler passes.
  virtual absl::Status RunCudnnCompilerPasses(
      HloModule* module, se::StreamExecutor* stream_exec,
      const Compiler::GpuTargetConfig& gpu_target_config,
      BinaryMap* dnn_compiled_graphs) {
    return absl::OkStatus();
  }

  MlirContextPool& mlir_context_pool() { return mlir_context_pool_; }

 private:
  struct CompileResultWithMetadata {
    BackendCompileResult backend_result;
    CompileModuleResults compile_module_results;
  };

  // Schedule and compile the module.
  absl::StatusOr<CompileResultWithMetadata> CompileToBackendResult(
      HloModule* module, llvm::LLVMContext* llvm_context,
      const GpuTopology& gpu_topology, const CompileOptions& options,
      se::StreamExecutor* absl_nullable stream_exec,
      mlir::MLIRContext* mlir_context, bool use_shared_kernel_cache);

  absl::StatusOr<std::unique_ptr<Executable>> RunBackendWithKernelCache(
      std::unique_ptr<HloModule> module, se::StreamExecutor* stream_exec,
      const CompileOptions& options, bool use_shared_kernel_cache);

  absl::StatusOr<BackendCompileResult> CompileSingleModule(
      const HloModuleConfig& module_config,
      const stream_executor::DeviceDescription& device_description,
      const HloModule* debug_module, llvm::Module* llvm_module,
      absl::optional_ref<const GpuKernelSpec> spec,
      absl::string_view kernel_fingerprint, bool relocatable,
      std::optional<int> shard_number);

  absl::Status LoadAutotuneResultsFromFile(const DebugOptions& debug_options);
  absl::Status SerializeAutotuneResultsToFile(
      const DebugOptions& debug_options);

  absl::Status RunPreSchedulingPasses(
      HloModule* module, const se::DeviceDescription& gpu_device_info,
      const GpuAliasInfo* alias_info);
  absl::Status RunCollectiveScheduleLinearizerPasses(
      HloModule* hlo_module, se::StreamExecutor* stream_exec,
      CompilationStats* compilation_stats);

  // During compilation with device, stream_exec != null and autotune_results
  // == null. During deviceless AOT compilation, stream_exec == null and
  // autotune_results != null.
  absl::Status OptimizeHloModule(HloModule* hlo_module,
                                 se::StreamExecutor* stream_exec,
                                 const CompileOptions& options,
                                 const GpuTopology& gpu_topology,
                                 const GpuAliasInfo* alias_info,
                                 CompilationStats* compilation_stats);

  virtual absl::Status OptimizeHloConvolutionCanonicalization(
      HloModule* hlo_module, const se::GpuComputeCapability& gpu_version,
      se::dnn::VersionInfo dnn_version,
      const se::SemanticVersion& toolkit_version,
      CompilationStats* compilation_stats) = 0;

  // Returns the backend-specific file extension for asm files.
  virtual absl::StatusOr<absl::string_view> AsmFileExtension() const {
    return absl::UnimplementedError("AsmFileExtension is not implemented.");
  }

  // TODO(timshen): Replace `debug_module` with some portable debug information
  // that accommodates both HLO and MLIR.
  virtual absl::StatusOr<BackendCompileResult> CompileTargetBinary(
      const HloModuleConfig& module_config, llvm::Module* llvm_module,
      absl::string_view kernel_fingerprint,
      const stream_executor::DeviceDescription& device_description,
      bool relocatable, const HloModule* debug_module,
      std::optional<int> shard_number) = 0;

  // Inserts and optimizes mandatory copies. Necessary for correctness.
  absl::Status RunPreSchedulingCopyInsertion(
      HloModule& hlo_module, const se::DeviceDescription& device_description,
      const GpuAliasInfo* alias_info);

  virtual absl::StatusOr<std::vector<uint8_t>> LinkModules(
      const stream_executor::DeviceDescription& device_description,
      std::vector<std::vector<uint8_t>> modules,
      const DebugOptions& debug_options,
      se::StreamExecutor* absl_nullable stream_exec) {
    return Unimplemented("LinkModules is not implemented.");
  }

  // Runs HLO passes on the given module. If the module has a schedule, it is
  // assumed that the module is already optimized and no passes are run.
  absl::StatusOr<std::unique_ptr<HloModule>> RunHloPassesIfNeeded(
      std::unique_ptr<HloModule> hlo_module,
      se::StreamExecutor* absl_nullable executor,
      const CompileOptions& compile_options);

  se::Platform::Id platform_id_;

  // The triple that represents our target.
  const char* target_triple_;

  // The data layout of the emitted module.
  const char* data_layout_;

  // The size in bytes of a pointer. Used by ShapeSizeBytesFunction.
  const int64_t pointer_size_;

  GpuCompiler(const GpuCompiler&) = delete;
  GpuCompiler& operator=(const GpuCompiler&) = delete;

  absl::Mutex user_asm_hook_m_;
  AsmModuleHook user_asm_hook_ ABSL_GUARDED_BY(user_asm_hook_m_);

  MlirContextPool mlir_context_pool_;
  // Reused across AOT compilations that opt in via GpuAotCompilationOptions.
  SharedKernelCache shared_kernel_cache_{/*max_entries=*/4096};

  // Tracks active config-assigner invocations and serializes check-and-clear on
  // `mlir_context_pool_` so a newly entering invocation cannot race with the
  // previous last exiter calling Clear().
  absl::Mutex active_config_assigners_mu_;
  int active_config_assigners_ ABSL_GUARDED_BY(active_config_assigners_mu_) = 0;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_GPU_COMPILER_H_
