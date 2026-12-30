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

#include "xla/backends/gpu/hlo/transforms/config_assigner_pass.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/core/autotuner/factory.h"
#include "xla/backends/gpu/core/autotuner/gpu_default_backend_policy.h"
#include "xla/backends/gpu/core/autotuner/gpu_profiler.h"
#include "xla/backends/gpu/core/autotuner/legacy_cache.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_indexing_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/core/autotuner/autotune_cache_store.h"
#include "xla/core/autotuner/autotuner.h"
#include "xla/core/autotuner/autotuner_cache_interface.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/core/autotuner/codegen_orchestrator.h"
#include "xla/core/autotuner/config_assigner.h"
#include "xla/core/autotuner/directory_store.h"
#include "xla/core/autotuner/hlo_extractor.h"
#include "xla/core/autotuner/in_memory_store.h"
#include "xla/core/autotuner/profiler.h"
#include "xla/core/autotuner/tiered_cache.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/pjrt/distributed/key_value_store_interface.h"
#include "xla/service/compiler.h"
#include "xla/service/decision.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/platform/platform_object_registry.h"
#include "xla/stream_executor/platform_id.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/sycl/sycl_platform_id.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

namespace {

using AutotuneDecision = Decision;

// Register spilling is currently not allowed for GEMM/Conv fusions, but allowed
// for non-GEMM fusions. Register spilling configurations can be expensive to
// run and might lead to increased memory usage and potential compile-time
// regressions. These are allowed on non-GEMM fusions because sometimes these
// are the only viable configurations to try.
AutotuneDecision AllowRegSpillsForGpuInstruction(
    const HloInstruction& instruction, autotuner::Backend backend) {
  // Fission backends create loop fusions for the decomposed prologue and
  // epilogue of the GEMM fusion. These fusions are allowed to spill as they
  // have limited configs and can still be faster.
  if (backend == autotuner::Backend::CUBLASLT_FISSION ||
      backend == autotuner::Backend::CUDNN_FISSION) {
    return AutotuneDecision::Allow();
  }
  if (instruction.opcode() == HloOpcode::kCustomCall) {
    if (IsCublasLtGemm(instruction) ||
        IsCustomCallToDnnConvolution(instruction)) {
      return AutotuneDecision::Forbid(
          "Register spilling is not allowed for GEMM/Conv custom calls");
    }
  }
  if (instruction.opcode() == HloOpcode::kFusion) {
    auto gpu_config = instruction.backend_config<GpuBackendConfig>();
    if (gpu_config.ok()) {
      const FusionBackendConfig& backend_config =
          gpu_config->fusion_backend_config();
      if (backend_config.kind() == kTritonGemmFusionKind ||
          backend_config.kind() == kCuDnnFusionKind ||
          backend_config.kind() == kCustomFusionKind) {
        return AutotuneDecision::Forbid(
            "Register spilling is not allowed for GEMM/Conv fusions");
      }
    }
  }
  return AutotuneDecision::Allow();
}

AutotuneDecision ShouldAssignConfigToCustomCall(
    bool do_not_autotune_cublas, bool do_not_autotune_cudnn,
    const HloInstruction& instruction) {
  auto gpu_config = instruction.backend_config<GpuBackendConfig>();
  if (IsCublasLtGemm(instruction)) {
    if (do_not_autotune_cublas) {
      return AutotuneDecision::Forbid("Autotuning cuBLAS is disabled");
    }
    if (gpu_config.ok()) {
      // Grouped matmul stores the selected algorithm in the nested
      // grouped_gemm_backend_config, not the top-level gemm_backend_config.
      const GemmBackendConfig& gemm_config =
          IsCublasLtGroupedMatmul(instruction)
              ? gpu_config->grouped_gemm_backend_config().gemm_backend_config()
              : gpu_config->gemm_backend_config();
      if (gemm_config.has_selected_algorithm()) {
        return AutotuneDecision::Forbid(
            "cuBLAS GEMM already has a selected algorithm");
      }
    }
    return AutotuneDecision::Allow();
  }
  if (IsCustomCallToDnnConvolution(instruction)) {
    if (do_not_autotune_cudnn) {
      return AutotuneDecision::Forbid("Autotuning cuDNN is disabled");
    }
    if (gpu_config.ok() &&
        gpu_config->cudnn_conv_backend_config().has_algorithm()) {
      return AutotuneDecision::Forbid(
          "cuDNN convolution already has a selected algorithm");
    }
    return AutotuneDecision::Allow();
  }
  return AutotuneDecision::Forbid(
      "Instruction is not a supported custom call (GEMM or Conv)");
}

AutotuneDecision ShouldAssignConfigToGemmFusion(
    const HloInstruction& instruction) {
  auto gpu_config = instruction.backend_config<GpuBackendConfig>();
  if (!gpu_config.ok()) {
    return AutotuneDecision::Forbid(absl::StrCat(
        "Failed to get GPU backend config: ", gpu_config.status().message()));
  }
  const FusionBackendConfig& backend_config =
      gpu_config->fusion_backend_config();
  if (backend_config.kind() == kTritonGemmFusionKind) {
    if (backend_config.has_triton_gemm_config()) {
      return AutotuneDecision::Forbid(
          "Triton GEMM fusion already has a config");
    }
    return AutotuneDecision::Allow();
  }
  if (backend_config.kind() == kCuDnnFusionKind) {
    if (backend_config.has_cudnn_fusion_config() &&
        backend_config.cudnn_fusion_config().has_plan_id()) {
      return AutotuneDecision::Forbid("cuDNN fusion already has a config");
    }
    return AutotuneDecision::Allow();
  }
  if (backend_config.kind() == kCustomFusionKind) {
    if (backend_config.has_custom_fusion_config()) {
      return AutotuneDecision::Forbid("Custom fusion already has a config");
    }
    return AutotuneDecision::Allow();
  }
  if (IsRaggedDotTritonFusion(instruction)) {
    return AutotuneDecision::Allow();
  }
  return AutotuneDecision::Forbid(
      "Fusion kind is not supported for GEMM autotuning");
}

// Generic Triton fusions usually already have a config from the cost model.
// Autotune them only when top-k > 1 or when their block-level config is
// missing, and only with the block-level emitter, the only backend that keeps
// them as Triton fusions.
AutotuneDecision ShouldAssignConfigToTritonFusion(
    bool enable_fusion_autotuner, bool block_level_emitter_enabled,
    int top_k_configs, bool has_block_level_fusion_config) {
  if (!enable_fusion_autotuner) {
    return AutotuneDecision::Forbid("Fusion autotuner is disabled");
  }
  if (!block_level_emitter_enabled) {
    return AutotuneDecision::Forbid("Block-level emitter backend is disabled");
  }
  if (top_k_configs == 1 && has_block_level_fusion_config) {
    return AutotuneDecision::Forbid(
        "Triton fusions keep the cost model's config when autotuning over a "
        "single config");
  }
  return AutotuneDecision::Allow();
}

AutotuneDecision ShouldAssignConfigToGenericFusion(
    bool enable_fusion_autotuner,
    const absl::flat_hash_set<autotuner::Backend>& enabled_backends,
    const HloInstruction& instruction) {
  auto fusion = Cast<const HloFusionInstruction>(&instruction);
  if (fusion->fusion_kind() == HloInstruction::FusionKind::kCustom) {
    return AutotuneDecision::Forbid(
        "Custom fusions are not supported for generic fusion autotuning");
  }
  // Skip constant-only fusions (operand_count == 0): these are trivial
  // computations (e.g. broadcast-of-constant group-sizes tensors created by
  // priority_fusion) that no backend can tune and that need no profiling.
  if (fusion->operand_count() == 0) {
    return AutotuneDecision::Forbid(
        "Constant fusion (no operands) needs no autotuning");
  }
  if (absl::c_any_of(fusion->fused_instructions_computation()->instructions(),
                     HloPredicateIsOp<HloOpcode::kScatter>)) {
    return AutotuneDecision::Forbid("Fusions with Scatter are not supported");
  }
  if (enable_fusion_autotuner) {
    return AutotuneDecision::Allow();
  }
  // Without the fusion autotuner (autotune level 0 or deterministic ops),
  // fusions whose default backend is enabled still get a config, picked
  // without online autotuning. The others keep the native emitters.
  std::optional<autotuner::Backend> default_backend =
      GetDefaultBackend(instruction);
  if (default_backend.has_value() &&
      enabled_backends.contains(*default_backend)) {
    return AutotuneDecision::Allow();
  }
  return AutotuneDecision::Forbid("Fusion autotuner is disabled");
}

AutotuneDecision ShouldAssignConfigToInstruction(
    bool do_not_autotune_cublas, bool do_not_autotune_cudnn,
    bool enable_fusion_autotuner,
    const absl::flat_hash_set<autotuner::Backend>& enabled_backends,
    int top_k_configs, const HloInstruction& instruction) {
  // 1. Custom calls.
  if (instruction.opcode() == HloOpcode::kCustomCall) {
    return ShouldAssignConfigToCustomCall(do_not_autotune_cublas,
                                          do_not_autotune_cudnn, instruction);
  }
  if (instruction.opcode() == HloOpcode::kFusion) {
    // 2. GEMM fusions.
    auto gpu_config = instruction.backend_config<GpuBackendConfig>();
    if (!gpu_config.ok()) {
      return AutotuneDecision::Forbid(absl::StrCat(
          "Failed to get GPU backend config: ", gpu_config.status().message()));
    }
    const FusionBackendConfig& backend_config =
        gpu_config->fusion_backend_config();
    // Ragged-dot XTile fusions are tuned by the Triton backend only;
    // BlockLevelEmitterBackend rejects them. With Triton disabled no backend
    // supports them, so leave them the default BlockLevelFusionConfig that
    // GemmRewriter assigned rather than failing to find any config.
    if (IsRaggedDotTritonFusion(instruction)) {
      if (!enabled_backends.contains(autotuner::Backend::TRITON)) {
        return AutotuneDecision::Forbid("Triton backend is disabled");
      }
      return ShouldAssignConfigToGemmFusion(instruction);
    }
    if (backend_config.kind() == kTritonGemmFusionKind ||
        backend_config.kind() == kCuDnnFusionKind ||
        backend_config.kind() == kCustomFusionKind) {
      return ShouldAssignConfigToGemmFusion(instruction);
    }
    // 3. Generic Triton-only fusions. These are expected to only be tuned by
    // the BlockLevelEmitterBackend.
    if (backend_config.kind() == kTritonFusionKind) {
      return ShouldAssignConfigToTritonFusion(
          enable_fusion_autotuner,
          enabled_backends.contains(autotuner::Backend::BLOCK_LEVEL_EMITTER),
          top_k_configs, backend_config.has_block_level_fusion_config());
    }
    // 4. Generic fusions.
    return ShouldAssignConfigToGenericFusion(enable_fusion_autotuner,
                                             enabled_backends, instruction);
  }
  return AutotuneDecision::Forbid(
      "Instruction is neither custom call nor fusion");
}

CacheMode GetCacheMode(DebugOptions::AutotuneCacheMode mode) {
  switch (mode) {
    case DebugOptions::AUTOTUNE_CACHE_MODE_READ:
      return CacheMode::kReadOnly;
    case DebugOptions::AUTOTUNE_CACHE_MODE_WRITE_ONLY:
      return CacheMode::kWriteOnly;
    case DebugOptions::AUTOTUNE_CACHE_MODE_UPDATE:
    case DebugOptions::AUTOTUNE_CACHE_MODE_UNSPECIFIED:
    default:
      return CacheMode::kReadWrite;
  }
}

std::unique_ptr<AutotunerCacheInterface> CreateAutotunerCache(
    const DebugOptions& debug_options,
    const Compiler::GpuTargetConfig& target_config,
    const std::vector<std::unique_ptr<CodegenBackend>>& backends) {
  // The autotune cache is process-wide and keyed without debug options, so it
  // may contain timing-based picks inserted by other (non-deterministic)
  // modules. Using them would make a deterministic compilation depend on what
  // else was compiled in the process first, so don't use any cache unless
  // xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops is
  // enabled.
  const bool use_cache_for_deterministic_ops =
      debug_options
          .xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops();
  if ((debug_options.xla_gpu_deterministic_ops() ||
       debug_options.xla_gpu_exclude_nondeterministic_ops()) &&
      !use_cache_for_deterministic_ops) {
    return nullptr;
  }

  // Prefer the new autotune cache fields, but fall back to their deprecated
  // xla_gpu_* counterparts so that values set by existing users still apply.
  std::string cache_dir =
      !debug_options.xla_autotune_cache_dir().empty()
          ? debug_options.xla_autotune_cache_dir()
          : debug_options.xla_gpu_per_fusion_autotune_cache_dir();
  DebugOptions::AutotuneCacheMode cache_mode =
      debug_options.xla_autotune_cache_mode() !=
              DebugOptions::AUTOTUNE_CACHE_MODE_UNSPECIFIED
          ? debug_options.xla_autotune_cache_mode()
          : debug_options.xla_gpu_experimental_autotune_cache_mode();

  if (!debug_options.xla_gpu_use_new_autotune_cache_format()) {
    return std::make_unique<LegacyCache>(std::move(cache_dir), cache_mode,
                                         target_config.device_description);
  }

  AutotuneCacheContext cache_ctx =
      AutotuneCacheContext::Create(target_config.device_description, backends);
  auto primary = std::make_unique<InMemoryStore>();
  std::unique_ptr<AutotuneCacheStore> secondary = nullptr;
  if (!cache_dir.empty()) {
    secondary = std::make_unique<DirectoryStore>(std::move(cache_dir),
                                                 GetCacheMode(cache_mode));
  }
  KeyMatchingMode matching_mode =
      debug_options.xla_autotune_cache_require_strict_codegen_match()
          ? KeyMatchingMode::kStrict
          : KeyMatchingMode::kLoose;
  return std::make_unique<TieredCache>(
      cache_ctx, matching_mode, std::move(primary), std::move(secondary));
}

}  // namespace

ConfigAssigner::Options GetConfigAssignerOptions(
    const DebugOptions& debug_options, bool is_deviceless) {
  ConfigAssigner::Options options;
  options.allow_autotuning =
      !debug_options.xla_gpu_deterministic_ops() &&
      !debug_options.xla_gpu_exclude_nondeterministic_ops() &&
      debug_options.xla_gpu_autotune_level() > 0 && !is_deviceless;

  // The flag covers GEMM tilings, so only the GEMM backends are listed to avoid
  // picking up estimates from other backends.
  if (debug_options.xla_gpu_experimental_cost_model_gemm_tiling_default() &&
      !debug_options.xla_gpu_exhaustive_tiling_search()) {
    options.backends_to_prefer_estimated_configs = {
        autotuner::Backend::TRITON,
        autotuner::Backend::CUBLASLT_FISSION,
        autotuner::Backend::HIPBLASLT_FISSION,
        autotuner::Backend::CUDNN_FISSION,
    };
  }

  // Like the other autotune cache fields, the new field takes precedence when
  // it is set, so that it can also override the deprecated one to false.
  options.expect_all_instructions_in_cache =
      debug_options.has_xla_fail_on_autotune_cache_miss()
          ? debug_options.xla_fail_on_autotune_cache_miss()
          : debug_options.xla_gpu_require_complete_aot_autotune_results();
  options.dump_hlos =
      debug_options.xla_gpu_dump_autotuned_gemm_fusions() ||
      debug_options.xla_dump_isolated_hlos_pre_and_post_config_assignment();
  options.use_new_cache_format =
      debug_options.xla_gpu_use_new_autotune_cache_format();
  options.compile_all_supported_configs =
      debug_options.xla_compile_all_supported_configs();
  options.force_config = debug_options.xla_force_config();

  return options;
}

CodegenOrchestrator::Options GetCodegenOrchestratorOptions(
    const DebugOptions& debug_options) {
  CodegenOrchestrator::Options options;
  if (!debug_options.xla_gpu_fail_ptx_compilation_on_register_spilling()) {
    options.allow_reg_spills_fn = [](const HloInstruction& instr,
                                     autotuner::Backend backend) {
      return static_cast<bool>(AllowRegSpillsForGpuInstruction(instr, backend));
    };
  }
  // xla_gpu_filter_kernels_spilling_registers_on_autotuning is true by default,
  // but some autotuner passes need to set it to false explicitly as there
  // aren't enough configs to guarantee that no config will spill. So we allow
  // allow_reg_spills to override the autotuner config unless this flag is
  // explicitly set to false.
  if (!debug_options
           .xla_gpu_filter_kernels_spilling_registers_on_autotuning()) {
    options.allow_reg_spills_fn = [](const HloInstruction&,
                                     autotuner::Backend) { return false; };
  }
  options.candidate_configs_file = debug_options.xla_candidate_configs_file();
  return options;
}

ProfileOptions GetProfileOptions(const DebugOptions& debug_options,
                                 bool is_buffer_check_supported) {
  ProfileOptions profile_options;
  bool check_buffers =
      is_buffer_check_supported && debug_options.xla_gpu_autotune_level() >= 4;
  if (check_buffers) {
    profile_options.redzone_padding_bytes =
        debug_options.xla_gpu_redzone_padding_bytes();
  } else {
    profile_options.redzone_padding_bytes = 0;
  }
  profile_options.should_init_buffers = check_buffers;
  // The cache flush buffer is only needed if candidates are profiled.
  profile_options.flush_caches =
      debug_options.xla_gpu_autotune_level() > 0 &&
      debug_options.xla_gpu_autotune_flush_l2_cache();
  profile_options.num_timed_runs =
      debug_options.xla_gpu_autotune_num_timed_runs();
  return profile_options;
}

Autotuner::Options GetAutotunerOptions(const DebugOptions& debug_options,
                                       bool is_buffer_check_supported) {
  Autotuner::Options autotuner_options;
  if (!debug_options.xla_gpu_cublas_fallback()) {
    autotuner_options.excluded_backends.push_back(
        autotuner::Backend::CUBLASLT_FISSION);
    autotuner_options.excluded_backends.push_back(
        autotuner::Backend::HIPBLASLT_FISSION);
  }
  autotuner_options.preferred_backend =
      debug_options.xla_autotuner_preferred_backend();
  autotuner_options.correctness_check_options.enable_correctness_check =
      is_buffer_check_supported && debug_options.xla_gpu_autotune_level() >= 4;
  autotuner_options.correctness_check_options.relative_tolerance =
      debug_options.xla_autotune_rtol();
  autotuner_options.correctness_check_options.crash_on_failure =
      debug_options.xla_gpu_crash_on_verification_failures();
  autotuner_options.dump_logs_to = debug_options.xla_dump_autotune_logs_to();
  autotuner_options.use_new_logging_format =
      debug_options.xla_gpu_use_new_autotune_cache_format();
  return autotuner_options;
}

InstructionFilterFn GetShouldAssignConfigToInstructionFn(
    const DebugOptions& debug_options,
    absl::Span<const autotuner::Backend> enabled_backends) {
  bool do_not_autotune_cublas =
      debug_options.xla_gpu_experimental_disable_binary_libraries();
  bool do_not_autotune_cudnn =
      debug_options.xla_gpu_experimental_disable_binary_libraries();

  bool enable_fusion_autotuner =
      debug_options.xla_gpu_autotune_level() != 0 &&
      !debug_options.xla_gpu_exclude_nondeterministic_ops() &&
      !debug_options.xla_gpu_deterministic_ops() &&
      debug_options.xla_gpu_experimental_enable_fusion_autotuner();
  int top_k_configs = debug_options.xla_gpu_fusion_autotune_top_k_configs();

  return [do_not_autotune_cublas, do_not_autotune_cudnn,
          enable_fusion_autotuner,
          enabled_backends = absl::flat_hash_set<autotuner::Backend>(
              enabled_backends.begin(), enabled_backends.end()),
          top_k_configs](const HloInstruction& instruction) -> bool {
    AutotuneDecision decision = ShouldAssignConfigToInstruction(
        do_not_autotune_cublas, do_not_autotune_cudnn, enable_fusion_autotuner,
        enabled_backends, top_k_configs, instruction);
    if (!decision) {
      VLOG(3) << "Not assigning configs to " << instruction.name() << ": "
              << decision.Explain();
    }
    return decision.IsAllowed();
  };
}

std::vector<autotuner::Backend> GetEnabledBackendTypes(
    const DebugOptions& debug_options,
    const se::GpuComputeCapability& gpu_version) {
  std::vector<autotuner::Backend> autotune_backends;
  for (const auto& backend : debug_options.xla_config_assigner_backends()) {
    autotune_backends.push_back(static_cast<autotuner::Backend>(backend));
  }
  // An empty list means all backends. It happens for DebugOptions that don't
  // start from DefaultDebugOptionsIgnoringFlags(), e.g. ones serialized before
  // it populated the list. Populate it like the defaults do, so that the
  // backends disabled below are removed.
  if (autotune_backends.empty()) {
    for (int i = 0; i < autotuner::Backend_descriptor()->value_count(); ++i) {
      const auto backend = static_cast<autotuner::Backend>(
          autotuner::Backend_descriptor()->value(i)->number());
      if (backend != autotuner::Backend::UNSPECIFIED_BACKEND) {
        autotune_backends.push_back(backend);
      }
    }
  }

  std::vector<autotuner::Backend> disabled_autotune_backends;
  if (debug_options.xla_gpu_experimental_disable_binary_libraries()) {
    disabled_autotune_backends.push_back(autotuner::Backend::CUBLASLT);
    disabled_autotune_backends.push_back(autotuner::Backend::CUDNN);
    disabled_autotune_backends.push_back(autotuner::Backend::CUDNN_FISSION);
    disabled_autotune_backends.push_back(autotuner::Backend::HIPBLASLT);
    disabled_autotune_backends.push_back(autotuner::Backend::MIOPEN);
    disabled_autotune_backends.push_back(autotuner::Backend::HIPBLASLT_FISSION);
  }

  if ((debug_options.xla_gpu_exclude_nondeterministic_ops() ||
       debug_options.xla_gpu_deterministic_ops()) &&
      debug_options.xla_gpu_experimental_deterministic_ops_triton() ==
          DebugOptions::DETERMINISTIC_OPS_TRITON_MODE_OFF) {
    disabled_autotune_backends.push_back(autotuner::Backend::TRITON);
  }

  if (!debug_options.xla_gpu_experimental_enable_tensor_ir()) {
    disabled_autotune_backends.push_back(autotuner::Backend::TENSOR_IR);
  }

  if (!EnsureTritonSupportsComputeCapability(gpu_version).ok()) {
    disabled_autotune_backends.push_back(autotuner::Backend::TRITON);
    disabled_autotune_backends.push_back(
        autotuner::Backend::BLOCK_LEVEL_EMITTER);
  }

  std::erase_if(autotune_backends, [&](autotuner::Backend backend) {
    return absl::c_linear_search(disabled_autotune_backends, backend);
  });
  return autotune_backends;
}

absl::StatusOr<std::vector<std::unique_ptr<CodegenBackend>>>
ConfigAssignerPass::CreateBackends(
    absl::Span<const autotuner::Backend> backend_types,
    se::StreamExecutor* stream_exec,
    se::DeviceAddressAllocator* device_allocator,
    const Compiler::GpuTargetConfig* target_config, const AliasInfo* alias_info,
    const DebugOptions& debug_options, mlir::MLIRContext* mlir_context,
    HloCostAnalysis::ShapeSizeFunction shape_size_fn, Compiler* compiler,
    se::PlatformId platform_id, tsl::thread::ThreadPool* thread_pool,
    MlirContextPool* absl_nonnull mlir_context_pool,
    SymbolicExprContextPool* absl_nonnull symbolic_expr_context_pool) {
  auto& registry = stream_executor::PlatformObjectRegistry::GetGlobalRegistry();
  ABSL_ASSIGN_OR_RETURN(const GetCodegenBackends::Type& get_codegen_backends,
                   registry.FindObject<GetCodegenBackends>(platform_id));
  std::vector<std::unique_ptr<CodegenBackend>> backends = get_codegen_backends(
      stream_exec, device_allocator, &debug_options, compiler, target_config,
      alias_info, mlir_context, shape_size_fn, backend_types, thread_pool,
      mlir_context_pool, symbolic_expr_context_pool);

  return backends;
}

absl::StatusOr<std::unique_ptr<ConfigAssignerPass>> ConfigAssignerPass::Create(
    ConfigAssignerPass::GetBackendsFn get_backends_fn,
    const DebugOptions& debug_options, se::StreamExecutor* stream_executor,
    tsl::thread::ThreadPool* thread_pool,
    const Compiler::GpuTargetConfig* target_config, const AliasInfo* alias_info,
    mlir::MLIRContext* mlir_context,
    HloCostAnalysis::ShapeSizeFunction shape_size_fn,
    se::DeviceAddressAllocator* allocator,
    MultiProcessKeyValueStore key_value_store) {
  std::unique_ptr<SymbolicExprContextPool> symbolic_expr_context_pool(
      new SymbolicExprContextPool(CreateSymbolicExprContextPool()));
  ABSL_ASSIGN_OR_RETURN(std::vector<std::unique_ptr<CodegenBackend>> backends,
                   get_backends_fn(symbolic_expr_context_pool.get()));

  std::vector<autotuner::Backend> enabled_backends;
  enabled_backends.reserve(backends.size());
  for (const std::unique_ptr<CodegenBackend>& backend : backends) {
    enabled_backends.push_back(backend->backend());
  }
  InstructionFilterFn should_assign_config_to =
      GetShouldAssignConfigToInstructionFn(debug_options, enabled_backends);

  bool is_deviceless = stream_executor == nullptr;
  ConfigAssigner::Options assigner_options =
      GetConfigAssignerOptions(debug_options, is_deviceless);
  assigner_options.default_backend_fn = GetDefaultBackend;
  CodegenOrchestrator::Options orchestrator_options =
      GetCodegenOrchestratorOptions(debug_options);
  // Null in deterministic mode unless
  // xla_gpu_experimental_use_autotune_cache_also_for_deterministic_ops is
  // enabled.
  std::unique_ptr<AutotunerCacheInterface> cache =
      CreateAutotunerCache(debug_options, *target_config, backends);

  ABSL_ASSIGN_OR_RETURN(
      auto orchestrator,
      CodegenOrchestrator::Create(std::move(backends), orchestrator_options));

  std::unique_ptr<Autotuner> autotuner = nullptr;
  if (!is_deviceless) {
    // TODO(intel-tf): Enable buffer checking for SYCL once
    // BufferComparatorKernel and RedzoneAllocatorKernel are registered for
    // SYCL platform.
    bool is_buffer_check_supported = stream_executor->GetPlatform()->id() !=
                                     stream_executor::sycl::kSyclPlatformId;
    std::unique_ptr<Profiler> profiler = GpuProfiler::Create(
        stream_executor,
        GetProfileOptions(debug_options, is_buffer_check_supported), allocator);
    Autotuner::Options autotuner_options =
        GetAutotunerOptions(debug_options, is_buffer_check_supported);
    autotuner_options.cache_context = AutotuneCacheContext::Create(
        target_config->device_description, orchestrator->codegen_backends());

    std::vector<std::unique_ptr<Profiler>> profilers;
    profilers.push_back(std::move(profiler));

    ABSL_ASSIGN_OR_RETURN(autotuner,
                     Autotuner::Create(*orchestrator, std::move(profilers),
                                       autotuner_options, thread_pool));
  }

  VLOG(1) << "ConfigAssigner options: " << assigner_options.ToString();

  ABSL_ASSIGN_OR_RETURN(auto config_assigner,
                   ConfigAssigner::Create(assigner_options, std::move(cache),
                                          std::move(orchestrator),
                                          std::move(autotuner), thread_pool));

  return absl::WrapUnique(new ConfigAssignerPass(
      debug_options, std::move(symbolic_expr_context_pool),
      std::move(config_assigner), std::move(should_assign_config_to),
      std::move(key_value_store), debug_options.xla_gpu_shard_autotuning()));
}

absl::StatusOr<bool> ConfigAssignerPass::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  XLA_SCOPED_LOGGING_TIMER("ConfigAssignerPass");
  VLOG(1) << "Running Config Assigner Pass";

  bool shard_autotuning =
      enable_sharding_ && key_value_store_.process_count > 1;
  if (shard_autotuning) {
    ABSL_RETURN_IF_ERROR(config_assigner_->AssignConfigs(
        module, should_assign_config_to_, key_value_store_));
  } else {
    ABSL_RETURN_IF_ERROR(
        config_assigner_->AssignConfigs(module, should_assign_config_to_));
  }
  VLOG(1) << "Config assigner cache stats: "
          << config_assigner_->GetCacheStats().ToString();
  return true;
}

}  // namespace gpu
}  // namespace xla
