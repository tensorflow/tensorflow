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

#include "xla/tools/gpu_cost_model_eval/get_backend_estimates.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/autotune_cache.pb.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/gpu_compiler.h"
#include "xla/backends/gpu/hlo/transforms/config_assigner_pass.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/core/autotuner/autotune_fingerprint.h"
#include "xla/core/autotuner/autotuning.pb.h"
#include "xla/core/autotuner/backend_config.pb.h"
#include "xla/core/autotuner/backends.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/compiler.h"
#include "xla/service/platform_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/platform.h"
#include "xla/tools/gpu_cost_model_eval/config_estimates.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/util/proto/proto_utils.h"
#include "xla/xla.pb.h"
#include "tsl/platform/protobuf.h"

namespace xla::gpu {
namespace {

using FingerprintToProfileMap =
    absl::btree_map<absl::string_view,
                    const autotuner::InstructionRawConfigProfiles*>;
using CodegenBackendMap =
    absl::flat_hash_map<autotuner::Backend, std::unique_ptr<CodegenBackend>>;

struct BackendContext {
  std::unique_ptr<Compiler> compiler;
  std::unique_ptr<AliasInfo> alias_info;
  std::unique_ptr<mlir::MLIRContext> mlir_context;
  std::unique_ptr<MlirContextPool> mlir_context_pool;
  std::unique_ptr<SymbolicExprContextPool> symbolic_expr_context_pool;
  // Destroyed first before the resources referenced by backends above.
  CodegenBackendMap backend_by_id;
};

absl::flat_hash_map<std::string, const HloInstruction*>
FindMatchingInstructions(
    const HloModule& module,
    const FingerprintToProfileMap& profiles_by_fingerprint) {
  absl::flat_hash_map<std::string, const HloInstruction*> instr_by_fingerprint;
  for (const HloComputation* computation : module.computations()) {
    if (computation->IsFusionComputation()) {
      continue;
    }
    for (const HloInstruction* instr : computation->instructions()) {
      std::string fp = AutotuneFingerprintToString(GetHloFingerprint(*instr));
      if (profiles_by_fingerprint.contains(fp)) {
        instr_by_fingerprint.try_emplace(std::move(fp), instr);
      }
    }
  }
  return instr_by_fingerprint;
}

absl::StatusOr<BackendContext> CreateDevicelessBackends(
    const GpuTargetConfig& target_config, const DebugOptions& debug_options) {
  ABSL_ASSIGN_OR_RETURN(std::string gpu_platform_name,
                   PlatformUtil::CanonicalPlatformName("gpu"));
  ABSL_ASSIGN_OR_RETURN(
      std::string target_platform_name,
      PlatformUtil::CanonicalPlatformName(target_config.platform_name));
  if (target_platform_name != gpu_platform_name) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Expected GPU target config for platform ", gpu_platform_name,
        ", got: ", target_config.platform_name));
  }

  BackendContext result;
  ABSL_ASSIGN_OR_RETURN(se::Platform * platform,
                   PlatformUtil::GetPlatform(gpu_platform_name));
  ABSL_ASSIGN_OR_RETURN(result.compiler, Compiler::GetForPlatform(platform->id()));
  result.alias_info = absl::down_cast<GpuCompiler*>(result.compiler.get())
                          ->GetAliasInfo(target_config.device_description);
  result.mlir_context = CreateMlirContext();
  result.mlir_context_pool =
      std::make_unique<MlirContextPool>(CreateMlirContext);
  result.symbolic_expr_context_pool.reset(
      new SymbolicExprContextPool(CreateSymbolicExprContextPool()));
  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::unique_ptr<CodegenBackend>> backends,
      ConfigAssignerPass::CreateBackends(
          /*backend_types=*/{}, /*stream_exec=*/nullptr,
          /*device_allocator=*/nullptr, &target_config, result.alias_info.get(),
          debug_options, result.mlir_context.get(),
          result.compiler->ShapeSizeBytesFunction(), result.compiler.get(),
          result.compiler->PlatformId(), /*thread_pool=*/nullptr,
          result.mlir_context_pool.get(),
          result.symbolic_expr_context_pool.get()));
  for (std::unique_ptr<CodegenBackend>& backend : backends) {
    result.backend_by_id.try_emplace(backend->backend(), std::move(backend));
  }
  return result;
}

absl::StatusOr<std::optional<BackendEstimates>> EstimateBackendConfigs(
    const HloInstruction& instr, CodegenBackend& backend,
    absl::Span<const BackendConfig* const> configs) {
  absl::StatusOr<std::vector<std::optional<absl::Duration>>> estimates =
      backend.EstimateConfigs(instr, configs);
  if (absl::IsUnimplemented(estimates.status())) {
    VLOG(1) << "Skipping backend " << autotuner::Backend_Name(backend.backend())
            << " without estimation support for " << instr.name() << ": "
            << estimates.status();
    return std::nullopt;
  }

  BackendEstimates backend_est;
  backend_est.set_backend(backend.backend());
  if (!estimates.ok()) {
    VLOG(1) << "EstimateConfigs failed for backend "
            << autotuner::Backend_Name(backend.backend()) << " on "
            << instr.name() << ": " << estimates.status();
    for (const BackendConfig* config : configs) {
      ConfigEstimate* out = backend_est.add_configs();
      *out->mutable_config() = *config;
      out->set_error_status(ConfigEstimate::ERROR_STATUS_FAILED);
    }
    return backend_est;
  }

  TF_RET_CHECK(estimates->size() == configs.size());
  for (size_t i = 0; i < configs.size(); ++i) {
    ConfigEstimate* out = backend_est.add_configs();
    *out->mutable_config() = *configs[i];
    const std::optional<absl::Duration>& estimate = (*estimates)[i];
    if (!estimate.has_value()) {
      out->set_error_status(ConfigEstimate::ERROR_STATUS_UNSUPPORTED);
    } else if (*estimate == absl::InfiniteDuration()) {
      out->set_error_status(ConfigEstimate::ERROR_STATUS_INFINITE);
    } else {
      *out->mutable_run_time() = tsl::proto_utils::ToDurationProto(*estimate);
    }
  }
  return backend_est;
}

absl::StatusOr<std::optional<InstructionEstimates>> EstimateInstruction(
    absl::string_view fp, const HloInstruction& instr,
    const autotuner::InstructionRawConfigProfiles& record,
    const CodegenBackendMap& backends_by_id) {
  absl::btree_map<autotuner::Backend, std::vector<const BackendConfig*>>
      configs_by_backend;
  for (const autotuner::ConfigProfile& profile : record.config_profiles()) {
    configs_by_backend[profile.config().backend()].push_back(
        &profile.config().backend_config());
  }

  InstructionEstimates instr_est;
  for (const auto& [backend_id, configs] : configs_by_backend) {
    auto backend_it = backends_by_id.find(backend_id);
    if (backend_it == backends_by_id.end()) {
      VLOG(1) << "Skipping unsupported backend "
              << autotuner::Backend_Name(backend_id) << " for " << instr.name();
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(
        std::optional<BackendEstimates> backend_est,
        EstimateBackendConfigs(instr, *backend_it->second, configs));
    if (backend_est.has_value()) {
      *instr_est.add_backends() = std::move(*backend_est);
    }
  }
  if (instr_est.backends().empty()) {
    return std::nullopt;
  }
  instr_est.set_hlo_fingerprint(fp);
  instr_est.set_instruction_name(instr.name());
  return instr_est;
}

}  // namespace

absl::StatusOr<autotuner::AllRawConfigProfiles> LoadAutotuneProfiles(
    absl::string_view autotune_log_path) {
  std::string log_content;
  ABSL_RETURN_IF_ERROR(tsl::ReadFileToString(
      tsl::Env::Default(), std::string(autotune_log_path), &log_content));

  autotuner::AllRawConfigProfiles profiles;
  // Use MergeFromString because the autotuner appends multiple
  // AllRawConfigProfiles messages to the same textproto log file.
  if (!tsl::protobuf::TextFormat::MergeFromString(log_content, &profiles)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Failed to parse autotuner log file: ", autotune_log_path));
  }
  return profiles;
}

absl::StatusOr<ConfigEstimates> GetBackendEstimates(
    const HloModule& module, const autotuner::AllRawConfigProfiles& profiles,
    const GpuTargetConfig& target_config, const DebugOptions& debug_options) {
  if (profiles.instruction_profiles().empty()) {
    return ConfigEstimates();
  }

  FingerprintToProfileMap profiles_by_fingerprint;
  for (const autotuner::InstructionRawConfigProfiles& instr_profiles :
       profiles.instruction_profiles()) {
    profiles_by_fingerprint[instr_profiles.hlo_fingerprint()] = &instr_profiles;
  }

  absl::flat_hash_map<std::string, const HloInstruction*> instr_by_fingerprint =
      FindMatchingInstructions(module, profiles_by_fingerprint);
  if (instr_by_fingerprint.empty()) {
    return ConfigEstimates();
  }

  ABSL_ASSIGN_OR_RETURN(BackendContext backends,
                   CreateDevicelessBackends(target_config, debug_options));

  ConfigEstimates result;
  for (const auto& [fp, instr_profiles] : profiles_by_fingerprint) {
    auto instr_it = instr_by_fingerprint.find(fp);
    if (instr_it == instr_by_fingerprint.end()) {
      VLOG(1) << "No matching instruction in " << module.name()
              << " for fingerprint " << fp;
      continue;
    }

    ABSL_ASSIGN_OR_RETURN(std::optional<InstructionEstimates> instr_est,
                     EstimateInstruction(fp, *instr_it->second, *instr_profiles,
                                         backends.backend_by_id));
    if (instr_est.has_value()) {
      *result.add_instructions() = std::move(*instr_est);
    }
  }
  return result;
}

}  // namespace xla::gpu
