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

#include "xla/backends/gpu/core/autotuner/block_level_emitter.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/codegen/triton/triton_build_config.h"
#include "xla/backends/gpu/codegen/triton/triton_version.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_indexing_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/core/autotuner/codegen_backend.h"
#include "xla/hlo/analysis/tiling/tiling_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/concurrency/executor.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla.pb.h"

namespace xla::gpu {

using ::xla::xtile::BlockLevelFusionConfig;

namespace {

// Returns the executor to evaluate tiling candidates on, or nullptr to evaluate
// them inline on the calling thread.
tsl::Executor* absl_nullable TilingSearchExecutor(
    tsl::thread::ThreadPool* absl_nullable thread_pool) {
  if (thread_pool == nullptr) {
    return nullptr;
  }
  // The callers below block on the result, so running them on a thread of the
  // pool they dispatch to would deadlock.
  CHECK_EQ(thread_pool->CurrentThreadId(), -1);
  return thread_pool->AsExecutor();
}

std::unique_ptr<BackendConfig> Pack(
    const BlockLevelFusionConfig& block_level_config) {
  auto config = std::make_unique<BackendConfig>();
  *config->mutable_block_level() = block_level_config;
  return config;
}

// Attempt to extract an existing BlockLevelFusionConfig from the instruction.
// Object nesting structure:
// HloInstruction
// └── GpuBackendConfig
//     └── FusionBackendConfig
//         └── BlockLevelFusionConfig
absl::StatusOr<std::optional<BlockLevelFusionConfig>> GetPreExistingConfig(
    const HloInstruction& instr) {
  if (!instr.has_backend_config()) {
    return std::nullopt;
  }
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_backend_config,
                   instr.backend_config<GpuBackendConfig>());
  if (gpu_backend_config.has_fusion_backend_config() &&
      gpu_backend_config.fusion_backend_config()
          .has_block_level_fusion_config()) {
    return gpu_backend_config.fusion_backend_config()
        .block_level_fusion_config();
  }
  return std::nullopt;
}

// Returns whether `instr` is already a generic Triton fusion.
bool IsTritonFusion(const HloInstruction& instr) {
  absl::StatusOr<GpuBackendConfig> gpu_backend_config =
      instr.backend_config<GpuBackendConfig>();
  return gpu_backend_config.ok() &&
         gpu_backend_config->fusion_backend_config().kind() ==
             kTritonFusionKind;
}

}  // namespace

absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
BlockLevelEmitterBackend::GetSupportedConfigs(const HloInstruction& instr) {
  if (!IsSupported(instr)) {
    return std::vector<std::unique_ptr<BackendConfig>>();
  }

  int32_t num_configs = instr.GetModule()
                            ->config()
                            .debug_options()
                            .xla_gpu_fusion_autotune_top_k_configs();

  ABSL_ASSIGN_OR_RETURN(std::optional<BlockLevelFusionConfig> pre_existing_config,
                   GetPreExistingConfig(instr));
  // A pre-existing config is the only candidate unless exploring more than one
  // config was requested. Then the candidates are the cost model's top-k
  // configs, whose top-1 normally is the pre-existing config.
  if (pre_existing_config.has_value() && num_configs == 1) {
    std::vector<std::unique_ptr<BackendConfig>> configs;
    configs.push_back(Pack(pre_existing_config.value()));
    return configs;
  }
  auto fusion_adaptor =
      HloFusionAdaptor::ForInstruction(Cast<HloFusionInstruction>(&instr));

  ABSL_ASSIGN_OR_RETURN(
      TopKTiledRunTimeDataOrError tiled_runtime_data,
      indexing_performance_model_
          .TryFindTopKBestTilingsForFusionAsync(
              *fusion_adaptor, num_configs, TilingSearchExecutor(thread_pool_))
          .Await());

  std::vector<std::unique_ptr<BackendConfig>> configs;
  if (const auto* tiled_runtime_data_list =
          std::get_if<absl::InlinedVector<TiledRunTimeData, 4>>(
              &tiled_runtime_data)) {
    configs.reserve(tiled_runtime_data_list->size());
    for (const TiledRunTimeData& tiling : *tiled_runtime_data_list) {
      configs.push_back(
          Pack(tiling.block_level_parameters.ToBlockLevelFusionConfig()));
    }
  }
  // If not empty, `configs` usually includes the pre-existing config, unless it
  // didn't come from the cost model (e.g. hand-written).
  if (configs.empty() && pre_existing_config.has_value()) {
    configs.push_back(Pack(*pre_existing_config));
  }
  return configs;
}

absl::StatusOr<std::vector<std::optional<absl::Duration>>>
BlockLevelEmitterBackend::EstimateConfigs(
    const HloInstruction& instr,
    absl::Span<const BackendConfig* const> configs) {
  if (!IsSupported(instr)) {
    return absl::InvalidArgumentError(
        "BlockLevelEmitterBackend does not support this instruction.");
  }

  const HloFusionInstruction* fusion = Cast<HloFusionInstruction>(&instr);
  std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
      HloFusionAdaptor::ForInstruction(fusion);
  std::vector<std::optional<absl::Duration>> results;
  results.reserve(configs.size());
  for (const BackendConfig* config : configs) {
    if (!config->has_block_level()) {
      return absl::InvalidArgumentError(
          "Expected BlockLevelFusionConfig for BlockLevelEmitterBackend.");
    }
    absl::StatusOr<xla::xtile::BlockLevelParameters> params =
        xla::xtile::ParseAndVerifyBlockLevelParameters(
            *fusion->fused_instructions_computation(), config->block_level());
    if (!params.ok() || params->num_warps <= 0 ||
        (!params->tiling.has_value() && params->output_tile_sizes.empty())) {
      results.push_back(std::nullopt);
      continue;
    }
    absl::StatusOr<EstimateRunTimeData> runtime_data =
        indexing_performance_model_.EstimateRunTimeForTiledFusion(
            *fusion_adaptor, *params);
    if (runtime_data.ok()) {
      results.push_back(runtime_data->exec_time);
    } else {
      results.push_back(std::nullopt);
    }
  }
  return results;
}

absl::StatusOr<BlockLevelFusionConfig>
BlockLevelEmitterBackend::GetCostModelConfig(const HloInstruction& instr) {
  auto fusion_adaptor =
      HloFusionAdaptor::ForInstruction(Cast<HloFusionInstruction>(&instr));

  ABSL_ASSIGN_OR_RETURN(TiledRunTimeDataOrError tiled_runtime_data_or_error,
                   indexing_performance_model_
                       .TryFindBestTilingForFusionAsync(
                           *fusion_adaptor, TilingSearchExecutor(thread_pool_))
                       .Await());

  if (const auto* fusion_decision =
          std::get_if<FusionDecision>(&tiled_runtime_data_or_error)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Can't rewrite fusion ", instr.ToString(),
        " because tiling search failed: ", fusion_decision->Explain()));
  }
  TiledRunTimeData tiled_runtime_data =
      std::get<TiledRunTimeData>(std::move(tiled_runtime_data_or_error));

  return tiled_runtime_data.block_level_parameters.ToBlockLevelFusionConfig();
}

absl::StatusOr<std::unique_ptr<BackendConfig>>
BlockLevelEmitterBackend::GetDefaultConfig(const HloInstruction& instr) {
  if (!IsSupported(instr)) {
    return absl::InvalidArgumentError(
        absl::StrCat("BlockLevelEmitterBackend: unsupported instruction: ",
                     instr.ToString()));
  }
  ABSL_ASSIGN_OR_RETURN(std::optional<BlockLevelFusionConfig> pre_existing_config,
                   GetPreExistingConfig(instr));
  if (pre_existing_config.has_value()) {
    return Pack(pre_existing_config.value());
  }

  // No explicit config found - create one from the cost model if possible.
  ABSL_ASSIGN_OR_RETURN(BlockLevelFusionConfig config, GetCostModelConfig(instr));
  return Pack(config);
}

absl::Status BlockLevelEmitterBackend::ApplyConfig(
    HloInstruction& instr, const BackendConfig& config) {
  // Object nesting structure:
  // HloInstruction
  // └── GpuBackendConfig
  //     └── FusionBackendConfig
  //         └── BlockLevelFusionConfig
  // Ensure the provided config is of type BlockLevelFusionConfig.
  if (!config.has_block_level()) {
    return absl::InvalidArgumentError("Expected BlockLevelFusionConfig.");
  }
  BlockLevelFusionConfig block_level_fusion_config = config.block_level();
  // Extract the current GPU backend config from the instruction.
  // This contains the nested FusionBackendConfig we want to modify.
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_backend_config,
                   instr.backend_config<GpuBackendConfig>());
  FusionBackendConfig& backend_config =
      *gpu_backend_config.mutable_fusion_backend_config();
  backend_config.set_kind(kTritonFusionKind);
  // Overwrite the block-level fusion config with the new one provided.
  *backend_config.mutable_block_level_fusion_config() =
      block_level_fusion_config;
  // Re-attach the modified GPU config back to the instruction.
  ABSL_RETURN_IF_ERROR(instr.set_backend_config(std::move(gpu_backend_config)));
  instr.set_fusion_kind(HloInstruction::FusionKind::kCustom);
  return absl::OkStatus();
}

bool BlockLevelEmitterBackend::IsSupported(const HloInstruction& instr) {
  if (!IsTritonEnabledInBuild()) {
    return false;
  }
  if (instr.opcode() != HloOpcode::kFusion) {
    return false;
  }
  const HloFusionInstruction* fusion = Cast<HloFusionInstruction>(&instr);
  if (absl::c_any_of(fusion->fused_instructions_computation()->instructions(),
                     HloPredicateIsOp<HloOpcode::kDot, HloOpcode::kScaledDot,
                                      HloOpcode::kRaggedDot>)) {
    // If a dot fusion can be handled by Triton, GemmRewriter would have already
    // taken care of it. Ragged-dot XTile fusions are tuned by TritonBackend.
    return false;
  }
  // The same-shape multi-output fusion flag sends these fusions to the
  // block-level emitter, so it must support them.
  const bool is_enabled_same_shape_multi_output_fusion =
      instr.GetModule()
          ->config()
          .debug_options()
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion() &&
      IsSameShapeMultiOutputFusion(*fusion, Shape::Equal().IgnoreElementType());
  if (!xla_gpu_experimental_all_fusions_with_triton_ &&
      !is_enabled_same_shape_multi_output_fusion && !IsTritonFusion(instr) &&
      !absl::c_any_of(
          fusion->fused_instructions_computation()->instructions(),
          HloPredicateIsOp<HloOpcode::kReduce, HloOpcode::kTranspose,
                           HloOpcode::kConcatenate, HloOpcode::kScan>)) {
    return false;
  }
  const HloComputation* fusion_computation =
      fusion->fused_instructions_computation();
  return IsTritonSupportedComputation(
             *fusion_computation,
             target_config().device_description.gpu_compute_capability())
      .IsAllowed();
}

std::string BlockLevelEmitterBackend::version() const {
  return absl::StrCat(
      GetTritonVersion(), ":same_shape_mof=",
      debug_options()
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion());
}

}  // namespace xla::gpu
