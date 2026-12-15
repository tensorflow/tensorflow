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

#include "xla/backends/gpu/core/autotuner/fission_backend.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/backends/core/mlir_context_pool.h"
#include "xla/backends/gpu/core/autotuner/gpu_codegen_backend.h"
#include "xla/backends/gpu/core/autotuner/gpu_default_backend_policy.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/combined_gpu_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/fusion_analysis_cache.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_indexing_performance_model.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_performance_model_base.h"
#include "xla/backends/gpu/hlo/transforms/fusion/fusion_wrapper.h"
#include "xla/backends/gpu/hlo/transforms/fusion/priority_fusion.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_clone_context.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/primitive_util.h"
#include "xla/service/compiler.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tools/hlo_decomposer.h"
#include "xla/xla.pb.h"

namespace xla {

namespace gpu {

namespace {

// Replaces the fusion instruction with the instructions from the fissioned
// computation.
absl::Status InlineFissionedComputation(HloInstruction* fusion_instr,
                                        HloComputation* fissioned_computation) {
  if (fusion_instr->opcode() != HloOpcode::kFusion) {
    return absl::InvalidArgumentError("Not a fusion instruction.");
  }
  HloModule* original_module = fusion_instr->GetModule();
  HloCloneContext clone_context(original_module);
  absl::flat_hash_map<const HloInstruction*, HloInstruction*>
      cloned_instructions;
  HloComputation* parent_computation = fusion_instr->parent();

  for (HloInstruction* instruction_to_clone :
       fissioned_computation->MakeInstructionPostOrder()) {
    if (instruction_to_clone->opcode() == HloOpcode::kParameter) {
      cloned_instructions[instruction_to_clone] = fusion_instr->mutable_operand(
          instruction_to_clone->parameter_number());
      continue;
    }

    std::vector<HloInstruction*> new_operands;
    for (const HloInstruction* operand : instruction_to_clone->operands()) {
      new_operands.push_back(cloned_instructions.at(operand));
    }
    HloInstruction* new_instruction = parent_computation->AddInstruction(
        instruction_to_clone->CloneWithNewOperands(
            instruction_to_clone->shape(), new_operands, &clone_context));
    cloned_instructions[instruction_to_clone] = new_instruction;
  }
  HloInstruction* new_root =
      cloned_instructions.at(fissioned_computation->root_instruction());
  ABSL_ASSIGN_OR_RETURN(bool replaced,
                   parent_computation->ReplaceInstruction(
                       fusion_instr, new_root, /*preserve_sharding=*/false,
                       /*relay_control_dependency=*/true));
  TF_RET_CHECK(replaced) << "Failed to inline fissioned computation for "
                         << fusion_instr->name();
  return absl::OkStatus();
}

// Removes identity reduce-precision instructions left inside fusions formed
// before SimplifyFPConversions. Triton and native emitters lower these as
// no-ops, whereas fission would otherwise materialize standalone kernels.
absl::Status RemoveNoOpReducePrecision(HloComputation* computation) {
  for (HloInstruction* instr : computation->MakeInstructionPostOrder()) {
    if (instr->opcode() != HloOpcode::kReducePrecision ||
        instr->HasControlDependencies()) {
      continue;
    }
    const auto* reduce_precision = Cast<HloReducePrecisionInstruction>(instr);
    HloInstruction* operand = instr->mutable_operand(0);
    if (!ShapeUtil::Equal(reduce_precision->shape(), operand->shape())) {
      continue;
    }
    if (primitive_util::HasFloatingPointPrecision(
            operand->shape().element_type(), reduce_precision->exponent_bits(),
            reduce_precision->mantissa_bits())) {
      ABSL_RETURN_IF_ERROR(computation->ReplaceInstruction(instr, operand));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<FissionBackend::FissionedModuleWithInstrs>
FissionBackend::GetFissionedModuleWithSupportedInstrs(
    const HloInstruction& instr) {
  if (!IsSupported(instr)) {
    VLOG(3) << "Instruction not supported by " << name() << ": "
            << instr.ToString();
    return FissionedModuleWithInstrs{};
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> hlo_module,
                   GetFissionedAndRewrittenModule(instr));
  absl::StatusOr<std::vector<HloInstruction*>> supported_instrs =
      FindSupportedInstructions(hlo_module.get());
  if (supported_instrs.status().code() == absl::StatusCode::kNotFound) {
    VLOG(3) << "No supported instructions found by " << name() << ": "
            << instr.ToString();
    return FissionedModuleWithInstrs{};
  }
  ABSL_RETURN_IF_ERROR(supported_instrs.status());
  return FissionedModuleWithInstrs{std::move(hlo_module),
                                   std::move(*supported_instrs)};
}

absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
FissionBackend::GetSupportedConfigs(const HloInstruction& instr) {
  ABSL_ASSIGN_OR_RETURN(FissionedModuleWithInstrs fissioned_instrs,
                   GetFissionedModuleWithSupportedInstrs(instr));
  if (fissioned_instrs.instructions.empty()) {
    return std::vector<std::unique_ptr<BackendConfig>>();
  }
  return codegen_backend_->GetSupportedConfigs(
      *fissioned_instrs.instructions[0]);
}

absl::StatusOr<std::vector<std::optional<absl::Duration>>>
FissionBackend::EstimateConfigs(
    const HloInstruction& instr,
    absl::Span<const BackendConfig* absl_nonnull const> configs) {
  ABSL_ASSIGN_OR_RETURN(FissionedModuleWithInstrs fissioned_instrs,
                   GetFissionedModuleWithSupportedInstrs(instr));
  if (fissioned_instrs.instructions.empty()) {
    return absl::InvalidArgumentError(
        "FissionBackend does not support this instruction.");
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::optional<absl::Duration>> underlying_estimates,
      codegen_backend_->EstimateConfigs(*fissioned_instrs.instructions[0],
                                        configs));
  // It does not make sense to estimate prologue and epilogue without
  // estimates from the underlying backend.
  if (!absl::c_any_of(underlying_estimates,
                      [](const std::optional<absl::Duration>& est) {
                        return est.has_value() && *est > absl::ZeroDuration();
                      })) {
    return underlying_estimates;
  }

  ABSL_ASSIGN_OR_RETURN(
      absl::Duration prologue_epilogue_est,
      EstimateFissionPrologueEpilogue(std::move(fissioned_instrs.module)));
  VLOG(5) << "Prologue and epilogue estimates with overheads: "
          << absl::ToDoubleMicroseconds(prologue_epilogue_est);

  const size_t num_fissioned_instructions =
      fissioned_instrs.instructions.size();
  for (std::optional<absl::Duration>& est : underlying_estimates) {
    if (est.has_value() && *est > absl::ZeroDuration()) {
      // We assume that fissioned instructions take the same time since they
      // have the same config.
      est = num_fissioned_instructions *
                (*est + GpuPerformanceModelBase::kKernelLaunchOverhead) +
            prologue_epilogue_est;
    }
  }
  return underlying_estimates;
}

absl::StatusOr<std::unique_ptr<BackendConfig>> FissionBackend::GetDefaultConfig(
    const HloInstruction& instr) {
  // Even if the underlying backend supports default config, it may not work
  // for fission.
  return absl::UnimplementedError(
      "FissionBackend does not support a default config.");
}

absl::Status FissionBackend::RunPriorityFusion(HloModule* module) const {
  ABSL_ASSIGN_OR_RETURN(MlirContextPool::BorrowedObject mlir_context,
                   mlir_context_pool_->GetOrCreate());
  HloCostAnalysis::Options priority_fusion_options;
  priority_fusion_options.count_multiple_input_accesses = true;
  PriorityFusion priority_fusion(
      /*thread_pool=*/nullptr, target_config().device_description, alias_info_,
      priority_fusion_options, mlir_context->get());
  return priority_fusion.Run(module).status();
}

absl::StatusOr<std::unique_ptr<HloModule>> FissionBackend::RunHloPasses(
    std::unique_ptr<HloModule> hlo_module,
    const Compiler::CompileOptions& options) {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<HloModule> module,
      codegen_backend_->RunHloPasses(std::move(hlo_module), options));

  ABSL_RETURN_IF_ERROR(RunPriorityFusion(module.get()));
  return module;
}

absl::Status FissionBackend::ApplyConfig(HloInstruction& instr,
                                         const BackendConfig& config) {
  if (!IsSupported(instr)) {
    return absl::InvalidArgumentError(
        "FissionBackend does not support this instruction.");
  }
  HloModule* module = instr.GetModule();
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> hlo_module,
                   GetFissionedAndRewrittenModule(instr));
  ABSL_ASSIGN_OR_RETURN(std::vector<HloInstruction*> supported_instrs,
                   FindSupportedInstructions(hlo_module.get()));

  for (size_t i = 1; i < supported_instrs.size(); ++i) {
    const HloInstruction* supported_instr = supported_instrs[i];
    if (supported_instr->opcode() != supported_instrs[0]->opcode()) {
      return absl::InternalError(absl::StrCat(
          "FissionBackend expected isomorphic supported instructions, but "
          "found different opcodes: ",
          HloOpcodeString(supported_instrs[0]->opcode()), " vs ",
          HloOpcodeString(supported_instr->opcode())));
    }
    if (!ShapeUtil::Compatible(supported_instr->shape(),
                               supported_instrs[0]->shape())) {
      return absl::InternalError(
          "FissionBackend expected isomorphic supported instructions with "
          "compatible shapes, but found incompatible shapes.");
    }
  }
  for (HloInstruction* supported_instr : supported_instrs) {
    ABSL_RETURN_IF_ERROR(codegen_backend_->ApplyConfig(*supported_instr, config));
  }

  // Given that the autotuner runs post fusion, we have to run priority fusion
  // again to fuse the epilogue and prologues.
  ABSL_RETURN_IF_ERROR(RunPriorityFusion(hlo_module.get()));

  ABSL_RETURN_IF_ERROR(
      InlineFissionedComputation(&instr, hlo_module->entry_computation()));
  return module->RemoveUnusedComputations();
}

absl::StatusOr<absl::Duration> FissionBackend::EstimateFissionPrologueEpilogue(
    std::unique_ptr<HloModule> fissioned_and_rewritten_module) const {
  ABSL_RETURN_IF_ERROR(RunPriorityFusion(fissioned_and_rewritten_module.get()));

  const stream_executor::DeviceDescription& device_info =
      target_config().device_description;

  // Wrap leftover instructions into fusions so that we can estimate them.
  FusionWrapper fusion_wrapper(device_info);
  ABSL_RETURN_IF_ERROR(
      fusion_wrapper.Run(fissioned_and_rewritten_module.get()).status());

  HloCostAnalysis::Options cost_analysis_options;
  cost_analysis_options.count_multiple_input_accesses = true;

  GpuHloCostAnalysis cost_analysis(cost_analysis_options, device_info);
  ABSL_RETURN_IF_ERROR(fissioned_and_rewritten_module->entry_computation()->Accept(
      &cost_analysis));

  ABSL_ASSIGN_OR_RETURN(MlirContextPool::BorrowedObject mlir_context,
                   mlir_context_pool_->GetOrCreate());

  HloFusionAnalysisCache fusion_analysis_cache{device_info};
  CombinedGpuPerformanceModel performance_model{
      device_info, fusion_analysis_cache, **mlir_context,
      HloCostAnalysis::DefaultShapeSize,
      /*enable_same_shape_multi_output_fusion=*/
      debug_options()
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion(),
      mlir_context_pool_};

  absl::Duration total_exec_time = absl::ZeroDuration();

  VLOG(10) << "Estimating module "
           << fissioned_and_rewritten_module->ToString();

  for (const HloInstruction* instr :
       fissioned_and_rewritten_module->entry_computation()
           ->MakeInstructionPostOrder()) {
    // Accumulate runtime of prologue and epilogue fusions. The fissioned
    // instructions are assumed not to be a kFusion.
    if (instr->opcode() != HloOpcode::kFusion) {
      VLOG(10) << "Skipping (not a fusion): " << instr->ToShortString();
      continue;
    }
    // Fusions assigned to the block-level emitter by GetDefaultBackend are
    // estimated with the tiled model; other fusions are estimated with
    // EstimateRunTimeForInstruction.
    std::optional<absl::Duration> exec_time;
    if (GetDefaultBackend(*instr) == autotuner::Backend::BLOCK_LEVEL_EMITTER) {
      std::unique_ptr<HloFusionAdaptor> fusion_adaptor =
          HloFusionAdaptor::ForInstruction(instr);
      ABSL_ASSIGN_OR_RETURN(
          TiledRunTimeDataOrError tiled_data,
          performance_model.TryFindBestTilingForFusionAsync(*fusion_adaptor)
              .Await());
      if (const auto* tiled = std::get_if<TiledRunTimeData>(&tiled_data)) {
        exec_time = tiled->runtime_data.exec_time;
      }
    }
    if (!exec_time.has_value()) {
      ABSL_ASSIGN_OR_RETURN(EstimateRunTimeData runtime_data,
                       performance_model.EstimateRunTimeForInstruction(
                           instr, &cost_analysis));
      exec_time = runtime_data.exec_time;
    }
    VLOG(10) << instr->ToShortString() << " estimate: " << *exec_time;
    total_exec_time +=
        *exec_time + GpuPerformanceModelBase::kKernelLaunchOverhead;
  }

  return total_exec_time;
}

bool FissionBackend::IsSupported(const HloInstruction& instr) {
  if (instr.opcode() != HloOpcode::kFusion) {
    return false;
  }
  if (hlo_query::ContainsInstrWithOpcode(instr.fused_instructions_computation(),
                                         {HloOpcode::kScaledDot})) {
    // The scale operands of a cuDNN scaled dot fusion are already padded and
    // swizzled, so its computation is not a plain kScaledDot to rewrite.
    return !IsCudnnFusion(instr);
  }
  // cuDNN fission only rewrites scaled dots.
  return codegen_backend_->backend() != autotuner::Backend::CUDNN;
}

absl::StatusOr<std::unique_ptr<HloModule>>
FissionBackend::GetFissionedAndRewrittenModule(
    const HloInstruction& fusion_instr) const {
  const auto* fusion = Cast<HloFusionInstruction>(&fusion_instr);
  std::unique_ptr<HloModule> hlo_module =
      ExtractComputationIntoNewModule(*fusion->called_computation());
  // ExtractComputationIntoNewModule creates a new HloModule with a default
  // HloModuleConfig, whose DebugOptions are initialized to
  // DefaultDebugOptionsIgnoringFlags() — not the user's values. Propagate the
  // user-defined debug options before running any passes so that the rewriter
  // pipeline (e.g. GemmRewriter reads xla_gpu_gemm_rewrite_size_threshold) and
  // any subsequent PriorityFusion run observe the correct flag values.
  DebugOptions options = debug_options();
  AdjustDebugOptionsForAutotuning(options);
  hlo_module->mutable_config().set_debug_options(options);
  ABSL_RETURN_IF_ERROR(RemoveNoOpReducePrecision(hlo_module->entry_computation()));
  ABSL_RETURN_IF_ERROR(rewriter_pipeline_->Run(hlo_module.get()).status());
  return hlo_module;
}

absl::StatusOr<std::vector<HloInstruction*>>
FissionBackend::FindSupportedInstructions(const HloModule* module) const {
  std::vector<HloInstruction*> supported_instructions;
  for (HloComputation* computation : module->computations()) {
    for (HloInstruction* instruction : computation->instructions()) {
      if (codegen_backend_->IsSupported(*instruction)) {
        supported_instructions.push_back(instruction);
      }
    }
  }
  if (supported_instructions.empty()) {
    return absl::NotFoundError("No supported instructions found.");
  }
  return supported_instructions;
}

}  // namespace gpu

}  // namespace xla
