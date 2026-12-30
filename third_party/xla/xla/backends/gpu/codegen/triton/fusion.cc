/* Copyright 2024 The OpenXLA Authors.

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
#include "xla/backends/gpu/codegen/triton/fusion.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Casting.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LLVM.h"
#include "xla/backends/gpu/codegen/fusion_emitter.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/codegen/kernel_compiler.h"
#include "xla/backends/gpu/codegen/kernels/custom_kernel.h"
#include "xla/backends/gpu/codegen/kernels/ptx_custom_kernel.h"
#include "xla/backends/gpu/codegen/pdl_utils.h"
#include "xla/backends/gpu/codegen/triton/collective_emitter.h"
#include "xla/backends/gpu/codegen/triton/triton_kernel_source.h"
#include "xla/backends/gpu/codegen/triton/xtile_compiler.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/runtime/collective_kernel_thunk.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"
#include "xla/backends/gpu/thunk_emitter/thunk_emitter_context.h"
#include "xla/codegen/emitters/computation_fingerprint.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/hlo_fusion_utils.h"
#include "xla/codegen/ir_emission_utils.h"
#include "xla/codegen/llvm_kernel_source.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/frontend_attributes.h"
#include "xla/future.h"
#include "xla/hlo/analysis/tiling/scheduling.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/buffer_assignment.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/util.h"
#include "tsl/platform/protobuf.h"

namespace xla {
namespace gpu {

namespace {

using ::xla::xtile::BlockLevelParameters;

// Returns a callback that wraps a compiled collective kernel in a thunk.
TritonFusion::EmitThunk MakeCollectiveThunk(
    Thunk::ThunkInfo info, CollectiveLaunchInfo collective_info,
    std::vector<CollectiveThunk::Buffer> buffers) {
  VLOG(5) << "MakeCollectiveThunk: " << info.profile_annotation;
  const int devices_in_process =
      collective_info.gpu_topology()->num_devices_per_process();
  return [info = std::move(info), buffers = std::move(buffers),
          collective_info = std::move(collective_info),
          devices_in_process](const KernelReuseCache::Kernel& result) mutable
             -> absl::StatusOr<ThunkSequence> {
    ABSL_ASSIGN_OR_RETURN(
        CollectiveKernelSpec kernel_spec,
        collective_info.BuildKernelSpec(result.spec.launch_dimensions()));
    // `CollectiveKernelThunk` owns its cubin, so we have to copy it out of the
    // shared buffer here.
    std::optional<std::vector<uint8_t>> cubin;
    if (result.binary != nullptr && !result.binary->empty()) {
      cubin = *result.binary;
    }
    return ThunkSequence::Of<CollectiveKernelThunk>(
        std::move(info), std::move(collective_info).collective_config(),
        std::move(kernel_spec), std::move(buffers),
        /*is_collective_kernel_enabled=*/true, result.spec.name(),
        result.spec.launch_dimensions(), devices_in_process,
        result.spec.shmem_bytes(), std::move(cubin), result.spec.use_pdl());
  };
}
}  // namespace

// Since we are creating the kernel and splicing the impl_fn into it, we
// need to manually annotate the kernel with the nvvm.annotations.
static void PopulateNvvmAnnotations(
    llvm::Module* llvm_module, llvm::Function* kernel,
    TritonWrapperResult& triton_wrapper_result) {
  llvm::NamedMDNode* dest_nvvm_annotations =
      llvm_module->getOrInsertNamedMetadata("nvvm.annotations");
  for (auto md : triton_wrapper_result.nvvm_annotations) {
    if (auto node = llvm::dyn_cast<llvm::MDNode>(md)) {
      if (node->getNumOperands() >= 1) {
        std::vector<llvm::Metadata*> new_operands;
        new_operands.reserve(node->getNumOperands());
        new_operands.push_back(llvm::ValueAsMetadata::get(kernel));
        for (unsigned i = 1; i < node->getNumOperands(); ++i) {
          new_operands.push_back(node->getOperand(i));
        }
        llvm::MDNode* new_node =
            llvm::MDNode::get(llvm_module->getContext(), new_operands);
        dest_nvvm_annotations->addOperand(new_node);
      }
    }
  }
}

namespace {

LaunchDimensions BuildLaunchDimensions(
    const se::DeviceDescription& device_info,
    const BlockLevelParameters& block_level_parameters, int64_t num_pids,
    std::optional<se::ThreadDim> thread_dims_override) {
  int64_t num_blocks = num_pids;
  std::optional<se::ClusterDim> cluster_dims;
  if (block_level_parameters.num_ctas > 1) {
    // Triton maps one program ID to one CTA cluster of shape (num_ctas, 1, 1),
    // computing `pid_x = blockIdx.x / num_ctas`, so the CUDA grid dimension in
    // blocks is `num_pids * num_ctas`.
    num_blocks *= block_level_parameters.num_ctas;
    cluster_dims = se::ClusterDim(block_level_parameters.num_ctas, 1, 1);
  }
  // TODO(b/451901200): We eventually also want to be able to predict this
  // value without compiling so the cost model can rely on it. Currently, we
  // need the override for auto warp specialization.
  const se::ThreadDim thread_dims = thread_dims_override.value_or(
      se::ThreadDim(block_level_parameters.num_warps * WarpSize(device_info)));
  return LaunchDimensions{se::BlockDim(num_blocks), thread_dims, cluster_dims};
}

struct TritonCompilation {
  xla::Future<TritonWrapperResult> result;
  BlockLevelParameters parameters;
  int64_t num_pids;
};

absl::StatusOr<TritonCompilation> StartTritonCompilation(
    const HloFusionAnalysis& analysis, const HloFusionInstruction& fusion,
    absl::string_view impl_fn_name, const se::DeviceDescription& device_info,
    const llvm::Triple& target_triple, const std::string& data_layout,
    BorrowedMlirContext borrowed_context, KernelCompiler* compiler) {
  if (!analysis.fusion_backend_config().has_block_level_fusion_config()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Block level fusion config is required for Triton fusions: ",
        fusion.ToString()));
  }

  ABSL_ASSIGN_OR_RETURN(
      BlockLevelParameters block_level_parameters,
      xtile::ParseAndVerifyBlockLevelParameters(
          *fusion.fused_instructions_computation(),
          analysis.fusion_backend_config().block_level_fusion_config()));
  int64_t num_pids = 0;
  ABSL_ASSIGN_OR_RETURN(TritonKernelSource kernel_source,
                   CreateTritonModule(impl_fn_name, fusion, device_info,
                                      block_level_parameters,
                                      **borrowed_context, &num_pids));

  // Forward PDL launch annotation from HLO to MLIR.
  if (frontend::DoesPdlLaunch(fusion)) {
    kernel_source.module()->setAttr(
        frontend::kXlaPdlLaunch, mlir::UnitAttr::get(borrowed_context->get()));
  }
  auto result = compiler->CompileTritonToLlvm(
      impl_fn_name, *fusion.GetModule(), device_info, block_level_parameters,
      target_triple, data_layout, std::move(kernel_source),
      std::move(borrowed_context),
      /*is_xla_fusion=*/true);
  return TritonCompilation{std::move(result), std::move(block_level_parameters),
                           num_pids};
}

}  // namespace

xla::Future<TritonWrapperResult> TritonFusion::GenerateTritonKernelAndWrapper(
    const HloFusionInstruction& fusion, absl::string_view impl_fn_name,
    const se::DeviceDescription& device_info, const llvm::Triple& target_triple,
    const std::string& data_layout, BorrowedMlirContext borrowed_context,
    KernelCompiler* compiler) const {
  ABSL_ASSIGN_OR_RETURN(
      auto compilation,
      StartTritonCompilation(analysis_, fusion, impl_fn_name, device_info,
                             target_triple, data_layout,
                             std::move(borrowed_context), compiler));
  return std::move(compilation.result);
}

AsyncThunkSequence TritonFusion::Emit(
    ThunkEmitterContext& thunk_emitter_context,
    const HloFusionInstruction& fusion) const {
  Thunk::ThunkInfo thunk_info = Thunk::ThunkInfo::WithProfileAnnotation(
      &fusion, thunk_emitter_context.GetNextThunkId());
  VLOG(5) << "TritonFusion::Emit: " << thunk_info.profile_annotation;
  if (analysis_.fusion_backend_config().kind() == kTritonCollectiveFusionKind) {
    ABSL_ASSIGN_OR_RETURN(
        CollectiveLaunchInfo collective_info,
        BuildCollectiveLaunchInfo(&fusion, analysis_,
                                  &thunk_emitter_context.gpu_topology()));
    ABSL_ASSIGN_OR_RETURN(
        std::vector<CollectiveThunk::Buffer> buffers,
        GetCollectiveBuffers(thunk_emitter_context.buffer_assignment(),
                             collective_info.fusion(),
                             Thunk::Kind::kCollectiveKernel,
                             /*has_dynamic_root=*/false));
    xla::Future<KernelReuseCache::Kernel> kernel =
        EmitKernel(thunk_emitter_context, fusion, &collective_info);
    return kernel.Map(MakeCollectiveThunk(
        std::move(thunk_info), std::move(collective_info), std::move(buffers)));
  }
  EmitThunk emit_thunk =
      [thunk_info = std::move(thunk_info),
       devices_in_process =
           thunk_emitter_context.gpu_topology().num_devices_per_process()](
          KernelReuseCache::Kernel result) -> absl::StatusOr<ThunkSequence> {
    ABSL_ASSIGN_OR_RETURN(CustomKernel custom_kernel,
                     kernel::CreateSharedCubinCustomKernel(
                         result.spec, std::move(result.binary)));
    return ThunkSequence::Of<CustomKernelThunk>(
        thunk_info, std::move(custom_kernel), result.spec.kernel_arguments(),
        devices_in_process, result.spec.use_pdl(), std::vector<int64_t>{},
        std::move(result.spec.tma_metadata()));
  };
  return EmitKernel(thunk_emitter_context, fusion, /*collective_info=*/nullptr)
      .Map(std::move(emit_thunk));
}

xla::Future<KernelReuseCache::Kernel> TritonFusion::EmitKernel(
    ThunkEmitterContext& thunk_emitter_context,
    const HloFusionInstruction& fusion,
    const CollectiveLaunchInfo* absl_nullable collective_info) const {
  std::string suggested_kernel_name = std::string(fusion.name());
  VLOG(3) << fusion.ToString();
  const BufferAssignment& buffer_assignment =
      thunk_emitter_context.buffer_assignment();
  // Under PDL, CUDA can launch this kernel before a predecessor's global stores
  // finish draining even without explicit `launch_dependents`, so non-read-only
  // operands cannot use non-coherent (`ld.global.nc`) loads.
  const emitters::KernelArguments::Options arg_options{
      .require_readonly_for_invariance =
          IsPdlEnabled(fusion.GetModule()->config().debug_options(),
                       thunk_emitter_context.gpu_compute_capability())};
  ABSL_ASSIGN_OR_RETURN(
      emitters::KernelArguments kernel_arguments,
      collective_info != nullptr
          ? collective_info->BuildKernelArguments(
                buffer_assignment, GetDefaultBufferAlignment(), arg_options)
          : emitters::KernelArguments::Create(buffer_assignment,
                                              GetDefaultBufferAlignment(),
                                              &fusion, arg_options));

  const HloComputation* hlo_computation =
      fusion.fused_instructions_computation();
  VLOG(3) << "hlo_computation: " << hlo_computation->ToString();

  // The kernel cache deduplicates by computation and arguments only. Fusions
  // with the same computation but different block-level parameters (e.g.
  // `num_ctas`, `group_size`, or tile sizes) compile to different kernels, so
  // key directly on the serialized `BlockLevelFusionConfig` proto (using
  // `TextFormat::Printer` rather than `ShortDebugString` so the key is
  // deterministic across processes).
  std::string discriminator = "TritonFusion";
  if (frontend::DoesPdlLaunch(fusion)) {
    absl::StrAppend(&discriminator, ",pdl_launch");
  }
  if (fusion.GetModule()
          ->config()
          .debug_options()
          .xla_gpu_unsupported_triton_poison_oob_loads()) {
    absl::StrAppend(&discriminator, ",poison_oob_loads");
  }
  if (analysis_.fusion_backend_config().has_block_level_fusion_config()) {
    tsl::protobuf::TextFormat::Printer printer;
    printer.SetSingleLineMode(true);
    std::string config_str;
    if (!printer.PrintToString(
            analysis_.fusion_backend_config().block_level_fusion_config(),
            &config_str)) {
      return absl::InternalError(
          "Failed to serialize block-level fusion config.");
    }
    absl::StrAppend(&discriminator, ":", config_str);
  }

  std::string fingerprint = emitters::GetComputationFingerprint(
      hlo_computation, kernel_arguments.args(), discriminator);
  if (CanTileDynamicUpdateSliceInPlace(analysis_.fusion())) {
    ABSL_ASSIGN_OR_RETURN(bool is_in_place,
                     CanEmitFusedDynamicUpdateSliceInPlace(
                         analysis_.fusion(),
                         &thunk_emitter_context.buffer_assignment(), &fusion));
    TF_RET_CHECK(is_in_place)
        << "Slice-tiled in-place DUS Triton fusion did not get in-place buffer "
           "assignment: "
        << fusion.ToString();
  }
  auto generate = [&]() -> xla::Future<KernelReuseCache::Entry> {
    VLOG(3) << "Generating: " << suggested_kernel_name;

    const std::string sanitized_kernel_name =
        thunk_emitter_context.GetSanitizedUniqueName(suggested_kernel_name);

    ABSL_ASSIGN_OR_RETURN(
        auto compilation,
        StartTritonCompilation(analysis_, fusion, sanitized_kernel_name,
                               thunk_emitter_context.gpu_device_info(),
                               thunk_emitter_context.target_triple(),
                               thunk_emitter_context.data_layout(),
                               thunk_emitter_context.BorrowMlirContext(),
                               thunk_emitter_context.kernel_compiler()));
    return std::move(compilation.result)
        .Map([analysis = &analysis_,
              kernel_compiler = thunk_emitter_context.kernel_compiler(),
              &gpu_device_info = thunk_emitter_context.gpu_device_info(),
              fusion = &fusion, sanitized_kernel_name,
              sanitized_kernel_impl_name =
                  thunk_emitter_context.GetSanitizedUniqueName(
                      sanitized_kernel_name + "_impl"),
              fingerprint, kernel_arguments, num_pids = compilation.num_pids,
              parameters = std::move(compilation.parameters)](
                 TritonWrapperResult triton_wrapper_result) mutable
                 -> xla::Future<KernelReuseCache::Entry> {
          auto local_module = std::move(triton_wrapper_result.kernel_source)
                                  .thread_safe_module();

          ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_backend_config,
                           fusion->backend_config<GpuBackendConfig>());
          absl::string_view fusion_kind =
              gpu_backend_config.fusion_backend_config().kind();

          // TODO(bchetioui,pifon): this list should be consolidated; why do we
          // need so many different fusion kinds?
          const std::vector<absl::string_view> kSupportedFusionKinds = {
              kTritonFusionKind,
              kTritonNestedGemmFusionKind,
              kTritonCollectiveFusionKind,
          };

          if (!absl::c_linear_search(kSupportedFusionKinds, fusion_kind)) {
            return Internal("Unsupported fusion kind: %s", fusion_kind);
          }

          // Warp specialization can change the number of threads at compile
          // time.
          std::optional<se::ThreadDim> thread_dims_override;
          if (fusion->GetModule()
                  ->config()
                  .debug_options()
                  .xla_gpu_experimental_enable_triton_warp_specialization() ||
              parameters.is_warp_specialization_allowed) {
            thread_dims_override = triton_wrapper_result.thread_dims;
          }
          LaunchDimensions launch_dimensions =
              BuildLaunchDimensions(analysis->device_info(), parameters,
                                    num_pids, thread_dims_override);

          ABSL_ASSIGN_OR_RETURN(
              llvm::Function * kernel,
              RemoveUnusedTritonAbiArguments(local_module.getModuleUnlocked(),
                                             sanitized_kernel_name,
                                             sanitized_kernel_impl_name,
                                             /*keep_scratch=*/false));

          AnnotateAttrsIfUnset(kernel_arguments, *kernel);
          // Triton ABI arguments are not deduplicated when an input and output
          // share the exact same BufferAllocation::Slice (e.g. in-place DUS
          // read-modify-write). FillKernelArgumentAttributes skips equal
          // slices, so strip NoAlias from any written parameter whose slice
          // appears more than once.
          absl::flat_hash_map<BufferAllocation::Slice, int> slice_counts;
          for (const emitters::KernelArgument& arg : kernel_arguments.args()) {
            if (arg.kind() != emitters::KernelArgument::Kind::kUnmanaged) {
              ++slice_counts[arg.slice()];
            }
          }
          for (auto&& [arg_idx, arg] :
               llvm::enumerate(kernel_arguments.args())) {
            if (arg.kind() != emitters::KernelArgument::Kind::kUnmanaged &&
                arg.written() && slice_counts[arg.slice()] > 1) {
              kernel->removeParamAttr(arg_idx, llvm::Attribute::NoAlias);
            }
          }
          PopulateNvvmAnnotations(local_module.getModuleUnlocked(), kernel,
                                  triton_wrapper_result);

          ABSL_RETURN_IF_ERROR(AnnotateKernelLaunchDimensions(
              gpu_device_info, launch_dimensions, kernel,
              local_module.getModuleUnlocked()));

          GpuKernelSpec spec{std::move(sanitized_kernel_name),
                             std::move(launch_dimensions),
                             kernel_arguments,
                             triton_wrapper_result.shmem_bytes,
                             triton_wrapper_result.use_pdl,
                             triton_wrapper_result.tma_metadata};

          return kernel_compiler
              ->CompileToTargetBinary(LlvmKernelSource{std::move(local_module)},
                                      fingerprint, spec)
              .Map([spec = std::move(spec)](
                       const std::vector<uint8_t>& cubin) mutable {
                return KernelReuseCache::Entry{
                    std::string{spec.name()},
                    spec.launch_dimensions(),
                    static_cast<int64_t>(*spec.scratch_bytes()),
                    std::make_shared<const std::vector<uint8_t>>(cubin),
                    spec.tma_metadata(),
                    spec.use_pdl()};
              });
        });
  };

  return thunk_emitter_context.kernel_cache()
      .GetWithStatus(fingerprint, kernel_arguments, generate)
      .first;
}

namespace {
// Computes the number of program IDs from the tiling schedule using padded tile
// sizes, matching `TileAndEmitXTileModule` and `EmitXTileModule`.
absl::StatusOr<int64_t> GetNumPids(
    const HloFusionAnalysis& analysis,
    const BlockLevelParameters& block_level_parameters) {
  TF_RET_CHECK(analysis.fusion_root_count() > 0) << "Fusion has no roots.";
  const HloModule* module = analysis.fusion_root(0).instruction().GetModule();
  TF_RET_CHECK(module != nullptr) << "Fusion has no module.";
  const bool enable_same_shape_multi_output_fusion =
      module->config()
          .debug_options()
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion();

  mlir::MLIRContext mlir_context(mlir::MLIRContext::Threading::DISABLED);
  ABSL_ASSIGN_OR_RETURN(TiledHloComputation tiled_computation,
                   xtile::TileFusionFromBlockParameters(
                       analysis.fusion(), block_level_parameters,
                       enable_same_shape_multi_output_fusion, &mlir_context));
  tiled_computation.Simplify();
  ABSL_ASSIGN_OR_RETURN(
      Schedule schedule,
      GetSchedule(tiled_computation,
                  block_level_parameters.effective_num_tiles_per_pid()));
  return schedule.num_pids;
}
}  // namespace

absl::StatusOr<std::optional<TritonFusion::LaunchConfig>>
TritonFusion::GetLaunchConfig(
    const HloFusionAnalysis* analysis,
    std::optional<se::ThreadDim> thread_dims_override) {
  if (!analysis->fusion_backend_config().has_block_level_fusion_config()) {
    // MatMul is not yet supported.
    return std::nullopt;
  }
  const xtile::BlockLevelFusionConfig& block_config =
      analysis->fusion_backend_config().block_level_fusion_config();
  BlockLevelParameters block_level_parameters;
  if (const HloComputation* fusion_body =
          analysis->fusion().SingleFusionComputation();
      fusion_body != nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        block_level_parameters,
        xtile::ParseAndVerifyBlockLevelParameters(*fusion_body, block_config));
  } else if (block_config.has_tiling()) {
    return Unimplemented(
        "TilingConfig is only supported for single fusion computations.");
  } else {
    block_level_parameters =
        BlockLevelParameters::FromBlockLevelFusionConfig(block_config);
  }

  ABSL_ASSIGN_OR_RETURN(int64_t num_pids,
                   GetNumPids(*analysis, block_level_parameters));

  LaunchConfig launch_config;
  launch_config.launch_dimensions =
      BuildLaunchDimensions(analysis->device_info(), block_level_parameters,
                            num_pids, thread_dims_override);
  launch_config.block_level_parameters = std::move(block_level_parameters);
  return std::optional<LaunchConfig>(std::move(launch_config));
}

}  // namespace gpu
}  // namespace xla
