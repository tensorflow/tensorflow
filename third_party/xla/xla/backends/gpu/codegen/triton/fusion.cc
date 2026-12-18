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

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Casting.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Support/LLVM.h"
#include "xla/backends/gpu/codegen/fusion_emitter.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/codegen/kernel_compiler.h"
#include "xla/backends/gpu/codegen/kernels/custom_kernel.h"
#include "xla/backends/gpu/codegen/kernels/ptx_custom_kernel.h"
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
#include "xla/codegen/llvm_kernel_source.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/frontend_attributes.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/shape.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/util.h"
#include "tsl/platform/protobuf.h"

namespace xla {
namespace gpu {

namespace {

using ::xla::xtile::BlockLevelParameters;

absl::StatusOr<TritonFusion::EmitThunk> EmitCollectiveFusion(
    Thunk::ThunkInfo info, const HloFusionAnalysis& analysis,
    ThunkEmitterContext& thunk_emitter_context,
    const HloFusionInstruction& fusion) {
  VLOG(5) << "EmitCollectiveFusion: " << info.profile_annotation;
  TF_RET_CHECK(
      analysis.fusion_backend_config().block_level_fusion_config().num_ctas() <=
      1)
      << "Cluster launch is not supported for collective Triton fusions.";
  TF_RET_CHECK(analysis.fusion_heroes().size() == 1)
      << "EmitCollectiveFusion: Expected exactly one hero in a collective "
         "fusion. Found: "
      << analysis.fusion_heroes().size() << " for: " << fusion.ToString();

  const HloInstructionAdaptor collective_hero = analysis.fusion_hero(0);

  std::optional<bool> use_global_device_ids;
  if (collective_hero.opcode() != HloOpcode::kAllToAll) {
    use_global_device_ids = collective_hero.use_global_device_ids();
  }

  CollectiveConfig config = GetCollectiveConfig(&collective_hero.instruction(),
                                                use_global_device_ids);
  const HloFusionInstruction* fusion_instr = &fusion;
  std::vector<CollectiveThunk::Buffer> buffers;
  ABSL_ASSIGN_OR_RETURN(buffers, GetCollectiveBuffers(
                                thunk_emitter_context.buffer_assignment(),
                                fusion_instr, Thunk::Kind::kCollectiveKernel,
                                /*has_dynamic_root=*/false));

  const GpuTopology& gpu_topology = thunk_emitter_context.gpu_topology();
  ABSL_ASSIGN_OR_RETURN(const SymmetricMemoryType symmetric_memory_type,
                   GetSymmetricMemoryType(gpu_topology, *fusion_instr));
  int devices_in_process = gpu_topology.num_devices_per_process();
  TritonFusion::EmitThunk make_thunk =
      [info = std::move(info), buffers = std::move(buffers), config,
       fusion_instr, symmetric_memory_type, devices_in_process,
       &gpu_topology](const KernelReuseCache::Kernel& result) mutable
      -> absl::StatusOr<ThunkSequence> {
    ABSL_ASSIGN_OR_RETURN(CollectiveKernelSpec kernel_spec,
                     CreateCollectiveKernelSpec(gpu_topology, fusion_instr,
                                                result.spec.launch_dimensions(),
                                                symmetric_memory_type,
                                                /*device_assignment=*/nullptr));
    // `CollectiveKernelThunk` owns its cubin, so we have to copy it out of the
    // shared buffer here.
    std::optional<std::vector<uint8_t>> cubin;
    if (result.binary != nullptr && !result.binary->empty()) {
      cubin = *result.binary;
    }
    return ThunkSequence::Of<CollectiveKernelThunk>(
        std::move(info), config, std::move(kernel_spec), std::move(buffers),
        /*is_collective_kernel_enabled=*/true, result.spec.name(),
        result.spec.launch_dimensions(), devices_in_process,
        result.spec.shmem_bytes(), std::move(cubin), result.spec.use_pdl());
  };
  return make_thunk;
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

xla::Future<TritonWrapperResult> TritonFusion::GenerateTritonKernelAndWrapper(
    const HloFusionInstruction& fusion, absl::string_view impl_fn_name,
    const se::DeviceDescription& device_info, const llvm::Triple& target_triple,
    const std::string& data_layout, BorrowedMlirContext borrowed_context,
    KernelCompiler* compiler) const {
  if (!analysis_.fusion_backend_config().has_block_level_fusion_config()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Block level fusion config is required for Triton fusions: ",
        fusion.ToString()));
  }

  BlockLevelParameters block_level_parameters =
      BlockLevelParameters::FromBlockLevelFusionConfig(
          analysis_.fusion_backend_config().block_level_fusion_config());
  ABSL_ASSIGN_OR_RETURN(
      TritonKernelSource kernel_source,
      CreateTritonModule(impl_fn_name, fusion, device_info,
                         block_level_parameters, **borrowed_context));

  // Forward PDL launch annotation from HLO to MLIR.
  if (frontend::DoesPdlLaunch(fusion)) {
    kernel_source.module()->setAttr(
        frontend::kXlaPdlLaunch, mlir::UnitAttr::get(borrowed_context->get()));
  }
  return compiler->CompileTritonToLlvm(
      impl_fn_name, *fusion.GetModule(), device_info, block_level_parameters,
      target_triple, data_layout, std::move(kernel_source),
      std::move(borrowed_context),
      /*is_xla_fusion=*/true);
};

AsyncThunkSequence TritonFusion::Emit(
    ThunkEmitterContext& thunk_emitter_context,
    const HloFusionInstruction& fusion) const {
  Thunk::ThunkInfo thunk_info = Thunk::ThunkInfo::WithProfileAnnotation(
      &fusion, thunk_emitter_context.GetNextThunkId());
  VLOG(5) << "TritonFusion::Emit: " << thunk_info.profile_annotation;
  EmitThunk emit_thunk;
  if (analysis_.fusion_backend_config().kind() == kTritonCollectiveFusionKind) {
    ABSL_ASSIGN_OR_RETURN(emit_thunk,
                     EmitCollectiveFusion(std::move(thunk_info), analysis_,
                                          thunk_emitter_context, fusion));
  } else {
    emit_thunk =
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
  }
  return EmitKernel(thunk_emitter_context, fusion).Map(std::move(emit_thunk));
}

xla::Future<KernelReuseCache::Kernel> TritonFusion::EmitKernel(
    ThunkEmitterContext& thunk_emitter_context,
    const HloFusionInstruction& fusion) const {
  std::string suggested_kernel_name = std::string(fusion.name());
  VLOG(3) << fusion.ToString();
  ABSL_ASSIGN_OR_RETURN(
      emitters::KernelArguments kernel_arguments,
      analysis_.fusion_backend_config().kind() == kTritonCollectiveFusionKind
          ? CreateCollectiveKernelArguments(
                thunk_emitter_context.buffer_assignment(),
                GetDefaultBufferAlignment(), fusion)
          : emitters::KernelArguments::Create(
                thunk_emitter_context.buffer_assignment(),
                GetDefaultBufferAlignment(), &fusion));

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
  auto generate = [&]() -> xla::Future<KernelReuseCache::Entry> {
    VLOG(3) << "Generating: " << suggested_kernel_name;

    const std::string sanitized_kernel_name =
        thunk_emitter_context.GetSanitizedUniqueName(suggested_kernel_name);

    return GenerateTritonKernelAndWrapper(
               fusion, sanitized_kernel_name,
               thunk_emitter_context.gpu_device_info(),
               thunk_emitter_context.target_triple(),
               thunk_emitter_context.data_layout(),
               thunk_emitter_context.BorrowMlirContext(),
               thunk_emitter_context.kernel_compiler())
        .Map([analysis = &analysis_,
              kernel_compiler = thunk_emitter_context.kernel_compiler(),
              &gpu_device_info = thunk_emitter_context.gpu_device_info(),
              fusion = &fusion, sanitized_kernel_name,
              sanitized_kernel_impl_name =
                  thunk_emitter_context.GetSanitizedUniqueName(
                      sanitized_kernel_name + "_impl"),
              fingerprint, kernel_arguments](
                 TritonWrapperResult triton_wrapper_result) mutable
                 -> xla::Future<KernelReuseCache::Entry> {
          auto local_module = std::move(triton_wrapper_result.kernel_source)
                                  .thread_safe_module();

          ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_backend_config,
                           fusion->backend_config<GpuBackendConfig>());
          absl::string_view fusion_kind =
              gpu_backend_config.fusion_backend_config().kind();

          LaunchDimensions launch_dimensions;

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

          std::optional<LaunchConfig> launch_config;
          // Currently GetLaunchConfig will compute the same value as the
          // extracted one. They are different only when warp specialization is
          // enabled. Ideally we should always pass the thread_dims value
          // extracted from the Triton compilation. However, we are keeping the
          // old code path to maintain the current behavior and be safe.
          if (fusion->GetModule()
                  ->config()
                  .debug_options()
                  .xla_gpu_experimental_enable_triton_warp_specialization() ||
              analysis->fusion_backend_config()
                  .block_level_fusion_config()
                  .is_warp_specialization_allowed()) {
            launch_config =
                GetLaunchConfig(analysis, triton_wrapper_result.thread_dims);
          } else {
            launch_config = GetLaunchConfig(analysis);
          }
          // This check should be enforced by `GenerateTritonKernelWrapper`.
          CHECK(launch_config.has_value());
          launch_dimensions = std::move(launch_config->launch_dimensions);

          ABSL_ASSIGN_OR_RETURN(
              llvm::Function * kernel,
              RemoveUnusedTritonAbiArguments(local_module.getModuleUnlocked(),
                                             sanitized_kernel_name,
                                             sanitized_kernel_impl_name,
                                             /*keep_scratch=*/false));

          AnnotateAttrsIfUnset(kernel_arguments, *kernel);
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
// Returns the scan dimensions for the fusion roots of shape `dimensions`.
// `TilingSpace` tracks the same, but needs an MLIR context.
llvm::SmallBitVector GetScanDimensions(const HloFusionAnalysis& analysis,
                                       absl::Span<const int64_t> dimensions) {
  llvm::SmallBitVector scan_dimensions(dimensions.size());
  // Same-shape roots share their tiling, so collect the scans of all of them.
  HloBfsConsumersFirstTraversal(
      analysis.fusion_roots(), analysis.fusion(),
      [&](HloInstructionAdaptor node) {
        if (node.opcode() == HloOpcode::kScan) {
          const auto* scan = Cast<HloScanInstruction>(&node.instruction());
          if (scan->shape().IsTuple() &&
              scan->shape().tuple_shapes(0).dimensions() == dimensions) {
            scan_dimensions.set(scan->scan_dimension());
          }
          return TraversalResult::kSkip;
        }
        if ((node.opcode() == HloOpcode::kGetTupleElement ||
             HloInstruction::IsOpElementwise(node.opcode())) &&
            node.shape().IsArray() && node.shape().dimensions() == dimensions) {
          return TraversalResult::kAdvance;
        }
        return TraversalResult::kSkip;
      });
  return scan_dimensions;
}

// Returns the number of tiles of a root with shape `dimensions`. Each block of
// a scan fusion processes the whole scan dimension, so `tile_sizes` only cover
// the other dimensions.
int64_t GetNumberOfTiles(const HloFusionAnalysis& analysis,
                         absl::Span<const int64_t> dimensions,
                         absl::Span<const int64_t> tile_sizes) {
  llvm::SmallBitVector scan_dimensions =
      GetScanDimensions(analysis, dimensions);
  llvm::SmallVector<int64_t> parallel_dimensions;
  for (auto [index, dim_size] : llvm::enumerate(dimensions)) {
    if (!scan_dimensions.test(index)) {
      parallel_dimensions.push_back(dim_size);
    }
  }
  int64_t num_tiles = 1;
  for (auto [dim_size, dim_tile_size] :
       llvm::zip(parallel_dimensions, tile_sizes)) {
    num_tiles *= (dim_size + dim_tile_size - 1) / dim_tile_size;
  }
  return num_tiles;
}
}  // namespace

std::optional<TritonFusion::LaunchConfig> TritonFusion::GetLaunchConfig(
    const HloFusionAnalysis* analysis,
    std::optional<se::ThreadDim> thread_dims_override) {
  if (!analysis->fusion_backend_config().has_block_level_fusion_config()) {
    // MatMul is not yet supported.
    return std::nullopt;
  }
  BlockLevelParameters block_level_parameters =
      BlockLevelParameters::FromBlockLevelFusionConfig(
          analysis->fusion_backend_config().block_level_fusion_config());

  CHECK_EQ(analysis->fusion_root_count(),
           block_level_parameters.output_tile_sizes.size());
  // `TilingSpace` tiles a tuple-shaped root over its first output. The other
  // outputs have the same tiles (variadic reduce) or are not tiled (scan
  // carries), so the first output gives the number of tiles.
  // TODO(b/597047041): Compute the number of tiles in `codegen/tiling`.
  auto root_dimensions = [&](int64_t i) {
    const Shape& shape = analysis->fusion_root(i).shape();
    return (shape.IsTuple() ? shape.tuple_shapes(0) : shape).dimensions();
  };
  int64_t num_tiles =
      GetNumberOfTiles(*analysis, root_dimensions(0),
                       block_level_parameters.output_tile_sizes[0]);
  for (int64_t i = 1; i < analysis->fusion_root_count(); ++i) {
    int64_t root_tiles =
        GetNumberOfTiles(*analysis, root_dimensions(i),
                         block_level_parameters.output_tile_sizes[i]);
    if (analysis->fusion_backend_config().kind() ==
        kTritonCollectiveFusionKind) {
      // Variadic collective fusion: each output has its own tile size, and
      // smaller outputs are padded with masked-out tiles to match the largest
      // output's tile count. So the launch grid is the max across outputs.
      num_tiles = std::max(num_tiles, root_tiles);
    } else {
      // We expect all roots to have the same number of tiles. Otherwise we
      // cannot codegen it.
      CHECK_EQ(root_tiles, num_tiles);
    }
  }

  int64_t num_blocks =
      CeilOfRatio<int64_t>(num_tiles, block_level_parameters.num_tiles_per_pid);

  LaunchConfig launch_config;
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
  se::ThreadDim thread_dims;
  if (thread_dims_override) {
    thread_dims = thread_dims_override.value();
  } else {
    thread_dims = se::ThreadDim(block_level_parameters.num_warps *
                                WarpSize(analysis->device_info()));
  }
  launch_config.launch_dimensions =
      LaunchDimensions{se::BlockDim(num_blocks), thread_dims, cluster_dims};

  launch_config.block_level_parameters = std::move(block_level_parameters);
  return launch_config;
}

}  // namespace gpu
}  // namespace xla
