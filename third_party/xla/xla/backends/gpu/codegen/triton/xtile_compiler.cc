/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/gpu/codegen/triton/xtile_compiler.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/numeric/bits.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Dialect/Affine/IR/AffineDialect.h"
#include "mlir/Dialect/Arith/IR/ArithDialect.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/LLVMIR/NVVMDialectDecl.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/Tensor/IR/TensorDialect.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/NVVM/NVVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/ROCDL/ROCDLToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/backends/gpu/codegen/emitters/ir/xla_gpu_ops.h"
#include "xla/backends/gpu/codegen/pdl_utils.h"
#include "xla/backends/gpu/codegen/triton/collective_emitter.h"
#include "xla/backends/gpu/codegen/triton/compilation_pipeline.h"
#include "xla/backends/gpu/codegen/triton/ir/triton_xla_ops.h"
#include "xla/backends/gpu/codegen/triton/lowering_util.h"
#include "xla/backends/gpu/codegen/triton/transforms/passes.h"
#include "xla/backends/gpu/codegen/triton/triton_kernel_source.h"
#include "xla/backends/gpu/codegen/triton/triton_wrapper_result.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/triton_emitter_constraints.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"
#include "xla/codegen/emitters/transforms/passes.h"
#include "xla/codegen/ir_printing.h"
#include "xla/codegen/llvm_kernel_source.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/codegen/fusion_emitter.h"
#include "xla/codegen/xtile/ir/transforms/passes.h"
#include "xla/codegen/xtile/ir/xtile_dialect.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/codegen/xtile/tiling_from_block_parameters.h"
#include "xla/frontend_attributes.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/translate/hlo_to_mhlo/hlo_function_importer.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/mlir/utils/error_util.h"
#include "xla/primitive_util.h"
#include "xla/service/decision.h"
#include "xla/service/dump.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/llvm_ir/error_handler.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/tma_metadata.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/tools/hlo_decomposer.h"
#include "xla/tsl/framework/mlir/status_scoped_diagnostic_handler.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/platform.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace xla::gpu {
namespace {

// Verify the given module, and crash if it failed.
void VerifyModule(const llvm::Module& module) {
  std::string error_str;
  llvm::raw_string_ostream error_stream(error_str);
  bool broken = llvm::verifyModule(module, &error_stream);
  CHECK(!broken) << error_str;
}

absl::Status CheckAtLeastAmpere(const se::GpuComputeCapability& gpu_cc) {
  if (auto* cuda_cc = gpu_cc.cuda_compute_capability();
      cuda_cc != nullptr && !cuda_cc->IsAtLeastAmpere()) {
    return absl::FailedPreconditionError(
        absl::StrCat("Triton support is only enabled for Ampere GPUs (compute ",
                     "capability 8.0) and up, but got compute capability ",
                     cuda_cc->ToString(), "."));
  }
  return absl::OkStatus();
}

bool IsF4Array(const HloInstruction& instruction) {
  return instruction.shape().IsArray() &&
         instruction.shape().element_type() == F4E2M1FN;
}

// Packed f4 values are represented as i8 storage in Triton lowering. These HLO
// ops can forward that storage without interpreting or changing the logical f4
// values.
bool IsF4StoragePreservingOpcode(HloOpcode opcode) {
  switch (opcode) {
    case HloOpcode::kBitcast:
    case HloOpcode::kCopy:
    case HloOpcode::kParameter:
    case HloOpcode::kReshape:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
      return true;
    default:
      return false;
  }
}

// Scaled-dot lhs/rhs operands are terminal consumers that decode i8-packed f4
// storage. Scale operands use their own element types.
bool IsScaledDotDataOperandUser(const HloInstruction& instruction,
                                const HloInstruction& scaled_dot) {
  if (scaled_dot.opcode() != HloOpcode::kScaledDot) {
    return false;
  }
  // Operands 0 and 1 carry packed f4 data; operands 2 and 3 are scale tensors.
  return scaled_dot.operand(0) == &instruction ||
         scaled_dot.operand(1) == &instruction;
}

// Every f4 array in a Triton fusion must stay on an i8-packed storage path that
// terminates in scaled-dot data operands. Generic f4 arithmetic and f4 outputs
// are not supported by this lowering.
absl::Status ValidateF4UseInTritonFusion(const HloComputation& computation) {
  for (const HloInstruction* instruction : computation.instructions()) {
    if (!IsF4Array(*instruction)) {
      continue;
    }
    if (!IsF4StoragePreservingOpcode(instruction->opcode())) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Generic f4e2m1fn Triton codegen is unsupported outside "
          "storage-preserving scaled-dot operand paths: ",
          instruction->ToString(HloPrintOptions::ShortParsable())));
    }
    if (instruction->users().empty()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "f4e2m1fn storage value must feed scaled-dot operand 0 or 1: ",
          instruction->ToString(HloPrintOptions::ShortParsable())));
    }
    for (const HloInstruction* user : instruction->users()) {
      if (IsScaledDotDataOperandUser(*instruction, *user) ||
          (IsF4Array(*user) && IsF4StoragePreservingOpcode(user->opcode()))) {
        continue;
      }
      return absl::InvalidArgumentError(absl::StrCat(
          "f4e2m1fn storage value has unsupported Triton user: ",
          instruction->ToString(HloPrintOptions::ShortParsable()), " -> ",
          user->ToString(HloPrintOptions::ShortParsable())));
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateComplexUseInTritonFusion(
    const HloComputation& computation) {
  for (const HloInstruction* instruction : computation.instructions()) {
    if (primitive_util::IsComplexType(instruction->shape().element_type())) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Complex types are unsupported in Triton codegen: ",
          instruction->ToString(HloPrintOptions::ShortParsable())));
    }
  }
  return absl::OkStatus();
}

// ROCm targets without native bf16 FMA instructions
// (all except gfx1250) lower a bf16 fma by rounding twice. If this check is
// removed, the backend produces a working kernel that double-rounds, which does
// not match the expected numerics of a single-rounded bf16 fma.
absl::Status ValidateFmaUseInTritonFusion(
    const HloComputation& computation, const se::GpuComputeCapability& gpu_cc) {
  const se::RocmComputeCapability* rocm_cc = gpu_cc.rocm_compute_capability();
  if (rocm_cc == nullptr || rocm_cc->gfx1250()) {
    return absl::OkStatus();
  }
  for (const HloInstruction* instruction : computation.instructions()) {
    if (instruction->opcode() == HloOpcode::kFma &&
        instruction->shape().element_type() == BF16) {
      return absl::UnimplementedError(absl::StrCat(
          "bf16 fma is only supported in Triton codegen on ROCm gfx1250, "
          "because other ROCm targets would round twice: ",
          instruction->ToString(HloPrintOptions::ShortParsable())));
    }
    for (const HloComputation* called : instruction->called_computations()) {
      ABSL_RETURN_IF_ERROR(ValidateFmaUseInTritonFusion(*called, gpu_cc));
    }
  }
  return absl::OkStatus();
}

}  // namespace

namespace ttir = ::mlir::triton;
namespace stablehlo = ::mlir::stablehlo;
namespace xgt = ::xla::gpu::triton;

using ::llvm::SmallVector;
using ::mlir::MLIRContext;
using ::xla::gpu::ir_emitter_triton_internal::GetModuleIrString;
using ::xla::xtile::BlockLevelParameters;
using ::xla::xtile::TileFusionFromBlockParameters;

void LoadMlirDialectsForTriton(mlir::MLIRContext& mlir_context) {
  mlir_context.loadDialect<
      ttir::TritonDialect, ttir::gpu::TritonGPUDialect,
      mlir::arith::ArithDialect, mlir::affine::AffineDialect,
      mlir::LLVM::LLVMDialect, xla::XlaDialect, xla::gpu::XlaGpuDialect,
      ttir::xla::XlaTritonDialect, mlir::func::FuncDialect,
      mlir::tensor::TensorDialect, xla::xtile::XTileDialect,
      mlir::NVVM::NVVMDialect, stablehlo::StablehloDialect>();
  mlir::DialectRegistry registry;
  mlir::func::registerInlinerExtension(registry);
  mlir::LLVM::registerInlinerInterface(registry);
  mlir_context.appendDialectRegistry(registry);
}

// Translates an MLIR LLVM dialect module to an LLVM IR module.
absl::StatusOr<std::unique_ptr<llvm::Module>> TranslateLLVMToLLVMIR(
    llvm::LLVMContext* llvmContext, mlir::ModuleOp module) {
  mlir::DialectRegistry registry;
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  mlir::registerNVVMDialectTranslation(registry);
  mlir::registerROCDLDialectTranslation(registry);
  module->getContext()->appendDialectRegistry(registry);
  std::unique_ptr<llvm::Module> llvmModule =
      mlir::translateModuleToLLVMIR(module, *llvmContext);
  if (!llvmModule) {
    return Internal("Failed to emit LLVM IR.");
  }
  // TODO: b/363203060 - Upstream Triton sets specific flags for the LLVM
  // optimizer to get best performance. Figure out if we can gain any of it by
  // propagating these flags to
  // xla/backends/gpu/target_lowering/gpu_backend_lib.cc.
  return llvmModule;
}

absl::Status CreateInternalError(absl::string_view message,
                                 const HloFusionInstruction& fusion,
                                 mlir::ModuleOp triton_module) {
  std::string err;
  llvm::raw_string_ostream os(err);
  os << message << "\n";
  os << "fusion instruction: " << fusion.ToString() << "\n";
  os << "HLO module to reproduce:\n"
     << ExtractInstructionIntoNewModule(fusion)->ToString();
  os << "triton_module>>>\n";
  triton_module->print(os, mlir::OpPrintingFlags().enableDebugInfo(true, true));
  os << "<<<triton_module\n";
  return absl::InternalError(err);
}

absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> TileAndEmitXTileModule(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const se::DeviceDescription& device_info,
    const BlockLevelParameters& block_level_parameters,
    const xtile::CollectiveEntrySpec& collective_spec,
    mlir::MLIRContext& mlir_context, bool enable_same_shape_multi_output_fusion,
    int64_t* absl_nullable num_pids) {
  auto fusion_adaptor = HloFusionAdaptor::ForInstruction(&fusion);
  VLOG(3) << "fusion instruction: " << fusion.ToString() << "\n";
  if (VLOG_IS_ON(4)) {
    XLA_VLOG_LINES(
        4, absl::StrCat("HLO module to reproduce:\n",
                        ExtractInstructionIntoNewModule(fusion)->ToString(
                            HloPrintOptions::ShortParsable())));
  }
  ABSL_ASSIGN_OR_RETURN(TiledHloComputation tiled_computation,
                   TileFusionFromBlockParameters(
                       *fusion_adaptor, block_level_parameters,
                       enable_same_shape_multi_output_fusion, &mlir_context));
  VLOG(3) << "tiling space: " << tiled_computation.tiling_space().ToString();
  tiled_computation.Simplify();
  tiled_computation.SortInstructionsPostOrder();
  if (Decision constraints = VerifyTritonConstraints(
          tiled_computation, device_info,
          block_level_parameters.effective_num_tiles_per_pid());
      !constraints) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Triton constraints violated during codegen: ", constraints.Explain()));
  }
  VLOG(4) << "tiled computation: " << tiled_computation.ToString();
  return xtile::EmitXTileModule(
      fn_name, fusion, tiled_computation, mlir_context, collective_spec,
      std::make_optional(device_info.gpu_compute_capability()),
      block_level_parameters.effective_num_tiles_per_pid(), /*is_cpu=*/false,
      num_pids, block_level_parameters.effective_group_size());
}

absl::StatusOr<TritonKernelSource> ParseTritonModule(
    absl::string_view ir, absl::string_view call_name,
    absl::string_view kernel_name, mlir::MLIRContext& mlir_context) {
  VLOG(3) << "Generating: " << kernel_name;

  mlir::OwningOpRef<mlir::ModuleOp> triton_module;
  {
    mlir::BaseScopedDiagnosticHandler diagnostic_handler(&mlir_context);
    triton_module = mlir::parseSourceString<mlir::ModuleOp>(ir, &mlir_context);
    if (!triton_module) {
      return absl::InvalidArgumentError(
          absl::StrCat("Failed to parse Triton module: ",
                       diagnostic_handler.ConsumeStatus().message(),
                       "\ninput ir: \"", absl::CHexEscape(ir), "\""));
    }
  }

  auto triton_fn = triton_module->lookupSymbol<mlir::triton::FuncOp>(call_name);
  TF_RET_CHECK(triton_fn) << "Call name not found in the Triton module: "
                          << call_name;
  triton_fn.setName(kernel_name);

  return TritonKernelSource(std::move(triton_module));
}

absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>>
ir_emitter_triton_internal::CreateXTileModule(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const se::DeviceDescription& device_info,
    const BlockLevelParameters& block_level_parameters,
    MLIRContext& mlir_context, int64_t* absl_nullable num_pids) {
  ABSL_RETURN_IF_ERROR(CheckAtLeastAmpere(device_info.gpu_compute_capability()));

  const DebugOptions& debug_options =
      fusion.GetModule()->config().debug_options();
  bool enable_same_shape_multi_output_fusion =
      debug_options
          .xla_gpu_experimental_enable_same_shape_multi_output_fusion();

  LoadMlirDialectsForTriton(mlir_context);

  const HloComputation* hlo_computation =
      fusion.fused_instructions_computation();

  std::string fusion_kind(kTritonFusionKind);
  if (fusion.has_backend_config()) {
    auto backend_config = fusion.backend_config<GpuBackendConfig>();
    if (backend_config.ok()) {
      fusion_kind = backend_config->fusion_backend_config().kind();
    }
  }

  if (fusion_kind == kTritonGemmFusionKind) {
    return Internal(
        "Attempted to emit a GEMM fusion through the legacy Triton "
        "emitter, but it has been deleted. This is a bug.");
  }

  // TODO(bchetioui,pifon): this list should be consolidated; why do we need so
  // many different fusion kinds?
  const std::vector<absl::string_view> kSupportedFusionKinds = {
      kTritonFusionKind,
      kTritonNestedGemmFusionKind,
      kTritonCollectiveFusionKind,
  };

  if (!absl::c_linear_search(kSupportedFusionKinds, fusion_kind)) {
    return Internal("Unsupported fusion kind: %s", fusion_kind);
  }

  xtile::CollectiveEntrySpec collective_spec;
  if (fusion_kind == kTritonCollectiveFusionKind) {
    ABSL_ASSIGN_OR_RETURN(CollectiveCodegenInfo info,
                     BuildCollectiveCodegenInfo(fusion));
    collective_spec = std::move(info.entry_spec);
  }

  ABSL_RETURN_IF_ERROR(ValidateComplexUseInTritonFusion(*hlo_computation));
  ABSL_RETURN_IF_ERROR(ValidateF4UseInTritonFusion(*hlo_computation));
  ABSL_RETURN_IF_ERROR(ValidateFmaUseInTritonFusion(
      *hlo_computation, device_info.gpu_compute_capability()));
  return TileAndEmitXTileModule(
      fn_name, fusion, device_info, block_level_parameters, collective_spec,
      mlir_context, enable_same_shape_multi_output_fusion, num_pids);
}

absl::StatusOr<TritonKernelSource> CreateTritonModule(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const se::DeviceDescription& device_info,
    const BlockLevelParameters& block_level_parameters,
    MLIRContext& mlir_context, int64_t* absl_nullable num_pids) {
  const DebugOptions& debug_options =
      fusion.GetModule()->config().debug_options();
  const HloComputation* hlo_computation =
      fusion.fused_instructions_computation();
  ABSL_ASSIGN_OR_RETURN(mlir::OwningOpRef<mlir::ModuleOp> triton_module,
                   ir_emitter_triton_internal::CreateXTileModule(
                       fn_name, fusion, device_info, block_level_parameters,
                       mlir_context, num_pids));

  if (DumpingEnabledForHloModule(*hlo_computation->parent()) &&
      DumpingEnabledForEmitter("triton-fusion", debug_options)) {
    auto suffix = absl::StrCat(fusion.name(), ".before_validation.ttir.txt");
    DumpToFileInDirOrStdout(*hlo_computation->parent(), "", suffix,
                            GetModuleIrString(triton_module.get()));
    std::string fusion_suffix = absl::StrCat(fusion.name(), ".hlo");
    DumpToFileInDirOrStdout(
        *hlo_computation->parent(), "", fusion_suffix,
        ExtractInstructionIntoNewModule(fusion)->ToString());
  }

  ABSL_RETURN_IF_ERROR(ir_emitter_triton_internal::LowerXTileToTriton(
      triton_module.get(), mlir_context, fusion, device_info,
      block_level_parameters));

  VLOG(5) << GetModuleIrString(triton_module.get());
  if (DumpingEnabledForHloModule(*hlo_computation->parent()) &&
      DumpingEnabledForEmitter("triton-fusion", debug_options)) {
    std::string suffix = absl::StrCat(fusion.name(), ".ttir.txt");
    DumpToFileInDirOrStdout(*hlo_computation->parent(), "", suffix,
                            GetModuleIrString(triton_module.get()));
  }

  VLOG(3) << fusion.ToString(HloPrintOptions::ShortParsable());
  VLOG(3) << fusion.fused_instructions_computation()->ToString(
      HloPrintOptions::ShortParsable());

  TritonKernelSource kernel_source(std::move(triton_module));
  kernel_source.set_error_context_provider([&fusion]() -> std::string {
    return absl::StrCat(
        "Fusion: ", fusion.ToString(HloPrintOptions::ShortParsable()),
        "Computation: ",
        fusion.fused_instructions_computation()->ToString(
            HloPrintOptions::ShortParsable()));
  });
  return kernel_source;
}

absl::StatusOr<TritonWrapperResult> TritonWrapper(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const se::GpuComputeCapability& gpu_cc,
    const se::DeviceDescription& device_info,
    const BlockLevelParameters& block_level_parameters,
    const llvm::Triple& target_triple, const std::string& data_layout,
    MLIRContext& mlir_context) {
  ABSL_ASSIGN_OR_RETURN(TritonKernelSource kernel_source,
                   CreateTritonModule(fn_name, fusion, device_info,
                                      block_level_parameters, mlir_context));

  // Forward PDL launch annotation from HLO to MLIR.
  if (frontend::DoesPdlLaunch(fusion)) {
    kernel_source.module()->setAttr(frontend::kXlaPdlLaunch,
                                    mlir::UnitAttr::get(&mlir_context));
  }

  return CompileTritonToLLVM(fn_name, *fusion.GetModule(), device_info,
                             block_level_parameters, target_triple, data_layout,
                             std::move(kernel_source), mlir_context,
                             /*is_xla_fusion=*/true);
}

absl::StatusOr<TritonKernelSource> LowerTritonToLlvmDialect(
    absl::string_view kernel_name, const HloModule& hlo_module,
    const se::DeviceDescription& device_info,
    const BlockLevelParameters& block_level_parameters,
    TritonKernelSource triton_source, mlir::MLIRContext& mlir_context,
    bool is_xla_fusion) {
  const se::GpuComputeCapability& gpu_cc = device_info.gpu_compute_capability();
  ABSL_RETURN_IF_ERROR(CheckAtLeastAmpere(gpu_cc));

  const HloModuleConfig& hlo_config = hlo_module.config();

  bool should_verify =
      (hlo_config.debug_options().xla_gpu_llvm_verification_level() >= 1);
  if constexpr (tsl::kIsDebugBuild) {
    should_verify = true;
  }

  mlir_context.printOpOnDiagnostic(should_verify || VLOG_IS_ON(5));
  std::optional<mlir::ScopedDiagnosticHandler> diag_handler;
  if (VLOG_IS_ON(5)) {
    diag_handler.emplace(&mlir_context, [](mlir::Diagnostic& diag) {
      VLOG(5) << "MLIR Diagnostic: " << diag.str();
      return mlir::failure();
    });
  }

  mlir::PassManager pm(&mlir_context);
  EnableIRPrintingIfRequested(pm, &mlir_context, hlo_module, kernel_name,
                              "triton-to-llvm");
  pm.enableVerifier(should_verify);
  int num_warps = block_level_parameters.num_warps;
  int num_ctas = block_level_parameters.num_ctas;
  int num_stages = block_level_parameters.num_stages;
  if (num_warps <= 0 || num_ctas <= 0 || num_stages <= 0) {
    return absl::FailedPreconditionError(absl::StrCat(
        "(num_warps, num_ctas, num_stages) must be positive, but got: (",
        num_warps, ", ", num_ctas, ", ", num_stages, ")"));
  }
  if (num_ctas > 1) {
    // CUDA thread block clusters exist on sm_90+ with a portable maximum of 8
    // CTAs (larger cluster sizes are non-portable and can fail to launch on
    // smaller GPUs or MIG slices). Triton's CGA layouts split tiles by powers
    // of two, so `num_ctas` must be one.
    constexpr int kMaxPortableClusterSize = 8;
    const auto* cuda_cc = gpu_cc.cuda_compute_capability();
    if (cuda_cc == nullptr || !cuda_cc->IsAtLeastHopper()) {
      return absl::FailedPreconditionError(
          "CTA clusters (num_ctas > 1) require Hopper or newer CUDA GPUs.");
    }
    if (!absl::has_single_bit(static_cast<unsigned int>(num_ctas)) ||
        num_ctas > kMaxPortableClusterSize) {
      return absl::FailedPreconditionError(absl::StrCat(
          "num_ctas must be a power of two <= ", kMaxPortableClusterSize,
          ", but got: ", num_ctas));
    }
  }
  const bool enable_pdl = IsPdlEnabled(hlo_config.debug_options(), gpu_cc);
  CreateTritonXlaPipeline(
      &pm, gpu_cc,
      {
          .rewrite_int4 = is_xla_fusion,
          .allow_tma = block_level_parameters.is_tma_allowed,
          .num_stages = num_stages,
          .warp_specialization_allowed =
              block_level_parameters.is_warp_specialization_allowed,
          .enable_pdl = enable_pdl,
          .poison_oob_loads =
              hlo_config.debug_options()
                  .xla_gpu_unsupported_triton_poison_oob_loads(),
      });

  CreateTritonPipeline(&pm, gpu_cc, num_warps, num_ctas, num_stages,
                       block_level_parameters.mfma_size,
                       block_level_parameters.kpack);

  // Triton generates pointers to the global address space, while XLA needs a
  // kernel signature with pointers to the generic address space.
  pm.addPass(mlir::triton::xla::createGeneralizeKernelSignaturePass());
  // llvm::Linker::linkModules() segfaults if we don't strip locations.
  pm.addPass(mlir::createStripDebugInfoPass());

  const auto& error_ctx_provider = triton_source.error_context_provider();
  // Register handler to capture LLVM-level fatal errors
  XlaScopedFatalErrorHandler fatal_error_handler([&error_ctx_provider](
                                                     absl::string_view reason) {
    std::string error_ctx = error_ctx_provider ? error_ctx_provider() : "";
    LOG(ERROR) << "LLVM Fatal Error while compiling Triton kernel: " << reason
               << " Context: " << error_ctx;
  });

  if (failed(pm.run(triton_source.module()))) {
    std::string error_ctx = error_ctx_provider ? error_ctx_provider() : "";
    return absl::InternalError(absl::StrFormat(
        "Failed to compile Triton kernel. Context: [%s]", error_ctx));
  }

  const int64_t shared_mem_bytes =
      triton_source.module()
          ->getAttrOfType<mlir::IntegerAttr>("ttg.shared")
          .getInt();
  VLOG(2) << "Shared memory usage: " << shared_mem_bytes << " B";
  if (shared_mem_bytes > device_info.shared_memory_per_block_optin()) {
    std::string error_ctx = error_ctx_provider ? error_ctx_provider() : "";
    return absl::ResourceExhaustedError(absl::StrFormat(
        "Shared memory size limit exceeded: requested %d, "
        "available: %d, context: [%s]",
        shared_mem_bytes, device_info.shared_memory_per_block_optin(),
        error_ctx));
  }

  if (auto* cuda_cc = gpu_cc.cuda_compute_capability();
      cuda_cc != nullptr && cuda_cc->HasTcgen05()) {
    // https://docs.nvidia.com/cuda/parallel-thread-execution/#tensor-memory
    constexpr int kTensorMemoryColumns = 512;
    const int tensor_mem_columns =
        triton_source.module()
            ->getAttrOfType<mlir::IntegerAttr>("ttg.tensor_memory_size")
            .getInt();
    if (tensor_mem_columns > 0) {
      VLOG(2) << "Tensor memory usage: " << tensor_mem_columns << " columns";
    }
    if (tensor_mem_columns > kTensorMemoryColumns) {
      return absl::ResourceExhaustedError(absl::StrFormat(
          "Tensor memory size limit exceeded: requested %d, available: %d",
          tensor_mem_columns, kTensorMemoryColumns));
    }
  }

  return triton_source;
}

absl::StatusOr<TritonWrapperResult> CompileTritonToLLVM(
    absl::string_view kernel_name, const HloModule& hlo_module,
    const se::DeviceDescription& device_info,
    const BlockLevelParameters& block_level_parameters,
    const llvm::Triple& target_triple, const std::string& data_layout,
    TritonKernelSource triton_source, mlir::MLIRContext& mlir_context,
    bool is_xla_fusion) {
  ABSL_ASSIGN_OR_RETURN(
      triton_source,
      LowerTritonToLlvmDialect(kernel_name, hlo_module, device_info,
                               block_level_parameters, std::move(triton_source),
                               mlir_context, is_xla_fusion));

  auto llvm_context = std::make_unique<llvm::LLVMContext>();
  const se::GpuComputeCapability& gpu_cc = device_info.gpu_compute_capability();
  // On ROCm, Triton allocates all shared memory (LDS) statically via an
  // internal `global_smem` array in addrspace(3), so dynamic shared memory at
  // kernel launch must be 0 to avoid double-allocating LDS.
  const int64_t shared_mem_bytes =
      gpu_cc.IsRocm() ? 0
                      : triton_source.module()
                            ->getAttrOfType<mlir::IntegerAttr>("ttg.shared")
                            .getInt();
  const HloModuleConfig& hlo_config = hlo_module.config();

  bool should_verify =
      (hlo_config.debug_options().xla_gpu_llvm_verification_level() >= 1);
  if constexpr (tsl::kIsDebugBuild) {
    should_verify = true;
  }
  const bool enable_pdl = IsPdlEnabled(hlo_config.debug_options(), gpu_cc);

  int64_t global_scratch_memory_size = 0;
  if (auto attr = triton_source.module()->getAttrOfType<mlir::IntegerAttr>(
          "ttg.global_scratch_memory_size")) {
    global_scratch_memory_size = attr.getInt();
  }
  VLOG(2) << "Global scratch memory usage: " << global_scratch_memory_size
          << " B";
  if (is_xla_fusion && global_scratch_memory_size > 0) {
    return absl::ResourceExhaustedError(absl::StrFormat(
        "Global scratch memory is not supported for XLA Triton fusions "
        "(requested %d B).",
        global_scratch_memory_size));
  }

  std::vector<llvm::Metadata*> captured_nvvm_annotations;
  std::unique_ptr<llvm::Module> ll_triton_module;

  ABSL_ASSIGN_OR_RETURN(
      ll_triton_module,
      TranslateLLVMToLLVMIR(llvm_context.get(), triton_source.module()));

  XLA_VLOG_LINES(5, llvm_ir::DumpToString(ll_triton_module.get()));
  if (should_verify) {
    VerifyModule(*ll_triton_module);
  }

  // Apply ROCm-specific waves_per_eu attribute if set.
  if (gpu_cc.IsRocm() && block_level_parameters.waves_per_eu > 0) {
    if (auto* fn = ll_triton_module->getFunction(kernel_name)) {
      std::string waves_attr =
          absl::StrCat(block_level_parameters.waves_per_eu, ", ",
                       block_level_parameters.waves_per_eu);
      fn->addFnAttr("amdgpu-waves-per-eu", waves_attr);
    }
  }

  // Integrate LLVM matmul kernel into XLA's LLVM module.
  captured_nvvm_annotations =
      xgt::ExtractNvvmAnnotations(ll_triton_module.get());
  ll_triton_module->setDataLayout(data_layout);
  ll_triton_module->setTargetTriple(target_triple);
  // Use override flag because libdevice functions can be present in both.
  XLA_VLOG_LINES(5, llvm_ir::DumpToString(ll_triton_module.get()));
  if (should_verify) {
    VerifyModule(*ll_triton_module);
  }

  SmallVector<mlir::LLVM::LLVMFuncOp> func_ops;
  for (auto func : triton_source.module().getOps<mlir::LLVM::LLVMFuncOp>()) {
    // Custom calls will also match to LLVMFuncOp, so we are only interested in
    // the entry function.
    if (func.getName().str() == kernel_name) {
      func_ops.push_back(func);
    }
  }
  CHECK_EQ(func_ops.size(), 1)
      << "Expected a single LLVMFuncOp in the module for the entry function.";
  mlir::LLVM::LLVMFuncOp func_op = func_ops[0];

  ABSL_ASSIGN_OR_RETURN(se::ThreadDim thread_dims,
                   xgt::ExtractThreadDims(triton_source.module(), func_op));
  ABSL_ASSIGN_OR_RETURN(stream_executor::gpu::TmaMetadata tma_metadata,
                   xgt::ExtractTmaMetadata(func_op));

  // Propagate the following extracted information from the Triton module:
  // - TMA metadata.
  // - Total threads per block. Computed from module attributes.
  // - Captured NVVM annotations.
  TritonWrapperResult result = {
      shared_mem_bytes,
      global_scratch_memory_size,
      tma_metadata,
      thread_dims,
      enable_pdl,
      captured_nvvm_annotations,
      LlvmKernelSource{std::move(llvm_context), std::move(ll_triton_module)}};
  return result;
}

namespace ir_emitter_triton_internal {
absl::Status LowerXTileToTriton(
    mlir::ModuleOp xtile_dialect_module, mlir::MLIRContext& mlir_context,
    const HloFusionInstruction& fusion,
    const se::DeviceDescription& device_info,
    const BlockLevelParameters& block_level_parameters) {
  {
    const HloModule& hlo_module = *fusion.GetModule();
    // Convert xTile ops to Triton ops.
    mlir::PassManager pm(&mlir_context);
    EnableIRPrintingIfRequested(pm, &mlir_context, hlo_module, fusion.name(),
                                "xtile-to-triton");
    // Disable verifier because the Triton code may be invalid due to the
    // unsupported types.
    pm.enableVerifier(/*enabled=*/false);
    pm.addNestedPass<xtile::EntryFuncOp>(xtile::createLowerConcatenatePass());
    pm.addPass(xtile::createLowerBatchPass());
    pm.addPass(mlir::triton::xla::createTensorLowerToTritonPass());
    pm.addPass(xtile::createStablehloLowerToArithPass());
    pm.addPass(mlir::triton::xla::createArithFP8ConversionToTritonPass());
    pm.addPass(xtile::createLegalizeUnsignedIntegersAsSignlessPass());
    mlir::triton::xla::StableHLOLowerToTritonPassOptions stablehlo_options;
    stablehlo_options.warp_specialization_allowed_ =
        block_level_parameters.is_warp_specialization_allowed;
    pm.addPass(
        mlir::triton::xla::createStableHLOLowerToTritonPass(stablehlo_options));
    pm.addPass(xtile::createLegalizeI1StoragePass());
    pm.addPass(xtile::createConvertElementwise0DTensorToScalarPass());
    pm.addPass(mlir::triton::xla::createXTileLowerToTritonPass());
    pm.addPass(
        mlir::triton::xla::createTritonXLAFoldReshapeAroundForLoopPass());

    absl::string_view triple = device_info.gpu_compute_capability().IsRocm()
                                   ? "amdgcn-unknown-unknown"
                                   : "nvptx64-unknown-unknown";
    mlir::triton::xla::TritonXLAMathToLibdevicePassOptions math_options;
    math_options.triple_string_ = std::string(triple);
    pm.addPass(
        mlir::triton::xla::createTritonXLAMathToLibdevicePass(math_options));

    pm.addPass(mlir::triton::xla::createTritonXLAConvertUnsupportedTypesPass());
    tsl::StatusScopedDiagnosticHandler diagnostic_handler(&mlir_context);
    if (absl::Status status =
            diagnostic_handler.consumeStatus(pm.run(xtile_dialect_module));
        !status.ok()) {
      return CreateInternalError(
          "Failed to lower from shared dialect to Triton.", fusion,
          xtile_dialect_module);
    }
  }

  if (mlir::failed(mlir::verify(xtile_dialect_module))) {
    return CreateInternalError("Failed to verify Triton module for fusion:",
                               fusion, xtile_dialect_module);
  }
  mlir::PassManager pm(&mlir_context);
  EnableIRPrintingIfRequested(pm, &mlir_context, *fusion.GetModule(),
                              fusion.name(), "canonicalize-cse");
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  if (mlir::failed(pm.run(xtile_dialect_module))) {
    return CreateInternalError("Failed to create Triton module for fusion:",
                               fusion, xtile_dialect_module);
  }
  return absl::OkStatus();
}

}  // namespace ir_emitter_triton_internal

}  // namespace xla::gpu
