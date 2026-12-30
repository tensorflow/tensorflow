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
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ComplexToStandard/ComplexToStandard.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/LLVMIR/Transforms/Passes.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/NVVM/NVVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/ROCDL/ROCDLToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"
#include "stablehlo/transforms/Passes.h"
#include "xla/backends/gpu/codegen/emitters/ir/xla_gpu_ops.h"
#include "xla/backends/gpu/codegen/emitters/nontemporal_hints.h"
#include "xla/backends/gpu/codegen/emitters/transforms/lower_to_llvm.h"
#include "xla/backends/gpu/codegen/emitters/transforms/nontemporal_hint_targets.h"
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h"
#include "xla/backends/gpu/codegen/fusion_emitter.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/codegen/kernel_compiler.h"
#include "xla/backends/gpu/codegen/kernels/custom_kernel.h"
#include "xla/backends/gpu/codegen/kernels/ptx_custom_kernel.h"
#include "xla/backends/gpu/codegen/pdl_utils.h"
#include "xla/backends/gpu/codegen/target_util.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/target_lowering/ptx_version_util.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"
#include "xla/backends/gpu/thunk_emitter/thunk_emitter_context.h"
#include "xla/codegen/emitters/computation_fingerprint.h"
#include "xla/codegen/emitters/computation_partitioner.h"
#include "xla/codegen/emitters/elemental_hlo_to_mlir.h"
#include "xla/codegen/emitters/ir/xla_dialect.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/kernel_api_builder.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/emitters/transforms/pass_pipelines.h"
#include "xla/codegen/emitters/transforms/passes.h"
#include "xla/codegen/ir_printing.h"
#include "xla/codegen/llvm_kernel_source.h"
#include "xla/codegen/mlir_kernel_source.h"
#include "xla/frontend_attributes.h"
#include "xla/future.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_analysis.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/primitive_util.h"
#include "xla/runtime/work_dimensions.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/dump.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/tsl/framework/mlir/status_scoped_diagnostic_handler.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/platform.h"

namespace xla::gpu {
namespace {

using llvm::SmallVector;
using mlir::MLIRContext;
using mlir::Value;
using mlir::func::FuncOp;

void AddRanges(llvm::Function* func, const LaunchDimensions& launch_dims,
               llvm::Module* module) {
  for (auto& block : *func) {
    for (auto& instr : block) {
      if (auto* call = llvm::dyn_cast<llvm::CallInst>(&instr)) {
        if (auto* callee = call->getCalledFunction()) {
          switch (callee->getIntrinsicID()) {
            case llvm::Intrinsic::nvvm_read_ptx_sreg_tid_x:
            case llvm::Intrinsic::amdgcn_workitem_id_x:
              llvm_ir::AddRangeMetadata(
                  0, launch_dims.thread_counts_per_block().x, call, module);
              break;
            case llvm::Intrinsic::nvvm_read_ptx_sreg_tid_y:
            case llvm::Intrinsic::amdgcn_workitem_id_y:
              llvm_ir::AddRangeMetadata(
                  0, launch_dims.thread_counts_per_block().y, call, module);
              break;
            case llvm::Intrinsic::nvvm_read_ptx_sreg_tid_z:
            case llvm::Intrinsic::amdgcn_workitem_id_z:
              llvm_ir::AddRangeMetadata(
                  0, launch_dims.thread_counts_per_block().z, call, module);
              break;
            case llvm::Intrinsic::nvvm_read_ptx_sreg_ctaid_x:
            case llvm::Intrinsic::amdgcn_workgroup_id_x:
              llvm_ir::AddRangeMetadata(0, launch_dims.block_counts().x, call,
                                        module);
              break;
            case llvm::Intrinsic::nvvm_read_ptx_sreg_ctaid_y:
            case llvm::Intrinsic::amdgcn_workgroup_id_y:
              llvm_ir::AddRangeMetadata(0, launch_dims.block_counts().y, call,
                                        module);
              break;
            case llvm::Intrinsic::nvvm_read_ptx_sreg_ctaid_z:
            case llvm::Intrinsic::amdgcn_workgroup_id_z:
              llvm_ir::AddRangeMetadata(0, launch_dims.block_counts().z, call,
                                        module);
              break;
          }
        }
      }
    }
  }
}

absl::Status RunPassPipeline(mlir::ModuleOp module, const HloModule& hlo_module,
                             mlir::PassManager& pm,
                             absl::string_view entry_function_name) {
  bool should_dump_mlir_passes = ShouldLogMLIRFusionPasses(&hlo_module);

  std::string mlir_passes_dump_result;
  llvm::raw_string_ostream log_stream(mlir_passes_dump_result);

  if (should_dump_mlir_passes) {
    module.getContext()->disableMultithreading();

    auto print_always = [](mlir::Pass*, mlir::Operation*) { return true; };
    pm.enableIRPrinting(/*shouldPrintBeforePass=*/print_always,
                        /*shouldPrintAfterPass=*/print_always,
                        /*printModuleScope=*/true,
                        /*printAfterOnlyOnChange=*/false,
                        /*printAfterOnlyOnFailure=*/true, log_stream,
                        /*opPrintingFlags=*/{});
    pm.printAsTextualPipeline(log_stream);
    log_stream.write("\n\n", 2);
  }

  tsl::StatusScopedDiagnosticHandler diagnostic_handler(module.getContext());
  (void)pm.run(module);

  if (should_dump_mlir_passes) {
    DumpToFileInDirOrStdout(
        hlo_module, "", absl::StrCat(entry_function_name, ".mlir-passes.log"),
        mlir_passes_dump_result);
  }
  return diagnostic_handler.consumeStatus();
}

// Prints mlir diagnostic messages to VLOG level 2.
mlir::LogicalResult DiagnosticHandler(mlir::Diagnostic& diag) {
  VLOG(2) << diag.str();
  return mlir::failure();
}

}  // namespace

std::unique_ptr<mlir::MLIRContext> CreateMlirContext() {
  // Disable MLIR multi-threading to prevent creating too many threads when
  // compiling XLA executables concurrently (e.g. during auto-tuning).
  auto mlir_context = std::make_unique<mlir::MLIRContext>(
      mlir::MLIRContext::Threading::DISABLED);
  // Constructing MLIRContext with Threading::DISABLED does not disable
  // threading on affineUniquer (which is default-constructed with threading
  // enabled). Explicitly calling disableMultithreading() disables locking on
  // affineUniquer as well.
  mlir_context->disableMultithreading();
  RegisterSymbolicExprStorage(mlir_context.get());
  mlir_context->getDiagEngine().registerHandler(DiagnosticHandler);
  return mlir_context;
}

absl::StatusOr<MlirKernelSource> MlirKernelEmitter::Emit(
    mlir::MLIRContext* mlir_context, const HloFusionInstruction& fusion,
    const std::string& entry_function_name,
    const BufferAssignment* buffer_assignment,
    emitters::KernelArguments::Options kernel_arguments_options) const {
  ABSL_ASSIGN_OR_RETURN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      CreateMLIRModule(*mlir_context, fusion, entry_function_name,
                       buffer_assignment, kernel_arguments_options));
  return MlirKernelSource(nullptr, std::move(module));
}

/* static */ std::array<uint64_t, 2>
MlirKernelEmitter::MaybeSplitGridDimensionX(uint64_t num_threads_x,
                                            uint64_t num_blocks_x,
                                            const se::DeviceDescription& info) {
  const se::BlockDim& limit = info.block_dim_limit();
  constexpr uint64_t rocm_limit = std::numeric_limits<uint32_t>::max();

  bool is_rocm = info.gpu_compute_capability().IsRocm();
  // Add an extra condition for ROCM backend
  if (num_blocks_x <= limit.x &&
      (!is_rocm || num_blocks_x * num_threads_x <= rocm_limit)) {
    return {num_blocks_x, 1};
  }

  uint64_t dimx = 0, dimy = 0;
  // We assume that num_blocks_x is most likely of the form: 2^N * K
  for (uint64_t nzeros = 1; nzeros < 64u; nzeros++) {
    dimy = 1ULL << nzeros;
    if (dimy > limit.y) {
      // We could not find the proper power-of-two dim Y => use max gridY
      dimy = limit.y;
      dimx = CeilOfRatio(num_blocks_x, dimy);
      break;
    }
    // num_blocks_x might not be divided evenly by dimy, so we round up.
    dimx = (num_blocks_x + dimy - 1) >> nzeros;
    if (dimx <= limit.x) {
      // We have an extra requirement on ROCM to check
      if (!is_rocm || dimx * num_threads_x <= rocm_limit) {
        break;
      }
    }
  }
  VLOG(1) << num_blocks_x << " splitting as: " << dimx << "x" << dimy
          << " wasted blocks: " << (dimx * dimy - num_blocks_x);
  return {dimx, dimy};
}

/* static */ LaunchDimensions MlirKernelEmitter::MaybeSplitLaunchDimensionsX(
    const LaunchDimensions& dims, const se::DeviceDescription& info) {
  const se::BlockDim& blocks = dims.block_counts();
  std::array<uint64_t, 2> split_x = MaybeSplitGridDimensionX(
      dims.thread_counts_per_block().x, blocks.x, info);
  if (split_x[0] == blocks.x) {
    return dims;
  }
  CHECK_EQ(blocks.z, 1) << "Unable to split launch dimensions";
  return LaunchDimensions(se::BlockDim(split_x[0], split_x[1], blocks.y),
                          dims.thread_counts_per_block());
}

Value MlirKernelEmitter::EmitWorkGroupId(mlir::ImplicitLocOpBuilder& builder,
                                         WorkGroupDimension dim) const {
  const auto counts = launch_dimensions().block_counts();
  int64_t count = dim == WorkGroupDimension::x   ? counts.x
                  : dim == WorkGroupDimension::y ? counts.y
                                                 : counts.z;
  auto block_id = WorkGroupIdOp::create(builder, dim);
  block_id->setAttr("xla.range", builder.getIndexArrayAttr({0, count - 1}));
  return block_id;
}

namespace {

Value EmitBlockIdForLaunch(mlir::ImplicitLocOpBuilder& builder,
                           const LaunchDimensions& launch_dims, int dim) {
  const auto counts = launch_dims.block_counts();
  int64_t count = dim == 0 ? counts.x : dim == 1 ? counts.y : counts.z;
  auto block_id = mlir::gpu::BlockIdOp::create(
      builder, static_cast<mlir::gpu::Dimension>(dim));
  block_id->setAttr("xla.range", builder.getIndexArrayAttr({0, count - 1}));
  return block_id;
}

Value EmitThreadIdForLaunch(mlir::ImplicitLocOpBuilder& builder,
                            const LaunchDimensions& launch_dims, int dim) {
  const auto counts = launch_dims.thread_counts_per_block();
  int64_t count = dim == 0 ? counts.x : dim == 1 ? counts.y : counts.z;
  auto thread_id = mlir::gpu::ThreadIdOp::create(
      builder, static_cast<mlir::gpu::Dimension>(dim));
  thread_id->setAttr("xla.range", builder.getIndexArrayAttr({0, count - 1}));
  return thread_id;
}

}  // namespace

Value MlirKernelEmitter::EmitBlockId(mlir::ImplicitLocOpBuilder& builder,
                                     int dim) const {
  return EmitBlockIdForLaunch(builder, launch_dimensions(), dim);
}

Value MlirKernelEmitter::EmitThreadId(mlir::ImplicitLocOpBuilder& builder,
                                      int dim) const {
  return EmitThreadIdForLaunch(builder, launch_dimensions(), dim);
}

llvm::SmallVector<Value> MlirKernelEmitter::EmitThreadAndBlockIds(
    mlir::ImplicitLocOpBuilder& builder, const LaunchDimensions& launch_dims) {
  auto& b = builder;
  return {EmitThreadIdForLaunch(b, launch_dims, 0),
          EmitThreadIdForLaunch(b, launch_dims, 1),
          EmitThreadIdForLaunch(b, launch_dims, 2),
          EmitBlockIdForLaunch(b, launch_dims, 0),
          EmitBlockIdForLaunch(b, launch_dims, 1),
          EmitBlockIdForLaunch(b, launch_dims, 2)};
}

llvm::SmallVector<Value> MlirKernelEmitter::EmitThreadAndBlockIds(
    mlir::ImplicitLocOpBuilder& builder) const {
  return EmitThreadAndBlockIds(builder, launch_dimensions());
}

absl::Status AnnotateMlirKernelLlvmModule(
    const se::DeviceDescription& gpu_device_info,
    const LaunchDimensions& launch_dims, absl::string_view kernel_name,
    absl::string_view data_layout, const llvm::Triple& target_triple,
    llvm::Module* module) {
  llvm::Function* kernel_func = module->getFunction(kernel_name);
  TF_RET_CHECK(kernel_func != nullptr)
      << "Kernel " << kernel_name << " not found in LLVM module";
  for (llvm::Function& func : *module) {
    if (!func.isDeclaration()) {
      AddRanges(&func, launch_dims, module);
    }
  }
  module->setDataLayout(data_layout);
  module->setTargetTriple(target_triple);
  llvm::IRBuilder<> builder(module->getContext());
  AnnotateFunctionAsGpuKernel(module, kernel_func, &builder);
  return AnnotateKernelLaunchDimensions(gpu_device_info, launch_dims,
                                        kernel_func, module);
}

namespace {

// Whether the ROCm non-temporal hints are enabled and `device` gets some.
bool NontemporalHintsEnabled(const HloFusionInstruction& fusion,
                             const se::DeviceDescription& device) {
  if (!fusion.GetModule()
           ->config()
           .debug_options()
           .xla_gpu_enable_nontemporal_hints()) {
    return false;
  }
  const NontemporalHintTargets targets =
      GetNontemporalHintTargets(device.gpu_compute_capability());
  return targets.loads || targets.stores;
}

}  // namespace

AsyncThunkSequence MlirKernelFusion::Emit(
    ThunkEmitterContext& thunk_emitter_context,
    const HloFusionInstruction& fusion) const {
  VLOG(4) << "Fusion: " << fusion.fused_instructions_computation()->ToString();
  const bool use_pdl =
      IsPdlEnabled(fusion.GetModule()->config().debug_options(),
                   thunk_emitter_context.gpu_compute_capability());
  // Under PDL, CUDA can launch this kernel before a predecessor's global stores
  // finish draining even without explicit `launch_dependents`, so non-read-only
  // operands cannot use non-coherent (`ld.global.nc`) loads.
  const emitters::KernelArguments::Options arg_options{
      .require_readonly_for_invariance = use_pdl};
  ABSL_ASSIGN_OR_RETURN(emitters::KernelArguments args,
                   emitters::KernelArguments::Create(
                       thunk_emitter_context.buffer_assignment(),
                       GetDefaultBufferAlignment(), &fusion, arg_options));
  std::string discriminator = "MlirKernelFusion";
  if (frontend::DoesPdlLaunch(fusion)) {
    absl::StrAppend(&discriminator, ",pdl_launch");
  }
  // The hints depend on which operands other instructions read, which the
  // fused computation and the arguments do not capture.
  if (NontemporalHintsEnabled(fusion,
                              thunk_emitter_context.gpu_device_info())) {
    absl::StrAppend(&discriminator, ",nontemporal_hints,read_elsewhere=");
    for (bool read_elsewhere : ComputeReadElsewhere(
             fusion,
             &thunk_emitter_context.buffer_assignment().dataflow_analysis())) {
      discriminator += read_elsewhere ? '1' : '0';
    }
  }
  std::string fingerprint = emitters::GetComputationFingerprint(
      fusion.fused_instructions_computation(), args.args(), discriminator);
  auto [future_entry, cached] =
      thunk_emitter_context.kernel_cache().GetWithStatus(
          fingerprint, args, [&]() -> xla::Future<KernelReuseCache::Entry> {
            std::string kernel_name =
                thunk_emitter_context.GetSanitizedUniqueName(
                    std::string(fusion.name()));
            BorrowedMlirContext borrowed_context =
                thunk_emitter_context.BorrowMlirContext();
            ABSL_ASSIGN_OR_RETURN(
                MlirKernelSource source,
                EmitMlirSource(thunk_emitter_context.gpu_device_info(), fusion,
                               kernel_name,
                               &thunk_emitter_context.buffer_assignment(),
                               **borrowed_context));
            GpuKernelSpec spec(kernel_name, launch_dimensions(), args,
                               /*scratch_bytes=*/std::nullopt, use_pdl);
            MlirKernelDefinition kernel_def(spec, std::move(source));
            return thunk_emitter_context.kernel_compiler()
                ->CompileToTargetBinary(std::move(kernel_def), fingerprint,
                                        std::move(borrowed_context),
                                        *fusion.GetModule(),
                                        emitter_->unroll_factor())
                .Map([spec =
                          std::move(spec)](std::vector<uint8_t> cubin) mutable {
                  KernelReuseCache::Entry entry{
                      std::string{spec.name()}, spec.launch_dimensions(),
                      /*shmem_bytes=*/0,
                      std::make_shared<const std::vector<uint8_t>>(
                          std::move(cubin))};
                  entry.use_pdl = spec.use_pdl();
                  return entry;
                });
          });
  Thunk::ThunkInfo thunk_info = Thunk::ThunkInfo::WithProfileAnnotation(
      &fusion, thunk_emitter_context.GetNextThunkId());
  bool kernel_cached = cached;
  return future_entry.Map(
      [&fusion, thunk_info = std::move(thunk_info), kernel_cached,
       devices_in_process =
           thunk_emitter_context.gpu_topology().num_devices_per_process()](
          const KernelReuseCache::Kernel& entry) mutable
          -> absl::StatusOr<ThunkSequence> {
        if (kernel_cached) {
          VLOG(3) << "Reuse: " << fusion.name() << " -> " << entry.spec.name();
        }
        ABSL_ASSIGN_OR_RETURN(
            CustomKernel custom_kernel,
            kernel::CreateSharedCubinCustomKernel(entry.spec, entry.binary));

        return ThunkSequence::Of<CustomKernelThunk>(
            thunk_info, std::move(custom_kernel), entry.spec.kernel_arguments(),
            devices_in_process, entry.spec.use_pdl());
      });
}

namespace {

bool IsSupportedGpuFmaType(PrimitiveType type,
                           const se::GpuComputeCapability& gpu_cc) {
  switch (type) {
    case F32:
    case F64:
      return true;
    case F16: {
      if (gpu_cc.IsRocm()) {
        return true;
      }
      const auto* cuda_cc = gpu_cc.cuda_compute_capability();
      return cuda_cc != nullptr && cuda_cc->IsAtLeast(5, 3);
    }
    case BF16: {
      if (const auto* cuda_cc = gpu_cc.cuda_compute_capability()) {
        return cuda_cc->IsAtLeastAmpere();
      }
      if (const auto* rocm_cc = gpu_cc.rocm_compute_capability()) {
        return rocm_cc->gfx1250();
      }
      return false;
    }
    default:
      return false;
  }
}

absl::Status CheckSupportedGpuFmaOps(const HloComputation& computation,
                                     const se::GpuComputeCapability& gpu_cc) {
  for (const HloInstruction* instr : computation.instructions()) {
    if (instr->opcode() == HloOpcode::kFma) {
      PrimitiveType type = instr->shape().element_type();
      if (!IsSupportedGpuFmaType(type, gpu_cc)) {
        return absl::UnimplementedError(
            absl::StrCat("Fma is not supported for element type ",
                         primitive_util::LowercasePrimitiveTypeName(type),
                         " on GPU target ", gpu_cc.ToString()));
      }
    }
    for (const HloComputation* called : instr->called_computations()) {
      ABSL_RETURN_IF_ERROR(CheckSupportedGpuFmaOps(*called, gpu_cc));
    }
  }
  return absl::OkStatus();
}

// Marks xla.piecewise_reads on operand args whose lines a load reads in pieces.
void AnnotatePiecewiseReads(mlir::ModuleOp module,
                            absl::string_view entry_function_name,
                            const HloFusionInstruction& fusion,
                            const se::DeviceDescription& device,
                            const MlirKernelEmitter& emitter,
                            mlir::MLIRContext* mlir_context) {
  const HloFusionAnalysis* analysis = emitter.fusion_analysis();
  auto entry = module.lookupSymbol<mlir::func::FuncOp>(
      llvm::StringRef(entry_function_name.data(), entry_function_name.size()));
  if (!entry) {
    return;
  }
  // Scatter operands have no indexing maps (see ComputeOperandReads).
  const bool has_scatter = absl::c_any_of(
      fusion.fused_instructions(), HloPredicateIsOp<HloOpcode::kScatter>);
  std::vector<const HloInstruction*> operands(fusion.operands().begin(),
                                              fusion.operands().end());
  SymbolicExprContext* symbolic_expr_context =
      GetSymbolicExprContext(mlir_context);
  llvm::SmallVector<IndexingMap, 4> logical_to_linearized =
      MapLogicalToLinearizedPhysicalShape(operands, symbolic_expr_context);
  GroupedByOpIndexingMap thread_id_to_operand;
  const int64_t num_roots =
      analysis != nullptr && !has_scatter ? analysis->fusion_root_count() : 0;
  for (int64_t root = 0; root < num_roots; ++root) {
    const std::optional<std::vector<IndexingMap>> hero_maps =
        emitter.ComputeThreadIdToInputIndexing(root, symbolic_expr_context);
    if (!hero_maps.has_value()) {
      continue;
    }
    GetThreadIdToInputMemoryLayoutsMaps(
        analysis->fusion(), *hero_maps, analysis->fusion_hero(root), operands,
        logical_to_linearized, symbolic_expr_context, thread_id_to_operand);
  }
  mlir::Builder builder(mlir_context);
  const int64_t num_args = entry.getNumArguments();
  for (int64_t i = 0; i < static_cast<int64_t>(operands.size()) && i < num_args;
       ++i) {
    const Shape& shape = operands[i]->shape();
    if (!shape.IsArray()) {
      continue;
    }
    // Byte offsets do not locate sub-byte elements.
    if (primitive_util::IsSubByteNonPredType(shape.element_type())) {
      entry.setArgAttr(i, emitters::kXlaPiecewiseReadsAttr,
                       builder.getUnitAttr());
      continue;
    }
    // Without a map (e.g. epilogue side inputs, scatter) the reads are unknown.
    auto it = thread_id_to_operand.find(operands[i]);
    if (it == thread_id_to_operand.end()) {
      entry.setArgAttr(i, emitters::kXlaPiecewiseReadsAttr,
                       builder.getUnitAttr());
      continue;
    }
    const int64_t element_bytes =
        ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());
    for (const IndexingMap& map : it->second) {
      if (map.IsUndefined() ||
          ReadsLinesInPieces(map, device.threads_per_warp(), element_bytes,
                             ShapeUtil::ByteSizeOf(shape))) {
        entry.setArgAttr(i, emitters::kXlaPiecewiseReadsAttr,
                         builder.getUnitAttr());
        break;
      }
    }
  }
}

}  // namespace

absl::StatusOr<MlirKernelSource> MlirKernelFusion::EmitMlirSource(
    const se::DeviceDescription& device, const HloFusionInstruction& fusion,
    const std::string& entry_function_name,
    const BufferAssignment* buffer_assignment,
    mlir::MLIRContext& mlir_context) const {
  ABSL_RETURN_IF_ERROR(
      CheckSupportedGpuFmaOps(*fusion.fused_instructions_computation(),
                              device.gpu_compute_capability()));

  mlir_context.appendDialectRegistry(MlirKernelEmitter::GetDialectRegistry());
  mlir_context.loadAllAvailableDialects();

  // Under PDL, CUDA can launch this kernel before a predecessor's global stores
  // finish draining even without explicit `launch_dependents`, so non-read-only
  // operands cannot use non-coherent (`ld.global.nc`) loads.
  const emitters::KernelArguments::Options arg_options{
      .require_readonly_for_invariance =
          IsPdlEnabled(fusion.GetModule()->config().debug_options(),
                       device.gpu_compute_capability())};
  ABSL_ASSIGN_OR_RETURN(MlirKernelSource source,
                   emitter_->Emit(&mlir_context, fusion, entry_function_name,
                                  buffer_assignment, arg_options));

  if (frontend::DoesPdlLaunch(fusion)) {
    source.module()->setAttr(frontend::kXlaPdlLaunch,
                             mlir::UnitAttr::get(&mlir_context));
  }

  // Facts for the ROCm non-temporal hints.
  if (NontemporalHintsEnabled(fusion, device)) {
    AnnotateNontemporalHintFacts(source.module(), entry_function_name, fusion,
                                 buffer_assignment != nullptr
                                     ? &buffer_assignment->dataflow_analysis()
                                     : nullptr,
                                 emitter_->WritesOutputsContiguously()
                                     ? OutputContiguity::kContiguous
                                     : OutputContiguity::kNonContiguous);
    if (GetNontemporalHintTargets(device.gpu_compute_capability()).loads) {
      AnnotatePiecewiseReads(source.module(), entry_function_name, fusion,
                             device, *emitter_, &mlir_context);
    }
  }
  return source;
}

absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>>
MlirKernelEmitter::CreateMLIRModule(
    MLIRContext& mlir_context, const HloFusionInstruction& fusion,
    const std::string& entry_function_name,
    const BufferAssignment* buffer_assignment,
    emitters::KernelArguments::Options kernel_arguments_options) const {
  mlir::OwningOpRef<mlir::ModuleOp> module = llvm_ir::CreateMlirModuleOp(
      emitters::GetInstructionLocation(fusion, &mlir_context));

  ABSL_ASSIGN_OR_RETURN(
      mlir::func::FuncOp entry_func,
      emitters::EmitKernelApi(*module, fusion, buffer_assignment,
                              GetDefaultBufferAlignment(), entry_function_name,
                              kernel_arguments_options));
  SetBackendKind(&mlir_context, entry_func, BackendKind::kGpu);

  ABSL_RETURN_IF_ERROR(EmitMlir(module.get(), entry_func, fusion, mlir_context));
  return module;
}

emitters::EpilogueSpecification MlirKernelEmitter::GetEpilogueForOutputIndexing(
    const HloFusionAnalysis& analysis,
    const std::vector<const HloInstruction*>& heroes,
    const std::vector<const HloInstruction*>& roots,
    MLIRContext* mlir_context) const {
  emitters::EpilogueSpecification result;

  absl::flat_hash_map<const HloInstruction*, const HloInstruction*>
      root_to_hero;
  for (auto [root, hero] :
       llvm::zip(analysis.fusion_roots(), analysis.fusion_heroes())) {
    root_to_hero[&root.instruction()] = &hero.instruction();
  }
  absl::flat_hash_map<const HloInstruction*, int> root_to_index;
  for (auto [index, root] : llvm::enumerate(analysis.fusion_roots())) {
    root_to_index[&root.instruction()] = root_to_index.size();
  }

  SymbolicExprContext* symbolic_expr_context =
      GetSymbolicExprContext(mlir_context);
  result.root_indexing.reserve(roots.size());
  for (auto* root : roots) {
    auto indexing = ComputeThreadIdToOutputIndexing(root_to_index[root],
                                                    symbolic_expr_context);
    if (result.index_ranges.empty()) {
      result.index_ranges.reserve(indexing->GetDimensionCount() +
                                  indexing->GetSymbolCount());
      for (const auto& dim : indexing->GetDimensionBounds()) {
        result.index_ranges.push_back(dim.upper + 1);
      }
      for (const auto& sym : indexing->GetSymbolBounds()) {
        result.index_ranges.push_back(sym.upper + 1);
      }
    }
    auto* hero = root_to_hero[root];
    auto epilogue_indexing = ComputeEpilogueInputToOutputIndexing(
        {*hero, &analysis.fusion()}, {*root, &analysis.fusion()},
        symbolic_expr_context);
    result.root_indexing.push_back(
        ComposeIndexingMaps(*indexing, epilogue_indexing));
  }
  result.heroes = heroes;
  result.roots = roots;
  return result;
}

mlir::DialectRegistry MlirKernelEmitter::GetDialectRegistry() {
  mlir::DialectRegistry registry;
  registry.insert<
      mlir::DLTIDialect, mlir::NVVM::NVVMDialect, mlir::ROCDL::ROCDLDialect,
      mlir::affine::AffineDialect, mlir::arith::ArithDialect,
      mlir::cf::ControlFlowDialect, mlir::func::FuncDialect,
      mlir::gpu::GPUDialect, mlir::math::MathDialect, mlir::mhlo::MhloDialect,
      mlir::scf::SCFDialect, mlir::tensor::TensorDialect,
      mlir::vector::VectorDialect, xla::XlaDialect, xla::gpu::XlaGpuDialect>();
  mlir::LLVM::registerInlinerInterface(registry);
  mlir::func::registerInlinerExtension(registry);
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  mlir::registerNVVMDialectTranslation(registry);
  mlir::registerROCDLDialectTranslation(registry);
  return registry;
}

absl::Status MlirKernelEmitter::EmitMlir(mlir::ModuleOp module,
                                         FuncOp entry_function,
                                         const HloFusionInstruction& fusion,
                                         MLIRContext& mlir_context) const {
  std::vector<emitters::EpilogueSpecification> epilogues =
      GetEpilogues(fusion, &mlir_context);
  emitters::PartitionedComputations computations(
      fusion.fused_instructions_computation(), &mlir_context, epilogues);

  ABSL_ASSIGN_OR_RETURN(auto call_targets,
                   emitters::EmitPartitionedComputations(module, computations));

  emitters::SetIndexDataLayout(module, fusion);

  return EmitEntryFunction(computations, call_targets, entry_function, fusion);
}

IndexingMap MlirKernelEmitter::GetDefaultThreadIdIndexingMap(
    const LaunchDimensions& launch_dims, int unroll_factor, const Shape& shape,
    SymbolicExprContext* symbolic_expr_context) {
  WorkDimensions work_dimensions = launch_dims.AsWorkDimensions();
  work_dimensions.work_tile_size.dimensions.push_back(unroll_factor);
  return emitters::GetDefaultWorkItemIndexingMap(work_dimensions, shape,
                                                 symbolic_expr_context);
}

void AddLoopTransformationPasses(mlir::OpPassManager& pm,
                                 const se::DeviceDescription& device,
                                 int max_unroll_factor) {
  pm.addNestedPass<FuncOp>(createLowerXlaSharedPass());
  pm.addNestedPass<FuncOp>(emitters::createLowerXlaToScfPass());
  LowerShuffleReducePassOptions lower_shuffle_reduce_options;
  lower_shuffle_reduce_options.warp_size_ = device.threads_per_warp();
  pm.addNestedPass<FuncOp>(
      createLowerShuffleReducePass(lower_shuffle_reduce_options));
  pm.addPass(mlir::createInlinerPass({}, [&](mlir::OpPassManager& pm) {
    // CSE after inlining because inlining can introduce duplicates.
    pm.addPass(mlir::createCSEPass());
  }));
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addNestedPass<FuncOp>(createPeelLoopsPass());
  pm.addNestedPass<FuncOp>(emitters::createLowerXlaLoopsToScfPass());
  pm.addPass(mlir::stablehlo::createStablehloConvertToSignlessPass());
  pm.addPass(emitters::createPropagateSliceIndicesPass());
  pm.addPass(createFlattenTensorsPass());
  // We need LICM before unswitching loops, because our loop unswitcher only
  // detects for loops with a single if inside them.
  pm.addPass(mlir::createLoopInvariantCodeMotionPass());
  pm.addNestedPass<FuncOp>(emitters::createUnswitchLoopsPass());
  // We need LICM again after unswitching, because that can introduce new
  // opportunities for LICM. This would not be necessary if LICM also moved
  // instructions over ifs.
  pm.addPass(mlir::createLoopInvariantCodeMotionPass());
  pm.addNestedPass<FuncOp>(
      createVectorizeLoadsAndStoresPass(device.gpu_compute_capability()));
  // Unroll inner loops (such as small reduction loops in kLoop fusions) first
  // so that any outer unroll loop becomes the innermost loop, exposing
  // unit-stride accesses for a second vectorization pass before unrolling
  // remaining outer loops.
  OptimizeLoopsPassOptions inner_optimize_loops_options;
  inner_optimize_loops_options.max_unroll_factor_ = max_unroll_factor;
  inner_optimize_loops_options.only_inner_loops_ = true;
  pm.addNestedPass<FuncOp>(
      createOptimizeLoopsPass(inner_optimize_loops_options));
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addNestedPass<FuncOp>(
      createVectorizeLoadsAndStoresPass(device.gpu_compute_capability()));
  OptimizeLoopsPassOptions optimize_loops_options;
  optimize_loops_options.max_unroll_factor_ = max_unroll_factor;
  pm.addNestedPass<FuncOp>(createOptimizeLoopsPass(optimize_loops_options));
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
}

void AddLoweringPasses(mlir::OpPassManager& pm,
                       const se::DeviceDescription& device) {
  pm.addNestedPass<FuncOp>(emitters::createConvertPureCallOpsPass());
  pm.addPass(createLowerTensorsPass(device.gpu_compute_capability(),
                                    device.l2_cache_size()));
  pm.addPass(createLowerPdlWaitPass());
  pm.addPass(mlir::createConvertComplexToStandardPass());
  pm.addPass(emitters::createMergePointersToSameSlicePass());

  // LowerTensors creates new affine.apply ops. Fold and CSE them so
  // simplify-affine has maximally folded expressions to work with.
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  // LLVM SPIR-V backend does not use nan-propagating float minimum/maximum
  // (IEEE 754-2019) semantics, so we need to use explicit NaN propagation for
  // min/max operations on oneAPI platform.
  SimplifyArithPassOptions simplify_arith_options;
  simplify_arith_options.explicit_nan_propagation_ =
      device.gpu_compute_capability().IsOneAPI();
  pm.addNestedPass<FuncOp>(createSimplifyArithPass(simplify_arith_options));
  pm.addPass(emitters::createSimplifyAffinePass());
  pm.addPass(createConvertIndexTypePass());
  // simplify-affine lowers most affine.apply ops, but if it can't prove a
  // division or modulo is unsigned, affine.apply ops will remain.
  pm.addPass(mlir::createLowerAffinePass());

  pm.addPass(mlir::createLoopInvariantCodeMotionPass());
  pm.addPass(mlir::createSymbolDCEPass());
  pm.addPass(mlir::createCSEPass());

  // This pass has to run before `ExpandFloatOpsPass`.
  if (auto* cc = device.gpu_compute_capability().cuda_compute_capability()) {
    se::SemanticVersion ptx_version =
        nvptx::DetermineHighestSupportedPtxVersionFromCudaVersion(
            device.runtime_version(), cc->major);
    ConvertFloatNvidiaPassOptions nv_options;
    nv_options.compute_capability_major_ = cc->major;
    nv_options.compute_capability_minor_ = cc->minor;
    nv_options.ptx_version_major_ = ptx_version.major_version();
    nv_options.ptx_version_minor_ = ptx_version.minor_version();
    pm.addPass(createConvertFloatNvidiaPass(nv_options));
  } else if (auto* cc =
                 device.gpu_compute_capability().rocm_compute_capability()) {
    if (cc->has_fp8_support()) {
      pm.addPass(CreateConvertFloatAMDPass(*cc));
    }
    pm.addPass(createRecoverExp2Pass());
  }

  pm.addPass(emitters::createExpandFloatOpsPass());
  pm.addPass(mlir::createLowerAffinePass());
  pm.addPass(mlir::createSCFToControlFlowPass());

  if (device.gpu_compute_capability().rocm_compute_capability()) {
    pm.addPass(createPromoteShuffleToDPPPass());
  }

  pm.addPass(createLowerToLLVMPass(device.gpu_compute_capability(),
                                   device.threads_per_warp()));
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
}

absl::StatusOr<MlirKernelSource> CompileMlirToLlvmDialect(
    const se::DeviceDescription& device, const HloModule& hlo_module,
    absl::string_view entry_function_name, int unroll_factor,
    mlir::MLIRContext& mlir_context, MlirKernelSource source) {
  mlir::OwningOpRef<mlir::ModuleOp> module = std::move(source).TakeModule();

  mlir::PassManager pm(module->getContext());
  // Only enable verifier in debug builds.
  bool should_verify =
      (hlo_module.config().debug_options().xla_gpu_llvm_verification_level() >=
       1);
  if constexpr (tsl::kIsDebugBuild) {
    should_verify = true;
  }
  pm.enableVerifier(should_verify);

  emitters::RegisterOptimizationPasses(pm);
  AddLoopTransformationPasses(pm, device, unroll_factor);
  if (IsPdlEnabled(hlo_module.config().debug_options(),
                   device.gpu_compute_capability())) {
    pm.addPass(createInsertPDLPass());
  }
  AddLoweringPasses(pm, device);
  if (emitters::IsLineInfoEnabled(hlo_module.config().debug_options())) {
    mlir::LLVM::DIScopeForLLVMFuncOpPassOptions di_options;
    di_options.emissionKind = mlir::LLVM::DIEmissionKind::DebugDirectivesOnly;
    pm.addPass(mlir::LLVM::createDIScopeForLLVMFuncOpPass(di_options));
  }

  ABSL_RETURN_IF_ERROR(
      RunPassPipeline(module.get(), hlo_module, pm, entry_function_name));

  return MlirKernelSource(nullptr, std::move(module));
}

absl::StatusOr<LlvmKernelSource> CompileMlirToLlvm(
    const se::DeviceDescription& device, const HloModule& hlo_module,
    const std::string& entry_function_name, int unroll_factor,
    mlir::MLIRContext& mlir_context, MlirKernelSource source) {
  ABSL_ASSIGN_OR_RETURN(
      MlirKernelSource lowered_source,
      CompileMlirToLlvmDialect(device, hlo_module, entry_function_name,
                               unroll_factor, mlir_context, std::move(source)));
  auto llvm_context = std::make_unique<llvm::LLVMContext>();
  mlir::OwningOpRef<mlir::ModuleOp> module =
      std::move(lowered_source).TakeModule();

  auto llvm_module = mlir::translateModuleToLLVMIR(module.get(), *llvm_context);
  TF_RET_CHECK(llvm_module != nullptr)
      << "Failed to translate module to LLVM IR.";

  return LlvmKernelSource{std::move(llvm_context), std::move(llvm_module)};
}

}  // namespace xla::gpu
