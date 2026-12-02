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

#include "xla/backends/cpu/codegen/fusion_compiler.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/base/config.h"  // IWYU pragma: keep
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/FMF.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ComplexToStandard/ComplexToStandard.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/MathToLibm/MathToLibm.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/Passes.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/transforms/Passes.h"
#include "stablehlo/transforms/optimization/Passes.h"
#include "xla/backends/cpu/codegen/emitters/ir/xla_cpu_dialect.h"
#include "xla/backends/cpu/codegen/emitters/transforms/passes.h"
#include "xla/backends/cpu/codegen/kernel_api_ir_builder.h"
#include "xla/backends/cpu/codegen/tiled/transforms/passes.h"
#include "xla/codegen/device_spec.h"
#include "xla/codegen/emitters/ir/xla_attrs.h.inc"
#include "xla/codegen/emitters/ir/xla_dialect.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/transforms/lower_to_llvm_cpu.h"
#include "xla/codegen/emitters/transforms/pass_pipelines.h"
#include "xla/codegen/emitters/transforms/passes.h"
#include "xla/codegen/ir_printing.h"
#include "xla/codegen/llvm_kernel_source.h"
#include "xla/codegen/mlir_kernel_source.h"
#include "xla/codegen/trace_pass_instrumentation.h"
#include "xla/codegen/xtile/ir/transforms/passes.h"
#include "xla/codegen/xtile/ir/xtile_dialect.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/mlir/tools/mlir_replay/public/compiler_trace.pb.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/service/dump.h"
#include "xla/status_macros.h"
#include "xla/tsl/framework/mlir/status_scoped_diagnostic_handler.h"
#include "xla/util.h"
#include "tsl/platform/platform.h"
#include "tsl/profiler/lib/traceme.h"
#include "tsl/profiler/lib/traceme_encode.h"

namespace xla::cpu {
namespace {

emitters::SimplifyArithPassOptions GetSimplifyArithPassOptions(
    bool fast_min_max) {
  emitters::SimplifyArithPassOptions options;
  options.fast_min_max_ = fast_min_max;
  options.explicit_nan_propagation_ = false;
  return options;
}

absl::Status RunPassPipeline(mlir::ModuleOp module, mlir::PassManager& pm,
                             mlir::interpreter::MlirCompilationTrace* trace,
                             int32_t verification_level) {
  if (VLOG_IS_ON(5)) {
    module.getContext()->disableMultithreading();
    pm.enableIRPrinting();
  }

  if constexpr (!tsl::kIsDebugBuild) {
    pm.enableVerifier(verification_level > 0);
    module.getContext()->printOpOnDiagnostic(verification_level > 0);
  }

  tsl::StatusScopedDiagnosticHandler diagnostic_handler(module.getContext());
  return diagnostic_handler.consumeStatus(pm.run(module));
}

int GetLlvmFunctionDefCount(mlir::ModuleOp m) {
  int count = 0;
  m.walk([&count](mlir::LLVM::LLVMFuncOp func) {
    if (!func.getBody().empty() &&
        func.getLinkage() != mlir::LLVM::Linkage::Internal) {
      count++;
    }
    return mlir::WalkResult::advance();
  });
  return count;
};

void ApplyFastMathFlags(llvm::Module& llvm_module,
                        const llvm::FastMathFlags& fast_math_flags) {
  for (llvm::Function& function : llvm_module) {
    for (llvm::BasicBlock& basic_block : function) {
      for (llvm::Instruction& instruction : basic_block) {
        if (llvm::isa<llvm::FPMathOperator>(instruction)) {
          instruction.setFastMathFlags(fast_math_flags);
        }
      }
    }
  }
}

bool HasStackAlloca(const llvm::Module& llvm_module) {
  for (const llvm::Function& function : llvm_module) {
    for (const llvm::BasicBlock& basic_block : function) {
      for (const llvm::Instruction& instruction : basic_block) {
        if (llvm::isa<llvm::AllocaInst>(instruction)) {
          return true;
        }
      }
    }
  }
  return false;
}

std::unique_ptr<::mlir::Pass> CreateConvertMathToLLVMPass() {
  mlir::ConvertMathToLLVMPassOptions options;
  options.approximateLog1p = false;
  return mlir::createConvertMathToLLVMPass(options);
}

std::unique_ptr<::mlir::Pass> CreateInlinerAndCsePass() {
  return mlir::createCompositeFixedPointPass(
      "Inliner", [](mlir::OpPassManager& pm) {
        pm.addPass(mlir::createInlinerPass({}, [](mlir::OpPassManager& pm) {
          // CSE after inlining because inlining can introduce duplicates.
          pm.addPass(mlir::createCSEPass());
        }));
      });
}

// Optimizations passes for the "hero" emitters, e.g. loop emitter.
// It is expected that the input has a simple nested loop structure that works
// on scalar instructions extracted/inserted from tensor types.
void AddScalarOptimizationPasses(mlir::OpPassManager& pm,
                                 int32_t vector_width) {
  emitters::RegisterOptimizationPasses(pm);
  pm.addPass(cpu::createAddReductionFastMathFlagsPass());
  pm.addPass(CreateInlinerAndCsePass());
  pm.addNestedPass<mlir::func::FuncOp>(cpu::createPeelWorkgroupLoopPass());
  pm.addNestedPass<mlir::func::FuncOp>(cpu::createLowerXlaSharedPass());
  pm.addNestedPass<mlir::func::FuncOp>(emitters::createLowerXlaToScfPass());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addNestedPass<mlir::func::FuncOp>(
      emitters::createLowerXlaLoopsToScfPass());
  pm.addPass(mlir::stablehlo::createStablehloConvertToSignlessPass());
  pm.addPass(emitters::createPropagateSliceIndicesPass());
  pm.addPass(emitters::createFlattenTensorsPass());
  // We need LICM before unswitching loops, because our loop unswitcher only
  // detects for loops with a single if inside them.
  pm.addPass(mlir::createLoopInvariantCodeMotionPass());
  pm.addNestedPass<mlir::func::FuncOp>(emitters::createUnswitchLoopsPass());
  // We need LICM again after unswitching, because that can introduce new
  // opportunities for LICM. This would not be necessary if LICM also moved
  // instructions over ifs.
  pm.addPass(mlir::createLoopInvariantCodeMotionPass());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addNestedPass<mlir::func::FuncOp>(cpu::createAddLoopUnrollFlagsPass());
}

// The final lowering passes common to both scalar and tiled kernels.
// These passes are primarily responsible for lowering individual ops to
// their LLVM equivalent.
void AddGenericLoweringPasses(mlir::OpPassManager& pm, bool fast_min_max,
                              absl::string_view cpu_features) {
  pm.addNestedPass<mlir::func::FuncOp>(emitters::createSimplifyArithPass(
      GetSimplifyArithPassOptions(fast_min_max)));
  pm.addPass(emitters::createExpandIntegerPowerPass());
  pm.addPass(emitters::createSimplifyAffinePass());
  pm.addPass(mlir::createCanonicalizerPass());

  // simplify-affine lowers most affine.apply ops, but if it can't prove a
  // division or modulo is unsigned, affine.apply ops will remain.
  pm.addPass(mlir::createLowerAffinePass());

  pm.addPass(mlir::createLoopInvariantCodeMotionPass());
  pm.addPass(mlir::createSymbolDCEPass());
  pm.addPass(mlir::createCSEPass());

  pm.addNestedPass<mlir::func::FuncOp>(cpu::createExpandFloatOpsPass());
  emitters::ExpandFloatOpsPassOptions expand_float_ops_options;
  expand_float_ops_options.approximate_tanh_ = false;
  expand_float_ops_options.expand_f8_conversions_ = false;
  pm.addPass(emitters::createExpandFloatOpsPass(expand_float_ops_options));
  pm.addPass(emitters::createEraseDeadFunctionsPass());
  pm.addPass(mlir::createLowerAffinePass());
  pm.addPass(mlir::createSCFToControlFlowPass());
  emitters::LowerXlaIntrinsicLibPassOptions intrinsic_lib_options;
  intrinsic_lib_options.cpu_features_ = std::string(cpu_features);
  pm.addPass(emitters::createLowerXlaIntrinsicLibPass(intrinsic_lib_options));
  pm.addNestedPass<mlir::func::FuncOp>(CreateConvertMathToLLVMPass());
  pm.addPass(mlir::createConvertMathToLibmPass());
  pm.addPass(emitters::createLowerToLLVMCPUPass());
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
}

// Lowering passes for the "hero" emitters, e.g. loop emitter.
// It is expected that the input has a simple nested loop structure that works
// on scalar instructions extracted/inserted from tensor types.
// The resulting IR can then be translated to native LLVM.
static void AddScalarLoweringPasses(mlir::OpPassManager& pm,
                                    int32_t vector_width, bool fast_min_max,
                                    absl::string_view cpu_features,
                                    const CpuDeviceSpec& cpu_device_spec) {
  pm.addNestedPass<mlir::func::FuncOp>(
      emitters::createConvertPureCallOpsPass());
  pm.addPass(cpu::createLowerToLLVMPass(
      cpu::LowerToLLVMPassOptions{/*prefer_vector_width =*/vector_width}));
  pm.addPass(cpu::createLowerTensorsPass(cpu_device_spec));
  pm.addPass(mlir::createConvertComplexToStandardPass());
  pm.addPass(emitters::createMergePointersToSameSlicePass());

  // LowerTensors creates new affine.apply ops. Fold and CSE them so
  // simplify-affine has maximally folded expressions to work with.
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());

  AddGenericLoweringPasses(pm, fast_min_max, cpu_features);
}

}  //  namespace

void DumpMlirModule(mlir::ModuleOp module, absl::string_view stage_name,
                    const HloModule& hlo_module) {
  std::optional<llvm::StringRef> name = module.getName();
  if (!name.has_value()) {
    return;
  }
  DumpToFileInDirOrStdout(
      hlo_module, "",
      absl::StrCat(absl::string_view(*name), "-", stage_name, ".mlir"),
      mlir::debugString(module));
}

class ModuleCallbackPass
    : public mlir::PassWrapper<ModuleCallbackPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
 public:
  explicit ModuleCallbackPass(const HloModule* hlo_module,
                              absl::string_view stage_name)
      : hlo_module_(hlo_module), stage_name_(stage_name) {}

  void runOnOperation() override {
    DumpMlirModule(getOperation(), stage_name_, *hlo_module_);
  }

 private:
  const HloModule* hlo_module_;
  std::string stage_name_;
};

// Optimizations passes for the tiled emitter.
void AddXtileToVectorPasses(mlir::OpPassManager& pm, int32_t vector_width) {
  pm.addPass(xtile::createVerifyLegalXTileOpsPass());

  pm.addPass(xtile::createExpandXtileComplexOpsPass());
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::stablehlo::createStablehloTargetIndependentOptimizationPass());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(xtile::createStablehloLowerToArithPass());
  pm.addPass(xtile::createLegalizeUnsignedIntegersAsSignlessPass());
  pm.addPass(xtile::createLegalizeI1StoragePass());
  pm.addPass(cpu::createLegalizeNarrowFloatStoragePass());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addPass(cpu::createVectorizeXTilePass());
  pm.addPass(cpu::createLowerXTileEntryPass(
      cpu::LowerXTileEntryPassOptions{/*prefer_vector_width=*/vector_width}));

  pm.addNestedPass<mlir::func::FuncOp>(emitters::createSimplifyArithPass(
      GetSimplifyArithPassOptions(/*fast_min_max=*/false)));
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
}

// Lowering passes for the tiled emitter.
// The input IR is from the xtile dialect which uses tensors that are converted
// first to the vector dialect and then to LLVM.
void AddVectorToLLVMPasses(mlir::OpPassManager& pm, bool fast_min_max,
                           int32_t vector_width,
                           absl::string_view cpu_features) {
  pm.addPass(cpu::createNormalizeVectorContractPass());
  pm.addNestedPass<mlir::func::FuncOp>(cpu::createHoistGemvReductionPass(
      cpu::HoistGemvReductionPassOptions{/*vector_width=*/vector_width}));
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::vector::createLowerVectorMultiReductionPass(
          mlir::vector::VectorMultiReductionLowering::InnerParallel));
  pm.addPass(cpu::createLowerVectorContractPass());

  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());

  // Get rid of 0d vectors.
  pm.addPass(cpu::createVectorToScalarPass());
  // Get rid of multi-dimensional vectors.
  pm.addPass(cpu::createUnrollVectorsPass());
  // Get rid of unit dimensions.
  pm.addPass(cpu::createDropVectorUnitDimsPass());
  pm.addNestedPass<mlir::func::FuncOp>(
      cpu::createInterchangeReductionLoopPass());
  pm.addPass(mlir::createConvertVectorToSCFPass(
      mlir::VectorTransferToSCFOptions().enableFullUnroll(true)));
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addNestedPass<mlir::func::FuncOp>(cpu::createHoistAllocaPass());
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());

  pm.addPass(cpu::createUnpackSubByteVectorWritePass());

  pm.addPass(cpu::createLowerToLLVMPass(
      cpu::LowerToLLVMPassOptions{/*prefer_vector_width =*/vector_width}));
  mlir::ConvertVectorToLLVMPassOptions options;
  options.vectorContractLowering =
      mlir::vector::VectorContractLowering::OuterProduct;
  options.vectorTransposeLowering =
      mlir::vector::VectorTransposeLowering::Shuffle16x16;
  pm.addPass(mlir::createConvertVectorToLLVMPass(options));
  pm.addPass(cpu::createLowerMemRefBitcastPass());
  pm.addPass(mlir::memref::createExpandStridedMetadataPass());
  pm.addPass(emitters::createSafeIntegerArithmeticPass());

  AddGenericLoweringPasses(pm, fast_min_max, cpu_features);
}

FusionCompiler::FusionCompiler(mlir::MLIRContext* context, Options options,
                               const HloModule* hlo_module)
    : options_(std::move(options)),
      hlo_module_(hlo_module),
      scalar_pass_manager_(mlir::PassManager::on<mlir::ModuleOp>(context)),
      tiled_pass_manager_(mlir::PassManager::on<mlir::ModuleOp>(context)) {
  // Only enable verifier in debug builds.
  bool should_verify = false;
  if constexpr (tsl::kIsDebugBuild) {
    should_verify = true;
  }
  scalar_pass_manager_.enableVerifier(should_verify);
  bool should_dump_mlir_passes = ShouldLogMLIRFusionPasses(hlo_module_);

  // Scalar passes.
  AddScalarOptimizationPasses(scalar_pass_manager_, options_.vector_width);
  if (should_dump_mlir_passes) {
    scalar_pass_manager_.addPass(
        std::make_unique<ModuleCallbackPass>(hlo_module_, "post-optimization"));
  }
  AddScalarLoweringPasses(scalar_pass_manager_, options_.vector_width,
                          options_.fast_min_max, options_.cpu_features,
                          options_.cpu_device_spec);
  scalar_pass_manager_.addInstrumentation(
      std::make_unique<TraceInstrumentation>());

  // Tiled passes.
  AddXtileToVectorPasses(tiled_pass_manager_, options_.vector_width);
  if (should_dump_mlir_passes) {
    tiled_pass_manager_.addPass(
        std::make_unique<ModuleCallbackPass>(hlo_module_, "post-optimization"));
  }
  AddVectorToLLVMPasses(tiled_pass_manager_, options_.fast_min_max,
                        options_.vector_width, options_.cpu_features);
  tiled_pass_manager_.enableVerifier(should_verify);
  tiled_pass_manager_.addInstrumentation(
      std::make_unique<TraceInstrumentation>());
}

absl::StatusOr<std::unique_ptr<llvm::Module>> FusionCompiler::Compile(
    llvm::LLVMContext& llvm_context, mlir::ModuleOp mlir_module) {
  absl::string_view module_name =
      mlir_module.getName() ? *mlir_module.getName() : "UnknownFusionModule";
  auto get_module_op_count = [&mlir_module]() {
    // Count the number of leaf ops, i.e those without a sub-region.
    int64_t count = 0;
    mlir_module.walk([&count](mlir::Operation* op) {
      if (op->getNumRegions() == 0) {
        count++;
      }
    });
    return count;
  };

  bool is_tiled = !mlir_module.getBody()->getOps<xtile::EntryFuncOp>().empty();
  bool should_dump_mlir_passes = ShouldLogMLIRFusionPasses(hlo_module_);
  mlir::PassManager& pm = is_tiled ? tiled_pass_manager_ : scalar_pass_manager_;

  VLOG(1) << "Compiling MLIR module: " << module_name << ", with "
          << get_module_op_count() << " operations.";
  XLA_SCOPED_LOGGING_TIMER_LEVEL(
      absl::StrCat("Compiled MLIR module: ", module_name), 1);

  tsl::profiler::TraceMe trace([&] {
    return tsl::profiler::TraceMeEncode(
        "FusionCompiler::Compile",
        {{"module", module_name}, {"op_count", get_module_op_count()}});
  });

  std::string mlir_passes_dump_result;
  llvm::raw_string_ostream log_stream(mlir_passes_dump_result);
  if (should_dump_mlir_passes) {
    DumpMlirModule(mlir_module, "pre-optimization", *hlo_module_);

    mlir_module.getContext()->disableMultithreading();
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
  ABSL_RETURN_IF_ERROR(
      RunPassPipeline(mlir_module, pm, nullptr, options_.verification_level));

  if (should_dump_mlir_passes) {
    DumpMlirModule(mlir_module, "post-lowering", *hlo_module_);

    std::optional<llvm::StringRef> name = mlir_module.getName();
    if (name.has_value()) {
      DumpToFileInDirOrStdout(
          *hlo_module_, "",
          absl::StrCat(absl::string_view(*name), ".mlir-passes.log"),
          mlir_passes_dump_result);
    }
  }

  // At the end of the MLIR pipeline we must have just one function definition.
  // This helps later compilation stages, where each thunk is assumed to be a
  // standalone function.
  if (int func_count = GetLlvmFunctionDefCount(mlir_module); func_count != 1) {
    return Internal("The module must have just one function definition; has %d",
                    func_count);
  }

  constexpr absl::string_view kXlaModuleIdentifier = "__compute_module";
  std::unique_ptr<llvm::Module> llvm_module = mlir::translateModuleToLLVMIR(
      mlir_module, llvm_context,
      absl::StrCat(kXlaModuleIdentifier, "_", module_name));

  TF_RET_CHECK(llvm_module != nullptr)
      << "Failed to translate module to LLVM IR.";

  if (mlir::Attribute options =
          mlir_module->getAttr(xla::ExtraBackendOptionsAttr::name)) {
    const auto formatter = [](std::string* out, const mlir::StringAttr& attr) {
      absl::StrAppend(out, attr.str());
    };
    std::string options_csv = absl::StrJoin(
        mlir::cast<xla::ExtraBackendOptionsAttr>(options), ",", formatter);
    llvm::MDString* options_mdstring =
        llvm::MDString::get(llvm_context, options_csv);
    llvm_module->addModuleFlag(llvm::Module::Error, "xla_backend_extra_options",
                               options_mdstring);
  }

  if (mlir::Attribute options =
          mlir_module->getAttr(xla::CpuMemoryRegionNameAttr::name)) {
    SetModuleMemoryRegionName(*llvm_module,
                              mlir::cast<mlir::StringAttr>(options).str());
  }

  llvm_module->setDataLayout(llvm_module->getDataLayout());

  if (options_.fast_math_flags.any()) {
    ApplyFastMathFlags(*llvm_module, options_.fast_math_flags);
  }

  // Uninstrumented XLA:CPU kernels do not clear stale MSan shadow poison on
  // stack allocas. If LLVM's LoopIdiomRecognizePass turns a stack-to-output
  // copy loop (e.g. from InterchangeReductionLoopPass) into `memcpy`/`memmove`,
  // MSan's interceptor copies stale stack poison onto output/temp buffers in
  // both JIT and AOT binaries linked with MSan. Suppress libcall synthesis on
  // MSan-enabled modules with stack allocas until kernels are MSan-instrumented
  // (b/484088899).
  if (options_.enable_msan && HasStackAlloca(*llvm_module)) {
    for (llvm::Function& function : *llvm_module) {
      if (!function.isDeclaration()) {
        function.addFnAttr("no-builtin-memcpy");
        function.addFnAttr("no-builtin-memmove");
      }
    }
  }

  return llvm_module;
}

// Compile a MLIR kernel source to a LLVM kernel source.
absl::StatusOr<LlvmKernelSource> FusionCompiler::Compile(
    MlirKernelSource mlir_kernel_source) {
  auto llvm_context = std::make_unique<llvm::LLVMContext>();
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<llvm::Module> llvm_module,
                   Compile(*llvm_context, mlir_kernel_source.module()));
  return LlvmKernelSource(std::move(llvm_context), std::move(llvm_module));
}

std::unique_ptr<mlir::MLIRContext> FusionCompiler::CreateContext() {
  // MLIR uses std::thread, which means we will easily oversubscribe, disable it
  // for now.
  // TODO(willfroom): Look into implementing llvm::ThreadPoolInterface using an
  // underlying tsl::thread::ThreadPool (b/437348148).
  auto context = std::make_unique<mlir::MLIRContext>(
      mlir::MLIRContext::Threading::DISABLED);

  context->appendDialectRegistry(CreateDialectRegistry());
  context->loadAllAvailableDialects();

  return context;
}

mlir::DialectRegistry FusionCompiler::CreateDialectRegistry() {
  mlir::DialectRegistry registry;

  registry.insert<
      mlir::DLTIDialect, mlir::affine::AffineDialect, mlir::arith::ArithDialect,
      mlir::cf::ControlFlowDialect, mlir::func::FuncDialect,
      mlir::math::MathDialect, xla::cpu::XlaCpuDialect, mlir::mhlo::MhloDialect,
      mlir::scf::SCFDialect, mlir::LLVM::LLVMDialect,
      mlir::tensor::TensorDialect, mlir::vector::VectorDialect, xla::XlaDialect,
      xla::xtile::XTileDialect, mlir::stablehlo::StablehloDialect,
      mlir::memref::MemRefDialect, mlir::ub::UBDialect>();

  mlir::LLVM::registerInlinerInterface(registry);
  mlir::func::registerInlinerExtension(registry);

  mlir::registerLLVMDialectTranslation(registry);
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerConvertMathToLLVMInterface(registry);
  mlir::registerConvertMemRefToLLVMInterface(registry);
  mlir::ub::registerConvertUBToLLVMInterface(registry);
  mlir::vector::registerConvertVectorToLLVMInterface(registry);

  return registry;
}

}  // namespace xla::cpu
