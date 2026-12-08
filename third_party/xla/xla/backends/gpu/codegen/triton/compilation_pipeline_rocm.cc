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
// TODO(ROCm): Enable and include ROCm Triton passes when ROCm Triton is
// included in build.

#include <string>

#include "absl/strings/str_cat.h"
#include "third_party/amd/include/TritonAMDGPUToLLVM/Passes.h"
#include "third_party/amd/include/TritonAMDGPUTransforms/Passes.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "xla/backends/gpu/codegen/triton/extern_function_helper.h"
#include "xla/backends/gpu/codegen/triton/transforms/passes.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonToTritonGPU/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"

namespace xla {
namespace gpu {

namespace mt = ::mlir::triton;

// Based on make_ttir() in
// @triton//:third_party/amd/backend/compiler.py
static void MakeTTIR(mlir::OpPassManager* pm,
                     const stream_executor::RocmComputeCapability& rocm_cc) {
  pm->addPass(mlir::createInlinerPass());
  if (!rocm_cc.has_tdm_support()) {
    pm->addPass(mt::createTritonRewriteTensorDescriptorToPointer());
  }
  pm->addPass(mlir::createCanonicalizerPass());
  pm->addPass(mt::createTritonCombineOps());
  pm->addPass(mt::createTritonReorderBroadcast());
  pm->addPass(mlir::createCSEPass());
  pm->addPass(mlir::createLoopInvariantCodeMotionPass());
  pm->addPass(mlir::createSymbolDCEPass());
  pm->addPass(mt::createTritonLoopUnroll());
}

static bool is_pingpong_schedule_enabled(
    const stream_executor::RocmComputeCapability& rocm_cc,
    bool use_async_copy) {
  return rocm_cc.gfx9_mi300() || (rocm_cc.gfx9_mi350() && use_async_copy);
}

static bool is_async_copy_enabled(
    const stream_executor::RocmComputeCapability& rocm_cc) {
  // Keep this default in sync with Triton's AMD backend.
  return rocm_cc.gfx9_mi350() || rocm_cc.gfx1250();
}

static bool is_in_thread_transpose_enabled(
    const stream_executor::RocmComputeCapability& rocm_cc) {
  return rocm_cc.gfx9_mi300();
}

// Based on make_ttgir() in
// @triton//:third_party/amd/backend/compiler.py
static void MakeTTGIR(mlir::OpPassManager* pm,
                      const stream_executor::RocmComputeCapability& rocm_cc,
                      int num_warps, int num_ctas, int num_stages,
                      int mfma_size, int kpack) {
  pm->addPass(mt::createConvertTritonToTritonGPU(
      {absl::StrCat("hip:", rocm_cc.gfx_version()), num_warps,
       rocm_cc.threads_per_warp(), num_ctas}));
  pm->addPass(mt::gpu::createTritonGPUCoalesce());
  pm->addPass(mt::gpu::createTritonGPUF32DotTC({false}));
  pm->addPass(mt::gpu::createTritonGPURemoveLayoutConversions());
  pm->addPass(mt::gpu::createTritonGPUOptimizeThreadLocality());
  mlir::TritonAMDGPUAccelerateMatmulOptions accelerate_matmul_options;
  accelerate_matmul_options.gfxArch = rocm_cc.gfx_version();
  accelerate_matmul_options.matrixInstructionSize = mfma_size;
  // Triton's compiler.py also forces kpack 1 on gfx950.
  accelerate_matmul_options.kPack = rocm_cc.gfx9_mi350() ? 1 : kpack;
  pm->addPass(
      mlir::createTritonAMDGPUAccelerateMatmul(accelerate_matmul_options));
  pm->addPass(mt::gpu::createTritonGPURemoveLayoutConversions());
  // TODO ROCm Check if we want to compare MI100 and greater
  pm->addPass(mlir::createTritonAMDGPUOptimizeEpilogue());
  pm->addPass(
      mlir::createTritonAMDGPUOptimizeDotOperands({rocm_cc.gfx_version()}));
  pm->addNestedPass<mlir::triton::FuncOp>(
      mlir::createTritonAMDGPUHoistLayoutConversions());
  pm->addNestedPass<mlir::triton::FuncOp>(
      mlir::createTritonAMDGPUSinkLayoutConversions());

  pm->addPass(mt::gpu::createTritonGPUFuseNestedLoops());
  pm->addPass(mlir::createCanonicalizerPass());
  pm->addPass(mlir::createLoopInvariantCodeMotionPass());
  pm->addPass(mlir::createCanonicalizerPass());

  // TODO(ROCm) Modify when corresponding run time flags are introduced.

  bool use_async_copy = is_async_copy_enabled(rocm_cc);
  bool use_block_pingpong =
      is_pingpong_schedule_enabled(rocm_cc, use_async_copy);

  pm->addPass(mlir::createTritonAMDGPUOptimizeDescriptorEncoding());
  pm->addPass(mlir::createTritonAMDGPUScheduleLoops({num_stages}));
  pm->addPass(
      mlir::createTritonAMDGPUPipeline({use_async_copy, use_block_pingpong}));
  if (use_async_copy) {
    pm->addPass(
        mlir::createTritonAMDGPUCoalesceAsyncCopy({rocm_cc.gfx_version()}));
  }
  pm->addPass(mlir::createTritonAMDGPUConvertToTensorOps());
  pm->addPass(mlir::createCanonicalizerPass());
  pm->addPass(mt::gpu::createTritonGPURemoveLayoutConversions());
  pm->addPass(mt::gpu::createTritonGPUReduceDataDuplication());
  if (is_in_thread_transpose_enabled(rocm_cc)) {
    pm->addNestedPass<mlir::triton::FuncOp>(
        mlir::createTritonAMDGPUInThreadTranspose());
    pm->addPass(mt::gpu::createTritonGPURemoveLayoutConversions());
  }
  if (use_block_pingpong && num_stages > 1) {
    pm->addPass(mlir::createTritonAMDGPUBlockPingpong({num_stages}));
  }

  pm->addNestedPass<mlir::triton::FuncOp>(
      mlir::createTritonAMDGPUCanonicalizePointers());
  pm->addPass(mlir::createCanonicalizerPass());
  pm->addPass(mlir::createTritonAMDGPUConvertToBufferOps(
      {rocm_cc.gfx_version(), /*allowBufferAtomics*/ true,
       /*analyzeSmallTensorOfst*/ false}));
  pm->addNestedPass<mlir::triton::FuncOp>(
      mlir::createTritonAMDGPUOptimizeBufferOpPtr());

  pm->addPass(mlir::createTritonAMDFoldTrueCmpI());
  pm->addNestedPass<mlir::triton::FuncOp>(
      mlir::createTritonAMDGPUPrepareIfCombining());
  pm->addPass(mlir::createCanonicalizerPass());
  pm->addPass(mlir::createCSEPass());
  pm->addPass(mlir::createSymbolDCEPass());
  // Unimplemented if instrumentation_mode == "fpsan"
  // pm->addPass(mlir::createTritonAMDGPUFpSanitizer());
  // pm->addPass(mt::gpu::createTritonInstrumentFpSanitizer());
}

// Based on make_llir() in
// @triton//:third_party/amd/backend/compiler.py
static void MakeLLIR(mlir::OpPassManager* pm,
                     const stream_executor::RocmComputeCapability& rocm_cc,
                     int num_stages) {
  pm->addPass(
      mlir::createTritonAMDGPUUpdateAsyncWaitCount({rocm_cc.gfx_version()}));
  pm->addPass(
      mlir::triton::AMD::createConvertWarpPipelinePass(rocm_cc.gfx_version()));
  pm->addPass(mlir::createSCFToControlFlowPass());
  pm->addPass(mlir::createInlinerPass());
  pm->addPass(mlir::createConvertIndexToLLVMPass());
  pm->addPass(mt::createAllocateAMDGPUSharedMemoryPass(rocm_cc.gfx_version()));
  pm->addPass(mt::createTritonAMDGPUMembar({rocm_cc.gfx_version()}));
  pm->addPass(mt::gpu::createTritonGPUGlobalScratchAllocationPass());
  pm->addPass(mt::createConvertTritonAMDGPUToLLVMPass(
      rocm_cc.gfx_version(), /*ftz=*/true, /*cuMode=*/false));
  pm->addPass(
      mlir::triton::AMD::createTritonAMDGPUConvertWarpSpecializeToLLVMPass(
          rocm_cc.gfx_version()));
  pm->addPass(mlir::createCanonicalizerPass());
  pm->addPass(mlir::createCSEPass());
  // Note: translateTritonGPUToLLVMIR adds line info with LLVMDIScopePass.
  pm->addPass(mlir::createConvertControlFlowToLLVMPass());
  pm->addPass(mlir::createArithToLLVMConversionPass());
  pm->addPass(mlir::createCanonicalizerPass());
  pm->addPass(mlir::createCSEPass());
  pm->addPass(mlir::createSymbolDCEPass());
  pm->addPass(mt::createConvertBuiltinFuncToLLVMPass(rocm_cc.gfx_version(),
                                                     /*ftz=*/true));
  // Clean up leftover unrealized_conversion_casts (see triton#10666).
  pm->addPass(mlir::createReconcileUnrealizedCastsPass());

  // Add XLA custom pass to implement extern_elementwise functions
  // This must run after MLIR->LLVM conversion but before final optimizations
  mlir::triton::xla::TritonXLAImplementExternElementWisePassOptions
      impl_extern_options;
  impl_extern_options.target_ = mlir::triton::xla::TargetBackend::ROCM;
  pm->addPass(mlir::triton::xla::createTritonXLAImplementExternElementWisePass(
      impl_extern_options));
}

void CreateTritonRocmPipeline(
    mlir::OpPassManager* pm,
    const stream_executor::RocmComputeCapability& rocm_cc, int num_warps,
    int num_ctas, int num_stages, int mfma_size, int kpack) {
  MakeTTIR(pm, rocm_cc);
  MakeTTGIR(pm, rocm_cc, num_warps, num_ctas, num_stages, mfma_size, kpack);
  MakeLLIR(pm, rocm_cc, num_stages);
}

}  // namespace gpu
}  // namespace xla
