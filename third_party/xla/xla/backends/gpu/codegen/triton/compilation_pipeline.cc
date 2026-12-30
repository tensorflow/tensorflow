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

#include "xla/backends/gpu/codegen/triton/compilation_pipeline.h"

#include <cassert>

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "xla/backends/gpu/codegen/emitters/transforms/passes.h"
#include "xla/backends/gpu/codegen/triton/transforms/passes.h"
#include "xla/codegen/emitters/transforms/passes.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_compute_capability.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/sycl/oneapi_compute_capability.h"

namespace xla::gpu {

void CreateTritonXlaPipeline(
    mlir::OpPassManager* pm,
    const stream_executor::GpuComputeCapability& gpu_cc,
    const TritonXlaPipelineOptions& options) {
  pm->addPass(mlir::triton::xla::createTritonXLASqueezeDimsPass());
  pm->addPass(mlir::triton::xla::createTritonXLAFoldTransposePass());
  pm->addPass(mlir::triton::xla::createTritonXLALowerXTilePass());
  pm->addPass(mlir::triton::xla::createTritonXLALowerBlockBarrierPass());
  pm->addPass(mlir::triton::xla::createTritonXLALowerAtomicsPass());
  pm->addPass(mlir::triton::xla::createTritonXLALowerGetTidPass());
  mlir::triton::xla::StableHLOLowerToTritonPassOptions stablehlo_raw_options;
  stablehlo_raw_options.warp_specialization_allowed_ =
      options.warp_specialization_allowed;
  pm->addPass(mlir::triton::xla::createStableHLOLowerToTritonPass(
      stablehlo_raw_options));
  pm->addPass(mlir::triton::xla::createTritonXLAFoldReshapeAroundForLoopPass());

  pm->addPass(emitters::createSafeIntegerArithmeticPass());
  pm->addNestedPass<mlir::func::FuncOp>(emitters::createSimplifyArithPass());
  pm->addPass(mlir::triton::xla::createUnsupportedElementwiseToTritonPass());

  auto* cuda_cc = gpu_cc.cuda_compute_capability();
  bool is_at_least_hopper = cuda_cc != nullptr && cuda_cc->IsAtLeastHopper();

  auto* rocm_cc = gpu_cc.rocm_compute_capability();
  bool rocm_supports_tdm = rocm_cc != nullptr && rocm_cc->has_tdm_support();

  if (options.rewrite_int4) {
    mlir::triton::xla::LoadInt4RewritePassOptions load_int4_options;
    load_int4_options.enable_bf16x2_ = is_at_least_hopper;
    pm->addPass(
        mlir::triton::xla::createLoadInt4RewritePass(load_int4_options));
  }

  if (options.enable_pdl) {
    pm->addPass(createInsertPDLPass());
  }
  pm->addPass(
      mlir::triton::xla::createTritonXLACollapseContiguousMinorDimsPass());
  mlir::triton::xla::TritonXLAExtractInsertToTritonPassOptions
      extract_insert_options;
  extract_insert_options.allow_tma_ = options.allow_tma && is_at_least_hopper;
  extract_insert_options.allow_tdm_ = rocm_supports_tdm;
  extract_insert_options.num_stages_ = options.num_stages;
  extract_insert_options.poison_oob_loads_ = options.poison_oob_loads;
  pm->addPass(mlir::triton::xla::createTritonXLAExtractInsertToTritonPass(
      extract_insert_options));
  if (options.enable_pdl) {
    pm->addPass(createLowerPdlWaitPass());
  }

  // Lower affine expressions into arithmetic ops.
  pm->addPass(mlir::createLowerAffinePass());

  // Lower xla_gpu.apply_indexing into arithmetic ops.
  pm->addPass(emitters::createSimplifyAffinePass());
  pm->addPass(createConvertIndexTypePass());
  pm->addPass(mlir::createCompositeFixedPointPass(
      "TritonXLAUnswitchLoopsComposite", [](mlir::OpPassManager& pm) {
        // Loop unswitcher needs loop invariant code to be outside of the loop.
        pm.addPass(mlir::createLoopInvariantCodeMotionPass());
        pm.addPass(mlir::triton::xla::createTritonXLAUnswitchLoopsPass());
        pm.addPass(mlir::createCanonicalizerPass());
      }));
}

void CreateTritonCudaPipeline(
    mlir::OpPassManager* pm,
    const stream_executor::CudaComputeCapability& cuda_cc, int num_warps,
    int num_ctas, int num_stages);

void CreateTritonRocmPipeline(
    mlir::OpPassManager* pm,
    const stream_executor::RocmComputeCapability& rocm_cc, int num_warps,
    int num_ctas, int num_stages, int mfma_size, int kpack);

void CreateTritonOneAPIPipeline(
    mlir::OpPassManager* pm,
    const stream_executor::OneAPIComputeCapability& oneapi_cc, int num_warps,
    int num_ctas, int num_stages);

void CreateTritonPipeline(mlir::OpPassManager* pm,
                          const stream_executor::GpuComputeCapability& gpu_cc,
                          int num_warps, int num_ctas, int num_stages,
                          int mfma_size, int kpack) {
  if (auto* cuda_cc = gpu_cc.cuda_compute_capability()) {
    return CreateTritonCudaPipeline(pm, *cuda_cc, num_warps, num_ctas,
                                    num_stages);
  }
  if (auto* oneapi_cc = gpu_cc.oneapi_compute_capability()) {
    return CreateTritonOneAPIPipeline(pm, *oneapi_cc, num_warps, num_ctas,
                                      num_stages);
  }

  CreateTritonRocmPipeline(pm, *gpu_cc.rocm_compute_capability(), num_warps,
                           num_ctas, num_stages, mfma_size, kpack);
}

}  // namespace xla::gpu
