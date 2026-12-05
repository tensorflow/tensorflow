/* Copyright 2020 The TensorFlow Authors. All Rights Reserved.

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

#include "llvm/Support/LogicalResult.h"
#include "mlir/InitAllDialects.h"  // from @llvm-project
#include "mlir/InitAllPasses.h"  // from @llvm-project
#include "mlir/Tools/mlir-opt/MlirOptMain.h"  // from @llvm-project
#include "stablehlo/dialect/Register.h"  // from @stablehlo
#include "tensorflow/compiler/mlir/tensorflow/dialect_registration.h"
#include "tensorflow/compiler/mlir/tools/kernel_gen/ir/tf_framework_ops.h"
#include "tensorflow/compiler/mlir/tools/kernel_gen/transforms/passes.h"
#include "xla/mlir_hlo/deallocation/transforms/passes.h"
#include "xla/mlir_hlo/mhlo/IR/register.h"
#include "xla/mlir_hlo/mhlo/transforms/passes.h"

int main(int argc, char **argv) {
  mlir::registerAllPasses();
  mlir::mhlo::registerAllMhloPasses();
  // Register all kernel_gen passes except GpuKernelToBlobPass, which links
  // prebuilt CUDA/ROCm compiler libraries (incompatible with MSan) and is not
  // used by kernel-gen-opt tests. Keep this list in sync with
  // transforms/passes.td.
  mlir::kernel_gen::registerTFKernelToLLVMPass();
  mlir::kernel_gen::registerEmbedTFFrameworkPass();
  mlir::kernel_gen::registerRewriteTFFrameworkAssert();
  mlir::kernel_gen::registerFuncToJITInvocationPass();
  mlir::kernel_gen::registerBufferReusePass();
  mlir::kernel_gen::registerShapeToDescriptorsPass();
  mlir::kernel_gen::registerKernelgenFinalBufferizePass();
  mlir::kernel_gen::registerParallelLoopsToSequential();
  mlir::kernel_gen::registerPropagateTfAbiKnowledgeToKernels();
  mlir::kernel_gen::registerPropagateShapeKnowledgeToKernels();
  mlir::kernel_gen::registerFuseInnerParallelLoopsPass();
  mlir::kernel_gen::registerCopyCleanupPass();
  mlir::kernel_gen::registerShapeSimplificationPass();
  mlir::kernel_gen::registerMergeAssumingOpsPass();
  mlir::kernel_gen::registerBroadcastPropagationPass();
  mlir::kernel_gen::registerLegalizeTensorReshapePass();
  mlir::deallocation::registerDeallocationPasses();

  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  mlir::mhlo::registerAllMhloDialects(registry);
  mlir::stablehlo::registerAllDialects(registry);
  mlir::RegisterAllTensorFlowDialects(registry);

  registry.insert<mlir::kernel_gen::tf_framework::TFFrameworkDialect>();

  return failed(
      mlir::MlirOptMain(argc, argv, "MLIR HLO pass driver\n", registry));
}
