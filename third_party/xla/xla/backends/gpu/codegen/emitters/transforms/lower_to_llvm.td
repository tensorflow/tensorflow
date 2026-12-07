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

#ifndef XLA_BACKENDS_GPU_CODEGEN_EMITTERS_TRANSFORMS_LOWER_TO_LLVM_TD_
#define XLA_BACKENDS_GPU_CODEGEN_EMITTERS_TRANSFORMS_LOWER_TO_LLVM_TD_

include "mlir/Pass/PassBase.td"

def LowerToLLVMPass :
   Pass<"xla-gpu-lower-to-llvm", "mlir::ModuleOp"> {
  let summary = "Lowers to LLVM (GPU Version).";

  let description = [{
    Lowers the rest to LLVM (GPU Version).
  }];

  let dependentDialects = [
    "mlir::func::FuncDialect",
    "mlir::LLVM::LLVMDialect",
    "mlir::NVVM::NVVMDialect",
    "mlir::ROCDL::ROCDLDialect",
  ];

  let options = [
    Option<"gpu_compute_capability_", "gpu_compute_capability", "std::string",
           /*default=*/"",
           "Serialized stream_executor::GpuComputeCapabilityProto.">,
    Option<"threads_per_warp_", "threads_per_warp", "int32_t", /*default=*/"0",
           "Number of threads per warp (sub-group size).">,
  ];
}

#endif  // XLA_BACKENDS_GPU_CODEGEN_EMITTERS_TRANSFORMS_LOWER_TO_LLVM_TD_
