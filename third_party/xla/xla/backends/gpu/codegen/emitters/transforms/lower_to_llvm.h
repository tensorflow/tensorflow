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
#ifndef XLA_BACKENDS_GPU_CODEGEN_EMITTERS_TRANSFORMS_LOWER_TO_LLVM_H_
#define XLA_BACKENDS_GPU_CODEGEN_EMITTERS_TRANSFORMS_LOWER_TO_LLVM_H_

#include <cstdint>
#include <memory>
#include <string>

#include "mlir/Pass/Pass.h"

namespace stream_executor {
class GpuComputeCapability;
}  // namespace stream_executor

namespace xla::gpu {

#define GEN_PASS_DECL
#include "xla/backends/gpu/codegen/emitters/transforms/lower_to_llvm.h.inc"

std::unique_ptr<mlir::Pass> createLowerToLLVMPass(
    const stream_executor::GpuComputeCapability& gpu_cc,
    int32_t threads_per_warp = 0);

#define GEN_PASS_REGISTRATION
#include "xla/backends/gpu/codegen/emitters/transforms/lower_to_llvm.h.inc"

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_EMITTERS_TRANSFORMS_LOWER_TO_LLVM_H_
