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

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/codegen/tensor_ir/fusion_compiler.h"
#include "xla/backends/gpu/codegen/tensor_ir/tensor_ir_kernel.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {

// Stands in for the TensorIR compiler in builds without CUDA: the tensor_ir
// runtime and compiler libraries include cuda.h.
absl::StatusOr<TensorIrKernel> CompileTensorIrFusion(
    mlir::MLIRContext& context,
    const stream_executor::GpuComputeCapability& gpu_compute_capability,
    const HloFusionInstruction& fusion,
    const TensorIrFusionConfig& tensor_ir_config,
    const emitters::KernelArguments& kernel_arguments) {
  return absl::UnimplementedError(
      "The TensorIR fusion compiler is only available in CUDA builds.");
}

}  // namespace xla::gpu
