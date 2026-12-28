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

#include <cstdint>
#include <string>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/backends/gpu/codegen/triton/triton_kernel_source.h"
#include "xla/backends/gpu/codegen/triton/triton_wrapper_result.h"
#include "xla/backends/gpu/codegen/triton/xtile_compiler.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {

void LoadMlirDialectsForTriton(mlir::MLIRContext& mlir_context) {}

absl::StatusOr<TritonKernelSource> ParseTritonModule(
    absl::string_view ir, absl::string_view call_name,
    absl::string_view kernel_name, mlir::MLIRContext& mlir_context) {
  return absl::UnimplementedError("XLA was built without Triton support.");
}

absl::StatusOr<TritonWrapperResult> TritonWrapper(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const se::GpuComputeCapability& cc,
    const se::DeviceDescription& device_info,
    const xla::xtile::BlockLevelParameters& block_level_parameters,
    const llvm::Triple& target_triple, const std::string& data_layout,
    mlir::MLIRContext& mlir_context) {
  return absl::UnimplementedError("XLA was built without Triton support.");
}

absl::StatusOr<TritonKernelSource> CreateTritonModule(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const se::DeviceDescription& device_info,
    const xla::xtile::BlockLevelParameters& block_level_parameters,
    mlir::MLIRContext& mlir_context, int64_t* absl_nullable num_pids) {
  return absl::UnimplementedError("XLA was built without Triton support.");
}

absl::StatusOr<TritonWrapperResult> CompileTritonToLLVM(
    absl::string_view kernel_name, const HloModule& hlo_module,
    const se::DeviceDescription& device_info,
    const xla::xtile::BlockLevelParameters& block_level_parameters,
    const llvm::Triple& target_triple, const std::string& data_layout,
    TritonKernelSource triton_source, mlir::MLIRContext& mlir_context,
    bool is_xla_fusion) {
  return absl::UnimplementedError("XLA was built without Triton support.");
}

absl::StatusOr<TritonKernelSource> LowerTritonToLlvmDialect(
    absl::string_view kernel_name, const HloModule& hlo_module,
    const se::DeviceDescription& device_info,
    const xla::xtile::BlockLevelParameters& block_level_parameters,
    TritonKernelSource triton_source, mlir::MLIRContext& mlir_context,
    bool is_xla_fusion) {
  return absl::UnimplementedError("XLA was built without Triton support.");
}

namespace ir_emitter_triton_internal {

absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> CreateXTileModule(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const se::DeviceDescription& device_info,
    const xla::xtile::BlockLevelParameters& block_level_parameters,
    mlir::MLIRContext& mlir_context, int64_t* absl_nullable num_pids) {
  return absl::UnimplementedError("XLA was built without Triton support.");
}

absl::Status LowerXTileToTriton(
    mlir::ModuleOp xtile_dialect_module, mlir::MLIRContext& mlir_context,
    const HloFusionInstruction& fusion,
    const se::DeviceDescription& device_info,
    const xla::xtile::BlockLevelParameters& block_level_parameters) {
  return absl::UnimplementedError("XLA was built without Triton support.");
}

}  // namespace ir_emitter_triton_internal

}  // namespace xla::gpu
