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

#ifndef XLA_BACKENDS_GPU_CODEGEN_TRITON_XTILE_COMPILER_H_
#define XLA_BACKENDS_GPU_CODEGEN_TRITON_XTILE_COMPILER_H_

#include <cstdint>
#include <ostream>
#include <string>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/PassManager.h"
#include "xla/autotuning.pb.h"
#include "xla/backends/gpu/codegen/triton/triton_kernel_source.h"
#include "xla/backends/gpu/codegen/triton/triton_wrapper_result.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/hlo_module_config.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {

// Load the MLIR dialects required for Triton IR generation.
void LoadMlirDialectsForTriton(mlir::MLIRContext& mlir_context);

// Parses a Triton MLIR module from `ir` and renames the function `call_name` to
// `kernel_name`.
absl::StatusOr<TritonKernelSource> ParseTritonModule(
    absl::string_view ir, absl::string_view call_name,
    absl::string_view kernel_name, mlir::MLIRContext& mlir_context);

// Generate Triton IR by running the provided generator and compile it into LLVM
// IR.
absl::StatusOr<TritonWrapperResult> TritonWrapper(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const se::GpuComputeCapability& cc,
    const se::DeviceDescription& device_info,
    const xla::xtile::BlockLevelParameters& block_level_parameters,
    const llvm::Triple& target_triple, const std::string& data_layout,
    mlir::MLIRContext& mlir_context);

// Creates the initial Triton module for the given fusion.
// If non-null, `num_pids` receives the number of program IDs in the schedule.
absl::StatusOr<TritonKernelSource> CreateTritonModule(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const se::DeviceDescription& device_info,
    const xla::xtile::BlockLevelParameters& block_level_parameters,
    mlir::MLIRContext& mlir_context, int64_t* absl_nullable num_pids = nullptr);

// Compiles a given Triton module to LLVM IR.
absl::StatusOr<TritonWrapperResult> CompileTritonToLLVM(
    absl::string_view kernel_name, const HloModule& hlo_module,
    const se::DeviceDescription& device_info,
    const xla::xtile::BlockLevelParameters& block_level_parameters,
    const llvm::Triple& target_triple, const std::string& data_layout,
    TritonKernelSource triton_source, mlir::MLIRContext& mlir_context,
    bool is_xla_fusion);

// Lowers `triton_source` to the MLIR LLVM/NVVM dialect.
absl::StatusOr<TritonKernelSource> LowerTritonToLlvmDialect(
    absl::string_view kernel_name, const HloModule& hlo_module,
    const se::DeviceDescription& device_info,
    const xla::xtile::BlockLevelParameters& block_level_parameters,
    TritonKernelSource triton_source, mlir::MLIRContext& mlir_context,
    bool is_xla_fusion);

// TODO(b/406472229): Move the contents of this namespace to a helpers file
// to avoid polluting `fusion_emitter.h`.
// Exposed for testing and experimental purposes only. Do not use.
namespace ir_emitter_triton_internal {

// Returns the MLIR module as a string.
inline std::string GetModuleIrString(mlir::ModuleOp triton_module,
                                     mlir::OpPrintingFlags flags = {}) {
  std::string triton_ir;
  llvm::raw_string_ostream os(triton_ir);
  triton_module.print(os, flags);
  return triton_ir;
}

// Creates the shared XTile module for the given fusion before lowering to
// Triton. If non-null, `num_pids` receives the number of program IDs in the
// schedule. Exposed for testing and experimental tools only.
absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> CreateXTileModule(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const se::DeviceDescription& device_info,
    const xla::xtile::BlockLevelParameters& block_level_parameters,
    mlir::MLIRContext& mlir_context, int64_t* absl_nullable num_pids = nullptr);

// This function lowers the shared dialect module to Triton. It is exposed for
// testing with the same motivation as EmitXTileModule.
//
// The `fusion` instruction should be the one that was used to create the shared
// dialect module.
absl::Status LowerXTileToTriton(
    mlir::ModuleOp xtile_dialect_module, mlir::MLIRContext& mlir_context,
    const HloFusionInstruction& fusion,
    const se::DeviceDescription& device_info,
    const xla::xtile::BlockLevelParameters& block_level_parameters);

}  // namespace ir_emitter_triton_internal
}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_TRITON_XTILE_COMPILER_H_
