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

#ifndef XLA_BACKENDS_GPU_CODEGEN_CUBIN_CUSTOM_KERNEL_COMPILER_H_
#define XLA_BACKENDS_GPU_CODEGEN_CUBIN_CUSTOM_KERNEL_COMPILER_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/any_invocable.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/optional_ref.h"
#include "llvm/IR/Module.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/codegen/kernel_compiler.h"
#include "xla/backends/gpu/codegen/tensor_ir/tensor_ir_kernel.h"
#include "xla/backends/gpu/codegen/triton/triton_kernel_source.h"
#include "xla/backends/gpu/codegen/triton/triton_wrapper_result.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/llvm_kernel_source.h"
#include "xla/codegen/mlir_kernel_source.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/gpu_topology.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/xla.pb.h"

namespace xla::gpu {

// LlvmIrCompiler abstracts compilation of LLVM IR to target binary.
// Takes the LLVM module, device description, and debug options as input.
// Returns the compiled binary as a vector of bytes or an error status.
using LlvmIrCompiler = absl::AnyInvocable<absl::StatusOr<std::vector<uint8_t>>(
    llvm::Module& module, absl::optional_ref<const GpuKernelSpec> spec,
    absl::string_view kernel_fingerprint,
    const stream_executor::DeviceDescription& descr, const DebugOptions& opts)>;

// Implementation of KernelCompiler that compiles MLIR, Triton, and LLVM IR
// kernel sources to target binaries and Thunks.
//
// Note: CubinCustomKernelCompiler utilizes provided threadpool.
// If threadpool is not provided, the compilation happens
// fully within this call, and the result is returned as an immediately ready
// Future.
class CubinCustomKernelCompiler final : public KernelCompiler {
 public:
  CubinCustomKernelCompiler(LlvmIrCompiler compiler,
                            const se::DeviceDescription& gpu_device_info,
                            const DebugOptions& debug_options,
                            const GpuTopology& gpu_topology,
                            llvm::Triple target_triple, std::string data_layout,
                            tsl::thread::ThreadPool* thread_pool = nullptr)
      : compiler_(std::move(compiler)),
        device_info_(gpu_device_info),
        debug_options_(debug_options),
        thread_pool_(thread_pool),
        gpu_topology_(gpu_topology),
        target_triple_(std::move(target_triple)),
        data_layout_(std::move(data_layout)) {}

  xla::Future<std::unique_ptr<Thunk>> Compile(
      Thunk::ThunkInfo thunk_info, MlirKernelDefinition kernel_def,
      absl::string_view fingerprint, BorrowedMlirContext borrowed_context,
      const HloModule& hlo_module, int unroll_factor) override;

  xla::Future<std::vector<uint8_t>> CompileToTargetBinary(
      MlirKernelDefinition kernel_def, absl::string_view fingerprint,
      BorrowedMlirContext borrowed_context, const HloModule& hlo_module,
      int unroll_factor) override;

  xla::Future<std::vector<uint8_t>> CompileToTargetBinary(
      LlvmKernelSource kernel_source, absl::string_view fingerprint,
      std::optional<GpuKernelSpec> kernel_spec) override;

  xla::Future<TritonWrapperResult> CompileTritonToLlvm(
      absl::string_view kernel_name, const HloModule& hlo_module,
      const se::DeviceDescription& device_info,
      const xla::xtile::BlockLevelParameters& block_level_parameters,
      const llvm::Triple& target_triple, const std::string& data_layout,
      TritonKernelSource triton_source, BorrowedMlirContext borrowed_context,
      bool is_xla_fusion) override;

  xla::Future<TensorIrKernel> CompileTensorIrFusion(
      const HloFusionInstruction& fusion,
      const TensorIrFusionConfig& tensor_ir_config,
      const emitters::KernelArguments& kernel_arguments,
      BorrowedMlirContext borrowed_context) override;

 private:
  absl::StatusOr<std::vector<uint8_t>> CompileToCubinImpl(
      absl::optional_ref<const GpuKernelSpec> spec,
      absl::string_view fingerprint, LlvmKernelSource kernel_source);

  absl::StatusOr<std::vector<uint8_t>> CompileMlirToCubinImpl(
      const GpuKernelSpec& spec, MlirKernelSource mlir_source,
      absl::string_view fingerprint, BorrowedMlirContext borrowed_context,
      const HloModule& hlo_module, int unroll_factor);

  absl::StatusOr<std::unique_ptr<Thunk>> CompileImpl(
      Thunk::ThunkInfo thunk_info, MlirKernelDefinition kernel_def,
      absl::string_view fingerprint, BorrowedMlirContext borrowed_context,
      const HloModule& hlo_module, int unroll_factor);

  LlvmIrCompiler compiler_;
  const se::DeviceDescription device_info_;
  const DebugOptions debug_options_;
  tsl::thread::ThreadPool* thread_pool_;
  const GpuTopology& gpu_topology_;
  llvm::Triple target_triple_;
  std::string data_layout_;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_CUBIN_CUSTOM_KERNEL_COMPILER_H_
