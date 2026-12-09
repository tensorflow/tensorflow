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

#ifndef XLA_BACKENDS_GPU_CODEGEN_KERNEL_COMPILER_H_
#define XLA_BACKENDS_GPU_CODEGEN_KERNEL_COMPILER_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/any_invocable.h"
#include "absl/strings/string_view.h"
#include "llvm/IR/Module.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/core/mlir_context_pool.h"
#include "xla/backends/gpu/codegen/gpu_kernel_spec.h"
#include "xla/backends/gpu/codegen/tensor_ir/tensor_ir_kernel.h"
#include "xla/backends/gpu/codegen/triton/triton_kernel_source.h"
#include "xla/backends/gpu/codegen/triton/triton_wrapper_result.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/kernel_definition.h"
#include "xla/codegen/llvm_kernel_source.h"
#include "xla/codegen/mlir_kernel_source.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
using BorrowedMlirContext = MlirContextPool::BorrowedObject;
using MlirKernelDefinition = KernelDefinition<MlirKernelSource, GpuKernelSpec>;

// Abstract base class for asynchronous kernel compilation.
//
// Defines an interface for compiling kernel sources. Implementations of this
// interface handle lowering MLIR or LLVM kernel sources into target binaries or
// executable Thunks.
//
// The compilation process is asynchronous, returning a xla::Future that will
// eventually hold the compiled std::unique_ptr<Thunk> or binary bytes. This
// design allows for non blocking compilation and potential parallelism in
// compilation workflows.
class KernelCompiler {
 public:
  using ModuleHook = absl::AnyInvocable<void(const llvm::Module&)>;

  KernelCompiler() = default;
  KernelCompiler(KernelCompiler&& other) = default;
  KernelCompiler& operator=(KernelCompiler&& other) = default;

  KernelCompiler(const KernelCompiler&) = delete;
  KernelCompiler& operator=(const KernelCompiler&) = delete;

  virtual ~KernelCompiler() = default;

  // Compiles the given MLIR kernel definition asynchronously into a Thunk.
  virtual xla::Future<std::unique_ptr<Thunk>> Compile(
      Thunk::ThunkInfo thunk_info, MlirKernelDefinition kernel_def,
      absl::string_view fingerprint, BorrowedMlirContext borrowed_context,
      const HloModule& hlo_module, int unroll_factor) = 0;

  // Compiles the given Triton kernel source to LLVM IR asynchronously.
  virtual xla::Future<TritonWrapperResult> CompileTritonToLlvm(
      absl::string_view kernel_name, const HloModule& hlo_module,
      const se::DeviceDescription& device_info,
      const xla::xtile::BlockLevelParameters& block_level_parameters,
      const llvm::Triple& target_triple, const std::string& data_layout,
      TritonKernelSource triton_source, BorrowedMlirContext borrowed_context,
      bool is_xla_fusion) = 0;

  // Compiles the given TensorIR fusion to a kernel asynchronously. `fusion`
  // must outlive the returned future.
  virtual xla::Future<TensorIrKernel> CompileTensorIrFusion(
      const HloFusionInstruction& fusion,
      const TensorIrFusionConfig& tensor_ir_config,
      const emitters::KernelArguments& kernel_arguments,
      BorrowedMlirContext borrowed_context) = 0;

  virtual xla::Future<std::vector<uint8_t>> CompileToTargetBinary(
      MlirKernelDefinition kernel_def, absl::string_view fingerprint,
      BorrowedMlirContext borrowed_context, const HloModule& hlo_module,
      int unroll_factor) = 0;

  virtual xla::Future<std::vector<uint8_t>> CompileToTargetBinary(
      LlvmKernelSource kernel_source, absl::string_view fingerprint,
      std::optional<GpuKernelSpec> kernel_spec) = 0;

  // Sets a callback to be called prior to llvm::Module compilation.
  void SetPreOptimizationHook(ModuleHook hook) {
    pre_optimization_hook_ = std::move(hook);
  }
  ModuleHook& pre_optimization_hook() { return pre_optimization_hook_; }

 private:
  ModuleHook pre_optimization_hook_;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_KERNEL_COMPILER_H_
