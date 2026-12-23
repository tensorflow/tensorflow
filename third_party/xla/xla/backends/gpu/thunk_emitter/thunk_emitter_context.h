/* Copyright 2017 The OpenXLA Authors.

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

#ifndef XLA_BACKENDS_GPU_THUNK_EMITTER_THUNK_EMITTER_CONTEXT_H_
#define XLA_BACKENDS_GPU_THUNK_EMITTER_THUNK_EMITTER_CONTEXT_H_

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/TargetParser/Triple.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/backends/gpu/codegen/kernel_compiler.h"
#include "xla/backends/gpu/runtime/gpu_executable.h"
#include "xla/backends/gpu/runtime/host_execute_thunk.h"
#include "xla/backends/gpu/runtime/thunk_id.h"
#include "xla/backends/gpu/thunk_emitter/execution_stream_assignment.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"
#include "xla/core/mlir_context_pool.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/transforms/call_inliner.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/service/name_uniquer.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {
// Maps host offloading start ops to their async events so we can emit done
// thunk sharing events with corresponding start thunk.
using InstructionToHostExecuteAsyncEvents =
    absl::flat_hash_map<const HloInstruction*,
                        std::shared_ptr<HostExecuteAsyncEvents>>;

// ThunkEmitterContext encapsulates common (mutable and immutable) data
// structures used during thunk emission, such as the buffer assignment and the
// name uniquer.
class ThunkEmitterContext {
 public:
  // Creates a context whose emitters look up kernels in kernel_cache.
  //
  // Example:
  //
  //   KernelCacheView(&local)          -> reuse within this module only
  //   shared.MakeView(module, device)  -> reuse across modules
  //
  // The cache behind kernel_cache must outlive this context.
  ThunkEmitterContext(
      const HloModule* hlo_module, const BufferAssignment* buffer_assignment,
      const ExecutionStreamAssignment* execution_stream_assignment,
      absl::string_view platform_name, const GpuTopology& gpu_topology,
      mlir::MLIRContext* mlir_context, llvm::Triple target_triple,
      std::string data_layout, KernelCompiler* compiler,
      xla::cpu::TargetMachineOptions cpu_target_machine_options,
      MlirContextPool* pool, KernelCacheView kernel_cache)
      : hlo_module_(hlo_module),
        buffer_assignment_(buffer_assignment),
        execution_stream_assignment_(execution_stream_assignment),
        platform_name_(platform_name),
        gpu_topology_(gpu_topology),
        mlir_context_(mlir_context),
        kernel_cache_(std::move(kernel_cache)),
        data_layout_(std::move(data_layout)),
        target_triple_(std::move(target_triple)),
        compiler_(compiler),
        cpu_target_machine_options_(std::move(cpu_target_machine_options)),
        mlir_context_pool_(pool) {
    CHECK(gpu_topology_.has_gpu_target_config())
        << "GpuTopology must have a valid GpuTargetConfig when used for IR "
           "emission.";
  }

  // Disallow copy and assign.
  ThunkEmitterContext(const ThunkEmitterContext&) = delete;
  ThunkEmitterContext& operator=(const ThunkEmitterContext&) = delete;

  // Simple accessors.
  const HloModule& hlo_module() const { return *hlo_module_; }
  const BufferAssignment& buffer_assignment() const {
    return *buffer_assignment_;
  }
  const ExecutionStreamAssignment& execution_stream_assignment() const {
    return *execution_stream_assignment_;
  }
  absl::string_view platform_name() const { return platform_name_; }
  const se::DeviceDescription& gpu_device_info() const {
    CHECK(gpu_topology_.has_gpu_target_config());
    return gpu_topology_.gpu_target_config().device_description;
  }
  const GpuTopology& gpu_topology() const { return gpu_topology_; }
  const se::GpuComputeCapability& gpu_compute_capability() const {
    return gpu_device_info().gpu_compute_capability();
  }

  const xla::cpu::TargetMachineOptions& cpu_target_machine_options() const {
    return cpu_target_machine_options_;
  }

  mlir::MLIRContext* mlir_context() { return mlir_context_; }

  const std::string& data_layout() { return data_layout_; }
  const llvm::Triple& target_triple() { return target_triple_; }

  absl::StatusOr<InlinedModule*> get_inlined_module() {
    if (inlined_module_ == nullptr) {
      ABSL_ASSIGN_OR_RETURN(InlinedModule inlined_module,
                       GetInlinedModule(hlo_module_));
      inlined_module_ =
          std::make_unique<InlinedModule>(std::move(inlined_module));
    }
    return inlined_module_.get();
  }

  std::vector<GpuExecutable::ConstantInfo>& constants() { return constants_; }

  const DebugOptions& debug_options() const {
    return hlo_module_->config().debug_options();
  }

  KernelCacheView& kernel_cache() { return kernel_cache_; }

  InstructionToHostExecuteAsyncEvents&
  instruction_to_host_execute_async_events() {
    return instruction_to_host_execute_async_events_;
  }

  ThunkId GetNextThunkId() { return thunk_id_generator_.GetNextThunkId(); }

  // Compute the kernel name. The opcode string may contain "-" which cannot be
  // in a PTX function name, so sanitize the name before uniquifying it.
  std::string GetSanitizedUniqueName(const std::string& suggested_name) {
    return name_uniquer_.GetUniqueName(
        llvm_ir::SanitizeFunctionName(suggested_name));
  }

  std::unique_ptr<llvm::Module> CreateLLVMModule(
      const std::string& module_name, llvm::LLVMContext& llvm_context) {
    auto llvm_module =
        std::make_unique<llvm::Module>(module_name, llvm_context);
    llvm_module->setTargetTriple(target_triple_);
    llvm_module->setDataLayout(data_layout_);
    return llvm_module;
  }

  KernelCompiler* kernel_compiler() { return compiler_; }

  BorrowedMlirContext BorrowMlirContext() {
    auto context = mlir_context_pool_->GetOrCreate();
    // Due to generator, always ok.
    CHECK_OK(context.status());
    return std::move(*context);
  }

 private:
  const HloModule* hlo_module_;
  const BufferAssignment* buffer_assignment_;
  const ExecutionStreamAssignment* execution_stream_assignment_;
  absl::string_view platform_name_;
  const GpuTopology& gpu_topology_;
  mlir::MLIRContext* mlir_context_;
  NameUniquer name_uniquer_;
  std::vector<GpuExecutable::ConstantInfo> constants_;
  KernelCacheView kernel_cache_;
  std::unique_ptr<InlinedModule> inlined_module_;
  const std::string data_layout_;
  llvm::Triple target_triple_;

  InstructionToHostExecuteAsyncEvents instruction_to_host_execute_async_events_;

  // Generates unique IDs for thunk creation.
  ThunkIdGenerator thunk_id_generator_;

  KernelCompiler* compiler_;
  const xla::cpu::TargetMachineOptions cpu_target_machine_options_;
  MlirContextPool* mlir_context_pool_;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_THUNK_EMITTER_THUNK_EMITTER_CONTEXT_H_
