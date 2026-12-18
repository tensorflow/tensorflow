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

#ifndef XLA_BACKENDS_CPU_CODEGEN_IR_COMPILER_H_
#define XLA_BACKENDS_CPU_CODEGEN_IR_COMPILER_H_

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/thread_annotations.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "llvm/ExecutionEngine/Orc/IRCompileLayer.h"
#include "llvm/IR/FMF.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Error.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/hlo_module_config.h"

namespace xla::cpu {

// IrCompiler compiles LLVM modules to object files using LLVM compilation
// pipeline customized for XLA:CPU. Default LLVM compilation pipeline is
// optimized for compiling LLVM IR produced by Clang, and in XLA we are a lot
// more constrained and produce a very different IR.
class IrCompiler : public llvm::orc::IRCompileLayer::IRCompiler {
 public:
  // Returns an instance of `llvm::TargetMachine` for a compilation. It can be
  // a shared `llvm::TargetMachine` if compilation is single threaded, or must
  // be a unique instance of `llvm::TargetMachine` if compilation is multi
  // threaded (because `llvm::TargetMachine` is not thread safe).
  //
  // See `llvm::orc::ConcurrentIRCompiler` to see corresponding API in ORC.
  using TargetMachineBuilder =
      std::function<absl::StatusOr<std::unique_ptr<llvm::TargetMachine>>()>;

  // Options for configuring the LLVM compilation pipeline and optimizations.
  struct Options {
    llvm::CodeGenOptLevel opt_level = llvm::CodeGenOptLevel::None;
    bool optimize_for_size = false;

    TargetMachineOptions target_machine_options;

    llvm::FastMathFlags fast_math_flags;

    bool disable_slp_vectorizer = false;

    bool disable_loop_unrolling = false;
    bool disable_platform_dependent_math = false;

    // Instruments the generated code with msan. Code that runs in-process
    // (i.e. JIT-compiled code) must be instrumented iff the host is; see
    // HostMsanEnabled() and HostMsanTrackOrigins().
    bool msan_enabled = false;
    // Level of msan origin tracking (0 = off, 1 = without store history,
    // 2 = with store history).
    int msan_track_origins = 0;

    bool dfsan_enabled = false;
    std::vector<std::string> dfsan_abi_list_files;

    // Relocation and code models for inferred target machines. When unset,
    // `EngineBuilder`'s JIT defaults are used.
    std::optional<llvm::Reloc::Model> reloc_model = std::nullopt;
    std::optional<llvm::CodeModel::Model> code_model = std::nullopt;
  };

  // Compilation hooks for intercepting IR compilation stages.
  struct CompilationHooks {
    std::function<void(const llvm::Module&)> pre_optimization;
    std::function<void(const llvm::Module&)> post_optimization;
    std::function<void(const llvm::Module&, const llvm::object::ObjectFile&)>
        post_codegen;
  };

  static std::unique_ptr<IrCompiler> Create(llvm::TargetOptions target_options,
                                            Options options,
                                            CompilationHooks hooks);

  IrCompiler(TargetMachineBuilder target_machine_builder, Options options,
             CompilationHooks hooks);

  // Infers the `llvm::TargetMachine` for the targeted host. When `reloc_model`
  // or `code_model` is unset, `EngineBuilder`'s JIT defaults are used.
  static absl::StatusOr<std::unique_ptr<llvm::TargetMachine>>
  InferTargetMachine(
      const llvm::TargetOptions& target_options,
      llvm::CodeGenOptLevel opt_level,
      const TargetMachineOptions& target_machine_options,
      bool msan_enabled = false,
      std::optional<llvm::Reloc::Model> reloc_model = std::nullopt,
      std::optional<llvm::CodeModel::Model> code_model = std::nullopt);

  // Returns a target machine builder that uses `InferTargetMachine` defined
  // above to infer the target machine for the given options.
  static TargetMachineBuilder InferTargetMachineBuilder(
      const llvm::TargetOptions& target_options,
      llvm::CodeGenOptLevel opt_level,
      const TargetMachineOptions& target_machine_options,
      bool msan_enabled = false,
      std::optional<llvm::Reloc::Model> reloc_model = std::nullopt,
      std::optional<llvm::CodeModel::Model> code_model = std::nullopt);

  // Initializes the LLVM targets that XLA:CPU can compile for, unless already
  // initialized. `InferTargetMachine` and `MsanTargetFeatureOverrides` do this
  // implicitly.
  static void InitializeTargets();

  // Returns true if the host is built with msan.
  static bool HostMsanEnabled();

  // Returns the host's msan origin tracking level, or 0 if the host is not
  // built with msan.
  static int HostMsanTrackOrigins();

  // Adjusts `target_options` for msan-instrumented code.
  static void AdjustTargetOptionsForMsan(llvm::TargetOptions& target_options);

  // Returns the target features to append to `features` to work around LLVM
  // bugs in msan-instrumented code for `cpu` on `triple`. Returns an empty
  // vector if no workaround is needed.
  static std::vector<std::string> MsanTargetFeatureOverrides(
      const llvm::Triple& triple, absl::string_view cpu,
      absl::string_view features);

  // Compiles a `module` to an ObjectFile.
  llvm::Expected<std::unique_ptr<llvm::MemoryBuffer>> operator()(
      llvm::Module& module) final;

  // Runs the IR passes on the given module.
  llvm::Error RunIrPasses(llvm::Module& module,
                          llvm::TargetMachine* target_machine) const;

  static llvm::CodeGenOptLevel GetCodeGenOptLevel(
      const HloModuleConfig& module_config);

  // Build the target machine and add any target specific features.
  absl::StatusOr<std::unique_ptr<llvm::TargetMachine>> build_target_machine()
      const;

  const Options& options() const { return options_; }

  void register_compilation_hooks(CompilationHooks hooks) {
    absl::MutexLock lock(mutex_);
    hooks_ = std::move(hooks);
  }

 private:
  // Emits machine code for the given module.
  std::unique_ptr<llvm::MemoryBuffer> EmitMachineCode(
      llvm::Module& module, llvm::TargetMachine* target_machine) const;

  TargetMachineBuilder target_machine_builder_;
  Options options_;

  // IRCompiler can be called in concurrently when JitCompiler compiles multiple
  // modules concurrently, we need to make sure that we don't introduce data
  // races when calling user provided compilation hooks.
  absl::Mutex mutex_;
  CompilationHooks hooks_ ABSL_GUARDED_BY(mutex_);

  // Runs the enabled sanitizer passes. Must be the last IR transformation,
  // otherwise any later pass would produce uninstrumented code.
  void RunSanitizerPasses(llvm::Module& module,
                          llvm::ModuleAnalysisManager& mam) const;

  // Injects MSAN emulated TLS symbols into the module. This is needed for
  // supporting MSAN in JIT'ed and AOT'ed code.
  void InjectMsanEmulatedTls(llvm::Module& module) const;
};

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_CODEGEN_IR_COMPILER_H_
