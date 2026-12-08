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
#ifndef XLA_PYTHON_IFRT_IR_COMPILATION_COMPILER_H_
#define XLA_PYTHON_IFRT_IR_COMPILATION_COMPILER_H_

#include <memory>

#include "absl/base/nullability.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/string_view.h"
#include "xla/python/ifrt/client.h"
#include "xla/python/ifrt/compiler.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/executable.h"
#include "xla/python/ifrt/ir/compilation/atom_program_compiler.h"
#include "xla/python/ifrt/ir/compilation/compiled_ifrt_ir_program.h"
#include "xla/python/ifrt/ir/ifrt_ir_program.h"
#include "xla/python/ifrt/program.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/topology.h"
#include "xla/tsl/concurrency/future.h"

namespace xla {
namespace ifrt {

// Implements the IFRT IR compiler. Accepts `IfrtIRProgram` and returns a
// `LoadedExecutable` that runs the compiled IR program.
class IfrtIrProgramCompiler final
    : public RTTIExtends<IfrtIrProgramCompiler, Compiler> {
 public:
  static char ID;  // NOLINT

  // Callback that creates an `AtomProgramCompiler` from the given compile
  // options.
  using AtomProgramCompilerFactory =
      absl::AnyInvocable<absl::StatusOr<std::unique_ptr<AtomProgramCompiler>>(
          const IfrtIRCompileOptions&) const>;

  IfrtIrProgramCompiler(
      Client* absl_nonnull client,
      AtomProgramCompilerFactory atom_program_compiler_factory);

  // Compiles an `IfrtIRProgram` and its outlined atom programs without loading
  // them onto devices.
  tsl::Future<ExecutableRef> Compile(std::unique_ptr<Program> program,
                                     std::unique_ptr<CompileOptions> options);

  tsl::Future<ExecutableRef> Compile(
      std::unique_ptr<Program> program, const Topology& topology,
      std::unique_ptr<CompileOptions> options) override;

  // Compiles an `IfrtIRProgram` and compiles-and-loads its outlined atom
  // programs onto devices, returning a `CompiledIfrtIrProgram` ready to wrap
  // in an `IfrtIrLoadedExecutable`.
  tsl::Future<std::shared_ptr<CompiledIfrtIrProgram>>
  CompileAndLoadAtomPrograms(std::unique_ptr<Program> program,
                             std::unique_ptr<CompileOptions> options);

  tsl::Future<LoadedExecutableRef> CompileAndLoad(
      std::unique_ptr<Program> program,
      std::unique_ptr<CompileOptions> options) override;

  absl::Status IsExecutableVersionCompatible(
      const ExecutableVersion& executable_version,
      const DeviceListRef& devices) const override;

  tsl::Future<LoadedExecutableRef> DeserializeLoadedExecutable(
      const absl::Cord& serialized,
      absl_nullable std::unique_ptr<DeserializeExecutableOptions> options)
      override;

 private:
  // Validates `program` and `options`, creates an `AtomProgramCompiler`, and
  // schedules `compile_fn` asynchronously on the default thread pool while
  // preserving `UserContextScope::current()`.
  template <typename ResultT, typename CompileFn>
  tsl::Future<ResultT> ScheduleCompilation(
      std::unique_ptr<Program> program, std::unique_ptr<CompileOptions> options,
      CompileFn compile_fn);

  Client* absl_nonnull const client_;
  const AtomProgramCompilerFactory atom_program_compiler_factory_;
};

}  // namespace ifrt
}  // namespace xla

#endif  // XLA_PYTHON_IFRT_IR_COMPILATION_COMPILER_H_
