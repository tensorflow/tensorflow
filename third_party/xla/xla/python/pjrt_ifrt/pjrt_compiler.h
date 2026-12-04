/* Copyright 2022 The OpenXLA Authors.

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

#ifndef XLA_PYTHON_PJRT_IFRT_PJRT_COMPILER_H_
#define XLA_PYTHON_PJRT_IFRT_PJRT_COMPILER_H_

#include <memory>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/string_view.h"
#include "xla/pjrt/pjrt_relocatable.h"
#include "xla/python/ifrt/compiler.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/executable.h"
#include "xla/python/ifrt/program.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/topology.h"
#include "xla/tsl/concurrency/future.h"

namespace xla {
namespace ifrt {

class PjRtClient;

// Compiler that produces PjRt executables.
//
// TODO(hyeontaek): Move executable loading to `PjRtClient` and remove the
// requirement of `PjRtClient`, which will enable ahead-of-time compilation.
class PjRtCompiler final : public RTTIExtends<PjRtCompiler, Compiler> {
 public:
  explicit PjRtCompiler(PjRtClient* absl_nullable client);

  // Compiler implementation.

  ~PjRtCompiler() override = default;

  tsl::Future<LoadedExecutableRef> CompileAndLoad(
      std::unique_ptr<Program> program,
      std::unique_ptr<CompileOptions> options) override;

  tsl::Future<ExecutableRef> Compile(
      std::unique_ptr<Program> program, const Topology& topology,
      std::unique_ptr<CompileOptions> options) override;

  absl::Status IsExecutableVersionCompatible(
      const xla::ifrt::ExecutableVersion& executable_version,
      const xla::ifrt::DeviceListRef& devices) const override {
    return absl::UnimplementedError("Not implemented");
  }

  tsl::Future<LoadedExecutableRef> DeserializeLoadedExecutable(
      const absl::Cord& serialized,
      absl_nullable std::unique_ptr<DeserializeExecutableOptions> options)
      override;

  // PjRt-specific methods.

  // Compiles program to a PjRtRelocatable. This is a helper method for
  // downstream users that want to use relocatables and are OK depending
  // on a PjRtCompiler being available. Implements a similar interface to
  // PjRtPhaseCompiler::CompileToRelocatable. See the definition of
  // PjRtPhaseCompiler for more details about the arguments, such as
  // is_entrypoint.
  absl::StatusOr<std::unique_ptr<xla::PjRtRelocatable>> CompileToRelocatable(
      std::unique_ptr<Program> program, const Topology& topology,
      std::unique_ptr<CompileOptions> options, absl::string_view name,
      bool is_entrypoint);

  static char ID;  // NOLINT

 private:
  PjRtClient* absl_nullable client_;
};

}  // namespace ifrt
}  // namespace xla

#endif  // XLA_PYTHON_PJRT_IFRT_PJRT_COMPILER_H_
