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

#ifndef XLA_PJRT_C_API_CLIENT_PJRT_C_API_PHASE_COMPILER_H_
#define XLA_PJRT_C_API_CLIENT_PJRT_C_API_PHASE_COMPILER_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_phase_compile_extension.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/pjrt/pjrt_relocatable.h"
#include "xla/pjrt/proto/pjrt_partial_program.pb.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {

// This class is a wrapper around a PJRT C API Relocatable. It provides a C++
// interface for a relocatable.
class PjRtCApiRelocatable : public PjRtRelocatable {
 public:
  PjRtCApiRelocatable(
      const PJRT_Api* c_api,
      const PJRT_PhaseCompile_Extension* phase_compile_extension,
      PJRT_Relocatable* relocatable);

  absl::string_view name() const override;
  absl::string_view build_id() const override;
  absl::string_view call_backend_config() const override;
  bool has_side_effects() const override;
  absl::StatusOr<std::string> Serialize() const override;
  absl::StatusOr<std::vector<PrimitiveType>> GetParameterElementTypes()
      const override;
  absl::StatusOr<std::vector<PrimitiveType>> GetOutputElementTypes()
      const override;
  absl::StatusOr<std::vector<DimensionVector>> GetParameterDimensions()
      const override;
  absl::StatusOr<std::vector<DimensionVector>> GetOutputDimensions()
      const override;
  absl::StatusOr<std::vector<std::shared_ptr<const PjRtLayout>>>
  GetParameterLayouts() const override;
  absl::StatusOr<std::vector<std::shared_ptr<const PjRtLayout>>>
  GetOutputLayouts() const override;
  absl::StatusOr<std::vector<std::pair<int64_t, int64_t>>>
  GetParameterOutputAliases() const override;
  absl::StatusOr<std::unique_ptr<PjRtExecutableAbiVersion>> GetAbiVersion()
      const override {
    return absl::UnimplementedError("GetAbiVersion is not implemented.");
  }

  const PJRT_Api* pjrt_c_api() const { return c_api_; }
  PJRT_Relocatable* c_relocatable() const { return relocatable_.get(); }

 private:
  const PJRT_Api* c_api_;
  const PJRT_PhaseCompile_Extension* phase_compile_extension_;
  std::unique_ptr<PJRT_Relocatable, std::function<void(PJRT_Relocatable*)>>
      relocatable_;
};

// This class is a wrapper around the PJRT C API PhaseCompiler. It provides a
// C++ interface for the phase compiler.
class PjRtCApiPhaseCompiler : public PjRtPhaseCompiler {
 public:
  PjRtCApiPhaseCompiler(
      const PJRT_Api* api,
      const PJRT_PhaseCompile_Extension* phase_compile_extension,
      const PJRT_PhaseCompiler* phase_compiler);

  // Runs the compilation phase with the given phases 'phases_to_run' on the
  // input programs 'partial_programs_in' and returns the output programs.
  // This function first performs plugin-agnostic validation on the inputs and
  // phase names. Next, it triggers plugin-specific phase validators for input
  // compatibility before invoking the appropriate phase compilers.
  //
  // In order to save memory, this function clears 'partial_programs_in' after
  // it is no longer needed. Users should pass a copy if they need to preserve
  // the original.
  absl::StatusOr<std::vector<xla::PjRtPartialProgramProto>> RunPhases(
      xla::CompileOptions options,
      std::vector<xla::PjRtPartialProgramProto>&& partial_programs_in,
      const xla::PjRtTopologyDescription& topology,
      const std::vector<std::string>& phases_to_run) override;

  // Returns the names of all the phases following the order of their
  // registration.
  absl::StatusOr<std::vector<std::string>> GetPhaseNames() override;

  // Returns the reference to the phase compiler.
  const PJRT_PhaseCompiler* GetPhaseCompiler() const;

  // Compiles the 'computation' and returns a 'PjRtExecutable'. The returned
  // PjRtExecutable must be loaded by a compatible client before execution.
  absl::StatusOr<PjRtExecutableRef> Compile(
      CompileOptions options, const XlaComputation& computation,
      const PjRtTopologyDescription& topology, PjRtClient* client) override {
    return absl::UnimplementedError(
        "PjRtCApiPhaseCompiler::Compile is not implemented.");
  }

  // Variant of `Compile` that accepts an MLIR module.
  absl::StatusOr<PjRtExecutableRef> Compile(
      CompileOptions options, MaybeOwningMlirModule module,
      const PjRtTopologyDescription& topology, PjRtClient* client) override {
    return absl::UnimplementedError(
        "PjRtCApiPhaseCompiler::Compile is not implemented.");
  }

  // Compiles the MLIR module and returns a 'PjRtRelocatable'. The returned
  // PjRtRelocatable must be provided to LinkRelocatables, along with any
  // dependencies, to LinkRelocatables. is_entrypoint must be true
  // if this module will be the entrypoint for the program and false if it is
  // to be called from another relocatable.
  absl::StatusOr<std::unique_ptr<PjRtRelocatable>> CompileToRelocatable(
      CompileOptions options, MaybeOwningMlirModule module,
      const PjRtTopologyDescription& topology, absl::string_view name,
      bool is_entrypoint, PjRtClient* client) override;

  // Deserializes a relocatable from a string of bytes.
  absl::StatusOr<std::unique_ptr<PjRtRelocatable>> DeserializeRelocatable(
      absl::string_view serialized) const override;

  // Links together one or more relocatables and returns a 'PjRtExecutable'.
  // The returned PjRtExecutable must be loaded by a compatible client before
  // execution. The entrypoint relocatable must have been compiled with
  // is_entrypoint set to true, while dependencies must have been compiled with
  // is_entrypoint set to false.
  absl::StatusOr<PjRtExecutableRef> LinkRelocatables(
      CompileOptions options, const PjRtTopologyDescription& topology,
      std::shared_ptr<const PjRtRelocatable> entrypoint,
      std::vector<std::shared_ptr<const PjRtRelocatable>> dependencies)
      override;

  // CApiPhaseCompiler does not need to provide a registration of phases, as it
  // is wrapping a plugin-initialized phase compiler.
  absl::Status RegisterAllPhases() override { return absl::OkStatus(); }

 private:
  const PJRT_Api* api_ = nullptr;  // Not owned.
  const PJRT_PhaseCompile_Extension* phase_compile_extension_ =
      nullptr;  // Not owned.
  std::unique_ptr<const PJRT_PhaseCompiler,
                  std::function<void(const PJRT_PhaseCompiler*)>>
      phase_compiler_;
};

}  // namespace xla

#endif  // XLA_PJRT_C_API_CLIENT_PJRT_C_API_PHASE_COMPILER_H_
