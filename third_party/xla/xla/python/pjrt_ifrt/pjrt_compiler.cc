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

#include "xla/python/pjrt_ifrt/pjrt_compiler.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/pjrt_relocatable.h"
#include "xla/python/ifrt/compiler.h"
#include "xla/python/ifrt/device.h"
#include "xla/python/ifrt/device_list.h"
#include "xla/python/ifrt/executable.h"
#include "xla/python/ifrt/hlo/hlo_program.h"
#include "xla/python/ifrt/program.h"
#include "xla/python/ifrt/rtti.h"
#include "xla/python/ifrt/topology.h"
#include "xla/python/pjrt_ifrt/pjrt_client.h"
#include "xla/python/pjrt_ifrt/pjrt_executable.h"
#include "xla/python/pjrt_ifrt/pjrt_topology.h"
#include "xla/python/pjrt_ifrt/xla_compiler.h"
#include "xla/service/device_assignment.h"
#include "xla/tsl/concurrency/future.h"
#include "xla/tsl/platform/logging.h"

namespace xla {
namespace ifrt {

namespace {

// Translates IFRT device IDs to PjRt global device IDs in place. When an error
// occurs, `options` may have invalid device IDs.
absl::Status TranslateDeviceIds(PjRtClient* client,
                                xla::CompileOptions& options) {
  if (options.executable_build_options.device_ordinal() != -1) {
    ABSL_ASSIGN_OR_RETURN(auto pjrt_global_device_id,
                     client->GetGlobalDeviceId(DeviceId(
                         options.executable_build_options.device_ordinal())));
    options.executable_build_options.set_device_ordinal(
        pjrt_global_device_id.value());
  }
  if (options.executable_build_options.has_device_assignment()) {
    absl::Status result;
    xla::DeviceAssignment device_assignment =
        options.executable_build_options.device_assignment();
    device_assignment.Each(
        [&](int64_t replica, int64_t computation, int64_t* device_id) {
          if (!result.ok()) {
            return;
          }
          auto pjrt_global_device_id =
              client->GetGlobalDeviceId(DeviceId(*device_id));
          if (pjrt_global_device_id.ok()) {
            *device_id = pjrt_global_device_id->value();
          } else {
            result.Update(pjrt_global_device_id.status());
          }
        });
    ABSL_RETURN_IF_ERROR(result);
    options.executable_build_options.set_device_assignment(
        std::move(device_assignment));
  }
  return absl::OkStatus();
}

struct PreparedXlaCompile {
  std::unique_ptr<XlaCompileOptions> options;
  const PjRtTopology* topology;
  xla::PjRtClient* compile_client;
};

absl::StatusOr<PreparedXlaCompile> PrepareXlaCompile(
    PjRtClient* absl_nullable client, const Topology& topology,
    std::unique_ptr<CompileOptions> options) {
  ABSL_ASSIGN_OR_RETURN(auto xla_compile_options,
                   GetXlaCompileOptions(std::move(options)));
  if (!xla_compile_options->loaded_host_callbacks.empty()) {
    return absl::InvalidArgumentError(
        "loaded_host_callbacks cannot be passed to "
        "Compile/CompileToRelocatable; pass them via XlaLoadOptions to "
        "Client::Load instead.");
  }
  const auto* pjrt_topology = dyn_cast<PjRtTopology>(&topology);
  if (pjrt_topology == nullptr) {
    return absl::InvalidArgumentError("PjRtCompiler requires a PjRtTopology");
  }

  // Only translate device IDs when the client is present and the compile
  // options contain a device list referencing this client's devices.
  // When cross-compiling, the caller passes an empty device list because
  // device IDs belong to the target topology, not this client.
  if (client != nullptr && xla_compile_options->devices) {
    ABSL_RETURN_IF_ERROR(
        TranslateDeviceIds(client, xla_compile_options->compile_options));
  }

  xla::PjRtClient* compile_client = nullptr;
  if (client != nullptr && client->pjrt_client()->platform_id() ==
                               pjrt_topology->description()->platform_id()) {
    compile_client = client->pjrt_client();
  }
  return PreparedXlaCompile{std::move(xla_compile_options), pjrt_topology,
                            compile_client};
}

}  // namespace

char PjRtCompiler::ID = 0;

PjRtCompiler::PjRtCompiler(PjRtClient* absl_nullable client)
    : client_(client) {}

tsl::Future<LoadedExecutableRef> PjRtCompiler::CompileAndLoad(
    std::unique_ptr<Program> program, std::unique_ptr<CompileOptions> options) {
  if (client_ == nullptr) {
    return absl::InvalidArgumentError(
        "PjRtCompiler must be constructed with a Client to call "
        "CompileAndLoad.");
  }
  if (!isa_and_nonnull<HloProgram>(program.get())) {
    return absl::InvalidArgumentError("PjRtCompiler requires an HloProgram");
  }
  std::unique_ptr<HloProgram> xla_program =
      cast<HloProgram>(std::move(program));
  ABSL_ASSIGN_OR_RETURN(auto xla_compile_options,
                   GetXlaCompileOptions(std::move(options)));
  if (xla_compile_options->entrypoint_relocatable != nullptr ||
      !xla_compile_options->dependent_relocatables.empty()) {
    return absl::UnimplementedError(
        "PjRtCompiler::CompileAndLoad does not support relocatables.");
  }
  ABSL_RETURN_IF_ERROR(
      TranslateDeviceIds(client_, xla_compile_options->compile_options));
  return PjRtLoadedExecutable::Create(
      client_, std::move(*xla_program).ToMaybeOwningMlirModule(),
      std::move(xla_compile_options->compile_options),
      std::move(xla_compile_options->loaded_host_callbacks),
      std::move(xla_compile_options->outputs_bundle_slice_sizes),
      std::move(xla_compile_options->devices));
}

tsl::Future<ExecutableRef> PjRtCompiler::Compile(
    std::unique_ptr<Program> program, const Topology& topology,
    std::unique_ptr<CompileOptions> options) {
  ABSL_ASSIGN_OR_RETURN(PreparedXlaCompile prepared,
                   PrepareXlaCompile(client_, topology, std::move(options)));
  auto& xla_compile_options = prepared.options;
  const PjRtTopology* pjrt_topology = prepared.topology;

  if (xla_compile_options->entrypoint_relocatable != nullptr) {
    if (program != nullptr) {
      return absl::InvalidArgumentError(
          "PjRtCompiler::Compile does not accept a Program when an entrypoint "
          "PjRtRelocatable is provided.");
    }
    ABSL_ASSIGN_OR_RETURN(xla::PjRtCompiler * compiler,
                     xla::GetPjRtCompiler(*pjrt_topology->description()));
    xla::PjRtPhaseCompiler* phase_compiler = compiler->AsPhaseCompiler();
    if (phase_compiler == nullptr) {
      return absl::UnimplementedError(
          absl::StrCat("Compiler for platform ",
                       pjrt_topology->description()->platform_name(),
                       " does not implement PjRtPhaseCompiler."));
    }
    return PjRtExecutable::Create(
        phase_compiler, std::move(xla_compile_options->entrypoint_relocatable),
        std::move(xla_compile_options->dependent_relocatables),
        std::move(xla_compile_options->compile_options),
        *pjrt_topology->description(),
        std::move(xla_compile_options->outputs_bundle_slice_sizes));
  }

  if (!xla_compile_options->dependent_relocatables.empty()) {
    return absl::InvalidArgumentError(
        "dependent_relocatables cannot be provided without an "
        "entrypoint_relocatable.");
  }

  if (!isa_and_nonnull<HloProgram>(program.get())) {
    return absl::InvalidArgumentError("PjRtCompiler requires an HloProgram");
  }
  std::unique_ptr<HloProgram> xla_program =
      cast<HloProgram>(std::move(program));

  return PjRtExecutable::Create(
      std::move(*xla_program).ToMaybeOwningMlirModule(),
      std::move(xla_compile_options->compile_options),
      *pjrt_topology->description(), prepared.compile_client,
      std::move(xla_compile_options->outputs_bundle_slice_sizes));
}

absl::StatusOr<std::unique_ptr<xla::PjRtRelocatable>>
PjRtCompiler::CompileToRelocatable(std::unique_ptr<Program> program,
                                   const Topology& topology,
                                   std::unique_ptr<CompileOptions> options,
                                   absl::string_view name, bool is_entrypoint) {
  ABSL_ASSIGN_OR_RETURN(PreparedXlaCompile prepared,
                   PrepareXlaCompile(client_, topology, std::move(options)));
  auto& xla_compile_options = prepared.options;
  const PjRtTopology* pjrt_topology = prepared.topology;

  if (xla_compile_options->entrypoint_relocatable != nullptr ||
      !xla_compile_options->dependent_relocatables.empty()) {
    return absl::InvalidArgumentError(
        "PjRtCompiler::CompileToRelocatable does not accept relocatables.");
  }
  if (xla_compile_options->outputs_bundle_slice_sizes.has_value()) {
    return absl::InvalidArgumentError(
        "PjRtCompiler::CompileToRelocatable does not accept "
        "outputs_bundle_slice_sizes.");
  }
  if (!isa_and_nonnull<HloProgram>(program.get())) {
    return absl::InvalidArgumentError("PjRtCompiler requires an HloProgram");
  }
  std::unique_ptr<HloProgram> xla_program =
      cast<HloProgram>(std::move(program));

  absl::StatusOr<xla::PjRtCompiler*> pjrt_compiler =
      xla::GetPjRtCompiler(*pjrt_topology->description());
  if (!pjrt_compiler.ok()) {
    if (absl::IsNotFound(pjrt_compiler.status())) {
      return absl::UnimplementedError(
          absl::StrCat("CompileToRelocatable failed to get PjRtCompiler: ",
                       pjrt_compiler.status().message()));
    }
    return pjrt_compiler.status();
  }
  xla::PjRtPhaseCompiler* phase_compiler = (*pjrt_compiler)->AsPhaseCompiler();
  if (phase_compiler == nullptr) {
    return absl::UnimplementedError(absl::StrCat(
        "Compiler for platform ", pjrt_topology->description()->platform_name(),
        " does not implement PjRtPhaseCompiler."));
  }
  return phase_compiler->CompileToRelocatable(
      std::move(xla_compile_options->compile_options),
      std::move(*xla_program).ToMaybeOwningMlirModule(),
      *pjrt_topology->description(), name, is_entrypoint,
      prepared.compile_client);
}

tsl::Future<LoadedExecutableRef> PjRtCompiler::DeserializeLoadedExecutable(
    const absl::Cord& serialized,
    absl_nullable std::unique_ptr<DeserializeExecutableOptions> options) {
  if (client_ == nullptr) {
    return absl::InvalidArgumentError(
        "PjRtCompiler must be constructed with a Client to call "
        "DeserializeLoadedExecutable.");
  }
  ABSL_ASSIGN_OR_RETURN(auto xla_deserialize_options,
                   GetXlaDeserializeExecutableOptions(std::move(options)));
  if (xla_deserialize_options->compile_options.has_value()) {
    ABSL_RETURN_IF_ERROR(
        TranslateDeviceIds(client_, *xla_deserialize_options->compile_options));
  }
  ABSL_ASSIGN_OR_RETURN(
      auto common_metadata_and_serialized_pjrt_executable,
      PjRtExecutable::CommonMetadata::Deserialize(
          serialized,
          std::bind_front(&PjRtCompiler::IsExecutableVersionCompatible, this),
          *xla_deserialize_options));

  ABSL_ASSIGN_OR_RETURN(auto pjrt_loaded_executable,
                   client_->pjrt_client()->LoadSerializedExecutable(
                       common_metadata_and_serialized_pjrt_executable.second,
                       std::move(xla_deserialize_options->compile_options),
                       xla::LoadOptions()));
  // TODO(emilyaf): Remove the else branch once devices are plumbed
  // through from Australis and are always present in the
  // DeserializeExecutableOptions.
  DeviceListRef device_list;
  if (!common_metadata_and_serialized_pjrt_executable.first.is_portable) {
    if (xla_deserialize_options->devices.has_value()) {
      device_list = *std::move(xla_deserialize_options->devices);
    } else {
      ABSL_ASSIGN_OR_RETURN(
          device_list,
          GetDeviceListFromDeviceAssignment(
              client_, pjrt_loaded_executable->device_assignment()));
    }
  }
  return PjRtLoadedExecutable::Create(
      client_,
      std::shared_ptr<xla::PjRtLoadedExecutable>(
          std::move(pjrt_loaded_executable)),
      std::move(xla_deserialize_options->loaded_host_callbacks),
      std::move(device_list),
      std::move(common_metadata_and_serialized_pjrt_executable.first));
}

}  // namespace ifrt
}  // namespace xla
