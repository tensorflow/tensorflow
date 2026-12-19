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

#include "xla/service/cpu/cpu_aot_compilation_result.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/config.h"  // IWYU pragma: keep
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/backends/cpu/alias_info.h"
#include "xla/backends/cpu/buffer_allocation_info.h"
#include "xla/backends/cpu/buffer_allocation_info_util.h"
#include "xla/backends/cpu/constant_allocation.h"
#include "xla/backends/cpu/runtime/function_library.h"
#include "xla/backends/cpu/runtime/thunk.h"
#include "xla/backends/cpu/runtime/thunk.pb.h"
#include "xla/backends/cpu/runtime/thunk_proto_serdes.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/service/buffer_allocation.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/buffer_value.h"
#include "xla/service/compiler.h"
#include "xla/service/cpu/cpu_executable.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/executable.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/stream_executor/host/host_platform_id.h"
#include "xla/stream_executor/platform.h"
#include "xla/util.h"

#ifdef ABSL_HAVE_MEMORY_SANITIZER
#include <sanitizer/msan_interface.h>
#endif

namespace xla::cpu {
namespace {

// Kept local instead of calling IrCompiler::HostMsan* so this target does not
// pull in LLVM codegen dependencies.
#ifdef ABSL_HAVE_MEMORY_SANITIZER
constexpr bool kHostMsanEnabled = true;
int HostMsanTrackOrigins() { return __msan_get_track_origins(); }
#else
constexpr bool kHostMsanEnabled = false;
int HostMsanTrackOrigins() { return 0; }
#endif

bool IsMsanEnabled(
    const CompilationResultProto::SanitizerOptions& sanitizer_options) {
  return sanitizer_options.msan_enabled() ||
         sanitizer_options.msan_track_origins() > 0;
}

}  // namespace

absl::Status ValidateSanitizerOptionsForHost(
    const CompilationResultProto::SanitizerOptions& sanitizer_options) {
  return ValidateSanitizerOptionsForHost(
      sanitizer_options, {.msan_enabled = kHostMsanEnabled,
                          .msan_track_origins = HostMsanTrackOrigins()});
}

absl::Status ValidateSanitizerOptionsForHost(
    const CompilationResultProto::SanitizerOptions& sanitizer_options,
    const HostSanitizerOptions& host_options) {
  DCHECK_GE(host_options.msan_track_origins, 0);
  const int artifact_track_origins = sanitizer_options.msan_track_origins();
  if (artifact_track_origins < 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Invalid msan_track_origins value %d in AOT compilation result; must "
        "be non-negative.",
        artifact_track_origins));
  }
  // Values > 2 are accepted for forward compatibility with future LLVM origin
  // tracking levels.
  if (!IsMsanEnabled(sanitizer_options)) {
    return absl::OkStatus();
  }
  if (!host_options.msan_enabled) {
    return absl::FailedPreconditionError(
        "Cannot load an MSan-instrumented AOT compilation result into a host "
        "process built without MemorySanitizer.");
  }
  if (host_options.msan_track_origins <= 0 && artifact_track_origins > 0) {
    return absl::FailedPreconditionError(absl::StrFormat(
        "Cannot load an AOT compilation result built with "
        "msan_track_origins=%d into a host process built with "
        "msan_track_origins=0 (origin shadow memory is unmapped).",
        artifact_track_origins));
  }
  // Note: artifact_track_origins == 0 on a host with msan_track_origins > 0 is
  // safe (shadow propagates normally, though origin traces through the kernel
  // are not updated).
  return absl::OkStatus();
}

CpuAotCompilationOptions::CpuAotCompilationOptions(
    std::string triple, std::string cpu_name, std::string features,
    std::string entry_point_name, RelocationModel relocation_model)
    : triple_(std::move(triple)),
      cpu_name_(std::move(cpu_name)),
      features_(std::move(features)),
      entry_point_name_(std::move(entry_point_name)),
      relocation_model_(relocation_model) {}

CpuAotCompilationOptions::~CpuAotCompilationOptions() = default;

se::Platform::Id CpuAotCompilationOptions::PlatformId() const {
  return se::host::kHostPlatformId;
}

void StripPayloadFromLiteralProto(HloProto& proto) {
  auto* module = proto.mutable_hlo_module();
  for (auto& computation : *module->mutable_computations()) {
    for (auto& instruction : *computation.mutable_instructions()) {
      // Keep the literal shape so memory usage of the HLO module can still be
      // estimated, but drop the literal data.
      if (instruction.has_literal()) {
        LiteralProto literal;
        *literal.mutable_shape() = instruction.literal().shape();
        *instruction.mutable_literal() = std::move(literal);
      }
    }
  }
}

absl::StatusOr<std::unique_ptr<CpuAotCompilationResult>>
CpuAotCompilationResult::Create(
    const HloModule* hlo_module, const BufferAssignment* buffer_assignment,
    absl::string_view function_name, std::vector<ObjFileProto> obj_files,
    std::vector<SymbolProto> symbols, const ThunkSequence& thunks,
    std::unique_ptr<FunctionLibrary> function_library,
    TargetMachineOptionsProto target_machine_options, std::string data_layout,
    std::optional<CompilationResultProto::SanitizerOptions> sanitizer_options) {
  ThunkSequenceSerDesProtobuf thunk_sequence_serdes(
      hlo_module, &buffer_assignment->Allocations());
  ABSL_ASSIGN_OR_RETURN(ThunkSequenceProto thunk_proto,
                   thunk_sequence_serdes.ToProto(thunks));

  std::vector<cpu::BufferAllocationInfo> buffer_allocation_infos;
  std::optional<size_t> temp_allocation_index;

  if (buffer_assignment) {
    buffer_allocation_infos =
        CreateBufferAllocationInfos(*hlo_module, *buffer_assignment);

    // Find temp allocation index if it exists
    for (const BufferAllocation& allocation :
         buffer_assignment->Allocations()) {
      if (allocation.IsPreallocatedTempBuffer()) {
        if (temp_allocation_index.has_value()) {
          return Internal("Multiple temp buffer allocations found");
        }
        temp_allocation_index = allocation.index();
      }
    }
  }

  return absl::WrapUnique(new CpuAotCompilationResult(
      hlo_module, buffer_assignment, function_name, std::move(obj_files),
      std::move(symbols), thunk_proto, std::move(temp_allocation_index),
      std::move(buffer_allocation_infos), std::move(function_library),
      std::move(target_machine_options), std::move(data_layout),
      std::move(sanitizer_options)));
}

CpuAotCompilationResult::CpuAotCompilationResult(
    const HloModule* hlo_module, const BufferAssignment* buffer_assignment,
    absl::string_view function_name, std::vector<ObjFileProto> obj_files,
    std::vector<SymbolProto> symbols, const ThunkSequenceProto& thunks,
    std::optional<size_t> temp_allocation_index,
    std::vector<BufferAllocationInfo> buffer_allocation_infos,
    std::unique_ptr<FunctionLibrary> function_library,
    TargetMachineOptionsProto target_machine_options, std::string data_layout,
    std::optional<CompilationResultProto::SanitizerOptions> sanitizer_options)
    : temp_allocation_index_(temp_allocation_index),
      buffer_allocation_infos_(std::move(buffer_allocation_infos)),
      function_library_(std::move(function_library)) {
  *proto_.mutable_hlo_module()->mutable_hlo_module() = hlo_module->ToProto();
  *proto_.mutable_hlo_module()->mutable_config() =
      hlo_module->config().ToProto();
  *proto_.mutable_buffer_assignment() = buffer_assignment->ToProto();
  proto_.set_entry_function_name(function_name);
  *proto_.mutable_target_machine_options() = std::move(target_machine_options);
  proto_.set_data_layout(std::move(data_layout));
  if (sanitizer_options.has_value()) {
    *proto_.mutable_sanitizer_options() = std::move(*sanitizer_options);
  }
  for (ObjFileProto& obj_file : obj_files) {
    *proto_.add_object_files() = std::move(obj_file);
  }

  for (const auto& symbol : symbols) {
    auto* symbol_proto = proto_.add_compiled_symbols();
    *symbol_proto = symbol;
  }
  proto_.set_obj_files_kind(CompilationResultProto::KERNELS);
  module_ = hlo_module->Clone();

  ThunkSequenceSerDesProtobuf thunk_sequence_serdes(
      hlo_module, &buffer_assignment->Allocations());
  *proto_.mutable_thunk_sequence() = thunks;
}

absl::StatusOr<std::unique_ptr<Executable>>
CpuAotCompilationResult::LoadExecutable() && {
  const bool embed_ir_in_executable =
      proto_.hlo_module().config().debug_options().xla_embed_ir_in_executable();
  return std::move(*this).LoadExecutableImpl(embed_ir_in_executable);
}

absl::StatusOr<std::unique_ptr<Executable>>
CpuAotCompilationResult::LoadExecutable(
    se::Platform::Id platform_id,
    const se::DeviceDescription& device_description,
    const DebugOptions& debug_options) && {
  return std::move(*this).LoadExecutableImpl(
      debug_options.xla_embed_ir_in_executable());
}

absl::StatusOr<std::unique_ptr<Executable>>
CpuAotCompilationResult::LoadExecutableImpl(bool embed_ir_in_executable) && {
  if (function_library_ != nullptr) {
    ABSL_RETURN_IF_ERROR(
        ValidateSanitizerOptionsForHost(proto_.sanitizer_options()));
  }

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                   HloModule::CreateFromProtoWithConfig(proto_.hlo_module()));

  VLOG(2) << "Load XLA:CPU executable for module: " << module->name();

  // Copied from cpu_compiler.cc in order to avoid dependency on cpu_compiler.
  std::function<int64_t(const BufferValue&)> buffer_size_bytes_function_getter =
      [](const BufferValue& buffer) {
        return CpuExecutable::ShapeSizeBytes(buffer.shape());
      };

  // Recreate BufferAssignment from proto.
  CpuAliasInfo alias_info;
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<BufferAssignment> buffer_assignment,
                   BufferAssignment::FromProto(
                       proto_.buffer_assignment(), module.get(),
                       buffer_size_bytes_function_getter, &alias_info));

  std::unique_ptr<CpuExecutable> cpu_executable;

  if (proto_.obj_files_kind() != CompilationResultProto::KERNELS) {
    return Internal("AOT compilation result does not have thunks.");
  }

  ThunkSequenceSerDesProtobuf thunk_sequence_serdes(
      module.get(), &buffer_assignment->Allocations());
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<ThunkSequence> thunks,
                   thunk_sequence_serdes.FromProto(proto_.thunk_sequence()));

  VLOG(3) << "Loaded " << thunks->size() << " thunks.";

  // Create constant allocations from the buffer assignment.
  ABSL_ASSIGN_OR_RETURN(std::vector<ConstantAllocation> constants,
                   CreateConstantAllocations(*buffer_assignment));

  ABSL_ASSIGN_OR_RETURN(
      TargetMachineOptions target_machine_options,
      TargetMachineOptions::FromProto(proto_.target_machine_options()));

  if (function_library_ != nullptr) {
    function_library_->set_is_msan_instrumented(
        IsMsanEnabled(proto_.sanitizer_options()));
  }

  ABSL_ASSIGN_OR_RETURN(
      cpu_executable,
      CpuExecutable::Create(std::move(function_library_),
                            std::move(buffer_assignment), std::move(module),
                            std::move(*thunks), std::move(constants),
                            target_machine_options, proto_.data_layout()));

  if (proto_.has_sanitizer_options()) {
    cpu_executable->set_sanitizer_options(proto_.sanitizer_options());
  }

  // Match CpuCompiler: embed the HloProto only when requested. Snapshot
  // dumping also dereferences hlo_proto(), so attach it then as well.
  const bool dump_snapshots = cpu_executable->dumping_snapshot();
  if (embed_ir_in_executable || dump_snapshots) {
    auto hlo_proto = std::make_unique<HloProto>();
    *hlo_proto->mutable_hlo_module() = cpu_executable->module().ToProto();
    *hlo_proto->mutable_buffer_assignment() =
        cpu_executable->buffer_assignment().ToProto();
    // Snapshots must be replayable, so keep literal payloads when dumping.
    if (!dump_snapshots) {
      StripPayloadFromLiteralProto(*hlo_proto);
    }
    cpu_executable->set_buffer_assignment_proto(hlo_proto->buffer_assignment());
    cpu_executable->set_hlo_proto(std::move(hlo_proto));
  }

  return cpu_executable;
}

}  // namespace xla::cpu
