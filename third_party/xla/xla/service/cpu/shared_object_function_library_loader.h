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

#ifndef XLA_SERVICE_CPU_SHARED_OBJECT_FUNCTION_LIBRARY_LOADER_H_
#define XLA_SERVICE_CPU_SHARED_OBJECT_FUNCTION_LIBRARY_LOADER_H_

#include <memory>
#include <vector>

#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/backends/cpu/runtime/function_library.h"
#include "xla/backends/cpu/runtime/shared_object_function_library.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/service/cpu/function_library_loader.h"
#include "xla/util.h"

namespace xla::cpu {

// `FunctionLibraryLoader` implementation that loads `proto.shared_object()`
// via `SharedObjectFunctionLibrary` without LLVM/ORC.
inline absl::StatusOr<std::unique_ptr<FunctionLibrary>>
LoadFunctionLibraryWithSharedObject(const CompilationResultProto& proto) {
  if (!proto.has_shared_object()) {
    return FailedPrecondition(
        "CompilationResultProto has no shared_object to load. Compile with "
        "--xla_cpu_aot_emit_shared_object=true or use "
        "LoadFunctionLibraryWithOrc to load object files with ORC.");
  }
  ABSL_ASSIGN_OR_RETURN(std::vector<FunctionLibrary::Symbol> compiled_symbols,
                   GetCompiledSymbolsFromProto(proto.compiled_symbols()));
  const SharedObjectProto& shared_object = proto.shared_object();
  return SharedObjectFunctionLibrary::Load(
      shared_object.contents(), shared_object.imports(), compiled_symbols);
}

}  // namespace xla::cpu

#endif  // XLA_SERVICE_CPU_SHARED_OBJECT_FUNCTION_LIBRARY_LOADER_H_
