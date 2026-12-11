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

#ifndef XLA_BACKENDS_CPU_CODEGEN_SHARED_OBJECT_LINKER_H_
#define XLA_BACKENDS_CPU_CODEGEN_SHARED_OBJECT_LINKER_H_

#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/any_span.h"
#include "xla/service/cpu/executable.pb.h"

namespace xla::cpu {

// Name of the exported `void*[]` table through which a linked image reaches
// the builtin symbols (see `FindBuiltinSymbol`).
inline constexpr absl::string_view kImportTableSymbol = "xla_cpu_import_table";

// Links `object_files` into a self-contained `SharedObjectProto` for
// `target_triple` with lld, exporting only `exported_symbols` and
// `kImportTableSymbol` with builtin calls routed through import trampolines.
// See `SharedObjectProto` for the linked image layout and
// `xla_cpu_import_table` loader contract.
//
// `object_files` must be ELF objects compiled as PIC with the small code
// model, and must not contain any undefined symbols aside from builtins
// recognized by `FindBuiltinSymbol` (plus `__msan_*` helpers when
// `allow_msan_symbols` is true, which are left undefined in the image for
// `dlopen` to bind from the MSan host process). `target_triple` must be a valid
// LLVM target triple.
absl::StatusOr<SharedObjectProto> LinkSharedObject(
    absl::AnySpan<const ObjFileProto> object_files,
    absl::AnySpan<const std::string> exported_symbols,
    absl::string_view target_triple, bool allow_msan_symbols);

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_CODEGEN_SHARED_OBJECT_LINKER_H_
