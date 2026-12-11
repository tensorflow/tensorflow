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
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/service/cpu/executable.pb.h"

namespace xla::cpu {

// Name of the exported `void*[]` table through which a linked image reaches
// the builtin symbols (see `FindBuiltinSymbol`).
inline constexpr absl::string_view kImportTableSymbol = "xla_cpu_import_table";

// A self-contained ELF shared object: it has no undefined symbols and no
// DT_NEEDED, so `dlopen` never binds anything on its behalf.
//
// The linked code still calls builtins (libm, compiler-rt conversions, ...).
// Those calls bind to hidden trampolines inside the image, one per builtin,
// each of which jumps to the address stored in its slot of
// `xla_cpu_import_table`. For `exported_symbols = {"kernel"}` and
// `imports = {"expf", "memcpy"}`:
//
//    SharedObject::contents
//   +------------------------------------------+
//   | .dynsym  (everything the image exports)  |
//   |   kernel                                 |
//   |   xla_cpu_import_table                   |
//   +------------------------------------------+
//   | .text                                    |
//   |   kernel:  call expf ----.               |
//   |                          v               |
//   |   expf:    jmp *slot[0]      (hidden)    |
//   |   memcpy:  jmp *slot[1]      (hidden)    |
//   +------------------------------------------+
//   | .data  (writable, zero-initialized)      |      loading process
//   |   xla_cpu_import_table:                  |
//   |     slot[0]  -------------------------------->  expf    (imports[0])
//   |     slot[1]  -------------------------------->  memcpy  (imports[1])
//   +------------------------------------------+
//
// The table is a `void*[max(imports.size(), 1)]`. After `dlopen`, the loader
// must set slot `i` to `FindBuiltinSymbol(imports[i])` before calling into the
// image. That way the image uses the same builtins as the ORC loader, instead
// of whatever the dynamic loader would find (e.g. the system libm).
struct SharedObject {
  // The ELF image.
  std::string contents;
  // Names of the builtins the image calls. `imports[i]` belongs to slot `i`.
  // e.g. in the example above:
  // `imports[0] == "expf"`, `imports[1] == "memcpy"`.
  std::vector<std::string> imports;
};

// Whether `LinkSharedObject` allows undefined `__msan_*` sanitizer runtime
// symbols in the linked image (left undefined for `dlopen` to bind from an
// MSan-instrumented host process instead of going through the import table).
enum class MsanSymbols {
  kDisallow,
  kAllow,
};

// Links `object_files` into a shared object for `target_triple` with lld. Only
// `exported_symbols`, and the `kImportTableSymbol` is exported.
//
// `object_files` must be ELF objects compiled as PIC with the small code
// model, and must not contain any undefined symbols aside from the builtins
// (plus `__msan_*` helpers when `msan_symbols == MsanSymbols::kAllow`, which
// are left undefined in the image for `dlopen` to bind from the MSan host
// process). `target_triple` must be a valid LLVM target triple.
absl::StatusOr<SharedObject> LinkSharedObject(
    absl::Span<const ObjFileProto> object_files,
    absl::Span<const std::string> exported_symbols,
    absl::string_view target_triple, MsanSymbols msan_symbols);

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_CODEGEN_SHARED_OBJECT_LINKER_H_
