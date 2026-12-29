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

#include "xla/backends/cpu/codegen/shared_object_linker.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/const_init.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/any_span.h"
#include "absl/types/span.h"
#include "lld/Common/Driver.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Object/SymbolicFile.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/cpu/codegen/builtin_symbols.h"
#include "xla/backends/cpu/codegen/ir_compiler.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/util.h"
#include "tsl/platform/path.h"

LLD_HAS_DRIVER(elf)

namespace xla::cpu {
namespace {

// lld keeps global state and re-initializes LLVM's global TargetRegistry on
// each link, so we serialize both trampoline codegen and lld links. If
// something in the process has enabled `llvm::CrashRecoveryContext::Enable()`
// (e.g. MLIR's crash reproducer) and lld catches a crash, `canRunAgain` is
// false and we stop using it for the rest of the process.
ABSL_CONST_INIT absl::Mutex lld_mutex(absl::kConstInit);
bool lld_unusable ABSL_GUARDED_BY(lld_mutex) = false;

// lld registers all LLVM targets every time it runs. That isn't thread-safe,
// so we register them first, before main(), while there should only be one
// thread.
[[maybe_unused]] const bool kLlvmTargetsRegistered = [] {
  llvm::InitializeAllTargets();
  llvm::InitializeAllTargetMCs();
  llvm::InitializeAllAsmPrinters();
  llvm::InitializeAllAsmParsers();
  return true;
}();

// Defined by lld itself for GOT-relative relocations.
constexpr absl::string_view kGlobalOffsetTable = "_GLOBAL_OFFSET_TABLE_";

struct ScannedSymbols {
  absl::flat_hash_set<std::string> defined;
  // Sorted, so the import table layout is deterministic.
  absl::btree_set<std::string> undefined;
};

// Returns the global symbols defined by any of `object_files`, and the ones
// they reference but none of them defines (i.e. what the image must import).
// We check exported symbols against the former and build the import table
// from the latter, which must all be builtins.
absl::StatusOr<ScannedSymbols> ScanSymbols(
    absl::AnySpan<const ObjFileProto> object_files) {
  ScannedSymbols symbols;
  for (const ObjFileProto& object_file : object_files) {
    llvm::MemoryBufferRef buffer(object_file.contents(), object_file.name());
    llvm::Expected<std::unique_ptr<llvm::object::ObjectFile>> object =
        llvm::object::ObjectFile::createObjectFile(buffer);
    if (!object) {
      return InvalidArgument("Failed to parse object file %s: %s",
                             object_file.name(),
                             llvm::toString(object.takeError()));
    }
    if (!(*object)->isELF() || !(*object)->isRelocatableObject()) {
      return InvalidArgument("Object file %s is not a relocatable ELF object",
                             object_file.name());
    }
    for (const llvm::object::SymbolRef& symbol : (*object)->symbols()) {
      llvm::Expected<uint32_t> flags = symbol.getFlags();
      if (!flags) {
        return InvalidArgument(
            "Failed to read symbol flags of object file %s: %s",
            object_file.name(), llvm::toString(flags.takeError()));
      }
      llvm::Expected<llvm::StringRef> name = symbol.getName();
      if (!name) {
        return InvalidArgument(
            "Failed to read symbol name of object file %s: %s",
            object_file.name(), llvm::toString(name.takeError()));
      }
      if (!(*flags & llvm::object::SymbolRef::SF_Global) || name->empty()) {
        continue;
      }
      if (*flags & llvm::object::SymbolRef::SF_Undefined) {
        symbols.undefined.insert(name->str());
      } else {
        symbols.defined.insert(name->str());
      }
    }
  }
  absl::erase_if(symbols.undefined, [&](const std::string& name) {
    return symbols.defined.contains(name) || name == kGlobalOffsetTable;
  });
  return symbols;
}

// `absl::StrReplaceAll` template for the import table. {size} is in bytes.
constexpr absl::string_view kImportTableAsm = R"(
  .data
  .p2align 3
  .globl {symbol}
  .type {symbol}, %object
  .size {symbol}, {size}
{symbol}:
.Ltable:
  .zero {size}
  .text
)";

// `absl::StrReplaceAll` templates for a trampoline. {symbol} is the imported
// symbol and {slot_offset} the byte offset of its slot in the table.
constexpr absl::string_view kX86_64TrampolineAsm = R"(
  .globl {symbol}
  .hidden {symbol}
  .type {symbol}, %function
  .p2align 4
{symbol}:
  jmp *(.Ltable+{slot_offset})(%rip)
  .size {symbol}, .-{symbol}
)";

constexpr absl::string_view kAArch64TrampolineAsm = R"(
  .globl {symbol}
  .hidden {symbol}
  .type {symbol}, %function
  .p2align 4
{symbol}:
  adrp x16, .Ltable+{slot_offset}
  ldr x16, [x16, :lo12:.Ltable+{slot_offset}]
  br x16
  .size {symbol}, .-{symbol}
)";

// Returns assembly for `kImportTableSymbol` and a hidden trampoline per import
// (see `SharedObject`). Trampolines address the local `.Ltable` label since lld
// rejects PC-relative references to exported symbols even with -Bsymbolic;
// aarch64 uses x16 (IP0), which the ABI lets us clobber at a call boundary.
absl::StatusOr<std::string> ImportTrampolinesAsm(
    absl::Span<const std::string> imports, const llvm::Triple& triple) {
  if (!triple.isOSBinFormatELF() ||
      (triple.getArch() != llvm::Triple::x86_64 &&
       triple.getArch() != llvm::Triple::aarch64) ||
      triple.isX32()) {
    return Unimplemented("Shared objects are not supported for %s",
                         triple.str());
  }
  // Keep at least one slot, so the table is always a non-empty object.
  size_t table_size = std::max<size_t>(imports.size(), 1) * sizeof(void*);
  std::string out = absl::StrReplaceAll(
      kImportTableAsm,
      {{"{symbol}", kImportTableSymbol}, {"{size}", absl::StrCat(table_size)}});

  absl::string_view trampoline_asm = triple.getArch() == llvm::Triple::x86_64
                                         ? kX86_64TrampolineAsm
                                         : kAArch64TrampolineAsm;
  for (size_t i = 0; i < imports.size(); ++i) {
    absl::StrAppend(&out,
                    absl::StrReplaceAll(
                        trampoline_asm,
                        {{"{symbol}", imports[i]},
                         {"{slot_offset}", absl::StrCat(i * sizeof(void*))}}));
  }
  return out;
}

absl::StatusOr<std::string> EmitImportTrampolines(
    absl::Span<const std::string> imports, absl::string_view target_triple) {
  llvm::Triple triple{llvm::StringRef(target_triple)};
  ABSL_ASSIGN_OR_RETURN(std::string assembly, ImportTrampolinesAsm(imports, triple));

  absl::MutexLock lock(lld_mutex);
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<llvm::TargetMachine> target_machine,
                   IrCompiler::InferTargetMachine(
                       llvm::TargetOptions(), llvm::CodeGenOptLevel::None,
                       TargetMachineOptions(target_triple, "", "")));

  llvm::LLVMContext context;
  llvm::Module module("xla_cpu_import_trampolines", context);
  module.setTargetTriple(triple);
  module.setDataLayout(target_machine->createDataLayout());
  module.setModuleInlineAsm(assembly);

  llvm::SmallVector<char, 0> object;
  llvm::raw_svector_ostream os(object);
  llvm::legacy::PassManager pass_manager;
  if (target_machine->addPassesToEmitFile(pass_manager, os, nullptr,
                                          llvm::CodeGenFileType::ObjectFile)) {
    return Internal("Target %s can't emit object files", target_triple);
  }
  pass_manager.run(module);
  return std::string(object.data(), object.size());
}

constexpr absl::string_view kVersionScriptTemplate = R"({
  global:
{symbols}
  local: *;
};
)";

// Exports exactly `symbols` and `kImportTableSymbol` (quoted, so they're not
// glob patterns).
std::string VersionScript(absl::AnySpan<const std::string> symbols) {
  std::string symbols_block;
  for (const std::string& symbol : symbols) {
    absl::StrAppend(&symbols_block, "    \"", symbol, "\";\n");
  }
  absl::StrAppend(&symbols_block, "    \"", kImportTableSymbol, "\";");
  return absl::StrReplaceAll(kVersionScriptTemplate,
                             {{"{symbols}", symbols_block}});
}

absl::StatusOr<std::string> RunLld(absl::Span<const std::string> args) {
  std::vector<const char*> argv;
  argv.reserve(args.size());
  for (const std::string& arg : args) {
    argv.push_back(arg.c_str());
  }

  std::string output;
  std::string diagnostics;
  llvm::raw_string_ostream out_os(output);
  llvm::raw_string_ostream err_os(diagnostics);
  absl::MutexLock lock(lld_mutex);
  if (lld_unusable) {
    return FailedPrecondition(
        "In-process lld crashed earlier in this process and can't run again");
  }
  lld::Result result =
      lld::lldMain(argv, out_os, err_os, {{lld::Gnu, &lld::elf::link}});
  if (!result.canRunAgain) {
    lld_unusable = true;
    LOG(ERROR) << "In-process lld can't run again: " << diagnostics;
    return Internal("In-process ld.lld crashed (exit code %d): %s",
                    result.retCode, diagnostics);
  }
  if (result.retCode == 0) {
    return output;
  }
  if (absl::StrContains(diagnostics, "recompile with -fPIC")) {
    return InvalidArgument(
        "Object files must be compiled as PIC with the small code model to be "
        "linked into a shared object (see xla_cpu_aot_emit_shared_object): %s",
        diagnostics);
  }
  return InvalidArgument("ld.lld failed with exit code %d: %s", result.retCode,
                         diagnostics);
}

}  // namespace

absl::StatusOr<SharedObjectProto> LinkSharedObject(
    absl::AnySpan<const ObjFileProto> object_files,
    absl::AnySpan<const std::string> exported_symbols,
    absl::string_view target_triple, bool allow_msan_symbols) {
  ABSL_ASSIGN_OR_RETURN(ScannedSymbols symbols, ScanSymbols(object_files));

  for (const std::string& symbol : exported_symbols) {
    if (!symbols.defined.contains(symbol)) {
      return InvalidArgument("Exported symbol %s is not defined", symbol);
    }
  }

  // Leave `__msan_*` symbols undefined in the shared object so `dlopen` binds
  // them directly from the MSan host process instead of going through
  // `xla_cpu_import_table` trampolines.
  bool has_msan_symbols = false;
  if (allow_msan_symbols) {
    has_msan_symbols =
        absl::erase_if(symbols.undefined, [](absl::string_view symbol) {
          return absl::StartsWith(symbol, "__msan_");
        }) > 0;
  }

  absl::btree_set<std::string> unknown = symbols.undefined;
  absl::erase_if(unknown, FindBuiltinSymbol);
  if (!unknown.empty()) {
    return InvalidArgument(
        "Object files reference symbols that are neither defined nor XLA:CPU "
        "builtins: %s",
        absl::StrJoin(unknown, ", "));
  }

  std::vector<std::string> imports(symbols.undefined.begin(),
                                   symbols.undefined.end());
  ABSL_ASSIGN_OR_RETURN(std::string trampolines,
                   EmitImportTrampolines(imports, target_triple));

  llvm::SmallString<128> dir;
  if (std::error_code ec =
          llvm::sys::fs::createUniqueDirectory("xla_cpu_shared_object", dir)) {
    return Internal("Failed to create a temporary directory: %s", ec.message());
  }
  absl::Cleanup remove_dir = [&] {
    if (std::error_code ec = llvm::sys::fs::remove_directories(dir)) {
      LOG(WARNING) << "Failed to remove " << dir.str().str() << ": "
                   << ec.message();
    }
  };

  tsl::Env* env = tsl::Env::Default();
  std::string version_script = tsl::io::JoinPath(dir.str(), "exports.ver");
  ABSL_RETURN_IF_ERROR(tsl::WriteStringToFile(env, version_script,
                                         VersionScript(exported_symbols)));

  std::vector<std::string> args = {
      "ld.lld",
      "--threads=1",
      "-shared",
      // Bind everything at `dlopen`, so a stray lazy binding fails there
      // rather than at the first call.
      "-z",
      "now",
      // Bind calls between exported symbols inside the image, so a same-named
      // symbol in another loaded library can't interpose them.
      "-Bsymbolic",
      // Lets unwinders find the image's unwind info. lld omits it by default.
      "--eh-frame-hdr",
      // Skip the legacy SysV table, which we don't use.
      "--hash-style=gnu",
      absl::StrCat("--version-script=", version_script),
      "-o",
      "-",
  };
  if (!has_msan_symbols) {
    // Fail the link on undefined symbols, which lld would otherwise leave for
    // `dlopen` to bind. Omitted when `__msan_*` symbols are intentionally left
    // undefined for `dlopen` to bind from the MSan host process.
    args.push_back("-z");
    args.push_back("defs");
  }
  for (size_t i = 0; i < object_files.size(); ++i) {
    std::string input =
        tsl::io::JoinPath(dir.str(), absl::StrCat("object_", i, ".o"));
    ABSL_RETURN_IF_ERROR(
        tsl::WriteStringToFile(env, input, object_files[i].contents()));
    args.push_back(std::move(input));
  }
  std::string trampolines_path =
      tsl::io::JoinPath(dir.str(), "import_trampolines.o");
  ABSL_RETURN_IF_ERROR(tsl::WriteStringToFile(env, trampolines_path, trampolines));
  args.push_back(trampolines_path);

  ABSL_ASSIGN_OR_RETURN(std::string contents, RunLld(args));
  SharedObjectProto shared_object;
  shared_object.set_contents(std::move(contents));
  for (std::string& imp : imports) {
    shared_object.add_imports(std::move(imp));
  }
  return shared_object;
}

}  // namespace xla::cpu
