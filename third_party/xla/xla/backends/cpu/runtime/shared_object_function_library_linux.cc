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

#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>

#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/memory/memory.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/any_span.h"
#include "xla/backends/cpu/codegen/builtin_symbols.h"
#include "xla/backends/cpu/runtime/shared_object_function_library.h"

namespace xla::cpu {
namespace {

// Must match `kImportTableSymbol` in codegen/shared_object_linker.h, which we
// can't include since it depends on LLVM.
constexpr char kImportTableName[] = "xla_cpu_import_table";

// MFD_EXEC (Linux 6.3+) isn't defined by older kernel headers.
constexpr unsigned int kMfdExec = 0x0010U;

absl::Status WriteAll(int fd, absl::string_view data) {
  while (!data.empty()) {
    ssize_t written = write(fd, data.data(), data.size());
    if (written < 0) {
      if (errno == EINTR) {
        continue;
      }
      return absl::ErrnoToStatus(errno,
                                 "Failed to write XLA:CPU shared object");
    }
    data.remove_prefix(written);
  }
  return absl::OkStatus();
}

absl::StatusOr<int> CreateMemfd(absl::string_view shared_object) {
  int fd =
      memfd_create("xla_cpu_so", MFD_CLOEXEC | MFD_ALLOW_SEALING | kMfdExec);
  if (fd < 0 && errno == EINVAL) {
    // Kernels that don't know MFD_EXEC create executable memfds by default.
    fd = memfd_create("xla_cpu_so", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  }
  if (fd < 0) {
    return absl::ErrnoToStatus(errno, "memfd_create failed");
  }
  absl::Cleanup close_fd = [fd] { close(fd); };
  ABSL_RETURN_IF_ERROR(WriteAll(fd, shared_object));
  // Seal the memfd before dlopen so writes or ftruncate via /proc/<pid>/fd/<fd>
  // cannot modify mapped code pages or trigger SIGBUS while `fd_` stays open.
  if (fcntl(fd, F_ADD_SEALS,
            F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_WRITE | F_SEAL_SEAL) != 0) {
    return absl::ErrnoToStatus(errno, "Failed to seal XLA:CPU shared object");
  }
  std::move(close_fd).Cancel();
  return fd;
}

std::string DlError() {
  const char* error = dlerror();
  return error != nullptr ? error : "unknown error";
}

bool InBounds(uint64_t offset, uint64_t size, uint64_t file_size) {
  return offset <= file_size && size <= file_size - offset;
}

// The loader maps segments past the end of a truncated file without
// complaining (accessing them later raises SIGBUS), so we check that the
// headers and every segment are within the file.
absl::Status ValidateSharedObject(absl::string_view shared_object) {
  auto error = [](absl::string_view reason) {
    return absl::InvalidArgumentError(
        absl::StrCat("Corrupt XLA:CPU shared object: ", reason));
  };
  ElfW(Ehdr) ehdr;
  if (shared_object.size() < sizeof(ehdr)) {
    return error("too small for an ELF header");
  }
  memcpy(&ehdr, shared_object.data(), sizeof(ehdr));
  if (memcmp(ehdr.e_ident, ELFMAG, SELFMAG) != 0) {
    return error("not an ELF file");
  }
  if (ehdr.e_type != ET_DYN) {
    return error("not a shared object");
  }
  if (ehdr.e_phentsize != sizeof(ElfW(Phdr)) ||
      !InBounds(ehdr.e_phoff, uint64_t{ehdr.e_phnum} * sizeof(ElfW(Phdr)),
                shared_object.size())) {
    return error("program headers out of bounds");
  }
  if (!InBounds(ehdr.e_shoff, uint64_t{ehdr.e_shnum} * ehdr.e_shentsize,
                shared_object.size())) {
    return error("section headers out of bounds");
  }
  for (int i = 0; i < ehdr.e_phnum; ++i) {
    ElfW(Phdr) phdr;
    memcpy(&phdr, shared_object.data() + ehdr.e_phoff + i * sizeof(phdr),
           sizeof(phdr));
    if (!InBounds(phdr.p_offset, phdr.p_filesz, shared_object.size())) {
      return error(absl::StrCat("segment ", i, " out of bounds"));
    }
  }
  return absl::OkStatus();
}

absl::Status FillImportTable(void* handle,
                             absl::AnySpan<const std::string> imports) {
  void* table = dlsym(handle, kImportTableName);
  if (table == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "XLA:CPU shared object doesn't export ", kImportTableName));
  }

  Dl_info info{};
  void* sym_entry = nullptr;
  if (dladdr1(table, &info, &sym_entry, RTLD_DL_SYMENT) == 0 ||
      sym_entry == nullptr) {
    return absl::InternalError(
        absl::StrCat("Failed to find the ELF symbol of ", kImportTableName));
  }
  const auto* sym = static_cast<const ElfW(Sym)*>(sym_entry);
  // The table of a shared object without imports still has one slot.
  size_t expected_size = std::max<size_t>(imports.size(), 1) * sizeof(void*);
  if (sym->st_size != expected_size) {
    return absl::InvalidArgumentError(absl::StrCat(
        kImportTableName, " has size ", sym->st_size, " bytes, expected ",
        expected_size, " for ", imports.size(), " imports"));
  }

  void** slots = static_cast<void**>(table);
  for (size_t i = 0; i < imports.size(); ++i) {
    void* address = FindBuiltinSymbol(imports[i]);
    if (address == nullptr) {
      return absl::InvalidArgumentError(absl::StrCat(
          "XLA:CPU shared object imports unknown symbol: ", imports[i]));
    }
    slots[i] = address;
  }
  return absl::OkStatus();
}

}  // namespace

bool SharedObjectFunctionLibrary::IsSupported() {
  // Import trampolines only support 64-bit x86-64 (non-x32) and aarch64.
#if (defined(__x86_64__) && !defined(__ILP32__)) || defined(__aarch64__)
  return true;
#else
  return false;
#endif
}

absl::StatusOr<std::unique_ptr<SharedObjectFunctionLibrary>>
SharedObjectFunctionLibrary::Load(absl::string_view shared_object,
                                  absl::AnySpan<const std::string> imports,
                                  absl::AnySpan<const Symbol> symbols) {
  ABSL_RETURN_IF_ERROR(ValidateSharedObject(shared_object));
  ABSL_ASSIGN_OR_RETURN(int fd, CreateMemfd(shared_object));
  absl::Cleanup close_fd = [fd] { close(fd); };

  std::string path = absl::StrCat("/proc/", getpid(), "/fd/", fd);
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to load XLA:CPU shared object: ", DlError()));
  }
  absl::Cleanup close_handle = [handle] { dlclose(handle); };

  ABSL_RETURN_IF_ERROR(FillImportTable(handle, imports));

  absl::flat_hash_map<std::string, ResolvedSymbol> symbols_map;
  for (const Symbol& symbol : symbols) {
    void* ptr = dlsym(handle, symbol.name.c_str());
    if (ptr == nullptr) {
      return absl::NotFoundError(
          absl::StrCat("Symbol ", symbol.name,
                       " not found in XLA:CPU shared object: ", DlError()));
    }
    symbols_map[symbol.name] = ResolvedSymbol{symbol.type_id, ptr};
  }

  std::move(close_handle).Cancel();
  std::move(close_fd).Cancel();
  return absl::WrapUnique(
      new SharedObjectFunctionLibrary(handle, fd, std::move(symbols_map)));
}

SharedObjectFunctionLibrary::~SharedObjectFunctionLibrary() {
  // The shared object must be unloaded before closing its fd, see `fd_`.
  if (dlclose(handle_) != 0) {
    LOG(ERROR) << "Failed to unload XLA:CPU shared object: " << DlError();
  }
  close(fd_);
}

}  // namespace xla::cpu
