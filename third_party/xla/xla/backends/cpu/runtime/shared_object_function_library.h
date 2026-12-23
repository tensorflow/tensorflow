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

#ifndef XLA_BACKENDS_CPU_RUNTIME_SHARED_OBJECT_FUNCTION_LIBRARY_H_
#define XLA_BACKENDS_CPU_RUNTIME_SHARED_OBJECT_FUNCTION_LIBRARY_H_

#include <memory>
#include <string>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/any_span.h"
#include "xla/backends/cpu/runtime/function_library.h"

namespace xla::cpu {

// A FunctionLibrary backed by an ELF shared object (`SharedObjectProto`),
// loaded with the system dynamic loader instead of LLVM's ORC JIT. XLA:CPU
// emits the shared object when compiling with `xla_cpu_aot_emit_shared_object`.
//
// Only supported on Linux; elsewhere `Load` returns an error.
class SharedObjectFunctionLibrary final : public FunctionLibrary {
 public:
  // Returns whether loading shared objects is supported on this platform.
  static bool IsSupported();

  // Loads `shared_object`, fills its import table from `imports` and resolves
  // all `symbols`. Fails if any import isn't a builtin symbol, or if any symbol
  // isn't exported by the shared object.
  static absl::StatusOr<std::unique_ptr<SharedObjectFunctionLibrary>> Load(
      absl::string_view shared_object, absl::AnySpan<const std::string> imports,
      absl::AnySpan<const Symbol> symbols);

  ~SharedObjectFunctionLibrary() final;

  SharedObjectFunctionLibrary(const SharedObjectFunctionLibrary&) = delete;
  SharedObjectFunctionLibrary& operator=(const SharedObjectFunctionLibrary&) =
      delete;

  using FunctionLibrary::ResolveFunction;

 protected:
  absl::StatusOr<void*> ResolveFunction(TypeId type_id,
                                        absl::string_view name) final;

 private:
  struct ResolvedSymbol {
    TypeId type_id;
    void* ptr;
  };

  SharedObjectFunctionLibrary(
      void* handle, int fd,
      absl::flat_hash_map<std::string, ResolvedSymbol> symbols_map)
      : handle_(handle), fd_(fd), symbols_map_(std::move(symbols_map)) {}

  // Handle returned by dlopen.
  void* handle_;
  // File descriptor backing the shared object. We keep it open until it's
  // unloaded, since the loader identifies a shared object by its
  // `/proc/<pid>/fd/<fd>` path and closing the fd would let another one reuse
  // that path.
  int fd_;
  absl::flat_hash_map<std::string, ResolvedSymbol> symbols_map_;
};

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_RUNTIME_SHARED_OBJECT_FUNCTION_LIBRARY_H_
