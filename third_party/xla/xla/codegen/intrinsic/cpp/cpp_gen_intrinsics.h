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

#ifndef XLA_CODEGEN_INTRINSIC_CPP_CPP_GEN_INTRINSICS_H_
#define XLA_CODEGEN_INTRINSIC_CPP_CPP_GEN_INTRINSICS_H_

#include <memory>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include "xla/codegen/intrinsic/intrinsic.h"

namespace xla::codegen {

// Parses embedded bitcode or textual LLVM IR into a module.
std::unique_ptr<llvm::Module> ParseEmbeddedBitcode(
    llvm::LLVMContext& context, absl::string_view bitcode,
    absl::string_view source_name = "embedded_module");

// Returns true if the non-YNNPACK C++ bitcode intrinsics were compiled and are
// available. If the compiler does not support vector extensions, this will
// return false.
bool AreCppGenIntrinsicsAvailable();

// Returns true if the YNNPACK unary/binary C++ bitcode intrinsics were compiled
// and are available.
bool AreYnnpackUnaryIntrinsicsAvailable();
bool AreYnnpackBinaryIntrinsicsAvailable();

class CppGenIntrinsicLibrary;
std::vector<CppGenIntrinsicLibrary> GetCppGenLibraries(
    const intrinsics::IntrinsicOptions& options);

// Helper for Intrinsic<T> classes that use CppGen backend for some types.
// Looks up a function by name in the module (assuming it was linked from
// a CppGen library) and configures its linkage and attributes for inlining.
// The result has signature `type`; a library function compiled with an
// indirect host ABI (sret return, pointer arguments) is wrapped to match.
llvm::Function* GetCppGenFunction(llvm::Module* module, absl::string_view name,
                                  llvm::FunctionType* type);

class CppGenIntrinsicLibrary {
 public:
  // `ir_text`, `source_name`, and `handled_functions` must outlive this object.
  explicit CppGenIntrinsicLibrary(
      absl::string_view ir_text, absl::string_view source_name,
      absl::Span<const absl::string_view> handled_functions = {})
      : ir_text_(ir_text),
        source_name_(source_name),
        handled_functions_(handled_functions) {}

  bool HandlesFunction(absl::string_view function_name) const {
    return absl::c_linear_search(handled_functions_, function_name);
  }

  // Links all function definitions in `ir_text_` into `dst_module` and sets
  // internal linkage and the alwaysinline attribute on each of them.
  void LinkIntoModule(llvm::Module& dst_module) const;

  // Lazily materializes and links only `function_names` (plus their transitive
  // internal callees and globals) from `ir_text_` into `dst_module`.
  void LinkFunctionsIntoModule(
      llvm::Module& dst_module,
      absl::Span<const absl::string_view> function_names) const;

 private:
  absl::string_view ir_text_;
  absl::string_view source_name_;
  absl::Span<const absl::string_view> handled_functions_;
};

}  // namespace xla::codegen

#endif  // XLA_CODEGEN_INTRINSIC_CPP_CPP_GEN_INTRINSICS_H_
