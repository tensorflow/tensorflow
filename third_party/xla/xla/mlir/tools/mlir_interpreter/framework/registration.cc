/* Copyright 2023 The OpenXLA Authors. All Rights Reserved.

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

#include "xla/mlir/tools/mlir_interpreter/framework/registration.h"

#include <cassert>
#include <cstddef>
#include <utility>

#include "absl/base/no_destructor.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter_value.h"

namespace mlir {
namespace interpreter {

InterpreterFunction OpRegistry::GetFunction(llvm::StringRef name) const {
  llvm::StringRef current = name;
  for (size_t depth = 0; depth <= aliases_.size(); ++depth) {
    if (auto fn = functions_.find(current); fn != functions_.end()) {
      return fn->second;
    }
    auto alias = aliases_.find(current);
    if (alias == aliases_.end()) {
      return nullptr;
    }
    current = alias->second;
  }
  return nullptr;
}

void OpRegistry::Register(llvm::StringRef name,
                          InterpreterValue (*fn)(const InterpreterValue&)) {
  Register(name,
           [fn](MutableArrayRef<InterpreterValue> operands, mlir::Operation*,
                InterpreterState&) -> SmallVector<InterpreterValue> {
             assert(operands.size() == 1 && "unexpected number of operands");
             return {fn(operands[0])};
           });
}

void OpRegistry::Register(llvm::StringRef name,
                          InterpreterValue (*fn)(const InterpreterValue&,
                                                 const InterpreterValue&)) {
  Register(name,
           [fn](MutableArrayRef<InterpreterValue> operands, mlir::Operation*,
                InterpreterState&) -> SmallVector<InterpreterValue> {
             assert(operands.size() == 2 && "unexpected number of operands");
             return {fn(operands[0], operands[1])};
           });
}

void OpRegistry::Register(
    llvm::StringRef name,
    InterpreterValue (*fn)(MutableArrayRef<InterpreterValue>)) {
  Register(name,
           [fn](MutableArrayRef<InterpreterValue> operands, mlir::Operation*,
                InterpreterState&) -> SmallVector<InterpreterValue> {
             return {fn(operands)};
           });
}

void OpRegistry::Register(llvm::StringRef name, InterpreterFunction fn) {
  functions_.insert_or_assign(name, std::move(fn));
}

void OpRegistry::RegisterAlias(llvm::StringRef name, llvm::StringRef original) {
  aliases_.insert_or_assign(name, original.str());
}

namespace detail {

OpRegistry& GlobalOpRegistry() {
  // NoDestructor avoids static initialization and destruction order issues
  // when dialect static initializers register ops.
  static absl::NoDestructor<OpRegistry> registry;
  return *registry;
}

InterpreterFunction GetFunction(llvm::StringRef name) {
  return GlobalOpRegistry().GetFunction(name);
}

void RegisterInterpreterOp(llvm::StringRef name,
                           InterpreterValue (*fn)(const InterpreterValue&)) {
  GlobalOpRegistry().Register(name, fn);
}

void RegisterInterpreterOp(llvm::StringRef name,
                           InterpreterValue (*fn)(const InterpreterValue&,
                                                  const InterpreterValue&)) {
  GlobalOpRegistry().Register(name, fn);
}

void RegisterInterpreterOp(
    llvm::StringRef name,
    InterpreterValue (*fn)(MutableArrayRef<InterpreterValue>)) {
  GlobalOpRegistry().Register(name, fn);
}

void RegisterInterpreterOp(llvm::StringRef name, InterpreterFunction fn) {
  GlobalOpRegistry().Register(name, std::move(fn));
}

void RegisterInterpreterOp(llvm::StringRef name, llvm::StringRef original) {
  GlobalOpRegistry().RegisterAlias(name, original);
}

}  // namespace detail
}  // namespace interpreter
}  // namespace mlir
