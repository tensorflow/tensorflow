/* Copyright 2022 The OpenXLA Authors. All Rights Reserved.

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

#include "xla/mlir/tools/mlir_interpreter/framework/interpreter.h"

#include <cassert>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <variant>

#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Support/LLVM.h"
#include "xla/mlir/tools/mlir_interpreter/framework/interpreter_value.h"
#include "xla/mlir/tools/mlir_interpreter/framework/registration.h"
#include "xla/mlir/tools/mlir_interpreter/framework/tensor_or_memref.h"

namespace mlir {
namespace interpreter {
namespace {

bool ContainsIndexType(mlir::Type ty) {
  if (auto tuple_ty = mlir::dyn_cast<TupleType>(ty)) {
    return llvm::any_of(tuple_ty.getTypes(), ContainsIndexType);
  }
  while (auto shaped = mlir::dyn_cast<ShapedType>(ty)) {
    ty = shaped.getElementType();
  }
  return ty.isIndex();
}

absl::Status VerifyMatchingIndexStorageWidthImpl(mlir::Type ty,
                                                 const InterpreterValue& iv,
                                                 IndexBitWidth index_bitwidth,
                                                 absl::string_view origin) {
  // OpaqueHandle carries external memref handles whose storage lives outside
  // Buffer/BufferView.
  if (iv.IsOpaqueHandle() && mlir::isa<BaseMemRefType>(ty)) {
    return absl::OkStatus();
  }

  if (auto tuple_ty = mlir::dyn_cast<TupleType>(ty)) {
    const auto* tuple = std::get_if<Tuple>(&iv.storage);
    if (tuple == nullptr) {
      if (ContainsIndexType(tuple_ty)) {
        return absl::InternalError(
            absl::StrCat("index value storage width mismatch for ", origin,
                         ": expected tuple of size ",
                         tuple_ty.getTypes().size(), ", got ", iv.ToString()));
      }
      return absl::OkStatus();
    }
    if (tuple->values.size() != tuple_ty.getTypes().size()) {
      if (ContainsIndexType(tuple_ty)) {
        return absl::InternalError(absl::StrCat(
            "index value storage width mismatch for ", origin,
            ": expected tuple of size ", tuple_ty.getTypes().size(),
            ", got tuple of size ", tuple->values.size()));
      }
      return absl::OkStatus();
    }
    for (auto [elem_ty, elem_iv] :
         llvm::zip(tuple_ty.getTypes(), tuple->values)) {
      if (elem_iv == nullptr) {
        if (ContainsIndexType(elem_ty)) {
          return absl::InternalError(
              absl::StrCat("index value storage width mismatch for ", origin,
                           ": expected non-null tuple element for ",
                           mlir::debugString(elem_ty)));
        }
        continue;
      }
      if (absl::Status status = VerifyMatchingIndexStorageWidthImpl(
              elem_ty, *elem_iv, index_bitwidth, origin);
          !status.ok()) {
        return status;
      }
    }
    return absl::OkStatus();
  }

  mlir::Type elem_ty = ty;
  bool is_shaped = false;
  while (auto shaped = mlir::dyn_cast<ShapedType>(elem_ty)) {
    is_shaped = true;
    elem_ty = shaped.getElementType();
  }
  if (!elem_ty.isIndex()) {
    return absl::OkStatus();
  }

  const bool is_32bit = index_bitwidth == IndexBitWidth::k32;
  bool matches = false;
  if (is_32bit) {
    matches = is_shaped
                  ? std::holds_alternative<TensorOrMemref<int32_t>>(iv.storage)
                  : std::holds_alternative<int32_t>(iv.storage);
  } else {
    matches = is_shaped
                  ? std::holds_alternative<TensorOrMemref<int64_t>>(iv.storage)
                  : std::holds_alternative<int64_t>(iv.storage);
  }
  if (!matches) {
    return absl::InternalError(absl::StrCat(
        "index value storage width mismatch for ", origin, ": expected ",
        is_32bit ? "32-bit" : "64-bit",
        is_shaped ? " tensor/memref" : " scalar", ", got ", iv.ToString()));
  }
  return absl::OkStatus();
}

absl::Status VerifyMatchingIndexStorageWidth(Value v,
                                             const InterpreterValue& iv,
                                             IndexBitWidth index_bitwidth) {
  mlir::Operation* defining_op = v.getDefiningOp();
  // Empty Tuples represent unused placeholder entry block arguments.
  if (defining_op == nullptr && v.use_empty()) {
    if (const auto* tuple = std::get_if<Tuple>(&iv.storage);
        tuple != nullptr && tuple->values.empty()) {
      return absl::OkStatus();
    }
  }
  absl::string_view origin =
      defining_op != nullptr
          ? absl::string_view(defining_op->getName().getStringRef())
          : absl::string_view("block argument");
  return VerifyMatchingIndexStorageWidthImpl(v.getType(), iv, index_bitwidth,
                                             origin);
}

}  // namespace

SmallVector<InterpreterValue> Interpret(InterpreterState& state,
                                        Operation& op) {
  state.Step();
  if (state.HasFailure()) {
    return {};
  }
  llvm::StringRef op_name = op.getName().getStringRef();
  auto fn = state.GetOptions().op_lookup ? state.GetOptions().op_lookup(op_name)
                                         : detail::GetFunction(op_name);
  if (!fn) {
    state.AddFailure(absl::UnimplementedError(
        absl::StrCat("unsupported op: ", absl::string_view(op_name), "\n",
                     mlir::debugString(op))));
    return {};
  }
  SmallVector<InterpreterValue> operands;
  for (auto operand : op.getOperands()) {
    operands.push_back(state.GetTopScope()->Get(operand));
  }
  state.GetOptions().listener->BeforeOp(operands, &op);
  auto results = fn(operands, &op, state);
  for (auto* scope = state.GetTopScope(); scope != nullptr;
       scope = scope->GetParentScope()) {
    scope->Verify();
  }
  if (state.HasFailure()) {
    llvm::errs() << "Encountered failure while executing " << op << "\n";
  }
  state.GetOptions().listener->AfterOp(results);
  return results;
}

SmallVector<InterpreterValue> Interpret(InterpreterState& state, Region& region,
                                        ArrayRef<InterpreterValue> bbargs) {
  if (state.HasFailure()) {
    return {};
  }
  assert(region.hasOneBlock() && "expected region to have one block");
  state.GetOptions().listener->EnterRegion(bbargs, region);
  llvm::scope_exit leave_region(
      [&] { state.GetOptions().listener->LeaveRegion({}); });
  if (state.HasFailure()) {
    return {};
  }
  InterpreterScope scope(state);

  auto& block = region.getBlocks().front();
  for (auto [value, interpreter_value] :
       llvm::zip(block.getArguments(), bbargs)) {
    scope.Set(value, interpreter_value);
    if (state.HasFailure()) {
      return {};
    }
  }

  std::optional<SmallVector<InterpreterValue>> block_results;
  for (mlir::Operation& op : block) {
    auto results = Interpret(state, op);
    if (state.HasFailure()) {
      return {};
    }
    if (op.hasTrait<OpTrait::IsTerminator>()) {
      assert(!block_results.has_value() && "Expected at most one terminator");
      block_results = results;
    } else {
      if (results.size() != op.getNumResults()) {
        llvm::errs() << "Unexpected number of results while interpreting "
                     << op.getName().getStringRef() << ". Interpreter bug?\n";
        llvm_unreachable("unexpected number of results");
      }
      for (auto [v, iv] : llvm::zip(op.getResults(), results)) {
        scope.Set(v, iv);
        if (state.HasFailure()) {
          return {};
        }
      }
    }
  }
  if (!block_results) {
    block_results = SmallVector<InterpreterValue>{};
  }
  leave_region.release();
  state.GetOptions().listener->LeaveRegion(*block_results);
  return *std::move(block_results);
}

InterpreterState::InterpreterState(const mlir::SymbolTable& symbols,
                                   InterpreterOptions options)
    : symbols_(symbols), options_(std::move(options)) {
  if (!options_.listener) {
    static auto& no_op_listener = *new InterpreterListener();
    this->options_.listener = &no_op_listener;
  }
  if (options_.max_steps) {
    remaining_steps_ = *options_.max_steps;
  }
}

void InterpreterState::AddFailure(const absl::Status& status) {
  CHECK(!status.ok()) << "AddFailure requires a non-OK status";
  failure_status_.Update(status);
  options_.error_handler(status.message());
}

void InterpreterState::AddFailure(llvm::StringRef failure) {
  AddFailure(absl::UnknownError(failure));
}

void InterpreterScope::Set(Value v, InterpreterValue iv) {
  if (absl::Status status = VerifyMatchingIndexStorageWidth(
          v, iv, state_.GetOptions().index_bitwidth);
      !status.ok()) {
    state_.AddFailure(std::move(status));
    return;
  }
  values_[v] = std::move(iv);
}

void InterpreterScope::Verify() const {
  for (auto& [_, value] : values_) {
    if (value.IsTensor() && value.GetBuffer() &&
        !value.GetBuffer()->GetFailure().empty()) {
      state_.AddFailure(absl::UnknownError(value.GetBuffer()->GetFailure()));
      break;
    }
  }
}

InterpreterScope::~InterpreterScope() {
  Verify();
  state_.top_scope_ = parent_scope_;
}

absl::StatusOr<SmallVector<InterpreterValue>> RunInterpreter(
    const mlir::SymbolTable& symbols, mlir::func::FuncOp function,
    ArrayRef<InterpreterValue> args, InterpreterOptions options) {
  InterpreterState state{symbols, std::move(options)};
  auto results = Interpret(state, function.getBody(), args);
  if (state.HasFailure()) {
    return state.GetFailure();
  }
  return results;
}

}  // namespace interpreter
}  // namespace mlir
