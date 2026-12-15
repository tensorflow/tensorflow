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

#ifndef XLA_CODEGEN_INTRINSIC_CPP_INTRINSIC_DECLARATIONS_H_
#define XLA_CODEGEN_INTRINSIC_CPP_INTRINSIC_DECLARATIONS_H_

#include <cstdint>
#include <vector>

#include "absl/log/check.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "xla/codegen/intrinsic/cpp/cpp_gen_intrinsics.h"
#include "xla/codegen/intrinsic/intrinsic.h"
#include "xla/codegen/intrinsic/type.h"
#include "xla/xla_data.pb.h"

namespace xla::codegen::intrinsics {

inline llvm::FunctionType* UnaryFunctionType(llvm::Module* module, Type type) {
  llvm::Type* ir_type = type.to_ir_type(module->getContext());
  return llvm::FunctionType::get(ir_type, {ir_type}, /*isVarArg=*/false);
}

inline llvm::FunctionType* BinaryFunctionType(llvm::Module* module, Type lhs,
                                              Type rhs) {
  llvm::LLVMContext& context = module->getContext();
  llvm::Type* lhs_type = lhs.to_ir_type(context);
  llvm::Type* rhs_type = rhs.to_ir_type(context);
  return llvm::FunctionType::get(lhs_type, {lhs_type, rhs_type},
                                 /*isVarArg=*/false);
}

class Atan : public Intrinsic<Atan> {
 public:
  static constexpr absl::string_view kName = "atan";

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features) {
    if (!AreCppGenIntrinsicsAvailable()) {
      return {};
    }
    return {
        {Type::S(xla::F32)},     {Type::V(xla::F32, 4)}, {Type::V(xla::F32, 8)},
        {Type::V(xla::F32, 16)}, {Type::S(xla::F64)},    {Type::V(xla::F64, 2)},
        {Type::V(xla::F64, 4)},  {Type::V(xla::F64, 8)},
    };
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(
      llvm::Module* module, const IntrinsicOptions& options, Type type) {
    return GetCppGenFunction(module, Name(type),
                             UnaryFunctionType(module, type));
  }
};
class Exp2 : public Intrinsic<Exp2> {
 public:
  static constexpr absl::string_view kName = "exp2";

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features = "") {
    if (!AreCppGenIntrinsicsAvailable()) {
      return {};
    }
    std::vector<std::vector<Type>> types = {
        {Type::S(xla::F32)}, {Type::V(xla::F32, 4)}, {Type::V(xla::F32, 8)},
        {Type::S(xla::F64)}, {Type::V(xla::F64, 2)}, {Type::V(xla::F64, 4)},
    };
    if (absl::StrContains(features, "+avx512f")) {
      types.push_back({Type::V(xla::F32, 16)});
      types.push_back({Type::V(xla::F64, 8)});
    }
    return types;
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(
      llvm::Module* module, const IntrinsicOptions& options, Type type) {
    return GetCppGenFunction(module, Name(type),
                             UnaryFunctionType(module, type));
  }
};

class Expm1 : public Intrinsic<Expm1> {
 public:
  static constexpr absl::string_view kName = "expm1";

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features = "") {
    if (!AreCppGenIntrinsicsAvailable()) {
      return {};
    }
    std::vector<std::vector<Type>> types = {
        {Type::S(xla::F32)}, {Type::V(xla::F32, 4)}, {Type::V(xla::F32, 8)},
        {Type::S(xla::F64)}, {Type::V(xla::F64, 4)},
    };
    if (absl::StrContains(features, "+avx512f")) {
      types.push_back({Type::V(xla::F32, 16)});
      types.push_back({Type::V(xla::F64, 8)});
    }
    return types;
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(
      llvm::Module* module, const IntrinsicOptions& options, Type type) {
    return GetCppGenFunction(module, Name(type),
                             UnaryFunctionType(module, type));
  }
};
class Sin : public Intrinsic<Sin> {
 public:
  static constexpr absl::string_view kName = "sin";

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features) {
    if (!AreCppGenIntrinsicsAvailable()) {
      return {};
    }
    std::vector<std::vector<Type>> types = {
        {Type::S(xla::F32)}, {Type::V(xla::F32, 4)}, {Type::V(xla::F32, 8)},
        {Type::S(xla::F64)}, {Type::V(xla::F64, 2)}, {Type::V(xla::F64, 4)},
    };
    if (absl::StrContains(features, "+avx512f")) {
      types.push_back({Type::V(xla::F32, 16)});
      types.push_back({Type::V(xla::F64, 8)});
    }
    return types;
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(
      llvm::Module* module, const IntrinsicOptions& options, Type type) {
    return GetCppGenFunction(module, Name(type),
                             UnaryFunctionType(module, type));
  }
};

class Cos : public Intrinsic<Cos> {
 public:
  static constexpr absl::string_view kName = "cos";

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features) {
    if (!AreCppGenIntrinsicsAvailable()) {
      return {};
    }
    std::vector<std::vector<Type>> types = {
        {Type::S(xla::F32)}, {Type::V(xla::F32, 4)}, {Type::V(xla::F32, 8)},
        {Type::S(xla::F64)}, {Type::V(xla::F64, 2)}, {Type::V(xla::F64, 4)},
    };
    if (absl::StrContains(features, "+avx512f")) {
      types.push_back({Type::V(xla::F32, 16)});
      types.push_back({Type::V(xla::F64, 8)});
    }
    return types;
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(
      llvm::Module* module, const IntrinsicOptions& options, Type type) {
    return GetCppGenFunction(module, Name(type),
                             UnaryFunctionType(module, type));
  }
};

class Sinh : public Intrinsic<Sinh> {
 public:
  static constexpr absl::string_view kName = "sinh";

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features) {
    if (!AreCppGenIntrinsicsAvailable()) {
      return {};
    }
    return {
        {Type::S(xla::F32)},
        {Type::V(xla::F32, 4)},
        {Type::V(xla::F32, 8)},
        {Type::V(xla::F32, 16)},
    };
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(
      llvm::Module* module, const IntrinsicOptions& options, Type type) {
    return GetCppGenFunction(module, Name(type),
                             UnaryFunctionType(module, type));
  }
};
class Cosh : public Intrinsic<Cosh> {
 public:
  static constexpr absl::string_view kName = "cosh";

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features) {
    if (!AreCppGenIntrinsicsAvailable()) {
      return {};
    }
    return {
        {Type::S(xla::F32)},
        {Type::V(xla::F32, 4)},
        {Type::V(xla::F32, 8)},
        {Type::V(xla::F32, 16)},
    };
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(
      llvm::Module* module, const IntrinsicOptions& options, Type type) {
    return GetCppGenFunction(module, Name(type),
                             UnaryFunctionType(module, type));
  }
};

class Asin : public Intrinsic<Asin> {
 public:
  static constexpr absl::string_view kName = "asin";

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features) {
    if (!AreCppGenIntrinsicsAvailable()) {
      return {};
    }
    return {
        {Type::S(xla::F32)},
        {Type::V(xla::F32, 4)},
        {Type::V(xla::F32, 8)},
        {Type::V(xla::F32, 16)},
    };
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(
      llvm::Module* module, const IntrinsicOptions& options, Type type) {
    return GetCppGenFunction(module, Name(type),
                             UnaryFunctionType(module, type));
  }
};

class Acos : public Intrinsic<Acos> {
 public:
  static constexpr absl::string_view kName = "acos";

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features) {
    if (!AreCppGenIntrinsicsAvailable()) {
      return {};
    }
    return {
        {Type::S(xla::F32)},
        {Type::V(xla::F32, 4)},
        {Type::V(xla::F32, 8)},
        {Type::V(xla::F32, 16)},
    };
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(
      llvm::Module* module, const IntrinsicOptions& options, Type type) {
    return GetCppGenFunction(module, Name(type),
                             UnaryFunctionType(module, type));
  }
};

class YnnExp : public Intrinsic<YnnExp> {
 public:
  static constexpr absl::string_view kName = "exp";

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features) {
    if (!AreCppGenIntrinsicsAvailable()) {
      return {};
    }
    return {
        {Type::S(xla::F32)},    {Type::V(xla::F32, 2)},  {Type::V(xla::F32, 4)},
        {Type::V(xla::F32, 8)}, {Type::V(xla::F32, 16)}, {Type::S(xla::F64)},
        {Type::V(xla::F64, 2)}, {Type::V(xla::F64, 4)},  {Type::V(xla::F64, 8)},
    };
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(llvm::Module* module,
                                                          Type type) {
    return GetCppGenFunction(module, Name(type),
                             UnaryFunctionType(module, type));
  }
};

class YnnLog : public Intrinsic<YnnLog> {
 public:
  static constexpr absl::string_view kName = "log";

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features) {
    if (!AreCppGenIntrinsicsAvailable()) {
      return {};
    }
    std::vector<std::vector<Type>> types = {
        {Type::S(xla::F32)},    {Type::V(xla::F32, 2)}, {Type::V(xla::F32, 4)},
        {Type::V(xla::F32, 8)}, {Type::S(xla::F64)},    {Type::V(xla::F64, 2)},
        {Type::V(xla::F64, 4)},
    };
    if (absl::StrContains(features, "+avx512f")) {
      types.push_back({Type::V(xla::F32, 16)});
      types.push_back({Type::V(xla::F64, 8)});
    }
    return types;
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(llvm::Module* module,
                                                          Type type) {
    return GetCppGenFunction(module, Name(type),
                             UnaryFunctionType(module, type));
  }
};

class YnnLog1p : public Intrinsic<YnnLog1p> {
 public:
  static constexpr absl::string_view kName = "log1p";

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features) {
    if (!AreCppGenIntrinsicsAvailable()) {
      return {};
    }
    std::vector<std::vector<Type>> types = {
        {Type::S(xla::F32)},    {Type::V(xla::F32, 2)}, {Type::V(xla::F32, 4)},
        {Type::V(xla::F32, 8)}, {Type::S(xla::F64)},    {Type::V(xla::F64, 2)},
        {Type::V(xla::F64, 4)},
    };
    if (absl::StrContains(features, "+avx512f")) {
      types.push_back({Type::V(xla::F32, 16)});
      types.push_back({Type::V(xla::F64, 8)});
    }
    return types;
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(llvm::Module* module,
                                                          Type type) {
    return GetCppGenFunction(module, Name(type),
                             UnaryFunctionType(module, type));
  }
};

class YnnPow : public Intrinsic<YnnPow> {
 public:
  static constexpr absl::string_view kName = "pow";
  static constexpr int8_t kNumArgs = 2;

  static std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features) {
    if (!AreCppGenIntrinsicsAvailable()) {
      return {};
    }
    std::vector<std::vector<Type>> types = {
        {Type::S(xla::F32), Type::S(xla::F32)},
        {Type::V(xla::F32, 2), Type::V(xla::F32, 2)},
        {Type::V(xla::F32, 4), Type::V(xla::F32, 4)},
        {Type::V(xla::F32, 8), Type::V(xla::F32, 8)},
        {Type::S(xla::F64), Type::S(xla::F64)},
        {Type::V(xla::F64, 2), Type::V(xla::F64, 2)},
        {Type::V(xla::F64, 4), Type::V(xla::F64, 4)},
    };
    if (absl::StrContains(features, "+avx512f")) {
      types.push_back({Type::V(xla::F32, 16), Type::V(xla::F32, 16)});
      types.push_back({Type::V(xla::F64, 8), Type::V(xla::F64, 8)});
    }
    return types;
  }

  static absl::StatusOr<llvm::Function*> CreateDefinition(llvm::Module* module,
                                                          Type lhs, Type rhs) {
    return GetCppGenFunction(module, Name({lhs, rhs}),
                             BinaryFunctionType(module, lhs, rhs));
  }
};
}  // namespace xla::codegen::intrinsics

#endif  // XLA_CODEGEN_INTRINSIC_CPP_INTRINSIC_DECLARATIONS_H_
