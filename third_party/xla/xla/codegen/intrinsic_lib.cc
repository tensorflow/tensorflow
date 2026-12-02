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

#include "xla/codegen/intrinsic_lib.h"

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/TypeSize.h"
#include "llvm/Support/raw_ostream.h"
#include "xla/codegen/intrinsic/cpp/cpp_gen_intrinsics.h"
#include "xla/codegen/intrinsic/cpp/intrinsic_declarations.h"
#include "xla/codegen/intrinsic/erf.h"
#include "xla/codegen/intrinsic/exp.h"
#include "xla/codegen/intrinsic/fptrunc.h"
#include "xla/codegen/intrinsic/intrinsic.h"
#include "xla/codegen/intrinsic/ldexp.h"
#include "xla/codegen/intrinsic/log1p.h"
#include "xla/codegen/intrinsic/rsqrt.h"
#include "xla/codegen/intrinsic/string_interner.h"
#include "xla/codegen/intrinsic/tanh.h"
#include "xla/codegen/intrinsic/type.h"
#include "xla/codegen/intrinsic/vec_name_mangler.h"
#include "xla/codegen/intrinsic_function.h"
#include "xla/primitive_util.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/xla_data.pb.h"

namespace xla::codegen {
namespace {
using ::xla::codegen::intrinsics::Type;

// Allows unpacking a vector of types into individual arguments.
template <typename F, typename Container, size_t... Is>
decltype(auto) apply_vector(F&& f, const Container& v,
                            std::index_sequence<Is...>) {
  CHECK_GE(v.size(), sizeof...(Is));
  return f(v[Is]...);
}

template <size_t N, typename F, typename Container>
decltype(auto) apply_vector(F&& f, const Container& v) {
  return apply_vector(f, v, std::make_index_sequence<N>{});
}
}  // namespace

using intrinsics::IntrinsicOptions;
using intrinsics::Type;

template <typename Intrinsic>
class IntrinsicAdapter : public IntrinsicFunction {
 public:
  absl::string_view FunctionName() const override { return Intrinsic::kName; }
  std::vector<std::vector<Type>> SupportedVectorTypes(
      absl::string_view features) const override {
    return Intrinsic::SupportedVectorTypes(features);
  }

  llvm::Function* CreateDefinition(llvm::Module& module,
                                   IntrinsicOptions options,
                                   absl::string_view name) const override {
    absl::StatusOr<intrinsic::ParsedFunctionName> parsed =
        intrinsic::ParseFunctionName(name);
    CHECK_OK(parsed);
    absl::StatusOr<llvm::Function*> definition =
        apply_vector<Intrinsic::kNumArgs>(
            [&](auto... args) {
              if constexpr (std::is_invocable_v<
                                decltype(Intrinsic::CreateDefinition),
                                llvm::Module*, IntrinsicOptions,
                                decltype(args)...>) {
                return Intrinsic::CreateDefinition(&module, options, args...);
              } else {
                return Intrinsic::CreateDefinition(&module, args...);
              }
            },
            parsed.value().types);
    CHECK_OK(definition);
    return definition.value();
  }

  std::string GenerateVectorizedFunctionName(
      absl::Span<const Type> types) const override {
    return Intrinsic::Name(llvm::ArrayRef<Type>(types.data(), types.size()));
  }
  std::string GenerateMangledSimdPrefix(
      absl::Span<const Type> types) const override {
    return intrinsic::GetMangledNamePrefix(
        Intrinsic::kIsMasked, Intrinsic::kLastArgIsReturnType, types);
  }
};

IntrinsicFunctionLib::IntrinsicFunctionLib(const IntrinsicOptions& options)
    : options_(options), ir_libraries_(GetCppGenLibraries(options)) {
  if ((options.device_type == intrinsics::DeviceType::kIntelCpu ||
       options.device_type == intrinsics::DeviceType::kAmdCpu ||
       options.device_type == intrinsics::DeviceType::kArmCpu ||
       options.device_type == intrinsics::DeviceType::kSystemZCpu) &&
      AreCppGenIntrinsicsAvailable()) {
    intrinsic_functions_.push_back(
        std::make_unique<IntrinsicAdapter<intrinsics::YnnLog>>());
    intrinsic_functions_.push_back(
        std::make_unique<IntrinsicAdapter<intrinsics::YnnLog1p>>());
  } else {
    intrinsic_functions_.push_back(
        std::make_unique<IntrinsicAdapter<intrinsics::Log1p>>());
  }
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Ldexp>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Exp>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Exp2>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Expm1>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::FpTrunc>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Erf>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Rsqrt>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Tanh>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Atan>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Sin>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Cos>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Sinh>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Cosh>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Asin>>());
  intrinsic_functions_.push_back(
      std::make_unique<IntrinsicAdapter<intrinsics::Acos>>());
}

namespace {

// Iterate all function calls in LLVM IR and call callback.
void VisitFunctionCalls(llvm::Module& module,
                        std::function<void(llvm::CallInst&)> callback) {
  for (llvm::Function& function : module) {
    for (llvm::BasicBlock& block : function) {
      for (llvm::Instruction& inst : block) {
        if (llvm::CallInst* call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
          callback(*call);
        }
      }
    }
  }
}

// Returns the VecCallInfo that we need to generate definitions for all calls
// to math approximations in the module. Assumes that the module has already
// been optimized and that all calls to math approximations are unary.
absl::btree_map<absl::string_view, absl::btree_set<absl::string_view>>
GetCalledApproximatableFunctions(
    llvm::Module& module,
    absl::flat_hash_map<absl::string_view, absl::string_view> targets) {
  absl::btree_map<absl::string_view, absl::btree_set<absl::string_view>>
      called_targets;
  VisitFunctionCalls(module, [&](const llvm::CallInst& call) {
    if (call.getCalledFunction() != nullptr) {
      if (auto it = targets.find(call.getCalledFunction()->getName());
          it != targets.end()) {
        called_targets[it->second].insert(it->first);
      }
    }
  });
  return called_targets;
}

bool ElementTypesMatch(const std::vector<Type>& types1,
                       const std::vector<Type>& types2) {
  if (types1.size() != types2.size()) {
    return false;
  }
  for (int i = 0; i < types1.size(); ++i) {
    if (types1[i].element_type() != types2[i].element_type()) {
      return false;
    }
  }
  return true;
}

}  // anonymous namespace

std::vector<llvm::VecDesc> IntrinsicFunctionLib::Vectorizations() {
  std::vector<llvm::VecDesc> vec_descs;
  for (const auto& math_func : intrinsic_functions_) {
    // For each floating point type supported, we add all vector widths to every
    // other vector width as a possible vectorization.
    std::vector<std::vector<Type>> supported_types =
        math_func->SupportedVectorTypes(options_.features);
    for (int i = 0; i < supported_types.size(); ++i) {
      const std::vector<Type>& target_types = supported_types[i];
      for (int j = 0; j < supported_types.size(); ++j) {
        const std::vector<Type>& vector_types = supported_types[j];
        if (!ElementTypesMatch(target_types, vector_types) ||
            target_types.front().is_vector()) {
          continue;
        }
        absl::string_view target_name = intrinsic::StringInterner::Get().Intern(
            math_func->GenerateVectorizedFunctionName(target_types));
        absl::string_view vec_name = intrinsic::StringInterner::Get().Intern(
            math_func->GenerateVectorizedFunctionName(vector_types));
        CHECK(!targets_.contains(vec_name))
            << "Duplicate implementations for " << vec_name;
        targets_[vec_name] = math_func->FunctionName();
        if (target_name == vec_name) {
          continue;
        }
        size_t vector_width = vector_types.front().vector_width().value_or(1);
        if (options_.prefer_vector_width > 0 &&
            vector_width * primitive_util::BitWidth(
                               target_types.front().element_type()) >
                options_.prefer_vector_width) {
          continue;
        }
        llvm::VecDesc vec_desc = {
            target_name,
            vec_name,
            llvm::ElementCount::getFixed(vector_width),
            false,
            intrinsic::StringInterner::Get().Intern(
                math_func->GenerateMangledSimdPrefix(vector_types)),
            std::nullopt};
        vec_descs.push_back(vec_desc);
      }
    }
  }
  return vec_descs;
}

void CreateDefinitionAndReplaceDeclaration(llvm::Module& module,
                                           absl::string_view name,
                                           IntrinsicOptions options,
                                           IntrinsicFunction& math_func) {
  // The Vectorization pass may have already inserted a declaration
  // of this function that we need to rename and later remove to avoid
  // name collisions.
  llvm::Function* existing_func = module.getFunction(name);
  if (existing_func && existing_func->isDeclaration()) {
    existing_func->setName(std::string(name) + ".old_decl");
  }
  llvm::Function* definition =
      math_func.CreateDefinition(module, options, name);
  definition->setLinkage(llvm::Function::InternalLinkage);
  if (!definition->hasFnAttribute(llvm::Attribute::NoInline)) {
    definition->addFnAttr(llvm::Attribute::AlwaysInline);
  }
  llvm::verifyFunction(*definition);
  if (existing_func && existing_func->isDeclaration()) {
    // Remove the declaration and replace all uses with the
    // new definition.
    existing_func->replaceAllUsesWith(definition);
    existing_func->eraseFromParent();
  }
}

absl::flat_hash_set<absl::string_view>
IntrinsicFunctionLib::DefineIntrinsicFunctions(llvm::Module& module) {
  // Find each called target function, generate the definition and insert it
  // into the module.
  absl::flat_hash_set<absl::string_view> replaced_functions;
  auto called_functions = GetCalledApproximatableFunctions(module, targets_);

  if (!called_functions.empty()) {
    for (const auto& lib : ir_libraries_) {
      std::vector<absl::string_view> needed_signatures;
      for (const auto& [function_name, signatures] : called_functions) {
        if (lib.HandlesFunction(function_name)) {
          needed_signatures.insert(needed_signatures.end(), signatures.begin(),
                                   signatures.end());
        }
      }
      if (!needed_signatures.empty()) {
        lib.LinkFunctionsIntoModule(module, needed_signatures);
      }
    }
  }

  for (const auto& [function_name, signatures] : called_functions) {
    for (const auto& math_func : intrinsic_functions_) {
      if (math_func->FunctionName() == function_name) {
        for (const auto& signature : signatures) {
          CreateDefinitionAndReplaceDeclaration(module, signature, options_,
                                                *math_func);
          replaced_functions.insert(signature);
        }
      }
    }
  }

  CHECK(!llvm::verifyModule(module, &llvm::errs()))
      << "Module is invalid after optimization\n"
      << llvm_ir::DumpToString(&module);
  return replaced_functions;
}

bool IntrinsicFunctionLib::IsIntrinsicFunction(
    absl::string_view function_name) const {
  return targets_.contains(function_name);
}
}  // namespace xla::codegen
