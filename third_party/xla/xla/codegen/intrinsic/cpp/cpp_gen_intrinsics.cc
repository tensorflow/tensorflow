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

#include "xla/codegen/intrinsic/cpp/cpp_gen_intrinsics.h"

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/BinaryFormat/Magic.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/Argument.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/DiagnosticPrinter.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalValue.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Linker/IRMover.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "xla/codegen/intrinsic/cpp/atan_ll.h"
#include "xla/codegen/intrinsic/cpp/custom_cpp_intrinsics_ll.h"
#include "xla/codegen/intrinsic/cpp/exp2_ll.h"
#include "xla/codegen/intrinsic/cpp/expm1_ll.h"
#include "xla/codegen/intrinsic/cpp/trig_ll.h"
#include "xla/codegen/intrinsic/cpp/ynnpack_binary_ll.h"
#include "xla/codegen/intrinsic/cpp/ynnpack_unary_ll.h"
#include "xla/codegen/intrinsic/intrinsic.h"
#include "xla/service/llvm_ir/llvm_util.h"

namespace xla::codegen {

bool AreCppGenIntrinsicsAvailable() { return !::llvm_ir::kExpm1LlIr.empty(); }

std::vector<CppGenIntrinsicLibrary> GetCppGenLibraries(
    const intrinsics::IntrinsicOptions& options) {
  std::vector<CppGenIntrinsicLibrary> libraries;
  if (options.device_type != intrinsics::DeviceType::kIntelCpu &&
      options.device_type != intrinsics::DeviceType::kAmdCpu &&
      options.device_type != intrinsics::DeviceType::kArmCpu &&
      options.device_type != intrinsics::DeviceType::kSystemZCpu) {
    return libraries;
  }
  static constexpr absl::string_view kAtanFns[] = {"atan"};
  static constexpr absl::string_view kExp2Fns[] = {"exp2"};
  static constexpr absl::string_view kExpm1Fns[] = {"expm1"};
  static constexpr absl::string_view kCustomFns[] = {"sin", "cos"};
  static constexpr absl::string_view kTrigFns[] = {"sinh", "cosh", "asin",
                                                   "acos"};
  static constexpr absl::string_view kYnnpackFns[] = {"log", "log1p"};
  static constexpr absl::string_view kYnnpackBinaryFns[] = {"pow"};
  if (!::llvm_ir::kAtanLlIr.empty()) {
    libraries.emplace_back(::llvm_ir::kAtanLlIr, "atan", kAtanFns);
  }
  if (!::llvm_ir::kExp2LlIr.empty()) {
    libraries.emplace_back(::llvm_ir::kExp2LlIr, "exp2", kExp2Fns);
  }
  if (!::llvm_ir::kExpm1LlIr.empty()) {
    libraries.emplace_back(::llvm_ir::kExpm1LlIr, "expm1", kExpm1Fns);
  }
  if (!::llvm_ir::kCustomCppIntrinsicsLlIr.empty()) {
    libraries.emplace_back(::llvm_ir::kCustomCppIntrinsicsLlIr,
                           "custom_cpp_intrinsics", kCustomFns);
  }
  if (!::llvm_ir::kTrigLlIr.empty()) {
    libraries.emplace_back(::llvm_ir::kTrigLlIr, "trig", kTrigFns);
  }
  if (!::llvm_ir::kYnnpackUnaryLlIr.empty()) {
    libraries.emplace_back(::llvm_ir::kYnnpackUnaryLlIr, "ynnpack_unary",
                           kYnnpackFns);
  }
  if (!::llvm_ir::kYnnpackBinaryLlIr.empty()) {
    libraries.emplace_back(::llvm_ir::kYnnpackBinaryLlIr, "ynnpack_binary",
                           kYnnpackBinaryFns);
  }
  return libraries;
}

namespace {

// Strips host target-cpu/target-features (which block AlwaysInliner TTI checks)
// and SSP/stack-probe attributes (which AlwaysInliner merges into the caller).
void StripHostFunctionAttributes(llvm::Function* func) {
  for (llvm::StringRef attr :
       {"probe-stack", "stack-probe-size", "stack-protector-buffer-size",
        "target-cpu", "target-features"}) {
    func->removeFnAttr(attr);
  }
  func->removeFnAttr(llvm::Attribute::StackProtect);
  func->removeFnAttr(llvm::Attribute::StackProtectReq);
  func->removeFnAttr(llvm::Attribute::StackProtectStrong);
}

void PrepareForInlining(llvm::Function* func) {
  func->setLinkage(llvm::Function::InternalLinkage);
  func->setComdat(nullptr);
  if (!func->hasFnAttribute(llvm::Attribute::NoInline)) {
    func->addFnAttr(llvm::Attribute::AlwaysInline);
  }
}

// Marks `root` and any reachable local-linkage callees (such as `noinline`
// helpers when bitcode is loaded without `LinkIntoModule`) with
// `kNoFpContractAttr`.
void TagWithNoFpContract(llvm::Function* root) {
  std::vector<llvm::Function*> worklist = {root};
  while (!worklist.empty()) {
    llvm::Function* fn = worklist.back();
    worklist.pop_back();
    if (fn->isDeclaration() || fn->hasFnAttribute(llvm_ir::kNoFpContractAttr)) {
      continue;
    }
    fn->addFnAttr(llvm_ir::kNoFpContractAttr);
    for (llvm::BasicBlock& bb : *fn) {
      for (llvm::Instruction& inst : bb) {
        if (auto* call = llvm::dyn_cast<llvm::CallBase>(&inst)) {
          llvm::Function* callee = call->getCalledFunction();
          if (callee != nullptr && callee->hasLocalLinkage()) {
            worklist.push_back(callee);
          }
        }
      }
    }
  }
}

// Wraps `body`, whose host C ABI signature returns through sret and/or takes
// arguments through pointers, in a function of the requested value signature.
llvm::Function* CreateDirectAdapter(llvm::Module* module, llvm::Function* body,
                                    llvm::FunctionType* type) {
  const llvm::DataLayout& data_layout = module->getDataLayout();
  std::string name = body->getName().str();
  body->setName(name + ".body");
  PrepareForInlining(body);

  llvm::Function* adapter = llvm::Function::Create(
      type, llvm::Function::InternalLinkage, name, module);
  PrepareForInlining(adapter);
  llvm::IRBuilder<> builder(
      llvm::BasicBlock::Create(module->getContext(), "entry", adapter));
  auto create_slot = [&](llvm::Type* slot_type, llvm::MaybeAlign param_align) {
    llvm::AllocaInst* slot = builder.CreateAlloca(slot_type);
    llvm::Align alignment = data_layout.getPrefTypeAlign(slot_type);
    if (param_align) {
      alignment = std::max(alignment, *param_align);
    }
    slot->setAlignment(alignment);
    return slot;
  };

  std::vector<llvm::Value*> args;
  unsigned body_arg = 0;
  llvm::AllocaInst* ret_slot = nullptr;
  if (body->getReturnType()->isVoidTy() && body->arg_size() > 0 &&
      body->hasParamAttribute(0, llvm::Attribute::StructRet)) {
    ret_slot =
        create_slot(body->getParamStructRetType(0), body->getParamAlign(0));
    args.push_back(ret_slot);
    body_arg = 1;
  }
  args.reserve(args.size() + adapter->arg_size());
  for (llvm::Argument& arg : adapter->args()) {
    CHECK_LT(body_arg, body->arg_size())
        << "CppGen function '" << name << "' has fewer parameters than "
        << llvm_ir::DumpToString(type);
    if (body->getArg(body_arg)->getType()->isPointerTy() &&
        !arg.getType()->isPointerTy()) {
      llvm::AllocaInst* slot =
          create_slot(arg.getType(), body->getParamAlign(body_arg));
      builder.CreateStore(&arg, slot);
      args.push_back(slot);
    } else if (body->getArg(body_arg)->getType() != arg.getType()) {
      llvm::Type* target_type = body->getArg(body_arg)->getType();
      CHECK_EQ(data_layout.getTypeSizeInBits(arg.getType()),
               data_layout.getTypeSizeInBits(target_type))
          << "Adapter argument size mismatch for " << name;
      args.push_back(builder.CreateBitCast(&arg, target_type));
    } else {
      args.push_back(&arg);
    }
    ++body_arg;
  }
  CHECK_EQ(body_arg, body->arg_size())
      << "CppGen function '" << name << "' has more parameters than "
      << llvm_ir::DumpToString(type);

  llvm::CallInst* call = builder.CreateCall(body, args);
  for (unsigned i = 0; i < body->arg_size(); ++i) {
    call->addParamAttrs(
        i, llvm::AttrBuilder(module->getContext(),
                             body->getAttributes().getParamAttrs(i)));
  }
  llvm::Value* result = call;
  if (ret_slot != nullptr) {
    result = builder.CreateLoad(type->getReturnType(), ret_slot);
  } else if (result->getType() != type->getReturnType()) {
    llvm::Type* ret_type = type->getReturnType();
    CHECK_EQ(data_layout.getTypeSizeInBits(result->getType()),
             data_layout.getTypeSizeInBits(ret_type))
        << "Adapter return size mismatch for " << name;
    result = builder.CreateBitCast(result, ret_type);
  }
  CHECK(result->getType() == type->getReturnType())
      << "CppGen function '" << name << "' returns "
      << llvm_ir::DumpToString(body->getReturnType()) << ", expected "
      << llvm_ir::DumpToString(type->getReturnType());
  builder.CreateRet(result);
  return adapter;
}

}  // namespace

llvm::Function* GetCppGenFunction(llvm::Module* module, absl::string_view name,
                                  llvm::FunctionType* type) {
  llvm::Function* func =
      module->getFunction(llvm::StringRef(name.data(), name.size()));
  CHECK(func != nullptr)
      << "CppGen function '" << name
      << "' was not found in the module. Ensure the "
         "function name is correct and the library "
         "containing it was linked by IntrinsicFunctionLib.\n"
      << llvm_ir::DumpToString(module);

  if (func->isDeclaration()) {
    return func;
  }
  TagWithNoFpContract(func);
  if (func->getFunctionType() != type) {
    return CreateDirectAdapter(module, func, type);
  }
  PrepareForInlining(func);
  return func;
}

std::unique_ptr<llvm::Module> ParseEmbeddedBitcode(
    llvm::LLVMContext& context, absl::string_view bitcode,
    absl::string_view source_name) {
  if (bitcode.empty()) {
    LOG_FIRST_N(INFO, 1)
        << "Empty bitcode string provided for " << source_name
        << ". Optimizations relying on this IR will be disabled.";
    return std::make_unique<llvm::Module>("empty", context);
  }

  llvm::SMDiagnostic diagnostic;
  std::unique_ptr<llvm::MemoryBuffer> buffer = llvm::MemoryBuffer::getMemBuffer(
      llvm::StringRef(bitcode.data(), bitcode.size()),
      llvm::StringRef(source_name.data(), source_name.size()),
      /*RequiresNullTerminator=*/false);
  std::unique_ptr<llvm::Module> module =
      llvm::parseIR(buffer->getMemBufferRef(), diagnostic, context);

  CHECK(module != nullptr) << "Failed to parse IR: "
                           << diagnostic.getMessage().str() << "\n"
                           << bitcode;
  // Mach-O clang emits asm("name") labels as "\01name"; match ELF naming.
  for (llvm::Function& func : *module) {
    llvm::StringRef name = func.getName();
    if (name.consume_front("\01")) {
      func.setName(name);
    }
  }

  // Clear module inline asm from standard library headers (e.g. GCC
  // libstdc++'s `module asm ".globl _ZSt21ios_base_library_initv"` from
  // <iostream>) so it does not pollute JIT modules.
  module->removeModuleInlineAsm();

  // Strip any global constructors (e.g. static std::ios_base::Init from
  // standard library headers) and unreferenced runtime declarations/functions
  // so they do not pollute JIT modules.
  if (llvm::GlobalVariable* ctors =
          module->getNamedGlobal("llvm.global_ctors")) {
    ctors->eraseFromParent();
  }
  bool changed = true;
  while (changed) {
    changed = false;
    for (llvm::Function& func :
         llvm::make_early_inc_range(module->functions())) {
      if (func.use_empty() &&
          (func.isDeclaration() || func.hasInternalLinkage())) {
        func.eraseFromParent();
        changed = true;
      }
    }
    for (llvm::GlobalVariable& gv :
         llvm::make_early_inc_range(module->globals())) {
      if (gv.use_empty()) {
        gv.eraseFromParent();
        changed = true;
      }
    }
  }

  return module;
}

// The default LLVM diagnostic handler uses llvm::errs(), which is not
// thread-safe.
static void DiagnosticHandler(const llvm::DiagnosticInfo* diag_info,
                              void* context) {
  std::string error_string;
  llvm::raw_string_ostream string_printer(error_string);
  llvm::DiagnosticPrinterRawOStream diagnostic_printer(string_printer);
  diag_info->print(diagnostic_printer);

  if (diag_info->getSeverity() == llvm::DS_Error) {
    LOG(ERROR) << error_string;
  } else {
    VLOG(1) << error_string;
  }
}

namespace {

std::unique_ptr<llvm::Module> LoadLibraryModule(llvm::LLVMContext& context,
                                                absl::string_view ir_text,
                                                absl::string_view source_name,
                                                bool lazy) {
  llvm::StringRef ir_ref(ir_text.data(), ir_text.size());
  if (lazy && llvm::identify_magic(ir_ref) == llvm::file_magic::bitcode) {
    llvm::MemoryBufferRef buf(
        ir_ref, llvm::StringRef(source_name.data(), source_name.size()));
    llvm::Expected<std::unique_ptr<llvm::Module>> mod_or_err =
        llvm::getLazyBitcodeModule(buf, context,
                                   /*ShouldLazyLoadMetadata=*/true);
    CHECK(mod_or_err) << "Failed to lazily parse bitcode for " << source_name
                      << ": " << llvm::toString(mod_or_err.takeError());
    std::unique_ptr<llvm::Module> module = std::move(*mod_or_err);
    for (llvm::Function& func : *module) {
      llvm::StringRef name = func.getName();
      if (name.consume_front("\01")) {
        func.setName(name);
      }
    }
    module->removeModuleInlineAsm();
    return module;
  }
  return ParseEmbeddedBitcode(context, ir_text, source_name);
}

void LinkSelectedFunctions(
    llvm::Module& dst_module, absl::string_view ir_text,
    absl::string_view source_name,
    std::optional<absl::Span<const absl::string_view>> function_names) {
  if (ir_text.empty() || (function_names && function_names->empty())) {
    return;
  }
  llvm::LLVMContext& context = dst_module.getContext();
  std::unique_ptr<llvm::Module> lib_module = LoadLibraryModule(
      context, ir_text, source_name, /*lazy=*/function_names.has_value());

  llvm::SmallVector<llvm::GlobalValue*, 8> values_to_link;
  std::vector<std::string> linked_external_names;
  // IRMover merges same-named external symbols regardless of signature.
  std::vector<std::pair<llvm::Function*, std::string>> mismatched_decls;

  auto register_func = [&](llvm::Function& func) {
    if (func.isDeclaration()) {
      return;
    }
    // Tag before moving so colliding internal helpers renamed by IRMover keep
    // the attribute and pre-existing destination functions are untouched.
    func.addFnAttr(llvm_ir::kNoFpContractAttr);
    StripHostFunctionAttributes(&func);
    if (func.hasLocalLinkage()) {
      PrepareForInlining(&func);
      values_to_link.push_back(&func);
      return;
    }
    llvm::Function* existing = dst_module.getFunction(func.getName());
    if (existing != nullptr && !existing->isDeclaration()) {
      return;
    }
    if (existing != nullptr &&
        existing->getFunctionType() != func.getFunctionType()) {
      mismatched_decls.emplace_back(existing, func.getName().str());
      existing->setName(func.getName() + ".old_decl");
    }
    values_to_link.push_back(&func);
    linked_external_names.push_back(func.getName().str());
  };

  if (function_names.has_value()) {
    // IRMover pulls referenced local-linkage helpers automatically without
    // invoking AddLazyFor, so prepare all local-linkage definitions in the
    // symbol table up front (without materializing their bodies).
    for (llvm::Function& func : *lib_module) {
      if (!func.isDeclaration() && func.hasLocalLinkage()) {
        func.addFnAttr(llvm_ir::kNoFpContractAttr);
        StripHostFunctionAttributes(&func);
        PrepareForInlining(&func);
      }
    }
    for (absl::string_view name : *function_names) {
      if (llvm::Function* func = lib_module->getFunction(
              llvm::StringRef(name.data(), name.size()))) {
        register_func(*func);
      }
    }
  } else {
    for (llvm::Function& func : *lib_module) {
      register_func(func);
    }
  }
  if (values_to_link.empty()) {
    return;
  }

  lib_module->setDataLayout(dst_module.getDataLayout());

  auto old_handler = context.getDiagnosticHandlerCallBack();
  void* old_handler_context = context.getDiagnosticContext();
  context.setDiagnosticHandlerCallBack(DiagnosticHandler, nullptr);

  llvm::IRMover mover(dst_module);
  llvm::Error err = mover.move(
      std::move(lib_module), values_to_link,
      [](llvm::GlobalValue& gv, llvm::IRMover::ValueAdder add) {
        if (gv.isDeclaration()) {
          return;
        }
        if (auto* fn = llvm::dyn_cast<llvm::Function>(&gv)) {
          fn->addFnAttr(llvm_ir::kNoFpContractAttr);
          StripHostFunctionAttributes(fn);
          PrepareForInlining(fn);
        }
        add(gv);
      },
      /*IsPerformingImport=*/false);
  context.setDiagnosticHandlerCallBack(old_handler, old_handler_context);
  CHECK(!err) << "LLVM IRMover failed to link CppGen functions from "
              << source_name << ": " << llvm::toString(std::move(err));

  for (const auto& name : linked_external_names) {
    llvm::Function* linked_func = dst_module.getFunction(name);
    if (linked_func != nullptr && !linked_func->isDeclaration()) {
      PrepareForInlining(linked_func);
    }
  }

  for (const auto& [decl, name] : mismatched_decls) {
    llvm::Function* adapter =
        GetCppGenFunction(&dst_module, name, decl->getFunctionType());
    decl->replaceAllUsesWith(adapter);
    decl->eraseFromParent();
  }
}

}  // namespace

void CppGenIntrinsicLibrary::LinkIntoModule(llvm::Module& dst_module) const {
  LinkSelectedFunctions(dst_module, ir_text_, source_name_, std::nullopt);
}

void CppGenIntrinsicLibrary::LinkFunctionsIntoModule(
    llvm::Module& dst_module,
    absl::Span<const absl::string_view> function_names) const {
  LinkSelectedFunctions(dst_module, ir_text_, source_name_, function_names);
}

}  // namespace xla::codegen
