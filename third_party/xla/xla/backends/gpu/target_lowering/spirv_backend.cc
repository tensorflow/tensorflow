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

#include "xla/backends/gpu/target_lowering/spirv_backend.h"

#include <memory>
#include <string>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/status/status_macros.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetLoweringObjectFile.h"
#include "llvm/Transforms/Scalar.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/lib/Target/SPIRV/MCTargetDesc/SPIRVBaseInfo.h"
#include "llvm/lib/Target/SPIRV/SPIRVAPI.h"
#include "llvm/lib/Target/SPIRV/SPIRVSubtarget.h"
#include "llvm/lib/Target/SPIRV/SPIRVTargetMachine.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/target_lowering/gpu_backend_lib.h"
#include "xla/service/llvm_ir/llvm_command_line_options.h"
#include "tsl/platform/errors.h"

namespace xla::gpu::spirv {

namespace {

// Default inline threshold value to use in llvm.
const int kDefaultInlineThreshold = 1100;

// SPIR-V LLVM representation address spaces used by this backend.
// https://github.com/KhronosGroup/SPIRV-LLVM-Translator/blob/main/docs/SPIRVRepresentationInLLVM.rst#address-spaces
constexpr unsigned kSpirvLlvmDefaultAddressSpace = 0;
constexpr unsigned kSpirvLlvmCrossWorkgroupAddressSpace = 1;

void SPIRVBackendInit() {
  LLVMInitializeSPIRVTargetInfo();
  LLVMInitializeSPIRVTarget();
  LLVMInitializeSPIRVTargetMC();
  LLVMInitializeSPIRVAsmPrinter();

  // Initialize the LLVM optimization passes.
  llvm::PassRegistry* registry = llvm::PassRegistry::getPassRegistry();
  InitializePasses(registry);
}

absl::Status SPIRVTargetModuleLinker(
    llvm::Module* module, stream_executor::GpuComputeCapability gpu_version,
    const DebugOptions& debug_options, const std::string& device_bitcode_path) {
  return absl::OkStatus();
}

std::string EmitModuleToSPIRV(llvm::Module* module,
                              llvm::TargetMachine* target_machine) {
  std::string spirv_binary;
  llvm::raw_string_ostream string_stream(spirv_binary);
  llvm::buffer_ostream buffered_stream(string_stream);
  llvm::legacy::PassManager pm;
  // Unlike other GPU backends like NVTPTX and AMDGPU, SPIRV does not have
  // address inference pass in the TargetPassConfig. So we do it here
  // explicitly.
  pm.add(llvm::createInferAddressSpacesPass(kSpirvLlvmDefaultAddressSpace));
  pm.add(new llvm::TargetLibraryInfoWrapperPass(
      llvm::Triple(module->getTargetTriple())));
  std::unique_ptr<llvm::MachineModuleInfoWrapperPass> mmiwp(
      new llvm::MachineModuleInfoWrapperPass(target_machine));
  // Force CodeGen opt level to None to match the previously used
  // SPIRVTranslateModule API (see llvm/lib/Target/SPIRV/SPIRVAPI.cpp), which
  // defaulted to None. The current default is O2, which triggered accuracy
  // regressions in the SPIR-V backend, so we pin it back to None here.
  // TODO(intel-tf): Revisit this once the SPIR-V backend is fixed to support
  // O2.
  target_machine->setOptLevel(llvm::CodeGenOptLevel::None);
  target_machine->getObjFileLowering()->initialize(mmiwp->getMMI().getContext(),
                                                   *target_machine, *module);
  target_machine->addPassesToEmitFile(pm, buffered_stream, nullptr,
                                      llvm::CodeGenFileType::ObjectFile);

  pm.run(*module);
  return spirv_binary;
}

llvm::IntegerType* GetSubByteElementType(llvm::Type* call_type) {
  llvm::Type* scalar = call_type->getScalarType();
  if (auto* type = llvm::dyn_cast<llvm::IntegerType>(scalar)) {
    return type->getBitWidth() < 8 ? type : nullptr;
  }
  return nullptr;
}

// Expand sub-byte integer llvm bitreverse intrinsic calls because SPIR-V has no
// native support for such integer types.
void ExpandSubByteBitReverse(llvm::Module* module) {
  llvm::SmallVector<llvm::CallInst*> calls;
  for (auto& func : *module) {
    for (auto& bb : func) {
      for (auto& inst : bb) {
        llvm::IntrinsicInst* call = llvm::dyn_cast<llvm::IntrinsicInst>(&inst);
        if (call && call->getIntrinsicID() == llvm::Intrinsic::bitreverse &&
            GetSubByteElementType(call->getType())) {
          calls.push_back(call);
        }
      }
    }
  }
  for (llvm::CallInst* call : calls) {
    llvm::IRBuilder<> builder(call);
    llvm::Type* type = call->getType();
    llvm::Type* wide_type = llvm::Type::getInt32Ty(module->getContext());
    if (auto* vec_type = llvm::dyn_cast<llvm::FixedVectorType>(type)) {
      wide_type = llvm::FixedVectorType::get(builder.getInt32Ty(),
                                             vec_type->getNumElements());
    }
    llvm::Value* zext = builder.CreateZExt(call->getArgOperand(0), wide_type);
    llvm::Function* bitrev = llvm::Intrinsic::getOrInsertDeclaration(
        module, llvm::Intrinsic::bitreverse, {wide_type});
    llvm::Value* rev = builder.CreateCall(bitrev, {zext});
    llvm::Value* shr = builder.CreateLShr(
        rev, 32 - GetSubByteElementType(type)->getBitWidth());
    llvm::Value* result = builder.CreateTrunc(shr, type);
    call->replaceAllUsesWith(result);
    call->eraseFromParent();
  }
}

// Emitters create globals in address space 0. Move such globals to SPIR-V
// CrossWorkgroup address space. Existing users keep seeing an addrspace-0
// pointer via an addrspacecast constant expression which InferAddressSpaces
// will fold away later.
void MoveGlobalsToCrossWorkgroup(llvm::Module* module) {
  llvm::SmallVector<llvm::GlobalVariable*> globals;
  for (llvm::GlobalVariable& global : module->globals()) {
    if (global.getAddressSpace() == kSpirvLlvmDefaultAddressSpace &&
        !global.getName().starts_with("llvm.")) {
      globals.push_back(&global);
    }
  }
  for (llvm::GlobalVariable* old_global : globals) {
    auto* new_global = new llvm::GlobalVariable(
        *module, old_global->getValueType(), old_global->isConstant(),
        old_global->getLinkage(),
        old_global->hasInitializer() ? old_global->getInitializer() : nullptr,
        "", old_global, old_global->getThreadLocalMode(),
        kSpirvLlvmCrossWorkgroupAddressSpace,
        old_global->isExternallyInitialized());
    new_global->copyAttributesFrom(old_global);
    new_global->copyMetadata(old_global, 0);
    new_global->takeName(old_global);
    old_global->replaceAllUsesWith(llvm::ConstantExpr::getAddrSpaceCast(
        new_global, old_global->getType()));
    old_global->eraseFromParent();
  }
}

}  // namespace

std::vector<std::string> SPIRVExtensionsEnumToString(
    const llvm::ExtensionSet& enum_extensions) {
  std::vector<std::string> str_extensions;
  for (auto& ext : enum_extensions) {
    str_extensions.push_back(llvm::getSymbolicOperandMnemonic(
        llvm::SPIRV::OperandCategory::ExtensionOperand, ext));
  }
  return str_extensions;
}

std::vector<std::string> GetSPIRVBackendOptions(
    const DebugOptions& debug_options) {
  // Feed all customized flags here, so we can override them with llvm_cl_opts
  // without redeploy the compiler for development purpose.
  std::vector<std::string> backend_llvm_opts;
  // Without the SPV_EXT_long_vector extension, SPIR-V supports only vectors
  // of 2, 3, 4, 8, or 16 elements. Only newer Intel GPU drivers support the
  // extension, so disable the vector optimizations that can produce other
  // vector lengths.
  // TODO(intel-tf): Remove these workarounds once the oneAPI toolchain is
  // upgraded to 2026.3 or later.
  backend_llvm_opts.emplace_back("-disable-vector-combine");
  backend_llvm_opts.emplace_back("-slp-vectorize-hor=false");

  auto backend_extra_llvm_opts = llvm_ir::ExtractXlaBackendExtraOptions(
      debug_options.xla_backend_extra_options());
  backend_llvm_opts.insert(backend_llvm_opts.end(),
                           backend_extra_llvm_opts.cbegin(),
                           backend_extra_llvm_opts.cend());

  return backend_llvm_opts;
}

absl::StatusOr<std::string> CompileToSPIRV(
    llvm::Module* module, stream_executor::GpuComputeCapability gpu_version,
    const DebugOptions& debug_options) {
  static absl::once_flag backend_init_flag;
  static absl::NoDestructor<std::vector<std::string>> spirv_extensions;
  absl::call_once(backend_init_flag, SPIRVBackendInit);
  auto llvm_opts = GetSPIRVBackendOptions(debug_options);
  llvm_ir::LLVMCommandLineOptionsLock llvm_lock(llvm_opts);
  // SLP and VectorCombine read their options from the LLVMContext
  llvm_ir::LLVMCommandLineOptionsLock::ApplyLibraryOptions(
      module->getContext());

  // Preserve the existing rewrite of SPIR-V kernel pointer arguments in the
  // default LLVM address space to CrossWorkgroup. Kernel signatures can also
  // contain scalar arguments, so only pointer arguments participate in the
  // rewrite.
  llvm::LLVMContext& context = module->getContext();
  llvm::SmallVector<llvm::Function*> kernel_funcs;
  for (auto& func : *module) {
    if (func.getCallingConv() == llvm::CallingConv::SPIR_KERNEL) {
      kernel_funcs.push_back(&func);
    }
  }
  for (auto old_func : kernel_funcs) {
    if (old_func->getCallingConv() == llvm::CallingConv::SPIR_KERNEL) {
      std::vector<llvm::Type*> new_arg_types;
      bool needs_rewrite = false;
      for (auto& old_arg : old_func->args()) {
        llvm::Type* old_arg_type = old_arg.getType();
        auto ptr_type = llvm::dyn_cast<llvm::PointerType>(old_arg_type);
        if (ptr_type &&
            ptr_type->getAddressSpace() == kSpirvLlvmDefaultAddressSpace) {
          auto new_arg_type = llvm::PointerType::get(
              context, kSpirvLlvmCrossWorkgroupAddressSpace);
          new_arg_types.push_back(new_arg_type);
          needs_rewrite = true;
        } else {
          new_arg_types.push_back(old_arg_type);
        }
      }
      if (!needs_rewrite) {
        continue;
      }
      auto new_func_type = llvm::FunctionType::get(
          old_func->getReturnType(), new_arg_types, old_func->isVarArg());

      auto new_func = llvm::Function::Create(
          new_func_type, old_func->getLinkage(), old_func->getName(), module);

      // We do not want to modify type of arguments of old func at the uses,
      // hence using identity map.
      llvm::ValueToValueMapTy identity_map;
      for (auto& old_arg : old_func->args()) {
        identity_map[&old_arg] = &old_arg;
      }
      llvm::SmallVector<llvm::ReturnInst*> returns;
      llvm::CloneFunctionInto(new_func, old_func, identity_map,
                              llvm::CloneFunctionChangeType::LocalChangesOnly,
                              returns);

      llvm::IRBuilder<> builder(&(*new_func->begin()->begin()));
      auto new_arg_it = new_func->arg_begin();
      auto old_arg_it = old_func->arg_begin();
      for (; old_arg_it != old_func->arg_end(); ++old_arg_it, ++new_arg_it) {
        if (auto old_ptr_type =
                llvm::dyn_cast<llvm::PointerType>(old_arg_it->getType())) {
          auto cast = builder.CreateAddrSpaceCast(new_arg_it, old_ptr_type);
          old_arg_it->replaceAllUsesWith(cast);
        } else {
          old_arg_it->replaceAllUsesWith(&*new_arg_it);
        }
      }
      // TODO: Update kernel function's uses. Currently, we are assuming that
      // kernel function is not called by any other functions in the current
      // LLVM module.
      new_func->takeName(old_func);
      old_func->eraseFromParent();
    }
  }

  llvm::Triple default_target_triple("spirv64-unknown-unknown");
  std::unique_ptr<llvm::TargetMachine> target_machine =
      GetTargetMachine(default_target_triple, "", debug_options, "");
  // Set datalayout and spirv extenstions.
  module->setDataLayout(target_machine->createDataLayout());
  llvm::SPIRVTargetMachine* sub_target =
      static_cast<llvm::SPIRVTargetMachine*>(target_machine.get());
  const_cast<llvm::SPIRVSubtarget*>(sub_target->getSubtargetImpl())
      ->initAvailableExtensions(common_spirv_extensions);

  MoveGlobalsToCrossWorkgroup(module);

  ABSL_RETURN_IF_ERROR(LinkAndOptimizeModule(
      module, gpu_version, debug_options, "", SPIRVTargetModuleLinker,
      default_target_triple, target_machine.get(), kDefaultInlineThreshold));

  ExpandSubByteBitReverse(module);

  // The LLVM SPIR-V backend removes unused globals during its passes for
  // translation to SPIR-V. To prevent this, we create a fake use of those
  // globals with a minimal fake use function. We first create a global pointer
  // list with appending linkage containing pointers to all globals in the
  // module. And then the fake use function uses getelementptr and load
  // instruction to load the first element of the global pointer list.
  llvm::Type* ptr_type = llvm::PointerType::getUnqual(context);
  llvm::SmallVector<llvm::Constant*> global_ptrs;
  for (llvm::GlobalVariable& global_var : module->globals()) {
    global_ptrs.push_back(
        llvm::ConstantExpr::getPointerCast(&global_var, ptr_type));
  }
  if (!global_ptrs.empty()) {
    auto* arr_type = llvm::ArrayType::get(ptr_type, global_ptrs.size());
    auto* arr_init = llvm::ConstantArray::get(arr_type, global_ptrs);
    auto* global_ptr_arr = new llvm::GlobalVariable(
        arr_type, /*isConstant=*/false, llvm::GlobalValue::AppendingLinkage,
        /*Initializer=*/arr_init, "global_ptr_list",
        /*ThreadLocalMode=*/llvm::GlobalValue::NotThreadLocal,
        /*AddressSpace=*/kSpirvLlvmCrossWorkgroupAddressSpace,
        /*isExternallyInitialized=*/false);
    global_ptr_arr->setAlignment(llvm::Align(kConstantBufferAlignBytes));
    module->insertGlobalVariable(global_ptr_arr);

    // Create a fake use function that loads the first element of
    // global_ptr_list to prevent it from being optimized away.
    auto* fake_use_func_type =
        llvm::FunctionType::get(ptr_type, /*isVarArg=*/false);
    auto* fake_use_func = llvm::Function::Create(
        fake_use_func_type, llvm::GlobalValue::ExternalLinkage,
        "fake_use_globals", module);
    fake_use_func->setCallingConv(llvm::CallingConv::SPIR_FUNC);
    auto* bb = llvm::BasicBlock::Create(context, "entry", fake_use_func);
    llvm::IRBuilder<> ir_builder(bb);
    auto* gep = ir_builder.CreateConstGEP2_64(arr_type, global_ptr_arr,
                                              /*Idx0=*/0, /*Idx1=*/0);
    auto* load = ir_builder.CreateLoad(ptr_type, gep);
    ir_builder.CreateRet(load);
  }

  return EmitModuleToSPIRV(module, target_machine.get());
}

}  // namespace xla::gpu::spirv
