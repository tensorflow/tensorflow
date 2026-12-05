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

#include "xla/codegen/intrinsic/simple_jit_runner.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/call_once.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ExecutionEngine/JITEventListener.h"
#include "llvm/ExecutionEngine/JITLink/JITLinkMemoryManager.h"
#include "llvm/ExecutionEngine/Orc/CompileUtils.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/IRCompileLayer.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/RTDyldObjectLinkingLayer.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/ExecutionEngine/SectionMemoryManager.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Errc.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/TypeSize.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/xla_data.pb.h"

namespace xla::codegen::intrinsic {

namespace {
void initializeNativeTargets() {
  static absl::once_flag once;
  absl::call_once(once, []() {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
  });
}
}  // namespace

JitRunner::JitRunner(std::unique_ptr<llvm::Module> module,
                     std::unique_ptr<llvm::LLVMContext> context) {
  initializeNativeTargets();
  tsc_ = std::make_unique<llvm::orc::ThreadSafeContext>(std::move(context));
  perf_listener_ = llvm::JITEventListener::createPerfJITEventListener();
  auto jit_target_machine_builder =
      llvm::orc::JITTargetMachineBuilder::detectHost();
  if (!jit_target_machine_builder) {
    llvm::report_fatal_error(
        llvm::Twine(llvm::toString(jit_target_machine_builder.takeError())));
  }
  if (jit_target_machine_builder->getTargetTriple().isAArch64()) {
    // Match production XLA:CPU (xla/backends/cpu/target_machine_options.cc),
    // which caps AArch64 to NEON and disables SVE/SVE2.
    jit_target_machine_builder->addFeatures({"-sve", "-sve2"});
  }
  auto jit_builder = llvm::orc::LLJITBuilder();
  jit_builder.setJITTargetMachineBuilder(
      std::move(*jit_target_machine_builder));
  if (perf_listener_ != nullptr) {
    jit_builder.setObjectLinkingLayerCreator(
        [&](llvm::orc::ExecutionSession& ES,
            llvm::jitlink::JITLinkMemoryManager& /*MemMgr*/) {
          auto obj_layer =
              std::make_unique<llvm::orc::RTDyldObjectLinkingLayer>(
                  ES, [](const llvm::MemoryBuffer& _) {
                    return std::make_unique<llvm::SectionMemoryManager>();
                  });
          obj_layer->registerJITEventListener(*perf_listener_);
          return obj_layer;
        });
  }
  auto jit_or_err = jit_builder.create();
  if (!jit_or_err) {
    llvm::report_fatal_error(
        llvm::Twine(llvm::toString(jit_or_err.takeError())));
  }
  jit_ = std::move(jit_or_err.get());
  // Match what production XLA:CPU codegen does in `IrCompiler::RunIrPasses`, so
  // that handwritten-IR accuracy tests measure contracted (FMA-fused) code
  // while CppGen bitcode functions tagged with `kNoFpContractAttr` are skipped.
  llvm_ir::SetAllowContractOnFpArithmetic(*module);
  llvm::orc::ThreadSafeModule tsm(std::move(module), *tsc_);
  llvm::ExitOnError exit_on_err;
  exit_on_err(jit_->addIRModule(std::move(tsm)));
}

// Returns a JITed function that loops over a vectorized function.
// The original function is expected to have a signature like:
//   <VectorSize x RetType> func(<VectorSize x Arg1Type>, <VectorSize x
//   Arg2Type>, ...)
// This function creates a wrapper that bridges the gap between C++ array
// types and LLVM vector types. The returned std::function has a signature like:
// void fn(std:::array<ArgTypes, VectorSize>& return_array,
//   size_t iteration_count, size_t source_array_length, const
//   std::array<ArgTypes, VectorSize>&...)
llvm::Expected<void*> JitRunner::CreateVectorWrapperWithLoop(
    const std::string& original_function_name, size_t vector_size,
    PrimitiveType ret_type, std::vector<PrimitiveType> arg_types) {
  return tsc_->withContextDo([&](llvm::LLVMContext* ctx)
                                 -> llvm::Expected<void*> {
    auto wrapper_module_owner = std::make_unique<llvm::Module>(
        original_function_name + "_wrapper_module", *ctx);
    llvm::Module* wrapper_module = wrapper_module_owner.get();
    llvm::IRBuilder<> builder(*ctx);

    auto vec_type = [&](PrimitiveType type) {
      return llvm::VectorType::get(llvm_ir::PrimitiveTypeToIrType(type, *ctx),
                                   llvm::ElementCount::getFixed(vector_size));
    };

    llvm::Type* ret_vec_type = vec_type(ret_type);
    std::vector<llvm::Type*> arg_vec_types;
    arg_vec_types.reserve(arg_types.size());
    for (PrimitiveType arg_type : arg_types) {
      arg_vec_types.push_back(vec_type(arg_type));
    }

    llvm::FunctionType* original_func_type =
        llvm::FunctionType::get(ret_vec_type, arg_vec_types, false);
    llvm::Function* original_func = llvm::Function::Create(
        original_func_type, llvm::Function::ExternalLinkage,
        original_function_name, *wrapper_module);

    std::vector<llvm::Type*> wrapper_arg_types;
    // 1. Pointer to write the return data
    wrapper_arg_types.push_back(llvm::PointerType::get(*ctx, 0));
    // 2. Iteration count, passed by value
    wrapper_arg_types.push_back(builder.getInt32Ty());
    // 3. Data length (number of elements in source arrays), by value
    wrapper_arg_types.push_back(builder.getInt32Ty());
    // 4. Pointers for each input data array
    wrapper_arg_types.insert(wrapper_arg_types.end(), arg_vec_types.size(),
                             llvm::PointerType::get(*ctx, 0));

    llvm::FunctionType* wrapper_llvm_func_type =
        llvm::FunctionType::get(builder.getVoidTy(), wrapper_arg_types, false);
    std::string wrapper_function_name = original_function_name + "_wrapper";
    llvm::Function* wrapper_llvm_func = llvm::Function::Create(
        wrapper_llvm_func_type, llvm::Function::ExternalLinkage,
        wrapper_function_name, *wrapper_module);

    llvm::BasicBlock* entry_block =
        llvm::BasicBlock::Create(*ctx, "entry", wrapper_llvm_func);
    llvm::BasicBlock* loop_header =
        llvm::BasicBlock::Create(*ctx, "loop.header", wrapper_llvm_func);
    llvm::BasicBlock* loop_body =
        llvm::BasicBlock::Create(*ctx, "loop.body", wrapper_llvm_func);
    llvm::BasicBlock* loop_exit =
        llvm::BasicBlock::Create(*ctx, "loop.exit", wrapper_llvm_func);
    builder.SetInsertPoint(entry_block);
    // Use a pointer here to make the loop difficult to optimize away.
    llvm::AllocaInst* counter =
        builder.CreateAlloca(builder.getInt32Ty(), nullptr, "counter");
    builder.CreateStore(builder.getInt32(0), counter);
    builder.CreateBr(loop_header);

    builder.SetInsertPoint(loop_header);
    llvm::Value* loop_iterations = wrapper_llvm_func->getArg(1);
    llvm::Value* current_count =
        builder.CreateLoad(builder.getInt32Ty(), counter, "current_count");
    llvm::Value* condition =
        builder.CreateICmpSLT(current_count, loop_iterations, "loop_cond");
    builder.CreateCondBr(condition, loop_body, loop_exit);

    builder.SetInsertPoint(loop_body);
    llvm::Value* data_length = wrapper_llvm_func->getArg(2);

    // Calculate the number of vectors in the data array
    llvm::Value* num_vectors = builder.CreateUDiv(
        data_length, builder.getInt32(vector_size), "num_vectors");
    // Calculate the index for this iteration: current_count % num_vectors
    llvm::Value* index =
        builder.CreateURem(current_count, num_vectors, "index");

    // Load input vectors using the calculated index
    std::vector<llvm::Value*> arg_vecs;
    for (int i = 0; i < arg_types.size(); ++i) {
      llvm::Value* base_ptr = wrapper_llvm_func->getArg(i + 3);
      llvm::Value* vec_ptr =
          builder.CreateGEP(arg_vec_types[i], base_ptr, index, "vec_ptr");
      llvm::LoadInst* arg_vec =
          builder.CreateLoad(arg_vec_types[i], vec_ptr, "arg_vec");
      arg_vec->setAlignment(llvm::Align(32));
      arg_vecs.push_back(arg_vec);
    }
    llvm::CallInst* result_vec = builder.CreateCall(original_func, arg_vecs);
    llvm::Value* ret_base_ptr = wrapper_llvm_func->getArg(0);
    llvm::Value* ret_vec_ptr =
        builder.CreateGEP(ret_vec_type, ret_base_ptr, index, "ret_vec_ptr");
    llvm::StoreInst* store_result =
        builder.CreateStore(result_vec, ret_vec_ptr);
    store_result->setAlignment(llvm::Align(32));

    llvm::Value* next_count =
        builder.CreateAdd(current_count, builder.getInt32(1), "next_count");
    builder.CreateStore(next_count, counter);
    builder.CreateBr(loop_header);
    builder.SetInsertPoint(loop_exit);
    builder.CreateRetVoid();

    std::string error_str;
    llvm::raw_string_ostream os(error_str);
    if (llvm::verifyFunction(*wrapper_llvm_func, &os)) {
      return llvm::make_error<llvm::StringError>(
          llvm::errc::invalid_argument,
          "Error in wrapper function IR: " + os.str());
    }
    llvm::ExitOnError exit_on_err;
    exit_on_err(jit_->addIRModule(
        llvm::orc::ThreadSafeModule(std::move(wrapper_module_owner), *tsc_)));
    auto function_sym = jit_->lookup(wrapper_function_name);
    if (!function_sym) {
      return function_sym.takeError();
    }
    return reinterpret_cast<void*>(function_sym->getValue());
  });
}

std::unique_ptr<llvm::TargetMachine> CreateHostTargetMachine() {
  initializeNativeTargets();
  const llvm::Triple triple(llvm::sys::getDefaultTargetTriple());
  llvm::StringRef cpu = llvm::sys::getHostCPUName();
  llvm::StringMap<bool> features = llvm::sys::getHostCPUFeatures();
  std::string errors = "";
  const llvm::Target* target =
      llvm::TargetRegistry::lookupTarget(triple, errors);
  LOG_IF(FATAL, !target) << "Failed to lookup target: " << errors;
  std::string feature_str;
  for (const auto& [feature, value] : features) {
    if (value) {
      if (triple.isAArch64() && feature.starts_with("sve")) {
        continue;
      }
      feature_str += "+" + feature.str() + ",";
    }
  }
  if (triple.isAArch64()) {
    // Match production XLA:CPU (xla/backends/cpu/target_machine_options.cc),
    // which caps AArch64 to NEON and disables SVE/SVE2.
    feature_str += "-sve,-sve2";
  }
  llvm::TargetOptions target_options;
  std::unique_ptr<llvm::TargetMachine> target_machine(
      target->createTargetMachine(triple, cpu, feature_str, target_options,
                                  std::nullopt, std::nullopt));
  LOG_IF(FATAL, !target_machine) << "Failed to create target machine";
  return target_machine;
}
// Creates a new LLVM function that wraps an existing function by unrolling
// calls in a sequence.
//
// This function takes an `original_func` and generates a new function with an
// identical signature. Instead of a loop, the new function's body consists of
// an explicitly unrolled sequence of `unroll_factor` calls to the original
// function. This avoids loop overhead and is suitable for small K.
//
// `vector_size`: The size of the vectors being processed.
// Returns a pointer to the newly created unrolled wrapper function.
llvm::Function* CreateKTimesWrapper(llvm::Module* module,
                                    llvm::Function* original_func,
                                    int unroll_factor, size_t vector_size) {
  CHECK_GE(unroll_factor, 1);

  llvm::LLVMContext& ctx = module->getContext();
  llvm::IRBuilder<> builder(ctx);

  llvm::FunctionType* func_type = original_func->getFunctionType();
  std::string wrapper_name =
      std::string(original_func->getName()) + "_unrolled_k_times";
  llvm::Function* wrapper_func = llvm::Function::Create(
      func_type, llvm::Function::InternalLinkage, wrapper_name, module);

  llvm::BasicBlock* entry =
      llvm::BasicBlock::Create(ctx, "entry", wrapper_func);
  builder.SetInsertPoint(entry);

  // Collect the wrapper's arguments to be used as the base for each call.
  std::vector<llvm::Value*> wrapper_args;
  for (auto& arg : wrapper_func->args()) {
    wrapper_args.push_back(&arg);
  }

  llvm::Value* last_result = nullptr;
  CHECK(!wrapper_args.empty()) << "Function has no arguments.";
  llvm::Type* scalar_type =
      llvm::cast<llvm::VectorType>(wrapper_args[0]->getType())
          ->getElementType();
  CHECK(scalar_type->isFloatingPointTy())
      << "Only floating point types are supported.";
  // Perturb the first argument by adding a small constant to
  // prevent the compiler from optimizing. The delta value is not important.
  llvm::Value* delta = llvm::ConstantFP::get(scalar_type, 0.000001);

  // Use a C++ loop to generate an unrolled sequence of LLVM instructions.
  for (int k = 0; k < unroll_factor; ++k) {
    std::vector<llvm::Value*> call_args = wrapper_args;  // Reset to base args

    // Perturb the first argument: arg0 + (k * 0.000001f)
    llvm::Value* k_fp =
        llvm::ConstantFP::get(scalar_type, static_cast<double>(k));

    llvm::Value* offset_scalar = builder.CreateFMul(k_fp, delta);
    llvm::Value* offset_vec = builder.CreateVectorSplat(
        llvm::ElementCount::getFixed(vector_size), offset_scalar);

    // Create the new argument for this specific call
    call_args[0] = builder.CreateFAdd(wrapper_args[0], offset_vec,
                                      "perturbed.arg." + std::to_string(k));

    last_result = builder.CreateCall(original_func, call_args,
                                     "call." + std::to_string(k));
  }

  // After the loop, `last_result` holds the result of the final call.
  builder.CreateRet(last_result);

  return wrapper_func;
}

llvm::Function* CreateWrapperIntArgToFp(llvm::Function* func) {
  llvm::LLVMContext& context = func->getContext();
  llvm::IRBuilder<> builder(context);
  llvm::Value* wrapped_arg = func->getArg(0);
  llvm::Type* int_arg_type = llvm::IntegerType::get(
      context, wrapped_arg->getType()->getScalarSizeInBits());
  if (auto vec_type =
          llvm::dyn_cast<llvm::VectorType>(wrapped_arg->getType())) {
    int_arg_type =
        llvm::VectorType::get(int_arg_type, vec_type->getElementCount());
  }
  llvm::Function* wrapper = llvm::Function::Create(
      llvm::FunctionType::get(func->getReturnType(), {int_arg_type}, false),
      llvm::GlobalValue::ExternalLinkage, func->getName() + "_itofp",
      func->getParent());
  wrapper->copyAttributesFrom(func);
  llvm::BasicBlock* entry_bb =
      llvm::BasicBlock::Create(context, "entry", wrapper);
  builder.SetInsertPoint(entry_bb);
  llvm::Value* float_arg =
      builder.CreateBitCast(wrapper->getArg(0), wrapped_arg->getType());
  llvm::Value* ret = builder.CreateCall(func, {float_arg});
  builder.CreateRet(ret);
  return wrapper;
}

llvm::Function* CreateWrapperFpRetToInt(llvm::Function* func) {
  llvm::LLVMContext& context = func->getContext();
  llvm::IRBuilder<> builder(context);
  llvm::Type* ret_type = func->getReturnType();
  llvm::Type* int_ret_type =
      llvm::IntegerType::get(context, ret_type->getScalarSizeInBits());
  if (auto vec_type = llvm::dyn_cast<llvm::VectorType>(ret_type)) {
    int_ret_type =
        llvm::VectorType::get(int_ret_type, vec_type->getElementCount());
  }
  llvm::Function* wrapper = llvm::Function::Create(
      llvm::FunctionType::get(int_ret_type, {func->getArg(0)->getType()},
                              false),
      llvm::GlobalValue::ExternalLinkage, func->getName() + "_fptoi",
      func->getParent());
  wrapper->copyAttributesFrom(func);
  llvm::BasicBlock* entry_bb =
      llvm::BasicBlock::Create(context, "entry", wrapper);
  builder.SetInsertPoint(entry_bb);
  llvm::Value* ret = builder.CreateCall(func, {wrapper->getArg(0)});
  ret = builder.CreateBitCast(ret, int_ret_type);
  builder.CreateRet(ret);
  return wrapper;
}
}  // namespace xla::codegen::intrinsic
