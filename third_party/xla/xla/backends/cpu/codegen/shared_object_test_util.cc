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

#include "xla/backends/cpu/codegen/shared_object_test_util.h"

#include <memory>
#include <optional>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/cpu/codegen/ir_compiler.h"
#include "xla/backends/cpu/codegen/kernel_api_ir_builder.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/service/cpu/executable.pb.h"

namespace xla::cpu {

absl::StatusOr<ObjFileProto> CompileIrToObject(absl::string_view llvm_ir,
                                               absl::string_view target_triple,
                                               bool pic, bool msan) {
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<llvm::TargetMachine> target_machine,
      IrCompiler::InferTargetMachine(
          llvm::TargetOptions(), llvm::CodeGenOptLevel::Default,
          TargetMachineOptions(target_triple, "", ""), /*msan_enabled=*/msan,
          /*reloc_model=*/
          pic ? std::optional(llvm::Reloc::PIC_) : std::nullopt,
          /*code_model=*/
          pic ? std::optional(llvm::CodeModel::Small) : std::nullopt));

  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  std::unique_ptr<llvm::Module> module = llvm::parseAssemblyString(
      llvm::StringRef(llvm_ir.data(), llvm_ir.size()), diagnostic, context);
  if (module == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Failed to parse LLVM IR: ", diagnostic.getMessage().str()));
  }
  module->setTargetTriple(llvm::Triple(llvm::StringRef(target_triple)));
  module->setDataLayout(target_machine->createDataLayout());
  if (pic) {
    module->setPICLevel(llvm::PICLevel::SmallPIC);
  }

  ObjFileProto proto;
  proto.set_name("test_object");
  if (msan) {
    SetModuleMemoryRegionName(*module, "test_object");
    IrCompiler::Options options;
    options.target_machine_options =
        TargetMachineOptions(target_triple, "", "");
    options.msan_enabled = true;
    options.reloc_model = pic ? std::optional(llvm::Reloc::PIC_) : std::nullopt;
    options.code_model =
        pic ? std::optional(llvm::CodeModel::Small) : std::nullopt;
    std::unique_ptr<IrCompiler> compiler =
        IrCompiler::Create(llvm::TargetOptions(), std::move(options), {});
    llvm::Expected<std::unique_ptr<llvm::MemoryBuffer>> obj =
        (*compiler)(*module);
    if (!obj) {
      return absl::InternalError(llvm::toString(obj.takeError()));
    }
    proto.set_contents((*obj)->getBufferStart(), (*obj)->getBufferSize());
    return proto;
  }

  llvm::SmallVector<char, 0> object;
  llvm::raw_svector_ostream os(object);
  llvm::legacy::PassManager pass_manager;
  if (target_machine->addPassesToEmitFile(pass_manager, os, nullptr,
                                          llvm::CodeGenFileType::ObjectFile)) {
    return absl::InternalError(
        absl::StrCat("Target ", target_triple, " can't emit object files"));
  }
  pass_manager.run(*module);

  proto.set_contents(object.data(), object.size());
  return proto;
}

}  // namespace xla::cpu
