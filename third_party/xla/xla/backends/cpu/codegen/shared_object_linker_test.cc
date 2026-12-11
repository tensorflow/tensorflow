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

#include "xla/backends/cpu/codegen/shared_object_linker.h"

#if !defined(_WIN32)
#include <dlfcn.h>
#endif  // !defined(_WIN32)

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/attributes.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Object/ELF.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Object/ELFTypes.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"
#include "xla/backends/cpu/codegen/builtin_symbols.h"
#include "xla/backends/cpu/codegen/ir_compiler.h"
#include "xla/backends/cpu/codegen/kernel_api_ir_builder.h"
#include "xla/backends/cpu/target_machine_options.h"
#include "xla/service/cpu/executable.pb.h"
#include "xla/tsl/platform/env.h"

namespace xla::cpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::_;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

using ElfFile = llvm::object::ELFFile<llvm::object::ELF64LE>;

constexpr absl::string_view kX86_64 = "x86_64-unknown-linux-gnu";
constexpr absl::string_view kAArch64 = "aarch64-unknown-linux-gnu";

struct ImageInfo {
  uint16_t type = 0;
  uint16_t machine = 0;
  // Defined and undefined dynamic symbols, by name.
  absl::flat_hash_map<std::string, uint64_t> defined_symbol_sizes;
  std::vector<std::string> undefined_symbols;
  std::vector<int64_t> dynamic_tags;
  uint64_t flags = 0;
  bool has_eh_frame_hdr = false;
};

absl::StatusOr<ImageInfo> Inspect(absl::string_view image) {
  llvm::Expected<llvm::object::ELF64LEObjectFile> object =
      llvm::object::ELF64LEObjectFile::create(llvm::MemoryBufferRef(
          llvm::StringRef(image.data(), image.size()), "image"));
  if (!object) {
    return absl::InternalError(llvm::toString(object.takeError()));
  }
  const ElfFile& elf = object->getELFFile();

  ImageInfo info;
  info.type = elf.getHeader().e_type;
  info.machine = elf.getHeader().e_machine;

  llvm::Expected<ElfFile::Elf_Phdr_Range> program_headers =
      elf.program_headers();
  if (!program_headers) {
    return absl::InternalError(llvm::toString(program_headers.takeError()));
  }
  for (const ElfFile::Elf_Phdr& phdr : *program_headers) {
    if (phdr.p_type == llvm::ELF::PT_GNU_EH_FRAME) {
      info.has_eh_frame_hdr = true;
    }
  }
  llvm::Expected<ElfFile::Elf_Dyn_Range> dynamic_entries = elf.dynamicEntries();
  if (!dynamic_entries) {
    return absl::InternalError(llvm::toString(dynamic_entries.takeError()));
  }
  for (const ElfFile::Elf_Dyn& dyn : *dynamic_entries) {
    info.dynamic_tags.push_back(dyn.getTag());
    if (dyn.getTag() == llvm::ELF::DT_FLAGS) {
      info.flags = dyn.getVal();
    }
  }

  for (const llvm::object::ELFSymbolRef& symbol :
       object->getDynamicSymbolIterators()) {
    llvm::Expected<llvm::StringRef> name = symbol.getName();
    if (!name) {
      return absl::InternalError(llvm::toString(name.takeError()));
    }
    if (name->empty()) {
      continue;
    }
    llvm::Expected<uint32_t> flags = symbol.getFlags();
    if (!flags) {
      return absl::InternalError(llvm::toString(flags.takeError()));
    }
    if (*flags & llvm::object::SymbolRef::SF_Undefined) {
      info.undefined_symbols.push_back(name->str());
    } else {
      info.defined_symbol_sizes[name->str()] = symbol.getSize();
    }
  }
  return info;
}

// Whether this build can compile for `triple`. OSS builds only link the LLVM
// backend for the host's architecture, unless they cross-compile.
bool IsLlvmTargetAvailable(absl::string_view triple) {
  IrCompiler::InitializeTargets();
  std::string error;
  return llvm::TargetRegistry::lookupTarget(
             llvm::Triple(llvm::StringRef(triple)), error) != nullptr;
}

// Compiles textual LLVM IR to an ELF object for `target_triple`, as PIC with
// the small code model, or (if `pic` is false) with the JIT relocation and code
// models (see `IrCompiler::InferTargetMachine`).
absl::StatusOr<ObjFileProto> CompileIrToObject(absl::string_view llvm_ir,
                                               absl::string_view target_triple,
                                               bool pic = true,
                                               bool msan = false) {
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

constexpr absl::string_view kKernelIr = R"(
  define void @kernel() {
    ret void
  }
)";

class SharedObjectLinkerTest
    : public ::testing::TestWithParam<absl::string_view> {
 protected:
  void SetUp() override {
    if (!IsLlvmTargetAvailable(GetParam())) {
      GTEST_SKIP() << "This build can't compile for " << GetParam();
    }
  }

  // Compiles each IR module to its own object file and links them.
  absl::StatusOr<SharedObjectProto> CompileAndLink(
      absl::Span<const absl::string_view> irs,
      absl::Span<const std::string> exported_symbols) {
    std::vector<ObjFileProto> objects;
    for (absl::string_view ir : irs) {
      ABSL_ASSIGN_OR_RETURN(objects.emplace_back(),
                       CompileIrToObject(ir, GetParam()));
    }
    return LinkSharedObject(objects, exported_symbols, GetParam(),
                            /*allow_msan_symbols=*/false);
  }
};

TEST_P(SharedObjectLinkerTest, ProducesSelfContainedSharedObject) {
  constexpr absl::string_view kIr = R"(
    declare float @expf(float)
    declare ptr @memcpy(ptr, ptr, i64)

    @global = internal global i32 42

    define float @kernel(float %x, ptr %dst, ptr %src) {
      call ptr @memcpy(ptr %dst, ptr %src, i64 100)
      %g = load i32, ptr @global
      %gf = sitofp i32 %g to float
      %y = fadd float %x, %gf
      %e = call float @expf(float %y)
      ret float %e
    }
  )";
  ASSERT_OK_AND_ASSIGN(SharedObjectProto so, CompileAndLink({kIr}, {"kernel"}));

  EXPECT_THAT(so.imports(), ElementsAre("expf", "memcpy"));

  ASSERT_OK_AND_ASSIGN(ImageInfo info, Inspect(so.contents()));
  EXPECT_EQ(info.type, llvm::ELF::ET_DYN);
  EXPECT_EQ(info.machine, GetParam() == kX86_64 ? llvm::ELF::EM_X86_64
                                                : llvm::ELF::EM_AARCH64);
  EXPECT_THAT(info.defined_symbol_sizes,
              Contains(Pair(kImportTableSymbol, 2 * sizeof(void*))));
  EXPECT_THAT(info.undefined_symbols, IsEmpty());
  EXPECT_THAT(info.dynamic_tags, Not(Contains(llvm::ELF::DT_NEEDED)));
  EXPECT_THAT(info.dynamic_tags, Not(Contains(llvm::ELF::DT_SONAME)));
  EXPECT_THAT(info.dynamic_tags, Not(Contains(llvm::ELF::DT_TEXTREL)));
  EXPECT_EQ(info.flags & llvm::ELF::DF_TEXTREL, 0);
  EXPECT_NE(info.flags & llvm::ELF::DF_BIND_NOW, 0);
  EXPECT_TRUE(info.has_eh_frame_hdr);
}

TEST_P(SharedObjectLinkerTest, ExportsOnlyRequestedSymbolsAndImportTable) {
  constexpr absl::string_view kKernelsIr = R"(
    declare float @helper(float)

    define float @kernel_a(float %x) {
      %r = call float @helper(float %x)
      ret float %r
    }
    define float @kernel_b(float %x) {
      ret float %x
    }
  )";
  constexpr absl::string_view kHelperIr = R"(
    define float @helper(float %x) {
      ret float %x
    }
  )";
  ASSERT_OK_AND_ASSIGN(
      SharedObjectProto so,
      CompileAndLink({kKernelsIr, kHelperIr}, {"kernel_a", "kernel_b"}));

  // `helper` resolves to the other object, so it's neither imported nor
  // exported.
  EXPECT_THAT(so.imports(), IsEmpty());
  ASSERT_OK_AND_ASSIGN(ImageInfo info, Inspect(so.contents()));
  EXPECT_THAT(info.defined_symbol_sizes,
              UnorderedElementsAre(Pair("kernel_a", _), Pair("kernel_b", _),
                                   Pair(kImportTableSymbol, sizeof(void*))));
}

TEST_P(SharedObjectLinkerTest, NoObjectFilesGivesImageWithOnlyImportTable) {
  ASSERT_OK_AND_ASSIGN(
      SharedObjectProto so,
      LinkSharedObject({}, {}, GetParam(), /*allow_msan_symbols=*/false));

  EXPECT_THAT(so.imports(), IsEmpty());
  ASSERT_OK_AND_ASSIGN(ImageInfo info, Inspect(so.contents()));
  EXPECT_EQ(info.type, llvm::ELF::ET_DYN);
  EXPECT_THAT(info.defined_symbol_sizes,
              UnorderedElementsAre(Pair(kImportTableSymbol, sizeof(void*))));
}

TEST_P(SharedObjectLinkerTest, UnknownImportIsCompileError) {
  constexpr absl::string_view kIr = R"(
    declare void @not_a_builtin()
    define void @kernel() {
      call void @not_a_builtin()
      ret void
    }
  )";
  EXPECT_THAT(
      CompileAndLink({kIr}, {"kernel"}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("not_a_builtin")));
}

TEST_P(SharedObjectLinkerTest, AllowsMsanSymbolsOnlyWhenEnabled) {
  constexpr absl::string_view kIr = R"(
    declare void @__msan_warning_noreturn()
    define void @kernel() {
      call void @__msan_warning_noreturn()
      ret void
    }
  )";
  ASSERT_OK_AND_ASSIGN(ObjFileProto object, CompileIrToObject(kIr, GetParam()));
  EXPECT_THAT(LinkSharedObject({object}, {"kernel"}, GetParam(),
                               /*allow_msan_symbols=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("__msan_warning_noreturn")));
  ASSERT_OK_AND_ASSIGN(SharedObjectProto so,
                       LinkSharedObject({object}, {"kernel"}, GetParam(),
                                        /*allow_msan_symbols=*/true));
  EXPECT_THAT(so.imports(), IsEmpty());
  ASSERT_OK_AND_ASSIGN(ImageInfo info, Inspect(so.contents()));
  EXPECT_THAT(info.undefined_symbols, ElementsAre("__msan_warning_noreturn"));
}

TEST_P(SharedObjectLinkerTest, MissingExportedSymbolIsError) {
  EXPECT_THAT(
      CompileAndLink({kKernelIr}, {"kernel", "missing"}),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("missing")));
}

TEST_P(SharedObjectLinkerTest, Links32Objects) {
  std::vector<ObjFileProto> objects;
  std::vector<std::string> kernels;
  for (int i = 0; i < 32; ++i) {
    kernels.push_back(absl::StrCat("kernel_", i));
    std::string ir = absl::StrFormat(R"(
      declare float @expf(float)
      define float @%s(float %%x) {
        %%e = call float @expf(float %%x)
        ret float %%e
      }
    )",
                                     kernels.back());
    ASSERT_OK_AND_ASSIGN(objects.emplace_back(),
                         CompileIrToObject(ir, GetParam()));
  }
  ASSERT_OK_AND_ASSIGN(SharedObjectProto so,
                       LinkSharedObject(objects, kernels, GetParam(),
                                        /*allow_msan_symbols=*/false));

  EXPECT_THAT(so.imports(), ElementsAre("expf"));
  ASSERT_OK_AND_ASSIGN(ImageInfo info, Inspect(so.contents()));
  for (const std::string& kernel : kernels) {
    EXPECT_TRUE(info.defined_symbol_sizes.contains(kernel)) << kernel;
  }
}

TEST_P(SharedObjectLinkerTest, DuplicateSymbolIsError) {
  EXPECT_THAT(CompileAndLink({kKernelIr, kKernelIr}, {"kernel"}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("duplicate symbol")));
}

TEST_P(SharedObjectLinkerTest, NonRelocatableObjectIsError) {
  ASSERT_OK_AND_ASSIGN(
      SharedObjectProto so,
      LinkSharedObject({}, {}, GetParam(), /*allow_msan_symbols=*/false));
  ObjFileProto shared_object;
  shared_object.set_name("shared.so");
  shared_object.set_contents(so.contents());
  EXPECT_THAT(LinkSharedObject({shared_object}, {}, GetParam(),
                               /*allow_msan_symbols=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("not a relocatable ELF object")));
}

INSTANTIATE_TEST_SUITE_P(Targets, SharedObjectLinkerTest,
                         ::testing::Values(kX86_64, kAArch64),
                         [](const auto& info) {
                           return info.param == kX86_64 ? "x86_64" : "aarch64";
                         });

// Only on x86_64, since for this IR the aarch64 JIT target machine already
// emits PC-relative references, which link fine.
TEST(SharedObjectLinkerX86Test, NonPicInputIsError) {
  if (!IsLlvmTargetAvailable(kX86_64)) {
    GTEST_SKIP() << "This build can't compile for " << kX86_64;
  }
  constexpr absl::string_view kIr = R"(
    @global = global i32 42
    define i32 @kernel() {
      %g = load i32, ptr @global
      ret i32 %g
    }
  )";
  ASSERT_OK_AND_ASSIGN(ObjFileProto object,
                       CompileIrToObject(kIr, kX86_64, /*pic=*/false));
  EXPECT_THAT(LinkSharedObject({object}, {"kernel"}, kX86_64,
                               /*allow_msan_symbols=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("xla_cpu_aot_emit_shared_object")));
}

TEST(SharedObjectLinkerErrorTest, InvalidObjectFileIsError) {
  ObjFileProto invalid_object;
  invalid_object.set_name("corrupt.o");
  invalid_object.set_contents("not an elf object");
  EXPECT_THAT(LinkSharedObject({invalid_object}, {}, kX86_64,
                               /*allow_msan_symbols=*/false),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("Failed to parse object file corrupt.o")));
}

TEST(SharedObjectLinkerErrorTest, UnsupportedTargetIsError) {
  EXPECT_THAT(LinkSharedObject({}, {}, "riscv64-unknown-linux-gnu",
                               /*allow_msan_symbols=*/false),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("riscv64")));
  EXPECT_THAT(LinkSharedObject({}, {}, "x86_64-apple-darwin",
                               /*allow_msan_symbols=*/false),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("darwin")));
  EXPECT_THAT(LinkSharedObject({}, {}, "x86_64-unknown-linux-gnux32",
                               /*allow_msan_symbols=*/false),
              StatusIs(absl::StatusCode::kUnimplemented, HasSubstr("gnux32")));
}

#if !defined(_WIN32)
float FakeExpf(float) { return 42.0f; }
float FakeSinf(float) { return 100.0f; }

using UnaryFloatFn = float (*)(float);

ABSL_ATTRIBUTE_NO_SANITIZE_CFI float CallUnaryFloatFn(UnaryFloatFn fn,
                                                      float x) {
  return fn(x);
}

class SharedObjectLinkerHostTest : public ::testing::Test {
 protected:
  void SetUp() override {
    triple_ = llvm::sys::getProcessTriple();
    llvm::Triple host(triple_);
    if (!host.isOSBinFormatELF() || host.isX32() ||
        (host.getArch() != llvm::Triple::x86_64 &&
         host.getArch() != llvm::Triple::aarch64)) {
      GTEST_SKIP() << "Shared objects are not supported on " << triple_;
    }
  }

  std::string triple_;
};

// Loads the image the way the runtime will (dlopen + fill the import table),
// so we know the trampolines actually reach the builtins.
TEST_F(SharedObjectLinkerHostTest, ImportsResolveThroughTable) {
  constexpr absl::string_view kIr = R"(
    declare float @sinf(float)
    declare float @expf(float)
    define float @call_sinf(float %x) {
      %s = call float @sinf(float %x)
      ret float %s
    }
    define float @call_expf(float %x) {
      %e = call float @expf(float %x)
      ret float %e
    }
  )";
  ASSERT_OK_AND_ASSIGN(ObjFileProto object, CompileIrToObject(kIr, triple_));
  ASSERT_OK_AND_ASSIGN(
      SharedObjectProto so,
      LinkSharedObject({object}, {"call_expf", "call_sinf"}, triple_,
                       /*allow_msan_symbols=*/false));
  ASSERT_THAT(so.imports(), ElementsAre("expf", "sinf"));

  std::string path = absl::StrCat(::testing::TempDir(), "/imports.so");
  ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), path, so.contents()));
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  ASSERT_NE(handle, nullptr) << dlerror();
  absl::Cleanup close_handle = [&] { EXPECT_EQ(dlclose(handle), 0); };

  auto* table = static_cast<void**>(
      dlsym(handle, std::string(kImportTableSymbol).c_str()));
  ASSERT_NE(table, nullptr);
  auto call_expf = reinterpret_cast<UnaryFloatFn>(dlsym(handle, "call_expf"));
  ASSERT_NE(call_expf, nullptr);
  auto call_sinf = reinterpret_cast<UnaryFloatFn>(dlsym(handle, "call_sinf"));
  ASSERT_NE(call_sinf, nullptr);

  table[0] = reinterpret_cast<void*>(&FakeExpf);
  table[1] = reinterpret_cast<void*>(&FakeSinf);
  EXPECT_EQ(CallUnaryFloatFn(call_expf, 1.5f), 42.0f);
  EXPECT_EQ(CallUnaryFloatFn(call_sinf, 1.5f), 100.0f);

  table[0] = FindBuiltinSymbol(so.imports(0));
  table[1] = FindBuiltinSymbol(so.imports(1));
  ASSERT_NE(table[0], nullptr);
  ASSERT_NE(table[1], nullptr);
  EXPECT_EQ(CallUnaryFloatFn(call_expf, 1.5f),
            CallUnaryFloatFn(reinterpret_cast<UnaryFloatFn>(table[0]), 1.5f));
  EXPECT_EQ(CallUnaryFloatFn(call_sinf, 1.5f),
            CallUnaryFloatFn(reinterpret_cast<UnaryFloatFn>(table[1]), 1.5f));
}

TEST_F(SharedObjectLinkerHostTest, MsanInstrumentedObjectLinksAndLoads) {
  constexpr absl::string_view kIr = R"(
    define noundef float @kernel(float noundef %x) {
      %y = fadd float %x, 1.0
      ret float %y
    }
  )";
  ASSERT_OK_AND_ASSIGN(
      ObjFileProto object,
      CompileIrToObject(kIr, triple_, /*pic=*/true, /*msan=*/true));
  ASSERT_OK_AND_ASSIGN(SharedObjectProto so,
                       LinkSharedObject({object}, {"kernel"}, triple_,
                                        /*allow_msan_symbols=*/true));
  EXPECT_THAT(so.imports(), Not(Contains(HasSubstr("__msan_"))));
  ASSERT_OK_AND_ASSIGN(ImageInfo info, Inspect(so.contents()));
  EXPECT_THAT(info.undefined_symbols, Contains(HasSubstr("__msan_")));

  if (IrCompiler::HostMsanEnabled()) {
    std::string path = absl::StrCat(::testing::TempDir(), "/msan.so");
    ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), path, so.contents()));
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    ASSERT_NE(handle, nullptr) << dlerror();
    absl::Cleanup close_handle = [&] { EXPECT_EQ(dlclose(handle), 0); };

    auto* slot = static_cast<void**>(
        dlsym(handle, std::string(kImportTableSymbol).c_str()));
    ASSERT_NE(slot, nullptr);
    for (const std::string& import : so.imports()) {
      *slot = FindBuiltinSymbol(import);
      ASSERT_NE(*slot++, nullptr) << import;
    }

    auto fn = reinterpret_cast<UnaryFloatFn>(dlsym(handle, "kernel"));
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(CallUnaryFloatFn(fn, 3.5f), 4.5f);
  }
}
#endif  // !defined(_WIN32)

}  // namespace
}  // namespace xla::cpu
