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

#include "xla/backends/cpu/runtime/shared_object_function_library.h"

#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <unistd.h>

#include <cstring>
#include <memory>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/attributes.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "llvm/TargetParser/Host.h"
#include "xla/backends/cpu/codegen/builtin_symbols.h"
#include "xla/backends/cpu/codegen/shared_object_linker.h"
#include "xla/backends/cpu/codegen/shared_object_test_util.h"
#include "xla/backends/cpu/runtime/function_library.h"
#include "xla/backends/cpu/runtime/kernel_c_api.h"
#include "xla/service/cpu/executable.pb.h"

namespace xla::cpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Not;

// A kernel that computes `args[1][0] = tanhf(args[0][0]) + offset`, so it
// calls the builtin `tanhf` through the import table.
std::string TanhKernelIr(absl::string_view name, float offset) {
  return absl::StrCat(R"(
    declare float @tanhf(float)

    define ptr @)",
                      name, R"((ptr %frame) {
      %args_gep = getelementptr inbounds i8, ptr %frame, i64 24
      %args = load ptr, ptr %args_gep
      %in = load ptr, ptr %args
      %out_gep = getelementptr inbounds i8, ptr %args, i64 16
      %out = load ptr, ptr %out_gep
      %x = load float, ptr %in
      %tanh = call float @tanhf(float %x)
      %y = fadd float %tanh, )",
                      absl::StrFormat("%.1f", offset), R"(
      store float %y, ptr %out
      ret ptr null
    }
  )");
}

// The kernels must call the builtin `tanhf` rather than e.g. glibc's.
ABSL_ATTRIBUTE_NO_SANITIZE_CFI float BuiltinTanhf(float x) {
  auto* tanhf = reinterpret_cast<float (*)(float)>(FindBuiltinSymbol("tanhf"));
  CHECK(tanhf != nullptr);
  return tanhf(x);
}

SharedObjectProto LinkKernel(absl::string_view ir, absl::string_view name) {
  std::string triple = llvm::sys::getProcessTriple();
  absl::StatusOr<ObjFileProto> object = CompileIrToObject(ir, triple);
  CHECK_OK(object);
  absl::StatusOr<SharedObjectProto> shared_object = LinkSharedObject(
      {*object}, {std::string(name)}, triple, /*allow_msan_symbols=*/false);
  CHECK_OK(shared_object);
  return *std::move(shared_object);
}

SharedObjectProto LinkTanhKernel(absl::string_view name, float offset) {
  return LinkKernel(TanhKernelIr(name, offset), name);
}

absl::StatusOr<std::unique_ptr<SharedObjectFunctionLibrary>> LoadKernel(
    const SharedObjectProto& shared_object, absl::string_view name) {
  return SharedObjectFunctionLibrary::Load(
      shared_object.contents(), shared_object.imports(),
      {FunctionLibrary::Sym<FunctionLibrary::Kernel>(name)});
}

ABSL_ATTRIBUTE_NO_SANITIZE_CFI float CallKernel(FunctionLibrary& library,
                                                absl::string_view name,
                                                float x) {
  absl::StatusOr<FunctionLibrary::Kernel*> kernel =
      library.ResolveFunction<FunctionLibrary::Kernel>(name);
  CHECK_OK(kernel);

  float y = 0.0f;
  XLA_CPU_NumWorkGroups num_workgroups = {1, 1, 1};
  XLA_CPU_WorkGroupId workgroup_id = {0, 0, 0};
  XLA_CPU_KernelArg args[] = {{&x, sizeof(x)}, {&y, sizeof(y)}};
  XLA_CPU_KernelCallFrame call_frame = {&num_workgroups, &workgroup_id, 2,
                                        args};
  CHECK_EQ((*kernel)(&call_frame), nullptr);
  return y;
}

TEST(SharedObjectFunctionLibraryTest, LoadsAndResolvesKernel) {
  SharedObjectProto shared_object = LinkTanhKernel("kernel", 0.0f);
  EXPECT_THAT(shared_object.imports(), ElementsAre("tanhf"));

  ASSERT_OK_AND_ASSIGN(auto library, LoadKernel(shared_object, "kernel"));
  EXPECT_EQ(CallKernel(*library, "kernel", 0.5f), BuiltinTanhf(0.5f));
}

TEST(SharedObjectFunctionLibraryTest,
     TwoSharedObjectsSameKernelNameAreIndependent) {
  ASSERT_OK_AND_ASSIGN(auto library0,
                       LoadKernel(LinkTanhKernel("kernel", 0.0f), "kernel"));
  ASSERT_OK_AND_ASSIGN(auto library1,
                       LoadKernel(LinkTanhKernel("kernel", 100.0f), "kernel"));

  EXPECT_EQ(CallKernel(*library0, "kernel", 0.5f), BuiltinTanhf(0.5f));
  EXPECT_EQ(CallKernel(*library1, "kernel", 0.5f), BuiltinTanhf(0.5f) + 100.0f);
}

TEST(SharedObjectFunctionLibraryTest, UnloadThenReloadDifferentSharedObject) {
  ASSERT_OK_AND_ASSIGN(auto library,
                       LoadKernel(LinkTanhKernel("kernel", 0.0f), "kernel"));
  EXPECT_EQ(CallKernel(*library, "kernel", 0.5f), BuiltinTanhf(0.5f));
  ASSERT_OK_AND_ASSIGN(
      FunctionLibrary::Kernel * kernel,
      library->ResolveFunction<FunctionLibrary::Kernel>("kernel"));
  Dl_info info{};
  ASSERT_NE(dladdr(reinterpret_cast<const void*>(kernel), &info), 0);
  ASSERT_NE(info.dli_fname, nullptr);
  std::string fd_path = info.dli_fname;
  int fd = open(fd_path.c_str(), O_RDONLY);
  ASSERT_GE(fd, 0);
  int seals = fcntl(fd, F_GET_SEALS);
  close(fd);
  constexpr int kExpectedSeals =
      F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_WRITE | F_SEAL_SEAL;
  EXPECT_EQ(seals & kExpectedSeals, kExpectedSeals);
  library.reset();
  EXPECT_EQ(dladdr(reinterpret_cast<const void*>(kernel), &info), 0);
  EXPECT_NE(access(fd_path.c_str(), F_OK), 0);

  // The new shared object may get the same fd (and so the same /proc path) as
  // the unloaded one, but the loader must not hand us the old one.
  ASSERT_OK_AND_ASSIGN(library,
                       LoadKernel(LinkTanhKernel("kernel", 100.0f), "kernel"));
  EXPECT_EQ(CallKernel(*library, "kernel", 0.5f), BuiltinTanhf(0.5f) + 100.0f);
}

TEST(SharedObjectFunctionLibraryTest, MissingSymbolIsError) {
  SharedObjectProto shared_object = LinkTanhKernel("kernel", 0.0f);
  EXPECT_THAT(
      LoadKernel(shared_object, "missing"),
      StatusIs(absl::StatusCode::kNotFound,
               AllOf(HasSubstr("missing"), Not(HasSubstr("unknown error")))));
}

TEST(SharedObjectFunctionLibraryTest, ResolveUnknownSymbolIsError) {
  ASSERT_OK_AND_ASSIGN(auto library,
                       LoadKernel(LinkTanhKernel("kernel", 0.0f), "kernel"));
  EXPECT_THAT(library->ResolveFunction<FunctionLibrary::Kernel>("missing"),
              StatusIs(absl::StatusCode::kNotFound, HasSubstr("missing")));
}

TEST(SharedObjectFunctionLibraryTest, ResolveWithWrongTypeIsError) {
  ASSERT_OK_AND_ASSIGN(auto library,
                       LoadKernel(LinkTanhKernel("kernel", 0.0f), "kernel"));
  EXPECT_THAT(library->ResolveFunction<FunctionLibrary::Comparator>("kernel"),
              StatusIs(absl::StatusCode::kInternal));
}

TEST(SharedObjectFunctionLibraryTest, CorruptSharedObjectIsError) {
  SharedObjectProto shared_object = LinkTanhKernel("kernel", 0.0f);

  SharedObjectProto garbage = shared_object;
  garbage.set_contents("not an ELF shared object");
  EXPECT_THAT(LoadKernel(garbage, "kernel"),
              StatusIs(absl::StatusCode::kInvalidArgument));

  SharedObjectProto truncated = shared_object;
  truncated.mutable_contents()->resize(truncated.contents().size() / 2);
  EXPECT_THAT(LoadKernel(truncated, "kernel"),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // The loader doesn't need section headers, so without them only the
  // truncated segments give the truncation away.
  SharedObjectProto only_headers = shared_object;
  std::string& contents = *only_headers.mutable_contents();
  Elf64_Ehdr ehdr;
  memcpy(&ehdr, contents.data(), sizeof(ehdr));
  ehdr.e_shoff = 0;
  ehdr.e_shnum = 0;
  ehdr.e_shstrndx = 0;
  memcpy(contents.data(), &ehdr, sizeof(ehdr));
  contents.resize(ehdr.e_phoff + ehdr.e_phnum * sizeof(Elf64_Phdr));
  EXPECT_THAT(
      LoadKernel(only_headers, "kernel"),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("segment")));
}

TEST(SharedObjectFunctionLibraryTest, MissingImportTableIsError) {
  SharedObjectProto shared_object = LinkTanhKernel("kernel", 0.0f);
  ASSERT_GT(
      absl::StrReplaceAll({{"xla_cpu_import_table", "xla_cpu_other_symbol"}},
                          shared_object.mutable_contents()),
      0);
  EXPECT_THAT(LoadKernel(shared_object, "kernel"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("doesn't export xla_cpu_import_table")));
}

TEST(SharedObjectFunctionLibraryTest, UnknownImportFailsAtLoad) {
  SharedObjectProto shared_object = LinkTanhKernel("kernel", 0.0f);
  shared_object.set_imports(0, "xla_not_a_builtin");
  EXPECT_THAT(LoadKernel(shared_object, "kernel"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("xla_not_a_builtin")));
}

TEST(SharedObjectFunctionLibraryTest, MoreImportsThanSlotsIsError) {
  SharedObjectProto shared_object = LinkTanhKernel("kernel", 0.0f);
  shared_object.add_imports("expf");
  EXPECT_THAT(LoadKernel(shared_object, "kernel"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("xla_cpu_import_table")));
}

TEST(SharedObjectFunctionLibraryTest, FewerImportsThanSlotsIsError) {
  SharedObjectProto shared_object = LinkKernel(R"(
    declare float @tanhf(float)
    declare float @expf(float)

    define ptr @kernel(ptr %frame) {
      %tanh = call float @tanhf(float 0.5)
      %exp = call float @expf(float %tanh)
      ret ptr null
    }
  )",
                                               "kernel");
  ASSERT_THAT(shared_object.imports(), ElementsAre("expf", "tanhf"));

  shared_object.mutable_imports()->RemoveLast();
  EXPECT_THAT(LoadKernel(shared_object, "kernel"),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("xla_cpu_import_table")));
}

}  // namespace
}  // namespace xla::cpu
