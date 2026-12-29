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

#include "xla/hlo/translate/hlo_to_mhlo/hlo_module_importer.h"

#include <memory>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/service/llvm_ir/llvm_util.h"

namespace xla {
namespace {

using ::mlir::func::CallOp;
using ::mlir::func::FuncOp;

TEST(HloModuleImporterTest,
     NonEntryMainCalleeWithDifferentArityDoesNotDisplaceEntry) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main_callee_different_arity

main {
  %x = f32[4] parameter(0)
  ROOT %y = f32[4] negate(%x)
}

ENTRY entry {
  %p0 = f32[4] parameter(0)
  %p1 = f32[4] parameter(1)
  %c = f32[4] call(%p0), to_apply=main
  ROOT %out = f32[4] add(%c, %p1)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kHlo));
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
      llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&context));

  ASSERT_OK(HloModuleImporter(*mlir_module, /*import_all_computation=*/true,
                              /*flatten_computation_args_result=*/true,
                              /*emit_stablehlo=*/true)
                .Import(*hlo_module));
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*mlir_module)));

  FuncOp main_func = mlir_module->lookupSymbol<FuncOp>("main");
  ASSERT_TRUE(main_func);
  EXPECT_TRUE(main_func.isPublic());
  EXPECT_EQ(main_func.getNumArguments(), 2);
  EXPECT_FALSE(main_func.getOps<mlir::stablehlo::AddOp>().empty());

  std::vector<CallOp> calls;
  main_func.walk([&](CallOp call) { calls.push_back(call); });
  ASSERT_EQ(calls.size(), 1);
  EXPECT_EQ(calls[0].getCallee(), "main_0");

  FuncOp callee_func = mlir_module->lookupSymbol<FuncOp>(calls[0].getCallee());
  ASSERT_TRUE(callee_func);
  EXPECT_TRUE(callee_func.isPrivate());
  EXPECT_EQ(callee_func.getNumArguments(), 1);
  EXPECT_FALSE(callee_func.getOps<mlir::stablehlo::NegOp>().empty());
}

TEST(HloModuleImporterTest, NonEntryMainCalleeWithSameArityDoesNotHijackEntry) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main_callee_same_arity

main {
  %x = f32[4] parameter(0)
  ROOT %y = f32[4] negate(%x)
}

ENTRY entry {
  %p0 = f32[4] parameter(0)
  %c = f32[4] call(%p0), to_apply=main
  ROOT %out = f32[4] add(%c, %p0)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kHlo));
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
      llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&context));

  ASSERT_OK(HloModuleImporter(*mlir_module, /*import_all_computation=*/true,
                              /*flatten_computation_args_result=*/true,
                              /*emit_stablehlo=*/true)
                .Import(*hlo_module));
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*mlir_module)));

  FuncOp main_func = mlir_module->lookupSymbol<FuncOp>("main");
  ASSERT_TRUE(main_func);
  EXPECT_TRUE(main_func.isPublic());
  EXPECT_FALSE(main_func.getOps<mlir::stablehlo::AddOp>().empty());
  EXPECT_TRUE(main_func.getOps<mlir::stablehlo::NegOp>().empty());

  std::vector<CallOp> calls;
  main_func.walk([&](CallOp call) { calls.push_back(call); });
  ASSERT_EQ(calls.size(), 1);
  EXPECT_EQ(calls[0].getCallee(), "main_0");

  FuncOp callee_func = mlir_module->lookupSymbol<FuncOp>(calls[0].getCallee());
  ASSERT_TRUE(callee_func);
  EXPECT_TRUE(callee_func.isPrivate());
  EXPECT_FALSE(callee_func.getOps<mlir::stablehlo::NegOp>().empty());
}

TEST(HloModuleImporterTest, NonEntryMainAndMain0CalleesGetUniqueSymbols) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main_and_main0_callees

main {
  %x = f32[4] parameter(0)
  ROOT %y = f32[4] negate(%x)
}

main_0 {
  %x = f32[4] parameter(0)
  ROOT %y = f32[4] abs(%x)
}

ENTRY entry {
  %p0 = f32[4] parameter(0)
  %c0 = f32[4] call(%p0), to_apply=main
  %c1 = f32[4] call(%p0), to_apply=main_0
  ROOT %out = f32[4] add(%c0, %c1)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kHlo));
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
      llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&context));

  ASSERT_OK(HloModuleImporter(*mlir_module, /*import_all_computation=*/true,
                              /*flatten_computation_args_result=*/true,
                              /*emit_stablehlo=*/true)
                .Import(*hlo_module));
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*mlir_module)));

  FuncOp main_func = mlir_module->lookupSymbol<FuncOp>("main");
  ASSERT_TRUE(main_func);
  EXPECT_TRUE(main_func.isPublic());

  std::vector<CallOp> calls;
  main_func.walk([&](CallOp call) { calls.push_back(call); });
  ASSERT_EQ(calls.size(), 2);
  EXPECT_NE(calls[0].getCallee(), "main");
  EXPECT_NE(calls[1].getCallee(), "main");
  EXPECT_NE(calls[0].getCallee(), calls[1].getCallee());

  FuncOp first_callee = mlir_module->lookupSymbol<FuncOp>(calls[0].getCallee());
  FuncOp second_callee =
      mlir_module->lookupSymbol<FuncOp>(calls[1].getCallee());
  ASSERT_TRUE(first_callee);
  ASSERT_TRUE(second_callee);
  EXPECT_TRUE(first_callee.isPrivate());
  EXPECT_TRUE(second_callee.isPrivate());
  EXPECT_FALSE(first_callee.getOps<mlir::stablehlo::NegOp>().empty());
  EXPECT_FALSE(second_callee.getOps<mlir::stablehlo::AbsOp>().empty());
}

TEST(HloModuleImporterTest, NonEntryMain0BeforeMainCalleesGetUniqueSymbols) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule main0_before_main_callees

main_0 {
  %x = f32[4] parameter(0)
  ROOT %y = f32[4] abs(%x)
}

main {
  %x = f32[4] parameter(0)
  ROOT %y = f32[4] negate(%x)
}

ENTRY entry {
  %p0 = f32[4] parameter(0)
  %c0 = f32[4] call(%p0), to_apply=main_0
  %c1 = f32[4] call(%p0), to_apply=main
  ROOT %out = f32[4] add(%c0, %c1)
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kHlo));
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
      llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&context));

  ASSERT_OK(HloModuleImporter(*mlir_module, /*import_all_computation=*/true,
                              /*flatten_computation_args_result=*/true,
                              /*emit_stablehlo=*/true)
                .Import(*hlo_module));
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*mlir_module)));

  FuncOp main_func = mlir_module->lookupSymbol<FuncOp>("main");
  ASSERT_TRUE(main_func);
  EXPECT_TRUE(main_func.isPublic());

  std::vector<CallOp> calls;
  main_func.walk([&](CallOp call) { calls.push_back(call); });
  ASSERT_EQ(calls.size(), 2);
  EXPECT_NE(calls[0].getCallee(), "main");
  EXPECT_NE(calls[1].getCallee(), "main");
  EXPECT_NE(calls[0].getCallee(), calls[1].getCallee());

  FuncOp first_callee = mlir_module->lookupSymbol<FuncOp>(calls[0].getCallee());
  FuncOp second_callee =
      mlir_module->lookupSymbol<FuncOp>(calls[1].getCallee());
  ASSERT_TRUE(first_callee);
  ASSERT_TRUE(second_callee);
  EXPECT_TRUE(first_callee.isPrivate());
  EXPECT_TRUE(second_callee.isPrivate());
  EXPECT_FALSE(first_callee.getOps<mlir::stablehlo::AbsOp>().empty());
  EXPECT_FALSE(second_callee.getOps<mlir::stablehlo::NegOp>().empty());
}

TEST(HloModuleImporterTest, CompositeWithDecompositionNamedMain) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule composite_decomp_named_main

main {
  %x = f32[4] parameter(0)
  ROOT %y = f32[4] negate(%x)
}

ENTRY entry {
  %p0 = f32[4] parameter(0)
  ROOT %comp = f32[4] call(%p0), to_apply=main, is_composite=true,
    frontend_attributes={composite.attributes="{}", composite.name="my.comp", composite.version="1"}
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kHlo));
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
      llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&context));

  ASSERT_OK(HloModuleImporter(*mlir_module, /*import_all_computation=*/true,
                              /*flatten_computation_args_result=*/false,
                              /*emit_stablehlo=*/true)
                .Import(*hlo_module));
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*mlir_module)));

  FuncOp main_func = mlir_module->lookupSymbol<FuncOp>("main");
  ASSERT_TRUE(main_func);
  EXPECT_TRUE(main_func.isPublic());

  std::vector<mlir::stablehlo::CompositeOp> composites;
  main_func.walk(
      [&](mlir::stablehlo::CompositeOp comp) { composites.push_back(comp); });
  ASSERT_EQ(composites.size(), 1);
  EXPECT_EQ(composites[0].getDecomposition(), "main_0");

  FuncOp decomp_func =
      mlir_module->lookupSymbol<FuncOp>(composites[0].getDecomposition());
  ASSERT_TRUE(decomp_func);
  EXPECT_TRUE(decomp_func.isPrivate());
  EXPECT_FALSE(decomp_func.getOps<mlir::stablehlo::NegOp>().empty());
}

TEST(HloModuleImporterTest, CompositeWithSanitizedDecompositionName) {
  constexpr absl::string_view kHlo = R"hlo(
HloModule composite_sanitized_decomp

my-decomp {
  %x = f32[4] parameter(0)
  ROOT %y = f32[4] negate(%x)
}

ENTRY entry {
  %p0 = f32[4] parameter(0)
  ROOT %comp = f32[4] call(%p0), to_apply=my-decomp, is_composite=true,
    frontend_attributes={composite.attributes="{}", composite.name="my.comp", composite.version="1"}
}
)hlo";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseAndReturnUnverifiedModule(kHlo));
  mlir::MLIRContext context;
  mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
      llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&context));

  ASSERT_OK(HloModuleImporter(*mlir_module, /*import_all_computation=*/true,
                              /*flatten_computation_args_result=*/false,
                              /*emit_stablehlo=*/true)
                .Import(*hlo_module));
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*mlir_module)));

  FuncOp main_func = mlir_module->lookupSymbol<FuncOp>("main");
  ASSERT_TRUE(main_func);
  EXPECT_TRUE(main_func.isPublic());

  std::vector<mlir::stablehlo::CompositeOp> composites;
  main_func.walk(
      [&](mlir::stablehlo::CompositeOp comp) { composites.push_back(comp); });
  ASSERT_EQ(composites.size(), 1);
  EXPECT_EQ(composites[0].getDecomposition(), "my_decomp");

  FuncOp decomp_func =
      mlir_module->lookupSymbol<FuncOp>(composites[0].getDecomposition());
  ASSERT_TRUE(decomp_func);
  EXPECT_TRUE(decomp_func.isPrivate());
  EXPECT_FALSE(decomp_func.getOps<mlir::stablehlo::NegOp>().empty());
}

}  // namespace
}  // namespace xla
