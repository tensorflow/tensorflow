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

#include "xla/hlo/translate/hlo_to_mhlo/module_attributes_importer.h"

#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include "llvm/Support/Casting.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/mlir_hlo/utils/unregistered_attributes.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/shape_util.h"

namespace xla {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

TEST(ModuleAttributesImporterTest,
     ImportCrossProgramPrefetchesUnflattenedValidatesInputs) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m
    ENTRY main {
      p0 = f32[2,3] parameter(0)
      p1 = (f32[2,3], s32[]) parameter(1)
      gte = f32[2,3] get-tuple-element(p1), index=0
      ROOT add = f32[2,3] add(p0, gte)
    })hlo";

  mlir::MLIRContext context;
  context.loadDialect<mlir::mhlo::MhloDialect>();
  mlir::Builder builder(&context);

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                         ParseAndReturnUnverifiedModule(kHlo));
    hlo_module->AddCrossProgramPrefetch(-1, ShapeIndex{}, 0);
    mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
        llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&context));
    EXPECT_THAT(ImportCrossProgramPrefetches(
                    *hlo_module, *mlir_module,
                    /*flatten_computation_args_result=*/false, builder),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("out of bounds")));
  }

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                         ParseAndReturnUnverifiedModule(kHlo));
    hlo_module->AddCrossProgramPrefetch(2, ShapeIndex{}, 0);
    mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
        llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&context));
    EXPECT_THAT(ImportCrossProgramPrefetches(
                    *hlo_module, *mlir_module,
                    /*flatten_computation_args_result=*/false, builder),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("out of bounds")));
  }

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                         ParseAndReturnUnverifiedModule(kHlo));
    hlo_module->AddCrossProgramPrefetch(0, ShapeIndex{0}, 0);
    mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
        llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&context));
    EXPECT_THAT(ImportCrossProgramPrefetches(
                    *hlo_module, *mlir_module,
                    /*flatten_computation_args_result=*/false, builder),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                         ParseAndReturnUnverifiedModule(kHlo));
    hlo_module->AddCrossProgramPrefetch(1, ShapeIndex{2}, 0);
    mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
        llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&context));
    EXPECT_THAT(ImportCrossProgramPrefetches(
                    *hlo_module, *mlir_module,
                    /*flatten_computation_args_result=*/false, builder),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                         ParseAndReturnUnverifiedModule(kHlo));
    hlo_module->AddCrossProgramPrefetch(1, ShapeIndex{}, 0);
    mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
        llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&context));
    EXPECT_THAT(
        ImportCrossProgramPrefetches(*hlo_module, *mlir_module,
                                     /*flatten_computation_args_result=*/false,
                                     builder),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("tuple shape")));
  }

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                         ParseAndReturnUnverifiedModule(kHlo));
    hlo_module->AddCrossProgramPrefetch(0, ShapeIndex{}, 64);
    hlo_module->AddCrossProgramPrefetch(1, ShapeIndex{0}, 128);
    mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
        llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&context));
    ASSERT_OK(ImportCrossProgramPrefetches(
        *hlo_module, *mlir_module,
        /*flatten_computation_args_result=*/false, builder));
    auto attr =
        (*mlir_module)
            ->getAttrOfType<mlir::ArrayAttr>(kMhloCrossProgramPrefetches);
    ASSERT_TRUE(attr);
    ASSERT_EQ(attr.size(), 2);
    auto p0 = llvm::cast<mlir::mhlo::CrossProgramPrefetchAttr>(attr[0]);
    EXPECT_EQ(p0.getParameter(), 0);
    EXPECT_TRUE(p0.getIndices().empty());
    EXPECT_EQ(p0.getOffset(), 64);
    auto p1 = llvm::cast<mlir::mhlo::CrossProgramPrefetchAttr>(attr[1]);
    EXPECT_EQ(p1.getParameter(), 1);
    EXPECT_THAT(p1.getIndices(), ElementsAre(0));
    EXPECT_EQ(p1.getOffset(), 128);
  }
}

}  // namespace
}  // namespace xla
