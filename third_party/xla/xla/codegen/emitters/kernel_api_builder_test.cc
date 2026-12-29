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

#include "xla/codegen/emitters/kernel_api_builder.h"

#include <memory>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/kernel_spec.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/layout_util.h"
#include "xla/runtime/work_cluster.h"
#include "xla/runtime/work_dimensions.h"
#include "xla/runtime/work_group.h"
#include "xla/runtime/work_item.h"
#include "xla/runtime/work_tile_size.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/buffer_value.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/service/logical_buffer.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::emitters {
namespace {

TEST(DefaultWorkItemIndexingMap, MultiDimensionTile) {
  mlir::MLIRContext mlir_context;
  RegisterSymbolicExprStorage(&mlir_context);
  mlir_context.loadDialect<mlir::affine::AffineDialect>();

  WorkDimensions work_dimensions{NumWorkClusters{}, NumWorkGroups{2},
                                 NumWorkItems{3}, WorkTileSize{{4, 5, 6}}};

  Shape shape(PrimitiveType::F32, {6, 4, 5, 6});
  *shape.mutable_layout() = LayoutUtil::GetDefaultLayoutForShape(shape);

  IndexingMap indexing_map =
      GetDefaultWorkItemIndexingMap(work_dimensions, shape, &mlir_context);

  // The shape is the same as the number of elements work dimensions, so there
  // are no constraints.
  EXPECT_EQ(indexing_map.GetConstraintsCount(), 0);

  // Chunk id is unused so it is removed.
  EXPECT_EQ(indexing_map.GetSymbolCount(), 3);

  // 6 dimensions: 3 work groups + 3 work items.
  EXPECT_EQ(indexing_map.GetDimensionCount(), 6);

  SymbolicMap symbolic_map = indexing_map.GetSymbolicMap();
  SymbolicExprContext* symbolic_expr_context =
      GetSymbolicExprContext(&mlir_context);

  SymbolicExpr work_item_sym = CreateDimExpr(0, symbolic_expr_context);
  SymbolicExpr work_group_sym = CreateDimExpr(3, symbolic_expr_context);

  EXPECT_EQ(symbolic_map.GetResult(0), work_group_sym * 3 + work_item_sym);

  SymbolicExpr tile_sym_x = CreateSymbolExpr(0, symbolic_expr_context);
  EXPECT_EQ(symbolic_map.GetResult(1), tile_sym_x);

  SymbolicExpr tile_sym_y = CreateSymbolExpr(1, symbolic_expr_context);
  EXPECT_EQ(symbolic_map.GetResult(2), tile_sym_y);

  SymbolicExpr tile_sym_z = CreateSymbolExpr(2, symbolic_expr_context);
  EXPECT_EQ(symbolic_map.GetResult(3), tile_sym_z);
}

using KernelApiBuilderTest = HloHardwareIndependentTestBase;

TEST_F(KernelApiBuilderTest, NoInvariantOperandsFrontendAttribute) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
e {
  a = s8[0] parameter(0)
  b = s8[0] parameter(1)
  c = s8[0] add(a, b), frontend_attributes={xla.no_invariant_operands="0"}
})"));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          [](const BufferValue& buffer) {
            return ShapeUtil::ByteSizeOf(buffer.shape(), sizeof(void*));
          },
          &alias_info, [](LogicalBuffer::Color) { return 0; },
          BufferAssigner::Options{.allocate_buffers_for_constants = true}));

  ASSERT_OK_AND_ASSIGN(
      KernelSpec spec,
      GetKernelSpec("test", *module->entry_computation()->root_instruction(),
                    assignment.get(), WorkDimensions{}));

  EXPECT_THAT(spec.invariant_arguments(), ::testing::ElementsAre(1));
}

TEST_F(KernelApiBuilderTest, PartiallyOverlappingSlicesSetAliasedAttribute) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    ENTRY main {
      p0 = f32[8] parameter(0)
      ROOT s = f32[4] slice(p0), slice={[0:4]}
    }
  )"));
  auto size_fn = [](const BufferValue& buffer) {
    return ShapeUtil::ByteSizeOf(buffer.shape(), sizeof(void*));
  };
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> initial,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          size_fn, &alias_info, [](LogicalBuffer::Color) { return 0; },
          BufferAssigner::Options{}));
  BufferAssignmentProto proto = initial->ToProto();
  ASSERT_EQ(proto.buffer_allocations_size(), 2);
  auto* dst = proto.mutable_buffer_allocations(0);
  auto* src = proto.mutable_buffer_allocations(1);
  dst->set_size(32);
  dst->set_is_entry_computation_parameter(false);
  dst->set_maybe_live_out(true);
  auto* moved = dst->add_assigned();
  *moved = src->assigned(0);
  moved->set_offset(8);
  proto.mutable_buffer_allocations()->RemoveLast();
  proto.clear_peak_buffers();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssignment::FromProto(proto, module.get(), size_fn, &alias_info));

  mlir::MLIRContext mlir_context;
  mlir_context.loadDialect<mlir::func::FuncDialect, mlir::DLTIDialect,
                           mlir::LLVM::LLVMDialect>();
  mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
      llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&mlir_context));
  ASSERT_OK_AND_ASSIGN(
      mlir::func::FuncOp entry_func,
      EmitKernelApi(*mlir_module,
                    *module->entry_computation()->root_instruction(),
                    assignment.get(), {16, 16, 16}, "entry"));
  EXPECT_NE(entry_func.getArgAttr(0, kXlaAliasedAttr), nullptr);
  EXPECT_NE(entry_func.getArgAttr(0, kXlaInvariantAttr), nullptr);
  EXPECT_NE(entry_func.getArgAttr(1, kXlaAliasedAttr), nullptr);
}

TEST_F(KernelApiBuilderTest, EmitKernelApiRequireReadOnlyForInvariance) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    e {
      p0 = f32[4] parameter(0)
      t = f32[4] negate(p0)
      out = f32[4] add(p0, t)
      ROOT res = (f32[4], f32[4]) tuple(t, out)
    }
  )"));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          [](const BufferValue& value) {
            return ShapeUtil::ByteSizeOf(value.shape(), sizeof(void*));
          },
          &alias_info, [](LogicalBuffer::Color) { return 0; },
          BufferAssigner::Options{}));
  const HloInstruction* out =
      module->entry_computation()->GetInstructionWithName("out");
  constexpr KernelArguments::BufferAlignment kAlignment{
      .entry_parameter_align_bytes = 16,
      .xla_allocated_buffer_align_bytes = 256,
      .constant_buffer_align_bytes = 64};

  mlir::MLIRContext mlir_context;
  mlir_context.loadDialect<mlir::func::FuncDialect, mlir::DLTIDialect,
                           mlir::LLVM::LLVMDialect>();
  mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
      llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&mlir_context));
  ASSERT_OK_AND_ASSIGN(
      mlir::func::FuncOp entry_func,
      EmitKernelApi(*mlir_module, *out, assignment.get(), kAlignment, "add"));

  // By default both operands are invariant and unaliased.
  EXPECT_NE(entry_func.getArgAttr(0, kXlaInvariantAttr), nullptr);
  EXPECT_NE(entry_func.getArgAttr(1, kXlaInvariantAttr), nullptr);
  EXPECT_EQ(entry_func.getArgAttr(1, kXlaAliasedAttr), nullptr);

  // With `require_readonly_for_invariance`, arg 0 (read-only entry parameter)
  // stays invariant; arg 1 (mutable temp) loses `xla.invariant` and gains
  // `xla.aliased`; arg 2 (output) stays unaliased.
  ASSERT_OK_AND_ASSIGN(
      mlir::func::FuncOp pdl_entry_func,
      EmitKernelApi(
          *mlir_module, *out, assignment.get(), kAlignment, "add_pdl",
          KernelArguments::Options{.require_readonly_for_invariance = true}));
  EXPECT_NE(pdl_entry_func.getArgAttr(0, kXlaInvariantAttr), nullptr);
  EXPECT_EQ(pdl_entry_func.getArgAttr(0, kXlaAliasedAttr), nullptr);
  EXPECT_EQ(pdl_entry_func.getArgAttr(1, kXlaInvariantAttr), nullptr);
  EXPECT_NE(pdl_entry_func.getArgAttr(1, kXlaAliasedAttr), nullptr);
  EXPECT_EQ(pdl_entry_func.getArgAttr(2, kXlaAliasedAttr), nullptr);
}

TEST_F(KernelApiBuilderTest, GetKernelSpecRequireReadOnlyForInvariance) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(R"(
    e {
      p0 = f32[4] parameter(0)
      t = f32[4] negate(p0)
      out = f32[4] add(p0, t)
      ROOT res = (f32[4], f32[4]) tuple(t, out)
    }
  )"));
  AliasInfo alias_info;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<BufferAssignment> assignment,
      BufferAssigner::Run(
          module.get(), std::make_unique<DependencyHloOrdering>(module.get()),
          [](const BufferValue& value) {
            return ShapeUtil::ByteSizeOf(value.shape(), sizeof(void*));
          },
          &alias_info, [](LogicalBuffer::Color) { return 0; },
          BufferAssigner::Options{}));
  const HloInstruction* out =
      module->entry_computation()->GetInstructionWithName("out");

  ASSERT_OK_AND_ASSIGN(
      KernelSpec default_spec,
      GetKernelSpec("add", *out, assignment.get(), WorkDimensions{}));
  EXPECT_THAT(default_spec.invariant_arguments(),
              ::testing::UnorderedElementsAre(0, 1));

  ASSERT_OK_AND_ASSIGN(
      KernelSpec pdl_spec,
      GetKernelSpec(
          "add_pdl", *out, assignment.get(), WorkDimensions{},
          KernelArguments::Options{.require_readonly_for_invariance = true}));
  EXPECT_THAT(pdl_spec.invariant_arguments(), ::testing::ElementsAre(0));
}
}  // namespace
}  // namespace xla::emitters
