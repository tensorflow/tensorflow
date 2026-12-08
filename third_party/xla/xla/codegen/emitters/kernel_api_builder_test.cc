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
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/kernel_spec.h"
#include "xla/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/hlo_ordering.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/ir/hlo_computation.h"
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
#include "xla/tsl/platform/statusor.h"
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

  SymbolicExpr work_item_sym = CreateDimExpr(0, &mlir_context);
  SymbolicExpr work_group_sym = CreateDimExpr(3, &mlir_context);

  EXPECT_EQ(symbolic_map.GetResult(0), work_group_sym * 3 + work_item_sym);

  SymbolicExpr tile_sym_x =
      CreateSymbolExpr(0, indexing_map.GetDimensionCount(), &mlir_context);
  EXPECT_EQ(symbolic_map.GetResult(1), tile_sym_x);

  SymbolicExpr tile_sym_y =
      CreateSymbolExpr(1, indexing_map.GetDimensionCount(), &mlir_context);
  EXPECT_EQ(symbolic_map.GetResult(2), tile_sym_y);

  SymbolicExpr tile_sym_z =
      CreateSymbolExpr(2, indexing_map.GetDimensionCount(), &mlir_context);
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

TEST_F(KernelApiBuilderTest, EmitKernelApiFromPrebuiltKernelArguments) {
  Shape shape = ShapeUtil::MakeShape(U64, {2});
  BufferAllocation state_alloc(/*index=*/0, /*size=*/16, /*color=*/0);
  BufferAllocation out_alloc(/*index=*/1, /*size=*/16, /*color=*/0);
  BufferAllocation::Slice state_slice(&state_alloc, 0, 16);
  BufferAllocation::Slice out_slice(&out_alloc, 0, 16);

  KernelArgument read_only_in(shape, out_slice);
  read_only_in.set_slice_index(0);
  read_only_in.set_alignment(16);
  read_only_in.set_written(false);
  read_only_in.set_aliased(false);
  read_only_in.set_invariant(true);

  KernelArgument state_out(shape, state_slice);
  state_out.set_slice_index(1);
  state_out.set_alignment(256);
  state_out.set_written(true);
  state_out.set_aliased(true);
  state_out.set_invariant(false);

  KernelArgument unmanaged_buf(
      shape, KernelArgument::UnmanagedOptions{
                 /*alignment=*/0, /*written=*/false, /*aliased=*/false});

  Shape empty_shape = ShapeUtil::MakeShape(U64, {0});
  BufferAllocation empty_alloc(/*index=*/2, /*size=*/0, /*color=*/0);
  KernelArgument zero_sized(empty_shape,
                            BufferAllocation::Slice(&empty_alloc, 0, 0));
  zero_sized.set_slice_index(2);
  zero_sized.set_alignment(0);

  std::vector<KernelArgument> raw_args = {read_only_in, state_out,
                                          unmanaged_buf, zero_sized};
  KernelArguments kernel_arguments(std::move(raw_args));

  mlir::MLIRContext mlir_context;
  mlir_context.loadDialect<mlir::func::FuncDialect, mlir::DLTIDialect,
                           mlir::LLVM::LLVMDialect>();
  mlir::OwningOpRef<mlir::ModuleOp> mlir_module =
      llvm_ir::CreateMlirModuleOp(mlir::UnknownLoc::get(&mlir_context));
  mlir::func::FuncOp entry_func =
      EmitKernelApi(*mlir_module, kernel_arguments, {shape}, "prebuilt_entry");

  ASSERT_EQ(entry_func.getNumArguments(), 4);
  ASSERT_EQ(entry_func.getNumResults(), 1);
  EXPECT_NE(entry_func->getAttr("xla.entry"), nullptr);

  EXPECT_EQ(entry_func
                .getArgAttrOfType<mlir::IntegerAttr>(
                    0, mlir::LLVM::LLVMDialect::getAlignAttrName())
                .getInt(),
            16);
  EXPECT_EQ(entry_func
                .getArgAttrOfType<mlir::IntegerAttr>(
                    0, mlir::LLVM::LLVMDialect::getDereferenceableAttrName())
                .getInt(),
            16);
  EXPECT_EQ(entry_func.getArgAttr(0, kXlaAliasedAttr), nullptr);
  EXPECT_NE(entry_func.getArgAttr(0, kXlaInvariantAttr), nullptr);

  EXPECT_EQ(entry_func
                .getArgAttrOfType<mlir::IntegerAttr>(
                    1, mlir::LLVM::LLVMDialect::getAlignAttrName())
                .getInt(),
            256);
  EXPECT_NE(entry_func.getArgAttr(1, kXlaAliasedAttr), nullptr);
  EXPECT_EQ(entry_func.getArgAttr(1, kXlaInvariantAttr), nullptr);

  // Unmanaged buffer with alignment == 0 omits slice_index and llvm.align while
  // still deriving llvm.dereferenceable from dereferenceable_bytes().
  EXPECT_EQ(entry_func.getArgAttr(2, "xla.slice_index"), nullptr);
  EXPECT_EQ(
      entry_func.getArgAttr(2, mlir::LLVM::LLVMDialect::getAlignAttrName()),
      nullptr);
  EXPECT_EQ(entry_func
                .getArgAttrOfType<mlir::IntegerAttr>(
                    2, mlir::LLVM::LLVMDialect::getDereferenceableAttrName())
                .getInt(),
            16);
  EXPECT_EQ(entry_func.getArgAttr(2, kXlaAliasedAttr), nullptr);
  EXPECT_NE(entry_func.getArgAttr(2, kXlaInvariantAttr), nullptr);

  // Zero size slice with alignment == 0 omits both llvm.align and
  // llvm.dereferenceable.
  EXPECT_EQ(entry_func.getArgAttrOfType<mlir::IntegerAttr>(3, "xla.slice_index")
                .getInt(),
            2);
  EXPECT_EQ(
      entry_func.getArgAttr(3, mlir::LLVM::LLVMDialect::getAlignAttrName()),
      nullptr);
  EXPECT_EQ(entry_func.getArgAttr(
                3, mlir::LLVM::LLVMDialect::getDereferenceableAttrName()),
            nullptr);
}

}  // namespace
}  // namespace xla::emitters
