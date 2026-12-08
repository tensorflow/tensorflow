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

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialectDecl.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "xla/codegen/emitters/computation_partitioner.h"
#include "xla/codegen/emitters/elemental_hlo_to_mlir.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/emitters/type_util.h"
#include "xla/codegen/kernel_spec.h"
#include "xla/frontend_attributes.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout_util.h"
#include "xla/runtime/work_dimensions.h"
#include "xla/runtime/work_group.h"
#include "xla/runtime/work_item.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla::emitters {

static constexpr absl::string_view kXlaEntryAttr = "xla.entry";
static constexpr absl::string_view kXlaSliceIndexAttr = "xla.slice_index";
static constexpr std::array<int, 3> kIndexingMapWorkItemDims = {0, 1, 2};
static constexpr std::array<int, 3> kIndexingMapWorkGroupDims = {3, 4, 5};

static bool Needs64Bits(const Shape& shape) {
  return shape.IsArray() ? !IsInt32(ShapeUtil::ElementsIn(shape))
                         : absl::c_any_of(shape.tuple_shapes(), Needs64Bits);
}

static bool Is64BitIndex(const HloInstruction* instr, int operand) {
  const auto& shape = instr->operand(operand)->shape();
  return shape.element_type() == PrimitiveType::S64 ||
         shape.element_type() == PrimitiveType::U64;
}

static bool Needs64BitIndices(const HloInstruction* instr) {
  // Check if any HLO instructions directly take 64 bit indices as operands.
  switch (instr->opcode()) {
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
      for (int i = 1; i < instr->operand_count(); ++i) {
        if (Is64BitIndex(instr, i)) {
          return true;
        }
      }
      break;
    case HloOpcode::kGather:
    case HloOpcode::kScatter: {
      // Divide by two to get the operand index of the indices tensor.
      // (works in the case of variadic operand/updates).
      int indices_operand_index = instr->operand_count() / 2;
      if (Is64BitIndex(instr, indices_operand_index)) {
        return true;
      }
      break;
    }
    default:
      break;
  }

  if (Needs64Bits(instr->shape())) {
    return true;
  }

  for (HloComputation* computation : instr->called_computations()) {
    if (absl::c_any_of(computation->instructions(), Needs64BitIndices)) {
      return true;
    }
  }

  return false;
}

static std::vector<IndexingMap::Variable> DimVarsFromWorkDimensions(
    const WorkDimensions& work_dimensions) {
  const NumWorkItems& num_work_items = work_dimensions.num_work_items;
  const NumWorkGroups& num_work_groups = work_dimensions.num_work_groups;

  // TODO(willfroom): Change the names to work items/groups.
  return DimVarsFromGPUGrid({static_cast<int64_t>(num_work_items.x),
                             static_cast<int64_t>(num_work_items.y),
                             static_cast<int64_t>(num_work_items.z),
                             static_cast<int64_t>(num_work_groups.x),
                             static_cast<int64_t>(num_work_groups.y),
                             static_cast<int64_t>(num_work_groups.z)});
}

namespace {

mlir::DictionaryAttr GetKernelArgumentAttrs(mlir::Builder& builder,
                                            const KernelArgument& argument) {
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  if (argument.slice_index().has_value()) {
    attrs.push_back(builder.getNamedAttr(
        kXlaSliceIndexAttr, builder.getIndexAttr(*argument.slice_index())));
  }
  if (argument.alignment() > 0) {
    attrs.push_back(
        builder.getNamedAttr(mlir::LLVM::LLVMDialect::getAlignAttrName(),
                             builder.getIndexAttr(argument.alignment())));
  }
  if (argument.dereferenceable_bytes() > 0) {
    attrs.push_back(builder.getNamedAttr(
        mlir::LLVM::LLVMDialect::getDereferenceableAttrName(),
        builder.getIndexAttr(argument.dereferenceable_bytes())));
  }
  if (argument.aliased() || !argument.invariant()) {
    attrs.push_back(
        builder.getNamedAttr(kXlaAliasedAttr, builder.getUnitAttr()));
  }
  if (argument.invariant() && !argument.written()) {
    attrs.push_back(
        builder.getNamedAttr(kXlaInvariantAttr, builder.getUnitAttr()));
  }
  return builder.getDictionaryAttr(attrs);
}

}  // namespace

absl::StatusOr<mlir::func::FuncOp> EmitKernelApi(
    mlir::ModuleOp module, const HloInstruction& hlo_instruction,
    const BufferAssignment* buffer_assignment,
    const KernelArguments::BufferAlignment& buffer_alignment,
    absl::string_view entry_function_name) {
  mlir::ImplicitLocOpBuilder builder(module.getLoc(), module);
  mlir::MLIRContext* context = builder.getContext();

  // Create the entry function.
  llvm::SmallVector<mlir::Type> param_types;
  std::optional<KernelArguments> args;
  if (buffer_assignment != nullptr) {
    ABSL_ASSIGN_OR_RETURN(
        args, KernelArguments::Create(*buffer_assignment, buffer_alignment,
                                      &hlo_instruction));
  }
  // Annotate tensors with the buffer indices. This way, the buffer propagation
  // pass can clean them up later.
  auto get_arg_attrs = [&](int index) -> mlir::Attribute {
    if (!args) {
      return builder.getDictionaryAttr({builder.getNamedAttr(
          kXlaSliceIndexAttr, builder.getIndexAttr(index))});
    }
    return GetKernelArgumentAttrs(builder, args->args()[index]);
  };

  auto result_types =
      emitters::ShapeToMlirTypes(hlo_instruction.shape(), builder);

  llvm::SmallVector<mlir::Attribute> arg_attrs;
  arg_attrs.reserve(hlo_instruction.operands().size() + result_types.size());

  for (auto [arg_index, param] : llvm::enumerate(hlo_instruction.operands())) {
    param_types.push_back(
        emitters::TensorShapeToMlirType(param->shape(), builder));
    arg_attrs.push_back(get_arg_attrs(arg_index));
  }

  for (auto [result_index, type] : llvm::enumerate(result_types)) {
    param_types.push_back(type);
    arg_attrs.push_back(
        get_arg_attrs(hlo_instruction.operands().size() + result_index));
  }

  builder.setInsertionPointToStart(module.getBody());
  auto entry_func = builder.create<mlir::func::FuncOp>(
      entry_function_name,
      mlir::FunctionType::get(context, param_types, result_types));
  entry_func.setArgAttrsAttr(mlir::ArrayAttr::get(context, arg_attrs));
  entry_func->setAttr(kXlaEntryAttr, mlir::UnitAttr::get(context));

  return entry_func;
}

mlir::func::FuncOp EmitKernelApi(mlir::ModuleOp module,
                                 const KernelArguments& arguments,
                                 absl::Span<const Shape> result_shapes,
                                 absl::string_view entry_function_name) {
  mlir::ImplicitLocOpBuilder builder(module.getLoc(), module);

  llvm::SmallVector<mlir::Type> param_types;
  llvm::SmallVector<mlir::Attribute> arg_attrs;
  param_types.reserve(arguments.args().size());
  arg_attrs.reserve(arguments.args().size());
  for (const KernelArgument& arg : arguments.args()) {
    param_types.push_back(TensorShapeToMlirType(arg.shape(), builder));
    arg_attrs.push_back(GetKernelArgumentAttrs(builder, arg));
  }
  llvm::SmallVector<mlir::Type> result_types;
  result_types.reserve(result_shapes.size());
  for (const Shape& shape : result_shapes) {
    result_types.push_back(TensorShapeToMlirType(shape, builder));
  }

  builder.setInsertionPointToStart(module.getBody());
  mlir::func::FuncOp entry_func = mlir::func::FuncOp::create(
      builder, entry_function_name,
      builder.getFunctionType(param_types, result_types));
  entry_func.setArgAttrsAttr(builder.getArrayAttr(arg_attrs));
  entry_func->setAttr(kXlaEntryAttr, builder.getUnitAttr());
  return entry_func;
}

void SetIndexDataLayout(mlir::ModuleOp module,
                        const HloInstruction& hlo_instruction,
                        bool force_64_bit) {
  int index_bitwidth =
      force_64_bit || Needs64BitIndices(&hlo_instruction) ? 64 : 32;
  mlir::OpBuilder b(module->getContext());
  auto index_layout = mlir::DataLayoutEntryAttr::get(
      b.getIndexType(), b.getI32IntegerAttr(index_bitwidth));
  module->setAttr(
      mlir::DLTIDialect::kDataLayoutAttrName,
      mlir::DataLayoutSpecAttr::get(module->getContext(), {index_layout}));
}

IndexingMap GetDefaultWorkItemIndexingMap(const WorkDimensions& work_dimensions,
                                          const Shape& shape,
                                          mlir::MLIRContext* mlir_context) {
  llvm::SmallVector<SymbolicExpr> output_dims(shape.dimensions().size());

  const NumWorkItems& num_work_items = work_dimensions.num_work_items;
  const NumWorkGroups& num_work_groups = work_dimensions.num_work_groups;
  const auto& work_tile_dimensions = work_dimensions.work_tile_size.dimensions;

  std::array<uint64_t, 3> work_item_array{num_work_items.x, num_work_items.y,
                                          num_work_items.z};

  std::array<uint64_t, 3> total_item_array{
      num_work_items.x * num_work_groups.x,
      num_work_items.y * num_work_groups.y,
      num_work_items.z * num_work_groups.z};

  SymbolicExpr c0 = CreateSymbolicConstant(0, mlir_context);
  uint64_t stride = 1;
  SymbolicExpr linear_index = c0;
  // Reverse to get minor to major order.
  for (auto [idx, dim] : llvm::enumerate(llvm::reverse(work_tile_dimensions))) {
    uint64_t symbol_index = work_tile_dimensions.size() - idx;
    auto tile_coord =
        CreateSymbolExpr(symbol_index, /*num_dims=*/6, mlir_context);
    auto tile_component = tile_coord * stride;

    linear_index = linear_index + tile_component;
    stride *= dim;
  }

  // ParallelLoopEmitter makes some assumptions about launch dimensions and
  // computes the linear index using only the x and y components.
  //
  // We implement the general formula instead and rely on the simplifier to
  // fix it.
  //
  // This means that this code supports some launch grids that the parallel
  // loop emitter doesn't support. This is safe, since the latter CHECK fails
  // if its assumptions are not fulfilled.
  for (int i = 0; i < 3; ++i) {
    auto coord = CreateDimExpr(kIndexingMapWorkItemDims[i], mlir_context) +
                 CreateDimExpr(kIndexingMapWorkGroupDims[i], mlir_context) *
                     work_item_array[i];
    auto linear_component = coord * stride;
    linear_index = linear_index + linear_component;
    stride *= total_item_array[i];
  }

  // The final calculated stride is equal to the total number of items in each
  // chunk.
  uint64_t items_per_chunk = stride;

  SymbolicExpr chunk_id = CreateSymbolExpr(0, /*num_dims=*/6, mlir_context);
  linear_index = chunk_id * items_per_chunk + linear_index;

  // See IndexUtil::LinearIndexToMultidimensionalIndex.
  uint64_t divisor = 1;
  for (auto dimension : LayoutUtil::MinorToMajor(shape)) {
    output_dims[dimension] = (linear_index.floorDiv(divisor)) %
                             static_cast<uint64_t>(shape.dimensions(dimension));
    divisor *= shape.dimensions(dimension);
  }

  std::vector<IndexingMap::Variable> dim_vars =
      DimVarsFromWorkDimensions(work_dimensions);
  std::vector<IndexingMap::Variable> range_vars;
  int64_t num_elements = ShapeUtil::ElementsIn(shape);
  range_vars.push_back(IndexingMap::Variable{
      {0,
       CeilOfRatio(num_elements, static_cast<int64_t>(items_per_chunk)) - 1}});
  for (int64_t dim : work_tile_dimensions) {
    range_vars.push_back({0, dim - 1});
  }

  size_t range_vars_size = range_vars.size();

  IndexingMap indexing_map(
      SymbolicMap::Get(mlir_context, /*num_dimensions=*/6,
                       /*num_symbols=*/range_vars_size, output_dims),
      std::move(dim_vars), std::move(range_vars),
      /*rt_vars=*/{});
  indexing_map.AddConstraint(linear_index, Interval{0, num_elements - 1});
  indexing_map.Simplify();
  indexing_map.RemoveUnusedSymbols();
  return indexing_map;
}

llvm::SmallVector<mlir::Value> EmitWorkGroupIds(
    mlir::ImplicitLocOpBuilder& builder, const NumWorkGroups& num_work_groups) {
  auto set_range = [&](WorkGroupIdOp op, int64_t count) {
    op->setAttr("xla.range", builder.getIndexArrayAttr({0, count - 1}));
  };

  auto work_group_id_x = builder.create<WorkGroupIdOp>(WorkGroupDimension::x);
  set_range(work_group_id_x, num_work_groups.x);

  auto work_group_id_y = builder.create<WorkGroupIdOp>(WorkGroupDimension::y);
  set_range(work_group_id_y, num_work_groups.y);

  auto work_group_id_z = builder.create<WorkGroupIdOp>(WorkGroupDimension::z);
  set_range(work_group_id_z, num_work_groups.z);

  return {work_group_id_x, work_group_id_y, work_group_id_z};
}

static absl::flat_hash_map<const PartitionedComputation::Subgraph*,
                           mlir::func::FuncOp>
GetSubgraphToMlirFunction(mlir::ModuleOp module,
                          const PartitionedComputations& computations) {
  auto subgraph_to_mlir_fn = computations.DeclareFunctions(module);

  // Erase subgraphs for all heroes that aren't used anywhere else. This is
  // necessary because the instructions may not have elemental implementations
  // (scatter).
  for (const auto& epilogue : computations.epilogues()) {
    for (const auto& [hero, arity] : epilogue.injected_value_starts) {
      if (hero->user_count() == 0) {
        subgraph_to_mlir_fn.extract(&computations.FindSubgraph(hero))
            .mapped()
            .erase();
      }
    }
  }

  // The epilogue functions replace the root tuple.
  auto* root = computations.fusion()->root_instruction();
  if (root->opcode() == HloOpcode::kTuple &&
      !computations.epilogues().empty()) {
    subgraph_to_mlir_fn.extract(&computations.FindSubgraph(root))
        .mapped()
        .erase();
  }

  return subgraph_to_mlir_fn;
}

absl::StatusOr<CallTargetProvider> EmitPartitionedComputations(
    mlir::ModuleOp module, const PartitionedComputations& computations) {
  auto subgraph_to_mlir_fn = GetSubgraphToMlirFunction(module, computations);

  auto call_targets =
      computations.CreateCallTargetProvider(subgraph_to_mlir_fn);
  for (const auto& comp : computations.partitioned_computations()) {
    for (const auto& subgraph : comp.subgraphs()) {
      if (subgraph_to_mlir_fn.contains(&subgraph)) {
        ABSL_RETURN_IF_ERROR(SubgraphToMlirFunction(
            comp, subgraph, subgraph_to_mlir_fn[&subgraph], call_targets,
            computations.mlir_context()));
      }
    }
  }

  const HloComputation* fused_computation = computations.fusion();
  for (const auto& epilogue : computations.epilogues()) {
    if (epilogue.roots.empty()) {
      continue;
    }
    ABSL_RETURN_IF_ERROR(SubgraphToMlirFunction(
        computations.FindPartitionedComputation(fused_computation), epilogue,
        subgraph_to_mlir_fn[&epilogue], call_targets,
        computations.mlir_context()));
  }

  return call_targets;
}

absl::StatusOr<KernelSpec> GetKernelSpec(
    absl::string_view entry_function_name,
    const HloInstruction& hlo_instruction,
    const BufferAssignment* buffer_assignment,
    const WorkDimensions& work_dimensions) {
  if (buffer_assignment == nullptr) {
    return KernelSpec(entry_function_name, work_dimensions,
                      KernelSpec::Buffers(), KernelSpec::Buffers(),
                      absl::flat_hash_set<int64_t>());
  }

  KernelSpec::Buffers result_buffers;
  for (auto& indexed : ShapeUtil::GetLeafShapes(hlo_instruction.shape())) {
    ABSL_ASSIGN_OR_RETURN(
        BufferAllocation::Slice slice,
        buffer_assignment->GetUniqueSlice(&hlo_instruction, indexed.index));
    result_buffers.push_back({slice, indexed.shape});
  }

  KernelSpec::Buffers argument_buffers;
  absl::flat_hash_set<int64_t> invariant_arguments;
  absl::flat_hash_set<int> no_invariant_operands =
      frontend::NonInvariantOperands(hlo_instruction);
  int64_t operand_index = 0;
  for (HloInstruction* operand : hlo_instruction.operands()) {
    for (auto& indexed : ShapeUtil::GetLeafShapes(operand->shape())) {
      ABSL_ASSIGN_OR_RETURN(
          BufferAllocation::Slice slice,
          buffer_assignment->GetUniqueSlice(operand, indexed.index));

      bool invariant = absl::c_none_of(
          result_buffers, [&slice](const ShapedSlice& result_slice) {
            return result_slice.slice.OverlapsWith(slice);
          });
      // Allow overriding invariant attribute via frontend attribute
      if (no_invariant_operands.contains(operand_index)) {
        invariant = false;
      }
      if (invariant) {
        invariant_arguments.insert(operand_index);
      }

      argument_buffers.push_back({slice, indexed.shape});
      ++operand_index;
    }
  }

  return KernelSpec(entry_function_name, work_dimensions,
                    std::move(argument_buffers), std::move(result_buffers),
                    std::move(invariant_arguments));
}

}  // namespace xla::emitters
