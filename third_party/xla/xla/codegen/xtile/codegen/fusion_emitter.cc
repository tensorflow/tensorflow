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

#include "xla/codegen/xtile/codegen/fusion_emitter.h"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"  // IWYU pragma: keep
#include "mlir/Dialect/Arith/IR/ArithAttributes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/hlo_fusion_utils.h"
#include "xla/codegen/xtile/codegen/dot_algorithms.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/transforms/passes.h"
#include "xla/codegen/xtile/ir/xtile_attrs.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/indexing_map_serialization.h"  // IWYU pragma: keep
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/analysis/tiling/scheduling.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/analysis/tiling/tiling_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/translate/hlo_to_mhlo/attribute_importer.h"
#include "xla/hlo/utils/hlo_invariants.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/hlo/utils/reduction_kind_utils.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/permutation_util.h"
#include "xla/primitive_util.h"
#include "xla/service/llvm_ir/llvm_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tools/hlo_decomposer.h"
#include "xla/tsl/framework/mlir/status_scoped_diagnostic_handler.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::xtile {

using ::llvm::ArrayRef;
using ::llvm::SmallVector;
using ::mlir::ImplicitLocOpBuilder;
using ::mlir::Location;
using ::mlir::MLIRContext;
using ::mlir::Type;
using ::mlir::Value;
using ::mlir::ValueRange;
using ::stream_executor::GpuComputeCapability;

namespace arith = ::mlir::arith;
namespace stablehlo = ::mlir::stablehlo;

namespace {

// One tensor per result of a tiled HLO instruction.
using EmittedResults = SmallVector<TensorValue, 1>;

absl::StatusOr<EmittedResults> EmitTiledHloInstruction(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_hlo);

Value MakeIndex(mlir::ImplicitLocOpBuilder& b, int64_t value) {
  return arith::ConstantIndexOp::create(b, value);
}

TensorValue Iota(mlir::ImplicitLocOpBuilder& b, int32_t limit) {
  auto type = mlir::RankedTensorType::get(limit, b.getI32Type());
  return stablehlo::IotaOp::create(b, type, /*iota_dimension=*/0);
}

template <typename T>
ArrayRef<T> MakeArrayRef(const absl::Span<const T> span) {
  return ArrayRef(span.data(), span.size());
}

// Reshapes `input` to `new_shape`, preserving its element type, and returns the
// result as a TensorValue.
TensorValue ReshapeTo(mlir::ImplicitLocOpBuilder& b, TensorValue input,
                      ArrayRef<int64_t> new_shape) {
  auto result_type =
      mlir::RankedTensorType::get(new_shape, input.getType().getElementType());
  return mlir::cast<TensorValue>(
      stablehlo::ReshapeOp::create(b, result_type, input).getResult());
}

std::optional<CollectiveStrategy> GetCollectiveStrategy(
    const HloCollectiveInstruction& instr) {
  auto gpu_config = instr.backend_config<xla::gpu::GpuBackendConfig>();
  if (!gpu_config.ok()) {
    return std::nullopt;
  }
  switch (gpu_config->collective_backend_config().kernel_strategy()) {
    case xla::gpu::CollectiveBackendConfig::KERNEL_STRATEGY_TRITON_ONE_SHOT:
      return CollectiveStrategy::kOneShot;
    case xla::gpu::CollectiveBackendConfig::KERNEL_STRATEGY_TRITON_TWO_SHOT:
      return CollectiveStrategy::kTwoShot;
    default:
      return std::nullopt;
  }
}

// Emits a (possibly variadic) all-gather and returns one tensor per output.
absl::StatusOr<EmittedResults> EmitAllGather(
    EmitterContext& emitter_ctx, const HloAllGatherInstruction* all_gather,
    const TiledHloInstruction& tiled_all_gather, ValueRange operands) {
  if (all_gather->device_list()->replica_groups().empty()) {
    return Internal(
        "Triton emitting AllGather without replica groups is not supported.");
  }

  llvm::SmallVector<int64_t> flattened_replica_group_ids;
  for (const auto& replica_group : all_gather->replica_groups()) {
    for (const auto& replica_id : replica_group.replica_ids()) {
      flattened_replica_group_ids.push_back(replica_id);
    }
  }

  std::optional<int64_t> channel_handle = all_gather->channel_id();
  bool use_global_device_ids = all_gather->use_global_device_ids();

  ImplicitLocOpBuilder& b = emitter_ctx.b();
  // One result per gathered operand. For a variadic all-gather the HLO shape
  // is a tuple and the tiled instruction holds one tile per output.
  const int64_t num_outputs = all_gather->shape().IsTuple()
                                  ? all_gather->shape().tuple_shapes().size()
                                  : 1;
  SmallVector<Type> output_types;
  output_types.reserve(num_outputs);
  for (int64_t k = 0; k < num_outputs; ++k) {
    const Shape& output_shape = all_gather->shape().IsTuple()
                                    ? all_gather->shape().tuple_shapes(k)
                                    : all_gather->shape();
    ABSL_ASSIGN_OR_RETURN(
        auto output_element_type,
        xtile::PrimitiveTypeToMlirType(b, output_shape.element_type()));
    ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> tile_sizes,
                     tiled_all_gather.tile(k).GetStaticTileSizes());
    output_types.push_back(
        mlir::RankedTensorType::get(tile_sizes, output_element_type));
  }

  auto replica_groups_type = mlir::RankedTensorType::get(
      {static_cast<int64_t>(all_gather->replica_groups().size()),
       static_cast<int64_t>(
           all_gather->replica_groups()[0].replica_ids_size())},
      b.getI64Type());
  auto replica_groups_attr = mlir::DenseIntElementsAttr::get(
      replica_groups_type, flattened_replica_group_ids);
  auto channel_handle_attr =
      channel_handle ? mlir::stablehlo::ChannelHandleAttr::get(b.getContext(),
                                                               *channel_handle,
                                                               /*type=*/0)
                     : nullptr;
  auto all_gather_op = mlir::stablehlo::AllGatherOp::create(
      b, mlir::TypeRange{output_types}, operands,
      all_gather->all_gather_dimension(), replica_groups_attr,
      channel_handle_attr, use_global_device_ids);
  if (std::optional<CollectiveStrategy> strategy =
          GetCollectiveStrategy(*all_gather)) {
    SetCollectiveStrategy(all_gather_op, *strategy);
  }
  EmittedResults results;
  results.reserve(num_outputs);
  for (Value result : all_gather_op.getResults()) {
    results.push_back(mlir::cast<TensorValue>(result));
  }
  return results;
}

absl::StatusOr<TensorValue> EmitAllToAll(
    EmitterContext& emitter_ctx, const HloAllToAllInstruction* all_to_all,
    const TiledHloInstruction& tiled_all_to_all, ValueRange operands) {
  if (all_to_all->device_list()->replica_groups().empty()) {
    return Internal(
        "Triton emitting AllToAll without replica groups is not supported.");
  }
  if (!all_to_all->split_dimension().has_value()) {
    return Internal(
        "Triton emitting AllToAll without split_dimension is not supported.");
  }

  llvm::SmallVector<int64_t> flattened_replica_group_ids;
  for (const auto& replica_group : all_to_all->replica_groups()) {
    for (const auto& replica_id : replica_group.replica_ids()) {
      flattened_replica_group_ids.push_back(replica_id);
    }
  }

  std::optional<int64_t> channel_handle = all_to_all->channel_id();
  int64_t split_dim = *all_to_all->split_dimension();
  int64_t split_count = all_to_all->replica_groups()[0].replica_ids_size();

  ImplicitLocOpBuilder& b = emitter_ctx.b();
  ABSL_ASSIGN_OR_RETURN(
      auto output_element_type,
      xtile::PrimitiveTypeToMlirType(b, all_to_all->shape().element_type()));
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> tile_sizes,
                   tiled_all_to_all.tile().GetStaticTileSizes());
  auto output_type =
      mlir::RankedTensorType::get(tile_sizes, output_element_type);

  auto replica_groups_type = mlir::RankedTensorType::get(
      {static_cast<int64_t>(all_to_all->replica_groups().size()), split_count},
      b.getI64Type());
  auto replica_groups_attr = mlir::DenseIntElementsAttr::get(
      replica_groups_type, flattened_replica_group_ids);
  auto channel_handle_attr =
      channel_handle ? mlir::stablehlo::ChannelHandleAttr::get(b.getContext(),
                                                               *channel_handle,
                                                               /*type=*/0)
                     : nullptr;

  // stablehlo.all_to_all's type inference requires the split dimension of the
  // operand to be divisible by split_count. When the per-rank tile size on the
  // split dimension is smaller than split_count, wrap the operand and result in
  // unrealized_conversion_cast to satisfy verification until collective
  // lowering rewrites the op.
  if (tile_sizes[split_dim] % split_count != 0) {
    SmallVector<int64_t> padded_tile_sizes = tile_sizes;
    padded_tile_sizes[split_dim] =
        RoundUpTo(tile_sizes[split_dim], split_count);
    auto padded_type =
        mlir::RankedTensorType::get(padded_tile_sizes, output_element_type);
    Value cast_operand =
        mlir::UnrealizedConversionCastOp::create(b, padded_type, operands[0])
            .getResult(0);
    auto all_to_all_op = mlir::stablehlo::AllToAllOp::create(
        b, mlir::TypeRange{padded_type}, ValueRange{cast_operand}, split_dim,
        split_dim, split_count, replica_groups_attr, channel_handle_attr);
    if (std::optional<CollectiveStrategy> strategy =
            GetCollectiveStrategy(*all_to_all)) {
      SetCollectiveStrategy(all_to_all_op, *strategy);
    }
    Value cast_result = mlir::UnrealizedConversionCastOp::create(
                            b, output_type, all_to_all_op.getResult(0))
                            .getResult(0);
    return mlir::cast<TensorValue>(cast_result);
  }

  auto all_to_all_op = mlir::stablehlo::AllToAllOp::create(
      b, mlir::TypeRange{output_type}, operands, split_dim, split_dim,
      split_count, replica_groups_attr, channel_handle_attr);
  if (std::optional<CollectiveStrategy> strategy =
          GetCollectiveStrategy(*all_to_all)) {
    SetCollectiveStrategy(all_to_all_op, *strategy);
  }
  return mlir::cast<TensorValue>(all_to_all_op.getResult(0));
}

absl::StatusOr<TensorValue> EmitAllReduce(
    EmitterContext& emitter_ctx, const HloAllReduceInstruction* all_reduce,
    const TiledHloInstruction& tiled_all_reduce, ValueRange operands) {
  if (all_reduce->device_list()->replica_groups().empty()) {
    return Internal(
        "Triton emitting AllReduce without replica groups is not supported.");
  }

  llvm::SmallVector<int64_t> flattened_replica_group_ids;
  for (const auto& replica_group : all_reduce->replica_groups()) {
    for (const auto& replica_id : replica_group.replica_ids()) {
      flattened_replica_group_ids.push_back(replica_id);
    }
  }

  std::optional<int64_t> channel_handle = all_reduce->channel_id();
  bool use_global_device_ids = all_reduce->use_global_device_ids();

  ImplicitLocOpBuilder& b = emitter_ctx.b();
  ABSL_ASSIGN_OR_RETURN(
      auto output_element_type,
      xtile::PrimitiveTypeToMlirType(b, all_reduce->shape().element_type()));
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> tile_sizes,
                   tiled_all_reduce.tile().GetStaticTileSizes());
  auto output_type =
      mlir::RankedTensorType::get(tile_sizes, output_element_type);

  auto replica_groups_type = mlir::RankedTensorType::get(
      {static_cast<int64_t>(all_reduce->replica_groups().size()),
       static_cast<int64_t>(
           all_reduce->replica_groups()[0].replica_ids_size())},
      b.getI64Type());
  auto replica_groups_attr = mlir::DenseIntElementsAttr::get(
      replica_groups_type, flattened_replica_group_ids);
  auto channel_handle_attr =
      channel_handle ? mlir::stablehlo::ChannelHandleAttr::get(b.getContext(),
                                                               *channel_handle,
                                                               /*type=*/0)
                     : nullptr;
  auto all_reduce_op = mlir::stablehlo::AllReduceOp::create(
      b, output_type, operands, replica_groups_attr, channel_handle_attr,
      use_global_device_ids);
  if (std::optional<CollectiveStrategy> strategy =
          GetCollectiveStrategy(*all_reduce)) {
    SetCollectiveStrategy(all_reduce_op, *strategy);
  }

  ABSL_RETURN_IF_ERROR(
      EmitReduceComputation(b, all_reduce->to_apply(), all_reduce_op));
  return mlir::cast<TensorValue>(all_reduce_op.getResult(0));
}

// Emits a (possibly variadic) reduce-scatter and returns one tensor per output.
absl::StatusOr<EmittedResults> EmitReduceScatter(
    EmitterContext& emitter_ctx,
    const HloReduceScatterInstruction* reduce_scatter,
    const TiledHloInstruction& tiled_reduce_scatter, ValueRange operands) {
  if (reduce_scatter->device_list()->replica_groups().empty()) {
    return Internal(
        "Triton emitting ReduceScatter (%s) without replica groups is not "
        "supported.",
        reduce_scatter->name());
  }

  llvm::SmallVector<int64_t> flattened_replica_group_ids;
  for (const auto& replica_group : reduce_scatter->replica_groups()) {
    for (const auto& replica_id : replica_group.replica_ids()) {
      flattened_replica_group_ids.push_back(replica_id);
    }
  }

  ImplicitLocOpBuilder& b = emitter_ctx.b();
  // One result per operand. For a variadic reduce-scatter the HLO shape is a
  // tuple and the tiled instruction holds one tile per output.
  const bool is_variadic = reduce_scatter->shape().IsTuple();
  const int64_t num_outputs =
      is_variadic ? reduce_scatter->shape().tuple_shapes().size() : 1;
  TF_RET_CHECK(operands.size() == num_outputs)
      << "Expected one operand per reduce-scatter output, got "
      << operands.size() << " operands and " << num_outputs << " outputs.";
  SmallVector<Type> output_types;
  output_types.reserve(num_outputs);
  for (int64_t k = 0; k < num_outputs; ++k) {
    const Shape& output_shape = is_variadic
                                    ? reduce_scatter->shape().tuple_shapes(k)
                                    : reduce_scatter->shape();
    ABSL_ASSIGN_OR_RETURN(
        auto output_element_type,
        xtile::PrimitiveTypeToMlirType(b, output_shape.element_type()));
    ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> tile_sizes,
                     tiled_reduce_scatter.tile(k).GetStaticTileSizes());
    output_types.push_back(mlir::RankedTensorType::get(
        GetPaddedTileSizes(tile_sizes), output_element_type));
  }
  auto replica_groups_type = mlir::RankedTensorType::get(
      {static_cast<int64_t>(reduce_scatter->replica_groups().size()),
       static_cast<int64_t>(
           reduce_scatter->replica_groups()[0].replica_ids_size())},
      b.getI64Type());
  auto replica_groups_attr = mlir::DenseIntElementsAttr::get(
      replica_groups_type, flattened_replica_group_ids);

  // `stablehlo.reduce_scatter` is single-operand/single-result (unlike
  // `stablehlo.all_gather`/`all_reduce`), so reduce-scatter is emitted as
  // `xtile.reduce_scatter` instead of changing the StableHLO dialect. See the
  // op description in xtile_ops.td.
  auto reduce_scatter_op = xtile::ReduceScatterOp::create(
      b, mlir::TypeRange{output_types}, operands,
      reduce_scatter->scatter_dimension(), replica_groups_attr);

  ABSL_RETURN_IF_ERROR(
      EmitReduceComputation(b, reduce_scatter->to_apply(), reduce_scatter_op));
  EmittedResults results;
  results.reserve(num_outputs);
  for (Value result : reduce_scatter_op->getResults()) {
    results.push_back(mlir::cast<TensorValue>(result));
  }
  return results;
}

absl::StatusOr<TensorValue> EmitBroadcast(
    mlir::ImplicitLocOpBuilder& b, const TiledHloInstruction& tiled_broadcast,
    TensorValue input) {
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> input_tile_shape,
                   tiled_broadcast.operand(0)->tile().GetStaticTileSizes());
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> output_tile_shape,
                   tiled_broadcast.tile().GetStaticTileSizes());
  if (input_tile_shape.empty() && output_tile_shape.empty()) {
    return input;
  }
  TF_RET_CHECK(!output_tile_shape.empty());

  return xtile::BroadcastInDims(
      b, input, output_tile_shape,
      MakeArrayRef(tiled_broadcast.hlo()->dimensions()));
}

absl::StatusOr<TensorValue> EmitConcatenate(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_concat) {
  auto& b = emitter_ctx.b();
  const HloConcatenateInstruction* hlo_concat =
      ::xla::Cast<HloConcatenateInstruction>(tiled_concat.hlo());
  const int64_t concatenate_dimension = hlo_concat->concatenate_dimension();

  TF_RET_CHECK(tiled_concat.operands().size() ==
               tiled_concat.hlo_regions().size())
      << "Concatenate must have the same number of operands and regions";

  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> tile_sizes,
                   tiled_concat.tile().GetStaticTileSizes());
  TF_RET_CHECK(tile_sizes[concatenate_dimension] > 0)
      << "Invalid tile size for concatenate dimension: "
      << tile_sizes[concatenate_dimension];

  ABSL_ASSIGN_OR_RETURN(TileInfo tile_info,
                   TileInfo::Construct(emitter_ctx, tiled_concat));
  ABSL_ASSIGN_OR_RETURN(
      auto element_type,
      xtile::PrimitiveTypeToMlirType(b, hlo_concat->shape().element_type()));
  Type result_type = mlir::RankedTensorType::get(tile_sizes, element_type);

  SmallVector<int64_t> operand_sizes;
  operand_sizes.reserve(tiled_concat.operands().size());
  for (const TiledHloInstruction* operand : tiled_concat.operands()) {
    operand_sizes.push_back(
        operand->hlo()->shape().dimensions(concatenate_dimension));
  }
  // Each operand is computed in its own branch, and the offset within the
  // concatenation dimension decides which branch produces the tile.
  auto concatenate_op = xtile::ConcatenateOp::create(
      b, result_type, tile_info.offsets()[concatenate_dimension],
      concatenate_dimension, operand_sizes,
      tile_info.tile_strides()[concatenate_dimension],
      /*branchesCount=*/operand_sizes.size());
  for (auto [region, branch] :
       llvm::zip(tiled_concat.hlo_regions(), concatenate_op.getBranches())) {
    b.setInsertionPointToStart(&branch.emplaceBlock());
    ABSL_ASSIGN_OR_RETURN(std::vector<TensorValue> results,
                     EmitTiledComputation(emitter_ctx, region, region.roots()));
    TF_RET_CHECK(results.size() == 1)
        << "Concatenation region must have exactly one result"
        << results.size();
    TF_RET_CHECK(results[0].getType() == result_type)
        << "Region result type must match the concatenate result type";
    xtile::YieldOp::create(b, results.back());
  }
  b.setInsertionPointAfter(concatenate_op);
  return concatenate_op.getResult();
}

// Computes and applies a mask to the reduction dimension of the dot or reduce
// operand passed as a parameter.
//
// Note: we currently assume that contracting_dimension_tile_index is an i32
// scalar.
absl::StatusOr<TensorValue> MaskOperand(mlir::ImplicitLocOpBuilder& b,
                                        const TiledHloInstruction& operand,
                                        TensorValue operand_value,
                                        Value tile_index, int dimension_index,
                                        Value neutral_value) {
  llvm::ArrayRef<int64_t> tile_shape = operand_value.getType().getShape();

  // `operand_value` uses the storage shape, which is smaller than the logical
  // shape along the packed dimension of sub-byte types (e.g. f4e2m1fn), so
  // compare against the storage shape too.
  const Shape& logical_shape = operand.hlo()->shape();
  llvm::SmallVector<int64_t> logical_dims(logical_shape.dimensions().begin(),
                                          logical_shape.dimensions().end());
  ABSL_ASSIGN_OR_RETURN(llvm::SmallVector<int64_t> storage_dims,
                   GetStorageShape(logical_dims, logical_shape));
  int64_t dimension_size = storage_dims[dimension_index];
  int64_t tile_size = tile_shape[dimension_index];

  if (dimension_size % tile_size == 0) {
    return operand_value;
  }

  // Only mask out tiles that we know to go beyond boundaries of the
  // dimension---i.e. tiles whose index exceeds the number of
  // full tiles (tiles without padding).
  Type result_type = operand_value.getType();
  Value tile_size_value = CreateConst(b, b.getI32Type(), tile_size);
  Value num_full_tiles = arith::DivSIOp::create(
      b, CreateConst(b, b.getI32Type(), dimension_size), tile_size_value);
  // if tile_index >= num_full_tiles...
  auto cond = arith::CmpIOp::create(b, arith::CmpIPredicate::sge, tile_index,
                                    num_full_tiles);
  auto if_op = mlir::scf::IfOp::create(b, mlir::TypeRange(result_type), cond,
                                       /*withElseRegion=*/true);
  // then ...
  {
    b.setInsertionPointToStart(if_op.thenBlock());
    // indices = sequential_dim_tile_index * tile_size + range(0, tile_size)
    // mask = indices < sequential_dim_tile_index
    // operand = select(broadcast(mask, operand.shape), operand, padding_value)
    Value tile_offset = arith::MulIOp::create(b, tile_index, tile_size_value);
    TensorValue range = Iota(b, tile_size);
    TensorValue broadcasted_tile_offset =
        xtile::Splat(b, tile_offset, {tile_size});
    Value indices = arith::AddIOp::create(b, range, broadcasted_tile_offset);

    Value boundary =
        CreateConst(b, b.getI32Type(), dimension_size, {tile_size});

    Value mask =
        arith::CmpIOp::create(b, arith::CmpIPredicate::slt, indices, boundary);

    mask = xtile::BroadcastInDims(b, mlir::cast<TensorValue>(mask), tile_shape,
                                  {dimension_index});

    TensorValue padding_value = xtile::Splat(b, neutral_value, tile_shape);

    Value masked_operand =
        arith::SelectOp::create(b, mask, operand_value, padding_value);
    mlir::scf::YieldOp::create(b, masked_operand);
  }
  // else ...
  {
    b.setInsertionPointToStart(if_op.elseBlock());
    mlir::scf::YieldOp::create(b, operand_value);
  }
  b.setInsertionPointAfter(if_op);
  return mlir::cast<TensorValue>(if_op.getResult(0));
}

// Returns the number of sequential dimensions in the HLO.
int64_t GetNumSequentialDimIds(const HloInstruction& hlo) {
  if (HloPredicateIsOp<HloOpcode::kDot, HloOpcode::kScaledDot>(&hlo)) {
    const DotDimensionNumbers& dim_numbers = hlo.dot_dimension_numbers();
    return dim_numbers.lhs_contracting_dimensions().size();
  }
  if (HloPredicateIsOp<HloOpcode::kReduce>(&hlo)) {
    const HloReduceInstruction& reduce =
        *::xla::Cast<HloReduceInstruction>(&hlo);
    return reduce.dimensions().size();
  }
  return 0;
}

// Returns the positions of the sequential dimensions in the HLO.
SmallVector<int64_t> GetSequentialDimIds(const HloInstruction& hlo) {
  int64_t num_sequential_dims = GetNumSequentialDimIds(hlo);
  SmallVector<int64_t> sequential_dim_ids;
  int64_t output_rank = GetFirstShape(&hlo).dimensions().size();
  for (int64_t dim_id = output_rank, e = output_rank + num_sequential_dims;
       dim_id < e; ++dim_id) {
    sequential_dim_ids.push_back(dim_id);
  }
  return sequential_dim_ids;
}

// Returns the number of iterations of the loop over the contraction/reduction
// dimensions.
absl::StatusOr<SmallVector<int64_t>> GetSequentialLoopIterationCounts(
    const TiledHloInstruction& tiled_hlo,
    ArrayRef<int64_t> sequential_dim_ids) {
  const HloInstruction& hlo = *tiled_hlo.hlo();
  if (sequential_dim_ids.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "No sequential dimensions found for the HLO", hlo.ToString()));
  }
  const TilingSpace& tiling_space = tiled_hlo.tile().tiling_space();

  int64_t output_rank = GetFirstShape(&hlo).dimensions().size();
  SmallVector<int64_t> loop_iteration_counts;
  for (int64_t dim_id : sequential_dim_ids) {
    const TilingSpace::DimensionInfo& dim_info =
        tiling_space.GetDimensionInfo(hlo, output_rank++);
    TF_RET_CHECK(dim_info.type == TilingSpace::DimensionSemantics::kSequential)
        << "Expected a sequential dimension info for contracting dimension "
        << dim_id << " in op " << hlo.ToString();
    TF_RET_CHECK(dim_info.tile_size.has_value())
        << "Tile size is not set for contracting dimension ";
    loop_iteration_counts.push_back(
        CeilOfRatio(dim_info.dimension_size, *dim_info.tile_size));
  }
  return loop_iteration_counts;
}

// Emits dot instruction that has LHS and RHS as part of its region.
// Tiling analysis identifies instructions that belong to the dot and puts them
// inside of the dot's regions.
//
// To emit it we create a loop over the contracting dimension and emit the
// region of the dot inside:
//
// acc = [tile_m, tile_n] 0.0f
// for (k = 0 .. size_k / tile_k) {
//   <contents of the region, including lhs and rhs>
//   acc += dot(lhs, rhs)
// }
// c = acc
absl::StatusOr<TensorValue> EmitDot(EmitterContext& emitter_ctx,
                                    const TiledHloInstruction& tiled_dot) {
  TF_RET_CHECK(tiled_dot.hlo_regions().size() == 1);
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> padded_tile_sizes,
                   tiled_dot.tile().GetStaticTileSizes());

  auto& b = emitter_ctx.b();
  const auto& dot = *::xla::Cast<HloDotInstruction>(tiled_dot.hlo());
  // The specific accumulator type to use may not correspond to the output type
  // of the dot. In particular, that is the case when an algorithm is specified
  // and the dot's output type does not match its expectations.
  ABSL_ASSIGN_OR_RETURN(Type accumulator_type,
                   xtile::GetDotAccumulatorType(b, dot, emitter_ctx.is_cpu()));
  TensorValue accumulator =
      CreateConst(b, accumulator_type, 0.0f, padded_tile_sizes);

  SmallVector<int64_t> sequential_dim_ids =
      GetSequentialDimIds(*tiled_dot.hlo());
  ABSL_ASSIGN_OR_RETURN(
      SmallVector<int64_t> loop_iteration_count,
      GetSequentialLoopIterationCounts(tiled_dot, sequential_dim_ids));
  TF_RET_CHECK(loop_iteration_count.size() == 1)
      << "Expected exactly one loop iteration count for dot";

  auto for_op = mlir::scf::ForOp::create(
      b,
      /*lowerBound=*/MakeIndex(b, 0),
      /*upperBound=*/MakeIndex(b, loop_iteration_count.front()),
      /*step=*/MakeIndex(b, 1), accumulator);

  {  // Loop body.
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(for_op.getBody());
    Value iv = for_op.getInductionVar();
    Value iv_i32 = Cast(b, for_op.getInductionVar(), b.getI32Type());
    const TilingSpace::DimensionInfo& dim_info =
        tiled_dot.tile().tiling_space().GetDimensionInfo(
            *tiled_dot.hlo(), sequential_dim_ids.front());
    ABSL_ASSIGN_OR_RETURN(
        ScopedMapBinding<SequentialDimValueMap> iv_binding,
        emitter_ctx.MapSymbolIdToSequentialDimValueScoped(
            dim_info.id, iv, Interval{0, loop_iteration_count.front() - 1}));

    // Emit the dot region.
    const TiledHloInstruction* lhs_operand = tiled_dot.operand(0);
    const TiledHloInstruction* rhs_operand = tiled_dot.operand(1);
    ABSL_ASSIGN_OR_RETURN(
        auto results,
        EmitTiledComputation(emitter_ctx, tiled_dot.hlo_regions().front(),
                             {lhs_operand, rhs_operand}));

    // Canonicalize LHS to match Triton's expectations.
    TensorValue lhs_tensor = results[0];
    int64_t lhs_contracting_dim_idx =
        dot.dot_dimension_numbers().lhs_contracting_dimensions(0);
    ABSL_ASSIGN_OR_RETURN(
        Type lhs_element_type,
        PrimitiveTypeToMlirType(b, lhs_operand->hlo()->shape().element_type()));
    Value lhs_zero = CreateConst(b, lhs_element_type, 0.0f);
    ABSL_ASSIGN_OR_RETURN(lhs_tensor,
                     MaskOperand(b, *lhs_operand, lhs_tensor, iv_i32,
                                 lhs_contracting_dim_idx, lhs_zero));

    // Canonicalize RHS to match Triton's expectations.
    TensorValue rhs_tensor = results[1];
    int64_t rhs_contracting_dim_idx =
        dot.dot_dimension_numbers().rhs_contracting_dimensions(0);
    ABSL_ASSIGN_OR_RETURN(
        Type rhs_element_type,
        PrimitiveTypeToMlirType(b, rhs_operand->hlo()->shape().element_type()));
    Value rhs_zero = CreateConst(b, rhs_element_type, 0.0f);
    ABSL_ASSIGN_OR_RETURN(rhs_tensor,
                     MaskOperand(b, *rhs_operand, rhs_tensor, iv_i32,
                                 rhs_contracting_dim_idx, rhs_zero));

    // Emit the partial dot.
    Value acc = for_op.getRegionIterArgs().front();
    ABSL_ASSIGN_OR_RETURN(
        Value acc_next,
        xtile::EmitSingleTileDot(
            b, dot, xtile::DotOperands{lhs_tensor, rhs_tensor, acc},
            emitter_ctx.is_cpu()));
    mlir::scf::YieldOp::create(b, acc_next);
  }

  // The output of the loop may not match the expected output type of the dot.
  // We make sure to issue a conversion if necessary.
  ABSL_ASSIGN_OR_RETURN(Type dot_output_type,
                   PrimitiveTypeToMlirType(b, dot.shape().element_type()));

  Value result = for_op.getResult(0);
  if (dot_output_type != accumulator_type) {
    result = Cast(b, result, dot_output_type);
  }
  return mlir::cast<TensorValue>(result);
}

// Emits scaled dot instruction that is not nested into the fusion.
absl::StatusOr<TensorValue> EmitScaledDot(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_scaled_dot) {
  TF_RET_CHECK(tiled_scaled_dot.hlo_regions().size() == 1);
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> padded_tile_sizes,
                   tiled_scaled_dot.tile().GetStaticTileSizes());

  auto& b = emitter_ctx.b();
  const auto& scaled_dot =
      *::xla::Cast<HloScaledDotInstruction>(tiled_scaled_dot.hlo());
  // The specific accumulator type to use may not correspond to the output type
  // of the dot. In particular, that is the case when an algorithm is specified
  // and the dot's output type does not match its expectations.
  Type accumulator_type = b.getF32Type();
  TensorValue accumulator =
      CreateConst(b, accumulator_type, 0.0f, padded_tile_sizes);

  SmallVector<int64_t> sequential_dim_ids =
      GetSequentialDimIds(*tiled_scaled_dot.hlo());
  ABSL_ASSIGN_OR_RETURN(
      SmallVector<int64_t> loop_iteration_counts,
      GetSequentialLoopIterationCounts(tiled_scaled_dot, sequential_dim_ids));
  TF_RET_CHECK(loop_iteration_counts.size() == 1)
      << "Expected exactly one loop iteration count for scaled dot";

  auto for_op = mlir::scf::ForOp::create(
      b,
      /*lowerBound=*/MakeIndex(b, 0),
      /*upperBound=*/MakeIndex(b, loop_iteration_counts.front()),
      /*step=*/MakeIndex(b, 1), accumulator);

  {  // Loop body.
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(for_op.getBody());
    Value iv = for_op.getInductionVar();
    Value iv_i32 = Cast(b, iv, b.getI32Type());
    const TilingSpace::DimensionInfo& dim_info =
        tiled_scaled_dot.tile().tiling_space().GetDimensionInfo(
            *tiled_scaled_dot.hlo(), sequential_dim_ids.front());
    ABSL_ASSIGN_OR_RETURN(
        ScopedMapBinding<SequentialDimValueMap> iv_binding,
        emitter_ctx.MapSymbolIdToSequentialDimValueScoped(
            dim_info.id, iv, Interval{0, loop_iteration_counts.front() - 1}));

    // Emit the dot region.
    const TiledHloRegion& region = tiled_scaled_dot.hlo_regions().front();
    ABSL_ASSIGN_OR_RETURN(auto results,
                     EmitTiledComputation(emitter_ctx, region, region.roots()));

    // Mask out-of-bounds contracting lanes: lhs/rhs with 0 and non-scalar
    // scales with 1, so tail lanes contribute exactly 0.
    const DotDimensionNumbers& dim_numbers = scaled_dot.dot_dimension_numbers();
    for (int side : {0, 1}) {
      int64_t contracting_dim_idx =
          side == 0 ? dim_numbers.lhs_contracting_dimensions(0)
                    : dim_numbers.rhs_contracting_dimensions(0);
      const TiledHloInstruction* operand = tiled_scaled_dot.operand(side);
      Value zero = CreateConst(b, results[side].getType().getElementType(), 0,
                               /*shape=*/{});
      ABSL_ASSIGN_OR_RETURN(results[side],
                       MaskOperand(b, *operand, results[side], iv_i32,
                                   contracting_dim_idx, zero));

      int scale_idx = side + 2;
      const TiledHloInstruction* scale_operand =
          tiled_scaled_dot.operand(scale_idx);
      if (results[scale_idx] &&
          IsTritonDotScaledOperandType(
              operand->hlo()->shape().element_type()) &&
          !ShapeUtil::IsScalar(scale_operand->hlo()->shape())) {
        Value scale_one = CreateConst(
            b, results[scale_idx].getType().getElementType(), 1, /*shape=*/{});
        ABSL_ASSIGN_OR_RETURN(results[scale_idx],
                         MaskOperand(b, *scale_operand, results[scale_idx],
                                     iv_i32, contracting_dim_idx, scale_one));
      }
    }

    // Emit the partial dot.
    Value acc = for_op.getRegionIterArgs().front();
    ABSL_ASSIGN_OR_RETURN(
        Value acc_next,
        xtile::EmitSingleTileScaledDot(
            b, scaled_dot,
            xtile::ScaledDotOperands{
                results[0], results[1], results[2], results[3], acc,
                ::xla::stablehlo::ConvertDotDimensionNumbers(
                    scaled_dot.dot_dimension_numbers(), &b)}));
    mlir::scf::YieldOp::create(b, acc_next);
  }

  // The output of the loop may not match the expected output type of the dot.
  // We make sure to issue a conversion if necessary.
  ABSL_ASSIGN_OR_RETURN(
      Type scaled_dot_output_type,
      PrimitiveTypeToMlirType(b, scaled_dot.shape().element_type()));

  Value result = for_op.getResult(0);
  if (scaled_dot_output_type != accumulator_type) {
    result = Cast(b, result, scaled_dot_output_type);
  }
  return mlir::cast<TensorValue>(result);
}

// Emits `root` and its transitive dependencies within `region`, in region
// order, and returns the value of `root`. Dependencies are also collected
// through nested regions, whose loop-invariant operands may live in `region`.
// Instructions already emitted in `emitter_ctx` are skipped.
absl::StatusOr<TensorValue> EmitRegionInstructionWithDependencies(
    EmitterContext& emitter_ctx, const TiledHloRegion& region,
    const TiledHloInstruction* root) {
  absl::flat_hash_set<const TiledHloInstruction*> visited;
  std::vector<const TiledHloInstruction*> worklist{root};
  while (!worklist.empty()) {
    const TiledHloInstruction* instr = worklist.back();
    worklist.pop_back();
    if (emitter_ctx.IsEmitted(*instr) || !visited.insert(instr).second) {
      continue;
    }
    absl::c_copy(instr->operands(), std::back_inserter(worklist));
    for (const TiledHloRegion& nested_region : instr->hlo_regions()) {
      absl::c_copy(nested_region.instructions(), std::back_inserter(worklist));
    }
  }

  for (const TiledHloInstruction* instr : region.instructions()) {
    if (!visited.contains(instr)) {
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(EmittedResults values,
                     EmitTiledHloInstruction(emitter_ctx, *instr));
    TF_RET_CHECK(emitter_ctx.MapTiledHloToTensorValues(instr, values))
        << instr->hlo()->ToString();
  }
  TF_RET_CHECK(emitter_ctx.IsEmitted(*root))
      << "Instruction not found in its region: " << root->hlo()->ToString();
  return emitter_ctx.TiledHloToTensorValue(*root);
}

// Reshapes a rank-1 (or higher, size-1) group_sizes tile to a rank-0 tensor,
// extracts the scalar element, and index-casts it to `index` type. Shared by
// both ragged-dot mode emitters, which each need to turn a group_sizes tile
// into an `index` scalar group_size_g.
Value ExtractGroupSizeScalar(mlir::ImplicitLocOpBuilder& b,
                             TensorValue gs_tile) {
  TensorValue gs_tile_scalar = ReshapeTo(b, gs_tile, /*new_shape=*/{});
  Value gs_raw = mlir::tensor::ExtractOp::create(b, gs_tile_scalar);
  return mlir::arith::IndexCastOp::create(b, b.getIndexType(), gs_raw);
}

// Resolves `hlo` (traversing through a leading kConvert and fusion parameter)
// to the entry-function buffer argument that backs it.
// The returned buffer Value carries the underlying (pre-convert) element type,
// which callers can obtain via `getElementTypeOrSelf`.
mlir::Value ResolveBufferArgument(EmitterContext& emitter_ctx,
                                  const HloFusionInstruction& fusion,
                                  const HloInstruction* hlo) {
  if (hlo->opcode() == HloOpcode::kConvert) {
    hlo = hlo->operand(0);
  }
  if (hlo->opcode() == HloOpcode::kParameter && !fusion.IsUserOf(hlo)) {
    hlo = fusion.operand(hlo->parameter_number());
  }
  int64_t arg_idx = fusion.operand_index(hlo);
  return emitter_ctx.GetBuffer(BufferKind::kInput, arg_idx);
}

// Applies a 1-D boolean row-mask (over `mask_dim`) to `operand`, zeroing out
// masked-out elements. `mask_1d` must be a rank-1 i1 tensor whose length equals
// the size of `operand` along `mask_dim`. Shared masking primitive used by the
// ragged-dot emitters to zero rows/columns outside the current group.
absl::StatusOr<TensorValue> ApplyRowMask(mlir::ImplicitLocOpBuilder& b,
                                         TensorValue operand, Value mask_1d,
                                         int64_t mask_dim, Type elem_type) {
  auto shape = operand.getType().getShape();
  Value mask = xtile::BroadcastInDims(b, mlir::cast<TensorValue>(mask_1d),
                                      shape, {mask_dim});
  TensorValue zero = CreateConst(b, elem_type, 0.0f, shape);
  return mlir::cast<TensorValue>(
      arith::SelectOp::create(b, mask, operand, zero).getResult());
}

// Common values derived once and shared by both ragged-dot mode emitters.
struct RaggedDotParams {
  const HloRaggedDotInstruction* ragged_dot_instr;
  const RaggedDotDimensionNumbers& ragged_dims;
  const DotDimensionNumbers& dot_dims;
  const TilingSpace& tiling_space;
  int64_t output_rank;
  int64_t lhs_ragged_dim;
  SmallVector<int64_t> padded_tile_sizes;
  Type acc_type;
  TensorValue accumulator;
};

absl::StatusOr<RaggedDotParams> BuildRaggedDotContext(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_ragged_dot) {
  auto& b = emitter_ctx.b();
  const auto* ragged_dot_instr =
      ::xla::Cast<HloRaggedDotInstruction>(tiled_ragged_dot.hlo());
  const RaggedDotDimensionNumbers& ragged_dims =
      ragged_dot_instr->ragged_dot_dimension_numbers();
  const DotDimensionNumbers& dot_dims = ragged_dims.dot_dimension_numbers();

  TF_RET_CHECK(tiled_ragged_dot.hlo_regions().size() == 1);

  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> padded_tile_sizes,
                   tiled_ragged_dot.tile().GetStaticTileSizes());

  // Accumulator type: derived from the ragged dot's precision config so that
  // user-specified algorithms (e.g. ALG_DOT_BF16_BF16_F32) are respected,
  // mirroring the regular EmitDot path.
  ABSL_ASSIGN_OR_RETURN(
      const Type acc_type,
      xtile::GetDotAccumulatorType(b, *ragged_dot_instr, emitter_ctx.is_cpu()));
  TensorValue accumulator = CreateConst(b, acc_type, 0.0f, padded_tile_sizes);

  return RaggedDotParams{
      ragged_dot_instr,
      ragged_dims,
      dot_dims,
      tiled_ragged_dot.tile().tiling_space(),
      static_cast<int64_t>(tiled_ragged_dot.hlo()->shape().dimensions().size()),
      ragged_dims.lhs_ragged_dimensions(0),
      std::move(padded_tile_sizes),
      acc_type,
      accumulator,
  };
}

// Bundles the loop-invariant values that the kRaggedNonContracting K-loop body
// needs, computed once by EmitRaggedDotNonContracting before the G/K loops.
struct NonContractingKLoopParams {
  const TiledHloInstruction* lhs_tiled;
  const TiledHloInstruction* rhs_tiled;
  int64_t lhs_ragged_dim;
  int64_t num_batch_dims;
  // i32 comparison values precomputed before the G loop registered its IV.
  Value tile_m_i32_cmp;
  Value last_m_i32_cmp;
  Value last_m_plus_i32_cmp;
};

// Zeroes LHS rows whose absolute M index falls outside the half-open range
// [last_m, last_m_plus_gs) that belongs to the current group g. The mask is
// built over [BLOCK_M] rows (using the pre-computed i32 comparison values from
// `params`) and broadcast along `lhs_ragged_dim`.
absl::StatusOr<TensorValue> ApplyGroupRowMask(
    ImplicitLocOpBuilder& b, TensorValue lhs_tensor,
    const NonContractingKLoopParams& params) {
  auto lhs_shape = lhs_tensor.getType().getShape();
  // lhs_ragged_dim is the M dimension in the LHS tile shape.
  // For no-batch: lhs_ragged_dim=0 → lhs_shape[0]=BLOCK_M.
  // For batched:  lhs_ragged_dim=1 → lhs_shape[1]=BLOCK_M.
  int64_t lhs_m_dim = lhs_shape[params.lhs_ragged_dim];  // == BLOCK_M
  TensorValue row_iota = Iota(b, static_cast<int32_t>(lhs_m_dim));
  // abs_m[r] = tile_m_abs_i32 + r. Use the pre-computed comparison values
  // (avoids re-evaluating the M offset inside the G-loop where sequential
  // dims are registered).
  TensorValue tile_m_splat =
      xtile::Splat(b, params.tile_m_i32_cmp, {lhs_m_dim});
  Value abs_m = arith::AddIOp::create(b, row_iota, tile_m_splat);
  TensorValue lm_splat = xtile::Splat(b, params.last_m_i32_cmp, {lhs_m_dim});
  TensorValue lmp_splat =
      xtile::Splat(b, params.last_m_plus_i32_cmp, {lhs_m_dim});
  Value mask_lo =
      arith::CmpIOp::create(b, arith::CmpIPredicate::sge, abs_m, lm_splat);
  Value mask_hi =
      arith::CmpIOp::create(b, arith::CmpIPredicate::slt, abs_m, lmp_splat);
  Value row_mask = arith::AndIOp::create(b, mask_lo, mask_hi);
  ABSL_ASSIGN_OR_RETURN(Type lhs_elem_ty,
                   PrimitiveTypeToMlirType(
                       b, params.lhs_tiled->hlo()->shape().element_type()));
  return ApplyRowMask(b, lhs_tensor, row_mask, params.lhs_ragged_dim,
                      lhs_elem_ty);
}

// Masks `operand` along `dim` (whose tile size is `operand`'s extent at `dim`)
// so that elements whose absolute index reaches `dimension_size` are zeroed.
// This is a shape-driven variant of MaskOperand that does not consult the HLO
// shape, so it can be applied to a tile that was reshaped/squeezed after being
// loaded (where the HLO shape no longer matches the tile rank).
absl::StatusOr<TensorValue> MaskTileAtKBoundary(
    ImplicitLocOpBuilder& b, TensorValue operand, Value tile_index_i32,
    int64_t dim, int64_t dimension_size, Type elem_type) {
  llvm::ArrayRef<int64_t> tile_shape = operand.getType().getShape();
  const int64_t tile_size = tile_shape[dim];
  if (dimension_size % tile_size == 0) {
    return operand;
  }
  Value tile_size_value = CreateConst(b, b.getI32Type(), tile_size);
  Value num_full_tiles = arith::DivSIOp::create(
      b, CreateConst(b, b.getI32Type(), dimension_size), tile_size_value);
  auto cond = arith::CmpIOp::create(b, arith::CmpIPredicate::sge,
                                    tile_index_i32, num_full_tiles);
  auto if_mask = mlir::scf::IfOp::create(b, operand.getType(), cond,
                                         /*withElse=*/true);
  {
    mlir::OpBuilder::InsertionGuard mg(b);
    b.setInsertionPointToStart(if_mask.thenBlock());
    Value tile_offset =
        arith::MulIOp::create(b, tile_index_i32, tile_size_value);
    TensorValue range = Iota(b, tile_size);
    TensorValue bcast_off = xtile::Splat(b, tile_offset, {tile_size});
    Value indices = arith::AddIOp::create(b, range, bcast_off);
    Value boundary =
        CreateConst(b, b.getI32Type(), dimension_size, {tile_size});
    Value mask =
        arith::CmpIOp::create(b, arith::CmpIPredicate::slt, indices, boundary);
    mask = xtile::BroadcastInDims(b, mlir::cast<TensorValue>(mask), tile_shape,
                                  {dim});
    TensorValue zero = CreateConst(b, elem_type, 0.0f, tile_shape);
    Value masked = arith::SelectOp::create(b, mask, operand, zero);
    mlir::scf::YieldOp::create(b, masked);
  }
  {
    mlir::OpBuilder::InsertionGuard mg(b);
    b.setInsertionPointToStart(if_mask.elseBlock());
    mlir::scf::YieldOp::create(b, operand);
  }
  b.setInsertionPointAfter(if_mask);
  return mlir::cast<TensorValue>(if_mask.getResult(0));
}

// Runs the inner partial dot lhs × rhs → acc. For batched ragged dot
// (num_batch_dims > 0) the operands carry leading size-1 batch dims that
// Triton's tt.dot cannot handle, so they are squeezed before the dot and the
// result is unsqueezed back. The non-batched path is a plain single-tile dot.
absl::StatusOr<Value> RunSqueezedTileDot(
    ImplicitLocOpBuilder& b, const HloRaggedDotInstruction& ragged_dot,
    const DotDimensionNumbers& dot_dims, int64_t rhs_k_dim_after_squeeze,
    int64_t num_batch_dims, TensorValue lhs, TensorValue rhs, TensorValue acc,
    bool is_cpu) {
  auto acc_shape_ref = acc.getType().getShape();
  llvm::SmallVector<int64_t> lhs_2d_shape(
      lhs.getType().getShape().begin() + num_batch_dims,
      lhs.getType().getShape().end());
  llvm::SmallVector<int64_t> rhs_2d_shape(
      rhs.getType().getShape().begin() + num_batch_dims,
      rhs.getType().getShape().end());
  llvm::SmallVector<int64_t> acc_2d_shape(
      acc_shape_ref.begin() + num_batch_dims, acc_shape_ref.end());

  TensorValue dot_lhs = lhs;
  TensorValue dot_rhs = rhs;
  TensorValue dot_acc = acc;
  if (num_batch_dims > 0) {
    dot_lhs = ReshapeTo(b, lhs, lhs_2d_shape);
    dot_rhs = ReshapeTo(b, rhs, rhs_2d_shape);
    dot_acc = ReshapeTo(b, acc, acc_2d_shape);
  }

  // Build inner dot dimension numbers. When batch dims are squeezed out,
  // contracting dim indices decrease by num_batch_dims (the batch dims occupied
  // the leading positions).
  DotDimensionNumbers inner_dot_dims;
  inner_dot_dims.add_lhs_contracting_dimensions(
      dot_dims.lhs_contracting_dimensions(0) - num_batch_dims);
  inner_dot_dims.add_rhs_contracting_dimensions(rhs_k_dim_after_squeeze -
                                                num_batch_dims);

  // Partial dot: LHS [M, K] × RHS [K, N] → acc [M, N].
  ABSL_ASSIGN_OR_RETURN(Value acc_next_2d,
                   xtile::EmitSingleTileDot(
                       b, ragged_dot, inner_dot_dims,
                       xtile::DotOperands{dot_lhs, dot_rhs, dot_acc}, is_cpu));

  // Unsqueeze batch dims back if they were squeezed.
  if (num_batch_dims == 0) {
    return acc_next_2d;
  }
  return ReshapeTo(b, mlir::cast<TensorValue>(acc_next_2d), acc_shape_ref);
}

// Emits the body of a single K-loop iteration for the kRaggedNonContracting
// variant: emit LHS/RHS tiles, mask LHS rows outside group g, squeeze the RHS
// group dim, apply the K-boundary masks, run the partial dot, and yield the
// updated accumulator. See the extracted helpers above for each phase.
absl::StatusOr<Value> EmitNonContractingKLoopBody(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_ragged_dot,
    const RaggedDotParams& rctx, const NonContractingKLoopParams& params,
    Value k_iv, TensorValue acc_k_in) {
  auto& b = emitter_ctx.b();
  const TiledHloInstruction* lhs_tiled = params.lhs_tiled;
  const TiledHloInstruction* rhs_tiled = params.rhs_tiled;
  const TiledHloRegion& region = tiled_ragged_dot.hlo_regions().front();

  // Emit LHS and RHS tiles (K-scoped).
  // EmitRegionInstructionWithDependencies handles the full instruction chain
  // (parameter, bitcast, transpose, etc.) that layout normalization may insert
  // inside the fusion for non-standard memory layouts.
  ABSL_ASSIGN_OR_RETURN(
      TensorValue lhs_tensor,
      EmitRegionInstructionWithDependencies(emitter_ctx, region, lhs_tiled));
  ABSL_ASSIGN_OR_RETURN(
      TensorValue rhs_tensor,
      EmitRegionInstructionWithDependencies(emitter_ctx, region, rhs_tiled));

  // Mask LHS rows that are outside group g.
  ABSL_ASSIGN_OR_RETURN(lhs_tensor, ApplyGroupRowMask(b, lhs_tensor, params));

  // The RHS tile has shape [...batch..., G_tile=1, K_tile, N]. Squeeze out the
  // G dimension (one reshape + a pure-integer K index shift) so the inner dot
  // sees [...batch..., K_tile, N].
  const int64_t rhs_group_dim = rctx.ragged_dims.rhs_group_dimensions(0);
  const int64_t rhs_k_orig = rctx.dot_dims.rhs_contracting_dimensions(0);
  llvm::SmallVector<int64_t> rhs_squeezed_shape;
  for (auto [i, dim] : llvm::enumerate(rhs_tensor.getType().getShape())) {
    if (static_cast<int64_t>(i) != rhs_group_dim) {
      rhs_squeezed_shape.push_back(dim);
    }
  }
  rhs_tensor = ReshapeTo(b, rhs_tensor, rhs_squeezed_shape);
  // After squeezing G, the K contracting dim shifts left by one iff it was to
  // the right of the (removed) group dim.
  const int64_t rhs_k_dim_after_squeeze =
      (rhs_k_orig > rhs_group_dim) ? rhs_k_orig - 1 : rhs_k_orig;

  // Mask LHS and (squeezed) RHS at the K-boundary.
  Value k_iv_i32 = Cast(b, k_iv, b.getI32Type());
  ABSL_ASSIGN_OR_RETURN(
      Type lhs_elem_ty,
      PrimitiveTypeToMlirType(b, lhs_tiled->hlo()->shape().element_type()));
  ABSL_ASSIGN_OR_RETURN(lhs_tensor,
                   MaskOperand(b, *lhs_tiled, lhs_tensor, k_iv_i32,
                               rctx.dot_dims.lhs_contracting_dimensions(0),
                               CreateConst(b, lhs_elem_ty, 0.0f)));
  ABSL_ASSIGN_OR_RETURN(
      Type rhs_elem_ty,
      PrimitiveTypeToMlirType(b, rhs_tiled->hlo()->shape().element_type()));
  const int64_t K = rhs_tiled->hlo()->shape().dimensions(rhs_k_orig);
  ABSL_ASSIGN_OR_RETURN(
      rhs_tensor, MaskTileAtKBoundary(b, rhs_tensor, k_iv_i32,
                                      rhs_k_dim_after_squeeze, K, rhs_elem_ty));

  // Batch-squeeze → partial dot → batch-unsqueeze.
  return RunSqueezedTileDot(b, *rctx.ragged_dot_instr, rctx.dot_dims,
                            rhs_k_dim_after_squeeze, params.num_batch_dims,
                            lhs_tensor, rhs_tensor, acc_k_in,
                            emitter_ctx.is_cpu());
}

// Emits the kRaggedNonContracting variant.
//
// G is a kSequential outer loop.  Output (M_total, N).  For each group g in
// [0, G): load group_size_g, check whether this M tile belongs to group g and,
// if so, run the K-loop accumulating the partial dot.  Loop-carried state is
// (accumulator, last_m) where last_m is the running prefix sum of group sizes.
absl::StatusOr<TensorValue> EmitRaggedDotNonContracting(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_ragged_dot,
    const RaggedDotParams& rctx) {
  auto& b = emitter_ctx.b();
  const auto* ragged_dot_instr = rctx.ragged_dot_instr;
  const DotDimensionNumbers& dot_dims = rctx.dot_dims;
  const TilingSpace& tiling_space = rctx.tiling_space;
  const int64_t output_rank = rctx.output_rank;
  const SmallVector<int64_t>& padded_tile_sizes = rctx.padded_tile_sizes;
  const Type acc_type = rctx.acc_type;
  TensorValue accumulator = rctx.accumulator;
  // --- kRaggedNonContracting ---
  // TilingSpace layout:
  //   dim[output_rank+0]: G  kSequential (tile_size=1, outer group loop)
  //   dim[output_rank+1]: K  kSequential (tile_size=BLOCK_K, inner K-loop)
  // Operands in the region: [lhs, rhs, group_sizes]

  const TilingSpace::DimensionInfo& g_dim_info =
      tiling_space.GetDimensionInfo(*ragged_dot_instr, output_rank);
  const TilingSpace::DimensionInfo& k_dim_info =
      tiling_space.GetDimensionInfo(*ragged_dot_instr, output_rank + 1);

  const int64_t G = g_dim_info.dimension_size;
  CHECK(k_dim_info.tile_size.has_value())
      << "K tile size must be set before emitting ragged dot.";
  const int64_t K_tiles =
      CeilOfRatio(k_dim_info.dimension_size, *k_dim_info.tile_size);

  const TiledHloInstruction* gs_tiled = tiled_ragged_dot.operand(2);

  // M is at output dim `num_batch_dims` (after any batch dims).
  // `lhs_ragged_dim` is also the M dim index in the LHS tile shape.
  const int64_t num_batch_dims = dot_dims.lhs_batch_dimensions_size();

  // Compute tile_m_abs BEFORE registering G so M's parallel dim is
  // evaluated cleanly without any sequential dim interference
  // (especially important when the M/N schedule swap is active).
  const int64_t BLOCK_M = padded_tile_sizes[num_batch_dims];
  const DimTile& m_output_dim_pre =
      tiled_ragged_dot.tile().dim_tiles()[num_batch_dims];
  ABSL_ASSIGN_OR_RETURN(
      SmallVector<Value> m_abs_pre,
      emitter_ctx.EvaluateTilingParameters({m_output_dim_pre.offset}));
  Value tile_m_abs = m_abs_pre[0];  // index, computed before G IV registered
  Value tile_m_i32_cmp = Cast(b, tile_m_abs, b.getI32Type());
  Value tile_end_i32 = arith::AddIOp::create(
      b, tile_m_i32_cmp, CreateConst(b, b.getI32Type(), BLOCK_M));

  // Outer G-loop: iter_args = (accumulator, last_m=0).
  auto g_for_op = mlir::scf::ForOp::create(
      b, MakeIndex(b, 0), MakeIndex(b, G), MakeIndex(b, 1),
      mlir::ValueRange{accumulator, MakeIndex(b, 0)});

  {
    mlir::OpBuilder::InsertionGuard g_guard(b);
    b.setInsertionPointToStart(g_for_op.getBody());
    Value g_iv = g_for_op.getInductionVar();
    Value last_m = g_for_op.getRegionIterArgs()[1];
    TensorValue acc_in =
        mlir::cast<TensorValue>(g_for_op.getRegionIterArgs()[0]);

    // Register G sequential dim so EvaluateTilingParameters can resolve
    // RTVar offsets that depend on the G loop IV.
    ABSL_ASSIGN_OR_RETURN(ScopedMapBinding<SequentialDimValueMap> g_iv_binding,
                     emitter_ctx.MapSymbolIdToSequentialDimValueScoped(
                         g_dim_info.id, g_iv, Interval{0, G - 1}));

    // Emit group_sizes tile (G-scoped) and extract group_size_g.
    // Handles any HLO form: parameter, inlined constant, broadcast of scalar
    // constant, or any other op-defined group_sizes.
    ABSL_ASSIGN_OR_RETURN(
        TensorValue gs_tile,
        EmitRegionInstructionWithDependencies(
            emitter_ctx, tiled_ragged_dot.hlo_regions().front(), gs_tiled));
    Value group_size_g = ExtractGroupSizeScalar(b, gs_tile);

    // Determine whether this program's M tile OVERLAPS with group g.
    // tile_m_abs was computed before the G-loop to avoid interference
    // from the G sequential dim registration (see comment above).
    Value last_m_plus_gs = mlir::arith::AddIOp::create(b, last_m, group_size_g);
    // Signed overlap check in i32 (works for all schedule permutations):
    //   tile_m_abs_i32 < last_m_plus_gs_i32  AND
    //   tile_end_i32   > last_m_i32
    Value last_m_i32_cmp = Cast(b, last_m, b.getI32Type());
    Value last_m_plus_i32_cmp = Cast(b, last_m_plus_gs, b.getI32Type());
    Value overlaps = mlir::arith::AndIOp::create(
        b,
        mlir::arith::CmpIOp::create(b, mlir::arith::CmpIPredicate::slt,
                                    tile_m_i32_cmp, last_m_plus_i32_cmp),
        mlir::arith::CmpIOp::create(b, mlir::arith::CmpIPredicate::sgt,
                                    tile_end_i32, last_m_i32_cmp));

    // Conditional: run K-loop if this M tile overlaps group g at all.
    auto if_op = mlir::scf::IfOp::create(b, acc_in.getType(), overlaps,
                                         /*hasElse=*/true);

    {  // Then block: K-loop accumulation.
      mlir::OpBuilder::InsertionGuard if_guard(b);
      b.setInsertionPointToStart(if_op.thenBlock());

      auto k_for_op =
          mlir::scf::ForOp::create(b, MakeIndex(b, 0), MakeIndex(b, K_tiles),
                                   MakeIndex(b, 1), mlir::ValueRange{acc_in});

      {  // K-loop body.
        mlir::OpBuilder::InsertionGuard k_guard(b);
        b.setInsertionPointToStart(k_for_op.getBody());
        Value k_iv = k_for_op.getInductionVar();
        TensorValue acc_k_in =
            mlir::cast<TensorValue>(k_for_op.getRegionIterArgs()[0]);

        // Register K sequential dim IV.
        ABSL_ASSIGN_OR_RETURN(ScopedMapBinding<SequentialDimValueMap> k_iv_binding,
                         emitter_ctx.MapSymbolIdToSequentialDimValueScoped(
                             k_dim_info.id, k_iv, Interval{0, K_tiles - 1}));

        NonContractingKLoopParams k_params{tiled_ragged_dot.operand(0),
                                           tiled_ragged_dot.operand(1),
                                           rctx.lhs_ragged_dim,
                                           num_batch_dims,
                                           tile_m_i32_cmp,
                                           last_m_i32_cmp,
                                           last_m_plus_i32_cmp};
        ABSL_ASSIGN_OR_RETURN(Value acc_next, EmitNonContractingKLoopBody(
                                             emitter_ctx, tiled_ragged_dot,
                                             rctx, k_params, k_iv, acc_k_in));
        mlir::scf::YieldOp::create(b, acc_next);
      }
      b.setInsertionPointAfter(k_for_op);
      mlir::scf::YieldOp::create(b, k_for_op.getResult(0));
    }

    {  // Else block: accumulator unchanged.
      mlir::OpBuilder::InsertionGuard else_guard(b);
      b.setInsertionPointToStart(if_op.elseBlock());
      mlir::scf::YieldOp::create(b, acc_in);
    }
    b.setInsertionPointAfter(if_op);

    // Update last_m for next G iteration.
    Value last_m_next = mlir::arith::AddIOp::create(b, last_m, group_size_g);
    mlir::scf::YieldOp::create(
        b, mlir::ValueRange{if_op.getResult(0), last_m_next});
  }
  b.setInsertionPointAfter(g_for_op);

  TensorValue result = mlir::cast<TensorValue>(g_for_op.getResult(0));

  // Cast accumulator to the declared output element type if needed.
  ABSL_ASSIGN_OR_RETURN(Type out_type,
                   PrimitiveTypeToMlirType(
                       b, tiled_ragged_dot.hlo()->shape().element_type()));
  if (out_type != acc_type) {
    result = mlir::cast<TensorValue>(Cast(b, result, out_type));
  }
  return result;
}

// Emits the kRaggedContracting variant.
//
// Grid = G × K_tiles × N_tiles.  Each program owns exactly one group, so it
// reconstructs start_m = sum(group_sizes[0..g-1]) via an explicit O(G)
// prefix-sum before running the M accumulation loop.
absl::StatusOr<TensorValue> EmitRaggedDotContracting(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_ragged_dot,
    const RaggedDotParams& rctx) {
  auto& b = emitter_ctx.b();
  const auto* ragged_dot_instr = rctx.ragged_dot_instr;
  const DotDimensionNumbers& dot_dims = rctx.dot_dims;
  const TilingSpace& tiling_space = rctx.tiling_space;
  const int64_t output_rank = rctx.output_rank;
  const SmallVector<int64_t>& padded_tile_sizes = rctx.padded_tile_sizes;
  const Type acc_type = rctx.acc_type;
  // --- kRaggedContracting ---
  // Grid = G × K_tiles × N_tiles. Prefix-sum per program to find start_m.
  //
  // How this differs from kRaggedNonContracting in its use of the RTVars
  // registered by TilingSpace::ProcessRaggedDot:
  //   * Both variants need the same conceptual per-group M offset
  //     start_m[g] = sum(group_sizes[0..g-1]).
  //   * kRaggedNonContracting registers G as a *sequential* outer loop, so a
  //     single program sweeps every group in order and the offset is simply
  //     carried as a loop-carried iter_arg (`last_m`) — no start_m RTVar is
  //     needed and only the array RTVar group_sizes[g] (operand_id=2) is
  //     registered.
  //   * kRaggedContracting registers G as a *parallel* grid dim, so each
  //     program owns exactly one group and cannot accumulate the offset
  //     incrementally.  It must instead reconstruct start_m from scratch via
  //     the explicit O(G) prefix-sum loop below.  That is why
  //     ProcessRaggedDot registers a second RTVar (sentinel operand_id=-1)
  //     alongside the group_size RTVar (operand_id=2), both referencing the
  //     same group_sizes hlo.
  // The RTVars are looked up here only to assert the tiling space knows about
  // these runtime-dependent quantities (their bounds are consumed by tile
  // propagation / tiled-hlo bounds recording); the concrete arithmetic is
  // emitted directly below.

  // M sequential dim: output_rank + 0.
  const TilingSpace::DimensionInfo& m_dim_info =
      tiling_space.GetDimensionInfo(*ragged_dot_instr, output_rank);
  CHECK(m_dim_info.tile_size.has_value())
      << "M tile size not set for kRaggedContracting.";
  const int64_t BLOCK_M = *m_dim_info.tile_size;
  const int64_t M_total = m_dim_info.dimension_size;
  auto gs_rtvar_or = tiling_space.GetRTVarInfo(*ragged_dot_instr, 2);
  auto sm_rtvar_or = tiling_space.GetRTVarInfo(*ragged_dot_instr, -1);
  CHECK(gs_rtvar_or.has_value()) << "Missing group_size RTVar.";
  CHECK(sm_rtvar_or.has_value()) << "Missing start_m RTVar.";

  const int64_t num_batch_dims = dot_dims.lhs_batch_dimensions_size();

  // g_abs: the group index for this tile (kParallel dim 0 of output [G,...]).
  // tile_propagation layout: [G, batch..., K, N]  → G at output dim 0.
  const DimTile& g_out_dim = tiled_ragged_dot.tile().dim_tiles()[0];
  ABSL_ASSIGN_OR_RETURN(SmallVector<Value> g_abs_vec,
                   emitter_ctx.EvaluateTilingParameters({g_out_dim.offset}));
  Value g_abs = g_abs_vec[0];  // index type, = g * G_tile_size(=1) = g

  // Resolve group_sizes to its fusion argument buffer (needed for the
  // O(G) prefix sum: we must load gs[0..g-1] at arbitrary offsets).
  const TiledHloInstruction* gs_tiled = tiled_ragged_dot.operand(2);
  const HloFusionInstruction& fusion = emitter_ctx.fusion();
  mlir::Value gs_buf =
      ResolveBufferArgument(emitter_ctx, fusion, gs_tiled->hlo());
  ABSL_ASSIGN_OR_RETURN(
      Type gs_elem_ty,
      PrimitiveTypeToMlirType(b, gs_tiled->hlo()->shape().element_type()));

  // Helper: load a single group_sizes element from the buffer at index `idx`.
  // For batched group_sizes [B, G], this is a follow-up; for now we assert
  // no batch dims to keep the prefix sum simple.
  // TODO(ragged_dot): support batched kRaggedContracting.
  CHECK_EQ(num_batch_dims, 0)
      << "Batched kRaggedContracting not yet supported.";

  // Compute start_m = sum(group_sizes[0..g-1]) via a scalar prefix-sum
  // loop.  This is O(G) per program; acceptable for small G (~8–128 experts).
  // A vectorized approach (load all G elements, masked tl.sum) can be added
  // as a follow-up optimization.
  auto load_gs_scalar = [&](Value idx) -> Value {
    SmallVector<int64_t> sizes_1{1};
    auto gs_1_type = mlir::RankedTensorType::get(sizes_1, gs_elem_ty);
    TensorValue g1 = mlir::cast<TensorValue>(
        xtile::ExtractTileOp::create(b, gs_1_type, gs_buf,
                                     SmallVector<Value>{idx}, sizes_1,
                                     SmallVector<int64_t>{1})
            .getResult());
    TensorValue g0 = ReshapeTo(b, g1, /*new_shape=*/{});
    Value gv = mlir::tensor::ExtractOp::create(b, g0);
    return mlir::arith::IndexCastOp::create(b, b.getIndexType(), gv);
  };

  Value start_m = MakeIndex(b, 0);
  {
    auto pfx = mlir::scf::ForOp::create(b, MakeIndex(b, 0), g_abs,
                                        MakeIndex(b, 1), start_m);
    mlir::OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(pfx.getBody());
    Value new_sum = arith::AddIOp::create(
        b, pfx.getRegionIterArgs()[0], load_gs_scalar(pfx.getInductionVar()));
    mlir::scf::YieldOp::create(b, new_sum);
    b.setInsertionPointAfter(pfx);
    start_m = pfx.getResult(0);
  }

  // Load group_size_g = group_sizes[g_abs] using the tiled group_sizes
  // operand (which already has the correct kParallel G offset from tile_id).
  // EmitRegionInstructionWithDependencies resolves any HLO form (param,
  // constant, broadcast, etc.).
  ABSL_ASSIGN_OR_RETURN(
      TensorValue gs_tile,
      EmitRegionInstructionWithDependencies(
          emitter_ctx, tiled_ragged_dot.hlo_regions().front(), gs_tiled));
  Value group_size_g = ExtractGroupSizeScalar(b, gs_tile);

  // M loop count = cdiv(group_size_g, BLOCK_M).
  Value bm_val = MakeIndex(b, BLOCK_M);
  Value bm_m1 = MakeIndex(b, BLOCK_M - 1);
  Value m_loop_count = arith::DivSIOp::create(
      b, arith::AddIOp::create(b, group_size_g, bm_m1), bm_val);

  // Resolve K and N parallel dim offsets from the tile_id.
  // Output dim ordering: [G=0, batch..., K, N]
  // out_k_start = 1 + num_batch_dims, out_n_start = out_k_start + 1
  const int64_t out_k_start = 1 + num_batch_dims;
  const DimTile& k_out_dim = tiled_ragged_dot.tile().dim_tiles()[out_k_start];
  ABSL_ASSIGN_OR_RETURN(SmallVector<Value> k_abs_vec,
                   emitter_ctx.EvaluateTilingParameters({k_out_dim.offset}));
  Value k_abs = k_abs_vec[0];

  const int64_t out_n_start = out_k_start + 1;
  const DimTile& n_out_dim = tiled_ragged_dot.tile().dim_tiles()[out_n_start];
  ABSL_ASSIGN_OR_RETURN(SmallVector<Value> n_abs_vec,
                   emitter_ctx.EvaluateTilingParameters({n_out_dim.offset}));
  Value n_abs = n_abs_vec[0];

  // LHS and RHS buffer arguments for direct ExtractTileOp loads.
  // For FP8 inputs, the operand of the ragged-dot inside the fusion may be a
  // convert(parameter) instruction (e.g. f8→f32 widening).
  // ResolveBufferArgument traverses through any kConvert to reach the
  // underlying buffer parameter; its element type (before any convert,
  // e.g. f8e4m3fnuz for FP8 inputs) is carried by the returned buffer Value.
  // EmitSingleTileDot will cast to the required accumulation type (f32) if
  // needed.
  mlir::Value lhs_buf = ResolveBufferArgument(
      emitter_ctx, fusion, tiled_ragged_dot.operand(0)->hlo());
  Type lhs_elem_mlir_ty = getElementTypeOrSelf(lhs_buf.getType());

  mlir::Value rhs_buf = ResolveBufferArgument(
      emitter_ctx, fusion, tiled_ragged_dot.operand(1)->hlo());
  Type rhs_elem_mlir_ty = getElementTypeOrSelf(rhs_buf.getType());

  // Determine BLOCK_K and BLOCK_N from the output tile padded sizes.
  const int64_t BLOCK_K = padded_tile_sizes[out_k_start];
  const int64_t BLOCK_N = padded_tile_sizes[out_n_start];

  // Output tile shape for this program: padded_tile_sizes = [1, K, N] (or
  // [1, B..., K, N] for batched).  The leading 1 is the G tile size.
  // Inner accumulator: 2-D [K_tile, N_tile] (drop the G=1 leading dim).
  // After the M loop we reshape back to padded_tile_sizes.
  llvm::SmallVector<int64_t> acc_2d_shape(padded_tile_sizes.begin() + 1,
                                          padded_tile_sizes.end());
  TensorValue accumulator_2d = CreateConst(b, acc_type, 0.0f, acc_2d_shape);

  // lhs_contracting_dim_in_tile: position of M in the LHS tile
  // rhs_contracting_dim_in_tile: position of M in the RHS tile
  const int64_t lhs_m_tile_dim =
      dot_dims.lhs_contracting_dimensions(0) - num_batch_dims;
  const int64_t rhs_m_tile_dim =
      dot_dims.rhs_contracting_dimensions(0) - num_batch_dims;

  // M sequential accumulation loop.
  auto m_for = mlir::scf::ForOp::create(b, MakeIndex(b, 0), m_loop_count,
                                        MakeIndex(b, 1), accumulator_2d);
  {
    mlir::OpBuilder::InsertionGuard m_guard(b);
    b.setInsertionPointToStart(m_for.getBody());
    Value m_iv = m_for.getInductionVar();
    TensorValue acc_in = mlir::cast<TensorValue>(m_for.getRegionIterArgs()[0]);

    // Register the M sequential dim IV so that the relative tile offset
    // (m_iv * BLOCK_M) can be evaluated by EvaluateTilingParameters if
    // needed elsewhere. The actual buffer address uses start_m + m_iv*BLOCK_M
    // computed below.
    //
    // Use the per-group maximum loop count as the interval upper bound.
    // M_total/BLOCK_M is G times too large: Triton uses this interval for
    // speculative prefetch analysis and generates loads at m_abs = start_m +
    // (M_total/BLOCK_M)*BLOCK_M which is far beyond the LHS/RHS buffer →
    // GPU memory access fault when those speculative addresses hit unmapped
    // pages. The correct bound is cdiv(cdiv(M_total, G), BLOCK_M) - 1.
    {
      const int64_t G_nc_iv =
          ragged_dot_instr->operand(2)->shape().dimensions(0);
      const int64_t q_max_nc_iv =
          (G_nc_iv > 0) ? (M_total + G_nc_iv - 1) / G_nc_iv : M_total;
      const int64_t m_loop_max_nc_iv = (q_max_nc_iv + BLOCK_M - 1) / BLOCK_M;
      ABSL_ASSIGN_OR_RETURN(
          ScopedMapBinding<SequentialDimValueMap> m_iv_binding,
          emitter_ctx.MapSymbolIdToSequentialDimValueScoped(
              m_dim_info.id, m_iv,
              Interval{0, m_loop_max_nc_iv > 0 ? m_loop_max_nc_iv - 1 : 0}));
    }

    // Absolute M offset = start_m + m_iv * BLOCK_M.
    // Clamp to prevent Triton speculative loads beyond the group's slice.
    // The clamp: m_abs_upper = start_m + (m_loop_count - 1) * BLOCK_M
    // = start of the LAST VALID tile. This is correct for all group sizes:
    //   - group_size_g=10, BLOCK_M=32: m_loop_count=1, upper=start_m ✓
    //   - group_size_g=56, BLOCK_M=32: m_loop_count=2, upper=start_m+32 ✓
    //   - group_size_g=128, BLOCK_M=64: m_loop_count=2, upper=start_m+64 ✓
    // The clamp only activates for OOB-speculation (m_iv ≥ m_loop_count).
    // Those iterations are masked to zero by M-boundary masking below.
    Value m_abs_raw = arith::AddIOp::create(
        b, start_m, arith::MulIOp::create(b, m_iv, MakeIndex(b, BLOCK_M)));
    {
      // m_loop_count was computed above: cdiv(group_size_g, BLOCK_M).
      Value last_valid_idx =
          arith::SubIOp::create(b, m_loop_count, MakeIndex(b, 1));
      Value m_abs_upper = arith::AddIOp::create(
          b, start_m,
          arith::MulIOp::create(b, last_valid_idx, MakeIndex(b, BLOCK_M)));
      m_abs_raw = arith::MinSIOp::create(b, m_abs_raw, m_abs_upper);
    }
    Value m_abs = m_abs_raw;

    // Load LHS tile directly with absolute M offset (no emit_operand).
    // The tile propagation uses relative M offset (no sm_sym) since
    // start_m is a synthetic prefix-sum RTVar with no backing tiled HLO.
    // We add start_m here manually to get the correct absolute buffer offset.
    //
    // LHS offset array: for each dim, use m_abs at the contracting dim and
    // k_abs at the non-contracting dim.
    // For LHS [M, K] (contracting_dim=0): offsets=[m_abs, k_abs]
    // For LHS [K, M] (contracting_dim=1): offsets=[k_abs, m_abs]
    TensorValue lhs_tensor;
    {
      SmallVector<Value> lhs_offsets(2);
      SmallVector<int64_t> lhs_sizes(2);
      lhs_offsets[lhs_m_tile_dim] = m_abs;
      lhs_sizes[lhs_m_tile_dim] = BLOCK_M;
      lhs_offsets[1 - lhs_m_tile_dim] = k_abs;
      lhs_sizes[1 - lhs_m_tile_dim] = BLOCK_K;
      auto lhs_tile_type =
          mlir::RankedTensorType::get(lhs_sizes, lhs_elem_mlir_ty);
      lhs_tensor = mlir::cast<TensorValue>(
          xtile::ExtractTileOp::create(b, lhs_tile_type, lhs_buf, lhs_offsets,
                                       lhs_sizes, SmallVector<int64_t>{1, 1})
              .getResult());
    }

    // Load RHS tile directly with absolute M offset.
    // RHS offset array: for each dim, use m_abs at the contracting dim and
    // n_abs at the non-contracting dim.
    TensorValue rhs_tensor;
    {
      SmallVector<Value> rhs_offsets(2);
      SmallVector<int64_t> rhs_sizes(2);
      rhs_offsets[rhs_m_tile_dim] = m_abs;
      rhs_sizes[rhs_m_tile_dim] = BLOCK_M;
      rhs_offsets[1 - rhs_m_tile_dim] = n_abs;
      rhs_sizes[1 - rhs_m_tile_dim] = BLOCK_N;
      auto rhs_tile_type =
          mlir::RankedTensorType::get(rhs_sizes, rhs_elem_mlir_ty);
      rhs_tensor = mlir::cast<TensorValue>(
          xtile::ExtractTileOp::create(b, rhs_tile_type, rhs_buf, rhs_offsets,
                                       rhs_sizes, SmallVector<int64_t>{1, 1})
              .getResult());
    }

    // M-boundary masking: zero elements where m_iv*BLOCK_M + idx >=
    // group_size_g. Applied to both LHS and RHS since they share the same M
    // contracting dim.
    {
      Value m_iv_i32 = Cast(b, m_iv, b.getI32Type());
      Value gs_g_i32 = Cast(b, group_size_g, b.getI32Type());
      Value bm_i32 = CreateConst(b, b.getI32Type(), BLOCK_M);
      Value m_base = arith::MulIOp::create(b, m_iv_i32, bm_i32);
      TensorValue row_iota = Iota(b, static_cast<int32_t>(BLOCK_M));
      Value abs_row = arith::AddIOp::create(b, row_iota,
                                            xtile::Splat(b, m_base, {BLOCK_M}));
      Value m_mask_1d =
          arith::CmpIOp::create(b, arith::CmpIPredicate::slt, abs_row,
                                xtile::Splat(b, gs_g_i32, {BLOCK_M}));

      // Broadcast along the M (contracting) dim of the LHS tile.
      {
        auto lhs_shape = lhs_tensor.getType().getShape();
        Value lhs_mask = xtile::BroadcastInDims(
            b, mlir::cast<TensorValue>(m_mask_1d), lhs_shape, {lhs_m_tile_dim});
        // lhs_elem_mlir_ty was computed before the M loop.
        lhs_tensor = mlir::cast<TensorValue>(
            arith::SelectOp::create(
                b, lhs_mask, lhs_tensor,
                CreateConst(b, lhs_elem_mlir_ty, 0.0f, lhs_shape))
                .getResult());
      }
      // Same for RHS.
      {
        auto rhs_shape = rhs_tensor.getType().getShape();
        Value rhs_mask = xtile::BroadcastInDims(
            b, mlir::cast<TensorValue>(m_mask_1d), rhs_shape, {rhs_m_tile_dim});
        rhs_tensor = mlir::cast<TensorValue>(
            arith::SelectOp::create(
                b, rhs_mask, rhs_tensor,
                CreateConst(b, rhs_elem_mlir_ty, 0.0f, rhs_shape))
                .getResult());
      }
    }

    // Inner dot: LHS[..., BLOCK_M, ...] contracted at lhs_m_tile_dim
    //            with RHS[..., BLOCK_M, ...] → acc[BLOCK_K, BLOCK_N].
    // The dot accumulates into the 2-D acc_in [K_tile, N_tile].
    DotDimensionNumbers inner_dot_dims;
    inner_dot_dims.add_lhs_contracting_dimensions(lhs_m_tile_dim);
    inner_dot_dims.add_rhs_contracting_dimensions(rhs_m_tile_dim);

    ABSL_ASSIGN_OR_RETURN(Value acc_next,
                     xtile::EmitSingleTileDot(
                         b, *ragged_dot_instr, inner_dot_dims,
                         xtile::DotOperands{lhs_tensor, rhs_tensor, acc_in},
                         emitter_ctx.is_cpu()));
    mlir::scf::YieldOp::create(b, acc_next);
  }
  b.setInsertionPointAfter(m_for);

  // Reshape 2-D result [K_tile, N_tile] → padded_tile_sizes [1, K, N]
  // to match what EmitGeneric expects for the InsertTileOp.
  Value result_2d = m_for.getResult(0);
  ABSL_ASSIGN_OR_RETURN(Type out_type,
                   PrimitiveTypeToMlirType(
                       b, tiled_ragged_dot.hlo()->shape().element_type()));
  if (out_type != acc_type) {
    result_2d = Cast(b, result_2d, out_type);
  }
  return ReshapeTo(b, mlir::cast<TensorValue>(result_2d), padded_tile_sizes);
}

// Emits the kRaggedBatch variant.
//
// kRaggedBatch = regular batched GEMM: output[b,:,:] = LHS[b,:,:] @
// RHS[b,:,:] for all b in [0, B_total). group_sizes control which batch
// elements belong to which group (for scheduling only, not computation).
//
// TilingSpace: B_total, M, N kParallel; K kSequential.
// Output tile: [1, BLOCK_M, BLOCK_N] (one batch element per program).
// The group_sizes operand (op 2) is NOT loaded — it's irrelevant here.
absl::StatusOr<TensorValue> EmitRaggedDotBatch(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_ragged_dot,
    const RaggedDotParams& rctx) {
  auto& b = emitter_ctx.b();
  const auto* ragged_dot_instr = rctx.ragged_dot_instr;
  const DotDimensionNumbers& dot_dims = rctx.dot_dims;
  const TilingSpace& tiling_space = rctx.tiling_space;
  const int64_t output_rank = rctx.output_rank;
  const Type acc_type = rctx.acc_type;
  TensorValue accumulator = rctx.accumulator;
  const TiledHloRegion& region = tiled_ragged_dot.hlo_regions().front();

  const TilingSpace::DimensionInfo& k_dim_info =
      tiling_space.GetDimensionInfo(*ragged_dot_instr, output_rank);
  CHECK(k_dim_info.tile_size.has_value())
      << "K tile size not set for kRaggedBatch.";
  const int64_t K_tiles =
      CeilOfRatio(k_dim_info.dimension_size, *k_dim_info.tile_size);

  const int64_t num_batch = dot_dims.lhs_batch_dimensions_size();

  const TiledHloInstruction* lhs_tiled = tiled_ragged_dot.operand(0);
  const TiledHloInstruction* rhs_tiled = tiled_ragged_dot.operand(1);
  // operand(2) = group_sizes — NOT emitted.

  // K sequential accumulation loop (same structure as EmitDot).
  auto k_for = mlir::scf::ForOp::create(
      b, MakeIndex(b, 0), MakeIndex(b, K_tiles), MakeIndex(b, 1), accumulator);
  {  // Loop body.
    mlir::OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(k_for.getBody());
    Value k_iv = k_for.getInductionVar();
    Value k_iv_i32 = Cast(b, k_iv, b.getI32Type());

    ABSL_ASSIGN_OR_RETURN(ScopedMapBinding<SequentialDimValueMap> k_iv_binding,
                     emitter_ctx.MapSymbolIdToSequentialDimValueScoped(
                         k_dim_info.id, k_iv, Interval{0, K_tiles - 1}));

    ABSL_ASSIGN_OR_RETURN(
        TensorValue lhs_tensor,
        EmitRegionInstructionWithDependencies(emitter_ctx, region, lhs_tiled));
    ABSL_ASSIGN_OR_RETURN(
        TensorValue rhs_tensor,
        EmitRegionInstructionWithDependencies(emitter_ctx, region, rhs_tiled));

    // K-boundary masking of LHS and RHS.
    ABSL_ASSIGN_OR_RETURN(
        Type lhs_k_elem_ty,
        PrimitiveTypeToMlirType(b, lhs_tiled->hlo()->shape().element_type()));
    ABSL_ASSIGN_OR_RETURN(lhs_tensor,
                     MaskOperand(b, *lhs_tiled, lhs_tensor, k_iv_i32,
                                 dot_dims.lhs_contracting_dimensions(0),
                                 CreateConst(b, lhs_k_elem_ty, 0.0f)));
    ABSL_ASSIGN_OR_RETURN(
        Type rhs_k_elem_ty,
        PrimitiveTypeToMlirType(b, rhs_tiled->hlo()->shape().element_type()));
    ABSL_ASSIGN_OR_RETURN(rhs_tensor,
                     MaskOperand(b, *rhs_tiled, rhs_tensor, k_iv_i32,
                                 dot_dims.rhs_contracting_dimensions(0),
                                 CreateConst(b, rhs_k_elem_ty, 0.0f)));

    // Batch-squeeze → partial dot → batch-unsqueeze. kRaggedBatch does not
    // squeeze a group dimension, so the RHS contracting dim is unchanged.
    TensorValue acc_k_in =
        mlir::cast<TensorValue>(k_for.getRegionIterArgs()[0]);
    ABSL_ASSIGN_OR_RETURN(Value acc_next,
                     RunSqueezedTileDot(b, *ragged_dot_instr, dot_dims,
                                        dot_dims.rhs_contracting_dimensions(0),
                                        num_batch, lhs_tensor, rhs_tensor,
                                        acc_k_in, emitter_ctx.is_cpu()));
    mlir::scf::YieldOp::create(b, acc_next);
  }

  Value result = k_for.getResult(0);
  ABSL_ASSIGN_OR_RETURN(Type out_type,
                   PrimitiveTypeToMlirType(
                       b, tiled_ragged_dot.hlo()->shape().element_type()));
  if (out_type != acc_type) {
    result = Cast(b, result, out_type);
  }
  return mlir::cast<TensorValue>(result);
}

// Emits a kRaggedDot instruction by dispatching to the appropriate mode.
absl::StatusOr<TensorValue> EmitRaggedDot(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_ragged_dot) {
  ABSL_ASSIGN_OR_RETURN(RaggedDotParams rctx,
                   BuildRaggedDotContext(emitter_ctx, tiled_ragged_dot));

  const int64_t lhs_ragged_dim = rctx.lhs_ragged_dim;
  const bool is_contracting =
      absl::c_count(rctx.dot_dims.lhs_contracting_dimensions(),
                    lhs_ragged_dim) > 0;
  const bool is_batch =
      absl::c_count(rctx.dot_dims.lhs_batch_dimensions(), lhs_ragged_dim) > 0;

  if (is_batch) {
    return EmitRaggedDotBatch(emitter_ctx, tiled_ragged_dot, rctx);
  }
  if (!is_contracting) {
    return EmitRaggedDotNonContracting(emitter_ctx, tiled_ragged_dot, rctx);
  }
  return EmitRaggedDotContracting(emitter_ctx, tiled_ragged_dot, rctx);
}

absl::StatusOr<TensorValue> EmitIota(EmitterContext& emitter_ctx,
                                     const TiledHloInstruction& tiled_iota) {
  auto& b = emitter_ctx.b();
  const HloIotaInstruction* hlo_iota =
      ::xla::Cast<HloIotaInstruction>(tiled_iota.hlo());
  int64_t iota_dim = hlo_iota->iota_dimension();

  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> padded_tile_sizes,
                   tiled_iota.tile().GetStaticTileSizes());

  // We can treat iota more or less as a parameter load, except that we need to
  // generate the right values in the right place as opposed to loading them.
  ABSL_ASSIGN_OR_RETURN(TileInfo tile_info,
                   TileInfo::Construct(emitter_ctx, tiled_iota));

  // First, stride as needed between the iota components.
  Value range = arith::MulIOp::create(
      b, Iota(b, padded_tile_sizes[iota_dim]),
      xtile::Splat(
          b, CreateConst(b, b.getI32Type(), tile_info.tile_strides()[iota_dim]),
          padded_tile_sizes[iota_dim]));

  // Cast the offset to the iota dimension to i32, because
  // stable_hlo.broadcast_in_dims does not support index type.
  auto iota_dim_offset = Cast(b, tile_info.offsets()[iota_dim], b.getI32Type());
  // Then, add the base offset to the iota components.
  range = arith::AddIOp::create(
      b, range, xtile::Splat(b, iota_dim_offset, padded_tile_sizes[iota_dim]));
  ABSL_ASSIGN_OR_RETURN(
      Type iota_element_type,
      PrimitiveTypeToMlirType(b, hlo_iota->shape().element_type()));
  range = Cast(b, range, iota_element_type);

  // And finally, produce a broadcast along the non-iota dimensions in order to
  // produce the whole iota tile.
  return xtile::BroadcastInDims(b, mlir::cast<TensorValue>(range),
                                padded_tile_sizes,
                                /*dims=*/{iota_dim});
}

TensorValue EmitTranspose(mlir::ImplicitLocOpBuilder& b,
                          ArrayRef<int64_t> tile_sizes,
                          ArrayRef<int64_t> dimensions, TensorValue input) {
  SmallVector<int64_t> padded_tile_sizes = GetPaddedTileSizes(tile_sizes);

  Type input_element_type = input.getType().getElementType();
  Type output_tensor_type =
      mlir::RankedTensorType::get(padded_tile_sizes, input_element_type);

  mlir::DenseI64ArrayAttr order = b.getDenseI64ArrayAttr(dimensions);
  return ::mlir::stablehlo::TransposeOp::create(b, output_tensor_type, input,
                                                order);
}

TensorValue EmitReverse(mlir::ImplicitLocOpBuilder& b,
                        ArrayRef<int64_t> dimensions, TensorValue input) {
  ArrayRef<int64_t> input_shape = input.getType().getShape();
  SmallVector<int64_t> non_trivial_dims;
  for (int64_t dim : dimensions) {
    if (input_shape[dim] > 1) {
      non_trivial_dims.push_back(dim);
    }
  }
  if (non_trivial_dims.empty()) {
    return input;
  }
  return stablehlo::ReverseOp::create(b, input,
                                      b.getDenseI64ArrayAttr(non_trivial_dims));
}

// Returns `i32` if all intermediate values for mask comparisons
// (`iota * tile_stride`, `tile_offset`, and `dim_size - tile_offset`) are
// statically known to fit in `i32`, and `i64` otherwise.
Type GetMaskComparisonType(mlir::ImplicitLocOpBuilder& b, int64_t dim_size,
                           int64_t tile_size, int64_t tile_stride,
                           Value tile_offset) {
  std::optional<Interval> offset_range = GetRange(tile_offset);
  if (!offset_range.has_value() || !offset_range->IsFeasible()) {
    return b.getI64Type();
  }
  constexpr Interval kI32Range{std::numeric_limits<int32_t>::min(),
                               std::numeric_limits<int32_t>::max()};
  Interval dim_range{dim_size, dim_size};
  Interval scaled_iota_range{0, tile_stride * (tile_size - 1)};
  if (kI32Range.Contains(dim_range) && kI32Range.Contains(*offset_range) &&
      kI32Range.Contains(dim_range - *offset_range) &&
      kI32Range.Contains(scaled_iota_range)) {
    return b.getI32Type();
  }
  return b.getI64Type();
}

TensorValue EmitDimBoundsMask(ImplicitLocOpBuilder& b, int64_t dim_size,
                              int64_t tile_size, int64_t tile_stride,
                              Value tile_offset, bool check_low,
                              bool check_high) {
  if (!check_low && !check_high) {
    return TensorValue{};
  }
  Type int_type =
      GetMaskComparisonType(b, dim_size, tile_size, tile_stride, tile_offset);
  TensorValue range =
      mlir::cast<TensorValue>(Cast(b, Iota(b, tile_size), int_type));
  if (tile_stride != 1) {
    range = mlir::cast<TensorValue>(
        arith::MulIOp::create(
            b, range, CreateConst(b, int_type, tile_stride, {tile_size}))
            .getResult());
  }

  Value offset_int = Cast(b, tile_offset, int_type);
  auto emit_bound_check = [&](int64_t bound, arith::CmpIPredicate predicate) {
    Value threshold =
        arith::SubIOp::create(b, CreateConst(b, int_type, bound), offset_int);
    TensorValue splat = xtile::Splat(b, threshold, {tile_size});
    return mlir::cast<TensorValue>(
        arith::CmpIOp::create(b, predicate, range, splat).getResult());
  };

  TensorValue dim_mask;
  if (check_low) {
    dim_mask = emit_bound_check(0, arith::CmpIPredicate::sge);
  }
  if (check_high) {
    TensorValue high_cmp =
        emit_bound_check(dim_size, arith::CmpIPredicate::slt);
    dim_mask =
        dim_mask
            ? mlir::cast<TensorValue>(
                  stablehlo::AndOp::create(b, dim_mask, high_cmp).getResult())
            : high_cmp;
  }
  return dim_mask;
}

absl::StatusOr<TensorValue> EmitPad(EmitterContext& emitter_ctx,
                                    const TiledHloInstruction& tiled_pad) {
  auto& b = emitter_ctx.b();
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> tile_sizes,
                   tiled_pad.tile().GetStaticTileSizes());

  const TiledHloInstruction* tiled_operand = tiled_pad.operand(0);
  const auto& pad_input_shape = tiled_operand->hlo()->shape().dimensions();

  // Compute tile offsets and strides.
  ABSL_ASSIGN_OR_RETURN(TileInfo tile_info,
                   TileInfo::Construct(emitter_ctx, *tiled_operand));
  SmallVector<Value, 3> tile_offsets = tile_info.offsets();
  ArrayRef<int64_t> tile_strides = tile_info.tile_strides();

  bool allow_low_padding = IsExperimentalTilingOptionEnabled(
      *tiled_pad.hlo(), DebugOptions::EXPERIMENTAL_TILING_OPTION_LOW_PADDING);

  // Compute mask.
  Value mask;
  for (auto [dim_index, sizes] : llvm::enumerate(
           llvm::zip(pad_input_shape, tile_sizes, tile_offsets, tile_strides,
                     tiled_pad.hlo()->padding_config().dimensions()))) {
    auto [pad_input_dim_size, tile_size, tile_offset, tile_stride, dim_config] =
        sizes;
    if (!allow_low_padding && dim_config.edge_padding_low() != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Low padding is not supported but got edge_padding_low: ",
          dim_config.edge_padding_low()));
    }
    if (dim_config.interior_padding() != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Interior padding is not supported but got interior_padding: ",
          dim_config.interior_padding()));
    }

    bool check_low = dim_config.edge_padding_low() > 0;
    bool check_high = dim_config.edge_padding_high() > 0;
    if (!check_low && !check_high) {
      // Skip unpadded dimensions.
      continue;
    }

    TensorValue cmp_1d =
        EmitDimBoundsMask(b, pad_input_dim_size, tile_size, tile_stride,
                          tile_offset, check_low, check_high);
    TensorValue cmp = xtile::BroadcastInDims(b, cmp_1d, tile_sizes,
                                             {static_cast<int64_t>(dim_index)});
    mask = mask ? stablehlo::AndOp::create(b, mask, cmp) : cmp;
  }
  if (!mask) {
    return emitter_ctx.TiledHloToTensorValue(*tiled_operand);
  }
  const TiledHloInstruction* padding_value = tiled_pad.operand(1);

  TensorValue pad_value_splat = xtile::Splat(
      b, emitter_ctx.TiledHloToTensorValue(*padding_value), tile_sizes);
  return mlir::cast<TensorValue>(
      arith::SelectOp::create(b, mask,
                              emitter_ctx.TiledHloToTensorValue(*tiled_operand),
                              pad_value_splat)
          .getResult());
}

// Emits a 1D mask of size `tile_size` for a single dimension of
// `dynamic-update-slice`, or a null TensorValue if no masking is needed.
TensorValue EmitDynamicUpdateSliceDimMask(
    ImplicitLocOpBuilder& b, int64_t base_dim_size, int64_t update_dim_size,
    int64_t tile_size, Value update_offset, int64_t tile_stride) {
  // Full-dimension update: start index is clamped to 0, so the update covers
  // the entire dimension.
  if (update_dim_size == base_dim_size) {
    return TensorValue{};
  }
  bool needs_low_check = true;
  bool needs_high_check = true;
  if (std::optional<Interval> offset_range = GetRange(update_offset);
      offset_range.has_value() && offset_range->IsFeasible()) {
    Interval index_range =
        *offset_range +
        Interval{0, tile_size - 1} * Interval{tile_stride, tile_stride};
    needs_low_check = index_range.lower < 0;
    needs_high_check = index_range.upper >= update_dim_size;
    if (!needs_low_check && !needs_high_check) {
      return TensorValue{};
    }
  }
  return EmitDimBoundsMask(b, update_dim_size, tile_size, tile_stride,
                           update_offset, needs_low_check, needs_high_check);
}

bool IsInPlaceDynamicUpdateSliceRoot(const EmitterContext& emitter_ctx,
                                     const HloInstruction& hlo) {
  if (hlo.opcode() != HloOpcode::kDynamicUpdateSlice) {
    return false;
  }
  const HloFusionInstruction& fusion = emitter_ctx.fusion();
  const HloInstruction* root = fusion.fused_expression_root();
  const bool is_root =
      root == &hlo || (root->opcode() == HloOpcode::kTuple &&
                       absl::c_linear_search(root->operands(), &hlo));
  if (!is_root) {
    return false;
  }
  return CanTileDynamicUpdateSliceInPlace(
      *HloFusionAdaptor::ForInstruction(&fusion));
}

absl::StatusOr<TensorValue> EmitDynamicUpdateSlice(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_dus) {
  const auto* dus =
      xla::Cast<HloDynamicUpdateSliceInstruction>(tiled_dus.hlo());
  const TiledHloInstruction& tiled_update = *tiled_dus.operand(1);
  if (IsInPlaceDynamicUpdateSliceRoot(emitter_ctx, *dus)) {
    return emitter_ctx.TiledHloToTensorValue(tiled_update);
  }
  const TiledHloInstruction& tiled_base = *tiled_dus.operand(0);

  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> tile_sizes,
                   tiled_dus.tile().GetStaticTileSizes());
  ABSL_ASSIGN_OR_RETURN(TileInfo update_tile_info,
                   TileInfo::Construct(emitter_ctx, tiled_update));

  ImplicitLocOpBuilder& b = emitter_ctx.b();
  absl::Span<const int64_t> base_shape = dus->operand(0)->shape().dimensions();
  absl::Span<const int64_t> update_shape = dus->update()->shape().dimensions();

  Value mask;
  for (auto [dim_index, values] : llvm::enumerate(llvm::zip(
           base_shape, update_shape, tile_sizes, update_tile_info.offsets(),
           update_tile_info.tile_strides()))) {
    auto [base_dim_size, update_dim_size, tile_size, update_offset,
          tile_stride] = values;
    TensorValue dim_mask =
        EmitDynamicUpdateSliceDimMask(b, base_dim_size, update_dim_size,
                                      tile_size, update_offset, tile_stride);
    if (!dim_mask) {
      continue;
    }
    TensorValue dim_mask_nd = xtile::BroadcastInDims(
        b, dim_mask, tile_sizes, {static_cast<int64_t>(dim_index)});
    mask = mask ? stablehlo::AndOp::create(b, mask, dim_mask_nd) : dim_mask_nd;
  }

  TensorValue update_tile = emitter_ctx.TiledHloToTensorValue(tiled_update);
  if (!mask) {
    return update_tile;
  }
  TensorValue base_tile = emitter_ctx.TiledHloToTensorValue(tiled_base);
  return mlir::cast<TensorValue>(
      arith::SelectOp::create(b, mask, update_tile, base_tile).getResult());
}

absl::StatusOr<TensorValue> EmitBitcast(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_bitcast,
    TensorValue input) {
  Shape input_shape = tiled_bitcast.hlo()->operand(0)->shape();
  const Shape& output_shape = tiled_bitcast.hlo()->shape();
  const PrimitiveType input_primitive_type = input_shape.element_type();
  const PrimitiveType output_primitive_type = output_shape.element_type();

  auto& b = emitter_ctx.b();
  ABSL_ASSIGN_OR_RETURN(Type output_element_type,
                   PrimitiveTypeToMlirType(b, output_primitive_type));
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> operand_logical_tile_sizes,
                   tiled_bitcast.operand(0)->tile().GetStaticTileSizes());
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> output_logical_tile_sizes,
                   tiled_bitcast.tile().GetStaticTileSizes());
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> operand_storage_tile_sizes,
                   GetStorageShape(operand_logical_tile_sizes, input_shape));
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> output_storage_tile_sizes,
                   GetStorageShape(output_logical_tile_sizes, output_shape));

  // If the bitcast changes the element type to an element type of the same
  // bitwidth, we need to emit a ttir::BitcastOp.
  if (input_primitive_type != output_primitive_type) {
    if (primitive_util::BitWidth(input_primitive_type) !=
        primitive_util::BitWidth(output_primitive_type)) {
      return absl::InvalidArgumentError(
          "Bitcast with different bitwidth for operand and output shape "
          "element type is not yet supported.");
    }
    auto output_type = mlir::RankedTensorType::get(operand_storage_tile_sizes,
                                                   output_element_type);
    input = mlir::cast<TensorValue>(
        mlir::tensor::BitcastOp::create(b, output_type, input).getResult());
    input_shape.set_element_type(output_shape.element_type());
  }

  // Bitcast is transpose.
  if (!input_shape.dimensions().empty()) {
    if (std::optional<std::vector<int64_t>> transpose_dims =
            ShapeUtil::DeduceTransposeDimensionsForBitcast(input_shape,
                                                           output_shape)) {
      return EmitTiledTranspose(b, output_storage_tile_sizes,
                                llvm::to_vector(*transpose_dims), input);
    }
  }

  // Bitcast is reshape.
  if (ShapeUtil::ReshapeIsBitcast(input_shape, output_shape,
                                  /*ignore_element_type=*/true)) {
    return EmitTiledBroadcastedReshape(b, output_shape,
                                       output_storage_tile_sizes, input);
  }

  // Bitcast is decomposable to a transpose+reshape+transpose.
  auto trt = ShapeUtil::DecomposeBitcastToTrt(input_shape, output_shape);
  TF_RET_CHECK(trt.has_value());

  // When replacing the `bitcast` with `transpose` + `reshape` + `transpose` we
  // need to provide the tile sizes at output of each op. We already have the
  // tiling of the `input` (before the first transpose) and the tiling of the
  // final output (after the second transpose), so what's missing are the two
  // tilings in between - after the first transpose and after the reshape. In
  // the case of arbitrary ops, we would need to run the tiling analysis to
  // compute this, but in the case of bitcast we can trivially compute the
  // needed tile sizes from the input and output.

  // The tiles sizes we need to use for the output of the first transpose
  // are the permuted tiles sizes of the input. Note that these are
  // different, even in rank, compared to the tile sizes of the final shape of
  // the bitcast, so it's not possible to easily propagate them from the output.
  std::vector<int64_t> transpose1_tile_sizes =
      Permute(operand_storage_tile_sizes, trt->transpose1_dims);
  TensorValue normalized_input =
      trt->IsTranspose1Identity()
          ? input
          : EmitTiledTranspose(b, transpose1_tile_sizes,
                               llvm::to_vector(trt->transpose1_dims), input);

  // Like the first transpose above, the tile sizes after the second transpose
  // are a permutation (according to transpose2_dims) of the tile sizes of
  // the reshape. Since we know the tile sizes of the final transpose and need
  // the tile sizes of the reshape, we compute the tile sizes backwards, taking
  // the inverse permutation.
  std::vector<int64_t> reshape_tile_sizes =
      PermuteInverse(output_storage_tile_sizes, trt->transpose2_dims);
  TensorValue normalized_reshape;
  if (ShapeUtil::Equal(trt->transpose1_shape, trt->reshape_shape)) {
    normalized_reshape = normalized_input;
  } else {
    ABSL_ASSIGN_OR_RETURN(
        normalized_reshape,
        EmitTiledBroadcastedReshape(b, trt->reshape_shape, reshape_tile_sizes,
                                    normalized_input));
  }

  // The final transpose simply uses the tile sizes computed for the original
  // bitcast by the tiling analysis.
  return trt->IsTranspose2Identity()
             ? normalized_reshape
             : EmitTiledTranspose(b, output_storage_tile_sizes,
                                  llvm::to_vector(trt->transpose2_dims),
                                  normalized_reshape);
}

absl::Status EmitScanComputation(mlir::ImplicitLocOpBuilder& b,
                                 const HloInstruction* hlo_scan,
                                 const HloComputation* scan_computation,
                                 mlir::Operation* scan) {
  const auto* scan_instr = ::xla::Cast<HloScanInstruction>(hlo_scan);
  int num_operands = scan_instr->inputs().size();
  SmallVector<Type> result_tys;
  SmallVector<mlir::Location> locs;

  // The arguments to the scan combiner are (in_1, ..., in_N, acc_1, ...,
  // acc_N). First, add types for the inputs.
  for (int i = 0; i < num_operands; ++i) {
    const HloInstruction* input_hlo = hlo_scan->operand(i);
    ABSL_ASSIGN_OR_RETURN(
        Type input_elem_type,
        PrimitiveTypeToMlirType(b, input_hlo->shape().element_type()));
    Type input_tensor_type = mlir::RankedTensorType::get({}, input_elem_type);
    result_tys.push_back(input_tensor_type);
    locs.push_back(b.getLoc());
  }

  // Next, add types for the accumulators (initial values).
  for (int i = 0; i < num_operands; ++i) {
    const HloInstruction* init_hlo = hlo_scan->operand(num_operands + i);
    ABSL_ASSIGN_OR_RETURN(
        Type init_elem_type,
        PrimitiveTypeToMlirType(b, init_hlo->shape().element_type()));
    Type init_tensor_type = mlir::RankedTensorType::get({}, init_elem_type);
    result_tys.push_back(init_tensor_type);
    locs.push_back(b.getLoc());
  }

  mlir::Block* scanner =
      b.createBlock(&scan->getRegion(0), {}, result_tys, locs);
  b.setInsertionPointToStart(scanner);

  std::vector<const HloInstruction*> to_emit;
  absl::flat_hash_map<const HloInstruction*, TensorValue> region_values;
  for (const HloInstruction* instr :
       scan_computation->MakeInstructionPostOrder()) {
    if (instr->opcode() == HloOpcode::kParameter) {
      int parameter_number = instr->parameter_number();
      TF_RET_CHECK(parameter_number < num_operands * 2);
      auto argument =
          mlir::cast<TensorValue>(scanner->getArgument(parameter_number));

      if (!argument) {
        return Internal("Expected scanner argument to be a tensor.");
      }
      TF_RET_CHECK(region_values.insert({instr, argument}).second);
    } else {
      to_emit.push_back(instr);
    }
  }
  TF_RET_CHECK(!to_emit.empty());

  const HloInstruction* root_instr = scan_computation->root_instruction();
  if (root_instr->opcode() == HloOpcode::kTuple) {
    TF_RET_CHECK(to_emit.back() == root_instr);
    to_emit.pop_back();
  }

  auto status_or_result = EmitScope(b, to_emit, region_values);
  if (!status_or_result.ok()) {
    return status_or_result.status();
  }
  mlir::Value result = *status_or_result;

  SmallVector<Value> yielded_results;
  if (root_instr->opcode() == HloOpcode::kTuple) {
    for (const HloInstruction* operand : root_instr->operands()) {
      yielded_results.push_back(region_values[operand]);
    }
  } else {
    yielded_results.push_back(result);
    yielded_results.push_back(result);
  }

  stablehlo::ReturnOp::create(b, yielded_results);
  b.setInsertionPointAfter(scan);
  return absl::OkStatus();
}

// Returns `init` with the scan dimension re-inserted as a unit dimension, e.g.
// `tensor<16xf32>` -> `tensor<16x1xf32>` for a scan along dimension 1.
//
// The inits and carries of `xtile.scan` keep the scan dimension so that they
// have the same rank as the scan inputs and outputs. Rank-reduced carries would
// be rank-zero tensors for 1D scans, which Triton does not support, and the
// unit dimension lets the lowering broadcast a carry across a tile and extract
// the next carry from it without any rank changes.
TensorValue ExpandScanDim(mlir::ImplicitLocOpBuilder& b, TensorValue init,
                          int64_t scan_dim) {
  SmallVector<int64_t> shape(init.getType().getShape());
  shape.insert(shape.begin() + scan_dim, 1);
  auto type =
      mlir::RankedTensorType::get(shape, init.getType().getElementType());
  return mlir::cast<TensorValue>(
      mlir::stablehlo::ReshapeOp::create(b, type, init).getResult());
}

absl::StatusOr<std::vector<TensorValue>> EmitScan(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_hlo_scan) {
  auto& b = emitter_ctx.b();
  const HloScanInstruction& hlo_scan =
      *::xla::Cast<HloScanInstruction>(tiled_hlo_scan.hlo());

  int num_operands = hlo_scan.inputs().size();
  int64_t scan_dim = hlo_scan.scan_dimension();
  const TilingSpace& tiling_space = tiled_hlo_scan.tile().tiling_space();

  // TODO(b/390559452): Support variadic scans with multiple inputs and outputs.
  if (hlo_scan.inputs().size() != 1 || hlo_scan.num_carries() != 1) {
    return absl::UnimplementedError(
        "Only single-input, single-carry scan operations are currently "
        "supported "
        "in Triton emission.");
  }

  if (!IsAdditiveScanCombiner(*hlo_scan.to_apply())) {
    // Non-additive scans (e.g. min, max, product) require their respective
    // identity elements for out-of-bounds padding, which is not yet supported.
    return absl::UnimplementedError(
        "Only additive scans are supported in Triton.");
  }

  // TODO(b/390559452): Support complex-typed scans. Complex additive scans pass
  // the kAdd check above, but creating the neutral masking value below via
  // CreateConst with a float literal would LOG(FATAL) on complex element types.
  if (primitive_util::IsComplexType(
          hlo_scan.operand(0)->shape().element_type())) {
    return absl::UnimplementedError(
        "Complex-typed scan operations are not yet supported in Triton "
        "emission.");
  }

  const HloComputation* computation =
      emitter_ctx.fusion().fused_instructions_computation();
  const HloInstruction* root = computation->root_instruction();
  // Reject scans that are themselves the fusion root (returning the scan tuple
  // directly). In that case only the scan output buffer is written below, while
  // the carry output buffer would be left uninitialized, silently corrupting
  // results. Supported cases feed the output through a GetTupleElement.
  if (root == &hlo_scan) {
    return absl::UnimplementedError(
        "Scan as the fusion root instruction is not yet supported in Triton "
        "emission.");
  }
  // TODO(b/390559452): Handle multiple outputs beyond index 0 once variadic
  // scans are supported.
  for (const HloInstruction* user : hlo_scan.users()) {
    if (user->opcode() != HloOpcode::kGetTupleElement ||
        user->tuple_index() != 0) {
      return absl::UnimplementedError(
          "Only extracting scan output (tuple index 0) is currently "
          "supported.");
    }
  }

  if (!tiled_hlo_scan.hlo_regions().empty()) {
    // Tiled scan with scf.for loop across the scan dimension.
    if (emitter_ctx.open_scan_loop()) {
      return absl::UnimplementedError(
          "Only one tiled scan per fusion is currently supported.");
    }
    const auto& dim_info = tiling_space.GetDimensionInfo(hlo_scan, scan_dim);
    int64_t scan_dim_size = dim_info.dimension_size;
    int64_t tile_size = *dim_info.tile_size;
    int64_t loop_count = CeilOfRatio(scan_dim_size, tile_size);

    SmallVector<Value> inits;
    for (int i = 0; i < num_operands; ++i) {
      inits.push_back(
          ExpandScanDim(b,
                        emitter_ctx.TiledHloToTensorValue(
                            *tiled_hlo_scan.operand(num_operands + i)),
                        scan_dim));
    }

    Value zero = MakeIndex(b, 0);
    Value upper = MakeIndex(b, loop_count);
    Value one = MakeIndex(b, 1);
    auto for_op = mlir::scf::ForOp::create(b, zero, upper, one, inits);
    b.setInsertionPointToStart(for_op.getBody());

    Value iv = for_op.getInductionVar();
    Value tile_idx = iv;
    if (hlo_scan.is_reverse()) {
      Value max_tile = MakeIndex(b, loop_count - 1);
      tile_idx = arith::SubIOp::create(b, max_tile, iv);
    }
    ABSL_ASSIGN_OR_RETURN(ScopedMapBinding<SequentialDimValueMap> iv_binding,
                     emitter_ctx.MapSymbolIdToSequentialDimValueScoped(
                         dim_info.id, tile_idx, Interval{0, loop_count - 1}));

    const auto& input_region = tiled_hlo_scan.hlo_regions().front();
    ABSL_ASSIGN_OR_RETURN(
        std::vector<TensorValue> input_results,
        EmitTiledComputation(emitter_ctx, input_region, input_region.roots()));

    SmallVector<Value> masked_inputs;
    SmallVector<Value> current_carries;
    SmallVector<Type> carry_types;
    SmallVector<Type> output_types;

    Value tile_idx_i32 = Cast(b, tile_idx, b.getI32Type());

    for (int i = 0; i < num_operands; ++i) {
      TensorValue input_tile = input_results[i];
      Value current_carry = for_op.getRegionIterArgs()[i];
      current_carries.push_back(current_carry);
      carry_types.push_back(current_carry.getType());
      output_types.push_back(input_tile.getType());

      auto init_type = mlir::cast<mlir::ShapedType>(inits[i].getType());
      mlir::Value neutral_value =
          CreateConst(b, init_type.getElementType(), 0.0f);
      ABSL_ASSIGN_OR_RETURN(input_tile,
                       MaskOperand(b, *input_region.roots()[i], input_tile,
                                   tile_idx_i32, scan_dim, neutral_value));
      masked_inputs.push_back(input_tile);
    }

    auto scan = xtile::ScanOp::create(b, output_types, carry_types,
                                      masked_inputs, current_carries, scan_dim,
                                      tile_size, hlo_scan.is_reverse());

    ABSL_RETURN_IF_ERROR(
        EmitScanComputation(b, &hlo_scan, hlo_scan.to_apply(), scan));

    emitter_ctx.SetOpenScanLoop(for_op, scan.getCarries(),
                                std::move(iv_binding));

    std::vector<TensorValue> results;
    results.reserve(scan.getOutputs().size());
    for (auto output : scan.getOutputs()) {
      results.push_back(mlir::cast<TensorValue>(output));
    }
    return results;
  }

  // Untiled scan path (tile covers entire dimension).
  SmallVector<Value> inputs;
  SmallVector<Value> inits;
  SmallVector<Type> carry_types;
  SmallVector<Type> output_types;

  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> unpadded_tile_sizes,
                   tiled_hlo_scan.operand(0)->tile().GetStaticTileSizes());
  if (int64_t scan_dim_size = hlo_scan.operand(0)->shape().dimensions(scan_dim);
      unpadded_tile_sizes[scan_dim] < scan_dim_size) {
    return Internal(
        "Scan %s is tiled with size %d along its scan dimension of size %d "
        "without a loop over the scan dimension.",
        hlo_scan.name(), unpadded_tile_sizes[scan_dim], scan_dim_size);
  }

  for (int i = 0; i < num_operands; ++i) {
    const TiledHloInstruction* input_operand = tiled_hlo_scan.operand(i);

    TensorValue input = emitter_ctx.TiledHloToTensorValue(*input_operand);

    llvm::SmallVector<int64_t> mask_dim_bounds;
    mask_dim_bounds.reserve(unpadded_tile_sizes.size());
    for (auto [idx, dim_size] : llvm::enumerate(unpadded_tile_sizes)) {
      if (idx == hlo_scan.scan_dimension()) {
        mask_dim_bounds.push_back(hlo_scan.operand(0)->shape().dimensions(idx));
      } else {
        mask_dim_bounds.push_back(input.getType().getDimSize(idx));
      }
    }
    TensorValue init_tensor =
        ExpandScanDim(b,
                      emitter_ctx.TiledHloToTensorValue(
                          *tiled_hlo_scan.operand(num_operands + i)),
                      scan_dim);
    mlir::Value neutral_value =
        CreateConst(b, init_tensor.getType().getElementType(), 0.0f);

    input = mlir::cast<TensorValue>(
        b.createOrFold<xtile::MaskOp>(input, mask_dim_bounds, neutral_value));

    inputs.push_back(input);
    inits.push_back(init_tensor);
    carry_types.push_back(init_tensor.getType());
    output_types.push_back(input.getType());
  }

  auto scan = xtile::ScanOp::create(
      b, output_types, carry_types, inputs, inits, hlo_scan.scan_dimension(),
      unpadded_tile_sizes[hlo_scan.scan_dimension()], hlo_scan.is_reverse());

  ABSL_RETURN_IF_ERROR(EmitScanComputation(b, &hlo_scan, hlo_scan.to_apply(), scan));

  std::vector<TensorValue> results;
  for (auto output : scan.getOutputs()) {
    results.push_back(mlir::cast<TensorValue>(output));
  }
  return results;
}

// Permutations to reduce in physical order and restore logical order.
struct ReduceLayoutPermutation {
  SmallVector<int64_t> input_perm;       // logical -> physical
  SmallVector<int64_t> reduce_dims;      // reduction dims in physical order
  std::vector<int64_t> output_inv_perm;  // physical output -> logical output
};

ReduceLayoutPermutation IdentityReduceLayoutPermutation(
    const HloReduceInstruction& reduce_hlo, const Shape& input_shape) {
  ReduceLayoutPermutation result;
  int64_t input_rank = input_shape.dimensions().size();
  result.input_perm.resize(input_rank);
  absl::c_iota(result.input_perm, 0);
  result.reduce_dims.assign(reduce_hlo.dimensions().begin(),
                            reduce_hlo.dimensions().end());
  result.output_inv_perm.resize(input_rank - result.reduce_dims.size());
  absl::c_iota(result.output_inv_perm, 0);
  return result;
}

ReduceLayoutPermutation ComputeReduceLayoutPermutation(
    const HloReduceInstruction& reduce_hlo, const Shape& input_shape) {
  ReduceLayoutPermutation result;
  absl::Span<const int64_t> minor_to_major =
      input_shape.layout().minor_to_major();
  result.input_perm.assign(minor_to_major.rbegin(), minor_to_major.rend());

  std::vector<int64_t> inv_input_perm = InversePermutation(result.input_perm);
  for (int64_t dim : reduce_hlo.dimensions()) {
    result.reduce_dims.push_back(inv_input_perm[dim]);
  }
  absl::c_sort(result.reduce_dims);

  Shape reduced_shape =
      ShapeUtil::DeleteDimensions(reduce_hlo.dimensions(), input_shape);
  result.output_inv_perm =
      LayoutUtil::MakeLogicalToPhysical(reduced_shape.layout());
  return result;
}

TensorValue MaybeTransposeTensor(ImplicitLocOpBuilder& b, TensorValue value,
                                 llvm::ArrayRef<int64_t> perm) {
  if (IsIdentityPermutation(perm)) {
    return value;
  }
  return mlir::cast<TensorValue>(
      stablehlo::TransposeOp::create(b, value, b.getDenseI64ArrayAttr(perm))
          .getResult());
}

absl::StatusOr<EmittedResults> EmitStablehloReduceInPhysicalOrder(
    ImplicitLocOpBuilder& b, const HloReduceInstruction& reduce_hlo,
    mlir::ValueRange inputs, mlir::ValueRange init_values,
    const ReduceLayoutPermutation& layout_perm) {
  stablehlo::ReduceOp reduction = stablehlo::ReduceOp::create(
      b, inputs, init_values, layout_perm.reduce_dims);
  ABSL_RETURN_IF_ERROR(EmitReduceComputation(b, reduce_hlo.to_apply(), reduction));
  EmittedResults results;
  for (Value result : reduction.getResults()) {
    results.push_back(MaybeTransposeTensor(b, mlir::cast<TensorValue>(result),
                                           layout_perm.output_inv_perm));
  }
  return results;
}

absl::StatusOr<EmittedResults> EmitReduceWithNoRegion(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_hlo) {
  ImplicitLocOpBuilder& b = emitter_ctx.b();
  const HloReduceInstruction& reduce_hlo =
      *::xla::Cast<HloReduceInstruction>(tiled_hlo.hlo());
  const int64_t num_inputs = reduce_hlo.input_count();
  const Shape& input_shape = tiled_hlo.operand(0)->hlo()->shape();
  // Work around Triton not supporting explicit layouts for accumulators on GPU.
  ReduceLayoutPermutation layout_perm =
      emitter_ctx.is_cpu()
          ? IdentityReduceLayoutPermutation(reduce_hlo, input_shape)
          : ComputeReduceLayoutPermutation(reduce_hlo, input_shape);
  SmallVector<Value> input_values;
  SmallVector<Value> init_values;
  for (int64_t i = 0; i < num_inputs; ++i) {
    const TiledHloInstruction* tiled_input = tiled_hlo.operand(i);
    ABSL_ASSIGN_OR_RETURN(llvm::SmallVector<int64_t> mask_dim_bounds,
                     tiled_input->tile().GetStaticTileSizes());
    for (int64_t reduce_dim : reduce_hlo.dimensions()) {
      mask_dim_bounds[reduce_dim] =
          tiled_input->hlo()->shape().dimensions(reduce_dim);
    }
    TensorValue init_value =
        emitter_ctx.TiledHloToTensorValue(*tiled_hlo.operand(num_inputs + i));
    mlir::Value neutral_value = mlir::tensor::ExtractOp::create(b, init_value);
    TensorValue masked = mlir::cast<TensorValue>(b.createOrFold<xtile::MaskOp>(
        emitter_ctx.TiledHloToTensorValue(*tiled_input), mask_dim_bounds,
        neutral_value));
    input_values.push_back(
        MaybeTransposeTensor(b, masked, layout_perm.input_perm));
    init_values.push_back(init_value);
  }
  return EmitStablehloReduceInPhysicalOrder(b, reduce_hlo, input_values,
                                            init_values, layout_perm);
}

// Emits a single element-wise accumulation step by binding the reduction
// combiner parameters (the accumulators, followed by the input tiles) to their
// concrete MLIR values and executing the combiner computation. Returns one
// value per reduce input.
absl::StatusOr<mlir::scf::ValueVector> EmitCombinerStep(
    mlir::ImplicitLocOpBuilder& b, const HloReduceInstruction& reduce_hlo,
    mlir::ValueRange acc_values, absl::Span<const TensorValue> input_tiles) {
  absl::flat_hash_map<const HloInstruction*, TensorValue> region_values;
  std::vector<const HloInstruction*> to_emit;
  const HloComputation* combiner = reduce_hlo.to_apply();
  to_emit.reserve(combiner->instruction_count() - combiner->num_parameters());
  int64_t num_inputs = reduce_hlo.input_count();

  for (const HloInstruction* instr : combiner->MakeInstructionPostOrder()) {
    if (instr->opcode() != HloOpcode::kParameter) {
      to_emit.push_back(instr);
      continue;
    }
    int64_t parameter_number = instr->parameter_number();
    region_values[instr] =
        parameter_number < num_inputs
            ? mlir::cast<TensorValue>(acc_values[parameter_number])
            : input_tiles[parameter_number - num_inputs];
  }
  ABSL_RETURN_IF_ERROR(EmitScope(b, to_emit, region_values).status());
  return GetComputationResults(*combiner, region_values);
}

// We perform tiled reduction by accumulating partial reduction results
// element-wise across tiles along the reduction dimension, and then
// performing a final reduction on the accumulated tile. A variadic reduction
// carries one accumulator per input.
absl::StatusOr<EmittedResults> EmitReduceWithRegion(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_hlo) {
  TF_RET_CHECK(tiled_hlo.hlo_regions().size() == 1)
      << "Expected exactly one HLO region in tiled reduction instruction: "
      << tiled_hlo.hlo()->ToString();

  auto& b = emitter_ctx.b();
  const HloReduceInstruction& reduce_hlo =
      *::xla::Cast<HloReduceInstruction>(tiled_hlo.hlo());
  const int64_t num_inputs = reduce_hlo.input_count();
  const llvm::ArrayRef<const TiledHloInstruction*> tiled_inputs =
      tiled_hlo.operands().take_front(num_inputs);

  const Shape& input_shape = tiled_inputs[0]->hlo()->shape();
  // Work around Triton not supporting explicit layouts for accumulators on GPU.
  ReduceLayoutPermutation layout_perm =
      emitter_ctx.is_cpu()
          ? IdentityReduceLayoutPermutation(reduce_hlo, input_shape)
          : ComputeReduceLayoutPermutation(reduce_hlo, input_shape);

  // N.B.: Our implementation initializes the loop accumulators using the HLO's
  // reduction initial values. This assumes that folding an initial value in
  // more than once does not change the result (e.g. 0.0 for add, any value for
  // max or argmax). While this is almost always true in practice, it will
  // produce incorrect results otherwise (e.g. `reduce(p0, init=1.0),
  // to_apply=add`), because the initial values get applied multiple times
  // across tiled loop steps and the final reduction.
  SmallVector<Value> init_values;
  SmallVector<Value> neutral_values;
  SmallVector<Value> accumulators;
  for (int64_t i = 0; i < num_inputs; ++i) {
    init_values.push_back(
        emitter_ctx.TiledHloToTensorValue(*tiled_hlo.operand(num_inputs + i)));
    neutral_values.push_back(
        mlir::tensor::ExtractOp::create(b, init_values.back()));
    ABSL_ASSIGN_OR_RETURN(llvm::SmallVector<int64_t> input_tile_shape,
                     tiled_inputs[i]->tile().GetStaticTileSizes());
    // Triton lays out loop accumulators in default major-to-minor order, so
    // permute them (and the inputs below) to physical order for optimal
    // performance.
    accumulators.push_back(
        xtile::Splat(b, neutral_values.back(),
                     Permute(input_tile_shape, layout_perm.input_perm)));
  }

  SmallVector<int64_t> sequential_dim_ids =
      GetSequentialDimIds(*tiled_hlo.hlo());
  ABSL_ASSIGN_OR_RETURN(
      SmallVector<int64_t> loop_iteration_counts,
      GetSequentialLoopIterationCounts(tiled_hlo, sequential_dim_ids));
  TF_RET_CHECK(!loop_iteration_counts.empty())
      << "Expected at least one loop iteration count for reduce";

  SmallVector<mlir::Value> lbs, ubs, steps;
  lbs.reserve(sequential_dim_ids.size());
  ubs.reserve(sequential_dim_ids.size());
  steps.reserve(sequential_dim_ids.size());
  for (int64_t count : loop_iteration_counts) {
    lbs.push_back(MakeIndex(b, 0));
    ubs.push_back(MakeIndex(b, count));
    steps.push_back(MakeIndex(b, 1));
  }

  absl::Status loop_nest_status = absl::OkStatus();
  mlir::scf::LoopNest loop_nest = mlir::scf::buildLoopNest(
      b, b.getLoc(), lbs, ubs, steps,
      /*iterArgs=*/mlir::ValueRange(accumulators),
      [&](mlir::OpBuilder& loop_builder, mlir::Location loc,
          mlir::ValueRange ivs,
          mlir::ValueRange iter_args) -> mlir::scf::ValueVector {
        auto body = [&]() -> absl::StatusOr<mlir::scf::ValueVector> {
          mlir::ImplicitLocOpBuilder nested_b(loc, loop_builder);

          std::vector<ScopedMapBinding<SequentialDimValueMap>> iv_bindings;
          iv_bindings.reserve(sequential_dim_ids.size());
          for (int i = 0; i < sequential_dim_ids.size(); ++i) {
            // Fully tiled dimensions were already bound to 0 by
            // EmitFullyTiledSequentialDimensions. Their single-trip loop is
            // kept so that masking below is handled uniformly.
            if (loop_iteration_counts[i] == 1) {
              continue;
            }
            const TilingSpace::DimensionInfo& dim_info =
                tiled_hlo.tile().tiling_space().GetDimensionInfo(
                    *tiled_hlo.hlo(), sequential_dim_ids[i]);
            ABSL_ASSIGN_OR_RETURN(ScopedMapBinding<SequentialDimValueMap> iv_binding,
                             emitter_ctx.MapSymbolIdToSequentialDimValueScoped(
                                 dim_info.id, ivs[i],
                                 Interval{0, loop_iteration_counts[i] - 1}));
            iv_bindings.push_back(std::move(iv_binding));
          }

          ABSL_ASSIGN_OR_RETURN(
              std::vector<TensorValue> input_tiles,
              EmitTiledComputation(emitter_ctx, tiled_hlo.hlo_regions().front(),
                                   tiled_inputs));
          TF_RET_CHECK(input_tiles.size() == num_inputs)
              << "EmitTiledComputation returned " << input_tiles.size()
              << " results for " << num_inputs << " reduce inputs";

          for (int i = 0; i < sequential_dim_ids.size(); ++i) {
            int64_t reduce_dim = reduce_hlo.dimensions()[i];
            mlir::Value iv_i32 = Cast(nested_b, ivs[i], nested_b.getI32Type());
            for (int64_t k = 0; k < num_inputs; ++k) {
              ABSL_ASSIGN_OR_RETURN(
                  input_tiles[k],
                  MaskOperand(nested_b, *tiled_inputs[k], input_tiles[k],
                              iv_i32, reduce_dim, neutral_values[k]));
            }
          }

          for (int64_t k = 0; k < num_inputs; ++k) {
            input_tiles[k] = MaybeTransposeTensor(nested_b, input_tiles[k],
                                                  layout_perm.input_perm);
          }

          return EmitCombinerStep(nested_b, reduce_hlo, iter_args, input_tiles);
        };

        absl::StatusOr<mlir::scf::ValueVector> result = body();
        if (!result.ok()) {
          loop_nest_status.Update(result.status());
          return mlir::scf::ValueVector(iter_args.begin(), iter_args.end());
        }
        return *result;
      });

  ABSL_RETURN_IF_ERROR(loop_nest_status);
  return EmitStablehloReduceInPhysicalOrder(b, reduce_hlo, loop_nest.results,
                                            init_values, layout_perm);
}

// Emits a tiled reduction instruction, dispatching to loop-tiled reduction or
// flat (untiled) reduction based on region configuration. Returns one result
// per reduce input.
absl::StatusOr<EmittedResults> EmitReduce(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_hlo) {
  if (!CombinerResultsUseAccumulatorAndInput(*tiled_hlo.hlo()->to_apply())) {
    return absl::InvalidArgumentError(
        "Each result of the reduction computation has to depend on an "
        "accumulator and an input.");
  }
  return tiled_hlo.hlo_regions().empty()
             ? EmitReduceWithNoRegion(emitter_ctx, tiled_hlo)
             : EmitReduceWithRegion(emitter_ctx, tiled_hlo);
}

// Returns `parent`'s already-emitted `operand_index` when `parent` has no
// nested region, or emits its single nested region rooted at that operand.
absl::StatusOr<TensorValue> EmitOperandOrSingleRegion(
    EmitterContext& emitter_ctx, const TiledHloInstruction& parent,
    int64_t operand_index) {
  if (parent.hlo_regions().empty()) {
    return emitter_ctx.TiledHloToTensorValue(*parent.operand(operand_index));
  }
  TF_RET_CHECK(parent.hlo_regions().size() == 1);
  ABSL_ASSIGN_OR_RETURN(
      std::vector<TensorValue> region_results,
      EmitTiledComputation(emitter_ctx, parent.hlo_regions().front(),
                           {parent.operand(operand_index)}));
  TF_RET_CHECK(region_results.size() == 1);
  return region_results.front();
}

// Splits `idx_tensor` along `index_vector_dim` into `num_indices` tensors of
// shape `padded_batch_dims` (or rank-0 tensors when `padded_batch_dims` is
// empty).
SmallVector<Value> ExtractIndexComponents(ImplicitLocOpBuilder& b,
                                          TensorValue idx_tensor,
                                          int64_t index_vector_dim,
                                          int64_t num_indices,
                                          ArrayRef<int64_t> padded_batch_dims) {
  if (num_indices == 1) {
    if (idx_tensor.getType().getShape() != padded_batch_dims) {
      idx_tensor = ReshapeTo(b, idx_tensor, padded_batch_dims);
    }
    return {idx_tensor};
  }
  ArrayRef<int64_t> idx_shape = idx_tensor.getType().getShape();
  SmallVector<int64_t> starts(idx_shape.size(), 0);
  SmallVector<int64_t> limits(idx_shape.begin(), idx_shape.end());
  SmallVector<int64_t> strides(idx_shape.size(), 1);
  SmallVector<Value> components;
  components.reserve(num_indices);
  SmallVector<int64_t> slice_shape(idx_shape.begin(), idx_shape.end());
  slice_shape[index_vector_dim] = 1;
  auto slice_type = mlir::RankedTensorType::get(
      slice_shape, idx_tensor.getType().getElementType());
  for (int64_t k = 0; k < num_indices; ++k) {
    starts[index_vector_dim] = k;
    limits[index_vector_dim] = k + 1;
    auto slice = stablehlo::SliceOp::create(b, slice_type, idx_tensor, starts,
                                            limits, strides);
    components.push_back(ReshapeTo(
        b, mlir::cast<TensorValue>(slice.getResult()), padded_batch_dims));
  }
  return components;
}

// Emits a tiled gather by reading the operand directly for unbatched (scalar)
// indices or wrapping the producer region in a single `xtile.batch` over the
// index-tensor batch dimensions, then restoring the gather output shape and
// dimension order.
absl::StatusOr<TensorValue> EmitGather(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_gather) {
  const auto* gather = xla::Cast<HloGatherInstruction>(tiled_gather.hlo());
  if (!IsExperimentalTilingOptionEnabled(
          *gather, DebugOptions::EXPERIMENTAL_TILING_OPTION_GATHER)) {
    return absl::UnimplementedError(
        "Gather codegen requires xla_experimental_tiling_options=gather.");
  }
  auto& b = emitter_ctx.b();
  const GatherDimensionNumbers& dnums = gather->gather_dimension_numbers();
  const OpTile& src_tile = tiled_gather.operand(0)->tile();
  const OpTile& idx_tile = tiled_gather.operand(1)->tile();
  const TilingSpace& space = tiled_gather.tile().tiling_space();

  absl::Span<const TilingSpace::RTVarInfo* const> rt_infos =
      space.GetRTVarInfos(*gather, /*operand_id=*/1);
  TF_RET_CHECK(!rt_infos.empty())
      << "Missing RTVarInfo for gather " << gather->ToString();
  TF_RET_CHECK(static_cast<int64_t>(rt_infos.size()) ==
               dnums.start_index_map_size())
      << "RTVarInfo count mismatch for gather " << gather->ToString();
  const int64_t num_indices = rt_infos.size();
  const int64_t index_vector_dim = dnums.index_vector_dim();

  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> indices_sizes,
                   idx_tile.GetStaticTileSizes());
  SmallVector<int64_t> batch_dims;
  batch_dims.reserve(indices_sizes.size());
  for (auto [d, size] : llvm::enumerate(indices_sizes)) {
    if (static_cast<int64_t>(d) == index_vector_dim) {
      // `GetFullDimTile` rounds the tile size up to a power of 2 while keeping
      // the logical upper bound at `num_indices`.
      TF_RET_CHECK(size >= num_indices)
          << "Expected full index_vector_dim tile in " << gather->ToString();
      continue;
    }
    batch_dims.push_back(size);
  }
  SmallVector<int64_t> padded_batch_dims = GetPaddedTileSizes(batch_dims);
  const int64_t num_batch = batch_dims.size();

  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> src_logical_shape,
                   src_tile.GetStaticTileSizes());
  SmallVector<int64_t> src_padded_shape = GetPaddedTileSizes(src_logical_shape);
  ABSL_ASSIGN_OR_RETURN(
      Type src_elem_type,
      PrimitiveTypeToMlirType(
          b, tiled_gather.operand(0)->hlo()->shape().element_type()));
  auto src_type = mlir::RankedTensorType::get(src_padded_shape, src_elem_type);

  TensorValue src;
  if (tiled_gather.hlo_regions().empty()) {
    TF_RET_CHECK(num_batch == 0 && num_indices == 1);
    ABSL_ASSIGN_OR_RETURN(src, EmitOperandOrSingleRegion(emitter_ctx, tiled_gather,
                                                    /*operand_index=*/0));
    TF_RET_CHECK(src.getType() == src_type);
  } else {
    TensorValue idx_tensor =
        emitter_ctx.TiledHloToTensorValue(*tiled_gather.operand(1));
    Type idx_elem_type = idx_tensor.getType().getElementType();
    if (num_indices > 1) {
      ArrayRef<int64_t> idx_shape = idx_tensor.getType().getShape();
      TF_RET_CHECK(index_vector_dim < static_cast<int64_t>(idx_shape.size()) &&
                   idx_shape[index_vector_dim] >= num_indices);
    }
    SmallVector<Value> cur_indices = ExtractIndexComponents(
        b, idx_tensor, index_vector_dim, num_indices, padded_batch_dims);

    xtile::BatchOp batch_op;
    if (num_batch == 0) {
      for (Value& cur_idx : cur_indices) {
        cur_idx = mlir::tensor::ExtractOp::create(b, cur_idx);
      }
    } else {
      SmallVector<int64_t> res_shape(padded_batch_dims);
      llvm::append_range(res_shape, src_padded_shape);
      auto res_type = mlir::RankedTensorType::get(res_shape, src_elem_type);
      batch_op = xtile::BatchOp::create(b, mlir::TypeRange{res_type},
                                        mlir::ValueRange{cur_indices},
                                        b.getDenseI64ArrayAttr(batch_dims));
      SmallVector<Type> arg_types(num_batch + num_indices, idx_elem_type);
      std::fill_n(arg_types.begin(), num_batch, b.getIndexType());
      SmallVector<mlir::Location> arg_locs(num_batch + num_indices, b.getLoc());
      mlir::Block* body =
          b.createBlock(&batch_op.getBody(), {}, arg_types, arg_locs);
      b.setInsertionPointToStart(body);
      for (int64_t k = 0; k < num_indices; ++k) {
        cur_indices[k] = body->getArgument(num_batch + k);
      }
    }

    {
      SmallVector<ScopedMapBinding<ScalarRTVarMap>> rt_bindings;
      rt_bindings.reserve(num_indices);
      for (auto [rt_info, cur_idx] : llvm::zip(rt_infos, cur_indices)) {
        ABSL_ASSIGN_OR_RETURN(ScopedMapBinding<ScalarRTVarMap> rt_binding,
                         emitter_ctx.BindScalarRTVarScoped(
                             rt_info->id + space.num_dimensions(), cur_idx,
                             rt_info->bounds));
        rt_bindings.push_back(std::move(rt_binding));
      }
      ABSL_ASSIGN_OR_RETURN(src, EmitOperandOrSingleRegion(emitter_ctx, tiled_gather,
                                                      /*operand_index=*/0));
      TF_RET_CHECK(src.getType() == src_type);
    }
    if (batch_op) {
      xtile::YieldOp::create(b, ValueRange{src});
      b.setInsertionPointAfter(batch_op);
      src = mlir::cast<TensorValue>(batch_op.getResult(0));
    }
  }

  // `src` has shape `[padded_batch_dims..., src_padded_shape...]`. Drop
  // `collapsed_slice_dims` (all size 1) and permute batch and offset dims into
  // the gather output order.
  llvm::ArrayRef<int64_t> src_shape = src.getType().getShape();
  SmallVector<int64_t> uncollapsed_shape(src_shape.begin(),
                                         src_shape.begin() + num_batch);
  int64_t collapsed_idx = 0;
  for (int64_t op_dim = 0; op_dim < src_tile.num_dim_tiles(); ++op_dim) {
    if (collapsed_idx < dnums.collapsed_slice_dims_size() &&
        dnums.collapsed_slice_dims(collapsed_idx) == op_dim) {
      TF_RET_CHECK(src_shape[num_batch + op_dim] == 1);
      ++collapsed_idx;
      continue;
    }
    uncollapsed_shape.push_back(src_shape[num_batch + op_dim]);
  }

  TensorValue cur = src;
  if (src_shape != ArrayRef<int64_t>(uncollapsed_shape)) {
    cur = ReshapeTo(b, cur, uncollapsed_shape);
  }

  const int64_t out_rank = gather->shape().dimensions().size();
  TF_RET_CHECK(static_cast<int64_t>(uncollapsed_shape.size()) == out_rank);
  SmallVector<int64_t> perm;
  perm.reserve(out_rank);
  SmallVector<int64_t> out_shape;
  out_shape.reserve(out_rank);
  int64_t next_batch = 0;
  int64_t next_offset = 0;
  bool is_identity = true;
  for (int64_t out_dim = 0; out_dim < out_rank; ++out_dim) {
    int64_t src_dim = 0;
    if (next_offset < dnums.offset_dims_size() &&
        dnums.offset_dims(next_offset) == out_dim) {
      src_dim = num_batch + next_offset++;
    } else {
      TF_RET_CHECK(next_batch < num_batch);
      src_dim = next_batch++;
    }
    if (src_dim != out_dim) {
      is_identity = false;
    }
    perm.push_back(src_dim);
    out_shape.push_back(uncollapsed_shape[src_dim]);
  }
  if (!is_identity) {
    cur = EmitTranspose(b, out_shape, perm, cur);
  }
  return cur;
}

Value CombineMask(ImplicitLocOpBuilder& b, Value existing, Value new_mask) {
  return existing ? arith::AndIOp::create(b, existing, new_mask).getResult()
                  : new_mask;
}

bool IsNeutralInitValue(const HloComputation& to_apply,
                        const HloInstruction& init_hlo) {
  if (!init_hlo.IsConstant() ||
      !ShapeUtil::IsEffectiveScalar(init_hlo.shape())) {
    return false;
  }
  std::optional<ReductionKind> kind = MatchReductionComputation(&to_apply);
  if (!kind.has_value()) {
    return false;
  }
  std::optional<Literal> identity =
      GetReductionIdentity(*kind, init_hlo.shape().element_type());
  return identity.has_value() && init_hlo.literal() == *identity;
}

// Masks padded non-power-of-two window batch positions and out-of-bounds
// padded input coordinates with `init_value` right before reduction so fused
// elementwise producers (e.g. exp(0) = 1) cannot pollute the result.
absl::StatusOr<TensorValue> MaskReduceWindowInput(
    EmitterContext& emitter_ctx, const HloReduceWindowInstruction& rw,
    const OpTile& output_tile, ArrayRef<int64_t> batch_counts,
    TensorValue input, TensorValue init_value) {
  ImplicitLocOpBuilder& b = emitter_ctx.b();
  ArrayRef<int64_t> input_shape = input.getType().getShape();
  const int64_t num_batch = batch_counts.size();
  const int64_t output_rank = output_tile.num_dim_tiles();
  Type i32_type = b.getI32Type();

  Value combined_mask;
  // Mask padded window batch positions (when window size is not a power of 2).
  for (int64_t k = 0; k < num_batch; ++k) {
    int64_t b_size = input_shape[k];
    if (batch_counts[k] < b_size) {
      Value ub_const = CreateConst(b, i32_type, batch_counts[k], {b_size});
      TensorValue valid_1d = mlir::cast<TensorValue>(
          arith::CmpIOp::create(b, arith::CmpIPredicate::slt,
                                Iota(b, static_cast<int32_t>(b_size)), ub_const)
              .getResult());
      TensorValue valid = xtile::BroadcastInDims(b, valid_1d, input_shape, {k});
      combined_mask = CombineMask(b, combined_mask, valid);
    }
  }

  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> out_strides,
                   output_tile.GetStaticTileStrides());
  auto add_axis_offset = [&](Value coord, int64_t axis, int64_t step,
                             Type coord_elem_type) {
    int64_t axis_size = input_shape[axis];
    if (axis_size <= 1) {
      return coord;
    }
    // Emit `Iota` in `i32` before casting because `LowerIotaToMakeRange` only
    // accepts signless `i32`.
    TensorValue range = mlir::cast<TensorValue>(
        Cast(b, Iota(b, static_cast<int32_t>(axis_size)), coord_elem_type));
    if (step != 1) {
      range = mlir::cast<TensorValue>(
          arith::MulIOp::create(
              b, range, CreateConst(b, coord_elem_type, step, {axis_size}))
              .getResult());
    }
    TensorValue bcast = xtile::BroadcastInDims(b, range, input_shape, {axis});
    return arith::AddIOp::create(b, coord, bcast).getResult();
  };

  constexpr Interval kI32Range{std::numeric_limits<int32_t>::min(),
                               std::numeric_limits<int32_t>::max()};
  int64_t next_batch = 0;
  for (int64_t d = 0; d < output_rank; ++d) {
    const WindowDimension& window_dim = rw.window().dimensions(d);
    std::optional<int64_t> this_batch =
        window_dim.size() > 1 ? std::optional<int64_t>(next_batch++)
                              : std::nullopt;
    if (window_dim.padding_low() == 0 && window_dim.padding_high() == 0) {
      continue;
    }
    const int64_t in_dim_size = rw.inputs()[0]->shape().dimensions(d);
    const int64_t low_valid =
        window_dim.padding_low() < 0 ? -window_dim.padding_low() : 0;
    const int64_t high_valid =
        window_dim.padding_high() < 0
            ? std::max<int64_t>(0, in_dim_size + window_dim.padding_high())
            : in_dim_size;

    SymbolicExpr base_expr =
        (output_tile.dim_tiles()[d].offset * window_dim.stride() -
         window_dim.padding_low())
            .Canonicalize();
    ABSL_ASSIGN_OR_RETURN(SmallVector<Value> base_vals,
                     emitter_ctx.EvaluateTilingParameters(
                         {base_expr}, output_tile.constraints()));

    int64_t spatial_size = input_shape[num_batch + d];
    int64_t w_size = this_batch.has_value() ? input_shape[*this_batch] : 1;
    Interval step_interval = Interval{out_strides[d], out_strides[d]} *
                             Interval{window_dim.stride(), window_dim.stride()};
    Interval spatial_offset = Interval{0, spatial_size - 1} * step_interval;
    Interval window_offset =
        Interval{0, w_size - 1} *
        Interval{window_dim.window_dilation(), window_dim.window_dilation()};
    std::optional<Interval> base_range = GetRange(base_vals[0]);
    bool fits_in_i32 =
        base_range.has_value() && base_range->IsFeasible() &&
        kI32Range.Contains(low_valid) && kI32Range.Contains(high_valid) &&
        kI32Range.Contains(*base_range) &&
        (spatial_size <= 1 || (kI32Range.Contains(step_interval) &&
                               kI32Range.Contains(spatial_offset))) &&
        (w_size <= 1 || (kI32Range.Contains(window_dim.window_dilation()) &&
                         kI32Range.Contains(window_offset))) &&
        kI32Range.Contains(*base_range + spatial_offset) &&
        kI32Range.Contains(*base_range + spatial_offset + window_offset);
    Type coord_elem_type = fits_in_i32 ? i32_type : b.getI64Type();

    Value coord =
        xtile::Splat(b, Cast(b, base_vals[0], coord_elem_type), input_shape);
    coord =
        add_axis_offset(coord, num_batch + d,
                        out_strides[d] * window_dim.stride(), coord_elem_type);
    if (this_batch.has_value()) {
      coord = add_axis_offset(coord, *this_batch, window_dim.window_dilation(),
                              coord_elem_type);
    }

    Value ge_low = arith::CmpIOp::create(
        b, arith::CmpIPredicate::sge, coord,
        CreateConst(b, coord_elem_type, low_valid, input_shape));
    Value lt_high = arith::CmpIOp::create(
        b, arith::CmpIPredicate::slt, coord,
        CreateConst(b, coord_elem_type, high_valid, input_shape));
    combined_mask = CombineMask(b, combined_mask,
                                arith::AndIOp::create(b, ge_low, lt_high));
  }

  if (!combined_mask) {
    return input;
  }
  TensorValue init_bcast = xtile::Splat(b, init_value, input_shape);
  return mlir::cast<TensorValue>(
      arith::SelectOp::create(b, combined_mask, input, init_bcast).getResult());
}

// Emits a tiled single-input reduce-window by wrapping the producer region in a
// single inputless `xtile.batch` over window dimensions with `size > 1`,
// masking padded batch/coordinate positions, and reducing across the leading
// window axes.
absl::StatusOr<TensorValue> EmitReduceWindow(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_rw) {
  const auto* rw = xla::Cast<HloReduceWindowInstruction>(tiled_rw.hlo());
  if (!IsExperimentalTilingOptionEnabled(
          *rw, DebugOptions::EXPERIMENTAL_TILING_OPTION_REDUCE_WINDOW)) {
    return absl::UnimplementedError(
        "Reduce-window codegen requires "
        "xla_experimental_tiling_options=reduce_window.");
  }
  auto& b = emitter_ctx.b();
  TF_RET_CHECK(rw->input_count() == 1);
  if (!CombinerResultsUseAccumulatorAndInput(*rw->to_apply())) {
    return absl::InvalidArgumentError(
        "Reduce-window combiner must depend on both accumulator and input.");
  }

  const OpTile& input_tile = tiled_rw.operand(0)->tile();
  const OpTile& output_tile = tiled_rw.tile();
  const TilingSpace& space = output_tile.tiling_space();
  const int64_t output_rank = output_tile.num_dim_tiles();
  SmallVector<const TilingSpace::DimensionInfo*> win_dims;
  SmallVector<int64_t> batch_counts;
  for (int64_t d = 0; d < output_rank; ++d) {
    if (rw->window().dimensions(d).size() > 1) {
      const TilingSpace::DimensionInfo& dim_info =
          space.GetDimensionInfo(*rw, output_rank + d);
      win_dims.push_back(&dim_info);
      batch_counts.push_back(dim_info.dimension_size);
    }
  }
  SmallVector<int64_t> padded_batch_dims = GetPaddedTileSizes(batch_counts);
  const int64_t num_batch = win_dims.size();
  // Padded non-power-of-two batch lanes are filled with `init_value` and
  // reduced alongside real elements before `CombineReduceResultsWithInitValues`
  // applies `init_value` again, so only a constant neutral `init_value` is
  // sound when batch padding is present.
  if (batch_counts != padded_batch_dims &&
      !IsNeutralInitValue(*rw->to_apply(), *rw->init_values()[0])) {
    return absl::UnimplementedError(
        "Reduce-window with non-power-of-two window size requires a constant "
        "neutral init value for the combiner.");
  }

  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> input_logical_shape,
                   input_tile.GetStaticTileSizes());
  SmallVector<int64_t> input_padded_shape =
      GetPaddedTileSizes(input_logical_shape);
  ABSL_ASSIGN_OR_RETURN(
      Type input_elem_type,
      PrimitiveTypeToMlirType(b, rw->inputs()[0]->shape().element_type()));
  auto inner_input_type =
      mlir::RankedTensorType::get(input_padded_shape, input_elem_type);

  xtile::BatchOp batch_op;
  TensorValue input;
  {
    std::vector<ScopedMapBinding<SequentialDimValueMap>> iv_bindings;
    iv_bindings.reserve(num_batch);
    if (num_batch > 0) {
      SmallVector<int64_t> res_shape(padded_batch_dims);
      llvm::append_range(res_shape, input_padded_shape);
      auto res_type = mlir::RankedTensorType::get(res_shape, input_elem_type);
      batch_op = xtile::BatchOp::create(b, mlir::TypeRange{res_type},
                                        mlir::ValueRange{},
                                        b.getDenseI64ArrayAttr(batch_counts));
      SmallVector<Type> arg_types(num_batch, b.getIndexType());
      SmallVector<mlir::Location> arg_locs(num_batch, b.getLoc());
      mlir::Block* body =
          b.createBlock(&batch_op.getBody(), {}, arg_types, arg_locs);
      b.setInsertionPointToStart(body);
      for (auto [win_dim, arg] : llvm::zip(win_dims, body->getArguments())) {
        ABSL_ASSIGN_OR_RETURN(
            ScopedMapBinding<SequentialDimValueMap> binding,
            emitter_ctx.MapSymbolIdToSequentialDimValueScoped(
                win_dim->id, arg, Interval{0, win_dim->dimension_size - 1}));
        iv_bindings.push_back(std::move(binding));
      }
    }
    ABSL_ASSIGN_OR_RETURN(input, EmitOperandOrSingleRegion(emitter_ctx, tiled_rw,
                                                      /*operand_index=*/0));
    TF_RET_CHECK(input.getType() == inner_input_type);
  }
  if (batch_op) {
    xtile::YieldOp::create(b, ValueRange{input});
    b.setInsertionPointAfter(batch_op);
    input = mlir::cast<TensorValue>(batch_op.getResult(0));
  }

  TensorValue init_value =
      emitter_ctx.TiledHloToTensorValue(*tiled_rw.operand(1));
  ABSL_ASSIGN_OR_RETURN(
      input, MaskReduceWindowInput(emitter_ctx, *rw, output_tile, batch_counts,
                                   input, init_value));

  SmallVector<int64_t> reduce_dims;
  if (num_batch == 0) {
    // All window dimensions have size 1: expand a unit leading axis and reduce
    // it with `init_value`.
    SmallVector<int64_t> expanded_shape = {1};
    llvm::append_range(expanded_shape, input.getType().getShape());
    input = ReshapeTo(b, input, expanded_shape);
    reduce_dims.push_back(0);
  } else {
    reduce_dims.resize(num_batch);
    absl::c_iota(reduce_dims, 0);
  }
  stablehlo::ReduceOp reduction = stablehlo::ReduceOp::create(
      b, {input}, {init_value}, b.getDenseI64ArrayAttr(reduce_dims));
  ABSL_RETURN_IF_ERROR(EmitReduceComputation(b, rw->to_apply(), reduction));
  return mlir::cast<TensorValue>(reduction.getResult(0));
}

bool CombinerReturnsParameters(const HloComputation& combiner,
                               int64_t param_offset) {
  const HloInstruction* root = combiner.root_instruction();
  if (root->opcode() != HloOpcode::kTuple) {
    return root->opcode() == HloOpcode::kParameter &&
           root->parameter_number() == param_offset;
  }
  for (auto [i, result] : llvm::enumerate(root->operands())) {
    if (result->opcode() != HloOpcode::kParameter ||
        result->parameter_number() != param_offset + static_cast<int64_t>(i)) {
      return false;
    }
  }
  return true;
}

absl::Status ValidateSupportedScatter(const HloScatterInstruction& scatter) {
  if (!IsExperimentalTilingOptionEnabled(
          scatter, DebugOptions::EXPERIMENTAL_TILING_OPTION_SCATTER)) {
    return absl::UnimplementedError(
        "Scatter codegen requires xla_experimental_tiling_options=scatter.");
  }
  const int64_t num_operands = scatter.scatter_operand_count();
  TF_RET_CHECK(num_operands >= 1);
  if (num_operands > 1 && !scatter.unique_indices()) {
    return absl::UnimplementedError(absl::StrCat(
        "Variadic scatter is only supported with unique_indices=true: ",
        scatter.ToString()));
  }
  TF_RET_CHECK(IsSimplifiedScatter(&scatter));
  if (scatter.scatter_dimension_numbers()
          .scatter_dims_to_operand_dims()
          .empty()) {
    return absl::UnimplementedError(absl::StrCat(
        "Scatter with empty scatter_dims_to_operand_dims is not supported in ",
        scatter.ToString()));
  }
  const PrimitiveType indices_type =
      scatter.scatter_indices()->shape().element_type();
  if (!primitive_util::IsSignedIntegralType(indices_type) ||
      primitive_util::IsSubByteNonPredType(indices_type)) {
    return absl::UnimplementedError(absl::StrCat(
        "Sub-byte types and unsigned index types are not supported for scatter "
        "in ",
        scatter.ToString()));
  }
  const HloComputation* to_apply = scatter.to_apply();
  TF_RET_CHECK(to_apply->num_parameters() == 2 * num_operands);
  const Shape& root_shape = to_apply->root_instruction()->shape();
  const bool has_combiner = !CombinerReturnsParameters(*to_apply, 0) &&
                            !CombinerReturnsParameters(*to_apply, num_operands);
  for (int64_t operand_id = 0; operand_id < num_operands; ++operand_id) {
    const PrimitiveType operand_type =
        scatter.scatter_operands()[operand_id]->shape().element_type();
    const PrimitiveType updates_type =
        scatter.scatter_updates()[operand_id]->shape().element_type();
    if (primitive_util::IsSubByteNonPredType(operand_type) ||
        primitive_util::IsSubByteNonPredType(updates_type)) {
      return absl::UnimplementedError(absl::StrCat(
          "Sub-byte types and unsigned index types are not supported for "
          "scatter in ",
          scatter.ToString()));
    }
    const PrimitiveType result_type =
        (root_shape.IsTuple() ? root_shape.tuple_shapes(operand_id)
                              : root_shape)
            .element_type();
    if (updates_type != operand_type ||
        to_apply->parameter_instruction(operand_id)->shape().element_type() !=
            operand_type ||
        to_apply->parameter_instruction(num_operands + operand_id)
                ->shape()
                .element_type() != operand_type ||
        result_type != operand_type) {
      return absl::UnimplementedError(absl::StrCat(
          "Mixed operand, update, and combiner element types are not supported "
          "for scatter in ",
          scatter.ToString()));
    }
    if (operand_type == PRED && has_combiner) {
      return absl::UnimplementedError(absl::StrCat(
          "PRED scatter with a combiner computation is not supported in ",
          scatter.ToString()));
    }
  }
  return absl::OkStatus();
}

absl::Status EmitScatterOp(ImplicitLocOpBuilder& b, ValueRange values,
                           ValueRange destinations, ValueRange offsets,
                           Value mask, bool unique,
                           const HloComputation* combiner) {
  auto scatter_op =
      ScatterOp::create(b, values, destinations, offsets, mask, unique);
  if (combiner == nullptr) {
    return absl::OkStatus();
  }
  return EmitScalarComputationRegion(
      b, combiner, scatter_op,
      [](ImplicitLocOpBuilder& builder, ValueRange results) {
        YieldOp::create(builder, results);
      });
}

// Emits a simplified scatter root with `scatter_dims_to_operand_dims` non-empty
// by looping over the sequential updates dim 0 and emitting `xtile.scatter`
// directly into `output_buffers` on each iteration.
absl::Status EmitIndexedScatterRoot(EmitterContext& emitter_ctx,
                                    const TiledHloInstruction& tiled_scatter,
                                    ValueRange output_buffers) {
  auto& b = emitter_ctx.b();
  const auto* scatter = xla::Cast<HloScatterInstruction>(tiled_scatter.hlo());
  ABSL_RETURN_IF_ERROR(ValidateSupportedScatter(*scatter));
  const int64_t num_operands = scatter->scatter_operand_count();
  TF_RET_CHECK(static_cast<int64_t>(output_buffers.size()) == num_operands);
  const ScatterDimensionNumbers& dnums = scatter->scatter_dimension_numbers();
  const int64_t num_indices = dnums.scatter_dims_to_operand_dims_size();
  const int64_t index_vector_dim = dnums.index_vector_dim();
  for (const HloInstruction* scatter_operand : scatter->scatter_operands()) {
    if (scatter_operand->opcode() != HloOpcode::kParameter) {
      return absl::UnimplementedError(absl::StrCat(
          "Indexed scatter with a fused operand producer is not supported "
          "yet: ",
          scatter->ToString()));
    }
    if (scatter_operand->user_count() != 1 ||
        absl::c_count(scatter->operands(), scatter_operand) != 1) {
      return absl::UnimplementedError(absl::StrCat(
          "Indexed scatter whose operand is also read elsewhere in the fusion "
          "is not supported yet: ",
          scatter->ToString()));
    }
  }

  if (CombinerReturnsParameters(*scatter->to_apply(), 0)) {
    return absl::OkStatus();
  }
  const HloComputation* combiner =
      CombinerReturnsParameters(*scatter->to_apply(), num_operands)
          ? nullptr
          : scatter->to_apply();

  const Shape& operand_shape = scatter->scatter_operands()[0]->shape();
  const Shape& updates_shape = scatter->scatter_updates()[0]->shape();
  const int64_t dest_rank = operand_shape.dimensions().size();
  TF_RET_CHECK(updates_shape.dimensions().size() == 1 + dest_rank);
  const OpTile& tile = tiled_scatter.tile();
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> tile_sizes, tile.GetStaticTileSizes());
  ABSL_ASSIGN_OR_RETURN(SmallVector<int64_t> strides, tile.GetStaticTileStrides());
  if (!llvm::all_of(strides, [](int64_t s) { return s == 1; })) {
    return absl::UnimplementedError(
        absl::StrCat("Non-unit scatter tile strides are not supported in ",
                     scatter->ToString()));
  }
  for (int64_t d = 0; d < dest_rank; ++d) {
    const int64_t dim = operand_shape.dimensions(d);
    const int64_t slice_size = updates_shape.dimensions(1 + d);
    if (dim == 0 || slice_size == 0 || slice_size > dim) {
      return absl::OkStatus();
    }
    if (slice_size < dim && slice_size % tile_sizes[d] != 0) {
      return absl::UnimplementedError(
          absl::StrCat("Scatter partial slice size (", slice_size,
                       ") must be divisible by tile size (", tile_sizes[d],
                       ") in ", scatter->ToString()));
    }
  }

  TF_RET_CHECK(tiled_scatter.hlo_regions().size() == 1);
  const TiledHloRegion& region = tiled_scatter.hlo_regions().front();
  const TilingSpace& space = tile.tiling_space();
  const TilingSpace::DimensionInfo& batch_dim =
      space.GetDimensionInfo(*scatter, /*dim_position=*/0);
  TF_RET_CHECK(batch_dim.type == TilingSpace::DimensionSemantics::kSequential);
  TF_RET_CHECK(batch_dim.tile_size.has_value());
  const int64_t num_updates = batch_dim.dimension_size;
  const int64_t batch_tile_size = *batch_dim.tile_size;
  if (num_updates == 0) {
    return absl::OkStatus();
  }
  const int64_t padded_batch_size = GetPaddedTileSizes({batch_tile_size})[0];
  TF_RET_CHECK(padded_batch_size <= std::numeric_limits<int32_t>::max());

  absl::Span<const TilingSpace::RTVarInfo* const> rt_infos =
      space.GetRTVarInfos(*scatter, /*operand_id=*/num_operands);
  TF_RET_CHECK(static_cast<int64_t>(rt_infos.size()) == num_indices);
  SmallVector<std::optional<int64_t>> dim_to_scatter_idx(dest_rank);
  for (auto [k, scattered_dim] :
       llvm::enumerate(dnums.scatter_dims_to_operand_dims())) {
    TF_RET_CHECK(scattered_dim >= 0 && scattered_dim < dest_rank);
    TF_RET_CHECK(!dim_to_scatter_idx[scattered_dim].has_value());
    dim_to_scatter_idx[scattered_dim] = static_cast<int64_t>(k);
  }

  const int64_t loop_count = CeilOfRatio(num_updates, batch_tile_size);
  const int64_t remainder = num_updates % batch_tile_size;
  auto for_op = mlir::scf::ForOp::create(
      b, MakeIndex(b, 0), MakeIndex(b, loop_count), MakeIndex(b, 1));
  mlir::OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(for_op.getBody());
  Value iv = for_op.getInductionVar();
  ABSL_ASSIGN_OR_RETURN(ScopedMapBinding<SequentialDimValueMap> iv_binding,
                   emitter_ctx.MapSymbolIdToSequentialDimValueScoped(
                       batch_dim.id, iv, Interval{0, loop_count - 1}));

  // Emit `indices` and `updates`; skip `scatter_operands` because they are
  // aliased to `output_buffers` and updated in-place by `xtile.scatter`.
  ABSL_ASSIGN_OR_RETURN(
      TensorValue indices_val,
      EmitRegionInstructionWithDependencies(
          emitter_ctx, region, tiled_scatter.operand(num_operands)));
  SmallVector<Value> updates_vals;
  updates_vals.reserve(num_operands);
  for (int64_t i = 0; i < num_operands; ++i) {
    ABSL_ASSIGN_OR_RETURN(
        TensorValue update_val,
        EmitRegionInstructionWithDependencies(
            emitter_ctx, region, tiled_scatter.operand(num_operands + 1 + i)));
    updates_vals.push_back(update_val);
  }

  if (num_indices > 1) {
    ArrayRef<int64_t> idx_shape = indices_val.getType().getShape();
    TF_RET_CHECK(index_vector_dim < static_cast<int64_t>(idx_shape.size()) &&
                 idx_shape[index_vector_dim] >= num_indices);
  }
  SmallVector<Value> index_components = ExtractIndexComponents(
      b, indices_val, index_vector_dim, num_indices, {padded_batch_size});

  Value batch_mask;
  if (remainder != 0 || batch_tile_size < padded_batch_size) {
    Type i32_type = b.getI32Type();
    const int64_t last_iter_valid =
        remainder != 0 ? remainder : batch_tile_size;
    Value valid_vec;
    if (loop_count == 1 || remainder == 0) {
      valid_vec =
          CreateConst(b, i32_type, last_iter_valid, {padded_batch_size});
    } else {
      Value is_tail = arith::CmpIOp::create(b, arith::CmpIPredicate::sge, iv,
                                            MakeIndex(b, loop_count - 1));
      Value valid_count = arith::SelectOp::create(
          b, is_tail, CreateConst(b, i32_type, last_iter_valid),
          CreateConst(b, i32_type, batch_tile_size));
      valid_vec = Splat(b, valid_count, {padded_batch_size});
    }
    batch_mask = arith::CmpIOp::create(b, arith::CmpIPredicate::ult,
                                       Iota(b, padded_batch_size), valid_vec);
  }

  SymbolicExprContext* symbolic_expr_context = tile.symbolic_expr_context();
  SmallVector<Value> offsets;
  offsets.reserve(dest_rank);
  for (int64_t d = 0; d < dest_rank; ++d) {
    const DimTile& dim_tile = tile.dim_tiles()[d];
    const std::optional<int64_t> scatter_idx = dim_to_scatter_idx[d];
    if (!scatter_idx.has_value()) {
      ABSL_ASSIGN_OR_RETURN(SmallVector<Value> eval_offsets,
                       emitter_ctx.EvaluateTilingParameters(
                           {dim_tile.offset}, tile.constraints()));
      offsets.push_back(eval_offsets[0]);
      continue;
    }
    TensorValue indices_1d =
        mlir::cast<TensorValue>(index_components[*scatter_idx]);
    const int64_t rt_sym_id =
        space.num_dimensions() + rt_infos[*scatter_idx]->id;
    SymbolicExpr rt_sym_expr =
        CreateSymbolExpr(rt_sym_id, symbolic_expr_context);
    SymbolicExpr base_expr =
        dim_tile.offset
            .Replace({{rt_sym_expr,
                       CreateSymbolicConstant(0, symbolic_expr_context)}})
            .Canonicalize();
    const int64_t dim = operand_shape.dimensions(d);
    const int64_t slice_size = updates_shape.dimensions(1 + d);
    const bool has_base = !base_expr.IsConstantValue(0);
    const bool needs_slice_mask = slice_size > 1 || tile_sizes[d] > 1;
    if (needs_slice_mask || has_base) {
      Type idx_elem_type = indices_1d.getType().getElementType();
      unsigned bit_width = idx_elem_type.getIntOrFloatBitWidth();
      Type target_elem_type =
          (dim - 1 > std::numeric_limits<int32_t>::max() || bit_width > 32)
              ? Type(b.getI64Type())
              : Type(b.getI32Type());
      if (target_elem_type != idx_elem_type) {
        indices_1d =
            mlir::cast<TensorValue>(Cast(b, indices_1d, target_elem_type));
      }
      if (needs_slice_mask) {
        // HLO scatter drops the entire slice when its start index is outside
        // `[0, dim - slice_size]`, rather than clamping or partially writing.
        // Also guard `tile_sizes[d] > 1` when `slice_size == 1` so padded tile
        // lanes at a negative start index cannot shift into `[0, dim)`.
        batch_mask =
            CombineMask(b, batch_mask,
                        arith::CmpIOp::create(
                            b, arith::CmpIPredicate::ule, indices_1d,
                            CreateConst(b, target_elem_type, dim - slice_size,
                                        {padded_batch_size})));
      }
      if (has_base) {
        ABSL_ASSIGN_OR_RETURN(SmallVector<Value> base_vals,
                         emitter_ctx.EvaluateTilingParameters(
                             {base_expr}, tile.constraints()));
        Value base_int = Cast(b, base_vals[0], target_elem_type);
        indices_1d = mlir::cast<TensorValue>(
            arith::AddIOp::create(b, indices_1d,
                                  Splat(b, base_int, {padded_batch_size}))
                .getResult());
      }
    }
    offsets.push_back(indices_1d);
  }

  return EmitScatterOp(b, updates_vals, output_buffers, offsets, batch_mask,
                       scatter->unique_indices(), combiner);
}

absl::StatusOr<TensorValue> EmitScatter(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_scatter) {
  const auto* scatter = xla::Cast<HloScatterInstruction>(tiled_scatter.hlo());
  ABSL_RETURN_IF_ERROR(ValidateSupportedScatter(*scatter));
  return absl::UnimplementedError(
      absl::StrCat("Non-root scatter is not supported: ", scatter->ToString()));
}

absl::StatusOr<std::variant<TensorValue, EmittedResults>>
EmitTiledHloInstructionImpl(EmitterContext& emitter_ctx,
                            const TiledHloInstruction& tiled_hlo) {
  auto& b = emitter_ctx.b();
  const HloInstruction* hlo = tiled_hlo.hlo();
  VLOG(4) << "EmitTiledHloInstruction: " << hlo->ToString();

  const HloFusionInstruction& fusion = emitter_ctx.fusion();
  if (hlo->opcode() == HloOpcode::kParameter && !fusion.IsUserOf(hlo)) {
    hlo = fusion.operand(hlo->parameter_number());
  }

  if (fusion.IsUserOf(hlo)) {
    ABSL_ASSIGN_OR_RETURN(TileInfo tile_info,
                     TileInfo::Construct(emitter_ctx, tiled_hlo));
    Value param_arg =
        emitter_ctx.GetBuffer(BufferKind::kInput, fusion.operand_index(hlo));
    ABSL_ASSIGN_OR_RETURN(TensorValue parameter,
                     EmitParameterExtract(b, tile_info, param_arg));

    Type loaded_element_type = getElementTypeOrSelf(parameter.getType());
    ABSL_ASSIGN_OR_RETURN(Type expected_element_type,
                     PrimitiveTypeToMlirType(b, hlo->shape().element_type()));

    if (expected_element_type != loaded_element_type &&
        (loaded_element_type != StorageType(expected_element_type) ||
         !IsPackedTritonDotScaledOperandType(hlo->shape().element_type()))) {
      return absl::InternalError(
          absl::StrCat("Parameters were loaded with an unexpected element type "
                       "while lowering ",
                       fusion.called_computation()->ToString()));
    }
    return parameter;
  }
  if (hlo->opcode() == HloOpcode::kDot) {
    return EmitDot(emitter_ctx, tiled_hlo);
  }
  if (hlo->opcode() == HloOpcode::kScaledDot) {
    return EmitScaledDot(emitter_ctx, tiled_hlo);
  }
  if (hlo->opcode() == HloOpcode::kReduce) {
    return EmitReduce(emitter_ctx, tiled_hlo);
  }
  if (hlo->opcode() == HloOpcode::kGather) {
    return EmitGather(emitter_ctx, tiled_hlo);
  }
  if (hlo->opcode() == HloOpcode::kReduceWindow) {
    return EmitReduceWindow(emitter_ctx, tiled_hlo);
  }
  if (hlo->opcode() == HloOpcode::kScatter) {
    return EmitScatter(emitter_ctx, tiled_hlo);
  }
  if (hlo->opcode() == HloOpcode::kRaggedDot) {
    return EmitRaggedDot(emitter_ctx, tiled_hlo);
  }
  if (hlo->opcode() == HloOpcode::kConcatenate) {
    return EmitConcatenate(emitter_ctx, tiled_hlo);
  }
  if (hlo->opcode() == HloOpcode::kScan) {
    ABSL_ASSIGN_OR_RETURN(auto result, EmitScan(emitter_ctx, tiled_hlo));
    return result.front();
  }
  if (hlo->opcode() == HloOpcode::kDynamicUpdateSlice) {
    return EmitDynamicUpdateSlice(emitter_ctx, tiled_hlo);
  }
  if (hlo->opcode() == HloOpcode::kGetTupleElement) {
    return emitter_ctx.TiledHloToTensorValue(*tiled_hlo.operand(0),
                                             hlo->tuple_index());
  }
  if (!tiled_hlo.hlo_regions().empty()) {
    return absl::UnimplementedError(absl::StrCat(
        "Unsupported operation with nested regions ", hlo->ToString()));
  }
  std::vector<Value> operands;
  operands.reserve(hlo->operands().size());
  for (const TiledHloInstruction* operand : tiled_hlo.operands()) {
    operands.push_back(emitter_ctx.TiledHloToTensorValue(*operand));
  }
  // Please keep the cases in alphabetical order.
  switch (hlo->opcode()) {
    case HloOpcode::kAllGather: {
      return EmitAllGather(emitter_ctx, xla::Cast<HloAllGatherInstruction>(hlo),
                           tiled_hlo, operands);
    }
    case HloOpcode::kAllReduce: {
      const HloComputation* computation =
          fusion.fused_instructions_computation();
      const HloInstruction* root_instruction = computation->root_instruction();
      return EmitAllReduce(emitter_ctx,
                           xla::Cast<HloAllReduceInstruction>(root_instruction),
                           tiled_hlo, operands);
    }
    case HloOpcode::kAllToAll: {
      return EmitAllToAll(emitter_ctx, xla::Cast<HloAllToAllInstruction>(hlo),
                          tiled_hlo, operands);
    }
    case HloOpcode::kBitcast: {
      return EmitBitcast(emitter_ctx, tiled_hlo,
                         mlir::cast<TensorValue>(operands[0]));
    }
    case HloOpcode::kBroadcast: {
      return EmitBroadcast(b, tiled_hlo, mlir::cast<TensorValue>(operands[0]));
    }
    case HloOpcode::kConstant: {
      if (ShapeUtil::IsEffectiveScalar(hlo->shape())) {
        ABSL_ASSIGN_OR_RETURN(auto tile_sizes,
                         tiled_hlo.tile().GetStaticTileSizes());
        return EmitConstant(b, *hlo, GetPaddedTileSizes(tile_sizes));
      }
      return absl::UnimplementedError(
          absl::StrCat("Unsupported non-scalar constant ", hlo->ToString()));
    }
    case HloOpcode::kDynamicSlice: {
      return emitter_ctx.TiledHloToTensorValue(*tiled_hlo.operand(0));
    }
    case HloOpcode::kIota: {
      return EmitIota(emitter_ctx, tiled_hlo);
    }
    case HloOpcode::kPad: {
      return EmitPad(emitter_ctx, tiled_hlo);
    }
    case HloOpcode::kReduceScatter: {
      return EmitReduceScatter(emitter_ctx,
                               xla::Cast<HloReduceScatterInstruction>(hlo),
                               tiled_hlo, operands);
    }
    case HloOpcode::kReshape: {
      ABSL_ASSIGN_OR_RETURN(auto logical_tile_sizes,
                       tiled_hlo.tile().GetStaticTileSizes());
      ABSL_ASSIGN_OR_RETURN(auto storage_tile_sizes,
                       GetStorageShape(logical_tile_sizes, hlo->shape()));
      return EmitTiledBroadcastedReshape(
          emitter_ctx.b(), hlo->shape(), storage_tile_sizes,
          emitter_ctx.TiledHloToTensorValue(*tiled_hlo.operand(0)));
    }
    case HloOpcode::kReverse: {
      return EmitReverse(b, hlo->dimensions(),
                         mlir::cast<TensorValue>(operands[0]));
    }
    case HloOpcode::kSlice: {
      return emitter_ctx.TiledHloToTensorValue(*tiled_hlo.operand(0));
    }
    case HloOpcode::kTranspose: {
      ABSL_ASSIGN_OR_RETURN(auto logical_tile_sizes,
                       tiled_hlo.tile().GetStaticTileSizes());
      ABSL_ASSIGN_OR_RETURN(auto storage_tile_sizes,
                       GetStorageShape(logical_tile_sizes, hlo->shape()));
      return EmitTranspose(b, storage_tile_sizes, hlo->dimensions(),
                           mlir::cast<TensorValue>(operands[0]));
    }
    default:
      break;
  }
  if (hlo->IsElementwise()) {
    ABSL_ASSIGN_OR_RETURN(Value result, EmitElementwise(b, *hlo, operands));
    return mlir::cast<TensorValue>(result);
  }
  return absl::UnimplementedError(
      absl::StrCat("Unsupported operation ", hlo->ToString()));
}

absl::StatusOr<EmittedResults> EmitTiledHloInstruction(
    EmitterContext& emitter_ctx, const TiledHloInstruction& tiled_hlo) {
  ABSL_ASSIGN_OR_RETURN(auto result,
                   EmitTiledHloInstructionImpl(emitter_ctx, tiled_hlo));
  if (auto* single = std::get_if<TensorValue>(&result)) {
    return EmittedResults{*single};
  }
  return std::move(std::get<EmittedResults>(result));
}

struct RootInsertTarget {
  Value buffer;
  SmallVector<Value> offsets;
  SmallVector<Value> upper_bounds;
};

absl::StatusOr<RootInsertTarget> EmitInPlaceDusInsertTarget(
    EmitterContext& emitter_ctx, const HloDynamicUpdateSliceInstruction& dus,
    const TilingSpace& tiling_space, const TileInfo& tile_info,
    Value output_arg, SmallVector<Value> offsets) {
  ImplicitLocOpBuilder& b = emitter_ctx.b();
  absl::Span<const int64_t> base_shape = dus.operand(0)->shape().dimensions();
  absl::Span<const int64_t> update_shape = dus.update()->shape().dimensions();
  absl::Span<const int64_t> padded_tile_sizes = tile_info.padded_tile_sizes();

  SmallVector<SymbolicExpr> rt_exprs;
  SmallVector<int64_t> sliced_dims;
  bool needs_upper_bounds = false;
  for (int64_t d = 0; d < base_shape.size(); ++d) {
    if (update_shape[d] == base_shape[d]) {
      continue;
    }
    if (update_shape[d] % padded_tile_sizes[d] != 0) {
      needs_upper_bounds = true;
    }
    std::optional<const TilingSpace::RTVarInfo*> rt_var_info =
        tiling_space.GetRTVarInfo(dus, dus.first_index_operand_number() + d);
    TF_RET_CHECK(rt_var_info.has_value())
        << "Missing RTVarInfo for in-place DUS " << dus.ToString() << " dim "
        << d;
    rt_exprs.push_back(
        CreateSymbolExpr((*rt_var_info)->id + tiling_space.num_dimensions(),
                         tiling_space.symbolic_expr_context()));
    sliced_dims.push_back(d);
  }

  SmallVector<Value> rt_vals;
  if (!rt_exprs.empty()) {
    ABSL_ASSIGN_OR_RETURN(rt_vals, emitter_ctx.EvaluateTilingParameters(rt_exprs));
  }

  SmallVector<Value> upper_bounds;
  if (needs_upper_bounds) {
    upper_bounds.reserve(base_shape.size());
    for (int64_t d = 0; d < base_shape.size(); ++d) {
      upper_bounds.push_back(MakeIndex(b, base_shape[d]));
    }
  }
  for (auto [d, rt_val] : llvm::zip(sliced_dims, rt_vals)) {
    offsets[d] = arith::AddIOp::create(b, offsets[d], rt_val);
    if (needs_upper_bounds) {
      upper_bounds[d] =
          arith::AddIOp::create(b, rt_val, MakeIndex(b, update_shape[d]));
    }
  }
  return RootInsertTarget{.buffer = output_arg,
                          .offsets = std::move(offsets),
                          .upper_bounds = std::move(upper_bounds)};
}

// Selects the peer output buffer from output_arg and shifts collective_dim by
// rank * shard_size when root_hlo uses per-peer buffers. For slice-tiled
// in-place DUS roots, shifts offsets by the clamped start indices and sets
// dynamic upper_bounds when any sliced dimension is not a multiple of the tile
// size.
absl::StatusOr<RootInsertTarget> EmitRootInsertTarget(
    EmitterContext& emitter_ctx, const HloInstruction& root_hlo,
    int64_t output_index, const TileInfo& tile_info, Value output_arg) {
  SmallVector<Value> offsets = llvm::to_vector(tile_info.offsets());
  const TilingSpace& tiling_space =
      emitter_ctx.tiled_computation().tiling_space();
  if (IsInPlaceDynamicUpdateSliceRoot(emitter_ctx, root_hlo)) {
    return EmitInPlaceDusInsertTarget(
        emitter_ctx, *xla::Cast<HloDynamicUpdateSliceInstruction>(&root_hlo),
        tiling_space, tile_info, output_arg, std::move(offsets));
  }

  std::optional<RootPeerBufferInfo> peer_buf =
      GetRootPeerBufferInfo(tiling_space, root_hlo);
  if (!peer_buf.has_value()) {
    return RootInsertTarget{.buffer = output_arg,
                            .offsets = std::move(offsets),
                            .upper_bounds = {}};
  }

  ImplicitLocOpBuilder& b = emitter_ctx.b();
  xtile::EntryFuncOp fn = emitter_ctx.entry_func();
  TF_RET_CHECK(fn.getHasRank());
  auto dest_memref = mlir::dyn_cast<mlir::MemRefType>(output_arg.getType());
  TF_RET_CHECK(dest_memref != nullptr && dest_memref.getRank() == 1 &&
               dest_memref.getElementType().isInteger(64) &&
               dest_memref.getDimSize(0) == peer_buf->world_size);
  ABSL_ASSIGN_OR_RETURN(SmallVector<Value> peer_ids,
                   emitter_ctx.EvaluateTilingParameters(
                       {CreateDimExpr(peer_buf->replica_dim_id.value(),
                                      tiling_space.symbolic_expr_context())}));
  ABSL_ASSIGN_OR_RETURN(mlir::MemRefType spatial_memref_type,
                   GetMemRefType(GetFirstShape(&root_hlo, output_index),
                                 tile_info.storage_type()));
  Value dest_buffer =
      xtile::SelectBufferOp::create(b, spatial_memref_type, output_arg,
                                    peer_ids[0], /*offset=*/mlir::Value());
  TF_RET_CHECK(tile_info.storage_shape()[peer_buf->collective_dim] %
                   peer_buf->world_size ==
               0);
  int64_t shard_size = tile_info.storage_shape()[peer_buf->collective_dim] /
                       peer_buf->world_size;
  TF_RET_CHECK(shard_size %
                   tile_info.padded_tile_sizes()[peer_buf->collective_dim] ==
               0);
  Value rank_offset =
      arith::MulIOp::create(b, fn.getRank(), MakeIndex(b, shard_size));
  offsets[peer_buf->collective_dim] =
      arith::AddIOp::create(b, offsets[peer_buf->collective_dim], rank_offset);
  return RootInsertTarget{
      .buffer = dest_buffer, .offsets = std::move(offsets), .upper_bounds = {}};
}

absl::Status EmitTiledScans(EmitterContext& emitter_ctx) {
  const TiledHloRegion& root_region =
      emitter_ctx.tiled_computation().tiled_root_region();
  for (const TiledHloInstruction* tiled_hlo : root_region.instructions()) {
    if (tiled_hlo->hlo()->opcode() == HloOpcode::kScan &&
        !tiled_hlo->hlo_regions().empty()) {
      ABSL_RETURN_IF_ERROR(EmitRegionInstructionWithDependencies(
                          emitter_ctx, root_region, tiled_hlo)
                          .status());
    }
  }
  return absl::OkStatus();
}

bool IsScatterRoot(const TiledHloInstruction* root) {
  return root->hlo()->opcode() == HloOpcode::kScatter;
}

absl::Status EmitTileImpl(
    EmitterContext& emitter_ctx,
    absl::FunctionRef<absl::Status(
        const TiledHloInstruction& root, int64_t output_index,
        int64_t result_index, TensorValue value, const TileInfo& tile_info)>
        store,
    std::optional<absl::FunctionRef<absl::Status(const TiledHloInstruction&)>>
        emit_scatter_root = std::nullopt) {
  ImplicitLocOpBuilder& b = emitter_ctx.b();
  mlir::OpBuilder::InsertionGuard guard(b);
  const TiledHloComputation& tiled_computation =
      emitter_ctx.tiled_computation();
  VLOG(2) << "EmitTiledComputation: " << tiled_computation.ToString();
  ABSL_ASSIGN_OR_RETURN(
      std::vector<ScopedMapBinding<SequentialDimValueMap>>
          fully_tiled_dim_bindings,
      EmitFullyTiledSequentialDimensions(b, emitter_ctx, tiled_computation));
  // Emit tiled scans first to open their loop and bind its induction variable,
  // which epilogue instructions tiled along the scan dimension (e.g. an iota)
  // depend on.
  ABSL_RETURN_IF_ERROR(EmitTiledScans(emitter_ctx));
  if (emit_scatter_root.has_value() &&
      absl::c_any_of(tiled_computation.roots(), IsScatterRoot)) {
    const TiledHloRegion& root_region = tiled_computation.tiled_root_region();
    for (const TiledHloInstruction* instr : root_region.instructions()) {
      if (IsScatterRoot(instr) || emitter_ctx.IsEmitted(*instr)) {
        continue;
      }
      ABSL_ASSIGN_OR_RETURN(EmittedResults values,
                       EmitTiledHloInstruction(emitter_ctx, *instr));
      TF_RET_CHECK(emitter_ctx.MapTiledHloToTensorValues(instr, values))
          << instr->hlo()->ToString();
    }
    TF_RET_CHECK(tiled_computation.roots().size() == 1);
    ABSL_RETURN_IF_ERROR((*emit_scatter_root)(*tiled_computation.roots().front()));
  } else {
    ABSL_ASSIGN_OR_RETURN(
        auto results,
        EmitTiledComputation(emitter_ctx, tiled_computation.tiled_root_region(),
                             tiled_computation.roots()));
    int64_t result_index = 0;
    for (const TiledHloInstruction* root : tiled_computation.roots()) {
      const int64_t num_outputs = root->tiles().size();
      TF_RET_CHECK(emitter_ctx.TiledHloToTensorValues(*root).size() ==
                   num_outputs)
          << "Mismatch between tiles and emitted results for "
          << root->hlo()->ToString();
      for (int64_t output_index = 0; output_index < num_outputs;
           ++output_index, ++result_index) {
        ABSL_ASSIGN_OR_RETURN(auto tile_info,
                         TileInfo::Construct(emitter_ctx, *root, output_index));
        ABSL_RETURN_IF_ERROR(store(*root, output_index, result_index,
                              results[result_index], tile_info));
      }
    }
  }
  // Close the loop of a tiled scan, see SetOpenScanLoop.
  if (mlir::scf::ForOp for_op = emitter_ctx.open_scan_loop()) {
    b.setInsertionPointToEnd(for_op.getBody());
    mlir::scf::YieldOp::create(b, emitter_ctx.open_scan_carries());
    emitter_ctx.ResetOpenScanLoop();
  }
  return absl::OkStatus();
}

// Emits the tiles of one program id: computes the tile offsets from
// `schedule`, emits the fused computation and inserts the root tiles into
// `buffers`.
absl::Status EmitTilesForProgramId(ImplicitLocOpBuilder& b,
                                   const HloFusionInstruction& fusion,
                                   const TiledHloComputation& tiled_computation,
                                   const Schedule& schedule,
                                   xtile::EntryFuncOp fn,
                                   const KernelBuffers& buffers,
                                   Value program_id, bool is_cpu) {
  SymbolicExprContext* symbolic_expr_context =
      GetSymbolicExprContext(b.getContext());
  const int64_t num_tiles_per_pid = schedule.GetNumTilesPerPid();
  SymbolicExpr count_expr =
      num_tiles_per_pid > 1
          ? (CreateSymbolicConstant(schedule.num_tiles, symbolic_expr_context) -
             CreateDimExpr(0, symbolic_expr_context) * num_tiles_per_pid)
                .min(num_tiles_per_pid)
          : CreateSymbolicConstant(1, symbolic_expr_context);
  return EmitTileLoop(
      b, program_id, schedule.num_pids, count_expr,
      static_cast<int32_t>(num_tiles_per_pid),
      [&](Value tile_id) -> absl::Status {
        EmitterContext emitter_ctx{
            b,  &fusion,           program_id, tile_id, schedule,
            fn, tiled_computation, buffers,    is_cpu};
        int64_t num_stored = 0;
        auto emit_scatter_root =
            [&](const TiledHloInstruction& root) -> absl::Status {
          SmallVector<Value> output_buffers;
          output_buffers.reserve(buffers.num_outputs());
          for (int64_t i = 0; i < buffers.num_outputs(); ++i) {
            output_buffers.push_back(
                emitter_ctx.GetBuffer(BufferKind::kOutput, i));
          }
          ABSL_RETURN_IF_ERROR(
              EmitIndexedScatterRoot(emitter_ctx, root, output_buffers));
          num_stored += buffers.num_outputs();
          return absl::OkStatus();
        };
        ABSL_RETURN_IF_ERROR(EmitTileImpl(
            emitter_ctx,
            [&](const TiledHloInstruction& root, int64_t output_index,
                int64_t result_index, TensorValue value,
                const TileInfo& tile_info) -> absl::Status {
              TF_RET_CHECK(result_index < buffers.num_outputs());
              Value output_buffer =
                  emitter_ctx.GetBuffer(BufferKind::kOutput, result_index);
              ABSL_ASSIGN_OR_RETURN(
                  RootInsertTarget target,
                  EmitRootInsertTarget(emitter_ctx, *root.hlo(), output_index,
                                       tile_info, output_buffer));
              xtile::InsertTileOp::create(
                  b, value, target.buffer, target.offsets,
                  tile_info.padded_tile_sizes(), tile_info.tile_strides(),
                  target.upper_bounds);
              ++num_stored;
              return absl::OkStatus();
            },
            std::optional<
                absl::FunctionRef<absl::Status(const TiledHloInstruction&)>>(
                emit_scatter_root)));
        TF_RET_CHECK(num_stored == buffers.num_outputs());
        return absl::OkStatus();
      });
}

absl::Status EmitGeneric(ImplicitLocOpBuilder& b,
                         const HloFusionInstruction& fusion,
                         const TiledHloComputation& tiled_computation,
                         const Schedule& schedule, xtile::EntryFuncOp fn,
                         bool is_cpu, int64_t group_size) {
  if (VLOG_IS_ON(6)) {
    VLOG(6) << "Emitting XTile IR for fusion\n"
            << ExtractInstructionIntoNewModule(fusion)->ToString();
    VLOG(6) << "Tiled computation: \n" << tiled_computation.ToString();
  }
  b.setInsertionPointToStart(&fn.front());
  Value program_id = fn.getProgramId();
  // Record the bounds of the program id on the function argument. Otherwise
  // they only live in the domains of the apply_indexing ops using it, and get
  // lost when identity apply_indexing ops are folded.
  fn.setArgAttr(mlir::cast<mlir::BlockArgument>(program_id).getArgNumber(),
                "xla.range", b.getIndexArrayAttr({0, schedule.num_pids - 1}));
  // Remap before EmitterContext is constructed, so that all
  // EvaluateTilingParameters calls yield the reordered tile coordinates.
  program_id = ApplyGroupSizeProgramIdRemapping(
      b, fusion, tiled_computation, schedule, program_id, group_size);

  const HloComputation* computation = fusion.fused_instructions_computation();
  KernelBuffers buffers(fn, computation->num_parameters());
  ABSL_RETURN_IF_ERROR(EmitTilesForProgramId(b, fusion, tiled_computation, schedule,
                                        fn, buffers, program_id, is_cpu));
  b.setInsertionPointToEnd(&fn.front());
  b.create<xtile::EntryFuncReturnOp>();
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::vector<TensorValue>> EmitTiledComputation(
    EmitterContext& emitter_ctx, const TiledHloRegion& region,
    absl::Span<const TiledHloInstruction* const> roots) {
  // When any root is a slice-tiled in-place DUS, skip emitting its unused base
  // operand (operand 0) unless another instruction (e.g. a matching
  // dynamic-slice) depends on it.
  absl::flat_hash_set<const TiledHloInstruction*> needed;
  const HloFusionInstruction& fusion = emitter_ctx.fusion();
  const HloInstruction* fusion_root = fusion.fused_expression_root();
  auto is_fusion_root_dus = [&](const HloInstruction* hlo) {
    if (hlo->opcode() != HloOpcode::kDynamicUpdateSlice) {
      return false;
    }
    return fusion_root == hlo ||
           (fusion_root->opcode() == HloOpcode::kTuple &&
            absl::c_linear_search(fusion_root->operands(), hlo));
  };
  const bool has_in_place_dus =
      absl::c_any_of(roots,
                     [&](const TiledHloInstruction* root) {
                       return is_fusion_root_dus(root->hlo());
                     }) &&
      CanTileDynamicUpdateSliceInPlace(
          *HloFusionAdaptor::ForInstruction(&fusion));
  if (has_in_place_dus) {
    std::vector<const TiledHloInstruction*> worklist(roots.begin(),
                                                     roots.end());
    while (!worklist.empty()) {
      const TiledHloInstruction* instr = worklist.back();
      worklist.pop_back();
      if (!needed.insert(instr).second) {
        continue;
      }
      int64_t start_operand = is_fusion_root_dus(instr->hlo()) ? 1 : 0;
      for (int64_t i = start_operand; i < instr->operands().size(); ++i) {
        worklist.push_back(instr->operand(i));
      }
      for (const TiledHloRegion& nested_region : instr->hlo_regions()) {
        absl::c_copy(nested_region.instructions(),
                     std::back_inserter(worklist));
      }
    }
  }
  for (const auto* tiled_hlo : region.instructions()) {
    if (emitter_ctx.IsEmitted(*tiled_hlo) ||
        (has_in_place_dus && !needed.contains(tiled_hlo))) {
      continue;
    }
    const HloInstruction* hlo = tiled_hlo->hlo();
    VLOG(8) << "Emitting " << hlo->ToString(HloPrintOptions::ShortParsable());
    ABSL_ASSIGN_OR_RETURN(EmittedResults results,
                     EmitTiledHloInstruction(emitter_ctx, *tiled_hlo));
    TF_RET_CHECK(emitter_ctx.MapTiledHloToTensorValues(tiled_hlo, results))
        << hlo->ToString();
  }
  std::vector<TensorValue> results;
  results.reserve(roots.size());
  for (const auto* root : roots) {
    absl::c_copy(emitter_ctx.TiledHloToTensorValues(*root),
                 std::back_inserter(results));
  }
  VLOG(8) << "Emitted computation";
  return std::move(results);
}

// Emit values for trivial sequential dimensions, i.e. dimensions with tile size
// greater than or equal to the dimension size.
// Tiling analysis still creates a dimension for such contracting dimensions but
// their parent instructions will not have regions and thus we don't emit their
// operands as part of them. As a concrete example, consider the following
// reduction:
//
// fusion {
//   p = f32[5,3] parameter(0)
//   c = f32[] constant(10)
//   ROOT reduce = f32[3] reduce(p, c), dimensions={0}, to_apply=maximum
// }
//
// If reduction tile covers the entire dimension then we will not have a
// computation of [reduce {region=[p, c]}] but rather a list of
// [p, c, reduce], where p has a symbol dimension that is created by reduce.
// To emit p we have to have a value for the symbol dimension.
// Thus we emit sequential dimensions at the start as we know they will be
// trivially 0. The returned bindings must outlive the emission of the fusion.
absl::StatusOr<std::vector<ScopedMapBinding<SequentialDimValueMap>>>
EmitFullyTiledSequentialDimensions(
    ImplicitLocOpBuilder& b, EmitterContext& emitter_ctx,
    const TiledHloComputation& tiled_computation) {
  std::vector<ScopedMapBinding<SequentialDimValueMap>> bindings;
  const auto& tiling_space = tiled_computation.tiling_space();
  for (const auto& [dim_id, dim_info] :
       llvm::enumerate(tiling_space.dimensions())) {
    if (dim_info.type != TilingSpace::DimensionSemantics::kSequential) {
      continue;
    }
    QCHECK(dim_info.hlo != nullptr) << "Sequential dimension " << dim_id
                                    << " does not have a corresponding "
                                       "HLO.";
    QCHECK(dim_info.tile_size.has_value()) << "Sequential dimension " << dim_id
                                           << " does not have a tile size set.";
    if ((dim_info.hlo->opcode() == HloOpcode::kReduce ||
         dim_info.hlo->opcode() == HloOpcode::kScan) &&
        *dim_info.tile_size >= dim_info.dimension_size) {
      VLOG(2) << "Mapping sequential dimension " << dim_id << " of size "
              << dim_info.dimension_size << " with tile size "
              << *dim_info.tile_size << " for hlo " << dim_info.hlo->name()
              << " to a new value 0";
      ABSL_ASSIGN_OR_RETURN(
          ScopedMapBinding<SequentialDimValueMap> binding,
          emitter_ctx.MapSymbolIdToSequentialDimValueScoped(
              TiledDimId(dim_id), MakeIndex(b, 0), Interval{0, 0}));
      bindings.push_back(std::move(binding));
    }
  }
  return bindings;
}

namespace {

struct GridShape {
  int64_t rows;
  int64_t n_tiles;
};

// Splits the schedule's flat tile grid into `rows` x `n_tiles`, `n_tiles`
// being the fastest-varying block count.
//
// Both counts come from the schedule, not from the configured output tiles:
// the schedule delinearizes over the tiling space's tile counts, which use the
// padded (power-of-two) tile sizes, and it may traverse M faster than N (see
// GetParallelDimensionsPermutation).
//
// Returns std::nullopt for schedules that are not a plain row-major
// delinearization of a single flat grid; those leave `innermost_block_count`
// at 0.
std::optional<GridShape> GetScheduleGrid(const Schedule& schedule) {
  const int64_t n_tiles = schedule.innermost_block_count;
  if (n_tiles < 1 || schedule.num_tiles < 1 ||
      schedule.num_tiles % n_tiles != 0) {
    return std::nullopt;
  }
  return GridShape{/*rows=*/schedule.num_tiles / n_tiles, n_tiles};
}

// Same split for a kRaggedContracting ragged dot, whose grid is (G, K_tiles,
// N_tiles). The G slices are what has to be grouped, so `rows` is pinned to
// them and the trailing pair folds into the columns.
std::optional<GridShape> GetRaggedContractingGrid(
    const TilingSpace& tiling_space, const HloRaggedDotInstruction& rd,
    const Schedule& schedule) {
  if (schedule.innermost_block_count < 1) {
    return std::nullopt;
  }
  // G is output dimension 0 of a non-batch ragged dot, which has rank 3.
  if (rd.shape().dimensions().size() != 3) {
    return std::nullopt;
  }
  const TilingSpace::DimensionInfo& g_dim =
      tiling_space.GetDimensionInfo(rd, /*dim_position=*/0);
  if (g_dim.type != TilingSpace::DimensionSemantics::kParallel) {
    return std::nullopt;
  }
  // Folding K and N into the columns only works if G is the slowest dimension.
  // GetRaggedContractingPermutation keeps it there by only ever swapping K and
  // N, but a replica dimension would be slower still, so check rather than
  // assume: the schedule lists dimensions outermost first.
  if (schedule.dim_id_to_pid_expr.empty() ||
      schedule.dim_id_to_pid_expr.front().first != g_dim.id.value()) {
    return std::nullopt;
  }
  const int64_t rows = tiling_space.GetNumTiles(g_dim);
  if (rows < 1 || schedule.num_tiles % rows != 0) {
    return std::nullopt;
  }
  const int64_t n_tiles = schedule.num_tiles / rows;
  if (n_tiles < 1) {
    return std::nullopt;
  }
  return GridShape{rows, n_tiles};
}

}  // namespace

// Applies the Triton GROUP_SIZE L2 swizzle to the program id of ragged-dot
// fusions when `group_size > 1`. The swizzle walks `group_size` consecutive
// rows of the schedule's tile grid per column, so the column operand block
// stays hot in L2 across a group:
//
//   width     = group_size * n_tiles
//   first_row = (pid // width) * group_size
//   gs        = min(rows - first_row, group_size)   // short last group
//   rem       = pid % width
//   remapped  = (first_row + rem % gs) * n_tiles + rem // gs
//
// kRaggedNonContracting groups whichever of M and N the schedule put outermost;
// kRaggedContracting groups the G slices.
//
// Returns `program_id` unchanged when the fusion does not qualify: group_size
// <= 1, a batch ragged dimension, a ragged dot that is not the fusion root,
// more than one tile per program, or a tile grid the swizzle cannot describe.
Value ApplyGroupSizeProgramIdRemapping(
    ImplicitLocOpBuilder& b, const HloFusionInstruction& fusion,
    const TiledHloComputation& tiled_computation, const Schedule& schedule,
    Value program_id, int64_t group_size) {
  // The tiles of a program are consecutive in the schedule, so permuting
  // program ids would reorder whole runs of tiles rather than single tiles.
  // One tile per program also makes the swizzle a permutation of the program
  // ids, which the `xla.range` below relies on.
  if (group_size <= 1 || schedule.GetNumTilesPerPid() != 1 ||
      schedule.num_pids != schedule.num_tiles) {
    return program_id;
  }

  // The ragged grid is partly derived from the root's shape, which only
  // matches the schedule if the ragged dot is the root.
  const auto* rd =
      ::xla::DynCast<HloRaggedDotInstruction>(fusion.fused_expression_root());
  if (rd == nullptr) {
    return program_id;
  }
  const auto& rdims = rd->ragged_dot_dimension_numbers();
  const auto& ddims = rdims.dot_dimension_numbers();
  const int64_t ragged_lhs = rdims.lhs_ragged_dimensions(0);
  // Batch variants are not supported.
  if (absl::c_count(ddims.lhs_batch_dimensions(), ragged_lhs) > 0) {
    return program_id;
  }

  const TilingSpace& tiling_space = tiled_computation.tiling_space();
  const bool is_contracting =
      absl::c_count(ddims.lhs_contracting_dimensions(), ragged_lhs) > 0;
  // kRaggedNonContracting folds everything above the fastest dimension into the
  // rows, which is only the plain (M, N) grouping if M and N are the only
  // parallel dimensions.
  std::optional<GridShape> grid;
  if (is_contracting) {
    grid = GetRaggedContractingGrid(tiling_space, *rd, schedule);
  } else if (tiling_space.num_parallel_dimensions() == 2) {
    grid = GetScheduleGrid(schedule);
  }
  // Ensure `schedule.num_pids` (which bounds `pid`, `rows`, `n_tiles`, and
  // `remapped`) and `group_size * n_tiles` fit in i32 without overflowing.
  constexpr int64_t kMaxI32 = std::numeric_limits<int32_t>::max();
  if (!grid.has_value() || grid->rows <= 1 || schedule.num_pids > kMaxI32 ||
      group_size > kMaxI32 / grid->n_tiles) {
    return program_id;  // Nothing to reorder.
  }

  const int64_t rows = grid->rows;
  const int64_t n_tiles = grid->n_tiles;

  // Cast pid to i32 for arithmetic (Triton program IDs are 32-bit).
  Value pid = Cast(b, program_id, b.getI32Type());
  auto ci = [&](int64_t v) { return CreateConst(b, b.getI32Type(), v); };
  Value gs = ci(group_size);
  Value width = ci(group_size * n_tiles);
  Value first_row =
      arith::MulIOp::create(b, arith::DivSIOp::create(b, pid, width), gs);
  Value rem = arith::RemSIOp::create(b, pid, width);
  Value rows_in_group = arith::MinSIOp::create(
      b, arith::SubIOp::create(b, ci(rows), first_row), gs);
  Value row = arith::AddIOp::create(
      b, first_row, arith::RemSIOp::create(b, rem, rows_in_group));
  Value col = arith::DivSIOp::create(b, rem, rows_in_group);
  Value remapped =
      arith::AddIOp::create(b, arith::MulIOp::create(b, row, ci(n_tiles)), col);
  // Cast back to index type for EmitterContext. The swizzle is a permutation,
  // so it keeps the bounds of the program id.
  auto index = arith::IndexCastOp::create(b, b.getIndexType(), remapped);
  index->setAttr("xla.range", b.getIndexArrayAttr({0, schedule.num_pids - 1}));
  return index;
}

// TODO(b/447133106): Contrary to the name, this function still does a lot of
// triton specific things. It should be migrated to use non-triton specific
// utilities.
//
// Creates the module and its entry function, lets `emit_body` fill in the
// function, and checks that only shared XTile ops were emitted.
absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> EmitXTileModuleWithBody(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    MLIRContext& mlir_context, const CollectiveEntrySpec& collective_spec,
    const std::optional<GpuComputeCapability>& gpu_cc,
    absl::FunctionRef<absl::Status(ImplicitLocOpBuilder&, xtile::EntryFuncOp)>
        emit_body) {
  const HloComputation* hlo_computation =
      fusion.fused_instructions_computation();
  VLOG(8) << "EmitXTileModule for  fusion " << fusion.ToString();
  VLOG(8) << "with computation " << hlo_computation->ToString();

  Location loc = mlir::NameLoc::get(
      mlir::StringAttr::get(&mlir_context, hlo_computation->name()));
  ImplicitLocOpBuilder b(loc, &mlir_context);

  mlir::OwningOpRef<mlir::ModuleOp> xtile_module =
      llvm_ir::CreateMlirModuleOp(loc);
  b.setInsertionPointToEnd(xtile_module->getBody());

  // Compute function argument types.
  ABSL_ASSIGN_OR_RETURN(SmallVector<Type> io_buffer_types,
                   GetFnArgTypes(b, fusion, collective_spec, gpu_cc));
  SmallVector<Type> scratch_buffer_types;
  Type signal_buffer_type;
  if (collective_spec.has_signal_and_rank) {
    signal_buffer_type =
        mlir::MemRefType::get({collective_spec.world_size}, b.getI64Type());
    scratch_buffer_types.assign(collective_spec.num_scratch_buffers,
                                signal_buffer_type);
  }

  auto fn = xtile::EntryFuncOp::create(b, fn_name, io_buffer_types,
                                       scratch_buffer_types, signal_buffer_type,
                                       {}, {});
  fn.addEntryBlock();
  if (collective_spec.has_signal_and_rank && collective_spec.world_size > 0) {
    fn.setArgAttr(fn.getRank().getArgNumber(), "xla.range",
                  b.getIndexArrayAttr({0, collective_spec.world_size - 1}));
  }

  ABSL_RETURN_IF_ERROR(emit_body(b, fn));
  if (VLOG_IS_ON(8)) {
    std::string s;
    llvm::raw_string_ostream os(s);
    xtile_module->print(os);
    XLA_VLOG_LINES(8, s);
  }
  // This should be enabled only in debug mode probably.
  {
    // Verify that the emitted module contains only ops from dialects that can
    // be shared between backends.
    mlir::PassManager pm(&mlir_context);
    pm.addPass(xtile::createVerifyLegalXTileOpsPass());
    tsl::StatusScopedDiagnosticHandler diagnostic_handler(&mlir_context);
    ABSL_RETURN_IF_ERROR(diagnostic_handler.consumeStatus(pm.run(*xtile_module)));
  }
  return xtile_module;
}

Value EvaluateBlockExpr(ImplicitLocOpBuilder& b, Value pid, int64_t num_pids,
                        SymbolicExpr expr) {
  CHECK_GT(num_pids, 0) << "EvaluateBlockExpr needs at least one block";
  CHECK(expr) << "EvaluateBlockExpr requires a non-null SymbolicExpr";
  if (expr.IsConstantValue(0)) {
    return MakeIndex(b, 0);
  }
  SymbolicExprContext* symbolic_expr_context =
      GetSymbolicExprContext(b.getContext());
  CHECK_EQ(expr.GetSymbolicExprContext(), symbolic_expr_context);
  SymbolicMap symbolic_map = SymbolicMap::Get(
      symbolic_expr_context, /*num_dimensions=*/1, /*num_symbols=*/0, {expr});
  return xla::ApplyIndexingOp::create(
             b, ValueRange{pid}, symbolic_map,
             {IndexingMap::Variable{{0, num_pids - 1}, "pid"}},
             /*range_vars=*/{})
      .getResult(0);
}

absl::Status EmitTileLoop(ImplicitLocOpBuilder& b, Value pid, int64_t num_pids,
                          SymbolicExpr count_expr, int32_t max_count,
                          absl::FunctionRef<absl::Status(Value)> body) {
  CHECK_GT(max_count, 0) << "EmitTileLoop max_count must be positive";
  mlir::OpBuilder::InsertionGuard guard(b);
  if (max_count == 1) {
    if (count_expr.IsConstantValue(1)) {
      return body(MakeIndex(b, 0));
    }
    Value count = EvaluateBlockExpr(b, pid, num_pids, count_expr);
    auto if_op = mlir::scf::IfOp::create(
        b,
        arith::CmpIOp::create(b, arith::CmpIPredicate::sgt, count,
                              MakeIndex(b, 0)),
        /*withElseRegion=*/false);
    b.setInsertionPointToStart(if_op.thenBlock());
    return body(MakeIndex(b, 0));
  }
  Value zero = MakeIndex(b, 0);
  Value one = MakeIndex(b, 1);
  Value count = EvaluateBlockExpr(b, pid, num_pids, count_expr);
  auto for_op = mlir::scf::ForOp::create(b, zero, count, one);
  b.setInsertionPointToStart(for_op.getBody());
  return body(for_op.getInductionVar());
}

absl::Status EmitTile(
    EmitterContext& emitter_ctx,
    absl::FunctionRef<absl::Status(
        const TiledHloInstruction& root, int64_t output_index,
        int64_t result_index, TensorValue value, const TileInfo& tile_info)>
        store) {
  return EmitTileImpl(emitter_ctx, store);
}

absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> EmitXTileModule(
    absl::string_view fn_name, const HloFusionInstruction& fusion,
    const ::xla::TiledHloComputation& tiled_computation,
    MLIRContext& mlir_context, const CollectiveEntrySpec& collective_spec,
    const std::optional<GpuComputeCapability>& gpu_cc, int num_tiles_per_pid,
    bool is_cpu, int64_t* absl_nullable num_pids, int64_t group_size) {
  VLOG(8) << "num_tiles_per_pid: " << num_tiles_per_pid
          << ", group_size: " << group_size;
  return EmitXTileModuleWithBody(
      fn_name, fusion, mlir_context, collective_spec, gpu_cc,
      [&](ImplicitLocOpBuilder& b, xtile::EntryFuncOp fn) -> absl::Status {
        ABSL_ASSIGN_OR_RETURN(auto schedule,
                         GetSchedule(tiled_computation, num_tiles_per_pid));
        ABSL_RETURN_IF_ERROR(EmitGeneric(b, fusion, tiled_computation, schedule, fn,
                                    is_cpu, group_size));
        if (num_pids != nullptr) {
          *num_pids = schedule.num_pids;
        }
        return absl::OkStatus();
      });
}

}  // namespace xla::xtile
