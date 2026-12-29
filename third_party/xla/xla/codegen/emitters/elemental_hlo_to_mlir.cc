/* Copyright 2024 The OpenXLA Authors.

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
#include "xla/codegen/emitters/elemental_hlo_to_mlir.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/node_hash_map.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "xla/codegen/emitters/computation_partitioner.h"
#include "xla/codegen/emitters/ir/xla_ops.h"
#include "xla/codegen/emitters/symbolic_expr_context_mlir.h"
#include "xla/codegen/emitters/transforms/lowering_utils.h"
#include "xla/codegen/emitters/type_util.h"
#include "xla/codegen/emitters/utils.h"
#include "xla/comparison_util.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/indexing_analysis.h"
#include "xla/hlo/analysis/indexing_map.h"
#include "xla/hlo/analysis/interval.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/symbolic_map.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/translate/hlo_to_mhlo/hlo_utils.h"
#include "xla/hlo/utils/hlo_invariants.h"
#include "xla/mlir_hlo/mhlo/IR/hlo_ops.h"
#include "xla/mlir_hlo/mhlo/transforms/map_mhlo_to_scalar_op.h"
#include "xla/primitive_util.h"
#include "xla/service/algorithm_util.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/errors.h"
#include "tsl/platform/statusor.h"

namespace xla {
namespace emitters {
namespace {

using llvm::SmallVector;
using llvm::SmallVectorImpl;
using mlir::Block;
using mlir::FloatType;
using mlir::ImplicitLocOpBuilder;
using mlir::IntegerType;
using mlir::IRMapping;
using mlir::Location;
using mlir::MLIRContext;
using mlir::OpBuilder;
using mlir::Value;
using mlir::ValueRange;
using mlir::arith::AndIOp;
using mlir::arith::CmpIOp;
using mlir::arith::CmpIPredicate;
using mlir::arith::ConstantIndexOp;
using mlir::arith::ConstantOp;
using mlir::scf::IfOp;
using mlir::scf::YieldOp;

namespace arith = ::mlir::arith;
namespace mhlo = ::mlir::mhlo;
namespace scf = ::mlir::scf;

using OperandProvider = std::function<absl::StatusOr<SmallVector<Value, 1>>(
    const HloInstruction* instr, int index, ValueRange indices)>;

// Same as EmitLoopNest, but the body building function can return an error
// which gets returned from EmitLoopNestWithStatus.
absl::StatusOr<ValueRange> EmitLoopNestWithStatus(
    ImplicitLocOpBuilder& b, ValueRange dim_values, ValueRange iter_args_inits,
    const IndexingMap& indexing_map,
    mlir::function_ref<absl::StatusOr<SmallVector<Value>>(
        ValueRange /*iter_args*/, ValueRange /*dim_values*/,
        ValueRange /*symbol_values*/)>
        create_body) {
  absl::Status status = absl::OkStatus();

  auto result = EmitLoopNest(
      b, dim_values, iter_args_inits, indexing_map,
      [&](ValueRange iter_args, ValueRange dim_values,
          ValueRange symbol_values) -> SmallVector<Value> {
        auto body_result = create_body(iter_args, dim_values, symbol_values);
        if (!body_result.ok()) {
          status = std::move(body_result.status());
          return ValueRange{};
        }

        return std::move(body_result.value());
      });

  if (!status.ok()) {
    return status;
  }
  return result;
}

// HLO opcodes that we never support.
static auto& kUnsupportedOps =
    *new llvm::DenseSet<HloOpcode>{HloOpcode::kAddDependency,
                                   HloOpcode::kAfterAll,
                                   HloOpcode::kAllGather,
                                   HloOpcode::kAllGatherDone,
                                   HloOpcode::kAllGatherStart,
                                   HloOpcode::kAllReduce,
                                   HloOpcode::kAllReduceDone,
                                   HloOpcode::kAllReduceStart,
                                   HloOpcode::kAllToAll,
                                   HloOpcode::kAsyncDone,
                                   HloOpcode::kAsyncStart,
                                   HloOpcode::kAsyncUpdate,
                                   HloOpcode::kBatchNormGrad,
                                   HloOpcode::kBatchNormInference,
                                   HloOpcode::kBatchNormTraining,
                                   HloOpcode::kCholesky,
                                   HloOpcode::kCollectiveBroadcast,
                                   HloOpcode::kCollectivePermute,
                                   HloOpcode::kCollectivePermuteDone,
                                   HloOpcode::kCollectivePermuteStart,
                                   HloOpcode::kCollectiveReduce,
                                   HloOpcode::kCopyDone,
                                   HloOpcode::kCopyStart,
                                   HloOpcode::kCustomCall,
                                   HloOpcode::kDotGeneral,
                                   HloOpcode::kDynamicReshape,
                                   HloOpcode::kFft,
                                   HloOpcode::kFusion,
                                   HloOpcode::kGetDimensionSize,
                                   HloOpcode::kOptimizationBarrier,
                                   HloOpcode::kInfeed,
                                   HloOpcode::kOutfeed,
                                   HloOpcode::kPartitionId,
                                   HloOpcode::kRaggedAllToAll,
                                   HloOpcode::kRaggedDot,
                                   HloOpcode::kRecv,
                                   HloOpcode::kRecvDone,
                                   HloOpcode::kReduceScatter,
                                   HloOpcode::kReplicaId,
                                   HloOpcode::kRng,
                                   HloOpcode::kRngBitGenerator,
                                   HloOpcode::kRngGetAndUpdateState,
                                   HloOpcode::kScaledDot,
                                   HloOpcode::kScan,
                                   HloOpcode::kScatter,
                                   HloOpcode::kSelectAndScatter,
                                   HloOpcode::kSend,
                                   HloOpcode::kSendDone,
                                   HloOpcode::kSetDimensionSize,
                                   HloOpcode::kShuffle,
                                   HloOpcode::kSort,
                                   HloOpcode::kTopK,
                                   HloOpcode::kTriangularSolve,
                                   HloOpcode::kWhile,
                                   HloOpcode::kConditional,
                                   HloOpcode::kStochasticConvert,
                                   HloOpcode::kCall};

absl::StatusOr<Value> GetSingleOperandValue(
    const OperandProvider& operand_provider, const HloInstruction* instr,
    int operand_index, ValueRange indices) {
  ABSL_ASSIGN_OR_RETURN(auto operand,
                   operand_provider(instr, operand_index, indices));
  TF_RET_CHECK(operand.size() == 1) << "Expected operand to be a single value.";
  return operand.front();
}

absl::StatusOr<SmallVector<Value, 1>> EmitReduce(
    const HloInstruction* instr, ValueRange indices,
    const OperandProvider& operand_provider,
    const CallTargetProvider& call_target_provider, ImplicitLocOpBuilder& b,
    SymbolicExprContext* symbolic_expr_context) {
  HloInstructionIndexing indexing =
      ComputeOutputToInputIndexing(instr, 0, symbolic_expr_context);
  const IndexingMap& indexing_map = indexing.indexing_maps[0].begin()->map();

  SmallVector<Value, 1> init_values;
  for (int i = instr->operand_count() / 2; i < instr->operand_count(); ++i) {
    ABSL_ASSIGN_OR_RETURN(init_values.emplace_back(),
                     GetSingleOperandValue(operand_provider, instr, i, {}));
  }

  auto body =
      [&](ValueRange iter_args, ValueRange dim_values,
          ValueRange symbol_values) -> absl::StatusOr<SmallVector<Value>> {
    auto indices = ApplyIndexing(indexing_map, dim_values, symbol_values, b);
    SmallVector<Value, 2> args{iter_args};
    for (int i = 0; i < instr->operand_count() / 2; ++i) {
      ABSL_ASSIGN_OR_RETURN(
          args.emplace_back(),
          GetSingleOperandValue(operand_provider, instr, i, indices));
    }
    auto reducer = call_target_provider(
        instr->called_computations().front()->root_instruction());
    mlir::func::CallOp call_op = mlir::func::CallOp::create(b, reducer, args);
    call_op->setAttr("xla.is_reduction", b.getUnitAttr());
    return call_op.getResults();
  };

  return EmitLoopNestWithStatus(b, indices, init_values, indexing_map, body);
}

absl::StatusOr<SmallVector<Value, 1>> EmitReduceWindow(
    const HloInstruction* instr, ValueRange indices,
    const OperandProvider& operand_provider,
    const CallTargetProvider& call_target_provider, ImplicitLocOpBuilder& b,
    SymbolicExprContext* symbolic_expr_context) {
  HloInstructionIndexing indexing =
      ComputeOutputToInputIndexing(instr, 0, symbolic_expr_context);
  IndexingMap indexing_map = indexing.indexing_maps[0].begin()->map();
  indexing_map.RescaleSymbols();

  auto reduce_window = DynCast<HloReduceWindowInstruction>(instr);
  CHECK(reduce_window != nullptr);

  SmallVector<Value, 1> init_values;
  for (auto [index, init_value] :
       llvm::enumerate(reduce_window->init_values())) {
    ABSL_ASSIGN_OR_RETURN(
        init_values.emplace_back(),
        GetSingleOperandValue(operand_provider, instr,
                              reduce_window->input_count() + index, {}));
  }

  auto body =
      [&](ValueRange iter_args, ValueRange dim_values,
          ValueRange symbol_values) -> absl::StatusOr<SmallVector<Value>> {
    auto indices = ApplyIndexing(indexing_map, dim_values, symbol_values, b);
    SmallVector<Value, 2> args{iter_args};
    for (auto [index, input] : llvm::enumerate(reduce_window->inputs())) {
      ABSL_ASSIGN_OR_RETURN(
          args.emplace_back(),
          GetSingleOperandValue(operand_provider, instr, index, indices));
    }

    auto reducer = call_target_provider(
        instr->called_computations().front()->root_instruction());
    mlir::func::CallOp call_op = mlir::func::CallOp::create(b, reducer, args);
    call_op->setAttr("xla.is_reduction", b.getUnitAttr());
    return call_op.getResults();
  };

  return EmitLoopNestWithStatus(b, indices, init_values, indexing_map, body);
}

absl::StatusOr<SmallVector<Value, 1>> EmitConcat(
    const HloInstruction* instr, ValueRange indices,
    const OperandProvider& operand_provider, ImplicitLocOpBuilder& b) {
  auto result_element_type =
      PrimitiveTypeToMlirType(instr->shape().element_type(), b);
  int concat_dim =
      Cast<HloConcatenateInstruction>(instr)->concatenate_dimension();
  SmallVector<Value, 3> operand_indices = indices;
  SmallVector<int64_t, 3> offsets{0};
  for (auto* operand : instr->operands()) {
    offsets.push_back(offsets.back() + operand->shape().dimensions(concat_dim));
  }

  std::function<absl::StatusOr<SmallVector<Value, 1>>(int64_t, int64_t)>
      generate_concat;
  generate_concat = [&](int64_t begin,
                        int64_t end) -> absl::StatusOr<SmallVector<Value, 1>> {
    // If there's just one operand in the range, emit it.
    if (begin == end - 1) {
      operand_indices[concat_dim] = arith::SubIOp::create(
          b, indices[concat_dim], ConstantIndexOp::create(b, offsets[begin]));
      ABSL_ASSIGN_OR_RETURN(auto operand,
                       operand_provider(instr, begin, operand_indices));
      return operand;
    }

    int64_t mid = (begin + end) / 2;  // No risk of overflow.
    auto if_op =
        IfOp::create(b, mlir::TypeRange{result_element_type},
                     CmpIOp::create(b, CmpIPredicate::ult, indices[concat_dim],
                                    ConstantIndexOp::create(b, offsets[mid])),
                     true, true);

    b.setInsertionPointToStart(if_op.getBody(0));
    ABSL_ASSIGN_OR_RETURN(auto left_val, generate_concat(begin, mid));
    YieldOp::create(b, left_val);

    b.setInsertionPointToStart(if_op.getBody(1));
    ABSL_ASSIGN_OR_RETURN(auto right_val, generate_concat(mid, end));
    YieldOp::create(b, right_val);
    b.setInsertionPointAfter(if_op);

    return if_op.getResults();
  };

  return generate_concat(0, instr->operand_count());
}

absl::Status ValidateDynamicIndexIsCanonical(const HloInstruction* instr) {
  const HloDynamicIndexInstruction* dynamic_index_instruction =
      Cast<HloDynamicIndexInstruction>(instr);
  if (!absl::c_all_of(dynamic_index_instruction->index_operands(),
                      [](const HloInstruction* operand) {
                        return ShapeUtil::IsScalar(operand->shape());
                      })) {
    return absl::FailedPreconditionError(
        absl::StrCat("Dynamic indexing instruction with non-scalar index is "
                     "not supported. Make sure that 'dynamic-index-splitter' "
                     "pass was exectuted to canonicalize the indices: ",
                     instr->ToString()));
  }
  return absl::OkStatus();
}

absl::StatusOr<SmallVector<Value, 1>> EmitDynamicSlice(
    const HloInstruction* instr, ValueRange indices,
    const OperandProvider& operand_provider, ImplicitLocOpBuilder& b) {
  ABSL_RETURN_IF_ERROR(ValidateDynamicIndexIsCanonical(instr));

  SmallVector<Value, 3> input_indices(indices);

  const auto& input_shape = instr->operand(0)->shape();
  for (int i = 0; i < input_shape.dimensions().size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(auto offset,
                     GetSingleOperandValue(operand_provider, instr, i + 1, {}));
    offset =
        ClampIndex(offset,
                   primitive_util::IsUnsignedIntegralType(
                       instr->operand(i + 1)->shape().element_type()),
                   input_shape.dimensions(i) - instr->shape().dimensions(i), b);
    input_indices[i] = arith::AddIOp::create(b, input_indices[i], offset);
  }

  return operand_provider(instr, 0, input_indices);
}

absl::StatusOr<SmallVector<Value, 1>> EmitDynamicUpdateSlice(
    const HloInstruction* instr, ValueRange indices,
    const OperandProvider& operand_provider, ImplicitLocOpBuilder& b) {
  ABSL_RETURN_IF_ERROR(ValidateDynamicIndexIsCanonical(instr));

  auto result_element_type =
      PrimitiveTypeToMlirType(instr->shape().element_type(), b);
  Value is_in_bounds =
      ConstantOp::create(b, b.getIntegerAttr(b.getI1Type(), 1));
  mlir::SmallVector<Value, 3> update_indices;
  const auto& updates_shape = instr->operand(1)->shape();
  for (int i = 0; i < instr->shape().dimensions().size(); ++i) {
    int64_t update_size = updates_shape.dimensions(i);
    ABSL_ASSIGN_OR_RETURN(auto start_index,
                     GetSingleOperandValue(operand_provider, instr, i + 2, {}));
    start_index = ClampIndex(start_index,
                             primitive_util::IsUnsignedIntegralType(
                                 instr->operand(i + 2)->shape().element_type()),
                             instr->shape().dimensions(i) - update_size, b);

    auto end_index = arith::AddIOp::create(
        b, start_index, ConstantOp::create(b, b.getIndexAttr(update_size)));

    is_in_bounds = AndIOp::create(
        b, is_in_bounds,
        CmpIOp::create(b, CmpIPredicate::sge, indices[i], start_index));
    is_in_bounds = AndIOp::create(
        b, is_in_bounds,
        CmpIOp::create(b, CmpIPredicate::slt, indices[i], end_index));

    update_indices.push_back(arith::SubIOp::create(b, indices[i], start_index));
  }

  auto if_op = IfOp::create(b, mlir::TypeRange{result_element_type},
                            is_in_bounds, true, true);
  b.setInsertionPointToStart(if_op.getBody(0));
  ABSL_ASSIGN_OR_RETURN(
      auto updated_value,
      GetSingleOperandValue(operand_provider, instr, 1, update_indices));
  YieldOp::create(b, updated_value);

  b.setInsertionPointToStart(if_op.getBody(1));
  ABSL_ASSIGN_OR_RETURN(auto original_value,
                   GetSingleOperandValue(operand_provider, instr, 0, indices));
  YieldOp::create(b, original_value);

  b.setInsertionPointAfter(if_op);
  return if_op.getResults();
}

absl::StatusOr<SmallVector<Value, 1>> EmitGather(
    const HloInstruction* instr, ValueRange indices,
    const OperandProvider& operand_provider, ImplicitLocOpBuilder& b) {
  const auto* gather = Cast<HloGatherInstruction>(instr);
  CHECK(IsSimplifiedGather(gather))
      << "Non-simplified HLO Gather is not supported.";
  auto row = indices[0];
  auto zero = ConstantIndexOp::create(b, 0);
  // Gather allows the index vector to contain fewer elements than the rank
  // of the input. In that case, the remaining indices are 0.
  SmallVector<Value, 3> operand_indices(
      instr->operand(0)->shape().dimensions().size(), zero);

  // Produce start indices.
  // HLO allows the index vector dimension to be implicit, and the algebraic
  // simplifier prefers this form. Therefore, we need to check the rank of the
  // indices here and do the implicit reshape in place.
  const auto& indices_shape = instr->operand(1)->shape();
  const auto& dim_numbers = gather->gather_dimension_numbers();
  const auto& start_index_map = dim_numbers.start_index_map();
  for (auto [i, operand_dim] : llvm::enumerate(start_index_map)) {
    auto i_val = i == 0 ? zero : ConstantIndexOp::create(b, i);
    int64_t slice_size = gather->gather_slice_sizes()[operand_dim];
    int64_t input_size = gather->operand(0)->shape().dimensions()[operand_dim];
    // Read and clamp index.
    ABSL_ASSIGN_OR_RETURN(auto input_index,
                     operand_provider(instr, 1,
                                      indices_shape.dimensions().size() == 1
                                          ? ValueRange{row}
                                          : ValueRange{row, i_val}));
    TF_RET_CHECK(input_index.size() == 1)
        << "Expected operand to be a single value.";
    operand_indices[operand_dim] =
        ClampIndex(input_index.front(),
                   primitive_util::IsUnsignedIntegralType(
                       instr->operand(1)->shape().element_type()),
                   input_size - slice_size, b);
  }

  // Add offsets.
  for (int i = 0; i < operand_indices.size(); ++i) {
    operand_indices[i] =
        b.createOrFold<arith::AddIOp>(operand_indices[i], indices[i + 1]);
  }

  return operand_provider(instr, 0, operand_indices);
}

// For a given instruction, deduces the indices of each parameter that are
// needed for a given output index.
SmallVector<SmallVector<Value, 3>, 2> GetInputIndices(
    const HloInstructionIndexing& indexing, ValueRange output_indices,
    ImplicitLocOpBuilder& b) {
  SmallVector<SmallVector<Value, 3>, 2> indices;
  for (auto& maps : indexing.indexing_maps) {
    CHECK_EQ(maps.size(), 1);
    CHECK(!maps.begin()->IsUndefined());
    indices.push_back(
        ApplyIndexing(maps.begin()->map(), output_indices, {}, b));
  }
  return indices;
}

absl::StatusOr<SmallVector<Value, 1>> EmitPad(
    const HloInstruction* instr, ValueRange indices,
    const OperandProvider& operand_provider, ImplicitLocOpBuilder& b,
    SymbolicExprContext* symbolic_expr_context) {
  auto result_element_type =
      PrimitiveTypeToMlirType(instr->shape().element_type(), b);
  auto indexing = ComputeOutputToInputIndexing(instr, 0, symbolic_expr_context);
  const IndexingMap& indexing_map = indexing.indexing_maps[0].begin()->map();
  Value is_in_bounds = CheckConstraints(indexing_map, indices, {}, b);

  auto if_op = IfOp::create(b, mlir::TypeRange{result_element_type},
                            is_in_bounds, true, true);
  b.setInsertionPointToStart(if_op.getBody(0));
  ABSL_ASSIGN_OR_RETURN(auto input_value,
                   GetSingleOperandValue(
                       operand_provider, instr, 0,
                       GetInputIndices(indexing, indices,
                                       b)[0 /* indexing for operand 0 */]));
  YieldOp::create(b, input_value);

  b.setInsertionPointToStart(if_op.getBody(1));
  ABSL_ASSIGN_OR_RETURN(auto padding_value,
                   GetSingleOperandValue(operand_provider, instr, 1, {}));
  YieldOp::create(b, padding_value);

  b.setInsertionPointAfter(if_op);
  return {{if_op.getResult(0)}};
}

absl::StatusOr<Value> EmitMulAdd(Value lhs, Value rhs, Value accumulator,
                                 PrimitiveType result_element_type,
                                 mlir::Type accumulator_type,
                                 ImplicitLocOpBuilder& b) {
  if (primitive_util::IsFloatingPointType(result_element_type)) {
    if (result_element_type == PrimitiveType::BF16) {
      lhs = EmitFloatCast(lhs, b.getF32Type(), b);
      rhs = EmitFloatCast(rhs, b.getF32Type(), b);
    }
    Value casted =
        EmitFloatCast(arith::MulFOp::create(b, lhs, rhs), accumulator_type, b);
    return arith::AddFOp::create(b, accumulator, casted);
  }
  if (result_element_type == PrimitiveType::PRED) {
    return arith::OrIOp::create(b, accumulator,
                                arith::AndIOp::create(b, lhs, rhs));
  }
  if (primitive_util::IsComplexType(result_element_type)) {
    // Handle complex types (e.g., C64, C128)
    Value mul = mlir::complex::MulOp::create(b, accumulator_type, lhs, rhs);
    return mlir::complex::AddOp::create(b, accumulator_type, accumulator, mul);
  }
  return arith::AddIOp::create(b, accumulator,
                               arith::MulIOp::create(b, lhs, rhs));
}

mlir::Type GetAccumulatorType(const HloInstruction* instr,
                              mlir::Type result_element_type,
                              ImplicitLocOpBuilder& b) {
  if (result_element_type.isBF16() ||
      (result_element_type.isF16() &&
       instr->precision_config().algorithm() ==
           PrecisionConfig::ALG_DOT_F16_F16_F32)) {
    return b.getF32Type();
  }
  return result_element_type;
}

absl::StatusOr<SmallVector<Value, 1>> EmitDotLoop(
    const HloInstruction* instr, ValueRange indices,
    const OperandProvider& operand_provider, ImplicitLocOpBuilder& b,
    SymbolicExprContext* symbolic_expr_context) {
  auto result_element_type =
      PrimitiveTypeToMlirType(instr->shape().element_type(), b);
  HloInstructionIndexing indexing = ComputeOutputToInputIndexing(
      instr, /*output_id=*/0, symbolic_expr_context);
  const IndexingMap& lhs_indexing_map =
      indexing.indexing_maps.at(0).begin()->map();
  const IndexingMap& rhs_indexing_map =
      indexing.indexing_maps.at(1).begin()->map();

  const mlir::Type accumulator_type =
      GetAccumulatorType(instr, result_element_type, b);
  Value accum_init_value;
  if (auto complex_ty = mlir::dyn_cast<mlir::ComplexType>(accumulator_type)) {
    // For complex, build real-zero and imag-zero separately:
    mlir::Type element_ty = complex_ty.getElementType();

    // E.g. float zero
    auto real_zero = arith::ConstantOp::create(b, b.getZeroAttr(element_ty));
    auto imag_zero = arith::ConstantOp::create(b, b.getZeroAttr(element_ty));

    // Create a complex<element_ty> from these two scalars
    accum_init_value =
        mlir::complex::CreateOp::create(b, complex_ty, real_zero, imag_zero);
  } else {
    // For non-complex, just build a float or integer zero directly
    accum_init_value =
        arith::ConstantOp::create(b, b.getZeroAttr(accumulator_type));
  }

  size_t rhs_symbol_count = rhs_indexing_map.GetSymbolCount();

  auto body =
      [&](ValueRange iter_args, ValueRange dim_values,
          ValueRange symbol_values) -> absl::StatusOr<SmallVector<Value>> {
    auto lhs_indices =
        ApplyIndexing(lhs_indexing_map, dim_values, symbol_values, b);
    auto rhs_indices =
        ApplyIndexing(rhs_indexing_map, dim_values,
                      symbol_values.take_front(rhs_symbol_count), b);

    ABSL_ASSIGN_OR_RETURN(Value lhs_value,
                     GetSingleOperandValue(operand_provider, instr,
                                           /*operand_index=*/0, lhs_indices));
    ABSL_ASSIGN_OR_RETURN(Value rhs_value,
                     GetSingleOperandValue(operand_provider, instr,
                                           /*operand_index=*/1, rhs_indices));
    Value accum = iter_args[0];

    if (algorithm_util::IsBf16ToF32AlgorithmRequested(instr)) {
      Value lhs_trunc = arith::TruncFOp::create(b, b.getBF16Type(), lhs_value);
      lhs_value = arith::ExtFOp::create(b, b.getF32Type(), lhs_trunc);
      Value rhs_trunc = arith::TruncFOp::create(b, b.getBF16Type(), rhs_value);
      rhs_value = arith::ExtFOp::create(b, b.getF32Type(), rhs_trunc);
    }

    ABSL_ASSIGN_OR_RETURN(
        accum, EmitMulAdd(lhs_value, rhs_value, accum,
                          instr->shape().element_type(), accumulator_type, b));
    return {{accum}};
  };

  ABSL_ASSIGN_OR_RETURN(ValueRange results,
                   EmitLoopNestWithStatus(b, indices, {accum_init_value},
                                          lhs_indexing_map, body));
  TF_RET_CHECK(results.size() == 1);
  if (accumulator_type != result_element_type) {
    return {{EmitFloatCast(results.front(), result_element_type, b)}};
  }
  return {{results.front()}};
}

absl::StatusOr<SmallVector<Value, 1>> EmitDot(
    const HloInstruction* instr, ValueRange indices,
    const OperandProvider& operand_provider, ImplicitLocOpBuilder& b,
    SymbolicExprContext* symbolic_expr_context) {
  VLOG(10) << "EmitDot: " << instr->ToString();

  if (!algorithm_util::IsSupportedByElementalDotEmitter(
          instr->precision_config().algorithm())) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Algorithm not supported by the ElementalDotEmitter: %s",
        PrecisionConfig::Algorithm_Name(
            instr->precision_config().algorithm())));
  }
  auto* dot = DynCast<HloDotInstruction>(instr);
  TF_RET_CHECK(dot != nullptr);

  return EmitDotLoop(instr, indices, operand_provider, b,
                     symbolic_expr_context);
}

absl::StatusOr<SmallVector<Value, 1>> EmitConvolution(
    const HloInstruction* instr, ValueRange indices,
    const OperandProvider& operand_provider, ImplicitLocOpBuilder& b,
    SymbolicExprContext* symbolic_expr_context) {
  VLOG(10) << "EmitConvolution: " << instr->ToString();
  return EmitDotLoop(instr, indices, operand_provider, b,
                     symbolic_expr_context);
}

absl::StatusOr<SmallVector<Value, 1>> EmitParameter(const HloInstruction* instr,
                                                    mlir::func::FuncOp this_fn,
                                                    ValueRange indices,
                                                    ImplicitLocOpBuilder& b) {
  Value value = this_fn.getArgument(instr->parameter_number());
  if (mlir::isa<mlir::TensorType>(value.getType())) {
    value = mlir::tensor::ExtractOp::create(b, value, indices);
  } else {
    TF_RET_CHECK(indices.empty());
  }
  return {{value}};
}

template <typename MhloOp, typename... ExtraArgs>
SmallVector<Value, 1> MapHloOp(mlir::Type result_type,
                               llvm::ArrayRef<mlir::Type> arg_types,
                               llvm::ArrayRef<Value> args,
                               llvm::ArrayRef<mlir::NamedAttribute> attributes,
                               ImplicitLocOpBuilder& b,
                               ExtraArgs&&... extra_args) {
  Value result = mhlo::MhloOpToStdScalarOp::mapOpOfType<MhloOp>(
      b.getLoc(), result_type, arg_types,
      typename MhloOp::Adaptor(args, std::forward<ExtraArgs>(extra_args)...),
      attributes, &b);
  if (result.getType().isInteger(1)) {
    result = mlir::arith::ExtUIOp::create(b, b.getI8Type(), result);
  }
  return {result};
}

template <typename MhloOp>
SmallVector<Value, 1> MapElementwiseOp(
    llvm::ArrayRef<mlir::Type> arg_types, llvm::ArrayRef<Value> args,
    ImplicitLocOpBuilder& b,
    llvm::ArrayRef<mlir::NamedAttribute> attributes = {}) {
  // We use the last argument's type because of select.
  return MapHloOp<MhloOp>(args.back().getType(), arg_types, args, attributes,
                          b);
}

}  // namespace

SmallVector<Value, 3> ApplyIndexing(IndexingMap map, ValueRange dims,
                                    ValueRange symbols, ImplicitLocOpBuilder& b,
                                    bool preserve_result_ranges) {
  SmallVector<Value, 3> results;
  results.reserve(map.GetNumResults());
  bool should_preserve_ranges = preserve_result_ranges && !map.IsKnownEmpty();
  SmallVector<Interval> result_ranges;
  if (should_preserve_ranges) {
    result_ranges = map.ComputeResultRanges();
  }
  for (unsigned int i = 0; i < map.GetNumResults(); ++i) {
    IndexingMap sub_map = map.GetSubMap(i);
    // Annotating the op with `xla.range` keeps `ApplyIndexingOp::fold` from
    // folding it to an operand whose range is not contained in `result_range`.
    std::optional<Interval> result_range;
    if (should_preserve_ranges &&
        sub_map.GetSymbolicMap().GetResult(0).GetType() ==
            SymbolicExprType::kVariable &&
        result_ranges[i].IsFeasible() && !result_ranges[i].IsUnconstrained()) {
      result_range = result_ranges[i];
    }
    SmallVector<Value, 1> result;
    b.createOrFold<ApplyIndexingOp>(result, dims, symbols, std::move(sub_map),
                                    result_range);
    results.append(result);
  }
  return results;
}

Value CheckConstraint(Value constrained_value, Interval range,
                      ImplicitLocOpBuilder& b) {
  auto lb = ConstantOp::create(b, b.getIndexAttr(range.lower));
  if (range.IsPoint()) {
    return CmpIOp::create(b, CmpIPredicate::eq, constrained_value, lb);
  }
  auto ub = ConstantOp::create(b, b.getIndexAttr(range.upper));
  auto ge_than_lb =
      CmpIOp::create(b, CmpIPredicate::sge, constrained_value, lb);
  auto le_than_ub =
      CmpIOp::create(b, CmpIPredicate::sle, constrained_value, ub);
  return AndIOp::create(b, ge_than_lb, le_than_ub);
}

Value CheckConstraints(const IndexingMap& map, ValueRange dims,
                       ValueRange symbols, ImplicitLocOpBuilder& b) {
  SmallVector<SymbolicExpr> expressions;
  for (auto&& [expression, _] : map.GetSymbolicConstraints()) {
    expressions.push_back(expression);
  }

  // Construct an indexing for the constraints, so we can use `apply_indexing`.
  auto input_map = map.GetSymbolicMap();
  IndexingMap constraints_map(
      SymbolicMap::Get(input_map.GetSymbolicExprContext(),
                       input_map.GetNumDims(), input_map.GetNumSymbols(),
                       expressions),
      map.GetDimVars(), map.GetRangeVars(), map.GetRTVars());
  SmallVector<Value, 1> constraints_values =
      ApplyIndexing(constraints_map, dims, symbols, b);

  Value ret = ConstantOp::create(b, b.getIntegerAttr(b.getI1Type(), 1));
  for (auto&& [value, expression_and_range] :
       llvm::zip(constraints_values, map.GetSymbolicConstraints())) {
    ret = AndIOp::create(
        b, ret, CheckConstraint(value, expression_and_range.second, b));
  }
  for (auto&& [index, bound] : llvm::enumerate(map.GetDimensionBounds())) {
    ret = AndIOp::create(b, ret, CheckConstraint(dims[index], bound, b));
  }
  return ret;
}

namespace {

absl::StatusOr<SmallVector<Value, 1>> EmitTuple(
    const HloInstruction* instr, ValueRange indices,
    const OperandProvider& operand_provider, ImplicitLocOpBuilder& builder,
    SymbolicExprContext* symbolic_expr_context) {
  const auto* first_shape = &instr->shape().tuple_shapes(0);
  while (first_shape->IsTuple()) {
    first_shape = &first_shape->tuple_shapes(0);
  }
  CHECK_EQ(first_shape->dimensions().size(), indices.size())
      << "Indices for tuple must be for the first tuple element";
  SmallVector<Value, 1> operands;
  for (int i = 0; i < instr->operand_count(); ++i) {
    SmallVector<Value> operand_indices;
    // The tuple shapes only need to be bitcast compatible, so insert
    // bitcasts where necessary.
    const auto* operand = instr->operand(i);
    const auto* operand_index_shape = &operand->shape();
    while (operand_index_shape->IsTuple()) {
      operand_index_shape = &operand_index_shape->tuple_shapes(0);
    }
    if (i > 0 && !ShapeUtil::EqualIgnoringElementType(*first_shape,
                                                      *operand_index_shape)) {
      auto operand_map = GetBitcastMap(*first_shape, *operand_index_shape,
                                       symbolic_expr_context);
      operand_indices = ApplyIndexing(operand_map, indices, {}, builder);
    } else {
      operand_indices = indices;
    }
    ABSL_ASSIGN_OR_RETURN(auto values, operand_provider(instr, i, operand_indices));
    operands.append(values);
  }
  return operands;
}

absl::StatusOr<SmallVector<Value, 1>> EmitConstant(
    const HloInstruction* instr, ValueRange indices,
    ImplicitLocOpBuilder& builder) {
  mlir::Type result_element_type =
      PrimitiveTypeToMlirType(instr->shape().element_type(), builder);
  ABSL_ASSIGN_OR_RETURN(auto value_attr, CreateDenseElementsAttrFromLiteral(
                                        instr->literal(), builder));
  // Convert the constant element type if needed.
  if (primitive_util::IsUnsignedIntegralType(instr->shape().element_type())) {
    value_attr = value_attr.mapValues(result_element_type,
                                      [](const llvm::APInt& i) { return i; });
  } else if (instr->shape().element_type() == PrimitiveType::PRED) {
    value_attr = value_attr.mapValues(
        result_element_type, [](const llvm::APInt& i) { return i.zext(8); });
  }

  if (ShapeUtil::IsEffectiveScalar(instr->shape())) {
    if (primitive_util::IsComplexType(instr->shape().element_type())) {
      return {{mlir::complex::ConstantOp::create(
          builder, result_element_type,
          mlir::cast<mlir::ArrayAttr>(
              value_attr.getValues<mlir::Attribute>()[0]))}};
    }
    auto val =
        mlir::cast<mlir::TypedAttr>(value_attr.getValues<mlir::Attribute>()[0]);
    return {{ConstantOp::create(builder, val).getResult()}};
  }
  auto constant = ConstantOp::create(builder, value_attr).getResult();
  return {{mlir::tensor::ExtractOp::create(builder, constant, indices)}};
}

// Returns true if `HloToMlir` lowers `opcode` with a dedicated emitter (see
// `EmitWithDedicatedEmitter`). These emitters request their operands from the
// operand provider themselves, so their operand indices can't be computed
// upfront.
bool HasDedicatedEmitter(HloOpcode opcode) {
  switch (opcode) {
    case HloOpcode::kConcatenate:
    case HloOpcode::kConstant:
    case HloOpcode::kConvolution:
    case HloOpcode::kDot:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kGather:
    case HloOpcode::kIota:
    case HloOpcode::kPad:
    case HloOpcode::kParameter:
    case HloOpcode::kReduce:
    case HloOpcode::kReduceWindow:
    case HloOpcode::kTuple:
      return true;
    default:
      return false;
  }
}

bool CanPrecomputeOperandIndices(const HloInstruction* instr) {
  return !HasDedicatedEmitter(instr->opcode()) &&
         !kUnsupportedOps.contains(instr->opcode());
}

SmallVector<SmallVector<Value, 3>, 2> ComputeOperandIndices(
    const HloInstruction* instr, ValueRange indices,
    ImplicitLocOpBuilder& builder, SymbolicExprContext* symbolic_expr_context) {
  if (instr->opcode() == HloOpcode::kGetTupleElement) {
    return {SmallVector<Value, 3>(indices.begin(), indices.end())};
  }
  bool is_elementwise = HloInstruction::IsOpElementwise(instr->opcode()) ||
                        instr->opcode() == HloOpcode::kMap;
  if (is_elementwise && instr->shape().IsArray()) {
    // Check if the instruction is really elementwise. There may be some
    // broadcasting.
    int64_t rank = instr->shape().dimensions().size();
    is_elementwise &=
        absl::c_all_of(instr->operands(), [&](const HloInstruction* operand) {
          return operand->shape().dimensions().size() == rank;
        });
  }

  if (is_elementwise) {
    // Avoid materializing the input indices for elementwise ops.
    return SmallVector<SmallVector<Value, 3>, 2>(
        instr->operand_count(),
        SmallVector<Value, 3>(indices.begin(), indices.end()));
  }
  return GetInputIndices(
      ComputeOutputToInputIndexing(instr, 0, symbolic_expr_context), indices,
      builder);
}

absl::StatusOr<SmallVector<Value, 2>> GetOperands(
    const HloInstruction* instr,
    llvm::ArrayRef<SmallVector<Value, 3>> input_indices,
    const OperandProvider& operand_provider) {
  SmallVector<Value, 2> operands;
  operands.reserve(input_indices.size());
  for (auto&& [operand_number, operand_indices] :
       llvm::enumerate(input_indices)) {
    ABSL_ASSIGN_OR_RETURN(operands.emplace_back(),
                     GetSingleOperandValue(operand_provider, instr,
                                           operand_number, operand_indices));
  }
  CHECK_NE(operands.size(), 0);
  for (auto [index, operand] : llvm::enumerate(operands)) {
    // Nulls can be pretty hard to debug, so guard against them here. The MHLO
    // conversion functions like to return nullptr for errors.
    TF_RET_CHECK(operand != nullptr) << "null operand at index " << index
                                     << " for " << instr->ToShortString();
  }
  return operands;
}

absl::StatusOr<SmallVector<Value, 1>> EmitConvert(
    const HloInstruction* instr, llvm::ArrayRef<mlir::Type> arg_types,
    ValueRange operands, ImplicitLocOpBuilder& builder) {
  auto element_type = instr->shape().element_type();
  auto result_type_with_sign =
      PrimitiveTypeToMlirTypeWithSign(element_type, builder);
  mlir::Type result_element_type =
      PrimitiveTypeToMlirType(instr->shape().element_type(), builder);
  if (element_type == PRED) {
    if (mlir::isa<FloatType>(operands[0].getType())) {
      Value i1 = mlir::arith::CmpFOp::create(
          builder, mlir::arith::CmpFPredicate::UNE, operands[0],
          ConstantOp::create(builder,
                             builder.getFloatAttr(operands[0].getType(), 0.0)));
      return {{mlir::arith::ExtUIOp::create(builder, builder.getI8Type(), i1)
                   .getResult()}};
    }
    if (mlir::isa<IntegerType>(operands[0].getType())) {
      Value i1 = mlir::arith::CmpIOp::create(
          builder, mlir::arith::CmpIPredicate::ne, operands[0],
          mlir::arith::ConstantIntOp::create(builder, operands[0].getType(),
                                             0));
      return {{mlir::arith::ExtUIOp::create(builder, builder.getI8Type(), i1)
                   .getResult()}};
    }
  }
  auto in = operands[0];
  if (auto int_ty = mlir::dyn_cast<IntegerType>(result_type_with_sign)) {
    if (auto float_ty = mlir::dyn_cast<FloatType>(in.getType())) {
      Value out = EmitFloatToIntConvertWithClamping(
          builder, in, float_ty, int_ty, in.getType(), result_element_type);
      return {{out}};
    }
  }
  if (instr->operand(0)->shape().element_type() == PRED) {
    Value i1 = mlir::arith::CmpIOp::create(
        builder, mlir::arith::CmpIPredicate::ne, in,
        mlir::arith::ConstantIntOp::create(builder, in.getType(), 0));
    in = mlir::arith::ExtUIOp::create(builder, builder.getI8Type(), i1);
  }
  auto out = mhlo::MhloOpToStdScalarOp::mapConvertOpToStdScalarOp(
      builder.getLoc(), result_type_with_sign, result_element_type, arg_types,
      {in}, /*attributes=*/{}, &builder);
  return {{out}};
}

}  // namespace

absl::StatusOr<SmallVector<Value, 1>> EmitIota(const HloInstruction* instr,
                                               ValueRange indices,
                                               ImplicitLocOpBuilder& builder) {
  auto element_type = instr->shape().element_type();
  auto result_type_with_sign =
      PrimitiveTypeToMlirTypeWithSign(element_type, builder);
  auto result_element_type =
      PrimitiveTypeToMlirType(instr->shape().element_type(), builder);
  auto index = indices[Cast<HloIotaInstruction>(instr)->iota_dimension()];
  auto index_type = builder.getIntegerType(
      mlir::DataLayout::closest(builder.getInsertionBlock()->getParentOp())
          .getTypeSizeInBits(index.getType()));
  index = arith::IndexCastUIOp::create(builder, index_type, index);
  return {{mhlo::MhloOpToStdScalarOp::mapConvertOpToStdScalarOp(
      builder.getLoc(), result_type_with_sign, result_element_type,
      {index_type}, {index}, /*attributes=*/{}, &builder)}};
}

namespace {

absl::StatusOr<SmallVector<Value, 1>> EmitCompare(
    const HloInstruction* instr, llvm::ArrayRef<mlir::Type> arg_types,
    ValueRange operands, ImplicitLocOpBuilder& builder) {
  auto* context = builder.getContext();
  PrimitiveType element_type = instr->operand(0)->shape().element_type();
  auto direction = mhlo::symbolizeComparisonDirection(
      ComparisonDirectionToString(instr->comparison_direction()));
  mhlo::CompareOp::Properties properties;
  properties.comparison_direction =
      mhlo::ComparisonDirectionAttr::get(context, direction.value());
  if (primitive_util::IsFloatingPointType(element_type)) {
    switch (instr->comparison_order()) {
      case ComparisonOrder::kPartial:
        properties.compare_type =
            mhlo::ComparisonTypeAttr::get(context, mhlo::ComparisonType::FLOAT);
        break;
      case ComparisonOrder::kTotal:
        if (!primitive_util::HasNegativeZero(element_type)) {
          return absl::UnimplementedError(absl::StrCat(
              "TOTAL comparison order requires ComparisonExpander for ",
              PrimitiveType_Name(element_type)));
        }
        properties.compare_type = mhlo::ComparisonTypeAttr::get(
            context, mhlo::ComparisonType::TOTALORDER);
        break;
      case ComparisonOrder::kWeak:
        properties.compare_type = mhlo::ComparisonTypeAttr::get(
            context, mhlo::ComparisonType::WEAKORDER);
        break;
    }
  } else if (primitive_util::IsComplexType(element_type) &&
             instr->comparison_order() != ComparisonOrder::kPartial) {
    return absl::UnimplementedError(
        absl::StrCat(ComparisonOrderToString(instr->comparison_order()),
                     " comparison order is not supported for ",
                     PrimitiveType_Name(element_type)));
  }
  auto result_types = llvm::to_vector(mlir::TypeRange{builder.getI1Type()});
  auto i1 = mhlo::MhloOpToStdScalarOp::mapOpOfType<mhlo::CompareOp>(
      builder.getLoc(), result_types, arg_types,
      mhlo::CompareOp::Adaptor(operands, nullptr, properties),
      /*attributes=*/{}, &builder);
  return {{mlir::arith::ExtUIOp::create(builder, builder.getI8Type(), i1)
               .getResult()}};
}

absl::StatusOr<SmallVector<Value, 1>> EmitReducePrecision(
    const HloInstruction* instr, llvm::ArrayRef<mlir::Type> arg_types,
    llvm::ArrayRef<Value> operands, ImplicitLocOpBuilder& builder) {
  mhlo::ReducePrecisionOp::Properties properties;
  properties.exponent_bits = builder.getI32IntegerAttr(instr->exponent_bits());
  properties.mantissa_bits = builder.getI32IntegerAttr(instr->mantissa_bits());
  return MapHloOp<mhlo::ReducePrecisionOp>(
      operands.front().getType(), arg_types, operands,
      /*attributes=*/{}, builder, nullptr, properties);
}

// Return a named attribute that can be used to annotate an op to be eligible
// for lowering to an approximation function in GPUToNVVM conversion.
mlir::NamedAttribute GetFastMathFlagsForApproximationFunctions(
    ImplicitLocOpBuilder& builder) {
  return mlir::NamedAttribute(
      mlir::StringAttr::get(builder.getContext(), "fastmath"),
      mlir::arith::FastMathFlagsAttr::get(builder.getContext(),
                                          mlir::arith::FastMathFlags::afn));
}

// Handles ops that aren't elementwise and aren't just indexing transformations.
// Must handle exactly the opcodes for which `HasDedicatedEmitter` is true.
absl::StatusOr<SmallVector<Value, 1>> EmitWithDedicatedEmitter(
    const HloInstruction* instr, mlir::func::FuncOp this_fn, ValueRange indices,
    const OperandProvider& operand_provider,
    const CallTargetProvider& call_target_provider,
    ImplicitLocOpBuilder& builder, SymbolicExprContext* symbolic_expr_context) {
  switch (instr->opcode()) {
    case HloOpcode::kConcatenate:
      return EmitConcat(instr, indices, operand_provider, builder);
    case HloOpcode::kConstant:
      return EmitConstant(instr, indices, builder);
    case HloOpcode::kConvolution:
      return EmitConvolution(instr, indices, operand_provider, builder,
                             symbolic_expr_context);
    case HloOpcode::kDynamicSlice:
      return EmitDynamicSlice(instr, indices, operand_provider, builder);
    case HloOpcode::kDynamicUpdateSlice:
      return EmitDynamicUpdateSlice(instr, indices, operand_provider, builder);
    case HloOpcode::kGather:
      return EmitGather(instr, indices, operand_provider, builder);
    case HloOpcode::kIota:
      return EmitIota(instr, indices, builder);
    case HloOpcode::kPad:
      return EmitPad(instr, indices, operand_provider, builder,
                     symbolic_expr_context);
    case HloOpcode::kDot:
      return EmitDot(instr, indices, operand_provider, builder,
                     symbolic_expr_context);
    case HloOpcode::kParameter:
      return EmitParameter(instr, this_fn, indices, builder);
    case HloOpcode::kReduce:
      return EmitReduce(instr, indices, operand_provider, call_target_provider,
                        builder, symbolic_expr_context);
    case HloOpcode::kReduceWindow:
      return EmitReduceWindow(instr, indices, operand_provider,
                              call_target_provider, builder,
                              symbolic_expr_context);
    case HloOpcode::kTuple:
      return EmitTuple(instr, indices, operand_provider, builder,
                       symbolic_expr_context);
    default:
      return absl::InternalError(
          absl::StrCat("No dedicated emitter for ", instr->ToShortString()));
  }
}

absl::StatusOr<SmallVector<Value, 1>> HloToMlir(
    const HloInstruction* instr, mlir::func::FuncOp this_fn, ValueRange indices,
    llvm::ArrayRef<SmallVector<Value, 3>> operand_indices,
    const OperandProvider& operand_provider,
    const CallTargetProvider& call_target_provider,
    ImplicitLocOpBuilder& builder, SymbolicExprContext* symbolic_expr_context) {
  if (kUnsupportedOps.contains(instr->opcode())) {
    return absl::UnimplementedError(
        absl::StrCat("Unsupported: ", instr->ToShortString()));
  }

  if (HasDedicatedEmitter(instr->opcode())) {
    return EmitWithDedicatedEmitter(instr, this_fn, indices, operand_provider,
                                    call_target_provider, builder,
                                    symbolic_expr_context);
  }

  // For all other ops the caller precomputes the operand indices (see
  // `ComputeOperandIndices`).
  TF_RET_CHECK(operand_indices.size() == instr->operand_count())
      << "Expected indices for all operands of " << instr->ToShortString()
      << ", got " << operand_indices.size();

  if (instr->opcode() == HloOpcode::kGetTupleElement) {
    // We have to generate the entire tuple, but since we don't support
    // internal tuple operations (only root tuples), this will always be
    // cached and computed together anyway (e.g. it'll be a variadic
    // reduce).
    ABSL_ASSIGN_OR_RETURN(auto tuple,
                     operand_provider(instr, 0, operand_indices.front()));
    return {{tuple[instr->tuple_index()]}};
  }

  auto element_type = instr->shape().element_type();

  SmallVector<mlir::Type, 2> arg_types;
  arg_types.reserve(instr->operands().size());
  for (auto operand : instr->operands()) {
    auto operand_element_type = PrimitiveTypeToMlirTypeWithSign(
        operand->shape().element_type(), builder);
    arg_types.push_back(operand_element_type);
  }

  ABSL_ASSIGN_OR_RETURN(auto operands,
                   GetOperands(instr, operand_indices, operand_provider));

  llvm::SmallVector<mlir::NamedAttribute> attributes;
  switch (instr->opcode()) {
    case HloOpcode::kAbs:
      return {MapHloOp<mhlo::AbsOp>(
          PrimitiveTypeToMlirType(element_type, builder), arg_types, operands,
          /*attributes=*/{}, builder)};
    case HloOpcode::kAcos:
      return MapElementwiseOp<mhlo::AcosOp>(arg_types, operands, builder);
    case HloOpcode::kAcosh:
      return MapElementwiseOp<mhlo::AcoshOp>(arg_types, operands, builder);
    case HloOpcode::kAsin:
      return MapElementwiseOp<mhlo::AsinOp>(arg_types, operands, builder);
    case HloOpcode::kAsinh:
      return MapElementwiseOp<mhlo::AsinhOp>(arg_types, operands, builder);
    case HloOpcode::kAdd:
      if (element_type == PRED) {
        return MapElementwiseOp<mhlo::OrOp>(arg_types, operands, builder);
      }
      return MapElementwiseOp<mhlo::AddOp>(arg_types, operands, builder);
    case HloOpcode::kAnd:
      return MapElementwiseOp<mhlo::AndOp>(arg_types, operands, builder);
    case HloOpcode::kAtan2:
      return MapElementwiseOp<mhlo::Atan2Op>(arg_types, operands, builder);
    case HloOpcode::kAtanh:
      return MapElementwiseOp<mhlo::AtanhOp>(arg_types, operands, builder);
    case HloOpcode::kCbrt:
      return MapElementwiseOp<mhlo::CbrtOp>(arg_types, operands, builder);
    case HloOpcode::kCeil:
      return MapElementwiseOp<mhlo::CeilOp>(arg_types, operands, builder);
    case HloOpcode::kClamp:
      return MapElementwiseOp<mhlo::ClampOp>(arg_types, operands, builder);
    case HloOpcode::kClz:
      return MapElementwiseOp<mhlo::ClzOp>(arg_types, operands, builder);
    case HloOpcode::kCompare:
      return EmitCompare(instr, arg_types, operands, builder);
    case HloOpcode::kComplex:
      return MapHloOp<mhlo::ComplexOp>(
          PrimitiveTypeToMlirType(element_type, builder), arg_types, operands,
          /*attributes=*/{}, builder);
    case HloOpcode::kCos:
      return MapElementwiseOp<mhlo::CosineOp>(arg_types, operands, builder);
    case HloOpcode::kCosh:
      return MapElementwiseOp<mhlo::CoshOp>(arg_types, operands, builder);
    case HloOpcode::kDivide:
      return MapElementwiseOp<mhlo::DivOp>(arg_types, operands, builder);
    case HloOpcode::kErf:
      return MapElementwiseOp<mhlo::ErfOp>(arg_types, operands, builder);
    case HloOpcode::kExp:
      if (element_type == F16 || element_type == BF16) {
        attributes.emplace_back(
            GetFastMathFlagsForApproximationFunctions(builder));
      }
      return MapElementwiseOp<mhlo::ExpOp>(arg_types, operands, builder,
                                           attributes);
    case HloOpcode::kExp2:
      return MapElementwiseOp<mhlo::Exp2Op>(arg_types, operands, builder);
    case HloOpcode::kExpm1:
      return MapElementwiseOp<mhlo::Expm1Op>(arg_types, operands, builder);
    case HloOpcode::kFloor:
      return MapElementwiseOp<mhlo::FloorOp>(arg_types, operands, builder);
    case HloOpcode::kFma:
      if (element_type != F16 && element_type != BF16 && element_type != F32 &&
          element_type != F64) {
        return absl::UnimplementedError(absl::StrCat(
            "Unsupported element type for fma: ",
            primitive_util::LowercasePrimitiveTypeName(element_type)));
      }
      return MapElementwiseOp<mhlo::FmaOp>(arg_types, operands, builder);
    case HloOpcode::kIsFinite:
      return MapHloOp<mhlo::IsFiniteOp>(builder.getI1Type(), arg_types,
                                        operands, /*attributes=*/{}, builder);
    case HloOpcode::kImag:
      return MapHloOp<mhlo::ImagOp>(
          PrimitiveTypeToMlirType(element_type, builder), arg_types, operands,
          /*attributes=*/{}, builder);
    case HloOpcode::kLog:
      if (element_type == F16 || element_type == BF16) {
        attributes.emplace_back(
            GetFastMathFlagsForApproximationFunctions(builder));
      }
      return MapElementwiseOp<mhlo::LogOp>(arg_types, operands, builder,
                                           attributes);
    case HloOpcode::kLog1p:
      return MapElementwiseOp<mhlo::Log1pOp>(arg_types, operands, builder);
    case HloOpcode::kLog2:
      return MapElementwiseOp<mhlo::Log2Op>(arg_types, operands, builder);
    case HloOpcode::kLogistic:
      return MapElementwiseOp<mhlo::LogisticOp>(arg_types, operands, builder);
    case HloOpcode::kMap: {
      auto mapper = call_target_provider(
          instr->called_computations().front()->root_instruction());
      return PureCallOp::create(builder, mapper, operands).getResults();
    }
    case HloOpcode::kMaximum:
      if (element_type == PRED) {
        return MapElementwiseOp<mhlo::OrOp>(arg_types, operands, builder);
      }
      return MapElementwiseOp<mhlo::MaxOp>(arg_types, operands, builder);
    case HloOpcode::kMinimum:
      if (element_type == PRED) {
        return MapElementwiseOp<mhlo::AndOp>(arg_types, operands, builder);
      }
      return MapElementwiseOp<mhlo::MinOp>(arg_types, operands, builder);
    case HloOpcode::kMultiply:
      if (element_type == PRED) {
        return MapElementwiseOp<mhlo::AndOp>(arg_types, operands, builder);
      }
      return MapElementwiseOp<mhlo::MulOp>(arg_types, operands, builder);
    case HloOpcode::kMulhi: {
      auto type = operands[0].getType();
      auto int_type = mlir::dyn_cast<mlir::IntegerType>(type);
      if (!int_type) {
        return absl::InvalidArgumentError("Mulhi requires integer inputs");
      }

      unsigned width = int_type.getWidth();
      bool is_unsigned = primitive_util::IsUnsignedIntegralType(element_type);
      auto wide_type = builder.getIntegerType(width * 2);

      Value lhs_ext, rhs_ext;
      if (is_unsigned) {
        lhs_ext = mlir::arith::ExtUIOp::create(builder, wide_type, operands[0]);
        rhs_ext = mlir::arith::ExtUIOp::create(builder, wide_type, operands[1]);
      } else {
        lhs_ext = mlir::arith::ExtSIOp::create(builder, wide_type, operands[0]);
        rhs_ext = mlir::arith::ExtSIOp::create(builder, wide_type, operands[1]);
      }

      Value mul = mlir::arith::MulIOp::create(builder, lhs_ext, rhs_ext);

      Value shift_amount =
          mlir::arith::ConstantIntOp::create(builder, wide_type, width);
      Value shifted;
      if (is_unsigned) {
        shifted = mlir::arith::ShRUIOp::create(builder, mul, shift_amount);
      } else {
        shifted = mlir::arith::ShRSIOp::create(builder, mul, shift_amount);
      }

      Value result = mlir::arith::TruncIOp::create(builder, type, shifted);
      return {{result}};
    }
    case HloOpcode::kNegate:
      return MapElementwiseOp<mhlo::NegOp>(arg_types, operands, builder);
    case HloOpcode::kNot: {
      if (element_type == PRED) {
        auto zero =
            mlir::arith::ConstantIntOp::create(builder, builder.getI8Type(), 0);
        Value result = mlir::arith::ExtUIOp::create(
            builder, builder.getI8Type(),
            mlir::arith::CmpIOp::create(builder, mlir::arith::CmpIPredicate::eq,
                                        operands[0], zero));
        return {{result}};
      }
      return MapElementwiseOp<mhlo::NotOp>(arg_types, operands, builder);
    }
    case HloOpcode::kOr:
      return MapElementwiseOp<mhlo::OrOp>(arg_types, operands, builder);
    case HloOpcode::kPopulationCount:
      return MapHloOp<mhlo::PopulationCountOp>(
          PrimitiveTypeToMlirType(element_type, builder), arg_types, operands,
          /*attributes=*/{}, builder);
    case HloOpcode::kPower:
      return MapElementwiseOp<mhlo::PowOp>(arg_types, operands, builder);
    case HloOpcode::kReal:
      return MapHloOp<mhlo::RealOp>(
          PrimitiveTypeToMlirType(element_type, builder), arg_types, operands,
          /*attributes=*/{}, builder);
    case HloOpcode::kReducePrecision:
      return EmitReducePrecision(instr, arg_types, operands, builder);
    case HloOpcode::kRemainder:
      return MapElementwiseOp<mhlo::RemOp>(arg_types, operands, builder);
    case HloOpcode::kRoundNearestAfz:
      return MapElementwiseOp<mhlo::RoundOp>(arg_types, operands, builder);
    case HloOpcode::kRoundNearestEven:
      return MapElementwiseOp<mhlo::RoundNearestEvenOp>(arg_types, operands,
                                                        builder);
    case HloOpcode::kRsqrt:
      return MapElementwiseOp<mhlo::RsqrtOp>(arg_types, operands, builder);
    case HloOpcode::kSelect: {
      operands[0] = builder.createOrFold<mlir::arith::TruncIOp>(
          builder.getI1Type(), operands[0]);
      return MapElementwiseOp<mhlo::SelectOp>(arg_types, operands, builder);
    }
    case HloOpcode::kShiftLeft:
      return MapElementwiseOp<mhlo::ShiftLeftOp>(arg_types, operands, builder);
    case HloOpcode::kShiftRightArithmetic:
      return MapElementwiseOp<mhlo::ShiftRightArithmeticOp>(arg_types, operands,
                                                            builder);
    case HloOpcode::kShiftRightLogical:
      return MapElementwiseOp<mhlo::ShiftRightLogicalOp>(arg_types, operands,
                                                         builder);
    case HloOpcode::kSign:
      return MapElementwiseOp<mhlo::SignOp>(arg_types, operands, builder);
    case HloOpcode::kSin:
      return MapElementwiseOp<mhlo::SineOp>(arg_types, operands, builder);
    case HloOpcode::kSinh:
      return MapElementwiseOp<mhlo::SinhOp>(arg_types, operands, builder);
    case HloOpcode::kSqrt:
      return MapElementwiseOp<mhlo::SqrtOp>(arg_types, operands, builder);
    case HloOpcode::kSubtract:
      return MapElementwiseOp<mhlo::SubtractOp>(arg_types, operands, builder);
    case HloOpcode::kTan:
      return MapElementwiseOp<mhlo::TanOp>(arg_types, operands, builder);
    case HloOpcode::kTanh:
      return MapElementwiseOp<mhlo::TanhOp>(arg_types, operands, builder);
    case HloOpcode::kXor:
      return MapElementwiseOp<mhlo::XorOp>(arg_types, operands, builder);
    case HloOpcode::kBitcastConvert:
      return MapHloOp<mhlo::BitcastConvertOp>(
          PrimitiveTypeToMlirType(element_type, builder), arg_types, operands,
          /*attributes=*/{}, builder);
    case HloOpcode::kConvert:
      return EmitConvert(instr, arg_types, operands, builder);
    case HloOpcode::kBitcast:
      // Handle bitcasts that are actually a bitcast-convert.
      if (element_type != instr->operand(0)->shape().element_type()) {
        return MapHloOp<mhlo::BitcastConvertOp>(
            PrimitiveTypeToMlirType(element_type, builder), arg_types, operands,
            /*attributes=*/{}, builder);
      }
      return operands;
    case HloOpcode::kCopy:
    case HloOpcode::kSlice:
    case HloOpcode::kBroadcast:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kTranspose:
      return operands;
    default:
      break;
  }

  return absl::UnimplementedError(absl::StrCat("Unsupported: ", instr->name()));
}

}  // namespace

ValueRange ProvideParameter(const PartitionedComputation& computation,
                            const HloInstruction* instr, int operand_index,
                            ValueRange indices,
                            const CallTargetProvider& call_target_provider,
                            mlir::func::FuncOp this_fn,
                            ImplicitLocOpBuilder& builder,
                            const PartitionedComputation::Subgraph* caller) {
  auto* operand = instr->operand(operand_index);

  if (!caller) {
    caller = &computation.FindSubgraph(instr);
  }
  const auto& injected_value_starts = caller->injected_value_starts;
  if (auto it = injected_value_starts.find(operand);
      it != injected_value_starts.end()) {
    return ValueRange(this_fn.getArguments())
        .take_back(caller->num_injected_values)
        .slice(it->second, 1);
  }

  auto callee = call_target_provider(operand);
  SmallVector<Value> operands(
      this_fn.getArguments().take_front(instr->parent()->num_parameters()));

  absl::c_copy(indices, std::back_inserter(operands));
  auto results = PureCallOp::create(builder, callee, operands).getResults();
  auto callee_subgraph = computation.FindSubgraph(operand);
  if (callee_subgraph.roots.size() == 1) {
    CHECK_EQ(callee_subgraph.roots.front(), operand)
        << "Expected " << operand->ToString() << " to be the root of "
        << callee_subgraph.ToString();
    return results;
  }

  int offset = 0;
  for (auto root : callee_subgraph.roots) {
    int root_arity =
        root->shape().IsTuple() ? root->shape().tuple_shapes().size() : 1;
    if (root == operand) {
      return results.slice(offset, root_arity);
    }
    offset += root_arity;
  }
  LOG(FATAL) << "Did not find operand " << operand->name() << " in roots of "
             << callee_subgraph.ToString();
}

SmallVector<Value, 2> ProvideParameterRange(
    const PartitionedComputation& computation, const HloInstruction* instr,
    int start, int num, ValueRange indices,
    const CallTargetProvider& call_target_provider, mlir::func::FuncOp this_fn,
    ImplicitLocOpBuilder& builder) {
  SmallVector<Value, 2> scalars;
  scalars.reserve(num);
  for (int i = 0; i < num; ++i) {
    ValueRange parameter_value =
        ProvideParameter(computation, instr, i + start, indices,
                         call_target_provider, this_fn, builder);
    scalars.append(parameter_value.begin(), parameter_value.end());
  }
  return scalars;
}

bool IsLineInfoEnabled(const DebugOptions& debug_options) {
  return debug_options.xla_gpu_generate_line_info() ||
         debug_options.xla_gpu_generate_debug_info();
}

mlir::Location GetInstructionLocation(const HloInstruction& instr,
                                      MLIRContext* mlir_context) {
  auto name = mlir::StringAttr::get(mlir_context, instr.name());
  const OpMetadata& metadata = instr.metadata();
  if (metadata.source_file().empty()) {
    return mlir::NameLoc::get(name);
  }
  return mlir::NameLoc::get(
      name, mlir::FileLineColLoc::get(mlir_context, metadata.source_file(),
                                      metadata.source_line(),
                                      metadata.source_column()));
}

namespace {

// Sets the builder's location to the source location of `instr` (if
// `enabled`) and restores the previous location on destruction.
class ScopedInstructionLocation {
 public:
  ScopedInstructionLocation(const HloInstruction* instr, bool enabled,
                            ImplicitLocOpBuilder& builder)
      : builder_(builder) {
    if (enabled) {
      prev_loc_ = builder_.getLoc();
      builder_.setLoc(GetInstructionLocation(*instr, builder_.getContext()));
    }
  }

  ~ScopedInstructionLocation() {
    if (prev_loc_) {
      builder_.setLoc(prev_loc_);
    }
  }

 private:
  ImplicitLocOpBuilder& builder_;
  mlir::LocationAttr prev_loc_;  // Null if the location was not changed.
};

class SubgraphConverter {
 public:
  SubgraphConverter(const PartitionedComputation& computation,
                    const PartitionedComputation::Subgraph& subgraph,
                    mlir::func::FuncOp this_fn,
                    const CallTargetProvider& call_target_provider,
                    ValueRange parameters, ValueRange indices,
                    ImplicitLocOpBuilder& builder,
                    SymbolicExprContext* symbolic_expr_context)
      : computation_(computation),
        subgraph_(subgraph),
        this_fn_(this_fn),
        call_target_provider_(call_target_provider),
        parameters_(parameters),
        indices_(indices),
        builder_(builder),
        symbolic_expr_context_(symbolic_expr_context),
        emit_source_locations_(IsLineInfoEnabled(
            computation.computation().parent()->config().debug_options())),
        provide_operand_fn_(
            std::bind_front(&SubgraphConverter::ProvideOperand, this)) {}

  absl::StatusOr<SmallVector<Value>> Convert();
  absl::StatusOr<SmallVector<Value>> ProvideOperand(const HloInstruction* instr,
                                                    int index,
                                                    ValueRange operand_indices);
  absl::StatusOr<SmallVector<Value>> EmitInstruction(
      const HloInstruction* instr, ValueRange indices);

 private:
  // Converts a ValueRange to a vector of opaque pointers.
  static std::vector<void*> IndicesToPtrs(ValueRange indices);
  // Get the cached instruction for the given instruction and indices if it is
  // available to builder_'s insertion point. Returns nullptr if not found.
  // If `log_dominance_check` is true, logs a message if the cached instruction
  // exists but not available at the current insertion point.
  const SmallVector<Value>* TryGetCachedInstruction(
      const HloInstruction* instr, ValueRange indices,
      bool log_dominance_check = false);
  // Cache the given instruction for the given indices.
  const SmallVector<Value>& CacheInstruction(const HloInstruction* instr,
                                             ValueRange indices,
                                             SmallVector<Value> values);
  const PartitionedComputation& computation_;
  const PartitionedComputation::Subgraph& subgraph_;
  mlir::func::FuncOp this_fn_;
  const CallTargetProvider& call_target_provider_;
  ValueRange parameters_;
  ValueRange indices_;
  ImplicitLocOpBuilder& builder_;
  SymbolicExprContext* symbolic_expr_context_;
  bool emit_source_locations_;
  absl::node_hash_map<std::pair<const HloInstruction*, std::vector<void*>>,
                      SmallVector<Value>>
      cached_instructions_;
  OperandProvider provide_operand_fn_;
};

absl::StatusOr<SmallVector<Value>> SubgraphConverter::Convert() {
  SmallVector<Value> results;
  TF_RET_CHECK(subgraph_.roots.size() == subgraph_.root_indexing.size())
      << "roots and root_indexing must have the same size in "
      << subgraph_.ToString();
  for (const auto [root, indexing] :
       llvm::zip(subgraph_.roots, subgraph_.root_indexing)) {
    if (auto it = subgraph_.injected_value_starts.find(root);
        it != subgraph_.injected_value_starts.end()) {
      auto injected =
          this_fn_.getArguments().take_back(subgraph_.num_injected_values);
      int arity =
          root->shape().IsTuple() ? root->shape().tuple_shapes().size() : 1;
      absl::c_copy(injected.slice(it->second, arity),
                   std::back_inserter(results));
      continue;
    }
    int num_dims = indexing.GetDimensionCount();
    auto root_indices =
        ApplyIndexing(indexing, /*dims=*/indices_.take_front(num_dims),
                      /*symbols=*/indices_.drop_front(num_dims), builder_);
    ABSL_ASSIGN_OR_RETURN(auto root_results, EmitInstruction(root, root_indices));
    results.append(root_results.begin(), root_results.end());
  }
  return results;
}

absl::StatusOr<SmallVector<Value>> SubgraphConverter::ProvideOperand(
    const HloInstruction* instr, int index, ValueRange operand_indices) {
  auto* operand = instr->operand(index);
  if (subgraph_.instructions.contains(operand)) {
    return EmitInstruction(operand, operand_indices);
  }
  return ProvideParameter(computation_, instr, index, operand_indices,
                          call_target_provider_, this_fn_, builder_,
                          &subgraph_);
}

absl::StatusOr<SmallVector<Value>> SubgraphConverter::EmitInstruction(
    const HloInstruction* instr, ValueRange indices) {
  if (auto* entry = TryGetCachedInstruction(instr, indices, true)) {
    return *entry;
  }

  // To avoid deep recursion on long chains of ops, we emit the operands that
  // are part of the subgraph with an explicit work stack before lowering an
  // instruction (i.e. in post-order). Ops with dedicated emitters (see
  // `HasDedicatedEmitter`) still request their operands from
  // `provide_operand_fn_` while they are being lowered, which recurses into
  // `EmitInstruction`.
  struct WorkItem {
    const HloInstruction* instr;
    SmallVector<Value, 3> indices;
    // The indices at which each operand of `instr` is accessed. Empty if
    // `instr` requests its operands itself.
    SmallVector<SmallVector<Value, 3>, 2> operand_indices;
    // The next operand to visit before `instr` can be lowered.
    int64_t next_operand_index = 0;
  };

  std::vector<WorkItem> workstack;
  auto push_work_item = [&](const HloInstruction* target,
                            ValueRange target_indices) {
    WorkItem item;
    item.instr = target;
    item.indices.assign(target_indices.begin(), target_indices.end());
    if (CanPrecomputeOperandIndices(target)) {
      item.operand_indices = ComputeOperandIndices(
          target, item.indices, builder_, symbolic_expr_context_);
    } else {
      item.next_operand_index = target->operand_count();
    }
    workstack.push_back(std::move(item));
  };

  push_work_item(instr, indices);

  while (!workstack.empty()) {
    WorkItem& item = workstack.back();
    if (item.next_operand_index < item.instr->operand_count()) {
      int64_t operand_idx = item.next_operand_index++;
      const HloInstruction* operand = item.instr->operand(operand_idx);
      // Note that `push_work_item` copies the indices before `workstack` grows,
      // so `op_indices` doesn't dangle.
      const SmallVector<Value, 3>& op_indices =
          item.operand_indices[operand_idx];
      if (subgraph_.instructions.contains(operand) &&
          !TryGetCachedInstruction(operand, op_indices)) {
        push_work_item(operand, op_indices);
      }
      continue;
    }

    // Items are only pushed if they are not cached yet, and since HLO is a DAG
    // only their transitive operands get emitted until they are popped again.
    WorkItem completed = std::move(item);
    workstack.pop_back();
    ScopedInstructionLocation scoped_loc(completed.instr,
                                         emit_source_locations_, builder_);
    ABSL_ASSIGN_OR_RETURN(
        auto entry,
        HloToMlir(completed.instr, this_fn_, completed.indices,
                  completed.operand_indices, provide_operand_fn_,
                  call_target_provider_, builder_, symbolic_expr_context_));
    TF_RET_CHECK(!absl::c_linear_search(entry, nullptr))
        << "Failed to lower " << completed.instr->name();
    CacheInstruction(completed.instr, completed.indices, std::move(entry));
  }

  return cached_instructions_[{instr, IndicesToPtrs(indices)}];
}

std::vector<void*> SubgraphConverter::IndicesToPtrs(ValueRange indices) {
  std::vector<void*> indices_ptrs;
  indices_ptrs.reserve(indices.size());
  for (auto index : indices) {
    indices_ptrs.push_back(index.getAsOpaquePointer());
  }
  return indices_ptrs;
}

const SmallVector<Value>* SubgraphConverter::TryGetCachedInstruction(
    const HloInstruction* instr, ValueRange indices, bool log_dominance_check) {
  std::vector<void*> indices_ptrs = IndicesToPtrs(indices);

  auto itr = cached_instructions_.find(std::make_pair(instr, indices_ptrs));
  if (itr == cached_instructions_.end()) {
    return nullptr;
  }

  SmallVector<Value>& entry = itr->second;
  // Only use the entry if its parent block is still in scope. Note that this
  // should always be the case normally - if not, we risk exponential code
  // size.
  if (!entry.empty()) {
    auto* entry_block = entry.front().getParentBlock();
    auto* insertion_block = builder_.getInsertionBlock();
    while (insertion_block != nullptr) {
      if (insertion_block == entry_block) {
        return &entry;
      }
      if (insertion_block->getParentOp()) {
        insertion_block = insertion_block->getParentOp()->getBlock();
      } else {
        insertion_block = nullptr;
        if (log_dominance_check) {
          VLOG(2) << "Failed dominance check while looking up cache for "
                  << instr->ToShortString()
                  << ". This is a bug in the computation partitioner.";
        }
      }
    }
  }

  return nullptr;
}

const SmallVector<Value>& SubgraphConverter::CacheInstruction(
    const HloInstruction* instr, ValueRange indices,
    SmallVector<Value> values) {
  // We need to insert or assign as it may already exist but in a more nested
  // scope, this brings the cached value to the higher scope.
  return cached_instructions_
      .insert_or_assign({instr, IndicesToPtrs(indices)}, std::move(values))
      .first->second;
}

absl::StatusOr<SmallVector<Value>> SubgraphToMlir(
    const PartitionedComputation& computation,
    const PartitionedComputation::Subgraph& subgraph,
    mlir::func::FuncOp this_fn, const CallTargetProvider& call_target_provider,
    ValueRange parameters, ValueRange indices, ImplicitLocOpBuilder& builder,
    SymbolicExprContext* symbolic_expr_context) {
  return SubgraphConverter(computation, subgraph, this_fn, call_target_provider,
                           parameters, indices, builder, symbolic_expr_context)
      .Convert();
}

}  // namespace

void GetLoopBoundsFromIndexingMap(ImplicitLocOpBuilder& b,
                                  const IndexingMap& indexing_map,
                                  SmallVectorImpl<Value>* lbs,
                                  SmallVectorImpl<Value>* ubs,
                                  SmallVectorImpl<Value>* steps) {
  Value c1 = ConstantIndexOp::create(b, 1);

  for (const Interval& bound : indexing_map.GetSymbolBounds()) {
    lbs->push_back(ConstantIndexOp::create(b, bound.lower));
    ubs->push_back(ConstantIndexOp::create(b, bound.upper + 1));
    steps->push_back(c1);
  }
}

absl::Status SubgraphToMlirFunction(
    const PartitionedComputation& computation,
    const PartitionedComputation::Subgraph& subgraph, mlir::func::FuncOp& func,
    const CallTargetProvider& call_target_provider, MLIRContext* mlir_context) {
  TF_RET_CHECK(func != nullptr);
  ImplicitLocOpBuilder builder(func.getLoc(), func->getContext());
  builder.setInsertionPointToStart(func.addEntryBlock());
  auto parameters = func.getArguments().take_front(
      computation.computation().num_parameters());
  auto indices_and_injected_values = func.getArguments().drop_front(
      computation.computation().num_parameters());
  auto indices =
      indices_and_injected_values.drop_back(subgraph.num_injected_values);
  ABSL_ASSIGN_OR_RETURN(
      auto results,
      SubgraphToMlir(computation, subgraph, func, call_target_provider,
                     parameters, indices, builder,
                     GetSymbolicExprContext(mlir_context)));
  CHECK_EQ(results.size(), func.getResultTypes().size());

  for (auto& result : results) {
    if (result.getType().isInteger(1)) {
      result =
          mlir::arith::ExtUIOp::create(builder, builder.getI8Type(), result);
    }
  }

  mlir::func::ReturnOp::create(builder, results);
  return absl::OkStatus();
}

namespace {

ValueRange EmitLoopNestImpl(
    ImplicitLocOpBuilder& b, ValueRange dim_values, ValueRange iter_args_inits,
    const IndexingMap& indexing_map,
    mlir::function_ref<SmallVector<Value>(ValueRange /*iter_args*/,
                                          ValueRange /*dim_values*/,
                                          ValueRange /*symbol_values*/)>
        create_body,
    bool vectorize) {
  SmallVector<Value, 4> lbs, ubs, steps;
  GetLoopBoundsFromIndexingMap(b, indexing_map, &lbs, &ubs, &steps);

  SmallVector<Value, 4> vector_inits;
  if (vectorize) {
    CHECK_EQ(indexing_map.GetSymbolBounds().back().lower, 0);
    int vector_size = indexing_map.GetSymbolBounds().back().upper + 1;
    vector_inits = iter_args_inits;
    for (auto& init : vector_inits) {
      if (!mlir::isa<mlir::ShapedType>(init.getType())) {
        auto vector_ty = mlir::VectorType::get({vector_size}, init.getType());
        init = mlir::vector::BroadcastOp::create(b, vector_ty, init);
      }
    }
    iter_args_inits = vector_inits;
  }

  auto bb = [&](OpBuilder& nested_builder, Location loc,
                ValueRange symbol_values,
                ValueRange iter_args) -> scf::ValueVector {
    ImplicitLocOpBuilder nested_b(loc, nested_builder);
    auto is_in_bounds =
        CheckConstraints(indexing_map, dim_values, symbol_values, nested_b);
    auto if_op = scf::IfOp::create(
        nested_b, is_in_bounds,
        [&](OpBuilder& then_builder, Location then_loc) -> void {
          OpBuilder::InsertionGuard g(b);
          b.setInsertionPointToStart(then_builder.getInsertionBlock());
          SmallVector<Value, 4> results;
          if (vectorize) {
            SmallVector<Value, 4> vector_args;
            vector_args = iter_args;
            // Extract the vector elements.
            for (auto& init : vector_args) {
              if (mlir::isa<mlir::VectorType>(init.getType())) {
                init = mlir::vector::ExtractOp::create(b, init,
                                                       symbol_values.back());
              }
            }
            results = create_body(vector_args, dim_values, symbol_values);
            // Insert the results.
            for (auto [index, init] : llvm::enumerate(iter_args)) {
              if (mlir::isa<mlir::VectorType>(init.getType())) {
                results[index] = mlir::vector::InsertOp::create(
                    b, results[index], iter_args[index], symbol_values.back());
              }
            }
          } else {
            results = create_body(iter_args, dim_values, symbol_values);
          }
          scf::YieldOp::create(b, results);
        },
        [&](OpBuilder& else_b, Location else_loc) {
          OpBuilder::InsertionGuard g(b);
          b.setInsertionPointToStart(else_b.getInsertionBlock());
          scf::YieldOp::create(b, iter_args);
        });

    return if_op.getResults();
  };
  scf::LoopNest loop_nest =
      scf::buildLoopNest(b, b.getLoc(), lbs, ubs, steps, iter_args_inits, bb);
  if (loop_nest.results.empty()) {
    return {};
  }
  ValueRange result_range =
      loop_nest.results.front().getDefiningOp()->getResults();
  CHECK_EQ(result_range.size(), loop_nest.results.size())
      << "buildLoopNest did not return the results of the root loop?";
  return result_range;
}

}  // namespace

ValueRange EmitXlaLoopOp(
    ImplicitLocOpBuilder& b, ValueRange dim_values, ValueRange iter_args_inits,
    const IndexingMap& indexing_map,
    mlir::function_ref<SmallVector<Value>(
        ImplicitLocOpBuilder& nested_b, ValueRange /*ivs*/,
        ValueRange /*map_results*/, ValueRange /*iter_args*/)>
        create_body,
    bool vectorize) {
  SmallVector<Value, 4> vector_inits;
  if (vectorize) {
    CHECK_EQ(indexing_map.GetSymbolBounds().back().lower, 0);
    int vector_size = indexing_map.GetSymbolBounds().back().upper + 1;
    vector_inits = iter_args_inits;
    for (auto& init : vector_inits) {
      if (!mlir::isa<mlir::ShapedType>(init.getType())) {
        auto vector_ty = mlir::VectorType::get({vector_size}, init.getType());
        init = mlir::vector::BroadcastOp::create(b, vector_ty, init);
      }
    }
    iter_args_inits = vector_inits;
  }
  auto bb = [&](OpBuilder& nested_builder, Location loc, ValueRange ivs,
                ValueRange map_results, ValueRange iter_args) {
    ImplicitLocOpBuilder nested_b(loc, nested_builder);
    SmallVector<Value, 4> results;
    if (vectorize) {
      SmallVector<Value, 4> vector_args;
      vector_args = iter_args;
      // Extract the vector elements.
      for (auto& init : vector_args) {
        if (mlir::isa<mlir::VectorType>(init.getType())) {
          init = mlir::vector::ExtractOp::create(nested_b, init, ivs.back());
        }
      }
      results = create_body(nested_b, ivs, map_results, vector_args);
      // Insert the results.
      for (auto [index, init] : llvm::enumerate(iter_args)) {
        if (mlir::isa<mlir::VectorType>(init.getType())) {
          results[index] = mlir::vector::InsertOp::create(
              nested_builder, loc, results[index], iter_args[index],
              ivs.back());
        }
      }
    } else {
      results = create_body(nested_b, ivs, map_results, iter_args);
    }
    xla::YieldOp::create(nested_b, results);
  };
  return LoopOp::create(b, indexing_map, dim_values, iter_args_inits, bb)
      .getResults();
}

ValueRange EmitLoopNest(ImplicitLocOpBuilder& b, ValueRange dim_values,
                        ValueRange iter_args_inits,
                        const IndexingMap& indexing_map,
                        mlir::function_ref<SmallVector<Value>(
                            ValueRange /*iter_args*/, ValueRange /*dim_values*/,
                            ValueRange /*symbol_values*/)>
                            create_body,
                        bool vectorize) {
  // TODO(b/343420432): Add an op that represents a constrained loop nest and
  // peel in a pass, instead of doing it ad hoc here.
  int64_t cumulative_loop_size = 1;
  int last_peelable_symbol =
      indexing_map.GetSymbolCount() - 1 - (vectorize ? 1 : 0);
  for (int sym_index = last_peelable_symbol;
       sym_index >= 0 && cumulative_loop_size < 64; --sym_index) {
    auto& bound = indexing_map.GetSymbolBound(sym_index);
    cumulative_loop_size *= bound.GetLoopTripCount();
    if (!indexing_map.IsSymbolConstrained(sym_index)) continue;

    IndexingMap peeled_map = indexing_map;
    if (bound.upper == bound.lower) continue;

    --peeled_map.GetMutableSymbolBound(sym_index).upper;
    peeled_map.Simplify();

    // If the symbol is still constrained, peeling does not help.
    if (peeled_map.IsSymbolConstrained(sym_index)) continue;

    auto first_results = EmitLoopNestImpl(b, dim_values, iter_args_inits,
                                          peeled_map, create_body, vectorize);

    IndexingMap remainder = indexing_map;
    remainder.GetMutableSymbolBound(sym_index).lower = bound.upper;
    remainder.Simplify();

    VLOG(5) << "Peeled indexing map " << indexing_map << "\n into "
            << peeled_map << "\nand remainder\n"
            << remainder;
    return EmitLoopNestImpl(b, dim_values, first_results, remainder,
                            create_body, vectorize);
  }
  return EmitLoopNestImpl(b, dim_values, iter_args_inits, indexing_map,
                          create_body, vectorize);
}

Value ClampIndex(Value index, bool is_unsigned, int64_t high,
                 ImplicitLocOpBuilder& b) {
  auto zero = ConstantOp::create(b, b.getIndexAttr(0));
  if (high <= 0) {
    return zero;
  }

  if (is_unsigned) {
    if (index.getType() != b.getIndexType()) {
      index = arith::IndexCastUIOp::create(b, b.getIndexType(), index);
    }
    index = arith::MinUIOp::create(b, index,
                                   ConstantOp::create(b, b.getIndexAttr(high)));
  } else {
    if (index.getType() != b.getIndexType()) {
      index = arith::IndexCastOp::create(b, b.getIndexType(), index);
    }
    index = arith::MinSIOp::create(b, index,
                                   ConstantOp::create(b, b.getIndexAttr(high)));
    index = arith::MaxSIOp::create(b, index, zero);
  }
  return index;
}

SmallVector<Value, 2> InlineBlock(OpBuilder& builder, Block& src_block,
                                  ValueRange mapped_args) {
  IRMapping mapping;
  for (auto [from, to] : llvm::zip(src_block.getArguments(), mapped_args)) {
    mapping.map(from, to);
  }
  for (auto& op : src_block.without_terminator()) {
    builder.clone(op, mapping);
  }
  auto* terminator = src_block.getTerminator();
  SmallVector<Value, 2> mapped_results;

  mapped_results.reserve(terminator->getResults().size());
  for (Value result : src_block.getTerminator()->getOperands()) {
    mapped_results.push_back(mapping.lookup(result));
  }
  return mapped_results;
}

Value EmitScatterAtomicUpdate(mlir::ImplicitLocOpBuilder& b,
                              const HloComputation* to_apply,
                              mlir::func::FuncOp reducer, Value update_elem,
                              Value output_tensor, ValueRange indices) {
  if (reducer.getArgument(0).use_empty() ||
      to_apply->parameter_instruction(0)->IsDead()) {
    Value unused_current;
    if (!reducer.getArgument(0).use_empty()) {
      mlir::Type arg_type = reducer.getArgument(0).getType();
      if (auto complex_ty = mlir::dyn_cast<mlir::ComplexType>(arg_type)) {
        mlir::TypedAttr zero = b.getZeroAttr(complex_ty.getElementType());
        unused_current = mlir::complex::ConstantOp::create(
            b, complex_ty, b.getArrayAttr({zero, zero}));
      } else {
        unused_current =
            mlir::arith::ConstantOp::create(b, b.getZeroAttr(arg_type));
      }
    }
    Value reduced_val = InlineBlock(b, reducer.getBody().front(),
                                    {unused_current, update_elem})[0];
    return AtomicStoreOp::create(b, reduced_val, output_tensor, indices)
        .getResult();
  }
  auto atomic_rmw = AtomicRMWOp::create(b, output_tensor, indices);
  mlir::OpBuilder body_b = atomic_rmw.getBodyBuilder();
  Value reduced_val =
      InlineBlock(body_b, reducer.getBody().front(),
                  {atomic_rmw.getCurrentValue(), update_elem})[0];
  xla::YieldOp::create(body_b, reducer->getLoc(), reduced_val);
  return atomic_rmw.getResult();
}

bool IsSupportedElementalOp(HloOpcode opcode) {
  return !kUnsupportedOps.contains(opcode);
}

}  // namespace emitters
}  // namespace xla
