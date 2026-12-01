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

#include "xla/codegen/xtile/codegen/dot_algorithms.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/codegen/xtile/ir/xtile_ops.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/translate/hlo_to_mhlo/attribute_importer.h"
#include "xla/primitive_util.h"
#include "xla/service/algorithm_util.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace xtile {

namespace {

using ::mlir::ShapedType;
using ::mlir::Type;
using ::mlir::Value;

Type ElementType(Value v) { return mlir::getElementTypeOrSelf(v); }

// tt.dot_scaled accepts scale tensors as floating point values or i8. UE8M0
// has no MLIR FloatType representation that Triton recognizes, so XLA carries
// it as i8.
Value ReinterpretScaleIfNeeded(mlir::ImplicitLocOpBuilder& b, Value scale) {
  if (mlir::isa<mlir::Float8E8M0FNUType>(
          getElementTypeOrSelf(scale.getType()))) {
    return Bitcast(b, scale, b.getI8Type());
  }
  return scale;
}

mlir::stablehlo::Precision XlaPrecisionToStableHloPrecision(
    PrecisionConfig::Precision precision) {
  switch (precision) {
    case PrecisionConfig::DEFAULT:
      return mlir::stablehlo::Precision::DEFAULT;
    case PrecisionConfig::HIGH:
      return mlir::stablehlo::Precision::HIGH;
    case PrecisionConfig::HIGHEST:
      return mlir::stablehlo::Precision::HIGHEST;
    default:
      LOG(FATAL) << "Unsupported precision: " << precision;
  }
}

}  // namespace

namespace {

absl::StatusOr<Value> ScaledDot(mlir::ImplicitLocOpBuilder& b,
                                const HloScaledDotInstruction& dot,
                                ScaledDotOperands& operands) {
  PrimitiveType lhs_primitive_type = dot.operand(0)->shape().element_type();
  PrimitiveType rhs_primitive_type = dot.operand(1)->shape().element_type();

  // Scales that are not attached to tt.dot_scaled must not change the operand.
  // A fusion extracted into its own module no longer has the scale's defining
  // constant, so an effectively scalar shape also denotes an omitted scale.
  for (int operand_index : {0, 1}) {
    PrimitiveType operand_type =
        dot.operand(operand_index)->shape().element_type();
    if (IsTritonDotScaledOperandType(operand_type)) {
      continue;
    }
    const HloInstruction* scale = dot.operand(operand_index + 2);
    if (!IsAllOnesScale(*scale) &&
        !ShapeUtil::IsEffectiveScalar(scale->shape())) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Cannot apply a scale to a ", PrimitiveType_Name(operand_type),
          " scaled-dot operand: ",
          scale->ToString(HloPrintOptions::ShortParsable())));
    }
  }

  Value lhs_scale;
  if (IsTritonDotScaledOperandType(lhs_primitive_type) && operands.lhs_scale) {
    lhs_scale = ReinterpretScaleIfNeeded(b, operands.lhs_scale);
  }

  Value rhs_scale;
  if (IsTritonDotScaledOperandType(rhs_primitive_type) && operands.rhs_scale) {
    rhs_scale = ReinterpretScaleIfNeeded(b, operands.rhs_scale);
    auto rhs_scale_type = mlir::cast<mlir::ShapedType>(rhs_scale.getType());
    int64_t rank = rhs_scale_type.getRank();
    CHECK_GE(rank, 2) << "RHS scale must be at least rank 2 for scaled dot.";

    std::vector<int64_t> permutation(rank);
    for (int64_t i = 0; i < rank; ++i) {
      permutation[i] = i;
    }
    std::swap(permutation[rank - 2], permutation[rank - 1]);
    rhs_scale = mlir::stablehlo::TransposeOp::create(
        b, rhs_scale, b.getDenseI64ArrayAttr(permutation));
  }

  // Non-sub-byte operands are represented as K-packed.
  bool lhs_k_pack = true;
  bool rhs_k_pack = true;
  if (IsPackedTritonDotScaledOperandType(lhs_primitive_type)) {
    const int64_t lhs_c =
        dot.dot_dimension_numbers().lhs_contracting_dimensions(0);
    lhs_k_pack = dot.operand(0)->shape().layout().minor_to_major(0) == lhs_c;
  }
  if (IsPackedTritonDotScaledOperandType(rhs_primitive_type)) {
    const int64_t rhs_c =
        dot.dot_dimension_numbers().rhs_contracting_dimensions(0);
    rhs_k_pack = dot.operand(1)->shape().layout().minor_to_major(0) == rhs_c;
  }

  ABSL_ASSIGN_OR_RETURN(Type lhs_elem_type,
                   PrimitiveTypeToMlirType(b, lhs_primitive_type));
  ABSL_ASSIGN_OR_RETURN(Type rhs_elem_type,
                   PrimitiveTypeToMlirType(b, rhs_primitive_type));

  auto dot_scaled_op = xtile::DotScaledOp::create(
      b, operands.accumulator.getType(), operands.lhs, operands.rhs, lhs_scale,
      rhs_scale, /*fastMath=*/true, lhs_k_pack, rhs_k_pack, lhs_elem_type,
      rhs_elem_type, operands.dot_dimension_numbers);

  auto add_result =
      mlir::isa<mlir::IntegerType>(
          dot_scaled_op.getResult().getType().getElementType())
          ? mlir::arith::AddIOp::create(b, operands.accumulator, dot_scaled_op)
          : mlir::arith::AddFOp::create(b, operands.accumulator, dot_scaled_op);
  return add_result->getResult(0);
}

namespace {

absl::StatusOr<Value> EmitStableHloDotAndAdd(
    mlir::ImplicitLocOpBuilder& b, Value lhs, Value rhs, Value acc,
    PrecisionSpec precision_spec,
    mlir::stablehlo::DotDimensionNumbersAttr dims) {
  auto precision_config = mlir::stablehlo::PrecisionConfigAttr::get(
      b.getContext(), {precision_spec.lhs_operand_precision,
                       precision_spec.rhs_operand_precision});
  ABSL_ASSIGN_OR_RETURN(
      mlir::stablehlo::DotAlgorithmAttr algorithm,
      stablehlo::ConvertDotAlgorithm(precision_spec.algorithm, &b));
  auto dot = mlir::stablehlo::DotGeneralOp::create(
      b, acc.getType(), lhs, rhs, dims,
      /*precision_config=*/precision_config,
      /*algorithm=*/algorithm);

  auto add_result =
      mlir::isa<mlir::IntegerType>(dot.getResult().getType().getElementType())
          ? mlir::arith::AddIOp::create(b, acc, dot)
          : mlir::arith::AddFOp::create(b, acc, dot);
  return add_result->getResult(0);
}

}  // namespace

absl::StatusOr<Type> GetAlgUnsetAccumulatorType(mlir::ImplicitLocOpBuilder& b,
                                                const HloInstruction& dot,
                                                bool is_cpu) {
  if (is_cpu) {
    PrimitiveType output_type = dot.shape().element_type();
    if (primitive_util::IsIntegralType(output_type) &&
        primitive_util::IsIntegralType(
            dot.operand(0)->shape().element_type()) &&
        primitive_util::IsIntegralType(
            dot.operand(1)->shape().element_type())) {
      ABSL_ASSIGN_OR_RETURN(Type mlir_output_type,
                       PrimitiveTypeToMlirType(b, output_type));
      return GetSignlessType(mlir_output_type);
    }
  }
  ABSL_ASSIGN_OR_RETURN(
      PrimitiveType accumulator_type,
      algorithm_util::GetDefaultGemmAlgorithmAccumulatorType(&dot));
  return PrimitiveTypeToMlirType(b, accumulator_type);
}

absl::StatusOr<std::optional<Type>> DotDefaultOperandsType(
    mlir::ImplicitLocOpBuilder& b, const HloInstruction& dot) {
  ABSL_ASSIGN_OR_RETURN(
      Type lhs_type,
      PrimitiveTypeToMlirType(b, dot.operand(0)->shape().element_type()));
  ABSL_ASSIGN_OR_RETURN(
      Type rhs_type,
      PrimitiveTypeToMlirType(b, dot.operand(1)->shape().element_type()));

  if (lhs_type != rhs_type) {
    return std::nullopt;
  }
  if (!lhs_type.isFloat(32)) {
    return std::nullopt;
  }
  auto debug_options = dot.GetModule()->config().debug_options();
  for (int p : dot.precision_config().operand_precision()) {
    if (p != PrecisionConfig::DEFAULT) {
      return lhs_type;
    }
  }
  if (debug_options.xla_gpu_default_to_alg_dot_bf16_bf16_f32()) {
    return b.getBF16Type();
  }
  return lhs_type;
}

// Returns the `Type` that the dot operands should be casted to if there is a
// clear candidate. Raises an error if there are multiple allowed choices but
// the operands do not already conform to any of them. Returns `std::nullopt` if
// no casting is a priori needed.
absl::StatusOr<std::optional<Type>> GetForceOperandsType(
    mlir::ImplicitLocOpBuilder& b, const HloInstruction& dot,
    const DotOperands& dot_operands) {
  PrecisionConfig::Algorithm algorithm = dot.precision_config().algorithm();
  if (algorithm == PrecisionConfig::ALG_UNSET) {
    return DotDefaultOperandsType(b, dot);
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<PrimitiveType> allowed_operands_primitive_types,
      algorithm_util::GetAllowedOperandsTypeForAlgorithm(algorithm));
  CHECK(!allowed_operands_primitive_types.empty());

  std::vector<Type> allowed_operands_types;
  allowed_operands_types.reserve(allowed_operands_primitive_types.size());
  for (PrimitiveType primitive_type : allowed_operands_primitive_types) {
    ABSL_ASSIGN_OR_RETURN(Type type, PrimitiveTypeToMlirType(b, primitive_type));
    allowed_operands_types.push_back(type);
  }

  Type lhs_type = ElementType(dot_operands.lhs);
  Type rhs_type = ElementType(dot_operands.rhs);
  if (allowed_operands_types.size() == 1) {
    // If there is a single allowed operand type, we force the operands to use
    // this type.
    return allowed_operands_types.front();
  }

  // If there are several allowed operand types, we just check that the
  // operands have the same type, and that this type is one of the allowed
  // ones. Raise an error otherwise.
  if (lhs_type != rhs_type ||
      !absl::c_linear_search(allowed_operands_types, lhs_type)) {
    std::string allowed_operands_types_str = absl::StrJoin(
        allowed_operands_types, ", ",
        [&](std::string* out, Type type) { absl::StrAppend(out, type); });
    return absl::FailedPreconditionError(absl::StrCat(
        "Expected dot operands to both have the same type, and for this type "
        "to be one of the following types: ",
        allowed_operands_types_str, " but got ", lhs_type, " and ", rhs_type));
  }

  return std::nullopt;
}

}  // namespace

absl::StatusOr<Type> GetDotAccumulatorType(mlir::ImplicitLocOpBuilder& b,
                                           const HloInstruction& dot,
                                           bool is_cpu) {
  const PrecisionConfig::Algorithm algorithm =
      dot.precision_config().algorithm();

  if (algorithm == PrecisionConfig::ALG_UNSET) {
    return GetAlgUnsetAccumulatorType(b, dot, is_cpu);
  }

  ABSL_ASSIGN_OR_RETURN(PrimitiveType accumulator_type,
                   algorithm_util::GetDotAccumulatorType(algorithm));
  return PrimitiveTypeToMlirType(b, accumulator_type);
}

absl::StatusOr<Value> EmitSingleTileDot(mlir::ImplicitLocOpBuilder& b,
                                        const HloInstruction& instr,
                                        const DotDimensionNumbers& dim_nums,
                                        DotOperands dot_operands, bool is_cpu) {
  const PrecisionConfig& precision_config = instr.precision_config();
  PrecisionConfig::Algorithm algorithm = precision_config.algorithm();
  // An empty `operand_precision` is valid HLO and means DEFAULT precision for
  // both operands.
  auto operand_precision = [&](int operand) -> PrecisionConfig::Precision {
    return operand < precision_config.operand_precision_size()
               ? precision_config.operand_precision(operand)
               : PrecisionConfig::DEFAULT;
  };
  PrecisionSpec precision_spec{
      algorithm, XlaPrecisionToStableHloPrecision(operand_precision(0)),
      XlaPrecisionToStableHloPrecision(operand_precision(1))};

  ABSL_ASSIGN_OR_RETURN(std::optional<Type> force_operands_type,
                   GetForceOperandsType(b, instr, dot_operands));
  ABSL_ASSIGN_OR_RETURN(Type force_accumulator_type,
                   GetDotAccumulatorType(b, instr, is_cpu));

  if (force_operands_type.has_value()) {
    if (ElementType(dot_operands.lhs) != *force_operands_type) {
      dot_operands.lhs = Cast(b, dot_operands.lhs, *force_operands_type);
    }

    if (ElementType(dot_operands.rhs) != *force_operands_type) {
      dot_operands.rhs = Cast(b, dot_operands.rhs, *force_operands_type);
    }
  }

  if (ElementType(dot_operands.accumulator) != force_accumulator_type) {
    dot_operands.accumulator =
        Cast(b, dot_operands.accumulator, force_accumulator_type);
  }

  mlir::stablehlo::DotDimensionNumbersAttr dot_dimension_numbers =
      xla::stablehlo::ConvertDotDimensionNumbers(dim_nums, &b);

  ABSL_ASSIGN_OR_RETURN(Value result, EmitStableHloDotAndAdd(
                                     b, dot_operands.lhs, dot_operands.rhs,
                                     dot_operands.accumulator, precision_spec,
                                     dot_dimension_numbers));

  // TODO(b/393299275): once we've moved on from the legacy emitter, we should
  // make sure that this accumulator type is equal to the one derived here.
  Type outer_accumulator_type = ElementType(dot_operands.accumulator);
  if (ElementType(result) != outer_accumulator_type) {
    result = Cast(b, result, outer_accumulator_type);
  }

  return result;
}

// Convenience overload for HloDotInstruction: extracts dimension numbers from
// the instruction itself.
absl::StatusOr<Value> EmitSingleTileDot(mlir::ImplicitLocOpBuilder& b,
                                        const HloDotInstruction& dot,
                                        DotOperands dot_operands, bool is_cpu) {
  return EmitSingleTileDot(b, dot, dot.dot_dimension_numbers(), dot_operands,
                           is_cpu);
}

absl::StatusOr<Value> EmitSingleTileScaledDot(
    mlir::ImplicitLocOpBuilder& b, const HloScaledDotInstruction& scaled_dot,
    ScaledDotOperands dot_operands) {
  dot_operands.dot_dimension_numbers =
      ::xla::stablehlo::ConvertDotDimensionNumbers(
          scaled_dot.dot_dimension_numbers(), &b);
  return ScaledDot(b, scaled_dot, dot_operands);
}

}  // namespace xtile
}  // namespace xla
