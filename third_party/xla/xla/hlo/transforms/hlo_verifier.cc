/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/hlo/transforms/hlo_verifier.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/collective_op_group_mode.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instruction_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_schedule.h"
#include "xla/hlo/transforms/collectives/collective_permute_cycle.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/permutation_util.h"
#include "xla/primitive_util.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/service/shape_inference.h"
#include "xla/service/source_target_pairs.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/side_effect_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/platform/errors.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/platform.h"

namespace xla {
namespace {

bool IsCallerInstruction(HloInstruction* hlo) {
  return HloInstruction::MightHaveCalledComputations(hlo->opcode());
}

absl::Status CheckOperandCount(const HloInstruction* hlo, int expected) {
  if (hlo->operand_count() != expected) {
    return Internal("Expected %d operands for %s instruction: %s", expected,
                    HloOpcodeString(hlo->opcode()), hlo->ToString());
  }
  return absl::OkStatus();
}

absl::Status CheckUnaryOpWithResultAccuracy(HloInstruction* unary) {
  HloOpcode opcode = unary->opcode();
  if (unary->has_result_accuracy()) {
    if (IsUnaryOpWithResultAccuracy(unary->opcode())) {
      return absl::OkStatus();
    }
    return Internal("Unary op with result accuracy is not supported for %s",
                    HloOpcodeString(opcode));
  }
  return absl::OkStatus();
}
}  // namespace

/*static*/ absl::Status ShapeVerifier::CheckParameterCount(
    const HloInstruction* calling_instruction,
    const HloComputation* computation, int expected) {
  if (computation->num_parameters() != expected) {
    return Internal(
        "Expected computation %s called from %s to have %d parameters, has %d",
        computation->name(), calling_instruction->name(), expected,
        computation->num_parameters());
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::Preprocess(HloInstruction* hlo) {
  if (!hlo->called_computations().empty() && !IsCallerInstruction(hlo)) {
    return Internal(
        "Called computations specified for non-caller instruction %s",
        hlo->ToString());
  }
  std::optional<int> arity = HloOpcodeArity(hlo->opcode());
  if (arity) {
    ABSL_RETURN_IF_ERROR(CheckOperandCount(hlo, *arity));
  }
  if (hlo->shape().is_unbounded_dynamic() &&
      (opts_.supported_unbounded_dynamic_op == nullptr ||
       !opts_.supported_unbounded_dynamic_op(hlo))) {
    return InvalidArgument("Unbounded dynamism is disabled for instruction: %s",
                           hlo->ToString());
  }
  if (opts_.layout_sensitive && hlo->shape().has_layout()) {
    if (hlo->shape().layout().minor_to_major().size() !=
        hlo->shape().dimensions().size()) {
      return InvalidArgument(
          "Instruction has mismatched minor-to-major size and dimension size: "
          "%s",
          hlo->ToString());
    }
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleElementwiseUnary(HloInstruction* hlo) {
  return CheckUnaryShape(hlo);
}

absl::Status ShapeVerifier::HandleElementwiseBinary(HloInstruction* hlo) {
  return CheckBinaryShape(hlo);
}

absl::Status ShapeVerifier::HandleClamp(HloInstruction* clamp) {
  return CheckTernaryShape(clamp);
}

absl::Status ShapeVerifier::HandleFma(HloInstruction* fma) {
  return CheckTernaryShape(fma);
}

absl::Status ShapeVerifier::HandleSelect(HloInstruction* select) {
  return CheckTernaryShape(select);
}

absl::Status ShapeVerifier::HandleConcatenate(HloInstruction* concatenate) {
  std::vector<const Shape*> operand_shapes;
  for (const HloInstruction* operand : concatenate->operands()) {
    operand_shapes.push_back(&operand->shape());
  }
  return CheckShape(concatenate,
                    ShapeInference::InferConcatOpShape(
                        operand_shapes, concatenate->concatenate_dimension()));
}

absl::Status ShapeVerifier::HandleConvert(HloInstruction* convert) {
  return CheckShape(convert, ShapeInference::InferConvertShape(
                                 convert->operand(0)->shape(),
                                 convert->shape().element_type()));
}

absl::Status ShapeVerifier::HandleBitcastConvert(HloInstruction* convert) {
  return CheckShape(convert, ShapeInference::InferBitcastConvertShape(
                                 convert->operand(0)->shape(),
                                 convert->shape().element_type()));
}

absl::Status ShapeVerifier::HandleStochasticConvert(HloInstruction* convert) {
  return CheckShape(
      convert, ShapeInference::InferStochasticConvertShape(
                   convert->operand(0)->shape(), convert->operand(1)->shape(),
                   convert->shape().element_type()));
}

absl::Status ShapeVerifier::HandleCopy(HloInstruction* copy) {
  return CheckUnaryShape(copy);
}

absl::StatusOr<std::vector<int64_t>> ShapeVerifier::ComputeBlockScaleExtents(
    const HloInstruction* hlo, int64_t values_idx, const Shape& values,
    const Shape& scale,
    const BlockScalingConfig::TensorBlockScalingConfig& config) {
  const int64_t rank = values.dimensions().size();
  const int64_t scale_rank = scale.dimensions().size();
  if (config.scale_subdimensions().empty()) {
    if (scale_rank != rank) {
      return InvalidArgument(
          "Block scale %s must have the same rank as operand %d %s in %s",
          ShapeUtil::HumanString(scale), values_idx,
          ShapeUtil::HumanString(values), hlo->ToString());
    }
    return std::vector<int64_t>(scale.dimensions().begin(),
                                scale.dimensions().end());
  }
  if (config.scale_subdimensions_size() != rank) {
    return InvalidArgument(
        "Block scaling scale_subdimensions for operand %d must have %d "
        "entries, got %d in %s",
        values_idx, rank, config.scale_subdimensions_size(), hlo->ToString());
  }
  std::vector<bool> seen(scale_rank, false);
  int64_t seen_count = 0;
  std::vector<int64_t> extents(rank, 1);
  for (int64_t d = 0; d < rank; ++d) {
    for (int64_t s : config.scale_subdimensions(d).dimensions()) {
      if (s < 0 || s >= scale_rank) {
        return InvalidArgument(
            "Block scaling scale_subdimensions index %d for operand %d out of "
            "bounds [0, %d) in %s",
            s, values_idx, scale_rank, hlo->ToString());
      }
      if (seen[s]) {
        return InvalidArgument(
            "Duplicate scale_subdimensions index %d for operand %d in %s", s,
            values_idx, hlo->ToString());
      }
      seen[s] = true;
      ++seen_count;
      const int64_t dim_size = scale.dimensions(s);
      if (dim_size < 0) {
        return InvalidArgument(
            "Block scaling scale dimension %d for operand %d cannot be "
            "negative/unbounded (%d) in %s",
            s, values_idx, dim_size, hlo->ToString());
      }
      if (dim_size > 0 &&
          extents[d] > std::numeric_limits<int64_t>::max() / dim_size) {
        return InvalidArgument(
            "Block scaling scale_subdimensions product overflows int64_t for "
            "operand %d dimension %d in %s",
            values_idx, d, hlo->ToString());
      }
      extents[d] *= dim_size;
    }
  }
  if (seen_count != scale_rank) {
    return InvalidArgument(
        "Block scaling scale_subdimensions for operand %d must be a "
        "permutation of [0, %d), referenced %d dimensions in %s",
        values_idx, scale_rank, seen_count, hlo->ToString());
  }
  return extents;
}

absl::Status ShapeVerifier::VerifyBlockScaleShape(
    const HloInstruction* hlo, int64_t values_idx,
    const BlockScalingConfig::TensorBlockScalingConfig& config) {
  const Shape& values = hlo->operand(values_idx)->shape();
  const Shape& scale = hlo->operand(config.scale_idx())->shape();
  if (!values.IsArray()) {
    return InvalidArgument(
        "Expected array operand %d for block scaling, got %s in %s", values_idx,
        ShapeUtil::HumanString(values), hlo->ToString());
  }
  const int64_t rank = values.dimensions().size();
  ABSL_ASSIGN_OR_RETURN(
      std::vector<int64_t> scale_extents,
      ComputeBlockScaleExtents(hlo, values_idx, values, scale, config));
  absl::Span<const int64_t> block_sizes = config.block_sizes();
  if (!block_sizes.empty() && block_sizes.size() != rank) {
    return InvalidArgument(
        "Block scaling block_sizes for operand %d must have %d entries, got %d "
        "in %s",
        values_idx, rank, block_sizes.size(), hlo->ToString());
  }
  for (int64_t d = 0; d < rank; ++d) {
    const int64_t scale_dim = scale_extents[d];
    const int64_t values_dim = values.dimensions(d);
    if (block_sizes.empty()) {
      if (scale_dim <= 0 || values_dim % scale_dim != 0) {
        return InvalidArgument(
            "Block scale dimension %d (size %d) must evenly divide operand %d "
            "dimension %d (size %d) in %s",
            d, scale_dim, values_idx, d, values_dim, hlo->ToString());
      }
      continue;
    }
    if (block_sizes[d] <= 0 || scale_dim <= 0) {
      return InvalidArgument(
          "Block scaling block size %d and scale size %d for operand %d "
          "dimension %d must be positive in %s",
          block_sizes[d], scale_dim, values_idx, d, hlo->ToString());
    }
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::VerifySparsityAndBlockScaling(
    const HloInstruction* hlo) {
  if (hlo->operand_count() < 2) {
    return InvalidArgument("%s must have at least 2 operands, got %d",
                           HloOpcodeString(hlo->opcode()),
                           hlo->operand_count());
  }
  std::vector<char> seen_indices(hlo->operand_count(), false);
  int64_t seen_count = 0;
  auto check_idx = [&](int32_t idx, absl::string_view desc) -> absl::Status {
    if (idx < 2 || idx >= hlo->operand_count()) {
      return InvalidArgument("%s %d out of bounds", desc, idx);
    }
    if (!hlo->operand(idx)->shape().IsArray()) {
      return InvalidArgument(
          "Expected array argument for %s at index %d, but got %s", desc, idx,
          ShapeUtil::HumanString(hlo->operand(idx)->shape()));
    }
    if (seen_indices[idx]) {
      return InvalidArgument("Duplicate index %d for %s", idx, desc);
    }
    seen_indices[idx] = true;
    ++seen_count;
    return absl::OkStatus();
  };

  if (hlo->sparsity_config().has_lhs()) {
    ABSL_RETURN_IF_ERROR(
        check_idx(hlo->sparsity_config().lhs().idx(), "Sparsity idx for lhs"));
  }
  if (hlo->sparsity_config().has_rhs()) {
    ABSL_RETURN_IF_ERROR(
        check_idx(hlo->sparsity_config().rhs().idx(), "Sparsity idx for rhs"));
  }
  const bool is_convolution = hlo->opcode() == HloOpcode::kConvolution;
  const BlockScalingConfig& block_scaling = hlo->block_scaling_config();
  const auto check_scaling_side =
      [&](const BlockScalingConfig::TensorBlockScalingConfig& side_config,
          absl::string_view side_name) -> absl::Status {
    if (side_config.has_quantization_config()) {
      if (!is_convolution) {
        return InvalidArgument(
            "Block scaling quantization_config for %s is only supported on "
            "convolution in %s",
            side_name, hlo->ToString());
      }
      if (side_config.has_scale_idx()) {
        return InvalidArgument(
            "Block scaling scale_idx for %s must not be set when "
            "quantization_config is set in %s",
            side_name, hlo->ToString());
      }
      if (side_config.has_zero_idx()) {
        return InvalidArgument(
            "Block scaling zero_idx for %s is not supported with "
            "quantization_config in %s",
            side_name, hlo->ToString());
      }
      return absl::OkStatus();
    }
    if (!side_config.has_scale_idx()) {
      return InvalidArgument(
          "Block scaling for %s requires scale_idx or quantization_config in "
          "%s",
          side_name, hlo->ToString());
    }
    ABSL_RETURN_IF_ERROR(
        check_idx(side_config.scale_idx(),
                  absl::StrCat("Block scaling scale_idx for ", side_name)));
    if (side_config.has_zero_idx()) {
      ABSL_RETURN_IF_ERROR(
          check_idx(side_config.zero_idx(),
                    absl::StrCat("Block scaling zero_idx for ", side_name)));
    }
    return absl::OkStatus();
  };
  if (block_scaling.has_lhs()) {
    ABSL_RETURN_IF_ERROR(check_scaling_side(block_scaling.lhs(), "lhs"));
  }
  if (block_scaling.has_rhs()) {
    ABSL_RETURN_IF_ERROR(check_scaling_side(block_scaling.rhs(), "rhs"));
  }
  if (seen_count != hlo->operand_count() - 2) {
    return InvalidArgument(
        "Expected all %d extra operands to be referenced by sparsity_config or "
        "block_scaling_config, but %d were referenced",
        hlo->operand_count() - 2, seen_count);
  }
  // Indices are validated above, so the scale operands can be inspected.
  const BlockScalingConfig::TensorBlockScalingConfig* sides[] = {
      block_scaling.has_lhs() ? &block_scaling.lhs() : nullptr,
      block_scaling.has_rhs() ? &block_scaling.rhs() : nullptr};
  std::vector<char> seen_computations(hlo->called_computations().size(), false);
  int64_t seen_computation_count = 0;
  for (int64_t values_idx = 0; values_idx < 2; ++values_idx) {
    if (sides[values_idx] == nullptr) {
      continue;
    }
    const BlockScalingConfig::TensorBlockScalingConfig& side_config =
        *sides[values_idx];
    if (side_config.has_quantization_config()) {
      const BlockScalingConfig::BlockQuantizationConfig& quant_config =
          side_config.quantization_config();
      const Shape& operand_shape = hlo->operand(values_idx)->shape();
      if (!operand_shape.IsArray()) {
        return InvalidArgument(
            "Expected array operand %d for block quantization, got %s in %s",
            values_idx, ShapeUtil::HumanString(operand_shape), hlo->ToString());
      }
      const int64_t operand_rank = operand_shape.dimensions().size();
      if (side_config.block_sizes().size() != operand_rank) {
        return InvalidArgument(
            "Block quantization for operand %d requires block_sizes with %d "
            "entries, got %d in %s",
            values_idx, operand_rank, side_config.block_sizes().size(),
            hlo->ToString());
      }
      for (int64_t dim = 0; dim < operand_rank; ++dim) {
        const int64_t block_size = side_config.block_sizes(dim);
        if (block_size <= 0 ||
            (block_size > 1 && operand_shape.is_dynamic_dimension(dim)) ||
            operand_shape.dimensions(dim) % block_size != 0) {
          return InvalidArgument(
              "Block quantization block_size %d must be positive, static when "
              "> 1, and evenly divide operand %d dimension %d (size %d) in %s",
              block_size, values_idx, dim, operand_shape.dimensions(dim),
              hlo->ToString());
        }
      }
      if (!primitive_util::IsArrayType(quant_config.scales_type()) ||
          !primitive_util::IsArrayType(quant_config.values_type())) {
        return InvalidArgument(
            "Block quantization for operand %d requires valid array "
            "scales_type and values_type in %s",
            values_idx, hlo->ToString());
      }
      if (!quant_config.has_computation_idx()) {
        return InvalidArgument(
            "Block quantization for operand %d requires scale_fn "
            "(computation_idx) in %s",
            values_idx, hlo->ToString());
      }
      const int32_t computation_idx = quant_config.computation_idx();
      if (computation_idx < 0 ||
          computation_idx >=
              static_cast<int32_t>(hlo->called_computations().size())) {
        return InvalidArgument(
            "Block quantization computation_idx %d for operand %d out of "
            "bounds (called_computations size %d) in %s",
            computation_idx, values_idx, hlo->called_computations().size(),
            hlo->ToString());
      }
      if (!seen_computations[computation_idx]) {
        seen_computations[computation_idx] = true;
        ++seen_computation_count;
      }
      const HloComputation* scale_computation =
          hlo->called_computations()[computation_idx];
      const Shape expected_input_scalar =
          ShapeUtil::MakeScalarShape(operand_shape.element_type());
      const Shape expected_f32_scalar = ShapeUtil::MakeScalarShape(F32);
      const bool allow_f32_root = quant_config.scales_type() == F32 &&
                                  operand_shape.element_type() != F32;
      const bool valid_root_shape =
          ShapeUtil::Compatible(scale_computation->root_instruction()->shape(),
                                expected_input_scalar) ||
          (allow_f32_root &&
           ShapeUtil::Compatible(scale_computation->root_instruction()->shape(),
                                 expected_f32_scalar));
      if (scale_computation->num_parameters() != 1 ||
          !ShapeUtil::Compatible(
              scale_computation->parameter_instruction(0)->shape(),
              expected_input_scalar) ||
          !valid_root_shape) {
        const std::string expected_return_str =
            allow_f32_root
                ? absl::StrCat(ShapeUtil::HumanString(expected_input_scalar),
                               " or ",
                               ShapeUtil::HumanString(expected_f32_scalar))
                : ShapeUtil::HumanString(expected_input_scalar);
        return InvalidArgument(
            "Block quantization computation %s for operand %d must take one "
            "%s scalar and return a %s scalar in %s",
            scale_computation->name(), values_idx,
            ShapeUtil::HumanString(expected_input_scalar), expected_return_str,
            hlo->ToString());
      }
      continue;
    }
    ABSL_RETURN_IF_ERROR(VerifyBlockScaleShape(hlo, values_idx, side_config));
    if (side_config.has_zero_idx() &&
        !ShapeUtil::SameDimensions(
            hlo->operand(side_config.zero_idx())->shape(),
            hlo->operand(side_config.scale_idx())->shape())) {
      return InvalidArgument(
          "Block scaling zero point and scale for operand %d must have the "
          "same dimensions in %s",
          values_idx, hlo->ToString());
    }
  }
  if (is_convolution &&
      seen_computation_count !=
          static_cast<int64_t>(hlo->called_computations().size())) {
    return InvalidArgument(
        "Expected all %d called_computations on convolution to be referenced "
        "by quantization_config, but %d were referenced in %s",
        hlo->called_computations().size(), seen_computation_count,
        hlo->ToString());
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleDot(HloInstruction* dot) {
  ABSL_RETURN_IF_ERROR(VerifySparsityAndBlockScaling(dot));
  ABSL_ASSIGN_OR_RETURN(const Shape expected,
                   ShapeInference::InferDotOpShape(
                       dot->operand(0)->shape(), dot->operand(1)->shape(),
                       dot->dot_dimension_numbers(),
                       /*preferred_element_type=*/dot->shape().element_type(),
                       dot->sparsity_config()));

  return CheckShape(dot, expected);
}

absl::Status ShapeVerifier::HandleDotGeneral(HloInstruction* dot) {
  // A plain dot must use kDot; dot-general always carries extra operands.
  if (dot->operand_count() <= 2) {
    return InvalidArgument(
        "dot-general must have sparsity or block scaling operands: %s",
        dot->ToString());
  }
  // Only the lhs and rhs have precisions.
  if (dot->precision_config().operand_precision_size() != 2) {
    return InvalidArgument(
        "dot-general must have exactly 2 operand precisions, got %d: %s",
        dot->precision_config().operand_precision_size(), dot->ToString());
  }
  ABSL_RETURN_IF_ERROR(VerifySparsityAndBlockScaling(dot));
  ABSL_ASSIGN_OR_RETURN(const Shape expected,
                   ShapeInference::InferDotOpShape(
                       dot->operand(0)->shape(), dot->operand(1)->shape(),
                       dot->dot_dimension_numbers(),
                       /*preferred_element_type=*/dot->shape().element_type(),
                       dot->sparsity_config()));
  return CheckShape(dot, expected);
}

absl::Status ShapeVerifier::HandleRaggedDot(HloInstruction* ragged_dot) {
  ABSL_RETURN_IF_ERROR(
      CheckOperandCount(ragged_dot, HloRaggedDotInstruction::kOperands));
  ABSL_ASSIGN_OR_RETURN(
      const Shape expected,
      ShapeInference::InferRaggedDotOpShape(
          ragged_dot->operand(0)->shape(), ragged_dot->operand(1)->shape(),
          ragged_dot->operand(2)->shape(),
          ragged_dot->ragged_dot_dimension_numbers(),
          /*preferred_element_type=*/ragged_dot->shape().element_type()));
  return CheckShape(ragged_dot, expected);
}

// Check that the scale operand is a constant and equal to 1. This is the
// magic number for the case when we have no scales for the operand.
absl::StatusOr<bool> IsNoOpScale(const HloInstruction* dot,
                                 const HloInstruction* operand,
                                 const HloInstruction* scale_operand) {
  // It should have the same type as the operand, and the shape should have the
  // same rank as the operand but with dim sizes equal to 1.
  const Shape& shape = scale_operand->shape();
  if (shape.element_type() != operand->shape().element_type()) {
    return false;
  }
  if (operand->shape().element_type() != BF16) {
    return false;
  }
  // It might be enough to check the types only but for now let's check the
  // shape as well.
  return std::all_of(shape.dimensions().begin(), shape.dimensions().end(),
                     [](int64_t dim) { return dim == 1; }) &&
         std::any_of(operand->shape().dimensions().begin(),
                     operand->shape().dimensions().end(),
                     [](int64_t dim) { return dim != 1; });
}

absl::Status ScalesShapeVerifier(
    HloInstruction* dot, const std::array<DotOperandDims, 4>& dim_numbers,
    int64_t operand_number, int64_t scale_operand_number) {
  const HloInstruction* operand = dot->operand(operand_number);
  const HloInstruction* scale_operand = dot->operand(scale_operand_number);

  ABSL_ASSIGN_OR_RETURN(bool is_dummy_scale,
                   IsNoOpScale(dot, operand, scale_operand));
  if (is_dummy_scale) {
    return absl::OkStatus();
  }

  // Check that the operand and scale ranks are the same.
  if (scale_operand->shape().dimensions().size() !=
      operand->shape().dimensions().size()) {
    return absl::FailedPreconditionError(absl::StrFormat(
        "Scale operand %s has a different number of dimensions than "
        "operand %s in %s",
        scale_operand->name(), operand->name(), dot->ToString()));
  }

  // Check that the contracting dimension of the _operand_ has exactly one
  // dimension.
  if (dim_numbers[operand_number].Rank(DotOperandDims::kContracting) != 1) {
    return Internal(
        "Contracting dimensions must have exactly one dimension in instruction "
        "%s",
        dot->ToString());
  }
  auto operand_dims = operand->shape().dimensions();
  auto scale_operand_dims = scale_operand->shape().dimensions();
  for (int i = 0; i < operand_dims.size(); ++i) {
    if (operand_dims[i] % scale_operand_dims[i]) {
      return absl::FailedPreconditionError(absl::StrFormat(
          "Dimension %d of operand \n%s\n should be a multiple of dimension "
          "%d of scale operand \n%s\n in %s",
          i, operand->ToString(), i, scale_operand->ToString(),
          dot->ToString()));
    }
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleScaledDot(HloInstruction* scaled_dot) {
  ABSL_RETURN_IF_ERROR(
      CheckOperandCount(scaled_dot, HloScaledDotInstruction::kOperands));

  ABSL_ASSIGN_OR_RETURN(auto dim_numbers, DotOperandDims::FromScaledDot(scaled_dot));
  ABSL_RETURN_IF_ERROR(ScalesShapeVerifier(scaled_dot, dim_numbers, 0, 2));
  ABSL_RETURN_IF_ERROR(ScalesShapeVerifier(scaled_dot, dim_numbers, 1, 3));
  if (ShapeUtil::IsScalar(scaled_dot->operand(2)->shape()) &&
      ShapeUtil::IsScalar(scaled_dot->operand(3)->shape())) {
    return absl::FailedPreconditionError(absl::StrFormat(
        "At least one of the scales should be not a scalar in %s",
        scaled_dot->ToString()));
  }
  ABSL_ASSIGN_OR_RETURN(
      const Shape expected,
      ShapeInference::InferDotOpShape(
          scaled_dot->operand(0)->shape(), scaled_dot->operand(1)->shape(),
          scaled_dot->dot_dimension_numbers(),
          /*preferred_element_type=*/scaled_dot->shape().element_type()));
  return CheckShape(scaled_dot, expected);
}

absl::Status ShapeVerifier::HandleConvolution(HloInstruction* convolution) {
  ABSL_RETURN_IF_ERROR(VerifySparsityAndBlockScaling(convolution));

  ABSL_ASSIGN_OR_RETURN(
      Shape expected,
      ShapeInference::InferConvolveShape(
          convolution->operand(0)->shape(), convolution->operand(1)->shape(),
          convolution->feature_group_count(), convolution->batch_group_count(),
          convolution->window(), convolution->convolution_dimension_numbers(),
          convolution->sparsity_config(),
          /*preferred_element_type=*/convolution->shape().element_type()));

  return CheckShape(convolution, expected);
}

absl::Status ShapeVerifier::HandleFft(HloInstruction* fft) {
  ABSL_ASSIGN_OR_RETURN(
      const Shape expected,
      ShapeInference::InferFftShape(fft->operand(0)->shape(), fft->fft_type(),
                                    fft->fft_length()));
  return CheckShape(fft, expected);
}

absl::Status ShapeVerifier::HandleTriangularSolve(HloInstruction* hlo) {
  ABSL_ASSIGN_OR_RETURN(const Shape expected,
                   ShapeInference::InferTriangularSolveShape(
                       hlo->operand(0)->shape(), hlo->operand(1)->shape(),
                       hlo->triangular_solve_options()));
  return CheckShape(hlo, expected);
}

absl::Status ShapeVerifier::HandleCholesky(HloInstruction* hlo) {
  ABSL_RETURN_IF_ERROR(CheckOperandCount(hlo, 1));
  ABSL_ASSIGN_OR_RETURN(const Shape expected, ShapeInference::InferCholeskyShape(
                                             hlo->operand(0)->shape()));
  return CheckShape(hlo, expected);
}

absl::Status ShapeVerifier::HandleOptimizationBarrier(HloInstruction* hlo) {
  ABSL_RETURN_IF_ERROR(CheckOperandCount(hlo, 1));
  return CheckShape(hlo, hlo->operand(0)->shape());
}

bool ShapeVerifier::ShapesSame(const Shape& a, const Shape& b,
                               Shape::Equal equal) const {
  if (!opts_.layout_sensitive) {
    return ShapeUtil::Compatible(a, b);
  }
  return equal(a, b);
}

// Checks that `hlo`'s set of ReplicaGroups:
//
//  - names each replica 0 through n-1 exactly once (where n is either number of
//    replicas, or number of partitions, or their product)
//  - does not contain any empty ReplicaGroups.
//
// Note that although none of the groups may be empty, `hlo` is allowed to have
// empty groups when group mode is not kFlattenedID. That just means it has one
// big group.
//
// In general, if replica groups is not empty, all replica groups should be of
// the same size. The exception is all-reduce, where non-uniform replica groups
// are allowed. This is controlled by `uniform_replica_group_size`.
static absl::Status CheckReplicaGroups(HloInstruction* hlo,
                                       CollectiveOpGroupMode group_mode,
                                       bool uniform_replica_group_size = true) {
  if (!hlo->replica_groups().empty()) {
    size_t n = 0;
    for (const ReplicaGroup& g : hlo->replica_groups()) {
      const size_t size = g.replica_ids_size();
      if (size == 0) {
        return Internal("Instruction cannot have an empty replica group: %s",
                        hlo->ToString());
      }
      n += size;
    }
    std::vector<bool> seen_replica_ids(n, false);
    for (const ReplicaGroup& g : hlo->replica_groups()) {
      for (int64_t i : g.replica_ids()) {
        if (i < 0 || i >= n) {
          return Internal(
              "Replica %d is out of range (should be in [0, %d) range) in "
              "instruction's replica-groups: %s",
              i, n, hlo->ToString());
        }
        if (seen_replica_ids[i]) {
          return Internal(
              "Replica %d is repeated in instruction's replica-groups: %s", i,
              hlo->ToString());
        }
        seen_replica_ids[i] = true;
      }
    }
    // If we come here then it is guaranteed that we have seen all replicas from
    // 0 to n-1. This is because we calculate the `n` in the first pass and then
    // on the second pass we only add to `seen_replica_ids` iff we see a replica
    // id in the range [0, n) for the first time. So, there is no need to check
    // that all `seen_replica_ids` values are true.
    if constexpr (tsl::kIsDebugBuild) {
      for (int64_t i = 0; i < n; ++i) {
        CHECK(seen_replica_ids[i])
            << "Programming error: seen_replica_ids[" << i << "] is false!";
      }
    }

    // replica-groups have numbers [0, n). This n should be either replica or
    // partition count, or their product. In some cases, replica and/or
    // partition count is not set in the HloModule config and has a default
    // value of 1. For those cases, skip this part of the verification.
    int64_t replica_count = hlo->GetModule()->config().replica_count();
    int64_t num_partitions = hlo->GetModule()->config().num_partitions();
    switch (group_mode) {
      case CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA:
      case CollectiveOpGroupMode::
          COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA_AND_PARTITION: {
        TF_RET_CHECK(replica_count == 1 || n == replica_count)
            << "In " << CollectiveOpGroupModeToString(group_mode)
            << " mode, replica groups should contain " << replica_count
            << " replicas, but found " << n << ": " << hlo->ToString();
        break;
      }
      case CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_PARTITION: {
        TF_RET_CHECK(num_partitions == 1 || n == num_partitions)
            << "In " << CollectiveOpGroupModeToString(group_mode)
            << " mode, replica groups should contain " << num_partitions
            << " partitions, but found " << n << ": " << hlo->ToString();
        break;
      }
      case CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID: {
        const int64_t num_flattened_ids = replica_count * num_partitions;
        TF_RET_CHECK(num_flattened_ids == 1 || n == num_flattened_ids)
            << "In " << CollectiveOpGroupModeToString(group_mode)
            << " mode, replica groups should contain " << num_flattened_ids
            << " flattened IDs, but found " << n << ": " << hlo->ToString();
        break;
      }
      default: {
        return InvalidArgument("Invalid collective op group mode: %d",
                               static_cast<int>(group_mode));
      }
    }

    if (uniform_replica_group_size) {
      int64_t size = hlo->replica_groups()[0].replica_ids_size();
      for (const ReplicaGroup& g : hlo->replica_groups()) {
        TF_RET_CHECK(size == g.replica_ids_size())
            << "Replica groups expected to be of uniform size";
      }
    }
  } else {
    TF_RET_CHECK(group_mode !=
                 CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID)
        << "Replica groups must be specified in flattened-id mode";
  }

  return absl::OkStatus();
}

static absl::Status CheckCommonAllGatherInvariants(
    HloAllGatherInstruction* ag, int64_t* computed_shard_count,
    bool check_replica_groups) {
  CHECK_NE(computed_shard_count, nullptr) << "Expected a shard count as input";
  ABSL_ASSIGN_OR_RETURN(CollectiveOpGroupMode group_mode,
                   GetCollectiveOpGroupMode(ag->channel_id().has_value(),
                                            ag->use_global_device_ids()));
  if (check_replica_groups) {
    ABSL_RETURN_IF_ERROR(CheckReplicaGroups(ag, group_mode));
  }
  TF_RET_CHECK(ag->all_gather_dimension() >= 0);
  TF_RET_CHECK(ag->operand_count() >= 1);

  int64_t shard_count;
  for (int64_t i = 0; i < ag->operand_count(); ++i) {
    TF_RET_CHECK(
        ag->operand(i)->shape().IsArray() &&
        ag->all_gather_dimension() <
            static_cast<int64_t>(ag->operand(i)->shape().dimensions().size()));

    Shape output_shape;
    if (ag->opcode() == HloOpcode::kAllGather) {
      if (ag->operand_count() > 1) {
        TF_RET_CHECK(ag->shape().IsTuple() &&
                     ag->operand_count() == ag->shape().tuple_shapes().size());
      }
      output_shape = (ag->operand_count() == 1) ? ag->shape()
                                                : ag->shape().tuple_shapes(i);
    } else {
      TF_RET_CHECK(ag->opcode() == HloOpcode::kAllGatherStart);
      TF_RET_CHECK(ag->shape().IsTuple() &&
                   ag->shape().tuple_shapes().size() == 2);
      if (ag->operand_count() > 1) {
        TF_RET_CHECK(ag->shape().tuple_shapes(1).IsTuple() &&
                     ag->operand_count() ==
                         ag->shape().tuple_shapes(1).tuple_shapes().size());
      }
      output_shape = (ag->operand_count() == 1)
                         ? ag->shape().tuple_shapes(1)
                         : ag->shape().tuple_shapes(1).tuple_shapes(i);
    }
    TF_RET_CHECK(ag->all_gather_dimension() <
                 static_cast<int64_t>(output_shape.dimensions().size()));
    if (i == 0) {
      shard_count = CeilOfRatio(
          output_shape.dimensions(ag->all_gather_dimension()),
          ag->operand(i)->shape().dimensions(ag->all_gather_dimension()));
    }
  }

  int64_t subgroup_size = GetSubgroupSize(ag, group_mode);
  // If replica and partition count is not explicitly set, it will have a
  // default value of 1, in which case the subgroup_size will be 1 as well. Skip
  // these verification checks in that case.
  TF_RET_CHECK(subgroup_size == 1 || shard_count == subgroup_size)
      << "shard_count = " << shard_count
      << ", subgroup_size = " << subgroup_size << ", " << ag->ToString();
  *computed_shard_count = shard_count;
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleAllGather(HloInstruction* hlo) {
  auto ag = Cast<HloAllGatherInstruction>(hlo);
  int64_t shard_count;
  ABSL_RETURN_IF_ERROR(CheckCommonAllGatherInvariants(
      ag, &shard_count, opts_.ShouldCheckReplicaGroups()));
  std::vector<const Shape*> operand_shapes;
  for (const HloInstruction* operand : hlo->operands()) {
    operand_shapes.push_back(&operand->shape());
  }
  return CheckShape(
      ag, ShapeInference::InferAllGatherShape(
              operand_shapes, ag->all_gather_dimension(), shard_count));
}

absl::Status ShapeVerifier::HandleAllGatherStart(HloInstruction* hlo) {
  auto ag = Cast<HloAllGatherInstruction>(hlo);
  int64_t shard_count;
  ABSL_RETURN_IF_ERROR(CheckCommonAllGatherInvariants(
      ag, &shard_count, opts_.ShouldCheckReplicaGroups()));
  std::vector<const Shape*> operand_shapes;
  for (const HloInstruction* operand : hlo->operands()) {
    operand_shapes.push_back(&operand->shape());
  }
  return CheckShape(
      ag, ShapeInference::InferAllGatherStartShape(
              operand_shapes, ag->all_gather_dimension(), shard_count));
}

absl::Status ShapeVerifier::HandleAllGatherDone(HloInstruction* hlo) {
  return CheckShape(
      hlo, ShapeInference::InferAllGatherDoneShape(hlo->operand(0)->shape()));
}

absl::Status ShapeVerifier::HandleAllReduce(HloInstruction* hlo) {
  auto ar = Cast<HloAllReduceInstruction>(hlo);
  if (opts_.ShouldCheckReplicaGroups()) {
    ABSL_ASSIGN_OR_RETURN(CollectiveOpGroupMode group_mode,
                     GetCollectiveOpGroupMode(ar->channel_id().has_value(),
                                              ar->use_global_device_ids()));
    ABSL_RETURN_IF_ERROR(CheckReplicaGroups(ar, group_mode,
                                       /*uniform_replica_group_size=*/false));
  }
  std::vector<const Shape*> operand_shapes;
  for (const HloInstruction* operand : hlo->operands()) {
    operand_shapes.push_back(&operand->shape());
  }
  return CheckShape(hlo, ShapeInference::InferAllReduceShape(operand_shapes));
}

absl::Status ShapeVerifier::HandleReduceScatter(HloInstruction* hlo) {
  auto ars = Cast<HloReduceScatterInstruction>(hlo);
  ABSL_ASSIGN_OR_RETURN(CollectiveOpGroupMode group_mode,
                   GetCollectiveOpGroupMode(ars->channel_id().has_value(),
                                            ars->use_global_device_ids()));
  if (opts_.ShouldCheckReplicaGroups()) {
    ABSL_RETURN_IF_ERROR(CheckReplicaGroups(ars, group_mode));
  }
  TF_RET_CHECK(ars->scatter_dimension() >= 0);
  TF_RET_CHECK(ars->operand_count() >= 1);
  if (ars->operand_count() > 1) {
    TF_RET_CHECK(ars->shape().IsTuple() &&
                 ars->operand_count() == ars->shape().tuple_shapes().size());
  }

  for (int64_t i = 0; i < ars->operand_count(); ++i) {
    TF_RET_CHECK(
        ars->operand(i)->shape().IsArray() &&
        ars->scatter_dimension() <
            static_cast<int64_t>(ars->operand(i)->shape().dimensions().size()));

    const Shape& output_shape = (ars->operand_count() == 1)
                                    ? ars->shape()
                                    : ars->shape().tuple_shapes(i);
    TF_RET_CHECK(ars->scatter_dimension() <
                 static_cast<int64_t>(output_shape.dimensions().size()));
  }

  const Shape& output0_shape =
      (ars->operand_count() == 1) ? ars->shape() : ars->shape().tuple_shapes(0);
  int64_t shard_count =
      CeilOfRatio(ars->operand(0)->shape().dimensions(ars->scatter_dimension()),
                  output0_shape.dimensions(ars->scatter_dimension()));
  int64_t subgroup_size = GetSubgroupSize(ars, group_mode);
  // If replica and partition count is not explicitly set, it will have a
  // default value of 1, in which case the subgroup_size will be 1 as well. Skip
  // these verification checks in that case.
  TF_RET_CHECK(subgroup_size == 1 || shard_count == subgroup_size)
      << "shard_count = " << shard_count
      << ", subgroup_size = " << subgroup_size << ", " << hlo->ToString();

  std::vector<const Shape*> operand_shapes;
  for (const HloInstruction* operand : hlo->operands()) {
    operand_shapes.push_back(&operand->shape());
  }
  return CheckShape(ars,
                    ShapeInference::InferReduceScatterShape(
                        operand_shapes, ars->scatter_dimension(), shard_count));
}

absl::Status ShapeVerifier::HandleAllReduceStart(HloInstruction* hlo) {
  auto ar = Cast<HloAllReduceInstruction>(hlo);
  if (opts_.ShouldCheckReplicaGroups()) {
    ABSL_ASSIGN_OR_RETURN(CollectiveOpGroupMode group_mode,
                     GetCollectiveOpGroupMode(ar->channel_id().has_value(),
                                              ar->use_global_device_ids()));
    ABSL_RETURN_IF_ERROR(CheckReplicaGroups(ar, group_mode,
                                       /*uniform_replica_group_size=*/false));
  }
  std::vector<const Shape*> operand_shapes;
  for (const HloInstruction* operand : hlo->operands()) {
    operand_shapes.push_back(&operand->shape());
  }
  return CheckShape(hlo,
                    ShapeInference::InferAllReduceStartShape(operand_shapes));
}

absl::Status ShapeVerifier::HandleAllReduceDone(HloInstruction* hlo) {
  return CheckShape(
      hlo, ShapeInference::InferAllReduceDoneShape(hlo->operand(0)->shape()));
}

absl::Status ShapeVerifier::HandleAllToAll(HloInstruction* hlo) {
  auto* all_to_all = Cast<HloAllToAllInstruction>(hlo);
  ABSL_ASSIGN_OR_RETURN(CollectiveOpGroupMode group_mode,
                   GetCollectiveOpGroupMode(
                       all_to_all->channel_id().has_value(), std::nullopt));

  if (opts_.ShouldCheckReplicaGroups()) {
    ABSL_RETURN_IF_ERROR(CheckReplicaGroups(hlo, group_mode));
  }
  TF_RET_CHECK(all_to_all != nullptr);
  const int64_t split_count = GetSubgroupSize(all_to_all, group_mode);
  if (all_to_all->split_dimension()) {
    TF_RET_CHECK(hlo->operand_count() == 1);
    return CheckShape(
        hlo, ShapeInference::InferAllToAllShape(
                 hlo->operand(0)->shape(), *all_to_all->split_dimension(),
                 *all_to_all->split_dimension(), split_count));
  }
  TF_RET_CHECK(hlo->operand_count() == split_count);
  // InferAllToAllTupleShape compares operand layouts, so strip them if layouts
  // haven't been assigned.
  const bool compare_layouts =
      opts_.layout_sensitive || all_to_all->constrain_layout();
  std::vector<Shape> operand_shapes_storage;
  operand_shapes_storage.reserve(hlo->operand_count());
  std::vector<const Shape*> operand_shapes;
  operand_shapes.reserve(hlo->operand_count());
  for (const HloInstruction* operand : hlo->operands()) {
    if (compare_layouts) {
      operand_shapes.push_back(&operand->shape());
    } else {
      operand_shapes_storage.push_back(operand->shape());
      LayoutUtil::ClearLayout(&operand_shapes_storage.back());
      operand_shapes.push_back(&operand_shapes_storage.back());
    }
  }
  return CheckShape(hlo,
                    ShapeInference::InferAllToAllTupleShape(operand_shapes));
}

absl::Status ShapeVerifier::HandleRaggedAllToAll(HloInstruction* hlo) {
  auto* all_to_all = Cast<HloRaggedAllToAllInstruction>(hlo);
  if (opts_.ShouldCheckReplicaGroups()) {
    ABSL_ASSIGN_OR_RETURN(CollectiveOpGroupMode group_mode,
                     GetCollectiveOpGroupMode(
                         all_to_all->channel_id().has_value(), std::nullopt));

    ABSL_RETURN_IF_ERROR(CheckReplicaGroups(hlo, group_mode));
  }

  const int64_t kNumRaggedOperands = 6;
  TF_RET_CHECK(all_to_all != nullptr);
  TF_RET_CHECK(hlo->operand_count() == kNumRaggedOperands);
  std::vector<const Shape*> operand_shapes;
  for (const HloInstruction* operand : hlo->operands()) {
    operand_shapes.push_back(&operand->shape());
  }

  // Check that *_offsets/*_sizes operands all have the same shape and
  // are rank 1 or rank 2.
  const int64_t kOffsetsSizesOperandsStart = 2;
  for (int64_t i = kOffsetsSizesOperandsStart + 1; i < kNumRaggedOperands;
       ++i) {
    if (operand_shapes[i - 1]->dimensions().size() != 1 &&
        operand_shapes[i - 1]->dimensions().size() != 2) {
      return Internal("RaggedAllToAll operand %d must be rank 1 or 2: %s",
                      i - 1, hlo->ToString());
    }
    if (!Shape::Equal().IgnoreMemorySpaceInLayout()(*operand_shapes[i - 1],
                                                    *operand_shapes[i])) {
      return Internal(
          "RaggedAllToAll operands have different shapes (%d, %d): %s", i - 1,
          i, hlo->ToString());
    }
  }

  return CheckShape(hlo,
                    ShapeInference::InferRaggedAllToAllShape(operand_shapes));
}

absl::Status ShapeVerifier::HandlePartitionId(HloInstruction* hlo) {
  return CheckShape(hlo, ShapeUtil::MakeShape(U32, {}));
}

absl::Status ShapeVerifier::HandleReplicaId(HloInstruction* hlo) {
  return CheckShape(hlo, ShapeUtil::MakeShape(U32, {}));
}

namespace {

absl::Status CheckBufferOffset(const Shape& buffer_shape,
                               const Shape& buffer_offset_shape) {
  if (!buffer_offset_shape.IsTuple()) {
    return Internal("Buffer offset is not tuple.");
  }
  bool all_is_array =
      absl::c_all_of(buffer_offset_shape.tuple_shapes(),
                     [](const Shape& shape) { return shape.IsArray(); });
  bool all_is_tuple =
      absl::c_all_of(buffer_offset_shape.tuple_shapes(),
                     [](const Shape& shape) { return shape.IsTuple(); });
  if (!all_is_array && !all_is_tuple) {
    return Internal(
        "Buffer offset should either be a tuple of arrays or "
        " a tuple of tuples.");
  }

  if (all_is_tuple) {
    if (absl::c_any_of(buffer_offset_shape.tuple_shapes(),
                       [&buffer_shape](const Shape& shape) {
                         return ShapeUtil::TupleElementCount(shape) !=
                                buffer_shape.dimensions().size();
                       })) {
      return Internal(
          "Buffer offset index should have the same number of "
          "elements as the buffer's rank.");
    }
  } else {
    if (buffer_offset_shape.tuple_shapes().size() !=
        buffer_shape.dimensions().size()) {
      return Internal(
          "Buffer offset index should have the same number of "
          "elements as the buffer's rank.");
    }
  }
  return absl::OkStatus();
}

absl::Status CheckInplaceCollectivePermute(
    HloCollectivePermuteInstruction* collective_permute) {
  if (!collective_permute->inplace()) {
    return absl::OkStatus();
  }
  // TODO support grouped partial collective permute
  if (collective_permute->operand_count() != 4) {
    return Internal("Unexpected number of operands: %d.",
                    collective_permute->operand_count());
  }

  const Shape& input_buffer_shape = collective_permute->operand(0)->shape();
  const Shape& output_buffer_shape = collective_permute->operand(1)->shape();
  const Shape& input_offset_shape = collective_permute->operand(2)->shape();
  const Shape& output_offset_shape = collective_permute->operand(3)->shape();

  if (input_buffer_shape.IsArray() && output_buffer_shape.IsArray()) {
    ABSL_RETURN_IF_ERROR(CheckBufferOffset(input_buffer_shape, input_offset_shape));
    ABSL_RETURN_IF_ERROR(
        CheckBufferOffset(output_buffer_shape, output_offset_shape));
  } else if (input_buffer_shape.IsTuple() && output_buffer_shape.IsTuple()) {
    if (ShapeUtil::TupleElementCount(input_buffer_shape) !=
        ShapeUtil::TupleElementCount(output_buffer_shape)) {
      return Internal("Unmatching input buffers and output buffers.");
    }
    if (!input_offset_shape.IsTuple() ||
        ShapeUtil::TupleElementCount(input_offset_shape) !=
            ShapeUtil::TupleElementCount(input_buffer_shape)) {
      return Internal("Unmatching input buffers and input offset.");
    }

    for (int i = 0; i < input_buffer_shape.tuple_shapes().size(); ++i) {
      ABSL_RETURN_IF_ERROR(CheckBufferOffset(input_buffer_shape.tuple_shapes(i),
                                        input_offset_shape.tuple_shapes(i)));
    }
    if (!output_offset_shape.IsTuple() ||
        ShapeUtil::TupleElementCount(output_offset_shape) !=
            ShapeUtil::TupleElementCount(output_buffer_shape)) {
      return Internal("Unmatching output buffers and output offset.");
    }
    for (int i = 0; i < output_buffer_shape.tuple_shapes().size(); ++i) {
      ABSL_RETURN_IF_ERROR(CheckBufferOffset(output_buffer_shape.tuple_shapes(i),
                                        output_offset_shape.tuple_shapes(i)));
    }
  } else {
    return Internal("Unmatching input buffers and output buffers.");
  }
  return absl::OkStatus();
}

absl::Status CheckDuplicatedSourceOrTarget(
    HloCollectivePermuteInstruction* collective_permute) {
  ABSL_ASSIGN_OR_RETURN(CollectiveOpGroupMode group_mode,
                   GetCollectiveOpGroupMode(collective_permute));

  // A source or target cannot appear twice in the collective-permute's
  // source-target pairs. Also, based on the group formation mode, check if the
  // source and target IDs are within expected range.

  // Note: for collective-permute, only COLLECTIVE_OP_GROUP_MODE_FLATTENED_ID
  // and kCrossPartition modes are valid.
  const HloModuleConfig& config = collective_permute->GetModule()->config();
  int64_t allowed_seen_count = 1;
  if (collective_permute->inplace()) {
    if (collective_permute->operand(0)->shape().IsArray()) {
      allowed_seen_count =
          collective_permute->operand(2)->shape().tuple_shapes().size();
    } else {
      allowed_seen_count = collective_permute->operand(2)
                               ->shape()
                               .tuple_shapes(0)
                               .tuple_shapes()
                               .size();
    }
  }

  int64_t limit =
      group_mode ==
              CollectiveOpGroupMode::COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA
          ? config.replica_count()
          : config.num_partitions();
  if (limit == 1) {
    // The limit is set in the module config, however if it is
    // missing (i.e. set to 1) then calculate it manually.
    for (const auto& p : collective_permute->source_target_pairs()) {
      limit = std::max(limit, p.first + 1);
      limit = std::max(limit, p.second + 1);
    }
  }
  std::vector<int64_t> seen_source_counts(limit, 0);
  std::vector<int64_t> seen_target_counts(limit, 0);

  for (const auto& p : collective_permute->source_target_pairs()) {
    TF_RET_CHECK(p.first >= 0)
        << "Source " << p.first
        << " in the instruction's source-target pair must be >= 0 : "
        << collective_permute->ToString();

    TF_RET_CHECK(p.first < limit)
        << "Source " << p.first
        << " in the instruction's source-target pair must be < " << limit
        << " : " << collective_permute->ToString();

    if (seen_source_counts[p.first] == allowed_seen_count) {
      if (allowed_seen_count == 1) {
        return Internal(
            "Source %d appears more than once in instruction's source-target "
            "pairs: %s",
            p.first, collective_permute->ToString());
      }
      return Internal(
          "Source %d appears more than %d times in instruction's "
          "source-target "
          "pairs: %s",
          p.first, allowed_seen_count, collective_permute->ToString());
    }
    ++seen_source_counts[p.first];

    TF_RET_CHECK(p.second >= 0)
        << "Target " << p.second
        << " in the instruction's source-target pair must be >= 0 : "
        << collective_permute->ToString();
    TF_RET_CHECK(p.second < limit)
        << "Target " << p.second
        << " in the instruction's source-target pair must be < " << limit
        << " : " << collective_permute->ToString();

    if (seen_target_counts[p.second] == allowed_seen_count) {
      if (allowed_seen_count == 1) {
        return Internal(
            "Target %d appears more than once in instruction's source-target "
            "pairs: %s",
            p.second, collective_permute->ToString());
      }
      return Internal(
          "Target %d appears more than %d times in instruction's "
          "source-target "
          "pairs: %s",
          p.second, allowed_seen_count, collective_permute->ToString());
    }
    ++seen_target_counts[p.second];
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status ShapeVerifier::HandleCollectiveBroadcast(HloInstruction* hlo) {
  std::vector<const Shape*> operand_shapes;
  for (const HloInstruction* operand : hlo->operands()) {
    operand_shapes.push_back(&operand->shape());
  }
  return CheckShape(
      hlo, ShapeInference::InferCollectiveBroadcastShape(operand_shapes));
}

absl::Status ShapeVerifier::HandleCollectiveReduce(HloInstruction* hlo) {
  auto* cr = Cast<HloCollectiveReduceInstruction>(hlo);
  if (opts_.ShouldCheckReplicaGroups()) {
    ABSL_ASSIGN_OR_RETURN(CollectiveOpGroupMode group_mode,
                     GetCollectiveOpGroupMode(cr->channel_id().has_value(),
                                              cr->use_global_device_ids()));
    ABSL_RETURN_IF_ERROR(CheckReplicaGroups(cr, group_mode,
                                       /*uniform_replica_group_size=*/false));
  }
  std::vector<const Shape*> operand_shapes;
  for (const HloInstruction* operand : hlo->operands()) {
    operand_shapes.push_back(&operand->shape());
  }
  return CheckShape(hlo, ShapeInference::InferCollectiveReduceShape(
                             operand_shapes, cr->has_dynamic_root()));
}

absl::Status ShapeVerifier::HandleCollectivePermute(HloInstruction* hlo) {
  HloCollectivePermuteInstruction* collective_permute =
      Cast<HloCollectivePermuteInstruction>(hlo);
  ABSL_RETURN_IF_ERROR(CheckInplaceCollectivePermute(collective_permute));
  ABSL_RETURN_IF_ERROR(CheckDuplicatedSourceOrTarget(collective_permute));
  std::vector<const Shape*> operand_shapes;
  absl::c_transform(
      collective_permute->operands(), std::back_inserter(operand_shapes),
      [](const HloInstruction* operand) { return &(operand->shape()); });
  return CheckShape(hlo, ShapeInference::InferCollectivePermuteShape(
                             operand_shapes, collective_permute->inplace()));
}

absl::Status ShapeVerifier::HandleCollectivePermuteStart(HloInstruction* hlo) {
  HloCollectivePermuteInstruction* collective_permute_start =
      Cast<HloCollectivePermuteInstruction>(hlo);

  ABSL_RETURN_IF_ERROR(CheckInplaceCollectivePermute(collective_permute_start));
  ABSL_RETURN_IF_ERROR(CheckDuplicatedSourceOrTarget(collective_permute_start));
  std::vector<const Shape*> operand_shapes;
  absl::c_transform(
      collective_permute_start->operands(), std::back_inserter(operand_shapes),
      [](const HloInstruction* operand) { return &(operand->shape()); });
  std::vector<Shape> context_shapes;
  if (collective_permute_start->shape().IsTuple() &&
      collective_permute_start->shape().tuple_shapes().size() > 2) {
    context_shapes = std::vector<Shape>(
        collective_permute_start->shape().tuple_shapes().begin() + 2,
        collective_permute_start->shape().tuple_shapes().end());
  }
  return CheckShape(
      collective_permute_start,
      ShapeInference::InferCollectivePermuteStartShape(
          operand_shapes, context_shapes, collective_permute_start->inplace()));
}

absl::Status ShapeVerifier::HandleCollectivePermuteDone(HloInstruction* hlo) {
  return CheckShape(hlo, ShapeInference::InferCollectivePermuteDoneShape(
                             hlo->operand(0)->shape()));
}

absl::Status ShapeVerifier::HandleReducePrecision(
    HloInstruction* reduce_precision) {
  return CheckShape(reduce_precision, ShapeInference::InferReducePrecisionShape(
                                          reduce_precision->operand(0)->shape(),
                                          reduce_precision->exponent_bits(),
                                          reduce_precision->mantissa_bits()));
}

absl::Status ShapeVerifier::CheckIsTokenOperand(
    const HloInstruction* instruction, int64_t operand_no) {
  const HloInstruction* token = instruction->operand(operand_no);
  if (!ShapeUtil::Equal(token->shape(), ShapeUtil::MakeTokenShape())) {
    return Internal(
        "Expected operand %d to be token-shaped, actual shape is "
        "%s:\n%s",
        operand_no, StringifyShape(token->shape()), instruction->ToString());
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::CheckOperandAndParameter(
    const HloInstruction* instruction, int64_t operand_number,
    const HloComputation* computation, int64_t parameter_number) {
  const HloInstruction* operand = instruction->operand(operand_number);
  const HloInstruction* parameter =
      computation->parameter_instruction(parameter_number);
  if (!ShapesSame(operand->shape(), parameter->shape())) {
    return Internal("Operand %s shape does not match parameter's %s in %s",
                    operand->ToString(), parameter->ToString(),
                    instruction->ToString());
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleInfeed(HloInstruction* instruction) {
  HloInfeedInstruction* infeed = Cast<HloInfeedInstruction>(instruction);
  ABSL_RETURN_IF_ERROR(CheckIsTokenOperand(instruction, 0));

  // The output of infeed is a tuple containing the data value and a token.
  return CheckShape(infeed,
                    ShapeUtil::MakeTupleShape(
                        {infeed->infeed_shape(), ShapeUtil::MakeTokenShape()}),
                    /*only_compare_minor_to_major_in_layout=*/true);
}

absl::Status ShapeVerifier::HandleOutfeed(HloInstruction* instruction) {
  HloOutfeedInstruction* outfeed = Cast<HloOutfeedInstruction>(instruction);
  ABSL_RETURN_IF_ERROR(CheckIsTokenOperand(instruction, 1));

  // Outfeed has a separate shape field for the value which is outfed to the
  // host. The shape of the instruction itself is always a token.
  if (!ShapesSame(outfeed->outfeed_shape(), outfeed->operand(0)->shape())) {
    return Internal(
        "Expected outfeed shape to be equal to operand's shape %s, "
        "actual shape is %s:\n%s",
        StringifyShape(outfeed->operand(0)->shape()),
        StringifyShape(outfeed->outfeed_shape()), outfeed->ToString());
  }
  return CheckShape(outfeed, ShapeUtil::MakeTokenShape());
}

bool ShapeVerifier::HasCompatibleElementTypes(const Shape& shape_0,
                                              const Shape& shape_1,
                                              const Shape& result_shape) {
  return ShapeUtil::SameElementType(shape_0, shape_1) &&
         (ShapeUtil::SameElementType(shape_0, result_shape) ||
          (opts_.allow_mixed_precision &&
           ShapeUtil::SameElementTypeIgnoringFpPrecision(shape_0,
                                                         result_shape)));
}

absl::Status ShapeVerifier::HandleRng(HloInstruction* instruction) {
  ABSL_RETURN_IF_ERROR(CheckOperandCount(instruction, 2));

  const Shape& shape_0 = instruction->operand(0)->shape();
  const Shape& shape_1 = instruction->operand(1)->shape();
  if (!ShapeUtil::IsScalar(shape_0) || !ShapeUtil::IsScalar(shape_1)) {
    return Internal(
        "Expected scalar types for the two operands of Rng instruction: %s",
        instruction->ToString());
  }

  if (!HasCompatibleElementTypes(shape_0, shape_1, instruction->shape())) {
    return Internal(
        "Expected compatible element types for the result and the two operands"
        " of Rng instruction: %s",
        instruction->ToString());
  }

  PrimitiveType element_type = shape_0.element_type();
  switch (instruction->random_distribution()) {
    case RNG_UNIFORM:
      if (!primitive_util::IsFloatingPointType(element_type) &&
          !primitive_util::IsIntegralType(element_type) &&
          element_type != PRED) {
        return Internal(
            "Element type not supported."
            " Expected element to be of floating point type, integral type or"
            " predicate type for RngUniform: %s",
            instruction->ToString());
      }
      break;

    case RNG_NORMAL:
      if (!primitive_util::IsFloatingPointType(element_type)) {
        return Internal(
            "Element type not supported."
            " Expected element to be FloatingPointType for RngNormal: %s",
            instruction->ToString());
      }
      break;
    default:
      return Internal(
          "Invalid Rng distribution %s",
          RandomDistribution_Name(instruction->random_distribution()));
  }

  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleRngBitGenerator(HloInstruction* hlo) {
  if (!hlo->shape().IsTuple()) {
    return absl::OkStatus();
  }
  if (hlo->shape().IsTuple() && hlo->shape().tuple_shapes().size() != 2) {
    return Internal(
        "Expected tuple shape with 2 elements for RngBitGenerator. Got: %s",
        hlo->shape().ToString(true));
  }
  if (!ShapeUtil::Compatible(hlo->operand(0)->shape(),
                             hlo->shape().tuple_shapes(0))) {
    return Internal(
        "Expected state shape to match between input and output for "
        "RngBitGenerator. Got %s vs. %s",
        hlo->operand(0)->shape().ToString(true),
        hlo->shape().tuple_shapes(0).ToString());
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleRngGetAndUpdateState(
    HloInstruction* instruction) {
  ABSL_RETURN_IF_ERROR(CheckOperandCount(instruction, 0));
  const Shape& result_shape = instruction->shape();
  const Shape expected_shape = ShapeUtil::MakeShape(U64, {2});
  if (!ShapeUtil::Compatible(result_shape, expected_shape)) {
    return Internal(
        "Invalid RngGetAndUpdateState, expect result to have shape %s, got %s ",
        StringifyShape(expected_shape), StringifyShape(result_shape));
  }

  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleReverse(HloInstruction* reverse) {
  return CheckShape(
      reverse, ShapeInference::InferReverseShape(reverse->operand(0)->shape(),
                                                 reverse->dimensions()));
}

absl::Status ShapeVerifier::HandleShuffle(HloInstruction* shuffle) {
  HloShuffleInstruction* shuffle_instr = Cast<HloShuffleInstruction>(shuffle);
  return CheckShape(
      shuffle, ShapeInference::InferShuffleShape(
                   shuffle_instr->operand(0)->shape(),
                   shuffle_instr->dimensions(), shuffle_instr->shuffle_mode()));
}

absl::Status ShapeVerifier::HandleTopK(HloInstruction* hlo) {
  return CheckShape(
      hlo, ShapeInference::InferTopKShape(hlo->operand(0)->shape(),
                                          Cast<HloTopKInstruction>(hlo)->k()));
}

absl::Status ShapeVerifier::HandleSort(HloInstruction* hlo) {
  HloSortInstruction* sort = Cast<HloSortInstruction>(hlo);
  if (sort->operand_count() < 1) {
    return Internal("Expected at least 1 operand for %s instruction: %s",
                    HloOpcodeString(sort->opcode()), sort->ToString());
  }
  HloComputation* compare = sort->to_apply();

  // Check that the 'compare' computation returns a PRED.
  Shape compare_shape = compare->root_instruction()->shape();
  if (!ShapeUtil::Compatible(compare_shape, ShapeUtil::MakeShape(PRED, {}))) {
    return Internal(
        "The Sort compare computation shape does not lead to a scalar "
        "predicate shape: %s",
        StringifyShape(compare_shape));
  }

  // Check that the number of parameters of the 'compare' computation is
  // correct.
  ABSL_RETURN_IF_ERROR(
      CheckParameterCount(sort, compare, sort->operand_count() * 2));

  // Verify that the operands of the compare computation have the correct scalar
  // shapes.
  for (int64_t parameter_idx = 0; parameter_idx < compare->num_parameters();
       ++parameter_idx) {
    int64_t operand_idx = parameter_idx / 2;
    Shape expected_scalar_shape = ShapeUtil::MakeShape(
        sort->operand(operand_idx)->shape().element_type(), {});
    Shape actual_parameter_shape =
        compare->parameter_instruction(parameter_idx)->shape();
    if (!ShapeUtil::CompatibleIgnoringFpPrecision(expected_scalar_shape,
                                                  actual_parameter_shape)) {
      return Internal(
          "Expected the %lld-th parameter of the compare computation of sort "
          "to have shape %s, but got %s",
          parameter_idx, StringifyShape(expected_scalar_shape),
          StringifyShape(actual_parameter_shape));
    }
  }

  // Verify that all operand shapes have the same dimensions.
  for (int64_t operand = 1; operand < sort->operand_count(); ++operand) {
    if (!ShapeUtil::SameDimensions(sort->operand(0)->shape(),
                                   sort->operand(operand)->shape())) {
      return Internal(
          "Expected sort to have to have the same dimensions for all operands. "
          "First operand shape is: %s\n, shape (operand index %lld) is: %s",
          StringifyShape(sort->operand(0)->shape()), operand,
          StringifyShape(sort->operand(operand)->shape()));
    }
  }

  // Verify the sort_dimension.
  const int64_t rank = sort->operand(0)->shape().dimensions().size();
  if (sort->sort_dimension() < 0 || sort->sort_dimension() >= rank) {
    return Internal(
        "Expected the sort_dimension %d of sort to be non-negative and smaller "
        "than the rank %d of the operand(s).",
        sort->sort_dimension(), rank);
  }

  return CheckVariadicShape(sort);
}

absl::Status ShapeVerifier::HandleConstant(HloInstruction* constant) {
  if (!Cast<HloConstantInstruction>(constant)->HasLiteral()) {
    return Internal("Constant is required to have a valid literal: %s",
                    constant->ToString());
  }
  return CheckShape(constant, constant->literal().shape(),
                    /*only_compare_minor_to_major_in_layout=*/true);
}

absl::Status ShapeVerifier::HandleIota(HloInstruction* hlo) {
  auto* iota = Cast<HloIotaInstruction>(hlo);
  if (!iota->shape().IsArray()) {
    return Internal("Iota does not support non-array result.");
  }
  const int64_t rank = iota->shape().dimensions().size();
  if (rank == 0) {
    return Internal("Iota does not support scalars.");
  }
  int64_t iota_dimension = iota->iota_dimension();
  if (iota_dimension >= rank || iota_dimension < 0) {
    return Internal(
        "The iota dimension cannot go beyond the operation rank or be "
        "negative.");
  }

  PrimitiveType primitive_type = iota->shape().element_type();
  if (!primitive_util::IsIntegralType(primitive_type) &&
      !primitive_util::IsFloatingPointType(primitive_type) &&
      !primitive_util::IsComplexType(primitive_type)) {
    return InvalidArgument(
        "Only support iota of integral, floating point or complex primitive "
        "types, got %s",
        PrimitiveType_Name(primitive_type));
  }

  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleGetTupleElement(
    HloInstruction* get_tuple_element) {
  return CheckShape(get_tuple_element,
                    ShapeInference::InferGetTupleElementShape(
                        get_tuple_element->operand(0)->shape(),
                        get_tuple_element->tuple_index()));
}

namespace {
// Checks that each operand of `instruction` has the same element type as its
// corresponding `to_apply` parameter (used by reduce, map, reduce_window, and
// scatter). `skip_operand_index` skips an operand with no `to_apply` parameter,
// such as `scatter_indices` in scatter.
absl::Status SameElementTypesForOperandsAndToApplyParameters(
    const HloInstruction& instruction, int64_t num_operands_to_check,
    std::optional<int64_t> skip_operand_index = std::nullopt) {
  const ProgramShape& to_apply = instruction.to_apply()->ComputeProgramShape();
  int64_t parameter_idx = 0;
  for (int64_t i = 0; i < num_operands_to_check; ++i) {
    if (i == skip_operand_index) {
      continue;
    }
    const Shape& parameter_shape = to_apply.parameters(parameter_idx++);
    const Shape& operand_shape = instruction.operands()[i]->shape();
    if (!ShapeUtil::SameElementType(parameter_shape, operand_shape)) {
      return InvalidArgument(
          "Shape mismatch between to_apply computation"
          " parameter and operand %d in %s.",
          i, instruction.ToString().c_str());
    }
  }
  return absl::OkStatus();
}
}  // namespace

absl::Status ShapeVerifier::HandleReduce(HloInstruction* reduce) {
  if (reduce->operand_count() % 2 != 0) {
    return Internal(
        "Expected an even number of operands for %s instruction: %s",
        HloOpcodeString(reduce->opcode()), reduce->ToString());
  }

  std::vector<const Shape*> operand_shapes;
  for (const HloInstruction* operand : reduce->operands()) {
    operand_shapes.push_back(&operand->shape());
  }
  ABSL_RETURN_IF_ERROR(
      CheckShape(reduce, ShapeInference::InferReduceShape(
                             operand_shapes, reduce->dimensions(),
                             reduce->to_apply()->ComputeProgramShape())));

  return opts_.allow_mixed_precision
             ? absl::OkStatus()
             : SameElementTypesForOperandsAndToApplyParameters(
                   *reduce, reduce->operand_count());
}

namespace {
absl::Span<const Shape> GetTupleShapesOrSelf(const Shape* shape) {
  if (!shape->IsTuple()) {
    return {shape, 1};
  }
  return shape->tuple_shapes();
}

std::vector<Shape> GetInstructionShapes(
    const HloInstruction::InstructionVector& instructions) {
  std::vector<Shape> shapes;
  shapes.reserve(instructions.size());
  for (const HloInstruction* instruction : instructions) {
    shapes.push_back(instruction->shape());
  }
  return shapes;
}

absl::Status CheckScanOperandAndResultCounts(int64_t num_operands,
                                             int64_t num_parameters,
                                             int64_t num_roots,
                                             int64_t num_results,
                                             int64_t num_carries) {
  if (num_operands < num_carries) {
    return Internal("Scan instruction has %d carries, but only %d operands.",
                    num_carries, num_operands);
  }
  if (num_results < num_carries) {
    return Internal("Scan instruction has %d carries, but only %d results.",
                    num_carries, num_results);
  }
  if (num_operands == num_carries && num_results == num_carries) {
    return Internal("Scan instruction has no inputs or outputs.");
  }
  if (num_operands != num_parameters) {
    return Internal(
        "Scan instruction has %d operands, but the to_apply computation has %d "
        "parameters.",
        num_operands, num_parameters);
  }
  if (num_roots != num_results) {
    return Internal(
        "Scan instruction has %d results, but the to_apply computation has %d "
        "results.",
        num_results, num_roots);
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status ShapeVerifier::HandleScan(HloInstruction* scan) {
  if (scan->dimensions().size() != 1) {
    return Internal("Scan instruction has %d dimensions, expected exactly one.",
                    scan->dimensions().size());
  }

  auto scan_instr = Cast<HloScanInstruction>(scan);

  // In layout-sensitive verification, only associative scans are legal:
  // non-associative scans must be expanded into while loops by ScanExpander
  // before any layout-sensitive pass runs. If we encounter one here, that
  // means the expander was skipped or runs in the wrong order -- bail out
  // loudly rather than silently ignoring layouts on its to_apply parameters.
  if (opts_.layout_sensitive &&
      scan_instr->is_associative() != TRI_STATE_TRUE) {
    return Internal(
        "Non-associative scan reached layout-sensitive HloVerifier; it should "
        "have been expanded to a while loop by ScanExpander: %s",
        scan->ToString());
  }

  std::vector<Shape> operand_shapes = GetInstructionShapes(scan->operands());
  std::vector<Shape> parameter_shapes =
      GetInstructionShapes(scan->to_apply()->parameter_instructions());
  absl::Span<const Shape> root_shapes =
      GetTupleShapesOrSelf(&scan->to_apply()->root_instruction()->shape());
  absl::Span<const Shape> result_shapes = GetTupleShapesOrSelf(&scan->shape());

  int64_t num_carries = scan_instr->num_carries();

  ABSL_RETURN_IF_ERROR(CheckScanOperandAndResultCounts(
      operand_shapes.size(), parameter_shapes.size(), root_shapes.size(),
      result_shapes.size(), num_carries));

  int64_t scan_dim = scan_instr->scan_dimension();
  if (scan_dim < 0) {
    return Internal("Scan dimension %d should be non-negative", scan_dim);
  }
  ABSL_ASSIGN_OR_RETURN(int64_t scan_dim_size, scan_instr->GetScanDimSize());

  int64_t num_inputs = operand_shapes.size() - num_carries;
  int64_t num_outputs = result_shapes.size() - num_carries;

  // shapes_match always ignores layouts: associative scans are lowered
  // directly by an emitter, so the to_apply computation is never materialized
  // and its parameter layouts are independent of the operand array layouts
  // (which are freely assigned by layout assignment). The layout-sensitive
  // guard above ensures non-associative scans never reach this point.
  //
  // When mixed precision is allowed, it also ignores FP precision: during BF16
  // propagation the scan I/O and the body parameter/root shapes can
  // transiently disagree on element type (e.g. body root pinned at F32 while
  // the scan output has been lowered to BF16). ResolveInconsistentScans
  // reconciles these mismatches before the final, strict verifier pass. BF16
  // conversion folding can also leave a BF16 init feeding an F32 carry. This
  // mirrors HandleReduce / HandleReduceWindow / HandleMap.
  //
  // ShapesSame applies its predicate only when the verifier is layout
  // sensitive. Otherwise it uses ShapeUtil::Compatible, which also compares
  // element types, so the layout insensitive mixed precision case calls
  // ShapeUtil::CompatibleIgnoringFpPrecision directly.
  auto shapes_match = [&](const Shape& a, const Shape& b) {
    if (!opts_.layout_sensitive && opts_.allow_mixed_precision) {
      return ShapeUtil::CompatibleIgnoringFpPrecision(a, b);
    }
    auto shape_equal = Shape::Equal().IgnoreLayout();
    if (opts_.allow_mixed_precision) {
      shape_equal.IgnoreFpPrecision();
    }
    return ShapesSame(a, b, shape_equal);
  };

  // Check shapes of operands vs to_apply parameters.
  for (int64_t i = 0; i < operand_shapes.size(); ++i) {
    const Shape& input_shape = operand_shapes[i];
    const Shape& param_shape = parameter_shapes[i];
    Shape expected_param_shape = input_shape;
    if (i < num_inputs) {
      if (scan_dim >= input_shape.dimensions().size()) {
        return Internal("Scan dimension %d out of bounds for operand %d",
                        scan_dim, i);
      }
      if (input_shape.dimensions(scan_dim) != scan_dim_size) {
        return Internal("Scan dimension %d has size %d, expected %d", scan_dim,
                        input_shape.dimensions(scan_dim), scan_dim_size);
      }
      expected_param_shape.DeleteDimension(scan_dim);
    }
    if (!shapes_match(param_shape, expected_param_shape)) {
      return Internal(
          "Shapes of operand %d and to_apply computation parameter are "
          "inconsistent",
          i);
    }
  }

  // Check carry shapes of to_apply parameters vs root.
  // Layouts (and, under allow_mixed_precision, FP precision) are ignored for
  // the same reasons as above.
  for (int64_t i = 0; i < num_carries; ++i) {
    const Shape& param_shape = parameter_shapes[i + num_inputs];
    const Shape& root_shape = root_shapes[i + num_outputs];
    if (!shapes_match(param_shape, root_shape)) {
      return Internal(
          "Shapes of parameter %d and root in to_apply computation are "
          "inconsistent",
          i);
    }
  }

  // Check shapes of results vs to_apply root. Use shapes_match as above so
  // allow_mixed_precision lets the body root and the scan result transiently
  // disagree on FP precision during propagation.
  for (int64_t i = 0; i < root_shapes.size(); ++i) {
    const Shape& root_shape = root_shapes[i];
    const Shape& result_shape = result_shapes[i];
    Shape expected_root_shape = result_shape;
    if (i < num_outputs) {
      if (scan_dim >= result_shape.dimensions().size()) {
        return Internal("Scan dimension %d out of bounds for result %d",
                        scan_dim, i);
      }
      if (result_shape.dimensions(scan_dim) != scan_dim_size) {
        return Internal("Scan dimension %d has size %d, expected %d", scan_dim,
                        result_shape.dimensions(scan_dim), scan_dim_size);
      }
      expected_root_shape.DeleteDimension(scan_dim);
    }
    if (!shapes_match(root_shape, expected_root_shape)) {
      return Internal(
          "Shapes of result %d and to_apply computation root are "
          "inconsistent",
          i);
    }
  }

  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleBitcast(HloInstruction* bitcast) {
  const Shape& output_shape = bitcast->shape();
  const Shape& operand_shape = bitcast->operand(0)->shape();
  if (opts_.layout_sensitive &&
      opts_.shape_size(output_shape) != opts_.shape_size(operand_shape)) {
    // Allow bitcast that has the same data size but different trailing
    // paddings.
    if (!opts_.allow_bitcast_to_have_different_size ||
        !(output_shape.is_static() && operand_shape.is_static() &&
          (ShapeUtil::ArrayDataSize(output_shape) ==
           ShapeUtil::ArrayDataSize(operand_shape)))) {
      return Internal(
          "%s: Bitcast cannot have different shape sizes of output (%d) and "
          "operand "
          "(%d) (%s) (%s)",
          bitcast->ToString(), opts_.shape_size(output_shape),
          opts_.shape_size(operand_shape), output_shape.ToString(true),
          operand_shape.ToString(true));
    }
  }

  bool memory_space_is_compatible = [&]() {
    if (!opts_.layout_sensitive) {
      return true;
    }
    if (!operand_shape.has_layout() || !output_shape.has_layout()) {
      return true;
    }
    auto is_constant = [](const HloInstruction* instruction) {
      const HloInstruction* inst = instruction;
      while (inst->opcode() == HloOpcode::kCopy) {
        inst = inst->operand(0);
      }
      return inst->opcode() == HloOpcode::kConstant;
    };
    if (is_constant(bitcast->operand(0))) {
      return true;
    }
    bool operand_has_host_memory_space =
        operand_shape.layout().memory_space() == Layout::kHostMemorySpace;
    bool output_has_host_memory_space =
        output_shape.layout().memory_space() == Layout::kHostMemorySpace;
    return operand_has_host_memory_space == output_has_host_memory_space;
  }();

  if (!memory_space_is_compatible) {
    return Internal(
        "%s: Bitcast cannot have different memory spaces of output (%d) and "
        "operand "
        "(%d) (%s) (%s)",
        bitcast->ToString(), output_shape.layout().memory_space(),
        operand_shape.layout().memory_space(), output_shape.ToString(true),
        operand_shape.ToString(true));
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleBroadcast(HloInstruction* broadcast) {
  // HLO broadcast has no exact analog at the client level so there is no
  // ShapeInference method. Check the output shape explicitly.
  const Shape& operand_shape = broadcast->operand(0)->shape();
  // Check for mixed precision.
  TF_RET_CHECK(SameElementType(broadcast->shape(), operand_shape))
      << broadcast->ToString();
  TF_RET_CHECK(operand_shape.dimensions().size() ==
               broadcast->dimensions().size())
      << broadcast->ToString();
  for (int64_t operand_dimension = 0;
       operand_dimension < operand_shape.dimensions().size();
       ++operand_dimension) {
    int64_t output_dimension = broadcast->dimensions()[operand_dimension];
    TF_RET_CHECK(output_dimension >= 0 &&
                 output_dimension < broadcast->shape().dimensions().size() &&
                 (broadcast->shape().dimensions(output_dimension) ==
                  operand_shape.dimensions(operand_dimension)))
        << broadcast->ToString() << " operand shape " << operand_shape;
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleDynamicReshape(
    HloInstruction* dynamic_reshape) {
  // Check for mixed precision.
  const Shape& operand_shape = dynamic_reshape->operand(0)->shape();
  TF_RET_CHECK(SameElementType(dynamic_reshape->shape(), operand_shape));
  TF_RET_CHECK(ShapeUtil::ElementsIn(dynamic_reshape->shape()) ==
               ShapeUtil::ElementsIn(operand_shape));
  TF_RET_CHECK(dynamic_reshape->shape().dimensions().size() + 1 ==
               dynamic_reshape->operand_count());
  for (int64_t i = 1; i < dynamic_reshape->operand_count(); ++i) {
    TF_RET_CHECK(dynamic_reshape->operand(i)->shape().element_type() == S32);
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleReshape(HloInstruction* reshape) {
  // Check for mixed precision.
  const Shape& operand_shape = reshape->operand(0)->shape();
  TF_RET_CHECK(reshape->shape().IsArray() && operand_shape.IsArray());
  TF_RET_CHECK(SameElementType(reshape->shape(), operand_shape));
  TF_RET_CHECK(ShapeUtil::ElementsIn(reshape->shape()) ==
               ShapeUtil::ElementsIn(operand_shape));
  const int64_t inferred_dimension = reshape->inferred_dimension();
  const int64_t rank = reshape->shape().dimensions().size();
  if (inferred_dimension < -1 || inferred_dimension >= rank) {
    return InvalidArgument(
        "Expected inferred_dimension of reshape to be -1 or in [0, %d), got "
        "%d: %s",
        rank, inferred_dimension, reshape->ToString());
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleTranspose(HloInstruction* transpose) {
  return CheckShape(
      transpose, ShapeInference::InferTransposeShape(
                     transpose->operand(0)->shape(), transpose->dimensions()));
}

absl::Status ShapeVerifier::HandleParameter(HloInstruction* hlo) {
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleFusion(HloInstruction* fusion) {
  if (fusion->called_computations().size() != 1) {
    return Internal("Fusion has a non-unary number of called computations (%s)",
                    fusion->ToString().c_str());
  }
  const Shape& root_computation_shape =
      fusion->called_computations()[0]->root_instruction()->shape();
  if (!ShapesSame(fusion->shape(), root_computation_shape)) {
    return Internal(
        "Fused computation shape (%s) is not equal to the fusion shape (%s)",
        root_computation_shape.ToString(true), fusion->shape().ToString(true));
  }

  auto& fused_parameters = fusion->fused_parameters();
  if (fused_parameters.size() > fusion->operand_count()) {
    return Internal(
        "Fused parameter count (%d) is greater than the number of operands (%d)"
        " passed to the fusion instruction in: %s.",
        fused_parameters.size(), fusion->operand_count(),
        fusion->ToString().c_str());
  }
  for (HloInstruction* fused_param : fused_parameters) {
    int64_t param_no = fused_param->parameter_number();
    if (!ShapesSame(fused_param->shape(), fusion->operand(param_no)->shape())) {
      return Internal(
          "Shape mismatch between parameter number %d and its operand in "
          "%s. (%s != %s)",
          param_no, fusion->ToString().c_str(),
          fused_param->shape().ToString(true),
          fusion->operand(param_no)->shape().ToString(true));
    }
  }
  const HloFusionInstruction* casted_fusion =
      DynCast<const HloFusionInstruction>(fusion);
  for (const auto& pair : casted_fusion->output_to_operand_aliasing()) {
    TF_RET_CHECK(pair.second.first < casted_fusion->operand_count())
        << "Invalid aliasing operand index.";
    TF_RET_CHECK(ShapeUtil::IndexIsValid(
        casted_fusion->operand(pair.second.first)->shape(), pair.second.second))
        << "Invalid aliasing operand shape index.";
    TF_RET_CHECK(ShapeUtil::IndexIsValid(casted_fusion->shape(), pair.first))
        << "Invalid aliasing output shape index.";
    const Shape& output_subshape =
        ShapeUtil::GetSubshape(casted_fusion->shape(), pair.first);
    const Shape& operand_subshape = ShapeUtil::GetSubshape(
        casted_fusion->operand(pair.second.first)->shape(), pair.second.second);

    if (opts_.layout_sensitive) {
      // We may have un-reachable computations here due to passes like
      // LatencyHidingScheduler. In that case, we can relax the check.
      // TODO: b/484400311 - Remove this check once we fix the root cause.
      if (casted_fusion->parent()->IsDeadComputation() ||
          casted_fusion->IsFused()) {
        // Nested fusions can have aliasing that does not require the
        // tiling/memory space assignment to be the same in order to alias.
        TF_RET_CHECK(
            Shape::Equal().IgnoreTilesInLayout().IgnoreMemorySpaceInLayout()(
                operand_subshape, output_subshape))
            << "Different aliasing shapes: "
            << operand_subshape.ToString(/*print_layout=*/true) << " vs "
            << output_subshape.ToString(/*print_layout=*/true);
      } else {
        TF_RET_CHECK(Shape::Equal()(operand_subshape, output_subshape))
            << "Different aliasing shapes: "
            << operand_subshape.ToString(/*print_layout=*/true) << " vs "
            << output_subshape.ToString(/*print_layout=*/true);
      }
    } else {
      TF_RET_CHECK(ShapeUtil::Compatible(output_subshape, operand_subshape))
          << "Different aliasing shapes: "
          << operand_subshape.ToString(/*print_layout=*/true) << " vs "
          << output_subshape.ToString(/*print_layout=*/true);
    }
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::CheckCompositeCall(const HloInstruction* call) {
  if (!call->is_composite()) {
    return absl::OkStatus();
  }
  TF_RET_CHECK(call->has_frontend_attributes())
      << "A composite call op must have frontend attributes";
  if (std::optional<std::string> name =
          call->get_frontend_attribute("composite.name");
      !name.has_value() || name->empty()) {
    return InvalidArgument(
        "A composite call op must have frontend attributes with key "
        "composite.name whose value is non-empty");
  }
  if (std::optional<std::string> attributes =
          call->get_frontend_attribute("composite.attributes");
      attributes.has_value() && attributes->empty()) {
    return InvalidArgument(
        "A composite call op must have frontend attributes with key "
        "composite.attributes whose value is default: {} or non-empty");
  }
  if (std::optional<std::string> version_str =
          call->get_frontend_attribute("composite.version")) {
    int64_t version = 0;
    if (!absl::SimpleAtoi(*version_str, &version) || version < 0) {
      return InvalidArgument(
          "A composite call op must have frontend attributes with a "
          "composite.version whose value is a non-negative integer but got: "
          "%s",
          *version_str);
    }
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleCall(HloInstruction* call) {
  ABSL_RETURN_IF_ERROR(
      CheckParameterCount(call, call->to_apply(), call->operand_count()));
  for (int64_t i = 0; i < call->to_apply()->num_parameters(); ++i) {
    ABSL_RETURN_IF_ERROR(CheckOperandAndParameter(call, i, call->to_apply(), i));
  }
  ABSL_RETURN_IF_ERROR(CheckCompositeCall(call));
  // The shape of kCall should match the shape of the computation it calls.
  return CheckShape(call, call->to_apply()->root_instruction()->shape());
}

absl::Status ShapeVerifier::HandleCustomCall(HloInstruction* instruction) {
  const HloCustomCallInstruction* custom_call =
      DynCast<const HloCustomCallInstruction>(instruction);
  TF_RET_CHECK(custom_call != nullptr);
  if (custom_call->layout_constrained() &&
      !custom_call->IsCustomCall("LayoutConstraint") &&
      !custom_call->IsCustomCall("control_dep")) {
    // If the layout is constrained, verify all the respective shapes have
    // layouts and that the constrained operand shapes match the shapes of the
    // operands.
    TF_RET_CHECK(LayoutUtil::HasLayout(custom_call->shape()));
    TF_RET_CHECK(custom_call->operand_count() ==
                 custom_call->operand_shapes_with_layout().size());
    for (int64_t i = 0; i < custom_call->operand_count(); ++i) {
      const Shape& operand_shape_with_layout =
          custom_call->operand_shapes_with_layout()[i];
      TF_RET_CHECK(ShapeUtil::Compatible(custom_call->operand(i)->shape(),
                                         operand_shape_with_layout))
          << custom_call->operand(i)->shape().ToString(true) << " operand "
          << operand_shape_with_layout.ToString();
      TF_RET_CHECK(LayoutUtil::HasLayout(operand_shape_with_layout));
    }
  }
  bool ignore_buffer = custom_call->IsCustomCall(kPinCustomCallTarget) ||
                       custom_call->IsCustomCall(kUnpinCustomCallTarget);
  for (const auto& pair : custom_call->output_to_operand_aliasing()) {
    TF_RET_CHECK(pair.second.first < custom_call->operand_count())
        << "Invalid aliasing operand index.";
    TF_RET_CHECK(ShapeUtil::IndexIsValid(
        custom_call->operand(pair.second.first)->shape(), pair.second.second))
        << "Invalid aliasing operand shape index.";
    TF_RET_CHECK(ShapeUtil::IndexIsValid(custom_call->shape(), pair.first))
        << "Invalid aliasing output shape index.";
    if (custom_call->has_frontend_attribute(
            "xla_skip_custom_call_alias_shape_check")) {
      return absl::OkStatus();
    }
    const Shape& output_subshape =
        ShapeUtil::GetSubshape(custom_call->shape(), pair.first);
    const Shape& operand_subshape = ShapeUtil::GetSubshape(
        custom_call->operand(pair.second.first)->shape(), pair.second.second);
    if (opts_.layout_sensitive) {
      bool operand_is_scalar = ShapeUtil::IsEffectiveScalar(operand_subshape);
      auto shape_equal_checker = Shape::Equal().IgnoreBuffer(ignore_buffer);
      if (operand_is_scalar) {
        shape_equal_checker.IgnoreMemorySpaceInLayout();
      }
      TF_RET_CHECK(shape_equal_checker(operand_subshape, output_subshape))
          << absl::Substitute("Different aliasing shapes: $0 vs $1",
                              operand_subshape.ToString(/*print_layout=*/true),
                              output_subshape.ToString(/*print_layout=*/true));
    } else {
      TF_RET_CHECK(
          Shape::Equal().IgnoreDynamicDimension().IgnoreLayout().IgnoreBuffer(
              ignore_buffer)(output_subshape, operand_subshape))
          << "Different aliasing shapes: "
          << operand_subshape.ToString(/*print_layout=*/true) << " vs "
          << output_subshape.ToString(/*print_layout=*/true);
    }
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandleSlice(HloInstruction* slice) {
  return CheckShape(slice,
                    ShapeInference::InferSliceShape(
                        slice->operand(0)->shape(), slice->slice_starts(),
                        slice->slice_limits(), slice->slice_strides()));
}

absl::Status ShapeVerifier::HandleDynamicSlice(HloInstruction* dynamic_slice) {
  return CheckShape(
      dynamic_slice,
      ShapeInference::InferDynamicSliceShape(
          dynamic_slice->operand(0)->shape(),
          Cast<HloDynamicSliceInstruction>(dynamic_slice)->index_shapes(),
          dynamic_slice->dynamic_slice_sizes()));
}

absl::Status ShapeVerifier::HandleDynamicUpdateSlice(
    HloInstruction* dynamic_update_slice) {
  return CheckShape(
      dynamic_update_slice,
      ShapeInference::InferDynamicUpdateSliceShape(
          dynamic_update_slice->operand(0)->shape(),
          dynamic_update_slice->operand(1)->shape(),
          Cast<HloDynamicUpdateSliceInstruction>(dynamic_update_slice)
              ->index_shapes()));
}

absl::Status ShapeVerifier::HandleTuple(HloInstruction* tuple) {
  return CheckVariadicShape(tuple);
}

absl::Status ShapeVerifier::HandleMap(HloInstruction* map) {
  std::vector<const Shape*> operand_shapes;
  int64_t max_operand_rank = 0;
  for (const HloInstruction* operand : map->operands()) {
    operand_shapes.push_back(&operand->shape());
    max_operand_rank =
        std::max(max_operand_rank,
                 static_cast<int64_t>(operand->shape().dimensions().size()));
  }
  // TODO(b/65689298) Remove code below once Map is generalized to accept
  // arbitrary map dimensions.
  std::vector<int64_t> map_dims(max_operand_rank);
  std::iota(map_dims.begin(), map_dims.end(), 0);

  ABSL_RETURN_IF_ERROR(CheckShape(
      map,
      ShapeInference::InferMapShape(
          operand_shapes, map->to_apply()->ComputeProgramShape(), map_dims)));

  return opts_.allow_mixed_precision
             ? absl::OkStatus()
             : SameElementTypesForOperandsAndToApplyParameters(
                   *map, map->operand_count());
}

absl::Status ShapeVerifier::HandleReduceWindow(HloInstruction* reduce_window) {
  auto reduce_window_instr = Cast<HloReduceWindowInstruction>(reduce_window);
  auto input_shapes = reduce_window_instr->input_shapes();
  auto init_shapes = reduce_window_instr->init_value_shapes();
  ABSL_RETURN_IF_ERROR(CheckShape(
      reduce_window, ShapeInference::InferReduceWindowShape(
                         input_shapes, init_shapes, reduce_window->window(),
                         reduce_window->to_apply()->ComputeProgramShape())));

  return opts_.allow_mixed_precision
             ? absl::OkStatus()
             : SameElementTypesForOperandsAndToApplyParameters(
                   *reduce_window, reduce_window->operand_count());
}

absl::Status ShapeVerifier::HandleSelectAndScatter(
    HloInstruction* instruction) {
  return CheckShape(
      instruction,
      ShapeInference::InferSelectAndScatterShape(
          instruction->operand(0)->shape(),
          instruction->select()->ComputeProgramShape(), instruction->window(),
          instruction->operand(1)->shape(), instruction->operand(2)->shape(),
          instruction->scatter()->ComputeProgramShape()));
}

absl::Status ShapeVerifier::HandleWhile(HloInstruction* xla_while) {
  ABSL_RETURN_IF_ERROR(CheckParameterCount(xla_while, xla_while->while_body(), 1));
  ABSL_RETURN_IF_ERROR(
      CheckParameterCount(xla_while, xla_while->while_condition(), 1));
  ABSL_RETURN_IF_ERROR(
      CheckOperandAndParameter(xla_while, 0, xla_while->while_body(), 0));
  ABSL_RETURN_IF_ERROR(
      CheckOperandAndParameter(xla_while, 0, xla_while->while_condition(), 0));
  const Shape& conditional_shape =
      xla_while->while_condition()->root_instruction()->shape();
  if (!ShapeUtil::Compatible(conditional_shape,
                             ShapeUtil::MakeShape(PRED, {}))) {
    return Internal(
        "Conditional computation shape does not lead to a scalar predicate "
        "shape: %s",
        StringifyShape(conditional_shape));
  }
  // The shape of kWhile should match the shape of the body computation it
  // calls.
  return CheckShape(xla_while,
                    xla_while->while_body()->root_instruction()->shape());
}

absl::Status ShapeVerifier::HandleConditional(HloInstruction* conditional) {
  if (!ShapeUtil::IsScalar(conditional->operand(0)->shape())) {
    return InvalidArgument(
        "The first operand of conditional must be a scalar. Got %s",
        conditional->operand(0)->shape().ToString());
  }
  const int num_branches = conditional->branch_count();
  PrimitiveType operand0_type = conditional->operand(0)->shape().element_type();
  if (operand0_type == PRED) {
    TF_RET_CHECK(num_branches == 2);
  } else {
    if (operand0_type != S32) {
      return InvalidArgument(
          "The first operand of indexed conditional must be a scalar of S32. "
          "Got type %s.",
          PrimitiveType_Name(operand0_type));
    }
    TF_RET_CHECK(num_branches >= 1);
  }
  ABSL_RETURN_IF_ERROR(CheckOperandCount(conditional, num_branches + 1));
  for (int j = 0; j < num_branches; ++j) {
    ABSL_RETURN_IF_ERROR(CheckParameterCount(conditional,
                                        conditional->branch_computation(j), 1));
    ABSL_RETURN_IF_ERROR(CheckOperandAndParameter(
        conditional, j + 1, conditional->branch_computation(j), 0));
    ABSL_RETURN_IF_ERROR(CheckShape(
        conditional,
        conditional->branch_computation(j)->root_instruction()->shape()));
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::HandlePad(HloInstruction* pad) {
  return CheckShape(pad, ShapeInference::InferPadShape(pad->operand(0)->shape(),
                                                       pad->operand(1)->shape(),
                                                       pad->padding_config()));
}
namespace {

absl::Status CheckAsyncOpComputationThreadName(const HloInstruction* async_op) {
  HloComputation* comp = async_op->async_wrapped_computation();
  if (comp == nullptr) {
    return absl::OkStatus();
  }
  absl::string_view async_execution_thread = async_op->async_execution_thread();
  if (async_execution_thread != comp->execution_thread()) {
    return Internal(
        "%s expects same async thread name as wrapped computation's "
        "thread name (%s vs %s).",
        HloOpcodeString(async_op->opcode()), async_execution_thread,
        comp->execution_thread());
  }
  return absl::OkStatus();
}

absl::Status CheckCallableInstructionThreadName(
    const HloInstruction* instruction) {
  for (const HloComputation* computation : instruction->called_computations()) {
    if (instruction->parent() != nullptr) {
      if (instruction->parent()->execution_thread() !=
          computation->execution_thread()) {
        return Internal(
            "Callable instruction %s expects parent computation thread name "
            "same as called computation's thread name (%s vs %s).",
            instruction->ToString(), instruction->parent()->execution_thread(),
            computation->execution_thread());
      }
    }
  }
  return absl::OkStatus();
}
}  // namespace

absl::Status ShapeVerifier::CheckAsyncOpAliasConfig(
    const HloInstruction* async_op) {
  switch (async_op->opcode()) {
    case HloOpcode::kAsyncStart:
      return CheckAsyncStartAliasConfig(async_op);
    case HloOpcode::kAsyncUpdate:
      return CheckAsyncUpdateAliasConfig(async_op);
    case HloOpcode::kAsyncDone:
      return absl::OkStatus();
    default:
      return Internal("Unexpected async opcode: %s",
                      HloOpcodeString(async_op->opcode()));
  }
}

absl::Status ShapeVerifier::CheckAsyncStartAliasConfig(
    const HloInstruction* async_op) {
  CHECK(async_op->opcode() == HloOpcode::kAsyncStart);

  const HloAsyncStartInstruction* async_start =
      Cast<HloAsyncStartInstruction>(async_op);
  HloComputation* async_computation = async_start->async_wrapped_computation();
  ProgramShape computation_shape = async_computation->ComputeProgramShape();
  std::vector<Shape> async_shapes;
  async_shapes.reserve(async_start->shape().tuple_shapes().size());
  async_shapes.push_back(
      ShapeUtil::MakeTupleShape(computation_shape.parameters()));
  async_shapes.push_back(computation_shape.result());
  for (int i = 2; i < async_start->shape().tuple_shapes().size(); ++i) {
    async_shapes.push_back(async_start->shape().tuple_shapes(i));
  }
  // async_shape is a tuple: { {params...}, result, original_context_states... }
  Shape async_shape = ShapeUtil::MakeTupleShape(async_shapes);

  for (const auto& pair : async_start->output_to_operand_aliasing()) {
    int64_t operand_number = pair.second.first;
    const ShapeIndex& operand_index = pair.second.second;
    const ShapeIndex& output_index = pair.first;

    TF_RET_CHECK(operand_number >= 0)
        << "Negative operand number in aliasing config.";
    TF_RET_CHECK(operand_number < async_computation->num_parameters())
        << "Operand number " << operand_number
        << " in aliasing config is out of bounds.";
    TF_RET_CHECK(ShapeUtil::IndexIsValid(
        async_computation->parameter_instruction(operand_number)->shape(),
        operand_index))
        << "Invalid aliasing operand shape index.";
    TF_RET_CHECK(!output_index.empty()) << "Output index should not be empty.";
    TF_RET_CHECK(ShapeUtil::IndexIsValid(async_shape, output_index))
        << "Invalid aliasing output shape index.";

    const Shape& output_subshape =
        ShapeUtil::GetSubshape(async_shape, output_index);
    const Shape& operand_subshape = ShapeUtil::GetSubshape(
        async_computation->parameter_instruction(operand_number)->shape(),
        operand_index);
    if (opts_.layout_sensitive) {
      TF_RET_CHECK(
          Shape::Equal().IgnoreBuffer()(operand_subshape, output_subshape))
          << absl::Substitute("Different aliasing shapes: $0 vs $1",
                              operand_subshape.ToString(/*print_layout=*/true),
                              output_subshape.ToString(/*print_layout=*/true));
    } else {
      TF_RET_CHECK(
          Shape::Equal().IgnoreDynamicDimension().IgnoreLayout().IgnoreBuffer()(
              output_subshape, operand_subshape))
          << absl::Substitute("Different aliasing shapes: $0 vs $1",
                              operand_subshape.ToString(/*print_layout=*/true),
                              output_subshape.ToString(/*print_layout=*/true));
    }
  }

  return absl::OkStatus();
}

// Checks that the aliasing config of the given async instruction is valid.
absl::Status ShapeVerifier::CheckAsyncUpdateAliasConfig(
    const HloInstruction* async_op) {
  CHECK(async_op->opcode() == HloOpcode::kAsyncUpdate);
  const auto* async_update = Cast<HloAsyncUpdateInstruction>(async_op);
  const HloInstruction* predecessor = async_update->operand(0);

  for (const auto& [output_index, operand_info] :
       async_update->output_to_operand_aliasing()) {
    const auto& [operand_number, operand_index] = operand_info;

    TF_RET_CHECK(operand_number == 0)
        << "Invalid operand number in async-update aliasing config, can only "
           "alias to operand 0 (previous async op).";
    TF_RET_CHECK(!operand_index.empty() && operand_index.front() == 2 &&
                 ShapeUtil::IndexIsValid(predecessor->shape(), operand_index))
        << "Invalid operand shape index in async-update aliasing config, can "
           "only alias context of previous async op.";
    TF_RET_CHECK(!output_index.empty() && output_index.front() == 2)
        << "Invalid output shape index in async-update aliasing config, can "
           "only alias to context.";

    TF_RET_CHECK(ShapeUtil::IndexIsValid(predecessor->shape(), operand_index))
        << "Out of bounds operand index in async-update aliasing config.";
    const Shape& operand_subshape =
        ShapeUtil::GetSubshape(predecessor->shape(), operand_index);
    TF_RET_CHECK(ShapeUtil::IndexIsValid(async_update->shape(), output_index))
        << "Out of bounds output index in async-update aliasing config.";
    const Shape& output_subshape =
        ShapeUtil::GetSubshape(async_update->shape(), output_index);
    if (opts_.layout_sensitive) {
      TF_RET_CHECK(
          Shape::Equal().IgnoreBuffer()(operand_subshape, output_subshape))
          << absl::Substitute("Different aliasing shapes: $0 vs $1",
                              operand_subshape.ToString(/*print_layout=*/true),
                              output_subshape.ToString(/*print_layout=*/true));
    } else {
      TF_RET_CHECK(
          Shape::Equal().IgnoreDynamicDimension().IgnoreLayout().IgnoreBuffer()(
              output_subshape, operand_subshape))
          << absl::Substitute("Different aliasing shapes: $0 vs $1",
                              operand_subshape.ToString(/*print_layout=*/true),
                              output_subshape.ToString(/*print_layout=*/true));
    }
  }

  return absl::OkStatus();
}

bool ShapeVerifier::IsShapePrefix(const Shape& shape1,
                                  const Shape& shape2) const {
  return ShapeUtil::IsPrefix(
      shape1, shape2,
      [this](const Shape& a, const Shape& b) { return ShapesSame(a, b); });
}

absl::Status ShapeVerifier::CheckAsyncOpOutputShape(
    const HloInstruction* async_op) {
  if (async_op->opcode() == HloOpcode::kAsyncStart ||
      async_op->opcode() == HloOpcode::kAsyncUpdate) {
    const Shape& async_shape = async_op->shape();
    if (!async_shape.IsTuple() || async_shape.tuple_shapes().size() < 2 ||
        !async_shape.tuple_shapes(0).IsTuple()) {
      return Internal(
          "%s (opcode: %s) expects the async shape to be in the form of "
          "((op0_shape, op1_shape, ...), output_shape, ...), found %s.",
          async_op->name(), HloOpcodeString(async_op->opcode()),
          async_op->shape().ToString(/*print_layout=*/true));
    }
  }
  // No specific checks for async-done
  return absl::OkStatus();
}

absl::Status ShapeVerifier::CheckAsyncOpOperands(
    const HloInstruction* async_op) {
  if (async_op->opcode() == HloOpcode::kAsyncStart) {
    return CheckAsyncStartOperands(async_op);
  }
  if (async_op->opcode() == HloOpcode::kAsyncUpdate) {
    return CheckAsyncUpdateOperands(async_op);
  }
  if (async_op->opcode() == HloOpcode::kAsyncDone) {
    return CheckAsyncDoneOperands(async_op);
  }
  return Internal("Unexpected async opcode: %s",
                  HloOpcodeString(async_op->opcode()));
}

absl::Status ShapeVerifier::CheckAsyncStartOperands(
    const HloInstruction* async_start) {
  CHECK(async_start->opcode() == HloOpcode::kAsyncStart);
  const Shape& param_shape = async_start->shape().tuple_shapes(0);
  if (async_start->operand_count() != param_shape.tuple_shapes().size()) {
    return Internal("%s (opcode: %s) expects %d operands, found %d.",
                    async_start->name(), HloOpcodeString(async_start->opcode()),
                    param_shape.tuple_shapes().size(),
                    async_start->operand_count());
  }
  for (int i = 0; i < async_start->operand_count(); ++i) {
    if (!ShapesSame(param_shape.tuple_shapes(i),
                    async_start->operand(i)->shape())) {
      return Internal(
          "%s (opcode: %s) expects the shape of operand %d to match the async "
          "shape at index {0, %d} (%s vs %s).",
          async_start->name(), HloOpcodeString(async_start->opcode()), i, i,
          async_start->operand(i)->shape().ToString(/*print_layout=*/true),
          param_shape.tuple_shapes(i).ToString(/*print_layout=*/true));
    }
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::CheckAsyncUpdateOperands(
    const HloInstruction* async_update) {
  CHECK(async_update->opcode() == HloOpcode::kAsyncUpdate);
  if (async_update->operand_count() < 1) {
    return Internal("%s (opcode: %s) expects at least one operand, found %d.",
                    async_update->name(),
                    HloOpcodeString(async_update->opcode()),
                    async_update->operand_count());
  }
  const HloInstruction* operand0 = async_update->operand(0);
  const HloInstruction* async_producer =
      hlo_instruction_utils::async::FindAsyncProducer(operand0);
  if (async_producer == nullptr ||
      (async_producer->opcode() != HloOpcode::kAsyncStart &&
       async_producer->opcode() != HloOpcode::kAsyncUpdate)) {
    return Internal(
        "%s (opcode: %s) expects operand to trace to async-start or "
        "async-update, found "
        "%s.",
        async_update->name(), HloOpcodeString(async_update->opcode()),
        async_producer != nullptr ? HloOpcodeString(async_producer->opcode())
                                  : HloOpcodeString(operand0->opcode()));
  }
  HloComputation* op_comp = async_update->async_wrapped_computation();
  HloComputation* prod_comp = async_producer->async_wrapped_computation();
  if (op_comp == nullptr || prod_comp == nullptr || *op_comp != *prod_comp) {
    return Internal(
        "The %s expects its wrapped async computation to be identical to its "
        "operand's wrapped async computation (%s vs %s), thread name (%s vs "
        "%s).",
        HloOpcodeString(async_update->opcode()),
        async_update->async_wrapped_instruction() != nullptr
            ? async_update->async_wrapped_instruction()->ToString()
            : "null",
        async_producer->async_wrapped_instruction() != nullptr
            ? async_producer->async_wrapped_instruction()->ToString()
            : "null",
        async_update->async_wrapped_computation() != nullptr
            ? async_update->async_wrapped_computation()->execution_thread()
            : "null",
        async_producer->async_wrapped_computation() != nullptr
            ? async_producer->async_wrapped_computation()->execution_thread()
            : "null");
  }

  const Shape& shape0 = operand0->shape();
  const Shape& shape1 = async_update->shape();

  if (!IsShapePrefix(shape0.tuple_shapes(0), shape1.tuple_shapes(0))) {
    return Internal(
        "%s (opcode: %s) expects the parameter shape of operand to be a prefix "
        "of the output parameter shape (%s vs %s).",
        async_update->name(), HloOpcodeString(async_update->opcode()),
        shape0.tuple_shapes(0).ToString(true),
        shape1.tuple_shapes(0).ToString(true));
  }
  if (!IsShapePrefix(shape0.tuple_shapes(1), shape1.tuple_shapes(1))) {
    return Internal(
        "%s (opcode: %s) expects the result shape of operand to be a prefix "
        "of the output result shape (%s vs %s).",
        async_update->name(), HloOpcodeString(async_update->opcode()),
        shape0.tuple_shapes(1).ToString(true),
        shape1.tuple_shapes(1).ToString(true));
  }

  // Verify that the new operands of async-update match the newly bound shapes.
  int new_operands_count = async_update->operand_count() - 1;
  int prev_bound_parameters = shape0.tuple_shapes(0).tuple_shapes().size();
  int curr_bound_parameters = shape1.tuple_shapes(0).tuple_shapes().size();

  if (new_operands_count != (curr_bound_parameters - prev_bound_parameters)) {
    return Internal(
        "%s (opcode: %s) has %d new operands, but the shape indicates %d new "
        "bound parameters.",
        async_update->name(), HloOpcodeString(async_update->opcode()),
        new_operands_count, curr_bound_parameters - prev_bound_parameters);
  }

  for (int i = 0; i < new_operands_count; ++i) {
    const Shape& expected_shape =
        shape1.tuple_shapes(0).tuple_shapes(prev_bound_parameters + i);
    const Shape& actual_shape = async_update->operand(1 + i)->shape();
    if (!ShapesSame(expected_shape, actual_shape)) {
      return Internal(
          "%s (opcode: %s) expects the shape of operand %d to match the async "
          "shape at index {0, %d} (%s vs %s).",
          async_update->name(), HloOpcodeString(async_update->opcode()), 1 + i,
          prev_bound_parameters + i,
          actual_shape.ToString(/*print_layout=*/true),
          expected_shape.ToString(/*print_layout=*/true));
    }
  }

  // No specific checks for state shape at index {2}
  return absl::OkStatus();
}

absl::Status ShapeVerifier::CheckAsyncDoneOperands(
    const HloInstruction* async_done) {
  CHECK(async_done->opcode() == HloOpcode::kAsyncDone);
  if (async_done->operand_count() != 1) {
    return Internal("%s (opcode: %s) expects a single operand, found %d.",
                    async_done->name(), HloOpcodeString(async_done->opcode()),
                    async_done->operand_count());
  }

  const HloInstruction* operand0 = async_done->operand(0);
  const HloInstruction* async_producer =
      hlo_instruction_utils::async::FindAsyncProducer(operand0);
  if (async_producer == nullptr ||
      (async_producer->opcode() != HloOpcode::kAsyncStart &&
       async_producer->opcode() != HloOpcode::kAsyncUpdate)) {
    return Internal(
        "%s (opcode: %s) expects operand to trace to async-start or "
        "async-update, found "
        "%s.",
        async_done->name(), HloOpcodeString(async_done->opcode()),
        async_producer != nullptr ? HloOpcodeString(async_producer->opcode())
                                  : HloOpcodeString(operand0->opcode()));
  }
  HloComputation* op_comp = async_done->async_wrapped_computation();
  HloComputation* prod_comp = async_producer->async_wrapped_computation();
  if (op_comp == nullptr || prod_comp == nullptr || *op_comp != *prod_comp) {
    return Internal(
        "The %s expects its wrapped async computation to be identical to its "
        "operand's wrapped async computation (%s vs %s), thread name (%s vs "
        "%s).",
        HloOpcodeString(async_done->opcode()),
        async_done->async_wrapped_instruction() != nullptr
            ? async_done->async_wrapped_instruction()->ToString()
            : "null",
        async_producer->async_wrapped_instruction() != nullptr
            ? async_producer->async_wrapped_instruction()->ToString()
            : "null",
        async_done->async_wrapped_computation() != nullptr
            ? async_done->async_wrapped_computation()->execution_thread()
            : "null",
        async_producer->async_wrapped_computation() != nullptr
            ? async_producer->async_wrapped_computation()->execution_thread()
            : "null");
  }

  if (!hlo_instruction_utils::async::AreOperandsAndOutputFullyBound(
           async_producer, {0})
           .value_or(false)) {
    return Internal(
        "%s (opcode: %s) expects the operands of the previous async "
        "instruction to be fully bound.",
        async_done->name(), HloOpcodeString(async_done->opcode()));
  }
  // No need to check the shape of async-done here because it has been checked
  // async-done is the same as the shape of the root of the async computation.
  return absl::OkStatus();
}

absl::Status ShapeVerifier::CheckAsyncOpComputationShapes(
    const HloInstruction* async_op) {
  CHECK(async_op->opcode() == HloOpcode::kAsyncStart ||
        async_op->opcode() == HloOpcode::kAsyncUpdate ||
        async_op->opcode() == HloOpcode::kAsyncDone);
  const HloComputation* async_computation =
      async_op->async_wrapped_computation();
  if (async_computation == nullptr) {
    return absl::OkStatus();
  }
  const Shape* async_shape = &async_op->shape();

  ProgramShape computation_shape = async_computation->ComputeProgramShape();
  Shape param_shape = ShapeUtil::MakeTupleShape(computation_shape.parameters());
  if (async_op->opcode() == HloOpcode::kAsyncStart ||
      async_op->opcode() == HloOpcode::kAsyncUpdate) {
    if (!IsShapePrefix(async_shape->tuple_shapes(0), param_shape)) {
      return Internal(
          "%s (opcode: %s) expects the async shape at index {0} to be a tuple "
          "with "
          "shapes that match the prefix of the async computation parameter "
          "shape: `%s` vs `%s`.",
          async_op->name(), HloOpcodeString(async_op->opcode()),
          async_shape->tuple_shapes(0).ToString(/*print_layout=*/true),
          param_shape.ToString(/*print_layout=*/true));
    }
    if (!IsShapePrefix(async_shape->tuple_shapes(1),
                       computation_shape.result())) {
      return Internal(
          "%s (opcode: %s) expects the async shape at index {1} to be a tuple "
          "with "
          "shapes that match the prefix of the async computation result "
          "shape (%s vs %s).",
          async_op->name(), HloOpcodeString(async_op->opcode()),
          async_shape->tuple_shapes(1).ToString(/*print_layout=*/true),
          computation_shape.result().ToString(/*print_layout=*/true));
    }
  } else {
    // Async-done expects the shape to be the same as the async
    // computation result shape.
    if (!ShapesSame(*async_shape, computation_shape.result())) {
      return Internal(
          "%s (opcode: %s) expects its shape to match the async computation "
          "result shape (%s vs %s).",
          async_op->name(), HloOpcodeString(async_op->opcode()),
          async_shape->ToString(/*print_layout=*/true),
          computation_shape.result().ToString(/*print_layout=*/true));
    }
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::CheckAsyncOp(const HloInstruction* async_op) {
  ABSL_RETURN_IF_ERROR(CheckAsyncOpOutputShape(async_op));
  ABSL_RETURN_IF_ERROR(CheckAsyncOpComputationShapes(async_op));
  ABSL_RETURN_IF_ERROR(CheckAsyncOpComputationThreadName(async_op));
  ABSL_RETURN_IF_ERROR(CheckAsyncOpOperands(async_op));
  return CheckAsyncOpAliasConfig(async_op);
}

absl::Status ShapeVerifier::HandleAsyncStart(HloInstruction* async_start) {
  return CheckAsyncOp(async_start);
}

absl::Status ShapeVerifier::HandleAsyncUpdate(HloInstruction* async_update) {
  return CheckAsyncOp(async_update);
}

absl::Status ShapeVerifier::HandleAsyncDone(HloInstruction* async_done) {
  return CheckAsyncOp(async_done);
}

absl::Status ShapeVerifier::HandleCopyStart(HloInstruction* copy_start) {
  return CheckShape(copy_start,
                    ShapeUtil::MakeTupleShape({copy_start->operand(0)->shape(),
                                               copy_start->operand(0)->shape(),
                                               ShapeUtil::MakeShape(U32, {})}),
                    /*only_compare_minor_to_major_in_layout=*/true);
}

absl::Status ShapeVerifier::HandleCopyDone(HloInstruction* copy_done) {
  const Shape& operand_shape = copy_done->operand(0)->shape();
  const Shape& dest_shape = ShapeUtil::GetTupleElementShape(operand_shape, 0);
  const Shape& src_shape = ShapeUtil::GetTupleElementShape(operand_shape, 1);
  if (!ShapesSame(dest_shape, src_shape,
                  Shape::Equal()
                      .IgnoreMemorySpaceInLayout()
                      .IgnoreSplitConfigInLayout())) {
    return Internal(
        "Source and destination buffers in CopyDone arguments need to be the "
        "same shape found %s and %s\n%s",
        StringifyShape(dest_shape), StringifyShape(src_shape),
        copy_done->ToString());
  }
  return CheckShape(copy_done, ShapeUtil::GetTupleElementShape(
                                   copy_done->operand(0)->shape(), 0));
}

absl::Status ShapeVerifier::HandleSend(HloInstruction* send) {
  return CheckShape(send,
                    ShapeUtil::MakeTupleShape({send->operand(0)->shape(),
                                               ShapeUtil::MakeShape(U32, {}),
                                               ShapeUtil::MakeTokenShape()}),
                    /*only_compare_minor_to_major_in_layout=*/true);
}

absl::Status ShapeVerifier::HandleSendDone(HloInstruction* send_done) {
  return CheckShape(send_done, ShapeUtil::MakeTokenShape());
}

absl::Status ShapeVerifier::HandleRecv(HloInstruction* recv) {
  return CheckShape(
      recv,
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::GetTupleElementShape(recv->shape(), 0),
           ShapeUtil::MakeShape(U32, {}), ShapeUtil::MakeTokenShape()}),
      /*only_compare_minor_to_major_in_layout=*/true);
}

absl::Status ShapeVerifier::HandleRecvDone(HloInstruction* recv_done) {
  return CheckShape(
      recv_done,
      ShapeUtil::MakeTupleShape(
          {ShapeUtil::GetTupleElementShape(recv_done->operand(0)->shape(), 0),
           ShapeUtil::MakeTokenShape()}));
}

absl::Status ShapeVerifier::HandleBatchNormTraining(
    HloInstruction* batch_norm_training) {
  return CheckShape(batch_norm_training,
                    ShapeInference::InferBatchNormTrainingShape(
                        batch_norm_training->operand(0)->shape(),
                        batch_norm_training->operand(1)->shape(),
                        batch_norm_training->operand(2)->shape(),
                        batch_norm_training->feature_index()));
}

absl::Status ShapeVerifier::HandleBatchNormInference(
    HloInstruction* batch_norm_inference) {
  return CheckShape(batch_norm_inference,
                    ShapeInference::InferBatchNormInferenceShape(
                        batch_norm_inference->operand(0)->shape(),
                        batch_norm_inference->operand(1)->shape(),
                        batch_norm_inference->operand(2)->shape(),
                        batch_norm_inference->operand(3)->shape(),
                        batch_norm_inference->operand(4)->shape(),
                        batch_norm_inference->feature_index()));
}

absl::Status ShapeVerifier::HandleBatchNormGrad(
    HloInstruction* batch_norm_grad) {
  return CheckShape(batch_norm_grad, ShapeInference::InferBatchNormGradShape(
                                         batch_norm_grad->operand(0)->shape(),
                                         batch_norm_grad->operand(1)->shape(),
                                         batch_norm_grad->operand(2)->shape(),
                                         batch_norm_grad->operand(3)->shape(),
                                         batch_norm_grad->operand(4)->shape(),
                                         batch_norm_grad->feature_index()));
}

namespace {

// Checks that the instruction does not have mixed precision floating point
// inputs.
absl::Status CheckMixedPrecisionOperands(const HloInstruction* instruction) {
  switch (instruction->opcode()) {
    // Allow-list the following opcodes for mixed-precision check, because
    // they involve data pass through or grouping via tuples, where the
    // precisions of buffers can be different.
    case HloOpcode::kCall:
    case HloOpcode::kConditional:
    case HloOpcode::kConstant:
    case HloOpcode::kConvolution:
    case HloOpcode::kDot:
    case HloOpcode::kDotGeneral:
    case HloOpcode::kRaggedDot:
    case HloOpcode::kScaledDot:
    case HloOpcode::kAllReduce:
    case HloOpcode::kAllReduceStart:
    case HloOpcode::kAllReduceDone:
    case HloOpcode::kAllGather:
    case HloOpcode::kAllGatherStart:
    case HloOpcode::kAllGatherDone:
    case HloOpcode::kAsyncDone:
    case HloOpcode::kAsyncUpdate:
    case HloOpcode::kAsyncStart:
    case HloOpcode::kCollectivePermute:
    case HloOpcode::kCollectivePermuteStart:
    case HloOpcode::kCollectivePermuteDone:
    case HloOpcode::kCopyDone:
    case HloOpcode::kCopyStart:
    case HloOpcode::kCustomCall:
    case HloOpcode::kFusion:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kOptimizationBarrier:
    case HloOpcode::kInfeed:
    case HloOpcode::kOutfeed:
    case HloOpcode::kParameter:
    case HloOpcode::kRecv:
    case HloOpcode::kRecvDone:
    case HloOpcode::kReducePrecision:
    case HloOpcode::kReduceWindow:
    case HloOpcode::kScatter:
    case HloOpcode::kSend:
    case HloOpcode::kSendDone:
    case HloOpcode::kSort:
    case HloOpcode::kTuple:
    case HloOpcode::kWhile:
      break;
    default: {
      PrimitiveType fp_type = PRIMITIVE_TYPE_INVALID;
      for (auto operand : instruction->operands()) {
        ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachSubshapeWithStatus(
            operand->shape(),
            [&](const Shape& subshape,
                const ShapeIndex& index) -> absl::Status {
              if (!ShapeUtil::ElementIsFloating(subshape)) {
                return absl::OkStatus();
              }
              if (fp_type == PRIMITIVE_TYPE_INVALID) {
                fp_type = subshape.element_type();
              } else if (fp_type != subshape.element_type()) {
                return Internal(
                    "Seen floating point types of different precisions in "
                    "%s, but mixed precision is disallowed.",
                    instruction->ToString());
              }
              return absl::OkStatus();
            }));
      }
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status ShapeVerifier::HandleGather(HloInstruction* gather) {
  return CheckShape(
      gather,
      ShapeInference::InferGatherShape(
          gather->operand(0)->shape(), gather->operand(1)->shape(),
          gather->gather_dimension_numbers(), gather->gather_slice_sizes()));
}

absl::Status ShapeVerifier::HandleScatter(HloInstruction* scatter) {
  absl::InlinedVector<const Shape*, 3> arg_shapes;
  arg_shapes.reserve(scatter->operand_count());
  for (const HloInstruction* operand : scatter->operands()) {
    arg_shapes.push_back(&operand->shape());
  }
  ABSL_RETURN_IF_ERROR(CheckShape(
      scatter, ShapeInference::InferScatterShape(
                   arg_shapes, scatter->to_apply()->ComputeProgramShape(),
                   scatter->scatter_dimension_numbers())));
  if (opts_.allow_mixed_precision) {
    return absl::OkStatus();
  }
  const int64_t indices_operand_index =
      Cast<HloScatterInstruction>(scatter)->scatter_operand_count();
  return SameElementTypesForOperandsAndToApplyParameters(
      *scatter, scatter->operand_count(), indices_operand_index);
}

absl::Status ShapeVerifier::HandleAfterAll(HloInstruction* token) {
  std::vector<const Shape*> operand_shapes;
  for (const HloInstruction* operand : token->operands()) {
    operand_shapes.push_back(&operand->shape());
  }
  return CheckShape(token, ShapeUtil::MakeTokenShape());
}

absl::Status ShapeVerifier::HandleAddDependency(
    HloInstruction* add_dependency) {
  ABSL_RETURN_IF_ERROR(CheckIsTokenOperand(add_dependency, 1));
  return CheckShape(add_dependency, add_dependency->operand(0)->shape());
}

absl::Status ShapeVerifier::HandleGetDimensionSize(HloInstruction* get_size) {
  return CheckShape(get_size,
                    ShapeInference::InferGetDimensionSizeShape(
                        get_size->operand(0)->shape(), get_size->dimension()));
}

absl::Status ShapeVerifier::HandleSetDimensionSize(HloInstruction* set_size) {
  return CheckShape(set_size,
                    ShapeInference::InferSetDimensionSizeShape(
                        set_size->operand(0)->shape(),
                        set_size->operand(1)->shape(), set_size->dimension()));
}

absl::Status ShapeVerifier::CheckShape(
    const HloInstruction* instruction, const Shape& inferred_shape,
    bool only_compare_minor_to_major_in_layout) {
  // If allow_mixed_precision_ is false, check if there are operands with
  // different precisions. We need this check because ShapeInference allows
  // mixed precision inputs.
  if (!opts_.allow_mixed_precision) {
    ABSL_RETURN_IF_ERROR(CheckMixedPrecisionOperands(instruction));
  }

  // Check if the output shape matches the expected shape.
  //
  // We treat BF16 and F32 as compatible types if mixed precision is allowed,
  // but only when the instruction defines the BF16/F32 buffer.
  bool equal = [&] {
    switch (instruction->opcode()) {
      // The opcodes below can't have implicit layout conversions, nor can they
      // implicitly transform f32 -> bf16.  Fundamentally these are either
      // reinterpreting existing data (e.g. kBitcast) or shuffling data around
      // without modifying it (e.g. kGetTupleElement).
      case HloOpcode::kBitcast:
      case HloOpcode::kCall:
      case HloOpcode::kConditional:
      case HloOpcode::kConstant:
      case HloOpcode::kCopyDone:
      case HloOpcode::kCopyStart:
      case HloOpcode::kCustomCall:
      case HloOpcode::kGetTupleElement:
      case HloOpcode::kInfeed:
      case HloOpcode::kOutfeed:
      case HloOpcode::kOptimizationBarrier:
      case HloOpcode::kParameter:
      case HloOpcode::kRecv:
      case HloOpcode::kRecvDone:
      case HloOpcode::kSend:
      case HloOpcode::kSendDone:
      case HloOpcode::kTuple:
      case HloOpcode::kWhile: {
        Shape::Equal equal;
        if (only_compare_minor_to_major_in_layout) {
          equal.MinorToMajorOnlyInLayout();
        }
        return ShapesSame(instruction->shape(), inferred_shape, equal);
      }
      case HloOpcode::kDynamicUpdateSlice: {
        Shape::Equal equal;
        if (only_compare_minor_to_major_in_layout) {
          equal.MinorToMajorOnlyInLayout();
        }
        if (instruction->parent()->IsFusionComputation()) {
          // For DynamicUpdateSlice it has an "in-place" update semantics, but
          // inside of fusions memory space propagation doesn't propagate the
          // memory spaces all the way, causing possible mismatches. Relax the
          // constraint in that condition. Tiling also is not necessarily
          // meaningful within fusions, so we can relax this as well.
          equal.IgnoreMemorySpaceInLayout().IgnoreTilesInLayout();
        }
        return ShapesSame(instruction->shape(), inferred_shape, equal);
      }
      case HloOpcode::kCopy: {
        // Disallow host offloading copies which change FpPrecision.
        if (opts_.IsLayoutSensitive()) {
          if (instruction->shape().has_layout() &&
              inferred_shape.has_layout()) {
            int64_t instruction_memory_space =
                instruction->shape().layout().memory_space();
            int64_t operand_memory_space =
                inferred_shape.layout().memory_space();
            if (instruction_memory_space != operand_memory_space &&
                (instruction_memory_space == Layout::kHostMemorySpace ||
                 operand_memory_space == Layout::kHostMemorySpace)) {
              if (instruction_memory_space == Layout::kHostMemorySpace) {
                // Unfortunately it might still be a host->host copy before
                // memory space is propagated. A transpose is allowed in that
                // case.
                return instruction->shape().element_type() ==
                       inferred_shape.element_type();
              }
              // A host->device copy or a device->host copy cannot do a
              // transpose.
              return Shape::Equal().IgnoreMemorySpaceInLayout()(
                  instruction->shape(), inferred_shape);
            }
          }
        }
        [[fallthrough]];
      }

      // We allow arbitrary layout and f32->bf16 transformations on all other
      // instructions, although this may be made more strict pending discussion
      // in b/112709536.
      default:
        if (opts_.allow_mixed_precision) {
          return ShapeUtil::CompatibleIgnoringFpPrecision(instruction->shape(),
                                                          inferred_shape);
        } else {
          return ShapeUtil::Compatible(instruction->shape(), inferred_shape);
        }
    }
  }();
  if (!equal) {
    return Internal(
        "Expected instruction to have shape equal to %s, actual "
        "shape is %s:\n%s",
        StringifyShape(inferred_shape), StringifyShape(instruction->shape()),
        instruction->ToString());
  }
  return absl::OkStatus();
}

absl::Status ShapeVerifier::CheckShape(
    const HloInstruction* instruction,
    const absl::StatusOr<Shape>& inferred_shape_status) {
  if (!inferred_shape_status.ok()) {
    absl::Status s = inferred_shape_status.status();
    tsl::errors::AppendToMessage(&s, ", for instruction ",
                                 instruction->ToString());
    return s;
  }
  return CheckShape(instruction, inferred_shape_status.value());
}

absl::Status ShapeVerifier::CheckUnaryShape(const HloInstruction* instruction) {
  return CheckShape(instruction,
                    ShapeInference::InferUnaryOpShape(instruction->opcode(),
                                                      instruction->operand(0)));
}

absl::Status ShapeVerifier::CheckBinaryShape(
    const HloInstruction* instruction) {
  return CheckShape(
      instruction, ShapeInference::InferBinaryOpShape(instruction->opcode(),
                                                      instruction->operand(0),
                                                      instruction->operand(1)));
}

absl::Status ShapeVerifier::CheckTernaryShape(
    const HloInstruction* instruction) {
  return CheckShape(instruction,
                    ShapeInference::InferTernaryOpShape(
                        instruction->opcode(), instruction->operand(0),
                        instruction->operand(1), instruction->operand(2)));
}

absl::Status ShapeVerifier::CheckVariadicShape(
    const HloInstruction* instruction) {
  return CheckShape(instruction,
                    ShapeInference::InferVariadicOpShape(
                        instruction->opcode(), instruction->operands()));
}

absl::Status ShapeVerifier::VerifyEntryComputationLayout(
    const HloModule& module) {
  const HloComputation* computation = module.entry_computation();
  const auto& layout = module.entry_computation_layout();
  const ShapeLayout& result_layout = layout.result_layout();

  ABSL_RETURN_IF_ERROR(
      ShapeUtil::ValidateShapeWithOptionalLayout(result_layout.shape()));

  // TPU layout assignment doesn't set the tiles on entry_computation_layout, so
  // let's not check that.
  if (!ShapesSame(computation->root_instruction()->shape(),
                  result_layout.shape(),
                  Shape::Equal()
                      .IgnoreTilesInLayout()
                      .IgnoreTailPaddingAlignmentInElements()
                      .IgnoreMemorySpaceInLayout())) {
    return Internal(
        "Shape of the root instruction of entry computation (%s) should be "
        "compatible to one specified in module's entry computation layout (%s)",
        StringifyShape(computation->root_instruction()->shape()),
        StringifyShape(result_layout.shape()));
  }

  if (computation->num_parameters() != layout.parameter_count()) {
    return Internal(
        "Number of parameters in entry computation layout (%d) must be same "
        "as number of parameters of entry computation (%d)",
        layout.parameter_count(), computation->num_parameters());
  }

  for (int i = 0; i < computation->num_parameters(); ++i) {
    const HloInstruction* parameter = computation->parameter_instruction(i);
    ABSL_RETURN_IF_ERROR(
        ShapeUtil::ValidateShapeWithOptionalLayout(layout.parameter_shape(i)));
    // TPU layout assignment doesn't set the tiles on entry_computation_layout,
    // so let's not check that.
    if (!ShapesSame(parameter->shape(), layout.parameter_shape(i),
                    Shape::Equal()
                        .IgnoreTilesInLayout()
                        .IgnoreTailPaddingAlignmentInElements()
                        .IgnoreMemorySpaceInLayout())) {
      return Internal(
          "Shape of the entry computation parameter %d is %s should be "
          "compatible to the one specified in module's entry computation "
          "layout %s",
          i, StringifyShape(parameter->shape()),
          StringifyShape(layout.parameter_shape(i)));
    }
  }

  // If result is aliased with a parameter, entry computation layout must have
  // same shape, layout and memory space for them (for example we can't alias
  // parameter and result if they have different memory spaces).
  const auto& alias_config = module.input_output_alias_config();
  ABSL_RETURN_IF_ERROR(alias_config.ForEachAliasWithStatus(
      [&](ShapeIndex result_index,
          HloInputOutputAliasConfig::Alias alias) -> absl::Status {
        // We skip may-alias buffers as they do not force aliasing.
        if (!alias.must_alias()) {
          return absl::OkStatus();
        }

        const Shape& result_shape =
            ShapeUtil::GetSubshape(result_layout.shape(), result_index);
        const Shape& parameter_shape = ShapeUtil::GetSubshape(
            layout.parameter_layout(alias.parameter_number).shape(),
            alias.parameter_index);

        if (result_shape != parameter_shape) {
          return Internal(
              "Shape and memory space of the result at index %s (%s) "
              "must be the same as the shape and memory spaceof aliased "
              "parameter %d at index %s (%s)",
              result_index.ToString(), StringifyShape(result_shape),
              alias.parameter_number, alias.parameter_index.ToString(),
              StringifyShape(parameter_shape));
        }

        return absl::OkStatus();
      }));

  return absl::OkStatus();
}

std::string ComputationsToString(
    absl::Span<HloComputation* const> computations) {
  return absl::StrJoin(computations, ",",
                       [](std::string* s, const HloComputation* computation) {
                         absl::StrAppend(s, computation->name());
                       });
}

absl::Status VerifyInstructionNameUnchanged(const HloModule& module,
                                            const HloVerifierOpts& opts) {
  if (!opts.verify_instruction_name_unchanged) {
    return absl::OkStatus();
  }
  for (auto* comp : module.computations()) {
    for (auto* inst : comp->instructions()) {
      if (inst->metadata().scheduling_name().empty()) {
        continue;
      }
      // We do not enforce the invariant when the instruction has been cloned
      // explicitly via .clone or .remat suffix.
      if (inst->metadata().scheduling_name() != inst->name() &&
          (!absl::StrContains(inst->name(), ".remat") &&
           !absl::StrContains(inst->name(), ".clone"))) {
        return absl::FailedPreconditionError(absl::StrCat(
            "Expected instruction name to remain the same. Was '",
            inst->metadata().scheduling_name(), "' is '", inst->name(), "'."));
      }
    }
  }
  return absl::OkStatus();
}

// Verifies various invariants about the structure of the HLO:
//
// (1) each instruction is non-null and has a non-null parent() set to the
// HloComputation which contains it.
//
// (2) each computation is non-null and has a non-null parent() set to the
// HloModule which contains it.
//
// (3) the operands of each instruction are non-null and are in the same
// computation as the instruction.
absl::Status VerifyHloStructure(HloModule* module) {
  for (const HloComputation* computation : module->computations()) {
    if (computation == nullptr) {
      return Internal("Computation in module %s is a null pointer",
                      module->name());
    }

    if (computation->parent() == nullptr) {
      return Internal("Computation %s has a null parent pointer",
                      computation->name());
    }
    if (computation->parent() != module) {
      return Internal("Computation %s parent() does not point to parent module",
                      computation->name());
    }

    for (const HloInstruction* instruction : computation->instructions()) {
      if (instruction == nullptr) {
        return Internal("Instruction in computation %s is a null pointer",
                        computation->name());
      }
      if (instruction->parent() == nullptr) {
        return Internal("Instruction %s has a null parent pointer",
                        instruction->name());
      }
      if (instruction->parent() != computation) {
        return Internal(
            "Instruction %s parent() does not point to parent computation",
            instruction->name());
      }
    }
  }

  // Check that operands are in the same computation separately from verifying
  // parent() correctness so conditions like a null HloInstruction::parent()
  // are identified and reported explicitly above rather than reporting a
  // mismatched operand.
  for (const HloComputation* computation : module->computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      for (int i = 0; i < instruction->operand_count(); ++i) {
        const HloInstruction* operand = instruction->operand(i);
        if (operand == nullptr) {
          return Internal(
              "Operand %d (out of %d) of instruction: %s is a null pointer", i,
              instruction->operand_count(), instruction->name());
        }
        if (operand->parent() == nullptr) {
          return Internal(
              "Operand %d (out of %d) of instruction: %s has a null pointer "
              "parent",
              i, instruction->operand_count(), instruction->name());
        }
        if (operand->parent() != instruction->parent()) {
          return Internal(
              "Operand %d (%s) of instruction %s is in a different "
              "computation: %s vs %s",
              i, operand->name(), instruction->name(),
              operand->parent() ? operand->parent()->name() : "(null)",
              instruction->parent()->name());
        }
      }
    }
  }
  return absl::OkStatus();
}

namespace {

// Checks if the given two instructions share the same channel id.
absl::Status CheckSameChannel(const HloInstruction* instr1,
                              const HloInstruction* instr2) {
  if (instr1->channel_id() != instr2->channel_id()) {
    return Internal(
        "Expected to have the same channel id, actual channel ids are: %s "
        "(%d), %s (%d)",
        instr1->ToString(), instr1->channel_id().value_or(-1),
        instr2->ToString(), instr2->channel_id().value_or(-1));
  }
  return absl::OkStatus();
}

// Checks if the given two instructions have the same is_host_transfer attribute
// value. Instructions must be send/recv instructions or their 'done' variant.
absl::Status CheckSameIsHostTransfer(const HloInstruction* instr1,
                                     const HloInstruction* instr2) {
  const HloSendRecvInstruction* send_recv1 =
      DynCast<const HloSendRecvInstruction>(instr1);
  const HloSendRecvInstruction* send_recv2 =
      DynCast<const HloSendRecvInstruction>(instr2);
  TF_RET_CHECK(send_recv1 != nullptr);
  TF_RET_CHECK(send_recv2 != nullptr);
  if (send_recv1->is_host_transfer() != send_recv2->is_host_transfer()) {
    return Internal(
        "Expected instructions to have the same is-host-transfer property: "
        "%s, "
        "%s ",
        instr1->ToString(), instr2->ToString());
  }
  return absl::OkStatus();
}

absl::Status VerifySingleUser(
    const HloInstruction* instruction,
    const absl::flat_hash_set<HloOpcode>& expected_users) {
  // Ignore "control_dep" custom calls.
  std::vector<const HloInstruction*> real_users;
  for (const HloInstruction* user : instruction->users()) {
    if (user->IsCustomCall("control_dep")) {
      continue;
    }
    real_users.push_back(user);
  }

  TF_RET_CHECK(real_users.size() == 1)
      << "The " << instruction->opcode()
      << " instruction requires one consumer, found " << real_users.size();

  const HloInstruction* user = real_users.front();
  TF_RET_CHECK(expected_users.contains(user->opcode()) ||
               user->IsAllowedAsyncIntermediary())
      << "The consumer of a " << instruction->opcode()
      << " instruction needs to be one of ("
      << absl::StrJoin(expected_users, ", ",
                       [](std::string* out, HloOpcode opcode) {
                         absl::StrAppend(out, HloOpcodeString(opcode));
                       })
      << "), found " << user->opcode();
  return absl::OkStatus();
}

absl::Status VerifySingleOperand(
    const HloInstruction* instruction,
    const std::vector<HloOpcode>& expected_operands) {
  TF_RET_CHECK(instruction->operands().size() == 1)
      << "The " << instruction->opcode()
      << " instruction requires one operand, found "
      << instruction->operand_count();

  const HloInstruction* operand = instruction->operand(0);
  const HloInstruction* producer =
      hlo_instruction_utils::async::FindAsyncProducer(operand);
  bool matches = absl::c_linear_search(expected_operands, operand->opcode()) ||
                 (producer != nullptr &&
                  absl::c_linear_search(expected_operands, producer->opcode()));
  TF_RET_CHECK(matches) << "The operand of a " << instruction->opcode()
                        << " instruction needs to be "
                        << absl::StrJoin(
                               expected_operands, " or ",
                               [](std::string* out, HloOpcode opcode) {
                                 absl::StrAppend(out, HloOpcodeString(opcode));
                               })
                        << ", found " << operand->opcode();
  return absl::OkStatus();
}

bool IsCarriedAcrossWhileLoop(const HloInstruction* async_op) {
  absl::flat_hash_set<const HloInstruction*> visited;
  std::vector<const HloInstruction*> worklist = {async_op};
  while (!worklist.empty()) {
    const HloInstruction* instr = worklist.back();
    worklist.pop_back();
    if (instr == nullptr || !visited.insert(instr).second) {
      continue;
    }
    const HloComputation* comp = instr->parent();
    if (comp != nullptr && instr == comp->root_instruction()) {
      for (const HloInstruction* caller : comp->caller_instructions()) {
        if (caller->opcode() == HloOpcode::kWhile &&
            caller->while_body() == comp) {
          return true;
        }
        if (caller->opcode() == HloOpcode::kCall ||
            caller->opcode() == HloOpcode::kConditional) {
          worklist.push_back(caller);
        }
      }
    }
    for (const HloInstruction* user : instr->users()) {
      if (user->opcode() == HloOpcode::kWhile) {
        return true;
      }
      if (user->opcode() == HloOpcode::kAsyncUpdate ||
          user->opcode() == HloOpcode::kTuple ||
          user->opcode() == HloOpcode::kGetTupleElement ||
          user->opcode() == HloOpcode::kOptimizationBarrier ||
          user->opcode() == HloOpcode::kCall ||
          user->opcode() == HloOpcode::kConditional) {
        worklist.push_back(user);
      }
    }
  }
  return false;
}

// Checks asynchronous instruction pairs.
absl::Status VerifyAsynchronousInstructionPairs(const HloModule& module) {
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      for (int i = 0; i < instruction->operand_count(); ++i) {
        const HloInstruction* operand = instruction->operand(i);
        if (operand->opcode() == HloOpcode::kAsyncStart ||
            operand->opcode() == HloOpcode::kAsyncUpdate) {
          if (instruction->opcode() == HloOpcode::kAsyncUpdate ||
              instruction->opcode() == HloOpcode::kAsyncDone) {
            if (i != 0) {
              return Internal(
                  "Async instruction %s used as operand %d of %s. "
                  "Async instructions can only be used as the first operand of "
                  "async-update or async-done.",
                  operand->name(), i, instruction->name());
            }
          } else if (instruction->opcode() != HloOpcode::kTuple &&
                     instruction->opcode() != HloOpcode::kGetTupleElement &&
                     instruction->opcode() != HloOpcode::kWhile &&
                     instruction->opcode() != HloOpcode::kCall &&
                     instruction->opcode() != HloOpcode::kConditional &&
                     instruction->opcode() != HloOpcode::kOptimizationBarrier &&
                     !instruction->IsAllowedAsyncIntermediary()) {
            return Internal(
                "Async instruction %s used as operand %d of %s. "
                "Async instructions can only be used as operands of "
                "async-update, async-done, control flow, or tuple "
                "instructions.",
                operand->name(), i, instruction->name());
          }
        }
      }
      switch (instruction->opcode()) {
        case HloOpcode::kAllReduceStart: {
          ABSL_RETURN_IF_ERROR(
              VerifySingleUser(instruction, {HloOpcode::kAllReduceDone}));
          break;
        }
        case HloOpcode::kAllReduceDone: {
          ABSL_RETURN_IF_ERROR(
              VerifySingleOperand(instruction, {HloOpcode::kAllReduceStart}));
          break;
        }
        case HloOpcode::kAllGatherStart: {
          ABSL_RETURN_IF_ERROR(
              VerifySingleUser(instruction, {HloOpcode::kAllGatherDone}));
          break;
        }
        case HloOpcode::kAllGatherDone: {
          ABSL_RETURN_IF_ERROR(
              VerifySingleOperand(instruction, {HloOpcode::kAllGatherStart}));
          break;
        }
        case HloOpcode::kCopyStart: {
          ABSL_RETURN_IF_ERROR(
              VerifySingleUser(instruction, {HloOpcode::kCopyDone}));
          break;
        }
        case HloOpcode::kCopyDone: {
          ABSL_RETURN_IF_ERROR(
              VerifySingleOperand(instruction, {HloOpcode::kCopyStart}));
          break;
        }
        case HloOpcode::kCollectivePermuteStart: {
          ABSL_RETURN_IF_ERROR(VerifySingleUser(
              instruction, {HloOpcode::kCollectivePermuteDone}));
          break;
        }
        case HloOpcode::kCollectivePermuteDone: {
          ABSL_RETURN_IF_ERROR(VerifySingleOperand(
              instruction, {HloOpcode::kCollectivePermuteStart}));
          break;
        }
        case HloOpcode::kSend: {
          // If the instruction is kSend or kRecv, it can have no users if and
          // only if it is wrapped in an async call.
          if (instruction->IsRoot() &&
              instruction->parent()->IsAsyncComputation()) {
            break;
          }
          ABSL_RETURN_IF_ERROR(VerifySingleUser(
              instruction, {HloOpcode::kSendDone, HloOpcode::kTuple}));
          break;
        }
        case HloOpcode::kSendDone: {
          ABSL_RETURN_IF_ERROR(VerifySingleOperand(
              instruction, {HloOpcode::kSend, HloOpcode::kGetTupleElement}));
          break;
        }
        case HloOpcode::kRecv: {
          // If the instruction is kSend or kRecv, it can have no users if and
          // only if it is wrapped in an async call.
          if (instruction->IsRoot() &&
              instruction->parent()->IsAsyncComputation()) {
            break;
          }
          ABSL_RETURN_IF_ERROR(VerifySingleUser(
              instruction, {HloOpcode::kRecvDone, HloOpcode::kTuple}));
          break;
        }
        case HloOpcode::kRecvDone: {
          ABSL_RETURN_IF_ERROR(VerifySingleOperand(
              instruction, {HloOpcode::kRecv, HloOpcode::kGetTupleElement}));
          break;
        }
        default:
          break;
      }
    }
  }

  // Verify pairing of asynchronous instructions.
  std::vector<const HloInstruction*> async_starts;
  std::vector<const HloInstruction*> async_updates;
  std::vector<const HloInstruction*> async_dones;

  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kAsyncStart) {
        async_starts.push_back(instruction);
      } else if (instruction->opcode() == HloOpcode::kAsyncUpdate) {
        async_updates.push_back(instruction);
      } else if (instruction->opcode() == HloOpcode::kAsyncDone) {
        async_dones.push_back(instruction);
      }
    }
  }

  absl::flat_hash_map<const HloInstruction*, const HloInstruction*>
      start_to_done;
  absl::flat_hash_set<const HloInstruction*> visited_updates;

  for (const HloInstruction* async_done : async_dones) {
    if (async_done->operand_count() != 1) {
      return Internal("async-done %s must have exactly one operand",
                      async_done->name());
    }
    const HloInstruction* current = async_done;
    const HloInstruction* producer =
        hlo_instruction_utils::async::FindAsyncProducer(current->operand(0));

    while (producer != nullptr &&
           producer->opcode() == HloOpcode::kAsyncUpdate) {
      if (producer->operand_count() < 1) {
        return Internal("async-update %s must have at least one operand",
                        producer->name());
      }
      if (!visited_updates.insert(producer).second) {
        return Internal("Async update %s is part of multiple chains or a cycle",
                        producer->name());
      }
      current = producer;
      producer =
          hlo_instruction_utils::async::FindAsyncProducer(current->operand(0));
    }

    if (producer == nullptr) {
      return Internal("Async done %s does not trace back to an async start",
                      async_done->name());
    }

    if (producer->opcode() != HloOpcode::kAsyncStart) {
      return Internal("Async done %s traces back to non-start async op %s",
                      async_done->name(), producer->name());
    }

    auto [it, inserted] = start_to_done.emplace(producer, async_done);
    if (!inserted) {
      return Internal(
          "Async start %s is matched by multiple async done instructions: %s "
          "and %s",
          producer->name(), it->second->name(), async_done->name());
    }
  }

  for (const HloInstruction* async_start : async_starts) {
    if (!start_to_done.contains(async_start) &&
        !IsCarriedAcrossWhileLoop(async_start)) {
      return Internal("Async start %s has no matching async done",
                      async_start->name());
    }
  }

  for (const HloInstruction* async_update : async_updates) {
    if (!visited_updates.contains(async_update) &&
        !IsCarriedAcrossWhileLoop(async_update)) {
      return Internal("Orphan async update %s found", async_update->name());
    }
  }

  return absl::OkStatus();
}

enum class DfaState { kNoExpectation, kExpectSend, kExpectRecv };

// Checks that the send/recv instructions in the module do not deadlock. This is
// only done on scheduled modules and is specific to device-to-device
// communications on GPU. At a high level, we want to check that:
// 1. no collectives are scheduled between a matching pair of send and recv
// 2. no two send instructions are scheduled in a row
// 3. no two recv instructions are scheduled in a row
// 4. the program does not terminate with a dangling send or recv
absl::Status VerifyNoConflictingSourceTargetPairs(
    const HloInstruction* instruction, SourceTargetPairs source_target_pairs) {
  // Check for cycles
  if (collective_permute_cycle::HasCycles(source_target_pairs)) {
    return Internal(
        "Expected send and recv instructions to have non-cyclical "
        "source-target pairs, but found %s",
        instruction->ToString());
  }
  // Check for duplicate sources and targets
  if (HasDuplicateSourcesOrTargets(source_target_pairs)) {
    return Internal(
        "Expected send and recv instructions to have unique source and target "
        "pairs, but found %s",
        instruction->ToString());
  }
  return absl::OkStatus();
}

// Checks that the given instruction
// (1) does not contain a cycle
// (2) does not form a cycle with any of the instructions in the provided set
// (3) does not have duplicate sources or targets
// (4) does not contain duplicate sources or targets with any of the
//     instructions in the provided set
// If all 4 checks pass, insert the instruction into the provided set of
// instructions
template <typename T>
absl::Status VerifyNoConflictingSendOrRecv(
    const T* instruction, absl::flat_hash_set<const T*>& instructions) {
  ABSL_ASSIGN_OR_RETURN(SourceTargetPairs source_target_pairs_array,
                   SourceTargetPairs::FromInstruction(instruction));
  for (const T* existing_instruction : instructions) {
    ABSL_ASSIGN_OR_RETURN(SourceTargetPairs existing_source_target_pairs_array,
                     SourceTargetPairs::FromInstruction(existing_instruction));
    ABSL_RETURN_IF_ERROR(VerifyNoConflictingSourceTargetPairs(
        existing_instruction,
        SourceTargetPairs::Join(source_target_pairs_array,
                                existing_source_target_pairs_array)));
  }
  instructions.insert(instruction);
  return absl::OkStatus();
}

template <typename T>
absl::StatusOr<bool> ShouldSkipDeadlockCheck(const T* instruction) {
  if (instruction->is_host_transfer()) {
    return true;
  }
  // TODO: b/441088186 - update static analyzer logic to also handle
  // instructions annotated with _xla_send_recv_pipeline
  // For now we will skip checks for instructions annotated with
  // _xla_send_recv_pipeline, since they introduce extra constraints that have
  // not been modeled by this function.
  if (instruction->has_frontend_attribute(kSendRecvPipelineAttr)) {
    return true;
  }
  // Check that the instruction itself does not have conflicting
  // source-target pairs.
  ABSL_ASSIGN_OR_RETURN(SourceTargetPairs source_target_pairs_array,
                   SourceTargetPairs::FromInstruction(instruction));
  ABSL_RETURN_IF_ERROR(VerifyNoConflictingSourceTargetPairs(
      instruction, source_target_pairs_array));
  return false;
}

// Finds a matching instruction (Send or Recv) for the given instruction in the
// provided set of candidates. Matching is based on the
// kSendRecvSourceTargetPairsAttr.
template <typename T, typename U>
const U* FindMatchingInstruction(
    const T* instruction, const absl::flat_hash_set<const U*>& candidates) {
  auto it = instruction->frontend_attributes().map().find(
      kSendRecvSourceTargetPairsAttr);
  if (it == instruction->frontend_attributes().map().end()) {
    return nullptr;  // Should not happen based on checks in caller
  }
  const std::string& source_target_pairs = it->second;

  for (const U* candidate : candidates) {
    auto candidate_it = candidate->frontend_attributes().map().find(
        kSendRecvSourceTargetPairsAttr);
    if (candidate_it != candidate->frontend_attributes().map().end() &&
        candidate_it->second == source_target_pairs) {
      return candidate;
    }
  }
  return nullptr;
}

absl::Status CheckDeadlocksForSend(
    const HloSendInstruction* send, DfaState& current_state,
    absl::flat_hash_set<const HloSendInstruction*>& pending_send_instructions,
    absl::flat_hash_set<const HloRecvInstruction*>& pending_recv_instructions) {
  ABSL_ASSIGN_OR_RETURN(bool skip, ShouldSkipDeadlockCheck(send));
  if (skip) {
    return absl::OkStatus();
  }
  switch (current_state) {
    case DfaState::kNoExpectation:
      pending_send_instructions.insert(send);
      current_state = DfaState::kExpectRecv;
      break;
    case DfaState::kExpectRecv:
      if (!VerifyNoConflictingSendOrRecv(send, pending_send_instructions)
               .ok()) {
        return Internal("Expected recv, but found %s", send->ToString());
      }
      break;
    case DfaState::kExpectSend:
      const HloRecvInstruction* recv =
          FindMatchingInstruction(send, pending_recv_instructions);
      if (recv != nullptr) {
        pending_recv_instructions.erase(recv);
        if (pending_recv_instructions.empty()) {
          current_state = DfaState::kNoExpectation;
        }
      } else {
        // We couldn't find a matching recv instruction, so we will put this
        // send in the set of unmatched send instructions.
        pending_send_instructions.insert(send);
      }
      break;
  }
  return absl::OkStatus();
}

absl::Status CheckDeadlocksForRecv(
    const HloRecvInstruction* recv, DfaState& current_state,
    absl::flat_hash_set<const HloSendInstruction*>& send_instructions,
    absl::flat_hash_set<const HloRecvInstruction*>& recv_instructions) {
  ABSL_ASSIGN_OR_RETURN(bool skip, ShouldSkipDeadlockCheck(recv));
  if (skip) {
    return absl::OkStatus();
  }
  switch (current_state) {
    case DfaState::kNoExpectation:
      recv_instructions.insert(recv);
      current_state = DfaState::kExpectSend;
      break;
    case DfaState::kExpectSend:
      if (!VerifyNoConflictingSendOrRecv(recv, recv_instructions).ok()) {
        return Internal("Expected send, but found %s", recv->ToString());
      }
      break;
    case DfaState::kExpectRecv:
      const HloSendInstruction* send =
          FindMatchingInstruction(recv, send_instructions);
      if (send != nullptr) {
        send_instructions.erase(send);
        if (send_instructions.empty()) {
          current_state = DfaState::kNoExpectation;
        }
      } else {
        // We couldn't find a matching send instruction, so we will put this
        // recv in the set of unmatched recv instructions.
        recv_instructions.insert(recv);
      }
      break;
  }
  return absl::OkStatus();
}

absl::Status CheckDeadlocksForOtherCollectives(
    const HloInstruction* instruction, DfaState& current_state,
    absl::flat_hash_set<const HloSendInstruction*>& send_instructions,
    absl::flat_hash_set<const HloRecvInstruction*>& recv_instructions) {
  switch (current_state) {
    case DfaState::kExpectSend:
    case DfaState::kExpectRecv:
      // We have some left-over unmatched send or recv instructions.
      if (!send_instructions.empty() || !recv_instructions.empty()) {
        return Internal(
            "Expected send and recv instructions to have the same "
            "source-target pairs, but could not match some "
            "instructions. Introducing the following instruction will "
            "cause a deadlock:\n%s",
            instruction->ToString());
      }
      return Internal("Expected send or recv, but found %s",
                      instruction->ToString());
    default:
      break;
  }
  return absl::OkStatus();
}

bool IsOtherCollective(const HloInstruction* instruction) {
  switch (instruction->opcode()) {
    case HloOpcode::kAllGather:
    case HloOpcode::kAllReduce:
    case HloOpcode::kAllToAll:
    case HloOpcode::kRaggedAllToAll:
    case HloOpcode::kCollectivePermute:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kCollectiveBroadcast:
      return true;
    default:
      return false;
  }
}

absl::Status CheckPendingSendRecvDeadlocks(
    absl::flat_hash_set<const HloSendInstruction*>& send_instructions,
    absl::flat_hash_set<const HloRecvInstruction*>& recv_instructions) {
  if (recv_instructions.empty() && !send_instructions.empty()) {
    return Internal("Expected recv to match send");
  }
  if (send_instructions.empty() && !recv_instructions.empty()) {
    return Internal("Expected send to match recv");
  }
  std::string last_checked_instructions = "";
  for (const HloSendInstruction* send_instruction : send_instructions) {
    const HloRecvInstruction* recv_instruction =
        FindMatchingInstruction(send_instruction, recv_instructions);
    if (recv_instruction != nullptr) {
      recv_instructions.erase(recv_instruction);
    } else {
      absl::StrAppend(&last_checked_instructions, send_instruction->ToString(),
                      ",");
    }
  }
  for (const HloRecvInstruction* recv_instruction : recv_instructions) {
    const HloSendInstruction* send_instruction =
        FindMatchingInstruction(recv_instruction, send_instructions);
    if (send_instruction != nullptr) {
      send_instructions.erase(send_instruction);
    } else {
      absl::StrAppend(&last_checked_instructions, recv_instruction->ToString(),
                      ",");
    }
  }
  if (!last_checked_instructions.empty()) {
    return Internal("Deadlock detected. Last checked instructions: %s",
                    last_checked_instructions);
  }
  return absl::OkStatus();
}

absl::Status VerifyNoCollectiveDeadlocksRecursive(
    const HloComputation* computation, DfaState& current_state,
    absl::flat_hash_set<const HloSendInstruction*>& send_instructions,
    absl::flat_hash_set<const HloRecvInstruction*>& recv_instructions) {
  for (const HloInstruction* instruction : computation->instructions()) {
    if (instruction->called_computations().empty()) {
      if (instruction->opcode() == HloOpcode::kSend) {
        ABSL_RETURN_IF_ERROR(CheckDeadlocksForSend(
            DynCast<HloSendInstruction>(instruction), current_state,
            send_instructions, recv_instructions));
      } else if (instruction->opcode() == HloOpcode::kRecv) {
        ABSL_RETURN_IF_ERROR(CheckDeadlocksForRecv(
            DynCast<HloRecvInstruction>(instruction), current_state,
            send_instructions, recv_instructions));
      } else if (IsOtherCollective(instruction)) {
        ABSL_RETURN_IF_ERROR(CheckDeadlocksForOtherCollectives(
            instruction, current_state, send_instructions, recv_instructions));
      } else {
        continue;
      }
    } else {
      for (const HloComputation* computation :
           instruction->called_computations()) {
        // special handling for grouped multi-op async collectives
        if (computation->IsAsyncComputation() &&
            !computation->CanExpandIntoSingleInstruction()) {
          // Reset the state machine for async-grouped send and recv. This block
          // essentially calls the main VerifyNoCollectiveDeadlocks function
          // on the async computation without recursion. This is necessary for
          // async-wrapped send and recv instructions that are sandwiched in
          // between partially pipelined collectives.
          DfaState async_comp_current_state = DfaState::kNoExpectation;
          absl::flat_hash_set<const HloSendInstruction*>
              async_comp_send_instructions;
          absl::flat_hash_set<const HloRecvInstruction*>
              async_comp_recv_instructions;
          ABSL_RETURN_IF_ERROR(VerifyNoCollectiveDeadlocksRecursive(
              computation, async_comp_current_state,
              async_comp_send_instructions, async_comp_recv_instructions));
          if (current_state != DfaState::kNoExpectation) {
            ABSL_RETURN_IF_ERROR(CheckPendingSendRecvDeadlocks(
                async_comp_send_instructions, async_comp_recv_instructions));
          }
        } else {
          // normal case
          ABSL_RETURN_IF_ERROR(VerifyNoCollectiveDeadlocksRecursive(
              computation, current_state, send_instructions,
              recv_instructions));
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::Status VerifyNoCollectiveDeadlocks(const HloModule& module) {
  DfaState current_state = DfaState::kNoExpectation;
  absl::flat_hash_set<const HloSendInstruction*> send_instructions;
  absl::flat_hash_set<const HloRecvInstruction*> recv_instructions;
  ABSL_RETURN_IF_ERROR(VerifyNoCollectiveDeadlocksRecursive(
      module.entry_computation(), current_state, send_instructions,
      recv_instructions));
  if (current_state != DfaState::kNoExpectation) {
    ABSL_RETURN_IF_ERROR(
        CheckPendingSendRecvDeadlocks(send_instructions, recv_instructions));
  }
  return absl::OkStatus();
}

// Checks that the asynchronous computation only has a root and parameter
// instructions.
absl::Status VerifyAsyncComputation(const HloComputation* async_computation) {
  if (!async_computation->CanExpandIntoSingleInstruction()) {
    return FailedPrecondition(
        "Asynchronous computation %s expected to contain only the root and "
        "parameter instructions.",
        async_computation->name());
  }
  return absl::OkStatus();
}

// Checks that AllReduce instructions in the module are either all layout
// constrained or all unconstrained.
absl::Status VerifyLayoutConstrainedAllReduce(const HloModule& module) {
  const HloAllReduceInstruction* reference = nullptr;
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      if ((instruction->opcode() != HloOpcode::kAllReduce) &&
          (instruction->opcode() != HloOpcode::kAllReduceStart)) {
        continue;
      }
      auto all_reduce = DynCast<HloAllReduceInstruction>(instruction);
      if (!reference) {
        reference = all_reduce;
      }
      if (reference->constrain_layout() != all_reduce->constrain_layout()) {
        return FailedPrecondition(
            "HloModule has a mix of layout constrained and unconstrained "
            "AllReduce instructions.");
      }
    }
  }
  return absl::OkStatus();
}

namespace {
std::string FormatShapeIndexValidationError(
    const HloInstruction* instruction,
    const absl::flat_hash_set<ShapeIndex>& shape_leaf_indices,
    const absl::flat_hash_set<ShapeIndex>& ov_leaf_indices) {
  std::vector<ShapeIndex> shape_only;
  std::vector<ShapeIndex> ov_only;
  for (const auto& idx : shape_leaf_indices) {
    if (!ov_leaf_indices.contains(idx)) {
      shape_only.push_back(idx);
    }
  }
  for (const auto& idx : ov_leaf_indices) {
    if (!shape_leaf_indices.contains(idx)) {
      ov_only.push_back(idx);
    }
  }
  std::sort(shape_only.begin(), shape_only.end());
  std::sort(ov_only.begin(), ov_only.end());
  auto shape_index_formatter = [](std::string* out, const ShapeIndex& i) {
    absl::StrAppend(out, i.ToString());
  };
  std::string module_info = "";
  if (instruction->GetModule() != nullptr) {
    module_info =
        absl::StrCat("Module: ", instruction->GetModule()->name(), "\n");
  }
  return absl::StrFormat(
      "Mismatched tuple structure in shape and original value.\n%s"
      "Shape indices in shape only: {%s}\nShape indices in "
      "original value only: {%s}\n"
      "Instruction: %s\n",
      module_info, absl::StrJoin(shape_only, ", ", shape_index_formatter),
      absl::StrJoin(ov_only, ", ", shape_index_formatter),
      instruction->ToString());
}

}  // namespace

// Verifies that the original value has the same tuple structure as the
// instruction shape.
absl::Status VerifyOriginalValue(const HloModule& module) {
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      if (instruction->original_value()) {
        const auto& shape = instruction->shape();
        const auto& original_value = instruction->original_value();
        if (original_value->is_synthetic_call()) {
          continue;
        }
        absl::flat_hash_set<ShapeIndex> shape_leaf_indices;
        ShapeUtil::ForEachLeafShape(
            shape, [&](const Shape& /*subshape*/, const ShapeIndex& index) {
              shape_leaf_indices.insert(index);
            });

        absl::flat_hash_set<ShapeIndex> ov_leaf_indices;
        for (const auto& [index, value] : original_value->original_arrays()) {
          ov_leaf_indices.insert(index);
        }

        if (shape_leaf_indices != ov_leaf_indices) {
          return Internal(
              "%s", FormatShapeIndexValidationError(
                        instruction, shape_leaf_indices, ov_leaf_indices));
        }
      }
    }
  }
  return absl::OkStatus();
}

// Verifies that each CrossProgramPrefetch references a valid entry computation
// parameter and a valid non-tuple subshape index.
absl::Status VerifyCrossProgramPrefetches(const HloModule& module) {
  const HloComputation* entry = module.entry_computation();
  if (entry == nullptr) {
    return InvalidArgument("Module %s has no entry computation.",
                           module.name());
  }
  for (const auto& [parameter, index, alt_memory_offset] :
       module.CrossProgramPrefetches()) {
    ABSL_RETURN_IF_ERROR(
        HloModule::ValidateCrossProgramPrefetch(*entry, parameter, index));
  }
  return absl::OkStatus();
}

// Checks various invariants of channel instructions (send/recv and
// collectives).
absl::Status VerifyChannels(const HloModule& module,
                            const HloVerifierOpts& opts) {
  // 1) Send/recv instruction must have a unique user. If it is the
  // corresponding send-done/recv-done operation, channel IDs must match.
  // 2) Host-transfer send/recv instructions that use the same channel must be
  // exactly the same up to having different operands (but the operands must
  // still have the same shapes).
  absl::flat_hash_map<int64_t, std::vector<const HloSendRecvInstruction*>>
      channel_to_host_transfer_send_recv_instructions;
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      auto send_recv_instr = DynCast<HloSendRecvInstruction>(instruction);
      if (!send_recv_instr || !send_recv_instr->channel_id()) {
        continue;
      }

      switch (instruction->opcode()) {
        case HloOpcode::kSend:
        case HloOpcode::kRecv: {
          if (send_recv_instr->is_host_transfer() &&
              send_recv_instr->channel_id().has_value()) {
            channel_to_host_transfer_send_recv_instructions
                [send_recv_instr->channel_id().value()]
                    .push_back(send_recv_instr);
          }
          // If the instruction is kSend or kRecv, it can have no users if and
          // only if it is wrapped in an async call.
          if (instruction->IsRoot() &&
              instruction->parent()->IsAsyncComputation()) {
            break;
          }
          TF_RET_CHECK(instruction->users().size() == 1);
          auto done_opcode = instruction->opcode() == HloOpcode::kSend
                                 ? HloOpcode::kSendDone
                                 : HloOpcode::kRecvDone;
          const HloInstruction* done = instruction->users().front();
          if (done->opcode() == done_opcode) {
            ABSL_RETURN_IF_ERROR(CheckSameChannel(instruction, done));
            ABSL_RETURN_IF_ERROR(CheckSameIsHostTransfer(instruction, done));
          }
          break;
        }
        case HloOpcode::kSendDone:
        case HloOpcode::kRecvDone:
          TF_RET_CHECK(instruction->operands().size() == 1);
          break;
        default:
          break;
      }
    }
  }

  for (const auto& [channel, send_recv_instructions] :
       channel_to_host_transfer_send_recv_instructions) {
    if (send_recv_instructions.size() > 1) {
      const HloSendRecvInstruction* reference = send_recv_instructions[0];
      for (const HloSendRecvInstruction* send_recv_instruction :
           send_recv_instructions) {
        auto eq_operand_shapes = [](const HloInstruction* a,
                                    const HloInstruction* b) {
          return ShapeUtil::Equal(a->shape(), b->shape());
        };
        if (!reference->Identical(*send_recv_instruction, eq_operand_shapes)) {
          return Internal(
              "Host-transfer send/recv instructions that use the same channel "
              "must be identical up to having different operands. Found "
              "different instructions with the same channel ID: \n%s \nvs "
              "\n%s.",
              reference->ToString(), send_recv_instruction->ToString());
        }
      }
    }
  }
  return absl::OkStatus();
}

// CHECKs various invariants of a fusion instruction.
absl::Status CheckFusionInstruction(HloInstruction* fusion) {
  // The parent fusion instruction of the fusion computation must be 'fusion'.
  HloComputation* fused_computation = fusion->fused_instructions_computation();
  if (fusion != fused_computation->FusionInstruction()) {
    return Internal(
        "Instruction of fused computation does not match expected "
        "instruction "
        "%s.",
        fusion->ToString());
  }

  // Fused root instruction and fused parameters must all be owned by the
  // fusion computation.
  bool root_owned = false;
  const auto& fused_parameters = fusion->fused_parameters();
  const HloInstruction* fused_root = fusion->fused_expression_root();
  std::vector<bool> parameter_owned(fused_parameters.size(), false);
  for (auto* instruction : fused_computation->instructions()) {
    if (fused_root == instruction) {
      if (root_owned) {
        return Internal("Root appears more than once in %s.",
                        fusion->ToString());
      }
      root_owned = true;
    }
    for (int i = 0; i < fused_parameters.size(); ++i) {
      if (fused_parameters[i] == instruction) {
        if (parameter_owned[i]) {
          return Internal("Parameter appears more than once in %s.",
                          fusion->ToString());
        }
        parameter_owned[i] = true;
      }
    }
  }
  if (!root_owned) {
    return Internal("Root not found in computation of %s.", fusion->ToString());
  }
  // Make sure all the parameter_owned entries are set
  for (int i = 0; i < parameter_owned.size(); i++) {
    if (!parameter_owned[i]) {
      return Internal("Parameter %d not found in computation of %s.", i,
                      fusion->ToString());
    }
  }

  // Fused root must have no users.
  if (fused_root->user_count() != 0) {
    return Internal("Root of %s may not have users.", fusion->ToString());
  }

  // All uses of fused instructions must be in the fusion computation, and
  // every non-root instruction must have at least one use.
  for (auto* instruction :
       fusion->fused_instructions_computation()->instructions()) {
    if (instruction != fused_root) {
      if (instruction->user_count() == 0 &&
          !instruction->HasSideEffectNoRecurse()) {
        return Internal("Non-root instruction %s in %s must have users.",
                        instruction->ToString(), fusion->ToString());
      }
      for (auto& user : instruction->users()) {
        if (fused_computation != user->parent()) {
          return Internal(
              "Non-root instruction %s in %s may not have external users.",
              instruction->ToString(), fusion->ToString());
        }
      }
    }
  }

  // Fused parameter instructions must be numbered contiguously and match up
  // (shapes equal) with their respective operand.
  CHECK_GE(fusion->operands().size(), fused_parameters.size());
  std::vector<bool> parameter_numbers(fused_parameters.size(), false);
  for (auto fused_param : fused_parameters) {
    int64_t param_no = fused_param->parameter_number();
    if (param_no < 0) {
      return Internal("Unexpected negative parameter number %d in %s.",
                      param_no, fusion->ToString());
    }
    if (param_no >= fused_parameters.size()) {
      return Internal(
          "Unexpected parameter number %d in %s: higher then number of "
          "parameters %lu.",
          param_no, fusion->ToString(), fused_parameters.size());
    }
    if (parameter_numbers[param_no]) {
      return Internal(
          "Did not expect parameter number %d more than once in %s.", param_no,
          fusion->ToString());
    }
    parameter_numbers[param_no] = true;
  }
  // Make sure all the parameter_numbers entries were seen.
  for (int i = 0; i < parameter_numbers.size(); i++) {
    if (!parameter_numbers[i]) {
      return Internal("Did not see parameter number %d in %s.", i,
                      fusion->ToString());
    }
  }

  TF_RET_CHECK(fusion->called_computations() ==
               absl::Span<HloComputation* const>(
                   {fusion->fused_instructions_computation()}))
      << "Fusion HLO calls computations other than the "
         "fused_instructions_computation: "
      << fusion->ToString() << " fusion->fused_instructions_computation(): "
      << fusion->fused_instructions_computation()->ToString()
      << " fusion->called_computations(): "
      << ComputationsToString(fusion->called_computations());

  for (const auto& fused : fusion->fused_instructions()) {
    TF_RET_CHECK(fused->parent() == fusion->fused_instructions_computation())
        << "Fused HLO was missing a parent: " << fused->ToString()
        << " parent: " << fused->parent()
        << " computation: " << fusion->parent();
  }

  // TODO(b/65423525): We'd like to check that all operands are distinct.
  // This is currently disabled due to the invariant being violated by
  // multi-output fusion.
  return absl::OkStatus();
}

// Checks that the operand shapes are compatible to the output shape, i.e.,
// that there are no implicit broadcasts.
absl::Status CheckElementwiseInstruction(HloInstruction* instruction) {
  const Shape& out_shape = instruction->shape();
  for (HloInstruction* operand : instruction->operands()) {
    const Shape& operand_shape = operand->shape();
    if (!ShapeUtil::CompatibleIgnoringElementType(operand_shape, out_shape)) {
      return FailedPrecondition(
          "Implicit broadcast is not allowed in HLO."
          "Found different shapes for instruction %s.\n"
          "output: %s\noperand: %s\n",
          HloOpcodeString(instruction->opcode()),
          ShapeUtil::HumanString(out_shape),
          ShapeUtil::HumanString(operand_shape));
    }
  }

  if (auto* comparison = DynCast<HloCompareInstruction>(instruction)) {
    const Shape& operand_shape = comparison->operand(0)->shape();
    PrimitiveType operand_element_type = operand_shape.element_type();
    if (primitive_util::IsIntegralType(operand_element_type) ||
        operand_element_type == PRED) {
      if (comparison->order() != ComparisonOrder::kTotal) {
        return FailedPrecondition(
            "Expected comparison order %s for integral/pred operand, but got "
            "%s.\noperand: %s\n",
            ComparisonOrderToShortString(ComparisonOrder::kTotal),
            ComparisonOrderToShortString(comparison->order()),
            ShapeUtil::HumanString(operand_shape));
      }
    }
  }
  return absl::OkStatus();
}

bool IsAsyncBarrierComputation(const HloComputation* computation) {
  return absl::c_all_of(
      computation->instructions(),
      [root = computation->root_instruction()](const HloInstruction* instr) {
        return root == instr || instr->opcode() == HloOpcode::kParameter ||
               instr->opcode() == HloOpcode::kGetTupleElement;
      });
}

int64_t CountWriters(const HloInstruction* inst,
                     absl::Span<const int64_t> shape_index);

// Returns the number of writers for the value produced by the instruction in
// the given shape_index and used by the given user.
//
// An example of a buffer with multiple writers:
//    b1 = b(f32[32]) custom-call(b0),
//      custom_call_target="foo",
//      output_to_operand_aliasing={{}: (0, {})}
//    call1 = b(f32[32]) custom-call(b1),
//      custom_call_target="writer_1",
//      output_to_operand_aliasing={{}: (0, {})},
//    call2 = b(f32[32]) custom-call(b1),
//      custom_call_target="writer_2",
//      output_to_operand_aliasing={{}: (0, {})},
// Returns true if `inst` is an inner or outer cross buffer slice or update
// custom fusion:
// - An inner slice custom fusion whose root is kDynamicUpdateSlice(dst,
//   kDynamicSlice(src, ...), ...), or
// - An outer custom fusion with output_to_operand_aliasing whose root is an
//   inner slice custom fusion or a two element tuple (src_param,
//   inner_slice_fusion).
bool IsCrossBufferSliceCustomFusion(const HloInstruction* inst) {
  if (inst == nullptr || !inst->IsCustomFusion()) {
    return false;
  }
  const HloInstruction* root = inst->fused_expression_root();
  if (root->opcode() == HloOpcode::kDynamicUpdateSlice &&
      root->operand(1)->opcode() == HloOpcode::kDynamicSlice) {
    return true;
  }
  if (inst->output_operand_aliasing().empty()) {
    return false;
  }
  // Unwrap the outer (src_param, inner_slice_fusion) tuple root of a two
  // element tuple gather cross_buffer_slice_fusion and verify that the inner
  // custom fusion updates its destination from a DynamicSlice.
  if (root->opcode() == HloOpcode::kTuple && root->operand_count() == 2 &&
      root->operand(0)->opcode() == HloOpcode::kParameter) {
    root = root->operand(1);
  }
  return root->IsCustomFusion() &&
         root->fused_expression_root()->opcode() ==
             HloOpcode::kDynamicUpdateSlice &&
         root->fused_expression_root()->operand(1)->opcode() ==
             HloOpcode::kDynamicSlice;
}

int64_t CountWritersInUser(const HloInstruction* inst,
                           absl::Span<const int64_t> shape_index,
                           const HloInstruction* user) {
  // For cross buffer slice custom fusions and async-start instructions wrapping
  // them, inspect the called computation's parameter users rather than
  // conservatively assuming the instruction always writes to the buffer. This
  // distinguishes read only buffer accesses (such as async gather) from
  // mutating accesses (such as async scatter), preventing false multiple writer
  // errors.
  if (IsCrossBufferSliceCustomFusion(user) ||
      (user->opcode() == HloOpcode::kAsyncStart &&
       IsCrossBufferSliceCustomFusion(user->async_wrapped_instruction()))) {
    const HloComputation* callee = user->opcode() == HloOpcode::kFusion
                                       ? user->fused_instructions_computation()
                                       : user->async_wrapped_computation();
    int64_t num_writers = 0;
    for (int64_t i = 0; i < user->operand_count(); ++i) {
      if (user->operand(i) == inst) {
        const HloInstruction* param = callee->parameter_instruction(i);
        num_writers += CountWriters(param, shape_index);
      }
    }
    return num_writers;
  }

  // Since conditional branches are mutually exclusive at runtime, a buffer can
  // have at most the maximum number of writers across all branches rather than
  // the sum across branches.
  if (user->opcode() == HloOpcode::kConditional) {
    int64_t max_writers = 0;
    for (int64_t b = 0; b < user->branch_count(); ++b) {
      if (user->operand(b + 1) == inst) {
        const HloComputation* branch = user->branch_computation(b);
        const HloInstruction* param = branch->parameter_instruction(0);
        max_writers = std::max(max_writers, CountWriters(param, shape_index));
      }
    }
    return max_writers;
  }

  if (HloCallableInstruction::ClassOf(user) ||
      user->opcode() == HloOpcode::kWhile ||
      user->opcode() == HloOpcode::kDynamicUpdateSlice) {
    // For HloCallableInstruction, we may overcount here if we will allow
    // a buffer operand not in results.
    //
    // For other case, Without interprocedural analysis, we assume if a buffer
    // is passed into a while loop or dynamic-update-slice, it is written
    // there.
    return 1;
  }

  if (user->opcode() == HloOpcode::kGetTupleElement &&
      user->tuple_index() == shape_index[0]) {
    return CountWriters(user, shape_index.subspan(1));
  }
  if (user->opcode() == HloOpcode::kTuple) {
    if (inst->parent()->root_instruction() == user) {
      // We assume if a buffer is passed into a while-body root, it will be
      // written to.
      if (!inst->parent()->caller_instructions(HloOpcode::kWhile).empty()) {
        return 1;
      }
    } else {
      std::vector<int64_t> new_shape_index;
      new_shape_index.reserve(shape_index.size() + 1);
      new_shape_index.push_back(user->operand_index(inst));
      new_shape_index.insert(new_shape_index.end(), shape_index.begin(),
                             shape_index.end());
      return CountWriters(user, new_shape_index);
    }
  }

  return 0;
}

// Returns the number of writers for the HloValue produced by the instruction in
// the given shape_index. This is to support the verification that a buffer can
// have at most one writer and we may return early when we find more than one
// writers, but we choose not to return early.
int64_t CountWriters(const HloInstruction* inst,
                     absl::Span<const int64_t> shape_index) {
  int64_t num_writers = 0;
  for (const HloInstruction* user : inst->users()) {
    num_writers += CountWritersInUser(inst, shape_index, user);
  }

  return num_writers;
}

// Verifies a buffer result (i.e. HloValue) produced by the given instruction
// can have at most one writer.
absl::Status CheckBufferHasUniqueWriter(const HloInstruction* inst,
                                        const ShapeIndex& result_index) {
  if (CountWriters(inst, result_index) > 1) {
    return InvalidArgument(
        "an HLO buffer value has more than one writers (or unpins): '%s' '%s'",
        inst->ToString(), result_index.ToString());
  }

  return absl::OkStatus();
}

// Verifies all buffer results (i.e. HloValues) produced by the given
// instruction can have at most one writer.
absl::Status CheckBufferHasUniqueWriters(const HloInstruction* inst) {
  return ShapeUtil::ForEachSubshapeWithStatus(
      inst->shape(),
      [&](const Shape& subshape, const ShapeIndex& index) -> absl::Status {
        if (subshape.IsBuffer()) {
          ABSL_RETURN_IF_ERROR(CheckBufferHasUniqueWriter(inst, index));
        }
        return absl::OkStatus();
      });
}

absl::Status VerifyPin(const HloCustomCallInstruction* inst,
                       bool layout_sensitive) {
  if (inst->operand_count() != 1 || !inst->operand(0)->shape().IsArray() ||
      inst->operand(0)->shape().IsBuffer()) {
    return InvalidArgument(
        "custom-call to Pin must have one array non-buffer operand");
  }

  if (!inst->shape().IsBuffer()) {
    return InvalidArgument("custom-call to Pin must have one buffer result");
  }

  if (!xla::Shape::Equal().IgnoreLayout(!layout_sensitive)(
          inst->operand(0)->shape(), inst->shape().buffer_shape())) {
    return InvalidArgument(
        "custom-call to Pin must have the same shape as the operand");
  }

  if (inst->output_to_operand_aliasing().size() != 1) {
    return InvalidArgument(
        "custom-call to Pin must have one output-to-operand aliasing");
  }

  return CheckBufferHasUniqueWriter(inst, {});
}

absl::Status VerifyCreateBuffer(const HloInstruction* inst) {
  if (inst->operand_count() != 0) {
    return InvalidArgument("custom-call to CreateBuffer can't have an operand");
  }

  if (!inst->shape().IsBuffer()) {
    return InvalidArgument(
        "custom-call to CreateBuffer must have one buffer result");
  }

  return CheckBufferHasUniqueWriter(inst, {});
}

absl::Status VerifyUnpin(const HloCustomCallInstruction* inst,
                         bool layout_sensitive) {
  if (inst->operand_count() != 1 || !inst->operand(0)->shape().IsBuffer()) {
    return InvalidArgument("custom-call to Unpin must have one buffer operand");
  }

  if (!inst->shape().IsArray() || inst->shape().IsBuffer()) {
    return InvalidArgument(
        "custom-call to Unpin must have one array non-buffer result");
  }

  if (!xla::Shape::Equal().IgnoreLayout(!layout_sensitive)(
          inst->operand(0)->shape().buffer_shape(), inst->shape())) {
    return InvalidArgument(
        "custom-call to Unpin must have the same shape as the operand");
  }

  if (inst->output_to_operand_aliasing().size() != 1) {
    return InvalidArgument(
        "custom-call to Unpin must have one output-to-operand aliasing");
  }

  return absl::OkStatus();
}

std::string FormatOutputToOperandAliasing(
    const HloCustomCallInstruction* inst) {
  return absl::StrCat("{",
                      absl::StrJoin(inst->output_to_operand_aliasing(), ", ",
                                    [](std::string* out, const auto& pair) {
                                      absl::StrAppend(
                                          out, pair.first.ToString(), ": (",
                                          pair.second.first, ", ",
                                          pair.second.second.ToString(), ")");
                                    }),
                      "}");
}

// Verifies the structural invariants of a FanOut custom call:
// 1. Exactly 1 operand of buffer type.
// 2. Result is a tuple with >= 2 buffer elements (element 0 is the anchor
//    buffer, elements 1..N are concurrent stream view buffers).
// 3. All tuple elements match the operand buffer shape.
// 4. Output to operand aliasing strictly aliases element 0 to operand 0:
//    {{0}: (0, {})}.
// 5. Each tuple element buffer has at most one writer.
absl::Status VerifyFanOut(const HloCustomCallInstruction* inst,
                          bool layout_sensitive) {
  if (inst->operand_count() != 1 || !inst->operand(0)->shape().IsBuffer()) {
    return InvalidArgument(
        "custom-call to FanOut must have one buffer operand");
  }

  if (!inst->shape().IsTuple() || inst->shape().tuple_shapes().size() < 2) {
    return InvalidArgument(
        "custom-call to FanOut must have a tuple result with >= 2 elements");
  }

  for (const auto& subshape : inst->shape().tuple_shapes()) {
    if (!subshape.IsBuffer()) {
      return InvalidArgument(
          "custom-call to FanOut must only have buffer results in its tuple");
    }
    if (!xla::Shape::Equal()
             .IgnoreLayout(!layout_sensitive)
             .IgnoreMemorySpaceInLayout()(
                 inst->operand(0)->shape().buffer_shape(),
                 subshape.buffer_shape())) {
      return InvalidArgument(
          "custom-call to FanOut must have the same shape as the operand");
    }
  }

  if (inst->output_to_operand_aliasing().size() != 1 ||
      inst->output_to_operand_aliasing()[0].first != ShapeIndex({0}) ||
      inst->output_to_operand_aliasing()[0].second !=
          std::make_pair(int64_t{0}, ShapeIndex({}))) {
    return InvalidArgument(
        "custom-call to FanOut must only have output-to-operand aliasing for "
        "output 0: {{0}: (0, {})}; got %s",
        FormatOutputToOperandAliasing(inst));
  }

  for (int64_t i = 0; i < inst->shape().tuple_shapes().size(); ++i) {
    ABSL_RETURN_IF_ERROR(CheckBufferHasUniqueWriter(inst, {i}));
  }

  return absl::OkStatus();
}

// Verifies the structural invariants of a FanIn custom call:
// 1. At least 2 distinct operands, all of buffer type (operand 0 is the anchor
//    buffer, operands 1..N are stream buffers to merge).
// 2. Result is a single buffer matching the shape of all operands.
// 3. Output to operand aliasing strictly aliases the result to operand 0:
//    {{}: (0, {})}.
// 4. Result buffer has at most one writer.
absl::Status VerifyFanIn(const HloCustomCallInstruction* inst,
                         bool layout_sensitive) {
  if (inst->operand_count() < 2) {
    return InvalidArgument(
        "custom-call to FanIn must have at least 2 buffer operands");
  }

  if (!inst->shape().IsBuffer()) {
    return InvalidArgument("custom-call to FanIn must have one buffer result");
  }

  absl::flat_hash_set<const HloInstruction*> seen_operands;
  for (const auto* operand : inst->operands()) {
    if (!operand->shape().IsBuffer()) {
      return InvalidArgument(
          "custom-call to FanIn must only have buffer operands");
    }
    if (!seen_operands.insert(operand).second) {
      return InvalidArgument(
          "custom-call to FanIn must have distinct operands");
    }
    if (!xla::Shape::Equal()
             .IgnoreLayout(!layout_sensitive)
             .IgnoreMemorySpaceInLayout()(operand->shape().buffer_shape(),
                                          inst->shape().buffer_shape())) {
      return InvalidArgument(
          "custom-call to FanIn result must have the same shape as all "
          "operands");
    }
  }

  if (inst->output_to_operand_aliasing().size() != 1 ||
      inst->output_to_operand_aliasing()[0].first != ShapeIndex({}) ||
      inst->output_to_operand_aliasing()[0].second !=
          std::make_pair(int64_t{0}, ShapeIndex({}))) {
    return InvalidArgument(
        "custom-call to FanIn must only have output-to-operand aliasing for "
        "result: {{}: (0, {})}; got %s",
        FormatOutputToOperandAliasing(inst));
  }

  return CheckBufferHasUniqueWriter(inst, {});
}

absl::Status VerifyNoBuffers(const Shape& shape, const HloInstruction* inst) {
  return ShapeUtil::ForEachSubshapeWithStatus(
      shape,
      [&](const Shape& subshape, const ShapeIndex& index) -> absl::Status {
        if (subshape.IsBuffer()) {
          return InvalidArgument(
              "Seen buffers while buffers aren't allowed "
              "in this context: %s",
              inst->ToString());
        }
        return absl::OkStatus();
      });
}

// Verifies that an operand with a buffer type should be mentioned in one pair
// of output-to-operand-aliasing.
absl::Status VerifyBuffersInOperands(const HloCustomCallInstruction* inst) {
  // Collect the operand parts that are mentioned in the output-to-operand
  // aliasing, and the number of times they are mentioned.
  absl::flat_hash_map<std::pair<int64_t, ShapeIndex>, int32_t>
      aliasing_part_to_count;
  for (const auto& pair : inst->output_to_operand_aliasing()) {
    if (aliasing_part_to_count.contains(pair.second)) {
      aliasing_part_to_count[pair.second]++;
    } else {
      aliasing_part_to_count[pair.second] = 1;
    }
  }

  int64_t operand_index = 0;
  for (auto* operand : inst->operands()) {
    ABSL_RETURN_IF_ERROR(ShapeUtil::ForEachSubshapeWithStatus(
        operand->shape(),
        [&](const Shape& subshape,
            const ShapeIndex& shape_index) -> absl::Status {
          if (!subshape.IsBuffer()) {
            return absl::OkStatus();
          }
          std::pair<int64_t, ShapeIndex> operand_part =
              std::make_pair(operand_index, shape_index);
          if (!aliasing_part_to_count.contains(operand_part)) {
            return InvalidArgument(
                "buffer is used in operands but not in results: operand %d "
                "ShapeIndex %s",
                operand_index, shape_index.ToString());
          }
          // The operand aliases with multiple results.
          if (aliasing_part_to_count[operand_part] > 1) {
            return InvalidArgument(
                "buffer is used in results multiple times: operand %d "
                "ShapeIndex "
                "%s",
                operand_index, shape_index.ToString());
          }
          return absl::OkStatus();
        }));
    operand_index++;
  }

  return absl::OkStatus();
}

// Verifies that a result with a buffer type should be mentioned in one pair
// of output-to-operand-aliasing, and returns the ShapeIndex for the buffers
// in the results.
absl::Status VerifyBuffersInResults(
    const HloCustomCallInstruction* inst,
    absl::flat_hash_set<ShapeIndex>& buffer_results) {
  // Collect the results that are mentioned in the output-to-operand aliasing,
  // and the number of times they are mentioned.
  absl::flat_hash_map<ShapeIndex, int32_t> aliasing_part_to_count;
  for (const auto& pair : inst->output_to_operand_aliasing()) {
    if (aliasing_part_to_count.contains(pair.first)) {
      aliasing_part_to_count[pair.first]++;
    } else {
      aliasing_part_to_count[pair.first] = 1;
    }
  }

  return ShapeUtil::ForEachSubshapeWithStatus(
      inst->shape(),
      [&](const Shape& subshape, const ShapeIndex& index) -> absl::Status {
        if (subshape.IsBuffer()) {
          if (!aliasing_part_to_count.contains(index)) {
            return InvalidArgument(
                "buffer is used in results but not in operands: %s",
                index.ToString());
          }
          // The result aliases with multiple operands.
          if (aliasing_part_to_count[index] > 1) {
            return InvalidArgument(
                "buffer is used in operands multiple times: %s",
                index.ToString());
          }
          buffer_results.insert(index);
        }
        return absl::OkStatus();
      });
}

// Verifies pin/unpin related custom-calls as well as general custom-calls that
// may use buffers.
//
// For general custom-calls, before we reach here, we already verify that an
// alias pair of operand and result should be both buffers or both non-buffers.
// We further verify the following:
// - An operand or result with a buffer type should be mentioned in one pair of
//   output-to-operand-aliasing.
// - An HLO buffer result can only be updated at most once.
//
absl::Status VerifyCustomCall(const HloCustomCallInstruction* inst,
                              bool layout_sensitive) {
  if (inst->IsCustomCall(kPinCustomCallTarget)) {
    return VerifyPin(Cast<HloCustomCallInstruction>(inst), layout_sensitive);
  }
  if (inst->IsCustomCall(kCreateBufferCustomCallTarget)) {
    return VerifyCreateBuffer(inst);
  }
  if (inst->IsCustomCall(kUnpinCustomCallTarget)) {
    return VerifyUnpin(Cast<HloCustomCallInstruction>(inst), layout_sensitive);
  }
  if (inst->IsCustomCall(kFanOutCustomCallTarget)) {
    return VerifyFanOut(inst, layout_sensitive);
  }
  if (inst->IsCustomCall(kFanInCustomCallTarget)) {
    return VerifyFanIn(inst, layout_sensitive);
  }

  ABSL_RETURN_IF_ERROR(VerifyBuffersInOperands(inst));
  // Record the ShapeIndex for the buffers in the results.
  absl::flat_hash_set<ShapeIndex> buffer_results;
  ABSL_RETURN_IF_ERROR(VerifyBuffersInResults(inst, buffer_results));

  // Ensure that an SSA buffer result can have at most one writer.
  for (const auto& result_index : buffer_results) {
    ABSL_RETURN_IF_ERROR(CheckBufferHasUniqueWriter(inst, result_index));
  }

  return absl::OkStatus();
}

absl::Status VerifyNoBuffersInContext(const HloInstruction* inst) {
  ABSL_RETURN_IF_ERROR(VerifyNoBuffers(inst->shape(), inst));
  for (auto* operand : inst->operands()) {
    ABSL_RETURN_IF_ERROR(VerifyNoBuffers(operand->shape(), inst));
  }
  return absl::OkStatus();
}

absl::Status VerifyBuffers(const HloModule& module, bool layout_sensitive) {
  for (auto* comp : module.computations()) {
    if (comp->IsAsyncComputation()) {
      // For asynchronous computations, we only need to check the root
      // custom-call op. The root op can also be a call-op expanded from a
      // stream-annotated-call-op, in which case, the correctness of the op
      // is guaranteed by the rest of the checking and we skip the check to
      // allow the op to use buffers.
      HloInstruction* root = comp->root_instruction();
      if (root->opcode() == HloOpcode::kCustomCall) {
        ABSL_RETURN_IF_ERROR(VerifyCustomCall(Cast<HloCustomCallInstruction>(root),
                                         layout_sensitive));
      }
      continue;
    }
    for (auto* inst : comp->instructions()) {
      if (inst->IsAsynchronous() ||
          (inst->opcode() == HloOpcode::kCall &&
           inst->has_frontend_attribute(kXlaStreamAnnotationAttr))) {
        // No need for additional buffer verification on start/update as the
        // correctness of buffer usage is guaranteed through consistency with
        // the wrapped computation and buffer verification inside it. For
        // AsyncDone, verify that any buffer outputs have at most one writer in
        // the caller computation.
        if (inst->opcode() == HloOpcode::kAsyncDone) {
          ABSL_RETURN_IF_ERROR(CheckBufferHasUniqueWriters(inst));
        }
        continue;
      }
      if (inst->opcode() == HloOpcode::kCustomCall) {
        ABSL_RETURN_IF_ERROR(VerifyCustomCall(Cast<HloCustomCallInstruction>(inst),
                                         layout_sensitive));
      } else if (inst->opcode() == HloOpcode::kWhile ||
                 IsCrossBufferSliceCustomFusion(inst)) {
        // Verify unique buffer writers on cross buffer slice custom fusions to
        // ensure that internal buffer aliasing and concurrent stream writes do
        // not create conflicting buffer updates.
        ABSL_RETURN_IF_ERROR(CheckBufferHasUniqueWriters(inst));
      } else if (inst->opcode() == HloOpcode::kParameter) {
        if (comp->IsEntryComputation()) {
          ABSL_RETURN_IF_ERROR(VerifyNoBuffersInContext(inst));
        }
        ABSL_RETURN_IF_ERROR(CheckBufferHasUniqueWriters(inst));
      } else if (inst->opcode() == HloOpcode::kDynamicUpdateSlice) {
        if (inst->operand(0)->shape().IsBuffer()) {
          ABSL_RETURN_IF_ERROR(CheckBufferHasUniqueWriters(inst));
          // Operand 1 and following should not be buffers.
          for (int i = 1; i < inst->operand_count(); ++i) {
            ABSL_RETURN_IF_ERROR(VerifyNoBuffers(inst->operand(i)->shape(), inst));
          }
          if (!inst->shape().IsBuffer()) {
            return InvalidArgument(
                "DynamicUpdateSlice result must be a buffer if operand 0 is a "
                "buffer");
          }
        } else {
          ABSL_RETURN_IF_ERROR(VerifyNoBuffersInContext(inst));
        }
      } else if (inst->opcode() == HloOpcode::kDynamicSlice) {
        if (inst->operand(0)->shape().IsBuffer() &&
            comp->IsFusionComputation() &&
            IsCrossBufferSliceCustomFusion(comp->FusionInstruction())) {
          // DynamicSlice reading from a buffer is allowed only inside cross
          // buffer slice custom fusions (such as async gather on stream buffer
          // views), since generic HLO passes do not support top level buffer
          // DynamicSlice. Enforce that start indices are not buffers and that
          // the sliced output is a regular array rather than an escaping buffer
          // type.
          for (int i = 1; i < inst->operand_count(); ++i) {
            ABSL_RETURN_IF_ERROR(VerifyNoBuffers(inst->operand(i)->shape(), inst));
          }
          if (inst->shape().IsBuffer()) {
            return InvalidArgument("DynamicSlice result cannot be a buffer");
          }
        } else {
          ABSL_RETURN_IF_ERROR(VerifyNoBuffersInContext(inst));
        }
      } else if (inst->opcode() != HloOpcode::kGetTupleElement &&
                 inst->opcode() != HloOpcode::kTuple) {
        ABSL_RETURN_IF_ERROR(VerifyNoBuffersInContext(inst));
      }
    }
  }

  return absl::OkStatus();
}

}  // namespace

absl::Status InstructionVerifier::DefaultAction(HloInstruction*) {
  return absl::OkStatus();
}

absl::Status InstructionVerifier::HandleFusion(HloInstruction* fusion) {
  ABSL_RETURN_IF_ERROR(CheckCallableInstructionThreadName(fusion));
  return CheckFusionInstruction(fusion);
}

absl::Status InstructionVerifier::HandleBroadcast(HloInstruction* broadcast) {
  // If you see this failure then someone has confused the difference
  // between the HLO broadcast op, and the UserComputation broadcast
  // op. See https://groups.google.com/forum/#!topic/xla-dev/9LqijHmTt_I
  // or ComputationLowerer::Visit()
  TF_RET_CHECK(broadcast->dimensions().size() ==
               broadcast->operand(0)->shape().dimensions().size())
      << "Broadcast HLO (" << broadcast->ToShortString()
      << ") has invalid number of dimensions: "
      << broadcast->dimensions().size()
      << " != " << broadcast->operand(0)->shape().dimensions().size();
  if (opts_.verify_broadcast_dimensions_order) {
    TF_RET_CHECK(absl::c_is_sorted(broadcast->dimensions()))
        << "Broadcast dimensions should be ordered, got: "
        << broadcast->ToString();
  }
  return absl::OkStatus();
}

absl::Status InstructionVerifier::HandleBitcastConvert(HloInstruction* c) {
  // Shape verifier will check all we need.
  return absl::OkStatus();
}

// Every `dynamic_variables` entry must set both init and step or neither
// ("writers set both or neither"). Additionally, `known_init_step` is
// authoritative for the induction variable, so a `dynamic_variables` entry for
// it may repeat its init/step but must not contradict them. Loops whose backend
// config is not a WhileLoopBackendConfig (e.g. one attached by another
// backend) are not checked.
static absl::Status VerifyWhileLoopBackendConfig(
    const HloInstruction* xla_while) {
  if (!xla_while->has_backend_config()) {
    return absl::OkStatus();
  }
  absl::StatusOr<WhileLoopBackendConfig> config =
      xla_while->backend_config<WhileLoopBackendConfig>();
  if (!config.ok()) {
    return absl::OkStatus();
  }
  for (const WhileLoopBackendConfig::DynamicVariable& entry :
       config->dynamic_variables()) {
    if (entry.has_init() != entry.has_step()) {
      return FailedPrecondition(
          "Dynamic variable entry at tuple index %d must set both init and "
          "step or neither (init=%s, step=%s): %s",
          entry.tuple_index(),
          entry.has_init() ? absl::StrCat(entry.init()) : "unset",
          entry.has_step() ? absl::StrCat(entry.step()) : "unset",
          xla_while->ToString());
    }
  }
  if (!config->has_known_induction_variable() ||
      !config->has_known_init_step()) {
    return absl::OkStatus();
  }
  const WhileLoopBackendConfig::KnownInitStep& init_step =
      config->known_init_step();
  int64_t tuple_index = config->known_induction_variable().tuple_index();
  for (const WhileLoopBackendConfig::DynamicVariable& entry :
       config->dynamic_variables()) {
    if (entry.tuple_index() != tuple_index) {
      continue;
    }
    if ((entry.has_init() && entry.init() != init_step.init()) ||
        (entry.has_step() && entry.step() != init_step.step())) {
      return FailedPrecondition(
          "Dynamic variable entry for the induction variable at tuple index "
          "%d (init=%s, step=%s) disagrees with known_init_step (init=%d, "
          "step=%d): %s",
          tuple_index, entry.has_init() ? absl::StrCat(entry.init()) : "unset",
          entry.has_step() ? absl::StrCat(entry.step()) : "unset",
          init_step.init(), init_step.step(), xla_while->ToString());
    }
  }
  return absl::OkStatus();
}

absl::Status InstructionVerifier::HandleWhile(HloInstruction* xla_while) {
  auto* while_cond = xla_while->while_condition();
  auto* while_body = xla_while->while_body();
  if (while_cond->num_parameters() != 1) {
    return FailedPrecondition(
        "While condition must have exactly 1 parameter; had %d : %s",
        while_cond->num_parameters(), while_cond->ToString());
  }
  if (while_body->num_parameters() != 1) {
    return FailedPrecondition(
        "While body must have exactly 1 parameter; had %d : %s",
        while_body->num_parameters(), while_body->ToString());
  }
  if (xla_while->operand_count() != 1) {
    return FailedPrecondition(
        "While loop must have exactly one operand; had %d : %s",
        xla_while->operand_count(), xla_while->ToString());
  }
  // Allow kWhile to contain computations on separate thread.
  ABSL_RETURN_IF_ERROR(CheckCallableInstructionThreadName(xla_while));

  // Verify consistency of sharding of while instructions and related
  // instructions (parameters, root) in its called computations.
  ABSL_RETURN_IF_ERROR(VerifyConsistentSharding(
      xla_while, {xla_while, xla_while->while_body()->root_instruction(),
                  xla_while->while_body()->parameter_instruction(0),
                  xla_while->while_condition()->parameter_instruction(0)}));

  return VerifyWhileLoopBackendConfig(xla_while);
}

absl::Status InstructionVerifier::HandleCall(HloInstruction* call) {
  if (opts_.verify_call_nested_computation_thread_name) {
    ABSL_RETURN_IF_ERROR(CheckCallableInstructionThreadName(call));
  }
  const auto* callable = Cast<const HloCallableInstruction>(call);
  for (const auto& pair : callable->output_to_operand_aliasing()) {
    TF_RET_CHECK(pair.second.first < callable->operand_count())
        << "Invalid aliasing operand index.";
    TF_RET_CHECK(ShapeUtil::IndexIsValid(
        callable->operand(pair.second.first)->shape(), pair.second.second))
        << "Invalid aliasing operand shape index.";
    TF_RET_CHECK(ShapeUtil::IndexIsValid(callable->shape(), pair.first))
        << "Invalid aliasing output shape index.";
    const Shape& output_subshape =
        ShapeUtil::GetSubshape(callable->shape(), pair.first);
    const Shape& operand_subshape = ShapeUtil::GetSubshape(
        callable->operand(pair.second.first)->shape(), pair.second.second);
    if (opts_.layout_sensitive) {
      TF_RET_CHECK(Shape::Equal().IgnoreDynamicDimension()(operand_subshape,
                                                           output_subshape))
          << "Different aliasing shapes: "
          << operand_subshape.ToString(/*print_layout=*/true) << " vs "
          << output_subshape.ToString(/*print_layout=*/true);
    } else {
      TF_RET_CHECK(Shape::Equal().IgnoreDynamicDimension().IgnoreLayout()(
          operand_subshape, output_subshape))
          << "Different aliasing shapes: "
          << operand_subshape.ToString(/*print_layout=*/false) << " vs "
          << output_subshape.ToString(/*print_layout=*/false);
    }
  }
  return absl::OkStatus();
}

absl::Status InstructionVerifier::HandleConditional(
    HloInstruction* conditional) {
  const std::vector<HloComputation*> branch_computations =
      conditional->branch_computations();
  std::vector<const HloInstruction*> sharding_check_instructions;
  sharding_check_instructions.reserve(branch_computations.size() + 1);
  sharding_check_instructions.push_back(conditional);

  for (const HloComputation* branch_computation : branch_computations) {
    if (branch_computation->num_parameters() != 1) {
      return FailedPrecondition(
          "Branch computation %s of %s must have 1 parameter instead of %d",
          branch_computation->name(), conditional->ToString(),
          branch_computation->num_parameters());
    }
    sharding_check_instructions.push_back(
        branch_computation->root_instruction());
  }
  // Allow kConditional to contain computations on separate thread.
  ABSL_RETURN_IF_ERROR(CheckCallableInstructionThreadName(conditional));

  // Verify consistency of sharding of conditional instructions and roots of
  // its branches.
  ABSL_RETURN_IF_ERROR(
      VerifyConsistentSharding(conditional, sharding_check_instructions));

  return absl::OkStatus();
}

absl::Status InstructionVerifier::HandleElementwiseUnary(
    HloInstruction* instruction) {
  ABSL_RETURN_IF_ERROR(CheckUnaryOpWithResultAccuracy(instruction));
  return CheckElementwiseInstruction(instruction);
}

absl::Status InstructionVerifier::HandleElementwiseBinary(
    HloInstruction* instruction) {
  return CheckElementwiseInstruction(instruction);
}

absl::Status InstructionVerifier::HandleGetTupleElement(HloInstruction* gte) {
  TF_RET_CHECK(gte->operand(0)->shape().IsTuple());
  return absl::OkStatus();
}

absl::Status InstructionVerifier::HandleTranspose(HloInstruction* transpose) {
  const Shape& shape = transpose->shape();
  const HloInstruction* operand = transpose->operand(0);
  TF_RET_CHECK(shape.dimensions().size() == transpose->dimensions().size());
  TF_RET_CHECK(shape.dimensions().size() ==
               transpose->operand(0)->shape().dimensions().size());
  TF_RET_CHECK(absl::c_equal(
      shape.dimensions(),
      Permute(operand->shape().dimensions(), transpose->dimensions())))
      << "shape: " << shape << ", operand->shape(): " << shape
      << ", dimensions: {" << absl::StrJoin(transpose->dimensions(), ", ")
      << "}";
  return absl::OkStatus();
}

absl::Status InstructionVerifier::HandleAllReduce(HloInstruction* crs) {
  if (crs->channel_id().has_value()) {
    TF_RET_CHECK(crs->channel_id().value() > 0)
        << "All reduce channel id must be greater than 0 for "
        << crs->ToShortString();
  }
  return absl::OkStatus();
}

absl::Status InstructionVerifier::HandleReshape(HloInstruction* hlo) {
  if (opts_.verify_reshape_is_bitcast && !hlo->IsFused()) {
    TF_RET_CHECK(
        ShapeUtil::ReshapeIsBitcast(hlo->operand(0)->shape(), hlo->shape()))
        << "Reshape should be a physical bitcast, got: " << hlo->ToString();
  }
  return absl::OkStatus();
}

absl::Status InstructionVerifier::HandleCustomCall(HloInstruction* hlo) {
  if (hlo->custom_call_target() == "GetRngSeed") {
    TF_RET_CHECK(hlo->operand_count() == 0)
        << "GetRngSeed custom call must have 0 operands, but has "
        << hlo->operand_count();
    TF_RET_CHECK(hlo->shape().element_type() == U64)
        << "GetRngSeed custom call must return U64 type, but got "
        << ShapeUtil::HumanString(hlo->shape());
    TF_RET_CHECK(ShapeUtil::IsScalar(hlo->shape()))
        << "GetRngSeed custom call must return a scalar, but got "
        << ShapeUtil::HumanString(hlo->shape());
  }
  if (opts_.verify_call_nested_computation_thread_name) {
    // Allow kCustomCall to contain computations on separate thread.
    return CheckCallableInstructionThreadName(hlo);
  }
  return absl::OkStatus();
}

absl::Status InstructionVerifier::HandleConvolution(HloInstruction* hlo) {
  if (opts_.verify_call_nested_computation_thread_name &&
      !hlo->called_computations().empty()) {
    return CheckCallableInstructionThreadName(hlo);
  }
  return absl::OkStatus();
}

absl::Status InstructionVerifier::HandleScatter(HloInstruction* scatter) {
  int64_t rank = scatter->operand(0)->shape().dimensions().size();
  for (int64_t operand_dim :
       scatter->scatter_dimension_numbers().scatter_dims_to_operand_dims()) {
    if (operand_dim > rank) {
      return absl::OutOfRangeError(absl::StrCat(
          "The provided scatter_dims_to_operand_dim was out of range.",
          " (operand_dim: ", operand_dim, ", rank: ", rank, ")"));
    }
  }
  return absl::OkStatus();
}

absl::Status InstructionVerifier::Preprocess(HloInstruction* instruction) {
  auto [it, inserted] =
      instructions_by_name_.emplace(instruction->name(), instruction);
  TF_RET_CHECK(inserted) << "HLO has name that is not unique within module:\n"
                         << instruction->ToString()
                         << " in computation: " << instruction->parent()->name()
                         << "\nPrevious HLO with same name:\n"
                         << it->second->ToString()
                         << " in computation: " << it->second->parent()->name();

  if (instruction->has_sharding()) {
    absl::Status status =
        instruction->sharding().Validate(instruction->shape(), num_devices_);
    if (!status.ok()) {
      return absl::Status(
          status.code(),
          absl::StrCat("Invalid sharding for instruction: ",
                       instruction->ToString(), ": ", status.message()));
    }
  }

  if (opts_.verify_call_nested_computation_thread_name &&
      instruction->has_to_apply() &&
      instruction->to_apply()->execution_thread() !=
          instruction->parent()->execution_thread()) {
    return Internal(
        "%s to_apply computation execution thread does not match (%s vs %s)",
        instruction->name(), instruction->to_apply()->execution_thread(),
        instruction->parent()->execution_thread());
  }

  return absl::OkStatus();
}

absl::Status InstructionVerifier::Postprocess(HloInstruction* instruction) {
  if (opts_.verify_no_host_memory_space) {
    ABSL_RETURN_IF_ERROR(VerifyNoHostMemorySpace(instruction));
  }
  if (!opts_.InstructionCanChangeLayout(instruction) &&
      instruction->shape().IsArray() && instruction->shape().has_layout()) {
    const Shape& result_shape = instruction->shape();
    const Layout& result_layout = result_shape.layout();
    for (HloInstruction* operand : instruction->operands()) {
      const Shape& operand_shape = operand->shape();
      if (operand_shape.IsArray() &&
          operand_shape.dimensions().size() ==
              result_shape.dimensions().size() &&
          operand_shape.has_layout()) {
        const Layout& operand_layout = operand_shape.layout();
        Layout::Equal equal_predicate =
            Layout::Equal().IgnoreTiles().IgnoreMemorySpace();
        if (instruction->opcode() == HloOpcode::kConvert ||
            instruction->opcode() == HloOpcode::kCompare ||
            instruction->opcode() == HloOpcode::kIsFinite ||
            (instruction->opcode() == HloOpcode::kSelect &&
             operand_shape.element_type() == PRED) ||
            instruction->opcode() == HloOpcode::kScatter) {
          // Some instructions can change element_size_in_bits
          // Select instructions ignore element_size_in_bits for predicate
          equal_predicate.IgnoreElementSize();
        } else if (instruction->opcode() == HloOpcode::kDynamicSlice ||
                   instruction->opcode() == HloOpcode::kDynamicUpdateSlice ||
                   instruction->opcode() == HloOpcode::kCopy) {
          ABSL_RETURN_IF_ERROR(HostOffloadInstructionCanChangeMemorySpace(
              instruction, operand_layout.memory_space(),
              result_layout.memory_space()));
          equal_predicate.IgnoreMemorySpace();
        }
        TF_RET_CHECK(equal_predicate(result_layout, operand_layout))
            << "Instruction shouldn't change layouts "
            << instruction->ToString() << " From " << result_shape << " To "
            << operand_shape;
      }
    }
  }
  return absl::OkStatus();
}

absl::Status InstructionVerifier::VerifyConsistentSharding(
    const HloInstruction* parent,
    absl::Span<const HloInstruction* const> instructions) {
  const HloInstruction* common_sharding_inst = nullptr;
  for (const HloInstruction* check_inst : instructions) {
    if (!check_inst->has_sharding()) {
      continue;
    }
    if (!common_sharding_inst) {
      common_sharding_inst = check_inst;
      continue;
    }
    TF_RET_CHECK(check_inst->sharding() == common_sharding_inst->sharding())
        << "Inconsistent " << parent->opcode()
        << " sharding among instructions: \n"
        << common_sharding_inst->ToString() << "\n"
        << check_inst->ToString();
  }
  return absl::OkStatus();
}

absl::Status InstructionVerifier::HostOffloadInstructionCanChangeMemorySpace(
    const HloInstruction* instruction, const int64_t operand_memory_space,
    const int64_t result_memory_space) const {
  if (instruction->opcode() == HloOpcode::kCopy &&
      opts_.copy_can_change_memory_space) {
    return opts_.copy_can_change_memory_space(instruction, operand_memory_space,
                                              result_memory_space);
  }
  TF_RET_CHECK(!(operand_memory_space == Layout::kGenericFastMemorySpace &&
                 result_memory_space != Layout::kGenericFastMemorySpace) ||
               (operand_memory_space != Layout::kGenericFastMemorySpace &&
                result_memory_space == Layout::kGenericFastMemorySpace))
      << "Instruction shouldn't change layout memory space between generic "
         "fast memory space and others for instruction: "
      << instruction->ToString();

  if (instruction->opcode() == HloOpcode::kDynamicSlice) {
    TF_RET_CHECK(!(operand_memory_space == Layout::kDefaultMemorySpace &&
                   result_memory_space == Layout::kHostMemorySpace))
        << "DynamicSlice instruction shouldn't change layout memory "
        << "space from device to host: " << instruction->ToString();
  } else if (instruction->opcode() == HloOpcode::kDynamicUpdateSlice) {
    TF_RET_CHECK(!(operand_memory_space == Layout::kHostMemorySpace &&
                   result_memory_space == Layout::kDefaultMemorySpace))
        << "DynamicUpdateSlice instruction shouldn't change layout "
        << "memory space from host to device: " << instruction->ToString();
  } else if (instruction->opcode() != HloOpcode::kCopy) {
    return absl::InvalidArgumentError(
        absl::StrCat("Instruction shouldn't change layout memory space: ",
                     instruction->ToString()));
  }
  return absl::OkStatus();
}

absl::Status InstructionVerifier::VerifyNoHostMemorySpace(
    const HloInstruction* instruction) {
  return ShapeUtil::ForEachSubshapeWithStatus(
      instruction->shape(),
      [&](const Shape& subshape, const ShapeIndex& index) -> absl::Status {
        if (subshape.has_layout()) {
          const Layout& result_layout = subshape.layout();
          if (result_layout.memory_space() == Layout::kHostMemorySpace) {
            return absl::InternalError(absl::StrCat(
                "Instruction shouldn't have the layout of host memory "
                "space: ",
                instruction->ToString()));
          }
        }
        return absl::OkStatus();
      });
}

absl::StatusOr<bool> HloVerifier::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  auto disabled = module->config().debug_options().xla_disable_hlo_passes();
  if (absl::c_find(disabled, name()) != disabled.end()) {
    return false;
  }
  auto status_or_changed = [&]() -> absl::StatusOr<bool> {
    TF_RET_CHECK(!module->name().empty());

    if (module->entry_computation()->IsFusionComputation()) {
      return InvalidArgument(
          "Module entry computation cannot be a fusion computation");
    }

    ABSL_RETURN_IF_ERROR(VerifyHloStructure(module));
    ABSL_RETURN_IF_ERROR(VerifyAsynchronousInstructionPairs(*module));
    ABSL_RETURN_IF_ERROR(
        VerifyChannels(*module, target_metadata_->GetVerifierOpts()));
    ABSL_RETURN_IF_ERROR(VerifyInstructionNameUnchanged(
        *module, target_metadata_->GetVerifierOpts()));

    std::unique_ptr<ShapeVerifier> shape_verifier =
        target_metadata_->GetVerifier();
    InstructionVerifier instruction_verifier(
        module, target_metadata_->GetVerifierOpts());
    absl::flat_hash_map<absl::string_view, const HloComputation*>
        computations_by_name;
    for (auto* computation : module->computations(execution_threads)) {
      auto [it, inserted] =
          computations_by_name.emplace(computation->name(), computation);
      TF_RET_CHECK(inserted)
          << "Computation has name that is not unique within module: "
          << computation->name();
      ABSL_RETURN_IF_ERROR(computation->Accept(shape_verifier.get()));
      ABSL_RETURN_IF_ERROR(computation->Accept(&instruction_verifier));
      // Verify that async computations contain a single instruction unless
      // they are explicitly marked as a collectives group or async barrier.
      if (computation->IsRestrictedAsyncComputation() &&
          !IsAsyncBarrierComputation(computation)) {
        ABSL_RETURN_IF_ERROR(VerifyAsyncComputation(computation));
      }
    }

    ABSL_RETURN_IF_ERROR(VerifyBuffers(
        *module, target_metadata_->GetVerifierOpts().IsLayoutSensitive()));

    ABSL_RETURN_IF_ERROR(shape_verifier->VerifyEntryComputationLayout(*module));

    // If the module has a schedule, it must be valid.
    if (module->has_schedule()) {
      ABSL_RETURN_IF_ERROR(module->schedule().Verify());
      if (target_metadata_->GetVerifierOpts().CheckForCollectiveDeadlocks()) {
        ABSL_RETURN_IF_ERROR(VerifyNoCollectiveDeadlocks(*module));
      }
    }

    if (HloInstruction::IsThreadIncluded(
            module->entry_computation()->execution_thread(),
            execution_threads)) {
      ABSL_RETURN_IF_ERROR(module->input_output_alias_config().Verify(
          *module, [this](const Shape& shape) -> int64_t {
            if (shape.is_unbounded_dynamic()) {
              return Shape::kUnboundedSize;
            }
            if (target_metadata_->GetVerifierOpts().IsLayoutSensitive()) {
              return target_metadata_->GetVerifierOpts().ShapeSize(shape);
            }
            return 0;
          }));
    }

    ABSL_RETURN_IF_ERROR(module->buffer_donor_config().Verify(*module));
    ABSL_RETURN_IF_ERROR(VerifyLayoutConstrainedAllReduce(*module));
    ABSL_RETURN_IF_ERROR(VerifyOriginalValue(*module));
    ABSL_RETURN_IF_ERROR(VerifyCrossProgramPrefetches(*module));
    return false;
  }();
  if (status_or_changed.ok()) {
    return status_or_changed.value();
  }
  return absl::Status(status_or_changed.status().code(),
                      absl::StrCat("during context [", context_, "]: ",
                                   status_or_changed.status().message()));
}

MetadataTracker::MetadataTracker(absl::string_view prefix) : prefix_(prefix) {}

MetadataTracker::~MetadataTracker() {
  if (instruction_count_ == 0) {
    return;
  }
  const std::map<std::string, double> values = {
      {"instruction_count", 1.0 * instruction_count_},
      {"op_type_coverage", 1.0 * has_op_type_count_ / instruction_count_},
      {"op_name_coverage", 1.0 * has_op_name_count_ / instruction_count_},
      {"source_file_coverage",
       1.0 * has_source_file_count_ / instruction_count_},
      {"dummy_source_file_coverage",
       1.0 * has_dummy_source_file_count_ / instruction_count_},
      {"source_line_coverage",
       1.0 * has_source_line_count_ / instruction_count_},
      {"creation_pass_coverage",
       1.0 * has_creation_pass_id_count_ / instruction_count_},
      {"logical_creation_pass_coverage",
       1.0 * has_logical_creation_pass_id_count_ / instruction_count_},
      {"size_of_generated_code_in_bytes_coverage",
       1.0 * has_size_of_generated_code_in_bytes_count_ / instruction_count_},
      {"size_of_memory_working_set_in_bytes_coverage",
       1.0 * has_size_of_memory_working_set_in_bytes_count_ /
           instruction_count_},
      {"profile_info_coverage",
       1.0 * has_profile_info_count_ / instruction_count_}};
  LOG(INFO) << prefix_ << " "
            << absl::StrJoin(values, ",", absl::PairFormatter("="));
}

void MetadataTracker::HandleMetadata(const OpMetadata& metadata) {
  ++instruction_count_;
  if (!metadata.op_type().empty()) {
    ++has_op_type_count_;
  }
  if (!metadata.op_name().empty()) {
    ++has_op_name_count_;
  }
  if (!metadata.source_file().empty()) {
    ++has_source_file_count_;
    if (absl::StrContains(metadata.source_file(), "dummy")) {
      ++has_dummy_source_file_count_;
    }
  }
  if (metadata.source_line() != 0) {
    ++has_source_line_count_;
  }
  if (metadata.size_of_generated_code_in_bytes() != 0) {
    ++has_size_of_generated_code_in_bytes_count_;
  }
  if (metadata.size_of_memory_working_set_in_bytes() != 0) {
    ++has_size_of_memory_working_set_in_bytes_count_;
  }
  if (metadata.has_profile_info()) {
    ++has_profile_info_count_;
  }
}

absl::Status MetadataTracker::DefaultAction(HloInstruction* instruction) {
  HandleMetadata(instruction->metadata());
  return absl::OkStatus();
}

}  // namespace xla
