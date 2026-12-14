/* Copyright 2022 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/utils/dot_utils.h"

#include <cstdint>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/transforms/dot_algorithm_rewriter.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout.h"
#include "xla/primitive_util.h"
#include "xla/service/algorithm_util.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

absl::StatusOr<bool> IsMatrixMultiplicationTooSmallForRewriting(
    const HloInstruction& dot, int64_t threshold) {
  CHECK_EQ(dot.opcode(), HloOpcode::kDot);

  const Shape& lhs_shape = dot.operand(0)->shape();
  const Shape& rhs_shape = dot.operand(1)->shape();
  const DotDimensionNumbers& dot_dims = dot.dot_dimension_numbers();

  int64_t contracting_size = 1;
  for (int64_t dim : dot_dims.lhs_contracting_dimensions()) {
    contracting_size *= lhs_shape.dimensions(dim);
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<int64_t> lhs_non_contracting_dims,
      GetNonContractingDims(lhs_shape, dot_dims.lhs_batch_dimensions(),
                            dot_dims.lhs_contracting_dimensions()));
  int64_t lhs_non_contracting_size = 1;
  for (int64_t dim : lhs_non_contracting_dims) {
    lhs_non_contracting_size *= lhs_shape.dimensions(dim);
  }

  ABSL_ASSIGN_OR_RETURN(
      std::vector<int64_t> rhs_non_contracting_dims,
      GetNonContractingDims(rhs_shape, dot_dims.rhs_batch_dimensions(),
                            dot_dims.rhs_contracting_dimensions()));
  int64_t rhs_non_contracting_size = 1;
  for (int64_t dim : rhs_non_contracting_dims) {
    rhs_non_contracting_size *= rhs_shape.dimensions(dim);
  }

  return (rhs_non_contracting_size + lhs_non_contracting_size) *
             contracting_size <
         threshold;
}

bool IsDotSupportedByClassicalEmitters(const HloInstruction& dot) {
  if (!algorithm_util::IsSupportedByElementalDotEmitter(
          dot.precision_config().algorithm())) {
    return false;
  }

  // Let us be conservative and only throw float dots at the emitters.
  switch (dot.shape().element_type()) {
    case F16:
    case F32:
    case BF16:
      return true;
    default:
      return false;
  }
}

bool DotRequiresMinorContractingDims(
    const HloInstruction& dot, const se::GpuComputeCapability& gpu_version) {
  const PrimitiveType lhs = dot.operand(0)->shape().element_type();
  const PrimitiveType rhs = dot.operand(1)->shape().element_type();
  if (dot.shape().element_type() == S32 && lhs == S8 && rhs == S8) {
    return true;
  }
  auto is_fp8 = [](PrimitiveType type) {
    return type == F8E4M3FN || type == F8E5M2FNUZ;
  };
  const se::CudaComputeCapability* cc = gpu_version.cuda_compute_capability();
  return is_fp8(lhs) && is_fp8(rhs) && !(cc && cc->IsBlackwell());
}

bool AreContractingDimsMinor(const Layout& layout,
                             absl::Span<const int64_t> contracting_dims) {
  return absl::c_all_of(layout.minor_to_major().first(contracting_dims.size()),
                        [&](int64_t dim) {
                          return absl::c_linear_search(contracting_dims, dim);
                        });
}

PrimitiveType GetGemmAccumulatorType(const HloDotInstruction* dot) {
  // Return the accumulator type if it is explicitly specified as dot algorithm.
  auto accumulator_type = algorithm_util::GetDotAccumulatorType(
      dot->precision_config().algorithm());
  if (accumulator_type.ok()) {
    return accumulator_type.value();
  }

  PrimitiveType shape_type = dot->shape().element_type();
  // If the output type is a floating point type with less than or equal to 32
  // bits, use f32 as the accumulator type.
  if (primitive_util::IsFloatingPointType(shape_type) &&
      primitive_util::BitWidth(shape_type) <= primitive_util::BitWidth(F32)) {
    return F32;
  }
  return shape_type;
}

absl::StatusOr<HloInstruction*> MakeMultiplyForDotPrecisionAlgorithm(
    HloInstruction* lhs, HloInstruction* rhs,
    const PrecisionConfig::Algorithm& algorithm) {
  switch (algorithm) {
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32:
      return DotAlgorithmRewriter::MakeMultiplyForBF16BF16F32(lhs, rhs);
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3:
      return DotAlgorithmRewriter::MakeMultiplyForBF16BF16F32X3(lhs, rhs);
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6:
      return DotAlgorithmRewriter::MakeMultiplyForBF16BF16F32X6(lhs, rhs);
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9:
      return DotAlgorithmRewriter::MakeMultiplyForBF16BF16F32X9(lhs, rhs);
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32:
      return DotAlgorithmRewriter::MakeMultiplyForTF32TF32F32(lhs, rhs);
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3:
      return DotAlgorithmRewriter::MakeMultiplyForTF32TF32F32X3(lhs, rhs);
    case PrecisionConfig::ALG_DOT_F32_F32_F32:
    case PrecisionConfig::ALG_UNSET:
      return lhs->parent()->AddInstruction(HloInstruction::CreateBinary(
          lhs->shape(), HloOpcode::kMultiply, lhs, rhs));
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported dot precision algorithm: ", algorithm));
  }
}

}  // namespace xla::gpu
