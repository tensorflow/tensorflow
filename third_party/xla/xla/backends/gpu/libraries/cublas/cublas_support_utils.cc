/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"

#include "absl/algorithm/container.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout_util.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

bool IsCublasLtGemm(const HloInstruction& hlo) {
  return IsCublasLtMatmul(hlo) || IsCublasLtMatmulF8(hlo) ||
         IsCublasLtMatmulMx(hlo) || IsCublasLtGroupedMatmul(hlo);
}

bool IsCublasGemm(const HloInstruction& hlo) {
  return IsLegacyCublasMatmul(hlo) || IsCublasLtGemm(hlo);
}

bool IsLegacyCublasMatmul(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kCustomCall &&
         hlo.custom_call_target() == kGemmCallTarget;
}

bool IsCublasLtMatmul(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kCustomCall &&
         hlo.custom_call_target() == kCublasLtMatmulCallTarget;
}

bool IsNonFusedCublasLtMatmul(const HloInstruction& hlo) {
  if (!IsCublasLtMatmul(hlo)) {
    return false;
  }
  auto gpu_config = hlo.backend_config<GpuBackendConfig>();
  if (!gpu_config.ok()) {
    return false;
  }
  const auto& gemm_config = gpu_config->gemm_backend_config();
  return gemm_config.epilogue() == GemmBackendConfig::DEFAULT;
}

bool IsCublasLtGroupedMatmul(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kCustomCall &&
         hlo.custom_call_target() == kCublasLtGroupedMatmulCallTarget;
}

bool IsCublasLtMatmulF8(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kCustomCall &&
         hlo.custom_call_target() == kCublasLtMatmulF8CallTarget;
}

bool IsCublasLtMatmulMx(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kCustomCall &&
         hlo.custom_call_target() == kCublasLtMatmulMxCallTarget;
}

bool IsTriangularSolve(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kCustomCall &&
         hlo.custom_call_target() == kTriangularSolveCallTarget;
}

absl::StatusOr<bool> IsCublasSupportedMatMul(
    const HloInstruction& dot, bool allow_matrix_vector_multiplication,
    bool is_normalized) {
  if (dot.opcode() != HloOpcode::kDot) {
    return false;
  }

  // Number of operands that have non-trivial non-contracting dimension.
  int num_matrix_operands = 0;
  for (int operand : {0, 1}) {
    ABSL_ASSIGN_OR_RETURN(DotOperandDims dims,
                     DotOperandDims::FromDotOperand(&dot, operand));
    if (dims.Rank(DotOperandDims::kContracting) == 0) {
      return false;
    }
    if (is_normalized) {
      // cuBLAS only supports single contracting dimension.
      if (dims.Rank(DotOperandDims::kContracting) > 1) {
        return false;
      }
      // cuBLAS doesn't support a physically minor batch dimension.
      if (absl::c_linear_search(dims.Indices(DotOperandDims::kBatch),
                                LayoutUtil::Minor(dims.shape().layout(), 0))) {
        return false;
      }
      // cuBLAS supports up to one non-contracting dimension.
      if (dims.Rank(DotOperandDims::kNonContracting) > 1) {
        return false;
      }
    }
    num_matrix_operands +=
        (dims.TotalSize(DotOperandDims::kNonContracting) != 1);
  }

  if (num_matrix_operands == 0 ||
      (num_matrix_operands == 1 && !allow_matrix_vector_multiplication)) {
    return false;
  }

  switch (dot.shape().element_type()) {
    // Types allowed for both matmul and matmul-vector.
    case F8E4M3FN:
    case F8E5M2:
    case F16:
    case BF16:
    case F32:
    case F64:
    case C64:
      return true;
    case S32:
      return (dot.operand(0)->shape().element_type() == S8 &&
              dot.operand(1)->shape().element_type() == S8);
    // Only allowed for matmul.
    case F8E3M4:
    case F8E4M3:
    case F8E4M3FNUZ:
    case F8E5M2FNUZ:
    case C128:
      return num_matrix_operands == 2;
    default:
      return false;
  }
}

}  // namespace gpu
}  // namespace xla
