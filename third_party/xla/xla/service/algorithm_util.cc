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

#include "xla/service/algorithm_util.h"

#include <cstdint>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/protobuf.h"

namespace xla {
namespace algorithm_util {

namespace {
namespace se = stream_executor;
}  // namespace

absl::StatusOr<se::blas::ComputationType> GetBlasComputationType(
    PrecisionConfig::Algorithm algorithm) {
  // Note: If we will support other algorithm & storage type combinations, such
  // as ALG_DOT_BF16_BF16_F32 with F32 input and output storage types, then
  // we'll have to also depend on the storage types here. For the mentioned
  // example, the computation type would be kBF16AsF32.
  // Only the currently supported algorithms are listed here.
  switch (algorithm) {
    case PrecisionConfig::ALG_DOT_F16_F16_F16:
      return se::blas::ComputationType::kF16;
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32:
      return se::blas::ComputationType::kBF16AsF32;
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32:
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32_FAST_ACCUM:
    case PrecisionConfig::ALG_DOT_F16_F16_F32:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9:
    case PrecisionConfig::ALG_DOT_BF16_BF16_FP8X3:
    case PrecisionConfig::ALG_DOT_BF16_BF16_FP8X4:

    case PrecisionConfig::ALG_DOT_F32_F32_F32:
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3:
      return se::blas::ComputationType::kF32;
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32:
      return se::blas::ComputationType::kTF32AsF32;
    case PrecisionConfig::ALG_DOT_F64_F64_F64:
      return se::blas::ComputationType::kF64;
    default:
      return absl::InternalError(
          absl::StrFormat("GetBlasComputationType: unsupported algorithm %s",
                          xla::PrecisionConfig::Algorithm_Name(algorithm)));
  }
}

absl::StatusOr<std::vector<PrimitiveType>> GetAllowedOperandsTypeForAlgorithm(
    PrecisionConfig::Algorithm algorithm) {
  switch (algorithm) {
    case PrecisionConfig::ALG_UNSET:
      break;
    case PrecisionConfig::ALG_DOT_F16_F16_F16:
    case PrecisionConfig::ALG_DOT_F16_F16_F32:
      return std::vector<PrimitiveType>{F16};
    case PrecisionConfig::ALG_DOT_F32_F32_F32:
      return std::vector<PrimitiveType>{F32};
    case PrecisionConfig::ALG_DOT_F64_F64_F64:
      return std::vector<PrimitiveType>{F64};
    case PrecisionConfig::ALG_DOT_BF16_BF16_BF16:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32:
      return std::vector<PrimitiveType>{BF16};
    case PrecisionConfig::ALG_DOT_BF16_BF16_FP8X3:
    case PrecisionConfig::ALG_DOT_BF16_BF16_FP8X4:
      return std::vector<PrimitiveType>{BF16, F32};
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9:
      return std::vector<PrimitiveType>{F32};  // This is not a typo.
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32:
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3:
      return std::vector<PrimitiveType>{F32};
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32:
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32_FAST_ACCUM: {
      std::vector<PrimitiveType> f8_types;
      const tsl::protobuf::EnumDescriptor* desc =
          tsl::protobuf::GetEnumDescriptor<PrimitiveType>();
      for (int i = 0; i < desc->value_count(); ++i) {
        auto ty = static_cast<PrimitiveType>(desc->value(i)->number());
        if (primitive_util::IsF8Type(ty)) {
          f8_types.push_back(ty);
        }
      }
      return f8_types;
    }
    default:
      break;
  }
  return absl::InternalError(
      absl::StrFormat("GetDotAccumulatorType: unsupported algorithm %s",
                      xla::PrecisionConfig::Algorithm_Name(algorithm)));
}

absl::StatusOr<PrimitiveType> GetDotAccumulatorType(
    PrecisionConfig::Algorithm algorithm) {
  // All dot algorithms should be listed here.
  switch (algorithm) {
    case PrecisionConfig::ALG_DOT_F16_F16_F16:
      return F16;
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32:
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32_FAST_ACCUM:
    case PrecisionConfig::ALG_DOT_F16_F16_F32:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9:
    case PrecisionConfig::ALG_DOT_BF16_BF16_FP8X3:
    case PrecisionConfig::ALG_DOT_BF16_BF16_FP8X4:
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32:
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3:
    case PrecisionConfig::ALG_DOT_F32_F32_F32:
      return F32;
    case PrecisionConfig::ALG_DOT_BF16_BF16_BF16:
      return BF16;
    case PrecisionConfig::ALG_DOT_F64_F64_F64:
      return F64;
    case PrecisionConfig::ALG_UNSET:
    default:
      return absl::InternalError(
          absl::StrFormat("GetDotAccumulatorType: unsupported algorithm %s",
                          xla::PrecisionConfig::Algorithm_Name(algorithm)));
  }
}

absl::StatusOr<PrimitiveType> GetDefaultGemmAlgorithmAccumulatorType(
    const HloInstruction* dot) {
  TF_RET_CHECK(dot != nullptr);
  TF_RET_CHECK(dot->opcode() == HloOpcode::kDot ||
               dot->opcode() == HloOpcode::kRaggedDot);

  PrimitiveType lhs_type = dot->operand(0)->shape().element_type();
  PrimitiveType rhs_type = dot->operand(1)->shape().element_type();
  PrimitiveType output_type = dot->shape().element_type();

  if (primitive_util::IsF8Type(lhs_type) &&
      primitive_util::IsF8Type(rhs_type)) {
    return F32;
  }

  if ((lhs_type == S8 || lhs_type == U8) &&
      (rhs_type == S8 || rhs_type == U8) &&
      (output_type == S32 || output_type == U32)) {
    return S32;
  }

  if (lhs_type == F64 && output_type == F64) {
    return F64;
  }

  return F32;
}

absl::StatusOr<PrimitiveType> GetDotAccumulatorType(const HloInstruction* dot) {
  TF_RET_CHECK(dot != nullptr);
  TF_RET_CHECK(dot->opcode() == HloOpcode::kDot);

  if (dot->precision_config().algorithm() == PrecisionConfig::ALG_UNSET) {
    return GetDefaultGemmAlgorithmAccumulatorType(dot);
  }
  return GetDotAccumulatorType(dot->precision_config().algorithm());
}

bool HasTf32InputType(PrecisionConfig::Algorithm algorithm) {
  return algorithm == PrecisionConfig::ALG_DOT_TF32_TF32_F32 ||
         algorithm == PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3;
}

bool HasFastAccum(PrecisionConfig::Algorithm algorithm) {
  return algorithm == PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32_FAST_ACCUM;
}

// It's clear that those libraries could support more, but we only list the ones
// which we explicitly test for now.
bool IsSupportedByCublasOrCublasLt(
    PrecisionConfig::Algorithm algorithm,
    stream_executor::GpuComputeCapability gpu_compute_capability,
    const HloDotInstruction* dot, const int64_t rhs_contracting_index) {
  // 8-bit x 8-bit GEMMs with contracting dim < 4 are not supported by cuBLAS.
  // As this was determined through a failing test, I'm eering on the side of
  // caution and not generalizing this further.
  if (dot) {
    auto lhs_type = dot->operand(0)->shape().element_type();
    auto rhs_type = dot->operand(1)->shape().element_type();
    auto contracting_dim_size =
        dot->operand(1)->shape().dimensions(rhs_contracting_index);
    if (primitive_util::Is8BitIntegralType(lhs_type) &&
        primitive_util::Is8BitIntegralType(rhs_type) &&
        contracting_dim_size < 4) {
      return false;
    }
  }

  switch (algorithm) {
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9:
    case PrecisionConfig::ALG_UNSET:
    case PrecisionConfig::ALG_DOT_F16_F16_F32:
    case PrecisionConfig::ALG_DOT_F32_F32_F32:
    case PrecisionConfig::ALG_DOT_F64_F64_F64:
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32:
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3:
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32:
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32_FAST_ACCUM:
      return true;
    default:
      return false;
  }
}

// Checks if we support the given algorithm using cuDNN.
bool IsSupportedByCudnn(PrecisionConfig::Algorithm algorithm) {
  switch (algorithm) {
    // When the CuDnn backend starts supporting specific algorithms, then
    // those should be listed here.
    case PrecisionConfig::ALG_UNSET:
      return true;
    default:
      return false;
  }
}

bool IsSupportedByElementalDotEmitter(PrecisionConfig::Algorithm algorithm) {
  switch (algorithm) {
    // Probably more can be added.
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32:
    case PrecisionConfig::ALG_DOT_F16_F16_F16:
    case PrecisionConfig::ALG_DOT_F16_F16_F32:
    case PrecisionConfig::ALG_DOT_F32_F32_F32:
    case PrecisionConfig::ALG_DOT_F64_F64_F64:
    case PrecisionConfig::ALG_UNSET:
      return true;
    default:
      return false;
  }
}

// Is the given algorithm supported on GPU with the given compute capability and
// input/output storage types.
bool IsSupportedDotAlgorithmOnGpu(
    PrecisionConfig::Algorithm algorithm,
    const stream_executor::GpuComputeCapability& gpu_compute_capability,
    PrimitiveType lhs_storage_type, PrimitiveType rhs_storage_type,
    PrimitiveType output_storage_type) {
  // Note: We may want to add some complex types here if people request that.
  const bool is_cuda_ge_ampere =
      gpu_compute_capability.IsCuda() &&
      gpu_compute_capability.cuda_compute_capability()->IsAtLeastAmpere();

  const bool is_cuda_ge_ada =
      gpu_compute_capability.IsCuda() &&
      gpu_compute_capability.cuda_compute_capability()->IsAtLeast(8, 9);

  const bool is_rocm_mi100_and_above =
      gpu_compute_capability.IsRocm() &&
      gpu_compute_capability.rocm_compute_capability()->gfx9_mi100_or_later();

  const bool is_rocm_bf16 = gpu_compute_capability.IsRocm() &&
                            gpu_compute_capability.rocm_compute_capability()
                                ->has_bf16_dtype_support();

  const bool is_sycl = gpu_compute_capability.IsOneAPI();

  const bool has_nanoo_fp8_support =
      gpu_compute_capability.IsRocm() &&
      gpu_compute_capability.rocm_compute_capability()->has_nanoo_fp8_support();

  switch (algorithm) {
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32:
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32_FAST_ACCUM:
      if (!is_cuda_ge_ada && !is_rocm_mi100_and_above) {
        return false;
      }
      if (output_storage_type != BF16 && output_storage_type != F16 &&
          output_storage_type != F32 && output_storage_type != F8E4M3FN &&
          output_storage_type != F8E5M2 && output_storage_type != F8E4M3FNUZ &&
          output_storage_type != F8E5M2FNUZ) {
        return false;
      }
      // Other F8 types are actually not supported by NVIDIA GPUs.
      // Reference: https://docs.nvidia.com/cuda/cublas/#cublasltmatmul
      if (lhs_storage_type == F8E5M2 && rhs_storage_type == F8E4M3FN) {
        return true;
      }
      if (lhs_storage_type == F8E4M3FN &&
          (rhs_storage_type == F8E5M2 || rhs_storage_type == F8E4M3FN)) {
        return true;
      }
      // FNUZ types support (ROCm)
      if (has_nanoo_fp8_support) {
        if (lhs_storage_type == F8E5M2FNUZ && rhs_storage_type == F8E4M3FNUZ) {
          return true;
        }
        if (lhs_storage_type == F8E4M3FNUZ &&
            (rhs_storage_type == F8E5M2FNUZ ||
             rhs_storage_type == F8E4M3FNUZ)) {
          return true;
        }
      }
      return false;
    case PrecisionConfig::ALG_DOT_BF16_BF16_FP8X3:
    case PrecisionConfig::ALG_DOT_BF16_BF16_FP8X4:
      // DotAlgorithmRewriter lowers these to F8E4M3FN dots run by cuBLASLt.
      return is_cuda_ge_ada &&
             (lhs_storage_type == BF16 || lhs_storage_type == F32) &&
             (rhs_storage_type == BF16 || rhs_storage_type == F32) &&
             (output_storage_type == BF16 || output_storage_type == F32);
    case PrecisionConfig::ALG_DOT_F16_F16_F32:
      return lhs_storage_type == rhs_storage_type && lhs_storage_type == F16 &&
             (output_storage_type == F16 || output_storage_type == F32);
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32:
      if (!is_cuda_ge_ampere && !is_rocm_bf16 && !is_sycl) {
        return false;
      }
      if (lhs_storage_type != rhs_storage_type) {
        return false;
      }
      switch (lhs_storage_type) {
        case BF16:
          return output_storage_type == BF16 || output_storage_type == F32;
        case F32:
          return output_storage_type == F32;
        default:
          return false;
      }
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9:
      return (is_cuda_ge_ampere || is_rocm_bf16 || is_sycl) &&
             lhs_storage_type == rhs_storage_type && lhs_storage_type == F32 &&
             output_storage_type == F32;
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3:
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32:
      return (is_cuda_ge_ampere || is_rocm_mi100_and_above || is_sycl) &&
             lhs_storage_type == rhs_storage_type && lhs_storage_type == F32 &&
             output_storage_type == F32;
    case PrecisionConfig::ALG_DOT_F32_F32_F32:
      return lhs_storage_type == rhs_storage_type && lhs_storage_type == F32 &&
             output_storage_type == F32;
    case PrecisionConfig::ALG_DOT_F64_F64_F64:
      return lhs_storage_type == rhs_storage_type && lhs_storage_type == F64 &&
             output_storage_type == F64;
    default:
      return false;
  }
}

bool IsBf16ToF32AlgorithmRequested(const HloInstruction* instr) {
  return instr->precision_config().algorithm() ==
             PrecisionConfig::ALG_DOT_BF16_BF16_F32 &&
         instr->operand_count() >= 2 &&
         instr->operand(0)->shape().element_type() == F32 &&
         instr->operand(1)->shape().element_type() == F32 &&
         instr->shape().element_type() == F32;
}

}  // namespace algorithm_util

}  // namespace xla
