/* Copyright 2023 The OpenXLA Authors.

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

#include "xla/backends/gpu/codegen/triton/support.h"

#include <cstdint>
#include <string>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "llvm/ADT/STLExtras.h"
#include "xla/backends/gpu/codegen/triton/triton_build_config.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/codegen/xtile/codegen/emitter_helpers.h"
#include "xla/hlo/analysis/tiling/tiling_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout.h"
#include "xla/primitive_util.h"
#include "xla/service/algorithm_util.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

CodegenDecision IsTritonSupportedDataType(
    PrimitiveType type, const se::GpuComputeCapability& gpu_version) {
  switch (type) {
    case PRED:
    case S4:
    case S8:
    case S16:
    case S32:
    case S64:
    case U8:
    case U16:
    case U32:
    case U64:
    case F16:
    case F32:
    case F64:
      return CodegenDecision::Allow();
    case F8E5M2:
    case F8E4M3FN:
      if (gpu_version.IsCuda() || gpu_version.IsRocm()) {
        return CodegenDecision::Allow();
      }
      return CodegenDecision::Forbid(
          "Unsupported GPU architecture for F8E4M3FN.");
    case F8E5M2FNUZ:
    case F8E4M3FNUZ:
      if (gpu_version.IsCuda()) {
        return CodegenDecision::Forbid(
            "F8E4M3FNUZ/F8E5M2FNUZ not supported on Cuda.");
      }
      if (gpu_version.IsRocm()) {
        return CodegenDecision::Allow();
      }
      return CodegenDecision::Forbid(
          "F8E4M3FNUZ/F8E5M2FNUZ is only supported on ROCm.");
    case BF16:
      if (gpu_version.IsCuda()) {
        return CodegenDecision::Allow();
      }
      if (gpu_version.IsRocm()) {
        if (gpu_version.rocm_compute_capability()->has_bf16_dtype_support()) {
          return CodegenDecision::Allow();
        }
        return CodegenDecision::Forbid("BF16 is not supported on ROCm.");
      }
      return CodegenDecision::Forbid("Unsupported GPU architecture for BF16.");
    default:
      return CodegenDecision::Forbid(
          absl::StrCat("Unsupported data type: ",
                       primitive_util::LowercasePrimitiveTypeName(type)));
  }
}

namespace {

// Like `IsTritonSupportedDataType`, but also allows types that are only
// supported by some opcodes.
CodegenDecision IsTritonSupportedDataTypeForOpcode(
    PrimitiveType type, HloOpcode opcode,
    const se::GpuComputeCapability& gpu_version) {
  // F8E8M0FNU is lowered as i8, so it supports ops that don't change values.
  if (type == F8E8M0FNU && (gpu_version.IsCuda() || gpu_version.IsRocm())) {
    switch (opcode) {
      case HloOpcode::kBitcast:
      case HloOpcode::kBroadcast:
      case HloOpcode::kConcatenate:
      case HloOpcode::kConstant:
      case HloOpcode::kCopy:
      case HloOpcode::kDynamicSlice:
      case HloOpcode::kDynamicUpdateSlice:
      case HloOpcode::kPad:
      case HloOpcode::kParameter:
      case HloOpcode::kReshape:
      case HloOpcode::kReverse:
      case HloOpcode::kSelect:
      case HloOpcode::kSlice:
      case HloOpcode::kTranspose:
        return CodegenDecision::Allow();
      default:
        break;
    }
  }
  return IsTritonSupportedDataType(type, gpu_version);
}

// Set of unary elementwise ops that are genuinely supported by Triton.
absl::flat_hash_set<HloOpcode> TritonSupportedUnaryElementwiseOps(
    PrimitiveType element_type, const se::GpuComputeCapability& gpu_version) {
  if (primitive_util::IsComplexType(element_type)) {
    return {};
  }

  if (element_type == PrimitiveType::PRED) {
    return {HloOpcode::kNot, HloOpcode::kCopy};
  }

  if (element_type == PrimitiveType::S4 || element_type == PrimitiveType::U4) {
    return {};
  }

  absl::flat_hash_set<HloOpcode> ret{HloOpcode::kAbs, HloOpcode::kCopy};

  if (element_type != PrimitiveType::F8E5M2 &&
      element_type != PrimitiveType::F8E4M3FN &&
      element_type != PrimitiveType::F8E8M0FNU &&
      !(gpu_version.IsRocm() && element_type == PrimitiveType::F8E5M2FNUZ) &&
      !(gpu_version.IsRocm() && element_type == PrimitiveType::F8E4M3FNUZ)) {
    ret.insert(HloOpcode::kNegate);
  }

  if (primitive_util::IsIntegralType(element_type)) {
    ret.insert(HloOpcode::kNot);
  }

  if (primitive_util::IsSignedIntegralType(element_type)) {
    ret.insert(HloOpcode::kSign);
  }

  if (element_type == PrimitiveType::BF16 ||
      element_type == PrimitiveType::F16 ||
      element_type == PrimitiveType::F32 ||
      element_type == PrimitiveType::F64) {
    absl::flat_hash_set<HloOpcode> additional_opcodes{
        // clang-format off
        // go/keep-sorted start
        HloOpcode::kAcos,
        HloOpcode::kAcosh,
        HloOpcode::kAsin,
        HloOpcode::kAsinh,
        HloOpcode::kAtanh,
        HloOpcode::kCbrt,
        HloOpcode::kCeil,
        HloOpcode::kCos,
        HloOpcode::kCosh,
        HloOpcode::kErf,
        HloOpcode::kExp,
        HloOpcode::kExpm1,
        HloOpcode::kFloor,
        HloOpcode::kIsFinite,
        HloOpcode::kLog,
        HloOpcode::kLog1p,
        HloOpcode::kRoundNearestEven,
        HloOpcode::kRsqrt,
        HloOpcode::kSign,
        HloOpcode::kSin,
        HloOpcode::kSinh,
        HloOpcode::kSqrt,
        HloOpcode::kTan,
        HloOpcode::kTanh,
        // go/keep-sorted end
        // clang-format on
    };
    ret.insert(additional_opcodes.begin(), additional_opcodes.end());
  }

  if (primitive_util::IsFloatingPointType(element_type)) {
    ret.insert(HloOpcode::kReducePrecision);
  }

  return ret;
}

CodegenDecision IsTritonSupportedConversion(
    PrimitiveType output, PrimitiveType input,
    const se::GpuComputeCapability& gpu_version) {
  auto any_is = [=](PrimitiveType compare) {
    return input == compare || output == compare;
  };

  auto error_message = [&](absl::string_view message) {
    return CodegenDecision::Forbid(
        absl::StrCat("Unsupported conversion in Triton: ",
                     primitive_util::LowercasePrimitiveTypeName(input), " to ",
                     primitive_util::LowercasePrimitiveTypeName(output),
                     " with message:\n", message));
  };

  if (input != output && any_is(PrimitiveType::F8E4M3FN) &&
      gpu_version.IsCuda() &&
      !gpu_version.cuda_compute_capability()->IsAtLeastAda()) {
    return error_message("F8E4M3FN is not supported before Ada.");
  }

  std::vector<PrimitiveType> supported_fp8_types = {F8E4M3FN, F8E5M2};
  if (gpu_version.IsRocm()) {
    supported_fp8_types.insert(supported_fp8_types.end(),
                               {F8E4M3FNUZ, F8E5M2FNUZ});
  }
  bool is_input_fp8 = absl::c_linear_search(supported_fp8_types, input);
  bool is_output_fp8 = absl::c_linear_search(supported_fp8_types, output);
  bool is_f8_conversion = is_input_fp8 && is_output_fp8;
  bool is_f8 = is_input_fp8 || is_output_fp8;
  bool is_f16_or_f32 = any_is(PrimitiveType::F16) ||
                       any_is(PrimitiveType::BF16) ||
                       any_is(PrimitiveType::F32);
  if (input != output && is_f8 && !is_f8_conversion && !is_f16_or_f32) {
    return error_message("Unsupported F8 conversion.");
  }

  if ((input == S4 || input == U4) && output != S8 && output != U8 &&
      output != F16 && output != BF16 && output != F32 && output != F64) {
    return error_message("Unsupported 4-bit integer conversion.");
  }
  if (output == S4 || output == U4) {
    return error_message("Unsupported 4-bit integer output type.");
  }

  // A no-op conversion only moves data around.
  if (input == output) {
    return IsTritonSupportedDataTypeForOpcode(input, HloOpcode::kCopy,
                                              gpu_version);
  }

  if (!IsTritonSupportedDataType(input, gpu_version)) {
    return CodegenDecision::Forbid(
        absl::StrCat("Unsupported input type for conversion: ",
                     primitive_util::LowercasePrimitiveTypeName(input)));
  }
  if (!IsTritonSupportedDataType(output, gpu_version)) {
    return CodegenDecision::Forbid(
        absl::StrCat("Unsupported output type for conversion: ",
                     primitive_util::LowercasePrimitiveTypeName(output)));
  }

  return CodegenDecision::Allow();
}

// Set of binary element-wise ops that are genuinely supported by Triton.
absl::flat_hash_set<HloOpcode> TritonSupportedBinaryElementwiseOps(
    PrimitiveType element_type, const se::GpuComputeCapability& gpu_version) {
  if (primitive_util::IsComplexType(element_type)) {
    return {};
  }
  if (element_type == PrimitiveType::S4 || element_type == PrimitiveType::U4 ||
      element_type == PrimitiveType::F8E5M2 ||
      element_type == PrimitiveType::F8E4M3FN ||
      (gpu_version.IsRocm() && element_type == PrimitiveType::F8E5M2FNUZ) ||
      (gpu_version.IsRocm() && element_type == PrimitiveType::F8E4M3FNUZ)) {
    return {};
  }

  absl::flat_hash_set<HloOpcode> ret{HloOpcode::kAdd, HloOpcode::kCompare,
                                     HloOpcode::kMaximum, HloOpcode::kMinimum,
                                     HloOpcode::kMultiply};

  if (element_type == PrimitiveType::PRED) {
    ret.insert(HloOpcode::kAnd);
    ret.insert(HloOpcode::kOr);
    ret.insert(HloOpcode::kXor);
    return ret;
  }

  ret.insert(HloOpcode::kSubtract);

  if (primitive_util::IsIntegralType(element_type)) {
    ret.insert(HloOpcode::kDivide);
    ret.insert(HloOpcode::kAnd);
    ret.insert(HloOpcode::kOr);
    ret.insert(HloOpcode::kXor);
    ret.insert(HloOpcode::kRemainder);
    ret.insert(HloOpcode::kShiftLeft);
    ret.insert(HloOpcode::kShiftRightArithmetic);
    ret.insert(HloOpcode::kShiftRightLogical);
  }

  if (element_type == PrimitiveType::F32 ||
      element_type == PrimitiveType::F64) {
    ret.insert(HloOpcode::kAtan2);
    ret.insert(HloOpcode::kDivide);
    ret.insert(HloOpcode::kRemainder);
    ret.insert(HloOpcode::kPower);
  }
  if (element_type == PrimitiveType::BF16 ||
      element_type == PrimitiveType::F16) {
    ret.insert(HloOpcode::kAtan2);
    ret.insert(HloOpcode::kPower);
    ret.insert(HloOpcode::kRemainder);
    ret.insert(HloOpcode::kDivide);
  }

  return ret;
}

// Set of ternary elementwise ops that are genuinely supported by Triton.
absl::flat_hash_set<HloOpcode> TritonSupportedTernaryElementwiseOps(
    PrimitiveType element_type, const se::GpuComputeCapability& gpu_version) {
  if (primitive_util::IsComplexType(element_type)) {
    return {};
  }
  if (element_type == PrimitiveType::S4 || element_type == PrimitiveType::U4) {
    return {};
  }

  if (element_type == PrimitiveType::F8E5M2 ||
      element_type == PrimitiveType::F8E4M3FN ||
      (gpu_version.IsRocm() && element_type == PrimitiveType::F8E5M2FNUZ) ||
      (gpu_version.IsRocm() && element_type == PrimitiveType::F8E4M3FNUZ)) {
    return {HloOpcode::kSelect};
  }

  absl::flat_hash_set<HloOpcode> ret{HloOpcode::kSelect, HloOpcode::kClamp};
  const auto* cuda_cc = gpu_version.cuda_compute_capability();
  const auto* rocm_cc = gpu_version.rocm_compute_capability();
  if (element_type == PrimitiveType::F32 ||
      element_type == PrimitiveType::F64 ||
      (element_type == PrimitiveType::F16 &&
       (gpu_version.IsRocm() ||
        (cuda_cc != nullptr && cuda_cc->IsAtLeast(5, 3)))) ||
      (element_type == PrimitiveType::BF16 &&
       ((cuda_cc != nullptr && cuda_cc->IsAtLeastAmpere()) ||
        (rocm_cc != nullptr && rocm_cc->gfx1250())))) {
    ret.insert(HloOpcode::kFma);
  }
  return ret;
}

// Returns `true` if the given opcode and element type correspond to a n-ary
// elementwise op that is genuinely supported by Triton. The caller is
// responsible for ensuring that the relevant data type is supported on the
// device of interest.
bool IsTritonSupportedElementwise(HloOpcode opcode, PrimitiveType element_type,
                                  const se::GpuComputeCapability& gpu_version) {
  return TritonSupportedUnaryElementwiseOps(element_type, gpu_version)
             .contains(opcode) ||
         TritonSupportedBinaryElementwiseOps(element_type, gpu_version)
             .contains(opcode) ||
         TritonSupportedTernaryElementwiseOps(element_type, gpu_version)
             .contains(opcode);
}

CodegenDecision IsTritonSupportedInstructionImpl(
    const HloInstruction& instr, const se::GpuComputeCapability& gpu_version);

CodegenDecision CanTritonHandleScan(
    const HloInstruction& instr, const se::GpuComputeCapability& gpu_version) {
  const HloScanInstruction& scan = *Cast<HloScanInstruction>(&instr);

  if (!scan.shape().IsTuple()) {
    return CodegenDecision::Forbid("Scan must return a tuple.");
  }
  if (scan.inputs().size() != 1 || scan.num_carries() != 1) {
    return CodegenDecision::Forbid(
        "Only single-input, single-carry scans are supported in Triton.");
  }

  if (!IsTritonSupportedComputation(*scan.to_apply(), gpu_version)) {
    return CodegenDecision::Forbid("Unsupported scan computation by Triton.");
  }

  if (scan.is_associative() != TRI_STATE_TRUE) {
    return CodegenDecision::Forbid(
        "Triton requires the scan combiner to be associative.");
  }

  // Mirrors EmitScan. Support is re-checked after FloatNormalization (e.g. by
  // BlockLevelEmitterBackend), which may wrap the bf16 add in converts.
  if (!xtile::IsAdditiveScanCombiner(*scan.to_apply())) {
    return CodegenDecision::Forbid(
        "Only additive scans are supported in Triton.");
  }

  switch (scan.shape().tuple_shapes(0).element_type()) {
    case PrimitiveType::F8E4M3FN:
    case PrimitiveType::F8E5M2:
    case PrimitiveType::F8E5M2FNUZ:
    case PrimitiveType::F8E4M3FNUZ:
      // ScanOpConversion::emitFastScan doesn't support F8 types.
      return CodegenDecision::Forbid("fp8 are not supported for scans.");
    default:
      break;
  }
  return CodegenDecision::Allow();
}

CodegenDecision CanTritonHandleReduce(
    const HloReduceInstruction& reduce,
    const se::GpuComputeCapability& gpu_version) {
  for (const HloInstruction* input : reduce.inputs()) {
    PrimitiveType element_type = input->shape().element_type();
    if (element_type == PrimitiveType::F8E4M3FN ||
        element_type == PrimitiveType::F8E5M2 ||
        (gpu_version.IsRocm() && element_type == PrimitiveType::F8E5M2FNUZ) ||
        (gpu_version.IsRocm() && element_type == PrimitiveType::F8E4M3FNUZ)) {
      return CodegenDecision::Forbid(
          "F8E4M3FN and F8E5M2 are not supported for reductions.");
    }
  }

  // A combiner that ignores its accumulators or its inputs has no neutral
  // value to mask the padding of a tile with, see
  // `CombinerResultsUseAccumulatorAndInput`. Whether a tile is padded is not
  // known here, so always fall back to the native emitter.
  if (!xtile::CombinerResultsUseAccumulatorAndInput(*reduce.to_apply())) {
    return CodegenDecision::Forbid(
        "Each result of the reduction computation has to depend on an "
        "accumulator and an input.");
  }

  if (!IsTritonSupportedComputation(*reduce.to_apply(), gpu_version)) {
    return CodegenDecision::Forbid(
        "Unsupported reduction computation by Triton.");
  }

  if (reduce.dimensions().empty()) {
    return CodegenDecision::Forbid(
        "Reduction must have at least one dimension.");
  }

  return CodegenDecision::Allow();
}

CodegenDecision IsTritonSupportedAllReduce(
    const HloAllReduceInstruction& all_reduce,
    const se::GpuComputeCapability& gpu_version) {
  if (all_reduce.replica_groups().empty()) {
    return CodegenDecision::Forbid("All-reduce does not have replica groups.");
  }
  if (all_reduce.shape().element_type() == PrimitiveType::F8E4M3FN ||
      all_reduce.shape().element_type() == PrimitiveType::F8E5M2 ||
      all_reduce.shape().element_type() == PrimitiveType::S4 ||
      all_reduce.shape().element_type() == PrimitiveType::U4) {
    return CodegenDecision::Forbid(
        "4-bit integer, F8E4M3FN and F8E5M2 are not supported for "
        "all-reduces.");
  }

  bool is_triton_supported_all_reduce_computation = absl::c_all_of(
      all_reduce.to_apply()->instructions(), [&](const HloInstruction* instr) {
        return IsTritonSupportedInstructionImpl(*instr, gpu_version)
            .IsAllowed();
      });
  if (!is_triton_supported_all_reduce_computation) {
    return CodegenDecision::Forbid(
        "Unsupported all-reduce computation by Triton.");
  }

  return CodegenDecision::Allow();
}

CodegenDecision IsTritonSupportedReduceScatter(
    const HloReduceScatterInstruction& reduce_scatter,
    const se::GpuComputeCapability& gpu_version) {
  if (!reduce_scatter.shape().IsArray()) {
    return CodegenDecision::Forbid(
        "Only non-tuple reduce-scatters are supported.");
  }
  if (reduce_scatter.replica_groups().empty()) {
    return CodegenDecision::Forbid(
        "Reduce-scatter does not have replica groups.");
  }
  if (reduce_scatter.shape().element_type() == PrimitiveType::F8E4M3FN ||
      reduce_scatter.shape().element_type() == PrimitiveType::F8E5M2 ||
      reduce_scatter.shape().element_type() == PrimitiveType::S4 ||
      reduce_scatter.shape().element_type() == PrimitiveType::U4) {
    return CodegenDecision::Forbid(
        "4-bit integer, F8E4M3FN and F8E5M2 are not supported for "
        "reduce-scatters.");
  }

  bool is_triton_supported_reduce_scatter_computation = absl::c_all_of(
      reduce_scatter.to_apply()->instructions(),
      [&](const HloInstruction* instr) {
        return IsTritonSupportedInstructionImpl(*instr, gpu_version)
            .IsAllowed();
      });
  if (!is_triton_supported_reduce_scatter_computation) {
    return CodegenDecision::Forbid(
        "Unsupported reduce-scatter computation by Triton.");
  }

  return CodegenDecision::Allow();
}

CodegenDecision IsTritonSupportedAllToAll(
    const HloAllToAllInstruction& all_to_all) {
  if (!all_to_all.shape().IsArray() ||
      !all_to_all.split_dimension().has_value()) {
    return CodegenDecision::Forbid(
        "Only array all-to-alls with split_dimension are supported.");
  }
  if (all_to_all.replica_groups().empty()) {
    return CodegenDecision::Forbid("All-to-all does not have replica groups.");
  }
  return CodegenDecision(all_to_all.shape().element_type() != S4,
                         "S4 is not supported.");
}

absl::Status CheckSupportedCheckDotDimensions(const HloDotInstruction& dot) {
  const DotDimensionNumbers& dim_numbers = dot.dot_dimension_numbers();
  // Only checking one side of bach and contracting dimensions, since they must
  // be the same for left and right.
  if (dim_numbers.lhs_contracting_dimensions_size() != 1) {
    return absl::UnimplementedError(absl::StrCat(
        "Exactly one contracting dimension is supported, got ",
        absl::StrJoin(dim_numbers.lhs_contracting_dimensions(), ",")));
  }
  return absl::OkStatus();
}

CodegenDecision IsSupportedDotAlgorithm(
    PrecisionConfig::Algorithm algorithm,
    const se::GpuComputeCapability& gpu_version) {
  switch (algorithm) {
    case PrecisionConfig::ALG_UNSET:
    case PrecisionConfig::ALG_DOT_F16_F16_F16:
    case PrecisionConfig::ALG_DOT_F32_F32_F32:
    case PrecisionConfig::ALG_DOT_F16_F16_F32:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X3:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X6:
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32:
    case PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3:
    case PrecisionConfig::ALG_DOT_BF16_BF16_F32_X9:
    case PrecisionConfig::ALG_DOT_F64_F64_F64:
      return CodegenDecision::Allow();
    case PrecisionConfig::ALG_DOT_BF16_BF16_BF16:
      if (gpu_version.IsRocm()) {
        return CodegenDecision::Allow();
      }
      break;
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32:
    case PrecisionConfig::ALG_DOT_ANY_F8_ANY_F8_F32_FAST_ACCUM:
    default:
      break;
  }

  return CodegenDecision::Forbid(
      absl::StrCat("Unsupported dot algorithm: ",
                   PrecisionConfig::Algorithm_Name(algorithm)));
}

CodegenDecision AreTypesSupportedByAlgUnsetDot(
    PrimitiveType input_type, PrimitiveType result_type,
    const se::GpuComputeCapability& gpu_version) {
  if (input_type == F64 && result_type != F64) {
    return CodegenDecision::Forbid(
        "Dot operation only supports F64 result type for F64 input type.");
  }

  if (input_type == F8E4M3FN || result_type == F8E4M3FN) {
    if (auto* cuda_cc = gpu_version.cuda_compute_capability();
        cuda_cc && !cuda_cc->IsAtLeastHopper()) {
      return CodegenDecision::Forbid(
          "Dot operation for F8E4M3FN is not supported before Hopper.");
    }
  }

  std::vector<PrimitiveType> supported_float_types = {BF16, F16,      F32,
                                                      F64,  F8E4M3FN, F8E5M2};
  if (gpu_version.IsRocm()) {
    supported_float_types.insert(supported_float_types.end(),
                                 {F8E4M3FNUZ, F8E5M2FNUZ});
  }

  if (absl::c_linear_search(supported_float_types, input_type)) {
    return CodegenDecision::Allow();
  }

  if ((input_type == S8 || input_type == U8) &&
      (result_type == S32 || result_type == U32)) {
    return CodegenDecision::Allow();
  }

  auto partially_supported_integer_types = {S4, S8,  S16, S32, S64, U4,
                                            U8, U16, U32, U64, PRED};
  if (absl::c_linear_search(partially_supported_integer_types, input_type)) {
    if (absl::c_linear_search(partially_supported_integer_types, result_type)) {
      return CodegenDecision::Forbid(
          "Dot operation does not support these integer types.");
    }
    if (primitive_util::IsFloatingPointType(result_type)) {
      return CodegenDecision::Forbid(
          "Dot operation does not support floating point input and integer "
          "result types.");
    }
    return CodegenDecision::Allow();
  }

  return CodegenDecision::Forbid(absl::StrCat(
      "Unsupported types: input=", input_type, ", result=", result_type));
}

// Checks whether the conversions generated during the lowering of the relevant
// dot algorithm for the relevant input and output types are supported by
// Triton.
//
// When the algorithm is `ALG_UNSET`, nothing is checked.
CodegenDecision AreDotAlgorithmInputAndOutputConversionsSupported(
    PrecisionConfig::Algorithm algorithm, PrimitiveType lhs_type,
    PrimitiveType rhs_type, PrimitiveType result_type,
    const se::GpuComputeCapability& gpu_version) {
  if (algorithm == PrecisionConfig::ALG_UNSET) {
    return CodegenDecision::Allow();
  }

  auto forbid = [&algorithm](absl::string_view message) {
    return CodegenDecision::Forbid(
        absl::StrCat(message, " for dot algorithm ",
                     PrecisionConfig::Algorithm_Name(algorithm)));
  };

  absl::StatusOr<std::vector<PrimitiveType>> allowed_operands_types_or =
      algorithm_util::GetAllowedOperandsTypeForAlgorithm(algorithm);
  absl::StatusOr<PrimitiveType> expected_accumulator_type =
      algorithm_util::GetDotAccumulatorType(algorithm);
  if (!allowed_operands_types_or.ok() || !expected_accumulator_type.ok()) {
    return forbid("Failed to recover operands types or accumulator type");
  }
  CHECK(!allowed_operands_types_or->empty());

  if (result_type != *expected_accumulator_type) {
    if (!IsTritonSupportedConversion(*expected_accumulator_type, result_type,
                                     gpu_version) ||
        !IsTritonSupportedConversion(result_type, *expected_accumulator_type,
                                     gpu_version)) {
      return forbid("Unsupported result conversion");
    }
  }

  if (algorithm == PrecisionConfig::ALG_DOT_F64_F64_F64 &&
      primitive_util::BitWidth(lhs_type) < 32 &&
      (gpu_version.IsRocm() ||
       !gpu_version.cuda_compute_capability()->IsAtLeastBlackwell())) {
    return forbid("Unsupported BF16 on GPUs on ROCm and before Blackwell");
  }

  if (allowed_operands_types_or->size() != 1) {
    if (lhs_type == rhs_type &&
        absl::c_linear_search(*allowed_operands_types_or, lhs_type)) {
      // No conversion necessary.
      return CodegenDecision::Allow();
    }
    // We may need to handle that in the future.
    return forbid("Unsupported operand types");
  }

  PrimitiveType expected_operands_type = allowed_operands_types_or->front();

  if (lhs_type != expected_operands_type &&
      !IsTritonSupportedConversion(expected_operands_type, lhs_type,
                                   gpu_version)) {
    return forbid("Unsupported lhs conversion");
  }
  if (rhs_type != expected_operands_type &&
      !IsTritonSupportedConversion(expected_operands_type, rhs_type,
                                   gpu_version)) {
    return forbid("Unsupported rhs conversion");
  }

  return CodegenDecision::Allow();
}

CodegenDecision IsTritonSupportedDot(
    const HloDotInstruction& dot, const se::GpuComputeCapability& gpu_version) {
  PrimitiveType result_type = dot.shape().element_type();
  PrimitiveType lhs_type = dot.operand(0)->shape().element_type();
  PrimitiveType rhs_type = dot.operand(1)->shape().element_type();

  auto types_are = [&](PrimitiveType compare1, PrimitiveType compare2) {
    return (lhs_type == compare1 && rhs_type == compare2) ||
           (lhs_type == compare2 && rhs_type == compare1);
  };
  // TODO(b/393299275): add support tests for mixed types.
  const bool mixed_fp8_ok =
      types_are(F8E5M2, F8E4M3FN) ||
      (gpu_version.IsRocm() && types_are(F8E5M2FNUZ, F8E4M3FNUZ));
  if (lhs_type != rhs_type && !mixed_fp8_ok) {
    return CodegenDecision::Forbid(
        "Dot operation only supports same types for lhs and rhs.");
  }

  if (result_type == PrimitiveType::S4 || result_type == PrimitiveType::U4) {
    return CodegenDecision::Forbid("4-bit integer is not supported.");
  }

  absl::Status status = CheckSupportedCheckDotDimensions(dot);
  if (!status.ok()) {
    return CodegenDecision::Forbid(status.message());
  }

  const PrecisionConfig& precision_config = dot.precision_config();
  const PrecisionConfig::Algorithm algorithm = precision_config.algorithm();

  if (!IsSupportedDotAlgorithm(algorithm, gpu_version)) {
    return CodegenDecision::Forbid(
        absl::StrCat("Unsupported dot algorithm: ",
                     PrecisionConfig::Algorithm_Name(algorithm)));
  }

  if (algorithm == PrecisionConfig::ALG_UNSET) {
    if (CodegenDecision decision =
            AreTypesSupportedByAlgUnsetDot(lhs_type, result_type, gpu_version);
        !decision) {
      return decision;
    }
    if (CodegenDecision decision =
            AreTypesSupportedByAlgUnsetDot(rhs_type, result_type, gpu_version);
        !decision) {
      return decision;
    }
  }

  if (CodegenDecision conversion_decision =
          AreDotAlgorithmInputAndOutputConversionsSupported(
              algorithm, lhs_type, rhs_type, result_type, gpu_version);
      !conversion_decision) {
    return conversion_decision;
  }

  return CodegenDecision::Allow();
}

bool IsBlock16ScaledOperand(const Shape& operand, const Shape& scale,
                            absl::Span<const int64_t> contracting_dims) {
  if (!xtile::IsTritonDotScaledOperandType(operand.element_type()) ||
      scale.dimensions().size() != operand.dimensions().size() ||
      contracting_dims.size() != 1) {
    return false;
  }
  int64_t k_dim = contracting_dims[0];
  int64_t scale_k = scale.dimensions(k_dim);
  return scale_k > 0 && scale_k * 16 == operand.dimensions(k_dim);
}

CodegenDecision CheckBlackwellScaledDotSupport(
    const HloScaledDotInstruction& dot) {
  const Shape& lhs = dot.operand(0)->shape();
  const Shape& rhs = dot.operand(1)->shape();
  const Shape& lhs_scale = dot.operand(2)->shape();
  const Shape& rhs_scale = dot.operand(3)->shape();
  const DotDimensionNumbers& dnums = dot.dot_dimension_numbers();
  bool lhs_block16 = IsBlock16ScaledOperand(lhs, lhs_scale,
                                            dnums.lhs_contracting_dimensions());
  bool rhs_block16 = IsBlock16ScaledOperand(rhs, rhs_scale,
                                            dnums.rhs_contracting_dimensions());
  bool is_nvfp4 =
      lhs.element_type() == F4E2M1FN && rhs.element_type() == F4E2M1FN &&
      lhs_scale.element_type() == F8E4M3FN &&
      rhs_scale.element_type() == F8E4M3FN && lhs_block16 && rhs_block16;
  if ((lhs_block16 || rhs_block16) && !is_nvfp4) {
    return CodegenDecision::Forbid(
        "Triton's Blackwell MMA lowering only supports block-16 scaled dots "
        "for NVFP4 (F4E2M1FN with F8E4M3FN scales).");
  }
  return CodegenDecision::Allow();
}

CodegenDecision IsTritonSupportedScaledDot(
    const HloScaledDotInstruction& dot,
    const se::GpuComputeCapability& gpu_version) {
  if (gpu_version.IsCuda()) {
    auto cc = gpu_version.cuda_compute_capability();
    if (!cc || !cc->IsAtLeastAmpere()) {
      return CodegenDecision::Forbid(
          "Scaled dot is not supported by Triton for pre-Ampere GPUs.");
    }
  } else if (!gpu_version.IsRocm()) {
    return CodegenDecision::Forbid(
        "Scaled dot is only supported on CUDA and ROCm.");
  }
  CHECK_GE(dot.operand_count(), 4);
  const DotDimensionNumbers& dnums = dot.dot_dimension_numbers();
  int64_t lhs_rank = dot.operand(0)->shape().dimensions().size();
  int64_t rhs_rank = dot.operand(1)->shape().dimensions().size();
  if (lhs_rank <= dnums.lhs_batch_dimensions_size() +
                      dnums.lhs_contracting_dimensions_size() ||
      rhs_rank <= dnums.rhs_batch_dimensions_size() +
                      dnums.rhs_contracting_dimensions_size()) {
    return CodegenDecision::Forbid(
        "Scaled dot requires at least one non-contracting dimension on both "
        "operands in Triton.");
  }
  PrimitiveType lhs_type = dot.operand(0)->shape().element_type();
  PrimitiveType rhs_type = dot.operand(1)->shape().element_type();
  std::vector<PrimitiveType> supported_types = {F8E4M3FN, F4E2M1FN, F8E5M2,
                                                BF16};
  if (!absl::c_linear_search(supported_types, lhs_type)) {
    return CodegenDecision::Forbid(absl::StrCat(
        "Unsupported LHS operand type: ", PrimitiveType_Name(lhs_type)));
  }
  if (!absl::c_linear_search(supported_types, rhs_type)) {
    return CodegenDecision::Forbid(absl::StrCat(
        "Unsupported RHS operand type: ", PrimitiveType_Name(rhs_type)));
  }
  PrimitiveType lhs_scale_type = dot.operand(2)->shape().element_type();
  PrimitiveType rhs_scale_type = dot.operand(3)->shape().element_type();
  // Lowering tt.dot_scaled with F8E4M3FN operands or scales needs F8E4M3FN
  // conversions, which Triton only supports from Ada onwards.
  if (const auto* cc = gpu_version.cuda_compute_capability();
      cc && !cc->IsAtLeastAda() &&
      absl::c_linear_search(
          std::vector<PrimitiveType>{lhs_type, rhs_type, lhs_scale_type,
                                     rhs_scale_type},
          F8E4M3FN)) {
    return CodegenDecision::Forbid(
        "Scaled dot with F8E4M3FN is not supported by Triton before Ada.");
  }
  std::vector<PrimitiveType> supported_scale_types = {F8E4M3FN, F8E5M2,
                                                      F8E8M0FNU, S8};
  // tt.dot_scaled only dequantizes some operand types; a scale on any other
  // operand type is dropped, so it has to be all ones to be emittable.
  if (xtile::IsTritonDotScaledOperandType(lhs_type)) {
    if (!absl::c_linear_search(supported_scale_types, lhs_scale_type)) {
      return CodegenDecision::Forbid(absl::StrCat(
          "Unsupported LHS scale type: ", PrimitiveType_Name(lhs_scale_type)));
    }
  } else if (!xtile::IsAllOnesScale(*dot.operand(2))) {
    return CodegenDecision::Forbid(
        absl::StrCat("LHS scale is ignored for operand type ",
                     PrimitiveType_Name(lhs_type), " but is not all ones."));
  }
  if (xtile::IsTritonDotScaledOperandType(rhs_type)) {
    if (!absl::c_linear_search(supported_scale_types, rhs_scale_type)) {
      return CodegenDecision::Forbid(absl::StrCat(
          "Unsupported RHS scale type: ", PrimitiveType_Name(rhs_scale_type)));
    }
  } else if (!xtile::IsAllOnesScale(*dot.operand(3))) {
    return CodegenDecision::Forbid(
        absl::StrCat("RHS scale is ignored for operand type ",
                     PrimitiveType_Name(rhs_type), " but is not all ones."));
  }
  if (const auto* cc = gpu_version.cuda_compute_capability();
      cc && cc->IsAtLeastBlackwell()) {
    return CheckBlackwellScaledDotSupport(dot);
  }
  return CodegenDecision::Allow();
}

CodegenDecision IsTritonSupportedConcatenate(
    const HloConcatenateInstruction& concat) {
  if (concat.shape().element_type() == S4) {
    return CodegenDecision::Forbid("S4 is not supported.");
  }
  return CodegenDecision::Allow();
}

CodegenDecision IsTritonSupportedDynamicIndex(
    const HloDynamicIndexInstruction& instr) {
  for (const HloInstruction* index_operand : instr.index_operands()) {
    switch (index_operand->shape().element_type()) {
      case S8:
      case S16:
      case S32:
      case S64:
      case U8:
      case U16:
      case U32:
      case U64:
        break;  // supported
      default:
        return CodegenDecision::Forbid(
            "Dynamic slice/update-slice is only supported with S8, S16, S32, "
            "S64, U8, U16, U32, or U64 offsets.");
    }
  }
  return CodegenDecision(instr.shape().element_type() != S4,
                         "S4 is not supported.");
}

CodegenDecision IsTritonSupportedInstructionImpl(
    const HloInstruction& instr, const se::GpuComputeCapability& gpu_version) {
  if (internal::IsTritonUnsupportedOpcode(instr.opcode())) {
    return CodegenDecision::Forbid(
        absl::StrCat("Unsupported opcode ", HloOpcodeString(instr.opcode())));
  }

  // Special handling for instructions that have non-standard supported types.
  switch (instr.opcode()) {
    case HloOpcode::kConvert:
      return IsTritonSupportedConversion(
          instr.shape().element_type(),
          instr.operand(0)->shape().element_type(), gpu_version);
    case HloOpcode::kScaledDot:
      return IsTritonSupportedScaledDot(*Cast<HloScaledDotInstruction>(&instr),
                                        gpu_version);
    default:
      break;
  }

  CodegenDecision output_type_is_supported = CodegenDecision::Allow();
  if (instr.shape().IsTuple()) {
    for (const auto& shape : instr.shape().tuple_shapes()) {
      if (shape.IsTuple() || shape.IsToken()) {
        return CodegenDecision::Forbid(
            "Nested tuple or token shape is not supported.");
      }
      output_type_is_supported =
          output_type_is_supported.And(IsTritonSupportedDataTypeForOpcode(
              shape.element_type(), instr.opcode(), gpu_version));
    }
  } else {
    output_type_is_supported = IsTritonSupportedDataTypeForOpcode(
        instr.shape().element_type(), instr.opcode(), gpu_version);
  }

  if (!output_type_is_supported) {
    return CodegenDecision::Forbid(absl::StrCat(
        "Unsupported output data type: ", output_type_is_supported.Explain()));
  }

  CodegenDecision input_types_are_supported = CodegenDecision(
      absl::c_all_of(instr.operands(), [&](const HloInstruction* operand) {
        return IsTritonSupportedDataTypeForOpcode(
            operand->shape().element_type(), instr.opcode(), gpu_version);
      }));

  if (!input_types_are_supported) {
    return CodegenDecision::Forbid(absl::StrCat(
        "Unsupported input data type: ", input_types_are_supported.Explain()));
  }

  if (const auto* concat = DynCast<HloConcatenateInstruction>(&instr)) {
    return IsTritonSupportedConcatenate(*concat);
  }

  // Special handling for the kPad instruction. High edge padding is always
  // supported; low edge padding requires
  // xla_experimental_tiling_options=low_padding (or all); interior padding is
  // not supported.
  if (instr.opcode() == HloOpcode::kPad) {
    auto pad = Cast<HloPadInstruction>(&instr);
    bool allow_low_padding = IsExperimentalTilingOptionEnabled(
        instr, DebugOptions::EXPERIMENTAL_TILING_OPTION_LOW_PADDING);
    bool no_op = true;
    for (const auto& dim_config : pad->padding_config().dimensions()) {
      if (dim_config.interior_padding() != 0) {
        return CodegenDecision::Forbid(
            "Only low and high edge padding are supported.");
      }
      if (!allow_low_padding && dim_config.edge_padding_low() != 0) {
        return CodegenDecision::Forbid(
            "Low padding requires "
            "xla_experimental_tiling_options=low_padding.");
      }
      no_op = no_op && dim_config.edge_padding_low() == 0 &&
              dim_config.edge_padding_high() == 0;
    }
    if (no_op) {
      return CodegenDecision::Forbid("No-op pad ops are not allowed.");
    }
    return CodegenDecision(pad->shape().element_type() != S4,
                           "S4 is not supported.");
  }

  // Const is technically an elementwise op, so this check must be before the
  // elementwise check.
  if (instr.opcode() == HloOpcode::kConstant) {
    if (instr.shape().element_type() == PrimitiveType::S4) {
      return CodegenDecision::Forbid("S4 is not supported.");
    }
    return CodegenDecision(ShapeUtil::IsEffectiveScalar(instr.shape()),
                           "Only scalar constants are supported in Triton.");
  }

  if (instr.opcode() == HloOpcode::kIota) {
    PrimitiveType element_type = instr.shape().element_type();
    return CodegenDecision(
        element_type != PrimitiveType::F8E4M3FN &&
            element_type != PrimitiveType::F8E5M2 &&
            !(gpu_version.IsRocm() &&
              element_type == PrimitiveType::F8E4M3FNUZ) &&
            !(gpu_version.IsRocm() &&
              element_type == PrimitiveType::F8E5M2FNUZ) &&
            element_type != PrimitiveType::S4,
        "F8E4M3FN, F8E5M2 and S4 are not supported for iota.");
  }

  switch (instr.opcode()) {
    case HloOpcode::kScan:
      return CanTritonHandleScan(instr, gpu_version);
    case HloOpcode::kReduce: {
      return CanTritonHandleReduce(*Cast<HloReduceInstruction>(&instr),
                                   gpu_version);
    }
    case HloOpcode::kParameter:
      return CodegenDecision::Allow();
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
      return IsTritonSupportedDynamicIndex(
          *Cast<HloDynamicIndexInstruction>(&instr));
    case HloOpcode::kBitcast:
      if (ShapeUtil::ElementsIn(instr.operand(0)->shape()) !=
          ShapeUtil::ElementsIn(instr.shape())) {
        return CodegenDecision::Forbid(
            "only bitcasts with the same number of elements are supported");
      }
      // With Triton we use i1 type for PRED, while on HLO level we assume that
      // PRED takes 8 bits.
      {
        PrimitiveType operand_type = instr.operand(0)->shape().element_type();
        PrimitiveType result_type = instr.shape().element_type();
        if (result_type != operand_type &&
            (result_type == PRED || operand_type == PRED)) {
          return CodegenDecision::Forbid(
              "bitcasts with different element types are not supported if PRED "
              "is involved");
        }
        return CodegenDecision(result_type != S4, "S4 is not supported.");
      }
    case HloOpcode::kBroadcast:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kSlice:
    case HloOpcode::kTranspose:
      return CodegenDecision(instr.shape().element_type() != S4,
                             "S4 is not supported.");
    case HloOpcode::kDot:
      return IsTritonSupportedDot(*Cast<HloDotInstruction>(&instr),
                                  gpu_version);
    case HloOpcode::kScaledDot:
      return IsTritonSupportedScaledDot(*Cast<HloScaledDotInstruction>(&instr),
                                        gpu_version);
    case HloOpcode::kFusion:
      return CodegenDecision::Forbid("Nested fusions are not supported.");
    case HloOpcode::kAllReduce:
      return IsTritonSupportedAllReduce(*Cast<HloAllReduceInstruction>(&instr),
                                        gpu_version);
    case HloOpcode::kAllGather:
      return CodegenDecision(
          !primitive_util::IsSubByteNonPredType(instr.shape().element_type()),
          "Sub-byte types are not supported for AllGather.");
    case HloOpcode::kAllToAll:
      return IsTritonSupportedAllToAll(*Cast<HloAllToAllInstruction>(&instr));
    case HloOpcode::kReduceScatter:
      return IsTritonSupportedReduceScatter(
          *Cast<HloReduceScatterInstruction>(&instr), gpu_version);
    default:
      // Not all instructions have a special handling.
      break;
  }

  if (instr.IsElementwise()) {
    if (!IsTritonSupportedElementwise(
            instr.opcode(),
            // Use the last operand below in order to support both `compare`
            // and `select` which have a fixed PRED type in the output and first
            // operand.
            instr.operand(instr.operand_count() - 1)->shape().element_type(),
            gpu_version)) {
      return CodegenDecision::Forbid("Unsupported elementwise operation.");
    }
    return CodegenDecision::Allow();
  }
  return CodegenDecision::Forbid(absl::StrCat("Unsupported instruction opcode ",
                                              HloOpcodeString(instr.opcode())));
}

CodegenDecision IsTritonSupportedComputationImpl(
    const HloComputation& computation,
    const se::GpuComputeCapability& gpu_compute_capability,
    CodegenDecision (*is_supported_instruction)(
        const HloInstruction&, const se::GpuComputeCapability&)) {
  if (!IsTritonEnabledInBuild()) {
    return CodegenDecision::Forbid("XLA was built without Triton support.");
  }
  VLOG(3) << "IsTritonSupportedComputation: " << computation.ToString();
  for (const HloInstruction* instruction : computation.instructions()) {
    // TODO(b/452478982): This check can be removed if we support Tuple ops
    // generally.
    if (instruction == computation.root_instruction() &&
        instruction->opcode() == HloOpcode::kTuple) {
      if (instruction->shape().tuple_shapes().empty()) {
        return CodegenDecision::Forbid("Empty tuple shape is not supported.");
      }
      if (absl::c_any_of(instruction->shape().tuple_shapes(),
                         [](const Shape& shape) {
                           return shape.IsTuple() || shape.IsToken();
                         })) {
        return CodegenDecision::Forbid(
            "Nested tuple or token shape is not supported.");
      }
      // While Tuple is not generally supported by Triton codegen, it is
      // supported for fusion roots.
      continue;
    }
    if (instruction->opcode() == HloOpcode::kGetTupleElement &&
        ((instruction->operand(0)->opcode() == HloOpcode::kScan &&
          instruction->tuple_index() == 0) ||
         instruction->operand(0)->opcode() == HloOpcode::kReduce)) {
      // While GetTupleElement is not generally supported by Triton codegen, it
      // is supported for scan and variadic reduce results.
      continue;
    }
    if (CodegenDecision can_codegen =
            is_supported_instruction(*instruction, gpu_compute_capability);
        !can_codegen) {
      return can_codegen;
    }
  }
  return CodegenDecision::Allow();
}

}  // namespace

namespace internal {
bool IsTritonUnsupportedOpcode(HloOpcode opcode) {
  switch (opcode) {
    case HloOpcode::kDotGeneral:
    case HloOpcode::kDynamicReshape:
    case HloOpcode::kExp2:
    case HloOpcode::kGather:
    case HloOpcode::kLog2:
    case HloOpcode::kMulhi:
    case HloOpcode::kRaggedDot:
    case HloOpcode::kReduceWindow:
    case HloOpcode::kScatter:
    case HloOpcode::kSelectAndScatter:
    case HloOpcode::kSetDimensionSize:
    case HloOpcode::kShuffle:
      return true;
    default:
      return false;
  }
}

}  // namespace internal

absl::Status EnsureTritonSupportsComputeCapability(
    const se::GpuComputeCapability& gpu_compute_capability) {
  if (!IsTritonEnabledInBuild()) {
    return absl::FailedPreconditionError(
        "XLA was built without Triton support.");
  }
  auto cuda_compute_capability =
      gpu_compute_capability.cuda_compute_capability();
  auto rocm_compute_capability =
      gpu_compute_capability.rocm_compute_capability();
  if (!cuda_compute_capability && !rocm_compute_capability) {
    return absl::FailedPreconditionError(
        "Triton support is only enabled for CUDA and ROCm GPUs.");
  }

  if (cuda_compute_capability && !cuda_compute_capability->IsAtLeastAmpere()) {
    return absl::FailedPreconditionError(
        absl::StrCat("CUDA Triton support is only enabled for Ampere GPUs ",
                     "(compute capability 8.0) and up, but got compute ",
                     "capability ", cuda_compute_capability->major, ".",
                     cuda_compute_capability->minor, "."));
  }

  return absl::OkStatus();
}

CodegenDecision IsTritonSupportedInstruction(
    const HloInstruction& instr, const se::GpuComputeCapability& gpu_version) {
  if (!IsTritonEnabledInBuild()) {
    return CodegenDecision::Forbid("XLA was built without Triton support.");
  }
  CodegenDecision decision =
      IsTritonSupportedInstructionImpl(instr, gpu_version);
  VLOG(2) << absl::StrCat("IsTritonSupportedInstruction: ", instr.ToString(),
                          " ",
                          (decision.IsAllowed() ? "yes" : decision.Explain()));
  return decision;
}

CodegenDecision IsTritonSupportedInstructionForFusion(
    const HloInstruction& instr, const se::GpuComputeCapability& gpu_version) {
  // TODO(b/593322743): Remove this filter once PriorityFusion compile-time
  // scaling is improved. Verify b/592705587 (no compile-time/memory blowup on
  // Threefry dropout + Triton softmax fusions) before removing. Shift ops
  // remain supported by `IsTritonSupportedInstruction` so ConfigAssigner can
  // still select the block-level backend for fusions containing shifts.
  if (HloPredicateIsOp<HloOpcode::kShiftLeft, HloOpcode::kShiftRightArithmetic,
                       HloOpcode::kShiftRightLogical>(&instr)) {
    return CodegenDecision::Forbid(
        "Shift ops are temporarily disallowed during Triton fusion due to "
        "PriorityFusion compile-time regressions.");
  }
  // TODO(b/538565333): Remove this filter once PriorityFusion handles
  // dynamic-update-slice fusions without regressing existing schedules/compile
  // time. DynamicUpdateSlice remains supported by
  // `IsTritonSupportedInstruction` so block-level autotuning can evaluate
  // fusions containing it.
  if (instr.opcode() == HloOpcode::kDynamicUpdateSlice) {
    return CodegenDecision::Forbid(
        "DynamicUpdateSlice is temporarily disallowed during Triton fusion.");
  }
  return IsTritonSupportedInstruction(instr, gpu_version);
}

CodegenDecision IsTritonSupportedComputation(
    const HloComputation& computation,
    const se::GpuComputeCapability& gpu_compute_capability) {
  return IsTritonSupportedComputationImpl(computation, gpu_compute_capability,
                                          IsTritonSupportedInstruction);
}

CodegenDecision IsTritonSupportedFusionComputation(
    const HloComputation& computation,
    const se::GpuComputeCapability& gpu_compute_capability) {
  return IsTritonSupportedComputationImpl(
      computation, gpu_compute_capability,
      IsTritonSupportedInstructionForFusion);
}

bool IsTritonFusedComputation(const HloComputation& computation) {
  HloFusionInstruction* fusion =
      static_cast<HloFusionInstruction*>(computation.FusionInstruction());
  return fusion != nullptr &&
         fusion->fusion_kind() == HloInstruction::FusionKind::kCustom &&
         IsGpuFusionKind(*fusion, kTritonGemmFusionKind);
}

bool IsTritonGemm(const HloInstruction& instr) {
  if (instr.opcode() != HloOpcode::kFusion ||
      instr.called_computations().size() != 1) {
    return false;
  }
  if (!IsGpuFusionKind(instr, kTritonGemmFusionKind) &&
      !IsGpuFusionKind(instr, kTritonNestedGemmFusionKind)) {
    return false;
  }
  return absl::c_count_if(instr.fused_instructions(),
                          HloPredicateIsOp<HloOpcode::kDot>) == 1;
}

bool IsConcatenateAligned(const HloConcatenateInstruction& concat,
                          int64_t min_fragment_size) {
  int64_t concat_dim = concat.concatenate_dimension();
  // The last operand does not need to satisfy the alignment constraint.
  for (const HloInstruction* operand : llvm::drop_end(concat.operands())) {
    if (operand->shape().dimensions(concat_dim) % min_fragment_size != 0) {
      return false;
    }
  }
  return true;
}

}  // namespace gpu
}  // namespace xla
