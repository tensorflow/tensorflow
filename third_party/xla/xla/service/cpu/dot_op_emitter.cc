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

#include "xla/service/cpu/dot_op_emitter.h"

#include <algorithm>
#include <cstdint>
#include <optional>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "xla/backends/cpu/codegen/target_machine_features.h"
#include "xla/backends/cpu/core/cpu_options.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout.h"
#include "xla/primitive_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace cpu {

namespace {
// Returns true if we should call into multi-threaded Eigen routines.
bool ShouldUseMultiThreadedEigen(const HloModuleConfig& config) {
  return config.debug_options().xla_cpu_multi_thread_eigen();
}

// Returns true if YNNPACK dot fusion is enabled for `config`.
bool IsYnnDotEnabled(const HloModuleConfig& config) {
  const auto& extra_options =
      config.debug_options().xla_backend_extra_options();
  auto it = extra_options.find("xla_is_host_offload");
  if (it != extra_options.end() && it->second == "true") {
    return false;
  }
  const auto& fusion_types =
      config.debug_options().xla_cpu_experimental_ynn_fusion_type();
  return absl::c_linear_search(fusion_types,
                               DebugOptions::LIBRARY_FUSION_TYPE_DOT) ||
         absl::c_linear_search(
             fusion_types, DebugOptions::LIBRARY_FUSION_TYPE_INDIVIDUAL_DOT);
}

// Return whether the given shape is rank 2.
bool IsRank2(const Shape& shape) { return shape.dimensions().size() == 2; }

bool IsSimpleLayout(const Layout& layout) { return layout.tiles().empty(); }

// In a gemm operation where output = lhs * rhs, check whether the given shapes
// are valid for the operation.
bool AreGemmShapes(const Shape& lhs_shape, const Shape& rhs_shape,
                   const Shape& output_shape,
                   const TargetMachineFeatures& target_machine_features) {
  CHECK(!lhs_shape.has_layout() || IsSimpleLayout(lhs_shape.layout()))
      << lhs_shape.ToString();
  CHECK(!rhs_shape.has_layout() || IsSimpleLayout(rhs_shape.layout()))
      << rhs_shape.ToString();
  CHECK(!output_shape.has_layout() || IsSimpleLayout(output_shape.layout()))
      << output_shape.ToString();

  switch (output_shape.element_type()) {
    case BF16:
    case F16:
    case F32:
    case F64:
    case C64:
    case C128:
    case S32:
      return IsRank2(lhs_shape) && IsRank2(rhs_shape) && IsRank2(output_shape);
    default:
      return false;
  }
}

bool IsAlignedGemm(const DotInfo& dot_info,
                   const TargetMachineFeatures& target_machine_features) {
  if (ShapeUtil::IsZeroElementArray(dot_info.lhs_shape) ||
      ShapeUtil::IsZeroElementArray(dot_info.rhs_shape)) {
    return false;
  }

  return AreGemmShapes(dot_info.lhs_shape, dot_info.rhs_shape,
                       dot_info.result_shape, target_machine_features);
}

bool CanEmitTiledLlvmIrGemm(
    const HloModuleConfig& config, const DotInfo& dot_info,
    const TargetMachineFeatures& target_machine_features) {
  CHECK(IsAlignedGemm(dot_info, target_machine_features));

  int64_t m = dot_info.result_shape.dimensions(0);
  int64_t k = dot_info.lhs_shape.dimensions(
      dot_info.dim_nums.lhs_contracting_dimensions(0));
  int64_t n = dot_info.result_shape.dimensions(1);

  // Tiny GEMMs (max(m, k, n) < 8) are too small to benefit from library
  // dispatch, so route them to the tiled emitter even when multi-threaded Eigen
  // is enabled.
  bool very_small_gemm = std::max({m, k, n}) < 8;
  if (ShouldUseMultiThreadedEigen(config) && !very_small_gemm) {
    return false;
  }

  if (!options::ForceEnableExperimentalLlvmIrGemm(config)) {
    // TODO(sanjoy):  We should make these numbers micro-arch specific.
    bool small_gemm =
        k <= 128 && ((m <= 32 && n <= 128) || (m <= 128 && n <= 32));
    if (!small_gemm) {
      return false;
    }
  }

  bool lhs_canonical = dot_info.dim_nums.lhs_contracting_dimensions(0) == 1;
  bool rhs_canonical = dot_info.dim_nums.rhs_contracting_dimensions(0) == 0;

  if (!(lhs_canonical && rhs_canonical)) {
    return false;
  }

  if (dot_info.result_shape.element_type() == F16 ||
      dot_info.result_shape.element_type() == C64 ||
      dot_info.result_shape.element_type() == C128) {
    // TODO(sanjoy): This is probably easy to fix, but I want to keep the CL
    // adding this comment NFC.
    return false;
  }

  return true;
}

// Returns dot implementation strategy for non-batch dot operations.
DotImplementationStrategy GetNonBatchDotImplementationStrategy(
    const HloModuleConfig& config, const DotInfo& dot_info,
    const TargetMachineFeatures& target_machine_features,
    bool allow_runtime_calls) {
  PrimitiveType element_type = dot_info.result_shape.element_type();

  // Whether both operands have the same element type as the result. The tiled
  // GEMV/GEMM emitters require uniform element types; mixed-precision dots
  // (e.g. s8 x s8 -> s32, where the result type is wider than the operand types
  // due to preferred_element_type) must instead go to kEigen or kNaiveLlvmIr.
  bool operands_match_result_type =
      dot_info.lhs_shape.element_type() == element_type &&
      dot_info.rhs_shape.element_type() == element_type;

  // Batched dot either handled by a runtime call or expanded into a sequence
  // of non-batch dot operations.
  DCHECK(dot_info.dim_nums.lhs_batch_dimensions_size() == 0 &&
         dot_info.dim_nums.rhs_batch_dimensions_size() == 0)
      << "Dot operations must be non-batch";

  // Matrix-Vector products of floating point or integral type, or a
  // transpose-dot fusion of the same can be lowered to a tiled implementation.
  // When YNNPACK dot fusion is enabled, large M=1 GEMV operations with
  // YNNPACK-supported element types fall through to kEigen so that YNNPACK can
  // handle them; otherwise keep kTiledLlvmIrGemv because the Eigen path does
  // not parallelize for M=1.
  bool is_gemv = dot_info.result_shape.dimensions().size() <= 1 ||
                 (dot_info.result_shape.dimensions().size() == 2 &&
                  (dot_info.result_shape.dimensions(0) == 1 ||
                   dot_info.result_shape.dimensions(1) == 1));
  if (is_gemv &&
      (primitive_util::IsFloatingPointType(element_type) ||
       primitive_util::IsIntegralType(element_type)) &&
      operands_match_result_type) {
    // Mixed-precision integer dots supported by YNNPACK (e.g. s8/u8 -> s32)
    // have operands_match_result_type == false and already bypass this block.
    // Among uniform-precision types reaching here, YNNPACK only supports F32,
    // F64, and BF16.
    bool ynn_supported_type =
        element_type == F32 || element_type == F64 || element_type == BF16;
    if (!IsYnnDotEnabled(config) || !ynn_supported_type ||
        !allow_runtime_calls ||
        dot_info.result_shape.dimensions().size() <= 1 ||
        !IsAlignedGemm(dot_info, target_machine_features) ||
        CanEmitTiledLlvmIrGemm(config, dot_info, target_machine_features) ||
        dot_info.dim_nums.lhs_contracting_dimensions_size() != 1) {
      return DotImplementationStrategy::kTiledLlvmIrGemv;
    }
    int64_t m = dot_info.result_shape.dimensions(0);
    int64_t k = dot_info.lhs_shape.dimensions(
        dot_info.dim_nums.lhs_contracting_dimensions(0));
    int64_t n = dot_info.result_shape.dimensions(1);
    if (m != 1 || n <= 3 || k <= 128 || k < n ||
        (m * k * n <= (int64_t{1} << 19))) {
      return DotImplementationStrategy::kTiledLlvmIrGemv;
    }
  }

  // MatMul smaller than 3x3 should use naive nested loop.
  if ((dot_info.lhs_shape.dimensions().size() <= 1 ||
       (dot_info.lhs_shape.dimensions().size() == 2 &&
        (dot_info.lhs_shape.dimensions(0) <= 3 ||
         dot_info.lhs_shape.dimensions(1) <= 3))) &&
      (dot_info.rhs_shape.dimensions().size() <= 1 ||
       (dot_info.rhs_shape.dimensions().size() == 2 &&
        (dot_info.rhs_shape.dimensions(0) <= 3 ||
         dot_info.rhs_shape.dimensions(1) <= 3))) &&
      (primitive_util::IsFloatingPointType(element_type) ||
       primitive_util::IsIntegralType(element_type))) {
    return DotImplementationStrategy::kNaiveLlvmIr;
  }

  if (IsAlignedGemm(dot_info, target_machine_features)) {
    // The tiled GEMM emitter requires uniform element types; mixed-precision
    // dots fall through to kEigen (or kNaiveLlvmIr below).
    if (operands_match_result_type &&
        CanEmitTiledLlvmIrGemm(config, dot_info, target_machine_features)) {
      return DotImplementationStrategy::kTiledLlvmIrGemm;
    } else if (allow_runtime_calls) {
      return DotImplementationStrategy::kEigen;
    }
  }

  return DotImplementationStrategy::kNaiveLlvmIr;
}

}  // namespace

// For vector-matrix dot products, it is always profitable to make the Rhs
// column major.
std::optional<int64_t> ProfitableToMakeDotOperandColumnMajor(
    const HloInstruction& hlo) {
  if (hlo.opcode() == HloOpcode::kDot && hlo.shape().dimensions().size() <= 1) {
    if (hlo.operand(0)->shape().dimensions().size() != 1 ||
        hlo.dot_dimension_numbers().rhs_contracting_dimensions(0) != 0) {
      return {};
    }

    // Don't bother if the other operand is tiny, switching to column major
    // wouldn't use tiling.
    constexpr int kColumnMajorThresholdInBytes = 32;
    int64_t lhs_size =
        ShapeUtil::ByteSizeOfPrimitiveType(hlo.shape().element_type()) *
        ShapeUtil::ElementsIn(hlo.operand(0)->shape());
    if (lhs_size < kColumnMajorThresholdInBytes) {
      return {};
    }

    return 1;
  }

  if (hlo.IsOutputFusion()) {
    auto* fusion_root =
        hlo.fused_instructions_computation()->root_instruction();
    if (fusion_root->opcode() != HloOpcode::kAdd) {
      return {};
    }

    for (auto* fusion_root_op : fusion_root->operands()) {
      if (fusion_root_op->opcode() != HloOpcode::kDot) {
        continue;
      }
      if (auto operand_num =
              ProfitableToMakeDotOperandColumnMajor(*fusion_root_op)) {
        auto* operand = fusion_root_op->operand(*operand_num);
        if (operand->opcode() == HloOpcode::kParameter &&
            operand->user_count() == 1) {
          return operand->parameter_number();
        }
      }
    }
  }

  return {};
}

bool IsBatchDot(const HloInstruction& instr) {
  if (auto* dot_instr = DynCast<HloDotInstruction>(&instr)) {
    return dot_instr->dot_dimension_numbers().lhs_batch_dimensions_size() > 0;
  }
  return false;
}

bool IsBatchDot(const DotInfo& dot_info) {
  return dot_info.dim_nums.lhs_batch_dimensions_size() > 0;
}

DotInfo InnerDotInfo(const DotInfo& batch_dot) {
  DCHECK(IsBatchDot(batch_dot)) << "DotInfo must be a batch dot";

  DotInfo inner_dot;

  inner_dot.lhs_shape = ShapeUtil::DeleteDimensions(
      batch_dot.dim_nums.lhs_batch_dimensions(), batch_dot.lhs_shape);
  inner_dot.rhs_shape = ShapeUtil::DeleteDimensions(
      batch_dot.dim_nums.rhs_batch_dimensions(), batch_dot.rhs_shape);
  inner_dot.result_shape = ShapeUtil::DeleteDimensions(
      batch_dot.dim_nums.lhs_batch_dimensions(), batch_dot.result_shape);

  inner_dot.dim_nums = batch_dot.dim_nums;
  inner_dot.dim_nums.clear_lhs_batch_dimensions();
  inner_dot.dim_nums.clear_rhs_batch_dimensions();

  DCHECK_EQ(batch_dot.dim_nums.lhs_contracting_dimensions_size(), 1);
  DCHECK_EQ(batch_dot.dim_nums.rhs_contracting_dimensions_size(), 1);

  int64_t num_batch_dims = batch_dot.dim_nums.lhs_batch_dimensions_size();
  inner_dot.dim_nums.set_lhs_contracting_dimensions(
      0, inner_dot.dim_nums.lhs_contracting_dimensions(0) - num_batch_dims);
  inner_dot.dim_nums.set_rhs_contracting_dimensions(
      0, inner_dot.dim_nums.rhs_contracting_dimensions(0) - num_batch_dims);

  return inner_dot;
}

DotImplementationStrategy GetDotImplementationStrategy(
    const HloModuleConfig& config, const HloInstruction& instr,
    const TargetMachineFeatures& target_machine_features,
    bool allow_runtime_calls) {
  DotInfo dot_info(instr);
  return GetNonBatchDotImplementationStrategy(
      config, IsBatchDot(dot_info) ? InnerDotInfo(dot_info) : dot_info,
      target_machine_features, allow_runtime_calls);
}

bool DotImplementationCanHandleTranspose(
    const HloInstruction& dot_instr,
    const TargetMachineFeatures& target_machine_features,
    bool allow_runtime_calls) {
  DotInfo dot_info(dot_instr);

  DotImplementationStrategy impl_strategy =
      GetNonBatchDotImplementationStrategy(
          dot_instr.GetModule()->config(),
          IsBatchDot(dot_info) ? InnerDotInfo(dot_info) : dot_info,
          target_machine_features, allow_runtime_calls);

  return impl_strategy == DotImplementationStrategy::kNaiveLlvmIr ||
         impl_strategy == DotImplementationStrategy::kTiledLlvmIrGemv ||
         impl_strategy == DotImplementationStrategy::kEigen;
}

bool DotOperandsAndResultMustHaveRowMajorLayout(
    const HloInstruction& dot_instr,
    const TargetMachineFeatures& target_machine_features,
    bool allow_runtime_calls) {
  // Batched dots require the batch dimensions to be major. DotDecomposer always
  // moves batch dimensions to the front of the shape, so force a row-major
  // layout.
  if (IsBatchDot(dot_instr)) {
    return true;
  }

  DotImplementationStrategy impl_strategy =
      GetNonBatchDotImplementationStrategy(
          dot_instr.GetModule()->config(), DotInfo(dot_instr),
          target_machine_features, allow_runtime_calls);

  return impl_strategy == DotImplementationStrategy::kTiledLlvmIrGemm ||
         impl_strategy == DotImplementationStrategy::kEigen;
}

}  // namespace cpu
}  // namespace xla
