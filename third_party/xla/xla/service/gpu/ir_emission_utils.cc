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

#include "xla/service/gpu/ir_emission_utils.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"
#include "xla/backends/gpu/codegen/triton/triton_build_config.h"
#include "xla/codegen/ir_emission_utils.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/layout_util.h"
#include "xla/permutation_util.h"
#include "xla/primitive_util.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/tsl/lib/strings/proto_serialization.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/protobuf.h"
#include "tsl/platform/regexp.h"

namespace xla {
namespace gpu {

namespace {

// Returns true if the given ragged-dot is supported by gpuBLASLt
// GroupedMatMul.  Only hipBLASLt implements grouped GEMM, and the supported
// element types depend on the target: F16 and BF16 on gfx942, F16 only on
// gfx950.
bool IsGpublasLtSupportedGroupedMatMul(
    const se::GpuComputeCapability& gpu_compute_capability,
    const HloInstruction& instr) {
  if (instr.opcode() != HloOpcode::kRaggedDot) {
    return false;
  }

  // Only hipBLASLt implements grouped GEMM.
  const se::RocmComputeCapability* rocm_cc =
      gpu_compute_capability.rocm_compute_capability();
  if (rocm_cc == nullptr) {
    return false;
  }

  PrimitiveType element_type = instr.shape().element_type();
  if (instr.operand(0)->shape().element_type() != element_type ||
      instr.operand(1)->shape().element_type() != element_type) {
    return false;
  }

  if (rocm_cc->gfx9_mi300()) {  // gfx942
    return element_type == F16 || element_type == BF16;
  }
  if (rocm_cc->gfx9_mi350()) {  // gfx950
    return element_type == F16;
  }
  return false;
}

}  // namespace

bool IsRaggedDotWgrad(const RaggedDotDimensionNumbers& dnums) {
  const auto& lhs_contracting_dims =
      dnums.dot_dimension_numbers().lhs_contracting_dimensions();
  return absl::c_linear_search(lhs_contracting_dims,
                               dnums.lhs_ragged_dimensions(0));
}

bool IsTritonSupportedRaggedDot(
    const se::GpuComputeCapability& gpu_compute_capability,
    const HloInstruction& instr) {
  if (!IsTritonEnabledInBuild()) {
    return false;
  }
  if (instr.opcode() != HloOpcode::kRaggedDot) {
    return false;
  }

  if (gpu_compute_capability.IsCuda() &&
      !gpu_compute_capability.cuda_compute_capability()->IsAtLeastAmpere()) {
    return false;
  }

  const auto* ragged_dot = Cast<HloRaggedDotInstruction>(&instr);
  const auto& ragged_dims = ragged_dot->ragged_dot_dimension_numbers();

  // Exactly one LHS ragged dimension is required: the emitter and autotuner
  // access lhs_ragged_dimensions(0) unconditionally.
  if (ragged_dims.lhs_ragged_dimensions().size() != 1) {
    return false;
  }

  const DotDimensionNumbers& dot_dims = ragged_dims.dot_dimension_numbers();
  if (dot_dims.lhs_contracting_dimensions_size() != 1 ||
      dot_dims.rhs_contracting_dimensions_size() != 1) {
    return false;
  }

  // The emitter indexes the batch dimensions as a leading flat prefix.
  auto is_leading_prefix = [](const auto& dims) {
    for (int i = 0; i < dims.size(); ++i) {
      if (dims[i] != i) {
        return false;
      }
    }
    return true;
  };
  if (!is_leading_prefix(dot_dims.lhs_batch_dimensions()) ||
      !is_leading_prefix(dot_dims.rhs_batch_dimensions())) {
    return false;
  }

  // Exactly one non-contracting dimension per side: M on the lhs and N on the
  // rhs.  The emitter builds a single [M, N] output tile.
  const int64_t num_batch_dims = dot_dims.lhs_batch_dimensions_size();
  const int64_t lhs_rank = instr.operand(0)->shape().dimensions().size();
  const int64_t rhs_rank = instr.operand(1)->shape().dimensions().size();
  if (lhs_rank - num_batch_dims - 1 != 1 ||
      rhs_rank - dot_dims.rhs_batch_dimensions_size() - 1 -
              ragged_dims.rhs_group_dimensions_size() !=
          1) {
    return false;
  }

  const int64_t lhs_ragged_dim = ragged_dims.lhs_ragged_dimensions(0);
  const int64_t group_sizes_rank =
      instr.operand(2)->shape().dimensions().size();
  if (IsRaggedDotWgrad(ragged_dims)) {
    // The kRaggedContracting emitter reconstructs the group offsets with a
    // prefix sum that cannot index a batch prefix yet.
    if (num_batch_dims != 0 || group_sizes_rank != 1) {
      return false;
    }
  } else if (absl::c_linear_search(dot_dims.lhs_batch_dimensions(),
                                   lhs_ragged_dim)) {
    // kRaggedBatch: the groups partition the leading batch dimension, so
    // group_sizes is a flat [G].
    if (lhs_ragged_dim != 0 || group_sizes_rank != 1) {
      return false;
    }
  } else if (group_sizes_rank != num_batch_dims + 1) {
    // kRaggedNonContracting: group_sizes holds one [G] row per batch element.
    return false;
  }

  // Element types the xtile emitter's PrimitiveTypeToMlirType conversion
  // accepts; anything else, complex types included, returns
  // UnimplementedError there.
  const se::CudaComputeCapability* cuda_cc =
      gpu_compute_capability.cuda_compute_capability();
  const se::RocmComputeCapability* rocm_cc =
      gpu_compute_capability.rocm_compute_capability();
  auto is_supported_element_type = [&](PrimitiveType type) -> bool {
    switch (type) {
      case F16:
      case BF16:
      case F32:
        return true;
      case F64:
        return cuda_cc != nullptr;
      case F8E5M2:
      case F8E4M3FN:
        if (cuda_cc != nullptr) {
          return cuda_cc->IsAtLeastHopper();
        }
        return rocm_cc != nullptr && rocm_cc->has_ocp_fp8_support();
      case F8E4M3FNUZ:
      case F8E5M2FNUZ:
        return rocm_cc != nullptr && rocm_cc->has_nanoo_fp8_support();
      default:
        return false;
    }
  };

  const PrimitiveType lhs_type = instr.operand(0)->shape().element_type();
  const PrimitiveType rhs_type = instr.operand(1)->shape().element_type();
  if (!is_supported_element_type(lhs_type) ||
      !is_supported_element_type(rhs_type) ||
      !is_supported_element_type(instr.shape().element_type())) {
    return false;
  }

  // Triton lowers the dot with a single operand type, so the two operands must
  // agree apart from the mixed-FP8 pairs.
  auto types_are = [&](PrimitiveType first, PrimitiveType second) {
    return (lhs_type == first && rhs_type == second) ||
           (lhs_type == second && rhs_type == first);
  };
  if (lhs_type != rhs_type && !types_are(F8E5M2, F8E4M3FN) &&
      !(rocm_cc != nullptr && types_are(F8E5M2FNUZ, F8E4M3FNUZ))) {
    return false;
  }

  // An F64 dot accumulates in F64 and cannot cast the result down.
  if (lhs_type == F64 && instr.shape().element_type() != F64) {
    return false;
  }

  // group_sizes is an index operand: the emitter index-casts it with sign
  // extension (ExtractGroupSizeScalar).
  // Mirrors the index-operand rule of IsTritonSupportedDynamicSlice.
  switch (instr.operand(2)->shape().element_type()) {
    case S8:
    case S16:
    case S32:
    case S64:
      return true;
    default:
      return false;
  }
}

bool SupportsCudnnRaggedDotWgrad(
    const se::GpuComputeCapability& gpu_compute_capability,
    se::dnn::VersionInfo cudnn_version, se::SemanticVersion toolkit_version) {
  const se::CudaComputeCapability* cuda_cc =
      gpu_compute_capability.cuda_compute_capability();
  // RaggedDotRewriter is the only pass that expands ragged-dot into a dense
  // dot, and downstream cuDNN fusion passes have no fallback if plan creation
  // fails. cuDNN moe_grouped_matmul_bwd uses a TMA-based cuBLASLt grouped GEMM
  // kernel. That kernel requires CUDA SM90 through SM119, cuDNN 9.24 or newer,
  // and cuBLASLt 13.5 from CUDA Toolkit 13.3 or newer.
  //
  // The major < kBlackwell_12 check excludes consumer-grade Blackwell GPUs with
  // SM120 and SM121.
  // Datacenter Blackwell and Rubin GPUs use major version 10 and satisfy
  // major < kBlackwell_12.
  return cuda_cc != nullptr &&
         cuda_cc->major >= se::CudaComputeCapability::kHopper &&
         cuda_cc->major < se::CudaComputeCapability::kBlackwell_12 &&
         cudnn_version >= kMinCudnnVersionForRaggedDotWgradFusion &&
         toolkit_version >= kMinCudaToolkitVersionForRaggedDotWgradFusion;
}

namespace {

// Returns true if the ragged-dot can be lowered through the cuDNN fusion path,
// i.e. if RaggedDotFusionRewriter will rewrite it.
bool IsCudnnSupportedRaggedDot(
    const se::GpuComputeCapability& gpu_compute_capability,
    se::dnn::VersionInfo cudnn_version, se::SemanticVersion toolkit_version,
    const HloInstruction& ragged_dot) {
  const se::CudaComputeCapability* cuda_cc =
      gpu_compute_capability.cuda_compute_capability();
  if (cuda_cc == nullptr || !cuda_cc->IsAtLeastAmpere() ||
      cudnn_version < kMinCudnnVersionForRaggedDotFusion) {
    return false;
  }
  const RaggedDotDimensionNumbers& ragged_dims =
      Cast<HloRaggedDotInstruction>(&ragged_dot)
          ->ragged_dot_dimension_numbers();
  const DotDimensionNumbers& dot_dims = ragged_dims.dot_dimension_numbers();
  // RaggedDotFusionRewriter / RaggedDotDimensionAdapter only support unbatched
  // dots with exactly one contracting dimension per operand, a 2D lhs and 1D
  // group sizes.  The rhs rank depends on the ragged mode (checked below).
  const PrimitiveType element_type = ragged_dot.shape().element_type();
  if (!dot_dims.lhs_batch_dimensions().empty() ||
      !dot_dims.rhs_batch_dimensions().empty() ||
      dot_dims.lhs_contracting_dimensions().size() != 1 ||
      dot_dims.rhs_contracting_dimensions().size() != 1 ||
      ragged_dot.operand_count() != 3 ||
      ragged_dot.operand(0)->shape().dimensions().size() != 2 ||
      ragged_dot.operand(2)->shape().dimensions().size() != 1 ||
      ragged_dot.operand(0)->shape().element_type() != element_type ||
      ragged_dot.operand(1)->shape().element_type() != element_type ||
      ragged_dims.lhs_ragged_dimensions().size() != 1 ||
      (element_type != F16 && element_type != BF16)) {
    return false;
  }
  const int64_t rhs_rank = ragged_dot.operand(1)->shape().dimensions().size();
  // The wgrad flavor needs a newer cuDNN than the forward one, and a 2D rhs.
  if (IsRaggedDotWgrad(ragged_dims)) {
    return rhs_rank == 2 &&
           SupportsCudnnRaggedDotWgrad(gpu_compute_capability, cudnn_version,
                                       toolkit_version);
  }
  // Only the ragged-non-contracting flavor is supported: 3D rhs (group
  // dimension plus the two matrix dimensions).  Ragged-batch is already
  // excluded by the empty-batch-dimensions check above.
  return rhs_rank == 3;
}

}  // namespace

absl::InlinedVector<RaggedDotBackend, 3> SelectRaggedDotBackends(
    const HloInstruction& ragged_dot,
    const se::GpuComputeCapability& gpu_compute_capability,
    se::dnn::VersionInfo cudnn_version, se::SemanticVersion toolkit_version,
    const DebugOptions& debug_options) {
  absl::InlinedVector<RaggedDotBackend, 3> backends;
  if (debug_options.xla_gpu_experimental_use_ragged_dot_fusion() &&
      !debug_options.xla_gpu_experimental_disable_binary_libraries() &&
      IsCudnnSupportedRaggedDot(gpu_compute_capability, cudnn_version,
                                toolkit_version, ragged_dot)) {
    backends.push_back(RaggedDotBackend::kCuDnn);
  }
  if (debug_options.xla_gpu_experimental_use_ragged_dot_grouped_gemm() &&
      // NOLINTNEXTLINE(clang-diagnostic-deprecated-declarations)
      debug_options.xla_gpu_enable_cublaslt() &&
      IsGpublasLtSupportedGroupedMatMul(gpu_compute_capability, ragged_dot)) {
    backends.push_back(RaggedDotBackend::kGpuBlasLt);
  }
  if (debug_options.xla_gpu_experimental_triton_ragged_dot() &&
      IsTritonSupportedRaggedDot(gpu_compute_capability, ragged_dot)) {
    backends.push_back(RaggedDotBackend::kTriton);
  }
  return backends;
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

bool IsCustomCallToTopK(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kCustomCall &&
         hlo.custom_call_target() == kTopKCustomCallTarget;
}

bool EmitsNoThunks(const HloInstruction& hlo) {
  switch (hlo.opcode()) {
    // The module is already scheduled, so instructions that only order other
    // instructions are no-ops.
    case HloOpcode::kAddDependency:
    case HloOpcode::kAfterAll:
    // Their semantics are encoded by buffer assignment.
    case HloOpcode::kBitcast:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kParameter:
    case HloOpcode::kTuple:
    // Constants are emitted as globals that are initialized when the
    // executable is loaded.
    case HloOpcode::kConstant:
      return true;
    case HloOpcode::kCustomCall:
      return hlo.custom_call_target() == kNopCustomCallTarget ||
             hlo.custom_call_target() == kPinCustomCallTarget ||
             hlo.custom_call_target() == kUnpinCustomCallTarget ||
             hlo.custom_call_target() == kCreateBufferCustomCallTarget;
    default:
      return false;
  }
}

absl::StatusOr<std::string> GetProtoFingerprint(
    const tsl::protobuf::MessageLite& proto) {
  std::string result;
  TF_RET_CHECK(tsl::SerializeToStringDeterministic(proto, &result));
  return absl::WebSafeBase64Escape(result);
}

std::optional<std::string> GetCustomFusionConfigName(
    const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kFusion ||
      instr->fusion_kind() != HloInstruction::FusionKind::kCustom) {
    return std::nullopt;
  }
  absl::StatusOr<GpuBackendConfig> backend_config =
      instr->backend_config<GpuBackendConfig>();
  if (!backend_config.ok() || !backend_config->has_fusion_backend_config()) {
    return std::nullopt;
  }
  const FusionBackendConfig& fusion_backend_config =
      backend_config->fusion_backend_config();
  if (!fusion_backend_config.has_custom_fusion_config()) {
    return std::nullopt;
  }
  return fusion_backend_config.custom_fusion_config().name();
}

}  // namespace gpu
}  // namespace xla
