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

#include "xla/backends/gpu/hlo/transforms/layout_assignment.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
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
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/transforms/block_scaling_rewriter.h"
#include "xla/backends/gpu/hlo/utils/conv_utils.h"
#include "xla/backends/gpu/hlo/utils/dot_utils.h"
#include "xla/backends/gpu/hlo/utils/hlo_utils.h"
#include "xla/backends/gpu/libraries/cub/cub_support_utils.h"
#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"
#include "xla/backends/gpu/libraries/cublas/gemm_config.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/layout_assignment.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/service/computation_layout.h"
#include "xla/service/hlo_value.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/service/memory_annotations.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/side_effect_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/gpu/locality_domain_memory.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/tsl/util/env_var.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

using se::dnn::DataLayout;
using se::dnn::FilterLayout;

// Returns (input, filter, output) layouts.
static std::tuple<DataLayout, FilterLayout, DataLayout>
HeuristicLayoutAssignment(const HloInstruction* instr,
                          const se::GpuComputeCapability& gpu_version) {
  // DataLayout and FilterLayout uses weird enum names. Translations:
  //   N <=> Batch or Output
  //   C <=> Depth or Input
  //   H <=> Y
  //   W <=> X
  //
  // Therefore kOutputInputYX and kBatchDepthYX mean NCHW.
  //
  // If you have trouble keeping these straight, consider that all that matters
  // is the location of the channel dim: Is it major (NCHW), or minor (NHWC)?

  constexpr auto kAllNCHW =
      std::make_tuple(DataLayout::kBatchDepthYX, FilterLayout::kOutputInputYX,
                      DataLayout::kBatchDepthYX);
  // kBatchDepthYX4 has the same layout as kBatchDepthYX32; they're both VECT_C
  // layouts as far as cudnn is concerned.
  constexpr auto kAllNCHW_VECT_C =
      std::make_tuple(DataLayout::kBatchDepthYX4, FilterLayout::kOutputInputYX4,
                      DataLayout::kBatchDepthYX4);
  constexpr auto kAllNHWC =
      std::make_tuple(DataLayout::kBatchYXDepth, FilterLayout::kOutputYXInput,
                      DataLayout::kBatchYXDepth);

  // Integer convolution must use NHWC or NCHW_VECT_C.
  //
  // TODO(jlebar): Do non-VECT_C int8_t convs still require NHWC with new
  // versions of cudnn?
  const ConvolutionDimensionNumbers& dnums =
      instr->convolution_dimension_numbers();
  Shape input_shape = instr->operand(0)->shape();
  PrimitiveType input_ty = instr->operand(0)->shape().element_type();
  int num_spatial_dimensions = dnums.input_spatial_dimensions_size();
  if (primitive_util::IsIntegralType(input_ty)) {
    if (input_ty == S8 && num_spatial_dimensions == 2 &&
        input_shape.dimensions().size() == 5) {
      VLOG(2) << "Using NCHW_VECT_C for int8_t conv " << instr->ToString();
      return kAllNCHW_VECT_C;
    }
    VLOG(2) << "Using NHWC for int8_t conv " << instr->ToString();
    return kAllNHWC;
  }

  if (primitive_util::IsF8Type(input_ty)) {
    VLOG(2) << "Using NHWC for FP8 conv " << instr->ToString();
    return kAllNHWC;
  }

  const DebugOptions& debug_options =
      instr->GetModule()->config().debug_options();

  if (debug_options.xla_gpu_force_conv_nchw()) {
    VLOG(2) << "Overriding layout to NCHW for " << instr->ToString();
    return kAllNCHW;
  }

  if (debug_options.xla_gpu_force_conv_nhwc()) {
    VLOG(2) << "Overriding layout to NHWC for " << instr->ToString();
    return kAllNHWC;
  }

  const bool isFloat16 = (input_ty == F16) || (input_ty == BF16);
  // The convolution instruction shape might be a tuple if it is a custom
  // call.
  Shape conv_shape = instr->shape().IsTuple() ? instr->shape().tuple_shapes(0)
                                              : instr->shape();

  // Despite the specialized logic below for Volta, we expect GPUs with Tensor
  // Cores work best using NHWC layouts for cuDNN convolutions---as per
  // https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html#tensor-layout.
  if (gpu_version.IsCuda()) {
    const auto* cc = gpu_version.cuda_compute_capability();

    // Hopper and newer
    if (cc->IsAtLeast(se::CudaComputeCapability::kHopper)) {
      if (input_ty == F64) {
        VLOG(2) << "Using NCHW for F64 conv " << instr->ToString() << " on "
                << cc->ToString();
        return kAllNCHW;
      }

      // TODO(b/383560056): find the right filter for 3D convolutions. 3D
      // convolutions also have a much smaller surface of support. We filter
      // them out completely as well for now.
      if (num_spatial_dimensions > 2) {
        VLOG(2) << "Using NCHW for " << num_spatial_dimensions << "D conv "
                << instr->ToString() << " on " << cc->ToString();
        return kAllNCHW;
      }

      return kAllNHWC;
    }

    // Volta and pre-Volta
    // If we're not Volta or not fp16/bfloat16, or not conv2D, the decision is
    // easy: Use NCHW.
    bool is_volta = cc->IsAtLeast(se::CudaComputeCapability::kVolta);
    if (!isFloat16 || !is_volta || conv_shape.dimensions().size() != 4) {
      return kAllNCHW;
    }
    return kAllNHWC;
  }

  if (gpu_version.IsRocm()) {
    const auto* cc = gpu_version.rocm_compute_capability();
    // If we do not have NHWC layout support or not fp16/bfloat16, or not
    // conv2D, or ROCm NHWC is disabled the decision is to use NCHW.
    bool is_enabled = false;
    CHECK_OK(tsl::ReadBoolFromEnvVar("TF_USE_ROCM_NHWC",
                                     /*default_val=*/false, &is_enabled));
    if (!isFloat16 || (!cc->has_nhwc_layout_support()) ||
        conv_shape.dimensions().size() != 4 || !is_enabled) {
      return kAllNCHW;
    }
    return kAllNHWC;
  }
  if (gpu_version.IsOneAPI()) {
    // For oneAPI, NHWC layout is currently only supported for 2D convolutions;
    // use NCHW (NCDHW) for other spatial dimensions.
    if (num_spatial_dimensions == 2) {
      return kAllNHWC;
    }
    return kAllNCHW;
  }

  VLOG(2) << "Using heuristic to figure out layouts for " << instr->ToString();

  // For other convolutions, use NHWC.
  return kAllNHWC;
}

// Adds layout constraints on the cudnn custom-call instruction. The layout
// constraints are represented in terms of minor_to_major fields of both
// operands and the output shape. Depending on the underlying algorithm, one of
// { NCHW, NHWC } ^ 3 = 8 different layout combinations may be chosen.
absl::Status GpuLayoutAssignment::AddBackendConstraintsToDnnConvCustomCall(
    HloCustomCallInstruction* instr, LayoutConstraints* constraints) {
  Shape lhs_shape = instr->operand(0)->shape();
  Shape rhs_shape = instr->operand(1)->shape();
  Shape result_shape = instr->shape().tuple_shapes(0);

  Shape* input_shape;
  Shape* filter_shape;
  Shape* output_shape;

  ABSL_ASSIGN_OR_RETURN(auto kind, GetCudnnConvKind(instr));
  switch (kind) {
    case CudnnConvKind::kForward:
    case CudnnConvKind::kForwardActivation:
    case CudnnConvKind::kForwardGraph:
      input_shape = &lhs_shape;
      filter_shape = &rhs_shape;
      output_shape = &result_shape;
      break;
    case CudnnConvKind::kBackwardInput:
      input_shape = &result_shape;
      filter_shape = &rhs_shape;
      output_shape = &lhs_shape;
      break;
    case CudnnConvKind::kBackwardFilter:
      input_shape = &lhs_shape;
      filter_shape = &result_shape;
      output_shape = &rhs_shape;
      break;
  }

  {
    DataLayout input;
    FilterLayout filter;
    DataLayout output;
    std::tie(input, filter, output) =
        HeuristicLayoutAssignment(instr, gpu_version_);

    ABSL_ASSIGN_OR_RETURN(
        std::tie(*input_shape->mutable_layout(),
                 *filter_shape->mutable_layout(),
                 *output_shape->mutable_layout()),
        StreamExecutorConvLayoutsToXlaLayouts(
            instr->convolution_dimension_numbers(), input, filter, output));
  }

  // The custom call returns a tuple of (actual_result, scratch_buffer);
  // call_result_buf is the logical buffer for actual_result, the thing that
  // contains the result of the conv call.
  const HloValue& call_result_buf =
      dataflow_analysis_->GetValueDefinedAt(instr, /*index=*/{0});

  // Set layouts of the instructions' shapes.
  ABSL_RETURN_IF_ERROR(SetOperandLayout(lhs_shape, instr, 0));
  ABSL_RETURN_IF_ERROR(SetOperandLayout(rhs_shape, instr, 1));
  ABSL_RETURN_IF_ERROR(SetBufferLayout(result_shape.layout(), call_result_buf));
  // For fused convolutions, instr->operand(2), if exists, is the bias buffer.
  // There is no need to assign layout to it, as it has only one dimension.
  // instr->operand(3), if exists, is the side input buffer.
  if (kind == CudnnConvKind::kForwardActivation &&
      instr->operand_count() == 4) {
    // The side input layout must match the output layout.
    ABSL_RETURN_IF_ERROR(SetOperandLayout(*output_shape, instr, 3));
  }

  // For graph convolutions, align the layouts of the non-scalar inputs to any
  // pointwise ops with the output layout.
  if (kind == CudnnConvKind::kForwardGraph) {
    for (int k = 2; k < instr->operand_count(); ++k) {
      if (!ShapeUtil::IsScalar(instr->operand(k)->shape())) {
        ABSL_RETURN_IF_ERROR(SetOperandLayout(*output_shape, instr, k));
      }
    }
  }

  if (instr->operand_count() > 2 && kind != CudnnConvKind::kForwardActivation &&
      kind != CudnnConvKind::kForwardGraph) {
    return Internal(
        "Invalid convolution. Conv has a side input, but kind is not fused "
        "conv forward or graph conv foward: %s",
        instr->ToString());
  }

  return absl::OkStatus();
}

absl::Status GpuLayoutAssignment::AddBackendConstraintsToConvolution(
    HloConvolutionInstruction* conv, LayoutConstraints* constraints) {
  Shape input_shape = conv->operand(0)->shape();
  Shape filter_shape = conv->operand(1)->shape();
  Shape output_shape = conv->shape();
  ConvolutionDimensionNumbers dnums = RestoreDimNumber(conv);

  DataLayout input;
  FilterLayout filter;
  DataLayout output;
  std::tie(input, filter, output) =
      HeuristicLayoutAssignment(conv, gpu_version_);

  ABSL_ASSIGN_OR_RETURN(
      std::tie(*input_shape.mutable_layout(), *filter_shape.mutable_layout(),
               *output_shape.mutable_layout()),
      StreamExecutorConvLayoutsToXlaLayouts(dnums, input, filter, output));

  ABSL_RETURN_IF_ERROR(SetOperandLayout(input_shape, conv, 0));
  ABSL_RETURN_IF_ERROR(SetOperandLayout(filter_shape, conv, 1));
  ABSL_RETURN_IF_ERROR(SetInstructionLayout(output_shape, conv));

  return absl::OkStatus();
}

namespace {

// Imposes the default layout with first two dimensions swapped on input
// `shape`.
void SetFortranLayout(Shape* shape) {
  LayoutUtil::SetToDefaultLayout(shape);
  int n = shape->mutable_layout()->minor_to_major().size();
  CHECK_GE(n, 2);
  std::swap(shape->mutable_layout()->mutable_minor_to_major()->at(0),
            shape->mutable_layout()->mutable_minor_to_major()->at(1));
}

Shape MoveDimToMajor(const Shape& shape, int64_t dim) {
  Shape ret = shape;
  ShapeUtil::ForEachMutableLeafShape(
      &ret, [dim](Shape* subshape, const ShapeIndex&) {
        if (!LayoutUtil::HasMinorToMajorSetInLayout(*subshape)) {
          LayoutUtil::SetToDefaultLayout(subshape);
        }
        *subshape->mutable_layout() =
            LayoutUtil::MoveDimToMajor(subshape->layout(), dim);
      });
  return ret;
}

bool DotCanSupportShapeWithLayout(const HloInstruction* dot,
                                  const Shape& shape) {
  const DotDimensionNumbers& dot_dims = dot->dot_dimension_numbers();
  // If we are able to construct a `MatrixLayout` then the dot can support
  // this layout.
  return MatrixLayout::For(shape, dot_dims.lhs_batch_dimensions().size(),
                           dot->operand(0)->shape().dimensions().size() -
                               dot_dims.lhs_contracting_dimensions().size() -
                               dot_dims.lhs_batch_dimensions().size(),
                           dot_dims.rhs_batch_dimensions().size(),
                           dot->operand(1)->shape().dimensions().size() -
                               dot_dims.rhs_contracting_dimensions().size() -
                               dot_dims.rhs_batch_dimensions().size())
      .ok();
}

// Returns the unique operand index of `instruction` that is neither a rank-0
// scalar nor a broadcast of an effective scalar, or std::nullopt if there is
// not exactly one such operand.
std::optional<int64_t> GetSingleNonScalarOperand(
    const HloInstruction* instruction) {
  std::optional<int64_t> result;
  for (int64_t i = 0; i < instruction->operand_count(); ++i) {
    const HloInstruction* operand = instruction->operand(i);
    if (ShapeUtil::IsScalar(operand->shape()) ||
        (HloPredicateIsOp<HloOpcode::kBroadcast>(operand) &&
         ShapeUtil::IsEffectiveScalar(operand->operand(0)->shape()))) {
      continue;
    }
    if (result.has_value()) {
      return std::nullopt;
    }
    result = i;
  }
  return result;
}

// Checks whether some of the instruction predecessors (going up a chain of
// unary or elementwise binary operations) are packed. An instruction is
// considered packed if it results in a sub-byte type.
bool IsPackedInstruction(const HloInstruction* instruction) {
  absl::flat_hash_set<const HloInstruction*> visited_instructions;
  std::function<bool(const HloInstruction*)> is_packed_instruction =
      [&](const HloInstruction* instruction) {
        // Going up the chain of unary operations.
        while (true) {
          if (!visited_instructions.insert(instruction).second) {
            return false;
          }
          // If the instruction results in a sub-byte type, then it is packed.
          if (primitive_util::IsSubByteNonPredType(
                  instruction->shape().element_type())) {
            return true;
          }
          if (instruction->operand_count() != 1) {
            break;
          }
          instruction = instruction->operand(0);
        }
        if (instruction->IsElementwiseBinary()) {
          return is_packed_instruction(instruction->operand(0)) ||
                 is_packed_instruction(instruction->operand(1));
        }
        return false;
      };
  return is_packed_instruction(instruction);
}

bool IsCustomCallToMemoryPlacement(const HloInstruction* hlo) {
  if (hlo->opcode() != HloOpcode::kCustomCall) {
    return false;
  }
  const std::string& target = hlo->custom_call_target();
  return target == memory_annotations::kMoveToDeviceCustomCallTarget ||
         target == memory_annotations::kMoveToHostCustomCallTarget;
}

bool IsCustomCallToBlockScaling(const HloInstruction& hlo) {
  if (hlo.opcode() != HloOpcode::kCustomCall) {
    return false;
  }
  absl::string_view target = hlo.custom_call_target();
  return target == BlockScalingRewriter::kQuantizeCustomCallTarget ||
         target == BlockScalingRewriter::kDequantizeCustomCallTarget ||
         target == BlockScalingRewriter::kBlockScaledDotCustomCallTarget;
}

// Returns true only for `MoveToDevice` custom calls whose
// `_xla_buffer_placement` attribute parses as a canonical
// `locality_domain:<id>` memory kind. `MoveToHost` and missing or malformed
// placements return false.
bool IsLocalityDomainMemoryPlacement(const HloInstruction* hlo) {
  if (!hlo->IsCustomCall(memory_annotations::kMoveToDeviceCustomCallTarget)) {
    return false;
  }
  const std::optional<std::string> placement =
      hlo->get_frontend_attribute(kXlaBufferPlacementAttr);
  return placement.has_value() &&
         se::gpu::ParseLocalityDomainMemoryKind(*placement).ok();
}

// Go up the chain of elementwise instructions or transposes or reshapes or
// concats to check whether hit any parameter with AUTO layout.
bool ChainEndsWithAutoLayout(const HloInstruction* instruction,
                             ComputationLayout& computation_layout) {
  if (!instruction->parent()->IsEntryComputation()) {
    return false;
  }
  // In general, the desired logic is to:
  // - Traverse ops where passing layout through is cheapest/optimal.
  // - Return true for ops with flexible layout (e.g., AUTO params, some dots).
  // - Return false for ops with rigid layouts (e.g., custom_call, non-AUTO).
  // However, fully following this logic led to model regressions.
  // So, traversal is currently restricted to elementwise unary, concats,
  // transposes, reshapes, and locality-domain MoveToDevice placements for now.
  while ((instruction->IsElementwise() && instruction->operand_count() == 1) ||
         instruction->opcode() == HloOpcode::kTranspose ||
         instruction->opcode() == HloOpcode::kReshape ||
         (instruction->operand_count() == 1 &&
          IsLocalityDomainMemoryPlacement(instruction))) {
    instruction = instruction->operand(0);
  }
  switch (instruction->opcode()) {
    case HloOpcode::kParameter: {
      ShapeLayout parameter_layout =
          computation_layout.parameter_layout(instruction->parameter_number());
      return !parameter_layout.AnyMinorToMajorInLayoutIsSet();
    }
    case HloOpcode::kConcatenate:
      for (const HloInstruction* operand : instruction->operands()) {
        if (ChainEndsWithAutoLayout(operand, computation_layout)) {
          return true;
        }
      }
      return false;
    default:
      return false;
  }
}

const HloInstruction* TraceToParameter(const HloInstruction* instr,
                                       ShapeIndex& shape_index) {
  std::vector<int64_t> reverse_index;
  const HloInstruction* op = instr;
  while (op->opcode() == HloOpcode::kGetTupleElement) {
    reverse_index.push_back(op->tuple_index());
    op = op->operand(0);
  }
  if (op->opcode() == HloOpcode::kParameter) {
    shape_index = ShapeIndex(reverse_index.rbegin(), reverse_index.rend());
    return op;
  }
  return nullptr;
}

bool FindResultIndex(const HloInstruction* current,
                     const HloInstruction* target, ShapeIndex& index) {
  if (current == target) {
    return true;
  }
  if (current->opcode() == HloOpcode::kTuple) {
    for (int64_t i = 0; i < current->operand_count(); ++i) {
      index.push_back(i);
      if (FindResultIndex(current->operand(i), target, index)) {
        return true;
      }
      index.pop_back();
    }
  }
  return false;
}

bool IsEntryComputationParameterWithAutoLayout(
    const HloInstruction* instr,
    const ComputationLayout& entry_computation_layout) {
  ShapeIndex shape_index;
  const HloInstruction* param = TraceToParameter(instr, shape_index);
  if (param == nullptr) {
    return false;
  }
  const ShapeLayout& param_layout =
      entry_computation_layout.parameter_layout(param->parameter_number());
  const Shape& subshape =
      ShapeUtil::GetSubshape(param_layout.shape(), shape_index);
  return !LayoutUtil::HasMinorToMajorSetInLayout(subshape);
}

bool IsEntryComputationResultWithAutoLayout(
    const HloInstruction* instr,
    const ComputationLayout& entry_computation_layout,
    const HloInstruction* root) {
  ShapeIndex index;
  if (!FindResultIndex(root, instr, index)) {
    return false;
  }
  const ShapeLayout& result_layout = entry_computation_layout.result_layout();
  const Shape& subshape = ShapeUtil::GetSubshape(result_layout.shape(), index);
  return !LayoutUtil::HasMinorToMajorSetInLayout(subshape);
}

}  // namespace

absl::Status GpuLayoutAssignment::AddDotBackendConstraints(
    LayoutConstraints* constraints, HloDotInstruction* instruction) {
  struct Side {
    size_t operand_no;
    const HloInstruction* operand;
    absl::Span<const int64_t> batch_dims;
    absl::Span<const int64_t> contracting_dims;
    std::vector<int64_t> non_contracting_dims;
  };
  auto make_side =
      [&](size_t operand_no, absl::Span<const int64_t> batch_dims,
          absl::Span<const int64_t> contracting_dims) -> absl::StatusOr<Side> {
    Side side = {operand_no, instruction->operand(operand_no), batch_dims,
                 contracting_dims};
    ABSL_ASSIGN_OR_RETURN(
        side.non_contracting_dims,
        GetNonContractingDims(side.operand->shape(), side.batch_dims,
                              side.contracting_dims));
    return side;
  };
  const DotDimensionNumbers& dot_dims = instruction->dot_dimension_numbers();
  ABSL_ASSIGN_OR_RETURN(const Side lhs,
                   make_side(0, dot_dims.lhs_batch_dimensions(),
                             dot_dims.lhs_contracting_dimensions()));
  ABSL_ASSIGN_OR_RETURN(const Side rhs,
                   make_side(1, dot_dims.rhs_batch_dimensions(),
                             dot_dims.rhs_contracting_dimensions()));

  // Matmuls require the batch dimensions to be in consecutive physical
  // dimensions and likewise for the contracting and non-contracting
  // dimensions. Additionally, no batch dimension can be in the most
  // minor physical dimension for inputs or the output.

  const bool pack_along_contracting_dims =
      instruction->GetModule()
          ->config()
          .debug_options()
          .xla_gpu_experimental_pack_dot_operands_along_k_dimension();

  const bool both_operands_require_minor_contraction_dims =
      DotRequiresMinorContractingDims(*instruction, gpu_version_);

  for (const Side& side : {lhs, rhs}) {
    if ((IsPackedInstruction(side.operand) && pack_along_contracting_dims) ||
        both_operands_require_minor_contraction_dims) {
      ABSL_RETURN_IF_ERROR(SetDotOperandLayoutToMinorContracting(
          instruction, side.operand_no, side.batch_dims, side.contracting_dims,
          side.non_contracting_dims));
    } else if (!side.batch_dims.empty() || side.contracting_dims.size() > 1 ||
               side.non_contracting_dims.size() > 1) {
      ABSL_RETURN_IF_ERROR(SetDotOperandLayout(
          instruction, side.operand_no, side.batch_dims, side.contracting_dims,
          side.non_contracting_dims));
    } else if (ChainEndsWithAutoLayout(side.operand,
                                       saved_entry_computation_layout())) {
      ABSL_RETURN_IF_ERROR(SetDotOperandLayout(
          instruction, side.operand_no, side.batch_dims, side.contracting_dims,
          side.non_contracting_dims, /*mandatory=*/false));
    }
  }

  // If we have at least one batch dimension or there is more than one
  // non-contracting dimension on lhs or rhs, we need to set a layout for
  // the dot output.
  if (!lhs.batch_dims.empty() || lhs.non_contracting_dims.size() > 1 ||
      rhs.non_contracting_dims.size() > 1) {
    ABSL_RETURN_IF_ERROR(SetDotLayout(instruction, constraints));
  }

  return absl::OkStatus();
}

absl::Status GpuLayoutAssignment::AddScaledDotBackendConstraints(
    LayoutConstraints* constraints, HloScaledDotInstruction* instruction) {
  for (int operand_no : {0, 1}) {
    ABSL_ASSIGN_OR_RETURN(DotOperandDims dims,
                     DotOperandDims::FromDotOperand(instruction, operand_no));
    ABSL_RETURN_IF_ERROR(SetDotOperandLayoutToMinorContracting(
        instruction, operand_no, dims.Indices(DotOperandDims::kBatch),
        dims.Indices(DotOperandDims::kContracting),
        dims.Indices(DotOperandDims::kNonContracting)));
    const int scale_no = operand_no + 2;
    if (ShapeUtil::IsScalar(instruction->operand(scale_no)->shape())) {
      continue;
    }
    const Layout& operand_layout =
        constraints->OperandLayout(instruction, operand_no)->layout();
    // Copy only minor_to_major, not the sub-byte element size of FP4 operands.
    ABSL_RETURN_IF_ERROR(SetArrayOperandLayout(
        LayoutUtil::MakeLayout(operand_layout.minor_to_major()), instruction,
        scale_no));
  }
  return SetDotLayout(instruction, constraints);
}

absl::Status GpuLayoutAssignment::AddTransposeBackendConstraints(
    LayoutConstraints* constraints, const HloInstruction* instruction) {
  struct ChainStep {
    const HloInstruction* instruction;
    int64_t operand_no;
    Shape shape;
  };
  auto get_single_chain_operand =
      [this](const HloInstruction* hlo) -> std::optional<int64_t> {
    if (HloPredicateIsOp<HloOpcode::kReshape>(hlo)) {
      return 0;
    }
    if (hlo->IsElementwise() && !InstructionCanChangeLayoutInstance(hlo)) {
      return GetSingleNonScalarOperand(hlo);
    }
    return std::nullopt;
  };

  // The `user_count() == 1` guard keeps intermediate chains visited by distinct
  // `kTranspose` instructions strictly vertex-disjoint (and traversal stops
  // before any other `kTranspose`), so total work across the computation is
  // O(V + E).
  const HloInstruction* operand = instruction->operand(0);
  absl::InlinedVector<ChainStep, 4> chain;
  while (operand->user_count() == 1 && !operand->IsRoot()) {
    std::optional<int64_t> operand_no = get_single_chain_operand(operand);
    if (!operand_no.has_value()) {
      break;
    }
    chain.push_back({operand, *operand_no, Shape()});
    operand = operand->operand(*operand_no);
  }
  if (HloPredicateIsNotOp<HloOpcode::kDot>(operand) ||
      operand->user_count() > 1 || operand->IsRoot()) {
    return absl::OkStatus();
  }

  // If possible, set layout of the dot operation such that the transpose is a
  // bitcast to its target output layout (either an existing constraint on the
  // transpose or the default descending layout). Look through single-use
  // reshapes (e.g. from degenerate-dimension removal or DotDimensionNormalizer)
  // and layout-preserving elementwise ops whose other operands are scalars or
  // scalar broadcasts (e.g. ReLU, clamp, or scalar scaling), so sibling
  // branches such as gated MLPs receive matching layouts.
  std::optional<Layout> target_output_layout;
  if (const BufferLayoutConstraint* buffer_constraint =
          GetBufferLayoutConstraint(
              dataflow_analysis_->GetValueDefinedAt(instruction, {}));
      buffer_constraint != nullptr &&
      !buffer_constraint->layout().minor_to_major().empty()) {
    target_output_layout = buffer_constraint->layout();
  }
  if (!target_output_layout.has_value() &&
      (instruction->IsRoot() ||
       absl::c_any_of(instruction->users(),
                      HloPredicateIsOp<HloOpcode::kTuple>))) {
    if (const ShapeLayout* result_layout = constraints->ResultLayout();
        result_layout != nullptr) {
      ShapeIndex result_index;
      if (FindResultIndex(constraints->computation()->root_instruction(),
                          instruction, result_index)) {
        const Shape& subshape =
            ShapeUtil::GetSubshape(result_layout->shape(), result_index);
        if (subshape.has_layout() &&
            !subshape.layout().minor_to_major().empty()) {
          target_output_layout = subshape.layout();
        }
      }
    }
  }
  if (!target_output_layout.has_value()) {
    for (const HloInstruction* user : instruction->users()) {
      for (int64_t i = 0; i < user->operand_count(); ++i) {
        if (user->operand(i) != instruction) {
          continue;
        }
        if (const ShapeLayout* user_constraint =
                constraints->OperandLayout(user, i);
            user_constraint != nullptr &&
            user_constraint->MinorToMajorInLayoutIsSet()) {
          target_output_layout = user_constraint->layout();
          break;
        }
      }
      if (target_output_layout.has_value()) {
        break;
      }
    }
  }
  const Layout output_layout = target_output_layout.value_or(
      LayoutUtil::GetDefaultLayoutForShape(instruction->shape()));

  std::unique_ptr<Layout> transpose_operand_layout =
      ChooseOperandLayoutFromOutputLayout(output_layout, instruction,
                                          /*operand_no=*/0);
  if (transpose_operand_layout == nullptr) {
    return absl::OkStatus();
  }
  Shape shape = instruction->operand(0)->shape();
  *shape.mutable_layout() = *transpose_operand_layout;

  for (ChainStep& step : chain) {
    std::unique_ptr<Layout> aligned_layout =
        ChooseOperandLayoutFromOutputLayout(shape.layout(), step.instruction,
                                            step.operand_no);
    if (aligned_layout == nullptr) {
      return absl::OkStatus();
    }
    step.shape = std::move(shape);
    shape = step.instruction->operand(step.operand_no)->shape();
    *shape.mutable_layout() = *aligned_layout;
  }

  if (!DotCanSupportShapeWithLayout(operand, shape)) {
    return absl::OkStatus();
  }

  const HloInstruction* dot_user =
      chain.empty() ? instruction : chain.back().instruction;
  const int64_t dot_operand_no = chain.empty() ? 0 : chain.back().operand_no;
  ABSL_RETURN_IF_ERROR(SetOperandLayout(shape, dot_user, dot_operand_no));
  if (!chain.empty()) {
    // Also constrain operand 0 of the transpose and every intermediate op's
    // output so forward propagation from the dot, a shared scalar broadcast,
    // or a later layout-constrained custom call cannot pick a different layout
    // or degenerate-dimension order.
    ABSL_RETURN_IF_ERROR(
        SetOperandLayout(chain.front().shape, instruction, /*operand_no=*/0));
    for (const ChainStep& step : chain) {
      // Defer propagation to non-chain (scalar-broadcast) operands so a shared
      // scalar broadcast does not propagate this branch's transposed layout
      // into default-layout peer users ahead of mandatory/backend constraints.
      for (int64_t i = 0; i < step.instruction->operand_count(); ++i) {
        if (i != step.operand_no &&
            step.instruction->operand(i)->shape().IsArray() &&
            step.instruction->operand(i)->shape().dimensions().size() ==
                step.shape.dimensions().size()) {
          ABSL_RETURN_IF_ERROR(SetArrayOperandLayout(
              step.shape.layout(), step.instruction, i, /*mandatory=*/true,
              /*dfs=*/false));
        }
      }
      ABSL_RETURN_IF_ERROR(SetInstructionLayout(step.shape, step.instruction));
    }
  }
  return absl::OkStatus();
}

absl::Status GpuLayoutAssignment::AddBackendConstraints(
    LayoutConstraints* constraints) {
  // Add convolution constraints in reverse postorder that the earliest
  // convolution layout propagates first. This reduces the likelihood of fusion
  // nodes with copies.
  auto post_order = constraints->computation()->MakeInstructionPostOrder();
  for (auto iterator = post_order.rbegin(); iterator != post_order.rend();
       ++iterator) {
    HloInstruction* instruction = *iterator;
    if (IsCustomCallToDnnConvolution(*instruction)) {
      ABSL_RETURN_IF_ERROR(AddBackendConstraintsToDnnConvCustomCall(
          Cast<HloCustomCallInstruction>(instruction), constraints));
    }

    CHECK(!IsCublasLtGemm(*instruction))
        << "Gemm rewriting should run after layout assignment";

    const DebugOptions& debug_options =
        instruction->GetModule()->config().debug_options();
    if (debug_options.xla_gpu_experimental_enable_conv_fusion() &&
        HloPredicateIsOp<HloOpcode::kConvolution>(instruction)) {
      ABSL_RETURN_IF_ERROR(AddBackendConstraintsToConvolution(
          Cast<HloConvolutionInstruction>(instruction), constraints));
    } else if (HloPredicateIsOp<HloOpcode::kDot>(instruction)) {
      ABSL_RETURN_IF_ERROR(AddDotBackendConstraints(
          constraints, Cast<HloDotInstruction>(instruction)));
    } else if (HloPredicateIsOp<HloOpcode::kScaledDot>(instruction)) {
      ABSL_RETURN_IF_ERROR(AddScaledDotBackendConstraints(
          constraints, Cast<HloScaledDotInstruction>(instruction)));
    } else if (HloPredicateIsOp<HloOpcode::kRaggedDot>(instruction)) {
      Shape op0_shape = instruction->operand(0)->shape();
      Shape op1_shape = instruction->operand(1)->shape();
      LayoutUtil::SetToDefaultLayout(&op0_shape);
      LayoutUtil::SetToDefaultLayout(&op1_shape);
      Shape output_shape = instruction->shape();
      LayoutUtil::SetToDefaultLayout(&output_shape);
      ABSL_RETURN_IF_ERROR(SetOperandLayout(op0_shape, instruction, 0));
      ABSL_RETURN_IF_ERROR(SetOperandLayout(op1_shape, instruction, 1));
      ABSL_RETURN_IF_ERROR(SetInstructionLayout(output_shape, instruction));
    } else if (IsCudnnFusion(*instruction) ||
               IsCustomCallToBlockScaling(*instruction)) {
      for (int64_t i = 0; i < instruction->operand_count(); ++i) {
        Shape operand_shape = instruction->operand(i)->shape();
        LayoutUtil::SetToDefaultLayout(&operand_shape);
        ABSL_RETURN_IF_ERROR(SetOperandLayout(operand_shape, instruction, i));
      }
      Shape output_shape = instruction->shape();
      LayoutUtil::SetToDefaultLayout(&output_shape);
      ABSL_RETURN_IF_ERROR(SetInstructionLayout(output_shape, instruction));
    } else if (HloPredicateIsOp<HloOpcode::kTranspose>(instruction)) {
      ABSL_RETURN_IF_ERROR(AddTransposeBackendConstraints(constraints, instruction));
    } else if (HloPredicateIsOp<HloOpcode::kFft>(instruction)) {
      // cuFFT requires a dim0 major layout.
      Shape op0_shape = instruction->operand(0)->shape();
      LayoutUtil::SetToDefaultLayout(&op0_shape);
      Shape output_shape = instruction->shape();
      LayoutUtil::SetToDefaultLayout(&output_shape);
      ABSL_RETURN_IF_ERROR(SetOperandLayout(op0_shape, instruction, 0));
      ABSL_RETURN_IF_ERROR(SetInstructionLayout(output_shape, instruction));
    } else if ((HloPredicateIsOp<HloOpcode::kSort>(instruction) ||
                IsCubDeviceRadixSortNoScratchSize(*instruction)) &&
               instruction->operand(0)->shape().dimensions().size() > 1) {
      // Make sure that all the operands and the output(s) have the same layout.
      Shape keys_shape = instruction->operand(0)->shape();
      Layout keys_layout =
          LayoutUtil::GetDefaultLayoutForRank(keys_shape.dimensions().size());
      for (int64_t i = 0; i < instruction->operand_count(); ++i) {
        Shape shape = instruction->operand(i)->shape();
        *shape.mutable_layout() = keys_layout;
        ABSL_RETURN_IF_ERROR(SetOperandLayout(shape, instruction, i));
        const HloValue& output_buffer =
            instruction->shape().IsArray()
                ? dataflow_analysis_->GetValueDefinedAt(instruction, {})
                : dataflow_analysis_->GetValueDefinedAt(instruction, {i});
        ABSL_RETURN_IF_ERROR(SetBufferLayout(keys_layout, output_buffer));
      }
    } else if (IsCustomCallToTopK(*instruction)) {
      // The operands and outputs of the TopK custom call need to have default
      // layout.
      Layout default_layout = LayoutUtil::GetDefaultLayoutForRank(
          instruction->operand(0)->shape().dimensions().size());
      for (int64_t i = 0; i < instruction->operand_count(); ++i) {
        Shape shape = instruction->operand(i)->shape();
        *shape.mutable_layout() = default_layout;
        ABSL_RETURN_IF_ERROR(SetOperandLayout(shape, instruction, i));
      }
      const HloValue& values_buffer =
          dataflow_analysis_->GetValueDefinedAt(instruction, {0});
      ABSL_RETURN_IF_ERROR(SetBufferLayout(default_layout, values_buffer));
      const HloValue& indices_buffer =
          dataflow_analysis_->GetValueDefinedAt(instruction, {1});
      ABSL_RETURN_IF_ERROR(SetBufferLayout(default_layout, indices_buffer));
    } else if (HloPredicateIsOp<HloOpcode::kBitcastConvert>(instruction)) {
      Shape operand_shape = instruction->operand(0)->shape();
      Shape output_shape = instruction->shape();

      // Sets the layouts of the operand and output shapes to make the bitcast a
      // no-op. The changed dimension is moved to be the most minor one in the
      // layout of the larger shape, and the layout of the smaller shape is
      // derived from the larger one.
      auto assign_layouts = [](Shape* larger_shape, Shape* smaller_shape) {
        const int changed_dim = larger_shape->dimensions().size() - 1;
        if (!LayoutUtil::HasMinorToMajorSetInLayout(*larger_shape)) {
          LayoutUtil::SetToDefaultLayout(larger_shape);
        }
        *larger_shape->mutable_layout() =
            LayoutUtil::MoveDimToMinor(larger_shape->layout(), changed_dim);
        *smaller_shape->mutable_layout() =
            ShapeUtil::DeleteDimension(changed_dim, *larger_shape).layout();
      };

      bool ranks_differ = true;
      if (operand_shape.dimensions().size() >
          output_shape.dimensions().size()) {
        assign_layouts(&operand_shape, &output_shape);
      } else if (operand_shape.dimensions().size() <
                 output_shape.dimensions().size()) {
        assign_layouts(&output_shape, &operand_shape);
      } else {
        ranks_differ = false;
      }

      if (ranks_differ) {
        ABSL_RETURN_IF_ERROR(SetOperandLayout(operand_shape, instruction,
                                         /*operand_no=*/0,
                                         /*mandatory=*/true));
        ABSL_RETURN_IF_ERROR(SetInstructionLayout(output_shape, instruction,
                                             /*mandatory=*/true));
      }
    } else if (HloPredicateIsOp<HloOpcode::kTriangularSolve>(instruction)) {
      // TODO(phawkins): Ideally we would relax this constraint. What we
      // actually want is that:
      // a) the batch dimensions are major, in no particular order.
      // b) the two minor dimensions are in fortran (column-major) order,
      // although for the 'a' argument we could potentially accept row-major
      // order and fold the transpose into the operator.
      Shape op0_shape = instruction->operand(0)->shape();
      Shape op1_shape = instruction->operand(1)->shape();
      Shape output_shape = instruction->shape();
      SetFortranLayout(&op0_shape);
      SetFortranLayout(&op1_shape);
      SetFortranLayout(&output_shape);
      ABSL_RETURN_IF_ERROR(SetOperandLayout(op0_shape, instruction, 0));
      ABSL_RETURN_IF_ERROR(SetOperandLayout(op1_shape, instruction, 1));
      ABSL_RETURN_IF_ERROR(SetInstructionLayout(output_shape, instruction));
    } else if (HloPredicateIsOp<HloOpcode::kReduceScatter>(instruction)) {
      // XLA:GPU can only support reduce-scatter where the scatter dimension
      // is the most major dimension in the layout.
      auto ars = Cast<HloReduceScatterInstruction>(instruction);
      ABSL_RETURN_IF_ERROR(SetInstructionLayout(
          MoveDimToMajor(ars->shape(), ars->scatter_dimension()), ars));
    } else if (HloPredicateIsOp<HloOpcode::kAllGather>(instruction)) {
      // XLA:GPU can only support all-gathers where the gather dimension is the
      // most major dimension in the layout.
      auto ag = Cast<HloAllGatherInstruction>(instruction);
      ABSL_RETURN_IF_ERROR(SetInstructionLayout(
          MoveDimToMajor(ag->shape(), ag->all_gather_dimension()), ag));
    } else if (HloPredicateIsOp<HloOpcode::kAllToAll>(instruction) &&
               instruction->shape().IsArray()) {
      // XLA:GPU can only support all-to-all with split dimensions where the
      // split dimension is the most major dimension in the layout.
      auto* all_to_all = Cast<HloAllToAllInstruction>(instruction);
      ABSL_RETURN_IF_ERROR(SetInstructionLayout(
          MoveDimToMajor(all_to_all->shape(), *all_to_all->split_dimension()),
          all_to_all));
    } else if (HloPredicateIsOp<HloOpcode::kRaggedAllToAll>(instruction)) {
      auto* ragged_all_to_all = Cast<HloRaggedAllToAllInstruction>(instruction);
      // XLA:GPU can only support ragged-all-to-all with the most major ragged
      // dimension in the layout.
      ABSL_RETURN_IF_ERROR(SetInstructionLayout(
          MoveDimToMajor(ragged_all_to_all->shape(), 0), ragged_all_to_all));
    } else if (HloPredicateIsOp<HloOpcode::kSend>(instruction)) {
      Shape s = instruction->operand(0)->shape();
      LayoutUtil::SetToDefaultLayout(&s);
      ABSL_RETURN_IF_ERROR(SetInstructionLayout(s, instruction->operand(0)));
      ABSL_RETURN_IF_ERROR(
          SetArrayOperandLayout(s.layout(), instruction->operand(0), 0));
    } else if (HloPredicateIsOp<HloOpcode::kRecv>(instruction)) {
      Shape s = instruction->shape();
      ShapeUtil::ForEachMutableSubshape(
          &s, [&](Shape* subshape, const ShapeIndex& index) {
            LayoutUtil::SetToDefaultLayout(subshape);
          });
      ABSL_RETURN_IF_ERROR(SetInstructionLayout(s, instruction));
    } else if (IsCustomCallToMemoryPlacement(instruction)) {
      // Make sure that host memory buffers use the default layout so that
      // the compiler does not insert transposes on host memory buffers.
      //
      // However, do not constrain locality-domain device memory placements
      // (which remain in device HBM and support arbitrary layouts) or host
      // memory custom calls on entry computation parameters/results with AUTO
      // layout (no minor-to-major layout specified).
      bool skip_constraint = IsLocalityDomainMemoryPlacement(instruction);
      if (!skip_constraint && instruction->parent()->IsEntryComputation()) {
        const ComputationLayout& entry_layout =
            saved_entry_computation_layout();
        if (IsEntryComputationParameterWithAutoLayout(instruction->operand(0),
                                                      entry_layout) ||
            IsEntryComputationResultWithAutoLayout(
                instruction, entry_layout,
                instruction->parent()->root_instruction())) {
          skip_constraint = true;
        }
      }
      if (!skip_constraint) {
        Shape operand_shape = instruction->operand(0)->shape();
        LayoutUtil::SetToDefaultLayout(&operand_shape);
        ABSL_RETURN_IF_ERROR(SetOperandLayout(operand_shape, instruction, 0));
        ABSL_RETURN_IF_ERROR(SetInstructionLayout(operand_shape, instruction));
      }
    } else if (instruction->opcode() == HloOpcode::kAsyncStart) {
      HloComputation* called_computation =
          instruction->async_wrapped_computation();

      if (called_computation->execution_thread() !=
          HloInstruction::kHostThread) {
        continue;
      }

      Shape new_shape = instruction->shape();
      *new_shape.mutable_tuple_shapes(0) = ShapeUtil::MakeTupleShape(
          called_computation->ComputeProgramShape().parameters());
      *new_shape.mutable_tuple_shapes(1) =
          called_computation->ComputeProgramShape().result();
      ABSL_RETURN_IF_ERROR(SetInstructionLayout(new_shape, instruction,
                                           /*mandatory=*/true,
                                           /*dfs=*/true,
                                           /*allow_alias=*/true));
    } else if (instruction->opcode() == HloOpcode::kAsyncDone) {
      HloComputation* called_computation =
          instruction->async_wrapped_computation();

      if (called_computation->execution_thread() !=
          HloInstruction::kHostThread) {
        continue;
      }

      Shape new_shape = called_computation->root_instruction()->shape();

      ABSL_RETURN_IF_ERROR(SetInstructionLayout(new_shape, instruction,
                                           /*mandatory=*/true,
                                           /*dfs=*/true,
                                           /*allow_alias=*/true));
    }
  }
  return absl::OkStatus();
}

absl::Status GpuLayoutAssignment::SetDotOperandLayout(
    const HloInstruction* instruction, int64_t operand,
    absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> contracting_dims,
    absl::Span<const int64_t> non_contracting_dims, bool mandatory) {
  Shape shape = instruction->operand(operand)->shape();

  // First, try to use the existing layout, if present.
  if (LayoutUtil::HasMinorToMajorSetInLayout(shape) &&
      MatrixLayout::For(shape, batch_dims, contracting_dims,
                        non_contracting_dims)
          .ok()) {
    // Re-set the operand layout, so it becomes mandatory.
    return SetOperandLayout(shape, instruction, operand, mandatory);
  }

  // Next, try the default layout (for the sake of everybody's sanity).
  LayoutUtil::SetToDefaultLayout(&shape);
  if (MatrixLayout::For(shape, batch_dims, contracting_dims,
                        non_contracting_dims)
          .ok()) {
    return SetOperandLayout(shape, instruction, operand, mandatory);
  }

  // Otherwise, place batch dimensions first and try to retain the relative
  // order of contracting and non-contracting dimensions. Contracting is a
  // single dimension (after dot normalization) and non-contracting dimensions
  // are sorted, so comparing first to last is enough to check all of them.
  const bool contracting_is_minor =
      !contracting_dims.empty() && !non_contracting_dims.empty() &&
      non_contracting_dims.back() < contracting_dims.front();
  absl::Span<const int64_t> major_dims =
      contracting_is_minor ? non_contracting_dims : contracting_dims;
  absl::Span<const int64_t> minor_dims =
      contracting_is_minor ? contracting_dims : non_contracting_dims;
  return SetOperandMajorToMinorLayout(
      instruction, operand,
      /*dim_groups=*/{batch_dims, major_dims, minor_dims}, mandatory);
}

absl::Status GpuLayoutAssignment::SetDotOperandLayoutToMinorContracting(
    const HloInstruction* instruction, int64_t operand,
    absl::Span<const int64_t> batch_dims,
    absl::Span<const int64_t> contracting_dims,
    absl::Span<const int64_t> noncontracting_dims) {
  Shape shape = instruction->operand(operand)->shape();

  // If contracting dims are already minor, and the layout is valid, keep it.
  if (LayoutUtil::HasMinorToMajorSetInLayout(shape) &&
      shape.layout().minor_to_major().size() >= contracting_dims.size() &&
      AreContractingDimsMinor(shape.layout(), contracting_dims) &&
      MatrixLayout::For(shape, batch_dims, noncontracting_dims,
                        contracting_dims)
          .ok()) {
    // Re-set the operand layout, so it becomes mandatory.
    return SetOperandLayout(shape, instruction, operand);
  }
  return SetOperandMajorToMinorLayout(
      instruction, operand,
      /*dim_groups=*/
      {batch_dims, noncontracting_dims, contracting_dims});
}

absl::Status GpuLayoutAssignment::SetOperandMajorToMinorLayout(
    const HloInstruction* instruction, int64_t operand,
    std::initializer_list<absl::Span<const int64_t>> dim_groups,
    bool mandatory) {
  size_t size = 0;
  for (auto group : dim_groups) {
    size += group.size();
  }
  std::vector<int64_t> major_to_minor;
  major_to_minor.reserve(size);
  for (const auto& group : dim_groups) {
    major_to_minor.insert(major_to_minor.end(), group.begin(), group.end());
  }

  Shape shape = instruction->operand(operand)->shape();
  *shape.mutable_layout() =
      LayoutUtil::MakeLayoutFromMajorToMinor(major_to_minor);
  return SetOperandLayout(shape, instruction, operand, mandatory,
                          /*dfs=*/mandatory);
}

absl::Status GpuLayoutAssignment::SetDotLayout(
    const HloInstruction* instruction, LayoutConstraints* constraints) {
  // If a user has requested a layout that we can support, use that.
  for (const HloInstruction* user : instruction->users()) {
    for (int64_t i = 0; i < user->operand_count(); ++i) {
      if (user->operand(i) != instruction) {
        continue;
      }

      const ShapeLayout* constraint = constraints->OperandLayout(user, i);
      if ((constraint != nullptr) &&
          DotCanSupportShapeWithLayout(instruction, constraint->shape())) {
        return SetInstructionLayout(constraint->shape(), instruction);
      }
    }
  }

  // Otherwise, use the default layout.
  return SetInstructionLayout(
      LayoutUtil::GetWithDefaultLayout(instruction->shape()), instruction);
}

bool GpuLayoutAssignment::PropagateReductionLayoutToOperand(
    const HloInstruction* user) {
  // We can propagate a layout to make the reduction a row reduction. But
  // propagating the layout is only beneficial if the reduction emitter would be
  // used for the row reduction. Moreover, there's a tradeoff between the
  // benefits of row reductions and the cost of providing a suitable layout.
  int64_t reduction_size = 1;
  for (int64_t reduction_dim : user->dimensions()) {
    reduction_size *= user->operand(0)->shape().dimensions(reduction_dim);
  }
  // During layout assignment, we cannot tell the exact cost of creating a
  // row reduction-friendly layout. The cost will depend on fusion decisions
  // made at a later stage. However, it's reasonable to assume that it is
  // non-zero and won't pay off, if the benefits of row reductions over column
  // reductions are small. This is generally the case, if reduction dimensions
  // are small. The following threshold has been determined empirically and may
  // be conservative.
  // TODO: b/466059465 - Holisitically evaluate the benefits of row reductions
  // vs column reductions and refine this threshold.
  return reduction_size >= 32;
}

// GPU specific layout alignment for reshapes.
// ShapeUtil::AlignLayouts puts 1-sized dimensions at the end of minor_to_major
// (most major), which is good for TPU to avoid padding. But on GPU it can
// cause unnecessary copies.
// Here we preserve the relative position of 1-sized dimensions from
// `template_layout`.
static std::optional<Layout> AlignLayoutsGPU(const Shape& input_shape,
                                             const Shape& output_shape,
                                             const Layout& template_layout) {
  CHECK(input_shape.IsArray());
  CHECK(output_shape.IsArray());

  auto simple_input_shape = ShapeUtil::DropDegenerateDimensions(input_shape);
  auto simple_output_shape = ShapeUtil::DropDegenerateDimensions(output_shape);

  auto simple_output_shape_with_layout =
      ShapeUtil::AlignLayouts(simple_input_shape, simple_output_shape);
  if (!simple_output_shape_with_layout) {
    return std::nullopt;
  }

  if (!ShapeUtil::HasDegenerateDimensions(input_shape) &&
      !ShapeUtil::HasDegenerateDimensions(output_shape)) {
    return simple_output_shape_with_layout->layout();
  }

  auto aligned_minor_to_major_span =
      simple_output_shape_with_layout->layout().minor_to_major();
  absl::InlinedVector<int64_t, 8> aligned_minor_to_major(
      aligned_minor_to_major_span.begin(), aligned_minor_to_major_span.end());

  // For each non-degenerate dimension in output_shape, map it back to its
  // original index.
  absl::InlinedVector<int64_t, 8> dim_map;
  dim_map.reserve(simple_output_shape.dimensions().size());
  for (int64_t i = 0; i < output_shape.dimensions().size(); ++i) {
    if (output_shape.dimensions(i) != 1) {
      dim_map.push_back(i);
    }
  }

  absl::InlinedVector<int64_t, 8> aligned_minor_to_major_mapped;
  aligned_minor_to_major_mapped.reserve(aligned_minor_to_major.size());
  for (int64_t d : aligned_minor_to_major) {
    aligned_minor_to_major_mapped.push_back(dim_map[d]);
  }

  // We want to insert the 1-sized dimensions back into
  // `aligned_minor_to_major_mapped` such that their position relative to the
  // non-1-sized dimensions matches `template_layout`. `initial_ones` collects
  // 1-sized dimensions that appear before any non-1-sized dimension in
  // `template_layout`. `follow_map` maps a non-1-sized dimension d to a list of
  // 1-sized dimensions that follow d in `template_layout`.
  absl::InlinedVector<int64_t, 8> initial_ones;
  absl::flat_hash_map<int64_t, absl::InlinedVector<int64_t, 8>> follow_map;

  int64_t last_non_one = -1;
  for (int64_t d : template_layout.minor_to_major()) {
    if (output_shape.dimensions(d) == 1) {
      if (last_non_one == -1) {
        initial_ones.push_back(d);
      } else {
        follow_map[last_non_one].push_back(d);
      }
    } else {
      last_non_one = d;
    }
  }

  absl::InlinedVector<int64_t, 8> new_minor_to_major;
  new_minor_to_major.reserve(output_shape.dimensions().size());

  // Construct the new minor_to_major layout.
  // 1. Insert initial 1-sized dimensions.
  new_minor_to_major.insert(new_minor_to_major.end(), initial_ones.begin(),
                            initial_ones.end());

  // 2. For each non-1-sized dimension in its bitcast required order, insert it
  // and any 1-sized dimensions that followed it in `template_layout`.
  for (int64_t d : aligned_minor_to_major_mapped) {
    new_minor_to_major.push_back(d);
    auto it = follow_map.find(d);
    if (it != follow_map.end()) {
      new_minor_to_major.insert(new_minor_to_major.end(), it->second.begin(),
                                it->second.end());
    }
  }

  return Layout{new_minor_to_major};
}

static std::unique_ptr<Layout> TryChooseReshapeBitcastLayout(
    const Shape& input_shape_with_layout, const Shape& target_output_shape,
    const Layout& template_layout) {
  if (ShapeUtil::TrueNumDimensions(input_shape_with_layout) == 1 &&
      ShapeUtil::TrueNumDimensions(target_output_shape) == 1) {
    return nullptr;
  }

  auto aligned_layout = AlignLayoutsGPU(input_shape_with_layout,
                                        target_output_shape, template_layout);
  if (aligned_layout) {
    auto operand_layout = aligned_layout.value();
    CHECK_OK(LayoutUtil::ValidateLayoutForShape(operand_layout,
                                                target_output_shape));
    return std::make_unique<Layout>(operand_layout);
  }
  return nullptr;
}

std::unique_ptr<Layout>
GpuLayoutAssignment::ChooseOperandLayoutFromOutputLayout(
    const Layout& output_layout, const HloInstruction* instruction,
    int64_t operand_no) {
  const HloInstruction* operand = instruction->operand(operand_no);
  CHECK(instruction->shape().IsArray());
  CHECK(operand->shape().IsArray());
  if (!ShapeUtil::IsScalar(operand->shape()) &&
      operand->shape().dimensions().size() ==
          instruction->shape().dimensions().size() &&
      !InstructionCanChangeLayoutInstance(instruction)) {
    return std::make_unique<Layout>(output_layout);
  }

  if (instruction->opcode() == HloOpcode::kReshape) {
    const Shape& output_shape = instruction->shape();
    Shape output_shape_with_layout = ShapeUtil::MakeShapeWithDenseLayout(
        output_shape.element_type(), output_shape.dimensions(),
        LayoutUtil::MinorToMajor(output_layout));
    Shape operand_shape = operand->shape();
    Layout template_layout =
        LayoutUtil::HasMinorToMajorSetInLayout(operand->shape())
            ? operand->shape().layout()
            : LayoutUtil::GetDefaultLayoutForShape(operand_shape);
    *operand_shape.mutable_layout() = template_layout;

    auto operand_layout = TryChooseReshapeBitcastLayout(
        output_shape_with_layout, operand_shape, template_layout);
    if (operand_layout) {
      return operand_layout;
    }
  }

  return LayoutAssignment::ChooseOperandLayoutFromOutputLayout(
      output_layout, instruction, operand_no);
}

std::unique_ptr<Layout>
GpuLayoutAssignment::ChooseOutputLayoutFromOperandLayout(
    const Layout& operand_layout, const HloInstruction* user,
    int64_t operand_no) {
  const HloInstruction* operand = user->operand(operand_no);

  if (user->opcode() == HloOpcode::kReduce && user->shape().IsTuple()) {
    return LayoutAssignment::ChooseOutputLayoutFromOperandLayout(
        operand_layout, user, operand_no);
  }

  CHECK(user->shape().IsArray() && operand->shape().IsArray());

  if (!ShapeUtil::IsScalar(operand->shape()) &&
      operand->shape().dimensions().size() ==
          user->shape().dimensions().size() &&
      !InstructionCanChangeLayoutInstance(user)) {
    return std::make_unique<Layout>(operand_layout);
  }

  if (user->opcode() == HloOpcode::kReshape) {
    Shape operand_shape_with_layout = ShapeUtil::MakeShapeWithDenseLayout(
        operand->shape().element_type(), operand->shape().dimensions(),
        LayoutUtil::MinorToMajor(operand_layout));
    Shape output_shape = user->shape();
    Layout template_layout =
        LayoutUtil::HasMinorToMajorSetInLayout(user->shape())
            ? user->shape().layout()
            : LayoutUtil::GetDefaultLayoutForShape(output_shape);
    *output_shape.mutable_layout() = template_layout;

    auto user_layout = TryChooseReshapeBitcastLayout(
        operand_shape_with_layout, output_shape, template_layout);
    if (user_layout) {
      return user_layout;
    }
  }

  return LayoutAssignment::ChooseOutputLayoutFromOperandLayout(
      operand_layout, user, operand_no);
}

}  // namespace gpu
}  // namespace xla
