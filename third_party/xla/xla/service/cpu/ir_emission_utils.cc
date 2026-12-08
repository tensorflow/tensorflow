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

#include "xla/service/cpu/ir_emission_utils.h"

#include <algorithm>
#include <cstdint>

#include "absl/log/check.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/backends/cpu/codegen/work_dimensions_util.h"
#include "xla/codegen/device_spec.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/expanders/scatter_simplifier.h"
#include "xla/hlo/transforms/expanders/scatter_utils.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/window_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace cpu {

int64_t GetMinimumAlignmentForArray(
    const Shape& shape, const TargetMachineFeatures& target_machine_features) {
  CHECK(shape.IsArray());

  // We don't require a layout to be set on `shape`.  This only works on CPU
  // because we don't pad our tensors or otherwise have complicated data tiling
  // schemes.

  int64_t allocation_size_bytes =
      ShapeUtil::ElementsIn(shape) *
      ShapeUtil::ByteSizeOfPrimitiveType(shape.element_type());
  return target_machine_features.minimum_alignment_for_allocation(
      allocation_size_bytes);
}

bool PotentiallyImplementedAsEigenConvolution(
    const HloInstruction& convolution,
    const TargetMachineFeatures& target_machine_features) {
  // The following conditions are necessary (but not sufficient) for
  // implementing `convolution` with Eigen convolution:
  // - the input and kernel have a non-zero number of elements.
  // - the input is in NHWC order.
  // - the kernel is in HWIO order.
  //
  // To be sufficient, certain layout constraints need to be satisfied as well.
  const Shape& input_shape = convolution.operand(0)->shape();
  const Shape& kernel_shape = convolution.operand(1)->shape();
  const Shape& output_shape = convolution.shape();

  auto is_aligned = [&](const Shape& shape) {
    return GetMinimumAlignmentForArray(shape, target_machine_features) >=
           TargetMachineFeatures::kEigenExpectedTensorAlignment;
  };

  if (!is_aligned(input_shape) || !is_aligned(kernel_shape) ||
      !is_aligned(output_shape)) {
    return false;
  }

  if (ShapeUtil::IsZeroElementArray(input_shape) ||
      ShapeUtil::IsZeroElementArray(kernel_shape)) {
    return false;
  }
  // Make sure input and kernel has the same data type.
  CHECK(
      ShapeUtil::SameElementTypeIgnoringFpPrecision(input_shape, kernel_shape));
  // TODO(b/65408531): Explore using Eigen dot for complex64 type.
  PrimitiveType primitive_type = input_shape.element_type();
  if (primitive_type != F16 && primitive_type != F32) {
    return false;
  }
  if (window_util::HasWindowReversal(convolution.window())) {
    return false;
  }

  const ConvolutionDimensionNumbers& dnums =
      convolution.convolution_dimension_numbers();
  // Only 1D through 3D convolutions are supported at the moment.
  const int64_t num_spatial_dims = dnums.output_spatial_dimensions_size();
  if (num_spatial_dims < 1 || num_spatial_dims > 3) {
    return false;
  }

  for (int64_t i = 0; i < num_spatial_dims; ++i) {
    if (dnums.input_spatial_dimensions(i) != i + 1) {
      return false;
    }
    if (dnums.kernel_spatial_dimensions(i) != i) {
      return false;
    }
    if (dnums.output_spatial_dimensions(i) != i + 1) {
      return false;
    }
  }

  return dnums.input_batch_dimension() == 0 &&
         dnums.input_feature_dimension() ==
             input_shape.dimensions().size() - 1 &&
         dnums.output_batch_dimension() == 0 &&
         dnums.output_feature_dimension() ==
             output_shape.dimensions().size() - 1 &&
         dnums.kernel_input_feature_dimension() ==
             kernel_shape.dimensions().size() - 2 &&
         dnums.kernel_output_feature_dimension() ==
             kernel_shape.dimensions().size() - 1;
}

bool CanUseEigenConvolution(
    const HloInstruction& convolution,
    const TargetMachineFeatures& target_machine_features) {
  if (!PotentiallyImplementedAsEigenConvolution(convolution,
                                                target_machine_features)) {
    return false;
  }

  const Shape& input_shape = convolution.operand(0)->shape();
  const Shape& kernel_shape = convolution.operand(1)->shape();
  const Shape& output_shape = convolution.shape();

  return LayoutUtil::IsMonotonicWithDim0Major(input_shape.layout()) &&
         LayoutUtil::IsMonotonicWithDim0Major(kernel_shape.layout()) &&
         LayoutUtil::IsMonotonicWithDim0Major(output_shape.layout());
}

bool EmitsNoThunks(const HloInstruction& hlo) {
  switch (hlo.opcode()) {
    // Their semantics are encoded by buffer assignment.
    case HloOpcode::kBitcast:
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kParameter:
    case HloOpcode::kTuple:
    // They only constrain the dataflow graph or the schedule.
    case HloOpcode::kAfterAll:
    case HloOpcode::kAddDependency:
    case HloOpcode::kOptimizationBarrier:
    // Constants are owned by the executable and resolved through buffer
    // assignment at run time.
    case HloOpcode::kConstant:
      return true;
    default:
      return false;
  }
}

namespace {

int64_t ClampCpuScatterWorkGroups(const HloFusionInstruction& fusion,
                                  int64_t requested_workgroups,
                                  const CpuDeviceSpec& cpu_device_spec) {
  if (requested_workgroups <= 1 ||
      !fusion.output_to_operand_aliasing().empty()) {
    return 1;
  }
  const auto* scatter =
      DynCast<HloScatterInstruction>(fusion.fused_expression_root());
  if (scatter == nullptr || !ScatterSimplifier::IsSimplifiedScatter(scatter) ||
      !scatter->scatter_dimension_numbers().input_batching_dims().empty()) {
    return 1;
  }
  // Each destination operand must trace uniquely to its own fusion parameter so
  // in place updates never race with `scatter_indices`, `scatter_updates`, or
  // another variadic destination slot.
  for (const HloInstruction* operand : scatter->scatter_operands()) {
    if (primitive_util::IsSubByteNonPredType(operand->shape().element_type()) ||
        scatter->OperandIndices(operand).size() != 1) {
      return 1;
    }
    const HloInstruction* base = operand;
    while (base->opcode() == HloOpcode::kBitcast) {
      if (base->user_count() != 1) {
        return 1;
      }
      base = base->operand(0);
    }
    if (base->opcode() != HloOpcode::kParameter || base->user_count() != 1) {
      return 1;
    }
  }
  const Shape& update_shape = scatter->scatter_updates().front()->shape();
  if (ShapeUtil::IsZeroElementArray(update_shape) ||
      update_shape.dimensions(0) <= 1) {
    return 1;
  }
  if (!scatter->unique_indices()) {
    if (scatter->scatter_operand_count() > 1) {
      return 1;
    }
    const PrimitiveType type =
        scatter->scatter_operands().front()->shape().element_type();
    const int64_t byte_width = primitive_util::ByteWidth(type);
    // Overwrites require a direct atomic store so they never fall back to a
    // cmpxchg loop that reads potentially uninitialized memory; unpacked 6 bit
    // float stores still lower via 8 bit CAS.
    const int64_t max_bits =
        (IsCpuScatterOverwrite(*scatter) && !primitive_util::IsF6Type(type))
            ? cpu_device_spec.max_atomic_store_bit_width
            : cpu_device_spec.max_atomic_rmw_bit_width;
    if (byte_width > static_cast<int64_t>(MinAlign()) ||
        byte_width * 8 > max_bits) {
      return 1;
    }
  }
  const int64_t num_updates = update_shape.dimensions(0);
  const int64_t updates_per_workgroup =
      CeilOfRatio(num_updates, std::min(requested_workgroups, num_updates));
  return CeilOfRatio(num_updates, updates_per_workgroup);
}

}  // namespace

bool IsCpuScatterFusion(const HloInstruction& instruction) {
  return instruction.opcode() == HloOpcode::kFusion &&
         instruction.fused_expression_root()->opcode() == HloOpcode::kScatter;
}

bool IsCpuScatterOverwrite(const HloScatterInstruction& scatter) {
  const int64_t operand_count = scatter.scatter_operand_count();
  const HloComputation& to_apply = *scatter.to_apply();
  for (int64_t i = 0; i < operand_count; ++i) {
    if (!to_apply.parameter_instruction(i)->IsDead()) {
      return false;
    }
  }
  return true;
}

bool IsCpuScatterDirectAtomicRmw(const HloScatterInstruction& scatter) {
  if (scatter.unique_indices() || scatter.scatter_operand_count() != 1) {
    return false;
  }
  const HloComputation& combiner = *scatter.to_apply();
  if (combiner.num_parameters() != 2 || combiner.instruction_count() != 3) {
    return false;
  }
  const HloInstruction* root = combiner.root_instruction();
  const PrimitiveType type = root->shape().element_type();
  if (root->operand_count() != 2 || !primitive_util::IsIntegralType(type) ||
      primitive_util::IsSubByteNonPredType(type)) {
    return false;
  }
  const HloInstruction* p0 = combiner.parameter_instruction(0);
  const HloInstruction* p1 = combiner.parameter_instruction(1);
  const bool forward = root->operand(0) == p0 && root->operand(1) == p1;
  const bool commuted = root->operand(0) == p1 && root->operand(1) == p0;
  if (root->opcode() == HloOpcode::kSubtract) {
    return forward;
  }
  if (!forward && !commuted) {
    return false;
  }
  switch (root->opcode()) {
    case HloOpcode::kAdd:
    case HloOpcode::kMinimum:
    case HloOpcode::kMaximum:
    case HloOpcode::kAnd:
    case HloOpcode::kOr:
    case HloOpcode::kXor:
      return true;
    default:
      return false;
  }
}

int64_t GetCpuScatterMaxWorkGroups(const HloFusionInstruction& fusion,
                                   int64_t requested_workgroups,
                                   const CpuDeviceSpec& cpu_device_spec) {
  const int64_t workgroups =
      ClampCpuScatterWorkGroups(fusion, requested_workgroups, cpu_device_spec);
  if (workgroups <= 1) {
    return 1;
  }
  const auto& scatter =
      *Cast<HloScatterInstruction>(fusion.fused_expression_root());
  if (!IsScatterDeterministic(&scatter)) {
    return 1;
  }
  // Keep non unique floating point minimum and maximum on one workgroup so fast
  // min/max, fast math flags, and NaN sign or payload bits stay bitwise
  // reproducible across runs.
  if (!scatter.unique_indices() &&
      primitive_util::IsFloatingPointType(
          scatter.scatter_operands().front()->shape().element_type())) {
    return 1;
  }
  return workgroups;
}

int64_t GetCpuScatterEffectiveWorkGroups(const HloFusionInstruction& fusion,
                                         const CpuDeviceSpec& cpu_device_spec) {
  return ClampCpuScatterWorkGroups(fusion, GetCpuFusionWorkGroupCount(fusion),
                                   cpu_device_spec);
}

}  // namespace cpu
}  // namespace xla
