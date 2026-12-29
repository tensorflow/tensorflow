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

#include "xla/backends/gpu/hlo/transforms/fusion/gemm_fusion.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <queue>
#include <string>
#include <utility>
#include <variant>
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
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "xla/backends/gpu/codegen/triton/support.h"
#include "xla/backends/gpu/codegen/triton/triton_gemm_config.h"
#include "xla/backends/gpu/core/autotuner/triton/triton_configs.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/analysis/gpu_fusible.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/backends/gpu/hlo/transforms/bitcast_utils.h"
#include "xla/backends/gpu/hlo/transforms/convert_triton_gemm_config.h"
#include "xla/backends/gpu/hlo/utils/dot_utils.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/hlo/analysis/indexing/symbolic_expr_context.h"
#include "xla/hlo/analysis/shape_tracker.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/analysis/tiling/tile.h"
#include "xla/hlo/analysis/tiling/tiled_hlo.h"
#include "xla/hlo/analysis/tiling/tiling_space.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/hlo/transforms/instruction_fusion.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/hlo/utils/hlo_traversal.h"
#include "xla/literal.h"
#include "xla/map_util.h"
#include "xla/primitive_util.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tsl/platform/logging.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

namespace {

// Difference of input and output data volumes of an instruction.
std::optional<int64_t> InputMinusOutputBytes(const HloInstruction& hlo) {
  CHECK(!hlo.shape().IsTuple());
  int64_t input_size = 0;
  for (const HloInstruction* operand : hlo.operands()) {
    if (operand->shape().IsTuple()) {
      return std::nullopt;
    }
    input_size += ShapeUtil::ByteSizeOf(operand->shape());
  }
  return input_size - ShapeUtil::ByteSizeOf(hlo.shape());
}

// Tells if an instruction has no user into which it could be fused.
// More cases should be added here.
bool CanNotBeFusedIntoAUser(const HloInstruction& hlo) {
  return hlo.IsRoot() || (hlo.user_count() == 1 && hlo.users()[0]->IsRoot() &&
                          hlo.users()[0]->opcode() == HloOpcode::kTuple);
}

// Let input and output data volumes of a fusion grow by small amounts.
constexpr int kIoToleranceBytes = 1024;

// Returns true if all users of the given operand are kSlice operations
// with the same shape as `slice_shape`.
bool AllUsersAreSlicesWithSameShape(const HloInstruction& operand,
                                    const Shape& slice_shape) {
  for (const HloInstruction* user : operand.users()) {
    if (user->opcode() != HloOpcode::kSlice ||
        !ShapeUtil::SameDimensions(user->shape(), slice_shape)) {
      return false;
    }
  }
  return true;
}

// Returns true if every user of `hlo` is a slice.
bool AllUsersAreSlices(const HloInstruction& hlo) {
  return absl::c_all_of(hlo.users(), [](const HloInstruction* user) {
    return user->opcode() == HloOpcode::kSlice;
  });
}

// Whether giving each consumer of `hlo` its own copy is cheap. True when `hlo`
// is cheap to recompute (a parameter/constant read, or an elementwise op that
// recomputes only the needed tile), or when every user only slices it, so each
// reads a sub-region of the one materialized result without re-running `hlo`.
// Anything else is conservatively assumed to redo its full computation per
// consumer.
bool IsCheapToDuplicate(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kParameter ||
         hlo.opcode() == HloOpcode::kConstant || hlo.IsElementwise() ||
         AllUsersAreSlices(hlo);
}

// Returns the first instruction in the operand chain of `hlo` (including `hlo`
// itself) that is not a bitcast.
const HloInstruction* SkipBitcasts(const HloInstruction* hlo) {
  while (hlo->opcode() == HloOpcode::kBitcast) {
    hlo = hlo->operand(0);
  }
  return hlo;
}

// Number of users of `hlo`, not counting the root tuple of its computation,
// which only passes the buffer through (loop-carried values in loop bodies).
int64_t UserCountIgnoringRootTuple(const HloInstruction* hlo) {
  const HloInstruction* root = hlo->parent()->root_instruction();
  return absl::c_count_if(hlo->users(), [&](const HloInstruction* user) {
    return user != root || user->opcode() != HloOpcode::kTuple;
  });
}

// Tells if `operand` reads a buffer that already exists (a parameter, a
// constant, or a tuple element of a parameter, as in loop bodies) through
// bitcasts, reshapes and dynamic slices, all of which GemmFusion fuses anyway.
// Every instruction on the way must have a single user.
bool IsSingleUserBufferRead(const HloInstruction* operand) {
  while (operand->user_count() == 1 &&
         HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kReshape,
                          HloOpcode::kDynamicSlice>(operand)) {
    operand = operand->operand(0);
  }
  if (HloPredicateIsOp<HloOpcode::kParameter, HloOpcode::kConstant>(operand)) {
    return operand->user_count() == 1;
  }
  return operand->opcode() == HloOpcode::kGetTupleElement &&
         operand->operand(0)->opcode() == HloOpcode::kParameter &&
         UserCountIgnoringRootTuple(operand) == 1;
}

// Tells that fusing an instruction as an input is efficient.
bool IsInputWorthFusing(const HloInstruction& hlo) {
  std::optional<int64_t> input_minus_output_bytes = InputMinusOutputBytes(hlo);
  if (!input_minus_output_bytes.has_value()) {
    return false;
  }
  if (input_minus_output_bytes.value() <= kIoToleranceBytes) {
    return true;
  }
  if (hlo.user_count() > 1) {
    return false;
  }
  if (hlo.opcode() == HloOpcode::kSlice &&
      hlo_query::AllOperandsAreParametersOrConstants(hlo)) {
    return true;
  }

  // Explanation:
  // * Operand user count > 1 - if the producer of the slice has a single user
  //   the slice can be fused into the producer instead of here.
  // * AllUsersAreSlicesWithSameShape - slices of the same shape can be
  //   fused into the producer by the multi output fusion pass.
  // * IsCheapToDuplicate - fusing the slice duplicates the shared operand into
  //   each consumer, so only do it when that duplication is cheap.
  if (hlo.opcode() == HloOpcode::kSlice) {
    const HloInstruction* operand = hlo.operand(0);
    while (HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kTranspose,
                            HloOpcode::kReshape>(operand) &&
           operand->user_count() == 1) {
      operand = operand->operand(0);
    }
    if (operand->user_count() > 1 &&
        !AllUsersAreSlicesWithSameShape(*operand, hlo.shape()) &&
        IsCheapToDuplicate(*operand)) {
      return true;
    }
  }

  const bool enable_subchannel_dequantisation_fusion =
      hlo.GetModule()
          ->config()
          .debug_options()
          .xla_gpu_experimental_enable_subchannel_dequantisation_fusion();
  if (hlo.opcode() == HloOpcode::kMultiply) {
    // Bitcasts don't change the data volume, so on their own they always look
    // worth fusing. Look through them to judge the actual producer instead,
    // which may not be (e.g. another dot fusion).
    return enable_subchannel_dequantisation_fusion &&
           IsInputWorthFusing(*SkipBitcasts(hlo.operand(0))) &&
           IsInputWorthFusing(*SkipBitcasts(hlo.operand(1)));
  }
  return absl::c_all_of(hlo.operands(), IsSingleUserBufferRead);
}

// Tells that fusing an instruction as an output is efficient.
bool IsOutputWorthFusing(const HloInstruction& hlo) {
  std::optional<int64_t> input_minus_output_bytes = InputMinusOutputBytes(hlo);
  if (!input_minus_output_bytes.has_value()) {
    return false;
  }

  return CanNotBeFusedIntoAUser(hlo) ||
         input_minus_output_bytes.value() >= -kIoToleranceBytes;
}

// Tells how many new parameters does a fusion gain by fusing the operation as
// an input.
int64_t NumAddedParameters(const HloInstruction& hlo) {
  // Non-scalar constant is equivalent to a parameter: one input, one output.
  if (hlo.opcode() == HloOpcode::kParameter ||
      (hlo.opcode() == HloOpcode::kConstant &&
       !ShapeUtil::IsScalar(hlo.shape()))) {
    return 0;
  }
  // All other instructions add all own inputs and remove own single output.
  return hlo.operand_count() - 1;
}

// Holds all information necessary to insert a fusion computation into the
// original HLO module.
struct Fusion {
  // Ordered pointers to HLO instructions in the original module that are used
  // as parameters in the fusion computation.
  std::vector<HloInstruction*> inputs;
  // The fusion computation.
  std::unique_ptr<HloComputation> computation;
  // Pointer to the output in the original HLO module that the fusion
  // computation replaces.
  HloInstruction* output = nullptr;
};

// Some instructions can be codegened by Triton, but we don't allow them in
// GEMM fusions specifically or it doesn't make sense to fuse.
bool AllowedInGemmFusion(const HloInstruction& instr) {
  if (!instr.IsFusible()) {
    return false;
  }
  if (instr.has_called_computations()) {
    // Blocks instructions with sub-computations - fusing these is not
    // implemented (currently crashes) and we don't want to fuse them anyway at
    // the moment. Includes kFusion, kReduce, kAllReduce, etc.
    return false;
  }
  // Collectives need runtime collective parameters, so keep them separate.
  if (hlo_query::IsCollectiveCommunicationOp(instr.opcode())) {
    return false;
  }
  // Triton emitter requires concatenate operands to be aligned to the tile size
  // to avoid tiles straddling operand boundaries. Since we don't know the
  // concrete tile size yet, we enforce divisibility by a minimum reasonable
  // tile size (64).
  if (const auto* concat = DynCast<HloConcatenateInstruction>(&instr);
      concat != nullptr &&
      !IsConcatenateAligned(*concat, /*min_fragment_size=*/64)) {
    return false;
  }
  return HloPredicateIsNotOp<HloOpcode::kDot, HloOpcode::kScaledDot,
                             HloOpcode::kParameter, HloOpcode::kAllGatherDone>(
      &instr);
}

// Returns true if we should consider fusing the instruction into the GEMM
// fusion.
bool IncludeInSearchSpace(const HloInstruction& instr,
                          const se::GpuComputeCapability& gpu_version) {
  return AllowedInGemmFusion(instr) &&
         IsTritonSupportedInstructionForFusion(instr, gpu_version);
}

HloInstruction* CreateBitcastWithShape(Shape shape,
                                       HloInstruction& new_operand) {
  CopyElementType(new_operand.shape(), &shape);
  return new_operand.parent()->AddInstruction(
      HloInstruction::CreateBitcast(shape, &new_operand));
}

// Holds a module of the search space surrounding a dot instruction in order to
// create an optimal fusion.
class FusionSearchSpace {
 public:
  // Dot instruction is kept, but not owned, so must outlive the search space.
  FusionSearchSpace(HloInstruction* dot,
                    const se::DeviceDescription& device_description)
      : original_dot_(dot), device_description_(device_description) {
    const se::GpuComputeCapability& gpu_version =
        device_description.gpu_compute_capability();
    module_ = std::make_unique<HloModule>(
        absl::StrCat(dot->name(), "_fusion_search_space"),
        dot->GetModule()->config());
    HloComputation::Builder builder(absl::StrCat(dot->name(), "_computation"));
    // Find the highest suitable user of the dot to be the root of the
    // fusion.
    HloInstruction* fusion_output = dot;
    while (fusion_output->user_count() == 1 &&
           IncludeInSearchSpace(*fusion_output->users()[0], gpu_version)) {
      fusion_output = fusion_output->users()[0];
    }
    // Starting from the root of the fusion, fuse upwards.
    HloInstruction* cloned_output =
        FuseOperandsRecursively(fusion_output, builder, gpu_version);
    entry_ = module_->AddEntryComputation(builder.Build(cloned_output));
  }

  HloInstruction* original_dot() const { return original_dot_; }
  HloComputation* entry() const { return entry_; }
  const se::DeviceDescription& device_description() const {
    return device_description_;
  }

  const absl::flat_hash_map<HloInstruction*, HloInstruction*>&
  original_to_fused() const {
    return original_to_fused_;
  }

  const absl::flat_hash_map<HloInstruction*, HloInstruction*>&
  fused_to_original() const {
    return fused_to_original_;
  }

  // Given a fusion operand + fusion parameter pair in the fusion search space,
  // returns the corresponding instruction in the original HLO module. If there
  // is a shape mismatch (due to bitcast shepherding) or it's a newly added
  // bitcast without a corresponding original instruction, it will create a new
  // instruction in the original module and return it.
  absl::StatusOr<HloInstruction*> GetOrCreateOriginalInstruction(
      HloInstruction* fusion_operand, HloInstruction* fusion_param);

  // Swaps a bitcast with its operand, if possible (collapsing with an operand
  // bitcast/reshape if present). Returns the replacement instruction. If it
  // cannot be hoisted, returns the original instruction.
  absl::StatusOr<HloInstruction*> HoistBitcast(HloInstruction* instr);

  // Swaps a bitcast with its user, if possible (collapsing with a user
  // bitcast/reshape if present). Returns the new user (which is now the
  // immediate user of the operand). If the bitcast was root and sunk, returns
  // nullptr. If it cannot be sunk, returns the original instruction.
  absl::StatusOr<HloInstruction*> SinkBitcast(HloInstruction* instr);

 private:
  // Recursive DFS to create maximum possible fusion.
  HloInstruction* FuseOperandsRecursively(
      HloInstruction* instr, HloComputation::Builder& builder,
      const se::GpuComputeCapability& gpu_version);
  // A module containing the search space. Each op is cloned and can be mapped
  // to the original HLO with `fused_to_original`.
  std::unique_ptr<HloModule> module_;
  // Ordered pointers to HLO instructions in the original module that are used
  // as parameters in the fusion computation.
  std::vector<HloInstruction*> inputs_;
  // The entry computation of the module.
  HloComputation* entry_ = nullptr;
  // Maps between original and search space instructions.
  absl::flat_hash_map<HloInstruction*, HloInstruction*> original_to_fused_;
  // Maps between search space and original instructions.
  absl::flat_hash_map<HloInstruction*, HloInstruction*> fused_to_original_;
  // Pointer to the dot instruction in the original module.
  HloInstruction* original_dot_ = nullptr;
  // Description of the target GPU.
  const se::DeviceDescription& device_description_;
};

HloInstruction* FusionSearchSpace::FuseOperandsRecursively(
    HloInstruction* instr, HloComputation::Builder& builder,
    const se::GpuComputeCapability& gpu_version) {
  if (auto it = original_to_fused_.find(instr);
      it != original_to_fused_.end()) {
    // We have already processed this instruction. Return the corresponding
    // instruction within the fusion space.
    return it->second;
  }

  if (instr == original_dot_ || IncludeInSearchSpace(*instr, gpu_version)) {
    VLOG(10) << "Including in search space: " << instr->ToString();
    // Found a candidate to fuse - recurse on its operands.
    std::vector<HloInstruction*> new_operands;
    new_operands.reserve(instr->operand_count());
    for (HloInstruction* operand : instr->operands()) {
      new_operands.push_back(
          FuseOperandsRecursively(operand, builder, gpu_version));
    }
    HloInstruction* cloned = builder.AddInstruction(
        instr->CloneWithNewOperands(instr->shape(), new_operands));
    original_to_fused_[instr] = cloned;
    fused_to_original_[cloned] = instr;
    return cloned;
  }

  // Boundary reached: create a parameter.
  VLOG(10) << "Not including in search space: " << instr->ToString();
  HloInstruction* param =
      builder.AddInstruction(HloInstruction::CreateParameter(
          inputs_.size(), instr->shape(),
          absl::StrCat("parameter_", inputs_.size())));
  inputs_.push_back(instr);
  original_to_fused_[instr] = param;
  fused_to_original_[param] = instr;
  return param;
}

// Returns true if all users of the parameter are bitcast or reshape
// instructions with the given shape. This means we can safely swap out the
// parameter shape for the new shape.
bool CanReplaceParameterShape(HloInstruction* parameter,
                              const Shape& new_shape) {
  for (HloInstruction* user : parameter->users()) {
    if (user->opcode() == HloOpcode::kReshape &&
        !ShapeUtil::ReshapeIsBitcast(parameter->shape(), user->shape())) {
      return false;
    }
    if (HloPredicateIsNotOp<HloOpcode::kBitcast, HloOpcode::kReshape>(user) ||
        user->shape() != new_shape) {
      return false;
    }
  }
  return true;
}

absl::StatusOr<HloInstruction*> FusionSearchSpace::HoistBitcast(
    HloInstruction* instr) {
  if (instr->shape().element_type() !=
      instr->operand(0)->shape().element_type()) {
    return instr;
  }
  HloInstruction* operand = instr->mutable_operand(0);
  HloInstruction* new_instr = nullptr;

  switch (operand->opcode()) {
    case HloOpcode::kParameter: {
      if (!CanReplaceParameterShape(operand, instr->shape())) {
        return instr;
      }
      // Just update parameter shape in the submodule.
      // We will realize the bitcast in the original module later.
      Shape new_shape = instr->shape();
      CopyElementType(operand->shape(), &new_shape);

      *operand->mutable_shape() = new_shape;
      // Copy users to a new vector to avoid invalidating the iterator.
      std::vector<HloInstruction*> users(operand->users().begin(),
                                         operand->users().end());
      for (HloInstruction* user : users) {
        ABSL_RETURN_IF_ERROR(user->ReplaceAllUsesWith(operand));
        ABSL_RETURN_IF_ERROR(
            user->parent()->RemoveInstructionAndUnusedOperands(user));
      }
      return operand;
    }
    // To hoist past a reshape or bitcast, we try collapsing the two into a
    // single bitcast and then hoisting that.
    case HloOpcode::kReshape: {
      if (!ShapeUtil::ReshapeIsBitcast(operand->operand(0)->shape(),
                                       operand->shape())) {
        return instr;
      }
      [[fallthrough]];
    }
    case HloOpcode::kBitcast: {
      HloInstruction* arg = operand->mutable_operand(0);
      new_instr = instr->parent()->AddInstruction(
          HloInstruction::CreateBitcast(instr->shape(), arg));
      if (auto it = fused_to_original_.find(operand);
          it != fused_to_original_.end()) {
        HloInstruction* original_op = it->second;
        fused_to_original_[new_instr] = original_op;
        original_to_fused_[original_op] = new_instr;
      }
      ABSL_RETURN_IF_ERROR(instr->ReplaceAllUsesWith(new_instr));
      ABSL_RETURN_IF_ERROR(
          instr->parent()->RemoveInstructionAndUnusedOperands(instr));
      return HoistBitcast(new_instr);
    }
    case HloOpcode::kConstant: {
      auto* constant = Cast<HloConstantInstruction>(operand);
      if (!ShapeUtil::IsEffectiveScalar(constant->shape())) {
        return instr;
      }
      ABSL_ASSIGN_OR_RETURN(Literal new_literal, constant->literal().Reshape(
                                                instr->shape().dimensions()));
      new_instr = instr->parent()->AddInstruction(
          HloInstruction::CreateConstant(std::move(new_literal)));
      break;
    }
    case HloOpcode::kBroadcast: {
      absl::StatusOr<BitcastParams> params = CalculateBitcastOfBroadcast(
          Cast<HloBroadcastInstruction>(operand), instr->shape());
      if (!params.ok()) {
        return instr;
      }
      HloInstruction* arg = operand->mutable_operand(0);
      HloInstruction* new_bitcast =
          CreateBitcastWithShape(params->new_shape, *arg);
      new_instr =
          instr->parent()->AddInstruction(HloInstruction::CreateBroadcast(
              instr->shape(), new_bitcast, params->new_dims));
      break;
    }
    case HloOpcode::kTranspose: {
      absl::StatusOr<BitcastParams> params = CalculateBitcastOfTranspose(
          Cast<HloTransposeInstruction>(operand), instr->shape());
      if (!params.ok()) {
        return instr;
      }
      HloInstruction* arg = operand->mutable_operand(0);
      HloInstruction* new_bitcast =
          CreateBitcastWithShape(params->new_shape, *arg);
      new_instr =
          instr->parent()->AddInstruction(HloInstruction::CreateTranspose(
              instr->shape(), new_bitcast, params->new_dims));
      break;
    }
    default: {
      if (!operand->IsElementwise()) {
        return instr;
      }
      // Elementwise operations preserve logical indices, not necessarily
      // physical offsets. In particular, a layout-changing copy cannot be
      // commuted with a bitcast using the same shape for every operand.
      if (absl::c_any_of(operand->operands(), [&](HloInstruction* arg) {
            return !ShapeUtil::EqualIgnoringElementType(operand->shape(),
                                                        arg->shape());
          })) {
        return instr;
      }
      // bitcast(op(a, b)) -> op(bitcast(a), bitcast(b))
      std::vector<HloInstruction*> new_operands;
      for (HloInstruction* arg : operand->operands()) {
        new_operands.push_back(CreateBitcastWithShape(instr->shape(), *arg));
      }
      new_instr = instr->parent()->AddInstruction(
          operand->CloneWithNewOperands(instr->shape(), new_operands));
      break;
    }
  }

  if (new_instr == nullptr) {
    return instr;
  }

  // Preserve mapping to original HLO.
  if (auto it = fused_to_original_.find(operand);
      it != fused_to_original_.end()) {
    HloInstruction* original_op = it->second;
    fused_to_original_[new_instr] = original_op;
    original_to_fused_[original_op] = new_instr;
  }

  ABSL_RETURN_IF_ERROR(instr->ReplaceAllUsesWith(new_instr));
  ABSL_RETURN_IF_ERROR(instr->parent()->RemoveInstructionAndUnusedOperands(instr));
  return new_instr;
}

absl::StatusOr<HloInstruction*> FusionSearchSpace::SinkBitcast(
    HloInstruction* instr) {
  if (instr->shape().element_type() !=
      instr->operand(0)->shape().element_type()) {
    return instr;
  }
  HloInstruction* operand = instr->mutable_operand(0);

  // If bitcast is root, strip it to push it out of the fusion.
  if (instr->IsRoot()) {
    instr->parent()->set_root_instruction(operand,
                                          /*accept_different_shape=*/true);
    ABSL_RETURN_IF_ERROR(instr->parent()->RemoveInstructionAndUnusedOperands(instr));
    return nullptr;
  }
  // We only build fusions where epilogues have single users. This could be
  // extended to handle the general case, but isn't needed for now.
  if (instr->user_count() != 1) {
    return instr;
  }

  HloInstruction* user = instr->users()[0];
  HloInstruction* new_instr = nullptr;
  switch (user->opcode()) {
    case HloOpcode::kTranspose: {
      absl::StatusOr<BitcastParams> params = CalculateTransposeOfBitcast(
          Cast<HloTransposeInstruction>(user), operand->shape());
      if (!params.ok()) {
        return instr;
      }
      Shape new_transpose_shape = params->new_shape;
      CopyElementType(operand->shape(), &new_transpose_shape);
      new_instr =
          instr->parent()->AddInstruction(HloInstruction::CreateTranspose(
              new_transpose_shape, operand, params->new_dims));
      break;
    }
    case HloOpcode::kBroadcast: {
      absl::StatusOr<BitcastParams> params = CalculateBroadcastOfBitcast(
          Cast<HloBroadcastInstruction>(user), operand->shape());
      if (!params.ok()) {
        return instr;
      }
      Shape new_broadcast_shape = params->new_shape;
      CopyElementType(operand->shape(), &new_broadcast_shape);
      new_instr =
          instr->parent()->AddInstruction(HloInstruction::CreateBroadcast(
              new_broadcast_shape, operand, params->new_dims));
      break;
    }
    // To sink past a reshape or bitcast, we try collapsing the two into a
    // single bitcast and then sinking that.
    case HloOpcode::kReshape: {
      if (!ShapeUtil::ReshapeIsBitcast(instr->shape(), user->shape())) {
        return instr;
      }
      [[fallthrough]];
    }
    case HloOpcode::kBitcast: {
      HloInstruction* new_bitcast = instr->parent()->AddInstruction(
          HloInstruction::CreateBitcast(user->shape(), operand));
      if (auto it = fused_to_original_.find(user);
          it != fused_to_original_.end()) {
        HloInstruction* original_op = it->second;
        fused_to_original_[new_bitcast] = original_op;
        original_to_fused_[original_op] = new_bitcast;
      }
      ABSL_RETURN_IF_ERROR(user->ReplaceAllUsesWith(new_bitcast));
      ABSL_RETURN_IF_ERROR(
          instr->parent()->RemoveInstructionAndUnusedOperands(user));
      return SinkBitcast(new_bitcast);
    }
    default: {
      if (!user->IsElementwise()) {
        return instr;
      }
      // As in HoistBitcast, logical elementwise semantics do not justify
      // commuting a bitcast across a change in physical layout.
      if (absl::c_any_of(user->operands(), [&](HloInstruction* arg) {
            return !ShapeUtil::EqualIgnoringElementType(user->shape(),
                                                        arg->shape());
          })) {
        return instr;
      }
      // Sink past elementwise users.
      // op(bitcast(a), b) -> bitcast(op(a, bitcast(b)))
      std::vector<HloInstruction*> new_operands;
      for (HloInstruction* arg : user->operands()) {
        if (arg == instr) {
          new_operands.push_back(operand);
        } else {
          new_operands.push_back(
              CreateBitcastWithShape(operand->shape(), *arg));
        }
      }
      Shape new_user_shape = operand->shape();
      CopyElementType(user->shape(), &new_user_shape);
      new_instr = instr->parent()->AddInstruction(
          user->CloneWithNewOperands(new_user_shape, new_operands));
      break;
    }
  }

  if (new_instr == nullptr) {
    return instr;
  }
  HloInstruction* new_bitcast = instr->parent()->AddInstruction(
      HloInstruction::CreateBitcast(user->shape(), new_instr));
  // Preserve mapping to original HLO.
  if (auto it = fused_to_original_.find(user); it != fused_to_original_.end()) {
    HloInstruction* original_op = it->second;
    fused_to_original_[new_instr] = original_op;
    fused_to_original_[new_bitcast] = original_op;
    original_to_fused_[original_op] = new_instr;
  }
  ABSL_RETURN_IF_ERROR(user->ReplaceAllUsesWith(new_bitcast));
  ABSL_RETURN_IF_ERROR(instr->parent()->RemoveInstructionAndUnusedOperands(user));
  if (new_bitcast->IsRoot()) {
    new_bitcast->parent()->set_root_instruction(
        new_instr, /*accept_different_shape=*/true);
    ABSL_RETURN_IF_ERROR(
        new_bitcast->parent()->RemoveInstructionAndUnusedOperands(new_bitcast));
  }
  return new_instr;
}

// Removes bitcast and reshape operations from the boundaries of the fused
// computation by hoisting parameter bitcasts and sinking root bitcasts out of
// the fusion.
absl::Status RemoveEdgeBitcasts(HloInstruction* fusion,
                                FusionSearchSpace& search_space) {
  HloComputation* computation = fusion->fused_instructions_computation();
  VLOG(5) << "Removing edge bitcasts in computation: "
          << computation->ToString();

  // 1. Hoist parameter bitcasts
  for (int i = 0; i < computation->num_parameters(); ++i) {
    HloInstruction* param = computation->parameter_instruction(i);
    bool param_changed = true;
    while (param_changed) {
      param_changed = false;
      std::vector<HloInstruction*> users(param->users().begin(),
                                         param->users().end());
      for (HloInstruction* user : users) {
        if (HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kReshape>(user)) {
          ABSL_ASSIGN_OR_RETURN(HloInstruction * hoisted,
                           search_space.HoistBitcast(user));
          if (hoisted != user) {
            param_changed = true;
            break;  // Re-evaluate users of this parameter
          }
        }
      }
    }
  }

  // 2. Sink root bitcasts
  while (HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kReshape>(
      computation->root_instruction())) {
    HloInstruction* root = computation->root_instruction();
    ABSL_ASSIGN_OR_RETURN(HloInstruction * sunk, search_space.SinkBitcast(root));
    if (sunk == root) {
      break;
    }
  }

  VLOG(5) << "Computation after removing edge bitcasts: "
          << computation->ToString();
  return absl::OkStatus();
}

// Builds a map replacing known power-of-2 variables `v` with `v * 2` to model
// that we know they will be divisiable by 2. Specifically, extract the
// variables for block_m, block_n, block_k.
llvm::DenseMap<SymbolicExpr, SymbolicExpr> BuildEvenBlockSizeReplacements(
    const TiledHloInstruction& tiled_dot,
    SymbolicExprContext& symbolic_expr_context) {
  const DotDimensionNumbers& dim_numbers =
      tiled_dot.hlo()->dot_dimension_numbers();
  llvm::DenseMap<SymbolicExpr, SymbolicExpr> even_variable_replacements;
  auto add_var_from_tile = [&](const DimTile& dim_tile) {
    llvm::DenseSet<VariableID> vars;
    dim_tile.size.GetUsedVariables(vars);
    CHECK_EQ(vars.size(), 1)
        << "Expected exactly one tiling variable for non-batch dot dimension: "
        << dim_tile.size.ToString();
    VariableID var = *vars.begin();
    SymbolicExpr var_expr = CreateSymbolicVariable(var, &symbolic_expr_context);
    even_variable_replacements[var_expr] = var_expr * 2;
  };

  // Output non-batch dimensions (block_m, block_n).
  for (int64_t d = dim_numbers.lhs_batch_dimensions_size();
       d < tiled_dot.tile().dim_tiles().size(); ++d) {
    add_var_from_tile(tiled_dot.tile().dim_tiles()[d]);
  }
  // Contracting dimension variable (block_k).
  for (int64_t k_dim : dim_numbers.lhs_contracting_dimensions()) {
    if (k_dim < tiled_dot.operand(0)->tile().dim_tiles().size()) {
      add_var_from_tile(tiled_dot.operand(0)->tile().dim_tiles()[k_dim]);
    }
  }
  return even_variable_replacements;
}

// Returns true if `inst` is an S4 instruction whose minor-most non-unit
// physical dimension has a tile size not divisible by 2.
bool InstructionHasUntileableS4MinorDimension(
    const TiledHloInstruction& inst,
    const llvm::DenseMap<SymbolicExpr, SymbolicExpr>& replacement_map) {
  const Shape& shape = inst.hlo()->shape();
  if (shape.element_type() != PrimitiveType::S4 || !shape.has_layout()) {
    return false;
  }

  // Find the minor-most non-unit dimension according to the physical layout.
  llvm::ArrayRef<DimTile> dim_tiles = inst.tile().dim_tiles();
  auto minor_to_major = shape.layout().minor_to_major();
  auto minor_dim = absl::c_find_if(
      minor_to_major, [&](int64_t dim) { return shape.dimensions(dim) != 1; });
  if (minor_dim == minor_to_major.end()) {
    return false;
  }

  // Evaluate whether the tile size is divisible by 2 after taking into account
  // that non-batch dimensions are even multiples.
  SymbolicExpr tile_size = dim_tiles[*minor_dim].size.Replace(replacement_map);
  return !tile_size.IsMultipleOf(2);
}

// Returns true if any instruction in `instructions`, or in any of their
// (transitively) nested regions, has an untileable S4 minor dimension.
bool AnyInstructionHasUntileableS4MinorDimension(
    absl::Span<const TiledHloInstruction* const> instructions,
    const llvm::DenseMap<SymbolicExpr, SymbolicExpr>& replacement_map) {
  return absl::c_any_of(instructions, [&](const TiledHloInstruction* inst) {
    return InstructionHasUntileableS4MinorDimension(*inst, replacement_map) ||
           absl::c_any_of(inst->hlo_regions(),
                          [&](const TiledHloRegion& region) {
                            return AnyInstructionHasUntileableS4MinorDimension(
                                region.instructions(), replacement_map);
                          });
  });
}

// Most S4 parameters are okay, but there are cases where the tile size along
// the minor-most physical dimension is not divisible by 2 (e.g. if it
// corresponds to a batch dimension which we blindly tile to 1 at the moment, or
// due to complex reshape / transpose indexing before the dot). In such cases,
// we cannot emit sub-byte memory loads. If we detect this case, forbid the
// fusion.
// TODO(b/514309966): Fix tiling to handle this case and remove this check.
FusionDecision CanUnpackS4ParametersInFusion(
    const HloFusionAdaptor& fusion_adaptor,
    SymbolicExprContext& symbolic_expr_context) {
  absl::StatusOr<std::unique_ptr<TilingSpace>> tiling_space =
      TilingSpace::Create(fusion_adaptor, &symbolic_expr_context);
  if (!tiling_space.ok()) {
    return FusionDecision::Forbid(tiling_space.status().message());
  }
  auto tiled_computation =
      TiledHloComputation::Tile(fusion_adaptor, std::move(*tiling_space));
  if (!tiled_computation.ok()) {
    return FusionDecision::Forbid(tiled_computation.status().message());
  }

  if (tiled_computation->roots().size() != 1 ||
      !HloPredicateIsOp<HloOpcode::kDot, HloOpcode::kScaledDot>(
          tiled_computation->roots()[0]->hlo())) {
    return FusionDecision::Forbid(
        "Expected tiled computation root to be a single dot instruction.");
  }
  const TiledHloInstruction* tiled_dot = tiled_computation->roots()[0];

  llvm::DenseMap<SymbolicExpr, SymbolicExpr> replacement_map =
      BuildEvenBlockSizeReplacements(*tiled_dot, symbolic_expr_context);

  // Parameters may live at any nesting level: inside the dot's region, or
  // hoisted out of it if their tile does not depend on the contracting loop.
  if (AnyInstructionHasUntileableS4MinorDimension(
          tiled_computation->instructions(), replacement_map)) {
    return FusionDecision::Forbid(
        "Cannot tile S4 parameter with minor dimension tile size not "
        "divisible by 2.");
  }
  return FusionDecision::Allow();
}

FusionDecision CanTile(SymbolicExprContext& symbolic_expr_context,
                       const HloFusionAdaptor& fusion,
                       const se::DeviceDescription& device_description) {
  absl::StatusOr<std::unique_ptr<TilingSpace>> ts =
      TilingSpace::Create(fusion, &symbolic_expr_context);
  if (!ts.ok()) {
    return FusionDecision::Forbid(
        absl::StrCat("Failed to create tiling space: ", ts.status().message()));
  }
  auto tiled_computation =
      TiledHloComputation::Tile(fusion, std::move(ts.value()));
  if (!tiled_computation.ok()) {
    return FusionDecision::Forbid(
        absl::StrCat("Fusion is not tileable with experimental tiling: ",
                     tiled_computation.status().message()));
  }

  // The symbolic tiling may be satisfiable in theory, but we don't have any
  // tiles that we will actually try. For example, the constraints may require
  // a tile size to be divisible by 3, but all Triton tiles are powers of 2.
  std::optional<HloInstructionAdaptor> dot =
      HloBfsFindIf(fusion.GetRoots(), fusion, [](HloInstructionAdaptor node) {
        return HloPredicateIsOp<HloOpcode::kDot, HloOpcode::kScaledDot>(
            &node.instruction());
      });
  if (!dot.has_value()) {
    return FusionDecision::Forbid("No dot instruction found in the fusion.");
  }
  for (const TritonGemmConfig& config :
       GetDefaultTritonConfigs(device_description.gpu_compute_capability())) {
    absl::StatusOr<xtile::BlockLevelParameters> params =
        FindBlockLevelParameters(fusion, &dot->instruction(), config,
                                 &symbolic_expr_context, device_description);
    if (params.ok()) {
      return FusionDecision::Allow();
    }
  }
  return FusionDecision::Forbid(
      "None of the default Triton configs can be used to tile the fusion.");
}

// Returns true if fusing `producer` into `consumer` is possible and supported.
FusionDecision CanFuse(SymbolicExprContext& symbolic_expr_context,
                       HloInstruction* producer, HloInstruction* consumer,
                       const se::DeviceDescription& device_description) {
  // If the candidate is not a user of the fusion, we have already fused the
  // instruction.
  if (!consumer->IsUserOf(producer)) {
    return FusionDecision::Forbid("Consumer is not a user of producer.");
  }
  // Parameter means we have reached the end of the search space.
  if (HloPredicateIsOp<HloOpcode::kParameter>(producer)) {
    return FusionDecision::Forbid("Cannot fuse parameter.");
  }
  return CanTile(symbolic_expr_context,
                 *HloFusionAdaptor::ForProducerConsumer(producer, consumer),
                 device_description);
}

bool IsBinaryElementwiseOfBroadcastParamOrConst(const HloInstruction& hlo) {
  if (!hlo.IsElementwise() || hlo.operand_count() != 2) {
    return false;
  }
  for (const HloInstruction* operand : hlo.operands()) {
    if (operand->opcode() == HloOpcode::kBroadcast &&
        HloPredicateIsOp<HloOpcode::kParameter, HloOpcode::kConstant>(
            operand->operand(0))) {
      return true;
    }
  }
  return false;
}

// Holds shape tracking information for an instruction during backward BFS.
struct TrackerInfo {
  // Tracker representing shape transformations from the instruction's output
  // to a reference shape. The reference shape is the dot operand shape, unless
  // the tracker was reset (e.g. at a concatenate), in which case it is the
  // shape at which it was reset.
  ShapeTracker tracker;
  // Indicates which dot operand (LHS/0 or RHS/1) the tracker is associated
  // with.
  int64_t dot_operand_index;
  // Dot dimension categories (batch, non-contracting, contracting) of the
  // dimensions of `tracker.output_shape()`. Degenerate dimensions may not be
  // assigned to any category.
  DotOperandDims dims;
};

FusionDecision ShouldFuseConcat(const HloInstruction& concat,
                                const TrackerInfo& tracker) {
  constexpr int kMinConcatFragmentSize = 64;
  if (absl::c_any_of(
          concat.operands(), [&concat](const HloInstruction* operand) {
            return operand->shape().dimensions(concat.concatenate_dimension()) %
                       kMinConcatFragmentSize !=
                   0;
          })) {
    return FusionDecision::Forbid(
        "At least one operand of concatenation cannot be perfectly tiled.");
  }

  int64_t concat_dim = concat.concatenate_dimension();
  std::optional<std::vector<int64_t>> mapped_dims =
      tracker.tracker.MapInputDimensionsToOutputUnordered({concat_dim});

  if (!mapped_dims.has_value() || mapped_dims->size() != 1) {
    return FusionDecision::Forbid(
        "Failed to map concat dimension to dot operand dimension.");
  }
  int64_t mapped_dim = (*mapped_dims)[0];

  absl::Span<const int64_t> contracting =
      tracker.dims.Indices(DotOperandDims::kContracting);
  if (absl::c_linear_search(contracting, mapped_dim)) {
    return FusionDecision::Forbid(
        "Not fusing concatenate along contracting dimension.");
  }

  return FusionDecision::Allow();
}

// Returns the index of the last non-unit dimension in `dims`, or -1 if all
// dimensions have size 1.
int64_t MinorMostNonUnitDim(absl::Span<const int64_t> dims) {
  return dims.rend() - 1 -
         std::find_if(dims.rbegin(), dims.rend(),
                      [](int64_t size) { return size != 1; });
}

// Returns true if the specified dimensions map to the parameter such that their
// minor-most physical dimension has stride 1 and a size that is at least 16
// bytes (128 bits) and 16-byte aligned for vectorized and coalesced memory
// loads. Expects `physical_tracker.output_shape()` to be in physical
// major-to-minor order.
bool HasCoalescedMinorDimension(const ShapeTracker& physical_tracker,
                                absl::Span<const int64_t> dims) {
  std::optional<std::vector<int64_t>> mapped_dims =
      physical_tracker.MapInputDimensionsToOutputUnordered(dims);
  if (!mapped_dims.has_value() || mapped_dims->empty()) {
    return false;
  }

  const Shape& physical_shape = physical_tracker.output_shape();
  int64_t minor_dim = MinorMostNonUnitDim(physical_shape.dimensions());
  if (minor_dim < 0 || !absl::c_linear_search(*mapped_dims, minor_dim)) {
    return false;
  }

  int64_t minor_bits = physical_shape.dimensions(minor_dim) *
                       primitive_util::BitWidth(physical_shape.element_type());
  return minor_bits >= 128 && minor_bits % 128 == 0;
}

// Checks whether the batch dimensions in `physical_tracker` (whose output shape
// is in physical major-to-minor order) are compatible with Triton GEMM tiling.
// Each batch dimension is tiled to size 1, so batch dimensions do not need to
// be physically adjacent to each other as long as they are not merged with
// non-batch dimensions and no non-unit batch dimension is the minor-most
// physical dimension (unless all batch dimensions form a single contiguous
// block, e.g. for broadcasted scale tensors).
FusionDecision CheckBatchDimsForTransposeFusion(
    const ShapeTracker& physical_tracker, absl::Span<const int64_t> batch) {
  if (batch.empty()) {
    return FusionDecision::Allow();
  }
  std::optional<std::vector<int64_t>> mapped_batch =
      physical_tracker.MapInputDimensionsToOutputUnordered(batch);
  if (!mapped_batch.has_value()) {
    return FusionDecision::Forbid("Batch dimension splits other dimensions.");
  }
  int64_t minor_dim =
      MinorMostNonUnitDim(physical_tracker.output_shape().dimensions());
  if (minor_dim < 0 || !absl::c_linear_search(*mapped_batch, minor_dim)) {
    return FusionDecision::Allow();
  }
  if (physical_tracker.MapsToOneStride(batch, /*allow_swaps=*/true)) {
    return FusionDecision::Allow();
  }
  return FusionDecision::Forbid(
      "Minor-most physical dimension is a batch dimension.");
}

// Returns true if the producer of `transpose` is going to be emitted by a
// separate kernel that can absorb the transpose at no extra memory cost, i.e.
// if it is an elementwise instruction (looking through bitcasts and reshapes)
// whose only user is `transpose` and that `ShouldFuseOperand` would not fuse
// into the GEMM. `transpose` must be an instruction of the original module, so
// that all users of its producer are visible.
bool ProducerCanAbsorbTranspose(const HloInstruction& transpose) {
  const HloInstruction* producer = transpose.operand(0);
  while (HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kReshape>(producer) &&
         producer->user_count() == 1) {
    producer = producer->operand(0);
  }
  return producer->user_count() == 1 && producer->IsElementwise() &&
         !IsBinaryElementwiseOfBroadcastParamOrConst(*producer) &&
         !IsInputWorthFusing(*producer);
}

FusionDecision ShouldFuseTranspose(const HloInstruction& transpose,
                                   const HloInstruction& original_transpose,
                                   const TrackerInfo& tracker) {
  const int64_t operand_index = tracker.dot_operand_index;
  ShapeTracker transpose_tracker = tracker.tracker;

  absl::Status status = transpose_tracker.PrependInstruction(&transpose);
  if (!status.ok()) {
    return FusionDecision::Forbid(
        absl::StrCat("Failed to prepend transpose: ", status.message()));
  }
  auto inverted_tracker = transpose_tracker.GetInverted();
  if (!inverted_tracker.ok()) {
    return FusionDecision::Forbid(
        absl::StrCat("Failed to invert shape tracker: ",
                     inverted_tracker.status().message()));
  }
  if (absl::Status layout_status = inverted_tracker->AppendLogicalToPhysical(
          transpose.operand(0)->shape());
      !layout_status.ok()) {
    return FusionDecision::Forbid(absl::StrCat(
        "Failed to apply operand layout: ", layout_status.message()));
  }

  absl::Span<const int64_t> contracting =
      tracker.dims.Indices(DotOperandDims::kContracting);
  absl::Span<const int64_t> non_contracting =
      tracker.dims.Indices(DotOperandDims::kNonContracting);
  absl::Span<const int64_t> batch =
      tracker.dims.Indices(DotOperandDims::kBatch);
  if (!inverted_tracker->MapsToOneStride(contracting)) {
    return FusionDecision::Forbid(
        "Contracting dimension has non-contiguous section.");
  }
  if (FusionDecision batch_decision =
          CheckBatchDimsForTransposeFusion(*inverted_tracker, batch);
      !batch_decision.IsAllowed()) {
    return batch_decision;
  }
  if (operand_index == 1 &&
      !inverted_tracker->MapsToOneStride(non_contracting) &&
      !HasCoalescedMinorDimension(*inverted_tracker, non_contracting)) {
    return FusionDecision::Forbid(
        "Non-contracting RHS dimension has non-contiguous section.");
  }
  // Fusing a transpose that makes a non-contracting dimension non-contiguous,
  // without moving the minor-most dimension, saves no memory traffic if its
  // producer is emitted by a separate kernel anyway: that kernel can write its
  // output in the transposed order instead, at no extra cost. Fusing it,
  // however, makes M or N multi-strided, which constrains the tiling of the
  // GEMM and requires a separate transpose kernel if the GEMM ends up being
  // lowered to cuBLAS. See b/571352199.
  if (!inverted_tracker->MapsToOneStride(non_contracting) &&
      !TransposesMinorDimension(&original_transpose) &&
      ProducerCanAbsorbTranspose(original_transpose)) {
    return FusionDecision::Forbid(
        "Transpose within a non-contracting dimension can be fused into its "
        "producer instead.");
  }
  return FusionDecision::Allow();
}

FusionDecision ShouldFuseOperand(HloInstruction* operand,
                                 const HloInstruction& original_operand,
                                 HloInstruction* fusion,
                                 const std::optional<TrackerInfo>& tracker) {
  int parameter_count = fusion->operand_count() + NumAddedParameters(*operand);
  if (parameter_count > GemmFusion::kMaxParameterPerDotOperand * 2) {
    return FusionDecision::Forbid("Too many parameters.");
  }
  switch (operand->opcode()) {
    case HloOpcode::kTranspose:
      if (!tracker.has_value()) {
        return FusionDecision::Forbid("No shape tracker found for transpose.");
      }
      return ShouldFuseTranspose(*operand, original_operand, *tracker);
    case HloOpcode::kConcatenate:
      if (!tracker.has_value()) {
        return FusionDecision::Forbid(
            "No shape tracker found for concatenate.");
      }
      return ShouldFuseConcat(*operand, *tracker);
    case HloOpcode::kPower:
      if (original_operand.user_count() > 1) {
        return FusionDecision::Forbid(
            "Not fusing power op with multiple users.");
      }
      break;
    case HloOpcode::kDynamicSlice:
      return FusionDecision::Allow();
    default:
      break;
  }

  if (IsBinaryElementwiseOfBroadcastParamOrConst(original_operand) ||
      IsInputWorthFusing(original_operand)) {
    return FusionDecision::Allow();
  }
  return FusionDecision::Forbid("Not obviously profitable to fuse as input.");
}

// Propagates shape tracking information from `user` to `candidate` (operand of
// `user`). Returns the updated TrackerInfo if propagation is successful. If
// propagation fails (e.g. at an unsupported shape-changing operation like
// concat), but the current tracker has no prior steps (it is identity), returns
// a new identity tracker starting at the candidate's shape. Returns nullopt if
// propagation fails and the tracker cannot be reset.
std::optional<TrackerInfo> ComputeCandidateTracker(
    const HloInstruction* candidate, const HloInstruction* user,
    const TrackerInfo& user_info) {
  TrackerInfo candidate_info = user_info;
  if (candidate_info.tracker.PrependInstruction(user).ok()) {
    return candidate_info;
  }
  if (user->IsElementwise()) {
    candidate_info.tracker.SetElementType(candidate->shape().element_type());
    return candidate_info;
  }
  // If there have been no steps added to the tracker, then the memory has not
  // changed and we can start from the candidate's shape (for example, the
  // operand of a concatenate).
  if (user_info.tracker.GetSteps().empty() &&
      HloPredicateIsOp<HloOpcode::kConcatenate, HloOpcode::kSlice>(user)) {
    candidate_info.tracker = ShapeTracker(candidate->shape());
    CHECK_OK(candidate_info.dims.SetShape(candidate->shape()));
    return candidate_info;
  }
  return std::nullopt;
}

// Returns true if the only user of `transpose`, looking through bitcasts and
// reshapes, can absorb it at no extra memory cost. `transpose` must be from
// the original module so that all its users are visible.
bool UserCanAbsorbTranspose(const HloInstruction& transpose) {
  const HloInstruction* user = &transpose;
  do {
    if (user->user_count() != 1) {
      return false;
    }
    user = user->users()[0];
  } while (HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kReshape>(user));
  return user->IsElementwise() || user->opcode() == HloOpcode::kConcatenate;
}

FusionDecision ShouldFuseUserTranspose(const HloInstruction& transpose,
                                       const HloInstruction& original_transpose,
                                       const HloInstruction& fusion,
                                       const ShapeTracker& tracker) {
  const HloInstruction* dot = hlo_query::GetFirstInstructionWithOpcode(
      *fusion.fused_instructions_computation(),
      {HloOpcode::kDot, HloOpcode::kScaledDot});
  if (dot == nullptr) {
    return FusionDecision::Forbid("Dot not found in fusion.");
  }

  // The output of a scaled dot has the same layout as the output of a dot of
  // its LHS and RHS, so the dims of operands 0 and 1 are sufficient.
  absl::StatusOr<DotOperandDims> lhs_dims =
      DotOperandDims::FromDotOperand(dot, 0);
  absl::StatusOr<DotOperandDims> rhs_dims =
      DotOperandDims::FromDotOperand(dot, 1);
  if (!lhs_dims.ok() || !rhs_dims.ok()) {
    return FusionDecision::Forbid("Failed to get dot operand dims.");
  }

  int64_t num_batch = lhs_dims->Rank(DotOperandDims::kBatch);
  int64_t num_lhs_nc = lhs_dims->Rank(DotOperandDims::kNonContracting);
  int64_t num_rhs_nc = rhs_dims->Rank(DotOperandDims::kNonContracting);

  // Dot result always maps to [batch..., lhs_nc..., rhs_nc...].
  absl::InlinedVector<int64_t, 4> batch_dims(num_batch);
  absl::c_iota(batch_dims, 0);

  absl::InlinedVector<int64_t, 4> lhs_nc_dims(num_lhs_nc);
  absl::c_iota(lhs_nc_dims, num_batch);

  absl::InlinedVector<int64_t, 4> rhs_nc_dims(num_rhs_nc);
  absl::c_iota(rhs_nc_dims, num_batch + num_lhs_nc);

  ShapeTracker transpose_tracker = tracker;
  if (!transpose_tracker.AppendInstruction(&transpose).ok()) {
    return FusionDecision::Forbid("Failed to append transpose to tracker.");
  }
  if (!transpose_tracker.AppendLogicalToPhysical(transpose.shape()).ok()) {
    return FusionDecision::Forbid("Failed to apply transpose output layout.");
  }

  if (FusionDecision batch_decision =
          CheckBatchDimsForTransposeFusion(transpose_tracker, batch_dims);
      !batch_decision.IsAllowed()) {
    return batch_decision;
  }
  for (auto& dim : {lhs_nc_dims, rhs_nc_dims}) {
    if (!dim.empty() &&
        !transpose_tracker.MapsToOneStride(dim, /*allow_swaps=*/true)) {
      return FusionDecision::Forbid("Dimension has non-contiguous section.");
    }
  }

  // As in ShouldFuseTranspose, leave a transpose that splits M or N without
  // moving the minor dimension to its user if the user can absorb it.
  if ((!transpose_tracker.MapsToOneStride(lhs_nc_dims) ||
       !transpose_tracker.MapsToOneStride(rhs_nc_dims)) &&
      !TransposesMinorDimension(&original_transpose) &&
      UserCanAbsorbTranspose(original_transpose)) {
    return FusionDecision::Forbid(
        "Transpose within a non-contracting dimension can be fused into its "
        "user instead.");
  }
  return FusionDecision::Allow();
}

// Propagates shape tracking information forward from the dot output to `user`.
// Returns the updated ShapeTracker if propagation is successful, or nullopt if
// propagation fails.
std::optional<ShapeTracker> ComputeUserTracker(
    const HloInstruction* user, std::optional<ShapeTracker> current_tracker) {
  if (!current_tracker.has_value()) {
    return std::nullopt;
  }
  if (current_tracker->AppendInstruction(user).ok()) {
    return current_tracker;
  }
  if (user->IsElementwise()) {
    current_tracker->SetElementType(user->shape().element_type());
    return current_tracker;
  }
  return std::nullopt;
}

FusionDecision ShouldFuseUser(const HloInstruction* user,
                              const HloInstruction& original_user,
                              const HloInstruction* fusion,
                              const std::optional<ShapeTracker>& tracker) {
  switch (user->opcode()) {
    case HloOpcode::kTranspose:
      if (!tracker.has_value()) {
        return FusionDecision::Forbid(
            "No shape tracker found for transpose user.");
      }
      return ShouldFuseUserTranspose(*user, original_user, *fusion, *tracker);
    case HloOpcode::kConcatenate:
      return FusionDecision::Forbid("Not fusing concatenate into epilogue.");
    default:
      break;
  }

  int64_t src_operand_index = user->operand_index(fusion);
  for (int i = 0; i < user->operand_count(); ++i) {
    const HloInstruction* operand = user->operand(i);
    // Skip source operand.
    if (i == src_operand_index) {
      continue;
    }
    // Currently only
    //  - effective parameters
    //  - broadcasts of effective parameters
    //  - broadcasts of scalars
    // are accepted as other inputs of non-unary operations in
    // the output fusion.
    if ((operand->opcode() == HloOpcode::kBroadcast &&
         (ShapeUtil::IsScalar(operand->operand(0)->shape()) ||
          hlo_query::IsEffectiveParameter(*operand->operand(0)))) ||
        hlo_query::IsEffectiveParameter(*operand)) {
      continue;
    }
    return FusionDecision::Forbid(
        "Has multiple inputs - not properly analyzed yet.");
  }

  if (!IsOutputWorthFusing(original_user)) {
    return FusionDecision::Forbid(
        "Not obviously profitable to fuse as output.");
  }
  return FusionDecision::Allow();
}

// Attempts to fuse all candidates and their operands into the fusion.
absl::Status FuseOperandsBFS(
    SymbolicExprContext& symbolic_expr_context, FusionSearchSpace& search_space,
    std::queue<std::pair<HloInstruction*, std::optional<TrackerInfo>>>& queue,
    HloInstruction* fusion) {
  while (!queue.empty()) {
    auto [candidate, tracker] = queue.front();
    queue.pop();

    // In case a candidate had multiple users, it's possible that it was already
    // fused and is no longer a valid candidate.
    if (!fusion->IsUserOf(candidate)) {
      continue;
    }

    // Hoist bitcast away from the fusion if possible. If its operand is another
    // bitcast or reshape, they will be collapsed and we try to keep hoisting.
    if (HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kReshape>(candidate)) {
      ABSL_ASSIGN_OR_RETURN(candidate, search_space.HoistBitcast(candidate));
    }

    const HloInstruction& original_candidate =
        *FindOrDefault(search_space.fused_to_original(), candidate, candidate);
    if (FusionDecision decision =
            ShouldFuseOperand(candidate, original_candidate, fusion, tracker);
        !decision.IsAllowed()) {
      VLOG(5) << "Not fusing operand: " << candidate->ToString()
              << " due to profitability decision: " << decision.Explain();
      continue;
    }
    if (FusionDecision decision =
            CanFuse(symbolic_expr_context, candidate, fusion,
                    search_space.device_description());
        !decision.IsAllowed()) {
      VLOG(5) << "Not fusing operand: " << candidate->ToString()
              << " due to tileability decision: " << decision.Explain();
      continue;
    }
    VLOG(5) << "Fusing operand: " << candidate->ToString();
    HloInstruction::InstructionVector operands = candidate->operands();
    HloInstruction* fused_candidate = fusion->FuseInstruction(candidate);
    for (HloInstruction* operand : operands) {
      std::optional<TrackerInfo> operand_tracker;
      if (tracker.has_value()) {
        operand_tracker =
            ComputeCandidateTracker(operand, fused_candidate, *tracker);
      }
      queue.push({operand, operand_tracker});
    }
  }
  return absl::OkStatus();
}

// Fuses user into the fusion. If the user has more operands than the fusion,
// then it will also attempt to fuse its operands. Returns the new fusion as the
// only way to fuse a user is to create a new fusion.
absl::StatusOr<HloInstruction*> FuseUserAndOperands(
    SymbolicExprContext& symbolic_expr_context, FusionSearchSpace& search_space,
    HloInstruction* fusion, HloInstruction* user) {
  int64_t operand_count = fusion->operand_count();
  HloInstruction* new_fusion =
      fusion->parent()->AddInstruction(HloInstruction::CreateFusion(
          user->shape(), HloInstruction::FusionKind::kCustom, user));
  ABSL_RETURN_IF_ERROR(fusion->parent()->ReplaceInstruction(user, new_fusion));
  new_fusion->MergeFusionInstruction(fusion);
  CHECK_EQ(0, fusion->users().size());
  ABSL_RETURN_IF_ERROR(fusion->parent()->RemoveInstruction(fusion));
  if (new_fusion->operand_count() > operand_count) {
    std::queue<std::pair<HloInstruction*, std::optional<TrackerInfo>>> queue;
    for (HloInstruction* operand : new_fusion->operands()) {
      queue.push({operand, std::nullopt});
    }
    ABSL_RETURN_IF_ERROR(FuseOperandsBFS(symbolic_expr_context, search_space, queue,
                                    new_fusion));
  }
  return new_fusion;
}

absl::StatusOr<HloInstruction*>
FusionSearchSpace::GetOrCreateOriginalInstruction(
    HloInstruction* fusion_operand, HloInstruction* fusion_param) {
  if (auto it = fused_to_original_.find(fusion_operand);
      it != fused_to_original_.end()) {
    HloInstruction* original_instr = it->second;
    if (original_instr->shape() == fusion_param->shape()) {
      return original_instr;
    }
    // Shape mismatch due to bitcast hoisting past boundaries.
    HloInstruction* instr = original_instr->parent()->AddInstruction(
        HloInstruction::CreateBitcast(fusion_param->shape(), original_instr));
    return instr;
  }
  // Some bitcasts were created in the search space and do not have a
  // corresponding original instruction. Find their parent and add the bitcast
  // to the original module.
  if (fusion_operand->opcode() == HloOpcode::kBitcast) {
    ABSL_ASSIGN_OR_RETURN(HloInstruction * original_operand,
                     GetOrCreateOriginalInstruction(
                         fusion_operand->mutable_operand(0), fusion_param));
    HloInstruction* bitcast = original_operand->parent()->AddInstruction(
        HloInstruction::CreateBitcast(fusion_param->shape(), original_operand));
    fused_to_original_[fusion_operand] = bitcast;
    original_to_fused_[bitcast] = fusion_operand;
    return bitcast;
  }
  return absl::InvalidArgumentError(
      absl::StrCat("Non-bitcast instruction not mapped to original module: ",
                   fusion_operand->ToString()));
}

// Creates a fusion from the search space. Starting from the dot instruction,
// it fuses tileable operands using BFS. Then it fuses tileable users and their
// operands until it reaches the root of the search space.
absl::StatusOr<std::variant<Fusion, FusionDecision>> CreateTileableFusion(
    FusionSearchSpace& fusion_search_space, absl::string_view name) {
  const se::DeviceDescription& device_description =
      fusion_search_space.device_description();
  HloInstruction* original_dot = fusion_search_space.original_dot();
  HloInstruction* dot =
      fusion_search_space.original_to_fused().at(original_dot);
  SymbolicExprContext symbolic_expr_context;
  if (!CanTile(symbolic_expr_context, *HloFusionAdaptor::ForInstruction(dot),
               device_description)) {
    return FusionDecision::Forbid("Cannot tile the dot instruction.");
  }

  // Initialize queue with trackers for the LHS and RHS. Scaled dot scales get
  // no tracker, so transposes and concatenates are not fused into them.
  std::queue<std::pair<HloInstruction*, std::optional<TrackerInfo>>> queue;
  for (int64_t i = 0; i < dot->operand_count(); ++i) {
    HloInstruction* operand = dot->mutable_operand(i);
    std::optional<TrackerInfo> tracker;
    if (i < 2) {
      absl::StatusOr<DotOperandDims> dims =
          DotOperandDims::FromDotOperand(dot, i);
      if (!dims.ok()) {
        return FusionDecision::Forbid("Failed to get dot operand dims.");
      }
      tracker = TrackerInfo{ShapeTracker(operand->shape()), i, *dims};
    }
    queue.push({operand, std::move(tracker)});
  }

  // Start with a fusion containing only the dot instruction.
  auto entry = fusion_search_space.entry();
  auto fusion = entry->AddInstruction(HloInstruction::CreateFusion(
      dot->shape(), HloInstruction::FusionKind::kCustom, dot));
  ABSL_RETURN_IF_ERROR(entry->ReplaceInstruction(dot, fusion));

  // Keep track of the original HLO the fusion is replacing.
  HloInstruction* original_output = original_dot;

  // BFS of operands until we cannot tile.
  ABSL_RETURN_IF_ERROR(FuseOperandsBFS(symbolic_expr_context, fusion_search_space,
                                  queue, fusion));

  bool prologue_has_s4 = absl::c_any_of(
      fusion->fused_instructions_computation()->parameter_instructions(),
      [](const HloInstruction* param) {
        return param->shape().element_type() == PrimitiveType::S4;
      });
  // Before creating the epilogue, check if we can tile the dot's S4 prologue.
  if (prologue_has_s4) {
    if (FusionDecision decision = CanUnpackS4ParametersInFusion(
            *HloFusionAdaptor::ForInstruction(fusion), symbolic_expr_context);
        !decision.IsAllowed()) {
      return decision;
    }
  }

  // Initialize tracker for dot users.
  std::optional<ShapeTracker> epilogue_tracker = ShapeTracker(dot->shape());

  // Fuse in users until we cannot tile or reach the root.
  while (!fusion->IsRoot()) {
    // Search space was created so that the result only ever has a single user.
    CHECK_EQ(fusion->users().size(), 1);
    auto user = fusion->users()[0];

    // Sink bitcast and reshape users downwards away from the fusion if
    // possible.
    if (HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kReshape>(user)) {
      ABSL_ASSIGN_OR_RETURN(user, fusion_search_space.SinkBitcast(user));
      // nullptr means we have reached the root of the search space.
      if (user == nullptr) {
        continue;
      }
    }

    HloInstruction* original_user =
        fusion_search_space.fused_to_original().at(user);
    if (FusionDecision decision =
            ShouldFuseUser(user, *original_user, fusion, epilogue_tracker);
        !decision.IsAllowed()) {
      VLOG(5) << "Not fusing user: " << user->ToString()
              << " due to profitability decision: " << decision.Explain();
      break;
    }
    if (FusionDecision decision =
            CanFuse(symbolic_expr_context, fusion, user, device_description);
        !decision.IsAllowed()) {
      VLOG(5) << "Not fusing user: " << user->ToString()
              << " due to tileability decision: " << decision.Explain();
      break;
    }
    VLOG(5) << "Fusing user into epilogue: " << user->ToString();
    epilogue_tracker = ComputeUserTracker(user, std::move(epilogue_tracker));
    ABSL_ASSIGN_OR_RETURN(
        fusion, FuseUserAndOperands(symbolic_expr_context, fusion_search_space,
                                    fusion, user));
    original_output = original_user;
  }

  auto fusion_computation =
      Cast<HloFusionInstruction>(fusion)->fused_instructions_computation();

  ABSL_RETURN_IF_ERROR(RemoveEdgeBitcasts(fusion, fusion_search_space));

  // Find inputs to the fusion from the original module.
  std::vector<HloInstruction*> fusion_inputs;
  for (auto [index, operand] : llvm::enumerate(fusion->operands())) {
    HloInstruction* fusion_param =
        fusion_computation->parameter_instruction(index);
    ABSL_ASSIGN_OR_RETURN(HloInstruction * original_instruction,
                     fusion_search_space.GetOrCreateOriginalInstruction(
                         operand, fusion_param));
    fusion_inputs.push_back(original_instruction);
  }

  return Fusion{std::move(fusion_inputs),
                fusion_computation->Clone(std::string(name)), original_output};
}

// Creates a GEMM fusion around a dot-like instruction (kDot or kScaledDot).
absl::StatusOr<std::variant<Fusion, FusionDecision>> CreateDotFusion(
    HloInstruction& dot, const se::DeviceDescription& device_description,
    absl::string_view name) {
  CHECK((HloPredicateIsOp<HloOpcode::kDot, HloOpcode::kScaledDot>(&dot)))
      << dot.ToString();
  VLOG(3) << "Creating dot fusion around dot: " << dot.ToString();
  FusionSearchSpace fusion_search_space(&dot, device_description);
  VLOG(3) << "Found fusion search space: \n"
          << fusion_search_space.entry()->ToString();

  return CreateTileableFusion(fusion_search_space, name);
}

// Extracts into fused computations parts of HLO graph including dot()
// operations that can target the triton GEMM emitter.
class GemmFusionVisitor : public DfsHloRewriteVisitor {
 public:
  explicit GemmFusionVisitor(const se::DeviceDescription& device_description)
      : device_description_(device_description) {}
  // Checks that a dot() should be targeting the triton GEMM emitter;
  // if so - fuses all its compatible inputs and outputs as a new computation
  // and replaces the original dot() with a call to the computation.
  absl::Status HandleDot(HloInstruction* dot) override {
    CHECK_EQ(dot->opcode(), HloOpcode::kDot);

    int64_t gemm_rewrite_size_threshold =
        dot->GetModule()
            ->config()
            .debug_options()
            .xla_gpu_gemm_rewrite_size_threshold();
    ABSL_ASSIGN_OR_RETURN(bool is_matmul_tiny,
                     IsMatrixMultiplicationTooSmallForRewriting(
                         *dot, gemm_rewrite_size_threshold));
    if (is_matmul_tiny && IsDotSupportedByClassicalEmitters(*dot)) {
      return absl::OkStatus();
    }

    if (CodegenDecision is_supported = IsTritonSupportedInstruction(
            *dot, device_description_.gpu_compute_capability());
        !is_supported) {
      VLOG(3) << "Not fusing: " << is_supported.Explain();
      return absl::OkStatus();
    }

    std::string fusion_name = absl::StrCat("gemm_fusion_", dot->name());
    ABSL_ASSIGN_OR_RETURN(
        auto fusion_or_decision,
        CreateDotFusion(*dot, device_description_,
                        absl::StrCat(fusion_name, "_computation")));

    if (std::holds_alternative<FusionDecision>(fusion_or_decision)) {
      const FusionDecision& decision =
          std::get<FusionDecision>(fusion_or_decision);
      VLOG(3) << "Not fusing: " << decision.Explain();
      return absl::OkStatus();
    }

    return InsertGemmFusion(
        dot, std::get<Fusion>(std::move(fusion_or_decision)), fusion_name);
  }

  absl::Status HandleScaledDot(HloInstruction* scaled_dot) override {
    CHECK_EQ(scaled_dot->opcode(), HloOpcode::kScaledDot);
    std::string fusion_name = absl::StrCat("gemm_fusion_", scaled_dot->name());
    ABSL_ASSIGN_OR_RETURN(
        auto fusion_or_decision,
        CreateDotFusion(*scaled_dot, device_description_,
                        absl::StrCat(fusion_name, "_computation")));
    if (std::holds_alternative<FusionDecision>(fusion_or_decision)) {
      VLOG(3) << "Not fusing: "
              << std::get<FusionDecision>(fusion_or_decision).Explain();
      return absl::OkStatus();
    }
    return InsertGemmFusion(scaled_dot,
                            std::get<Fusion>(std::move(fusion_or_decision)),
                            fusion_name);
  }

 private:
  // Wraps `fusion` into a fusion instruction and replaces `fusion.output` in
  // the original computation with it. `dot_like` is the dot-like instruction
  // the fusion was created around.
  absl::Status InsertGemmFusion(HloInstruction* dot_like, Fusion fusion,
                                absl::string_view fusion_name) {
    HloComputation* computation =
        dot_like->GetModule()->AddComputationAndUnifyNamesAndIds(
            std::move(fusion.computation), /*is_entry=*/false);
    HloInstruction* dot_fusion =
        dot_like->parent()->AddInstruction(HloInstruction::CreateFusion(
            computation->root_instruction()->shape(),
            HloInstruction::FusionKind::kCustom, fusion.inputs, computation));
    // Copy the metadata of `dot_like` to the newly created `fusion` op. This
    // is convenient for handling metadata in split-k rewriting subsequently.
    dot_fusion->set_metadata(dot_like->metadata());
    dot_fusion->GetModule()->SetAndUniquifyInstrName(dot_fusion, fusion_name);

    ABSL_ASSIGN_OR_RETURN(auto gpu_config,
                     dot_fusion->backend_config<GpuBackendConfig>());
    FusionBackendConfig& backend_config =
        *gpu_config.mutable_fusion_backend_config();
    backend_config.set_kind(kTritonGemmFusionKind);
    ABSL_RETURN_IF_ERROR(dot_fusion->set_backend_config(gpu_config));

    HloInstruction* replacement = dot_fusion;
    if (fusion.output->shape() != dot_fusion->shape()) {
      replacement = dot_like->parent()->AddInstruction(
          HloInstruction::CreateBitcast(fusion.output->shape(), dot_fusion));
    }

    ABSL_RETURN_IF_ERROR(ReplaceInstruction(fusion.output, replacement));
    XLA_VLOG_LINES(5, computation->ToString(HloPrintOptions::ShortParsable()));
    return absl::OkStatus();
  }

  const se::DeviceDescription& device_description_;
};

absl::StatusOr<bool> RunOnComputation(
    HloComputation* computation,
    const se::DeviceDescription& device_description) {
  GemmFusionVisitor visitor(device_description);
  // Collect the dots up front: fusing an epilogue can remove an unvisited
  // operand (e.g. bitcast(other_dot)), hiding other dots from a DFS traversal.
  std::vector<HloInstruction*> dots;
  for (HloInstruction* instruction : computation->MakeInstructionPostOrder()) {
    if (HloPredicateIsOp<HloOpcode::kDot, HloOpcode::kScaledDot>(instruction)) {
      dots.push_back(instruction);
    }
  }
  for (HloInstruction* dot : dots) {
    ABSL_RETURN_IF_ERROR(dot->Visit(&visitor));
  }
  return visitor.changed();
}

}  // namespace

absl::StatusOr<bool> GemmFusion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  ABSL_RETURN_IF_ERROR(EnsureTritonSupportsComputeCapability(
      device_description_.gpu_compute_capability()));

  bool changed = false;
  for (HloComputation* computation :
       GetFusibleComputations(*module, execution_threads)) {
    ABSL_ASSIGN_OR_RETURN(bool result,
                     RunOnComputation(computation, device_description_));
    changed |= result;
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
