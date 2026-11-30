/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/cpu/transforms/fusion_wrapper.h"

#include "absl/log/log.h"
#include "xla/backends/cpu/codegen/target_machine_features.h"
#include "xla/backends/cpu/codegen/tiled/tiled_fusion_emitter.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/service/algorithm_util.h"
#include "xla/service/cpu/cpu_options.h"
#include "xla/service/cpu/dot_op_emitter.h"
#include "xla/service/cpu/ir_emission_utils.h"
#include "xla/service/decision.h"
#include "xla/service/hlo_module_config.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace cpu {
namespace {

// Wraps dots that would otherwise be lowered to a naive LLVM IR loop nest
// (`DotImplementationStrategy::kNaiveLlvmIr`) for the loop emitter, or to a
// tiled LLVM IR GEMV/GEMM (`DotImplementationStrategy::kTiledLlvmIrGemv` or
// `DotImplementationStrategy::kTiledLlvmIrGemm`) for the tiled emitter when
// supported.
Decision ShouldWrapDot(const HloInstruction& dot,
                       const TargetMachineFeatures* target_machine_features) {
  if (target_machine_features == nullptr) {
    return Decision::Forbid("target machine features are not available");
  }
  if (dot.operand(0)->shape().element_type() != dot.shape().element_type() ||
      dot.operand(1)->shape().element_type() != dot.shape().element_type()) {
    return Decision::Forbid(
        "mixed-precision dots are not supported by the wrapped dot emitters");
  }

  // `GetDotImplementationStrategy` relies on the canonical form established by
  // `DotDecomposer`. Leave anything else to `ThunkEmitter`, which reports it.
  const DotDimensionNumbers& dnums = dot.dot_dimension_numbers();
  if (dnums.lhs_contracting_dimensions_size() != 1 ||
      dnums.rhs_contracting_dimensions_size() != 1) {
    return Decision::Forbid("dot does not have one contracting dimension");
  }
  const HloModuleConfig& config = dot.GetModule() != nullptr
                                      ? dot.GetModule()->config()
                                      : HloModuleConfig();
  DotImplementationStrategy strategy = GetDotImplementationStrategy(
      config, dot, *target_machine_features, /*allow_runtime_calls=*/true);
  switch (strategy) {
    case DotImplementationStrategy::kNaiveLlvmIr:
      if (!algorithm_util::IsSupportedByElementalDotEmitter(
              dot.precision_config().algorithm())) {
        return Decision::Forbid(
            "dot algorithm is not supported by the elemental dot emitter");
      }
      return Decision::Allow();
    case DotImplementationStrategy::kTiledLlvmIrGemv:
    case DotImplementationStrategy::kTiledLlvmIrGemm:
      if (!options::EnableTiledEmitter(config)) {
        return Decision::Forbid("tiled emitter is disabled");
      }
      if (!IsSupportedTiledDot(dot)) {
        return Decision::Forbid(
            "tiled dot is not supported by the tiled emitter");
      }
      return Decision::Allow();
    default:
      return Decision::Forbid(
          "dot is not lowered to a naive loop nest or tiled GEMV/GEMM");
  }
}

}  // namespace

bool FusionWrapper::MustWrapInstruction(const HloInstruction& instruction) {
  const HloOpcode opcode = instruction.opcode();
  switch (opcode) {
    case HloOpcode::kScatter:
      return true;
    case HloOpcode::kAbs:
    case HloOpcode::kAcos:
    case HloOpcode::kAcosh:
    case HloOpcode::kAdd:
    case HloOpcode::kAnd:
    case HloOpcode::kAsin:
    case HloOpcode::kAsinh:
    case HloOpcode::kAtan2:
    case HloOpcode::kAtanh:
    case HloOpcode::kBitcastConvert:
    case HloOpcode::kBroadcast:
    case HloOpcode::kCbrt:
    case HloOpcode::kCeil:
    case HloOpcode::kClamp:
    case HloOpcode::kClz:
    case HloOpcode::kCompare:
    case HloOpcode::kComplex:
    case HloOpcode::kConcatenate:
    case HloOpcode::kConvert:
    case HloOpcode::kCos:
    case HloOpcode::kCosh:
    case HloOpcode::kDivide:
    case HloOpcode::kDynamicSlice:
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kTranspose:
    case HloOpcode::kErf:
    case HloOpcode::kExp:
    case HloOpcode::kExp2:
    case HloOpcode::kExpm1:
    case HloOpcode::kFloor:
    case HloOpcode::kFma:
    case HloOpcode::kGather:
    case HloOpcode::kImag:
    case HloOpcode::kIota:
    case HloOpcode::kIsFinite:
    case HloOpcode::kLog:
    case HloOpcode::kLog2:
    case HloOpcode::kLog1p:
    case HloOpcode::kMap:
    case HloOpcode::kMaximum:
    case HloOpcode::kMinimum:
    case HloOpcode::kMulhi:
    case HloOpcode::kMultiply:
    case HloOpcode::kNegate:
    case HloOpcode::kNot:
    case HloOpcode::kOr:
    case HloOpcode::kPad:
    case HloOpcode::kPopulationCount:
    case HloOpcode::kPower:
    case HloOpcode::kReal:
    case HloOpcode::kReduce:
    case HloOpcode::kReducePrecision:
    case HloOpcode::kReduceWindow:
    case HloOpcode::kRemainder:
    case HloOpcode::kReshape:
    case HloOpcode::kReverse:
    case HloOpcode::kRoundNearestAfz:
    case HloOpcode::kRoundNearestEven:
    case HloOpcode::kRsqrt:
    case HloOpcode::kSelect:
    case HloOpcode::kShiftLeft:
    case HloOpcode::kShiftRightArithmetic:
    case HloOpcode::kShiftRightLogical:
    case HloOpcode::kSign:
    case HloOpcode::kSin:
    case HloOpcode::kSinh:
    case HloOpcode::kSlice:
    case HloOpcode::kSqrt:
    case HloOpcode::kSubtract:
    case HloOpcode::kTan:
    case HloOpcode::kTanh:
    case HloOpcode::kXor:
      return true;
    case HloOpcode::kCopy:
      // If it is a simple copy with no change in layout then it is more
      // efficient to use the default copy thunk which will just be a simple
      // large memcpy.
      if (instruction.shape() == instruction.operand(0)->shape()) {
        return false;
      }
      return IsSupportedTilingType(instruction.shape().element_type()) ||
             primitive_util::IsSubByteNonPredType(
                 instruction.shape().element_type());
    case HloOpcode::kConvolution:
      return target_machine_features_ != nullptr &&
             !CanUseEigenConvolution(instruction, *target_machine_features_);
    case HloOpcode::kDot: {
      Decision decision = ShouldWrapDot(instruction, target_machine_features_);
      VLOG(3) << "Wrapping " << instruction.name() << ": "
              << decision.Explain();
      return decision.IsAllowed();
    }
    default:
      return false;
  }
}

}  // namespace cpu
}  // namespace xla
