/* Copyright 2026 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_utils.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/literal.h"
#include "xla/primitive_util.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

bool IsCuDnnConvertSupported(PrimitiveType src_type, PrimitiveType dst_type,
                             const se::DeviceDescription& device_info) {
  const se::CudaComputeCapability* cuda_cc =
      device_info.gpu_compute_capability().cuda_compute_capability();
  if (cuda_cc == nullptr) {
    return false;
  }
  // cuDNN only supports BF16 convert fusions starting from Ampere.
  if ((src_type == BF16 || dst_type == BF16) && !cuda_cc->IsAtLeastAmpere()) {
    return false;
  }
  // cuDNN only supports FP8 convert fusions starting from Ada / Hopper.
  if ((primitive_util::IsF8Type(src_type) ||
       primitive_util::IsF8Type(dst_type)) &&
      !cuda_cc->IsAtLeastAda()) {
    return false;
  }
  return true;
}

PrecisionConfig GetPrecisionConfig(const HloInstruction& hlo) {
  if (auto gpu_config = hlo.backend_config<GpuBackendConfig>();
      gpu_config.ok()) {
    const auto& fusion_config = gpu_config->fusion_backend_config();
    if (fusion_config.has_cudnn_fusion_config() &&
        fusion_config.cudnn_fusion_config().has_precision_config()) {
      return fusion_config.cudnn_fusion_config().precision_config();
    }
  }

  if (hlo.opcode() == HloOpcode::kFusion) {
    const HloComputation* comp = hlo.fused_instructions_computation();
    const HloInstruction* hero = hlo_query::GetFirstInstructionWithOpcode(
        *comp, {HloOpcode::kDot, HloOpcode::kConvolution, HloOpcode::kScaledDot,
                HloOpcode::kRaggedDot});
    if (hero != nullptr) {
      return hero->precision_config();
    }
  }

  return PrecisionConfig();
}

bool IsCudnnAmaxReduce(const HloInstruction& hlo) {
  if (hlo.opcode() != HloOpcode::kReduce || hlo.operand_count() != 2 ||
      !ShapeUtil::IsScalar(hlo.shape()) || hlo.shape().element_type() != F32) {
    return false;
  }
  const HloInstruction* input = hlo.operand(0);
  while (input->opcode() == HloOpcode::kBitcast) {
    input = input->operand(0);
  }
  const HloInstruction* init = hlo.operand(1);
  if (input->opcode() != HloOpcode::kAbs ||
      init->opcode() != HloOpcode::kConstant ||
      !(init->literal().IsAll(0) ||
        init->literal().IsAllFloat(-std::numeric_limits<float>::infinity()))) {
    return false;
  }
  const HloInstruction* root = hlo.to_apply()->root_instruction();
  return root->opcode() == HloOpcode::kMaximum &&
         root->operand(0)->opcode() == HloOpcode::kParameter &&
         root->operand(1)->opcode() == HloOpcode::kParameter &&
         root->operand(0) != root->operand(1);
}

namespace {

// Returns true if `hlo` is a broadcast supported by cuDNN epilogue fusion.
// cuDNN runtime kernels can misindex non-channel 1D broadcasts in 2D conv
// epilogues, so 1D broadcasts are restricted to `output_feature_dim`.
bool IsSupportedBroadcast(const HloInstruction& hlo,
                          int64_t output_feature_dim) {
  return ShapeUtil::IsScalar(hlo.operand(0)->shape()) ||
         (hlo.operand(0)->shape().dimensions().size() == 1 &&
          hlo.dimensions(0) == output_feature_dim);
}

bool IsEpilogueOpSupportedByCuDNN(const HloInstruction& hlo,
                                  bool can_fuse_reduce, bool is_nchw,
                                  int64_t output_feature_dim,
                                  const se::DeviceDescription& device_info) {
  if (is_nchw) {
    return false;
  }

  // cuDNN only supports epilogues on Ampere and above.
  const se::CudaComputeCapability* cuda_cc =
      device_info.gpu_compute_capability().cuda_compute_capability();
  if (cuda_cc != nullptr && !cuda_cc->IsAtLeastAmpere()) {
    return false;
  }

  const HloOpcode opcode = hlo.opcode();
  // Do not fuse chained converts (a convert whose operand is already a
  // convert). Note: Fusing chained converts could steal a convert from an
  // convolution requiring it to compile.
  if (opcode == HloOpcode::kConvert &&
      hlo.operand(0)->opcode() == HloOpcode::kConvert) {
    return false;
  }
  if (opcode == HloOpcode::kConvert) {
    PrimitiveType src_type = hlo.operand(0)->shape().element_type();
    PrimitiveType dst_type = hlo.shape().element_type();
    return IsCuDnnConvertSupported(src_type, dst_type, device_info);
  }
  switch (opcode) {
    case HloOpcode::kAbs:
    case HloOpcode::kAdd:
    case HloOpcode::kCeil:
    case HloOpcode::kCompare:
    case HloOpcode::kCos:
    case HloOpcode::kDivide:
    case HloOpcode::kExp:
    case HloOpcode::kExpm1:
    case HloOpcode::kFloor:
    case HloOpcode::kLog:
    case HloOpcode::kMaximum:
    case HloOpcode::kMinimum:
    case HloOpcode::kMultiply:
    case HloOpcode::kNegate:
    case HloOpcode::kPower:
    case HloOpcode::kRsqrt:
    case HloOpcode::kSin:
    case HloOpcode::kSqrt:
    case HloOpcode::kSubtract:
    case HloOpcode::kTan:
    case HloOpcode::kTanh:
    case HloOpcode::kClamp:
      return true;
    // hlo normalization adds bitcast to group reduction dimensions, only
    // fuse such bitcast
    case HloOpcode::kBitcast:
      return hlo.user_count() == 1 &&
             hlo.users()[0]->opcode() == HloOpcode::kReduce &&
             IsEpilogueOpSupportedByCuDNN(*hlo.users()[0], can_fuse_reduce,
                                          is_nchw, output_feature_dim,
                                          device_info);
    case HloOpcode::kBroadcast:
      return IsSupportedBroadcast(hlo, output_feature_dim);
    case HloOpcode::kConstant:
      return ShapeUtil::IsScalar(hlo.shape());
    // The fusion compiler emits every reduce as a cuDNN AMAX reduction.
    case HloOpcode::kReduce:
      return can_fuse_reduce && IsCudnnAmaxReduce(hlo);
    default:
      return false;
  }
}

namespace {

bool IsCheapToDuplicate(const HloInstruction* hlo, int64_t output_feature_dim) {
  if (hlo->opcode() == HloOpcode::kConstant) {
    return ShapeUtil::IsScalar(hlo->shape());
  }
  if (hlo->opcode() == HloOpcode::kBroadcast) {
    return IsSupportedBroadcast(*hlo, output_feature_dim);
  }
  if (hlo->opcode() == HloOpcode::kConvert) {
    return ShapeUtil::IsScalar(hlo->shape()) ||
           hlo->shape().dimensions().size() == 1;
  }
  return false;
}

}  // namespace

HloInstruction* FuseTowardOperand(
    HloInstruction* hlo, HloComputation::Builder& builder,
    std::vector<HloInstruction*>& fusion_params,
    absl::flat_hash_map<HloInstruction*, HloInstruction*>& fused_hlo_map,
    const se::DeviceDescription& device_info, bool is_nchw,
    int64_t output_feature_dim) {
  if (auto it = fused_hlo_map.find(hlo); it != fused_hlo_map.end()) {
    return it->second;
  }
  HloInstruction* fused_hlo;
  if (IsEpilogueOpSupportedByCuDNN(*hlo, /*can_fuse_reduce=*/false, is_nchw,
                                   output_feature_dim, device_info) &&
      (hlo->user_count() == 1 || IsCheapToDuplicate(hlo, output_feature_dim))) {
    HloInstruction::InstructionVector new_operands;
    for (int i = 0; i < hlo->operand_count(); ++i) {
      HloInstruction* operand = hlo->mutable_operand(i);
      new_operands.push_back(FuseTowardOperand(operand, builder, fusion_params,
                                               fused_hlo_map, device_info,
                                               is_nchw, output_feature_dim));
    }
    fused_hlo = builder.AddInstruction(
        hlo->CloneWithNewOperands(hlo->shape(), new_operands));
  } else {
    fusion_params.push_back(hlo);
    fused_hlo = builder.AddInstruction(HloInstruction::CreateParameter(
        fusion_params.size() - 1, hlo->shape(), hlo->name()));
  }
  CHECK(fused_hlo_map.insert({hlo, fused_hlo}).second);
  return fused_hlo;
}

bool ShouldKeepFusingUsers(HloInstruction* hlo, bool& can_fuse_reduce,
                           bool is_nchw, int64_t output_feature_dim,
                           const se::DeviceDescription& device_info) {
  if (hlo->user_count() == 0 || hlo->opcode() == HloOpcode::kReduce) {
    return false;
  }
  bool cached_can_fuse_reduce = can_fuse_reduce;
  for (HloInstruction* user : hlo->users()) {
    if (!IsEpilogueOpSupportedByCuDNN(*user, can_fuse_reduce, is_nchw,
                                      output_feature_dim, device_info)) {
      can_fuse_reduce = cached_can_fuse_reduce;
      return false;
    }
    can_fuse_reduce = can_fuse_reduce && user->opcode() != HloOpcode::kReduce;
  }
  return true;
}

}  // namespace

FusionState::Snapshot FusionState::TakeSnapshot() const {
  return {static_cast<int>(fusible_users.size()),
          static_cast<int>(fusion_outputs.size()), can_fuse_reduce};
}

void FusionState::RestoreSnapshot(const Snapshot& snapshot) {
  fusible_users.resize(snapshot.fusible_users_size);
  fusion_outputs.resize(snapshot.fusion_outputs_size);
  can_fuse_reduce = snapshot.can_fuse_reduce;
}

void FuseTowardUsers(
    HloComputation::Builder& builder,
    std::vector<HloInstruction*>& fusion_params,
    std::vector<HloInstruction*>& fusible_users,
    absl::flat_hash_map<HloInstruction*, HloInstruction*>& fused_hlo_map,
    const se::DeviceDescription& device_info, bool is_nchw,
    int64_t output_feature_dim) {
  for (auto user : fusible_users) {
    HloInstruction::InstructionVector new_operands;
    for (int i = 0; i < user->operand_count(); ++i) {
      HloInstruction* operand = user->mutable_operand(i);
      HloInstruction* fused_operand =
          FuseTowardOperand(operand, builder, fusion_params, fused_hlo_map,
                            device_info, is_nchw, output_feature_dim);
      new_operands.push_back(fused_operand);
    }
    HloInstruction* fused_user = builder.AddInstruction(
        user->CloneWithNewOperands(user->shape(), new_operands));
    CHECK(fused_hlo_map.insert({user, fused_user}).second);
  }
}

bool GrowFusionDFS(HloInstruction* hlo, HloReachabilityMap* reachability,
                   FusionState& state,
                   absl::flat_hash_map<HloInstruction*, bool>& fusible_cache,
                   const se::DeviceDescription& device_info, bool is_nchw,
                   int64_t output_feature_dim,
                   absl::FunctionRef<bool(const std::vector<HloInstruction*>&)>
                       is_outputs_valid) {
  if (fusible_cache.contains(hlo)) {
    return fusible_cache[hlo];
  }

  const auto snapshot = state.TakeSnapshot();

  bool is_endpoint = !ShouldKeepFusingUsers(hlo, state.can_fuse_reduce, is_nchw,
                                            output_feature_dim, device_info);
  bool is_subgraph_valid = true;
  if (!is_endpoint) {
    for (HloInstruction* user : hlo->users()) {
      if (!GrowFusionDFS(user, reachability, state, fusible_cache, device_info,
                         is_nchw, output_feature_dim, is_outputs_valid)) {
        is_subgraph_valid = false;
        is_endpoint = true;
        break;
      }
    }
  }

  if (!is_subgraph_valid) {
    state.RestoreSnapshot(snapshot);
  }

  if (is_endpoint) {
    state.fusion_outputs.push_back(hlo);
  }

  bool is_valid = is_outputs_valid(state.fusion_outputs);
  if (is_valid && is_endpoint) {
    is_valid =
        std::none_of(state.fusible_users.begin(), state.fusible_users.end(),
                     [&reachability, hlo](HloInstruction* user) {
                       return reachability->IsReachable(hlo, user);
                     });
  }
  if (is_valid) {
    is_valid = std::none_of(state.fusion_outputs.begin(),
                            state.fusion_outputs.end() - (is_endpoint ? 1 : 0),
                            [&reachability, hlo](HloInstruction* output) {
                              return reachability->IsReachable(output, hlo);
                            });
  }

  if (is_valid) {
    state.fusible_users.push_back(hlo);
  }
  return fusible_cache[hlo] = is_valid;
}

bool IsWorkspaceAllocationRoot(const HloInstruction& root) {
  return root.IsRoot() && root.opcode() == HloOpcode::kTuple &&
         root.operand(root.operand_count() - 1)
             ->IsCustomCall(kWorkspaceAllocationCustomCallTarget) &&
         root.operand(root.operand_count() - 1)->operand_count() == 0;
}

}  // namespace gpu
}  // namespace xla
