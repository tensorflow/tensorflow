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

#include "xla/backends/gpu/hlo/transforms/hlo_scheduling/gpu_latency_hiding_scheduler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_domain.h"
#include "xla/backends/gpu/hlo/transforms/collectives/collective_ops_utils.h"
#include "xla/backends/gpu/hlo/transforms/dynamic_slice_copy.h"
#include "xla/backends/gpu/libraries/cublas/cublas_support_utils.h"
#include "xla/backends/gpu/libraries/cudnn/cudnn_support_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/hlo_scheduling/latency_estimator.h"
#include "xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/runtime/device_id.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/side_effect_util.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

namespace {

// A threshold for which we consider AR to be costly perf-wise.
static constexpr int64_t kCostlyAllReduceThreshold = 30 * 1024 * 1024;

// Multiplier which we apply to expand the base cost for the costly AR.
static constexpr int64_t kCostlyAllReduceMultiplier = 4;

// Multipliers for p2p collectives.
static constexpr int64_t kCostlyP2PSendMultiplier = 1024;
static constexpr int64_t kCostlyP2PCollectivePermuteMultiplier = 14;
static constexpr int64_t kCostlyP2PRecvMultiplier = 6;

// Number of P2P collectives that can be in flight at the same time. Note that
// this does not mean that these collectives run in parallel but synchronisation
// may not happen after each one of them.
static constexpr int64_t kNumAsyncCollectivesP2P = 4;

// Number of async memcpy operations that can be in flight at the same time.
static constexpr int64_t kNumAsyncMemcpy = std::numeric_limits<int>::max();

// Classifies `hlo` instruction as noop or not.
bool IsNopInstruction(const HloInstruction& hlo) {
  switch (hlo.opcode()) {
    case HloOpcode::kGetTupleElement:
    case HloOpcode::kBitcast:
    case HloOpcode::kConstant:
    case HloOpcode::kParameter:
    case HloOpcode::kTuple:
    case HloOpcode::kPartitionId:
    case HloOpcode::kReplicaId:
    case HloOpcode::kOptimizationBarrier:
      return true;
    case HloOpcode::kCustomCall:
      // Only reserves a buffer; launches nothing.
      return hlo.IsCustomCall("AllocateBuffer");
    default:
      return hlo.IsEffectiveBitcast();
  }
}

bool IsAsyncComputeStartOp(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kAsyncStart &&
         !hlo_query::IsCollectiveCommunicationOp(hlo.async_wrapped_opcode()) &&
         !IsCollectiveFusion(hlo) &&
         hlo.async_execution_thread() != hlo.parent()->execution_thread();
}

bool IsAsyncComputeDoneOp(const HloInstruction& hlo) {
  return hlo.opcode() == HloOpcode::kAsyncDone &&
         !hlo_query::IsCollectiveCommunicationOp(hlo.async_wrapped_opcode()) &&
         !IsCollectiveFusion(hlo) &&
         hlo.async_execution_thread() != hlo.parent()->execution_thread();
}

// Returns the pipeline stream for a P2P instruction recorded in a frontend
// attribute.
int64_t GetPipelineStream(const HloInstruction& start) {
  if (start.get_frontend_attribute(kSendRecvPipelineAttr) == "1") {
    return 1;
  }
  return 0;
}

// Returns the resource type and resource usage for a P2P instruction.
std::pair<GpuResourceType, ResourceUsageType> GetP2PResourceAndUsage(
    const HloInstruction& instr, const CanonicalAsyncOp& op) {
  ResourceUsageType usage = op.outer == HloOpcode::kAsyncStart
                                ? ResourceUsageType::kResourceRelease
                                : ResourceUsageType::kResourceOccupy;
  int64_t pipeline = GetPipelineStream(instr);
  HloOpcode opcode = op.inner;
  GpuResourceType resource;
  if (pipeline == 0) {
    resource = opcode == HloOpcode::kSend
                   ? GpuResourceType::kGpuAsyncStreamSend0
                   : GpuResourceType::kGpuAsyncStreamRecv0;
  } else {
    resource = opcode == HloOpcode::kSend
                   ? GpuResourceType::kGpuAsyncStreamSend1
                   : GpuResourceType::kGpuAsyncStreamRecv1;
  }

  return {resource, usage};
}

bool ShapeHasHostMemorySpace(const Shape& shape) {
  return shape.IsArray() && shape.has_layout() &&
         shape.layout().memory_space() ==
             static_cast<int64_t>(stream_executor::MemorySpace::kHost);
}

bool IsSlicingMemcpy(const HloInstruction& hlo) {
  if (hlo.opcode() == HloOpcode::kFusion) {
    return ShapeHasHostMemorySpace(hlo.shape()) ||
           ShapeHasHostMemorySpace(hlo.operand(0)->shape()) ||
           IsDynamicSliceCopyFusion(&hlo);
  }
  return false;
}

bool IsMemcpyAsyncStartOp(const HloInstruction& hlo) {
  if (hlo.opcode() == HloOpcode::kCopyStart) {
    return true;
  }
  if (hlo.opcode() != HloOpcode::kAsyncStart) {
    return false;
  }
  return IsSlicingMemcpy(*hlo.async_wrapped_instruction());
}

bool IsMemcpyAsyncDoneOp(const HloInstruction& hlo) {
  if (hlo.opcode() == HloOpcode::kCopyDone) {
    return true;
  }
  if (hlo.opcode() != HloOpcode::kAsyncDone) {
    return false;
  }
  return IsSlicingMemcpy(*hlo.async_wrapped_instruction());
}

bool IsDynamicSliceCopyFusionAsyncOp(const HloInstruction& hlo) {
  return HloPredicateIsOp<HloOpcode::kAsyncStart, HloOpcode::kAsyncDone>(
             &hlo) &&
         IsDynamicSliceCopyFusion(hlo.async_wrapped_instruction());
}

bool IsCollectivesGroupAsyncStartOp(const HloInstruction& hlo) {
  return HloPredicateIsOp<HloOpcode::kAsyncStart>(&hlo) &&
         hlo.has_frontend_attribute(kCollectiveGroupMarkerAttr);
}

bool IsCollectivesGroupAsyncDoneOp(const HloInstruction& hlo) {
  return HloPredicateIsOp<HloOpcode::kAsyncDone>(&hlo) &&
         IsCollectivesGroupAsyncStartOp(*hlo.operand(0));
}

bool IsCollectivesGroupAsyncOp(const HloInstruction& hlo) {
  return IsCollectivesGroupAsyncStartOp(hlo) ||
         IsCollectivesGroupAsyncDoneOp(hlo);
}

using ParticipatingDeviceGroups = std::vector<std::vector<GlobalDeviceId>>;

// Returns the groups of global devices used by an async collective start.
absl::StatusOr<ParticipatingDeviceGroups>
GetParticipatingDevicesGroupsForAsyncStart(
    const HloInstruction& start, const DeviceAssignment& device_assignment) {
  const HloInstruction* collective = &start;
  if (HloPredicateIsOp<HloOpcode::kAsyncStart>(collective)) {
    collective = collective->async_wrapped_instruction();
  }
  return GetParticipatingDevicesGroups(*collective, device_assignment);
}

// Returns the participating device groups from every collective in a
// collective group.
absl::StatusOr<ParticipatingDeviceGroups> GetParticipatingDevicesGroups(
    const HloComputation& computation,
    const DeviceAssignment& device_assignment) {
  ParticipatingDeviceGroups groups;
  for (const HloInstruction* instruction : computation.instructions()) {
    if (!hlo_query::IsCollectiveCommunicationOp(instruction->opcode()) &&
        !hlo_query::IsAsyncCollectiveStartOp(instruction,
                                             /*include_send_recv=*/true)) {
      continue;
    }
    ABSL_ASSIGN_OR_RETURN(ParticipatingDeviceGroups instruction_groups,
                     GetParticipatingDevicesGroupsForAsyncStart(
                         *instruction, device_assignment));
    for (std::vector<GlobalDeviceId>& group : instruction_groups) {
      groups.push_back(std::move(group));
    }
  }
  return groups;
}

// Returns the maximum number of devices shared by any pair of groups.
size_t CountOverlappingDevices(
    absl::Span<const std::vector<GlobalDeviceId>> groups,
    absl::Span<const std::vector<GlobalDeviceId>> other_groups) {
  // Scratch flat hash set to avoid allocation inside a loop.
  absl::flat_hash_set<GlobalDeviceId> devices;
  auto is_in_devices = [&](GlobalDeviceId device) {
    return devices.contains(device);
  };

  size_t overlapping_count = 0;
  for (const std::vector<GlobalDeviceId>& group : groups) {
    devices.clear();
    devices.insert(group.begin(), group.end());

    for (const std::vector<GlobalDeviceId>& other_group : other_groups) {
      size_t group_overlap = absl::c_count_if(other_group, is_in_devices);
      overlapping_count = std::max(overlapping_count, group_overlap);
    }
  }
  return overlapping_count;
}

bool IsGpuCollectiveStart(const HloInstruction& hlo) {
  return hlo_query::IsAsyncCollectiveStartOp(&hlo,
                                             /*include_send_recv=*/true) ||
         IsCollectivesGroupAsyncStartOp(hlo) ||
         (hlo.opcode() == HloOpcode::kAsyncStart && IsCollectiveFusion(hlo));
}

bool IsGpuCollectiveDone(const HloInstruction& hlo) {
  return hlo_query::IsAsyncCollectiveDoneOp(&hlo,
                                            /*include_send_recv=*/true) ||
         IsCollectivesGroupAsyncDoneOp(hlo) ||
         (hlo.opcode() == HloOpcode::kAsyncDone && IsCollectiveFusion(hlo));
}

bool IsGpuAsyncCollectiveOp(const HloInstruction& hlo) {
  return (IsGpuCollectiveStart(hlo) && !IsGPUSyncCollective(hlo)) ||
         (IsGpuCollectiveDone(hlo) && !IsGPUSyncCollective(*hlo.operand(0)));
}

// Marks async start operations to be scheduled as early as possible.
// It allows maximum overlap of operations while respecting dependencies.
// Besides async collectives, copy-start and dynamic-slice copy fusions are
// async memcpy operations.
bool IsGpuAsyncStart(const HloInstruction& hlo) {
  if (IsGpuCollectiveStart(hlo)) {
    return !IsGPUSyncCollective(hlo);
  }
  return IsAsyncComputeStartOp(hlo) || IsMemcpyAsyncStartOp(hlo);
}

// Marks async done operations to be scheduled as late as possible.
bool IsGpuAsyncDone(const HloInstruction& hlo) {
  if (IsGpuCollectiveDone(hlo)) {
    return !IsGPUSyncCollective(*hlo.operand(0));
  }
  return IsAsyncComputeDoneOp(hlo) || IsMemcpyAsyncDoneOp(hlo);
}

bool IsAsyncPair(const HloInstruction& from, const HloInstruction& target) {
  return IsGpuAsyncStart(from) && IsGpuAsyncDone(target);
}

std::optional<bool> IsMemoryBoundFromCostModel(const HloInstruction& hlo) {
  if (!hlo.has_backend_config()) {
    return std::nullopt;
  }
  auto gpu_config = hlo.backend_config<GpuBackendConfig>();
  if (!gpu_config.ok()) {
    return std::nullopt;
  }
  for (const ReificationCost& cost : gpu_config->reification_cost()) {
    const double compute_time = cost.compute_time_us();
    const double memory_access_time = cost.memory_access_time_us();
    if (!std::isfinite(compute_time) || !std::isfinite(memory_access_time) ||
        compute_time < 0.0 || memory_access_time < 0.0 ||
        (compute_time == 0.0 && memory_access_time == 0.0)) {
      continue;
    }
    return memory_access_time > compute_time;
  }
  return std::nullopt;
}

// Classifies kernels that are dominated by HBM bandwidth rather than compute.
// Overlapping an async D2D memcpy with such a kernel provides little latency
// hiding because both contend for memory bandwidth.
bool IsMemoryBoundKernel(const HloInstruction& hlo) {
  if (std::optional<bool> memory_bound = IsMemoryBoundFromCostModel(hlo)) {
    return *memory_bound;
  }

  // These instructions are scheduling structure rather than synchronous GPU
  // kernels. Preserve them as valuable when no analytical model is available.
  if (IsNopInstruction(hlo) || IsGpuAsyncStart(hlo) || IsGpuAsyncDone(hlo)) {
    return false;
  }
  switch (hlo.opcode()) {
    case HloOpcode::kWhile:
    case HloOpcode::kConditional:
    case HloOpcode::kCall:
      return false;
    case HloOpcode::kFusion:
      return !IsCudnnFusion(hlo) &&
             !hlo_query::ContainsInstrWithOpcode(
                 hlo.fused_instructions_computation(),
                 {HloOpcode::kDot, HloOpcode::kConvolution,
                  HloOpcode::kScaledDot, HloOpcode::kRaggedDot});
    case HloOpcode::kDot:
    case HloOpcode::kConvolution:
    case HloOpcode::kScaledDot:
    case HloOpcode::kRaggedDot:
      return false;
    case HloOpcode::kCustomCall:
      return !IsCublasGemm(hlo) && !IsCustomCallToDnnConvolution(hlo);
    default:
      return true;
  }
}

// Returns true if `instr` carries an explicit scheduling constraint (a
// scheduling group, `force_earliest_schedule`, a non-default stream queue, or
// host placement) that heuristic placement rules must respect.
bool HasExplicitPlacementConstraint(const HloInstruction& instr) {
  if (instr.has_frontend_attribute(kXlaSchedulingGroupIdAttr)) {
    return true;
  }
  if (instr.has_backend_config()) {
    absl::StatusOr<GpuBackendConfig> gpu_config =
        instr.backend_config<GpuBackendConfig>();
    if (!gpu_config.ok() || gpu_config->force_earliest_schedule() ||
        gpu_config->operation_queue_id() != 0 ||
        gpu_config->device_type() == DEVICE_TYPE_HOST) {
      return true;
    }
  }
  return false;
}

// Returns true if `instr` (after peeling non-materializing view ops) is a
// constant or an array-shaped read-only parameter buffer that stays live across
// the computation and cannot be overwritten in-place.
bool IsReadOnlyParameterOrConstant(const HloInstruction& instr,
                                   const HloModule& module) {
  if (!instr.shape().IsArray()) {
    return false;
  }
  const HloInstruction* curr = &instr;
  while (HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kReshape>(curr)) {
    curr = curr->operand(0);
  }
  if (curr->IsConstant()) {
    return true;
  }
  ShapeIndex param_index;
  while (curr->opcode() == HloOpcode::kGetTupleElement) {
    param_index.push_front(curr->tuple_index());
    curr = curr->operand(0);
  }
  if (curr->opcode() != HloOpcode::kParameter) {
    return false;
  }
  if (curr->parent() == module.entry_computation()) {
    return !module.input_output_alias_config().ParameterHasAlias(
               curr->parameter_number(), param_index) &&
           !module.buffer_donor_config().ParameterIsBufferDonor(
               curr->parameter_number(), param_index);
  }
  // A loop-invariant element of a while-body parameter tuple is returned
  // unchanged in the root tuple, so it stays live across the whole iteration
  // and cannot be overwritten in-place.
  if (param_index.size() != 1 || curr->parameter_number() != 0) {
    return false;
  }
  const HloComputation* comp = curr->parent();
  const std::optional<HloInstruction*> while_caller =
      comp->GetUniqueCaller(HloOpcode::kWhile);
  const HloInstruction* root = comp->root_instruction();
  if (!while_caller.has_value() || (*while_caller)->while_body() != comp ||
      root->opcode() != HloOpcode::kTuple) {
    return false;
  }
  const int64_t index = param_index[0];
  if (index < 0 || index >= root->operand_count()) {
    return false;
  }
  const HloInstruction* out = root->operand(index);
  return out->opcode() == HloOpcode::kGetTupleElement &&
         out->operand(0) == curr && out->tuple_index() == index;
}

// Returns true if `instr` is a memory-bound loop/input fusion without explicit
// placement constraints whose operands are all read-only parameters/constants
// (including zero-operand constant fills).
bool IsIndependentMemoryBoundParamFusion(const HloInstruction& instr,
                                         const HloModule& module) {
  if ((!instr.IsLoopFusion() && !instr.IsInputFusion()) ||
      instr.HasSideEffect() || !IsMemoryBoundKernel(instr) ||
      HasExplicitPlacementConstraint(instr)) {
    return false;
  }
  return absl::c_all_of(
      instr.operands(), [&module](const HloInstruction* operand) {
        return IsReadOnlyParameterOrConstant(*operand, module);
      });
}

}  // namespace

HloCostAnalysis::ShapeSizeFunction ShapeSizeBytesFunction(
    int64_t pointer_size, std::optional<int64_t> memory_space) {
  return [pointer_size, memory_space](const Shape& shape) -> int64_t {
    // Filter by memory space if specified
    if (memory_space.has_value() && shape.has_layout() &&
        shape.layout().memory_space() != memory_space.value()) {
      return 0;
    }
    int64_t size = ShapeUtil::ByteSizeOf(shape, pointer_size);
    if (shape.IsTuple() || shape.is_static()) {
      return size;
    }
    // Each dynamic dimension size is represented as a S32.
    int64_t metadata_size = sizeof(int32_t) * shape.dimensions().size();
    return size + metadata_size;
  };
}

CanonicalAsyncOp GpuGetCanonicalAsyncOp(const HloInstruction& hlo) {
  switch (hlo.opcode()) {
    case HloOpcode::kSend:
      return {HloOpcode::kAsyncStart, HloOpcode::kSend};
    case HloOpcode::kSendDone:
      return {HloOpcode::kAsyncDone, HloOpcode::kSend};
    case HloOpcode::kRecv:
      return {HloOpcode::kAsyncStart, HloOpcode::kRecv};
    case HloOpcode::kRecvDone:
      return {HloOpcode::kAsyncDone, HloOpcode::kRecv};
    default:
      return DefaultGetCanonicalAsyncOp(hlo);
  }
}

bool GpuScheduleCrossesOverlapLimit(
    const DefaultSchedulerCore::SchedulingState& sched_state,
    const HloGraphNode* node, const DeviceAssignment& device_assignment) {
  for (const auto& [resource, limit] : sched_state.max_concurrent_resource) {
    // No resources in flight of this kind. Continue.
    auto it = sched_state.resource_occupiers_in_flight.find(resource);
    if (it == sched_state.resource_occupiers_in_flight.end() ||
        it->second.empty()) {
      continue;
    }
    // Number of instances of 'resource' needed if this instruction was
    // to be scheduled.
    const int64_t num_resources_needed =
        sched_state.async_tracker->GetNumResourcesPerInstruction(
            resource, node->GetInstr());

    if (limit < num_resources_needed) {
      return true;
    }
  }

  if (node->GetResources().empty()) {
    return false;
  }

  int64_t default_collective_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamCollectives);
  int64_t scale_up_collective_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamScaleUpCollectives);
  auto has_occupiers = [&](int64_t resource) {
    auto it = sched_state.resource_occupiers_in_flight.find(resource);
    return it != sched_state.resource_occupiers_in_flight.end() &&
           !it->second.empty();
  };

  int64_t candidate_resource = node->GetResources().at(0).first;
  bool is_collective_resource =
      candidate_resource == default_collective_resource ||
      candidate_resource == scale_up_collective_resource;

  // Device-overlap constraints apply across both collective resources.
  if (!is_collective_resource ||
      (!has_occupiers(default_collective_resource) &&
       !has_occupiers(scale_up_collective_resource))) {
    return false;
  }

  // Custom collectives are opaque; only async-done candidates expose a
  // corresponding start whose participating device groups can be checked.
  const HloInstruction& curr_hlo = node->GetInstr();
  if (IsCustomCollectiveOp(&curr_hlo) ||
      !sched_state.async_tracker->IsSupportedAsyncDone(curr_hlo)) {
    return false;
  }

  // A collective group contributes the participating device groups of all
  // collectives in its wrapped computation.
  const HloInstruction* curr_start = FindStart(&curr_hlo);
  if (curr_start == nullptr ||
      !sched_state.async_tracker->IsSupportedAsyncStart(*curr_start)) {
    // If we are not able to resolve curr_hlo's corresponding async-start,
    // conservatively indicate that the schedule is invalid.
    return true;
  }
  auto curr_groups =
      IsCollectivesGroupAsyncStartOp(*curr_start)
          ? GetParticipatingDevicesGroups(
                *curr_start->async_wrapped_computation(), device_assignment)
          : GetParticipatingDevicesGroupsForAsyncStart(*curr_start,
                                                       device_assignment);

  // Unknown or missing participating device groups are unsafe to overlap.
  if (!curr_groups.ok() || curr_groups->empty()) {
    return true;
  }

  for (int64_t resource :
       {default_collective_resource, scale_up_collective_resource}) {
    auto occupiers_it = sched_state.resource_occupiers_in_flight.find(resource);
    if (occupiers_it == sched_state.resource_occupiers_in_flight.end()) {
      continue;
    }

    for (const HloInstruction* async_occupier : occupiers_it->second) {
      if (!sched_state.async_tracker->IsSupportedAsyncStart(*async_occupier) ||
          IsCustomCollectiveOp(async_occupier)) {
        continue;
      }

      auto occupier_groups =
          IsCollectivesGroupAsyncStartOp(*async_occupier)
              ? GetParticipatingDevicesGroups(
                    *async_occupier->async_wrapped_computation(),
                    device_assignment)
              : GetParticipatingDevicesGroupsForAsyncStart(*async_occupier,
                                                           device_assignment);

      // Unknown or missing participating device groups are unsafe to overlap.
      if (!occupier_groups.ok() || occupier_groups->empty()) {
        return true;
      }

      // More than one shared device can create a cyclic launch dependency.
      size_t overlapping_count =
          CountOverlappingDevices(*curr_groups, *occupier_groups);
      if (overlapping_count > 1) {
        VLOG(3) << "Collectives have " << overlapping_count
                << " overlapping devices and cannot be overlapped. Candidate "
                   "collective: "
                << curr_start->ToString()
                << ", in flight collective: " << async_occupier->ToString();
        return true;
      }
    }
  }

  return false;
}

bool IsGpuD2DOverlapWindowOpen(
    const DefaultSchedulerCore::SchedulingState& sched_state) {
  if (!sched_state.config.enable_selective_resources ||
      sched_state.async_tracker == nullptr) {
    return false;
  }
  const int64_t memcpy_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamMemcpy);
  auto current = sched_state.max_concurrent_resource.find(memcpy_resource);
  if (current == sched_state.max_concurrent_resource.end()) {
    return false;
  }
  return current->second !=
         sched_state.async_tracker->GetNumAvailableResources(memcpy_resource);
}

std::optional<DefaultSchedulerCore::CandidateResult>
GpuD2DOverlapSchedulingRule(DefaultSchedulerCore::ScheduleCandidate& a,
                            DefaultSchedulerCore::ScheduleCandidate& b) {
  if (a.node == nullptr || b.node == nullptr || a.scheduling_state == nullptr ||
      a.scheduling_state != b.scheduling_state ||
      !IsGpuD2DOverlapWindowOpen(*a.scheduling_state)) {
    return std::nullopt;
  }
  return DefaultSchedulerCore::ChooseBestCandidate(
      a.node->GetValuableForSelectiveOverlap(), a,
      b.node->GetValuableForSelectiveOverlap(), b,
      "kPreferComputeForD2DMemcpyOverlap");
}

DefaultSchedulerCore::TargetSchedulingRule
CreateGpuLightweightIndependentFusionRule(const HloModule& module,
                                          absl::Duration min_overlap_cost) {
  if (min_overlap_cost <= absl::ZeroDuration()) {
    return nullptr;
  }
  auto candidates =
      std::make_shared<absl::flat_hash_set<const HloInstruction*>>();
  for (const HloComputation* computation : module.MakeNonfusionComputations()) {
    if (!absl::c_any_of(computation->instructions(),
                        [](const HloInstruction* instr) {
                          return IsGpuAsyncCollectiveOp(*instr);
                        })) {
      continue;
    }
    for (const HloInstruction* instr : computation->instructions()) {
      if (IsIndependentMemoryBoundParamFusion(*instr, module)) {
        candidates->insert(instr);
      }
    }
  }
  if (candidates->empty()) {
    return nullptr;
  }
  const double min_overlap_cost_us =
      absl::ToDoubleMicroseconds(min_overlap_cost);
  return [candidates = std::move(candidates), min_overlap_cost_us](
             DefaultSchedulerCore::ScheduleCandidate& a,
             DefaultSchedulerCore::ScheduleCandidate& b)
             -> std::optional<DefaultSchedulerCore::CandidateResult> {
    if (a.node == nullptr || b.node == nullptr ||
        a.scheduling_state == nullptr ||
        a.scheduling_state != b.scheduling_state ||
        a.scheduling_state->config.top_down_scheduling ||
        a.scheduling_state->config.force_delay_over_memory_pressure ||
        a.scheduling_state->latency_estimator == nullptr) {
      return std::nullopt;
    }
    const LatencyEstimator::TimeCost min_cost =
        min_overlap_cost_us *
        a.scheduling_state->latency_estimator->CyclesPerMicrosecond();
    auto is_lightweight = [&](const HloGraphNode* node) {
      return node->GetAnnotation() == kInvalidAnnotation &&
             node->GetAsyncDepth() == 0.0 && node->GetCost() < min_cost &&
             candidates->contains(&node->GetInstr());
    };
    return DefaultSchedulerCore::ChooseBestCandidate(
        is_lightweight(a.node), a, is_lightweight(b.node), b,
        "kPreferLightweightIndependentFusion");
  };
}

//===----------------------------------------------------------------------===//
// GpuAsyncTrackerBase
//===----------------------------------------------------------------------===//
GpuAsyncTrackerBase::GpuAsyncTrackerBase(const SchedulerConfig& config,
                                         GetCanonicalAsyncOpFunc func)
    : AsyncTracker(config, func) {}

bool GpuAsyncTrackerBase::IsSupportedAsyncDone(
    const HloInstruction& hlo) const {
  return IsGpuAsyncDone(hlo);
}

bool GpuAsyncTrackerBase::IsSupportedAsyncStart(
    const HloInstruction& hlo) const {
  return IsGpuAsyncStart(hlo);
}

static bool IsPartiallyPipelinedSendRecvDone(const HloInstruction* instr) {
  // Is send-done/recv-done but does not have send/recv operand.
  return HloPredicateIsOp<HloOpcode::kSendDone, HloOpcode::kRecvDone>(instr) &&
         HloPredicateIsNotOp<HloOpcode::kSend, HloOpcode::kRecv>(
             instr->operand(0));
}

static bool IsPartiallyPipelinedSendRecv(const HloInstruction* instr) {
  // Is send/recv but does not feed into send-done/recv-done.
  return HloPredicateIsOp<HloOpcode::kSend, HloOpcode::kRecv>(instr) &&
         instr->user_count() == 1 &&
         HloPredicateIsNotOp<HloOpcode::kSendDone, HloOpcode::kRecvDone>(
             instr->users().front());
}

// Fills below this size are cheap to keep live, and pinning them next to their
// users would only take scheduling freedom away from the ready-set heuristics.
static constexpr int64_t kMinForceEarlyFillBytes = 1024 * 1024;

// Minimum output-to-input byte ratio for a loop fusion with operands to be
// treated as a memory-amplifying fill (e.g. broadcasting a scalar or small
// parameter vector into a large tensor).
//
// The exact value of 100 (inputs <= 1% of output bytes) is a conservative
// heuristic chosen to:
//   1. Stay well above pure dtype-widening ratios (up to 16x-32x, e.g. s4/f8
//      to f64/c128) so same-shape elementwise casts on large parameters are not
//      pinned with ForceEarly, and
//   2. Ensure that even if sinking delays the last use of an input parameter,
//      the input footprint is negligible (<= 1%) compared to the output buffer.
// Lowering this (e.g. to 32-64) to catch smaller-batch broadcasts or raising
// it to be more restrictive is safe as long as it remains above dtype-widening
// ratios.
static constexpr int64_t kMinFillAmplificationFactor = 100;

// Maximum number of instructions to inspect when verifying that a computed
// scalar operand is derived purely from constants and effective parameters.
//
// The value of 16 is an arbitrary compile-time cap to keep the per-operand DFS
// O(1) without cross-instruction memoization (unfused scalar chains remaining
// after fusion passes are typically 1-4 ops deep). Schedule correctness and
// memory safety rely only on the structural checks in
// IsIndependentScalarSubgraph, so increasing this limit is safe.
static constexpr int64_t kMaxScalarConeNodes = 16;

// Returns true if `root` is an effective scalar whose ancestor cone consists
// solely of effective-scalar constants, effective parameters, and pure
// synchronous scalar operations (elementwise, bitcast, or reshape). Requiring
// every node in the cone to be an effective scalar guarantees zero collective
// async depth and ensures we never sink a fusion whose scalar operand comes
// from reducing or slicing a large upstream tensor.
static bool IsIndependentScalarSubgraph(const HloInstruction& root) {
  if (!ShapeUtil::IsEffectiveScalar(root.shape())) {
    return false;
  }
  std::vector<const HloInstruction*> worklist = {&root};
  absl::flat_hash_set<const HloInstruction*> visited = {&root};
  while (!worklist.empty()) {
    const HloInstruction* curr = worklist.back();
    worklist.pop_back();
    if (!ShapeUtil::IsEffectiveScalar(curr->shape()) || curr->HasSideEffect()) {
      return false;
    }
    if (curr->IsConstant() || hlo_query::IsEffectiveParameter(*curr)) {
      continue;
    }
    if (curr->operand_count() == 0 ||
        (!curr->IsElementwise() &&
         !HloPredicateIsOp<HloOpcode::kBitcast, HloOpcode::kReshape>(curr))) {
      return false;
    }
    for (const HloInstruction* operand : curr->operands()) {
      if (visited.insert(operand).second) {
        if (visited.size() > kMaxScalarConeNodes) {
          return false;
        }
        worklist.push_back(operand);
      }
    }
  }
  return true;
}

// Returns true if every operand of `instr` is independent of upstream tensor
// compute/collectives (either a direct constant/effective parameter or a pure
// scalar subgraph rooted at constants/parameters) and the total input byte size
// is at most `output_bytes / kMinFillAmplificationFactor`.
static bool HasOnlyIndependentAmplifiedOperands(const HloInstruction& instr,
                                                int64_t output_bytes) {
  const int64_t max_input_bytes = output_bytes / kMinFillAmplificationFactor;
  int64_t input_bytes = 0;
  for (const HloInstruction* operand : instr.operands()) {
    if (!operand->shape().IsArray()) {
      return false;
    }
    input_bytes += ShapeUtil::ByteSizeOfElements(operand->shape());
    if (input_bytes > max_input_bytes) {
      return false;
    }
    if (!operand->IsConstant() && !hlo_query::IsEffectiveParameter(*operand) &&
        !IsIndependentScalarSubgraph(*operand)) {
      return false;
    }
  }
  return true;
}

// Returns true if `instr` is a large independent fill: a loop fusion with no
// operands (or only small independent operands that it amplifies by at least
// kMinFillAmplificationFactor), such as a broadcast of a scalar/small parameter
// or an iota, whose outputs total at least kMinForceEarlyFillBytes.
// Multi-output fills count, too: copy insertion and copy fusion leave behind
// fusions that emit a broadcast together with a copy of it, and at scheduling
// time those are the largest fills in the module. Fills that carry an explicit
// placement constraint are excluded.
static bool IsLargeIndependentFill(const HloInstruction& instr) {
  if (instr.opcode() != HloOpcode::kFusion ||
      instr.fusion_kind() != HloInstruction::FusionKind::kLoop) {
    return false;
  }
  int64_t output_bytes = 0;
  ShapeUtil::ForEachSubshape(
      instr.shape(), [&output_bytes](const Shape& subshape, const ShapeIndex&) {
        if (subshape.IsArray()) {
          output_bytes += ShapeUtil::ByteSizeOfElements(subshape);
        }
      });
  if (output_bytes < kMinForceEarlyFillBytes ||
      !HasOnlyIndependentAmplifiedOperands(instr, output_bytes)) {
    return false;
  }
  return !HasExplicitPlacementConstraint(instr);
}

void GpuAsyncTrackerBase::PostProcessScheduleGraph(
    HloScheduleGraph* schedule_graph,
    const LatencyEstimator* latency_estimator) const {
  if (schedule_graph->GetOriginalInstrList().empty()) return;
  auto debug_options = schedule_graph->GetOriginalInstrList()
                           .front()
                           ->GetModule()
                           ->config()
                           .debug_options();

  for (const HloInstruction* inst : schedule_graph->GetOriginalInstrList()) {
    // Schedule partially pipelined send/recv instructions late so that they can
    // overlap with compute. Schedule send/recv late and, when unblocked,
    // schedule send-done/recv-done early.
    bool enable_pipeline_parallelism_opt =
        debug_options.xla_gpu_experimental_pipeline_parallelism_opt_level() !=
        DebugOptions::PIPELINE_PARALLELISM_OPT_LEVEL_DISABLE;
    if (enable_pipeline_parallelism_opt && IsPartiallyPipelinedSendRecv(inst)) {
      HloGraphNode& node = schedule_graph->GetNode(inst);
      node.SetForceDelay(true);
      VLOG(5) << "Setting force delay for instruction: " << inst->ToString();
    }
    if (enable_pipeline_parallelism_opt &&
        IsPartiallyPipelinedSendRecvDone(inst)) {
      HloGraphNode& node = schedule_graph->GetNode(inst);
      node.SetForceEarly(true);
      VLOG(5) << "Setting force early for instruction: " << inst->ToString();
    }

    // Force pipelined Recv to be closed to Recvdone so that copies inserted
    // for RecvDone can be eliminated.
    if (debug_options.xla_gpu_enable_pipelined_p2p() &&
        inst->opcode() == HloOpcode::kRecv &&
        inst->has_frontend_attribute(kSendRecvPipelineAttr)) {
      HloGraphNode& node = schedule_graph->GetNode(inst);
      node.SetForceEarly(true);
      VLOG(5) << "Setting force early for instruction: " << inst->ToString();
    }

    if (inst->has_backend_config()) {
      auto gpu_config = inst->backend_config<GpuBackendConfig>();
      if (gpu_config.ok()) {
        HloGraphNode& node = schedule_graph->GetNode(inst);
        node.SetForceDelay(gpu_config->force_earliest_schedule());
        VLOG(5) << "Setting force delay for instruction: " << inst->ToString();
      }
    }

    // A large fill has no operands to anchor it near its users. The bottom-up
    // ready-set heuristics (async depth, number of nodes made ready, original
    // order) keep passing it over, so it floats to the top of the schedule and
    // its buffer stays live across everything that follows. The fill becomes
    // ready as soon as its earliest user is scheduled, so forcing it early
    // places it immediately before that user. Doing this inside the scheduler
    // keeps the memory and overlap accounting accurate, which a post-scheduling
    // rewrite of the sequence would not.
    if (IsLargeIndependentFill(*inst)) {
      HloGraphNode& node = schedule_graph->GetNode(inst);
      node.SetForceEarly(true);
      VLOG(5) << "Setting force early for fill: " << inst->ToString();
    }

    if (config_.enable_selective_resources) {
      HloGraphNode& node = schedule_graph->GetNode(inst);
      const bool memory_bound = IsMemoryBoundKernel(*inst);
      node.SetValuableForSelectiveOverlap(!memory_bound);
      if (memory_bound) {
        VLOG(5) << "Marking instruction as not valuable for selective "
                   "D2D memcpy overlap: "
                << inst->ToString();
      }
    }
  }
}

//===----------------------------------------------------------------------===//
// GpuAsyncTracker
//===----------------------------------------------------------------------===//
GpuAsyncTracker::GpuAsyncTracker(const SchedulerConfig& config)
    : GpuAsyncTrackerBase(config) {}

static bool IsAnnotatedForGpuAsyncStreamCollectivesP2P(
    const HloInstruction& instr) {
  const HloInstruction& start_instr =
      GpuGetCanonicalAsyncOp(instr).outer == HloOpcode::kAsyncDone
          ? *instr.operand(0)
          : instr;
  return start_instr.get_frontend_attribute(kCollectiveStreamAttrName) ==
         kCollectiveStreamP2P;
}

GpuResourceType GetCollectiveResource(const HloInstruction& instruction) {
  if (!SupportsCollectiveCommunicationDomain(instruction)) {
    return GpuResourceType::kGpuAsyncStreamCollectives;
  }

  absl::StatusOr<CollectiveCommunicationDomain> domain =
      GetCollectiveCommunicationDomain(instruction);
  if (!domain.ok() || *domain != kScaleUpFabricCollectiveDomain) {
    return GpuResourceType::kGpuAsyncStreamCollectives;
  }
  return GpuResourceType::kGpuAsyncStreamScaleUpCollectives;
}

ResourcesVector GpuAsyncTracker::GetResourcesFromInstructionImpl(
    const HloInstruction& instr) const {
  CanonicalAsyncOp op = GetCanonicalAsyncOp(instr);
  if (op.outer == HloOpcode::kAsyncStart || op.outer == HloOpcode::kAsyncDone) {
    ResourceUsageType usage;
    GpuResourceType resource;

    // Keep existing copy-start/copy-done and host-memory slicing fusions on the
    // async-compute resource path. Only dynamic-slice memcpy async wrappers use
    // the dedicated memcpy resource added for D2D copy overlap.
    if (IsDynamicSliceCopyFusionAsyncOp(instr)) {
      resource = GpuResourceType::kGpuAsyncStreamMemcpy;
      usage = op.outer == HloOpcode::kAsyncStart
                  ? (config_.top_down_scheduling
                         ? ResourceUsageType::kResourceOccupy
                         : ResourceUsageType::kResourceRelease)
                  : (config_.top_down_scheduling
                         ? ResourceUsageType::kResourceRelease
                         : ResourceUsageType::kResourceOccupy);
    } else if (IsAnnotatedForGpuAsyncStreamCollectivesP2P(instr)) {
      resource = GpuResourceType::kGpuAsyncStreamCollectivesP2P;
      usage = op.outer == HloOpcode::kAsyncStart
                  ? ResourceUsageType::kResourceRelease
                  : ResourceUsageType::kResourceOccupy;
    } else if (op.inner == HloOpcode::kSend || op.inner == HloOpcode::kRecv) {
      std::tie(resource, usage) = GetP2PResourceAndUsage(instr, op);
    } else {
      usage = op.outer == HloOpcode::kAsyncStart
                  ? ResourceUsageType::kResourceRelease
                  : ResourceUsageType::kResourceOccupy;
      resource = hlo_query::IsCollectiveCommunicationOp(op.inner) ||
                         IsCustomCollectiveOp(&instr) ||
                         IsCollectivesGroupAsyncOp(instr) ||
                         IsCollectiveFusion(instr)
                     ? GetCollectiveResource(instr)
                     : GpuResourceType::kGpuAsyncStreamComputes;
    }
    return {std::make_pair(ResourceTypeToIndex(resource), usage)};
  }
  return GpuAsyncTrackerBase::GetResourcesFromInstructionImpl(instr);
}

absl::flat_hash_map<int64_t, int64_t>
GpuAsyncTracker::GetNumResourcesPerInstruction(
    const HloInstruction& instr) const {
  if (!IsCollectivesGroupAsyncOp(instr) && !IsCustomCollectiveOp(&instr)) {
    return GpuAsyncTrackerBase::GetNumResourcesPerInstruction(instr);
  }

  // An explicit collective group is one opaque launch. Do not recursively
  // count the collectives in its wrapped computation as separate resources.
  absl::flat_hash_map<int64_t, int64_t> resource_counts;
  for (const auto& [resource_type, usage] :
       GetResourcesFromInstruction(instr)) {
    if (usage == ResourceUsageType::kResourceOccupy) {
      ++resource_counts[resource_type];
    }
  }
  return resource_counts;
}

int64_t GpuAsyncTracker::GetNumTargetDefinedResources() const {
  return ResourceTypeToIndex(GpuResourceType::kGpuResourceTypeEnd) -
         ResourceTypeToIndex(ResourceType::kTargetDefinedResourceTypeBegin);
};

// Returns how many instructions using the given resource_type we can overlap
int64_t GpuAsyncTracker::GetNumAvailableResources(int64_t resource_type) const {
  CHECK_LT(resource_type,
           ResourceTypeToIndex(GpuResourceType::kGpuResourceTypeEnd));
  if (resource_type < GetTargetDefinedResourceTypeBegin()) {
    return GpuAsyncTrackerBase::GetNumAvailableResources(resource_type);
  }

  // We will allow upto 1 outstanding collective on the async stream. This
  // controls the number of collectives in flight in the schedule (a
  // collective is in flight if the start is issued but not done). As an
  // example, with 1, LHS will generate the schedule: s0,e0,s1,e1, i.e., s1
  // is not scheduled until e0 is scheduled. With 2, the scheduler can
  // schedule s0,s1,e0,e1, because it assumes that the 2 instances of the
  // resources do not interfere with each other. If we do want to support > 1
  // async stream, we can increase this number and then do a post-pass on the
  // scheduled code to assign async stream-id to collectives (and actually
  // support > 1 async stream in the runtime).
  // The only case we'd allow 2 for now is when the current resource is
  // for an async computation operation which will be allocated with
  // a dedicated compute stream. It can run concurrently with
  // another collective.
  if (resource_type ==
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamComputes)) {
    return config_.parallel_async_compute_limit;
  }

  if (resource_type ==
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamCollectives)) {
    return config_.parallel_collective_overlap_limit;
  }
  if (resource_type ==
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamScaleUpCollectives)) {
    return config_.parallel_scale_up_collective_overlap_limit;
  }

  if (resource_type ==
          ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamCollectivesP2P) ||
      resource_type ==
          ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamSend0) ||
      resource_type ==
          ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamSend1) ||
      resource_type ==
          ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamRecv0) ||
      resource_type ==
          ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamRecv1)) {
    return kNumAsyncCollectivesP2P;
  }

  if (resource_type ==
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamMemcpy)) {
    return kNumAsyncMemcpy;
  }

  return 1;
}

absl::string_view GpuAsyncTracker::GetResourceName(
    int64_t resource_type) const {
  CHECK_LT(resource_type,
           ResourceTypeToIndex(GpuResourceType::kGpuResourceTypeEnd));
  if (resource_type < GetTargetDefinedResourceTypeBegin()) {
    return GpuAsyncTrackerBase::GetResourceName(resource_type);
  }
  switch (static_cast<GpuResourceType>(resource_type)) {
    case GpuResourceType::kGpuAsyncStreamCollectivesP2P:
      return "kGpuAsyncStreamCollectivesP2P";
    case GpuResourceType::kGpuAsyncStreamSend0:
      return "kGpuAsyncStreamSend0";
    case GpuResourceType::kGpuAsyncStreamSend1:
      return "kGpuAsyncStreamSend1";
    case GpuResourceType::kGpuAsyncStreamRecv0:
      return "kGpuAsyncStreamRecv0";
    case GpuResourceType::kGpuAsyncStreamRecv1:
      return "kGpuAsyncStreamRecv1";
    case GpuResourceType::kGpuAsyncStreamCollectives:
      return "kGpuAsyncStreamCollectives";
    case GpuResourceType::kGpuAsyncStreamComputes:
      return "kGpuAsyncStreamComputes";
    case GpuResourceType::kGpuAsyncStreamMemcpy:
      return "kGpuAsyncStreamMemcpy";
    case GpuResourceType::kGpuAsyncStreamScaleUpCollectives:
      return "kGpuAsyncStreamScaleUpCollectives";
    default:
      return "kUnsupportedResource";
  }
}

ResourceHazardType GpuAsyncTracker::GetResourceHazardType(
    int64_t resource_type) const {
  CHECK_LT(resource_type,
           ResourceTypeToIndex(GpuResourceType::kGpuResourceTypeEnd));
  if (resource_type < GetTargetDefinedResourceTypeBegin()) {
    return GpuAsyncTrackerBase::GetResourceHazardType(resource_type);
  }
  if (config_.enable_selective_resources &&
      resource_type ==
          ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamMemcpy)) {
    return ResourceHazardType::kSelective;
  }
  return ResourceHazardType::kUnshareable;
}

int64_t GpuAsyncTracker::GetNumResourcesPerInstruction(
    int64_t resource_type, const HloInstruction& instr) const {
  CHECK_LT(resource_type,
           ResourceTypeToIndex(GpuResourceType::kGpuResourceTypeEnd));
  int64_t num_resources =
      GpuAsyncTrackerBase::GetNumResourcesPerInstruction(resource_type, instr);

  if (num_resources <= 0 || instr.opcode() != HloOpcode::kWhile) {
    return num_resources;
  }

  // For while-loop with pipelined Send/Recv, the while-body first releases
  // the Send/Recv resource and then uses the resource. Therefore, subtract 1
  // from num_resources for the relevant resource type.
  int64_t first_p2p_resource =
      ResourceTypeToIndex(GpuResourceType::kGpuAsyncStreamSend0);
  if (resource_type < first_p2p_resource ||
      resource_type > first_p2p_resource + kP2pResourceCount) {
    return num_resources;
  }
  auto find_instruction_for_pipeline = [&](HloOpcode opcode, int64_t pipeline) {
    for (auto user1 : instr.users()) {
      if (user1->opcode() == HloOpcode::kGetTupleElement) {
        for (auto user2 : user1->users()) {
          if (user2->opcode() == opcode) {
            if (GetPipelineStream(*user2) == pipeline) {
              return true;
            }
          }
        }
      }
    }
    return false;
  };
  bool found;
  // Look into the users of the while-result to find pipelined Send-done or
  // Recv-done.
  if (resource_type == first_p2p_resource) {
    found = find_instruction_for_pipeline(HloOpcode::kSendDone, 0);
  } else if (resource_type == first_p2p_resource + 1) {
    found = find_instruction_for_pipeline(HloOpcode::kSendDone, 1);
  } else if (resource_type == first_p2p_resource + 2) {
    found = find_instruction_for_pipeline(HloOpcode::kRecvDone, 0);
  } else {
    found = find_instruction_for_pipeline(HloOpcode::kRecvDone, 1);
  }
  return num_resources - (found ? 1 : 0);
}

//===----------------------------------------------------------------------===//
// GpuLatencyEstimator
//===----------------------------------------------------------------------===//
GpuLatencyEstimator::GpuLatencyEstimator(int64_t pointer_size,
                                         GetCanonicalAsyncOpFunc func)
    : ApproximateLatencyEstimator(func), pointer_size_(pointer_size) {}

ApproximateLatencyEstimator::TimeCost GpuLatencyEstimator::NodeCost(
    const HloInstruction* instr) const {
  if (IsNopInstruction(*instr)) {
    return 0.0;
  }
  // Consider cublas/cuddn/softmax custom calls as medium cost. Since the
  // latency between async-start and async-done is 5000 and cost of each
  // custom call is 1000, the LHS will try to schedule approximately 5 of
  // these in between each start/end pair.
  if (instr->opcode() == HloOpcode::kCustomCall) {
    if (const std::optional<TimeCost> latency =
            GetLatencyFromMetadata(*instr)) {
      return *latency;
    }
    if (IsCublasLtGemm(*instr) || IsCustomCallToDnnConvolution(*instr)) {
      return ApproximateLatencyEstimator::kMediumCost;
    }
    // consider other custom calls as medium cost for now. Keeping the case
    // explicitly separate for further tuning.
    return ApproximateLatencyEstimator::kMediumCost;
  }
  return ApproximateLatencyEstimator::NodeCost(instr);
}

ApproximateLatencyEstimator::TimeCost GpuLatencyEstimator::GetLatencyBetween(
    const HloGraphNode& from, const HloGraphNode& to) const {
  if (IsAsyncPair(from, to)) {
    if (IsAnnotatedForGpuAsyncStreamCollectivesP2P(from.GetInstr())) {
      HloOpcode inner_opcode = GpuGetCanonicalAsyncOp(from.GetInstr()).inner;
      if (inner_opcode == HloOpcode::kSend) {
        return kCostlyP2PSendMultiplier * kHighLatency;
      } else if (inner_opcode == HloOpcode::kCollectivePermute) {
        // The collective permutes in p2p communication force-synchronize all
        // devices and destroy the desired staggering. The latency we assign
        // them here must compensate for that. We give them the time they take
        // plus the maximum time any of them will have to wait for their
        // furthest peer.
        int64_t num_partitions =
            from.GetInstr().GetModule()->config().num_partitions();
        int64_t cycle_length = num_partitions / 8;
        int64_t staggering_factor = std::max<int64_t>(cycle_length - 1, 1);
        return staggering_factor * kCostlyP2PRecvMultiplier *
                   ApproximateLatencyEstimator::kHighLatency +
               kCostlyP2PCollectivePermuteMultiplier *
                   ApproximateLatencyEstimator::kHighLatency;
      } else {
        return kCostlyP2PRecvMultiplier *
               ApproximateLatencyEstimator::kHighLatency;
      }
    }

    bool enable_approx_collectives =
        from.GetInstr()
            .GetModule()
            ->config()
            .debug_options()
            .xla_gpu_enable_approx_costly_collectives();
    bool is_all_reduce = from.GetInstr().opcode() == HloOpcode::kAllReduceStart;
    bool collective_size_exceeds_threshold =
        ShapeSizeBytesFunction(pointer_size_)(from.GetInstr().shape()) >
        kCostlyAllReduceThreshold;
    if (enable_approx_collectives && is_all_reduce &&
        collective_size_exceeds_threshold) {
      return ApproximateLatencyEstimator::kHighLatency *
             kCostlyAllReduceMultiplier;
    }

    return ApproximateLatencyEstimator::kHighLatency;
  }
  // Every other instruction is synchronous, so there is no latency to hide
  // between them. Returning 0 avoids creating artificial stalls when the
  // successor's NodeCost is less than kLowLatency (e.g., 0-cost NOPs or
  // sub-microsecond ops under SolLatencyEstimator).
  return 0.0;
}

//===----------------------------------------------------------------------===//
// GPUProfileStatisticsAggregator
//===----------------------------------------------------------------------===//

namespace {

// Whether `instruction` is in the condition of while loops that all have a
// known trip count. The GPU runtime runs the body of such a loop the given
// number of times without evaluating the condition, so its instructions are
// never profiled.
bool IsInUnevaluatedLoopCondition(const HloInstruction& instruction) {
  const HloComputation* computation = instruction.parent();
  if (computation == nullptr) {
    return false;
  }
  bool is_loop_condition = false;
  for (const HloInstruction* loop :
       computation->caller_instructions(HloOpcode::kWhile)) {
    if (loop->while_condition() != computation) {
      continue;
    }
    is_loop_condition = true;
    absl::StatusOr<WhileLoopBackendConfig> config =
        loop->backend_config<WhileLoopBackendConfig>();
    if (!config.ok() || !config->has_known_trip_count()) {
      return false;
    }
  }
  return is_loop_condition;
}

}  // namespace

void GPUProfileStatisticsAggregator::HandleMissingInstructionCost(
    const HloInstruction& instruction) {
  if (!IsNopInstruction(instruction) &&
      HloPredicateIsNotOp<HloOpcode::kWhile>(&instruction) &&
      HloPredicateIsNotOp<HloOpcode::kCopy>(&instruction) &&
      !IsInUnevaluatedLoopCondition(instruction)) {
    missing_instructions_.insert(&instruction);
  }
}

void GPUProfileStatisticsAggregator::HandleFoundInstructionCost(
    const HloInstruction& instruction) {
  found_instructions_count_++;
}

void GPUProfileStatisticsAggregator::HandleMissingInstructionLatency(
    const HloInstruction& from, const HloInstruction& to) {
  if (IsAsyncPair(from, to)) {
    missing_instructions_.insert(&from);
  }
}

void GPUProfileStatisticsAggregator::HandleFoundInstructionLatency(
    const HloInstruction& from, const HloInstruction& to) {
  found_instructions_count_++;
}

// Checks if the async instruction is a custom collective call.
bool IsCustomCollectiveOp(const HloInstruction* instr) {
  if (!HloPredicateIsOp<HloOpcode::kAsyncStart, HloOpcode::kAsyncDone>(instr)) {
    return false;
  }
  if (std::optional<std::string> annotation =
          instr->get_frontend_attribute(kXlaStreamAnnotationAttr)) {
    return absl::EqualsIgnoreCase(*annotation, kXlaCollectiveStreamAnnotation);
  }
  return false;
}

}  // namespace gpu
}  // namespace xla
