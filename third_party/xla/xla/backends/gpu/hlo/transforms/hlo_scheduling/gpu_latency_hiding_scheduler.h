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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_HLO_SCHEDULING_GPU_LATENCY_HIDING_SCHEDULER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_HLO_SCHEDULING_GPU_LATENCY_HIDING_SCHEDULER_H_

#include <cstdint>
#include <optional>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/transforms/hlo_scheduling/latency_estimator.h"
#include "xla/hlo/transforms/hlo_scheduling/latency_hiding_scheduler.h"
#include "xla/hlo/transforms/hlo_scheduling/profile_guided_latency_estimator.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/shape.h"

namespace xla {

class DeviceAssignment;

namespace gpu {

// Breaks down higher level collectives into collective primitives.
// E.g. AllReduceStart is broken down into Reduce + AsyncStart.
CanonicalAsyncOp GpuGetCanonicalAsyncOp(const HloInstruction& hlo);

// The shape size function depending on the pointer size and
// memory space.
HloCostAnalysis::ShapeSizeFunction ShapeSizeBytesFunction(
    int64_t pointer_size, std::optional<int64_t> memory_space = std::nullopt);

// GPU overlap limit rule rule for scheduling candidate.
// On top of the default rule, we do not allow collectives that share more than
// one global device to overlap. This is because the execution order of NCCL
// kernels is not deterministic and cannot be controlled by launch order at the
// moment. A cyclic dependency can be formed with at least 2 shared devices.
bool GpuScheduleCrossesOverlapLimit(
    const DefaultSchedulerCore::SchedulingState& sched_state,
    const HloGraphNode* node, const DeviceAssignment& device_assignment);

// Returns true while an async device-to-device memcpy is in flight.
bool IsGpuD2DOverlapWindowOpen(
    const DefaultSchedulerCore::SchedulingState& sched_state);

// GPU scheduling rule that prefers compute-bound work while an async
// device-to-device memcpy is in flight.
std::optional<DefaultSchedulerCore::CandidateResult>
GpuD2DOverlapSchedulingRule(DefaultSchedulerCore::ScheduleCandidate& a,
                            DefaultSchedulerCore::ScheduleCandidate& b);

// Returns an early target scheduling rule that schedules lightweight,
// memory-bound fusions whose operands are read-only parameters or constants
// immediately before their earliest consumer in bottom-up scheduling, for
// computations containing at least one asynchronous collective.
//
// Requires `SchedulingState::latency_estimator` to report microsecond-
// calibrated `NodeCost()` values (matching `CyclesPerMicrosecond()`, rather
// than `GpuLatencyEstimator`'s abstract T-shirt units) and assumes candidate
// instructions in `module` are not replaced before scheduling runs. The rule
// is a no-op under top-down scheduling or `force_delay_over_memory_pressure`.
//
// Fusions with estimated runtime at least `min_overlap_cost` (for example,
// large quantized weight dequantizations) remain free to overlap async
// collectives. Returns nullptr if `min_overlap_cost <= absl::ZeroDuration()` or
// no computation with an asynchronous collective contains a candidate fusion.
DefaultSchedulerCore::TargetSchedulingRule
CreateGpuLightweightIndependentFusionRule(const HloModule& module,
                                          absl::Duration min_overlap_cost);

// GPU specific resources for latency hiding scheduler.
//
// Separate resources model asynchronous collective communication domains,
// asynchronous compute and memcpy, and P2P Send and Recv streams. In
// particular, default and scale-up-fabric collectives have independently
// configurable capacities.
enum class GpuResourceType {
  kGpuAsyncStreamCollectivesP2P = ResourceTypeToIndex(
      ResourceType::kTargetDefinedResourceTypeBegin),  // Resource for P2P
                                                       // collectives, which
                                                       // will be issued on a
                                                       // separate stream.
  kGpuAsyncStreamSend0,        // A resource for P2P Send operation.
  kGpuAsyncStreamSend1,        // Another resource for P2P Send operation.
  kGpuAsyncStreamRecv0,        // A resource for P2P Recv operation.
  kGpuAsyncStreamRecv1,        // Another resource for P2P Recv operation.
  kGpuAsyncStreamCollectives,  // Resource for collective operations.
  kGpuAsyncStreamScaleUpCollectives,  // Resource for scale-up fabric
                                      // collective operations.
  kGpuAsyncStreamComputes,            // Resource for async compute operations.
  kGpuAsyncStreamMemcpy,              // Resource for async memcpy operations.
  kGpuResourceTypeEnd,
};

constexpr int32_t kP2pResourceCount = 4;

// Base GPU async tracker that enables async tracking only for async collectives
// that are marked for async execution.
class GpuAsyncTrackerBase : public AsyncTracker {
 public:
  explicit GpuAsyncTrackerBase(
      const SchedulerConfig& config,
      GetCanonicalAsyncOpFunc func = GpuGetCanonicalAsyncOp);

  // Returns if this is an Async op done that the scheduler supports.
  bool IsSupportedAsyncDone(const HloInstruction& hlo) const override;

  // Returns if this is an Async op start that the scheduler supports.
  bool IsSupportedAsyncStart(const HloInstruction& hlo) const override;

  // Post processing the scheduling graph.
  void PostProcessScheduleGraph(
      HloScheduleGraph* schedule_graph,
      const LatencyEstimator* latency_estimator) const override;
};

// GPU async tracker maps all collectives onto an async stream resource.
class GpuAsyncTracker : public GpuAsyncTrackerBase {
 public:
  explicit GpuAsyncTracker(const SchedulerConfig& config);

  // Returns resources used (occupied or released) by `instr`.
  ResourcesVector GetResourcesFromInstructionImpl(
      const HloInstruction& instr) const override;

  // Returns the number of target defined resources
  int64_t GetNumTargetDefinedResources() const override;

  // Returns how many instructions using the given resource_type we can overlap
  int64_t GetNumAvailableResources(int64_t resource_type) const override;

  // Returns the name of the given resource
  absl::string_view GetResourceName(int64_t resource_type) const override;

  // Returns the hazard type that describes how to resolve the conflicts when
  // multiple instructions attempt to use the given resource type concurrently.
  // Default resources have a hazard type of kUnshareable.
  ResourceHazardType GetResourceHazardType(
      int64_t resource_type) const override;

  // Returns the number of resources (of type resource_type) that are used by
  // this instruction.
  int64_t GetNumResourcesPerInstruction(
      int64_t resource_type, const HloInstruction& instr) const override;

  // Returns a map of resource counts used by this instruction.
  absl::flat_hash_map<int64_t, int64_t> GetNumResourcesPerInstruction(
      const HloInstruction& instr) const override;
};

// GPU approximate latency estimator. It is a set of hardcoded heuristics
// for every instruction and async instruction pairs.
class GpuLatencyEstimator : public ApproximateLatencyEstimator {
 public:
  explicit GpuLatencyEstimator(
      int64_t pointer_size,
      GetCanonicalAsyncOpFunc func = GpuGetCanonicalAsyncOp);

  // Uses the approximate node for an instruction `instr`.
  TimeCost NodeCost(const HloInstruction* instr) const override;

  // Returns a latency estimation between nodes `from` and `to`.
  TimeCost GetLatencyBetween(const HloGraphNode& from,
                             const HloGraphNode& to) const override;

 private:
  int64_t pointer_size_;
};

// GPU PGLE statistics tracker.
class GPUProfileStatisticsAggregator : public ProfileStatisticsAggregator {
 public:
  // Counts `instruction` as missing if is not a NOP.
  void HandleMissingInstructionCost(const HloInstruction& instruction) override;

  // Counts `instruction` as found.
  void HandleFoundInstructionCost(const HloInstruction& instruction) override;

  // Counts `from` -> `to` pair as missing if it is an async pair.
  void HandleMissingInstructionLatency(const HloInstruction& from,
                                       const HloInstruction& to) override;

  // Counts `from` -> `to` pair as found.
  void HandleFoundInstructionLatency(const HloInstruction& from,
                                     const HloInstruction& to) override;
};

// Checks if the async instruction is a custom collective call.
bool IsCustomCollectiveOp(const HloInstruction* instr);

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_HLO_SCHEDULING_GPU_LATENCY_HIDING_SCHEDULER_H_
