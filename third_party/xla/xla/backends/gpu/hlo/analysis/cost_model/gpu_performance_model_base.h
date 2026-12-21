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

#ifndef XLA_BACKENDS_GPU_HLO_ANALYSIS_COST_MODEL_GPU_PERFORMANCE_MODEL_BASE_H_
#define XLA_BACKENDS_GPU_HLO_ANALYSIS_COST_MODEL_GPU_PERFORMANCE_MODEL_BASE_H_

#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/core/launch_dimensions.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/gpu_hlo_cost_analysis.h"
#include "xla/backends/gpu/hlo/analysis/hlo_fusion_analysis.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

struct EstimateRunTimeData {
  int64_t flops;
  int64_t bytes_read;
  int64_t bytes_written;
  absl::Duration read_time;
  absl::Duration write_time;
  absl::Duration compute_time;
  absl::Duration exec_time;

  // Memory & Cache metrics
  int64_t l2_bytes_read = 0;
  int64_t shared_memory_per_block_bytes = 0;

  // Resource usage metrics
  int registers_per_thread = 0;

  // Utilization estimates [0.0, 1.0]. 0.0 means unset.
  double compute_utilization = 0.0;
  double memory_utilization = 0.0;

  // Returns an estimate that is guaranteed to be zero.
  static EstimateRunTimeData Zero() {
    return EstimateRunTimeData{/*flops=*/0,
                               /*bytes_read=*/0,
                               /*bytes_written=*/0,
                               /*read_time=*/absl::ZeroDuration(),
                               /*write_time=*/absl::ZeroDuration(),
                               /*compute_time=*/absl::ZeroDuration(),
                               /*exec_time=*/absl::ZeroDuration(),
                               /*l2_bytes_read=*/0,
                               /*shared_memory_per_block_bytes=*/0,
                               /*registers_per_thread=*/0,
                               /*compute_utilization=*/0.0,
                               /*memory_utilization=*/0.0};
  }

  // Returns an estimate that is guaranteed to be larger than any real runtime.
  static EstimateRunTimeData Infinite() {
    return EstimateRunTimeData{
        /*flops=*/std::numeric_limits<int64_t>::max(),
        /*bytes_read=*/std::numeric_limits<int64_t>::max(),
        /*bytes_written=*/std::numeric_limits<int64_t>::max(),
        /*read_time=*/absl::InfiniteDuration(),
        /*write_time=*/absl::InfiniteDuration(),
        /*compute_time=*/absl::InfiniteDuration(),
        /*exec_time=*/absl::InfiniteDuration(),
        /*l2_bytes_read=*/std::numeric_limits<int64_t>::max(),
        /*shared_memory_per_block_bytes=*/std::numeric_limits<int64_t>::max(),
        /*registers_per_thread=*/std::numeric_limits<int>::max(),
        /*compute_utilization=*/std::numeric_limits<double>::infinity(),
        /*memory_utilization=*/std::numeric_limits<double>::infinity(),
    };
  }

  // Returns true if the estimate is guaranteed to be larger than any real
  // runtime.
  bool IsInfinite() const { return exec_time == absl::InfiniteDuration(); }

  std::string ToString() const {
    return absl::StrFormat(
        "EstimateRunTimeData{\n"
        " flops: %v\n"
        " bytes_read: %v\n"
        " bytes_written: %v\n"
        " l2_bytes_read: %v\n"
        " shared_memory_per_block_bytes: %v\n"
        " read_time: %s\n"
        " write_time: %s\n"
        " compute_time: %s\n"
        " exec_time: %s\n"
        " registers_per_thread: %d\n"
        " compute_utilization: %.2f\n"
        " memory_utilization: %.2f\n"
        "}",
        flops, bytes_read, bytes_written, l2_bytes_read,
        shared_memory_per_block_bytes, absl::FormatDuration(read_time),
        absl::FormatDuration(write_time), absl::FormatDuration(compute_time),
        absl::FormatDuration(exec_time), registers_per_thread,
        compute_utilization, memory_utilization);
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const EstimateRunTimeData& data) {
    sink.Append(data.ToString());
  }
};

// This class is thread-safe.
class GpuPerformanceModelCache {
 public:
  // Returns cached runtime data for the instruction or producer-consumer pair.
  // Returns nullopt if there is no data in cache.
  std::optional<EstimateRunTimeData> Get(const HloInstruction& instruction)
      ABSL_LOCKS_EXCLUDED(mutex_);
  std::optional<absl::Duration> Get(const HloInstruction& producer,
                                    const HloInstruction& consumer)
      ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns cache entries for all consumers of this producer.
  absl::flat_hash_map<const HloInstruction*, absl::Duration> GetAllConsumers(
      const HloInstruction& producer) ABSL_LOCKS_EXCLUDED(mutex_);

  // Checks if producer-consumer pair cache entries exist for this producer.
  bool ContainsConsumers(const HloInstruction& producer)
      ABSL_LOCKS_EXCLUDED(mutex_);

  // Sets cache value for the instruction or producer-consumer pair.
  void Set(const HloInstruction& instruction,
           const EstimateRunTimeData& runtime_data) ABSL_LOCKS_EXCLUDED(mutex_);
  void Set(const HloInstruction& producer, const HloInstruction& consumer,
           absl::Duration runtime) ABSL_LOCKS_EXCLUDED(mutex_);

  // Removes all cache entries for this instruction. The cache contains entries
  // for individual instructions in instruction_runtime_data_ and for
  // producer-consumer pairs in fusion_runtime_data_.
  void Invalidate(const HloInstruction& instruction)
      ABSL_LOCKS_EXCLUDED(mutex_);

 private:
  absl::Mutex mutex_;

  // Stores unfused runtime data for individual instructions.
  absl::flat_hash_map<const HloInstruction*, EstimateRunTimeData>
      instruction_runtime_data_ ABSL_GUARDED_BY(mutex_);

  // Stores fused runtime data for producer-consumer pairs.
  absl::flat_hash_map<
      const HloInstruction*,
      absl::flat_hash_map<const HloInstruction*, absl::Duration>>
      fusion_runtime_data_ ABSL_GUARDED_BY(mutex_);
};

class GpuPerformanceModelBase {
 public:
  struct RunTimes {
    absl::Duration time_unfused;
    absl::Duration time_fused;
  };

  // Estimated values in the absence of easy ways to query them.
  static constexpr absl::Duration kKernelLaunchOverhead = absl::Microseconds(1);
  static constexpr absl::Duration kNcclKernelLaunchOverhead =
      absl::Microseconds(5);
  static constexpr float kL2CacheSpeedup = 2.5;
  static constexpr float kL1CacheSpeedup = 8;
  // Factor for how much parallelism between compute and memory accesses should
  // be assumed. If 1.0, assume perfect parallelism (the run time is the maximum
  // of both times). If 0.0, assume no parallelism (the run time is the sum of
  // both times).
  //
  // This constant was chosen empirically in early 2024, based on runtime
  // performance on a set of benchmarks internal to Google. Intuitively, we
  // expect it to be close to 1, but not quite 1 (i.e., sometimes, compute
  // or memory accesses will be stalled waiting for the other, but usually
  // they won't).
  static constexpr double kMemoryComputeParallelism = 0.95;

  // Uses HloFusionAnalysis for computing the actual number of threads and
  // blocks that the IR emitter will use.
  static LaunchDimensions EstimateFusionLaunchDimensions(
      const HloFusionAnalysis& fusion_analysis);

  // Returns bytes accessed of operand output by instruction. Returns 0, if the
  // operand is not used by the instruction.
  static int64_t GetOperandBytesAccessed(
      const GpuHloCostAnalysis* cost_analysis, const HloInstruction* instr,
      const HloInstruction* operand);

  // Returns utilization of operand by instruction. Returns 0, if the operand is
  // not used by the instruction.
  static float GetOperandUtilization(const GpuHloCostAnalysis* cost_analysis,
                                     const HloInstruction* instr,
                                     const HloInstruction* operand);

  // Returns utilization `overlap` between a common operand of producer and
  // consumer on merge. `utilization > 0` means that the operand will be
  // accessed more efficiently after fusion.
  //
  // Currently covers two cases:
  // 1) Producer has to use the common operand elementwise from its root if it
  //    is a fusion or just be an elementwise instruction.
  // 2) Consumer has to have common elementwise roots for the producer and the
  //    common operand if it is a fusion or just be an elementwise instruction.
  static float GetCommonUtilization(const GpuHloCostAnalysis* cost_analysis,
                                    const HloInstruction* producer,
                                    int64_t producer_idx_of_operand,
                                    const HloInstruction* consumer);

  // Returns bytes accessed of operand after producer and consumer are fused
  // together. `GetCommonUtilization` works only for a limited set of
  // elementwise cases.
  static int64_t GetSharedOperandBytesAccessed(
      const GpuHloCostAnalysis* cost_analysis, const HloInstruction* producer,
      const HloInstruction* consumer, const HloInstruction* operand);
  // Same as above, reusing precomputed `producer_utilization_by_consumer` and
  // `operand_size` when iterating over all operands of a fused pair.
  static int64_t GetSharedOperandBytesAccessed(
      const GpuHloCostAnalysis* cost_analysis, const HloInstruction* producer,
      const HloInstruction* consumer, const HloInstruction* operand,
      float producer_utilization_by_consumer, int64_t operand_size);

  // Estimate read time of n_bytes_total bytes from global memory on a
  // given GPU.
  //
  // Assumes that the first n_bytes_net are always read from DRAM, but next
  // reads can be cached. Restricts the effective HBM bandwidth using the
  // utilization rate passed as a parameter to model not-fully-coalesced reads.
  static absl::Duration ReadTimeWithDRAMHeuristic(
      const se::DeviceDescription& gpu_device_info, int64_t num_blocks,
      int64_t n_bytes_net, int64_t n_bytes_total, PrimitiveType element_type,
      double hbm_bandwidth_utilization_rate);

  static absl::Duration WriteTime(const se::DeviceDescription& gpu_device_info,
                                  int64_t bytes_written);

  static int64_t CalculateEffectiveFlopsPerNs(
      const se::DeviceDescription& gpu_device_info, int64_t num_blocks,
      int64_t num_threads_per_block);

  // Estimates peak performance on the provided dtype using accelerated compute
  // (i.e. Tensor Cores/Matrix Cores). The number is calculated assuming each
  // FMA is 2 operations.
  // Falls back to non-accelerated estimates if the provided device info does
  // not have matrix unit information.
  static int64_t CalculatePeakMatrixOpsPerNs(
      const se::DeviceDescription& gpu_device_info, xla::PrimitiveType dtype);

  static absl::Duration ComputeTime(
      const se::DeviceDescription& gpu_device_info, int64_t flops,
      int64_t num_blocks, int64_t num_threads_per_block);

  static absl::Duration CombineComputeAndMemoryAccessTime(
      absl::Duration compute_time, absl::Duration memory_access_time);

  // Logs estimates for the operand read if VLOG is enabled.
  static void VLogOperandRead(const HloInstruction* operand,
                              int64_t n_bytes_total, int64_t n_bytes_net,
                              bool coalesced);

  // Returns ReificationCost with the runtime data.
  static ReificationCost MakeReificationCostFromRuntime(
      const EstimateRunTimeData& data, const se::DeviceDescription& device_info,
      std::optional<absl::string_view> name = std::nullopt);
};

// Given an element type and whether the read is coalesced, returns the
// utilization rate of the HBM bandwidth.
//
// TODO(b/332714755): to avoid interfering with the cost model as it exists
// right now, this duplicates pre-existing logic and doesn't take into account
// how much of the memory access is actually useful and just assumes the worst
// possible utilization if the read is uncoalesced.
double GetCoalescingUtilizationRate(
    PrimitiveType element_type, const se::DeviceDescription& gpu_device_info,
    bool coalesced);

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_ANALYSIS_COST_MODEL_GPU_PERFORMANCE_MODEL_BASE_H_
