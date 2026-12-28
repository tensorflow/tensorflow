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

#ifndef XLA_BACKENDS_GPU_HLO_ANALYSIS_COST_MODEL_HLO_OP_PROFILER_H_
#define XLA_BACKENDS_GPU_HLO_ANALYSIS_COST_MODEL_HLO_OP_PROFILER_H_

#include <cstdint>
#include <memory>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/hlo/analysis/cost_model/hlo_op_profile.pb.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

class HloOpProfiler {
 public:
  class KernelTracer {
   public:
    virtual ~KernelTracer() = default;
    virtual uint64_t getMedianKernelTimeNs() && = 0;
    virtual uint64_t getSumKernelTimeNs() && = 0;
  };

  HloOpProfiler(HloRunnerInterface* absl_nonnull runner,
                const stream_executor::DeviceDescription* absl_nonnull
                    device_description);

  static std::unique_ptr<KernelTracer> GetKernelTracer();

  static absl::Span<const HloOpcode> AllSupportedOps();

  static const absl::flat_hash_set<HloOpcode>& Unsupported();

  static const absl::flat_hash_set<HloOpcode>& TooFastToMeasure();

  static absl::Span<const PrimitiveType> AllSupportedDtypes();

  absl::StatusOr<HloInstructionProfile> MeasureClockCyclesPerOp(
      HloOpcode op, PrimitiveType data_type);

 private:
  static std::unique_ptr<HloModule> MakeModuleForMeasurements(
      HloOpcode op, PrimitiveType data_type, int chain_length,
      int64_t num_elements);

  absl::StatusOr<absl::Duration> MeasureOpChainDuration(HloOpcode op,
                                                        PrimitiveType data_type,
                                                        int chain_length);

  HloRunnerInterface& runner_;
  const se::DeviceDescription& dev_info_;
  absl::Duration min_duration_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_ANALYSIS_COST_MODEL_HLO_OP_PROFILER_H_
