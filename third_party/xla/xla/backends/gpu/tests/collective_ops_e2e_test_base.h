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

#ifndef XLA_BACKENDS_GPU_TESTS_COLLECTIVE_OPS_E2E_TEST_BASE_H_
#define XLA_BACKENDS_GPU_TESTS_COLLECTIVE_OPS_E2E_TEST_BASE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/core/backend_configs.pb.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/literal.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {

inline constexpr size_t kMB = 1024LL * 1024LL;
inline constexpr size_t kGB = 1024LL * kMB;

class CollectiveOpsE2ETestBase : public gpu::HloPjRtGpuTestBase {
 public:
  CollectiveOpsE2ETestBase(size_t memory_size, size_t collectives_memory_size);

  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options =
        HloHardwareIndependentTestBase::GetDebugOptionsForTest();

    // Disable autotuning which is unnecessary.
    debug_options.set_xla_gpu_autotune_level(0);

    return debug_options;
  }

  struct ExecutionResult {
    std::unique_ptr<OpaqueExecutable> executable;
    std::vector<Literal> results;
    const HloModule* optimized_module;
  };

  absl::StatusOr<ExecutionResult> ExecuteReplicated(
      std::unique_ptr<HloModule> module);

  absl::StatusOr<ExecutionResult> ExecuteReplicated(
      std::unique_ptr<HloModule> module, const std::vector<Literal*>& arguments,
      bool run_hlo_passes = true);

  absl::StatusOr<ExecutionResult> ExecuteReplicated(
      std::unique_ptr<HloModule> module,
      const std::vector<std::vector<Literal*>>& arguments,
      bool run_hlo_passes = true);

  absl::StatusOr<std::vector<Literal>> ExecuteReplicated(
      OpaqueExecutable* executable,
      const std::vector<std::vector<Literal*>>& arguments,
      bool run_hlo_passes = true);

  const se::GpuComputeCapability& Capability() const {
    return device_description().gpu_compute_capability();
  }

  bool IsHopperAndHigher() const {
    return Capability().IsCuda() &&
           Capability().cuda_compute_capability()->IsAtLeastHopper();
  }

  bool IsAmpereAndHigher() const {
    return Capability().IsCuda() &&
           Capability().cuda_compute_capability()->IsAtLeastAmpere();
  }
};

// E2E tests for collective ops. These will generally verify some HLO transform
// for collectives (for example, sync -> async conversion) and correct
// execution of the transformed HLO.

// E2E test for collectives with flags set. Has constructor arguments specifying
// whether to enable/disable async collectives, and to set the memcpy_local_p2p
// flag. Subclasses pass in constructor arguments based on GetParam().
class CollectiveOpsWithFlagsBase : public CollectiveOpsE2ETestBase {
 public:
  CollectiveOpsWithFlagsBase(bool enable_async, bool enable_p2p_memcpy,
                             bool enable_symmetric_buffer, size_t memory_size,
                             size_t collectives_memory_size)
      : CollectiveOpsE2ETestBase(memory_size, collectives_memory_size),
        enable_async_(enable_async),
        enable_p2p_memcpy_(enable_p2p_memcpy),
        enable_symmetric_buffer_(enable_symmetric_buffer) {}

 protected:
  DebugOptions GetDebugOptionsForTest() const override;

  using HloPjRtGpuTestBase::CreateExecutable;
  absl::StatusOr<std::unique_ptr<OpaqueExecutable>> CreateExecutable(
      absl::string_view hlo_string, int64_t num_replicas);

  const bool enable_async_;
  const bool enable_p2p_memcpy_;
  const bool enable_symmetric_buffer_;
};

// Number of thunks of a given kind placed inside and outside of command
// buffers (kCommandBuffer thunks).
struct CommandBufferThunkCounts {
  int in_command_buffer = 0;
  int outside_command_buffer = 0;
};

// Reads the thunk sequence that XLA dumps to `dump_dir` (when compiled with
// --xla_dump_to=`dump_dir`) and counts the thunks whose kind starts with
// `thunk_kind_prefix` (e.g. "kCollectiveKernel" or "kAllGather").
absl::StatusOr<CommandBufferThunkCounts> CountThunksInDump(
    absl::string_view dump_dir, absl::string_view thunk_kind_prefix);

}  // namespace xla

#endif  // XLA_BACKENDS_GPU_TESTS_COLLECTIVE_OPS_E2E_TEST_BASE_H_
