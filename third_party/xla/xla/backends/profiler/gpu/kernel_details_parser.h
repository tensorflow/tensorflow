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

#ifndef XLA_BACKENDS_PROFILER_GPU_KERNEL_DETAILS_PARSER_H_
#define XLA_BACKENDS_PROFILER_GPU_KERNEL_DETAILS_PARSER_H_

// Utilities for parsing CUPTI/ROCm `kernel_details` stats into
// `GpuKernelLaunchProto` and aggregating per-instruction GPU kernel launches.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/profiler/gpu/gpu_kernel_launch.pb.h"

namespace xla::profiler {

// Parses the `kernel_details` stat that the CUPTI tracer attaches to kernel
// events (see `ToXStat` in cupti_buffer_events.h), e.g.
// "regs:96 static_shared:0 dynamic_shared:119040 grid:32,1,1 block:544,1,1
// occ_pct:26.5". Returns nullopt if the grid or block size is missing or
// malformed, or if a known field has an invalid or overflowing value.
std::optional<GpuKernelLaunchProto> ParseKernelDetails(
    absl::string_view details);

// Collects the GPU kernels that one instruction launched, over any number of
// its executions or profiles. Launches of the same kernel with the same launch
// configuration share one entry; entries keep the order in which they were
// first added.
class GpuKernelCollector {
 public:
  // Records `launch`, whose `duration_us` is the time of that launch alone.
  void Add(const GpuKernelLaunchProto& launch);

  bool empty() const { return kernels_.empty(); }

  // Returns the collected kernels, with each kernel's `duration_us` set to
  // `reduce` applied to its recorded durations.
  GpuInstructionKernelsProto Build(
      absl::FunctionRef<double(absl::Span<const double>)> reduce) const;

 private:
  struct Kernel {
    GpuKernelLaunchProto launch;
    std::vector<double> durations_us;
  };
  using Key = std::tuple<std::string, int64_t, int64_t, int64_t, int64_t>;

  std::vector<Kernel> kernels_;
  absl::flat_hash_map<Key, size_t> index_;
};

}  // namespace xla::profiler

#endif  // XLA_BACKENDS_PROFILER_GPU_KERNEL_DETAILS_PARSER_H_
