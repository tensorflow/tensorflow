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

#include "xla/backends/profiler/gpu/kernel_details_parser.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

#include "absl/functional/function_ref.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/profiler/gpu/gpu_kernel_launch.pb.h"

namespace xla::profiler {
namespace {

// Returns the product of a comma-separated list of dimensions, e.g. "32,1,1",
// or nullopt if a dimension is not positive, as when the profiler does not know
// it, or the product overflows.
std::optional<int64_t> ParseDimsProduct(absl::string_view dims) {
  int64_t product = 1;
  for (absl::string_view dim : absl::StrSplit(dims, ',')) {
    int64_t value;
    if (!absl::SimpleAtoi(dim, &value) || value <= 0 ||
        product > std::numeric_limits<int64_t>::max() / value) {
      return std::nullopt;
    }
    product *= value;
  }
  return product;
}

}  // namespace

std::optional<GpuKernelLaunchProto> ParseKernelDetails(
    absl::string_view details) {
  std::optional<int64_t> num_blocks;
  std::optional<int64_t> threads_per_block;
  GpuKernelLaunchProto launch;
  for (absl::string_view field :
       absl::StrSplit(details, ' ', absl::SkipEmpty())) {
    std::pair<absl::string_view, absl::string_view> key_value =
        absl::StrSplit(field, absl::MaxSplits(':', 1));
    const auto& [key, value] = key_value;
    int64_t int_value;
    double double_value;
    if (key == "grid") {
      num_blocks = ParseDimsProduct(value);
    } else if (key == "block") {
      threads_per_block = ParseDimsProduct(value);
    } else if (key == "regs") {
      if (!absl::SimpleAtoi(value, &int_value) || int_value < 0) {
        return std::nullopt;
      }
      launch.set_registers_per_thread(int_value);
    } else if (key == "static_shared" || key == "dynamic_shared") {
      if (!absl::SimpleAtoi(value, &int_value) || int_value < 0 ||
          int_value > std::numeric_limits<int64_t>::max() -
                          launch.shared_memory_bytes()) {
        return std::nullopt;
      }
      launch.set_shared_memory_bytes(launch.shared_memory_bytes() + int_value);
    } else if (key == "occ_pct") {
      if (!absl::SimpleAtod(value, &double_value) ||
          !std::isfinite(double_value) || double_value < 0) {
        return std::nullopt;
      }
      launch.set_theoretical_occupancy_pct(double_value);
    }
  }
  if (!num_blocks.has_value() || !threads_per_block.has_value()) {
    return std::nullopt;
  }
  launch.set_num_blocks(*num_blocks);
  launch.set_threads_per_block(*threads_per_block);
  return launch;
}

void GpuKernelCollector::Add(const GpuKernelLaunchProto& launch) {
  Key key{launch.kernel_name(), launch.num_blocks(), launch.threads_per_block(),
          launch.registers_per_thread(), launch.shared_memory_bytes()};
  auto [it, inserted] = index_.try_emplace(std::move(key), kernels_.size());
  if (inserted) {
    kernels_.push_back(Kernel{launch, {}});
  }
  kernels_[it->second].durations_us.push_back(launch.duration_us());
}

GpuInstructionKernelsProto GpuKernelCollector::Build(
    absl::FunctionRef<double(absl::Span<const double>)> reduce) const {
  GpuInstructionKernelsProto result;
  for (const Kernel& kernel : kernels_) {
    GpuKernelLaunchProto* launch = result.add_kernels();
    *launch = kernel.launch;
    launch->set_duration_us(reduce(kernel.durations_us));
  }
  return result;
}

}  // namespace xla::profiler
