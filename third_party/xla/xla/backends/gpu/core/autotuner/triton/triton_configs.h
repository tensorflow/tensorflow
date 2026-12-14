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

#ifndef XLA_BACKENDS_GPU_CORE_AUTOTUNER_TRITON_TRITON_CONFIGS_H_
#define XLA_BACKENDS_GPU_CORE_AUTOTUNER_TRITON_TRITON_CONFIGS_H_

#include <vector>

#include "xla/backends/gpu/codegen/triton/triton_gemm_config.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {

enum class TritonConfigsPlatform {
  kAmpere,
  kBlackwell,
  kBlackwellConsumer,  // SM 12.0 (RTX 5090, etc.)
  kDefaultCuda,
  kDefaultRocm,
  kHopper,
  kMI300,
  kMI350,
  kRubin,
};

const std::vector<TritonGemmConfig>& GetTritonConfigsForPlatform(
    TritonConfigsPlatform);

// Returns the default set of Triton GEMM configurations for the given GPU
// compute capability.
const std::vector<TritonGemmConfig>& GetDefaultTritonConfigs(
    const stream_executor::GpuComputeCapability& compute_capability);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CORE_AUTOTUNER_TRITON_TRITON_CONFIGS_H_
