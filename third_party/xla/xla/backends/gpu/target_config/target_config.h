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

#ifndef XLA_BACKENDS_GPU_TARGET_CONFIG_TARGET_CONFIG_H_
#define XLA_BACKENDS_GPU_TARGET_CONFIG_TARGET_CONFIG_H_

#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/target_gpu_compute_capability.h"
#include "xla/xla.pb.h"

namespace xla::gpu {

enum class GpuModel {
  A100_PCIE_80,
  A100_SXM_40,
  A100_SXM_80,
  A6000,
  B200,
  B200_MIG,
  B300,
  BMG_G21,
  H100_PCIE,
  H100_SXM,
  H100_SXM_MIG,
  H200,
  MI200,
  MI300,
  MI350,
  MI450,
  GFX1250_STRICT,
  P100,
  PVC,
  VR_NVL72,
  V100,
  GB200,
  GB300,
  RTX6000PRO,
};

// Description of a target device for compilation.
struct GpuTargetConfig {
  explicit GpuTargetConfig(stream_executor::StreamExecutor* s);

  static absl::StatusOr<GpuTargetConfig> FromProto(
      const stream_executor::GpuTargetConfigProto& proto);

  stream_executor::GpuTargetConfigProto ToProto() const;

  bool operator==(const GpuTargetConfig& other) const = default;

  // Compares this config with a compilation target, ignoring memory bus width
  // only when the target omits it. Unlike operator==, this is directional and
  // supports target configs serialized before memory bus width was recorded,
  // without changing either config.
  // TODO(yeliu): Replace this method with operator== once all supported
  // compilation targets contain memory_bus_width.
  bool MatchesTargetConfig(const GpuTargetConfig& target) const;

  std::string ToString() { return ToProto().DebugString(); }

  stream_executor::DeviceDescription device_description;
  // Target compute capability to compile kernels for (including any CUDA
  // feature extension such as sm_90a or sm_100f). May differ from
  // `device_description.gpu_compute_capability()`, for example when targeting
  // a family-compatible architecture (such as sm_100f on an sm_103 device) or
  // omitting accelerated features.
  stream_executor::TargetGpuComputeCapability target_compute_capability;
  std::string platform_name;
  std::string device_description_str;

 private:
  GpuTargetConfig() = default;
};

// Returns the GpuTargetConfigProto for the given GPU model.
absl::StatusOr<stream_executor::GpuTargetConfigProto> GetGpuTargetConfig(
    GpuModel gpu_model);

// Reads a `GpuTargetConfigProto` textproto from the specified `filename`.
absl::StatusOr<GpuTargetConfig> GetTargetConfigFromFile(
    absl::string_view filename);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_TARGET_CONFIG_TARGET_CONFIG_H_
