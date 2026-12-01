/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/service/cpu/cpu_options.h"

#include <cstdint>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "xla/service/hlo_module_config.h"

namespace xla::cpu::options {

bool OptimizeForSizeRequested(const HloModuleConfig& config) {
  const auto& extra_options_map =
      config.debug_options().xla_backend_extra_options();
  return extra_options_map.contains(kXlaOptimizeForSizeCpuOption);
}

bool IsMsanEnabled(const HloModuleConfig& config) {
  const auto& extra_options_map =
      config.debug_options().xla_backend_extra_options();
  auto it = extra_options_map.find(kXlaCpuEnableMsan);
  if (it != extra_options_map.end()) {
    return it->second == "true";
  }
#ifdef MEMORY_SANITIZER
  return true;
#else
  return false;
#endif
}

bool VectorizedReduceDisabled(const HloModuleConfig& config) {
  const auto& extra_options_map =
      config.debug_options().xla_backend_extra_options();
  return extra_options_map.contains(kXlaOptimizeForSizeCpuOption);
}

bool SlpVectorizerDisabled(const HloModuleConfig& config) {
  const auto& extra_options_map =
      config.debug_options().xla_backend_extra_options();
  return extra_options_map.contains(kDisableSlpVectorizer);
}

bool DisableLoopUnrolling(const HloModuleConfig& config) {
  const auto& extra_options_map =
      config.debug_options().xla_backend_extra_options();
  return extra_options_map.contains(kDisableLoopUnrolling);
}

bool FoldAllConstants(const HloModuleConfig& config) {
  const auto& extra_options_map =
      config.debug_options().xla_backend_extra_options();
  return extra_options_map.contains(kFoldAllConstants);
}

bool DisablePlatformDependentMath(const HloModuleConfig& config) {
  const auto& extra_options_map =
      config.debug_options().xla_backend_extra_options();
  return !config.debug_options().xla_cpu_enable_platform_dependent_math() ||
         extra_options_map.count(kDisablePlatformDependentMath) > 0;
}

absl::StatusOr<int64_t> SmallWhileLoopByteThreshold(
    const HloModuleConfig& config) {
  const auto& extra_options_map =
      config.debug_options().xla_backend_extra_options();

  auto itr = extra_options_map.find(kSmallWhileLoopByteThreshold);
  if (itr == extra_options_map.end()) {
    return 1000000000;  // Default value.
  }

  int64_t byte_threshold;
  if (!absl::SimpleAtoi(itr->second, &byte_threshold)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Failed to parse value for: ", kSmallWhileLoopByteThreshold, "."));
  }
  return byte_threshold;
}

bool ForceEnableExperimentalLlvmIrGemm(const HloModuleConfig& config) {
  const auto& extra_options_map =
      config.debug_options().xla_backend_extra_options();
  return extra_options_map.contains(kXlaForceEnableExperimentalLlvmIrGemm);
}

bool FlattenAfterFusion(const HloModuleConfig& config) {
  const auto& extra_options_map =
      config.debug_options().xla_backend_extra_options();
  return extra_options_map.contains(kFlattenAfterFusion);
}

bool UseMultiOutputFusion(const HloModuleConfig& config) {
  const auto& extra_options_map =
      config.debug_options().xla_backend_extra_options();
  return extra_options_map.contains(kUseMultiOutputFusion);
}

absl::StatusOr<int64_t> MaxFusionOperands(const HloModuleConfig& config) {
  const auto& extra_options_map =
      config.debug_options().xla_backend_extra_options();
  auto it = extra_options_map.find(kMaxFusionOperands);
  if (it == extra_options_map.end()) {
    return 96;  // Default value.
  }
  int64_t max_operands;
  if (!absl::SimpleAtoi(it->second, &max_operands)) {
    return absl::InvalidArgumentError(
        absl::StrCat("Failed to parse value for: ", kMaxFusionOperands, "."));
  }
  return max_operands;
}

bool EnableTiledEmitter(const HloModuleConfig& config) {
  const auto& extra_options_map =
      config.debug_options().xla_backend_extra_options();
  return !extra_options_map.contains(kDisableTiledEmitter);
}

bool EnableExperimentalTiling(const HloModuleConfig& config) {
  return config.debug_options()
      .xla_cpu_experimental_enable_tiling_propagation();
}

}  // namespace xla::cpu::options
