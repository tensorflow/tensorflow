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

#ifndef XLA_TOOLS_GPU_COST_MODEL_EVAL_GET_BACKEND_ESTIMATES_H_
#define XLA_TOOLS_GPU_COST_MODEL_EVAL_GET_BACKEND_ESTIMATES_H_

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/core/autotuner/autotuning.pb.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/tools/gpu_cost_model_eval/config_estimates.pb.h"
#include "xla/xla.pb.h"

namespace xla::gpu {

// Loads profiles from autotuner logs.
absl::StatusOr<autotuner::AllRawConfigProfiles> LoadAutotuneProfiles(
    absl::string_view autotune_log_path);

// Estimates module instructions for profiled configs.
absl::StatusOr<ConfigEstimates> GetBackendEstimates(
    const HloModule& module, const autotuner::AllRawConfigProfiles& profiles,
    const GpuTargetConfig& target_config, const DebugOptions& debug_options);

}  // namespace xla::gpu

#endif  // XLA_TOOLS_GPU_COST_MODEL_EVAL_GET_BACKEND_ESTIMATES_H_
